//! High-level Qwen4 / Qwen3.8 model weight pre-packing and fast hydration built on
//! `.sm75pack` v2 (`SM75PK02`), `AtomicPackTarget`, `PackCacheKey`, `pread_parallel`,
//! `PinnedRing`, and Cgroup-aware trailing `POSIX_FADV_DONTNEED`.
//!
//! Designed for thin integration by `qwen4_full.rs` and `qwen35.rs` to compress warm
//! restarts from `21-75 s` down to `< 10 s`, plus zero-GPU header probing (`probe_model_pack_summary`)
//! for `sm75-rt plan`.

use crate::cache::{
    available_disk_bytes, cleanup_orphan_pack_locks, cleanup_stale_pack_temps,
    enforce_pack_cache_quota, fingerprint_binary_file, inspect_pack_cache_directory,
    is_pure_fp16_quant, touch_pack_lru, AtomicPackTarget, PackCacheKey, PackLayoutFlags,
};
use crate::pack::{
    deserialize_json_with_null_f32_recovery, sanitize_json_bytes_if_needed, serialize_json_finite,
    PackEntryMeta, PackTensorInput, Sm75PackEntry, Sm75PackHeader, Sm75PackReader,
    StreamingSm75PackWriter,
};
use crate::plan::{
    default_pread_threads, is_pagecache_drop_recommended, pread_parallel,
    should_keep_pagecache_from_env, LoadedGpuTensor, StreamLoadStats, StreamingWeightLoader,
};
use crate::quant_int8::{QuantInt8ExpertBank, QuantInt8Weight, INT8_GROUP_SIZE, INT8_PACK_K};
use crate::recipe::LayerPrecision;
use crate::safetensors::SafeDType;
use crate::sha256::{sha256_hex, Sha256};
use crate::streaming_budget::host_malloc_trim;
use serde::{Deserialize, Serialize};
use sm75_core::{
    resolve_pack_cache_quota_bytes, ModelArch, PackCacheQuotaMode, PackCacheStatus,
    ParallelTopology, QuantScheme, Result, Sm75Config, Sm75Error, SpecMode,
};
use sm75_cuda::{CudaRuntime, CudaStream, DeviceBuffer, PinnedRing};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Default subdirectory under `<model_dir>` when `$SM75_PACK_CACHE_DIR` is unset.
pub const DEFAULT_PACK_CACHE_SUBDIR: &str = ".sm75pack_cache";
/// Default environment variable overriding the `.sm75pack` cache directory.
pub const ENV_SM75_PACK_CACHE_DIR: &str = "SM75_PACK_CACHE_DIR";
/// Environment variable controlling pack cache mode (`auto|off|readonly|rebuild`).
pub const ENV_SM75_PACK_CACHE: &str = "SM75_PACK_CACHE";
/// Environment variable controlling async post-ready `.sm75pack` cold commit (`1` default, `0` sync).
pub const ENV_SM75_PACK_ASYNC_COMMIT: &str = "SM75_PACK_ASYNC_COMMIT";
/// Canonical prefix for optional cached Dual-FP16 dense/shared weight entries inside `SM75PK02`.
pub const DUAL_FP16_PACK_PREFIX: &str = "dual_fp16.";
/// Canonical prefix for optional cached speculative drafter entries inside `SM75PK02`.
pub const SPEC_PACK_PREFIX: &str = "spec.";
/// Trailing page-aligned `POSIX_FADV_DONTNEED` batch threshold (`16 MiB`).
const HYDRATE_DONTNEED_BATCH_BYTES: u64 = 16 * 1024 * 1024;
const PAGE_BYTES_U64: u64 = 4096;
/// Maximum host RAM bytes buffered per `AsyncPackWriter` before applying backpressure (`1 GiB`).
const DEFAULT_ASYNC_PACK_STAGING_BUDGET_BYTES: u64 = 1024 * 1024 * 1024;

/// `.sm75pack` v2 cache lifecycle mode (`auto`, `off`, `readonly`, `rebuild`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackCacheMode {
    Auto,
    Off,
    ReadOnly,
    Rebuild,
}

impl PackCacheMode {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("0" | "off" | "false" | "no" | "disabled") => Self::Off,
            Some("readonly" | "read_only" | "read-only" | "ro") => Self::ReadOnly,
            Some("rebuild" | "force" | "overwrite") => Self::Rebuild,
            _ => Self::Auto,
        }
    }

    pub fn from_env() -> Self {
        Self::parse(std::env::var(ENV_SM75_PACK_CACHE).ok().as_deref())
    }

    #[inline]
    pub fn allows_read(self) -> bool {
        matches!(self, Self::Auto | Self::ReadOnly)
    }

    #[inline]
    pub fn allows_write(self) -> bool {
        matches!(self, Self::Auto | Self::Rebuild)
    }
}

/// Returns `true` when async post-ready `.sm75pack` commit is enabled (default `true`).
pub fn pack_async_commit_from_env() -> bool {
    match std::env::var(ENV_SM75_PACK_ASYNC_COMMIT)
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("0" | "off" | "false" | "no" | "disabled") => false,
        _ => true,
    }
}

/// Pure helper resolving the pack cache directory from an optional env override.
pub fn resolve_pack_cache_dir_with(model_dir: &Path, env_override: Option<&str>) -> PathBuf {
    if let Some(raw) = env_override {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    model_dir.join(DEFAULT_PACK_CACHE_SUBDIR)
}

/// Resolve the `.sm75pack` cache directory (`$SM75_PACK_CACHE_DIR` or `<model_dir>/.sm75pack_cache`).
pub fn resolve_pack_cache_dir(model_dir: &Path) -> PathBuf {
    let env_val = std::env::var(ENV_SM75_PACK_CACHE_DIR).ok();
    resolve_pack_cache_dir_with(model_dir, env_val.as_deref())
}

/// Pure helper checking whether pack caching is disabled via env value.
pub fn pack_cache_disabled_value(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Returns `true` when `SM75_PACK_CACHE` is explicitly set to `0|off|false|no`.
pub fn pack_cache_disabled_from_env() -> bool {
    pack_cache_disabled_value(std::env::var(ENV_SM75_PACK_CACHE).ok().as_deref())
}

fn model_arch_tag(arch: ModelArch) -> &'static str {
    match arch {
        ModelArch::Qwen4Moe35BA3B => "qwen4_moe_35b_a3b",
        ModelArch::Qwen38Dense27B => "qwen38_dense_27b",
        ModelArch::MuseGlimmer15_30B => "muse_glimmer_1_5_30b",
    }
}

fn draft_dir_from_spec_mode(spec_mode: &SpecMode) -> Option<PathBuf> {
    // External non-MTP drafters (`DFlash2` / `DSpark`) are NEVER packed into the target
    // `.sm75pack`, while `SpecMode::Mtp` weights reside inside the target checkpoint's own
    // `model_dir` (already hashed via `source_shards`). Never poison the target pack key with
    // an external `draft_model_path`.
    match spec_mode {
        SpecMode::Off
        | SpecMode::Mtp { .. }
        | SpecMode::DFlash2 { .. }
        | SpecMode::DSpark { .. } => None,
    }
}

/// Complete high-level specification used to derive deterministic per-rank `.sm75pack` v2 keys
/// and cache file paths for Qwen4 / Qwen3.8 checkpoints.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelPackSpec {
    pub model_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub model_arch: String,
    pub topology: ParallelTopology,
    pub humming_abi_version: u32,
    pub dense_quant: String,
    pub lm_head_quant: String,
    pub int8_sqnr_min_db: f32,
    pub has_humming_int8: bool,
    pub decode_w8a8: bool,
    pub vision_enabled: bool,
    pub draft_dir: Option<PathBuf>,
    pub compute_payload_checksum: bool,
    /// Optional `.sm75pack` disk cache quota in GiB (`0` = unlimited unless `quota_mode == Some(Auto)`).
    pub pack_cache_max_gb: u32,
    /// Optional explicit quota governance mode (`Auto` / `Manual` / `Unlimited`).
    pub quota_mode: Option<PackCacheQuotaMode>,
    /// Optional human-readable served model name stored inside the `.sm75pack` JSON manifest.
    pub model_name: Option<String>,
    /// Optional human-readable precision mode (`fp16_quality` / `int8_speed` / `custom`) stored in manifest.
    pub precision_mode: Option<String>,
    /// Legacy optional AOT binary fingerprint (retained for API compat; ignored by V3 key hashing).
    pub aot_binary_fingerprint: Option<String>,
    /// Legacy optional Humming binary fingerprint (retained for API compat; ignored by V3 key hashing).
    pub humming_binary_fingerprint: Option<String>,
    /// Optional structured ABI/layout flags superseding ad-hoc bit-shifted `humming_abi_version`.
    pub layout_flags: Option<PackLayoutFlags>,
}

impl ModelPackSpec {
    /// Construct a `ModelPackSpec` directly from `Sm75Config` and runtime ABI flags.
    pub fn from_config(
        cfg: &Sm75Config,
        humming_abi_version: u32,
        has_humming_int8: bool,
        decode_w8a8: bool,
    ) -> Self {
        let model_dir = PathBuf::from(&cfg.model_path);
        let cache_dir = cfg
            .pack_cache_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| resolve_pack_cache_dir(&model_dir));
        let model_name = {
            let s = cfg.served_model_name.trim();
            if s.is_empty() {
                None
            } else {
                Some(s.to_string())
            }
        };
        let pure_fp16 = is_pure_fp16_quant(cfg.dense_quant.as_str(), cfg.lm_head_quant.as_str());
        // Qwen4-FP8 still quantizes routed MoE experts as INT8 Group128 even when dense/lm_head
        // are FP16, so preserve `int8_sqnr_min_db` & `has_humming_int8` for Qwen4-FP8 while
        // zeroing them for NVFP4 / Qwen3.8 / Muse pure-FP16 checkpoints.
        let qwen4_fp8_moe =
            cfg.arch == ModelArch::Qwen4Moe35BA3B && cfg.quant == QuantScheme::Fp8;
        let zero_moe_int8_knobs = pure_fp16 && !qwen4_fp8_moe;
        let eff_abi = if pure_fp16 {
            humming_abi_version & !PackLayoutFlags::BIT_INT8_CUBLASLT_SHADOW
        } else {
            humming_abi_version
        };
        Self {
            model_dir,
            cache_dir,
            model_arch: model_arch_tag(cfg.arch).to_string(),
            topology: cfg.topology,
            humming_abi_version: eff_abi,
            dense_quant: if pure_fp16 {
                "fp16".to_string()
            } else {
                cfg.dense_quant.as_str().to_string()
            },
            lm_head_quant: if pure_fp16 {
                "fp16".to_string()
            } else {
                cfg.lm_head_quant.as_str().to_string()
            },
            int8_sqnr_min_db: if zero_moe_int8_knobs {
                0.0
            } else {
                cfg.int8_sqnr_min_db
            },
            has_humming_int8: if zero_moe_int8_knobs {
                false
            } else {
                has_humming_int8
            },
            decode_w8a8: if pure_fp16 { false } else { decode_w8a8 },
            vision_enabled: cfg.vision_enabled,
            draft_dir: draft_dir_from_spec_mode(&cfg.spec_mode),
            compute_payload_checksum: false,
            pack_cache_max_gb: cfg.pack_cache_max_gb,
            quota_mode: None,
            model_name,
            precision_mode: Some(cfg.precision_mode.as_str().to_string()),
            aot_binary_fingerprint: None,
            humming_binary_fingerprint: None,
            layout_flags: None,
        }
    }

    pub fn with_cache_dir(mut self, cache_dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = cache_dir.into();
        self
    }

    pub fn with_payload_checksum(mut self, enabled: bool) -> Self {
        self.compute_payload_checksum = enabled;
        self
    }

    pub fn with_pack_cache_max_gb(mut self, max_gb: u32) -> Self {
        self.pack_cache_max_gb = max_gb;
        self
    }

    pub fn with_quota_mode(mut self, mode: PackCacheQuotaMode) -> Self {
        self.quota_mode = Some(mode);
        self
    }

    pub fn with_model_name(mut self, model_name: Option<String>) -> Self {
        self.model_name = model_name;
        self
    }

    pub fn with_precision_mode(mut self, precision_mode: Option<String>) -> Self {
        self.precision_mode = precision_mode;
        self
    }

    /// Resolve effective byte quota for this pack cache directory (`0` = unlimited).
    pub fn resolve_quota_bytes(&self) -> u64 {
        const GIB: u64 = 1024 * 1024 * 1024;
        match self.quota_mode {
            Some(mode) => {
                let mount_free = available_disk_bytes(&self.cache_dir)
                    .ok()
                    .flatten()
                    .unwrap_or(0);
                let existing = inspect_pack_cache_directory(&self.cache_dir).total_pack_bytes;
                resolve_pack_cache_quota_bytes(mode, self.pack_cache_max_gb, mount_free, existing)
            }
            None => u64::from(self.pack_cache_max_gb).saturating_mul(GIB),
        }
    }

    pub fn with_aot_binary_fingerprint(mut self, fingerprint: Option<String>) -> Self {
        self.aot_binary_fingerprint = fingerprint;
        self
    }

    pub fn with_humming_binary_fingerprint(mut self, fingerprint: Option<String>) -> Self {
        self.humming_binary_fingerprint = fingerprint;
        self
    }

    pub fn with_aot_binary_path(mut self, path: impl AsRef<Path>) -> Result<Self> {
        self.aot_binary_fingerprint = Some(fingerprint_binary_file(path)?);
        Ok(self)
    }

    pub fn with_humming_binary_path(mut self, path: impl AsRef<Path>) -> Result<Self> {
        self.humming_binary_fingerprint = Some(fingerprint_binary_file(path)?);
        Ok(self)
    }

    /// Attach unified [`PackLayoutFlags`], keeping `humming_abi_version` synchronized via
    /// [`PackLayoutFlags::to_abi_u32`].
    pub fn with_layout_flags(mut self, flags: PackLayoutFlags) -> Self {
        self.humming_abi_version = flags.to_abi_u32();
        self.layout_flags = Some(flags);
        self
    }

    pub fn rank_pack_path(&self, key: &ModelPackKey, tp_rank: u32) -> PathBuf {
        self.cache_dir.join(key.pack_filename(tp_rank))
    }

    /// Path to the decoupled per-rank MTP sidecar sharing `key`'s base fingerprint.
    pub fn rank_mtp_sidecar_path(&self, key: &ModelPackKey, tp_rank: u32) -> PathBuf {
        self.cache_dir.join(key.mtp_sidecar_filename(tp_rank))
    }
}

/// Deterministic model pack cache key wrapping `PackCacheKey` and folding optional
/// AOT/Humming binary fingerprints and unified `PackLayoutFlags` into the final
/// content-addressed SHA-256 digest (`vision_enabled` is intentionally excluded because
/// ViT weights are never stored inside `.sm75pack`).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelPackKey {
    base: PackCacheKey,
    vision_enabled: bool,
    aot_binary_fingerprint: Option<String>,
    humming_binary_fingerprint: Option<String>,
    layout_flags: Option<PackLayoutFlags>,
    digest_sha256: [u8; 32],
    digest_hex: String,
    short_hex: String,
}

impl ModelPackKey {
    /// Wrap a `PackCacheKey` with `vision_enabled` metadata to produce the final composite digest.
    pub fn from_base_key(base: PackCacheKey, vision_enabled: bool) -> Self {
        Self::from_base_key_with_extras(base, vision_enabled, None, None, None)
    }

    /// Wrap a `PackCacheKey` with `vision_enabled` metadata, optional native AOT/Humming binary
    /// fingerprints, and optional unified [`PackLayoutFlags`].
    pub fn from_base_key_with_extras(
        base: PackCacheKey,
        vision_enabled: bool,
        aot_binary_fingerprint: Option<String>,
        humming_binary_fingerprint: Option<String>,
        layout_flags: Option<PackLayoutFlags>,
    ) -> Self {
        let base_digest = base.digest_sha256_with_extras(
            aot_binary_fingerprint.as_deref(),
            humming_binary_fingerprint.as_deref(),
            layout_flags,
        );
        // ViT weights are NEVER packed inside `.sm75pack` v2; omit `vision_enabled` from the
        // target pack digest so toggling `vision_mode: off <-> ephemeral <-> resident` always hits
        // the exact same target `.sm75pack` cache without duplicating 36+ GiB packs.
        let mut h = Sha256::new();
        h.update(b"SM75_MODEL_PACK_KEY_V2\0");
        h.update(&base_digest);
        let digest_sha256 = h.finalize();
        let digest_hex = sha256_hex(&digest_sha256);
        let short_hex = digest_hex[..16].to_string();
        Self {
            base,
            vision_enabled,
            aot_binary_fingerprint,
            humming_binary_fingerprint,
            layout_flags,
            digest_sha256,
            digest_hex,
            short_hex,
        }
    }

    pub fn base(&self) -> &PackCacheKey {
        &self.base
    }

    pub fn vision_enabled(&self) -> bool {
        self.vision_enabled
    }

    pub fn aot_binary_fingerprint(&self) -> Option<&str> {
        self.aot_binary_fingerprint.as_deref()
    }

    pub fn humming_binary_fingerprint(&self) -> Option<&str> {
        self.humming_binary_fingerprint.as_deref()
    }

    pub fn layout_flags(&self) -> Option<PackLayoutFlags> {
        self.layout_flags
    }

    pub fn digest_sha256(&self) -> [u8; 32] {
        self.digest_sha256
    }

    pub fn digest_hex(&self) -> &str {
        &self.digest_hex
    }

    pub fn short_hex(&self) -> &str {
        &self.short_hex
    }

    pub fn pack_filename(&self, tp_rank: u32) -> String {
        format!("rank{tp_rank}-{}.sm75pack", self.short_hex)
    }

    pub fn pack_path(&self, cache_dir: &Path, tp_rank: u32) -> PathBuf {
        cache_dir.join(self.pack_filename(tp_rank))
    }

    /// Decoupled MTP drafter sidecar filename grouped under the exact same base fingerprint.
    pub fn mtp_sidecar_filename(&self, tp_rank: u32) -> String {
        format!("rank{tp_rank}-{}.mtp.sm75pack", self.short_hex)
    }

    pub fn mtp_sidecar_path(&self, cache_dir: &Path, tp_rank: u32) -> PathBuf {
        cache_dir.join(self.mtp_sidecar_filename(tp_rank))
    }
}

/// Compute a deterministic `ModelPackKey` from `ModelPackSpec` via `PackCacheKey::from_model_dir`.
pub fn compute_model_pack_key(spec: &ModelPackSpec) -> Result<ModelPackKey> {
    let effective_abi = spec
        .layout_flags
        .map_or(spec.humming_abi_version, PackLayoutFlags::to_abi_u32);
    let base = PackCacheKey::from_model_dir(
        &spec.model_dir,
        spec.model_arch.clone(),
        spec.topology,
        effective_abi,
        spec.dense_quant.clone(),
        spec.lm_head_quant.clone(),
        spec.int8_sqnr_min_db,
        spec.has_humming_int8,
        spec.decode_w8a8,
        spec.draft_dir.as_deref(),
    )?;
    Ok(ModelPackKey::from_base_key_with_extras(
        base,
        spec.vision_enabled,
        spec.aot_binary_fingerprint.clone(),
        spec.humming_binary_fingerprint.clone(),
        spec.layout_flags,
    ))
}

/// Pre-repacked NVFP4 projection / MoE expert bundle record ready for `.sm75pack` v2 serialization.
pub struct Nvfp4PackedRecord<'a> {
    /// Humming-repacked NVFP4 weight bytes (e.g. `w13` or `w2`).
    pub weight_repacked: &'a [u8],
    pub weight_shape: Vec<usize>,
    /// Humming 8x8 block-transposed FP8 E4M3 group-16 scale bytes.
    pub scale_humming: &'a [u8],
    pub scale_shape: Vec<usize>,
    /// Scalar `weight_scale_2` (or representative summary when `scale2_vec` carries per-expert values).
    pub scale2: f32,
    /// Optional per-expert `[E_local]` FP32 `weight_scale_2` tensor bytes.
    pub scale2_vec: Option<&'a [f32]>,
    /// Optional VEC4-repacked NVFP4 weight bytes for Skinny NVFP4 MoE (`M <= 8`).
    pub weight_vec4: Option<&'a [u8]>,
    pub vec4_shape: Option<Vec<usize>>,
}

/// Owned NVFP4 bundle record for zero-copy `AsyncPackWriter::write_nvfp4_bundle_owned`
/// (moves caller `Vec` buffers directly without redundant `.to_vec()` allocations).
pub struct Nvfp4OwnedRecord {
    pub weight_repacked: Vec<u8>,
    pub weight_shape: Vec<usize>,
    pub scale_humming: Vec<u8>,
    pub scale_shape: Vec<usize>,
    pub scale2: f32,
    pub scale2_vec: Option<Vec<f32>>,
    pub weight_vec4: Option<Vec<u8>>,
    pub vec4_shape: Option<Vec<usize>>,
}

/// Owned tensor record captured by [`AsyncPackWriter::in_memory_collector`] for deferred
/// post-ready `.sm75pack` v2 commits.
pub struct CapturedPackEntry {
    pub name: String,
    pub dtype: SafeDType,
    pub shape: Vec<usize>,
    pub precision: LayerPrecision,
    pub repacked_for_sm75: bool,
    pub meta: PackEntryMeta,
    pub data: Vec<u8>,
}

/// Metadata returned after atomically committing a rank `.sm75pack` v2 artifact.
#[derive(Debug, Clone)]
pub struct ModelPackCommitInfo {
    pub path: PathBuf,
    pub header: Sm75PackHeader,
    pub entries_written: usize,
    pub payload_bytes: u64,
    pub file_bytes: u64,
    pub elapsed_ms: f64,
}

impl ModelPackCommitInfo {
    /// Lowercase 16-hex short cache fingerprint derived from the committed header SHA-256.
    pub fn fingerprint_short(&self) -> String {
        let full = sha256_hex(&self.header.fingerprint_sha256);
        full[..16].to_string()
    }
}

/// Single-rank streaming `.sm75pack` v2 builder backed by `AtomicPackTarget`
/// (exclusive `.lock`, disk preflight, `.tmp-<pid>` write, atomic rename on commit).
///
/// Field drop order is intentional: `writer` drops BEFORE `target` so the file handle closes
/// before `TempFileGuard` unlinks the partial `.tmp-*` file on abort/cancel.
pub struct ModelPackBuilder {
    writer: Option<StreamingSm75PackWriter>,
    target: Option<AtomicPackTarget>,
    tp_rank: u32,
    started_at: Instant,
    quota_cache_dir: Option<PathBuf>,
    quota_max_bytes: u64,
    quota_protect_fp: Option<String>,
    cancel_flag: Option<Arc<AtomicBool>>,
}

impl ModelPackBuilder {
    /// Begin a blocking atomic pack build targeting `final_path`.
    pub fn begin(
        final_path: impl AsRef<Path>,
        estimated_bytes: u64,
        tp_rank: u32,
        topology: ParallelTopology,
        fingerprint_sha256: [u8; 32],
        compute_payload_checksum: bool,
    ) -> Result<Self> {
        let mut target = AtomicPackTarget::begin(final_path, estimated_bytes)?;
        let writer = target
            .open_writer(tp_rank, topology, fingerprint_sha256, true)?
            .with_payload_checksum(compute_payload_checksum)?;
        Ok(Self {
            writer: Some(writer),
            target: Some(target),
            tp_rank,
            started_at: Instant::now(),
            quota_cache_dir: None,
            quota_max_bytes: 0,
            quota_protect_fp: None,
            cancel_flag: None,
        })
    }

    /// Non-blocking variant returning `Ok(None)` if another process holds `<final_path>.lock`.
    pub fn try_begin(
        final_path: impl AsRef<Path>,
        estimated_bytes: u64,
        tp_rank: u32,
        topology: ParallelTopology,
        fingerprint_sha256: [u8; 32],
        compute_payload_checksum: bool,
    ) -> Result<Option<Self>> {
        let Some(mut target) = AtomicPackTarget::try_begin(final_path, estimated_bytes)? else {
            return Ok(None);
        };
        let writer = target
            .open_writer(tp_rank, topology, fingerprint_sha256, true)?
            .with_payload_checksum(compute_payload_checksum)?;
        Ok(Some(Self {
            writer: Some(writer),
            target: Some(target),
            tp_rank,
            started_at: Instant::now(),
            quota_cache_dir: None,
            quota_max_bytes: 0,
            quota_protect_fp: None,
            cancel_flag: None,
        }))
    }

    /// Attach an optional local cancellation flag (checked in addition to the process-global
    /// [`is_pack_commit_cancelled`] flag, including between <= 4 MiB disk write chunks).
    pub fn with_cancel_flag(mut self, flag: Arc<AtomicBool>) -> Self {
        if let Some(ref mut writer) = self.writer {
            writer.set_cancel_flag(Some(Arc::clone(&flag)));
        }
        self.cancel_flag = Some(flag);
        self
    }

    #[inline]
    fn is_cancelled(&self) -> bool {
        is_pack_commit_cancelled()
            || self
                .cancel_flag
                .as_ref()
                .is_some_and(|f| f.load(Ordering::Acquire))
    }

    #[inline]
    fn check_not_cancelled(&self) -> Result<()> {
        if self.is_cancelled() {
            return Err(Sm75Error::Loader(format!(
                "rank {} .sm75pack commit cancelled during shutdown",
                self.tp_rank
            )));
        }
        Ok(())
    }

    /// Attach optional post-commit LRU quota enforcement (`max_bytes == 0` disables).
    pub fn with_quota_enforcement(
        mut self,
        cache_dir: impl Into<PathBuf>,
        max_bytes: u64,
        protect_fingerprint_short: impl Into<String>,
    ) -> Self {
        if max_bytes > 0 {
            self.quota_cache_dir = Some(cache_dir.into());
            self.quota_max_bytes = max_bytes;
            self.quota_protect_fp = Some(protect_fingerprint_short.into());
        }
        self
    }

    /// Attach readable model/arch/precision metadata stored in the `.sm75pack` JSON manifest.
    pub fn with_manifest_metadata(
        mut self,
        model_name: Option<String>,
        arch: Option<String>,
        precision_mode: Option<String>,
    ) -> Self {
        if let Some(ref mut writer) = self.writer {
            writer.set_manifest_metadata(model_name, arch, precision_mode);
        }
        self
    }

    fn enforce_quota_if_enabled(
        cache_dir: &Path,
        max_bytes: u64,
        protect_fp: &str,
        stage: &'static str,
    ) {
        if max_bytes == 0 {
            return;
        }
        let report = enforce_pack_cache_quota(cache_dir, max_bytes, &[protect_fp]);
        if report.removed_groups > 0 {
            tracing::info!(
                stage,
                cache_dir = %cache_dir.display(),
                max_gib = max_bytes / (1024 * 1024 * 1024),
                removed_groups = report.removed_groups,
                removed_files = report.removed_files,
                removed_locks = report.removed_locks,
                freed_mib = report.freed_bytes / (1024 * 1024),
                remaining_mib = report.remaining_bytes / (1024 * 1024),
                protected_fp = protect_fp,
                "enforced .sm75pack LRU cache quota"
            );
        }
    }

    fn pre_write_hygiene(
        spec: &ModelPackSpec,
        key: &ModelPackKey,
        tp_rank: u32,
        estimated_bytes: u64,
        max_bytes: u64,
    ) {
        if tp_rank == 0 {
            let _ = cleanup_stale_pack_temps(&spec.cache_dir, Duration::from_secs(3600));
            let _ = cleanup_orphan_pack_locks(&spec.cache_dir);
            if max_bytes > 0 {
                // Reserve space for all `tp` ranks before writing so disk never spikes above quota
                // (clamp target >= 1 so `0` is never mistaken for "unlimited").
                let reserve = estimated_bytes.saturating_mul(u64::from(spec.topology.tp.max(1)));
                let pre_target = max_bytes.saturating_sub(reserve).max(1);
                Self::enforce_quota_if_enabled(
                    &spec.cache_dir,
                    pre_target,
                    key.short_hex(),
                    "pre_write",
                );
            }
        }
    }

    pub fn begin_for_spec(
        spec: &ModelPackSpec,
        key: &ModelPackKey,
        tp_rank: u32,
        estimated_bytes: u64,
    ) -> Result<Self> {
        let max_bytes = spec.resolve_quota_bytes();
        Self::pre_write_hygiene(spec, key, tp_rank, estimated_bytes, max_bytes);
        let path = spec.rank_pack_path(key, tp_rank);
        let builder = Self::begin(
            path,
            estimated_bytes,
            tp_rank,
            spec.topology,
            key.digest_sha256(),
            spec.compute_payload_checksum,
        )?
        .with_manifest_metadata(
            spec.model_name.clone(),
            Some(spec.model_arch.clone()),
            spec.precision_mode.clone(),
        );
        Ok(if max_bytes > 0 {
            builder.with_quota_enforcement(spec.cache_dir.clone(), max_bytes, key.short_hex())
        } else {
            builder
        })
    }

    pub fn try_begin_for_spec(
        spec: &ModelPackSpec,
        key: &ModelPackKey,
        tp_rank: u32,
        estimated_bytes: u64,
    ) -> Result<Option<Self>> {
        let max_bytes = spec.resolve_quota_bytes();
        Self::pre_write_hygiene(spec, key, tp_rank, estimated_bytes, max_bytes);
        let path = spec.rank_pack_path(key, tp_rank);
        let Some(builder) = Self::try_begin(
            path,
            estimated_bytes,
            tp_rank,
            spec.topology,
            key.digest_sha256(),
            spec.compute_payload_checksum,
        )?
        else {
            return Ok(None);
        };
        let builder = builder.with_manifest_metadata(
            spec.model_name.clone(),
            Some(spec.model_arch.clone()),
            spec.precision_mode.clone(),
        );
        Ok(Some(if max_bytes > 0 {
            builder.with_quota_enforcement(spec.cache_dir.clone(), max_bytes, key.short_hex())
        } else {
            builder
        }))
    }

    /// Begin a decoupled per-rank MTP sidecar pack (`rank<N>-<fp16>.mtp.sm75pack`) sharing
    /// `key`'s base model fingerprint so toggling `Off <-> DFlash2 <-> MTP` never duplicates
    /// the base model pack.
    pub fn try_begin_mtp_sidecar_for_spec(
        spec: &ModelPackSpec,
        key: &ModelPackKey,
        tp_rank: u32,
        estimated_bytes: u64,
    ) -> Result<Option<Self>> {
        let max_bytes = spec.resolve_quota_bytes();
        let path = spec.rank_mtp_sidecar_path(key, tp_rank);
        let Some(builder) = Self::try_begin(
            path,
            estimated_bytes,
            tp_rank,
            spec.topology,
            key.digest_sha256(),
            spec.compute_payload_checksum,
        )?
        else {
            return Ok(None);
        };
        let builder = builder.with_manifest_metadata(
            spec.model_name.clone(),
            Some(spec.model_arch.clone()),
            spec.precision_mode.clone(),
        );
        Ok(Some(if max_bytes > 0 {
            builder.with_quota_enforcement(spec.cache_dir.clone(), max_bytes, key.short_hex())
        } else {
            builder
        }))
    }

    pub fn tp_rank(&self) -> u32 {
        self.tp_rank
    }

    pub fn entry_count(&self) -> usize {
        self.writer
            .as_ref()
            .map(StreamingSm75PackWriter::entry_count)
            .unwrap_or(0)
    }

    pub fn payload_bytes_written(&self) -> u64 {
        self.writer
            .as_ref()
            .map(StreamingSm75PackWriter::payload_bytes_written)
            .unwrap_or(0)
    }

    fn writer_mut(&mut self) -> Result<&mut StreamingSm75PackWriter> {
        self.writer
            .as_mut()
            .ok_or_else(|| Sm75Error::Internal("ModelPackBuilder writer already committed".to_string()))
    }

    /// Write a raw `PackTensorInput` record directly into the streaming pack.
    /// For JSON metadata entries (`*.json`), automatically sanitizes any legacy non-finite float
    /// `null`s so unreadable metadata is never written to disk.
    pub fn write_raw_tensor(&mut self, input: &PackTensorInput<'_>) -> Result<()> {
        self.check_not_cancelled()?;
        if input.name.ends_with(".json") {
            if let Some(sanitized) = sanitize_json_bytes_if_needed(input.data) {
                let shape = if input.shape.len() == 1 && input.shape[0] == input.data.len() {
                    vec![sanitized.len()]
                } else {
                    input.shape.clone()
                };
                let cleaned = PackTensorInput {
                    name: input.name.clone(),
                    dtype: input.dtype,
                    shape,
                    precision: input.precision,
                    repacked_for_sm75: input.repacked_for_sm75,
                    bs_is_humming_layout: input.bs_is_humming_layout,
                    scale2: input.scale2,
                    sqnr_fallback_flags: input.sqnr_fallback_flags,
                    failed_experts: input.failed_experts.clone(),
                    quant_kind: input.quant_kind.clone(),
                    data: &sanitized,
                };
                self.writer_mut()?.write_tensor(&cleaned)?;
                return Ok(());
            }
        }
        self.writer_mut()?.write_tensor(input)?;
        Ok(())
    }

    /// Serialize `meta` using [`serialize_json_finite`] (guaranteeing NaN/Inf floats are written
    /// as `0.0`, never JSON `null`) and store it under `name`.
    pub fn write_meta_json<T: Serialize + ?Sized>(
        &mut self,
        name: &str,
        quant_kind: &str,
        meta: &T,
    ) -> Result<()> {
        self.check_not_cancelled()?;
        let json_bytes = serialize_json_finite(meta)?;
        self.writer_mut()?.write_tensor(&PackTensorInput {
            name: name.to_string(),
            dtype: SafeDType::U8,
            shape: vec![json_bytes.len()],
            precision: LayerPrecision::Fp32,
            repacked_for_sm75: false,
            bs_is_humming_layout: false,
            scale2: None,
            sqnr_fallback_flags: 0,
            failed_experts: Vec::new(),
            quant_kind: quant_kind.to_string(),
            data: &json_bytes,
        })?;
        Ok(())
    }

    /// Write a pre-repacked NVFP4 tensor bundle (`weight`, `scale_humming`, optional `scale2_vec`,
    /// and optional `weight_vec4` for Skinny NVFP4 MoE).
    pub fn write_nvfp4_bundle(
        &mut self,
        base_name: &str,
        record: &Nvfp4PackedRecord<'_>,
    ) -> Result<()> {
        self.check_not_cancelled()?;
        if !record.scale2.is_finite() {
            return Err(Sm75Error::InvalidConfig(format!(
                "non-finite NVFP4 scale2 ({}) for '{base_name}'",
                record.scale2
            )));
        }
        if let Some(s2_vec) = record.scale2_vec {
            if s2_vec.iter().any(|v| !v.is_finite()) {
                return Err(Sm75Error::InvalidConfig(format!(
                    "non-finite element in NVFP4 scale2_vec for '{base_name}'"
                )));
            }
        }
        let writer = self.writer_mut()?;
        writer.write_entry_bytes(
            format!("{base_name}.weight"),
            SafeDType::U8,
            record.weight_shape.clone(),
            LayerPrecision::Nvfp4,
            true,
            PackEntryMeta {
                bs_is_humming_layout: true,
                scale2: Some(record.scale2),
                sqnr_fallback_flags: 0,
                failed_experts: Vec::new(),
                quant_kind: "nvfp4_humming".to_string(),
            },
            record.weight_repacked,
        )?;
        writer.write_entry_bytes(
            format!("{base_name}.weight_scale"),
            SafeDType::F8E4M3,
            record.scale_shape.clone(),
            LayerPrecision::Nvfp4,
            true,
            PackEntryMeta {
                bs_is_humming_layout: true,
                scale2: Some(record.scale2),
                sqnr_fallback_flags: 0,
                failed_experts: Vec::new(),
                quant_kind: "nvfp4_scale_humming".to_string(),
            },
            record.scale_humming,
        )?;
        if let Some(s2_vec) = record.scale2_vec {
            writer.write_entry_bytes(
                format!("{base_name}.weight_scale_2"),
                SafeDType::F32,
                vec![s2_vec.len()],
                LayerPrecision::Fp32,
                false,
                PackEntryMeta {
                    bs_is_humming_layout: false,
                    scale2: Some(record.scale2),
                    sqnr_fallback_flags: 0,
                    failed_experts: Vec::new(),
                    quant_kind: "nvfp4_scale2_vec".to_string(),
                },
                bytemuck::cast_slice(s2_vec),
            )?;
        }
        if let Some(vec4_bytes) = record.weight_vec4 {
            let vec4_shape = record
                .vec4_shape
                .clone()
                .unwrap_or_else(|| record.weight_shape.clone());
            writer.write_entry_bytes(
                format!("{base_name}.weight_vec4"),
                SafeDType::U8,
                vec4_shape,
                LayerPrecision::Nvfp4,
                true,
                PackEntryMeta {
                    bs_is_humming_layout: true,
                    scale2: Some(record.scale2),
                    sqnr_fallback_flags: 0,
                    failed_experts: Vec::new(),
                    quant_kind: "nvfp4_vec4".to_string(),
                },
                vec4_bytes,
            )?;
        }
        Ok(())
    }

    /// Convenience helper writing MoE layer fused `w13` (`[gate, up]`) NVFP4 pack records.
    pub fn write_nvfp4_moe_w13(
        &mut self,
        layer_idx: usize,
        record: &Nvfp4PackedRecord<'_>,
    ) -> Result<()> {
        let base = format!("layers.{layer_idx}.moe.w13");
        self.write_nvfp4_bundle(&base, record)
    }

    /// Convenience helper writing MoE layer `w2` (`down`) NVFP4 pack records.
    pub fn write_nvfp4_moe_w2(
        &mut self,
        layer_idx: usize,
        record: &Nvfp4PackedRecord<'_>,
    ) -> Result<()> {
        let base = format!("layers.{layer_idx}.moe.w2");
        self.write_nvfp4_bundle(&base, record)
    }

    /// Write a quantized dense INT8 Group128 flat weight (`qweight_flat` + `w_scale` + SQNR flag).
    pub fn write_int8_weight(&mut self, name: &str, weight: &QuantInt8Weight) -> Result<()> {
        let sqnr_flag = u32::from(!weight.passed_sqnr);
        self.write_int8_raw(
            name,
            &weight.qweight_flat,
            &weight.w_scale,
            weight.n,
            weight.k,
            None,
            weight.bs_is_humming_layout,
            sqnr_flag,
            Vec::new(),
        )
    }

    /// Write a stacked multi-expert INT8 Group128 bank including `failed_experts`.
    pub fn write_int8_expert_bank(
        &mut self,
        name: &str,
        bank: &QuantInt8ExpertBank,
    ) -> Result<()> {
        let mut failed_u16 = Vec::with_capacity(bank.failed_experts.len());
        for &eid in &bank.failed_experts {
            let id = u16::try_from(eid).map_err(|_| {
                Sm75Error::InvalidConfig(format!(
                    "failed expert id {eid} exceeds u16::MAX for '{name}'"
                ))
            })?;
            failed_u16.push(id);
        }
        let sqnr_flag = u32::from(!bank.all_passed);
        self.write_int8_raw(
            name,
            &bank.qweight_flat,
            &bank.w_scale,
            bank.n,
            bank.k,
            Some(bank.num_experts),
            bank.bs_is_humming_layout,
            sqnr_flag,
            failed_u16,
        )
    }

    /// Write raw pre-quantized INT8 Group128 flat buffers (`qweight_flat`, `w_scale`, layout & SQNR flags).
    #[allow(clippy::too_many_arguments)]
    pub fn write_int8_raw(
        &mut self,
        name: &str,
        qweight_flat: &[i8],
        w_scale: &[f32],
        shape_n: usize,
        shape_k: usize,
        num_experts: Option<usize>,
        bs_is_humming_layout: bool,
        sqnr_fallback_flags: u32,
        failed_experts: Vec<u16>,
    ) -> Result<()> {
        self.check_not_cancelled()?;
        if shape_n == 0 || shape_k == 0 || shape_k % INT8_GROUP_SIZE != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "invalid INT8 Group128 shape for '{name}': n={shape_n}, k={shape_k} (require n>0, k>0, k%128==0)"
            )));
        }
        let e = num_experts.unwrap_or(1);
        if e == 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "invalid INT8 expert count 0 for '{name}'"
            )));
        }
        let expected_q = e
            .checked_mul(shape_n)
            .and_then(|x| x.checked_mul(shape_k))
            .ok_or_else(|| Sm75Error::InvalidConfig(format!("INT8 qweight size overflow for '{name}'")))?;
        if qweight_flat.len() != expected_q {
            return Err(Sm75Error::InvalidConfig(format!(
                "INT8 qweight length mismatch for '{name}': expected {expected_q}, got {}",
                qweight_flat.len()
            )));
        }
        let num_groups = shape_k / INT8_GROUP_SIZE;
        let expected_s = e
            .checked_mul(num_groups)
            .and_then(|x| x.checked_mul(shape_n))
            .ok_or_else(|| Sm75Error::InvalidConfig(format!("INT8 w_scale size overflow for '{name}'")))?;
        if w_scale.len() != expected_s {
            return Err(Sm75Error::InvalidConfig(format!(
                "INT8 w_scale length mismatch for '{name}': expected {expected_s}, got {}",
                w_scale.len()
            )));
        }

        let k_packs = shape_k / INT8_PACK_K;
        let (q_shape, s_shape, q_kind, s_kind) = match num_experts {
            Some(exp_cnt) => (
                vec![exp_cnt, k_packs, shape_n, INT8_PACK_K],
                vec![exp_cnt, num_groups, shape_n],
                "int8_g128_expert_flat",
                "int8_g128_expert_scale",
            ),
            None => (
                vec![k_packs, shape_n, INT8_PACK_K],
                vec![num_groups, shape_n],
                "int8_g128_flat",
                "int8_g128_scale",
            ),
        };

        let meta_q = PackEntryMeta {
            bs_is_humming_layout,
            scale2: None,
            sqnr_fallback_flags,
            failed_experts: failed_experts.clone(),
            quant_kind: q_kind.to_string(),
        };
        let meta_s = PackEntryMeta {
            bs_is_humming_layout,
            scale2: None,
            sqnr_fallback_flags,
            failed_experts,
            quant_kind: s_kind.to_string(),
        };

        let writer = self.writer_mut()?;
        writer.write_entry_bytes(
            format!("{name}.qweight_flat"),
            SafeDType::I8,
            q_shape,
            LayerPrecision::Fp8,
            true,
            meta_q,
            bytemuck::cast_slice(qweight_flat),
        )?;
        writer.write_entry_bytes(
            format!("{name}.w_scale"),
            SafeDType::F32,
            s_shape,
            LayerPrecision::Fp32,
            true,
            meta_s,
            bytemuck::cast_slice(w_scale),
        )?;
        Ok(())
    }

    /// Write an FP16 tensor from `u16` IEEE-754 bit patterns.
    pub fn write_fp16_tensor(
        &mut self,
        name: &str,
        shape: Vec<usize>,
        data_f16: &[u16],
    ) -> Result<()> {
        self.write_fp16_bytes(name, shape, bytemuck::cast_slice(data_f16))
    }

    /// Write an FP16 tensor from raw little-endian bytes.
    pub fn write_fp16_bytes(&mut self, name: &str, shape: Vec<usize>, data: &[u8]) -> Result<()> {
        self.check_not_cancelled()?;
        if data.len() % 2 != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "FP16 tensor '{name}' byte length {} is not even",
                data.len()
            )));
        }
        self.writer_mut()?.write_entry_bytes(
            name.to_string(),
            SafeDType::F16,
            shape,
            LayerPrecision::Fp16,
            false,
            PackEntryMeta {
                bs_is_humming_layout: false,
                scale2: None,
                sqnr_fallback_flags: 0,
                failed_experts: Vec::new(),
                quant_kind: "fp16".to_string(),
            },
            data,
        )?;
        Ok(())
    }

    /// Flush payload, backfill v2 header/manifest with SHA-256, `sync_data()`, and atomically
    /// rename the temp file onto the target `.sm75pack` path.
    pub fn commit(mut self) -> Result<ModelPackCommitInfo> {
        if self.is_cancelled() {
            // Explicitly close file before dropping `AtomicPackTarget` (`TempFileGuard` unlinks `.tmp-*`).
            drop(self.writer.take());
            drop(self.target.take());
            return Err(Sm75Error::Loader(format!(
                "rank {} .sm75pack commit cancelled before rename",
                self.tp_rank
            )));
        }
        let writer = self
            .writer
            .take()
            .ok_or_else(|| Sm75Error::Internal("ModelPackBuilder writer missing on commit".to_string()))?;
        let target = self
            .target
            .take()
            .ok_or_else(|| Sm75Error::Internal("ModelPackBuilder target missing on commit".to_string()))?;
        let entries_written = writer.entry_count();
        let (path, header) = target.commit_with_writer(writer)?;
        // Enforce LRU quota under `.pack-gc.lock` on EVERY rank commit (not just rank 0!) so
        // `rank 1..tp-1` finishing after rank 0 never leave the cache over quota.
        if self.quota_max_bytes > 0 {
            if let (Some(cache_dir), Some(protect_fp)) = (
                self.quota_cache_dir.as_deref(),
                self.quota_protect_fp.as_deref(),
            ) {
                Self::enforce_quota_if_enabled(
                    cache_dir,
                    self.quota_max_bytes,
                    protect_fp,
                    "post_commit",
                );
            }
        }
        let file_bytes = header
            .total_file_bytes()
            .unwrap_or(header.payload_offset.saturating_add(header.payload_len));
        let elapsed_ms = self.started_at.elapsed().as_secs_f64() * 1000.0;
        Ok(ModelPackCommitInfo {
            path,
            payload_bytes: header.payload_len,
            file_bytes,
            header,
            entries_written,
            elapsed_ms,
        })
    }

    /// Write an optional Dual-FP16 persistent weight tensor (`dual_fp16.l{layer}.t{tag}`)
    /// into the `SM75PK02` pack so warm restarts skip the D2H->CPU->H2D roundtrip.
    pub fn write_dual_fp16_entry(&mut self, layer_idx: usize, tag: u8, data: &[u8]) -> Result<()> {
        let name = format!("{DUAL_FP16_PACK_PREFIX}l{layer_idx}.t{tag}");
        self.write_fp16_bytes(&name, vec![data.len() / 2], data)
    }

    /// Write an optional speculative drafter metadata JSON blob (`spec.{kind}.meta.json`).
    pub fn write_spec_meta_json(&mut self, kind: &str, json_bytes: &[u8]) -> Result<()> {
        let name = format!("{SPEC_PACK_PREFIX}{kind}.meta.json");
        self.write_raw_tensor(&PackTensorInput {
            name,
            dtype: SafeDType::U8,
            shape: vec![json_bytes.len()],
            precision: LayerPrecision::Fp32,
            repacked_for_sm75: false,
            bs_is_humming_layout: false,
            scale2: None,
            sqnr_fallback_flags: 0,
            failed_experts: Vec::new(),
            quant_kind: format!("spec_{kind}_meta_json"),
            data: json_bytes,
        })
    }
}

struct AsyncStagingState {
    queued_bytes: u64,
    closed: bool,
}

struct AsyncStagingGate {
    limit_bytes: u64,
    state: Mutex<AsyncStagingState>,
    cv: Condvar,
}

impl AsyncStagingGate {
    fn new(limit_bytes: u64) -> Self {
        Self {
            limit_bytes: limit_bytes.max(16 * 1024 * 1024),
            state: Mutex::new(AsyncStagingState {
                queued_bytes: 0,
                closed: false,
            }),
            cv: Condvar::new(),
        }
    }

    /// Reserve `bytes` in the bounded staging queue; returns `false` immediately if the background
    /// writer thread has closed/exited/panicked so callers never deadlock on a full queue.
    fn acquire(&self, bytes: u64) -> bool {
        let Ok(mut st) = self.state.lock() else {
            return false;
        };
        if st.closed {
            return false;
        }
        if bytes == 0 {
            return true;
        }
        // Wait while queued bytes > 0 and adding `bytes` would exceed the cap; always allow
        // a single tensor larger than `limit_bytes` once the queue drains to 0 so we never deadlock.
        // Periodically wake every 50 ms so global shutdown cancellation aborts immediately.
        while !st.closed
            && !is_pack_commit_cancelled()
            && st.queued_bytes > 0
            && st.queued_bytes.saturating_add(bytes) > self.limit_bytes
        {
            match self.cv.wait_timeout(st, Duration::from_millis(50)) {
                Ok((g, _)) => st = g,
                Err(_) => return false,
            }
        }
        if st.closed || is_pack_commit_cancelled() {
            return false;
        }
        st.queued_bytes = st.queued_bytes.saturating_add(bytes);
        true
    }

    fn release(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        if let Ok(mut st) = self.state.lock() {
            st.queued_bytes = st.queued_bytes.saturating_sub(bytes);
            self.cv.notify_all();
        }
    }

    fn close(&self) {
        match self.state.lock() {
            Ok(mut st) => {
                st.closed = true;
                self.cv.notify_all();
            }
            Err(poisoned) => {
                let mut st = poisoned.into_inner();
                st.closed = true;
                self.cv.notify_all();
            }
        }
    }
}

struct AsyncStagingCloseGuard {
    gate: Arc<AsyncStagingGate>,
}

impl Drop for AsyncStagingCloseGuard {
    fn drop(&mut self) {
        self.gate.close();
    }
}

enum AsyncPackCmd {
    WriteOwned {
        name: String,
        dtype: SafeDType,
        shape: Vec<usize>,
        precision: LayerPrecision,
        repacked_for_sm75: bool,
        meta: PackEntryMeta,
        data: Vec<u8>,
    },
    Commit,
    Abort,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PackReadyGateState {
    armed: bool,
    ready: bool,
}

static PENDING_PACK_COMMITS: OnceLock<Mutex<Vec<JoinHandle<()>>>> = OnceLock::new();
static ACTIVE_OWNED_PACK_COMMITS: OnceLock<Mutex<Vec<Arc<AtomicBool>>>> = OnceLock::new();
static PACK_COMMIT_CANCELLED: AtomicBool = AtomicBool::new(false);
static PACK_ENGINE_READY: OnceLock<(Mutex<PackReadyGateState>, Condvar)> = OnceLock::new();
static PACK_COMMIT_SLOTS: OnceLock<(Mutex<usize>, Condvar)> = OnceLock::new();

fn pack_commit_slots_gate() -> &'static (Mutex<usize>, Condvar) {
    PACK_COMMIT_SLOTS.get_or_init(|| (Mutex::new(0usize), Condvar::new()))
}

fn pack_commit_concurrency_limit() -> usize {
    std::env::var("SM75_PACK_COMMIT_CONCURRENCY")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(2)
        .clamp(1, 4)
}

fn pack_engine_ready_gate() -> &'static (Mutex<PackReadyGateState>, Condvar) {
    PACK_ENGINE_READY.get_or_init(|| {
        (
            Mutex::new(PackReadyGateState {
                armed: false,
                ready: false,
            }),
            Condvar::new(),
        )
    })
}

/// Returns `true` when graceful shutdown has requested immediate cancellation of all in-flight
/// background `.sm75pack` writes.
#[inline]
pub fn is_pack_commit_cancelled() -> bool {
    PACK_COMMIT_CANCELLED.load(Ordering::Acquire)
}

/// Wake any threads blocked on the post-ready `.sm75pack` gate (used when a per-runner local
/// cancel flag is set on runner drop so shutdown joins immediately without waiting 50 ms).
pub fn wake_pack_commit_ready_gate() {
    let (mu, cv) = pack_engine_ready_gate();
    let _g = mu.lock();
    cv.notify_all();
    let (smu, scv) = pack_commit_slots_gate();
    let _sg = smu.lock();
    scv.notify_all();
}

/// Signal all in-flight and queued background `.sm75pack` commit threads to abort immediately
/// and unlink their partial `.tmp-*` files instead of blocking SIGTERM shutdown up to 30 s.
pub fn request_cancel_pending_pack_commits() {
    PACK_COMMIT_CANCELLED.store(true, Ordering::Release);
    wake_pack_commit_ready_gate();
}

/// Clear the global `.sm75pack` cancellation flag (called on fresh engine start / tests).
pub fn reset_pack_commit_cancellation() {
    PACK_COMMIT_CANCELLED.store(false, Ordering::Release);
}

/// Reset the cancellation flag and arm the post-ready commit gate at the start of a fresh
/// engine / standalone `WorkerPool` startup so deferred `.sm75pack` commits wait indefinitely
/// until `/health` readiness (or cancellation) — never auto-proceeding mid-startup!
pub fn reset_pack_commit_ready_gate() {
    PACK_COMMIT_CANCELLED.store(false, Ordering::Release);
    let (mu, cv) = pack_engine_ready_gate();
    if let Ok(mut st) = mu.lock() {
        st.armed = true;
        st.ready = false;
        cv.notify_all();
    }
}

/// Unblock deferred post-ready `.sm75pack` background committers once the engine has completed
/// KV allocation and CUDA Graph warmup and is ready to serve `/health`.
pub fn notify_engine_ready_for_pack_commits() {
    let (mu, cv) = pack_engine_ready_gate();
    if let Ok(mut st) = mu.lock() {
        st.ready = true;
        cv.notify_all();
    }
}

/// Wait until [`notify_engine_ready_for_pack_commits`] is signaled OR cancellation fires
/// (either process-global [`is_pack_commit_cancelled`] or `local_cancel`).
///
/// When the gate was armed by `Sm75Engine` or `WorkerPool` (`reset_pack_commit_ready_gate`),
/// this waits INDEFINITELY without any auto-proceed timeout so slow cold FP8 / `DP=2` startups
/// NEVER blast D2H/NVMe during KV allocation or CUDA Graph capture. If no engine armed the
/// gate (e.g. a standalone direct runner test), it bypasses the wait immediately.
pub fn wait_for_engine_ready_or_local_cancel(local_cancel: &AtomicBool) -> bool {
    if is_pack_commit_cancelled() || local_cancel.load(Ordering::Acquire) {
        return false;
    }
    let (mu, cv) = pack_engine_ready_gate();
    let mut st = match mu.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if !st.armed {
        return !is_pack_commit_cancelled() && !local_cancel.load(Ordering::Acquire);
    }
    while !st.ready
        && !is_pack_commit_cancelled()
        && !local_cancel.load(Ordering::Acquire)
    {
        st = match cv.wait_timeout(st, Duration::from_millis(50)) {
            Ok((g, _)) => g,
            Err(p) => p.into_inner().0,
        };
    }
    !is_pack_commit_cancelled() && !local_cancel.load(Ordering::Acquire)
}

/// Backward-compatible wrapper around [`wait_for_engine_ready_or_local_cancel`].
/// Never auto-proceeds when an engine ready gate is armed.
pub fn wait_for_engine_ready_or_cancel(_fallback_timeout: Duration) -> bool {
    let never = AtomicBool::new(false);
    wait_for_engine_ready_or_local_cancel(&never)
}

/// RAII permit for a bounded background `.sm75pack` writer slot (default 2 concurrent ranks,
/// configurable via `SM75_PACK_COMMIT_CONCURRENCY` in `1..=4`).
pub struct PackCommitSlotGuard;

impl Drop for PackCommitSlotGuard {
    fn drop(&mut self) {
        let (mu, cv) = pack_commit_slots_gate();
        let mut active = match mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        *active = active.saturating_sub(1);
        cv.notify_all();
    }
}

/// Acquire a bounded process-wide `.sm75pack` writer slot (default 2 ranks concurrently post-ready
/// so 4-rank background commits finish ~2x faster while keeping bounce RAM <= 64 MiB).
/// Returns `None` immediately if global or `local_cancel` cancellation is signaled.
pub fn acquire_pack_commit_slot_with_cancel(
    local_cancel: &AtomicBool,
) -> Option<PackCommitSlotGuard> {
    let limit = pack_commit_concurrency_limit();
    let (mu, cv) = pack_commit_slots_gate();
    let mut active = match mu.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    loop {
        if is_pack_commit_cancelled() || local_cancel.load(Ordering::Acquire) {
            return None;
        }
        if *active < limit {
            *active += 1;
            return Some(PackCommitSlotGuard);
        }
        let (next, _) = match cv.wait_timeout(active, Duration::from_millis(50)) {
            Ok(r) => r,
            Err(p) => p.into_inner(),
        };
        active = next;
    }
}

/// Acquire a bounded process-wide `.sm75pack` writer slot checking global cancellation only.
pub fn acquire_pack_commit_slot_cancellable() -> Option<PackCommitSlotGuard> {
    let never = AtomicBool::new(false);
    acquire_pack_commit_slot_with_cancel(&never)
}

/// RAII completion guard for caller-owned background `.sm75pack` threads (such as
/// `Qwen4PackCommitHandle`, which owns its `JoinHandle<()>` for deterministic drop-before-`cudaFree`
/// joining) so [`wait_pending_pack_commits`] accurately observes them during clean benchmark exit
/// or graceful shutdown telemetry.
pub struct OwnedPackCommitGuard {
    done: Arc<AtomicBool>,
}

impl Drop for OwnedPackCommitGuard {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
    }
}

/// Register a caller-owned background `.sm75pack` commit thread with [`wait_pending_pack_commits`].
/// Move the returned [`OwnedPackCommitGuard`] into the background thread closure so completion is
/// recorded automatically on both normal return and unwind.
pub fn register_owned_pack_commit_guard() -> OwnedPackCommitGuard {
    let done = Arc::new(AtomicBool::new(false));
    let reg = ACTIVE_OWNED_PACK_COMMITS.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut list) = reg.lock() {
        list.retain(|f| !f.load(Ordering::Acquire));
        list.push(Arc::clone(&done));
    }
    OwnedPackCommitGuard { done }
}

/// Register a background `.sm75pack` commit thread so [`wait_pending_pack_commits`] tracks and
/// joins it cleanly during shutdown or cancellation.
pub fn register_pending_pack_commit(handle: JoinHandle<()>) {
    let reg = PENDING_PACK_COMMITS.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut list) = reg.lock() {
        list.retain(|h| !h.is_finished());
        list.push(handle);
    }
}

/// Wait up to `timeout` for all background asynchronous `.sm75pack` commit threads (both globally
/// registered and caller-owned via [`register_owned_pack_commit_guard`]) to finish.
pub fn wait_pending_pack_commits(timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        let mut remaining = 0usize;
        if let Some(reg) = PENDING_PACK_COMMITS.get() {
            let handles: Vec<JoinHandle<()>> = {
                let Ok(mut list) = reg.lock() else {
                    return false;
                };
                let mut ready = Vec::new();
                let mut still = Vec::new();
                for h in list.drain(..) {
                    if h.is_finished() {
                        ready.push(h);
                    } else {
                        still.push(h);
                    }
                }
                *list = still;
                ready
            };
            for h in handles {
                let _ = h.join();
            }
            remaining += reg.lock().map(|l| l.len()).unwrap_or(0);
        }
        if let Some(owned_reg) = ACTIVE_OWNED_PACK_COMMITS.get() {
            if let Ok(mut list) = owned_reg.lock() {
                list.retain(|f| !f.load(Ordering::Acquire));
                remaining += list.len();
            }
        }
        if remaining == 0 {
            return true;
        }
        if Instant::now() >= deadline {
            tracing::warn!(
                remaining,
                timeout_ms = timeout.as_millis() as u64,
                "timed out waiting for background .sm75pack async commits"
            );
            return false;
        }
        thread::sleep(Duration::from_millis(25));
    }
}

/// Asynchronous bounded-RAM background `.sm75pack` v2 writer (Contract C-502).
///
/// Accepts ONLY owned host `Vec<u8>` buffers copied while GPU buffers are immutable during load,
/// so the background thread holds ZERO GPU pointers or references and NEVER races with live
/// inference or `DeviceBuffer` drops. `finish_async()` returns immediately so `/health` does
/// not block on disk flush, `sync_data()`, or atomic rename.
pub struct AsyncPackWriter {
    tx: Option<mpsc::SyncSender<AsyncPackCmd>>,
    gate: Arc<AsyncStagingGate>,
    result_rx: Option<mpsc::Receiver<Result<ModelPackCommitInfo>>>,
    worker: Option<JoinHandle<()>>,
    captured: Option<Vec<CapturedPackEntry>>,
    enqueued_bytes: u64,
    enqueued_entries: usize,
    tp_rank: u32,
}

impl AsyncPackWriter {
    /// Create a lightweight zero-thread, zero-disk-I/O in-memory collector that captures all
    /// `write_*` entries into a `Vec<CapturedPackEntry>` for deferred post-ready pack commits.
    pub fn in_memory_collector(tp_rank: u32) -> Self {
        Self {
            tx: None,
            gate: Arc::new(AsyncStagingGate::new(u64::MAX / 2)),
            result_rx: None,
            worker: None,
            captured: Some(Vec::new()),
            enqueued_bytes: 0,
            enqueued_entries: 0,
            tp_rank,
        }
    }

    /// Consume an [`Self::in_memory_collector`] writer and return its captured entries.
    pub fn into_captured_entries(mut self) -> Vec<CapturedPackEntry> {
        self.captured.take().unwrap_or_default()
    }

    /// Wrap an initialized `ModelPackBuilder` in a background writer thread with bounded host RAM.
    pub fn from_builder(builder: ModelPackBuilder, staging_budget_bytes: u64) -> Result<Self> {
        let tp_rank = builder.tp_rank();
        let (tx, rx) = mpsc::sync_channel::<AsyncPackCmd>(64);
        let (res_tx, res_rx) = mpsc::channel::<Result<ModelPackCommitInfo>>();
        let gate = Arc::new(AsyncStagingGate::new(staging_budget_bytes));
        let gate_w = Arc::clone(&gate);

        let worker = thread::Builder::new()
            .name(format!("sm75-pack-commit-r{tp_rank}"))
            .spawn(move || {
                let _close_guard = AsyncStagingCloseGuard {
                    gate: Arc::clone(&gate_w),
                };
                let mut builder = builder;
                let mut first_err: Option<Sm75Error> = None;
                let mut should_commit = false;
                loop {
                    if builder.is_cancelled() {
                        should_commit = false;
                        break;
                    }
                    match rx.recv_timeout(Duration::from_millis(50)) {
                        Ok(AsyncPackCmd::WriteOwned {
                            name,
                            dtype,
                            shape,
                            precision,
                            repacked_for_sm75,
                            meta,
                            data,
                        }) => {
                            let len = data.len() as u64;
                            if builder.is_cancelled() {
                                drop(data);
                                gate_w.release(len);
                                should_commit = false;
                                break;
                            }
                            if first_err.is_none() {
                                let input = PackTensorInput {
                                    name,
                                    dtype,
                                    shape,
                                    precision,
                                    repacked_for_sm75,
                                    bs_is_humming_layout: meta.bs_is_humming_layout,
                                    scale2: meta.scale2,
                                    sqnr_fallback_flags: meta.sqnr_fallback_flags,
                                    failed_experts: meta.failed_experts,
                                    quant_kind: meta.quant_kind,
                                    data: &data,
                                };
                                if let Err(err) = builder.write_raw_tensor(&input) {
                                    first_err = Some(err);
                                }
                            }
                            drop(data);
                            gate_w.release(len);
                        }
                        Ok(AsyncPackCmd::Commit) => {
                            should_commit = !builder.is_cancelled();
                            break;
                        }
                        Ok(AsyncPackCmd::Abort) => {
                            should_commit = false;
                            break;
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
                let final_res = if !should_commit || builder.is_cancelled() {
                    drop(builder);
                    Err(Sm75Error::Loader(format!(
                        "rank {tp_rank} async .sm75pack build aborted"
                    )))
                } else if let Some(err) = first_err {
                    drop(builder);
                    Err(err)
                } else {
                    match builder.commit() {
                        Ok(info) => {
                            let fp_short = info.fingerprint_short();
                            tracing::info!(
                                rank = tp_rank,
                                fp = %fp_short,
                                entries = info.entries_written,
                                pack_mib = info.file_bytes / (1024 * 1024),
                                elapsed_ms = format_args!("{:.1}", info.elapsed_ms),
                                path = %info.path.display(),
                                "committed .sm75pack v2 cache"
                            );
                            let _ = host_malloc_trim();
                            Ok(info)
                        }
                        Err(err) => {
                            tracing::warn!(
                                rank = tp_rank,
                                error = %err,
                                "background .sm75pack v2 commit failed"
                            );
                            Err(err)
                        }
                    }
                };
                let _ = res_tx.send(final_res);
            })
            .map_err(|e| {
                Sm75Error::Loader(format!(
                    "failed to spawn background .sm75pack commit thread: {e}"
                ))
            })?;

        Ok(Self {
            tx: Some(tx),
            gate,
            result_rx: Some(res_rx),
            worker: Some(worker),
            captured: None,
            enqueued_bytes: 0,
            enqueued_entries: 0,
            tp_rank,
        })
    }

    /// Convenience constructor with default `1 GiB` per-writer staging budget.
    pub fn from_builder_default(builder: ModelPackBuilder) -> Result<Self> {
        Self::from_builder(builder, DEFAULT_ASYNC_PACK_STAGING_BUDGET_BYTES)
    }

    #[inline]
    pub fn enqueued_bytes(&self) -> u64 {
        self.enqueued_bytes
    }

    #[inline]
    pub fn enqueued_entries(&self) -> usize {
        self.enqueued_entries
    }

    /// Enqueue an owned host byte buffer for background writing (applies bounded RAM backpressure).
    /// For JSON metadata entries (`*.json`), sanitizes any legacy non-finite float `null`s before
    /// staging so unreadable metadata is never persisted.
    #[allow(clippy::too_many_arguments)]
    pub fn write_owned_tensor(
        &mut self,
        name: String,
        dtype: SafeDType,
        shape: Vec<usize>,
        precision: LayerPrecision,
        repacked_for_sm75: bool,
        meta: PackEntryMeta,
        data: Vec<u8>,
    ) -> Result<()> {
        let (shape, data) = if name.ends_with(".json") {
            if let Some(sanitized) = sanitize_json_bytes_if_needed(&data) {
                let next_shape = if shape.len() == 1 && shape[0] == data.len() {
                    vec![sanitized.len()]
                } else {
                    shape
                };
                (next_shape, sanitized)
            } else {
                (shape, data)
            }
        } else {
            (shape, data)
        };
        let len = data.len() as u64;
        if let Some(ref mut captured) = self.captured {
            captured.push(CapturedPackEntry {
                name,
                dtype,
                shape,
                precision,
                repacked_for_sm75,
                meta,
                data,
            });
            self.enqueued_bytes = self.enqueued_bytes.saturating_add(len);
            self.enqueued_entries += 1;
            return Ok(());
        }
        if !self.gate.acquire(len) {
            return Err(Sm75Error::Loader(format!(
                "rank {} async .sm75pack writer thread closed before enqueue",
                self.tp_rank
            )));
        }
        let tx = self.tx.as_ref().ok_or_else(|| {
            self.gate.release(len);
            Sm75Error::Internal("AsyncPackWriter already finished".to_string())
        })?;
        if tx
            .send(AsyncPackCmd::WriteOwned {
                name,
                dtype,
                shape,
                precision,
                repacked_for_sm75,
                meta,
                data,
            })
            .is_err()
        {
            self.gate.release(len);
            return Err(Sm75Error::Loader(format!(
                "rank {} async .sm75pack writer thread disconnected",
                self.tp_rank
            )));
        }
        self.enqueued_bytes = self.enqueued_bytes.saturating_add(len);
        self.enqueued_entries += 1;
        Ok(())
    }

    /// Serialize `meta` using [`serialize_json_finite`] (guaranteeing NaN/Inf floats are written
    /// as `0.0`, never JSON `null`) and enqueue it for background writing under `name`.
    pub fn write_meta_json<T: Serialize + ?Sized>(
        &mut self,
        name: &str,
        quant_kind: &str,
        meta: &T,
    ) -> Result<()> {
        let json_bytes = serialize_json_finite(meta)?;
        let len = json_bytes.len();
        self.write_owned_tensor(
            name.to_string(),
            SafeDType::U8,
            vec![len],
            LayerPrecision::Fp32,
            false,
            PackEntryMeta {
                bs_is_humming_layout: false,
                scale2: None,
                sqnr_fallback_flags: 0,
                failed_experts: Vec::new(),
                quant_kind: quant_kind.to_string(),
            },
            json_bytes,
        )
    }

    /// Copy `input` into an owned buffer and enqueue for background writing.
    pub fn write_raw_tensor(&mut self, input: &PackTensorInput<'_>) -> Result<()> {
        self.write_owned_tensor(
            input.name.clone(),
            input.dtype,
            input.shape.clone(),
            input.precision,
            input.repacked_for_sm75,
            input.meta(),
            input.data.to_vec(),
        )
    }

    /// Enqueue owned FP16 bytes.
    pub fn write_fp16_bytes_owned(
        &mut self,
        name: &str,
        shape: Vec<usize>,
        data: Vec<u8>,
    ) -> Result<()> {
        if data.len() % 2 != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "FP16 tensor '{name}' byte length {} is not even",
                data.len()
            )));
        }
        self.write_owned_tensor(
            name.to_string(),
            SafeDType::F16,
            shape,
            LayerPrecision::Fp16,
            false,
            PackEntryMeta {
                bs_is_humming_layout: false,
                scale2: None,
                sqnr_fallback_flags: 0,
                failed_experts: Vec::new(),
                quant_kind: "fp16".to_string(),
            },
            data,
        )
    }

    /// Copy `data` and enqueue as an FP16 tensor (mirrors `ModelPackBuilder::write_fp16_bytes`).
    pub fn write_fp16_bytes(&mut self, name: &str, shape: Vec<usize>, data: &[u8]) -> Result<()> {
        self.write_fp16_bytes_owned(name, shape, data.to_vec())
    }

    /// Move an owned NVFP4 bundle directly into the writer queue with ZERO redundant `.to_vec()` copies.
    pub fn write_nvfp4_bundle_owned(
        &mut self,
        base_name: &str,
        record: Nvfp4OwnedRecord,
    ) -> Result<()> {
        if !record.scale2.is_finite() {
            return Err(Sm75Error::InvalidConfig(format!(
                "non-finite NVFP4 scale2 ({}) for '{base_name}'",
                record.scale2
            )));
        }
        if let Some(ref s2_vec) = record.scale2_vec {
            if s2_vec.iter().any(|v| !v.is_finite()) {
                return Err(Sm75Error::InvalidConfig(format!(
                    "non-finite element in NVFP4 scale2_vec for '{base_name}'"
                )));
            }
        }
        let weight_shape = record.weight_shape;
        self.write_owned_tensor(
            format!("{base_name}.weight"),
            SafeDType::U8,
            weight_shape.clone(),
            LayerPrecision::Nvfp4,
            true,
            PackEntryMeta {
                bs_is_humming_layout: true,
                scale2: Some(record.scale2),
                sqnr_fallback_flags: 0,
                failed_experts: Vec::new(),
                quant_kind: "nvfp4_humming".to_string(),
            },
            record.weight_repacked,
        )?;
        self.write_owned_tensor(
            format!("{base_name}.weight_scale"),
            SafeDType::F8E4M3,
            record.scale_shape,
            LayerPrecision::Nvfp4,
            true,
            PackEntryMeta {
                bs_is_humming_layout: true,
                scale2: Some(record.scale2),
                sqnr_fallback_flags: 0,
                failed_experts: Vec::new(),
                quant_kind: "nvfp4_scale_humming".to_string(),
            },
            record.scale_humming,
        )?;
        if let Some(s2_vec) = record.scale2_vec {
            let s2_len = s2_vec.len();
            let s2_bytes: Vec<u8> = bytemuck::cast_slice::<f32, u8>(&s2_vec).to_vec();
            self.write_owned_tensor(
                format!("{base_name}.weight_scale_2"),
                SafeDType::F32,
                vec![s2_len],
                LayerPrecision::Fp32,
                false,
                PackEntryMeta {
                    bs_is_humming_layout: false,
                    scale2: Some(record.scale2),
                    sqnr_fallback_flags: 0,
                    failed_experts: Vec::new(),
                    quant_kind: "nvfp4_scale2_vec".to_string(),
                },
                s2_bytes,
            )?;
        }
        if let Some(vec4_bytes) = record.weight_vec4 {
            let vec4_shape = record.vec4_shape.unwrap_or(weight_shape);
            self.write_owned_tensor(
                format!("{base_name}.weight_vec4"),
                SafeDType::U8,
                vec4_shape,
                LayerPrecision::Nvfp4,
                true,
                PackEntryMeta {
                    bs_is_humming_layout: true,
                    scale2: Some(record.scale2),
                    sqnr_fallback_flags: 0,
                    failed_experts: Vec::new(),
                    quant_kind: "nvfp4_vec4".to_string(),
                },
                vec4_bytes,
            )?;
        }
        Ok(())
    }

    pub fn write_nvfp4_moe_w13_owned(
        &mut self,
        layer_idx: usize,
        record: Nvfp4OwnedRecord,
    ) -> Result<()> {
        self.write_nvfp4_bundle_owned(&format!("layers.{layer_idx}.moe.w13"), record)
    }

    pub fn write_nvfp4_moe_w2_owned(
        &mut self,
        layer_idx: usize,
        record: Nvfp4OwnedRecord,
    ) -> Result<()> {
        self.write_nvfp4_bundle_owned(&format!("layers.{layer_idx}.moe.w2"), record)
    }

    /// Copy and enqueue an NVFP4 bundle (mirrors `ModelPackBuilder::write_nvfp4_bundle`).
    /// Prefer [`Self::write_nvfp4_bundle_owned`] when caller already owns `Vec<u8>` buffers to
    /// eliminate intermediate `.to_vec()` copies.
    pub fn write_nvfp4_bundle(
        &mut self,
        base_name: &str,
        record: &Nvfp4PackedRecord<'_>,
    ) -> Result<()> {
        self.write_nvfp4_bundle_owned(
            base_name,
            Nvfp4OwnedRecord {
                weight_repacked: record.weight_repacked.to_vec(),
                weight_shape: record.weight_shape.clone(),
                scale_humming: record.scale_humming.to_vec(),
                scale_shape: record.scale_shape.clone(),
                scale2: record.scale2,
                scale2_vec: record.scale2_vec.map(|s| s.to_vec()),
                weight_vec4: record.weight_vec4.map(|v| v.to_vec()),
                vec4_shape: record.vec4_shape.clone(),
            },
        )
    }

    pub fn write_nvfp4_moe_w13(
        &mut self,
        layer_idx: usize,
        record: &Nvfp4PackedRecord<'_>,
    ) -> Result<()> {
        self.write_nvfp4_bundle(&format!("layers.{layer_idx}.moe.w13"), record)
    }

    pub fn write_nvfp4_moe_w2(
        &mut self,
        layer_idx: usize,
        record: &Nvfp4PackedRecord<'_>,
    ) -> Result<()> {
        self.write_nvfp4_bundle(&format!("layers.{layer_idx}.moe.w2"), record)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_int8_raw(
        &mut self,
        name: &str,
        qweight_flat: &[i8],
        w_scale: &[f32],
        shape_n: usize,
        shape_k: usize,
        num_experts: Option<usize>,
        bs_is_humming_layout: bool,
        sqnr_fallback_flags: u32,
        failed_experts: Vec<u16>,
    ) -> Result<()> {
        if shape_n == 0 || shape_k == 0 || shape_k % INT8_GROUP_SIZE != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "invalid INT8 Group128 shape for '{name}': n={shape_n}, k={shape_k} (require n>0, k>0, k%128==0)"
            )));
        }
        let e = num_experts.unwrap_or(1);
        if e == 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "invalid INT8 expert count 0 for '{name}'"
            )));
        }
        let expected_q = e
            .checked_mul(shape_n)
            .and_then(|x| x.checked_mul(shape_k))
            .ok_or_else(|| {
                Sm75Error::InvalidConfig(format!("INT8 qweight size overflow for '{name}'"))
            })?;
        if qweight_flat.len() != expected_q {
            return Err(Sm75Error::InvalidConfig(format!(
                "INT8 qweight length mismatch for '{name}': expected {expected_q}, got {}",
                qweight_flat.len()
            )));
        }
        let num_groups = shape_k / INT8_GROUP_SIZE;
        let expected_s = e
            .checked_mul(num_groups)
            .and_then(|x| x.checked_mul(shape_n))
            .ok_or_else(|| {
                Sm75Error::InvalidConfig(format!("INT8 w_scale size overflow for '{name}'"))
            })?;
        if w_scale.len() != expected_s {
            return Err(Sm75Error::InvalidConfig(format!(
                "INT8 w_scale length mismatch for '{name}': expected {expected_s}, got {}",
                w_scale.len()
            )));
        }
        let k_packs = shape_k / INT8_PACK_K;
        let (q_shape, s_shape, q_kind, s_kind) = match num_experts {
            Some(exp_cnt) => (
                vec![exp_cnt, k_packs, shape_n, INT8_PACK_K],
                vec![exp_cnt, num_groups, shape_n],
                "int8_g128_expert_flat",
                "int8_g128_expert_scale",
            ),
            None => (
                vec![k_packs, shape_n, INT8_PACK_K],
                vec![num_groups, shape_n],
                "int8_g128_flat",
                "int8_g128_scale",
            ),
        };
        self.write_owned_tensor(
            format!("{name}.qweight_flat"),
            SafeDType::I8,
            q_shape,
            LayerPrecision::Fp8,
            true,
            PackEntryMeta {
                bs_is_humming_layout,
                scale2: None,
                sqnr_fallback_flags,
                failed_experts: failed_experts.clone(),
                quant_kind: q_kind.to_string(),
            },
            bytemuck::cast_slice(qweight_flat).to_vec(),
        )?;
        self.write_owned_tensor(
            format!("{name}.w_scale"),
            SafeDType::F32,
            s_shape,
            LayerPrecision::Fp32,
            true,
            PackEntryMeta {
                bs_is_humming_layout,
                scale2: None,
                sqnr_fallback_flags,
                failed_experts,
                quant_kind: s_kind.to_string(),
            },
            bytemuck::cast_slice(w_scale).to_vec(),
        )
    }

    /// Commit either asynchronously (post-ready, returns immediately) or synchronously based on `async_commit`.
    pub fn commit_by_policy(self, async_commit: bool) -> Result<u64> {
        if async_commit {
            self.finish_async()
        } else {
            self.finish_sync().map(|info| info.file_bytes)
        }
    }

    /// Enqueue a Dual-FP16 cache entry (`dual_fp16.l{layer_idx}.t{tag}`).
    pub fn write_dual_fp16_owned(
        &mut self,
        layer_idx: usize,
        tag: u8,
        data: Vec<u8>,
    ) -> Result<()> {
        let name = format!("{DUAL_FP16_PACK_PREFIX}l{layer_idx}.t{tag}");
        let elems = data.len() / 2;
        self.write_fp16_bytes_owned(&name, vec![elems], data)
    }

    /// Enqueue a speculative drafter metadata JSON blob (`spec.{kind}.meta.json`).
    pub fn write_spec_meta_json_owned(&mut self, kind: &str, json_bytes: Vec<u8>) -> Result<()> {
        let name = format!("{SPEC_PACK_PREFIX}{kind}.meta.json");
        let len = json_bytes.len();
        self.write_owned_tensor(
            name,
            SafeDType::U8,
            vec![len],
            LayerPrecision::Fp32,
            false,
            PackEntryMeta {
                bs_is_humming_layout: false,
                scale2: None,
                sqnr_fallback_flags: 0,
                failed_experts: Vec::new(),
                quant_kind: format!("spec_{kind}_meta_json"),
            },
            json_bytes,
        )
    }

    /// Trigger asynchronous background `flush + sync_data + atomic rename` and return immediately
    /// without blocking initial `/health` readiness!
    pub fn finish_async(mut self) -> Result<u64> {
        let bytes = self.enqueued_bytes;
        if let Some(tx) = self.tx.take() {
            tx.send(AsyncPackCmd::Commit).map_err(|_| {
                Sm75Error::Loader(format!(
                    "rank {} async .sm75pack writer disconnected before commit",
                    self.tp_rank
                ))
            })?;
        }
        self.result_rx.take();
        if let Some(worker) = self.worker.take() {
            register_pending_pack_commit(worker);
        }
        Ok(bytes)
    }

    /// Synchronously wait for the background writer to finish commit & atomic rename.
    pub fn finish_sync(mut self) -> Result<ModelPackCommitInfo> {
        if let Some(tx) = self.tx.take() {
            tx.send(AsyncPackCmd::Commit).map_err(|_| {
                Sm75Error::Loader(format!(
                    "rank {} async .sm75pack writer disconnected before sync commit",
                    self.tp_rank
                ))
            })?;
        }
        let rx = self.result_rx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        match rx.and_then(|r| r.recv().ok()) {
            Some(res) => res,
            None => Err(Sm75Error::Loader(format!(
                "rank {} async .sm75pack writer returned no commit result",
                self.tp_rank
            ))),
        }
    }
}

impl Drop for AsyncPackWriter {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(AsyncPackCmd::Abort);
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Fast streaming `.sm75pack` v2 hydrator using positional `pread_parallel`,
/// `PinnedRing` DMA transfers, and Cgroup-aware trailing `POSIX_FADV_DONTNEED`.
pub struct ModelPackHydrator {
    path: PathBuf,
    reader: Sm75PackReader,
    fingerprint_short: String,
    pread_threads: usize,
    keep_pagecache: bool,
    started_at: Instant,
}

impl std::fmt::Debug for ModelPackHydrator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelPackHydrator")
            .field("path", &self.path)
            .field("fingerprint_short", &self.fingerprint_short)
            .field("entries", &self.reader.entries().len())
            .field("pread_threads", &self.pread_threads)
            .field("keep_pagecache", &self.keep_pagecache)
            .finish()
    }
}

impl ModelPackHydrator {
    /// Open and validate a rank `.sm75pack` v2 file using default `pread` threads and page-cache policy.
    pub fn open_and_validate(
        path: impl AsRef<Path>,
        expected_fingerprint: [u8; 32],
        tp_rank: u32,
        topology: ParallelTopology,
    ) -> Result<Self> {
        Self::open_and_validate_with_options(
            path,
            expected_fingerprint,
            tp_rank,
            topology,
            default_pread_threads(),
            should_keep_pagecache_from_env(),
        )
    }

    /// Explicit-options variant of `open_and_validate` (avoids process-global env reads).
    pub fn open_and_validate_with_options(
        path: impl AsRef<Path>,
        expected_fingerprint: [u8; 32],
        tp_rank: u32,
        topology: ParallelTopology,
        pread_threads: usize,
        keep_pagecache: bool,
    ) -> Result<Self> {
        let started_at = Instant::now();
        let path_buf = path.as_ref().to_path_buf();
        let reader =
            Sm75PackReader::open_and_validate(&path_buf, expected_fingerprint, tp_rank, topology)?;
        reader.advise_sequential();
        touch_pack_lru(&path_buf);
        let full_hex = sha256_hex(&reader.header().fingerprint_sha256);
        let fingerprint_short = full_hex[..16].to_string();
        Ok(Self {
            path: path_buf,
            reader,
            fingerprint_short,
            pread_threads: pread_threads.max(1),
            keep_pagecache,
            started_at,
        })
    }

    /// Attempt to open a cached rank pack matching `spec` + `key`.
    /// Returns `Ok(None)` on cache miss, `PackCacheMode::Off`/`Rebuild`, or stale/corrupt pack
    /// (emitting a structured warning) so callers can transparently fall back to cold Safetensors
    /// loading and rebuild the pack.
    pub fn try_open_for_spec(
        spec: &ModelPackSpec,
        key: &ModelPackKey,
        tp_rank: u32,
    ) -> Result<Option<Self>> {
        if !PackCacheMode::from_env().allows_read() {
            return Ok(None);
        }
        let path = spec.rank_pack_path(key, tp_rank);
        if !path.is_file() {
            return Ok(None);
        }
        match Self::open_and_validate(&path, key.digest_sha256(), tp_rank, spec.topology) {
            Ok(hydrator) => Ok(Some(hydrator)),
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    tp_rank,
                    expected_fp = %key.short_hex(),
                    error = %err,
                    "ignoring stale or invalid .sm75pack cache; will rebuild from safetensors"
                );
                Ok(None)
            }
        }
    }

    /// Check if this pack carries any cached speculative drafter entries (`spec.{kind}.meta.json`).
    pub fn has_spec_drafter_meta(&self, kind: &str) -> bool {
        self.has_tensor(&format!("{SPEC_PACK_PREFIX}{kind}.meta.json"))
    }

    /// Read an optional speculative drafter metadata JSON blob (`spec.{kind}.meta.json`).
    pub fn read_spec_meta_json(&self, kind: &str) -> Option<Vec<u8>> {
        let key = format!("{SPEC_PACK_PREFIX}{kind}.meta.json");
        if !self.has_tensor(&key) {
            return None;
        }
        self.read_tensor_to_vec(&key).ok()
    }

    /// Read and deserialize a JSON metadata entry (`name`), automatically recovering from legacy
    /// non-finite float `null`s (such as `min_sqnr_db: null`).
    pub fn read_meta_json<T: serde::de::DeserializeOwned>(&self, name: &str) -> Result<T> {
        let bytes = self.read_tensor_to_vec(name)?;
        deserialize_json_with_null_f32_recovery(&bytes)
    }

    /// Check if this pack contains any cached Dual-FP16 entries (`dual_fp16.*`).
    pub fn has_dual_fp16_entries(&self) -> bool {
        self.reader
            .entries()
            .iter()
            .any(|e| e.name.starts_with(DUAL_FP16_PACK_PREFIX))
    }

    pub fn pack_path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &Sm75PackHeader {
        self.reader.header()
    }

    pub fn entries(&self) -> &[Sm75PackEntry] {
        self.reader.entries()
    }

    pub fn entry(&self, name: &str) -> Option<&Sm75PackEntry> {
        self.reader.entry(name)
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.reader.entry(name).is_some()
    }

    pub fn fingerprint_short(&self) -> &str {
        &self.fingerprint_short
    }

    pub fn verify_payload_checksum(&self) -> Result<()> {
        self.reader.verify_payload_checksum()
    }

    /// Read a named tensor into `dst` using parallel positional `pread` for large tensors.
    pub fn read_tensor_into(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        let entry = self
            .reader
            .entry(name)
            .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing entry '{name}'")))?;
        if dst.len() as u64 != entry.payload_len {
            return Err(Sm75Error::Loader(format!(
                ".sm75pack entry '{name}' length mismatch: dst={} B vs entry={} B",
                dst.len(),
                entry.payload_len
            )));
        }
        let file_off = self.reader.entry_file_offset(entry)?;
        pread_parallel(&self.reader, file_off, dst, self.pread_threads)
    }

    /// Allocate a `Vec<u8>` and fill it from `name` using `pread_parallel`.
    pub fn read_tensor_to_vec(&self, name: &str) -> Result<Vec<u8>> {
        let entry = self
            .reader
            .entry(name)
            .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing entry '{name}'")))?;
        let mut out = vec![0u8; entry.payload_len as usize];
        let file_off = self.reader.entry_file_offset(entry)?;
        pread_parallel(&self.reader, file_off, &mut out, self.pread_threads)?;
        Ok(out)
    }

    /// Stream a single named tensor from `.sm75pack` straight into GPU VRAM via `pread_parallel`
    /// and `PinnedRing`, draining in-flight DMA before returning.
    pub fn stream_tensor_to_gpu(
        &self,
        name: &str,
        runtime: &Arc<CudaRuntime>,
        pinned_ring: &mut PinnedRing,
        stream: &CudaStream,
    ) -> Result<(DeviceBuffer, Sm75PackEntry)> {
        let entry = self
            .reader
            .entry(name)
            .cloned()
            .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing entry '{name}'")))?;
        let entry_file_offset = self.reader.entry_file_offset(&entry)?;
        let entry_len = entry.payload_len as usize;
        let mut dst = runtime.alloc_device(entry_len)?;
        let drop_pagecache = is_pagecache_drop_recommended(entry.payload_len, self.keep_pagecache);
        let mut tail_cursor = entry_file_offset;

        let stream_res: Result<()> = (|| {
            if entry_len == 0 {
                return Ok(());
            }
            let chunk_cap = pinned_ring.slot_bytes();
            let mut rel = 0usize;
            while rel < entry_len {
                let take = (entry_len - rel).min(chunk_cap);
                let slot_idx = pinned_ring.acquire_next_slot()?;
                let chunk_off = entry_file_offset
                    .checked_add(rel as u64)
                    .ok_or_else(|| Sm75Error::Loader(".sm75pack tensor offset overflow".to_string()))?;
                {
                    let slot_mut = pinned_ring.slot_mut_slice(slot_idx)?;
                    pread_parallel(
                        &self.reader,
                        chunk_off,
                        &mut slot_mut[..take],
                        self.pread_threads,
                    )?;
                }
                {
                    let slot_ro = pinned_ring.slot_slice(slot_idx)?;
                    let dst_ptr =
                        unsafe { (dst.as_mut_ptr() as *mut u8).add(rel) as *mut std::ffi::c_void };
                    unsafe {
                        runtime.memcpy_h2d_async(dst_ptr, &slot_ro[..take], stream)?;
                    }
                }
                pinned_ring.mark_submitted(slot_idx, stream)?;
                rel += take;

                if drop_pagecache {
                    let safe_end = chunk_off.saturating_add(take as u64) & !(PAGE_BYTES_U64 - 1);
                    if safe_end.saturating_sub(tail_cursor) >= HYDRATE_DONTNEED_BATCH_BYTES {
                        self.reader
                            .advise_dontneed_range(tail_cursor, safe_end - tail_cursor);
                        tail_cursor = safe_end;
                    }
                }
            }
            Ok(())
        })();

        let wait_res = pinned_ring.wait_all();
        let sync_res = stream.synchronize();
        stream_res?;
        wait_res?;
        sync_res?;

        if drop_pagecache {
            let entry_end = entry_file_offset.saturating_add(entry.payload_len);
            if entry_end > tail_cursor {
                self.reader
                    .advise_dontneed_range(tail_cursor, entry_end - tail_cursor);
            }
        }
        Ok((dst, entry))
    }

    /// Stream every tensor in this rank pack into GPU memory via `StreamingWeightLoader`,
    /// applying Cgroup-aware trailing `POSIX_FADV_DONTNEED`, and emit `PackCacheStatus`.
    pub fn stream_all_to_gpu(
        &self,
        runtime: &Arc<CudaRuntime>,
        pinned_ring: &mut PinnedRing,
        stream: &CudaStream,
    ) -> Result<(HashMap<String, LoadedGpuTensor>, StreamLoadStats, PackCacheStatus)> {
        let (tensors, stats) = StreamingWeightLoader::stream_from_pack_with_options(
            &self.reader,
            runtime,
            pinned_ring,
            stream,
            self.pread_threads,
            self.keep_pagecache,
        )?;
        let status = self.build_hit_status(stats.bytes_transferred);
        Ok((tensors, stats, status))
    }

    /// Apply trailing `POSIX_FADV_DONTNEED` over the payload (when cgroup policy recommends it)
    /// and return a `sm75_core::PackCacheStatus` summarizing the warm hydration.
    pub fn finish_and_status(&self, bytes_loaded: u64) -> PackCacheStatus {
        if is_pagecache_drop_recommended(self.reader.header().payload_len, self.keep_pagecache) {
            self.reader.advise_dontneed_payload();
        }
        self.build_hit_status(bytes_loaded)
    }

    fn build_hit_status(&self, bytes_loaded: u64) -> PackCacheStatus {
        let load_ms = self.started_at.elapsed().as_secs_f64() * 1000.0;
        PackCacheStatus {
            hit: true,
            fingerprint_short: self.fingerprint_short.clone(),
            load_ms,
            pack_bytes: bytes_loaded,
        }
    }
}

/// Construct a `PackCacheStatus` recording a cold-load cache miss.
pub fn pack_cache_miss_status(fingerprint_short: &str, load_ms: f64, pack_bytes: u64) -> PackCacheStatus {
    PackCacheStatus {
        hit: false,
        fingerprint_short: fingerprint_short.to_string(),
        load_ms,
        pack_bytes,
    }
}

/// Zero-GPU, millisecond-scale `.sm75pack` v2 header summary consumed by `sm75-rt plan`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelPackSummary {
    pub path: String,
    pub format_version: u32,
    pub tp_rank: u32,
    pub tp_size: u32,
    pub ep_size: u32,
    pub dcp_size: u32,
    pub repacked_for_sm75: bool,
    pub has_payload_checksum: bool,
    pub fingerprint_sha256: String,
    pub fingerprint_short: String,
    pub tensor_count: usize,
    pub total_payload_bytes: u64,
    pub file_bytes: u64,
    pub nvfp4_tensor_count: usize,
    pub nvfp4_vec4_tensor_count: usize,
    pub int8_tensor_count: usize,
    pub fp8_tensor_count: usize,
    pub fp16_or_bf16_tensor_count: usize,
    pub fp32_tensor_count: usize,
    pub humming_layout_tensor_count: usize,
    pub sqnr_fallback_tensor_count: usize,
    pub failed_expert_entry_count: usize,
    #[serde(default)]
    pub model_name: Option<String>,
    #[serde(default)]
    pub arch: Option<String>,
    #[serde(default)]
    pub precision_mode: Option<String>,
}

/// Probe a `.sm75pack` v2 file header + JSON manifest with zero GPU allocations and zero
/// tensor payload reads.
pub fn probe_model_pack_summary(pack_path: impl AsRef<Path>) -> Result<ModelPackSummary> {
    let path = pack_path.as_ref();
    let (header, manifest) = Sm75PackReader::validate_pack_header(path, None, None, None)?;
    let file_bytes = std::fs::metadata(path)
        .map_err(|e| Sm75Error::Loader(format!("failed to stat .sm75pack {}: {e}", path.display())))?
        .len();
    let fingerprint_sha256 = sha256_hex(&header.fingerprint_sha256);
    let fingerprint_short = fingerprint_sha256[..16].to_string();

    let mut nvfp4_tensor_count = 0usize;
    let mut nvfp4_vec4_tensor_count = 0usize;
    let mut int8_tensor_count = 0usize;
    let mut fp8_tensor_count = 0usize;
    let mut fp16_or_bf16_tensor_count = 0usize;
    let mut fp32_tensor_count = 0usize;
    let mut humming_layout_tensor_count = 0usize;
    let mut sqnr_fallback_tensor_count = 0usize;
    let mut failed_expert_entry_count = 0usize;

    for e in &manifest.entries {
        if e.bs_is_humming_layout {
            humming_layout_tensor_count += 1;
        }
        if e.sqnr_fallback_flags != 0 {
            sqnr_fallback_tensor_count += 1;
        }
        if !e.failed_experts.is_empty() {
            failed_expert_entry_count += 1;
        }
        let kind_lower = e.quant_kind.to_ascii_lowercase();
        if kind_lower.contains("vec4") {
            nvfp4_vec4_tensor_count += 1;
        }
        if e.dtype == SafeDType::I8 || kind_lower.starts_with("int8") {
            int8_tensor_count += 1;
        } else {
            match e.precision {
                LayerPrecision::Nvfp4 => nvfp4_tensor_count += 1,
                LayerPrecision::Fp8 => fp8_tensor_count += 1,
                LayerPrecision::Fp16 | LayerPrecision::Bf16 => fp16_or_bf16_tensor_count += 1,
                LayerPrecision::Fp32 => fp32_tensor_count += 1,
            }
        }
    }

    Ok(ModelPackSummary {
        path: path.display().to_string(),
        format_version: header.format_version,
        tp_rank: header.tp_rank,
        tp_size: header.tp_size,
        ep_size: header.ep_size,
        dcp_size: header.dcp_size,
        repacked_for_sm75: header.is_repacked_sm75(),
        has_payload_checksum: header.has_payload_checksum(),
        fingerprint_sha256,
        fingerprint_short,
        tensor_count: manifest.entry_count(),
        total_payload_bytes: manifest.total_payload_bytes(),
        file_bytes,
        nvfp4_tensor_count,
        nvfp4_vec4_tensor_count,
        int8_tensor_count,
        fp8_tensor_count,
        fp16_or_bf16_tensor_count,
        fp32_tensor_count,
        humming_layout_tensor_count,
        sqnr_fallback_tensor_count,
        failed_expert_entry_count,
        model_name: manifest.model_name,
        arch: manifest.arch,
        precision_mode: manifest.precision_mode,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant_int8::quantize_fp16_to_int8_g128_flat;
    use crate::real_weights::f32_to_f16_bits_clamped;
    use crate::safetensors::encode_safetensors_bytes;
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

    fn unique_tmp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "sm75_model_pack_{tag}_{}_{nanos}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn resolve_cache_dir_and_key_invalidation_on_vision_and_knobs() {
        let model_dir = unique_tmp_dir("key_test");
        std::fs::write(model_dir.join("config.json"), br#"{"hidden_size":2048}"#).unwrap();
        let shard = encode_safetensors_bytes(
            &[("model.norm.weight", SafeDType::F16, &[4], &[0u8; 8])],
            None,
        );
        std::fs::write(model_dir.join("model.safetensors"), &shard).unwrap();

        assert_eq!(
            resolve_pack_cache_dir_with(&model_dir, None),
            model_dir.join(DEFAULT_PACK_CACHE_SUBDIR)
        );
        assert_eq!(
            resolve_pack_cache_dir_with(&model_dir, Some("  /fast/nvme/packs  ")),
            PathBuf::from("/fast/nvme/packs")
        );
        assert!(pack_cache_disabled_value(Some("0")));
        assert!(pack_cache_disabled_value(Some("OFF")));
        assert!(!pack_cache_disabled_value(None));
        assert!(!pack_cache_disabled_value(Some("1")));

        let mut cfg = Sm75Config::default();
        cfg.model_path = model_dir.display().to_string();
        cfg.vision_enabled = true;
        let spec_on = ModelPackSpec::from_config(&cfg, 2, true, false);
        let key_on = compute_model_pack_key(&spec_on).unwrap();

        // Toggling `vision_enabled` (`off <-> ephemeral <-> resident`) MUST keep identical target
        // pack fingerprint (ViT weights are never stored in `.sm75pack`).
        let mut spec_off = spec_on.clone();
        spec_off.vision_enabled = false;
        let key_off = compute_model_pack_key(&spec_off).unwrap();
        assert_eq!(key_on.digest_sha256(), key_off.digest_sha256());
        assert_eq!(key_on.short_hex().len(), 16);
        assert!(key_on.pack_filename(0).starts_with("rank0-"));
        assert!(key_on.pack_filename(0).ends_with(".sm75pack"));

        // Toggling `spec_mode: off <-> dflash2` or `dspark` MUST keep identical target pack
        // fingerprint (external draft dirs are never packed into target `.sm75pack`).
        let mut cfg_dflash = cfg.clone();
        cfg_dflash.spec_mode = SpecMode::DFlash2 {
            draft_model_path: "/nonexistent/dflash2".to_string(),
            num_spec_tokens: 7,
            block_size: 8,
        };
        let spec_dflash = ModelPackSpec::from_config(&cfg_dflash, 2, true, false);
        assert!(spec_dflash.draft_dir.is_none());
        assert_eq!(
            key_on.digest_sha256(),
            compute_model_pack_key(&spec_dflash).unwrap().digest_sha256()
        );

        let mut cfg_dspark = cfg.clone();
        cfg_dspark.spec_mode = SpecMode::DSpark {
            draft_model_path: "/nonexistent/dspark".to_string(),
            num_spec_tokens: 7,
            block_size: 7,
            confidence_alpha: 1.0,
            markov_rank: 256,
        };
        let spec_dspark = ModelPackSpec::from_config(&cfg_dspark, 2, true, false);
        assert!(spec_dspark.draft_dir.is_none());
        assert_eq!(
            key_on.digest_sha256(),
            compute_model_pack_key(&spec_dspark).unwrap().digest_sha256()
        );

        // Pure-FP16 canonicalization zeroes `int8_sqnr_min_db` & `has_humming_int8` on Qwen4-NVFP4
        // (zero churn across SQNR knob tweaks), while PRESERVING them on Qwen4-FP8 (routed MoE INT8).
        let mut cfg_nvfp4 = cfg.clone();
        cfg_nvfp4.arch = ModelArch::Qwen4Moe35BA3B;
        cfg_nvfp4.quant = QuantScheme::Nvfp4Mixed;
        cfg_nvfp4.dense_quant = sm75_core::DenseQuantMode::Fp16;
        cfg_nvfp4.lm_head_quant = sm75_core::LmHeadQuantMode::Fp16;
        cfg_nvfp4.int8_sqnr_min_db = 42.0;
        let spec_nvfp4_a = ModelPackSpec::from_config(&cfg_nvfp4, 2, true, true);
        assert_eq!(spec_nvfp4_a.int8_sqnr_min_db, 0.0);
        assert!(!spec_nvfp4_a.has_humming_int8);
        assert!(!spec_nvfp4_a.decode_w8a8);

        let mut cfg_q4_fp8 = cfg_nvfp4.clone();
        cfg_q4_fp8.quant = QuantScheme::Fp8;
        let spec_q4_fp8_a = ModelPackSpec::from_config(&cfg_q4_fp8, 2, true, true);
        assert_eq!(spec_q4_fp8_a.int8_sqnr_min_db, 42.0);
        assert!(spec_q4_fp8_a.has_humming_int8);
        assert!(!spec_q4_fp8_a.decode_w8a8);
        cfg_q4_fp8.int8_sqnr_min_db = 35.0;
        let spec_q4_fp8_b = ModelPackSpec::from_config(&cfg_q4_fp8, 2, true, false);
        assert_ne!(
            compute_model_pack_key(&spec_q4_fp8_a).unwrap().digest_sha256(),
            compute_model_pack_key(&spec_q4_fp8_b).unwrap().digest_sha256(),
            "Qwen4-FP8 pure-FP16 dense packs MUST preserve int8_sqnr_min_db sensitivity for routed MoE"
        );

        let mut spec_abi = spec_on.clone();
        spec_abi.humming_abi_version = 3;
        assert_ne!(
            key_on.digest_sha256(),
            compute_model_pack_key(&spec_abi).unwrap().digest_sha256()
        );

        let _ = std::fs::remove_dir_all(&model_dir);
    }

    #[test]
    fn pack_commit_cancel_flag_aborts_and_deletes_tmp_and_owned_nvfp4_roundtrips() {
        let model_dir = unique_tmp_dir("cancel_owned");
        std::fs::write(model_dir.join("config.json"), br#"{"hidden_size":2048}"#).unwrap();
        let shard = encode_safetensors_bytes(
            &[("model.norm.weight", SafeDType::F16, &[4], &[0u8; 8])],
            None,
        );
        std::fs::write(model_dir.join("model.safetensors"), &shard).unwrap();

        let mut cfg = Sm75Config::default();
        cfg.model_path = model_dir.display().to_string();
        let spec = ModelPackSpec::from_config(&cfg, 2, true, false);
        let key = compute_model_pack_key(&spec).unwrap();

        // 1. Cancellation aborts in-flight builder and deletes its partial `.tmp-*` file.
        let local_cancel = Arc::new(AtomicBool::new(false));
        let mut builder = ModelPackBuilder::begin_for_spec(&spec, &key, 0, 4096)
            .unwrap()
            .with_cancel_flag(Arc::clone(&local_cancel));
        builder
            .write_fp16_bytes("t0", vec![4], &[0u8; 8])
            .unwrap();
        local_cancel.store(true, Ordering::Release);
        assert!(builder.commit().is_err());
        assert!(!spec.rank_pack_path(&key, 0).exists());
        let leftover_tmps: Vec<_> = std::fs::read_dir(&spec.cache_dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp-"))
            .collect();
        assert!(leftover_tmps.is_empty(), "cancelled commit left .tmp-* files behind");

        // 2. Owned NVFP4 bundle writes zero-copy and hydrates identically; collector works in-memory.
        let mut collector = AsyncPackWriter::in_memory_collector(0);
        collector
            .write_nvfp4_moe_w13_owned(
                0,
                Nvfp4OwnedRecord {
                    weight_repacked: vec![0xAA; 64],
                    weight_shape: vec![64],
                    scale_humming: vec![0x38; 16],
                    scale_shape: vec![16],
                    scale2: 0.5,
                    scale2_vec: Some(vec![0.5, 0.25]),
                    weight_vec4: Some(vec![0x55; 64]),
                    vec4_shape: Some(vec![64]),
                },
            )
            .unwrap();
        let entries = collector.into_captured_entries();
        assert_eq!(entries.len(), 4);
        assert_eq!(entries[0].name, "layers.0.moe.w13.weight");
        assert_eq!(entries[2].name, "layers.0.moe.w13.weight_scale_2");
        assert_eq!(entries[3].name, "layers.0.moe.w13.weight_vec4");

        let _ = std::fs::remove_dir_all(&model_dir);
    }

    #[test]
    fn model_pack_build_hydrate_and_probe_summary_roundtrip() {
        let model_dir = unique_tmp_dir("roundtrip");
        std::fs::write(model_dir.join("config.json"), br#"{"hidden_size":2048}"#).unwrap();
        let shard = encode_safetensors_bytes(
            &[("model.norm.weight", SafeDType::F16, &[4], &[0u8; 8])],
            None,
        );
        std::fs::write(model_dir.join("model.safetensors"), &shard).unwrap();

        let mut cfg = Sm75Config::default();
        cfg.model_path = model_dir.display().to_string();
        cfg.topology = ParallelTopology {
            tp: 4,
            ep: 4,
            dcp: 2,
            dp: 1,
        };
        let spec = ModelPackSpec::from_config(&cfg, 2, true, false).with_payload_checksum(true);
        let key = compute_model_pack_key(&spec).unwrap();

        let w13_repacked: Vec<u8> = (0..256).map(|i| (i & 0xFF) as u8).collect();
        let w13_scale: Vec<u8> = vec![0x38; 64];
        let w13_vec4: Vec<u8> = (0..256).map(|i| (255 - (i & 0xFF)) as u8).collect();
        let w13_scale2 = [0.5f32, 0.25f32];

        let src_f16: Vec<u16> = (0..(64 * 128))
            .map(|i| f32_to_f16_bits_clamped(((i % 37) as f32 - 18.0) * 0.05))
            .collect();
        let q_dense = quantize_fp16_to_int8_g128_flat(&src_f16, 64, 128, true, 30.0).unwrap();
        let fp16_norm: Vec<u16> = vec![0x3C00; 32];

        let mut builder = ModelPackBuilder::begin_for_spec(&spec, &key, 0, 8192).unwrap();
        builder
            .write_nvfp4_moe_w13(
                0,
                &Nvfp4PackedRecord {
                    weight_repacked: &w13_repacked,
                    weight_shape: vec![2, 128],
                    scale_humming: &w13_scale,
                    scale_shape: vec![64],
                    scale2: 0.5,
                    scale2_vec: Some(&w13_scale2),
                    weight_vec4: Some(&w13_vec4),
                    vec4_shape: Some(vec![2, 128]),
                },
            )
            .unwrap();
        builder
            .write_int8_weight("layers.0.linear_attn.in_proj_qkvz", &q_dense)
            .unwrap();
        builder
            .write_int8_raw(
                "layers.1.mlp.experts",
                &vec![1i8; 2 * 64 * 128],
                &vec![0.1f32; 2 * 64],
                64,
                128,
                Some(2),
                true,
                1,
                vec![1],
            )
            .unwrap();
        builder
            .write_fp16_tensor("model.norm.weight", vec![32], &fp16_norm)
            .unwrap();
        let info = builder.commit().unwrap();
        assert_eq!(info.entries_written, 9);
        assert_eq!(info.fingerprint_short(), key.short_hex());
        assert!(info.path.is_file());

        // Zero-GPU header probe summary.
        let summary = probe_model_pack_summary(&info.path).unwrap();
        assert_eq!(summary.format_version, 2);
        assert_eq!(summary.tp_rank, 0);
        assert_eq!(summary.tp_size, 4);
        assert_eq!(summary.ep_size, 4);
        assert_eq!(summary.dcp_size, 2);
        assert_eq!(summary.model_name.as_deref(), Some("Qwen4-35B-A3B-NVFP4"));
        assert_eq!(summary.arch.as_deref(), Some("qwen4_moe_35b_a3b"));
        assert_eq!(summary.precision_mode.as_deref(), Some("fp16_quality"));
        assert_eq!(summary.tensor_count, 9);
        assert_eq!(summary.nvfp4_vec4_tensor_count, 1);
        assert_eq!(summary.int8_tensor_count, 4);
        assert_eq!(summary.fp16_or_bf16_tensor_count, 1);
        assert_eq!(summary.fp32_tensor_count, 1);
        assert_eq!(summary.sqnr_fallback_tensor_count, 2);
        assert_eq!(summary.failed_expert_entry_count, 2);

        // V3: Opening a pack built with `dcp=2` under runtime `dcp=1` MUST succeed (dcp excluded!).
        let topo_dcp1 = ParallelTopology {
            dcp: 1,
            ..spec.topology
        };
        let _hydrator_dcp1 = ModelPackHydrator::open_and_validate_with_options(
            &info.path,
            key.digest_sha256(),
            0,
            topo_dcp1,
            2,
            true,
        )
        .unwrap();

        // Hydration + checksum + streaming to MockCpu GPU via PinnedRing.
        let hydrator = ModelPackHydrator::open_and_validate_with_options(
            &info.path,
            key.digest_sha256(),
            0,
            spec.topology,
            2,
            true,
        )
        .unwrap();
        hydrator.verify_payload_checksum().unwrap();
        assert_eq!(hydrator.read_tensor_to_vec("layers.0.moe.w13.weight_vec4").unwrap(), w13_vec4);

        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut ring = PinnedRing::double_buffered(&rt, 4096).unwrap();

        let (d_w13, meta_w13) = hydrator
            .stream_tensor_to_gpu("layers.0.moe.w13.weight", &rt, &mut ring, &stream)
            .unwrap();
        assert_eq!(meta_w13.quant_kind, "nvfp4_humming");
        let mut check_w13 = vec![0u8; w13_repacked.len()];
        d_w13.copy_to_host(&mut check_w13).unwrap();
        assert_eq!(check_w13, w13_repacked);

        let (all_gpu, stats, status) = hydrator.stream_all_to_gpu(&rt, &mut ring, &stream).unwrap();
        assert_eq!(stats.tensors_loaded, 9);
        assert!(status.hit);
        assert_eq!(status.fingerprint_short, key.short_hex());
        assert_eq!(status.pack_bytes, stats.bytes_transferred);
        assert!(all_gpu.contains_key("layers.0.linear_attn.in_proj_qkvz.qweight_flat"));

        let miss = pack_cache_miss_status(key.short_hex(), 12.5, 0);
        assert!(!miss.hit);
        assert_eq!(miss.load_ms, 12.5);

        let _ = std::fs::remove_dir_all(&model_dir);
    }

    #[test]
    fn async_pack_writer_dual_fp16_and_spec_entries_roundtrip() {
        let model_dir = unique_tmp_dir("async_roundtrip");
        std::fs::write(model_dir.join("config.json"), br#"{"hidden_size":2048}"#).unwrap();
        let shard = encode_safetensors_bytes(
            &[("model.norm.weight", SafeDType::F16, &[4], &[0u8; 8])],
            None,
        );
        std::fs::write(model_dir.join("model.safetensors"), &shard).unwrap();

        let mut cfg = Sm75Config::default();
        cfg.model_path = model_dir.display().to_string();
        let spec = ModelPackSpec::from_config(&cfg, 2, true, false);
        let key = compute_model_pack_key(&spec).unwrap();

        let builder = ModelPackBuilder::begin_for_spec(&spec, &key, 0, 4096).unwrap();
        let mut async_w = AsyncPackWriter::from_builder(builder, 64 * 1024 * 1024).unwrap();
        async_w
            .write_dual_fp16_owned(0, 7, vec![0x3Cu8; 64])
            .unwrap();
        async_w
            .write_spec_meta_json_owned("mtp4", br#"{"schema":1}"#.to_vec())
            .unwrap();
        let queued = async_w.finish_async().unwrap();
        assert!(queued >= 64);
        assert!(wait_pending_pack_commits(Duration::from_secs(10)));

        let pack_path = spec.rank_pack_path(&key, 0);
        assert!(pack_path.is_file());
        let hydrator = ModelPackHydrator::open_and_validate_with_options(
            &pack_path,
            key.digest_sha256(),
            0,
            spec.topology,
            2,
            true,
        )
        .unwrap();
        assert!(hydrator.has_dual_fp16_entries());
        assert!(hydrator.has_spec_drafter_meta("mtp4"));
        assert_eq!(
            hydrator.read_spec_meta_json("mtp4").as_deref(),
            Some(&br#"{"schema":1}"#[..])
        );

        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut ring = crate::plan::default_pack_pinned_ring(&rt).unwrap();
        assert_eq!(ring.num_slots(), crate::plan::DEFAULT_PACK_RING_SLOTS);
        let (all_gpu, stats, status) = hydrator.stream_all_to_gpu(&rt, &mut ring, &stream).unwrap();
        assert_eq!(stats.tensors_loaded, 2);
        assert!(status.hit);
        assert!(all_gpu.contains_key("dual_fp16.l0.t7"));

        assert_eq!(PackCacheMode::parse(Some("readonly")), PackCacheMode::ReadOnly);
        assert_eq!(PackCacheMode::parse(Some("rebuild")), PackCacheMode::Rebuild);
        assert!(PackCacheMode::ReadOnly.allows_read());
        assert!(!PackCacheMode::ReadOnly.allows_write());
        assert!(!PackCacheMode::Rebuild.allows_read());
        assert!(PackCacheMode::Rebuild.allows_write());

        // AsyncStagingGate wakes immediately when closed while blocked (no deadlock on worker panic/exit).
        let gate = Arc::new(AsyncStagingGate::new(16 * 1024 * 1024));
        assert!(gate.acquire(16 * 1024 * 1024));
        let gate_bg = Arc::clone(&gate);
        let waiter = thread::spawn(move || gate_bg.acquire(1024));
        thread::sleep(Duration::from_millis(20));
        gate.close();
        assert!(!waiter.join().unwrap());
        assert!(!gate.acquire(0));

        // AsyncPackWriter::write_int8_raw mirrors ModelPackBuilder checked-mul shape validation.
        let builder2 = ModelPackBuilder::begin_for_spec(&spec, &key, 1, 4096).unwrap();
        let mut async_w2 = AsyncPackWriter::from_builder(builder2, 64 * 1024 * 1024).unwrap();
        assert!(async_w2
            .write_int8_raw("bad.e0", &[], &[], 4, 128, Some(0), true, 0, Vec::new())
            .is_err());
        assert!(async_w2
            .write_int8_raw("bad.qlen", &[0i8; 4], &[1.0f32; 4], 4, 128, None, true, 0, Vec::new())
            .is_err());
        assert!(async_w2
            .write_int8_raw("bad.slen", &[0i8; 512], &[1.0f32; 2], 4, 128, None, true, 0, Vec::new())
            .is_err());
        assert!(async_w2
            .write_int8_raw(
                "bad.overflow",
                &[],
                &[],
                usize::MAX,
                128,
                Some(2),
                true,
                0,
                Vec::new()
            )
            .is_err());
        drop(async_w2);

        let _ = std::fs::remove_dir_all(&model_dir);
    }

    #[test]
    fn model_pack_key_binary_fingerprints_layout_flags_and_null_safe_meta_json() {
        #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
        struct FakeQwen4Meta {
            min_sqnr_db: f32,
            sqnr_sum_db: f64,
            k_scale: f32,
            opt_tag: Option<String>,
        }

        let model_dir = unique_tmp_dir("v2_meta_hardening");
        std::fs::write(model_dir.join("config.json"), br#"{"hidden_size":2048}"#).unwrap();
        let shard = encode_safetensors_bytes(
            &[("model.norm.weight", SafeDType::F16, &[4], &[0u8; 8])],
            None,
        );
        std::fs::write(model_dir.join("model.safetensors"), &shard).unwrap();

        let mut cfg = Sm75Config::default();
        cfg.model_path = model_dir.display().to_string();
        let flags_a = PackLayoutFlags::new(2).with_skinny_vec4(true);
        let flags_b = flags_a.with_lm_head_qpn4(true);

        let spec_base = ModelPackSpec::from_config(&cfg, 2, true, false);
        let spec_flags_a = spec_base.clone().with_layout_flags(flags_a);
        let spec_flags_b = spec_base.clone().with_layout_flags(flags_b);
        let spec_aot = spec_flags_a
            .clone()
            .with_aot_binary_fingerprint(Some("4096:aaaa".to_string()));
        let spec_hum = spec_aot
            .clone()
            .with_humming_binary_fingerprint(Some("8192:bbbb".to_string()));

        let k_base = compute_model_pack_key(&spec_base).unwrap();
        let k_a = compute_model_pack_key(&spec_flags_a).unwrap();
        let k_b = compute_model_pack_key(&spec_flags_b).unwrap();
        let k_aot = compute_model_pack_key(&spec_aot).unwrap();
        let k_hum = compute_model_pack_key(&spec_hum).unwrap();

        assert_ne!(k_base.digest_sha256(), k_a.digest_sha256());
        assert_ne!(k_a.digest_sha256(), k_b.digest_sha256());
        // V3: `.so` binary fingerprints MUST NOT invalidate warm `.sm75pack` weight caches!
        assert_eq!(k_a.digest_sha256(), k_aot.digest_sha256());
        assert_eq!(k_aot.digest_sha256(), k_hum.digest_sha256());
        assert_eq!(k_hum.aot_binary_fingerprint(), Some("4096:aaaa"));
        assert_eq!(k_hum.humming_binary_fingerprint(), Some("8192:bbbb"));
        assert_eq!(k_hum.layout_flags(), Some(flags_a));

        // ModelPackBuilder::write_meta_json never emits JSON null for Inf/NaN floats,
        // and write_raw_tensor sanitizes legacy JSON payloads containing `"min_sqnr_db":null`.
        let mut builder = ModelPackBuilder::begin_for_spec(&spec_hum, &k_hum, 0, 4096).unwrap();
        let bad_meta = FakeQwen4Meta {
            min_sqnr_db: f32::INFINITY,
            sqnr_sum_db: f64::NAN,
            k_scale: f32::NEG_INFINITY,
            opt_tag: None,
        };
        builder
            .write_meta_json("__qwen4_pack_meta__.json", "qwen4_pack_meta_v1", &bad_meta)
            .unwrap();
        let legacy_null_json = serde_json::to_vec(&bad_meta).unwrap();
        assert!(
            std::str::from_utf8(&legacy_null_json)
                .unwrap()
                .contains("\"min_sqnr_db\":null")
        );
        builder
            .write_raw_tensor(&PackTensorInput {
                name: "__legacy_meta__.json".to_string(),
                dtype: SafeDType::U8,
                shape: vec![legacy_null_json.len()],
                precision: LayerPrecision::Fp32,
                repacked_for_sm75: false,
                bs_is_humming_layout: false,
                scale2: None,
                sqnr_fallback_flags: 0,
                failed_experts: Vec::new(),
                quant_kind: "legacy_meta".to_string(),
                data: &legacy_null_json,
            })
            .unwrap();
        let info = builder.commit().unwrap();

        let hydrator = ModelPackHydrator::open_and_validate_with_options(
            &info.path,
            k_hum.digest_sha256(),
            0,
            spec_hum.topology,
            2,
            true,
        )
        .unwrap();
        let raw_written = hydrator.read_tensor_to_vec("__qwen4_pack_meta__.json").unwrap();
        let direct: FakeQwen4Meta = serde_json::from_slice(&raw_written).unwrap();
        assert_eq!(direct.min_sqnr_db, 0.0);
        assert_eq!(direct.sqnr_sum_db, 0.0);
        assert_eq!(direct.k_scale, 0.0);
        assert_eq!(direct.opt_tag, None);

        let via_helper: FakeQwen4Meta = hydrator.read_meta_json("__qwen4_pack_meta__.json").unwrap();
        assert_eq!(via_helper, direct);

        let legacy_sanitized_raw = hydrator.read_tensor_to_vec("__legacy_meta__.json").unwrap();
        let legacy_direct: FakeQwen4Meta = serde_json::from_slice(&legacy_sanitized_raw).unwrap();
        assert_eq!(legacy_direct.min_sqnr_db, 0.0);
        assert_eq!(legacy_direct.sqnr_sum_db, 0.0);
        assert_eq!(legacy_direct.k_scale, 0.0);
        assert_eq!(legacy_direct.opt_tag, None);

        let _ = std::fs::remove_dir_all(&model_dir);
    }
}
