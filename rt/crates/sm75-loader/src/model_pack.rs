//! High-level Qwen4 / Qwen3.8 model weight pre-packing and fast hydration built on
//! `.sm75pack` v2 (`SM75PK02`), `AtomicPackTarget`, `PackCacheKey`, `pread_parallel`,
//! `PinnedRing`, and Cgroup-aware trailing `POSIX_FADV_DONTNEED`.
//!
//! Designed for thin integration by `qwen4_full.rs` and `qwen35.rs` to compress warm
//! restarts from `21-75 s` down to `< 10 s`, plus zero-GPU header probing (`probe_model_pack_summary`)
//! for `sm75-rt plan`.

use crate::cache::{AtomicPackTarget, PackCacheKey};
use crate::pack::{PackEntryMeta, PackTensorInput, Sm75PackEntry, Sm75PackHeader, Sm75PackReader, StreamingSm75PackWriter};
use crate::plan::{
    default_pread_threads, is_pagecache_drop_recommended, pread_parallel,
    should_keep_pagecache_from_env, LoadedGpuTensor, StreamLoadStats, StreamingWeightLoader,
};
use crate::quant_int8::{QuantInt8ExpertBank, QuantInt8Weight, INT8_GROUP_SIZE, INT8_PACK_K};
use crate::recipe::LayerPrecision;
use crate::safetensors::SafeDType;
use crate::sha256::{sha256_hex, Sha256};
use serde::{Deserialize, Serialize};
use sm75_core::{
    ModelArch, PackCacheStatus, ParallelTopology, Result, Sm75Config, Sm75Error, SpecMode,
};
use sm75_cuda::{CudaRuntime, CudaStream, DeviceBuffer, PinnedRing};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Default subdirectory under `<model_dir>` when `$SM75_PACK_CACHE_DIR` is unset.
pub const DEFAULT_PACK_CACHE_SUBDIR: &str = ".sm75pack_cache";
/// Default environment variable overriding the `.sm75pack` cache directory.
pub const ENV_SM75_PACK_CACHE_DIR: &str = "SM75_PACK_CACHE_DIR";
/// Environment variable controlling pack cache enablement (`0|off|false|no` disables).
pub const ENV_SM75_PACK_CACHE: &str = "SM75_PACK_CACHE";
/// Trailing page-aligned `POSIX_FADV_DONTNEED` batch threshold (`16 MiB`).
const HYDRATE_DONTNEED_BATCH_BYTES: u64 = 16 * 1024 * 1024;
const PAGE_BYTES_U64: u64 = 4096;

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
    match spec_mode {
        SpecMode::DFlash2 {
            draft_model_path, ..
        }
        | SpecMode::DSpark {
            draft_model_path, ..
        } => {
            let trimmed = draft_model_path.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(PathBuf::from(trimmed))
            }
        }
        SpecMode::Off | SpecMode::Mtp { .. } => None,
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
        let cache_dir = resolve_pack_cache_dir(&model_dir);
        Self {
            model_dir,
            cache_dir,
            model_arch: model_arch_tag(cfg.arch).to_string(),
            topology: cfg.topology,
            humming_abi_version,
            dense_quant: cfg.dense_quant.as_str().to_string(),
            lm_head_quant: cfg.lm_head_quant.as_str().to_string(),
            int8_sqnr_min_db: cfg.int8_sqnr_min_db,
            has_humming_int8,
            decode_w8a8,
            vision_enabled: cfg.vision_enabled,
            draft_dir: draft_dir_from_spec_mode(&cfg.spec_mode),
            compute_payload_checksum: false,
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

    pub fn rank_pack_path(&self, key: &ModelPackKey, tp_rank: u32) -> PathBuf {
        self.cache_dir.join(key.pack_filename(tp_rank))
    }
}

/// Deterministic model pack cache key wrapping `PackCacheKey` and folding `vision_enabled`
/// into the final SHA-256 digest so toggling `SM75_VISION=0/1` invalidates the cache safely.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelPackKey {
    base: PackCacheKey,
    vision_enabled: bool,
    digest_sha256: [u8; 32],
    digest_hex: String,
    short_hex: String,
}

impl ModelPackKey {
    /// Wrap a `PackCacheKey` with `vision_enabled` to produce the final composite digest.
    pub fn from_base_key(base: PackCacheKey, vision_enabled: bool) -> Self {
        let mut h = Sha256::new();
        h.update(b"SM75_MODEL_PACK_KEY_V2\0");
        h.update(&base.digest_sha256());
        h.update(&[u8::from(vision_enabled)]);
        let digest_sha256 = h.finalize();
        let digest_hex = sha256_hex(&digest_sha256);
        let short_hex = digest_hex[..16].to_string();
        Self {
            base,
            vision_enabled,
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
}

/// Compute a deterministic `ModelPackKey` from `ModelPackSpec` via `PackCacheKey::from_model_dir`.
pub fn compute_model_pack_key(spec: &ModelPackSpec) -> Result<ModelPackKey> {
    let base = PackCacheKey::from_model_dir(
        &spec.model_dir,
        spec.model_arch.clone(),
        spec.topology,
        spec.humming_abi_version,
        spec.dense_quant.clone(),
        spec.lm_head_quant.clone(),
        spec.int8_sqnr_min_db,
        spec.has_humming_int8,
        spec.decode_w8a8,
        spec.draft_dir.as_deref(),
    )?;
    Ok(ModelPackKey::from_base_key(base, spec.vision_enabled))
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

/// Single-rank streaming `.sm75pack` v2 builder backed by `AtomicPackTarget`
/// (exclusive `.lock`, disk preflight, `.tmp-<pid>` write, atomic rename on commit).
pub struct ModelPackBuilder {
    target: Option<AtomicPackTarget>,
    writer: Option<StreamingSm75PackWriter>,
    tp_rank: u32,
    started_at: Instant,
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
            target: Some(target),
            writer: Some(writer),
            tp_rank,
            started_at: Instant::now(),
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
            target: Some(target),
            writer: Some(writer),
            tp_rank,
            started_at: Instant::now(),
        }))
    }

    pub fn begin_for_spec(
        spec: &ModelPackSpec,
        key: &ModelPackKey,
        tp_rank: u32,
        estimated_bytes: u64,
    ) -> Result<Self> {
        let path = spec.rank_pack_path(key, tp_rank);
        Self::begin(
            path,
            estimated_bytes,
            tp_rank,
            spec.topology,
            key.digest_sha256(),
            spec.compute_payload_checksum,
        )
    }

    pub fn try_begin_for_spec(
        spec: &ModelPackSpec,
        key: &ModelPackKey,
        tp_rank: u32,
        estimated_bytes: u64,
    ) -> Result<Option<Self>> {
        let path = spec.rank_pack_path(key, tp_rank);
        Self::try_begin(
            path,
            estimated_bytes,
            tp_rank,
            spec.topology,
            key.digest_sha256(),
            spec.compute_payload_checksum,
        )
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
    pub fn write_raw_tensor(&mut self, input: &PackTensorInput<'_>) -> Result<()> {
        self.writer_mut()?.write_tensor(input)?;
        Ok(())
    }

    /// Write a pre-repacked NVFP4 tensor bundle (`weight`, `scale_humming`, optional `scale2_vec`,
    /// and optional `weight_vec4` for Skinny NVFP4 MoE).
    pub fn write_nvfp4_bundle(
        &mut self,
        base_name: &str,
        record: &Nvfp4PackedRecord<'_>,
    ) -> Result<()> {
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
    /// Returns `Ok(None)` on cache miss or stale/corrupt pack (emitting a structured warning)
    /// so callers can transparently fall back to cold Safetensors loading and rebuild the pack.
    pub fn try_open_for_spec(
        spec: &ModelPackSpec,
        key: &ModelPackKey,
        tp_rank: u32,
    ) -> Result<Option<Self>> {
        if pack_cache_disabled_from_env() {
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

        let mut spec_off = spec_on.clone();
        spec_off.vision_enabled = false;
        let key_off = compute_model_pack_key(&spec_off).unwrap();
        assert_ne!(key_on.digest_sha256(), key_off.digest_sha256());
        assert_eq!(key_on.short_hex().len(), 16);
        assert!(key_on.pack_filename(0).starts_with("rank0-"));
        assert!(key_on.pack_filename(0).ends_with(".sm75pack"));

        let mut spec_abi = spec_on.clone();
        spec_abi.humming_abi_version = 3;
        assert_ne!(
            key_on.digest_sha256(),
            compute_model_pack_key(&spec_abi).unwrap().digest_sha256()
        );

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
        assert!(info.path.is_file());

        // Zero-GPU header probe summary.
        let summary = probe_model_pack_summary(&info.path).unwrap();
        assert_eq!(summary.format_version, 2);
        assert_eq!(summary.tp_rank, 0);
        assert_eq!(summary.tp_size, 4);
        assert_eq!(summary.ep_size, 4);
        assert_eq!(summary.dcp_size, 2);
        assert_eq!(summary.tensor_count, 9);
        assert_eq!(summary.nvfp4_vec4_tensor_count, 1);
        assert_eq!(summary.int8_tensor_count, 4);
        assert_eq!(summary.fp16_or_bf16_tensor_count, 1);
        assert_eq!(summary.fp32_tensor_count, 1);
        assert_eq!(summary.sqnr_fallback_tensor_count, 2);
        assert_eq!(summary.failed_expert_entry_count, 2);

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
}
