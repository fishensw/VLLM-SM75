//! Zero-GPU, read-only pre-launch capacity planner (`sm75-rt plan [--json]`).
//!
//! Scans real `safetensors` shard headers (via `sm75_models::auto_detect_checkpoint`) and
//! optional `.sm75pack` v2 (`SM75PK02`) headers (zero tensor payload reads), combines them
//! with `EngineTopologyPlan` (`sm75-kvcache/src/capacity.rs`), and prints per-rank weights,
//! workspace, draft checkpoint, ViT, and KV budgets, the exact `vision_enabled=true vs false`
//! VRAM delta (`+0.96 GiB`), and recommended concurrency tiers.

use clap::Args;
use sm75_core::hw::HostTopology;
use sm75_core::tuning::{
    CliEmitMode, DebugOverrides, EffectiveRuntimeConfig, HardwareTopologyProfile, RtTuningConfig,
};
use sm75_core::{
    estimate_runtime_vram_overhead_bytes, ModelArch, Sm75Config, Sm75Error,
    MAX_MUSE_SWA_RING_SLOTS, MUSE_SWA_RING_CAP,
};
use sm75_engine::EngineTopologyPlan;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;
const T10_16GIB_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const TITAN_24GIB_BYTES: u64 = 24 * 1024 * 1024 * 1024;
const VIT_FOOTPRINT_BYTES: u64 = (0.96 * GIB_F64) as u64;

// Wire constants mirrored from `sm75-loader/src/pack.rs` (since `sm75-rt` has no direct
// `sm75-loader` dependency in `Cargo.toml`).
const SM75PACK_MAGIC_V2: &[u8; 8] = b"SM75PK02";
const SM75PACK_MAGIC_V1: &[u8; 8] = b"SM75PK01";
const SM75PACK_FORMAT_VERSION_V2: u32 = 2;
const SM75PACK_HEADER_BYTES: usize = 192;
const SM75PACK_RESERVED_HEADER_BYTES: usize = 1_048_576;
const SM75PACK_SECTION_ALIGN: u64 = 4096;
const SM75PACK_PAYLOAD_ALIGN: u64 = 256;

#[derive(Debug, Clone, Args)]
pub struct PlanArgs {
    /// Optional explicit `.sm75pack` file or cache directory to inspect (zero-GPU header probe).
    #[arg(long, value_name = "PATH")]
    pub pack: Option<PathBuf>,

    /// Per-GPU VRAM override in GiB (defaults to 16.0 GiB Tesla T10).
    #[arg(long, default_value_t = 16.0)]
    pub vram_gib: f64,

    /// Fail with `"fits": false` and non-zero exit code instead of falling back to 24 GiB VRAM.
    #[arg(long, default_value_t = false)]
    pub no_fallback: bool,

    /// Emit machine-readable JSON plan (directly consumable by Ultra console).
    #[arg(long, default_value_t = false)]
    pub json: bool,

    /// Include full reproducibility manifest (GPU props, HostTopology, AOT manifest hash, config fingerprint).
    #[arg(long, default_value_t = false)]
    pub manifest: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackHeaderSummary {
    pub path: String,
    pub format_version: u32,
    pub tp_rank: u32,
    pub tp_size: u32,
    pub ep_size: u32,
    pub dcp_size: u32,
    pub repacked_for_sm75: bool,
    pub has_payload_checksum: bool,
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
    pub sqnr_fallback_tensor_count: usize,
    pub failed_expert_entry_count: usize,
}

impl PackHeaderSummary {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "path": self.path,
            "format_version": self.format_version,
            "tp_rank": self.tp_rank,
            "tp_size": self.tp_size,
            "ep_size": self.ep_size,
            "dcp_size": self.dcp_size,
            "repacked_for_sm75": self.repacked_for_sm75,
            "has_payload_checksum": self.has_payload_checksum,
            "fingerprint_short": self.fingerprint_short,
            "tensor_count": self.tensor_count,
            "total_payload_bytes": self.total_payload_bytes,
            "file_bytes": self.file_bytes,
            "nvfp4_tensor_count": self.nvfp4_tensor_count,
            "nvfp4_vec4_tensor_count": self.nvfp4_vec4_tensor_count,
            "int8_tensor_count": self.int8_tensor_count,
            "fp8_tensor_count": self.fp8_tensor_count,
            "fp16_or_bf16_tensor_count": self.fp16_or_bf16_tensor_count,
            "fp32_tensor_count": self.fp32_tensor_count,
            "sqnr_fallback_tensor_count": self.sqnr_fallback_tensor_count,
            "failed_expert_entry_count": self.failed_expert_entry_count,
        })
    }
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

fn hex_prefix_8(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(16);
    for &b in bytes.iter().take(8) {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Zero-GPU, millisecond-scale `.sm75pack` v2 header & JSON manifest probe.
pub fn probe_pack_header_summary(path: &Path) -> Result<PackHeaderSummary, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("failed to open .sm75pack {}: {e}", path.display()))?;
    let file_bytes = file
        .metadata()
        .map_err(|e| format!("failed to stat .sm75pack {}: {e}", path.display()))?
        .len();
    if file_bytes < SM75PACK_RESERVED_HEADER_BYTES as u64 {
        return Err(format!(
            ".sm75pack truncated ({file_bytes} < {SM75PACK_RESERVED_HEADER_BYTES} B)"
        ));
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("seek failed: {e}"))?;
    let mut hdr = [0u8; SM75PACK_HEADER_BYTES];
    file.read_exact(&mut hdr)
        .map_err(|e| format!("failed to read .sm75pack header: {e}"))?;

    let magic = &hdr[0..8];
    if magic == SM75PACK_MAGIC_V1 {
        return Err(
            "legacy .sm75pack v1 (SM75PK01) is unsupported; rebuild cache as SM75PK02".to_string(),
        );
    }
    if magic != SM75PACK_MAGIC_V2 {
        return Err(format!("invalid .sm75pack magic: expected SM75PK02, got {magic:?}"));
    }
    let format_version = read_u32_le(&hdr, 8);
    if format_version != SM75PACK_FORMAT_VERSION_V2 {
        return Err(format!(
            "unsupported .sm75pack format_version={format_version} (expected {SM75PACK_FORMAT_VERSION_V2})"
        ));
    }
    let flags = read_u32_le(&hdr, 12);
    let tp_rank = read_u32_le(&hdr, 16);
    let tp_size = read_u32_le(&hdr, 20);
    let ep_size = read_u32_le(&hdr, 24);
    let dcp_size = read_u32_le(&hdr, 28);
    let fingerprint_short = hex_prefix_8(&hdr[32..64]);
    let manifest_offset = read_u64_le(&hdr, 64);
    let manifest_len = read_u64_le(&hdr, 72);
    let payload_offset = read_u64_le(&hdr, 80);
    let payload_len = read_u64_le(&hdr, 88);

    let max_manifest = (SM75PACK_RESERVED_HEADER_BYTES - SM75PACK_HEADER_BYTES) as u64;
    if manifest_offset != SM75PACK_HEADER_BYTES as u64
        || manifest_len == 0
        || manifest_len > max_manifest
    {
        return Err(format!(
            "invalid .sm75pack manifest bounds (offset={manifest_offset}, len={manifest_len})"
        ));
    }
    if payload_offset < SM75PACK_RESERVED_HEADER_BYTES as u64
        || payload_offset % SM75PACK_SECTION_ALIGN != 0
    {
        return Err(format!("invalid .sm75pack payload_offset={payload_offset}"));
    }
    let p_end = payload_offset
        .checked_add(payload_len)
        .ok_or_else(|| ".sm75pack payload size overflow".to_string())?;
    if p_end > file_bytes {
        return Err(format!(
            ".sm75pack truncated payload ({p_end} > {file_bytes})"
        ));
    }

    let mut manifest_bytes = vec![0u8; manifest_len as usize];
    file.read_exact(&mut manifest_bytes)
        .map_err(|e| format!("failed to read .sm75pack manifest: {e}"))?;
    let val: serde_json::Value = serde_json::from_slice(&manifest_bytes)
        .map_err(|e| format!("invalid .sm75pack manifest JSON: {e}"))?;
    let entries = val
        .get("entries")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ".sm75pack manifest missing 'entries' array".to_string())?;

    let mut total_payload_bytes = 0u64;
    let mut nvfp4_tensor_count = 0usize;
    let mut nvfp4_vec4_tensor_count = 0usize;
    let mut int8_tensor_count = 0usize;
    let mut fp8_tensor_count = 0usize;
    let mut fp16_or_bf16_tensor_count = 0usize;
    let mut fp32_tensor_count = 0usize;
    let mut sqnr_fallback_tensor_count = 0usize;
    let mut failed_expert_entry_count = 0usize;

    for e in entries {
        let e_off = e.get("payload_offset").and_then(|v| v.as_u64()).unwrap_or(0);
        let e_len = e.get("payload_len").and_then(|v| v.as_u64()).unwrap_or(0);
        if e_off % SM75PACK_PAYLOAD_ALIGN != 0 {
            return Err(format!(".sm75pack entry offset {e_off} is not 256B-aligned"));
        }
        if e_off
            .checked_add(e_len)
            .map_or(true, |end| end > payload_len)
        {
            return Err(".sm75pack entry exceeds payload bounds".to_string());
        }
        total_payload_bytes = total_payload_bytes.saturating_add(e_len);
        if e.get("sqnr_fallback_flags")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            != 0
        {
            sqnr_fallback_tensor_count += 1;
        }
        if e.get("failed_experts")
            .and_then(|v| v.as_array())
            .is_some_and(|a| !a.is_empty())
        {
            failed_expert_entry_count += 1;
        }
        let dtype = e.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
        let precision = e.get("precision").and_then(|v| v.as_str()).unwrap_or("");
        let quant_kind = e
            .get("quant_kind")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if quant_kind.contains("vec4") {
            nvfp4_vec4_tensor_count += 1;
        }
        if dtype == "I8" || quant_kind.starts_with("int8") {
            int8_tensor_count += 1;
        } else {
            match precision {
                "nvfp4" => nvfp4_tensor_count += 1,
                "fp8" => fp8_tensor_count += 1,
                "fp16" | "bf16" => fp16_or_bf16_tensor_count += 1,
                "fp32" => fp32_tensor_count += 1,
                _ => {}
            }
        }
    }

    Ok(PackHeaderSummary {
        path: path.display().to_string(),
        format_version,
        tp_rank,
        tp_size,
        ep_size,
        dcp_size,
        repacked_for_sm75: (flags & 1) != 0,
        has_payload_checksum: (flags & 2) != 0,
        fingerprint_short,
        tensor_count: entries.len(),
        total_payload_bytes,
        file_bytes,
        nvfp4_tensor_count,
        nvfp4_vec4_tensor_count,
        int8_tensor_count,
        fp8_tensor_count,
        fp16_or_bf16_tensor_count,
        fp32_tensor_count,
        sqnr_fallback_tensor_count,
        failed_expert_entry_count,
    })
}

fn scan_safetensors_disk_bytes(dir: &Path) -> (usize, u64) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return (0, 0);
    };
    let mut count = 0usize;
    let mut bytes = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        let is_st = p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));
        if !is_st {
            continue;
        }
        if let Ok(meta) = std::fs::metadata(&p) {
            if meta.is_file() {
                count += 1;
                bytes = bytes.saturating_add(meta.len());
            }
        }
    }
    (count, bytes)
}

fn collect_pack_candidates(args: &PlanArgs, model_dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let root = if let Some(ref explicit) = args.pack {
        explicit.clone()
    } else if let Ok(env_dir) = std::env::var("SM75_PACK_CACHE_DIR") {
        if !env_dir.trim().is_empty() {
            PathBuf::from(env_dir.trim())
        } else {
            model_dir.join(".sm75pack_cache")
        }
    } else {
        model_dir.join(".sm75pack_cache")
    };

    if root.is_file() {
        out.push(root);
        return out;
    }
    if root.is_dir() {
        if let Ok(entries) = std::fs::read_dir(&root) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) == Some("sm75pack") && p.is_file() {
                    out.push(p);
                }
            }
        }
        out.sort();
    }
    out
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn bytes_to_gib_r2(bytes: u64) -> f64 {
    round2((bytes as f64) / GIB_F64)
}

fn draft_dir_from_cfg(cfg: &Sm75Config) -> Option<PathBuf> {
    match &cfg.spec_mode {
        sm75_core::SpecMode::DFlash2 {
            draft_model_path, ..
        }
        | sm75_core::SpecMode::DSpark {
            draft_model_path, ..
        } if !draft_model_path.trim().is_empty() => Some(PathBuf::from(draft_model_path)),
        _ => None,
    }
}

enum PlanOutcome {
    Fits(EngineTopologyPlan),
    Fallback24Gib(EngineTopologyPlan),
    DoesNotFit(String),
}

fn plan_with_fallback(
    cfg: &Sm75Config,
    vram_bytes: u64,
    no_fallback: bool,
) -> Result<PlanOutcome, String> {
    match EngineTopologyPlan::from_config_with_gpu_mem(cfg, vram_bytes) {
        Ok(p) => Ok(PlanOutcome::Fits(p)),
        Err(Sm75Error::OutOfKvBlocks(msg)) if no_fallback || vram_bytes >= TITAN_24GIB_BYTES => {
            Ok(PlanOutcome::DoesNotFit(msg))
        }
        Err(Sm75Error::OutOfKvBlocks(orig_msg)) => {
            match EngineTopologyPlan::from_config_with_gpu_mem(cfg, TITAN_24GIB_BYTES) {
                Ok(p) => Ok(PlanOutcome::Fallback24Gib(p)),
                Err(Sm75Error::OutOfKvBlocks(fb_msg)) => Ok(PlanOutcome::DoesNotFit(format!(
                    "{orig_msg}; 24 GiB fallback also failed: {fb_msg}"
                ))),
                Err(e) => Err(e.to_string()),
            }
        }
        Err(e) => Err(e.to_string()),
    }
}

fn concurrency_recommendations(total_kv_tokens: u64, effective_max_model_len: u32) -> serde_json::Value {
    let conc_at = |ctx: u64| -> f64 {
        if ctx == 0 {
            0.0
        } else {
            round2((total_kv_tokens as f64) / (ctx as f64))
        }
    };
    serde_json::json!({
        "at_effective_max_model_len": conc_at(effective_max_model_len as u64),
        "at_32k": conc_at(32_768),
        "at_64k": conc_at(65_536),
        "at_131k": conc_at(131_072),
    })
}

const HUMMING_BK_MUSE_NVFP4: u32 = 64;
const NATIVE_1M_CONTEXT_TOKENS: u64 = 1_048_576;
pub(crate) const PREFILL_CHUNK_12K_TOKENS: u32 = 12_288;
const PREFILL_CHUNK_8K_24G_TP2_TOKENS: u32 = 8_192;
const PREFILL_CHUNK_FALLBACK_TOKENS: u32 = 5_120;
const PREFILL_CHUNK_TIGHT_2K_TOKENS: u32 = 2_048;
const PREFILL_CHUNK_MUSE_SWA_LOCKED_TOKENS: u32 = 2_048;
const PREFILL_CHUNK_12K_MIN_KV_BYTES_PER_RANK: u64 = 1024 * 1024 * 1024;
const PREFILL_CHUNK_8K_MIN_KV_BYTES_PER_RANK: u64 = 4 * 1024 * 1024 * 1024;
const PREFILL_CHUNK_5K_MIN_KV_BYTES_PER_RANK: u64 = 2 * 1024 * 1024 * 1024;
const VRAM_20GIB_THRESHOLD_BYTES: u64 = 20 * 1024 * 1024 * 1024;
const VRAM_12GIB_TIGHT_THRESHOLD_BYTES: u64 = 12 * 1024 * 1024 * 1024;

fn configured_ssd_cache_dir(cfg: &Sm75Config) -> Option<String> {
    cfg.ssd_cache
        .ssd_cache_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

pub(crate) fn resolve_vision_residency_mode_label(cfg: &Sm75Config) -> &'static str {
    if !cfg.vision_enabled {
        "disabled"
    } else if matches!(
        cfg.vision_mode.trim().to_ascii_lowercase().as_str(),
        "resident" | "eager"
    ) {
        "resident"
    } else {
        sm75_vision::parse_vision_residency_mode_env().as_str()
    }
}

pub(crate) fn resolve_prefill_chunk_tokens_for_vram(
    cfg: &Sm75Config,
    active_plan: Option<&EngineTopologyPlan>,
    vram_bytes: u64,
) -> u32 {
    if cfg.arch == ModelArch::MuseGlimmer15_30B {
        return PREFILL_CHUNK_MUSE_SWA_LOCKED_TOKENS;
    }
    let mode = cfg.prefill_chunk_12k_mode.trim().to_ascii_lowercase();
    let explicit_12k = matches!(mode.as_str(), "1" | "true" | "on" | "yes");
    let explicit_off = matches!(mode.as_str(), "0" | "false" | "off" | "no");
    let auto_12k = mode == "auto" || mode.is_empty();
    let headroom_12k_ok = active_plan.is_some_and(|p| {
        p.total_gpu_kv_tokens_per_island >= PREFILL_CHUNK_12K_TOKENS as u64
            && p.estimated_kv_bytes_per_rank >= PREFILL_CHUNK_12K_MIN_KV_BYTES_PER_RANK
    });
    if cfg.arch == ModelArch::Qwen4Moe35BA3B
        && cfg.topology.tp >= 4
        && (explicit_12k || (auto_12k && headroom_12k_ok))
    {
        return PREFILL_CHUNK_12K_TOKENS;
    }
    if !explicit_off
        && cfg.arch == ModelArch::Qwen4Moe35BA3B
        && cfg.topology.tp == 2
        && vram_bytes >= VRAM_20GIB_THRESHOLD_BYTES
        && active_plan.is_some_and(|p| {
            p.estimated_kv_bytes_per_rank >= PREFILL_CHUNK_8K_MIN_KV_BYTES_PER_RANK
        })
    {
        return PREFILL_CHUNK_8K_24G_TP2_TOKENS;
    }
    let is_tight_kv = active_plan
        .is_some_and(|p| p.estimated_kv_bytes_per_rank < PREFILL_CHUNK_5K_MIN_KV_BYTES_PER_RANK)
        || (active_plan.is_none() && vram_bytes <= VRAM_12GIB_TIGHT_THRESHOLD_BYTES);
    if is_tight_kv {
        PREFILL_CHUNK_TIGHT_2K_TOKENS
    } else {
        PREFILL_CHUNK_FALLBACK_TOKENS
    }
}

pub(crate) fn resolve_prefill_chunk_tokens(
    cfg: &Sm75Config,
    active_plan: Option<&EngineTopologyPlan>,
) -> u32 {
    let vram_bytes = active_plan
        .map(|p| p.total_gpu_mem_bytes_per_rank)
        .unwrap_or(T10_16GIB_BYTES);
    resolve_prefill_chunk_tokens_for_vram(cfg, active_plan, vram_bytes)
}

fn build_plan_effective_tuning(
    cfg: &Sm75Config,
    effective_vram_bytes: u64,
    host_topo: &HostTopology,
) -> EffectiveRuntimeConfig {
    let gpus = cfg.topology.world_size().max(1);
    let mut hw = HardwareTopologyProfile::from_host_topology(host_topo);
    hw.visible_gpus = gpus;
    hw.device_ids = (0..gpus as i32).collect();
    hw.per_gpu_vram_bytes = effective_vram_bytes;
    hw.has_nccl = gpus > 1;
    let mut tuning: RtTuningConfig = cfg.tuning.clone();
    tuning.model_path = cfg.model_path.clone();
    tuning.served_model_name = cfg.served_model_name.clone();
    tuning.tp = Some(cfg.topology.tp);
    tuning.ep = Some(cfg.topology.ep);
    tuning.dcp = Some(cfg.topology.dcp);
    tuning.dp = Some(cfg.topology.dp);
    tuning.max_model_len = cfg.max_model_len;
    tuning.max_num_seqs = cfg.max_num_seqs;
    tuning.gpu_memory_utilization = cfg.gpu_memory_utilization;
    tuning.kv_cache_dtype = cfg.kv_dtype;
    tuning.enable_prefix_caching = cfg.enable_prefix_caching;
    tuning.muse_radix_slots = cfg.muse_radix_slots;
    tuning.dense_quant = cfg.dense_quant;
    tuning.lm_head_quant = cfg.lm_head_quant;
    tuning.int8_sqnr_min_db = cfg.int8_sqnr_min_db;
    tuning.ssd_cache_dir = cfg.ssd_cache.ssd_cache_dir.clone();
    tuning.ssd_cache_max_gb = cfg.ssd_cache.ssd_cache_max_gb;
    tuning.ssd_cache_interval_tokens = cfg.ssd_cache.ssd_cache_interval_tokens;
    tuning.disable_cuda_graph = cfg.disable_cuda_graph;
    tuning.spec_adaptive = cfg.spec_adaptive;
    if let Ok(vm) = sm75_core::tuning::VisionMode::parse_str(&cfg.vision_mode) {
        tuning.vision_mode = if cfg.vision_enabled {
            vm
        } else {
            sm75_core::tuning::VisionMode::Off
        };
    }
    if let Ok(ab) = sm75_core::tuning::AutoBool::parse_str(&cfg.prefill_chunk_12k_mode) {
        tuning.prefill_chunk_12k = ab;
    }
    let debug_overrides = if let Some(ref eff) = cfg.effective_tuning {
        let mut ov = DebugOverrides::from_entries(eff.active_debug_overrides.clone());
        let env_ov = DebugOverrides::from_env();
        ov.idle_coalesce_ms_env = env_ov.idle_coalesce_ms_env;
        ov.packed_prefill_wait_ms_env = env_ov.packed_prefill_wait_ms_env;
        ov.muse_radix_slots_env = env_ov.muse_radix_slots_env;
        ov
    } else {
        DebugOverrides::from_env()
    };
    EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &tuning,
        &hw,
        cfg.arch,
        cfg.quant,
        debug_overrides,
    )
}

struct MusePlanStats {
    swa_layers: u32,
    sliding_window: u32,
    swa_ring_cap: u32,
    global_attn_layers: u32,
    kv_head_replica_group: u32,
    kv_heads_local_tp: u32,
    down_proj_k_local: u32,
    pool1a_swa_seq_slots: u32,
    pool1a_swa_slot_bytes_per_rank: u64,
    pool1a_swa_bytes_per_rank: u64,
}

fn compute_muse_plan_stats(cfg: &Sm75Config) -> MusePlanStats {
    let g = cfg.geometry();
    let tp = cfg.topology.tp.max(1);
    let swa_layers = g.num_swa_layers() as u32;
    let global_attn_layers = g.num_global_attn_layers() as u32;
    let sliding_window = if swa_layers > 0 {
        g.sliding_window.unwrap_or(2048)
    } else {
        0
    };
    let swa_ring_cap = if swa_layers > 0 && sliding_window > 0 {
        MUSE_SWA_RING_CAP.max(sliding_window)
    } else {
        0
    };
    let kv_heads_local_tp = cfg.topology.local_kv_heads(g.num_key_value_heads);
    let kv_head_replica_group = cfg.topology.kv_head_replica_group(g.num_key_value_heads);
    let down_proj_k_local = g.intermediate_size / tp;
    let pool1a_swa_seq_slots = if swa_layers > 0 && swa_ring_cap > 0 {
        cfg.max_num_seqs.clamp(1, MAX_MUSE_SWA_RING_SLOTS)
    } else {
        0
    };
    let pool1a_swa_slot_bytes_per_rank = if pool1a_swa_seq_slots > 0 {
        (swa_layers as u64)
            * (swa_ring_cap as u64)
            * 2u64
            * (kv_heads_local_tp as u64)
            * (g.head_dim as u64)
            * 2u64 // Fixed FP16
    } else {
        0
    };
    let pool1a_swa_bytes_per_rank =
        pool1a_swa_slot_bytes_per_rank.saturating_mul(pool1a_swa_seq_slots as u64);
    MusePlanStats {
        swa_layers,
        sliding_window,
        swa_ring_cap,
        global_attn_layers,
        kv_head_replica_group,
        kv_heads_local_tp,
        down_proj_k_local,
        pool1a_swa_seq_slots,
        pool1a_swa_slot_bytes_per_rank,
        pool1a_swa_bytes_per_rank,
    }
}

fn build_does_not_fit_json(
    cfg: &Sm75Config,
    args: &PlanArgs,
    base_vram_bytes: u64,
    msg: &str,
) -> serde_json::Value {
    let mut fail_report = serde_json::json!({
        "command": "plan",
        "zero_gpu_alloc": true,
        "model_path": cfg.model_path,
        "served_model_name": cfg.served_model_name,
        "arch": cfg.arch,
        "quant": cfg.quant,
        "dense_quant": cfg.dense_quant.as_str(),
        "lm_head_quant": cfg.lm_head_quant.as_str(),
        "kv_dtype": cfg.kv_dtype,
        "spec_method": cfg.spec_mode.method_name(),
        "vision_enabled": cfg.vision_enabled,
        "vision_residency_mode": resolve_vision_residency_mode_label(cfg),
        "max_images_per_prompt": cfg.max_images_per_prompt,
        "max_videos_per_prompt": cfg.max_videos_per_prompt,
        "video_fps": cfg.video_fps,
        "video_max_frames": cfg.video_max_frames,
        "max_audios_per_prompt": cfg.max_audios_per_prompt,
        "image_embed_cache_mb": cfg.image_embed_cache_mb,
        "ssd_cache_dir": configured_ssd_cache_dir(cfg),
        "ssd_cache_max_gb": cfg.ssd_cache.ssd_cache_max_gb,
        "ssd_cache_interval_tokens": cfg.ssd_cache.ssd_cache_interval_tokens,
        "prefill_chunk_12k_mode": cfg.prefill_chunk_12k_mode,
        "prefill_chunk_tokens": resolve_prefill_chunk_tokens(cfg, None),
        "requested_vram_gib": round2(args.vram_gib),
        "requested_vram_bytes": base_vram_bytes,
        "fits": false,
        "used_24gib_fallback": false,
        "no_fallback": args.no_fallback,
        "error": msg,
    });
    if cfg.arch == ModelArch::MuseGlimmer15_30B {
        let ms = compute_muse_plan_stats(cfg);
        if let Some(obj) = fail_report.as_object_mut() {
            obj.insert(
                "kv_head_replica_group".to_string(),
                serde_json::json!(ms.kv_head_replica_group),
            );
            obj.insert(
                "down_proj_k_local".to_string(),
                serde_json::json!(ms.down_proj_k_local),
            );
            obj.insert(
                "humming_bk".to_string(),
                serde_json::json!(HUMMING_BK_MUSE_NVFP4),
            );
            obj.insert(
                "vision_mode".to_string(),
                serde_json::json!("ephemeral"),
            );
            obj.insert("vit_idle_gib".to_string(), serde_json::json!(0.0));
            obj.insert(
                "pool1a_swa_bytes_per_rank".to_string(),
                serde_json::json!(ms.pool1a_swa_bytes_per_rank),
            );
            obj.insert(
                "swa_window".to_string(),
                serde_json::json!(ms.sliding_window),
            );
            obj.insert(
                "swa_ring_cap".to_string(),
                serde_json::json!(ms.swa_ring_cap),
            );
            obj.insert(
                "recommended_min_gpus".to_string(),
                serde_json::json!(2),
            );
            if cfg.topology.tp == 1 && base_vram_bytes <= T10_16GIB_BYTES {
                obj.insert(
                    "recommendation".to_string(),
                    serde_json::json!(
                        "Muse-Glimmer-1.5-30B-NVFP4 requires >= 2xT10 (16 GiB) GPUs (TP>=2)"
                    ),
                );
            }
        }
    }
    fail_report
}

fn attach_muse_plan_fields(
    report: &mut serde_json::Value,
    cfg: &Sm75Config,
    active_plan: &EngineTopologyPlan,
) {
    if cfg.arch != ModelArch::MuseGlimmer15_30B {
        return;
    }
    let ms = compute_muse_plan_stats(cfg);
    let pool1b_global_bytes = active_plan
        .estimated_kv_bytes_per_rank
        .saturating_sub(ms.pool1a_swa_bytes_per_rank);
    let supports_1m = active_plan.total_gpu_kv_tokens_per_island >= NATIVE_1M_CONTEXT_TOKENS;
    let align_note = if ms.down_proj_k_local % HUMMING_BK_MUSE_NVFP4 == 0 {
        format!("humming_bk={HUMMING_BK_MUSE_NVFP4}")
    } else {
        format!("unaligned_for_humming_bk={HUMMING_BK_MUSE_NVFP4}")
    };
    if let Some(obj) = report.as_object_mut() {
        obj.insert(
            "kv_head_replica_group".to_string(),
            serde_json::json!(ms.kv_head_replica_group),
        );
        obj.insert(
            "down_proj_k_local".to_string(),
            serde_json::json!(ms.down_proj_k_local),
        );
        obj.insert(
            "humming_bk".to_string(),
            serde_json::json!(HUMMING_BK_MUSE_NVFP4),
        );
        obj.insert(
            "vision_mode".to_string(),
            serde_json::json!("ephemeral"),
        );
        obj.insert(
            "pool1a_swa_bytes_per_rank".to_string(),
            serde_json::json!(ms.pool1a_swa_bytes_per_rank),
        );
        obj.insert(
            "swa_window".to_string(),
            serde_json::json!(ms.sliding_window),
        );
        obj.insert(
            "swa_ring_cap".to_string(),
            serde_json::json!(ms.swa_ring_cap),
        );
        obj.insert(
            "muse_glimmer".to_string(),
            serde_json::json!({
                "swa_layers": ms.swa_layers,
                "sliding_window": ms.sliding_window,
                "swa_window": ms.sliding_window,
                "swa_ring_cap": ms.swa_ring_cap,
                "global_attn_layers": ms.global_attn_layers,
                "pool1a_swa_seq_slots": ms.pool1a_swa_seq_slots,
                "pool1a_swa_slot_bytes_per_rank": ms.pool1a_swa_slot_bytes_per_rank,
                "pool1a_swa_bytes_per_rank": ms.pool1a_swa_bytes_per_rank,
                "pool1a_swa_gib_per_rank": bytes_to_gib_r2(ms.pool1a_swa_bytes_per_rank),
                "pool1b_global_bytes_per_rank": pool1b_global_bytes,
                "pool1b_global_gib_per_rank": bytes_to_gib_r2(pool1b_global_bytes),
                "pool1b_global_blocks_per_island": active_plan.total_blocks_per_island,
                "pool1b_global_tokens_per_island": active_plan.total_gpu_kv_tokens_per_island,
                "supports_native_1m_context": supports_1m,
                "kv_heads_local_tp": ms.kv_heads_local_tp,
                "kv_head_replica_group": ms.kv_head_replica_group,
                "down_proj_k_local": ms.down_proj_k_local,
                "humming_bk": HUMMING_BK_MUSE_NVFP4,
                "down_proj_k_alignment": align_note,
                "vision_mode": "ephemeral",
                "vit_idle_gib": 0.0,
            }),
        );
    }
}

pub fn run_plan(cfg: &Sm75Config, args: &PlanArgs) -> ExitCode {
    if !args.vram_gib.is_finite() || args.vram_gib <= 0.0 {
        eprintln!("sm75-rt plan error: --vram-gib must be finite and > 0");
        return ExitCode::from(2);
    }
    let requested_vram_bytes = (args.vram_gib * GIB_F64).round() as u64;
    let base_vram_bytes = if requested_vram_bytes > 0 {
        requested_vram_bytes
    } else {
        T10_16GIB_BYTES
    };

    let (active_plan, fits, used_24gib_fallback) =
        match plan_with_fallback(cfg, base_vram_bytes, args.no_fallback) {
            Ok(PlanOutcome::Fits(p)) => (p, true, false),
            Ok(PlanOutcome::Fallback24Gib(p)) => (p, false, true),
            Ok(PlanOutcome::DoesNotFit(msg)) => {
                if args.json {
                    let fail_report = build_does_not_fit_json(cfg, args, base_vram_bytes, &msg);
                    if let Ok(s) = serde_json::to_string_pretty(&fail_report) {
                        println!("{s}");
                    }
                } else if cfg.arch == ModelArch::MuseGlimmer15_30B
                    && cfg.topology.tp == 1
                    && base_vram_bytes <= T10_16GIB_BYTES
                {
                    eprintln!(
                        "sm75-rt plan: Muse-Glimmer-1.5-30B-NVFP4 requires >= 2xT10 (16 GiB) GPUs (TP>=2); single {:.2} GiB GPU insufficient: {msg}",
                        args.vram_gib
                    );
                } else {
                    eprintln!(
                        "sm75-rt plan: configuration does not fit in {:.2} GiB/rank: {msg}",
                        args.vram_gib
                    );
                }
                return ExitCode::FAILURE;
            }
            Err(e) => {
                eprintln!("sm75-rt plan error: {e}");
                return ExitCode::from(2);
            }
        };
    let effective_vram_bytes = active_plan.total_gpu_mem_bytes_per_rank;

    let mut cfg_vis_on = cfg.clone();
    cfg_vis_on.vision_enabled = true;
    let mut cfg_vis_off = cfg.clone();
    cfg_vis_off.vision_enabled = false;
    let plan_vis_on = EngineTopologyPlan::from_config_with_gpu_mem(&cfg_vis_on, effective_vram_bytes).ok();
    let plan_vis_off =
        EngineTopologyPlan::from_config_with_gpu_mem(&cfg_vis_off, effective_vram_bytes).ok();

    let (vision_savings_bytes, extra_kv_tokens_if_off, extra_conc_if_off) =
        match (plan_vis_on.as_ref(), plan_vis_off.as_ref()) {
            (Some(on), Some(off)) => (
                off.estimated_kv_bytes_per_rank
                    .saturating_sub(on.estimated_kv_bytes_per_rank),
                off.aggregate_gpu_kv_tokens
                    .saturating_sub(on.aggregate_gpu_kv_tokens),
                round2(off.max_concurrency_ratio - on.max_concurrency_ratio),
            ),
            _ => (VIT_FOOTPRINT_BYTES, 0, 0.0),
        };

    // Zero-GPU safetensors header scan.
    let model_dir = Path::new(&cfg.model_path);
    let checkpoint_json = if !cfg.model_path.is_empty() && model_dir.is_dir() {
        let (disk_shards, disk_bytes) = scan_safetensors_disk_bytes(model_dir);
        if sm75_models::is_real_safetensors_dir(&cfg.model_path) {
            match sm75_models::auto_detect_checkpoint(model_dir) {
                Ok(det) => serde_json::json!({
                    "present": true,
                    "kind": det.kind.as_str(),
                    "tensor_count": det.tensor_count,
                    "shard_count": det.shard_count,
                    "disk_shard_count": disk_shards,
                    "disk_total_bytes": disk_bytes,
                    "disk_total_gib": bytes_to_gib_r2(disk_bytes),
                    "num_layers": det.num_layers,
                    "num_experts": det.num_experts,
                    "has_mtp": det.has_mtp,
                    "has_vision_encoder": det.has_vision_encoder,
                    "missing_expected_tensors": det.missing_expected_tensors,
                }),
                Err(e) => serde_json::json!({
                    "present": true,
                    "disk_shard_count": disk_shards,
                    "disk_total_bytes": disk_bytes,
                    "error": e.to_string(),
                }),
            }
        } else {
            serde_json::json!({
                "present": false,
                "disk_shard_count": disk_shards,
                "disk_total_bytes": disk_bytes,
            })
        }
    } else {
        serde_json::json!({ "present": false })
    };

    // Optional draft checkpoint disk footprint (zero GPU alloc).
    let draft_json = match draft_dir_from_cfg(cfg) {
        Some(dir) if dir.is_dir() => {
            let (shards, bytes) = scan_safetensors_disk_bytes(&dir);
            let tp = cfg.topology.tp.max(1) as u64;
            serde_json::json!({
                "present": true,
                "path": dir.display().to_string(),
                "disk_shard_count": shards,
                "disk_total_bytes": bytes,
                "disk_total_gib": bytes_to_gib_r2(bytes),
                "estimated_per_rank_bytes": bytes / tp,
            })
        }
        Some(dir) => serde_json::json!({
            "present": false,
            "path": dir.display().to_string(),
        }),
        None => serde_json::json!({ "present": false }),
    };

    // Optional zero-GPU `.sm75pack` v2 header scan.
    let pack_paths = collect_pack_candidates(args, model_dir);
    let mut pack_summaries = Vec::new();
    let mut pack_errors = Vec::new();
    for p in &pack_paths {
        match probe_pack_header_summary(p) {
            Ok(s) => pack_summaries.push(s.to_json()),
            Err(e) => pack_errors.push(serde_json::json!({
                "path": p.display().to_string(),
                "error": e,
            })),
        }
    }

    let is_muse = cfg.arch == ModelArch::MuseGlimmer15_30B;
    let ssd_cache_dir = configured_ssd_cache_dir(cfg);
    let host_topology = crate::probe_live_host_topology(cfg.cuda_visible_devices.as_deref());
    let effective_tuning = build_plan_effective_tuning(cfg, effective_vram_bytes, &host_topology);
    let prefill_chunk_tokens =
        resolve_prefill_chunk_tokens_for_vram(cfg, Some(&active_plan), effective_vram_bytes);
    let vision_residency_mode = resolve_vision_residency_mode_label(cfg);
    let vit_active_bytes =
        if is_muse || !sm75_core::config::vision_residency_is_resident(cfg) {
            0
        } else {
            VIT_FOOTPRINT_BYTES
        };
    let cuda_graph_buckets = if effective_tuning.disable_cuda_graph {
        0usize
    } else {
        effective_tuning.cuda_graph_capture_sizes.len().max(1)
    };
    let runtime_overhead_bytes = estimate_runtime_vram_overhead_bytes(
        active_plan.tp,
        active_plan.dcp,
        cfg.arch,
        active_plan.tp > 1 && host_topology.has_nccl,
        active_plan.tp > 1 && (host_topology.all_pairs_p2p || host_topology.intra_pair_p2p),
        cuda_graph_buckets,
    );
    let est_weights_only = active_plan
        .estimated_weights_and_overhead_bytes_per_rank
        .saturating_sub(runtime_overhead_bytes)
        .saturating_sub(vit_active_bytes);

    let rec_conc = concurrency_recommendations(
        active_plan.aggregate_gpu_kv_tokens,
        active_plan.effective_max_model_len,
    );

    let mut report = serde_json::json!({
        "command": "plan",
        "zero_gpu_alloc": true,
        "model_path": cfg.model_path,
        "served_model_name": cfg.served_model_name,
        "arch": cfg.arch,
        "quant": cfg.quant,
        "dense_quant": cfg.dense_quant.as_str(),
        "lm_head_quant": cfg.lm_head_quant.as_str(),
        "kv_dtype": cfg.kv_dtype,
        "spec_method": cfg.spec_mode.method_name(),
        "vision_enabled": cfg.vision_enabled,
        "vision_residency_mode": vision_residency_mode,
        "max_images_per_prompt": cfg.max_images_per_prompt,
        "max_videos_per_prompt": cfg.max_videos_per_prompt,
        "video_fps": cfg.video_fps,
        "video_max_frames": cfg.video_max_frames,
        "max_audios_per_prompt": cfg.max_audios_per_prompt,
        "image_embed_cache_mb": cfg.image_embed_cache_mb,
        "ssd_cache_dir": ssd_cache_dir,
        "ssd_cache_max_gb": cfg.ssd_cache.ssd_cache_max_gb,
        "ssd_cache_interval_tokens": cfg.ssd_cache.ssd_cache_interval_tokens,
        "prefill_chunk_12k_mode": cfg.prefill_chunk_12k_mode,
        "prefill_chunk_tokens": prefill_chunk_tokens,
        "muse_radix_slots": effective_tuning.muse_radix_slots,
        "requested_vram_gib": round2(args.vram_gib),
        "fits": fits,
        "used_24gib_fallback": used_24gib_fallback,
        "no_fallback": args.no_fallback,
        "topology": {
            "tp": active_plan.tp,
            "ep": active_plan.effective_ep,
            "dcp": active_plan.dcp,
            "dp": active_plan.dp,
            "world_size": active_plan.world_size,
            "local_experts_per_rank": active_plan.local_experts_per_rank,
        },
        "per_rank_budget": {
            "gpu_vram_total_bytes": active_plan.total_gpu_mem_bytes_per_rank,
            "gpu_vram_total_gib": bytes_to_gib_r2(active_plan.total_gpu_mem_bytes_per_rank),
            "weights_bytes": est_weights_only,
            "weights_gib": bytes_to_gib_r2(est_weights_only),
            "workspace_overhead_bytes": runtime_overhead_bytes,
            "workspace_overhead_gib": bytes_to_gib_r2(runtime_overhead_bytes),
            "vit_bytes": vit_active_bytes,
            "vit_gib": bytes_to_gib_r2(vit_active_bytes),
            "weights_and_overhead_total_bytes": active_plan.estimated_weights_and_overhead_bytes_per_rank,
            "weights_and_overhead_total_gib": bytes_to_gib_r2(active_plan.estimated_weights_and_overhead_bytes_per_rank),
            "kv_budget_bytes": active_plan.estimated_kv_bytes_per_rank,
            "kv_budget_gib": bytes_to_gib_r2(active_plan.estimated_kv_bytes_per_rank),
        },
        "kv_capacity": {
            "total_blocks_per_island": active_plan.total_blocks_per_island,
            "total_gpu_kv_tokens_per_island": active_plan.total_gpu_kv_tokens_per_island,
            "aggregate_gpu_kv_tokens": active_plan.aggregate_gpu_kv_tokens,
            "effective_max_model_len": active_plan.effective_max_model_len,
            "max_concurrency_ratio": round2(active_plan.max_concurrency_ratio),
            "recommended_max_concurrency": rec_conc,
        },
        "vision_comparison": {
            "savings_bytes_per_rank": vision_savings_bytes,
            "savings_gib_per_rank": bytes_to_gib_r2(vision_savings_bytes),
            "extra_kv_tokens_if_off": extra_kv_tokens_if_off,
            "extra_concurrency_if_off": extra_conc_if_off,
            "vision_on_kv_gib": plan_vis_on.as_ref().map(|p| bytes_to_gib_r2(p.estimated_kv_bytes_per_rank)),
            "vision_off_kv_gib": plan_vis_off.as_ref().map(|p| bytes_to_gib_r2(p.estimated_kv_bytes_per_rank)),
            "vision_on_kv_tokens": plan_vis_on.as_ref().map(|p| p.aggregate_gpu_kv_tokens),
            "vision_off_kv_tokens": plan_vis_off.as_ref().map(|p| p.aggregate_gpu_kv_tokens),
        },
        "checkpoint": checkpoint_json,
        "draft_model": draft_json,
        "pack_cache": {
            "checked_count": pack_paths.len(),
            "packs": pack_summaries,
            "errors": pack_errors,
        },
        "host_topology": host_topology,
        "effective_tuning": effective_tuning,
        "reproducible_cli_minimal": effective_tuning.format_reproducible_cli("sm75-rt", CliEmitMode::Minimal),
    });
    attach_muse_plan_fields(&mut report, cfg, &active_plan);
    let repro_manifest = if args.manifest {
        let m = crate::build_reproducibility_manifest(cfg, Some(&effective_tuning), Some(&host_topology));
        if let Some(obj) = report.as_object_mut() {
            obj.insert("reproducibility_manifest".to_string(), m.clone());
        }
        Some(m)
    } else {
        None
    };

    if args.json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("failed to serialize plan JSON: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        println!(
            "sm75-rt plan (zero-GPU): {} ({:?}/{:?}, TP={} EP={} DCP={} DP={}, vision={})",
            cfg.served_model_name,
            cfg.arch,
            cfg.quant,
            active_plan.tp,
            active_plan.effective_ep,
            active_plan.dcp,
            active_plan.dp,
            cfg.vision_enabled
        );
        if used_24gib_fallback {
            println!("  note: profile exceeded requested VRAM; showing 24 GiB Titan RTX SM75 fallback");
        }
        println!(
            "  VRAM/rank: total={:.2} GiB | weights~{:.2} GiB | workspace={:.2} GiB | ViT={:.2} GiB | KV={:.2} GiB",
            bytes_to_gib_r2(active_plan.total_gpu_mem_bytes_per_rank),
            bytes_to_gib_r2(est_weights_only),
            bytes_to_gib_r2(runtime_overhead_bytes),
            bytes_to_gib_r2(vit_active_bytes),
            bytes_to_gib_r2(active_plan.estimated_kv_bytes_per_rank),
        );
        if is_muse {
            let ms = compute_muse_plan_stats(cfg);
            let pool1b_bytes = active_plan
                .estimated_kv_bytes_per_rank
                .saturating_sub(ms.pool1a_swa_bytes_per_rank);
            let ok_1m = active_plan.total_gpu_kv_tokens_per_island >= NATIVE_1M_CONTEXT_TOKENS;
            println!(
                "  Muse Hybrid KV: {}L SWA-{} (ring cap {})={:.2} GiB/rank ({} slots) + {}L Global paged={:.2} GiB/rank ({} tokens/island, 1M={}) | Ephemeral Vision idle=0.00 GiB",
                ms.swa_layers,
                ms.sliding_window,
                ms.swa_ring_cap,
                bytes_to_gib_r2(ms.pool1a_swa_bytes_per_rank),
                ms.pool1a_swa_seq_slots,
                ms.global_attn_layers,
                bytes_to_gib_r2(pool1b_bytes),
                active_plan.total_gpu_kv_tokens_per_island,
                ok_1m,
            );
            println!(
                "  Muse Sharding: kv_head_replica_group={} | down_proj_k_local={} (humming_bk={})",
                ms.kv_head_replica_group, ms.down_proj_k_local, HUMMING_BK_MUSE_NVFP4,
            );
        }
        println!(
            "  KV pool: {} tokens (max_model_len={}, concurrency={:.2}x | @32K={:.2}x @64K={:.2}x @131K={:.2}x)",
            active_plan.aggregate_gpu_kv_tokens,
            active_plan.effective_max_model_len,
            round2(active_plan.max_concurrency_ratio),
            report["kv_capacity"]["recommended_max_concurrency"]["at_32k"].as_f64().unwrap_or(0.0),
            report["kv_capacity"]["recommended_max_concurrency"]["at_64k"].as_f64().unwrap_or(0.0),
            report["kv_capacity"]["recommended_max_concurrency"]["at_131k"].as_f64().unwrap_or(0.0),
        );
        println!(
            "  SM75_VISION=0 delta: +{:.2} GiB/rank KV (+{} tokens, +{:.2}x concurrency)",
            bytes_to_gib_r2(vision_savings_bytes),
            extra_kv_tokens_if_off,
            extra_conc_if_off,
        );
        println!(
            "  v{}: ssd_cache_dir={} max_gb={} interval_tokens={} | prefill_chunk_tokens={} (mode={}) | vision_residency_mode={} image_embed_cache_mb={} | media(img={}, vid={}@{}fps/{}f, audio={})",
            sm75_core::metrics::SM75_RT_RELEASE_VERSION,
            ssd_cache_dir.as_deref().unwrap_or("none"),
            cfg.ssd_cache.ssd_cache_max_gb,
            cfg.ssd_cache.ssd_cache_interval_tokens,
            prefill_chunk_tokens,
            cfg.prefill_chunk_12k_mode,
            vision_residency_mode,
            cfg.image_embed_cache_mb,
            cfg.max_images_per_prompt,
            cfg.max_videos_per_prompt,
            cfg.video_fps,
            cfg.video_max_frames,
            cfg.max_audios_per_prompt,
        );
        if report["checkpoint"]["present"].as_bool() == Some(true) {
            println!(
                "  Checkpoint: {} tensors / {} shards ({:.2} GiB on disk)",
                report["checkpoint"]["tensor_count"].as_u64().unwrap_or(0),
                report["checkpoint"]["shard_count"].as_u64().unwrap_or(0),
                report["checkpoint"]["disk_total_gib"].as_f64().unwrap_or(0.0),
            );
        }
        if report["draft_model"]["present"].as_bool() == Some(true) {
            println!(
                "  Draft model: {} ({:.2} GiB on disk)",
                report["draft_model"]["path"].as_str().unwrap_or(""),
                report["draft_model"]["disk_total_gib"].as_f64().unwrap_or(0.0),
            );
        }
        println!(
            "  .sm75pack cache: {} valid pack(s), {} error(s)",
            pack_summaries.len(),
            pack_errors.len()
        );
        for p in &pack_summaries {
            println!(
                "    - rank{} fp={} tensors={} payload={:.2} GiB (nvfp4={} vec4={} int8={} fp16={} fallbacks={})",
                p["tp_rank"].as_u64().unwrap_or(0),
                p["fingerprint_short"].as_str().unwrap_or(""),
                p["tensor_count"].as_u64().unwrap_or(0),
                bytes_to_gib_r2(p["total_payload_bytes"].as_u64().unwrap_or(0)),
                p["nvfp4_tensor_count"].as_u64().unwrap_or(0),
                p["nvfp4_vec4_tensor_count"].as_u64().unwrap_or(0),
                p["int8_tensor_count"].as_u64().unwrap_or(0),
                p["fp16_or_bf16_tensor_count"].as_u64().unwrap_or(0),
                p["sqnr_fallback_tensor_count"].as_u64().unwrap_or(0),
            );
        }
        if let Some(ref m) = repro_manifest {
            if let Ok(m_json) = serde_json::to_string_pretty(m) {
                println!("  Reproducibility manifest:\n{m_json}");
            }
        }
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_tmp_file(name: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!("sm75_plan_test_{}_{nanos}_{name}", std::process::id()))
    }

    #[test]
    fn probes_sm75pack_v2_header_and_rejects_v1() {
        let manifest = serde_json::json!({
            "entries": [
                {
                    "name": "layers.0.moe.w13.weight",
                    "dtype": "U8",
                    "shape": [2, 128],
                    "precision": "nvfp4",
                    "repacked_for_sm75": true,
                    "payload_offset": 0,
                    "payload_len": 256,
                    "quant_kind": "nvfp4_vec4"
                },
                {
                    "name": "layers.0.qkv.qweight_flat",
                    "dtype": "I8",
                    "shape": [8, 64, 16],
                    "precision": "fp8",
                    "repacked_for_sm75": true,
                    "payload_offset": 256,
                    "payload_len": 512,
                    "sqnr_fallback_flags": 1,
                    "failed_experts": [3],
                    "quant_kind": "int8_g128_flat"
                }
            ]
        });
        let m_bytes = serde_json::to_vec(&manifest).unwrap();
        let mut buf = vec![0u8; SM75PACK_RESERVED_HEADER_BYTES + 768];
        buf[0..8].copy_from_slice(SM75PACK_MAGIC_V2);
        buf[8..12].copy_from_slice(&SM75PACK_FORMAT_VERSION_V2.to_le_bytes());
        buf[12..16].copy_from_slice(&3u32.to_le_bytes()); // repacked + payload checksum
        buf[16..20].copy_from_slice(&1u32.to_le_bytes()); // rank 1
        buf[20..24].copy_from_slice(&4u32.to_le_bytes()); // tp 4
        buf[24..28].copy_from_slice(&4u32.to_le_bytes()); // ep 4
        buf[28..32].copy_from_slice(&2u32.to_le_bytes()); // dcp 2
        buf[32..40].copy_from_slice(&[0xAB; 8]);
        buf[64..72].copy_from_slice(&(SM75PACK_HEADER_BYTES as u64).to_le_bytes());
        buf[72..80].copy_from_slice(&(m_bytes.len() as u64).to_le_bytes());
        buf[80..88].copy_from_slice(&(SM75PACK_RESERVED_HEADER_BYTES as u64).to_le_bytes());
        buf[88..96].copy_from_slice(&768u64.to_le_bytes());
        buf[SM75PACK_HEADER_BYTES..SM75PACK_HEADER_BYTES + m_bytes.len()].copy_from_slice(&m_bytes);

        let p2 = unique_tmp_file("v2.sm75pack");
        std::fs::write(&p2, &buf).unwrap();
        let sum = probe_pack_header_summary(&p2).unwrap();
        assert_eq!(sum.format_version, 2);
        assert_eq!(sum.tp_rank, 1);
        assert_eq!(sum.tp_size, 4);
        assert_eq!(sum.ep_size, 4);
        assert_eq!(sum.dcp_size, 2);
        assert!(sum.repacked_for_sm75);
        assert!(sum.has_payload_checksum);
        assert_eq!(sum.fingerprint_short, "abababababababab");
        assert_eq!(sum.tensor_count, 2);
        assert_eq!(sum.nvfp4_tensor_count, 1);
        assert_eq!(sum.nvfp4_vec4_tensor_count, 1);
        assert_eq!(sum.int8_tensor_count, 1);
        assert_eq!(sum.sqnr_fallback_tensor_count, 1);
        assert_eq!(sum.failed_expert_entry_count, 1);
        let _ = std::fs::remove_file(&p2);

        let mut legacy = vec![0u8; SM75PACK_RESERVED_HEADER_BYTES];
        legacy[0..8].copy_from_slice(SM75PACK_MAGIC_V1);
        let p1 = unique_tmp_file("v1.sm75pack");
        std::fs::write(&p1, &legacy).unwrap();
        let err = probe_pack_header_summary(&p1).unwrap_err();
        assert!(err.contains("SM75PK01"));
        let _ = std::fs::remove_file(&p1);
    }

    static VISION_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct VisionEnvGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        prev: Option<std::ffi::OsString>,
    }

    impl VisionEnvGuard {
        fn set(val: Option<&str>) -> Self {
            let lock = VISION_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let prev = std::env::var_os("SM75_VISION");
            match val {
                Some(v) => std::env::set_var("SM75_VISION", v),
                None => std::env::remove_var("SM75_VISION"),
            }
            Self { _lock: lock, prev }
        }

        fn apply(&self, val: Option<&str>) {
            match val {
                Some(v) => std::env::set_var("SM75_VISION", v),
                None => std::env::remove_var("SM75_VISION"),
            }
        }
    }

    impl Drop for VisionEnvGuard {
        fn drop(&mut self) {
            match self.prev.as_deref() {
                Some(v) => std::env::set_var("SM75_VISION", v),
                None => std::env::remove_var("SM75_VISION"),
            }
        }
    }

    #[test]
    fn vision_comparison_reports_0_96_gib_delta() {
        let env_guard = VisionEnvGuard::set(None);
        let mut cfg_on = Sm75Config::default();
        cfg_on.vision_enabled = true;
        let mut cfg_off = cfg_on.clone();
        cfg_off.vision_enabled = false;

        // Default v0.2.2.0 ephemeral mode reserves 0.00 GiB idle ViT VRAM (identical to disabled).
        assert!(!sm75_core::config::vision_residency_is_resident(&cfg_on));
        let p_eph = EngineTopologyPlan::from_config_with_gpu_mem(&cfg_on, T10_16GIB_BYTES).unwrap();
        let p_off = EngineTopologyPlan::from_config_with_gpu_mem(&cfg_off, T10_16GIB_BYTES).unwrap();
        assert_eq!(p_off.estimated_kv_bytes_per_rank, p_eph.estimated_kv_bytes_per_rank);
        assert_eq!(p_off.aggregate_gpu_kv_tokens, p_eph.aggregate_gpu_kv_tokens);

        // Explicit resident mode reserves 0.96 GiB ViT VRAM vs ephemeral/disabled.
        env_guard.apply(Some("resident"));
        assert!(sm75_core::config::vision_residency_is_resident(&cfg_on));
        let p_res = EngineTopologyPlan::from_config_with_gpu_mem(&cfg_on, T10_16GIB_BYTES).unwrap();
        let diff_off_gib = (p_off
            .estimated_kv_bytes_per_rank
            .saturating_sub(p_res.estimated_kv_bytes_per_rank) as f64)
            / GIB_F64;
        let diff_eph_gib = (p_eph
            .estimated_kv_bytes_per_rank
            .saturating_sub(p_res.estimated_kv_bytes_per_rank) as f64)
            / GIB_F64;
        assert!((diff_off_gib - 0.96).abs() < 1e-3);
        assert!((diff_eph_gib - 0.96).abs() < 1e-3);
        assert!(p_off.aggregate_gpu_kv_tokens > p_res.aggregate_gpu_kv_tokens);
    }

    #[test]
    fn no_fallback_reports_does_not_fit_for_insufficient_vram() {
        let _env_guard = VisionEnvGuard::set(None);
        let mut cfg = Sm75Config {
            arch: sm75_core::ModelArch::Qwen4Moe35BA3B,
            quant: sm75_core::QuantScheme::Fp8,
            topology: sm75_core::ParallelTopology {
                tp: 2,
                ep: 2,
                dcp: 1,
                dp: 1,
            },
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        assert!(matches!(
            plan_with_fallback(&cfg, T10_16GIB_BYTES, true).unwrap(),
            PlanOutcome::DoesNotFit(_)
        ));
        assert!(matches!(
            plan_with_fallback(&cfg, T10_16GIB_BYTES, false).unwrap(),
            PlanOutcome::Fallback24Gib(_)
        ));
        assert!(matches!(
            plan_with_fallback(&cfg, TITAN_24GIB_BYTES, true).unwrap(),
            PlanOutcome::Fits(_)
        ));

        // Even with fallback enabled, Qwen3.8-FP8 TP=1 fails 24 GiB too -> DoesNotFit (valid JSON).
        let mut q38_tp1 = Sm75Config {
            arch: sm75_core::ModelArch::Qwen38Dense27B,
            quant: sm75_core::QuantScheme::Fp8,
            topology: sm75_core::ParallelTopology {
                tp: 1,
                ep: 1,
                dcp: 1,
                dp: 1,
            },
            ..Default::default()
        };
        q38_tp1.normalize_and_validate().unwrap();
        assert!(matches!(
            plan_with_fallback(&q38_tp1, T10_16GIB_BYTES, false).unwrap(),
            PlanOutcome::DoesNotFit(_)
        ));
    }

    #[test]
    fn muse_glimmer_plan_json_reports_swa_ring_ephemeral_vision_k2496_and_1m() {
        let _env_guard = VisionEnvGuard::set(None);
        // 1. Single 16 GiB T10 -> DoesNotFit recommending >= 2xT10 GPUs.
        let mut cfg_tp1 = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: sm75_core::QuantScheme::Nvfp4Mixed,
            kv_dtype: sm75_core::KvCacheDType::Fp8,
            max_model_len: 1_048_576,
            topology: sm75_core::ParallelTopology::auto_for_gpus(
                1,
                ModelArch::MuseGlimmer15_30B,
                false,
            ),
            ..Default::default()
        };
        cfg_tp1.normalize_and_validate().unwrap();
        let outcome_tp1 = plan_with_fallback(&cfg_tp1, T10_16GIB_BYTES, true).unwrap();
        match outcome_tp1 {
            PlanOutcome::DoesNotFit(msg) => {
                let args = PlanArgs {
                    pack: None,
                    vram_gib: 16.0,
                    no_fallback: true,
                    json: true,
                    manifest: false,
                };
                let j = build_does_not_fit_json(&cfg_tp1, &args, T10_16GIB_BYTES, &msg);
                assert_eq!(j["fits"], false);
                assert_eq!(j["recommended_min_gpus"], 2);
                assert_eq!(j["vision_mode"], "ephemeral");
                assert_eq!(j["vit_idle_gib"], 0.0);
                assert!(j["recommendation"].as_str().unwrap().contains(">= 2xT10"));
            }
            _ => panic!("expected Muse TP1 on 16 GiB T10 to fail with DoesNotFit"),
        }

        // 2. TP2, TP4, TP8, and DP2xTP2 all fit 16 GiB T10 with 1M+ native context & Ephemeral Vision (0 GiB idle).
        for (tp, dp, exp_rep, exp_k_local) in [
            (2u32, 1u32, 1u32, 9984u32),
            (4, 1, 2, 4992),
            (8, 1, 4, 2496),
            (2, 2, 1, 9984),
        ] {
            let mut cfg = Sm75Config {
                arch: ModelArch::MuseGlimmer15_30B,
                quant: sm75_core::QuantScheme::Nvfp4Mixed,
                kv_dtype: sm75_core::KvCacheDType::Fp8,
                max_model_len: 1_048_576,
                max_num_seqs: 4,
                vision_enabled: true,
                topology: sm75_core::ParallelTopology {
                    tp,
                    ep: 1,
                    dcp: 1,
                    dp,
                },
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
            let p = match plan_with_fallback(&cfg, T10_16GIB_BYTES, true).unwrap() {
                PlanOutcome::Fits(plan) => plan,
                _ => panic!("expected Muse TP={tp} DP={dp} to fit on 16 GiB T10"),
            };
            let mut cfg_off = cfg.clone();
            cfg_off.vision_enabled = false;
            let p_off = EngineTopologyPlan::from_config_with_gpu_mem(&cfg_off, T10_16GIB_BYTES).unwrap();
            assert_eq!(
                p.estimated_kv_bytes_per_rank, p_off.estimated_kv_bytes_per_rank,
                "Muse Ephemeral Vision must reserve 0 GiB idle VRAM"
            );

            let mut report = serde_json::json!({ "command": "plan" });
            attach_muse_plan_fields(&mut report, &cfg, &p);
            assert_eq!(report["kv_head_replica_group"], exp_rep);
            assert_eq!(report["down_proj_k_local"], exp_k_local);
            assert_eq!(report["humming_bk"], 64);
            assert_eq!(report["vision_mode"], "ephemeral");
            assert_eq!(report["muse_glimmer"]["swa_layers"], 39);
            assert_eq!(report["muse_glimmer"]["sliding_window"], 2048);
            assert_eq!(report["swa_window"], 2048);
            assert_eq!(report["swa_ring_cap"], MUSE_SWA_RING_CAP);
            assert_eq!(report["muse_glimmer"]["swa_window"], 2048);
            assert_eq!(report["muse_glimmer"]["swa_ring_cap"], 2064);
            assert_eq!(report["muse_glimmer"]["global_attn_layers"], 13);
            assert_eq!(report["muse_glimmer"]["supports_native_1m_context"], true);
            assert_eq!(report["muse_glimmer"]["vit_idle_gib"], 0.0);
            let exp_slot_bytes: u64 = 41_213_952;
            assert_eq!(
                report["muse_glimmer"]["pool1a_swa_slot_bytes_per_rank"],
                exp_slot_bytes
            );
            assert_eq!(
                report["pool1a_swa_bytes_per_rank"].as_u64().unwrap(),
                4 * exp_slot_bytes
            );
            if tp == 8 {
                let blob = serde_json::to_string(&report).unwrap();
                assert!(blob.contains("2496"));
                assert_eq!(
                    report["muse_glimmer"]["down_proj_k_alignment"],
                    "humming_bk=64"
                );
            }
        }

        // 3. Verify max_num_seqs=128 is rejected by config validation and clamped defensively in plan stats.
        let mut cfg_over = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: sm75_core::QuantScheme::Nvfp4Mixed,
            kv_dtype: sm75_core::KvCacheDType::Fp8,
            max_num_seqs: 128,
            topology: sm75_core::ParallelTopology {
                tp: 4,
                ep: 1,
                dcp: 1,
                dp: 1,
            },
            ..Default::default()
        };
        assert!(cfg_over.normalize_and_validate().is_err());
        let ms_over = compute_muse_plan_stats(&cfg_over);
        assert_eq!(ms_over.swa_ring_cap, 2064);
        assert_eq!(ms_over.pool1a_swa_seq_slots, MAX_MUSE_SWA_RING_SLOTS);
        assert_eq!(
            ms_over.pool1a_swa_bytes_per_rank,
            (MAX_MUSE_SWA_RING_SLOTS as u64) * 41_213_952
        );
        cfg_over.max_num_seqs = MAX_MUSE_SWA_RING_SLOTS;
        cfg_over.normalize_and_validate().unwrap();
        assert_eq!(
            compute_muse_plan_stats(&cfg_over).pool1a_swa_seq_slots,
            MAX_MUSE_SWA_RING_SLOTS
        );
    }

    #[test]
    fn v0220_plan_chunk_12k_muse_lock_ssd_and_vision_residency_fields() {
        let _env_guard = VisionEnvGuard::set(None);
        // Qwen4 TP>=4 with auto/1 & headroom -> 12288; mode=0 -> 5120 fallback.
        let mut q4_tp4 = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: sm75_core::QuantScheme::Nvfp4Mixed,
            kv_dtype: sm75_core::KvCacheDType::Fp8,
            topology: sm75_core::ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        q4_tp4.ssd_cache.ssd_cache_dir = Some("  /tmp/sm75-ssd  ".to_string());
        q4_tp4.normalize_and_validate().unwrap();
        let p_q4 = EngineTopologyPlan::from_config_with_gpu_mem(&q4_tp4, T10_16GIB_BYTES).unwrap();
        assert!(p_q4.estimated_kv_bytes_per_rank >= PREFILL_CHUNK_12K_MIN_KV_BYTES_PER_RANK);
        assert_eq!(resolve_prefill_chunk_tokens(&q4_tp4, Some(&p_q4)), 12_288);
        let mut q4_tp4_fp8 = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: sm75_core::QuantScheme::Fp8,
            kv_dtype: sm75_core::KvCacheDType::Fp8,
            topology: sm75_core::ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        q4_tp4_fp8.normalize_and_validate().unwrap();
        let p_q4_fp8 =
            EngineTopologyPlan::from_config_with_gpu_mem(&q4_tp4_fp8, T10_16GIB_BYTES).unwrap();
        assert!(p_q4_fp8.estimated_kv_bytes_per_rank >= PREFILL_CHUNK_12K_MIN_KV_BYTES_PER_RANK);
        assert_eq!(resolve_prefill_chunk_tokens(&q4_tp4_fp8, Some(&p_q4_fp8)), 12_288);
        let mut q4_tp4_forced = q4_tp4.clone();
        q4_tp4_forced.prefill_chunk_12k_mode = "1".to_string();
        assert_eq!(resolve_prefill_chunk_tokens(&q4_tp4_forced, None), 12_288);
        assert_eq!(configured_ssd_cache_dir(&q4_tp4).as_deref(), Some("/tmp/sm75-ssd"));
        assert_eq!(q4_tp4.ssd_cache.ssd_cache_max_gb, 256);
        assert_eq!(q4_tp4.ssd_cache.ssd_cache_interval_tokens, 98_304);
        assert_eq!(q4_tp4.image_embed_cache_mb, 2048);

        q4_tp4.prefill_chunk_12k_mode = "0".to_string();
        assert_eq!(resolve_prefill_chunk_tokens(&q4_tp4, Some(&p_q4)), 5_120);

        // Qwen4 TP2 under default FP16/FP16 (<2 GiB KV) tightens to 2048; opt-in INT8+W8A16 restores 5120.
        let mut q4_tp2 = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: sm75_core::QuantScheme::Nvfp4Mixed,
            kv_dtype: sm75_core::KvCacheDType::Fp8,
            topology: sm75_core::ParallelTopology::auto_for_gpus(2, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        q4_tp2.normalize_and_validate().unwrap();
        let p_q4_tp2 =
            EngineTopologyPlan::from_config_with_gpu_mem(&q4_tp2, T10_16GIB_BYTES).unwrap();
        assert_eq!(resolve_prefill_chunk_tokens(&q4_tp2, Some(&p_q4_tp2)), 2_048);

        let mut q4_tp2_int8 = q4_tp2.clone();
        q4_tp2_int8.dense_quant = sm75_core::config::DenseQuantMode::Int8Group128;
        q4_tp2_int8.lm_head_quant = sm75_core::config::LmHeadQuantMode::W8A16;
        q4_tp2_int8.normalize_and_validate().unwrap();
        let p_q4_tp2_int8 =
            EngineTopologyPlan::from_config_with_gpu_mem(&q4_tp2_int8, T10_16GIB_BYTES).unwrap();
        assert_eq!(
            resolve_prefill_chunk_tokens(&q4_tp2_int8, Some(&p_q4_tp2_int8)),
            5_120
        );

        // Qwen3.8 -> 5120 fallback.
        let mut q38_tp8 = Sm75Config {
            arch: ModelArch::Qwen38Dense27B,
            quant: sm75_core::QuantScheme::Fp8,
            kv_dtype: sm75_core::KvCacheDType::Fp8,
            topology: sm75_core::ParallelTopology::auto_for_gpus(8, ModelArch::Qwen38Dense27B, false),
            ..Default::default()
        };
        q38_tp8.normalize_and_validate().unwrap();
        let p_q38 = EngineTopologyPlan::from_config_with_gpu_mem(&q38_tp8, T10_16GIB_BYTES).unwrap();
        assert_eq!(resolve_prefill_chunk_tokens(&q38_tp8, Some(&p_q38)), 5_120);

        // Muse-Glimmer is strictly locked to 2048 even when prefill_chunk_12k_mode == "1".
        let mut muse_tp8 = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: sm75_core::QuantScheme::Nvfp4Mixed,
            kv_dtype: sm75_core::KvCacheDType::Fp8,
            prefill_chunk_12k_mode: "1".to_string(),
            topology: sm75_core::ParallelTopology::auto_for_gpus(8, ModelArch::MuseGlimmer15_30B, false),
            ..Default::default()
        };
        muse_tp8.normalize_and_validate().unwrap();
        let p_muse =
            EngineTopologyPlan::from_config_with_gpu_mem(&muse_tp8, T10_16GIB_BYTES).unwrap();
        assert_eq!(resolve_prefill_chunk_tokens(&muse_tp8, Some(&p_muse)), 2_048);
        assert_eq!(resolve_prefill_chunk_tokens(&muse_tp8, None), 2_048);
        assert_eq!(resolve_vision_residency_mode_label(&muse_tp8), "ephemeral");
        assert_eq!(resolve_vision_residency_mode_label(&q4_tp4), "ephemeral");
        assert!(!sm75_core::config::vision_residency_is_resident(&q4_tp4));
        let q4_vit_bytes = if sm75_core::config::vision_residency_is_resident(&q4_tp4) {
            VIT_FOOTPRINT_BYTES
        } else {
            0
        };
        assert_eq!(q4_vit_bytes, 0);

        muse_tp8.vision_enabled = false;
        assert_eq!(resolve_vision_residency_mode_label(&muse_tp8), "disabled");

        // Does-not-fit JSON still emits all v0.2.2.0 metadata keys cleanly.
        let args = PlanArgs {
            pack: None,
            vram_gib: 16.0,
            no_fallback: true,
            json: true,
            manifest: false,
        };
        let fail_j = build_does_not_fit_json(&q4_tp4, &args, T10_16GIB_BYTES, "oom");
        assert_eq!(fail_j["ssd_cache_dir"], "/tmp/sm75-ssd");
        assert_eq!(fail_j["ssd_cache_max_gb"], 256);
        assert_eq!(fail_j["ssd_cache_interval_tokens"], 98_304);
        assert_eq!(fail_j["image_embed_cache_mb"], 2048);
        assert_eq!(fail_j["vision_residency_mode"], "ephemeral");
        assert_eq!(fail_j["prefill_chunk_tokens"], 5_120);

        // C-702 dynamic prefill chunking: TP=2 on 24G -> 8192; 11G tight -> 2048.
        let p_q4_tp2_24g =
            EngineTopologyPlan::from_config_with_gpu_mem(&q4_tp2, TITAN_24GIB_BYTES).unwrap();
        assert_eq!(
            resolve_prefill_chunk_tokens_for_vram(&q4_tp2, Some(&p_q4_tp2_24g), TITAN_24GIB_BYTES),
            8_192
        );
        let vram_11g = 11u64 * 1024 * 1024 * 1024;
        assert_eq!(
            resolve_prefill_chunk_tokens_for_vram(&q4_tp2, None, vram_11g),
            2_048
        );
    }
}
