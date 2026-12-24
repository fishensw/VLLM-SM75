//! Zero-GPU, read-only pre-launch capacity planner (`sm75-rt plan [--json]`).
//!
//! Scans real `safetensors` shard headers (via `sm75_models::auto_detect_checkpoint`) and
//! optional `.sm75pack` v2 (`SM75PK02`) headers (zero tensor payload reads), combines them
//! with `EngineTopologyPlan` (`sm75-kvcache/src/capacity.rs`), and prints per-rank weights,
//! workspace, draft checkpoint, ViT, and KV budgets, the exact `vision_enabled=true vs false`
//! VRAM delta (`+0.96 GiB`), and recommended concurrency tiers.

use clap::Args;
use sm75_core::{Sm75Config, Sm75Error};
use sm75_engine::EngineTopologyPlan;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;
const T10_16GIB_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const TITAN_24GIB_BYTES: u64 = 24 * 1024 * 1024 * 1024;
const RUNTIME_OVERHEAD_BYTES: u64 = (1.15 * GIB_F64) as u64;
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
                    let fail_report = serde_json::json!({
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
                        "requested_vram_gib": round2(args.vram_gib),
                        "requested_vram_bytes": base_vram_bytes,
                        "fits": false,
                        "used_24gib_fallback": false,
                        "no_fallback": args.no_fallback,
                        "error": msg,
                    });
                    if let Ok(s) = serde_json::to_string_pretty(&fail_report) {
                        println!("{s}");
                    }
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

    let vit_active_bytes = if cfg.vision_enabled {
        VIT_FOOTPRINT_BYTES
    } else {
        0
    };
    let est_weights_only = active_plan
        .estimated_weights_and_overhead_bytes_per_rank
        .saturating_sub(RUNTIME_OVERHEAD_BYTES)
        .saturating_sub(vit_active_bytes);

    let rec_conc = concurrency_recommendations(
        active_plan.aggregate_gpu_kv_tokens,
        active_plan.effective_max_model_len,
    );

    let report = serde_json::json!({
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
            "workspace_overhead_bytes": RUNTIME_OVERHEAD_BYTES,
            "workspace_overhead_gib": bytes_to_gib_r2(RUNTIME_OVERHEAD_BYTES),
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
    });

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
            bytes_to_gib_r2(RUNTIME_OVERHEAD_BYTES),
            bytes_to_gib_r2(vit_active_bytes),
            bytes_to_gib_r2(active_plan.estimated_kv_bytes_per_rank),
        );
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

    #[test]
    fn vision_comparison_reports_0_96_gib_delta() {
        let mut cfg_on = Sm75Config::default();
        cfg_on.vision_enabled = true;
        let mut cfg_off = cfg_on.clone();
        cfg_off.vision_enabled = false;
        let p_on = EngineTopologyPlan::from_config_with_gpu_mem(&cfg_on, T10_16GIB_BYTES).unwrap();
        let p_off = EngineTopologyPlan::from_config_with_gpu_mem(&cfg_off, T10_16GIB_BYTES).unwrap();
        let diff_gib = (p_off
            .estimated_kv_bytes_per_rank
            .saturating_sub(p_on.estimated_kv_bytes_per_rank) as f64)
            / GIB_F64;
        assert!((diff_gib - 0.96).abs() < 1e-3);
        assert!(p_off.aggregate_gpu_kv_tokens > p_on.aggregate_gpu_kv_tokens);
    }

    #[test]
    fn no_fallback_reports_does_not_fit_for_insufficient_vram() {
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
}
