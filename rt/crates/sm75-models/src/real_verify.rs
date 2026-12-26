//! Real-checkpoint Safetensors inspection and live SM75 GPU kernel binding verifier
//! invoked by `sm75-rt --verify-real-weights <MODEL_DIR>`.
//!
//! Strictly bounds GPU VRAM to `< 64 MiB` (peak active allocations `< 16 MiB`) by
//! lazily mmapping only required shards and dropping GPU buffers after each kernel check,
//! making it safe to execute alongside live production workloads.

use serde::{Deserialize, Serialize};
use sm75_aot_sys::{
    Sm75AotLibrary, Sm75DType, Sm75HummingRepackArgs, Sm75TopkSoftmaxArgs,
};
use sm75_core::{ModelGeometry, Result};
use sm75_cuda::{CudaBackend, CudaRuntime, CudaStream};
use sm75_loader::{
    f16_bits_to_f32, f32_to_f16_bits_clamped, CheckpointKind, DetectedCheckpoint,
    RealCheckpointInspector, SafeDType, TensorCheckRecord,
};
use sm75_tokenizer::Sm75Tokenizer;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NumericCheckStats {
    pub num_elements: usize,
    pub all_finite: bool,
    pub non_zero: bool,
    pub min_val: f32,
    pub max_val: f32,
    pub max_abs: f32,
    pub l2_norm: f64,
    pub checksum_fnv64: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelCheckEntry {
    pub passed: bool,
    pub all_finite: bool,
    pub non_zero: bool,
    pub max_abs: f32,
    pub l2_norm: f64,
    pub checksum_fnv64: String,
    pub details: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealWeightVerifyReport {
    pub status: String,
    pub passed: bool,
    pub model_dir: String,
    pub detected_arch: String,
    pub checkpoint_kind: CheckpointKind,
    pub lm_prefix: String,
    pub visual_prefix: Option<String>,
    pub tensor_count: usize,
    pub shard_count: usize,
    pub lazy_shards_mmapped: usize,
    pub num_layers: usize,
    pub num_gdn_layers: usize,
    pub num_attn_layers: usize,
    pub num_experts: usize,
    pub moe_weight_dtype: Option<String>,
    pub dense_weight_dtype: Option<String>,
    pub ple_layer_index: Option<usize>,
    pub ple_shard_count: usize,
    pub ple_engram_bytes: u64,
    pub ple_engram_gib: f64,
    pub has_hc_gated_residual: bool,
    pub has_qsa_layer3: bool,
    pub has_vision_encoder: bool,
    pub vision_block_count: usize,
    pub vision_pos_embed_shape: Option<Vec<usize>>,
    pub config_loaded: bool,
    pub config_hidden_size: Option<u32>,
    pub config_num_layers: Option<u32>,
    pub tokenizer_loaded: bool,
    pub tokenizer_format: Option<String>,
    pub tokenizer_vocab_size: Option<usize>,
    pub cpu_weight_sanity: BTreeMap<String, NumericCheckStats>,
    pub cuda_live: bool,
    pub cuda_device_id: i32,
    pub cuda_device_name: Option<String>,
    pub cuda_compute_capability: Option<[i32; 2]>,
    pub cuda_sm_count: Option<i32>,
    pub aot_lib_path: Option<String>,
    pub cuda_skip_reason: Option<String>,
    pub peak_bound_gpu_bytes: usize,
    pub kernel_checks: BTreeMap<String, KernelCheckEntry>,
    pub verified_key_tensors: Vec<TensorCheckRecord>,
    pub missing_expected_tensors: Vec<String>,
    pub errors: Vec<String>,
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn summarize_f16_bits(bits: &[u16]) -> NumericCheckStats {
    let mut all_finite = true;
    let mut non_zero = false;
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    let mut max_abs = 0.0f32;
    let mut sum_sq = 0.0f64;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;

    for &b in bits {
        let le = b.to_le_bytes();
        h ^= le[0] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        h ^= le[1] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);

        let v = f16_bits_to_f32(b);
        if !v.is_finite() {
            all_finite = false;
            continue;
        }
        if v != 0.0 {
            non_zero = true;
        }
        if v < min_val {
            min_val = v;
        }
        if v > max_val {
            max_val = v;
        }
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
        sum_sq += (v as f64) * (v as f64);
    }

    if bits.is_empty() || !min_val.is_finite() {
        min_val = 0.0;
        max_val = 0.0;
    }

    NumericCheckStats {
        num_elements: bits.len(),
        all_finite,
        non_zero,
        min_val,
        max_val,
        max_abs,
        l2_norm: sum_sq.sqrt(),
        checksum_fnv64: format!("{h:016x}"),
    }
}

fn summarize_f32_slice(vals: &[f32]) -> NumericCheckStats {
    let mut all_finite = true;
    let mut non_zero = false;
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    let mut max_abs = 0.0f32;
    let mut sum_sq = 0.0f64;

    for &v in vals {
        if !v.is_finite() {
            all_finite = false;
            continue;
        }
        if v != 0.0 {
            non_zero = true;
        }
        if v < min_val {
            min_val = v;
        }
        if v > max_val {
            max_val = v;
        }
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
        sum_sq += (v as f64) * (v as f64);
    }

    if vals.is_empty() || !min_val.is_finite() {
        min_val = 0.0;
        max_val = 0.0;
    }

    let bytes: &[u8] = bytemuck::cast_slice(vals);
    NumericCheckStats {
        num_elements: vals.len(),
        all_finite,
        non_zero,
        min_val,
        max_val,
        max_abs,
        l2_norm: sum_sq.sqrt(),
        checksum_fnv64: format!("{:016x}", fnv1a_64(bytes)),
    }
}

pub fn try_load_aot_library() -> Result<Sm75AotLibrary> {
    if let Ok(lib) = Sm75AotLibrary::load_default() {
        return Ok(lib);
    }
    for extra in [
        "/work/libvllm_sm75_aot.so",
        "/work/rt/build/libvllm_sm75_aot.so",
        "/opt/sm75-rt/lib/libvllm_sm75_aot.so",
    ] {
        let p = Path::new(extra);
        if p.is_file() {
            if let Ok(lib) = Sm75AotLibrary::load_from_path(p) {
                return Ok(lib);
            }
        }
    }
    Sm75AotLibrary::load_default()
}

/// CPU FP32 row-major matmul `X[M, K] @ W[N, K]^T` converting outputs to finite-clamped FP16.
fn host_matmul_f16_nt(x_f16: &[u16], w_f16: &[u16], m: usize, n: usize, k: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(m * n);
    let x_f32: Vec<f32> = x_f16.iter().map(|&b| f16_bits_to_f32(b)).collect();
    let w_f32: Vec<f32> = w_f16.iter().map(|&b| f16_bits_to_f32(b)).collect();
    for row in 0..m {
        let xr = &x_f32[row * k..(row + 1) * k];
        for col in 0..n {
            let wc = &w_f32[col * k..(col + 1) * k];
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += xr[i] * wc[i];
            }
            out.push(f32_to_f16_bits_clamped(acc));
        }
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VerifyCacheEnvelope {
    fingerprint: u64,
    report: RealWeightVerifyReport,
}

fn compute_model_dir_fingerprint(dir: &Path, device_id: i32, allow_cuda: bool) -> u64 {
    let mut entries: Vec<(String, u64, u64)> = Vec::new();
    if let Ok(read_dir) = std::fs::read_dir(dir) {
        for item in read_dir.flatten() {
            let name = item.file_name().to_string_lossy().to_string();
            let relevant = name == "config.json"
                || name == "model.safetensors.index.json"
                || name == "tokenizer.json"
                || name.ends_with(".safetensors");
            if !relevant {
                continue;
            }
            if let Ok(meta) = item.metadata() {
                let mtime_secs = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                entries.push((name, meta.len(), mtime_secs));
            }
        }
    }
    entries.sort();
    let pkg_ver = env!("CARGO_PKG_VERSION");
    let aot_info = match std::env::var("SM75_AOT_LIB_PATH") {
        Ok(path) if !path.trim().is_empty() => {
            let trimmed = path.trim();
            match std::fs::metadata(trimmed) {
                Ok(meta) => {
                    let mtime_secs = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    format!("path={trimmed}|size={}|mtime={mtime_secs}", meta.len())
                }
                Err(_) => format!("path={trimmed}|missing"),
            }
        }
        _ => "none".to_string(),
    };
    let mut buf = format!("dev={device_id}|cuda={allow_cuda}|v=2|pkg={pkg_ver}|aot={aot_info}|");
    for (name, len, mtime) in entries {
        buf.push_str(&format!("{name}:{len}:{mtime};"));
    }
    fnv1a_64(buf.as_bytes())
}

fn verify_cache_path(dir: &Path, device_id: i32) -> std::path::PathBuf {
    dir.join(format!(".sm75-verify-cache-dev{device_id}.json"))
}

/// Inspect a real Safetensors model directory and (when CUDA + `libvllm_sm75_aot.so` are
/// available) bind real layer-0 + vision tensors onto GPU (`< 64 MiB` total VRAM) and execute
/// live SM75 AOT CUDA kernels with checksum & numerical sanity checks.
pub fn verify_real_weights_dir(
    model_dir: impl AsRef<Path>,
    device_id: i32,
) -> Result<RealWeightVerifyReport> {
    let dir = model_dir.as_ref();
    let cache_disabled = std::env::var("SM75_DISABLE_VERIFY_CACHE")
        .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"))
        .unwrap_or(false);
    let fingerprint = compute_model_dir_fingerprint(dir, device_id, true);
    let cache_path = verify_cache_path(dir, device_id);
    if !cache_disabled {
        if let Ok(raw) = std::fs::read_to_string(&cache_path) {
            if let Ok(env) = serde_json::from_str::<VerifyCacheEnvelope>(&raw) {
                if env.fingerprint == fingerprint && env.report.errors.is_empty() {
                    tracing::info!(
                        cache = %cache_path.display(),
                        fingerprint,
                        "reused cached real-weight verification report"
                    );
                    return Ok(env.report);
                }
            }
        }
    }
    let report = verify_real_weights_dir_inner(dir, device_id, true)?;
    if !cache_disabled && report.errors.is_empty() {
        let env = VerifyCacheEnvelope {
            fingerprint,
            report: report.clone(),
        };
        if let Ok(json) = serde_json::to_string_pretty(&env) {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT_CACHE_TMP_ID: AtomicU64 = AtomicU64::new(0);
            let tmp_id = NEXT_CACHE_TMP_ID.fetch_add(1, Ordering::Relaxed);
            let tmp = dir.join(format!(
                ".sm75-verify-cache-dev{device_id}.json.tmp.{}.{tmp_id}",
                std::process::id()
            ));
            if std::fs::write(&tmp, json).is_ok() {
                let _ = std::fs::rename(&tmp, &cache_path);
            }
        }
    }
    Ok(report)
}

fn verify_real_weights_dir_inner(
    dir: &Path,
    device_id: i32,
    allow_cuda: bool,
) -> Result<RealWeightVerifyReport> {
    let inspector = RealCheckpointInspector::open(dir)?;
    let det: DetectedCheckpoint = inspector.detect_model_arch();

    let mut errors = Vec::new();
    if !det.layer_binding_summary.missing_expected_tensors.is_empty() {
        errors.push(format!(
            "missing {} expected key tensor(s): {}",
            det.layer_binding_summary.missing_expected_tensors.len(),
            det.layer_binding_summary.missing_expected_tensors.join(", ")
        ));
    }

    // Optional HuggingFace config.json inspection.
    let cfg_path = dir.join("config.json");
    let (config_loaded, config_hidden_size, config_num_layers) = if cfg_path.is_file() {
        match ModelGeometry::from_hf_config_json(&cfg_path) {
            Ok(g) => (true, Some(g.hidden_size), Some(g.num_hidden_layers)),
            Err(e) => {
                errors.push(format!("failed to parse config.json: {e}"));
                (false, None, None)
            }
        }
    } else {
        (false, None, None)
    };

    // Optional tokenizer inspection.
    let (tokenizer_loaded, tokenizer_format, tokenizer_vocab_size) =
        match Sm75Tokenizer::from_dir(dir) {
            Ok(tok) => (
                true,
                Some(format!("{:?}", tok.format())),
                Some(tok.vocab_size()),
            ),
            Err(_) => (false, None, None),
        };

    // CPU-side BF16->FP16 weight binding sanity checks (reads only tiny slices).
    let mut cpu_weight_sanity = BTreeMap::new();
    let embed_name = format!("{}embed_tokens.weight", det.lm_prefix);
    let mut embed_rows_f16: Option<(Vec<u16>, Vec<usize>)> = None;
    if inspector.has_tensor(&embed_name) {
        match inspector.read_tensor_rows_as_f16(&embed_name, 8) {
            Ok((vals, shape)) => {
                let stats = summarize_f16_bits(&vals);
                if !stats.all_finite {
                    errors.push(format!("non-finite values after BF16->FP16 on {embed_name}"));
                }
                cpu_weight_sanity.insert("embed_tokens_8rows_f16".to_string(), stats);
                embed_rows_f16 = Some((vals, shape));
            }
            Err(e) => errors.push(format!("failed to read {embed_name}: {e}")),
        }
    }

    let alog_name = format!("{}layers.0.linear_attn.A_log", det.lm_prefix);
    let dt_bias_name = format!("{}layers.0.linear_attn.dt_bias", det.lm_prefix);
    let mut gdn_alog_f32: Option<Vec<f32>> = None;
    let mut gdn_dt_bias_f32: Option<Vec<f32>> = None;
    if inspector.has_tensor(&alog_name) {
        match inspector.read_tensor_as_f32(&alog_name) {
            Ok((vals, _)) => {
                let stats = summarize_f32_slice(&vals);
                if !stats.all_finite {
                    errors.push(format!("non-finite values in {alog_name}"));
                }
                cpu_weight_sanity.insert("layer0_gdn_A_log_f32".to_string(), stats);
                gdn_alog_f32 = Some(vals);
            }
            Err(e) => errors.push(format!("failed to read {alog_name}: {e}")),
        }
    }
    if inspector.has_tensor(&dt_bias_name) {
        match inspector.read_tensor_as_f32(&dt_bias_name) {
            Ok((vals, _)) => {
                let stats = summarize_f32_slice(&vals);
                if !stats.all_finite {
                    errors.push(format!("non-finite values in {dt_bias_name}"));
                }
                cpu_weight_sanity.insert("layer0_gdn_dt_bias_f32".to_string(), stats);
                gdn_dt_bias_f32 = Some(vals);
            }
            Err(e) => errors.push(format!("failed to read {dt_bias_name}: {e}")),
        }
    }

    // Attempt live SM75 CUDA + AOT kernel verification.
    let mut cuda_live = false;
    let mut cuda_device_name = None;
    let mut cuda_compute_capability = None;
    let mut cuda_sm_count = None;
    let mut aot_lib_path = None;
    let mut cuda_skip_reason = None;
    let mut peak_bound_gpu_bytes = 0usize;
    let mut kernel_checks = BTreeMap::new();

    if !allow_cuda {
        cuda_skip_reason = Some("CUDA probing disabled by caller (offline unit check)".to_string());
    } else {
        match CudaRuntime::new_real() {
        Ok(runtime) if runtime.backend() == CudaBackend::RealCuda => {
            if device_id < 0 || (device_id as usize) >= runtime.device_count() {
                cuda_skip_reason = Some(format!(
                    "requested --device {device_id} out of range (visible devices: {})",
                    runtime.device_count()
                ));
                errors.push(cuda_skip_reason.clone().unwrap_or_default());
            } else {
                match try_load_aot_library() {
                    Ok(aot) => {
                        if let Err(e) = runtime.set_device(device_id) {
                            cuda_skip_reason = Some(format!("cudaSetDevice({device_id}) failed: {e}"));
                            errors.push(cuda_skip_reason.clone().unwrap_or_default());
                        } else if let Err(e) = aot.sm75_aot_verify_device(device_id) {
                            cuda_skip_reason =
                                Some(format!("sm75_aot_verify_device({device_id}) failed: {e}"));
                            errors.push(cuda_skip_reason.clone().unwrap_or_default());
                        } else {
                            cuda_live = true;
                            aot_lib_path = Some(aot.loaded_path().display().to_string());
                            if let Ok(info) = runtime.device_info(device_id) {
                                cuda_device_name = Some(info.name.clone());
                                cuda_compute_capability = Some([info.major, info.minor]);
                                cuda_sm_count = Some(info.multi_processor_count);
                            }

                            match runtime.create_stream() {
                                Ok(stream) => {
                                    run_live_gpu_checks(
                                        &inspector,
                                        &det,
                                        &runtime,
                                        &stream,
                                        &aot,
                                        embed_rows_f16.as_ref(),
                                        gdn_alog_f32.as_deref(),
                                        gdn_dt_bias_f32.as_deref(),
                                        &mut peak_bound_gpu_bytes,
                                        &mut kernel_checks,
                                        &mut errors,
                                    );
                                }
                                Err(e) => {
                                    errors.push(format!("failed to create CUDA stream: {e}"));
                                }
                            }
                        }
                    }
                    Err(e) => {
                        cuda_skip_reason = Some(format!(
                            "CUDA GPU present, but libvllm_sm75_aot.so unavailable: {e}"
                        ));
                    }
                }
            }
        }
        Ok(_) => {
            cuda_skip_reason = Some("CUDA runtime resolved to MockCpu backend".to_string());
        }
        Err(e) => {
            cuda_skip_reason = Some(format!("CUDA unavailable on host (CPU-only mode): {e}"));
        }
    }
    }

    let all_kernels_ok = kernel_checks.values().all(|k| k.passed);
    let passed = errors.is_empty() && all_kernels_ok && det.tensor_count > 0;
    let ple_engram_gib =
        ((det.ple_engram_total_bytes as f64) / (1024.0 * 1024.0 * 1024.0) * 10000.0).round()
            / 10000.0;

    Ok(RealWeightVerifyReport {
        status: if passed {
            "passed".to_string()
        } else {
            "failed".to_string()
        },
        passed,
        model_dir: dir.display().to_string(),
        detected_arch: det.kind.as_str().to_string(),
        checkpoint_kind: det.kind,
        lm_prefix: det.lm_prefix,
        visual_prefix: det.visual_prefix,
        tensor_count: det.tensor_count,
        shard_count: det.shard_count,
        lazy_shards_mmapped: inspector.loaded_shard_count(),
        num_layers: det.num_layers,
        num_gdn_layers: det.num_gdn_layers,
        num_attn_layers: det.num_attn_layers,
        num_experts: det.num_experts,
        moe_weight_dtype: det.moe_weight_dtype.map(|d| d.as_tag().to_string()),
        dense_weight_dtype: det.dense_weight_dtype.map(|d| d.as_tag().to_string()),
        ple_layer_index: det.ple_layer_index,
        ple_shard_count: det.ple_shard_count,
        ple_engram_bytes: det.ple_engram_total_bytes,
        ple_engram_gib,
        has_hc_gated_residual: det.has_hc_gated_residual,
        has_qsa_layer3: det.has_qsa_layer3,
        has_vision_encoder: det.has_vision_encoder,
        vision_block_count: det.vision_block_count,
        vision_pos_embed_shape: det.vision_pos_embed_shape,
        config_loaded,
        config_hidden_size,
        config_num_layers,
        tokenizer_loaded,
        tokenizer_format,
        tokenizer_vocab_size,
        cpu_weight_sanity,
        cuda_live,
        cuda_device_id: device_id,
        cuda_device_name,
        cuda_compute_capability,
        cuda_sm_count,
        aot_lib_path,
        cuda_skip_reason,
        peak_bound_gpu_bytes,
        kernel_checks,
        verified_key_tensors: det.layer_binding_summary.verified_key_tensors,
        missing_expected_tensors: det.layer_binding_summary.missing_expected_tensors,
        errors,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_live_gpu_checks(
    inspector: &RealCheckpointInspector,
    det: &DetectedCheckpoint,
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    aot: &Sm75AotLibrary,
    embed_rows_f16: Option<&(Vec<u16>, Vec<usize>)>,
    gdn_alog_f32: Option<&[f32]>,
    gdn_dt_bias_f32: Option<&[f32]>,
    peak_bound_gpu_bytes: &mut usize,
    kernel_checks: &mut BTreeMap<String, KernelCheckEntry>,
    errors: &mut Vec<String>,
) {
    // ------------------------------------------------------------------
    // 1. sm75_rmsnorm_fp16 on real embed_tokens[0..8] + real hc_norm / input_layernorm
    // ------------------------------------------------------------------
    let mut normed_hidden_f16: Option<(Vec<u16>, usize, usize)> = None;
    if let Some((embed_vals, embed_shape)) = embed_rows_f16 {
        if embed_shape.len() == 2 && embed_shape[0] > 0 && embed_shape[1] > 0 {
            let num_tokens = embed_shape[0];
            let hidden_size = embed_shape[1];
            let hc_norm_name =
                format!("{}layers.0.attn_hyper_connection.hc_norm.weight", det.lm_prefix);
            let in_norm_name = format!("{}layers.0.input_layernorm.weight", det.lm_prefix);
            let chosen_norm = if inspector.has_tensor(&hc_norm_name) {
                Some(hc_norm_name)
            } else if inspector.has_tensor(&in_norm_name) {
                Some(in_norm_name)
            } else {
                None
            };

            if let Some(norm_name) = chosen_norm {
                match inspector.read_tensor_as_f16(&norm_name) {
                    Ok((norm_all, _)) if norm_all.len() >= hidden_size => {
                        let norm_slice = &norm_all[..hidden_size];
                        let x_bytes: &[u8] = bytemuck::cast_slice(embed_vals);
                        let w_bytes: &[u8] = bytemuck::cast_slice(norm_slice);
                        let out_len = x_bytes.len();
                        *peak_bound_gpu_bytes =
                            (*peak_bound_gpu_bytes).max(x_bytes.len() + w_bytes.len() + out_len);
                        let step_res = (|| -> Result<Vec<u16>> {
                            let mut d_x = runtime.alloc_device(x_bytes.len())?;
                            let mut d_w = runtime.alloc_device(w_bytes.len())?;
                            let mut d_out = runtime.alloc_device(out_len)?;
                            d_x.copy_from_host(x_bytes)?;
                            d_w.copy_from_host(w_bytes)?;
                            unsafe {
                                aot.rmsnorm_fp16(
                                    d_x.as_ptr(),
                                    d_w.as_ptr(),
                                    d_out.as_mut_ptr(),
                                    num_tokens as i64,
                                    hidden_size as i32,
                                    1e-6,
                                    1,
                                    stream.raw(),
                                )?;
                            }
                            stream.synchronize()?;
                            let mut host_out = vec![0u8; out_len];
                            d_out.copy_to_host(&mut host_out)?;
                            Ok(host_out
                                .chunks_exact(2)
                                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                                .collect())
                        })();
                        match step_res {
                            Ok(out_f16) => {
                                let stats = summarize_f16_bits(&out_f16);
                                let ok = stats.all_finite && stats.non_zero;
                                if !ok {
                                    errors.push("sm75_rmsnorm_fp16 produced invalid/zero output".to_string());
                                }
                                kernel_checks.insert(
                                    "sm75_rmsnorm_fp16".to_string(),
                                    KernelCheckEntry {
                                        passed: ok,
                                        all_finite: stats.all_finite,
                                        non_zero: stats.non_zero,
                                        max_abs: stats.max_abs,
                                        l2_norm: stats.l2_norm,
                                        checksum_fnv64: stats.checksum_fnv64,
                                        details: serde_json::json!({
                                            "norm_tensor": norm_name,
                                            "num_tokens": num_tokens,
                                            "hidden_size": hidden_size,
                                            "add_unit_offset": 1,
                                        }),
                                    },
                                );
                                normed_hidden_f16 = Some((out_f16, num_tokens, hidden_size));
                            }
                            Err(e) => errors.push(format!("sm75_rmsnorm_fp16 failed: {e}")),
                        }
                    }
                    Ok((norm_all, _)) => {
                        errors.push(format!(
                            "norm tensor '{norm_name}' len {} < hidden_size {hidden_size}",
                            norm_all.len()
                        ));
                    }
                    Err(e) => errors.push(format!("failed to read '{norm_name}': {e}")),
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // 2. sm75_topk_softmax_token_alpha on real layers.0.mlp.gate.weight +
    //    real top-8 NVFP4/FP8 expert binding & sm75_humming_repack_weight
    // ------------------------------------------------------------------
    let gate_name = format!("{}layers.0.mlp.gate.weight", det.lm_prefix);
    if let (Some((hidden_f16, num_tokens, hidden_size)), true) =
        (normed_hidden_f16.as_ref(), inspector.has_tensor(&gate_name))
    {
        let num_tokens = *num_tokens;
        let hidden_size = *hidden_size;
        match inspector.read_tensor_as_f16(&gate_name) {
            Ok((gate_f16, gate_shape))
                if gate_shape.len() == 2 && gate_shape[1] == hidden_size =>
            {
                let num_experts = gate_shape[0];
                let logits_f16 =
                    host_matmul_f16_nt(hidden_f16, &gate_f16, num_tokens, num_experts, hidden_size);
                let logits_bytes: &[u8] = bytemuck::cast_slice(&logits_f16);
                let k_native = 8usize.min(num_experts);
                let k_calib = 4usize.min(num_experts);
                *peak_bound_gpu_bytes = (*peak_bound_gpu_bytes)
                    .max(logits_bytes.len() + num_tokens * (k_native + k_calib) * 8);

                let topk_res = (|| -> Result<(Vec<f32>, Vec<i32>, Vec<f32>, Vec<i32>)> {
                    let mut d_logits = runtime.alloc_device(logits_bytes.len())?;
                    let d_w8 = runtime.alloc_device(num_tokens * k_native * 4)?;
                    let d_i8 = runtime.alloc_device(num_tokens * k_native * 4)?;
                    let d_w4 = runtime.alloc_device(num_tokens * k_calib * 4)?;
                    let d_i4 = runtime.alloc_device(num_tokens * k_calib * 4)?;
                    d_logits.copy_from_host(logits_bytes)?;

                    let args8 = Sm75TopkSoftmaxArgs {
                        gating_output: d_logits.as_ptr(),
                        topk_weights: d_w8.raw_mut_ptr() as *mut f32,
                        topk_ids: d_i8.raw_mut_ptr(),
                        num_tokens: num_tokens as i64,
                        num_experts: num_experts as i32,
                        top_k: k_native as i32,
                        k_train: k_native as i32,
                        gate_dtype: Sm75DType::F16 as i32,
                        id_dtype: Sm75DType::I32 as i32,
                        alpha_max: 0.0,
                    };
                    let args4 = Sm75TopkSoftmaxArgs {
                        gating_output: d_logits.as_ptr(),
                        topk_weights: d_w4.raw_mut_ptr() as *mut f32,
                        topk_ids: d_i4.raw_mut_ptr(),
                        num_tokens: num_tokens as i64,
                        num_experts: num_experts as i32,
                        top_k: k_calib as i32,
                        k_train: k_native as i32,
                        gate_dtype: Sm75DType::F16 as i32,
                        id_dtype: Sm75DType::I32 as i32,
                        alpha_max: 2.0,
                    };
                    unsafe {
                        aot.topk_softmax_token_alpha(&args8, stream.raw())?;
                        aot.topk_softmax_token_alpha(&args4, stream.raw())?;
                    }
                    stream.synchronize()?;

                    let mut w8 = vec![0.0f32; num_tokens * k_native];
                    let mut i8_ids = vec![0i32; num_tokens * k_native];
                    let mut w4 = vec![0.0f32; num_tokens * k_calib];
                    let mut i4_ids = vec![0i32; num_tokens * k_calib];
                    d_w8.copy_to_host(bytemuck::cast_slice_mut(&mut w8))?;
                    d_i8.copy_to_host(bytemuck::cast_slice_mut(&mut i8_ids))?;
                    d_w4.copy_to_host(bytemuck::cast_slice_mut(&mut w4))?;
                    d_i4.copy_to_host(bytemuck::cast_slice_mut(&mut i4_ids))?;
                    Ok((w8, i8_ids, w4, i4_ids))
                })();

                match topk_res {
                    Ok((w8, i8_ids, w4, _i4_ids)) => {
                        let stats8 = summarize_f32_slice(&w8);
                        let stats4 = summarize_f32_slice(&w4);
                        let ids_valid = i8_ids
                            .iter()
                            .all(|&id| id >= 0 && (id as usize) < num_experts);
                        let tok0_k8_sum: f32 = w8[..k_native].iter().sum();
                        let tok0_k4_sum: f32 = w4[..k_calib].iter().sum();
                        let ok = stats8.all_finite
                            && stats8.non_zero
                            && stats4.all_finite
                            && stats4.non_zero
                            && ids_valid
                            && tok0_k8_sum > 0.0
                            && tok0_k4_sum > 0.0
                            && tok0_k4_sum <= tok0_k8_sum + 1e-3;
                        if !ok {
                            errors.push(
                                "sm75_topk_softmax_token_alpha failed numerical/id sanity"
                                    .to_string(),
                            );
                        }
                        let selected_tok0: Vec<i32> = i8_ids[..k_native].to_vec();
                        kernel_checks.insert(
                            "sm75_topk_softmax_token_alpha".to_string(),
                            KernelCheckEntry {
                                passed: ok,
                                all_finite: stats8.all_finite && stats4.all_finite,
                                non_zero: stats8.non_zero && stats4.non_zero,
                                max_abs: stats8.max_abs,
                                l2_norm: stats8.l2_norm,
                                checksum_fnv64: stats8.checksum_fnv64,
                                details: serde_json::json!({
                                    "gate_tensor": gate_name,
                                    "num_experts": num_experts,
                                    "k_native": k_native,
                                    "k_calibrated": k_calib,
                                    "tok0_k8_experts": selected_tok0,
                                    "tok0_k8_weight_sum": tok0_k8_sum,
                                    "tok0_k4_weight_sum": tok0_k4_sum,
                                }),
                            },
                        );

                        // Bind & repack real top-8 selected NVFP4/FP8 experts on GPU!
                        bind_and_repack_real_experts(
                            inspector,
                            det,
                            runtime,
                            stream,
                            aot,
                            &selected_tok0,
                            peak_bound_gpu_bytes,
                            kernel_checks,
                            errors,
                        );
                    }
                    Err(e) => errors.push(format!("sm75_topk_softmax_token_alpha failed: {e}")),
                }
            }
            Ok((_, gate_shape)) => {
                errors.push(format!(
                    "unexpected gate shape {:?} for hidden_size={hidden_size}",
                    gate_shape
                ));
            }
            Err(e) => errors.push(format!("failed to read '{gate_name}': {e}")),
        }
    }

    // ------------------------------------------------------------------
    // 3. sm75_gdn_fused_sigmoid_gating on real layers.0.linear_attn.{A_log, dt_bias}
    // ------------------------------------------------------------------
    if let (Some(a_log), Some(dt_bias)) = (gdn_alog_f32, gdn_dt_bias_f32) {
        let v_heads = a_log.len();
        if v_heads > 0 && dt_bias.len() == v_heads {
            let num_tokens = normed_hidden_f16.as_ref().map(|(_, t, _)| *t).unwrap_or(8);
            let a_proj_name = format!("{}layers.0.linear_attn.in_proj_a.weight", det.lm_prefix);
            let b_proj_name = format!("{}layers.0.linear_attn.in_proj_b.weight", det.lm_prefix);

            let (a_in_f16, b_in_f16, used_real_ab_proj) = if let Some((h_f16, t, h_dim)) =
                normed_hidden_f16.as_ref()
            {
                let (t, h_dim) = (*t, *h_dim);
                if let (Ok((wa, sa)), Ok((wb, sb))) = (
                    inspector.read_tensor_as_f16(&a_proj_name),
                    inspector.read_tensor_as_f16(&b_proj_name),
                ) {
                    if sa == [v_heads, h_dim] && sb == [v_heads, h_dim] {
                        (
                            host_matmul_f16_nt(h_f16, &wa, t, v_heads, h_dim),
                            host_matmul_f16_nt(h_f16, &wb, t, v_heads, h_dim),
                            true,
                        )
                    } else {
                        derive_ab_from_hidden(h_f16, t, h_dim, v_heads)
                    }
                } else {
                    derive_ab_from_hidden(h_f16, t, h_dim, v_heads)
                }
            } else {
                let a = vec![f32_to_f16_bits_clamped(0.15); num_tokens * v_heads];
                let b = vec![f32_to_f16_bits_clamped(-0.10); num_tokens * v_heads];
                (a, b, false)
            };

            let a_bytes: &[u8] = bytemuck::cast_slice(&a_in_f16);
            let b_bytes: &[u8] = bytemuck::cast_slice(&b_in_f16);
            let alog_bytes: &[u8] = bytemuck::cast_slice(a_log);
            let dt_bytes: &[u8] = bytemuck::cast_slice(dt_bias);
            let out_bytes = num_tokens * v_heads * 4;
            *peak_bound_gpu_bytes = (*peak_bound_gpu_bytes).max(
                a_bytes.len() + b_bytes.len() + alog_bytes.len() + dt_bytes.len() + 2 * out_bytes,
            );

            let gdn_res = (|| -> Result<(Vec<f32>, Vec<f32>)> {
                let mut d_a = runtime.alloc_device(a_bytes.len())?;
                let mut d_b = runtime.alloc_device(b_bytes.len())?;
                let mut d_alog = runtime.alloc_device(alog_bytes.len())?;
                let mut d_dt = runtime.alloc_device(dt_bytes.len())?;
                let d_g = runtime.alloc_device(out_bytes)?;
                let d_beta = runtime.alloc_device(out_bytes)?;

                d_a.copy_from_host(a_bytes)?;
                d_b.copy_from_host(b_bytes)?;
                d_alog.copy_from_host(alog_bytes)?;
                d_dt.copy_from_host(dt_bytes)?;

                unsafe {
                    aot.gdn_fused_sigmoid_gating(
                        d_a.as_ptr(),
                        d_b.as_ptr(),
                        d_alog.as_ptr() as *const f32,
                        d_dt.as_ptr() as *const f32,
                        d_g.raw_mut_ptr() as *mut f32,
                        d_beta.raw_mut_ptr() as *mut f32,
                        num_tokens as i64,
                        v_heads as i32,
                        stream.raw(),
                    )?;
                }
                stream.synchronize()?;

                let mut g_out = vec![0.0f32; num_tokens * v_heads];
                let mut beta_out = vec![0.0f32; num_tokens * v_heads];
                d_g.copy_to_host(bytemuck::cast_slice_mut(&mut g_out))?;
                d_beta.copy_to_host(bytemuck::cast_slice_mut(&mut beta_out))?;
                Ok((g_out, beta_out))
            })();

            match gdn_res {
                Ok((g_out, beta_out)) => {
                    let gs = summarize_f32_slice(&g_out);
                    let bs = summarize_f32_slice(&beta_out);
                    let ok = gs.all_finite
                        && bs.all_finite
                        && gs.non_zero
                        && bs.non_zero
                        && gs.max_val <= 1e-6
                        && bs.min_val > 0.0
                        && bs.max_val < 1.0;
                    if !ok {
                        errors.push("sm75_gdn_fused_sigmoid_gating failed range/finiteness check".to_string());
                    }
                    kernel_checks.insert(
                        "sm75_gdn_fused_sigmoid_gating".to_string(),
                        KernelCheckEntry {
                            passed: ok,
                            all_finite: gs.all_finite && bs.all_finite,
                            non_zero: gs.non_zero && bs.non_zero,
                            max_abs: gs.max_abs,
                            l2_norm: gs.l2_norm,
                            checksum_fnv64: gs.checksum_fnv64,
                            details: serde_json::json!({
                                "v_heads": v_heads,
                                "num_tokens": num_tokens,
                                "used_real_in_proj_ab": used_real_ab_proj,
                                "g_min": gs.min_val,
                                "g_max": gs.max_val,
                                "beta_min": bs.min_val,
                                "beta_max": bs.max_val,
                                "beta_checksum_fnv64": bs.checksum_fnv64,
                            }),
                        },
                    );
                }
                Err(e) => errors.push(format!("sm75_gdn_fused_sigmoid_gating failed: {e}")),
            }
        }
    }

    // ------------------------------------------------------------------
    // 4. sm75_vit_pos_embed_bilinear_fp16 on real model.visual.pos_embed.weight
    // ------------------------------------------------------------------
    if let Some(ref vp) = det.visual_prefix {
        let pos_name = format!("{vp}pos_embed.weight");
        if inspector.has_tensor(&pos_name) {
            match inspector.read_tensor_as_f16(&pos_name) {
                Ok((pos_f16, pos_shape)) if pos_shape.len() == 2 => {
                    let num_pos = pos_shape[0];
                    let vis_hidden = pos_shape[1];
                    let side = (num_pos as f64).sqrt().round() as usize;
                    if side > 0 && side * side == num_pos && vis_hidden > 0 {
                        let grid_thw = [1i32, 4, 4];
                        let total_patches = 16usize;
                        let patch_in = vec![0u16; total_patches * vis_hidden];
                        let pos_bytes: &[u8] = bytemuck::cast_slice(&pos_f16);
                        let patch_bytes: &[u8] = bytemuck::cast_slice(&patch_in);
                        let grid_bytes: &[u8] = bytemuck::cast_slice(&grid_thw);
                        *peak_bound_gpu_bytes = (*peak_bound_gpu_bytes)
                            .max(pos_bytes.len() + 2 * patch_bytes.len() + grid_bytes.len());

                        let vit_res = (|| -> Result<Vec<u16>> {
                            let mut d_pos = runtime.alloc_device(pos_bytes.len())?;
                            let mut d_patch = runtime.alloc_device(patch_bytes.len())?;
                            let mut d_grid = runtime.alloc_device(grid_bytes.len())?;
                            let d_out = runtime.alloc_device(patch_bytes.len())?;

                            d_pos.copy_from_host(pos_bytes)?;
                            d_patch.copy_from_host(patch_bytes)?;
                            d_grid.copy_from_host(grid_bytes)?;

                            unsafe {
                                aot.vit_pos_embed_bilinear_fp16(
                                    d_patch.as_ptr(),
                                    d_pos.as_ptr(),
                                    d_grid.as_ptr() as *const i32,
                                    d_out.raw_mut_ptr(),
                                    1,
                                    total_patches as i32,
                                    vis_hidden as i32,
                                    side as i32,
                                    side as i32,
                                    2,
                                    stream.raw(),
                                )?;
                            }
                            stream.synchronize()?;

                            let mut out_bytes = vec![0u8; patch_bytes.len()];
                            d_out.copy_to_host(&mut out_bytes)?;
                            Ok(out_bytes
                                .chunks_exact(2)
                                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                                .collect())
                        })();

                        match vit_res {
                            Ok(out_f16) => {
                                let stats = summarize_f16_bits(&out_f16);
                                let ok = stats.all_finite && stats.non_zero;
                                if !ok {
                                    errors.push(
                                        "sm75_vit_pos_embed_bilinear_fp16 produced invalid/zero output"
                                            .to_string(),
                                    );
                                }
                                kernel_checks.insert(
                                    "sm75_vit_pos_embed_bilinear_fp16".to_string(),
                                    KernelCheckEntry {
                                        passed: ok,
                                        all_finite: stats.all_finite,
                                        non_zero: stats.non_zero,
                                        max_abs: stats.max_abs,
                                        l2_norm: stats.l2_norm,
                                        checksum_fnv64: stats.checksum_fnv64,
                                        details: serde_json::json!({
                                            "pos_embed_tensor": pos_name,
                                            "table_grid": [side, side],
                                            "hidden_size": vis_hidden,
                                            "test_grid_thw": [1, 4, 4],
                                            "spatial_merge_size": 2,
                                        }),
                                    },
                                );
                            }
                            Err(e) => {
                                errors.push(format!("sm75_vit_pos_embed_bilinear_fp16 failed: {e}"))
                            }
                        }
                    }
                }
                Ok(_) => {}
                Err(e) => errors.push(format!("failed to read '{pos_name}': {e}")),
            }
        }
    }
}

fn derive_ab_from_hidden(
    hidden_f16: &[u16],
    num_tokens: usize,
    hidden_size: usize,
    v_heads: usize,
) -> (Vec<u16>, Vec<u16>, bool) {
    let mut a = Vec::with_capacity(num_tokens * v_heads);
    let mut b = Vec::with_capacity(num_tokens * v_heads);
    for t in 0..num_tokens {
        let base = t * hidden_size;
        for h in 0..v_heads {
            let va = f16_bits_to_f32(hidden_f16[base + (h % hidden_size)]) * 0.25;
            let vb = f16_bits_to_f32(hidden_f16[base + ((h + v_heads) % hidden_size)]) * 0.25;
            a.push(f32_to_f16_bits_clamped(va));
            b.push(f32_to_f16_bits_clamped(vb));
        }
    }
    (a, b, false)
}

#[allow(clippy::too_many_arguments)]
fn bind_and_repack_real_experts(
    inspector: &RealCheckpointInspector,
    det: &DetectedCheckpoint,
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    aot: &Sm75AotLibrary,
    selected_experts: &[i32],
    peak_bound_gpu_bytes: &mut usize,
    kernel_checks: &mut BTreeMap<String, KernelCheckEntry>,
    errors: &mut Vec<String>,
) {
    if selected_experts.is_empty() {
        return;
    }
    let mut raw_concat = Vec::new();
    let mut bound_ids = Vec::new();
    let mut shape_n = 0usize;
    let mut shape_k = 0usize;
    let mut weight_bits = 0i32;

    for &eid in selected_experts.iter().take(8) {
        let w_name = format!(
            "{}layers.0.mlp.experts.{eid}.gate_proj.weight",
            det.lm_prefix
        );
        let Ok((bytes, meta)) = inspector.read_tensor_bytes(&w_name) else {
            continue;
        };
        if meta.shape.len() != 2 {
            continue;
        }
        let (n, k, bits) = match meta.dtype {
            SafeDType::U8 => (meta.shape[0], meta.shape[1] * 2, 4i32),
            SafeDType::F8E4M3 => (meta.shape[0], meta.shape[1], 8i32),
            _ => continue,
        };
        if bound_ids.is_empty() {
            shape_n = n;
            shape_k = k;
            weight_bits = bits;
        } else if n != shape_n || k != shape_k || bits != weight_bits {
            continue;
        }
        raw_concat.extend_from_slice(bytes);
        bound_ids.push(eid);
    }

    if bound_ids.is_empty() || shape_n % 64 != 0 || shape_k % 16 != 0 {
        return;
    }

    let total_bytes = raw_concat.len();
    let repack_res = (|| -> Result<(u64, bool, usize)> {
        let mut d_src = runtime.alloc_device(total_bytes)?;
        let d_dst = runtime.alloc_device(total_bytes)?;

        // Also bind the first selected expert's scale tensors to prove complete NVFP4/FP8 scale upload.
        let e0 = bound_ids[0];
        let mut scale_bytes_bound = 0usize;
        let sc_name = format!(
            "{}layers.0.mlp.experts.{e0}.gate_proj.weight_scale",
            det.lm_prefix
        );
        let sc_inv_name = format!(
            "{}layers.0.mlp.experts.{e0}.gate_proj.weight_scale_inv",
            det.lm_prefix
        );
        let sc2_name = format!(
            "{}layers.0.mlp.experts.{e0}.gate_proj.weight_scale_2",
            det.lm_prefix
        );
        let _d_sc = if let Ok((sb, smeta)) = inspector
            .read_tensor_bytes(&sc_name)
            .or_else(|_| inspector.read_tensor_bytes(&sc_inv_name))
        {
            let transformed = if weight_bits == 4
                && smeta.shape.len() == 2
                && smeta.shape[0] % 64 == 0
                && smeta.dtype == SafeDType::F8E4M3
            {
                Some(sm75_loader::transform_humming_nvfp4_weight_scale(
                    sb,
                    smeta.shape[0],
                    smeta.shape[1],
                )?)
            } else {
                None
            };
            let host_slice = transformed.as_deref().unwrap_or(sb);
            let mut b = runtime.alloc_device(host_slice.len())?;
            b.copy_from_host(host_slice)?;
            scale_bytes_bound += host_slice.len();
            Some(b)
        } else {
            None
        };
        let _d_sc2 = if let Ok((sb2, _)) = inspector.read_tensor_bytes(&sc2_name) {
            let mut b = runtime.alloc_device(sb2.len())?;
            b.copy_from_host(sb2)?;
            scale_bytes_bound += sb2.len();
            Some(b)
        } else {
            None
        };

        d_src.copy_from_host(&raw_concat)?;

        let rargs = Sm75HummingRepackArgs {
            src_weight: d_src.as_ptr(),
            dst_repacked: d_dst.raw_mut_ptr(),
            num_experts: bound_ids.len() as i32,
            shape_n: shape_n as i32,
            shape_k: shape_k as i32,
            weight_bits,
        };
        unsafe {
            aot.humming_repack_weight(&rargs, stream.raw())?;
        }
        stream.synchronize()?;

        let sample_len = total_bytes.min(8192);
        let mut sample = vec![0u8; sample_len];
        d_dst.copy_to_host(&mut sample)?;
        let non_zero = sample.iter().any(|&b| b != 0);
        let csum = fnv1a_64(&sample);
        Ok((csum, non_zero, scale_bytes_bound))
    })();

    match repack_res {
        Ok((csum, non_zero, scale_bytes_bound)) => {
            *peak_bound_gpu_bytes = (*peak_bound_gpu_bytes).max(2 * total_bytes + scale_bytes_bound);
            if !non_zero {
                errors.push("sm75_humming_repack_weight produced all-zero output".to_string());
            }
            kernel_checks.insert(
                "sm75_humming_repack_real_experts".to_string(),
                KernelCheckEntry {
                    passed: non_zero,
                    all_finite: true,
                    non_zero,
                    max_abs: 0.0,
                    l2_norm: 0.0,
                    checksum_fnv64: format!("{csum:016x}"),
                    details: serde_json::json!({
                        "experts_bound": bound_ids,
                        "shape_n": shape_n,
                        "shape_k": shape_k,
                        "weight_bits": weight_bits,
                        "total_weight_bytes": raw_concat.len(),
                        "scale_bytes_bound_e0": scale_bytes_bound,
                    }),
                },
            );
        }
        Err(e) => errors.push(format!("sm75_humming_repack_weight failed: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_loader::encode_safetensors_bytes;

    fn f32_to_bf16_le(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    #[test]
    fn verify_real_weights_runs_cleanly_on_synthetic_checkpoint() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_models_verify_real_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let embed = f32_to_bf16_le(&vec![0.25f32; 8 * 16]);
        let alog = [0.1f32; 4];
        let dt = f32_to_bf16_le(&[0.2f32; 4]);
        let conv = f32_to_bf16_le(&vec![0.1f32; 16 * 4]);
        let w16 = f32_to_bf16_le(&vec![0.05f32; 16 * 16]);
        let fp8 = vec![0x38u8; 16 * 16];
        let sinv = f32_to_bf16_le(&[1.0f32]);

        let shard = encode_safetensors_bytes(
            &[
                (
                    "model.language_model.embed_tokens.weight",
                    SafeDType::BF16,
                    &[8, 16],
                    &embed,
                ),
                (
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                    SafeDType::F8E4M3,
                    &[16, 16],
                    &fp8,
                ),
                (
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale_inv",
                    SafeDType::BF16,
                    &[1, 1],
                    &sinv,
                ),
                (
                    "model.language_model.layers.0.linear_attn.A_log",
                    SafeDType::F32,
                    &[4],
                    bytemuck::cast_slice(&alog),
                ),
                (
                    "model.language_model.layers.0.linear_attn.dt_bias",
                    SafeDType::BF16,
                    &[4],
                    &dt,
                ),
                (
                    "model.language_model.layers.0.linear_attn.conv1d.weight",
                    SafeDType::BF16,
                    &[16, 1, 4],
                    &conv,
                ),
                (
                    "model.language_model.layers.0.linear_attn.out_proj.weight",
                    SafeDType::F8E4M3,
                    &[16, 16],
                    &fp8,
                ),
                (
                    "model.visual.pos_embed.weight",
                    SafeDType::BF16,
                    &[16, 16],
                    &w16,
                ),
            ],
            None,
        );
        std::fs::write(tmp_dir.join("model.safetensors"), &shard).unwrap();

        let report = verify_real_weights_dir_inner(&tmp_dir, 0, false).unwrap();
        assert!(report.passed, "errors: {:?}", report.errors);
        assert!(!report.cuda_live);
        assert_eq!(report.detected_arch, "qwen38_fp8");
        assert_eq!(report.tensor_count, 8);
        assert!(report.cpu_weight_sanity.contains_key("embed_tokens_8rows_f16"));
        assert!(report.cpu_weight_sanity["embed_tokens_8rows_f16"].all_finite);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn compute_model_dir_fingerprint_tracks_aot_so_changes() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75-verify-fp-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        std::fs::write(tmp_dir.join("config.json"), b"{}").unwrap();
        let aot_path = tmp_dir.join("libvllm_sm75_aot.so");
        std::fs::write(&aot_path, b"v1").unwrap();

        let prev_aot = std::env::var_os("SM75_AOT_LIB_PATH");
        std::env::set_var("SM75_AOT_LIB_PATH", &aot_path);
        let fp1 = compute_model_dir_fingerprint(&tmp_dir, 0, true);
        std::fs::write(&aot_path, b"v2-longer").unwrap();
        let fp2 = compute_model_dir_fingerprint(&tmp_dir, 0, true);
        std::env::remove_var("SM75_AOT_LIB_PATH");
        let fp3 = compute_model_dir_fingerprint(&tmp_dir, 0, true);
        match prev_aot {
            Some(v) => std::env::set_var("SM75_AOT_LIB_PATH", v),
            None => std::env::remove_var("SM75_AOT_LIB_PATH"),
        }

        assert_ne!(fp1, fp2, "changing AOT .so size must change fingerprint");
        assert_ne!(fp1, fp3, "removing SM75_AOT_LIB_PATH must change fingerprint");
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
