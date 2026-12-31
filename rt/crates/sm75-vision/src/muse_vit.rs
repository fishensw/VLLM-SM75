//! Muse-Glimmer-1.5 ViT-G/14 Vision Encoder (`MuseVisionTransformer`) implementing
//! `sm75_core::VisionEncoder` with ModelOpt `W4A16_NVFP4 + MXFP8` native packed weights and
//! `SM75_VISION=ephemeral|resident|0` lifecycle (default `ephemeral`: **0 GiB GPU VRAM idle**).
//!
//! Strictly aligned pixel-for-pixel and layer-for-layer with `fastllm_muse_glimmer_vision.cpp`,
//! `config.json`, `processor_config.json`, and `nvfp4_qat_spec.json`:
//! - 50 layers (`3:1 window_attention / full_attention` for L0..L47, L48=`window`, L49=`full`)
//! - `hidden_size = 1536`, `intermediate_size = 8960` (GELU), `num_heads = 16`, `head_dim = 96`
//! - `layer_norm_eps = 1e-5`, `pos_emb_height = pos_emb_width = 32`, `rope_theta = 10000.0`
//! - `32x32` window packing; 2D RoPE uses 1-indexed `(x = c + 1, y = r + 1)` with NeoX half-split
//! - `use_ij_pos_encoding`: transposed spatial grid, half-pixel bilinear interpolation, zero pad
//! - `2x2` channel-first fold `[n/4, 6144]` -> `vision_adapter.fc1` (`6144->4096`) -> GELU
//!   -> `vision_adapter.fc2` (`4096->4096`) -> GELU -> `vision_projection` (`4096->6656`)
//! - NEVER dispatches `flashinfer_aot_dispatch` (which restricts `head_dim` to `{64,72,128,256}`).

use crate::decode::{compute_decoded_image_hash, validate_image_count, MAX_VISION_IMAGES};
use crate::embed_cache::{CachedVisionOutput, VisionEmbedCache, VisionEmbedKey};
use crate::mrope::build_vision_only_mrope_3d_positions;
use crate::preprocess::{
    preprocess_muse_image, PreprocessedImage, MUSE_MAX_IMAGE_TOKENS, MUSE_MERGE_SIZE,
    MUSE_PATCH_SIZE, MUSE_TEMPORAL_PATCH_SIZE,
};
use crate::vit::{f16_to_f32, f32_to_f16, gelu_exact_f32, VIT_ACT_GELU_EXACT, VIT_ACT_IDENTITY};
use sha2::{Digest, Sha256};
use sm75_aot_sys::{Sm75AotLibrary, Sm75Stream};
use sm75_core::{DecodedImage, Result, Sm75Error, VisionBatch, VisionEncoder};
use sm75_cuda::{CublasHandle, CudaBackend, CudaRuntime, CudaStream, DeviceBuffer, PinnedBuffer};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

/// Maximum worker threads used for zero-dependency `std::thread::scope` dequant/attention.
const MUSE_MAX_DEQUANT_THREADS: usize = 14;
/// Minimum tensor element count before spawning parallel dequantization threads.
const MUSE_PARALLEL_MIN_ELEMS: usize = 65_536;
/// Minimum patch count before spawning parallel per-head attention threads.
const MUSE_ATTN_PARALLEL_MIN_PATCHES: usize = 64;

#[inline]
fn muse_num_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, MUSE_MAX_DEQUANT_THREADS)
}

#[inline]
fn fp8_e4m3fn_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0.0f32; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = fp8_e4m3fn_to_f32(i as u8);
        }
        table
    })
}

/// Muse-Glimmer-1.5 ViT-G/14 layer count.
pub const MUSE_VISION_NUM_LAYERS: usize = 50;
/// Muse-Glimmer-1.5 ViT hidden width.
pub const MUSE_VISION_HIDDEN_SIZE: usize = 1536;
/// Muse-Glimmer-1.5 ViT MLP intermediate width.
pub const MUSE_VISION_INTERMEDIATE_SIZE: usize = 8960;
/// Muse-Glimmer-1.5 ViT attention head count (`head_dim = 1536 / 16 = 96`).
pub const MUSE_VISION_NUM_HEADS: usize = 16;
/// Muse-Glimmer-1.5 ViT attention head dimension (`96`; NOT in flashinfer `{64,72,128,256}`).
pub const MUSE_VISION_HEAD_DIM: usize = 96;
/// Muse-Glimmer-1.5 LayerNorm epsilon (`1e-5`).
pub const MUSE_VISION_NORM_EPS: f32 = 1e-5;
/// Muse-Glimmer-1.5 learned positional table grid side (`32x32 = 1024`).
pub const MUSE_VISION_POS_EMB_SIDE: usize = 32;
/// Muse-Glimmer-1.5 2D RoPE base frequency (`10000.0`).
pub const MUSE_VISION_ROPE_THETA: f64 = 10_000.0;
/// Muse-Glimmer-1.5 vision adapter input width (`4 * 1536 = 6144`).
pub const MUSE_VISION_ADAPTER_IN_DIM: usize = 4 * MUSE_VISION_HIDDEN_SIZE;
/// Muse-Glimmer-1.5 vision adapter hidden width (`4096`).
pub const MUSE_VISION_ADAPTER_HIDDEN_SIZE: usize = 4096;
/// Muse-Glimmer-1.5 final vision projection output width (`text_config.hidden_size = 6656`).
pub const MUSE_VISION_OUT_HIDDEN_SIZE: usize = 6656;
/// Muse-Glimmer-1.5 `<image>` placeholder token ID.
pub const MUSE_IMAGE_TOKEN_ID: u32 = 200_092;
/// Muse-Glimmer-1.5 `<video>` placeholder token ID.
pub const MUSE_VIDEO_TOKEN_ID: u32 = 200_091;
/// Safety margin added to estimated ephemeral ViT GPU VRAM (cuBLAS workspace + CUDA stream).
pub const MUSE_EPHEMERAL_SAFETY_MARGIN_BYTES: usize = 128 * 1024 * 1024;
/// Patch chunk size for feed-forward layers (matches `fastllm_muse_glimmer_vision.cpp`).
const MUSE_MLP_CHUNK_PATCHES: usize = 1024;

/// Compute the required free VRAM (exact transient `DeviceBuffer` peak + 128 MiB safety margin)
/// for running `encode_frame_ephemeral_gpu` on a single image with `num_patches` patches.
pub fn estimate_muse_ephemeral_vram_bytes(cfg: &MuseVisionConfig, num_patches: usize) -> usize {
    let width = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let pw = cfg.patch_width();
    let merged_dim = cfg.merged_dim();
    let ah = cfg.adapter_hidden_size;
    let out_h = cfg.out_hidden_size;
    let max_chunk = num_patches.min(MUSE_MLP_CHUNK_PATCHES);
    let max_w_elems = (width * pw)
        .max(width * width)
        .max(inter * width)
        .max(ah * merged_dim)
        .max(ah * ah)
        .max(out_h * ah);
    let max_bias_elems = width.max(inter);

    let weight_bytes = max_w_elems.saturating_mul(2);
    let bias_ln_bytes = max_bias_elems
        .saturating_add(width)
        .saturating_add(width)
        .saturating_add(width)
        .saturating_mul(2);
    let act_bytes = num_patches
        .saturating_mul(width)
        .saturating_mul(3)
        .saturating_mul(2);
    let mid_bytes = max_chunk.saturating_mul(inter).saturating_mul(2);
    let fc2_extra_bytes = if num_patches > MUSE_MLP_CHUNK_PATCHES {
        width.saturating_mul(inter).saturating_mul(2)
    } else {
        0
    };
    let patch_bytes = num_patches.saturating_mul(pw).saturating_mul(2);
    // Adapter phase allocates only after dropping encoder activations; take the larger phase.
    let merge_side = cfg.merge_size.max(1);
    let num_tokens = num_patches / (merge_side * merge_side);
    let adapter_act_bytes = num_tokens
        .saturating_mul(merged_dim.saturating_add(ah.saturating_mul(2)))
        .saturating_mul(2)
        .max(
            num_tokens
                .saturating_mul(ah.saturating_add(out_h))
                .saturating_mul(2),
        );
    let encoder_peak = bias_ln_bytes
        .saturating_add(act_bytes)
        .saturating_add(mid_bytes)
        .saturating_add(fc2_extra_bytes)
        .saturating_add(patch_bytes);

    weight_bytes
        .saturating_add(encoder_peak.max(adapter_act_bytes))
        .saturating_add(MUSE_EPHEMERAL_SAFETY_MARGIN_BYTES)
}

#[inline]
fn is_cuda_oom(err: &Sm75Error) -> bool {
    match err {
        Sm75Error::Cuda { code, msg } => {
            *code == 2 || msg.to_ascii_lowercase().contains("out of memory") || msg.contains("OOM")
        }
        _ => false,
    }
}

/// Exact OCP FP4 E2M1 lookup table (low nibble = even column, high nibble = odd column).
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Vision encoder memory lifecycle controlled by `SM75_VISION=ephemeral|resident|0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MuseVisionMode {
    /// Packed quantized weights reside strictly in Host RAM; idle GPU VRAM is **0 bytes**.
    /// Transient GPU buffers are allocated only while encoding an image request and freed on exit.
    #[default]
    Ephemeral,
    /// Dequantized FP16 weights stay resident on the target CUDA device for lowest image latency.
    Resident,
    /// Vision encoding is disabled (`SM75_VISION=0|off|false|no|disabled`).
    Disabled,
}

impl MuseVisionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ephemeral => "ephemeral",
            Self::Resident => "resident",
            Self::Disabled => "disabled",
        }
    }

    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Disabled)
    }

    /// Convert from typed `sm75_core::VisionMode`.
    pub fn from_vision_mode(mode: sm75_core::VisionMode) -> Self {
        match mode {
            sm75_core::VisionMode::Ephemeral => Self::Ephemeral,
            sm75_core::VisionMode::Resident => Self::Resident,
            sm75_core::VisionMode::Off => Self::Disabled,
        }
    }

    /// Resolve vision residency mode from `Sm75Config` (preferring `effective_tuning`
    /// and typed `config.tuning.vision_mode` before falling back to `SM75_VISION` env).
    pub fn resolve_from_config(cfg: &sm75_core::Sm75Config) -> Self {
        if let Some(eff) = cfg.effective_tuning.as_ref() {
            return Self::from_vision_mode(eff.vision_mode);
        }
        if cfg.tuning.vision_mode != sm75_core::VisionMode::Ephemeral {
            return Self::from_vision_mode(cfg.tuning.vision_mode);
        }
        let trimmed = cfg.vision_mode.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("ephemeral") {
            return parse_muse_vision_mode(Some(trimmed));
        }
        if let Ok(env_val) = std::env::var("SM75_VISION") {
            if !env_val.trim().is_empty() {
                return parse_muse_vision_mode(Some(&env_val));
            }
        }
        parse_muse_vision_mode(Some(trimmed))
    }
}

/// Pure helper parsing `SM75_VISION` (`ephemeral` default, `resident|eager`, `0|off|false|no|disabled`).
pub fn parse_muse_vision_mode(raw: Option<&str>) -> MuseVisionMode {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no" | "disabled") => MuseVisionMode::Disabled,
        Some("resident" | "eager") => MuseVisionMode::Resident,
        Some("ephemeral" | "auto" | "1" | "true" | "on" | "") | None => MuseVisionMode::Ephemeral,
        Some(_) => MuseVisionMode::Ephemeral,
    }
}

/// Read `SM75_VISION` from the process environment (defaults to `MuseVisionMode::Ephemeral`).
pub fn parse_muse_vision_mode_env() -> MuseVisionMode {
    parse_muse_vision_mode(std::env::var("SM75_VISION").ok().as_deref())
}

/// Decode a single 4-bit FP4 E2M1 nibble to FP32.
#[inline]
pub fn fp4_e2m1_to_f32(nibble: u8) -> f32 {
    E2M1_LUT[(nibble & 0x0f) as usize]
}

/// Exact OCP FP8 E4M3FN -> FP32 decoding (max finite `448.0`, `0x7F`/`0xFF` -> `NaN`).
#[inline]
pub fn fp8_e4m3fn_to_f32(bits: u8) -> f32 {
    let sign_bit = ((bits as u32) & 0x80) << 24;
    let exp = (bits >> 3) & 0x0f;
    let mant = bits & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign_bit);
        }
        let mag = (mant as f32) * (1.0f32 / 512.0f32);
        return if sign_bit != 0 { -mag } else { mag };
    }
    f32::from_bits(sign_bit | (((exp as u32) + 120) << 23) | ((mant as u32) << 20))
}

/// Exact OCP MX E8M0 unsigned shared exponent -> FP32 scale (`2^(exp - 127)`, `0xFF` -> `NaN`).
#[inline]
pub fn e8m0_to_f32(exp: u8) -> f32 {
    match exp {
        0 => f32::from_bits(0x0040_0000), // exact subnormal 2^-127
        255 => f32::NAN,
        e => f32::from_bits((e as u32) << 23),
    }
}

/// Lossless IEEE-754 BF16 -> FP32 conversion.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// IEEE-754 FP32 -> BF16 conversion (round-to-nearest-even).
#[inline]
pub fn f32_to_bf16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = (bits >> 23) & 0xff;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff && mant != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let round_bias = 0x7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(round_bias) >> 16) as u16
}

/// Finite-clamped FP32 -> FP16 conversion so BF16 checkpoint weights never emit FP16 Inf/NaN.
#[inline]
fn f32_to_f16_clamped(val: f32) -> u16 {
    if val.is_nan() {
        return 0;
    }
    if val > 65504.0 {
        return 0x7bff;
    }
    if val < -65504.0 {
        return 0xfbff;
    }
    f32_to_f16(val)
}

/// Dequantize a single ModelOpt `W4A16_NVFP4` row (`k % 16 == 0`, low nibble = even col).
pub fn dequantize_nvfp4_row(
    packed_row: &[u8],
    scale_row_e4m3: &[u8],
    weight_scale_2: f32,
    out: &mut [f32],
) -> Result<()> {
    let k = out.len();
    if k % 16 != 0 {
        return Err(Sm75Error::Vision(format!(
            "dequantize_nvfp4_row requires k % 16 == 0, got k={k}"
        )));
    }
    if packed_row.len() != k / 2 || scale_row_e4m3.len() != k / 16 {
        return Err(Sm75Error::Vision(format!(
            "dequantize_nvfp4_row shape mismatch: k={k}, packed={}, scales={}",
            packed_row.len(),
            scale_row_e4m3.len()
        )));
    }
    if !weight_scale_2.is_finite() {
        return Err(Sm75Error::Vision(format!(
            "dequantize_nvfp4_row non-finite weight_scale_2={weight_scale_2}"
        )));
    }
    let groups = k / 16;
    for g in 0..groups {
        let block_scale = fp8_e4m3fn_to_f32(scale_row_e4m3[g]) * weight_scale_2;
        let p_base = g * 8;
        let o_base = g * 16;
        for b in 0..8 {
            let byte = packed_row[p_base + b];
            out[o_base + b * 2] = fp4_e2m1_to_f32(byte & 0x0f) * block_scale;
            out[o_base + b * 2 + 1] = fp4_e2m1_to_f32(byte >> 4) * block_scale;
        }
    }
    Ok(())
}

/// Dequantize a full `[n, k]` ModelOpt `W4A16_NVFP4` matrix to FP32 row-major.
pub fn dequantize_nvfp4_matrix(
    packed: &[u8],
    scales_e4m3: &[u8],
    weight_scale_2: f32,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    if k % 16 != 0 {
        return Err(Sm75Error::Vision(format!(
            "dequantize_nvfp4_matrix requires k % 16 == 0, got k={k}"
        )));
    }
    let row_p = k / 2;
    let row_s = k / 16;
    if packed.len() != n * row_p || scales_e4m3.len() != n * row_s {
        return Err(Sm75Error::Vision(format!(
            "dequantize_nvfp4_matrix shape mismatch: n={n}, k={k}, packed={}, scales={}",
            packed.len(),
            scales_e4m3.len()
        )));
    }
    let mut out = vec![0.0f32; n * k];
    for r in 0..n {
        dequantize_nvfp4_row(
            &packed[r * row_p..(r + 1) * row_p],
            &scales_e4m3[r * row_s..(r + 1) * row_s],
            weight_scale_2,
            &mut out[r * k..(r + 1) * k],
        )?;
    }
    Ok(out)
}

/// Dequantize a single `MXFP8` row (`k % 32 == 0`, E4M3FN weights, E8M0 scale per 32 weights).
pub fn dequantize_mxfp8_row(
    weight_row_e4m3: &[u8],
    scale_row_e8m0: &[u8],
    out: &mut [f32],
) -> Result<()> {
    let k = out.len();
    if k % 32 != 0 {
        return Err(Sm75Error::Vision(format!(
            "dequantize_mxfp8_row requires k % 32 == 0, got k={k}"
        )));
    }
    if weight_row_e4m3.len() != k || scale_row_e8m0.len() != k / 32 {
        return Err(Sm75Error::Vision(format!(
            "dequantize_mxfp8_row shape mismatch: k={k}, weight={}, scales={}",
            weight_row_e4m3.len(),
            scale_row_e8m0.len()
        )));
    }
    let groups = k / 32;
    for g in 0..groups {
        let block_scale = e8m0_to_f32(scale_row_e8m0[g]);
        let base = g * 32;
        for j in 0..32 {
            out[base + j] = fp8_e4m3fn_to_f32(weight_row_e4m3[base + j]) * block_scale;
        }
    }
    Ok(())
}

/// Dequantize a full `[n, k]` `MXFP8` matrix to FP32 row-major.
pub fn dequantize_mxfp8_matrix(
    weight_e4m3: &[u8],
    scales_e8m0: &[u8],
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    if k % 32 != 0 {
        return Err(Sm75Error::Vision(format!(
            "dequantize_mxfp8_matrix requires k % 32 == 0, got k={k}"
        )));
    }
    let row_s = k / 32;
    if weight_e4m3.len() != n * k || scales_e8m0.len() != n * row_s {
        return Err(Sm75Error::Vision(format!(
            "dequantize_mxfp8_matrix shape mismatch: n={n}, k={k}, weight={}, scales={}",
            weight_e4m3.len(),
            scales_e8m0.len()
        )));
    }
    let mut out = vec![0.0f32; n * k];
    for r in 0..n {
        dequantize_mxfp8_row(
            &weight_e4m3[r * k..(r + 1) * k],
            &scales_e8m0[r * row_s..(r + 1) * row_s],
            &mut out[r * k..(r + 1) * k],
        )?;
    }
    Ok(out)
}

/// Architecture configuration for `MuseVisionTransformer` (`Muse-Glimmer-1.5-30B-NVFP4`).
#[derive(Debug, Clone, PartialEq)]
pub struct MuseVisionConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub layer_norm_eps: f32,
    pub pos_emb_height: usize,
    pub pos_emb_width: usize,
    pub rope_theta: f64,
    pub use_ij_pos_encoding: bool,
    pub patch_size: usize,
    pub merge_size: usize,
    pub temporal_patch_size: usize,
    pub max_image_tokens: u32,
    pub adapter_hidden_size: usize,
    pub out_hidden_size: usize,
    /// `true` for `window_attention`, `false` for `full_attention`.
    pub layer_is_window: Vec<bool>,
}

impl MuseVisionConfig {
    /// Exact default geometry for `Muse-Glimmer-1.5-30B-NVFP4` (50L ViT-G/14, 3:1 window/full).
    pub fn muse_glimmer_1_5_default() -> Self {
        let mut layer_is_window = Vec::with_capacity(MUSE_VISION_NUM_LAYERS);
        for i in 0..MUSE_VISION_NUM_LAYERS {
            // L0..L47: 3:1 window/full (full at 3,7,...,47); L48: window; L49: full.
            let is_full = (i + 1) % 4 == 0 || i == MUSE_VISION_NUM_LAYERS - 1;
            layer_is_window.push(!is_full);
        }
        Self {
            num_layers: MUSE_VISION_NUM_LAYERS,
            hidden_size: MUSE_VISION_HIDDEN_SIZE,
            intermediate_size: MUSE_VISION_INTERMEDIATE_SIZE,
            num_heads: MUSE_VISION_NUM_HEADS,
            layer_norm_eps: MUSE_VISION_NORM_EPS,
            pos_emb_height: MUSE_VISION_POS_EMB_SIDE,
            pos_emb_width: MUSE_VISION_POS_EMB_SIDE,
            rope_theta: MUSE_VISION_ROPE_THETA,
            use_ij_pos_encoding: true,
            patch_size: MUSE_PATCH_SIZE as usize,
            merge_size: MUSE_MERGE_SIZE as usize,
            temporal_patch_size: MUSE_TEMPORAL_PATCH_SIZE as usize,
            max_image_tokens: MUSE_MAX_IMAGE_TOKENS,
            adapter_hidden_size: MUSE_VISION_ADAPTER_HIDDEN_SIZE,
            out_hidden_size: MUSE_VISION_OUT_HIDDEN_SIZE,
            layer_is_window,
        }
    }

    /// Parse `MuseVisionConfig` from a HuggingFace `config.json` string.
    ///
    /// Note: top-level `out_hidden_size` in Muse's `config.json` is `6144` (adapter input),
    /// while the final `model.vision_projection.weight` outputs `text_config.hidden_size` (`6656`).
    pub fn from_config_json(config_json: &str) -> Result<Self> {
        let mut cfg = Self::muse_glimmer_1_5_default();
        if let Some(val) = parse_json_usize_in_obj(config_json, "projector_hidden_size") {
            cfg.adapter_hidden_size = val;
        }
        if let Some(tc) = extract_json_object_for_key(config_json, "text_config") {
            if let Some(val) = parse_json_usize_in_obj(tc, "hidden_size") {
                cfg.out_hidden_size = val;
            }
        }
        let vc = extract_json_object_for_key(config_json, "vision_config").unwrap_or(config_json);
        if let Some(v) = parse_json_usize_in_obj(vc, "num_hidden_layers") {
            cfg.num_layers = v;
        }
        if let Some(v) = parse_json_usize_in_obj(vc, "hidden_size") {
            cfg.hidden_size = v;
        }
        if let Some(v) = parse_json_usize_in_obj(vc, "intermediate_size") {
            cfg.intermediate_size = v;
        }
        if let Some(v) = parse_json_usize_in_obj(vc, "num_attention_heads") {
            cfg.num_heads = v;
        }
        if let Some(v) = parse_json_f32_in_obj(vc, "layer_norm_eps") {
            cfg.layer_norm_eps = v;
        }
        if let Some(v) = parse_json_usize_in_obj(vc, "pos_emb_height") {
            cfg.pos_emb_height = v;
        }
        if let Some(v) = parse_json_usize_in_obj(vc, "pos_emb_width") {
            cfg.pos_emb_width = v;
        }
        if let Some(v) = parse_json_usize_in_obj(vc, "patch_size") {
            cfg.patch_size = v;
        }
        if let Some(v) = parse_json_usize_in_obj(vc, "merge_size") {
            cfg.merge_size = v;
        }
        if let Some(v) = parse_json_usize_in_obj(vc, "patch_temporal") {
            cfg.temporal_patch_size = v;
        }
        if let Some(v) = parse_json_bool_in_obj(vc, "use_ij_pos_encoding") {
            cfg.use_ij_pos_encoding = v;
        }
        if let Some(rope) = extract_json_object_for_key(vc, "rope_parameters") {
            if let Some(v) = parse_json_f64_in_obj(rope, "rope_theta") {
                cfg.rope_theta = v;
            }
        }
        if let Some(types) = parse_json_string_array_in_obj(vc, "layer_types")? {
            cfg.layer_is_window = types
                .into_iter()
                .map(|s| match s.as_str() {
                    "window_attention" => Ok(true),
                    "full_attention" => Ok(false),
                    other => Err(Sm75Error::InvalidConfig(format!(
                        "unsupported Muse vision layer_type '{other}'"
                    ))),
                })
                .collect::<Result<Vec<_>>>()?;
        } else if cfg.layer_is_window.len() != cfg.num_layers {
            cfg.layer_is_window = (0..cfg.num_layers)
                .map(|i| !((i + 1) % 4 == 0 || i + 1 == cfg.num_layers))
                .collect();
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.num_layers == 0 || self.layer_is_window.len() != self.num_layers {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseVisionConfig layer_is_window len={} != num_layers={}",
                self.layer_is_window.len(),
                self.num_layers
            )));
        }
        if self.hidden_size == 0 || self.num_heads == 0 || self.hidden_size % self.num_heads != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseVisionConfig hidden_size={} must be positive and divisible by num_heads={}",
                self.hidden_size, self.num_heads
            )));
        }
        let head_dim = self.head_dim();
        if head_dim == 0 || head_dim % 4 != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseVisionConfig head_dim={head_dim} must be positive and divisible by 4"
            )));
        }
        if self.pos_emb_height == 0 || self.pos_emb_height != self.pos_emb_width {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseVisionConfig requires square pos_emb table, got {}x{}",
                self.pos_emb_height, self.pos_emb_width
            )));
        }
        if self.patch_size == 0
            || self.merge_size == 0
            || self.temporal_patch_size == 0
            || self.intermediate_size == 0
            || self.adapter_hidden_size == 0
            || self.out_hidden_size == 0
        {
            return Err(Sm75Error::InvalidConfig(
                "MuseVisionConfig dimensions must all be > 0".to_string(),
            ));
        }
        if self.max_image_tokens == 0 || self.max_image_tokens > MUSE_MAX_IMAGE_TOKENS {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseVisionConfig max_image_tokens={} must be in [1, {MUSE_MAX_IMAGE_TOKENS}]",
                self.max_image_tokens
            )));
        }
        if !self.layer_norm_eps.is_finite() || self.layer_norm_eps < 0.0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseVisionConfig invalid layer_norm_eps={}",
                self.layer_norm_eps
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseVisionConfig invalid rope_theta={}",
                self.rope_theta
            )));
        }
        Ok(())
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    #[inline]
    pub fn patch_width(&self) -> usize {
        3 * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    #[inline]
    pub fn merged_dim(&self) -> usize {
        self.merge_size * self.merge_size * self.hidden_size
    }
}

/// Canonical safetensors keys for `Muse-Glimmer-1.5-30B-NVFP4` vision weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseVisionWeightKeys;

impl MuseVisionWeightKeys {
    pub const PATCH_EMBED_WEIGHT: &'static str =
        "model.vision_tower.patch_embedder.patch_embedding.weight";
    pub const POS_EMBED_TABLE: &'static str =
        "model.vision_tower.patch_embedder.position_embedding_table.weight";
    pub const LN_PRE_WEIGHT: &'static str = "model.vision_tower.ln_pre.weight";
    pub const LN_PRE_BIAS: &'static str = "model.vision_tower.ln_pre.bias";
    pub const LN_POST_WEIGHT: &'static str = "model.vision_tower.ln_post.weight";
    pub const LN_POST_BIAS: &'static str = "model.vision_tower.ln_post.bias";
    pub const ADAPTER_FC1_WEIGHT: &'static str = "model.vision_adapter.fc1.weight";
    pub const ADAPTER_FC2_WEIGHT: &'static str = "model.vision_adapter.fc2.weight";
    pub const PROJECTION_WEIGHT: &'static str = "model.vision_projection.weight";

    pub fn layer_prefix(layer: usize) -> String {
        format!("model.vision_tower.layers.{layer}")
    }

    pub fn all_required_keys(cfg: &MuseVisionConfig) -> Vec<String> {
        let mut keys = Vec::with_capacity(9 + cfg.num_layers * 23);
        keys.push(Self::PATCH_EMBED_WEIGHT.to_string());
        keys.push(Self::POS_EMBED_TABLE.to_string());
        keys.push(Self::LN_PRE_WEIGHT.to_string());
        keys.push(Self::LN_PRE_BIAS.to_string());
        keys.push(Self::LN_POST_WEIGHT.to_string());
        keys.push(Self::LN_POST_BIAS.to_string());
        for i in 0..cfg.num_layers {
            let p = Self::layer_prefix(i);
            keys.push(format!("{p}.norm1.weight"));
            keys.push(format!("{p}.norm1.bias"));
            for proj in ["q_proj", "k_proj", "v_proj", "proj"] {
                keys.push(format!("{p}.attn.{proj}.weight"));
                keys.push(format!("{p}.attn.{proj}.weight_scale_inv"));
                keys.push(format!("{p}.attn.{proj}.bias"));
            }
            keys.push(format!("{p}.norm2.weight"));
            keys.push(format!("{p}.norm2.bias"));
            keys.push(format!("{p}.mlp.fc1.weight"));
            keys.push(format!("{p}.mlp.fc1.weight_scale"));
            keys.push(format!("{p}.mlp.fc1.weight_scale_2"));
            keys.push(format!("{p}.mlp.fc1.bias"));
            keys.push(format!("{p}.mlp.fc2.weight"));
            keys.push(format!("{p}.mlp.fc2.weight_scale_inv"));
            keys.push(format!("{p}.mlp.fc2.bias"));
        }
        keys.push(Self::ADAPTER_FC1_WEIGHT.to_string());
        keys.push(Self::ADAPTER_FC2_WEIGHT.to_string());
        keys.push(Self::PROJECTION_WEIGHT.to_string());
        keys
    }
}

/// Unquantized BF16/FP32 matrix stored natively in Host RAM (`patch_embed`, `adapter`, `projection`).
#[derive(Debug, Clone)]
pub enum MuseDenseWeight {
    Bf16 { data: Vec<u16>, n: usize, k: usize },
    F32 { data: Vec<f32>, n: usize, k: usize },
}

impl MuseDenseWeight {
    pub fn shape(&self) -> (usize, usize) {
        match self {
            Self::Bf16 { n, k, .. } | Self::F32 { n, k, .. } => (*n, *k),
        }
    }

    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf16 { data, .. } => data.len() * 2,
            Self::F32 { data, .. } => data.len() * 4,
        }
    }

    pub fn validate(&self, name: &str, exp_n: usize, exp_k: usize) -> Result<()> {
        let (n, k) = self.shape();
        if n != exp_n || k != exp_k {
            return Err(Sm75Error::InvalidConfig(format!(
                "{name} shape [{n}, {k}] != expected [{exp_n}, {exp_k}]"
            )));
        }
        let actual_len = match self {
            Self::Bf16 { data, .. } => data.len(),
            Self::F32 { data, .. } => data.len(),
        };
        check_eq(name, actual_len, exp_n * exp_k)
    }

    pub fn decode_row_f32(&self, row: usize, dst: &mut [f32]) {
        match self {
            Self::Bf16 { data, k, .. } => {
                let src = &data[row * *k..(row + 1) * *k];
                for (d, &bits) in dst.iter_mut().zip(src.iter()) {
                    *d = bf16_to_f32(bits);
                }
            }
            Self::F32 { data, k, .. } => {
                dst.copy_from_slice(&data[row * *k..(row + 1) * *k]);
            }
        }
    }

    pub fn to_f16_vec(&self) -> Vec<u16> {
        let (n, k) = self.shape();
        let mut out = vec![0u16; n * k];
        self.write_to_f16_unchecked(&mut out);
        out
    }

    /// Parallel-accelerated BF16/FP32 -> FP16 conversion directly into a reusable staging slice.
    pub fn to_f16_into(&self, dst: &mut [u16]) -> Result<()> {
        let (n, k) = self.shape();
        let expected = n * k;
        if dst.len() != expected {
            return Err(Sm75Error::Vision(format!(
                "MuseDenseWeight::to_f16_into len mismatch: dst={}, expected={expected}",
                dst.len()
            )));
        }
        self.write_to_f16_unchecked(dst);
        Ok(())
    }

    fn write_to_f16_unchecked(&self, dst: &mut [u16]) {
        let total = dst.len();
        if total == 0 {
            return;
        }
        let threads = muse_num_threads();
        match self {
            Self::Bf16 { data, .. } => {
                if total < MUSE_PARALLEL_MIN_ELEMS || threads <= 1 {
                    for (d, &bits) in dst.iter_mut().zip(data.iter()) {
                        *d = f32_to_f16_clamped(bf16_to_f32(bits));
                    }
                } else {
                    let chunk_len = total.div_ceil(threads);
                    std::thread::scope(|scope| {
                        let mut it = dst.chunks_mut(chunk_len).zip(data.chunks(chunk_len));
                        let first = it.next();
                        for (dc, sc) in it {
                            scope.spawn(move || {
                                for (d, &bits) in dc.iter_mut().zip(sc.iter()) {
                                    *d = f32_to_f16_clamped(bf16_to_f32(bits));
                                }
                            });
                        }
                        if let Some((dc, sc)) = first {
                            for (d, &bits) in dc.iter_mut().zip(sc.iter()) {
                                *d = f32_to_f16_clamped(bf16_to_f32(bits));
                            }
                        }
                    });
                }
            }
            Self::F32 { data, .. } => {
                if total < MUSE_PARALLEL_MIN_ELEMS || threads <= 1 {
                    write_f32_to_f16_slice(data, dst);
                } else {
                    let chunk_len = total.div_ceil(threads);
                    std::thread::scope(|scope| {
                        let mut it = dst.chunks_mut(chunk_len).zip(data.chunks(chunk_len));
                        let first = it.next();
                        for (dc, sc) in it {
                            scope.spawn(move || write_f32_to_f16_slice(sc, dc));
                        }
                        if let Some((dc, sc)) = first {
                            write_f32_to_f16_slice(sc, dc);
                        }
                    });
                }
            }
        }
    }
}

/// Packed ModelOpt `W4A16_NVFP4` linear weight (`mlp.fc1`).
#[derive(Debug, Clone)]
pub struct MuseNvfp4Weight {
    /// `[n, k/2]` packed FP4 E2M1 nibbles (low nibble = even col, high nibble = odd col).
    pub packed: Vec<u8>,
    /// `[n, k/16]` FP8 E4M3FN block scales (one per 16 weights).
    pub scales_e4m3: Vec<u8>,
    /// Per-tensor FP32 global scale (`amax / 2688.0`).
    pub weight_scale_2: f32,
    /// Optional `[n]` FP32 bias.
    pub bias: Option<Vec<f32>>,
    pub n: usize,
    pub k: usize,
}

impl MuseNvfp4Weight {
    pub fn byte_len(&self) -> usize {
        self.packed.len()
            + self.scales_e4m3.len()
            + 4
            + self.bias.as_ref().map_or(0, |b| b.len() * 4)
    }

    pub fn validate(&self, name: &str, exp_n: usize, exp_k: usize) -> Result<()> {
        if self.n != exp_n || self.k != exp_k || exp_k % 16 != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "{name} NVFP4 shape [{}, {}] invalid (expected [{exp_n}, {exp_k}], k % 16 == 0)",
                self.n, self.k
            )));
        }
        check_eq(&format!("{name}.weight"), self.packed.len(), exp_n * (exp_k / 2))?;
        check_eq(
            &format!("{name}.weight_scale"),
            self.scales_e4m3.len(),
            exp_n * (exp_k / 16),
        )?;
        if !self.weight_scale_2.is_finite() {
            return Err(Sm75Error::InvalidConfig(format!(
                "{name}.weight_scale_2 must be finite, got {}",
                self.weight_scale_2
            )));
        }
        if let Some(ref b) = self.bias {
            check_eq(&format!("{name}.bias"), b.len(), exp_n)?;
        }
        Ok(())
    }

    pub fn decode_row_f32(&self, row: usize, dst: &mut [f32]) -> Result<()> {
        let row_p = self.k / 2;
        let row_s = self.k / 16;
        dequantize_nvfp4_row(
            &self.packed[row * row_p..(row + 1) * row_p],
            &self.scales_e4m3[row * row_s..(row + 1) * row_s],
            self.weight_scale_2,
            dst,
        )
    }

    pub fn dequantize_f32(&self) -> Result<Vec<f32>> {
        dequantize_nvfp4_matrix(&self.packed, &self.scales_e4m3, self.weight_scale_2, self.n, self.k)
    }

    pub fn dequantize_f16(&self) -> Result<Vec<u16>> {
        let mut out = vec![0u16; self.n * self.k];
        self.dequantize_f16_into(&mut out)?;
        Ok(out)
    }

    /// Parallel LUT-accelerated `W4A16_NVFP4 -> FP16` dequantization directly into `dst`
    /// (zero extra heap allocations; bit-exact to `f32_to_f16_clamped(E2M1 * e4m3 * s2)`).
    pub fn dequantize_f16_into(&self, dst: &mut [u16]) -> Result<()> {
        let n = self.n;
        let k = self.k;
        if k % 16 != 0 {
            return Err(Sm75Error::Vision(format!(
                "MuseNvfp4Weight::dequantize_f16_into requires k % 16 == 0, got k={k}"
            )));
        }
        let expected = n * k;
        let row_p = k / 2;
        let row_s = k / 16;
        if dst.len() != expected
            || self.packed.len() != n * row_p
            || self.scales_e4m3.len() != n * row_s
        {
            return Err(Sm75Error::Vision(format!(
                "MuseNvfp4Weight::dequantize_f16_into shape mismatch: n={n}, k={k}, dst={}",
                dst.len()
            )));
        }
        if !self.weight_scale_2.is_finite() {
            return Err(Sm75Error::Vision(format!(
                "MuseNvfp4Weight::dequantize_f16_into non-finite weight_scale_2={}",
                self.weight_scale_2
            )));
        }
        if expected == 0 {
            return Ok(());
        }

        let packed = self.packed.as_slice();
        let scales = self.scales_e4m3.as_slice();
        let s2 = self.weight_scale_2;
        let lut = fp8_e4m3fn_lut();
        let threads = muse_num_threads().min(n);

        if expected < MUSE_PARALLEL_MIN_ELEMS || threads <= 1 {
            dequantize_nvfp4_f16_rows(packed, scales, s2, lut, 0, k, dst);
        } else {
            let rows_per_chunk = n.div_ceil(threads);
            let chunk_elems = rows_per_chunk * k;
            std::thread::scope(|scope| {
                let mut it = dst.chunks_mut(chunk_elems).enumerate();
                let first = it.next();
                for (tid, dst_chunk) in it {
                    let r_start = tid * rows_per_chunk;
                    scope.spawn(move || {
                        dequantize_nvfp4_f16_rows(packed, scales, s2, lut, r_start, k, dst_chunk);
                    });
                }
                if let Some((tid, dst_chunk)) = first {
                    let r_start = tid * rows_per_chunk;
                    dequantize_nvfp4_f16_rows(packed, scales, s2, lut, r_start, k, dst_chunk);
                }
            });
        }
        Ok(())
    }
}

/// Packed `MXFP8` linear weight (`attn.{q_proj,k_proj,v_proj,proj}` & `mlp.fc2`).
#[derive(Debug, Clone)]
pub struct MuseMxfp8Weight {
    /// `[n, k]` FP8 E4M3FN quantized weights.
    pub weight_e4m3: Vec<u8>,
    /// `[n, k/32]` E8M0 unsigned shared exponent scales (one per 32 weights).
    pub scales_e8m0: Vec<u8>,
    /// Optional `[n]` FP32 bias.
    pub bias: Option<Vec<f32>>,
    pub n: usize,
    pub k: usize,
}

impl MuseMxfp8Weight {
    pub fn byte_len(&self) -> usize {
        self.weight_e4m3.len()
            + self.scales_e8m0.len()
            + self.bias.as_ref().map_or(0, |b| b.len() * 4)
    }

    pub fn validate(&self, name: &str, exp_n: usize, exp_k: usize) -> Result<()> {
        if self.n != exp_n || self.k != exp_k || exp_k % 32 != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "{name} MXFP8 shape [{}, {}] invalid (expected [{exp_n}, {exp_k}], k % 32 == 0)",
                self.n, self.k
            )));
        }
        check_eq(&format!("{name}.weight"), self.weight_e4m3.len(), exp_n * exp_k)?;
        check_eq(
            &format!("{name}.weight_scale_inv"),
            self.scales_e8m0.len(),
            exp_n * (exp_k / 32),
        )?;
        if let Some(ref b) = self.bias {
            check_eq(&format!("{name}.bias"), b.len(), exp_n)?;
        }
        Ok(())
    }

    pub fn decode_row_f32(&self, row: usize, dst: &mut [f32]) -> Result<()> {
        let row_s = self.k / 32;
        dequantize_mxfp8_row(
            &self.weight_e4m3[row * self.k..(row + 1) * self.k],
            &self.scales_e8m0[row * row_s..(row + 1) * row_s],
            dst,
        )
    }

    pub fn dequantize_f32(&self) -> Result<Vec<f32>> {
        dequantize_mxfp8_matrix(&self.weight_e4m3, &self.scales_e8m0, self.n, self.k)
    }

    pub fn dequantize_f16(&self) -> Result<Vec<u16>> {
        let mut out = vec![0u16; self.n * self.k];
        self.dequantize_f16_into(&mut out)?;
        Ok(out)
    }

    /// Parallel LUT-accelerated `MXFP8 (e4m3fn + e8m0) -> FP16` dequantization directly into `dst`
    /// (zero extra heap allocations).
    pub fn dequantize_f16_into(&self, dst: &mut [u16]) -> Result<()> {
        let n = self.n;
        let k = self.k;
        if k % 32 != 0 {
            return Err(Sm75Error::Vision(format!(
                "MuseMxfp8Weight::dequantize_f16_into requires k % 32 == 0, got k={k}"
            )));
        }
        let expected = n * k;
        let row_s = k / 32;
        if dst.len() != expected
            || self.weight_e4m3.len() != expected
            || self.scales_e8m0.len() != n * row_s
        {
            return Err(Sm75Error::Vision(format!(
                "MuseMxfp8Weight::dequantize_f16_into shape mismatch: n={n}, k={k}, dst={}",
                dst.len()
            )));
        }
        if expected == 0 {
            return Ok(());
        }

        let weights = self.weight_e4m3.as_slice();
        let scales = self.scales_e8m0.as_slice();
        let lut = fp8_e4m3fn_lut();
        let threads = muse_num_threads().min(n);

        if expected < MUSE_PARALLEL_MIN_ELEMS || threads <= 1 {
            dequantize_mxfp8_f16_rows(weights, scales, lut, 0, k, dst);
        } else {
            let rows_per_chunk = n.div_ceil(threads);
            let chunk_elems = rows_per_chunk * k;
            std::thread::scope(|scope| {
                let mut it = dst.chunks_mut(chunk_elems).enumerate();
                let first = it.next();
                for (tid, dst_chunk) in it {
                    let r_start = tid * rows_per_chunk;
                    scope.spawn(move || {
                        dequantize_mxfp8_f16_rows(weights, scales, lut, r_start, k, dst_chunk);
                    });
                }
                if let Some((tid, dst_chunk)) = first {
                    let r_start = tid * rows_per_chunk;
                    dequantize_mxfp8_f16_rows(weights, scales, lut, r_start, k, dst_chunk);
                }
            });
        }
        Ok(())
    }
}

/// Host-packed quantized weights for one Muse-Glimmer ViT block.
#[derive(Debug, Clone)]
pub struct MuseVisionLayerWeights {
    pub norm1_weight: Vec<f32>,
    pub norm1_bias: Vec<f32>,
    pub q_proj: MuseMxfp8Weight,
    pub k_proj: MuseMxfp8Weight,
    pub v_proj: MuseMxfp8Weight,
    pub o_proj: MuseMxfp8Weight,
    pub norm2_weight: Vec<f32>,
    pub norm2_bias: Vec<f32>,
    pub mlp_fc1: MuseNvfp4Weight,
    pub mlp_fc2: MuseMxfp8Weight,
}

impl MuseVisionLayerWeights {
    pub fn byte_len(&self) -> usize {
        (self.norm1_weight.len()
            + self.norm1_bias.len()
            + self.norm2_weight.len()
            + self.norm2_bias.len())
            * 4
            + self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.byte_len()
            + self.o_proj.byte_len()
            + self.mlp_fc1.byte_len()
            + self.mlp_fc2.byte_len()
    }
}

/// Complete host-resident weight set for `MuseVisionTransformer` (`W4A16_NVFP4 + MXFP8 + BF16/FP32`).
#[derive(Debug, Clone)]
pub struct MuseVisionHostWeights {
    pub patch_embed_weight: MuseDenseWeight,
    /// `[pos_emb_height * pos_emb_width, hidden_size]` FP32 (`[1024, 1536]`).
    pub pos_table: Vec<f32>,
    pub ln_pre_weight: Vec<f32>,
    pub ln_pre_bias: Vec<f32>,
    pub ln_post_weight: Vec<f32>,
    pub ln_post_bias: Vec<f32>,
    pub layers: Vec<MuseVisionLayerWeights>,
    pub adapter_fc1: MuseDenseWeight,
    pub adapter_fc2: MuseDenseWeight,
    pub vision_projection: MuseDenseWeight,
}

impl MuseVisionHostWeights {
    pub fn host_bytes(&self) -> usize {
        self.patch_embed_weight.byte_len()
            + (self.pos_table.len()
                + self.ln_pre_weight.len()
                + self.ln_pre_bias.len()
                + self.ln_post_weight.len()
                + self.ln_post_bias.len())
                * 4
            + self.layers.iter().map(MuseVisionLayerWeights::byte_len).sum::<usize>()
            + self.adapter_fc1.byte_len()
            + self.adapter_fc2.byte_len()
            + self.vision_projection.byte_len()
    }

    pub fn validate(&self, cfg: &MuseVisionConfig) -> Result<()> {
        cfg.validate()?;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let pw = cfg.patch_width();
        let merged = cfg.merged_dim();
        let ah = cfg.adapter_hidden_size;
        let out_h = cfg.out_hidden_size;
        let pos_rows = cfg.pos_emb_height * cfg.pos_emb_width;

        self.patch_embed_weight
            .validate(MuseVisionWeightKeys::PATCH_EMBED_WEIGHT, h, pw)?;
        check_eq(
            MuseVisionWeightKeys::POS_EMBED_TABLE,
            self.pos_table.len(),
            pos_rows * h,
        )?;
        check_eq(MuseVisionWeightKeys::LN_PRE_WEIGHT, self.ln_pre_weight.len(), h)?;
        check_eq(MuseVisionWeightKeys::LN_PRE_BIAS, self.ln_pre_bias.len(), h)?;
        check_eq(MuseVisionWeightKeys::LN_POST_WEIGHT, self.ln_post_weight.len(), h)?;
        check_eq(MuseVisionWeightKeys::LN_POST_BIAS, self.ln_post_bias.len(), h)?;
        if self.layers.len() != cfg.num_layers {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseVisionHostWeights has {} layers, expected {}",
                self.layers.len(),
                cfg.num_layers
            )));
        }
        for (i, lw) in self.layers.iter().enumerate() {
            let p = MuseVisionWeightKeys::layer_prefix(i);
            check_eq(&format!("{p}.norm1.weight"), lw.norm1_weight.len(), h)?;
            check_eq(&format!("{p}.norm1.bias"), lw.norm1_bias.len(), h)?;
            lw.q_proj.validate(&format!("{p}.attn.q_proj"), h, h)?;
            lw.k_proj.validate(&format!("{p}.attn.k_proj"), h, h)?;
            lw.v_proj.validate(&format!("{p}.attn.v_proj"), h, h)?;
            lw.o_proj.validate(&format!("{p}.attn.proj"), h, h)?;
            check_eq(&format!("{p}.norm2.weight"), lw.norm2_weight.len(), h)?;
            check_eq(&format!("{p}.norm2.bias"), lw.norm2_bias.len(), h)?;
            lw.mlp_fc1.validate(&format!("{p}.mlp.fc1"), inter, h)?;
            lw.mlp_fc2.validate(&format!("{p}.mlp.fc2"), h, inter)?;
        }
        self.adapter_fc1
            .validate(MuseVisionWeightKeys::ADAPTER_FC1_WEIGHT, ah, merged)?;
        self.adapter_fc2
            .validate(MuseVisionWeightKeys::ADAPTER_FC2_WEIGHT, ah, ah)?;
        self.vision_projection
            .validate(MuseVisionWeightKeys::PROJECTION_WEIGHT, out_h, ah)?;
        Ok(())
    }
}

/// Contiguous window range inside the window-packed patch sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseWindowSpan {
    pub start: usize,
    pub length: usize,
}

/// Window packing order (`32x32` windows) and 1-indexed 2D RoPE coordinates (`x = c + 1, y = r + 1`).
#[derive(Debug, Clone, PartialEq)]
pub struct MuseWindowLayout {
    /// Maps raster index `r * grid_w + c` -> packed row index inside window order.
    pub order: Vec<usize>,
    /// Packed `x = c + 1` coordinates (length `grid_h * grid_w`).
    pub xs: Vec<f32>,
    /// Packed `y = r + 1` coordinates (length `grid_h * grid_w`).
    pub ys: Vec<f32>,
    /// Contiguous local window spans covering all `grid_h * grid_w` patches.
    pub windows: Vec<MuseWindowSpan>,
}

/// Build Muse-Glimmer `32x32` window packing order matching `fastllm_muse_glimmer_vision.cpp`.
pub fn build_muse_window_layout(
    grid_h: usize,
    grid_w: usize,
    window_side: usize,
) -> Result<MuseWindowLayout> {
    if grid_h == 0 || grid_w == 0 || window_side == 0 {
        return Err(Sm75Error::Vision(
            "build_muse_window_layout requires positive grid_h, grid_w, and window_side"
                .to_string(),
        ));
    }
    let n = grid_h * grid_w;
    let mut order = vec![0usize; n];
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    let mut windows = Vec::new();
    let mut row = 0usize;

    let mut top = 0usize;
    while top < grid_h {
        let mut left = 0usize;
        while left < grid_w {
            let start = row;
            let r_end = (top + window_side).min(grid_h);
            let c_end = (left + window_side).min(grid_w);
            for r in top..r_end {
                for c in left..c_end {
                    order[r * grid_w + c] = row;
                    xs.push((c + 1) as f32);
                    ys.push((r + 1) as f32);
                    row += 1;
                }
            }
            windows.push(MuseWindowSpan {
                start,
                length: row - start,
            });
            left += window_side;
        }
        top += window_side;
    }
    Ok(MuseWindowLayout {
        order,
        xs,
        ys,
        windows,
    })
}

/// Exact `use_ij_pos_encoding` bilinear interpolation with transposed spatial grid,
/// half-pixel centers, and zero padding outside `[0, side)`:
/// - `y = ((index / h) + 0.5) * side / w - 0.5`
/// - `x = ((index % h) + 0.5) * side / h - 0.5`
/// Strictly matches `Interpolate()` in `fastllm_muse_glimmer_vision.cpp`.
pub fn muse_ij_pos_embed_interpolate_row(
    table: &[f32],
    side: usize,
    width: usize,
    index: usize,
    h: usize,
    w: usize,
    out: &mut [f32],
) -> Result<()> {
    if side == 0 || width == 0 || h == 0 || w == 0 {
        return Err(Sm75Error::Vision(
            "muse_ij_pos_embed_interpolate_row requires positive dimensions".to_string(),
        ));
    }
    if table.len() < side * side * width || out.len() != width {
        return Err(Sm75Error::Vision(
            "muse_ij_pos_embed_interpolate_row buffer size mismatch".to_string(),
        ));
    }
    let y = ((index / h) as f32 + 0.5f32) * (side as f32) / (w as f32) - 0.5f32;
    let x = ((index % h) as f32 + 0.5f32) * (side as f32) / (h as f32) - 0.5f32;
    let top = y.floor() as isize;
    let left = x.floor() as isize;
    let side_i = side as isize;
    out.fill(0.0f32);
    for r in top..=(top + 1) {
        if r < 0 || r >= side_i {
            continue;
        }
        let wy = 1.0f32 - (y - r as f32).abs();
        for c in left..=(left + 1) {
            if c < 0 || c >= side_i {
                continue;
            }
            let coeff = wy * (1.0f32 - (x - c as f32).abs());
            let entry = &table[((r as usize) * side + (c as usize)) * width..][..width];
            for (dst, &src) in out.iter_mut().zip(entry.iter()) {
                *dst += src * coeff;
            }
        }
    }
    Ok(())
}

/// Build window-packed learned positional embeddings `[grid_h * grid_w, width]` using
/// `muse_ij_pos_embed_interpolate_row` for every raster patch mapped through `layout.order`.
pub fn build_muse_ij_pos_embeds(
    table: &[f32],
    side: usize,
    width: usize,
    grid_h: usize,
    grid_w: usize,
    layout: &MuseWindowLayout,
) -> Result<Vec<f32>> {
    let n = grid_h * grid_w;
    if layout.order.len() != n {
        return Err(Sm75Error::Vision(
            "build_muse_ij_pos_embeds layout length mismatch".to_string(),
        ));
    }
    let mut positions = vec![0.0f32; n * width];
    for r in 0..grid_h {
        for c in 0..grid_w {
            let index = r * grid_w + c;
            let packed_row = layout.order[index];
            muse_ij_pos_embed_interpolate_row(
                table,
                side,
                width,
                index,
                grid_h,
                grid_w,
                &mut positions[packed_row * width..(packed_row + 1) * width],
            )?;
        }
    }
    Ok(positions)
}

/// Build Muse 2D RoPE table `[n, head_dim]` storing `[cos_0..cos_{half-1}, sin_0..sin_{half-1}]`
/// matching `fastllm_muse_glimmer_vision.cpp` (`x` for `0..head_dim/4`, `y` for `head_dim/4..head_dim/2`).
pub fn build_muse_rope_2d_cos_sin(
    xs: &[f32],
    ys: &[f32],
    head_dim: usize,
    rope_theta: f64,
) -> Result<Vec<f32>> {
    let n = xs.len();
    if ys.len() != n || head_dim == 0 || head_dim % 4 != 0 || !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(Sm75Error::Vision(
            "build_muse_rope_2d_cos_sin invalid inputs".to_string(),
        ));
    }
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let mut inv_freq = Vec::with_capacity(quarter);
    for d in 0..quarter {
        inv_freq.push(1.0f64 / rope_theta.powf((d as f64) / (quarter as f64)));
    }
    let mut table = vec![0.0f32; n * head_dim];
    for i in 0..n {
        let row = &mut table[i * head_dim..(i + 1) * head_dim];
        for d in 0..half {
            let pos = if d < quarter { xs[i] } else { ys[i] } as f64;
            let angle = pos * inv_freq[d % quarter];
            row[d] = angle.cos() as f32;
            row[half + d] = angle.sin() as f32;
        }
    }
    Ok(table)
}

/// Fold window-ordered `ln_post` output `[n, width]` back into raster order and pack each `2x2`
/// neighborhood **channel-first** into `[n/4, 4 * width]`:
/// `dst[((r/2)*(w/2)+(c/2))*width*4 + (r%2)*2 + (c%2) + 4*j] = src[order[r*w+c]*width + j]`.
pub fn fold_2x2_channel_first_f32(
    post_window_ordered: &[f32],
    order: &[usize],
    grid_h: usize,
    grid_w: usize,
    width: usize,
) -> Result<Vec<f32>> {
    if grid_h == 0 || grid_w == 0 || (grid_h & 1) != 0 || (grid_w & 1) != 0 || width == 0 {
        return Err(Sm75Error::Vision(format!(
            "fold_2x2_channel_first_f32 requires positive even grid ({grid_h}x{grid_w}) and width ({width})"
        )));
    }
    let n = grid_h * grid_w;
    if post_window_ordered.len() != n * width || order.len() != n {
        return Err(Sm75Error::Vision(
            "fold_2x2_channel_first_f32 buffer size mismatch".to_string(),
        ));
    }
    let merged_dim = width * 4;
    let out_w = grid_w / 2;
    let mut merged = vec![0.0f32; (n / 4) * merged_dim];
    for i in 0..n {
        let r = i / grid_w;
        let c = i % grid_w;
        let src_row = order[i];
        if src_row >= n {
            return Err(Sm75Error::Vision(format!(
                "fold_2x2_channel_first_f32 order[{i}]={src_row} out of range {n}"
            )));
        }
        let token_idx = (r / 2) * out_w + (c / 2);
        let quad = (r % 2) * 2 + (c % 2);
        let dst_base = token_idx * merged_dim + quad;
        let src_base = src_row * width;
        for j in 0..width {
            merged[dst_base + 4 * j] = post_window_ordered[src_base + j];
        }
    }
    Ok(merged)
}

/// Pure FP32 bidirectional attention with Muse 2D RoPE on separate `[n, width]` Q, K, V tensors.
/// Uses per-head `std::thread::scope` parallelism and never invokes `flashinfer_aot_dispatch`
/// (safe for `head_dim = 96`).
pub fn muse_bidirectional_attention_qkv_f32(
    q_in: &[f32],
    k_in: &[f32],
    v_in: &[f32],
    xs: &[f32],
    ys: &[f32],
    num_heads: usize,
    head_dim: usize,
    rope_theta: f64,
) -> Result<Vec<f32>> {
    let n = xs.len();
    let width = num_heads * head_dim;
    if ys.len() != n || q_in.len() != n * width || k_in.len() != n * width || v_in.len() != n * width {
        return Err(Sm75Error::Vision(
            "muse_bidirectional_attention_qkv_f32 shape mismatch".to_string(),
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let angles = build_muse_rope_2d_cos_sin(xs, ys, head_dim, rope_theta)?;
    let total = n * width;
    let mut q_rot = vec![0.0f32; total];
    let mut k_rot = vec![0.0f32; total];
    let mut v_rot = vec![0.0f32; total];
    let mut head_out = vec![0.0f32; total];
    let mut out = vec![0.0f32; total];
    muse_bidirectional_attention_qkv_scratch_f32(
        q_in,
        k_in,
        v_in,
        &angles,
        n,
        num_heads,
        head_dim,
        &mut q_rot,
        &mut k_rot,
        &mut v_rot,
        &mut head_out,
        &mut out,
    );
    Ok(out)
}

#[inline]
fn dot_f32_unrolled4(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let ac = a.chunks_exact(4);
    let bc = b.chunks_exact(4);
    let a_rem = ac.remainder();
    let b_rem = bc.remainder();
    for (x, y) in ac.zip(bc) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn axpy_f32_unrolled4(dst: &mut [f32], w: f32, v: &[f32]) {
    let dc = dst.chunks_exact_mut(4);
    let vc = v.chunks_exact(4);
    for (d, x) in dc.zip(vc) {
        d[0] += w * x[0];
        d[1] += w * x[1];
        d[2] += w * x[2];
        d[3] += w * x[3];
    }
    let rem_len = dst.len() % 4;
    if rem_len != 0 {
        let start = dst.len() - rem_len;
        for j in start..dst.len() {
            dst[j] += w * v[j];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_head_attention_chunk_f32(
    q_in: &[f32],
    k_in: &[f32],
    v_in: &[f32],
    angles: &[f32],
    n: usize,
    width: usize,
    head_dim: usize,
    h_start: usize,
    scale: f32,
    q_chunk: &mut [f32],
    k_chunk: &mut [f32],
    v_chunk: &mut [f32],
    o_chunk: &mut [f32],
) {
    let half = head_dim / 2;
    let head_elems = n * head_dim;
    let chunk_heads = q_chunk.len() / head_elems;
    let mut scores = vec![0.0f32; n];

    for lh in 0..chunk_heads {
        let h = h_start + lh;
        let base = lh * head_elems;
        let qh = &mut q_chunk[base..base + head_elems];
        let kh = &mut k_chunk[base..base + head_elems];
        let vh = &mut v_chunk[base..base + head_elems];
        let oh = &mut o_chunk[base..base + head_elems];

        for i in 0..n {
            let cs = &angles[i * head_dim..(i + 1) * head_dim];
            let src_off = i * width + h * head_dim;
            let dst_off = i * head_dim;
            let q_src = &q_in[src_off..src_off + head_dim];
            let k_src = &k_in[src_off..src_off + head_dim];
            let q_dst = &mut qh[dst_off..dst_off + head_dim];
            let k_dst = &mut kh[dst_off..dst_off + head_dim];
            for d in 0..half {
                let c = cs[d];
                let s = cs[half + d];
                q_dst[d] = q_src[d] * c - q_src[d + half] * s;
                q_dst[d + half] = q_src[d + half] * c + q_src[d] * s;
                k_dst[d] = k_src[d] * c - k_src[d + half] * s;
                k_dst[d + half] = k_src[d + half] * c + k_src[d] * s;
            }
            vh[dst_off..dst_off + head_dim].copy_from_slice(&v_in[src_off..src_off + head_dim]);
        }

        for i in 0..n {
            let qi = &qh[i * head_dim..(i + 1) * head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for (j, score_slot) in scores.iter_mut().enumerate() {
                let kj = &kh[j * head_dim..(j + 1) * head_dim];
                let s = dot_f32_unrolled4(qi, kj) * scale;
                *score_slot = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0.0f32;
            for s in &mut scores {
                let e = (*s - max_s).exp();
                *s = e;
                denom += e;
            }
            let inv_denom = if denom > 0.0 { 1.0f32 / denom } else { 0.0f32 };
            let out_row = &mut oh[i * head_dim..(i + 1) * head_dim];
            out_row.fill(0.0f32);
            for (j, &p) in scores.iter().enumerate() {
                let w = p * inv_denom;
                let vj = &vh[j * head_dim..(j + 1) * head_dim];
                axpy_f32_unrolled4(out_row, w, vj);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn muse_bidirectional_attention_qkv_scratch_f32(
    q_in: &[f32],
    k_in: &[f32],
    v_in: &[f32],
    angles: &[f32],
    n: usize,
    num_heads: usize,
    head_dim: usize,
    q_rot: &mut [f32],
    k_rot: &mut [f32],
    v_rot: &mut [f32],
    head_out: &mut [f32],
    out: &mut [f32],
) {
    if n == 0 || num_heads == 0 || head_dim == 0 {
        return;
    }
    let width = num_heads * head_dim;
    let head_elems = n * head_dim;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let threads = muse_num_threads().min(num_heads);

    if num_heads <= 1 || n < MUSE_ATTN_PARALLEL_MIN_PATCHES || threads <= 1 {
        run_head_attention_chunk_f32(
            q_in, k_in, v_in, angles, n, width, head_dim, 0, scale, q_rot, k_rot, v_rot, head_out,
        );
    } else {
        let heads_per_chunk = num_heads.div_ceil(threads);
        let stride = heads_per_chunk * head_elems;
        std::thread::scope(|scope| {
            let mut it = q_rot
                .chunks_mut(stride)
                .zip(k_rot.chunks_mut(stride))
                .zip(v_rot.chunks_mut(stride))
                .zip(head_out.chunks_mut(stride))
                .enumerate();
            let first = it.next();
            for (tid, (((qc, kc), vc), oc)) in it {
                let h_start = tid * heads_per_chunk;
                scope.spawn(move || {
                    run_head_attention_chunk_f32(
                        q_in, k_in, v_in, angles, n, width, head_dim, h_start, scale, qc, kc, vc,
                        oc,
                    );
                });
            }
            if let Some((tid, (((qc, kc), vc), oc))) = first {
                let h_start = tid * heads_per_chunk;
                run_head_attention_chunk_f32(
                    q_in, k_in, v_in, angles, n, width, head_dim, h_start, scale, qc, kc, vc, oc,
                );
            }
        });
    }

    for i in 0..n {
        let out_row = &mut out[i * width..(i + 1) * width];
        for h in 0..num_heads {
            let src_off = h * head_elems + i * head_dim;
            let dst_off = h * head_dim;
            out_row[dst_off..dst_off + head_dim]
                .copy_from_slice(&head_out[src_off..src_off + head_dim]);
        }
    }
}

/// Pure FP32 bidirectional attention with Muse 2D RoPE on interleaved `[n, 3 * width]` QKV input.
pub fn muse_bidirectional_attention_f32(
    qkv: &[f32],
    xs: &[f32],
    ys: &[f32],
    num_heads: usize,
    head_dim: usize,
    rope_theta: f64,
) -> Result<Vec<f32>> {
    let n = xs.len();
    let width = num_heads * head_dim;
    if qkv.len() != n * 3 * width {
        return Err(Sm75Error::Vision(
            "muse_bidirectional_attention_f32 qkv shape mismatch".to_string(),
        ));
    }
    let mut q = Vec::with_capacity(n * width);
    let mut k = Vec::with_capacity(n * width);
    let mut v = Vec::with_capacity(n * width);
    for i in 0..n {
        let row = &qkv[i * 3 * width..(i + 1) * 3 * width];
        q.extend_from_slice(&row[..width]);
        k.extend_from_slice(&row[width..2 * width]);
        v.extend_from_slice(&row[2 * width..3 * width]);
    }
    muse_bidirectional_attention_qkv_f32(&q, &k, &v, xs, ys, num_heads, head_dim, rope_theta)
}

struct MuseResidentLayerGpu {
    norm1_weight: DeviceBuffer,
    norm1_bias: DeviceBuffer,
    q_proj: DeviceBuffer,
    q_bias: Option<DeviceBuffer>,
    k_proj: DeviceBuffer,
    k_bias: Option<DeviceBuffer>,
    v_proj: DeviceBuffer,
    v_bias: Option<DeviceBuffer>,
    o_proj: DeviceBuffer,
    o_bias: Option<DeviceBuffer>,
    norm2_weight: DeviceBuffer,
    norm2_bias: DeviceBuffer,
    mlp_fc1: DeviceBuffer,
    mlp_fc1_bias: Option<DeviceBuffer>,
    mlp_fc2: DeviceBuffer,
    mlp_fc2_bias: Option<DeviceBuffer>,
}

struct MuseResidentGpuWeights {
    patch_embed: DeviceBuffer,
    ln_pre_weight: DeviceBuffer,
    ln_pre_bias: DeviceBuffer,
    ln_post_weight: DeviceBuffer,
    ln_post_bias: DeviceBuffer,
    layers: Vec<MuseResidentLayerGpu>,
    adapter_fc1: DeviceBuffer,
    adapter_fc2: DeviceBuffer,
    vision_projection: DeviceBuffer,
    total_bytes: usize,
}

struct MuseGpuContext {
    runtime: Arc<CudaRuntime>,
    aot: Option<Arc<Sm75AotLibrary>>,
    device_id: i32,
    /// Populated ONLY when `mode == MuseVisionMode::Resident`.
    resident_weights: Option<MuseResidentGpuWeights>,
}

/// RAII guard ensuring transient ephemeral GPU byte counters always drop back to `0` on scope exit.
struct EphemeralScopeGuard<'a> {
    active: &'a AtomicUsize,
}

impl Drop for EphemeralScopeGuard<'_> {
    fn drop(&mut self) {
        self.active.store(0, Ordering::Release);
    }
}

/// Reusable host staging buffer (`cudaHostAlloc` pinned DMA on RealCuda, fallback heap `Vec`).
enum EphemeralHostStage {
    Pinned(PinnedBuffer),
    Heap(Vec<u16>),
}

impl EphemeralHostStage {
    fn new(runtime: &Arc<CudaRuntime>, max_elems: usize) -> Self {
        let bytes = max_elems.saturating_mul(2);
        if bytes > 0 {
            if let Ok(pb) = runtime.alloc_pinned(bytes) {
                if (pb.as_ptr() as usize) % std::mem::align_of::<u16>() == 0 {
                    return Self::Pinned(pb);
                }
            }
        }
        Self::Heap(vec![0u16; max_elems])
    }

    #[inline]
    fn as_mut_u16(&mut self, elems: usize) -> &mut [u16] {
        match self {
            Self::Pinned(pb) => {
                let raw = pb.as_mut_slice();
                debug_assert!(elems * 2 <= raw.len());
                // SAFETY: Alignment >= 2 checked in `new`, and caller bounds `elems <= max_elems`.
                unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<u16>(), elems) }
            }
            Self::Heap(v) => &mut v[..elems],
        }
    }

    #[inline]
    fn as_bytes(&self, elems: usize) -> &[u8] {
        match self {
            Self::Pinned(pb) => &pb.as_slice()[..elems * 2],
            Self::Heap(v) => u16_as_bytes(&v[..elems]),
        }
    }
}

/// Tracks transient `DeviceBuffer` bytes allocated during one ephemeral GPU forward call.
struct EphemeralBuffer {
    buf: DeviceBuffer,
    active: *const AtomicUsize,
    bytes: usize,
}

impl EphemeralBuffer {
    fn alloc_uninit(
        runtime: &Arc<CudaRuntime>,
        bytes: usize,
        active: &AtomicUsize,
        peak: &AtomicUsize,
    ) -> Result<Self> {
        let buf = runtime.alloc_device(bytes)?;
        let actual = buf.len();
        let now = active.fetch_add(actual, Ordering::AcqRel) + actual;
        peak.fetch_max(now, Ordering::Relaxed);
        Ok(Self {
            buf,
            active: active as *const AtomicUsize,
            bytes: actual,
        })
    }
}

impl Drop for EphemeralBuffer {
    fn drop(&mut self) {
        // SAFETY: `active` points to `MuseVisionTransformer::ephemeral_active_gpu_bytes`,
        // which strictly outlives every local `EphemeralBuffer` created inside `encode_images`.
        unsafe {
            let _ = (*self.active).fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_sub(self.bytes))
            });
        }
    }
}

#[inline]
fn muse_canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0f32.to_bits()
    } else {
        v.to_bits()
    }
}

#[inline]
fn muse_canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0f64.to_bits()
    } else {
        v.to_bits()
    }
}

/// Compute a domain-separated SHA-256 geometry digest for Muse-Glimmer ViT-G/14.
///
/// Uses domain tag `sm75-muse-vit-geom-v1:` so Muse entries can never collide with Qwen4/Qwen3.8.
pub fn compute_muse_geom_digest(cfg: &MuseVisionConfig) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"sm75-muse-vit-geom-v1:");
    for &v in &[
        cfg.num_layers,
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.num_heads,
        cfg.pos_emb_height,
        cfg.pos_emb_width,
        cfg.patch_size,
        cfg.merge_size,
        cfg.temporal_patch_size,
        cfg.max_image_tokens as usize,
        cfg.adapter_hidden_size,
        cfg.out_hidden_size,
        cfg.layer_is_window.len(),
    ] {
        hasher.update((v as u64).to_le_bytes());
    }
    hasher.update(muse_canonical_f32_bits(cfg.layer_norm_eps).to_le_bytes());
    hasher.update(muse_canonical_f64_bits(cfg.rope_theta).to_le_bytes());
    hasher.update([u8::from(cfg.use_ij_pos_encoding)]);
    for &is_win in &cfg.layer_is_window {
        hasher.update([u8::from(is_win)]);
    }
    hasher.finalize().into()
}

fn muse_hash_bytes_sampled(hasher: &mut Sha256, label: &[u8], bytes: &[u8]) {
    hasher.update(label);
    hasher.update((bytes.len() as u64).to_le_bytes());
    if bytes.len() <= 8192 {
        hasher.update(bytes);
        return;
    }
    let windows = 8usize;
    let win_len = 512usize.min(bytes.len());
    let span = bytes.len() - win_len;
    for w in 0..windows {
        let off = (span * w) / (windows - 1);
        hasher.update(&bytes[off..off + win_len]);
    }
}

fn muse_hash_dense_weight(hasher: &mut Sha256, label: &[u8], w: &MuseDenseWeight) {
    hasher.update(label);
    let (n, k) = w.shape();
    hasher.update((n as u64).to_le_bytes());
    hasher.update((k as u64).to_le_bytes());
    match w {
        MuseDenseWeight::Bf16 { data, .. } => {
            hasher.update([1u8]);
            // SAFETY: u16 slice viewed as raw bytes for hashing only.
            let raw = unsafe {
                std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data.as_slice()))
            };
            muse_hash_bytes_sampled(hasher, b"bf16", raw);
        }
        MuseDenseWeight::F32 { data, .. } => {
            hasher.update([2u8]);
            // SAFETY: f32 slice viewed as raw bytes for hashing only.
            let raw = unsafe {
                std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data.as_slice()))
            };
            muse_hash_bytes_sampled(hasher, b"f32", raw);
        }
    }
}

fn muse_hash_f32_slice(hasher: &mut Sha256, label: &[u8], data: &[f32]) {
    // SAFETY: f32 slice viewed as raw bytes for hashing only.
    let raw = unsafe {
        std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
    };
    muse_hash_bytes_sampled(hasher, label, raw);
}

fn muse_hash_mxfp8(hasher: &mut Sha256, label: &[u8], w: &MuseMxfp8Weight) {
    hasher.update(label);
    hasher.update((w.n as u64).to_le_bytes());
    hasher.update((w.k as u64).to_le_bytes());
    muse_hash_bytes_sampled(hasher, b"w", &w.weight_e4m3);
    muse_hash_bytes_sampled(hasher, b"s", &w.scales_e8m0);
    match w.bias.as_deref() {
        Some(b) => {
            hasher.update([1u8]);
            muse_hash_f32_slice(hasher, b"b", b);
        }
        None => hasher.update([0u8]),
    }
}

fn muse_hash_nvfp4(hasher: &mut Sha256, label: &[u8], w: &MuseNvfp4Weight) {
    hasher.update(label);
    hasher.update((w.n as u64).to_le_bytes());
    hasher.update((w.k as u64).to_le_bytes());
    hasher.update(muse_canonical_f32_bits(w.weight_scale_2).to_le_bytes());
    muse_hash_bytes_sampled(hasher, b"p", &w.packed);
    muse_hash_bytes_sampled(hasher, b"s", &w.scales_e4m3);
    match w.bias.as_deref() {
        Some(b) => {
            hasher.update([1u8]);
            muse_hash_f32_slice(hasher, b"b", b);
        }
        None => hasher.update([0u8]),
    }
}

/// Compute a fast deterministic weight fingerprint over `MuseVisionHostWeights` (< 1 ms on 1 GiB).
pub fn compute_muse_weights_fingerprint(weights: &MuseVisionHostWeights) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"sm75-muse-vit-wfp-v1:");
    muse_hash_dense_weight(&mut hasher, b"pe", &weights.patch_embed_weight);
    muse_hash_f32_slice(&mut hasher, b"pos", &weights.pos_table);
    muse_hash_f32_slice(&mut hasher, b"lnprew", &weights.ln_pre_weight);
    muse_hash_f32_slice(&mut hasher, b"lnpreb", &weights.ln_pre_bias);
    muse_hash_f32_slice(&mut hasher, b"lnpostw", &weights.ln_post_weight);
    muse_hash_f32_slice(&mut hasher, b"lnpostb", &weights.ln_post_bias);
    hasher.update((weights.layers.len() as u32).to_le_bytes());
    for (idx, lw) in weights.layers.iter().enumerate() {
        hasher.update((idx as u32).to_le_bytes());
        muse_hash_f32_slice(&mut hasher, b"n1w", &lw.norm1_weight);
        muse_hash_f32_slice(&mut hasher, b"n1b", &lw.norm1_bias);
        muse_hash_mxfp8(&mut hasher, b"q", &lw.q_proj);
        muse_hash_mxfp8(&mut hasher, b"k", &lw.k_proj);
        muse_hash_mxfp8(&mut hasher, b"v", &lw.v_proj);
        muse_hash_mxfp8(&mut hasher, b"o", &lw.o_proj);
        muse_hash_f32_slice(&mut hasher, b"n2w", &lw.norm2_weight);
        muse_hash_f32_slice(&mut hasher, b"n2b", &lw.norm2_bias);
        muse_hash_nvfp4(&mut hasher, b"fc1", &lw.mlp_fc1);
        muse_hash_mxfp8(&mut hasher, b"fc2", &lw.mlp_fc2);
    }
    muse_hash_dense_weight(&mut hasher, b"afc1", &weights.adapter_fc1);
    muse_hash_dense_weight(&mut hasher, b"afc2", &weights.adapter_fc2);
    muse_hash_dense_weight(&mut hasher, b"proj", &weights.vision_projection);
    hasher.finalize().into()
}

/// Build a canonical Muse-Glimmer model/weight identity tag for `VisionEmbedKey`.
///
/// Prefix `muse_vit:` guarantees zero collision with Qwen (`qwen3_vit:`) cache entries.
pub fn compute_muse_model_tag(cfg: &MuseVisionConfig, weight_fingerprint: Option<[u8; 32]>) -> String {
    let suffix = match weight_fingerprint {
        Some(fp) => {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            let mut hex = String::with_capacity(16);
            for &b in &fp[..8] {
                hex.push(HEX[(b >> 4) as usize] as char);
                hex.push(HEX[(b & 0x0f) as usize] as char);
            }
            format!("fp={hex}")
        }
        None => "mock".to_string(),
    };
    format!(
        "muse_vit:l{}_h{}_o{}_p{}:{suffix}",
        cfg.num_layers, cfg.hidden_size, cfg.out_hidden_size, cfg.patch_size
    )
}

/// Muse-Glimmer-1.5 ViT-G/14 Vision Encoder with `ephemeral | resident | 0` lifecycle.
///
/// In the default `MuseVisionMode::Ephemeral` mode, packed `W4A16_NVFP4 + MXFP8` weights stay
/// strictly in Host RAM and **0 bytes** of GPU VRAM are held while idle.
pub struct MuseVisionTransformer {
    config: MuseVisionConfig,
    mode: MuseVisionMode,
    max_images_per_prompt: u32,
    host_weights: Option<Arc<MuseVisionHostWeights>>,
    gpu_ctx: Option<MuseGpuContext>,
    embed_cache: Option<Arc<VisionEmbedCache>>,
    model_tag: Option<String>,
    weights_fingerprint: Option<[u8; 32]>,
    resident_gpu_bytes: AtomicUsize,
    ephemeral_active_gpu_bytes: AtomicUsize,
    ephemeral_peak_gpu_bytes: AtomicUsize,
}

impl std::fmt::Debug for MuseVisionTransformer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MuseVisionTransformer")
            .field("mode", &self.mode)
            .field("num_layers", &self.config.num_layers)
            .field("hidden_size", &self.config.hidden_size)
            .field("out_hidden_size", &self.config.out_hidden_size)
            .field("has_host_weights", &self.host_weights.is_some())
            .field("cache_attached", &self.embed_cache.is_some())
            .field("resident_gpu_bytes", &self.resident_gpu_bytes())
            .field("ephemeral_active_gpu_bytes", &self.ephemeral_active_gpu_bytes())
            .finish()
    }
}

impl MuseVisionTransformer {
    /// Construct a new `MuseVisionTransformer` (`SM75_VISION` mode defaults to `Ephemeral`).
    pub fn new(config: MuseVisionConfig, mode: MuseVisionMode) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            mode,
            max_images_per_prompt: MAX_VISION_IMAGES,
            host_weights: None,
            gpu_ctx: None,
            embed_cache: None,
            model_tag: None,
            weights_fingerprint: None,
            resident_gpu_bytes: AtomicUsize::new(0),
            ephemeral_active_gpu_bytes: AtomicUsize::new(0),
            ephemeral_peak_gpu_bytes: AtomicUsize::new(0),
        })
    }

    /// Construct with default `Muse-Glimmer-1.5-30B-NVFP4` 50-layer ViT-G/14 configuration.
    pub fn muse_glimmer_default(mode: MuseVisionMode) -> Result<Self> {
        Self::new(MuseVisionConfig::muse_glimmer_1_5_default(), mode)
    }

    /// Construct from HuggingFace `config.json` contents.
    pub fn from_config_json(config_json: &str, mode: MuseVisionMode) -> Result<Self> {
        Self::new(MuseVisionConfig::from_config_json(config_json)?, mode)
    }

    /// Override maximum images per prompt (`1..=MAX_VISION_IMAGES`, i.e. `1..=128`).
    pub fn with_max_images(mut self, max_images: u32) -> Result<Self> {
        if max_images == 0 || max_images > MAX_VISION_IMAGES {
            return Err(Sm75Error::InvalidConfig(format!(
                "max_images_per_prompt={max_images} must be in [1, {MAX_VISION_IMAGES}]"
            )));
        }
        self.max_images_per_prompt = max_images;
        Ok(self)
    }

    /// Attach a content-hashed `VisionEmbedCache` so `encode_images` skips ViT execution on hits.
    pub fn with_embed_cache(mut self, cache: Arc<VisionEmbedCache>) -> Self {
        self.embed_cache = Some(cache);
        self
    }

    /// Override the model/checkpoint identity tag included in Muse `VisionEmbedKey`.
    pub fn with_model_tag(mut self, tag: impl Into<String>) -> Self {
        self.model_tag = Some(tag.into());
        self
    }

    /// Attach packed host weights (`W4A16_NVFP4 + MXFP8 + BF16/FP32`).
    ///
    /// - `Ephemeral`: keeps weights strictly in Host RAM (**0 bytes GPU VRAM**).
    /// - `Resident`: uploads dequantized FP16 weights to GPU immediately if a runtime is attached.
    /// - `Disabled`: validates and skips GPU upload.
    pub fn with_host_weights(mut self, weights: Arc<MuseVisionHostWeights>) -> Result<Self> {
        weights.validate(&self.config)?;
        self.weights_fingerprint = Some(compute_muse_weights_fingerprint(&weights));
        self.host_weights = Some(weights);
        self.maybe_upload_resident_weights()?;
        Ok(self)
    }

    /// Attach an optional CUDA runtime / AOT library bound to `device_id`.
    ///
    /// - `Ephemeral`: stores the handle only (**0 bytes GPU VRAM allocated**!).
    /// - `Resident`: immediately uploads host weights (if attached) to `device_id`.
    /// - `Disabled`: no GPU allocation occurs.
    pub fn with_gpu_runtime(
        mut self,
        runtime: Arc<CudaRuntime>,
        aot: Option<Arc<Sm75AotLibrary>>,
        device_id: i32,
    ) -> Result<Self> {
        if matches!(self.mode, MuseVisionMode::Disabled) {
            return Ok(self);
        }
        self.gpu_ctx = Some(MuseGpuContext {
            runtime,
            aot,
            device_id,
            resident_weights: None,
        });
        self.resident_gpu_bytes.store(0, Ordering::Release);
        self.maybe_upload_resident_weights()?;
        Ok(self)
    }

    fn maybe_upload_resident_weights(&mut self) -> Result<()> {
        if !matches!(self.mode, MuseVisionMode::Resident) {
            self.resident_gpu_bytes.store(0, Ordering::Release);
            if let Some(ctx) = self.gpu_ctx.as_mut() {
                ctx.resident_weights = None;
            }
            return Ok(());
        }
        let (Some(weights), Some(ctx)) = (self.host_weights.as_ref(), self.gpu_ctx.as_mut()) else {
            return Ok(());
        };
        let uploaded = upload_muse_resident_weights(&ctx.runtime, ctx.device_id, weights)?;
        self.resident_gpu_bytes
            .store(uploaded.total_bytes, Ordering::Release);
        ctx.resident_weights = Some(uploaded);
        Ok(())
    }

    #[inline]
    pub fn mode(&self) -> MuseVisionMode {
        self.mode
    }

    #[inline]
    pub fn config(&self) -> &MuseVisionConfig {
        &self.config
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.mode.is_enabled()
    }

    #[inline]
    pub fn has_host_weights(&self) -> bool {
        self.host_weights.is_some()
    }

    #[inline]
    pub fn embed_cache(&self) -> Option<&Arc<VisionEmbedCache>> {
        self.embed_cache.as_ref()
    }

    /// Canonical Muse-Glimmer model/weight identity tag used in `VisionEmbedKey`.
    pub fn model_tag(&self) -> String {
        if let Some(ref tag) = self.model_tag {
            return tag.clone();
        }
        compute_muse_model_tag(&self.config, self.weights_fingerprint)
    }

    /// Packed host RAM bytes occupied by vision weights.
    #[inline]
    pub fn host_weight_bytes(&self) -> usize {
        self.host_weights.as_ref().map_or(0, |w| w.host_bytes())
    }

    /// Persistent GPU VRAM bytes held by this encoder (strictly `0` in `Ephemeral` and `Disabled`).
    #[inline]
    pub fn resident_gpu_bytes(&self) -> usize {
        self.resident_gpu_bytes.load(Ordering::Acquire)
    }

    /// Live transient GPU VRAM bytes currently allocated during an in-flight `Ephemeral` encode
    /// (strictly `0` whenever idle).
    #[inline]
    pub fn ephemeral_active_gpu_bytes(&self) -> usize {
        self.ephemeral_active_gpu_bytes.load(Ordering::Acquire)
    }

    /// Peak transient GPU VRAM bytes observed across `Ephemeral` encode calls.
    #[inline]
    pub fn ephemeral_peak_gpu_bytes(&self) -> usize {
        self.ephemeral_peak_gpu_bytes.load(Ordering::Acquire)
    }

    /// Release any resident GPU weight buffers, dropping `resident_gpu_bytes()` back to `0`.
    pub fn release_gpu_weights(&mut self) {
        if let Some(ctx) = self.gpu_ctx.as_mut() {
            ctx.resident_weights = None;
        }
        self.resident_gpu_bytes.store(0, Ordering::Release);
    }

    /// Encode a single preprocessed frame on CPU in exact FP32 math matching
    /// `fastllm_muse_glimmer_vision.cpp` (`[num_merged_tokens, out_hidden_size]` FP16 output).
    fn encode_frame_cpu(
        &self,
        frame: &PreprocessedImage,
        w: &MuseVisionHostWeights,
    ) -> Result<Vec<u16>> {
        let cfg = &self.config;
        let h = frame.grid_thw[1] as usize;
        let gw = frame.grid_thw[2] as usize;
        let n = h * gw;
        let width = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let pw = cfg.patch_width();
        let heads = cfg.num_heads;
        let head_dim = cfg.head_dim();
        let side = cfg.pos_emb_height;

        let layout = build_muse_window_layout(h, gw, side)?;
        let mut packed_patches = vec![0.0f32; n * pw];
        for raster_idx in 0..n {
            let packed_row = layout.order[raster_idx];
            packed_patches[packed_row * pw..(packed_row + 1) * pw]
                .copy_from_slice(&frame.patches_f32[raster_idx * pw..(raster_idx + 1) * pw]);
        }
        let positions = build_muse_ij_pos_embeds(&w.pos_table, side, width, h, gw, &layout)?;

        let mut projected = linear_dense_f32(&packed_patches, n, &w.patch_embed_weight)?;
        for (dst, &pos) in projected.iter_mut().zip(positions.iter()) {
            *dst += pos;
        }
        let mut hidden = layer_norm_f32(
            &projected,
            n,
            width,
            &w.ln_pre_weight,
            &w.ln_pre_bias,
            cfg.layer_norm_eps,
        );

        let mut row_scratch = vec![0.0f32; pw.max(width).max(inter)];
        for (layer_idx, lw) in w.layers.iter().enumerate() {
            let normed = layer_norm_f32(
                &hidden,
                n,
                width,
                &lw.norm1_weight,
                &lw.norm1_bias,
                cfg.layer_norm_eps,
            );
            let q = linear_mxfp8_f32(&normed, n, &lw.q_proj, &mut row_scratch)?;
            let k = linear_mxfp8_f32(&normed, n, &lw.k_proj, &mut row_scratch)?;
            let v = linear_mxfp8_f32(&normed, n, &lw.v_proj, &mut row_scratch)?;

            let is_window = cfg.layer_is_window[layer_idx] && layout.windows.len() > 1;
            let attn_out = if !is_window {
                muse_bidirectional_attention_qkv_f32(
                    &q,
                    &k,
                    &v,
                    &layout.xs,
                    &layout.ys,
                    heads,
                    head_dim,
                    cfg.rope_theta,
                )?
            } else {
                let mut combined = vec![0.0f32; n * width];
                for win in &layout.windows {
                    let s = win.start * width;
                    let e = (win.start + win.length) * width;
                    let part = muse_bidirectional_attention_qkv_f32(
                        &q[s..e],
                        &k[s..e],
                        &v[s..e],
                        &layout.xs[win.start..win.start + win.length],
                        &layout.ys[win.start..win.start + win.length],
                        heads,
                        head_dim,
                        cfg.rope_theta,
                    )?;
                    combined[s..e].copy_from_slice(&part);
                }
                combined
            };

            let residual = linear_mxfp8_f32(&attn_out, n, &lw.o_proj, &mut row_scratch)?;
            for (dst, &res) in hidden.iter_mut().zip(residual.iter()) {
                *dst += res;
            }

            // Feed-forward layer is independent across patches (chunked in 1024-patch slices).
            let mut start = 0usize;
            while start < n {
                let chunk = (n - start).min(MUSE_MLP_CHUNK_PATCHES);
                let slice = &mut hidden[start * width..(start + chunk) * width];
                let norm2 = layer_norm_f32(
                    slice,
                    chunk,
                    width,
                    &lw.norm2_weight,
                    &lw.norm2_bias,
                    cfg.layer_norm_eps,
                );
                let mut mid = linear_nvfp4_f32(&norm2, chunk, &lw.mlp_fc1, &mut row_scratch)?;
                for val in &mut mid {
                    *val = gelu_exact_f32(*val);
                }
                let out = linear_mxfp8_f32(&mid, chunk, &lw.mlp_fc2, &mut row_scratch)?;
                for (dst, &o) in slice.iter_mut().zip(out.iter()) {
                    *dst += o;
                }
                start += chunk;
            }
        }

        let post = layer_norm_f32(
            &hidden,
            n,
            width,
            &w.ln_post_weight,
            &w.ln_post_bias,
            cfg.layer_norm_eps,
        );
        let merged = fold_2x2_channel_first_f32(&post, &layout.order, h, gw, width)?;
        let num_tokens = n / 4;
        let mut first = linear_dense_f32(&merged, num_tokens, &w.adapter_fc1)?;
        for val in &mut first {
            *val = gelu_exact_f32(*val);
        }
        let mut second = linear_dense_f32(&first, num_tokens, &w.adapter_fc2)?;
        for val in &mut second {
            *val = gelu_exact_f32(*val);
        }
        let projected_out = linear_dense_f32(&second, num_tokens, &w.vision_projection)?;
        Ok(projected_out.into_iter().map(f32_to_f16_clamped).collect())
    }

    /// Encode one frame with transient GPU GEMM/LayerNorm/GELU acceleration:
    /// - Allocates ONE reusable set of transient `EphemeralBuffer` scratch buffers and ONE
    ///   reusable host staging buffer (`PinnedBuffer` DMA when available) for the entire 50-layer
    ///   forward (eliminating ~300 per-layer `cudaMalloc`/`cudaFree` stalls).
    /// - Parallelizes NVFP4/MXFP8/BF16 -> FP16 dequantization and `head_dim = 96` bidirectional
    ///   attention across CPU cores via zero-dependency `std::thread::scope`.
    /// - Drops every transient `DeviceBuffer` on return and unconditionally resets
    ///   `ephemeral_active_gpu_bytes` to `0` via `EphemeralScopeGuard`.
    fn encode_frame_ephemeral_gpu(
        &self,
        frame: &PreprocessedImage,
        w: &MuseVisionHostWeights,
        ctx: &MuseGpuContext,
        aot: &Sm75AotLibrary,
    ) -> Result<Vec<u16>> {
        let _guard = EphemeralScopeGuard {
            active: &self.ephemeral_active_gpu_bytes,
        };
        ctx.runtime.set_device(ctx.device_id)?;
        let stream = ctx.runtime.create_stream()?;
        let cublas = ctx.runtime.create_cublas()?;
        cublas.set_stream(&stream)?;
        let raw_stream: Sm75Stream = stream.raw().cast();

        let cfg = &self.config;
        let h = frame.grid_thw[1] as usize;
        let gw = frame.grid_thw[2] as usize;
        let n = h * gw;
        let width = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let pw = cfg.patch_width();
        let heads = cfg.num_heads;
        let head_dim = cfg.head_dim();
        let side = cfg.pos_emb_height;
        let merged_dim = cfg.merged_dim();
        let ah = cfg.adapter_hidden_size;
        let out_h = cfg.out_hidden_size;
        let num_tokens = n / 4;
        let max_chunk = n.min(MUSE_MLP_CHUNK_PATCHES);
        let max_w_elems = (width * pw)
            .max(width * width)
            .max(inter * width)
            .max(ah * merged_dim)
            .max(ah * ah)
            .max(out_h * ah);
        let max_bias_elems = width.max(inter);

        let layout = build_muse_window_layout(h, gw, side)?;
        let rope_angles =
            build_muse_rope_2d_cos_sin(&layout.xs, &layout.ys, head_dim, cfg.rope_theta)?;
        let mut packed_patches_f16 = vec![0u16; n * pw];
        for raster_idx in 0..n {
            let dst = layout.order[raster_idx] * pw;
            let src = raster_idx * pw;
            write_f32_to_f16_slice(
                &frame.patches_f32[src..src + pw],
                &mut packed_patches_f16[dst..dst + pw],
            );
        }
        let positions_f32 = build_muse_ij_pos_embeds(&w.pos_table, side, width, h, gw, &layout)?;
        let mut positions_f16 = vec![0u16; n * width];
        write_f32_to_f16_slice(&positions_f32, &mut positions_f16);

        let alloc_raw = |bytes: usize| -> Result<EphemeralBuffer> {
            EphemeralBuffer::alloc_uninit(
                &ctx.runtime,
                bytes,
                &self.ephemeral_active_gpu_bytes,
                &self.ephemeral_peak_gpu_bytes,
            )
        };

        // Single reusable host staging (pinned DMA preferred) + reusable bias/LN staging.
        let mut weight_stage = EphemeralHostStage::new(&ctx.runtime, max_w_elems);
        let mut bias_stage = vec![0u16; max_bias_elems];
        let mut bias2_stage = vec![0u16; width];
        let mut ln_w_stage = vec![0u16; width];
        let mut ln_b_stage = vec![0u16; width];

        // Single reusable transient GPU scratch set across all 50 layers + adapter + projection.
        let weight_dev = alloc_raw(max_w_elems * 2)?;
        let bias_dev = alloc_raw(max_bias_elems * 2)?;
        let bias2_dev = alloc_raw(width * 2)?;
        let ln_w_dev = alloc_raw(width * 2)?;
        let ln_b_dev = alloc_raw(width * 2)?;
        let hidden_dev = alloc_raw(n * width * 2)?;
        let norm_dev = alloc_raw(n * width * 2)?;
        let attn_buf_dev = alloc_raw(n * width * 2)?;
        let mid_dev = alloc_raw(max_chunk * inter * 2)?;
        let fc2_extra_w_dev = if n > MUSE_MLP_CHUNK_PATCHES {
            Some(alloc_raw(width * inter * 2)?)
        } else {
            None
        };

        // Patch embedding + positional add + ln_pre (drops patches_dev immediately after).
        {
            let patches_dev = alloc_raw(n * pw * 2)?;
            let patch_w_elems = width * pw;
            w.patch_embed_weight
                .to_f16_into(weight_stage.as_mut_u16(patch_w_elems))?;
            write_f32_to_f16_slice(&w.ln_pre_weight, &mut ln_w_stage);
            write_f32_to_f16_slice(&w.ln_pre_bias, &mut ln_b_stage);
            let hidden_ptr = hidden_dev.buf.raw_mut_ptr();
            unsafe {
                ctx.runtime.memcpy_h2d_async(
                    patches_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&packed_patches_f16),
                    &stream,
                )?;
                ctx.runtime.memcpy_h2d_async(
                    hidden_ptr,
                    u16_as_bytes(&positions_f16),
                    &stream,
                )?;
                ctx.runtime.memcpy_h2d_async(
                    weight_dev.buf.raw_mut_ptr(),
                    weight_stage.as_bytes(patch_w_elems),
                    &stream,
                )?;
                cublas.gemm_f16_row_major_nt(
                    n as i32,
                    width as i32,
                    pw as i32,
                    1.0,
                    patches_dev.buf.as_ptr(),
                    weight_dev.buf.as_ptr(),
                    1.0,
                    hidden_ptr,
                )?;
                ctx.runtime.memcpy_h2d_async(
                    ln_w_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&ln_w_stage),
                    &stream,
                )?;
                ctx.runtime.memcpy_h2d_async(
                    ln_b_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&ln_b_stage),
                    &stream,
                )?;
                aot.vit_layernorm_fp16(
                    hidden_ptr as *const c_void,
                    ln_w_dev.buf.as_ptr(),
                    ln_b_dev.buf.as_ptr(),
                    hidden_ptr,
                    n as i64,
                    width as i32,
                    cfg.layer_norm_eps,
                    raw_stream,
                )?;
            }
            stream.synchronize()?;
        }

        // Reusable host buffers for parallel head_dim=96 attention across all 50 layers.
        let attn_elems = n * width;
        let mut q_host_f16 = vec![0u16; attn_elems];
        let mut k_host_f16 = vec![0u16; attn_elems];
        let mut v_host_f16 = vec![0u16; attn_elems];
        let mut q_host = vec![0.0f32; attn_elems];
        let mut k_host = vec![0.0f32; attn_elems];
        let mut v_host = vec![0.0f32; attn_elems];
        let mut q_rot = vec![0.0f32; attn_elems];
        let mut k_rot = vec![0.0f32; attn_elems];
        let mut v_rot = vec![0.0f32; attn_elems];
        let mut head_out_buf = vec![0.0f32; attn_elems];
        let mut attn_out_f32 = vec![0.0f32; attn_elems];
        let mut attn_out_f16 = vec![0u16; attn_elems];

        for (layer_idx, lw) in w.layers.iter().enumerate() {
            write_f32_to_f16_slice(&lw.norm1_weight, &mut ln_w_stage);
            write_f32_to_f16_slice(&lw.norm1_bias, &mut ln_b_stage);
            unsafe {
                ctx.runtime.memcpy_h2d_async(
                    ln_w_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&ln_w_stage),
                    &stream,
                )?;
                ctx.runtime.memcpy_h2d_async(
                    ln_b_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&ln_b_stage),
                    &stream,
                )?;
                aot.vit_layernorm_fp16(
                    hidden_dev.buf.as_ptr(),
                    ln_w_dev.buf.as_ptr(),
                    ln_b_dev.buf.as_ptr(),
                    norm_dev.buf.raw_mut_ptr(),
                    n as i64,
                    width as i32,
                    cfg.layer_norm_eps,
                    raw_stream,
                )?;
            }

            run_ephemeral_mxfp8_proj_reuse(
                &ctx.runtime,
                &cublas,
                aot,
                &stream,
                raw_stream,
                norm_dev.buf.as_ptr(),
                n,
                &lw.q_proj,
                &weight_dev.buf,
                &bias_dev.buf,
                &attn_buf_dev.buf,
                &mut weight_stage,
                &mut bias_stage,
                &mut q_host_f16,
            )?;
            run_ephemeral_mxfp8_proj_reuse(
                &ctx.runtime,
                &cublas,
                aot,
                &stream,
                raw_stream,
                norm_dev.buf.as_ptr(),
                n,
                &lw.k_proj,
                &weight_dev.buf,
                &bias_dev.buf,
                &attn_buf_dev.buf,
                &mut weight_stage,
                &mut bias_stage,
                &mut k_host_f16,
            )?;
            run_ephemeral_mxfp8_proj_reuse(
                &ctx.runtime,
                &cublas,
                aot,
                &stream,
                raw_stream,
                norm_dev.buf.as_ptr(),
                n,
                &lw.v_proj,
                &weight_dev.buf,
                &bias_dev.buf,
                &attn_buf_dev.buf,
                &mut weight_stage,
                &mut bias_stage,
                &mut v_host_f16,
            )?;

            write_f16_to_f32_slice(&q_host_f16, &mut q_host);
            write_f16_to_f32_slice(&k_host_f16, &mut k_host);
            write_f16_to_f32_slice(&v_host_f16, &mut v_host);

            let is_window = cfg.layer_is_window[layer_idx] && layout.windows.len() > 1;
            if !is_window {
                muse_bidirectional_attention_qkv_scratch_f32(
                    &q_host,
                    &k_host,
                    &v_host,
                    &rope_angles,
                    n,
                    heads,
                    head_dim,
                    &mut q_rot,
                    &mut k_rot,
                    &mut v_rot,
                    &mut head_out_buf,
                    &mut attn_out_f32,
                );
            } else {
                for win in &layout.windows {
                    let s = win.start * width;
                    let e = (win.start + win.length) * width;
                    let win_elems = e - s;
                    let as_off = win.start * head_dim;
                    let ae_off = (win.start + win.length) * head_dim;
                    muse_bidirectional_attention_qkv_scratch_f32(
                        &q_host[s..e],
                        &k_host[s..e],
                        &v_host[s..e],
                        &rope_angles[as_off..ae_off],
                        win.length,
                        heads,
                        head_dim,
                        &mut q_rot[..win_elems],
                        &mut k_rot[..win_elems],
                        &mut v_rot[..win_elems],
                        &mut head_out_buf[..win_elems],
                        &mut attn_out_f32[s..e],
                    );
                }
            }

            write_f32_to_f16_slice(&attn_out_f32, &mut attn_out_f16);
            let o_elems = lw.o_proj.n * lw.o_proj.k;
            lw.o_proj
                .dequantize_f16_into(weight_stage.as_mut_u16(o_elems))?;
            unsafe {
                ctx.runtime.memcpy_h2d_async(
                    attn_buf_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&attn_out_f16),
                    &stream,
                )?;
                ctx.runtime.memcpy_h2d_async(
                    weight_dev.buf.raw_mut_ptr(),
                    weight_stage.as_bytes(o_elems),
                    &stream,
                )?;
                if let Some(b) = lw.o_proj.bias.as_deref() {
                    write_f32_to_f16_slice(b, &mut bias_stage[..lw.o_proj.n]);
                    ctx.runtime.memcpy_h2d_async(
                        bias_dev.buf.raw_mut_ptr(),
                        u16_as_bytes(&bias_stage[..lw.o_proj.n]),
                        &stream,
                    )?;
                    aot.vit_bias_act_fp16(
                        hidden_dev.buf.raw_mut_ptr(),
                        bias_dev.buf.as_ptr(),
                        n as i64,
                        width as i32,
                        VIT_ACT_IDENTITY,
                        raw_stream,
                    )?;
                }
                cublas.gemm_f16_row_major_nt(
                    n as i32,
                    width as i32,
                    width as i32,
                    1.0,
                    attn_buf_dev.buf.as_ptr(),
                    weight_dev.buf.as_ptr(),
                    1.0,
                    hidden_dev.buf.raw_mut_ptr(),
                )?;
            }
            stream.synchronize()?;

            // Chunked MLP: norm2 -> fc1 -> exact GELU -> fc2 -> residual into hidden_dev.
            write_f32_to_f16_slice(&lw.norm2_weight, &mut ln_w_stage);
            write_f32_to_f16_slice(&lw.norm2_bias, &mut ln_b_stage);
            let fc1_b_ptr = if let Some(b) = lw.mlp_fc1.bias.as_deref() {
                write_f32_to_f16_slice(b, &mut bias_stage[..inter]);
                unsafe {
                    ctx.runtime.memcpy_h2d_async(
                        bias_dev.buf.raw_mut_ptr(),
                        u16_as_bytes(&bias_stage[..inter]),
                        &stream,
                    )?;
                }
                bias_dev.buf.as_ptr()
            } else {
                std::ptr::null()
            };
            let has_fc2_b = if let Some(b) = lw.mlp_fc2.bias.as_deref() {
                write_f32_to_f16_slice(b, &mut bias2_stage[..width]);
                unsafe {
                    ctx.runtime.memcpy_h2d_async(
                        bias2_dev.buf.raw_mut_ptr(),
                        u16_as_bytes(&bias2_stage[..width]),
                        &stream,
                    )?;
                }
                true
            } else {
                false
            };
            unsafe {
                ctx.runtime.memcpy_h2d_async(
                    ln_w_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&ln_w_stage),
                    &stream,
                )?;
                ctx.runtime.memcpy_h2d_async(
                    ln_b_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&ln_b_stage),
                    &stream,
                )?;
            }

            let fc1_elems = lw.mlp_fc1.n * lw.mlp_fc1.k;
            let fc2_elems = lw.mlp_fc2.n * lw.mlp_fc2.k;
            if n <= MUSE_MLP_CHUNK_PATCHES {
                lw.mlp_fc1
                    .dequantize_f16_into(weight_stage.as_mut_u16(fc1_elems))?;
                unsafe {
                    aot.vit_layernorm_fp16(
                        hidden_dev.buf.as_ptr(),
                        ln_w_dev.buf.as_ptr(),
                        ln_b_dev.buf.as_ptr(),
                        norm_dev.buf.raw_mut_ptr(),
                        n as i64,
                        width as i32,
                        cfg.layer_norm_eps,
                        raw_stream,
                    )?;
                    ctx.runtime.memcpy_h2d_async(
                        weight_dev.buf.raw_mut_ptr(),
                        weight_stage.as_bytes(fc1_elems),
                        &stream,
                    )?;
                    cublas.gemm_f16_row_major_nt(
                        n as i32,
                        inter as i32,
                        width as i32,
                        1.0,
                        norm_dev.buf.as_ptr(),
                        weight_dev.buf.as_ptr(),
                        0.0,
                        mid_dev.buf.raw_mut_ptr(),
                    )?;
                    aot.vit_bias_act_fp16(
                        mid_dev.buf.raw_mut_ptr(),
                        fc1_b_ptr,
                        n as i64,
                        inter as i32,
                        VIT_ACT_GELU_EXACT,
                        raw_stream,
                    )?;
                }
                stream.synchronize()?;

                lw.mlp_fc2
                    .dequantize_f16_into(weight_stage.as_mut_u16(fc2_elems))?;
                unsafe {
                    ctx.runtime.memcpy_h2d_async(
                        weight_dev.buf.raw_mut_ptr(),
                        weight_stage.as_bytes(fc2_elems),
                        &stream,
                    )?;
                    if has_fc2_b {
                        aot.vit_bias_act_fp16(
                            hidden_dev.buf.raw_mut_ptr(),
                            bias2_dev.buf.as_ptr(),
                            n as i64,
                            width as i32,
                            VIT_ACT_IDENTITY,
                            raw_stream,
                        )?;
                    }
                    cublas.gemm_f16_row_major_nt(
                        n as i32,
                        width as i32,
                        inter as i32,
                        1.0,
                        mid_dev.buf.as_ptr(),
                        weight_dev.buf.as_ptr(),
                        1.0,
                        hidden_dev.buf.raw_mut_ptr(),
                    )?;
                }
                stream.synchronize()?;
            } else {
                let fc2_w_dev = fc2_extra_w_dev.as_ref().ok_or_else(|| {
                    Sm75Error::Internal("missing ephemeral fc2 weight buffer".to_string())
                })?;
                lw.mlp_fc1
                    .dequantize_f16_into(weight_stage.as_mut_u16(fc1_elems))?;
                unsafe {
                    ctx.runtime.memcpy_h2d_async(
                        weight_dev.buf.raw_mut_ptr(),
                        weight_stage.as_bytes(fc1_elems),
                        &stream,
                    )?;
                }
                stream.synchronize()?;

                lw.mlp_fc2
                    .dequantize_f16_into(weight_stage.as_mut_u16(fc2_elems))?;
                unsafe {
                    ctx.runtime.memcpy_h2d_async(
                        fc2_w_dev.buf.raw_mut_ptr(),
                        weight_stage.as_bytes(fc2_elems),
                        &stream,
                    )?;
                    let mut start = 0usize;
                    while start < n {
                        let chunk = (n - start).min(MUSE_MLP_CHUNK_PATCHES);
                        let rows_ptr = (hidden_dev.buf.raw_mut_ptr() as *mut u8)
                            .add(start * width * 2) as *mut c_void;
                        aot.vit_layernorm_fp16(
                            rows_ptr as *const c_void,
                            ln_w_dev.buf.as_ptr(),
                            ln_b_dev.buf.as_ptr(),
                            norm_dev.buf.raw_mut_ptr(),
                            chunk as i64,
                            width as i32,
                            cfg.layer_norm_eps,
                            raw_stream,
                        )?;
                        cublas.gemm_f16_row_major_nt(
                            chunk as i32,
                            inter as i32,
                            width as i32,
                            1.0,
                            norm_dev.buf.as_ptr(),
                            weight_dev.buf.as_ptr(),
                            0.0,
                            mid_dev.buf.raw_mut_ptr(),
                        )?;
                        aot.vit_bias_act_fp16(
                            mid_dev.buf.raw_mut_ptr(),
                            fc1_b_ptr,
                            chunk as i64,
                            inter as i32,
                            VIT_ACT_GELU_EXACT,
                            raw_stream,
                        )?;
                        if has_fc2_b {
                            aot.vit_bias_act_fp16(
                                rows_ptr,
                                bias2_dev.buf.as_ptr(),
                                chunk as i64,
                                width as i32,
                                VIT_ACT_IDENTITY,
                                raw_stream,
                            )?;
                        }
                        cublas.gemm_f16_row_major_nt(
                            chunk as i32,
                            width as i32,
                            inter as i32,
                            1.0,
                            mid_dev.buf.as_ptr(),
                            fc2_w_dev.buf.as_ptr(),
                            1.0,
                            rows_ptr,
                        )?;
                        start += chunk;
                    }
                }
                stream.synchronize()?;
            }
        }

        let mut post_f16 = vec![0u16; n * width];
        write_f32_to_f16_slice(&w.ln_post_weight, &mut ln_w_stage);
        write_f32_to_f16_slice(&w.ln_post_bias, &mut ln_b_stage);
        {
            let hidden_ptr = hidden_dev.buf.raw_mut_ptr();
            unsafe {
                ctx.runtime.memcpy_h2d_async(
                    ln_w_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&ln_w_stage),
                    &stream,
                )?;
                ctx.runtime.memcpy_h2d_async(
                    ln_b_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&ln_b_stage),
                    &stream,
                )?;
                aot.vit_layernorm_fp16(
                    hidden_ptr as *const c_void,
                    ln_w_dev.buf.as_ptr(),
                    ln_b_dev.buf.as_ptr(),
                    hidden_ptr,
                    n as i64,
                    width as i32,
                    cfg.layer_norm_eps,
                    raw_stream,
                )?;
                ctx.runtime.memcpy_d2h_async(
                    u16_as_mut_bytes(&mut post_f16),
                    hidden_ptr as *const c_void,
                    &stream,
                )?;
            }
            stream.synchronize()?;
        }
        drop(fc2_extra_w_dev);
        drop(mid_dev);
        drop(attn_buf_dev);
        drop(norm_dev);
        drop(hidden_dev);
        drop(bias2_dev);
        drop(bias_dev);
        drop(ln_b_dev);
        drop(ln_w_dev);

        let post_f32: Vec<f32> = post_f16.into_iter().map(f16_to_f32).collect();
        let merged_f32 = fold_2x2_channel_first_f32(&post_f32, &layout.order, h, gw, width)?;
        let mut merged_f16 = vec![0u16; num_tokens * merged_dim];
        write_f32_to_f16_slice(&merged_f32, &mut merged_f16);

        let merged_dev = alloc_raw(num_tokens * merged_dim * 2)?;
        let first_dev = alloc_raw(num_tokens * ah * 2)?;
        let a1_elems = ah * merged_dim;
        w.adapter_fc1
            .to_f16_into(weight_stage.as_mut_u16(a1_elems))?;
        unsafe {
            ctx.runtime.memcpy_h2d_async(
                merged_dev.buf.raw_mut_ptr(),
                u16_as_bytes(&merged_f16),
                &stream,
            )?;
            ctx.runtime.memcpy_h2d_async(
                weight_dev.buf.raw_mut_ptr(),
                weight_stage.as_bytes(a1_elems),
                &stream,
            )?;
            cublas.gemm_f16_row_major_nt(
                num_tokens as i32,
                ah as i32,
                merged_dim as i32,
                1.0,
                merged_dev.buf.as_ptr(),
                weight_dev.buf.as_ptr(),
                0.0,
                first_dev.buf.raw_mut_ptr(),
            )?;
            aot.vit_bias_act_fp16(
                first_dev.buf.raw_mut_ptr(),
                std::ptr::null(),
                num_tokens as i64,
                ah as i32,
                VIT_ACT_GELU_EXACT,
                raw_stream,
            )?;
        }
        stream.synchronize()?;
        drop(merged_dev);

        let second_dev = alloc_raw(num_tokens * ah * 2)?;
        let a2_elems = ah * ah;
        w.adapter_fc2
            .to_f16_into(weight_stage.as_mut_u16(a2_elems))?;
        unsafe {
            ctx.runtime.memcpy_h2d_async(
                weight_dev.buf.raw_mut_ptr(),
                weight_stage.as_bytes(a2_elems),
                &stream,
            )?;
            cublas.gemm_f16_row_major_nt(
                num_tokens as i32,
                ah as i32,
                ah as i32,
                1.0,
                first_dev.buf.as_ptr(),
                weight_dev.buf.as_ptr(),
                0.0,
                second_dev.buf.raw_mut_ptr(),
            )?;
            aot.vit_bias_act_fp16(
                second_dev.buf.raw_mut_ptr(),
                std::ptr::null(),
                num_tokens as i64,
                ah as i32,
                VIT_ACT_GELU_EXACT,
                raw_stream,
            )?;
        }
        stream.synchronize()?;
        drop(first_dev);

        let mut out_f16 = vec![0u16; num_tokens * out_h];
        let out_dev = alloc_raw(num_tokens * out_h * 2)?;
        let proj_elems = out_h * ah;
        w.vision_projection
            .to_f16_into(weight_stage.as_mut_u16(proj_elems))?;
        unsafe {
            ctx.runtime.memcpy_h2d_async(
                weight_dev.buf.raw_mut_ptr(),
                weight_stage.as_bytes(proj_elems),
                &stream,
            )?;
            cublas.gemm_f16_row_major_nt(
                num_tokens as i32,
                out_h as i32,
                ah as i32,
                1.0,
                second_dev.buf.as_ptr(),
                weight_dev.buf.as_ptr(),
                0.0,
                out_dev.buf.raw_mut_ptr(),
            )?;
            ctx.runtime.memcpy_d2h_async(
                u16_as_mut_bytes(&mut out_f16),
                out_dev.buf.as_ptr(),
                &stream,
            )?;
        }
        stream.synchronize()?;
        Ok(out_f16)
    }

    /// Encode one frame using already-resident GPU FP16 weights (active only in `Resident` mode).
    fn encode_frame_resident_gpu(
        &self,
        frame: &PreprocessedImage,
        w: &MuseVisionHostWeights,
        ctx: &MuseGpuContext,
        rw: &MuseResidentGpuWeights,
        aot: &Sm75AotLibrary,
    ) -> Result<Vec<u16>> {
        ctx.runtime.set_device(ctx.device_id)?;
        let stream = ctx.runtime.create_stream()?;
        let cublas = ctx.runtime.create_cublas()?;
        cublas.set_stream(&stream)?;
        let raw_stream: Sm75Stream = stream.raw().cast();

        let cfg = &self.config;
        let h = frame.grid_thw[1] as usize;
        let gw = frame.grid_thw[2] as usize;
        let n = h * gw;
        let width = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let pw = cfg.patch_width();
        let heads = cfg.num_heads;
        let head_dim = cfg.head_dim();
        let side = cfg.pos_emb_height;

        let layout = build_muse_window_layout(h, gw, side)?;
        let mut packed_patches_f16 = vec![0u16; n * pw];
        for raster_idx in 0..n {
            let dst = layout.order[raster_idx] * pw;
            let src = raster_idx * pw;
            for j in 0..pw {
                packed_patches_f16[dst + j] = f32_to_f16_clamped(frame.patches_f32[src + j]);
            }
        }
        let positions_f16 = f32_slice_to_f16(&build_muse_ij_pos_embeds(
            &w.pos_table,
            side,
            width,
            h,
            gw,
            &layout,
        )?);

        let mut patches_dev = ctx.runtime.alloc_device(n * pw * 2)?;
        patches_dev.copy_from_host(u16_as_bytes(&packed_patches_f16))?;
        let mut hidden_dev = ctx.runtime.alloc_device(n * width * 2)?;
        hidden_dev.copy_from_host(u16_as_bytes(&positions_f16))?;
        let norm_dev = ctx.runtime.alloc_device(n * width * 2)?;
        let attn_buf_dev = ctx.runtime.alloc_device(n * width * 2)?;
        let mut mid_dev = ctx
            .runtime
            .alloc_device(n.min(MUSE_MLP_CHUNK_PATCHES) * inter * 2)?;

        let hidden_ptr = hidden_dev.raw_mut_ptr();
        unsafe {
            cublas.gemm_f16_row_major_nt(
                n as i32,
                width as i32,
                pw as i32,
                1.0,
                patches_dev.as_ptr(),
                rw.patch_embed.as_ptr(),
                1.0,
                hidden_ptr,
            )?;
            aot.vit_layernorm_fp16(
                hidden_ptr as *const c_void,
                rw.ln_pre_weight.as_ptr(),
                rw.ln_pre_bias.as_ptr(),
                hidden_ptr,
                n as i64,
                width as i32,
                cfg.layer_norm_eps,
                raw_stream,
            )?;
        }
        drop(patches_dev);

        let mut q_f16 = vec![0u16; n * width];
        let mut k_f16 = vec![0u16; n * width];
        let mut v_f16 = vec![0u16; n * width];
        let mut q_host = vec![0.0f32; n * width];
        let mut k_host = vec![0.0f32; n * width];
        let mut v_host = vec![0.0f32; n * width];

        for (layer_idx, lw) in rw.layers.iter().enumerate() {
            unsafe {
                aot.vit_layernorm_fp16(
                    hidden_dev.as_ptr(),
                    lw.norm1_weight.as_ptr(),
                    lw.norm1_bias.as_ptr(),
                    norm_dev.raw_mut_ptr(),
                    n as i64,
                    width as i32,
                    cfg.layer_norm_eps,
                    raw_stream,
                )?;
                for (proj_w, proj_b, host_dst) in [
                    (&lw.q_proj, lw.q_bias.as_ref(), &mut q_f16),
                    (&lw.k_proj, lw.k_bias.as_ref(), &mut k_f16),
                    (&lw.v_proj, lw.v_bias.as_ref(), &mut v_f16),
                ] {
                    cublas.gemm_f16_row_major_nt(
                        n as i32,
                        width as i32,
                        width as i32,
                        1.0,
                        norm_dev.as_ptr(),
                        proj_w.as_ptr(),
                        0.0,
                        attn_buf_dev.raw_mut_ptr(),
                    )?;
                    if let Some(b) = proj_b {
                        aot.vit_bias_act_fp16(
                            attn_buf_dev.raw_mut_ptr(),
                            b.as_ptr(),
                            n as i64,
                            width as i32,
                            VIT_ACT_IDENTITY,
                            raw_stream,
                        )?;
                    }
                    stream.synchronize()?;
                    attn_buf_dev.copy_to_host(u16_as_mut_bytes(host_dst))?;
                }
            }
            for i in 0..(n * width) {
                q_host[i] = f16_to_f32(q_f16[i]);
                k_host[i] = f16_to_f32(k_f16[i]);
                v_host[i] = f16_to_f32(v_f16[i]);
            }
            let is_window = cfg.layer_is_window[layer_idx] && layout.windows.len() > 1;
            let attn_out_f32 = if !is_window {
                muse_bidirectional_attention_qkv_f32(
                    &q_host,
                    &k_host,
                    &v_host,
                    &layout.xs,
                    &layout.ys,
                    heads,
                    head_dim,
                    cfg.rope_theta,
                )?
            } else {
                let mut combined = vec![0.0f32; n * width];
                for win in &layout.windows {
                    let s = win.start * width;
                    let e = (win.start + win.length) * width;
                    let part = muse_bidirectional_attention_qkv_f32(
                        &q_host[s..e],
                        &k_host[s..e],
                        &v_host[s..e],
                        &layout.xs[win.start..win.start + win.length],
                        &layout.ys[win.start..win.start + win.length],
                        heads,
                        head_dim,
                        cfg.rope_theta,
                    )?;
                    combined[s..e].copy_from_slice(&part);
                }
                combined
            };
            let mut attn_out_dev = ctx.runtime.alloc_device(n * width * 2)?;
            attn_out_dev.copy_from_host(u16_as_bytes(&f32_slice_to_f16(&attn_out_f32)))?;
            unsafe {
                if let Some(ref b) = lw.o_bias {
                    aot.vit_bias_act_fp16(
                        hidden_dev.as_mut_ptr(),
                        b.as_ptr(),
                        n as i64,
                        width as i32,
                        VIT_ACT_IDENTITY,
                        raw_stream,
                    )?;
                }
                cublas.gemm_f16_row_major_nt(
                    n as i32,
                    width as i32,
                    width as i32,
                    1.0,
                    attn_out_dev.as_ptr(),
                    lw.o_proj.as_ptr(),
                    1.0,
                    hidden_dev.as_mut_ptr(),
                )?;
                let mut start = 0usize;
                while start < n {
                    let chunk = (n - start).min(MUSE_MLP_CHUNK_PATCHES);
                    let rows_ptr = (hidden_dev.as_mut_ptr() as *mut u8)
                        .add(start * width * 2) as *mut c_void;
                    aot.vit_layernorm_fp16(
                        rows_ptr as *const c_void,
                        lw.norm2_weight.as_ptr(),
                        lw.norm2_bias.as_ptr(),
                        norm_dev.raw_mut_ptr(),
                        chunk as i64,
                        width as i32,
                        cfg.layer_norm_eps,
                        raw_stream,
                    )?;
                    cublas.gemm_f16_row_major_nt(
                        chunk as i32,
                        inter as i32,
                        width as i32,
                        1.0,
                        norm_dev.as_ptr(),
                        lw.mlp_fc1.as_ptr(),
                        0.0,
                        mid_dev.as_mut_ptr(),
                    )?;
                    aot.vit_bias_act_fp16(
                        mid_dev.as_mut_ptr(),
                        lw.mlp_fc1_bias
                            .as_ref()
                            .map_or(std::ptr::null(), |b| b.as_ptr()),
                        chunk as i64,
                        inter as i32,
                        VIT_ACT_GELU_EXACT,
                        raw_stream,
                    )?;
                    if let Some(ref b) = lw.mlp_fc2_bias {
                        aot.vit_bias_act_fp16(
                            rows_ptr,
                            b.as_ptr(),
                            chunk as i64,
                            width as i32,
                            VIT_ACT_IDENTITY,
                            raw_stream,
                        )?;
                    }
                    cublas.gemm_f16_row_major_nt(
                        chunk as i32,
                        width as i32,
                        inter as i32,
                        1.0,
                        mid_dev.as_ptr(),
                        lw.mlp_fc2.as_ptr(),
                        1.0,
                        rows_ptr,
                    )?;
                    start += chunk;
                }
            }
            stream.synchronize()?;
        }

        let mut post_f16 = vec![0u16; n * width];
        let hidden_ptr = hidden_dev.raw_mut_ptr();
        unsafe {
            aot.vit_layernorm_fp16(
                hidden_ptr as *const c_void,
                rw.ln_post_weight.as_ptr(),
                rw.ln_post_bias.as_ptr(),
                hidden_ptr,
                n as i64,
                width as i32,
                cfg.layer_norm_eps,
                raw_stream,
            )?;
        }
        stream.synchronize()?;
        hidden_dev.copy_to_host(u16_as_mut_bytes(&mut post_f16))?;
        drop(mid_dev);
        drop(attn_buf_dev);
        drop(norm_dev);
        drop(hidden_dev);

        let post_f32: Vec<f32> = post_f16.into_iter().map(f16_to_f32).collect();
        let merged_f32 = fold_2x2_channel_first_f32(&post_f32, &layout.order, h, gw, width)?;
        let num_tokens = n / 4;
        let merged_dim = cfg.merged_dim();
        let ah = cfg.adapter_hidden_size;
        let out_h = cfg.out_hidden_size;

        let mut merged_dev = ctx.runtime.alloc_device(num_tokens * merged_dim * 2)?;
        merged_dev.copy_from_host(u16_as_bytes(&f32_slice_to_f16(&merged_f32)))?;
        let mut first_dev = ctx.runtime.alloc_device(num_tokens * ah * 2)?;
        let mut second_dev = ctx.runtime.alloc_device(num_tokens * ah * 2)?;
        let mut out_dev = ctx.runtime.alloc_device(num_tokens * out_h * 2)?;
        unsafe {
            cublas.gemm_f16_row_major_nt(
                num_tokens as i32,
                ah as i32,
                merged_dim as i32,
                1.0,
                merged_dev.as_ptr(),
                rw.adapter_fc1.as_ptr(),
                0.0,
                first_dev.as_mut_ptr(),
            )?;
            aot.vit_bias_act_fp16(
                first_dev.as_mut_ptr(),
                std::ptr::null(),
                num_tokens as i64,
                ah as i32,
                VIT_ACT_GELU_EXACT,
                raw_stream,
            )?;
            cublas.gemm_f16_row_major_nt(
                num_tokens as i32,
                ah as i32,
                ah as i32,
                1.0,
                first_dev.as_ptr(),
                rw.adapter_fc2.as_ptr(),
                0.0,
                second_dev.as_mut_ptr(),
            )?;
            aot.vit_bias_act_fp16(
                second_dev.as_mut_ptr(),
                std::ptr::null(),
                num_tokens as i64,
                ah as i32,
                VIT_ACT_GELU_EXACT,
                raw_stream,
            )?;
            cublas.gemm_f16_row_major_nt(
                num_tokens as i32,
                out_h as i32,
                ah as i32,
                1.0,
                second_dev.as_ptr(),
                rw.vision_projection.as_ptr(),
                0.0,
                out_dev.as_mut_ptr(),
            )?;
        }
        stream.synchronize()?;
        let mut out_f16 = vec![0u16; num_tokens * out_h];
        out_dev.copy_to_host(u16_as_mut_bytes(&mut out_f16))?;
        Ok(out_f16)
    }

    /// Lightweight deterministic CPU mock output when no checkpoint weights are attached.
    fn encode_frame_mock(&self, frame: &PreprocessedImage) -> Vec<u16> {
        let num_tokens = frame.num_merged_tokens as usize;
        let out_h = self.config.out_hidden_size;
        let pw = frame.patch_dim;
        let gh = frame.grid_thw[1] as usize;
        let gw = frame.grid_thw[2] as usize;
        let mut out = Vec::with_capacity(num_tokens * out_h);
        for tok in 0..num_tokens {
            let br = (tok / (gw / 2)) * 2;
            let bc = (tok % (gw / 2)) * 2;
            let mut mean_val = 0.0f32;
            for dr in 0..2 {
                for dc in 0..2 {
                    let p_idx = (br + dr) * gw + (bc + dc);
                    let patch = &frame.patches_f32[p_idx * pw..(p_idx + 1) * pw];
                    mean_val += patch.iter().copied().sum::<f32>();
                }
            }
            mean_val /= (4 * pw).max(1) as f32;
            let seed = (frame.content_hash[tok % 32] as f32) / 255.0 - 0.5;
            for o in 0..out_h {
                let phase = ((tok * 13 + o * 7) % 64) as f32 * 0.1;
                let v = (mean_val + seed * 0.25) * phase.cos() + 0.05 * phase.sin();
                out.push(f32_to_f16_clamped(v));
            }
        }
        let _ = gh;
        out
    }
    fn encode_single_frame(
        &self,
        frame: &PreprocessedImage,
        last_free_bytes: &mut usize,
        max_required_bytes: &mut usize,
    ) -> Result<(Vec<u16>, &'static str)> {
        let Some(weights) = self.host_weights.as_ref() else {
            return Ok((self.encode_frame_mock(frame), "mock"));
        };
        let (frame_out, frame_path) = match (self.mode, self.gpu_ctx.as_ref()) {
            (MuseVisionMode::Resident, Some(ctx))
                if ctx.runtime.backend() == CudaBackend::RealCuda =>
            {
                match (ctx.resident_weights.as_ref(), ctx.aot.as_deref()) {
                    (Some(rw), Some(aot)) => (
                        self.encode_frame_resident_gpu(frame, weights, ctx, rw, aot)?,
                        "resident_gpu",
                    ),
                    (rw_opt, aot_opt) => {
                        tracing::warn!(
                            mode = self.mode.as_str(),
                            has_resident_weights = rw_opt.is_some(),
                            has_aot = aot_opt.is_some(),
                            num_patches = frame.num_patches(),
                            "resident Muse ViT missing GPU weights or AOT library; falling back to CPU"
                        );
                        (self.encode_frame_cpu(frame, weights)?, "cpu_fallback")
                    }
                }
            }
            (MuseVisionMode::Ephemeral, Some(ctx))
                if ctx.runtime.backend() == CudaBackend::RealCuda =>
            {
                let required_bytes =
                    estimate_muse_ephemeral_vram_bytes(&self.config, frame.num_patches());
                *max_required_bytes = (*max_required_bytes).max(required_bytes);
                let free_bytes = match ctx.runtime.mem_get_info(ctx.device_id) {
                    Ok((free, _)) => free,
                    Err(err) => {
                        tracing::warn!(
                            device_id = ctx.device_id,
                            error = %err,
                            "ephemeral Muse ViT mem_get_info failed; falling back to CPU"
                        );
                        0
                    }
                };
                *last_free_bytes = free_bytes;
                if free_bytes >= required_bytes {
                    if let Some(aot) = ctx.aot.as_deref() {
                        match self.encode_frame_ephemeral_gpu(frame, weights, ctx, aot) {
                            Ok(out) => (out, "ephemeral_gpu"),
                            Err(err) if is_cuda_oom(&err) => {
                                tracing::warn!(
                                    device_id = ctx.device_id,
                                    free_mib = free_bytes / (1024 * 1024),
                                    required_mib = required_bytes.div_ceil(1024 * 1024),
                                    num_patches = frame.num_patches(),
                                    error = %err,
                                    "ephemeral Muse ViT hit CUDA OOM; falling back to CPU"
                                );
                                (self.encode_frame_cpu(frame, weights)?, "cpu_fallback")
                            }
                            Err(err) => return Err(err),
                        }
                    } else {
                        tracing::warn!(
                            device_id = ctx.device_id,
                            num_patches = frame.num_patches(),
                            "ephemeral Muse ViT missing SM75 AOT library; falling back to CPU"
                        );
                        (self.encode_frame_cpu(frame, weights)?, "cpu_fallback")
                    }
                } else {
                    tracing::warn!(
                        device_id = ctx.device_id,
                        free_mib = free_bytes / (1024 * 1024),
                        required_mib = required_bytes.div_ceil(1024 * 1024),
                        num_patches = frame.num_patches(),
                        "ephemeral Muse ViT free VRAM below dynamic required budget; falling back to CPU"
                    );
                    (self.encode_frame_cpu(frame, weights)?, "cpu_fallback")
                }
            }
            _ => (self.encode_frame_cpu(frame, weights)?, "cpu_fallback"),
        };
        Ok((frame_out, frame_path))
    }

    fn encode_images_uncached(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        if !self.mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "MuseVisionTransformer is disabled (SM75_VISION=0)".to_string(),
            ));
        }
        validate_image_count(images.len(), self.max_images_per_prompt)?;
        if images.is_empty() {
            return Ok(VisionBatch::default());
        }
        let num_images = images.len();
        let mut grid_thw = Vec::with_capacity(num_images);
        let mut tokens_per_image = Vec::with_capacity(num_images);
        let mut mm_block_hashes = Vec::with_capacity(num_images);
        let mut patch_embeds_f16 = Vec::new();
        let mut total_tokens = 0usize;
        let mut total_patches = 0usize;

        let t0 = std::time::Instant::now();
        let mut exec_path: Option<&'static str> = None;
        let mut last_free_bytes: usize = 0;
        let mut max_required_bytes: usize = 0;

        for (idx, img) in images.iter().enumerate() {
            let frame = preprocess_muse_image(img, self.config.max_image_tokens)
                .map_err(|e| Sm75Error::Vision(format!("muse preprocess image[{idx}]: {e}")))?;
            total_patches += frame.num_patches();
            total_tokens += frame.num_merged_tokens as usize;
            grid_thw.push(frame.grid_thw);
            tokens_per_image.push(frame.num_merged_tokens);
            mm_block_hashes.push(frame.content_hash);
            let (frame_out, frame_path) =
                self.encode_single_frame(&frame, &mut last_free_bytes, &mut max_required_bytes)?;
            // Drop each preprocessed frame immediately for O(1) host-RAM residency across 64+ images.
            drop(frame);
            exec_path = match exec_path {
                Some("cpu_fallback") => Some("cpu_fallback"),
                _ => Some(frame_path),
            };
            patch_embeds_f16.extend_from_slice(&frame_out);
        }

        let exec_path = exec_path.unwrap_or(if self.host_weights.is_some() {
            "cpu_fallback"
        } else {
            "mock"
        });

        let mrope_pos_ids =
            build_vision_only_mrope_3d_positions(&grid_thw, self.config.merge_size as u32)?;
        let active_ephemeral_bytes = self.ephemeral_active_gpu_bytes();
        let peak_ephemeral_mib = self.ephemeral_peak_gpu_bytes() / (1024 * 1024);
        let free_mib = last_free_bytes / (1024 * 1024);
        let required_mib = max_required_bytes.div_ceil(1024 * 1024);
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        tracing::info!(
            mode = self.mode.as_str(),
            path = exec_path,
            num_images,
            total_patches,
            total_tokens,
            free_mib,
            required_mib,
            peak_ephemeral_mib,
            active_ephemeral_bytes,
            elapsed_ms,
            "muse vision encode complete"
        );
        Ok(VisionBatch {
            num_images: num_images as u32,
            tokens_per_image,
            grid_thw,
            patch_embeds_f16,
            deepstack_embeds: Vec::new(),
            mrope_pos_ids,
            mrope_position_delta: 0,
            mm_block_hashes,
        })
    }

    /// Encode images through a content-hashed `VisionEmbedCache` using a Muse-specific
    /// `(image_sha256, muse_geom_digest, muse_model_tag)` key so Qwen4 and Muse never collide.
    ///
    /// On cache hit: returns cached FP16 embeddings immediately with zero preprocessing, zero GPU
    /// upload, and zero ViT execution. On cache miss: runs the existing ephemeral/resident/CPU
    /// ViT-G/14 path and stores each encoded image into `cache`.
    pub fn encode_images_with_cache(
        &self,
        images: &[DecodedImage],
        cache: &VisionEmbedCache,
    ) -> Result<VisionBatch> {
        if !self.mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "MuseVisionTransformer is disabled (SM75_VISION=0)".to_string(),
            ));
        }
        validate_image_count(images.len(), self.max_images_per_prompt)?;
        if images.is_empty() {
            return Ok(VisionBatch::default());
        }
        if !cache.is_enabled() {
            return self.encode_images_uncached(images);
        }

        let t0 = std::time::Instant::now();
        let geom_digest = compute_muse_geom_digest(&self.config);
        let model_tag = self.model_tag();
        let out_h = self.config.out_hidden_size;

        let mut slots: Vec<Arc<CachedVisionOutput>> = Vec::with_capacity(images.len());
        let mut mm_block_hashes: Vec<[u8; 32]> = Vec::with_capacity(images.len());
        let mut batch_misses: HashMap<[u8; 32], Arc<CachedVisionOutput>> = HashMap::new();
        let mut total_tokens = 0usize;
        let mut total_patches = 0usize;
        let mut cache_hits = 0usize;
        let mut cache_misses = 0usize;
        let mut exec_path: Option<&'static str> = None;
        let mut last_free_bytes: usize = 0;
        let mut max_required_bytes: usize = 0;

        for (idx, img) in images.iter().enumerate() {
            let content_hash = compute_decoded_image_hash(img)
                .map_err(|e| Sm75Error::Vision(format!("muse image[{idx}] hash: {e}")))?;
            let key = VisionEmbedKey::new(content_hash, geom_digest, model_tag.clone());
            if let Some(hit) = cache.get(&key) {
                if hit.patch_embeds_f16.len() == (hit.num_merged_tokens as usize) * out_h
                    && hit.deepstack_embeds.is_empty()
                {
                    total_tokens += hit.num_merged_tokens as usize;
                    cache_hits += 1;
                    slots.push(hit);
                    mm_block_hashes.push(content_hash);
                    continue;
                }
            }
            if let Some(dup) = batch_misses.get(&content_hash) {
                total_tokens += dup.num_merged_tokens as usize;
                cache_hits += 1;
                slots.push(Arc::clone(dup));
                mm_block_hashes.push(content_hash);
                continue;
            }
            let frame = preprocess_muse_image(img, self.config.max_image_tokens)
                .map_err(|e| Sm75Error::Vision(format!("muse preprocess image[{idx}]: {e}")))?;
            total_patches += frame.num_patches();
            let (frame_out, frame_path) =
                self.encode_single_frame(&frame, &mut last_free_bytes, &mut max_required_bytes)?;
            exec_path = match exec_path {
                Some("cpu_fallback") => Some("cpu_fallback"),
                _ => Some(frame_path),
            };
            let entry = Arc::new(CachedVisionOutput::new(
                frame_out,
                frame.grid_thw,
                frame.num_merged_tokens,
            ));
            let _ = cache.insert_arc(key, Arc::clone(&entry));
            total_tokens += entry.num_merged_tokens as usize;
            cache_misses += 1;
            batch_misses.insert(content_hash, Arc::clone(&entry));
            slots.push(entry);
            mm_block_hashes.push(content_hash);
        }

        let mut grid_thw = Vec::with_capacity(images.len());
        let mut tokens_per_image = Vec::with_capacity(images.len());
        let mut patch_embeds_f16 = Vec::with_capacity(total_tokens * out_h);
        for entry in &slots {
            grid_thw.push(entry.grid_thw);
            tokens_per_image.push(entry.num_merged_tokens);
            patch_embeds_f16.extend_from_slice(&entry.patch_embeds_f16);
        }
        let mrope_pos_ids =
            build_vision_only_mrope_3d_positions(&grid_thw, self.config.merge_size as u32)?;

        let path_label = match (cache_hits, cache_misses, exec_path) {
            (_, 0, _) => "cache_hit",
            (0, _, Some(p)) => p,
            (_, _, Some(_)) => "cache_partial",
            _ => "mock",
        };
        tracing::info!(
            mode = self.mode.as_str(),
            path = path_label,
            num_images = images.len(),
            cache_hits,
            cache_misses,
            total_patches,
            total_tokens,
            free_mib = last_free_bytes / (1024 * 1024),
            required_mib = max_required_bytes.div_ceil(1024 * 1024),
            peak_ephemeral_mib = self.ephemeral_peak_gpu_bytes() / (1024 * 1024),
            active_ephemeral_bytes = self.ephemeral_active_gpu_bytes(),
            elapsed_ms = t0.elapsed().as_millis() as u64,
            "muse vision encode complete"
        );
        Ok(VisionBatch {
            num_images: images.len() as u32,
            tokens_per_image,
            grid_thw,
            patch_embeds_f16,
            deepstack_embeds: Vec::new(),
            mrope_pos_ids,
            mrope_position_delta: 0,
            mm_block_hashes,
        })
    }
}

impl VisionEncoder for MuseVisionTransformer {
    fn max_images_per_prompt(&self) -> u32 {
        self.max_images_per_prompt
    }

    fn encode_images(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        if let Some(ref cache) = self.embed_cache {
            return self.encode_images_with_cache(images, cache);
        }
        self.encode_images_uncached(images)
    }
}

fn dequantize_nvfp4_f16_rows(
    packed: &[u8],
    scales: &[u8],
    s2: f32,
    lut: &[f32; 256],
    r_start: usize,
    k: usize,
    dst_chunk: &mut [u16],
) {
    let row_p = k / 2;
    let row_s = k / 16;
    let groups = k / 16;
    let chunk_rows = dst_chunk.len() / k;
    for lr in 0..chunk_rows {
        let r = r_start + lr;
        let packed_row = &packed[r * row_p..(r + 1) * row_p];
        let scale_row = &scales[r * row_s..(r + 1) * row_s];
        let dst_row = &mut dst_chunk[lr * k..(lr + 1) * k];
        for g in 0..groups {
            let scale = lut[scale_row[g] as usize] * s2;
            let dst_group = &mut dst_row[g * 16..(g + 1) * 16];
            if scale.is_nan() {
                dst_group.fill(0);
            } else {
                let pos_f16 = [
                    f32_to_f16_clamped(0.0 * scale),
                    f32_to_f16_clamped(0.5 * scale),
                    f32_to_f16_clamped(1.0 * scale),
                    f32_to_f16_clamped(1.5 * scale),
                    f32_to_f16_clamped(2.0 * scale),
                    f32_to_f16_clamped(3.0 * scale),
                    f32_to_f16_clamped(4.0 * scale),
                    f32_to_f16_clamped(6.0 * scale),
                ];
                let p_base = g * 8;
                for b in 0..8 {
                    let byte = packed_row[p_base + b];
                    let lo = byte & 0x0f;
                    let hi = byte >> 4;
                    dst_group[b * 2] = pos_f16[(lo & 7) as usize] ^ (((lo >> 3) as u16) << 15);
                    dst_group[b * 2 + 1] =
                        pos_f16[(hi & 7) as usize] ^ (((hi >> 3) as u16) << 15);
                }
            }
        }
    }
}

fn dequantize_mxfp8_f16_rows(
    weights: &[u8],
    scales: &[u8],
    lut: &[f32; 256],
    r_start: usize,
    k: usize,
    dst_chunk: &mut [u16],
) {
    let row_s = k / 32;
    let groups = k / 32;
    let chunk_rows = dst_chunk.len() / k;
    for lr in 0..chunk_rows {
        let r = r_start + lr;
        let w_row = &weights[r * k..(r + 1) * k];
        let s_row = &scales[r * row_s..(r + 1) * row_s];
        let dst_row = &mut dst_chunk[lr * k..(lr + 1) * k];
        for g in 0..groups {
            let exp = s_row[g];
            let base = g * 32;
            let dst_group = &mut dst_row[base..base + 32];
            if exp == 255 {
                dst_group.fill(0);
            } else {
                let scale = e8m0_to_f32(exp);
                let w_group = &w_row[base..base + 32];
                for j in 0..32 {
                    dst_group[j] = f32_to_f16_clamped(lut[w_group[j] as usize] * scale);
                }
            }
        }
    }
}

#[inline]
fn write_f32_to_f16_slice(src: &[f32], dst: &mut [u16]) {
    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        *d = f32_to_f16_clamped(v);
    }
}

#[inline]
fn write_f16_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    for (d, &bits) in dst.iter_mut().zip(src.iter()) {
        *d = f16_to_f32(bits);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_ephemeral_mxfp8_proj_reuse(
    runtime: &Arc<CudaRuntime>,
    cublas: &CublasHandle,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    raw_stream: Sm75Stream,
    norm_ptr: *const c_void,
    n: usize,
    weight: &MuseMxfp8Weight,
    weight_dev: &DeviceBuffer,
    bias_dev: &DeviceBuffer,
    out_buf: &DeviceBuffer,
    weight_stage: &mut EphemeralHostStage,
    bias_stage: &mut [u16],
    host_dst: &mut [u16],
) -> Result<()> {
    let w_elems = weight.n * weight.k;
    weight.dequantize_f16_into(weight_stage.as_mut_u16(w_elems))?;
    let out_mut_ptr = out_buf.raw_mut_ptr();
    unsafe {
        runtime.memcpy_h2d_async(
            weight_dev.raw_mut_ptr(),
            weight_stage.as_bytes(w_elems),
            stream,
        )?;
        cublas.gemm_f16_row_major_nt(
            n as i32,
            weight.n as i32,
            weight.k as i32,
            1.0,
            norm_ptr,
            weight_dev.as_ptr(),
            0.0,
            out_mut_ptr,
        )?;
        if let Some(b) = weight.bias.as_deref() {
            write_f32_to_f16_slice(b, &mut bias_stage[..weight.n]);
            runtime.memcpy_h2d_async(
                bias_dev.raw_mut_ptr(),
                u16_as_bytes(&bias_stage[..weight.n]),
                stream,
            )?;
            aot.vit_bias_act_fp16(
                out_mut_ptr,
                bias_dev.as_ptr(),
                n as i64,
                weight.n as i32,
                VIT_ACT_IDENTITY,
                raw_stream,
            )?;
        }
        runtime.memcpy_d2h_async(
            u16_as_mut_bytes(host_dst),
            out_mut_ptr as *const c_void,
            stream,
        )?;
    }
    stream.synchronize()?;
    Ok(())
}

fn upload_f16_vec(
    runtime: &Arc<CudaRuntime>,
    data: &[u16],
    total: &mut usize,
) -> Result<DeviceBuffer> {
    let bytes = u16_as_bytes(data);
    let mut buf = runtime.alloc_device(bytes.len())?;
    buf.copy_from_host(bytes)?;
    *total += buf.len();
    Ok(buf)
}

fn upload_opt_f32_as_f16(
    runtime: &Arc<CudaRuntime>,
    data: Option<&[f32]>,
    total: &mut usize,
) -> Result<Option<DeviceBuffer>> {
    match data {
        Some(slice) => Ok(Some(upload_f16_vec(runtime, &f32_slice_to_f16(slice), total)?)),
        None => Ok(None),
    }
}

fn upload_muse_resident_weights(
    runtime: &Arc<CudaRuntime>,
    device_id: i32,
    w: &MuseVisionHostWeights,
) -> Result<MuseResidentGpuWeights> {
    runtime.set_device(device_id)?;
    let mut total_bytes = 0usize;
    let patch_embed = upload_f16_vec(runtime, &w.patch_embed_weight.to_f16_vec(), &mut total_bytes)?;
    let ln_pre_weight = upload_f16_vec(runtime, &f32_slice_to_f16(&w.ln_pre_weight), &mut total_bytes)?;
    let ln_pre_bias = upload_f16_vec(runtime, &f32_slice_to_f16(&w.ln_pre_bias), &mut total_bytes)?;
    let ln_post_weight = upload_f16_vec(runtime, &f32_slice_to_f16(&w.ln_post_weight), &mut total_bytes)?;
    let ln_post_bias = upload_f16_vec(runtime, &f32_slice_to_f16(&w.ln_post_bias), &mut total_bytes)?;
    let mut layers = Vec::with_capacity(w.layers.len());
    for lw in &w.layers {
        layers.push(MuseResidentLayerGpu {
            norm1_weight: upload_f16_vec(runtime, &f32_slice_to_f16(&lw.norm1_weight), &mut total_bytes)?,
            norm1_bias: upload_f16_vec(runtime, &f32_slice_to_f16(&lw.norm1_bias), &mut total_bytes)?,
            q_proj: upload_f16_vec(runtime, &lw.q_proj.dequantize_f16()?, &mut total_bytes)?,
            q_bias: upload_opt_f32_as_f16(runtime, lw.q_proj.bias.as_deref(), &mut total_bytes)?,
            k_proj: upload_f16_vec(runtime, &lw.k_proj.dequantize_f16()?, &mut total_bytes)?,
            k_bias: upload_opt_f32_as_f16(runtime, lw.k_proj.bias.as_deref(), &mut total_bytes)?,
            v_proj: upload_f16_vec(runtime, &lw.v_proj.dequantize_f16()?, &mut total_bytes)?,
            v_bias: upload_opt_f32_as_f16(runtime, lw.v_proj.bias.as_deref(), &mut total_bytes)?,
            o_proj: upload_f16_vec(runtime, &lw.o_proj.dequantize_f16()?, &mut total_bytes)?,
            o_bias: upload_opt_f32_as_f16(runtime, lw.o_proj.bias.as_deref(), &mut total_bytes)?,
            norm2_weight: upload_f16_vec(runtime, &f32_slice_to_f16(&lw.norm2_weight), &mut total_bytes)?,
            norm2_bias: upload_f16_vec(runtime, &f32_slice_to_f16(&lw.norm2_bias), &mut total_bytes)?,
            mlp_fc1: upload_f16_vec(runtime, &lw.mlp_fc1.dequantize_f16()?, &mut total_bytes)?,
            mlp_fc1_bias: upload_opt_f32_as_f16(runtime, lw.mlp_fc1.bias.as_deref(), &mut total_bytes)?,
            mlp_fc2: upload_f16_vec(runtime, &lw.mlp_fc2.dequantize_f16()?, &mut total_bytes)?,
            mlp_fc2_bias: upload_opt_f32_as_f16(runtime, lw.mlp_fc2.bias.as_deref(), &mut total_bytes)?,
        });
    }
    let adapter_fc1 = upload_f16_vec(runtime, &w.adapter_fc1.to_f16_vec(), &mut total_bytes)?;
    let adapter_fc2 = upload_f16_vec(runtime, &w.adapter_fc2.to_f16_vec(), &mut total_bytes)?;
    let vision_projection =
        upload_f16_vec(runtime, &w.vision_projection.to_f16_vec(), &mut total_bytes)?;

    Ok(MuseResidentGpuWeights {
        patch_embed,
        ln_pre_weight,
        ln_pre_bias,
        ln_post_weight,
        ln_post_bias,
        layers,
        adapter_fc1,
        adapter_fc2,
        vision_projection,
        total_bytes,
    })
}

fn layer_norm_f32(
    x: &[f32],
    rows: usize,
    width: usize,
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * width];
    let inv_w = 1.0f32 / (width as f32);
    for r in 0..rows {
        let row_in = &x[r * width..(r + 1) * width];
        let row_out = &mut out[r * width..(r + 1) * width];
        let mean: f32 = row_in.iter().copied().sum::<f32>() * inv_w;
        let var: f32 = row_in
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            * inv_w;
        let rstd = (var + eps).sqrt().recip();
        for d in 0..width {
            row_out[d] = (row_in[d] - mean) * rstd * gamma[d] + beta[d];
        }
    }
    out
}

fn linear_dense_f32(x: &[f32], m: usize, w: &MuseDenseWeight) -> Result<Vec<f32>> {
    let (n, k) = w.shape();
    let mut row_w = vec![0.0f32; k];
    let mut out = vec![0.0f32; m * n];
    for col in 0..n {
        w.decode_row_f32(col, &mut row_w);
        for r in 0..m {
            let xr = &x[r * k..(r + 1) * k];
            let mut acc = 0.0f32;
            for j in 0..k {
                acc += xr[j] * row_w[j];
            }
            out[r * n + col] = acc;
        }
    }
    Ok(out)
}

fn linear_nvfp4_f32(
    x: &[f32],
    m: usize,
    w: &MuseNvfp4Weight,
    row_scratch: &mut [f32],
) -> Result<Vec<f32>> {
    let k = w.k;
    let n = w.n;
    let row_w = &mut row_scratch[..k];
    let mut out = vec![0.0f32; m * n];
    for col in 0..n {
        w.decode_row_f32(col, row_w)?;
        let bias = w.bias.as_ref().map_or(0.0f32, |b| b[col]);
        for r in 0..m {
            let xr = &x[r * k..(r + 1) * k];
            let mut acc = bias;
            for j in 0..k {
                acc += xr[j] * row_w[j];
            }
            out[r * n + col] = acc;
        }
    }
    Ok(out)
}

fn linear_mxfp8_f32(
    x: &[f32],
    m: usize,
    w: &MuseMxfp8Weight,
    row_scratch: &mut [f32],
) -> Result<Vec<f32>> {
    let k = w.k;
    let n = w.n;
    let row_w = &mut row_scratch[..k];
    let mut out = vec![0.0f32; m * n];
    for col in 0..n {
        w.decode_row_f32(col, row_w)?;
        let bias = w.bias.as_ref().map_or(0.0f32, |b| b[col]);
        for r in 0..m {
            let xr = &x[r * k..(r + 1) * k];
            let mut acc = bias;
            for j in 0..k {
                acc += xr[j] * row_w[j];
            }
            out[r * n + col] = acc;
        }
    }
    Ok(out)
}

fn f32_slice_to_f16(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| f32_to_f16_clamped(v)).collect()
}

fn check_eq(name: &str, actual: usize, expected: usize) -> Result<()> {
    if actual != expected {
        return Err(Sm75Error::InvalidConfig(format!(
            "MuseVisionHostWeights {name} len={actual}, expected={expected}"
        )));
    }
    Ok(())
}

#[inline]
fn u16_as_bytes(slice: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

#[inline]
fn u16_as_mut_bytes(slice: &mut [u16]) -> &mut [u8] {
    unsafe {
        std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(slice))
    }
}

fn extract_json_object_for_key<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let pos = json.find(&needle)?;
    let rest = &json[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('{') {
        return None;
    }
    let bytes = after.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&after[..=i]);
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_json_value_after_key<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let mut search_from = 0usize;
    while let Some(rel) = json[search_from..].find(&needle) {
        let after_key = search_from + rel + needle.len();
        let rest = json[after_key..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            return Some(after_colon.trim_start());
        }
        search_from = after_key;
    }
    None
}

fn parse_json_usize_in_obj(json: &str, key: &str) -> Option<usize> {
    let val = parse_json_value_after_key(json, key)?;
    let end = val.bytes().take_while(|b| b.is_ascii_digit()).count();
    if end == 0 {
        return None;
    }
    val[..end].parse::<usize>().ok()
}

fn parse_json_f64_in_obj(json: &str, key: &str) -> Option<f64> {
    let val = parse_json_value_after_key(json, key)?;
    let end = val
        .bytes()
        .take_while(|b| matches!(b, b'0'..=b'9' | b'.' | b'-' | b'+' | b'e' | b'E'))
        .count();
    if end == 0 {
        return None;
    }
    val[..end].parse::<f64>().ok()
}

fn parse_json_f32_in_obj(json: &str, key: &str) -> Option<f32> {
    parse_json_f64_in_obj(json, key).map(|v| v as f32)
}

fn parse_json_bool_in_obj(json: &str, key: &str) -> Option<bool> {
    let val = parse_json_value_after_key(json, key)?;
    if val.starts_with("true") {
        Some(true)
    } else if val.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn parse_json_string_array_in_obj(json: &str, key: &str) -> Result<Option<Vec<String>>> {
    let Some(val) = parse_json_value_after_key(json, key) else {
        return Ok(None);
    };
    if val.starts_with("null") {
        return Ok(None);
    }
    let Some(inner) = val.strip_prefix('[') else {
        return Err(Sm75Error::InvalidConfig(format!(
            "vision_config.{key} expected JSON array"
        )));
    };
    let close = inner.find(']').ok_or_else(|| {
        Sm75Error::InvalidConfig(format!("vision_config.{key} unterminated JSON array"))
    })?;
    let body = inner[..close].trim();
    if body.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let mut items = Vec::new();
    for raw in body.split(',') {
        let trimmed = raw.trim();
        let unquoted = trimmed
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .ok_or_else(|| {
                Sm75Error::InvalidConfig(format!(
                    "vision_config.{key} expected quoted string entry, got '{trimmed}'"
                ))
            })?;
        items.push(unquoted.to_string());
    }
    Ok(Some(items))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::from_rgb_bytes;
    use crate::preprocess::{estimate_muse_image_tokens, preprocess_muse_image, MUSE_PATCH_WIDTH};
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

    #[test]
    fn muse_ij_pos_encoding_interpolation_boundaries_and_transposed_coords() {
        // Side=4 toy table where entry (r, c) holds [r * 10 + c, r, c, 1.0].
        let side = 4usize;
        let width = 4usize;
        let mut table = vec![0.0f32; side * side * width];
        for r in 0..side {
            for c in 0..side {
                let off = (r * side + c) * width;
                table[off] = (r * 10 + c) as f32;
                table[off + 1] = r as f32;
                table[off + 2] = c as f32;
                table[off + 3] = 1.0;
            }
        }

        // Exact hit when h == w == side: index=6 -> r_t=6/4=1, c_t=6%4=2 -> y=1.0, x=2.0.
        let mut out = vec![0.0f32; width];
        muse_ij_pos_embed_interpolate_row(&table, side, width, 6, 4, 4, &mut out).unwrap();
        assert!((out[0] - 12.0).abs() < 1e-6);
        assert!((out[1] - 1.0).abs() < 1e-6);
        assert!((out[2] - 2.0).abs() < 1e-6);
        assert!((out[3] - 1.0).abs() < 1e-6);

        // Transposed non-square check (h=2, w=4, index=3):
        // y = (3 / 2 + 0.5) * 4 / 4 - 0.5 = 1.0 (NOT 3 / 4 = 0)
        // x = (3 % 2 + 0.5) * 4 / 2 - 0.5 = 2.5 -> midpoint between c=2 and c=3
        muse_ij_pos_embed_interpolate_row(&table, side, width, 3, 2, 4, &mut out).unwrap();
        assert!((out[0] - 12.5).abs() < 1e-6);
        assert!((out[1] - 1.0).abs() < 1e-6);
        assert!((out[2] - 2.5).abs() < 1e-6);
        assert!((out[3] - 1.0).abs() < 1e-6);

        // Out-of-bounds zero padding check (h=8, w=8, side=4, index=0):
        // y = 0.5 * 4 / 8 - 0.5 = -0.25, x = -0.25 -> top=-1, left=-1; only (0,0) valid
        // weight = (1 - 0.25) * (1 - 0.25) = 0.5625 (zero-padded outside table!)
        muse_ij_pos_embed_interpolate_row(&table, side, width, 0, 8, 8, &mut out).unwrap();
        assert!((out[3] - 0.5625).abs() < 1e-6);
        assert!((out[0] - 0.0).abs() < 1e-6);

        // Lower-right corner out-of-bounds zero padding (index=63: 63/8=7, 63%8=7):
        // y = 7.5 * 4 / 8 - 0.5 = 3.25, x = 3.25 -> only (3,3) valid with weight 0.75 * 0.75
        muse_ij_pos_embed_interpolate_row(&table, side, width, 63, 8, 8, &mut out).unwrap();
        assert!((out[0] - 33.0 * 0.5625).abs() < 1e-5);
        assert!((out[3] - 0.5625).abs() < 1e-6);
    }

    #[test]
    fn muse_2x2_channel_first_fold_matches_fastllm_index_formula() {
        // 4x4 patch grid with window_side=2 (4 windows of 2x2), width=3 channels.
        let h = 4usize;
        let w = 4usize;
        let width = 3usize;
        let layout = build_muse_window_layout(h, w, 2).unwrap();
        assert_eq!(layout.windows.len(), 4);
        assert_eq!(layout.xs[0], 1.0);
        assert_eq!(layout.ys[0], 1.0);

        // Store unique value (r * 100 + c * 10 + j) at packed row layout.order[r*w + c].
        let mut post = vec![0.0f32; h * w * width];
        for r in 0..h {
            for c in 0..w {
                let row = layout.order[r * w + c];
                for j in 0..width {
                    post[row * width + j] = (r * 100 + c * 10 + j) as f32;
                }
            }
        }

        let merged = fold_2x2_channel_first_f32(&post, &layout.order, h, w, width).unwrap();
        assert_eq!(merged.len(), 4 * (width * 4));
        // Token 3 is bottom-right 2x2 block: (r=2..4, c=2..4).
        // Channel-first layout for j=2: [TL(2,2,2), TR(2,3,2), BL(3,2,2), BR(3,3,2)].
        let tok3 = &merged[3 * 12..4 * 12];
        assert_eq!(tok3[0..4], [220.0, 230.0, 320.0, 330.0]);
        assert_eq!(tok3[4..8], [221.0, 231.0, 321.0, 331.0]);
        assert_eq!(tok3[8..12], [222.0, 232.0, 322.0, 332.0]);
    }

    #[test]
    fn muse_nvfp4_and_mxfp8_e8m0_dequantization_accuracy() {
        // 1. NVFP4 row of k=16:
        //    byte 0: low=0x2 (+1.0), high=0x7 (+6.0)
        //    byte 1: low=0xF (-6.0), high=0x1 (+0.5)
        //    remaining bytes: 0x3 (+1.5), 0xB (-1.5)
        let mut packed = [0xB3u8; 8];
        packed[0] = 0x72;
        packed[1] = 0x1F;
        // FP8 E4M3FN scale = 0x3C => 1.5; weight_scale_2 = 0.25 => effective scale = 0.375.
        let mut out_nvfp4 = vec![0.0f32; 16];
        dequantize_nvfp4_row(&packed, &[0x3Cu8], 0.25, &mut out_nvfp4).unwrap();
        assert!((out_nvfp4[0] - 0.375).abs() < 1e-6);
        assert!((out_nvfp4[1] - 2.25).abs() < 1e-6);
        assert!((out_nvfp4[2] - (-2.25)).abs() < 1e-6);
        assert!((out_nvfp4[3] - 0.1875).abs() < 1e-6);
        assert!((out_nvfp4[4] - 0.5625).abs() < 1e-6);
        assert!((out_nvfp4[5] - (-0.5625)).abs() < 1e-6);

        // 2. MXFP8 (E4M3FN weights + E8M0 scale per 32 elements):
        //    0x38 => 1.0, 0x7E => 448.0, 0xFE => -448.0, 0x01 => 2^-9
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(125), 0.25);
        assert!((e8m0_to_f32(0) - 2.0f32.powi(-127)).abs() == 0.0);
        assert!(e8m0_to_f32(255).is_nan());

        let mut w_e4m3 = vec![0x38u8; 64];
        w_e4m3[0] = 0x7E; // +448.0
        w_e4m3[1] = 0xFE; // -448.0
        w_e4m3[32] = 0x01; // 1/512
        // group 0 scale = 2^(125-127) = 0.25; group 1 scale = 2^(129-127) = 4.0
        let mut out_mxfp8 = vec![0.0f32; 64];
        dequantize_mxfp8_row(&w_e4m3, &[125u8, 129u8], &mut out_mxfp8).unwrap();
        assert!((out_mxfp8[0] - 112.0).abs() < 1e-5);
        assert!((out_mxfp8[1] - (-112.0)).abs() < 1e-5);
        assert!((out_mxfp8[2] - 0.25).abs() < 1e-6);
        assert!((out_mxfp8[32] - (4.0 / 512.0)).abs() < 1e-6);
        assert!((out_mxfp8[33] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn muse_ephemeral_mode_holds_zero_gpu_vram_and_encodes_without_flashinfer() {
        assert_eq!(parse_muse_vision_mode(None), MuseVisionMode::Ephemeral);
        assert_eq!(parse_muse_vision_mode(Some("ephemeral")), MuseVisionMode::Ephemeral);
        assert_eq!(parse_muse_vision_mode(Some("resident")), MuseVisionMode::Resident);
        assert_eq!(parse_muse_vision_mode(Some("0")), MuseVisionMode::Disabled);
        assert_eq!(parse_muse_vision_mode(Some("off")), MuseVisionMode::Disabled);

        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let (free_before, _) = rt.mem_get_info(0).unwrap();

        // Compact toy Muse config with head_dim = 96 (16 * 96 = 1536? Use 4 * 96 = 384? No, use 1 * 96 = 96!)
        // Validates head_dim = 96 runs cleanly without touching flashinfer {64,72,128,256}.
        let tiny_cfg = MuseVisionConfig {
            num_layers: 2,
            hidden_size: 96,
            intermediate_size: 128,
            num_heads: 1,
            layer_norm_eps: 1e-5,
            pos_emb_height: 2,
            pos_emb_width: 2,
            rope_theta: 10_000.0,
            use_ij_pos_encoding: true,
            patch_size: 14,
            merge_size: 2,
            temporal_patch_size: 2,
            max_image_tokens: 4096,
            adapter_hidden_size: 32,
            out_hidden_size: 48,
            layer_is_window: vec![true, false],
        };
        let pw = tiny_cfg.patch_width();
        let h = tiny_cfg.hidden_size;
        let inter = tiny_cfg.intermediate_size;
        let make_mxfp8 = |n: usize, k: usize| MuseMxfp8Weight {
            weight_e4m3: vec![0x38u8; n * k],
            scales_e8m0: vec![120u8; n * (k / 32)], // 2^-7
            bias: Some(vec![0.0f32; n]),
            n,
            k,
        };
        let layer = MuseVisionLayerWeights {
            norm1_weight: vec![1.0f32; h],
            norm1_bias: vec![0.0f32; h],
            q_proj: make_mxfp8(h, h),
            k_proj: make_mxfp8(h, h),
            v_proj: make_mxfp8(h, h),
            o_proj: make_mxfp8(h, h),
            norm2_weight: vec![1.0f32; h],
            norm2_bias: vec![0.0f32; h],
            mlp_fc1: MuseNvfp4Weight {
                packed: vec![0x22u8; inter * (h / 2)],
                scales_e4m3: vec![0x38u8; inter * (h / 16)],
                weight_scale_2: 1.0 / 64.0,
                bias: Some(vec![0.0f32; inter]),
                n: inter,
                k: h,
            },
            mlp_fc2: make_mxfp8(h, inter),
        };
        let host_weights = Arc::new(MuseVisionHostWeights {
            patch_embed_weight: MuseDenseWeight::Bf16 {
                data: vec![f32_to_bf16_rne(0.01); h * pw],
                n: h,
                k: pw,
            },
            pos_table: vec![0.02f32; 4 * h],
            ln_pre_weight: vec![1.0f32; h],
            ln_pre_bias: vec![0.0f32; h],
            ln_post_weight: vec![1.0f32; h],
            ln_post_bias: vec![0.0f32; h],
            layers: vec![layer.clone(), layer],
            adapter_fc1: MuseDenseWeight::Bf16 {
                data: vec![f32_to_bf16_rne(0.01); 32 * (4 * h)],
                n: 32,
                k: 4 * h,
            },
            adapter_fc2: MuseDenseWeight::Bf16 {
                data: vec![f32_to_bf16_rne(0.01); 32 * 32],
                n: 32,
                k: 32,
            },
            vision_projection: MuseDenseWeight::Bf16 {
                data: vec![f32_to_bf16_rne(0.02); 48 * 32],
                n: 48,
                k: 32,
            },
        });

        let eph = MuseVisionTransformer::new(tiny_cfg.clone(), MuseVisionMode::Ephemeral)
            .unwrap()
            .with_gpu_runtime(Arc::clone(&rt), None, 0)
            .unwrap()
            .with_host_weights(Arc::clone(&host_weights))
            .unwrap();
        assert_eq!(eph.resident_gpu_bytes(), 0);
        assert_eq!(eph.ephemeral_active_gpu_bytes(), 0);
        assert!(eph.host_weight_bytes() > 0);
        let (free_after_init, _) = rt.mem_get_info(0).unwrap();
        assert_eq!(free_after_init, free_before);

        // Verify preprocess_muse_image normalization (255 -> +1.0, 0 -> -1.0) & raster shape.
        let mut rgb = Vec::with_capacity(56 * 56 * 3);
        for px in 0..(56 * 56) {
            if px % 2 == 0 {
                rgb.extend_from_slice(&[255, 0, 255]);
            } else {
                rgb.extend_from_slice(&[0, 255, 0]);
            }
        }
        let img = from_rgb_bytes(56, 56, rgb).unwrap();
        let (est_grid, est_tok) = estimate_muse_image_tokens(56, 56, 4096).unwrap();
        assert_eq!(est_grid, [1, 4, 4]);
        assert_eq!(est_tok, 4);
        let pre = preprocess_muse_image(&img, 4096).unwrap();
        assert_eq!(pre.patch_dim, MUSE_PATCH_WIDTH);
        assert_eq!(pre.num_patches(), 16);
        // Layout is [T=2, C=3, ph=14, pw=14] -> [R0, G0, B0, R1, G1, B1].
        assert!((pre.patches_f32[0] - 1.0).abs() < 1e-6); // R0(0,0)
        assert!((pre.patches_f32[1] - (-1.0)).abs() < 1e-6); // R0(0,1)
        assert!((pre.patches_f32[196] - (-1.0)).abs() < 1e-6); // G0(0,0)
        assert!((pre.patches_f32[392] - 1.0).abs() < 1e-6); // B0(0,0)
        assert!((pre.patches_f32[588] - 1.0).abs() < 1e-6); // R1(0,0)
        assert!((pre.patches_f32[784] - (-1.0)).abs() < 1e-6); // G1(0,0)
        assert!((pre.patches_f32[980] - 1.0).abs() < 1e-6); // B1(0,0)

        let batch = eph.encode_images(&[img]).unwrap();
        assert_eq!(batch.num_images, 1);
        assert_eq!(batch.tokens_per_image, vec![4]);
        assert_eq!(batch.grid_thw, vec![[1, 4, 4]]);
        assert_eq!(batch.patch_embeds_f16.len(), 4 * 48);
        assert!(batch.deepstack_embeds.is_empty());
        assert!(batch.patch_embeds_f16.iter().all(|&b| f16_to_f32(b).is_finite()));
        assert_eq!(eph.resident_gpu_bytes(), 0);
        assert_eq!(eph.ephemeral_active_gpu_bytes(), 0);

        // Resident mode allocates GPU bytes, and release_gpu_weights frees back to 0.
        let mut res = MuseVisionTransformer::new(tiny_cfg, MuseVisionMode::Resident)
            .unwrap()
            .with_gpu_runtime(Arc::clone(&rt), None, 0)
            .unwrap()
            .with_host_weights(host_weights)
            .unwrap();
        assert!(res.resident_gpu_bytes() > 0);
        res.release_gpu_weights();
        assert_eq!(res.resident_gpu_bytes(), 0);

        // Disabled mode rejects encode cleanly and holds 0 VRAM.
        let dis = MuseVisionTransformer::muse_glimmer_default(MuseVisionMode::Disabled).unwrap();
        assert_eq!(dis.resident_gpu_bytes(), 0);
        assert!(!dis.is_enabled());
        assert!(matches!(
            dis.encode_images(&[]),
            Err(Sm75Error::Vision(_))
        ));

        // Verify default Muse-Glimmer-1.5 geometry & key count.
        let def_cfg = MuseVisionConfig::muse_glimmer_1_5_default();
        assert_eq!(def_cfg.num_layers, 50);
        assert_eq!(def_cfg.head_dim(), 96);
        assert_eq!(def_cfg.patch_width(), 1176);
        assert_eq!(def_cfg.merged_dim(), 6144);
        assert_eq!(def_cfg.out_hidden_size, 6656);
        assert!(def_cfg.layer_is_window[48]);
        assert!(!def_cfg.layer_is_window[49]);
        assert!(!def_cfg.layer_is_window[3]);
        assert!(def_cfg.layer_is_window[0]);
        assert_eq!(MuseVisionWeightKeys::all_required_keys(&def_cfg).len(), 9 + 50 * 23);

        // Verify config.json parsing uses text_config.hidden_size=6656 (not top-level 6144).
        let mini_json = r#"{
            "out_hidden_size": 6144,
            "projector_hidden_size": 4096,
            "text_config": { "hidden_size": 6656 },
            "vision_config": {
                "hidden_size": 1536,
                "intermediate_size": 8960,
                "layer_norm_eps": 1e-05,
                "layer_types": ["window_attention", "full_attention"],
                "num_attention_heads": 16,
                "num_hidden_layers": 2,
                "patch_size": 14,
                "merge_size": 2,
                "patch_temporal": 2,
                "pos_emb_height": 32,
                "pos_emb_width": 32,
                "rope_parameters": { "rope_theta": 10000.0 },
                "use_ij_pos_encoding": true
            }
        }"#;
        let parsed = MuseVisionConfig::from_config_json(mini_json).unwrap();
        assert_eq!(parsed.out_hidden_size, 6656);
        assert_eq!(parsed.adapter_hidden_size, 4096);
        assert_eq!(parsed.num_layers, 2);
        assert_eq!(parsed.layer_is_window, vec![true, false]);
    }

    #[test]
    fn muse_parallel_dequant_and_attention_match_scalar_reference() {
        // 1. NVFP4 parallel dequantization (>= 65_536 elements) matches reference bit-for-bit.
        let n = 512usize;
        let k = 128usize; // 65_536 elems
        let packed: Vec<u8> = (0..(n * (k / 2)))
            .map(|i| (((i * 37) & 0x0f) | (((i * 13 + 7) & 0x0f) << 4)) as u8)
            .collect();
        let scales_e4m3: Vec<u8> = (0..(n * (k / 16)))
            .map(|i| match i % 5 {
                0 => 0x38, // 1.0
                1 => 0x3C, // 1.5
                2 => 0x20, // 0.125
                3 => 0x7F, // NaN -> 0
                _ => 0xB8, // -1.0 (verify sign preservation)
            })
            .collect();
        let nvfp4 = MuseNvfp4Weight {
            packed,
            scales_e4m3,
            weight_scale_2: 0.25,
            bias: None,
            n,
            k,
        };
        let ref_nvfp4: Vec<u16> = nvfp4
            .dequantize_f32()
            .unwrap()
            .into_iter()
            .map(f32_to_f16_clamped)
            .collect();
        let mut par_nvfp4 = vec![0u16; n * k];
        nvfp4.dequantize_f16_into(&mut par_nvfp4).unwrap();
        assert_eq!(par_nvfp4, ref_nvfp4);

        // 2. MXFP8 parallel dequantization (>= 65_536 elements) matches reference bit-for-bit.
        let weight_e4m3: Vec<u8> = (0..(n * k))
            .map(|i| {
                let b = (i * 53) as u8;
                if b == 0x7F { 0x7E } else { b }
            })
            .collect();
        let scales_e8m0: Vec<u8> = (0..(n * (k / 32)))
            .map(|i| match i % 6 {
                0 => 127, // 1.0
                1 => 125, // 0.25
                2 => 129, // 4.0
                3 => 255, // NaN -> 0
                4 => 0,   // 2^-127
                _ => 120, // 2^-7
            })
            .collect();
        let mxfp8 = MuseMxfp8Weight {
            weight_e4m3,
            scales_e8m0,
            bias: None,
            n,
            k,
        };
        let ref_mxfp8: Vec<u16> = mxfp8
            .dequantize_f32()
            .unwrap()
            .into_iter()
            .map(f32_to_f16_clamped)
            .collect();
        let mut par_mxfp8 = vec![0u16; n * k];
        mxfp8.dequantize_f16_into(&mut par_mxfp8).unwrap();
        assert_eq!(par_mxfp8, ref_mxfp8);

        // 3. Dense BF16 parallel conversion (>= 65_536 elements).
        let dense = MuseDenseWeight::Bf16 {
            data: (0..(n * k))
                .map(|i| f32_to_bf16_rne(((i % 251) as f32 - 125.0) * 0.03125))
                .collect(),
            n,
            k,
        };
        let ref_dense: Vec<u16> = match &dense {
            MuseDenseWeight::Bf16 { data, .. } => data
                .iter()
                .map(|&b| f32_to_f16_clamped(bf16_to_f32(b)))
                .collect(),
            MuseDenseWeight::F32 { .. } => unreachable!(),
        };
        let mut par_dense = vec![0u16; n * k];
        dense.to_f16_into(&mut par_dense).unwrap();
        assert_eq!(par_dense, ref_dense);

        // 4. Parallel multi-head attention (n=64, num_heads=4, head_dim=96) matches scalar path.
        let an = 64usize;
        let heads = 4usize;
        let hd = 96usize;
        let width = heads * hd;
        let q: Vec<f32> = (0..(an * width))
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let k_in: Vec<f32> = (0..(an * width))
            .map(|i| ((i % 31) as f32 - 15.0) * 0.04)
            .collect();
        let v: Vec<f32> = (0..(an * width))
            .map(|i| ((i % 23) as f32 - 11.0) * 0.06)
            .collect();
        let xs: Vec<f32> = (0..an).map(|i| ((i % 8) + 1) as f32).collect();
        let ys: Vec<f32> = (0..an).map(|i| ((i / 8) + 1) as f32).collect();
        let angles = build_muse_rope_2d_cos_sin(&xs, &ys, hd, MUSE_VISION_ROPE_THETA).unwrap();
        let par_out = muse_bidirectional_attention_qkv_f32(
            &q,
            &k_in,
            &v,
            &xs,
            &ys,
            heads,
            hd,
            MUSE_VISION_ROPE_THETA,
        )
        .unwrap();
        let mut ref_q = vec![0.0f32; an * width];
        let mut ref_k = vec![0.0f32; an * width];
        let mut ref_v = vec![0.0f32; an * width];
        let mut ref_h = vec![0.0f32; an * width];
        run_head_attention_chunk_f32(
            &q,
            &k_in,
            &v,
            &angles,
            an,
            width,
            hd,
            0,
            1.0f32 / (hd as f32).sqrt(),
            &mut ref_q,
            &mut ref_k,
            &mut ref_v,
            &mut ref_h,
        );
        for i in 0..an {
            for h in 0..heads {
                let src = h * an * hd + i * hd;
                let dst = i * width + h * hd;
                for d in 0..hd {
                    assert!(
                        (par_out[dst + d] - ref_h[src + d]).abs() < 1e-6,
                        "mismatch at tok={i} head={h} d={d}"
                    );
                }
            }
        }
    }

    #[test]
    fn muse_ephemeral_vram_estimate_fits_tight_t10_budget() {
        let cfg = MuseVisionConfig::muse_glimmer_1_5_default();
        let req_224 = estimate_muse_ephemeral_vram_bytes(&cfg, 256);
        let req_1024 = estimate_muse_ephemeral_vram_bytes(&cfg, 4096);
        assert!(req_224 > MUSE_EPHEMERAL_SAFETY_MARGIN_BYTES);
        assert!(
            req_224 < 256 * 1024 * 1024,
            "224x224 ephemeral VRAM estimate {req_224} must be < 256 MiB"
        );
        assert!(
            req_1024 < 384 * 1024 * 1024,
            "1024x1024 (n=4096) ephemeral VRAM estimate {req_1024} must be < 384 MiB"
        );
        assert!(req_1024 > req_224);
        assert!(is_cuda_oom(&Sm75Error::Cuda {
            code: 2,
            msg: "cudaMalloc failed".to_string(),
        }));
        assert!(is_cuda_oom(&Sm75Error::Cuda {
            code: -1,
            msg: "device Out of Memory".to_string(),
        }));
        assert!(!is_cuda_oom(&Sm75Error::Vision("unrelated".to_string())));

        // Verify mock encode completes with 0 active ephemeral GPU bytes.
        let vit = MuseVisionTransformer::muse_glimmer_default(MuseVisionMode::Ephemeral).unwrap();
        let rgb = vec![128u8; 56 * 56 * 3];
        let img = from_rgb_bytes(56, 56, rgb).unwrap();
        let batch = vit.encode_images(&[img]).unwrap();
        assert_eq!(batch.num_images, 1);
        assert_eq!(vit.resident_gpu_bytes(), 0);
        assert_eq!(vit.ephemeral_active_gpu_bytes(), 0);
    }

    #[test]
    fn muse_vision_embed_cache_hit_skips_encode_and_isolates_qwen_key() {
        let mut tiny_cfg = MuseVisionConfig::muse_glimmer_1_5_default();
        tiny_cfg.num_layers = 1;
        tiny_cfg.hidden_size = 32;
        tiny_cfg.intermediate_size = 64;
        tiny_cfg.num_heads = 2;
        tiny_cfg.pos_emb_height = 2;
        tiny_cfg.pos_emb_width = 2;
        tiny_cfg.adapter_hidden_size = 16;
        tiny_cfg.out_hidden_size = 24;
        tiny_cfg.layer_is_window = vec![false];

        let h = tiny_cfg.hidden_size;
        let inter = tiny_cfg.intermediate_size;
        let pw = tiny_cfg.patch_width();
        let make_mxfp8 = |n: usize, k: usize| MuseMxfp8Weight {
            weight_e4m3: vec![0x38u8; n * k],
            scales_e8m0: vec![124u8; n * (k / 32)],
            bias: Some(vec![0.01f32; n]),
            n,
            k,
        };
        let layer = MuseVisionLayerWeights {
            norm1_weight: vec![1.0f32; h],
            norm1_bias: vec![0.0f32; h],
            q_proj: make_mxfp8(h, h),
            k_proj: make_mxfp8(h, h),
            v_proj: make_mxfp8(h, h),
            o_proj: make_mxfp8(h, h),
            norm2_weight: vec![1.0f32; h],
            norm2_bias: vec![0.0f32; h],
            mlp_fc1: MuseNvfp4Weight {
                packed: vec![0x22u8; inter * (h / 2)],
                scales_e4m3: vec![0x38u8; inter * (h / 16)],
                weight_scale_2: 0.125,
                bias: Some(vec![0.02f32; inter]),
                n: inter,
                k: h,
            },
            mlp_fc2: make_mxfp8(h, inter),
        };
        let host_weights = Arc::new(MuseVisionHostWeights {
            patch_embed_weight: MuseDenseWeight::Bf16 {
                data: vec![f32_to_bf16_rne(0.01); h * pw],
                n: h,
                k: pw,
            },
            pos_table: vec![0.02f32; 4 * h],
            ln_pre_weight: vec![1.0f32; h],
            ln_pre_bias: vec![0.0f32; h],
            ln_post_weight: vec![1.0f32; h],
            ln_post_bias: vec![0.0f32; h],
            layers: vec![layer],
            adapter_fc1: MuseDenseWeight::Bf16 {
                data: vec![f32_to_bf16_rne(0.01); 16 * (4 * h)],
                n: 16,
                k: 4 * h,
            },
            adapter_fc2: MuseDenseWeight::Bf16 {
                data: vec![f32_to_bf16_rne(0.01); 16 * 16],
                n: 16,
                k: 16,
            },
            vision_projection: MuseDenseWeight::Bf16 {
                data: vec![f32_to_bf16_rne(0.02); 24 * 16],
                n: 24,
                k: 16,
            },
        });

        let cache = Arc::new(VisionEmbedCache::new(1024 * 1024));
        let muse = MuseVisionTransformer::new(tiny_cfg.clone(), MuseVisionMode::Ephemeral)
            .unwrap()
            .with_host_weights(host_weights)
            .unwrap()
            .with_embed_cache(Arc::clone(&cache));
        assert!(muse.embed_cache().is_some());
        assert!(muse.model_tag().starts_with("muse_vit:"));

        let mut rgb = Vec::with_capacity(56 * 56 * 3);
        for px in 0..(56 * 56) {
            rgb.extend_from_slice(&[(px % 251) as u8, ((px * 3) % 251) as u8, ((px * 7) % 251) as u8]);
        }
        let img = from_rgb_bytes(56, 56, rgb).unwrap();

        // First call misses cache and runs ephemeral ViT-G/14 encode.
        let b1 = muse.encode_images_with_cache(&[img.clone()], &cache).unwrap();
        assert_eq!(cache.stats().misses, 1);
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(muse.resident_gpu_bytes(), 0);
        assert_eq!(muse.ephemeral_active_gpu_bytes(), 0);

        // Qwen-style key with identical image_sha256 MUST NOT collide with Muse entry.
        let qwen_key = VisionEmbedKey::new(
            b1.mm_block_hashes[0],
            compute_muse_geom_digest(&tiny_cfg),
            "qwen3_vit:d27_h1152_o2048_g48x48:mock",
        );
        assert!(cache.get(&qwen_key).is_none());

        // Second encoder with identical model_tag and NO host weights (mock path) proves cache hit
        // skips ViT execution completely and returns the exact real-weight embeddings from b1.
        let tag = muse.model_tag();
        let no_weights = MuseVisionTransformer::new(tiny_cfg, MuseVisionMode::Ephemeral)
            .unwrap()
            .with_model_tag(tag);
        let b_hit = no_weights
            .encode_images_with_cache(&[img.clone()], &cache)
            .unwrap();
        assert_eq!(b_hit.patch_embeds_f16, b1.patch_embeds_f16);
        assert_eq!(b_hit.grid_thw, b1.grid_thw);
        assert_eq!(b_hit.tokens_per_image, b1.tokens_per_image);
        assert_eq!(b_hit.mm_block_hashes, b1.mm_block_hashes);
        assert_eq!(b_hit.mrope_pos_ids, b1.mrope_pos_ids);
        let misses_after_hit = cache.stats().misses;
        let hits_after_hit = cache.stats().hits;
        assert!(hits_after_hit >= 1);

        // Calling VisionEncoder::encode_images on the cache-attached encoder also hits cache.
        let b_trait = muse.encode_images(&[img.clone()]).unwrap();
        assert_eq!(b_trait.patch_embeds_f16, b1.patch_embeds_f16);
        assert_eq!(cache.stats().hits, hits_after_hit + 1);
        assert_eq!(cache.stats().misses, misses_after_hit);

        // Mutated pixel with stale content_hash MUST miss cache and produce different output.
        let mut img_mut = img;
        img_mut.rgb_bytes[0] ^= 0xff;
        let b_mut = muse.encode_images_with_cache(&[img_mut], &cache).unwrap();
        assert_eq!(cache.stats().misses, misses_after_hit + 1);
        assert_ne!(b_mut.patch_embeds_f16, b1.patch_embeds_f16);

        // Disabled mode rejects even when cache is warm.
        let dis = MuseVisionTransformer::muse_glimmer_default(MuseVisionMode::Disabled).unwrap();
        assert!(matches!(
            dis.encode_images_with_cache(&[], &cache),
            Err(Sm75Error::Vision(_))
        ));
    }
}
