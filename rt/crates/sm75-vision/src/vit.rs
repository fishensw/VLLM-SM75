//! Qwen4 / Qwen3.8 Vision Transformer (`Qwen3VisionTransformer`) implementing
//! `sm75_core::VisionEncoder` for up to `MAX_VISION_IMAGES` (128) images per prompt.
//!
//! Pipeline:
//!   `smart_resize` + `CatmullRom` bicubic + Qwen `[0.5, 0.5, 0.5]` norm + spatial-merge patchify
//!   -> Conv3d patch embed (`model.visual.patch_embed.proj.{weight,bias}`)
//!   -> `sm75_vit_pos_embed_bilinear_fp16` (`model.visual.pos_embed.weight`, 48x48 = 2304 grid)
//!   -> 27 ViT blocks (exact `LayerNorm` + QKV w/ bias + `sm75_vit_rope_2d_fp16`
//!      + `sm75_flash_attn_forward(SM75_ATTN_BIDIR_VARLEN_VIT)` per-frame `cu_seqlens`
//!      + proj w/ bias + residual + exact `LayerNorm` + MLP `linear_fc1` w/ bias
//!      + `gelu_pytorch_tanh` + `linear_fc2` w/ bias + residual,
//!      optionally tapping `deepstack_visual_indexes` via `use_postshuffle_norm=true` mergers)
//!   -> `VisionPatchMerger` (`use_postshuffle_norm=false`: `LayerNorm(1152)` -> 2x2 reshape `4608`
//!      -> `linear_fc1` w/ bias -> exact `GELU` -> `linear_fc2` w/ bias -> `out_hidden_size`)
//!   -> `VisionBatch` (`num_images`, `tokens_per_image`, `grid_thw`, `patch_embeds_f16`,
//!      `deepstack_embeds`, `mrope_pos_ids`, `mm_block_hashes`).
//!
//! Supports:
//!   1. Real SM75 GPU execution (`with_gpu_backend` + `CudaBackend::RealCuda` + `StaticArena`),
//!      with automatic image-level micro-batch streaming when high-resolution multi-image prompts
//!      exceed arena capacity (O(1) host-RAM preprocessed patch residency);
//!   2. Real-weight exact FP16 CPU reference execution (`with_host_weights`) for bit-exact parity
//!      testing without a GPU;
//!   3. Deterministic lightweight CPU/mock fallback when no weights are attached.

use crate::decode::{
    compute_decoded_image_hash, decode_image_sources, validate_image_count, MAX_VISION_IMAGES,
};
use crate::embed_cache::{
    compute_qwen_geom_digest, compute_qwen_video_geom_digest, CachedVisionOutput, VisionCacheStats,
    VisionEmbedCache, VisionEmbedKey,
};
use crate::mrope::{
    apply_vit_rope_2d_f32, build_mrope_3d_positions, build_mrope_3d_positions_with_delta,
    build_mrope_3d_positions_with_delta_multi, build_vision_only_mrope_3d_positions,
    build_vit_rope_2d_cos_sin, compute_mrope_position_delta, DEFAULT_VIT_ROPE_THETA,
};
use crate::muse_vit::MuseVisionMode;
use crate::preprocess::{
    compute_video_pair_hash, plan_video_frames, preprocess_image, preprocess_video_pair,
    PreprocessConfig, PreprocessedImage, VideoPreprocessConfig,
};
use crate::video_decode::validate_video_count;
use sha2::{Digest, Sha256};
use sm75_aot_sys::{
    Sm75AotLibrary, Sm75FlashAttnArgs, Sm75FlashAttnMode, Sm75QsaKvFormat, Sm75Stream,
};
use sm75_core::config::MAX_CONFIG_VIDEOS_PER_PROMPT;
use sm75_core::step::MediaInput;
use sm75_core::{
    DecodedImage, Result, Sm75Error, VisionBatch, VisionEncoder, VisionGeometry,
};
use sm75_cuda::{
    align_up, ArenaSlice, CublasHandle, CudaBackend, CudaRuntime, CudaStream, DeviceBuffer,
    StaticArena, ARENA_ALIGNMENT,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Default learned 2D positional embedding table grid size (`48 x 48 = 2304` positions).
pub const DEFAULT_POS_TABLE_GRID: u32 = 48;
/// Default LayerNorm epsilon for Qwen4 / Qwen3.8 ViT blocks (`nn.LayerNorm(eps=1e-6)`).
pub const DEFAULT_VIT_NORM_EPS: f32 = 1e-6;
/// Pre-allocated GPU StaticArena size for Vision ViT activations (128 MiB).
pub const DEFAULT_VIT_ARENA_BYTES: usize = 128 * 1024 * 1024;
/// Automatically expanded ephemeral GPU StaticArena size (192 MiB) for high-width
/// 3-tap DeepStack geometries (`deepstack_visual_indexes.len() >= 3 && out_hidden_size >= 4096`),
/// preventing overflow on 1024x1024 Qwen3.8 DeepStack encodes.
pub const DEEPSTACK_HIGH_RES_VIT_ARENA_BYTES: usize = 192 * 1024 * 1024;

/// Compute the effective ViT `StaticArena` byte capacity for `geom`.
///
/// Keeps `DEFAULT_VIT_ARENA_BYTES` (128 MiB) for standard geometries and automatically bumps
/// to `DEEPSTACK_HIGH_RES_VIT_ARENA_BYTES` (192 MiB) when
/// `deepstack_visual_indexes.len() >= 3 && out_hidden_size >= 4096`.
#[inline]
pub fn effective_vit_arena_bytes(geom: &VisionGeometry, requested_arena_bytes: usize) -> usize {
    let base = requested_arena_bytes.max(1024 * 1024);
    if geom.deepstack_visual_indexes.len() >= 3 && geom.out_hidden_size >= 4096 {
        base.max(DEEPSTACK_HIGH_RES_VIT_ARENA_BYTES)
    } else {
        base
    }
}
/// Activation mode for `sm75_vit_bias_act_fp16`: identity (bias add only).
pub const VIT_ACT_IDENTITY: i32 = 0;
/// Activation mode for `sm75_vit_bias_act_fp16`: `gelu_pytorch_tanh` (ViT block MLP).
pub const VIT_ACT_GELU_TANH: i32 = 1;
/// Activation mode for `sm75_vit_bias_act_fp16`: exact `nn.GELU()` / `erf` (`VisionPatchMerger`).
pub const VIT_ACT_GELU_EXACT: i32 = 2;
/// Patch threshold for full O(N^2) attention in CPU mock mode; larger images use O(N) global mix.
const CPU_MOCK_EXACT_ATTN_MAX_PATCHES: usize = 32;
/// Fixed FlashAttention workspace size allocated inside `StaticArena` (64 KiB).
const VIT_FLASH_ATTN_WS_BYTES: usize = 64 * 1024;
/// Safety margin reserved when checking free VRAM before ephemeral Qwen4 ViT upload (64 MiB).
const EPHEMERAL_VRAM_SAFETY_MARGIN_BYTES: usize = 64 * 1024 * 1024;
/// Threshold below which `compute_fast_weights_fingerprint` hashes 100% of every weight byte.
const FULL_FINGERPRINT_MAX_BYTES: usize = 16 * 1024 * 1024;

/// Vision encoder GPU VRAM residency lifecycle controlled by `SM75_VISION=ephemeral|resident|0`.
///
/// Defaults to `Ephemeral` (**0 GiB GPU VRAM idle**), matching Muse-Glimmer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VisionResidencyMode {
    /// Keep Qwen4 ViT weights in host RAM (`0` idle GPU VRAM). On cache-miss media requests,
    /// upload to Rank-0 GPU inside an RAII scope, execute ViT + DeepStack, store in
    /// `VisionEmbedCache`, and immediately drop GPU allocations (`active_ephemeral_bytes() == 0`).
    #[default]
    Ephemeral,
    /// Retain eager Rank-0 GPU weights and `StaticArena` for lowest uncached image latency.
    Resident,
    /// Vision encoding is disabled (`SM75_VISION=0|off|false|no|disabled`).
    Disabled,
}

impl VisionResidencyMode {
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

    pub fn from_muse_mode(mode: MuseVisionMode) -> Self {
        match mode {
            MuseVisionMode::Ephemeral => Self::Ephemeral,
            MuseVisionMode::Resident => Self::Resident,
            MuseVisionMode::Disabled => Self::Disabled,
        }
    }

    pub fn to_muse_mode(self) -> MuseVisionMode {
        match self {
            Self::Ephemeral => MuseVisionMode::Ephemeral,
            Self::Resident => MuseVisionMode::Resident,
            Self::Disabled => MuseVisionMode::Disabled,
        }
    }

    /// Convert from typed `sm75_core::VisionMode`.
    pub fn from_vision_mode(mode: sm75_core::VisionMode) -> Self {
        Self::from_muse_mode(MuseVisionMode::from_vision_mode(mode))
    }

    /// Resolve vision residency mode from `Sm75Config` (preferring `effective_tuning`
    /// and typed `config.tuning.vision_mode` before falling back to `SM75_VISION` env).
    pub fn resolve_from_config(cfg: &sm75_core::Sm75Config) -> Self {
        Self::from_muse_mode(MuseVisionMode::resolve_from_config(cfg))
    }
}

/// Pure helper parsing `SM75_VISION` (`ephemeral` default, `resident|eager`, `0|off|false|no|disabled`).
pub fn parse_vision_residency_mode(raw: Option<&str>) -> VisionResidencyMode {
    VisionResidencyMode::from_muse_mode(crate::muse_vit::parse_muse_vision_mode(raw))
}

/// Read `SM75_VISION` from the process environment (defaults to `VisionResidencyMode::Ephemeral`).
pub fn parse_vision_residency_mode_env() -> VisionResidencyMode {
    parse_vision_residency_mode(std::env::var("SM75_VISION").ok().as_deref())
}

/// RAII guard tracking transient ephemeral GPU VRAM bytes.
///
/// Guarantees tracked bytes are subtracted from `active` on normal return, `?` error exit, or
/// panic unwind so `active_ephemeral_bytes() == 0` whenever idle.
pub struct EphemeralScopeGuard<'a> {
    active: &'a AtomicUsize,
    peak: Option<&'a AtomicUsize>,
    tracked: usize,
}

impl<'a> EphemeralScopeGuard<'a> {
    pub fn enter(active: &'a AtomicUsize, peak: Option<&'a AtomicUsize>, bytes: usize) -> Self {
        if bytes > 0 {
            let now = active.fetch_add(bytes, Ordering::AcqRel).saturating_add(bytes);
            if let Some(p) = peak {
                p.fetch_max(now, Ordering::Relaxed);
            }
        }
        Self {
            active,
            peak,
            tracked: bytes,
        }
    }

    /// Adjust the tracked byte count in place (e.g. from estimated size to exact allocated bytes).
    pub fn set_bytes(&mut self, new_bytes: usize) {
        if new_bytes == self.tracked {
            return;
        }
        if new_bytes > self.tracked {
            let delta = new_bytes - self.tracked;
            let now = self.active.fetch_add(delta, Ordering::AcqRel).saturating_add(delta);
            if let Some(p) = self.peak {
                p.fetch_max(now, Ordering::Relaxed);
            }
        } else {
            let delta = self.tracked - new_bytes;
            let _ = self.active.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_sub(delta))
            });
        }
        self.tracked = new_bytes;
    }

    #[inline]
    pub fn tracked_bytes(&self) -> usize {
        self.tracked
    }
}

impl Drop for EphemeralScopeGuard<'_> {
    fn drop(&mut self) {
        if self.tracked > 0 {
            let delta = self.tracked;
            self.tracked = 0;
            let _ = self.active.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_sub(delta))
            });
        }
    }
}

/// Exact IEEE-754 FP32 -> FP16 conversion (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        if mant != 0 {
            return sign | 0x7e00 | (((mant >> 13) as u16) & 0x03ff).max(1);
        }
        return sign | 0x7c00;
    }

    let mut h_exp = exp - 112;
    if h_exp >= 31 {
        return sign | 0x7c00;
    }
    if h_exp <= 0 {
        if h_exp < -10 {
            return sign;
        }
        let sig = mant | 0x0080_0000;
        let shift = (14 - h_exp) as u32;
        let half = 1u32 << (shift - 1);
        let rem = sig & ((1u32 << shift) - 1);
        let mut h_mant = sig >> shift;
        if rem > half || (rem == half && (h_mant & 1) != 0) {
            h_mant += 1;
        }
        return sign | (h_mant as u16);
    }

    let rem = mant & 0x1fff;
    let mut h_mant = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
    }
    if h_mant == 0x0400 {
        h_mant = 0;
        h_exp += 1;
        if h_exp >= 31 {
            return sign | 0x7c00;
        }
    }
    sign | ((h_exp as u16) << 10) | (h_mant as u16)
}

/// Exact IEEE-754 FP16 -> FP32 conversion.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let shift = mant.leading_zeros() - 21;
        let e = 113 - shift;
        let m = (mant << shift) & 0x03ff;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7f80_0000);
        }
        return f32::from_bits(sign | 0x7fc0_0000 | (mant << 13));
    }
    let e = exp + 112;
    f32::from_bits(sign | (e << 23) | (mant << 13))
}

/// PyTorch `gelu_pytorch_tanh` (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`)
/// used in Qwen4 / Qwen3.8 ViT block MLPs (`hidden_act = "gelu_pytorch_tanh"`).
#[inline]
pub fn gelu_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Pure-Rust `erf(x)` approximation (Abramowitz & Stegun 7.1.26, max abs error <= 1.5e-7).
#[inline]
fn erf_approx_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax > 6.5 {
        return sign;
    }
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Exact PyTorch `nn.GELU()` (`0.5 * x * (1 + erf(x / sqrt(2)))`) used in `VisionPatchMerger`
/// and `deepstack_merger_list`.
#[inline]
pub fn gelu_exact_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let xf = x as f64;
    (0.5 * xf * (1.0 + erf_approx_f64(xf * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// Exact CPU FP16 reference matching `sm75_vit_layernorm_fp16` in `vision_vit.cu`.
pub fn vit_layernorm_cpu_f16(
    x: &[u16],
    weight: Option<&[u16]>,
    bias: Option<&[u16]>,
    out: &mut [u16],
    num_rows: usize,
    hidden_size: usize,
    eps: f32,
) -> Result<()> {
    if hidden_size == 0 || !eps.is_finite() || eps < 0.0 {
        return Err(Sm75Error::Vision(
            "vit_layernorm_cpu_f16 requires hidden_size > 0 and non-negative finite eps".to_string(),
        ));
    }
    let expected = num_rows
        .checked_mul(hidden_size)
        .ok_or_else(|| Sm75Error::Vision("vit_layernorm_cpu_f16 size overflow".to_string()))?;
    if x.len() != expected || out.len() != expected {
        return Err(Sm75Error::Vision(format!(
            "vit_layernorm_cpu_f16 buffer length mismatch: x={}, out={}, expected={expected}",
            x.len(),
            out.len()
        )));
    }
    if let Some(w) = weight {
        if w.len() != hidden_size {
            return Err(Sm75Error::Vision(format!(
                "vit_layernorm_cpu_f16 weight len {} != hidden_size {hidden_size}",
                w.len()
            )));
        }
    }
    if let Some(b) = bias {
        if b.len() != hidden_size {
            return Err(Sm75Error::Vision(format!(
                "vit_layernorm_cpu_f16 bias len {} != hidden_size {hidden_size}",
                b.len()
            )));
        }
    }

    let inv_h = 1.0f32 / (hidden_size as f32);
    for r in 0..num_rows {
        let row_in = &x[r * hidden_size..(r + 1) * hidden_size];
        let row_out = &mut out[r * hidden_size..(r + 1) * hidden_size];

        let mut sum = 0.0f32;
        for &bits in row_in {
            sum += f16_to_f32(bits);
        }
        let mean = sum * inv_h;

        let mut var_sq = 0.0f32;
        for &bits in row_in {
            let d = f16_to_f32(bits) - mean;
            var_sq += d * d;
        }
        let rstd = (var_sq * inv_h + eps).sqrt().recip();

        for d in 0..hidden_size {
            let centered = f16_to_f32(row_in[d]) - mean;
            let w = weight.map_or(1.0f32, |ws| f16_to_f32(ws[d]));
            let b = bias.map_or(0.0f32, |bs| f16_to_f32(bs[d]));
            row_out[d] = f32_to_f16((centered * rstd).mul_add(w, b));
        }
    }
    Ok(())
}

/// In-place CPU FP16 reference matching `sm75_vit_layernorm_fp16` with `out == x`.
pub fn vit_layernorm_inplace_cpu_f16(
    x_inout: &mut [u16],
    weight: Option<&[u16]>,
    bias: Option<&[u16]>,
    num_rows: usize,
    hidden_size: usize,
    eps: f32,
) -> Result<()> {
    let x_copy = x_inout.to_vec();
    vit_layernorm_cpu_f16(&x_copy, weight, bias, x_inout, num_rows, hidden_size, eps)
}

/// Exact CPU FP16 reference matching `sm75_vit_bias_act_fp16` in `vision_vit.cu`.
/// `act_mode`: `0 = identity`, `1 = gelu_pytorch_tanh`, `2 = gelu_exact`.
pub fn vit_bias_act_cpu_f16(
    x_inout: &mut [u16],
    bias: Option<&[u16]>,
    num_rows: usize,
    cols: usize,
    act_mode: i32,
) -> Result<()> {
    if cols == 0 || !(0..=2).contains(&act_mode) {
        return Err(Sm75Error::Vision(format!(
            "vit_bias_act_cpu_f16 invalid cols={cols} or act_mode={act_mode}"
        )));
    }
    let expected = num_rows
        .checked_mul(cols)
        .ok_or_else(|| Sm75Error::Vision("vit_bias_act_cpu_f16 size overflow".to_string()))?;
    if x_inout.len() != expected {
        return Err(Sm75Error::Vision(format!(
            "vit_bias_act_cpu_f16 x_inout len {} != {expected}",
            x_inout.len()
        )));
    }
    if let Some(b) = bias {
        if b.len() != cols {
            return Err(Sm75Error::Vision(format!(
                "vit_bias_act_cpu_f16 bias len {} != cols {cols}",
                b.len()
            )));
        }
    }
    if act_mode == VIT_ACT_IDENTITY && bias.is_none() {
        return Ok(());
    }

    for r in 0..num_rows {
        let row = &mut x_inout[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let x = f16_to_f32(row[c]) + bias.map_or(0.0f32, |bs| f16_to_f32(bs[c]));
            let y = match act_mode {
                VIT_ACT_GELU_TANH => gelu_tanh_f32(x),
                VIT_ACT_GELU_EXACT => gelu_exact_f32(x),
                _ => x,
            };
            row[c] = f32_to_f16(y);
        }
    }
    Ok(())
}

/// Exact CPU FP16 reference matching `sm75_vit_pos_embed_bilinear_fp16` in `vision_vit.cu`.
#[allow(clippy::too_many_arguments)]
pub fn vit_pos_embed_bilinear_cpu_f16(
    patch_in: &[u16],
    pos_table: &[u16],
    grid_thw: &[[u32; 3]],
    out: &mut [u16],
    hidden_size: usize,
    table_grid_h: usize,
    table_grid_w: usize,
    spatial_merge_size: usize,
) -> Result<()> {
    if hidden_size == 0 || table_grid_h == 0 || table_grid_w == 0 || spatial_merge_size == 0 {
        return Err(Sm75Error::Vision(
            "vit_pos_embed_bilinear_cpu_f16 requires positive dimensions".to_string(),
        ));
    }
    if patch_in.len() != out.len() || patch_in.len() % hidden_size != 0 {
        return Err(Sm75Error::Vision(
            "vit_pos_embed_bilinear_cpu_f16 patch_in/out length mismatch".to_string(),
        ));
    }
    if pos_table.len() < table_grid_h * table_grid_w * hidden_size {
        return Err(Sm75Error::Vision(
            "vit_pos_embed_bilinear_cpu_f16 pos_table too small".to_string(),
        ));
    }

    let total_patches = patch_in.len() / hidden_size;
    let mut patch_cursor = 0usize;
    let m = spatial_merge_size;

    for &[t_u, h_u, w_u] in grid_thw {
        let t = t_u as usize;
        let h = h_u as usize;
        let w = w_u as usize;
        if t == 0 || h == 0 || w == 0 {
            continue;
        }
        let frame_patches = h * w;
        let img_patches = t * frame_patches;
        let use_merge = m > 1 && (h % m == 0) && (w % m == 0);

        for local in 0..img_patches {
            if patch_cursor >= total_patches {
                return Ok(());
            }
            let fp = local % frame_patches;
            let (r, c) = if use_merge {
                let block_area = m * m;
                let num_bw = w / m;
                let block_idx = fp / block_area;
                let intra_idx = fp % block_area;
                let bh = block_idx / num_bw;
                let bw = block_idx % num_bw;
                let mh = intra_idx / m;
                let mw = intra_idx % m;
                (bh * m + mh, bw * m + mw)
            } else {
                (fp / w, fp % w)
            };

            let y_norm = if h > 1 && table_grid_h > 1 {
                let max_y = (table_grid_h - 1) as f32;
                if r >= h - 1 {
                    max_y
                } else {
                    ((r as f32) * max_y / ((h - 1) as f32)).clamp(0.0, max_y)
                }
            } else {
                0.0f32
            };
            let x_norm = if w > 1 && table_grid_w > 1 {
                let max_x = (table_grid_w - 1) as f32;
                if c >= w - 1 {
                    max_x
                } else {
                    ((c as f32) * max_x / ((w - 1) as f32)).clamp(0.0, max_x)
                }
            } else {
                0.0f32
            };

            let y0 = (y_norm.floor() as usize).min(table_grid_h - 1);
            let x0 = (x_norm.floor() as usize).min(table_grid_w - 1);
            let y1 = (y0 + 1).min(table_grid_h - 1);
            let x1 = (x0 + 1).min(table_grid_w - 1);
            let dy = y_norm - (y0 as f32);
            let dx = x_norm - (x0 as f32);

            let w00 = (1.0 - dy) * (1.0 - dx);
            let w01 = (1.0 - dy) * dx;
            let w10 = dy * (1.0 - dx);
            let w11 = dy * dx;

            let base00 = (y0 * table_grid_w + x0) * hidden_size;
            let base01 = (y0 * table_grid_w + x1) * hidden_size;
            let base10 = (y1 * table_grid_w + x0) * hidden_size;
            let base11 = (y1 * table_grid_w + x1) * hidden_size;
            let p_base = patch_cursor * hidden_size;

            for d in 0..hidden_size {
                let pin = f16_to_f32(patch_in[p_base + d]);
                let pos = w00 * f16_to_f32(pos_table[base00 + d])
                    + w01 * f16_to_f32(pos_table[base01 + d])
                    + w10 * f16_to_f32(pos_table[base10 + d])
                    + w11 * f16_to_f32(pos_table[base11 + d]);
                out[p_base + d] = f32_to_f16(pin + pos);
            }
            patch_cursor += 1;
        }
    }

    while patch_cursor < total_patches {
        let p_base = patch_cursor * hidden_size;
        out[p_base..p_base + hidden_size].copy_from_slice(&patch_in[p_base..p_base + hidden_size]);
        patch_cursor += 1;
    }

    Ok(())
}

/// Exact CPU FP16 reference matching `sm75_vit_rope_2d_fp16` in `vision_vit.cu`.
pub fn vit_rope_2d_cpu_f16(
    mut q_inout: Option<&mut [u16]>,
    mut k_inout: Option<&mut [u16]>,
    cos_sin_2d: &[f32],
    total_patches: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<()> {
    if head_dim == 0 || head_dim % 2 != 0 || num_heads == 0 {
        return Err(Sm75Error::Vision(
            "vit_rope_2d_cpu_f16 requires positive num_heads and even head_dim".to_string(),
        ));
    }
    if q_inout.is_none() && k_inout.is_none() {
        return Err(Sm75Error::Vision(
            "vit_rope_2d_cpu_f16 requires at least one of q_inout or k_inout".to_string(),
        ));
    }
    let expected_cs = total_patches * head_dim;
    if cos_sin_2d.len() != expected_cs {
        return Err(Sm75Error::Vision(format!(
            "vit_rope_2d_cpu_f16 cos_sin_2d len {} != {expected_cs}",
            cos_sin_2d.len()
        )));
    }
    let expected_qk = total_patches * num_heads * head_dim;
    let half_dim = head_dim / 2;

    let rotate = |buf: &mut [u16]| -> Result<()> {
        if buf.len() != expected_qk {
            return Err(Sm75Error::Vision(format!(
                "vit_rope_2d_cpu_f16 tensor len {} != {expected_qk}",
                buf.len()
            )));
        }
        for p in 0..total_patches {
            let cs = &cos_sin_2d[p * head_dim..(p + 1) * head_dim];
            for h in 0..num_heads {
                let row =
                    &mut buf[(p * num_heads + h) * head_dim..(p * num_heads + h + 1) * head_dim];
                for j in 0..half_dim {
                    let c = cs[j * 2];
                    let s = cs[j * 2 + 1];
                    let x1 = f16_to_f32(row[j]);
                    let x2 = f16_to_f32(row[j + half_dim]);
                    row[j] = f32_to_f16(x1 * c - x2 * s);
                    row[j + half_dim] = f32_to_f16(x2 * c + x1 * s);
                }
            }
        }
        Ok(())
    };

    if let Some(q) = q_inout.as_deref_mut() {
        rotate(q)?;
    }
    if let Some(k) = k_inout.as_deref_mut() {
        rotate(k)?;
    }
    Ok(())
}

/// Exact CPU FP16 reference matching `sm75_vit_deepstack_inject_fp16` in `vision_vit.cu`.
/// Cleanly skips negative or out-of-range indices (safe for HC-SP `sp_shard` masking).
pub fn vit_deepstack_inject_cpu_f16(
    hidden_inout: &mut [u16],
    visual_embeds: &[u16],
    visual_token_indices: &[i32],
    hidden_size: usize,
) -> Result<()> {
    if hidden_size == 0 || hidden_inout.len() % hidden_size != 0 {
        return Err(Sm75Error::Vision(
            "vit_deepstack_inject_cpu_f16 invalid hidden_inout dimensions".to_string(),
        ));
    }
    let num_visual = visual_token_indices.len();
    if visual_embeds.len() != num_visual * hidden_size {
        return Err(Sm75Error::Vision(
            "vit_deepstack_inject_cpu_f16 visual_embeds length mismatch".to_string(),
        ));
    }
    let seq_tokens = hidden_inout.len() / hidden_size;
    for (v, &dst_idx) in visual_token_indices.iter().enumerate() {
        if dst_idx < 0 || (dst_idx as usize) >= seq_tokens {
            continue;
        }
        let dst_base = (dst_idx as usize) * hidden_size;
        let src_base = v * hidden_size;
        for d in 0..hidden_size {
            let sum =
                f16_to_f32(hidden_inout[dst_base + d]) + f16_to_f32(visual_embeds[src_base + d]);
            hidden_inout[dst_base + d] = f32_to_f16(sum);
        }
    }
    Ok(())
}

/// Canonical safetensors key naming for Qwen4 / Qwen3.8 Vision ViT checkpoints
/// (real checkpoints use `model.visual.*` prefix).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionWeightKeys {
    pub prefix: String,
}

impl VisionWeightKeys {
    /// Default HF safetensors prefix (`model.visual`) used by Qwen4-35B-A3B & Qwen3.8-27B.
    pub fn qwen_default() -> Self {
        Self {
            prefix: "model.visual".to_string(),
        }
    }

    pub fn new(prefix: impl Into<String>) -> Self {
        let p = prefix.into();
        Self {
            prefix: p.trim_end_matches('.').to_string(),
        }
    }

    pub fn patch_embed_proj_weight(&self) -> String {
        format!("{}.patch_embed.proj.weight", self.prefix)
    }

    pub fn patch_embed_proj_bias(&self) -> String {
        format!("{}.patch_embed.proj.bias", self.prefix)
    }

    pub fn pos_embed_weight(&self) -> String {
        format!("{}.pos_embed.weight", self.prefix)
    }

    pub fn block_norm1_weight(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.norm1.weight", self.prefix)
    }

    pub fn block_norm1_bias(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.norm1.bias", self.prefix)
    }

    pub fn block_norm2_weight(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.norm2.weight", self.prefix)
    }

    pub fn block_norm2_bias(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.norm2.bias", self.prefix)
    }

    pub fn block_attn_qkv_weight(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.attn.qkv.weight", self.prefix)
    }

    pub fn block_attn_qkv_bias(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.attn.qkv.bias", self.prefix)
    }

    pub fn block_attn_proj_weight(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.attn.proj.weight", self.prefix)
    }

    pub fn block_attn_proj_bias(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.attn.proj.bias", self.prefix)
    }

    pub fn block_mlp_fc1_weight(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.mlp.linear_fc1.weight", self.prefix)
    }

    pub fn block_mlp_fc1_bias(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.mlp.linear_fc1.bias", self.prefix)
    }

    pub fn block_mlp_fc2_weight(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.mlp.linear_fc2.weight", self.prefix)
    }

    pub fn block_mlp_fc2_bias(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.mlp.linear_fc2.bias", self.prefix)
    }

    pub fn merger_norm_weight(&self) -> String {
        format!("{}.merger.norm.weight", self.prefix)
    }

    pub fn merger_norm_bias(&self) -> String {
        format!("{}.merger.norm.bias", self.prefix)
    }

    pub fn merger_fc1_weight(&self) -> String {
        format!("{}.merger.linear_fc1.weight", self.prefix)
    }

    pub fn merger_fc1_bias(&self) -> String {
        format!("{}.merger.linear_fc1.bias", self.prefix)
    }

    pub fn merger_fc2_weight(&self) -> String {
        format!("{}.merger.linear_fc2.weight", self.prefix)
    }

    pub fn merger_fc2_bias(&self) -> String {
        format!("{}.merger.linear_fc2.bias", self.prefix)
    }

    pub fn deepstack_merger_norm_weight(&self, tap_idx: usize) -> String {
        format!("{}.deepstack_merger_list.{tap_idx}.norm.weight", self.prefix)
    }

    pub fn deepstack_merger_norm_bias(&self, tap_idx: usize) -> String {
        format!("{}.deepstack_merger_list.{tap_idx}.norm.bias", self.prefix)
    }

    pub fn deepstack_merger_fc1_weight(&self, tap_idx: usize) -> String {
        format!(
            "{}.deepstack_merger_list.{tap_idx}.linear_fc1.weight",
            self.prefix
        )
    }

    pub fn deepstack_merger_fc1_bias(&self, tap_idx: usize) -> String {
        format!(
            "{}.deepstack_merger_list.{tap_idx}.linear_fc1.bias",
            self.prefix
        )
    }

    pub fn deepstack_merger_fc2_weight(&self, tap_idx: usize) -> String {
        format!(
            "{}.deepstack_merger_list.{tap_idx}.linear_fc2.weight",
            self.prefix
        )
    }

    pub fn deepstack_merger_fc2_bias(&self, tap_idx: usize) -> String {
        format!(
            "{}.deepstack_merger_list.{tap_idx}.linear_fc2.bias",
            self.prefix
        )
    }

    /// Return the full ordered list of expected safetensors keys for `geom`
    /// (including `deepstack_merger_list.{k}.*` only when `deepstack_visual_indexes` is non-empty).
    pub fn all_required_keys(&self, geom: &VisionGeometry) -> Vec<String> {
        let mut keys = Vec::with_capacity(
            3 + (geom.depth as usize) * 12 + 6 + geom.deepstack_visual_indexes.len() * 6,
        );
        keys.push(self.patch_embed_proj_weight());
        keys.push(self.patch_embed_proj_bias());
        keys.push(self.pos_embed_weight());
        for layer in 0..geom.depth {
            keys.push(self.block_norm1_weight(layer));
            keys.push(self.block_norm1_bias(layer));
            keys.push(self.block_attn_qkv_weight(layer));
            keys.push(self.block_attn_qkv_bias(layer));
            keys.push(self.block_attn_proj_weight(layer));
            keys.push(self.block_attn_proj_bias(layer));
            keys.push(self.block_norm2_weight(layer));
            keys.push(self.block_norm2_bias(layer));
            keys.push(self.block_mlp_fc1_weight(layer));
            keys.push(self.block_mlp_fc1_bias(layer));
            keys.push(self.block_mlp_fc2_weight(layer));
            keys.push(self.block_mlp_fc2_bias(layer));
        }
        keys.push(self.merger_norm_weight());
        keys.push(self.merger_norm_bias());
        keys.push(self.merger_fc1_weight());
        keys.push(self.merger_fc1_bias());
        keys.push(self.merger_fc2_weight());
        keys.push(self.merger_fc2_bias());
        for tap_idx in 0..geom.deepstack_visual_indexes.len() {
            keys.push(self.deepstack_merger_norm_weight(tap_idx));
            keys.push(self.deepstack_merger_norm_bias(tap_idx));
            keys.push(self.deepstack_merger_fc1_weight(tap_idx));
            keys.push(self.deepstack_merger_fc1_bias(tap_idx));
            keys.push(self.deepstack_merger_fc2_weight(tap_idx));
            keys.push(self.deepstack_merger_fc2_bias(tap_idx));
        }
        keys
    }
}

/// Parse `(VisionGeometry, pos_table_grid_h, pos_table_grid_w)` from a HuggingFace
/// `config.json` string (either a full model config containing `"vision_config": { ... }`
/// or a standalone `vision_config` JSON object) without external JSON crate dependencies.
pub fn parse_vision_geometry_from_config_json(config_json: &str) -> Result<(VisionGeometry, u32, u32)> {
    let section = extract_json_object_for_key(config_json, "vision_config").unwrap_or(config_json);
    let out_hidden = parse_json_u32_in_obj(section, "out_hidden_size").unwrap_or(2048);
    let mut geom = VisionGeometry::qwen_default(out_hidden);

    if let Some(v) = parse_json_u32_in_obj(section, "depth") {
        geom.depth = v;
    }
    if let Some(v) = parse_json_u32_in_obj(section, "hidden_size") {
        geom.hidden_size = v;
    }
    if let Some(v) = parse_json_u32_in_obj(section, "intermediate_size") {
        geom.intermediate_size = v;
    }
    if let Some(v) = parse_json_u32_in_obj(section, "num_heads") {
        geom.num_heads = v;
    }
    if let Some(v) = parse_json_u32_in_obj(section, "patch_size") {
        geom.patch_size = v;
    }
    if let Some(v) = parse_json_u32_in_obj(section, "spatial_merge_size") {
        geom.spatial_merge_size = v;
    }
    if let Some(v) = parse_json_u32_in_obj(section, "temporal_patch_size") {
        geom.temporal_patch_size = v;
    }
    if let Some(indexes) = parse_json_u32_array_in_obj(section, "deepstack_visual_indexes")? {
        geom.deepstack_visual_indexes = indexes;
    }
    if let Some(v) = parse_json_u32_in_obj(config_json, "video_token_id")
        .or_else(|| parse_json_u32_in_obj(section, "video_token_id"))
    {
        geom.video_token_id = Some(v);
    }
    if let Some(v) = parse_json_u32_in_obj(section, "video_min_pixels") {
        geom.video_min_pixels = v;
    }
    if let Some(v) = parse_json_u32_in_obj(section, "video_max_pixels") {
        geom.video_max_pixels = v;
    }

    let num_pos = parse_json_u32_in_obj(section, "num_position_embeddings")
        .unwrap_or(DEFAULT_POS_TABLE_GRID * DEFAULT_POS_TABLE_GRID);
    let grid_side = (num_pos as f64).sqrt().round() as u32;
    if grid_side == 0 || grid_side.saturating_mul(grid_side) != num_pos {
        return Err(Sm75Error::InvalidConfig(format!(
            "vision_config.num_position_embeddings={num_pos} must be a positive perfect square"
        )));
    }
    for &idx in &geom.deepstack_visual_indexes {
        if idx >= geom.depth {
            return Err(Sm75Error::InvalidConfig(format!(
                "deepstack_visual_indexes contains layer {idx} >= depth {}",
                geom.depth
            )));
        }
    }
    Ok((geom, grid_side, grid_side))
}

/// Load optional `<model_dir>/video_preprocessor_config.json` overrides when present,
/// falling back cleanly to `VideoPreprocessConfig::from_geometry(geom)` when absent or unreadable.
pub fn load_video_preprocess_config(
    model_dir: impl AsRef<Path>,
    geom: &VisionGeometry,
) -> VideoPreprocessConfig {
    let base = VideoPreprocessConfig::from_geometry(geom);
    let path = model_dir.as_ref().join("video_preprocessor_config.json");
    if !path.is_file() {
        return base;
    }
    match base.with_video_preprocessor_json_file(&path) {
        Ok(loaded) => loaded,
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "failed to read optional video_preprocessor_config.json; using defaults"
            );
            base
        }
    }
}

/// Host-side FP16 weights for a single ViT transformer block (`model.visual.blocks.{i}.*`).
#[derive(Debug, Clone)]
pub struct VisionLayerHostWeights {
    pub norm1_weight: Vec<u16>,
    pub norm1_bias: Option<Vec<u16>>,
    /// `[3 * hidden_size, hidden_size]` FP16 row-major (`[W_q; W_k; W_v]`).
    pub qkv_weight: Vec<u16>,
    /// Optional `[3 * hidden_size]` FP16 (`[b_q; b_k; b_v]`).
    pub qkv_bias: Option<Vec<u16>>,
    /// `[hidden_size, hidden_size]` FP16 row-major.
    pub proj_weight: Vec<u16>,
    /// Optional `[hidden_size]` FP16.
    pub proj_bias: Option<Vec<u16>>,
    pub norm2_weight: Vec<u16>,
    pub norm2_bias: Option<Vec<u16>>,
    /// `[intermediate_size, hidden_size]` FP16 row-major.
    pub mlp_fc1_weight: Vec<u16>,
    /// Optional `[intermediate_size]` FP16.
    pub mlp_fc1_bias: Option<Vec<u16>>,
    /// `[hidden_size, intermediate_size]` FP16 row-major.
    pub mlp_fc2_weight: Vec<u16>,
    /// Optional `[hidden_size]` FP16.
    pub mlp_fc2_bias: Option<Vec<u16>>,
}

/// Host-side FP16 weights for a `VisionPatchMerger` (`merger.*` or `deepstack_merger_list.{k}.*`).
#[derive(Debug, Clone)]
pub struct VisionMergerHostWeights {
    /// `false` for main `merger` (`LayerNorm(hidden_size)` before 2x2 reshape);
    /// `true` for `deepstack_merger_list.{k}` (`LayerNorm(merge^2 * hidden_size)` after reshape).
    pub use_postshuffle_norm: bool,
    pub norm_weight: Vec<u16>,
    pub norm_bias: Option<Vec<u16>>,
    /// `[merged_dim, merged_dim]` FP16 row-major.
    pub fc1_weight: Vec<u16>,
    /// Optional `[merged_dim]` FP16.
    pub fc1_bias: Option<Vec<u16>>,
    /// `[out_hidden_size, merged_dim]` FP16 row-major.
    pub fc2_weight: Vec<u16>,
    /// Optional `[out_hidden_size]` FP16.
    pub fc2_bias: Option<Vec<u16>>,
}

/// Complete host-side FP16 weight set for `Qwen3VisionTransformer`.
/// Can either execute directly on CPU (`with_host_weights`) for bit-exact reference verification
/// or be uploaded to SM75 GPU memory via `VisionGpuWeights::upload_from_host`.
#[derive(Debug, Clone)]
pub struct VisionHostWeights {
    /// Conv3d patch embed flattened as FP16 `[hidden_size, patch_dim]` row-major.
    pub patch_embed_weight: Vec<u16>,
    /// Optional `[hidden_size]` FP16 (`patch_embed.proj.bias`).
    pub patch_embed_bias: Option<Vec<u16>>,
    /// Learned 2D positional embedding table `[table_grid_h, table_grid_w, hidden_size]` FP16.
    pub pos_table: Vec<u16>,
    pub table_grid_h: u32,
    pub table_grid_w: u32,
    pub layers: Vec<VisionLayerHostWeights>,
    pub merger: VisionMergerHostWeights,
    /// Optional per-layer DeepStack patch mergers keyed by ViT layer index.
    pub deepstack_mergers: Vec<(u32, VisionMergerHostWeights)>,
}

impl VisionLayerHostWeights {
    /// Total FP16 host RAM bytes occupied by this layer's weights and biases.
    pub fn byte_len(&self) -> usize {
        let opt = |v: &Option<Vec<u16>>| v.as_ref().map_or(0, |b| b.len().saturating_mul(2));
        (self.norm1_weight.len()
            + self.qkv_weight.len()
            + self.proj_weight.len()
            + self.norm2_weight.len()
            + self.mlp_fc1_weight.len()
            + self.mlp_fc2_weight.len())
            .saturating_mul(2)
            + opt(&self.norm1_bias)
            + opt(&self.qkv_bias)
            + opt(&self.proj_bias)
            + opt(&self.norm2_bias)
            + opt(&self.mlp_fc1_bias)
            + opt(&self.mlp_fc2_bias)
    }
}

impl VisionMergerHostWeights {
    /// Total FP16 host RAM bytes occupied by this merger's weights and biases.
    pub fn byte_len(&self) -> usize {
        let opt = |v: &Option<Vec<u16>>| v.as_ref().map_or(0, |b| b.len().saturating_mul(2));
        (self.norm_weight.len() + self.fc1_weight.len() + self.fc2_weight.len()).saturating_mul(2)
            + opt(&self.norm_bias)
            + opt(&self.fc1_bias)
            + opt(&self.fc2_bias)
    }
}

impl VisionHostWeights {
    /// Total FP16 host RAM bytes occupied by all tensors in this weight set.
    pub fn byte_len(&self) -> usize {
        let opt = |v: &Option<Vec<u16>>| v.as_ref().map_or(0, |b| b.len().saturating_mul(2));
        let mut total = (self.patch_embed_weight.len() + self.pos_table.len()).saturating_mul(2)
            + opt(&self.patch_embed_bias)
            + self.merger.byte_len();
        for lw in &self.layers {
            total = total.saturating_add(lw.byte_len());
        }
        for (_, mw) in &self.deepstack_mergers {
            total = total.saturating_add(mw.byte_len());
        }
        total
    }

    /// Validate every tensor shape against `geom` and `patch_dim`.
    pub fn validate(&self, geom: &VisionGeometry, patch_dim: usize) -> Result<()> {
        let hidden = geom.hidden_size as usize;
        let inter = geom.intermediate_size as usize;
        let out_hidden = geom.out_hidden_size as usize;
        let merge = geom.spatial_merge_size as usize;
        let merged_dim = merge * merge * hidden;

        if self.table_grid_h == 0 || self.table_grid_w == 0 {
            return Err(Sm75Error::InvalidConfig(
                "VisionHostWeights table_grid_h/w must be > 0".to_string(),
            ));
        }
        check_len("patch_embed_weight", self.patch_embed_weight.len(), hidden * patch_dim)?;
        if let Some(ref b) = self.patch_embed_bias {
            check_len("patch_embed_bias", b.len(), hidden)?;
        }
        check_len(
            "pos_table",
            self.pos_table.len(),
            (self.table_grid_h as usize) * (self.table_grid_w as usize) * hidden,
        )?;
        if self.layers.len() != geom.depth as usize {
            return Err(Sm75Error::InvalidConfig(format!(
                "VisionHostWeights has {} layers, expected depth={}",
                self.layers.len(),
                geom.depth
            )));
        }
        for (idx, lw) in self.layers.iter().enumerate() {
            check_len(&format!("blocks.{idx}.norm1.weight"), lw.norm1_weight.len(), hidden)?;
            if let Some(ref b) = lw.norm1_bias {
                check_len(&format!("blocks.{idx}.norm1.bias"), b.len(), hidden)?;
            }
            check_len(
                &format!("blocks.{idx}.attn.qkv.weight"),
                lw.qkv_weight.len(),
                3 * hidden * hidden,
            )?;
            if let Some(ref b) = lw.qkv_bias {
                check_len(&format!("blocks.{idx}.attn.qkv.bias"), b.len(), 3 * hidden)?;
            }
            check_len(
                &format!("blocks.{idx}.attn.proj.weight"),
                lw.proj_weight.len(),
                hidden * hidden,
            )?;
            if let Some(ref b) = lw.proj_bias {
                check_len(&format!("blocks.{idx}.attn.proj.bias"), b.len(), hidden)?;
            }
            check_len(&format!("blocks.{idx}.norm2.weight"), lw.norm2_weight.len(), hidden)?;
            if let Some(ref b) = lw.norm2_bias {
                check_len(&format!("blocks.{idx}.norm2.bias"), b.len(), hidden)?;
            }
            check_len(
                &format!("blocks.{idx}.mlp.linear_fc1.weight"),
                lw.mlp_fc1_weight.len(),
                inter * hidden,
            )?;
            if let Some(ref b) = lw.mlp_fc1_bias {
                check_len(&format!("blocks.{idx}.mlp.linear_fc1.bias"), b.len(), inter)?;
            }
            check_len(
                &format!("blocks.{idx}.mlp.linear_fc2.weight"),
                lw.mlp_fc2_weight.len(),
                hidden * inter,
            )?;
            if let Some(ref b) = lw.mlp_fc2_bias {
                check_len(&format!("blocks.{idx}.mlp.linear_fc2.bias"), b.len(), hidden)?;
            }
        }
        validate_host_merger("merger", &self.merger, hidden, merged_dim, out_hidden)?;
        for &(layer_idx, ref mw) in &self.deepstack_mergers {
            if layer_idx >= geom.depth {
                return Err(Sm75Error::InvalidConfig(format!(
                    "deepstack_mergers layer_idx={layer_idx} >= depth={}",
                    geom.depth
                )));
            }
            validate_host_merger(
                &format!("deepstack_merger[{layer_idx}]"),
                mw,
                hidden,
                merged_dim,
                out_hidden,
            )?;
        }
        for &layer_idx in &geom.deepstack_visual_indexes {
            if !self
                .deepstack_mergers
                .iter()
                .any(|(idx, _)| *idx == layer_idx)
            {
                return Err(Sm75Error::InvalidConfig(format!(
                    "VisionHostWeights missing deepstack_mergers entry for configured deepstack_visual_indexes layer {layer_idx}"
                )));
            }
        }
        Ok(())
    }
}

/// GPU device weights for a single ViT transformer block (`model.visual.blocks.{i}.*`).
#[derive(Debug)]
pub struct VisionLayerWeights {
    pub norm1_weight: DeviceBuffer,
    pub norm1_bias: Option<DeviceBuffer>,
    /// `[3 * hidden_size, hidden_size]` FP16 row-major (`[W_q; W_k; W_v]`).
    pub qkv_weight: DeviceBuffer,
    /// Optional `[3 * hidden_size]` FP16 (`[b_q; b_k; b_v]`).
    pub qkv_bias: Option<DeviceBuffer>,
    /// `[hidden_size, hidden_size]` FP16 row-major.
    pub proj_weight: DeviceBuffer,
    /// Optional `[hidden_size]` FP16.
    pub proj_bias: Option<DeviceBuffer>,
    pub norm2_weight: DeviceBuffer,
    pub norm2_bias: Option<DeviceBuffer>,
    /// `[intermediate_size, hidden_size]` FP16 row-major.
    pub mlp_fc1_weight: DeviceBuffer,
    /// Optional `[intermediate_size]` FP16.
    pub mlp_fc1_bias: Option<DeviceBuffer>,
    /// `[hidden_size, intermediate_size]` FP16 row-major.
    pub mlp_fc2_weight: DeviceBuffer,
    /// Optional `[hidden_size]` FP16.
    pub mlp_fc2_bias: Option<DeviceBuffer>,
}

/// GPU device weights for a `VisionPatchMerger` (`m * m * hidden_size -> out_hidden_size`).
#[derive(Debug)]
pub struct VisionMergerWeights {
    /// `false` for main `merger` (`LayerNorm(hidden_size)` before 2x2 reshape);
    /// `true` for `deepstack_merger_list.{k}` (`LayerNorm(merge^2 * hidden_size)` after reshape).
    pub use_postshuffle_norm: bool,
    pub norm_weight: DeviceBuffer,
    pub norm_bias: Option<DeviceBuffer>,
    /// `[merged_dim, merged_dim]` FP16 row-major (`merged_dim = merge^2 * hidden_size`).
    pub fc1_weight: DeviceBuffer,
    /// Optional `[merged_dim]` FP16.
    pub fc1_bias: Option<DeviceBuffer>,
    /// `[out_hidden_size, merged_dim]` FP16 row-major.
    pub fc2_weight: DeviceBuffer,
    /// Optional `[out_hidden_size]` FP16.
    pub fc2_bias: Option<DeviceBuffer>,
}

/// Complete GPU weight set for `Qwen3VisionTransformer` real-GPU execution.
#[derive(Debug)]
pub struct VisionGpuWeights {
    /// Target CUDA device ordinal where these ViT weights reside (G06 multi-GPU safety).
    pub device_id: i32,
    /// Conv3d patch embed flattened as FP16 `[hidden_size, patch_dim]` row-major.
    pub patch_embed_weight: DeviceBuffer,
    /// Optional `[hidden_size]` FP16 (`patch_embed.proj.bias`).
    pub patch_embed_bias: Option<DeviceBuffer>,
    /// Learned 2D positional embedding table `[table_grid_h, table_grid_w, hidden_size]` FP16.
    pub pos_table: DeviceBuffer,
    pub table_grid_h: u32,
    pub table_grid_w: u32,
    pub layers: Vec<VisionLayerWeights>,
    pub merger: VisionMergerWeights,
    /// Optional per-layer DeepStack patch mergers keyed by ViT layer index.
    pub deepstack_mergers: Vec<(u32, VisionMergerWeights)>,
}

impl VisionLayerWeights {
    /// Total GPU VRAM bytes occupied by this layer's device buffers.
    pub fn byte_len(&self) -> usize {
        let opt = |b: &Option<DeviceBuffer>| b.as_ref().map_or(0, DeviceBuffer::len);
        self.norm1_weight.len()
            + opt(&self.norm1_bias)
            + self.qkv_weight.len()
            + opt(&self.qkv_bias)
            + self.proj_weight.len()
            + opt(&self.proj_bias)
            + self.norm2_weight.len()
            + opt(&self.norm2_bias)
            + self.mlp_fc1_weight.len()
            + opt(&self.mlp_fc1_bias)
            + self.mlp_fc2_weight.len()
            + opt(&self.mlp_fc2_bias)
    }
}

impl VisionMergerWeights {
    /// Total GPU VRAM bytes occupied by this merger's device buffers.
    pub fn byte_len(&self) -> usize {
        let opt = |b: &Option<DeviceBuffer>| b.as_ref().map_or(0, DeviceBuffer::len);
        self.norm_weight.len()
            + opt(&self.norm_bias)
            + self.fc1_weight.len()
            + opt(&self.fc1_bias)
            + self.fc2_weight.len()
            + opt(&self.fc2_bias)
    }
}

impl VisionGpuWeights {
    /// Total GPU VRAM bytes occupied by all device buffers in this weight set.
    pub fn byte_len(&self) -> usize {
        let opt = |b: &Option<DeviceBuffer>| b.as_ref().map_or(0, DeviceBuffer::len);
        let mut total = self.patch_embed_weight.len()
            + opt(&self.patch_embed_bias)
            + self.pos_table.len()
            + self.merger.byte_len();
        for lw in &self.layers {
            total = total.saturating_add(lw.byte_len());
        }
        for (_, mw) in &self.deepstack_mergers {
            total = total.saturating_add(mw.byte_len());
        }
        total
    }

    /// Validate every device buffer byte length against `geom` and `patch_dim`.
    pub fn validate(&self, geom: &VisionGeometry, patch_dim: usize) -> Result<()> {
        let hidden = geom.hidden_size as usize;
        let inter = geom.intermediate_size as usize;
        let out_hidden = geom.out_hidden_size as usize;
        let merge = geom.spatial_merge_size as usize;
        let merged_dim = merge * merge * hidden;

        if self.table_grid_h == 0 || self.table_grid_w == 0 {
            return Err(Sm75Error::InvalidConfig(
                "VisionGpuWeights table_grid_h/w must be > 0".to_string(),
            ));
        }
        check_bytes("patch_embed_weight", self.patch_embed_weight.len(), hidden * patch_dim * 2)?;
        if let Some(ref b) = self.patch_embed_bias {
            check_bytes("patch_embed_bias", b.len(), hidden * 2)?;
        }
        check_bytes(
            "pos_table",
            self.pos_table.len(),
            (self.table_grid_h as usize) * (self.table_grid_w as usize) * hidden * 2,
        )?;
        if self.layers.len() != geom.depth as usize {
            return Err(Sm75Error::InvalidConfig(format!(
                "VisionGpuWeights has {} layers, expected depth={}",
                self.layers.len(),
                geom.depth
            )));
        }
        for (idx, lw) in self.layers.iter().enumerate() {
            check_bytes(&format!("blocks.{idx}.norm1.weight"), lw.norm1_weight.len(), hidden * 2)?;
            if let Some(ref b) = lw.norm1_bias {
                check_bytes(&format!("blocks.{idx}.norm1.bias"), b.len(), hidden * 2)?;
            }
            check_bytes(
                &format!("blocks.{idx}.attn.qkv.weight"),
                lw.qkv_weight.len(),
                3 * hidden * hidden * 2,
            )?;
            if let Some(ref b) = lw.qkv_bias {
                check_bytes(&format!("blocks.{idx}.attn.qkv.bias"), b.len(), 3 * hidden * 2)?;
            }
            check_bytes(
                &format!("blocks.{idx}.attn.proj.weight"),
                lw.proj_weight.len(),
                hidden * hidden * 2,
            )?;
            if let Some(ref b) = lw.proj_bias {
                check_bytes(&format!("blocks.{idx}.attn.proj.bias"), b.len(), hidden * 2)?;
            }
            check_bytes(&format!("blocks.{idx}.norm2.weight"), lw.norm2_weight.len(), hidden * 2)?;
            if let Some(ref b) = lw.norm2_bias {
                check_bytes(&format!("blocks.{idx}.norm2.bias"), b.len(), hidden * 2)?;
            }
            check_bytes(
                &format!("blocks.{idx}.mlp.linear_fc1.weight"),
                lw.mlp_fc1_weight.len(),
                inter * hidden * 2,
            )?;
            if let Some(ref b) = lw.mlp_fc1_bias {
                check_bytes(&format!("blocks.{idx}.mlp.linear_fc1.bias"), b.len(), inter * 2)?;
            }
            check_bytes(
                &format!("blocks.{idx}.mlp.linear_fc2.weight"),
                lw.mlp_fc2_weight.len(),
                hidden * inter * 2,
            )?;
            if let Some(ref b) = lw.mlp_fc2_bias {
                check_bytes(&format!("blocks.{idx}.mlp.linear_fc2.bias"), b.len(), hidden * 2)?;
            }
        }
        validate_gpu_merger("merger", &self.merger, hidden, merged_dim, out_hidden)?;
        for &(layer_idx, ref mw) in &self.deepstack_mergers {
            if layer_idx >= geom.depth {
                return Err(Sm75Error::InvalidConfig(format!(
                    "deepstack_mergers layer_idx={layer_idx} >= depth={}",
                    geom.depth
                )));
            }
            validate_gpu_merger(
                &format!("deepstack_merger[{layer_idx}]"),
                mw,
                hidden,
                merged_dim,
                out_hidden,
            )?;
        }
        for &layer_idx in &geom.deepstack_visual_indexes {
            if !self
                .deepstack_mergers
                .iter()
                .any(|(idx, _)| *idx == layer_idx)
            {
                return Err(Sm75Error::InvalidConfig(format!(
                    "VisionGpuWeights missing deepstack_mergers entry for configured deepstack_visual_indexes layer {layer_idx}"
                )));
            }
        }
        Ok(())
    }

    /// Validate and upload a complete `VisionHostWeights` set into device memory on device 0.
    pub fn upload_from_host(
        runtime: &Arc<CudaRuntime>,
        geom: &VisionGeometry,
        host: &VisionHostWeights,
    ) -> Result<Self> {
        Self::upload_from_host_on_device(runtime, geom, host, 0)
    }

    /// Validate and upload a complete `VisionHostWeights` set into device memory on `device_id`,
    /// explicitly setting the thread-local CUDA device context prior to every allocation/H2D copy.
    pub fn upload_from_host_on_device(
        runtime: &Arc<CudaRuntime>,
        geom: &VisionGeometry,
        host: &VisionHostWeights,
        device_id: i32,
    ) -> Result<Self> {
        let patch_dim = PreprocessConfig::from_geometry(geom).patch_dim();
        host.validate(geom, patch_dim)?;
        runtime.set_device(device_id)?;

        let mut layers = Vec::with_capacity(host.layers.len());
        for lw in &host.layers {
            layers.push(VisionLayerWeights {
                norm1_weight: upload_f16_buf(runtime, &lw.norm1_weight)?,
                norm1_bias: upload_opt_f16_buf(runtime, lw.norm1_bias.as_deref())?,
                qkv_weight: upload_f16_buf(runtime, &lw.qkv_weight)?,
                qkv_bias: upload_opt_f16_buf(runtime, lw.qkv_bias.as_deref())?,
                proj_weight: upload_f16_buf(runtime, &lw.proj_weight)?,
                proj_bias: upload_opt_f16_buf(runtime, lw.proj_bias.as_deref())?,
                norm2_weight: upload_f16_buf(runtime, &lw.norm2_weight)?,
                norm2_bias: upload_opt_f16_buf(runtime, lw.norm2_bias.as_deref())?,
                mlp_fc1_weight: upload_f16_buf(runtime, &lw.mlp_fc1_weight)?,
                mlp_fc1_bias: upload_opt_f16_buf(runtime, lw.mlp_fc1_bias.as_deref())?,
                mlp_fc2_weight: upload_f16_buf(runtime, &lw.mlp_fc2_weight)?,
                mlp_fc2_bias: upload_opt_f16_buf(runtime, lw.mlp_fc2_bias.as_deref())?,
            });
        }

        let merger = upload_merger_weights(runtime, &host.merger)?;
        let mut deepstack_mergers = Vec::with_capacity(host.deepstack_mergers.len());
        for &(layer_idx, ref mw) in &host.deepstack_mergers {
            deepstack_mergers.push((layer_idx, upload_merger_weights(runtime, mw)?));
        }

        Ok(Self {
            device_id,
            patch_embed_weight: upload_f16_buf(runtime, &host.patch_embed_weight)?,
            patch_embed_bias: upload_opt_f16_buf(runtime, host.patch_embed_bias.as_deref())?,
            pos_table: upload_f16_buf(runtime, &host.pos_table)?,
            table_grid_h: host.table_grid_h,
            table_grid_w: host.table_grid_w,
            layers,
            merger,
            deepstack_mergers,
        })
    }
}

/// Build a canonical model/weight identity tag for `VisionEmbedKey`.
pub fn compute_qwen_model_tag(
    geom: &VisionGeometry,
    table_grid_h: u32,
    table_grid_w: u32,
    weight_fingerprint: Option<[u8; 32]>,
) -> String {
    let suffix = match weight_fingerprint {
        Some(fp) => {
            let mut hex = String::with_capacity(16);
            for &b in &fp[..8] {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                hex.push(HEX[(b >> 4) as usize] as char);
                hex.push(HEX[(b & 0x0f) as usize] as char);
            }
            format!("fp={hex}")
        }
        None => "mock".to_string(),
    };
    format!(
        "qwen3_vit:d{}_h{}_o{}_g{}x{}:{suffix}",
        geom.depth, geom.hidden_size, geom.out_hidden_size, table_grid_h, table_grid_w
    )
}

fn hash_u16_slice(hasher: &mut Sha256, label: &[u8], data: &[u16], full: bool) {
    hasher.update(label);
    hasher.update((data.len() as u64).to_le_bytes());
    let bytes = u16_slice_as_bytes(data);
    if full || bytes.len() <= 8192 {
        hasher.update(bytes);
        return;
    }
    // Sample evenly spaced 4 KiB-aligned windows plus head/tail so 1 GiB weights fingerprint in <1 ms.
    let windows = 8usize;
    let win_len = 512usize.min(bytes.len());
    let span = bytes.len() - win_len;
    for w in 0..windows {
        let off = (span * w) / (windows - 1);
        hasher.update(&bytes[off..off + win_len]);
    }
}

fn hash_weights_inner(weights: &VisionHostWeights, full: bool) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(if full {
        b"sm75-qwen-vit-wfp-full-v1:".as_slice()
    } else {
        b"sm75-qwen-vit-wfp-fast-v1:".as_slice()
    });
    hasher.update(weights.table_grid_h.to_le_bytes());
    hasher.update(weights.table_grid_w.to_le_bytes());
    hasher.update((weights.layers.len() as u32).to_le_bytes());
    hasher.update((weights.deepstack_mergers.len() as u32).to_le_bytes());

    let hash_opt = |h: &mut Sha256, label: &[u8], opt: &Option<Vec<u16>>| match opt {
        Some(v) => {
            h.update([1u8]);
            hash_u16_slice(h, label, v, true);
        }
        None => h.update([0u8]),
    };

    hash_u16_slice(&mut hasher, b"pe", &weights.patch_embed_weight, full);
    hash_opt(&mut hasher, b"peb", &weights.patch_embed_bias);
    hash_u16_slice(&mut hasher, b"pos", &weights.pos_table, full);

    for (idx, lw) in weights.layers.iter().enumerate() {
        hasher.update((idx as u32).to_le_bytes());
        hash_u16_slice(&mut hasher, b"n1", &lw.norm1_weight, true);
        hash_opt(&mut hasher, b"n1b", &lw.norm1_bias);
        hash_u16_slice(&mut hasher, b"qkv", &lw.qkv_weight, full);
        hash_opt(&mut hasher, b"qkvb", &lw.qkv_bias);
        hash_u16_slice(&mut hasher, b"pj", &lw.proj_weight, full);
        hash_opt(&mut hasher, b"pjb", &lw.proj_bias);
        hash_u16_slice(&mut hasher, b"n2", &lw.norm2_weight, true);
        hash_opt(&mut hasher, b"n2b", &lw.norm2_bias);
        hash_u16_slice(&mut hasher, b"fc1", &lw.mlp_fc1_weight, full);
        hash_opt(&mut hasher, b"fc1b", &lw.mlp_fc1_bias);
        hash_u16_slice(&mut hasher, b"fc2", &lw.mlp_fc2_weight, full);
        hash_opt(&mut hasher, b"fc2b", &lw.mlp_fc2_bias);
    }

    let hash_merger = |h: &mut Sha256, tag: &[u8], mw: &VisionMergerHostWeights| {
        h.update(tag);
        h.update([u8::from(mw.use_postshuffle_norm)]);
        hash_u16_slice(h, b"mn", &mw.norm_weight, true);
        hash_opt(h, b"mnb", &mw.norm_bias);
        hash_u16_slice(h, b"mfc1", &mw.fc1_weight, full);
        hash_opt(h, b"mfc1b", &mw.fc1_bias);
        hash_u16_slice(h, b"mfc2", &mw.fc2_weight, full);
        hash_opt(h, b"mfc2b", &mw.fc2_bias);
    };

    hash_merger(&mut hasher, b"merger", &weights.merger);
    for &(layer_idx, ref mw) in &weights.deepstack_mergers {
        hasher.update(layer_idx.to_le_bytes());
        hash_merger(&mut hasher, b"ds", mw);
    }
    hasher.finalize().into()
}

/// Compute a full SHA-256 fingerprint over every tensor byte in `VisionHostWeights`.
pub fn compute_host_weights_fingerprint(weights: &VisionHostWeights) -> [u8; 32] {
    hash_weights_inner(weights, true)
}

/// Compute a fast fingerprint over `VisionHostWeights`: full SHA-256 when `<= 16 MiB`, or full
/// shapes/norms/biases + evenly sampled pages across large matrices when `> 16 MiB`.
pub fn compute_fast_weights_fingerprint(weights: &VisionHostWeights) -> [u8; 32] {
    let full = weights.byte_len() <= FULL_FINGERPRINT_MAX_BYTES;
    hash_weights_inner(weights, full)
}

struct QwenEphemeralGpuCtx {
    runtime: Arc<CudaRuntime>,
    aot: Arc<Sm75AotLibrary>,
    device_id: i32,
    arena_bytes: usize,
    /// Serializes transient GPU uploads so concurrent cache misses never double-allocate VRAM.
    upload_lock: Mutex<()>,
}

struct VisionGpuBackend {
    device_id: i32,
    runtime: Arc<CudaRuntime>,
    aot: Arc<Sm75AotLibrary>,
    stream: CudaStream,
    cublas: Mutex<CublasHandle>,
    arena: Mutex<StaticArena>,
    weights: VisionGpuWeights,
}

/// Pure-Rust + SM75-AOT Qwen4 / Qwen3.8 Vision Transformer supporting up to `MAX_VISION_IMAGES`
/// (128) images per prompt, `SM75_VISION=ephemeral|resident|0` residency lifecycle, and
/// `VisionEmbedCache` reuse with O(1) host-RAM micro-batch streaming.
pub struct Qwen3VisionTransformer {
    geometry: VisionGeometry,
    preprocess: PreprocessConfig,
    video_preprocess: VideoPreprocessConfig,
    max_images_per_prompt: u32,
    pos_table_grid_h: u32,
    pos_table_grid_w: u32,
    rope_theta: f64,
    norm_eps: f32,
    residency_mode: VisionResidencyMode,
    gpu: Mutex<Option<VisionGpuBackend>>,
    gpu_resident_real_cuda: AtomicBool,
    ephemeral_ctx: Option<QwenEphemeralGpuCtx>,
    host_weights: Option<Arc<VisionHostWeights>>,
    embed_cache: Option<Arc<VisionEmbedCache>>,
    model_tag: Option<String>,
    weights_fingerprint: Option<[u8; 32]>,
    resident_gpu_bytes: AtomicUsize,
    ephemeral_active_bytes: AtomicUsize,
    ephemeral_peak_bytes: AtomicUsize,
}

impl std::fmt::Debug for Qwen3VisionTransformer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen3VisionTransformer")
            .field("geometry", &self.geometry)
            .field("preprocess", &self.preprocess)
            .field("max_images_per_prompt", &self.max_images_per_prompt)
            .field("pos_table_grid", &(self.pos_table_grid_h, self.pos_table_grid_w))
            .field("residency_mode", &self.residency_mode)
            .field("gpu_enabled", &self.is_gpu_enabled())
            .field("host_weights_loaded", &self.host_weights.is_some())
            .field("resident_gpu_bytes", &self.resident_gpu_bytes())
            .field("active_ephemeral_bytes", &self.active_ephemeral_bytes())
            .field("cache_attached", &self.embed_cache.is_some())
            .finish()
    }
}

impl Qwen3VisionTransformer {
    /// Create a new `Qwen3VisionTransformer` for the given `VisionGeometry`.
    /// Defaults to deterministic CPU/mock execution until `with_gpu_backend` or `with_host_weights` is attached.
    pub fn new(geometry: VisionGeometry) -> Result<Self> {
        if geometry.depth == 0 {
            return Err(Sm75Error::InvalidConfig(
                "VisionGeometry.depth must be > 0".to_string(),
            ));
        }
        if geometry.hidden_size == 0
            || geometry.num_heads == 0
            || geometry.hidden_size % geometry.num_heads != 0
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "VisionGeometry hidden_size={} must be positive and divisible by num_heads={}",
                geometry.hidden_size, geometry.num_heads
            )));
        }
        let head_dim = geometry.head_dim();
        if head_dim == 0 || head_dim % 4 != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "VisionGeometry head_dim={head_dim} must be > 0 and divisible by 4 for 2D RoPE"
            )));
        }
        if geometry.patch_size == 0
            || geometry.spatial_merge_size == 0
            || geometry.temporal_patch_size == 0
            || geometry.out_hidden_size == 0
            || geometry.intermediate_size == 0
        {
            return Err(Sm75Error::InvalidConfig(
                "VisionGeometry patch/merge/temporal/output/intermediate sizes must be > 0"
                    .to_string(),
            ));
        }
        for (i, &idx) in geometry.deepstack_visual_indexes.iter().enumerate() {
            if idx >= geometry.depth {
                return Err(Sm75Error::InvalidConfig(format!(
                    "VisionGeometry.deepstack_visual_indexes contains {idx} >= depth {}",
                    geometry.depth
                )));
            }
            if geometry.deepstack_visual_indexes[..i].contains(&idx) {
                return Err(Sm75Error::InvalidConfig(format!(
                    "VisionGeometry.deepstack_visual_indexes contains duplicate layer {idx}"
                )));
            }
        }
        let preprocess = PreprocessConfig::from_geometry(&geometry);
        let video_preprocess = VideoPreprocessConfig::from_geometry(&geometry);
        Ok(Self {
            geometry,
            preprocess,
            video_preprocess,
            max_images_per_prompt: MAX_VISION_IMAGES,
            pos_table_grid_h: DEFAULT_POS_TABLE_GRID,
            pos_table_grid_w: DEFAULT_POS_TABLE_GRID,
            rope_theta: DEFAULT_VIT_ROPE_THETA,
            norm_eps: DEFAULT_VIT_NORM_EPS,
            residency_mode: VisionResidencyMode::Ephemeral,
            gpu: Mutex::new(None),
            gpu_resident_real_cuda: AtomicBool::new(false),
            ephemeral_ctx: None,
            host_weights: None,
            embed_cache: None,
            model_tag: None,
            weights_fingerprint: None,
            resident_gpu_bytes: AtomicUsize::new(0),
            ephemeral_active_bytes: AtomicUsize::new(0),
            ephemeral_peak_bytes: AtomicUsize::new(0),
        })
    }

    /// Construct from a HuggingFace `config.json` string (supporting Qwen4 `2048` & Qwen3.8 `5120`).
    pub fn from_config_json(config_json: &str) -> Result<Self> {
        let (geom, grid_h, grid_w) = parse_vision_geometry_from_config_json(config_json)?;
        Self::new(geom)?.with_pos_table_grid(grid_h, grid_w)
    }

    /// Default Qwen4-35B-A3B ViT (`depth=27, hidden=1152, inter=4304, heads=16, head_dim=72, out=2048`).
    pub fn qwen4_default() -> Result<Self> {
        Self::new(VisionGeometry::qwen_default(2048))
    }

    /// Default Qwen3.8-27B ViT (`depth=27, hidden=1152, inter=4304, heads=16, head_dim=72, out=5120`).
    pub fn qwen38_default() -> Result<Self> {
        Self::new(VisionGeometry::qwen_default(5120))
    }

    pub fn with_preprocess(mut self, preprocess: PreprocessConfig) -> Self {
        self.preprocess = preprocess;
        self
    }

    pub fn with_video_preprocess(mut self, video_preprocess: VideoPreprocessConfig) -> Self {
        self.video_preprocess = video_preprocess;
        self
    }

    /// Apply optional `<model_dir>/video_preprocessor_config.json` overrides if present on disk.
    pub fn with_optional_video_preprocessor_dir(mut self, model_dir: impl AsRef<Path>) -> Self {
        self.video_preprocess = load_video_preprocess_config(model_dir, &self.geometry);
        self
    }

    pub fn with_max_images(mut self, max_images: u32) -> Result<Self> {
        if max_images == 0 || max_images > MAX_VISION_IMAGES {
            return Err(Sm75Error::InvalidConfig(format!(
                "max_images_per_prompt={max_images} must be in [1, {MAX_VISION_IMAGES}]"
            )));
        }
        self.max_images_per_prompt = max_images;
        Ok(self)
    }

    pub fn with_pos_table_grid(mut self, table_grid_h: u32, table_grid_w: u32) -> Result<Self> {
        if table_grid_h == 0 || table_grid_w == 0 {
            return Err(Sm75Error::InvalidConfig(
                "pos_table_grid dimensions must be > 0".to_string(),
            ));
        }
        self.pos_table_grid_h = table_grid_h;
        self.pos_table_grid_w = table_grid_w;
        Ok(self)
    }

    /// Set the GPU VRAM residency mode (`Ephemeral`, `Resident`, or `Disabled`).
    pub fn with_residency_mode(mut self, mode: VisionResidencyMode) -> Self {
        self.residency_mode = mode;
        self
    }

    /// Attach a content-hashed `VisionEmbedCache` to skip redundant ViT computation and GPU uploads.
    pub fn with_embed_cache(mut self, cache: Arc<VisionEmbedCache>) -> Self {
        self.embed_cache = Some(cache);
        self
    }

    /// Override the model/checkpoint identity tag included in `VisionEmbedKey`.
    pub fn with_model_tag(mut self, tag: impl Into<String>) -> Self {
        self.model_tag = Some(tag.into());
        self
    }

    /// Attach real host FP16 weights for exact real-weight CPU execution (bit-exact reference
    /// matching the SM75 GPU pipeline).
    pub fn with_host_weights(self, weights: VisionHostWeights) -> Result<Self> {
        self.with_host_weights_arc(Arc::new(weights))
    }

    /// Attach shared `Arc<VisionHostWeights>` without copying large weight buffers.
    pub fn with_host_weights_arc(mut self, weights: Arc<VisionHostWeights>) -> Result<Self> {
        weights.validate(&self.geometry, self.preprocess.patch_dim())?;
        self.pos_table_grid_h = weights.table_grid_h;
        self.pos_table_grid_w = weights.table_grid_w;
        self.weights_fingerprint = Some(compute_fast_weights_fingerprint(&weights));
        self.host_weights = Some(weights);
        Ok(self)
    }

    /// Configure `SM75_VISION=ephemeral` GPU execution with **0 bytes** GPU VRAM allocated at rest.
    ///
    /// Weights stay resident in host CPU RAM; on a cache-miss media request they are uploaded to
    /// `device_id` inside an RAII `EphemeralScopeGuard`, executed through ViT + DeepStack, cached,
    /// and freed immediately on return/error/panic.
    pub fn with_ephemeral_gpu_backend(
        mut self,
        runtime: Arc<CudaRuntime>,
        aot: Arc<Sm75AotLibrary>,
        host_weights: Arc<VisionHostWeights>,
        arena_bytes: usize,
        device_id: i32,
    ) -> Result<Self> {
        host_weights.validate(&self.geometry, self.preprocess.patch_dim())?;
        self.pos_table_grid_h = host_weights.table_grid_h;
        self.pos_table_grid_w = host_weights.table_grid_w;
        self.weights_fingerprint = Some(compute_fast_weights_fingerprint(&host_weights));
        self.host_weights = Some(host_weights);
        self.ephemeral_ctx = Some(QwenEphemeralGpuCtx {
            runtime,
            aot,
            device_id,
            arena_bytes: effective_vit_arena_bytes(&self.geometry, arena_bytes),
            upload_lock: Mutex::new(()),
        });
        self.residency_mode = VisionResidencyMode::Ephemeral;
        self.gpu = Mutex::new(None);
        self.gpu_resident_real_cuda.store(false, Ordering::Release);
        self.resident_gpu_bytes.store(0, Ordering::Release);
        Ok(self)
    }

    /// Unified mode-aware GPU backend initializer for `SM75_VISION=ephemeral|resident|0`.
    ///
    /// - `Ephemeral`: keeps weights in CPU RAM (**0 bytes VRAM idle**).
    /// - `Resident`: uploads eager GPU weights + `StaticArena` on `device_id` and drops the extra
    ///   host copy after computing the cache key fingerprint.
    /// - `Disabled`: skips both host retention and GPU allocation (**0 bytes VRAM**).
    pub fn with_gpu_backend_for_mode(
        mut self,
        mode: VisionResidencyMode,
        runtime: Arc<CudaRuntime>,
        aot: Arc<Sm75AotLibrary>,
        host_weights: Arc<VisionHostWeights>,
        arena_bytes: usize,
        device_id: i32,
    ) -> Result<Self> {
        match mode {
            VisionResidencyMode::Disabled => {
                self.residency_mode = VisionResidencyMode::Disabled;
                self.ephemeral_ctx = None;
                self.host_weights = None;
                self.gpu = Mutex::new(None);
                self.gpu_resident_real_cuda.store(false, Ordering::Release);
                self.resident_gpu_bytes.store(0, Ordering::Release);
                Ok(self)
            }
            VisionResidencyMode::Ephemeral => {
                self.with_ephemeral_gpu_backend(runtime, aot, host_weights, arena_bytes, device_id)
            }
            VisionResidencyMode::Resident => {
                host_weights.validate(&self.geometry, self.preprocess.patch_dim())?;
                self.weights_fingerprint = Some(compute_fast_weights_fingerprint(&host_weights));
                let gpu_weights = VisionGpuWeights::upload_from_host_on_device(
                    &runtime,
                    &self.geometry,
                    &host_weights,
                    device_id,
                )?;
                drop(host_weights);
                self.with_gpu_backend_on_device(runtime, aot, gpu_weights, arena_bytes, device_id)
            }
        }
    }

    /// Attach a real SM75 GPU backend (`CudaRuntime` + `Sm75AotLibrary` + pre-loaded device weights)
    /// backed by a pre-allocated `StaticArena` (ZERO dynamic `cudaMalloc` during ViT forward) on device 0.
    pub fn with_gpu_backend(
        self,
        runtime: Arc<CudaRuntime>,
        aot: Arc<Sm75AotLibrary>,
        weights: VisionGpuWeights,
        arena_bytes: usize,
    ) -> Result<Self> {
        let dev = weights.device_id;
        self.with_gpu_backend_on_device(runtime, aot, weights, arena_bytes, dev)
    }

    /// Attach a real SM75 GPU backend bound explicitly to `device_id`, setting the CUDA device
    /// context before creating streams, cuBLAS handles, and the `StaticArena` (G06).
    pub fn with_gpu_backend_on_device(
        mut self,
        runtime: Arc<CudaRuntime>,
        aot: Arc<Sm75AotLibrary>,
        weights: VisionGpuWeights,
        arena_bytes: usize,
        device_id: i32,
    ) -> Result<Self> {
        weights.validate(&self.geometry, self.preprocess.patch_dim())?;
        if weights.device_id != device_id {
            return Err(Sm75Error::InvalidConfig(format!(
                "VisionGpuWeights device_id={} does not match requested backend device_id={device_id}",
                weights.device_id
            )));
        }
        runtime.set_device(device_id)?;
        let stream = runtime.create_stream()?;
        let cublas = runtime.create_cublas()?;
        cublas.set_stream(&stream)?;
        let arena = StaticArena::new(&runtime, arena_bytes.max(1024 * 1024))?;
        let resident_bytes = weights.byte_len().saturating_add(arena.capacity_bytes());
        let is_real = runtime.backend() == CudaBackend::RealCuda;
        self.pos_table_grid_h = weights.table_grid_h;
        self.pos_table_grid_w = weights.table_grid_w;
        self.residency_mode = VisionResidencyMode::Resident;
        self.ephemeral_ctx = None;
        self.gpu_resident_real_cuda.store(is_real, Ordering::Release);
        self.resident_gpu_bytes.store(resident_bytes, Ordering::Release);
        self.gpu = Mutex::new(Some(VisionGpuBackend {
            device_id,
            runtime,
            aot,
            stream,
            cublas: Mutex::new(cublas),
            arena: Mutex::new(arena),
            weights,
        }));
        Ok(self)
    }

    #[inline]
    pub fn geometry(&self) -> &VisionGeometry {
        &self.geometry
    }

    #[inline]
    pub fn preprocess_config(&self) -> &PreprocessConfig {
        &self.preprocess
    }

    #[inline]
    pub fn video_preprocess_config(&self) -> &VideoPreprocessConfig {
        &self.video_preprocess
    }

    #[inline]
    pub fn pos_table_grid(&self) -> (u32, u32) {
        (self.pos_table_grid_h, self.pos_table_grid_w)
    }

    #[inline]
    pub fn residency_mode(&self) -> VisionResidencyMode {
        self.residency_mode
    }

    #[inline]
    pub fn embed_cache(&self) -> Option<&Arc<VisionEmbedCache>> {
        self.embed_cache.as_ref()
    }

    /// Canonical model/weight identity tag used in `VisionEmbedKey`.
    pub fn model_tag(&self) -> String {
        if let Some(ref tag) = self.model_tag {
            return tag.clone();
        }
        compute_qwen_model_tag(
            &self.geometry,
            self.pos_table_grid_h,
            self.pos_table_grid_w,
            self.weights_fingerprint,
        )
    }

    /// Returns true if a resident or ephemeral real SM75 GPU execution backend is attached.
    #[inline]
    pub fn is_gpu_enabled(&self) -> bool {
        self.gpu_resident_real_cuda.load(Ordering::Acquire)
            || self
                .ephemeral_ctx
                .as_ref()
                .is_some_and(|c| c.runtime.backend() == CudaBackend::RealCuda)
    }

    /// Returns true if real host FP16 weights are attached for CPU reference or ephemeral upload.
    #[inline]
    pub fn has_host_weights(&self) -> bool {
        self.host_weights.is_some()
    }

    /// Host RAM bytes occupied by retained FP16 weights.
    #[inline]
    pub fn host_weight_bytes(&self) -> usize {
        self.host_weights.as_ref().map_or(0, |w| w.byte_len())
    }

    /// Persistent GPU VRAM bytes held by resident weights + arena (`0` in `Ephemeral`/`Disabled`).
    #[inline]
    pub fn resident_gpu_bytes(&self) -> usize {
        self.resident_gpu_bytes.load(Ordering::Acquire)
    }

    /// Live transient GPU VRAM bytes currently allocated during an in-flight ephemeral encode
    /// (strictly `0` whenever idle).
    #[inline]
    pub fn active_ephemeral_bytes(&self) -> usize {
        self.ephemeral_active_bytes.load(Ordering::Acquire)
    }

    /// Peak transient GPU VRAM bytes observed across ephemeral encode calls.
    #[inline]
    pub fn peak_ephemeral_bytes(&self) -> usize {
        self.ephemeral_peak_bytes.load(Ordering::Acquire)
    }

    /// Release any resident GPU backend weights + arena, returning `resident_gpu_bytes()` to `0`.
    pub fn release_gpu_weights(&self) {
        if let Ok(mut guard) = self.gpu.lock() {
            guard.take();
        }
        self.gpu_resident_real_cuda.store(false, Ordering::Release);
        self.resident_gpu_bytes.store(0, Ordering::Release);
    }

    /// Encode images through an explicit `VisionEmbedCache`, avoiding preprocessing and GPU upload
    /// on cache hits and deduplicating repeated misses within the same batch.
    pub fn encode_images_with_cache(
        &self,
        images: &[DecodedImage],
        cache: &VisionEmbedCache,
    ) -> Result<VisionBatch> {
        validate_image_count(images.len(), self.max_images_per_prompt)?;
        if images.is_empty() {
            return Ok(VisionBatch::default());
        }
        if !self.residency_mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "Qwen vision encoder is disabled (SM75_VISION=0)".to_string(),
            ));
        }
        if !cache.is_enabled() {
            return self.encode_images_uncached(images);
        }

        let geom_digest = compute_qwen_geom_digest(
            &self.geometry,
            &self.preprocess,
            self.pos_table_grid_h,
            self.pos_table_grid_w,
            self.rope_theta,
            self.norm_eps,
        );
        let model_tag = self.model_tag();
        let out_hidden = self.geometry.out_hidden_size as usize;
        let expected_taps = self.geometry.deepstack_visual_indexes.len();

        let mut slots: Vec<Option<Arc<CachedVisionOutput>>> = vec![None; images.len()];
        let mut hashes: Vec<[u8; 32]> = Vec::with_capacity(images.len());
        let mut keys: Vec<VisionEmbedKey> = Vec::with_capacity(images.len());
        let mut unique_miss_idx: Vec<usize> = Vec::new();
        let mut miss_key_to_unique: HashMap<[u8; 32], usize> = HashMap::new();
        let mut slot_to_unique: Vec<Option<usize>> = vec![None; images.len()];

        for (i, img) in images.iter().enumerate() {
            let content_hash = compute_decoded_image_hash(img)
                .map_err(|e| Sm75Error::Vision(format!("image[{i}] hash: {e}")))?;
            let key = VisionEmbedKey::new(content_hash, geom_digest, model_tag.clone());
            if let Some(hit) = cache.get(&key) {
                let valid_main =
                    hit.patch_embeds_f16.len() == (hit.num_merged_tokens as usize) * out_hidden;
                let valid_taps = hit.deepstack_embeds.len() == expected_taps
                    && hit
                        .deepstack_embeds
                        .iter()
                        .all(|t| t.len() == (hit.num_merged_tokens as usize) * out_hidden);
                if valid_main && valid_taps {
                    slots[i] = Some(hit);
                    hashes.push(content_hash);
                    keys.push(key);
                    continue;
                }
            }
            let u_pos = *miss_key_to_unique.entry(content_hash).or_insert_with(|| {
                let next = unique_miss_idx.len();
                unique_miss_idx.push(i);
                next
            });
            slot_to_unique[i] = Some(u_pos);
            hashes.push(content_hash);
            keys.push(key);
        }

        if !unique_miss_idx.is_empty() {
            let ds_layer_indexes = self.geometry.deepstack_visual_indexes.clone();
            let mut unique_cached: Vec<Arc<CachedVisionOutput>> =
                Vec::with_capacity(unique_miss_idx.len());
            let mut miss_cursor = 0usize;
            let mut store_chunk =
                |chunk: &[PreprocessedImage],
                 chunk_final: Vec<u16>,
                 chunk_ds: Vec<Vec<u16>>|
                 -> Result<()> {
                    let mut tok_cursor = 0usize;
                    for pre in chunk {
                        let orig_idx = unique_miss_idx[miss_cursor];
                        miss_cursor += 1;
                        let n_tok = pre.num_merged_tokens as usize;
                        let start = tok_cursor * out_hidden;
                        let end = (tok_cursor + n_tok) * out_hidden;
                        let main = chunk_final[start..end].to_vec();
                        let ds_taps: Vec<Vec<u16>> = chunk_ds
                            .iter()
                            .map(|data| data[start..end].to_vec())
                            .collect();
                        let cached = Arc::new(
                            CachedVisionOutput::new(main, pre.grid_thw, pre.num_merged_tokens)
                                .with_deepstack(ds_taps, ds_layer_indexes.clone()),
                        );
                        let _ = cache.insert_arc(keys[orig_idx].clone(), Arc::clone(&cached));
                        unique_cached.push(cached);
                        tok_cursor += n_tok;
                    }
                    Ok(())
                };

            let mut encoded_on_gpu = false;
            if self.gpu_resident_real_cuda.load(Ordering::Acquire) {
                let guard = self.gpu.lock().map_err(|_| {
                    Sm75Error::Internal(
                        "Qwen3VisionTransformer GPU backend mutex poisoned".to_string(),
                    )
                })?;
                if let Some(ref gpu) = *guard {
                    if gpu.runtime.backend() == CudaBackend::RealCuda {
                        gpu.runtime.set_device(gpu.device_id)?;
                        tracing::debug!(
                            num_images = unique_miss_idx.len(),
                            depth = self.geometry.depth,
                            backend = "sm75_gpu_resident",
                            "streaming multimodal vision cache misses"
                        );
                        self.encode_images_gpu_streaming_with_cb(
                            gpu,
                            images,
                            &unique_miss_idx,
                            &mut store_chunk,
                        )?;
                        encoded_on_gpu = true;
                    }
                }
            }
            if !encoded_on_gpu {
                if let Some(ref ctx) = self.ephemeral_ctx {
                    if ctx.runtime.backend() == CudaBackend::RealCuda {
                        if let Some(ref hw) = self.host_weights {
                            tracing::debug!(
                                num_images = unique_miss_idx.len(),
                                depth = self.geometry.depth,
                                backend = "sm75_gpu_ephemeral",
                                "streaming multimodal vision cache misses"
                            );
                            self.encode_images_ephemeral_gpu_streaming_with_cb(
                                ctx,
                                hw,
                                images,
                                &unique_miss_idx,
                                &mut store_chunk,
                            )?;
                            encoded_on_gpu = true;
                        }
                    }
                }
            }
            if !encoded_on_gpu {
                let backend_label = if self.host_weights.is_some() {
                    "cpu_real_weights"
                } else {
                    "cpu_mock"
                };
                tracing::debug!(
                    num_images = unique_miss_idx.len(),
                    depth = self.geometry.depth,
                    backend = backend_label,
                    "streaming multimodal vision cache misses"
                );
                for &orig_idx in &unique_miss_idx {
                    let pre = preprocess_image(&images[orig_idx], &self.preprocess).map_err(
                        |e| Sm75Error::Vision(format!("preprocess image[{orig_idx}]: {e}")),
                    )?;
                    let single_batch = if let Some(ref hw) = self.host_weights {
                        self.encode_images_real_cpu(hw, std::slice::from_ref(&pre))?
                    } else {
                        self.encode_images_cpu(std::slice::from_ref(&pre))?
                    };
                    let grid = pre.grid_thw;
                    let n_tok = pre.num_merged_tokens;
                    drop(pre);
                    let ds_taps: Vec<Vec<u16>> = single_batch
                        .deepstack_embeds
                        .into_iter()
                        .map(|(_, data)| data)
                        .collect();
                    let cached = Arc::new(
                        CachedVisionOutput::new(single_batch.patch_embeds_f16, grid, n_tok)
                            .with_deepstack(ds_taps, ds_layer_indexes.clone()),
                    );
                    let _ = cache.insert_arc(keys[orig_idx].clone(), Arc::clone(&cached));
                    unique_cached.push(cached);
                }
            }

            for (i, u_opt) in slot_to_unique.into_iter().enumerate() {
                if let Some(u_pos) = u_opt {
                    slots[i] = Some(Arc::clone(&unique_cached[u_pos]));
                }
            }
        }

        let mut grid_thw = Vec::with_capacity(images.len());
        let mut tokens_per_image = Vec::with_capacity(images.len());
        let mut total_tokens = 0usize;
        for s in &slots {
            let entry = s.as_ref().ok_or_else(|| {
                Sm75Error::Internal("vision embed cache assembly missing slot".to_string())
            })?;
            grid_thw.push(entry.grid_thw);
            tokens_per_image.push(entry.num_merged_tokens);
            total_tokens += entry.num_merged_tokens as usize;
        }

        let mut patch_embeds_f16 = Vec::with_capacity(total_tokens * out_hidden);
        let mut deepstack_embeds: Vec<(u32, Vec<u16>)> = self
            .geometry
            .deepstack_visual_indexes
            .iter()
            .map(|&layer_idx| (layer_idx, Vec::with_capacity(total_tokens * out_hidden)))
            .collect();

        for entry in slots.iter().flatten() {
            patch_embeds_f16.extend_from_slice(&entry.patch_embeds_f16);
            for (tap_pos, tap) in entry.deepstack_embeds.iter().enumerate() {
                deepstack_embeds[tap_pos].1.extend_from_slice(tap);
            }
        }

        let mrope_pos_ids =
            build_vision_only_mrope_3d_positions(&grid_thw, self.geometry.spatial_merge_size)?;

        Ok(VisionBatch {
            num_images: images.len() as u32,
            tokens_per_image,
            grid_thw,
            patch_embeds_f16,
            deepstack_embeds,
            mrope_pos_ids,
            mrope_position_delta: 0,
            mm_block_hashes: hashes,
        })
    }

    /// Encode images through an explicit cache and attach full mixed text + image 3D MRoPE IDs.
    pub fn encode_images_with_prompt_and_cache(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
        image_token_id: u32,
        vision_start_token_id: u32,
        cache: &VisionEmbedCache,
    ) -> Result<VisionBatch> {
        let mut batch = self.encode_images_with_cache(images, cache)?;
        batch.mrope_pos_ids = build_mrope_3d_positions(
            token_ids,
            image_token_id,
            vision_start_token_id,
            &batch.grid_thw,
            self.geometry.spatial_merge_size,
        )?;
        batch.mrope_position_delta = compute_mrope_position_delta(&batch.mrope_pos_ids);
        Ok(batch)
    }

    /// Encode images through an explicit cache and return `(VisionBatch, mrope_position_delta)`.
    pub fn encode_images_with_prompt_and_delta_and_cache(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
        image_token_id: u32,
        vision_start_token_id: u32,
        cache: &VisionEmbedCache,
    ) -> Result<(VisionBatch, i32)> {
        let mut batch = self.encode_images_with_cache(images, cache)?;
        let (pos_ids, delta) = build_mrope_3d_positions_with_delta(
            token_ids,
            image_token_id,
            vision_start_token_id,
            &batch.grid_thw,
            self.geometry.spatial_merge_size,
        )?;
        batch.mrope_pos_ids = pos_ids;
        batch.mrope_position_delta = delta;
        Ok((batch, delta))
    }

    /// Encode an ordered mixed slice of still images and decoded videos in exact reading order,
    /// using `self.embed_cache` when attached and streaming all misses through the O(1) GPU
    /// micro-batch arena.
    pub fn encode_media_slices(
        &self,
        media: &[MediaInput],
        video_cfg: &VideoPreprocessConfig,
    ) -> Result<VisionBatch> {
        self.encode_media_internal(
            MediaStorage::Borrowed(media),
            video_cfg,
            self.embed_cache.as_deref(),
        )
    }

    /// Encode an ordered mixed slice of still images and decoded videos through an explicit
    /// `VisionEmbedCache` (using `pair_hash` for frame-pair reuse).
    pub fn encode_media_slices_with_cache(
        &self,
        media: &[MediaInput],
        video_cfg: &VideoPreprocessConfig,
        cache: &VisionEmbedCache,
    ) -> Result<VisionBatch> {
        self.encode_media_internal(MediaStorage::Borrowed(media), video_cfg, Some(cache))
    }

    /// Encode owned `Vec<MediaInput>` through an optional `VisionEmbedCache`, releasing host RGB
    /// frame buffers immediately after each slice/chunk is consumed so 64-128 frame videos keep
    /// both host RAM and GPU VRAM bounded.
    pub fn encode_media_owned_with_cache(
        &self,
        media: Vec<MediaInput>,
        video_cfg: &VideoPreprocessConfig,
        cache: Option<&VisionEmbedCache>,
    ) -> Result<VisionBatch> {
        let effective_cache = cache.or(self.embed_cache.as_deref());
        self.encode_media_internal(MediaStorage::Owned(media), video_cfg, effective_cache)
    }

    /// Encode mixed media and attach full prompt 3D MRoPE positions matching any pad token in
    /// `pad_token_ids` (e.g. `&[sp.image_pad, sp.video_pad]`) together with `mrope_position_delta`.
    pub fn encode_media_with_prompt_and_delta(
        &self,
        media: &[MediaInput],
        video_cfg: &VideoPreprocessConfig,
        token_ids: &[u32],
        pad_token_ids: &[u32],
        vision_start_id: u32,
        cache: Option<&VisionEmbedCache>,
    ) -> Result<(VisionBatch, i32)> {
        let effective_cache = cache.or(self.embed_cache.as_deref());
        let mut batch =
            self.encode_media_internal(MediaStorage::Borrowed(media), video_cfg, effective_cache)?;
        let (pos_ids, delta) = build_mrope_3d_positions_with_delta_multi(
            token_ids,
            pad_token_ids,
            vision_start_id,
            &batch.grid_thw,
            self.geometry.spatial_merge_size,
        )?;
        batch.mrope_pos_ids = pos_ids;
        batch.mrope_position_delta = delta;
        Ok((batch, delta))
    }

    fn encode_media_internal(
        &self,
        mut storage: MediaStorage<'_>,
        video_cfg: &VideoPreprocessConfig,
        cache: Option<&VisionEmbedCache>,
    ) -> Result<VisionBatch> {
        if storage.as_slice().is_empty() {
            return Ok(VisionBatch::default());
        }
        if !self.residency_mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "Qwen vision encoder is disabled (SM75_VISION=0)".to_string(),
            ));
        }

        let mut num_still_images = 0usize;
        let mut num_videos = 0usize;
        for item in storage.as_slice() {
            match item {
                MediaInput::Image(_) => num_still_images += 1,
                MediaInput::Video(_) => num_videos += 1,
            }
        }
        validate_image_count(num_still_images, self.max_images_per_prompt)?;
        validate_video_count(num_videos, MAX_CONFIG_VIDEOS_PER_PROMPT)?;
        if num_videos > 0
            && (video_cfg.patch_size != self.geometry.patch_size
                || video_cfg.merge_size != self.geometry.spatial_merge_size
                || video_cfg.temporal_patch_size != self.geometry.temporal_patch_size)
        {
            return Err(Sm75Error::Vision(format!(
                "VideoPreprocessConfig (patch={}, merge={}, temporal={}) does not match VisionGeometry (patch={}, merge={}, temporal={})",
                video_cfg.patch_size,
                video_cfg.merge_size,
                video_cfg.temporal_patch_size,
                self.geometry.patch_size,
                self.geometry.spatial_merge_size,
                self.geometry.temporal_patch_size
            )));
        }

        let img_geom_digest = compute_qwen_geom_digest(
            &self.geometry,
            &self.preprocess,
            self.pos_table_grid_h,
            self.pos_table_grid_w,
            self.rope_theta,
            self.norm_eps,
        );
        let vid_geom_digest = compute_qwen_video_geom_digest(
            &self.geometry,
            video_cfg,
            self.pos_table_grid_h,
            self.pos_table_grid_w,
            self.rope_theta,
            self.norm_eps,
        );
        let model_tag = self.model_tag();
        let out_hidden = self.geometry.out_hidden_size as usize;
        let expected_taps = self.geometry.deepstack_visual_indexes.len();

        let mut planned: Vec<PlannedMediaSlice> = Vec::new();
        for (media_idx, item) in storage.as_slice().iter().enumerate() {
            match item {
                MediaInput::Image(img) => {
                    let content_hash = compute_decoded_image_hash(img)
                        .map_err(|e| Sm75Error::Vision(format!("media[{media_idx}] image hash: {e}")))?;
                    let key = VisionEmbedKey::new(content_hash, img_geom_digest, model_tag.clone());
                    planned.push(PlannedMediaSlice::Image {
                        media_idx,
                        content_hash,
                        key,
                    });
                }
                MediaInput::Video(vid) => {
                    let plan = plan_video_frames(vid, video_cfg)
                        .map_err(|e| Sm75Error::Vision(format!("media[{media_idx}] video plan: {e}")))?;
                    for (pair_idx, (frame_indices, midpoint_ts_sec)) in
                        plan.pairs.into_iter().enumerate()
                    {
                        let pair_hash =
                            compute_video_pair_hash(vid, &frame_indices, plan.out_h, plan.out_w)
                                .map_err(|e| {
                                    Sm75Error::Vision(format!(
                                        "media[{media_idx}] video pair[{pair_idx}] hash: {e}"
                                    ))
                                })?;
                        let key =
                            VisionEmbedKey::new(pair_hash, vid_geom_digest, model_tag.clone());
                        planned.push(PlannedMediaSlice::VideoPair {
                            media_idx,
                            frame_indices,
                            out_h: plan.out_h,
                            out_w: plan.out_w,
                            expected_grid: plan.grid_thw,
                            expected_tokens: plan.num_merged_tokens as u32,
                            midpoint_ts_sec,
                            pair_hash,
                            key,
                        });
                    }
                }
            }
        }

        let total_slices = planned.len();
        if total_slices == 0 {
            return Ok(VisionBatch::default());
        }

        let active_cache = cache.filter(|c| c.is_enabled());
        let mut slots: Vec<Option<Arc<CachedVisionOutput>>> = vec![None; total_slices];
        let mut hashes: Vec<[u8; 32]> = Vec::with_capacity(total_slices);
        let mut unique_miss_plan_idx: Vec<usize> = Vec::new();
        let mut miss_key_to_unique: HashMap<VisionEmbedKey, usize> = HashMap::new();
        let mut slot_to_unique: Vec<Option<usize>> = vec![None; total_slices];

        for (slot_idx, item) in planned.iter().enumerate() {
            let (hash, key, expected_shape) = match item {
                PlannedMediaSlice::Image {
                    content_hash, key, ..
                } => (*content_hash, key, None),
                PlannedMediaSlice::VideoPair {
                    pair_hash,
                    key,
                    expected_grid,
                    expected_tokens,
                    ..
                } => (*pair_hash, key, Some((*expected_grid, *expected_tokens))),
            };

            if let Some(c) = active_cache {
                if let Some(hit) = c.get(key) {
                    let valid_main =
                        hit.patch_embeds_f16.len() == (hit.num_merged_tokens as usize) * out_hidden;
                    let valid_taps = hit.deepstack_embeds.len() == expected_taps
                        && hit
                            .deepstack_embeds
                            .iter()
                            .all(|t| t.len() == (hit.num_merged_tokens as usize) * out_hidden);
                    let valid_shape = match expected_shape {
                        Some((eg, et)) => hit.grid_thw == eg && hit.num_merged_tokens == et,
                        None => true,
                    };
                    if valid_main && valid_taps && valid_shape {
                        slots[slot_idx] = Some(hit);
                        hashes.push(hash);
                        continue;
                    }
                }
            }

            let u_pos = *miss_key_to_unique.entry(key.clone()).or_insert_with(|| {
                let next = unique_miss_plan_idx.len();
                unique_miss_plan_idx.push(slot_idx);
                next
            });
            slot_to_unique[slot_idx] = Some(u_pos);
            hashes.push(hash);
        }

        if !unique_miss_plan_idx.is_empty() {
            // Track remaining miss references per source image / video frame so Owned RGB buffers
            // are released immediately after their last miss slice is preprocessed.
            let mut img_refs: HashMap<usize, usize> = HashMap::new();
            let mut vid_frame_refs: HashMap<(usize, usize), usize> = HashMap::new();
            for &plan_idx in &unique_miss_plan_idx {
                match &planned[plan_idx] {
                    PlannedMediaSlice::Image { media_idx, .. } => {
                        *img_refs.entry(*media_idx).or_insert(0) += 1;
                    }
                    PlannedMediaSlice::VideoPair {
                        media_idx,
                        frame_indices,
                        ..
                    } => {
                        let mut seen = Vec::with_capacity(frame_indices.len());
                        for &fi in frame_indices {
                            if !seen.contains(&fi) {
                                seen.push(fi);
                                *vid_frame_refs.entry((*media_idx, fi)).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
            storage.release_unreferenced(&img_refs, &vid_frame_refs);

            let ds_layer_indexes = self.geometry.deepstack_visual_indexes.clone();
            let mut unique_cached: Vec<Arc<CachedVisionOutput>> =
                Vec::with_capacity(unique_miss_plan_idx.len());
            let mut miss_cursor = 0usize;

            let mut store_chunk =
                |chunk: &[PreprocessedImage],
                 chunk_final: Vec<u16>,
                 chunk_ds: Vec<Vec<u16>>|
                 -> Result<()> {
                    let mut tok_cursor = 0usize;
                    for pre in chunk {
                        let plan_idx = unique_miss_plan_idx[miss_cursor];
                        miss_cursor += 1;
                        let n_tok = pre.num_merged_tokens as usize;
                        let start = tok_cursor * out_hidden;
                        let end = (tok_cursor + n_tok) * out_hidden;
                        let main = chunk_final[start..end].to_vec();
                        let ds_taps: Vec<Vec<u16>> = chunk_ds
                            .iter()
                            .map(|data| data[start..end].to_vec())
                            .collect();
                        let cached = Arc::new(
                            CachedVisionOutput::new(main, pre.grid_thw, pre.num_merged_tokens)
                                .with_deepstack(ds_taps, ds_layer_indexes.clone()),
                        );
                        if let Some(c) = active_cache {
                            let key = match &planned[plan_idx] {
                                PlannedMediaSlice::Image { key, .. }
                                | PlannedMediaSlice::VideoPair { key, .. } => key.clone(),
                            };
                            let _ = c.insert_arc(key, Arc::clone(&cached));
                        }
                        unique_cached.push(cached);
                        tok_cursor += n_tok;
                    }
                    Ok(())
                };

            let mut preprocess_miss = |miss_i: usize| -> Result<PreprocessedImage> {
                let plan_idx = unique_miss_plan_idx[miss_i];
                match &planned[plan_idx] {
                    PlannedMediaSlice::Image { media_idx, .. } => {
                        let img = match &storage.as_slice()[*media_idx] {
                            MediaInput::Image(im) => im,
                            MediaInput::Video(_) => {
                                return Err(Sm75Error::Internal(
                                    "planned image slice pointed to video media".to_string(),
                                ));
                            }
                        };
                        let pre = preprocess_image(img, &self.preprocess).map_err(|e| {
                            Sm75Error::Vision(format!("preprocess media[{media_idx}] image: {e}"))
                        })?;
                        if let Some(rem) = img_refs.get_mut(media_idx) {
                            *rem = rem.saturating_sub(1);
                            if *rem == 0 {
                                storage.release_image_rgb(*media_idx);
                            }
                        }
                        Ok(pre)
                    }
                    PlannedMediaSlice::VideoPair {
                        media_idx,
                        frame_indices,
                        out_h,
                        out_w,
                        midpoint_ts_sec,
                        ..
                    } => {
                        let vid = match &storage.as_slice()[*media_idx] {
                            MediaInput::Video(v) => v,
                            MediaInput::Image(_) => {
                                return Err(Sm75Error::Internal(
                                    "planned video slice pointed to image media".to_string(),
                                ));
                            }
                        };
                        let pre_vid = preprocess_video_pair(
                            vid,
                            frame_indices,
                            *out_h,
                            *out_w,
                            *midpoint_ts_sec,
                            video_cfg,
                        )
                        .map_err(|e| {
                            Sm75Error::Vision(format!(
                                "preprocess media[{media_idx}] video pair: {e}"
                            ))
                        })?;
                        let mut seen = Vec::with_capacity(frame_indices.len());
                        for &fi in frame_indices {
                            if !seen.contains(&fi) {
                                seen.push(fi);
                                if let Some(rem) = vid_frame_refs.get_mut(&(*media_idx, fi)) {
                                    *rem = rem.saturating_sub(1);
                                    if *rem == 0 {
                                        storage.release_video_frame_rgb(*media_idx, fi);
                                    }
                                }
                            }
                        }
                        Ok(pre_vid.slice)
                    }
                }
            };

            let miss_count = unique_miss_plan_idx.len();
            let mut encoded_on_gpu = false;
            if self.gpu_resident_real_cuda.load(Ordering::Acquire) {
                let guard = self.gpu.lock().map_err(|_| {
                    Sm75Error::Internal(
                        "Qwen3VisionTransformer GPU backend mutex poisoned".to_string(),
                    )
                })?;
                if let Some(ref gpu) = *guard {
                    if gpu.runtime.backend() == CudaBackend::RealCuda {
                        gpu.runtime.set_device(gpu.device_id)?;
                        tracing::debug!(
                            miss_slices = miss_count,
                            total_slices,
                            depth = self.geometry.depth,
                            backend = "sm75_gpu_resident",
                            "streaming mixed media vision slices"
                        );
                        self.encode_preprocessed_gpu_streaming_with_cb(
                            gpu,
                            miss_count,
                            &mut preprocess_miss,
                            &mut store_chunk,
                        )?;
                        encoded_on_gpu = true;
                    }
                }
            }
            if !encoded_on_gpu {
                if let Some(ref ctx) = self.ephemeral_ctx {
                    if ctx.runtime.backend() == CudaBackend::RealCuda {
                        if let Some(ref hw) = self.host_weights {
                            tracing::debug!(
                                miss_slices = miss_count,
                                total_slices,
                                depth = self.geometry.depth,
                                backend = "sm75_gpu_ephemeral",
                                "streaming mixed media vision slices"
                            );
                            self.encode_preprocessed_ephemeral_gpu_streaming_with_cb(
                                ctx,
                                hw,
                                miss_count,
                                &mut preprocess_miss,
                                &mut store_chunk,
                            )?;
                            encoded_on_gpu = true;
                        }
                    }
                }
            }
            if !encoded_on_gpu {
                let backend_label = if self.host_weights.is_some() {
                    "cpu_real_weights"
                } else {
                    "cpu_mock"
                };
                tracing::debug!(
                    miss_slices = miss_count,
                    total_slices,
                    depth = self.geometry.depth,
                    backend = backend_label,
                    "streaming mixed media vision slices"
                );
                for miss_i in 0..miss_count {
                    let pre = preprocess_miss(miss_i)?;
                    let single_batch = if let Some(ref hw) = self.host_weights {
                        self.encode_images_real_cpu(hw, std::slice::from_ref(&pre))?
                    } else {
                        self.encode_images_cpu(std::slice::from_ref(&pre))?
                    };
                    let ds_taps: Vec<Vec<u16>> = single_batch
                        .deepstack_embeds
                        .into_iter()
                        .map(|(_, data)| data)
                        .collect();
                    store_chunk(
                        std::slice::from_ref(&pre),
                        single_batch.patch_embeds_f16,
                        ds_taps,
                    )?;
                    drop(pre);
                }
            }

            for (slot_idx, u_opt) in slot_to_unique.into_iter().enumerate() {
                if let Some(u_pos) = u_opt {
                    slots[slot_idx] = Some(Arc::clone(&unique_cached[u_pos]));
                }
            }
        } else {
            // Every slice hit cache; release all Owned RGB buffers immediately.
            storage.release_all();
        }

        let mut grid_thw = Vec::with_capacity(total_slices);
        let mut tokens_per_image = Vec::with_capacity(total_slices);
        let mut total_tokens = 0usize;
        for s in &slots {
            let entry = s.as_ref().ok_or_else(|| {
                Sm75Error::Internal("mixed media vision assembly missing slot".to_string())
            })?;
            grid_thw.push(entry.grid_thw);
            tokens_per_image.push(entry.num_merged_tokens);
            total_tokens += entry.num_merged_tokens as usize;
        }

        let mut patch_embeds_f16 = Vec::with_capacity(total_tokens * out_hidden);
        let mut deepstack_embeds: Vec<(u32, Vec<u16>)> = self
            .geometry
            .deepstack_visual_indexes
            .iter()
            .map(|&layer_idx| (layer_idx, Vec::with_capacity(total_tokens * out_hidden)))
            .collect();

        for entry in slots.iter().flatten() {
            patch_embeds_f16.extend_from_slice(&entry.patch_embeds_f16);
            for (tap_pos, tap) in entry.deepstack_embeds.iter().enumerate() {
                deepstack_embeds[tap_pos].1.extend_from_slice(tap);
            }
        }

        let mrope_pos_ids =
            build_vision_only_mrope_3d_positions(&grid_thw, self.geometry.spatial_merge_size)?;

        Ok(VisionBatch {
            num_images: total_slices as u32,
            tokens_per_image,
            grid_thw,
            patch_embeds_f16,
            deepstack_embeds,
            mrope_pos_ids,
            mrope_position_delta: 0,
            mm_block_hashes: hashes,
        })
    }

    fn encode_images_uncached(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        validate_image_count(images.len(), self.max_images_per_prompt)?;
        if images.is_empty() {
            return Ok(VisionBatch::default());
        }
        if !self.residency_mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "Qwen vision encoder is disabled (SM75_VISION=0)".to_string(),
            ));
        }
        let num_images = images.len();
        let indices: Vec<usize> = (0..num_images).collect();
        let mut grid_thw = Vec::with_capacity(num_images);
        let mut tokens_per_image = Vec::with_capacity(num_images);
        let mut mm_block_hashes = Vec::with_capacity(num_images);
        let mut patch_embeds_f16 = Vec::new();
        let mut deepstack_embeds: Vec<(u32, Vec<u16>)> = self
            .geometry
            .deepstack_visual_indexes
            .iter()
            .map(|&layer_idx| (layer_idx, Vec::new()))
            .collect();

        let mut accum_chunk =
            |chunk: &[PreprocessedImage],
             chunk_final: Vec<u16>,
             chunk_ds: Vec<Vec<u16>>|
             -> Result<()> {
                for p in chunk {
                    grid_thw.push(p.grid_thw);
                    tokens_per_image.push(p.num_merged_tokens);
                    mm_block_hashes.push(p.content_hash);
                }
                patch_embeds_f16.extend_from_slice(&chunk_final);
                for (tap_pos, tap_host) in chunk_ds.into_iter().enumerate() {
                    deepstack_embeds[tap_pos].1.extend_from_slice(&tap_host);
                }
                Ok(())
            };

        // 1. Resident GPU backend (SM75_VISION=resident or explicit with_gpu_backend_on_device).
        let mut encoded_on_gpu = false;
        if self.gpu_resident_real_cuda.load(Ordering::Acquire) {
            let guard = self.gpu.lock().map_err(|_| {
                Sm75Error::Internal("Qwen3VisionTransformer GPU backend mutex poisoned".to_string())
            })?;
            if let Some(ref gpu) = *guard {
                if gpu.runtime.backend() == CudaBackend::RealCuda {
                    gpu.runtime.set_device(gpu.device_id)?;
                    tracing::debug!(
                        num_images,
                        depth = self.geometry.depth,
                        backend = "sm75_gpu_resident",
                        "streaming multimodal vision batch"
                    );
                    self.encode_images_gpu_streaming_with_cb(
                        gpu,
                        images,
                        &indices,
                        &mut accum_chunk,
                    )?;
                    encoded_on_gpu = true;
                }
            }
        }

        // 2. Ephemeral GPU upload -> ViT + DeepStack -> immediate RAII drop (0 GiB idle VRAM).
        if !encoded_on_gpu {
            if let Some(ref ctx) = self.ephemeral_ctx {
                if ctx.runtime.backend() == CudaBackend::RealCuda {
                    if let Some(ref hw) = self.host_weights {
                        tracing::debug!(
                            num_images,
                            depth = self.geometry.depth,
                            backend = "sm75_gpu_ephemeral",
                            "streaming multimodal vision batch"
                        );
                        self.encode_images_ephemeral_gpu_streaming_with_cb(
                            ctx,
                            hw,
                            images,
                            &indices,
                            &mut accum_chunk,
                        )?;
                        encoded_on_gpu = true;
                    }
                }
            }
        }

        // 3 & 4. Per-image CPU real-weights or mock fallback (O(1) host-RAM preprocessed residency).
        if !encoded_on_gpu {
            let backend_label = if self.host_weights.is_some() {
                "cpu_real_weights"
            } else {
                "cpu_mock"
            };
            tracing::debug!(
                num_images,
                depth = self.geometry.depth,
                backend = backend_label,
                "streaming multimodal vision batch"
            );
            for (idx, img) in images.iter().enumerate() {
                let pre = preprocess_image(img, &self.preprocess)
                    .map_err(|e| Sm75Error::Vision(format!("preprocess image[{idx}]: {e}")))?;
                let single_batch = if let Some(ref hw) = self.host_weights {
                    self.encode_images_real_cpu(hw, std::slice::from_ref(&pre))?
                } else {
                    self.encode_images_cpu(std::slice::from_ref(&pre))?
                };
                grid_thw.push(pre.grid_thw);
                tokens_per_image.push(pre.num_merged_tokens);
                mm_block_hashes.push(pre.content_hash);
                drop(pre);
                patch_embeds_f16.extend_from_slice(&single_batch.patch_embeds_f16);
                for (tap_pos, (_, tap_host)) in single_batch.deepstack_embeds.into_iter().enumerate()
                {
                    deepstack_embeds[tap_pos].1.extend_from_slice(&tap_host);
                }
            }
        }

        let mrope_pos_ids =
            build_vision_only_mrope_3d_positions(&grid_thw, self.geometry.spatial_merge_size)?;

        Ok(VisionBatch {
            num_images: num_images as u32,
            tokens_per_image,
            grid_thw,
            patch_embeds_f16,
            deepstack_embeds,
            mrope_pos_ids,
            mrope_position_delta: 0,
            mm_block_hashes,
        })
    }

    fn encode_images_ephemeral_gpu_streaming_with_cb<F>(
        &self,
        ctx: &QwenEphemeralGpuCtx,
        host_weights: &VisionHostWeights,
        images: &[DecodedImage],
        indices: &[usize],
        on_chunk: &mut F,
    ) -> Result<()>
    where
        F: FnMut(&[PreprocessedImage], Vec<u16>, Vec<Vec<u16>>) -> Result<()>,
    {
        self.encode_preprocessed_ephemeral_gpu_streaming_with_cb(
            ctx,
            host_weights,
            indices.len(),
            &mut |i| {
                let idx = indices[i];
                preprocess_image(&images[idx], &self.preprocess)
                    .map_err(|e| Sm75Error::Vision(format!("preprocess image[{idx}]: {e}")))
            },
            on_chunk,
        )
    }

    fn encode_preprocessed_ephemeral_gpu_streaming_with_cb<P, F>(
        &self,
        ctx: &QwenEphemeralGpuCtx,
        host_weights: &VisionHostWeights,
        count: usize,
        next_preprocessed: &mut P,
        on_chunk: &mut F,
    ) -> Result<()>
    where
        P: FnMut(usize) -> Result<PreprocessedImage>,
        F: FnMut(&[PreprocessedImage], Vec<u16>, Vec<Vec<u16>>) -> Result<()>,
    {
        let _upload_lock = ctx.upload_lock.lock().map_err(|_| {
            Sm75Error::Internal("QwenEphemeralGpuCtx upload mutex poisoned".to_string())
        })?;
        let est_bytes = host_weights.byte_len().saturating_add(ctx.arena_bytes);
        // Declare `scope_guard` BEFORE `backend` so Rust drops `backend` (freeing GPU weights,
        // arena, cuBLAS handle, and stream) BEFORE `scope_guard` resets active_ephemeral_bytes to 0.
        let mut scope_guard = EphemeralScopeGuard::enter(
            &self.ephemeral_active_bytes,
            Some(&self.ephemeral_peak_bytes),
            est_bytes,
        );
        ctx.runtime.set_device(ctx.device_id)?;
        if let Ok((free_bytes, _total)) = ctx.runtime.mem_get_info(ctx.device_id) {
            let need = est_bytes.saturating_add(EPHEMERAL_VRAM_SAFETY_MARGIN_BYTES);
            if free_bytes < need {
                return Err(Sm75Error::Vision(format!(
                    "insufficient free VRAM on device {} for ephemeral Qwen ViT: \
                     free={} MiB, need~={} MiB",
                    ctx.device_id,
                    free_bytes / (1024 * 1024),
                    need / (1024 * 1024)
                )));
            }
        }
        let backend = {
            let gpu_weights = VisionGpuWeights::upload_from_host_on_device(
                &ctx.runtime,
                &self.geometry,
                host_weights,
                ctx.device_id,
            )?;
            let actual_w_bytes = gpu_weights.byte_len();
            let stream = ctx.runtime.create_stream()?;
            let cublas = ctx.runtime.create_cublas()?;
            cublas.set_stream(&stream)?;
            let arena = StaticArena::new(&ctx.runtime, ctx.arena_bytes)?;
            scope_guard.set_bytes(actual_w_bytes.saturating_add(arena.capacity_bytes()));
            VisionGpuBackend {
                device_id: ctx.device_id,
                runtime: Arc::clone(&ctx.runtime),
                aot: Arc::clone(&ctx.aot),
                stream,
                cublas: Mutex::new(cublas),
                arena: Mutex::new(arena),
                weights: gpu_weights,
            }
        };
        let result = self.encode_preprocessed_gpu_streaming_with_cb(
            &backend,
            count,
            next_preprocessed,
            on_chunk,
        );
        drop(backend);
        drop(scope_guard);
        result
    }

    /// Encode images and simultaneously compute full mixed text + image 3D Interleaved-MRoPE
    /// position IDs aligned with `token_ids`.
    pub fn encode_images_with_prompt(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
        image_token_id: u32,
        vision_start_token_id: u32,
    ) -> Result<VisionBatch> {
        let mut batch = self.encode_images(images)?;
        batch.mrope_pos_ids = build_mrope_3d_positions(
            token_ids,
            image_token_id,
            vision_start_token_id,
            &batch.grid_thw,
            self.geometry.spatial_merge_size,
        )?;
        batch.mrope_position_delta = compute_mrope_position_delta(&batch.mrope_pos_ids);
        Ok(batch)
    }

    /// Encode images and return `(VisionBatch, mrope_position_delta)` so autoregressive decode
    /// steps can seamlessly continue 3D Interleaved-MRoPE positions via `mrope_decode_position`.
    pub fn encode_images_with_prompt_and_delta(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
        image_token_id: u32,
        vision_start_token_id: u32,
    ) -> Result<(VisionBatch, i32)> {
        let mut batch = self.encode_images(images)?;
        let (pos_ids, delta) = build_mrope_3d_positions_with_delta(
            token_ids,
            image_token_id,
            vision_start_token_id,
            &batch.grid_thw,
            self.geometry.spatial_merge_size,
        )?;
        batch.mrope_pos_ids = pos_ids;
        batch.mrope_position_delta = delta;
        Ok((batch, delta))
    }

    /// Inject DeepStack visual residual embeddings into LLM hidden states on GPU via
    /// `sm75_vit_deepstack_inject_fp16` (skips negative / HC-SP masked indices cleanly).
    ///
    /// # Safety
    /// All device pointers must be valid for the attached `CudaRuntime` stream.
    pub unsafe fn inject_deepstack_gpu(
        &self,
        hidden_inout_dev: *mut c_void,
        visual_embeds_dev: *const c_void,
        visual_token_indices_dev: *const i32,
        num_visual_tokens: i32,
        hidden_size: i32,
    ) -> Result<()> {
        let guard = self.gpu.lock().map_err(|_| {
            Sm75Error::Internal("Qwen3VisionTransformer GPU backend mutex poisoned".to_string())
        })?;
        let gpu = guard.as_ref().ok_or_else(|| {
            Sm75Error::Vision(
                "inject_deepstack_gpu called without resident GPU backend attached".to_string(),
            )
        })?;
        gpu.runtime.set_device(gpu.device_id)?;
        gpu.aot.vit_deepstack_inject_fp16(
            hidden_inout_dev.cast(),
            visual_embeds_dev.cast(),
            visual_token_indices_dev,
            num_visual_tokens,
            hidden_size,
            gpu.stream.raw().cast(),
        )
    }

    /// Compute exact `StaticArena` byte requirement from aggregated micro-batch totals.
    fn estimate_arena_bytes_for_totals(
        &self,
        num_images: usize,
        total_patches: usize,
        total_merged: usize,
        total_frames: usize,
    ) -> usize {
        let hidden = self.geometry.hidden_size as usize;
        let inter = self.geometry.intermediate_size as usize;
        let out_hidden = self.geometry.out_hidden_size as usize;
        let head_dim = self.geometry.head_dim() as usize;
        let merge = self.geometry.spatial_merge_size as usize;
        let merged_dim = merge * merge * hidden;
        let patch_dim = self.preprocess.patch_dim();
        let num_taps = self.geometry.deepstack_visual_indexes.len();

        let work_mid_elems = (total_patches * inter).max(total_merged * merged_dim);

        let a = |bytes: usize| -> usize {
            if bytes == 0 {
                0
            } else {
                align_up(bytes, ARENA_ALIGNMENT)
            }
        };

        a(total_patches * patch_dim * 2) // patches_dev
            + 6 * a(total_patches * hidden * 2) // hidden, norm, q, k, v, attn_out
            + a(work_mid_elems * 2) // work_mid_dev (reused for mlp_mid & merge_mid)
            + (1 + num_taps) * a(total_merged * out_hidden * 2) // merge_out + deepstack_out_devs
            + a(num_images * 3 * 4) // grid_dev
            + a((total_frames + 1) * 4) // cu_dev
            + a(total_patches * head_dim * 4) // cos_sin_dev
            + a(VIT_FLASH_ATTN_WS_BYTES) // fa_ws
    }

    /// Compute largest temporal bin count (`1..=grid_thw[0]`) that fits within `arena_cap`
    /// when a single `PreprocessedImage` with `grid_t > 1` exceeds `arena_cap`.
    fn compute_temporal_split_bins(&self, grid_thw: [u32; 3], arena_cap: usize) -> Result<usize> {
        let [t_u, h_u, w_u] = grid_thw;
        let t = t_u as usize;
        let merge = self.geometry.spatial_merge_size as usize;
        let frame_patches = (h_u as usize) * (w_u as usize);
        let frame_merged = ((h_u as usize) / merge) * ((w_u as usize) / merge);
        let one_bin_need = self.estimate_arena_bytes_for_totals(1, frame_patches, frame_merged, 1);
        if one_bin_need > arena_cap {
            return Err(Sm75Error::Vision(format!(
                "single temporal bin [1, {h_u}, {w_u}] requires {one_bin_need} B of ViT StaticArena, \
                 exceeding capacity {arena_cap} B; increase arena_bytes or reduce max_pixels"
            )));
        }
        let mut bins = 1usize;
        while bins < t {
            let next = bins + 1;
            if self.estimate_arena_bytes_for_totals(
                1,
                next * frame_patches,
                next * frame_merged,
                next,
            ) <= arena_cap
            {
                bins = next;
            } else {
                break;
            }
        }
        Ok(bins)
    }

    /// Execute a single `grid_t > 1` `PreprocessedImage` on GPU by splitting along temporal bins
    /// so single-item arena overflow never occurs while preserving exact per-frame equivalence.
    fn encode_temporal_split_gpu(
        &self,
        gpu: &VisionGpuBackend,
        cublas: &CublasHandle,
        arena: &mut StaticArena,
        p: &PreprocessedImage,
        num_taps: usize,
        arena_cap: usize,
    ) -> Result<(Vec<u16>, Vec<Vec<u16>>)> {
        let [t_u, h_u, w_u] = p.grid_thw;
        let t = t_u as usize;
        let merge = self.geometry.spatial_merge_size as usize;
        let out_hidden = self.geometry.out_hidden_size as usize;
        let frame_patches = (h_u as usize) * (w_u as usize);
        let frame_merged = ((h_u as usize) / merge) * ((w_u as usize) / merge);
        let frame_floats = frame_patches * p.patch_dim;
        if p.patches_f32.len() != t * frame_floats {
            return Err(Sm75Error::Vision(format!(
                "temporal-split slice patches_f32 len {} != expected {} (grid={:?})",
                p.patches_f32.len(),
                t * frame_floats,
                p.grid_thw
            )));
        }

        let bins_per_sub = self.compute_temporal_split_bins(p.grid_thw, arena_cap)?;
        let total_merged = p.num_merged_tokens as usize;
        let mut combined_final = Vec::with_capacity(total_merged * out_hidden);
        let mut combined_ds: Vec<Vec<u16>> = (0..num_taps)
            .map(|_| Vec::with_capacity(total_merged * out_hidden))
            .collect();

        let mut tb_start = 0usize;
        while tb_start < t {
            let tb_count = bins_per_sub.min(t - tb_start);
            let f_start = tb_start * frame_floats;
            let f_end = (tb_start + tb_count) * frame_floats;
            let sub = PreprocessedImage {
                resized_height: p.resized_height,
                resized_width: p.resized_width,
                grid_thw: [tb_count as u32, h_u, w_u],
                num_merged_tokens: (tb_count * frame_merged) as u32,
                patches_f32: p.patches_f32[f_start..f_end].to_vec(),
                patch_dim: p.patch_dim,
                content_hash: p.content_hash,
            };
            let (sub_final, sub_ds) = self.encode_images_gpu_chunk_raw(
                gpu,
                cublas,
                arena,
                std::slice::from_ref(&sub),
                num_taps,
            )?;
            combined_final.extend_from_slice(&sub_final);
            for (tap_pos, tap_data) in sub_ds.into_iter().enumerate() {
                combined_ds[tap_pos].extend_from_slice(&tap_data);
            }
            drop(sub);
            tb_start += tb_count;
        }
        Ok((combined_final, combined_ds))
    }

    /// Real SM75 GPU execution path using `Sm75AotLibrary` Section 9 & Section 7 kernels
    /// (`sm75_vit_pos_embed_bilinear_fp16`, `sm75_vit_layernorm_fp16`, `sm75_vit_bias_act_fp16`,
    /// `sm75_vit_rope_2d_fp16`, `sm75_flash_attn_forward(SM75_ATTN_BIDIR_VARLEN_VIT)`)
    /// + cuBLAS FP16 GEMMs inside a pre-allocated `StaticArena` (ZERO dynamic `cudaMalloc`).
    ///
    /// Streams images/video slices in arena-fitting micro-batches, automatically splits any
    /// `grid_t > 1` slice by temporal bins if `single_need > arena_cap`, and clears each chunk's
    /// `PreprocessedImage` buffers immediately after completion so host RAM & VRAM stay O(1).
    fn encode_images_gpu_streaming_with_cb<F>(
        &self,
        gpu: &VisionGpuBackend,
        images: &[DecodedImage],
        indices: &[usize],
        on_chunk: &mut F,
    ) -> Result<()>
    where
        F: FnMut(&[PreprocessedImage], Vec<u16>, Vec<Vec<u16>>) -> Result<()>,
    {
        self.encode_preprocessed_gpu_streaming_with_cb(
            gpu,
            indices.len(),
            &mut |i| {
                let idx = indices[i];
                preprocess_image(&images[idx], &self.preprocess)
                    .map_err(|e| Sm75Error::Vision(format!("preprocess image[{idx}]: {e}")))
            },
            on_chunk,
        )
    }

    fn encode_preprocessed_gpu_streaming_with_cb<P, F>(
        &self,
        gpu: &VisionGpuBackend,
        count: usize,
        next_preprocessed: &mut P,
        on_chunk: &mut F,
    ) -> Result<()>
    where
        P: FnMut(usize) -> Result<PreprocessedImage>,
        F: FnMut(&[PreprocessedImage], Vec<u16>, Vec<Vec<u16>>) -> Result<()>,
    {
        let mut arena = gpu.arena.lock().map_err(|_| {
            Sm75Error::Internal("VisionGpuBackend StaticArena mutex poisoned".to_string())
        })?;
        let arena_cap = arena.capacity_bytes();
        let cublas = gpu.cublas.lock().map_err(|_| {
            Sm75Error::Internal("VisionGpuBackend CublasHandle mutex poisoned".to_string())
        })?;
        cublas.set_stream(&gpu.stream)?;

        let num_taps = self.geometry.deepstack_visual_indexes.len();
        let mut chunk: Vec<PreprocessedImage> = Vec::new();
        let mut chunk_patches = 0usize;
        let mut chunk_merged = 0usize;
        let mut chunk_frames = 0usize;

        for item_idx in 0..count {
            let p = next_preprocessed(item_idx)?;
            let p_patches = p.num_patches();
            let p_merged = p.num_merged_tokens as usize;
            let p_frames = p.grid_thw[0] as usize;
            let single_need =
                self.estimate_arena_bytes_for_totals(1, p_patches, p_merged, p_frames);
            if single_need > arena_cap {
                if p_frames > 1 {
                    if !chunk.is_empty() {
                        let (chunk_final, chunk_ds) = self.encode_images_gpu_chunk_raw(
                            gpu,
                            &cublas,
                            &mut arena,
                            &chunk,
                            num_taps,
                        )?;
                        on_chunk(&chunk, chunk_final, chunk_ds)?;
                        chunk.clear();
                        chunk_patches = 0;
                        chunk_merged = 0;
                        chunk_frames = 0;
                    }
                    let (split_final, split_ds) = self.encode_temporal_split_gpu(
                        gpu,
                        &cublas,
                        &mut arena,
                        &p,
                        num_taps,
                        arena_cap,
                    )?;
                    on_chunk(std::slice::from_ref(&p), split_final, split_ds)?;
                    drop(p);
                    continue;
                }
                return Err(Sm75Error::Vision(format!(
                    "single visual slice[{item_idx}] requires {single_need} B of ViT StaticArena, \
                     exceeding capacity {arena_cap} B; increase arena_bytes or reduce max_pixels"
                )));
            }
            if !chunk.is_empty()
                && self.estimate_arena_bytes_for_totals(
                    chunk.len() + 1,
                    chunk_patches + p_patches,
                    chunk_merged + p_merged,
                    chunk_frames + p_frames,
                ) > arena_cap
            {
                let (chunk_final, chunk_ds) =
                    self.encode_images_gpu_chunk_raw(gpu, &cublas, &mut arena, &chunk, num_taps)?;
                on_chunk(&chunk, chunk_final, chunk_ds)?;
                // Drop all per-slice preprocessed patch buffers before building the next chunk.
                chunk.clear();
                chunk_patches = 0;
                chunk_merged = 0;
                chunk_frames = 0;
            }
            chunk_patches += p_patches;
            chunk_merged += p_merged;
            chunk_frames += p_frames;
            chunk.push(p);
        }

        if !chunk.is_empty() {
            let (chunk_final, chunk_ds) =
                self.encode_images_gpu_chunk_raw(gpu, &cublas, &mut arena, &chunk, num_taps)?;
            on_chunk(&chunk, chunk_final, chunk_ds)?;
            chunk.clear();
        }
        Ok(())
    }

    /// Execute one arena-fitting chunk of images on GPU with ONE single stream sync at chunk end.
    fn encode_images_gpu_chunk_raw(
        &self,
        gpu: &VisionGpuBackend,
        cublas: &CublasHandle,
        arena: &mut StaticArena,
        chunk: &[PreprocessedImage],
        num_taps: usize,
    ) -> Result<(Vec<u16>, Vec<Vec<u16>>)> {
        let num_images = chunk.len();
        let hidden = self.geometry.hidden_size as usize;
        let inter = self.geometry.intermediate_size as usize;
        let out_hidden = self.geometry.out_hidden_size as usize;
        let num_heads = self.geometry.num_heads as usize;
        let head_dim = self.geometry.head_dim() as usize;
        let merge = self.geometry.spatial_merge_size as usize;
        let merged_dim = merge * merge * hidden;
        let patch_dim = self.preprocess.patch_dim();

        let mut grid_thw = Vec::with_capacity(num_images);
        let mut grid_thw_i32 = Vec::with_capacity(num_images * 3);
        let mut cu_seqlens = Vec::with_capacity(num_images + 1);
        cu_seqlens.push(0i32);

        let mut total_patches = 0usize;
        let mut total_merged_tokens = 0usize;
        for p in chunk {
            grid_thw.push(p.grid_thw);
            let [t, h, w] = p.grid_thw;
            grid_thw_i32.push(t as i32);
            grid_thw_i32.push(h as i32);
            grid_thw_i32.push(w as i32);
            let frame_patches = (h as usize) * (w as usize);
            for _ in 0..t {
                total_patches += frame_patches;
                cu_seqlens.push(total_patches as i32);
            }
            total_merged_tokens += p.num_merged_tokens as usize;
        }
        let num_attn_seqs = (cu_seqlens.len() - 1) as i32;

        let cos_sin_2d = build_vit_rope_2d_cos_sin(
            &grid_thw,
            self.geometry.spatial_merge_size,
            head_dim as u32,
            self.rope_theta,
        )?;

        let mut patches_f16 = Vec::with_capacity(total_patches * patch_dim);
        for p in chunk {
            for &val in &p.patches_f32 {
                patches_f16.push(f32_to_f16(val));
            }
        }

        arena.reset();
        let patches_dev = arena.alloc_typed::<u16>(total_patches * patch_dim)?;
        let hidden_dev = arena.alloc_typed::<u16>(total_patches * hidden)?;
        let norm_dev = arena.alloc_typed::<u16>(total_patches * hidden)?;
        let q_dev = arena.alloc_typed::<u16>(total_patches * hidden)?;
        let k_dev = arena.alloc_typed::<u16>(total_patches * hidden)?;
        let v_dev = arena.alloc_typed::<u16>(total_patches * hidden)?;
        let attn_out_dev = arena.alloc_typed::<u16>(total_patches * hidden)?;
        let work_mid_dev =
            arena.alloc_typed::<u16>((total_patches * inter).max(total_merged_tokens * merged_dim))?;
        let merge_out_dev = arena.alloc_typed::<u16>(total_merged_tokens * out_hidden)?;
        let mut deepstack_out_devs: Vec<ArenaSlice> = Vec::with_capacity(num_taps);
        for _ in 0..num_taps {
            deepstack_out_devs.push(arena.alloc_typed::<u16>(total_merged_tokens * out_hidden)?);
        }
        let grid_dev = arena.alloc_typed::<i32>(grid_thw_i32.len())?;
        let cu_dev = arena.alloc_typed::<i32>(cu_seqlens.len())?;
        let cos_sin_dev = arena.alloc_typed::<f32>(cos_sin_2d.len())?;
        let fa_ws = arena.alloc(VIT_FLASH_ATTN_WS_BYTES)?;

        let patches_bytes = u16_slice_as_bytes(&patches_f16);
        let grid_bytes = i32_slice_as_bytes(&grid_thw_i32);
        let cu_bytes = i32_slice_as_bytes(&cu_seqlens);
        let cs_bytes = f32_slice_as_bytes(&cos_sin_2d);
        let raw_stream: Sm75Stream = gpu.stream.raw().cast();

        let chunk_out_elems = total_merged_tokens * out_hidden;
        let mut chunk_final_host = vec![0u16; chunk_out_elems];
        let mut chunk_deepstack_hosts: Vec<Vec<u16>> = (0..num_taps)
            .map(|_| vec![0u16; chunk_out_elems])
            .collect();

        unsafe {
            gpu.runtime
                .memcpy_h2d_async(patches_dev.as_mut_ptr(), patches_bytes, &gpu.stream)?;
            gpu.runtime
                .memcpy_h2d_async(grid_dev.as_mut_ptr(), grid_bytes, &gpu.stream)?;
            gpu.runtime
                .memcpy_h2d_async(cu_dev.as_mut_ptr(), cu_bytes, &gpu.stream)?;
            gpu.runtime
                .memcpy_h2d_async(cos_sin_dev.as_mut_ptr(), cs_bytes, &gpu.stream)?;

            // 1. Conv3d patch embed: [total_patches, patch_dim] @ [hidden, patch_dim]^T + bias
            cublas.gemm_f16_row_major_nt(
                total_patches as i32,
                hidden as i32,
                patch_dim as i32,
                1.0,
                patches_dev.as_ptr(),
                gpu.weights.patch_embed_weight.as_ptr(),
                0.0,
                hidden_dev.as_mut_ptr(),
            )?;
            if let Some(ref b) = gpu.weights.patch_embed_bias {
                gpu.aot.vit_bias_act_fp16(
                    hidden_dev.as_mut_ptr().cast(),
                    b.as_ptr().cast(),
                    total_patches as i64,
                    hidden as i32,
                    VIT_ACT_IDENTITY,
                    raw_stream,
                )?;
            }

            // 2. Bilinear 2D positional embedding interpolation + residual add (in-place)
            gpu.aot.vit_pos_embed_bilinear_fp16(
                hidden_dev.as_ptr().cast(),
                gpu.weights.pos_table.as_ptr().cast(),
                grid_dev.as_ptr().cast::<i32>(),
                hidden_dev.as_mut_ptr().cast(),
                num_images as i32,
                total_patches as i32,
                hidden as i32,
                gpu.weights.table_grid_h as i32,
                gpu.weights.table_grid_w as i32,
                merge as i32,
                raw_stream,
            )?;

            let qkv_w_stride_bytes = hidden * hidden * 2;
            let qkv_b_stride_bytes = hidden * 2;
            let attn_args = Sm75FlashAttnArgs {
                q: q_dev.as_ptr().cast(),
                k: k_dev.as_ptr().cast(),
                v: v_dev.as_ptr().cast(),
                cu_seqlens_q: cu_dev.as_ptr().cast::<i32>(),
                cu_seqlens_kv: cu_dev.as_ptr().cast::<i32>(),
                block_table: std::ptr::null(),
                seq_lens_kv: std::ptr::null(),
                kv_lut: std::ptr::null(),
                output: attn_out_dev.as_mut_ptr().cast(),
                lse: std::ptr::null_mut(),
                workspace: fa_ws.as_mut_ptr().cast(),
                workspace_bytes: fa_ws.len(),
                batch_size: num_attn_seqs,
                num_qo_tokens: total_patches as i32,
                num_kv_tokens: total_patches as i32,
                num_qo_heads: num_heads as i32,
                num_kv_heads: num_heads as i32,
                head_dim: head_dim as i32,
                page_size: 16,
                max_blocks_per_seq: 0,
                window_left: 0,
                kv_dtype: Sm75QsaKvFormat::Fp16 as i32,
                mode: Sm75FlashAttnMode::BidirVarlenVit as i32,
                softmax_scale: (head_dim as f32).sqrt().recip(),
            };

            // 3. 27 ViT Transformer blocks
            for (layer_idx_usize, lw) in gpu.weights.layers.iter().enumerate() {
                let layer_idx = layer_idx_usize as u32;

                // 3a. Exact pre-attention LayerNorm (weight + optional bias)
                gpu.aot.vit_layernorm_fp16(
                    hidden_dev.as_ptr().cast(),
                    lw.norm1_weight.as_ptr().cast(),
                    opt_dev_ptr(lw.norm1_bias.as_ref()).cast(),
                    norm_dev.as_mut_ptr().cast(),
                    total_patches as i64,
                    hidden as i32,
                    self.norm_eps,
                    raw_stream,
                )?;

                // 3b. Contiguous Q, K, V projections [total_patches, num_heads, head_dim] + bias
                let q_w_ptr = lw.qkv_weight.as_ptr() as *const u8;
                let k_w_ptr = q_w_ptr.add(qkv_w_stride_bytes);
                let v_w_ptr = q_w_ptr.add(qkv_w_stride_bytes * 2);

                cublas.gemm_f16_row_major_nt(
                    total_patches as i32,
                    hidden as i32,
                    hidden as i32,
                    1.0,
                    norm_dev.as_ptr(),
                    q_w_ptr.cast(),
                    0.0,
                    q_dev.as_mut_ptr(),
                )?;
                cublas.gemm_f16_row_major_nt(
                    total_patches as i32,
                    hidden as i32,
                    hidden as i32,
                    1.0,
                    norm_dev.as_ptr(),
                    k_w_ptr.cast(),
                    0.0,
                    k_dev.as_mut_ptr(),
                )?;
                cublas.gemm_f16_row_major_nt(
                    total_patches as i32,
                    hidden as i32,
                    hidden as i32,
                    1.0,
                    norm_dev.as_ptr(),
                    v_w_ptr.cast(),
                    0.0,
                    v_dev.as_mut_ptr(),
                )?;
                if let Some(ref qkv_b) = lw.qkv_bias {
                    let q_b_ptr = qkv_b.as_ptr() as *const u8;
                    let k_b_ptr = q_b_ptr.add(qkv_b_stride_bytes);
                    let v_b_ptr = q_b_ptr.add(qkv_b_stride_bytes * 2);
                    gpu.aot.vit_bias_act_fp16(
                        q_dev.as_mut_ptr().cast(),
                        q_b_ptr.cast(),
                        total_patches as i64,
                        hidden as i32,
                        VIT_ACT_IDENTITY,
                        raw_stream,
                    )?;
                    gpu.aot.vit_bias_act_fp16(
                        k_dev.as_mut_ptr().cast(),
                        k_b_ptr.cast(),
                        total_patches as i64,
                        hidden as i32,
                        VIT_ACT_IDENTITY,
                        raw_stream,
                    )?;
                    gpu.aot.vit_bias_act_fp16(
                        v_dev.as_mut_ptr().cast(),
                        v_b_ptr.cast(),
                        total_patches as i64,
                        hidden as i32,
                        VIT_ACT_IDENTITY,
                        raw_stream,
                    )?;
                }

                // 3c. 2D ViT RoPE in-place on Q and K (head_dim=72, num_heads=16)
                gpu.aot.vit_rope_2d_fp16(
                    q_dev.as_mut_ptr().cast(),
                    k_dev.as_mut_ptr().cast(),
                    cos_sin_dev.as_ptr().cast::<f32>(),
                    total_patches as i32,
                    num_heads as i32,
                    head_dim as i32,
                    raw_stream,
                )?;

                // 3d. Bidirectional unpadded varlen per-frame ViT FlashAttention
                gpu.aot.flash_attn_forward(&attn_args, raw_stream)?;

                // 3e. Attention output projection + optional bias + residual add into hidden_dev
                cublas.gemm_f16_row_major_nt(
                    total_patches as i32,
                    hidden as i32,
                    hidden as i32,
                    1.0,
                    attn_out_dev.as_ptr(),
                    lw.proj_weight.as_ptr(),
                    1.0,
                    hidden_dev.as_mut_ptr(),
                )?;
                if let Some(ref b) = lw.proj_bias {
                    gpu.aot.vit_bias_act_fp16(
                        hidden_dev.as_mut_ptr().cast(),
                        b.as_ptr().cast(),
                        total_patches as i64,
                        hidden as i32,
                        VIT_ACT_IDENTITY,
                        raw_stream,
                    )?;
                }

                // 3f. Exact pre-MLP LayerNorm (weight + optional bias)
                gpu.aot.vit_layernorm_fp16(
                    hidden_dev.as_ptr().cast(),
                    lw.norm2_weight.as_ptr().cast(),
                    opt_dev_ptr(lw.norm2_bias.as_ref()).cast(),
                    norm_dev.as_mut_ptr().cast(),
                    total_patches as i64,
                    hidden as i32,
                    self.norm_eps,
                    raw_stream,
                )?;

                // 3g. MLP linear_fc1 -> bias + gelu_pytorch_tanh -> linear_fc2 + bias + residual
                cublas.gemm_f16_row_major_nt(
                    total_patches as i32,
                    inter as i32,
                    hidden as i32,
                    1.0,
                    norm_dev.as_ptr(),
                    lw.mlp_fc1_weight.as_ptr(),
                    0.0,
                    work_mid_dev.as_mut_ptr(),
                )?;
                gpu.aot.vit_bias_act_fp16(
                    work_mid_dev.as_mut_ptr().cast(),
                    opt_dev_ptr(lw.mlp_fc1_bias.as_ref()).cast(),
                    total_patches as i64,
                    inter as i32,
                    VIT_ACT_GELU_TANH,
                    raw_stream,
                )?;
                cublas.gemm_f16_row_major_nt(
                    total_patches as i32,
                    hidden as i32,
                    inter as i32,
                    1.0,
                    work_mid_dev.as_ptr(),
                    lw.mlp_fc2_weight.as_ptr(),
                    1.0,
                    hidden_dev.as_mut_ptr(),
                )?;
                if let Some(ref b) = lw.mlp_fc2_bias {
                    gpu.aot.vit_bias_act_fp16(
                        hidden_dev.as_mut_ptr().cast(),
                        b.as_ptr().cast(),
                        total_patches as i64,
                        hidden as i32,
                        VIT_ACT_IDENTITY,
                        raw_stream,
                    )?;
                }

                // 3h. Optional DeepStack visual tap (skipped when deepstack_visual_indexes == [])
                if let Some(tap_pos) = self
                    .geometry
                    .deepstack_visual_indexes
                    .iter()
                    .position(|&idx| idx == layer_idx)
                {
                    let tap_merger = gpu
                        .weights
                        .deepstack_mergers
                        .iter()
                        .find(|(idx, _)| *idx == layer_idx)
                        .map(|(_, mw)| mw)
                        .ok_or_else(|| {
                            Sm75Error::InvalidConfig(format!(
                                "missing deepstack_mergers weights for configured deepstack_visual_indexes layer {layer_idx}"
                            ))
                        })?;
                    run_merger_gpu(
                        &gpu.aot,
                        cublas,
                        tap_merger,
                        hidden_dev.as_ptr().cast(),
                        norm_dev.as_mut_ptr().cast(),
                        work_mid_dev.as_mut_ptr().cast(),
                        deepstack_out_devs[tap_pos].as_mut_ptr().cast(),
                        total_patches,
                        total_merged_tokens,
                        hidden,
                        merged_dim,
                        out_hidden,
                        self.norm_eps,
                        raw_stream,
                    )?;
                }
            }

            // 4. Final VisionPatchMerger (2x2 spatial merge 4*1152 -> out_hidden_size)
            run_merger_gpu(
                &gpu.aot,
                cublas,
                &gpu.weights.merger,
                hidden_dev.as_ptr().cast(),
                norm_dev.as_mut_ptr().cast(),
                work_mid_dev.as_mut_ptr().cast(),
                merge_out_dev.as_mut_ptr().cast(),
                total_patches,
                total_merged_tokens,
                hidden,
                merged_dim,
                out_hidden,
                self.norm_eps,
                raw_stream,
            )?;

            // 5. Enqueue all D2H copies (DeepStack taps + final) and perform ONE stream sync
            for (tap_pos, tap_dev) in deepstack_out_devs.iter().enumerate() {
                let tap_bytes = u16_slice_as_mut_bytes(&mut chunk_deepstack_hosts[tap_pos]);
                gpu.runtime
                    .memcpy_d2h_async(tap_bytes, tap_dev.as_ptr(), &gpu.stream)?;
            }
            let out_bytes = u16_slice_as_mut_bytes(&mut chunk_final_host);
            gpu.runtime
                .memcpy_d2h_async(out_bytes, merge_out_dev.as_ptr(), &gpu.stream)?;
            gpu.stream.synchronize()?;
        }
        drop(patches_f16);
        Ok((chunk_final_host, chunk_deepstack_hosts))
    }

    /// Exact FP16 real-weight CPU reference path matching `encode_images_gpu` and `qwen3_vl.py`
    /// operator-for-operator (exact LayerNorm, all biases, `gelu_pytorch_tanh`, `gelu_exact`,
    /// per-frame `cu_seqlens` bidirectional attention, and DeepStack `use_postshuffle_norm`).
    fn encode_images_real_cpu(
        &self,
        weights: &VisionHostWeights,
        preprocessed: &[PreprocessedImage],
    ) -> Result<VisionBatch> {
        let num_images = preprocessed.len();
        let hidden = self.geometry.hidden_size as usize;
        let inter = self.geometry.intermediate_size as usize;
        let out_hidden = self.geometry.out_hidden_size as usize;
        let num_heads = self.geometry.num_heads as usize;
        let head_dim = self.geometry.head_dim() as usize;
        let merge = self.geometry.spatial_merge_size as usize;
        let merged_dim = merge * merge * hidden;
        let patch_dim = self.preprocess.patch_dim();

        let mut grid_thw = Vec::with_capacity(num_images);
        let mut tokens_per_image = Vec::with_capacity(num_images);
        let mut mm_block_hashes = Vec::with_capacity(num_images);
        let mut cu_seqlens = Vec::with_capacity(num_images + 1);
        cu_seqlens.push(0usize);

        let mut total_patches = 0usize;
        let mut total_merged_tokens = 0usize;
        for p in preprocessed {
            grid_thw.push(p.grid_thw);
            tokens_per_image.push(p.num_merged_tokens);
            mm_block_hashes.push(p.content_hash);
            let [t, h, w] = p.grid_thw;
            let frame_patches = (h as usize) * (w as usize);
            for _ in 0..t {
                total_patches += frame_patches;
                cu_seqlens.push(total_patches);
            }
            total_merged_tokens += p.num_merged_tokens as usize;
        }

        let cos_sin_2d = build_vit_rope_2d_cos_sin(
            &grid_thw,
            self.geometry.spatial_merge_size,
            head_dim as u32,
            self.rope_theta,
        )?;

        let mut patches_f16 = Vec::with_capacity(total_patches * patch_dim);
        for p in preprocessed {
            for &val in &p.patches_f32 {
                patches_f16.push(f32_to_f16(val));
            }
        }

        // 1. Conv3d patch embed + optional bias
        let mut hidden_f16 = vec![0u16; total_patches * hidden];
        gemm_f16_nt_cpu(
            &patches_f16,
            &weights.patch_embed_weight,
            &mut hidden_f16,
            total_patches,
            hidden,
            patch_dim,
            0.0,
        );
        vit_bias_act_cpu_f16(
            &mut hidden_f16,
            weights.patch_embed_bias.as_deref(),
            total_patches,
            hidden,
            VIT_ACT_IDENTITY,
        )?;

        // 2. Bilinear 2D positional embedding interpolation + residual add
        let mut pos_out_f16 = vec![0u16; total_patches * hidden];
        vit_pos_embed_bilinear_cpu_f16(
            &hidden_f16,
            &weights.pos_table,
            &grid_thw,
            &mut pos_out_f16,
            hidden,
            weights.table_grid_h as usize,
            weights.table_grid_w as usize,
            merge,
        )?;
        hidden_f16 = pos_out_f16;

        let mut norm_f16 = vec![0u16; total_patches * hidden];
        let mut q_f16 = vec![0u16; total_patches * hidden];
        let mut k_f16 = vec![0u16; total_patches * hidden];
        let mut v_f16 = vec![0u16; total_patches * hidden];
        let mut attn_out_f16 = vec![0u16; total_patches * hidden];
        let mut mlp_mid_f16 = vec![0u16; total_patches * inter];
        let mut deepstack_embeds: Vec<(u32, Vec<u16>)> = self
            .geometry
            .deepstack_visual_indexes
            .iter()
            .map(|&idx| (idx, Vec::new()))
            .collect();

        let scale = (head_dim as f32).sqrt().recip();
        let qkv_w_stride = hidden * hidden;

        // 3. ViT transformer blocks
        for (layer_idx_usize, lw) in weights.layers.iter().enumerate() {
            let layer_idx = layer_idx_usize as u32;

            vit_layernorm_cpu_f16(
                &hidden_f16,
                Some(&lw.norm1_weight),
                lw.norm1_bias.as_deref(),
                &mut norm_f16,
                total_patches,
                hidden,
                self.norm_eps,
            )?;

            gemm_f16_nt_cpu(
                &norm_f16,
                &lw.qkv_weight[0..qkv_w_stride],
                &mut q_f16,
                total_patches,
                hidden,
                hidden,
                0.0,
            );
            gemm_f16_nt_cpu(
                &norm_f16,
                &lw.qkv_weight[qkv_w_stride..2 * qkv_w_stride],
                &mut k_f16,
                total_patches,
                hidden,
                hidden,
                0.0,
            );
            gemm_f16_nt_cpu(
                &norm_f16,
                &lw.qkv_weight[2 * qkv_w_stride..3 * qkv_w_stride],
                &mut v_f16,
                total_patches,
                hidden,
                hidden,
                0.0,
            );
            if let Some(ref qkv_b) = lw.qkv_bias {
                vit_bias_act_cpu_f16(
                    &mut q_f16,
                    Some(&qkv_b[0..hidden]),
                    total_patches,
                    hidden,
                    VIT_ACT_IDENTITY,
                )?;
                vit_bias_act_cpu_f16(
                    &mut k_f16,
                    Some(&qkv_b[hidden..2 * hidden]),
                    total_patches,
                    hidden,
                    VIT_ACT_IDENTITY,
                )?;
                vit_bias_act_cpu_f16(
                    &mut v_f16,
                    Some(&qkv_b[2 * hidden..3 * hidden]),
                    total_patches,
                    hidden,
                    VIT_ACT_IDENTITY,
                )?;
            }

            vit_rope_2d_cpu_f16(
                Some(&mut q_f16),
                Some(&mut k_f16),
                &cos_sin_2d,
                total_patches,
                num_heads,
                head_dim,
            )?;

            // Exact per-frame bidirectional varlen attention
            for seq in 0..(cu_seqlens.len() - 1) {
                let start = cu_seqlens[seq];
                let end = cu_seqlens[seq + 1];
                let n = end - start;
                if n == 0 {
                    continue;
                }
                let mut scores = vec![0.0f32; n];
                let mut acc = vec![0.0f32; head_dim];
                for h in 0..num_heads {
                    for qi in 0..n {
                        let q_off = (start + qi) * hidden + h * head_dim;
                        let mut max_s = f32::NEG_INFINITY;
                        for ki in 0..n {
                            let k_off = (start + ki) * hidden + h * head_dim;
                            let mut dot = 0.0f32;
                            for d in 0..head_dim {
                                dot += f16_to_f32(q_f16[q_off + d]) * f16_to_f32(k_f16[k_off + d]);
                            }
                            let s = dot * scale;
                            scores[ki] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut denom = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - max_s).exp();
                            denom += *s;
                        }
                        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                        acc.fill(0.0);
                        for ki in 0..n {
                            let w = scores[ki] * inv_denom;
                            let v_off = (start + ki) * hidden + h * head_dim;
                            for d in 0..head_dim {
                                acc[d] += w * f16_to_f32(v_f16[v_off + d]);
                            }
                        }
                        let o_off = (start + qi) * hidden + h * head_dim;
                        for d in 0..head_dim {
                            attn_out_f16[o_off + d] = f32_to_f16(acc[d]);
                        }
                    }
                }
            }

            gemm_f16_nt_cpu(
                &attn_out_f16,
                &lw.proj_weight,
                &mut hidden_f16,
                total_patches,
                hidden,
                hidden,
                1.0,
            );
            vit_bias_act_cpu_f16(
                &mut hidden_f16,
                lw.proj_bias.as_deref(),
                total_patches,
                hidden,
                VIT_ACT_IDENTITY,
            )?;

            vit_layernorm_cpu_f16(
                &hidden_f16,
                Some(&lw.norm2_weight),
                lw.norm2_bias.as_deref(),
                &mut norm_f16,
                total_patches,
                hidden,
                self.norm_eps,
            )?;

            gemm_f16_nt_cpu(
                &norm_f16,
                &lw.mlp_fc1_weight,
                &mut mlp_mid_f16,
                total_patches,
                inter,
                hidden,
                0.0,
            );
            vit_bias_act_cpu_f16(
                &mut mlp_mid_f16,
                lw.mlp_fc1_bias.as_deref(),
                total_patches,
                inter,
                VIT_ACT_GELU_TANH,
            )?;

            gemm_f16_nt_cpu(
                &mlp_mid_f16,
                &lw.mlp_fc2_weight,
                &mut hidden_f16,
                total_patches,
                hidden,
                inter,
                1.0,
            );
            vit_bias_act_cpu_f16(
                &mut hidden_f16,
                lw.mlp_fc2_bias.as_deref(),
                total_patches,
                hidden,
                VIT_ACT_IDENTITY,
            )?;

            if let Some(tap_pos) = self
                .geometry
                .deepstack_visual_indexes
                .iter()
                .position(|&idx| idx == layer_idx)
            {
                let tap_merger = weights
                    .deepstack_mergers
                    .iter()
                    .find(|(idx, _)| *idx == layer_idx)
                    .map(|(_, mw)| mw)
                    .ok_or_else(|| {
                        Sm75Error::InvalidConfig(format!(
                            "missing deepstack_mergers weights for configured deepstack_visual_indexes layer {layer_idx}"
                        ))
                    })?;
                deepstack_embeds[tap_pos].1 = run_merger_cpu(
                    tap_merger,
                    &hidden_f16,
                    total_patches,
                    total_merged_tokens,
                    hidden,
                    merged_dim,
                    out_hidden,
                    self.norm_eps,
                )?;
            }
        }

        // 4. Final VisionPatchMerger
        let patch_embeds_f16 = run_merger_cpu(
            &weights.merger,
            &hidden_f16,
            total_patches,
            total_merged_tokens,
            hidden,
            merged_dim,
            out_hidden,
            self.norm_eps,
        )?;

        let mrope_pos_ids =
            build_vision_only_mrope_3d_positions(&grid_thw, self.geometry.spatial_merge_size)?;

        Ok(VisionBatch {
            num_images: num_images as u32,
            tokens_per_image,
            grid_thw,
            patch_embeds_f16,
            deepstack_embeds,
            mrope_pos_ids,
            mrope_position_delta: 0,
            mm_block_hashes,
        })
    }

    /// Deterministic lightweight CPU/mock execution path exercising every ViT stage
    /// (Conv3d patch embed, exact bilinear 2D pos embed, 27 blocks with 2D RoPE +
    /// per-frame bidirectional attention + GELU MLP + DeepStack taps, and `2x2` `VisionPatchMerger`)
    /// without requiring on-disk weight files.
    fn encode_images_cpu(&self, preprocessed: &[PreprocessedImage]) -> Result<VisionBatch> {
        let num_images = preprocessed.len();
        let hidden = self.geometry.hidden_size as usize;
        let out_hidden = self.geometry.out_hidden_size as usize;
        let num_heads = self.geometry.num_heads as usize;
        let head_dim = self.geometry.head_dim() as usize;
        let merge = self.geometry.spatial_merge_size as usize;
        let merge_area = merge * merge;

        let mut grid_thw = Vec::with_capacity(num_images);
        let mut tokens_per_image = Vec::with_capacity(num_images);
        let mut mm_block_hashes = Vec::with_capacity(num_images);
        let mut cu_seqlens = Vec::with_capacity(num_images + 1);
        cu_seqlens.push(0usize);

        let mut total_patches = 0usize;
        for p in preprocessed {
            grid_thw.push(p.grid_thw);
            tokens_per_image.push(p.num_merged_tokens);
            mm_block_hashes.push(p.content_hash);
            let [t, h, w] = p.grid_thw;
            let frame_patches = (h as usize) * (w as usize);
            for _ in 0..t {
                total_patches += frame_patches;
                cu_seqlens.push(total_patches);
            }
        }

        // 1. Deterministic Conv3d patch embedding: [total_patches, patch_dim] -> [total_patches, hidden]
        let mut hidden_states = vec![0.0f32; total_patches * hidden];
        let mut patch_cursor = 0usize;
        for p in preprocessed {
            let patch_dim = p.patch_dim;
            let inv_norm = 1.0f32 / (patch_dim as f32).sqrt();
            let n_p = p.num_patches();
            for local in 0..n_p {
                let src = &p.patches_f32[local * patch_dim..(local + 1) * patch_dim];
                let dst = &mut hidden_states[patch_cursor * hidden..(patch_cursor + 1) * hidden];
                // Fold every patch pixel into hidden_size via deterministic strided projection
                // so every single pixel mutation propagates cleanly into the embedding vector.
                for (i, &v) in src.iter().enumerate() {
                    let d0 = i % hidden;
                    let d1 = (i * 7 + 13) % hidden;
                    let sign = if ((i ^ (i >> 3)) & 1) == 0 {
                        1.0f32
                    } else {
                        -1.0f32
                    };
                    dst[d0] += v * inv_norm;
                    dst[d1] += v * sign * (0.5 * inv_norm);
                }
                patch_cursor += 1;
            }
        }

        // 2. Exact bilinear 2D positional embedding interpolation (matching sm75_vit_pos_embed_bilinear_fp16)
        add_deterministic_bilinear_pos_embed(
            &mut hidden_states,
            &grid_thw,
            hidden,
            self.pos_table_grid_h as usize,
            self.pos_table_grid_w as usize,
            merge,
        );

        // 3. 2D ViT RoPE (cos, sin) frequency table for head_dim=72
        let cos_sin_2d = build_vit_rope_2d_cos_sin(
            &grid_thw,
            self.geometry.spatial_merge_size,
            head_dim as u32,
            self.rope_theta,
        )?;

        // Scratch buffers reused across all 27 layers
        let mut normed = vec![0.0f32; total_patches * hidden];
        let mut q = vec![0.0f32; total_patches * hidden];
        let mut k = vec![0.0f32; total_patches * hidden];
        let mut v = vec![0.0f32; total_patches * hidden];
        let mut attn_out = vec![0.0f32; total_patches * hidden];
        let mut deepstack_embeds: Vec<(u32, Vec<u16>)> = self
            .geometry
            .deepstack_visual_indexes
            .iter()
            .map(|&idx| (idx, Vec::new()))
            .collect();

        // 4. 27 ViT Transformer blocks
        for layer_idx in 0..self.geometry.depth {
            // 4a. LayerNorm1
            layer_norm_rows(&hidden_states, &mut normed, total_patches, hidden, self.norm_eps);

            // 4b. Lightweight structured Q, K, V projections
            let phase = (layer_idx as f32) * 0.13 + 0.1;
            let cq = phase.cos();
            let sq = phase.sin();
            let ck = (phase * 1.7).cos();
            let sk = (phase * 1.7).sin();
            let cv = (phase * 2.3).cos();
            let sv = (phase * 2.3).sin();

            for p in 0..total_patches {
                let row = &normed[p * hidden..(p + 1) * hidden];
                let q_row = &mut q[p * hidden..(p + 1) * hidden];
                let k_row = &mut k[p * hidden..(p + 1) * hidden];
                let v_row = &mut v[p * hidden..(p + 1) * hidden];
                for d in 0..hidden {
                    let partner = (d + 37) % hidden;
                    let a = row[d];
                    let b = row[partner];
                    q_row[d] = a * cq + b * sq;
                    k_row[d] = a * ck - b * sk;
                    v_row[d] = a * cv + b * sv;
                }
            }

            // 4c. Exact 2D ViT RoPE on Q and K
            apply_vit_rope_2d_f32(&mut q, &cos_sin_2d, total_patches, num_heads, head_dim)?;
            apply_vit_rope_2d_f32(&mut k, &cos_sin_2d, total_patches, num_heads, head_dim)?;

            // 4d. Unpadded varlen bidirectional per-frame multi-head attention
            let scale = (head_dim as f32).sqrt().recip();
            for seq_idx in 0..(cu_seqlens.len() - 1) {
                let start = cu_seqlens[seq_idx];
                let end = cu_seqlens[seq_idx + 1];
                let n_seq = end - start;
                if n_seq == 0 {
                    continue;
                }

                if n_seq <= CPU_MOCK_EXACT_ATTN_MAX_PATCHES {
                    let mut scores = [0.0f32; CPU_MOCK_EXACT_ATTN_MAX_PATCHES];
                    for h in 0..num_heads {
                        for qi in 0..n_seq {
                            let q_off = (start + qi) * hidden + h * head_dim;
                            let q_vec = &q[q_off..q_off + head_dim];
                            let mut max_s = f32::NEG_INFINITY;
                            for ki in 0..n_seq {
                                let k_off = (start + ki) * hidden + h * head_dim;
                                let k_vec = &k[k_off..k_off + head_dim];
                                let mut dot = 0.0f32;
                                for d in 0..head_dim {
                                    dot += q_vec[d] * k_vec[d];
                                }
                                let s = dot * scale;
                                scores[ki] = s;
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                            let mut denom = 0.0f32;
                            for s in &mut scores[..n_seq] {
                                *s = (*s - max_s).exp();
                                denom += *s;
                            }
                            let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };

                            let out_off = (start + qi) * hidden + h * head_dim;
                            let out_vec = &mut attn_out[out_off..out_off + head_dim];
                            out_vec.fill(0.0);
                            for ki in 0..n_seq {
                                let w = scores[ki] * inv_denom;
                                let v_off = (start + ki) * hidden + h * head_dim;
                                let v_vec = &v[v_off..v_off + head_dim];
                                for d in 0..head_dim {
                                    out_vec[d] += w * v_vec[d];
                                }
                            }
                        }
                    }
                } else {
                    // Bounded O(N) global bidirectional mixing for large resolutions in CPU mock mode.
                    let inv_n = 1.0f32 / (n_seq as f32);
                    let mut mean_v = vec![0.0f32; hidden];
                    for pi in start..end {
                        let v_row = &v[pi * hidden..(pi + 1) * hidden];
                        for d in 0..hidden {
                            mean_v[d] += v_row[d] * inv_n;
                        }
                    }
                    for pi in start..end {
                        let q_row = &q[pi * hidden..(pi + 1) * hidden];
                        let k_row = &k[pi * hidden..(pi + 1) * hidden];
                        let v_row = &v[pi * hidden..(pi + 1) * hidden];
                        let o_row = &mut attn_out[pi * hidden..(pi + 1) * hidden];
                        for h in 0..num_heads {
                            let base = h * head_dim;
                            let mut self_dot = 0.0f32;
                            for d in 0..head_dim {
                                self_dot += q_row[base + d] * k_row[base + d];
                            }
                            let gate = 1.0 / (1.0 + (-self_dot * scale).exp());
                            let inv_g = 1.0 - gate;
                            for d in 0..head_dim {
                                o_row[base + d] =
                                    gate * v_row[base + d] + inv_g * mean_v[base + d];
                            }
                        }
                    }
                }
            }

            // Residual add (attention branch scaled gently for depth=27 stability)
            let attn_scale = 0.12f32;
            for i in 0..hidden_states.len() {
                hidden_states[i] += attn_scale * attn_out[i];
            }

            // 4e. LayerNorm2 + gelu_pytorch_tanh MLP + residual add
            layer_norm_rows(&hidden_states, &mut normed, total_patches, hidden, self.norm_eps);
            let mlp_scale = 0.12f32;
            let shift = ((layer_idx as usize) * 19 + 5) % hidden;
            for p in 0..total_patches {
                let n_row = &normed[p * hidden..(p + 1) * hidden];
                let h_row = &mut hidden_states[p * hidden..(p + 1) * hidden];
                for d in 0..hidden {
                    let up = n_row[d] * 0.75 + n_row[(d + shift) % hidden] * 0.25;
                    let act = gelu_tanh_f32(up);
                    h_row[d] += mlp_scale * act;
                }
            }

            // 4f. DeepStack visual tap (post-shuffle LayerNorm + exact GELU)
            if let Some(tap_pos) = self
                .geometry
                .deepstack_visual_indexes
                .iter()
                .position(|&idx| idx == layer_idx)
            {
                deepstack_embeds[tap_pos].1 = vision_patch_merger_cpu(
                    &hidden_states,
                    total_patches,
                    hidden,
                    merge_area,
                    out_hidden,
                    self.norm_eps,
                    true,
                    layer_idx + 1,
                )?;
            }
        }

        // 5. Final VisionPatchMerger (pre-shuffle LayerNorm + 2x2 merge + exact GELU)
        let patch_embeds_f16 = vision_patch_merger_cpu(
            &hidden_states,
            total_patches,
            hidden,
            merge_area,
            out_hidden,
            self.norm_eps,
            false,
            0,
        )?;

        let mrope_pos_ids =
            build_vision_only_mrope_3d_positions(&grid_thw, self.geometry.spatial_merge_size)?;

        Ok(VisionBatch {
            num_images: num_images as u32,
            tokens_per_image,
            grid_thw,
            patch_embeds_f16,
            deepstack_embeds,
            mrope_pos_ids,
            mrope_position_delta: 0,
            mm_block_hashes,
        })
    }
}

enum MediaStorage<'a> {
    Borrowed(&'a [MediaInput]),
    Owned(Vec<MediaInput>),
}

impl MediaStorage<'_> {
    #[inline]
    fn as_slice(&self) -> &[MediaInput] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }

    fn release_image_rgb(&mut self, media_idx: usize) {
        if let Self::Owned(items) = self {
            if let Some(MediaInput::Image(img)) = items.get_mut(media_idx) {
                img.rgb_bytes.clear();
                img.rgb_bytes.shrink_to_fit();
            }
        }
    }

    fn release_video_frame_rgb(&mut self, media_idx: usize, frame_idx: usize) {
        if let Self::Owned(items) = self {
            if let Some(MediaInput::Video(vid)) = items.get_mut(media_idx) {
                if let Some(frame) = vid.frames.get_mut(frame_idx) {
                    frame.rgb_bytes.clear();
                    frame.rgb_bytes.shrink_to_fit();
                }
            }
        }
    }

    fn release_unreferenced(
        &mut self,
        img_refs: &HashMap<usize, usize>,
        vid_frame_refs: &HashMap<(usize, usize), usize>,
    ) {
        if let Self::Owned(items) = self {
            for (media_idx, item) in items.iter_mut().enumerate() {
                match item {
                    MediaInput::Image(img) => {
                        if img_refs.get(&media_idx).copied().unwrap_or(0) == 0 {
                            img.rgb_bytes.clear();
                            img.rgb_bytes.shrink_to_fit();
                        }
                    }
                    MediaInput::Video(vid) => {
                        for (fi, frame) in vid.frames.iter_mut().enumerate() {
                            if vid_frame_refs.get(&(media_idx, fi)).copied().unwrap_or(0) == 0 {
                                frame.rgb_bytes.clear();
                                frame.rgb_bytes.shrink_to_fit();
                            }
                        }
                    }
                }
            }
        }
    }

    fn release_all(&mut self) {
        if let Self::Owned(items) = self {
            for item in items.iter_mut() {
                match item {
                    MediaInput::Image(img) => {
                        img.rgb_bytes.clear();
                        img.rgb_bytes.shrink_to_fit();
                    }
                    MediaInput::Video(vid) => {
                        for frame in &mut vid.frames {
                            frame.rgb_bytes.clear();
                            frame.rgb_bytes.shrink_to_fit();
                        }
                    }
                }
            }
        }
    }
}

enum PlannedMediaSlice {
    Image {
        media_idx: usize,
        content_hash: [u8; 32],
        key: VisionEmbedKey,
    },
    VideoPair {
        media_idx: usize,
        frame_indices: Vec<usize>,
        out_h: u32,
        out_w: u32,
        expected_grid: [u32; 3],
        expected_tokens: u32,
        midpoint_ts_sec: f32,
        pair_hash: [u8; 32],
        key: VisionEmbedKey,
    },
}

impl VisionEncoder for Qwen3VisionTransformer {
    fn max_images_per_prompt(&self) -> u32 {
        self.max_images_per_prompt
    }

    fn encode_images(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        if let Some(ref cache) = self.embed_cache {
            return self.encode_images_with_cache(images, cache);
        }
        self.encode_images_uncached(images)
    }

    fn encode_media(&self, media: &[MediaInput]) -> Result<VisionBatch> {
        self.encode_media_slices(media, &self.video_preprocess)
    }
}

/// Non-blocking handle for a background image decode + ViT pre-encoding task.
///
/// Allows Rank 0 / `sm75-engine` to overlap image decoding and ViT execution with request
/// scheduling and decode steps without blocking the decode loop.
pub struct VisionPreencodeHandle {
    rx: mpsc::Receiver<Result<VisionBatch>>,
    join: Mutex<Option<std::thread::JoinHandle<()>>>,
    done: Arc<AtomicBool>,
}

impl std::fmt::Debug for VisionPreencodeHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisionPreencodeHandle")
            .field("finished", &self.is_finished())
            .finish()
    }
}

impl VisionPreencodeHandle {
    fn finished_err(err: Sm75Error) -> Self {
        let (tx, rx) = mpsc::sync_channel(1);
        let _ = tx.send(Err(err));
        Self {
            rx,
            join: Mutex::new(None),
            done: Arc::new(AtomicBool::new(true)),
        }
    }

    /// Returns true once the background worker has completed (or panicked).
    #[inline]
    pub fn is_finished(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    /// Non-blocking poll for the pre-encoded `VisionBatch`.
    pub fn try_recv(&self) -> std::result::Result<Result<VisionBatch>, mpsc::TryRecvError> {
        self.rx.try_recv()
    }

    /// Block until the background task finishes and join the worker thread cleanly.
    pub fn wait(self) -> Result<VisionBatch> {
        let recv_res = self.rx.recv();
        if let Ok(mut guard) = self.join.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
        recv_res.unwrap_or_else(|_| {
            Err(Sm75Error::Vision(
                "vision pre-encode worker thread terminated without producing a result".to_string(),
            ))
        })
    }

    /// Wait up to `timeout` for the background pre-encode task to finish.
    pub fn wait_timeout(
        &self,
        timeout: Duration,
    ) -> std::result::Result<Result<VisionBatch>, mpsc::RecvTimeoutError> {
        self.rx.recv_timeout(timeout)
    }
}

struct DoneFlagGuard {
    done: Arc<AtomicBool>,
}

impl Drop for DoneFlagGuard {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
    }
}

fn spawn_preencode_task<F>(task: F) -> VisionPreencodeHandle
where
    F: FnOnce() -> Result<VisionBatch> + Send + 'static,
{
    let (tx, rx) = mpsc::sync_channel(1);
    let done = Arc::new(AtomicBool::new(false));
    let done_bg = Arc::clone(&done);
    match std::thread::Builder::new()
        .name("sm75-vit-preencode".to_string())
        .spawn(move || {
            let _flag = DoneFlagGuard { done: done_bg };
            let out = task();
            let _ = tx.send(out);
        }) {
        Ok(handle) => VisionPreencodeHandle {
            rx,
            join: Mutex::new(Some(handle)),
            done,
        },
        Err(err) => VisionPreencodeHandle::finished_err(Sm75Error::Vision(format!(
            "failed to spawn vision pre-encode thread: {err}"
        ))),
    }
}

/// Spawn a non-blocking background ViT pre-encoding task for already-decoded images.
pub fn spawn_preencode_vision(
    encoder: Arc<Qwen3VisionTransformer>,
    images: Vec<DecodedImage>,
    cache: Option<Arc<VisionEmbedCache>>,
) -> VisionPreencodeHandle {
    spawn_preencode_task(move || match cache {
        Some(ref c) => encoder.encode_images_with_cache(&images, c),
        None => encoder.encode_images(&images),
    })
}

/// Spawn a non-blocking background ViT pre-encoding task for mixed ordered `MediaInput`
/// (still images + decoded videos), releasing host RGB buffers per chunk as they are encoded.
pub fn spawn_preencode_media(
    encoder: Arc<Qwen3VisionTransformer>,
    media: Vec<MediaInput>,
    video_cfg: VideoPreprocessConfig,
    cache: Option<Arc<VisionEmbedCache>>,
) -> VisionPreencodeHandle {
    spawn_preencode_task(move || {
        encoder.encode_media_owned_with_cache(media, &video_cfg, cache.as_deref())
    })
}

/// Spawn a non-blocking background decode + ViT pre-encoding task for raw data-URL / file sources.
pub fn spawn_preencode_vision_sources(
    encoder: Arc<Qwen3VisionTransformer>,
    sources: Vec<String>,
    cache: Option<Arc<VisionEmbedCache>>,
) -> VisionPreencodeHandle {
    spawn_preencode_task(move || {
        if !encoder.residency_mode().is_enabled() {
            return Err(Sm75Error::Vision(
                "Qwen vision encoder is disabled (SM75_VISION=0)".to_string(),
            ));
        }
        let refs: Vec<&str> = sources.iter().map(String::as_str).collect();
        let decoded = decode_image_sources(&refs)?;
        match cache {
            Some(ref c) => encoder.encode_images_with_cache(&decoded, c),
            None => encoder.encode_images(&decoded),
        }
    })
}

type QwenVisionLoader =
    dyn Fn(VisionResidencyMode) -> Result<Option<Qwen3VisionTransformer>> + Send + Sync;

struct QwenVisionHolderInner {
    mode: VisionResidencyMode,
    cache: Arc<VisionEmbedCache>,
    encoder: Mutex<Option<Arc<Qwen3VisionTransformer>>>,
    loader: Option<Arc<QwenVisionLoader>>,
}

/// Cloneable Rank-0 Qwen4/Qwen3.8 vision lifecycle holder matching `MuseVisionHolder`.
///
/// Supports `SM75_VISION=ephemeral|resident|0`, lazy host-weight initialization on first media
/// request, content-hashed `VisionEmbedCache` lookup (zero GPU upload on hit), and non-blocking
/// `spawn_preencode_vision` / `spawn_preencode_vision_sources`.
#[derive(Clone)]
pub struct QwenVisionHolder {
    inner: Arc<QwenVisionHolderInner>,
}

impl std::fmt::Debug for QwenVisionHolder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QwenVisionHolder")
            .field("mode", &self.inner.mode)
            .field("loaded", &self.is_loaded())
            .field("resident_gpu_bytes", &self.resident_gpu_bytes())
            .field("active_ephemeral_bytes", &self.active_ephemeral_bytes())
            .field("cache_stats", &self.cache_stats())
            .finish()
    }
}

impl QwenVisionHolder {
    /// Create an empty holder bound to `mode` and `cache`.
    pub fn new(mode: VisionResidencyMode, cache: Arc<VisionEmbedCache>) -> Self {
        Self {
            inner: Arc::new(QwenVisionHolderInner {
                mode,
                cache,
                encoder: Mutex::new(None),
                loader: None,
            }),
        }
    }

    /// Create a holder using `SM75_VISION` from the process environment (default `Ephemeral`).
    pub fn from_env_with_cache(cache: Arc<VisionEmbedCache>) -> Self {
        Self::new(parse_vision_residency_mode_env(), cache)
    }

    /// Wrap an already-constructed `Qwen3VisionTransformer` together with `cache`.
    pub fn from_encoder(
        encoder: Arc<Qwen3VisionTransformer>,
        cache: Arc<VisionEmbedCache>,
    ) -> Self {
        let mode = encoder.residency_mode();
        Self {
            inner: Arc::new(QwenVisionHolderInner {
                mode,
                cache,
                encoder: Mutex::new(Some(encoder)),
                loader: None,
            }),
        }
    }

    /// Create a lazily initialized holder; `loader` runs at most once on the first media request.
    pub fn with_lazy_loader<F>(
        mode: VisionResidencyMode,
        cache: Arc<VisionEmbedCache>,
        loader: F,
    ) -> Self
    where
        F: Fn(VisionResidencyMode) -> Result<Option<Qwen3VisionTransformer>> + Send + Sync + 'static,
    {
        Self {
            inner: Arc::new(QwenVisionHolderInner {
                mode,
                cache,
                encoder: Mutex::new(None),
                loader: Some(Arc::new(loader)),
            }),
        }
    }

    #[inline]
    pub fn mode(&self) -> VisionResidencyMode {
        self.inner.mode
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.inner.mode.is_enabled()
    }

    #[inline]
    pub fn cache(&self) -> &Arc<VisionEmbedCache> {
        &self.inner.cache
    }

    pub fn is_loaded(&self) -> bool {
        self.inner
            .encoder
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false)
    }

    pub fn set_encoder(&self, encoder: Arc<Qwen3VisionTransformer>) {
        if let Ok(mut guard) = self.inner.encoder.lock() {
            *guard = Some(encoder);
        }
    }

    /// Return the active encoder, invoking the lazy loader if configured and not yet loaded.
    pub fn ensure_encoder(&self) -> Result<Arc<Qwen3VisionTransformer>> {
        if !self.inner.mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "Qwen vision encoder is disabled (SM75_VISION=0)".to_string(),
            ));
        }
        let mut guard = self
            .inner
            .encoder
            .lock()
            .map_err(|_| Sm75Error::Internal("QwenVisionHolder encoder mutex poisoned".to_string()))?;
        if let Some(ref enc) = *guard {
            return Ok(Arc::clone(enc));
        }
        let loader = self.inner.loader.as_ref().ok_or_else(|| {
            Sm75Error::Vision("Qwen vision encoder is not loaded on this rank".to_string())
        })?;
        let built = loader(self.inner.mode)?.ok_or_else(|| {
            Sm75Error::Vision("Qwen vision weights not found in model checkpoint".to_string())
        })?;
        let arc = Arc::new(built);
        *guard = Some(Arc::clone(&arc));
        Ok(arc)
    }

    pub fn active_ephemeral_bytes(&self) -> usize {
        self.inner
            .encoder
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|e| e.active_ephemeral_bytes()))
            .unwrap_or(0)
    }

    pub fn peak_ephemeral_bytes(&self) -> usize {
        self.inner
            .encoder
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|e| e.peak_ephemeral_bytes()))
            .unwrap_or(0)
    }

    pub fn resident_gpu_bytes(&self) -> usize {
        self.inner
            .encoder
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|e| e.resident_gpu_bytes()))
            .unwrap_or(0)
    }

    pub fn host_weight_bytes(&self) -> usize {
        self.inner
            .encoder
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|e| e.host_weight_bytes()))
            .unwrap_or(0)
    }

    #[inline]
    pub fn cache_stats(&self) -> VisionCacheStats {
        self.inner.cache.stats()
    }

    /// Release any resident GPU weight allocations, dropping `resident_gpu_bytes()` to `0`.
    pub fn release_gpu_weights(&self) {
        if let Ok(guard) = self.inner.encoder.lock() {
            if let Some(ref enc) = *guard {
                enc.release_gpu_weights();
            }
        }
    }

    /// Encode decoded images through `self.cache` with zero GPU upload on cache hit.
    pub fn encode_images(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        let enc = self.ensure_encoder()?;
        enc.encode_images_with_cache(images, &self.inner.cache)
    }

    /// Encode decoded images through `self.cache` and compute full mixed text + image 3D MRoPE IDs.
    pub fn encode_images_with_prompt(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
        image_token_id: u32,
        vision_start_token_id: u32,
    ) -> Result<VisionBatch> {
        let enc = self.ensure_encoder()?;
        enc.encode_images_with_prompt_and_cache(
            images,
            token_ids,
            image_token_id,
            vision_start_token_id,
            &self.inner.cache,
        )
    }

    /// Encode decoded images through `self.cache` and return `(VisionBatch, mrope_position_delta)`.
    pub fn encode_images_with_prompt_and_delta(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
        image_token_id: u32,
        vision_start_token_id: u32,
    ) -> Result<(VisionBatch, i32)> {
        let enc = self.ensure_encoder()?;
        enc.encode_images_with_prompt_and_delta_and_cache(
            images,
            token_ids,
            image_token_id,
            vision_start_token_id,
            &self.inner.cache,
        )
    }

    /// Encode mixed ordered still images and decoded videos through `self.cache`.
    pub fn encode_media_slices(
        &self,
        media: &[MediaInput],
        video_cfg: &VideoPreprocessConfig,
    ) -> Result<VisionBatch> {
        let enc = self.ensure_encoder()?;
        enc.encode_media_slices_with_cache(media, video_cfg, &self.inner.cache)
    }

    /// Encode owned `Vec<MediaInput>` through `self.cache`, releasing host RGB buffers per chunk.
    pub fn encode_media_owned(
        &self,
        media: Vec<MediaInput>,
        video_cfg: &VideoPreprocessConfig,
    ) -> Result<VisionBatch> {
        let enc = self.ensure_encoder()?;
        enc.encode_media_owned_with_cache(media, video_cfg, Some(&self.inner.cache))
    }

    /// Spawn non-blocking background ViT pre-encoding for mixed ordered `MediaInput`
    /// (still images + decoded videos), using `self.cache` and releasing host RGB buffers per chunk.
    pub fn spawn_preencode_media(
        &self,
        media: Vec<MediaInput>,
        video_cfg: VideoPreprocessConfig,
    ) -> VisionPreencodeHandle {
        let holder = self.clone();
        spawn_preencode_task(move || holder.encode_media_owned(media, &video_cfg))
    }

    /// Spawn non-blocking background ViT pre-encoding (including lazy load if not yet initialized).
    pub fn spawn_preencode_vision(&self, images: Vec<DecodedImage>) -> VisionPreencodeHandle {
        let holder = self.clone();
        spawn_preencode_task(move || holder.encode_images(&images))
    }

    /// Spawn non-blocking background decode + ViT pre-encoding for data-URL / file sources.
    pub fn spawn_preencode_vision_sources(&self, sources: Vec<String>) -> VisionPreencodeHandle {
        let holder = self.clone();
        spawn_preencode_task(move || {
            if !holder.is_enabled() {
                return Err(Sm75Error::Vision(
                    "Qwen vision encoder is disabled (SM75_VISION=0)".to_string(),
                ));
            }
            let refs: Vec<&str> = sources.iter().map(String::as_str).collect();
            let decoded = decode_image_sources(&refs)?;
            holder.encode_images(&decoded)
        })
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_merger_gpu(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    mw: &VisionMergerWeights,
    hidden_dev_ptr: *const c_void,
    norm_dev_ptr: *mut c_void,
    merge_mid_dev_ptr: *mut c_void,
    merge_out_dev_ptr: *mut c_void,
    total_patches: usize,
    total_merged_tokens: usize,
    hidden: usize,
    merged_dim: usize,
    out_hidden: usize,
    norm_eps: f32,
    raw_stream: Sm75Stream,
) -> Result<()> {
    if mw.use_postshuffle_norm {
        // DeepStack merger: view(-1, merged_dim) FIRST, then LayerNorm(merged_dim)
        aot.vit_layernorm_fp16(
            hidden_dev_ptr.cast(),
            mw.norm_weight.as_ptr().cast(),
            opt_dev_ptr(mw.norm_bias.as_ref()).cast(),
            norm_dev_ptr.cast(),
            total_merged_tokens as i64,
            merged_dim as i32,
            norm_eps,
            raw_stream,
        )?;
    } else {
        // Main merger: LayerNorm(hidden) FIRST, then zero-copy view(-1, merged_dim)
        aot.vit_layernorm_fp16(
            hidden_dev_ptr.cast(),
            mw.norm_weight.as_ptr().cast(),
            opt_dev_ptr(mw.norm_bias.as_ref()).cast(),
            norm_dev_ptr.cast(),
            total_patches as i64,
            hidden as i32,
            norm_eps,
            raw_stream,
        )?;
    }
    cublas.gemm_f16_row_major_nt(
        total_merged_tokens as i32,
        merged_dim as i32,
        merged_dim as i32,
        1.0,
        (norm_dev_ptr as *const c_void).cast(),
        mw.fc1_weight.as_ptr(),
        0.0,
        merge_mid_dev_ptr.cast(),
    )?;
    aot.vit_bias_act_fp16(
        merge_mid_dev_ptr.cast(),
        opt_dev_ptr(mw.fc1_bias.as_ref()).cast(),
        total_merged_tokens as i64,
        merged_dim as i32,
        VIT_ACT_GELU_EXACT,
        raw_stream,
    )?;
    cublas.gemm_f16_row_major_nt(
        total_merged_tokens as i32,
        out_hidden as i32,
        merged_dim as i32,
        1.0,
        (merge_mid_dev_ptr as *const c_void).cast(),
        mw.fc2_weight.as_ptr(),
        0.0,
        merge_out_dev_ptr.cast(),
    )?;
    if let Some(ref b) = mw.fc2_bias {
        aot.vit_bias_act_fp16(
            merge_out_dev_ptr.cast(),
            b.as_ptr().cast(),
            total_merged_tokens as i64,
            out_hidden as i32,
            VIT_ACT_IDENTITY,
            raw_stream,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_merger_cpu(
    mw: &VisionMergerHostWeights,
    hidden_f16: &[u16],
    total_patches: usize,
    total_merged_tokens: usize,
    hidden: usize,
    merged_dim: usize,
    out_hidden: usize,
    norm_eps: f32,
) -> Result<Vec<u16>> {
    let mut norm_f16 = vec![0u16; total_patches * hidden];
    if mw.use_postshuffle_norm {
        vit_layernorm_cpu_f16(
            hidden_f16,
            Some(&mw.norm_weight),
            mw.norm_bias.as_deref(),
            &mut norm_f16,
            total_merged_tokens,
            merged_dim,
            norm_eps,
        )?;
    } else {
        vit_layernorm_cpu_f16(
            hidden_f16,
            Some(&mw.norm_weight),
            mw.norm_bias.as_deref(),
            &mut norm_f16,
            total_patches,
            hidden,
            norm_eps,
        )?;
    }
    let mut mid_f16 = vec![0u16; total_merged_tokens * merged_dim];
    gemm_f16_nt_cpu(
        &norm_f16,
        &mw.fc1_weight,
        &mut mid_f16,
        total_merged_tokens,
        merged_dim,
        merged_dim,
        0.0,
    );
    vit_bias_act_cpu_f16(
        &mut mid_f16,
        mw.fc1_bias.as_deref(),
        total_merged_tokens,
        merged_dim,
        VIT_ACT_GELU_EXACT,
    )?;

    let mut out_f16 = vec![0u16; total_merged_tokens * out_hidden];
    gemm_f16_nt_cpu(
        &mid_f16,
        &mw.fc2_weight,
        &mut out_f16,
        total_merged_tokens,
        out_hidden,
        merged_dim,
        0.0,
    );
    vit_bias_act_cpu_f16(
        &mut out_f16,
        mw.fc2_bias.as_deref(),
        total_merged_tokens,
        out_hidden,
        VIT_ACT_IDENTITY,
    )?;
    Ok(out_f16)
}

/// Exact FP16 row-major GEMM `C = A @ B^T + beta * C` with FP32 accumulation matching cuBLAS `gemm_f16_row_major_nt`.
fn gemm_f16_nt_cpu(
    a: &[u16],
    b: &[u16],
    c: &mut [u16],
    m: usize,
    n: usize,
    k: usize,
    beta: f32,
) {
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for j in 0..n {
            let b_row = &b[j * k..(j + 1) * k];
            let mut acc = 0.0f32;
            for l in 0..k {
                acc += f16_to_f32(a_row[l]) * f16_to_f32(b_row[l]);
            }
            if beta != 0.0 {
                acc += beta * f16_to_f32(c_row[j]);
            }
            c_row[j] = f32_to_f16(acc);
        }
    }
}

fn layer_norm_rows(src: &[f32], dst: &mut [f32], rows: usize, dim: usize, eps: f32) {
    let inv_dim = 1.0f32 / (dim as f32);
    for r in 0..rows {
        let s = &src[r * dim..(r + 1) * dim];
        let o = &mut dst[r * dim..(r + 1) * dim];
        let mut mean = 0.0f32;
        for &x in s {
            mean += x;
        }
        mean *= inv_dim;
        let mut var = 0.0f32;
        for &x in s {
            let d = x - mean;
            var += d * d;
        }
        let inv_std = (var * inv_dim + eps).sqrt().recip();
        for i in 0..dim {
            o[i] = (s[i] - mean) * inv_std;
        }
    }
}

/// Deterministic FP16-quantized learned positional table lookup + exact bilinear interpolation
/// matching `sm75_vit_pos_embed_bilinear_fp16` without allocating a 5+ MB mock table.
fn add_deterministic_bilinear_pos_embed(
    hidden_states: &mut [f32],
    grid_thw: &[[u32; 3]],
    hidden_size: usize,
    table_grid_h: usize,
    table_grid_w: usize,
    spatial_merge_size: usize,
) {
    #[inline]
    fn pos_table_entry(ty: usize, tx: usize, d: usize, table_h: usize, table_w: usize) -> f32 {
        let yn = (ty as f32) / (table_h.max(1) as f32);
        let xn = (tx as f32) / (table_w.max(1) as f32);
        let freq = 1.0f32 + ((d % 32) as f32) * 0.25;
        let raw = 0.05f32 * ((yn * freq * 3.1415927).sin() + (xn * freq * 3.1415927).cos());
        f16_to_f32(f32_to_f16(raw))
    }

    let m = spatial_merge_size;
    let mut patch_cursor = 0usize;

    for &[t_u, h_u, w_u] in grid_thw {
        let t = t_u as usize;
        let h = h_u as usize;
        let w = w_u as usize;
        let frame_patches = h * w;
        let use_merge = m > 1 && (h % m == 0) && (w % m == 0);

        for local in 0..(t * frame_patches) {
            let fp = local % frame_patches;
            let (r, c) = if use_merge {
                let block_area = m * m;
                let num_bw = w / m;
                let block_idx = fp / block_area;
                let intra_idx = fp % block_area;
                let bh = block_idx / num_bw;
                let bw = block_idx % num_bw;
                let mh = intra_idx / m;
                let mw = intra_idx % m;
                (bh * m + mh, bw * m + mw)
            } else {
                (fp / w, fp % w)
            };

            let y_norm = if h > 1 && table_grid_h > 1 {
                let max_y = (table_grid_h - 1) as f32;
                if r >= h - 1 {
                    max_y
                } else {
                    ((r as f32) * max_y / ((h - 1) as f32)).clamp(0.0, max_y)
                }
            } else {
                0.0f32
            };
            let x_norm = if w > 1 && table_grid_w > 1 {
                let max_x = (table_grid_w - 1) as f32;
                if c >= w - 1 {
                    max_x
                } else {
                    ((c as f32) * max_x / ((w - 1) as f32)).clamp(0.0, max_x)
                }
            } else {
                0.0f32
            };

            let y0 = (y_norm.floor() as usize).min(table_grid_h - 1);
            let x0 = (x_norm.floor() as usize).min(table_grid_w - 1);
            let y1 = (y0 + 1).min(table_grid_h - 1);
            let x1 = (x0 + 1).min(table_grid_w - 1);
            let dy = y_norm - (y0 as f32);
            let dx = x_norm - (x0 as f32);

            let w00 = (1.0 - dy) * (1.0 - dx);
            let w01 = (1.0 - dy) * dx;
            let w10 = dy * (1.0 - dx);
            let w11 = dy * dx;

            let row =
                &mut hidden_states[patch_cursor * hidden_size..(patch_cursor + 1) * hidden_size];
            for (d, val) in row.iter_mut().enumerate() {
                let p00 = pos_table_entry(y0, x0, d, table_grid_h, table_grid_w);
                let p01 = pos_table_entry(y0, x1, d, table_grid_h, table_grid_w);
                let p10 = pos_table_entry(y1, x0, d, table_grid_h, table_grid_w);
                let p11 = pos_table_entry(y1, x1, d, table_grid_h, table_grid_w);
                *val += w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11;
            }
            patch_cursor += 1;
        }
    }
}

/// Deterministic `VisionPatchMerger` (`merge_area * hidden_size -> out_hidden_size`) in CPU/mock mode.
#[allow(clippy::too_many_arguments)]
fn vision_patch_merger_cpu(
    hidden_states: &[f32],
    total_patches: usize,
    hidden_size: usize,
    merge_area: usize,
    out_hidden_size: usize,
    norm_eps: f32,
    use_postshuffle_norm: bool,
    tap_seed: u32,
) -> Result<Vec<u16>> {
    if total_patches % merge_area != 0 {
        return Err(Sm75Error::Vision(format!(
            "VisionPatchMerger total_patches ({total_patches}) not divisible by merge_area ({merge_area})"
        )));
    }
    let num_merged = total_patches / merge_area;
    let merged_dim = merge_area * hidden_size;
    let mut normed = vec![0.0f32; total_patches * hidden_size];
    if use_postshuffle_norm {
        layer_norm_rows(hidden_states, &mut normed, num_merged, merged_dim, norm_eps);
    } else {
        layer_norm_rows(hidden_states, &mut normed, total_patches, hidden_size, norm_eps);
    }

    let mut out_f16 = Vec::with_capacity(num_merged * out_hidden_size);
    let seed_off = (tap_seed as usize) * 131;
    let inv_k = 1.0f32 / (merge_area as f32).sqrt();

    for tok in 0..num_merged {
        let group = &normed[tok * merged_dim..(tok + 1) * merged_dim];
        for o in 0..out_hidden_size {
            let i0 = (o + seed_off) % merged_dim;
            let i1 = (o * 3 + 17 + seed_off) % merged_dim;
            let i2 = (o * 7 + 53 + seed_off) % merged_dim;
            let i3 = (o * 11 + 97 + seed_off) % merged_dim;
            let mid = (group[i0] + 0.5 * group[i1] - 0.5 * group[i2] + 0.25 * group[i3]) * inv_k;
            let proj = gelu_exact_f32(mid) + 0.25 * group[i0];
            out_f16.push(f32_to_f16(proj));
        }
    }
    Ok(out_f16)
}

fn check_len(name: &str, actual: usize, expected: usize) -> Result<()> {
    if actual != expected {
        return Err(Sm75Error::InvalidConfig(format!(
            "VisionHostWeights {name} len={actual}, expected={expected}"
        )));
    }
    Ok(())
}

fn check_bytes(name: &str, actual: usize, expected: usize) -> Result<()> {
    if actual != expected {
        return Err(Sm75Error::InvalidConfig(format!(
            "VisionGpuWeights {name} bytes={actual}, expected={expected}"
        )));
    }
    Ok(())
}

fn validate_host_merger(
    name: &str,
    mw: &VisionMergerHostWeights,
    hidden: usize,
    merged_dim: usize,
    out_hidden: usize,
) -> Result<()> {
    let norm_dim = if mw.use_postshuffle_norm {
        merged_dim
    } else {
        hidden
    };
    check_len(&format!("{name}.norm.weight"), mw.norm_weight.len(), norm_dim)?;
    if let Some(ref b) = mw.norm_bias {
        check_len(&format!("{name}.norm.bias"), b.len(), norm_dim)?;
    }
    check_len(
        &format!("{name}.linear_fc1.weight"),
        mw.fc1_weight.len(),
        merged_dim * merged_dim,
    )?;
    if let Some(ref b) = mw.fc1_bias {
        check_len(&format!("{name}.linear_fc1.bias"), b.len(), merged_dim)?;
    }
    check_len(
        &format!("{name}.linear_fc2.weight"),
        mw.fc2_weight.len(),
        out_hidden * merged_dim,
    )?;
    if let Some(ref b) = mw.fc2_bias {
        check_len(&format!("{name}.linear_fc2.bias"), b.len(), out_hidden)?;
    }
    Ok(())
}

fn validate_gpu_merger(
    name: &str,
    mw: &VisionMergerWeights,
    hidden: usize,
    merged_dim: usize,
    out_hidden: usize,
) -> Result<()> {
    let norm_dim = if mw.use_postshuffle_norm {
        merged_dim
    } else {
        hidden
    };
    check_bytes(&format!("{name}.norm.weight"), mw.norm_weight.len(), norm_dim * 2)?;
    if let Some(ref b) = mw.norm_bias {
        check_bytes(&format!("{name}.norm.bias"), b.len(), norm_dim * 2)?;
    }
    check_bytes(
        &format!("{name}.linear_fc1.weight"),
        mw.fc1_weight.len(),
        merged_dim * merged_dim * 2,
    )?;
    if let Some(ref b) = mw.fc1_bias {
        check_bytes(&format!("{name}.linear_fc1.bias"), b.len(), merged_dim * 2)?;
    }
    check_bytes(
        &format!("{name}.linear_fc2.weight"),
        mw.fc2_weight.len(),
        out_hidden * merged_dim * 2,
    )?;
    if let Some(ref b) = mw.fc2_bias {
        check_bytes(&format!("{name}.linear_fc2.bias"), b.len(), out_hidden * 2)?;
    }
    Ok(())
}

fn upload_f16_buf(runtime: &Arc<CudaRuntime>, data: &[u16]) -> Result<DeviceBuffer> {
    let bytes = u16_slice_as_bytes(data);
    let mut buf = runtime.alloc_device(bytes.len())?;
    buf.copy_from_host(bytes)?;
    Ok(buf)
}

fn upload_opt_f16_buf(
    runtime: &Arc<CudaRuntime>,
    data: Option<&[u16]>,
) -> Result<Option<DeviceBuffer>> {
    match data {
        Some(slice) => Ok(Some(upload_f16_buf(runtime, slice)?)),
        None => Ok(None),
    }
}

fn upload_merger_weights(
    runtime: &Arc<CudaRuntime>,
    mw: &VisionMergerHostWeights,
) -> Result<VisionMergerWeights> {
    Ok(VisionMergerWeights {
        use_postshuffle_norm: mw.use_postshuffle_norm,
        norm_weight: upload_f16_buf(runtime, &mw.norm_weight)?,
        norm_bias: upload_opt_f16_buf(runtime, mw.norm_bias.as_deref())?,
        fc1_weight: upload_f16_buf(runtime, &mw.fc1_weight)?,
        fc1_bias: upload_opt_f16_buf(runtime, mw.fc1_bias.as_deref())?,
        fc2_weight: upload_f16_buf(runtime, &mw.fc2_weight)?,
        fc2_bias: upload_opt_f16_buf(runtime, mw.fc2_bias.as_deref())?,
    })
}

#[inline]
fn opt_dev_ptr(buf: Option<&DeviceBuffer>) -> *const c_void {
    match buf {
        Some(b) => b.as_ptr().cast(),
        None => std::ptr::null(),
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

fn parse_json_u32_in_obj(json: &str, key: &str) -> Option<u32> {
    let needle = format!("\"{key}\"");
    let pos = json.find(&needle)?;
    let rest = &json[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let end = after
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(after.len());
    if end == 0 {
        return None;
    }
    after[..end].parse::<u32>().ok()
}

fn parse_json_u32_array_in_obj(json: &str, key: &str) -> Result<Option<Vec<u32>>> {
    let needle = format!("\"{key}\"");
    let Some(pos) = json.find(&needle) else {
        return Ok(None);
    };
    let rest = &json[pos + needle.len()..];
    let Some(colon) = rest.find(':') else {
        return Ok(None);
    };
    let after = rest[colon + 1..].trim_start();
    if after.starts_with("null") {
        return Ok(Some(Vec::new()));
    }
    if !after.starts_with('[') {
        return Err(Sm75Error::InvalidConfig(format!(
            "vision_config.{key} expected JSON array"
        )));
    }
    let close = after.find(']').ok_or_else(|| {
        Sm75Error::InvalidConfig(format!("vision_config.{key} unterminated JSON array"))
    })?;
    let inner = after[1..close].trim();
    if inner.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let mut vals = Vec::new();
    for item in inner.split(',') {
        let tok = item.trim();
        let v = tok.parse::<u32>().map_err(|_| {
            Sm75Error::InvalidConfig(format!(
                "vision_config.{key} invalid unsigned integer entry '{tok}'"
            ))
        })?;
        vals.push(v);
    }
    Ok(Some(vals))
}

#[inline]
fn u16_slice_as_bytes(slice: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

#[inline]
fn u16_slice_as_mut_bytes(slice: &mut [u16]) -> &mut [u8] {
    unsafe {
        std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(slice))
    }
}

#[inline]
fn i32_slice_as_bytes(slice: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

#[inline]
fn f32_slice_as_bytes(slice: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_deepstack_merger_weights_returns_invalid_config_error() {
        let geom = VisionGeometry {
            depth: 2,
            hidden_size: 16,
            intermediate_size: 32,
            num_heads: 2,
            out_hidden_size: 24,
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            deepstack_visual_indexes: vec![1],
            video_token_id: None,
            video_min_pixels: 4096,
            video_max_pixels: 25_165_824,
        };
        let hidden = geom.hidden_size as usize;
        let inter = geom.intermediate_size as usize;
        let out_hidden = geom.out_hidden_size as usize;
        let merged_dim = 4 * hidden;
        let patch_dim = PreprocessConfig::from_geometry(&geom).patch_dim();

        let make_layer = || VisionLayerHostWeights {
            norm1_weight: vec![f32_to_f16(1.0); hidden],
            norm1_bias: None,
            qkv_weight: vec![0u16; 3 * hidden * hidden],
            qkv_bias: None,
            proj_weight: vec![0u16; hidden * hidden],
            proj_bias: None,
            norm2_weight: vec![f32_to_f16(1.0); hidden],
            norm2_bias: None,
            mlp_fc1_weight: vec![0u16; inter * hidden],
            mlp_fc1_bias: None,
            mlp_fc2_weight: vec![0u16; hidden * inter],
            mlp_fc2_bias: None,
        };
        let host = VisionHostWeights {
            patch_embed_weight: vec![0u16; hidden * patch_dim],
            patch_embed_bias: None,
            pos_table: vec![0u16; 4 * 4 * hidden],
            table_grid_h: 4,
            table_grid_w: 4,
            layers: vec![make_layer(), make_layer()],
            merger: VisionMergerHostWeights {
                use_postshuffle_norm: false,
                norm_weight: vec![f32_to_f16(1.0); hidden],
                norm_bias: None,
                fc1_weight: vec![0u16; merged_dim * merged_dim],
                fc1_bias: None,
                fc2_weight: vec![0u16; out_hidden * merged_dim],
                fc2_bias: None,
            },
            deepstack_mergers: Vec::new(),
        };

        assert!(matches!(
            host.validate(&geom, patch_dim),
            Err(Sm75Error::InvalidConfig(_))
        ));
        assert!(matches!(
            Qwen3VisionTransformer::new(geom).unwrap().with_host_weights(host),
            Err(Sm75Error::InvalidConfig(_))
        ));
    }

    #[test]
    fn vision_residency_mode_parsing_matches_muse_contract() {
        assert_eq!(parse_vision_residency_mode(None), VisionResidencyMode::Ephemeral);
        assert_eq!(parse_vision_residency_mode(Some("")), VisionResidencyMode::Ephemeral);
        assert_eq!(
            parse_vision_residency_mode(Some("ephemeral")),
            VisionResidencyMode::Ephemeral
        );
        assert_eq!(parse_vision_residency_mode(Some("1")), VisionResidencyMode::Ephemeral);
        assert_eq!(
            parse_vision_residency_mode(Some("resident")),
            VisionResidencyMode::Resident
        );
        assert_eq!(parse_vision_residency_mode(Some("0")), VisionResidencyMode::Disabled);
        assert_eq!(
            parse_vision_residency_mode(Some("false")),
            VisionResidencyMode::Disabled
        );
        assert_eq!(
            parse_vision_residency_mode(Some("disabled")),
            VisionResidencyMode::Disabled
        );
        assert!(VisionResidencyMode::Ephemeral.is_enabled());
        assert!(VisionResidencyMode::Resident.is_enabled());
        assert!(!VisionResidencyMode::Disabled.is_enabled());
        assert_eq!(
            VisionResidencyMode::from_muse_mode(VisionResidencyMode::Ephemeral.to_muse_mode()),
            VisionResidencyMode::Ephemeral
        );
    }

    #[test]
    fn ephemeral_scope_guard_resets_to_zero_on_drop_error_and_panic() {
        let active = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);

        // Normal scope exit + dynamic byte adjustment.
        {
            let mut g = EphemeralScopeGuard::enter(&active, Some(&peak), 1024);
            assert_eq!(active.load(Ordering::Acquire), 1024);
            assert_eq!(g.tracked_bytes(), 1024);
            g.set_bytes(2048);
            assert_eq!(active.load(Ordering::Acquire), 2048);
            g.set_bytes(512);
            assert_eq!(active.load(Ordering::Acquire), 512);
        }
        assert_eq!(active.load(Ordering::Acquire), 0);
        assert_eq!(peak.load(Ordering::Acquire), 2048);

        // Early error exit.
        let err_res: Result<()> = (|| {
            let _g = EphemeralScopeGuard::enter(&active, Some(&peak), 777);
            assert_eq!(active.load(Ordering::Acquire), 777);
            Err(Sm75Error::Vision("simulated upload failure".to_string()))
        })();
        assert!(err_res.is_err());
        assert_eq!(active.load(Ordering::Acquire), 0);

        // Panic unwind.
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _g = EphemeralScopeGuard::enter(&active, Some(&peak), 4096);
            assert_eq!(active.load(Ordering::Acquire), 4096);
            panic!("simulated kernel panic");
        }));
        assert!(panic_res.is_err());
        assert_eq!(active.load(Ordering::Acquire), 0);
        assert_eq!(peak.load(Ordering::Acquire), 4096);
    }

    #[test]
    fn qwen_vision_holder_ephemeral_cache_hit_miss_and_async_preencode() {
        let geom = VisionGeometry {
            depth: 1,
            hidden_size: 16,
            intermediate_size: 32,
            num_heads: 2,
            out_hidden_size: 24,
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            deepstack_visual_indexes: vec![0],
            video_token_id: None,
            video_min_pixels: 4096,
            video_max_pixels: 25_165_824,
        };
        let hidden = geom.hidden_size as usize;
        let inter = geom.intermediate_size as usize;
        let out_hidden = geom.out_hidden_size as usize;
        let merged_dim = 4 * hidden;
        let patch_dim = PreprocessConfig::from_geometry(&geom).patch_dim();

        let make_vec = |len: usize, bias: f32| -> Vec<u16> {
            (0..len)
                .map(|i| f32_to_f16(((i % 13) as f32 - 6.0) * 0.02 + bias))
                .collect()
        };
        let host = Arc::new(VisionHostWeights {
            patch_embed_weight: make_vec(hidden * patch_dim, 0.0),
            patch_embed_bias: Some(make_vec(hidden, 0.01)),
            pos_table: make_vec(4 * 4 * hidden, 0.0),
            table_grid_h: 4,
            table_grid_w: 4,
            layers: vec![VisionLayerHostWeights {
                norm1_weight: vec![f32_to_f16(1.0); hidden],
                norm1_bias: Some(make_vec(hidden, 0.0)),
                qkv_weight: make_vec(3 * hidden * hidden, 0.0),
                qkv_bias: Some(make_vec(3 * hidden, 0.0)),
                proj_weight: make_vec(hidden * hidden, 0.0),
                proj_bias: Some(make_vec(hidden, 0.0)),
                norm2_weight: vec![f32_to_f16(1.0); hidden],
                norm2_bias: Some(make_vec(hidden, 0.0)),
                mlp_fc1_weight: make_vec(inter * hidden, 0.0),
                mlp_fc1_bias: Some(make_vec(inter, 0.0)),
                mlp_fc2_weight: make_vec(hidden * inter, 0.0),
                mlp_fc2_bias: Some(make_vec(hidden, 0.0)),
            }],
            merger: VisionMergerHostWeights {
                use_postshuffle_norm: false,
                norm_weight: vec![f32_to_f16(1.0); hidden],
                norm_bias: None,
                fc1_weight: make_vec(merged_dim * merged_dim, 0.0),
                fc1_bias: None,
                fc2_weight: make_vec(out_hidden * merged_dim, 0.0),
                fc2_bias: None,
            },
            deepstack_mergers: vec![(
                0,
                VisionMergerHostWeights {
                    use_postshuffle_norm: true,
                    norm_weight: vec![f32_to_f16(1.0); merged_dim],
                    norm_bias: None,
                    fc1_weight: make_vec(merged_dim * merged_dim, 0.01),
                    fc1_bias: None,
                    fc2_weight: make_vec(out_hidden * merged_dim, 0.0),
                    fc2_bias: None,
                },
            )],
        });

        let cache = Arc::new(VisionEmbedCache::new(1024 * 1024));
        let load_calls = Arc::new(AtomicUsize::new(0));
        let load_calls_cb = Arc::clone(&load_calls);
        let geom_cb = geom.clone();
        let host_cb = Arc::clone(&host);
        let holder = QwenVisionHolder::with_lazy_loader(
            VisionResidencyMode::Ephemeral,
            Arc::clone(&cache),
            move |mode| {
                load_calls_cb.fetch_add(1, Ordering::SeqCst);
                Ok(Some(
                    Qwen3VisionTransformer::new(geom_cb.clone())?
                        .with_residency_mode(mode)
                        .with_host_weights_arc(Arc::clone(&host_cb))?,
                ))
            },
        );
        assert!(!holder.is_loaded());
        assert_eq!(holder.resident_gpu_bytes(), 0);
        assert_eq!(holder.active_ephemeral_bytes(), 0);

        let make_img = |seed: u8| -> DecodedImage {
            let mut rgb = Vec::with_capacity(64 * 64 * 3);
            for y in 0..64u8 {
                for x in 0..64u8 {
                    rgb.push(x.wrapping_add(seed));
                    rgb.push(y.wrapping_add(seed.wrapping_mul(3)));
                    rgb.push((x ^ y).wrapping_add(seed));
                }
            }
            crate::decode::from_rgb_bytes(64, 64, rgb).unwrap()
        };
        let img_a = make_img(7);
        let img_b = make_img(41);

        // First call: lazy load once, cache miss.
        let b1 = holder.encode_images(&[img_a.clone()]).unwrap();
        assert_eq!(load_calls.load(Ordering::SeqCst), 1);
        assert_eq!(holder.resident_gpu_bytes(), 0);
        assert_eq!(holder.active_ephemeral_bytes(), 0);
        assert_eq!(holder.cache_stats().misses, 1);
        assert_eq!(holder.cache_stats().hits, 0);
        assert_eq!(b1.deepstack_embeds.len(), 1);

        // Second call: cache hit, bit-exact embeddings + DeepStack tap.
        let b2 = holder.encode_images(&[img_a.clone()]).unwrap();
        assert_eq!(holder.cache_stats().hits, 1);
        assert_eq!(holder.cache_stats().misses, 1);
        assert_eq!(b2.patch_embeds_f16, b1.patch_embeds_f16);
        assert_eq!(b2.deepstack_embeds, b1.deepstack_embeds);

        // Partial miss: img_a hits, img_b misses.
        let b_ab = holder.encode_images(&[img_a.clone(), img_b.clone()]).unwrap();
        assert_eq!(holder.cache_stats().hits, 2);
        assert_eq!(holder.cache_stats().misses, 2);
        assert_eq!(b_ab.num_images, 2);
        assert_eq!(&b_ab.patch_embeds_f16[..4 * out_hidden], b1.patch_embeds_f16.as_slice());

        // Async pre-encode returns bit-exact result (and hits cache cleanly).
        let handle = holder.spawn_preencode_vision(vec![img_a.clone(), img_b]);
        let b_async = handle.wait().unwrap();
        assert_eq!(b_async.patch_embeds_f16, b_ab.patch_embeds_f16);
        assert_eq!(b_async.deepstack_embeds, b_ab.deepstack_embeds);
        assert_eq!(holder.cache_stats().hits, 4);

        // Stale content_hash with mutated pixel MUST miss cache and change output.
        let mut img_a_mut = img_a;
        img_a_mut.rgb_bytes[0] ^= 0xff;
        let b_mut = holder.encode_images(&[img_a_mut]).unwrap();
        assert_eq!(holder.cache_stats().misses, 3);
        assert_ne!(b_mut.patch_embeds_f16, b1.patch_embeds_f16);

        // Disabled mode rejects encode even when cache is warm.
        let disabled = QwenVisionHolder::new(VisionResidencyMode::Disabled, cache);
        assert!(matches!(
            disabled.encode_images(&[]),
            Err(Sm75Error::Vision(_))
        ));
    }

    #[test]
    fn mixed_media_video_pair_cache_temporal_split_and_config_parsing() {
        let cfg_json = r#"{
            "video_token_id": 151656,
            "vision_config": {
                "depth": 2,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "num_position_embeddings": 16,
                "out_hidden_size": 24,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "video_min_pixels": 4096,
                "video_max_pixels": 12582912,
                "deepstack_visual_indexes": []
            }
        }"#;
        let (geom, gh, gw) = parse_vision_geometry_from_config_json(cfg_json).unwrap();
        assert_eq!((gh, gw), (4, 4));
        assert_eq!(geom.video_token_id, Some(151_656));
        assert_eq!(geom.video_min_pixels, 4096);
        assert_eq!(geom.video_max_pixels, 12_582_912);

        // Optional video_preprocessor_config.json loading from directory.
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_vit_vpp_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let default_vpp = load_video_preprocess_config(&tmp_dir, &geom);
        assert_eq!(default_vpp.max_pixels, 12_582_912);
        std::fs::write(
            tmp_dir.join("video_preprocessor_config.json"),
            r#"{"max_tokens_per_frame": 128, "max_pixels": 6291456}"#,
        )
        .unwrap();
        let file_vpp = load_video_preprocess_config(&tmp_dir, &geom);
        assert_eq!(file_vpp.max_tokens_per_frame, 128);
        assert_eq!(file_vpp.max_pixels, 6_291_456);
        let _ = std::fs::remove_dir_all(&tmp_dir);

        let vit = Arc::new(
            Qwen3VisionTransformer::new(geom)
                .unwrap()
                .with_pos_table_grid(4, 4)
                .unwrap(),
        );
        let cache = Arc::new(VisionEmbedCache::new(4 * 1024 * 1024));
        let holder = QwenVisionHolder::from_encoder(Arc::clone(&vit), Arc::clone(&cache));

        let make_frame = |seed: u8| -> DecodedImage {
            let mut rgb = Vec::with_capacity(64 * 64 * 3);
            for y in 0..64u8 {
                for x in 0..64u8 {
                    rgb.push(x.wrapping_add(seed));
                    rgb.push(y.wrapping_add(seed.wrapping_mul(5)));
                    rgb.push((x ^ y).wrapping_add(seed));
                }
            }
            crate::decode::from_rgb_bytes(64, 64, rgb).unwrap()
        };

        let img0 = make_frame(1);
        let f0 = make_frame(10);
        let f1 = make_frame(20);
        let f2 = make_frame(30);
        let img1 = make_frame(99);
        let vid = sm75_core::step::DecodedVideo {
            frames: vec![f0, f1, f2],
            timestamps_sec: vec![0.0, 0.5, 1.0],
            fps: 2.0,
            content_hash: [0x55; 32],
        };
        let media = vec![
            MediaInput::Image(img0),
            MediaInput::Video(vid),
            MediaInput::Image(img1),
        ];

        let vcfg = VideoPreprocessConfig::default();
        // First run: 1 image + 2 video pairs (3 frames -> padded to 4) + 1 image = 4 slices, all misses.
        let batch1 = holder
            .spawn_preencode_media(media.clone(), vcfg)
            .wait()
            .unwrap();
        assert_eq!(batch1.num_images, 4);
        assert_eq!(batch1.tokens_per_image, vec![4, 4, 4, 4]);
        assert_eq!(batch1.grid_thw, vec![[1, 4, 4]; 4]);
        assert_eq!(batch1.patch_embeds_f16.len(), 16 * 24);
        assert_eq!(batch1.mm_block_hashes.len(), 4);
        assert_eq!(holder.cache_stats().misses, 4);
        assert_eq!(holder.cache_stats().hits, 0);

        // Second run: 100% frame-pair & image cache hit, bit-exact match!
        let batch2 = holder.encode_media_slices(&media, &vcfg).unwrap();
        assert_eq!(holder.cache_stats().hits, 4);
        assert_eq!(batch2.patch_embeds_f16, batch1.patch_embeds_f16);
        assert_eq!(batch2.mm_block_hashes, batch1.mm_block_hashes);

        // VisionEncoder::encode_media trait method works cleanly on Qwen3VisionTransformer.
        let batch_trait = vit.encode_media(&media).unwrap();
        assert_eq!(batch_trait.patch_embeds_f16, batch1.patch_embeds_f16);

        // Temporal split calculator splits grid_t > 1 safely when single_need > arena_cap.
        let q4_vit = Qwen3VisionTransformer::qwen4_default().unwrap();
        let one_bin = q4_vit.estimate_arena_bytes_for_totals(1, 1024, 256, 1);
        let full_64 = q4_vit.estimate_arena_bytes_for_totals(1, 64 * 1024, 64 * 256, 64);
        assert!(one_bin <= DEFAULT_VIT_ARENA_BYTES);
        assert!(full_64 > DEFAULT_VIT_ARENA_BYTES);
        let bins = q4_vit
            .compute_temporal_split_bins([64, 32, 32], DEFAULT_VIT_ARENA_BYTES)
            .unwrap();
        assert!(bins >= 1 && bins < 64);
        assert!(
            q4_vit.estimate_arena_bytes_for_totals(1, bins * 1024, bins * 256, bins)
                <= DEFAULT_VIT_ARENA_BYTES
        );
    }
}
