//! Qwen4 / Qwen3.8 Vision Transformer (`Qwen3VisionTransformer`) implementing
//! `sm75_core::VisionEncoder` for up to 8 images per prompt.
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
//!      with automatic image-level sub-batching when 8 high-resolution images exceed arena capacity;
//!   2. Real-weight exact FP16 CPU reference execution (`with_host_weights`) for bit-exact parity
//!      testing without a GPU;
//!   3. Deterministic lightweight CPU/mock fallback when no weights are attached.

use crate::decode::{validate_image_count, MAX_VISION_IMAGES};
use crate::mrope::{
    apply_vit_rope_2d_f32, build_mrope_3d_positions, build_mrope_3d_positions_with_delta,
    build_vision_only_mrope_3d_positions, build_vit_rope_2d_cos_sin, DEFAULT_VIT_ROPE_THETA,
};
use crate::preprocess::{preprocess_image, PreprocessConfig, PreprocessedImage};
use sm75_aot_sys::{
    Sm75AotLibrary, Sm75FlashAttnArgs, Sm75FlashAttnMode, Sm75QsaKvFormat, Sm75Stream,
};
use sm75_core::{
    DecodedImage, Result, Sm75Error, VisionBatch, VisionEncoder, VisionGeometry,
};
use sm75_cuda::{
    align_up, ArenaSlice, CublasHandle, CudaBackend, CudaRuntime, CudaStream, DeviceBuffer,
    StaticArena, ARENA_ALIGNMENT,
};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

/// Default learned 2D positional embedding table grid size (`48 x 48 = 2304` positions).
pub const DEFAULT_POS_TABLE_GRID: u32 = 48;
/// Default LayerNorm epsilon for Qwen4 / Qwen3.8 ViT blocks (`nn.LayerNorm(eps=1e-6)`).
pub const DEFAULT_VIT_NORM_EPS: f32 = 1e-6;
/// Pre-allocated GPU StaticArena size for Vision ViT activations (128 MiB).
pub const DEFAULT_VIT_ARENA_BYTES: usize = 128 * 1024 * 1024;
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

impl VisionHostWeights {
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

impl VisionGpuWeights {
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

struct VisionGpuBackend {
    device_id: i32,
    runtime: Arc<CudaRuntime>,
    aot: Arc<Sm75AotLibrary>,
    stream: CudaStream,
    cublas: Mutex<CublasHandle>,
    arena: Mutex<StaticArena>,
    weights: VisionGpuWeights,
}

/// Pure-Rust + SM75-AOT Qwen4 / Qwen3.8 Vision Transformer supporting up to 8 images per prompt.
pub struct Qwen3VisionTransformer {
    geometry: VisionGeometry,
    preprocess: PreprocessConfig,
    max_images_per_prompt: u32,
    pos_table_grid_h: u32,
    pos_table_grid_w: u32,
    rope_theta: f64,
    norm_eps: f32,
    gpu: Option<VisionGpuBackend>,
    host_weights: Option<VisionHostWeights>,
}

impl std::fmt::Debug for Qwen3VisionTransformer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen3VisionTransformer")
            .field("geometry", &self.geometry)
            .field("preprocess", &self.preprocess)
            .field("max_images_per_prompt", &self.max_images_per_prompt)
            .field("pos_table_grid", &(self.pos_table_grid_h, self.pos_table_grid_w))
            .field("gpu_enabled", &self.is_gpu_enabled())
            .field("host_weights_loaded", &self.host_weights.is_some())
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
        Ok(Self {
            geometry,
            preprocess,
            max_images_per_prompt: MAX_VISION_IMAGES,
            pos_table_grid_h: DEFAULT_POS_TABLE_GRID,
            pos_table_grid_w: DEFAULT_POS_TABLE_GRID,
            rope_theta: DEFAULT_VIT_ROPE_THETA,
            norm_eps: DEFAULT_VIT_NORM_EPS,
            gpu: None,
            host_weights: None,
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

    /// Attach real host FP16 weights for exact real-weight CPU execution (bit-exact reference
    /// matching the SM75 GPU pipeline).
    pub fn with_host_weights(mut self, weights: VisionHostWeights) -> Result<Self> {
        weights.validate(&self.geometry, self.preprocess.patch_dim())?;
        self.pos_table_grid_h = weights.table_grid_h;
        self.pos_table_grid_w = weights.table_grid_w;
        self.host_weights = Some(weights);
        Ok(self)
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
        self.pos_table_grid_h = weights.table_grid_h;
        self.pos_table_grid_w = weights.table_grid_w;
        self.gpu = Some(VisionGpuBackend {
            device_id,
            runtime,
            aot,
            stream,
            cublas: Mutex::new(cublas),
            arena: Mutex::new(arena),
            weights,
        });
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
    pub fn pos_table_grid(&self) -> (u32, u32) {
        (self.pos_table_grid_h, self.pos_table_grid_w)
    }

    /// Returns true if real SM75 GPU execution is attached and backed by `CudaBackend::RealCuda`.
    #[inline]
    pub fn is_gpu_enabled(&self) -> bool {
        self.gpu
            .as_ref()
            .is_some_and(|b| b.runtime.backend() == CudaBackend::RealCuda)
    }

    /// Returns true if real host FP16 weights are attached for CPU reference execution.
    #[inline]
    pub fn has_host_weights(&self) -> bool {
        self.host_weights.is_some()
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
        let gpu = self.gpu.as_ref().ok_or_else(|| {
            Sm75Error::Vision("inject_deepstack_gpu called without GPU backend attached".to_string())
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

    fn preprocess_batch(&self, images: &[DecodedImage]) -> Result<Vec<PreprocessedImage>> {
        validate_image_count(images.len(), self.max_images_per_prompt)?;
        let mut pre = Vec::with_capacity(images.len());
        for (idx, img) in images.iter().enumerate() {
            let p = preprocess_image(img, &self.preprocess)
                .map_err(|e| Sm75Error::Vision(format!("preprocess image[{idx}]: {e}")))?;
            pre.push(p);
        }
        Ok(pre)
    }

    /// Compute exact `StaticArena` byte requirement for a slice of preprocessed images.
    fn estimate_chunk_arena_bytes(&self, chunk: &[PreprocessedImage]) -> usize {
        let hidden = self.geometry.hidden_size as usize;
        let inter = self.geometry.intermediate_size as usize;
        let out_hidden = self.geometry.out_hidden_size as usize;
        let head_dim = self.geometry.head_dim() as usize;
        let merge = self.geometry.spatial_merge_size as usize;
        let merged_dim = merge * merge * hidden;
        let patch_dim = self.preprocess.patch_dim();
        let num_taps = self.geometry.deepstack_visual_indexes.len();

        let total_patches: usize = chunk.iter().map(|p| p.num_patches()).sum();
        let total_merged: usize = chunk.iter().map(|p| p.num_merged_tokens as usize).sum();
        let total_frames: usize = chunk.iter().map(|p| p.grid_thw[0] as usize).sum();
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
            + a(chunk.len() * 3 * 4) // grid_dev
            + a((total_frames + 1) * 4) // cu_dev
            + a(total_patches * head_dim * 4) // cos_sin_dev
            + a(VIT_FLASH_ATTN_WS_BYTES) // fa_ws
    }

    /// Real SM75 GPU execution path using `Sm75AotLibrary` Section 9 & Section 7 kernels
    /// (`sm75_vit_pos_embed_bilinear_fp16`, `sm75_vit_layernorm_fp16`, `sm75_vit_bias_act_fp16`,
    /// `sm75_vit_rope_2d_fp16`, `sm75_flash_attn_forward(SM75_ATTN_BIDIR_VARLEN_VIT)`)
    /// + cuBLAS FP16 GEMMs inside a pre-allocated `StaticArena` (ZERO dynamic `cudaMalloc`).
    ///
    /// Automatically splits 1..=8 high-resolution images along image boundaries whenever the full
    /// batch would exceed `arena.capacity_bytes()` (exact mathematical equivalence because ViT
    /// attention is strictly per-frame / per-image via `cu_seqlens`).
    fn encode_images_gpu(
        &self,
        gpu: &VisionGpuBackend,
        preprocessed: &[PreprocessedImage],
    ) -> Result<VisionBatch> {
        let num_images = preprocessed.len();
        let out_hidden = self.geometry.out_hidden_size as usize;

        let mut grid_thw = Vec::with_capacity(num_images);
        let mut tokens_per_image = Vec::with_capacity(num_images);
        let mut mm_block_hashes = Vec::with_capacity(num_images);
        let mut total_merged_tokens = 0usize;
        for p in preprocessed {
            grid_thw.push(p.grid_thw);
            tokens_per_image.push(p.num_merged_tokens);
            mm_block_hashes.push(p.content_hash);
            total_merged_tokens += p.num_merged_tokens as usize;
        }

        let mut arena = gpu.arena.lock().map_err(|_| {
            Sm75Error::Internal("VisionGpuBackend StaticArena mutex poisoned".to_string())
        })?;
        let arena_cap = arena.capacity_bytes();
        let cublas = gpu.cublas.lock().map_err(|_| {
            Sm75Error::Internal("VisionGpuBackend CublasHandle mutex poisoned".to_string())
        })?;
        cublas.set_stream(&gpu.stream)?;

        let mut final_embeds_f16 = Vec::with_capacity(total_merged_tokens * out_hidden);
        let mut deepstack_embeds: Vec<(u32, Vec<u16>)> = self
            .geometry
            .deepstack_visual_indexes
            .iter()
            .map(|&layer_idx| (layer_idx, Vec::with_capacity(total_merged_tokens * out_hidden)))
            .collect();

        let mut cursor = 0usize;
        while cursor < num_images {
            let mut end = cursor + 1;
            let single_need = self.estimate_chunk_arena_bytes(&preprocessed[cursor..end]);
            if single_need > arena_cap {
                return Err(Sm75Error::Vision(format!(
                    "single image[{cursor}] requires {single_need} B of ViT StaticArena, \
                     exceeding capacity {arena_cap} B; increase arena_bytes or reduce max_pixels"
                )));
            }
            while end < num_images
                && self.estimate_chunk_arena_bytes(&preprocessed[cursor..=end]) <= arena_cap
            {
                end += 1;
            }

            self.encode_images_gpu_chunk(
                gpu,
                &cublas,
                &mut arena,
                &preprocessed[cursor..end],
                &mut final_embeds_f16,
                &mut deepstack_embeds,
            )?;
            cursor = end;
        }

        let mrope_pos_ids =
            build_vision_only_mrope_3d_positions(&grid_thw, self.geometry.spatial_merge_size)?;

        Ok(VisionBatch {
            num_images: num_images as u32,
            tokens_per_image,
            grid_thw,
            patch_embeds_f16: final_embeds_f16,
            deepstack_embeds,
            mrope_pos_ids,
            mm_block_hashes,
        })
    }

    /// Execute one arena-fitting chunk of images on GPU with ONE single stream sync at chunk end.
    fn encode_images_gpu_chunk(
        &self,
        gpu: &VisionGpuBackend,
        cublas: &CublasHandle,
        arena: &mut StaticArena,
        chunk: &[PreprocessedImage],
        final_embeds_accum: &mut Vec<u16>,
        deepstack_accum: &mut [(u32, Vec<u16>)],
    ) -> Result<()> {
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
        let mut deepstack_out_devs: Vec<ArenaSlice> = Vec::with_capacity(deepstack_accum.len());
        for _ in 0..deepstack_accum.len() {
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
        let mut chunk_deepstack_hosts: Vec<Vec<u16>> = (0..deepstack_accum.len())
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

        final_embeds_accum.extend_from_slice(&chunk_final_host);
        for (tap_pos, tap_host) in chunk_deepstack_hosts.into_iter().enumerate() {
            deepstack_accum[tap_pos].1.extend_from_slice(&tap_host);
        }
        Ok(())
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
            mm_block_hashes,
        })
    }
}

impl VisionEncoder for Qwen3VisionTransformer {
    fn max_images_per_prompt(&self) -> u32 {
        self.max_images_per_prompt
    }

    fn encode_images(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        validate_image_count(images.len(), self.max_images_per_prompt)?;
        if images.is_empty() {
            return Ok(VisionBatch::default());
        }
        if let Some(ref gpu) = self.gpu {
            gpu.runtime.set_device(gpu.device_id)?;
        }
        let preprocessed = self.preprocess_batch(images)?;
        let use_gpu = self
            .gpu
            .as_ref()
            .is_some_and(|g| g.runtime.backend() == CudaBackend::RealCuda);
        let backend_name = if use_gpu {
            "sm75_gpu"
        } else if self.host_weights.is_some() {
            "cpu_real_weights"
        } else {
            "cpu_mock"
        };
        tracing::debug!(
            num_images = images.len(),
            total_visual_tokens = preprocessed
                .iter()
                .map(|p| p.num_merged_tokens as usize)
                .sum::<usize>(),
            depth = self.geometry.depth,
            backend = backend_name,
            "encoding multimodal vision batch"
        );
        if let Some(ref gpu) = self.gpu {
            if use_gpu {
                return self.encode_images_gpu(gpu, &preprocessed);
            }
        }
        if let Some(ref hw) = self.host_weights {
            return self.encode_images_real_cpu(hw, &preprocessed);
        }
        self.encode_images_cpu(&preprocessed)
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
}
