//! Pure-CPU FP16/FP32 math and reference kernels for `Qwen3VisionTransformer`.

use super::{
    VisionGeometry, VisionLayerHostWeights, VisionMergerHostWeights, VIT_ACT_GELU_EXACT,
    VIT_ACT_GELU_TANH, VIT_ACT_IDENTITY,
};
use sm75_core::{Result, Sm75Error};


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
pub(super) fn erf_approx_f64(x: f64) -> f64 {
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



#[allow(clippy::too_many_arguments)]
pub(super) fn run_merger_cpu(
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
pub(super) fn gemm_f16_nt_cpu(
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

pub(super) fn layer_norm_rows(src: &[f32], dst: &mut [f32], rows: usize, dim: usize, eps: f32) {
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
pub(super) fn add_deterministic_bilinear_pos_embed(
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
        let raw = 0.05f32
            * ((yn * freq * std::f32::consts::PI).sin() + (xn * freq * std::f32::consts::PI).cos());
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
pub(super) fn vision_patch_merger_cpu(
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

