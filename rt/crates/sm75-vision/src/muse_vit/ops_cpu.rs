//! Pure-CPU window layout, 2D RoPE, positional interpolation, attention, and linear reference kernels.

use super::*;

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
pub(super) fn dot_f32_unrolled4(a: &[f32], b: &[f32]) -> f32 {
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
pub(super) fn axpy_f32_unrolled4(dst: &mut [f32], w: f32, v: &[f32]) {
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
pub(super) fn run_head_attention_chunk_f32(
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
pub(super) fn muse_bidirectional_attention_qkv_scratch_f32(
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


pub(super) fn layer_norm_f32(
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

pub(super) fn linear_dense_f32(x: &[f32], m: usize, w: &MuseDenseWeight) -> Result<Vec<f32>> {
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

pub(super) fn linear_nvfp4_f32(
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

pub(super) fn linear_mxfp8_f32(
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
