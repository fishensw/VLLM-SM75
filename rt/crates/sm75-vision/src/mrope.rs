//! 3D Interleaved-MRoPE `(T, H, W)` position ID construction for mixed text + multi-image
//! (up to 128 images) prompts AND 2D ViT RoPE `(cos, sin)` frequency tables for `head_dim = 72`
//! (Qwen4/Qwen3.8 ViT).

use sm75_core::{Result, Sm75Error};

/// Default rotary base frequency for Qwen-VL 2D Vision ViT RoPE (`head_dim = 72`).
pub const DEFAULT_VIT_ROPE_THETA: f64 = 10_000.0;
/// Default rotary base frequency for Qwen4 / Qwen3.8 LLM 3D Interleaved-MRoPE (`rotary_dim = 64`).
pub const DEFAULT_LLM_ROPE_THETA: f64 = 10_000_000.0;
/// Default Qwen4 / Qwen3.8 LLM 3D Interleaved-MRoPE section counts `[T, H, W]` for
/// `head_dim = 256, partial_rotary_factor = 0.25 -> rotary_dim = 64 (half_rot = 32 = 11 + 11 + 10)`.
pub const DEFAULT_QWEN4_MROPE_SECTION: [u32; 3] = [11, 11, 10];
/// Default Qwen3-VL 3D Interleaved-MRoPE section counts `[T, H, W]` for `rotary_dim = 128`
/// (`half_rot = 64 = 24 + 20 + 20`).
pub const DEFAULT_QWEN3VL_MROPE_SECTION: [u32; 3] = [24, 20, 20];
/// Default Qwen3 / Qwen4 `<|vision_start|>` special token ID (override from tokenizer when loaded).
pub const DEFAULT_VISION_START_TOKEN_ID: u32 = 151_652;
/// Default Qwen3 / Qwen4 `<|vision_end|>` special token ID (override from tokenizer when loaded).
pub const DEFAULT_VISION_END_TOKEN_ID: u32 = 151_653;
/// Default Qwen3 / Qwen4 `<|image_pad|>` special token ID (override from tokenizer when loaded).
pub const DEFAULT_IMAGE_PAD_TOKEN_ID: u32 = 151_655;
/// Default Qwen3 / Qwen4 `<|video_pad|>` special token ID (override from tokenizer when loaded).
pub const DEFAULT_VIDEO_PAD_TOKEN_ID: u32 = 151_656;

fn validate_grid_thw(grid_thw: &[[u32; 3]], spatial_merge_size: u32) -> Result<()> {
    if spatial_merge_size == 0 {
        return Err(Sm75Error::Vision(
            "spatial_merge_size must be > 0".to_string(),
        ));
    }
    for (idx, &[t, h, w]) in grid_thw.iter().enumerate() {
        if t == 0 || h == 0 || w == 0 {
            return Err(Sm75Error::Vision(format!(
                "grid_thw[{idx}] = [{t}, {h}, {w}] must have strictly positive dimensions"
            )));
        }
        if h % spatial_merge_size != 0 || w % spatial_merge_size != 0 {
            return Err(Sm75Error::Vision(format!(
                "grid_thw[{idx}] = [{t}, {h}, {w}] spatial dimensions must be divisible by spatial_merge_size={spatial_merge_size}"
            )));
        }
    }
    Ok(())
}

/// Build exact 3D Interleaved-MRoPE `(T, H, W)` position IDs (`[Vec<i32>; 3]`) for a mixed
/// text + multi-image + video prompt matching any visual pad token ID in `pad_token_ids`
/// (e.g. `&[sp.image_pad, sp.video_pad]`).
///
/// Rules (matching Qwen2.5-VL / Qwen3-VL / Qwen4 `get_rope_index`):
/// - Text tokens (including `<|vision_start|>` and `<|vision_end|>`) advance `(T, H, W)`
///   identically as `(base, base, base)`, then increment `base += 1`.
/// - Each visual item's merged token span (contiguous identical pad tokens matching an entry in
///   `pad_token_ids`, repeated `T * (H/m) * (W/m)` times) populates `T = base + t`,
///   `H = base + row`, `W = base + col` in row-major order over `(T_merged, H_merged, W_merged)`,
///   then advances `base += max(T_merged, H_merged, W_merged)`.
pub fn build_mrope_3d_positions_multi(
    token_ids: &[u32],
    pad_token_ids: &[u32],
    vision_start_id: u32,
    grid_thw: &[[u32; 3]],
    spatial_merge_size: u32,
) -> Result<[Vec<i32>; 3]> {
    validate_grid_thw(grid_thw, spatial_merge_size)?;

    let len = token_ids.len();
    let mut pos_t = Vec::with_capacity(len);
    let mut pos_h = Vec::with_capacity(len);
    let mut pos_w = Vec::with_capacity(len);

    let mut i = 0usize;
    let mut img_idx = 0usize;
    let mut base = 0i32;

    while i < len {
        let tok = token_ids[i];
        if pad_token_ids.contains(&tok) {
            let active_pad = tok;
            let Some(&[t_grid, h_grid, w_grid]) = grid_thw.get(img_idx) else {
                return Err(Sm75Error::Vision(format!(
                    "unexpected visual pad token_id ({active_pad}) at token index {i}: only {} grid_thw entries provided",
                    grid_thw.len()
                )));
            };
            let llm_t = t_grid as i32;
            let llm_h = (h_grid / spatial_merge_size) as i32;
            let llm_w = (w_grid / spatial_merge_size) as i32;
            let expected = (llm_t as usize) * (llm_h as usize) * (llm_w as usize);

            if i + expected > len
                || !token_ids[i..i + expected]
                    .iter()
                    .all(|&id| id == active_pad)
            {
                let mut actual = 0usize;
                while i + actual < len && token_ids[i + actual] == active_pad {
                    actual += 1;
                }
                return Err(Sm75Error::Vision(format!(
                    "visual[{img_idx}] token span mismatch at index {i}: expected {expected} pad tokens (id={active_pad}) for merged grid ({llm_t}, {llm_h}, {llm_w}), found {actual}"
                )));
            }

            for t in 0..llm_t {
                for r in 0..llm_h {
                    for c in 0..llm_w {
                        pos_t.push(base + t);
                        pos_h.push(base + r);
                        pos_w.push(base + c);
                    }
                }
            }

            base += llm_t.max(llm_h).max(llm_w);
            i += expected;
            img_idx += 1;
        } else {
            if tok == vision_start_id
                && i + 1 < len
                && pad_token_ids.contains(&token_ids[i + 1])
                && img_idx >= grid_thw.len()
            {
                return Err(Sm75Error::Vision(format!(
                    "vision_start_token_id ({vision_start_id}) at index {i} precedes visual pad with no remaining grid_thw entry"
                )));
            }
            pos_t.push(base);
            pos_h.push(base);
            pos_w.push(base);
            base += 1;
            i += 1;
        }
    }

    if img_idx != grid_thw.len() {
        return Err(Sm75Error::Vision(format!(
            "grid_thw count mismatch: consumed {img_idx} visual span(s) from token_ids, but {} grid_thw entries were supplied",
            grid_thw.len()
        )));
    }

    Ok([pos_t, pos_h, pos_w])
}

/// Build exact 3D Interleaved-MRoPE `(T, H, W)` position IDs (`[Vec<i32>; 3]`) for a mixed
/// text + multi-image (up to 128 images) prompt.
pub fn build_mrope_3d_positions(
    token_ids: &[u32],
    image_token_id: u32,
    vision_start_token_id: u32,
    grid_thw: &[[u32; 3]],
    spatial_merge_size: u32,
) -> Result<[Vec<i32>; 3]> {
    build_mrope_3d_positions_multi(
        token_ids,
        &[image_token_id],
        vision_start_token_id,
        grid_thw,
        spatial_merge_size,
    )
}

/// Build 3D MRoPE `(T, H, W)` position IDs for concatenated merged visual tokens alone
/// (used by `VisionEncoder::encode_images` before prompt text interleaving).
pub fn build_vision_only_mrope_3d_positions(
    grid_thw: &[[u32; 3]],
    spatial_merge_size: u32,
) -> Result<[Vec<i32>; 3]> {
    validate_grid_thw(grid_thw, spatial_merge_size)?;

    let total_tokens: usize = grid_thw
        .iter()
        .map(|&[t, h, w]| {
            (t as usize) * ((h / spatial_merge_size) as usize) * ((w / spatial_merge_size) as usize)
        })
        .sum();

    let mut pos_t = Vec::with_capacity(total_tokens);
    let mut pos_h = Vec::with_capacity(total_tokens);
    let mut pos_w = Vec::with_capacity(total_tokens);
    let mut base = 0i32;

    for &[t_grid, h_grid, w_grid] in grid_thw {
        let llm_t = t_grid as i32;
        let llm_h = (h_grid / spatial_merge_size) as i32;
        let llm_w = (w_grid / spatial_merge_size) as i32;
        for t in 0..llm_t {
            for r in 0..llm_h {
                for c in 0..llm_w {
                    pos_t.push(base + t);
                    pos_h.push(base + r);
                    pos_w.push(base + c);
                }
            }
        }
        base += llm_t.max(llm_h).max(llm_w);
    }

    Ok([pos_t, pos_h, pos_w])
}

/// Compute `mrope_position_delta = max(pos_ids) + 1 - seq_len` for autoregressive decode steps.
pub fn compute_mrope_position_delta(mrope_pos_ids: &[Vec<i32>; 3]) -> i32 {
    let seq_len = mrope_pos_ids[0].len() as i32;
    if seq_len == 0 {
        return 0;
    }
    let max_pos = mrope_pos_ids
        .iter()
        .flat_map(|axis| axis.iter().copied())
        .max()
        .unwrap_or(-1);
    (max_pos + 1) - seq_len
}

/// Build exact 3D Interleaved-MRoPE `(T, H, W)` position IDs together with the autoregressive
/// decode `mrope_position_delta = max(pos_ids) + 1 - seq_len`, matching any visual pad token
/// in `pad_token_ids` (e.g. `&[sp.image_pad, sp.video_pad]`).
pub fn build_mrope_3d_positions_with_delta_multi(
    token_ids: &[u32],
    pad_token_ids: &[u32],
    vision_start_id: u32,
    grid_thw: &[[u32; 3]],
    spatial_merge_size: u32,
) -> Result<([Vec<i32>; 3], i32)> {
    let pos = build_mrope_3d_positions_multi(
        token_ids,
        pad_token_ids,
        vision_start_id,
        grid_thw,
        spatial_merge_size,
    )?;
    let delta = compute_mrope_position_delta(&pos);
    Ok((pos, delta))
}

/// Build exact 3D Interleaved-MRoPE `(T, H, W)` position IDs together with the autoregressive
/// decode `mrope_position_delta = max(pos_ids) + 1 - seq_len`.
pub fn build_mrope_3d_positions_with_delta(
    token_ids: &[u32],
    image_token_id: u32,
    vision_start_token_id: u32,
    grid_thw: &[[u32; 3]],
    spatial_merge_size: u32,
) -> Result<([Vec<i32>; 3], i32)> {
    build_mrope_3d_positions_with_delta_multi(
        token_ids,
        &[image_token_id],
        vision_start_token_id,
        grid_thw,
        spatial_merge_size,
    )
}

/// Seamless 3D MRoPE `(T, H, W)` position for an autoregressive decode token at logical sequence
/// index `seq_pos` (`>= prompt_len`) given the prompt's `mrope_position_delta`.
#[inline]
pub fn mrope_decode_position(seq_pos: usize, mrope_position_delta: i32) -> [i32; 3] {
    let p = (seq_pos as i32).saturating_add(mrope_position_delta).max(0);
    [p, p, p]
}

/// Flatten `[Vec<i32>; 3]` (`T, H, W`) into contiguous row-major `[3, num_tokens]` layout
/// directly accepted by `sm75_interleaved_mrope_3d_fp16` (`common_ops.cu`).
pub fn flatten_mrope_3d_positions(mrope_pos_ids: &[Vec<i32>; 3]) -> Result<Vec<i32>> {
    let n = mrope_pos_ids[0].len();
    if mrope_pos_ids[1].len() != n || mrope_pos_ids[2].len() != n {
        return Err(Sm75Error::Vision(format!(
            "mrope_pos_ids axis length mismatch: [{}, {}, {}]",
            mrope_pos_ids[0].len(),
            mrope_pos_ids[1].len(),
            mrope_pos_ids[2].len()
        )));
    }
    let mut flat = Vec::with_capacity(n * 3);
    flat.extend_from_slice(&mrope_pos_ids[0]);
    flat.extend_from_slice(&mrope_pos_ids[1]);
    flat.extend_from_slice(&mrope_pos_ids[2]);
    Ok(flat)
}

/// Select the interleaved 3D MRoPE axis (`0 = T`, `1 = H`, `2 = W`) for rotary pair `pair_idx`,
/// matching `sm75_interleaved_mrope_3d_fp16` (`common_ops.cu`) and Qwen3-VL / Qwen4
/// `apply_interleaved_rope` (`[T, H, W, T, H, W, ..., T, T]`):
/// - `H` (1) iff `(pair_idx % 3 == 1) && (pair_idx < 3 * mrope_section[1])`
/// - `W` (2) iff `(pair_idx % 3 == 2) && (pair_idx < 3 * mrope_section[2])`
/// - `T` (0) otherwise.
#[inline]
pub fn mrope_interleaved_axis(pair_idx: usize, mrope_section: [u32; 3]) -> usize {
    let mod3 = pair_idx % 3;
    if mod3 == 1 && pair_idx < 3 * (mrope_section[1] as usize) {
        1
    } else if mod3 == 2 && pair_idx < 3 * (mrope_section[2] as usize) {
        2
    } else {
        0
    }
}

/// Build the FP32 interleaved `(cos_0, sin_0, ...)` cache `[max_position, rotary_dim]`
/// directly matching `sm75_interleaved_mrope_3d_fp16` (`common_ops.cu`).
pub fn build_mrope_cos_sin_cache(
    max_position: usize,
    rotary_dim: u32,
    rope_theta: f64,
) -> Result<Vec<f32>> {
    if rotary_dim == 0 || rotary_dim % 2 != 0 {
        return Err(Sm75Error::Vision(format!(
            "build_mrope_cos_sin_cache requires even rotary_dim > 0, got {rotary_dim}"
        )));
    }
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(Sm75Error::Vision(format!(
            "build_mrope_cos_sin_cache requires finite rope_theta > 0, got {rope_theta}"
        )));
    }
    let half_rot = (rotary_dim / 2) as usize;
    let mut inv_freq = Vec::with_capacity(half_rot);
    for j in 0..half_rot {
        let exponent = (2 * j) as f64 / (rotary_dim as f64);
        inv_freq.push(1.0f64 / rope_theta.powf(exponent));
    }
    let mut cache = Vec::with_capacity(max_position * (rotary_dim as usize));
    for pos in 0..max_position {
        let p = pos as f64;
        for &freq in &inv_freq {
            let ang = p * freq;
            cache.push(ang.cos() as f32);
            cache.push(ang.sin() as f32);
        }
    }
    Ok(cache)
}

/// Apply 3D Interleaved-MRoPE in-place to an FP32 tensor `[num_tokens, num_heads, head_dim]`,
/// matching `sm75_interleaved_mrope_3d_fp16` (`common_ops.cu`) bit-for-bit (including partial
/// rotary dimensions `rotary_dim <= head_dim` and NeoX split-half rotation).
pub fn apply_interleaved_mrope_3d_f32(
    qk: &mut [f32],
    pos_ids_3d: &[Vec<i32>; 3],
    cos_sin_cache: &[f32],
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    mrope_section: [u32; 3],
) -> Result<()> {
    if num_heads == 0 || head_dim == 0 || rotary_dim == 0 || rotary_dim % 2 != 0 || rotary_dim > head_dim {
        return Err(Sm75Error::Vision(format!(
            "apply_interleaved_mrope_3d_f32 invalid dims: heads={num_heads}, head_dim={head_dim}, rotary_dim={rotary_dim}"
        )));
    }
    let num_tokens = pos_ids_3d[0].len();
    if pos_ids_3d[1].len() != num_tokens || pos_ids_3d[2].len() != num_tokens {
        return Err(Sm75Error::Vision(
            "apply_interleaved_mrope_3d_f32 pos_ids_3d axis length mismatch".to_string(),
        ));
    }
    let expected_qk = num_tokens * num_heads * head_dim;
    if qk.len() != expected_qk {
        return Err(Sm75Error::Vision(format!(
            "apply_interleaved_mrope_3d_f32 qk len {} != expected {expected_qk}",
            qk.len()
        )));
    }
    if cos_sin_cache.len() % rotary_dim != 0 {
        return Err(Sm75Error::Vision(format!(
            "apply_interleaved_mrope_3d_f32 cos_sin_cache len {} not divisible by rotary_dim={rotary_dim}",
            cos_sin_cache.len()
        )));
    }
    let max_pos = cos_sin_cache.len() / rotary_dim;
    let half_rot = rotary_dim / 2;
    let sec_sum = (mrope_section[0] + mrope_section[1] + mrope_section[2]) as usize;
    if sec_sum != half_rot {
        return Err(Sm75Error::Vision(format!(
            "apply_interleaved_mrope_3d_f32 mrope_section {:?} sum ({sec_sum}) != rotary_dim/2 ({half_rot})",
            mrope_section
        )));
    }

    for t in 0..num_tokens {
        let p_axes = [
            pos_ids_3d[0][t].max(0) as usize,
            pos_ids_3d[1][t].max(0) as usize,
            pos_ids_3d[2][t].max(0) as usize,
        ];
        if p_axes[0] >= max_pos || p_axes[1] >= max_pos || p_axes[2] >= max_pos {
            return Err(Sm75Error::Vision(format!(
                "apply_interleaved_mrope_3d_f32 token {t} pos {:?} out of cos_sin_cache range [0, {max_pos})",
                p_axes
            )));
        }
        for h in 0..num_heads {
            let row_base = (t * num_heads + h) * head_dim;
            let row = &mut qk[row_base..row_base + head_dim];
            for j in 0..half_rot {
                let axis = mrope_interleaved_axis(j, mrope_section);
                let pos = p_axes[axis];
                let cs_off = pos * rotary_dim + j * 2;
                let c = cos_sin_cache[cs_off];
                let s = cos_sin_cache[cs_off + 1];
                let x1 = row[j];
                let x2 = row[j + half_rot];
                row[j] = x1 * c - x2 * s;
                row[j + half_rot] = x2 * c + x1 * s;
            }
        }
    }
    Ok(())
}

/// Build 2D ViT RoPE `(cos, sin)` frequency table `[total_patches, head_dim]` in FP32,
/// matching `sm75_vit_rope_2d_fp16` interleaved layout `(cos_0, sin_0, cos_1, sin_1, ...)`.
///
/// For real Qwen4 / Qwen3.8 ViT (`head_dim = 72`):
/// - `half_dim = 36` rotary pairs per head.
/// - Pairs `0..18` (`quarter_dim = head_dim / 4`) encode patch row `h_pos`.
/// - Pairs `18..36` encode patch col `w_pos`.
/// - Inverse frequencies: `inv_freq[i] = 1.0 / theta^(2*i / half_dim)` for `i in 0..quarter_dim`.
/// - Patches are ordered in spatial-merge window order `(t, bh, bw, mh, mw)` matching
///   `preprocess_image` and `sm75_vit_pos_embed_bilinear_fp16`.
pub fn build_vit_rope_2d_cos_sin(
    grid_thw: &[[u32; 3]],
    spatial_merge_size: u32,
    head_dim: u32,
    theta: f64,
) -> Result<Vec<f32>> {
    if spatial_merge_size == 0 {
        return Err(Sm75Error::Vision(
            "build_vit_rope_2d_cos_sin requires spatial_merge_size > 0".to_string(),
        ));
    }
    if head_dim == 0 || head_dim % 4 != 0 {
        return Err(Sm75Error::Vision(format!(
            "build_vit_rope_2d_cos_sin requires head_dim > 0 and divisible by 4, got {head_dim}"
        )));
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(Sm75Error::Vision(format!(
            "build_vit_rope_2d_cos_sin requires finite theta > 0, got {theta}"
        )));
    }

    let half_dim = (head_dim / 2) as usize;
    let quarter_dim = (head_dim / 4) as usize;
    let mut inv_freq = Vec::with_capacity(quarter_dim);
    for i in 0..quarter_dim {
        let exponent = (2 * i) as f64 / (half_dim as f64);
        inv_freq.push(1.0f64 / theta.powf(exponent));
    }

    let total_patches: usize = grid_thw
        .iter()
        .map(|&[t, h, w]| (t as usize) * (h as usize) * (w as usize))
        .sum();
    let mut cos_sin = Vec::with_capacity(total_patches * (head_dim as usize));

    let m = spatial_merge_size as usize;
    for (idx, &[t_grid, h_grid, w_grid]) in grid_thw.iter().enumerate() {
        if t_grid == 0 || h_grid == 0 || w_grid == 0 {
            return Err(Sm75Error::Vision(format!(
                "grid_thw[{idx}] = [{t_grid}, {h_grid}, {w_grid}] must have positive dimensions"
            )));
        }
        let t_u = t_grid as usize;
        let h_u = h_grid as usize;
        let w_u = w_grid as usize;
        let use_merge_order = m > 1 && (h_u % m == 0) && (w_u % m == 0);

        for _t in 0..t_u {
            if use_merge_order {
                let num_bh = h_u / m;
                let num_bw = w_u / m;
                for bh in 0..num_bh {
                    for bw in 0..num_bw {
                        for mh in 0..m {
                            for mw in 0..m {
                                let r = (bh * m + mh) as f64;
                                let c = (bw * m + mw) as f64;
                                for &freq in &inv_freq {
                                    let ang = r * freq;
                                    cos_sin.push(ang.cos() as f32);
                                    cos_sin.push(ang.sin() as f32);
                                }
                                for &freq in &inv_freq {
                                    let ang = c * freq;
                                    cos_sin.push(ang.cos() as f32);
                                    cos_sin.push(ang.sin() as f32);
                                }
                            }
                        }
                    }
                }
            } else {
                for r_i in 0..h_u {
                    let r = r_i as f64;
                    for c_i in 0..w_u {
                        let c = c_i as f64;
                        for &freq in &inv_freq {
                            let ang = r * freq;
                            cos_sin.push(ang.cos() as f32);
                            cos_sin.push(ang.sin() as f32);
                        }
                        for &freq in &inv_freq {
                            let ang = c * freq;
                            cos_sin.push(ang.cos() as f32);
                            cos_sin.push(ang.sin() as f32);
                        }
                    }
                }
            }
        }
    }

    Ok(cos_sin)
}

/// Apply 2D ViT RoPE in-place to an FP32 tensor `[total_patches, num_heads, head_dim]`,
/// matching `sm75_vit_rope_2d_fp16` exact NeoX half-split math.
pub fn apply_vit_rope_2d_f32(
    qk: &mut [f32],
    cos_sin_2d: &[f32],
    total_patches: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<()> {
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(Sm75Error::Vision(format!(
            "apply_vit_rope_2d_f32 requires even head_dim > 0, got {head_dim}"
        )));
    }
    let expected_qk = total_patches * num_heads * head_dim;
    let expected_cs = total_patches * head_dim;
    if qk.len() != expected_qk {
        return Err(Sm75Error::Vision(format!(
            "apply_vit_rope_2d_f32 qk len {} != expected {expected_qk}",
            qk.len()
        )));
    }
    if cos_sin_2d.len() != expected_cs {
        return Err(Sm75Error::Vision(format!(
            "apply_vit_rope_2d_f32 cos_sin_2d len {} != expected {expected_cs}",
            cos_sin_2d.len()
        )));
    }

    let half_dim = head_dim / 2;
    for p in 0..total_patches {
        let cs = &cos_sin_2d[p * head_dim..(p + 1) * head_dim];
        for h in 0..num_heads {
            let row_base = (p * num_heads + h) * head_dim;
            let row = &mut qk[row_base..row_base + head_dim];
            for j in 0..half_dim {
                let c = cs[j * 2];
                let s = cs[j * 2 + 1];
                let x1 = row[j];
                let x2 = row[j + half_dim];
                row[j] = x1 * c - x2 * s;
                row[j + half_dim] = x2 * c + x1 * s;
            }
        }
    }
    Ok(())
}
