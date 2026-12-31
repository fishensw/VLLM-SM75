//! Unified multimodal vision embedding scatter, DeepStack bounded residual injection,
//! 3D Interleaved-MRoPE position-ID helpers, `VisionEmbedMode` (`Ephemeral` 0-GiB idle VRAM vs
//! `Resident`), and 2 GiB content-hashed LRU [`VisionEmbedCache`] shared across Qwen4, Qwen3.8,
//! and Muse-Glimmer (closing Drift D9).

use sm75_aot_sys::Sm75AotLibrary;
use sm75_core::{Result, Sm75Config, StepPlan};
use sm75_cuda::{CudaRuntime, CudaStream, StaticArena};
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

pub use sm75_vision::{
    flatten_mrope_3d_positions, parse_vision_residency_mode, parse_vision_residency_mode_env,
    QwenVisionHolder, VisionEmbedCache, VisionResidencyMode, DEFAULT_IMAGE_EMBED_CACHE_MB,
    DEFAULT_IMAGE_PAD_TOKEN_ID, DEFAULT_VISION_START_TOKEN_ID,
};

/// Canonical unified vision residency mode alias (`Ephemeral` on-demand weight load/release to
/// reclaim VRAM, `Resident`, or `Disabled`) shared across Qwen4, Qwen3.8, and Muse.
pub type VisionEmbedMode = VisionResidencyMode;

/// Maximum `StaticArena` staging window per chunk for vision embedding scatter & DeepStack
/// injection (`32 MiB`, zero `cudaMalloc`, zero host sync stalls).
pub const VISION_STAGE_MAX_BYTES: usize = 32 * 1024 * 1024;

/// Default 2 GiB content-hashed LRU vision feature cache budget (`2048 MiB`).
pub const VISION_EMBED_CACHE_DEFAULT_BYTES: usize =
    DEFAULT_IMAGE_EMBED_CACHE_MB * 1024 * 1024;

/// Construct the canonical 2 GiB (or env/config overridden) shared [`VisionEmbedCache`],
/// optionally backed by `<ssd_cache_dir>/v5/mm` cold disk cache.
pub fn build_vision_embed_cache(
    cache_mb: Option<usize>,
    ssd_cache_dir: Option<&Path>,
    max_disk_bytes: Option<usize>,
) -> Arc<VisionEmbedCache> {
    Arc::new(VisionEmbedCache::from_mb_with_ssd_dir(
        cache_mb,
        ssd_cache_dir,
        max_disk_bytes,
    ))
}

/// Resolve the effective [`VisionEmbedMode`] (`Ephemeral` default = 0 GiB idle VRAM) from
/// `Sm75Config` (`vision_enabled`, `vision_mode`) and `SM75_VISION` environment override.
#[inline]
pub fn resolve_vision_embed_mode(config: &Sm75Config) -> VisionEmbedMode {
    if !config.vision_enabled {
        return VisionResidencyMode::Disabled;
    }
    if let Ok(raw) = std::env::var("SM75_VISION") {
        return parse_vision_residency_mode(Some(&raw));
    }
    parse_vision_residency_mode(Some(config.vision_mode.as_str()))
}

/// Compute lazy `mrope_cos_sin_cache` table length capped at
/// `max_position_embeddings.clamp(4096, 1_048_576)` (zero VRAM growth on normal prompts,
/// seamless power-of-two expansion up to 1M multimodal context).
#[inline(always)]
pub fn mrope_cache_req_len(needed_max_pos: usize, max_position_embeddings: usize) -> usize {
    let cap = max_position_embeddings.clamp(4096, 1_048_576);
    needed_max_pos.clamp(4096, cap).next_power_of_two().min(cap)
}

/// Extract the 3D MRoPE `T`-axis (`flat_3d[0..total_tokens]`) as non-negative `i64` positions
/// (used by `sm75_qsa_compress_store_fp16` optional `rope_positions`).
#[inline]
pub fn extract_mrope_t_axis_i64(flat_3d: &[i32], total_tokens: usize) -> Vec<i64> {
    flat_3d
        .iter()
        .take(total_tokens)
        .map(|&p| (p as i64).max(0))
        .collect()
}

/// Compute how many visual embedding rows fit inside one bounded `<= 32 MiB` staging slice
/// (`rows * (row_bytes + extra_bytes_per_row)` plus `StaticArena` 256 B alignment headroom).
#[inline(always)]
pub fn vision_stage_chunk_rows(
    row_bytes: usize,
    extra_bytes_per_row: usize,
    avail_bytes: usize,
) -> usize {
    let per_row = row_bytes.saturating_add(extra_bytes_per_row);
    if per_row == 0 {
        return 1;
    }
    let align_pad = if extra_bytes_per_row > 0 { 512 } else { 256 };
    let cap = if avail_bytes > 0 {
        VISION_STAGE_MAX_BYTES.min(avail_bytes)
    } else {
        VISION_STAGE_MAX_BYTES
    };
    let usable = cap.saturating_sub(align_pad);
    (usable / per_row).max(1)
}

/// Collect chunk-relative `(vis_row, global_tok_pos)` pairs for every sequence in `plan`.
///
/// Advances `vis_row` strictly once per entry in `seq.vision_token_positions` so any filtered
/// out-of-range position cannot shift subsequent visual embedding rows. Returns empty on
/// text-only tail chunks (`vision_token_positions.is_empty()`).
pub fn collect_vision_scatter_ops(
    plan: &StepPlan,
    h_cu_seqlens: &[i32],
    total_tokens: usize,
) -> Vec<(usize, i32)> {
    let mut ops = Vec::new();
    let mut vis_cursor = 0usize;
    for (s_idx, seq) in plan.sequences.iter().enumerate() {
        let base_i32 = h_cu_seqlens.get(s_idx).copied().unwrap_or(0);
        let seq_len = seq.token_ids.len();
        for &rel_p in &seq.vision_token_positions {
            let vis_row = vis_cursor;
            vis_cursor += 1;
            let rel_u = rel_p as usize;
            if base_i32 >= 0 && rel_u < seq_len {
                if let Some(g_u) = (base_i32 as usize).checked_add(rel_u) {
                    if g_u < total_tokens && g_u <= i32::MAX as usize {
                        ops.push((vis_row, g_u as i32));
                    }
                }
            }
        }
    }
    ops
}

/// Scatter `patch_embeds_f16` rows into `d_residual` (`[total_tokens, h]` FP16) using a bounded
/// `<= 32 MiB` `StaticArena` staging slice and coalesced D2D copies on `stream` (ZERO `cudaMalloc`,
/// ZERO host sync stalls).
///
/// # Safety
/// `d_residual` must be a valid FP16 device buffer for `[total_tokens, h]` on `stream`'s device.
pub unsafe fn scatter_vision_embeds_bounded(
    runtime: &CudaRuntime,
    stream: &CudaStream,
    arena: &mut StaticArena,
    d_residual: *mut c_void,
    patch_embeds_f16: &[u16],
    scatter_ops: &[(usize, i32)],
    h: usize,
) -> Result<()> {
    if h == 0 || patch_embeds_f16.is_empty() || scatter_ops.is_empty() {
        return Ok(());
    }
    let total_vis_rows = patch_embeds_f16.len() / h;
    if total_vis_rows == 0 {
        return Ok(());
    }
    let valid_end = scatter_ops.partition_point(|&(vr, _)| vr < total_vis_rows);
    if valid_end == 0 {
        return Ok(());
    }
    let ops = &scatter_ops[..valid_end];
    let row_bytes = h * 2;
    let max_chunk_rows = vision_stage_chunk_rows(row_bytes, 0, arena.remaining_bytes());
    let span_rows = ops
        .last()
        .map(|&(vr, _)| vr + 1)
        .unwrap_or(0)
        .saturating_sub(ops[0].0)
        .max(1);
    let stage_rows = span_rows.min(max_chunk_rows).max(1);

    let vmark = arena.checkpoint();
    let res = (|| -> Result<()> {
        let d_vis = arena.alloc(stage_rows * row_bytes)?;

        let mut op_idx = 0usize;
        while op_idx < ops.len() {
            let slice_vis_start = ops[op_idx].0;
            let slice_vis_limit = slice_vis_start
                .saturating_add(stage_rows)
                .min(total_vis_rows);

            let mut op_end = op_idx;
            let mut last_vis_row = slice_vis_start;
            while op_end < ops.len() && ops[op_end].0 < slice_vis_limit {
                last_vis_row = ops[op_end].0;
                op_end += 1;
            }
            let copy_rows = (last_vis_row - slice_vis_start) + 1;
            let src_start = slice_vis_start * h;
            let src_end = (slice_vis_start + copy_rows) * h;

            runtime.memcpy_h2d_async(
                d_vis.as_mut_ptr(),
                bytemuck::cast_slice(&patch_embeds_f16[src_start..src_end]),
                stream,
            )?;

            let mut k = op_idx;
            while k < op_end {
                let (vr0, dst0_i32) = ops[k];
                let dst0 = dst0_i32 as usize;
                let mut span = 1usize;
                while k + span < op_end
                    && ops[k + span].0 == vr0 + span
                    && ops[k + span].1 as usize == dst0 + span
                {
                    span += 1;
                }
                runtime.memcpy_d2d_async(
                    (d_residual as *mut u8).add(dst0 * row_bytes) as *mut c_void,
                    (d_vis.as_ptr() as *const u8).add((vr0 - slice_vis_start) * row_bytes)
                        as *const c_void,
                    span * row_bytes,
                    stream,
                )?;
                k += span;
            }
            op_idx = op_end;
        }
        Ok(())
    })();
    arena.restore(vmark);
    res
}

/// Inject DeepStack visual residual rows (`ds_f16`) into `d_residual` in bounded `<= 32 MiB`
/// `StaticArena` staging slices (`d_ds` + `d_idx`) on `stream`.
///
/// # Safety
/// `d_residual` must be a valid FP16 device buffer for `[total_tokens, h]` on `stream`'s device.
#[allow(clippy::too_many_arguments)]
pub unsafe fn inject_deepstack_bounded(
    runtime: &CudaRuntime,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    arena: &mut StaticArena,
    d_residual: *mut c_void,
    ds_f16: &[u16],
    scatter_ops: &[(usize, i32)],
    h: usize,
) -> Result<bool> {
    if h == 0 || ds_f16.is_empty() || scatter_ops.is_empty() {
        return Ok(false);
    }
    let total_ds_rows = ds_f16.len() / h;
    if total_ds_rows == 0 {
        return Ok(false);
    }
    let valid_end = scatter_ops.partition_point(|&(vr, _)| vr < total_ds_rows);
    if valid_end == 0 {
        return Ok(false);
    }
    let ops = &scatter_ops[..valid_end];
    let row_bytes = h * 2;
    let max_chunk_rows = vision_stage_chunk_rows(
        row_bytes,
        std::mem::size_of::<i32>(),
        arena.remaining_bytes(),
    );
    const DEEPSTACK_IDX_STACK_CAP: usize = 256;
    let stage_rows = ops
        .len()
        .min(max_chunk_rows)
        .min(DEEPSTACK_IDX_STACK_CAP)
        .max(1);

    let dmark = arena.checkpoint();
    let res = (|| -> Result<bool> {
        let d_ds = arena.alloc(stage_rows * row_bytes)?;
        let d_idx = arena.alloc_typed::<i32>(stage_rows)?;
        let mut h_idx_chunk = [0i32; DEEPSTACK_IDX_STACK_CAP];

        let mut op_idx = 0usize;
        while op_idx < ops.len() {
            let vr0 = ops[op_idx].0;
            let mut cur_rows = 1usize;
            while op_idx + cur_rows < ops.len()
                && cur_rows < stage_rows
                && ops[op_idx + cur_rows].0 == vr0 + cur_rows
            {
                cur_rows += 1;
            }
            for (dst, &(_, gpos)) in h_idx_chunk[..cur_rows]
                .iter_mut()
                .zip(&ops[op_idx..op_idx + cur_rows])
            {
                *dst = gpos;
            }
            let src_start = vr0 * h;
            let src_end = (vr0 + cur_rows) * h;

            runtime.memcpy_h2d_async(
                d_ds.as_mut_ptr(),
                bytemuck::cast_slice(&ds_f16[src_start..src_end]),
                stream,
            )?;
            runtime.memcpy_h2d_async(
                d_idx.as_mut_ptr(),
                bytemuck::cast_slice(&h_idx_chunk[..cur_rows]),
                stream,
            )?;
            let inject_res = aot.vit_deepstack_inject_fp16(
                d_residual,
                d_ds.as_ptr(),
                d_idx.as_ptr() as *const i32,
                cur_rows as i32,
                h as i32,
                stream.raw(),
            );
            // Synchronize before reusing or dropping stack-backed pageable `h_idx_chunk`.
            stream.synchronize()?;
            inject_res?;
            op_idx += cur_rows;
        }
        Ok(true)
    })();
    arena.restore(dmark);
    res
}

/// Assemble step-level `[3 * total_tokens]` flattened 3D MRoPE coordinates from `plan.vision`
/// and 1D token positions `h_pos`.
///
/// - Exact full-batch match (`mrope_pos_ids[0..3].len() == total_tokens`): covers single-sequence
///   chunked prefill AND text-only tail chunks after images.
/// - Mixed prefill + decode step (`mrope_pos_ids[0..3].len() == seq.token_ids.len() < total_tokens`):
///   maps the unique multimodal prefill sequence to its 3D coordinates and fills all other tokens
///   with `(pos, pos, pos)` (mathematically identical to 1D RoPE under Interleaved-MRoPE).
pub fn build_step_mrope_3d_positions(
    plan: &StepPlan,
    h_pos: &[i32],
    row_offsets: &[usize],
) -> Result<Option<Vec<i32>>> {
    let total_tokens = h_pos.len();
    if total_tokens == 0 {
        return Ok(None);
    }
    let Some(ref vb) = plan.vision else {
        return Ok(None);
    };
    let m0 = vb.mrope_pos_ids[0].len();
    if m0 == 0 || vb.mrope_pos_ids[1].len() != m0 || vb.mrope_pos_ids[2].len() != m0 {
        return Ok(None);
    }
    if m0 == total_tokens {
        return Ok(Some(flatten_mrope_3d_positions(&vb.mrope_pos_ids)?));
    }
    if m0 < total_tokens {
        let mut owner: Option<usize> = None;
        let mut vis_matches = 0usize;
        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            if !seq.vision_token_positions.is_empty() && seq.token_ids.len() == m0 {
                owner = Some(s_idx);
                vis_matches += 1;
            }
        }
        if vis_matches != 1 {
            owner = None;
            let mut prefill_matches = 0usize;
            for (s_idx, seq) in plan.sequences.iter().enumerate() {
                if seq.is_prefill && seq.token_ids.len() == m0 {
                    owner = Some(s_idx);
                    prefill_matches += 1;
                }
            }
            if prefill_matches != 1 {
                return Ok(None);
            }
        }
        if let Some(s_idx) = owner {
            if let Some(&base) = row_offsets.get(s_idx) {
                if base.saturating_add(m0) <= total_tokens {
                    let mut merged = [h_pos.to_vec(), h_pos.to_vec(), h_pos.to_vec()];
                    for axis in 0..3 {
                        merged[axis][base..base + m0].copy_from_slice(&vb.mrope_pos_ids[axis]);
                    }
                    return Ok(Some(flatten_mrope_3d_positions(&merged)?));
                }
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_chunk_rows_and_mrope_cache_bounds_exact() {
        // H=5120 FP16 -> 10240 B/row -> <= 32 MiB yields 3276 rows.
        let rows = vision_stage_chunk_rows(5120 * 2, 0, 64 * 1024 * 1024);
        assert!(rows >= 1 && rows * 10240 <= VISION_STAGE_MAX_BYTES);
        assert_eq!(mrope_cache_req_len(5000, 262_144), 8192);
        assert_eq!(mrope_cache_req_len(2_000_000, 1_048_576), 1_048_576);
        assert_eq!(extract_mrope_t_axis_i64(&[-2, 0, 5, 9, 9, 9], 3), vec![0, 0, 5]);
    }
}
