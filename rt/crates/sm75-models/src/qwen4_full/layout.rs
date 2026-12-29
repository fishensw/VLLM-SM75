//! CPU-only geometry, KV pool sizing, arena budget, and verify-metadata slab layout math
//! for Qwen4. All functions are pure and allocate no device memory.

use super::{
    env_policy::resolve_prefill_chunk_12k_enabled,
    MAX_DECODE_GRAPH_SEQS, MAX_DECODE_GRAPH_TOKENS, QWEN4_QSA_PAGE_SIZE,
};

/// Fixed 16-byte-aligned byte offsets inside the single contiguous pinned `h_ver_meta_slab` /
/// `d_ver_meta_slab` (consolidates 13 scattered decode/verify H2D transfers into 1 `memcpy_h2d_async`!).
/// Compute the lazy `mrope_cos_sin_cache` table length capped at
/// `max_position_embeddings.min(1_048_576)` (zero VRAM growth on normal prompts `<= 512K`,
/// seamless 1M expansion on ultra-long multimodal prompts).
#[inline]
pub(super) fn qwen4_mrope_cache_req_len(needed_max_pos: usize, max_position_embeddings: usize) -> usize {
    let cap = max_position_embeddings.clamp(4096, 1_048_576);
    needed_max_pos.clamp(4096, cap).next_power_of_two().min(cap)
}

/// Extract the 3D MRoPE `T`-axis (`flat_3d[0..total_tokens]`) as non-negative `i64` positions for
/// `sm75_qsa_compress_store_fp16`'s optional 3rd argument (`rope_positions`).
#[inline]
pub(super) fn qwen4_extract_mrope_t_axis_i64(flat_3d: &[i32], total_tokens: usize) -> Vec<i64> {
    flat_3d
        .iter()
        .take(total_tokens)
        .map(|&p| (p as i64).max(0))
        .collect()
}

#[derive(Clone, Copy)]
pub(super) struct VerMetaSlabOffsets {
    pub(super) off_token_ids: usize,
    pub(super) off_positions: usize,
    pub(super) off_positions_i64: usize,
    pub(super) off_rope_positions: usize,
    pub(super) off_rope_positions_i64: usize,
    pub(super) off_slot_mapping: usize,
    pub(super) off_dcp_slot_mapping: usize,
    pub(super) off_cu_seqlens: usize,
    pub(super) off_state_indices: usize,
    pub(super) off_prev_accepted_slots: usize,
    pub(super) off_token_to_req: usize,
    pub(super) off_token_vis_lens: usize,
    pub(super) off_visible_blocks: usize,
    pub(super) off_penalty_lens: usize,
    pub(super) off_rep_penalties: usize,
    pub(super) greedy_upload_bytes: usize,
    pub(super) total_bytes: usize,
}

impl VerMetaSlabOffsets {
    pub(super) const fn compute() -> Self {
        const fn align16(x: usize) -> usize {
            (x + 15) & !15
        }
        let t_i32 = MAX_DECODE_GRAPH_TOKENS * 4;
        let t_i64 = MAX_DECODE_GRAPH_TOKENS * 8;
        let s_i32 = MAX_DECODE_GRAPH_SEQS * 4;
        let cu_i32 = (MAX_DECODE_GRAPH_SEQS + 1) * 4;
        let mut off = 0usize;
        let off_token_ids = off;
        off = align16(off + t_i32);
        let off_positions = off;
        off = align16(off + t_i32);
        let off_positions_i64 = off;
        off = align16(off + t_i64);
        let off_rope_positions = off;
        off = align16(off + t_i32);
        let off_rope_positions_i64 = off;
        off = align16(off + t_i64);
        let off_slot_mapping = off;
        off = align16(off + t_i64);
        let off_dcp_slot_mapping = off;
        off = align16(off + t_i64);
        let off_cu_seqlens = off;
        off = align16(off + cu_i32);
        let off_state_indices = off;
        off = align16(off + s_i32);
        let off_prev_accepted_slots = off;
        off = align16(off + s_i32);
        let off_token_to_req = off;
        off = align16(off + t_i32);
        let off_token_vis_lens = off;
        off = align16(off + t_i32);
        let off_visible_blocks = off;
        off = align16(off + t_i32);
        let greedy_upload_bytes = off;
        let off_penalty_lens = off;
        off = align16(off + t_i32);
        let off_rep_penalties = off;
        off = align16(off + t_i32);
        Self {
            off_token_ids,
            off_positions,
            off_positions_i64,
            off_rope_positions,
            off_rope_positions_i64,
            off_slot_mapping,
            off_dcp_slot_mapping,
            off_cu_seqlens,
            off_state_indices,
            off_prev_accepted_slots,
            off_token_to_req,
            off_token_vis_lens,
            off_visible_blocks,
            off_penalty_lens,
            off_rep_penalties,
            greedy_upload_bytes,
            total_bytes: off,
        }
    }
}

#[inline]
pub(super) fn compute_kv_pool_blocks(
    kv_budget_bytes: usize,
    per_block_all_layers: usize,
    max_model_len: i64,
    dcp: usize,
) -> (usize, usize) {
    let max_fit_blocks = (kv_budget_bytes / per_block_all_layers).max(16);
    let tokens_per_block = QWEN4_QSA_PAGE_SIZE * dcp.max(1);
    let per_seq_blocks = if max_model_len > 0 {
        (max_model_len as usize).div_ceil(tokens_per_block)
    } else {
        0
    };
    (max_fit_blocks, per_seq_blocks)
}

/// Compute M-dimension chunk rows fitting inside static `Int8ActScratch` (`cap_elems`),
/// aligned down to 64 when `>= 64` for Humming SM75 `block_m=64` Tensor Core efficiency.
/// Returns `0` only if static scratch is unallocated (`cap_elems < k`).
#[inline]
pub(super) const fn int8_scratch_chunk_rows(cap_elems: usize, k: usize) -> usize {
    if k == 0 || cap_elems < k {
        return 0;
    }
    let raw = cap_elems / k;
    if raw >= 64 {
        (raw / 64) * 64
    } else {
        raw
    }
}

pub(super) fn resolve_prefill_arena_bytes_with_chunk12k(
    max_bt: usize,
    free_vram_bytes: usize,
    min_kv_floor_bytes: usize,
    env_raw: Option<&str>,
    chunk12k_enabled: bool,
) -> usize {
    let mib = 1024 * 1024usize;
    let safe_max = free_vram_bytes
        .saturating_sub(min_kv_floor_bytes)
        .clamp(128 * mib, 1024 * mib);

    if let Some(raw) = env_raw.map(str::trim).filter(|s| !s.is_empty()) {
        if !raw.eq_ignore_ascii_case("auto") {
            if let Ok(mb) = raw.parse::<usize>() {
                if mb > 0 {
                    return (mb.saturating_mul(mib)).clamp(128 * mib, safe_max);
                }
            }
        }
    }

    // Contract C-106 Chunk-12288 (`max_bt >= 8192`): Layer-0 full-batch buffers (`d_hc_streams`
    // 192 MiB + `d_block_in/out/attn/mlp` 192 MiB + optional `d_hc_compact` 48 MiB = 408-456 MiB)
    // need `800 MiB` auto-target (still clamped by `safe_max`) so Layer 0 keeps >340 MiB headroom
    // for `hc_prefill_imma` (~114 MiB full / ~41 MiB 3-MB), Layer-0 GDN/MoE, and both `SP=1` and
    // `SP=0`, while preserving ~1.18M KV on 4xT10 FP8 and ~3.55M KV on 4xT10 NVFP4.
    // For `max_bt < 8192` (e.g. 4096/5120), keep `[256..768] MiB` unchanged.
    let auto_target = if max_bt >= 8192 {
        let _ = chunk12k_enabled;
        800 * mib
    } else {
        max_bt
            .saturating_mul(49_152 * 2)
            .saturating_add(256 * mib)
            .clamp(256 * mib, 768 * mib)
    };
    auto_target.min(safe_max).max(128 * mib)
}

pub(super) fn resolve_prefill_arena_bytes(
    max_bt: usize,
    free_vram_bytes: usize,
    min_kv_floor_bytes: usize,
    env_raw: Option<&str>,
) -> usize {
    resolve_prefill_arena_bytes_with_chunk12k(
        max_bt,
        free_vram_bytes,
        min_kv_floor_bytes,
        env_raw,
        resolve_prefill_chunk_12k_enabled("auto", 4),
    )
}
