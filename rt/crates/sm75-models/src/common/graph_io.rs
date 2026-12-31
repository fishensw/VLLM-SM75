//! Coalesced single-H2D decode metadata slab (`VerMetaSlab` / `VerMetaSlabOffsets`),
//! incremental dirty-span block-table tracker (`compute_block_table_upload_span`),
//! pre-sized eager pinned staging (`EagerPinnedStaging`), and extended decode CUDA Graph
//! context-tier & bucket-key encoders (closing Drift D7 & Drift D8 across Qwen4/Qwen3.8/Muse).

use crate::context::TpSyncState;
use sm75_core::{Result, Sm75Error};
use sm75_cuda::{CudaEvent, CudaRuntime, CudaStream, DeviceBuffer, PinnedBuffer};
use std::sync::Arc;

/// Default maximum tokens captured in a single decode/spec-verify CUDA Graph step.
pub const DEFAULT_MAX_DECODE_GRAPH_TOKENS: usize = 64;
/// Default maximum concurrent sequences in a single decode/spec-verify CUDA Graph step.
pub const DEFAULT_MAX_DECODE_GRAPH_SEQS: usize = 16;

#[inline(always)]
const fn align16(x: usize) -> usize {
    (x + 15) & !15
}

/// Fixed 16-byte-aligned byte offsets inside a single contiguous pinned `h_ver_meta_slab` /
/// `d_ver_meta_slab` consolidating all scattered per-step decode/verify metadata H2D transfers
/// into **ONE** `memcpy_h2d_async` (eliminating Drift D7's 10 scattered H2D copies in Qwen3.8
/// and full re-uploads in Muse while staying bit-identical to Qwen4's layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerMetaSlabOffsets {
    pub max_tokens: usize,
    pub max_seqs: usize,
    pub off_token_ids: usize,
    pub off_positions: usize,
    pub off_positions_i64: usize,
    pub off_rope_positions: usize,
    pub off_rope_positions_i64: usize,
    pub off_slot_mapping: usize,
    pub off_dcp_slot_mapping: usize,
    pub off_cu_seqlens: usize,
    pub off_state_indices: usize,
    pub off_prev_accepted_slots: usize,
    pub off_token_to_req: usize,
    pub off_token_vis_lens: usize,
    pub off_visible_blocks: usize,
    pub off_seq_lens_kv: usize,
    pub off_swa_ring_slots: usize,
    pub greedy_upload_bytes: usize,
    pub off_penalty_lens: usize,
    pub off_rep_penalties: usize,
    pub total_bytes: usize,
}

impl VerMetaSlabOffsets {
    /// Compute 16B-aligned offsets for arbitrary `(max_tokens, max_seqs)`.
    #[inline]
    pub const fn compute_for(max_tokens: usize, max_seqs: usize) -> Self {
        let t_i32 = max_tokens * 4;
        let t_i64 = max_tokens * 8;
        let s_i32 = max_seqs * 4;
        let cu_i32 = (max_seqs + 1) * 4;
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
        let off_seq_lens_kv = off;
        off = align16(off + s_i32);
        let off_swa_ring_slots = off;
        off = align16(off + s_i32);
        let greedy_upload_bytes = off;
        let off_penalty_lens = off;
        off = align16(off + t_i32);
        let off_rep_penalties = off;
        off = align16(off + t_i32);
        Self {
            max_tokens,
            max_seqs,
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
            off_seq_lens_kv,
            off_swa_ring_slots,
            greedy_upload_bytes,
            off_penalty_lens,
            off_rep_penalties,
            total_bytes: off,
        }
    }

    /// Standard 64-token / 16-sequence decode graph slab layout.
    #[inline]
    pub const fn compute_default() -> Self {
        Self::compute_for(DEFAULT_MAX_DECODE_GRAPH_TOKENS, DEFAULT_MAX_DECODE_GRAPH_SEQS)
    }
}

/// Persistent fixed-address GPU + pinned host metadata slab uploading all per-step decode/verify
/// metadata in a SINGLE coalesced `memcpy_h2d_async` (`greedy_upload_bytes` or `total_bytes`).
pub struct VerMetaSlab {
    pub layout: VerMetaSlabOffsets,
    pub d_slab: DeviceBuffer,
    pub h_slab: PinnedBuffer,
}

impl VerMetaSlab {
    pub fn allocate(
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        max_tokens: usize,
        max_seqs: usize,
    ) -> Result<Self> {
        let layout = VerMetaSlabOffsets::compute_for(max_tokens.max(1), max_seqs.max(1));
        let mut d_slab = runtime.alloc_device(layout.total_bytes)?;
        let mut h_slab = PinnedBuffer::new(Arc::clone(runtime), layout.total_bytes)?;
        h_slab.as_mut_slice().fill(0);
        d_slab.zero_async(stream)?;
        Ok(Self {
            layout,
            d_slab,
            h_slab,
        })
    }

    /// Return a typed read-only device pointer at `byte_off` inside `d_slab`.
    ///
    /// # Safety
    /// `byte_off` must be one of `self.layout.off_*` properly aligned for `T`.
    #[inline(always)]
    pub unsafe fn d_ptr<T>(&self, byte_off: usize) -> *const T {
        (self.d_slab.as_ptr() as *const u8).add(byte_off) as *const T
    }

    /// Write a typed slice into the pinned host slab at `byte_off` with zero heap allocation.
    #[inline(always)]
    pub fn write_host_slice<T: bytemuck::Pod>(&mut self, byte_off: usize, src: &[T]) {
        let src_bytes: &[u8] = bytemuck::cast_slice(src);
        let dst = &mut self.h_slab.as_mut_slice()[byte_off..byte_off + src_bytes.len()];
        dst.copy_from_slice(src_bytes);
    }

    /// Enqueue ONE coalesced async H2D copy transferring either the greedy prefix
    /// (`layout.greedy_upload_bytes`) or the full slab including penalty metadata (`layout.total_bytes`).
    ///
    /// # Safety
    /// Caller must ensure previous GPU consumers of `d_slab` have finished or execute on `stream`.
    #[inline(always)]
    pub unsafe fn upload_async(
        &self,
        runtime: &CudaRuntime,
        stream: &CudaStream,
        include_penalties: bool,
    ) -> Result<()> {
        let bytes = if include_penalties {
            self.layout.total_bytes
        } else {
            self.layout.greedy_upload_bytes
        };
        runtime.memcpy_h2d_async(
            self.d_slab.raw_mut_ptr(),
            &self.h_slab.as_slice()[..bytes],
            stream,
        )
    }
}

/// Compute `[copy_start..copy_end)` range to upload for a sequence's decode graph block table row.
/// Compares the full cached host prefix `&cached_row[..prev_len]` against `&block_table[..prev_len]`
/// (exact L1/L2 RAM slice equality, zero allocation) so mid-table physical block swaps after
/// preemption/swap-in always trigger a full re-upload.
///
/// Returns:
/// - `(0, 0)` when `fill_n == 0`
/// - `(fill_n, fill_n)` when unchanged (**0 B H2D**)
/// - `(prev_len, fill_n)` for incremental tail append (typically 1 page = 4 B!)
/// - `(0, fill_n)` on reset / rollback / block replacement.
#[inline(always)]
pub fn compute_block_table_upload_span(
    block_table: &[i32],
    cached_row: &[i32],
    fill_n: usize,
    prev_len: usize,
) -> (usize, usize) {
    if fill_n == 0 {
        return (0, 0);
    }
    if prev_len == 0
        || fill_n < prev_len
        || prev_len > cached_row.len()
        || block_table[..prev_len] != cached_row[..prev_len]
    {
        (0, fill_n)
    } else if fill_n > prev_len {
        (prev_len, fill_n)
    } else {
        (fill_n, fill_n)
    }
}

/// Perform incremental delta-only block-table upload for sequence slot `slot` into fixed-address
/// `d_block_table [max_seq_slots, max_blocks_per_seq]` and host mirror `h_block_table`.
/// Updates `slot_uploaded_bt_len[slot]` in place and returns the number of `i32` entries copied.
///
/// # Safety
/// `d_block_table` and `h_block_table` must hold at least `(slot + 1) * max_blocks_per_seq` `i32`s.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn upload_block_table_row_delta(
    runtime: &CudaRuntime,
    stream: &CudaStream,
    d_block_table: &DeviceBuffer,
    h_block_table: &mut PinnedBuffer,
    slot_uploaded_bt_len: &mut [usize],
    slot: usize,
    max_blocks_per_seq: usize,
    block_table: &[i32],
) -> Result<usize> {
    let fill_n = block_table.len().min(max_blocks_per_seq);
    let prev_len = slot_uploaded_bt_len.get(slot).copied().unwrap_or(0);
    let row_base = slot * max_blocks_per_seq;
    let h_words: &mut [i32] = bytemuck::cast_slice_mut(h_block_table.as_mut_slice());
    let (copy_s, copy_e) = compute_block_table_upload_span(
        block_table,
        &h_words[row_base..row_base + max_blocks_per_seq],
        fill_n,
        prev_len,
    );
    if copy_e > copy_s {
        h_words[row_base + copy_s..row_base + copy_e].copy_from_slice(&block_table[copy_s..copy_e]);
        let byte_off = (row_base + copy_s) * 4;
        let byte_len = (copy_e - copy_s) * 4;
        runtime.memcpy_h2d_async(
            (d_block_table.raw_mut_ptr() as *mut u8).add(byte_off) as *mut std::ffi::c_void,
            &h_block_table.as_slice()[byte_off..byte_off + byte_len],
            stream,
        )?;
    }
    if let Some(len_slot) = slot_uploaded_bt_len.get_mut(slot) {
        *len_slot = fill_n;
    }
    Ok(copy_e.saturating_sub(copy_s))
}

/// Pre-sized pinned host staging for eager prefill/decode eliminating mid-step `cudaHostAlloc`
/// jitter across TP ranks (with lockstep barrier growth and event-fenced reuse).
pub struct EagerPinnedStaging {
    pub meta_buf: PinnedBuffer,
    pub done_event: CudaEvent,
    pub in_flight: bool,
}

impl EagerPinnedStaging {
    pub fn new(runtime: &Arc<CudaRuntime>, max_bt: usize, max_seq_slots: usize) -> Result<Self> {
        let min_1m_meta = max_seq_slots
            .saturating_mul(32_768 * 4)
            .saturating_add(512 * 1024);
        let init_meta = (max_bt.saturating_mul(128))
            .max(min_1m_meta)
            .max(1024 * 1024)
            .next_power_of_two();
        Ok(Self {
            meta_buf: PinnedBuffer::new(Arc::clone(runtime), init_meta)?,
            done_event: runtime.create_event()?,
            in_flight: false,
        })
    }

    #[inline]
    pub fn wait_ready(&mut self) -> Result<()> {
        if self.in_flight {
            self.done_event.synchronize()?;
            self.in_flight = false;
        }
        Ok(())
    }

    pub fn ensure_meta_cap(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        tp_sync: Option<&TpSyncState>,
        rank: usize,
        tp: usize,
        bytes: usize,
    ) -> Result<()> {
        if self.meta_buf.len() < bytes {
            if tp > 1 {
                if let Some(sync) = tp_sync {
                    let _ = sync.barrier_all_ok(rank as u32, true);
                }
            }
            let res = (|| -> Result<()> {
                self.wait_ready()?;
                let new_len = bytes.next_power_of_two().max(1024 * 1024);
                self.meta_buf = PinnedBuffer::new(Arc::clone(runtime), new_len)?;
                Ok(())
            })();
            if tp > 1 {
                if let Some(sync) = tp_sync {
                    let all_ok = sync.barrier_all_ok(rank as u32, res.is_ok());
                    res?;
                    if !all_ok {
                        return Err(Sm75Error::Cuda {
                            code: -1,
                            msg: "EagerPinnedStaging::ensure_meta_cap failed on >=1 TP rank"
                                .to_string(),
                        });
                    }
                    return Ok(());
                }
            }
            return res;
        }
        Ok(())
    }

    #[inline]
    pub fn record_in_flight(&mut self, stream: &CudaStream) -> Result<()> {
        self.done_event.record(stream)?;
        self.in_flight = true;
        Ok(())
    }
}

/* ========================================================================= */
/* Extended Decode CUDA Graph Bucket Selection (Fixes Drift D8 > 4096)       */
/* ========================================================================= */

/// Full context-tier ladder supporting Decode CUDA Graphs far beyond the legacy `4096` cap
/// (closes Drift D8 in Qwen3.8 & Muse: covers `256 -> 1024 -> 4096 -> 16384 -> 65536 -> 131072 ->
/// 262144 -> 1_048_576` local KV tokens per rank, clamped by `max_graph_ctx`).
pub const DECODE_GRAPH_CTX_TIERS: [usize; 8] = [
    256,
    1_024,
    4_096,
    16_384,
    65_536,
    131_072,
    262_144,
    1_048_576,
];

/// Map `local_max_vis` (per-rank visible KV tokens) to `(tier_idx, static_tier_cap)` supporting
/// full long-context decode CUDA Graphs up to `max_graph_ctx` (`<= 1_048_576`).
/// Returns `None` ONLY if `local_max_vis > max_graph_ctx` (caller runs eagerly).
#[inline(always)]
pub fn select_decode_graph_ctx_tier(
    local_max_vis: usize,
    max_graph_ctx: usize,
) -> Option<(usize, i32)> {
    let limit = max_graph_ctx.max(256);
    if local_max_vis > limit {
        return None;
    }
    for (idx, &cap) in DECODE_GRAPH_CTX_TIERS.iter().enumerate() {
        let eff_cap = cap.min(limit);
        if local_max_vis <= eff_cap {
            return Some((idx, eff_cap as i32));
        }
        if eff_cap >= limit {
            return Some((idx, limit as i32));
        }
    }
    Some((DECODE_GRAPH_CTX_TIERS.len() - 1, limit.min(i32::MAX as usize) as i32))
}

/// Unbounded Qwen4-style decode CUDA Graph bucket key (1 bucket serves `1..max_model_len`).
#[inline(always)]
pub const fn encode_decode_graph_bucket_key(
    total_tokens: usize,
    num_seqs: usize,
    is_spec_verify: bool,
    stochastic: bool,
) -> usize {
    (total_tokens & 0xFF)
        | ((num_seqs & 0xFF) << 8)
        | ((is_spec_verify as usize) << 16)
        | ((stochastic as usize) << 17)
}

/// Extended context-tiered decode CUDA Graph bucket key supporting 8 context tiers (`0..=7`,
/// up to 1M context, fixing Drift D8's 2-bit `ctx_tier & 0x3` cap).
#[inline(always)]
pub const fn encode_tiered_decode_graph_bucket_key(
    total_tokens: usize,
    num_seqs: usize,
    is_spec_verify: bool,
    use_topk: bool,
    ctx_tier: usize,
) -> usize {
    (total_tokens << 14)
        | ((num_seqs & 0xFF) << 6)
        | ((ctx_tier & 0x7) << 2)
        | ((is_spec_verify as usize) << 1)
        | (use_topk as usize)
}

/// Muse-Glimmer decode CUDA Graph bucket key preserving `max_q_len`, `extract_k`, and `ctx_tier`
/// (`0..=7`, extending beyond the legacy 1-bit `is_long_ctx` cap).
#[inline(always)]
pub const fn encode_muse_graph_bucket_key(
    total_tokens: usize,
    num_seqs: usize,
    max_q_len: usize,
    extract_k: usize,
    is_spec_verify: bool,
    use_topk: bool,
    ctx_tier: usize,
) -> usize {
    (total_tokens << 31)
        | ((num_seqs & 0xFF) << 23)
        | ((max_q_len & 0xFF) << 15)
        | ((extract_k & 0x3FF) << 5)
        | ((ctx_tier & 0x7) << 2)
        | ((is_spec_verify as usize) << 1)
        | (use_topk as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_table_delta_span_detects_append_unchanged_and_mid_swap() {
        let bt = [10, 11, 12, 13];
        let cached = [10, 11, -1, -1];
        assert_eq!(compute_block_table_upload_span(&bt, &cached, 4, 2), (2, 4));
        assert_eq!(compute_block_table_upload_span(&bt[..2], &cached, 2, 2), (2, 2));
        // Mid-table block swap forces full re-upload!
        let swapped = [10, 99, 12, 13];
        assert_eq!(compute_block_table_upload_span(&swapped, &cached, 4, 2), (0, 4));
        // Shrink / rollback forces full re-upload.
        assert_eq!(compute_block_table_upload_span(&bt[..1], &cached, 1, 2), (0, 1));
    }

    #[test]
    fn extended_decode_graph_ctx_tiers_cover_beyond_4096() {
        assert_eq!(select_decode_graph_ctx_tier(128, 262_144), Some((0, 256)));
        assert_eq!(select_decode_graph_ctx_tier(4096, 262_144), Some((2, 4096)));
        assert_eq!(select_decode_graph_ctx_tier(12_000, 262_144), Some((3, 16_384)));
        assert_eq!(select_decode_graph_ctx_tier(65_536, 262_144), Some((4, 65_536)));
        assert_eq!(select_decode_graph_ctx_tier(200_000, 262_144), Some((6, 262_144)));
        assert_eq!(select_decode_graph_ctx_tier(300_000, 262_144), None);

        let k_a = encode_tiered_decode_graph_bucket_key(1, 1, false, false, 3);
        let k_b = encode_tiered_decode_graph_bucket_key(1, 1, false, false, 6);
        assert_ne!(k_a, k_b);
    }
}
