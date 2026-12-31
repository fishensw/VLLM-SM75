//! Decode & speculative-verify CUDA Graph capture/replay I/O for `Muse-Glimmer-1.5-30B-NVFP4`.
//!
//! Closes **Drift D7** and **Drift D8** cleanly via `crate::common::graph_io`:
//! - **Drift D7 (Coalesced H2D + Incremental Block Table Delta)**: Consolidates all 9 per-step
//!   decode/verify metadata arrays (`token_ids`, `positions`, `verify_seq_lens`, `swa_tok_slots`,
//!   `global_slots_i32`, `cu_seqlens`, `seq_lens`, `seq_swa_slots`, `q_extract_count`) into ONE
//!   fixed-address [`VerMetaSlab`] (1 `memcpy_h2d_async` per step, zero heap allocation) and
//!   tracks per-row block-table deltas via [`upload_block_table_row_delta`] (0 B H2D when
//!   unchanged, 4 B H2D on single-page append!).
//! - **Drift D8 (Full 8-Tier Decode Graph Buckets up to 1M)**: Uses
//!   [`select_decode_graph_ctx_tier`] + [`encode_muse_graph_bucket_key`] (`ctx_tier in 0..=7`,
//!   covering `256 -> 1024 -> 4096 -> 16384 -> 65536 -> 131072 -> 262144 -> 1_048_576`).

use crate::common::graph_io::{
    encode_muse_graph_bucket_key, select_decode_graph_ctx_tier, upload_block_table_row_delta,
    VerMetaSlab,
};
use crate::models::muse::config::{
    muse_compute_uniform_verify_m, muse_fa2_verify_decode_splits_with_waves,
    muse_verify_token_seq_len, MuseTpShardLayout, MUSE_DECODE_GRAPH_BUCKETS, MUSE_HEAD_DIM,
    MUSE_LONG_CTX_SPLIT_THRESHOLD, MUSE_MAX_DECODE_GRAPH_SEQS, MUSE_MAX_DECODE_GRAPH_TOKENS,
    MUSE_MAX_POSITION_EMBEDDINGS, MUSE_PAGE_SIZE, MUSE_STOCHASTIC_EXTRACT_K,
};
use crate::models::muse::forward::{MuseGlimmerGpuRunner, MuseStepView};
use crate::models::muse::weights::{MuseEmbedTable, MuseLinearWeight};
use crate::spec::SpecRuntimeRefs;
use sm75_aot_sys::types::sm75_fa2_d128_decode_scratch_bytes_56sm;
use sm75_core::{ForwardOutput, GrammarMaskHook, Result, Sm75Error, StepPlan};
use sm75_cuda::{CudaBackend, CudaEvent, CudaRuntime, CudaStream, DeviceBuffer, PinnedBuffer};
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

/// Persistent fixed-address GPU + pinned host IO slots for single-graph Decode & DFlash-2 Verify
/// CUDA Graph capture and replay (`batch in {1,2,3,4,8,16}`, up to `64` verify tokens).
pub(crate) struct MuseDecodeGraphIO {
    pub(crate) max_seqs: usize,
    pub(crate) max_tokens: usize,
    pub(crate) max_blocks_per_seq: usize,
    pub(crate) max_extract_k: usize,
    pub(crate) q_extract_chunk_width: usize,
    /// Single coalesced H2D metadata slab holding all 9 per-step scalar/index arrays (Drift D7).
    pub(crate) meta_slab: VerMetaSlab,
    /// Persistent fixed-address GPU + pinned host block table for incremental delta upload (Drift D7).
    pub(crate) d_block_table: DeviceBuffer,
    pub(crate) h_block_table: PinnedBuffer,
    pub(crate) slot_uploaded_bt_len: Vec<usize>,
    pub(crate) bt_row_owner: Vec<Option<u64>>,
    /// Per-token block-table fanout (on-device GDDR6 D2D) for non-uniform verify fallback.
    pub(crate) d_tok_block_table: DeviceBuffer,
    pub(crate) d_q_extract_indices: DeviceBuffer,
    pub(crate) d_fa2_split_scratch: DeviceBuffer,
    /// Persistent device outputs.
    pub(crate) d_dflash_aux: DeviceBuffer,
    pub(crate) d_out_ids: DeviceBuffer,
    pub(crate) d_out_vals: DeviceBuffer,
    pub(crate) d_out_topk_ids: DeviceBuffer,
    pub(crate) d_out_topk_vals: DeviceBuffer,
    /// Pinned host output staging + dedicated D2H completion event for async ctx_kv overlap.
    pub(crate) h_out_ids: PinnedBuffer,
    pub(crate) h_out_vals: PinnedBuffer,
    pub(crate) h_out_topk_ids: PinnedBuffer,
    pub(crate) h_out_topk_vals: PinnedBuffer,
    pub(crate) d2h_overlap_event: CudaEvent,
    /// Pre-allocated host scratch vectors reused every step (ZERO per-step heap allocations!).
    h_tok_scratch: Vec<i32>,
    h_pos_scratch: Vec<i32>,
    h_verify_sl_scratch: Vec<i32>,
    h_swa_tok_scratch: Vec<i32>,
    h_glob_slot_scratch: Vec<i32>,
    h_cu_scratch: Vec<i32>,
    h_seq_lens_scratch: Vec<i32>,
    h_seq_swa_scratch: Vec<i32>,
    /// Pre-allocated host output readback buffers reused in `finish_decode_graph_outputs_impl`.
    h_ids_buf: Vec<i32>,
    h_vals_buf: Vec<f32>,
    h_tk_ids_buf: Vec<i32>,
    h_tk_vals_buf: Vec<f32>,
    /// Prepared metadata bridged from `prepare_decode_graph_inputs` -> `run_decode_graph_body` -> `finish`.
    pub(crate) prepared_total_tokens: usize,
    pub(crate) prepared_num_seqs: usize,
    pub(crate) prepared_max_q_len: usize,
    pub(crate) prepared_uniform_verify_m: usize,
    pub(crate) prepared_is_all_single_token: bool,
    pub(crate) prepared_ctx_tier: usize,
    pub(crate) prepared_is_long_ctx: bool,
    pub(crate) prepared_use_topk: bool,
    pub(crate) prepared_extract_k: usize,
    pub(crate) prepared_swa_slots: Vec<usize>,
    pub(crate) prepared_row_offsets: Vec<usize>,
    pub(crate) prepared_start_positions: Vec<u32>,
    pub(crate) prepared_seq_lens: Vec<usize>,
    pub(crate) prepared_step_start: Instant,
}

impl MuseDecodeGraphIO {
    pub(crate) fn allocate(
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        shard: &MuseTpShardLayout,
        hidden_size: usize,
        max_blocks_per_seq: usize,
        num_sms: u32,
        split_kv_waves: usize,
    ) -> Result<Self> {
        let max_seqs = MUSE_MAX_DECODE_GRAPH_SEQS;
        let max_tokens = MUSE_MAX_DECODE_GRAPH_TOKENS;
        let max_blocks = max_blocks_per_seq.max(64);
        let max_extract_k = MUSE_STOCHASTIC_EXTRACT_K.min(shard.vocab_local).max(1);
        let chunk_w = if shard.q_dim_local % 256 == 0 && shard.qkv_gate_dim_local % 256 == 0 {
            256usize
        } else {
            MUSE_HEAD_DIM
        };
        let q_chunks_per_tok = shard.q_dim_local / chunk_w;
        let stride_chunks_per_tok = shard.qkv_gate_dim_local / chunk_w;
        let mut q_idx_host = Vec::with_capacity(max_tokens * q_chunks_per_tok);
        for t in 0..max_tokens {
            for c in 0..q_chunks_per_tok {
                q_idx_host.push((t * stride_chunks_per_tok + c) as i32);
            }
        }
        let mut d_q_extract_indices =
            runtime.alloc_device(q_idx_host.len().max(1) * std::mem::size_of::<i32>())?;
        d_q_extract_indices.copy_from_host(bytemuck::cast_slice(&q_idx_host))?;

        let waves = split_kv_waves.clamp(2, 64);
        let split_bytes =
            sm75_fa2_d128_decode_scratch_bytes_56sm(max_tokens, shard.q_local, waves).max(256);
        debug_assert!((1..=max_tokens).all(|t| {
            [false, true].into_iter().all(|long_ctx| {
                sm75_fa2_d128_decode_scratch_bytes_56sm(
                    t,
                    shard.q_local,
                    muse_fa2_verify_decode_splits_with_waves(t, num_sms, long_ctx, waves) as usize,
                ) <= split_bytes
            })
        }));

        let meta_slab = VerMetaSlab::allocate(runtime, stream, max_tokens, max_seqs)?;

        let bt_bytes = max_seqs * max_blocks * std::mem::size_of::<i32>();
        let mut h_block_table = PinnedBuffer::new(Arc::clone(runtime), bt_bytes)?;
        bytemuck::cast_slice_mut::<u8, i32>(h_block_table.as_mut_slice()).fill(-1i32);
        let mut d_block_table = runtime.alloc_device(bt_bytes)?;
        d_block_table.copy_from_host(h_block_table.as_slice())?;
        let mut d_tok_block_table =
            runtime.alloc_device(max_tokens * max_blocks * std::mem::size_of::<i32>())?;
        d_tok_block_table.zero_async(stream)?;

        let d2h_overlap_event = runtime.create_event()?;

        Ok(Self {
            max_seqs,
            max_tokens,
            max_blocks_per_seq: max_blocks,
            max_extract_k,
            q_extract_chunk_width: chunk_w,
            meta_slab,
            d_block_table,
            h_block_table,
            slot_uploaded_bt_len: vec![0; max_seqs],
            bt_row_owner: vec![None; max_seqs],
            d_tok_block_table,
            d_q_extract_indices,
            d_fa2_split_scratch: runtime.alloc_device(split_bytes)?,
            d_dflash_aux: runtime.alloc_device(
                max_tokens * crate::models::muse::config::MUSE_DFLASH2_TARGET_LAYERS.len()
                    * hidden_size
                    * 2,
            )?,
            d_out_ids: runtime.alloc_device(max_tokens * 4)?,
            d_out_vals: runtime.alloc_device(max_tokens * 4)?,
            d_out_topk_ids: runtime.alloc_device(max_tokens * max_extract_k * 4)?,
            d_out_topk_vals: runtime.alloc_device(max_tokens * max_extract_k * 4)?,
            h_out_ids: PinnedBuffer::new(Arc::clone(runtime), max_tokens * 4)?,
            h_out_vals: PinnedBuffer::new(Arc::clone(runtime), max_tokens * 4)?,
            h_out_topk_ids: PinnedBuffer::new(Arc::clone(runtime), max_tokens * max_extract_k * 4)?,
            h_out_topk_vals: PinnedBuffer::new(
                Arc::clone(runtime),
                max_tokens * max_extract_k * 4,
            )?,
            d2h_overlap_event,
            h_tok_scratch: Vec::with_capacity(max_tokens),
            h_pos_scratch: Vec::with_capacity(max_tokens),
            h_verify_sl_scratch: Vec::with_capacity(max_tokens),
            h_swa_tok_scratch: Vec::with_capacity(max_tokens),
            h_glob_slot_scratch: Vec::with_capacity(max_tokens),
            h_cu_scratch: Vec::with_capacity(max_seqs + 1),
            h_seq_lens_scratch: Vec::with_capacity(max_seqs),
            h_seq_swa_scratch: Vec::with_capacity(max_seqs),
            h_ids_buf: Vec::with_capacity(max_tokens),
            h_vals_buf: Vec::with_capacity(max_tokens),
            h_tk_ids_buf: Vec::with_capacity(max_tokens * max_extract_k),
            h_tk_vals_buf: Vec::with_capacity(max_tokens * max_extract_k),
            prepared_total_tokens: 0,
            prepared_num_seqs: 0,
            prepared_max_q_len: 1,
            prepared_uniform_verify_m: 0,
            prepared_is_all_single_token: true,
            prepared_ctx_tier: 0,
            prepared_is_long_ctx: false,
            prepared_use_topk: false,
            prepared_extract_k: 1,
            prepared_swa_slots: Vec::with_capacity(max_seqs),
            prepared_row_offsets: Vec::with_capacity(max_seqs),
            prepared_start_positions: Vec::with_capacity(max_seqs),
            prepared_seq_lens: Vec::with_capacity(max_seqs),
            prepared_step_start: Instant::now(),
        })
    }

    /// Invalidate cached block-table upload lengths across all batch rows (called on slot reset
    /// or PR #23 SWA boundary restore so subsequent steps perform a clean row sync).
    #[inline]
    pub(crate) fn invalidate_bt_cache(&mut self) {
        self.slot_uploaded_bt_len.fill(0);
        self.bt_row_owner.fill(None);
    }

    /// Write all 9 pre-packed per-step decode/verify metadata slices into `meta_slab.h_slab`
    /// and issue ONE coalesced async H2D copy (`greedy_upload_bytes`, Drift D7).
    #[inline]
    unsafe fn upload_coalesced_meta(
        &mut self,
        runtime: &CudaRuntime,
        stream: &CudaStream,
        q_chunks_cnt: u32,
    ) -> Result<()> {
        let lay = self.meta_slab.layout;
        self.meta_slab
            .write_host_slice(lay.off_token_ids, &self.h_tok_scratch);
        self.meta_slab
            .write_host_slice(lay.off_positions, &self.h_pos_scratch);
        self.meta_slab
            .write_host_slice(lay.off_token_vis_lens, &self.h_verify_sl_scratch);
        self.meta_slab
            .write_host_slice(lay.off_token_to_req, &self.h_swa_tok_scratch);
        self.meta_slab
            .write_host_slice(lay.off_rope_positions, &self.h_glob_slot_scratch);
        self.meta_slab
            .write_host_slice(lay.off_cu_seqlens, &self.h_cu_scratch);
        self.meta_slab
            .write_host_slice(lay.off_seq_lens_kv, &self.h_seq_lens_scratch);
        self.meta_slab
            .write_host_slice(lay.off_swa_ring_slots, &self.h_seq_swa_scratch);
        let q_cnt_word = [q_chunks_cnt];
        self.meta_slab
            .write_host_slice(lay.off_state_indices, &q_cnt_word);
        self.meta_slab.upload_async(runtime, stream, false)
    }
}

impl MuseGlimmerGpuRunner {
    /// Compute the 8-tier decode CUDA Graph bucket key (Drift D8: `select_decode_graph_ctx_tier`
    /// + `encode_muse_graph_bucket_key` covering up to `1_048_576` tokens), or `None` for eager.
    pub(crate) fn decode_graph_bucket_key_impl(&self, plan: &StepPlan) -> Option<usize> {
        if !crate::context::cuda_graph_enabled_for_config(&self.config)
            || !plan.is_pure_decode
            || plan.sequences.is_empty()
        {
            return None;
        }
        if plan.vision.is_some()
            || plan.sequences.iter().any(|s| {
                s.sampling.logprobs || (s.sampling.repetition_penalty - 1.0).abs() > 1e-5
            })
        {
            return None;
        }
        if self
            .grammar_mask_hook
            .as_ref()
            .is_some_and(GrammarMaskHook::has_any_mask)
        {
            return None;
        }
        let num_seqs = plan.sequences.len();
        if num_seqs > self.graph_io.max_seqs || num_seqs > self.max_swa_slots {
            return None;
        }
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        if total_tokens == 0 || total_tokens > self.graph_io.max_tokens {
            return None;
        }
        let is_single_tok = plan.sequences.iter().all(|s| s.token_ids.len() == 1);
        if is_single_tok && !MUSE_DECODE_GRAPH_BUCKETS.contains(&num_seqs) {
            return None;
        }
        if self.tp > 1 && !self.can_use_fused_p2p_postnorm(total_tokens) {
            // For TP>1 DFlash-2 verify with total_tokens > 16, still require P2P readiness (zero NCCL inside graph).
            if !self.p2p_v0210_ready(total_tokens * self.meta.hidden_size)
                || !self.aot.has_p2p_ar_postnorm_res_prenorm()
            {
                return None;
            }
        }
        let mut is_spec = false;
        let mut max_q_len = 1usize;
        let mut max_ctx = 1usize;
        for seq in &plan.sequences {
            let slen = seq.token_ids.len();
            max_q_len = max_q_len.max(slen);
            max_ctx = max_ctx.max(seq.context_len as usize);
            if slen > 1 || !seq.draft_tokens.is_empty() {
                is_spec = true;
            }
            let start_pos = seq.context_len.saturating_sub(slen as u32) as usize;
            if !self.meta.is_swa_ring_write_wrap_safe(start_pos, slen) {
                return None;
            }
            let needed_blocks = (seq.context_len as usize).div_ceil(MUSE_PAGE_SIZE);
            if needed_blocks > self.graph_io.max_blocks_per_seq {
                return None;
            }
        }
        let max_graph_ctx = self
            .graph_io
            .max_blocks_per_seq
            .saturating_mul(MUSE_PAGE_SIZE)
            .min(MUSE_MAX_POSITION_EMBEDDINGS);
        let (ctx_tier, _tier_cap) = select_decode_graph_ctx_tier(max_ctx, max_graph_ctx)?;

        let use_topk = !plan.sequences.iter().all(|s| s.sampling.temperature <= 1e-5);
        let extract_k = if use_topk {
            plan.sequences
                .iter()
                .map(|s| {
                    if s.sampling.top_k > 0 {
                        (s.sampling.top_k as usize).clamp(32, MUSE_STOCHASTIC_EXTRACT_K)
                    } else {
                        MUSE_STOCHASTIC_EXTRACT_K
                    }
                })
                .max()
                .unwrap_or(MUSE_STOCHASTIC_EXTRACT_K)
                .min(self.graph_io.max_extract_k)
        } else {
            1usize
        };
        Some(encode_muse_graph_bucket_key(
            total_tokens,
            num_seqs,
            max_q_len,
            extract_k,
            is_spec,
            use_topk,
            ctx_tier,
        ))
    }

    /// Stage decode/verify inputs OUTSIDE CUDA Graph capture/replay using ONE coalesced
    /// [`VerMetaSlab`] H2D copy + per-row incremental [`upload_block_table_row_delta`] (Drift D7).
    pub(crate) fn prepare_decode_graph_inputs_impl(&mut self, plan: &StepPlan) -> Result<()> {
        self.graph_io.prepared_step_start = Instant::now();
        self.runtime.set_device(self.device_id)?;
        let num_seqs = plan.sequences.len();
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        let max_bt = self.graph_io.max_blocks_per_seq;
        let is_all_single_token = plan.sequences.iter().all(|s| s.token_ids.len() == 1);
        let uniform_verify_m = muse_compute_uniform_verify_m(plan);
        let use_topk = !plan.sequences.iter().all(|s| s.sampling.temperature <= 1e-5);
        let extract_k = if use_topk {
            plan.sequences
                .iter()
                .map(|s| {
                    if s.sampling.top_k > 0 {
                        (s.sampling.top_k as usize).clamp(32, MUSE_STOCHASTIC_EXTRACT_K)
                    } else {
                        MUSE_STOCHASTIC_EXTRACT_K
                    }
                })
                .max()
                .unwrap_or(MUSE_STOCHASTIC_EXTRACT_K)
                .min(self.graph_io.max_extract_k)
        } else {
            1usize
        };

        let max_ctx = plan
            .sequences
            .iter()
            .map(|s| s.context_len as usize)
            .max()
            .unwrap_or(1);
        let max_graph_ctx = max_bt
            .saturating_mul(MUSE_PAGE_SIZE)
            .min(MUSE_MAX_POSITION_EMBEDDINGS);
        let (ctx_tier, _tier_cap) =
            select_decode_graph_ctx_tier(max_ctx, max_graph_ctx).unwrap_or((0, 256));
        // Tier 3 starts at `> 4096` (up to `16384`) and covers `MUSE_LONG_CTX_SPLIT_THRESHOLD (8192)`
        // consistently for every step hitting the same `ctx_tier` CUDA Graph executable.
        let is_long_ctx = ctx_tier >= 3 || max_ctx >= MUSE_LONG_CTX_SPLIT_THRESHOLD;

        self.graph_io.h_tok_scratch.clear();
        self.graph_io.h_pos_scratch.clear();
        self.graph_io.h_verify_sl_scratch.clear();
        self.graph_io.h_swa_tok_scratch.clear();
        self.graph_io.h_glob_slot_scratch.clear();
        self.graph_io.h_cu_scratch.clear();
        self.graph_io.h_seq_lens_scratch.clear();
        self.graph_io.h_seq_swa_scratch.clear();
        self.graph_io.prepared_swa_slots.clear();
        self.graph_io.prepared_row_offsets.clear();
        self.graph_io.prepared_start_positions.clear();
        self.graph_io.prepared_seq_lens.clear();

        self.graph_io.h_cu_scratch.push(0i32);
        let mut max_q_len = 1usize;

        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let swa_slot = self.resolve_seq_swa_slot(s_idx, seq)?;
            let slen = seq.token_ids.len();
            let start_pos = seq.context_len.saturating_sub(slen as u32);
            if self.slot_owner[swa_slot] != Some(seq.seq_id) || start_pos == 0 {
                let prev_owner = self.slot_owner[swa_slot];
                self.slot_owner[swa_slot] = Some(seq.seq_id);
                self.seq_seen_tokens[swa_slot].clear();
                if let Some(ref mut drafter) = self.dflash2 {
                    drafter.reset_seq_slot(swa_slot as u32);
                }
                if let Some(old_id) = prev_owner {
                    if old_id != seq.seq_id && old_id != 0 {
                        self.adaptive_ctrl.remove_seq(old_id);
                    }
                }
                if seq.seq_id != 0 {
                    self.adaptive_ctrl.reset_seq(seq.seq_id);
                }
            }

            let row_off = self.graph_io.h_tok_scratch.len();
            self.graph_io.prepared_swa_slots.push(swa_slot);
            self.graph_io.prepared_row_offsets.push(row_off);
            self.graph_io.prepared_start_positions.push(start_pos);
            self.graph_io.prepared_seq_lens.push(slen);
            self.graph_io.h_seq_lens_scratch.push(seq.context_len as i32);
            self.graph_io.h_seq_swa_scratch.push(swa_slot as i32);
            max_q_len = max_q_len.max(slen);

            for (j, &tok) in seq.token_ids.iter().enumerate() {
                let pos = (start_pos + j as u32) as i32;
                let g_slot = seq
                    .slot_mapping
                    .get(j)
                    .copied()
                    .unwrap_or_else(|| {
                        let u_pos = pos.max(0) as usize;
                        let blk = u_pos / MUSE_PAGE_SIZE;
                        let off = u_pos % MUSE_PAGE_SIZE;
                        match seq.block_table.get(blk).copied() {
                            Some(phys) if phys >= 0 => {
                                (phys as i64) * (MUSE_PAGE_SIZE as i64) + (off as i64)
                            }
                            _ => pos as i64,
                        }
                    }) as i32;
                self.graph_io.h_tok_scratch.push(tok as i32);
                self.graph_io.h_pos_scratch.push(pos);
                self.graph_io
                    .h_verify_sl_scratch
                    .push(muse_verify_token_seq_len(pos));
                self.graph_io.h_swa_tok_scratch.push(swa_slot as i32);
                self.graph_io.h_glob_slot_scratch.push(g_slot);
                if j == 0 {
                    self.seq_seen_tokens[swa_slot].insert(tok);
                }
            }
            self.graph_io
                .h_cu_scratch
                .push(self.graph_io.h_tok_scratch.len() as i32);

            // Drift D7: Incremental delta-only block-table H2D upload (0 B when unchanged,
            // 4 B on single-page append; full row sync on sequence switch or mid-table swap).
            if self.graph_io.bt_row_owner[s_idx] != Some(seq.seq_id) {
                self.graph_io.bt_row_owner[s_idx] = Some(seq.seq_id);
                self.graph_io.slot_uploaded_bt_len[s_idx] = 0;
            }
            unsafe {
                let _copied_words = upload_block_table_row_delta(
                    &self.runtime,
                    &self.stream,
                    &self.graph_io.d_block_table,
                    &mut self.graph_io.h_block_table,
                    &mut self.graph_io.slot_uploaded_bt_len,
                    s_idx,
                    max_bt,
                    &seq.block_table,
                )?;
            }

            // On-device GDDR6 D2D fanout ONLY for non-uniform multi-token verify fallback.
            if !is_all_single_token && uniform_verify_m == 0 {
                let active_words = seq.block_table.len().min(max_bt).max(1);
                let active_bytes = active_words * std::mem::size_of::<i32>();
                let row_stride_bytes = max_bt * std::mem::size_of::<i32>();
                unsafe {
                    let d_bt_base = self.graph_io.d_block_table.as_ptr() as *const u8;
                    let d_tok_bt_base = self.graph_io.d_tok_block_table.raw_mut_ptr() as *mut u8;
                    let seq_bt_src = d_bt_base.add(s_idx * row_stride_bytes) as *const c_void;
                    for j in 0..slen {
                        let tok_dst =
                            d_tok_bt_base.add((row_off + j) * row_stride_bytes) as *mut c_void;
                        self.runtime.memcpy_d2d_async(
                            tok_dst,
                            seq_bt_src,
                            active_bytes,
                            &self.stream,
                        )?;
                    }
                }
            }
        }

        // ONE coalesced async H2D copy for all 9 per-step metadata arrays via `VerMetaSlab`!
        let q_chunks_cnt =
            (total_tokens * (self.shard.q_dim_local / self.graph_io.q_extract_chunk_width)) as u32;
        unsafe {
            self.graph_io
                .upload_coalesced_meta(&self.runtime, &self.stream, q_chunks_cnt)?;
        }

        self.graph_io.prepared_total_tokens = total_tokens;
        self.graph_io.prepared_num_seqs = num_seqs;
        self.graph_io.prepared_max_q_len = max_q_len;
        self.graph_io.prepared_uniform_verify_m = uniform_verify_m;
        self.graph_io.prepared_is_all_single_token = is_all_single_token;
        self.graph_io.prepared_ctx_tier = ctx_tier;
        self.graph_io.prepared_is_long_ctx = is_long_ctx;
        self.graph_io.prepared_use_topk = use_topk;
        self.graph_io.prepared_extract_k = extract_k;
        Ok(())
    }

    /// Execute 100% pure GPU kernels captured and replayed inside `ThreadLocalCudaGraph`.
    pub(crate) fn run_decode_graph_body_impl(&mut self, _plan: &StepPlan) -> Result<()> {
        self.arena.reset();
        let lay = self.graph_io.meta_slab.layout;
        let view = unsafe {
            MuseStepView {
                total_tokens: self.graph_io.prepared_total_tokens,
                num_seqs: self.graph_io.prepared_num_seqs,
                max_q_len: self.graph_io.prepared_max_q_len,
                uniform_verify_m: self.graph_io.prepared_uniform_verify_m,
                table_width: self.graph_io.max_blocks_per_seq,
                is_all_single_token: self.graph_io.prepared_is_all_single_token,
                is_long_ctx: self.graph_io.prepared_is_long_ctx,
                in_cuda_graph: true,
                compute_lm_head: true,
                lm_head_all_rows: true,
                use_topk_extract: self.graph_io.prepared_use_topk,
                compute_lse_host_softcap: false,
                extract_k: self.graph_io.prepared_extract_k,
                d_token_ids: self.graph_io.meta_slab.d_ptr::<i32>(lay.off_token_ids),
                d_positions: self.graph_io.meta_slab.d_ptr::<i32>(lay.off_positions),
                d_verify_seq_lens: self
                    .graph_io
                    .meta_slab
                    .d_ptr::<i32>(lay.off_token_vis_lens),
                d_swa_tok_slots: self.graph_io.meta_slab.d_ptr::<i32>(lay.off_token_to_req),
                d_global_slots_i32: self
                    .graph_io
                    .meta_slab
                    .d_ptr::<i32>(lay.off_rope_positions),
                d_cu_seqlens: self.graph_io.meta_slab.d_ptr::<i32>(lay.off_cu_seqlens),
                d_seq_lens: self.graph_io.meta_slab.d_ptr::<i32>(lay.off_seq_lens_kv),
                d_seq_swa_slots: self
                    .graph_io
                    .meta_slab
                    .d_ptr::<i32>(lay.off_swa_ring_slots),
                d_block_table: self.graph_io.d_block_table.as_ptr() as *const i32,
                d_tok_block_table: if self.graph_io.prepared_is_all_single_token
                    && self.graph_io.prepared_total_tokens == self.graph_io.prepared_num_seqs
                {
                    self.graph_io.d_block_table.as_ptr() as *const i32
                } else {
                    self.graph_io.d_tok_block_table.as_ptr() as *const i32
                },
                d_tok_seq_idx: std::ptr::null(),
                swa_expanded_ring_cap: 0,
                d_q_extract_indices: self.graph_io.d_q_extract_indices.as_ptr() as *const i32,
                d_q_extract_count: self
                    .graph_io
                    .meta_slab
                    .d_ptr::<u32>(lay.off_state_indices),
                d_fa2_split_scratch: self.graph_io.d_fa2_split_scratch.raw_mut_ptr(),
                d_dflash_aux: if self.dflash2_capture_enabled {
                    self.graph_io.d_dflash_aux.raw_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                d_out_ids: self.graph_io.d_out_ids.raw_mut_ptr() as *mut i32,
                d_out_vals: self.graph_io.d_out_vals.raw_mut_ptr() as *mut f32,
                d_out_topk_ids: self.graph_io.d_out_topk_ids.raw_mut_ptr() as *mut i32,
                d_out_topk_vals: self.graph_io.d_out_topk_vals.raw_mut_ptr() as *mut f32,
            }
        };
        let cublas_arc = Arc::clone(&self.cublas);
        let cublas = cublas_arc
            .lock()
            .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
        let _ = unsafe { self.run_transformer_gpu(&cublas, &view, None)? };
        Ok(())
    }

    /// Post-replay pinned D2H readback + async DFlash-2 context-KV overlap + TP reduction.
    pub(crate) fn finish_decode_graph_outputs_impl(
        &mut self,
        plan: &StepPlan,
    ) -> Result<ForwardOutput> {
        let lm_rows = self.graph_io.prepared_total_tokens;
        let use_topk = self.graph_io.prepared_use_topk;
        let extract_k = self.graph_io.prepared_extract_k;
        self.last_dflash_aux_tokens = if self.dflash2_capture_enabled {
            lm_rows
        } else {
            0
        };

        let swa_slots = std::mem::take(&mut self.graph_io.prepared_swa_slots);
        let row_offsets = std::mem::take(&mut self.graph_io.prepared_row_offsets);
        let start_positions = std::mem::take(&mut self.graph_io.prepared_start_positions);
        let seq_lens = std::mem::take(&mut self.graph_io.prepared_seq_lens);
        let mut h_ids = std::mem::take(&mut self.graph_io.h_ids_buf);
        let mut h_vals = std::mem::take(&mut self.graph_io.h_vals_buf);
        let mut h_tk_ids = std::mem::take(&mut self.graph_io.h_tk_ids_buf);
        let mut h_tk_vals = std::mem::take(&mut self.graph_io.h_tk_vals_buf);
        let d_dflash_aux = if self.dflash2_capture_enabled {
            self.graph_io.d_dflash_aux.as_ptr()
        } else {
            std::ptr::null()
        };

        let res = (|| -> Result<ForwardOutput> {
            unsafe {
                if use_topk {
                    let n = lm_rows * extract_k;
                    self.runtime.memcpy_d2h_async(
                        &mut self.graph_io.h_out_topk_ids.as_mut_slice()[..n * 4],
                        self.graph_io.d_out_topk_ids.as_ptr(),
                        &self.stream,
                    )?;
                    self.runtime.memcpy_d2h_async(
                        &mut self.graph_io.h_out_topk_vals.as_mut_slice()[..n * 4],
                        self.graph_io.d_out_topk_vals.as_ptr(),
                        &self.stream,
                    )?;
                } else {
                    self.runtime.memcpy_d2h_async(
                        &mut self.graph_io.h_out_ids.as_mut_slice()[..lm_rows * 4],
                        self.graph_io.d_out_ids.as_ptr(),
                        &self.stream,
                    )?;
                    self.runtime.memcpy_d2h_async(
                        &mut self.graph_io.h_out_vals.as_mut_slice()[..lm_rows * 4],
                        self.graph_io.d_out_vals.as_ptr(),
                        &self.stream,
                    )?;
                }
            }

            // B=1..4 zero-bubble async `ctx_kv_graph` overlap: record D2H completion event first,
            // kick off DFlash-2 context-KV graph on GPU immediately, then wait ONLY on the D2H event
            // so GPU projects context KV in parallel with CPU TP argmax/verify.
            let kicked_async_ctx = if self.dflash2.is_some()
                && self.dflash2_capture_enabled
                && plan.is_pure_decode
                && !d_dflash_aux.is_null()
                && self.runtime.backend() == CudaBackend::RealCuda
            {
                self.graph_io.d2h_overlap_event.record(&self.stream)?;
                let hidden_size = self.meta.hidden_size;
                let embed_tokens_tp_ptr = match &self.embed_tokens {
                    MuseEmbedTable::Nvfp4 { w_packed, .. } => w_packed.as_ptr(),
                    MuseEmbedTable::Fp16(table) => unsafe {
                        (table.as_ptr() as *const u8)
                            .add(self.shard.vocab_offset * hidden_size * 2)
                            as *const c_void
                    },
                };
                let lm_head_tp_ptr = match &self.lm_head_tp {
                    MuseLinearWeight::Nvfp4(nv) => nv.repacked.as_ptr(),
                    MuseLinearWeight::Fp16 { weight, .. } => weight.as_ptr(),
                };
                let cublas_arc = Arc::clone(&self.cublas);
                let cublas = cublas_arc
                    .lock()
                    .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
                let num_d_slots = swa_slots.len().min(MUSE_MAX_DECODE_GRAPH_SEQS);
                let mut d_slots = [0u32; MUSE_MAX_DECODE_GRAPH_SEQS];
                for (dst, &s) in d_slots[..num_d_slots].iter_mut().zip(swa_slots.iter()) {
                    *dst = s as u32;
                }
                if let Some(ref mut drafter) = self.dflash2 {
                    let refs = SpecRuntimeRefs {
                        config: &self.config,
                        rank: self.rank as u32,
                        world_size: self.tp as u32,
                        device_id: self.device_id,
                        runtime: &self.runtime,
                        aot: &self.aot,
                        cublas: &cublas,
                        stream: &self.stream,
                        p2p_buffers: self.p2p_buffers.as_ref(),
                        nccl_comm: self.nccl_comm.as_ref(),
                        tp_sync: &self.tp_sync,
                        embed_tokens_tp: embed_tokens_tp_ptr,
                        vocab_start: self.shard.vocab_offset as u32,
                        vocab_end: self.shard.vocab_end as u32,
                        lm_head_tp: lm_head_tp_ptr,
                        lm_head_int8: None,
                        vocab_size: self.meta.vocab_size as u32,
                        arena: &mut self.arena,
                    };
                    drafter
                        .launch_ctx_kv_async(
                            &refs,
                            &d_slots[..num_d_slots],
                            &start_positions,
                            &row_offsets,
                            &seq_lens,
                            d_dflash_aux,
                        )
                        .unwrap_or(false)
                } else {
                    false
                }
            } else {
                false
            };

            if kicked_async_ctx {
                self.graph_io.d2h_overlap_event.synchronize()?;
            } else {
                self.stream.synchronize()?;
            }

            h_ids.clear();
            h_vals.clear();
            h_tk_ids.clear();
            h_tk_vals.clear();
            if use_topk {
                let n = lm_rows * extract_k;
                h_ids.resize(lm_rows, 0i32);
                h_vals.resize(lm_rows, 0.0f32);
                h_tk_ids.extend_from_slice(bytemuck::cast_slice::<u8, i32>(
                    &self.graph_io.h_out_topk_ids.as_slice()[..n * 4],
                ));
                h_tk_vals.extend_from_slice(bytemuck::cast_slice::<u8, f32>(
                    &self.graph_io.h_out_topk_vals.as_slice()[..n * 4],
                ));
            } else {
                h_ids.extend_from_slice(bytemuck::cast_slice::<u8, i32>(
                    &self.graph_io.h_out_ids.as_slice()[..lm_rows * 4],
                ));
                h_vals.extend_from_slice(bytemuck::cast_slice::<u8, f32>(
                    &self.graph_io.h_out_vals.as_slice()[..lm_rows * 4],
                ));
            }

            let step_elapsed_ms = self.graph_io.prepared_step_start.elapsed().as_secs_f64() * 1000.0;
            self.finalize_outputs(
                plan,
                &swa_slots,
                &row_offsets,
                &start_positions,
                lm_rows,
                true,
                use_topk,
                extract_k,
                &h_ids,
                &h_vals,
                &h_tk_ids,
                &h_tk_vals,
                &[],
                &[],
                d_dflash_aux,
                step_elapsed_ms,
            )
        })();

        self.graph_io.prepared_swa_slots = swa_slots;
        self.graph_io.prepared_row_offsets = row_offsets;
        self.graph_io.prepared_start_positions = start_positions;
        self.graph_io.prepared_seq_lens = seq_lens;
        self.graph_io.h_ids_buf = h_ids;
        self.graph_io.h_vals_buf = h_vals;
        self.graph_io.h_tk_ids_buf = h_tk_ids;
        self.graph_io.h_tk_vals_buf = h_tk_vals;
        res
    }
}
