//! Tiered Decode CUDA Graph capture & replay for `Qwen3.8-27B`:
//!
//! - **Drift D7**: Replaces 10 scattered per-step decode metadata H2D transfers with ONE coalesced
//!   pinned `crate::common::graph_io::VerMetaSlab` transfer + incremental delta-only
//!   `upload_block_table_row_delta` (`compute_block_table_upload_span`).
//! - **Drift D8**: Lifts Qwen3.8's legacy `4096` DCP1 CUDA Graph ceiling using
//!   `crate::common::graph_io::{select_decode_graph_ctx_tier, encode_tiered_decode_graph_bucket_key}`
//!   covering all 8 context tiers (`256 -> 1024 -> 4096 -> 16384 -> 65536 -> 131072 -> 262144 -> 1M`).

use super::config::{
    compute_q38_dcp_local_vis_len, compute_q38_dcp_slot, q38_logical_page_size, QWEN38_PAGE_SIZE,
    Q38_MAX_DECODE_GRAPH_SEQS, Q38_MAX_DECODE_GRAPH_TOKENS, Q38_STOCHASTIC_EXTRACT_K,
};
use super::forward::Qwen38FullGpuRunner;
use crate::common::graph_io::{
    encode_tiered_decode_graph_bucket_key, select_decode_graph_ctx_tier,
    upload_block_table_row_delta, VerMetaSlab,
};
use sm75_core::{ForwardOutput, GrammarMaskHook, Result, Sm75Error, StepPlan};
use sm75_cuda::{CudaRuntime, CudaStream, DeviceBuffer, PinnedBuffer};
use std::ffi::c_void;
use std::sync::Arc;

/// Unified view of GPU device pointers & step flags shared by eager prefill/decode and CUDA Graphs.
pub(crate) struct Q38StepView {
    pub(crate) total_tokens: usize,
    pub(crate) num_seqs: usize,
    pub(crate) max_seq_tokens: usize,
    pub(crate) table_width: usize,
    pub(crate) max_vis: i32,
    pub(crate) is_all_single_token: bool,
    pub(crate) is_spec_verify: bool,
    pub(crate) has_prefill: bool,
    pub(crate) in_cuda_graph: bool,
    pub(crate) compute_lm_head: bool,
    pub(crate) lm_head_all_rows: bool,
    pub(crate) use_topk_extract: bool,
    pub(crate) compute_lse: bool,
    pub(crate) extract_k: usize,
    pub(crate) d_token_ids: *const i32,
    /// Linear KV token positions (kept separate from `d_rope_positions`).
    #[allow(dead_code)]
    pub(crate) d_positions: *const i32,
    /// RoPE-only I32 positions (`(pos + mrope_position_delta).max(0)`); aliases `d_positions` on pure-text eager steps.
    pub(crate) d_rope_positions: *const i32,
    pub(crate) d_slot_mapping: *const i64,
    pub(crate) d_cu_seqlens: *const i32,
    pub(crate) d_state_indices: *const i32,
    pub(crate) d_prev_accepted_slots: *const i32,
    pub(crate) d_token_to_req: *const i32,
    pub(crate) d_token_vis_lens: *const i32,
    pub(crate) d_seq_lens_kv: *const i32,
    pub(crate) d_block_table: *const i32,
    pub(crate) d_dspark_aux: *mut c_void,
    pub(crate) d_mtp_hidden: *mut c_void,
    pub(crate) d_out_ids: *mut i32,
    pub(crate) d_out_vals: *mut f32,
    pub(crate) d_out_topk_ids: *mut i32,
    pub(crate) d_out_topk_vals: *mut f32,
    pub(crate) d_lse_max: *mut f32,
    pub(crate) d_lse_sum_exp: *mut f32,
    pub(crate) d_penalty_token_ids: *const i32,
    pub(crate) d_penalty_lens: *const i32,
    pub(crate) d_rep_penalties: *const f32,
    pub(crate) max_penalty_len: i32,
    pub(crate) d_mrope_pos_3d: *const i32,
    pub(crate) d_mrope_cos_sin: *const f32,
}

pub(crate) struct Q38EagerMeta<'a> {
    pub(crate) plan: &'a StepPlan,
    pub(crate) h_cu_seqlens: &'a [i32],
    pub(crate) h_state_indices: &'a [i32],
    pub(crate) h_prev_accepted_slots: &'a [i32],
    pub(crate) h_token_vis_lens: &'a [i32],
    #[allow(dead_code)]
    pub(crate) h_token_to_req: &'a [i32],
    pub(crate) h_mid_ckpt_rel_offsets: &'a [i32],
    pub(crate) h_mid_ckpt_slots: &'a [i32],
}

/// Fixed-address GPU & pinned-host IO buffers for tiered `FULL_DECODE_ONLY` CUDA Graphs
/// backed by `VerMetaSlab` (single coalesced H2D upload per decode step, Drift D7).
pub(crate) struct Q38DecodeGraphIO {
    #[allow(dead_code)]
    pub(crate) max_seq_slots: usize,
    pub(crate) max_blocks_per_seq: usize,
    /// Coalesced single-H2D GPU + pinned host slab replacing 10 scattered H2D copies (Drift D7).
    pub(crate) meta_slab: VerMetaSlab,
    pub(crate) d_block_table: DeviceBuffer,
    pub(crate) d_dspark_aux: DeviceBuffer,
    pub(crate) d_mtp_hidden: DeviceBuffer,
    pub(crate) d_out_ids: DeviceBuffer,
    pub(crate) d_out_vals: DeviceBuffer,
    pub(crate) d_out_topk_ids: DeviceBuffer,
    pub(crate) d_out_topk_vals: DeviceBuffer,
    pub(crate) h_block_table: PinnedBuffer,
    pub(crate) h_out_ids: PinnedBuffer,
    pub(crate) h_out_vals: PinnedBuffer,
    pub(crate) h_out_topk_ids: PinnedBuffer,
    pub(crate) h_out_topk_vals: PinnedBuffer,
    pub(crate) prepared_num_seqs: usize,
    pub(crate) prepared_total_tokens: usize,
    pub(crate) prepared_max_seq_tokens: usize,
    pub(crate) prepared_max_vis: i32,
    pub(crate) prepared_is_spec_verify: bool,
    pub(crate) prepared_all_greedy: bool,
    pub(crate) prepared_state_indices: Vec<usize>,
    pub(crate) prepared_row_offsets: Vec<usize>,
    pub(crate) prepared_start_positions: Vec<u32>,
    // Pre-allocated host readback buffers reused across `finish_decode_graph_outputs_impl` (0 alloc/step)
    pub(crate) h_ids_buf: Vec<i32>,
    pub(crate) h_vals_buf: Vec<f32>,
    pub(crate) h_tk_ids_buf: Vec<i32>,
    pub(crate) h_tk_vals_buf: Vec<f32>,
}

impl Q38DecodeGraphIO {
    pub(crate) fn allocate(
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        hidden_size: usize,
        max_seq_slots: usize,
        max_blocks_per_seq: usize,
        need_dspark_aux: bool,
        need_mtp_hidden: bool,
    ) -> Result<Self> {
        let meta_slab = VerMetaSlab::allocate(
            runtime,
            stream,
            Q38_MAX_DECODE_GRAPH_TOKENS,
            Q38_MAX_DECODE_GRAPH_SEQS,
        )?;
        let max_bt = max_blocks_per_seq.max(1);
        let d_block_table = runtime.alloc_device(max_seq_slots * max_bt * 4)?;
        let d_dspark_aux = if need_dspark_aux {
            runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * 5 * hidden_size * 2)?
        } else {
            runtime.alloc_device(16)?
        };
        let d_mtp_hidden = if need_mtp_hidden {
            runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * hidden_size * 2)?
        } else {
            runtime.alloc_device(16)?
        };
        let d_out_ids = runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * 4)?;
        let d_out_vals = runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * 4)?;
        let d_out_topk_ids =
            runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * Q38_STOCHASTIC_EXTRACT_K * 4)?;
        let d_out_topk_vals =
            runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * Q38_STOCHASTIC_EXTRACT_K * 4)?;

        let mut h_block_table = runtime.alloc_pinned(max_seq_slots * max_bt * 4)?;
        let bt_words: &mut [i32] = bytemuck::cast_slice_mut(h_block_table.as_mut_slice());
        bt_words.fill(-1i32);
        unsafe {
            runtime.memcpy_h2d_async(
                d_block_table.raw_mut_ptr(),
                h_block_table.as_slice(),
                stream,
            )?;
        }
        stream.synchronize()?;
        let h_out_ids = runtime.alloc_pinned(Q38_MAX_DECODE_GRAPH_TOKENS * 4)?;
        let h_out_vals = runtime.alloc_pinned(Q38_MAX_DECODE_GRAPH_TOKENS * 4)?;
        let h_out_topk_ids =
            runtime.alloc_pinned(Q38_MAX_DECODE_GRAPH_TOKENS * Q38_STOCHASTIC_EXTRACT_K * 4)?;
        let h_out_topk_vals =
            runtime.alloc_pinned(Q38_MAX_DECODE_GRAPH_TOKENS * Q38_STOCHASTIC_EXTRACT_K * 4)?;

        Ok(Self {
            max_seq_slots,
            max_blocks_per_seq: max_bt,
            meta_slab,
            d_block_table,
            d_dspark_aux,
            d_mtp_hidden,
            d_out_ids,
            d_out_vals,
            d_out_topk_ids,
            d_out_topk_vals,
            h_block_table,
            h_out_ids,
            h_out_vals,
            h_out_topk_ids,
            h_out_topk_vals,
            prepared_num_seqs: 0,
            prepared_total_tokens: 0,
            prepared_max_seq_tokens: 0,
            prepared_max_vis: 1,
            prepared_is_spec_verify: false,
            prepared_all_greedy: true,
            prepared_state_indices: Vec::with_capacity(Q38_MAX_DECODE_GRAPH_SEQS),
            prepared_row_offsets: Vec::with_capacity(Q38_MAX_DECODE_GRAPH_SEQS),
            prepared_start_positions: Vec::with_capacity(Q38_MAX_DECODE_GRAPH_SEQS),
            h_ids_buf: Vec::with_capacity(Q38_MAX_DECODE_GRAPH_TOKENS),
            h_vals_buf: Vec::with_capacity(Q38_MAX_DECODE_GRAPH_TOKENS),
            h_tk_ids_buf: Vec::with_capacity(
                Q38_MAX_DECODE_GRAPH_TOKENS * Q38_STOCHASTIC_EXTRACT_K,
            ),
            h_tk_vals_buf: Vec::with_capacity(
                Q38_MAX_DECODE_GRAPH_TOKENS * Q38_STOCHASTIC_EXTRACT_K,
            ),
        })
    }
}

impl Qwen38FullGpuRunner {
    pub(crate) fn warmup_for_cuda_graph_impl(&mut self) -> Result<()> {
        self.runtime.set_device(self.device_id)?;
        let cublas_arc = Arc::clone(&self.cublas);
        let cublas = cublas_arc
            .lock()
            .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
        cublas.set_stream(&self.stream)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Compute tiered Decode CUDA Graph bucket key via `common::graph_io` (Drift D8: supports
    /// 8 context tiers `256 -> 1K -> 4K -> 16K -> 64K -> 128K -> 262K -> 1M`, lifting Qwen3.8's
    /// legacy `4096` DCP1 ceiling!).
    pub(crate) fn decode_graph_bucket_key_impl(&self, plan: &StepPlan) -> Option<usize> {
        if !crate::context::cuda_graph_enabled_for_config(&self.config)
            || !plan.is_pure_decode
            || plan.sequences.is_empty()
        {
            return None;
        }
        if plan.vision.is_some()
            || plan.sequences.iter().any(|s| {
                s.sampling.logprobs
                    || s.ckpt_slot >= 0
                    || (s.sampling.repetition_penalty - 1.0).abs() > 1e-5
            })
        {
            return None;
        }
        let num_seqs = plan.sequences.len();
        if num_seqs > Q38_MAX_DECODE_GRAPH_SEQS || num_seqs > self.max_seq_slots {
            return None;
        }
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        if total_tokens == 0 || total_tokens > Q38_MAX_DECODE_GRAPH_TOKENS {
            return None;
        }
        if self.tp > 1 && !self.can_use_p2p(total_tokens, self.meta.hidden_size) {
            return None;
        }
        if self.dcp > 1 && !self.dcp_ws.as_ref().is_some_and(|w| w.peers_initialized) {
            return None;
        }
        if self
            .grammar_mask_hook
            .as_ref()
            .is_some_and(GrammarMaskHook::has_any_mask)
        {
            return None;
        }
        let mut max_global_vis = 1usize;
        let mut is_spec = false;
        for seq in &plan.sequences {
            let slen = seq.token_ids.len();
            if slen > self.max_spec_slots {
                return None;
            }
            if slen > 1 || !seq.draft_tokens.is_empty() {
                is_spec = true;
            }
            let needed_blocks = (seq.context_len as usize).div_ceil(QWEN38_PAGE_SIZE * self.dcp);
            if needed_blocks > self.graph_io.max_blocks_per_seq {
                return None;
            }
            max_global_vis = max_global_vis.max(seq.context_len as usize);
        }
        let dcp_max_vis = max_global_vis.div_ceil(self.dcp);
        let (ctx_tier, graph_sel_w) =
            select_decode_graph_ctx_tier(dcp_max_vis, self.max_decode_graph_ctx)?;
        let idx_bytes = total_tokens
            .saturating_mul((graph_sel_w as usize).saturating_add(1))
            .saturating_mul(4);
        if idx_bytes > self.decode_graph_idx_budget_bytes {
            return None;
        }
        let all_greedy = plan.sequences.iter().all(|s| {
            s.sampling.temperature <= 1e-5 && (s.sampling.repetition_penalty - 1.0).abs() <= 1e-5
        });
        Some(encode_tiered_decode_graph_bucket_key(
            total_tokens,
            num_seqs,
            is_spec,
            !all_greedy,
            ctx_tier,
        ))
    }

    /// Populate fixed-address `VerMetaSlab` (ONE coalesced H2D upload replacing 10 scattered H2D
    /// copies, Drift D7) + incremental delta `upload_block_table_row_delta` (0 B steady state).
    pub(crate) fn prepare_decode_graph_inputs_impl(&mut self, plan: &StepPlan) -> Result<()> {
        self.runtime.set_device(self.device_id)?;
        self.eager_pins.wait_ready()?;

        let num_seqs = plan.sequences.len();
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        let tw = self.graph_io.max_blocks_per_seq;

        let mut h_tok = [0i32; Q38_MAX_DECODE_GRAPH_TOKENS];
        let mut h_pos = [0i32; Q38_MAX_DECODE_GRAPH_TOKENS];
        let mut h_rope_pos = [0i32; Q38_MAX_DECODE_GRAPH_TOKENS];
        let mut h_sm = [0i64; Q38_MAX_DECODE_GRAPH_TOKENS];
        let mut h_cu = [0i32; Q38_MAX_DECODE_GRAPH_SEQS + 1];
        let mut h_st = [0i32; Q38_MAX_DECODE_GRAPH_SEQS];
        let mut h_prev = [0i32; Q38_MAX_DECODE_GRAPH_SEQS];
        let mut h_t2r = [0i32; Q38_MAX_DECODE_GRAPH_TOKENS];
        let mut h_vis = [0i32; Q38_MAX_DECODE_GRAPH_TOKENS];
        let mut h_seq_kv = [0i32; Q38_MAX_DECODE_GRAPH_SEQS];

        self.graph_io.prepared_state_indices.clear();
        self.graph_io.prepared_row_offsets.clear();
        self.graph_io.prepared_start_positions.clear();

        let mut tok_cursor = 0usize;
        h_cu[0] = 0i32;
        let mut max_global_vis = 1usize;
        let mut max_seq_tokens = 1usize;
        let mut is_spec = false;

        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let slot = if seq.gdn_state_slot >= 0 {
                (seq.gdn_state_slot as usize) % self.max_seq_slots
            } else {
                s_idx % self.max_seq_slots
            };
            let slen = seq.token_ids.len();
            let start_pos = seq.context_len.saturating_sub(slen as u32);
            if start_pos > 0 && self.ssd_restored_slots[slot] {
                self.ssd_restored_slots[slot] = false;
                self.clear_non_ckpt_slot_state(slot, seq.seq_id);
            } else if self.slot_owner[slot] != Some(seq.seq_id) || start_pos == 0 {
                self.reset_slot_state(slot, seq.seq_id)?;
            }
            if slen > 1 || !seq.draft_tokens.is_empty() {
                is_spec = true;
            }
            max_seq_tokens = max_seq_tokens.max(slen);
            self.graph_io.prepared_state_indices.push(slot);
            self.graph_io.prepared_row_offsets.push(tok_cursor);
            self.graph_io.prepared_start_positions.push(start_pos);

            h_st[s_idx] = slot as i32;
            h_prev[s_idx] = seq.prev_accepted_slot_idx as i32;
            h_seq_kv[s_idx] = seq.context_len as i32;
            for (j, &tok) in seq.token_ids.iter().enumerate() {
                let pos = (start_pos + j as u32) as i32;
                let g_slot = seq.slot_mapping.get(j).copied().unwrap_or_else(|| {
                    let u_pos = pos.max(0) as usize;
                    let blk = u_pos / QWEN38_PAGE_SIZE;
                    let off = u_pos % QWEN38_PAGE_SIZE;
                    match seq.block_table.get(blk).copied() {
                        Some(phys) if phys >= 0 => {
                            (phys as i64) * (QWEN38_PAGE_SIZE as i64) + (off as i64)
                        }
                        _ => pos as i64,
                    }
                });
                let dcp_slot =
                    compute_q38_dcp_slot(self.dcp, self.dcp_rank, &seq.block_table, pos, g_slot);
                let rope_pos = crate::rope_pos_with_delta(pos, seq.mrope_position_delta);
                h_tok[tok_cursor] = tok as i32;
                h_pos[tok_cursor] = pos;
                h_rope_pos[tok_cursor] = rope_pos;
                h_sm[tok_cursor] = dcp_slot;
                h_t2r[tok_cursor] = slot as i32;
                let local_vis = compute_q38_dcp_local_vis_len(pos, self.dcp, self.dcp_rank);
                h_vis[tok_cursor] = local_vis;
                tok_cursor += 1;
                max_global_vis = max_global_vis.max((pos + 1).max(1) as usize);
                if j == 0 {
                    self.seq_seen_tokens[slot].insert(tok);
                }
            }
            let needed_blocks = (seq.context_len as usize)
                .div_ceil(q38_logical_page_size(self.dcp))
                .min(tw);
            let fill_n = seq.block_table.len().min(needed_blocks);
            unsafe {
                upload_block_table_row_delta(
                    &self.runtime,
                    &self.stream,
                    &self.graph_io.d_block_table,
                    &mut self.graph_io.h_block_table,
                    &mut self.slot_uploaded_bt_len,
                    slot,
                    tw,
                    &seq.block_table[..fill_n],
                )?;
            }
            h_cu[s_idx + 1] = tok_cursor as i32;
        }

        let all_greedy = plan.sequences.iter().all(|s| {
            s.sampling.temperature <= 1e-5 && (s.sampling.repetition_penalty - 1.0).abs() <= 1e-5
        });
        let dcp_max_vis = max_global_vis.div_ceil(self.dcp);
        let (_, graph_sel_w) =
            select_decode_graph_ctx_tier(dcp_max_vis, self.max_decode_graph_ctx).ok_or_else(
                || {
                    Sm75Error::InvalidConfig(format!(
                        "decode graph dcp_max_vis={dcp_max_vis} exceeds max_decode_graph_ctx={}",
                        self.max_decode_graph_ctx
                    ))
                },
            )?;

        self.graph_io.prepared_num_seqs = num_seqs;
        self.graph_io.prepared_total_tokens = total_tokens;
        self.graph_io.prepared_max_seq_tokens = max_seq_tokens;
        self.graph_io.prepared_max_vis = graph_sel_w;
        self.graph_io.prepared_is_spec_verify = is_spec;
        self.graph_io.prepared_all_greedy = all_greedy;

        // Drift D7: Write all 10 decode metadata arrays into `VerMetaSlab` and enqueue ONE H2D copy!
        let layout = self.graph_io.meta_slab.layout;
        self.graph_io
            .meta_slab
            .write_host_slice(layout.off_token_ids, &h_tok[..total_tokens]);
        self.graph_io
            .meta_slab
            .write_host_slice(layout.off_positions, &h_pos[..total_tokens]);
        self.graph_io
            .meta_slab
            .write_host_slice(layout.off_rope_positions, &h_rope_pos[..total_tokens]);
        self.graph_io
            .meta_slab
            .write_host_slice(layout.off_slot_mapping, &h_sm[..total_tokens]);
        self.graph_io
            .meta_slab
            .write_host_slice(layout.off_cu_seqlens, &h_cu[..num_seqs + 1]);
        self.graph_io
            .meta_slab
            .write_host_slice(layout.off_state_indices, &h_st[..num_seqs]);
        self.graph_io
            .meta_slab
            .write_host_slice(layout.off_prev_accepted_slots, &h_prev[..num_seqs]);
        self.graph_io
            .meta_slab
            .write_host_slice(layout.off_token_to_req, &h_t2r[..total_tokens]);
        self.graph_io
            .meta_slab
            .write_host_slice(layout.off_token_vis_lens, &h_vis[..total_tokens]);
        self.graph_io
            .meta_slab
            .write_host_slice(layout.off_seq_lens_kv, &h_seq_kv[..num_seqs]);

        unsafe {
            self.graph_io
                .meta_slab
                .upload_async(&self.runtime, &self.stream, false)?;
        }
        Ok(())
    }

    pub(crate) fn run_decode_graph_body_impl(&mut self, _plan: &StepPlan) -> Result<()> {
        self.arena.reset();
        let cublas_arc = Arc::clone(&self.cublas);
        let cublas = cublas_arc
            .lock()
            .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;

        let layout = self.graph_io.meta_slab.layout;
        let view = unsafe {
            Q38StepView {
                total_tokens: self.graph_io.prepared_total_tokens,
                num_seqs: self.graph_io.prepared_num_seqs,
                max_seq_tokens: self.graph_io.prepared_max_seq_tokens,
                table_width: self.graph_io.max_blocks_per_seq,
                max_vis: self.graph_io.prepared_max_vis,
                is_all_single_token: self.graph_io.prepared_max_seq_tokens == 1,
                is_spec_verify: self.graph_io.prepared_is_spec_verify,
                has_prefill: false,
                in_cuda_graph: true,
                compute_lm_head: true,
                lm_head_all_rows: true,
                use_topk_extract: !self.graph_io.prepared_all_greedy,
                compute_lse: false,
                extract_k: Q38_STOCHASTIC_EXTRACT_K,
                d_token_ids: self.graph_io.meta_slab.d_ptr::<i32>(layout.off_token_ids),
                d_positions: self.graph_io.meta_slab.d_ptr::<i32>(layout.off_positions),
                d_rope_positions: self
                    .graph_io
                    .meta_slab
                    .d_ptr::<i32>(layout.off_rope_positions),
                d_slot_mapping: self
                    .graph_io
                    .meta_slab
                    .d_ptr::<i64>(layout.off_slot_mapping),
                d_cu_seqlens: self.graph_io.meta_slab.d_ptr::<i32>(layout.off_cu_seqlens),
                d_state_indices: self
                    .graph_io
                    .meta_slab
                    .d_ptr::<i32>(layout.off_state_indices),
                d_prev_accepted_slots: self
                    .graph_io
                    .meta_slab
                    .d_ptr::<i32>(layout.off_prev_accepted_slots),
                d_token_to_req: self
                    .graph_io
                    .meta_slab
                    .d_ptr::<i32>(layout.off_token_to_req),
                d_token_vis_lens: self
                    .graph_io
                    .meta_slab
                    .d_ptr::<i32>(layout.off_token_vis_lens),
                d_seq_lens_kv: self
                    .graph_io
                    .meta_slab
                    .d_ptr::<i32>(layout.off_seq_lens_kv),
                d_block_table: self.graph_io.d_block_table.as_ptr() as *const i32,
                d_dspark_aux: if self.spec_drafter.needs_dspark_aux() {
                    self.graph_io.d_dspark_aux.raw_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                d_mtp_hidden: if self.spec_drafter.needs_mtp_hidden() {
                    self.graph_io.d_mtp_hidden.raw_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                d_out_ids: self.graph_io.d_out_ids.raw_mut_ptr() as *mut i32,
                d_out_vals: self.graph_io.d_out_vals.raw_mut_ptr() as *mut f32,
                d_out_topk_ids: self.graph_io.d_out_topk_ids.raw_mut_ptr() as *mut i32,
                d_out_topk_vals: self.graph_io.d_out_topk_vals.raw_mut_ptr() as *mut f32,
                d_lse_max: std::ptr::null_mut(),
                d_lse_sum_exp: std::ptr::null_mut(),
                d_penalty_token_ids: std::ptr::null(),
                d_penalty_lens: std::ptr::null(),
                d_rep_penalties: std::ptr::null(),
                max_penalty_len: 0,
                d_mrope_pos_3d: std::ptr::null(),
                d_mrope_cos_sin: std::ptr::null(),
            }
        };
        unsafe { self.run_transformer_gpu(&cublas, &view, None) }
    }

    pub(crate) fn finish_decode_graph_outputs_impl(
        &mut self,
        plan: &StepPlan,
    ) -> Result<ForwardOutput> {
        let lm_rows = self.graph_io.prepared_total_tokens;
        let use_topk = !self.graph_io.prepared_all_greedy;
        let extract_k = Q38_STOCHASTIC_EXTRACT_K;

        unsafe {
            if use_topk {
                self.runtime.memcpy_d2h_async(
                    &mut self.graph_io.h_out_topk_ids.as_mut_slice()[..lm_rows * extract_k * 4],
                    self.graph_io.d_out_topk_ids.as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    &mut self.graph_io.h_out_topk_vals.as_mut_slice()[..lm_rows * extract_k * 4],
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
        self.stream.synchronize()?;

        let mut h_ids = std::mem::take(&mut self.graph_io.h_ids_buf);
        let mut h_vals = std::mem::take(&mut self.graph_io.h_vals_buf);
        let mut h_tk_ids = std::mem::take(&mut self.graph_io.h_tk_ids_buf);
        let mut h_tk_vals = std::mem::take(&mut self.graph_io.h_tk_vals_buf);
        h_ids.clear();
        h_vals.clear();
        h_tk_ids.clear();
        h_tk_vals.clear();

        if use_topk {
            h_ids.resize(lm_rows, 0i32);
            h_vals.resize(lm_rows, 0.0f32);
            h_tk_ids.extend_from_slice(bytemuck::cast_slice::<u8, i32>(
                &self.graph_io.h_out_topk_ids.as_slice()[..lm_rows * extract_k * 4],
            ));
            h_tk_vals.extend_from_slice(bytemuck::cast_slice::<u8, f32>(
                &self.graph_io.h_out_topk_vals.as_slice()[..lm_rows * extract_k * 4],
            ));
        } else {
            h_ids.extend_from_slice(bytemuck::cast_slice::<u8, i32>(
                &self.graph_io.h_out_ids.as_slice()[..lm_rows * 4],
            ));
            h_vals.extend_from_slice(bytemuck::cast_slice::<u8, f32>(
                &self.graph_io.h_out_vals.as_slice()[..lm_rows * 4],
            ));
        }

        let state_indices = std::mem::take(&mut self.graph_io.prepared_state_indices);
        let row_offsets = std::mem::take(&mut self.graph_io.prepared_row_offsets);
        let start_positions = std::mem::take(&mut self.graph_io.prepared_start_positions);
        let d_aux = if self.spec_drafter.needs_dspark_aux() {
            self.graph_io.d_dspark_aux.as_ptr()
        } else {
            std::ptr::null()
        };
        let d_mtp = if self.spec_drafter.needs_mtp_hidden() {
            self.graph_io.d_mtp_hidden.as_ptr()
        } else {
            std::ptr::null()
        };

        let res = self.finalize_and_propose(
            plan,
            &state_indices,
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
            d_aux,
            d_mtp,
        );
        self.graph_io.h_ids_buf = h_ids;
        self.graph_io.h_vals_buf = h_vals;
        self.graph_io.h_tk_ids_buf = h_tk_ids;
        self.graph_io.h_tk_vals_buf = h_tk_vals;
        self.graph_io.prepared_state_indices = state_indices;
        self.graph_io.prepared_row_offsets = row_offsets;
        self.graph_io.prepared_start_positions = start_positions;
        res
    }
}
