//! Qwen4 `FULL_DECODE_ONLY` & Zero-Bubble Split-Verify (`L0 / L1..39`) CUDA Graph IO,
//! bucket selection, coalesced `VerMetaSlab` H2D upload, incremental block-table delta tracking,
//! and async DFlash2 context-KV overlap.

use super::config::{
    compute_q4_dcp_slot, q4_logical_page_size, StepView, TransformerStage,
    GPU_STOCHASTIC_EXTRACT_K, MAX_DECODE_GRAPH_SEQS, MAX_DECODE_GRAPH_TOKENS, MAX_GPU_PENALTY_LEN,
    QWEN4_HC_COUNT, QWEN4_HC_HIDDEN, QWEN4_HIDDEN_SIZE, QWEN4_QSA_COMPRESS_RATIO,
    QWEN4_QSA_OUTPUT_WIDTH, QWEN4_QSA_PAGE_SIZE,
};
use super::forward::Qwen4FullGpuRunner;
use super::weights::AttentionBlockWeights;
use crate::common::graph_io::{
    compute_block_table_upload_span, encode_decode_graph_bucket_key, VerMetaSlabOffsets,
};
use crate::spec::{Qwen4SpecDrafterGpu, SpecRuntimeRefs};
use sm75_core::{ForwardOutput, GrammarMaskHook, Result, Sm75Error, StepPlan};
use sm75_cuda::{CudaBackend, CudaRuntime, CudaStream, DeviceBuffer, PinnedBuffer, ThreadLocalCudaGraph};
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

/// Persistent fixed-address GPU & host-pinned IO workspace backing `FULL_DECODE_ONLY` and
/// Split-Verify L0/L1 CUDA Graphs (allocated ONCE outside `StaticArena` so every graph capture/replay
/// sees constant pointers and uploads all decode metadata in 1 single `h_ver_meta_slab` H2D!).
pub(super) struct DecodeGraphIO {
    pub(super) max_seq_slots: usize,
    pub(super) max_blocks_per_seq: usize,
    pub(super) meta_layout: VerMetaSlabOffsets,
    // Single contiguous metadata slab (replaces 13 scattered metadata DeviceBuffers & H2Ds!)
    pub(super) d_ver_meta_slab: DeviceBuffer,
    pub(super) h_ver_meta_slab: PinnedBuffer,
    // Separate delta-only block table + PLE + rep penalty token list
    pub(super) d_block_table: DeviceBuffer,         // I32 [max_seq_slots * max_blocks_per_seq]
    pub(super) d_ple_emb: DeviceBuffer,             // FP16 [MAX_DECODE_GRAPH_TOKENS * 2048]
    pub(super) d_penalty_token_ids: DeviceBuffer,   // I32 [MAX_DECODE_GRAPH_TOKENS * MAX_GPU_PENALTY_LEN]
    // Fixed-address GPU outputs + speculative auxiliary hidden states
    pub(super) d_out_ids: DeviceBuffer,          // I32 [MAX_DECODE_GRAPH_TOKENS]
    pub(super) d_out_vals: DeviceBuffer,         // F32 [MAX_DECODE_GRAPH_TOKENS]
    pub(super) d_out_topk_ids: DeviceBuffer,     // I32 [MAX_DECODE_GRAPH_TOKENS * GPU_STOCHASTIC_EXTRACT_K]
    pub(super) d_out_topk_vals: DeviceBuffer,    // F32 [MAX_DECODE_GRAPH_TOKENS * GPU_STOCHASTIC_EXTRACT_K]
    pub(super) d_dflash_aux: DeviceBuffer,       // FP16 [MAX_DECODE_GRAPH_TOKENS * 5 * 2048] (or 16B)
    pub(super) d_mtp_multi_hidden: DeviceBuffer, // FP16 [MAX_DECODE_GRAPH_TOKENS * 8192] (or 16B)
    // Fixed-address Split-Verify L0 -> L1..39 handoff buffers (100% CUDA Graph safe!)
    pub(super) d_split_hc_streams: DeviceBuffer,    // FP16 [MAX_DECODE_GRAPH_TOKENS * 8192]
    pub(super) d_split_inj_logits: DeviceBuffer,    // FP16 [MAX_DECODE_GRAPH_TOKENS * 4]
    pub(super) d_split_local_mlp_out: DeviceBuffer, // FP16 [MAX_DECODE_GRAPH_TOKENS * 2048]
    // Page-locked host staging buffers for zero-stall async H2D & D2H
    pub(super) h_block_table: PinnedBuffer,
    pub(super) h_ple_emb: PinnedBuffer,
    pub(super) h_penalty_token_ids: PinnedBuffer,
    pub(super) h_out_ids: PinnedBuffer,
    pub(super) h_out_vals: PinnedBuffer,
    pub(super) h_out_topk_ids: PinnedBuffer,
    pub(super) h_out_topk_vals: PinnedBuffer,
    // Prepared metadata cached between `prepare_decode_graph_inputs` and `finish_decode_graph_outputs`
    pub(super) prepared_total_tokens: usize,
    pub(super) prepared_num_seqs: usize,
    pub(super) prepared_max_seq_tokens: usize,
    pub(super) prepared_max_vis: i32,
    pub(super) prepared_uniform_seq_len: bool,
    pub(super) prepared_is_spec_verify: bool,
    pub(super) prepared_all_greedy: bool,
    pub(super) prepared_state_indices: Vec<usize>,
    pub(super) prepared_row_offsets: Vec<usize>,
    pub(super) prepared_start_positions: Vec<u32>,
    pub(super) prepared_seq_lens: Vec<usize>,
    // Pre-allocated host readback buffers reused across `finish_decode_graph_outputs_inner` (0 alloc/step)
    pub(super) finish_ids_buf: Vec<i32>,
    pub(super) finish_vals_buf: Vec<f32>,
}

impl DecodeGraphIO {
    pub(super) fn allocate(
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        max_seq_slots: usize,
        max_blocks_per_seq: usize,
        need_dflash_aux: bool,
        need_mtp_hidden: bool,
    ) -> Result<Self> {
        let slots = max_seq_slots.max(1);
        let mb = max_blocks_per_seq.max(128);
        let meta_layout = VerMetaSlabOffsets::compute_for(MAX_DECODE_GRAPH_TOKENS, MAX_DECODE_GRAPH_SEQS);
        let t_i32 = MAX_DECODE_GRAPH_TOKENS * 4;
        let bt_bytes = slots * mb * 4;
        let ple_bytes = MAX_DECODE_GRAPH_TOKENS * QWEN4_HIDDEN_SIZE * 2;
        let pen_ids_bytes = MAX_DECODE_GRAPH_TOKENS * MAX_GPU_PENALTY_LEN * 4;
        let topk_i32 = MAX_DECODE_GRAPH_TOKENS * GPU_STOCHASTIC_EXTRACT_K * 4;
        let dflash_bytes = if need_dflash_aux {
            MAX_DECODE_GRAPH_TOKENS * 5 * QWEN4_HIDDEN_SIZE * 2
        } else {
            16
        };
        let mtp_bytes = if need_mtp_hidden {
            MAX_DECODE_GRAPH_TOKENS * QWEN4_HC_HIDDEN * 2
        } else {
            16
        };
        let split_hc_bytes = MAX_DECODE_GRAPH_TOKENS * QWEN4_HC_HIDDEN * 2;
        let split_inj_bytes = MAX_DECODE_GRAPH_TOKENS * QWEN4_HC_COUNT * 2;
        let split_mlp_bytes = MAX_DECODE_GRAPH_TOKENS * QWEN4_HIDDEN_SIZE * 2;

        let d_block_table = runtime.alloc_device(bt_bytes)?;
        let mut h_block_table = PinnedBuffer::new(Arc::clone(runtime), bt_bytes)?;
        // Pre-fill block table with `-1` (`0xFF` bytes) so unused trailing entries are invalid.
        h_block_table.as_mut_slice().fill(0xFF);
        unsafe {
            runtime.memcpy_h2d_async(
                d_block_table.raw_mut_ptr(),
                h_block_table.as_slice(),
                stream,
            )?;
        }
        stream.synchronize()?;

        Ok(Self {
            max_seq_slots: slots,
            max_blocks_per_seq: mb,
            meta_layout,
            d_ver_meta_slab: runtime.alloc_device(meta_layout.total_bytes)?,
            h_ver_meta_slab: PinnedBuffer::new(Arc::clone(runtime), meta_layout.total_bytes)?,
            d_block_table,
            d_ple_emb: runtime.alloc_device(ple_bytes)?,
            d_penalty_token_ids: runtime.alloc_device(pen_ids_bytes)?,
            d_out_ids: runtime.alloc_device(t_i32)?,
            d_out_vals: runtime.alloc_device(t_i32)?,
            d_out_topk_ids: runtime.alloc_device(topk_i32)?,
            d_out_topk_vals: runtime.alloc_device(topk_i32)?,
            d_dflash_aux: runtime.alloc_device(dflash_bytes)?,
            d_mtp_multi_hidden: runtime.alloc_device(mtp_bytes)?,
            d_split_hc_streams: runtime.alloc_device(split_hc_bytes)?,
            d_split_inj_logits: runtime.alloc_device(split_inj_bytes)?,
            d_split_local_mlp_out: runtime.alloc_device(split_mlp_bytes)?,
            h_block_table,
            h_ple_emb: PinnedBuffer::new(Arc::clone(runtime), ple_bytes)?,
            h_penalty_token_ids: PinnedBuffer::new(Arc::clone(runtime), pen_ids_bytes)?,
            h_out_ids: PinnedBuffer::new(Arc::clone(runtime), t_i32)?,
            h_out_vals: PinnedBuffer::new(Arc::clone(runtime), t_i32)?,
            h_out_topk_ids: PinnedBuffer::new(Arc::clone(runtime), topk_i32)?,
            h_out_topk_vals: PinnedBuffer::new(Arc::clone(runtime), topk_i32)?,
            prepared_total_tokens: 0,
            prepared_num_seqs: 0,
            prepared_max_seq_tokens: 0,
            prepared_max_vis: 1,
            prepared_uniform_seq_len: true,
            prepared_is_spec_verify: false,
            prepared_all_greedy: true,
            prepared_state_indices: Vec::with_capacity(MAX_DECODE_GRAPH_SEQS),
            prepared_row_offsets: Vec::with_capacity(MAX_DECODE_GRAPH_SEQS),
            prepared_start_positions: Vec::with_capacity(MAX_DECODE_GRAPH_SEQS),
            prepared_seq_lens: Vec::with_capacity(MAX_DECODE_GRAPH_SEQS),
            finish_ids_buf: Vec::with_capacity(MAX_DECODE_GRAPH_TOKENS * GPU_STOCHASTIC_EXTRACT_K),
            finish_vals_buf: Vec::with_capacity(MAX_DECODE_GRAPH_TOKENS * GPU_STOCHASTIC_EXTRACT_K),
        })
    }

    #[inline]
    pub(super) unsafe fn d_slab_ptr<T>(&self, byte_off: usize) -> *const T {
        (self.d_ver_meta_slab.as_ptr() as *const u8).add(byte_off) as *const T
    }
}



impl Qwen4FullGpuRunner {
    /// Build fixed-address `StepView` referencing `DecodeGraphIO::d_ver_meta_slab` offsets.
    pub(super) fn build_decode_graph_step_view(&self) -> StepView {
        let layout = self.graph_io.meta_layout;
        let dcp_sm_ptr = unsafe {
            if self.dcp > 1 {
                self.graph_io.d_slab_ptr::<i64>(layout.off_dcp_slot_mapping)
            } else {
                self.graph_io.d_slab_ptr::<i64>(layout.off_slot_mapping)
            }
        };
        let d_ple_ptr = if self.ple_weights.is_some() && self.ple_table.is_some() {
            self.graph_io.d_ple_emb.as_ptr()
        } else {
            std::ptr::null()
        };
        let d_dflash_aux = if self.spec_drafter.needs_dflash_aux() {
            self.graph_io.d_dflash_aux.raw_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        let d_mtp_multi = if self.spec_drafter.needs_mtp_multi_hidden() {
            self.graph_io.d_mtp_multi_hidden.raw_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        unsafe {
            StepView {
                total_tokens: self.graph_io.prepared_total_tokens,
                num_seqs: self.graph_io.prepared_num_seqs,
                max_seq_tokens: self.graph_io.prepared_max_seq_tokens,
                table_width: self.graph_io.max_blocks_per_seq,
                max_vis: self.graph_io.prepared_max_vis,
                sel_width: QWEN4_QSA_OUTPUT_WIDTH as i32,
                uniform_seq_len: self.graph_io.prepared_uniform_seq_len,
                is_all_single_token: self.graph_io.prepared_max_seq_tokens == 1,
                is_spec_verify: self.graph_io.prepared_is_spec_verify,
                has_prefill: false,
                in_cuda_graph: true,
                use_hc_sp: false,
                compute_lm_head: true,
                lm_head_all_rows: true,
                use_topk_extract: !self.graph_io.prepared_all_greedy,
                compute_lse: false,
                extract_k: GPU_STOCHASTIC_EXTRACT_K,
                d_token_ids: self.graph_io.d_slab_ptr::<i32>(layout.off_token_ids),
                d_positions: self.graph_io.d_slab_ptr::<i32>(layout.off_positions),
                d_positions_i64: self.graph_io.d_slab_ptr::<i64>(layout.off_positions_i64),
                d_rope_positions: self.graph_io.d_slab_ptr::<i32>(layout.off_rope_positions),
                d_rope_positions_i64: self
                    .graph_io
                    .d_slab_ptr::<i64>(layout.off_rope_positions_i64),
                d_slot_mapping: self.graph_io.d_slab_ptr::<i64>(layout.off_slot_mapping),
                d_dcp_slot_mapping: dcp_sm_ptr,
                d_cu_seqlens: self.graph_io.d_slab_ptr::<i32>(layout.off_cu_seqlens),
                d_state_indices: self.graph_io.d_slab_ptr::<i32>(layout.off_state_indices),
                d_prev_accepted_slots: self
                    .graph_io
                    .d_slab_ptr::<i32>(layout.off_prev_accepted_slots),
                d_token_to_req: self.graph_io.d_slab_ptr::<i32>(layout.off_token_to_req),
                d_token_vis_lens: self.graph_io.d_slab_ptr::<i32>(layout.off_token_vis_lens),
                d_visible_blocks: self.graph_io.d_slab_ptr::<i32>(layout.off_visible_blocks),
                d_block_table: self.graph_io.d_block_table.as_ptr() as *const i32,
                d_ple_emb: d_ple_ptr,
                d_dflash_aux,
                d_mtp_multi_hidden: d_mtp_multi,
                d_out_ids: self.graph_io.d_out_ids.raw_mut_ptr() as *mut i32,
                d_out_vals: self.graph_io.d_out_vals.raw_mut_ptr() as *mut f32,
                d_out_topk_ids: self.graph_io.d_out_topk_ids.raw_mut_ptr() as *mut i32,
                d_out_topk_vals: self.graph_io.d_out_topk_vals.raw_mut_ptr() as *mut f32,
                d_lse_max: std::ptr::null_mut(),
                d_lse_sum_exp: std::ptr::null_mut(),
                d_penalty_token_ids: self.graph_io.d_penalty_token_ids.as_ptr() as *const i32,
                d_penalty_lens: self.graph_io.d_slab_ptr::<i32>(layout.off_penalty_lens),
                d_rep_penalties: self.graph_io.d_slab_ptr::<f32>(layout.off_rep_penalties),
                max_penalty_len: MAX_GPU_PENALTY_LEN as i32,
                d_mrope_pos_3d: std::ptr::null(),
                d_mrope_cos_sin: std::ptr::null(),
            }
        }
    }

    /// Execute one decode-graph stage (`Full`, `EmbedAndLayer0`, or `Layers1ToEnd`) on `self.stream`.
    pub(super) fn run_decode_graph_body_stage(&mut self, stage: TransformerStage) -> Result<()> {
        self.arena.reset();
        let cublas_arc = Arc::clone(&self.cublas);
        let cublas = cublas_arc.lock().map_err(|_| {
            Sm75Error::Internal("CublasHandle mutex poisoned inside decode graph".to_string())
        })?;
        let view = self.build_decode_graph_step_view();
        unsafe { self.run_transformer_gpu_stage(&cublas, &view, None, stage) }
    }

    /// Evaluate base decode-graph eligibility (`Some(bucket_key)` when 100% pure-GPU graph-safe).
    pub(super) fn compute_base_decode_graph_bucket_key(&self, plan: &StepPlan) -> Option<usize> {
        if !crate::context::cuda_graph_enabled_for_config(&self.config)
            || !plan.is_pure_decode
            || plan.sequences.is_empty()
        {
            return None;
        }
        // Force Eager path whenever multimodal vision inputs, Pool3 checkpoint export/restore,
        // per-expert FP16 MoE fallback, grammar bitmasks, or OpenAI `logprobs` are active.
        if plan.vision.is_some()
            || self.has_moe_fp16_fallback
            || plan.sequences.iter().any(|s| s.ckpt_slot >= 0)
            || self
                .grammar_mask_hook
                .as_ref()
                .is_some_and(GrammarMaskHook::has_any_mask)
        {
            return None;
        }
        if plan.sequences.iter().any(|s| s.sampling.logprobs) {
            return None;
        }
        let is_real_req = plan.sequences.iter().any(|s| s.seq_id != 0);
        if is_real_req {
            if let Some(ref prof) = self.profiler {
                if prof.disable_graph || !prof.eager_decode_done {
                    return None;
                }
            }
        }
        let num_seqs = plan.sequences.len();
        if num_seqs > MAX_DECODE_GRAPH_SEQS || num_seqs > self.max_seq_slots {
            return None;
        }
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        if total_tokens == 0 || total_tokens > MAX_DECODE_GRAPH_TOKENS {
            return None;
        }
        if self.tp > 1 && !self.can_use_p2p(total_tokens, QWEN4_HIDDEN_SIZE) {
            return None;
        }
        if self.dcp > 1 && !self.dcp_ws.as_ref().is_some_and(|w| w.peers_initialized) {
            return None;
        }

        let mut max_vis = 1i32;
        let mut max_needed_dcp_blocks = 0usize;
        let mut is_spec_verify = false;
        let first_len = plan.sequences[0].token_ids.len();
        let mut uniform_len = true;

        for seq in &plan.sequences {
            let slen = seq.token_ids.len();
            if slen != first_len {
                uniform_len = false;
            }
            if slen > 1 || !seq.draft_tokens.is_empty() {
                is_spec_verify = true;
            }
            if slen > self.max_spec_slots {
                return None;
            }
            let needed_dcp_blocks =
                (seq.context_len as usize).div_ceil(QWEN4_QSA_PAGE_SIZE * self.dcp);
            max_needed_dcp_blocks = max_needed_dcp_blocks.max(needed_dcp_blocks);
            max_vis = max_vis.max(seq.context_len as i32);
        }

        if max_needed_dcp_blocks > self.graph_io.max_blocks_per_seq {
            return None;
        }
        if num_seqs > 1 && !uniform_len {
            return None;
        }
        if max_vis > QWEN4_QSA_OUTPUT_WIDTH as i32
            && self.layers.iter().any(|l| {
                matches!(
                    l.attn,
                    AttentionBlockWeights::Qsa { ref w, .. } if w.indexer.is_none()
                )
            })
        {
            return None;
        }

        let all_greedy = plan.sequences.iter().all(|s| {
            s.sampling.temperature <= 1e-5 && (s.sampling.repetition_penalty - 1.0).abs() <= 1e-5
        });

        Some(encode_decode_graph_bucket_key(
            total_tokens,
            num_seqs,
            is_spec_verify,
            !all_greedy,
        ))
    }

    /// True when Split-Verify L0 / L1..39 dual CUDA Graph with PLE overlap should handle `plan`.
    pub(super) fn should_use_split_verify_graph(&self, plan: &StepPlan) -> Option<usize> {
        if !self.split_verify_enabled
            || !self.config.enable_cuda_graph
            || self.runtime.backend() != CudaBackend::RealCuda
            || self.ple_weights.is_none()
            || self.ple_table.is_none()
        {
            return None;
        }
        let key = self.compute_base_decode_graph_bucket_key(plan)?;
        if self.verify_split_failed.contains(&key) {
            return None;
        }
        Some(key)
    }

    /// Pack all 11/13 decode metadata arrays into single pinned `h_ver_meta_slab` -> **1 async H2D**,
    /// plus delta-only `d_block_table` H2D. When `defer_ple == true` (Split-Verify), PLE lookup and
    /// `copy_stream` H2D are overlapped behind GPU Graph L0 instead of running serially before L0!
    pub(super) fn prepare_decode_graph_inputs_inner(&mut self, plan: &StepPlan, defer_ple: bool) -> Result<()> {
        self.runtime.set_device(self.device_id)?;
        self.eager_pins.wait_ready()?;
        if let Some(ref mut ring) = self.fp8_half_ring {
            ring.prepare_slot0_for_graph(&self.stream)?;
        }

        let num_seqs = plan.sequences.len();
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        let max_blocks = self.graph_io.max_blocks_per_seq;
        let first_len = plan.sequences[0].token_ids.len();
        let mut uniform_seq_len = true;

        let mut max_vis = 1i32;
        let mut max_seq_tokens = 1usize;
        let mut is_spec_verify = false;
        let all_greedy = plan.sequences.iter().all(|s| {
            s.sampling.temperature <= 1e-5 && (s.sampling.repetition_penalty - 1.0).abs() <= 1e-5
        });
        let has_rep_penalty = plan
            .sequences
            .iter()
            .any(|s| (s.sampling.repetition_penalty - 1.0).abs() > 1e-5);

        self.graph_io.prepared_state_indices.clear();
        self.graph_io.prepared_row_offsets.clear();
        self.graph_io.prepared_start_positions.clear();
        self.graph_io.prepared_seq_lens.clear();

        // First handle any fresh sequence slot resets cleanly OUTSIDE CUDA Graph capture.
        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let slot = if seq.gdn_state_slot >= 0 {
                (seq.gdn_state_slot as usize) % self.max_seq_slots
            } else {
                s_idx % self.max_seq_slots
            };
            let seq_len = seq.token_ids.len();
            if seq_len != first_len {
                uniform_seq_len = false;
            }
            let start_pos = seq.context_len.saturating_sub(seq_len as u32);
            if self.slot_owner[slot] != Some(seq.seq_id) || start_pos == 0 {
                if start_pos > 0 && self.ssd_restored_slots[slot] {
                    self.ssd_restored_slots[slot] = false;
                    self.clear_non_ckpt_slot_state(slot, seq.seq_id)?;
                } else {
                    self.reset_slot_state(slot, seq.seq_id)?;
                }
            }
            self.graph_io.prepared_state_indices.push(slot);
            self.graph_io.prepared_start_positions.push(start_pos);
            self.graph_io.prepared_seq_lens.push(seq_len);
            max_seq_tokens = max_seq_tokens.max(seq_len);
            if seq_len > 1 || !seq.draft_tokens.is_empty() {
                is_spec_verify = true;
            }
            max_vis = max_vis.max(seq.context_len as i32);
        }

        let is_prof = self.profiler.is_some();
        let t_ple_start = if is_prof && !defer_ple {
            Some(Instant::now())
        } else {
            None
        };
        if !defer_ple && self.ple_weights.is_some() && self.ple_table.is_some() {
            self.gather_and_broadcast_ple(plan)?;
        }
        let ple_ms = t_ple_start
            .map(|t| t.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);

        let t_h2d_start = if is_prof {
            Some(Instant::now())
        } else {
            None
        };

        // Pack all 11 (greedy) or 13 (stochastic) metadata arrays into ONE contiguous pinned slab!
        let layout = self.graph_io.meta_layout;
        let dcp = self.dcp;
        let dcp_rank = self.dcp_rank;
        let logical_page_size = q4_logical_page_size(dcp);
        let mut bt_copy_spans: [(usize, usize, usize); MAX_DECODE_GRAPH_SEQS] =
            [(0, 0, 0); MAX_DECODE_GRAPH_SEQS];
        {
            let slab = self.graph_io.h_ver_meta_slab.as_mut_slice();
            let bt_slice: &mut [i32] = bytemuck::cast_slice_mut(
                &mut self.graph_io.h_block_table.as_mut_slice()
                    [..self.graph_io.max_seq_slots * max_blocks * 4],
            );

            let mut cursor = 0usize;
            bytemuck::cast_slice_mut::<u8, i32>(
                &mut slab[layout.off_cu_seqlens..layout.off_cu_seqlens + 4],
            )[0] = 0;

            for (s_idx, seq) in plan.sequences.iter().enumerate() {
                let slot = self.graph_io.prepared_state_indices[s_idx];
                let start_pos = self.graph_io.prepared_start_positions[s_idx];
                self.graph_io.prepared_row_offsets.push(cursor);

                bytemuck::cast_slice_mut::<u8, i32>(
                    &mut slab[layout.off_state_indices + s_idx * 4
                        ..layout.off_state_indices + (s_idx + 1) * 4],
                )[0] = slot as i32;
                bytemuck::cast_slice_mut::<u8, i32>(
                    &mut slab[layout.off_prev_accepted_slots + s_idx * 4
                        ..layout.off_prev_accepted_slots + (s_idx + 1) * 4],
                )[0] = seq.prev_accepted_slot_idx as i32;

                for (j, &tok) in seq.token_ids.iter().enumerate() {
                    let pos = (start_pos + j as u32) as i32;
                    let rope_pos = crate::rope_pos_with_delta(pos, seq.mrope_position_delta);
                    let g_slot = seq.slot_mapping.get(j).copied().unwrap_or_else(|| {
                        let u_pos = pos.max(0) as usize;
                        let blk = u_pos / QWEN4_QSA_PAGE_SIZE;
                        let off = u_pos % QWEN4_QSA_PAGE_SIZE;
                        match seq.block_table.get(blk).copied() {
                            Some(phys) if phys >= 0 => {
                                (phys as i64) * (QWEN4_QSA_PAGE_SIZE as i64) + (off as i64)
                            }
                            _ => pos as i64,
                        }
                    });
                    let dcp_slot =
                        compute_q4_dcp_slot(dcp, dcp_rank, &seq.block_table, pos, g_slot);
                    let o4 = cursor * 4;
                    let o8 = cursor * 8;
                    bytemuck::cast_slice_mut::<u8, i32>(
                        &mut slab[layout.off_token_ids + o4..layout.off_token_ids + o4 + 4],
                    )[0] = tok as i32;
                    bytemuck::cast_slice_mut::<u8, i32>(
                        &mut slab[layout.off_positions + o4..layout.off_positions + o4 + 4],
                    )[0] = pos;
                    bytemuck::cast_slice_mut::<u8, i64>(
                        &mut slab
                            [layout.off_positions_i64 + o8..layout.off_positions_i64 + o8 + 8],
                    )[0] = pos as i64;
                    bytemuck::cast_slice_mut::<u8, i32>(
                        &mut slab
                            [layout.off_rope_positions + o4..layout.off_rope_positions + o4 + 4],
                    )[0] = rope_pos;
                    bytemuck::cast_slice_mut::<u8, i64>(
                        &mut slab[layout.off_rope_positions_i64 + o8
                            ..layout.off_rope_positions_i64 + o8 + 8],
                    )[0] = rope_pos as i64;
                    bytemuck::cast_slice_mut::<u8, i64>(
                        &mut slab[layout.off_slot_mapping + o8..layout.off_slot_mapping + o8 + 8],
                    )[0] = g_slot;
                    bytemuck::cast_slice_mut::<u8, i64>(
                        &mut slab[layout.off_dcp_slot_mapping + o8
                            ..layout.off_dcp_slot_mapping + o8 + 8],
                    )[0] = dcp_slot;
                    bytemuck::cast_slice_mut::<u8, i32>(
                        &mut slab[layout.off_token_to_req + o4..layout.off_token_to_req + o4 + 4],
                    )[0] = slot as i32;
                    bytemuck::cast_slice_mut::<u8, i32>(
                        &mut slab
                            [layout.off_token_vis_lens + o4..layout.off_token_vis_lens + o4 + 4],
                    )[0] = pos + 1;
                    bytemuck::cast_slice_mut::<u8, i32>(
                        &mut slab
                            [layout.off_visible_blocks + o4..layout.off_visible_blocks + o4 + 4],
                    )[0] = (pos + 1) / (QWEN4_QSA_COMPRESS_RATIO as i32);
                    cursor += 1;
                }
                bytemuck::cast_slice_mut::<u8, i32>(
                    &mut slab[layout.off_cu_seqlens + (s_idx + 1) * 4
                        ..layout.off_cu_seqlens + (s_idx + 2) * 4],
                )[0] = cursor as i32;

                let needed_blocks = (seq.context_len as usize)
                    .div_ceil(logical_page_size)
                    .min(max_blocks);
                let fill_n = seq.block_table.len().min(needed_blocks);
                let row_off = slot * max_blocks;
                let (copy_start, copy_end) = compute_block_table_upload_span(
                    &seq.block_table,
                    &bt_slice[row_off..row_off + max_blocks],
                    fill_n,
                    self.slot_uploaded_bt_len[slot],
                );
                if copy_end > copy_start {
                    if copy_start == 0 {
                        self.slot_uploaded_bt_len[slot] = 0;
                    }
                    bt_slice[row_off + copy_start..row_off + copy_end]
                        .copy_from_slice(&seq.block_table[copy_start..copy_end]);
                }
                bt_copy_spans[s_idx] = (slot, copy_start, copy_end);
            }

            if !all_greedy {
                let pids_slice: &mut [i32] = bytemuck::cast_slice_mut(
                    &mut self.graph_io.h_penalty_token_ids.as_mut_slice()
                        [..total_tokens * MAX_GPU_PENALTY_LEN * 4],
                );
                let mut seen_buf = [0i32; MAX_GPU_PENALTY_LEN];
                let mut r = 0usize;
                for (s_idx, seq) in plan.sequences.iter().enumerate() {
                    let slot = self.graph_io.prepared_state_indices[s_idx];
                    let rp = seq.sampling.repetition_penalty;
                    let apply = (rp - 1.0).abs() > 1e-5;
                    let mut seen_len = if apply {
                        self.seq_seen_tokens[slot].write_recent_tokens_i32(&mut seen_buf)
                    } else {
                        0
                    };
                    for j in 0..seq.token_ids.len() {
                        bytemuck::cast_slice_mut::<u8, f32>(
                            &mut slab[layout.off_rep_penalties + r * 4
                                ..layout.off_rep_penalties + (r + 1) * 4],
                        )[0] = rp;
                        let plen = if apply {
                            if j == 0 && seen_len < MAX_GPU_PENALTY_LEN {
                                let tok0 = seq.token_ids[0] as i32;
                                if !seen_buf[..seen_len].contains(&tok0) {
                                    seen_buf[seen_len] = tok0;
                                    seen_len += 1;
                                }
                            }
                            let p = seen_len.min(MAX_GPU_PENALTY_LEN);
                            let dst_off = r * MAX_GPU_PENALTY_LEN;
                            pids_slice[dst_off..dst_off + p].copy_from_slice(&seen_buf[..p]);
                            p as i32
                        } else {
                            0
                        };
                        bytemuck::cast_slice_mut::<u8, i32>(
                            &mut slab[layout.off_penalty_lens + r * 4
                                ..layout.off_penalty_lens + (r + 1) * 4],
                        )[0] = plen;
                        r += 1;
                    }
                }
            }
        }

        // Copy PLE into pinned staging only when NOT deferred to Split-Verify L0 overlap.
        let ple_bytes = total_tokens * QWEN4_HIDDEN_SIZE * 2;
        let upload_ple_now = !defer_ple
            && self.ple_weights.is_some()
            && self.ple_table.is_some()
            && self.host_ple_f16.len() >= total_tokens * QWEN4_HIDDEN_SIZE;
        if upload_ple_now {
            let src: &[u8] =
                bytemuck::cast_slice(&self.host_ple_f16[..total_tokens * QWEN4_HIDDEN_SIZE]);
            self.graph_io.h_ple_emb.as_mut_slice()[..ple_bytes].copy_from_slice(src);
        }

        // Issue ONE single async H2D for the entire metadata slab + delta-only block table!
        let slab_upload_bytes = if all_greedy {
            layout.greedy_upload_bytes
        } else {
            layout.total_bytes
        };
        unsafe {
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_ver_meta_slab.raw_mut_ptr(),
                &self.graph_io.h_ver_meta_slab.as_slice()[..slab_upload_bytes],
                &self.stream,
            )?;
            let h_bt_bytes = self.graph_io.h_block_table.as_slice();
            let d_bt_base = self.graph_io.d_block_table.raw_mut_ptr() as *mut u8;
            for &(slot, copy_start, copy_end) in &bt_copy_spans[..num_seqs] {
                if copy_end > copy_start {
                    let byte_off = (slot * max_blocks + copy_start) * 4;
                    let copy_b = (copy_end - copy_start) * 4;
                    self.runtime.memcpy_h2d_async(
                        d_bt_base.add(byte_off) as *mut c_void,
                        &h_bt_bytes[byte_off..byte_off + copy_b],
                        &self.stream,
                    )?;
                }
                self.slot_uploaded_bt_len[slot] = copy_end;
            }
            if upload_ple_now {
                self.runtime.memcpy_h2d_async(
                    self.graph_io.d_ple_emb.raw_mut_ptr(),
                    &self.graph_io.h_ple_emb.as_slice()[..ple_bytes],
                    &self.copy_stream,
                )?;
                self.ple_ready_ev.record(&self.copy_stream)?;
                self.stream.wait_event(&self.ple_ready_ev)?;
            }
            if !all_greedy && has_rep_penalty {
                self.runtime.memcpy_h2d_async(
                    self.graph_io.d_penalty_token_ids.raw_mut_ptr(),
                    &self.graph_io.h_penalty_token_ids.as_slice()
                        [..total_tokens * MAX_GPU_PENALTY_LEN * 4],
                    &self.stream,
                )?;
            }
        }

        let h2d_ms = t_h2d_start
            .map(|t| t.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        if let Some(ref mut prof) = self.profiler {
            if plan.sequences.iter().any(|s| s.seq_id != 0) {
                prof.last_ple_ms = ple_ms;
                prof.last_h2d_ms = h2d_ms;
                prof.graph_start_ev.record(&self.stream)?;
            }
        }

        self.graph_io.prepared_total_tokens = total_tokens;
        self.graph_io.prepared_num_seqs = num_seqs;
        self.graph_io.prepared_max_seq_tokens = max_seq_tokens;
        self.graph_io.prepared_max_vis = max_vis;
        self.graph_io.prepared_uniform_seq_len = uniform_seq_len;
        self.graph_io.prepared_is_spec_verify = is_spec_verify;
        self.graph_io.prepared_all_greedy = all_greedy;
        Ok(())
    }

    /// Launch DFlash2 `ctx_kv_graph` asynchronously on `self.stream` right after Verify finishes,
    /// overlapping context-KV projection with Verify D2H on `self.copy_stream` + CPU TP reduce!
    pub(super) fn launch_async_dflash2_ctx_kv(&mut self, plan: &StepPlan) -> Result<()> {
        if !plan.is_pure_decode || plan.sequences.is_empty() {
            return Ok(());
        }
        let Qwen4SpecDrafterGpu::DFlash2(ref mut drafter) = self.spec_drafter else {
            return Ok(());
        };
        let d_aux = self.graph_io.d_dflash_aux.as_ptr();
        if d_aux.is_null() {
            return Ok(());
        }
        let num_seq_slots = self
            .graph_io
            .prepared_state_indices
            .len()
            .min(MAX_DECODE_GRAPH_SEQS);
        let mut seq_slots = [0u32; MAX_DECODE_GRAPH_SEQS];
        for (dst, &s) in seq_slots[..num_seq_slots]
            .iter_mut()
            .zip(self.graph_io.prepared_state_indices.iter())
        {
            *dst = s as u32;
        }
        let cublas_arc = Arc::clone(&self.cublas);
        let cublas = cublas_arc.lock().map_err(|_| {
            Sm75Error::Internal("CublasHandle mutex poisoned during async ctx_kv".to_string())
        })?;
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
            embed_tokens_tp: self.embed_tokens.as_ptr(),
            vocab_start: self.vocab_offset as u32,
            vocab_end: self.vocab_end as u32,
            lm_head_tp: self.lm_head_tp.raw_weight_ptr(),
            lm_head_int8: self.lm_head_tp.shared_int8_view(),
            vocab_size: self.vocab_size as u32,
            arena: &mut self.arena,
        };
        let _ = drafter.launch_ctx_kv_async(
            &refs,
            &seq_slots[..num_seq_slots],
            &self.graph_io.prepared_start_positions,
            &self.graph_io.prepared_row_offsets,
            &self.graph_io.prepared_seq_lens,
            d_aux,
        )?;
        Ok(())
    }

    /// Overlap Verify output D2H on `self.copy_stream` with asynchronous DFlash2 `ctx_kv_graph`
    /// on `self.stream`, synchronizing ONLY `self.copy_stream` before CPU TP reduce & verification!
    pub(super) fn finish_decode_graph_outputs_inner(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        let lm_rows = self.graph_io.prepared_total_tokens;
        let num_seqs = self.graph_io.prepared_num_seqs;
        let max_vis = self.graph_io.prepared_max_vis;
        let all_greedy = self.graph_io.prepared_all_greedy;
        let extract_k = GPU_STOCHASTIC_EXTRACT_K;
        let is_real_req = plan.sequences.iter().any(|s| s.seq_id != 0);

        if let Some(ref prof) = self.profiler {
            if is_real_req {
                prof.graph_end_ev.record(&self.stream)?;
            }
        }

        // Fence `copy_stream` on Verify completion, enqueue compact D2H on `copy_stream`, and
        // immediately kick off DFlash2 `ctx_kv_graph` on `self.stream` BEFORE host wait!
        if let Some(ref mut ring) = self.fp8_half_ring {
            ring.sync_slot0_after_graph(&self.stream)?;
        }
        self.verify_done_ev.record(&self.stream)?;
        self.copy_stream.wait_event(&self.verify_done_ev)?;

        let p2p_top1_done = all_greedy && self.can_use_p2p_top1_reduce(lm_rows);
        if all_greedy {
            let bytes = lm_rows * 4;
            unsafe {
                self.runtime.memcpy_d2h_async(
                    &mut self.graph_io.h_out_ids.as_mut_slice()[..bytes],
                    self.graph_io.d_out_ids.as_ptr(),
                    &self.copy_stream,
                )?;
                if !p2p_top1_done {
                    self.runtime.memcpy_d2h_async(
                        &mut self.graph_io.h_out_vals.as_mut_slice()[..bytes],
                        self.graph_io.d_out_vals.as_ptr(),
                        &self.copy_stream,
                    )?;
                }
            }
        } else {
            let bytes = lm_rows * extract_k * 4;
            unsafe {
                self.runtime.memcpy_d2h_async(
                    &mut self.graph_io.h_out_topk_ids.as_mut_slice()[..bytes],
                    self.graph_io.d_out_topk_ids.as_ptr(),
                    &self.copy_stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    &mut self.graph_io.h_out_topk_vals.as_mut_slice()[..bytes],
                    self.graph_io.d_out_topk_vals.as_ptr(),
                    &self.copy_stream,
                )?;
            }
        }

        // Kick off DFlash2 `ctx_kv_graph` on `self.stream` while `copy_stream` transfers Verify outputs!
        self.launch_async_dflash2_ctx_kv(plan)?;

        // Synchronize ONLY `copy_stream` so `self.stream` stays busy running `ctx_kv_graph`!
        self.copy_stream.synchronize()?;

        let t_fin = if self.profiler.is_some() && is_real_req {
            Some(Instant::now())
        } else {
            None
        };

        let mut raw_ids = std::mem::take(&mut self.graph_io.finish_ids_buf);
        let mut raw_vals = std::mem::take(&mut self.graph_io.finish_vals_buf);
        raw_ids.clear();
        raw_vals.clear();
        if all_greedy {
            raw_ids.extend_from_slice(bytemuck::cast_slice::<u8, i32>(
                &self.graph_io.h_out_ids.as_slice()[..lm_rows * 4],
            ));
            if !p2p_top1_done {
                raw_vals.extend_from_slice(bytemuck::cast_slice::<u8, f32>(
                    &self.graph_io.h_out_vals.as_slice()[..lm_rows * 4],
                ));
            }
        } else {
            let bytes = lm_rows * extract_k * 4;
            raw_ids.extend_from_slice(bytemuck::cast_slice::<u8, i32>(
                &self.graph_io.h_out_topk_ids.as_slice()[..bytes],
            ));
            raw_vals.extend_from_slice(bytemuck::cast_slice::<u8, f32>(
                &self.graph_io.h_out_topk_vals.as_slice()[..bytes],
            ));
        }

        let state_indices = std::mem::take(&mut self.graph_io.prepared_state_indices);
        let row_offsets = std::mem::take(&mut self.graph_io.prepared_row_offsets);
        let start_positions = std::mem::take(&mut self.graph_io.prepared_start_positions);
        let d_dflash_aux = if self.spec_drafter.needs_dflash_aux() {
            self.graph_io.d_dflash_aux.as_ptr()
        } else {
            std::ptr::null()
        };
        let d_mtp_multi = if self.spec_drafter.needs_mtp_multi_hidden() {
            self.graph_io.d_mtp_multi_hidden.as_ptr()
        } else {
            std::ptr::null()
        };

        let res = self.finalize_and_propose(
            plan,
            !all_greedy,
            lm_rows,
            true,
            extract_k,
            &raw_ids,
            &raw_vals,
            None,
            &state_indices,
            &row_offsets,
            &start_positions,
            d_dflash_aux,
            d_mtp_multi,
        );
        self.graph_io.finish_ids_buf = raw_ids;
        self.graph_io.finish_vals_buf = raw_vals;
        self.graph_io.prepared_state_indices = state_indices;
        self.graph_io.prepared_row_offsets = row_offsets;
        self.graph_io.prepared_start_positions = start_positions;
        let out = res?;

        if let Some(t0) = t_fin {
            let finalize_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if let Some(ref mut prof) = self.profiler {
                prof.log_graph_replay(self.rank, num_seqs, lm_rows, max_vis, finalize_ms);
            }
        }

        Ok(out)
    }

    /// Zero-Bubble Split-Verify L0 / L1..39 dual CUDA Graph step:
    /// 1. Upload single `h_ver_meta_slab` (1 async H2D) + delta block table on `self.stream`.
    /// 2. Launch **Graph L0** (Embed + Layer 0) on `self.stream`.
    /// 3. In parallel on CPU + `self.copy_stream`: lookup/broadcast PLE + async H2D -> `ple_ready_ev`.
    /// 4. Fence `self.stream.wait_event(&ple_ready_ev)` -> launch **Graph L1..39** (Layers 1..39 + lm_head).
    /// 5. Overlap `copy_stream` D2H with async DFlash2 `ctx_kv_graph` on `self.stream`!
    pub(super) fn run_split_verify_l0_l1_step(
        &mut self,
        plan: &StepPlan,
        bucket_key: usize,
    ) -> Result<ForwardOutput> {
        self.prepare_decode_graph_inputs_inner(plan, true)?;
        let warmed = self.verify_split_warmed.contains(&bucket_key);
        let stream_raw = self.stream.raw();

        // Stage A: Launch (or warm/capture+replay) Graph L0 (Embed + Layer 0).
        if !warmed {
            self.run_decode_graph_body_stage(TransformerStage::EmbedAndLayer0)?;
        } else {
            if let Some(ref mut ring) = self.fp8_half_ring {
                ring.prepare_slot0_for_graph(&self.stream)?;
            }
            let replayed_l0 = {
                let mut map = self.verify_l0_graphs.lock().map_err(|_| {
                    Sm75Error::Internal("verify_l0_graphs mutex poisoned".to_string())
                })?;
                if let Some(g_l0) = map.get_mut(&bucket_key) {
                    unsafe {
                        g_l0.replay_key_on_raw_stream(bucket_key, stream_raw)?;
                    }
                    true
                } else {
                    false
                }
            };
            if !replayed_l0 {
                // G07 / #2032 dual `tp_sync` barrier bracketing L0 CUDA Graph capture.
                let pre_res = self.stream.synchronize();
                let all_pre_ok = self.tp_sync.barrier_all_ok(self.rank as u32, pre_res.is_ok());
                if !all_pre_ok {
                    pre_res?;
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: format!(
                            "Qwen4 Split-Verify L0 pre-capture sync failed on >=1 TP rank (bucket={bucket_key})"
                        ),
                    });
                }
                let mut g_l0 = ThreadLocalCudaGraph::new(Arc::clone(&self.runtime), vec![]);
                let cap_res = unsafe {
                    g_l0.capture_key_on_raw_stream(bucket_key, stream_raw, || {
                        self.run_decode_graph_body_stage(TransformerStage::EmbedAndLayer0)
                    })
                };
                let all_cap_ok = self.tp_sync.barrier_all_ok(self.rank as u32, cap_res.is_ok());
                if all_cap_ok {
                    unsafe {
                        g_l0.replay_key_on_raw_stream(bucket_key, stream_raw)?;
                    }
                    self.verify_l0_graphs
                        .lock()
                        .map_err(|_| {
                            Sm75Error::Internal("verify_l0_graphs mutex poisoned".to_string())
                        })?
                        .insert(bucket_key, g_l0);
                } else {
                    cap_res?;
                    self.run_decode_graph_body_stage(TransformerStage::EmbedAndLayer0)?;
                }
            }
            if let Some(ref mut ring) = self.fp8_half_ring {
                ring.sync_slot0_after_graph(&self.stream)?;
            }
        }

        // Stage B: Overlap CPU PLE lookup + TP broadcast + `copy_stream` H2D behind GPU Graph L0!
        let total_tokens = self.graph_io.prepared_total_tokens;
        let ple_bytes = total_tokens * QWEN4_HIDDEN_SIZE * 2;
        let t_ple = if self.profiler.is_some() {
            Some(Instant::now())
        } else {
            None
        };
        self.gather_and_broadcast_ple(plan)?;
        if self.host_ple_f16.len() >= total_tokens * QWEN4_HIDDEN_SIZE {
            let src: &[u8] =
                bytemuck::cast_slice(&self.host_ple_f16[..total_tokens * QWEN4_HIDDEN_SIZE]);
            self.graph_io.h_ple_emb.as_mut_slice()[..ple_bytes].copy_from_slice(src);
            unsafe {
                self.runtime.memcpy_h2d_async(
                    self.graph_io.d_ple_emb.raw_mut_ptr(),
                    &self.graph_io.h_ple_emb.as_slice()[..ple_bytes],
                    &self.copy_stream,
                )?;
            }
            self.ple_ready_ev.record(&self.copy_stream)?;
            self.stream.wait_event(&self.ple_ready_ev)?;
        }
        if let Some(t0) = t_ple {
            let ple_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if let Some(ref mut prof) = self.profiler {
                if plan.sequences.iter().any(|s| s.seq_id != 0) {
                    prof.last_ple_ms = ple_ms;
                }
            }
        }

        // Stage C: Launch (or warm/capture+replay) Graph L1..39 (Layers 1..39 + Final HC + lm_head).
        if !warmed {
            self.run_decode_graph_body_stage(TransformerStage::Layers1ToEnd)?;
            self.verify_split_warmed.insert(bucket_key);
        } else {
            if let Some(ref mut ring) = self.fp8_half_ring {
                ring.prepare_slot0_for_graph(&self.stream)?;
            }
            let replayed_l1 = {
                let mut map = self.verify_l1_graphs.lock().map_err(|_| {
                    Sm75Error::Internal("verify_l1_graphs mutex poisoned".to_string())
                })?;
                if let Some(g_l1) = map.get_mut(&bucket_key) {
                    unsafe {
                        g_l1.replay_key_on_raw_stream(bucket_key, stream_raw)?;
                    }
                    true
                } else {
                    false
                }
            };
            if !replayed_l1 {
                // G07 / #2032 dual `tp_sync` barrier bracketing L1 CUDA Graph capture.
                let pre_res = self.stream.synchronize();
                let all_pre_ok = self.tp_sync.barrier_all_ok(self.rank as u32, pre_res.is_ok());
                if !all_pre_ok {
                    pre_res?;
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: format!(
                            "Qwen4 Split-Verify L1 pre-capture sync failed on >=1 TP rank (bucket={bucket_key})"
                        ),
                    });
                }
                let mut g_l1 = ThreadLocalCudaGraph::new(Arc::clone(&self.runtime), vec![]);
                let cap_res = unsafe {
                    g_l1.capture_key_on_raw_stream(bucket_key, stream_raw, || {
                        self.run_decode_graph_body_stage(TransformerStage::Layers1ToEnd)
                    })
                };
                let all_cap_ok = self.tp_sync.barrier_all_ok(self.rank as u32, cap_res.is_ok());
                if all_cap_ok {
                    unsafe {
                        g_l1.replay_key_on_raw_stream(bucket_key, stream_raw)?;
                    }
                    self.verify_l1_graphs
                        .lock()
                        .map_err(|_| {
                            Sm75Error::Internal("verify_l1_graphs mutex poisoned".to_string())
                        })?
                        .insert(bucket_key, g_l1);
                } else {
                    cap_res?;
                    self.run_decode_graph_body_stage(TransformerStage::Layers1ToEnd)?;
                }
            }
            if let Some(ref mut ring) = self.fp8_half_ring {
                ring.sync_slot0_after_graph(&self.stream)?;
            }
        }

        // Stage D: Overlap `copy_stream` Verify D2H with async DFlash2 `ctx_kv_graph`!
        self.finish_decode_graph_outputs_inner(plan)
    }


    pub(super) fn precapture_internal_decode_graph_impl(&mut self, plan: &StepPlan) -> Result<u64> {
        self.runtime.set_device(self.device_id)?;
        let Some(bucket_key) = self.should_use_split_verify_graph(plan) else {
            return Ok(0);
        };
        let already_both = {
            let l0 = self
                .verify_l0_graphs
                .lock()
                .map_err(|_| Sm75Error::Internal("verify_l0_graphs mutex poisoned".to_string()))?;
            let l1 = self
                .verify_l1_graphs
                .lock()
                .map_err(|_| Sm75Error::Internal("verify_l1_graphs mutex poisoned".to_string()))?;
            l0.contains_key(&bucket_key) && l1.contains_key(&bucket_key)
        };
        if already_both {
            return Ok(0);
        }

        // 1. Prepare fixed graph inputs + PLE buffer once for sentinel precapture shape.
        self.prepare_decode_graph_inputs_inner(plan, true)?;
        let total_tokens = self.graph_io.prepared_total_tokens;
        let ple_bytes = total_tokens * QWEN4_HIDDEN_SIZE * 2;
        self.gather_and_broadcast_ple(plan)?;
        if self.host_ple_f16.len() >= total_tokens * QWEN4_HIDDEN_SIZE {
            let src: &[u8] =
                bytemuck::cast_slice(&self.host_ple_f16[..total_tokens * QWEN4_HIDDEN_SIZE]);
            self.graph_io.h_ple_emb.as_mut_slice()[..ple_bytes].copy_from_slice(src);
            unsafe {
                self.runtime.memcpy_h2d_async(
                    self.graph_io.d_ple_emb.raw_mut_ptr(),
                    &self.graph_io.h_ple_emb.as_slice()[..ple_bytes],
                    &self.copy_stream,
                )?;
            }
            self.ple_ready_ev.record(&self.copy_stream)?;
            self.stream.wait_event(&self.ple_ready_ev)?;
        }

        // 2. Eager warmup pass (initializes cuBLAS/Humming lazy attributes across all TP ranks).
        if !self.verify_split_warmed.contains(&bucket_key) {
            self.run_decode_graph_body_stage(TransformerStage::EmbedAndLayer0)?;
            self.run_decode_graph_body_stage(TransformerStage::Layers1ToEnd)?;
            self.runtime.device_synchronize()?;
            self.verify_split_warmed.insert(bucket_key);
        }

        // 3. Capture both Graph L0 and Graph L1..39 in lockstep with G07 / #2032 dual `tp_sync`
        //    barriers (`stream.synchronize()` -> barrier 1 -> capture -> barrier 2).
        if let Some(ref mut ring) = self.fp8_half_ring {
            ring.prepare_slot0_for_graph(&self.stream)?;
        }
        let stream_raw = self.stream.raw();
        let mut newly_captured = 0u64;
        {
            let has_l0 = self
                .verify_l0_graphs
                .lock()
                .map_err(|_| Sm75Error::Internal("verify_l0_graphs mutex poisoned".to_string()))?
                .contains_key(&bucket_key);
            if !has_l0 {
                let pre_res = self.stream.synchronize();
                let all_pre_ok = self.tp_sync.barrier_all_ok(self.rank as u32, pre_res.is_ok());
                if !all_pre_ok {
                    pre_res?;
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: format!(
                            "Qwen4 precapture L0 pre-barrier failed on >=1 TP rank (bucket={bucket_key})"
                        ),
                    });
                }
                let mut g_l0 = ThreadLocalCudaGraph::new(Arc::clone(&self.runtime), vec![]);
                let cap_res = unsafe {
                    g_l0.capture_key_on_raw_stream(bucket_key, stream_raw, || {
                        self.run_decode_graph_body_stage(TransformerStage::EmbedAndLayer0)
                    })
                };
                let all_cap_ok = self.tp_sync.barrier_all_ok(self.rank as u32, cap_res.is_ok());
                if all_cap_ok {
                    self.verify_l0_graphs
                        .lock()
                        .map_err(|_| {
                            Sm75Error::Internal("verify_l0_graphs mutex poisoned".to_string())
                        })?
                        .insert(bucket_key, g_l0);
                    newly_captured += 1;
                } else {
                    cap_res?;
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: format!(
                            "Qwen4 precapture L0 capture failed on >=1 TP rank (bucket={bucket_key})"
                        ),
                    });
                }
            }
        }
        {
            let has_l1 = self
                .verify_l1_graphs
                .lock()
                .map_err(|_| Sm75Error::Internal("verify_l1_graphs mutex poisoned".to_string()))?
                .contains_key(&bucket_key);
            if !has_l1 {
                let pre_res = self.stream.synchronize();
                let all_pre_ok = self.tp_sync.barrier_all_ok(self.rank as u32, pre_res.is_ok());
                if !all_pre_ok {
                    pre_res?;
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: format!(
                            "Qwen4 precapture L1 pre-barrier failed on >=1 TP rank (bucket={bucket_key})"
                        ),
                    });
                }
                let mut g_l1 = ThreadLocalCudaGraph::new(Arc::clone(&self.runtime), vec![]);
                let cap_res = unsafe {
                    g_l1.capture_key_on_raw_stream(bucket_key, stream_raw, || {
                        self.run_decode_graph_body_stage(TransformerStage::Layers1ToEnd)
                    })
                };
                let all_cap_ok = self.tp_sync.barrier_all_ok(self.rank as u32, cap_res.is_ok());
                if all_cap_ok {
                    self.verify_l1_graphs
                        .lock()
                        .map_err(|_| {
                            Sm75Error::Internal("verify_l1_graphs mutex poisoned".to_string())
                        })?
                        .insert(bucket_key, g_l1);
                    newly_captured += 1;
                } else {
                    cap_res?;
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: format!(
                            "Qwen4 precapture L1 capture failed on >=1 TP rank (bucket={bucket_key})"
                        ),
                    });
                }
            }
        }
        if let Some(ref mut ring) = self.fp8_half_ring {
            ring.sync_slot0_after_graph(&self.stream)?;
        }
        self.stream.synchronize()?;
        if self.rank == 0 && newly_captured > 0 {
            tracing::info!(
                bucket_key,
                total_tokens,
                num_seqs = plan.sequences.len(),
                newly_captured,
                "pre-captured Qwen4 Split-Verify L0/L1 CUDA Graphs at startup"
            );
        }
        Ok(newly_captured)
    }


}
