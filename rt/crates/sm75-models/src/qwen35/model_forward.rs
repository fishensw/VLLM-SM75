//! `ModelForward` trait implementation and CUDA graph dispatch for `Qwen38FullGpuRunner`.
use super::*;

impl ModelForward for Qwen38FullGpuRunner {
    fn geometry(&self) -> &ModelGeometry {
        &self.geom
    }

    fn execution_stream_raw(&self) -> Option<*mut c_void> {
        Some(self.stream.raw())
    }

    fn supports_decode_cuda_graph(&self) -> bool {
        self.config.enable_cuda_graph
    }

    fn warmup_for_cuda_graph(&mut self) -> Result<()> {
        self.runtime.set_device(self.device_id)?;
        let cublas_arc = Arc::clone(&self.cublas);
        let cublas = cublas_arc
            .lock()
            .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
        cublas.set_stream(&self.stream)?;
        self.stream.synchronize()?;
        Ok(())
    }

    fn decode_graph_bucket_key(&self, plan: &StepPlan) -> Option<usize> {
        if !self.config.enable_cuda_graph || !plan.is_pure_decode || plan.sequences.is_empty() {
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
        if dcp_max_vis > Q38_MAX_DECODE_GRAPH_WMMA_CTX {
            return None;
        }
        let (ctx_tier, _) = q38_decode_graph_ctx_tier(dcp_max_vis);
        let all_greedy = plan.sequences.iter().all(|s| {
            s.sampling.temperature <= 1e-5 && (s.sampling.repetition_penalty - 1.0).abs() <= 1e-5
        });
        Some(q38_encode_graph_bucket_key(
            total_tokens,
            num_seqs,
            is_spec,
            !all_greedy,
            ctx_tier,
        ))
    }

    fn prepare_decode_graph_inputs(&mut self, plan: &StepPlan) -> Result<()> {
        self.runtime.set_device(self.device_id)?;
        self.eager_pins.wait_ready()?;

        let num_seqs = plan.sequences.len();
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        let tw = self.graph_io.max_blocks_per_seq;

        let mut h_tok = Vec::with_capacity(total_tokens);
        let mut h_pos = Vec::with_capacity(total_tokens);
        let mut h_rope_pos = Vec::with_capacity(total_tokens);
        let mut h_sm = Vec::with_capacity(total_tokens);
        let mut h_cu = Vec::with_capacity(num_seqs + 1);
        let mut h_st = Vec::with_capacity(num_seqs);
        let mut h_prev = Vec::with_capacity(num_seqs);
        let mut h_t2r = Vec::with_capacity(total_tokens);
        let mut h_vis = Vec::with_capacity(total_tokens);
        let mut h_seq_kv = Vec::with_capacity(num_seqs);
        let mut bt_deltas: Vec<(usize, usize, usize)> = Vec::new();

        self.graph_io.prepared_state_indices.clear();
        self.graph_io.prepared_row_offsets.clear();
        self.graph_io.prepared_start_positions.clear();

        h_cu.push(0i32);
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
            if self.slot_owner[slot] != Some(seq.seq_id) || start_pos == 0 {
                self.reset_slot_state(slot, seq.seq_id)?;
            }
            if slen > 1 || !seq.draft_tokens.is_empty() {
                is_spec = true;
            }
            max_seq_tokens = max_seq_tokens.max(slen);
            self.graph_io.prepared_state_indices.push(slot);
            self.graph_io.prepared_row_offsets.push(h_tok.len());
            self.graph_io.prepared_start_positions.push(start_pos);

            h_st.push(slot as i32);
            h_prev.push(seq.prev_accepted_slot_idx as i32);
            h_seq_kv.push(seq.context_len as i32);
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
                h_tok.push(tok as i32);
                h_pos.push(pos);
                h_rope_pos.push(rope_pos);
                h_sm.push(dcp_slot);
                h_t2r.push(slot as i32);
                let local_vis = compute_q38_dcp_local_vis_len(pos, self.dcp, self.dcp_rank);
                h_vis.push(local_vis);
                max_global_vis = max_global_vis.max((pos + 1).max(1) as usize);
                if j == 0 {
                    self.seq_seen_tokens[slot].insert(tok);
                }
            }
            let needed_blocks = (seq.context_len as usize)
                .div_ceil(q38_logical_page_size(self.dcp))
                .min(tw);
            let fill_n = seq.block_table.len().min(needed_blocks);
            if fill_n == 0 {
                self.slot_uploaded_bt_len[slot] = 0;
            } else {
                let row_off = slot * tw;
                let bt_words: &mut [i32] =
                    bytemuck::cast_slice_mut(self.graph_io.h_block_table.as_mut_slice());
                let row_slice = &mut bt_words[row_off..row_off + tw];
                if let Some((start_blk, end_blk)) = q38_compute_block_table_upload_span(
                    &seq.block_table[..fill_n],
                    row_slice,
                    self.slot_uploaded_bt_len[slot],
                    tw,
                ) {
                    if start_blk == 0 {
                        self.slot_uploaded_bt_len[slot] = 0;
                    }
                    row_slice[start_blk..end_blk]
                        .copy_from_slice(&seq.block_table[start_blk..end_blk]);
                    bt_deltas.push((slot, start_blk, end_blk));
                }
            }
            h_cu.push(h_tok.len() as i32);
        }

        let all_greedy = plan.sequences.iter().all(|s| {
            s.sampling.temperature <= 1e-5 && (s.sampling.repetition_penalty - 1.0).abs() <= 1e-5
        });
        let (_, graph_sel_w) = q38_decode_graph_ctx_tier(max_global_vis.div_ceil(self.dcp));

        self.graph_io.prepared_num_seqs = num_seqs;
        self.graph_io.prepared_total_tokens = total_tokens;
        self.graph_io.prepared_max_seq_tokens = max_seq_tokens;
        self.graph_io.prepared_max_vis = graph_sel_w;
        self.graph_io.prepared_is_spec_verify = is_spec;
        self.graph_io.prepared_all_greedy = all_greedy;

        unsafe {
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_token_ids.raw_mut_ptr(),
                bytemuck::cast_slice(&h_tok),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_positions.raw_mut_ptr(),
                bytemuck::cast_slice(&h_pos),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_rope_positions.raw_mut_ptr(),
                bytemuck::cast_slice(&h_rope_pos),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_slot_mapping.raw_mut_ptr(),
                bytemuck::cast_slice(&h_sm),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_cu_seqlens.raw_mut_ptr(),
                bytemuck::cast_slice(&h_cu),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_state_indices.raw_mut_ptr(),
                bytemuck::cast_slice(&h_st),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_prev_accepted_slots.raw_mut_ptr(),
                bytemuck::cast_slice(&h_prev),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_token_to_req.raw_mut_ptr(),
                bytemuck::cast_slice(&h_t2r),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_token_vis_lens.raw_mut_ptr(),
                bytemuck::cast_slice(&h_vis),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_seq_lens_kv.raw_mut_ptr(),
                bytemuck::cast_slice(&h_seq_kv),
                &self.stream,
            )?;
            // Delta block_table H2D: upload ONLY newly allocated block_table entries per slot.
            let bt_bytes = self.graph_io.h_block_table.as_slice();
            for &(slot, start_blk, end_blk) in &bt_deltas {
                let byte_start = (slot * tw + start_blk) * 4;
                let byte_end = (slot * tw + end_blk) * 4;
                let dst = (self.graph_io.d_block_table.raw_mut_ptr() as *mut u8).add(byte_start)
                    as *mut c_void;
                self.runtime.memcpy_h2d_async(
                    dst,
                    &bt_bytes[byte_start..byte_end],
                    &self.stream,
                )?;
                self.slot_uploaded_bt_len[slot] = end_blk;
            }
        }
        Ok(())
    }

    fn run_decode_graph_body(&mut self, _plan: &StepPlan) -> Result<()> {
        self.arena.reset();
        let cublas_arc = Arc::clone(&self.cublas);
        let cublas = cublas_arc
            .lock()
            .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;

        let view = Q38StepView {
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
            d_token_ids: self.graph_io.d_token_ids.as_ptr() as *const i32,
            d_positions: self.graph_io.d_positions.as_ptr() as *const i32,
            d_rope_positions: self.graph_io.d_rope_positions.as_ptr() as *const i32,
            d_slot_mapping: self.graph_io.d_slot_mapping.as_ptr() as *const i64,
            d_cu_seqlens: self.graph_io.d_cu_seqlens.as_ptr() as *const i32,
            d_state_indices: self.graph_io.d_state_indices.as_ptr() as *const i32,
            d_prev_accepted_slots: self.graph_io.d_prev_accepted_slots.as_ptr() as *const i32,
            d_token_to_req: self.graph_io.d_token_to_req.as_ptr() as *const i32,
            d_token_vis_lens: self.graph_io.d_token_vis_lens.as_ptr() as *const i32,
            d_seq_lens_kv: self.graph_io.d_seq_lens_kv.as_ptr() as *const i32,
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
        };
        unsafe { self.run_transformer_gpu(&cublas, &view, None) }
    }

    fn finish_decode_graph_outputs(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        let lm_rows = self.graph_io.prepared_total_tokens;
        let use_topk = !self.graph_io.prepared_all_greedy;
        let extract_k = Q38_STOCHASTIC_EXTRACT_K;

        let mut h_ids = vec![0i32; lm_rows];
        let mut h_vals = vec![0.0f32; lm_rows];
        let mut h_tk_ids = vec![0i32; if use_topk { lm_rows * extract_k } else { 0 }];
        let mut h_tk_vals = vec![0.0f32; if use_topk { lm_rows * extract_k } else { 0 }];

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

        if use_topk {
            h_tk_ids.copy_from_slice(bytemuck::cast_slice(
                &self.graph_io.h_out_topk_ids.as_slice()[..lm_rows * extract_k * 4],
            ));
            h_tk_vals.copy_from_slice(bytemuck::cast_slice(
                &self.graph_io.h_out_topk_vals.as_slice()[..lm_rows * extract_k * 4],
            ));
        } else {
            h_ids.copy_from_slice(bytemuck::cast_slice(
                &self.graph_io.h_out_ids.as_slice()[..lm_rows * 4],
            ));
            h_vals.copy_from_slice(bytemuck::cast_slice(
                &self.graph_io.h_out_vals.as_slice()[..lm_rows * 4],
            ));
        }

        let state_indices = self.graph_io.prepared_state_indices.clone();
        let row_offsets = self.graph_io.prepared_row_offsets.clone();
        let start_positions = self.graph_io.prepared_start_positions.clone();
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

        self.finalize_and_propose(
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
        )
    }

    fn forward_step(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        if plan.sequences.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "Qwen38FullGpuRunner::forward_step called with zero sequences".to_string(),
            ));
        }
        self.runtime.set_device(self.device_id)?;
        self.eager_pins.wait_ready()?;
        self.arena.reset();

        let num_seqs = plan.sequences.len();
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        if total_tokens == 0 {
            return Err(Sm75Error::InvalidConfig(
                "StepPlan has zero total tokens".to_string(),
            ));
        }

        let has_prefill = plan.sequences.iter().any(|s| s.is_prefill);
        let is_all_single_token = plan.sequences.iter().all(|s| s.token_ids.len() == 1);
        let is_spec_verify = plan
            .sequences
            .iter()
            .any(|s| !s.is_prefill && (!s.draft_tokens.is_empty() || s.token_ids.len() > 1));
        let any_final = plan
            .sequences
            .iter()
            .any(|s| !s.is_prefill || s.is_final_prefill_chunk);
        let lm_head_all_rows = is_spec_verify || is_all_single_token;

        let logical_page_size = q38_logical_page_size(self.dcp);
        let table_width = plan
            .sequences
            .iter()
            .map(|s| {
                (s.context_len as usize)
                    .div_ceil(logical_page_size)
                    .max(s.block_table.len())
            })
            .max()
            .unwrap_or(1)
            .max(1);

        let any_nonzero_mrope_delta = plan.sequences.iter().any(|s| s.mrope_position_delta != 0);
        let mut h_tok = Vec::with_capacity(total_tokens);
        let mut h_pos = Vec::with_capacity(total_tokens);
        let mut h_rope_pos = if any_nonzero_mrope_delta {
            Vec::with_capacity(total_tokens)
        } else {
            Vec::new()
        };
        let mut h_sm = Vec::with_capacity(total_tokens);
        let mut h_cu = Vec::with_capacity(num_seqs + 1);
        let mut h_st = Vec::with_capacity(num_seqs);
        let mut h_prev = Vec::with_capacity(num_seqs);
        let mut h_t2r = Vec::with_capacity(total_tokens);
        let mut h_vis = Vec::with_capacity(total_tokens);
        let mut h_seq_kv = Vec::with_capacity(num_seqs);
        let mut h_bt = vec![-1i32; self.max_seq_slots * table_width];
        let mut state_indices = Vec::with_capacity(num_seqs);
        let mut row_offsets = Vec::with_capacity(num_seqs);
        let mut start_positions = Vec::with_capacity(num_seqs);
        let mut h_mid_ckpt_rel = vec![-1i32; num_seqs];
        let mut h_mid_ckpt_slots = vec![-1i32; num_seqs];
        let mut boundary_saves: Vec<(usize, usize, i32)> = Vec::new();
        let mut mid_commits: Vec<(usize, i32)> = Vec::new();

        h_cu.push(0i32);
        let mut max_global_vis = 1usize;
        let mut max_seq_tokens = 1usize;

        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let slot = if seq.gdn_state_slot >= 0 {
                (seq.gdn_state_slot as usize) % self.max_seq_slots
            } else {
                s_idx % self.max_seq_slots
            };
            let slen = seq.token_ids.len();
            let start_pos = seq.context_len.saturating_sub(slen as u32);

            let mut restored_pool3 = false;
            let has_pool3_at_start = seq.ckpt_slot >= 0
                && self
                    .pool3_bank
                    .has_committed(seq.ckpt_slot as usize, start_pos as i32);
            if q38_should_restore_pool3_in_forward_step(
                self.slot_owner[slot],
                seq.seq_id,
                start_pos,
                seq.ckpt_slot,
                seq.ckpt_offset,
                has_pool3_at_start,
            ) {
                restored_pool3 = self.restore_pool3_checkpoint(slot, seq.ckpt_slot as usize)?;
                if restored_pool3 {
                    self.clear_non_ckpt_slot_state(slot, seq.seq_id);
                }
            }
            if !restored_pool3 && (self.slot_owner[slot] != Some(seq.seq_id) || start_pos == 0) {
                if std::mem::take(&mut self.peer_restored[slot]) && start_pos > 0 {
                    self.clear_non_ckpt_slot_state(slot, seq.seq_id);
                } else {
                    self.reset_slot_state(slot, seq.seq_id)?;
                }
            }

            if seq.ckpt_slot >= 0 && seq.ckpt_offset > 0 {
                let cslot = seq.ckpt_slot as usize;
                let end_i = seq.context_len as i32;
                let start_i = start_pos as i32;
                if seq.ckpt_offset == end_i {
                    boundary_saves.push((slot, cslot, end_i));
                } else if seq.ckpt_offset > start_i && seq.ckpt_offset < end_i {
                    self.pool3_bank
                        .ensure_slot(&self.runtime, &self.stream, cslot)?;
                    h_mid_ckpt_rel[s_idx] = seq.ckpt_offset - start_i;
                    h_mid_ckpt_slots[s_idx] = seq.ckpt_slot;
                    mid_commits.push((cslot, seq.ckpt_offset));
                }
            }

            h_st.push(slot as i32);
            h_prev.push(seq.prev_accepted_slot_idx as i32);
            h_seq_kv.push(seq.context_len as i32);
            state_indices.push(slot);
            row_offsets.push(h_tok.len());
            start_positions.push(start_pos);
            max_seq_tokens = max_seq_tokens.max(slen);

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
                h_tok.push(tok as i32);
                h_pos.push(pos);
                if any_nonzero_mrope_delta {
                    h_rope_pos.push(crate::rope_pos_with_delta(pos, seq.mrope_position_delta));
                }
                h_sm.push(dcp_slot);
                h_t2r.push(slot as i32);
                let local_vis = compute_q38_dcp_local_vis_len(pos, self.dcp, self.dcp_rank);
                h_vis.push(local_vis);
                max_global_vis = max_global_vis.max((pos + 1).max(1) as usize);
                if seq.is_prefill || j == 0 {
                    self.seq_seen_tokens[slot].insert(tok);
                }
            }
            let row_off = slot * table_width;
            for (bi, &bid) in seq.block_table.iter().enumerate().take(table_width) {
                h_bt[row_off + bi] = bid;
            }
            h_cu.push(h_tok.len() as i32);
        }
        let max_vis = max_global_vis.div_ceil(self.dcp).max(1) as i32;

        let all_greedy = plan.sequences.iter().all(|s| {
            s.sampling.temperature <= 1e-5 && (s.sampling.repetition_penalty - 1.0).abs() <= 1e-5
        });
        let any_logprobs = plan.sequences.iter().any(|s| s.sampling.logprobs);
        let use_topk_extract = !all_greedy || any_logprobs;
        let compute_lse = any_logprobs && any_final;
        let has_rep_penalty = plan
            .sequences
            .iter()
            .any(|s| (s.sampling.repetition_penalty - 1.0).abs() > 1e-5);
        let lm_rows = if lm_head_all_rows {
            total_tokens
        } else {
            num_seqs
        };
        let extract_k = if !use_topk_extract {
            1usize
        } else {
            let mut k = if !all_greedy {
                plan.sequences
                    .iter()
                    .map(|s| {
                        if s.sampling.top_k > 0 {
                            (s.sampling.top_k as usize).clamp(32, 256)
                        } else {
                            Q38_STOCHASTIC_EXTRACT_K
                        }
                    })
                    .max()
                    .unwrap_or(Q38_STOCHASTIC_EXTRACT_K)
            } else {
                0usize
            };
            if any_logprobs {
                let max_top = plan
                    .sequences
                    .iter()
                    .filter(|s| s.sampling.logprobs)
                    .map(|s| s.sampling.top_logprobs as usize)
                    .max()
                    .unwrap_or(0);
                k = k.max(max_top.max(20));
            }
            k.clamp(1, 256).min(self.vocab_local)
        };

        let d_tok = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_pos = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_rope_pos = if any_nonzero_mrope_delta {
            Some(self.arena.alloc_typed::<i32>(total_tokens)?)
        } else {
            None
        };
        let d_sm = self.arena.alloc_typed::<i64>(total_tokens)?;
        let d_cu = self.arena.alloc_typed::<i32>(num_seqs + 1)?;
        let d_st = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_prev = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_t2r = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_vis = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_seq_kv = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_bt = self.arena.alloc_typed::<i32>(self.max_seq_slots * table_width)?;

        let d_out_ids = self.arena.alloc_typed::<i32>(lm_rows.max(1))?;
        let d_out_vals = self.arena.alloc_typed::<f32>(lm_rows.max(1))?;
        let d_out_tk_ids = if use_topk_extract && any_final {
            Some(self.arena.alloc_typed::<i32>(lm_rows * extract_k)?)
        } else {
            None
        };
        let d_out_tk_vals = if use_topk_extract && any_final {
            Some(self.arena.alloc_typed::<f32>(lm_rows * extract_k)?)
        } else {
            None
        };
        let d_lse_max = if compute_lse {
            Some(self.arena.alloc_typed::<f32>(lm_rows.max(1))?)
        } else {
            None
        };
        let d_lse_sum = if compute_lse {
            Some(self.arena.alloc_typed::<f32>(lm_rows.max(1))?)
        } else {
            None
        };

        let (d_pen_ids_ptr, d_pen_lens_ptr, d_pen_rps_ptr, max_pen_len) =
            if !all_greedy && has_rep_penalty && any_final {
                let mut pen_lens = vec![0i32; lm_rows];
                let mut pen_rps = vec![1.0f32; lm_rows];
                let mut pen_ids = vec![0i32; lm_rows * Q38_MAX_GPU_PENALTY_LEN];
                for (s_idx, seq) in plan.sequences.iter().enumerate() {
                    let slot = state_indices[s_idx];
                    let rp = seq.sampling.repetition_penalty;
                    let seen: Vec<i32> = if (rp - 1.0).abs() > 1e-5 {
                        self.seq_seen_tokens[slot]
                            .iter()
                            .take(Q38_MAX_GPU_PENALTY_LEN)
                            .map(|&t| t as i32)
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let rows_for_seq = if lm_head_all_rows {
                        row_offsets[s_idx]..row_offsets[s_idx] + seq.token_ids.len()
                    } else {
                        s_idx..s_idx + 1
                    };
                    for r in rows_for_seq {
                        pen_rps[r] = rp;
                        pen_lens[r] = seen.len() as i32;
                        if !seen.is_empty() {
                            let dst = r * Q38_MAX_GPU_PENALTY_LEN;
                            pen_ids[dst..dst + seen.len()].copy_from_slice(&seen);
                        }
                    }
                }
                let dp_ids = self.arena.alloc_typed::<i32>(lm_rows * Q38_MAX_GPU_PENALTY_LEN)?;
                let dp_lens = self.arena.alloc_typed::<i32>(lm_rows)?;
                let dp_rps = self.arena.alloc_typed::<f32>(lm_rows)?;
                unsafe {
                    self.runtime.memcpy_h2d_async(
                        dp_ids.as_mut_ptr(),
                        bytemuck::cast_slice(&pen_ids),
                        &self.stream,
                    )?;
                    self.runtime.memcpy_h2d_async(
                        dp_lens.as_mut_ptr(),
                        bytemuck::cast_slice(&pen_lens),
                        &self.stream,
                    )?;
                    self.runtime.memcpy_h2d_async(
                        dp_rps.as_mut_ptr(),
                        bytemuck::cast_slice(&pen_rps),
                        &self.stream,
                    )?;
                }
                (
                    dp_ids.as_ptr() as *const i32,
                    dp_lens.as_ptr() as *const i32,
                    dp_rps.as_ptr() as *const f32,
                    Q38_MAX_GPU_PENALTY_LEN as i32,
                )
            } else {
                (std::ptr::null(), std::ptr::null(), std::ptr::null(), 0)
            };

        // `#2032` pre-allocated persistent eager aux/MTP hidden buffers (zero lockless
        // hot-path `alloc_device`); capture `d_mtp_hidden` on BOTH intermediate & final prefill
        // chunks so MTP4 builds full prompt KV context via 2-stage KV-only prefill!
        self.ensure_eager_aux_capacity(total_tokens)?;
        let d_dspark_aux_mut: *mut c_void = if !self.spec_drafter.needs_dspark_aux() {
            std::ptr::null_mut()
        } else if let Some(ref b) = self.eager_dspark_aux {
            b.raw_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        let d_mtp_hidden_mut: *mut c_void = if !self.spec_drafter.needs_mtp_hidden() {
            std::ptr::null_mut()
        } else if let Some(ref b) = self.eager_mtp_hidden {
            b.raw_mut_ptr()
        } else {
            std::ptr::null_mut()
        };

        let h_mrope_base_pos = if any_nonzero_mrope_delta {
            &h_rope_pos
        } else {
            &h_pos
        };
        let (d_mrope_pos_3d_ptr, d_mrope_cos_sin_ptr) =
            if let Some(flat_3d) =
                q38_build_step_mrope_3d_positions(plan, h_mrope_base_pos, &row_offsets)?
            {
                let max_p = flat_3d.iter().copied().max().unwrap_or(0).max(0) as usize + 1;
                let cache_ptr = self.ensure_mrope_cos_sin_cache(max_p)?;
                let d_m = self.arena.alloc_typed::<i32>(flat_3d.len())?;
                unsafe {
                    self.runtime.memcpy_h2d_async(
                        d_m.as_mut_ptr(),
                        bytemuck::cast_slice(&flat_3d),
                        &self.stream,
                    )?;
                }
                (d_m.as_ptr() as *const i32, cache_ptr)
            } else {
                (std::ptr::null(), std::ptr::null())
            };

        // Pack & upload step metadata via pinned buffer.
        let b_tok = total_tokens * 4;
        let b_pos = total_tokens * 4;
        let b_rope_pos = if any_nonzero_mrope_delta {
            total_tokens * 4
        } else {
            0
        };
        let b_sm = total_tokens * 8;
        let b_cu = (num_seqs + 1) * 4;
        let b_st = num_seqs * 4;
        let b_prev = num_seqs * 4;
        let b_t2r = total_tokens * 4;
        let b_vis = total_tokens * 4;
        let b_seq_kv = num_seqs * 4;
        let b_bt = self.max_seq_slots * table_width * 4;
        let align8 = |x: usize| (x + 7) & !7;
        let mut off = 0usize;
        let o_tok = off; off = align8(off + b_tok);
        let o_pos = off; off = align8(off + b_pos);
        let o_rope_pos = off; off = align8(off + b_rope_pos);
        let o_sm = off; off = align8(off + b_sm);
        let o_cu = off; off = align8(off + b_cu);
        let o_st = off; off = align8(off + b_st);
        let o_prev = off; off = align8(off + b_prev);
        let o_t2r = off; off = align8(off + b_t2r);
        let o_vis = off; off = align8(off + b_vis);
        let o_seq_kv = off; off = align8(off + b_seq_kv);
        let o_bt = off; off = align8(off + b_bt);

        self.eager_pins.ensure_cap(&self.runtime, off)?;
        {
            let m = self.eager_pins.meta_buf.as_mut_slice();
            m[o_tok..o_tok + b_tok].copy_from_slice(bytemuck::cast_slice(&h_tok));
            m[o_pos..o_pos + b_pos].copy_from_slice(bytemuck::cast_slice(&h_pos));
            if b_rope_pos > 0 {
                m[o_rope_pos..o_rope_pos + b_rope_pos]
                    .copy_from_slice(bytemuck::cast_slice(&h_rope_pos));
            }
            m[o_sm..o_sm + b_sm].copy_from_slice(bytemuck::cast_slice(&h_sm));
            m[o_cu..o_cu + b_cu].copy_from_slice(bytemuck::cast_slice(&h_cu));
            m[o_st..o_st + b_st].copy_from_slice(bytemuck::cast_slice(&h_st));
            m[o_prev..o_prev + b_prev].copy_from_slice(bytemuck::cast_slice(&h_prev));
            m[o_t2r..o_t2r + b_t2r].copy_from_slice(bytemuck::cast_slice(&h_t2r));
            m[o_vis..o_vis + b_vis].copy_from_slice(bytemuck::cast_slice(&h_vis));
            m[o_seq_kv..o_seq_kv + b_seq_kv].copy_from_slice(bytemuck::cast_slice(&h_seq_kv));
            m[o_bt..o_bt + b_bt].copy_from_slice(bytemuck::cast_slice(&h_bt));
        }
        unsafe {
            let m = self.eager_pins.meta_buf.as_slice();
            self.runtime
                .memcpy_h2d_async(d_tok.as_mut_ptr(), &m[o_tok..o_tok + b_tok], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_pos.as_mut_ptr(), &m[o_pos..o_pos + b_pos], &self.stream)?;
            if let Some(ref d_rp) = d_rope_pos {
                self.runtime.memcpy_h2d_async(
                    d_rp.as_mut_ptr(),
                    &m[o_rope_pos..o_rope_pos + b_rope_pos],
                    &self.stream,
                )?;
            }
            self.runtime
                .memcpy_h2d_async(d_sm.as_mut_ptr(), &m[o_sm..o_sm + b_sm], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_cu.as_mut_ptr(), &m[o_cu..o_cu + b_cu], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_st.as_mut_ptr(), &m[o_st..o_st + b_st], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_prev.as_mut_ptr(), &m[o_prev..o_prev + b_prev], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_t2r.as_mut_ptr(), &m[o_t2r..o_t2r + b_t2r], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_vis.as_mut_ptr(), &m[o_vis..o_vis + b_vis], &self.stream)?;
            self.runtime.memcpy_h2d_async(
                d_seq_kv.as_mut_ptr(),
                &m[o_seq_kv..o_seq_kv + b_seq_kv],
                &self.stream,
            )?;
            self.runtime
                .memcpy_h2d_async(d_bt.as_mut_ptr(), &m[o_bt..o_bt + b_bt], &self.stream)?;
        }

        let d_rope_pos_ptr = d_rope_pos
            .as_ref()
            .map(|b| b.as_ptr() as *const i32)
            .unwrap_or(d_pos.as_ptr() as *const i32);

        let view = Q38StepView {
            total_tokens,
            num_seqs,
            max_seq_tokens,
            table_width,
            max_vis,
            is_all_single_token,
            is_spec_verify,
            has_prefill,
            in_cuda_graph: false,
            compute_lm_head: any_final,
            lm_head_all_rows,
            use_topk_extract,
            compute_lse,
            extract_k,
            d_token_ids: d_tok.as_ptr() as *const i32,
            d_positions: d_pos.as_ptr() as *const i32,
            d_rope_positions: d_rope_pos_ptr,
            d_slot_mapping: d_sm.as_ptr() as *const i64,
            d_cu_seqlens: d_cu.as_ptr() as *const i32,
            d_state_indices: d_st.as_ptr() as *const i32,
            d_prev_accepted_slots: d_prev.as_ptr() as *const i32,
            d_token_to_req: d_t2r.as_ptr() as *const i32,
            d_token_vis_lens: d_vis.as_ptr() as *const i32,
            d_seq_lens_kv: d_seq_kv.as_ptr() as *const i32,
            d_block_table: d_bt.as_ptr() as *const i32,
            d_dspark_aux: d_dspark_aux_mut,
            d_mtp_hidden: d_mtp_hidden_mut,
            d_out_ids: d_out_ids.as_mut_ptr() as *mut i32,
            d_out_vals: d_out_vals.as_mut_ptr() as *mut f32,
            d_out_topk_ids: d_out_tk_ids
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut i32)
                .unwrap_or(std::ptr::null_mut()),
            d_out_topk_vals: d_out_tk_vals
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut f32)
                .unwrap_or(std::ptr::null_mut()),
            d_lse_max: d_lse_max
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut f32)
                .unwrap_or(std::ptr::null_mut()),
            d_lse_sum_exp: d_lse_sum
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut f32)
                .unwrap_or(std::ptr::null_mut()),
            d_penalty_token_ids: d_pen_ids_ptr,
            d_penalty_lens: d_pen_lens_ptr,
            d_rep_penalties: d_pen_rps_ptr,
            max_penalty_len: max_pen_len,
            d_mrope_pos_3d: d_mrope_pos_3d_ptr,
            d_mrope_cos_sin: d_mrope_cos_sin_ptr,
        };
        let eager_meta = Q38EagerMeta {
            plan,
            h_cu_seqlens: &h_cu,
            h_state_indices: &h_st,
            h_prev_accepted_slots: &h_prev,
            h_token_vis_lens: &h_vis,
            h_token_to_req: &h_t2r,
            h_mid_ckpt_rel_offsets: &h_mid_ckpt_rel,
            h_mid_ckpt_slots: &h_mid_ckpt_slots,
        };

        {
            let cublas_arc = Arc::clone(&self.cublas);
            let cublas = cublas_arc
                .lock()
                .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
            unsafe {
                self.run_transformer_gpu(&cublas, &view, Some(&eager_meta))?;
            }
        }

        // Commit mid-chunk and boundary Pool3 GDN checkpoints before `!any_final` early return.
        for &(cslot, off) in &mid_commits {
            self.pool3_bank.mark_committed(cslot, off);
        }
        for &(slot, cslot, off) in &boundary_saves {
            self.save_pool3_checkpoint(slot, cslot, off)?;
        }

        if !any_final {
            let d_ctx_ptr = if self.spec_drafter.needs_dspark_aux() {
                d_dspark_aux_mut as *const c_void
            } else if self.spec_drafter.needs_mtp_hidden() {
                d_mtp_hidden_mut as *const c_void
            } else {
                std::ptr::null()
            };
            if self.spec_drafter.is_active() && !d_ctx_ptr.is_null() {
                // Synchronize transformer + reset StaticArena so `on_prefill_context` never
                // overlaps transformer arena inputs and always has the full arena available.
                self.stream.synchronize()?;
                self.arena.reset();
                let cublas_arc = Arc::clone(&self.cublas);
                let cublas = cublas_arc.lock().map_err(|_| {
                    Sm75Error::Internal("CublasHandle mutex poisoned".to_string())
                })?;
                let mut refs = SpecRuntimeRefs {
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
                    lm_head_tp: self.lm_head_tp.raw_fp16_ptr(),
                    lm_head_int8: self.lm_head_tp.as_shared_lm_head_int8(),
                    vocab_size: self.vocab_size as u32,
                    arena: &mut self.arena,
                };
                let p_slots: Vec<u32> = state_indices.iter().map(|&s| s as u32).collect();
                let p_counts: Vec<u32> =
                    plan.sequences.iter().map(|s| s.token_ids.len() as u32).collect();
                let p_tokens: Vec<u32> = plan
                    .sequences
                    .iter()
                    .flat_map(|s| s.token_ids.iter().copied())
                    .collect();
                self.spec_drafter.on_prefill_context_with_tokens(
                    &mut refs,
                    &p_slots,
                    &start_positions,
                    &p_counts,
                    d_ctx_ptr,
                    Some(&p_tokens),
                )?;
            }
            self.eager_pins.record_in_flight(&self.runtime, &self.stream)?;
            return Ok(ForwardOutput {
                emitted_tokens: vec![Vec::new(); num_seqs],
                accepted_drafts: vec![0; num_seqs],
                committed_slot_idx: vec![0; num_seqs],
                next_drafts: vec![Vec::new(); num_seqs],
                ..Default::default()
            });
        }

        let mut h_ids = vec![0i32; lm_rows];
        let mut h_vals = vec![0.0f32; lm_rows];
        let mut h_tk_ids = vec![0i32; if use_topk_extract { lm_rows * extract_k } else { 0 }];
        let mut h_tk_vals = vec![0.0f32; if use_topk_extract { lm_rows * extract_k } else { 0 }];
        let mut h_lse_max = vec![0.0f32; if compute_lse { lm_rows } else { 0 }];
        let mut h_lse_sum = vec![0.0f32; if compute_lse { lm_rows } else { 0 }];

        unsafe {
            if use_topk_extract {
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_tk_ids),
                    d_out_tk_ids.as_ref().unwrap().as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_tk_vals),
                    d_out_tk_vals.as_ref().unwrap().as_ptr(),
                    &self.stream,
                )?;
            } else {
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_ids),
                    d_out_ids.as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_vals),
                    d_out_vals.as_ptr(),
                    &self.stream,
                )?;
            }
            if compute_lse {
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_lse_max),
                    d_lse_max.as_ref().unwrap().as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_lse_sum),
                    d_lse_sum.as_ref().unwrap().as_ptr(),
                    &self.stream,
                )?;
            }
        }
        self.stream.synchronize()?;
        self.arena.reset();

        // NOTE: Do NOT call `on_prefill_context` here — `finalize_and_propose` ->
        // `propose_after_step` -> `propose_with_probs` ingests `committed_counts` ONCE for all
        // sequences (fixing double-ingestion of final prefill chunks!).
        let d_aux = d_dspark_aux_mut as *const c_void;
        let d_mtp = d_mtp_hidden_mut as *const c_void;

        self.finalize_and_propose(
            plan,
            &state_indices,
            &row_offsets,
            &start_positions,
            lm_rows,
            lm_head_all_rows,
            use_topk_extract,
            extract_k,
            &h_ids,
            &h_vals,
            &h_tk_ids,
            &h_tk_vals,
            &h_lse_max,
            &h_lse_sum,
            d_aux,
            d_mtp,
        )
    }

    fn pool3_host_snapshot(&self, hash: u64) -> Option<(u32, std::sync::Weak<()>)> {
        self.pool3_bank.host_snapshot(hash)
    }

    fn execute_pool3_ops(&mut self, ops: &[Pool3OpKind]) -> Result<usize> {
        let mut count = 0usize;
        for op in ops {
            match op {
                Pool3OpKind::Save {
                    ckpt_slot,
                    block_hash,
                    ..
                } => {
                    // Forwarded in PreForward right before `forward_step` captures directly into
                    // `ckpt_slot`: register `block_hash` without running a redundant GPU copy!
                    if *ckpt_slot >= 0 {
                        self.pool3_bank
                            .register_slot_hash(*ckpt_slot as usize, *block_hash);
                        count += 1;
                    }
                }
                Pool3OpKind::Restore {
                    seq_id,
                    token_offset,
                    gdn_state_slot,
                    ple_state_slot: _,
                    ckpt_slot,
                    block_hash,
                    from_host_payload,
                } => {
                    if *ckpt_slot >= 0
                        && !self.pool3_bank.restore_offset_matches(
                            *ckpt_slot as usize,
                            *block_hash,
                            *token_offset,
                            *from_host_payload,
                        )
                    {
                        tracing::warn!(
                            rank = self.rank, seq_id, block_hash, ckpt_slot, token_offset, from_host_payload,
                            host_slots = self.pool3_bank.host_spill.len(),
                            host_cap = self.pool3_bank.max_host_spill_slots,
                            "Q38 Pool3 restore rejected before state copy: missing or mismatched source"
                        );
                        continue;
                    }
                    if *ckpt_slot >= 0 {
                        let slot_idx = *ckpt_slot as usize;
                        let restored = self.restore_pool3_checkpoint_with_hash(
                            Some(*block_hash), slot_idx, *gdn_state_slot, *from_host_payload,
                        )?;
                        if restored && self.pool3_bank.has_committed(slot_idx, *token_offset as i32) {
                            if *gdn_state_slot >= 0 {
                                let slot = (*gdn_state_slot as usize) % self.max_seq_slots;
                                self.clear_non_ckpt_slot_state(slot, *seq_id);
                            }
                            count += 1;
                        } else {
                            tracing::warn!(rank = self.rank, seq_id, block_hash, ckpt_slot,
                                token_offset, from_host_payload, restored,
                                resident_hash = ?self.pool3_bank.gpu_slot_hashes.get(slot_idx).copied().flatten(),
                                resident_offset = ?self.pool3_bank.committed_offset.get(slot_idx).copied().flatten(),
                                host_slots = self.pool3_bank.host_spill.len(),
                                host_cap = self.pool3_bank.max_host_spill_slots,
                                "Q38 Pool3 restore rejected");
                        }
                    }
                }
                Pool3OpKind::Evict {
                    ckpt_slot,
                    block_hash,
                } => {
                    if *ckpt_slot >= 0 {
                        if self.evict_pool3_checkpoint_with_hash(
                            Some(*block_hash),
                            *ckpt_slot as usize,
                        )? {
                            count += 1;
                        }
                    }
                }
            }
        }
        Ok(count)
    }

    fn active_prefix(
        &mut self,
        key: &str,
        tokens: u32,
        blocks: &[i32],
        state: i32,
        _swa: i32,
        checkpoint: bool,
        publish: bool,
    ) -> Result<bool> {
        let Some(copy) = &self.active_copy else {
            return Ok(false);
        };
        let mut layout = crate::peer_kv::Layout::default();
        if state < 0 {
            return Ok(false);
        }
        let slot = state as usize;
        if checkpoint {
            if !publish || !self.pool3_bank.has_committed(slot, tokens as i32) {
                return Ok(false);
            }
        } else if slot >= self.max_seq_slots {
            return Ok(false);
        }
        let row = match self.kv_dtype {
            KvCacheDType::Fp16 => self.meta.head_dim * 2,
            KvCacheDType::Fp8 => self.meta.head_dim,
            KvCacheDType::Nvfp4 => 144,
        };
        let page = QWEN38_PAGE_SIZE * self.attn_kv_heads * row;
        for pool in &self.kv_pools {
            layout.pages(&pool.k_cache, blocks, page)?;
            layout.pages(&pool.v_cache, blocks, page)?;
        }
        let ssm = self.pool3_bank.ssm_slot_bytes();
        let conv = self.pool3_bank.conv_slot_bytes();
        for (i, pool) in self.gdn_pools.iter().enumerate() {
            if checkpoint {
                layout.slice(&self.pool3_bank.gdn_ssm[i], slot * ssm, ssm)?;
                layout.slice(&self.pool3_bank.gdn_conv[i], slot * conv, conv)?;
            } else {
                layout.slice(&pool.ssm_state, slot * self.max_spec_slots * ssm, ssm)?;
                layout.slice(
                    &pool.conv_state,
                    slot * self.gdn_conv_state_len * self.gdn_conv_ch * 2,
                    conv,
                )?;
            }
        }

        // SAFETY: the checked live or checkpoint slot and pages belong to this runner.
        let hit = unsafe { copy.transfer(&self.stream, key, tokens, layout, publish)? };
        if hit && !publish {
            self.slot_uploaded_bt_len[slot] = 0;
            self.peer_restored[slot] = true;
        }
        Ok(hit)
    }

    fn execute_kv_block_dma(&mut self, ops: &[KvBlockDmaOp]) -> Result<Vec<usize>> {
        if ops.is_empty() {
            return Ok(Vec::new());
        }
        self.runtime.set_device(self.device_id)?;
        let kv_row_bytes: usize = match self.kv_dtype {
            KvCacheDType::Fp16 => self.meta.head_dim * 2,
            KvCacheDType::Fp8 => self.meta.head_dim,
            KvCacheDType::Nvfp4 => 144,
        };
        let one_kv_block = QWEN38_PAGE_SIZE * self.attn_kv_heads * kv_row_bytes;
        let payload_per_rank = Qwen38FullGpuRunner::kv_block_payload_bytes_per_rank(self);
        let mut copied_per_op = Vec::with_capacity(ops.len());
        let mut any_copied = false;

        if let Some(copy) = &self.peer_copy {
            copy.begin(&self.stream)?;
        }
        while copied_per_op.len() < ops.len() {
            let op = &ops[copied_per_op.len()];
            if op.gpu_block_id < 0 || op.host_ptr_addr == 0 || payload_per_rank == 0 {
                copied_per_op.push(0);
                continue;
            }
            let bid = op.gpu_block_id as usize;
            if (bid as u64) >= self.num_kv_blocks {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Qwen38 KvBlockDmaOp gpu_block_id={bid} >= num_kv_blocks={}",
                    self.num_kv_blocks
                )));
            }
            let rank_base =
                compute_rank_kv_dma_offset(self.rank, self.tp, payload_per_rank, op.byte_len)?;

            if let Some(copy) = &self.peer_copy {
                // SAFETY: the block index and rank payload were validated above.
                let transferred = unsafe {
                    let segments = self.kv_pools.iter().flat_map(|pool| {
                        let segment = |buf: &DeviceBuffer, len: usize| {
                            (
                                buf.raw_mut_ptr()
                                    .cast::<u8>()
                                    .add(op.gpu_block_id as usize * len),
                                len,
                            )
                        };
                        let kv = [
                            segment(&pool.k_cache, one_kv_block),
                            segment(&pool.v_cache, one_kv_block),
                        ];
                        kv.into_iter()
                    });
                    copy.transfer(
                        &ops[copied_per_op.len()..],
                        payload_per_rank,
                        self.num_kv_blocks,
                        segments,
                    )?
                };
                if transferred > 0 {
                    any_copied = true;
                    copied_per_op.resize(copied_per_op.len() + transferred, payload_per_rank);
                    continue;
                }
            }
            let mut host_off = 0usize;
            unsafe {
                for pool in &self.kv_pools {
                    let k_dev = (pool.k_cache.as_ptr() as *const u8).add(bid * one_kv_block);
                    let v_dev = (pool.v_cache.as_ptr() as *const u8).add(bid * one_kv_block);
                    match op.direction {
                        KvDmaDirection::GpuToCpu => {
                            let h_k = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_d2h_async(h_k, k_dev as *const c_void, &self.stream)?;
                            host_off += one_kv_block;
                            let h_v = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_d2h_async(h_v, v_dev as *const c_void, &self.stream)?;
                            host_off += one_kv_block;
                        }
                        KvDmaDirection::CpuToGpu => {
                            let h_k = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_h2d_async(k_dev as *mut c_void, h_k, &self.stream)?;
                            host_off += one_kv_block;
                            let h_v = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_h2d_async(v_dev as *mut c_void, h_v, &self.stream)?;
                            host_off += one_kv_block;
                        }
                    }
                }
            }
            any_copied = true;
            copied_per_op.push(host_off);
        }

        if let Some(copy) = &self.peer_copy {
            copy.finish(&self.stream)?;
        }
        if any_copied {
            self.stream.synchronize()?;
        }
        Ok(copied_per_op)
    }

    fn kv_block_payload_bytes_per_rank(&self) -> usize {
        Qwen38FullGpuRunner::kv_block_payload_bytes_per_rank(self)
    }

    fn set_grammar_mask_hook(&mut self, hook: Option<&GrammarMaskHook>) -> Result<()> {
        self.grammar_mask_hook = hook.filter(|h| h.has_any_mask()).cloned();
        Ok(())
    }

    fn pack_cache_status(&self) -> Option<PackCacheStatus> {
        Some(self.pack_cache_status.clone())
    }
}
