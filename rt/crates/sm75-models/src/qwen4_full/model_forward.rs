use super::*;

impl ModelForward for Qwen4FullGpuRunner {
    fn geometry(&self) -> &ModelGeometry {
        &self.geom
    }

    fn execution_stream_raw(&self) -> Option<*mut c_void> {
        Some(self.stream.raw())
    }

    fn supports_decode_cuda_graph(&self) -> bool {
        true
    }

    fn warmup_for_cuda_graph(&mut self) -> Result<()> {
        self.runtime.set_device(self.device_id)?;
        let cublas_arc = Arc::clone(&self.cublas);
        let cublas = cublas_arc.lock().map_err(|_| {
            Sm75Error::Internal("CublasHandle mutex poisoned during warmup".to_string())
        })?;
        cublas.set_stream(&self.stream)?;
        self.stream.synchronize()?;
        Ok(())
    }

    fn precapture_internal_decode_graph(&mut self, plan: &StepPlan) -> Result<u64> {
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

    fn decode_graph_bucket_key(&self, plan: &StepPlan) -> Option<usize> {
        // When Split-Verify L0 / L1..39 dual CUDA Graph is active, route into `forward_step`'s
        // zero-bubble L0 + PLE overlap + L1..39 + async `ctx_kv_graph` pipeline!
        if self.should_use_split_verify_graph(plan).is_some() {
            return None;
        }
        self.compute_base_decode_graph_bucket_key(plan)
    }

    fn prepare_decode_graph_inputs(&mut self, plan: &StepPlan) -> Result<()> {
        self.prepare_decode_graph_inputs_inner(plan, false)
    }

    fn run_decode_graph_body(&mut self, _plan: &StepPlan) -> Result<()> {
        self.run_decode_graph_body_stage(TransformerStage::Full)
    }

    fn finish_decode_graph_outputs(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        self.finish_decode_graph_outputs_inner(plan)
    }

    fn forward_step(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        if plan.sequences.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "Qwen4FullGpuRunner::forward_step called with zero sequences".to_string(),
            ));
        }

        self.runtime.set_device(self.device_id)?;
        // Zero-Bubble Split-Verify L0 / L1..39 dual CUDA Graph with PLE + `ctx_kv_graph` overlap!
        if let Some(bucket_key) = self.should_use_split_verify_graph(plan) {
            return self.run_split_verify_l0_l1_step(plan, bucket_key);
        }
        // Wait for any previous intermediate prefill chunk's pinned H2D before reusing staging!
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

        // 1. Build host metadata arrays & reset recurrent slots for any fresh/reassigned sequence.
        let any_nonzero_mrope_delta = plan.sequences.iter().any(|s| s.mrope_position_delta != 0);
        let mut h_token_ids = Vec::with_capacity(total_tokens);
        let mut h_positions = Vec::with_capacity(total_tokens);
        let mut h_positions_i64 = Vec::with_capacity(total_tokens);
        let mut h_rope_positions = if any_nonzero_mrope_delta {
            Vec::with_capacity(total_tokens)
        } else {
            Vec::new()
        };
        let mut h_rope_positions_i64 = if any_nonzero_mrope_delta {
            Vec::with_capacity(total_tokens)
        } else {
            Vec::new()
        };
        let mut h_slot_mapping = Vec::with_capacity(total_tokens);
        let mut h_dcp_slot_mapping = Vec::with_capacity(total_tokens);
        let mut h_cu_seqlens = Vec::with_capacity(num_seqs + 1);
        let mut h_state_indices = Vec::with_capacity(num_seqs);
        let mut h_prev_accepted_slots = Vec::with_capacity(num_seqs);
        let mut h_token_to_req = Vec::with_capacity(total_tokens);
        let mut h_token_vis_lens = Vec::with_capacity(total_tokens);
        let mut h_visible_blocks = Vec::with_capacity(total_tokens);
        let mut h_seq_max_vis = Vec::with_capacity(num_seqs);
        let mut state_indices_usize = Vec::with_capacity(num_seqs);
        let mut row_offsets = Vec::with_capacity(num_seqs);
        let mut start_positions = Vec::with_capacity(num_seqs);
        let mut h_mid_ckpt_rel_offsets = vec![-1i32; num_seqs];
        let mut h_mid_ckpt_slots = vec![-1i32; num_seqs];
        let mut boundary_ckpt_saves: Vec<(usize, usize, i32)> = Vec::new();
        let mut mid_ckpt_commits: Vec<(usize, i32)> = Vec::new();

        let logical_page_size = q4_logical_page_size(self.dcp);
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
        // Indexed by persistent `slot` (`0..max_seq_slots`) so `d_block_table` and `raw_k_ring`
        // share the exact same `token_to_req[t] = slot` across C=4 batch reorderings!
        let mut h_block_table = vec![-1i32; self.max_seq_slots * table_width];

        h_cu_seqlens.push(0i32);
        let mut max_vis = 1i32;
        let mut max_seq_tokens = 1usize;
        let first_len = plan.sequences[0].token_ids.len();
        let mut uniform_seq_len = true;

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
            let mut restored_from_pool3 = false;
            let has_pool3_at_start = seq.ckpt_slot >= 0
                && self
                    .pool3_bank
                    .has_committed(seq.ckpt_slot as usize, start_pos as i32);
            if should_restore_pool3_in_forward_step(
                self.slot_owner[slot],
                seq.seq_id,
                start_pos,
                seq.ckpt_slot,
                seq.ckpt_offset,
                has_pool3_at_start,
            ) {
                // Pool3 GDN + PLE prefix-hit restore skips zero-reset & prefix recomputation,
                // while explicitly clearing non-checkpoint per-slot state (raw_k_ring, seen
                // tokens, block_table upload cursor, spec drafter slot) to prevent contamination.
                restored_from_pool3 =
                    self.restore_pool3_checkpoint(slot, seq.ckpt_slot as usize)?;
                if restored_from_pool3 {
                    self.clear_non_ckpt_slot_state(slot, seq.seq_id)?;
                }
            }
            if !restored_from_pool3 && (self.slot_owner[slot] != Some(seq.seq_id) || start_pos == 0) {
                if start_pos > 0 && self.ssd_restored_slots[slot] {
                    // Preserve V5 SSD-restored Pool 3 GDN SSM+Conv & Pool 4 PLE Conv while cleanly
                    // resetting non-checkpoint per-slot state (`raw_k_ring`, `slot_owner`, etc.).
                    self.ssd_restored_slots[slot] = false;
                    self.clear_non_ckpt_slot_state(slot, seq.seq_id)?;
                } else {
                    self.reset_slot_state(slot, seq.seq_id)?;
                }
            }

            // Restore only this request's history after clearing any previous slot owner.
            for &token in &seq.penalty_prefix {
                self.seq_seen_tokens[slot].insert(token);
            }

            // Plan mid-chunk or chunk-boundary Pool3 GDN/PLE checkpoint export when requested.
            if seq.ckpt_slot >= 0 && seq.ckpt_offset > 0 {
                let cslot = seq.ckpt_slot as usize;
                let end_pos_i = seq.context_len as i32;
                let start_pos_i = start_pos as i32;
                if seq.ckpt_offset == end_pos_i {
                    boundary_ckpt_saves.push((slot, cslot, end_pos_i));
                } else if seq.ckpt_offset > start_pos_i && seq.ckpt_offset < end_pos_i {
                    self.pool3_bank
                        .ensure_slot(&self.runtime, &self.stream, cslot)?;
                    h_mid_ckpt_rel_offsets[s_idx] = seq.ckpt_offset - start_pos_i;
                    h_mid_ckpt_slots[s_idx] = seq.ckpt_slot;
                    mid_ckpt_commits.push((cslot, seq.ckpt_offset));
                }
            }

            h_state_indices.push(slot as i32);
            h_prev_accepted_slots.push(seq.prev_accepted_slot_idx as i32);
            state_indices_usize.push(slot);
            row_offsets.push(h_token_ids.len());
            start_positions.push(start_pos);
            max_seq_tokens = max_seq_tokens.max(seq_len);

            let mut seq_vis_max = 1i32;
            for (j, &tok) in seq.token_ids.iter().enumerate() {
                let pos = (start_pos + j as u32) as i32;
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
                let dcp_slot = self.compute_dcp_slot(&seq.block_table, pos, g_slot);
                h_token_ids.push(tok as i32);
                h_positions.push(pos);
                h_positions_i64.push(pos as i64);
                if any_nonzero_mrope_delta {
                    let rope_pos = crate::rope_pos_with_delta(pos, seq.mrope_position_delta);
                    h_rope_positions.push(rope_pos);
                    h_rope_positions_i64.push(rope_pos as i64);
                }
                h_slot_mapping.push(g_slot);
                h_dcp_slot_mapping.push(dcp_slot);
                h_token_to_req.push(slot as i32);
                let vis = pos + 1;
                h_token_vis_lens.push(vis);
                h_visible_blocks.push(vis / (QWEN4_QSA_COMPRESS_RATIO as i32));
                seq_vis_max = seq_vis_max.max(vis);
                max_vis = max_vis.max(vis);
                if seq.is_prefill || j == 0 {
                    self.seq_seen_tokens[slot].insert(tok);
                }
            }
            h_seq_max_vis.push(seq_vis_max);

            let row_off = slot * table_width;
            for (bi, &bid) in seq.block_table.iter().enumerate().take(table_width) {
                h_block_table[row_off + bi] = bid;
            }
            h_cu_seqlens.push(h_token_ids.len() as i32);
        }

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
        let lm_rows = if lm_head_all_rows { total_tokens } else { num_seqs };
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
                            GPU_STOCHASTIC_EXTRACT_K
                        }
                    })
                    .max()
                    .unwrap_or(GPU_STOCHASTIC_EXTRACT_K)
            } else {
                0usize
            };
            if any_logprobs {
                let max_top_lp = plan
                    .sequences
                    .iter()
                    .filter(|s| s.sampling.logprobs)
                    .map(|s| s.sampling.top_logprobs as usize)
                    .max()
                    .unwrap_or(0);
                k = k.max(max_top_lp.max(20));
            }
            k.clamp(1, 256).min(self.vocab_local)
        };

        // 2. Pack all H2D metadata into growable `eager_pins.meta_buf` (safe for async chunked prefill!).
        let b_tok = total_tokens * 4;
        let b_pos = total_tokens * 4;
        let b_pos_i64 = total_tokens * 8;
        let b_rope_pos = if any_nonzero_mrope_delta {
            total_tokens * 4
        } else {
            0
        };
        let b_rope_pos_i64 = if any_nonzero_mrope_delta {
            total_tokens * 8
        } else {
            0
        };
        let b_sm = total_tokens * 8;
        let b_dcp_sm = if self.dcp > 1 { total_tokens * 8 } else { 0 };
        let b_cu = (num_seqs + 1) * 4;
        let b_st = num_seqs * 4;
        let b_prev = num_seqs * 4;
        let b_t2r = total_tokens * 4;
        let b_vis = total_tokens * 4;
        let b_vis_blk = total_tokens * 4;
        let b_bt = self.max_seq_slots * table_width * 4;
        let b_pen_len = if !all_greedy && has_rep_penalty { lm_rows * 4 } else { 0 };
        let b_pen_rp = if !all_greedy && has_rep_penalty { lm_rows * 4 } else { 0 };
        let b_pen_ids = if !all_greedy && has_rep_penalty {
            lm_rows * MAX_GPU_PENALTY_LEN * 4
        } else {
            0
        };

        let align8 = |x: usize| (x + 7) & !7;
        let mut off = 0usize;
        let o_tok = off; off = align8(off + b_tok);
        let o_pos = off; off = align8(off + b_pos);
        let o_pos_i64 = off; off = align8(off + b_pos_i64);
        let o_rope_pos = off; off = align8(off + b_rope_pos);
        let o_rope_pos_i64 = off; off = align8(off + b_rope_pos_i64);
        let o_sm = off; off = align8(off + b_sm);
        let o_dcp_sm = off; off = align8(off + b_dcp_sm);
        let o_cu = off; off = align8(off + b_cu);
        let o_st = off; off = align8(off + b_st);
        let o_prev = off; off = align8(off + b_prev);
        let o_t2r = off; off = align8(off + b_t2r);
        let o_vis = off; off = align8(off + b_vis);
        let o_vis_blk = off; off = align8(off + b_vis_blk);
        let o_bt = off; off = align8(off + b_bt);
        let o_pen_len = off; off = align8(off + b_pen_len);
        let o_pen_rp = off; off = align8(off + b_pen_rp);
        let o_pen_ids = off; off = align8(off + b_pen_ids);

        self.eager_pins.ensure_meta_cap(
            &self.runtime,
            &self.tp_sync,
            self.rank,
            self.tp,
            off,
        )?;
        {
            let m = self.eager_pins.meta_buf.as_mut_slice();
            m[o_tok..o_tok + b_tok].copy_from_slice(bytemuck::cast_slice(&h_token_ids));
            m[o_pos..o_pos + b_pos].copy_from_slice(bytemuck::cast_slice(&h_positions));
            m[o_pos_i64..o_pos_i64 + b_pos_i64]
                .copy_from_slice(bytemuck::cast_slice(&h_positions_i64));
            if b_rope_pos > 0 {
                m[o_rope_pos..o_rope_pos + b_rope_pos]
                    .copy_from_slice(bytemuck::cast_slice(&h_rope_positions));
                m[o_rope_pos_i64..o_rope_pos_i64 + b_rope_pos_i64]
                    .copy_from_slice(bytemuck::cast_slice(&h_rope_positions_i64));
            }
            m[o_sm..o_sm + b_sm].copy_from_slice(bytemuck::cast_slice(&h_slot_mapping));
            if b_dcp_sm > 0 {
                m[o_dcp_sm..o_dcp_sm + b_dcp_sm]
                    .copy_from_slice(bytemuck::cast_slice(&h_dcp_slot_mapping));
            }
            m[o_cu..o_cu + b_cu].copy_from_slice(bytemuck::cast_slice(&h_cu_seqlens));
            m[o_st..o_st + b_st].copy_from_slice(bytemuck::cast_slice(&h_state_indices));
            m[o_prev..o_prev + b_prev]
                .copy_from_slice(bytemuck::cast_slice(&h_prev_accepted_slots));
            m[o_t2r..o_t2r + b_t2r].copy_from_slice(bytemuck::cast_slice(&h_token_to_req));
            m[o_vis..o_vis + b_vis].copy_from_slice(bytemuck::cast_slice(&h_token_vis_lens));
            m[o_vis_blk..o_vis_blk + b_vis_blk]
                .copy_from_slice(bytemuck::cast_slice(&h_visible_blocks));
            m[o_bt..o_bt + b_bt].copy_from_slice(bytemuck::cast_slice(&h_block_table));

            if b_pen_ids > 0 {
                let mut pen_lens = vec![0i32; lm_rows];
                let mut pen_rps = vec![1.0f32; lm_rows];
                let mut pen_ids = vec![0i32; lm_rows * MAX_GPU_PENALTY_LEN];
                if lm_head_all_rows {
                    let mut r = 0usize;
                    for (s_idx, seq) in plan.sequences.iter().enumerate() {
                        let slot = state_indices_usize[s_idx];
                        let rp = seq.sampling.repetition_penalty;
                        let apply = (rp - 1.0).abs() > 1e-5;
                        let seen_list: Vec<i32> = if apply {
                            self.seq_seen_tokens[slot].recent_tokens_i32(MAX_GPU_PENALTY_LEN)
                        } else {
                            Vec::new()
                        };
                        for _ in 0..seq.token_ids.len() {
                            pen_rps[r] = rp;
                            pen_lens[r] = seen_list.len() as i32;
                            if !seen_list.is_empty() {
                                let dst = r * MAX_GPU_PENALTY_LEN;
                                pen_ids[dst..dst + seen_list.len()].copy_from_slice(&seen_list);
                            }
                            r += 1;
                        }
                    }
                } else {
                    for (s_idx, seq) in plan.sequences.iter().enumerate() {
                        let slot = state_indices_usize[s_idx];
                        let rp = seq.sampling.repetition_penalty;
                        pen_rps[s_idx] = rp;
                        if (rp - 1.0).abs() > 1e-5 {
                            let seen_list: Vec<i32> =
                                self.seq_seen_tokens[slot].recent_tokens_i32(MAX_GPU_PENALTY_LEN);
                            pen_lens[s_idx] = seen_list.len() as i32;
                            let dst = s_idx * MAX_GPU_PENALTY_LEN;
                            pen_ids[dst..dst + seen_list.len()].copy_from_slice(&seen_list);
                        }
                    }
                }
                m[o_pen_len..o_pen_len + b_pen_len].copy_from_slice(bytemuck::cast_slice(&pen_lens));
                m[o_pen_rp..o_pen_rp + b_pen_rp].copy_from_slice(bytemuck::cast_slice(&pen_rps));
                m[o_pen_ids..o_pen_ids + b_pen_ids].copy_from_slice(bytemuck::cast_slice(&pen_ids));
            }
        }

        // 3. Allocate step device tensors in StaticArena (note: keep spec aux in DeviceBuffer
        //    so `spec_drafter` can safely reset `self.arena` afterwards!).
        let d_token_ids = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_positions = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_positions_i64 = self.arena.alloc_typed::<i64>(total_tokens)?;
        let d_rope_positions = if b_rope_pos > 0 {
            Some(self.arena.alloc_typed::<i32>(total_tokens)?)
        } else {
            None
        };
        let d_rope_positions_i64 = if b_rope_pos_i64 > 0 {
            Some(self.arena.alloc_typed::<i64>(total_tokens)?)
        } else {
            None
        };
        let d_slot_mapping = self.arena.alloc_typed::<i64>(total_tokens)?;
        let d_dcp_slot_mapping = if self.dcp > 1 {
            Some(self.arena.alloc_typed::<i64>(total_tokens)?)
        } else {
            None
        };
        let d_cu_seqlens = self.arena.alloc_typed::<i32>(num_seqs + 1)?;
        let d_state_indices = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_prev_accepted_slots = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_token_to_req = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_token_vis_lens = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_visible_blocks = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_block_table = self.arena.alloc_typed::<i32>(self.max_seq_slots * table_width)?;

        let (d_pen_ids_ptr, d_pen_lens_ptr, d_pen_rps_ptr, max_pen_len) = if b_pen_ids > 0 {
            let dp_ids = self
                .arena
                .alloc_typed::<i32>(lm_rows * MAX_GPU_PENALTY_LEN)?;
            let dp_lens = self.arena.alloc_typed::<i32>(lm_rows)?;
            let dp_rps = self.arena.alloc_typed::<f32>(lm_rows)?;
            (
                dp_ids.as_mut_ptr(),
                dp_lens.as_mut_ptr(),
                dp_rps.as_mut_ptr(),
                MAX_GPU_PENALTY_LEN as i32,
            )
        } else {
            (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0i32,
            )
        };

        let d_out_ids = self.arena.alloc_typed::<i32>(lm_rows.max(1))?;
        let d_out_vals = self.arena.alloc_typed::<f32>(lm_rows.max(1))?;
        let d_out_topk_ids = if use_topk_extract && any_final {
            Some(self.arena.alloc_typed::<i32>(lm_rows * extract_k)?)
        } else {
            None
        };
        let d_out_topk_vals = if use_topk_extract && any_final {
            Some(self.arena.alloc_typed::<f32>(lm_rows * extract_k)?)
        } else {
            None
        };
        let d_lse_max = if compute_lse {
            Some(self.arena.alloc_typed::<f32>(lm_rows.max(1))?)
        } else {
            None
        };
        let d_lse_sum_exp = if compute_lse {
            Some(self.arena.alloc_typed::<f32>(lm_rows.max(1))?)
        } else {
            None
        };

        // `#2032`: Reuse persistent grow-only DeviceBuffers for DFlash2 / MTP4 aux hidden states
        // (ZERO per-step `cudaMalloc`/`cudaFree`!). Populate MTP4 hidden on intermediate prefill
        // chunks too so `on_prefill_context_with_tokens` keeps full chunked prefill KV continuity.
        let eager_dflash_aux_ptr = self.ensure_eager_dflash_aux(total_tokens)?;
        let eager_mtp_hidden_ptr = self.ensure_eager_mtp_hidden(total_tokens)?;

        unsafe {
            let m = self.eager_pins.meta_buf.as_slice();
            self.runtime
                .memcpy_h2d_async(d_token_ids.as_mut_ptr(), &m[o_tok..o_tok + b_tok], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_positions.as_mut_ptr(), &m[o_pos..o_pos + b_pos], &self.stream)?;
            self.runtime.memcpy_h2d_async(
                d_positions_i64.as_mut_ptr(),
                &m[o_pos_i64..o_pos_i64 + b_pos_i64],
                &self.stream,
            )?;
            if let Some(ref d_rp) = d_rope_positions {
                self.runtime.memcpy_h2d_async(
                    d_rp.as_mut_ptr(),
                    &m[o_rope_pos..o_rope_pos + b_rope_pos],
                    &self.stream,
                )?;
            }
            if let Some(ref d_rp64) = d_rope_positions_i64 {
                self.runtime.memcpy_h2d_async(
                    d_rp64.as_mut_ptr(),
                    &m[o_rope_pos_i64..o_rope_pos_i64 + b_rope_pos_i64],
                    &self.stream,
                )?;
            }
            self.runtime
                .memcpy_h2d_async(d_slot_mapping.as_mut_ptr(), &m[o_sm..o_sm + b_sm], &self.stream)?;
            if let Some(ref d_dcp) = d_dcp_slot_mapping {
                self.runtime.memcpy_h2d_async(
                    d_dcp.as_mut_ptr(),
                    &m[o_dcp_sm..o_dcp_sm + b_dcp_sm],
                    &self.stream,
                )?;
            }
            self.runtime
                .memcpy_h2d_async(d_cu_seqlens.as_mut_ptr(), &m[o_cu..o_cu + b_cu], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_state_indices.as_mut_ptr(), &m[o_st..o_st + b_st], &self.stream)?;
            self.runtime.memcpy_h2d_async(
                d_prev_accepted_slots.as_mut_ptr(),
                &m[o_prev..o_prev + b_prev],
                &self.stream,
            )?;
            self.runtime
                .memcpy_h2d_async(d_token_to_req.as_mut_ptr(), &m[o_t2r..o_t2r + b_t2r], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_token_vis_lens.as_mut_ptr(), &m[o_vis..o_vis + b_vis], &self.stream)?;
            self.runtime.memcpy_h2d_async(
                d_visible_blocks.as_mut_ptr(),
                &m[o_vis_blk..o_vis_blk + b_vis_blk],
                &self.stream,
            )?;
            self.runtime
                .memcpy_h2d_async(d_block_table.as_mut_ptr(), &m[o_bt..o_bt + b_bt], &self.stream)?;
            if b_pen_ids > 0 {
                self.runtime.memcpy_h2d_async(
                    d_pen_lens_ptr,
                    &m[o_pen_len..o_pen_len + b_pen_len],
                    &self.stream,
                )?;
                self.runtime.memcpy_h2d_async(
                    d_pen_rps_ptr,
                    &m[o_pen_rp..o_pen_rp + b_pen_rp],
                    &self.stream,
                )?;
                self.runtime.memcpy_h2d_async(
                    d_pen_ids_ptr,
                    &m[o_pen_ids..o_pen_ids + b_pen_ids],
                    &self.stream,
                )?;
            }
        }

        // P0-1 / Gate 3 Final Polish:
        // - `host_pinned_ar` + `T >= 1024` (when Ping-Pong not disabled): `use_hc_sp = false` here
        //   because the 2-Microbatch Ping-Pong path runs integrated HostPinned RS/AG HC-SP on layers 1..39 + Final!
        // - `host_pinned_ar` + `T in 128..1024` (or `SM75_PREFILL_PINGPONG=0`): `use_hc_sp = true`
        //   routed through lossless `HostPinnedAllReduceState::reduce_scatter_fp16` / `allgather_fp16`!
        let will_run_pingpong = has_prefill
            && total_tokens >= 1024
            && (self.c202_prefill_ar.is_some()
                || self.host_pinned_ar.is_some()
                || self.prefill_p2p.as_ref().is_some_and(|p| {
                    p.push_sp4_ok && resolve_prefill_hc_sp_enabled(self.switch_full_mesh)
                }))
            && !matches!(self.prefill_pingpong_mode, PrefillPingPongMode::Disabled)
            && plan.vision.is_none();
        let use_hc_sp = total_tokens >= 128
            && self.tp > 1
            && self.runtime.has_nccl()
            && self.nccl_comm.is_some()
            && !(has_prefill
                && total_tokens >= 64
                && (self.prefill_p2p.is_some()
                    || matches!(
                        self.c202_prefill_ar,
                        Some(PrefillAr2MbBackend::DirectP2pButterfly(_))
                    )))
            && !will_run_pingpong;
        let sel_width = QWEN4_QSA_OUTPUT_WIDTH as i32;

        // Optional 3D Interleaved-MRoPE position buffer & cos/sin cache for multimodal steps
        // (Contract C-203: applies 3D MRoPE cleanly on EVERY prefill chunk — including text-only
        // tail chunks where `vision_token_positions` and `patch_embeds_f16` are empty — as well
        // as mixed batches combining one multimodal chunk with concurrent text sequences).
        // Contract C-301 Bug #2: also extracts the 3D MRoPE T-axis (`flat_3d[0..total_tokens]`)
        // as I64 for `sm75_qsa_compress_store_fp16` arg 3 so compressed-K RoPE aligns with `q_idx`.
        let (d_mrope_pos_3d_ptr, d_mrope_cos_sin_ptr, d_mrope_t_i64_ptr) = if let Some(ref vb) =
            plan.vision
        {
            let mrope_len = vb.mrope_pos_ids[0].len();
            let axes_valid = mrope_len > 0
                && vb.mrope_pos_ids[1].len() == mrope_len
                && vb.mrope_pos_ids[2].len() == mrope_len
                && total_tokens > 0;
            let flat_3d_opt: Option<Vec<i32>> = if axes_valid && mrope_len == total_tokens {
                Some(flatten_mrope_3d_positions(&vb.mrope_pos_ids)?)
            } else if axes_valid && mrope_len < total_tokens {
                let target_seq = plan
                    .sequences
                    .iter()
                    .enumerate()
                    .find(|(_, s)| {
                        !s.vision_token_positions.is_empty() && s.token_ids.len() == mrope_len
                    })
                    .or_else(|| {
                        let mut matches = plan
                            .sequences
                            .iter()
                            .enumerate()
                            .filter(|(_, s)| s.is_prefill && s.token_ids.len() == mrope_len);
                        let first = matches.next();
                        if matches.next().is_none() {
                            first
                        } else {
                            None
                        }
                    });
                if let Some((s_idx, _)) = target_seq {
                    let seq_start = h_cu_seqlens[s_idx] as usize;
                    let seq_end = seq_start + mrope_len;
                    if seq_end <= total_tokens {
                        let base_pos = if any_nonzero_mrope_delta {
                            &h_rope_positions
                        } else {
                            &h_positions
                        };
                        let mut combined = [
                            base_pos.clone(),
                            base_pos.clone(),
                            base_pos.clone(),
                        ];
                        for axis in 0..3 {
                            combined[axis][seq_start..seq_end]
                                .copy_from_slice(&vb.mrope_pos_ids[axis]);
                        }
                        Some(flatten_mrope_3d_positions(&combined)?)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(flat_3d) = flat_3d_opt {
                let max_mrope_pos = flat_3d
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    .max(0) as usize
                    + 1;
                let cache_ptr = self.ensure_mrope_cos_sin_cache(max_mrope_pos)?;
                let d_mrope = self.arena.alloc_typed::<i32>(flat_3d.len())?;
                let h_mrope_t_i64 = qwen4_extract_mrope_t_axis_i64(&flat_3d, total_tokens);
                let d_mrope_t_i64 = self.arena.alloc_typed::<i64>(total_tokens)?;
                unsafe {
                    self.runtime.memcpy_h2d_async(
                        d_mrope.as_mut_ptr(),
                        bytemuck::cast_slice(&flat_3d),
                        &self.stream,
                    )?;
                    self.runtime.memcpy_h2d_async(
                        d_mrope_t_i64.as_mut_ptr(),
                        bytemuck::cast_slice(&h_mrope_t_i64),
                        &self.stream,
                    )?;
                }
                (
                    d_mrope.as_ptr() as *const i32,
                    cache_ptr,
                    d_mrope_t_i64.as_ptr() as *const i64,
                )
            } else {
                (std::ptr::null(), std::ptr::null(), std::ptr::null())
            }
        } else {
            (std::ptr::null(), std::ptr::null(), std::ptr::null())
        };

        let d_rope_positions_ptr = d_rope_positions
            .as_ref()
            .map(|b| b.as_ptr() as *const i32)
            .unwrap_or(d_positions.as_ptr() as *const i32);
        let d_rope_positions_i64_ptr = if !d_mrope_t_i64_ptr.is_null() {
            d_mrope_t_i64_ptr
        } else {
            d_rope_positions_i64
                .as_ref()
                .map(|b| b.as_ptr() as *const i64)
                .unwrap_or(std::ptr::null())
        };

        let view = StepView {
            total_tokens,
            num_seqs,
            max_seq_tokens,
            table_width,
            max_vis,
            sel_width,
            uniform_seq_len,
            is_all_single_token,
            is_spec_verify,
            has_prefill,
            in_cuda_graph: false,
            use_hc_sp,
            compute_lm_head: any_final,
            lm_head_all_rows,
            use_topk_extract,
            compute_lse,
            extract_k,
            d_token_ids: d_token_ids.as_ptr() as *const i32,
            d_positions: d_positions.as_ptr() as *const i32,
            d_positions_i64: d_positions_i64.as_ptr() as *const i64,
            d_rope_positions: d_rope_positions_ptr,
            d_rope_positions_i64: d_rope_positions_i64_ptr,
            d_slot_mapping: d_slot_mapping.as_ptr() as *const i64,
            d_dcp_slot_mapping: d_dcp_slot_mapping
                .as_ref()
                .map(|b| b.as_ptr() as *const i64)
                .unwrap_or(d_slot_mapping.as_ptr() as *const i64),
            d_cu_seqlens: d_cu_seqlens.as_ptr() as *const i32,
            d_state_indices: d_state_indices.as_ptr() as *const i32,
            d_prev_accepted_slots: d_prev_accepted_slots.as_ptr() as *const i32,
            d_token_to_req: d_token_to_req.as_ptr() as *const i32,
            d_token_vis_lens: d_token_vis_lens.as_ptr() as *const i32,
            d_visible_blocks: d_visible_blocks.as_ptr() as *const i32,
            d_block_table: d_block_table.as_ptr() as *const i32,
            d_ple_emb: std::ptr::null(),
            d_dflash_aux: eager_dflash_aux_ptr,
            d_mtp_multi_hidden: eager_mtp_hidden_ptr,
            d_out_ids: d_out_ids.as_mut_ptr() as *mut i32,
            d_out_vals: d_out_vals.as_mut_ptr() as *mut f32,
            d_out_topk_ids: d_out_topk_ids
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut i32)
                .unwrap_or(std::ptr::null_mut()),
            d_out_topk_vals: d_out_topk_vals
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut f32)
                .unwrap_or(std::ptr::null_mut()),
            d_lse_max: d_lse_max
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut f32)
                .unwrap_or(std::ptr::null_mut()),
            d_lse_sum_exp: d_lse_sum_exp
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut f32)
                .unwrap_or(std::ptr::null_mut()),
            d_penalty_token_ids: d_pen_ids_ptr as *const i32,
            d_penalty_lens: d_pen_lens_ptr as *const i32,
            d_rep_penalties: d_pen_rps_ptr as *const f32,
            max_penalty_len: max_pen_len,
            d_mrope_pos_3d: d_mrope_pos_3d_ptr,
            d_mrope_cos_sin: d_mrope_cos_sin_ptr,
        };

        let eager_meta = EagerHostMeta {
            plan,
            seq_offset: 0,
            h_cu_seqlens: &h_cu_seqlens,
            h_state_indices: &h_state_indices,
            h_prev_accepted_slots: &h_prev_accepted_slots,
            h_seq_max_vis: &h_seq_max_vis,
            h_token_vis_lens: &h_token_vis_lens,
            h_mid_ckpt_rel_offsets: &h_mid_ckpt_rel_offsets,
            h_mid_ckpt_slots: &h_mid_ckpt_slots,
        };

        if let Some(ref mut prof) = self.profiler {
            prof.reset_step();
            prof.step_start_ev.record(&self.stream)?;
        }

        {
            let cublas_arc = Arc::clone(&self.cublas);
            let cublas = cublas_arc.lock().map_err(|_| {
                Sm75Error::Internal("CublasHandle mutex poisoned".to_string())
            })?;
            unsafe {
                self.run_transformer_gpu(&cublas, &view, Some(&eager_meta))?;
            }
        }

        // Commit mid-chunk and chunk-boundary Pool3 checkpoints BEFORE any `!any_final` early return
        // so 64K chunked prefill checkpoints are immediately reusable on subsequent prefix hits!
        for &(cslot, off) in &mid_ckpt_commits {
            self.pool3_bank.mark_committed(cslot, off);
        }
        for &(slot, cslot, off) in &boundary_ckpt_saves {
            self.save_pool3_checkpoint(slot, cslot, off)?;
        }

        if let Some(ref prof) = self.profiler {
            prof.step_end_ev.record(&self.stream)?;
        }

        // Wave 1: Intermediate prefill chunk fast return — skip `lm_head` AND `stream.synchronize()`!
        // Still update DFlash2 SWA context ring if active so long chunked prompts have full context.
        if !any_final {
            if let Some(ref mut prof) = self.profiler {
                prof.step_end_ev.synchronize()?;
                prof.summarize_and_log(
                    self.rank,
                    "prefill_chunk",
                    num_seqs,
                    total_tokens,
                    max_vis,
                    true,
                )?;
            }
            if self.spec_drafter.is_active()
                && ((self.spec_drafter.needs_dflash_aux() && !eager_dflash_aux_ptr.is_null())
                    || (self.spec_drafter.needs_mtp_multi_hidden()
                        && !eager_mtp_hidden_ptr.is_null()))
            {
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
                    lm_head_tp: self.lm_head_tp.raw_weight_ptr(),
                    lm_head_int8: self.lm_head_tp.shared_int8_view(),
                    vocab_size: self.vocab_size as u32,
                    arena: &mut self.arena,
                };
                let p_slots: Vec<u32> = state_indices_usize.iter().map(|&s| s as u32).collect();
                let p_counts: Vec<u32> =
                    plan.sequences.iter().map(|s| s.token_ids.len() as u32).collect();
                if self.spec_drafter.needs_dflash_aux() && !eager_dflash_aux_ptr.is_null() {
                    self.spec_drafter.on_prefill_context(
                        &mut refs,
                        &p_slots,
                        &start_positions,
                        &p_counts,
                        eager_dflash_aux_ptr as *const c_void,
                    )?;
                }
                if self.spec_drafter.needs_mtp_multi_hidden() && !eager_mtp_hidden_ptr.is_null() {
                    let mut p_tokens = Vec::with_capacity(total_tokens);
                    for seq in &plan.sequences {
                        p_tokens.extend_from_slice(&seq.token_ids);
                    }
                    self.spec_drafter.on_prefill_context_with_tokens(
                        &mut refs,
                        &p_slots,
                        &start_positions,
                        &p_counts,
                        eager_mtp_hidden_ptr as *const c_void,
                        Some(&p_tokens),
                    )?;
                }
            }
            self.eager_pins.record_in_flight(&self.stream)?;
            return Ok(ForwardOutput {
                emitted_tokens: vec![Vec::new(); num_seqs],
                accepted_drafts: vec![0; num_seqs],
                committed_slot_idx: vec![0; num_seqs],
                next_drafts: vec![Vec::new(); num_seqs],
                ..Default::default()
            });
        }

        // 4. Read back compact argmax or GPU Top-K (+ exact LSE when requested) outputs.
        let mut local_lse_max = if compute_lse {
            vec![f32::NEG_INFINITY; lm_rows]
        } else {
            Vec::new()
        };
        let mut local_lse_sum_exp = if compute_lse {
            vec![0.0f32; lm_rows]
        } else {
            Vec::new()
        };
        let (raw_ids, raw_vals): (Vec<i32>, Vec<f32>) = if !use_topk_extract {
            let mut ids = vec![0i32; lm_rows];
            let mut vals = vec![f32::NEG_INFINITY; lm_rows];
            unsafe {
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut ids),
                    d_out_ids.as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut vals),
                    d_out_vals.as_ptr(),
                    &self.stream,
                )?;
            }
            self.stream.synchronize()?;
            (ids, vals)
        } else {
            let n = lm_rows * extract_k;
            let mut ids = vec![0i32; n];
            let mut vals = vec![f32::NEG_INFINITY; n];
            unsafe {
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut ids),
                    d_out_topk_ids.as_ref().unwrap().as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut vals),
                    d_out_topk_vals.as_ref().unwrap().as_ptr(),
                    &self.stream,
                )?;
                if compute_lse {
                    self.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut local_lse_max),
                        d_lse_max.as_ref().unwrap().as_ptr(),
                        &self.stream,
                    )?;
                    self.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut local_lse_sum_exp),
                        d_lse_sum_exp.as_ref().unwrap().as_ptr(),
                        &self.stream,
                    )?;
                }
            }
            self.stream.synchronize()?;
            (ids, vals)
        };

        let global_log_z: Option<Vec<f32>> = if compute_lse {
            Some(self.tp_sync.reduce_vocab_lse_batch(
                self.rank as u32,
                &local_lse_max,
                &local_lse_sum_exp,
            ))
        } else {
            None
        };

        if let Some(ref mut prof) = self.profiler {
            let mode = if has_prefill { "prefill" } else { "decode_eager" };
            prof.summarize_and_log(self.rank, mode, num_seqs, total_tokens, max_vis, has_prefill)?;
            if !has_prefill {
                prof.eager_decode_done = true;
            }
        }

        let d_dflash_aux_ptr = eager_dflash_aux_ptr as *const c_void;
        let d_mtp_ptr = eager_mtp_hidden_ptr as *const c_void;

        self.finalize_and_propose(
            plan,
            use_topk_extract,
            lm_rows,
            lm_head_all_rows,
            extract_k,
            &raw_ids,
            &raw_vals,
            global_log_z.as_deref(),
            &state_indices_usize,
            &row_offsets,
            &start_positions,
            d_dflash_aux_ptr,
            d_mtp_ptr,
        )
    }

    fn execute_pool3_ops(&mut self, ops: &[Pool3OpKind]) -> Result<usize> {
        let mut executed = 0usize;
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
                        executed += 1;
                    }
                }
                Pool3OpKind::Restore {
                    seq_id,
                    token_offset,
                    gdn_state_slot,
                    ple_state_slot,
                    ckpt_slot,
                    block_hash,
                    from_host_payload,
                } => {
                    if *ckpt_slot >= 0 {
                        if self.restore_pool3_checkpoint_with_hash(
                            Some(*block_hash),
                            *ckpt_slot as usize,
                            *gdn_state_slot,
                            *ple_state_slot,
                            *from_host_payload,
                        )? && self
                            .pool3_bank
                            .has_committed(*ckpt_slot as usize, *token_offset as i32)
                        {
                            if *gdn_state_slot >= 0 {
                                let slot = (*gdn_state_slot as usize) % self.max_seq_slots;
                                self.clear_non_ckpt_slot_state(slot, *seq_id)?;
                            }
                            executed += 1;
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
                            executed += 1;
                        }
                    }
                }
            }
        }
        Ok(executed)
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
            KvCacheDType::Fp16 => 256 * 2,
            KvCacheDType::Fp8 => 256,
            KvCacheDType::Nvfp4 => 144,
        };
        let page = QWEN4_QSA_PAGE_SIZE * self.qsa_kv_heads * row;
        for pool in &self.qsa_pools {
            layout.pages(&pool.k_cache, blocks, page)?;
            layout.pages(&pool.v_cache, blocks, page)?;
            if let Some(comp) = &pool.compressed_k_cache {
                let n = QWEN4_QSA_PAGE_SIZE * self.dcp / QWEN4_QSA_COMPRESS_RATIO;
                layout.pages(comp, blocks, n * pool.idx_dim * 2)?;
            }
        }
        let ssm = self.pool3_bank.gdn_ssm_slot_bytes();
        let conv = self.pool3_bank.gdn_conv_slot_bytes();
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
        if let Some(live) = &self.ple_conv_state {
            let bytes = self.pool3_bank.ple_conv_slot_bytes();
            if checkpoint {
                let Some(ple) = &self.pool3_bank.ple_conv else {
                    return Ok(false);
                };
                layout.slice(ple, slot * bytes, bytes)?;
            } else {
                layout.slice(
                    live,
                    slot * self.ple_state_buf_len * QWEN4_HC_HIDDEN * 2,
                    bytes,
                )?;
            }
        }
        // SAFETY: the checked live or checkpoint slot and pages belong to this runner.
        let hit = unsafe { copy.transfer(&self.stream, key, tokens, layout, publish)? };
        if hit && !publish {
            self.slot_uploaded_bt_len[slot] = 0;
            self.ssd_restored_slots[slot] = true;
        }
        Ok(hit)
    }

    fn execute_kv_block_dma(&mut self, ops: &[KvBlockDmaOp]) -> Result<Vec<usize>> {
        if ops.is_empty() {
            return Ok(Vec::new());
        }
        self.runtime.set_device(self.device_id)?;
        let kv_row_bytes: usize = match self.kv_dtype {
            KvCacheDType::Fp16 => 256 * 2,
            KvCacheDType::Fp8 => 256,
            KvCacheDType::Nvfp4 => 144,
        };
        let kv_one_block = QWEN4_QSA_PAGE_SIZE * self.qsa_kv_heads * kv_row_bytes;
        let comp_page_size = (QWEN4_QSA_PAGE_SIZE * self.dcp) / QWEN4_QSA_COMPRESS_RATIO;
        let payload_per_rank = Qwen4FullGpuRunner::kv_block_payload_bytes_per_rank(self);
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
                    "KvBlockDmaOp gpu_block_id={bid} >= num_kv_blocks={}",
                    self.num_kv_blocks
                )));
            }
            let rank_base =
                compute_rank_kv_dma_offset(self.rank, self.tp, payload_per_rank, op.byte_len)?;

            if let Some(copy) = &self.peer_copy {
                // SAFETY: the block index and rank payload were validated above.
                let transferred = unsafe {
                    let segments = self.qsa_pools.iter().flat_map(|pool| {
                        let segment = |buf: &DeviceBuffer, len: usize| {
                            (
                                buf.raw_mut_ptr()
                                    .cast::<u8>()
                                    .add(op.gpu_block_id as usize * len),
                                len,
                            )
                        };
                        let kv = [
                            segment(&pool.k_cache, kv_one_block),
                            segment(&pool.v_cache, kv_one_block),
                        ];
                        kv.into_iter().chain(
                            pool.compressed_k_cache
                                .iter()
                                .map(move |buf| segment(buf, comp_page_size * pool.idx_dim * 2)),
                        )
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
                for pool in &self.qsa_pools {
                    let k_dev = (pool.k_cache.as_ptr() as *const u8).add(bid * kv_one_block);
                    let v_dev = (pool.v_cache.as_ptr() as *const u8).add(bid * kv_one_block);
                    match op.direction {
                        KvDmaDirection::GpuToCpu => {
                            let h_k = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                kv_one_block,
                            );
                            self.runtime.memcpy_d2h_async(
                                h_k,
                                k_dev as *const c_void,
                                &self.stream,
                            )?;
                            host_off += kv_one_block;

                            let h_v = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                kv_one_block,
                            );
                            self.runtime.memcpy_d2h_async(
                                h_v,
                                v_dev as *const c_void,
                                &self.stream,
                            )?;
                            host_off += kv_one_block;

                            if let Some(ref comp_k) = pool.compressed_k_cache {
                                let comp_bytes = comp_page_size * pool.idx_dim * 2;
                                let c_dev =
                                    (comp_k.as_ptr() as *const u8).add(bid * comp_bytes);
                                let h_c = std::slice::from_raw_parts_mut(
                                    (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                    comp_bytes,
                                );
                                self.runtime.memcpy_d2h_async(
                                    h_c,
                                    c_dev as *const c_void,
                                    &self.stream,
                                )?;
                                host_off += comp_bytes;
                            }
                        }
                        KvDmaDirection::CpuToGpu => {
                            let h_k = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                kv_one_block,
                            );
                            self.runtime.memcpy_h2d_async(
                                k_dev as *mut c_void,
                                h_k,
                                &self.stream,
                            )?;
                            host_off += kv_one_block;

                            let h_v = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                kv_one_block,
                            );
                            self.runtime.memcpy_h2d_async(
                                v_dev as *mut c_void,
                                h_v,
                                &self.stream,
                            )?;
                            host_off += kv_one_block;

                            if let Some(ref comp_k) = pool.compressed_k_cache {
                                let comp_bytes = comp_page_size * pool.idx_dim * 2;
                                let c_dev =
                                    (comp_k.as_ptr() as *const u8).add(bid * comp_bytes);
                                let h_c = std::slice::from_raw_parts(
                                    (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                    comp_bytes,
                                );
                                self.runtime.memcpy_h2d_async(
                                    c_dev as *mut c_void,
                                    h_c,
                                    &self.stream,
                                )?;
                                host_off += comp_bytes;
                            }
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
        Qwen4FullGpuRunner::kv_block_payload_bytes_per_rank(self)
    }

    fn set_grammar_mask_hook(&mut self, hook: Option<&GrammarMaskHook>) -> Result<()> {
        self.grammar_mask_hook = hook.filter(|h| h.has_any_mask()).cloned();
        Ok(())
    }

    fn pack_cache_status(&self) -> Option<PackCacheStatus> {
        self.pack_cache_status.clone()
    }

    fn attach_shared_ssd_v5(
        &mut self,
        shared: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<()> {
        let pair = shared
            .downcast_ref::<(Arc<V5DiskPrefixStore>, Arc<V5WriteCoordinator>)>()
            .ok_or_else(|| {
                Sm75Error::InvalidConfig(
                    "Qwen4FullGpuRunner::attach_shared_ssd_v5 expected (Arc<V5DiskPrefixStore>, Arc<V5WriteCoordinator>)"
                        .to_string(),
                )
            })?;
        self.attach_ssd_prefix_cache(Arc::clone(&pair.0), Arc::clone(&pair.1));
        Ok(())
    }

    fn export_ssd_v5_checkpoint(
        &mut self,
        identity_key: &str,
        checkpoint_key: &str,
        token_len: u32,
        is_on_grid: bool,
        block_ids: &[i32],
        state_slot: i32,
        _swa_ring_slot: i32,
    ) -> Result<bool> {
        if self.ssd_coord.is_none() || state_slot == -1 {
            return Ok(false);
        }
        // Contract C-401: Decode `T1A-H3`'s `POOL3_CKPT_STATE_SLOT_BIAS = -2` sentinel
        // (`state_slot <= -2` -> `pool3_ckpt_slot = Some((-2 - state_slot) as usize)` with strict
        // `require_pool3_ckpt = true` fail-closed guard; `state_slot >= 0` preserves live-slot path).
        let (pool3_ckpt_slot, live_slot, require_pool3_ckpt) =
            if let Some(cs) = decode_pool3_ckpt_state_slot(state_slot) {
                (Some(cs), 0usize, true)
            } else if state_slot >= 0 {
                (None, state_slot as usize, false)
            } else {
                return Ok(false);
            };
        let (rank_identity, rank_key) = qwen4_v5_rank_scoped_keys(
            identity_key,
            checkpoint_key,
            self.rank,
            self.tp,
            self.dcp,
            self.kv_dtype,
        );
        let mut req_hash = (token_len as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((self.rank as u64).wrapping_add(1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        for &b in identity_key.as_bytes().iter().chain(checkpoint_key.as_bytes()) {
            req_hash = splitmix64(req_hash ^ (b as u64));
        }
        let outcome = self.export_qwen4_checkpoint_to_ssd_nonblocking(
            req_hash.max(1),
            &rank_key,
            &rank_identity,
            token_len,
            block_ids,
            pool3_ckpt_slot,
            live_slot,
            !is_on_grid,
            require_pool3_ckpt,
        )?;
        Ok(matches!(outcome, AdmitOutcome::Accepted))
    }

    fn restore_ssd_v5_checkpoint(
        &mut self,
        identity_key: &str,
        checkpoint_key: &str,
        token_len: u32,
        block_ids: &[i32],
        state_slot: i32,
        _swa_ring_slot: i32,
    ) -> Result<u32> {
        if self.ssd_store.is_none() || state_slot < 0 {
            return Ok(0);
        }
        let (rank_identity, rank_key) = qwen4_v5_rank_scoped_keys(
            identity_key,
            checkpoint_key,
            self.rank,
            self.tp,
            self.dcp,
            self.kv_dtype,
        );
        match self.restore_qwen4_checkpoint_from_ssd_inner(
            &rank_key,
            &rank_identity,
            block_ids,
            state_slot as usize,
        )? {
            Some((restored_len, _)) => Ok(if restored_len > 0 {
                restored_len
            } else {
                token_len
            }),
            None => Ok(0),
        }
    }
}
