//! `ModelForward` trait implementation and CUDA graph dispatch for `MuseGlimmerGpuRunner`.
use super::*;

impl MuseGlimmerGpuRunner {
    fn forward_step_single_chunk(
        &mut self,
        plan: &StepPlan,
        aux_tok_offset: usize,
        aux_total_cap: usize,
    ) -> Result<ForwardOutput> {
        let step_start = Instant::now();
        self.runtime.set_device(self.device_id)?;
        self.eager_pins.wait_ready()?;
        self.arena.reset();

        let num_seqs = plan.sequences.len();
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        if total_tokens == 0 {
            return Err(Sm75Error::InvalidConfig(
                "StepPlan chunk has zero total tokens".to_string(),
            ));
        }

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

        let table_width = plan
            .sequences
            .iter()
            .map(|s| {
                (s.context_len as usize)
                    .div_ceil(MUSE_PAGE_SIZE)
                    .max(s.block_table.len())
            })
            .max()
            .unwrap_or(1)
            .max(1);

        let mut h_tok = Vec::with_capacity(total_tokens);
        let mut h_pos = Vec::with_capacity(total_tokens);
        let mut h_verify_seq_lens = Vec::with_capacity(total_tokens);
        let mut h_swa_tok = Vec::with_capacity(total_tokens);
        let mut h_tok_seq_idx = Vec::with_capacity(total_tokens);
        let mut h_glob_slot = Vec::with_capacity(total_tokens);
        let mut h_cu = Vec::with_capacity(num_seqs + 1);
        let mut h_seq_lens = Vec::with_capacity(num_seqs);
        let mut h_seq_swa = Vec::with_capacity(num_seqs);
        let mut h_bt = vec![-1i32; num_seqs * table_width];
        let mut swa_slots = Vec::with_capacity(num_seqs);
        let mut row_offsets = Vec::with_capacity(num_seqs);
        let mut seq_start_positions = Vec::with_capacity(num_seqs);
        let mut seq_start_positions_u32 = Vec::with_capacity(num_seqs);
        let mut seq_end_positions = Vec::with_capacity(num_seqs);

        h_cu.push(0i32);
        let mut max_q_len = 1usize;
        let mut needs_expanded_swa = false;
        let mut max_live_swa_span = 0usize;
        let window_left_u = self.meta.sliding_window.saturating_sub(1);

        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let swa_slot = self.resolve_seq_swa_slot(s_idx, seq)?;
            let slen = seq.token_ids.len();
            let start_pos = seq.context_len.saturating_sub(slen as u32);
            let start_u = start_pos as usize;
            let end_u = seq.context_len as usize;
            if self.slot_owner[swa_slot] != Some(seq.seq_id) || start_pos == 0 {
                let prev_owner = self.slot_owner[swa_slot];
                self.slot_owner[swa_slot] = Some(seq.seq_id);
                self.seq_seen_tokens[swa_slot].clear();
                for &tok in &seq.penalty_prefix { self.seq_seen_tokens[swa_slot].insert(tok); }
                if let Some(ref mut drafter) = self.dflash2 {
                    drafter.reset_seq_slot(swa_slot as u32);
                    if let Some(old_id) = prev_owner {
                        if old_id != seq.seq_id && old_id != 0 {
                            drafter.adaptive_controller_mut().remove_seq(old_id);
                        }
                    }
                    if seq.seq_id != 0 {
                        drafter.adaptive_controller_mut().reset_seq(seq.seq_id);
                    }
                }
            }
            if !self.meta.is_swa_ring_write_wrap_safe(start_u, slen) {
                needs_expanded_swa = true;
                let live_span = end_u.saturating_sub(start_u.saturating_sub(window_left_u));
                max_live_swa_span = max_live_swa_span.max(live_span);
            }
            swa_slots.push(swa_slot);
            row_offsets.push(h_tok.len());
            seq_start_positions.push(start_u);
            seq_start_positions_u32.push(start_pos);
            seq_end_positions.push(end_u);
            h_seq_lens.push(seq.context_len as i32);
            h_seq_swa.push(swa_slot as i32);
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
                h_tok.push(tok as i32);
                h_pos.push(pos);
                h_verify_seq_lens.push(muse_verify_token_seq_len(pos));
                h_swa_tok.push(swa_slot as i32);
                h_tok_seq_idx.push(s_idx as i32);
                h_glob_slot.push(g_slot);
                if seq.is_prefill || j == 0 {
                    self.seq_seen_tokens[swa_slot].insert(tok);
                }
            }
            let row_off = s_idx * table_width;
            for (bi, &bid) in seq.block_table.iter().enumerate().take(table_width) {
                h_bt[row_off + bi] = bid;
            }
            h_cu.push(h_tok.len() as i32);
        }

        let swa_expanded_ring_cap = if needs_expanded_swa {
            max_live_swa_span
                .max(max_q_len)
                .next_power_of_two()
                .max(self.swa_ring_cap)
        } else {
            0usize
        };

        let all_greedy = plan.sequences.iter().all(|s| {
            s.sampling.temperature <= 1e-5 && (s.sampling.repetition_penalty - 1.0).abs() <= 1e-5
        });
        let any_logprobs = plan.sequences.iter().any(|s| s.sampling.logprobs);
        let has_rep_penalty = plan
            .sequences
            .iter()
            .any(|s| (s.sampling.repetition_penalty - 1.0).abs() > 1e-5);
        let compute_lse_host_softcap = (any_logprobs || has_rep_penalty) && any_final;
        let use_topk_extract = !all_greedy || any_logprobs || has_rep_penalty;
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
                            (s.sampling.top_k as usize).clamp(32, MUSE_STOCHASTIC_EXTRACT_K)
                        } else {
                            MUSE_STOCHASTIC_EXTRACT_K
                        }
                    })
                    .max()
                    .unwrap_or(MUSE_STOCHASTIC_EXTRACT_K)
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
            k.clamp(1, MUSE_STOCHASTIC_EXTRACT_K)
                .min(self.shard.vocab_local)
        };

        // Contiguous Q extraction index table for T > 1.
        let q_chunk_w = self.graph_io.q_extract_chunk_width;
        let q_chunks_per_tok = self.shard.q_dim_local / q_chunk_w;
        let stride_chunks_per_tok = self.shard.qkv_gate_dim_local / q_chunk_w;
        let q_total_chunks = total_tokens * q_chunks_per_tok;
        let mut h_q_idx = Vec::with_capacity(if total_tokens > 1 { q_total_chunks } else { 1 });
        if total_tokens > 1 {
            for t in 0..total_tokens {
                for c in 0..q_chunks_per_tok {
                    h_q_idx.push((t * stride_chunks_per_tok + c) as i32);
                }
            }
        } else {
            h_q_idx.push(0i32);
        }
        let h_q_cnt = [q_total_chunks as u32];

        let uniform_verify_m = muse_compute_uniform_verify_m(plan);
        let use_split_kv_decode =
            !needs_expanded_swa && total_tokens <= MUSE_MAX_DECODE_GRAPH_TOKENS;
        let need_tok_bt = use_split_kv_decode
            && uniform_verify_m == 0
            && !(is_all_single_token && total_tokens == num_seqs);
        let mut h_tok_bt = if need_tok_bt {
            vec![-1i32; total_tokens * table_width]
        } else {
            Vec::new()
        };
        if need_tok_bt {
            for (s_idx, seq) in plan.sequences.iter().enumerate() {
                let r0 = row_offsets[s_idx];
                let slen = seq.token_ids.len();
                let src = &h_bt[s_idx * table_width..(s_idx + 1) * table_width];
                for j in 0..slen {
                    let dst_off = (r0 + j) * table_width;
                    h_tok_bt[dst_off..dst_off + table_width].copy_from_slice(src);
                }
            }
        }

        let d_tok = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_pos = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_verify_sl = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_swa_tok = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_tok_seq = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_glob_slot = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_cu = self.arena.alloc_typed::<i32>(num_seqs + 1)?;
        let d_seq_lens = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_seq_swa = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_bt = self.arena.alloc_typed::<i32>(num_seqs * table_width)?;
        let d_tok_bt = if need_tok_bt {
            Some(self.arena.alloc_typed::<i32>(total_tokens * table_width)?)
        } else {
            None
        };
        let d_q_idx = self.arena.alloc_typed::<i32>(h_q_idx.len())?;
        let d_q_cnt = self.arena.alloc_typed::<u32>(1)?;

        let is_long_ctx = plan
            .sequences
            .iter()
            .any(|s| s.context_len as usize >= MUSE_LONG_CTX_SPLIT_THRESHOLD);
        let split_bytes = if use_split_kv_decode {
            let max_eff = muse_fa2_verify_decode_splits(total_tokens, self.num_sms, false)
                .max(muse_fa2_verify_decode_splits(
                    total_tokens,
                    self.num_sms,
                    is_long_ctx,
                )) as usize;
            sm75_fa2_d128_decode_scratch_bytes_56sm(total_tokens, self.shard.q_local, max_eff)
                .max(256)
        } else {
            256
        };
        let d_split_scratch = self.arena.alloc(split_bytes)?;

        let d_out_ids = self.arena.alloc_typed::<i32>(lm_rows.max(1))?;
        let d_out_vals = self.arena.alloc_typed::<f32>(lm_rows.max(1))?;
        let d_out_tk_ids = if use_topk_extract && any_final && !compute_lse_host_softcap {
            Some(self.arena.alloc_typed::<i32>(lm_rows * extract_k)?)
        } else {
            None
        };
        let d_out_tk_vals = if use_topk_extract && any_final && !compute_lse_host_softcap {
            Some(self.arena.alloc_typed::<f32>(lm_rows * extract_k)?)
        } else {
            None
        };
        let d_dflash_base = self.ensure_eager_dflash_aux(aux_total_cap.max(total_tokens))?;
        let d_dflash_aux_ptr = if d_dflash_base.is_null() {
            std::ptr::null_mut()
        } else {
            let row_bytes = MUSE_DFLASH2_TARGET_LAYERS.len() * self.meta.hidden_size * 2;
            unsafe { (d_dflash_base as *mut u8).add(aux_tok_offset * row_bytes) as *mut c_void }
        };

        // Pack & upload step metadata via pinned buffer.
        let b_tok = total_tokens * 4;
        let b_pos = total_tokens * 4;
        let b_vsl = total_tokens * 4;
        let b_swa_tok = total_tokens * 4;
        let b_tseq = total_tokens * 4;
        let b_glob = total_tokens * 4;
        let b_cu = (num_seqs + 1) * 4;
        let b_sl = num_seqs * 4;
        let b_ss = num_seqs * 4;
        let b_bt = num_seqs * table_width * 4;
        let b_tok_bt = h_tok_bt.len() * 4;
        let b_qidx = h_q_idx.len() * 4;
        let b_qcnt = 4usize;

        let align8 = |x: usize| (x + 7) & !7;
        let mut off = 0usize;
        let o_tok = off; off = align8(off + b_tok);
        let o_pos = off; off = align8(off + b_pos);
        let o_vsl = off; off = align8(off + b_vsl);
        let o_swa_tok = off; off = align8(off + b_swa_tok);
        let o_tseq = off; off = align8(off + b_tseq);
        let o_glob = off; off = align8(off + b_glob);
        let o_cu = off; off = align8(off + b_cu);
        let o_sl = off; off = align8(off + b_sl);
        let o_ss = off; off = align8(off + b_ss);
        let o_bt = off; off = align8(off + b_bt);
        let o_tok_bt = off; off = align8(off + b_tok_bt);
        let o_qidx = off; off = align8(off + b_qidx);
        let o_qcnt = off; off = align8(off + b_qcnt);

        self.eager_pins.ensure_cap(&self.runtime, off)?;
        {
            let m = self.eager_pins.meta_buf.as_mut_slice();
            m[o_tok..o_tok + b_tok].copy_from_slice(bytemuck::cast_slice(&h_tok));
            m[o_pos..o_pos + b_pos].copy_from_slice(bytemuck::cast_slice(&h_pos));
            m[o_vsl..o_vsl + b_vsl].copy_from_slice(bytemuck::cast_slice(&h_verify_seq_lens));
            m[o_swa_tok..o_swa_tok + b_swa_tok].copy_from_slice(bytemuck::cast_slice(&h_swa_tok));
            m[o_tseq..o_tseq + b_tseq].copy_from_slice(bytemuck::cast_slice(&h_tok_seq_idx));
            m[o_glob..o_glob + b_glob].copy_from_slice(bytemuck::cast_slice(&h_glob_slot));
            m[o_cu..o_cu + b_cu].copy_from_slice(bytemuck::cast_slice(&h_cu));
            m[o_sl..o_sl + b_sl].copy_from_slice(bytemuck::cast_slice(&h_seq_lens));
            m[o_ss..o_ss + b_ss].copy_from_slice(bytemuck::cast_slice(&h_seq_swa));
            m[o_bt..o_bt + b_bt].copy_from_slice(bytemuck::cast_slice(&h_bt));
            if b_tok_bt > 0 {
                m[o_tok_bt..o_tok_bt + b_tok_bt].copy_from_slice(bytemuck::cast_slice(&h_tok_bt));
            }
            m[o_qidx..o_qidx + b_qidx].copy_from_slice(bytemuck::cast_slice(&h_q_idx));
            m[o_qcnt..o_qcnt + b_qcnt].copy_from_slice(bytemuck::cast_slice(&h_q_cnt));
        }
        unsafe {
            let m = self.eager_pins.meta_buf.as_slice();
            self.runtime
                .memcpy_h2d_async(d_tok.as_mut_ptr(), &m[o_tok..o_tok + b_tok], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_pos.as_mut_ptr(), &m[o_pos..o_pos + b_pos], &self.stream)?;
            self.runtime.memcpy_h2d_async(
                d_verify_sl.as_mut_ptr(),
                &m[o_vsl..o_vsl + b_vsl],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                d_swa_tok.as_mut_ptr(),
                &m[o_swa_tok..o_swa_tok + b_swa_tok],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                d_tok_seq.as_mut_ptr(),
                &m[o_tseq..o_tseq + b_tseq],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                d_glob_slot.as_mut_ptr(),
                &m[o_glob..o_glob + b_glob],
                &self.stream,
            )?;
            self.runtime
                .memcpy_h2d_async(d_cu.as_mut_ptr(), &m[o_cu..o_cu + b_cu], &self.stream)?;
            self.runtime.memcpy_h2d_async(
                d_seq_lens.as_mut_ptr(),
                &m[o_sl..o_sl + b_sl],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                d_seq_swa.as_mut_ptr(),
                &m[o_ss..o_ss + b_ss],
                &self.stream,
            )?;
            self.runtime
                .memcpy_h2d_async(d_bt.as_mut_ptr(), &m[o_bt..o_bt + b_bt], &self.stream)?;
            if let Some(ref d_tbt) = d_tok_bt {
                self.runtime.memcpy_h2d_async(
                    d_tbt.as_mut_ptr(),
                    &m[o_tok_bt..o_tok_bt + b_tok_bt],
                    &self.stream,
                )?;
            }
            self.runtime.memcpy_h2d_async(
                d_q_idx.as_mut_ptr(),
                &m[o_qidx..o_qidx + b_qidx],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                d_q_cnt.as_mut_ptr(),
                &m[o_qcnt..o_qcnt + b_qcnt],
                &self.stream,
            )?;
        }
        self.eager_pins.ready_event.record(&self.stream)?;
        self.eager_pins.in_flight = true;

        let d_tok_bt_ptr = if let Some(ref d_tbt) = d_tok_bt {
            d_tbt.as_ptr() as *const i32
        } else if is_all_single_token && total_tokens == num_seqs {
            d_bt.as_ptr() as *const i32
        } else {
            std::ptr::null()
        };

        let view = MuseStepView {
            total_tokens,
            num_seqs,
            max_q_len,
            uniform_verify_m,
            table_width,
            is_all_single_token,
            is_long_ctx,
            in_cuda_graph: false,
            compute_lm_head: any_final && !compute_lse_host_softcap,
            lm_head_all_rows,
            use_topk_extract,
            compute_lse_host_softcap,
            extract_k,
            d_token_ids: d_tok.as_ptr() as *const i32,
            d_positions: d_pos.as_ptr() as *const i32,
            d_verify_seq_lens: d_verify_sl.as_ptr() as *const i32,
            d_swa_tok_slots: d_swa_tok.as_ptr() as *const i32,
            d_global_slots_i32: d_glob_slot.as_ptr() as *const i32,
            d_cu_seqlens: d_cu.as_ptr() as *const i32,
            d_seq_lens: d_seq_lens.as_ptr() as *const i32,
            d_seq_swa_slots: d_seq_swa.as_ptr() as *const i32,
            d_block_table: d_bt.as_ptr() as *const i32,
            d_tok_block_table: d_tok_bt_ptr,
            d_tok_seq_idx: d_tok_seq.as_ptr() as *const i32,
            swa_expanded_ring_cap,
            d_q_extract_indices: d_q_idx.as_ptr() as *const i32,
            d_q_extract_count: d_q_cnt.as_ptr() as *const u32,
            d_fa2_split_scratch: d_split_scratch.as_mut_ptr(),
            d_dflash_aux: d_dflash_aux_ptr,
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
        };
        let eager_meta = MuseEagerMeta {
            plan,
            h_cu_seqlens: &h_cu,
            row_offsets: &row_offsets,
            swa_slots: &swa_slots,
            seq_start_positions: &seq_start_positions,
            seq_end_positions: &seq_end_positions,
        };

        let d_normed_ptr = {
            let cublas_arc = Arc::clone(&self.cublas);
            let cublas = cublas_arc
                .lock()
                .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
            unsafe { self.run_transformer_gpu(&cublas, &view, Some(&eager_meta))? }
        };

        self.last_dflash_aux_tokens = if self.dflash2_capture_enabled {
            aux_tok_offset + total_tokens
        } else {
            0
        };

        if !any_final {
            self.stream.synchronize()?;
            if self.dflash2.is_some() && !d_dflash_aux_ptr.is_null() {
                self.arena.reset();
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
                    MuseLinearWeight::Nvfp4 { repacked, .. } => repacked.as_ptr(),
                    MuseLinearWeight::Fp16 { weight, .. } => weight.as_ptr(),
                };
                let cublas_arc = Arc::clone(&self.cublas);
                let cublas = cublas_arc.lock().map_err(|_| {
                    Sm75Error::Internal(
                        "CublasHandle mutex poisoned during DFlash-2 prefill context".to_string(),
                    )
                })?;
                if let Some(ref mut drafter) = self.dflash2 {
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
                        embed_tokens_tp: embed_tokens_tp_ptr,
                        vocab_start: self.shard.vocab_offset as u32,
                        vocab_end: self.shard.vocab_end as u32,
                        lm_head_tp: lm_head_tp_ptr,
                        lm_head_int8: None,
                        vocab_size: self.meta.vocab_size as u32,
                        arena: &mut self.arena,
                    };
                    let p_slots: Vec<u32> = swa_slots.iter().map(|&s| s as u32).collect();
                    let p_counts: Vec<u32> = plan
                        .sequences
                        .iter()
                        .map(|s| s.token_ids.len() as u32)
                        .collect();
                    drafter.on_prefill_context(
                        &mut refs,
                        &p_slots,
                        &seq_start_positions_u32,
                        &p_counts,
                        d_dflash_aux_ptr as *const c_void,
                    )?;
                }
            }
            return Ok(ForwardOutput {
                next_token_ids: Vec::new(),
                target_probs: Vec::new(),
                aux_hidden_layer_ids: if self.dflash2_capture_enabled {
                    MUSE_DFLASH2_TARGET_LAYERS.to_vec()
                } else {
                    Vec::new()
                },
                emitted_tokens: vec![Vec::new(); num_seqs],
                accepted_drafts: vec![0; num_seqs],
                committed_slot_idx: vec![0; num_seqs],
                next_drafts: vec![Vec::new(); num_seqs],
                emitted_logprobs: vec![Vec::new(); num_seqs],
            });
        }

        if compute_lse_host_softcap {
            // P0-1: Gather last-token rows if needed, then execute `lm_head` + `softcap_logits_fp32`
            // in bounded `<= 64`-row chunks so Arena can NEVER OOM even on TP1 full-vocab LSE!
            let h = self.meta.hidden_size;
            let lm_gather_mark = self.arena.checkpoint();
            let lm_in_ptr = if lm_head_all_rows {
                d_normed_ptr
            } else {
                let d_last = self.arena.alloc(num_seqs * h * 2)?;
                for s in 0..num_seqs {
                    let last_row = (h_cu[s + 1] - 1).max(0) as usize;
                    unsafe {
                        self.runtime.memcpy_d2d_async(
                            (d_last.as_mut_ptr() as *mut u8).add(s * h * 2) as *mut c_void,
                            (d_normed_ptr as *const u8).add(last_row * h * 2) as *const c_void,
                            h * 2,
                            &self.stream,
                        )?;
                    }
                }
                d_last.as_ptr()
            };
            let (h_tk_ids, h_tk_vals, h_lse_max, h_lse_sum) = self
                .run_exact_softcap_host_reduction_chunked(
                    plan,
                    lm_in_ptr,
                    lm_rows,
                    lm_head_all_rows,
                    extract_k,
                    &row_offsets,
                    &swa_slots,
                )?;
            self.arena.restore(lm_gather_mark);
            return self.finalize_outputs(
                plan,
                &swa_slots,
                &row_offsets,
                &seq_start_positions_u32,
                lm_rows,
                lm_head_all_rows,
                true,
                extract_k,
                &[],
                &[],
                &h_tk_ids,
                &h_tk_vals,
                &h_lse_max,
                &h_lse_sum,
                d_dflash_aux_ptr as *const c_void,
                step_start.elapsed().as_secs_f64() * 1000.0,
            );
        }

        let mut h_ids = vec![0i32; lm_rows];
        let mut h_vals = vec![0.0f32; lm_rows];
        let mut h_tk_ids = Vec::new();
        let mut h_tk_vals = Vec::new();
        unsafe {
            if use_topk_extract {
                h_tk_ids.resize(lm_rows * extract_k, 0);
                h_tk_vals.resize(lm_rows * extract_k, f32::NEG_INFINITY);
                if let (Some(ref ids_b), Some(ref vals_b)) = (&d_out_tk_ids, &d_out_tk_vals) {
                    self.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut h_tk_ids),
                        ids_b.as_ptr(),
                        &self.stream,
                    )?;
                    self.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut h_tk_vals),
                        vals_b.as_ptr(),
                        &self.stream,
                    )?;
                }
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
        }
        self.stream.synchronize()?;

        self.finalize_outputs(
            plan,
            &swa_slots,
            &row_offsets,
            &seq_start_positions_u32,
            lm_rows,
            lm_head_all_rows,
            use_topk_extract,
            extract_k,
            &h_ids,
            &h_vals,
            &h_tk_ids,
            &h_tk_vals,
            &[],
            &[],
            d_dflash_aux_ptr as *const c_void,
            step_start.elapsed().as_secs_f64() * 1000.0,
        )
    }
}

impl ModelForward for MuseGlimmerGpuRunner {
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
        for seq in &plan.sequences {
            let slen = seq.token_ids.len();
            max_q_len = max_q_len.max(slen);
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
        let is_long_ctx = plan
            .sequences
            .iter()
            .any(|s| s.context_len as usize >= MUSE_LONG_CTX_SPLIT_THRESHOLD);
        Some(muse_encode_graph_bucket_key(
            total_tokens,
            num_seqs,
            max_q_len,
            extract_k,
            is_spec,
            use_topk,
            is_long_ctx,
        ))
    }

    fn prepare_decode_graph_inputs(&mut self, plan: &StepPlan) -> Result<()> {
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

        let mut h_tok = Vec::with_capacity(total_tokens);
        let mut h_pos = Vec::with_capacity(total_tokens);
        let mut h_verify_seq_lens = Vec::with_capacity(total_tokens);
        let mut h_swa_tok = Vec::with_capacity(total_tokens);
        let mut h_glob_slot = Vec::with_capacity(total_tokens);
        let mut h_cu = Vec::with_capacity(num_seqs + 1);
        let mut h_seq_lens = Vec::with_capacity(num_seqs);
        let mut h_seq_swa = Vec::with_capacity(num_seqs);
        let mut h_bt_compact: Vec<i32> = Vec::new();
        let mut seq_bt_offsets = Vec::with_capacity(num_seqs);
        let mut seq_bt_active = Vec::with_capacity(num_seqs);
        let mut swa_slots = Vec::with_capacity(num_seqs);
        let mut row_offsets = Vec::with_capacity(num_seqs);
        let mut start_positions = Vec::with_capacity(num_seqs);
        let mut seq_lens_vec = Vec::with_capacity(num_seqs);
        let is_long_ctx = plan
            .sequences
            .iter()
            .any(|s| s.context_len as usize >= MUSE_LONG_CTX_SPLIT_THRESHOLD);

        h_cu.push(0i32);
        let mut max_q_len = 1usize;
        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let swa_slot = self.resolve_seq_swa_slot(s_idx, seq)?;
            let slen = seq.token_ids.len();
            let start_pos = seq.context_len.saturating_sub(slen as u32);
            if self.slot_owner[swa_slot] != Some(seq.seq_id) || start_pos == 0 {
                let prev_owner = self.slot_owner[swa_slot];
                self.slot_owner[swa_slot] = Some(seq.seq_id);
                self.seq_seen_tokens[swa_slot].clear();
                for &tok in &seq.penalty_prefix { self.seq_seen_tokens[swa_slot].insert(tok); }
                if let Some(ref mut drafter) = self.dflash2 {
                    drafter.reset_seq_slot(swa_slot as u32);
                    if let Some(old_id) = prev_owner {
                        if old_id != seq.seq_id && old_id != 0 {
                            drafter.adaptive_controller_mut().remove_seq(old_id);
                        }
                    }
                    if seq.seq_id != 0 {
                        drafter.adaptive_controller_mut().reset_seq(seq.seq_id);
                    }
                }
            }
            swa_slots.push(swa_slot);
            row_offsets.push(h_tok.len());
            start_positions.push(start_pos);
            seq_lens_vec.push(slen);
            h_seq_lens.push(seq.context_len as i32);
            h_seq_swa.push(swa_slot as i32);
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
                h_tok.push(tok as i32);
                h_pos.push(pos);
                h_verify_seq_lens.push(muse_verify_token_seq_len(pos));
                h_swa_tok.push(swa_slot as i32);
                h_glob_slot.push(g_slot);
                if j == 0 {
                    self.seq_seen_tokens[swa_slot].insert(tok);
                }
            }
            // Upload ONLY `active_blocks` entries per sequence (~2 KiB at 8K ctx instead of 16 MiB!).
            let active = (seq.context_len as usize)
                .div_ceil(MUSE_PAGE_SIZE)
                .max(seq.block_table.len())
                .min(max_bt)
                .max(1);
            seq_bt_offsets.push(h_bt_compact.len());
            seq_bt_active.push(active);
            for bi in 0..active {
                h_bt_compact.push(seq.block_table.get(bi).copied().unwrap_or(-1));
            }
            h_cu.push(h_tok.len() as i32);
        }

        let q_chunks_cnt =
            (total_tokens * (self.shard.q_dim_local / self.graph_io.q_extract_chunk_width)) as u32;
        let b_tok = total_tokens * 4;
        let b_pos = total_tokens * 4;
        let b_vsl = total_tokens * 4;
        let b_swa_tok = total_tokens * 4;
        let b_glob = total_tokens * 4;
        let b_cu = (num_seqs + 1) * 4;
        let b_sl = num_seqs * 4;
        let b_ss = num_seqs * 4;
        let b_bt = h_bt_compact.len() * 4;
        let b_qcnt = 4usize;

        let align8 = |x: usize| (x + 7) & !7;
        let mut off = 0usize;
        let o_tok = off; off = align8(off + b_tok);
        let o_pos = off; off = align8(off + b_pos);
        let o_vsl = off; off = align8(off + b_vsl);
        let o_swa_tok = off; off = align8(off + b_swa_tok);
        let o_glob = off; off = align8(off + b_glob);
        let o_cu = off; off = align8(off + b_cu);
        let o_sl = off; off = align8(off + b_sl);
        let o_ss = off; off = align8(off + b_ss);
        let o_bt = off; off = align8(off + b_bt);
        let o_qcnt = off;

        {
            let m = self.graph_io.h_meta.as_mut_slice();
            m[o_tok..o_tok + b_tok].copy_from_slice(bytemuck::cast_slice(&h_tok));
            m[o_pos..o_pos + b_pos].copy_from_slice(bytemuck::cast_slice(&h_pos));
            m[o_vsl..o_vsl + b_vsl].copy_from_slice(bytemuck::cast_slice(&h_verify_seq_lens));
            m[o_swa_tok..o_swa_tok + b_swa_tok].copy_from_slice(bytemuck::cast_slice(&h_swa_tok));
            m[o_glob..o_glob + b_glob].copy_from_slice(bytemuck::cast_slice(&h_glob_slot));
            m[o_cu..o_cu + b_cu].copy_from_slice(bytemuck::cast_slice(&h_cu));
            m[o_sl..o_sl + b_sl].copy_from_slice(bytemuck::cast_slice(&h_seq_lens));
            m[o_ss..o_ss + b_ss].copy_from_slice(bytemuck::cast_slice(&h_seq_swa));
            m[o_bt..o_bt + b_bt].copy_from_slice(bytemuck::cast_slice(&h_bt_compact));
            m[o_qcnt..o_qcnt + b_qcnt].copy_from_slice(&q_chunks_cnt.to_le_bytes());
        }
        unsafe {
            let m = self.graph_io.h_meta.as_slice();
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_token_ids.raw_mut_ptr(),
                &m[o_tok..o_tok + b_tok],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_positions.raw_mut_ptr(),
                &m[o_pos..o_pos + b_pos],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_verify_seq_lens.raw_mut_ptr(),
                &m[o_vsl..o_vsl + b_vsl],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_swa_tok_slots.raw_mut_ptr(),
                &m[o_swa_tok..o_swa_tok + b_swa_tok],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_global_slots_i32.raw_mut_ptr(),
                &m[o_glob..o_glob + b_glob],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_cu_seqlens.raw_mut_ptr(),
                &m[o_cu..o_cu + b_cu],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_seq_lens.raw_mut_ptr(),
                &m[o_sl..o_sl + b_sl],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_seq_swa_slots.raw_mut_ptr(),
                &m[o_ss..o_ss + b_ss],
                &self.stream,
            )?;
            // 1 compact H2D per sequence -> `d_block_table[s_idx]`, then on-device GDDR6 D2D fanout
            // to `d_tok_block_table[r0..r0+slen]` for DFlash-2 Verify (zero redundant PCIe traffic!).
            let d_bt_base = self.graph_io.d_block_table.raw_mut_ptr() as *mut u8;
            let d_tok_bt_base = self.graph_io.d_tok_block_table.raw_mut_ptr() as *mut u8;
            let row_stride_bytes = max_bt * 4;
            for (s_idx, seq) in plan.sequences.iter().enumerate() {
                let active_bytes = seq_bt_active[s_idx] * 4;
                let src_off = o_bt + seq_bt_offsets[s_idx] * 4;
                let seq_bt_dst = d_bt_base.add(s_idx * row_stride_bytes) as *mut c_void;
                self.runtime.memcpy_h2d_async(
                    seq_bt_dst,
                    &m[src_off..src_off + active_bytes],
                    &self.stream,
                )?;
                if !is_all_single_token && uniform_verify_m == 0 {
                    let r0 = row_offsets[s_idx];
                    for j in 0..seq.token_ids.len() {
                        let tok_dst = d_tok_bt_base.add((r0 + j) * row_stride_bytes) as *mut c_void;
                        self.runtime.memcpy_d2d_async(
                            tok_dst,
                            seq_bt_dst as *const c_void,
                            active_bytes,
                            &self.stream,
                        )?;
                    }
                }
            }
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_q_extract_count.raw_mut_ptr(),
                &m[o_qcnt..o_qcnt + b_qcnt],
                &self.stream,
            )?;
        }

        self.graph_io.prepared_total_tokens = total_tokens;
        self.graph_io.prepared_num_seqs = num_seqs;
        self.graph_io.prepared_max_q_len = max_q_len;
        self.graph_io.prepared_uniform_verify_m = uniform_verify_m;
        self.graph_io.prepared_is_all_single_token = is_all_single_token;
        self.graph_io.prepared_is_long_ctx = is_long_ctx;
        self.graph_io.prepared_use_topk = use_topk;
        self.graph_io.prepared_extract_k = extract_k;
        self.graph_io.prepared_swa_slots = swa_slots;
        self.graph_io.prepared_row_offsets = row_offsets;
        self.graph_io.prepared_start_positions = start_positions;
        self.graph_io.prepared_seq_lens = seq_lens_vec;
        Ok(())
    }

    fn run_decode_graph_body(&mut self, _plan: &StepPlan) -> Result<()> {
        self.arena.reset();
        let view = MuseStepView {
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
            d_token_ids: self.graph_io.d_token_ids.as_ptr() as *const i32,
            d_positions: self.graph_io.d_positions.as_ptr() as *const i32,
            d_verify_seq_lens: self.graph_io.d_verify_seq_lens.as_ptr() as *const i32,
            d_swa_tok_slots: self.graph_io.d_swa_tok_slots.as_ptr() as *const i32,
            d_global_slots_i32: self.graph_io.d_global_slots_i32.as_ptr() as *const i32,
            d_cu_seqlens: self.graph_io.d_cu_seqlens.as_ptr() as *const i32,
            d_seq_lens: self.graph_io.d_seq_lens.as_ptr() as *const i32,
            d_seq_swa_slots: self.graph_io.d_seq_swa_slots.as_ptr() as *const i32,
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
            d_q_extract_count: self.graph_io.d_q_extract_count.as_ptr() as *const u32,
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
        };
        let cublas_arc = Arc::clone(&self.cublas);
        let cublas = cublas_arc
            .lock()
            .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
        let _ = unsafe { self.run_transformer_gpu(&cublas, &view, None)? };
        Ok(())
    }

    fn finish_decode_graph_outputs(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        let lm_rows = self.graph_io.prepared_total_tokens;
        let use_topk = self.graph_io.prepared_use_topk;
        let extract_k = self.graph_io.prepared_extract_k;
        self.last_dflash_aux_tokens = if self.dflash2_capture_enabled {
            lm_rows
        } else {
            0
        };

        let swa_slots = self.graph_io.prepared_swa_slots.clone();
        let row_offsets = self.graph_io.prepared_row_offsets.clone();
        let start_positions = self.graph_io.prepared_start_positions.clone();
        let seq_lens = self.graph_io.prepared_seq_lens.clone();
        let d_dflash_aux = if self.dflash2_capture_enabled {
            self.graph_io.d_dflash_aux.as_ptr()
        } else {
            std::ptr::null()
        };

        let mut h_ids = vec![0i32; lm_rows];
        let mut h_vals = vec![0.0f32; lm_rows];
        let mut h_tk_ids = Vec::new();
        let mut h_tk_vals = Vec::new();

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
        // so GPU projects context KV in parallel with CPU TP argmax/verify!
        let kicked_async_ctx = if self.dflash2.is_some()
            && self.dflash2_capture_enabled
            && plan.is_pure_decode
            && !d_dflash_aux.is_null()
            && self.runtime.backend() == CudaBackend::RealCuda
        {
            self.eager_pins.ready_event.record(&self.stream)?;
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
                MuseLinearWeight::Nvfp4 { repacked, .. } => repacked.as_ptr(),
                MuseLinearWeight::Fp16 { weight, .. } => weight.as_ptr(),
            };
            let cublas_arc = Arc::clone(&self.cublas);
            let cublas = cublas_arc
                .lock()
                .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
            let d_slots: Vec<u32> = swa_slots.iter().map(|&s| s as u32).collect();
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
                        &d_slots,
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
            self.eager_pins.ready_event.synchronize()?;
        } else {
            self.stream.synchronize()?;
        }

        if use_topk {
            let n = lm_rows * extract_k;
            h_tk_ids = bytemuck::cast_slice::<u8, i32>(
                &self.graph_io.h_out_topk_ids.as_slice()[..n * 4],
            )
            .to_vec();
            h_tk_vals = bytemuck::cast_slice::<u8, f32>(
                &self.graph_io.h_out_topk_vals.as_slice()[..n * 4],
            )
            .to_vec();
        } else {
            h_ids.copy_from_slice(bytemuck::cast_slice::<u8, i32>(
                &self.graph_io.h_out_ids.as_slice()[..lm_rows * 4],
            ));
            h_vals.copy_from_slice(bytemuck::cast_slice::<u8, f32>(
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
    }

    fn forward_step(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        if plan.sequences.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "MuseGlimmerGpuRunner::forward_step called with zero sequences".to_string(),
            ));
        }
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        if total_tokens == 0 {
            return Err(Sm75Error::InvalidConfig(
                "StepPlan has zero total tokens".to_string(),
            ));
        }

        // P0-2 & P0-1: Enforce `max_q_len <= sliding_window (2048)` AND `total_tokens <= max_prefill_chunk_tokens`
        // so SWA ring slots are never overwritten unread and Prefill StaticArena never OOMs.
        let max_q_per_seq = self
            .meta
            .sliding_window
            .min(self.swa_ring_cap)
            .min(self.max_prefill_chunk_tokens)
            .max(1);
        let max_chunk_total = self.max_prefill_chunk_tokens.max(1);
        let max_seq_len = plan
            .sequences
            .iter()
            .map(|s| s.token_ids.len())
            .max()
            .unwrap_or(0);

        if max_seq_len <= max_q_per_seq && total_tokens <= max_chunk_total {
            return self.forward_step_single_chunk(plan, 0, total_tokens);
        }

        let num_seqs = plan.sequences.len();
        let chunks = build_muse_prefill_subchunks(plan, max_q_per_seq, max_chunk_total);
        let mut out_next_tokens = vec![None::<u32>; num_seqs];
        let mut out_emitted = vec![Vec::<u32>::new(); num_seqs];
        let mut out_accepted = vec![0u8; num_seqs];
        let mut out_committed = vec![0u8; num_seqs];
        let mut out_next_drafts = vec![Vec::<u32>::new(); num_seqs];
        let mut out_logprobs = vec![Vec::<TokenLogprobEntry>::new(); num_seqs];
        let mut aux_ids = Vec::new();
        let mut aux_offset = 0usize;

        for (sub_plan, orig_seq_indices) in chunks {
            let sub_tokens: usize = sub_plan.sequences.iter().map(|s| s.token_ids.len()).sum();
            let (chunk_aux_off, chunk_aux_cap) = if self.dflash2.is_some() {
                // Each sub-chunk immediately consumes its residuals into DFlash-2's SWA KV rings,
                // reusing the fixed chunk-sized `eager_dflash_aux` buffer with O(chunk) VRAM!
                (0usize, sub_tokens)
            } else {
                (aux_offset, total_tokens)
            };
            let sub_out =
                self.forward_step_single_chunk(&sub_plan, chunk_aux_off, chunk_aux_cap)?;
            aux_offset = aux_offset.saturating_add(sub_tokens);
            if !sub_out.aux_hidden_layer_ids.is_empty() {
                aux_ids = sub_out.aux_hidden_layer_ids;
            }
            let mut next_tok_cursor = 0usize;
            for (local_i, &orig_i) in orig_seq_indices.iter().enumerate() {
                let sub_seq = &sub_plan.sequences[local_i];
                let seq_emitted = sub_out
                    .emitted_tokens
                    .get(local_i)
                    .cloned()
                    .unwrap_or_default();
                let seq_final = !sub_seq.is_prefill || sub_seq.is_final_prefill_chunk;
                if seq_final {
                    if let Some(&tok) = sub_out.next_token_ids.get(next_tok_cursor) {
                        out_next_tokens[orig_i] = Some(tok);
                        next_tok_cursor += 1;
                    }
                    out_emitted[orig_i] = seq_emitted;
                    out_accepted[orig_i] = sub_out.accepted_drafts.get(local_i).copied().unwrap_or(0);
                    out_committed[orig_i] =
                        sub_out.committed_slot_idx.get(local_i).copied().unwrap_or(0);
                    out_next_drafts[orig_i] = sub_out
                        .next_drafts
                        .get(local_i)
                        .cloned()
                        .unwrap_or_default();
                    out_logprobs[orig_i] = sub_out
                        .emitted_logprobs
                        .get(local_i)
                        .cloned()
                        .unwrap_or_default();
                }
            }
        }
        self.last_dflash_aux_tokens = if self.dflash2_capture_enabled {
            total_tokens
        } else {
            0
        };

        let next_token_ids: Vec<u32> = out_next_tokens.into_iter().flatten().collect();
        Ok(ForwardOutput {
            next_token_ids,
            target_probs: Vec::new(),
            aux_hidden_layer_ids: aux_ids,
            emitted_tokens: out_emitted,
            accepted_drafts: out_accepted,
            committed_slot_idx: out_committed,
            next_drafts: out_next_drafts,
            emitted_logprobs: out_logprobs,
        })
    }

    fn kv_block_payload_bytes_per_rank(&self) -> usize {
        let row_bytes = muse_global_kv_row_bytes(self.kv_dtype, self.meta.head_dim);
        let one_block = MUSE_PAGE_SIZE * self.shard.kv_local * row_bytes;
        self.global_kv.len() * 2 * one_block
    }

    fn active_prefix(
        &mut self,
        key: &str,
        tokens: u32,
        blocks: &[i32],
        _state: i32,
        swa: i32,
        _checkpoint: bool,
        publish: bool,
    ) -> Result<bool> {
        let Some(copy) = &self.active_copy else {
            return Ok(false);
        };
        let mut layout = crate::peer_kv::Layout::default();
        if swa < 0 || swa as usize >= self.max_swa_slots {
            return Ok(false);
        }
        let page = MUSE_PAGE_SIZE
            * self.shard.kv_local
            * muse_global_kv_row_bytes(self.kv_dtype, self.meta.head_dim);
        for pool in &self.global_kv {
            layout.pages(&pool.k_cache, blocks, page)?;
            layout.pages(&pool.v_cache, blocks, page)?;
        }
        let stride = self.swa_ring_cap * self.shard.kv_local * self.meta.head_dim * 2;
        for layer in 0..self.swa_pool.num_layers() {
            let (k, v) = self.swa_pool.layer_ptrs(layer);
            for ptr in [k, v] {
                layout.raw(
                    ptr.cast::<u8>().wrapping_add(swa as usize * stride).cast(),
                    stride,
                )?;
            }
        }
        // SAFETY: the checked ring slot and all page ranges belong to this runner.
        unsafe { copy.transfer(&self.stream, key, tokens, layout, publish) }
    }

    fn execute_kv_block_dma(&mut self, ops: &[KvBlockDmaOp]) -> Result<Vec<usize>> {
        if ops.is_empty() {
            return Ok(Vec::new());
        }
        self.runtime.set_device(self.device_id)?;
        let row_bytes = muse_global_kv_row_bytes(self.kv_dtype, self.meta.head_dim);
        let one_block = MUSE_PAGE_SIZE * self.shard.kv_local * row_bytes;
        let payload_per_rank = self.global_kv.len() * 2 * one_block;
        let mut results = Vec::with_capacity(ops.len());

        if let Some(copy) = &self.peer_copy {
            copy.begin(&self.stream)?;
        }
        while results.len() < ops.len() {
            let op = &ops[results.len()];
            if op.gpu_block_id < 0 || (op.gpu_block_id as u64) >= self.allocated_kv_blocks {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Muse KV DMA gpu_block_id={} out of bounds (allocated={})",
                    op.gpu_block_id, self.allocated_kv_blocks
                )));
            }
            let rank_off = muse_compute_rank_kv_dma_offset(
                self.rank,
                self.tp,
                payload_per_rank,
                op.byte_len,
            )?;
            let block_off = (op.gpu_block_id as usize) * one_block;
            if let Some(copy) = &self.peer_copy {
                // SAFETY: the block index and rank payload were validated above.
                let transferred = unsafe {
                    let segments = self.global_kv.iter().flat_map(|pool| {
                        let segment = |buf: &DeviceBuffer, len: usize| {
                            (
                                buf.raw_mut_ptr()
                                    .cast::<u8>()
                                    .add(op.gpu_block_id as usize * len),
                                len,
                            )
                        };
                        let kv = [
                            segment(&pool.k_cache, one_block),
                            segment(&pool.v_cache, one_block),
                        ];
                        kv.into_iter()
                    });
                    copy.transfer(
                        &ops[results.len()..],
                        payload_per_rank,
                        self.allocated_kv_blocks,
                        segments,
                    )?
                };
                if transferred > 0 {
                    results.resize(results.len() + transferred, payload_per_rank);
                    continue;
                }
            }
            let host_base = (op.host_ptr_addr as *mut u8).wrapping_add(rank_off);
            let mut cursor = 0usize;

            for pool in &self.global_kv {
                for dev_buf in [&pool.k_cache, &pool.v_cache] {
                    unsafe {
                        let dev_ptr = (dev_buf.raw_mut_ptr() as *mut u8).add(block_off);
                        let h_ptr = host_base.add(cursor);
                        match op.direction {
                            KvDmaDirection::GpuToCpu => {
                                let dst = std::slice::from_raw_parts_mut(h_ptr, one_block);
                                self.runtime.memcpy_d2h_async(
                                    dst,
                                    dev_ptr as *const c_void,
                                    &self.stream,
                                )?;
                            }
                            KvDmaDirection::CpuToGpu => {
                                let src = std::slice::from_raw_parts(h_ptr as *const u8, one_block);
                                self.runtime.memcpy_h2d_async(
                                    dev_ptr as *mut c_void,
                                    src,
                                    &self.stream,
                                )?;
                            }
                        }
                    }
                    cursor += one_block;
                }
            }
            results.push(payload_per_rank);
        }
        if let Some(copy) = &self.peer_copy {
            copy.finish(&self.stream)?;
        }
        self.stream.synchronize()?;
        Ok(results)
    }

    fn set_grammar_mask_hook(&mut self, hook: Option<&GrammarMaskHook>) -> Result<()> {
        self.grammar_mask_hook = hook.cloned();
        Ok(())
    }

    fn transfer_swa_boundary(
        &mut self,
        slot: i32,
        tokens: usize,
        payload: &std::sync::OnceLock<Vec<u8>>,
        save: bool,
    ) -> Result<bool> {
        let bytes = MuseV5SwaRingSnapshotMeta::new(
            self.swa_pool.num_layers(), self.swa_ring_cap, self.shard.kv_local, self.meta.head_dim,
        ).snapshot_bytes_for_context(tokens);
        if bytes == 0 || slot < 0 || slot as usize >= self.max_swa_slots {
            return Ok(false);
        }
        self.runtime.set_device(self.device_id)?;
        if !save { self.slot_owner[slot as usize] = None; }
        let mut host = Vec::new();
        let queued = if save {
            if payload.get().is_some() || host.try_reserve_exact(bytes).is_err() {
                return Ok(false);
            }
            host.resize(bytes, 0u8);
            self.visit_swa_slot(slot as usize, bytes, |src, range| unsafe {
                self.runtime.memcpy_d2h_async(&mut host[range], src, &self.stream)
            })
        } else {
            let Some(data) = payload.get().filter(|data| data.len() == bytes) else {
                return Ok(false);
            };
            self.visit_swa_slot(slot as usize, bytes, |dst, range| unsafe {
                self.runtime.memcpy_h2d_async(dst, &data[range], &self.stream)
            })
        };
        // Drain any successfully enqueued copies even on a later submission failure.
        self.stream.synchronize()?;
        queued?;
        Ok(!save || payload.set(host).is_ok())
    }

    fn pack_cache_status(&self) -> Option<PackCacheStatus> {
        Some(self.pack_cache_status.clone())
    }

    fn attach_shared_ssd_v5(
        &mut self,
        shared: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<()> {
        let pair = shared
            .downcast_ref::<(Arc<V5DiskPrefixStore>, Arc<V5WriteCoordinator>)>()
            .ok_or_else(|| {
                Sm75Error::InvalidConfig(
                    "MuseGlimmerGpuRunner::attach_shared_ssd_v5 expected (Arc<V5DiskPrefixStore>, Arc<V5WriteCoordinator>)"
                        .to_string(),
                )
            })?;
        self.attach_ssd_v5(Arc::clone(&pair.0), Arc::clone(&pair.1));
        Ok(())
    }

    fn export_ssd_v5_checkpoint(
        &mut self,
        identity_key: &str,
        checkpoint_key: &str,
        token_len: u32,
        is_on_grid: bool,
        block_ids: &[i32],
        _state_slot: i32,
        swa_ring_slot: i32,
    ) -> Result<bool> {
        if self.ssd_v5.is_none() || swa_ring_slot < 0 {
            return Ok(false);
        }
        let request_id =
            muse_v5_export_request_id(self.rank, identity_key, checkpoint_key, token_len);
        match self.export_prefix_to_ssd_v5_inner(
            request_id,
            identity_key,
            Some(checkpoint_key),
            block_ids,
            swa_ring_slot as usize,
            token_len,
            !is_on_grid,
        )? {
            MuseV5ExportOutcome::AdmittedAsync { .. } => Ok(true),
            MuseV5ExportOutcome::Disabled
            | MuseV5ExportOutcome::SkippedNonLeader { .. }
            | MuseV5ExportOutcome::Joined { .. }
            | MuseV5ExportOutcome::AlreadyDurable
            | MuseV5ExportOutcome::CapacityUnavailable
            | MuseV5ExportOutcome::Stopping
            | MuseV5ExportOutcome::Conflict => Ok(false),
        }
    }

    fn restore_ssd_v5_checkpoint(
        &mut self,
        identity_key: &str,
        checkpoint_key: &str,
        token_len: u32,
        block_ids: &[i32],
        _state_slot: i32,
        swa_ring_slot: i32,
    ) -> Result<u32> {
        if self.ssd_v5.is_none() || swa_ring_slot < 0 {
            return Ok(0);
        }
        match self.restore_prefix_from_ssd_v5_inner(
            identity_key,
            Some(checkpoint_key),
            block_ids,
            swa_ring_slot as usize,
            token_len,
            false,
        )? {
            Some(out) => {
                let restored = out.swa_ring_pos.min(u32::MAX as u64) as u32;
                Ok(if restored > 0 { restored } else { token_len })
            }
            None => Ok(0),
        }
    }
}

