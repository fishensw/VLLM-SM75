use super::*;

impl Qwen4FullGpuRunner {
    /// Execute Layer-1 PLE/Engram projection, gating, Pool3 mid-ckpt capture, and dilated conv1d
    /// on `d_hc_streams_ptr` (`[total_tokens, 8192]` FP16). Shared verbatim between single-batch
    /// (Decode / CUDA Graph / Eager) and 2-microbatch Ping-Pong Prefill.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run_layer1_ple_stage(
        &mut self,
        cublas: &CublasHandle,
        view: &StepView,
        eager: Option<&EagerHostMeta<'_>>,
        d_hc_streams_ptr: *mut c_void,
        d_ple_prefetch_ptr: *const c_void,
        ple_prefetched_ok: bool,
        dump_on: bool,
        dump_last_tok: usize,
    ) -> Result<()> {
        let total_tokens = view.total_tokens;
        let num_seqs = view.num_seqs;
        let prof_on = !view.in_cuda_graph && self.profiler.is_some();
        let conv_is_prefill = if view.is_all_single_token { 0i32 } else { 1i32 };
        let conv_cu_ptr = if view.is_all_single_token {
            std::ptr::null()
        } else {
            view.d_cu_seqlens
        };
        let use_spec_state_kernels = self.max_spec_slots > 1
            && !view.has_prefill
            && view.max_seq_tokens <= self.max_spec_slots;
        let d_hc_streams = RawMutPtr(d_hc_streams_ptr);
            // P0-5: Consume asynchronously prefetched Layer-1 PLE via GPU-side event wait
            // (ZERO host sync, overlapped with Layer 0 GPU compute + Layer 0 AR/HC!), or
            // fall back cleanly on Decode / non-prefetched paths.
            let ple_mark = self.arena.checkpoint();
            let d_ple_emb_ptr: *const c_void = if !view.d_ple_emb.is_null() {
                view.d_ple_emb
            } else if ple_prefetched_ok {
                self.stream.wait_event(&self.ple_ready_ev)?;
                d_ple_prefetch_ptr
            } else if let Some(em) = eager {
                self.gather_and_broadcast_ple(em.plan)?;
                if self.host_ple_f16.len() < total_tokens * QWEN4_HIDDEN_SIZE {
                    std::ptr::null()
                } else {
                    let bytes = total_tokens * QWEN4_HIDDEN_SIZE * 2;
                    let pslot = self.eager_pins.acquire_ple_slot(&self.runtime, bytes)?;
                    let src_bytes: &[u8] = bytemuck::cast_slice(
                        &self.host_ple_f16[..total_tokens * QWEN4_HIDDEN_SIZE],
                    );
                    self.eager_pins.ple_bufs[pslot].as_mut_slice()[..bytes]
                        .copy_from_slice(src_bytes);
                    let d_ple_tmp = self.arena.alloc(bytes)?;
                    self.runtime.memcpy_h2d_async(
                        d_ple_tmp.as_mut_ptr(),
                        &self.eager_pins.ple_bufs[pslot].as_slice()[..bytes],
                        &self.stream,
                    )?;
                    self.eager_pins.mark_ple_slot_in_flight(pslot, &self.stream)?;
                    d_ple_tmp.as_ptr()
                }
            } else {
                std::ptr::null()
            };

            if !d_ple_emb_ptr.is_null() {
                let t_ple = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                let ple_w = self.ple_weights.as_ref().unwrap();
                let ple_st = self.ple_conv_state.as_ref().unwrap();
                let kv_proj_ptr = ple_w.key_val_proj.as_ptr();
                let norm_key_ptr = ple_w.norm_key.as_ptr();
                let norm_query_ptr = ple_w.norm_query.as_ptr();
                let norm_conv_ptr = ple_w.norm_conv.as_ptr();
                let conv1d_ptr = ple_w.conv1d.as_ptr();
                let ple_st_ptr = ple_st.raw_mut_ptr();

                let val_w_ptr = (kv_proj_ptr as *const u8)
                    .add(QWEN4_HC_HIDDEN * QWEN4_HIDDEN_SIZE * 2)
                    as *const c_void;

                // F1: Sub-chunk `apply_layer1_ple` in `<= 2048`-token slices per sequence on long
                // Prefill (`!in_cuda_graph && total_tokens > 2048 && !use_spec_state_kernels`),
                // cutting transient arena peak from `624 MiB -> 104 MiB` (`-520 MiB` @ T=12288!)
                // while preserving 100% bit-exact dilated conv1d state & Pool3 checkpoint capture!
                if !view.in_cuda_graph
                    && total_tokens > 2048
                    && !use_spec_state_kernels
                    && eager.is_some()
                {
                    let em = eager.unwrap();
                    let chunk_cap = 2048usize;
                    let row_bytes = QWEN4_HC_HIDDEN * 2;
                    let st9_bytes = QWEN4_PLE_STATE_LEN * row_bytes;
                    let wide_bytes = self.ple_state_buf_len * row_bytes;

                    let d_ple_key = self.arena.alloc(chunk_cap * QWEN4_HC_HIDDEN * 2)?;
                    let d_ple_val = self.arena.alloc(chunk_cap * QWEN4_HIDDEN_SIZE * 2)?;
                    let d_ple_gated = self.arena.alloc(chunk_cap * QWEN4_HC_HIDDEN * 2)?;
                    let d_ple_conv_in = self.arena.alloc(chunk_cap * QWEN4_HC_HIDDEN * 2)?;
                    let d_seq_st_opt = if self.max_spec_slots > 1 {
                        Some(self.arena.alloc(st9_bytes)?)
                    } else {
                        None
                    };

                    for s in 0..num_seqs {
                        let seq_base = em.h_cu_seqlens[s] as usize;
                        let seq_end = em.h_cu_seqlens[s + 1] as usize;
                        let seq_len = seq_end.saturating_sub(seq_base);
                        if seq_len == 0 {
                            continue;
                        }
                        let live_slot = em.h_state_indices[s] as usize;
                        let prev = em.h_prev_accepted_slots[s] as usize;
                        let rel = em.h_mid_ckpt_rel_offsets.get(s).copied().unwrap_or(-1);
                        let cslot = em.h_mid_ckpt_slots.get(s).copied().unwrap_or(-1);

                        let seq_st_ptr: *mut c_void = if let Some(ref d_seq_st) = d_seq_st_opt {
                            let src = (ple_st_ptr as *const u8)
                                .add(live_slot * wide_bytes + prev * row_bytes)
                                as *const c_void;
                            self.runtime.memcpy_d2d_async(
                                d_seq_st.as_mut_ptr(),
                                src,
                                st9_bytes,
                                &self.stream,
                            )?;
                            d_seq_st.as_mut_ptr()
                        } else {
                            (ple_st_ptr as *mut u8).add(live_slot * st9_bytes) as *mut c_void
                        };

                        let mut sub_off = 0usize;
                        while sub_off < seq_len {
                            let sub_len = (seq_len - sub_off).min(chunk_cap);
                            let abs_off = seq_base + sub_off;
                            let sub_emb = (d_ple_emb_ptr as *const u8)
                                .add(abs_off * QWEN4_HIDDEN_SIZE * 2)
                                as *const c_void;
                            let sub_hc = (d_hc_streams.as_mut_ptr() as *mut u8)
                                .add(abs_off * row_bytes)
                                as *mut c_void;

                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                sub_len,
                                QWEN4_HC_HIDDEN,
                                QWEN4_HIDDEN_SIZE,
                                sub_emb,
                                kv_proj_ptr,
                                d_ple_key.as_mut_ptr(),
                            )?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                sub_len,
                                QWEN4_HIDDEN_SIZE,
                                QWEN4_HIDDEN_SIZE,
                                sub_emb,
                                val_w_ptr,
                                d_ple_val.as_mut_ptr(),
                            )?;
                            self.aot.ple_gate_fp16(
                                d_ple_key.as_ptr(),
                                d_ple_val.as_ptr(),
                                sub_hc as *const c_void,
                                norm_key_ptr,
                                norm_query_ptr,
                                norm_conv_ptr,
                                d_ple_gated.as_mut_ptr(),
                                d_ple_conv_in.as_mut_ptr(),
                                sub_len as i64,
                                QWEN4_HIDDEN_SIZE as i32,
                                QWEN4_HC_COUNT as i32,
                                QWEN4_RMS_EPS,
                                self.stream.raw(),
                            )?;

                            // Bit-exact Pool3 mid-chunk PLE Conv checkpoint capture BEFORE conv
                            // overwrites `seq_st_ptr` (`seq_st_ptr` holds exact 9 tokens `[sub_off-9..sub_off)`).
                            if rel > 0
                                && cslot >= 0
                                && (cslot as usize) < self.pool3_bank.capacity_slots
                            {
                                let rel_u = rel as usize;
                                if rel_u > sub_off && rel_u <= sub_off + sub_len {
                                    if let Some(ref ple_ckpt) = self.pool3_bank.ple_conv {
                                        let local_rel = rel_u - sub_off;
                                        let dst_base = (ple_ckpt.raw_mut_ptr() as *mut u8)
                                            .add((cslot as usize) * st9_bytes);
                                        if local_rel >= QWEN4_PLE_STATE_LEN {
                                            let src = (d_ple_conv_in.as_ptr() as *const u8)
                                                .add((local_rel - QWEN4_PLE_STATE_LEN) * row_bytes)
                                                as *const c_void;
                                            self.runtime.memcpy_d2d_async(
                                                dst_base as *mut c_void,
                                                src,
                                                st9_bytes,
                                                &self.stream,
                                            )?;
                                        } else {
                                            let keep_old = QWEN4_PLE_STATE_LEN - local_rel;
                                            let old_src = (seq_st_ptr as *const u8)
                                                .add(local_rel * row_bytes)
                                                as *const c_void;
                                            self.runtime.memcpy_d2d_async(
                                                dst_base as *mut c_void,
                                                old_src,
                                                keep_old * row_bytes,
                                                &self.stream,
                                            )?;
                                            self.runtime.memcpy_d2d_async(
                                                dst_base.add(keep_old * row_bytes) as *mut c_void,
                                                d_ple_conv_in.as_ptr(),
                                                local_rel * row_bytes,
                                                &self.stream,
                                            )?;
                                        }
                                    }
                                }
                            }

                            self.aot.ple_dilated_conv_add_fp16(
                                d_ple_conv_in.as_ptr(),
                                conv1d_ptr,
                                seq_st_ptr,
                                d_ple_gated.as_ptr(),
                                sub_hc,
                                std::ptr::null(),
                                std::ptr::null(),
                                sub_len as i32,
                                1,
                                QWEN4_HC_HIDDEN as i32,
                                QWEN4_PLE_CONV_KERNEL as i32,
                                QWEN4_PLE_CONV_DILATION as i32,
                                1,
                                self.stream.raw(),
                            )?;
                            sub_off += sub_len;
                        }

                        if let Some(ref d_seq_st) = d_seq_st_opt {
                            let dst = (ple_st_ptr as *mut u8).add(live_slot * wide_bytes)
                                as *mut c_void;
                            self.runtime.memcpy_d2d_async(
                                dst,
                                d_seq_st.as_ptr(),
                                st9_bytes,
                                &self.stream,
                            )?;
                        }
                    }
                } else {
                let (d_ple_key_ptr, d_ple_val_ptr) = if total_tokens == 1 {
                    let d_kv = self
                        .arena
                        .alloc((QWEN4_HC_HIDDEN + QWEN4_HIDDEN_SIZE) * 2)?;
                    linear_f16_nt(
                        cublas,
                        &self.aot,
                        &self.stream,
                        1,
                        QWEN4_HC_HIDDEN + QWEN4_HIDDEN_SIZE,
                        QWEN4_HIDDEN_SIZE,
                        d_ple_emb_ptr,
                        kv_proj_ptr,
                        d_kv.as_mut_ptr(),
                    )?;
                    let kp = d_kv.as_ptr();
                    let vp = (kp as *const u8).add(QWEN4_HC_HIDDEN * 2) as *const c_void;
                    (kp, vp)
                } else {
                    let d_ple_key = self.arena.alloc(total_tokens * QWEN4_HC_HIDDEN * 2)?;
                    let d_ple_val = self.arena.alloc(total_tokens * QWEN4_HIDDEN_SIZE * 2)?;
                    linear_f16_nt(
                        cublas,
                        &self.aot,
                        &self.stream,
                        total_tokens,
                        QWEN4_HC_HIDDEN,
                        QWEN4_HIDDEN_SIZE,
                        d_ple_emb_ptr,
                        kv_proj_ptr,
                        d_ple_key.as_mut_ptr(),
                    )?;
                    linear_f16_nt(
                        cublas,
                        &self.aot,
                        &self.stream,
                        total_tokens,
                        QWEN4_HIDDEN_SIZE,
                        QWEN4_HIDDEN_SIZE,
                        d_ple_emb_ptr,
                        val_w_ptr,
                        d_ple_val.as_mut_ptr(),
                    )?;
                    (d_ple_key.as_ptr(), d_ple_val.as_ptr())
                };

                let d_ple_gated = self.arena.alloc(total_tokens * QWEN4_HC_HIDDEN * 2)?;
                let d_ple_conv_in = self.arena.alloc(total_tokens * QWEN4_HC_HIDDEN * 2)?;

                self.aot.ple_gate_fp16(
                    d_ple_key_ptr,
                    d_ple_val_ptr,
                    d_hc_streams.as_ptr(),
                    norm_key_ptr,
                    norm_query_ptr,
                    norm_conv_ptr,
                    d_ple_gated.as_mut_ptr(),
                    d_ple_conv_in.as_mut_ptr(),
                    total_tokens as i64,
                    QWEN4_HIDDEN_SIZE as i32,
                    QWEN4_HC_COUNT as i32,
                    QWEN4_RMS_EPS,
                    self.stream.raw(),
                )?;

                // Pool3 mid-chunk PLE Conv checkpoint capture BEFORE conv overwrites `ple_st`.
                if let (Some(em), Some(ref ple_ckpt)) = (eager, &self.pool3_bank.ple_conv) {
                    let row_bytes = QWEN4_HC_HIDDEN * 2;
                    let st9_bytes = QWEN4_PLE_STATE_LEN * row_bytes;
                    let wide_bytes = self.ple_state_buf_len * row_bytes;
                    for s in 0..num_seqs {
                        let rel = em.h_mid_ckpt_rel_offsets.get(s).copied().unwrap_or(-1);
                        let cslot = em.h_mid_ckpt_slots.get(s).copied().unwrap_or(-1);
                        if rel > 0 && cslot >= 0 && (cslot as usize) < self.pool3_bank.capacity_slots {
                            let rel_u = rel as usize;
                            let seq_base = em.h_cu_seqlens[s] as usize;
                            let live_slot = em.h_state_indices[s] as usize;
                            let prev = em.h_prev_accepted_slots[s] as usize;
                            let dst_base = (ple_ckpt.raw_mut_ptr() as *mut u8)
                                .add((cslot as usize) * st9_bytes);
                            if rel_u >= QWEN4_PLE_STATE_LEN {
                                let src = (d_ple_conv_in.as_ptr() as *const u8)
                                    .add((seq_base + rel_u - QWEN4_PLE_STATE_LEN) * row_bytes)
                                    as *const c_void;
                                self.runtime.memcpy_d2d_async(
                                    dst_base as *mut c_void,
                                    src,
                                    st9_bytes,
                                    &self.stream,
                                )?;
                            } else {
                                let keep_old = QWEN4_PLE_STATE_LEN - rel_u;
                                let old_src = (ple_st_ptr as *const u8)
                                    .add(live_slot * wide_bytes + (prev + rel_u) * row_bytes)
                                    as *const c_void;
                                self.runtime.memcpy_d2d_async(
                                    dst_base as *mut c_void,
                                    old_src,
                                    keep_old * row_bytes,
                                    &self.stream,
                                )?;
                                let new_src = (d_ple_conv_in.as_ptr() as *const u8)
                                    .add(seq_base * row_bytes)
                                    as *const c_void;
                                self.runtime.memcpy_d2d_async(
                                    dst_base.add(keep_old * row_bytes) as *mut c_void,
                                    new_src,
                                    rel_u * row_bytes,
                                    &self.stream,
                                )?;
                            }
                        }
                    }
                }

                if use_spec_state_kernels {
                    // Zero-copy speculative PLE dilated conv (handles both seq_len=1 and K+1!).
                    self.aot.ple_dilated_conv_spec_fp16(
                        d_ple_conv_in.as_ptr(),
                        conv1d_ptr,
                        ple_st_ptr,
                        d_ple_gated.as_ptr(),
                        d_hc_streams.as_mut_ptr(),
                        view.d_state_indices,
                        view.d_prev_accepted_slots,
                        view.d_cu_seqlens,
                        num_seqs as i32,
                        0,
                        QWEN4_HC_HIDDEN as i32,
                        QWEN4_PLE_CONV_KERNEL as i32,
                        QWEN4_PLE_CONV_DILATION as i32,
                        self.ple_state_buf_len as i32,
                        self.stream.raw(),
                    )?;
                } else if self.max_spec_slots > 1 {
                    // Prefill while spec mode is active: stage [num_seqs, 9, 8192] so stride=9 matches!
                    let row_bytes = QWEN4_HC_HIDDEN * 2;
                    let st9_bytes = QWEN4_PLE_STATE_LEN * row_bytes;
                    let wide_bytes = self.ple_state_buf_len * row_bytes;
                    let d_tmp_st = self.arena.alloc(num_seqs * st9_bytes)?;
                    let em = eager.expect("eager host meta required for long prefill PLE");
                    for s in 0..num_seqs {
                        let slot = em.h_state_indices[s] as usize;
                        let prev = em.h_prev_accepted_slots[s] as usize;
                        let src = (ple_st_ptr as *const u8)
                            .add(slot * wide_bytes + prev * row_bytes)
                            as *const c_void;
                        let dst = (d_tmp_st.as_mut_ptr() as *mut u8).add(s * st9_bytes)
                            as *mut c_void;
                        self.runtime.memcpy_d2d_async(dst, src, st9_bytes, &self.stream)?;
                    }
                    self.aot.ple_dilated_conv_add_fp16(
                        d_ple_conv_in.as_ptr(),
                        conv1d_ptr,
                        d_tmp_st.as_mut_ptr(),
                        d_ple_gated.as_ptr(),
                        d_hc_streams.as_mut_ptr(),
                        std::ptr::null(),
                        view.d_cu_seqlens,
                        total_tokens as i32,
                        num_seqs as i32,
                        QWEN4_HC_HIDDEN as i32,
                        QWEN4_PLE_CONV_KERNEL as i32,
                        QWEN4_PLE_CONV_DILATION as i32,
                        1,
                        self.stream.raw(),
                    )?;
                    for s in 0..num_seqs {
                        let slot = em.h_state_indices[s] as usize;
                        let src = (d_tmp_st.as_ptr() as *const u8).add(s * st9_bytes)
                            as *const c_void;
                        let dst = (ple_st_ptr as *mut u8).add(slot * wide_bytes) as *mut c_void;
                        self.runtime.memcpy_d2d_async(dst, src, st9_bytes, &self.stream)?;
                    }
                } else {
                    self.aot.ple_dilated_conv_add_fp16(
                        d_ple_conv_in.as_ptr(),
                        conv1d_ptr,
                        ple_st_ptr,
                        d_ple_gated.as_ptr(),
                        d_hc_streams.as_mut_ptr(),
                        view.d_state_indices,
                        conv_cu_ptr,
                        total_tokens as i32,
                        num_seqs as i32,
                        QWEN4_HC_HIDDEN as i32,
                        QWEN4_PLE_CONV_KERNEL as i32,
                        QWEN4_PLE_CONV_DILATION as i32,
                        conv_is_prefill,
                        self.stream.raw(),
                    )?;
                }
                }
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ple, PROF_EMBED_PLE)?;
            }
            if dump_on {
                self.dump_hidden_stats(
                    "layer1_post_ple",
                    d_hc_streams.as_ptr(),
                    dump_last_tok,
                    QWEN4_HC_HIDDEN,
                    total_tokens,
                )?;
            }
            self.arena.restore(ple_mark);
        Ok(())
    }

    /// Asynchronously gather Layer-1 PLE into double-buffered pinned host memory and launch H2D on
    /// `self.copy_stream` -> `self.ple_ready_ev` (Contract C-002 P0-5, Prefill-only).
    pub(super) unsafe fn prefetch_layer1_ple_async(
        &mut self,
        eager: Option<&EagerHostMeta<'_>>,
        total_tokens: usize,
        d_ple_dst: *mut c_void,
    ) -> Result<bool> {
        if let (Some(em), Some(ple_tbl_arc)) = (eager, self.ple_table.as_ref().map(Arc::clone)) {
            let bytes = total_tokens * QWEN4_HIDDEN_SIZE * 2;
            let pslot = self.eager_pins.acquire_ple_slot(&self.runtime, bytes)?;
            let gathered_ok = if ple_tbl_arc.is_resident_ram() {
                let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(
                    &mut self.eager_pins.ple_bufs[pslot].as_mut_slice()[..bytes],
                );
                let mut tok_off = 0usize;
                for seq in &em.plan.sequences {
                    let slen = seq.token_ids.len();
                    let start_pos = seq.context_len.saturating_sub(slen as u32);
                    let slice_end = (tok_off + slen) * QWEN4_HIDDEN_SIZE;
                    ple_tbl_arc.gather_tokens_from_prev2_into_slice(
                        &seq.token_ids,
                        start_pos,
                        seq.ple_prev2_tokens,
                        &mut dst_u16[tok_off * QWEN4_HIDDEN_SIZE..slice_end],
                    )?;
                    tok_off += slen;
                }
                tok_off == total_tokens
            } else {
                self.gather_and_broadcast_ple(em.plan)?;
                if self.host_ple_f16.len() >= total_tokens * QWEN4_HIDDEN_SIZE {
                    let src_bytes: &[u8] = bytemuck::cast_slice(
                        &self.host_ple_f16[..total_tokens * QWEN4_HIDDEN_SIZE],
                    );
                    self.eager_pins.ple_bufs[pslot].as_mut_slice()[..bytes]
                        .copy_from_slice(src_bytes);
                    true
                } else {
                    false
                }
            };
            if gathered_ok {
                self.runtime.memcpy_h2d_async(
                    d_ple_dst,
                    &self.eager_pins.ple_bufs[pslot].as_slice()[..bytes],
                    &self.copy_stream,
                )?;
                self.ple_ready_ev.record(&self.copy_stream)?;
                self.eager_pins
                    .mark_ple_slot_in_flight(pslot, &self.copy_stream)?;
                return Ok(true);
            }
        }
        Ok(false)
    }
}
