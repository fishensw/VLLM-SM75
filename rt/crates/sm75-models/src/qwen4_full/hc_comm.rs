use super::*;

impl Qwen4FullGpuRunner {
    pub(super) fn ensure_mrope_cos_sin_cache(&mut self, needed_max_pos: usize) -> Result<*const f32> {
        let req_len = qwen4_mrope_cache_req_len(
            needed_max_pos,
            self.geom.max_position_embeddings as usize,
        );
        if self.mrope_cos_sin_cache.is_none() || self.mrope_cache_max_pos < req_len {
            let host_cache = build_mrope_cos_sin_cache(
                req_len,
                QWEN4_QSA_ROTARY_DIM as u32,
                QWEN4_ROPE_THETA as f64,
            )?;
            let buf = upload_f32(&self.runtime, &host_cache)?;
            self.mrope_cos_sin_cache = Some(buf);
            self.mrope_cache_max_pos = req_len;
        }
        Ok(self
            .mrope_cos_sin_cache
            .as_ref()
            .map(|b| b.as_ptr() as *const f32)
            .unwrap_or(std::ptr::null()))
    }

    /// True if Direct UVA P2P (`1 <= num_tokens <= MAX_DECODE_GRAPH_TOKENS` (64),
    /// `hidden_size == 2048`) can service this decode / C=4 speculative verify step inside
    /// CUDA Graphs (P1-03: per-token arena handles `<= 64` = `P2P_PER_TOK_MAX_TOKENS`,
    /// covering `C=4` MTP4=20 tok & DFlash2-7=32 tok directly!).
    #[inline]
    pub(super) fn can_use_p2p(&self, num_tokens: usize, hidden_size: usize) -> bool {
        if self.tp <= 1
            || num_tokens == 0
            || num_tokens > MAX_DECODE_GRAPH_TOKENS
            || hidden_size != QWEN4_HIDDEN_SIZE
        {
            return false;
        }
        if let Some(ref p2p) = self.p2p_buffers {
            p2p.peers_initialized && (num_tokens * hidden_size) <= p2p.max_elems
        } else {
            false
        }
    }

    /// Zero-cost optional diagnostic helper (`SM75_DUMP_LAYER_STATS=1`): syncs stream and dumps
    /// `l2_norm` + `first_4` values of the last token's `2048`-dim FP16 hidden state on rank 0.
    pub(super) unsafe fn dump_hidden_stats(
        &self,
        tag: &str,
        dev_ptr: *const c_void,
        tok_idx: usize,
        row_stride_elems: usize,
        total_tokens: usize,
    ) -> Result<()> {
        let mut host_f16 = [0u16; QWEN4_HIDDEN_SIZE];
        let src = (dev_ptr as *const u8).add(tok_idx * row_stride_elems * 2) as *const c_void;
        self.runtime.memcpy_d2h_async(
            bytemuck::cast_slice_mut(&mut host_f16),
            src,
            &self.stream,
        )?;
        self.stream.synchronize()?;
        let mut sq = 0.0f64;
        for &bits in &host_f16 {
            let v = f16_bits_to_f32(bits) as f64;
            sq += v * v;
        }
        let l2_norm = sq.sqrt();
        let f0 = f16_bits_to_f32(host_f16[0]);
        let f1 = f16_bits_to_f32(host_f16[1]);
        let f2 = f16_bits_to_f32(host_f16[2]);
        let f3 = f16_bits_to_f32(host_f16[3]);
        tracing::info!(
            tag,
            tokens = total_tokens,
            tok_idx,
            row_sha256 = %sha256_hex(bytemuck::cast_slice(&host_f16)),
            l2_norm = format_args!("{:.6}", l2_norm),
            first_4 = format_args!("[{:.6}, {:.6}, {:.6}, {:.6}]", f0, f1, f2, f3),
            "[layer-stats]"
        );
        Ok(())
    }

    /// Clean all non-checkpoint per-slot state when restoring a Pool3 prefix checkpoint into `slot`
    /// (preserves the just-restored GDN SSM/Conv + PLE Conv states while eliminating stale
    /// `raw_k_ring`, `seq_seen_tokens`, `slot_uploaded_bt_len`, and speculative drafter KV ring).
    pub(super) fn clear_non_ckpt_slot_state(&mut self, slot: usize, seq_id: SeqId) -> Result<()> {
        unsafe {
            zero_qsa_raw_k_rings_for_slot(&self.runtime, &self.stream, &self.qsa_pools, slot)?;
        }
        self.spec_drafter.reset_seq_slot(slot as u32);
        clear_slot_host_tracking(
            &mut self.slot_owner,
            &mut self.slot_uploaded_bt_len,
            &mut self.seq_seen_tokens,
            slot,
            seq_id,
        );
        Ok(())
    }

    /// Reset GDN + PLE recurrent states and speculative drafter KV ring for `slot`.
    pub(super) fn reset_slot_state(&mut self, slot: usize, seq_id: SeqId) -> Result<()> {
        self.ssd_restored_slots[slot] = false;
        unsafe {
            if let Some(ref ple_st) = self.ple_conv_state {
                let bytes = self.ple_state_buf_len * QWEN4_HC_HIDDEN * 2;
                let ptr = (ple_st.raw_mut_ptr() as *mut u8).add(slot * bytes) as *mut c_void;
                self.runtime.memset_zero_async(ptr, bytes, &self.stream)?;
            }
            let conv_bytes = self.gdn_conv_state_len * self.gdn_conv_ch * 2;
            let ssm_bytes = self.max_spec_slots * self.gdn_v_heads * 128 * 128 * 4;
            for gp in &self.gdn_pools {
                let cptr =
                    (gp.conv_state.raw_mut_ptr() as *mut u8).add(slot * conv_bytes) as *mut c_void;
                let sptr =
                    (gp.ssm_state.raw_mut_ptr() as *mut u8).add(slot * ssm_bytes) as *mut c_void;
                self.runtime.memset_zero_async(cptr, conv_bytes, &self.stream)?;
                self.runtime.memset_zero_async(sptr, ssm_bytes, &self.stream)?;
            }
        }
        self.clear_non_ckpt_slot_state(slot, seq_id)
    }

    /// Compute DCP-interleaved KV slot mapping (`cp_interleave = 1`): token at logical `pos`
    /// stores to rank `pos % dcp == dcp_rank` at `local_pos = pos / dcp`, else `-1`.
    #[inline]
    pub(super) fn compute_dcp_slot(&self, block_table: &[i32], pos: i32, global_slot: i64) -> i64 {
        compute_q4_dcp_slot(self.dcp, self.dcp_rank, block_table, pos, global_slot)
    }

    /// Rank 0 gathers PLE embeddings via zero-alloc `RealPleDiskTable::gather_tokens_from_prev2`
    /// and broadcasts across all TP ranks via `TpSyncState::broadcast_ple_buffer` (1 barrier pair).
    pub(super) fn gather_and_broadcast_ple(&mut self, plan: &StepPlan) -> Result<()> {
        let Some(ref ple_tbl) = self.ple_table else {
            self.host_ple_f16.clear();
            return Ok(());
        };
        if self.rank == 0 {
            self.ple_gather_buf.clear();
            for seq in &plan.sequences {
                let start_pos = seq.context_len.saturating_sub(seq.token_ids.len() as u32);
                ple_tbl.gather_tokens_from_prev2(
                    &seq.token_ids,
                    start_pos,
                    seq.ple_prev2_tokens,
                    &mut self.ple_gather_buf,
                )?;
            }
            self.tp_sync.broadcast_ple_buffer(
                0,
                Some(&self.ple_gather_buf),
                &mut self.host_ple_f16,
            );
        } else {
            self.tp_sync
                .broadcast_ple_buffer(self.rank as u32, None, &mut self.host_ple_f16);
        }
        Ok(())
    }

    /// Execute lossless FP16 TP AllReduce Sum on an explicit `target_stream` (`self.stream` or
    /// `self.stream_comm`) for Prefill (`!in_cuda_graph && elems >= 4096`), routing via:
    /// 1) `p2p_tp4_direct_rs_push4_fp16` (full-mesh P2P TP4),
    /// 2) `p2p_hier_pix_node_ar_fp16` (Dual-RC 2-level PIX+NODE), or
    /// 3) `NcclComm::all_reduce_f16` (lossless FP16 fallback).
    /// Strictly 100% lossless FP16 (no FP8/INT8 compression); Decode paths never call this.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn tp_allreduce_fp16_prefill_on_stream(
        &self,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_tokens: usize,
        hidden_size: usize,
        target_stream: &CudaStream,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        let elems = num_tokens * hidden_size;
        if self.tp <= 1 {
            if in_ptr != out_ptr as *const c_void {
                self.runtime
                    .memcpy_d2d_async(out_ptr, in_ptr, elems * 2, target_stream)?;
            }
            return Ok(());
        }

        if elems >= PREFILL_FP16_P2P_MIN_ELEMS {
            if let Some(ref c202_ar) = self.c202_prefill_ar {
                if self.tp == c202_ar.world_size() && elems <= c202_ar.cap_elems() {
                    return c202_ar.allreduce_fp16(self.rank, in_ptr, out_ptr, elems, target_stream);
                }
                if let Some(ref hp_ar) = self.host_pinned_ar {
                    if elems <= hp_ar.cap_elems() {
                        return hp_ar.allreduce_fp16(
                            self.rank,
                            in_ptr,
                            out_ptr,
                            elems,
                            target_stream,
                        );
                    }
                }
                if self.tp == c202_ar.world_size() {
                    return c202_ar.allreduce_fp16(self.rank, in_ptr, out_ptr, elems, target_stream);
                }
            }
            if let Some(ref hp_ar) = self.host_pinned_ar {
                return hp_ar.allreduce_fp16(self.rank, in_ptr, out_ptr, elems, target_stream);
            }
            if let Some(ref pp2p) = self.prefill_p2p {
                let mut off = 0usize;
                let mut all_ok = true;
                while off < elems {
                    let c_elems = (elems - off).min(pp2p.cap_elems);
                    let in_chunk = (in_ptr as *const u8).add(off * 2) as *const c_void;
                    let out_chunk = (out_ptr as *mut u8).add(off * 2) as *mut c_void;
                    let ar_buf_ptr = pp2p.ar_buf.raw_mut_ptr();
                    // Stage directly into UVA `pp2p.ar_buf` (`== peer_ptrs[rank]`) so the kernel
                    // skips internal publish/unpack copies (2 D2D copies total instead of 3).
                    if in_chunk != ar_buf_ptr as *const c_void {
                        self.runtime.memcpy_d2d_async(
                            ar_buf_ptr,
                            in_chunk,
                            c_elems * 2,
                            target_stream,
                        )?;
                    }
                    let status = match pp2p.route {
                        PrefillCollectiveRoute::Tp4DirectRsPush4 => {
                            self.aot.p2p_tp4_direct_rs_push4_fp16(
                                pp2p.peer_ptrs_host.as_ptr(),
                                ar_buf_ptr,
                                pp2p.ar_scratch.raw_mut_ptr(),
                                self.rank as i32,
                                self.tp as i32,
                                c_elems as i64,
                                target_stream.raw(),
                            )
                        }
                        PrefillCollectiveRoute::HierPixNodeAr { intra_group_size } => {
                            self.aot.p2p_hier_pix_node_ar_fp16(
                                pp2p.peer_ptrs_host.as_ptr(),
                                ar_buf_ptr,
                                pp2p.ar_scratch.raw_mut_ptr(),
                                self.rank as i32,
                                self.tp as i32,
                                intra_group_size as i32,
                                c_elems as i64,
                                target_stream.raw(),
                            )
                        }
                        _ => Err(Sm75Error::AotKernel {
                            status: SM75_ERR_UNSUPPORTED,
                            op: "prefill_p2p_ar",
                        }),
                    };
                    match status {
                        Ok(()) => {
                            if out_chunk != ar_buf_ptr {
                                self.runtime.memcpy_d2d_async(
                                    out_chunk,
                                    ar_buf_ptr as *const c_void,
                                    c_elems * 2,
                                    target_stream,
                                )?;
                            }
                            off += c_elems;
                        }
                        Err(Sm75Error::AotKernel {
                            status: SM75_ERR_UNSUPPORTED,
                            ..
                        }) if off == 0 => {
                            all_ok = false;
                            break;
                        }
                        Err(err) => return Err(err),
                    }
                }
                if all_ok {
                    return Ok(());
                }
            }
        }

        if self.runtime.has_nccl() {
            if let Some(ref comm_lock) = self.nccl_comm {
                let comm = comm_lock.lock().map_err(|_| {
                    Sm75Error::Internal(
                        "NcclComm mutex poisoned during prefill AllReduce".to_string(),
                    )
                })?;
                return comm.all_reduce_f16(in_ptr, out_ptr, elems, target_stream);
            }
        }
        self.tp_allreduce_fp16(in_ptr, out_ptr, num_tokens, hidden_size, false)
    }

    /// 2-Stream Half-Pipelined Lossless FP16 Prefill AllReduce + HyperConnection Overlap
    /// (Contract C-002 P0-1): overlaps Half-1 lossless FP16 AllReduce on `self.stream_comm`
    /// with Half-0 HyperConnection compute on `self.stream`, strictly isolated to Prefill
    /// (`!in_cuda_graph && has_prefill && total_tokens >= 64`).
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run_hc_block_prefill_overlapped(
        &mut self,
        cublas: &CublasHandle,
        hc_idx: HcTarget,
        hc_streams: *mut c_void,
        pending_unreduced: *const c_void,
        inj_logits: *mut c_void,
        out_block_in: *mut c_void,
        d_block_out_scratch: *mut c_void,
        total_tokens: usize,
    ) -> Result<()> {
        let t0 = ((total_tokens / 2) / 16) * 16;
        let t1 = total_tokens.saturating_sub(t0);
        if t0 < 32 || t1 < 32 {
            self.tp_allreduce_fp16_prefill_on_stream(
                pending_unreduced,
                d_block_out_scratch,
                total_tokens,
                QWEN4_HIDDEN_SIZE,
                &self.stream,
            )?;
            return self.run_hc_block_fused(
                cublas,
                hc_idx,
                hc_streams,
                None,
                Some(d_block_out_scratch as *const c_void),
                inj_logits,
                out_block_in,
                d_block_out_scratch,
                total_tokens,
                false,
            );
        }

        let pend_1 =
            (pending_unreduced as *const u8).add(t0 * QWEN4_HIDDEN_SIZE * 2) as *const c_void;
        let out_1 =
            (d_block_out_scratch as *mut u8).add(t0 * QWEN4_HIDDEN_SIZE * 2) as *mut c_void;
        let hc_1 = (hc_streams as *mut u8).add(t0 * QWEN4_HC_HIDDEN * 2) as *mut c_void;
        let inj_1 = (inj_logits as *mut u8).add(t0 * QWEN4_HC_COUNT * 2) as *mut c_void;
        let bin_1 = (out_block_in as *mut u8).add(t0 * QWEN4_HIDDEN_SIZE * 2) as *mut c_void;

        // 1. Fence `stream_comm` on producer completion on `self.stream`.
        self.comm_start_ev.record(&self.stream)?;
        self.stream_comm.wait_event(&self.comm_start_ev)?;

        // 2. Queue Half-0 AR -> `comm_half0_ev` -> Half-1 AR -> `comm_done_ev` on `stream_comm`.
        self.tp_allreduce_fp16_prefill_on_stream(
            pending_unreduced,
            d_block_out_scratch,
            t0,
            QWEN4_HIDDEN_SIZE,
            &self.stream_comm,
        )?;
        self.comm_half0_ev.record(&self.stream_comm)?;
        self.tp_allreduce_fp16_prefill_on_stream(
            pend_1,
            out_1,
            t1,
            QWEN4_HIDDEN_SIZE,
            &self.stream_comm,
        )?;
        self.comm_done_ev.record(&self.stream_comm)?;

        // 3. Run Half-0 HC on `self.stream` concurrently with Half-1 AR on `stream_comm`!
        self.stream.wait_event(&self.comm_half0_ev)?;
        self.run_hc_block_fused(
            cublas,
            hc_idx,
            hc_streams,
            None,
            Some(d_block_out_scratch as *const c_void),
            inj_logits,
            out_block_in,
            d_block_out_scratch,
            t0,
            false,
        )?;

        // 4. Wait for Half-1 AR completion and run Half-1 HC on `self.stream`.
        self.stream.wait_event(&self.comm_done_ev)?;
        self.run_hc_block_fused(
            cublas,
            hc_idx,
            hc_1,
            None,
            Some(out_1 as *const c_void),
            inj_1,
            bin_1,
            out_1,
            t1,
            false,
        )
    }

    /// Execute TP AllReduce Sum (`FP16 [num_tokens, hidden_size]`):
    /// - `tp <= 1`: zero-overhead D2D copy if `in_ptr != out_ptr`.
    /// - Decode (`in_cuda_graph` or `T <= MAX_DECODE_GRAPH_TOKENS`): 100% isolated Direct UVA P2P.
    /// - Prefill (`!in_cuda_graph && elems >= 4096`): lossless FP16 `p2p_tp4_direct_rs_push4_fp16`
    ///   / `p2p_hier_pix_node_ar_fp16` (via `SM75_ENABLE_P2P_DMA=auto|1`) or `NcclComm::all_reduce_f16`.
    pub(super) unsafe fn tp_allreduce_fp16(
        &self,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_tokens: usize,
        hidden_size: usize,
        in_cuda_graph: bool,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        let elems = num_tokens * hidden_size;
        if self.tp <= 1 {
            if in_ptr != out_ptr as *const c_void {
                self.runtime
                    .memcpy_d2d_async(out_ptr, in_ptr, elems * 2, &self.stream)?;
            }
            return Ok(());
        }

        // Prefill lossless FP16 HostPinnedPipe / Direct / Hier P2P AllReduce
        // (`!in_cuda_graph && !p2p_per_tok_ok && elems >= 4096`): strictly isolated from Decode!
        let p2p_per_tok_ok = self.can_use_p2p(num_tokens, hidden_size);
        if !in_cuda_graph
            && !p2p_per_tok_ok
            && elems >= PREFILL_FP16_P2P_MIN_ELEMS
            && (self.c202_prefill_ar.is_some()
                || self.host_pinned_ar.is_some()
                || self.prefill_p2p.is_some())
        {
            return self.tp_allreduce_fp16_prefill_on_stream(
                in_ptr,
                out_ptr,
                num_tokens,
                hidden_size,
                &self.stream,
            );
        }

        // R1A-6A: Keep Direct UVA P2P strictly for per-token multi-CTA decode (`T <= 64, H == 2048`);
        // route `T > 64` outside CUDA Graph directly to ONE single-shot `NcclComm::all_reduce_f16`!
        if !p2p_per_tok_ok && !in_cuda_graph && self.runtime.has_nccl() {
            if let Some(ref comm_lock) = self.nccl_comm {
                let comm = comm_lock.lock().map_err(|_| {
                    Sm75Error::Internal(
                        "NcclComm mutex poisoned during prefill AllReduce".to_string(),
                    )
                })?;
                return comm.all_reduce_f16(in_ptr, out_ptr, elems, &self.stream);
            }
        }

        if let Some(ref p2p) = self.p2p_buffers {
            if p2p.peers_initialized && p2p.max_elems >= hidden_size {
                if elems <= p2p.max_elems {
                    let args = p2p.build_args(
                        in_ptr,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        out_ptr,
                        num_tokens as i64,
                        hidden_size as i32,
                        QWEN4_RMS_EPS,
                    );
                    if elems <= 32_768 && (elems % 8) == 0 {
                        match self.aot.p2p_allreduce_hc_combine_norm_fp16(
                            &args,
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            0,
                            self.stream.raw(),
                        ) {
                            Ok(()) => return Ok(()),
                            Err(Sm75Error::AotKernel {
                                status: SM75_ERR_UNSUPPORTED,
                                ..
                            }) => {}
                            Err(err) => return Err(err),
                        }
                    }
                    return self
                        .aot
                        .p2p_allreduce_fp16_residual_rmsnorm(&args, self.stream.raw());
                }

                // Balanced chunking fallback when NCCL is unavailable or inside a CUDA Graph.
                let max_chunk_toks = (p2p.max_elems / hidden_size).max(1);
                let num_chunks = num_tokens.div_ceil(max_chunk_toks);
                let base_toks = num_tokens / num_chunks;
                let rem_toks = num_tokens % num_chunks;
                let mut offset = 0usize;
                for c in 0..num_chunks {
                    let ct = base_toks + usize::from(c < rem_toks);
                    let byte_off = offset * hidden_size * 2;
                    let args = p2p.build_args(
                        (in_ptr as *const u8).add(byte_off) as *const c_void,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        (out_ptr as *mut u8).add(byte_off) as *mut c_void,
                        ct as i64,
                        hidden_size as i32,
                        QWEN4_RMS_EPS,
                    );
                    self.aot
                        .p2p_allreduce_fp16_residual_rmsnorm(&args, self.stream.raw())?;
                    offset += ct;
                }
                return Ok(());
            }
        }

        Err(Sm75Error::Cuda {
            code: -1,
            msg: format!(
                "TP={} AllReduce requires initialized P2P peers or NcclComm",
                self.tp
            ),
        })
    }

    /// Prefill HC-SP ReduceScatter Sum (`FP16 [tp * shard_elems] -> [shard_elems]`):
    /// Contract C-106 priority:
    /// 1) BAR1-canary-verified lossless `p2p_push_reducescatter4_fp16` (PCIe-Switch full-mesh TP4),
    /// 2) Coarse-shard lossless `HostPinnedAllReduceState::reduce_scatter_coarse_fp16` (1 barrier + 1 H2D),
    /// 3) Copy-Engine DMA Hierarchical PIX+NODE RS,
    /// 4) Lossless `NcclComm::reduce_scatter_f16`.
    pub(super) unsafe fn hc_sp_reduce_scatter_f16(
        &self,
        send_ptr: *const c_void,
        recv_ptr: *mut c_void,
        shard_elems: usize,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        let total_elems = shard_elems * self.tp;
        if let Some(ref p2p) = self.prefill_p2p {
            if p2p.push_sp4_ok
                && self.tp == 4
                && total_elems <= p2p.cap_elems
                && self.aot.has_p2p_push_sp4()
            {
                if let Some(ref sig) = p2p.push_sig {
                    let seq = p2p.push_step_seq.fetch_add(1, Ordering::Relaxed);
                    if env_sp4_trace_enabled() {
                        tracing::info!(rank = self.rank, seq, shard_elems, total_elems,
                            "SP4 push RS submit");
                    }
                    let rc = self.aot.p2p_push_reducescatter4_fp16(
                        p2p.peer_ptrs_host.as_ptr(),
                        send_ptr,
                        recv_ptr,
                        p2p.push_peer_sigs_host.as_ptr(),
                        sig.raw_mut_ptr() as *mut u32,
                        seq,
                        self.rank as i32,
                        self.tp as i32,
                        total_elems as i64,
                        self.stream.raw(),
                    );
                    if env_sp4_trace_enabled() {
                        tracing::info!(rank = self.rank, seq, ok = rc.is_ok(), "SP4 push RS enqueued");
                    }
                    return rc;
                }
            }
        }
        if let Some(ref hp_ar) = self.host_pinned_ar {
            if total_elems >= PREFILL_FP16_P2P_MIN_ELEMS && total_elems <= hp_ar.cap_elems() {
                return hp_ar.reduce_scatter_coarse_fp16(
                    self.rank,
                    send_ptr,
                    recv_ptr,
                    shard_elems,
                    &self.stream,
                );
            }
        }
        if self.p2p_dma_mode.is_enabled_or_auto() {
            if let Some(ref p2p) = self.p2p_buffers {
                if p2p.prefill_peers_initialized
                    && shard_elems <= p2p.prefill_slot_elems
                    && self.aot.has_p2p_dma_collectives()
                {
                    let epoch = p2p.next_prefill_epoch();
                    return self.aot.p2p_dma_reducescatter_fp16(
                        send_ptr,
                        recv_ptr,
                        p2p.prefill_peer_buf_ptrs_host.as_ptr(),
                        p2p.prefill_peer_flag_ptrs.as_ptr() as *const u64,
                        p2p.prefill_staging.raw_mut_ptr(),
                        p2p.prefill_flags.raw_mut_ptr() as *mut u32,
                        epoch,
                        shard_elems as i64,
                        p2p.prefill_slot_elems as i64,
                        p2p.world_size as i32,
                        p2p.rank as i32,
                        p2p.pix_group_size as i32,
                        self.stream.raw(),
                    );
                }
            }
        }
        let comm = self
            .nccl_comm
            .as_ref()
            .ok_or_else(|| Sm75Error::Internal("NcclComm unavailable for HC-SP ReduceScatter".into()))?
            .lock()
            .map_err(|_| Sm75Error::Internal("NcclComm poisoned".into()))?;
        comm.reduce_scatter_f16(send_ptr, recv_ptr, shard_elems, &self.stream)
    }

    /// Prefill HC-SP AllGather (`FP16 [shard_elems] -> [tp * shard_elems]`):
    /// Contract C-106 priority:
    /// 1) BAR1-canary-verified lossless `p2p_push_allgather4_fp16` (PCIe-Switch full-mesh TP4),
    /// 2) Coarse-shard lossless `HostPinnedAllReduceState::allgather_coarse_fp16` (1 barrier + 1 H2D),
    /// 3) Copy-Engine DMA Hierarchical PIX+NODE AG,
    /// 4) Lossless `NcclComm::all_gather_f16`.
    pub(super) unsafe fn hc_sp_all_gather_f16(
        &self,
        send_ptr: *const c_void,
        recv_ptr: *mut c_void,
        shard_elems: usize,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        let total_elems = shard_elems * self.tp;
        if let Some(ref p2p) = self.prefill_p2p {
            if p2p.push_sp4_ok
                && self.tp == 4
                && total_elems <= p2p.cap_elems
                && self.aot.has_p2p_push_sp4()
            {
                if let Some(ref sig) = p2p.push_sig {
                    let seq = p2p.push_step_seq.fetch_add(1, Ordering::Relaxed);
                    // The kernel unpacks into a distinct local output before its completion
                    // barrier. A later D2D copy from ar_buf races the next peer push.
                    if env_sp4_trace_enabled() {
                        tracing::info!(rank = self.rank, seq, shard_elems, total_elems,
                            "SP4 push AG submit");
                    }
                    let rc = self.aot.p2p_push_allgather4_fp16(
                        p2p.peer_ptrs_host.as_ptr(),
                        send_ptr,
                        recv_ptr,
                        p2p.push_peer_sigs_host.as_ptr(),
                        sig.raw_mut_ptr() as *mut u32,
                        seq,
                        self.rank as i32,
                        self.tp as i32,
                        shard_elems as i64,
                        self.stream.raw(),
                    );
                    if env_sp4_trace_enabled() {
                        tracing::info!(rank = self.rank, seq, ok = rc.is_ok(), "SP4 push AG enqueued");
                    }
                    return rc;
                }
            }
        }
        if let Some(ref hp_ar) = self.host_pinned_ar {
            if total_elems >= PREFILL_FP16_P2P_MIN_ELEMS && total_elems <= hp_ar.cap_elems() {
                return hp_ar.allgather_coarse_fp16(
                    self.rank,
                    send_ptr,
                    recv_ptr,
                    shard_elems,
                    &self.stream,
                );
            }
        }
        if self.p2p_dma_mode.is_enabled_or_auto() {
            if let Some(ref p2p) = self.p2p_buffers {
                if p2p.prefill_peers_initialized
                    && shard_elems <= p2p.prefill_slot_elems
                    && self.aot.has_p2p_dma_collectives()
                {
                    let epoch = p2p.next_prefill_epoch();
                    return self.aot.p2p_dma_allgather_fp16(
                        send_ptr,
                        recv_ptr,
                        p2p.prefill_peer_buf_ptrs_host.as_ptr(),
                        p2p.prefill_peer_flag_ptrs.as_ptr() as *const u64,
                        p2p.prefill_staging.raw_mut_ptr(),
                        p2p.prefill_flags.raw_mut_ptr() as *mut u32,
                        epoch,
                        shard_elems as i64,
                        p2p.prefill_slot_elems as i64,
                        p2p.world_size as i32,
                        p2p.rank as i32,
                        p2p.pix_group_size as i32,
                        self.stream.raw(),
                    );
                }
            }
        }
        let comm = self
            .nccl_comm
            .as_ref()
            .ok_or_else(|| Sm75Error::Internal("NcclComm unavailable for HC-SP AllGather".into()))?
            .lock()
            .map_err(|_| Sm75Error::Internal("NcclComm poisoned".into()))?;
        comm.all_gather_f16(send_ptr, recv_ptr, shard_elems, &self.stream)
    }

    /// Execute one HyperConnection block with optional fused single-CTA P2P AllReduce + HC Combine Norm.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run_hc_block_fused(
        &mut self,
        cublas: &CublasHandle,
        hc_idx: HcTarget,
        hc_streams: *mut c_void,
        pending_unreduced: Option<*const c_void>,
        pending_reduced: Option<*const c_void>,
        inj_logits: *mut c_void,
        out_block_in: *mut c_void,
        d_block_out_scratch: *mut c_void,
        num_tokens: usize,
        in_cuda_graph: bool,
    ) -> Result<()> {
        let (hc_norm_ptr, has_inject, hc_is_split_int8, hc_is_split_w8a8, hc_w_up_is_humming) =
            match hc_idx {
                HcTarget::Attn(l) => {
                    let hc = &self.layers[l].attn_hc;
                    let (is_i8, is_w8a8, wu_hum) = match &hc.weights {
                        HcWeightRepr::Split { w_down, w_up, .. } => (
                            w_down.is_int8() && w_up.is_int8(),
                            w_down.is_w8a8() && w_up.is_w8a8(),
                            w_up.as_int8_flat().is_some_and(|w| w.bs_is_humming_layout),
                        ),
                        HcWeightRepr::FusedFp16 { .. } => (false, false, false),
                    };
                    (hc.hc_norm.as_ptr(), hc.has_inject, is_i8, is_w8a8, wu_hum)
                }
                HcTarget::Mlp(l) => {
                    let hc = &self.layers[l].mlp_hc;
                    let (is_i8, is_w8a8, wu_hum) = match &hc.weights {
                        HcWeightRepr::Split { w_down, w_up, .. } => (
                            w_down.is_int8() && w_up.is_int8(),
                            w_down.is_w8a8() && w_up.is_w8a8(),
                            w_up.as_int8_flat().is_some_and(|w| w.bs_is_humming_layout),
                        ),
                        HcWeightRepr::FusedFp16 { .. } => (false, false, false),
                    };
                    (hc.hc_norm.as_ptr(), hc.has_inject, is_i8, is_w8a8, wu_hum)
                }
                HcTarget::Final => {
                    let hc = &self.final_hc_mixer;
                    let (is_i8, is_w8a8, wu_hum) = match &hc.weights {
                        HcWeightRepr::Split { w_down, w_up, .. } => (
                            w_down.is_int8() && w_up.is_int8(),
                            w_down.is_w8a8() && w_up.is_w8a8(),
                            w_up.as_int8_flat().is_some_and(|w| w.bs_is_humming_layout),
                        ),
                        HcWeightRepr::FusedFp16 { .. } => (false, false, false),
                    };
                    (hc.hc_norm.as_ptr(), hc.has_inject, is_i8, is_w8a8, wu_hum)
                }
            };
        let out_next_inj = if has_inject { Some(inj_logits) } else { None };
        let use_fused_decode_w8a16 = num_tokens <= 8
            && !self.decode_w8a8
            && hc_is_split_int8
            && self.has_hc_fused_int8
            && num_tokens <= QWEN4_HC_DECODE_PARTIAL_MAX_M;

        let prof_on = !in_cuda_graph && self.profiler.is_some();
        let mark = self.arena.checkpoint();

        // Contract C-106 HC Prefill INT8 IMMA (`SM75_PREFILL_HC_IMMA=1`, default ON for
        // `M > 8 && !in_cuda_graph`): invokes `hc_stage1_norm_int8_inj_sm75` -> Humming `w_down`
        // -> `hc_silu_div_to_int8_g128` -> `hc_stage2_up_imma_gate_mix_sm75`, eliminating 80 MB
        // `d_xn`, cuBLAS `w_inj` re-read, and 80 MB `d_gate` DRAM! Decode & CUDA Graph untouched.
        let use_prefill_hc_imma = !in_cuda_graph
            && num_tokens > 8
            && hc_is_split_w8a8
            && hc_w_up_is_humming
            && self.has_hc_fused_int8
            && self.aot.has_hc_prefill_imma()
            && env_prefill_hc_imma_enabled();
        if use_prefill_hc_imma {
            let imma_need = num_tokens
                * (QWEN4_HC_HIDDEN + 256 + QWEN4_HC_COUNT * 4 + QWEN4_HC_LOWRANK * 3 + 128)
                + 4 * 1024 * 1024;
            if self.arena.remaining_bytes() >= imma_need {
                let stage1_block_out_ptr: *const c_void = if let Some(local_ptr) = pending_unreduced
                {
                    if self.tp > 1 {
                        let t_ar =
                            prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        self.tp_allreduce_fp16(
                            local_ptr,
                            d_block_out_scratch,
                            num_tokens,
                            QWEN4_HIDDEN_SIZE,
                            in_cuda_graph,
                        )?;
                        prof_end_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                            t_ar,
                            PROF_COMM_AR,
                        )?;
                        d_block_out_scratch as *const c_void
                    } else {
                        local_ptr
                    }
                } else {
                    pending_reduced.unwrap_or(std::ptr::null())
                };

                let d_s1_q = self.arena.alloc((num_tokens * QWEN4_HC_HIDDEN).max(16))?;
                let d_s1_s = self
                    .arena
                    .alloc_typed::<f32>((num_tokens * (QWEN4_HC_HIDDEN / INT8_GROUP_SIZE)).max(4))?;
                let d_rrms = self
                    .arena
                    .alloc_typed::<f32>((num_tokens * QWEN4_HC_COUNT).max(4))?;
                let d_down = self.arena.alloc((num_tokens * QWEN4_HC_LOWRANK * 2).max(16))?;
                let d_down_q = self.arena.alloc((num_tokens * QWEN4_HC_LOWRANK).max(16))?;
                let d_down_s = self
                    .arena
                    .alloc_typed::<f32>((num_tokens * (QWEN4_HC_LOWRANK / INT8_GROUP_SIZE)).max(4))?;
                let humming_locks = if hc_prefill_stream_k_allowed(env_qwen4_hc_no_stream_k(), in_cuda_graph, num_tokens) {
            self.humming_locks.raw_mut_ptr() as *mut i32
        } else {
            std::ptr::null_mut()
        };

                let t_hc_imma =
                    prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                let imma_res = {
                    let hc = match hc_idx {
                        HcTarget::Attn(l) => &self.layers[l].attn_hc,
                        HcTarget::Mlp(l) => &self.layers[l].mlp_hc,
                        HcTarget::Final => &self.final_hc_mixer,
                    };
                    if let HcWeightRepr::Split {
                        w_down,
                        w_inj,
                        w_up,
                    } = &hc.weights
                    {
                        let wd = w_down.as_int8_flat().unwrap();
                        let wu = w_up.as_int8_flat().unwrap();
                        let w_inj_ptr = if has_inject {
                            w_inj.as_ref().map_or(std::ptr::null(), DeviceBuffer::as_ptr)
                        } else {
                            std::ptr::null()
                        };
                        match self.aot.hc_stage1_norm_int8_inj_sm75(
                            hc_streams,
                            stage1_block_out_ptr,
                            hc_norm_ptr,
                            w_inj_ptr,
                            d_s1_q.as_mut_ptr() as *mut i8,
                            d_s1_s.as_mut_ptr() as *mut f32,
                            d_rrms.as_mut_ptr() as *mut f32,
                            inj_logits,
                            num_tokens as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            QWEN4_RMS_EPS,
                            self.stream.raw(),
                        ) {
                            Ok(()) => {
                                dispatch_w8a8_int8_weight(
                                    &self.aot,
                                    &self.stream,
                                    self.num_sms,
                                    sk_locks_for_m(humming_locks, num_tokens),
                                    num_tokens,
                                    QWEN4_HC_LOWRANK,
                                    QWEN4_HC_HIDDEN,
                                    d_s1_q.as_ptr() as *const i8,
                                    d_s1_s.as_ptr() as *const f32,
                                    wd,
                                    d_down.as_mut_ptr(),
                                )?;
                                self.aot.hc_silu_div_to_int8_g128(
                                    d_down.as_ptr(),
                                    d_down_q.as_mut_ptr() as *mut i8,
                                    d_down_s.as_mut_ptr() as *mut f32,
                                    num_tokens as i32,
                                    QWEN4_HC_LOWRANK as i32,
                                    QWEN4_HC_COUNT as i32,
                                    self.stream.raw(),
                                )?;
                                self.aot.hc_stage2_up_imma_gate_mix_sm75(
                                    d_down_q.as_ptr() as *const i8,
                                    d_down_s.as_ptr() as *const f32,
                                    wu.qweight_flat.as_ptr() as *const i8,
                                    wu.w_scale.as_ptr() as *const f32,
                                    hc_streams as *const c_void,
                                    d_rrms.as_ptr() as *const f32,
                                    hc_norm_ptr,
                                    std::ptr::null(),
                                    out_block_in,
                                    num_tokens as i32,
                                    QWEN4_HIDDEN_SIZE as i32,
                                    QWEN4_HC_LOWRANK as i32,
                                    self.stream.raw(),
                                )?;
                                Ok(true)
                            }
                            Err(Sm75Error::AotKernel {
                                status: SM75_ERR_UNSUPPORTED,
                                ..
                            }) => Ok(false),
                            Err(err) => Err(err),
                        }
                    } else {
                        Ok(false)
                    }
                };
                if imma_res? {
                    prof_end_opt(
                        &mut self.profiler,
                        &self.runtime,
                        &self.stream,
                        prof_on,
                        t_hc_imma,
                        PROF_HC,
                    )?;
                    self.arena.restore(mark);
                    return Ok(());
                }
                self.arena.restore(mark);
            }
        }

        let d_xn = self.arena.alloc(num_tokens * QWEN4_HC_HIDDEN * 2)?;

        // Prefill `M = 2560` (`2560 * 8192 = 20 MiB > 10 MiB` static `int8_act_scratch`):
        // spill Stage-1 INT8 `(q, s)` cleanly into temporary `self.arena` (0 B resident VRAM,
        // strictly `!in_cuda_graph`) so `hc_combine_norm_to_int8_g128` + single-launch `w_down`
        // avoid re-reading `40 MiB` `d_xn` + 2x chunked `quantize_dynamic` per HC block!
        let stage1_elems = num_tokens * QWEN4_HC_HIDDEN;
        let stage1_want_int8 = num_tokens > 8 && hc_is_split_w8a8 && self.has_hc_fused_int8;
        let stage1_q_bytes = stage1_elems;
        let stage1_s_elems = num_tokens * (QWEN4_HC_HIDDEN / INT8_GROUP_SIZE);
        let stage1_s_bytes = stage1_s_elems * 4;
        let stage2_needed_bytes =
            num_tokens * (QWEN4_HC_HIDDEN + QWEN4_HC_LOWRANK) * 2 + 16 * 1024 * 1024;
        let (stage1_q_ptr, stage1_s_ptr, use_fused_stage1_int8) = if stage1_want_int8
            && self.int8_act_scratch.cap_elems >= stage1_elems
        {
            (
                self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8,
                self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32,
                true,
            )
        } else if stage1_want_int8
            && !in_cuda_graph
            && self.arena.remaining_bytes() >= stage1_q_bytes + stage1_s_bytes + stage2_needed_bytes
        {
            let dq = self.arena.alloc(stage1_q_bytes.max(16))?;
            let ds = self.arena.alloc_typed::<f32>(stage1_s_elems.max(4))?;
            (dq.as_mut_ptr() as *mut i8, ds.as_mut_ptr() as *mut f32, true)
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut(), false)
        };

        // Stage 1: Fused P2P AllReduce + HC Combine + (1+w) RMSNorm (1 single-CTA kernel for T<=16!),
        // or Prefill fused `hc_combine_norm_to_int8_g128` (emits FP16 `d_xn` + INT8 `(q,s)` in 1 pass),
        // or fallback AllReduce + `hc_combine_norm_fp16`.
        let mut did_fused = false;
        let mut stage1_emitted_int8 = false;
        if let Some(local_ptr) = pending_unreduced {
            if num_tokens <= P2P_PER_TOK_MAX_TOKENS
                && self.can_use_p2p(num_tokens, QWEN4_HIDDEN_SIZE)
            {
                if let Some(ref p2p) = self.p2p_buffers {
                    let p2p_args = p2p.build_args(
                        local_ptr,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        num_tokens as i64,
                        QWEN4_HIDDEN_SIZE as i32,
                        QWEN4_RMS_EPS,
                    );
                    let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    match self.aot.p2p_allreduce_hc_combine_norm_fp16(
                        &p2p_args,
                        hc_streams as *const c_void,
                        inj_logits as *const c_void,
                        hc_norm_ptr,
                        hc_streams,
                        d_xn.as_mut_ptr(),
                        QWEN4_HC_COUNT as i32,
                        self.stream.raw(),
                    ) {
                        Ok(()) => {
                            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
                            did_fused = true;
                        }
                        Err(Sm75Error::AotKernel {
                            status: SM75_ERR_UNSUPPORTED,
                            ..
                        }) => {}
                        Err(err) => return Err(err),
                    }
                }
            }
            if !did_fused {
                let reduced_ptr = if self.tp > 1 {
                    let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    self.tp_allreduce_fp16(
                        local_ptr,
                        d_block_out_scratch,
                        num_tokens,
                        QWEN4_HIDDEN_SIZE,
                        in_cuda_graph,
                    )?;
                    prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
                    d_block_out_scratch as *const c_void
                } else {
                    local_ptr
                };
                let t_hc = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                if use_fused_stage1_int8 {
                    self.aot.hc_combine_norm_to_int8_g128(
                        hc_streams as *const c_void,
                        reduced_ptr,
                        inj_logits as *const c_void,
                        hc_norm_ptr,
                        hc_streams,
                        d_xn.as_mut_ptr(),
                        stage1_q_ptr,
                        stage1_s_ptr,
                        num_tokens as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        QWEN4_HC_COUNT as i32,
                        QWEN4_RMS_EPS,
                        self.stream.raw(),
                    )?;
                    stage1_emitted_int8 = true;
                } else {
                    self.aot.hc_combine_norm_fp16(
                        hc_streams as *const c_void,
                        reduced_ptr,
                        inj_logits as *const c_void,
                        hc_norm_ptr,
                        hc_streams,
                        d_xn.as_mut_ptr(),
                        num_tokens as i64,
                        QWEN4_HIDDEN_SIZE as i32,
                        QWEN4_HC_COUNT as i32,
                        QWEN4_RMS_EPS,
                        self.stream.raw(),
                    )?;
                }
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_hc, PROF_HC)?;
                did_fused = true;
            }
        }

        if !did_fused {
            let out_res_ptr = if pending_reduced.is_some() {
                hc_streams
            } else {
                std::ptr::null_mut()
            };
            let t_hc = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            if use_fused_stage1_int8 {
                self.aot.hc_combine_norm_to_int8_g128(
                    hc_streams as *const c_void,
                    pending_reduced.unwrap_or(std::ptr::null()),
                    if pending_reduced.is_some() {
                        inj_logits as *const c_void
                    } else {
                        std::ptr::null()
                    },
                    hc_norm_ptr,
                    out_res_ptr,
                    d_xn.as_mut_ptr(),
                    stage1_q_ptr,
                    stage1_s_ptr,
                    num_tokens as i32,
                    QWEN4_HIDDEN_SIZE as i32,
                    QWEN4_HC_COUNT as i32,
                    QWEN4_RMS_EPS,
                    self.stream.raw(),
                )?;
                stage1_emitted_int8 = true;
            } else {
                self.aot.hc_combine_norm_fp16(
                    hc_streams as *const c_void,
                    pending_reduced.unwrap_or(std::ptr::null()),
                    if pending_reduced.is_some() {
                        inj_logits as *const c_void
                    } else {
                        std::ptr::null()
                    },
                    hc_norm_ptr,
                    out_res_ptr,
                    d_xn.as_mut_ptr(),
                    num_tokens as i64,
                    QWEN4_HIDDEN_SIZE as i32,
                    QWEN4_HC_COUNT as i32,
                    QWEN4_RMS_EPS,
                    self.stream.raw(),
                )?;
            }
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_hc, PROF_HC)?;
        }

        // Stage 2: Down-projection + injection logits + SiLU/4 + Up-projection + Gate-mix.
        // - `FusedFp16` (`--dense-quant fp16`): exact 2-kernel fused FP16 GEMV on `M <= 8`.
        // - `Split` (Wave R1-B.2 Turbo INT8):
        //   * Decode (`M <= 8`, `!decode_w8a8`, `has_hc_fused_int8`): 2-kernel zero-act-quant W8A16
        //     (`hc_down_inj_gemv_w8a16` + `hc_up_gate_mix_gemv_w8a16`, `split_k = 4`, 0 DRAM round-trips!);
        //   * Prefill (`M > 8`, `has_hc_fused_int8`): fused Stage-1 `(q,s)` -> Humming `w_down` (`sk=1`)
        //     + FP16 `w_inj` + fused `hc_silu_div_to_int8_g128` -> Humming `w_up` -> `hc_gate_mix_fp16`!
        let humming_locks = if hc_prefill_stream_k_allowed(env_qwen4_hc_no_stream_k(), in_cuda_graph, num_tokens) {
            self.humming_locks.raw_mut_ptr() as *mut i32
        } else {
            std::ptr::null_mut()
        };
        let t_hc2 = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
        {
            let hc = match hc_idx {
                HcTarget::Attn(l) => &self.layers[l].attn_hc,
                HcTarget::Mlp(l) => &self.layers[l].mlp_hc,
                HcTarget::Final => &self.final_hc_mixer,
            };
            match &hc.weights {
                HcWeightRepr::FusedFp16 { w_down_inj, w_up } => {
                    let d_down_act = self.arena.alloc(num_tokens * QWEN4_HC_LOWRANK * 2)?;
                    let w_down_inj_ptr = w_down_inj.as_ptr();
                    let w_up_ptr = w_up.as_ptr();
                    if num_tokens <= 8 {
                        let inj_dst = out_next_inj.unwrap_or(std::ptr::null_mut());
                        self.aot.hc_down_inj_silu_gemv_fp16(
                            d_xn.as_ptr(),
                            w_down_inj_ptr,
                            d_down_act.as_mut_ptr(),
                            inj_dst,
                            num_tokens as i32,
                            QWEN4_HC_LOWRANK as i32,
                            QWEN4_HC_COUNT as i32,
                            QWEN4_HC_HIDDEN as i32,
                            self.stream.raw(),
                        )?;
                        self.aot.hc_up_gate_mix_gemv_fp16(
                            d_down_act.as_ptr(),
                            w_up_ptr,
                            d_xn.as_ptr(),
                            out_block_in,
                            num_tokens as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            QWEN4_HC_COUNT as i32,
                            QWEN4_HC_LOWRANK as i32,
                            self.stream.raw(),
                        )?;
                    } else {
                        let d_gate = self.arena.alloc(num_tokens * QWEN4_HC_HIDDEN * 2)?;
                        let d_down = self.arena.alloc(num_tokens * QWEN4_HC_LOWRANK * 2)?;
                        linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            num_tokens,
                            QWEN4_HC_LOWRANK,
                            QWEN4_HC_HIDDEN,
                            d_xn.as_ptr(),
                            w_down_inj_ptr,
                            d_down.as_mut_ptr(),
                        )?;
                        if has_inject {
                            if let Some(inj_dst) = out_next_inj {
                                let w_inj_ptr = (w_down_inj_ptr as *const u8)
                                    .add(QWEN4_HC_LOWRANK * QWEN4_HC_HIDDEN * 2)
                                    as *const c_void;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    num_tokens,
                                    QWEN4_HC_COUNT,
                                    QWEN4_HC_HIDDEN,
                                    d_xn.as_ptr(),
                                    w_inj_ptr,
                                    inj_dst,
                                )?;
                            }
                        }
                        self.aot.hc_silu_div_fp16(
                            d_down.as_ptr(),
                            d_down_act.as_mut_ptr(),
                            num_tokens as i64,
                            QWEN4_HC_LOWRANK as i32,
                            QWEN4_HC_COUNT as i32,
                            self.stream.raw(),
                        )?;
                        linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            num_tokens,
                            QWEN4_HC_HIDDEN,
                            QWEN4_HC_LOWRANK,
                            d_down_act.as_ptr(),
                            w_up_ptr,
                            d_gate.as_mut_ptr(),
                        )?;
                        self.aot.hc_gate_mix_fp16(
                            d_xn.as_ptr(),
                            d_gate.as_ptr(),
                            out_block_in,
                            num_tokens as i64,
                            QWEN4_HIDDEN_SIZE as i32,
                            QWEN4_HC_COUNT as i32,
                            self.stream.raw(),
                        )?;
                    }
                }
                HcWeightRepr::Split {
                    w_down,
                    w_inj,
                    w_up,
                } => {
                    if use_fused_decode_w8a16 {
                        let wd = w_down.as_int8_flat().unwrap();
                        let wu = w_up.as_int8_flat().unwrap();
                        let (w_inj_ptr, inj_dst_ptr) = match (w_inj.as_ref(), out_next_inj) {
                            (Some(b), Some(dst)) => (b.as_ptr(), dst),
                            _ => (std::ptr::null(), std::ptr::null_mut()),
                        };
                        let split_k = QWEN4_HC_DECODE_SPLIT_K as i32;
                        self.aot.hc_down_inj_gemv_w8a16(
                            d_xn.as_ptr(),
                            wd.qweight_flat.as_ptr() as *const i8,
                            wd.w_scale.as_ptr() as *const f32,
                            w_inj_ptr,
                            self.int8_act_scratch.hc_down_partial.raw_mut_ptr() as *mut f32,
                            inj_dst_ptr,
                            num_tokens as i32,
                            QWEN4_HC_HIDDEN as i32,
                            QWEN4_HC_LOWRANK as i32,
                            QWEN4_HC_COUNT as i32,
                            i32::from(wd.bs_is_humming_layout),
                            split_k,
                            self.stream.raw(),
                        )?;
                        self.aot.hc_up_gate_mix_gemv_w8a16(
                            self.int8_act_scratch.hc_down_partial.as_ptr() as *const f32,
                            wu.qweight_flat.as_ptr() as *const i8,
                            wu.w_scale.as_ptr() as *const f32,
                            d_xn.as_ptr(),
                            out_block_in,
                            num_tokens as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            QWEN4_HC_LOWRANK as i32,
                            QWEN4_HC_COUNT as i32,
                            i32::from(wu.bs_is_humming_layout),
                            split_k,
                            self.stream.raw(),
                        )?;
                    } else {
                        let d_down = self.arena.alloc(num_tokens * QWEN4_HC_LOWRANK * 2)?;
                        if stage1_emitted_int8 {
                            let wd = w_down.as_int8_flat().unwrap();
                            dispatch_w8a8_int8_weight(
                                &self.aot,
                                &self.stream,
                                self.num_sms,
                                sk_locks_for_m(humming_locks, num_tokens),
                                num_tokens,
                                QWEN4_HC_LOWRANK,
                                QWEN4_HC_HIDDEN,
                                stage1_q_ptr as *const i8,
                                stage1_s_ptr as *const f32,
                                wd,
                                d_down.as_mut_ptr(),
                            )?;
                        } else {
                            dispatch_dense_linear(
                                &self.aot,
                                cublas,
                                &self.stream,
                                &mut self.arena,
                                &self.int8_act_scratch,
                                self.num_sms,
                                self.decode_w8a8,
                                humming_locks,
                                num_tokens,
                                QWEN4_HC_LOWRANK,
                                QWEN4_HC_HIDDEN,
                                d_xn.as_ptr(),
                                w_down,
                                d_down.as_mut_ptr(),
                            )?;
                        }
                        if let (Some(w_inj_buf), Some(inj_dst)) = (w_inj.as_ref(), out_next_inj) {
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                num_tokens,
                                QWEN4_HC_COUNT,
                                QWEN4_HC_HIDDEN,
                                d_xn.as_ptr(),
                                w_inj_buf.as_ptr(),
                                inj_dst,
                            )?;
                        }
                        // Final Track I Closure: Fused Prefill SM75 Tensor-Core `w_up + gate_mix`
                        // (`split_k = -1` sentinel on `hc_up_gate_mix_gemv_w8a16`, eliminating
                        // `d_gate [M, 8192]` allocation & write+read = `-13.4 GB` DRAM per chunk!).
                        let mut up_gate_fused_done = false;
                        if !in_cuda_graph
                            && num_tokens > 8
                            && self.has_hc_fused_int8
                            && env_prefill_hc_up_fused()
                            && QWEN4_HC_COUNT == 4
                            && (QWEN4_HC_LOWRANK % 128) == 0
                            && (QWEN4_HIDDEN_SIZE % 64) == 0
                        {
                            if let Some(wu) = w_up.as_int8_flat() {
                                match self.aot.hc_up_gate_mix_gemv_w8a16(
                                    d_down.as_ptr() as *const f32, // sentinel `split_k = -1`: raw pre-SiLU FP16 `d_down`
                                    wu.qweight_flat.as_ptr() as *const i8,
                                    wu.w_scale.as_ptr() as *const f32,
                                    d_xn.as_ptr(),
                                    out_block_in,
                                    num_tokens as i32,
                                    QWEN4_HIDDEN_SIZE as i32,
                                    QWEN4_HC_LOWRANK as i32,
                                    QWEN4_HC_COUNT as i32,
                                    i32::from(wu.bs_is_humming_layout),
                                    -1,
                                    self.stream.raw(),
                                ) {
                                    Ok(()) => up_gate_fused_done = true,
                                    Err(Sm75Error::AotKernel {
                                        status: SM75_ERR_UNSUPPORTED,
                                        ..
                                    }) => {}
                                    Err(err) => return Err(err),
                                }
                            }
                        }
                        if !up_gate_fused_done {
                            let d_gate = self.arena.alloc(num_tokens * QWEN4_HC_HIDDEN * 2)?;
                            if let (true, DenseLinearWeight::Int8W8A8(wu)) = (
                                (num_tokens > 8 || self.decode_w8a8) && self.has_hc_fused_int8,
                                w_up,
                            ) {
                                let chunk_m = int8_scratch_chunk_rows(
                                    self.int8_act_scratch.cap_elems,
                                    QWEN4_HC_LOWRANK,
                                );
                                if chunk_m > 0 {
                                    let q_ptr = self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8;
                                    let s_ptr = self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32;
                                    let mut m_off = 0usize;
                                    while m_off < num_tokens {
                                        let cm = (num_tokens - m_off).min(chunk_m);
                                        let down_chunk = (d_down.as_ptr() as *const u8)
                                            .add(m_off * QWEN4_HC_LOWRANK * 2)
                                            as *const c_void;
                                        let gate_chunk = (d_gate.as_mut_ptr() as *mut u8)
                                            .add(m_off * QWEN4_HC_HIDDEN * 2)
                                            as *mut c_void;
                                        self.aot.hc_silu_div_to_int8_g128(
                                            down_chunk,
                                            q_ptr,
                                            s_ptr,
                                            cm as i32,
                                            QWEN4_HC_LOWRANK as i32,
                                            QWEN4_HC_COUNT as i32,
                                            self.stream.raw(),
                                        )?;
                                        dispatch_w8a8_int8_weight(
                                            &self.aot,
                                            &self.stream,
                                            self.num_sms,
                                            sk_locks_for_m(humming_locks, cm),
                                            cm,
                                            QWEN4_HC_HIDDEN,
                                            QWEN4_HC_LOWRANK,
                                            q_ptr as *const i8,
                                            s_ptr as *const f32,
                                            wu,
                                            gate_chunk,
                                        )?;
                                        m_off += cm;
                                    }
                                } else {
                                    let (q_ptr, s_ptr, act_mark) = acquire_int8_act_ptrs(
                                        &self.int8_act_scratch,
                                        &mut self.arena,
                                        num_tokens,
                                        QWEN4_HC_LOWRANK,
                                    )?;
                                    let up_res = (|| -> Result<()> {
                                        self.aot.hc_silu_div_to_int8_g128(
                                            d_down.as_ptr(),
                                            q_ptr,
                                            s_ptr,
                                            num_tokens as i32,
                                            QWEN4_HC_LOWRANK as i32,
                                            QWEN4_HC_COUNT as i32,
                                            self.stream.raw(),
                                        )?;
                                        dispatch_w8a8_int8_weight(
                                            &self.aot,
                                            &self.stream,
                                            self.num_sms,
                                            sk_locks_for_m(humming_locks, num_tokens),
                                            num_tokens,
                                            QWEN4_HC_HIDDEN,
                                            QWEN4_HC_LOWRANK,
                                            q_ptr as *const i8,
                                            s_ptr as *const f32,
                                            wu,
                                            d_gate.as_mut_ptr(),
                                        )
                                    })();
                                    if let Some(m_ck) = act_mark {
                                        self.arena.restore(m_ck);
                                    }
                                    up_res?;
                                }
                            } else {
                                let d_down_act = self.arena.alloc(num_tokens * QWEN4_HC_LOWRANK * 2)?;
                                self.aot.hc_silu_div_fp16(
                                    d_down.as_ptr(),
                                    d_down_act.as_mut_ptr(),
                                    num_tokens as i64,
                                    QWEN4_HC_LOWRANK as i32,
                                    QWEN4_HC_COUNT as i32,
                                    self.stream.raw(),
                                )?;
                                dispatch_dense_linear(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    &self.int8_act_scratch,
                                    self.num_sms,
                                    self.decode_w8a8,
                                    humming_locks,
                                    num_tokens,
                                    QWEN4_HC_HIDDEN,
                                    QWEN4_HC_LOWRANK,
                                    d_down_act.as_ptr(),
                                    w_up,
                                    d_gate.as_mut_ptr(),
                                )?;
                            }
                            self.aot.hc_gate_mix_fp16(
                                d_xn.as_ptr(),
                                d_gate.as_ptr(),
                                out_block_in,
                                num_tokens as i64,
                                QWEN4_HIDDEN_SIZE as i32,
                                QWEN4_HC_COUNT as i32,
                                self.stream.raw(),
                            )?;
                        }
                    }
                }
            }
        }
        prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_hc2, PROF_HC)?;

        self.arena.restore(mark);
        Ok(())
    }
}
