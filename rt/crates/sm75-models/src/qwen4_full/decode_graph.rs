use super::*;

impl Qwen4FullGpuRunner {
    /// `#2032` zero-alloc persistent eager DFlash2 auxiliary hidden buffer (`[T, 5, 2048]` FP16).
    pub(super) fn ensure_eager_dflash_aux(&mut self, total_tokens: usize) -> Result<*mut c_void> {
        if !self.spec_drafter.needs_dflash_aux() || total_tokens == 0 {
            return Ok(std::ptr::null_mut());
        }
        if self.eager_dflash_aux.is_none() || total_tokens > self.eager_dflash_aux_cap_tokens {
            let cap = total_tokens.max(self.eager_dflash_aux_cap_tokens.saturating_mul(2)).max(16);
            self.eager_dflash_aux = Some(
                self.runtime
                    .alloc_device(cap * 5 * QWEN4_HIDDEN_SIZE * 2)?,
            );
            self.eager_dflash_aux_cap_tokens = cap;
        }
        Ok(self
            .eager_dflash_aux
            .as_ref()
            .map_or(std::ptr::null_mut(), DeviceBuffer::raw_mut_ptr))
    }

    /// `#2032` zero-alloc persistent eager MTP4 multi-stream hidden buffer (`[T, 8192]` FP16).
    pub(super) fn ensure_eager_mtp_hidden(&mut self, total_tokens: usize) -> Result<*mut c_void> {
        if !self.spec_drafter.needs_mtp_multi_hidden() || total_tokens == 0 {
            return Ok(std::ptr::null_mut());
        }
        if self.eager_mtp_hidden.is_none() || total_tokens > self.eager_mtp_hidden_cap_tokens {
            let cap = total_tokens.max(self.eager_mtp_hidden_cap_tokens.saturating_mul(2)).max(16);
            self.eager_mtp_hidden = Some(self.runtime.alloc_device(cap * QWEN4_HC_HIDDEN * 2)?);
            self.eager_mtp_hidden_cap_tokens = cap;
        }
        Ok(self
            .eager_mtp_hidden
            .as_ref()
            .map_or(std::ptr::null_mut(), DeviceBuffer::raw_mut_ptr))
    }

    /// Dispatch W2 `§11r` Union-Page QSA Verify (`M = 2..=8`, opt-in via `SM75_QSA_UNION_VERIFY=1`)
    /// or default 8-Q-head `sm75_qsa_paged_wmma` (3.0x faster on Tesla T10 silicon).
    /// Decode & CUDA Graph hot paths stay strictly on this unchanged dispatcher!
    #[inline]
    pub(super) unsafe fn launch_qsa_paged_or_union(
        aot: &Sm75AotLibrary,
        args: &Sm75QsaPagedArgs,
        group_query_len: i32,
        stream: *mut c_void,
    ) -> Result<()> {
        if env_qsa_union_verify_enabled()
            && (2..=8).contains(&group_query_len)
            && args.rows >= 2
            && (args.rows % group_query_len) == 0
            && aot.has_qsa_union_scorer()
        {
            match aot.qsa_union_page_verify_m2_8(args, group_query_len, stream) {
                Ok(()) => return Ok(()),
                Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    ..
                }) => {}
                Err(err) => return Err(err),
            }
        }
        aot.qsa_paged_wmma(args, stream)
    }

    /// Prefill-only multi-query union QSA dispatcher (`!in_cuda_graph && has_prefill`):
    /// uses `sm75_qsa_union_page_verify_m2_8(..., min(rows, 8))` when `max_vis <= 6144`
    /// (2x faster on Fast Path A `T=5120`), and falls back to `qsa_paged_wmma` (`group = 1`,
    /// packing all 8 DCP Q heads into 1 CTA) when `max_vis > 6144` to prevent scattered-page
    /// union explosion at 10K-1M context (overridable via `SM75_QSA_PREFILL_UNION_LONG_G`).
    #[inline]
    pub(super) unsafe fn launch_qsa_prefill_union_or_paged(
        aot: &Sm75AotLibrary,
        args: &Sm75QsaPagedArgs,
        max_vis: i32,
        stream: *mut c_void,
    ) -> Result<()> {
        let g_len = select_qsa_prefill_union_group(
            max_vis,
            args.rows,
            env_qsa_prefill_union_long_g(),
        );
        if g_len >= 2 && aot.has_qsa_union_scorer() {
            match aot.qsa_union_page_verify_m2_8(args, g_len, stream) {
                Ok(()) => return Ok(()),
                Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    ..
                }) => {}
                Err(err) => return Err(err),
            }
        }
        aot.qsa_paged_wmma(args, stream)
    }

    /// Prefill-only per-sequence union QSA dispatcher (`num_splits == 1`): keeps every union
    /// group strictly inside one sequence and selects union group size per sequence `max_vis`
    /// (`<= 6144 -> group=8`, `> 6144 -> qsa_paged_wmma`).
    #[inline]
    pub(super) unsafe fn launch_qsa_prefill_union_per_seq(
        aot: &Sm75AotLibrary,
        args: &Sm75QsaPagedArgs,
        num_seqs: usize,
        default_max_vis: i32,
        eager: Option<&EagerHostMeta<'_>>,
        stream: *mut c_void,
    ) -> Result<()> {
        if num_seqs <= 1 || args.num_splits > 1 {
            let mv = eager
                .and_then(|em| em.h_seq_max_vis.first().copied())
                .unwrap_or(default_max_vis);
            return Self::launch_qsa_prefill_union_or_paged(aot, args, mv, stream);
        }
        let Some(em) = eager else {
            return Self::launch_qsa_prefill_union_or_paged(aot, args, default_max_vis, stream);
        };
        let out_elem_bytes: usize = if args.return_lse != 0 { 4 } else { 2 };
        for s_idx in 0..num_seqs {
            let seq_start = em.h_cu_seqlens[s_idx] as usize;
            let seq_end = em.h_cu_seqlens[s_idx + 1] as usize;
            let seq_len = seq_end.saturating_sub(seq_start);
            if seq_len == 0 {
                continue;
            }
            let seq_mv = em
                .h_seq_max_vis
                .get(s_idx)
                .copied()
                .unwrap_or(default_max_vis);
            let mut sub = *args;
            sub.q = (args.q as *const u8)
                .add(seq_start * (args.stride_q_row as usize) * 2)
                as *const c_void;
            sub.indices = args.indices.add(seq_start * (args.stride_indices_row as usize));
            sub.token_to_req = args.token_to_req.add(seq_start);
            sub.output = (args.output as *mut u8)
                .add(seq_start * (args.stride_out_row as usize) * out_elem_bytes)
                as *mut c_void;
            if !args.partial_lse.is_null() {
                sub.partial_lse = (args.partial_lse as *mut u8)
                    .add(seq_start * (args.heads as usize) * 4)
                    as *mut c_void;
            }
            if !args.output_gate.is_null() {
                sub.output_gate = (args.output_gate as *const u8)
                    .add(seq_start * (args.stride_gate_row as usize) * 2)
                    as *const c_void;
            }
            sub.rows = seq_len as i32;
            Self::launch_qsa_prefill_union_or_paged(aot, &sub, seq_mv, stream)?;
        }
        Ok(())
    }

    /// DCP Q-head AllGather (Contract C-402):
    /// 1. Prefill (`allow_prefill_fast && dcp == 2`): prefers pair-local CE-DMA
    ///    `Dcp2PeerCeStage::allgather_q_fp16` (1-shot `cudaMemcpyPeerAsync` + local `cudaMemcpy2DAsync`,
    ///    eliminating 60 SM UVA barriers, 0 DDR4, 0 CPU sync) whenever `can_allgather_q_fp16()` holds.
    /// 2. Non-Switch fallback (`allow_prefill_fast && total_tokens >= 64`): `HostPinnedDcpState`.
    /// 3. Decode & CUDA Graph: 100% untouched on `p2p_allgather_fp16`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn dcp_allgather_q_fp16(
        aot: &Sm75AotLibrary,
        stream: &CudaStream,
        dcp: usize,
        dcp_rank: usize,
        dcp_ws: &DcpDirectWorkspace,
        dcp2_peer_ce_stage: Option<&Dcp2PeerCeStage>,
        host_pinned_dcp: Option<&HostPinnedDcpState>,
        d_q: *const c_void,
        d_q_all: *mut c_void,
        total_tokens: usize,
        q_h: usize,
        allow_prefill_fast: bool,
    ) -> Result<()> {
        if allow_prefill_fast && dcp == 2 {
            if let Some(peer_ce) = dcp2_peer_ce_stage {
                if peer_ce.can_allgather_q_fp16() {
                    return peer_ce.allgather_q_fp16(
                        dcp_rank,
                        d_q,
                        d_q_all,
                        total_tokens,
                        stream,
                    );
                }
            }
        }
        if allow_prefill_fast && total_tokens >= 64 {
            if let Some(hp_dcp) = host_pinned_dcp {
                return hp_dcp.allgather_q_fp16(
                    dcp_rank,
                    d_q,
                    d_q_all,
                    total_tokens,
                    q_h * 256,
                    stream,
                );
            }
        }
        let total_dcp_heads = dcp * q_h;
        let mut ag_off = 0usize;
        while ag_off < total_tokens {
            let ct = (total_tokens - ag_off).min(dcp_ws.max_tokens);
            let in_chunk = (d_q as *const u8).add(ag_off * q_h * 256 * 2) as *const c_void;
            let out_chunk =
                (d_q_all as *mut u8).add(ag_off * total_dcp_heads * 256 * 2) as *mut c_void;
            aot.p2p_allgather_fp16(
                in_chunk,
                out_chunk,
                dcp_ws.peer_q_buf_ptrs.as_ptr() as *const u64,
                dcp_ws.peer_q_flag_ptrs.as_ptr() as *const u64,
                dcp_ws.q_staging.raw_mut_ptr(),
                dcp_ws.q_flags.raw_mut_ptr() as *mut u32,
                dcp_ws.q_epoch.raw_mut_ptr() as *mut u64,
                ct as i64,
                (q_h * 256) as i32,
                dcp as i32,
                dcp_rank as i32,
                stream.raw(),
            )?;
            ag_off += ct;
        }
        Ok(())
    }

    /// Contract C-402: Returns `true` when an active non-NCCL Prefill AR state can execute
    /// lossless auto-tiled `all_gather_i32` for QSA Indexer without touching `NcclComm`.
    #[inline]
    pub(super) fn has_fast_prefill_all_gather_i32(&self, in_cuda_graph: bool) -> bool {
        if in_cuda_graph || self.tp <= 1 {
            return false;
        }
        self.c202_prefill_ar
            .as_ref()
            .is_some_and(|b| b.world_size() == self.tp)
            || self
                .host_pinned_ar
                .as_ref()
                .is_some_and(|hp| hp.world_size() == self.tp)
    }

    /// Contract C-402: Lossless bitwise-exact `i32` AllGather for QSA Indexer routed through the
    /// active Prefill AR state (`DirectP2pButterfly` -> `HierP2pHostPinned` ->
    /// `HostPinnedAllReduceState` -> `HostPinnedAsyncCoarse`), never falling back to blocking
    /// `NcclComm::all_gather_i32` whenever any fast prefill AR backend is initialized.
    pub(super) unsafe fn prefill_all_gather_i32(
        &self,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        in_cuda_graph: bool,
    ) -> Result<()> {
        if !in_cuda_graph {
            if let Some(ref c202) = self.c202_prefill_ar {
                if c202.world_size() == self.tp
                    && matches!(
                        c202,
                        PrefillAr2MbBackend::DirectP2pButterfly(_)
                            | PrefillAr2MbBackend::HierP2pHostPinned(_)
                    )
                {
                    return c202.all_gather_i32(
                        self.rank,
                        in_shard_i32,
                        out_full_i32,
                        shard_i32_elems,
                        &self.stream,
                    );
                }
            }
            if let Some(ref hp_ar) = self.host_pinned_ar {
                if hp_ar.world_size() == self.tp {
                    return hp_ar.all_gather_i32(
                        self.rank,
                        in_shard_i32,
                        out_full_i32,
                        shard_i32_elems,
                        &self.stream,
                    );
                }
            }
            if let Some(ref c202) = self.c202_prefill_ar {
                if c202.world_size() == self.tp {
                    return c202.all_gather_i32(
                        self.rank,
                        in_shard_i32,
                        out_full_i32,
                        shard_i32_elems,
                        &self.stream,
                    );
                }
            }
        }
        let comm = self
            .nccl_comm
            .as_ref()
            .ok_or_else(|| {
                Sm75Error::Internal(
                    "prefill_all_gather_i32: no active prefill AR backend or NcclComm".to_string(),
                )
            })?
            .lock()
            .map_err(|_| Sm75Error::Internal("NcclComm poisoned".into()))?;
        comm.all_gather_i32(
            in_shard_i32 as *const c_void,
            out_full_i32 as *mut c_void,
            shard_i32_elems,
            &self.stream,
        )
    }

    /// DCP FP32 LSE-Reduce + Sigmoid Gate -> FP16: routes Prefill (`allow_prefill_fast && T >= 64`)
    /// through Copy-Engine + AVX-512F/AVX2 `HostPinnedDcpState` + `qsa_dcp_gate_f32_to_f16` on
    /// non-PCIe-Switch hosts, keeping Decode & CUDA Graph 100% on `dcp_direct_a2a_lse_reduce_gated_fp16`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn dcp_lse_reduce_gated_fp16(
        aot: &Sm75AotLibrary,
        stream: &CudaStream,
        arena: &mut StaticArena,
        dcp: usize,
        dcp_rank: usize,
        dcp_ws: &DcpDirectWorkspace,
        host_pinned_dcp: Option<&HostPinnedDcpState>,
        d_dcp_partial_out: *const f32,
        d_dcp_partial_lse: *const f32,
        d_gate: *const c_void,
        d_attn_out: *mut c_void,
        total_tokens: usize,
        q_h: usize,
        is_lse_base_on_e: bool,
        allow_prefill_fast: bool,
    ) -> Result<()> {
        if allow_prefill_fast && total_tokens >= 64 {
            if let Some(hp_dcp) = host_pinned_dcp {
                let mark = arena.checkpoint();
                let res = (|| -> Result<()> {
                    let d_merged_f32 = arena.alloc_typed::<f32>(total_tokens * q_h * 256)?;
                    hp_dcp.lse_reduce_f32(
                        dcp_rank,
                        d_dcp_partial_out,
                        d_dcp_partial_lse,
                        d_merged_f32.as_mut_ptr() as *mut f32,
                        total_tokens,
                        q_h,
                        256,
                        is_lse_base_on_e,
                        stream,
                    )?;
                    aot.qsa_dcp_gate_f32_to_f16(
                        d_merged_f32.as_ptr() as *const f32,
                        d_gate,
                        d_attn_out,
                        (total_tokens * q_h * 256) as i64,
                        0,
                        stream.raw(),
                    )
                })();
                arena.restore(mark);
                return res;
            }
        }
        let total_dcp_heads = dcp * q_h;
        let mut dcp_off = 0usize;
        while dcp_off < total_tokens {
            let ct = (total_tokens - dcp_off).min(dcp_ws.max_tokens);
            let po_ptr = d_dcp_partial_out.add(dcp_off * total_dcp_heads * 256);
            let pl_ptr = d_dcp_partial_lse.add(dcp_off * total_dcp_heads);
            let gate_chunk = (d_gate as *const u8).add(dcp_off * q_h * 256 * 2) as *const c_void;
            let out_chunk = (d_attn_out as *mut u8).add(dcp_off * q_h * 256 * 2) as *mut c_void;
            let mut dcp_args = dcp_ws.build_lse_reduce_args(
                po_ptr,
                pl_ptr,
                std::ptr::null_mut(),
                ct,
                total_dcp_heads,
            );
            if is_lse_base_on_e {
                dcp_args.is_lse_base_on_e = 1;
            }
            aot.dcp_direct_a2a_lse_reduce_gated_fp16(
                &dcp_args,
                gate_chunk,
                out_chunk,
                0,
                stream.raw(),
            )?;
            dcp_off += ct;
        }
        Ok(())
    }

    /// True when `§11s` `sm75_p2p_top1_reduce_fp16` handles global greedy argmax in-graph across
    /// all TP ranks (deterministic predicate shared across eager, graph capture, and graph replay).
    #[inline]
    pub(super) fn can_use_p2p_top1_reduce(&self, lm_rows: usize) -> bool {
        let need_fp16 = ((lm_rows + 1) & !1) * 4;
        self.tp > 1
            && lm_rows > 0
            && lm_rows <= 64
            && self.runtime.backend() == CudaBackend::RealCuda
            && self.aot.has_p2p_top1_reduce_fp16()
            && self
                .p2p_buffers
                .as_ref()
                .is_some_and(|p| p.peers_initialized && p.max_elems >= need_fp16)
    }

    /// W3-B active `§11s` `sm75_p2p_top1_reduce_fp16` (4/8-GPU in-graph global argmax reduction,
    /// eliminating CPU `TpSyncState::reduce_vocab_argmax_batch` barrier after Verify/Decode).
    #[inline]
    pub(super) unsafe fn try_p2p_top1_reduce_in_graph_w3b(
        &self,
        d_local_ids: *const i32,
        d_local_vals: *const f32,
        d_global_ids: *mut i32,
        d_global_vals: *mut f32,
        lm_rows: usize,
    ) -> Result<bool> {
        if !self.can_use_p2p_top1_reduce(lm_rows) {
            return Ok(false);
        }
        let Some(ref p2p) = self.p2p_buffers else {
            return Ok(false);
        };
        match self.aot.p2p_top1_reduce_fp16(
            d_local_ids,
            d_local_vals,
            d_global_ids,
            d_global_vals,
            p2p.peer_buf_ptrs.as_ptr() as *const u64,
            p2p.peer_flag_ptrs.as_ptr() as *const u64,
            p2p.local_staging.raw_mut_ptr(),
            p2p.local_flags.raw_mut_ptr() as *mut u32,
            p2p.epoch.raw_mut_ptr() as *mut u64,
            lm_rows as i32,
            self.tp as i32,
            self.rank as i32,
            self.stream.raw(),
        ) {
            Ok(()) => Ok(true),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => Ok(false),
            Err(err) => Err(err),
        }
    }

    /// W3-B active `§11s` `sm75_lm_head_int4_qpn4_certify_fp16` (strictly opt-in via
    /// `config.lm_head_certify_qpn4 == true`; default `false` stays on `W8A16` untouched).
    #[inline]
    pub(super) unsafe fn try_lm_head_int4_qpn4_certify_w3b(
        &mut self,
        h_lm_ptr: *const c_void,
        view: &StepView,
        lm_rows: usize,
    ) -> Result<bool> {
        if !self.config.lm_head_certify_qpn4
            || !self.aot.has_lm_head_int4_qpn4_certify_fp16()
            || self.runtime.backend() != CudaBackend::RealCuda
            || view.compute_lse
            || view.use_topk_extract
            || lm_rows == 0
            || lm_rows > 8
            || (QWEN4_HIDDEN_SIZE % 128) != 0
            || h_lm_ptr.is_null()
        {
            return Ok(false);
        }
        let Some(ref qpn4) = self.lm_head_qpn4 else {
            return Ok(false);
        };
        if qpn4.n != self.vocab_local || qpn4.k != QWEN4_HIDDEN_SIZE {
            return Ok(false);
        }
        let (certify_weight, certify_scale_opt, certify_weight_kind, certify_bs_is_humming) =
            match &self.lm_head_tp {
                DenseLinearWeight::Fp16(buf) => (buf.as_ptr(), std::ptr::null(), 0i32, 0i32),
                DenseLinearWeight::Int8W8A16(flat) | DenseLinearWeight::Int8W8A8(flat) => {
                    if flat.bs_is_humming_layout && (self.vocab_local & 63) != 0 {
                        return Ok(false);
                    }
                    (
                        flat.qweight_flat.as_ptr(),
                        flat.w_scale.as_ptr() as *const f32,
                        1i32,
                        i32::from(flat.bs_is_humming_layout),
                    )
                }
            };
        let num_tiles_n = self.vocab_local.div_ceil(256).clamp(1, 32);
        let ws_bytes = lm_rows * num_tiles_n * 64 * 8 + lm_rows * 64 * 4;
        let ws_mark = self.arena.checkpoint();
        let ws = self.arena.alloc(ws_bytes)?;
        let res = self.aot.lm_head_int4_qpn4_certify_fp16(
            h_lm_ptr,
            qpn4.qweight_qpn4.as_ptr() as *const u8,
            qpn4.w_scale_qpn4_fp16.as_ptr(),
            certify_weight,
            certify_scale_opt,
            view.d_out_ids,
            view.d_out_vals,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            ws.as_mut_ptr(),
            ws_bytes as i32,
            lm_rows as i32,
            self.vocab_local as i32,
            QWEN4_HIDDEN_SIZE as i32,
            self.vocab_offset as i32,
            certify_weight_kind,
            certify_bs_is_humming,
            self.stream.raw(),
        );
        self.arena.restore(ws_mark);
        match res {
            Ok(()) => Ok(true),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => Ok(false),
            Err(err) => Err(err),
        }
    }

    /// Apply active `GrammarMaskHook` to local FP16 vocab shard rows on eager steps (ZERO overhead
    /// when `self.grammar_mask_hook` is `None` or has no active slot masks).
    pub(super) unsafe fn apply_grammar_mask_to_gpu_logits(
        &self,
        d_local_logits: *mut c_void,
        lm_rows: usize,
        view: &StepView,
        eager: Option<&EagerHostMeta<'_>>,
    ) -> Result<()> {
        if view.in_cuda_graph || self.runtime.backend() != CudaBackend::RealCuda {
            return Ok(());
        }
        let Some(ref hook) = self.grammar_mask_hook else {
            return Ok(());
        };
        if !hook.has_any_mask() {
            return Ok(());
        }
        const F16_NEG_INF: u16 = 0xFC00u16;
        let row_bytes = self.vocab_local * 2;
        let mut host_row = vec![0u16; self.vocab_local];
        for s_idx in 0..view.num_seqs {
            if hook.slot_mask(s_idx).is_none() {
                continue;
            }
            let row = if !view.lm_head_all_rows {
                s_idx
            } else if let Some(em) = eager {
                if em.plan.sequences[s_idx].is_prefill {
                    (em.h_cu_seqlens[s_idx + 1] as usize).saturating_sub(1)
                } else {
                    em.h_cu_seqlens[s_idx] as usize
                }
            } else {
                s_idx
            };
            if row >= lm_rows {
                continue;
            }
            let row_ptr = (d_local_logits as *mut u8).add(row * row_bytes) as *mut c_void;
            self.runtime.memcpy_d2h_async(
                bytemuck::cast_slice_mut(&mut host_row),
                row_ptr as *const c_void,
                &self.stream,
            )?;
            self.stream.synchronize()?;
            for (local_id, bits) in host_row.iter_mut().enumerate() {
                if !hook.is_token_allowed(s_idx, self.vocab_offset + local_id) {
                    *bits = F16_NEG_INF;
                }
            }
            self.runtime.memcpy_h2d_async(
                row_ptr,
                bytemuck::cast_slice(&host_row),
                &self.stream,
            )?;
        }
        Ok(())
    }

    /// Deterministic fail-closed grammar fallback (guards `MockCpu` and all-`-inf` tie-breaks;
    /// zero overhead when `grammar_mask_hook` is `None`).
    #[inline]
    pub(super) fn enforce_grammar_token(&self, slot: usize, pred: u32) -> u32 {
        let Some(ref hook) = self.grammar_mask_hook else {
            return pred;
        };
        if hook.is_token_allowed(slot, pred as usize) {
            return pred;
        }
        if let Some(words) = hook.slot_mask(slot) {
            let limit = if hook.vocab_size > 0 {
                hook.vocab_size.min(self.vocab_size)
            } else {
                self.vocab_size
            };
            for (wi, &w) in words.iter().enumerate() {
                if w != 0 {
                    let cand = wi * 32 + (w.trailing_zeros() as usize);
                    if cand < limit {
                        return cand as u32;
                    }
                }
            }
        }
        pred
    }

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
        if !plan.is_pure_decode || plan.sequences.is_empty() {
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
                let mut r = 0usize;
                for (s_idx, seq) in plan.sequences.iter().enumerate() {
                    let slot = self.graph_io.prepared_state_indices[s_idx];
                    let rp = seq.sampling.repetition_penalty;
                    let apply = (rp - 1.0).abs() > 1e-5;
                    let mut seen_list: Vec<i32> = if apply {
                        self.seq_seen_tokens[slot].recent_tokens_i32(MAX_GPU_PENALTY_LEN)
                    } else {
                        Vec::new()
                    };
                    for j in 0..seq.token_ids.len() {
                        bytemuck::cast_slice_mut::<u8, f32>(
                            &mut slab[layout.off_rep_penalties + r * 4
                                ..layout.off_rep_penalties + (r + 1) * 4],
                        )[0] = rp;
                        let plen = if apply {
                            if j == 0 && seen_list.len() < MAX_GPU_PENALTY_LEN {
                                let tok0 = seq.token_ids[0] as i32;
                                if !seen_list.contains(&tok0) {
                                    seen_list.push(tok0);
                                }
                            }
                            let p = seen_list.len().min(MAX_GPU_PENALTY_LEN);
                            let dst_off = r * MAX_GPU_PENALTY_LEN;
                            pids_slice[dst_off..dst_off + p].copy_from_slice(&seen_list[..p]);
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
        let seq_slots: Vec<u32> = self
            .graph_io
            .prepared_state_indices
            .iter()
            .map(|&s| s as u32)
            .collect();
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
            &seq_slots,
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

        let (raw_ids, raw_vals): (Vec<i32>, Vec<f32>) = if all_greedy {
            let ids: &[i32] =
                bytemuck::cast_slice(&self.graph_io.h_out_ids.as_slice()[..lm_rows * 4]);
            let vals = if p2p_top1_done {
                Vec::new()
            } else {
                bytemuck::cast_slice::<u8, f32>(&self.graph_io.h_out_vals.as_slice()[..lm_rows * 4])
                    .to_vec()
            };
            (ids.to_vec(), vals)
        } else {
            let bytes = lm_rows * extract_k * 4;
            let ids: &[i32] =
                bytemuck::cast_slice(&self.graph_io.h_out_topk_ids.as_slice()[..bytes]);
            let vals: &[f32] =
                bytemuck::cast_slice(&self.graph_io.h_out_topk_vals.as_slice()[..bytes]);
            (ids.to_vec(), vals.to_vec())
        };

        let state_indices = self.graph_io.prepared_state_indices.clone();
        let row_offsets = self.graph_io.prepared_row_offsets.clone();
        let start_positions = self.graph_io.prepared_start_positions.clone();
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

        let out = self.finalize_and_propose(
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
        )?;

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
        }

        // Stage D: Overlap `copy_stream` Verify D2H with async DFlash2 `ctx_kv_graph`!
        self.finish_decode_graph_outputs_inner(plan)
    }
}
