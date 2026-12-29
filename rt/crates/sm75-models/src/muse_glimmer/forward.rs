//! GPU forward execution, TP collectives, ping-pong prefill, and sampling for `MuseGlimmerGpuRunner`.
use super::*;

impl MuseGlimmerGpuRunner {
    /// Return `peer_ptrs[self.rank]` when eager Prefill can write `o_proj`/`down_proj` directly into
    /// local UVA staging (skipping Stage 0 publish + Stage 3 unpack = 2x fewer D2D copies per AR, P1-7).
    /// Returns `None` when `HostPinnedPipe` is active so projections write directly to local `d_slab_a`.
    #[inline]
    fn prefill_direct_p2p_proj_buf(
        &self,
        rows: usize,
        in_cuda_graph: bool,
    ) -> Option<*mut c_void> {
        if self.tp <= 1 || in_cuda_graph || rows <= MUSE_P2P_FUSED_MAX_ROWS {
            return None;
        }
        if self.prefill_ar_route == PrefillCollectiveRoute::HostPinnedPipe
            && self.host_pinned_ar.is_some()
        {
            return None;
        }
        let total_elems = rows * self.meta.hidden_size;
        let p2p = self.p2p_buffers.as_ref()?;
        let half_elems = (p2p.local_staging.len() / 4) & !7usize;
        if total_elems > half_elems
            || p2p.peer_buf_ptrs_host.len() != self.tp
            || !p2p.peer_buf_ptrs_host.iter().all(|&a| a != 0)
        {
            return None;
        }
        let has_copy_engine_dma = p2p.prefill_peers_initialized
            && p2p.prefill_slot_elems > 0
            && self.aot.has_p2p_dma_collectives();
        let route = select_prefill_fp16_ar_route_v2(
            P2pDmaMode::from_env(),
            self.tp,
            total_elems,
            self.has_pcie_switch_full_mesh,
            p2p.peers_initialized,
            p2p.peers_initialized || p2p.dcp_peers_initialized,
            self.pix_group_size,
            self.aot.has_p2p_tp4_direct_rs_push4(),
            self.aot.has_p2p_hier_pix_node_ar(),
            self.host_pinned_ar.is_some(),
            has_copy_engine_dma,
        );
        match route {
            PrefillCollectiveRoute::Tp4DirectRsPush4
            | PrefillCollectiveRoute::HierPixNodeAr { .. } => {
                Some(p2p.peer_buf_ptrs_host[self.rank] as *mut c_void)
            }
            PrefillCollectiveRoute::HostPinnedPipe
            | PrefillCollectiveRoute::CopyEngineDma
            | PrefillCollectiveRoute::NcclFp16 => None,
        }
    }

    /// Copy `[pos_start .. pos_end)` between two circular SWA ring buffers of capacities
    /// `src_cap` and `dst_cap` using at most 3 contiguous async D2D transfers.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn copy_ring_range_d2d(
        &self,
        src_ring: *const c_void,
        src_cap: usize,
        dst_ring: *mut c_void,
        dst_cap: usize,
        pos_start: usize,
        pos_end: usize,
        row_bytes: usize,
    ) -> Result<()> {
        let mut p = pos_start;
        while p < pos_end {
            let src_off = p % src_cap;
            let dst_off = p % dst_cap;
            let run = (pos_end - p)
                .min(src_cap - src_off)
                .min(dst_cap - dst_off);
            self.runtime.memcpy_d2d_async(
                (dst_ring as *mut u8).add(dst_off * row_bytes) as *mut c_void,
                (src_ring as *const u8).add(src_off * row_bytes) as *const c_void,
                run * row_bytes,
                &self.stream,
            )?;
            p += run;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn p2p_v0210_ready(&self, num_elems: usize) -> bool {
        self.tp > 1
            && self.p2p_buffers.as_ref().is_some_and(|p| {
                p.peers_initialized
                    && p.peer_buf_ptrs_host.len() == self.tp
                    && p.peer_buf_ptrs_host.iter().all(|&a| a != 0)
                    && (p.local_staging.len() / 2) >= num_elems
            })
    }

    #[inline]
    pub(super) fn can_use_fused_p2p_postnorm(&self, rows: usize) -> bool {
        self.tp > 1
            && rows <= MUSE_P2P_FUSED_MAX_ROWS
            && self.aot.has_p2p_ar_postnorm_res_prenorm()
            && self.p2p_v0210_ready(rows * self.meta.hidden_size)
    }

    unsafe fn dispatch_linear(
        &self,
        cublas: &CublasHandle,
        m: usize,
        a_ptr: *const c_void,
        w: &MuseLinearWeight,
        c_ptr: *mut c_void,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        match w {
            MuseLinearWeight::Nvfp4 {
                repacked,
                scale,
                scale2,
                shape_n,
                shape_k,
                ..
            } => {
                let locks_ptr = self.humming_locks.raw_mut_ptr() as *mut i32;
                let (use_sk, preferred_bm) = muse_humming_nvfp4_launch_policy(
                    m,
                    *shape_n,
                    self.num_sms,
                    !locks_ptr.is_null(),
                    env_muse_humming_force_stream_k(),
                );
                let mut args = Sm75HummingGemmArgs {
                    a: a_ptr,
                    b: repacked.as_ptr(),
                    c: c_ptr,
                    bs: scale.as_ptr(),
                    bs2: scale2.as_ptr(),
                    sorted_ids: std::ptr::null(),
                    expert_ids: std::ptr::null(),
                    num_tokens_padded: std::ptr::null(),
                    expert_layout: std::ptr::null(),
                    routed_scale: std::ptr::null(),
                    locks: if use_sk != 0 {
                        locks_ptr
                    } else {
                        std::ptr::null_mut()
                    },
                    shape_m: m as u32,
                    shape_n: *shape_n as u32,
                    shape_k: *shape_k as u32,
                    num_experts: 0,
                    top_k: 1,
                    num_sms: self.num_sms,
                    gemm_kind: Sm75HummingGemmKind::Dense as i32,
                    weight_dtype: Sm75HummingWeightDType::Nvfp4E2M1 as i32,
                    use_routed_scale: 0,
                    use_stream_k: use_sk,
                };
                match self
                    .aot
                    .humming_gemm_bm(&args, preferred_bm, self.stream.raw())
                {
                    Ok(()) => Ok(()),
                    Err(Sm75Error::AotKernel {
                        status: SM75_ERR_UNSUPPORTED,
                        ..
                    }) if use_sk != 0 || preferred_bm != 0 => {
                        args.locks = std::ptr::null_mut();
                        args.use_stream_k = 0;
                        self.aot.humming_gemm_bm(&args, 0, self.stream.raw())
                    }
                    Err(err) => Err(err),
                }
            }
            MuseLinearWeight::Fp16 {
                weight,
                shape_n,
                shape_k,
            } => cublas.gemm_f16_row_major_nt(
                m as i32,
                *shape_n as i32,
                *shape_k as i32,
                1.0,
                a_ptr,
                weight.as_ptr(),
                0.0,
                c_ptr,
            ),
        }
    }

    /// 100% lossless FP16 AllReduce + PostNorm(`post_eps=1e-8`) + ResidualAdd + optional PreNorm(`pre_eps=1e-5`).
    ///
    /// - TP == 1: single-GPU `muse_postnorm_res_prenorm_fp16`.
    /// - TP > 1 Decode (`rows <= 16`, Direct UVA P2P ready): single-kernel 4-in-1 `p2p_ar_postnorm_res_prenorm_fp16`.
    /// - TP > 1 Prefill / non-P2P / `rows > 16`: lossless FP16 `p2p_tp4_direct_rs_push4_fp16` /
    ///   `p2p_hier_pix_node_ar_fp16` / NCCL FP16 (`ZERO FP8/INT8 AR`) + `muse_postnorm_res_prenorm_fp16`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn allreduce_postnorm_res_prenorm(
        &mut self,
        partial_inout: *mut c_void,
        residual_inout: *mut c_void,
        post_w_f32: *const c_void,
        pre_w_f32_or_null: *const c_void,
        pre_out_or_null: *mut c_void,
        rows: usize,
        in_cuda_graph: bool,
    ) -> Result<()> {
        let h = self.meta.hidden_size;
        let add_one = i32::from(self.meta.use_gemma_layer_norm_offset);

        if self.tp <= 1 {
            return self.aot.muse_postnorm_res_prenorm_fp16(
                partial_inout as *const c_void,
                residual_inout,
                post_w_f32,
                pre_w_f32_or_null,
                pre_out_or_null,
                rows as i32,
                h as i32,
                self.meta.post_norm_eps,
                self.meta.rms_norm_eps,
                add_one,
                self.stream.raw(),
            );
        }

        // Fast 4-in-1 fused P2P AR + PostNorm + ResAdd + PreNorm for Decode (T <= 16) & CUDA Graph.
        // Gate 3 Fast Path: set bit 1 (`0x2`) for 16B `uint4` Posted Push + Single-Barrier
        // Double-Buffered kernel whenever `rows <= 16` and staging capacity >= `2 * tp * 16 * H`.
        let total_elems = rows * h;
        if (rows <= MUSE_P2P_FUSED_MAX_ROWS || in_cuda_graph || is_thread_local_capture_active())
            && self.p2p_v0210_ready(total_elems)
            && self.aot.has_p2p_ar_postnorm_res_prenorm()
        {
            let mut peer_ptrs = [std::ptr::null_mut::<c_void>(); 8];
            let mut local_staging_bytes = 0usize;
            if let Some(ref p2p) = self.p2p_buffers {
                local_staging_bytes = p2p.local_staging.len();
                for (i, &addr) in p2p.peer_buf_ptrs_host.iter().enumerate().take(self.tp) {
                    peer_ptrs[i] = addr as *mut c_void;
                }
            }
            let fused_flags = muse_p2p_postnorm_flags(
                self.meta.use_gemma_layer_norm_offset,
                self.tp,
                rows,
                h,
                local_staging_bytes,
            );
            return self.aot.p2p_ar_postnorm_res_prenorm_fp16(
                peer_ptrs.as_ptr(),
                partial_inout as *const c_void,
                residual_inout,
                post_w_f32,
                pre_w_f32_or_null,
                pre_out_or_null,
                self.rank as i32,
                self.tp as i32,
                rows as i32,
                h as i32,
                self.meta.post_norm_eps,
                self.meta.rms_norm_eps,
                fused_flags,
                self.stream.raw(),
            );
        }

        if in_cuda_graph || is_thread_local_capture_active() {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: format!(
                    "MuseGlimmerGpuRunner TP={} CUDA Graph requires initialized Direct UVA P2P peers (ZERO NCCL inside graph!)",
                    self.tp
                ),
            });
        }

        // Eager Prefill / large batch (`rows > 16`): 100% lossless FP16 AllReduce (NEVER FP8/INT8!).
        // Contract C-001b: On Xeon PHB/NODE cross-RC hosts (no PCIe Switch), `HostPinnedPipe` runs
        // 16-chunk AVX-512F/AVX2 balanced FP32 sum with 0% SM occupancy (~6.5 GB/s vs 1.2 GB/s UVA).
        let mut used_p2p_ar = false;
        if self.prefill_ar_route == PrefillCollectiveRoute::HostPinnedPipe {
            if let Some(ref hp_ar) = self.host_pinned_ar {
                let cap_elems = hp_ar.cap_elems().max(h);
                let mut off = 0usize;
                while off < total_elems {
                    let n = (total_elems - off).min(cap_elems);
                    let buf_ptr = (partial_inout as *mut u8).add(off * 2) as *mut c_void;
                    hp_ar.allreduce_fp16(
                        self.rank,
                        buf_ptr as *const c_void,
                        buf_ptr,
                        n,
                        &self.stream,
                    )?;
                    off += n;
                }
                used_p2p_ar = true;
            }
        }

        if !used_p2p_ar {
            // P1-8: Honor real `P2pDmaMode::from_env()` & actual `has_copy_engine_dma` capability.
            let dma_mode = P2pDmaMode::from_env();
            let all_pairs_ok = self.p2p_buffers.as_ref().is_some_and(|p| p.peers_initialized);
            let intra_pix_ok = self
                .p2p_buffers
                .as_ref()
                .is_some_and(|p| p.peers_initialized || p.dcp_peers_initialized);
            let has_copy_engine_dma = self.p2p_buffers.as_ref().is_some_and(|p| {
                p.prefill_peers_initialized && p.prefill_slot_elems > 0
            }) && self.aot.has_p2p_dma_collectives();
            let route = select_prefill_fp16_ar_route_v2(
                dma_mode,
                self.tp,
                total_elems,
                self.has_pcie_switch_full_mesh,
                all_pairs_ok,
                intra_pix_ok,
                self.pix_group_size,
                self.aot.has_p2p_tp4_direct_rs_push4(),
                self.aot.has_p2p_hier_pix_node_ar(),
                self.host_pinned_ar.is_some(),
                has_copy_engine_dma,
            );

            if let Some(ref p2p) = self.p2p_buffers {
            // P1-7: Split `local_staging` into disjoint Half 0 (`peer_ptrs[rank]`) and Half 1
            // (local `scratch`/`stage_buf`) so eager Prefill AR consumes ZERO Arena bytes!
            // If Half 1 is smaller than 1 row, bound fallback Arena scratch strictly by
            // `min(cap_elems, arena.remaining_bytes() / 2)` so Arena can NEVER OOM.
            let full_cap_elems = (p2p.local_staging.len() / 2) & !7usize;
            let half_elems = (p2p.local_staging.len() / 4) & !7usize;
            let peers_valid = p2p.peer_buf_ptrs_host.len() == self.tp
                && p2p.peer_buf_ptrs_host.iter().all(|&a| a != 0);

            match route {
                PrefillCollectiveRoute::Tp4DirectRsPush4 if peers_valid && full_cap_elems >= h => {
                    let mut peer_ptrs = [std::ptr::null_mut::<c_void>(); 8];
                    for (i, &addr) in p2p.peer_buf_ptrs_host.iter().enumerate().take(self.tp) {
                        peer_ptrs[i] = addr as *mut c_void;
                    }
                    if half_elems >= h {
                        // Zero-Arena path: Half 0 holds peer staging, Half 1 holds disjoint RS scratch.
                        let stage_half1 =
                            (p2p.local_staging.raw_mut_ptr() as *mut u8).add(half_elems * 2)
                                as *mut c_void;
                        let chunk_elems = half_elems.min(total_elems);
                        let mut off = 0usize;
                        while off < total_elems {
                            let n = (total_elems - off).min(chunk_elems);
                            let buf_ptr = (partial_inout as *mut u8).add(off * 2) as *mut c_void;
                            self.aot.p2p_tp4_direct_rs_push4_fp16(
                                peer_ptrs.as_ptr(),
                                buf_ptr,
                                stage_half1,
                                self.rank as i32,
                                self.tp as i32,
                                n as i64,
                                self.stream.raw(),
                            )?;
                            off += n;
                        }
                        used_p2p_ar = true;
                    } else {
                        let avail_fp16 = ((self.arena.remaining_bytes() / 2) & !7usize)
                            .saturating_mul(self.tp);
                        let chunk_elems = full_cap_elems.min(avail_fp16).min(total_elems) & !7usize;
                        if chunk_elems >= h {
                            let ar_mark = self.arena.checkpoint();
                            let scratch_elems = (chunk_elems.div_ceil(self.tp) + 7) & !7usize;
                            let d_scratch = self.arena.alloc(scratch_elems * 2)?;
                            let mut off = 0usize;
                            while off < total_elems {
                                let n = (total_elems - off).min(chunk_elems);
                                let buf_ptr =
                                    (partial_inout as *mut u8).add(off * 2) as *mut c_void;
                                self.aot.p2p_tp4_direct_rs_push4_fp16(
                                    peer_ptrs.as_ptr(),
                                    buf_ptr,
                                    d_scratch.as_mut_ptr(),
                                    self.rank as i32,
                                    self.tp as i32,
                                    n as i64,
                                    self.stream.raw(),
                                )?;
                                off += n;
                            }
                            self.arena.restore(ar_mark);
                            used_p2p_ar = true;
                        }
                    }
                }
                PrefillCollectiveRoute::HierPixNodeAr { intra_group_size }
                    if peers_valid && full_cap_elems >= h =>
                {
                    let mut peer_ptrs = [std::ptr::null_mut::<c_void>(); 8];
                    for (i, &addr) in p2p.peer_buf_ptrs_host.iter().enumerate().take(self.tp) {
                        peer_ptrs[i] = addr as *mut c_void;
                    }
                    if half_elems >= h {
                        // Zero-Arena path: Half 0 = peer_ptrs[rank], Half 1 = disjoint `stage_buf`.
                        let stage_half1 =
                            (p2p.local_staging.raw_mut_ptr() as *mut u8).add(half_elems * 2)
                                as *mut c_void;
                        let chunk_elems = half_elems.min(total_elems);
                        let mut off = 0usize;
                        while off < total_elems {
                            let n = (total_elems - off).min(chunk_elems);
                            let buf_ptr = (partial_inout as *mut u8).add(off * 2) as *mut c_void;
                            self.aot.p2p_hier_pix_node_ar_fp16(
                                peer_ptrs.as_ptr(),
                                buf_ptr,
                                stage_half1,
                                self.rank as i32,
                                self.tp as i32,
                                intra_group_size as i32,
                                n as i64,
                                self.stream.raw(),
                            )?;
                            off += n;
                        }
                        used_p2p_ar = true;
                    } else {
                        let avail_fp16 = (self.arena.remaining_bytes() / 2) & !7usize;
                        let chunk_elems = full_cap_elems.min(avail_fp16).min(total_elems) & !7usize;
                        if chunk_elems >= h {
                            let ar_mark = self.arena.checkpoint();
                            let d_stage = self.arena.alloc(chunk_elems * 2)?;
                            let mut off = 0usize;
                            while off < total_elems {
                                let n = (total_elems - off).min(chunk_elems);
                                let buf_ptr =
                                    (partial_inout as *mut u8).add(off * 2) as *mut c_void;
                                self.aot.p2p_hier_pix_node_ar_fp16(
                                    peer_ptrs.as_ptr(),
                                    buf_ptr,
                                    d_stage.as_mut_ptr(),
                                    self.rank as i32,
                                    self.tp as i32,
                                    intra_group_size as i32,
                                    n as i64,
                                    self.stream.raw(),
                                )?;
                                off += n;
                            }
                            self.arena.restore(ar_mark);
                            used_p2p_ar = true;
                        }
                    }
                }
                PrefillCollectiveRoute::CopyEngineDma
                    if has_copy_engine_dma && (total_elems % self.tp) == 0 =>
                {
                    let total_shards = total_elems / self.tp;
                    let avail_fp16 = (self.arena.remaining_bytes() / 2) & !7usize;
                    let max_shard = p2p
                        .prefill_slot_elems
                        .min(avail_fp16)
                        .min(total_shards)
                        & !7usize;
                    if max_shard >= 8 {
                        let ar_mark = self.arena.checkpoint();
                        let d_rs_shard = self.arena.alloc(max_shard * 2)?;
                        let mut shard_off = 0usize;
                        while shard_off < total_shards {
                            let cur_shard = (total_shards - shard_off).min(max_shard);
                            let full_off = shard_off * self.tp;
                            let buf_ptr =
                                (partial_inout as *mut u8).add(full_off * 2) as *mut c_void;
                            let rs_epoch = p2p.next_prefill_epoch();
                            self.aot.p2p_dma_reducescatter_fp16(
                                buf_ptr as *const c_void,
                                d_rs_shard.as_mut_ptr(),
                                p2p.prefill_peer_buf_ptrs_host.as_ptr(),
                                p2p.prefill_peer_flag_ptrs.as_ptr() as *const u64,
                                p2p.prefill_staging.raw_mut_ptr(),
                                p2p.prefill_flags.raw_mut_ptr() as *mut u32,
                                rs_epoch,
                                cur_shard as i64,
                                p2p.prefill_slot_elems as i64,
                                self.tp as i32,
                                self.rank as i32,
                                self.pix_group_size as i32,
                                self.stream.raw(),
                            )?;
                            let ag_epoch = p2p.next_prefill_epoch();
                            self.aot.p2p_dma_allgather_fp16(
                                d_rs_shard.as_ptr(),
                                buf_ptr,
                                p2p.prefill_peer_buf_ptrs_host.as_ptr(),
                                p2p.prefill_peer_flag_ptrs.as_ptr() as *const u64,
                                p2p.prefill_staging.raw_mut_ptr(),
                                p2p.prefill_flags.raw_mut_ptr() as *mut u32,
                                ag_epoch,
                                cur_shard as i64,
                                p2p.prefill_slot_elems as i64,
                                self.tp as i32,
                                self.rank as i32,
                                self.pix_group_size as i32,
                                self.stream.raw(),
                            )?;
                            shard_off += cur_shard;
                        }
                        self.arena.restore(ar_mark);
                        used_p2p_ar = true;
                    }
                }
                _ => {}
            }
            }
        }

        if !used_p2p_ar {
            let comm_lock = self.nccl_comm.as_ref().ok_or_else(|| {
                Sm75Error::Cuda {
                    code: -1,
                    msg: format!(
                        "MuseGlimmerGpuRunner TP={} has neither P2P peers nor NcclComm for lossless FP16 AllReduce",
                        self.tp
                    ),
                }
            })?;
            let comm = comm_lock
                .lock()
                .map_err(|_| Sm75Error::Internal("NcclComm mutex poisoned".to_string()))?;
            comm.all_reduce_f16(
                partial_inout as *const c_void,
                partial_inout,
                total_elems,
                &self.stream,
            )?;
        }

        self.aot.muse_postnorm_res_prenorm_fp16(
            partial_inout as *const c_void,
            residual_inout,
            post_w_f32,
            pre_w_f32_or_null,
            pre_out_or_null,
            rows as i32,
            h as i32,
            self.meta.post_norm_eps,
            self.meta.rms_norm_eps,
            add_one,
            self.stream.raw(),
        )
    }

    /// Gate 3 2-Microbatch Ping-Pong Prefill Overlap (`total_tokens >= 512`, `tp > 1`,
    /// `HostPinnedPipe` active): overlaps `HostPinnedAllReduceState` async D2H + CPU SIMD
    /// balanced FP32 sum + async H2D of Microbatch A with NVFP4 `bm=64` GEMMs & FA2 D=128
    /// Attention of Microbatch B (and vice-versa). Supports both `num_seqs == 1` token split
    /// (including expanded transient SWA ring) and `num_seqs >= 2` sequence-boundary split
    /// (e.g., `C=4` -> 2 seqs A + 2 seqs B), plus bit-exact DFlash-2 tap capture and zero-overhead
    /// `SM75_PROFILE_LAYERS=true` Rank-0 timing diagnostics.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_transformer_pingpong_layers(
        &mut self,
        cublas: &CublasHandle,
        view: &MuseStepView,
        em: &MuseEagerMeta<'_>,
        pp: &MusePingPongPlan,
        d_residual_ptr: *mut c_void,
        d_normed_ptr: *mut c_void,
    ) -> Result<()> {
        let hp_ar = &pp.hp_ar;
        let t_a = pp.t_a;
        let t_b = pp.t_b;
        let (num_seqs_a, num_seqs_b) = match pp.seq_split {
            Some(s_split) => (s_split, view.num_seqs - s_split),
            None => (1usize, 1usize),
        };
        let h = self.meta.hidden_size;
        let num_layers = self.layers.len();
        let softmax_scale = 1.0f32 / (self.meta.head_dim as f32).sqrt();
        let add_one = i32::from(self.meta.use_gemma_layer_norm_offset);
        let qkv_stride = self.shard.qkv_gate_dim_local;
        let q_dim = self.shard.q_dim_local;
        let gate_offset = self.shard.gate_offset;
        let inter_local = self.shard.inter_local;
        let gate_up_dim = self.shard.gate_up_dim_local;
        let q_chunk_w = self.graph_io.q_extract_chunk_width;
        let q_chunks_per_tok = q_dim / q_chunk_w;
        let q_extract_cap_a = t_a * q_chunks_per_tok;
        let q_extract_cap_b = t_b * q_chunks_per_tok;
        let swa_row_bytes = self.shard.kv_local * self.meta.head_dim * 2;
        let swa_ring_cap_i32 = self.swa_ring_cap as i32;
        let window_left_u = self.meta.sliding_window.saturating_sub(1);
        let p0 = em.seq_start_positions[0];
        let p1 = em.seq_end_positions[0];
        let swa_slot0 = em.swa_slots[0];

        // Dedicated disjoint projection buffers (`d_proj_a`, `d_proj_b`) so `stream_d2h` / `stream_h2d`
        // can overlap with the opposite microbatch's `d_slab_a`/`d_slab_b` GEMMs with zero hazard!
        let t_max = t_a.max(t_b);
        let slab_a_cols = qkv_stride.max(gate_up_dim).max(h);
        let slab_b_cols = q_dim.max(inter_local);
        let d_proj_a = self.arena.alloc(t_a * h * 2)?;
        let d_proj_b = self.arena.alloc(t_b * h * 2)?;
        let d_slab_a = self.arena.alloc(t_max * slab_a_cols * 2)?;
        let d_slab_b = self.arena.alloc(t_max * slab_b_cols * 2)?;
        let d_q_contig = self.arena.alloc(t_max * q_dim * 2)?;

        let mut pp_meta_host: Vec<i32> = Vec::with_capacity(num_seqs_a + num_seqs_b + 6);
        let cu_a_off = pp_meta_host.len();
        if let Some(s_split) = pp.seq_split {
            pp_meta_host.extend_from_slice(&em.h_cu_seqlens[0..=s_split]);
        } else {
            pp_meta_host.push(0);
            pp_meta_host.push(t_a as i32);
        }
        let cu_b_off = pp_meta_host.len();
        if let Some(s_split) = pp.seq_split {
            let base_a = t_a as i32;
            for &c in &em.h_cu_seqlens[s_split..=view.num_seqs] {
                pp_meta_host.push(c - base_a);
            }
        } else {
            pp_meta_host.push(0);
            pp_meta_host.push(t_b as i32);
        }
        let sl_a_off = pp_meta_host.len();
        if pp.seq_split.is_none() {
            pp_meta_host.push((p0 + t_a) as i32);
            pp_meta_host.push((p0 + t_a + t_b) as i32);
        }
        let q_cnt_a_off = pp_meta_host.len();
        pp_meta_host.push(q_extract_cap_a as i32);
        let q_cnt_b_off = pp_meta_host.len();
        pp_meta_host.push(q_extract_cap_b as i32);

        let d_pp_meta = self.arena.alloc_typed::<i32>(pp_meta_host.len())?;
        self.runtime.memcpy_h2d_async(
            d_pp_meta.as_mut_ptr(),
            bytemuck::cast_slice(&pp_meta_host),
            &self.stream,
        )?;
        self.stream.synchronize()?;

        let meta_i32 = d_pp_meta.as_ptr() as *const i32;
        let d_cu_a = meta_i32.add(cu_a_off);
        let d_cu_b = meta_i32.add(cu_b_off);
        let (d_sl_a, d_sl_b) = if let Some(s_split) = pp.seq_split {
            (view.d_seq_lens, view.d_seq_lens.add(s_split))
        } else {
            (meta_i32.add(sl_a_off), meta_i32.add(sl_a_off + 1))
        };
        let d_q_cnt_a = (d_pp_meta.as_ptr() as *const u32).add(q_cnt_a_off);
        let d_q_cnt_b = (d_pp_meta.as_ptr() as *const u32).add(q_cnt_b_off);

        let res_a = d_residual_ptr;
        let res_b = (d_residual_ptr as *mut u8).add(t_a * h * 2) as *mut c_void;
        let norm_a = d_normed_ptr;
        let norm_b = (d_normed_ptr as *mut u8).add(t_a * h * 2) as *mut c_void;
        let pos_a = view.d_positions;
        let pos_b = view.d_positions.add(t_a);
        let swa_tok_a = view.d_swa_tok_slots;
        let swa_tok_b = view.d_swa_tok_slots.add(t_a);
        let glob_slot_a = view.d_global_slots_i32;
        let glob_slot_b = view.d_global_slots_i32.add(t_a);
        let tok_seq_a = view.d_tok_seq_idx;
        let tok_seq_b = view.d_tok_seq_idx.add(t_a);
        let aux_a = view.d_dflash_aux;
        let aux_b = if view.d_dflash_aux.is_null() {
            std::ptr::null_mut()
        } else {
            (view.d_dflash_aux as *mut u8)
                .add(t_a * MUSE_DFLASH2_TARGET_LAYERS.len() * h * 2) as *mut c_void
        };

        let elems_a = t_a * h;
        let elems_b = t_b * h;
        let mut pend_ffn_a: Option<u64> = None;
        let mut pend_ffn_b: Option<u64> = None;
        let mut dflash_tap_idx = 0usize;

        let profile = self.rank == 0 && env_profile_layers();
        let profile_t0 = if profile {
            let _ = self.stream.synchronize();
            Some(Instant::now())
        } else {
            None
        };
        let mut ar_wait_ms = 0.0f64;

        for l in 0..num_layers {
            let is_tap_layer = !view.d_dflash_aux.is_null()
                && dflash_tap_idx < MUSE_DFLASH2_TARGET_LAYERS.len()
                && l == MUSE_DFLASH2_TARGET_LAYERS[dflash_tap_idx] as usize;
            let is_global = self.layers[l].is_global;
            let pool_idx = self.layers[l].pool_idx;
            let apply_rope = i32::from(self.meta.layer_apply_rope(l));
            let window_left = self.meta.layer_window_left(l);
            let use_expanded_swa =
                !is_global && view.swa_expanded_ring_cap > 0 && pp.seq_split.is_none();

            let swa_tmp_mark = self.arena.checkpoint();
            let (
                k_cache_ptr,
                v_cache_ptr,
                kv_dtype_code,
                is_swa_ring,
                slot_a_ptr,
                slot_b_ptr,
                attn_bt_a,
                attn_bt_b,
                attn_max_blocks,
                eff_swa_ring_cap,
            ) = if is_global {
                let g = &self.global_kv[pool_idx];
                let bt_b = match pp.seq_split {
                    Some(s_split) => view.d_block_table.add(s_split * view.table_width),
                    None => view.d_block_table,
                };
                (
                    g.k_cache.raw_mut_ptr(),
                    g.v_cache.raw_mut_ptr(),
                    self.kv_dtype.aot_format_id(),
                    0i32,
                    glob_slot_a,
                    glob_slot_b,
                    view.d_block_table,
                    bt_b,
                    view.table_width as i32,
                    swa_ring_cap_i32,
                )
            } else if use_expanded_swa {
                let temp_cap = view.swa_expanded_ring_cap;
                let seq_temp_bytes = temp_cap * swa_row_bytes;
                let d_temp_k = self.arena.alloc(seq_temp_bytes)?;
                let d_temp_v = self.arena.alloc(seq_temp_bytes)?;
                let (pool_k, pool_v) = self.swa_pool.layer_ptrs(pool_idx);
                let seq_pool_bytes = self.swa_ring_cap * swa_row_bytes;
                let hist_start = p0.saturating_sub(window_left_u);
                if hist_start < p0 {
                    let src_k =
                        (pool_k as *const u8).add(swa_slot0 * seq_pool_bytes) as *const c_void;
                    let src_v =
                        (pool_v as *const u8).add(swa_slot0 * seq_pool_bytes) as *const c_void;
                    self.copy_ring_range_d2d(
                        src_k,
                        self.swa_ring_cap,
                        d_temp_k.as_mut_ptr(),
                        temp_cap,
                        hist_start,
                        p0,
                        swa_row_bytes,
                    )?;
                    self.copy_ring_range_d2d(
                        src_v,
                        self.swa_ring_cap,
                        d_temp_v.as_mut_ptr(),
                        temp_cap,
                        hist_start,
                        p0,
                        swa_row_bytes,
                    )?;
                }
                (
                    d_temp_k.as_mut_ptr(),
                    d_temp_v.as_mut_ptr(),
                    0i32,
                    1i32,
                    tok_seq_a,
                    tok_seq_b,
                    std::ptr::null(),
                    std::ptr::null(),
                    0i32,
                    temp_cap as i32,
                )
            } else {
                let (kp, vp) = self.swa_pool.layer_ptrs(pool_idx);
                let bt_b = match pp.seq_split {
                    Some(s_split) => view.d_seq_swa_slots.add(s_split),
                    None => view.d_seq_swa_slots,
                };
                (
                    kp,
                    vp,
                    0i32,
                    1i32,
                    swa_tok_a,
                    swa_tok_b,
                    view.d_seq_swa_slots,
                    bt_b,
                    1i32,
                    swa_ring_cap_i32,
                )
            };

            // ---- Phase 1: Drain prev FFN(A) AR + Attn(A) + Begin o_proj(A) AR ----
            if let Some(ep) = pend_ffn_a.take() {
                if profile {
                    let t_ar = Instant::now();
                    hp_ar.finish_reduce_and_h2d(
                        self.rank,
                        d_proj_a.as_mut_ptr(),
                        elems_a,
                        ep,
                        &self.stream,
                    )?;
                    ar_wait_ms += t_ar.elapsed().as_secs_f64() * 1000.0;
                } else {
                    hp_ar.finish_reduce_and_h2d(
                        self.rank,
                        d_proj_a.as_mut_ptr(),
                        elems_a,
                        ep,
                        &self.stream,
                    )?;
                }
                let prev_post_ffn_w = self.layers[l - 1].post_feedforward_layernorm_f32.as_ptr();
                let cur_in_w = self.layers[l].input_layernorm_f32.as_ptr();
                self.aot.muse_postnorm_res_prenorm_fp16(
                    d_proj_a.as_ptr(),
                    res_a,
                    prev_post_ffn_w,
                    cur_in_w,
                    norm_a,
                    t_a as i32,
                    h as i32,
                    self.meta.post_norm_eps,
                    self.meta.rms_norm_eps,
                    add_one,
                    self.stream.raw(),
                )?;
            }
            if is_tap_layer {
                self.aot.copy_strided_rows_fp16(
                    res_a as *const c_void,
                    aux_a,
                    t_a as i64,
                    h as i32,
                    (MUSE_DFLASH2_TARGET_LAYERS.len() * h) as i32,
                    (dflash_tap_idx * h) as i32,
                    self.stream.raw(),
                )?;
            }
            self.dispatch_linear(
                cublas,
                t_a,
                norm_a as *const c_void,
                &self.layers[l].qkv_gate_proj,
                d_slab_a.as_mut_ptr(),
            )?;
            self.aot.muse_qknorm_rope_kv_store_fp16(
                d_slab_a.as_mut_ptr(),
                qkv_stride as i32,
                pos_a,
                slot_a_ptr,
                k_cache_ptr,
                v_cache_ptr,
                t_a as i32,
                self.shard.q_local as i32,
                self.shard.kv_local as i32,
                self.meta.head_dim as i32,
                self.meta.qk_scale_factor,
                self.meta.rope_theta,
                apply_rope,
                self.meta.rms_norm_eps,
                kv_dtype_code,
                is_swa_ring,
                eff_swa_ring_cap,
                self.stream.raw(),
            )?;
            self.aot.moe_gather_compact_fp16(
                d_slab_a.as_ptr(),
                view.d_q_extract_indices,
                d_q_cnt_a,
                d_q_contig.as_mut_ptr(),
                q_extract_cap_a as i32,
                q_chunk_w as i32,
                self.stream.raw(),
            )?;
            self.aot.fa2_d128_paged_prefill_fp16(
                d_q_contig.as_ptr(),
                k_cache_ptr as *const c_void,
                v_cache_ptr as *const c_void,
                attn_bt_a,
                d_sl_a,
                d_cu_a,
                d_slab_b.as_mut_ptr(),
                std::ptr::null_mut(),
                num_seqs_a as i32,
                pp.max_q_a as i32,
                self.shard.q_local as i32,
                self.shard.kv_local as i32,
                MUSE_PAGE_SIZE as i32,
                attn_max_blocks,
                window_left,
                kv_dtype_code,
                is_swa_ring,
                eff_swa_ring_cap,
                softmax_scale,
                self.stream.raw(),
            )?;
            if self.meta.has_attn_gate {
                self.aot.muse_sigmoid_gate_mul_strided_fp16(
                    d_slab_b.as_mut_ptr(),
                    d_slab_a.as_ptr(),
                    t_a as i32,
                    q_dim as i32,
                    qkv_stride as i32,
                    gate_offset as i32,
                    self.stream.raw(),
                )?;
            }
            self.dispatch_linear(
                cublas,
                t_a,
                d_slab_b.as_ptr(),
                &self.layers[l].o_proj,
                d_proj_a.as_mut_ptr(),
            )?;
            let ep_aa = hp_ar.begin_d2h(self.rank, d_proj_a.as_ptr(), elems_a, &self.stream)?;

            // ---- Phase 2: Drain prev FFN(B) AR + Attn(B) (overlaps o_proj(A) AR!) + Begin o_proj(B) AR ----
            if let Some(ep) = pend_ffn_b.take() {
                if profile {
                    let t_ar = Instant::now();
                    hp_ar.finish_reduce_and_h2d(
                        self.rank,
                        d_proj_b.as_mut_ptr(),
                        elems_b,
                        ep,
                        &self.stream,
                    )?;
                    ar_wait_ms += t_ar.elapsed().as_secs_f64() * 1000.0;
                } else {
                    hp_ar.finish_reduce_and_h2d(
                        self.rank,
                        d_proj_b.as_mut_ptr(),
                        elems_b,
                        ep,
                        &self.stream,
                    )?;
                }
                let prev_post_ffn_w = self.layers[l - 1].post_feedforward_layernorm_f32.as_ptr();
                let cur_in_w = self.layers[l].input_layernorm_f32.as_ptr();
                self.aot.muse_postnorm_res_prenorm_fp16(
                    d_proj_b.as_ptr(),
                    res_b,
                    prev_post_ffn_w,
                    cur_in_w,
                    norm_b,
                    t_b as i32,
                    h as i32,
                    self.meta.post_norm_eps,
                    self.meta.rms_norm_eps,
                    add_one,
                    self.stream.raw(),
                )?;
            }
            if is_tap_layer {
                self.aot.copy_strided_rows_fp16(
                    res_b as *const c_void,
                    aux_b,
                    t_b as i64,
                    h as i32,
                    (MUSE_DFLASH2_TARGET_LAYERS.len() * h) as i32,
                    (dflash_tap_idx * h) as i32,
                    self.stream.raw(),
                )?;
                dflash_tap_idx += 1;
            }
            self.dispatch_linear(
                cublas,
                t_b,
                norm_b as *const c_void,
                &self.layers[l].qkv_gate_proj,
                d_slab_a.as_mut_ptr(),
            )?;
            self.aot.muse_qknorm_rope_kv_store_fp16(
                d_slab_a.as_mut_ptr(),
                qkv_stride as i32,
                pos_b,
                slot_b_ptr,
                k_cache_ptr,
                v_cache_ptr,
                t_b as i32,
                self.shard.q_local as i32,
                self.shard.kv_local as i32,
                self.meta.head_dim as i32,
                self.meta.qk_scale_factor,
                self.meta.rope_theta,
                apply_rope,
                self.meta.rms_norm_eps,
                kv_dtype_code,
                is_swa_ring,
                eff_swa_ring_cap,
                self.stream.raw(),
            )?;
            self.aot.moe_gather_compact_fp16(
                d_slab_a.as_ptr(),
                view.d_q_extract_indices,
                d_q_cnt_b,
                d_q_contig.as_mut_ptr(),
                q_extract_cap_b as i32,
                q_chunk_w as i32,
                self.stream.raw(),
            )?;
            self.aot.fa2_d128_paged_prefill_fp16(
                d_q_contig.as_ptr(),
                k_cache_ptr as *const c_void,
                v_cache_ptr as *const c_void,
                attn_bt_b,
                d_sl_b,
                d_cu_b,
                d_slab_b.as_mut_ptr(),
                std::ptr::null_mut(),
                num_seqs_b as i32,
                pp.max_q_b as i32,
                self.shard.q_local as i32,
                self.shard.kv_local as i32,
                MUSE_PAGE_SIZE as i32,
                attn_max_blocks,
                window_left,
                kv_dtype_code,
                is_swa_ring,
                eff_swa_ring_cap,
                softmax_scale,
                self.stream.raw(),
            )?;
            if use_expanded_swa {
                let temp_cap = view.swa_expanded_ring_cap;
                let (pool_k, pool_v) = self.swa_pool.layer_ptrs(pool_idx);
                let seq_pool_bytes = self.swa_ring_cap * swa_row_bytes;
                let tail_start = p0.max(p1.saturating_sub(self.swa_ring_cap));
                if tail_start < p1 {
                    let dst_k =
                        (pool_k as *mut u8).add(swa_slot0 * seq_pool_bytes) as *mut c_void;
                    let dst_v =
                        (pool_v as *mut u8).add(swa_slot0 * seq_pool_bytes) as *mut c_void;
                    self.copy_ring_range_d2d(
                        k_cache_ptr as *const c_void,
                        temp_cap,
                        dst_k,
                        self.swa_ring_cap,
                        tail_start,
                        p1,
                        swa_row_bytes,
                    )?;
                    self.copy_ring_range_d2d(
                        v_cache_ptr as *const c_void,
                        temp_cap,
                        dst_v,
                        self.swa_ring_cap,
                        tail_start,
                        p1,
                        swa_row_bytes,
                    )?;
                }
            }
            self.arena.restore(swa_tmp_mark);

            if self.meta.has_attn_gate {
                self.aot.muse_sigmoid_gate_mul_strided_fp16(
                    d_slab_b.as_mut_ptr(),
                    d_slab_a.as_ptr(),
                    t_b as i32,
                    q_dim as i32,
                    qkv_stride as i32,
                    gate_offset as i32,
                    self.stream.raw(),
                )?;
            }
            self.dispatch_linear(
                cublas,
                t_b,
                d_slab_b.as_ptr(),
                &self.layers[l].o_proj,
                d_proj_b.as_mut_ptr(),
            )?;
            let ep_ab = hp_ar.begin_d2h(self.rank, d_proj_b.as_ptr(), elems_b, &self.stream)?;

            // ---- Phase 3: Finish o_proj(A) AR + MLP(A) (overlaps o_proj(B) AR!) + Begin down_proj(A) AR ----
            let post_attn_w = self.layers[l].post_attention_layernorm_f32.as_ptr();
            let pre_ffn_w = self.layers[l].pre_feedforward_layernorm_f32.as_ptr();
            if profile {
                let t_ar = Instant::now();
                hp_ar.finish_reduce_and_h2d(
                    self.rank,
                    d_proj_a.as_mut_ptr(),
                    elems_a,
                    ep_aa,
                    &self.stream,
                )?;
                ar_wait_ms += t_ar.elapsed().as_secs_f64() * 1000.0;
            } else {
                hp_ar.finish_reduce_and_h2d(
                    self.rank,
                    d_proj_a.as_mut_ptr(),
                    elems_a,
                    ep_aa,
                    &self.stream,
                )?;
            }
            self.aot.muse_postnorm_res_prenorm_fp16(
                d_proj_a.as_ptr(),
                res_a,
                post_attn_w,
                pre_ffn_w,
                norm_a,
                t_a as i32,
                h as i32,
                self.meta.post_norm_eps,
                self.meta.rms_norm_eps,
                add_one,
                self.stream.raw(),
            )?;
            self.dispatch_linear(
                cublas,
                t_a,
                norm_a as *const c_void,
                &self.layers[l].gate_up_proj,
                d_slab_a.as_mut_ptr(),
            )?;
            self.aot.silu_and_mul_fp16(
                d_slab_a.as_ptr(),
                d_slab_b.as_mut_ptr(),
                t_a as i64,
                inter_local as i32,
                self.stream.raw(),
            )?;
            self.dispatch_linear(
                cublas,
                t_a,
                d_slab_b.as_ptr(),
                &self.layers[l].down_proj,
                d_proj_a.as_mut_ptr(),
            )?;
            pend_ffn_a = Some(hp_ar.begin_d2h(
                self.rank,
                d_proj_a.as_ptr(),
                elems_a,
                &self.stream,
            )?);

            // ---- Phase 4: Finish o_proj(B) AR + MLP(B) (overlaps down_proj(A) AR!) + Begin down_proj(B) AR ----
            if profile {
                let t_ar = Instant::now();
                hp_ar.finish_reduce_and_h2d(
                    self.rank,
                    d_proj_b.as_mut_ptr(),
                    elems_b,
                    ep_ab,
                    &self.stream,
                )?;
                ar_wait_ms += t_ar.elapsed().as_secs_f64() * 1000.0;
            } else {
                hp_ar.finish_reduce_and_h2d(
                    self.rank,
                    d_proj_b.as_mut_ptr(),
                    elems_b,
                    ep_ab,
                    &self.stream,
                )?;
            }
            self.aot.muse_postnorm_res_prenorm_fp16(
                d_proj_b.as_ptr(),
                res_b,
                post_attn_w,
                pre_ffn_w,
                norm_b,
                t_b as i32,
                h as i32,
                self.meta.post_norm_eps,
                self.meta.rms_norm_eps,
                add_one,
                self.stream.raw(),
            )?;
            self.dispatch_linear(
                cublas,
                t_b,
                norm_b as *const c_void,
                &self.layers[l].gate_up_proj,
                d_slab_a.as_mut_ptr(),
            )?;
            self.aot.silu_and_mul_fp16(
                d_slab_a.as_ptr(),
                d_slab_b.as_mut_ptr(),
                t_b as i64,
                inter_local as i32,
                self.stream.raw(),
            )?;
            self.dispatch_linear(
                cublas,
                t_b,
                d_slab_b.as_ptr(),
                &self.layers[l].down_proj,
                d_proj_b.as_mut_ptr(),
            )?;
            pend_ffn_b = Some(hp_ar.begin_d2h(
                self.rank,
                d_proj_b.as_ptr(),
                elems_b,
                &self.stream,
            )?);
        }

        // Final drain after Layer 51 (no next input_layernorm -> pre_w=null, pre_out=null).
        let last_post_ffn_w = self.layers[num_layers - 1]
            .post_feedforward_layernorm_f32
            .as_ptr();
        if let Some(ep) = pend_ffn_a.take() {
            if profile {
                let t_ar = Instant::now();
                hp_ar.finish_reduce_and_h2d(
                    self.rank,
                    d_proj_a.as_mut_ptr(),
                    elems_a,
                    ep,
                    &self.stream,
                )?;
                ar_wait_ms += t_ar.elapsed().as_secs_f64() * 1000.0;
            } else {
                hp_ar.finish_reduce_and_h2d(
                    self.rank,
                    d_proj_a.as_mut_ptr(),
                    elems_a,
                    ep,
                    &self.stream,
                )?;
            }
            self.aot.muse_postnorm_res_prenorm_fp16(
                d_proj_a.as_ptr(),
                res_a,
                last_post_ffn_w,
                std::ptr::null(),
                std::ptr::null_mut(),
                t_a as i32,
                h as i32,
                self.meta.post_norm_eps,
                self.meta.rms_norm_eps,
                add_one,
                self.stream.raw(),
            )?;
        }
        if let Some(ep) = pend_ffn_b.take() {
            if profile {
                let t_ar = Instant::now();
                hp_ar.finish_reduce_and_h2d(
                    self.rank,
                    d_proj_b.as_mut_ptr(),
                    elems_b,
                    ep,
                    &self.stream,
                )?;
                ar_wait_ms += t_ar.elapsed().as_secs_f64() * 1000.0;
            } else {
                hp_ar.finish_reduce_and_h2d(
                    self.rank,
                    d_proj_b.as_mut_ptr(),
                    elems_b,
                    ep,
                    &self.stream,
                )?;
            }
            self.aot.muse_postnorm_res_prenorm_fp16(
                d_proj_b.as_ptr(),
                res_b,
                last_post_ffn_w,
                std::ptr::null(),
                std::ptr::null_mut(),
                t_b as i32,
                h as i32,
                self.meta.post_norm_eps,
                self.meta.rms_norm_eps,
                add_one,
                self.stream.raw(),
            )?;
        }
        if let Some(t0) = profile_t0 {
            let _ = self.stream.synchronize();
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let total_tok = t_a + t_b;
            let tok_per_s = if total_ms > 0.0 {
                (total_tok as f64) * 1000.0 / total_ms
            } else {
                0.0
            };
            tracing::info!(
                rank = self.rank,
                num_seqs = view.num_seqs,
                total_tokens = total_tok,
                t_a,
                t_b,
                num_seqs_a,
                num_seqs_b,
                layers = num_layers,
                total_ms = format_args!("{total_ms:.2}"),
                ar_wait_ms = format_args!("{ar_wait_ms:.2}"),
                tok_per_s = format_args!("{tok_per_s:.1}"),
                "SM75_PROFILE_LAYERS Muse ping-pong prefill timing"
            );
        }
        Ok(())
    }

    /// Execute full 52-layer Muse-Glimmer-1.5-30B-NVFP4 forward pass + final norm + optional `lm_head` + softcap.
    /// Returns the device pointer to post-final-norm hidden states (`[total_tokens, hidden_size]` FP16).
    pub(super) unsafe fn run_transformer_gpu(
        &mut self,
        cublas: &CublasHandle,
        view: &MuseStepView,
        eager: Option<&MuseEagerMeta<'_>>,
    ) -> Result<*const c_void> {
        let total_tokens = view.total_tokens;
        let num_seqs = view.num_seqs;
        let h = self.meta.hidden_size;
        let num_layers = self.layers.len();
        let softmax_scale = 1.0f32 / (self.meta.head_dim as f32).sqrt();

        let d_residual = self.arena.alloc(total_tokens * h * 2)?;
        let d_normed = self.arena.alloc(total_tokens * h * 2)?;

        // Invariant 1: NVFP4 embed_tokens + optional vision scatter + unit embed_norm(gamma=1.0, eps=1e-5).
        // Decode CUDA Graphs (`view.in_cuda_graph`) and text-only tail chunks (`vision_token_positions.is_empty()`)
        // skip scatter completely and keep single-pass fused `embed_norm`.
        let vision_scatter_ops: Vec<(usize, usize)> = if view.in_cuda_graph {
            Vec::new()
        } else if let Some(em) = eager {
            if let Some(ref vb) = em.plan.vision {
                muse_collect_vision_scatter_ops(
                    em.plan,
                    em.row_offsets,
                    total_tokens,
                    vb.patch_embeds_f16.len() / h,
                )
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let has_vision_scatter = !vision_scatter_ops.is_empty();

        match &self.embed_tokens {
            MuseEmbedTable::Nvfp4 {
                w_packed,
                w_scale_fp8,
                w_scale2,
            } => {
                // Pure text fuses unit RMSNorm in 1 pass; multimodal scatters vision features first!
                let apply_unit_rms = i32::from(self.meta.has_embed_norm && !has_vision_scatter);
                self.aot.nvfp4_embedding_lookup_fp16(
                    view.d_token_ids,
                    w_packed.as_ptr(),
                    w_scale_fp8.as_ptr(),
                    *w_scale2,
                    d_residual.as_mut_ptr(),
                    total_tokens as i32,
                    h as i32,
                    apply_unit_rms,
                    self.meta.rms_norm_eps,
                    self.stream.raw(),
                )?;
            }
            MuseEmbedTable::Fp16(table) => {
                self.aot.embedding_lookup_hc_fp16(
                    table.as_ptr(),
                    view.d_token_ids,
                    d_residual.as_mut_ptr(),
                    total_tokens as i64,
                    h as i32,
                    1,
                    self.stream.raw(),
                )?;
                if self.meta.has_embed_norm && !has_vision_scatter {
                    self.aot.rmsnorm_fp16(
                        d_residual.as_ptr(),
                        self.unit_ones_fp16.as_ptr(),
                        d_normed.as_mut_ptr(),
                        total_tokens as i64,
                        h as i32,
                        self.meta.rms_norm_eps,
                        0,
                        self.stream.raw(),
                    )?;
                    self.runtime.memcpy_d2d_async(
                        d_residual.as_mut_ptr(),
                        d_normed.as_ptr(),
                        total_tokens * h * 2,
                        &self.stream,
                    )?;
                }
            }
        }

        // Multimodal vision scatter at `<image>` token positions BEFORE unit `embed_norm(gamma=1.0, eps=1e-5)`,
        // using a bounded `<= 32 MiB` `StaticArena` staging buffer (zero `cudaMalloc` OOM!).
        if has_vision_scatter {
            if let Some(em) = eager {
                if let Some(ref vb) = em.plan.vision {
                    muse_scatter_vision_embeds_bounded(
                        &self.runtime,
                        &self.stream,
                        &mut self.arena,
                        d_residual.as_mut_ptr(),
                        &vb.patch_embeds_f16,
                        &vision_scatter_ops,
                        h,
                    )?;
                }
            }
            if self.meta.has_embed_norm {
                self.aot.rmsnorm_fp16(
                    d_residual.as_ptr(),
                    self.unit_ones_fp16.as_ptr(),
                    d_normed.as_mut_ptr(),
                    total_tokens as i64,
                    h as i32,
                    self.meta.rms_norm_eps,
                    0,
                    self.stream.raw(),
                )?;
                self.runtime.memcpy_d2d_async(
                    d_residual.as_mut_ptr(),
                    d_normed.as_ptr(),
                    total_tokens * h * 2,
                    &self.stream,
                )?;
            }
        }

        // Layer 0 input_layernorm (Gemma +1.0 pre-applied in FP16, eps=1e-5).
        self.aot.rmsnorm_fp16(
            d_residual.as_ptr(),
            self.layer0_input_norm_f16.as_ptr(),
            d_normed.as_mut_ptr(),
            total_tokens as i64,
            h as i32,
            self.meta.rms_norm_eps,
            0,
            self.stream.raw(),
        )?;

        let qkv_stride = self.shard.qkv_gate_dim_local;
        let q_dim = self.shard.q_dim_local;
        let gate_offset = self.shard.gate_offset;
        let inter_local = self.shard.inter_local;
        let gate_up_dim = self.shard.gate_up_dim_local;
        let q_chunk_w = self.graph_io.q_extract_chunk_width;
        let q_extract_cap = total_tokens * (q_dim / q_chunk_w);
        let swa_row_bytes = self.shard.kv_local * self.meta.head_dim * 2;
        let swa_ring_cap_i32 = self.swa_ring_cap as i32;

        // P0-1: Reuse non-overlapping scratch slabs across Attention and MLP phases:
        // - `d_slab_a`: `d_qkv_gate` -> `d_proj_out` (o_proj) -> `d_gate_up` -> `d_proj_out` (down_proj)
        // - `d_slab_b`: `d_attn_out` -> `d_mlp_act`
        // - `d_q_contig`: transient inside Attention checkpoint (freed before o_proj/AR/MLP)
        let layers_mark = self.arena.checkpoint();
        let slab_a_cols = qkv_stride.max(gate_up_dim).max(h);
        let slab_b_cols = q_dim.max(inter_local);

        // Gate 3 Upgrade #3: 2-Microbatch Ping-Pong Prefill Overlap with `HostPinnedPipe` AR
        // (both `num_seqs == 1` token split AND `num_seqs >= 2` clean sequence-boundary split!).
        let pingpong_plan = if !view.in_cuda_graph
            && self.tp > 1
            && self.prefill_ar_route == PrefillCollectiveRoute::HostPinnedPipe
            && !has_vision_scatter
            && env_prefill_pingpong()
            && eager.is_some()
        {
            self.host_pinned_ar.as_ref().and_then(|hp| {
                let (seq_split, t_a, t_b, max_q_a, max_q_b) = if num_seqs == 1 {
                    let (ta, tb) =
                        compute_muse_prefill_pingpong_split(total_tokens, h, hp.cap_elems())?;
                    (None, ta, tb, ta, tb)
                } else if view.swa_expanded_ring_cap == 0 {
                    let em_ref = eager?;
                    let seq_lens: Vec<usize> = em_ref
                        .plan
                        .sequences
                        .iter()
                        .map(|s| s.token_ids.len())
                        .collect();
                    let (s_split, ta, tb, qa, qb) =
                        compute_muse_multiseq_pingpong_split(&seq_lens, h, hp.cap_elems())?;
                    (Some(s_split), ta, tb, qa, qb)
                } else {
                    return None;
                };
                let t_max = t_a.max(t_b);
                let needed_bytes = (total_tokens * h
                    + t_max * (slab_a_cols + slab_b_cols + q_dim))
                    * 2
                    + if seq_split.is_none() && view.swa_expanded_ring_cap > 0 {
                        2 * view.swa_expanded_ring_cap * swa_row_bytes
                    } else {
                        0
                    }
                    + 8192;
                if self.arena.remaining_bytes() >= needed_bytes {
                    Some(MusePingPongPlan {
                        hp_ar: Arc::clone(hp),
                        seq_split,
                        t_a,
                        t_b,
                        max_q_a,
                        max_q_b,
                    })
                } else {
                    None
                }
            })
        } else {
            None
        };

        if let Some(pp) = pingpong_plan {
            let em = eager.expect("ping-pong prefill requires eager meta");
            self.run_transformer_pingpong_layers(
                cublas,
                view,
                em,
                &pp,
                d_residual.as_mut_ptr(),
                d_normed.as_mut_ptr(),
            )?;
        } else {
        let d_slab_a = self.arena.alloc(total_tokens * slab_a_cols * 2)?;
        let d_slab_b = self.arena.alloc(total_tokens * slab_b_cols * 2)?;
        let direct_proj_opt = self.prefill_direct_p2p_proj_buf(total_tokens, view.in_cuda_graph);
        let proj_out_ptr = direct_proj_opt.unwrap_or_else(|| d_slab_a.as_mut_ptr());

        let mut dflash_tap_idx = 0usize;
        for l in 0..num_layers {
            // Invariant 2: DFlash-2 residual stream capture BEFORE layer `l`'s `input_layernorm`!
            // `d_residual` always holds the exact pre-`input_layernorm` residual entering layer `l`
            // (layer `l-1`'s fused post-FFN kernel updates `d_residual` and writes `input_layernorm_l(h)` into `d_normed`).
            if !view.d_dflash_aux.is_null()
                && dflash_tap_idx < MUSE_DFLASH2_TARGET_LAYERS.len()
                && l == MUSE_DFLASH2_TARGET_LAYERS[dflash_tap_idx] as usize
            {
                self.aot.copy_strided_rows_fp16(
                    d_residual.as_ptr(),
                    view.d_dflash_aux,
                    total_tokens as i64,
                    h as i32,
                    (MUSE_DFLASH2_TARGET_LAYERS.len() * h) as i32,
                    (dflash_tap_idx * h) as i32,
                    self.stream.raw(),
                )?;
                dflash_tap_idx += 1;
            }

            let is_global = self.layers[l].is_global;
            let pool_idx = self.layers[l].pool_idx;
            let apply_rope = i32::from(self.meta.layer_apply_rope(l));
            let window_left = self.meta.layer_window_left(l);
            let use_expanded_swa = !is_global && view.swa_expanded_ring_cap > 0;

            // 1. Fused [Q, K, V, Gate] ModelOpt NVFP4 1x16 GEMM -> `d_slab_a`.
            self.dispatch_linear(
                cublas,
                total_tokens,
                d_normed.as_ptr(),
                &self.layers[l].qkv_gate_proj,
                d_slab_a.as_mut_ptr(),
            )?;

            // 2-4. QK-Norm + RoPE/NoPE + KV Store + Contiguous Q Extract + FA2 D=128 Attention -> `d_slab_b`.
            let attn_tmp_mark = self.arena.checkpoint();
            let (
                k_cache_ptr,
                v_cache_ptr,
                kv_dtype_code,
                is_swa_ring,
                slot_indices_ptr,
                attn_bt_ptr,
                attn_max_blocks,
                eff_swa_ring_cap,
            ) = if is_global {
                let g = &self.global_kv[pool_idx];
                (
                    g.k_cache.raw_mut_ptr(),
                    g.v_cache.raw_mut_ptr(),
                    self.kv_dtype.aot_format_id(),
                    0i32,
                    view.d_global_slots_i32,
                    view.d_block_table,
                    view.table_width as i32,
                    swa_ring_cap_i32,
                )
            } else if use_expanded_swa {
                // P0-2: Multi-chunk continuation where `[kv_min .. p0+L)` exceeds `swa_ring_cap = 2064`:
                // materialize a transient expanded SWA ring (`temp_cap >= window_left + max_q_len`)
                // in Arena so storing all `L` new tokens NEVER clobbers live history `[kv_min .. p0)`.
                let temp_cap = view.swa_expanded_ring_cap;
                let seq_temp_bytes = temp_cap * swa_row_bytes;
                let d_temp_k = self.arena.alloc(num_seqs * seq_temp_bytes)?;
                let d_temp_v = self.arena.alloc(num_seqs * seq_temp_bytes)?;
                let (pool_k, pool_v) = self.swa_pool.layer_ptrs(pool_idx);
                let seq_pool_bytes = self.swa_ring_cap * swa_row_bytes;
                let window_left_u = self.meta.sliding_window.saturating_sub(1);
                if let Some(em) = eager {
                    for s in 0..num_seqs {
                        let p0 = em.seq_start_positions[s];
                        let hist_start = p0.saturating_sub(window_left_u);
                        if hist_start < p0 {
                            let src_k = (pool_k as *const u8)
                                .add(em.swa_slots[s] * seq_pool_bytes)
                                as *const c_void;
                            let src_v = (pool_v as *const u8)
                                .add(em.swa_slots[s] * seq_pool_bytes)
                                as *const c_void;
                            let dst_k = (d_temp_k.as_mut_ptr() as *mut u8)
                                .add(s * seq_temp_bytes)
                                as *mut c_void;
                            let dst_v = (d_temp_v.as_mut_ptr() as *mut u8)
                                .add(s * seq_temp_bytes)
                                as *mut c_void;
                            self.copy_ring_range_d2d(
                                src_k,
                                self.swa_ring_cap,
                                dst_k,
                                temp_cap,
                                hist_start,
                                p0,
                                swa_row_bytes,
                            )?;
                            self.copy_ring_range_d2d(
                                src_v,
                                self.swa_ring_cap,
                                dst_v,
                                temp_cap,
                                hist_start,
                                p0,
                                swa_row_bytes,
                            )?;
                        }
                    }
                }
                (
                    d_temp_k.as_mut_ptr(),
                    d_temp_v.as_mut_ptr(),
                    0i32,
                    1i32,
                    view.d_tok_seq_idx,
                    std::ptr::null(),
                    0i32,
                    temp_cap as i32,
                )
            } else {
                let (kp, vp) = self.swa_pool.layer_ptrs(pool_idx);
                (
                    kp,
                    vp,
                    0i32,
                    1i32,
                    view.d_swa_tok_slots,
                    view.d_seq_swa_slots,
                    1i32,
                    swa_ring_cap_i32,
                )
            };

            self.aot.muse_qknorm_rope_kv_store_fp16(
                d_slab_a.as_mut_ptr(),
                qkv_stride as i32,
                view.d_positions,
                slot_indices_ptr,
                k_cache_ptr,
                v_cache_ptr,
                total_tokens as i32,
                self.shard.q_local as i32,
                self.shard.kv_local as i32,
                self.meta.head_dim as i32,
                self.meta.qk_scale_factor,
                self.meta.rope_theta,
                apply_rope,
                self.meta.rms_norm_eps,
                kv_dtype_code,
                is_swa_ring,
                eff_swa_ring_cap,
                self.stream.raw(),
            )?;

            // Extract contiguous Q [T, local_q_heads, 128] (0-cost alias when T == 1; 1 GPU launch when T > 1).
            let q_ptr = if total_tokens > 1 {
                let d_q = self.arena.alloc(total_tokens * q_dim * 2)?;
                self.aot.moe_gather_compact_fp16(
                    d_slab_a.as_ptr(),
                    view.d_q_extract_indices,
                    view.d_q_extract_count,
                    d_q.as_mut_ptr(),
                    q_extract_cap as i32,
                    q_chunk_w as i32,
                    self.stream.raw(),
                )?;
                d_q.as_ptr()
            } else {
                d_slab_a.as_ptr()
            };

            // Gate 3 Speed Closure: SM75 Tensor-Core `mma.sync.aligned.m16n8k8` Split-KV
            // `fa2_d128_decode_fp16` across 3 fast paths (both CUDA Graph and Eager!):
            // 1. Uniform Multi-Token Verify (`uniform_verify_m in 2..=16`): passes `batch_size = num_seqs`,
            //    `d_seq_swa_slots` / `d_block_table`, `d_seq_lens`, and `eff_splits | (verify_m << 8)`
            //    so KV is read 1x across all `verify_m` tokens & all GQA heads!
            // 2. Single-Token Decode (`is_all_single_token && T == num_seqs`): `batch_size = num_seqs`,
            //    `eff_splits` snapped to `num_sms` (1-wave 56 on T10) or `2 * num_sms` (2-wave 112 long-ctx Global!).
            // 3. Non-Uniform Verify (`T <= 64`): per-token fallback with `d_verify_seq_lens`.
            let use_uniform_verify = view.uniform_verify_m >= 2
                && view.uniform_verify_m <= 16
                && total_tokens == num_seqs * view.uniform_verify_m
                && (is_swa_ring == 0 || view.uniform_verify_m <= eff_swa_ring_cap as usize);
            let use_single_tok_decode = view.is_all_single_token && total_tokens == num_seqs;
            let use_per_tok_verify = !use_uniform_verify
                && !use_single_tok_decode
                && !view.d_verify_seq_lens.is_null()
                && (is_swa_ring != 0 || !view.d_tok_block_table.is_null());
            let use_split_kv_decode = view.swa_expanded_ring_cap == 0
                && total_tokens <= MUSE_MAX_DECODE_GRAPH_TOKENS
                && !view.d_fa2_split_scratch.is_null()
                && (use_uniform_verify || use_single_tok_decode || use_per_tok_verify);
            if use_split_kv_decode {
                let layer_long_ctx = is_swa_ring == 0 && view.is_long_ctx;
                let eff_splits =
                    muse_fa2_verify_decode_splits(total_tokens, self.num_sms, layer_long_ctx);
                let (dec_batch_size, dec_bt_ptr, dec_max_blocks, dec_seq_lens, packed_splits) =
                    if use_uniform_verify {
                        let (bt, mb) = if is_swa_ring != 0 {
                            (view.d_seq_swa_slots, 1i32)
                        } else {
                            (view.d_block_table, view.table_width as i32)
                        };
                        (
                            num_seqs as i32,
                            bt,
                            mb,
                            view.d_seq_lens,
                            muse_pack_fa2_decode_splits(eff_splits, view.uniform_verify_m),
                        )
                    } else if use_single_tok_decode {
                        let (bt, mb) = if is_swa_ring != 0 {
                            (view.d_seq_swa_slots, 1i32)
                        } else {
                            (view.d_block_table, view.table_width as i32)
                        };
                        (num_seqs as i32, bt, mb, view.d_seq_lens, eff_splits)
                    } else {
                        let (bt, mb) = if is_swa_ring != 0 {
                            (view.d_swa_tok_slots, 1i32)
                        } else {
                            (view.d_tok_block_table, view.table_width as i32)
                        };
                        (
                            total_tokens as i32,
                            bt,
                            mb,
                            view.d_verify_seq_lens,
                            eff_splits,
                        )
                    };
                self.aot.fa2_d128_decode_fp16(
                    q_ptr,
                    k_cache_ptr as *const c_void,
                    v_cache_ptr as *const c_void,
                    dec_bt_ptr,
                    dec_seq_lens,
                    d_slab_b.as_mut_ptr(),
                    std::ptr::null_mut(),
                    view.d_fa2_split_scratch,
                    dec_batch_size,
                    self.shard.q_local as i32,
                    self.shard.kv_local as i32,
                    MUSE_PAGE_SIZE as i32,
                    dec_max_blocks,
                    window_left,
                    kv_dtype_code,
                    is_swa_ring,
                    eff_swa_ring_cap,
                    softmax_scale,
                    packed_splits,
                    self.stream.raw(),
                )?;
            } else {
                self.aot.fa2_d128_paged_prefill_fp16(
                    q_ptr,
                    k_cache_ptr as *const c_void,
                    v_cache_ptr as *const c_void,
                    attn_bt_ptr,
                    view.d_seq_lens,
                    view.d_cu_seqlens,
                    d_slab_b.as_mut_ptr(),
                    std::ptr::null_mut(),
                    num_seqs as i32,
                    view.max_q_len as i32,
                    self.shard.q_local as i32,
                    self.shard.kv_local as i32,
                    MUSE_PAGE_SIZE as i32,
                    attn_max_blocks,
                    window_left,
                    kv_dtype_code,
                    is_swa_ring,
                    eff_swa_ring_cap,
                    softmax_scale,
                    self.stream.raw(),
                )?;
            }

            // Write back the newest live SWA tail `[max(p0, p1 - swa_ring_cap) .. p1)` from temp ring -> Pool 1A.
            if use_expanded_swa {
                let temp_cap = view.swa_expanded_ring_cap;
                let seq_temp_bytes = temp_cap * swa_row_bytes;
                let (pool_k, pool_v) = self.swa_pool.layer_ptrs(pool_idx);
                let seq_pool_bytes = self.swa_ring_cap * swa_row_bytes;
                if let Some(em) = eager {
                    for s in 0..num_seqs {
                        let p0 = em.seq_start_positions[s];
                        let p1 = em.seq_end_positions[s];
                        let tail_start = p0.max(p1.saturating_sub(self.swa_ring_cap));
                        if tail_start < p1 {
                            let src_k = (k_cache_ptr as *const u8)
                                .add(s * seq_temp_bytes)
                                as *const c_void;
                            let src_v = (v_cache_ptr as *const u8)
                                .add(s * seq_temp_bytes)
                                as *const c_void;
                            let dst_k = (pool_k as *mut u8)
                                .add(em.swa_slots[s] * seq_pool_bytes)
                                as *mut c_void;
                            let dst_v = (pool_v as *mut u8)
                                .add(em.swa_slots[s] * seq_pool_bytes)
                                as *mut c_void;
                            self.copy_ring_range_d2d(
                                src_k,
                                temp_cap,
                                dst_k,
                                self.swa_ring_cap,
                                tail_start,
                                p1,
                                swa_row_bytes,
                            )?;
                            self.copy_ring_range_d2d(
                                src_v,
                                temp_cap,
                                dst_v,
                                self.swa_ring_cap,
                                tail_start,
                                p1,
                                swa_row_bytes,
                            )?;
                        }
                    }
                }
            }
            self.arena.restore(attn_tmp_mark);

            // 5. Strided sigmoid attention gate (`d_slab_b *= sigmoid(gate in d_slab_a)`) + Row-Parallel `o_proj`.
            if self.meta.has_attn_gate {
                self.aot.muse_sigmoid_gate_mul_strided_fp16(
                    d_slab_b.as_mut_ptr(),
                    d_slab_a.as_ptr(),
                    total_tokens as i32,
                    q_dim as i32,
                    qkv_stride as i32,
                    gate_offset as i32,
                    self.stream.raw(),
                )?;
            }
            // `d_qkv_gate` in `d_slab_a` is now dead -> `o_proj` reuses `d_slab_a` (or direct `peer_ptrs[rank]`).
            self.dispatch_linear(
                cublas,
                total_tokens,
                d_slab_b.as_ptr(),
                &self.layers[l].o_proj,
                proj_out_ptr,
            )?;

            // 6. Lossless FP16 AR + post_attention_layernorm(1e-8, +1.0) + h += o + pre_feedforward_layernorm(1e-5, +1.0).
            let post_attn_w = self.layers[l].post_attention_layernorm_f32.as_ptr();
            let pre_ffn_w = self.layers[l].pre_feedforward_layernorm_f32.as_ptr();
            self.allreduce_postnorm_res_prenorm(
                proj_out_ptr,
                d_residual.as_mut_ptr(),
                post_attn_w,
                pre_ffn_w,
                d_normed.as_mut_ptr(),
                total_tokens,
                view.in_cuda_graph,
            )?;

            // 7. SwiGLU MLP (`gate_up_proj -> d_slab_a` + `silu_and_mul_fp16 -> d_slab_b` + `down_proj -> proj_out_ptr`).
            self.dispatch_linear(
                cublas,
                total_tokens,
                d_normed.as_ptr(),
                &self.layers[l].gate_up_proj,
                d_slab_a.as_mut_ptr(),
            )?;
            self.aot.silu_and_mul_fp16(
                d_slab_a.as_ptr(),
                d_slab_b.as_mut_ptr(),
                total_tokens as i64,
                inter_local as i32,
                self.stream.raw(),
            )?;
            self.dispatch_linear(
                cublas,
                total_tokens,
                d_slab_b.as_ptr(),
                &self.layers[l].down_proj,
                proj_out_ptr,
            )?;

            // 8. Lossless FP16 AR + post_feedforward_layernorm(1e-8, +1.0) + h += ffn + next input_layernorm(1e-5, +1.0).
            let post_ffn_w = self.layers[l].post_feedforward_layernorm_f32.as_ptr();
            let (next_in_w, next_in_out) = if l + 1 < num_layers {
                (
                    self.layers[l + 1].input_layernorm_f32.as_ptr(),
                    d_normed.as_mut_ptr(),
                )
            } else {
                (std::ptr::null(), std::ptr::null_mut())
            };
            self.allreduce_postnorm_res_prenorm(
                proj_out_ptr,
                d_residual.as_mut_ptr(),
                post_ffn_w,
                next_in_w,
                next_in_out,
                total_tokens,
                view.in_cuda_graph,
            )?;
        }
        }
        // Release shared layer slabs before `lm_head` so Arena headroom is maximized.
        self.arena.restore(layers_mark);

        // Invariant 7a: Final norm is PLAIN RMSNorm (`add_unit_offset = 0`, NEVER +1.0!), `eps = 1e-5`.
        self.aot.rmsnorm_fp16(
            d_residual.as_ptr(),
            self.final_norm_f16.as_ptr(),
            d_normed.as_mut_ptr(),
            total_tokens as i64,
            h as i32,
            self.meta.rms_norm_eps,
            0,
            self.stream.raw(),
        )?;

        if !view.compute_lm_head {
            return Ok(d_normed.as_ptr());
        }

        let lm_mark = self.arena.checkpoint();
        let (lm_in_ptr, lm_rows) = if view.lm_head_all_rows {
            (d_normed.as_ptr(), total_tokens)
        } else {
            let em = eager.expect("eager meta required for last-token lm_head gather");
            let d_last = self.arena.alloc(num_seqs * h * 2)?;
            for s in 0..num_seqs {
                let last_row = (em.h_cu_seqlens[s + 1] - 1).max(0) as usize;
                self.runtime.memcpy_d2d_async(
                    (d_last.as_mut_ptr() as *mut u8).add(s * h * 2) as *mut c_void,
                    (d_normed.as_ptr() as *const u8).add(last_row * h * 2) as *const c_void,
                    h * 2,
                    &self.stream,
                )?;
            }
            (d_last.as_ptr(), num_seqs)
        };

        // Invariant 7b-7c: Vocab-sharded 64-aligned NVFP4 `lm_head` + GPU `softcap_logits_fp32`,
        // chunked automatically along `lm_rows` if needed so `d_logits` can NEVER OOM Arena.
        let logit_row_bytes = self.shard.vocab_local * 2;
        let max_chunk_rows = if view.in_cuda_graph {
            lm_rows.max(1)
        } else {
            (self.arena.remaining_bytes() / logit_row_bytes.max(1))
                .clamp(1, lm_rows.max(1))
        };
        let d_logits = self.arena.alloc(max_chunk_rows * logit_row_bytes)?;
        let mut r_start = 0usize;
        while r_start < lm_rows {
            let cur_rows = (lm_rows - r_start).min(max_chunk_rows);
            let cur_in_ptr =
                (lm_in_ptr as *const u8).add(r_start * h * 2) as *const c_void;
            self.dispatch_linear(
                cublas,
                cur_rows,
                cur_in_ptr,
                &self.lm_head_tp,
                d_logits.as_mut_ptr(),
            )?;

            // Optional per-step GrammarMaskHook bitmask (eager path).
            if !view.in_cuda_graph {
                if let Some(ref hook) = self.grammar_mask_hook {
                    if hook.has_any_mask() {
                        let mut h_row = vec![0u16; self.shard.vocab_local];
                        self.stream.synchronize()?;
                        for lr in 0..cur_rows {
                            let r = r_start + lr;
                            let s_idx = if view.lm_head_all_rows {
                                eager
                                    .map(|em| {
                                        (0..num_seqs)
                                            .rev()
                                            .find(|&s| (em.h_cu_seqlens[s] as usize) <= r)
                                            .unwrap_or(0)
                                    })
                                    .unwrap_or_else(|| r.min(num_seqs.saturating_sub(1)))
                            } else {
                                r.min(num_seqs.saturating_sub(1))
                            };
                            if hook.slot_mask(s_idx).is_some() {
                                let row_dev =
                                    (d_logits.as_mut_ptr() as *mut u8).add(lr * logit_row_bytes);
                                self.runtime.memcpy_d2h_async(
                                    bytemuck::cast_slice_mut(&mut h_row),
                                    row_dev as *const c_void,
                                    &self.stream,
                                )?;
                                self.stream.synchronize()?;
                                muse_apply_grammar_mask_f16_shard(
                                    hook,
                                    s_idx,
                                    self.shard.vocab_offset,
                                    &mut h_row,
                                );
                                self.runtime.memcpy_h2d_async(
                                    row_dev as *mut c_void,
                                    bytemuck::cast_slice(&h_row),
                                    &self.stream,
                                )?;
                            }
                        }
                    }
                }
            }

            // Monotonicity of `softcap * tanh((x * mult) / softcap)` preserves exact argmax & top-K.
            if !view.compute_lse_host_softcap {
                if view.use_topk_extract {
                    let out_ids_ptr = view.d_out_topk_ids.add(r_start * view.extract_k);
                    let out_vals_ptr = view.d_out_topk_vals.add(r_start * view.extract_k);
                    self.aot.topk_vocab_fp16(
                        d_logits.as_ptr(),
                        out_ids_ptr,
                        out_vals_ptr,
                        cur_rows as i32,
                        self.shard.vocab_local as i32,
                        self.shard.vocab_offset as i32,
                        view.extract_k as i32,
                        self.stream.raw(),
                    )?;
                    self.aot.softcap_logits_fp32(
                        out_vals_ptr,
                        (cur_rows * view.extract_k) as i64,
                        self.meta.output_multiplier,
                        self.meta.final_logit_softcapping,
                        self.stream.raw(),
                    )?;
                } else {
                    let out_ids_ptr = view.d_out_ids.add(r_start);
                    let out_vals_ptr = view.d_out_vals.add(r_start);
                    self.aot.argmax_with_val_fp16(
                        d_logits.as_ptr(),
                        out_ids_ptr,
                        out_vals_ptr,
                        cur_rows as i32,
                        self.shard.vocab_local as i32,
                        self.shard.vocab_offset as i32,
                        self.stream.raw(),
                    )?;
                    self.aot.softcap_logits_fp32(
                        out_vals_ptr,
                        cur_rows as i64,
                        self.meta.output_multiplier,
                        self.meta.final_logit_softcapping,
                        self.stream.raw(),
                    )?;
                }
            }
            r_start += cur_rows;
        }

        self.arena.restore(lm_mark);
        Ok(d_normed.as_ptr())
    }

    /// Chunked exact full-vocab `lm_head` + GPU `softcap_logits_fp32` + repetition penalty + LSE + top-K
    /// (used strictly on eager steps requesting OpenAI `logprobs` or `repetition_penalty != 1.0`,
    /// bounded to `<= 64` rows per chunk so Arena can NEVER OOM, P0-1).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_exact_softcap_host_reduction_chunked(
        &mut self,
        plan: &StepPlan,
        lm_in_ptr: *const c_void,
        lm_rows: usize,
        lm_head_all_rows: bool,
        extract_k: usize,
        row_offsets: &[usize],
        swa_slots: &[usize],
    ) -> Result<(Vec<i32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let vl = self.shard.vocab_local;
        let vo = self.shard.vocab_offset;
        let h = self.meta.hidden_size;
        let num_seqs = plan.sequences.len();

        let mut h_tk_ids = vec![0i32; lm_rows * extract_k];
        let mut h_tk_vals = vec![f32::NEG_INFINITY; lm_rows * extract_k];
        let mut h_lse_max = vec![f32::NEG_INFINITY; lm_rows];
        let mut h_lse_sum = vec![0.0f32; lm_rows];

        // Reserve space for both FP16 logits (2 B/elem) and FP32 softcap buffer (4 B/elem) per chunk.
        let bytes_per_row_pair = vl.saturating_mul(6).max(1);
        let chunk_cap = (self.arena.remaining_bytes() / bytes_per_row_pair)
            .clamp(1, MUSE_EXACT_LM_HEAD_MAX_CHUNK_ROWS)
            .min(lm_rows.max(1));
        let sc_mark = self.arena.checkpoint();
        let d_logits_f16 = self.arena.alloc(chunk_cap * vl * 2)?;
        let d_logits_f32 = self.arena.alloc_typed::<f32>(chunk_cap * vl).ok();

        let mut raw_f16 = vec![0u16; chunk_cap * vl];
        let mut logits_f32 = vec![0.0f32; chunk_cap * vl];

        let mut r_start = 0usize;
        while r_start < lm_rows {
            let cur_rows = (lm_rows - r_start).min(chunk_cap);
            let cur_elems = cur_rows * vl;
            let cur_in_ptr =
                unsafe { (lm_in_ptr as *const u8).add(r_start * h * 2) as *const c_void };
            {
                let cublas_arc = Arc::clone(&self.cublas);
                let cublas = cublas_arc
                    .lock()
                    .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
                unsafe {
                    self.dispatch_linear(
                        &cublas,
                        cur_rows,
                        cur_in_ptr,
                        &self.lm_head_tp,
                        d_logits_f16.as_mut_ptr(),
                    )?;
                }
            }
            unsafe {
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut raw_f16[..cur_elems]),
                    d_logits_f16.as_ptr(),
                    &self.stream,
                )?;
            }
            self.stream.synchronize()?;

            for (dst, &bits) in logits_f32[..cur_elems].iter_mut().zip(&raw_f16[..cur_elems]) {
                *dst = f16_bits_to_f32(bits);
            }

            if let Some(d_f32) = d_logits_f32 {
                unsafe {
                    self.runtime.memcpy_h2d_async(
                        d_f32.as_mut_ptr(),
                        bytemuck::cast_slice(&logits_f32[..cur_elems]),
                        &self.stream,
                    )?;
                    self.aot.softcap_logits_fp32(
                        d_f32.as_mut_ptr() as *mut f32,
                        cur_elems as i64,
                        self.meta.output_multiplier,
                        self.meta.final_logit_softcapping,
                        self.stream.raw(),
                    )?;
                    self.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut logits_f32[..cur_elems]),
                        d_f32.as_ptr(),
                        &self.stream,
                    )?;
                }
                self.stream.synchronize()?;
            } else {
                for v in &mut logits_f32[..cur_elems] {
                    *v = muse_softcap_f32(
                        *v,
                        self.meta.output_multiplier,
                        self.meta.final_logit_softcapping,
                    );
                }
            }

            for lr in 0..cur_rows {
                let r = r_start + lr;
                let s_idx = if lm_head_all_rows {
                    row_offsets
                        .iter()
                        .rposition(|&off| off <= r)
                        .unwrap_or(0)
                } else {
                    r.min(num_seqs - 1)
                };
                let slot = swa_slots[s_idx];
                let rp = plan.sequences[s_idx].sampling.repetition_penalty;
                let row = &mut logits_f32[lr * vl..(lr + 1) * vl];

                if (rp - 1.0).abs() > 1e-5 {
                    for seen_tok in self.seq_seen_tokens[slot].recent_tokens_u32() {
                        let t = seen_tok as usize;
                        if t >= vo && t < vo + vl {
                            let v = &mut row[t - vo];
                            if v.is_finite() {
                                *v = if *v > 0.0 { *v / rp } else { *v * rp };
                            }
                        }
                    }
                }
                if let Some(ref hook) = self.grammar_mask_hook {
                    if hook.slot_mask(s_idx).is_some() {
                        for (local_i, v) in row.iter_mut().enumerate() {
                            if !hook.is_token_allowed(s_idx, vo + local_i) {
                                *v = f32::NEG_INFINITY;
                            }
                        }
                    }
                }

                let mut row_max = f32::NEG_INFINITY;
                for &v in row.iter() {
                    if !v.is_nan() && v > row_max {
                        row_max = v;
                    }
                }
                h_lse_max[r] = row_max;
                if row_max.is_finite() {
                    let mut sum = 0.0f64;
                    for &v in row.iter() {
                        if v.is_finite() {
                            sum += ((v - row_max) as f64).exp();
                        }
                    }
                    h_lse_sum[r] = sum as f32;
                }

                let mut pairs: Vec<(i32, f32)> = row
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        (
                            (vo + i) as i32,
                            if v.is_nan() { f32::NEG_INFINITY } else { v },
                        )
                    })
                    .collect();
                let k = extract_k.min(pairs.len());
                if k < pairs.len() {
                    pairs.select_nth_unstable_by(k, |a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    pairs.truncate(k);
                }
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let dst = r * extract_k;
                for (j, &(id, v)) in pairs.iter().take(extract_k).enumerate() {
                    h_tk_ids[dst + j] = id;
                    h_tk_vals[dst + j] = v;
                }
            }
            r_start += cur_rows;
        }
        self.arena.restore(sc_mark);

        Ok((h_tk_ids, h_tk_vals, h_lse_max, h_lse_sum))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finalize_outputs(
        &mut self,
        plan: &StepPlan,
        swa_slots: &[usize],
        row_offsets: &[usize],
        start_positions: &[u32],
        lm_rows: usize,
        lm_head_all_rows: bool,
        use_topk_extract: bool,
        extract_k: usize,
        h_out_ids: &[i32],
        h_out_vals: &[f32],
        h_topk_ids: &[i32],
        h_topk_vals: &[f32],
        h_lse_max: &[f32],
        h_lse_sum: &[f32],
        d_dflash_aux: *const c_void,
        step_elapsed_ms: f64,
    ) -> Result<ForwardOutput> {
        let num_seqs = plan.sequences.len();
        let any_logprobs = plan.sequences.iter().any(|s| s.sampling.logprobs);
        let global_log_z = if any_logprobs && !h_lse_max.is_empty() {
            self.tp_sync
                .reduce_vocab_lse_batch(self.rank as u32, h_lse_max, h_lse_sum)
        } else {
            Vec::new()
        };

        let (row_tokens, merged_topk_ids, merged_topk_vals) = if use_topk_extract {
            let local_u32: Vec<u32> = h_topk_ids.iter().map(|&id| id.max(0) as u32).collect();
            let (m_ids, m_vals) = self.tp_sync.merge_vocab_topk_batch(
                self.rank as u32,
                &local_u32,
                h_topk_vals,
                lm_rows,
                extract_k,
            );
            let mut toks = Vec::with_capacity(lm_rows);
            for r in 0..lm_rows {
                let s_idx = if lm_head_all_rows {
                    row_offsets
                        .iter()
                        .rposition(|&off| off <= r)
                        .unwrap_or(0)
                } else {
                    r.min(num_seqs - 1)
                };
                let sp = &plan.sequences[s_idx].sampling;
                let max_len = m_ids.len().min(m_vals.len());
                let base = r.saturating_mul(extract_k).min(max_len);
                let end = base.saturating_add(extract_k).min(max_len);
                let is_seq_greedy =
                    sp.temperature <= 1e-5 && (sp.repetition_penalty - 1.0).abs() <= 1e-5;
                if is_seq_greedy {
                    let tok = if let Some(ref hook) = self.grammar_mask_hook {
                        m_ids[base..end]
                            .iter()
                            .zip(&m_vals[base..end])
                            .find(|(&id, &v)| {
                                v > f32::NEG_INFINITY
                                    && hook.is_token_allowed(s_idx, id as usize)
                            })
                            .map(|(&id, _)| id)
                            .unwrap_or_else(|| {
                                let fb = m_ids.get(base).copied().unwrap_or(0);
                                muse_enforce_grammar_token(hook, s_idx, fb, self.meta.vocab_size as u32)
                            })
                    } else {
                        m_ids.get(base).copied().unwrap_or(0)
                    };
                    toks.push(tok);
                } else {
                    let seed = sp.seed.unwrap_or(
                        plan.step_id ^ (plan.sequences[s_idx].seq_id << 16) ^ (r as u64),
                    );
                    let cands: Vec<(i32, f32)> = m_ids[base..end]
                        .iter()
                        .zip(&m_vals[base..end])
                        .map(|(&id, &v)| {
                            let eff_v = match self.grammar_mask_hook.as_ref() {
                                Some(hook) if !hook.is_token_allowed(s_idx, id as usize) => {
                                    f32::NEG_INFINITY
                                }
                                _ => v,
                            };
                            (id as i32, eff_v)
                        })
                        .collect();
                    let (tok, _) = sample_from_candidates(&cands, sp, seed);
                    toks.push(tok);
                }
            }
            (toks, m_ids, m_vals)
        } else {
            let local_u32: Vec<u32> = h_out_ids.iter().map(|&id| id.max(0) as u32).collect();
            let winners =
                self.tp_sync
                    .reduce_vocab_argmax_batch(self.rank as u32, &local_u32, h_out_vals);
            (winners, Vec::new(), Vec::new())
        };

        let mut next_token_ids = Vec::with_capacity(num_seqs);
        let mut emitted_tokens = Vec::with_capacity(num_seqs);
        let mut accepted_drafts = Vec::with_capacity(num_seqs);
        let mut committed_slot_idx = Vec::with_capacity(num_seqs);
        let mut emitted_logprobs = Vec::with_capacity(num_seqs);
        let mut bonus_tokens = Vec::with_capacity(num_seqs);
        let mut next_positions = Vec::with_capacity(num_seqs);
        let mut committed_counts = Vec::with_capacity(num_seqs);

        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let slot = swa_slots[s_idx];
            if seq.is_prefill && !seq.is_final_prefill_chunk {
                emitted_tokens.push(Vec::new());
                accepted_drafts.push(0);
                committed_slot_idx.push(0);
                emitted_logprobs.push(Vec::new());
                bonus_tokens.push(0);
                next_positions.push(seq.context_len);
                committed_counts.push(seq.token_ids.len());
                continue;
            }
            if !seq.is_prefill && !seq.draft_tokens.is_empty() && lm_head_all_rows {
                let r0 = row_offsets[s_idx];
                let r1 = (r0 + seq.token_ids.len()).min(row_tokens.len());
                let mut seq_preds = row_tokens[r0..r1].to_vec();
                if let (Some(ref hook), Some(first)) =
                    (&self.grammar_mask_hook, seq_preds.first_mut())
                {
                    *first = muse_enforce_grammar_token(
                        hook,
                        s_idx,
                        *first,
                        self.meta.vocab_size as u32,
                    );
                }
                let (emitted, acc, bonus, commit_idx) =
                    muse_verify_draft_rows(&seq_preds, &seq.draft_tokens);
                let rb = MuseRollbackPlan::compute(
                    MuseSeqRollbackSpec {
                        seq_slot: slot as u32,
                        pre_verify_len: start_positions[s_idx],
                        verify_width: seq.token_ids.len() as u32,
                        accepted_drafts: acc as u32,
                        remaining_output_budget: None,
                        verify_row_offset: r0,
                    },
                    MUSE_PAGE_SIZE as u32,
                    self.meta.sliding_window as u32,
                    self.swa_ring_cap as u32,
                )?;
                if !rb.swa_ring.wrap_safe {
                    tracing::warn!(
                        rank = self.rank,
                        seq_id = seq.seq_id,
                        slot,
                        pre_verify_len = start_positions[s_idx],
                        verify_width = seq.token_ids.len(),
                        swa_ring_cap = self.swa_ring_cap,
                        "Muse SWA ring verify rollback exceeded wrap-safe capacity"
                    );
                }
                for &t in &emitted {
                    self.seq_seen_tokens[slot].insert(t);
                }
                if seq.sampling.logprobs && use_topk_extract {
                    let mut lps = Vec::with_capacity(emitted.len());
                    for (j, &tok) in emitted.iter().enumerate() {
                        let r = r0 + j;
                        let base = r.saturating_mul(extract_k);
                        let end = (base + extract_k)
                            .min(merged_topk_ids.len())
                            .min(merged_topk_vals.len());
                        let (ids_s, vals_s) = if base < end {
                            (&merged_topk_ids[base..end], &merged_topk_vals[base..end])
                        } else {
                            (&[][..], &[][..])
                        };
                        let lz = global_log_z.get(r).copied().unwrap_or(f32::NAN);
                        lps.push(muse_build_token_logprob_entry(
                            tok,
                            ids_s,
                            vals_s,
                            lz,
                            seq.sampling.top_logprobs as usize,
                        ));
                    }
                    emitted_logprobs.push(lps);
                } else {
                    emitted_logprobs.push(Vec::new());
                }
                next_token_ids.push(bonus);
                emitted_tokens.push(emitted);
                accepted_drafts.push(acc as u8);
                committed_slot_idx.push(commit_idx as u8);
                bonus_tokens.push(bonus);
                next_positions.push(rb.committed_len);
                committed_counts.push(rb.keep as usize);
            } else {
                let row = if lm_head_all_rows {
                    (row_offsets[s_idx] + seq.token_ids.len().saturating_sub(1))
                        .min(row_tokens.len().saturating_sub(1))
                } else {
                    s_idx.min(row_tokens.len().saturating_sub(1))
                };
                let mut tok = row_tokens[row];
                if let Some(ref hook) = self.grammar_mask_hook {
                    tok = muse_enforce_grammar_token(
                        hook,
                        s_idx,
                        tok,
                        self.meta.vocab_size as u32,
                    );
                }
                self.seq_seen_tokens[slot].insert(tok);
                if seq.sampling.logprobs && use_topk_extract {
                    let base = row.saturating_mul(extract_k);
                    let end = (base + extract_k)
                        .min(merged_topk_ids.len())
                        .min(merged_topk_vals.len());
                    let (ids_s, vals_s) = if base < end {
                        (&merged_topk_ids[base..end], &merged_topk_vals[base..end])
                    } else {
                        (&[][..], &[][..])
                    };
                    let lz = global_log_z.get(row).copied().unwrap_or(f32::NAN);
                    emitted_logprobs.push(vec![muse_build_token_logprob_entry(
                        tok,
                        ids_s,
                        vals_s,
                        lz,
                        seq.sampling.top_logprobs as usize,
                    )]);
                } else {
                    emitted_logprobs.push(Vec::new());
                }
                next_token_ids.push(tok);
                emitted_tokens.push(vec![tok]);
                accepted_drafts.push(0);
                committed_slot_idx.push(0);
                bonus_tokens.push(tok);
                if seq.is_prefill {
                    next_positions.push(seq.context_len);
                    committed_counts.push(seq.token_ids.len());
                } else {
                    next_positions.push(start_positions[s_idx].saturating_add(1));
                    committed_counts.push(1);
                }
            }
        }

        // Worker-colocated GPU DFlash-2 context ingestion, adaptive width selection (TP-synced!),
        // and next-step draft block proposal. Target forward & D2H readback are already synchronized
        // and `d_dflash_aux` lives in persistent device memory outside `self.arena`, so resetting
        // `self.arena` gives the drafter full workspace headroom.
        let mut next_drafts = vec![Vec::new(); num_seqs];
        if self.dflash2.is_some() {
            self.arena.reset();
            let swa_ring_cap = self.swa_ring_cap;
            let sliding_window = self.meta.sliding_window;
            let enable_cuda_graph = self.config.enable_cuda_graph;
            let graph_max_seqs = self.graph_io.max_seqs;
            let graph_max_tokens = self.graph_io.max_tokens;
            let rank = self.rank;
            let tp = self.tp;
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
                    "CublasHandle mutex poisoned during Muse DFlash-2 propose".to_string(),
                )
            })?;

            if let Some(ref mut drafter) = self.dflash2 {
                let mut refs = SpecRuntimeRefs {
                    config: &self.config,
                    rank: rank as u32,
                    world_size: tp as u32,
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

                let select_synced_draft_width =
                    |drafter: &mut Qwen4DFlash2GpuDrafter,
                     tp_sync: &TpSyncState,
                     group_indices: &[usize]|
                     -> usize {
                        if group_indices.is_empty() {
                            return 0;
                        }
                        let g_seq_ids: Vec<u64> = group_indices
                            .iter()
                            .map(|&i| plan.sequences[i].seq_id)
                            .collect();
                        let g_greedy = group_indices
                            .iter()
                            .all(|&i| plan.sequences[i].sampling.temperature <= 1e-5);
                        let g_sentinel = g_seq_ids.iter().any(|&id| id == 0);
                        let max_spec = drafter.num_spec_tokens();
                        let g_len = g_seq_ids.len();
                        let fits = |verify_width: usize| -> bool {
                            let swa_safe = swa_ring_cap
                                >= sliding_window.saturating_add(verify_width.saturating_sub(1));
                            let graph_safe = !enable_cuda_graph
                                || g_len > graph_max_seqs
                                || g_len.saturating_mul(verify_width) <= graph_max_tokens;
                            swa_safe && graph_safe
                        };
                        let local_width = if g_sentinel {
                            drafter
                                .adaptive_controller()
                                .allowed_drafts(g_len)
                                .fitting(max_spec, |k| fits(k + 1))
                        } else {
                            drafter
                                .adaptive_controller_mut()
                                .select_decision(&g_seq_ids, g_greedy, max_spec, fits)
                                .draft_width
                        };
                        if tp > 1 {
                            let lid = if rank == 0 { local_width as u32 } else { 0u32 };
                            let lval = if rank == 0 {
                                1.0f32
                            } else {
                                f32::NEG_INFINITY
                            };
                            tp_sync
                                .reduce_vocab_argmax_batch(rank as u32, &[lid], &[lval])
                                .first()
                                .copied()
                                .unwrap_or(local_width as u32)
                                as usize
                        } else {
                            local_width
                        }
                    };

                let any_prefill = plan.sequences.iter().any(|s| s.is_prefill);
                let all_prefill = plan.sequences.iter().all(|s| s.is_prefill);

                // 1. Feed prompt context residuals into all 5 DFlash-2 SWA KV rings.
                if any_prefill && !d_dflash_aux.is_null() {
                    if all_prefill {
                        let p_slots: Vec<u32> = swa_slots.iter().map(|&s| s as u32).collect();
                        let p_counts: Vec<u32> = plan
                            .sequences
                            .iter()
                            .map(|s| s.token_ids.len() as u32)
                            .collect();
                        drafter.on_prefill_context(
                            &mut refs,
                            &p_slots,
                            start_positions,
                            &p_counts,
                            d_dflash_aux,
                        )?;
                    } else {
                        let aux_row_bytes =
                            MUSE_DFLASH2_TARGET_LAYERS.len() * hidden_size * 2;
                        for (s_idx, seq) in plan.sequences.iter().enumerate() {
                            if seq.is_prefill {
                                let sub_aux = unsafe {
                                    (d_dflash_aux as *const u8)
                                        .add(row_offsets[s_idx] * aux_row_bytes)
                                        as *const c_void
                                };
                                drafter.on_prefill_context(
                                    &mut refs,
                                    &[swa_slots[s_idx] as u32],
                                    &[start_positions[s_idx]],
                                    &[seq.token_ids.len() as u32],
                                    sub_aux,
                                )?;
                            }
                        }
                    }
                }

                // 2. Observe decode timing/acceptance & propose next step's adaptive draft tokens.
                if !any_prefill {
                    let is_sentinel = plan.sequences.iter().any(|s| s.seq_id == 0);
                    if !is_sentinel {
                        let shared_elapsed_ms = if tp > 1 {
                            let local_ms = if rank == 0 {
                                step_elapsed_ms as f32
                            } else {
                                0.0f32
                            };
                            refs.tp_sync
                                .sum_f32_slice(rank as u32, &[local_ms])
                                .first()
                                .copied()
                                .unwrap_or(step_elapsed_ms as f32)
                                as f64
                        } else {
                            step_elapsed_ms
                        };
                        let seq_ids: Vec<u64> =
                            plan.sequences.iter().map(|s| s.seq_id).collect();
                        let decode_greedy = plan
                            .sequences
                            .iter()
                            .all(|s| s.sampling.temperature <= 1e-5);
                        let max_proposed = plan
                            .sequences
                            .iter()
                            .map(|s| s.draft_tokens.len())
                            .max()
                            .unwrap_or(0);
                        if max_proposed > 0 {
                            let proposed_per_seq: Vec<usize> =
                                plan.sequences.iter().map(|s| s.draft_tokens.len()).collect();
                            let accepted_per_seq: Vec<usize> =
                                accepted_drafts.iter().map(|&a| a as usize).collect();
                            drafter.adaptive_controller_mut().observe_spec_step(
                                &seq_ids,
                                decode_greedy,
                                max_proposed,
                                &proposed_per_seq,
                                &accepted_per_seq,
                                shared_elapsed_ms,
                            );
                        } else {
                            drafter.adaptive_controller_mut().observe_plain_step(
                                &seq_ids,
                                decode_greedy,
                                shared_elapsed_ms,
                            );
                        }
                    }
                    let all_indices: Vec<usize> = (0..num_seqs).collect();
                    let draft_width =
                        select_synced_draft_width(drafter.as_mut(), refs.tp_sync, &all_indices);
                    let d_slots: Vec<u32> = swa_slots.iter().map(|&s| s as u32).collect();
                    let proposed = drafter.propose_after_step_with_width(
                        &mut refs,
                        &d_slots,
                        &bonus_tokens,
                        &next_positions,
                        row_offsets,
                        &committed_counts,
                        d_dflash_aux,
                        draft_width,
                    )?;
                    for (i, d) in proposed.into_iter().enumerate().take(num_seqs) {
                        next_drafts[i] = d;
                    }
                } else {
                    // Separate final-prefill seqs (`d_dflash_aux = null`, already ingested by
                    // `on_prefill_context`) from co-batched decode seqs (live `d_dflash_aux`).
                    let mut pf_idx = Vec::new();
                    let mut pf_slots = Vec::new();
                    let mut pf_bonus = Vec::new();
                    let mut pf_pos = Vec::new();
                    let mut pf_offs = Vec::new();
                    let mut pf_cnts = Vec::new();

                    let mut dc_idx = Vec::new();
                    let mut dc_slots = Vec::new();
                    let mut dc_bonus = Vec::new();
                    let mut dc_pos = Vec::new();
                    let mut dc_offs = Vec::new();
                    let mut dc_cnts = Vec::new();

                    for (s_idx, seq) in plan.sequences.iter().enumerate() {
                        if seq.is_prefill {
                            if seq.is_final_prefill_chunk {
                                pf_idx.push(s_idx);
                                pf_slots.push(swa_slots[s_idx] as u32);
                                pf_bonus.push(bonus_tokens[s_idx]);
                                pf_pos.push(next_positions[s_idx]);
                                pf_offs.push(row_offsets[s_idx]);
                                pf_cnts.push(committed_counts[s_idx]);
                            }
                        } else {
                            dc_idx.push(s_idx);
                            dc_slots.push(swa_slots[s_idx] as u32);
                            dc_bonus.push(bonus_tokens[s_idx]);
                            dc_pos.push(next_positions[s_idx]);
                            dc_offs.push(row_offsets[s_idx]);
                            dc_cnts.push(committed_counts[s_idx]);
                        }
                    }

                    if !pf_idx.is_empty() {
                        let pf_width =
                            select_synced_draft_width(drafter.as_mut(), refs.tp_sync, &pf_idx);
                        let proposed = drafter.propose_after_step_with_width(
                            &mut refs,
                            &pf_slots,
                            &pf_bonus,
                            &pf_pos,
                            &pf_offs,
                            &pf_cnts,
                            std::ptr::null(),
                            pf_width,
                        )?;
                        for (&s_idx, d) in pf_idx.iter().zip(proposed.into_iter()) {
                            next_drafts[s_idx] = d;
                        }
                    }
                    if !dc_idx.is_empty() {
                        let dc_width =
                            select_synced_draft_width(drafter.as_mut(), refs.tp_sync, &dc_idx);
                        let proposed = drafter.propose_after_step_with_width(
                            &mut refs,
                            &dc_slots,
                            &dc_bonus,
                            &dc_pos,
                            &dc_offs,
                            &dc_cnts,
                            d_dflash_aux,
                            dc_width,
                        )?;
                        for (&s_idx, d) in dc_idx.iter().zip(proposed.into_iter()) {
                            next_drafts[s_idx] = d;
                        }
                    }
                }
            }
        }

        Ok(ForwardOutput {
            next_token_ids,
            target_probs: Vec::new(),
            aux_hidden_layer_ids: if self.dflash2_capture_enabled {
                MUSE_DFLASH2_TARGET_LAYERS.to_vec()
            } else {
                Vec::new()
            },
            emitted_tokens,
            accepted_drafts,
            committed_slot_idx,
            next_drafts,
            emitted_logprobs,
        })
    }
}
