#[allow(unused_imports)]
use super::{check_status, Sm75AotLibrary};
#[allow(unused_imports)]
use crate::types::{
    Sm75DirectDcpArgs, Sm75FlashAttnArgs, Sm75GdnForwardArgs, Sm75GdnPackQkArgs,
    Sm75HummingGemmArgs, Sm75HummingInt8GemmArgs, Sm75HummingRepackArgs, Sm75P2pAllReduceArgs,
    Sm75QsaMergeSplitkArgs, Sm75QsaPagedArgs, Sm75Stream, Sm75TopkSoftmaxArgs,
    SM75_ERR_UNSUPPORTED,
};
#[allow(unused_imports)]
use libc::{c_char, c_int, c_void};
#[allow(unused_imports)]
use sm75_core::{Result, Sm75Error};

impl Sm75AotLibrary {

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid.
    pub unsafe fn p2p_allreduce_fp16_residual_rmsnorm(
        &self,
        args: &Sm75P2pAllReduceArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_p2p_allreduce.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_p2p_allreduce_fp16_residual_rmsnorm",
        })?;
        check_status(f(args, stream), "sm75_p2p_allreduce_fp16_residual_rmsnorm")
    }

    /* ===================================================================== */
    /* 8f. Common Elementwise, RoPE 3D Interleaved, Sampler                  */
    /* ===================================================================== */

    /// # Safety
    /// All pointers inside `p2p_args`, optional HC pointers, and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_allreduce_hc_combine_norm_fp16(
        &self,
        p2p_args: &Sm75P2pAllReduceArgs,
        residual: *const c_void,
        inj_logits: *const c_void,
        norm_w: *const c_void,
        out_res: *mut c_void,
        out_xn: *mut c_void,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_allreduce_hc_combine_norm
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_allreduce_hc_combine_norm_fp16",
            })?;
        check_status(
            f(
                p2p_args,
                residual,
                inj_logits,
                norm_w,
                out_res,
                out_xn,
                hc_count,
                stream,
            ),
            "sm75_p2p_allreduce_hc_combine_norm_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_allreduce_fp32(
        &self,
        local_input: *const f32,
        output: *mut f32,
        peer_buf_ptrs: *const u64,
        peer_flag_ptrs: *const u64,
        local_staging: *mut f32,
        local_flags: *mut u32,
        epoch: *mut u64,
        elems: i64,
        world_size: i32,
        rank: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_p2p_allreduce_fp32.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_p2p_allreduce_fp32",
        })?;
        check_status(
            f(
                local_input,
                output,
                peer_buf_ptrs,
                peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch,
                elems,
                world_size,
                rank,
                stream,
            ),
            "sm75_p2p_allreduce_fp32",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_allgather_fp16(
        &self,
        local_input: *const c_void,
        output: *mut c_void,
        peer_buf_ptrs: *const u64,
        peer_flag_ptrs: *const u64,
        local_staging: *mut c_void,
        local_flags: *mut u32,
        epoch: *mut u64,
        num_rows: i64,
        local_row_elems: i32,
        world_size: i32,
        rank: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_p2p_allgather_fp16.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_p2p_allgather_fp16",
        })?;
        check_status(
            f(
                local_input,
                output,
                peer_buf_ptrs,
                peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch,
                num_rows,
                local_row_elems,
                world_size,
                rank,
                stream,
            ),
            "sm75_p2p_allgather_fp16",
        )
    }

    #[inline]
    pub fn has_p2p_dma_collectives(&self) -> bool {
        self.fn_p2p_dma_allgather_fp16.is_some() && self.fn_p2p_dma_reducescatter_fp16.is_some()
    }

    /// # Safety
    /// All device pointers (`local_input`, `output`, `dev_peer_flag_ptrs`, `local_staging`,
    /// `local_flags`), host UVA table `host_peer_bufs`, and `stream` must be valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_dma_allgather_fp16(
        &self,
        local_input: *const c_void,
        output: *mut c_void,
        host_peer_bufs: *const u64,
        dev_peer_flag_ptrs: *const u64,
        local_staging: *mut c_void,
        local_flags: *mut u32,
        epoch_val: u64,
        shard_elems: i64,
        slot_stride_elems: i64,
        world_size: i32,
        rank: i32,
        pix_group_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_dma_allgather_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_dma_allgather_fp16",
            })?;
        check_status(
            f(
                local_input,
                output,
                host_peer_bufs,
                dev_peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch_val,
                shard_elems,
                slot_stride_elems,
                world_size,
                rank,
                pix_group_size,
                stream,
            ),
            "sm75_p2p_dma_allgather_fp16",
        )
    }

    /// # Safety
    /// All device pointers (`local_input`, `output`, `dev_peer_flag_ptrs`, `local_staging`,
    /// `local_flags`), host UVA table `host_peer_bufs`, and `stream` must be valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_dma_reducescatter_fp16(
        &self,
        local_input: *const c_void,
        output: *mut c_void,
        host_peer_bufs: *const u64,
        dev_peer_flag_ptrs: *const u64,
        local_staging: *mut c_void,
        local_flags: *mut u32,
        epoch_val: u64,
        shard_elems: i64,
        slot_stride_elems: i64,
        world_size: i32,
        rank: i32,
        pix_group_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_dma_reducescatter_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_dma_reducescatter_fp16",
            })?;
        check_status(
            f(
                local_input,
                output,
                host_peer_bufs,
                dev_peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch_val,
                shard_elems,
                slot_stride_elems,
                world_size,
                rank,
                pix_group_size,
                stream,
            ),
            "sm75_p2p_dma_reducescatter_fp16",
        )
    }

    /* ===================================================================== */
    /* 11p. R1-B (Contract C-R1B): SM75 Native INT8 Group128 Humming & GEMV  */
    /* ===================================================================== */

    /// True when all 3 Wave W3-N1 (`spec_graph_p2p_sm75.cu`) C-ABI symbols are exported.
    #[inline]
    pub fn has_spec_graph_p2p(&self) -> bool {
        self.has_p2p_top1_reduce_fp16()
            && self.has_p2p_spec_selector_graph()
            && self.has_lm_head_int4_qpn4_certify_fp16()
    }

    #[inline]
    pub fn has_p2p_top1_reduce_fp16(&self) -> bool {
        self.fn_p2p_top1_reduce_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_spec_selector_graph(&self) -> bool {
        self.fn_p2p_spec_selector_graph.is_some()
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_top1_reduce_fp16(
        &self,
        local_best_ids: *const i32,
        local_best_vals: *const f32,
        global_best_ids: *mut i32,
        global_best_vals: *mut f32,
        peer_buf_ptrs: *const u64,
        peer_flag_ptrs: *const u64,
        local_staging: *mut c_void,
        local_flags: *mut u32,
        epoch_ptr: *mut u64,
        num_rows: i32,
        world_size: i32,
        rank: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_top1_reduce_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_top1_reduce_fp16",
            })?;
        check_status(
            f(
                local_best_ids,
                local_best_vals,
                global_best_ids,
                global_best_vals,
                peer_buf_ptrs,
                peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch_ptr,
                num_rows,
                world_size,
                rank,
                stream,
            ),
            "sm75_p2p_top1_reduce_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_spec_selector_graph(
        &self,
        anchor_ids: *const i32,
        local_topk_ids: *const i32,
        local_topk_vals: *const f32,
        hidden_proj_fp16: *const c_void,
        pred_codebook_fp16: *const c_void,
        succ_codebook_fp16: *const c_void,
        out_draft_tokens: *mut i32,
        out_cand_ids: *mut i32,
        scratch_edges_f32: *mut f32,
        peer_buf_ptrs: *const u64,
        peer_flag_ptrs: *const u64,
        local_staging: *mut c_void,
        local_flags: *mut u32,
        epoch_ptr: *mut u64,
        batch_size: i32,
        num_steps: i32,
        top_k: i32,
        eff_top_k: i32,
        rank_local: i32,
        vocab_size: i32,
        output_multiplier: f32,
        logit_softcap: f32,
        path_mode: i32,
        world_size: i32,
        rank: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_spec_selector_graph
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_spec_selector_graph",
            })?;
        check_status(
            f(
                anchor_ids,
                local_topk_ids,
                local_topk_vals,
                hidden_proj_fp16,
                pred_codebook_fp16,
                succ_codebook_fp16,
                out_draft_tokens,
                out_cand_ids,
                scratch_edges_f32,
                peer_buf_ptrs,
                peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch_ptr,
                batch_size,
                num_steps,
                top_k,
                eff_top_k,
                rank_local,
                vocab_size,
                output_multiplier,
                logit_softcap,
                path_mode,
                world_size,
                rank,
                stream,
            ),
            "sm75_p2p_spec_selector_graph",
        )
    }

    #[inline]
    pub fn has_p2p_allreduce_fp32_hier(&self) -> bool {
        self.fn_p2p_allreduce_fp32_hier.is_some()
    }

    #[inline]
    pub fn has_p2p_allgather_fp16_hier(&self) -> bool {
        self.fn_p2p_allgather_fp16_hier.is_some()
    }

    #[inline]
    pub fn has_p2p_sm_uva_canary(&self) -> bool {
        self.fn_p2p_sm_uva_canary.is_some()
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_allreduce_fp32_hier(
        &self,
        local_input: *const f32,
        output: *mut f32,
        peer_buf_ptrs: *const u64,
        peer_flag_ptrs: *const u64,
        local_staging: *mut f32,
        local_flags: *mut u32,
        epoch: *mut u64,
        elems: i64,
        world_size: i32,
        rank: i32,
        pix_group_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_allreduce_fp32_hier
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_allreduce_fp32_hier",
            })?;
        check_status(
            f(
                local_input,
                output,
                peer_buf_ptrs,
                peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch,
                elems,
                world_size,
                rank,
                pix_group_size,
                stream,
            ),
            "sm75_p2p_allreduce_fp32_hier",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_allgather_fp16_hier(
        &self,
        local_input: *const c_void,
        output: *mut c_void,
        peer_buf_ptrs: *const u64,
        peer_flag_ptrs: *const u64,
        local_staging: *mut c_void,
        local_flags: *mut u32,
        epoch: *mut u64,
        num_rows: i64,
        local_row_elems: i32,
        world_size: i32,
        rank: i32,
        pix_group_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_allgather_fp16_hier
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_allgather_fp16_hier",
            })?;
        check_status(
            f(
                local_input,
                output,
                peer_buf_ptrs,
                peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch,
                num_rows,
                local_row_elems,
                world_size,
                rank,
                pix_group_size,
                stream,
            ),
            "sm75_p2p_allgather_fp16_hier",
        )
    }

    /// # Safety
    /// `remote_dst` must point to an 8-byte aligned UVA device address on the target peer GPU.
    pub unsafe fn p2p_sm_uva_canary(
        &self,
        remote_dst: *mut u64,
        pattern: u64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_p2p_sm_uva_canary.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_p2p_sm_uva_canary",
        })?;
        check_status(f(remote_dst, pattern, stream), "sm75_p2p_sm_uva_canary")
    }

    #[inline]
    pub fn has_p2p_tp4_direct_rs_push4(&self) -> bool {
        self.fn_p2p_tp4_direct_rs_push4_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_hier_pix_node_ar(&self) -> bool {
        self.fn_p2p_hier_pix_node_ar_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_ar_postnorm_res_prenorm(&self) -> bool {
        self.fn_p2p_ar_postnorm_res_prenorm_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_push_reducescatter4_fp16(&self) -> bool {
        self.fn_p2p_push_reducescatter4_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_push_allgather4_fp16(&self) -> bool {
        self.fn_p2p_push_allgather4_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_push_sp4(&self) -> bool {
        self.has_p2p_push_reducescatter4_fp16() && self.has_p2p_push_allgather4_fp16()
    }

    #[inline]
    pub fn has_dflash_sum_peer_fp16(&self) -> bool {
        self.fn_dflash_sum_peer_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_pair_reduce_fp16(&self) -> bool {
        self.fn_p2p_pair_reduce_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_pair_copy_fp16(&self) -> bool {
        self.fn_p2p_pair_copy_fp16.is_some()
    }

    #[inline]
    pub fn has_p2p_pair_ops(&self) -> bool {
        self.has_p2p_pair_reduce_fp16() && self.has_p2p_pair_copy_fp16()
    }

    /// Contract C-001.1: 100% lossless FP16 Direct UVA balanced FP32 ReduceScatter + Push4 AllGather.
    ///
    /// # Safety
    /// `peer_ptrs` must point to `world_size` valid UVA FP16 staging buffers (host or device array);
    /// `local_buf`, `scratch_fp16`, and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_tp4_direct_rs_push4_fp16(
        &self,
        peer_ptrs: *const *mut c_void,
        local_buf: *mut c_void,
        scratch_fp16: *mut c_void,
        rank: i32,
        world_size: i32,
        num_elems: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_tp4_direct_rs_push4_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_tp4_direct_rs_push4_fp16",
            })?;
        check_status(
            f(
                peer_ptrs,
                local_buf,
                scratch_fp16,
                rank,
                world_size,
                num_elems,
                stream,
            ),
            "sm75_p2p_tp4_direct_rs_push4_fp16",
        )
    }

    /// Contract C-001.2: 100% lossless FP16 2-level PIX + 1-hop NODE hierarchical AllReduce.
    ///
    /// # Safety
    /// `peer_ptrs` must point to `world_size` valid UVA FP16 staging buffers (host array recommended
    /// for cross-RC CE-DMA; device array also supported); `local_buf`, `stage_buf`, and `stream`
    /// must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_hier_pix_node_ar_fp16(
        &self,
        peer_ptrs: *const *mut c_void,
        local_buf: *mut c_void,
        stage_buf: *mut c_void,
        rank: i32,
        world_size: i32,
        intra_group_size: i32,
        num_elems: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_hier_pix_node_ar_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_hier_pix_node_ar_fp16",
            })?;
        check_status(
            f(
                peer_ptrs,
                local_buf,
                stage_buf,
                rank,
                world_size,
                intra_group_size,
                num_elems,
                stream,
            ),
            "sm75_p2p_hier_pix_node_ar_fp16",
        )
    }

    /// Contract C-001.3: Muse-Glimmer CUDA-Graph-safe 4-in-1 fused P2P AR + PostNorm + ResAdd + optional PreNorm.
    ///
    /// # Safety
    /// All pointers (`peer_ptrs`, device tensors, optional `pre_w_fp32_or_null`/`pre_out_or_null`)
    /// and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_ar_postnorm_res_prenorm_fp16(
        &self,
        peer_ptrs: *const *mut c_void,
        partial_in: *const c_void,
        residual_inout: *mut c_void,
        post_w_fp32: *const c_void,
        pre_w_fp32_or_null: *const c_void,
        pre_out_or_null: *mut c_void,
        rank: i32,
        world_size: i32,
        rows: i32,
        hidden_size: i32,
        post_eps: f32,
        pre_eps: f32,
        add_one_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_ar_postnorm_res_prenorm_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_ar_postnorm_res_prenorm_fp16",
            })?;
        check_status(
            f(
                peer_ptrs,
                partial_in,
                residual_inout,
                post_w_fp32,
                pre_w_fp32_or_null,
                pre_out_or_null,
                rank,
                world_size,
                rows,
                hidden_size,
                post_eps,
                pre_eps,
                add_one_offset,
                stream,
            ),
            "sm75_p2p_ar_postnorm_res_prenorm_fp16",
        )
    }

    /// Contract C-102.4a: 100% lossless FP16+FP32 PIX P2P Push4 ReduceScatter.
    ///
    /// # Safety
    /// All device/UVA pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_push_reducescatter4_fp16(
        &self,
        peer_stage_ptrs: *const *mut c_void,
        local_in_fp16: *const c_void,
        local_shard_out_fp16: *mut c_void,
        peer_signal_ptrs: *const *mut u32,
        local_signal_ptr: *mut u32,
        step_seq: u32,
        rank: i32,
        world_size: i32,
        total_elems: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_push_reducescatter4_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_push_reducescatter4_fp16",
            })?;
        check_status(
            f(
                peer_stage_ptrs,
                local_in_fp16,
                local_shard_out_fp16,
                peer_signal_ptrs,
                local_signal_ptr,
                step_seq,
                rank,
                world_size,
                total_elems,
                stream,
            ),
            "sm75_p2p_push_reducescatter4_fp16",
        )
    }

    /// Contract C-102.4b: 100% lossless FP16 PIX P2P Push4 AllGather.
    ///
    /// # Safety
    /// All device/UVA pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_push_allgather4_fp16(
        &self,
        peer_out_ptrs: *const *mut c_void,
        local_shard_in_fp16: *const c_void,
        local_out_fp16: *mut c_void,
        peer_signal_ptrs: *const *mut u32,
        local_signal_ptr: *mut u32,
        step_seq: u32,
        rank: i32,
        world_size: i32,
        shard_elems: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_push_allgather4_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_push_allgather4_fp16",
            })?;
        check_status(
            f(
                peer_out_ptrs,
                local_shard_in_fp16,
                local_out_fp16,
                peer_signal_ptrs,
                local_signal_ptr,
                step_seq,
                rank,
                world_size,
                shard_elems,
                stream,
            ),
            "sm75_p2p_push_allgather4_fp16",
        )
    }

    /// Contract C-102.5: 100% lossless 16B vectorized FP16+FP32 peer sum for DFlash.
    ///
    /// # Safety
    /// All device/UVA pointers and `stream` must be valid for the active CUDA context.
    pub unsafe fn dflash_sum_peer_fp16(
        &self,
        peer_ptrs: *const *const c_void,
        out_fp16: *mut c_void,
        num_peers: i32,
        num_elems: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_dflash_sum_peer_fp16.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_dflash_sum_peer_fp16",
        })?;
        check_status(
            f(peer_ptrs, out_fp16, num_peers, num_elems, stream),
            "sm75_dflash_sum_peer_fp16",
        )
    }

    /* ===================================================================== */
    /* 14. v0.2.1-beta3 (Contracts C-201 & C-202):                           */
    /*     INT8-g128 Fused MoE & Dense Prefill, GDN 2-CTA/SM, Pair P2P/DCP2  */
    /* ===================================================================== */

    /// Contract C-202.1: 100% lossless FP16+FP32 pairwise P2P/local reduce (`local_dst += peer_src`).
    ///
    /// # Safety
    /// All device/UVA pointers and `stream` must be valid for the active CUDA context.
    pub unsafe fn p2p_pair_reduce_fp16(
        &self,
        local_dst_fp16: *mut c_void,
        peer_src_fp16: *const c_void,
        count: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_pair_reduce_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_pair_reduce_fp16",
            })?;
        check_status(
            f(local_dst_fp16, peer_src_fp16, count, stream),
            "sm75_p2p_pair_reduce_fp16",
        )
    }

    /// Contract C-202.2: 100% lossless FP16 pairwise P2P copy (`peer_dst = local_src`).
    ///
    /// # Safety
    /// All device/UVA pointers and `stream` must be valid for the active CUDA context.
    pub unsafe fn p2p_pair_copy_fp16(
        &self,
        peer_dst_fp16: *mut c_void,
        local_src_fp16: *const c_void,
        count: i64,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_p2p_pair_copy_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_p2p_pair_copy_fp16",
            })?;
        check_status(
            f(peer_dst_fp16, local_src_fp16, count, stream),
            "sm75_p2p_pair_copy_fp16",
        )
    }
}
