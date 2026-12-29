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
    /// Device pointers inside `args` and `stream` must be valid for the active CUDA context.
    pub unsafe fn topk_softmax_token_alpha(
        &self,
        args: &Sm75TopkSoftmaxArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_topk_softmax.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_topk_softmax_token_alpha",
        })?;
        check_status(f(args, stream), "sm75_topk_softmax_token_alpha")
    }

    /* ===================================================================== */
    /* 2. Direct UVA/IPC Symmetric-Memory DCP2/4 FP32 LSE All-to-All Reduce  */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    pub unsafe fn argmax_fp16(
        &self,
        logits: *const c_void,
        out_ids: *mut i32,
        batch_size: i32,
        vocab_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_argmax.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_argmax_fp16",
        })?;
        check_status(
            f(logits, out_ids, batch_size, vocab_size, stream),
            "sm75_argmax_fp16",
        )
    }

    /* ===================================================================== */
    /* 9. Vision ViT Helper Kernels                                          */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_align_ep_tokens(
        &self,
        topk_ids: *const i32,
        sorted_ids: *mut u32,
        expert_ids: *mut u32,
        num_tokens_padded: *mut u32,
        num_tokens: i32,
        top_k: i32,
        expert_start: i32,
        num_local_experts: i32,
        block_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_align_ep_tokens
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_align_ep_tokens",
            })?;
        check_status(
            f(
                topk_ids,
                sorted_ids,
                expert_ids,
                num_tokens_padded,
                num_tokens,
                top_k,
                expert_start,
                num_local_experts,
                block_size,
                stream,
            ),
            "sm75_moe_align_ep_tokens",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_scatter_add_shared_fp16(
        &self,
        moe_w2_out: *const c_void,
        topk_ids: *const i32,
        shared_out: *const c_void,
        shared_gate_logit: *const c_void,
        out_hidden: *mut c_void,
        num_tokens: i64,
        top_k: i32,
        hidden_size: i32,
        expert_start: i32,
        num_local_experts: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_scatter_add_shared
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_scatter_add_shared_fp16",
            })?;
        check_status(
            f(
                moe_w2_out,
                topk_ids,
                shared_out,
                shared_gate_logit,
                out_hidden,
                num_tokens,
                top_k,
                hidden_size,
                expert_start,
                num_local_experts,
                stream,
            ),
            "sm75_moe_scatter_add_shared_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn argmax_with_val_fp16(
        &self,
        logits: *const c_void,
        out_ids: *mut i32,
        out_vals: *mut f32,
        batch_size: i32,
        vocab_size: i32,
        vocab_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_argmax_with_val.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_argmax_with_val_fp16",
        })?;
        check_status(
            f(
                logits,
                out_ids,
                out_vals,
                batch_size,
                vocab_size,
                vocab_offset,
                stream,
            ),
            "sm75_argmax_with_val_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_align_ep_compact(
        &self,
        topk_ids: *const i32,
        topk_weights: *const f32,
        sorted_ids: *mut u32,
        expert_ids: *mut u32,
        num_tokens_padded: *mut u32,
        num_local_routes: *mut u32,
        token_compact_slots: *mut i32,
        compact_src_tokens: *mut i32,
        compact_weights: *mut f32,
        workspace: *mut u32,
        num_tokens: i32,
        top_k: i32,
        expert_start: i32,
        num_local_experts: i32,
        block_size: i32,
        compact_cap: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_moe_align_ep_compact.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_moe_align_ep_compact",
        })?;
        check_status(
            f(
                topk_ids,
                topk_weights,
                sorted_ids,
                expert_ids,
                num_tokens_padded,
                num_local_routes,
                token_compact_slots,
                compact_src_tokens,
                compact_weights,
                workspace,
                num_tokens,
                top_k,
                expert_start,
                num_local_experts,
                block_size,
                compact_cap,
                stream,
            ),
            "sm75_moe_align_ep_compact",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_gather_compact_fp16(
        &self,
        x_in: *const c_void,
        compact_src_tokens: *const i32,
        num_local_routes: *const u32,
        a_compact_out: *mut c_void,
        compact_cap: i32,
        hidden_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_moe_gather_compact.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_moe_gather_compact_fp16",
        })?;
        check_status(
            f(
                x_in,
                compact_src_tokens,
                num_local_routes,
                a_compact_out,
                compact_cap,
                hidden_size,
                stream,
            ),
            "sm75_moe_gather_compact_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_scatter_add_compact_fp16(
        &self,
        moe_w2_compact: *const c_void,
        token_compact_slots: *const i32,
        shared_out: *const c_void,
        shared_gate_logit: *const c_void,
        out_hidden: *mut c_void,
        num_tokens: i64,
        top_k: i32,
        hidden_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_scatter_add_compact
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_scatter_add_compact_fp16",
            })?;
        check_status(
            f(
                moe_w2_compact,
                token_compact_slots,
                shared_out,
                shared_gate_logit,
                out_hidden,
                num_tokens,
                top_k,
                hidden_size,
                stream,
            ),
            "sm75_moe_scatter_add_compact_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn topk_vocab_fp16(
        &self,
        logits: *const c_void,
        out_ids: *mut i32,
        out_vals: *mut f32,
        batch_size: i32,
        vocab_size: i32,
        vocab_offset: i32,
        top_k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_topk_vocab_fp16.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_topk_vocab_fp16",
        })?;
        check_status(
            f(
                logits,
                out_ids,
                out_vals,
                batch_size,
                vocab_size,
                vocab_offset,
                top_k,
                stream,
            ),
            "sm75_topk_vocab_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_rep_penalty_and_sample_fp16(
        &self,
        logits_inout: *mut c_void,
        penalty_token_ids: *const i32,
        penalty_lens: *const i32,
        rep_penalties: *const f32,
        temperatures: *const f32,
        top_ks: *const i32,
        top_ps: *const f32,
        min_ps: *const f32,
        seeds: *const u64,
        out_token_ids: *mut i32,
        out_probs: *mut f32,
        out_topk_ids: *mut i32,
        out_topk_vals: *mut f32,
        batch_size: i32,
        vocab_size: i32,
        vocab_offset: i32,
        max_penalty_len: i32,
        extract_k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_apply_rep_penalty_and_sample
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_apply_rep_penalty_and_sample_fp16",
            })?;
        check_status(
            f(
                logits_inout,
                penalty_token_ids,
                penalty_lens,
                rep_penalties,
                temperatures,
                top_ks,
                top_ps,
                min_ps,
                seeds,
                out_token_ids,
                out_probs,
                out_topk_ids,
                out_topk_vals,
                batch_size,
                vocab_size,
                vocab_offset,
                max_penalty_len,
                extract_k,
                stream,
            ),
            "sm75_apply_rep_penalty_and_sample_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vocab_row_lse_fp16(
        &self,
        logits: *const c_void,
        out_max: *mut f32,
        out_sum_exp: *mut f32,
        num_rows: i32,
        vocab_local: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_vocab_row_lse_fp16.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_vocab_row_lse_fp16",
        })?;
        check_status(
            f(logits, out_max, out_sum_exp, num_rows, vocab_local, stream),
            "sm75_vocab_row_lse_fp16",
        )
    }

    /* ===================================================================== */
    /* 11n. R1A-4B: DFlash2-7 SM75 BF16 Transport, Scaled SWA & All-Edges    */
    /* ===================================================================== */

    #[inline]
    pub fn has_skinny_moe_nvfp4(&self) -> bool {
        self.fn_nvfp4_repack_vec4.is_some()
            && self.fn_skinny_moe_nvfp4_w13_swiglu.is_some()
            && self.fn_skinny_moe_nvfp4_w2_shared_reduce.is_some()
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn skinny_moe_nvfp4_w13_swiglu(
        &self,
        a_fp16: *const c_void,
        w13_vec4: *const c_void,
        w13_scale_vec4: *const c_void,
        w13_scale2: *const f32,
        sorted_ids: *const u32,
        expert_ids: *const u32,
        num_tokens_padded: *const u32,
        compact_src_tokens: *const i32,
        out_act_fp16: *mut c_void,
        max_blocks: i32,
        block_size: i32,
        compact_cap: i32,
        num_local_experts: i32,
        inter_size: i32,
        hidden_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_skinny_moe_nvfp4_w13_swiglu
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_skinny_moe_nvfp4_w13_swiglu",
            })?;
        check_status(
            f(
                a_fp16,
                w13_vec4,
                w13_scale_vec4,
                w13_scale2,
                sorted_ids,
                expert_ids,
                num_tokens_padded,
                compact_src_tokens,
                out_act_fp16,
                max_blocks,
                block_size,
                compact_cap,
                num_local_experts,
                inter_size,
                hidden_size,
                stream,
            ),
            "sm75_skinny_moe_nvfp4_w13_swiglu",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn skinny_moe_nvfp4_w2_shared_reduce(
        &self,
        act_fp16: *const c_void,
        w2_vec4: *const c_void,
        w2_scale_vec4: *const c_void,
        w2_scale2: *const f32,
        sorted_ids: *const u32,
        expert_ids: *const u32,
        num_tokens_padded: *const u32,
        compact_src_tokens: *const i32,
        compact_weights: *const f32,
        shared_out_fp16: *const c_void,
        shared_gate_logit: *const c_void,
        out_hidden_fp16: *mut c_void,
        num_tokens: i32,
        top_k: i32,
        max_blocks: i32,
        block_size: i32,
        compact_cap: i32,
        num_local_experts: i32,
        hidden_size: i32,
        inter_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_skinny_moe_nvfp4_w2_shared_reduce
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_skinny_moe_nvfp4_w2_shared_reduce",
            })?;
        check_status(
            f(
                act_fp16,
                w2_vec4,
                w2_scale_vec4,
                w2_scale2,
                sorted_ids,
                expert_ids,
                num_tokens_padded,
                compact_src_tokens,
                compact_weights,
                shared_out_fp16,
                shared_gate_logit,
                out_hidden_fp16,
                num_tokens,
                top_k,
                max_blocks,
                block_size,
                compact_cap,
                num_local_experts,
                hidden_size,
                inter_size,
                stream,
            ),
            "sm75_skinny_moe_nvfp4_w2_shared_reduce",
        )
    }

    #[inline]
    pub fn has_lm_head_int4_qpn4_certify_fp16(&self) -> bool {
        self.fn_lm_head_int4_qpn4_certify_fp16.is_some()
    }

    /// True when all 3 Wave W3-N2 (`mtp_supergraph_sm75.cu`) C-ABI symbols are exported.
    #[inline]
    pub fn has_mtp_supergraph(&self) -> bool {
        self.has_mtp_advance_draft_step()
            && self.has_mtp_sync_compact()
            && self.has_lm_head_hot_vocab_nvfp4()
    }

    #[inline]
    pub fn has_mtp_advance_draft_step(&self) -> bool {
        self.fn_mtp_advance_draft_step.is_some()
    }

    #[inline]
    pub fn has_mtp_sync_compact(&self) -> bool {
        self.fn_mtp_sync_compact.is_some()
    }

    #[inline]
    pub fn has_lm_head_hot_vocab_nvfp4(&self) -> bool {
        self.fn_lm_head_hot_vocab_nvfp4.is_some()
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lm_head_int4_qpn4_certify_fp16(
        &self,
        a_fp16: *const c_void,
        qweight_qpn4: *const u8,
        w_scale_qpn4_fp16: *const c_void,
        certify_weight: *const c_void,
        certify_scale_opt: *const f32,
        out_best_ids: *mut i32,
        out_best_vals: *mut f32,
        out_top64_ids: *mut i32,
        out_top64_vals: *mut f32,
        out_logits_fp16_opt: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: i32,
        m: i32,
        n: i32,
        k: i32,
        vocab_offset: i32,
        certify_weight_kind: i32,
        certify_bs_is_humming_layout: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_lm_head_int4_qpn4_certify_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_lm_head_int4_qpn4_certify_fp16",
            })?;
        check_status(
            f(
                a_fp16,
                qweight_qpn4,
                w_scale_qpn4_fp16,
                certify_weight,
                certify_scale_opt,
                out_best_ids,
                out_best_vals,
                out_top64_ids,
                out_top64_vals,
                out_logits_fp16_opt,
                workspace,
                workspace_bytes,
                m,
                n,
                k,
                vocab_offset,
                certify_weight_kind,
                certify_bs_is_humming_layout,
                stream,
            ),
            "sm75_lm_head_int4_qpn4_certify_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mtp_advance_draft_step(
        &self,
        step_token_ids: *const i32,
        draft_tokens_out: *mut i32,
        cur_token_ids: *mut i32,
        cur_positions: *mut i32,
        cur_kv_lens: *mut i32,
        cur_ring_pos: *mut i32,
        cur_kv_slots: *mut i64,
        seq_slots: *const i32,
        next_hidden_in: *const c_void,
        cur_hidden_out: *mut c_void,
        batch_size: i32,
        num_spec_tokens: i32,
        step_idx: i32,
        window_tokens: i32,
        hidden_elems: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_mtp_advance_draft_step
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_mtp_advance_draft_step",
            })?;
        check_status(
            f(
                step_token_ids,
                draft_tokens_out,
                cur_token_ids,
                cur_positions,
                cur_kv_lens,
                cur_ring_pos,
                cur_kv_slots,
                seq_slots,
                next_hidden_in,
                cur_hidden_out,
                batch_size,
                num_spec_tokens,
                step_idx,
                window_tokens,
                hidden_elems,
                stream,
            ),
            "sm75_mtp_advance_draft_step",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mtp_sync_compact(
        &self,
        target_hidden: *const c_void,
        target_pred_tokens: *const i32,
        row_offsets: *const i32,
        accepted_lens: *const i32,
        seq_slots: *const i32,
        start_positions: *const i32,
        slot_kv_lens_inout: *mut i32,
        slot_ring_pos_inout: *mut i32,
        compact_hidden_out: *mut c_void,
        anchor_tokens_out: *mut i32,
        out_positions: *mut i32,
        out_kv_lens: *mut i32,
        out_ring_pos: *mut i32,
        out_kv_slots: *mut i64,
        batch_size: i32,
        total_target_rows: i32,
        max_seq_slots: i32,
        window_tokens: i32,
        hidden_elems: i32,
        max_preserved_drafts: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_mtp_sync_compact.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_mtp_sync_compact",
        })?;
        check_status(
            f(
                target_hidden,
                target_pred_tokens,
                row_offsets,
                accepted_lens,
                seq_slots,
                start_positions,
                slot_kv_lens_inout,
                slot_ring_pos_inout,
                compact_hidden_out,
                anchor_tokens_out,
                out_positions,
                out_kv_lens,
                out_ring_pos,
                out_kv_slots,
                batch_size,
                total_target_rows,
                max_seq_slots,
                window_tokens,
                hidden_elems,
                max_preserved_drafts,
                stream,
            ),
            "sm75_mtp_sync_compact",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lm_head_hot_vocab_nvfp4(
        &self,
        x_fp16: *const c_void,
        w_hot_nvfp4: *const c_void,
        w_hot_scale: *const c_void,
        w_scale2: *const f32,
        hot_to_global_ids: *const i32,
        logits_out_fp16: *mut c_void,
        out_token_ids: *mut i32,
        out_max_vals: *mut f32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        m: i32,
        hot_vocab_size: i32,
        k: i32,
        vocab_offset: i32,
        w_is_vec4: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_lm_head_hot_vocab_nvfp4
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_lm_head_hot_vocab_nvfp4",
            })?;
        check_status(
            f(
                x_fp16,
                w_hot_nvfp4,
                w_hot_scale,
                w_scale2,
                hot_to_global_ids,
                logits_out_fp16,
                out_token_ids,
                out_max_vals,
                workspace,
                workspace_bytes,
                m,
                hot_vocab_size,
                k,
                vocab_offset,
                w_is_vec4,
                stream,
            ),
            "sm75_lm_head_hot_vocab_nvfp4",
        )
    }

    /* ===================================================================== */
    /* 11t. v0.2.2 Wave M1-N1 (Contract C-V022-MT1): F02/F05/P1-01/P1-02     */
    /* ===================================================================== */

    #[inline]
    pub fn has_skinny_moe_int8_g128_w8a16(&self) -> bool {
        self.fn_skinny_moe_int8_g128_w8a16.is_some()
    }

    #[inline]
    pub fn has_moe_scatter_add_weighted_compact_fp16(&self) -> bool {
        self.fn_moe_scatter_add_weighted_compact_fp16.is_some()
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn skinny_moe_int8_g128_w8a16(
        &self,
        d_x_fp16: *const c_void,
        d_w_i8: *const c_void,
        d_w_scale: *const c_void,
        d_expert_ids: *const i32,
        d_row_scales: *const f32,
        d_out_fp16: *mut c_void,
        m_compact: i32,
        n: i32,
        k: i32,
        num_experts: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_skinny_moe_int8_g128_w8a16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_skinny_moe_int8_g128_w8a16",
            })?;
        check_status(
            f(
                d_x_fp16,
                d_w_i8,
                d_w_scale,
                d_expert_ids,
                d_row_scales,
                d_out_fp16,
                m_compact,
                n,
                k,
                num_experts,
                stream,
            ),
            "sm75_skinny_moe_int8_g128_w8a16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_scatter_add_weighted_compact_fp16(
        &self,
        d_w2_raw_fp16: *const c_void,
        d_compact_weights: *const f32,
        d_compact_token_idx: *const i32,
        d_out_fp16: *mut c_void,
        m_compact: i32,
        hidden_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_scatter_add_weighted_compact_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_scatter_add_weighted_compact_fp16",
            })?;
        check_status(
            f(
                d_w2_raw_fp16,
                d_compact_weights,
                d_compact_token_idx,
                d_out_fp16,
                m_compact,
                hidden_size,
                stream,
            ),
            "sm75_moe_scatter_add_weighted_compact_fp16",
        )
    }

    #[inline]
    pub fn has_softcap_logits(&self) -> bool {
        self.fn_softcap_logits_fp32.is_some()
    }

    #[inline]
    pub fn has_moe_prefill_fused_sm75(&self) -> bool {
        self.fn_moe_prefill_fused_sm75.is_some()
    }

    #[inline]
    pub fn has_moe_prefill_fused_int8_g128_sm75(&self) -> bool {
        self.fn_moe_prefill_fused_int8_g128_sm75.is_some()
    }

    #[inline]
    pub fn has_moe_nvfp4_gateup_bm64_fp32_2cta(&self) -> bool {
        self.fn_moe_nvfp4_gateup_bm64_fp32_2cta.is_some()
    }

    #[inline]
    pub fn has_moe_nvfp4_prefill_2cta_fp32_sm75(&self) -> bool {
        self.fn_moe_nvfp4_prefill_2cta_fp32_sm75.is_some()
    }

    /// Contract C-003.7: In-place FP32 logit multiplier + tanh softcap.
    ///
    /// # Safety
    /// `logits` and `stream` must be valid for the active CUDA context.
    pub unsafe fn softcap_logits_fp32(
        &self,
        logits: *mut f32,
        num_elems: i64,
        output_multiplier: f32,
        softcap: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_softcap_logits_fp32
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_softcap_logits_fp32",
            })?;
        check_status(
            f(logits, num_elems, output_multiplier, softcap, stream),
            "sm75_softcap_logits_fp32",
        )
    }

    /* ===================================================================== */
    /* 13. v0.2.2.0 (Contracts C-101 & C-102): QSA/GDN/HC-IMMA/MoE/P2P Push4 */
    /* ===================================================================== */

    /// Contract C-102.2: 3-stage fused SM75 prefill MoE (NVFP4 & FP8 block-128, FP32/FP16 accum).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_prefill_fused_sm75(
        &self,
        x_fp16: *const c_void,
        topk_ids: *const i32,
        topk_weights: *const f32,
        w13_packed: *const c_void,
        w13_scales: *const c_void,
        w13_gscales: *const f32,
        w2_packed: *const c_void,
        w2_scales: *const c_void,
        w2_gscales: *const f32,
        out_with_shared_fp16: *mut c_void,
        workspace: *mut c_void,
        ws_bytes: usize,
        num_tokens: i32,
        hidden_size: i32,
        inter_size: i32,
        num_experts_local: i32,
        expert_offset: i32,
        top_k: i32,
        quant_kind: i32,
        accum_mode: i32,
        down_band_n_tiles: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_prefill_fused_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_prefill_fused_sm75",
            })?;
        check_status(
            f(
                x_fp16,
                topk_ids,
                topk_weights,
                w13_packed,
                w13_scales,
                w13_gscales,
                w2_packed,
                w2_scales,
                w2_gscales,
                out_with_shared_fp16,
                workspace,
                ws_bytes,
                num_tokens,
                hidden_size,
                inter_size,
                num_experts_local,
                expert_offset,
                top_k,
                quant_kind,
                accum_mode,
                down_band_n_tiles,
                stream,
            ),
            "sm75_moe_prefill_fused_sm75",
        )
    }

    /// Contract C-201.1: 3-stage fused SM75 prefill MoE directly consuming `Int8Group128` weights.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_prefill_fused_int8_g128_sm75(
        &self,
        x_fp16: *const c_void,
        topk_ids: *const i32,
        topk_weights: *const f32,
        w13_int8: *const i8,
        w13_scales_f32: *const f32,
        w2_int8: *const i8,
        w2_scales_f32: *const f32,
        out_with_shared_fp16: *mut c_void,
        workspace: *mut c_void,
        ws_bytes: usize,
        num_tokens: i32,
        hidden_size: i32,
        inter_size: i32,
        num_experts_local: i32,
        expert_offset: i32,
        top_k: i32,
        accum_mode: i32,
        down_band_n_tiles: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_prefill_fused_int8_g128_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_prefill_fused_int8_g128_sm75",
            })?;
        check_status(
            f(
                x_fp16,
                topk_ids,
                topk_weights,
                w13_int8,
                w13_scales_f32,
                w2_int8,
                w2_scales_f32,
                out_with_shared_fp16,
                workspace,
                ws_bytes,
                num_tokens,
                hidden_size,
                inter_size,
                num_experts_local,
                expert_offset,
                top_k,
                accum_mode,
                down_band_n_tiles,
                stream,
            ),
            "sm75_moe_prefill_fused_int8_g128_sm75",
        )
    }

    /// Contract C-403.2a: Standalone 2-CTA/SM lossless FP32_EXACT NVFP4 GateUp+SwiGLU (BM=64).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_nvfp4_gateup_bm64_fp32_2cta(
        &self,
        x_fp16: *const c_void,
        w13_packed: *const c_void,
        w13_scales: *const c_void,
        w13_gscales: *const f32,
        out_act_sorted_fp16: *mut c_void,
        sorted_tasks: *const i32,
        tile_experts_64: *const i32,
        tile_starts_64: *const i32,
        tile_lens_64: *const i32,
        num_tiles_64_ptr: *const i32,
        work_counter: *mut i32,
        hidden_size: i32,
        inter_size: i32,
        top_k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_nvfp4_gateup_bm64_fp32_2cta
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_nvfp4_gateup_bm64_fp32_2cta",
            })?;
        check_status(
            f(
                x_fp16,
                w13_packed,
                w13_scales,
                w13_gscales,
                out_act_sorted_fp16,
                sorted_tasks,
                tile_experts_64,
                tile_starts_64,
                tile_lens_64,
                num_tiles_64_ptr,
                work_counter,
                hidden_size,
                inter_size,
                top_k,
                stream,
            ),
            "sm75_moe_nvfp4_gateup_bm64_fp32_2cta",
        )
    }

    /// Contract C-403.2b: Drop-in 3-stage 2-CTA/SM lossless FP32_EXACT NVFP4 prefill MoE.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_nvfp4_prefill_2cta_fp32_sm75(
        &self,
        x_fp16: *const c_void,
        topk_ids: *const i32,
        topk_weights: *const f32,
        w13_packed: *const c_void,
        w13_scales: *const c_void,
        w13_gscales: *const f32,
        w2_packed: *const c_void,
        w2_scales: *const c_void,
        w2_gscales: *const f32,
        out_with_shared_fp16: *mut c_void,
        workspace: *mut c_void,
        ws_bytes: usize,
        num_tokens: i32,
        hidden_size: i32,
        inter_size: i32,
        num_experts_local: i32,
        expert_offset: i32,
        top_k: i32,
        down_band_n_tiles: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_moe_nvfp4_prefill_2cta_fp32_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_moe_nvfp4_prefill_2cta_fp32_sm75",
            })?;
        check_status(
            f(
                x_fp16,
                topk_ids,
                topk_weights,
                w13_packed,
                w13_scales,
                w13_gscales,
                w2_packed,
                w2_scales,
                w2_gscales,
                out_with_shared_fp16,
                workspace,
                ws_bytes,
                num_tokens,
                hidden_size,
                inter_size,
                num_experts_local,
                expert_offset,
                top_k,
                down_band_n_tiles,
                stream,
            ),
            "sm75_moe_nvfp4_prefill_2cta_fp32_sm75",
        )
    }
}
