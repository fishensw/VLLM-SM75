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
    /// All pointers and `stream` must be valid device pointers.
    pub unsafe fn hc_expand_streams_fp16(
        &self,
        hidden_in: *const c_void,
        streams_out: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_expand.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_expand_streams_fp16",
        })?;
        check_status(
            f(hidden_in, streams_out, num_tokens, hidden_size, hc_count, stream),
            "sm75_hc_expand_streams_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_pre_mix_fp16(
        &self,
        streams_in: *const c_void,
        alpha_pre: *const f32,
        beta_pre: *const f32,
        branch_out: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_pre_mix.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_pre_mix_fp16",
        })?;
        check_status(
            f(
                streams_in,
                alpha_pre,
                beta_pre,
                branch_out,
                num_tokens,
                hidden_size,
                hc_count,
                stream,
            ),
            "sm75_hc_pre_mix_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_post_mix_fp16(
        &self,
        streams_in: *const c_void,
        branch_in: *const c_void,
        h_res: *const f32,
        beta_post: *const f32,
        streams_out: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_post_mix.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_post_mix_fp16",
        })?;
        check_status(
            f(
                streams_in,
                branch_in,
                h_res,
                beta_post,
                streams_out,
                num_tokens,
                hidden_size,
                hc_count,
                stream,
            ),
            "sm75_hc_post_mix_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_collapse_streams_fp16(
        &self,
        streams_in: *const c_void,
        weights: *const f32,
        hidden_out: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_collapse.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_collapse_streams_fp16",
        })?;
        check_status(
            f(
                streams_in,
                weights,
                hidden_out,
                num_tokens,
                hidden_size,
                hc_count,
                stream,
            ),
            "sm75_hc_collapse_streams_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_dynamic_gates_fp16(
        &self,
        normed_streams: *const c_void,
        phi_pre: *const c_void,
        phi_post: *const c_void,
        phi_res: *const c_void,
        bias_pre: *const f32,
        bias_post: *const f32,
        bias_res: *const f32,
        alpha_scale: f32,
        out_pre: *mut f32,
        out_post: *mut f32,
        out_res: *mut f32,
        num_tokens: i64,
        hc_count: i32,
        lowrank: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_dynamic_gates.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_dynamic_gates_fp16",
        })?;
        check_status(
            f(
                normed_streams,
                phi_pre,
                phi_post,
                phi_res,
                bias_pre,
                bias_post,
                bias_res,
                alpha_scale,
                out_pre,
                out_post,
                out_res,
                num_tokens,
                hc_count,
                lowrank,
                stream,
            ),
            "sm75_hc_dynamic_gates_fp16",
        )
    }

    /* ===================================================================== */
    /* 8b. PLE / Engram                                                      */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_engram_gate_fuse_fp16(
        &self,
        hidden: *const c_void,
        engram_embed: *const c_void,
        w_k: *const c_void,
        w_v: *const c_void,
        rms_h_weight: *const c_void,
        rms_e_weight: *const c_void,
        out_hidden: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_ple_engram_gate_fuse.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_ple_engram_gate_fuse_fp16",
        })?;
        check_status(
            f(
                hidden,
                engram_embed,
                w_k,
                w_v,
                rms_h_weight,
                rms_e_weight,
                out_hidden,
                num_tokens,
                hidden_size,
                eps,
                stream,
            ),
            "sm75_ple_engram_gate_fuse_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_dilated_conv1d_fp16(
        &self,
        x_in: *const c_void,
        conv_weight: *const c_void,
        conv_state: *mut c_void,
        state_indices: *const i32,
        y_out: *mut c_void,
        num_tokens: i32,
        channels: i32,
        kernel_size: i32,
        dilation: i32,
        is_prefill: i32,
        cu_seqlens: *const i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_ple_dilated_conv1d.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_ple_dilated_conv1d_fp16",
        })?;
        check_status(
            f(
                x_in,
                conv_weight,
                conv_state,
                state_indices,
                y_out,
                num_tokens,
                channels,
                kernel_size,
                dilation,
                is_prefill,
                cu_seqlens,
                stream,
            ),
            "sm75_ple_dilated_conv1d_fp16",
        )
    }

    /* ===================================================================== */
    /* 8c. QSA Pipeline                                                      */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn embedding_lookup_hc_fp16(
        &self,
        embed_table: *const c_void,
        token_ids: *const i32,
        out_hc_streams: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_embedding_lookup_hc
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_embedding_lookup_hc_fp16",
            })?;
        check_status(
            f(
                embed_table,
                token_ids,
                out_hc_streams,
                num_tokens,
                hidden_size,
                hc_count,
                stream,
            ),
            "sm75_embedding_lookup_hc_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_combine_norm_fp16(
        &self,
        residual: *const c_void,
        block_out: *const c_void,
        inj_logits: *const c_void,
        norm_w: *const c_void,
        out_res: *mut c_void,
        out_xn: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_combine_norm.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_combine_norm_fp16",
        })?;
        check_status(
            f(
                residual,
                block_out,
                inj_logits,
                norm_w,
                out_res,
                out_xn,
                num_tokens,
                hidden_size,
                hc_count,
                eps,
                stream,
            ),
            "sm75_hc_combine_norm_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    pub unsafe fn hc_silu_div_fp16(
        &self,
        x_in: *const c_void,
        y_out: *mut c_void,
        num_tokens: i64,
        dim: i32,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_silu_div.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_silu_div_fp16",
        })?;
        check_status(
            f(x_in, y_out, num_tokens, dim, hc_count, stream),
            "sm75_hc_silu_div_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_gate_mix_fp16(
        &self,
        xn: *const c_void,
        gate: *const c_void,
        block_out: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_gate_mix.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_gate_mix_fp16",
        })?;
        check_status(
            f(xn, gate, block_out, num_tokens, hidden_size, hc_count, stream),
            "sm75_hc_gate_mix_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_gate_fp16(
        &self,
        key: *const c_void,
        value: *const c_void,
        hidden: *const c_void,
        norm_key_w: *const c_void,
        norm_query_w: *const c_void,
        norm_conv_w: *const c_void,
        gated_out: *mut c_void,
        conv_in_out: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_ple_gate.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_ple_gate_fp16",
        })?;
        check_status(
            f(
                key,
                value,
                hidden,
                norm_key_w,
                norm_query_w,
                norm_conv_w,
                gated_out,
                conv_in_out,
                num_tokens,
                hidden_size,
                hc_count,
                eps,
                stream,
            ),
            "sm75_ple_gate_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_dilated_conv_add_fp16(
        &self,
        conv_in: *const c_void,
        conv_w: *const c_void,
        conv_state: *mut c_void,
        gated_in: *const c_void,
        hidden_inout: *mut c_void,
        state_indices: *const i32,
        cu_seqlens: *const i32,
        num_tokens: i32,
        num_seqs: i32,
        channels: i32,
        kernel_size: i32,
        dilation: i32,
        is_prefill: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_ple_dilated_conv_add
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_ple_dilated_conv_add_fp16",
            })?;
        check_status(
            f(
                conv_in,
                conv_w,
                conv_state,
                gated_in,
                hidden_inout,
                state_indices,
                cu_seqlens,
                num_tokens,
                num_seqs,
                channels,
                kernel_size,
                dilation,
                is_prefill,
                stream,
            ),
            "sm75_ple_dilated_conv_add_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vocab_parallel_embed_hc_fp16(
        &self,
        embed_table: *const c_void,
        token_ids: *const i32,
        out_hc_streams: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        hc_count: i32,
        vocab_start: i32,
        vocab_end: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_vocab_parallel_embed_hc
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_vocab_parallel_embed_hc_fp16",
            })?;
        check_status(
            f(
                embed_table,
                token_ids,
                out_hc_streams,
                num_tokens,
                hidden_size,
                hc_count,
                vocab_start,
                vocab_end,
                stream,
            ),
            "sm75_vocab_parallel_embed_hc_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_dilated_conv_spec_fp16(
        &self,
        conv_in: *const c_void,
        conv_w: *const c_void,
        conv_state: *mut c_void,
        gated_in: *const c_void,
        hidden_inout: *mut c_void,
        state_indices: *const i32,
        prev_accepted_slots: *const i32,
        cu_seqlens: *const i32,
        num_seqs: i32,
        tokens_per_seq: i32,
        channels: i32,
        kernel_size: i32,
        dilation: i32,
        state_buf_len: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_ple_dilated_conv_spec
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_ple_dilated_conv_spec_fp16",
            })?;
        check_status(
            f(
                conv_in,
                conv_w,
                conv_state,
                gated_in,
                hidden_inout,
                state_indices,
                prev_accepted_slots,
                cu_seqlens,
                num_seqs,
                tokens_per_seq,
                channels,
                kernel_size,
                dilation,
                state_buf_len,
                stream,
            ),
            "sm75_ple_dilated_conv_spec_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_down_inj_silu_gemv_fp16(
        &self,
        x_norm: *const c_void,
        w_down_inj: *const c_void,
        out_down_act: *mut c_void,
        out_next_inj: *mut c_void,
        m: i32,
        lowrank: i32,
        hc_count: i32,
        k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_down_inj_silu_gemv.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_down_inj_silu_gemv_fp16",
        })?;
        check_status(
            f(
                x_norm,
                w_down_inj,
                out_down_act,
                out_next_inj,
                m,
                lowrank,
                hc_count,
                k,
                stream,
            ),
            "sm75_hc_down_inj_silu_gemv_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_up_gate_mix_gemv_fp16(
        &self,
        down_act: *const c_void,
        w_up: *const c_void,
        x_norm: *const c_void,
        out_block_in: *mut c_void,
        m: i32,
        hidden: i32,
        hc_count: i32,
        lowrank: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_up_gate_mix_gemv.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_up_gate_mix_gemv_fp16",
        })?;
        check_status(
            f(
                down_act,
                w_up,
                x_norm,
                out_block_in,
                m,
                hidden,
                hc_count,
                lowrank,
                stream,
            ),
            "sm75_hc_up_gate_mix_gemv_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_mix_to_int8_g128(
        &self,
        streams_in_fp16: *const c_void,
        alpha_pre: *const f32,
        beta_pre: *const f32,
        norm_weight_fp16: *const c_void,
        q_out: *mut i8,
        s_out: *mut f32,
        m: i32,
        k: i32,
        hc_count: i32,
        eps: f32,
        add_unit_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_hc_mix_to_int8_g128.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_hc_mix_to_int8_g128",
        })?;
        check_status(
            f(
                streams_in_fp16,
                alpha_pre,
                beta_pre,
                norm_weight_fp16,
                q_out,
                s_out,
                m,
                k,
                hc_count,
                eps,
                add_unit_offset,
                stream,
            ),
            "sm75_hc_mix_to_int8_g128",
        )
    }

    #[inline]
    pub fn has_hc_fused_int8_kernels(&self) -> bool {
        self.fn_hc_down_inj_gemv_w8a16.is_some()
            && self.fn_hc_up_gate_mix_gemv_w8a16.is_some()
            && self.fn_hc_combine_norm_to_int8_g128.is_some()
            && self.fn_hc_silu_div_to_int8_g128.is_some()
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_down_inj_gemv_w8a16(
        &self,
        x_norm_fp16: *const c_void,
        w_down_flat: *const i8,
        w_down_scale: *const f32,
        w_inj_fp16: *const c_void,
        down_partial_fp32: *mut f32,
        out_inj_fp16: *mut c_void,
        m: i32,
        hc_hidden: i32,
        lowrank: i32,
        hc_count: i32,
        bs_is_humming_layout: i32,
        split_k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_hc_down_inj_gemv_w8a16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_hc_down_inj_gemv_w8a16",
            })?;
        check_status(
            f(
                x_norm_fp16,
                w_down_flat,
                w_down_scale,
                w_inj_fp16,
                down_partial_fp32,
                out_inj_fp16,
                m,
                hc_hidden,
                lowrank,
                hc_count,
                bs_is_humming_layout,
                split_k,
                stream,
            ),
            "sm75_hc_down_inj_gemv_w8a16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_up_gate_mix_gemv_w8a16(
        &self,
        down_partial_fp32: *const f32,
        w_up_flat: *const i8,
        w_up_scale: *const f32,
        x_norm_fp16: *const c_void,
        out_block_in_fp16: *mut c_void,
        m: i32,
        hidden_size: i32,
        lowrank: i32,
        hc_count: i32,
        bs_is_humming_layout: i32,
        split_k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_hc_up_gate_mix_gemv_w8a16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_hc_up_gate_mix_gemv_w8a16",
            })?;
        check_status(
            f(
                down_partial_fp32,
                w_up_flat,
                w_up_scale,
                x_norm_fp16,
                out_block_in_fp16,
                m,
                hidden_size,
                lowrank,
                hc_count,
                bs_is_humming_layout,
                split_k,
                stream,
            ),
            "sm75_hc_up_gate_mix_gemv_w8a16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_combine_norm_to_int8_g128(
        &self,
        residual_fp16: *const c_void,
        block_out_fp16: *const c_void,
        inj_logits_fp16: *const c_void,
        norm_weight_fp16: *const c_void,
        out_res_fp16: *mut c_void,
        x_norm_fp16_out: *mut c_void,
        q_out: *mut i8,
        s_out: *mut f32,
        m: i32,
        hidden_size: i32,
        hc_count: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_hc_combine_norm_to_int8_g128
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_hc_combine_norm_to_int8_g128",
            })?;
        check_status(
            f(
                residual_fp16,
                block_out_fp16,
                inj_logits_fp16,
                norm_weight_fp16,
                out_res_fp16,
                x_norm_fp16_out,
                q_out,
                s_out,
                m,
                hidden_size,
                hc_count,
                eps,
                stream,
            ),
            "sm75_hc_combine_norm_to_int8_g128",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_silu_div_to_int8_g128(
        &self,
        down_fp16: *const c_void,
        q_out: *mut i8,
        s_out: *mut f32,
        m: i32,
        lowrank: i32,
        hc_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_hc_silu_div_to_int8_g128
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_hc_silu_div_to_int8_g128",
            })?;
        check_status(
            f(down_fp16, q_out, s_out, m, lowrank, hc_count, stream),
            "sm75_hc_silu_div_to_int8_g128",
        )
    }

    /* ===================================================================== */
    /* 11r. v0.3.0 Wave W2 (Contract C-V030-W2): SM75 Tensor-Core Kernels    */
    /* ===================================================================== */

    #[inline]
    pub fn has_nvfp4_embedding_lookup(&self) -> bool {
        self.fn_nvfp4_embedding_lookup_fp16.is_some()
    }

    #[inline]
    pub fn has_hc_stage1_norm_int8_inj_sm75(&self) -> bool {
        self.fn_hc_stage1_norm_int8_inj_sm75.is_some()
    }

    #[inline]
    pub fn has_hc_stage2_up_imma_gate_mix_sm75(&self) -> bool {
        self.fn_hc_stage2_up_imma_gate_mix_sm75.is_some()
    }

    #[inline]
    pub fn has_hc_prefill_imma(&self) -> bool {
        self.has_hc_stage1_norm_int8_inj_sm75() && self.has_hc_stage2_up_imma_gate_mix_sm75()
    }

    /// Contract C-003.3: ModelOpt NVFP4 embedding lookup (+ optional fused unit RMSNorm).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_embedding_lookup_fp16(
        &self,
        token_ids: *const i32,
        w_packed: *const c_void,
        w_scale_fp8: *const c_void,
        w_scale2: f32,
        out_fp16: *mut c_void,
        num_tokens: i32,
        hidden_size: i32,
        apply_unit_rmsnorm: i32,
        rms_eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_nvfp4_embedding_lookup_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_nvfp4_embedding_lookup_fp16",
            })?;
        check_status(
            f(
                token_ids,
                w_packed,
                w_scale_fp8,
                w_scale2,
                out_fp16,
                num_tokens,
                hidden_size,
                apply_unit_rmsnorm,
                rms_eps,
                stream,
            ),
            "sm75_nvfp4_embedding_lookup_fp16",
        )
    }

    /// Contract C-102.1a: Fused HC Stage 1 (combine + RMSNorm + INT8-g128 + rrms + w_inj).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_stage1_norm_int8_inj_sm75(
        &self,
        hc_streams_fp16: *mut c_void,
        block_out_fp16: *const c_void,
        norm_w_fp32: *const c_void,
        w_inj_fp16: *const c_void,
        out_q_int8: *mut i8,
        out_s_fp32: *mut f32,
        out_rrms_fp32: *mut f32,
        out_inj_fp16: *mut c_void,
        rows: i32,
        hidden_dim: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_hc_stage1_norm_int8_inj_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_hc_stage1_norm_int8_inj_sm75",
            })?;
        check_status(
            f(
                hc_streams_fp16,
                block_out_fp16,
                norm_w_fp32,
                w_inj_fp16,
                out_q_int8,
                out_s_fp32,
                out_rrms_fp32,
                out_inj_fp16,
                rows,
                hidden_dim,
                eps,
                stream,
            ),
            "sm75_hc_stage1_norm_int8_inj_sm75",
        )
    }

    /// Contract C-102.1b: Fused HC Stage 2 (SM75 INT8 IMMA `m8n8k16` w_up + factored hc_gate_mix).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_stage2_up_imma_gate_mix_sm75(
        &self,
        down_q_int8: *const i8,
        down_s_fp32: *const f32,
        w_up_int8: *const i8,
        w_up_s_fp32: *const f32,
        hc_streams_fp16: *const c_void,
        rrms_fp32: *const f32,
        norm_w_fp32: *const c_void,
        inj_fp16: *const c_void,
        out_block_in_fp16: *mut c_void,
        rows: i32,
        hidden_dim: i32,
        bottleneck_dim: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_hc_stage2_up_imma_gate_mix_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_hc_stage2_up_imma_gate_mix_sm75",
            })?;
        check_status(
            f(
                down_q_int8,
                down_s_fp32,
                w_up_int8,
                w_up_s_fp32,
                hc_streams_fp16,
                rrms_fp32,
                norm_w_fp32,
                inj_fp16,
                out_block_in_fp16,
                rows,
                hidden_dim,
                bottleneck_dim,
                stream,
            ),
            "sm75_hc_stage2_up_imma_gate_mix_sm75",
        )
    }
}
