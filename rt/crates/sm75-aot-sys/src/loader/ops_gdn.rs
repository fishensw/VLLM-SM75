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
    pub unsafe fn gdn_pack_qk_fp16(
        &self,
        args: &Sm75GdnPackQkArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_pack_qk.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_gdn_pack_qk_fp16",
        })?;
        check_status(f(args, stream), "sm75_gdn_pack_qk_fp16")
    }

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid for the active CUDA context.
    pub unsafe fn gdn_forward_fp16(
        &self,
        args: &Sm75GdnForwardArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_forward.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_gdn_forward_fp16",
        })?;
        check_status(f(args, stream), "sm75_gdn_forward_fp16")
    }

    /* ===================================================================== */
    /* 5. GDN Tensor-Core Chunked Prefill                                    */
    /* ===================================================================== */

    /// # Safety
    /// All tensor pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_wu_fp16(
        &self,
        k: *const c_void,
        v: *const c_void,
        beta: *const c_void,
        g: *const c_void,
        w: *mut c_void,
        u: *mut c_void,
        cu_seqlens: *const c_void,
        chunk_indices: *const c_void,
        nt_total: c_int,
        t: c_int,
        h: c_int,
        hg: c_int,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_wu.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "gdn_wu_fp16",
        })?;
        check_status(
            f(
                k,
                v,
                beta,
                g,
                w,
                u,
                cu_seqlens,
                chunk_indices,
                nt_total,
                t,
                h,
                hg,
                stream,
            ),
            "gdn_wu_fp16",
        )
    }

    /// # Safety
    /// All tensor pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_h_fp16(
        &self,
        k: *const c_void,
        w: *const c_void,
        u: *const c_void,
        g: *const c_void,
        h0: *const c_void,
        h: *mut c_void,
        v_new: *mut c_void,
        ht: *mut c_void,
        cu_seqlens: *const c_void,
        chunk_offsets: *const c_void,
        ckpt_state: *mut c_void,
        ckpt_offsets: *const c_void,
        ckpt_is_fp16: c_int,
        n: c_int,
        t: c_int,
        h_dim: c_int,
        hg: c_int,
        v_dim: c_int,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_h.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "gdn_h_fp16",
        })?;
        check_status(
            f(
                k,
                w,
                u,
                g,
                h0,
                h,
                v_new,
                ht,
                cu_seqlens,
                chunk_offsets,
                ckpt_state,
                ckpt_offsets,
                ckpt_is_fp16,
                n,
                t,
                h_dim,
                hg,
                v_dim,
                stream,
            ),
            "gdn_h_fp16",
        )
    }

    /// # Safety
    /// All tensor pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_o_fp16(
        &self,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        h: *const c_void,
        g: *const c_void,
        o: *mut c_void,
        cu_seqlens: *const c_void,
        chunk_indices: *const c_void,
        scale: f32,
        nt_total: c_int,
        t: c_int,
        h_dim: c_int,
        hg: c_int,
        v_dim: c_int,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_o.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "gdn_o_fp16",
        })?;
        check_status(
            f(
                q,
                k,
                v,
                h,
                g,
                o,
                cu_seqlens,
                chunk_indices,
                scale,
                nt_total,
                t,
                h_dim,
                hg,
                v_dim,
                stream,
            ),
            "gdn_o_fp16",
        )
    }

    /* ===================================================================== */
    /* 6. Humming SM75 Offline AOT GEMM & GPU Weight Repack                  */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_causal_conv1d_fp16(
        &self,
        x_in: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        conv_state: *mut c_void,
        state_indices: *const i32,
        y_out: *mut c_void,
        num_tokens: i32,
        channels: i32,
        kernel_size: i32,
        silu_activation: i32,
        is_prefill: i32,
        cu_seqlens: *const i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_causal_conv1d.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_gdn_causal_conv1d_fp16",
        })?;
        check_status(
            f(
                x_in,
                weight,
                bias,
                conv_state,
                state_indices,
                y_out,
                num_tokens,
                channels,
                kernel_size,
                silu_activation,
                is_prefill,
                cu_seqlens,
                stream,
            ),
            "sm75_gdn_causal_conv1d_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_fused_sigmoid_gating(
        &self,
        a_in: *const c_void,
        b_in: *const c_void,
        a_log: *const f32,
        dt_bias: *const f32,
        g_out: *mut f32,
        beta_out: *mut f32,
        num_tokens: i64,
        v_heads: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_fused_sigmoid_gating
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_fused_sigmoid_gating",
            })?;
        check_status(
            f(
                a_in, b_in, a_log, dt_bias, g_out, beta_out, num_tokens, v_heads, stream,
            ),
            "sm75_gdn_fused_sigmoid_gating",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_state_rollback(
        &self,
        src_conv_state: *const c_void,
        dst_conv_state: *mut c_void,
        src_ssm_state: *const f32,
        dst_ssm_state: *mut f32,
        src_slots: *const i32,
        dst_slots: *const i32,
        num_seqs: i32,
        conv_elems_per_slot: i32,
        ssm_elems_per_slot: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_state_rollback.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_gdn_state_rollback",
        })?;
        check_status(
            f(
                src_conv_state,
                dst_conv_state,
                src_ssm_state,
                dst_ssm_state,
                src_slots,
                dst_slots,
                num_seqs,
                conv_elems_per_slot,
                ssm_elems_per_slot,
                stream,
            ),
            "sm75_gdn_state_rollback",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_split_l2norm_fp16(
        &self,
        conv_qkv: *const c_void,
        q_out: *mut c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        num_tokens: i64,
        q_heads: i32,
        v_heads: i32,
        head_dim: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_split_l2norm.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_gdn_split_l2norm_fp16",
        })?;
        check_status(
            f(
                conv_qkv,
                q_out,
                k_out,
                v_out,
                num_tokens,
                q_heads,
                v_heads,
                head_dim,
                eps,
                stream,
            ),
            "sm75_gdn_split_l2norm_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_rmsnorm_silu_gate_fp16(
        &self,
        o_in: *const c_void,
        z_in: *const c_void,
        norm_w: *const c_void,
        out: *mut c_void,
        num_tokens: i64,
        v_heads: i32,
        head_dim: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_rmsnorm_silu_gate
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_rmsnorm_silu_gate_fp16",
            })?;
        check_status(
            f(
                o_in, z_in, norm_w, out, num_tokens, v_heads, head_dim, eps, stream,
            ),
            "sm75_gdn_rmsnorm_silu_gate_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_rmsnorm_sigmoid_gate_fp16(
        &self,
        o_in: *const c_void,
        z_in: *const c_void,
        norm_w: *const c_void,
        out: *mut c_void,
        num_tokens: i64,
        v_heads: i32,
        head_dim: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_rmsnorm_sigmoid_gate
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_rmsnorm_sigmoid_gate_fp16",
            })?;
        check_status(
            f(
                o_in, z_in, norm_w, out, num_tokens, v_heads, head_dim, eps, stream,
            ),
            "sm75_gdn_rmsnorm_sigmoid_gate_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_chunk_local_cumsum_fp32(
        &self,
        g_in: *const f32,
        g_cumsum: *mut f32,
        cu_seqlens: *const i32,
        chunk_indices: *mut i32,
        chunk_offsets: *mut i32,
        total_tokens: i32,
        num_seqs: i32,
        num_v_heads: i32,
        nt_total: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_chunk_local_cumsum
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_chunk_local_cumsum_fp32",
            })?;
        check_status(
            f(
                g_in,
                g_cumsum,
                cu_seqlens,
                chunk_indices,
                chunk_offsets,
                total_tokens,
                num_seqs,
                num_v_heads,
                nt_total,
                stream,
            ),
            "sm75_gdn_chunk_local_cumsum_fp32",
        )
    }

    /// # Safety
    /// Device pointers inside `args`, `state_indices` (if non-null), and `stream` must be valid.
    pub unsafe fn gdn_forward_indexed_fp16(
        &self,
        args: &Sm75GdnForwardArgs,
        state_indices: *const i32,
        max_seq_tokens: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_forward_indexed.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_gdn_forward_indexed_fp16",
        })?;
        check_status(
            f(args, state_indices, max_seq_tokens, stream),
            "sm75_gdn_forward_indexed_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_spec_verify_fp16(
        &self,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        gate: *const f32,
        beta: *const f32,
        ssm_state: *mut f32,
        output: *mut c_void,
        seq_state_indices: *const i32,
        prev_accepted_slots: *const i32,
        cu_seqlens: *const i32,
        num_seqs: i32,
        tokens_per_seq: i32,
        max_spec_slots: i32,
        q_heads: i32,
        v_heads: i32,
        scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_spec_verify.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_gdn_spec_verify_fp16",
        })?;
        check_status(
            f(
                q,
                k,
                v,
                gate,
                beta,
                ssm_state,
                output,
                seq_state_indices,
                prev_accepted_slots,
                cu_seqlens,
                num_seqs,
                tokens_per_seq,
                max_spec_slots,
                q_heads,
                v_heads,
                scale,
                stream,
            ),
            "sm75_gdn_spec_verify_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_causal_conv1d_spec_fp16(
        &self,
        x_in: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        conv_state: *mut c_void,
        state_indices: *const i32,
        prev_accepted_slots: *const i32,
        cu_seqlens: *const i32,
        y_out: *mut c_void,
        num_seqs: i32,
        tokens_per_seq: i32,
        channels: i32,
        kernel_size: i32,
        state_buf_len: i32,
        silu_activation: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_causal_conv1d_spec
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_causal_conv1d_spec_fp16",
            })?;
        check_status(
            f(
                x_in,
                weight,
                bias,
                conv_state,
                state_indices,
                prev_accepted_slots,
                cu_seqlens,
                y_out,
                num_seqs,
                tokens_per_seq,
                channels,
                kernel_size,
                state_buf_len,
                silu_activation,
                stream,
            ),
            "sm75_gdn_causal_conv1d_spec_fp16",
        )
    }

    #[inline]
    pub fn has_gdn_wy_prefill(&self) -> bool {
        self.fn_gdn_wy_prep_ap_fp16.is_some() && self.fn_gdn_wy_recurrent_o_fp16.is_some()
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_wy_prep_ap_fp16(
        &self,
        q: *const c_void,
        k: *const c_void,
        beta: *const f32,
        g_in: *const f32,
        g_cumsum_out: *mut f32,
        a_bar_out: *mut c_void,
        p_out: *mut c_void,
        cu_seqlens: *const i32,
        chunk_indices: *const i32,
        total_tokens: i32,
        num_seqs: i32,
        nt_total: i32,
        h: i32,
        hg: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_gdn_wy_prep_ap_fp16.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_gdn_wy_prep_ap_fp16",
        })?;
        check_status(
            f(
                q,
                k,
                beta,
                g_in,
                g_cumsum_out,
                a_bar_out,
                p_out,
                cu_seqlens,
                chunk_indices,
                total_tokens,
                num_seqs,
                nt_total,
                h,
                hg,
                stream,
            ),
            "sm75_gdn_wy_prep_ap_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_wy_recurrent_o_fp16(
        &self,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        a_bar: *const c_void,
        p_mat: *const c_void,
        g_cumsum: *const f32,
        h_state_in: *const f32,
        out: *mut c_void,
        h_state_out: *mut f32,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        ckpt_state: *mut f32,
        ckpt_offsets: *const i32,
        state_stride_seq: i64,
        scale: f32,
        total_tokens: i32,
        num_seqs: i32,
        h: i32,
        hg: i32,
        v_dim: i32,
        bv_hint: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_wy_recurrent_o_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_wy_recurrent_o_fp16",
            })?;
        check_status(
            f(
                q,
                k,
                v,
                a_bar,
                p_mat,
                g_cumsum,
                h_state_in,
                out,
                h_state_out,
                cu_seqlens,
                state_indices,
                ckpt_state,
                ckpt_offsets,
                state_stride_seq,
                scale,
                total_tokens,
                num_seqs,
                h,
                hg,
                v_dim,
                bv_hint,
                stream,
            ),
            "sm75_gdn_wy_recurrent_o_fp16",
        )
    }

    #[inline]
    pub fn has_gdn_conv1d_split_l2norm_fp16(&self) -> bool {
        self.fn_gdn_conv1d_split_l2norm_fp16.is_some()
    }

    #[inline]
    pub fn has_gdn_wy_prep_ap_2cta_sm75(&self) -> bool {
        self.fn_gdn_wy_prep_ap_2cta_sm75.is_some()
    }

    #[inline]
    pub fn has_gdn_wy_recurrent_o_2cta_sm75(&self) -> bool {
        self.fn_gdn_wy_recurrent_o_2cta_sm75.is_some()
    }

    #[inline]
    pub fn has_gdn_wy_2cta_prefill(&self) -> bool {
        self.has_gdn_wy_prep_ap_2cta_sm75() && self.has_gdn_wy_recurrent_o_2cta_sm75()
    }

    /// Contract C-101.6: Fused GDN causal Conv1D + split Q/K/V + L2-norm.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_conv1d_split_l2norm_fp16(
        &self,
        x_qkv_fp16: *const c_void,
        conv_w_fp16: *const c_void,
        conv_b_fp16: *const c_void,
        conv_state_fp16: *mut c_void,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        out_q_fp16: *mut c_void,
        out_k_fp16: *mut c_void,
        out_v_fp16: *mut c_void,
        num_seqs: i32,
        total_tokens: i32,
        q_heads: i32,
        v_heads: i32,
        head_dim: i32,
        kernel_size: i32,
        l2_eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_conv1d_split_l2norm_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_conv1d_split_l2norm_fp16",
            })?;
        check_status(
            f(
                x_qkv_fp16,
                conv_w_fp16,
                conv_b_fp16,
                conv_state_fp16,
                cu_seqlens,
                state_indices,
                out_q_fp16,
                out_k_fp16,
                out_v_fp16,
                num_seqs,
                total_tokens,
                q_heads,
                v_heads,
                head_dim,
                kernel_size,
                l2_eps,
                stream,
            ),
            "sm75_gdn_conv1d_split_l2norm_fp16",
        )
    }

    /// Contract C-201.2a: GDN 2-CTA/SM fused WY `A_bar` & `P` preparation (`SMEM <= 28 KiB`).
    ///
    /// # Safety
    /// All device pointers (optional pointers may be null per C-ABI contract) and `stream`
    /// must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_wy_prep_ap_2cta_sm75(
        &self,
        q: *const c_void,
        k: *const c_void,
        beta: *const f32,
        g_in: *const f32,
        g_cumsum_out: *mut f32,
        a_bar_out: *mut c_void,
        p_out: *mut c_void,
        cu_seqlens: *const i32,
        chunk_indices: *const i32,
        total_tokens: i32,
        num_seqs: i32,
        nt_total: i32,
        h: i32,
        hg: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_wy_prep_ap_2cta_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_wy_prep_ap_2cta_sm75",
            })?;
        check_status(
            f(
                q,
                k,
                beta,
                g_in,
                g_cumsum_out,
                a_bar_out,
                p_out,
                cu_seqlens,
                chunk_indices,
                total_tokens,
                num_seqs,
                nt_total,
                h,
                hg,
                stream,
            ),
            "sm75_gdn_wy_prep_ap_2cta_sm75",
        )
    }

    /// Contract C-201.2b: GDN 2-CTA/SM fused WY recurrence + output (`KD=64, BV=16, SMEM <= 28 KiB`).
    ///
    /// # Safety
    /// All device pointers (optional pointers may be null per C-ABI contract) and `stream`
    /// must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_wy_recurrent_o_2cta_sm75(
        &self,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        a_bar: *const c_void,
        p_mat: *const c_void,
        g_cumsum: *const f32,
        h_state_in: *const f32,
        out: *mut c_void,
        h_state_out: *mut f32,
        cu_seqlens: *const i32,
        state_indices: *const i32,
        ckpt_state: *mut f32,
        ckpt_offsets: *const i32,
        state_stride_seq: i64,
        scale: f32,
        total_tokens: i32,
        num_seqs: i32,
        h: i32,
        hg: i32,
        v_dim: i32,
        bv_hint: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_gdn_wy_recurrent_o_2cta_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_gdn_wy_recurrent_o_2cta_sm75",
            })?;
        check_status(
            f(
                q,
                k,
                v,
                a_bar,
                p_mat,
                g_cumsum,
                h_state_in,
                out,
                h_state_out,
                cu_seqlens,
                state_indices,
                ckpt_state,
                ckpt_offsets,
                state_stride_seq,
                scale,
                total_tokens,
                num_seqs,
                h,
                hg,
                v_dim,
                bv_hint,
                stream,
            ),
            "sm75_gdn_wy_recurrent_o_2cta_sm75",
        )
    }
}
