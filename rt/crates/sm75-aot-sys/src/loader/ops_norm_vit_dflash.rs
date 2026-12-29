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
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_grouped_conv_fp16(
        &self,
        x_in: *const c_void,
        weight: *const c_void,
        y_out: *mut c_void,
        batch_size: i32,
        block_size: i32,
        hidden_size: i32,
        kernel_size: i32,
        group_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_dflash2_grouped_conv.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_dflash2_grouped_conv_fp16",
        })?;
        check_status(
            f(
                x_in,
                weight,
                y_out,
                batch_size,
                block_size,
                hidden_size,
                kernel_size,
                group_size,
                stream,
            ),
            "sm75_dflash2_grouped_conv_fp16",
        )
    }

    /* ===================================================================== */
    /* 8e. Direct UVA P2P Collectives                                        */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rmsnorm_fp16(
        &self,
        x: *const c_void,
        weight: *const c_void,
        out: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        eps: f32,
        add_unit_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_rmsnorm.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_rmsnorm_fp16",
        })?;
        check_status(
            f(
                x,
                weight,
                out,
                num_tokens,
                hidden_size,
                eps,
                add_unit_offset,
                stream,
            ),
            "sm75_rmsnorm_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fused_add_rmsnorm_fp16(
        &self,
        x_inout: *mut c_void,
        residual_inout: *mut c_void,
        weight: *const c_void,
        num_tokens: i64,
        hidden_size: i32,
        eps: f32,
        add_unit_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_fused_add_rmsnorm.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_fused_add_rmsnorm_fp16",
        })?;
        check_status(
            f(
                x_inout,
                residual_inout,
                weight,
                num_tokens,
                hidden_size,
                eps,
                add_unit_offset,
                stream,
            ),
            "sm75_fused_add_rmsnorm_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qk_rmsnorm_fp16(
        &self,
        qk_inout: *mut c_void,
        weight: *const c_void,
        num_tokens: i64,
        num_heads: i32,
        head_dim: i32,
        eps: f32,
        add_unit_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qk_rmsnorm.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qk_rmsnorm_fp16",
        })?;
        check_status(
            f(
                qk_inout,
                weight,
                num_tokens,
                num_heads,
                head_dim,
                eps,
                add_unit_offset,
                stream,
            ),
            "sm75_qk_rmsnorm_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    pub unsafe fn silu_and_mul_fp16(
        &self,
        gate_up: *const c_void,
        out: *mut c_void,
        num_tokens: i64,
        inter_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_silu_and_mul.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_silu_and_mul_fp16",
        })?;
        check_status(
            f(gate_up, out, num_tokens, inter_size, stream),
            "sm75_silu_and_mul_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn interleaved_mrope_3d_fp16(
        &self,
        q_inout: *mut c_void,
        k_inout: *mut c_void,
        pos_ids_3d: *const i32,
        cos_sin_cache: *const f32,
        num_tokens: i64,
        num_q_heads: i32,
        num_k_heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        mrope_sec_t: i32,
        mrope_sec_h: i32,
        mrope_sec_w: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_interleaved_mrope_3d.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_interleaved_mrope_3d_fp16",
        })?;
        check_status(
            f(
                q_inout,
                k_inout,
                pos_ids_3d,
                cos_sin_cache,
                num_tokens,
                num_q_heads,
                num_k_heads,
                head_dim,
                rotary_dim,
                mrope_sec_t,
                mrope_sec_h,
                mrope_sec_w,
                stream,
            ),
            "sm75_interleaved_mrope_3d_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vit_pos_embed_bilinear_fp16(
        &self,
        patch_in: *const c_void,
        pos_table: *const c_void,
        grid_thw: *const i32,
        out: *mut c_void,
        num_images: i32,
        total_patches: i32,
        hidden_size: i32,
        table_grid_h: i32,
        table_grid_w: i32,
        spatial_merge_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_vit_pos_embed_bilinear
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_vit_pos_embed_bilinear_fp16",
            })?;
        check_status(
            f(
                patch_in,
                pos_table,
                grid_thw,
                out,
                num_images,
                total_patches,
                hidden_size,
                table_grid_h,
                table_grid_w,
                spatial_merge_size,
                stream,
            ),
            "sm75_vit_pos_embed_bilinear_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vit_rope_2d_fp16(
        &self,
        q_inout: *mut c_void,
        k_inout: *mut c_void,
        cos_sin_2d: *const f32,
        total_patches: i32,
        num_heads: i32,
        head_dim: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_vit_rope_2d.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_vit_rope_2d_fp16",
        })?;
        check_status(
            f(
                q_inout,
                k_inout,
                cos_sin_2d,
                total_patches,
                num_heads,
                head_dim,
                stream,
            ),
            "sm75_vit_rope_2d_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    pub unsafe fn vit_deepstack_inject_fp16(
        &self,
        hidden_inout: *mut c_void,
        visual_embeds: *const c_void,
        visual_token_indices: *const i32,
        num_visual_tokens: i32,
        hidden_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_vit_deepstack_inject.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_vit_deepstack_inject_fp16",
        })?;
        check_status(
            f(
                hidden_inout,
                visual_embeds,
                visual_token_indices,
                num_visual_tokens,
                hidden_size,
                stream,
            ),
            "sm75_vit_deepstack_inject_fp16",
        )
    }

    /// # Safety
    /// All non-null pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vit_layernorm_fp16(
        &self,
        x: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        out: *mut c_void,
        num_rows: i64,
        hidden_size: i32,
        eps: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_vit_layernorm.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_vit_layernorm_fp16",
        })?;
        check_status(
            f(x, weight, bias, out, num_rows, hidden_size, eps, stream),
            "sm75_vit_layernorm_fp16",
        )
    }

    /// # Safety
    /// All non-null pointers and `stream` must be valid device pointers.
    pub unsafe fn vit_bias_act_fp16(
        &self,
        x_inout: *mut c_void,
        bias: *const c_void,
        num_rows: i64,
        cols: i32,
        act_mode: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_vit_bias_act.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_vit_bias_act_fp16",
        })?;
        check_status(
            f(x_inout, bias, num_rows, cols, act_mode, stream),
            "sm75_vit_bias_act_fp16",
        )
    }

    /* ===================================================================== */
    /* 10. Phase 4: Full 40L Qwen4-35B-A3B / 64L Qwen3.8 Real-Weight Glue    */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn silu_and_mul_compact_fp16(
        &self,
        gate_up: *const c_void,
        out: *mut c_void,
        num_local_routes: *const u32,
        compact_cap: i32,
        inter_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_silu_and_mul_compact.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_silu_and_mul_compact_fp16",
        })?;
        check_status(
            f(
                gate_up,
                out,
                num_local_routes,
                compact_cap,
                inter_size,
                stream,
            ),
            "sm75_silu_and_mul_compact_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_dynamic_grouped_conv_fp16(
        &self,
        x_in: *const c_void,
        base: *const c_void,
        delta: *const c_void,
        y_out: *mut c_void,
        num_rows: i32,
        block_size: i32,
        hidden_size: i32,
        taps: i32,
        group_size: i32,
        output_fp32: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_dynamic_grouped_conv
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_dynamic_grouped_conv_fp16",
            })?;
        check_status(
            f(
                x_in,
                base,
                delta,
                y_out,
                num_rows,
                block_size,
                hidden_size,
                taps,
                group_size,
                output_fp32,
                stream,
            ),
            "sm75_dflash2_dynamic_grouped_conv_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_residual_rmsnorm_f32(
        &self,
        x: *const c_void,
        residual_in: *const f32,
        weight: *const c_void,
        out_f16: *mut c_void,
        residual_out: *mut f32,
        num_rows: i64,
        hidden_size: i32,
        eps: f32,
        x_is_fp32: i32,
        x_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_residual_rmsnorm_f32
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_residual_rmsnorm_f32",
            })?;
        check_status(
            f(
                x,
                residual_in,
                weight,
                out_f16,
                residual_out,
                num_rows,
                hidden_size,
                eps,
                x_is_fp32,
                x_scale,
                stream,
            ),
            "sm75_dflash2_residual_rmsnorm_f32",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_kv_ring_store_fp16(
        &self,
        k_in: *const c_void,
        v_in: *const c_void,
        ring_slots: *const i32,
        k_ring: *mut c_void,
        v_ring: *mut c_void,
        num_tokens: i32,
        kv_heads: i32,
        head_dim: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_dflash2_kv_ring_store.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_dflash2_kv_ring_store_fp16",
        })?;
        check_status(
            f(
                k_in, v_in, ring_slots, k_ring, v_ring, num_tokens, kv_heads, head_dim, stream,
            ),
            "sm75_dflash2_kv_ring_store_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_swa_attn_fp16(
        &self,
        q_block: *const c_void,
        k_block: *const c_void,
        v_block: *const c_void,
        k_ring: *const c_void,
        v_ring: *const c_void,
        seq_slots: *const i32,
        ctx_lens: *const i32,
        sink_bias: *const f32,
        out_block: *mut c_void,
        batch_size: i32,
        block_size: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        window_size: i32,
        causal: i32,
        softmax_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_dflash2_swa_attn.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_dflash2_swa_attn_fp16",
        })?;
        check_status(
            f(
                q_block,
                k_block,
                v_block,
                k_ring,
                v_ring,
                seq_slots,
                ctx_lens,
                sink_bias,
                out_block,
                batch_size,
                block_size,
                q_heads,
                kv_heads,
                head_dim,
                window_size,
                causal,
                softmax_scale,
                stream,
            ),
            "sm75_dflash2_swa_attn_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_candidate_edge_partial_f32(
        &self,
        prev_token_ids: *const i32,
        cand_ids: *const i32,
        hidden_proj: *const c_void,
        pred_codebook: *const c_void,
        succ_codebook: *const c_void,
        out_partial: *mut f32,
        num_rows: i32,
        num_preds: i32,
        top_k: i32,
        rank_local: i32,
        vocab_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_candidate_edge_partial
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_candidate_edge_partial_f32",
            })?;
        check_status(
            f(
                prev_token_ids,
                cand_ids,
                hidden_proj,
                pred_codebook,
                succ_codebook,
                out_partial,
                num_rows,
                num_preds,
                top_k,
                rank_local,
                vocab_size,
                stream,
            ),
            "sm75_dflash2_candidate_edge_partial_f32",
        )
    }

    /* ===================================================================== */
    /* 11k. R1A-02/03: QSA Compress4 Store, Single-Kernel Paged Decode & Expand */
    /* ===================================================================== */

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn copy_strided_rows_fp16(
        &self,
        src: *const c_void,
        dst: *mut c_void,
        num_rows: i64,
        row_elems: i32,
        dst_stride_elems: i32,
        dst_col_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_copy_strided_rows_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_copy_strided_rows_fp16",
            })?;
        check_status(
            f(
                src,
                dst,
                num_rows,
                row_elems,
                dst_stride_elems,
                dst_col_offset,
                stream,
            ),
            "sm75_copy_strided_rows_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_dynamic_grouped_conv_scaled_fp16(
        &self,
        x_in: *const c_void,
        base: *const c_void,
        delta: *const c_void,
        x_row_scales: *const f32,
        y_out: *mut c_void,
        num_rows: i32,
        block_size: i32,
        hidden_size: i32,
        taps: i32,
        group_size: i32,
        delta_row_stride: i32,
        output_fp32: i32,
        in_scale: f32,
        out_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_dynamic_grouped_conv_scaled
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_dynamic_grouped_conv_scaled_fp16",
            })?;
        check_status(
            f(
                x_in,
                base,
                delta,
                x_row_scales,
                y_out,
                num_rows,
                block_size,
                hidden_size,
                taps,
                group_size,
                delta_row_stride,
                output_fp32,
                in_scale,
                out_scale,
                stream,
            ),
            "sm75_dflash2_dynamic_grouped_conv_scaled_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_residual_rmsnorm_bf16_f32(
        &self,
        x: *const c_void,
        residual_in: *const f32,
        weight: *const c_void,
        out_f16: *mut c_void,
        residual_out: *mut f32,
        num_rows: i64,
        hidden_size: i32,
        eps: f32,
        x_is_fp32: i32,
        x_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_residual_rmsnorm_bf16_f32
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_residual_rmsnorm_bf16_f32",
            })?;
        check_status(
            f(
                x,
                residual_in,
                weight,
                out_f16,
                residual_out,
                num_rows,
                hidden_size,
                eps,
                x_is_fp32,
                x_scale,
                stream,
            ),
            "sm75_dflash2_residual_rmsnorm_bf16_f32",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_swa_attn_scaled_fp16(
        &self,
        q_block: *const c_void,
        k_block: *const c_void,
        v_block: *const c_void,
        k_ring: *const c_void,
        v_ring: *const c_void,
        seq_slots: *const i32,
        ctx_lens: *const i32,
        sink_bias: *const f32,
        out_block: *mut c_void,
        batch_size: i32,
        block_size: i32,
        q_heads: i32,
        kv_heads: i32,
        head_dim: i32,
        window_size: i32,
        causal: i32,
        softmax_scale: f32,
        out_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_swa_attn_scaled
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_swa_attn_scaled_fp16",
            })?;
        check_status(
            f(
                q_block,
                k_block,
                v_block,
                k_ring,
                v_ring,
                seq_slots,
                ctx_lens,
                sink_bias,
                out_block,
                batch_size,
                block_size,
                q_heads,
                kv_heads,
                head_dim,
                window_size,
                causal,
                softmax_scale,
                out_scale,
                stream,
            ),
            "sm75_dflash2_swa_attn_scaled_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_mlp_encode_bf16_fp16(
        &self,
        gate_up: *const c_void,
        payload_out: *mut c_void,
        scales_out: *mut f32,
        num_rows: i64,
        inter_local: i32,
        activation_gain: f32,
        payload_limit: f32,
        down_proj_l2_bound: f32,
        accumulation_limit: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_mlp_encode_bf16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_mlp_encode_bf16_fp16",
            })?;
        check_status(
            f(
                gate_up,
                payload_out,
                scales_out,
                num_rows,
                inter_local,
                activation_gain,
                payload_limit,
                down_proj_l2_bound,
                accumulation_limit,
                stream,
            ),
            "sm75_dflash2_mlp_encode_bf16_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_mlp_sync_scales_fp16(
        &self,
        payload_inout: *mut c_void,
        local_scales: *const f32,
        gathered_scales: *const f32,
        shared_scales_out: *mut f32,
        num_rows: i64,
        inter_local: i32,
        world_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_mlp_sync_scales
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_mlp_sync_scales_fp16",
            })?;
        check_status(
            f(
                payload_inout,
                local_scales,
                gathered_scales,
                shared_scales_out,
                num_rows,
                inter_local,
                world_size,
                stream,
            ),
            "sm75_dflash2_mlp_sync_scales_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dflash2_all_edges_partial_f32(
        &self,
        anchor_ids: *const i32,
        cand_ids: *const i32,
        hidden_proj: *const c_void,
        pred_codebook: *const c_void,
        succ_codebook: *const c_void,
        out_partial: *mut f32,
        batch_size: i32,
        num_steps: i32,
        top_k: i32,
        rank_local: i32,
        vocab_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dflash2_all_edges_partial
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dflash2_all_edges_partial_f32",
            })?;
        check_status(
            f(
                anchor_ids,
                cand_ids,
                hidden_proj,
                pred_codebook,
                succ_codebook,
                out_partial,
                batch_size,
                num_steps,
                top_k,
                rank_local,
                vocab_size,
                stream,
            ),
            "sm75_dflash2_all_edges_partial_f32",
        )
    }

    #[inline]
    pub fn has_fused_qknorm_rope_kv_store(&self) -> bool {
        self.fn_fused_qknorm_rope_kv_store.is_some()
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fused_qknorm_rope_kv_store(
        &self,
        q_inout: *mut c_void,
        k_in: *const c_void,
        v_in: *const c_void,
        q_norm_weight: *const c_void,
        k_norm_weight: *const c_void,
        positions: *const i32,
        slot_mapping: *const i64,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        num_tokens: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        page_size: i32,
        kv_format: i32,
        add_unit_offset: i32,
        rms_eps: f32,
        rope_theta: f32,
        k_scale: f32,
        v_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_fused_qknorm_rope_kv_store
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_fused_qknorm_rope_kv_store",
            })?;
        check_status(
            f(
                q_inout,
                k_in,
                v_in,
                q_norm_weight,
                k_norm_weight,
                positions,
                slot_mapping,
                k_cache,
                v_cache,
                num_tokens,
                num_q_heads,
                num_kv_heads,
                head_dim,
                rotary_dim,
                page_size,
                kv_format,
                add_unit_offset,
                rms_eps,
                rope_theta,
                k_scale,
                v_scale,
                stream,
            ),
            "sm75_fused_qknorm_rope_kv_store",
        )
    }

    #[inline]
    pub fn has_muse_qknorm_rope_kv_store(&self) -> bool {
        self.fn_muse_qknorm_rope_kv_store_fp16.is_some()
    }

    #[inline]
    pub fn has_muse_sigmoid_gate_mul_strided(&self) -> bool {
        self.fn_muse_sigmoid_gate_mul_strided_fp16.is_some()
    }

    #[inline]
    pub fn has_muse_postnorm_res_prenorm(&self) -> bool {
        self.fn_muse_postnorm_res_prenorm_fp16.is_some()
    }

    /// True when the full Muse-Glimmer-1.5-30B-NVFP4 native SM75 kernel suite
    /// (FA2 D=128 prefill+decode, 4-in-1 P2P PostNorm+Res+PreNorm, NVFP4 embedding,
    /// QKNorm+RoPE+KV-store, strided sigmoid gate, single-GPU PostNorm+Res+PreNorm,
    /// and FP32 logit softcap) is exported by the loaded `.so`.
    #[inline]
    pub fn has_muse_ops(&self) -> bool {
        self.has_p2p_ar_postnorm_res_prenorm()
            && self.has_fa2_d128()
            && self.has_nvfp4_embedding_lookup()
            && self.has_muse_qknorm_rope_kv_store()
            && self.has_muse_sigmoid_gate_mul_strided()
            && self.has_muse_postnorm_res_prenorm()
            && self.has_softcap_logits()
    }

    /// Contract C-003.4: Muse-Glimmer fused parameterless QK-Norm (`qk_scale_factor`) + RoPE/NoPE + KV store.
    ///
    /// # Safety
    /// All device pointers (`slot_indices` for SWA ring and `k_cache`/`v_cache` may be null if unused)
    /// and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn muse_qknorm_rope_kv_store_fp16(
        &self,
        qkv_gate_buf: *mut c_void,
        qkv_gate_stride: i32,
        positions: *const i32,
        slot_indices: *const i32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        num_tokens: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        qk_scale_factor: f32,
        rope_theta: f32,
        apply_rope: i32,
        rms_eps: f32,
        kv_dtype: i32,
        is_swa_ring: i32,
        swa_ring_cap: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_muse_qknorm_rope_kv_store_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_muse_qknorm_rope_kv_store_fp16",
            })?;
        check_status(
            f(
                qkv_gate_buf,
                qkv_gate_stride,
                positions,
                slot_indices,
                k_cache,
                v_cache,
                num_tokens,
                num_q_heads,
                num_kv_heads,
                head_dim,
                qk_scale_factor,
                rope_theta,
                apply_rope,
                rms_eps,
                kv_dtype,
                is_swa_ring,
                swa_ring_cap,
                stream,
            ),
            "sm75_muse_qknorm_rope_kv_store_fp16",
        )
    }

    /// Contract C-003.5: Muse-Glimmer strided in-place sigmoid attention gate (`attn_out *= sigmoid(gate)`).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn muse_sigmoid_gate_mul_strided_fp16(
        &self,
        attn_out: *mut c_void,
        qkv_gate_buf: *const c_void,
        rows: i32,
        cols: i32,
        gate_stride: i32,
        gate_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_muse_sigmoid_gate_mul_strided_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_muse_sigmoid_gate_mul_strided_fp16",
            })?;
        check_status(
            f(
                attn_out,
                qkv_gate_buf,
                rows,
                cols,
                gate_stride,
                gate_offset,
                stream,
            ),
            "sm75_muse_sigmoid_gate_mul_strided_fp16",
        )
    }

    /// Contract C-003.6: Muse-Glimmer single-GPU fused PostNorm + ResAdd + optional PreNorm (FP32 weights).
    ///
    /// # Safety
    /// All device pointers (optional `pre_w_fp32_or_null`/`pre_out_or_null` may be null)
    /// and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn muse_postnorm_res_prenorm_fp16(
        &self,
        proj_in: *const c_void,
        residual_inout: *mut c_void,
        post_w_fp32: *const c_void,
        pre_w_fp32_or_null: *const c_void,
        pre_out_or_null: *mut c_void,
        rows: i32,
        hidden_size: i32,
        post_eps: f32,
        pre_eps: f32,
        add_one_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_muse_postnorm_res_prenorm_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_muse_postnorm_res_prenorm_fp16",
            })?;
        check_status(
            f(
                proj_in,
                residual_inout,
                post_w_fp32,
                pre_w_fp32_or_null,
                pre_out_or_null,
                rows,
                hidden_size,
                post_eps,
                pre_eps,
                add_one_offset,
                stream,
            ),
            "sm75_muse_postnorm_res_prenorm_fp16",
        )
    }
}
