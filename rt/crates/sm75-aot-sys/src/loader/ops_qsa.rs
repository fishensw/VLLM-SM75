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
    pub unsafe fn dcp_direct_a2a_lse_reduce(
        &self,
        args: &Sm75DirectDcpArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_dcp_direct.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_dcp_direct_a2a_lse_reduce",
        })?;
        check_status(f(args, stream), "sm75_dcp_direct_a2a_lse_reduce")
    }

    /* ===================================================================== */
    /* 3. SM75 WMMA QSA Sparse Paged Attention + Split-K Merge               */
    /* ===================================================================== */

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid for the active CUDA context.
    pub unsafe fn qsa_paged_wmma(
        &self,
        args: &Sm75QsaPagedArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_paged.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_paged_wmma",
        })?;
        check_status(f(args, stream), "sm75_qsa_paged_wmma")
    }

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid for the active CUDA context.
    pub unsafe fn qsa_merge_splitk(
        &self,
        args: &Sm75QsaMergeSplitkArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_merge_splitk.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_merge_splitk",
        })?;
        check_status(f(args, stream), "sm75_qsa_merge_splitk")
    }

    /* ===================================================================== */
    /* 4. GDN Legacy Recurrent Forward + Lane-Pack                           */
    /* ===================================================================== */

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid.
    pub unsafe fn flash_attn_forward(
        &self,
        args: &Sm75FlashAttnArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_flash_attn.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_flash_attn_forward",
        })?;
        check_status(f(args, stream), "sm75_flash_attn_forward")
    }

    /* ===================================================================== */
    /* 8a. HyperConnection (HC_COUNT=4, HC_LOWRANK=256)                      */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_kv_quant_store(
        &self,
        k_in: *const c_void,
        v_in: *const c_void,
        slot_mapping: *const i64,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        num_tokens: i32,
        kv_heads: i32,
        head_dim: i32,
        page_size: i32,
        kv_format: i32,
        k_scale: f32,
        v_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_kv_quant_store.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_kv_quant_store",
        })?;
        check_status(
            f(
                k_in,
                v_in,
                slot_mapping,
                k_cache,
                v_cache,
                num_tokens,
                kv_heads,
                head_dim,
                page_size,
                kv_format,
                k_scale,
                v_scale,
                stream,
            ),
            "sm75_qsa_kv_quant_store",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_mqa_indexer_fp16(
        &self,
        q_idx: *const c_void,
        k_idx_cache: *const c_void,
        block_table: *const i32,
        token_to_req: *const i32,
        seq_lens: *const i32,
        scores_out: *mut f32,
        num_tokens: i32,
        idx_heads: i32,
        idx_dim: i32,
        page_size: i32,
        max_blocks_per_seq: i32,
        max_seq_len: i32,
        scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_mqa_indexer.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_mqa_indexer_fp16",
        })?;
        check_status(
            f(
                q_idx,
                k_idx_cache,
                block_table,
                token_to_req,
                seq_lens,
                scores_out,
                num_tokens,
                idx_heads,
                idx_dim,
                page_size,
                max_blocks_per_seq,
                max_seq_len,
                scale,
                stream,
            ),
            "sm75_qsa_mqa_indexer_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_persistent_topk(
        &self,
        scores_in: *const f32,
        seq_lens: *const i32,
        indices_out: *mut i32,
        num_tokens: i32,
        max_seq_len: i32,
        top_k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_persistent_topk.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_persistent_topk",
        })?;
        check_status(
            f(
                scores_in,
                seq_lens,
                indices_out,
                num_tokens,
                max_seq_len,
                top_k,
                stream,
            ),
            "sm75_qsa_persistent_topk",
        )
    }

    /* ===================================================================== */
    /* 8d. GDN Speculative Ops & DFlash2 Conv                                */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_split_qgate_fp16(
        &self,
        q_gate_in: *const c_void,
        q_out: *mut c_void,
        gate_out: *mut c_void,
        num_tokens: i64,
        num_heads: i32,
        head_dim: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_split_qgate.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_split_qgate_fp16",
        })?;
        check_status(
            f(
                q_gate_in, q_out, gate_out, num_tokens, num_heads, head_dim, stream,
            ),
            "sm75_qsa_split_qgate_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_neox_partial_rope_fp16(
        &self,
        q_inout: *mut c_void,
        k_inout: *mut c_void,
        positions: *const i32,
        num_tokens: i64,
        num_q_heads: i32,
        num_k_heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        rope_theta: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_neox_partial_rope
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_neox_partial_rope_fp16",
            })?;
        check_status(
            f(
                q_inout,
                k_inout,
                positions,
                num_tokens,
                num_q_heads,
                num_k_heads,
                head_dim,
                rotary_dim,
                rope_theta,
                stream,
            ),
            "sm75_qsa_neox_partial_rope_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_relu_sum_4heads_fp16(
        &self,
        raw_scores: *const c_void,
        vis_lens: *const i32,
        out_scores: *mut f32,
        num_rows: i32,
        kv_len: i32,
        kv_offset: i32,
        total_kv_stride: i32,
        scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_relu_sum_4heads.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_relu_sum_4heads_fp16",
        })?;
        check_status(
            f(
                raw_scores,
                vis_lens,
                out_scores,
                num_rows,
                kv_len,
                kv_offset,
                total_kv_stride,
                scale,
                stream,
            ),
            "sm75_qsa_relu_sum_4heads_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_dequant_kv_range_fp16(
        &self,
        k_cache: *const c_void,
        v_cache: *const c_void,
        block_table_row: *const i32,
        token_indices: *const i32,
        lut: *const c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        kv_start: i32,
        kv_tile: i32,
        num_blocks: i32,
        page_size: i32,
        table_width: i32,
        kv_heads: i32,
        kv_head_idx: i32,
        head_dim: i32,
        kv_format: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_dequant_kv_range.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_dequant_kv_range_fp16",
        })?;
        check_status(
            f(
                k_cache,
                v_cache,
                block_table_row,
                token_indices,
                lut,
                k_out,
                v_out,
                kv_start,
                kv_tile,
                num_blocks,
                page_size,
                table_width,
                kv_heads,
                kv_head_idx,
                head_dim,
                kv_format,
                stream,
            ),
            "sm75_qsa_dequant_kv_range_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_prefill_softmax_mask_fp16(
        &self,
        scores_in: *const c_void,
        q_positions: *const i32,
        kv_positions: *const i32,
        row_max: *mut f32,
        row_sum: *mut f32,
        p_out_f16: *mut c_void,
        o_acc_f32: *mut f32,
        q_tile: i32,
        num_heads: i32,
        kv_tile: i32,
        head_dim: i32,
        q_start_pos: i32,
        kv_start_pos: i32,
        causal: i32,
        is_first_tile: i32,
        scores_is_fp32: i32,
        softmax_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_prefill_softmax_mask
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_prefill_softmax_mask_fp16",
            })?;
        check_status(
            f(
                scores_in,
                q_positions,
                kv_positions,
                row_max,
                row_sum,
                p_out_f16,
                o_acc_f32,
                q_tile,
                num_heads,
                kv_tile,
                head_dim,
                q_start_pos,
                kv_start_pos,
                causal,
                is_first_tile,
                scores_is_fp32,
                softmax_scale,
                stream,
            ),
            "sm75_qsa_prefill_softmax_mask_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_online_softmax_update_fp32(
        &self,
        scores_f32: *const f32,
        q_positions: *const i32,
        kv_positions: *const i32,
        row_max: *mut f32,
        row_sum: *mut f32,
        p_out_f16: *mut c_void,
        o_acc_f32: *mut f32,
        q_tile: i32,
        num_heads: i32,
        kv_tile: i32,
        head_dim: i32,
        q_start_pos: i32,
        kv_start_pos: i32,
        causal: i32,
        is_first_tile: i32,
        softmax_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_online_softmax_update
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_online_softmax_update_fp32",
            })?;
        check_status(
            f(
                scores_f32,
                q_positions,
                kv_positions,
                row_max,
                row_sum,
                p_out_f16,
                o_acc_f32,
                q_tile,
                num_heads,
                kv_tile,
                head_dim,
                q_start_pos,
                kv_start_pos,
                causal,
                is_first_tile,
                softmax_scale,
                stream,
            ),
            "sm75_qsa_online_softmax_update_fp32",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_prefill_finalize_gate_fp16(
        &self,
        o_acc_f32: *const f32,
        row_max: *const f32,
        row_sum: *const f32,
        output_gate: *const c_void,
        output: *mut c_void,
        out_lse: *mut f32,
        num_rows: i32,
        head_dim: i32,
        output_scale: f32,
        return_lse: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_prefill_finalize_gate
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_prefill_finalize_gate_fp16",
            })?;
        check_status(
            f(
                o_acc_f32,
                row_max,
                row_sum,
                output_gate,
                output,
                out_lse,
                num_rows,
                head_dim,
                output_scale,
                return_lse,
                stream,
            ),
            "sm75_qsa_prefill_finalize_gate_fp16",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_dcp_localize_packed_i32(
        &self,
        src_indices: *const i32,
        dst_indices: *mut i32,
        dst_counts: *mut i32,
        stride_src_row: i64,
        stride_dst_row: i64,
        num_rows: i32,
        sel_width: i32,
        dcp_world_size: i32,
        dcp_rank: i32,
        interleave_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_dcp_localize_packed
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_dcp_localize_packed_i32",
            })?;
        check_status(
            f(
                src_indices,
                dst_indices,
                dst_counts,
                stride_src_row,
                stride_dst_row,
                num_rows,
                sel_width,
                dcp_world_size,
                dcp_rank,
                interleave_size,
                stream,
            ),
            "sm75_qsa_dcp_localize_packed_i32",
        )
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_dcp_gate_f32_to_f16(
        &self,
        merged_f32: *const f32,
        output_gate: *const c_void,
        out_f16: *mut c_void,
        total_elems: i64,
        gate_is_fp32: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_dcp_gate_f32_to_f16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_dcp_gate_f32_to_f16",
            })?;
        check_status(
            f(
                merged_f32,
                output_gate,
                out_f16,
                total_elems,
                gate_is_fp32,
                stream,
            ),
            "sm75_qsa_dcp_gate_f32_to_f16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_compress_store_fp16(
        &self,
        raw_k_in: *const c_void,
        positions: *const i64,
        rope_positions: *const i64,
        token_to_req: *const i32,
        raw_k_ring: *mut c_void,
        k_ln_weight: *const c_void,
        comp_block_table: *const i32,
        compressed_k_cache: *mut c_void,
        num_tokens: i32,
        idx_dim: i32,
        compress_ratio: i32,
        ring_cap: i32,
        page_size: i32,
        comp_table_width: i32,
        rotary_dim: i32,
        rope_theta: f32,
        rms_eps: f32,
        gemma_mode: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_compress_store.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_compress_store_fp16",
        })?;
        check_status(
            f(
                raw_k_in,
                positions,
                rope_positions,
                token_to_req,
                raw_k_ring,
                k_ln_weight,
                comp_block_table,
                compressed_k_cache,
                num_tokens,
                idx_dim,
                compress_ratio,
                ring_cap,
                page_size,
                comp_table_width,
                rotary_dim,
                rope_theta,
                rms_eps,
                gemma_mode,
                stream,
            ),
            "sm75_qsa_compress_store_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_mqa_paged_decode_fp16(
        &self,
        q_idx: *const c_void,
        compressed_k_cache: *const c_void,
        comp_block_table: *const i32,
        token_to_req: *const i32,
        visible_blocks: *const i32,
        scores_out: *mut f32,
        num_tokens: i32,
        num_reqs: i32,
        decode_query_len: i32,
        idx_heads: i32,
        idx_dim: i32,
        page_size: i32,
        comp_table_width: i32,
        max_comp_blocks: i32,
        scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_mqa_paged_decode.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_mqa_paged_decode_fp16",
        })?;
        check_status(
            f(
                q_idx,
                compressed_k_cache,
                comp_block_table,
                token_to_req,
                visible_blocks,
                scores_out,
                num_tokens,
                num_reqs,
                decode_query_len,
                idx_heads,
                idx_dim,
                page_size,
                comp_table_width,
                max_comp_blocks,
                scale,
                stream,
            ),
            "sm75_qsa_mqa_paged_decode_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_expand_block_indices(
        &self,
        block_indices: *const i32,
        query_positions: *const i64,
        visible_blocks: *const i32,
        out_indices: *mut i32,
        num_tokens: i32,
        block_topk: i32,
        block_indices_stride: i32,
        compress_ratio: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_expand_block_indices
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_expand_block_indices",
            })?;
        check_status(
            f(
                block_indices,
                query_positions,
                visible_blocks,
                out_indices,
                num_tokens,
                block_topk,
                block_indices_stride,
                compress_ratio,
                stream,
            ),
            "sm75_qsa_expand_block_indices",
        )
    }

    /* ===================================================================== */
    /* 11l. R1A-05: Fused Decode HC GEMV & Fused Gated Direct DCP            */
    /* ===================================================================== */

    /// # Safety
    /// Device pointers inside `args`, `output_gate`, `out_fp16`, and `stream` must be valid.
    pub unsafe fn dcp_direct_a2a_lse_reduce_gated_fp16(
        &self,
        args: &Sm75DirectDcpArgs,
        output_gate: *const c_void,
        out_fp16: *mut c_void,
        gate_mode: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_dcp_direct_gated_fp16.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_dcp_direct_a2a_lse_reduce_gated_fp16",
        })?;
        check_status(
            f(args, output_gate, out_fp16, gate_mode, stream),
            "sm75_dcp_direct_a2a_lse_reduce_gated_fp16",
        )
    }

    /* ===================================================================== */
    /* 11m. R1-A.3: Fast Multi-CTA QSA Top-K, Strided Row Scatter & Vocab LSE */
    /* ===================================================================== */

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_topk_fast(
        &self,
        scores_in: *const f32,
        seq_lens: *const i32,
        indices_out: *mut i32,
        workspace: *mut c_void,
        workspace_bytes: i32,
        num_tokens: i32,
        max_seq_len: i32,
        top_k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_qsa_topk_fast.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_qsa_topk_fast",
        })?;
        check_status(
            f(
                scores_in,
                seq_lens,
                indices_out,
                workspace,
                workspace_bytes,
                num_tokens,
                max_seq_len,
                top_k,
                stream,
            ),
            "sm75_qsa_topk_fast",
        )
    }

    #[inline]
    pub fn has_fa2_d256_paged_prefill(&self) -> bool {
        self.fn_fa2_d256_paged_prefill_fp16.is_some()
    }

    #[inline]
    pub fn has_qsa_union_scorer(&self) -> bool {
        self.fn_qsa_union_page_verify_m2_8.is_some() && self.fn_qsa_scorer_hmma_m16n8k8.is_some()
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fa2_d256_paged_prefill_fp16(
        &self,
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        cu_seqlens_q: *const i32,
        block_table: *const i32,
        seq_lens_kv: *const i32,
        kv_lut: *const c_void,
        gate_opt: *const c_void,
        output: *mut c_void,
        lse_opt: *mut f32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        batch_size: i32,
        num_qo_tokens: i32,
        num_qo_heads: i32,
        num_kv_heads: i32,
        page_size: i32,
        max_blocks_per_seq: i32,
        window_left: i32,
        kv_dtype: i32,
        causal: i32,
        lse_is_base_e: i32,
        output_is_fp32: i32,
        softmax_scale: f32,
        output_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_fa2_d256_paged_prefill_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_fa2_d256_paged_prefill_fp16",
            })?;
        check_status(
            f(
                q,
                k_cache,
                v_cache,
                cu_seqlens_q,
                block_table,
                seq_lens_kv,
                kv_lut,
                gate_opt,
                output,
                lse_opt,
                workspace,
                workspace_bytes,
                batch_size,
                num_qo_tokens,
                num_qo_heads,
                num_kv_heads,
                page_size,
                max_blocks_per_seq,
                window_left,
                kv_dtype,
                causal,
                lse_is_base_e,
                output_is_fp32,
                softmax_scale,
                output_scale,
                stream,
            ),
            "sm75_fa2_d256_paged_prefill_fp16",
        )
    }

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid for the active CUDA context.
    pub unsafe fn qsa_union_page_verify_m2_8(
        &self,
        args: &Sm75QsaPagedArgs,
        group_query_len: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_union_page_verify_m2_8
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_union_page_verify_m2_8",
            })?;
        check_status(
            f(args, group_query_len, stream),
            "sm75_qsa_union_page_verify_m2_8",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_scorer_hmma_m16n8k8(
        &self,
        q_idx: *const c_void,
        compressed_k_cache: *const c_void,
        comp_block_table: *const i32,
        token_to_req: *const i32,
        visible_blocks: *const i32,
        index_weights: *const f32,
        scores_out: *mut f32,
        num_tokens: i32,
        num_reqs: i32,
        decode_query_len: i32,
        idx_heads: i32,
        idx_dim: i32,
        page_size: i32,
        comp_table_width: i32,
        max_comp_blocks: i32,
        scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_scorer_hmma_m16n8k8
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_scorer_hmma_m16n8k8",
            })?;
        check_status(
            f(
                q_idx,
                compressed_k_cache,
                comp_block_table,
                token_to_req,
                visible_blocks,
                index_weights,
                scores_out,
                num_tokens,
                num_reqs,
                decode_query_len,
                idx_heads,
                idx_dim,
                page_size,
                comp_table_width,
                max_comp_blocks,
                scale,
                stream,
            ),
            "sm75_qsa_scorer_hmma_m16n8k8",
        )
    }

    /* ===================================================================== */
    /* 11s. v0.3.0 Wave W3 (Contract C-V030-W3): Spec/Graph P2P & MTP4       */
    /* ===================================================================== */

    #[inline]
    pub fn has_fa2_d256_paged_prefill_lse(&self) -> bool {
        self.fn_fa2_d256_paged_prefill_lse_fp16.is_some()
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fa2_d256_paged_prefill_lse_fp16(
        &self,
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        cu_seqlens_q: *const i32,
        block_table: *const i32,
        seq_lens_kv: *const i32,
        token_vis_lens_opt: *const i32,
        kv_lut: *const c_void,
        gate_opt: *const c_void,
        output: *mut c_void,
        d_out_lse_fp32: *mut f32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        batch_size: i32,
        num_qo_tokens: i32,
        num_qo_heads: i32,
        num_kv_heads: i32,
        page_size: i32,
        max_blocks_per_seq: i32,
        window_left: i32,
        kv_dtype: i32,
        causal: i32,
        output_is_fp32: i32,
        softmax_scale: f32,
        output_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_fa2_d256_paged_prefill_lse_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_fa2_d256_paged_prefill_lse_fp16",
            })?;
        check_status(
            f(
                q,
                k_cache,
                v_cache,
                cu_seqlens_q,
                block_table,
                seq_lens_kv,
                token_vis_lens_opt,
                kv_lut,
                gate_opt,
                output,
                d_out_lse_fp32,
                workspace,
                workspace_bytes,
                batch_size,
                num_qo_tokens,
                num_qo_heads,
                num_kv_heads,
                page_size,
                max_blocks_per_seq,
                window_left,
                kv_dtype,
                causal,
                output_is_fp32,
                softmax_scale,
                output_scale,
                stream,
            ),
            "sm75_fa2_d256_paged_prefill_lse_fp16",
        )
    }

    #[inline]
    pub fn has_qsa_indexer_causal(&self) -> bool {
        self.fn_qsa_indexer_causal_scores_fp16.is_some()
    }

    #[inline]
    pub fn has_fa2_d128_paged_prefill(&self) -> bool {
        self.fn_fa2_d128_paged_prefill_fp16.is_some()
    }

    #[inline]
    pub fn has_fa2_d128_decode(&self) -> bool {
        self.fn_fa2_d128_decode_fp16.is_some()
    }

    #[inline]
    pub fn has_fa2_d128(&self) -> bool {
        self.has_fa2_d128_paged_prefill() && self.has_fa2_d128_decode()
    }

    #[inline]
    pub fn has_qsa_plan_direct_bq4_dcp2(&self) -> bool {
        self.fn_qsa_plan_direct_bq4_dcp2.is_some()
    }

    #[inline]
    pub fn has_qsa_flash_bq4_g8_bn32_ptx(&self) -> bool {
        self.fn_qsa_flash_bq4_g8_bn32_ptx.is_some()
    }

    #[inline]
    pub fn has_qsa_indexer_causal_smem_fp16out(&self) -> bool {
        self.fn_qsa_indexer_causal_smem_fp16out.is_some()
    }

    #[inline]
    pub fn has_qsa_topk512_2pass_sorted(&self) -> bool {
        self.fn_qsa_topk512_2pass_sorted.is_some()
    }

    #[inline]
    pub fn has_dcp2_a2a_lse_reduce_fp16_gated(&self) -> bool {
        self.fn_dcp2_a2a_lse_reduce_fp16_gated.is_some()
    }

    #[inline]
    pub fn has_qsa_sparse_prefill_v0220(&self) -> bool {
        self.has_qsa_plan_direct_bq4_dcp2()
            && self.has_qsa_flash_bq4_g8_bn32_ptx()
            && self.has_qsa_indexer_causal_smem_fp16out()
            && self.has_qsa_topk512_2pass_sorted()
            && self.has_dcp2_a2a_lse_reduce_fp16_gated()
    }

    #[inline]
    pub fn has_dcp2_pair_p2p_lse_fp16_gated(&self) -> bool {
        self.fn_dcp2_pair_p2p_lse_fp16_gated.is_some()
    }

    #[inline]
    pub fn has_qsa_plan_bq2_union_blocks(&self) -> bool {
        self.fn_qsa_plan_bq2_union_blocks.is_some()
    }

    #[inline]
    pub fn has_qsa_flash_bq2_g8_bn32_ptx(&self) -> bool {
        self.fn_qsa_flash_bq2_g8_bn32_ptx.is_some()
    }

    #[inline]
    pub fn has_qsa_sparse_bq2_prefill(&self) -> bool {
        self.has_qsa_plan_bq2_union_blocks() && self.has_qsa_flash_bq2_g8_bn32_ptx()
    }

    /// Contract C-002: QSA causal lower-triangular indexer scorer
    /// (`compress_ratio <= 1`: `k_pos <= q_start_pos + qi`; `compress_ratio > 1`:
    /// `k_pos <= (q_start_pos + qi) / compress_ratio`, `-inf` above).
    ///
    /// # Safety
    /// All device pointers (`weights` may be null for 1.0) and `stream` must be valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_indexer_causal_scores_fp16(
        &self,
        q_idx: *const c_void,
        k_idx: *const c_void,
        weights: *const f32,
        scores_out: *mut f32,
        num_q: i32,
        num_k: i32,
        head_dim: i32,
        num_heads: i32,
        q_start_pos: i32,
        compress_ratio: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_indexer_causal_scores_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_indexer_causal_scores_fp16",
            })?;
        check_status(
            f(
                q_idx,
                k_idx,
                weights,
                scores_out,
                num_q,
                num_k,
                head_dim,
                num_heads,
                q_start_pos,
                compress_ratio,
                stream,
            ),
            "sm75_qsa_indexer_causal_scores_fp16",
        )
    }

    /// Contract C-003.1: Native SM75 `mma.sync.m16n8k8` FlashAttention-2 Prefill (`head_dim=128`).
    ///
    /// # Safety
    /// All device pointers (`q_cu_seqlens`, `lse_opt`, and `block_table` for SWA ring may be null)
    /// and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fa2_d128_paged_prefill_fp16(
        &self,
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        block_table: *const i32,
        seq_lens: *const i32,
        q_cu_seqlens: *const i32,
        out: *mut c_void,
        lse_opt: *mut f32,
        num_seqs: i32,
        max_q_len: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        page_size: i32,
        max_blocks_per_seq: i32,
        window_left: i32,
        kv_dtype: i32,
        is_swa_ring: i32,
        swa_ring_cap: i32,
        softmax_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_fa2_d128_paged_prefill_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_fa2_d128_paged_prefill_fp16",
            })?;
        check_status(
            f(
                q,
                k_cache,
                v_cache,
                block_table,
                seq_lens,
                q_cu_seqlens,
                out,
                lse_opt,
                num_seqs,
                max_q_len,
                num_q_heads,
                num_kv_heads,
                page_size,
                max_blocks_per_seq,
                window_left,
                kv_dtype,
                is_swa_ring,
                swa_ring_cap,
                softmax_scale,
                stream,
            ),
            "sm75_fa2_d128_paged_prefill_fp16",
        )
    }

    /// Contract C-003.2: Native SM75 CUDA-Graph-safe Split-KV Decode (`head_dim=128`).
    ///
    /// # Safety
    /// All device pointers (`lse_opt`, `split_scratch`, and `block_table` for SWA ring may be null)
    /// and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fa2_d128_decode_fp16(
        &self,
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        block_table: *const i32,
        seq_lens: *const i32,
        out: *mut c_void,
        lse_opt: *mut f32,
        split_scratch: *mut c_void,
        num_seqs: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        page_size: i32,
        max_blocks_per_seq: i32,
        window_left: i32,
        kv_dtype: i32,
        is_swa_ring: i32,
        swa_ring_cap: i32,
        softmax_scale: f32,
        max_splits: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_fa2_d128_decode_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_fa2_d128_decode_fp16",
            })?;
        check_status(
            f(
                q,
                k_cache,
                v_cache,
                block_table,
                seq_lens,
                out,
                lse_opt,
                split_scratch,
                num_seqs,
                num_q_heads,
                num_kv_heads,
                page_size,
                max_blocks_per_seq,
                window_left,
                kv_dtype,
                is_swa_ring,
                swa_ring_cap,
                softmax_scale,
                max_splits,
                stream,
            ),
            "sm75_fa2_d128_decode_fp16",
        )
    }

    /// Contract C-101.1: QSA BQ=4 direct union plan builder for DCP2 sparse prefill.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_plan_direct_bq4_dcp2(
        &self,
        sorted_block_indices: *const i32,
        query_positions: *const i32,
        num_queries: i32,
        top_k_blocks: i32,
        dcp_rank: i32,
        plan_blocks: *mut i32,
        plan_masks8: *mut u8,
        plan_counts: *mut i32,
        max_union_blocks: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_plan_direct_bq4_dcp2
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_plan_direct_bq4_dcp2",
            })?;
        check_status(
            f(
                sorted_block_indices,
                query_positions,
                num_queries,
                top_k_blocks,
                dcp_rank,
                plan_blocks,
                plan_masks8,
                plan_counts,
                max_union_blocks,
                stream,
            ),
            "sm75_qsa_plan_direct_bq4_dcp2",
        )
    }

    /// Contract C-101.2: QSA BQ=4 G=8 BN=32 native SM75 PTX sparse flash prefill.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_flash_bq4_g8_bn32_ptx(
        &self,
        q_fp16: *const c_void,
        k_cache_fp8: *const c_void,
        v_cache_fp8: *const c_void,
        k_scales: *const f32,
        v_scales: *const f32,
        block_table: *const i32,
        plan_blocks: *const i32,
        plan_masks8: *const u8,
        plan_counts: *const i32,
        local_o_fp16: *mut c_void,
        local_lse_f32_2: *mut f32,
        num_queries: i32,
        num_q_heads: i32,
        page_size: i32,
        max_blocks_per_seq: i32,
        max_union_blocks: i32,
        group_offset: i32,
        group_count: i32,
        softmax_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_flash_bq4_g8_bn32_ptx
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_flash_bq4_g8_bn32_ptx",
            })?;
        check_status(
            f(
                q_fp16,
                k_cache_fp8,
                v_cache_fp8,
                k_scales,
                v_scales,
                block_table,
                plan_blocks,
                plan_masks8,
                plan_counts,
                local_o_fp16,
                local_lse_f32_2,
                num_queries,
                num_q_heads,
                page_size,
                max_blocks_per_seq,
                max_union_blocks,
                group_offset,
                group_count,
                softmax_scale,
                stream,
            ),
            "sm75_qsa_flash_bq4_g8_bn32_ptx",
        )
    }

    /// Contract C-101.3: QSA causal SMEM indexer emitting order-preserving 15-bit u16 scores.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_indexer_causal_smem_fp16out(
        &self,
        q_idx_fp16: *const c_void,
        k_idx_cache: *const c_void,
        block_table: *const i32,
        head_weights_fp32: *const f32,
        scores_ord15_u16: *mut u16,
        row_start: i32,
        num_rows: i32,
        seq_start_pos: i32,
        total_vis_blocks: i32,
        page_size: i32,
        kv_dtype: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_indexer_causal_smem_fp16out
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_indexer_causal_smem_fp16out",
            })?;
        check_status(
            f(
                q_idx_fp16,
                k_idx_cache,
                block_table,
                head_weights_fp32,
                scores_ord15_u16,
                row_start,
                num_rows,
                seq_start_pos,
                total_vis_blocks,
                page_size,
                kv_dtype,
                stream,
            ),
            "sm75_qsa_indexer_causal_smem_fp16out",
        )
    }

    /// Contract C-101.4: QSA 2-pass sorted TopK-512 over ord15 u16 indexer scores.
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_topk512_2pass_sorted(
        &self,
        scores_ord15_u16: *const u16,
        vis_block_counts: *const i32,
        out_sorted_blocks: *mut i32,
        num_rows: i32,
        score_stride: i32,
        k_select: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_topk512_2pass_sorted
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_topk512_2pass_sorted",
            })?;
        check_status(
            f(
                scores_ord15_u16,
                vis_block_counts,
                out_sorted_blocks,
                num_rows,
                score_stride,
                k_select,
                stream,
            ),
            "sm75_qsa_topk512_2pass_sorted",
        )
    }

    /// Contract C-101.5: Lossless DCP2 A2A LSE reduction with fused sigmoid gate.
    ///
    /// # Safety
    /// All device/UVA pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dcp2_a2a_lse_reduce_fp16_gated(
        &self,
        peer_o_fp16: *const *mut c_void,
        peer_lse_f32_2: *const *mut f32,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
        dcp_rank: i32,
        num_queries: i32,
        num_q_heads: i32,
        head_dim: i32,
        group_offset: i32,
        group_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dcp2_a2a_lse_reduce_fp16_gated
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dcp2_a2a_lse_reduce_fp16_gated",
            })?;
        check_status(
            f(
                peer_o_fp16,
                peer_lse_f32_2,
                gate_fp16,
                out_fp16,
                dcp_rank,
                num_queries,
                num_q_heads,
                head_dim,
                group_offset,
                group_count,
                stream,
            ),
            "sm75_dcp2_a2a_lse_reduce_fp16_gated",
        )
    }

    /// Contract C-202.3: 100% lossless pairwise DCP2 P2P/CE-DMA FP16 LSE reduce + fused sigmoid gate.
    ///
    /// # Safety
    /// All device/UVA pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dcp2_pair_p2p_lse_fp16_gated(
        &self,
        local_o_fp16: *const c_void,
        local_lse_f32_2: *const f32,
        peer_o_fp16: *const c_void,
        peer_lse_f32_2: *const f32,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
        num_queries: i32,
        num_q_heads: i32,
        head_dim: i32,
        group_offset: i32,
        group_count: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dcp2_pair_p2p_lse_fp16_gated
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dcp2_pair_p2p_lse_fp16_gated",
            })?;
        check_status(
            f(
                local_o_fp16,
                local_lse_f32_2,
                peer_o_fp16,
                peer_lse_f32_2,
                gate_fp16,
                out_fp16,
                num_queries,
                num_q_heads,
                head_dim,
                group_offset,
                group_count,
                stream,
            ),
            "sm75_dcp2_pair_p2p_lse_fp16_gated",
        )
    }

    /* ===================================================================== */
    /* 15. v0.2.1 (Contract C-403): QSA Bq=2 & 2-CTA/SM FP32_EXACT NVFP4 MoE */
    /* ===================================================================== */

    /// Contract C-403.1a: QSA Bq=2 union block planner (2 consecutive queries per union plan).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_plan_bq2_union_blocks(
        &self,
        sorted_block_indices: *const i32,
        query_positions: *const i32,
        num_queries: i32,
        top_k_blocks: i32,
        dcp_rank: i32,
        plan_blocks: *mut i32,
        plan_masks8: *mut u8,
        plan_counts: *mut i32,
        max_union_blocks: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_plan_bq2_union_blocks
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_plan_bq2_union_blocks",
            })?;
        check_status(
            f(
                sorted_block_indices,
                query_positions,
                num_queries,
                top_k_blocks,
                dcp_rank,
                plan_blocks,
                plan_masks8,
                plan_counts,
                max_union_blocks,
                stream,
            ),
            "sm75_qsa_plan_bq2_union_blocks",
        )
    }

    /// Contract C-403.1b: QSA Bq=2 G=8 BN=32 native SM75 PTX sparse flash prefill (exact FP32 LSE).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_flash_bq2_g8_bn32_ptx(
        &self,
        q_fp16: *const c_void,
        k_cache_fp8: *const c_void,
        v_cache_fp8: *const c_void,
        k_scales: *const f32,
        v_scales: *const f32,
        block_table: *const i32,
        plan_blocks: *const i32,
        plan_masks8: *const u8,
        plan_counts: *const i32,
        local_o_fp16: *mut c_void,
        local_lse_f32_2: *mut f32,
        num_queries: i32,
        num_q_heads: i32,
        page_size: i32,
        max_blocks_per_seq: i32,
        max_union_blocks: i32,
        group_offset: i32,
        group_count: i32,
        softmax_scale: f32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_qsa_flash_bq2_g8_bn32_ptx
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_qsa_flash_bq2_g8_bn32_ptx",
            })?;
        check_status(
            f(
                q_fp16,
                k_cache_fp8,
                v_cache_fp8,
                k_scales,
                v_scales,
                block_table,
                plan_blocks,
                plan_masks8,
                plan_counts,
                local_o_fp16,
                local_lse_f32_2,
                num_queries,
                num_q_heads,
                page_size,
                max_blocks_per_seq,
                max_union_blocks,
                group_offset,
                group_count,
                softmax_scale,
                stream,
            ),
            "sm75_qsa_flash_bq2_g8_bn32_ptx",
        )
    }
}
