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
    pub unsafe fn humming_gemm(
        &self,
        args: &Sm75HummingGemmArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_humming_gemm.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_humming_gemm",
        })?;
        check_status(f(args, stream), "sm75_humming_gemm")
    }

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid.
    pub unsafe fn humming_repack_weight(
        &self,
        args: &Sm75HummingRepackArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_humming_repack.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_humming_repack_weight",
        })?;
        check_status(f(args, stream), "sm75_humming_repack_weight")
    }

    pub fn humming_registered_kernel_count(&self) -> Result<i32> {
        let f = self.fn_humming_kernel_count.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_humming_registered_kernel_count",
        })?;
        Ok(unsafe { f() })
    }

    /* ===================================================================== */
    /* 7. FlashInfer / SM75 AOT Attention                                    */
    /* ===================================================================== */

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fp8_dequant_f16(
        &self,
        src_fp8: *const u8,
        scale_inv: *const c_void,
        scale_is_bf16: i32,
        dst_f16: *mut c_void,
        rows: i32,
        cols: i32,
        block_r: i32,
        block_c: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_fp8_dequant_f16.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_fp8_dequant_f16",
        })?;
        check_status(
            f(
                src_fp8,
                scale_inv,
                scale_is_bf16,
                dst_f16,
                rows,
                cols,
                block_r,
                block_c,
                stream,
            ),
            "sm75_fp8_dequant_f16",
        )
    }

    /* ===================================================================== */
    /* 11. Waves 1-3: Prefill, Decode Fusion, DCP2/4, Spec & DFlash2-7       */
    /* ===================================================================== */

    /// Query the registered Humming AOT `block_m` tile (`16`, `64`, or `0` if unsupported)
    /// for a shape + M-bucket so `moe_align` and `humming_gemm_bm` always agree.
    #[allow(clippy::too_many_arguments)]
    pub fn humming_select_block_m(
        &self,
        gemm_kind: i32,
        weight_dtype: i32,
        num_experts: u32,
        shape_m: u32,
        shape_n: u32,
        shape_k: u32,
        use_routed_scale: i32,
        use_stream_k: i32,
    ) -> Result<u32> {
        let f = self
            .fn_humming_select_block_m
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_humming_select_block_m",
            })?;
        Ok(unsafe {
            f(
                gemm_kind,
                weight_dtype,
                num_experts,
                shape_m,
                shape_n,
                shape_k,
                use_routed_scale,
                use_stream_k,
            )
        })
    }

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid.
    pub unsafe fn humming_gemm_bm(
        &self,
        args: &Sm75HummingGemmArgs,
        preferred_block_m: u32,
        stream: Sm75Stream,
    ) -> Result<()> {
        if let Some(f) = self.fn_humming_gemm_bm {
            return check_status(f(args, preferred_block_m, stream), "sm75_humming_gemm_bm");
        }
        // Fallback for older companion libhumming_sm75_aot.so without sm75_humming_gemm_bm.
        if preferred_block_m == 0 || preferred_block_m == 16 {
            if let Some(f) = self.fn_humming_gemm {
                return check_status(f(args, stream), "sm75_humming_gemm");
            }
        }
        Err(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_humming_gemm_bm",
        })
    }

    /// # Safety
    /// All pointers and `stream` must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fp16_gemv_nt(
        &self,
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_fp16_gemv_nt.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_fp16_gemv_nt",
        })?;
        check_status(f(a, b, c, m, n, k, stream), "sm75_fp16_gemv_nt")
    }

    #[inline]
    pub fn has_humming_int8_gemm(&self) -> bool {
        self.fn_humming_gemm_int8_group128.is_some()
            && self.humming_int8_registered_kernel_count() > 0
    }

    #[inline]
    pub fn humming_int8_registered_kernel_count(&self) -> i32 {
        self.fn_humming_int8_kernel_count
            .map(|f| unsafe { f() })
            .unwrap_or(0)
    }

    /// # Safety
    /// Device pointers inside `args` and `stream` must be valid.
    pub unsafe fn humming_gemm_int8_group128(
        &self,
        args: &Sm75HummingInt8GemmArgs,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_humming_gemm_int8_group128
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_humming_gemm_int8_group128",
            })?;
        check_status(f(args, stream), "sm75_humming_gemm_int8_group128")
    }

    /// # Safety
    /// `launch_fn_ptr` must match `Sm75HummingInt8LaunchFn` and `symbol_name` must be
    /// either null or a NUL-terminated string valid for the lifetime of the library.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn humming_register_int8_fallback_kernel(
        &self,
        gemm_kind: i32,
        num_experts: u32,
        shape_n: u32,
        shape_k: u32,
        use_routed_scale: i32,
        use_stream_k: i32,
        block_m: u32,
        block_n: u32,
        block_k: u32,
        launch_fn_ptr: *mut c_void,
        symbol_name: *const c_char,
    ) -> Result<()> {
        let f = self
            .fn_humming_register_int8_fallback
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_humming_register_int8_fallback_kernel",
            })?;
        check_status(
            f(
                gemm_kind,
                num_experts,
                shape_n,
                shape_k,
                use_routed_scale,
                use_stream_k,
                block_m,
                block_n,
                block_k,
                launch_fn_ptr,
                symbol_name,
            ),
            "sm75_humming_register_int8_fallback_kernel",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn int8_gemv_w8a8_group128(
        &self,
        a_int8: *const i8,
        a_scale: *const f32,
        b_flat: *const i8,
        b_scale: *const f32,
        c_fp16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        bs_is_humming_layout: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_int8_gemv_w8a8_group128
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_int8_gemv_w8a8_group128",
            })?;
        check_status(
            f(
                a_int8,
                a_scale,
                b_flat,
                b_scale,
                c_fp16,
                m,
                n,
                k,
                bs_is_humming_layout,
                stream,
            ),
            "sm75_int8_gemv_w8a8_group128",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn int8_gemv_w8a16_group128(
        &self,
        a_fp16: *const c_void,
        b_flat: *const i8,
        b_scale: *const f32,
        c_fp16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        bs_is_humming_layout: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_int8_gemv_w8a16_group128
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_int8_gemv_w8a16_group128",
            })?;
        check_status(
            f(
                a_fp16,
                b_flat,
                b_scale,
                c_fp16,
                m,
                n,
                k,
                bs_is_humming_layout,
                stream,
            ),
            "sm75_int8_gemv_w8a16_group128",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn quantize_dynamic_group128_fp16_to_int8(
        &self,
        x_fp16: *const c_void,
        q_out: *mut i8,
        s_out: *mut f32,
        m: i32,
        k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_quantize_dynamic_group128_fp16_to_int8
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_quantize_dynamic_group128_fp16_to_int8",
            })?;
        check_status(
            f(x_fp16, q_out, s_out, m, k, stream),
            "sm75_quantize_dynamic_group128_fp16_to_int8",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rmsnorm_to_int8_g128(
        &self,
        x_fp16: *const c_void,
        norm_weight_fp16: *const c_void,
        q_out: *mut i8,
        s_out: *mut f32,
        m: i32,
        k: i32,
        eps: f32,
        add_unit_offset: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_rmsnorm_to_int8_g128.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_rmsnorm_to_int8_g128",
        })?;
        check_status(
            f(
                x_fp16,
                norm_weight_fp16,
                q_out,
                s_out,
                m,
                k,
                eps,
                add_unit_offset,
                stream,
            ),
            "sm75_rmsnorm_to_int8_g128",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn silu_mul_to_int8_g128(
        &self,
        gate_up_fp16: *const c_void,
        q_out: *mut i8,
        s_out: *mut f32,
        m: i32,
        inter_size: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_silu_mul_to_int8_g128.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_silu_mul_to_int8_g128",
        })?;
        check_status(
            f(gate_up_fp16, q_out, s_out, m, inter_size, stream),
            "sm75_silu_mul_to_int8_g128",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn int8_repack_flat_weight(
        &self,
        src_rowmajor: *const i8,
        dst_flat: *mut i8,
        num_experts: i32,
        n: i32,
        k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_int8_repack_flat_weight
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_int8_repack_flat_weight",
            })?;
        check_status(
            f(src_rowmajor, dst_flat, num_experts, n, k, stream),
            "sm75_int8_repack_flat_weight",
        )
    }

    /* ===================================================================== */
    /* 11q. R1-B.2 (Contract C-R1B.2): Fused HC W8A16 GEMV & INT8 Quant      */
    /* ===================================================================== */

    #[inline]
    pub fn has_transposed_tc_gemm(&self) -> bool {
        self.fn_transposed_tc_gemm_fp16_m2_8.is_some()
            && self.fn_transposed_tc_gemm_int8_g128_m2_8.is_some()
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_repack_vec4(
        &self,
        src_qweight: *const u8,
        src_scale: *const u8,
        dst_qweight_vec4: *mut c_void,
        dst_scale_vec4: *mut c_void,
        num_experts: i32,
        n: i32,
        k: i32,
        interleave_gate_up: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self.fn_nvfp4_repack_vec4.ok_or(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            op: "sm75_nvfp4_repack_vec4",
        })?;
        check_status(
            f(
                src_qweight,
                src_scale,
                dst_qweight_vec4,
                dst_scale_vec4,
                num_experts,
                n,
                k,
                interleave_gate_up,
                stream,
            ),
            "sm75_nvfp4_repack_vec4",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn transposed_tc_gemm_fp16_m2_8(
        &self,
        a_fp16: *const c_void,
        b_fp16_rowmajor: *const c_void,
        c_fp16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_transposed_tc_gemm_fp16_m2_8
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_transposed_tc_gemm_fp16_m2_8",
            })?;
        check_status(
            f(a_fp16, b_fp16_rowmajor, c_fp16, m, n, k, stream),
            "sm75_transposed_tc_gemm_fp16_m2_8",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn transposed_tc_gemm_int8_g128_m2_8(
        &self,
        a_int8: *const i8,
        a_scale: *const f32,
        b_flat: *const i8,
        b_scale: *const f32,
        c_fp16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        bs_is_humming_layout: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_transposed_tc_gemm_int8_g128_m2_8
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_transposed_tc_gemm_int8_g128_m2_8",
            })?;
        check_status(
            f(
                a_int8,
                a_scale,
                b_flat,
                b_scale,
                c_fp16,
                m,
                n,
                k,
                bs_is_humming_layout,
                stream,
            ),
            "sm75_transposed_tc_gemm_int8_g128_m2_8",
        )
    }

    #[inline]
    pub fn has_quantize_per_row_i8_fp16(&self) -> bool {
        self.fn_quantize_per_row_i8_fp16.is_some()
    }

    #[inline]
    pub fn has_dequant_i32_per_row_col_to_fp16(&self) -> bool {
        self.fn_dequant_i32_per_row_col_to_fp16.is_some()
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    pub unsafe fn quantize_per_row_i8_fp16(
        &self,
        d_x_fp16: *const c_void,
        d_x_i8: *mut i8,
        d_row_scale_f32: *mut f32,
        m: i32,
        k: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_quantize_per_row_i8_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_quantize_per_row_i8_fp16",
            })?;
        check_status(
            f(d_x_fp16, d_x_i8, d_row_scale_f32, m, k, stream),
            "sm75_quantize_per_row_i8_fp16",
        )
    }

    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dequant_i32_per_row_col_to_fp16(
        &self,
        d_c_i32: *const i32,
        d_row_scale_f32: *const f32,
        d_col_scale_f32: *const f32,
        d_out_fp16: *mut c_void,
        m: i32,
        n: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dequant_i32_per_row_col_to_fp16
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dequant_i32_per_row_col_to_fp16",
            })?;
        check_status(
            f(d_c_i32, d_row_scale_f32, d_col_scale_f32, d_out_fp16, m, n, stream),
            "sm75_dequant_i32_per_row_col_to_fp16",
        )
    }

    /* ===================================================================== */
    /* 12. v0.2.1.0 (Contracts C-001 / C-002 / C-003):                       */
    /*     100% Lossless FP16 P2P, QSA Causal Indexer, Muse-Glimmer D=128    */
    /* ===================================================================== */

    #[inline]
    pub fn has_dense_prefill_int8_g128_fp16out_sm75(&self) -> bool {
        self.fn_dense_prefill_int8_g128_fp16out_sm75.is_some()
    }

    /// Contract C-201.3: Fused SM75 dense prefill INT8-g128 -> FP16 GEMM (zero `d_c_i32` HBM bounce).
    ///
    /// # Safety
    /// All device pointers and `stream` must be valid for the active CUDA context.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dense_prefill_int8_g128_fp16out_sm75(
        &self,
        x_fp16: *const c_void,
        w_int8: *const i8,
        w_scales_f32: *const f32,
        out_fp16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        accum_mode: i32,
        stream: Sm75Stream,
    ) -> Result<()> {
        let f = self
            .fn_dense_prefill_int8_g128_fp16out_sm75
            .ok_or(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_dense_prefill_int8_g128_fp16out_sm75",
            })?;
        check_status(
            f(
                x_fp16,
                w_int8,
                w_scales_f32,
                out_fp16,
                m,
                n,
                k,
                accum_mode,
                stream,
            ),
            "sm75_dense_prefill_int8_g128_fp16out_sm75",
        )
    }
}
