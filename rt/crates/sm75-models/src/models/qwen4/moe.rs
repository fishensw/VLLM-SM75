//! Qwen4 dense linear dispatch (cuBLASLt INT8 Prefill, native FP8 dequant, fused INT8-g128,
//! W8A16/Humming IMMA) and sparse MoE layer execution (Watch Your Norms router, Skinny NVFP4
//! VEC4, 3-stage fused NVFP4/INT8-g128 prefill, 2-CTA FP32_EXACT, Humming MoE, shared expert).

use super::config::{
    env_dense_int8_fused_prefill_enabled, env_moe_prefill_fused_enabled,
    is_prefill_fast_token_count, prof_begin_opt, prof_end_opt, should_use_moe_nvfp4_2cta_fp32,
    Int8ActScratch, MoeNvfp42CtaMode, NativeFp8DenseKey, RawConstPtr, RawMutPtr, StepView,
    FP8_DENSE_SH_W13, FP8_DENSE_SH_W2, PROF_MOE_ROUTED, PROF_MOE_SHARED, QWEN4_HIDDEN_SIZE,
};
use super::forward::Qwen4FullGpuRunner;
use super::weights::{MoeRoutedExperts, NativeFp8DenseWeight};
use crate::common::gemm::{
    acquire_int8_act_ptrs as common_acquire_int8_act_ptrs,
    can_use_transposed_tc_int8_m2_8_for_mode,
    dispatch_dense_linear as common_dispatch_dense_linear,
    dispatch_dense_linear_with_prefill as common_dispatch_dense_linear_with_prefill,
    dispatch_dense_prequant as common_dispatch_dense_prequant, dispatch_w8a8_int8_weight,
    int8_scratch_chunk_rows, launch_fp16_gemm as linear_f16_nt, sk_locks_for_m,
    try_dispatch_cublaslt_int8_prefill_chunked as common_try_dispatch_cublaslt_int8_prefill_chunked,
    try_dispatch_cublaslt_int8_prefill_multi as common_try_dispatch_cublaslt_int8_prefill_multi,
    try_dispatch_dense_int8_fused_prefill as common_try_dispatch_dense_int8_fused_prefill,
    Fp8DenseSlotDesc, Fp8HalfRing,
};
use crate::common::weights::{DenseLinearWeight, Int8FlatWeight};
use sm75_aot_sys::types::Sm75HummingInt8GemmArgs;
use sm75_aot_sys::{
    sm75_moe_nvfp4_prefill_2cta_workspace_bytes, sm75_moe_prefill_fused_int8_g128_workspace_bytes,
    sm75_moe_prefill_fused_workspace_bytes, Sm75AotLibrary, Sm75DType, Sm75HummingGemmArgs,
    Sm75HummingGemmKind, Sm75HummingWeightDType, Sm75TopkSoftmaxArgs, SM75_ERR_UNSUPPORTED,
    SM75_INT8_SCALE_RAW_LAYOUT_BIT, SM75_MOE_PREFILL_ACCUM_FP32_EXACT,
    SM75_MOE_PREFILL_DEFAULT_DOWN_BAND_NTILES, SM75_MOE_PREFILL_QUANT_NVFP4,
    SM75_SKINNY_MOE_MAX_M_V0220,
};
use sm75_core::{Result, Sm75Error};
use sm75_cuda::{CublasHandle, CudaStream, StaticArena};
use sm75_loader::INT8_GROUP_SIZE;
use std::collections::HashMap;
use std::ffi::c_void;

/// Acquire `(d_act_q, d_act_s, optional_arena_checkpoint)` for quantizing `[m, k]` FP16 -> INT8,
/// forwarding directly to [`crate::common::gemm::acquire_int8_act_ptrs`].
#[inline]
pub(super) fn acquire_int8_act_ptrs(
    scratch: &Int8ActScratch,
    arena: &mut StaticArena,
    m: usize,
    k: usize,
) -> Result<(*mut i8, *mut f32, Option<usize>)> {
    common_acquire_int8_act_ptrs(scratch, arena, m, k)
}

/// Chunked & 4-row-padded pure-GPU `cublasLt` INT8 Prefill GEMM, forwarding directly to
/// [`crate::common::gemm::try_dispatch_cublaslt_int8_prefill_chunked`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn try_dispatch_qwen4_cublaslt_int8_prefill(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    allow_prefill_fast: bool,
    scratch_cap_bytes: usize,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    w: &Int8FlatWeight,
    c_fp16: *mut c_void,
) -> Result<bool> {
    common_try_dispatch_cublaslt_int8_prefill_chunked(
        aot,
        cublas,
        stream,
        arena,
        allow_prefill_fast,
        scratch_cap_bytes,
        m,
        n,
        k,
        a_fp16,
        w,
        c_fp16,
    )
}

/// Fused 2-way or 3-way row-sliced `cublasLt` INT8 Prefill GEMM, forwarding directly to
/// [`crate::common::gemm::try_dispatch_cublaslt_int8_prefill_multi`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn try_dispatch_qwen4_cublaslt_int8_prefill_multi(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    allow_prefill_fast: bool,
    scratch_cap_bytes: usize,
    m: usize,
    k: usize,
    a_fp16: *const c_void,
    w: &Int8FlatWeight,
    outputs: &[(usize, *mut c_void)],
) -> Result<bool> {
    common_try_dispatch_cublaslt_int8_prefill_multi(
        aot,
        cublas,
        stream,
        arena,
        allow_prefill_fast,
        scratch_cap_bytes,
        m,
        k,
        a_fp16,
        w,
        outputs,
    )
}

#[inline(always)]
fn native_fp8_slot_desc(w_fp8: &NativeFp8DenseWeight) -> Fp8DenseSlotDesc {
    Fp8DenseSlotDesc {
        weight_fp8: w_fp8.weight_fp8.as_ptr() as *const u8,
        scale_inv: w_fp8.scale_inv.as_ptr(),
        scale_is_bf16: w_fp8.scale_is_bf16,
        n: w_fp8.n,
        k: w_fp8.k,
        block_r: w_fp8.block_r,
        block_c: w_fp8.block_c,
    }
}

/// Dispatch a native FP8 E4M3FN dense linear layer via SM75 SMEM-Swizzle FP8->FP16 dequantization
/// into the Prefill `StaticArena` temporary buffer + `cublasGemmEx`/`cublasLt` (`FP16`, `FP32 acc`)
/// (Contract C-002 P0-3: zero extra resident VRAM).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dispatch_native_fp8_prefill_gemm(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    m: usize,
    a_fp16: *const c_void,
    w_fp8: &NativeFp8DenseWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || w_fp8.n == 0 || w_fp8.k == 0 {
        return Ok(());
    }
    let mark = arena.checkpoint();
    let res = (|| -> Result<()> {
        let d_w_f16 = arena.alloc(w_fp8.n * w_fp8.k * 2)?;
        aot.fp8_dequant_f16(
            w_fp8.weight_fp8.as_ptr() as *const u8,
            w_fp8.scale_inv.as_ptr(),
            i32::from(w_fp8.scale_is_bf16),
            d_w_f16.as_mut_ptr(),
            w_fp8.n as i32,
            w_fp8.k as i32,
            w_fp8.block_r as i32,
            w_fp8.block_c as i32,
            stream.raw(),
        )?;
        if m >= 256 {
            cublas.gemm_f16_row_major_nt_on_stream(
                m as i32,
                w_fp8.n as i32,
                w_fp8.k as i32,
                1.0,
                a_fp16,
                d_w_f16.as_ptr(),
                0.0,
                c_fp16,
                stream,
            )
        } else {
            linear_f16_nt(
                cublas,
                aot,
                stream,
                m,
                w_fp8.n,
                w_fp8.k,
                a_fp16,
                d_w_f16.as_ptr(),
                c_fp16,
            )
        }
    })();
    arena.restore(mark);
    res
}

/// v0.2.2-beta9 #6: Dispatch a native FP8 E4M3FN dense projection through [`Fp8HalfRing`]
/// (async `dequant_stream` + LRU ring + CUDA Graph fixed `slot[0]` bypass) when `ring` is `Some`,
/// falling back to [`dispatch_native_fp8_prefill_gemm`] only when `ring` is `None` (or oversize).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dispatch_native_fp8_ring_or_arena(
    ring: Option<&mut Fp8HalfRing>,
    key: NativeFp8DenseKey,
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    m: usize,
    a_fp16: *const c_void,
    w_fp8: &NativeFp8DenseWeight,
    c_fp16: *mut c_void,
    in_cuda_graph: bool,
) -> Result<()> {
    if m == 0 || w_fp8.n == 0 || w_fp8.k == 0 {
        return Ok(());
    }
    if let Some(r) = ring {
        let desc = native_fp8_slot_desc(w_fp8);
        if desc.fp16_bytes() <= r.slot_bytes() {
            return r.gemm_or_dequant(
                key,
                &desc,
                aot,
                cublas,
                m,
                a_fp16,
                c_fp16,
                stream,
                in_cuda_graph,
            );
        }
    }
    dispatch_native_fp8_prefill_gemm(aot, cublas, stream, arena, m, a_fp16, w_fp8, c_fp16)
}

/// v0.2.2-beta9 #6: Best-effort async FP8->FP16 lookahead prefetch into [`Fp8HalfRing`] on
/// `dequant_stream` (strictly no-op inside CUDA Graph capture or when `ring` / `key` is absent).
pub(super) fn prefetch_native_fp8_dense(
    ring: Option<&mut Fp8HalfRing>,
    native_map: &HashMap<NativeFp8DenseKey, NativeFp8DenseWeight>,
    key: NativeFp8DenseKey,
    aot: &Sm75AotLibrary,
    in_cuda_graph: bool,
) {
    if in_cuda_graph {
        return;
    }
    let Some(r) = ring else {
        return;
    };
    let Some(w_fp8) = native_map.get(&key) else {
        return;
    };
    let desc = native_fp8_slot_desc(w_fp8);
    if desc.fp16_bytes() <= r.slot_bytes() {
        // SAFETY: `w_fp8` device buffers stay resident for the lifetime of `Qwen4FullGpuRunner`.
        let _ = unsafe { r.prefetch(key, &desc, aot) };
    }
}

/// Dispatch a [`DenseLinearWeight`] from pre-quantized `(a_int8, a_scale)`, forwarding directly
/// to [`crate::common::gemm::dispatch_dense_prequant`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dispatch_dense_prequant(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    num_sms: u32,
    decode_w8a8: bool,
    locks: *mut i32,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    a_int8: *const i8,
    a_scale: *const f32,
    w: &DenseLinearWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    common_dispatch_dense_prequant(
        aot,
        cublas,
        stream,
        num_sms,
        decode_w8a8,
        locks,
        m,
        n,
        k,
        a_fp16,
        a_int8,
        a_scale,
        w,
        c_fp16,
    )
}

/// Contract C-201.3 fused dense INT8-g128 -> FP16 prefill GEMM, forwarding directly to
/// [`crate::common::gemm::try_dispatch_dense_int8_fused_prefill`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn try_dispatch_qwen4_dense_int8_fused_prefill(
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    allow_prefill_fast: bool,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    w: &Int8FlatWeight,
    c_fp16: *mut c_void,
) -> Result<bool> {
    common_try_dispatch_dense_int8_fused_prefill(
        aot,
        stream,
        allow_prefill_fast,
        m,
        n,
        k,
        a_fp16,
        w,
        c_fp16,
    )
}

/// Dispatch a [`DenseLinearWeight`] from FP16 activations `a_fp16` with optional C-201.3 fused
/// dense INT8 prefill, forwarding directly to [`crate::common::gemm::dispatch_dense_linear_with_prefill`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dispatch_dense_linear_with_prefill(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    scratch: &Int8ActScratch,
    num_sms: u32,
    decode_w8a8: bool,
    locks: *mut i32,
    allow_prefill_fast: bool,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    w: &DenseLinearWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    common_dispatch_dense_linear_with_prefill(
        aot,
        cublas,
        stream,
        arena,
        scratch,
        num_sms,
        decode_w8a8,
        locks,
        allow_prefill_fast,
        m,
        n,
        k,
        a_fp16,
        w,
        c_fp16,
    )
}

/// Decode / general wrapper around [`dispatch_dense_linear_with_prefill`], forwarding directly to
/// [`crate::common::gemm::dispatch_dense_linear`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dispatch_dense_linear(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    scratch: &Int8ActScratch,
    num_sms: u32,
    decode_w8a8: bool,
    locks: *mut i32,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    w: &DenseLinearWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    common_dispatch_dense_linear(
        aot,
        cublas,
        stream,
        arena,
        scratch,
        num_sms,
        decode_w8a8,
        locks,
        m,
        n,
        k,
        a_fp16,
        w,
        c_fp16,
    )
}

/// Borrow-free raw-pointer snapshot of the active fused MoE routed expert weights so
/// [`Qwen4FullGpuRunner::run_layer_moe_with_mid_hook`] can invoke `mid_hook(&mut self)` cleanly
/// between `gateup_sm75` and `down_sm75` with zero immutable borrow overlap.
#[derive(Clone, Copy)]
enum FusedMoeRoutedPtrs {
    Nvfp4 {
        w13_repacked: *const c_void,
        w13_scale: *const c_void,
        w13_scale2: *const f32,
        w2_repacked: *const c_void,
        w2_scale: *const c_void,
        w2_scale2: *const f32,
    },
    Int8G128 {
        w13_qweight: *const i8,
        w13_scale: *const f32,
        w2_qweight: *const i8,
        w2_scale: *const f32,
        accum_mode: i32,
    },
    Unsupported,
}


impl Qwen4FullGpuRunner {
    /// Execute one layer's compact local-only EP MoE + shared expert (`d_block_in_ptr -> d_local_mlp_out_ptr`).
    /// Shared verbatim between Decode/CUDA Graph, single-batch Prefill, and 2-microbatch Ping-Pong.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run_layer_moe(
        &mut self,
        cublas: &CublasHandle,
        layer_idx: usize,
        view: &StepView,
        d_block_in_ptr: *const c_void,
        d_local_mlp_out_ptr: *mut c_void,
    ) -> Result<()> {
        self.run_layer_moe_with_mid_hook(
            cublas,
            layer_idx,
            view,
            d_block_in_ptr,
            d_local_mlp_out_ptr,
            None,
        )
    }

    /// Execute one layer's compact local-only EP MoE + shared expert with an optional non-blocking
    /// mid-block hook (`#5B`) invoked between fused MoE `gateup_sm75` and `down_sm75` when split
    /// entrypoints are available (used exclusively by 3-MB SP4-HC to overlap ready `HC/4 + AG`).
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run_layer_moe_with_mid_hook(
        &mut self,
        cublas: &CublasHandle,
        layer_idx: usize,
        view: &StepView,
        d_block_in_ptr: *const c_void,
        d_local_mlp_out_ptr: *mut c_void,
        mut mid_hook: Option<&mut dyn FnMut(&mut Self) -> Result<()>>,
    ) -> Result<()> {
        let total_tokens = view.total_tokens;
        let humming_locks = self.humming_locks.raw_mut_ptr() as *mut i32;
        let prof_on = !view.in_cuda_graph && self.profiler.is_some();
        let allow_prefill_fast =
            !view.in_cuda_graph && view.has_prefill && is_prefill_fast_token_count(total_tokens);
        let top_k = self.config.effective_moe_top_k() as usize;
        let alpha_max = if self.config.moe_norm_calibration {
            self.config.moe_alpha_max
        } else {
            0.0f32
        };
        let d_block_in = RawConstPtr(d_block_in_ptr);
        let d_local_mlp_out = RawMutPtr(d_local_mlp_out_ptr);
        let num_local = self.moe_num_local_experts;
        let expert_start = self.moe_expert_start;
        let local_inter = self.moe_local_inter;
        let shared_inter = self.layers[layer_idx].moe.shared_inter_local;
        let router_stride = self.router_sg_row_stride;
        let router_has_padded_stride = router_stride >= 257
            && self.layers[layer_idx].moe.router_and_shared_gate.len()
                >= router_stride * QWEN4_HIDDEN_SIZE * 2;
        let use_gated_shared_direct = !view.in_cuda_graph
            && self.beta9_moe_gdn_strided
            && self.aot.has_beta9_moe_gdn_strided();

        // #6: Async FP8->FP16 prefetch of `shared_w13` on `dequant_stream` while router runs.
        prefetch_native_fp8_dense(
            self.fp8_half_ring.as_mut(),
            &self.native_fp8_dense,
            (layer_idx, FP8_DENSE_SH_W13),
            &self.aot,
            view.in_cuda_graph,
        );

        // Dynamically fit as many tokens as possible in ONE MoE pass (zero artificial split!).
        let bm: usize = if total_tokens >= 128 && self.humming_prefill_bm64_ok {
            64
        } else {
            16
        };
        let moe_accum_mode = self.moe_prefill_accum_mode;
        let (moe_is_int8_fused_prefill, use_nvfp4_2cta, can_try_fused_moe_nvfp4, can_try_fused_moe_int8) = {
            let moe = &self.layers[layer_idx].moe;
            let is_i8_fused = allow_prefill_fast
                && matches!(
                    &moe.routed,
                    MoeRoutedExperts::Int8Group128 {
                        w2_qweight: Some(_),
                        w2_scale: Some(_),
                        fallback_w2_fp16,
                        ..
                    } if fallback_w2_fp16.is_empty() && (local_inter % INT8_GROUP_SIZE) == 0
                );
            // v0.2.2-beta10 (P1-5): `moe_nvfp4_fp32_2cta_sm75` now internally buckets hot experts
            // (`count >= 96`) to `BM=128` (2x `w13` weight reuse) and `< 96` tail to 2-CTA/SM
            // `BM=64` with 100% FP32_EXACT accumulation & zero extra workspace bytes, so `Auto`
            // stays enabled across large chunks (6K / 12K, `avg_tok_per_expert > 160`) too!
            let nvfp4_2cta = matches!(&moe.routed, MoeRoutedExperts::Nvfp4 { .. })
                && (QWEN4_HIDDEN_SIZE % 128) == 0
                && (local_inter % 128) == 0
                && num_local <= 256
                && top_k <= 32
                && (should_use_moe_nvfp4_2cta_fp32(
                    self.moe_nvfp4_2cta_mode,
                    self.aot.has_moe_nvfp4_prefill_2cta_fp32_sm75(),
                    moe_accum_mode,
                    total_tokens,
                    top_k,
                    256,
                ) || (matches!(self.moe_nvfp4_2cta_mode, MoeNvfp42CtaMode::Auto)
                    && self.aot.has_moe_nvfp4_prefill_2cta_fp32_sm75()
                    && moe_accum_mode == SM75_MOE_PREFILL_ACCUM_FP32_EXACT
                    && total_tokens >= 64));
            let try_nvfp4 = allow_prefill_fast
                && !view.in_cuda_graph
                && env_moe_prefill_fused_enabled()
                && (nvfp4_2cta || self.aot.has_moe_prefill_fused_sm75())
                && matches!(&moe.routed, MoeRoutedExperts::Nvfp4 { .. });
            let try_int8 = allow_prefill_fast
                && !view.in_cuda_graph
                && env_moe_prefill_fused_enabled()
                && self.aot.has_moe_prefill_fused_int8_g128_sm75()
                && (QWEN4_HIDDEN_SIZE % 128) == 0
                && (local_inter % 128) == 0
                && num_local <= 256
                && !moe.routed.has_fp16_fallback()
                && matches!(
                    &moe.routed,
                    MoeRoutedExperts::Int8Group128 {
                        w13_bs_humming,
                        w2_qweight: Some(_),
                        w2_scale: Some(_),
                        w2_bs_humming,
                        ..
                    } if *w13_bs_humming == *w2_bs_humming
                );
            (is_i8_fused, nvfp4_2cta, try_nvfp4, try_int8)
        };
        let can_try_fused_moe_prefill = can_try_fused_moe_nvfp4 || can_try_fused_moe_int8;
        let fused_ws_full = if can_try_fused_moe_nvfp4 {
            if use_nvfp4_2cta {
                sm75_moe_nvfp4_prefill_2cta_workspace_bytes(
                    total_tokens,
                    local_inter,
                    num_local,
                    top_k,
                )
            } else {
                sm75_moe_prefill_fused_workspace_bytes(total_tokens, local_inter, num_local, top_k)
            }
        } else if can_try_fused_moe_int8 {
            sm75_moe_prefill_fused_int8_g128_workspace_bytes(
                total_tokens,
                local_inter,
                num_local,
                top_k,
            )
        } else {
            usize::MAX
        };
        let avail_bytes_for_fused = self.arena.remaining_bytes().saturating_sub(16 * 1024 * 1024);
        let shared_out_est = if use_gated_shared_direct {
            0usize
        } else {
            QWEN4_HIDDEN_SIZE
        };
        let router_est = if router_has_padded_stride {
            router_stride
        } else {
            257
        };
        let fused_overhead_full = total_tokens * (router_est * 2 + top_k * 8)
            + (total_tokens * (3 * shared_inter + shared_out_est) * 2).max(fused_ws_full);
        let use_fused_moe_prefill_full =
            can_try_fused_moe_prefill && fused_ws_full > 0 && fused_overhead_full <= avail_bytes_for_fused;

        if use_fused_moe_prefill_full {
            let fmark = self.arena.checkpoint();
            let ct = total_tokens;
            let ct_routes = ct * top_k;
            let mlp_in_ptr = d_block_in.as_ptr();
            let local_mlp_ptr = d_local_mlp_out.as_mut_ptr();
            let use_strided_router_sg = use_gated_shared_direct
                && ct > 1
                && router_has_padded_stride
                && alpha_max <= 0.0f32
                && top_k == 8;

            let t_moe_r =
                prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            let d_topk_weights = self.arena.alloc_typed::<f32>(ct_routes)?;
            let d_topk_ids = self.arena.alloc_typed::<i32>(ct_routes)?;
            let w_base = self.layers[layer_idx].moe.router_and_shared_gate.as_ptr() as *const u8;
            let (d_sg_ptr, sg_stride): (*const c_void, i32) = if use_strided_router_sg {
                // #4A: Single HMMA-aligned `[ct, 264, 2048]` GEMM + strided topk_softmax (0 N=1 GEMM!).
                let d_rs = self.arena.alloc(ct * router_stride * 2)?;
                linear_f16_nt(
                    cublas,
                    &self.aot,
                    &self.stream,
                    ct,
                    router_stride,
                    QWEN4_HIDDEN_SIZE,
                    mlp_in_ptr,
                    w_base as *const c_void,
                    d_rs.as_mut_ptr(),
                )?;
                self.aot.topk_softmax_strided_fp16(
                    d_rs.as_ptr(),
                    router_stride as i32,
                    d_topk_weights.as_mut_ptr() as *mut c_void,
                    d_topk_ids.as_mut_ptr() as *mut i32,
                    ct as i32,
                    256,
                    top_k as i32,
                    1,
                    self.stream.raw(),
                )?;
                (
                    (d_rs.as_ptr() as *const u8).add(256 * 2) as *const c_void,
                    router_stride as i32,
                )
            } else {
                let d_r = self.arena.alloc(ct * 256 * 2)?;
                let d_sg = self.arena.alloc(ct * 2)?;
                linear_f16_nt(
                    cublas,
                    &self.aot,
                    &self.stream,
                    ct,
                    256,
                    QWEN4_HIDDEN_SIZE,
                    mlp_in_ptr,
                    w_base as *const c_void,
                    d_r.as_mut_ptr(),
                )?;
                linear_f16_nt(
                    cublas,
                    &self.aot,
                    &self.stream,
                    ct,
                    1,
                    QWEN4_HIDDEN_SIZE,
                    mlp_in_ptr,
                    w_base.add(256 * QWEN4_HIDDEN_SIZE * 2) as *const c_void,
                    d_sg.as_mut_ptr(),
                )?;
                let topk_args = Sm75TopkSoftmaxArgs {
                    gating_output: d_r.as_ptr(),
                    topk_weights: d_topk_weights.as_mut_ptr() as *mut f32,
                    topk_ids: d_topk_ids.as_mut_ptr(),
                    num_tokens: ct as i64,
                    num_experts: 256,
                    top_k: top_k as i32,
                    k_train: 8,
                    gate_dtype: Sm75DType::F16 as i32,
                    id_dtype: Sm75DType::I32 as i32,
                    alpha_max,
                };
                self.aot
                    .topk_softmax_token_alpha(&topk_args, self.stream.raw())?;
                (d_sg.as_ptr(), 1i32)
            };
            prof_end_opt(
                &mut self.profiler,
                &self.runtime,
                &self.stream,
                prof_on,
                t_moe_r,
                PROF_MOE_ROUTED,
            )?;

            // Pre-fill `local_mlp_ptr` with Shared Expert (`sigmoid(shared_gate) * shared_out`)
            // inside `sh_mark`, then release shared scratch BEFORE allocating `d_fused_ws`!
            // #4B: When `use_gated_shared_direct`, pre-multiply `sigmoid(g)` into `silu(g)*u`
            // and write `shared_w2` directly (`beta = 0.0`) into `local_mlp_ptr` — skipping
            // `d_shared_out` (-24 MiB) AND `moe_scatter_add_shared_fp16`!
            let sh_mark = self.arena.checkpoint();
            let t_moe_s =
                prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            let d_shared_gu = self.arena.alloc(ct * (2 * shared_inter) * 2)?;
            let d_shared_act = self.arena.alloc(ct * shared_inter * 2)?;
            let d_shared_out_opt = if use_gated_shared_direct {
                None
            } else {
                Some(self.arena.alloc(ct * QWEN4_HIDDEN_SIZE * 2)?)
            };
            let sh_w2_out_ptr = d_shared_out_opt
                .as_ref()
                .map_or(local_mlp_ptr, |b| b.as_mut_ptr());

            // #6: Async lookahead prefetch of `shared_w2` while `shared_w13` executes.
            prefetch_native_fp8_dense(
                self.fp8_half_ring.as_mut(),
                &self.native_fp8_dense,
                (layer_idx, FP8_DENSE_SH_W2),
                &self.aot,
                view.in_cuda_graph,
            );

            let mut sh_w13_done = false;
            if let Some(w_sh13_f16) =
                self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_SH_W13))
            {
                cublas.gemm_f16_row_major_nt_on_stream(
                    ct as i32,
                    (2 * shared_inter) as i32,
                    QWEN4_HIDDEN_SIZE as i32,
                    1.0,
                    mlp_in_ptr,
                    w_sh13_f16.as_ptr(),
                    0.0,
                    d_shared_gu.as_mut_ptr(),
                    &self.stream,
                )?;
                sh_w13_done = true;
            } else if let Some(w_sh13_fp8) =
                self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_SH_W13))
            {
                dispatch_native_fp8_ring_or_arena(
                    self.fp8_half_ring.as_mut(),
                    (layer_idx, FP8_DENSE_SH_W13),
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    ct,
                    mlp_in_ptr,
                    w_sh13_fp8,
                    d_shared_gu.as_mut_ptr(),
                    view.in_cuda_graph,
                )?;
                sh_w13_done = true;
            } else if let DenseLinearWeight::Int8W8A8(flat) =
                &self.layers[layer_idx].moe.shared_w13
            {
                sh_w13_done = try_dispatch_qwen4_cublaslt_int8_prefill(
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    true,
                    self.cublaslt_int8_scratch_cap_bytes,
                    ct,
                    2 * shared_inter,
                    QWEN4_HIDDEN_SIZE,
                    mlp_in_ptr,
                    flat,
                    d_shared_gu.as_mut_ptr(),
                )?;
            }
            if !sh_w13_done {
                dispatch_dense_linear_with_prefill(
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    &self.int8_act_scratch,
                    self.num_sms,
                    self.decode_w8a8,
                    humming_locks,
                    true,
                    ct,
                    2 * shared_inter,
                    QWEN4_HIDDEN_SIZE,
                    mlp_in_ptr,
                    &self.layers[layer_idx].moe.shared_w13,
                    d_shared_gu.as_mut_ptr(),
                )?;
            }

            let mut sh_w2_done = false;
            let mut sh_act_ready = false;
            if let Some(w_sh2_f16) = self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_SH_W2)) {
                if use_gated_shared_direct {
                    self.aot.silu_and_mul_gated_fp16(
                        d_shared_gu.as_ptr(),
                        d_sg_ptr,
                        sg_stride,
                        d_shared_act.as_mut_ptr(),
                        ct as i32,
                        shared_inter as i32,
                        self.stream.raw(),
                    )?;
                } else {
                    self.aot.silu_and_mul_fp16(
                        d_shared_gu.as_ptr(),
                        d_shared_act.as_mut_ptr(),
                        ct as i64,
                        shared_inter as i32,
                        self.stream.raw(),
                    )?;
                }
                cublas.gemm_f16_row_major_nt_on_stream(
                    ct as i32,
                    QWEN4_HIDDEN_SIZE as i32,
                    shared_inter as i32,
                    1.0,
                    d_shared_act.as_ptr(),
                    w_sh2_f16.as_ptr(),
                    0.0,
                    sh_w2_out_ptr,
                    &self.stream,
                )?;
                sh_w2_done = true;
            } else if let Some(w_sh2_fp8) =
                self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_SH_W2))
            {
                if use_gated_shared_direct {
                    self.aot.silu_and_mul_gated_fp16(
                        d_shared_gu.as_ptr(),
                        d_sg_ptr,
                        sg_stride,
                        d_shared_act.as_mut_ptr(),
                        ct as i32,
                        shared_inter as i32,
                        self.stream.raw(),
                    )?;
                } else {
                    self.aot.silu_and_mul_fp16(
                        d_shared_gu.as_ptr(),
                        d_shared_act.as_mut_ptr(),
                        ct as i64,
                        shared_inter as i32,
                        self.stream.raw(),
                    )?;
                }
                dispatch_native_fp8_ring_or_arena(
                    self.fp8_half_ring.as_mut(),
                    (layer_idx, FP8_DENSE_SH_W2),
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    ct,
                    d_shared_act.as_ptr(),
                    w_sh2_fp8,
                    sh_w2_out_ptr,
                    view.in_cuda_graph,
                )?;
                sh_w2_done = true;
            } else if let DenseLinearWeight::Int8W8A8(w2_flat) =
                &self.layers[layer_idx].moe.shared_w2
            {
                if w2_flat.cublaslt_per_ch.is_some()
                    && ct >= 32
                    && cublas.is_int8_tensor_core_available()
                    && self.aot.has_quantize_per_row_i8_fp16()
                    && self.aot.has_dequant_i32_per_row_col_to_fp16()
                {
                    if use_gated_shared_direct {
                        self.aot.silu_and_mul_gated_fp16(
                            d_shared_gu.as_ptr(),
                            d_sg_ptr,
                            sg_stride,
                            d_shared_act.as_mut_ptr(),
                            ct as i32,
                            shared_inter as i32,
                            self.stream.raw(),
                        )?;
                    } else {
                        self.aot.silu_and_mul_fp16(
                            d_shared_gu.as_ptr(),
                            d_shared_act.as_mut_ptr(),
                            ct as i64,
                            shared_inter as i32,
                            self.stream.raw(),
                        )?;
                    }
                    sh_act_ready = true;
                    sh_w2_done = try_dispatch_qwen4_cublaslt_int8_prefill(
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        true,
                        self.cublaslt_int8_scratch_cap_bytes,
                        ct,
                        QWEN4_HIDDEN_SIZE,
                        shared_inter,
                        d_shared_act.as_ptr(),
                        w2_flat,
                        sh_w2_out_ptr,
                    )?;
                }
            }
            if !sh_w2_done {
                let mut fused_i8_done = false;
                if use_gated_shared_direct && !sh_act_ready && !env_dense_int8_fused_prefill_enabled() {
                    if let DenseLinearWeight::Int8W8A8(w2_flat) =
                        &self.layers[layer_idx].moe.shared_w2
                    {
                        let use_fused_silu_i8 = (shared_inter % INT8_GROUP_SIZE) == 0
                            && (ct > 8
                                || self.decode_w8a8
                                || can_use_transposed_tc_int8_m2_8_for_mode(
                                    &self.aot,
                                    ct,
                                    QWEN4_HIDDEN_SIZE,
                                    shared_inter,
                                    w2_flat.bs_is_humming_layout,
                                    self.decode_w8a8,
                                ));
                        if use_fused_silu_i8 {
                            let chunk_m = int8_scratch_chunk_rows(
                                self.int8_act_scratch.cap_elems,
                                shared_inter,
                            );
                            if chunk_m > 0 {
                                let q_ptr =
                                    self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8;
                                let s_ptr =
                                    self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32;
                                let mut m_off = 0usize;
                                while m_off < ct {
                                    let cm = (ct - m_off).min(chunk_m);
                                    let gu_chunk = (d_shared_gu.as_ptr() as *const u8)
                                        .add(m_off * (2 * shared_inter) * 2)
                                        as *const c_void;
                                    let sg_chunk = (d_sg_ptr as *const u8)
                                        .add(m_off * (sg_stride as usize) * 2)
                                        as *const c_void;
                                    let out_chunk = (sh_w2_out_ptr as *mut u8)
                                        .add(m_off * QWEN4_HIDDEN_SIZE * 2)
                                        as *mut c_void;
                                    self.aot.silu_mul_gated_to_int8_g128(
                                        gu_chunk,
                                        sg_chunk,
                                        sg_stride,
                                        q_ptr,
                                        s_ptr as *mut c_void,
                                        cm as i32,
                                        shared_inter as i32,
                                        self.stream.raw(),
                                    )?;
                                    dispatch_w8a8_int8_weight(
                                        &self.aot,
                                        &self.stream,
                                        self.num_sms,
                                        sk_locks_for_m(humming_locks, cm),
                                        cm,
                                        QWEN4_HIDDEN_SIZE,
                                        shared_inter,
                                        q_ptr as *const i8,
                                        s_ptr as *const f32,
                                        w2_flat,
                                        out_chunk,
                                    )?;
                                    m_off += cm;
                                }
                            } else {
                                let (q_ptr, s_ptr, act_mark) = acquire_int8_act_ptrs(
                                    &self.int8_act_scratch,
                                    &mut self.arena,
                                    ct,
                                    shared_inter,
                                )?;
                                let w2_res = (|| -> Result<()> {
                                    self.aot.silu_mul_gated_to_int8_g128(
                                        d_shared_gu.as_ptr(),
                                        d_sg_ptr,
                                        sg_stride,
                                        q_ptr,
                                        s_ptr as *mut c_void,
                                        ct as i32,
                                        shared_inter as i32,
                                        self.stream.raw(),
                                    )?;
                                    dispatch_w8a8_int8_weight(
                                        &self.aot,
                                        &self.stream,
                                        self.num_sms,
                                        sk_locks_for_m(humming_locks, ct),
                                        ct,
                                        QWEN4_HIDDEN_SIZE,
                                        shared_inter,
                                        q_ptr as *const i8,
                                        s_ptr as *const f32,
                                        w2_flat,
                                        sh_w2_out_ptr,
                                    )
                                })();
                                if let Some(m_ck) = act_mark {
                                    self.arena.restore(m_ck);
                                }
                                w2_res?;
                            }
                            fused_i8_done = true;
                        }
                    }
                }
                if !fused_i8_done {
                    if !sh_act_ready {
                        if use_gated_shared_direct {
                            self.aot.silu_and_mul_gated_fp16(
                                d_shared_gu.as_ptr(),
                                d_sg_ptr,
                                sg_stride,
                                d_shared_act.as_mut_ptr(),
                                ct as i32,
                                shared_inter as i32,
                                self.stream.raw(),
                            )?;
                        } else {
                            self.aot.silu_and_mul_fp16(
                                d_shared_gu.as_ptr(),
                                d_shared_act.as_mut_ptr(),
                                ct as i64,
                                shared_inter as i32,
                                self.stream.raw(),
                            )?;
                        }
                    }
                    dispatch_dense_linear_with_prefill(
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        humming_locks,
                        true,
                        ct,
                        QWEN4_HIDDEN_SIZE,
                        shared_inter,
                        d_shared_act.as_ptr(),
                        &self.layers[layer_idx].moe.shared_w2,
                        sh_w2_out_ptr,
                    )?;
                }
            }

            if !use_gated_shared_direct {
                // Legacy path: write `sigmoid(shared_gate) * shared_out` into `local_mlp_ptr`.
                let d_shared_out = d_shared_out_opt.as_ref().unwrap();
                self.aot.moe_scatter_add_shared_fp16(
                    d_shared_out.as_ptr(),
                    d_topk_ids.as_ptr() as *const i32,
                    d_shared_out.as_ptr(),
                    d_sg_ptr,
                    local_mlp_ptr,
                    ct as i64,
                    1,
                    QWEN4_HIDDEN_SIZE as i32,
                    0,
                    0,
                    self.stream.raw(),
                )?;
            }
            prof_end_opt(
                &mut self.profiler,
                &self.runtime,
                &self.stream,
                prof_on,
                t_moe_s,
                PROF_MOE_SHARED,
            )?;
            self.arena.restore(sh_mark);

            let t_moe_r2 =
                prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            let d_fused_ws = self.arena.alloc(fused_ws_full)?;
            let routed_ptrs = match &self.layers[layer_idx].moe.routed {
                MoeRoutedExperts::Nvfp4 {
                    w13_repacked,
                    w13_scale,
                    w13_scale2,
                    w2_repacked,
                    w2_scale,
                    w2_scale2,
                    ..
                } => FusedMoeRoutedPtrs::Nvfp4 {
                    w13_repacked: w13_repacked.as_ptr(),
                    w13_scale: w13_scale.as_ptr(),
                    w13_scale2: w13_scale2.as_ptr() as *const f32,
                    w2_repacked: w2_repacked.as_ptr(),
                    w2_scale: w2_scale.as_ptr(),
                    w2_scale2: w2_scale2.as_ptr() as *const f32,
                },
                MoeRoutedExperts::Int8Group128 {
                    w13_qweight,
                    w13_scale,
                    w13_bs_humming,
                    w2_qweight: Some(w2_qweight),
                    w2_scale: Some(w2_scale),
                    w2_bs_humming,
                    ..
                } if *w13_bs_humming == *w2_bs_humming => {
                    let mut accum_mode = self.moe_prefill_accum_mode;
                    if !*w13_bs_humming {
                        accum_mode |= SM75_INT8_SCALE_RAW_LAYOUT_BIT;
                    }
                    FusedMoeRoutedPtrs::Int8G128 {
                        w13_qweight: w13_qweight.as_ptr() as *const i8,
                        w13_scale: w13_scale.as_ptr() as *const f32,
                        w2_qweight: w2_qweight.as_ptr() as *const i8,
                        w2_scale: w2_scale.as_ptr() as *const f32,
                        accum_mode,
                    }
                }
                _ => FusedMoeRoutedPtrs::Unsupported,
            };

            let ws_ptr = d_fused_ws.as_mut_ptr();
            let ids_ptr = d_topk_ids.as_ptr() as *const i32;
            let weights_ptr = d_topk_weights.as_ptr() as *const f32;
            let fused_rc = match routed_ptrs {
                FusedMoeRoutedPtrs::Nvfp4 {
                    w13_repacked,
                    w13_scale,
                    w13_scale2,
                    w2_repacked,
                    w2_scale,
                    w2_scale2,
                } => {
                    if use_nvfp4_2cta {
                        if mid_hook.is_some() && self.aot.has_moe_nvfp4_2cta_split() {
                            match self.aot.moe_nvfp4_prefill_2cta_fp32_gateup_sm75(
                                mlp_in_ptr,
                                ids_ptr,
                                w13_repacked,
                                w13_scale,
                                w13_scale2,
                                ws_ptr,
                                fused_ws_full,
                                ct as i32,
                                QWEN4_HIDDEN_SIZE as i32,
                                local_inter as i32,
                                num_local as i32,
                                expert_start as i32,
                                top_k as i32,
                                self.stream.raw(),
                            ) {
                                Ok(()) => {
                                    if let Some(hook) = mid_hook.as_deref_mut() {
                                        hook(self)?;
                                    }
                                    self.aot.moe_nvfp4_prefill_2cta_fp32_down_sm75(
                                        weights_ptr,
                                        w2_repacked,
                                        w2_scale,
                                        w2_scale2,
                                        local_mlp_ptr,
                                        ws_ptr,
                                        fused_ws_full,
                                        ct as i32,
                                        QWEN4_HIDDEN_SIZE as i32,
                                        local_inter as i32,
                                        num_local as i32,
                                        top_k as i32,
                                        SM75_MOE_PREFILL_DEFAULT_DOWN_BAND_NTILES,
                                        self.stream.raw(),
                                    )
                                }
                                Err(e) => Err(e),
                            }
                        } else {
                            self.aot.moe_nvfp4_prefill_2cta_fp32_sm75(
                                mlp_in_ptr,
                                ids_ptr,
                                weights_ptr,
                                w13_repacked,
                                w13_scale,
                                w13_scale2,
                                w2_repacked,
                                w2_scale,
                                w2_scale2,
                                local_mlp_ptr,
                                ws_ptr,
                                fused_ws_full,
                                ct as i32,
                                QWEN4_HIDDEN_SIZE as i32,
                                local_inter as i32,
                                num_local as i32,
                                expert_start as i32,
                                top_k as i32,
                                SM75_MOE_PREFILL_DEFAULT_DOWN_BAND_NTILES,
                                self.stream.raw(),
                            )
                        }
                    } else if mid_hook.is_some() && self.aot.has_moe_prefill_fused_split() {
                        match self.aot.moe_prefill_fused_gateup_sm75(
                            mlp_in_ptr,
                            ids_ptr,
                            w13_repacked,
                            w13_scale,
                            w13_scale2,
                            ws_ptr,
                            fused_ws_full,
                            ct as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            local_inter as i32,
                            num_local as i32,
                            expert_start as i32,
                            top_k as i32,
                            SM75_MOE_PREFILL_QUANT_NVFP4,
                            moe_accum_mode,
                            self.stream.raw(),
                        ) {
                            Ok(()) => {
                                if let Some(hook) = mid_hook.as_deref_mut() {
                                    hook(self)?;
                                }
                                self.aot.moe_prefill_fused_down_sm75(
                                    weights_ptr,
                                    w2_repacked,
                                    w2_scale,
                                    w2_scale2,
                                    local_mlp_ptr,
                                    ws_ptr,
                                    fused_ws_full,
                                    ct as i32,
                                    QWEN4_HIDDEN_SIZE as i32,
                                    local_inter as i32,
                                    num_local as i32,
                                    top_k as i32,
                                    SM75_MOE_PREFILL_QUANT_NVFP4,
                                    moe_accum_mode,
                                    SM75_MOE_PREFILL_DEFAULT_DOWN_BAND_NTILES,
                                    self.stream.raw(),
                                )
                            }
                            Err(e) => Err(e),
                        }
                    } else {
                        self.aot.moe_prefill_fused_sm75(
                            mlp_in_ptr,
                            ids_ptr,
                            weights_ptr,
                            w13_repacked,
                            w13_scale,
                            w13_scale2,
                            w2_repacked,
                            w2_scale,
                            w2_scale2,
                            local_mlp_ptr,
                            ws_ptr,
                            fused_ws_full,
                            ct as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            local_inter as i32,
                            num_local as i32,
                            expert_start as i32,
                            top_k as i32,
                            SM75_MOE_PREFILL_QUANT_NVFP4,
                            moe_accum_mode,
                            SM75_MOE_PREFILL_DEFAULT_DOWN_BAND_NTILES,
                            self.stream.raw(),
                        )
                    }
                }
                FusedMoeRoutedPtrs::Int8G128 {
                    w13_qweight,
                    w13_scale,
                    w2_qweight,
                    w2_scale,
                    accum_mode,
                } => {
                    if mid_hook.is_some() && self.aot.has_moe_int8_g128_split() {
                        match self.aot.moe_prefill_fused_int8_g128_gateup_sm75(
                            mlp_in_ptr,
                            ids_ptr,
                            w13_qweight,
                            w13_scale,
                            ws_ptr,
                            fused_ws_full,
                            ct as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            local_inter as i32,
                            num_local as i32,
                            expert_start as i32,
                            top_k as i32,
                            accum_mode,
                            self.stream.raw(),
                        ) {
                            Ok(()) => {
                                if let Some(hook) = mid_hook.as_deref_mut() {
                                    hook(self)?;
                                }
                                self.aot.moe_prefill_fused_int8_g128_down_sm75(
                                    weights_ptr,
                                    w2_qweight,
                                    w2_scale,
                                    local_mlp_ptr,
                                    ws_ptr,
                                    fused_ws_full,
                                    ct as i32,
                                    QWEN4_HIDDEN_SIZE as i32,
                                    local_inter as i32,
                                    num_local as i32,
                                    top_k as i32,
                                    accum_mode,
                                    SM75_MOE_PREFILL_DEFAULT_DOWN_BAND_NTILES,
                                    self.stream.raw(),
                                )
                            }
                            Err(e) => Err(e),
                        }
                    } else {
                        self.aot.moe_prefill_fused_int8_g128_sm75(
                            mlp_in_ptr,
                            ids_ptr,
                            weights_ptr,
                            w13_qweight,
                            w13_scale,
                            w2_qweight,
                            w2_scale,
                            local_mlp_ptr,
                            ws_ptr,
                            fused_ws_full,
                            ct as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            local_inter as i32,
                            num_local as i32,
                            expert_start as i32,
                            top_k as i32,
                            accum_mode,
                            SM75_MOE_PREFILL_DEFAULT_DOWN_BAND_NTILES,
                            self.stream.raw(),
                        )
                    }
                }
                FusedMoeRoutedPtrs::Unsupported => Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    op: "sm75_moe_prefill_fused_int8_g128_sm75",
                }),
            };
            match fused_rc {
                Ok(()) => {
                    prof_end_opt(
                        &mut self.profiler,
                        &self.runtime,
                        &self.stream,
                        prof_on,
                        t_moe_r2,
                        PROF_MOE_ROUTED,
                    )?;
                    self.arena.restore(fmark);
                    return Ok(());
                }
                Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    ..
                }) => {
                    self.arena.restore(fmark);
                }
                Err(err) => {
                    self.arena.restore(fmark);
                    return Err(err);
                }
            }
        }
        let moe = &self.layers[layer_idx].moe;
        let moe_has_weighted_scatter_prefill = allow_prefill_fast
            && self.aot.has_moe_scatter_add_weighted_compact_fp16()
            && matches!(
                &moe.routed,
                MoeRoutedExperts::Int8Group128 {
                    w2_qweight: Some(_),
                    w2_scale: Some(_),
                    fallback_w2_fp16,
                    ..
                } if fallback_w2_fp16.is_empty()
            );
        // P0-2 buffer lifetime reuse on Prefill (`!in_cuda_graph && has_prefill && T >= 32`):
        // - `d_w2_out` aliases `d_a_compact` (disjoint lifetimes: `d_a_compact` ends after `w13`)
        // - `d_act` is omitted when `use_fused_silu_int8`
        // - `d_act_q`/`d_act_s` reuse `d_a_q`/`d_a_s` (disjoint lifetimes)
        // - `d_w2_raw` is omitted when `use_weighted_compact_scatter`
        let extra_i8_compact_bytes = match &moe.routed {
            MoeRoutedExperts::Nvfp4 { .. } => 0usize,
            MoeRoutedExperts::Int8Group128 { .. } if allow_prefill_fast => {
                let w2_raw_b = if moe_has_weighted_scatter_prefill {
                    0
                } else {
                    QWEN4_HIDDEN_SIZE * 2
                };
                w2_raw_b + QWEN4_HIDDEN_SIZE + 128
            }
            MoeRoutedExperts::Int8Group128 { .. } => {
                QWEN4_HIDDEN_SIZE * 2 + QWEN4_HIDDEN_SIZE + local_inter + 128
            }
        };
        let per_compact_bytes = if allow_prefill_fast {
            let d_act_b = if moe_is_int8_fused_prefill {
                0
            } else {
                local_inter * 2
            };
            // `d_w2_out` reuses `d_a_compact` on Prefill!
            (QWEN4_HIDDEN_SIZE + 2 * local_inter) * 2 + d_act_b + 16 + extra_i8_compact_bytes
        } else {
            (QWEN4_HIDDEN_SIZE + 2 * local_inter + local_inter + QWEN4_HIDDEN_SIZE) * 2
                + 16
                + extra_i8_compact_bytes
        };
        let per_tok_fixed_bytes = (257 + 3 * shared_inter + QWEN4_HIDDEN_SIZE) * 2 + top_k * 16;
        let avail_bytes = self.arena.remaining_bytes().saturating_sub(16 * 1024 * 1024);
        let full_routes = total_tokens * top_k;
        // P0-2: Remove bogus `+ num_local * bm` padding from unpadded `compact_cap` on Prefill
        // (preserving full 2x EP load-imbalance safety margin -> zero dropped routes!).
        let full_compact_cap = if full_routes <= 4096 {
            full_routes
        } else if allow_prefill_fast {
            ((full_routes / self.ep) * 2 + 512).min(full_routes)
        } else {
            ((full_routes / self.ep) * 2 + num_local * bm + 256).min(full_routes)
        };
        let full_est = total_tokens * per_tok_fixed_bytes
            + full_compact_cap * per_compact_bytes
            + num_local * bm * 8;
        let moe_chunk = if full_est <= avail_bytes || view.in_cuda_graph {
            total_tokens
        } else {
            let routes_per_tok = if self.ep > 1 {
                (top_k * 2).div_ceil(self.ep).min(top_k)
            } else {
                top_k
            };
            let per_tok_total = per_tok_fixed_bytes + routes_per_tok * per_compact_bytes;
            let overhead = if allow_prefill_fast {
                512 * per_compact_bytes + num_local * bm * 8
            } else {
                (num_local * bm + 256) * per_compact_bytes
            };
            ((avail_bytes.saturating_sub(overhead)) / per_tok_total.max(1)).clamp(64, total_tokens)
        };

        let mut chunk_start = 0usize;
        while chunk_start < total_tokens {
            let ct = (total_tokens - chunk_start).min(moe_chunk);
            let cmark = self.arena.checkpoint();
            let ct_routes = ct * top_k;
            let use_skinny_nvfp4 = ct <= (SM75_SKINNY_MOE_MAX_M_V0220 as usize).max(32)
                && top_k <= 16
                && (local_inter % 32) == 0
                && (QWEN4_HIDDEN_SIZE % 32) == 0
                && self.aot.has_skinny_moe_nvfp4()
                && matches!(
                    &moe.routed,
                    MoeRoutedExperts::Nvfp4 {
                        w13_vec4: Some(_),
                        w13_scale_vec4: Some(_),
                        w2_vec4: Some(_),
                        w2_scale_vec4: Some(_),
                        ..
                    }
                );
            // F02 sweet spot measured on 4xT10: `ct <= 2` (`C=1..2`) wins on Skinny W8A16 GEMV
            // (`106.6 vs 103.1 tok/s`, zero act quant & zero bm=16 pad), whereas `ct >= 3` (`C=4+`)
            // wins on Tensor Core Humming INT8 (`w13 sk=1` + fused `silu_mul_to_int8` + fused scatter).
            let use_skinny_int8 = ct <= 2
                && ct_routes <= 128
                && self.aot.has_skinny_moe_int8_g128_w8a16()
                && (QWEN4_HIDDEN_SIZE % INT8_GROUP_SIZE) == 0
                && (local_inter % INT8_GROUP_SIZE) == 0
                && (2 * local_inter) % 64 == 0
                && matches!(
                    &moe.routed,
                    MoeRoutedExperts::Int8Group128 {
                        w13_bs_humming: true,
                        w2_qweight: Some(_),
                        w2_scale: Some(_),
                        w2_bs_humming: true,
                        fallback_w13_fp16,
                        fallback_w2_fp16,
                        ..
                    } if fallback_w13_fp16.is_empty() && fallback_w2_fp16.is_empty()
                );
            // F02 + Contract C-106: `ct_bm = 8` for `ct <= 8` (100% unchanged Decode CUDA Graph!),
            // `ct_bm = 16` for `ct in 9..=32` (56-SM `skinny_moe_nvfp4` v0.2.2.0 `SPLIT_U=3`,
            // covering DFlash2-7 `C=4 (toks=32)`!); `ct_bm = 1` for Skinny INT8; `64` for prefill.
            let ct_bm: usize = if use_skinny_nvfp4 {
                if ct <= 8 {
                    8
                } else {
                    16
                }
            } else if use_skinny_int8 {
                1
            } else if (ct_routes >= 257 || ct >= 32) && self.humming_prefill_bm64_ok {
                64
            } else {
                16
            };
            let compact_cap = if ct_routes <= 4096 {
                ct_routes
            } else if allow_prefill_fast {
                ((ct_routes / self.ep) * 2 + 512).min(ct_routes)
            } else {
                ((ct_routes / self.ep) * 2 + num_local * ct_bm + 256).min(ct_routes)
            };
            let max_padded = compact_cap + num_local * ct_bm;
            let max_blocks = max_padded.div_ceil(ct_bm);

            let mlp_in_ptr = (d_block_in.as_ptr() as *const u8)
                .add(chunk_start * QWEN4_HIDDEN_SIZE * 2)
                as *const c_void;
            let local_mlp_ptr = (d_local_mlp_out.as_mut_ptr() as *mut u8)
                .add(chunk_start * QWEN4_HIDDEN_SIZE * 2)
                as *mut c_void;

            let use_weighted_compact_scatter = !use_skinny_nvfp4
                && !use_skinny_int8
                && self.aot.has_moe_scatter_add_weighted_compact_fp16()
                && matches!(
                    &moe.routed,
                    MoeRoutedExperts::Int8Group128 {
                        w2_qweight: Some(_),
                        w2_scale: Some(_),
                        fallback_w2_fp16,
                        ..
                    } if fallback_w2_fp16.is_empty()
                );
            let use_gated_direct_nonfused = use_gated_shared_direct
                && use_weighted_compact_scatter
                && !use_skinny_nvfp4
                && !use_skinny_int8;
            let use_strided_router_nonfused = use_gated_direct_nonfused
                && ct > 1
                && router_has_padded_stride
                && alpha_max <= 0.0f32
                && top_k == 8;

            // Router logits + shared gate (1 fused GEMV on `ct == 1`, or #4A HMMA-aligned
            // `[ct, 264, 2048]` GEMM + strided topk_softmax on Path 2 non-fused `ct > 1`!).
            let t_moe_r = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            let d_topk_weights = self.arena.alloc_typed::<f32>(ct_routes)?;
            let d_topk_ids = self.arena.alloc_typed::<i32>(ct_routes)?;
            let (d_shared_gate_ptr, sg_stride): (*const c_void, i32) =
                if use_strided_router_nonfused {
                    let d_rs = self.arena.alloc(ct * router_stride * 2)?;
                    linear_f16_nt(
                        cublas,
                        &self.aot,
                        &self.stream,
                        ct,
                        router_stride,
                        QWEN4_HIDDEN_SIZE,
                        mlp_in_ptr,
                        moe.router_and_shared_gate.as_ptr(),
                        d_rs.as_mut_ptr(),
                    )?;
                    self.aot.topk_softmax_strided_fp16(
                        d_rs.as_ptr(),
                        router_stride as i32,
                        d_topk_weights.as_mut_ptr() as *mut c_void,
                        d_topk_ids.as_mut_ptr() as *mut i32,
                        ct as i32,
                        256,
                        top_k as i32,
                        1,
                        self.stream.raw(),
                    )?;
                    (
                        (d_rs.as_ptr() as *const u8).add(256 * 2) as *const c_void,
                        router_stride as i32,
                    )
                } else {
                    let (d_router_ptr, d_sg_ptr) = if ct == 1 {
                        let d_rs = self.arena.alloc(257 * 2)?;
                        linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            1,
                            257,
                            QWEN4_HIDDEN_SIZE,
                            mlp_in_ptr,
                            moe.router_and_shared_gate.as_ptr(),
                            d_rs.as_mut_ptr(),
                        )?;
                        let base = d_rs.as_ptr() as *const u8;
                        (base as *const c_void, base.add(256 * 2) as *const c_void)
                    } else {
                        let d_r = self.arena.alloc(ct * 256 * 2)?;
                        let d_sg = self.arena.alloc(ct * 2)?;
                        let w_base = moe.router_and_shared_gate.as_ptr() as *const u8;
                        linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            ct,
                            256,
                            QWEN4_HIDDEN_SIZE,
                            mlp_in_ptr,
                            w_base as *const c_void,
                            d_r.as_mut_ptr(),
                        )?;
                        linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            ct,
                            1,
                            QWEN4_HIDDEN_SIZE,
                            mlp_in_ptr,
                            w_base.add(256 * QWEN4_HIDDEN_SIZE * 2) as *const c_void,
                            d_sg.as_mut_ptr(),
                        )?;
                        (d_r.as_ptr(), d_sg.as_ptr())
                    };
                    let topk_args = Sm75TopkSoftmaxArgs {
                        gating_output: d_router_ptr,
                        topk_weights: d_topk_weights.as_mut_ptr() as *mut f32,
                        topk_ids: d_topk_ids.as_mut_ptr(),
                        num_tokens: ct as i64,
                        num_experts: 256,
                        top_k: top_k as i32,
                        k_train: 8,
                        gate_dtype: Sm75DType::F16 as i32,
                        id_dtype: Sm75DType::I32 as i32,
                        alpha_max,
                    };
                    self.aot
                        .topk_softmax_token_alpha(&topk_args, self.stream.raw())?;
                    (d_sg_ptr, 1i32)
                };

            let d_sorted_ids = self.arena.alloc_typed::<u32>(max_padded)?;
            let d_expert_ids = self.arena.alloc_typed::<u32>(max_blocks)?;
            let d_num_padded = self.arena.alloc_typed::<u32>(1)?;
            let d_num_local_routes = self.arena.alloc_typed::<u32>(1)?;
            let d_token_compact_slots = self.arena.alloc_typed::<i32>(ct_routes)?;
            let d_compact_src_tokens = self.arena.alloc_typed::<i32>(compact_cap)?;
            let d_compact_weights = self.arena.alloc_typed::<f32>(compact_cap)?;
            let align_ws_ptr = if ct_routes > 2048 {
                self.arena.alloc_typed::<u32>(3 * num_local)?.as_mut_ptr() as *mut u32
            } else {
                std::ptr::null_mut()
            };

            let skip_d_act_prefill =
                allow_prefill_fast && !use_skinny_nvfp4 && !use_skinny_int8 && moe_is_int8_fused_prefill;
            let d_act_opt = if skip_d_act_prefill {
                None
            } else {
                Some(self.arena.alloc(compact_cap * local_inter * 2)?)
            };
            let d_act_mut_ptr = d_act_opt
                .as_ref()
                .map(|b| b.as_mut_ptr())
                .unwrap_or(std::ptr::null_mut());
            let d_act_ptr = d_act_mut_ptr as *const c_void;
            let d_shared_gu = self.arena.alloc(ct * (2 * shared_inter) * 2)?;
            let d_shared_act = self.arena.alloc(ct * shared_inter * 2)?;
            let d_shared_out_opt = if use_gated_direct_nonfused {
                None
            } else {
                Some(self.arena.alloc(ct * QWEN4_HIDDEN_SIZE * 2)?)
            };
            let d_shared_out_mut_ptr = d_shared_out_opt
                .as_ref()
                .map_or(local_mlp_ptr, |b| b.as_mut_ptr());
            let d_shared_out_ptr = d_shared_out_mut_ptr as *const c_void;
            if use_skinny_int8 {
                // Fill unused tail rows `cid >= num_local_routes` with sentinel `-1` so
                // `skinny_moe_int8_g128_w8a16` skips them immediately (zero DRAM read, zero NaN, graph-safe).
                self.runtime.memcpy_d2d_async(
                    d_expert_ids.as_mut_ptr(),
                    self.d_neg_one_i32.as_ptr(),
                    compact_cap * 4,
                    &self.stream,
                )?;
            }
            if use_skinny_int8 || use_weighted_compact_scatter {
                // Zero `d_compact_weights` so any unused compact row `cid >= num_local_routes`
                // has weight `0.0f` and is skipped safely by weighted scatter-add (100% graph safe).
                self.runtime.memset_zero_async(
                    d_compact_weights.as_mut_ptr(),
                    compact_cap * 4,
                    &self.stream,
                )?;
            }

            self.aot.moe_align_ep_compact(
                d_topk_ids.as_ptr() as *const i32,
                d_topk_weights.as_ptr() as *const f32,
                d_sorted_ids.as_mut_ptr() as *mut u32,
                d_expert_ids.as_mut_ptr() as *mut u32,
                d_num_padded.as_mut_ptr() as *mut u32,
                d_num_local_routes.as_mut_ptr() as *mut u32,
                d_token_compact_slots.as_mut_ptr() as *mut i32,
                d_compact_src_tokens.as_mut_ptr() as *mut i32,
                d_compact_weights.as_mut_ptr() as *mut f32,
                align_ws_ptr,
                ct as i32,
                top_k as i32,
                expert_start as i32,
                num_local as i32,
                ct_bm as i32,
                compact_cap as i32,
                self.stream.raw(),
            )?;

            if use_skinny_nvfp4 {
                // W2 `§11r` Skinny NVFP4 MoE (`M <= 8`): eliminates Humming `bm=16` padding
                // AND 4 launches/layer (`gather`, `w13`, `silu_mul`, `scatter_add`)!
                if let MoeRoutedExperts::Nvfp4 {
                    w13_scale2,
                    w2_scale2,
                    w13_vec4: Some(w13_v4),
                    w13_scale_vec4: Some(w13_sv4),
                    w2_vec4: Some(w2_v4),
                    w2_scale_vec4: Some(w2_sv4),
                    ..
                } = &moe.routed
                {
                    self.aot.skinny_moe_nvfp4_w13_swiglu(
                        mlp_in_ptr,
                        w13_v4.as_ptr(),
                        w13_sv4.as_ptr(),
                        w13_scale2.as_ptr() as *const f32,
                        d_sorted_ids.as_ptr() as *const u32,
                        d_expert_ids.as_ptr() as *const u32,
                        d_num_padded.as_ptr() as *const u32,
                        d_compact_src_tokens.as_ptr() as *const i32,
                        d_act_mut_ptr,
                        max_blocks as i32,
                        ct_bm as i32,
                        compact_cap as i32,
                        num_local as i32,
                        local_inter as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        self.stream.raw(),
                    )?;
                    prof_end_opt(
                        &mut self.profiler,
                        &self.runtime,
                        &self.stream,
                        prof_on,
                        t_moe_r,
                        PROF_MOE_ROUTED,
                    )?;

                    let t_moe_s = prof_begin_opt(
                        &mut self.profiler,
                        &self.runtime,
                        &self.stream,
                        prof_on,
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
                        ct,
                        2 * shared_inter,
                        QWEN4_HIDDEN_SIZE,
                        mlp_in_ptr,
                        &moe.shared_w13,
                        d_shared_gu.as_mut_ptr(),
                    )?;
                    if let DenseLinearWeight::Int8W8A8(w2_flat) = &moe.shared_w2 {
                        let use_fused_silu_i8 = (shared_inter % INT8_GROUP_SIZE) == 0
                            && (ct > 8
                                || self.decode_w8a8
                                || can_use_transposed_tc_int8_m2_8_for_mode(
                                    &self.aot,
                                    ct,
                                    QWEN4_HIDDEN_SIZE,
                                    shared_inter,
                                    w2_flat.bs_is_humming_layout,
                                    self.decode_w8a8,
                                ));
                        if use_fused_silu_i8 {
                            let (q_ptr, s_ptr, act_mark) = acquire_int8_act_ptrs(
                                &self.int8_act_scratch,
                                &mut self.arena,
                                ct,
                                shared_inter,
                            )?;
                            let w2_res = (|| -> Result<()> {
                                self.aot.silu_mul_to_int8_g128(
                                    d_shared_gu.as_ptr(),
                                    q_ptr,
                                    s_ptr,
                                    ct as i32,
                                    shared_inter as i32,
                                    self.stream.raw(),
                                )?;
                                dispatch_w8a8_int8_weight(
                                    &self.aot,
                                    &self.stream,
                                    self.num_sms,
                                    sk_locks_for_m(humming_locks, ct),
                                    ct,
                                    QWEN4_HIDDEN_SIZE,
                                    shared_inter,
                                    q_ptr as *const i8,
                                    s_ptr as *const f32,
                                    w2_flat,
                                    d_shared_out_mut_ptr,
                                )
                            })();
                            if let Some(m_ck) = act_mark {
                                self.arena.restore(m_ck);
                            }
                            w2_res?;
                        } else {
                            self.aot.silu_and_mul_fp16(
                                d_shared_gu.as_ptr(),
                                d_shared_act.as_mut_ptr(),
                                ct as i64,
                                shared_inter as i32,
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
                                ct,
                                QWEN4_HIDDEN_SIZE,
                                shared_inter,
                                d_shared_act.as_ptr(),
                                &moe.shared_w2,
                                d_shared_out_mut_ptr,
                            )?;
                        }
                    } else {
                        self.aot.silu_and_mul_fp16(
                            d_shared_gu.as_ptr(),
                            d_shared_act.as_mut_ptr(),
                            ct as i64,
                            shared_inter as i32,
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
                            ct,
                            QWEN4_HIDDEN_SIZE,
                            shared_inter,
                            d_shared_act.as_ptr(),
                            &moe.shared_w2,
                            d_shared_out_mut_ptr,
                        )?;
                    }

                    self.aot.skinny_moe_nvfp4_w2_shared_reduce(
                        d_act_ptr,
                        w2_v4.as_ptr(),
                        w2_sv4.as_ptr(),
                        w2_scale2.as_ptr() as *const f32,
                        d_sorted_ids.as_ptr() as *const u32,
                        d_expert_ids.as_ptr() as *const u32,
                        d_num_padded.as_ptr() as *const u32,
                        d_compact_src_tokens.as_ptr() as *const i32,
                        d_compact_weights.as_ptr() as *const f32,
                        d_shared_out_ptr,
                        d_shared_gate_ptr,
                        local_mlp_ptr,
                        ct as i32,
                        top_k as i32,
                        max_blocks as i32,
                        ct_bm as i32,
                        compact_cap as i32,
                        num_local as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        local_inter as i32,
                        self.stream.raw(),
                    )?;
                    prof_end_opt(
                        &mut self.profiler,
                        &self.runtime,
                        &self.stream,
                        prof_on,
                        t_moe_s,
                        PROF_MOE_SHARED,
                    )?;
                }
                self.arena.restore(cmark);
                chunk_start += ct;
                continue;
            }

            let d_a_compact = self.arena.alloc(compact_cap * QWEN4_HIDDEN_SIZE * 2)?;
            let d_w13_out = self.arena.alloc(compact_cap * (2 * local_inter) * 2)?;
            // P0-2: On Prefill (`allow_prefill_fast`), `d_w2_out` aliases `d_a_compact`
            // (strictly disjoint lifetimes: `d_a_compact` is never read after `w13`!),
            // saving `4,096 B/row` (69-86 MiB) with zero extra kernels!
            let d_w2_out_owned = if allow_prefill_fast && !use_skinny_int8 {
                None
            } else {
                Some(self.arena.alloc(compact_cap * QWEN4_HIDDEN_SIZE * 2)?)
            };
            let d_w2_out_mut_ptr = d_w2_out_owned
                .as_ref()
                .map(|b| b.as_mut_ptr())
                .unwrap_or_else(|| d_a_compact.as_mut_ptr());
            let d_w2_out_ptr = d_w2_out_mut_ptr as *const c_void;

            self.aot.moe_gather_compact_fp16(
                mlp_in_ptr,
                d_compact_src_tokens.as_ptr() as *const i32,
                d_num_local_routes.as_ptr() as *const u32,
                d_a_compact.as_mut_ptr(),
                compact_cap as i32,
                QWEN4_HIDDEN_SIZE as i32,
                self.stream.raw(),
            )?;

            match &moe.routed {
                MoeRoutedExperts::Nvfp4 {
                    w13_repacked,
                    w13_scale,
                    w13_scale2,
                    w2_repacked,
                    w2_scale,
                    w2_scale2,
                    ..
                } => {
                    // R1A-5A: Keep Humming SM75 AOT NVFP4 w13 Stream-K (`sk=1`) strictly for decode
                    // (`ct <= 16`) so `ct=54..127` prefill uses deterministic `sk=0` (no unzeroed-arena error).
                    let w13_args = Sm75HummingGemmArgs {
                        a: d_a_compact.as_ptr(),
                        b: w13_repacked.as_ptr(),
                        c: d_w13_out.as_mut_ptr(),
                        bs: w13_scale.as_ptr(),
                        bs2: w13_scale2.as_ptr(),
                        sorted_ids: d_sorted_ids.as_ptr() as *const u32,
                        expert_ids: d_expert_ids.as_ptr() as *const u32,
                        num_tokens_padded: d_num_padded.as_ptr() as *const u32,
                        expert_layout: std::ptr::null(),
                        routed_scale: std::ptr::null(),
                        locks: self.humming_locks.raw_mut_ptr() as *mut i32,
                        shape_m: compact_cap as u32,
                        shape_n: (2 * local_inter) as u32,
                        shape_k: QWEN4_HIDDEN_SIZE as u32,
                        num_experts: num_local as u32,
                        top_k: 1,
                        num_sms: self.num_sms,
                        gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                        weight_dtype: Sm75HummingWeightDType::Nvfp4E2M1 as i32,
                        use_routed_scale: 0,
                        use_stream_k: if ct <= 32 { 1 } else { 0 },
                    };
                    self.aot
                        .humming_gemm_bm(&w13_args, ct_bm as u32, self.stream.raw())?;

                    self.aot.silu_and_mul_compact_fp16(
                        d_w13_out.as_ptr(),
                        d_act_mut_ptr,
                        d_num_local_routes.as_ptr() as *const u32,
                        compact_cap as i32,
                        local_inter as i32,
                        self.stream.raw(),
                    )?;

                    // Deterministic Humming SM75 AOT NVFP4 w2 (`routed_scale = compact_weights`, `use_stream_k = 0`).
                    let w2_args = Sm75HummingGemmArgs {
                        a: d_act_ptr,
                        b: w2_repacked.as_ptr(),
                        c: d_w2_out_mut_ptr,
                        bs: w2_scale.as_ptr(),
                        bs2: w2_scale2.as_ptr(),
                        sorted_ids: d_sorted_ids.as_ptr() as *const u32,
                        expert_ids: d_expert_ids.as_ptr() as *const u32,
                        num_tokens_padded: d_num_padded.as_ptr() as *const u32,
                        expert_layout: std::ptr::null(),
                        routed_scale: d_compact_weights.as_ptr(),
                        locks: self.humming_locks.raw_mut_ptr() as *mut i32,
                        shape_m: compact_cap as u32,
                        shape_n: QWEN4_HIDDEN_SIZE as u32,
                        shape_k: local_inter as u32,
                        num_experts: num_local as u32,
                        top_k: 1,
                        num_sms: self.num_sms,
                        gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                        weight_dtype: Sm75HummingWeightDType::Nvfp4E2M1 as i32,
                        use_routed_scale: 1,
                        use_stream_k: 0,
                    };
                    self.aot
                        .humming_gemm_bm(&w2_args, ct_bm as u32, self.stream.raw())?;
                }
                MoeRoutedExperts::Int8Group128 {
                    w13_qweight,
                    w13_scale,
                    w13_bs_humming: _,
                    w2_qweight,
                    w2_scale,
                    w2_bs_humming: _,
                    fallback_w13_fp16,
                    fallback_w2_fp16,
                    w2_fp16_only,
                } => {
                    if use_skinny_int8 {
                        // F02 Skinny MoE INT8 W8A16 (`ct <= 8`): ZERO activation quantization,
                        // fused routed scale on `w2` directly into `d_w2_out` (ZERO `d_w2_raw` / `hc_pre_mix`).
                        let (w2_q, w2_s) = (
                            w2_qweight.as_ref().unwrap(),
                            w2_scale.as_ref().unwrap(),
                        );
                        self.aot.skinny_moe_int8_g128_w8a16(
                            d_a_compact.as_ptr(),
                            w13_qweight.as_ptr(),
                            w13_scale.as_ptr(),
                            d_expert_ids.as_ptr() as *const i32,
                            std::ptr::null(),
                            d_w13_out.as_mut_ptr(),
                            compact_cap as i32,
                            (2 * local_inter) as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            num_local as i32,
                            self.stream.raw(),
                        )?;
                        self.aot.silu_and_mul_compact_fp16(
                            d_w13_out.as_ptr(),
                            d_act_mut_ptr,
                            d_num_local_routes.as_ptr() as *const u32,
                            compact_cap as i32,
                            local_inter as i32,
                            self.stream.raw(),
                        )?;
                        self.aot.skinny_moe_int8_g128_w8a16(
                            d_act_ptr,
                            w2_q.as_ptr(),
                            w2_s.as_ptr(),
                            d_expert_ids.as_ptr() as *const i32,
                            d_compact_weights.as_ptr() as *const f32,
                            d_w2_out_mut_ptr,
                            compact_cap as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            local_inter as i32,
                            num_local as i32,
                            self.stream.raw(),
                        )?;
                    } else {
                        // Qwen4-35B-A3B-FP8: Humming `m8n8k16` MoE Indexed `W8A8` (`gemm_kind = 1`)
                        // with F02 `sk=1` on `w13` (`compact_cap <= 256`), fused `silu_mul_to_int8_g128`,
                        // and fused `moe_scatter_add_weighted_compact_fp16` (eliminating `d_w2_raw` + `hc_pre_mix`).
                        let i8_mark = self.arena.checkpoint();
                        let d_a_q = self.arena.alloc((compact_cap * QWEN4_HIDDEN_SIZE).max(16))?;
                        let d_a_s = self.arena.alloc_typed::<f32>(
                            (compact_cap * (QWEN4_HIDDEN_SIZE / INT8_GROUP_SIZE)).max(1),
                        )?;
                        self.aot.quantize_dynamic_group128_fp16_to_int8(
                            d_a_compact.as_ptr(),
                            d_a_q.as_mut_ptr() as *mut i8,
                            d_a_s.as_mut_ptr() as *mut f32,
                            compact_cap as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            self.stream.raw(),
                        )?;

                        let try_w13_sk = compact_cap <= 256 && !humming_locks.is_null();
                        let mut w13_i8_args = Sm75HummingInt8GemmArgs {
                            a: d_a_q.as_ptr() as *const i8,
                            as_: d_a_s.as_ptr() as *const f32,
                            b: w13_qweight.as_ptr() as *const i8,
                            c: d_w13_out.as_mut_ptr(),
                            bs: w13_scale.as_ptr() as *const f32,
                            sorted_ids: d_sorted_ids.as_ptr() as *const u32,
                            expert_ids: d_expert_ids.as_ptr() as *const u32,
                            num_tokens_padded: d_num_padded.as_ptr() as *const u32,
                            expert_layout: std::ptr::null(),
                            routed_scale: std::ptr::null(),
                            locks: if try_w13_sk {
                                humming_locks
                            } else {
                                std::ptr::null_mut()
                            },
                            shape_m: compact_cap as u32,
                            shape_n: (2 * local_inter) as u32,
                            shape_k: QWEN4_HIDDEN_SIZE as u32,
                            num_experts: num_local as u32,
                            top_k: 1,
                            num_sms: self.num_sms,
                            gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                            use_routed_scale: 0,
                            use_stream_k: i32::from(try_w13_sk),
                            preferred_block_m: ct_bm as u32,
                        };
                        match self
                            .aot
                            .humming_gemm_int8_group128(&w13_i8_args, self.stream.raw())
                        {
                            Ok(()) => {}
                            Err(Sm75Error::AotKernel {
                                status: SM75_ERR_UNSUPPORTED,
                                ..
                            }) if try_w13_sk => {
                                w13_i8_args.use_stream_k = 0;
                                w13_i8_args.locks = std::ptr::null_mut();
                                self.aot.humming_gemm_int8_group128(
                                    &w13_i8_args,
                                    self.stream.raw(),
                                )?;
                            }
                            Err(err) => return Err(err),
                        }

                        // Optional exact FP16 overwrite for any w13 expert that failed SQNR gate.
                        let mut host_route_map: Option<(Vec<i32>, Vec<i32>, Vec<f32>)> = None;
                        if !fallback_w13_fp16.is_empty()
                            || !fallback_w2_fp16.is_empty()
                            || w2_fp16_only.is_some()
                        {
                            let mut h_ids = vec![0i32; ct_routes];
                            let mut h_cslots = vec![-1i32; ct_routes];
                            let mut h_cweights = vec![0.0f32; compact_cap];
                            self.runtime.memcpy_d2h_async(
                                bytemuck::cast_slice_mut(&mut h_ids),
                                d_topk_ids.as_ptr(),
                                &self.stream,
                            )?;
                            self.runtime.memcpy_d2h_async(
                                bytemuck::cast_slice_mut(&mut h_cslots),
                                d_token_compact_slots.as_ptr(),
                                &self.stream,
                            )?;
                            self.runtime.memcpy_d2h_async(
                                bytemuck::cast_slice_mut(&mut h_cweights),
                                d_compact_weights.as_ptr(),
                                &self.stream,
                            )?;
                            self.stream.synchronize()?;
                            host_route_map = Some((h_ids, h_cslots, h_cweights));
                        }

                        if let Some((ref h_ids, ref h_cslots, _)) = host_route_map {
                            for &(fb_local_e, ref fb_w13_buf) in fallback_w13_fp16 {
                                let target_global = (expert_start + fb_local_e) as i32;
                                for r in 0..ct_routes {
                                    let cslot = h_cslots[r];
                                    if h_ids[r] == target_global
                                        && cslot >= 0
                                        && (cslot as usize) < compact_cap
                                    {
                                        let row = cslot as usize;
                                        let a_row = (d_a_compact.as_ptr() as *const u8)
                                            .add(row * QWEN4_HIDDEN_SIZE * 2)
                                            as *const c_void;
                                        let c_row = (d_w13_out.as_mut_ptr() as *mut u8)
                                            .add(row * (2 * local_inter) * 2)
                                            as *mut c_void;
                                        linear_f16_nt(
                                            cublas,
                                            &self.aot,
                                            &self.stream,
                                            1,
                                            2 * local_inter,
                                            QWEN4_HIDDEN_SIZE,
                                            a_row,
                                            fb_w13_buf.as_ptr(),
                                            c_row,
                                        )?;
                                    }
                                }
                            }
                        }

                        let use_fused_silu_int8 = w2_qweight.is_some()
                            && w2_scale.is_some()
                            && fallback_w2_fp16.is_empty()
                            && (local_inter % INT8_GROUP_SIZE) == 0;

                        if !use_fused_silu_int8 {
                            self.aot.silu_and_mul_compact_fp16(
                                d_w13_out.as_ptr(),
                                d_act_mut_ptr,
                                d_num_local_routes.as_ptr() as *const u32,
                                compact_cap as i32,
                                local_inter as i32,
                                self.stream.raw(),
                            )?;
                        }

                        if let (Some(ref w2_q), Some(ref w2_s)) = (w2_qweight, w2_scale) {
                            // P0-2: On Prefill (`local_inter <= QWEN4_HIDDEN_SIZE`), reuse
                            // `d_a_q` & `d_a_s` (dead after `w13`) for `d_act_q` & `d_act_s`!
                            let reuse_aq =
                                allow_prefill_fast && local_inter <= QWEN4_HIDDEN_SIZE;
                            let d_act_q_owned = if reuse_aq {
                                None
                            } else {
                                Some(self.arena.alloc((compact_cap * local_inter).max(16))?)
                            };
                            let d_act_s_owned = if reuse_aq {
                                None
                            } else {
                                Some(self.arena.alloc_typed::<f32>(
                                    (compact_cap * (local_inter / INT8_GROUP_SIZE)).max(1),
                                )?)
                            };
                            let d_act_q_mut_ptr = d_act_q_owned
                                .as_ref()
                                .map(|b| b.as_mut_ptr() as *mut i8)
                                .unwrap_or_else(|| d_a_q.as_mut_ptr() as *mut i8);
                            let d_act_s_mut_ptr = d_act_s_owned
                                .as_ref()
                                .map(|b| b.as_mut_ptr() as *mut f32)
                                .unwrap_or_else(|| d_a_s.as_mut_ptr() as *mut f32);
                            if use_fused_silu_int8 {
                                // F02: Single fused kernel `[gate | up]` -> INT8 Group128 `(d_act_q, d_act_s)`.
                                self.aot.silu_mul_to_int8_g128(
                                    d_w13_out.as_ptr(),
                                    d_act_q_mut_ptr,
                                    d_act_s_mut_ptr,
                                    compact_cap as i32,
                                    local_inter as i32,
                                    self.stream.raw(),
                                )?;
                            } else {
                                self.aot.quantize_dynamic_group128_fp16_to_int8(
                                    d_act_ptr,
                                    d_act_q_mut_ptr,
                                    d_act_s_mut_ptr,
                                    compact_cap as i32,
                                    local_inter as i32,
                                    self.stream.raw(),
                                )?;
                            }

                            if use_weighted_compact_scatter {
                                // F02: Write unweighted `w2` directly into `d_w2_out` (NO `d_w2_raw`,
                                // NO `hc_pre_mix_fp16`); `moe_scatter_add_weighted_compact_fp16` applies
                                // `d_compact_weights` exactly 1x during final scatter-add!
                                let w2_i8_args = Sm75HummingInt8GemmArgs {
                                    a: d_act_q_mut_ptr as *const i8,
                                    as_: d_act_s_mut_ptr as *const f32,
                                    b: w2_q.as_ptr() as *const i8,
                                    c: d_w2_out_mut_ptr,
                                    bs: w2_s.as_ptr() as *const f32,
                                    sorted_ids: d_sorted_ids.as_ptr() as *const u32,
                                    expert_ids: d_expert_ids.as_ptr() as *const u32,
                                    num_tokens_padded: d_num_padded.as_ptr() as *const u32,
                                    expert_layout: std::ptr::null(),
                                    routed_scale: std::ptr::null(),
                                    locks: std::ptr::null_mut(),
                                    shape_m: compact_cap as u32,
                                    shape_n: QWEN4_HIDDEN_SIZE as u32,
                                    shape_k: local_inter as u32,
                                    num_experts: num_local as u32,
                                    top_k: 1,
                                    num_sms: self.num_sms,
                                    gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                                    use_routed_scale: 0,
                                    use_stream_k: 0,
                                    preferred_block_m: ct_bm as u32,
                                };
                                self.aot
                                    .humming_gemm_int8_group128(&w2_i8_args, self.stream.raw())?;
                            } else {
                                let d_w2_raw =
                                    self.arena.alloc(compact_cap * QWEN4_HIDDEN_SIZE * 2)?;
                                let w2_i8_args = Sm75HummingInt8GemmArgs {
                                    a: d_act_q_mut_ptr as *const i8,
                                    as_: d_act_s_mut_ptr as *const f32,
                                    b: w2_q.as_ptr() as *const i8,
                                    c: d_w2_raw.as_mut_ptr(),
                                    bs: w2_s.as_ptr() as *const f32,
                                    sorted_ids: d_sorted_ids.as_ptr() as *const u32,
                                    expert_ids: d_expert_ids.as_ptr() as *const u32,
                                    num_tokens_padded: d_num_padded.as_ptr() as *const u32,
                                    expert_layout: std::ptr::null(),
                                    routed_scale: std::ptr::null(),
                                    locks: std::ptr::null_mut(),
                                    shape_m: compact_cap as u32,
                                    shape_n: QWEN4_HIDDEN_SIZE as u32,
                                    shape_k: local_inter as u32,
                                    num_experts: num_local as u32,
                                    top_k: 1,
                                    num_sms: self.num_sms,
                                    gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                                    use_routed_scale: 0,
                                    use_stream_k: 0,
                                    preferred_block_m: ct_bm as u32,
                                };
                                self.aot
                                    .humming_gemm_int8_group128(&w2_i8_args, self.stream.raw())?;

                                // Apply routing weights EXACTLY ONCE (1x) in FP32 (`d_w2_raw -> d_w2_out`)
                                // before `moe_scatter_add_compact_fp16` (which sums unweighted rows).
                                self.aot.hc_pre_mix_fp16(
                                    d_w2_raw.as_ptr(),
                                    d_compact_weights.as_ptr() as *const f32,
                                    std::ptr::null(),
                                    d_w2_out_mut_ptr,
                                    compact_cap as i64,
                                    QWEN4_HIDDEN_SIZE as i32,
                                    1,
                                    self.stream.raw(),
                                )?;

                                // Per-expert SQNR FP16 fallback overwrites `d_w2_out[row]` directly
                                // (`beta = 0.0`, `alpha = h_cweights[row]`) -> exact 1x scaling, 0x double-scaling.
                                if let Some((ref h_ids, ref h_cslots, ref h_cweights)) =
                                    host_route_map
                                {
                                    for &(fb_local_e, ref fb_w2_buf) in fallback_w2_fp16 {
                                        let target_global = (expert_start + fb_local_e) as i32;
                                        for r in 0..ct_routes {
                                            let cslot = h_cslots[r];
                                            if h_ids[r] == target_global
                                                && cslot >= 0
                                                && (cslot as usize) < compact_cap
                                            {
                                                let row = cslot as usize;
                                                let alpha = h_cweights[row];
                                                let a_row = (d_act_ptr as *const u8)
                                                    .add(row * local_inter * 2)
                                                    as *const c_void;
                                                let c_row = (d_w2_out_mut_ptr as *mut u8)
                                                    .add(row * QWEN4_HIDDEN_SIZE * 2)
                                                    as *mut c_void;
                                                cublas.gemm_f16_row_major_nt(
                                                    1,
                                                    QWEN4_HIDDEN_SIZE as i32,
                                                    local_inter as i32,
                                                    alpha,
                                                    a_row,
                                                    fb_w2_buf.as_ptr(),
                                                    0.0,
                                                    c_row,
                                                )?;
                                            }
                                        }
                                    }
                                }
                            }
                        } else if let (
                            Some(ref w2_all_fp16),
                            Some((ref h_ids, ref h_cslots, ref h_cweights)),
                        ) = (w2_fp16_only, &host_route_map)
                        {
                            let one_e_bytes = QWEN4_HIDDEN_SIZE * local_inter * 2;
                            for r in 0..ct_routes {
                                let cslot = h_cslots[r];
                                let gid = h_ids[r];
                                if cslot >= 0
                                    && (cslot as usize) < compact_cap
                                    && gid >= expert_start as i32
                                    && gid < (expert_start + num_local) as i32
                                {
                                    let row = cslot as usize;
                                    let local_e = (gid as usize) - expert_start;
                                    let alpha = h_cweights[row];
                                    let a_row = (d_act_ptr as *const u8)
                                        .add(row * local_inter * 2)
                                        as *const c_void;
                                    let w_row = (w2_all_fp16.as_ptr() as *const u8)
                                        .add(local_e * one_e_bytes)
                                        as *const c_void;
                                    let c_row = (d_w2_out_mut_ptr as *mut u8)
                                        .add(row * QWEN4_HIDDEN_SIZE * 2)
                                        as *mut c_void;
                                    cublas.gemm_f16_row_major_nt(
                                        1,
                                        QWEN4_HIDDEN_SIZE as i32,
                                        local_inter as i32,
                                        alpha,
                                        a_row,
                                        w_row,
                                        0.0,
                                        c_row,
                                    )?;
                                }
                            }
                        }
                        self.arena.restore(i8_mark);
                    }
                }
            }
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_moe_r, PROF_MOE_ROUTED)?;

            // TP-sharded Shared Expert (`shared_w13` + `shared_w2`):
            // P0-3 + beta9 #4B/#6 wires `Fp8HalfRing`, `cublasLt` INT8, and algebraic
            // `sigmoid(g)` pre-mul direct overwrite into `local_mlp_ptr` on Path 2 (`use_weighted_compact_scatter`),
            // leaving Decode & Path 3 (`!use_weighted_compact_scatter`) 100% untouched.
            let t_moe_s = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            prefetch_native_fp8_dense(
                self.fp8_half_ring.as_mut(),
                &self.native_fp8_dense,
                (layer_idx, FP8_DENSE_SH_W2),
                &self.aot,
                view.in_cuda_graph,
            );
            let mut sh_w13_done = false;
            if allow_prefill_fast {
                if let Some(w_sh13_f16) =
                    self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_SH_W13))
                {
                    cublas.gemm_f16_row_major_nt_on_stream(
                        ct as i32,
                        (2 * shared_inter) as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        1.0,
                        mlp_in_ptr,
                        w_sh13_f16.as_ptr(),
                        0.0,
                        d_shared_gu.as_mut_ptr(),
                        &self.stream,
                    )?;
                    sh_w13_done = true;
                }
            }
            if !sh_w13_done {
                if let Some(w_sh13_fp8) =
                    self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_SH_W13))
                {
                    dispatch_native_fp8_ring_or_arena(
                        self.fp8_half_ring.as_mut(),
                        (layer_idx, FP8_DENSE_SH_W13),
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        ct,
                        mlp_in_ptr,
                        w_sh13_fp8,
                        d_shared_gu.as_mut_ptr(),
                        view.in_cuda_graph,
                    )?;
                    sh_w13_done = true;
                } else if let (true, DenseLinearWeight::Int8W8A8(flat)) =
                    (allow_prefill_fast, &moe.shared_w13)
                {
                    sh_w13_done = try_dispatch_qwen4_cublaslt_int8_prefill(
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        allow_prefill_fast,
                        self.cublaslt_int8_scratch_cap_bytes,
                        ct,
                        2 * shared_inter,
                        QWEN4_HIDDEN_SIZE,
                        mlp_in_ptr,
                        flat,
                        d_shared_gu.as_mut_ptr(),
                    )?;
                }
            }
            if !sh_w13_done {
                dispatch_dense_linear_with_prefill(
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    &self.int8_act_scratch,
                    self.num_sms,
                    self.decode_w8a8,
                    humming_locks,
                    allow_prefill_fast,
                    ct,
                    2 * shared_inter,
                    QWEN4_HIDDEN_SIZE,
                    mlp_in_ptr,
                    &moe.shared_w13,
                    d_shared_gu.as_mut_ptr(),
                )?;
            }
            let mut sh_w2_done = false;
            let mut sh_act_ready = false;
            if allow_prefill_fast {
                if let Some(w_sh2_f16) =
                    self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_SH_W2))
                {
                    if use_gated_direct_nonfused {
                        self.aot.silu_and_mul_gated_fp16(
                            d_shared_gu.as_ptr(),
                            d_shared_gate_ptr,
                            sg_stride,
                            d_shared_act.as_mut_ptr(),
                            ct as i32,
                            shared_inter as i32,
                            self.stream.raw(),
                        )?;
                    } else {
                        self.aot.silu_and_mul_fp16(
                            d_shared_gu.as_ptr(),
                            d_shared_act.as_mut_ptr(),
                            ct as i64,
                            shared_inter as i32,
                            self.stream.raw(),
                        )?;
                    }
                    cublas.gemm_f16_row_major_nt_on_stream(
                        ct as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        shared_inter as i32,
                        1.0,
                        d_shared_act.as_ptr(),
                        w_sh2_f16.as_ptr(),
                        0.0,
                        d_shared_out_mut_ptr,
                        &self.stream,
                    )?;
                    sh_w2_done = true;
                }
            }
            if !sh_w2_done {
                if let Some(w_sh2_fp8) =
                    self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_SH_W2))
                {
                    if use_gated_direct_nonfused {
                        self.aot.silu_and_mul_gated_fp16(
                            d_shared_gu.as_ptr(),
                            d_shared_gate_ptr,
                            sg_stride,
                            d_shared_act.as_mut_ptr(),
                            ct as i32,
                            shared_inter as i32,
                            self.stream.raw(),
                        )?;
                    } else {
                        self.aot.silu_and_mul_fp16(
                            d_shared_gu.as_ptr(),
                            d_shared_act.as_mut_ptr(),
                            ct as i64,
                            shared_inter as i32,
                            self.stream.raw(),
                        )?;
                    }
                    dispatch_native_fp8_ring_or_arena(
                        self.fp8_half_ring.as_mut(),
                        (layer_idx, FP8_DENSE_SH_W2),
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        ct,
                        d_shared_act.as_ptr(),
                        w_sh2_fp8,
                        d_shared_out_mut_ptr,
                        view.in_cuda_graph,
                    )?;
                    sh_w2_done = true;
                } else if let (true, DenseLinearWeight::Int8W8A8(w2_flat)) =
                    (allow_prefill_fast, &moe.shared_w2)
                {
                    if w2_flat.cublaslt_per_ch.is_some()
                        && ct >= 32
                        && cublas.is_int8_tensor_core_available()
                        && self.aot.has_quantize_per_row_i8_fp16()
                        && self.aot.has_dequant_i32_per_row_col_to_fp16()
                    {
                        if use_gated_direct_nonfused {
                            self.aot.silu_and_mul_gated_fp16(
                                d_shared_gu.as_ptr(),
                                d_shared_gate_ptr,
                                sg_stride,
                                d_shared_act.as_mut_ptr(),
                                ct as i32,
                                shared_inter as i32,
                                self.stream.raw(),
                            )?;
                        } else {
                            self.aot.silu_and_mul_fp16(
                                d_shared_gu.as_ptr(),
                                d_shared_act.as_mut_ptr(),
                                ct as i64,
                                shared_inter as i32,
                                self.stream.raw(),
                            )?;
                        }
                        sh_act_ready = true;
                        sh_w2_done = try_dispatch_qwen4_cublaslt_int8_prefill(
                            &self.aot,
                            cublas,
                            &self.stream,
                            &mut self.arena,
                            allow_prefill_fast,
                            self.cublaslt_int8_scratch_cap_bytes,
                            ct,
                            QWEN4_HIDDEN_SIZE,
                            shared_inter,
                            d_shared_act.as_ptr(),
                            w2_flat,
                            d_shared_out_mut_ptr,
                        )?;
                    }
                    if !sh_w2_done
                        && ct >= 32
                        && (shared_inter % INT8_GROUP_SIZE) == 0
                        && env_dense_int8_fused_prefill_enabled()
                        && self.aot.has_dense_prefill_int8_g128_fp16out_sm75()
                    {
                        if !sh_act_ready {
                            if use_gated_direct_nonfused {
                                self.aot.silu_and_mul_gated_fp16(
                                    d_shared_gu.as_ptr(),
                                    d_shared_gate_ptr,
                                    sg_stride,
                                    d_shared_act.as_mut_ptr(),
                                    ct as i32,
                                    shared_inter as i32,
                                    self.stream.raw(),
                                )?;
                            } else {
                                self.aot.silu_and_mul_fp16(
                                    d_shared_gu.as_ptr(),
                                    d_shared_act.as_mut_ptr(),
                                    ct as i64,
                                    shared_inter as i32,
                                    self.stream.raw(),
                                )?;
                            }
                            sh_act_ready = true;
                        }
                        sh_w2_done = try_dispatch_qwen4_dense_int8_fused_prefill(
                            &self.aot,
                            &self.stream,
                            allow_prefill_fast,
                            ct,
                            QWEN4_HIDDEN_SIZE,
                            shared_inter,
                            d_shared_act.as_ptr(),
                            w2_flat,
                            d_shared_out_mut_ptr,
                        )?;
                    }
                }
            }
            if sh_w2_done {
                // Handled via P0-3 / beta9 native FP8 ring or cuBLASLt INT8 Prefill fast path!
            } else if let DenseLinearWeight::Int8W8A8(w2_flat) = &moe.shared_w2 {
                let use_fused_silu_i8 = (shared_inter % INT8_GROUP_SIZE) == 0
                    && (ct > 8
                        || self.decode_w8a8
                        || can_use_transposed_tc_int8_m2_8_for_mode(
                            &self.aot,
                            ct,
                            QWEN4_HIDDEN_SIZE,
                            shared_inter,
                            w2_flat.bs_is_humming_layout,
                            self.decode_w8a8,
                        ));
                if use_fused_silu_i8 {
                    let chunk_m =
                        int8_scratch_chunk_rows(self.int8_act_scratch.cap_elems, shared_inter);
                    if chunk_m > 0 {
                        let q_ptr = self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8;
                        let s_ptr = self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32;
                        let mut m_off = 0usize;
                        while m_off < ct {
                            let cm = (ct - m_off).min(chunk_m);
                            let gu_chunk = (d_shared_gu.as_ptr() as *const u8)
                                .add(m_off * (2 * shared_inter) * 2)
                                as *const c_void;
                            let out_chunk = (d_shared_out_mut_ptr as *mut u8)
                                .add(m_off * QWEN4_HIDDEN_SIZE * 2)
                                as *mut c_void;
                            if use_gated_direct_nonfused {
                                let sg_chunk = (d_shared_gate_ptr as *const u8)
                                    .add(m_off * (sg_stride as usize) * 2)
                                    as *const c_void;
                                self.aot.silu_mul_gated_to_int8_g128(
                                    gu_chunk,
                                    sg_chunk,
                                    sg_stride,
                                    q_ptr,
                                    s_ptr as *mut c_void,
                                    cm as i32,
                                    shared_inter as i32,
                                    self.stream.raw(),
                                )?;
                            } else {
                                self.aot.silu_mul_to_int8_g128(
                                    gu_chunk,
                                    q_ptr,
                                    s_ptr,
                                    cm as i32,
                                    shared_inter as i32,
                                    self.stream.raw(),
                                )?;
                            }
                            dispatch_w8a8_int8_weight(
                                &self.aot,
                                &self.stream,
                                self.num_sms,
                                sk_locks_for_m(humming_locks, cm),
                                cm,
                                QWEN4_HIDDEN_SIZE,
                                shared_inter,
                                q_ptr as *const i8,
                                s_ptr as *const f32,
                                w2_flat,
                                out_chunk,
                            )?;
                            m_off += cm;
                        }
                    } else {
                        let (q_ptr, s_ptr, act_mark) = acquire_int8_act_ptrs(
                            &self.int8_act_scratch,
                            &mut self.arena,
                            ct,
                            shared_inter,
                        )?;
                        let w2_res = (|| -> Result<()> {
                            if use_gated_direct_nonfused {
                                self.aot.silu_mul_gated_to_int8_g128(
                                    d_shared_gu.as_ptr(),
                                    d_shared_gate_ptr,
                                    sg_stride,
                                    q_ptr,
                                    s_ptr as *mut c_void,
                                    ct as i32,
                                    shared_inter as i32,
                                    self.stream.raw(),
                                )?;
                            } else {
                                self.aot.silu_mul_to_int8_g128(
                                    d_shared_gu.as_ptr(),
                                    q_ptr,
                                    s_ptr,
                                    ct as i32,
                                    shared_inter as i32,
                                    self.stream.raw(),
                                )?;
                            }
                            dispatch_w8a8_int8_weight(
                                &self.aot,
                                &self.stream,
                                self.num_sms,
                                sk_locks_for_m(humming_locks, ct),
                                ct,
                                QWEN4_HIDDEN_SIZE,
                                shared_inter,
                                q_ptr as *const i8,
                                s_ptr as *const f32,
                                w2_flat,
                                d_shared_out_mut_ptr,
                            )
                        })();
                        if let Some(m_ck) = act_mark {
                            self.arena.restore(m_ck);
                        }
                        w2_res?;
                    }
                } else {
                    if !sh_act_ready {
                        if use_gated_direct_nonfused {
                            self.aot.silu_and_mul_gated_fp16(
                                d_shared_gu.as_ptr(),
                                d_shared_gate_ptr,
                                sg_stride,
                                d_shared_act.as_mut_ptr(),
                                ct as i32,
                                shared_inter as i32,
                                self.stream.raw(),
                            )?;
                        } else {
                            self.aot.silu_and_mul_fp16(
                                d_shared_gu.as_ptr(),
                                d_shared_act.as_mut_ptr(),
                                ct as i64,
                                shared_inter as i32,
                                self.stream.raw(),
                            )?;
                        }
                    }
                    dispatch_dense_linear(
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        humming_locks,
                        ct,
                        QWEN4_HIDDEN_SIZE,
                        shared_inter,
                        d_shared_act.as_ptr(),
                        &moe.shared_w2,
                        d_shared_out_mut_ptr,
                    )?;
                }
            } else {
                if !sh_act_ready {
                    if use_gated_direct_nonfused {
                        self.aot.silu_and_mul_gated_fp16(
                            d_shared_gu.as_ptr(),
                            d_shared_gate_ptr,
                            sg_stride,
                            d_shared_act.as_mut_ptr(),
                            ct as i32,
                            shared_inter as i32,
                            self.stream.raw(),
                        )?;
                    } else {
                        self.aot.silu_and_mul_fp16(
                            d_shared_gu.as_ptr(),
                            d_shared_act.as_mut_ptr(),
                            ct as i64,
                            shared_inter as i32,
                            self.stream.raw(),
                        )?;
                    }
                }
                dispatch_dense_linear(
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    &self.int8_act_scratch,
                    self.num_sms,
                    self.decode_w8a8,
                    humming_locks,
                    ct,
                    QWEN4_HIDDEN_SIZE,
                    shared_inter,
                    d_shared_act.as_ptr(),
                    &moe.shared_w2,
                    d_shared_out_mut_ptr,
                )?;
            }

            if use_weighted_compact_scatter {
                if !use_gated_direct_nonfused {
                    // Legacy F02: write `sigmoid(shared_gate) * shared_out` into `local_mlp_ptr`.
                    self.aot.moe_scatter_add_shared_fp16(
                        d_shared_out_ptr,
                        d_topk_ids.as_ptr() as *const i32,
                        d_shared_out_ptr,
                        d_shared_gate_ptr,
                        local_mlp_ptr,
                        ct as i64,
                        1,
                        QWEN4_HIDDEN_SIZE as i32,
                        0,
                        0,
                        self.stream.raw(),
                    )?;
                }
                self.aot.moe_scatter_add_weighted_compact_fp16(
                    d_w2_out_ptr,
                    d_compact_weights.as_ptr() as *const f32,
                    d_compact_src_tokens.as_ptr() as *const i32,
                    local_mlp_ptr,
                    compact_cap as i32,
                    QWEN4_HIDDEN_SIZE as i32,
                    self.stream.raw(),
                )?;
            } else {
                self.aot.moe_scatter_add_compact_fp16(
                    d_w2_out_ptr,
                    d_token_compact_slots.as_ptr() as *const i32,
                    d_shared_out_ptr,
                    d_shared_gate_ptr,
                    local_mlp_ptr,
                    ct as i64,
                    top_k as i32,
                    QWEN4_HIDDEN_SIZE as i32,
                    self.stream.raw(),
                )?;
            }
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_moe_s, PROF_MOE_SHARED)?;

            self.arena.restore(cmark);
            chunk_start += ct;
        }
        Ok(())
    }


}
