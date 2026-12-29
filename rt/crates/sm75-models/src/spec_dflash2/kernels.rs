//! CUDA kernel launch helpers (GEMM, Humming NVFP4, linear auto, P2P collectives, RMSNorm).

use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn gemm_f16_nt(
    refs: &SpecRuntimeRefs<'_>,
    m: usize,
    n: usize,
    k: usize,
    a: *const c_void,
    b: *const c_void,
    c: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    if (2..=8).contains(&m) && refs.aot.has_transposed_tc_gemm() {
        match refs.aot.transposed_tc_gemm_fp16_m2_8(
            a,
            b,
            c,
            m as i32,
            n as i32,
            k as i32,
            refs.stream.raw(),
        ) {
            Ok(()) => return Ok(()),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {}
            Err(e) => return Err(e),
        }
    }
    if m <= DFLASH2_GEMV_MAX_M && (k % 8) == 0 {
        match refs
            .aot
            .fp16_gemv_nt(a, b, c, m as i32, n as i32, k as i32, refs.stream.raw())
        {
            Ok(()) => return Ok(()),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {}
            Err(e) => return Err(e),
        }
    }
    refs.cublas
        .gemm_f16_row_major_nt(m as i32, n as i32, k as i32, 1.0, a, b, 0.0, c)
}

/// Dispatch a Humming SM75 AOT `W4A16_NVFP4` (`1x16`) dense projection (`"muse_glimmer"`).
/// Uses runtime `num_sms`-aware `muse_humming_nvfp4_launch_policy` so Muse DFlash-2 assistant
/// projections (`N = 1536/3072`) saturate all 56 SMs on Tesla T10 via Stream-K at `m <= 16`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dflash2_dispatch_nvfp4_humming(
    refs: &SpecRuntimeRefs<'_>,
    num_sms: u32,
    locks: *mut i32,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    repacked_ptr: *const c_void,
    scale_ptr: *const c_void,
    scale2_ptr: *const c_void,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let (use_sk, bm) = muse_humming_nvfp4_launch_policy(m, n, num_sms, !locks.is_null(), false);
    let mut args = Sm75HummingGemmArgs {
        a: a_fp16,
        b: repacked_ptr,
        c: c_fp16,
        bs: scale_ptr,
        bs2: scale2_ptr,
        sorted_ids: std::ptr::null(),
        expert_ids: std::ptr::null(),
        num_tokens_padded: std::ptr::null(),
        expert_layout: std::ptr::null(),
        routed_scale: std::ptr::null(),
        locks: if use_sk != 0 {
            locks
        } else {
            std::ptr::null_mut()
        },
        shape_m: m as u32,
        shape_n: n as u32,
        shape_k: k as u32,
        num_experts: 0,
        top_k: 1,
        num_sms,
        gemm_kind: Sm75HummingGemmKind::Dense as i32,
        weight_dtype: Sm75HummingWeightDType::Nvfp4E2M1 as i32,
        use_routed_scale: 0,
        use_stream_k: use_sk,
    };
    match refs.aot.humming_gemm_bm(&args, bm, refs.stream.raw()) {
        Ok(()) => Ok(()),
        Err(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            ..
        }) if bm != 16 || args.use_stream_k != 0 => {
            args.use_stream_k = 0;
            args.locks = std::ptr::null_mut();
            refs.aot.humming_gemm_bm(&args, 16, refs.stream.raw())
        }
        Err(err) => Err(err),
    }
}

/// Dispatch a `DFlash2LinearWeight` using Humming NVFP4 (`"muse_glimmer"`), SM75 Transposed TC
/// INT8 IMMA on `M in 2..=8` when pre-quantized `(a_int8, a_scale)` are supplied, zero-act-quant
/// `W8A16` on `M == 1 && !decode_w8a8`, pre-quantized `(a_int8, a_scale)` (with Humming `m8n8k16`
/// + Stream-K on `M > 8`) when W8A8, `int8_gemv_w8a16_group128` when W8A16, or FP16 `gemm_f16_nt`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dflash2_linear_prequant(
    refs: &SpecRuntimeRefs<'_>,
    num_sms: u32,
    decode_w8a8: bool,
    locks: *mut i32,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    a_int8: *const i8,
    a_scale: *const f32,
    w: &DFlash2LinearWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    match w {
        DFlash2LinearWeight::Nvfp4 {
            repacked,
            scale,
            scale2,
            shape_n,
            shape_k,
        } => {
            debug_assert_eq!(*shape_n, n);
            debug_assert_eq!(*shape_k, k);
            dflash2_dispatch_nvfp4_humming(
                refs,
                num_sms,
                locks,
                m,
                n,
                k,
                a_fp16,
                repacked.as_ptr(),
                scale.as_ptr(),
                scale2.as_ptr(),
                c_fp16,
            )
        }
        DFlash2LinearWeight::Dense(DenseLinearWeight::Fp16(buf)) => {
            gemm_f16_nt(refs, m, n, k, a_fp16, buf.as_ptr(), c_fp16)
        }
        DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)) => {
            let use_tc_i8 = !a_int8.is_null()
                && !a_scale.is_null()
                && can_use_transposed_tc_int8_m2_8_for_mode(
                    refs.aot,
                    m,
                    n,
                    k,
                    flat.bs_is_humming_layout,
                    decode_w8a8,
                );
            if m <= 8 && !decode_w8a8 && !use_tc_i8 {
                refs.aot.int8_gemv_w8a16_group128(
                    a_fp16,
                    flat.qweight_flat.as_ptr() as *const i8,
                    flat.w_scale.as_ptr() as *const f32,
                    c_fp16,
                    m as i32,
                    n as i32,
                    k as i32,
                    i32::from(flat.bs_is_humming_layout),
                    refs.stream.raw(),
                )
            } else {
                dispatch_w8a8_int8_weight(
                    refs.aot,
                    refs.stream,
                    num_sms,
                    locks,
                    m,
                    n,
                    k,
                    a_int8,
                    a_scale,
                    flat,
                    c_fp16,
                )
            }
        }
        DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A16(flat)) => {
            refs.aot.int8_gemv_w8a16_group128(
                a_fp16,
                flat.qweight_flat.as_ptr() as *const i8,
                flat.w_scale.as_ptr() as *const f32,
                c_fp16,
                m as i32,
                n as i32,
                k as i32,
                i32::from(flat.bs_is_humming_layout),
                refs.stream.raw(),
            )
        }
    }
}

/// Dispatch a `DFlash2LinearWeight` from FP16 activations `a_fp16`:
/// - `Nvfp4`: Humming SM75 AOT `W4A16_NVFP4` (`"muse_glimmer"`).
/// - `Int8W8A8`: `M in 2..=8` with `has_transposed_tc_gemm()` -> quantize + SM75 Transposed TC IMMA;
///   `M == 1 && !decode_w8a8` -> zero-act-quant `int8_gemv_w8a16_group128`;
///   `M > 8 || decode_w8a8` -> quantize into `(d_act_q, d_act_s)` + Humming `m8n8k16` (`sk=1` for skinny-N) / `__dp4a`.
/// - `Int8W8A16`: zero-act-quant `int8_gemv_w8a16_group128` for all `M`.
/// - `Fp16`: `gemm_f16_nt`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dflash2_linear_auto(
    refs: &SpecRuntimeRefs<'_>,
    num_sms: u32,
    decode_w8a8: bool,
    locks: *mut i32,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    d_act_q: *mut i8,
    d_act_s: *mut f32,
    w: &DFlash2LinearWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    match w {
        DFlash2LinearWeight::Nvfp4 {
            repacked,
            scale,
            scale2,
            shape_n,
            shape_k,
        } => {
            debug_assert_eq!(*shape_n, n);
            debug_assert_eq!(*shape_k, k);
            dflash2_dispatch_nvfp4_humming(
                refs,
                num_sms,
                locks,
                m,
                n,
                k,
                a_fp16,
                repacked.as_ptr(),
                scale.as_ptr(),
                scale2.as_ptr(),
                c_fp16,
            )
        }
        DFlash2LinearWeight::Dense(DenseLinearWeight::Fp16(buf)) => {
            gemm_f16_nt(refs, m, n, k, a_fp16, buf.as_ptr(), c_fp16)
        }
        DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)) => {
            let use_tc_i8 = !d_act_q.is_null()
                && !d_act_s.is_null()
                && can_use_transposed_tc_int8_m2_8_for_mode(
                    refs.aot,
                    m,
                    n,
                    k,
                    flat.bs_is_humming_layout,
                    decode_w8a8,
                );
            if m <= 8 && !decode_w8a8 && !use_tc_i8 {
                refs.aot.int8_gemv_w8a16_group128(
                    a_fp16,
                    flat.qweight_flat.as_ptr() as *const i8,
                    flat.w_scale.as_ptr() as *const f32,
                    c_fp16,
                    m as i32,
                    n as i32,
                    k as i32,
                    i32::from(flat.bs_is_humming_layout),
                    refs.stream.raw(),
                )
            } else {
                refs.aot.quantize_dynamic_group128_fp16_to_int8(
                    a_fp16,
                    d_act_q,
                    d_act_s,
                    m as i32,
                    k as i32,
                    refs.stream.raw(),
                )?;
                dispatch_w8a8_int8_weight(
                    refs.aot,
                    refs.stream,
                    num_sms,
                    locks,
                    m,
                    n,
                    k,
                    d_act_q as *const i8,
                    d_act_s as *const f32,
                    flat,
                    c_fp16,
                )
            }
        }
        DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A16(flat)) => {
            refs.aot.int8_gemv_w8a16_group128(
                a_fp16,
                flat.qweight_flat.as_ptr() as *const i8,
                flat.w_scale.as_ptr() as *const f32,
                c_fp16,
                m as i32,
                n as i32,
                k as i32,
                i32::from(flat.bs_is_humming_layout),
                refs.stream.raw(),
            )
        }
    }
}

/// Direct UVA P2P FP16 AllReduce using the 1-launch fast path (`elems <= 32768` single-CTA or
/// `H == 2048 && num_tokens <= 64` per-token independent CTAs up to `131_072` elems, covering
/// Qwen4 `C=4, K=7 -> t_draft=32, elems=65_536`), falling back to 16B vectorized FP32-accum
/// `sm75_dflash_sum_peer_fp16` (via `spec_allgather_and_sum_peer_fp16` /
/// `p2p_allreduce_fp16_with_peer_scratch`) and multi-CTA P2P/NCCL for larger batches (`Muse B=1..4`).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dflash2_p2p_allreduce_fp16(
    refs: &SpecRuntimeRefs<'_>,
    in_ptr: *const c_void,
    out_ptr: *mut c_void,
    peer_gather_buf: *mut c_void,
    peer_gather_cap_elems: usize,
    num_tokens: usize,
    hidden_size: usize,
) -> Result<()> {
    let elems = num_tokens * hidden_size;
    if refs.world_size > 1
        && dflash2_p2p_fast_ar_eligible(num_tokens, hidden_size)
        && ((in_ptr as usize) & 15) == 0
        && ((out_ptr as usize) & 15) == 0
    {
        if let Some(p2p) = refs.p2p_buffers {
            if p2p.peers_initialized && elems <= p2p.max_elems {
                let args = p2p.build_args(
                    in_ptr,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    out_ptr,
                    num_tokens as i64,
                    hidden_size as i32,
                    1e-6,
                );
                match refs.aot.p2p_allreduce_hc_combine_norm_fp16(
                    &args,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    refs.stream.raw(),
                ) {
                    Ok(()) => return Ok(()),
                    Err(Sm75Error::AotKernel {
                        status: SM75_ERR_UNSUPPORTED,
                        ..
                    }) => {
                        if spec_allgather_and_sum_peer_fp16(
                            refs,
                            in_ptr,
                            out_ptr,
                            peer_gather_buf,
                            peer_gather_cap_elems,
                            elems,
                        )? {
                            return Ok(());
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
        }
    }
    p2p_allreduce_fp16_with_peer_scratch(
        refs,
        in_ptr,
        out_ptr,
        peer_gather_buf,
        peer_gather_cap_elems,
        num_tokens,
        hidden_size,
    )
}

/// Vocab-parallel FP16 token embedding lookup using a caller-provided scratch buffer
/// and single-CTA P2P / 16B peer-sum AllReduce when eligible (ZERO arena allocations -> CUDA Graph safe).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dflash2_tp_embed_tokens_fp16_with_scratch(
    refs: &SpecRuntimeRefs<'_>,
    d_token_ids: *const i32,
    d_local_scratch: *mut c_void,
    out_f16: *mut c_void,
    peer_gather_buf: *mut c_void,
    peer_gather_cap_elems: usize,
    num_tokens: usize,
    hidden_size: usize,
) -> Result<()> {
    if num_tokens == 0 {
        return Ok(());
    }
    if refs.embed_tokens_tp.is_null() {
        return Err(Sm75Error::InvalidConfig(
            "SpecRuntimeRefs::embed_tokens_tp is null".to_string(),
        ));
    }
    if refs.world_size <= 1 {
        return refs.aot.vocab_parallel_embed_hc_fp16(
            refs.embed_tokens_tp,
            d_token_ids,
            out_f16,
            num_tokens as i64,
            hidden_size as i32,
            1,
            refs.vocab_start as i32,
            refs.vocab_end as i32,
            refs.stream.raw(),
        );
    }
    refs.aot.vocab_parallel_embed_hc_fp16(
        refs.embed_tokens_tp,
        d_token_ids,
        d_local_scratch,
        num_tokens as i64,
        hidden_size as i32,
        1,
        refs.vocab_start as i32,
        refs.vocab_end as i32,
        refs.stream.raw(),
    )?;
    dflash2_p2p_allreduce_fp16(
        refs,
        d_local_scratch as *const c_void,
        out_f16,
        peer_gather_buf,
        peer_gather_cap_elems,
        num_tokens,
        hidden_size,
    )
}

/// Pure GPU UVA P2P AllGather of per-row FP32 MLP scales (`[num_rows]` -> `[num_rows, world_size]`)
/// via `sm75_p2p_allgather_fp16` (`2` u16 elements = 4 B per row), with eager NCCL `all_gather_i32`
/// + pure-GPU `copy_strided_rows_fp16` transpose fallback when Direct UVA P2P is unavailable (G04).
pub(super) unsafe fn dflash2_p2p_allgather_f32_scales(
    refs: &SpecRuntimeRefs<'_>,
    local_scales: *const f32,
    gathered_scales: *mut f32,
    scratch_tmp: *mut f32,
    num_rows: usize,
) -> Result<()> {
    if num_rows == 0 || refs.world_size <= 1 {
        return Ok(());
    }
    if let Some(p2p) = refs.p2p_buffers.filter(|p| p.peers_initialized) {
        let ws = p2p.world_size as usize;
        let max_rows_per_chunk = (p2p.max_elems / 2).max(1);
        let mut row_off = 0usize;
        while row_off < num_rows {
            let cr = (num_rows - row_off).min(max_rows_per_chunk);
            let src_ptr = local_scales.add(row_off) as *const c_void;
            let dst_ptr = gathered_scales.add(row_off * ws) as *mut c_void;
            refs.aot.p2p_allgather_fp16(
                src_ptr,
                dst_ptr,
                p2p.peer_buf_ptrs.as_ptr() as *const u64,
                p2p.peer_flag_ptrs.as_ptr() as *const u64,
                p2p.local_staging.raw_mut_ptr(),
                p2p.local_flags.raw_mut_ptr() as *mut u32,
                p2p.epoch.raw_mut_ptr() as *mut u64,
                cr as i64,
                2,
                p2p.world_size as i32,
                p2p.rank as i32,
                refs.stream.raw(),
            )?;
            row_off += cr;
        }
        return Ok(());
    }

    // G04: Fallback cleanly to eager NCCL `all_gather_i32` (`[ws, num_rows]`) + GPU transpose to
    // `[num_rows, ws]` via `copy_strided_rows_fp16` (`2` FP16 = 4 B per f32), zero host syncs.
    if is_thread_local_capture_active() {
        return Err(Sm75Error::Cuda {
            code: -1,
            msg: format!(
                "DFlash2 TP={} cannot fall back to NCCL all_gather during active CUDA Graph capture",
                refs.world_size
            ),
        });
    }
    if let Some(comm_lock) = refs.nccl_comm {
        if scratch_tmp.is_null() {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: "DFlash2 NCCL scale AllGather fallback requires non-null scratch_tmp".to_string(),
            });
        }
        let ws = refs.world_size as usize;
        {
            let comm = comm_lock.lock().map_err(|_| {
                Sm75Error::Internal("DFlash2 NcclComm mutex poisoned during scale AllGather".to_string())
            })?;
            comm.all_gather_i32(
                local_scales as *const c_void,
                scratch_tmp as *mut c_void,
                num_rows,
                refs.stream,
            )?;
        }
        for p in 0..ws {
            let src_p = scratch_tmp.add(p * num_rows) as *const c_void;
            refs.aot.copy_strided_rows_fp16(
                src_p,
                gathered_scales as *mut c_void,
                num_rows as i64,
                2,
                (2 * ws) as i32,
                (2 * p) as i32,
                refs.stream.raw(),
            )?;
        }
        return Ok(());
    }

    Err(Sm75Error::Cuda {
        code: -1,
        msg: format!(
            "DFlash2 TP={} MLP scale sync failed: Direct UVA P2P peers are not initialized and no NcclComm fallback is available",
            refs.world_size
        ),
    })
}

/// Dispatch residual RMSNorm with exact SM75 BF16-RNE transport when enabled.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dflash2_residual_rmsnorm(
    refs: &SpecRuntimeRefs<'_>,
    use_sm75_transport: bool,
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
) -> Result<()> {
    if use_sm75_transport {
        refs.aot.dflash2_residual_rmsnorm_bf16_f32(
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
            refs.stream.raw(),
        )
    } else {
        refs.aot.dflash2_residual_rmsnorm_f32(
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
            refs.stream.raw(),
        )
    }
}
