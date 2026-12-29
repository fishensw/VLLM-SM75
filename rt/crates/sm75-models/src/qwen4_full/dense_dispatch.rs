use super::*;

/// Linear FP16 NT dispatch on SM75 (Tesla T10):
/// - `M in 2..=8` with `N > 32`: W2 `§11r` Transposed TC HMMA (`sm75_transposed_tc_gemm_fp16_m2_8`)
///   when available (eliminates cuBLAS small-M tile padding);
/// - `M == 1` (or fallback `M <= 4`, or tiny `N <= 32` with `M <= 8`): custom coop GEMV (`sm75_fp16_gemv_nt`);
/// - `M > 8` (or fallback): cuBLAS Tensor Core GEMM (`cublasGemmEx`, `CUBLAS_COMPUTE_32F` + `TENSOR_OP`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn linear_f16_nt(
    cublas: &CublasHandle,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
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
    if (2..=8).contains(&m) && n > 32 && aot.has_transposed_tc_gemm() {
        match aot.transposed_tc_gemm_fp16_m2_8(
            a,
            b,
            c,
            m as i32,
            n as i32,
            k as i32,
            stream.raw(),
        ) {
            Ok(()) => return Ok(()),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {}
            Err(err) => return Err(err),
        }
    }
    if (k % 8) == 0 && (m <= 4 || (m <= 8 && n <= 32)) {
        match aot.fp16_gemv_nt(a, b, c, m as i32, n as i32, k as i32, stream.raw()) {
            Ok(()) => return Ok(()),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {}
            Err(err) => return Err(err),
        }
    }
    cublas.gemm_f16_row_major_nt(m as i32, n as i32, k as i32, 1.0, a, b, 0.0, c)
}

/// Compact static INT8 activation quantization scratch (`q_buf` int8 + `s_buf` fp32) +
/// static FP32 Split-K reduction buffer (`hc_down_partial`, 64 KiB) for 2-kernel fused W8A16 HC decode.
/// Allocated once before KV pool `mem_get_info` (`<= 16.6 MiB/GPU`; `48 B` when FP16 only)
/// so Decode CUDA Graphs (`M <= 64`) and standard Prefill chunks use fixed device addresses.
pub(super) struct Int8ActScratch {
    pub(super) q_buf: DeviceBuffer,
    pub(super) s_buf: DeviceBuffer,
    /// FP32 `[QWEN4_HC_DECODE_SPLIT_K (4), QWEN4_HC_DECODE_PARTIAL_MAX_M (16), QWEN4_HC_LOWRANK (256)]`
    /// = 64 KiB (`16 B` dummy when no HC block is INT8). 100% CUDA Graph safe.
    pub(super) hc_down_partial: DeviceBuffer,
    pub(super) cap_elems: usize,
}

impl Int8ActScratch {
    pub(super) fn allocate(
        runtime: &Arc<CudaRuntime>,
        need_w8a8: bool,
        need_hc_partial: bool,
        max_bt: usize,
    ) -> Result<Self> {
        let hc_partial_bytes = if need_hc_partial {
            QWEN4_HC_DECODE_SPLIT_K * QWEN4_HC_DECODE_PARTIAL_MAX_M * QWEN4_HC_LOWRANK * 4
        } else {
            16
        };
        let hc_down_partial = runtime.alloc_device(hc_partial_bytes)?;
        if !need_w8a8 {
            return Ok(Self {
                q_buf: runtime.alloc_device(16)?,
                s_buf: runtime.alloc_device(16)?,
                hc_down_partial,
                cap_elems: 0,
            });
        }
        let cap_elems = max_bt
            .saturating_mul(QWEN4_HIDDEN_SIZE)
            .max(MAX_DECODE_GRAPH_TOKENS * QWEN4_HC_HIDDEN)
            .clamp(1024 * 1024, 16 * 1024 * 1024);
        let cap_groups = cap_elems.div_ceil(INT8_GROUP_SIZE);
        Ok(Self {
            q_buf: runtime.alloc_device(cap_elems)?,
            s_buf: runtime.alloc_device((cap_groups * 4).max(16))?,
            hc_down_partial,
            cap_elems,
        })
    }

    #[inline]
    pub(super) fn vram_bytes(&self) -> usize {
        self.q_buf.len() + self.s_buf.len() + self.hc_down_partial.len()
    }
}

/// Compute unlocked GPU KV pool block count (`num_kv_blocks = max_fit_blocks`, Wave R1-B.2 Upgrade 4)
/// and DCP-aware `per_seq_blocks` for validation/logging.
/// Preserves `.max(16)` safety floor and leaves `--max-model-len -1` auto-adaptation intact.


/// Acquire `(d_act_q, d_act_s, optional_arena_checkpoint)` for quantizing `[m, k]` FP16 -> INT8.
/// Prefers fixed-address `Int8ActScratch` (100% CUDA Graph safe), spilling to `StaticArena` only
/// when static scratch cannot hold even 1 row (`cap_elems < k`).
///
/// Caller MUST allocate output buffers BEFORE calling this helper and restore `arena` when `Some`.
#[inline]
pub(super) fn acquire_int8_act_ptrs(
    scratch: &Int8ActScratch,
    arena: &mut StaticArena,
    m: usize,
    k: usize,
) -> Result<(*mut i8, *mut f32, Option<usize>)> {
    let elems = m * k;
    if elems <= scratch.cap_elems && scratch.cap_elems > 0 {
        return Ok((
            scratch.q_buf.raw_mut_ptr() as *mut i8,
            scratch.s_buf.raw_mut_ptr() as *mut f32,
            None,
        ));
    }
    let mark = arena.checkpoint();
    let q = arena.alloc(elems.max(16))?;
    let s = arena.alloc_typed::<f32>((m * (k / INT8_GROUP_SIZE)).max(1))?;
    Ok((
        q.as_mut_ptr() as *mut i8,
        s.as_mut_ptr() as *mut f32,
        Some(mark),
    ))
}

/// Gate Humming INT8 Stream-K (`sk=1`) strictly to `M <= 256` so large prefill chunks (`M > 256`)
/// dispatch deterministic `sk=0` without Stream-K reduction lock overhead.
#[inline]
pub(crate) fn sk_locks_for_m(locks: *mut i32, m: usize) -> *mut i32 {
    if m <= 256 {
        locks
    } else {
        std::ptr::null_mut()
    }
}

/// Enable Qwen4 dense INT8 `cublasLtMatmul(CUDA_R_8I, CUBLAS_COMPUTE_32I)` (596 TOPS) on Prefill
/// (`T >= 32`: QKV / O / Shared Expert / GDN). Default ON; opt-out via `SM75_QWEN4_INT8_CUBLASLT=0`
/// or `SM75_INT8_CUBLASLT_PREFILL=0`.
#[inline]
pub(super) fn env_qwen4_int8_cublaslt_enabled() -> bool {
    if let Ok(v) = std::env::var("SM75_QWEN4_INT8_CUBLASLT") {
        let s = v.trim().to_ascii_lowercase();
        return !matches!(s.as_str(), "0" | "false" | "off" | "no");
    }
    if let Ok(v) = std::env::var("SM75_INT8_CUBLASLT_PREFILL") {
        let s = v.trim().to_ascii_lowercase();
        if matches!(s.as_str(), "0" | "false" | "off" | "no") {
            return false;
        }
    }
    true
}

/// Opt-in native FP8 block-scaled dense storage (`SM75_NATIVE_FP8_DENSE=1`, FP8 checkpoints only):
/// stores 1-byte FP8 weights without extra resident VRAM and dispatches `T >= 256` Prefill via
/// SM75 SMEM-Swizzle `fp8_dequant_f16` (into Prefill arena temp buffer) + `cublasGemmEx(FP32 acc)`.
#[inline]
pub(super) fn env_native_fp8_dense_enabled() -> bool {
    matches!(
        std::env::var("SM75_NATIVE_FP8_DENSE")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("1" | "true" | "on" | "yes")
    )
}

/// Returns `true` for Qwen4 dense layers eligible for `cublasLt` INT8 Prefill (`T >= 32`):
/// QKV / O / Shared Expert / GDN projections (strictly excluding router, indexer, embed, lm_head, HC).
#[inline]
pub(super) fn is_qwen4_cublaslt_dense_proj(tensor_name: &str) -> bool {
    let lower = tensor_name.to_ascii_lowercase();
    if lower.contains("hyper_connection")
        || lower.contains("lm_head")
        || lower.contains("embed")
        || lower.contains("index_qk")
        || lower.contains("shared_expert_gate")
        || lower.ends_with(".gate.weight")
    {
        return false;
    }
    lower.contains("qkv")
        || lower.contains("q_proj")
        || lower.contains("k_proj")
        || lower.contains("v_proj")
        || lower.contains("o_proj")
        || lower.contains("out_proj")
        || lower.contains("in_proj_z")
        || lower.contains("shared_expert.")
}

/// Quantize and upload a Qwen4 dense linear weight (`DenseLinearWeight`), attaching a per-channel
/// row-major INT8 shadow (`cublaslt_per_ch`, SQNR >= 38 dB) on eligible QKV/O/Shared/GDN layers
/// so Prefill (`T >= 32`) runs on 596 TOPS `cublasLtMatmul(CUDA_R_8I, CUBLAS_COMPUTE_32I)` while
/// Decode (`M <= 31` or CUDA Graph) remains 100% untouched on W8A16/Humming Group128.
#[allow(clippy::too_many_arguments)]
pub(super) fn quantize_and_upload_qwen4_dense_weight(
    runtime: &Arc<CudaRuntime>,
    tensor_name: &str,
    host: SlicedWeightHost,
    n: usize,
    k: usize,
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
) -> Result<DenseLinearWeight> {
    let pc_host = if dense_quant != DenseQuantMode::Fp16
        && env_qwen4_int8_cublaslt_enabled()
        && is_qwen4_cublaslt_dense_proj(tensor_name)
        && (n % 4) == 0
        && (k % 4) == 0
    {
        host.quantize_per_channel_i8(n, k, CUBLASLT_INT8_PER_CH_SQNR_MIN_DB)
    } else {
        None
    };

    let mut w = quantize_and_upload_dense_weight(
        runtime,
        tensor_name,
        host,
        n,
        k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?;

    if let (DenseLinearWeight::Int8W8A8(arc_w), Some((q_rm, s_ch, sqnr_db))) = (&mut w, pc_host) {
        if let Some(inner) = Arc::get_mut(arc_w) {
            if inner.cublaslt_per_ch.is_none() {
                let qweight_rowmajor =
                    upload_bytes(runtime, bytemuck::cast_slice::<i8, u8>(&q_rm))?;
                let w_scale_ch = upload_f32(runtime, &s_ch)?;
                inner.cublaslt_per_ch = Some(CublasLtInt8PerChannel {
                    qweight_rowmajor,
                    w_scale_ch,
                    sqnr_db,
                });
            }
        }
    }
    Ok(w)
}

/// Resolve Prefill `StaticArena` capacity from `SM75_PREFILL_WS_MB` (Contract C-002 P0-2).
/// Default `"auto"` lifts the old 512 MiB cap safely (up to 768 MiB) so `T=4096` and `T=5120`
/// complete MoE in 1 chunk with zero silent 2-chunk split, while strictly preserving a minimum
/// KV-cache + Pool3 + Vision VRAM floor (`min_kv_floor_bytes`).

/// Pure-GPU Prefill INT8 Tensor Core GEMM via `cublasLtMatmul(CUDA_R_8I, CUBLAS_COMPUTE_32I)`
/// (596 TOPS on SM75, Contract C-002 P0-3).
/// Strictly gated by `allow_prefill_fast` (`!in_cuda_graph && has_prefill && m >= 32`), padding
/// odd `m` up to `m_pad = (m + 3) & !3` so arbitrary prefill lengths always hit SM75 IMMA.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn try_dispatch_qwen4_cublaslt_int8_prefill(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    allow_prefill_fast: bool,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    w: &Int8FlatWeight,
    c_fp16: *mut c_void,
) -> Result<bool> {
    if !allow_prefill_fast
        || m < 32
        || (n % 4) != 0
        || (k % 4) != 0
        || !cublas.is_int8_tensor_core_available()
        || !aot.has_quantize_per_row_i8_fp16()
        || !aot.has_dequant_i32_per_row_col_to_fp16()
    {
        return Ok(false);
    }
    let Some(ref pc) = w.cublaslt_per_ch else {
        return Ok(false);
    };

    // Chunk along M (aligned to 4) so temporary `d_c_i32` stays bounded (<= 96 MiB, clamped to
    // available arena headroom -> 1 single pass for MB = 6144 across all 40 layers, Contract C-403).
    let per_row_bytes = k + 4 + n * 4;
    let avail = arena.remaining_bytes().saturating_sub(4 * 1024 * 1024);
    if per_row_bytes == 0 || avail < per_row_bytes * 4 {
        return Ok(false);
    }
    let cap_m = ((avail.min(CUBLASLT_INT8_PREFILL_SCRATCH_CAP_BYTES) / per_row_bytes) & !3usize)
        .max(4);
    let chunk_m = m.min(cap_m);
    let alloc_m = (chunk_m + 3) & !3usize;

    let mark = arena.checkpoint();
    let res = (|| -> Result<bool> {
        let d_a_i8 = arena.alloc((alloc_m * k).max(16))?;
        let d_row_scale = arena.alloc_typed::<f32>(alloc_m.max(4))?;
        let d_c_i32 = arena.alloc_typed::<i32>((alloc_m * n).max(4))?;

        let mut m_off = 0usize;
        while m_off < m {
            let cm = (m - m_off).min(chunk_m);
            let cm_pad = (cm + 3) & !3usize;
            let a_ptr = (a_fp16 as *const u8).add(m_off * k * 2) as *const c_void;
            let c_ptr = (c_fp16 as *mut u8).add(m_off * n * 2) as *mut c_void;

            aot.quantize_per_row_i8_fp16(
                a_ptr,
                d_a_i8.as_mut_ptr() as *mut i8,
                d_row_scale.as_mut_ptr() as *mut f32,
                cm as i32,
                k as i32,
                stream.raw(),
            )?;
            cublas.gemm_i8_row_major_nt(
                cm_pad as i32,
                n as i32,
                k as i32,
                d_a_i8.device_addr(),
                pc.qweight_rowmajor.device_addr(),
                d_c_i32.device_addr(),
                stream,
            )?;
            aot.dequant_i32_per_row_col_to_fp16(
                d_c_i32.as_ptr() as *const i32,
                d_row_scale.as_ptr() as *const f32,
                pc.w_scale_ch.as_ptr() as *const f32,
                c_ptr,
                cm as i32,
                n as i32,
                stream.raw(),
            )?;
            m_off += cm;
        }
        Ok(true)
    })();
    arena.restore(mark);
    res
}

/// Fused 2-way or 3-way row-sliced `cublasLt` INT8 Prefill GEMM (P0-2 + P0-3):
/// Quantizes `a_fp16 [m, k]` ONCE per chunk and executes contiguous row slices of a fused
/// row-major `[N_total, K]` weight directly into separate output buffers `(c0, c1[, c2])` —
/// eliminating intermediate fused buffers AND 2x/3x redundant `moe_gather` splits!
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn try_dispatch_qwen4_cublaslt_int8_prefill_multi(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    allow_prefill_fast: bool,
    m: usize,
    k: usize,
    a_fp16: *const c_void,
    w: &Int8FlatWeight,
    outputs: &[(usize, *mut c_void)],
) -> Result<bool> {
    if !allow_prefill_fast
        || m < 32
        || (k % 4) != 0
        || outputs.is_empty()
        || !cublas.is_int8_tensor_core_available()
        || !aot.has_quantize_per_row_i8_fp16()
        || !aot.has_dequant_i32_per_row_col_to_fp16()
    {
        return Ok(false);
    }
    let Some(ref pc) = w.cublaslt_per_ch else {
        return Ok(false);
    };
    let mut sum_n = 0usize;
    let mut max_n = 0usize;
    for &(ni, _) in outputs {
        if ni == 0 || (ni % 4) != 0 {
            return Ok(false);
        }
        sum_n += ni;
        max_n = max_n.max(ni);
    }
    if sum_n != w.n {
        return Ok(false);
    }

    let per_row_bytes = k + 4 + max_n * 4;
    let avail = arena.remaining_bytes().saturating_sub(4 * 1024 * 1024);
    if per_row_bytes == 0 || avail < per_row_bytes * 4 {
        return Ok(false);
    }
    let cap_m = ((avail.min(CUBLASLT_INT8_PREFILL_SCRATCH_CAP_BYTES) / per_row_bytes) & !3usize)
        .max(4);
    let chunk_m = m.min(cap_m);
    let alloc_m = (chunk_m + 3) & !3usize;

    let mark = arena.checkpoint();
    let res = (|| -> Result<bool> {
        let d_a_i8 = arena.alloc((alloc_m * k).max(16))?;
        let d_row_scale = arena.alloc_typed::<f32>(alloc_m.max(4))?;
        let d_c_i32 = arena.alloc_typed::<i32>((alloc_m * max_n).max(4))?;

        let mut m_off = 0usize;
        while m_off < m {
            let cm = (m - m_off).min(chunk_m);
            let cm_pad = (cm + 3) & !3usize;
            let a_ptr = (a_fp16 as *const u8).add(m_off * k * 2) as *const c_void;

            aot.quantize_per_row_i8_fp16(
                a_ptr,
                d_a_i8.as_mut_ptr() as *mut i8,
                d_row_scale.as_mut_ptr() as *mut f32,
                cm as i32,
                k as i32,
                stream.raw(),
            )?;

            let mut n_off = 0usize;
            for &(ni, c_base) in outputs {
                let w_slice_addr = pc.qweight_rowmajor.device_addr() + (n_off * k) as u64;
                let s_slice_ptr = (pc.w_scale_ch.as_ptr() as *const f32).add(n_off);
                let c_ptr = (c_base as *mut u8).add(m_off * ni * 2) as *mut c_void;

                cublas.gemm_i8_row_major_nt(
                    cm_pad as i32,
                    ni as i32,
                    k as i32,
                    d_a_i8.device_addr(),
                    w_slice_addr,
                    d_c_i32.device_addr(),
                    stream,
                )?;
                aot.dequant_i32_per_row_col_to_fp16(
                    d_c_i32.as_ptr() as *const i32,
                    d_row_scale.as_ptr() as *const f32,
                    s_slice_ptr,
                    c_ptr,
                    cm as i32,
                    ni as i32,
                    stream.raw(),
                )?;
                n_off += ni;
            }
            m_off += cm;
        }
        Ok(true)
    })();
    arena.restore(mark);
    res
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

/// Contract C-402 / C-106: QSA `index_qk_proj` helper.
/// Default (`SM75_LOCAL_INDEX_QK != "0"`): executes a single local `[M, 2048] @ [2048, 640]^T`
/// FP16 GEMM on already-replicated `d_block_in` + vectorized `FusedSplit2Table::split_fp16` into
/// `(d_qi, d_ki)` — eliminating 40 synchronous AllGather round-trips per 12K chunk while keeping
/// Decode / CUDA Graph 100% untouched! Explicit `SM75_LOCAL_INDEX_QK=0` preserves legacy TP4
/// token-sharded AllGather for Wave 3 A/B comparison.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn project_qsa_index_qk_fp16(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    runtime: &CudaRuntime,
    nccl_comm: Option<&Mutex<NcclComm>>,
    host_pinned_ar: Option<&Arc<HostPinnedAllReduceState>>,
    idx_qk_split_tbl: Option<&FusedSplit2Table>,
    tp: usize,
    rank: usize,
    allow_prefill_fast: bool,
    in_cuda_graph: bool,
    total_tokens: usize,
    idx_q_cols: usize,
    idx_k_cols: usize,
    d_block_in: *const c_void,
    w_idx_ptr: *const c_void,
) -> Result<(*mut c_void, *mut c_void)> {
    let w_idx = w_idx_ptr as *const u8;
    let w_k_ptr = w_idx.add(idx_q_cols * QWEN4_HIDDEN_SIZE * 2) as *const c_void;
    let local_index_qk = env_local_index_qk_enabled();
    let t_pad = total_tokens.div_ceil(tp.max(1)) * tp.max(1);
    let t_loc = t_pad / tp.max(1);
    let can_hp_ag = !in_cuda_graph
        && host_pinned_ar.is_some_and(|hp| {
            let cap = hp.ag_cap_shard_elems();
            t_loc * idx_q_cols <= cap && t_loc * idx_k_cols <= cap
        });
    let use_tp4_split = !local_index_qk
        && allow_prefill_fast
        && env_qsa_prefill_v0220_enabled()
        && total_tokens >= 256
        && tp == 4
        && (can_hp_ag || (runtime.has_nccl() && nccl_comm.is_some()));

    if use_tp4_split {
        let my_start = rank * t_loc;
        let my_t = total_tokens.saturating_sub(my_start).min(t_loc);
        let d_qi = arena.alloc(t_pad * idx_q_cols * 2)?;
        let d_ki = arena.alloc(t_pad * idx_k_cols * 2)?;
        let m_tp = arena.checkpoint();
        let res = (|| -> Result<()> {
            let d_qi_loc = arena.alloc(t_loc * idx_q_cols * 2)?;
            let d_ki_loc = arena.alloc(t_loc * idx_k_cols * 2)?;
            if my_t > 0 {
                let x_sub = (d_block_in as *const u8)
                    .add(my_start * QWEN4_HIDDEN_SIZE * 2)
                    as *const c_void;
                linear_f16_nt(
                    cublas,
                    aot,
                    stream,
                    my_t,
                    idx_q_cols,
                    QWEN4_HIDDEN_SIZE,
                    x_sub,
                    w_idx_ptr,
                    d_qi_loc.as_mut_ptr(),
                )?;
                linear_f16_nt(
                    cublas,
                    aot,
                    stream,
                    my_t,
                    idx_k_cols,
                    QWEN4_HIDDEN_SIZE,
                    x_sub,
                    w_k_ptr,
                    d_ki_loc.as_mut_ptr(),
                )?;
            }
            if can_hp_ag {
                let hp = host_pinned_ar.unwrap();
                let tk_q = hp.submit_allgather_coarse(
                    rank,
                    d_qi_loc.as_ptr(),
                    d_qi.as_mut_ptr(),
                    t_loc * idx_q_cols,
                    stream,
                )?;
                let tk_k = hp.submit_allgather_coarse(
                    rank,
                    d_ki_loc.as_ptr(),
                    d_ki.as_mut_ptr(),
                    t_loc * idx_k_cols,
                    stream,
                )?;
                hp.wait_coarse_ticket(tk_q, stream)?;
                hp.wait_coarse_ticket(tk_k, stream)
            } else {
                let comm = nccl_comm
                    .unwrap()
                    .lock()
                    .map_err(|_| Sm75Error::Internal("NcclComm poisoned".into()))?;
                comm.all_gather_f16(
                    d_qi_loc.as_ptr(),
                    d_qi.as_mut_ptr(),
                    t_loc * idx_q_cols,
                    stream,
                )?;
                comm.all_gather_f16(
                    d_ki_loc.as_ptr(),
                    d_ki.as_mut_ptr(),
                    t_loc * idx_k_cols,
                    stream,
                )
            }
        })();
        arena.restore(m_tp);
        res?;
        return Ok((d_qi.as_mut_ptr(), d_ki.as_mut_ptr()));
    }

    let d_qi = arena.alloc(total_tokens * idx_q_cols * 2)?;
    let d_ki = arena.alloc(total_tokens * idx_k_cols * 2)?;
    if local_index_qk && !in_cuda_graph {
        if let Some(tbl) = idx_qk_split_tbl.filter(|t| t.n0 == idx_q_cols && t.n1 == idx_k_cols) {
            let fused_cols = idx_q_cols + idx_k_cols;
            let fused_bytes = total_tokens * fused_cols * 2;
            if arena.remaining_bytes() >= fused_bytes.saturating_add(8 * 1024 * 1024) {
                let m_qk = arena.checkpoint();
                let split_res = (|| -> Result<()> {
                    let d_qk = arena.alloc(fused_bytes)?;
                    linear_f16_nt(
                        cublas,
                        aot,
                        stream,
                        total_tokens,
                        fused_cols,
                        QWEN4_HIDDEN_SIZE,
                        d_block_in,
                        w_idx_ptr,
                        d_qk.as_mut_ptr(),
                    )?;
                    tbl.split_fp16(
                        aot,
                        runtime,
                        stream,
                        d_qk.as_ptr(),
                        d_qi.as_mut_ptr(),
                        d_ki.as_mut_ptr(),
                        total_tokens,
                    )
                })();
                arena.restore(m_qk);
                split_res?;
                return Ok((d_qi.as_mut_ptr(), d_ki.as_mut_ptr()));
            }
        }
    }
    linear_f16_nt(
        cublas,
        aot,
        stream,
        total_tokens,
        idx_q_cols,
        QWEN4_HIDDEN_SIZE,
        d_block_in,
        w_idx_ptr,
        d_qi.as_mut_ptr(),
    )?;
    linear_f16_nt(
        cublas,
        aot,
        stream,
        total_tokens,
        idx_k_cols,
        QWEN4_HIDDEN_SIZE,
        d_block_in,
        w_k_ptr,
        d_ki.as_mut_ptr(),
    )?;
    Ok((d_qi.as_mut_ptr(), d_ki.as_mut_ptr()))
}

/// Returns `true` iff every adjacent token visibility length in `vis` advances by strictly `+1`
/// (required precondition for lower-triangular causal indexer fast path `k_pos <= (q_start_tok + qi) / 4`).
#[inline]
pub(super) fn is_strict_step1_vis_slice(vis: &[i32]) -> bool {
    vis.windows(2).all(|w| w[1] == w[0] + 1)
}

/// Chunked wrapper around `aot.qsa_topk_fast` (`<= 64` rows per call, `<= 4.51 MiB` arena ws)
/// replacing slow `qsa_persistent_topk` on QSA Prefill (Contract C-002 P0-4).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn run_qsa_topk_fast_chunked(
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    arena: &mut StaticArena,
    d_scores: *const f32,
    d_vis_lens: *const i32,
    d_out_indices: *mut i32,
    num_rows: usize,
    num_cols: usize,
    top_k: usize,
) -> Result<()> {
    if num_rows == 0 {
        return Ok(());
    }
    let chunk = num_rows.min(64);
    let ws_bytes = chunk * SM75_QSA_TOPK_FAST_WS_PER_TOKEN;
    let out_stride = top_k + 1;
    let mark = arena.checkpoint();
    let res = (|| -> Result<()> {
        let d_ws = arena.alloc(ws_bytes)?;
        let mut r_off = 0usize;
        while r_off < num_rows {
            let rc = (num_rows - r_off).min(chunk);
            // `sm75_qsa_topk_fast` requires non-null `scores_in` even on the `vis <= top_k`
            // zero-score-read fast path; pass the aligned workspace address as safe non-null dummy.
            let s_ptr = if d_scores.is_null() {
                d_ws.as_ptr() as *const f32
            } else {
                d_scores.add(r_off * num_cols)
            };
            aot.qsa_topk_fast(
                s_ptr,
                d_vis_lens.add(r_off),
                d_out_indices.add(r_off * out_stride),
                d_ws.as_mut_ptr(),
                (rc * SM75_QSA_TOPK_FAST_WS_PER_TOKEN) as i32,
                rc as i32,
                num_cols as i32,
                top_k as i32,
                stream.raw(),
            )?;
            r_off += rc;
        }
        Ok(())
    })();
    arena.restore(mark);
    res
}

/// Dispatch a `DenseLinearWeight` using zero-act-quant `W8A16` on `M <= 8 && !decode_w8a8`,
/// pre-quantized `(a_int8, a_scale)` (with Humming `m8n8k16` + Stream-K on `M > 8`) when W8A8,
/// zero-act-quant `int8_gemv_w8a16_group128` when W8A16, or FP16 `linear_f16_nt` when FP16.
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
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    match w {
        DenseLinearWeight::Fp16(buf) => {
            linear_f16_nt(cublas, aot, stream, m, n, k, a_fp16, buf.as_ptr(), c_fp16)
        }
        DenseLinearWeight::Int8W8A8(flat) => {
            let use_tc_i8 = !a_int8.is_null()
                && !a_scale.is_null()
                && can_use_transposed_tc_int8_m2_8_for_mode(
                    aot,
                    m,
                    n,
                    k,
                    flat.bs_is_humming_layout,
                    decode_w8a8,
                );
            if m <= 8 && !decode_w8a8 && !use_tc_i8 {
                aot.int8_gemv_w8a16_group128(
                    a_fp16,
                    flat.qweight_flat.as_ptr() as *const i8,
                    flat.w_scale.as_ptr() as *const f32,
                    c_fp16,
                    m as i32,
                    n as i32,
                    k as i32,
                    i32::from(flat.bs_is_humming_layout),
                    stream.raw(),
                )
            } else {
                dispatch_w8a8_int8_weight(
                    aot,
                    stream,
                    num_sms,
                    sk_locks_for_m(locks, m),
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
        DenseLinearWeight::Int8W8A16(flat) => aot.int8_gemv_w8a16_group128(
            a_fp16,
            flat.qweight_flat.as_ptr() as *const i8,
            flat.w_scale.as_ptr() as *const f32,
            c_fp16,
            m as i32,
            n as i32,
            k as i32,
            i32::from(flat.bs_is_humming_layout),
            stream.raw(),
        ),
    }
}

/// Contract C-201.3: Fused SM75 Dense Prefill INT8-g128 -> FP16 GEMM
/// (`SM75_DENSE_INT8_FUSED_PREFILL=1`, default OFF / opt-in). Directly consumes `Int8FlatWeight`
/// (`[K/16, N, 16]` i8 + `[K/128, N]` FP32 scales, setting `SM75_INT8_SCALE_RAW_LAYOUT_BIT`
/// when `!bs_is_humming_layout`) with zero activation quantization and zero `d_c_i32` HBM bounce.
/// Strictly gated on `allow_prefill_fast` (`!in_cuda_graph && has_prefill && T > 64`).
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
    if !allow_prefill_fast
        || m < 32
        || n == 0
        || k == 0
        || (k % INT8_GROUP_SIZE) != 0
        || (w.bs_is_humming_layout && (n % 64) != 0)
        || !env_dense_int8_fused_prefill_enabled()
        || !aot.has_dense_prefill_int8_g128_fp16out_sm75()
    {
        return Ok(false);
    }
    let mut accum_mode = env_moe_prefill_accum_mode();
    if !w.bs_is_humming_layout {
        accum_mode |= SM75_INT8_SCALE_RAW_LAYOUT_BIT;
    }
    match aot.dense_prefill_int8_g128_fp16out_sm75(
        a_fp16,
        w.qweight_flat.as_ptr() as *const i8,
        w.w_scale.as_ptr() as *const f32,
        c_fp16,
        m as i32,
        n as i32,
        k as i32,
        accum_mode,
        stream.raw(),
    ) {
        Ok(()) => Ok(true),
        Err(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            ..
        }) => Ok(false),
        Err(err) => Err(err),
    }
}

/// Dispatch a `DenseLinearWeight` from FP16 activations `a_fp16`:
/// - `Int8W8A8`:
///   - `allow_prefill_fast`: tries Contract C-201.3 `dense_prefill_int8_g128_fp16out_sm75` first
///     (0 act quant, 0 `d_c_i32` bounce), falling back to DynamicGroup128 + Humming IMMA;
///   - `M <= 8 && !decode_w8a8`: zero-act-quant `int8_gemv_w8a16_group128` (0 `quantize_dynamic`);
///   - `M > 8 || decode_w8a8`: DynamicGroup128 quantize into static `Int8ActScratch` with automatic
///     M-chunking when `m * k > scratch.cap_elems` (**ZERO `StaticArena` INT8 spill**), calling
///     Humming `m8n8k16` (`use_stream_k = 1` strictly for `M <= 256` skinny shapes, `sk=0` for `M > 256`) / `__dp4a`.
/// - `Int8W8A16`: tries C-201.3 fused dense prefill when `allow_prefill_fast`, else zero-act-quant
///   `int8_gemv_w8a16_group128` (default for `lm_head_tp`).
/// - `Fp16`: `linear_f16_nt`.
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
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    match w {
        DenseLinearWeight::Fp16(buf) => {
            linear_f16_nt(cublas, aot, stream, m, n, k, a_fp16, buf.as_ptr(), c_fp16)
        }
        DenseLinearWeight::Int8W8A8(flat) => {
            if try_dispatch_qwen4_dense_int8_fused_prefill(
                aot,
                stream,
                allow_prefill_fast,
                m,
                n,
                k,
                a_fp16,
                flat,
                c_fp16,
            )? {
                return Ok(());
            }
            let use_tc_i8 = can_use_transposed_tc_int8_m2_8_for_mode(
                aot,
                m,
                n,
                k,
                flat.bs_is_humming_layout,
                decode_w8a8,
            );
            if m <= 8 && !decode_w8a8 && !use_tc_i8 {
                return aot.int8_gemv_w8a16_group128(
                    a_fp16,
                    flat.qweight_flat.as_ptr() as *const i8,
                    flat.w_scale.as_ptr() as *const f32,
                    c_fp16,
                    m as i32,
                    n as i32,
                    k as i32,
                    i32::from(flat.bs_is_humming_layout),
                    stream.raw(),
                );
            }
            let chunk_m = int8_scratch_chunk_rows(scratch.cap_elems, k);
            if chunk_m > 0 {
                let q_ptr = scratch.q_buf.raw_mut_ptr() as *mut i8;
                let s_ptr = scratch.s_buf.raw_mut_ptr() as *mut f32;
                let mut m_off = 0usize;
                while m_off < m {
                    let cm = (m - m_off).min(chunk_m);
                    let a_chunk = (a_fp16 as *const u8).add(m_off * k * 2) as *const c_void;
                    let c_chunk = (c_fp16 as *mut u8).add(m_off * n * 2) as *mut c_void;
                    let cm_tc_i8 = can_use_transposed_tc_int8_m2_8_for_mode(
                        aot,
                        cm,
                        n,
                        k,
                        flat.bs_is_humming_layout,
                        decode_w8a8,
                    );
                    if cm <= 8 && !decode_w8a8 && !cm_tc_i8 {
                        aot.int8_gemv_w8a16_group128(
                            a_chunk,
                            flat.qweight_flat.as_ptr() as *const i8,
                            flat.w_scale.as_ptr() as *const f32,
                            c_chunk,
                            cm as i32,
                            n as i32,
                            k as i32,
                            i32::from(flat.bs_is_humming_layout),
                            stream.raw(),
                        )?;
                    } else {
                        aot.quantize_dynamic_group128_fp16_to_int8(
                            a_chunk,
                            q_ptr,
                            s_ptr,
                            cm as i32,
                            k as i32,
                            stream.raw(),
                        )?;
                        dispatch_w8a8_int8_weight(
                            aot,
                            stream,
                            num_sms,
                            sk_locks_for_m(locks, cm),
                            cm,
                            n,
                            k,
                            q_ptr as *const i8,
                            s_ptr as *const f32,
                            flat,
                            c_chunk,
                        )?;
                    }
                    m_off += cm;
                }
                Ok(())
            } else {
                let (q_ptr, s_ptr, mark) = acquire_int8_act_ptrs(scratch, arena, m, k)?;
                let res = (|| -> Result<()> {
                    aot.quantize_dynamic_group128_fp16_to_int8(
                        a_fp16,
                        q_ptr,
                        s_ptr,
                        m as i32,
                        k as i32,
                        stream.raw(),
                    )?;
                    dispatch_w8a8_int8_weight(
                        aot,
                        stream,
                        num_sms,
                        sk_locks_for_m(locks, m),
                        m,
                        n,
                        k,
                        q_ptr as *const i8,
                        s_ptr as *const f32,
                        flat,
                        c_fp16,
                    )
                })();
                if let Some(m_ck) = mark {
                    arena.restore(m_ck);
                }
                res
            }
        }
        DenseLinearWeight::Int8W8A16(flat) => {
            if try_dispatch_qwen4_dense_int8_fused_prefill(
                aot,
                stream,
                allow_prefill_fast,
                m,
                n,
                k,
                a_fp16,
                flat,
                c_fp16,
            )? {
                return Ok(());
            }
            aot.int8_gemv_w8a16_group128(
                a_fp16,
                flat.qweight_flat.as_ptr() as *const i8,
                flat.w_scale.as_ptr() as *const f32,
                c_fp16,
                m as i32,
                n as i32,
                k as i32,
                i32::from(flat.bs_is_humming_layout),
                stream.raw(),
            )
        }
    }
}

/// Decode / general wrapper preserving zero-diff semantics when `allow_prefill_fast == false`.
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
    dispatch_dense_linear_with_prefill(
        aot,
        cublas,
        stream,
        arena,
        scratch,
        num_sms,
        decode_w8a8,
        locks,
        false,
        m,
        n,
        k,
        a_fp16,
        w,
        c_fp16,
    )
}

/// Check whether Skinny NVFP4 MoE (`M <= 32`, W2 `§11r` + v0.2.2.0 `SPLIT_U=3`) duplicate VEC4
/// weight layout is enabled. Because VEC4 keeps a second `~4.2 GiB/GPU` copy alongside Humming
/// prefill weights, it defaults to OFF on `<= 18 GiB` GPUs (e.g. 16 GiB Tesla T10, preserving
/// `~7.0 GiB / 2.35M` NVFP4 KV tokens and `~6.4 GiB / 2.15M` DFlash2-7 KV tokens) and
/// auto-enables on `>= 20 GiB` GPUs. Override explicitly with `SM75_SKINNY_MOE_NVFP4=1` (on)
/// or `0` (off).
#[inline]
pub(super) fn env_skinny_moe_nvfp4_enabled(total_vram_bytes: usize) -> bool {
    match std::env::var("SM75_SKINNY_MOE_NVFP4")
        .ok()
        .as_deref()
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("1" | "true" | "on" | "yes") => true,
        Some("0" | "false" | "off" | "no") => false,
        _ => total_vram_bytes >= 20 * 1024 * 1024 * 1024,
    }
}

/// Check whether experimental `§11r` `sm75_qsa_union_page_verify_m2_8` is enabled.
/// Real Tesla T10 silicon benchmarks show 8-Q-head `sm75_qsa_paged_wmma` is ~3.0x faster than
/// 2-head-pair union bitmap re-scan (`242 us` vs `737 us`), so default OFF (opt-in via
/// `SM75_QSA_UNION_VERIFY=1`), while 3.39x-faster `sm75_qsa_scorer_hmma_m16n8k8` stays ON.
#[inline]
pub(super) fn env_qsa_union_verify_enabled() -> bool {
    matches!(
        std::env::var("SM75_QSA_UNION_VERIFY")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "true" | "on" | "yes")
    )
}

/// Check whether Zero-Bubble Split-Verify L0/L1 dual CUDA Graphs (overlapping PLE CPU lookup + H2D
/// on `copy_stream` with L0 GPU execution) are enabled (default `true`; opt-out via `SM75_SPLIT_VERIFY_GRAPH=0`).
#[inline]
pub(super) fn env_split_verify_graph_enabled() -> bool {
    !matches!(
        std::env::var("SM75_SPLIT_VERIFY_GRAPH")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("0" | "false" | "off" | "no")
    )
}

/// Quantize `lm_head_tp` into symmetric group-128 INT4-QPN4 (`q in [-8, +7]` stored offset by `+8`
/// as low/high nibble in `[N, K/2]` u8 + per-group FP16 scale `[N, K/128]`), matching
/// `sm75_lm_head_int4_qpn4_certify_fp16` bit-for-bit. Only invoked when `config.lm_head_certify_qpn4 == true`.
pub(super) fn quantize_lm_head_int4_qpn4_g128(
    host: &SlicedWeightHost,
    n: usize,
    k: usize,
) -> (Vec<u8>, Vec<u16>) {
    let groups = k / INT8_GROUP_SIZE;
    let k_half = k / 2;
    let mut qweight = vec![0u8; n * k_half];
    let mut w_scale = vec![0u16; n * groups];

    match host {
        SlicedWeightHost::Bf16(src) => {
            qweight
                .par_chunks_mut(k_half)
                .zip(w_scale.par_chunks_mut(groups))
                .enumerate()
                .for_each(|(r, (q_row, s_row))| {
                    let row = &src[r * k..(r + 1) * k];
                    for g in 0..groups {
                        let base = g * INT8_GROUP_SIZE;
                        let mut amax = 0.0f32;
                        for j in 0..INT8_GROUP_SIZE {
                            amax = amax.max(bf16_bits_to_f32(row[base + j]).abs());
                        }
                        let scale = (amax / 7.0f32).max(1e-30f32);
                        let inv = 1.0f32 / scale;
                        s_row[g] = f32_to_f16_bits_clamped(scale);
                        let q_base = g * (INT8_GROUP_SIZE / 2);
                        for j in 0..(INT8_GROUP_SIZE / 2) {
                            let v0 = bf16_bits_to_f32(row[base + j * 2]);
                            let v1 = bf16_bits_to_f32(row[base + j * 2 + 1]);
                            let q0 = ((v0 * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                            let q1 = ((v1 * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                            q_row[q_base + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                        }
                    }
                });
        }
        SlicedWeightHost::Fp16(src) => {
            qweight
                .par_chunks_mut(k_half)
                .zip(w_scale.par_chunks_mut(groups))
                .enumerate()
                .for_each(|(r, (q_row, s_row))| {
                    let row = &src[r * k..(r + 1) * k];
                    for g in 0..groups {
                        let base = g * INT8_GROUP_SIZE;
                        let mut amax = 0.0f32;
                        for j in 0..INT8_GROUP_SIZE {
                            amax = amax.max(f16_bits_to_f32(row[base + j]).abs());
                        }
                        let scale = (amax / 7.0f32).max(1e-30f32);
                        let inv = 1.0f32 / scale;
                        s_row[g] = f32_to_f16_bits_clamped(scale);
                        let q_base = g * (INT8_GROUP_SIZE / 2);
                        for j in 0..(INT8_GROUP_SIZE / 2) {
                            let v0 = f16_bits_to_f32(row[base + j * 2]);
                            let v1 = f16_bits_to_f32(row[base + j * 2 + 1]);
                            let q0 = ((v0 * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                            let q1 = ((v1 * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                            q_row[q_base + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                        }
                    }
                });
        }
        SlicedWeightHost::Fp32(src) => {
            qweight
                .par_chunks_mut(k_half)
                .zip(w_scale.par_chunks_mut(groups))
                .enumerate()
                .for_each(|(r, (q_row, s_row))| {
                    let row = &src[r * k..(r + 1) * k];
                    for g in 0..groups {
                        let base = g * INT8_GROUP_SIZE;
                        let mut amax = 0.0f32;
                        for j in 0..INT8_GROUP_SIZE {
                            amax = amax.max(row[base + j].abs());
                        }
                        let scale = (amax / 7.0f32).max(1e-30f32);
                        let inv = 1.0f32 / scale;
                        s_row[g] = f32_to_f16_bits_clamped(scale);
                        let q_base = g * (INT8_GROUP_SIZE / 2);
                        for j in 0..(INT8_GROUP_SIZE / 2) {
                            let v0 = row[base + j * 2];
                            let v1 = row[base + j * 2 + 1];
                            let q0 = ((v0 * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                            let q1 = ((v1 * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                            q_row[q_base + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                        }
                    }
                });
        }
    }
    (qweight, w_scale)
}
