//! Zero-overhead SM75 GEMM / GEMV / Humming AOT / cuBLASLt linear dispatch primitives.
//!
//! All hot-path launchers are monomorphized and `#[inline(always)]` with ZERO `&dyn` dispatch
//! and ZERO heap allocations, preserving exact Qwen4/Qwen3.8/Muse/DFlash2 thresholds.

use crate::common::weights::{
    upload_bytes, DenseLinearWeight, HummingFp8LinearWeight, Int8FlatWeight, Nvfp4LinearWeight,
    FP8_BLOCK_SIZE,
};
use crate::context::{env_int8_cublaslt_prefill, transposed_tc_int8_min_m};
use sm75_aot_sys::types::Sm75HummingInt8GemmArgs;
use sm75_aot_sys::{
    Sm75AotLibrary, Sm75HummingGemmArgs, Sm75HummingGemmKind, Sm75HummingWeightDType,
    SM75_ERR_UNSUPPORTED, SM75_INT8_SCALE_RAW_LAYOUT_BIT,
    SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED, SM75_MOE_PREFILL_ACCUM_FP32_EXACT,
};
use sm75_core::{Result, Sm75Error};
use sm75_cuda::{
    align_up, is_thread_local_capture_active, CublasHandle, CudaEvent, CudaRuntime, CudaStream,
    DeviceBuffer, StaticArena,
};
use sm75_loader::INT8_GROUP_SIZE;
use std::ffi::c_void;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};

/// Default temporary `cublasLt` INT8 Prefill GEMM output scratch cap (`96 MiB`, safely clamped
/// to available `StaticArena` headroom) so large prefill chunks execute in 1 single pass.
pub const DEFAULT_CUBLASLT_INT8_PREFILL_SCRATCH_CAP_BYTES: usize = 96 * 1024 * 1024;

/// Parse `SM75_DENSE_INT8_FUSED_PREFILL` (Contract C-201.3, default OFF / opt-in).
#[inline]
pub fn parse_dense_int8_fused_prefill_env(val: Option<&str>) -> bool {
    matches!(
        val.map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("1" | "true" | "yes" | "on" | "enabled")
    )
}

/// Contract C-201.3 Fused Dense Prefill INT8-g128 -> FP16 GEMM toggle
/// (`SM75_DENSE_INT8_FUSED_PREFILL=1`, default OFF / opt-in).
#[inline(always)]
pub fn env_dense_int8_fused_prefill_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        parse_dense_int8_fused_prefill_env(
            std::env::var("SM75_DENSE_INT8_FUSED_PREFILL")
                .ok()
                .as_deref(),
        )
    })
}

/// Parse `SM75_MOE_PREFILL_ACCUM=fp32|fp16_prescaled` (default `SM75_MOE_PREFILL_ACCUM_FP32_EXACT`).
#[inline]
pub fn parse_prefill_accum_mode(raw: Option<&str>) -> i32 {
    match raw
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("fp16_prescaled" | "fp16" | "1") => SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED,
        _ => SM75_MOE_PREFILL_ACCUM_FP32_EXACT,
    }
}

/// Cached prefill accumulator mode (`SM75_MOE_PREFILL_ACCUM`, default lossless FP32).
#[inline(always)]
pub fn env_prefill_accum_mode() -> i32 {
    static CACHED: OnceLock<i32> = OnceLock::new();
    *CACHED.get_or_init(|| {
        parse_prefill_accum_mode(std::env::var("SM75_MOE_PREFILL_ACCUM").ok().as_deref())
    })
}

/// Check opt-in override `SM75_RT_INT8_DECODE_W8A8=1`.
/// Default (`false`): all `M <= 8` dense projections run zero-activation-quant `W8A16` GEMV
/// (`int8_gemv_w8a16_group128`, ~500 GB/s bandwidth and ~2.4x lower KL than W8A8).
#[inline(always)]
pub fn env_int8_decode_w8a8() -> bool {
    std::env::var("SM75_RT_INT8_DECODE_W8A8")
        .ok()
        .as_deref()
        .is_some_and(|v| v.trim() == "1")
}

/// Dual-path W8A8 execution route selected per pre-quantized GEMM call (`Contract C-R1B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Int8W8A8DispatchPath {
    /// Skinny-batch `M <= 8` (or fallback when shape is not in Humming registry):
    /// custom `__dp4a` `sm75_int8_gemv_w8a8_group128`.
    Dp4aGemv,
    /// Compute-bound `M > 8`: Humming SM75 `mma.sync.aligned.m8n8k16` 2x IMMA Tensor Core.
    HummingImma,
}

/// Wave R1-B.2 unified execution route for `Int8Group128` dense weights (`Contract C-R1B.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Int8DispatchPath {
    /// Decode/verify `M <= 8` default (`!decode_w8a8`): zero-act-quant `int8_gemv_w8a16_group128`.
    W8A16Gemv,
    /// Explicit `SM75_RT_INT8_DECODE_W8A8=1` on `M <= 8`, or `M > 8` fallback when not in Humming:
    /// `__dp4a` `int8_gemv_w8a8_group128`.
    Dp4aW8A8Gemv,
    /// Prefill `M > 8` skinny-N (`N <= 512 && K >= 2048`) with valid `locks`:
    /// Humming SM75 `m8n8k16` 2x IMMA with Stream-K (`use_stream_k = 1`).
    HummingImmaSk,
    /// Prefill `M > 8` standard shapes: Humming SM75 `m8n8k16` 2x IMMA (`use_stream_k = 0`).
    HummingImma,
}

/// Returns `true` when shape `(n, k)` qualifies for Humming SM75 INT8 Stream-K (`use_stream_k = 1`).
#[inline(always)]
pub const fn humming_int8_prefers_stream_k(n: usize, k: usize) -> bool {
    n <= 512 && k >= 2048
}

/// Gate Humming INT8 Stream-K (`sk=1`) strictly to `M <= 256` so large prefill chunks (`M > 256`)
/// dispatch deterministic `sk=0` without Stream-K reduction lock overhead.
#[inline(always)]
pub fn sk_locks_for_m(locks: *mut i32, m: usize) -> *mut i32 {
    if m <= 256 {
        locks
    } else {
        std::ptr::null_mut()
    }
}

/// Select the SM75 W8A8 dispatch path for batch size `m` (`Contract C-R1B`).
#[inline(always)]
pub const fn select_w8a8_dispatch_path(
    m: usize,
    humming_supported: bool,
    bs_is_humming_layout: bool,
) -> Int8W8A8DispatchPath {
    if m > 8 && humming_supported && bs_is_humming_layout {
        Int8W8A8DispatchPath::HummingImma
    } else {
        Int8W8A8DispatchPath::Dp4aGemv
    }
}

/// Select the Wave R1-B.2 SM75 INT8 execution path for `Int8W8A8` weights (`Contract C-R1B.2`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub const fn select_int8_dispatch_path(
    m: usize,
    n: usize,
    k: usize,
    decode_w8a8: bool,
    humming_supported: bool,
    humming_sk_supported: bool,
    bs_is_humming_layout: bool,
    has_locks: bool,
) -> Int8DispatchPath {
    if m <= 8 && !decode_w8a8 {
        Int8DispatchPath::W8A16Gemv
    } else if m > 8 && humming_supported && bs_is_humming_layout {
        if humming_sk_supported && has_locks && humming_int8_prefers_stream_k(n, k) {
            Int8DispatchPath::HummingImmaSk
        } else {
            Int8DispatchPath::HummingImma
        }
    } else {
        Int8DispatchPath::Dp4aW8A8Gemv
    }
}

/// Check whether SM75-exclusive Transposed TC INT8 Group128 IMMA (`M=min_m..=8`, 130 TOPS) is
/// eligible respecting `decode_w8a8` and `SM75_RT_TRANSPOSED_TC_MIN_M` (F07: default `4`).
#[inline(always)]
pub fn can_use_transposed_tc_int8_m2_8_for_mode(
    aot: &Sm75AotLibrary,
    m: usize,
    n: usize,
    k: usize,
    bs_is_humming_layout: bool,
    decode_w8a8: bool,
) -> bool {
    let min_m = transposed_tc_int8_min_m(decode_w8a8);
    m >= min_m
        && m <= 8
        && aot.has_transposed_tc_gemm()
        && (k % INT8_GROUP_SIZE) == 0
        && (!bs_is_humming_layout || (n % 64) == 0)
}

/// Check whether SM75-exclusive Transposed TC INT8 Group128 IMMA (`m=2..=8`, 130 TOPS) is eligible.
#[inline(always)]
pub fn can_use_transposed_tc_int8_m2_8(
    aot: &Sm75AotLibrary,
    m: usize,
    n: usize,
    k: usize,
    bs_is_humming_layout: bool,
) -> bool {
    (2..=8).contains(&m)
        && aot.has_transposed_tc_gemm()
        && (k % INT8_GROUP_SIZE) == 0
        && (!bs_is_humming_layout || (n % 64) == 0)
}

/// Stream-K + `preferred_block_m` launch policy for Muse-Glimmer & Muse DFlash-2 NVFP4 Humming GEMMs:
/// - `m > 16`: `(use_sk = 0, bm = 64)` eliminating 2x weight re-read on `m = 17..=32`+.
/// - `m <= 16`: bit-deterministic `(0, 16)` by default so atomic Stream-K reduction order can never
///   cause 1-ULP greedy tie flips; opt-in `force_sk` with `has_locks` selects `(1, 0)`.
#[inline(always)]
pub const fn muse_humming_nvfp4_launch_policy(
    m: usize,
    _n: usize,
    _num_sms: u32,
    has_locks: bool,
    force_sk: bool,
) -> (i32, u32) {
    if m > 16 {
        (0, 64)
    } else if has_locks && force_sk {
        (1, 0)
    } else {
        (0, 16)
    }
}

/// Stream-K gating policy for `Qwen3.8-27B-NVFP4` dense linear & `lm_head` Humming GEMMs.
/// Only small-N single-M-tile shapes (`m <= 16 && n <= 512`) may enable Stream-K; all large-N
/// MLP and vocab-sharded `lm_head` shapes run deterministic `use_stream_k = 0`.
#[inline(always)]
pub const fn q38_nvfp4_use_stream_k(m: usize, n: usize, has_locks: bool) -> i32 {
    if m <= 16 && n <= 512 && has_locks {
        1
    } else {
        0
    }
}

/// Compute M-dimension chunk rows fitting inside static `Int8ActScratch` (`cap_elems`),
/// aligned down to 64 when `>= 64` for Humming SM75 `block_m=64` Tensor Core efficiency.
#[inline(always)]
pub const fn int8_scratch_chunk_rows(cap_elems: usize, k: usize) -> usize {
    if k == 0 || cap_elems < k {
        return 0;
    }
    let raw = cap_elems / k;
    if raw >= 64 {
        (raw / 64) * 64
    } else {
        raw
    }
}

/// Static fixed-address GPU INT8 activation quantization scratch (`q_buf` i8 + `s_buf` f32)
/// allocated once before KV pool sizing so CUDA Graphs and chunked prefills see constant addresses.
pub struct Int8ActScratch {
    pub q_buf: DeviceBuffer,
    pub s_buf: DeviceBuffer,
    pub cap_elems: usize,
}

impl Int8ActScratch {
    pub fn allocate(runtime: &Arc<CudaRuntime>, need_w8a8: bool, cap_elems_req: usize) -> Result<Self> {
        if !need_w8a8 || cap_elems_req == 0 {
            return Ok(Self {
                q_buf: runtime.alloc_device(16)?,
                s_buf: runtime.alloc_device(16)?,
                cap_elems: 0,
            });
        }
        let cap_elems = cap_elems_req.clamp(1024 * 1024, 16 * 1024 * 1024);
        let cap_groups = cap_elems.div_ceil(INT8_GROUP_SIZE);
        Ok(Self {
            q_buf: runtime.alloc_device(cap_elems)?,
            s_buf: runtime.alloc_device((cap_groups * 4).max(16))?,
            cap_elems,
        })
    }

    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.q_buf.len() + self.s_buf.len()
    }
}

/// Extended static INT8 activation quantization scratch pairing [`Int8ActScratch`] with a
/// fixed-address FP32 Split-K partial reduction buffer (`hc_down_partial`) for HyperConnection
/// W8A16 decode & FP16 Stage-2a Split-K=4 prefill.
///
/// Implements `Deref<Target = Int8ActScratch>` so `&HcInt8ActScratch` coerces directly to
/// `&Int8ActScratch` across all shared `common::gemm::*` dispatchers while keeping
/// [`Int8ActScratch`]'s 3-field layout 100% backward-compatible for Qwen3.8 and Muse.
pub struct HcInt8ActScratch {
    pub base: Int8ActScratch,
    pub hc_down_partial: DeviceBuffer,
}

impl HcInt8ActScratch {
    pub fn allocate(
        runtime: &Arc<CudaRuntime>,
        need_w8a8: bool,
        cap_elems_req: usize,
        hc_partial_bytes: usize,
    ) -> Result<Self> {
        let base = Int8ActScratch::allocate(runtime, need_w8a8, cap_elems_req)?;
        let hc_down_partial = runtime.alloc_device(hc_partial_bytes.max(16))?;
        Ok(Self {
            base,
            hc_down_partial,
        })
    }

    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.base.vram_bytes() + self.hc_down_partial.len()
    }
}

impl Deref for HcInt8ActScratch {
    type Target = Int8ActScratch;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.base
    }
}

impl DerefMut for HcInt8ActScratch {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.base
    }
}

/// Acquire `(d_act_q, d_act_s, optional_arena_checkpoint)` for quantizing `[m, k]` FP16 -> INT8.
/// Prefers fixed-address `Int8ActScratch` (100% CUDA Graph safe), spilling to `StaticArena` only
/// when static scratch cannot hold `[m, k]`.
#[inline(always)]
pub fn acquire_int8_act_ptrs(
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

/// Linear FP16 NT dispatch on SM75 (Tesla T10):
/// - `M in 2..=8` with `N > 32`: W2 Transposed TC HMMA (`sm75_transposed_tc_gemm_fp16_m2_8`)
///   when available (eliminates cuBLAS small-M tile padding);
/// - `M == 1` (or fallback `M <= 4`, or tiny `N <= 32` with `M <= 8`): custom coop GEMV (`sm75_fp16_gemv_nt`);
/// - `M > 8` (or fallback): cuBLAS Tensor Core GEMM (`cublasGemmEx`, `CUBLAS_COMPUTE_32F` + `TENSOR_OP`).
///
/// # Safety
/// Device pointers `a`, `b`, `c` must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_fp16_gemm(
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

/// Explicit-stream variant of [`launch_fp16_gemm`] ensuring cuBLAS FP16 Tensor Core GEMMs
/// execute on `stream` without racing sibling streams (used by [`Fp8HalfRing`] & prefill overlap).
///
/// # Safety
/// Device pointers `a`, `b`, `c` must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_fp16_gemm_on_stream(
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
    if m < 256 {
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
    }
    cublas.gemm_f16_row_major_nt_on_stream(
        m as i32, n as i32, k as i32, 1.0, a, b, 0.0, c, stream,
    )
}

/// Native FP8 block-scaled linear dispatch: dequantizes `[n, k]` FP8 E4M3 weight into a temporary
/// `StaticArena` FP16 buffer via `aot.fp8_dequant_f16` and launches [`launch_fp16_gemm`].
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_fp8_linear(
    cublas: &CublasHandle,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    arena: &mut StaticArena,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    w_fp8: *const u8,
    scale_inv: *const c_void,
    scale_is_bf16: bool,
    block_r: usize,
    block_c: usize,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let mark = arena.checkpoint();
    let res = (|| -> Result<()> {
        let d_w_f16 = arena.alloc((n * k * 2).max(16))?;
        aot.fp8_dequant_f16(
            w_fp8,
            scale_inv,
            i32::from(scale_is_bf16),
            d_w_f16.as_mut_ptr(),
            n as i32,
            k as i32,
            block_r as i32,
            block_c as i32,
            stream.raw(),
        )?;
        launch_fp16_gemm(cublas, aot, stream, m, n, k, a_fp16, d_w_f16.as_ptr(), c_fp16)
    })();
    arena.restore(mark);
    res
}

/// Humming SM75 AOT `W4A16_NVFP4` dense linear dispatch with explicit `(use_stream_k, preferred_bm)`
/// and automatic `SM75_ERR_UNSUPPORTED` retry fallback to `(sk=0, bm=16)`.
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_nvfp4_linear(
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    num_sms: u32,
    locks: *mut i32,
    use_stream_k: i32,
    preferred_bm: u32,
    m: usize,
    a_fp16: *const c_void,
    w: &Nvfp4LinearWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || w.shape_n == 0 || w.shape_k == 0 {
        return Ok(());
    }
    let mut args = Sm75HummingGemmArgs {
        a: a_fp16,
        b: w.repacked.as_ptr(),
        c: c_fp16,
        bs: w.scale.as_ptr(),
        bs2: w.scale2.as_ptr(),
        sorted_ids: std::ptr::null(),
        expert_ids: std::ptr::null(),
        num_tokens_padded: std::ptr::null(),
        expert_layout: std::ptr::null(),
        routed_scale: std::ptr::null(),
        locks: if use_stream_k != 0 {
            locks
        } else {
            std::ptr::null_mut()
        },
        shape_m: m as u32,
        shape_n: w.shape_n as u32,
        shape_k: w.shape_k as u32,
        num_experts: 0,
        top_k: 1,
        num_sms,
        gemm_kind: Sm75HummingGemmKind::Dense as i32,
        weight_dtype: Sm75HummingWeightDType::Nvfp4E2M1 as i32,
        use_routed_scale: 0,
        use_stream_k,
    };
    match aot.humming_gemm_bm(&args, preferred_bm, stream.raw()) {
        Ok(()) => Ok(()),
        Err(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            ..
        }) if preferred_bm != 16 || args.use_stream_k != 0 => {
            args.use_stream_k = 0;
            args.locks = std::ptr::null_mut();
            aot.humming_gemm_bm(&args, 16, stream.raw())
        }
        Err(err) => Err(err),
    }
}

/// Check whether `libhumming_sm75_aot.so` has a registered dense `FP8_E4M3` block-128x128 kernel
/// for `(shape_n, shape_k)` (strictly requiring `N % 128 == 0 && K % 128 == 0`).
#[inline]
pub fn humming_fp8_dense_kernel_available(
    aot: &Sm75AotLibrary,
    shape_n: usize,
    shape_k: usize,
) -> bool {
    if shape_n == 0
        || shape_k == 0
        || (shape_n % FP8_BLOCK_SIZE) != 0
        || (shape_k % FP8_BLOCK_SIZE) != 0
    {
        return false;
    }
    aot.humming_select_block_m(
        Sm75HummingGemmKind::Dense as i32,
        Sm75HummingWeightDType::Fp8E4M3 as i32,
        0,
        1,
        shape_n as u32,
        shape_k as u32,
        0,
        1,
    )
    .is_ok_and(|bm| bm > 0)
}

/// Humming SM75 AOT native 1-byte `W8A16_FP8` (`FP8_E4M3`, block `128x128`) dense linear dispatch.
///
/// - Decode (`m <= 32`): `preferred_bm = 16`, `use_stream_k = !locks.is_null()` (matching Qwen3.8's
///   compiled `bs=[16,64,128]` `sk=1` tiles where `bk == 128 == kGroupSize`).
/// - Prefill (`m > 32`): `preferred_bm = 64`, `use_stream_k = 0` (deterministic `bs=[64,64,64]`).
/// - Automatic `SM75_ERR_UNSUPPORTED` retry fallback to `(sk=0, bm=16)` (100% CUDA-Graph-safe).
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_humming_fp8_linear(
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    num_sms: u32,
    locks: *mut i32,
    m: usize,
    a_fp16: *const c_void,
    w: &HummingFp8LinearWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || w.shape_n == 0 || w.shape_k == 0 {
        return Ok(());
    }
    let use_stream_k = i32::from(m <= 32 && !locks.is_null());
    let preferred_bm: u32 = if m > 32 { 64 } else { 16 };
    let mut args = Sm75HummingGemmArgs {
        a: a_fp16,
        b: w.repacked.as_ptr(),
        c: c_fp16,
        bs: w.scale_f32.as_ptr(),
        bs2: std::ptr::null(),
        sorted_ids: std::ptr::null(),
        expert_ids: std::ptr::null(),
        num_tokens_padded: std::ptr::null(),
        expert_layout: std::ptr::null(),
        routed_scale: std::ptr::null(),
        locks: if use_stream_k != 0 {
            locks
        } else {
            std::ptr::null_mut()
        },
        shape_m: m as u32,
        shape_n: w.shape_n as u32,
        shape_k: w.shape_k as u32,
        num_experts: 0,
        top_k: 1,
        num_sms,
        gemm_kind: Sm75HummingGemmKind::Dense as i32,
        weight_dtype: Sm75HummingWeightDType::Fp8E4M3 as i32,
        use_routed_scale: 0,
        use_stream_k,
    };
    match aot.humming_gemm_bm(&args, preferred_bm, stream.raw()) {
        Ok(()) => Ok(()),
        Err(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            ..
        }) if preferred_bm != 16 || args.use_stream_k != 0 => {
            args.use_stream_k = 0;
            args.locks = std::ptr::null_mut();
            aot.humming_gemm_bm(&args, 16, stream.raw())
        }
        Err(err) => Err(err),
    }
}

/// Zero-activation-quantization SM75 INT8 W8A16 Group128 GEMV launcher.
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_int8_w8a16_linear(
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    w: &Int8FlatWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    aot.int8_gemv_w8a16_group128(
        a_fp16,
        w.qweight_flat.as_ptr() as *const i8,
        w.w_scale.as_ptr() as *const f32,
        c_fp16,
        m as i32,
        n as i32,
        k as i32,
        i32::from(w.bs_is_humming_layout),
        stream.raw(),
    )
}

/// Opt-in F08 pure-GPU prefill dispatch (`SM75_INT8_CUBLASLT_PREFILL=1`) executing
/// `quantize_per_row_i8_fp16 -> cublas.gemm_i8_row_major_nt -> dequant_i32_per_row_col_to_fp16`
/// on smooth `M >= 256` projections with per-channel SQNR >= 38 dB (ZERO host sync / PCIe copies;
/// falls back cleanly to INT8 Group128 if either AOT kernel is unavailable).
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn try_dispatch_cublaslt_int8_prefill(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    w: &Int8FlatWeight,
    c_fp16: *mut c_void,
) -> Result<bool> {
    if !env_int8_cublaslt_prefill()
        || m < 256
        || is_thread_local_capture_active()
        || !aot.has_quantize_per_row_i8_fp16()
        || !aot.has_dequant_i32_per_row_col_to_fp16()
    {
        return Ok(false);
    }
    try_dispatch_cublaslt_int8_prefill_with_min_m(
        aot, cublas, stream, arena, 256, m, n, k, a_fp16, w, c_fp16,
    )
}

/// Explicit-threshold variant of [`try_dispatch_cublaslt_int8_prefill`] (e.g. Qwen4 `min_m = 32`
/// when its per-channel shadow is attached).
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn try_dispatch_cublaslt_int8_prefill_with_min_m(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    min_m: usize,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    w: &Int8FlatWeight,
    c_fp16: *mut c_void,
) -> Result<bool> {
    if m < min_m
        || is_thread_local_capture_active()
        || !aot.has_quantize_per_row_i8_fp16()
        || !aot.has_dequant_i32_per_row_col_to_fp16()
    {
        return Ok(false);
    }
    let Some(ref pc) = w.cublaslt_per_ch else {
        return Ok(false);
    };
    let need_bytes = m
        .saturating_mul(k)
        .saturating_add(m.saturating_mul(4))
        .saturating_add(m.saturating_mul(n).saturating_mul(4))
        .saturating_add(4096);
    if need_bytes > arena.remaining_bytes() {
        return Ok(false);
    }
    let mark = arena.checkpoint();
    let res = (|| -> Result<bool> {
        let d_a_i8 = arena.alloc((m * k).max(16))?;
        let d_row_scale = arena.alloc_typed::<f32>(m.max(4))?;
        let d_c_i32 = arena.alloc_typed::<i32>((m * n).max(4))?;
        if !cublas.can_run_i8_row_major_nt(
            m as i32,
            n as i32,
            k as i32,
            d_a_i8.device_addr(),
            pc.qweight_rowmajor.device_addr(),
            d_c_i32.device_addr(),
        ) {
            return Ok(false);
        }

        aot.quantize_per_row_i8_fp16(
            a_fp16,
            d_a_i8.as_mut_ptr() as *mut i8,
            d_row_scale.as_mut_ptr() as *mut f32,
            m as i32,
            k as i32,
            stream.raw(),
        )?;
        if !cublas.try_gemm_i8_row_major_nt(
            m as i32,
            n as i32,
            k as i32,
            d_a_i8.device_addr(),
            pc.qweight_rowmajor.device_addr(),
            d_c_i32.device_addr(),
            stream,
        )? {
            return Ok(false);
        }
        aot.dequant_i32_per_row_col_to_fp16(
            d_c_i32.as_ptr() as *const i32,
            d_row_scale.as_ptr() as *const f32,
            pc.w_scale_ch.as_ptr() as *const f32,
            c_fp16,
            m as i32,
            n as i32,
            stream.raw(),
        )?;
        Ok(true)
    })();
    arena.restore(mark);
    res
}

/// Chunked & 4-row-padded pure-GPU `cublasLt` INT8 Prefill GEMM (`CUDA_R_8I`, `CUBLAS_COMPUTE_32I`).
/// Strictly gated by `allow_prefill_fast` (`!in_cuda_graph && m >= 32`), bounding temporary
/// `d_c_i32` workspace to `scratch_cap_bytes` (default [`DEFAULT_CUBLASLT_INT8_PREFILL_SCRATCH_CAP_BYTES`])
/// clamped to `StaticArena` headroom, and padding odd `m` up to `m_pad = (m + 3) & !3` so arbitrary
/// prefill lengths always hit SM75 INT8 IMMA Tensor Cores.
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[allow(clippy::too_many_arguments)]
pub unsafe fn try_dispatch_cublaslt_int8_prefill_chunked(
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
    if !allow_prefill_fast
        || m < 32
        || (n % 4) != 0
        || (k % 4) != 0
        || is_thread_local_capture_active()
        || !cublas.is_int8_tensor_core_available()
        || !aot.has_quantize_per_row_i8_fp16()
        || !aot.has_dequant_i32_per_row_col_to_fp16()
    {
        return Ok(false);
    }
    let Some(ref pc) = w.cublaslt_per_ch else {
        return Ok(false);
    };

    let per_row_bytes = k + 4 + n * 4;
    let avail = arena.remaining_bytes().saturating_sub(4 * 1024 * 1024);
    if per_row_bytes == 0 || avail < per_row_bytes * 4 {
        return Ok(false);
    }
    let eff_scratch_cap = if scratch_cap_bytes > 0 {
        scratch_cap_bytes
    } else {
        DEFAULT_CUBLASLT_INT8_PREFILL_SCRATCH_CAP_BYTES
    };
    let cap_m = ((avail.min(eff_scratch_cap) / per_row_bytes) & !3usize).max(4);
    let chunk_m = m.min(cap_m);
    let alloc_m = (chunk_m + 3) & !3usize;

    let mark = arena.checkpoint();
    let res = (|| -> Result<bool> {
        let d_a_i8 = arena.alloc((alloc_m * k).max(16))?;
        let d_row_scale = arena.alloc_typed::<f32>(alloc_m.max(4))?;
        let d_c_i32 = arena.alloc_typed::<i32>((alloc_m * n).max(4))?;

        // Pre-verify every chunk M shape has a pre-warmed cuBLASLt INT8 plan BEFORE writing
        // any output rows so fallback to SM75 AOT Humming IMMA is 100% atomic with zero partial writes.
        let full_pad = (chunk_m + 3) & !3usize;
        if !cublas.can_run_i8_row_major_nt(
            full_pad as i32,
            n as i32,
            k as i32,
            d_a_i8.device_addr(),
            pc.qweight_rowmajor.device_addr(),
            d_c_i32.device_addr(),
        ) {
            return Ok(false);
        }
        let tail_m = m % chunk_m;
        if tail_m > 0 {
            let tail_pad = (tail_m + 3) & !3usize;
            if tail_pad != full_pad
                && !cublas.can_run_i8_row_major_nt(
                    tail_pad as i32,
                    n as i32,
                    k as i32,
                    d_a_i8.device_addr(),
                    pc.qweight_rowmajor.device_addr(),
                    d_c_i32.device_addr(),
                )
            {
                return Ok(false);
            }
        }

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

/// Fused 2-way or 3-way row-sliced `cublasLt` INT8 Prefill GEMM:
/// quantizes `a_fp16 [m, k]` ONCE per chunk and executes contiguous row slices of a fused
/// row-major `[N_total, K]` weight directly into separate output buffers `(c0, c1[, c2])` —
/// eliminating intermediate fused output buffers and redundant split gathers.
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[allow(clippy::too_many_arguments)]
pub unsafe fn try_dispatch_cublaslt_int8_prefill_multi(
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
    if !allow_prefill_fast
        || m < 32
        || (k % 4) != 0
        || outputs.is_empty()
        || is_thread_local_capture_active()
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
    let eff_scratch_cap = if scratch_cap_bytes > 0 {
        scratch_cap_bytes
    } else {
        DEFAULT_CUBLASLT_INT8_PREFILL_SCRATCH_CAP_BYTES
    };
    let cap_m = ((avail.min(eff_scratch_cap) / per_row_bytes) & !3usize).max(4);
    let chunk_m = m.min(cap_m);
    let alloc_m = (chunk_m + 3) & !3usize;

    let mark = arena.checkpoint();
    let res = (|| -> Result<bool> {
        let d_a_i8 = arena.alloc((alloc_m * k).max(16))?;
        let d_row_scale = arena.alloc_typed::<f32>(alloc_m.max(4))?;
        let d_c_i32 = arena.alloc_typed::<i32>((alloc_m * max_n).max(4))?;

        // Pre-verify every (chunk, output slice) has a pre-warmed cuBLASLt INT8 plan BEFORE
        // writing any output slice so fallback to Humming IMMA is 100% atomic.
        let full_pad = (chunk_m + 3) & !3usize;
        let tail_m = m % chunk_m;
        let tail_pad = if tail_m > 0 { (tail_m + 3) & !3usize } else { full_pad };
        let mut chk_off = 0usize;
        for &(ni, _) in outputs {
            let w_slice_addr = pc.qweight_rowmajor.device_addr() + (chk_off * k) as u64;
            if !cublas.can_run_i8_row_major_nt(
                full_pad as i32,
                ni as i32,
                k as i32,
                d_a_i8.device_addr(),
                w_slice_addr,
                d_c_i32.device_addr(),
            ) || (tail_pad != full_pad
                && !cublas.can_run_i8_row_major_nt(
                    tail_pad as i32,
                    ni as i32,
                    k as i32,
                    d_a_i8.device_addr(),
                    w_slice_addr,
                    d_c_i32.device_addr(),
                ))
            {
                return Ok(false);
            }
            chk_off += ni;
        }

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

/// Pure shape & accumulator-mode eligibility predicate for
/// [`try_dispatch_dense_int8_fused_prefill_with_mode`].
#[inline(always)]
pub const fn dense_int8_fused_prefill_shape_valid(
    m: usize,
    n: usize,
    k: usize,
    bs_is_humming_layout: bool,
    accum_mode: i32,
) -> bool {
    m >= 32
        && n > 0
        && k > 0
        && (k % INT8_GROUP_SIZE) == 0
        && (!bs_is_humming_layout || (n % 64) == 0)
        && (accum_mode == SM75_MOE_PREFILL_ACCUM_FP32_EXACT
            || accum_mode == SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED)
}

/// Explicitly parameterized SM75 Dense Prefill INT8-g128 -> FP16 GEMM dispatcher
/// (`sm75_dense_prefill_int8_g128_fp16out_sm75`, zero `OnceLock` / zero ad-hoc env reads).
///
/// Directly consumes `Int8FlatWeight` (`[K/16, N, 16]` i8 + `[K/128, N]` FP32 scales, setting
/// `SM75_INT8_SCALE_RAW_LAYOUT_BIT` when `!bs_is_humming_layout`) with zero activation
/// quantization, zero cuBLASLt shadow weight VRAM, and zero `d_c_i32` HBM bounce.
///
/// `accum_mode`:
/// - `SM75_MOE_PREFILL_ACCUM_FP32_EXACT` (`0`): exact FP32 inner accumulator.
/// - `SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED` (`1`): 130-TFLOPS 2x HMMA FP16 prescaled accumulator.
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[allow(clippy::too_many_arguments)]
pub unsafe fn try_dispatch_dense_int8_fused_prefill_with_mode(
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    allow_prefill_fast: bool,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    w: &Int8FlatWeight,
    c_fp16: *mut c_void,
    accum_mode: i32,
) -> Result<bool> {
    if !allow_prefill_fast
        || !dense_int8_fused_prefill_shape_valid(m, n, k, w.bs_is_humming_layout, accum_mode)
        || is_thread_local_capture_active()
        || !aot.has_dense_prefill_int8_g128_fp16out_sm75()
    {
        return Ok(false);
    }
    let mut eff_accum_mode = accum_mode;
    if !w.bs_is_humming_layout {
        eff_accum_mode |= SM75_INT8_SCALE_RAW_LAYOUT_BIT;
    }
    match aot.dense_prefill_int8_g128_fp16out_sm75(
        a_fp16,
        w.qweight_flat.as_ptr() as *const i8,
        w.w_scale.as_ptr() as *const f32,
        c_fp16,
        m as i32,
        n as i32,
        k as i32,
        eff_accum_mode,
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

/// Contract C-201.3: Fused SM75 Dense Prefill INT8-g128 -> FP16 GEMM
/// (`SM75_DENSE_INT8_FUSED_PREFILL=1`, default OFF / opt-in). Thin delegate to
/// [`try_dispatch_dense_int8_fused_prefill_with_mode`] preserving legacy env-gated opt-in
/// (defaulting to `SM75_MOE_PREFILL_ACCUM_FP32_EXACT` = `0`).
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[allow(clippy::too_many_arguments)]
pub unsafe fn try_dispatch_dense_int8_fused_prefill(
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
    if !allow_prefill_fast || !env_dense_int8_fused_prefill_enabled() {
        return Ok(false);
    }
    try_dispatch_dense_int8_fused_prefill_with_mode(
        aot,
        stream,
        true,
        m,
        n,
        k,
        a_fp16,
        w,
        c_fp16,
        env_prefill_accum_mode(),
    )
}

/// Dispatch a [`DenseLinearWeight`] from pre-quantized `(a_int8, a_scale)` (with Transposed TC
/// IMMA on `M in tc_min_m..=8` and Humming `m8n8k16` + Stream-K on `M > 8`) when `Int8W8A8`,
/// zero-act-quant `int8_gemv_w8a16_group128` when `Int8W8A16` (or `M <= 8 && !decode_w8a8`),
/// or FP16 [`launch_fp16_gemm`] when `Fp16`.
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_dense_prequant(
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
            launch_fp16_gemm(cublas, aot, stream, m, n, k, a_fp16, buf.as_ptr(), c_fp16)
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
                launch_int8_w8a16_linear(aot, stream, m, n, k, a_fp16, flat, c_fp16)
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
        DenseLinearWeight::Int8W8A16(flat) => {
            launch_int8_w8a16_linear(aot, stream, m, n, k, a_fp16, flat, c_fp16)
        }
    }
}

/// Dispatch a [`DenseLinearWeight`] from FP16 activations `a_fp16` with optional C-201.3 fused
/// dense INT8 prefill (`allow_prefill_fast`) and zero-arena-spill M-chunking into static
/// [`Int8ActScratch`] (accepts `&HcInt8ActScratch` via `Deref`).
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_dense_linear_with_prefill(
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
            launch_fp16_gemm(cublas, aot, stream, m, n, k, a_fp16, buf.as_ptr(), c_fp16)
        }
        DenseLinearWeight::Int8W8A8(flat) => {
            if try_dispatch_dense_int8_fused_prefill(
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
                return launch_int8_w8a16_linear(aot, stream, m, n, k, a_fp16, flat, c_fp16);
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
                        launch_int8_w8a16_linear(aot, stream, cm, n, k, a_chunk, flat, c_chunk)?;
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
            if try_dispatch_dense_int8_fused_prefill(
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
            launch_int8_w8a16_linear(aot, stream, m, n, k, a_fp16, flat, c_fp16)
        }
    }
}

/// Decode / general wrapper around [`dispatch_dense_linear_with_prefill`] with
/// `allow_prefill_fast == false`.
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_dense_linear(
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

/// Dual-path SM75 W8A8 execution on pre-quantized `(a_int8, a_scale)`:
/// - `m in 2..=8` -> SM75-exclusive Transposed TC IMMA (`sm75_transposed_tc_gemm_int8_g128_m2_8`)
///   when available (with automatic fallback to `__dp4a` GEMV);
/// - `m > 8` -> Humming `m8n8k16` IMMA (`sm75_humming_gemm_int8_group128`), enabling `use_stream_k = 1`
///   when `n <= 512 && k >= 2048 && !locks.is_null()` (with automatic `sk=0` then `__dp4a` fallback);
/// - `m == 1` (or fallback) -> `__dp4a` `sm75_int8_gemv_w8a8_group128`.
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_w8a8_int8_weight(
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    num_sms: u32,
    locks: *mut i32,
    m: usize,
    n: usize,
    k: usize,
    a_int8: *const i8,
    a_scale: *const f32,
    w: &Int8FlatWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    debug_assert_eq!(w.n, n);
    debug_assert_eq!(w.k, k);
    if can_use_transposed_tc_int8_m2_8(aot, m, n, k, w.bs_is_humming_layout) {
        match aot.transposed_tc_gemm_int8_g128_m2_8(
            a_int8,
            a_scale,
            w.qweight_flat.as_ptr() as *const i8,
            w.w_scale.as_ptr() as *const f32,
            c_fp16,
            m as i32,
            n as i32,
            k as i32,
            i32::from(w.bs_is_humming_layout),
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
    let humming_ok = w.humming_supported.load(Ordering::Relaxed);
    if matches!(
        select_w8a8_dispatch_path(m, humming_ok, w.bs_is_humming_layout),
        Int8W8A8DispatchPath::HummingImma
    ) {
        let try_sk = !locks.is_null()
            && humming_int8_prefers_stream_k(n, k)
            && w.humming_sk_supported.load(Ordering::Relaxed);
        let mut args = Sm75HummingInt8GemmArgs {
            a: a_int8,
            as_: a_scale,
            b: w.qweight_flat.as_ptr() as *const i8,
            c: c_fp16,
            bs: w.w_scale.as_ptr() as *const f32,
            sorted_ids: std::ptr::null(),
            expert_ids: std::ptr::null(),
            num_tokens_padded: std::ptr::null(),
            expert_layout: std::ptr::null(),
            routed_scale: std::ptr::null(),
            locks: if try_sk { locks } else { std::ptr::null_mut() },
            shape_m: m as u32,
            shape_n: n as u32,
            shape_k: k as u32,
            num_experts: 0,
            top_k: 1,
            num_sms,
            gemm_kind: Sm75HummingGemmKind::Dense as i32,
            use_routed_scale: 0,
            use_stream_k: i32::from(try_sk),
            preferred_block_m: 0,
        };
        if try_sk {
            match aot.humming_gemm_int8_group128(&args, stream.raw()) {
                Ok(()) => return Ok(()),
                Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    ..
                }) => {
                    w.humming_sk_supported.store(false, Ordering::Relaxed);
                    args.use_stream_k = 0;
                    args.locks = std::ptr::null_mut();
                }
                Err(err) => return Err(err),
            }
        }
        match aot.humming_gemm_int8_group128(&args, stream.raw()) {
            Ok(()) => return Ok(()),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {
                w.humming_supported.store(false, Ordering::Relaxed);
            }
            Err(err) => return Err(err),
        }
    }
    aot.int8_gemv_w8a8_group128(
        a_int8,
        a_scale,
        w.qweight_flat.as_ptr() as *const i8,
        w.w_scale.as_ptr() as *const f32,
        c_fp16,
        m as i32,
        n as i32,
        k as i32,
        i32::from(w.bs_is_humming_layout),
        stream.raw(),
    )
}

/// Canonical alias for [`dispatch_w8a8_int8_weight`].
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_int8_flat_linear(
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    num_sms: u32,
    locks: *mut i32,
    m: usize,
    n: usize,
    k: usize,
    a_int8: *const i8,
    a_scale: *const f32,
    w: &Int8FlatWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    dispatch_w8a8_int8_weight(
        aot, stream, num_sms, locks, m, n, k, a_int8, a_scale, w, c_fp16,
    )
}

/// End-to-end SM75 INT8 Group128 launcher taking FP16 activations `a_fp16`:
/// 1. Opt-in F08 cuBLASLt per-channel INT8 Tensor Core on smooth `M >= 256` prefill projections.
/// 2. F07 Transposed TC IMMA for `M in tc_min_m..=8` (zero-quant W8A16 GEMV below `tc_min_m`).
/// 3. Chunked dynamic Group128 activation quantization using `scratch` (or `arena` spill) +
///    [`dispatch_w8a8_int8_weight`] (`Humming m8n8k16` / `__dp4a` GEMV).
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_int8_group128_linear(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    scratch: Option<&Int8ActScratch>,
    num_sms: u32,
    decode_w8a8: bool,
    locks: *mut i32,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    flat: &Int8FlatWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    if m >= 256
        && try_dispatch_cublaslt_int8_prefill(
            aot, cublas, stream, arena, m, n, k, a_fp16, flat, c_fp16,
        )?
    {
        return Ok(());
    }
    let tc_min_m = transposed_tc_int8_min_m(decode_w8a8);
    if m >= tc_min_m
        && m <= 8
        && aot.has_transposed_tc_gemm()
        && (k % INT8_GROUP_SIZE) == 0
        && (!flat.bs_is_humming_layout || (n % 64) == 0)
    {
        let tc_hit = if let Some(sc) = scratch.filter(|s| m * k <= s.cap_elems && s.cap_elems > 0)
        {
            let q_ptr = sc.q_buf.raw_mut_ptr() as *mut i8;
            let s_ptr = sc.s_buf.raw_mut_ptr() as *mut f32;
            aot.quantize_dynamic_group128_fp16_to_int8(
                a_fp16,
                q_ptr,
                s_ptr,
                m as i32,
                k as i32,
                stream.raw(),
            )?;
            match aot.transposed_tc_gemm_int8_g128_m2_8(
                q_ptr as *const i8,
                s_ptr as *const f32,
                flat.qweight_flat.as_ptr() as *const i8,
                flat.w_scale.as_ptr() as *const f32,
                c_fp16,
                m as i32,
                n as i32,
                k as i32,
                i32::from(flat.bs_is_humming_layout),
                stream.raw(),
            ) {
                Ok(()) => true,
                Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    ..
                }) => false,
                Err(err) => return Err(err),
            }
        } else {
            let mark = arena.checkpoint();
            let d_q = arena.alloc((m * k).max(16))?;
            let d_s = arena.alloc_typed::<f32>((m * (k / INT8_GROUP_SIZE)).max(1))?;
            let r = (|| -> Result<bool> {
                aot.quantize_dynamic_group128_fp16_to_int8(
                    a_fp16,
                    d_q.as_mut_ptr() as *mut i8,
                    d_s.as_mut_ptr() as *mut f32,
                    m as i32,
                    k as i32,
                    stream.raw(),
                )?;
                match aot.transposed_tc_gemm_int8_g128_m2_8(
                    d_q.as_ptr() as *const i8,
                    d_s.as_ptr() as *const f32,
                    flat.qweight_flat.as_ptr() as *const i8,
                    flat.w_scale.as_ptr() as *const f32,
                    c_fp16,
                    m as i32,
                    n as i32,
                    k as i32,
                    i32::from(flat.bs_is_humming_layout),
                    stream.raw(),
                ) {
                    Ok(()) => Ok(true),
                    Err(Sm75Error::AotKernel {
                        status: SM75_ERR_UNSUPPORTED,
                        ..
                    }) => Ok(false),
                    Err(err) => Err(err),
                }
            })();
            arena.restore(mark);
            r?
        };
        if tc_hit {
            return Ok(());
        }
    }
    if m <= 8 && !decode_w8a8 {
        return launch_int8_w8a16_linear(aot, stream, m, n, k, a_fp16, flat, c_fp16);
    }
    if let Some(sc) = scratch {
        let chunk_m = int8_scratch_chunk_rows(sc.cap_elems, k);
        if chunk_m > 0 {
            let q_ptr = sc.q_buf.raw_mut_ptr() as *mut i8;
            let s_ptr = sc.s_buf.raw_mut_ptr() as *mut f32;
            let mut m_off = 0usize;
            while m_off < m {
                let cm = (m - m_off).min(chunk_m);
                let a_chunk = (a_fp16 as *const u8).add(m_off * k * 2) as *const c_void;
                let c_chunk = (c_fp16 as *mut u8).add(m_off * n * 2) as *mut c_void;
                if cm >= tc_min_m
                    && cm <= 8
                    && aot.has_transposed_tc_gemm()
                    && (k % INT8_GROUP_SIZE) == 0
                    && (!flat.bs_is_humming_layout || (n % 64) == 0)
                {
                    aot.quantize_dynamic_group128_fp16_to_int8(
                        a_chunk,
                        q_ptr,
                        s_ptr,
                        cm as i32,
                        k as i32,
                        stream.raw(),
                    )?;
                    match aot.transposed_tc_gemm_int8_g128_m2_8(
                        q_ptr as *const i8,
                        s_ptr as *const f32,
                        flat.qweight_flat.as_ptr() as *const i8,
                        flat.w_scale.as_ptr() as *const f32,
                        c_chunk,
                        cm as i32,
                        n as i32,
                        k as i32,
                        i32::from(flat.bs_is_humming_layout),
                        stream.raw(),
                    ) {
                        Ok(()) => {
                            m_off += cm;
                            continue;
                        }
                        Err(Sm75Error::AotKernel {
                            status: SM75_ERR_UNSUPPORTED,
                            ..
                        }) => {}
                        Err(err) => return Err(err),
                    }
                }
                if cm <= 8 && !decode_w8a8 {
                    launch_int8_w8a16_linear(aot, stream, cm, n, k, a_chunk, flat, c_chunk)?;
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
            return Ok(());
        }
    }

    let mark = arena.checkpoint();
    let d_q = arena.alloc((m * k).max(16))?;
    let d_s = arena.alloc_typed::<f32>((m * (k / INT8_GROUP_SIZE)).max(1))?;
    let res = (|| -> Result<()> {
        aot.quantize_dynamic_group128_fp16_to_int8(
            a_fp16,
            d_q.as_mut_ptr() as *mut i8,
            d_s.as_mut_ptr() as *mut f32,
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
            d_q.as_ptr() as *const i8,
            d_s.as_ptr() as *const f32,
            flat,
            c_fp16,
        )
    })();
    arena.restore(mark);
    res
}

/// Unified zero-overhead dense linear launcher matching [`DenseLinearWeight`] (`Fp16`,
/// `Int8W8A16`, `Int8W8A8`).
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_dense_linear(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    scratch: Option<&Int8ActScratch>,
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
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    match w {
        DenseLinearWeight::Fp16(buf) => {
            launch_fp16_gemm(cublas, aot, stream, m, n, k, a_fp16, buf.as_ptr(), c_fp16)
        }
        DenseLinearWeight::Int8W8A16(flat) => {
            launch_int8_w8a16_linear(aot, stream, m, n, k, a_fp16, flat, c_fp16)
        }
        DenseLinearWeight::Int8W8A8(flat) => launch_int8_group128_linear(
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
            flat,
            c_fp16,
        ),
    }
}

/* ========================================================================= */
/* Static Zero-Alloc Fused Projection Unpack Tables (2-way / 3-way)          */
/* ========================================================================= */

#[inline(always)]
pub const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Static precomputed GPU gather-index table for zero-alloc, 128-bit `uint4` vectorized 2-way
/// unpacking of fused `[M, n0 + n1]` FP16 GEMM/GEMV outputs into contiguous `[M, n0]` & `[M, n1]`.
pub struct FusedSplit2Table {
    pub max_tokens: usize,
    pub n0: usize,
    pub n1: usize,
    pub unit_cols: usize,
    pub u0: usize,
    pub u1: usize,
    pub idx0: DeviceBuffer,
    pub idx1: DeviceBuffer,
    pub d_u32_max: DeviceBuffer,
}

impl FusedSplit2Table {
    pub fn allocate(
        runtime: &Arc<CudaRuntime>,
        max_tokens: usize,
        n0: usize,
        n1: usize,
    ) -> Result<Self> {
        let max_t = max_tokens.max(1);
        let unit_cols = gcd_usize(n0, n1).max(1);
        let u0 = n0 / unit_cols;
        let u1 = n1 / unit_cols;
        let stride = u0 + u1;
        let mut h0 = Vec::with_capacity(max_t * u0);
        let mut h1 = Vec::with_capacity(max_t * u1);
        for t in 0..max_t {
            let base = (t * stride) as i32;
            for j in 0..u0 {
                h0.push(base + j as i32);
            }
            for j in 0..u1 {
                h1.push(base + (u0 + j) as i32);
            }
        }
        let idx0 = upload_bytes(runtime, bytemuck::cast_slice(&h0))?;
        let idx1 = upload_bytes(runtime, bytemuck::cast_slice(&h1))?;
        let max_val = [u32::MAX];
        let d_u32_max = upload_bytes(runtime, bytemuck::cast_slice(&max_val))?;
        Ok(Self {
            max_tokens: max_t,
            n0,
            n1,
            unit_cols,
            u0,
            u1,
            idx0,
            idx1,
            d_u32_max,
        })
    }

    /// # Safety
    /// Device pointers must be valid on `stream`'s active CUDA device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn split_fp16(
        &self,
        aot: &Sm75AotLibrary,
        runtime: &CudaRuntime,
        stream: &CudaStream,
        fused_in: *const c_void,
        out0: *mut c_void,
        out1: *mut c_void,
        m: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        let total_bytes = (self.n0 + self.n1) * 2;
        let b0 = self.n0 * 2;
        let b1 = self.n1 * 2;
        if (self.unit_cols % 8) == 0 {
            let mut m_off = 0usize;
            while m_off < m {
                let cm = (m - m_off).min(self.max_tokens);
                let in_ptr = (fused_in as *const u8).add(m_off * total_bytes) as *const c_void;
                let dst0 = (out0 as *mut u8).add(m_off * b0) as *mut c_void;
                let dst1 = (out1 as *mut u8).add(m_off * b1) as *mut c_void;
                aot.moe_gather_compact_fp16(
                    in_ptr,
                    self.idx0.as_ptr() as *const i32,
                    self.d_u32_max.as_ptr() as *const u32,
                    dst0,
                    (cm * self.u0) as i32,
                    self.unit_cols as i32,
                    stream.raw(),
                )?;
                aot.moe_gather_compact_fp16(
                    in_ptr,
                    self.idx1.as_ptr() as *const i32,
                    self.d_u32_max.as_ptr() as *const u32,
                    dst1,
                    (cm * self.u1) as i32,
                    self.unit_cols as i32,
                    stream.raw(),
                )?;
                m_off += cm;
            }
        } else {
            for t in 0..m {
                let src = (fused_in as *const u8).add(t * total_bytes);
                runtime.memcpy_d2d_async(
                    (out0 as *mut u8).add(t * b0) as *mut c_void,
                    src as *const c_void,
                    b0,
                    stream,
                )?;
                runtime.memcpy_d2d_async(
                    (out1 as *mut u8).add(t * b1) as *mut c_void,
                    src.add(b0) as *const c_void,
                    b1,
                    stream,
                )?;
            }
        }
        Ok(())
    }
}

/// Static precomputed GPU gather-index table for zero-alloc, 128-bit `uint4` vectorized 3-way
/// unpacking of fused `[M, n0 + n1 + n2]` FP16 GEMM/GEMV outputs into contiguous `[M, n0]`, `[M, n1]`, `[M, n2]`.
pub struct FusedSplit3Table {
    pub max_tokens: usize,
    pub n0: usize,
    pub n1: usize,
    pub n2: usize,
    pub unit_cols: usize,
    pub u0: usize,
    pub u1: usize,
    pub u2: usize,
    pub idx0: DeviceBuffer,
    pub idx1: DeviceBuffer,
    pub idx2: DeviceBuffer,
    pub d_u32_max: DeviceBuffer,
}

impl FusedSplit3Table {
    pub fn allocate(
        runtime: &Arc<CudaRuntime>,
        max_tokens: usize,
        n0: usize,
        n1: usize,
        n2: usize,
    ) -> Result<Self> {
        let max_t = max_tokens.max(1);
        let unit_cols = gcd_usize(gcd_usize(n0, n1), n2).max(1);
        let u0 = n0 / unit_cols;
        let u1 = n1 / unit_cols;
        let u2 = n2 / unit_cols;
        let stride = u0 + u1 + u2;
        let mut h0 = Vec::with_capacity(max_t * u0);
        let mut h1 = Vec::with_capacity(max_t * u1);
        let mut h2 = Vec::with_capacity(max_t * u2);
        for t in 0..max_t {
            let base = (t * stride) as i32;
            for j in 0..u0 {
                h0.push(base + j as i32);
            }
            for j in 0..u1 {
                h1.push(base + (u0 + j) as i32);
            }
            for j in 0..u2 {
                h2.push(base + (u0 + u1 + j) as i32);
            }
        }
        let idx0 = upload_bytes(runtime, bytemuck::cast_slice(&h0))?;
        let idx1 = upload_bytes(runtime, bytemuck::cast_slice(&h1))?;
        let idx2 = upload_bytes(runtime, bytemuck::cast_slice(&h2))?;
        let max_val = [u32::MAX];
        let d_u32_max = upload_bytes(runtime, bytemuck::cast_slice(&max_val))?;
        Ok(Self {
            max_tokens: max_t,
            n0,
            n1,
            n2,
            unit_cols,
            u0,
            u1,
            u2,
            idx0,
            idx1,
            idx2,
            d_u32_max,
        })
    }

    /// # Safety
    /// Device pointers must be valid on `stream`'s active CUDA device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn split_fp16(
        &self,
        aot: &Sm75AotLibrary,
        runtime: &CudaRuntime,
        stream: &CudaStream,
        fused_in: *const c_void,
        out0: *mut c_void,
        out1: *mut c_void,
        out2: *mut c_void,
        m: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        let total_bytes = (self.n0 + self.n1 + self.n2) * 2;
        let b0 = self.n0 * 2;
        let b1 = self.n1 * 2;
        let b2 = self.n2 * 2;
        if (self.unit_cols % 8) == 0 {
            let mut m_off = 0usize;
            while m_off < m {
                let cm = (m - m_off).min(self.max_tokens);
                let in_ptr = (fused_in as *const u8).add(m_off * total_bytes) as *const c_void;
                let dst0 = (out0 as *mut u8).add(m_off * b0) as *mut c_void;
                let dst1 = (out1 as *mut u8).add(m_off * b1) as *mut c_void;
                let dst2 = (out2 as *mut u8).add(m_off * b2) as *mut c_void;
                aot.moe_gather_compact_fp16(
                    in_ptr,
                    self.idx0.as_ptr() as *const i32,
                    self.d_u32_max.as_ptr() as *const u32,
                    dst0,
                    (cm * self.u0) as i32,
                    self.unit_cols as i32,
                    stream.raw(),
                )?;
                aot.moe_gather_compact_fp16(
                    in_ptr,
                    self.idx1.as_ptr() as *const i32,
                    self.d_u32_max.as_ptr() as *const u32,
                    dst1,
                    (cm * self.u1) as i32,
                    self.unit_cols as i32,
                    stream.raw(),
                )?;
                aot.moe_gather_compact_fp16(
                    in_ptr,
                    self.idx2.as_ptr() as *const i32,
                    self.d_u32_max.as_ptr() as *const u32,
                    dst2,
                    (cm * self.u2) as i32,
                    self.unit_cols as i32,
                    stream.raw(),
                )?;
                m_off += cm;
            }
        } else {
            for t in 0..m {
                let src = (fused_in as *const u8).add(t * total_bytes);
                runtime.memcpy_d2d_async(
                    (out0 as *mut u8).add(t * b0) as *mut c_void,
                    src as *const c_void,
                    b0,
                    stream,
                )?;
                runtime.memcpy_d2d_async(
                    (out1 as *mut u8).add(t * b1) as *mut c_void,
                    src.add(b0) as *const c_void,
                    b1,
                    stream,
                )?;
                runtime.memcpy_d2d_async(
                    (out2 as *mut u8).add(t * b2) as *mut c_void,
                    src.add(b0 + b1) as *const c_void,
                    b2,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Unpack ONLY the K (`out1`) and V (`out2`) columns from a fused `[M, n0 + n1 + n2]` QKV
    /// output (used by Muse NVFP4 context-KV append hitting Humming `"muse_glimmer"` QKV kernel).
    ///
    /// # Safety
    /// Device pointers must be valid on `stream`'s active CUDA device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn split_kv_only_fp16(
        &self,
        aot: &Sm75AotLibrary,
        runtime: &CudaRuntime,
        stream: &CudaStream,
        fused_in: *const c_void,
        out1: *mut c_void,
        out2: *mut c_void,
        m: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        let total_bytes = (self.n0 + self.n1 + self.n2) * 2;
        let b0 = self.n0 * 2;
        let b1 = self.n1 * 2;
        let b2 = self.n2 * 2;
        if (self.unit_cols % 8) == 0 {
            let mut m_off = 0usize;
            while m_off < m {
                let cm = (m - m_off).min(self.max_tokens);
                let in_ptr = (fused_in as *const u8).add(m_off * total_bytes) as *const c_void;
                let dst1 = (out1 as *mut u8).add(m_off * b1) as *mut c_void;
                let dst2 = (out2 as *mut u8).add(m_off * b2) as *mut c_void;
                aot.moe_gather_compact_fp16(
                    in_ptr,
                    self.idx1.as_ptr() as *const i32,
                    self.d_u32_max.as_ptr() as *const u32,
                    dst1,
                    (cm * self.u1) as i32,
                    self.unit_cols as i32,
                    stream.raw(),
                )?;
                aot.moe_gather_compact_fp16(
                    in_ptr,
                    self.idx2.as_ptr() as *const i32,
                    self.d_u32_max.as_ptr() as *const u32,
                    dst2,
                    (cm * self.u2) as i32,
                    self.unit_cols as i32,
                    stream.raw(),
                )?;
                m_off += cm;
            }
        } else {
            for t in 0..m {
                let src = (fused_in as *const u8).add(t * total_bytes);
                runtime.memcpy_d2d_async(
                    (out1 as *mut u8).add(t * b1) as *mut c_void,
                    src.add(b0) as *const c_void,
                    b1,
                    stream,
                )?;
                runtime.memcpy_d2d_async(
                    (out2 as *mut u8).add(t * b2) as *mut c_void,
                    src.add(b0 + b1) as *const c_void,
                    b2,
                    stream,
                )?;
            }
        }
        Ok(())
    }
}

/* ========================================================================= */
/* Async Double/Quad-Buffered FP8->FP16 Dense Dequantization Ring            */
/* ========================================================================= */

/// Key identifying a native FP8 E4M3FN dense projection: `(layer_idx, proj_tag)`.
pub type Fp8DenseKey = (usize, u8);

/// Copyable weight descriptor for one block-scaled FP8 E4M3FN dense weight `[n, k]`
/// consumed by [`Fp8HalfRing::prefetch`] and [`Fp8HalfRing::gemm_or_dequant`].
#[derive(Debug, Clone, Copy)]
pub struct Fp8DenseSlotDesc {
    pub weight_fp8: *const u8,
    pub scale_inv: *const c_void,
    pub scale_is_bf16: bool,
    pub n: usize,
    pub k: usize,
    pub block_r: usize,
    pub block_c: usize,
}

impl Fp8DenseSlotDesc {
    #[inline(always)]
    pub const fn fp16_bytes(&self) -> usize {
        self.n.saturating_mul(self.k).saturating_mul(2)
    }
}

/// Slot count for [`Fp8HalfRing`]: `4` slots for `tp >= 2` (pipelined lookahead + multi-MB),
/// `2` slots for `tp <= 1` (compact single-GPU VRAM footprint).
#[inline(always)]
pub const fn fp8_half_ring_slot_count(tp: usize) -> usize {
    if tp >= 2 {
        4
    } else {
        2
    }
}

struct Fp8HalfRingSlot {
    buf: DeviceBuffer,
    ready_ev: CudaEvent,
    consumed_ev: CudaEvent,
    tag: Option<Fp8DenseKey>,
    lru_tick: u64,
}

/// Lazy-allocated async FP8 -> FP16 dequantization ring buffer with dedicated `dequant_stream`,
/// LRU slot eviction, strict WAR/RAW cross-stream event synchronization, and CUDA Graph bypass.
///
/// Hard invariants:
/// - **CUDA Graph safety (`in_cuda_graph == true`)**: bypasses `dequant_stream` and all events
///   completely, dequantizing directly into fixed-address `slots[0].buf` on `compute_stream`
///   (invalidating `slots[0].tag = None`) and launching GEMM on `compute_stream`.
/// - **WAR safety (`!in_cuda_graph`)**: before `dequant_stream` overwrites an evicted slot `s`,
///   calls `dequant_stream.wait_event(&slots[s].consumed_ev)`.
/// - **RAW safety (`!in_cuda_graph`)**: before `compute_stream` reads slot `s`, calls
///   `compute_stream.wait_event(&slots[s].ready_ev)`, and records `slots[s].consumed_ev` on
///   `compute_stream` immediately after GEMM submission.
pub struct Fp8HalfRing {
    dequant_stream: CudaStream,
    slots: Vec<Fp8HalfRingSlot>,
    slot_bytes: usize,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    prefetches: u64,
    graph_bypasses: u64,
}

impl Fp8HalfRing {
    /// Allocate an `Fp8HalfRing` sized for `tp` (`4` slots if `tp >= 2`, `2` slots if `tp <= 1`)
    /// with 256-byte aligned `slot_bytes >= max_fp16_bytes`.
    pub fn create(
        runtime: &Arc<CudaRuntime>,
        tp: usize,
        max_fp16_bytes: usize,
    ) -> Result<Self> {
        Self::create_with_slots(runtime, fp8_half_ring_slot_count(tp), max_fp16_bytes)
    }

    /// Allocate an `Fp8HalfRing` with an explicit slot count (`>= 1`) and 256B-aligned `slot_bytes`.
    pub fn create_with_slots(
        runtime: &Arc<CudaRuntime>,
        num_slots: usize,
        max_fp16_bytes: usize,
    ) -> Result<Self> {
        let count = num_slots.max(1);
        let slot_bytes = align_up(max_fp16_bytes.max(16), 256);
        let dequant_stream = runtime.create_stream()?;
        let mut slots = Vec::with_capacity(count);
        for _ in 0..count {
            slots.push(Fp8HalfRingSlot {
                buf: runtime.alloc_device(slot_bytes)?,
                ready_ev: runtime.create_event()?,
                consumed_ev: runtime.create_event()?,
                tag: None,
                lru_tick: 0,
            });
        }
        Ok(Self {
            dequant_stream,
            slots,
            slot_bytes,
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            prefetches: 0,
            graph_bypasses: 0,
        })
    }

    #[inline(always)]
    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    #[inline(always)]
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    #[inline(always)]
    pub fn vram_bytes(&self) -> usize {
        self.slots.len().saturating_mul(self.slot_bytes)
    }

    #[inline(always)]
    pub fn dequant_stream(&self) -> &CudaStream {
        &self.dequant_stream
    }

    #[inline(always)]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    #[inline(always)]
    pub fn misses(&self) -> u64 {
        self.misses
    }

    #[inline(always)]
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    #[inline(always)]
    pub fn prefetches(&self) -> u64 {
        self.prefetches
    }

    #[inline(always)]
    pub fn graph_bypasses(&self) -> u64 {
        self.graph_bypasses
    }

    #[inline(always)]
    pub fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.evictions = 0;
        self.prefetches = 0;
        self.graph_bypasses = 0;
    }

    #[inline(always)]
    pub fn slot_tag(&self, slot: usize) -> Option<Fp8DenseKey> {
        self.slots.get(slot).and_then(|s| s.tag)
    }

    #[inline(always)]
    pub fn contains(&self, key: Fp8DenseKey) -> bool {
        self.find_slot(key).is_some()
    }

    /// Clear all cached tags (e.g. on graph boundary reset).
    pub fn invalidate_all(&mut self) {
        for slot in &mut self.slots {
            slot.tag = None;
            slot.lru_tick = 0;
        }
    }

    /// Wait on `slots[0].ready_ev` on `compute_stream` and invalidate `slots[0]` before CUDA
    /// Graph capture/replay so any prior async `dequant_stream` write into `slot[0]` has finished.
    pub fn prepare_slot0_for_graph(&mut self, compute_stream: &CudaStream) -> Result<()> {
        compute_stream.wait_event(&self.slots[0].ready_ev)?;
        self.slots[0].tag = None;
        self.slots[0].lru_tick = 0;
        Ok(())
    }

    /// Invalidate `slot[0]` and record `consumed_ev` on `compute_stream` after a CUDA Graph
    /// replay so a subsequent async `dequant_stream` prefetch cannot race with the replay.
    pub fn sync_slot0_after_graph(&mut self, compute_stream: &CudaStream) -> Result<()> {
        self.slots[0].tag = None;
        self.slots[0].lru_tick = 0;
        self.slots[0].consumed_ev.record(compute_stream)
    }

    #[inline(always)]
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1).max(1);
        self.tick
    }

    #[inline(always)]
    fn find_slot(&self, key: Fp8DenseKey) -> Option<usize> {
        self.slots.iter().position(|s| s.tag == Some(key))
    }

    #[inline(always)]
    fn select_victim_slot(&self) -> usize {
        if let Some(empty_idx) = self.slots.iter().position(|s| s.tag.is_none()) {
            return empty_idx;
        }
        let mut victim = 0usize;
        let mut min_tick = self.slots[0].lru_tick;
        for (idx, slot) in self.slots.iter().enumerate().skip(1) {
            if slot.lru_tick < min_tick {
                min_tick = slot.lru_tick;
                victim = idx;
            }
        }
        victim
    }

    fn prefetch_with<F>(
        &mut self,
        key: Fp8DenseKey,
        req_bytes: usize,
        dequant_fn: F,
    ) -> Result<usize>
    where
        F: FnOnce(*mut c_void, &CudaStream) -> Result<()>,
    {
        if is_thread_local_capture_active() {
            return Ok(0);
        }
        if req_bytes > self.slot_bytes {
            return Err(Sm75Error::InvalidConfig(format!(
                "Fp8HalfRing slot overflow: required {} B > slot_bytes {} B",
                req_bytes, self.slot_bytes
            )));
        }
        if let Some(hit_idx) = self.find_slot(key) {
            let tick = self.next_tick();
            self.slots[hit_idx].lru_tick = tick;
            return Ok(hit_idx);
        }
        let victim = self.select_victim_slot();
        if self.slots[victim].tag.is_some() {
            self.evictions += 1;
        }
        // CRITICAL WAR safety: wait until compute_stream finishes reading the evicted slot.
        self.dequant_stream
            .wait_event(&self.slots[victim].consumed_ev)?;
        self.slots[victim].tag = None;
        self.slots[victim].lru_tick = 0;
        let dst_ptr = self.slots[victim].buf.raw_mut_ptr();
        dequant_fn(dst_ptr, &self.dequant_stream)?;
        self.slots[victim].ready_ev.record(&self.dequant_stream)?;
        let tick = self.next_tick();
        self.slots[victim].tag = Some(key);
        self.slots[victim].lru_tick = tick;
        self.prefetches += 1;
        Ok(victim)
    }

    fn gemm_or_dequant_with<FD, FG>(
        &mut self,
        key: Fp8DenseKey,
        req_bytes: usize,
        compute_stream: &CudaStream,
        in_cuda_graph: bool,
        dequant_fn: FD,
        gemm_fn: FG,
    ) -> Result<()>
    where
        FD: FnOnce(*mut c_void, &CudaStream) -> Result<()>,
        FG: FnOnce(*const c_void, &CudaStream) -> Result<()>,
    {
        if req_bytes > self.slot_bytes {
            return Err(Sm75Error::InvalidConfig(format!(
                "Fp8HalfRing slot overflow: required {} B > slot_bytes {} B",
                req_bytes, self.slot_bytes
            )));
        }
        if in_cuda_graph || is_thread_local_capture_active() {
            // CRITICAL CUDA Graph safety: bypass dequant_stream & cross-stream events completely!
            // Dequant directly into fixed-address slot[0].buf on compute_stream (setting
            // slot[0].tag = None) + run GEMM on compute_stream.
            self.slots[0].tag = None;
            self.slots[0].lru_tick = 0;
            let dst_ptr = self.slots[0].buf.raw_mut_ptr();
            let src_ptr = self.slots[0].buf.as_ptr();
            dequant_fn(dst_ptr, compute_stream)?;
            gemm_fn(src_ptr, compute_stream)?;
            self.graph_bypasses += 1;
            return Ok(());
        }

        let slot_idx = if let Some(hit_idx) = self.find_slot(key) {
            self.hits += 1;
            let tick = self.next_tick();
            self.slots[hit_idx].lru_tick = tick;
            hit_idx
        } else {
            self.misses += 1;
            let victim = self.select_victim_slot();
            if self.slots[victim].tag.is_some() {
                self.evictions += 1;
            }
            // CRITICAL WAR safety: wait until compute_stream finishes reading the evicted slot.
            self.dequant_stream
                .wait_event(&self.slots[victim].consumed_ev)?;
            self.slots[victim].tag = None;
            self.slots[victim].lru_tick = 0;
            let dst_ptr = self.slots[victim].buf.raw_mut_ptr();
            dequant_fn(dst_ptr, &self.dequant_stream)?;
            self.slots[victim].ready_ev.record(&self.dequant_stream)?;
            let tick = self.next_tick();
            self.slots[victim].tag = Some(key);
            self.slots[victim].lru_tick = tick;
            victim
        };

        // CRITICAL RAW safety: wait for dequant_stream write before GEMM reads slot[slot_idx],
        // then record consumed_ev on compute_stream after GEMM completes.
        compute_stream.wait_event(&self.slots[slot_idx].ready_ev)?;
        let w_ptr = self.slots[slot_idx].buf.as_ptr();
        gemm_fn(w_ptr, compute_stream)?;
        self.slots[slot_idx].consumed_ev.record(compute_stream)?;
        Ok(())
    }

    /// Asynchronously dequantize `desc` on `dequant_stream` into a free or LRU-evicted slot
    /// (no-op if `key` is already resident or thread-local CUDA Graph capture is active).
    ///
    /// # Safety
    /// Device pointers in `desc` must be valid on `dequant_stream`'s active CUDA device.
    pub unsafe fn prefetch(
        &mut self,
        key: Fp8DenseKey,
        desc: &Fp8DenseSlotDesc,
        aot: &Sm75AotLibrary,
    ) -> Result<usize> {
        if desc.n == 0 || desc.k == 0 {
            return Ok(0);
        }
        self.prefetch_with(key, desc.fp16_bytes(), |dst_f16, stream| {
            aot.fp8_dequant_f16(
                desc.weight_fp8,
                desc.scale_inv,
                i32::from(desc.scale_is_bf16),
                dst_f16,
                desc.n as i32,
                desc.k as i32,
                desc.block_r as i32,
                desc.block_c as i32,
                stream.raw(),
            )
        })
    }

    /// Execute FP16 NT GEMM `C[m, desc.n] = A[m, desc.k] @ dequant(desc)^T` via the ring cache,
    /// bypassing `dequant_stream` & events into fixed-address `slot[0]` when `in_cuda_graph`.
    ///
    /// # Safety
    /// Device pointers in `desc`, `a_ptr`, and `c_ptr` must be valid on `compute_stream`'s device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_or_dequant(
        &mut self,
        key: Fp8DenseKey,
        desc: &Fp8DenseSlotDesc,
        aot: &Sm75AotLibrary,
        cublas: &CublasHandle,
        m: usize,
        a_ptr: *const c_void,
        c_ptr: *mut c_void,
        compute_stream: &CudaStream,
        in_cuda_graph: bool,
    ) -> Result<()> {
        if m == 0 || desc.n == 0 || desc.k == 0 {
            return Ok(());
        }
        self.gemm_or_dequant_with(
            key,
            desc.fp16_bytes(),
            compute_stream,
            in_cuda_graph,
            |dst_f16, stream| {
                aot.fp8_dequant_f16(
                    desc.weight_fp8,
                    desc.scale_inv,
                    i32::from(desc.scale_is_bf16),
                    dst_f16,
                    desc.n as i32,
                    desc.k as i32,
                    desc.block_r as i32,
                    desc.block_c as i32,
                    stream.raw(),
                )
            },
            |w_f16, stream| {
                launch_fp16_gemm_on_stream(
                    cublas, aot, stream, m, desc.n, desc.k, a_ptr, w_f16, c_ptr,
                )
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

    #[test]
    fn launch_policies_and_dispatch_selectors_exact() {
        assert_eq!(muse_humming_nvfp4_launch_policy(16, 1536, 56, true, false), (0, 16));
        assert_eq!(muse_humming_nvfp4_launch_policy(16, 1536, 56, true, true), (1, 0));
        assert_eq!(muse_humming_nvfp4_launch_policy(32, 4992, 56, true, false), (0, 64));
        assert_eq!(q38_nvfp4_use_stream_k(8, 512, true), 1);
        assert_eq!(q38_nvfp4_use_stream_k(8, 5120, true), 0);
        assert_eq!(
            select_w8a8_dispatch_path(16, true, true),
            Int8W8A8DispatchPath::HummingImma
        );
        assert_eq!(
            select_w8a8_dispatch_path(8, true, true),
            Int8W8A8DispatchPath::Dp4aGemv
        );
        assert_eq!(
            select_int8_dispatch_path(4, 256, 2048, false, true, true, true, true),
            Int8DispatchPath::W8A16Gemv
        );
        assert_eq!(
            select_int8_dispatch_path(32, 256, 2048, false, true, true, true, true),
            Int8DispatchPath::HummingImmaSk
        );
        assert!(!parse_dense_int8_fused_prefill_env(None));
        assert!(parse_dense_int8_fused_prefill_env(Some("1")));
        assert_eq!(
            parse_prefill_accum_mode(None),
            SM75_MOE_PREFILL_ACCUM_FP32_EXACT
        );
        assert_eq!(
            parse_prefill_accum_mode(Some("fp16_prescaled")),
            SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED
        );
        assert!(dense_int8_fused_prefill_shape_valid(
            64,
            5120,
            5120,
            true,
            SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED
        ));
        assert!(dense_int8_fused_prefill_shape_valid(
            32,
            5120,
            4352,
            true,
            SM75_MOE_PREFILL_ACCUM_FP32_EXACT
        ));
        assert!(!dense_int8_fused_prefill_shape_valid(
            31,
            5120,
            5120,
            true,
            SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED
        ));
        assert!(!dense_int8_fused_prefill_shape_valid(
            64,
            5120,
            5000,
            true,
            SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED
        ));
        assert!(!dense_int8_fused_prefill_shape_valid(
            64,
            96,
            5120,
            true,
            SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED
        ));
        assert!(dense_int8_fused_prefill_shape_valid(
            64,
            96,
            5120,
            false,
            SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED
        ));
        assert!(!dense_int8_fused_prefill_shape_valid(
            64,
            5120,
            5120,
            true,
            2
        ));
    }

    #[test]
    fn hc_int8_act_scratch_derefs_to_int8_act_scratch() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let sc = HcInt8ActScratch::allocate(&rt, false, 0, 65_536).unwrap();
        assert_eq!(sc.cap_elems, 0);
        assert_eq!(sc.q_buf.len(), 16);
        assert_eq!(sc.s_buf.len(), 16);
        assert_eq!(sc.hc_down_partial.len(), 65_536);
        assert_eq!(sc.vram_bytes(), 16 + 16 + 65_536);
        let base_ref: &Int8ActScratch = &sc;
        assert_eq!(base_ref.cap_elems, 0);
    }

    #[test]
    fn fp8_half_ring_slot_sizing_and_alignment() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let r_tp1 = Fp8HalfRing::create(&rt, 1, 300).unwrap();
        assert_eq!(r_tp1.num_slots(), 2);
        assert_eq!(r_tp1.slot_bytes(), 512);
        assert_eq!(r_tp1.slot_bytes() % 256, 0);
        assert_eq!(r_tp1.vram_bytes(), 1024);

        let r_tp4 = Fp8HalfRing::create(&rt, 4, 4096).unwrap();
        assert_eq!(r_tp4.num_slots(), 4);
        assert_eq!(r_tp4.slot_bytes(), 4096);
        assert_eq!(r_tp4.vram_bytes(), 16_384);
    }

    #[test]
    fn fp8_half_ring_lru_hit_miss_eviction_and_prefetch() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let compute_stream = rt.create_stream().unwrap();
        let mut ring = Fp8HalfRing::create(&rt, 1, 1024).unwrap(); // 2 slots

        let k0: Fp8DenseKey = (0, 0);
        let k1: Fp8DenseKey = (0, 1);
        let k2: Fp8DenseKey = (0, 2);

        // Prefetch k0 -> slot 0, prefetch k1 -> slot 1.
        let mut dequant_calls = 0usize;
        let s0 = ring
            .prefetch_with(k0, 512, |_dst, _s| {
                dequant_calls += 1;
                Ok(())
            })
            .unwrap();
        let s1 = ring
            .prefetch_with(k1, 512, |_dst, _s| {
                dequant_calls += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!((s0, s1), (0, 1));
        assert_eq!(dequant_calls, 2);
        assert_eq!(ring.prefetches(), 2);
        assert_eq!(ring.evictions(), 0);

        // Duplicate prefetch of k0 is a no-op (no extra dequant) and refreshes k0 as MRU.
        let s0_again = ring
            .prefetch_with(k0, 512, |_dst, _s| {
                dequant_calls += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(s0_again, 0);
        assert_eq!(dequant_calls, 2);

        // GEMM for k0 hits slot 0 (no dequant) and keeps k0 as MRU over k1.
        let mut gemm_calls = 0usize;
        ring.gemm_or_dequant_with(
            k0,
            512,
            &compute_stream,
            false,
            |_dst, _s| {
                dequant_calls += 1;
                Ok(())
            },
            |_w, _s| {
                gemm_calls += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(ring.hits(), 1);
        assert_eq!(ring.misses(), 0);
        assert_eq!(dequant_calls, 2);
        assert_eq!(gemm_calls, 1);

        // GEMM for k2 misses and MUST evict LRU slot 1 (k1), preserving MRU slot 0 (k0)!
        ring.gemm_or_dequant_with(
            k2,
            512,
            &compute_stream,
            false,
            |_dst, _s| {
                dequant_calls += 1;
                Ok(())
            },
            |_w, _s| {
                gemm_calls += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(ring.hits(), 1);
        assert_eq!(ring.misses(), 1);
        assert_eq!(ring.evictions(), 1);
        assert_eq!(dequant_calls, 3);
        assert_eq!(gemm_calls, 2);
        assert_eq!(ring.slot_tag(0), Some(k0));
        assert_eq!(ring.slot_tag(1), Some(k2));
        assert!(!ring.contains(k1));

        // Oversize weight must be rejected without mutating resident tags.
        let err = ring.gemm_or_dequant_with(
            k1,
            2048,
            &compute_stream,
            false,
            |_dst, _s| Ok(()),
            |_w, _s| Ok(()),
        );
        assert!(err.is_err());
        assert_eq!(ring.slot_tag(0), Some(k0));
        assert_eq!(ring.slot_tag(1), Some(k2));
    }

    #[test]
    fn fp8_half_ring_cuda_graph_uses_fixed_slot0_and_invalidates_tag() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let compute_stream = rt.create_stream().unwrap();
        let mut ring = Fp8HalfRing::create(&rt, 4, 1024).unwrap(); // 4 slots

        let k0: Fp8DenseKey = (1, 0);
        let k1: Fp8DenseKey = (1, 1);
        let k_graph: Fp8DenseKey = (2, 3);
        let slot0_addr = ring.slots[0].buf.device_addr();

        ring.prefetch_with(k0, 512, |_dst, _s| Ok(())).unwrap();
        ring.prefetch_with(k1, 512, |_dst, _s| Ok(())).unwrap();
        assert_eq!(ring.slot_tag(0), Some(k0));
        assert_eq!(ring.slot_tag(1), Some(k1));

        // CUDA Graph mode: MUST bypass dequant_stream, dequant into fixed-address slot[0]
        // on compute_stream, invalidate slot[0].tag = None, and preserve slot[1].tag!
        let mut graph_dequant_addr = 0u64;
        let mut graph_gemm_addr = 0u64;
        let mut dequant_used_compute_stream = false;
        let mut gemm_used_compute_stream = false;
        let compute_stream_ref_ptr: *const CudaStream = &compute_stream;
        ring.gemm_or_dequant_with(
            k_graph,
            512,
            &compute_stream,
            true,
            |dst, s| {
                graph_dequant_addr = dst as usize as u64;
                dequant_used_compute_stream = std::ptr::eq(s as *const CudaStream, compute_stream_ref_ptr);
                Ok(())
            },
            |w, s| {
                graph_gemm_addr = w as usize as u64;
                gemm_used_compute_stream = std::ptr::eq(s as *const CudaStream, compute_stream_ref_ptr);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(graph_dequant_addr, slot0_addr);
        assert_eq!(graph_gemm_addr, slot0_addr);
        assert!(dequant_used_compute_stream);
        assert!(gemm_used_compute_stream);
        assert_eq!(ring.graph_bypasses(), 1);
        assert_eq!(ring.hits(), 0);
        assert_eq!(ring.misses(), 0);
        assert_eq!(ring.slot_tag(0), None);
        assert_eq!(ring.slot_tag(1), Some(k1));

        // Even querying k0 during CUDA Graph mode MUST NOT hit cached slot[0] (already invalidated).
        ring.gemm_or_dequant_with(
            k0,
            512,
            &compute_stream,
            true,
            |dst, s| {
                assert_eq!(dst as usize as u64, slot0_addr);
                assert!(std::ptr::eq(s as *const CudaStream, compute_stream_ref_ptr));
                Ok(())
            },
            |w, s| {
                assert_eq!(w as usize as u64, slot0_addr);
                assert!(std::ptr::eq(s as *const CudaStream, compute_stream_ref_ptr));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(ring.graph_bypasses(), 2);
        assert_eq!(ring.slot_tag(0), None);

        // Subsequent eager (non-graph) call for k0 MUST MISS and re-dequant into empty slot 0
        // on dequant_stream (NOT compute_stream), with 0 evictions because slot[0] was None,
        // while k1 still HITs slot 1!
        let mut eager_dequants = 0usize;
        ring.gemm_or_dequant_with(
            k0,
            512,
            &compute_stream,
            false,
            |dst, s| {
                assert_eq!(dst as usize as u64, slot0_addr);
                assert!(!std::ptr::eq(s as *const CudaStream, compute_stream_ref_ptr));
                eager_dequants += 1;
                Ok(())
            },
            |w, s| {
                assert_eq!(w as usize as u64, slot0_addr);
                assert!(std::ptr::eq(s as *const CudaStream, compute_stream_ref_ptr));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(eager_dequants, 1);
        assert_eq!(ring.misses(), 1);
        assert_eq!(ring.evictions(), 0);
        assert_eq!(ring.slot_tag(0), Some(k0));

        ring.gemm_or_dequant_with(
            k1,
            512,
            &compute_stream,
            false,
            |_dst, _s| {
                eager_dequants += 1;
                Ok(())
            },
            |_w, _s| Ok(()),
        )
        .unwrap();
        assert_eq!(eager_dequants, 1);
        assert_eq!(ring.hits(), 1);
        assert_eq!(ring.slot_tag(0), Some(k0));

        // Explicit CUDA Graph boundary prepare/sync hooks wait on ready_ev, invalidate slot[0],
        // and record consumed_ev on compute_stream while preserving slot[1].
        ring.prepare_slot0_for_graph(&compute_stream).unwrap();
        assert_eq!(ring.slot_tag(0), None);
        assert_eq!(ring.slot_tag(1), Some(k1));
        ring.sync_slot0_after_graph(&compute_stream).unwrap();
        assert_eq!(ring.slot_tag(0), None);
        assert_eq!(ring.slot_tag(1), Some(k1));
    }
}
