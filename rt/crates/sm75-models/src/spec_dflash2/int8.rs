//! INT8 Group128 quantization, W8A8/W8A16 dispatch routing, and fused split tables.

use super::*;

///   Humming W8A8 IMMA Tensor Core whenever the weight uses Humming layout (`n % 64 == 0`,
///   `h % 128 == 0`, `humming_supported == true`), cutting `[28, 62080, 2048]` GEMV latency!
#[inline]
pub(crate) fn should_use_lm_head_w8a8_tc(
    lm: &SharedLmHeadInt8,
    m_mask: usize,
    h: usize,
    decode_w8a8: bool,
) -> bool {
    if (h % INT8_GROUP_SIZE) != 0 {
        return false;
    }
    match lm.mode {
        LmHeadQuantMode::Int8Group128 => m_mask > 8 || decode_w8a8,
        LmHeadQuantMode::W8A16 => {
            m_mask > 8
                && (lm.weight.n % INT8_BS_TILE_N) == 0
                && lm.weight.bs_is_humming_layout
                && lm.weight.humming_supported.load(Ordering::Relaxed)
        }
        LmHeadQuantMode::Fp16 => false,
    }
}

/* ========================================================================= */
/* Wave R1-B / R1-B.2 (Contract C-R1B.2): Shared SM75 Native INT8 Primitives */
/* ========================================================================= */

/// Check opt-in override `SM75_RT_INT8_DECODE_W8A8=1`.
/// Default (`false`): all `M <= 8` dense projections run zero-activation-quant `W8A16` GEMV
/// (`int8_gemv_w8a16_group128`, ~500 GB/s bandwidth and ~2.4x lower KL than W8A8).
#[inline]
pub(crate) fn env_int8_decode_w8a8() -> bool {
    std::env::var("SM75_RT_INT8_DECODE_W8A8")
        .ok()
        .as_deref()
        .is_some_and(|v| v.trim() == "1")
}

/// Dual-path W8A8 execution route selected per pre-quantized GEMM call (`Contract C-R1B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Int8W8A8DispatchPath {
    /// Skinny-batch `M <= 8` (or fallback when shape is not in Humming registry):
    /// custom `__dp4a` `sm75_int8_gemv_w8a8_group128`.
    Dp4aGemv,
    /// Compute-bound `M > 8`: Humming SM75 `mma.sync.aligned.m8n8k16` 2x IMMA Tensor Core.
    HummingImma,
}

/// Wave R1-B.2 unified execution route for `Int8Group128` dense weights (`Contract C-R1B.2`).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Int8DispatchPath {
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
#[inline]
pub(crate) const fn humming_int8_prefers_stream_k(n: usize, k: usize) -> bool {
    n <= 512 && k >= 2048
}

/// Select the SM75 W8A8 dispatch path for batch size `m` (`Contract C-R1B`).
#[inline]
pub(crate) const fn select_w8a8_dispatch_path(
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
#[allow(dead_code)]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) const fn select_int8_dispatch_path(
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

/// Minimum per-channel SQNR (dB) required for opt-in `SM75_INT8_CUBLASLT_PREFILL=1` (F08).
pub(crate) const CUBLASLT_INT8_PER_CH_SQNR_MIN_DB: f32 = 38.0;

/// Optional row-major per-channel INT8 weight shadow for opt-in `SM75_INT8_CUBLASLT_PREFILL=1` (F08).
/// Strictly `None` when `SM75_INT8_CUBLASLT_PREFILL=0` (default) -> 0 bytes VRAM overhead.
pub(crate) struct CublasLtInt8PerChannel {
    pub(crate) qweight_rowmajor: DeviceBuffer, // [N, K] row-major i8
    pub(crate) w_scale_ch: DeviceBuffer,       // [N] per-output-channel f32 on GPU
    #[allow(dead_code)]
    pub(crate) sqnr_db: f32,
}

/// Returns `true` when `tensor_name` is a smooth projection eligible for opt-in F08 cuBLASLt INT8 prefill.
#[inline]
pub(crate) fn is_smooth_cublaslt_int8_proj(tensor_name: &str) -> bool {
    let lower = tensor_name.to_ascii_lowercase();
    lower.contains("qkv")
        || lower.contains("gate_up")
        || lower.contains("in_proj_qkvz")
        || lower.contains("q_proj")
        || lower.contains("gate_proj")
        || lower.contains("up_proj")
}

/// Zero-redundancy single-copy SM75 INT8 Group128 GPU weight (`[K/16, N, 16]` i8 + `[K/128, N]` f32).
/// Directly consumed by BOTH Humming `m8n8k16` (`M > 8`) and custom `W8A16`/`__dp4a` GEMV (`M <= 8`).
pub(crate) struct Int8FlatWeight {
    pub(crate) qweight_flat: DeviceBuffer,
    pub(crate) w_scale: DeviceBuffer,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) bs_is_humming_layout: bool,
    /// Per-weight Humming IMMA gate initialized at load time and atomically latched to `false`
    /// on first `SM75_ERR_UNSUPPORTED` (during warmup) so CUDA Graph capture never probes.
    pub(crate) humming_supported: AtomicBool,
    /// Per-weight Humming Stream-K (`use_stream_k = 1`) gate for skinny-N (`N <= 512 && K >= 2048`),
    /// atomically latched to `false` on `SM75_ERR_UNSUPPORTED` with instant `sk=0` retry.
    pub(crate) humming_sk_supported: AtomicBool,
    /// Optional opt-in (`SM75_INT8_CUBLASLT_PREFILL=1`) per-channel INT8 shadow for smooth `M >= 256`
    /// projections passing the `>= 38 dB` per-channel SQNR guard (F08).
    pub(crate) cublaslt_per_ch: Option<CublasLtInt8PerChannel>,
}

impl Int8FlatWeight {
    #[inline]
    pub(crate) fn vram_bytes(&self) -> usize {
        self.qweight_flat.len()
            + self.w_scale.len()
            + self
                .cublaslt_per_ch
                .as_ref()
                .map_or(0, |pc| pc.qweight_rowmajor.len() + pc.w_scale_ch.len())
    }
}

/// Shared quantized `lm_head_tp` reference passed from `Qwen4FullGpuRunner` to `Qwen4DFlash2GpuDrafter`
/// and `SpecRuntimeRefs::lm_head_int8` with zero weight duplication (`Arc` over the single GPU `Int8FlatWeight`).
#[derive(Clone)]
pub struct SharedLmHeadInt8 {
    pub(crate) weight: Arc<Int8FlatWeight>,
    pub(crate) mode: LmHeadQuantMode,
}

/// Unified dense linear weight representation supporting FP16, W8A8 (`Int8Group128`), and `W8A16`.
pub(crate) enum DenseLinearWeight {
    Fp16(DeviceBuffer),
    Int8W8A8(Arc<Int8FlatWeight>),
    Int8W8A16(Arc<Int8FlatWeight>),
}

impl DenseLinearWeight {
    #[inline]
    pub(crate) fn is_w8a8(&self) -> bool {
        matches!(self, Self::Int8W8A8(_))
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn is_w8a16(&self) -> bool {
        matches!(self, Self::Int8W8A16(_))
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn is_fp16(&self) -> bool {
        matches!(self, Self::Fp16(_))
    }

    #[inline]
    pub(crate) fn is_int8(&self) -> bool {
        matches!(self, Self::Int8W8A8(_) | Self::Int8W8A16(_))
    }

    #[inline]
    pub(crate) fn as_int8_flat(&self) -> Option<&Int8FlatWeight> {
        match self {
            Self::Int8W8A8(w) | Self::Int8W8A16(w) => Some(w.as_ref()),
            Self::Fp16(_) => None,
        }
    }

    #[inline]
    pub(crate) fn raw_weight_ptr(&self) -> *const c_void {
        match self {
            Self::Fp16(buf) => buf.as_ptr(),
            Self::Int8W8A8(w) | Self::Int8W8A16(w) => w.qweight_flat.as_ptr(),
        }
    }

    #[inline]
    pub(crate) fn vram_bytes(&self) -> usize {
        match self {
            Self::Fp16(buf) => buf.len(),
            Self::Int8W8A8(w) | Self::Int8W8A16(w) => w.vram_bytes(),
        }
    }

    #[inline]
    pub(crate) fn as_shared_lm_head(&self) -> Option<SharedLmHeadInt8> {
        match self {
            Self::Int8W8A16(w) => Some(SharedLmHeadInt8 {
                weight: Arc::clone(w),
                mode: LmHeadQuantMode::W8A16,
            }),
            Self::Int8W8A8(w) => Some(SharedLmHeadInt8 {
                weight: Arc::clone(w),
                mode: LmHeadQuantMode::Int8Group128,
            }),
            Self::Fp16(_) => None,
        }
    }

    /// Frozen W3 cross-track contract helper matching `SpecRuntimeRefs::lm_head_int8`.
    #[inline]
    pub(crate) fn shared_int8_view(&self) -> Option<SharedLmHeadInt8> {
        self.as_shared_lm_head()
    }
}

/// Aggregated load-time INT8 quantization telemetry for Rank-0 structured summary logging.
#[derive(Debug, Clone)]
pub(crate) struct Int8QuantSummary {
    pub(crate) quantized_tensors: usize,
    pub(crate) w8a16_tensors: usize,
    pub(crate) fp16_fallback_tensors: usize,
    pub(crate) sqnr_count: usize,
    pub(crate) sqnr_sum_db: f64,
    pub(crate) min_sqnr_db: f32,
    pub(crate) saved_vram_bytes: u64,
}

impl Default for Int8QuantSummary {
    fn default() -> Self {
        Self {
            quantized_tensors: 0,
            w8a16_tensors: 0,
            fp16_fallback_tensors: 0,
            sqnr_count: 0,
            sqnr_sum_db: 0.0,
            min_sqnr_db: f32::INFINITY,
            saved_vram_bytes: 0,
        }
    }
}

impl Int8QuantSummary {
    pub(crate) fn record_quantized(&mut self, is_w8a16: bool, sqnr_db: f32, saved_bytes: u64) {
        self.quantized_tensors += 1;
        if is_w8a16 {
            self.w8a16_tensors += 1;
        }
        if sqnr_db.is_finite() {
            self.sqnr_count += 1;
            self.sqnr_sum_db += sqnr_db as f64;
            if sqnr_db < self.min_sqnr_db {
                self.min_sqnr_db = sqnr_db;
            }
        }
        self.saved_vram_bytes = self.saved_vram_bytes.saturating_add(saved_bytes);
    }

    pub(crate) fn record_fallback(&mut self) {
        self.fp16_fallback_tensors += 1;
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        self.quantized_tensors += other.quantized_tensors;
        self.w8a16_tensors += other.w8a16_tensors;
        self.fp16_fallback_tensors += other.fp16_fallback_tensors;
        self.sqnr_count += other.sqnr_count;
        self.sqnr_sum_db += other.sqnr_sum_db;
        if other.min_sqnr_db < self.min_sqnr_db {
            self.min_sqnr_db = other.min_sqnr_db;
        }
        self.saved_vram_bytes = self
            .saved_vram_bytes
            .saturating_add(other.saved_vram_bytes);
    }

    #[inline]
    pub(crate) fn min_sqnr_db_reported(&self) -> f32 {
        if self.min_sqnr_db.is_finite() {
            self.min_sqnr_db
        } else {
            0.0
        }
    }

    #[inline]
    pub(crate) fn mean_sqnr_db_reported(&self) -> f32 {
        if self.sqnr_count > 0 {
            (self.sqnr_sum_db / self.sqnr_count as f64) as f32
        } else {
            0.0
        }
    }

    #[inline]
    pub(crate) fn saved_vram_mib(&self) -> f64 {
        (self.saved_vram_bytes as f64) / (1024.0 * 1024.0)
    }
}

/// Raw sliced host weight preserving exact checkpoint BF16/FP16/FP32 (including direct
/// FP8 -> FP32 dequantized slices, F01) for direct online INT8 quantization without intermediate
/// FP16 clamping or GPU double-upload.
pub(crate) enum SlicedWeightHost {
    Bf16(Vec<u16>),
    Fp16(Vec<u16>),
    Fp32(Vec<f32>),
}

impl SlicedWeightHost {
    pub(crate) fn into_f16_vec(self) -> Vec<u16> {
        match self {
            Self::Fp16(v) => v,
            Self::Bf16(v) => v
                .into_par_iter()
                .map(|bits| f32_to_f16_bits_clamped(bf16_bits_to_f32(bits)))
                .collect(),
            Self::Fp32(v) => v
                .into_par_iter()
                .map(f32_to_f16_bits_clamped)
                .collect(),
        }
    }

    pub(crate) fn into_f32_vec(self) -> Vec<f32> {
        match self {
            Self::Fp32(v) => v,
            Self::Bf16(v) => v.into_par_iter().map(bf16_bits_to_f32).collect(),
            Self::Fp16(v) => v.into_par_iter().map(f16_bits_to_f32).collect(),
        }
    }

    pub(crate) fn concat(a: Self, b: Self) -> Self {
        match (a, b) {
            (Self::Bf16(mut va), Self::Bf16(vb)) => {
                va.extend_from_slice(&vb);
                Self::Bf16(va)
            }
            (Self::Fp32(mut va), Self::Fp32(vb)) => {
                va.extend_from_slice(&vb);
                Self::Fp32(va)
            }
            (Self::Fp32(mut va), other) => {
                va.extend(other.into_f32_vec());
                Self::Fp32(va)
            }
            (other, Self::Fp32(vb)) => {
                let mut va = other.into_f32_vec();
                va.extend_from_slice(&vb);
                Self::Fp32(va)
            }
            (a, b) => {
                let mut va = a.into_f16_vec();
                let vb = b.into_f16_vec();
                va.extend_from_slice(&vb);
                Self::Fp16(va)
            }
        }
    }

    pub(crate) fn quantize_int8_g128(
        &self,
        n: usize,
        k: usize,
        bs_humming_layout: bool,
        sqnr_min_db: f32,
    ) -> Result<QuantInt8Weight> {
        match self {
            Self::Bf16(bits) => {
                quantize_bf16_to_int8_g128_flat(bits, n, k, bs_humming_layout, sqnr_min_db)
            }
            Self::Fp16(bits) => {
                quantize_fp16_to_int8_g128_flat(bits, n, k, bs_humming_layout, sqnr_min_db)
            }
            Self::Fp32(vals) => {
                quantize_f32_to_int8_g128_flat(vals, n, k, bs_humming_layout, sqnr_min_db)
            }
        }
    }

    /// Quantize `[n, k]` per output channel (`[n, k]` row-major `i8` + `[n]` `f32`) for opt-in F08
    /// `cublas.gemm_i8_row_major_nt`, returning `Some(...)` iff per-channel SQNR >= `min_sqnr_db`.
    pub(crate) fn quantize_per_channel_i8(
        &self,
        n: usize,
        k: usize,
        min_sqnr_db: f32,
    ) -> Option<(Vec<i8>, Vec<f32>, f32)> {
        if n == 0 || k == 0 || (n % 4) != 0 || (k % 4) != 0 {
            return None;
        }
        let mut q = vec![0i8; n * k];
        let mut scales = vec![1.0f32; n];
        let (sig_sum, noise_sum, non_finite) = q
            .par_chunks_mut(k)
            .zip(scales.par_iter_mut())
            .enumerate()
            .map(|(row, (q_row, s_out))| {
                let mut amax = 0.0f32;
                let mut bad = false;
                let base = row * k;
                for c in 0..k {
                    let v = match self {
                        Self::Bf16(b) => bf16_bits_to_f32(b[base + c]),
                        Self::Fp16(b) => f16_bits_to_f32(b[base + c]),
                        Self::Fp32(v) => v[base + c],
                    };
                    if !v.is_finite() {
                        bad = true;
                        break;
                    }
                    amax = amax.max(v.abs());
                }
                if bad {
                    *s_out = 1.0f32;
                    q_row.fill(0);
                    return (0.0f64, 0.0f64, true);
                }
                let scale = amax / 127.0f32;
                if scale <= 0.0f32 {
                    *s_out = 1.0f32;
                    q_row.fill(0);
                    return (0.0f64, 0.0f64, false);
                }
                *s_out = scale;
                let mut s_acc = 0.0f64;
                let mut n_acc = 0.0f64;
                for c in 0..k {
                    let v = match self {
                        Self::Bf16(b) => bf16_bits_to_f32(b[base + c]),
                        Self::Fp16(b) => f16_bits_to_f32(b[base + c]),
                        Self::Fp32(v) => v[base + c],
                    };
                    let qi = (v / scale).round_ties_even().clamp(-127.0f32, 127.0f32) as i8;
                    q_row[c] = qi;
                    let err = v - (qi as f32) * scale;
                    s_acc += (v as f64) * (v as f64);
                    n_acc += (err as f64) * (err as f64);
                }
                (s_acc, n_acc, false)
            })
            .reduce(
                || (0.0f64, 0.0f64, false),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2 || b.2),
            );
        if non_finite || !sig_sum.is_finite() || !noise_sum.is_finite() {
            return None;
        }
        let sqnr_db = if sig_sum == 0.0 || noise_sum == 0.0 {
            f32::INFINITY
        } else {
            (10.0 * (sig_sum / noise_sum).log10()) as f32
        };
        if sqnr_db >= min_sqnr_db {
            Some((q, scales, sqnr_db))
        } else {
            None
        }
    }

    pub(crate) fn max_row_l2_norm(&self, rows: usize, cols: usize) -> f32 {
        let mut bound = 0.0f32;
        match self {
            Self::Bf16(bits) => {
                for row in 0..rows {
                    let sl = &bits[row * cols..(row + 1) * cols];
                    let mut sum_sq = 0.0f64;
                    for &b in sl {
                        let v = bf16_bits_to_f32(b) as f64;
                        sum_sq += v * v;
                    }
                    let norm = sum_sq.sqrt() as f32;
                    if norm > bound {
                        bound = norm;
                    }
                }
            }
            Self::Fp16(bits) => {
                for row in 0..rows {
                    let sl = &bits[row * cols..(row + 1) * cols];
                    let mut sum_sq = 0.0f64;
                    for &b in sl {
                        let v = f16_bits_to_f32(b) as f64;
                        sum_sq += v * v;
                    }
                    let norm = sum_sq.sqrt() as f32;
                    if norm > bound {
                        bound = norm;
                    }
                }
            }
            Self::Fp32(vals) => {
                for row in 0..rows {
                    let sl = &vals[row * cols..(row + 1) * cols];
                    let mut sum_sq = 0.0f64;
                    for &v in sl {
                        let vf = v as f64;
                        sum_sq += vf * vf;
                    }
                    let norm = sum_sq.sqrt() as f32;
                    if norm > bound {
                        bound = norm;
                    }
                }
            }
        }
        bound
    }
}

/// Build an optional F08 per-channel cuBLASLt INT8 weight shadow strictly when opt-in
/// `SM75_INT8_CUBLASLT_PREFILL=1` is active on smooth projections passing SQNR >= 38 dB.
pub(crate) fn maybe_build_cublaslt_per_ch(
    runtime: &Arc<CudaRuntime>,
    tensor_name: &str,
    host: &SlicedWeightHost,
    n: usize,
    k: usize,
) -> Result<Option<CublasLtInt8PerChannel>> {
    if !env_int8_cublaslt_prefill() || !is_smooth_cublaslt_int8_proj(tensor_name) {
        return Ok(None);
    }
    let Some((q_rowmajor, w_scale_ch, sqnr_db)) =
        host.quantize_per_channel_i8(n, k, CUBLASLT_INT8_PER_CH_SQNR_MIN_DB)
    else {
        return Ok(None);
    };
    let qweight_rowmajor = upload_bytes(runtime, bytemuck::cast_slice::<i8, u8>(&q_rowmajor))?;
    let w_scale_ch = upload_f32(runtime, &w_scale_ch)?;
    Ok(Some(CublasLtInt8PerChannel {
        qweight_rowmajor,
        w_scale_ch,
        sqnr_db,
    }))
}

/// Opt-in F08 pure-GPU prefill dispatch (`SM75_INT8_CUBLASLT_PREFILL=1`, default `0`) executing
/// `quantize_per_row_i8_fp16 -> cublas.gemm_i8_row_major_nt -> dequant_i32_per_row_col_to_fp16`
/// on smooth `M >= 256` projections with per-channel SQNR >= 38 dB (ZERO host sync / PCIe copies;
/// falls back cleanly to INT8 Group128 if either AOT kernel is unavailable).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn try_dispatch_cublaslt_int8_prefill(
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

        aot.quantize_per_row_i8_fp16(
            a_fp16,
            d_a_i8.as_mut_ptr() as *mut i8,
            d_row_scale.as_mut_ptr() as *mut f32,
            m as i32,
            k as i32,
            stream.raw(),
        )?;
        cublas.gemm_i8_row_major_nt(
            m as i32,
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

/// Slice one or more row ranges `[start..end)` from a `>= 2D` checkpoint tensor preserving raw BF16/FP16 bits.
pub(crate) fn decode_rows_host(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
    row_ranges: &[(usize, usize)],
) -> Result<(SlicedWeightHost, usize, usize)> {
    let (raw, meta) = inspector.read_tensor_bytes(weight_name)?;
    if meta.shape.len() < 2 {
        return Err(Sm75Error::Loader(format!(
            "tensor '{weight_name}' expected >=2D, got {:?}",
            meta.shape
        )));
    }
    let total_rows = meta.shape[0];
    let packed_cols: usize = meta.shape[1..].iter().product();
    let out_rows: usize = row_ranges.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
    for &(s, e) in row_ranges {
        if s > e || e > total_rows {
            return Err(Sm75Error::Loader(format!(
                "row slice [{s}..{e}] out of bounds for '{weight_name}' rows={total_rows}"
            )));
        }
    }
    match meta.dtype {
        SafeDType::BF16 | SafeDType::F16 => {
            let mut out = Vec::with_capacity(out_rows * packed_cols);
            for &(s, e) in row_ranges {
                let bytes = &raw[s * packed_cols * 2..e * packed_cols * 2];
                for chunk in bytes.chunks_exact(2) {
                    out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
            let host = if meta.dtype == SafeDType::BF16 {
                SlicedWeightHost::Bf16(out)
            } else {
                SlicedWeightHost::Fp16(out)
            };
            Ok((host, out_rows, packed_cols))
        }
        SafeDType::F32 => {
            let mut out = Vec::with_capacity(out_rows * packed_cols);
            for &(s, e) in row_ranges {
                let bytes = &raw[s * packed_cols * 4..e * packed_cols * 4];
                for chunk in bytes.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            Ok((SlicedWeightHost::Fp32(out), out_rows, packed_cols))
        }
        SafeDType::F8E4M3 => {
            // F01: Direct FP8 -> FP32 dequantization without intermediate FP16 rounding/clamping.
            let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
            let scale_name = [
                format!("{stem}.weight_scale_inv"),
                format!("{stem}.weight_scale"),
                format!("{stem}.scale_inv"),
            ]
            .into_iter()
            .find(|c| inspector.has_tensor(c));
            let (scales, block_n, block_k) = if let Some(ref sn) = scale_name {
                let (s_raw, s_meta) = inspector.read_tensor_bytes(sn)?;
                let scales = decode_scale_bytes_to_f32(&s_raw, s_meta.dtype, weight_name)?;
                let (bn, bk) = resolve_fp8_scale_block_dims(
                    total_rows,
                    packed_cols,
                    &s_meta.shape,
                    scales.len(),
                    (128, 128),
                    weight_name,
                )?;
                (scales, bn, bk)
            } else {
                (vec![1.0f32], total_rows.max(1), packed_cols.max(1))
            };
            let scale_k = packed_cols.div_ceil(block_k);
            let mut out = Vec::with_capacity(out_rows * packed_cols);
            for &(s, e) in row_ranges {
                for r in s..e {
                    let row_off = r * packed_cols;
                    let s_row = (r / block_n) * scale_k;
                    for c in 0..packed_cols {
                        let sv = scales[s_row + (c / block_k)];
                        out.push(fp8_e4m3fn_to_f32(raw[row_off + c]) * sv);
                    }
                }
            }
            Ok((SlicedWeightHost::Fp32(out), out_rows, packed_cols))
        }
        _ => {
            let (vals, r, c) = decode_rows_f16(inspector, weight_name, row_ranges)?;
            Ok((SlicedWeightHost::Fp16(vals), r, c))
        }
    }
}

/// Slice columns `[col_start..col_end)` from a 2D checkpoint tensor preserving raw BF16/FP16 bits
/// or exact FP32 (direct FP8 -> FP32 without intermediate FP16 clamping, F01).
pub(crate) fn decode_cols_host(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
    col_start: usize,
    col_end: usize,
) -> Result<(SlicedWeightHost, usize, usize)> {
    let (raw, meta) = inspector.read_tensor_bytes(weight_name)?;
    if meta.shape.len() != 2 {
        return Err(Sm75Error::Loader(format!(
            "tensor '{weight_name}' expected 2D, got {:?}",
            meta.shape
        )));
    }
    let rows = meta.shape[0];
    let packed_cols = meta.shape[1];
    match meta.dtype {
        SafeDType::BF16 | SafeDType::F16 => {
            if col_start > col_end || col_end > packed_cols {
                return Err(Sm75Error::Loader(format!(
                    "col slice [{col_start}..{col_end}] out of bounds for '{weight_name}' cols={packed_cols}"
                )));
            }
            let out_cols = col_end - col_start;
            let mut out = Vec::with_capacity(rows * out_cols);
            for r in 0..rows {
                let row_off = r * packed_cols * 2;
                let sl = &raw[row_off + col_start * 2..row_off + col_end * 2];
                for chunk in sl.chunks_exact(2) {
                    out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
            let host = if meta.dtype == SafeDType::BF16 {
                SlicedWeightHost::Bf16(out)
            } else {
                SlicedWeightHost::Fp16(out)
            };
            Ok((host, rows, out_cols))
        }
        SafeDType::F32 => {
            if col_start > col_end || col_end > packed_cols {
                return Err(Sm75Error::Loader(format!(
                    "col slice [{col_start}..{col_end}] out of bounds for '{weight_name}' cols={packed_cols}"
                )));
            }
            let out_cols = col_end - col_start;
            let mut out = Vec::with_capacity(rows * out_cols);
            for r in 0..rows {
                let row_off = r * packed_cols * 4;
                let sl = &raw[row_off + col_start * 4..row_off + col_end * 4];
                for chunk in sl.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            Ok((SlicedWeightHost::Fp32(out), rows, out_cols))
        }
        SafeDType::F8E4M3 => {
            // F01: Direct FP8 -> FP32 column slice without intermediate FP16 clamping.
            if col_start > col_end || col_end > packed_cols {
                return Err(Sm75Error::Loader(format!(
                    "col slice [{col_start}..{col_end}] out of bounds for '{weight_name}' cols={packed_cols}"
                )));
            }
            let out_cols = col_end - col_start;
            let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
            let scale_name = [
                format!("{stem}.weight_scale_inv"),
                format!("{stem}.weight_scale"),
                format!("{stem}.scale_inv"),
            ]
            .into_iter()
            .find(|c| inspector.has_tensor(c));
            let (scales, block_n, block_k) = if let Some(ref sn) = scale_name {
                let (s_raw, s_meta) = inspector.read_tensor_bytes(sn)?;
                let scales = decode_scale_bytes_to_f32(&s_raw, s_meta.dtype, weight_name)?;
                let (bn, bk) = resolve_fp8_scale_block_dims(
                    rows,
                    packed_cols,
                    &s_meta.shape,
                    scales.len(),
                    (128, 128),
                    weight_name,
                )?;
                (scales, bn, bk)
            } else {
                (vec![1.0f32], rows.max(1), packed_cols.max(1))
            };
            let scale_k = packed_cols.div_ceil(block_k);
            let mut out = Vec::with_capacity(rows * out_cols);
            for r in 0..rows {
                let row_off = r * packed_cols;
                let s_row = (r / block_n) * scale_k;
                for c in col_start..col_end {
                    let sv = scales[s_row + (c / block_k)];
                    out.push(fp8_e4m3fn_to_f32(raw[row_off + c]) * sv);
                }
            }
            Ok((SlicedWeightHost::Fp32(out), rows, out_cols))
        }
        _ => {
            let (vals, r, c) = decode_cols_f16(inspector, weight_name, col_start, col_end)?;
            Ok((SlicedWeightHost::Fp16(vals), r, c))
        }
    }
}

/// Read an entire 2D tensor preserving raw BF16/FP16 bits.
pub(crate) fn decode_full_2d_host(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
) -> Result<(SlicedWeightHost, usize, usize)> {
    let meta = inspector
        .tensor_meta(weight_name)
        .ok_or_else(|| Sm75Error::Loader(format!("missing tensor '{weight_name}' in checkpoint")))?;
    if meta.shape.len() < 2 {
        return Err(Sm75Error::Loader(format!(
            "tensor '{weight_name}' expected >=2D, got {:?}",
            meta.shape
        )));
    }
    decode_rows_host(inspector, weight_name, &[(0, meta.shape[0])])
}

/// Online-quantize a dense projection into single-copy SM75 flat INT8 Group128 (or keep FP16 when
/// `--dense-quant fp16`, blocked by `should_never_quantize_tensor`, or `sqnr_db < int8_sqnr_min_db`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_and_upload_dense_weight(
    runtime: &Arc<CudaRuntime>,
    tensor_name: &str,
    host: SlicedWeightHost,
    n: usize,
    k: usize,
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    summary: &mut Int8QuantSummary,
) -> Result<DenseLinearWeight> {
    if dense_quant == DenseQuantMode::Fp16 || should_never_quantize_tensor(tensor_name, n, k) {
        let f16 = host.into_f16_vec();
        return Ok(DenseLinearWeight::Fp16(upload_f16(runtime, &f16)?));
    }
    let qw = host.quantize_int8_g128(n, k, true, int8_sqnr_min_db)?;
    if !qw.passed_sqnr {
        summary.record_fallback();
        if rank == 0 {
            tracing::warn!(
                rank,
                tensor = tensor_name,
                n,
                k,
                sqnr_db = format_args!("{:.2}", qw.sqnr_db),
                min_sqnr_db = format_args!("{:.2}", int8_sqnr_min_db),
                max_abs_err = format_args!("{:.6}", qw.max_abs_err),
                "INT8 Group128 SQNR below threshold; auto-falling back to FP16"
            );
        }
        let f16 = host.into_f16_vec();
        return Ok(DenseLinearWeight::Fp16(upload_f16(runtime, &f16)?));
    }
    let fp16_bytes = n * k * 2;
    let int8_bytes = qw.qweight_flat.len() + qw.w_scale.len() * 4;
    let saved_bytes = fp16_bytes.saturating_sub(int8_bytes) as u64;
    let is_w8a16 = dense_quant == DenseQuantMode::W8A16;
    summary.record_quantized(is_w8a16, qw.sqnr_db, saved_bytes);

    let cublaslt_per_ch = if !is_w8a16 {
        maybe_build_cublaslt_per_ch(runtime, tensor_name, &host, n, k)?
    } else {
        None
    };

    let flat = Arc::new(Int8FlatWeight {
        qweight_flat: upload_bytes(runtime, bytemuck::cast_slice::<i8, u8>(&qw.qweight_flat))?,
        w_scale: upload_f32(runtime, &qw.w_scale)?,
        n: qw.n,
        k: qw.k,
        bs_is_humming_layout: qw.bs_is_humming_layout,
        humming_supported: AtomicBool::new(has_humming_int8 && qw.bs_is_humming_layout),
        humming_sk_supported: AtomicBool::new(
            has_humming_int8
                && qw.bs_is_humming_layout
                && humming_int8_prefers_stream_k(qw.n, qw.k),
        ),
        cublaslt_per_ch,
    });
    if is_w8a16 {
        Ok(DenseLinearWeight::Int8W8A16(flat))
    } else {
        Ok(DenseLinearWeight::Int8W8A8(flat))
    }
}

/// Online-quantize `lm_head_tp` according to `--lm-head-quant` (strict default `W8A16`) with
/// alignment and SQNR auto-fallback guard.
#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_and_upload_lm_head_weight(
    runtime: &Arc<CudaRuntime>,
    tensor_name: &str,
    host: SlicedWeightHost,
    n: usize,
    k: usize,
    lm_head_quant: LmHeadQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    summary: &mut Int8QuantSummary,
) -> Result<DenseLinearWeight> {
    let aligned = n >= INT8_BS_TILE_N && (n % INT8_BS_TILE_N) == 0 && (k % INT8_GROUP_SIZE) == 0;
    if lm_head_quant == LmHeadQuantMode::Fp16 || !aligned {
        let f16 = host.into_f16_vec();
        return Ok(DenseLinearWeight::Fp16(upload_f16(runtime, &f16)?));
    }
    let qw = host.quantize_int8_g128(n, k, true, int8_sqnr_min_db)?;
    if !qw.passed_sqnr {
        summary.record_fallback();
        if rank == 0 {
            tracing::warn!(
                rank,
                tensor = tensor_name,
                n,
                k,
                mode = lm_head_quant.as_str(),
                sqnr_db = format_args!("{:.2}", qw.sqnr_db),
                min_sqnr_db = format_args!("{:.2}", int8_sqnr_min_db),
                max_abs_err = format_args!("{:.6}", qw.max_abs_err),
                "lm_head INT8 Group128 SQNR below threshold; auto-falling back to FP16"
            );
        }
        let f16 = host.into_f16_vec();
        return Ok(DenseLinearWeight::Fp16(upload_f16(runtime, &f16)?));
    }
    let fp16_bytes = n * k * 2;
    let int8_bytes = qw.qweight_flat.len() + qw.w_scale.len() * 4;
    let saved_bytes = fp16_bytes.saturating_sub(int8_bytes) as u64;
    let is_w8a16 = lm_head_quant == LmHeadQuantMode::W8A16;
    summary.record_quantized(is_w8a16, qw.sqnr_db, saved_bytes);

    let flat = Arc::new(Int8FlatWeight {
        qweight_flat: upload_bytes(runtime, bytemuck::cast_slice::<i8, u8>(&qw.qweight_flat))?,
        w_scale: upload_f32(runtime, &qw.w_scale)?,
        n: qw.n,
        k: qw.k,
        bs_is_humming_layout: qw.bs_is_humming_layout,
        humming_supported: AtomicBool::new(has_humming_int8 && qw.bs_is_humming_layout),
        humming_sk_supported: AtomicBool::new(
            has_humming_int8
                && qw.bs_is_humming_layout
                && humming_int8_prefers_stream_k(qw.n, qw.k),
        ),
        cublaslt_per_ch: None,
    });
    match lm_head_quant {
        LmHeadQuantMode::W8A16 => Ok(DenseLinearWeight::Int8W8A16(flat)),
        LmHeadQuantMode::Int8Group128 => Ok(DenseLinearWeight::Int8W8A8(flat)),
        LmHeadQuantMode::Fp16 => unreachable!(),
    }
}

/// Check whether SM75-exclusive Transposed TC INT8 Group128 IMMA (`M=min_m..=8`, 130 TOPS) is
/// eligible respecting `decode_w8a8` and `SM75_RT_TRANSPOSED_TC_MIN_M` (F07: default `4`).
#[inline]
pub(crate) fn can_use_transposed_tc_int8_m2_8_for_mode(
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
#[inline]
pub(crate) fn can_use_transposed_tc_int8_m2_8(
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

/// Dual-path SM75 W8A8 execution on pre-quantized `(a_int8, a_scale)`:
/// - `m in 2..=8` -> SM75-exclusive Transposed TC IMMA (`sm75_transposed_tc_gemm_int8_g128_m2_8`)
///   when available (with automatic fallback to `__dp4a` GEMV);
/// - `m > 8` -> Humming `m8n8k16` IMMA (`sm75_humming_gemm_int8_group128`), enabling `use_stream_k = 1`
///   when `n <= 512 && k >= 2048 && !locks.is_null()` (with automatic `sk=0` then `__dp4a` fallback);
/// - `m == 1` (or fallback) -> `__dp4a` `sm75_int8_gemv_w8a8_group128`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dispatch_w8a8_int8_weight(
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

#[inline]
pub(crate) const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Static precomputed GPU gather-index table for zero-alloc, 128-bit `uint4` vectorized 2-way
/// unpacking of fused `[M, n0 + n1]` FP16 GEMM/GEMV outputs into contiguous `[M, n0]` & `[M, n1]`.
pub(crate) struct FusedSplit2Table {
    pub(crate) max_tokens: usize,
    pub(crate) n0: usize,
    pub(crate) n1: usize,
    pub(crate) unit_cols: usize,
    pub(crate) u0: usize,
    pub(crate) u1: usize,
    pub(crate) idx0: DeviceBuffer,
    pub(crate) idx1: DeviceBuffer,
    pub(crate) d_u32_max: DeviceBuffer,
}

impl FusedSplit2Table {
    pub(crate) fn allocate(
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn split_fp16(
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
pub(crate) struct FusedSplit3Table {
    pub(crate) max_tokens: usize,
    pub(crate) n0: usize,
    pub(crate) n1: usize,
    pub(crate) n2: usize,
    pub(crate) unit_cols: usize,
    pub(crate) u0: usize,
    pub(crate) u1: usize,
    pub(crate) u2: usize,
    pub(crate) idx0: DeviceBuffer,
    pub(crate) idx1: DeviceBuffer,
    pub(crate) idx2: DeviceBuffer,
    pub(crate) d_u32_max: DeviceBuffer,
}

impl FusedSplit3Table {
    pub(crate) fn allocate(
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn split_fp16(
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
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn split_kv_only_fp16(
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
