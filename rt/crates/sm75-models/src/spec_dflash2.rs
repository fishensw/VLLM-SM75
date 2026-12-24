//! Real GPU `Qwen4DFlash2GpuDrafter` (`RadixArk/Qwen4-35B-A3B-Dflash2`):
//!
//! - Exact BF16 -> FP16 or Wave R1-B zero-redundancy SM75 native INT8 `Group128` weights with full
//!   SM75 BF16-range transport codec (`dflash2_sm75.py` parity:
//!   `attn_out * (attention_value_scale / 256)` before `o_proj`, MLP `x / 32` before `gate_up_proj`,
//!   FP32 BF16-RNE SwiGLU + dynamic pow2 row-scale + GPU P2P `amax` sync before `down_proj` +
//!   `*(shared_scale / 256)`, and FP32 BF16-RNE residual RMSNorm `* 256`).
//! - Wave R1-B.2 Turbo SM75 INT8 dispatch (`Contract C-R1B.2`):
//!   - Decode/verify (`M <= 8`): zero-activation-quantization `int8_gemv_w8a16_group128` by default
//!     (opt-in `SM75_RT_INT8_DECODE_W8A8=1` switches `M <= 8` back to `__dp4a` W8A8 for A/B);
//!   - Context & batched draft (`M > 8`): Humming `m8n8k16` 2x IMMA (`use_stream_k = 1` for skinny
//!     `N <= 512 && K >= 2048` with `humming_locks`, auto-fallback `sk=0` -> `__dp4a` GEMV);
//!   - Fused single-copy `qkv_proj` (`[768, 2048]` draft) & `kv_proj` (`[256, 2048]` context) +
//!     shared `W8A16` `lm_head_tp` + hard-locked FP16 `CandidateSelector.hidden_projection`.
//! - Configurable draft block SWA (`config.is_causal` respected first, then `dflash_config.causal`,
//!   defaulting to `false`, matching `qwen3_dflash.py:88-92`) over 5-layer SWA context KV ring pool
//!   (`window = 2048`, `kv_heads_local = 1` on TP4 -> 20 MiB/rank).
//! - Fused dynamic grouped convolutions (`attention_conv` & `mlp_conv`: single `proj_both` GEMM ->
//!   `sm75_dflash2_dynamic_grouped_conv_scaled_fp16`).
//! - Ultra-low-latency propose (`< 2 ms`): thread-local CUDA Graph capture & replay for both
//!   committed context-KV append (`cap <= 64`) and 5-layer draft + `h_sel` + `lm_head_tp` + `topk`
//!   (`B <= 16`, `SM75_DFLASH2_DISABLE_GRAPH=1` eager fallback), SM75 cuBLAS Tensor Core GEMMs for
//!   FP16 `M >= 3` (`sm75_fp16_gemv_nt` for skinny `M <= 2`), persistent `PinnedBuffer` staging with
//!   RAII `StreamSyncOnDrop`, single-CTA P2P AllReduce (`elems <= 32768`), and 1-launch batched
//!   all-edges kernel (`sm75_dflash2_all_edges_partial_f32`) with only 2x host syncs.

use crate::context::{env_int8_cublaslt_prefill, transposed_tc_int8_min_m};
use crate::spec_gpu::{
    decode_cols_f16, decode_raw_slice_f16, decode_rows_f16, load_full_f16, p2p_allreduce_fp16,
    resolve_required, upload_bytes, upload_f16, upload_f32, SpecRuntimeRefs,
};
use rayon::prelude::*;
use sm75_aot_sys::types::Sm75HummingInt8GemmArgs;
use sm75_aot_sys::{Sm75AotLibrary, Sm75HummingGemmKind, SM75_ERR_UNSUPPORTED};
use sm75_core::{
    DenseQuantMode, LmHeadQuantMode, Result, Sm75Error, DEFAULT_INT8_SQNR_MIN_DB,
};
use sm75_cuda::{
    is_thread_local_capture_active, CublasHandle, CudaBackend, CudaEvent, CudaRuntime, CudaStream,
    DeviceBuffer, PinnedBuffer, StaticArena, ThreadLocalCudaGraph,
};
use sm75_loader::quant_int8::quantize_f32_to_int8_g128_flat;
use sm75_loader::{
    bf16_bits_to_f32, decode_scale_bytes_to_f32, f16_bits_to_f32, f32_to_f16_bits_clamped,
    fp8_e4m3fn_to_f32, quantize_bf16_to_int8_g128_flat, quantize_fp16_to_int8_g128_flat,
    resolve_fp8_scale_block_dims, should_never_quantize_tensor, QuantInt8Weight,
    RealCheckpointInspector, SafeDType, INT8_BS_TILE_N, INT8_GROUP_SIZE,
};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const DFLASH2_CTX_CHUNK_TOKENS: usize = 512;
const DFLASH2_CTX_GRAPH_MAX_TOKENS: usize = 64;
const DFLASH2_DRAFT_GRAPH_MAX_BATCH: usize = 16;
const DFLASH2_LM_HEAD_CHUNK_ROWS: usize = 64;
const DFLASH2_GEMV_MAX_M: usize = 2;
const DFLASH2_SM75_ACTIVATION_GAIN: f32 = 32.0;
const DFLASH2_SM75_RESIDUAL_GAIN: f32 = 256.0;
const DFLASH2_SM75_HALF_PAYLOAD_LIMIT: f32 = 32752.0;
const DFLASH2_P2P_SINGLE_CTA_MAX_FP16_ELEMS: usize = 32_768;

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
}

#[inline]
const fn align4(n: usize) -> usize {
    (n + 3) & !3
}

#[inline]
const fn select_ctx_graph_cap(num_tokens: usize) -> Option<usize> {
    if num_tokens == 0 || num_tokens > DFLASH2_CTX_GRAPH_MAX_TOKENS {
        None
    } else if num_tokens <= 8 {
        Some(8)
    } else if num_tokens <= 16 {
        Some(16)
    } else if num_tokens <= 32 {
        Some(32)
    } else {
        Some(64)
    }
}

/// Parsed configuration for a DFlash2 draft checkpoint (`config.json` + `dflash_config`).
#[derive(Debug, Clone)]
pub struct DFlash2DraftConfig {
    pub hidden_size: usize,
    pub target_hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub is_causal: bool,
    pub is_neox_style: bool,
    pub attention_value_scale: f32,
    pub is_bf16_checkpoint: bool,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub vocab_size: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub output_multiplier: f32,
    pub input_embedding_scale: f32,
    pub final_logit_softcapping: Option<f32>,
}

impl Default for DFlash2DraftConfig {
    fn default() -> Self {
        Self {
            hidden_size: 2048,
            target_hidden_size: 2048,
            intermediate_size: 6144,
            num_hidden_layers: 5,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 128,
            sliding_window: 2048,
            is_causal: false,
            is_neox_style: true,
            attention_value_scale: 1.0,
            is_bf16_checkpoint: false,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 1.0,
            vocab_size: 248_320,
            block_size: 8,
            mask_token_id: 248_077,
            target_layer_ids: vec![19, 23, 27, 31, 35],
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 256,
            selector_top_k: 16,
            output_multiplier: 1.0,
            input_embedding_scale: 1.0,
            final_logit_softcapping: None,
        }
    }
}

impl DFlash2DraftConfig {
    /// Parse `config.json` in `draft_model_path` (or its parent directory if a file path was passed).
    pub fn load_from_dir(draft_model_path: &Path) -> Result<Self> {
        let dir = if draft_model_path.is_file() {
            draft_model_path.parent().unwrap_or(draft_model_path)
        } else {
            draft_model_path
        };
        let cfg_path = dir.join("config.json");
        if !cfg_path.is_file() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(&cfg_path).map_err(|e| {
            Sm75Error::Loader(format!(
                "failed to read DFlash2 config '{}': {e}",
                cfg_path.display()
            ))
        })?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(json_str: &str) -> Result<Self> {
        let root: serde_json::Value = serde_json::from_str(json_str).map_err(|e| {
            Sm75Error::Loader(format!("invalid DFlash2 config.json: {e}"))
        })?;
        let mut cfg = Self::default();
        let dflash = root
            .get("dflash_config")
            .or_else(|| root.get("eagle_config"));
        let rope_params = root
            .get("rope_parameters")
            .or_else(|| root.get("rope_scaling"));

        if let Some(v) = root.get("hidden_size").and_then(|v| v.as_u64()) {
            cfg.hidden_size = v as usize;
            cfg.target_hidden_size = v as usize;
        }
        if let Some(v) = root.get("target_hidden_size").and_then(|v| v.as_u64()) {
            cfg.target_hidden_size = v as usize;
        }
        if let Some(v) = root.get("intermediate_size").and_then(|v| v.as_u64()) {
            cfg.intermediate_size = v as usize;
        }
        if let Some(v) = root.get("num_hidden_layers").and_then(|v| v.as_u64()) {
            cfg.num_hidden_layers = v as usize;
        }
        if let Some(v) = root.get("num_attention_heads").and_then(|v| v.as_u64()) {
            cfg.num_attention_heads = v as usize;
        }
        if let Some(v) = root.get("num_key_value_heads").and_then(|v| v.as_u64()) {
            cfg.num_key_value_heads = v as usize;
        }
        if let Some(v) = root.get("head_dim").and_then(|v| v.as_u64()) {
            cfg.head_dim = v as usize;
        } else if cfg.num_attention_heads > 0 {
            cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
        }
        if let Some(v) = root.get("sliding_window").and_then(|v| v.as_u64()) {
            cfg.sliding_window = v as usize;
        }
        // Matches `qwen3_dflash.py:88-92` (`_dflash_layer_causal`): explicit top-level
        // `config.is_causal` is respected first, then `dflash_config.causal` /
        // `dflash_config.is_causal`, falling back to `false` when unspecified.
        if let Some(v) = root.get("is_causal").and_then(|v| v.as_bool()) {
            cfg.is_causal = v;
        } else if let Some(v) = dflash
            .and_then(|dc| dc.get("causal").or_else(|| dc.get("is_causal")))
            .and_then(|v| v.as_bool())
        {
            cfg.is_causal = v;
        }
        if let Some(v) = root
            .get("is_neox_style")
            .and_then(|v| v.as_bool())
            .or_else(|| {
                dflash
                    .and_then(|dc| dc.get("is_neox_style"))
                    .and_then(|v| v.as_bool())
            })
        {
            cfg.is_neox_style = v;
        }
        if let Some(v) = dflash
            .and_then(|dc| {
                dc.get("attention_value_scale")
                    .or_else(|| dc.get("v_scale"))
            })
            .or_else(|| {
                root.get("attention_value_scale")
                    .or_else(|| root.get("v_scale"))
            })
            .and_then(|v| v.as_f64())
        {
            cfg.attention_value_scale = v as f32;
        }
        if let Some(dtype_str) = root
            .get("torch_dtype")
            .or_else(|| root.get("dtype"))
            .and_then(|v| v.as_str())
        {
            let lower = dtype_str.trim().to_ascii_lowercase();
            cfg.is_bf16_checkpoint =
                matches!(lower.as_str(), "bf16" | "bfloat16" | "torch.bfloat16");
        }
        if let Some(v) = root.get("rms_norm_eps").and_then(|v| v.as_f64()) {
            cfg.rms_norm_eps = v as f32;
        }
        if let Some(v) = root
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .or_else(|| rope_params.and_then(|r| r.get("rope_theta")).and_then(|v| v.as_f64()))
        {
            cfg.rope_theta = v as f32;
        }
        if let Some(v) = root
            .get("partial_rotary_factor")
            .and_then(|v| v.as_f64())
            .or_else(|| {
                rope_params
                    .and_then(|r| r.get("partial_rotary_factor"))
                    .and_then(|v| v.as_f64())
            })
        {
            cfg.partial_rotary_factor = v as f32;
        }
        if let Some(v) = root.get("vocab_size").and_then(|v| v.as_u64()) {
            cfg.vocab_size = v as usize;
        }
        if let Some(arr) = root.get("target_layer_ids").and_then(|v| v.as_array()) {
            let ids: Vec<usize> = arr
                .iter()
                .filter_map(|x| x.as_u64().map(|n| n as usize))
                .collect();
            if !ids.is_empty() {
                cfg.target_layer_ids = ids;
            }
        }

        if let Some(dc) = dflash {
            if let Some(v) = dc.get("block_size").and_then(|v| v.as_u64()) {
                cfg.block_size = v as usize;
            }
            if let Some(v) = dc.get("mask_token_id").and_then(|v| v.as_u64()) {
                cfg.mask_token_id = v as u32;
            }
            if let Some(arr) = dc
                .get("target_layer_ids")
                .or_else(|| dc.get("layer_ids"))
                .and_then(|v| v.as_array())
            {
                let ids: Vec<usize> = arr
                    .iter()
                    .filter_map(|x| x.as_u64().map(|n| n as usize))
                    .collect();
                if !ids.is_empty() {
                    cfg.target_layer_ids = ids;
                }
            }
            if let Some(v) = dc.get("conv_kernel_size").and_then(|v| v.as_u64()) {
                cfg.conv_kernel_size = v as usize;
            }
            if let Some(v) = dc.get("conv_group_size").and_then(|v| v.as_u64()) {
                cfg.conv_group_size = v as usize;
            }
            if let Some(v) = dc.get("selector_rank").and_then(|v| v.as_u64()) {
                cfg.selector_rank = v as usize;
            }
            if let Some(v) = dc.get("selector_top_k").and_then(|v| v.as_u64()) {
                cfg.selector_top_k = v as usize;
            }
            if let Some(v) = dc.get("output_multiplier").and_then(|v| v.as_f64()) {
                cfg.output_multiplier = v as f32;
            }
            if let Some(v) = dc.get("input_embedding_scale").and_then(|v| v.as_f64()) {
                cfg.input_embedding_scale = v as f32;
            }
            if let Some(v) = dc.get("swa_window_size").and_then(|v| v.as_u64()) {
                cfg.sliding_window = v as usize;
            }
            if let Some(v) = dc.get("final_logit_softcapping").and_then(|v| v.as_f64()) {
                if v > 0.0 {
                    cfg.final_logit_softcapping = Some(v as f32);
                }
            }
        }
        Ok(cfg)
    }
}

struct DFlash2ConvWeights {
    base_prepare: DeviceBuffer,   // FP16 [taps, hidden_size]
    base_finish: DeviceBuffer,    // FP16 [taps, hidden_size]
    proj_both: DenseLinearWeight, // FP16 or INT8 Group128 [2 * taps * num_groups, hidden_size]
}

impl DFlash2ConvWeights {
    fn vram_bytes(&self) -> u64 {
        (self.base_prepare.len() + self.base_finish.len() + self.proj_both.vram_bytes()) as u64
    }
}

enum DFlash2QkvWeights {
    Split {
        q_proj: DenseLinearWeight, // [q_heads_local * head_dim, H]
        k_proj: DenseLinearWeight, // [kv_heads_local * head_dim, H]
        v_proj: DenseLinearWeight, // [kv_heads_local * head_dim, H]
    },
    /// Wave R1-B.2 fused single-copy INT8 weights:
    /// - `qkv_proj [q_dim + 2 * kv_dim, H]` (draft `M=8` W8A16, batched `M>8` Humming `(768, 2048)`);
    /// - `kv_proj [2 * kv_dim, H]` (context `M<=8` W8A16, prefill `M>8` Humming `(256, 2048)` `sk=1`).
    FusedInt8 {
        qkv_proj: DenseLinearWeight,
        kv_proj: DenseLinearWeight,
    },
}

impl DFlash2QkvWeights {
    #[inline]
    fn vram_bytes(&self) -> usize {
        match self {
            Self::Split {
                q_proj,
                k_proj,
                v_proj,
            } => q_proj.vram_bytes() + k_proj.vram_bytes() + v_proj.vram_bytes(),
            Self::FusedInt8 { qkv_proj, kv_proj } => qkv_proj.vram_bytes() + kv_proj.vram_bytes(),
        }
    }

    #[inline]
    fn any_w8a8(&self) -> bool {
        match self {
            Self::Split {
                q_proj,
                k_proj,
                v_proj,
            } => q_proj.is_w8a8() || k_proj.is_w8a8() || v_proj.is_w8a8(),
            Self::FusedInt8 { qkv_proj, kv_proj } => qkv_proj.is_w8a8() || kv_proj.is_w8a8(),
        }
    }

    #[inline]
    fn all_kv_w8a8(&self) -> bool {
        match self {
            Self::Split { k_proj, v_proj, .. } => k_proj.is_w8a8() && v_proj.is_w8a8(),
            Self::FusedInt8 { kv_proj, .. } => kv_proj.is_w8a8(),
        }
    }

    #[inline]
    fn any_kv_w8a8(&self) -> bool {
        match self {
            Self::Split { k_proj, v_proj, .. } => k_proj.is_w8a8() || v_proj.is_w8a8(),
            Self::FusedInt8 { kv_proj, .. } => kv_proj.is_w8a8(),
        }
    }
}

struct DFlash2LayerWeights {
    input_layernorm: DeviceBuffer,          // FP16 [H]
    post_attention_layernorm: DeviceBuffer, // FP16 [H]
    attn_conv: DFlash2ConvWeights,
    mlp_conv: DFlash2ConvWeights,
    qkv: DFlash2QkvWeights,
    q_norm: DeviceBuffer,                   // FP16 [head_dim]
    k_norm: DeviceBuffer,                   // FP16 [head_dim]
    o_proj: DenseLinearWeight,              // [H, q_heads_local * head_dim]
    sink_bias: Option<DeviceBuffer>,        // FP32 [q_heads_local]
    gate_up_proj: DenseLinearWeight,        // [2 * inter_local, H]
    down_proj: DenseLinearWeight,           // [H, inter_local]
    down_proj_l2_bound: f32,                // max_row ||down_proj_local[row,:]||_2
}

impl DFlash2LayerWeights {
    fn vram_bytes(&self) -> u64 {
        let sink = self.sink_bias.as_ref().map_or(0, |b| b.len());
        (self.input_layernorm.len()
            + self.post_attention_layernorm.len()
            + self.qkv.vram_bytes()
            + self.q_norm.len()
            + self.k_norm.len()
            + self.o_proj.vram_bytes()
            + sink
            + self.gate_up_proj.vram_bytes()
            + self.down_proj.vram_bytes()) as u64
            + self.attn_conv.vram_bytes()
            + self.mlp_conv.vram_bytes()
    }
}

struct DFlash2CandidateSelectorWeights {
    /// Hard-locked FP16 (Wave R1-B.2 Upgrade 5, aligning with `qwen3_dflash2.py:552` — NEVER quantize!).
    hidden_projection: DeviceBuffer,    // FP16 [rank_local, H]
    predecessor_codebook: DeviceBuffer, // FP16 [codebook_vocab, rank_local]
    successor_codebook: DeviceBuffer,   // FP16 [codebook_vocab, rank_local]
    rank_local: usize,
    codebook_vocab: usize,
}

impl DFlash2CandidateSelectorWeights {
    fn vram_bytes(&self) -> u64 {
        (self.hidden_projection.len()
            + self.predecessor_codebook.len()
            + self.successor_codebook.len()) as u64
    }
}

struct DFlash2KvRingLayer {
    k_ring: DeviceBuffer, // FP16 [max_seq_slots * window_size, kv_heads_local, head_dim]
    v_ring: DeviceBuffer, // FP16 [max_seq_slots * window_size, kv_heads_local, head_dim]
}

impl DFlash2KvRingLayer {
    fn vram_bytes(&self) -> u64 {
        (self.k_ring.len() + self.v_ring.len()) as u64
    }
}

#[derive(Clone, Copy)]
struct CtxKvItem {
    src_row: usize,
    seq_slot: u32,
    pos: u32,
}

/// Persistent page-locked host staging buffers eliminating all pageable H2D/D2H transfers.
struct DFlash2PinnedStaging {
    runtime: Arc<CudaRuntime>,
    ctx_meta: PinnedBuffer,    // packed I32 [pos..., ring_slots...]
    draft_meta: PinnedBuffer,  // packed I32 [ids..., pos..., seq_slots..., ctx_lens...]
    topk_packed: PinnedBuffer, // packed [ids: I32[align4(m_mask*eff_top_k)], vals: F32[m_mask*eff_top_k]]
    edge_in: PinnedBuffer,     // packed I32 [anchor_ids..., cand_ids...]
    edge_out: PinnedBuffer,    // F32 [B * (1 + (K - 1) * top_k) * top_k]
}

impl DFlash2PinnedStaging {
    fn new(
        runtime: &Arc<CudaRuntime>,
        max_seq_slots: usize,
        block_size: usize,
        num_spec_tokens: usize,
        top_k: usize,
    ) -> Result<Self> {
        let slots = max_seq_slots.max(4);
        let k_steps = num_spec_tokens.max(1);
        let tk = top_k.max(1);
        let ctx_bytes = (4096 * 2 * 4).max(DFLASH2_CTX_CHUNK_TOKENS * 2 * 4);
        let draft_bytes = ((slots * block_size * 2 + slots * 2 + 16) * 4).max(1024);
        let topk_elems = slots * k_steps * tk;
        let topk_packed_bytes = ((align4(topk_elems) + topk_elems) * 4).max(2048);
        let edge_in_bytes = ((slots + 4 + topk_elems) * 4).max(1024);
        let rows_per_seq = 1 + k_steps.saturating_sub(1) * tk;
        let edge_out_bytes = (slots * rows_per_seq * tk * 4).max(8192);
        Ok(Self {
            runtime: Arc::clone(runtime),
            ctx_meta: PinnedBuffer::new(Arc::clone(runtime), ctx_bytes)?,
            draft_meta: PinnedBuffer::new(Arc::clone(runtime), draft_bytes)?,
            topk_packed: PinnedBuffer::new(Arc::clone(runtime), topk_packed_bytes)?,
            edge_in: PinnedBuffer::new(Arc::clone(runtime), edge_in_bytes)?,
            edge_out: PinnedBuffer::new(Arc::clone(runtime), edge_out_bytes)?,
        })
    }
}

#[inline]
fn ensure_pinned_bytes(
    runtime: &Arc<CudaRuntime>,
    buf: &mut PinnedBuffer,
    min_bytes: usize,
) -> Result<()> {
    if buf.len() < min_bytes {
        let new_len = min_bytes.next_power_of_two().max(256);
        *buf = PinnedBuffer::new(Arc::clone(runtime), new_len)?;
    }
    Ok(())
}

/// RAII Drop guard ensuring any in-flight async H2D/D2H DMA referencing `DFlash2PinnedStaging`
/// is synchronized on early `Err` / panic before pinned buffers can be reallocated or dropped.
/// Zero overhead on the happy path (disarmed right after explicit `stream.synchronize()`).
struct StreamSyncOnDrop<'a> {
    stream: &'a CudaStream,
    armed: bool,
}

impl<'a> StreamSyncOnDrop<'a> {
    #[inline]
    fn new(stream: &'a CudaStream) -> Self {
        Self {
            stream,
            armed: false,
        }
    }

    #[inline]
    fn arm(&mut self) {
        self.armed = true;
    }

    #[inline]
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StreamSyncOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.stream.synchronize();
        }
    }
}

/// Fast FP16 NT linear dispatch:
/// - `M in 2..=8`: SM75 Transposed TC GEMM (`sm75_transposed_tc_gemm_fp16_m2_8`) when available;
/// - `M == 1` (or fallback `M <= 2`, `k % 8 == 0`): `sm75_fp16_gemv_nt`;
/// - Otherwise (`M > 8` / fallback): SM75 cuBLAS Tensor Core `gemm_f16_row_major_nt`.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_f16_nt(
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

/// Dispatch a `DenseLinearWeight` using SM75 Transposed TC INT8 IMMA on `M in 2..=8` when
/// pre-quantized `(a_int8, a_scale)` are supplied, zero-act-quant `W8A16` on `M == 1 && !decode_w8a8`,
/// pre-quantized `(a_int8, a_scale)` (with Humming `m8n8k16` + Stream-K on `M > 8`) when W8A8,
/// `int8_gemv_w8a16_group128` when W8A16, or FP16 `gemm_f16_nt` when FP16.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn dflash2_linear_prequant(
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
    w: &DenseLinearWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    match w {
        DenseLinearWeight::Fp16(buf) => gemm_f16_nt(refs, m, n, k, a_fp16, buf.as_ptr(), c_fp16),
        DenseLinearWeight::Int8W8A8(flat) => {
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
        DenseLinearWeight::Int8W8A16(flat) => refs.aot.int8_gemv_w8a16_group128(
            a_fp16,
            flat.qweight_flat.as_ptr() as *const i8,
            flat.w_scale.as_ptr() as *const f32,
            c_fp16,
            m as i32,
            n as i32,
            k as i32,
            i32::from(flat.bs_is_humming_layout),
            refs.stream.raw(),
        ),
    }
}

/// Dispatch a `DenseLinearWeight` from FP16 activations `a_fp16`:
/// - `Int8W8A8`: `M in 2..=8` with `has_transposed_tc_gemm()` -> quantize + SM75 Transposed TC IMMA;
///   `M == 1 && !decode_w8a8` -> zero-act-quant `int8_gemv_w8a16_group128`;
///   `M > 8 || decode_w8a8` -> quantize into `(d_act_q, d_act_s)` + Humming `m8n8k16` (`sk=1` for skinny-N) / `__dp4a`.
/// - `Int8W8A16`: zero-act-quant `int8_gemv_w8a16_group128` for all `M`.
/// - `Fp16`: `gemm_f16_nt`.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn dflash2_linear_auto(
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
    w: &DenseLinearWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    match w {
        DenseLinearWeight::Fp16(buf) => gemm_f16_nt(refs, m, n, k, a_fp16, buf.as_ptr(), c_fp16),
        DenseLinearWeight::Int8W8A8(flat) => {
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
        DenseLinearWeight::Int8W8A16(flat) => refs.aot.int8_gemv_w8a16_group128(
            a_fp16,
            flat.qweight_flat.as_ptr() as *const i8,
            flat.w_scale.as_ptr() as *const f32,
            c_fp16,
            m as i32,
            n as i32,
            k as i32,
            i32::from(flat.bs_is_humming_layout),
            refs.stream.raw(),
        ),
    }
}

/// Direct UVA P2P FP16 AllReduce using the 1-CTA fast path for `elems <= 32768`,
/// falling back to multi-CTA `p2p_allreduce_fp16` for larger batches.
unsafe fn dflash2_p2p_allreduce_fp16(
    refs: &SpecRuntimeRefs<'_>,
    in_ptr: *const c_void,
    out_ptr: *mut c_void,
    num_tokens: usize,
    hidden_size: usize,
) -> Result<()> {
    let elems = num_tokens * hidden_size;
    if refs.world_size > 1
        && elems > 0
        && elems <= DFLASH2_P2P_SINGLE_CTA_MAX_FP16_ELEMS
        && (elems & 7) == 0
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
                    }) => {}
                    Err(e) => return Err(e),
                }
            }
        }
    }
    p2p_allreduce_fp16(refs, in_ptr, out_ptr, num_tokens, hidden_size)
}

/// Vocab-parallel FP16 token embedding lookup using a caller-provided scratch buffer
/// and single-CTA P2P AllReduce when eligible (ZERO arena allocations -> CUDA Graph safe).
unsafe fn dflash2_tp_embed_tokens_fp16_with_scratch(
    refs: &SpecRuntimeRefs<'_>,
    d_token_ids: *const i32,
    d_local_scratch: *mut c_void,
    out_f16: *mut c_void,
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
        num_tokens,
        hidden_size,
    )
}

/// Pure GPU UVA P2P AllGather of per-row FP32 MLP scales (`[num_rows]` -> `[num_rows, world_size]`)
/// via `sm75_p2p_allgather_fp16` (`2` u16 elements = 4 B per row), with eager NCCL `all_gather_i32`
/// + pure-GPU `copy_strided_rows_fp16` transpose fallback when Direct UVA P2P is unavailable (G04).
unsafe fn dflash2_p2p_allgather_f32_scales(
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
unsafe fn dflash2_residual_rmsnorm(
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

/// Static pre-allocated device workspace for a captured context-KV append CUDA Graph
/// (`cap` in `{8, 16, 32, 64}`; unused padding rows have `ring_slots = -1` and are skipped).
struct DFlash2CtxGraphSlot {
    // Declared FIRST so `cudaGraphExec_t`/`cudaGraph_t` are destroyed before freeing buffers.
    graph: Mutex<ThreadLocalCudaGraph>,
    stream_raw: usize,
    off_ring_i32: usize,
    total_meta_i32: usize,
    d_aux_in: DeviceBuffer, // FP16 [cap, fc_in]
    d_meta: DeviceBuffer,   // packed I32 [pos[align4(cap)], ring_slots[align4(cap)]]
    d_proj: DeviceBuffer,   // FP16 [cap, H]
    d_norm: DeviceBuffer,   // FP16 [cap, H]
    d_kv: DeviceBuffer,     // FP16 [cap, 2 * kv_dim] (fused kv_proj output)
    d_k: DeviceBuffer,      // FP16 [cap, kv_dim]
    d_v: DeviceBuffer,      // FP16 [cap, kv_dim]
    d_act_q: DeviceBuffer,  // INT8 [cap, max(fc_in, H)] (16 B dummy when FP16/W8A16 only)
    d_act_s: DeviceBuffer,  // FP32 [cap, max(fc_in, H) / 128]
    warmed_up: bool,
    captured: bool,
    capture_failed: bool,
}

impl DFlash2CtxGraphSlot {
    #[allow(clippy::too_many_arguments)]
    fn new(
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        cap: usize,
        fc_in: usize,
        h: usize,
        kv_dim: usize,
        need_w8a8_scratch: bool,
    ) -> Result<Self> {
        let off_ring_i32 = align4(cap);
        let total_meta_i32 = off_ring_i32 + align4(cap);
        let mut d_aux_in = runtime.alloc_device((cap * fc_in * 2).max(16))?;
        // Ensure padding rows start with clean finite zeros.
        d_aux_in.zero_async(stream)?;
        let d_meta = runtime.alloc_device((total_meta_i32 * 4).max(16))?;
        let d_proj = runtime.alloc_device((cap * h * 2).max(16))?;
        let d_norm = runtime.alloc_device((cap * h * 2).max(16))?;
        let d_kv = runtime.alloc_device((cap * 2 * kv_dim * 2).max(16))?;
        let d_k = runtime.alloc_device((cap * kv_dim * 2).max(16))?;
        let d_v = runtime.alloc_device((cap * kv_dim * 2).max(16))?;
        let max_k = fc_in.max(h);
        let max_groups = (max_k / INT8_GROUP_SIZE).max(1);
        let d_act_q = runtime.alloc_device(if need_w8a8_scratch {
            (cap * max_k).max(16)
        } else {
            16
        })?;
        let d_act_s = runtime.alloc_device(if need_w8a8_scratch {
            (cap * max_groups * 4).max(16)
        } else {
            16
        })?;
        Ok(Self {
            graph: Mutex::new(ThreadLocalCudaGraph::new(
                Arc::clone(runtime),
                vec![cap as u32],
            )),
            stream_raw: stream.raw() as usize,
            off_ring_i32,
            total_meta_i32,
            d_aux_in,
            d_meta,
            d_proj,
            d_norm,
            d_kv,
            d_k,
            d_v,
            d_act_q,
            d_act_s,
            warmed_up: false,
            captured: false,
            capture_failed: false,
        })
    }
}

/// External runtime pointer bindings baked into a captured DFlash2 draft CUDA Graph.
/// If any binding ever changes across steps, the cached slot/graph is cleanly rebuilt.
#[derive(Clone, Copy, PartialEq, Eq)]
struct DFlash2DraftGraphBindings {
    stream_raw: usize,
    embed_tokens_tp: usize,
    lm_head_tp: usize,
    lm_head_scale: usize,
    lm_head_mode: u8,
    vocab_start: u32,
    vocab_end: u32,
    world_size: u32,
    p2p_staging_addr: u64,
}

/// Raw device pointer bundle shared by both CUDA Graph capture/replay and eager execution
/// of the 5-layer DFlash2 draft + `h_sel` + `lm_head_tp` + `topk_vocab_fp16` body.
#[derive(Clone, Copy)]
struct DFlash2DraftBufs {
    d_draft_ids: *const i32,
    d_draft_pos: *const i32,
    d_seq_slots: *const i32,
    d_ctx_lens: *const i32,
    d_x_f16: *mut c_void,
    d_res_f32: *mut f32,
    d_h_f16: *mut c_void,
    d_h_f32: *mut c_void,
    d_delta_both: *mut c_void,
    d_conv_in: *mut c_void,
    d_qkv: *mut c_void,
    d_q: *mut c_void,
    d_k: *mut c_void,
    d_v: *mut c_void,
    d_attn_out: *mut c_void,
    d_o_local: *mut c_void,
    d_o_reduced: *mut c_void,
    d_gu: *mut c_void,
    d_act: *mut c_void,
    d_act_q: *mut i8,
    d_act_s: *mut f32,
    d_scales_local: *mut f32,
    d_scales_gathered: *mut f32,
    d_scales_shared: *mut f32,
    d_mask: *mut c_void,
    d_h_sel: *mut c_void,
    d_lm_logits: *mut c_void,
    d_topk_ids: *mut i32,
    d_topk_vals: *mut f32,
}

/// Static pre-allocated device workspace for a captured per-`batch_size` DFlash2 draft CUDA Graph.
struct DFlash2DraftGraphSlot {
    // Declared FIRST so `cudaGraphExec_t`/`cudaGraph_t` are destroyed before freeing buffers.
    graph: Mutex<ThreadLocalCudaGraph>,
    bindings: DFlash2DraftGraphBindings,
    off_pos: usize,
    off_slots: usize,
    off_ctx: usize,
    off_topk_vals_elems: usize,
    d_draft_meta: DeviceBuffer,
    d_x_f16: DeviceBuffer,
    d_res_f32: DeviceBuffer,
    d_h_f16: DeviceBuffer,
    d_h_f32: DeviceBuffer,
    d_delta_both: DeviceBuffer,
    d_conv_in: DeviceBuffer,
    d_qkv: DeviceBuffer,
    d_q: DeviceBuffer,
    d_k: DeviceBuffer,
    d_v: DeviceBuffer,
    d_attn_out: DeviceBuffer,
    d_o_local: DeviceBuffer,
    d_o_reduced: DeviceBuffer,
    d_gu: DeviceBuffer,
    d_act: DeviceBuffer,
    d_act_q: DeviceBuffer,
    d_act_s: DeviceBuffer,
    d_scales_local: DeviceBuffer,
    d_scales_gathered: DeviceBuffer,
    d_scales_shared: DeviceBuffer,
    d_mask: Option<DeviceBuffer>,
    d_h_sel: DeviceBuffer,
    d_lm_logits: DeviceBuffer,
    d_topk_packed: DeviceBuffer,
    d_edge_in: DeviceBuffer,
    d_edge_out: DeviceBuffer,
    warmed_up: bool,
    captured: bool,
    capture_failed: bool,
}

impl DFlash2DraftGraphSlot {
    #[allow(clippy::too_many_arguments)]
    fn new(
        runtime: &Arc<CudaRuntime>,
        bindings: DFlash2DraftGraphBindings,
        batch_size: usize,
        block_size: usize,
        k_steps: usize,
        h: usize,
        q_dim: usize,
        kv_dim: usize,
        conv_both_dim: usize,
        inter_local: usize,
        rank_local: usize,
        vocab_local: usize,
        top_k: usize,
        eff_top_k: usize,
        use_sm75_transport: bool,
        need_w8a8_scratch: bool,
    ) -> Result<Self> {
        let t_draft = batch_size * block_size;
        let m_mask = batch_size * k_steps;
        let off_pos = align4(t_draft);
        let off_slots = off_pos + align4(t_draft);
        let off_ctx = off_slots + align4(batch_size);
        let total_meta_i32 = off_ctx + align4(batch_size);

        let topk_elems = m_mask * eff_top_k;
        let off_topk_vals_elems = align4(topk_elems);
        let total_topk_packed_elems = off_topk_vals_elems + topk_elems;
        let lm_chunk = m_mask.min(DFLASH2_LM_HEAD_CHUNK_ROWS).max(1);

        let rows_per_seq = 1 + k_steps.saturating_sub(1) * top_k;
        // Layout: `[anchor_ids(align4(B)), out_cand_ids(align4(M*K)), out_draft_tokens(M)]`
        let total_edge_in_i32 = align4(batch_size) + align4(m_mask * top_k) + m_mask;
        // Layout: `[edges_f32(B * rows_per_seq * K), unary_f32(M * K)]` for `§11s` in-graph selector!
        let total_edge_elems = batch_size * rows_per_seq * top_k + m_mask * top_k;

        let ws = bindings.world_size.max(1) as usize;
        let max_k = h.max(q_dim).max(inter_local);
        let max_groups = (max_k / INT8_GROUP_SIZE).max(1);
        Ok(Self {
            graph: Mutex::new(ThreadLocalCudaGraph::new(
                Arc::clone(runtime),
                vec![batch_size as u32],
            )),
            bindings,
            off_pos,
            off_slots,
            off_ctx,
            off_topk_vals_elems,
            d_draft_meta: runtime.alloc_device((total_meta_i32 * 4).max(16))?,
            d_x_f16: runtime.alloc_device((t_draft * h * 2).max(16))?,
            d_res_f32: runtime.alloc_device((t_draft * h * 4).max(16))?,
            d_h_f16: runtime.alloc_device((t_draft * h * 2).max(16))?,
            d_h_f32: runtime.alloc_device((t_draft * h * 4).max(16))?,
            d_delta_both: runtime.alloc_device((t_draft * conv_both_dim * 2).max(16))?,
            d_conv_in: runtime.alloc_device((t_draft * h * 2).max(16))?,
            d_qkv: runtime.alloc_device((t_draft * (q_dim + 2 * kv_dim) * 2).max(16))?,
            d_q: runtime.alloc_device((t_draft * q_dim * 2).max(16))?,
            d_k: runtime.alloc_device((t_draft * kv_dim * 2).max(16))?,
            d_v: runtime.alloc_device((t_draft * kv_dim * 2).max(16))?,
            d_attn_out: runtime.alloc_device((t_draft * q_dim * 2).max(16))?,
            d_o_local: runtime.alloc_device((t_draft * h * 2).max(16))?,
            d_o_reduced: runtime.alloc_device((t_draft * h * 2).max(16))?,
            d_gu: runtime.alloc_device((t_draft * (2 * inter_local) * 2).max(16))?,
            d_act: runtime.alloc_device((t_draft * inter_local * 2).max(16))?,
            d_act_q: runtime.alloc_device(if need_w8a8_scratch {
                (t_draft * max_k).max(16)
            } else {
                16
            })?,
            d_act_s: runtime.alloc_device(if need_w8a8_scratch {
                (t_draft * max_groups * 4).max(16)
            } else {
                16
            })?,
            d_scales_local: runtime.alloc_device(if use_sm75_transport {
                (t_draft * 4).max(16)
            } else {
                16
            })?,
            d_scales_gathered: runtime.alloc_device(if use_sm75_transport && ws > 1 {
                (t_draft * ws * 4).max(16)
            } else {
                16
            })?,
            d_scales_shared: runtime.alloc_device(if use_sm75_transport && ws > 1 {
                (t_draft * 4).max(16)
            } else {
                16
            })?,
            d_mask: if batch_size > 1 {
                Some(runtime.alloc_device((m_mask * h * 2).max(16))?)
            } else {
                None
            },
            d_h_sel: runtime.alloc_device((m_mask * rank_local * 2).max(16))?,
            d_lm_logits: runtime.alloc_device((lm_chunk * vocab_local * 2).max(16))?,
            d_topk_packed: runtime.alloc_device((total_topk_packed_elems * 4).max(16))?,
            d_edge_in: runtime.alloc_device((total_edge_in_i32 * 4).max(16))?,
            d_edge_out: runtime.alloc_device((total_edge_elems * 4).max(16))?,
            warmed_up: false,
            captured: false,
            capture_failed: false,
        })
    }

    #[inline]
    fn as_bufs(&self) -> DFlash2DraftBufs {
        let d_draft_ids = self.d_draft_meta.as_ptr() as *const i32;
        let d_topk_ids = self.d_topk_packed.raw_mut_ptr() as *mut i32;
        let d_topk_vals =
            unsafe { (self.d_topk_packed.raw_mut_ptr() as *mut f32).add(self.off_topk_vals_elems) };
        DFlash2DraftBufs {
            d_draft_ids,
            d_draft_pos: unsafe { d_draft_ids.add(self.off_pos) },
            d_seq_slots: unsafe { d_draft_ids.add(self.off_slots) },
            d_ctx_lens: unsafe { d_draft_ids.add(self.off_ctx) },
            d_x_f16: self.d_x_f16.raw_mut_ptr(),
            d_res_f32: self.d_res_f32.raw_mut_ptr() as *mut f32,
            d_h_f16: self.d_h_f16.raw_mut_ptr(),
            d_h_f32: self.d_h_f32.raw_mut_ptr(),
            d_delta_both: self.d_delta_both.raw_mut_ptr(),
            d_conv_in: self.d_conv_in.raw_mut_ptr(),
            d_qkv: self.d_qkv.raw_mut_ptr(),
            d_q: self.d_q.raw_mut_ptr(),
            d_k: self.d_k.raw_mut_ptr(),
            d_v: self.d_v.raw_mut_ptr(),
            d_attn_out: self.d_attn_out.raw_mut_ptr(),
            d_o_local: self.d_o_local.raw_mut_ptr(),
            d_o_reduced: self.d_o_reduced.raw_mut_ptr(),
            d_gu: self.d_gu.raw_mut_ptr(),
            d_act: self.d_act.raw_mut_ptr(),
            d_act_q: self.d_act_q.raw_mut_ptr() as *mut i8,
            d_act_s: self.d_act_s.raw_mut_ptr() as *mut f32,
            d_scales_local: self.d_scales_local.raw_mut_ptr() as *mut f32,
            d_scales_gathered: self.d_scales_gathered.raw_mut_ptr() as *mut f32,
            d_scales_shared: self.d_scales_shared.raw_mut_ptr() as *mut f32,
            d_mask: self
                .d_mask
                .as_ref()
                .map_or(std::ptr::null_mut(), |b| b.raw_mut_ptr()),
            d_h_sel: self.d_h_sel.raw_mut_ptr(),
            d_lm_logits: self.d_lm_logits.raw_mut_ptr(),
            d_topk_ids,
            d_topk_vals,
        }
    }
}

/// Pure GPU context-KV projection + ring-store kernel sequence (ZERO host allocs, ZERO arena
/// allocs, ZERO syncs — 100% CUDA Graph capture safe).
#[allow(clippy::too_many_arguments)]
unsafe fn launch_ctx_kv_ops(
    refs: &SpecRuntimeRefs<'_>,
    num_sms: u32,
    decode_w8a8: bool,
    humming_locks: *mut i32,
    use_sm75_transport: bool,
    fc_weight: &DenseLinearWeight,
    hidden_norm: &DeviceBuffer,
    layers: &[DFlash2LayerWeights],
    kv_rings: &[DFlash2KvRingLayer],
    d_aux_in: *const c_void,
    d_pos: *const i32,
    d_ring_slots: *const i32,
    d_ctx_proj: *mut c_void,
    d_ctx_norm: *mut c_void,
    d_kv: *mut c_void,
    d_k: *mut c_void,
    d_v: *mut c_void,
    d_act_q: *mut i8,
    d_act_s: *mut f32,
    num_tokens: usize,
    h: usize,
    fc_in: usize,
    kv_h: usize,
    hd: usize,
    eps: f32,
    rotary_dim: i32,
    rope_theta: f32,
) -> Result<()> {
    let kv_dim = kv_h * hd;
    // 1. `fc(d_aux_in)` `[num_tokens, fc_in] -> [num_tokens, H]`
    dflash2_linear_auto(
        refs,
        num_sms,
        decode_w8a8,
        humming_locks,
        num_tokens,
        h,
        fc_in,
        d_aux_in,
        d_act_q,
        d_act_s,
        fc_weight,
        d_ctx_proj,
    )?;

    // 2. `hidden_norm` + optional 1x shared DynamicGroup128 quant reused across all 5 layers' KV
    //    (used when `num_tokens > 8`, `decode_w8a8`, or SM75 Transposed TC INT8 IMMA on `M in 2..=8`).
    let tc_min_m = transposed_tc_int8_min_m(decode_w8a8);
    let use_w8a8_path = num_tokens > 8
        || decode_w8a8
        || (num_tokens >= tc_min_m && num_tokens <= 8 && refs.aot.has_transposed_tc_gemm());
    let all_kv_w8a8 =
        use_w8a8_path && !layers.is_empty() && layers.iter().all(|l| l.qkv.all_kv_w8a8());
    let any_kv_w8a8 = use_w8a8_path && layers.iter().any(|l| l.qkv.any_kv_w8a8());
    if !use_sm75_transport && all_kv_w8a8 && (h % INT8_GROUP_SIZE) == 0 {
        refs.aot.rmsnorm_to_int8_g128(
            d_ctx_proj as *const c_void,
            hidden_norm.as_ptr(),
            d_act_q,
            d_act_s,
            num_tokens as i32,
            h as i32,
            eps,
            0,
            refs.stream.raw(),
        )?;
    } else {
        dflash2_residual_rmsnorm(
            refs,
            use_sm75_transport,
            d_ctx_proj as *const c_void,
            std::ptr::null(),
            hidden_norm.as_ptr(),
            d_ctx_norm,
            std::ptr::null_mut(),
            num_tokens as i64,
            h as i32,
            eps,
            0,
            1.0,
        )?;
        if any_kv_w8a8 {
            refs.aot.quantize_dynamic_group128_fp16_to_int8(
                d_ctx_norm as *const c_void,
                d_act_q,
                d_act_s,
                num_tokens as i32,
                h as i32,
                refs.stream.raw(),
            )?;
        }
    }

    // 3. Per-layer fused `kv_proj` (or split `k_proj` / `v_proj`) -> plain `k_norm` -> NeoX RoPE -> KV ring store
    //    (`attention_value_scale` is applied linearly in FP32 inside `swa_attn_scaled`!)
    for (l, layer) in layers.iter().enumerate() {
        match &layer.qkv {
            DFlash2QkvWeights::FusedInt8 { kv_proj, .. } => {
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    num_tokens,
                    2 * kv_dim,
                    h,
                    d_ctx_norm as *const c_void,
                    d_act_q as *const i8,
                    d_act_s as *const f32,
                    kv_proj,
                    d_kv,
                )?;
                refs.aot.qsa_split_qgate_fp16(
                    d_kv as *const c_void,
                    d_k,
                    d_v,
                    num_tokens as i64,
                    1,
                    kv_dim as i32,
                    refs.stream.raw(),
                )?;
            }
            DFlash2QkvWeights::Split { k_proj, v_proj, .. } => {
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    num_tokens,
                    kv_dim,
                    h,
                    d_ctx_norm as *const c_void,
                    d_act_q as *const i8,
                    d_act_s as *const f32,
                    k_proj,
                    d_k,
                )?;
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    num_tokens,
                    kv_dim,
                    h,
                    d_ctx_norm as *const c_void,
                    d_act_q as *const i8,
                    d_act_s as *const f32,
                    v_proj,
                    d_v,
                )?;
            }
        }
        refs.aot.qk_rmsnorm_fp16(
            d_k,
            layer.k_norm.as_ptr(),
            num_tokens as i64,
            kv_h as i32,
            hd as i32,
            eps,
            0,
            refs.stream.raw(),
        )?;
        refs.aot.qsa_neox_partial_rope_fp16(
            std::ptr::null_mut(),
            d_k,
            d_pos,
            num_tokens as i64,
            0,
            kv_h as i32,
            hd as i32,
            rotary_dim,
            rope_theta,
            refs.stream.raw(),
        )?;
        refs.aot.dflash2_kv_ring_store_fp16(
            d_k as *const c_void,
            d_v as *const c_void,
            d_ring_slots,
            kv_rings[l].k_ring.raw_mut_ptr(),
            kv_rings[l].v_ring.raw_mut_ptr(),
            num_tokens as i32,
            kv_h as i32,
            hd as i32,
            refs.stream.raw(),
        )?;
    }
    Ok(())
}

/// Pure GPU 5-layer DFlash2 draft + `h_sel` + `lm_head_tp` + `topk_vocab_fp16` kernel sequence.
/// ZERO host allocations, ZERO arena allocations, ZERO syncs, ZERO NCCL — 100% CUDA Graph safe.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_draft_propose_ops(
    refs: &SpecRuntimeRefs<'_>,
    num_sms: u32,
    decode_w8a8: bool,
    humming_locks: *mut i32,
    qkv_split_tbl: &FusedSplit3Table,
    cfg: &DFlash2DraftConfig,
    layers: &[DFlash2LayerWeights],
    kv_rings: &[DFlash2KvRingLayer],
    selector: &DFlash2CandidateSelectorWeights,
    final_norm: &DeviceBuffer,
    mask_embedding: Option<&DeviceBuffer>,
    shared_lm_head: Option<&SharedLmHeadInt8>,
    q_h: usize,
    kv_h: usize,
    inter_local: usize,
    rotary_dim: i32,
    use_sm75_transport: bool,
    mlp_accum_limit: f32,
    batch_size: usize,
    k_steps: usize,
    eff_top_k: usize,
    vocab_local: usize,
    bufs: DFlash2DraftBufs,
) -> Result<()> {
    let block_size = cfg.block_size;
    let t_draft = batch_size * block_size;
    let m_mask = batch_size * k_steps;
    let h = cfg.hidden_size;
    let hd = cfg.head_dim;
    let q_dim = q_h * hd;
    let kv_dim = kv_h * hd;
    let taps = cfg.conv_kernel_size;
    let group_size = cfg.conv_group_size;
    let conv_proj_dim = taps * (h / group_size);
    let conv_both_dim = 2 * conv_proj_dim;
    let eps = cfg.rms_norm_eps;
    let attn_scale = 1.0f32 / (hd as f32).sqrt();
    let causal_flag = if cfg.is_causal { 1i32 } else { 0i32 };
    let res_gain = if use_sm75_transport {
        DFLASH2_SM75_RESIDUAL_GAIN
    } else {
        1.0
    };
    let attn_out_scale = if use_sm75_transport {
        cfg.attention_value_scale / DFLASH2_SM75_RESIDUAL_GAIN
    } else {
        cfg.attention_value_scale
    };
    let mlp_prep_scale = if use_sm75_transport {
        1.0 / DFLASH2_SM75_ACTIVATION_GAIN
    } else {
        1.0
    };
    let mlp_finish_in_scale = if use_sm75_transport {
        1.0 / DFLASH2_SM75_RESIDUAL_GAIN
    } else {
        1.0
    };
    let d_delta_fin_ptr =
        (bufs.d_delta_both as *const u8).add(conv_proj_dim * 2) as *const c_void;

    // 1. Shared vocab-parallel token embeddings -> `d_x_f16 [T_draft, H]` (reuses `d_o_local` scratch).
    dflash2_tp_embed_tokens_fp16_with_scratch(
        refs,
        bufs.d_draft_ids,
        bufs.d_o_local,
        bufs.d_x_f16,
        t_draft,
        h,
    )?;

    // Optional dedicated mask embedding override (if shipped by checkpoint).
    if let Some(mask_emb) = mask_embedding {
        let row_bytes = h * 2;
        for b in 0..batch_size {
            for j in 1..block_size {
                let dst = (bufs.d_x_f16 as *mut u8).add((b * block_size + j) * row_bytes)
                    as *mut c_void;
                refs.runtime
                    .memcpy_d2d_async(dst, mask_emb.as_ptr(), row_bytes, refs.stream)?;
            }
        }
    }

    // Layer 0 input norm initializes FP32 residual (`residual_in = null`, `x_is_fp32 = 0`).
    dflash2_residual_rmsnorm(
        refs,
        use_sm75_transport,
        bufs.d_x_f16 as *const c_void,
        std::ptr::null(),
        layers[0].input_layernorm.as_ptr(),
        bufs.d_h_f16,
        bufs.d_res_f32,
        t_draft as i64,
        h as i32,
        eps,
        0,
        cfg.input_embedding_scale,
    )?;

    // 2. Execute all 5 DFlash2 decoder layers.
    for (l, layer) in layers.iter().enumerate() {
        if l > 0 {
            dflash2_residual_rmsnorm(
                refs,
                use_sm75_transport,
                bufs.d_h_f32 as *const c_void,
                bufs.d_res_f32 as *const f32,
                layer.input_layernorm.as_ptr(),
                bufs.d_h_f16,
                bufs.d_res_f32,
                t_draft as i64,
                h as i32,
                eps,
                1,
                res_gain,
            )?;
        }

        // --- Attention sublayer ---
        dflash2_linear_auto(
            refs,
            num_sms,
            decode_w8a8,
            humming_locks,
            t_draft,
            conv_both_dim,
            h,
            bufs.d_h_f16 as *const c_void,
            bufs.d_act_q,
            bufs.d_act_s,
            &layer.attn_conv.proj_both,
            bufs.d_delta_both,
        )?;
        refs.aot.dflash2_dynamic_grouped_conv_scaled_fp16(
            bufs.d_h_f16 as *const c_void,
            layer.attn_conv.base_prepare.as_ptr(),
            bufs.d_delta_both as *const c_void,
            std::ptr::null(),
            bufs.d_conv_in,
            t_draft as i32,
            block_size as i32,
            h as i32,
            taps as i32,
            group_size as i32,
            conv_both_dim as i32,
            0,
            1.0,
            1.0,
            refs.stream.raw(),
        )?;

        // Fused single-launch `qkv_proj [q_dim + 2*kv_dim, H]` + 128-bit `uint4` unpack (Wave R1-B.2),
        // or Split `q_proj`/`k_proj`/`v_proj` (FP16 / SQNR fallback).
        match &layer.qkv {
            DFlash2QkvWeights::FusedInt8 { qkv_proj, .. } => {
                dflash2_linear_auto(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    t_draft,
                    q_dim + 2 * kv_dim,
                    h,
                    bufs.d_conv_in as *const c_void,
                    bufs.d_act_q,
                    bufs.d_act_s,
                    qkv_proj,
                    bufs.d_qkv,
                )?;
                qkv_split_tbl.split_fp16(
                    refs.aot,
                    refs.runtime,
                    refs.stream,
                    bufs.d_qkv as *const c_void,
                    bufs.d_q,
                    bufs.d_k,
                    bufs.d_v,
                    t_draft,
                )?;
            }
            DFlash2QkvWeights::Split {
                q_proj,
                k_proj,
                v_proj,
            } => {
                let tc_min_m = transposed_tc_int8_min_m(decode_w8a8);
                let any_qkv_w8a8 = (t_draft > 8
                    || decode_w8a8
                    || (t_draft >= tc_min_m && t_draft <= 8 && refs.aot.has_transposed_tc_gemm()))
                    && (q_proj.is_w8a8() || k_proj.is_w8a8() || v_proj.is_w8a8());
                if any_qkv_w8a8 {
                    refs.aot.quantize_dynamic_group128_fp16_to_int8(
                        bufs.d_conv_in as *const c_void,
                        bufs.d_act_q,
                        bufs.d_act_s,
                        t_draft as i32,
                        h as i32,
                        refs.stream.raw(),
                    )?;
                }
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    t_draft,
                    q_dim,
                    h,
                    bufs.d_conv_in as *const c_void,
                    bufs.d_act_q as *const i8,
                    bufs.d_act_s as *const f32,
                    q_proj,
                    bufs.d_q,
                )?;
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    t_draft,
                    kv_dim,
                    h,
                    bufs.d_conv_in as *const c_void,
                    bufs.d_act_q as *const i8,
                    bufs.d_act_s as *const f32,
                    k_proj,
                    bufs.d_k,
                )?;
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    t_draft,
                    kv_dim,
                    h,
                    bufs.d_conv_in as *const c_void,
                    bufs.d_act_q as *const i8,
                    bufs.d_act_s as *const f32,
                    v_proj,
                    bufs.d_v,
                )?;
            }
        }

        refs.aot.qk_rmsnorm_fp16(
            bufs.d_q,
            layer.q_norm.as_ptr(),
            t_draft as i64,
            q_h as i32,
            hd as i32,
            eps,
            0,
            refs.stream.raw(),
        )?;
        refs.aot.qk_rmsnorm_fp16(
            bufs.d_k,
            layer.k_norm.as_ptr(),
            t_draft as i64,
            kv_h as i32,
            hd as i32,
            eps,
            0,
            refs.stream.raw(),
        )?;
        refs.aot.qsa_neox_partial_rope_fp16(
            bufs.d_q,
            bufs.d_k,
            bufs.d_draft_pos,
            t_draft as i64,
            q_h as i32,
            kv_h as i32,
            hd as i32,
            rotary_dim,
            cfg.rope_theta,
            refs.stream.raw(),
        )?;

        let sink_ptr = layer
            .sink_bias
            .as_ref()
            .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32);
        refs.aot.dflash2_swa_attn_scaled_fp16(
            bufs.d_q as *const c_void,
            bufs.d_k as *const c_void,
            bufs.d_v as *const c_void,
            kv_rings[l].k_ring.as_ptr(),
            kv_rings[l].v_ring.as_ptr(),
            bufs.d_seq_slots,
            bufs.d_ctx_lens,
            sink_ptr,
            bufs.d_attn_out,
            batch_size as i32,
            block_size as i32,
            q_h as i32,
            kv_h as i32,
            hd as i32,
            cfg.sliding_window as i32,
            causal_flag,
            attn_scale,
            attn_out_scale,
            refs.stream.raw(),
        )?;

        dflash2_linear_auto(
            refs,
            num_sms,
            decode_w8a8,
            humming_locks,
            t_draft,
            h,
            q_dim,
            bufs.d_attn_out as *const c_void,
            bufs.d_act_q,
            bufs.d_act_s,
            &layer.o_proj,
            bufs.d_o_local,
        )?;
        dflash2_p2p_allreduce_fp16(
            refs,
            bufs.d_o_local as *const c_void,
            bufs.d_o_reduced,
            t_draft,
            h,
        )?;

        refs.aot.dflash2_dynamic_grouped_conv_scaled_fp16(
            bufs.d_o_reduced as *const c_void,
            layer.attn_conv.base_finish.as_ptr(),
            d_delta_fin_ptr,
            std::ptr::null(),
            bufs.d_h_f32,
            t_draft as i32,
            block_size as i32,
            h as i32,
            taps as i32,
            group_size as i32,
            conv_both_dim as i32,
            1, // FP32 output for SM75 range-preserving residual transport
            1.0,
            1.0,
            refs.stream.raw(),
        )?;

        // --- Post-attention residual RMSNorm ---
        dflash2_residual_rmsnorm(
            refs,
            use_sm75_transport,
            bufs.d_h_f32 as *const c_void,
            bufs.d_res_f32 as *const f32,
            layer.post_attention_layernorm.as_ptr(),
            bufs.d_h_f16,
            bufs.d_res_f32,
            t_draft as i64,
            h as i32,
            eps,
            1,
            res_gain,
        )?;

        // --- MLP sublayer ---
        dflash2_linear_auto(
            refs,
            num_sms,
            decode_w8a8,
            humming_locks,
            t_draft,
            conv_both_dim,
            h,
            bufs.d_h_f16 as *const c_void,
            bufs.d_act_q,
            bufs.d_act_s,
            &layer.mlp_conv.proj_both,
            bufs.d_delta_both,
        )?;
        refs.aot.dflash2_dynamic_grouped_conv_scaled_fp16(
            bufs.d_h_f16 as *const c_void,
            layer.mlp_conv.base_prepare.as_ptr(),
            bufs.d_delta_both as *const c_void,
            std::ptr::null(),
            bufs.d_conv_in,
            t_draft as i32,
            block_size as i32,
            h as i32,
            taps as i32,
            group_size as i32,
            conv_both_dim as i32,
            0,
            1.0,
            mlp_prep_scale,
            refs.stream.raw(),
        )?;

        dflash2_linear_auto(
            refs,
            num_sms,
            decode_w8a8,
            humming_locks,
            t_draft,
            2 * inter_local,
            h,
            bufs.d_conv_in as *const c_void,
            bufs.d_act_q,
            bufs.d_act_s,
            &layer.gate_up_proj,
            bufs.d_gu,
        )?;

        if use_sm75_transport {
            refs.aot.dflash2_mlp_encode_bf16_fp16(
                bufs.d_gu as *const c_void,
                bufs.d_act,
                bufs.d_scales_local,
                t_draft as i64,
                inter_local as i32,
                DFLASH2_SM75_ACTIVATION_GAIN,
                DFLASH2_SM75_HALF_PAYLOAD_LIMIT,
                layer.down_proj_l2_bound,
                mlp_accum_limit,
                refs.stream.raw(),
            )?;

            let d_shared_scales_ptr: *const f32 = if refs.world_size > 1 {
                dflash2_p2p_allgather_f32_scales(
                    refs,
                    bufs.d_scales_local as *const f32,
                    bufs.d_scales_gathered,
                    bufs.d_o_reduced as *mut f32,
                    t_draft,
                )?;
                refs.aot.dflash2_mlp_sync_scales_fp16(
                    bufs.d_act,
                    bufs.d_scales_local as *const f32,
                    bufs.d_scales_gathered as *const f32,
                    bufs.d_scales_shared,
                    t_draft as i64,
                    inter_local as i32,
                    refs.world_size as i32,
                    refs.stream.raw(),
                )?;
                bufs.d_scales_shared as *const f32
            } else {
                bufs.d_scales_local as *const f32
            };

            dflash2_linear_auto(
                refs,
                num_sms,
                decode_w8a8,
                humming_locks,
                t_draft,
                h,
                inter_local,
                bufs.d_act as *const c_void,
                bufs.d_act_q,
                bufs.d_act_s,
                &layer.down_proj,
                bufs.d_o_local,
            )?;
            dflash2_p2p_allreduce_fp16(
                refs,
                bufs.d_o_local as *const c_void,
                bufs.d_o_reduced,
                t_draft,
                h,
            )?;
            refs.aot.dflash2_dynamic_grouped_conv_scaled_fp16(
                bufs.d_o_reduced as *const c_void,
                layer.mlp_conv.base_finish.as_ptr(),
                d_delta_fin_ptr,
                d_shared_scales_ptr,
                bufs.d_h_f32,
                t_draft as i32,
                block_size as i32,
                h as i32,
                taps as i32,
                group_size as i32,
                conv_both_dim as i32,
                1,
                mlp_finish_in_scale,
                1.0,
                refs.stream.raw(),
            )?;
        } else {
            if let (true, DenseLinearWeight::Int8W8A8(flat)) = (
                (t_draft > 8
                    || decode_w8a8
                    || ((2..=8).contains(&t_draft) && refs.aot.has_transposed_tc_gemm()))
                    && (inter_local % INT8_GROUP_SIZE) == 0,
                &layer.down_proj,
            ) {
                refs.aot.silu_mul_to_int8_g128(
                    bufs.d_gu as *const c_void,
                    bufs.d_act_q,
                    bufs.d_act_s,
                    t_draft as i32,
                    inter_local as i32,
                    refs.stream.raw(),
                )?;
                dispatch_w8a8_int8_weight(
                    refs.aot,
                    refs.stream,
                    num_sms,
                    humming_locks,
                    t_draft,
                    h,
                    inter_local,
                    bufs.d_act_q as *const i8,
                    bufs.d_act_s as *const f32,
                    flat,
                    bufs.d_o_local,
                )?;
            } else {
                refs.aot.silu_and_mul_fp16(
                    bufs.d_gu as *const c_void,
                    bufs.d_act,
                    t_draft as i64,
                    inter_local as i32,
                    refs.stream.raw(),
                )?;
                dflash2_linear_auto(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    t_draft,
                    h,
                    inter_local,
                    bufs.d_act as *const c_void,
                    bufs.d_act_q,
                    bufs.d_act_s,
                    &layer.down_proj,
                    bufs.d_o_local,
                )?;
            }
            dflash2_p2p_allreduce_fp16(
                refs,
                bufs.d_o_local as *const c_void,
                bufs.d_o_reduced,
                t_draft,
                h,
            )?;
            refs.aot.dflash2_dynamic_grouped_conv_scaled_fp16(
                bufs.d_o_reduced as *const c_void,
                layer.mlp_conv.base_finish.as_ptr(),
                d_delta_fin_ptr,
                std::ptr::null(),
                bufs.d_h_f32,
                t_draft as i32,
                block_size as i32,
                h as i32,
                taps as i32,
                group_size as i32,
                conv_both_dim as i32,
                1,
                1.0,
                1.0,
                refs.stream.raw(),
            )?;
        }
    }

    // 3. Final Norm (`d_h_f16` holds final normalized block hidden states `[T_draft, H]`).
    dflash2_residual_rmsnorm(
        refs,
        use_sm75_transport,
        bufs.d_h_f32 as *const c_void,
        bufs.d_res_f32 as *const f32,
        final_norm.as_ptr(),
        bufs.d_h_f16,
        bufs.d_res_f32,
        t_draft as i64,
        h as i32,
        eps,
        1,
        res_gain,
    )?;

    // 4. Extract the `K = num_spec_tokens` mask rows (`1..=K` per seq).
    let d_mask_h_ptr: *const c_void = if batch_size == 1 {
        (bufs.d_h_f16 as *const u8).add(h * 2) as *const c_void
    } else {
        let seq_mask_bytes = k_steps * h * 2;
        for b in 0..batch_size {
            let src =
                (bufs.d_h_f16 as *const u8).add((b * block_size + 1) * h * 2) as *const c_void;
            let dst = (bufs.d_mask as *mut u8).add(b * seq_mask_bytes) as *mut c_void;
            refs.runtime
                .memcpy_d2d_async(dst, src, seq_mask_bytes, refs.stream)?;
        }
        bufs.d_mask as *const c_void
    };

    // 5. Project selector hidden `[M_mask, rank_local]` on GPU — ALWAYS FP16 (Upgrade 5 hard lock).
    gemm_f16_nt(
        refs,
        m_mask,
        selector.rank_local,
        h,
        d_mask_h_ptr,
        selector.hidden_projection.as_ptr(),
        bufs.d_h_sel,
    )?;

    // Only quantize `d_mask_h_ptr` if `lm_head_tp` explicitly uses `Int8Group128` AND (`m_mask > 8 || decode_w8a8`).
    let lm_head_is_w8a8 =
        shared_lm_head.is_some_and(|lm| lm.mode == LmHeadQuantMode::Int8Group128);
    let use_lm_w8a8 = lm_head_is_w8a8 && (m_mask > 8 || decode_w8a8) && (h % INT8_GROUP_SIZE) == 0;
    if use_lm_w8a8 {
        refs.aot.quantize_dynamic_group128_fp16_to_int8(
            d_mask_h_ptr,
            bufs.d_act_q,
            bufs.d_act_s,
            m_mask as i32,
            h as i32,
            refs.stream.raw(),
        )?;
    }

    // 6. Shared `lm_head_tp` (`W8A16` default, optional `W8A8` or `Fp16`) + GPU `topk_vocab_fp16`.
    let lm_chunk = m_mask.min(DFLASH2_LM_HEAD_CHUNK_ROWS).max(1);
    let h_groups = h / INT8_GROUP_SIZE;
    let mut row_off = 0usize;
    while row_off < m_mask {
        let cr = (m_mask - row_off).min(lm_chunk);
        let h_chunk_ptr = (d_mask_h_ptr as *const u8).add(row_off * h * 2) as *const c_void;
        let out_off = row_off * eff_top_k;
        if let Some(lm) = shared_lm_head {
            match lm.mode {
                LmHeadQuantMode::W8A16 => {
                    refs.aot.int8_gemv_w8a16_group128(
                        h_chunk_ptr,
                        lm.weight.qweight_flat.as_ptr() as *const i8,
                        lm.weight.w_scale.as_ptr() as *const f32,
                        bufs.d_lm_logits,
                        cr as i32,
                        vocab_local as i32,
                        h as i32,
                        i32::from(lm.weight.bs_is_humming_layout),
                        refs.stream.raw(),
                    )?;
                }
                LmHeadQuantMode::Int8Group128 => {
                    if use_lm_w8a8 {
                        let q_chunk = bufs.d_act_q.add(row_off * h) as *const i8;
                        let s_chunk = bufs.d_act_s.add(row_off * h_groups) as *const f32;
                        dispatch_w8a8_int8_weight(
                            refs.aot,
                            refs.stream,
                            num_sms,
                            humming_locks,
                            cr,
                            vocab_local,
                            h,
                            q_chunk,
                            s_chunk,
                            &lm.weight,
                            bufs.d_lm_logits,
                        )?;
                    } else {
                        refs.aot.int8_gemv_w8a16_group128(
                            h_chunk_ptr,
                            lm.weight.qweight_flat.as_ptr() as *const i8,
                            lm.weight.w_scale.as_ptr() as *const f32,
                            bufs.d_lm_logits,
                            cr as i32,
                            vocab_local as i32,
                            h as i32,
                            i32::from(lm.weight.bs_is_humming_layout),
                            refs.stream.raw(),
                        )?;
                    }
                }
                LmHeadQuantMode::Fp16 => {
                    gemm_f16_nt(
                        refs,
                        cr,
                        vocab_local,
                        h,
                        h_chunk_ptr,
                        refs.lm_head_tp,
                        bufs.d_lm_logits,
                    )?;
                }
            }
        } else {
            gemm_f16_nt(
                refs,
                cr,
                vocab_local,
                h,
                h_chunk_ptr,
                refs.lm_head_tp,
                bufs.d_lm_logits,
            )?;
        }
        refs.aot.topk_vocab_fp16(
            bufs.d_lm_logits as *const c_void,
            bufs.d_topk_ids.add(out_off),
            bufs.d_topk_vals.add(out_off),
            cr as i32,
            vocab_local as i32,
            refs.vocab_start as i32,
            eff_top_k as i32,
            refs.stream.raw(),
        )?;
        row_off += cr;
    }

    Ok(())
}

/// W3-B active `sm75_aot.h §11s` `sm75_p2p_spec_selector_graph`:
/// Executes in-graph P2P AllGather(top16) + AllReduce(edges) + GPU greedy/Viterbi selection,
/// eliminating Sync #1, both CPU TP barriers, and host-side edge D2H in `finish_topk_and_all_edges`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn try_p2p_spec_selector_graph_w3b(
    refs: &SpecRuntimeRefs<'_>,
    cfg: &DFlash2DraftConfig,
    selector: &DFlash2CandidateSelectorWeights,
    staging: &mut DFlash2PinnedStaging,
    dma_guard: &mut StreamSyncOnDrop<'_>,
    bonus_tokens: &[u32],
    batch_size: usize,
    k_steps: usize,
    top_k: usize,
    eff_top_k: usize,
    off_topk_vals_elems: usize,
    d_h_sel: *const c_void,
    d_topk_packed: *const c_void,
    d_edge_in: *mut c_void,
    d_edge_out: *mut c_void,
) -> Result<Option<Vec<Vec<u32>>>> {
    let ws = refs.world_size.max(1) as usize;
    if refs.runtime.backend() != CudaBackend::RealCuda
        || !refs.aot.has_p2p_spec_selector_graph()
        || batch_size == 0
        || k_steps == 0
        || k_steps > 16
        || top_k == 0
        || top_k > 16
        || eff_top_k == 0
        || eff_top_k > 16
        || ws > 8
    {
        return Ok(None);
    }

    let m_mask = batch_size * k_steps;
    let rows_per_seq = 1 + k_steps.saturating_sub(1) * top_k;
    let total_edges = batch_size * rows_per_seq * top_k;
    let (peer_buf_ptrs, peer_flag_ptrs, local_staging, local_flags, epoch_ptr) = if ws > 1 {
        let Some(p2p) = refs.p2p_buffers else {
            return Ok(None);
        };
        let need_u64_fp16 = ((m_mask * eff_top_k + 1) & !1) * 4;
        let need_f32_fp16 = ((total_edges + 3) & !3) * 2;
        if !p2p.peers_initialized || p2p.max_elems < need_u64_fp16.max(need_f32_fp16) {
            return Ok(None);
        }
        (
            p2p.peer_buf_ptrs.as_ptr() as *const u64,
            p2p.peer_flag_ptrs.as_ptr() as *const u64,
            p2p.local_staging.raw_mut_ptr(),
            p2p.local_flags.raw_mut_ptr() as *mut u32,
            p2p.epoch.raw_mut_ptr() as *mut u64,
        )
    } else {
        (
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };

    let anchor_bytes = batch_size * 4;
    let draft_out_bytes = m_mask * 4;
    ensure_pinned_bytes(&staging.runtime, &mut staging.edge_in, anchor_bytes)?;
    ensure_pinned_bytes(&staging.runtime, &mut staging.edge_out, draft_out_bytes)?;
    {
        let h_anchors: &mut [i32] =
            bytemuck::cast_slice_mut(&mut staging.edge_in.as_mut_slice()[..anchor_bytes]);
        for b in 0..batch_size {
            h_anchors[b] = bonus_tokens[b] as i32;
        }
    }

    let off_cands_i32 = align4(batch_size);
    let off_drafts_i32 = off_cands_i32 + align4(m_mask * top_k);
    let path_mode: i32 = if std::env::var("SM75_DFLASH2_VITERBI").as_deref() == Ok("1") {
        1
    } else {
        0
    };
    let logit_softcap = cfg.final_logit_softcapping.unwrap_or(0.0f32);

    unsafe {
        dma_guard.arm();
        refs.runtime.memcpy_h2d_async(
            d_edge_in,
            &staging.edge_in.as_slice()[..anchor_bytes],
            refs.stream,
        )?;
        let d_anchor_ids = d_edge_in as *const i32;
        let d_out_cand_ids = (d_edge_in as *mut i32).add(off_cands_i32);
        let d_out_draft_tokens = (d_edge_in as *mut i32).add(off_drafts_i32);
        let d_local_topk_ids = d_topk_packed as *const i32;
        let d_local_topk_vals = (d_topk_packed as *const f32).add(off_topk_vals_elems);

        match refs.aot.p2p_spec_selector_graph(
            d_anchor_ids,
            d_local_topk_ids,
            d_local_topk_vals,
            d_h_sel,
            selector.predecessor_codebook.as_ptr(),
            selector.successor_codebook.as_ptr(),
            d_out_draft_tokens,
            d_out_cand_ids,
            d_edge_out as *mut f32,
            peer_buf_ptrs,
            peer_flag_ptrs,
            local_staging,
            local_flags,
            epoch_ptr,
            batch_size as i32,
            k_steps as i32,
            top_k as i32,
            eff_top_k as i32,
            selector.rank_local as i32,
            selector.codebook_vocab as i32,
            cfg.output_multiplier,
            logit_softcap,
            path_mode,
            ws as i32,
            refs.rank as i32,
            refs.stream.raw(),
        ) {
            Ok(()) => {}
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {
                refs.stream.synchronize()?;
                dma_guard.disarm();
                return Ok(None);
            }
            Err(err) => return Err(err),
        }

        refs.runtime.memcpy_d2h_async(
            &mut staging.edge_out.as_mut_slice()[..draft_out_bytes],
            d_out_draft_tokens as *const c_void,
            refs.stream,
        )?;
    }
    refs.stream.synchronize()?;
    dma_guard.disarm();

    let h_drafts: &[i32] =
        bytemuck::cast_slice(&staging.edge_out.as_slice()[..draft_out_bytes]);
    let mut chosen: Vec<Vec<u32>> = vec![vec![0u32; k_steps]; batch_size];
    for b in 0..batch_size {
        for step in 0..k_steps {
            chosen[b][step] = h_drafts[b * k_steps + step].max(0) as u32;
        }
    }
    Ok(Some(chosen))
}

/// Complete post-draft Top-K D2H (Sync #1), global Top-K merge, 1-launch batched all-edges
/// (Sync #2), TP partial-score sum, and CPU greedy Markov walk (or single-point W3-B in-graph
/// `sm75_p2p_spec_selector_graph` fast path when registered in `§11s`).
#[allow(clippy::too_many_arguments)]
fn finish_topk_and_all_edges(
    refs: &SpecRuntimeRefs<'_>,
    cfg: &DFlash2DraftConfig,
    selector: &DFlash2CandidateSelectorWeights,
    staging: &mut DFlash2PinnedStaging,
    dma_guard: &mut StreamSyncOnDrop<'_>,
    bonus_tokens: &[u32],
    batch_size: usize,
    k_steps: usize,
    top_k: usize,
    eff_top_k: usize,
    off_topk_vals_elems: usize,
    total_topk_packed_elems: usize,
    d_h_sel: *const c_void,
    d_topk_packed: *const c_void,
    d_edge_in: *mut c_void,
    d_edge_out: *mut c_void,
) -> Result<Vec<Vec<u32>>> {
    if let Some(in_graph_chosen) = try_p2p_spec_selector_graph_w3b(
        refs,
        cfg,
        selector,
        staging,
        dma_guard,
        bonus_tokens,
        batch_size,
        k_steps,
        top_k,
        eff_top_k,
        off_topk_vals_elems,
        d_h_sel,
        d_topk_packed,
        d_edge_in,
        d_edge_out,
    )? {
        return Ok(in_graph_chosen);
    }
    let m_mask = batch_size * k_steps;
    let topk_elems = m_mask * eff_top_k;
    let total_topk_packed_bytes = total_topk_packed_elems * 4;

    ensure_pinned_bytes(
        &staging.runtime,
        &mut staging.topk_packed,
        total_topk_packed_bytes,
    )?;
    unsafe {
        dma_guard.arm();
        refs.runtime.memcpy_d2h_async(
            &mut staging.topk_packed.as_mut_slice()[..total_topk_packed_bytes],
            d_topk_packed,
            refs.stream,
        )?;
    }
    // Sync #1 of 2: wait for global Top-K candidates (and any prior ctx_meta/draft_meta H2D).
    refs.stream.synchronize()?;
    dma_guard.disarm();

    let packed_bytes = &staging.topk_packed.as_slice()[..total_topk_packed_bytes];
    let local_ids_i32: &[i32] = bytemuck::cast_slice(&packed_bytes[..topk_elems * 4]);
    let local_vals: &[f32] =
        bytemuck::cast_slice(&packed_bytes[off_topk_vals_elems * 4..total_topk_packed_bytes]);
    let local_ids_u32: Vec<u32> = local_ids_i32.iter().map(|&id| id.max(0) as u32).collect();
    let (cand_ids_u32, mut unary_logits) = refs.tp_sync.merge_vocab_topk_batch(
        refs.rank,
        &local_ids_u32,
        local_vals,
        m_mask,
        top_k,
    );

    // Apply `output_multiplier` and optional `final_logit_softcapping` matching `qwen3_dflash2.py`.
    let out_mult = cfg.output_multiplier;
    for v in &mut unary_logits {
        let mut s = *v * out_mult;
        if let Some(cap) = cfg.final_logit_softcapping {
            s = (s / cap).tanh() * cap;
        }
        *v = s;
    }

    // 1-Launch Batched All-Edges Kernel + 1 Pinned D2H + Sync #2 + Fast CPU Greedy Walk.
    let rows_per_seq = 1 + (k_steps - 1) * top_k;
    let total_edge_elems = batch_size * rows_per_seq * top_k;
    let total_edge_bytes = total_edge_elems * 4;
    let off_cands_i32 = align4(batch_size);
    let total_edge_in_i32 = off_cands_i32 + m_mask * top_k;
    let total_edge_in_bytes = total_edge_in_i32 * 4;

    ensure_pinned_bytes(&staging.runtime, &mut staging.edge_in, total_edge_in_bytes)?;
    ensure_pinned_bytes(&staging.runtime, &mut staging.edge_out, total_edge_bytes)?;
    {
        let edge_in_i32: &mut [i32] =
            bytemuck::cast_slice_mut(&mut staging.edge_in.as_mut_slice()[..total_edge_in_bytes]);
        for b in 0..batch_size {
            edge_in_i32[b] = bonus_tokens[b] as i32;
        }
        for (i, &cid) in cand_ids_u32.iter().take(m_mask * top_k).enumerate() {
            edge_in_i32[off_cands_i32 + i] = cid as i32;
        }
    }

    unsafe {
        dma_guard.arm();
        refs.runtime.memcpy_h2d_async(
            d_edge_in,
            &staging.edge_in.as_slice()[..total_edge_in_bytes],
            refs.stream,
        )?;
        let d_anchor_ptr = d_edge_in as *const i32;
        let d_cands_ptr = d_anchor_ptr.add(off_cands_i32);
        refs.aot.dflash2_all_edges_partial_f32(
            d_anchor_ptr,
            d_cands_ptr,
            d_h_sel,
            selector.predecessor_codebook.as_ptr(),
            selector.successor_codebook.as_ptr(),
            d_edge_out as *mut f32,
            batch_size as i32,
            k_steps as i32,
            top_k as i32,
            selector.rank_local as i32,
            selector.codebook_vocab as i32,
            refs.stream.raw(),
        )?;
        refs.runtime.memcpy_d2h_async(
            &mut staging.edge_out.as_mut_slice()[..total_edge_bytes],
            d_edge_out as *const c_void,
            refs.stream,
        )?;
    }
    // Sync #2 of 2: wait for all K steps' transition edge partial scores.
    refs.stream.synchronize()?;
    dma_guard.disarm();

    let local_edges: &[f32] =
        bytemuck::cast_slice(&staging.edge_out.as_slice()[..total_edge_bytes]);
    let edge_global = refs.tp_sync.sum_f32_slice(refs.rank, local_edges);

    let mut chosen: Vec<Vec<u32>> = vec![vec![0u32; k_steps]; batch_size];
    for b in 0..batch_size {
        let mut prev_c = 0usize;
        for step in 0..k_steps {
            let u_base = (b * k_steps + step) * top_k;
            let row_in_seq = if step == 0 {
                0
            } else {
                1 + (step - 1) * top_k + prev_c
            };
            let e_base = (b * rows_per_seq + row_in_seq) * top_k;
            let mut best_c = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for c in 0..top_k {
                let score = unary_logits[u_base + c] + edge_global[e_base + c];
                if !score.is_nan() && score > best_score {
                    best_score = score;
                    best_c = c;
                }
            }
            chosen[b][step] = cand_ids_u32[u_base + best_c];
            prev_c = best_c;
        }
    }
    Ok(chosen)
}

/// Real GPU worker-colocated `Qwen4-35B-A3B-DFlash2` speculative drafter.
pub struct Qwen4DFlash2GpuDrafter {
    runtime: Arc<CudaRuntime>,
    cfg: DFlash2DraftConfig,
    num_spec_tokens: usize,
    fc_in_dim: usize,
    q_heads_local: usize,
    kv_heads_local: usize,
    inter_local: usize,
    rotary_dim: i32,
    max_seq_slots: usize,
    use_sm75_transport: bool,
    graph_enabled: bool,
    mlp_accum_limit: f32,
    dense_quant: DenseQuantMode,
    lm_head_quant: LmHeadQuantMode,
    decode_w8a8: bool,
    num_sms: u32,
    need_w8a8_scratch: bool,
    quant_summary: Int8QuantSummary,
    // Per-key thread-local CUDA Graph slots (declared BEFORE GPU weights/KV rings so every
    // `cudaGraphExec_t` is destroyed before any referenced `DeviceBuffer` is freed).
    ctx_graph_slots: BTreeMap<usize, DFlash2CtxGraphSlot>,
    draft_graph_slots: BTreeMap<usize, DFlash2DraftGraphSlot>,
    // Static Humming Stream-K locks (256 KiB zeroed when W8A8 active) + 3-way QKV gather table
    humming_locks: DeviceBuffer,
    qkv_split_tbl: FusedSplit3Table,
    // GPU weights
    fc_weight: DenseLinearWeight,         // FP16 or INT8 Group128 [H, fc_in_dim] (replicated)
    hidden_norm: DeviceBuffer,            // FP16 [H]
    final_norm: DeviceBuffer,             // FP16 [H]
    mask_embedding: Option<DeviceBuffer>, // optional FP16 [H]
    layers: Vec<DFlash2LayerWeights>,
    selector: DFlash2CandidateSelectorWeights,
    shared_lm_head_int8: Option<SharedLmHeadInt8>,
    // 5-layer SWA Context KV Ring Pool
    kv_rings: Vec<DFlash2KvRingLayer>,
    ctx_lens: Vec<u32>,
    // Persistent page-locked staging buffers + async `ctx_kv_graph` overlap tracking
    staging: DFlash2PinnedStaging,
    ctx_meta_ev: CudaEvent,
    ctx_meta_in_flight: bool,
    pending_async_ctx: Vec<(u32, u32, usize)>, // (seq_slot, base_pos, covered_rows)
    weights_vram_bytes: u64,
}

impl std::fmt::Debug for Qwen4DFlash2GpuDrafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ctx_replays: u64 = self
            .ctx_graph_slots
            .values()
            .map(|s| s.graph.try_lock().map(|g| g.total_replays()).unwrap_or(0))
            .sum();
        let draft_replays: u64 = self
            .draft_graph_slots
            .values()
            .map(|s| s.graph.try_lock().map(|g| g.total_replays()).unwrap_or(0))
            .sum();
        f.debug_struct("Qwen4DFlash2GpuDrafter")
            .field("hidden_size", &self.cfg.hidden_size)
            .field("num_layers", &self.layers.len())
            .field("block_size", &self.cfg.block_size)
            .field("num_spec_tokens", &self.num_spec_tokens)
            .field("is_causal", &self.cfg.is_causal)
            .field("is_neox_style", &self.cfg.is_neox_style)
            .field("attention_value_scale", &self.cfg.attention_value_scale)
            .field("use_sm75_transport", &self.use_sm75_transport)
            .field("dense_quant", &self.dense_quant)
            .field("lm_head_quant", &self.lm_head_quant)
            .field("decode_w8a8", &self.decode_w8a8)
            .field("shared_lm_head_int8", &self.shared_lm_head_int8.is_some())
            .field("quantized_tensors", &self.quant_summary.quantized_tensors)
            .field("graph_enabled", &self.graph_enabled)
            .field("ctx_graph_replays", &ctx_replays)
            .field("draft_graph_replays", &draft_replays)
            .field("q_heads_local", &self.q_heads_local)
            .field("kv_heads_local", &self.kv_heads_local)
            .field("selector_rank_local", &self.selector.rank_local)
            .field("sliding_window", &self.cfg.sliding_window)
            .field("max_seq_slots", &self.max_seq_slots)
            .field("weights_vram_mib", &(self.weights_vram_bytes / (1024 * 1024)))
            .finish()
    }
}

#[allow(clippy::too_many_arguments)]
fn load_conv_weights(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    hidden_size: usize,
    taps: usize,
    num_groups: usize,
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
) -> Result<DFlash2ConvWeights> {
    let base_name = resolve_required(
        inspector,
        &[
            format!("{prefix}.base_kernel"),
            format!("{prefix}.base_kernel.weight"),
        ],
        &format!("{prefix}.base_kernel"),
    )?;
    let (base_raw, base_meta) = inspector.read_tensor_bytes(&base_name)?;
    let expected_side_elems = taps * hidden_size;
    let total_elems: usize = base_meta.shape.iter().product();
    if total_elems != 2 * expected_side_elems {
        return Err(Sm75Error::Loader(format!(
            "DFlash2 '{base_name}' expected {} elements ([2, {taps}, {hidden_size}]), got shape {:?}",
            2 * expected_side_elems,
            base_meta.shape
        )));
    }
    let all_base_f16 = decode_raw_slice_f16(base_raw, base_meta.dtype, total_elems, &base_name)?;
    let base_prepare = upload_f16(runtime, &all_base_f16[..expected_side_elems])?;
    let base_finish = upload_f16(runtime, &all_base_f16[expected_side_elems..])?;

    // Keep `kernel_projection.weight [2 * taps * num_groups, hidden_size]` fused so prepare+finish
    // deltas execute in 1 single GEMM (consumed via `delta_row_stride = 2 * taps * num_groups`).
    let proj_name = resolve_required(
        inspector,
        &[
            format!("{prefix}.kernel_projection.weight"),
            format!("{prefix}.kernel_projection"),
        ],
        &format!("{prefix}.kernel_projection"),
    )?;
    let proj_total_rows = 2 * taps * num_groups;
    let (proj_host, _, _) = decode_rows_host(inspector, &proj_name, &[(0, proj_total_rows)])?;
    let proj_both = quantize_and_upload_dense_weight(
        runtime,
        &proj_name,
        proj_host,
        proj_total_rows,
        hidden_size,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?;

    Ok(DFlash2ConvWeights {
        base_prepare,
        base_finish,
        proj_both,
    })
}

/// Load DFlash2 per-layer `q_proj` / `k_proj` / `v_proj`:
/// - `--dense-quant fp16`: keeps exact `Split` FP16 weights with zero duplicate VRAM;
/// - `--dense-quant int8-group128` / `w8a16`: fuses into single-copy `qkv_proj [q_rows + 2*kv_rows, H]`
///   (draft attention) and `kv_proj [2*kv_rows, H]` (context KV append) when aligned & passing SQNR,
///   cleanly falling back to `Split` FP16 on SQNR failure with exact FP16 VRAM parity.
#[allow(clippy::too_many_arguments)]
fn load_dflash2_qkv_weights(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    lp: &str,
    r: usize,
    q_rows: usize,
    kv_rank: usize,
    kv_rows: usize,
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
) -> Result<DFlash2QkvWeights> {
    let q_name = format!("{lp}self_attn.q_proj.weight");
    let k_name = format!("{lp}self_attn.k_proj.weight");
    let v_name = format!("{lp}self_attn.v_proj.weight");
    let q_range = [(r * q_rows, (r + 1) * q_rows)];
    let kv_range = [(kv_rank * kv_rows, (kv_rank + 1) * kv_rows)];

    if dense_quant == DenseQuantMode::Fp16 {
        let (q_f16, _, _) = decode_rows_f16(inspector, &q_name, &q_range)?;
        let (k_f16, _, _) = decode_rows_f16(inspector, &k_name, &kv_range)?;
        let (v_f16, _, _) = decode_rows_f16(inspector, &v_name, &kv_range)?;
        return Ok(DFlash2QkvWeights::Split {
            q_proj: DenseLinearWeight::Fp16(upload_f16(runtime, &q_f16)?),
            k_proj: DenseLinearWeight::Fp16(upload_f16(runtime, &k_f16)?),
            v_proj: DenseLinearWeight::Fp16(upload_f16(runtime, &v_f16)?),
        });
    }

    let (q_host, q_n, q_k) = decode_rows_host(inspector, &q_name, &q_range)?;
    let (k_host, k_n, k_k) = decode_rows_host(inspector, &k_name, &kv_range)?;
    let (v_host, v_n, v_k) = decode_rows_host(inspector, &v_name, &kv_range)?;
    let kv_n = k_n + v_n;
    let qkv_n = q_n + kv_n;
    let qkv_name = format!("{lp}self_attn.qkv_proj.weight");
    let kv_name = format!("{lp}self_attn.kv_proj.weight");
    let can_fuse = q_k == k_k
        && k_k == v_k
        && !should_never_quantize_tensor(&qkv_name, qkv_n, q_k)
        && !should_never_quantize_tensor(&kv_name, kv_n, k_k);

    if can_fuse {
        let kv_host = SlicedWeightHost::concat(k_host, v_host);
        let kv_qw = kv_host.quantize_int8_g128(kv_n, k_k, true, int8_sqnr_min_db)?;
        let qkv_host = SlicedWeightHost::concat(q_host, kv_host);
        let qkv_qw = qkv_host.quantize_int8_g128(qkv_n, q_k, true, int8_sqnr_min_db)?;

        if qkv_qw.passed_sqnr && kv_qw.passed_sqnr {
            let is_w8a16 = dense_quant == DenseQuantMode::W8A16;
            let fp16_baseline = qkv_n * q_k * 2;
            let qkv_bytes = qkv_qw.qweight_flat.len() + qkv_qw.w_scale.len() * 4;
            let kv_bytes = kv_qw.qweight_flat.len() + kv_qw.w_scale.len() * 4;
            let net_saved = fp16_baseline.saturating_sub(qkv_bytes + kv_bytes) as u64;
            quant_summary.record_quantized(is_w8a16, qkv_qw.sqnr_db, net_saved);
            quant_summary.record_quantized(is_w8a16, kv_qw.sqnr_db, 0);

            let qkv_flat = Arc::new(Int8FlatWeight {
                qweight_flat: upload_bytes(
                    runtime,
                    bytemuck::cast_slice::<i8, u8>(&qkv_qw.qweight_flat),
                )?,
                w_scale: upload_f32(runtime, &qkv_qw.w_scale)?,
                n: qkv_qw.n,
                k: qkv_qw.k,
                bs_is_humming_layout: qkv_qw.bs_is_humming_layout,
                humming_supported: AtomicBool::new(has_humming_int8 && qkv_qw.bs_is_humming_layout),
                humming_sk_supported: AtomicBool::new(
                    has_humming_int8
                        && qkv_qw.bs_is_humming_layout
                        && humming_int8_prefers_stream_k(qkv_qw.n, qkv_qw.k),
                ),
                cublaslt_per_ch: None,
            });
            let kv_flat = Arc::new(Int8FlatWeight {
                qweight_flat: upload_bytes(
                    runtime,
                    bytemuck::cast_slice::<i8, u8>(&kv_qw.qweight_flat),
                )?,
                w_scale: upload_f32(runtime, &kv_qw.w_scale)?,
                n: kv_qw.n,
                k: kv_qw.k,
                bs_is_humming_layout: kv_qw.bs_is_humming_layout,
                humming_supported: AtomicBool::new(has_humming_int8 && kv_qw.bs_is_humming_layout),
                humming_sk_supported: AtomicBool::new(
                    has_humming_int8
                        && kv_qw.bs_is_humming_layout
                        && humming_int8_prefers_stream_k(kv_qw.n, kv_qw.k),
                ),
                cublaslt_per_ch: None,
            });
            let (qkv_proj, kv_proj) = if is_w8a16 {
                (
                    DenseLinearWeight::Int8W8A16(qkv_flat),
                    DenseLinearWeight::Int8W8A16(kv_flat),
                )
            } else {
                (
                    DenseLinearWeight::Int8W8A8(qkv_flat),
                    DenseLinearWeight::Int8W8A8(kv_flat),
                )
            };
            return Ok(DFlash2QkvWeights::FusedInt8 { qkv_proj, kv_proj });
        }

        // SQNR below threshold -> record fallback and slice back into zero-redundancy FP16 Split.
        quant_summary.record_fallback();
        quant_summary.record_fallback();
        if rank == 0 {
            tracing::warn!(
                rank,
                layer_prefix = lp,
                qkv_sqnr_db = format_args!("{:.2}", qkv_qw.sqnr_db),
                kv_sqnr_db = format_args!("{:.2}", kv_qw.sqnr_db),
                min_sqnr_db = format_args!("{:.2}", int8_sqnr_min_db),
                "DFlash2 fused qkv/kv INT8 SQNR below threshold; auto-falling back to FP16 Split"
            );
        }
        let all_f16 = qkv_host.into_f16_vec();
        let q_elems = q_n * q_k;
        let k_elems = k_n * k_k;
        return Ok(DFlash2QkvWeights::Split {
            q_proj: DenseLinearWeight::Fp16(upload_f16(runtime, &all_f16[..q_elems])?),
            k_proj: DenseLinearWeight::Fp16(upload_f16(
                runtime,
                &all_f16[q_elems..q_elems + k_elems],
            )?),
            v_proj: DenseLinearWeight::Fp16(upload_f16(runtime, &all_f16[q_elems + k_elems..])?),
        });
    }

    let q_proj = quantize_and_upload_dense_weight(
        runtime,
        &q_name,
        q_host,
        q_n,
        q_k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?;
    let k_proj = quantize_and_upload_dense_weight(
        runtime,
        &k_name,
        k_host,
        k_n,
        k_k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?;
    let v_proj = quantize_and_upload_dense_weight(
        runtime,
        &v_name,
        v_host,
        v_n,
        v_k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?;
    Ok(DFlash2QkvWeights::Split {
        q_proj,
        k_proj,
        v_proj,
    })
}

impl Qwen4DFlash2GpuDrafter {
    /// Load all real DFlash2 Safetensors weights (legacy FP16 compatibility signature preserved
    /// for `spec_gpu.rs` and existing tests; delegates to [`Self::load_with_quant`]).
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        draft_model_path: &str,
        requested_num_spec_tokens: u32,
        requested_block_size: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
    ) -> Result<Self> {
        Self::load_with_quant(
            draft_model_path,
            requested_num_spec_tokens,
            requested_block_size,
            rank,
            world_size,
            device_id,
            runtime,
            max_num_seqs,
            DenseQuantMode::Fp16,
            LmHeadQuantMode::Fp16,
            DEFAULT_INT8_SQNR_MIN_DB,
            false,
            0,
        )
    }

    /// Load all real DFlash2 Safetensors weights with Wave R1-B SM75 native INT8 `Group128`
    /// online quantization and allocate the 5-layer SWA Context KV Ring Pool on `device_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_quant(
        draft_model_path: &str,
        requested_num_spec_tokens: u32,
        requested_block_size: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
        dense_quant: DenseQuantMode,
        lm_head_quant: LmHeadQuantMode,
        int8_sqnr_min_db: f32,
        has_humming_int8: bool,
        num_sms: u32,
    ) -> Result<Self> {
        let trimmed = draft_model_path.trim();
        if trimmed.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "DFlash2 draft_model_path must be non-empty".to_string(),
            ));
        }

        runtime.set_device(device_id)?;
        let path = Path::new(trimmed);
        let mut cfg = DFlash2DraftConfig::load_from_dir(path)?;
        let inspector = RealCheckpointInspector::open(path)?;

        // Auto-detect optional `model.` prefix.
        let prefix = if inspector.has_tensor("fc.weight") {
            ""
        } else if inspector.has_tensor("model.fc.weight") {
            "model."
        } else {
            return Err(Sm75Error::Loader(format!(
                "DFlash2 checkpoint '{}' missing 'fc.weight' or 'model.fc.weight'",
                path.display()
            )));
        };

        let tp = world_size.max(1) as usize;
        let r = rank as usize;
        if r >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2 rank={r} >= world_size={tp}"
            )));
        }

        // Verify actual tensor shapes against config.json.
        let fc_name = format!("{prefix}fc.weight");
        let fc_meta = inspector
            .tensor_meta(&fc_name)
            .ok_or_else(|| Sm75Error::Loader(format!("missing '{fc_name}'")))?;
        if fc_meta.shape.len() != 2 {
            return Err(Sm75Error::Loader(format!(
                "DFlash2 '{fc_name}' expected 2D, got {:?}",
                fc_meta.shape
            )));
        }
        cfg.hidden_size = fc_meta.shape[0];
        let fc_in_dim = fc_meta.shape[1];
        if fc_meta.dtype == SafeDType::BF16 {
            cfg.is_bf16_checkpoint = true;
        }
        let env_sm75_transport = std::env::var("VLLM_DFLASH2_SM75_TRANSPORT")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let use_sm75_transport = env_sm75_transport && cfg.is_bf16_checkpoint;
        let graph_enabled = std::env::var("SM75_DFLASH2_DISABLE_GRAPH")
            .map(|v| v.trim() != "1")
            .unwrap_or(true);
        let mlp_accum_limit = DFLASH2_SM75_HALF_PAYLOAD_LIMIT / (tp as f32);

        if !cfg.is_neox_style {
            tracing::warn!(
                path = %path.display(),
                "DFlash2 config sets is_neox_style=false, but qsa_neox_partial_rope_fp16 applies NeoX-style RoPE; draft acceptance may degrade if checkpoint expects interleaved RoPE"
            );
        }

        if !cfg.target_layer_ids.is_empty() {
            let expected_fc_in = cfg.target_layer_ids.len() * cfg.target_hidden_size;
            if fc_in_dim != expected_fc_in {
                tracing::warn!(
                    fc_in_dim,
                    expected_fc_in,
                    target_layer_ids = ?cfg.target_layer_ids,
                    target_hidden_size = cfg.target_hidden_size,
                    "DFlash2 fc.weight input dim differs from target_layer_ids.len() * target_hidden_size"
                );
            }
            if cfg.hidden_size == 2048
                && fc_in_dim == 5 * 2048
                && cfg.target_layer_ids.as_slice() != [19, 23, 27, 31, 35]
            {
                tracing::warn!(
                    target_layer_ids = ?cfg.target_layer_ids,
                    expected_qwen4_taps = ?[19, 23, 27, 31, 35],
                    "DFlash2 target_layer_ids differs from Qwen4 captured tap layers [19,23,27,31,35]"
                );
            }
        }

        let sel_proj_name = resolve_required(
            &inspector,
            &[
                format!("{prefix}candidate_selector.hidden_projection.weight"),
                "candidate_selector.hidden_projection.weight".to_string(),
            ],
            "candidate_selector.hidden_projection.weight",
        )?;
        if let Some(m) = inspector.tensor_meta(&sel_proj_name) {
            if m.shape.len() == 2 {
                cfg.selector_rank = m.shape[0];
            }
        }

        if cfg.block_size < 2 {
            cfg.block_size = (requested_block_size as usize).max(2);
        }
        let num_spec_tokens = if requested_num_spec_tokens > 0 {
            (requested_num_spec_tokens as usize).min(cfg.block_size - 1)
        } else {
            cfg.block_size - 1
        };

        if cfg.num_attention_heads == 0 || cfg.num_attention_heads % tp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2 num_attention_heads={} not divisible by tp={tp}",
                cfg.num_attention_heads
            )));
        }
        let q_heads_local = cfg.num_attention_heads / tp;

        let (kv_heads_local, kv_rank) = if cfg.num_key_value_heads >= tp {
            if cfg.num_key_value_heads % tp != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "DFlash2 num_key_value_heads={} not divisible by tp={tp}",
                    cfg.num_key_value_heads
                )));
            }
            (cfg.num_key_value_heads / tp, r)
        } else {
            if cfg.num_key_value_heads == 0 || tp % cfg.num_key_value_heads != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "DFlash2 tp={tp} not divisible by num_key_value_heads={}",
                    cfg.num_key_value_heads
                )));
            }
            (1usize, (r * cfg.num_key_value_heads) / tp)
        };

        if cfg.intermediate_size % tp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2 intermediate_size={} not divisible by tp={tp}",
                cfg.intermediate_size
            )));
        }
        let inter_local = cfg.intermediate_size / tp;

        if cfg.selector_rank == 0 || cfg.selector_rank % tp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2 selector_rank={} not divisible by tp={tp}",
                cfg.selector_rank
            )));
        }
        let rank_local = cfg.selector_rank / tp;

        if cfg.conv_group_size == 0 || cfg.hidden_size % cfg.conv_group_size != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2 hidden_size={} not divisible by conv_group_size={}",
                cfg.hidden_size, cfg.conv_group_size
            )));
        }
        let num_groups = cfg.hidden_size / cfg.conv_group_size;

        let mut quant_summary = Int8QuantSummary::default();

        // 1. Top-level weights (`fc`, `hidden_norm`, `norm`, optional `mask_embedding`).
        let (fc_host, fc_n, fc_k) = decode_full_2d_host(&inspector, &fc_name)?;
        let fc_weight = quantize_and_upload_dense_weight(
            runtime,
            &fc_name,
            fc_host,
            fc_n,
            fc_k,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            &mut quant_summary,
        )?;
        let hidden_norm_name = resolve_required(
            &inspector,
            &[
                format!("{prefix}hidden_norm.weight"),
                format!("{prefix}encoder.output_norm_enc.weight"),
            ],
            "hidden_norm.weight",
        )?;
        let (hidden_norm, _) = load_full_f16(&inspector, runtime, &hidden_norm_name)?;
        let final_norm_name = format!("{prefix}norm.weight");
        let (final_norm, _) = load_full_f16(&inspector, runtime, &final_norm_name)?;

        let mask_embedding = inspector
            .resolve_first_present(&[&format!("{prefix}mask_embedding"), "mask_embedding"])
            .map(|n| load_full_f16(&inspector, runtime, &n).map(|(b, _)| b))
            .transpose()?;

        // 2. Per-layer weights (`layers.0..num_hidden_layers`).
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let q_rows = q_heads_local * cfg.head_dim;
        let kv_rows = kv_heads_local * cfg.head_dim;

        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{prefix}layers.{l}.");
            let (input_layernorm, _) =
                load_full_f16(&inspector, runtime, &format!("{lp}input_layernorm.weight"))?;
            let (post_attention_layernorm, _) = load_full_f16(
                &inspector,
                runtime,
                &format!("{lp}post_attention_layernorm.weight"),
            )?;

            let attn_conv = load_conv_weights(
                &inspector,
                runtime,
                &format!("{lp}attention_conv"),
                cfg.hidden_size,
                cfg.conv_kernel_size,
                num_groups,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;
            let mlp_conv = load_conv_weights(
                &inspector,
                runtime,
                &format!("{lp}mlp_conv"),
                cfg.hidden_size,
                cfg.conv_kernel_size,
                num_groups,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;

            let qkv = load_dflash2_qkv_weights(
                &inspector,
                runtime,
                &lp,
                r,
                q_rows,
                kv_rank,
                kv_rows,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;

            let (q_norm, _) =
                load_full_f16(&inspector, runtime, &format!("{lp}self_attn.q_norm.weight"))?;
            let (k_norm, _) =
                load_full_f16(&inspector, runtime, &format!("{lp}self_attn.k_norm.weight"))?;

            let o_name = format!("{lp}self_attn.o_proj.weight");
            let (o_host, o_n, o_k) =
                decode_cols_host(&inspector, &o_name, r * q_rows, (r + 1) * q_rows)?;
            let o_proj = quantize_and_upload_dense_weight(
                runtime,
                &o_name,
                o_host,
                o_n,
                o_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;

            let sink_name = format!("{lp}self_attn.attention_sink_bias");
            let sink_bias = if inspector.has_tensor(&sink_name) {
                let (vals, _) = inspector.read_tensor_as_f32(&sink_name)?;
                let start = r * q_heads_local;
                let end = start + q_heads_local;
                if end > vals.len() {
                    return Err(Sm75Error::Loader(format!(
                        "DFlash2 '{sink_name}' len {} < expected {end}",
                        vals.len()
                    )));
                }
                Some(upload_f32(runtime, &vals[start..end])?)
            } else {
                None
            };

            let gate_name = format!("{lp}mlp.gate_proj.weight");
            let up_name = format!("{lp}mlp.up_proj.weight");
            let fused_gu_name = format!("{lp}mlp.gate_up_proj.weight");
            let gate_up_proj = if inspector.has_tensor(&gate_name) && inspector.has_tensor(&up_name)
            {
                let (gate_host, _, _) = decode_rows_host(
                    &inspector,
                    &gate_name,
                    &[(r * inter_local, (r + 1) * inter_local)],
                )?;
                let (up_host, _, _) = decode_rows_host(
                    &inspector,
                    &up_name,
                    &[(r * inter_local, (r + 1) * inter_local)],
                )?;
                let gu_host = SlicedWeightHost::concat(gate_host, up_host);
                quantize_and_upload_dense_weight(
                    runtime,
                    &fused_gu_name,
                    gu_host,
                    2 * inter_local,
                    cfg.hidden_size,
                    dense_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    rank,
                    &mut quant_summary,
                )?
            } else if inspector.has_tensor(&fused_gu_name) {
                let (gu_host, gu_n, gu_k) = decode_rows_host(
                    &inspector,
                    &fused_gu_name,
                    &[
                        (r * inter_local, (r + 1) * inter_local),
                        (
                            cfg.intermediate_size + r * inter_local,
                            cfg.intermediate_size + (r + 1) * inter_local,
                        ),
                    ],
                )?;
                quantize_and_upload_dense_weight(
                    runtime,
                    &fused_gu_name,
                    gu_host,
                    gu_n,
                    gu_k,
                    dense_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    rank,
                    &mut quant_summary,
                )?
            } else {
                return Err(Sm75Error::Loader(format!(
                    "DFlash2 layer {l} missing mlp gate_proj/up_proj or gate_up_proj"
                )));
            };

            let down_name = format!("{lp}mlp.down_proj.weight");
            let (down_host, down_n, down_k) =
                decode_cols_host(&inspector, &down_name, r * inter_local, (r + 1) * inter_local)?;
            let down_proj_l2_bound = down_host.max_row_l2_norm(cfg.hidden_size, inter_local);
            let down_proj = quantize_and_upload_dense_weight(
                runtime,
                &down_name,
                down_host,
                down_n,
                down_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;

            layers.push(DFlash2LayerWeights {
                input_layernorm,
                post_attention_layernorm,
                attn_conv,
                mlp_conv,
                qkv,
                q_norm,
                k_norm,
                o_proj,
                sink_bias,
                gate_up_proj,
                down_proj,
                down_proj_l2_bound,
            });
        }

        // 3. TP-sharded `candidate_selector`: `hidden_projection` is hard-locked FP16
        //    (Wave R1-B.2 Upgrade 5, aligning with `qwen3_dflash2.py:552` — NEVER quantize!).
        let (sel_h_f16, _, _) = decode_rows_f16(
            &inspector,
            &sel_proj_name,
            &[(r * rank_local, (r + 1) * rank_local)],
        )?;
        let hidden_projection = upload_f16(runtime, &sel_h_f16)?;

        let pred_name = resolve_required(
            &inspector,
            &[
                format!("{prefix}candidate_selector.predecessor_codebook"),
                "candidate_selector.predecessor_codebook".to_string(),
            ],
            "candidate_selector.predecessor_codebook",
        )?;
        let (pred_f16, pred_vocab, _) =
            decode_cols_f16(&inspector, &pred_name, r * rank_local, (r + 1) * rank_local)?;
        let predecessor_codebook = upload_f16(runtime, &pred_f16)?;

        let succ_name = resolve_required(
            &inspector,
            &[
                format!("{prefix}candidate_selector.successor_codebook"),
                "candidate_selector.successor_codebook".to_string(),
            ],
            "candidate_selector.successor_codebook",
        )?;
        let (succ_f16, succ_vocab, _) =
            decode_cols_f16(&inspector, &succ_name, r * rank_local, (r + 1) * rank_local)?;
        let successor_codebook = upload_f16(runtime, &succ_f16)?;

        let codebook_vocab = pred_vocab.min(succ_vocab);
        let selector = DFlash2CandidateSelectorWeights {
            hidden_projection,
            predecessor_codebook,
            successor_codebook,
            rank_local,
            codebook_vocab,
        };

        // 4. 5-layer SWA Context KV Ring Pool (`[max_seq_slots * sliding_window, kv_heads_local, head_dim]`).
        let max_seq_slots = max_num_seqs.max(1);
        let window = cfg.sliding_window.max(16);
        cfg.sliding_window = window;
        let ring_bytes = max_seq_slots * window * kv_heads_local * cfg.head_dim * 2;
        let mut kv_rings = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            let k_ring = runtime.alloc_device(ring_bytes)?;
            let v_ring = runtime.alloc_device(ring_bytes)?;
            kv_rings.push(DFlash2KvRingLayer { k_ring, v_ring });
        }

        let decode_w8a8 = env_int8_decode_w8a8();
        let need_w8a8_scratch = fc_weight.is_w8a8()
            || lm_head_quant == LmHeadQuantMode::Int8Group128
            || layers.iter().any(|l| {
                l.attn_conv.proj_both.is_w8a8()
                    || l.mlp_conv.proj_both.is_w8a8()
                    || l.qkv.any_w8a8()
                    || l.o_proj.is_w8a8()
                    || l.gate_up_proj.is_w8a8()
                    || l.down_proj.is_w8a8()
            });
        // Zeroed Stream-K lock buffer (`65_536 * i32 = 256 KiB` when W8A8 active; `16 B` dummy otherwise).
        let humming_locks = if need_w8a8_scratch {
            upload_bytes(runtime, &vec![0u8; 65_536 * std::mem::size_of::<i32>()])?
        } else {
            runtime.alloc_device(16)?
        };
        let qkv_split_tbl = FusedSplit3Table::allocate(
            runtime,
            max_seq_slots.max(DFLASH2_DRAFT_GRAPH_MAX_BATCH) * cfg.block_size,
            q_rows,
            kv_rows,
            kv_rows,
        )?;

        let mut weights_vram_bytes = (fc_weight.vram_bytes()
            + hidden_norm.len()
            + final_norm.len()
            + mask_embedding.as_ref().map_or(0, |b| b.len())) as u64
            + selector.vram_bytes();
        for layer in &layers {
            weights_vram_bytes += layer.vram_bytes();
        }
        for ring in &kv_rings {
            weights_vram_bytes += ring.vram_bytes();
        }

        let rotary_dim = ((cfg.head_dim as f32) * cfg.partial_rotary_factor)
            .round()
            .clamp(2.0, cfg.head_dim as f32) as i32;
        let rotary_dim = rotary_dim & !1; // Ensure even rotary dimension.

        let staging = DFlash2PinnedStaging::new(
            runtime,
            max_seq_slots,
            cfg.block_size,
            num_spec_tokens,
            cfg.selector_top_k,
        )?;

        tracing::info!(
            rank,
            world_size,
            device_id,
            layers = layers.len(),
            block_size = cfg.block_size,
            num_spec_tokens,
            is_causal = cfg.is_causal,
            is_neox_style = cfg.is_neox_style,
            attention_value_scale = cfg.attention_value_scale,
            use_sm75_transport,
            dense_quant = dense_quant.as_str(),
            lm_head_quant = lm_head_quant.as_str(),
            decode_w8a8,
            quantized_tensors = quant_summary.quantized_tensors,
            fp16_fallback_tensors = quant_summary.fp16_fallback_tensors,
            min_sqnr_db = format_args!("{:.2}", quant_summary.min_sqnr_db_reported()),
            saved_vram_mib = format_args!("{:.1}", quant_summary.saved_vram_mib()),
            graph_enabled,
            target_layer_ids = ?cfg.target_layer_ids,
            q_heads_local,
            kv_heads_local,
            rank_local,
            sliding_window = cfg.sliding_window,
            max_seq_slots,
            vram_mib = weights_vram_bytes / (1024 * 1024),
            path = %path.display(),
            "loaded Qwen4DFlash2GpuDrafter weights (SM75 INT8 Group128/FP16), SM75 transport, CUDA Graph & SWA KV rings"
        );

        let ctx_meta_ev = runtime.create_event()?;
        Ok(Self {
            runtime: Arc::clone(runtime),
            cfg,
            num_spec_tokens,
            fc_in_dim,
            q_heads_local,
            kv_heads_local,
            inter_local,
            rotary_dim,
            max_seq_slots,
            use_sm75_transport,
            graph_enabled,
            mlp_accum_limit,
            dense_quant,
            lm_head_quant,
            decode_w8a8,
            num_sms,
            need_w8a8_scratch,
            quant_summary,
            ctx_graph_slots: BTreeMap::new(),
            draft_graph_slots: BTreeMap::new(),
            humming_locks,
            qkv_split_tbl,
            fc_weight,
            hidden_norm,
            final_norm,
            mask_embedding,
            layers,
            selector,
            shared_lm_head_int8: None,
            kv_rings,
            ctx_lens: vec![0u32; max_seq_slots],
            staging,
            ctx_meta_ev,
            ctx_meta_in_flight: false,
            pending_async_ctx: Vec::new(),
            weights_vram_bytes,
        })
    }

    /// Attach the target model's shared single-copy INT8 `lm_head_tp` weight (`W8A16` default or
    /// `Int8Group128`) so DFlash2 reuses it with zero duplicate VRAM. Passing `None` (e.g. when
    /// `lm_head_tp` fell back to FP16 on SQNR) resets `self.lm_head_quant` to `LmHeadQuantMode::Fp16`.
    pub(crate) fn set_shared_lm_head_int8(&mut self, shared: Option<SharedLmHeadInt8>) {
        match shared {
            Some(ref s) => {
                self.lm_head_quant = s.mode;
                if s.mode == LmHeadQuantMode::Int8Group128 {
                    self.need_w8a8_scratch = true;
                }
            }
            None => {
                self.lm_head_quant = LmHeadQuantMode::Fp16;
            }
        }
        self.shared_lm_head_int8 = shared;
        self.draft_graph_slots.clear();
    }

    #[inline]
    pub(crate) fn quant_summary(&self) -> &Int8QuantSummary {
        &self.quant_summary
    }

    #[inline]
    pub fn config(&self) -> &DFlash2DraftConfig {
        &self.cfg
    }

    #[inline]
    pub fn num_spec_tokens(&self) -> usize {
        self.num_spec_tokens
    }

    #[inline]
    pub fn weights_vram_bytes(&self) -> u64 {
        self.weights_vram_bytes
    }

    pub fn reset_seq_slot(&mut self, seq_slot: u32) {
        let idx = seq_slot as usize;
        if idx < self.ctx_lens.len() {
            self.ctx_lens[idx] = 0;
        }
        self.pending_async_ctx.clear();
    }

    fn wait_ctx_meta_ready(&mut self) -> Result<()> {
        if self.ctx_meta_in_flight {
            self.ctx_meta_ev.synchronize()?;
            self.ctx_meta_in_flight = false;
        }
        Ok(())
    }

    /// Zero-bubble async `ctx_kv_graph` kick-off right at Verify completion (overlapping GPU
    /// context-KV projection on `refs.stream` with Verify D2H + CPU TP argmax/verify!).
    ///
    /// Ring-wrap safety invariant:
    /// - When all sequences satisfy `start_pos + seq_len <= sliding_window`, projects ALL `seq_len`
    ///   verify rows with zero risk of overwriting any in-window token (`covered = seq_len`).
    /// - When any sequence has wrapped past `sliding_window`, projects only the guaranteed-committed
    ///   root row `j = 0` (`covered = 1`) so live window entries are NEVER clobbered; `propose_after_step`
    ///   appends any additional accepted draft rows `1..committed`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_ctx_kv_async(
        &mut self,
        refs: &SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        start_positions: &[u32],
        row_offsets: &[usize],
        seq_lens: &[usize],
        d_dflash_aux: *const c_void,
    ) -> Result<bool> {
        self.pending_async_ctx.clear();
        let batch_size = seq_slots
            .len()
            .min(start_positions.len())
            .min(row_offsets.len())
            .min(seq_lens.len());
        let allow_cuda_graph = self.graph_enabled
            && refs.config.enable_cuda_graph
            && refs.runtime.backend() == CudaBackend::RealCuda;
        if !allow_cuda_graph || batch_size == 0 || d_dflash_aux.is_null() {
            return Ok(false);
        }

        let window = self.cfg.sliding_window as u32;
        let all_unwrapped = (0..batch_size)
            .all(|s| start_positions[s].saturating_add(seq_lens[s] as u32) <= window);

        let mut items = Vec::with_capacity(if all_unwrapped {
            seq_lens[..batch_size].iter().sum()
        } else {
            batch_size
        });
        let mut coverage = Vec::with_capacity(batch_size);
        for s in 0..batch_size {
            let slot = (seq_slots[s] as usize) % self.max_seq_slots;
            let start_pos = start_positions[s];
            let slen = seq_lens[s];
            let cov = if all_unwrapped { slen } else { slen.min(1) };
            for j in 0..cov {
                items.push(CtxKvItem {
                    src_row: row_offsets[s] + j,
                    seq_slot: slot as u32,
                    pos: start_pos + j as u32,
                });
            }
            coverage.push((slot as u32, start_pos, cov));
        }

        let Some(cap) = select_ctx_graph_cap(items.len()) else {
            return Ok(false);
        };
        self.wait_ctx_meta_ready()?;
        let mut dma_guard = StreamSyncOnDrop::new(refs.stream);
        self.append_context_kv_items_graph(refs, d_dflash_aux, &items, cap, &mut dma_guard)?;
        self.ctx_meta_ev.record(refs.stream)?;
        self.ctx_meta_in_flight = true;
        // Transfer DMA lifetime ownership from stack guard to `ctx_meta_ev` so this call stays
        // 100% asynchronous and overlaps with Verify D2H!
        dma_guard.disarm();
        self.pending_async_ctx = coverage;
        Ok(true)
    }

    /// Eager chunked projection + ring store of committed target auxiliary hidden rows
    /// (used for large prefill chunks `> 64` tokens, `MockCpu`, or `SM75_DFLASH2_DISABLE_GRAPH=1`).
    fn append_context_kv_items_eager(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        d_dflash_aux: *const c_void,
        items: &[CtxKvItem],
    ) -> Result<()> {
        if items.is_empty() || d_dflash_aux.is_null() {
            return Ok(());
        }

        let h = self.cfg.hidden_size;
        let fc_in = self.fc_in_dim;
        let kv_h = self.kv_heads_local;
        let hd = self.cfg.head_dim;
        let kv_dim = kv_h * hd;
        let window = self.cfg.sliding_window as u32;
        let total = items.len();

        ensure_pinned_bytes(
            &self.staging.runtime,
            &mut self.staging.ctx_meta,
            total * 2 * 4,
        )?;
        {
            let meta_i32: &mut [i32] = bytemuck::cast_slice_mut(
                &mut self.staging.ctx_meta.as_mut_slice()[..total * 2 * 4],
            );
            for (idx, it) in items.iter().enumerate() {
                meta_i32[idx] = it.pos as i32;
                meta_i32[total + idx] = (it.seq_slot * window + (it.pos % window)) as i32;
            }
        }
        let meta_bytes = self.staging.ctx_meta.as_slice();
        let num_sms = self.num_sms;
        let decode_w8a8 = self.decode_w8a8;
        let humming_locks = if self.humming_locks.len() >= 65_536 * std::mem::size_of::<i32>() {
            self.humming_locks.raw_mut_ptr() as *mut i32
        } else {
            std::ptr::null_mut()
        };
        let need_w8a8_scratch = self.need_w8a8_scratch;
        let use_sm75_transport = self.use_sm75_transport;
        let eps = self.cfg.rms_norm_eps;
        let rope_theta = self.cfg.rope_theta;
        let rotary_dim = self.rotary_dim;
        let fc_weight = &self.fc_weight;
        let hidden_norm = &self.hidden_norm;
        let layers = &self.layers;
        let kv_rings = &self.kv_rings;

        let mut offset = 0usize;
        while offset < total {
            let chunk = &items[offset..(offset + DFLASH2_CTX_CHUNK_TOKENS).min(total)];
            let ct = chunk.len();
            let mark = refs.arena.checkpoint();
            let pos_bytes = &meta_bytes[offset * 4..(offset + ct) * 4];
            let ring_bytes = &meta_bytes[(total + offset) * 4..(total + offset + ct) * 4];

            let res = (|refs: &mut SpecRuntimeRefs<'_>| -> Result<()> {
                let base_row = chunk[0].src_row;
                let is_contiguous = chunk
                    .iter()
                    .enumerate()
                    .all(|(i, it)| it.src_row == base_row + i);

                let d_ctx_in_ptr: *const c_void = if is_contiguous {
                    unsafe {
                        (d_dflash_aux as *const u8).add(base_row * fc_in * 2) as *const c_void
                    }
                } else {
                    let d_gathered = refs.arena.alloc(ct * fc_in * 2)?;
                    let row_bytes = fc_in * 2;
                    let mut i = 0usize;
                    while i < ct {
                        let run_src = chunk[i].src_row;
                        let mut run_len = 1usize;
                        while i + run_len < ct && chunk[i + run_len].src_row == run_src + run_len {
                            run_len += 1;
                        }
                        unsafe {
                            let src = (d_dflash_aux as *const u8).add(run_src * row_bytes)
                                as *const c_void;
                            let dst = (d_gathered.as_mut_ptr() as *mut u8).add(i * row_bytes)
                                as *mut c_void;
                            refs.runtime.memcpy_d2d_async(
                                dst,
                                src,
                                run_len * row_bytes,
                                refs.stream,
                            )?;
                        }
                        i += run_len;
                    }
                    d_gathered.as_ptr()
                };

                let d_pos = refs.arena.alloc_typed::<i32>(ct)?;
                let d_ring_slots = refs.arena.alloc_typed::<i32>(ct)?;
                let d_ctx_proj = refs.arena.alloc(ct * h * 2)?;
                let d_ctx_norm = refs.arena.alloc(ct * h * 2)?;
                let d_kv = refs.arena.alloc(ct * 2 * kv_dim * 2)?;
                let d_k = refs.arena.alloc(ct * kv_dim * 2)?;
                let d_v = refs.arena.alloc(ct * kv_dim * 2)?;
                let max_k = fc_in.max(h);
                let max_groups = (max_k / INT8_GROUP_SIZE).max(1);
                let d_act_q = refs.arena.alloc(if need_w8a8_scratch {
                    (ct * max_k).max(16)
                } else {
                    16
                })?;
                let d_act_s = refs.arena.alloc_typed::<f32>(if need_w8a8_scratch {
                    (ct * max_groups).max(1)
                } else {
                    1
                })?;

                unsafe {
                    refs.runtime
                        .memcpy_h2d_async(d_pos.as_mut_ptr(), pos_bytes, refs.stream)?;
                    refs.runtime.memcpy_h2d_async(
                        d_ring_slots.as_mut_ptr(),
                        ring_bytes,
                        refs.stream,
                    )?;
                    launch_ctx_kv_ops(
                        refs,
                        num_sms,
                        decode_w8a8,
                        humming_locks,
                        use_sm75_transport,
                        fc_weight,
                        hidden_norm,
                        layers,
                        kv_rings,
                        d_ctx_in_ptr,
                        d_pos.as_ptr() as *const i32,
                        d_ring_slots.as_ptr() as *const i32,
                        d_ctx_proj.as_mut_ptr(),
                        d_ctx_norm.as_mut_ptr(),
                        d_kv.as_mut_ptr(),
                        d_k.as_mut_ptr(),
                        d_v.as_mut_ptr(),
                        d_act_q.as_mut_ptr() as *mut i8,
                        d_act_s.as_mut_ptr() as *mut f32,
                        ct,
                        h,
                        fc_in,
                        kv_h,
                        hd,
                        eps,
                        rotary_dim,
                        rope_theta,
                    )
                }
            })(refs);

            refs.arena.restore(mark);
            res?;
            offset += ct;
        }
        Ok(())
    }

    /// CUDA-Graph-accelerated context-KV append for decode steps (`items.len() <= 64`):
    /// packs `pos` + `ring_slots` (padded with `-1`) into 1 pinned H2D + coalesced D2D into static
    /// `DFlash2CtxGraphSlot`, then replays 1 captured CUDA Graph replacing 27 eager kernels!
    fn append_context_kv_items_graph(
        &mut self,
        refs: &SpecRuntimeRefs<'_>,
        d_dflash_aux: *const c_void,
        items: &[CtxKvItem],
        cap: usize,
        dma_guard: &mut StreamSyncOnDrop<'_>,
    ) -> Result<()> {
        if items.is_empty() || d_dflash_aux.is_null() {
            return Ok(());
        }

        let h = self.cfg.hidden_size;
        let fc_in = self.fc_in_dim;
        let kv_h = self.kv_heads_local;
        let hd = self.cfg.head_dim;
        let kv_dim = kv_h * hd;
        let window = self.cfg.sliding_window as u32;
        let total = items.len();
        let cur_stream_raw = refs.stream.raw() as usize;

        let needs_rebuild = match self.ctx_graph_slots.get(&cap) {
            Some(slot) => slot.stream_raw != cur_stream_raw,
            None => true,
        };
        if needs_rebuild {
            if let Some(mut old_slot) = self.ctx_graph_slots.remove(&cap) {
                let _ = refs.stream.synchronize();
                old_slot
                    .graph
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                drop(old_slot);
            }
            let slot = DFlash2CtxGraphSlot::new(
                &self.runtime,
                refs.stream,
                cap,
                fc_in,
                h,
                kv_dim,
                self.need_w8a8_scratch,
            )?;
            self.ctx_graph_slots.insert(cap, slot);
        }

        let off_ring_i32 = align4(cap);
        let total_meta_i32 = off_ring_i32 + align4(cap);
        let total_meta_bytes = total_meta_i32 * 4;

        ensure_pinned_bytes(
            &self.staging.runtime,
            &mut self.staging.ctx_meta,
            total_meta_bytes,
        )?;
        {
            let meta_i32: &mut [i32] = bytemuck::cast_slice_mut(
                &mut self.staging.ctx_meta.as_mut_slice()[..total_meta_bytes],
            );
            for (idx, it) in items.iter().enumerate() {
                meta_i32[idx] = it.pos as i32;
                meta_i32[off_ring_i32 + idx] = (it.seq_slot * window + (it.pos % window)) as i32;
            }
            for idx in total..off_ring_i32 {
                meta_i32[idx] = 0;
            }
            for idx in total..align4(cap) {
                meta_i32[off_ring_i32 + idx] = -1;
            }
        }

        let slot = self
            .ctx_graph_slots
            .get_mut(&cap)
            .expect("ctx graph slot inserted");
        debug_assert_eq!(slot.off_ring_i32, off_ring_i32);
        debug_assert_eq!(slot.total_meta_i32, total_meta_i32);
        let meta_bytes = &self.staging.ctx_meta.as_slice()[..total_meta_bytes];
        let num_sms = self.num_sms;
        let decode_w8a8 = self.decode_w8a8;
        let humming_locks = if self.humming_locks.len() >= 65_536 * std::mem::size_of::<i32>() {
            self.humming_locks.raw_mut_ptr() as *mut i32
        } else {
            std::ptr::null_mut()
        };
        let use_sm75_transport = self.use_sm75_transport;
        let eps = self.cfg.rms_norm_eps;
        let rope_theta = self.cfg.rope_theta;
        let rotary_dim = self.rotary_dim;
        let fc_weight = &self.fc_weight;
        let hidden_norm = &self.hidden_norm;
        let layers = &self.layers;
        let kv_rings = &self.kv_rings;

        // Stage committed auxiliary rows into static `slot.d_aux_in` (coalesced D2D runs)
        // + 1 single packed pinned H2D into static `slot.d_meta`.
        let row_bytes = fc_in * 2;
        let mut i = 0usize;
        while i < total {
            let run_src = items[i].src_row;
            let mut run_len = 1usize;
            while i + run_len < total && items[i + run_len].src_row == run_src + run_len {
                run_len += 1;
            }
            unsafe {
                let src = (d_dflash_aux as *const u8).add(run_src * row_bytes) as *const c_void;
                let dst =
                    (slot.d_aux_in.raw_mut_ptr() as *mut u8).add(i * row_bytes) as *mut c_void;
                refs.runtime
                    .memcpy_d2d_async(dst, src, run_len * row_bytes, refs.stream)?;
            }
            i += run_len;
        }
        unsafe {
            dma_guard.arm();
            refs.runtime
                .memcpy_h2d_async(slot.d_meta.raw_mut_ptr(), meta_bytes, refs.stream)?;
        }

        let d_aux_ptr = slot.d_aux_in.as_ptr();
        let d_pos_ptr = slot.d_meta.as_ptr() as *const i32;
        let d_ring_ptr = unsafe { d_pos_ptr.add(slot.off_ring_i32) };
        let d_proj_ptr = slot.d_proj.raw_mut_ptr();
        let d_norm_ptr = slot.d_norm.raw_mut_ptr();
        let d_kv_ptr = slot.d_kv.raw_mut_ptr();
        let d_k_ptr = slot.d_k.raw_mut_ptr();
        let d_v_ptr = slot.d_v.raw_mut_ptr();
        let d_act_q_ptr = slot.d_act_q.raw_mut_ptr() as *mut i8;
        let d_act_s_ptr = slot.d_act_s.raw_mut_ptr() as *mut f32;

        let launch_body = || unsafe {
            launch_ctx_kv_ops(
                refs,
                num_sms,
                decode_w8a8,
                humming_locks,
                use_sm75_transport,
                fc_weight,
                hidden_norm,
                layers,
                kv_rings,
                d_aux_ptr,
                d_pos_ptr,
                d_ring_ptr,
                d_proj_ptr,
                d_norm_ptr,
                d_kv_ptr,
                d_k_ptr,
                d_v_ptr,
                d_act_q_ptr,
                d_act_s_ptr,
                cap,
                h,
                fc_in,
                kv_h,
                hd,
                eps,
                rotary_dim,
                rope_theta,
            )
        };

        let ctx_graph = slot.graph.get_mut().unwrap_or_else(|e| e.into_inner());
        if slot.captured && !slot.capture_failed {
            unsafe { ctx_graph.replay_key_on_raw_stream(cap, refs.stream.raw()) }
        } else if !slot.warmed_up {
            refs.cublas.set_stream(refs.stream)?;
            launch_body()?;
            slot.warmed_up = true;
            Ok(())
        } else if !slot.capture_failed {
            // G07 / #2032 dual `tp_sync` barrier: `stream.synchronize()` -> barrier 1 -> capture -> barrier 2
            // so no TP rank holds `libcuda`'s global graph-capture write-lock while a peer runs P2P!
            let mut pre_err: Option<Sm75Error> = refs.cublas.set_stream(refs.stream).err();
            if pre_err.is_none() {
                match refs.stream.synchronize() {
                    Ok(()) => dma_guard.disarm(),
                    Err(e) => pre_err = Some(e),
                }
            }
            let all_pre_ok = refs.tp_sync.barrier_all_ok(refs.rank, pre_err.is_none());
            if !all_pre_ok {
                slot.capture_failed = true;
                ctx_graph.clear();
                return Err(pre_err.unwrap_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: format!(
                        "DFlash2 context-KV CUDA Graph pre-capture failed on >=1 peer TP rank (cap={cap})"
                    ),
                }));
            }
            let cap_res = unsafe {
                ctx_graph.capture_key_on_raw_stream(cap, refs.stream.raw(), || launch_body())
            };
            let all_cap_ok = refs.tp_sync.barrier_all_ok(refs.rank, cap_res.is_ok());
            if all_cap_ok {
                slot.captured = true;
                tracing::info!(
                    rank = refs.rank,
                    cap,
                    "captured DFlash2 context-KV append CUDA Graph"
                );
                unsafe { ctx_graph.replay_key_on_raw_stream(cap, refs.stream.raw()) }
            } else {
                slot.capture_failed = true;
                ctx_graph.clear();
                tracing::warn!(
                    rank = refs.rank,
                    cap,
                    err = ?cap_res.err(),
                    "DFlash2 context-KV CUDA Graph capture failed on >=1 TP rank; falling back to eager"
                );
                launch_body()
            }
        } else {
            refs.cublas.set_stream(refs.stream)?;
            launch_body()
        }
    }

    /// Append prefill chunk target auxiliary hidden states into all 5 DFlash2 SWA KV rings.
    #[allow(clippy::too_many_arguments)]
    pub fn on_prefill_context(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        seq_start_positions: &[u32],
        seq_token_counts: &[u32],
        d_dflash_aux: *const c_void,
    ) -> Result<()> {
        if seq_slots.is_empty() || d_dflash_aux.is_null() {
            return Ok(());
        }
        let n = seq_slots
            .len()
            .min(seq_start_positions.len())
            .min(seq_token_counts.len());
        let total: usize = seq_token_counts[..n].iter().map(|&c| c as usize).sum();
        if total == 0 {
            return Ok(());
        }

        let mut items = Vec::with_capacity(total);
        let mut cursor = 0usize;
        for s in 0..n {
            let slot = (seq_slots[s] as usize) % self.max_seq_slots;
            let start_pos = seq_start_positions[s];
            let cnt = seq_token_counts[s];
            if start_pos == 0 {
                self.ctx_lens[slot] = 0;
            }
            for j in 0..cnt {
                items.push(CtxKvItem {
                    src_row: cursor + j as usize,
                    seq_slot: slot as u32,
                    pos: start_pos + j,
                });
            }
            cursor += cnt as usize;
            self.ctx_lens[slot] = start_pos + cnt;
        }

        self.pending_async_ctx.clear();
        self.wait_ctx_meta_ready()?;
        let mut dma_guard = StreamSyncOnDrop::new(refs.stream);
        dma_guard.arm();
        self.append_context_kv_items_eager(refs, d_dflash_aux, &items)?;
        // Synchronize prefill context KV upload before reusing `ctx_meta` pinned staging.
        refs.stream.synchronize()?;
        dma_guard.disarm();
        Ok(())
    }

    /// Append newly committed context KV (when `!d_dflash_aux.is_null()`), run the 8-token
    /// DFlash2 block forward (respecting `config.is_causal` / `dflash_config.causal`) with SM75
    /// BF16-range transport and CUDA Graph replay, select top-16 candidates via shared `lm_head_tp`,
    /// and execute 1-launch batched all-edges + CPU greedy Markov walk.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        bonus_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_dflash_aux: *const c_void,
    ) -> Result<Vec<Vec<u32>>> {
        let batch_size = seq_slots.len();
        if batch_size == 0 || self.num_spec_tokens == 0 {
            return Ok(vec![Vec::new(); batch_size]);
        }
        if bonus_tokens.len() < batch_size
            || next_positions.len() < batch_size
            || row_offsets.len() < batch_size
            || committed_counts.len() < batch_size
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2 propose_after_step slice length mismatch for batch_size={batch_size}"
            )));
        }

        let vocab_local = refs.vocab_end.saturating_sub(refs.vocab_start) as usize;
        let h_cfg = self.cfg.hidden_size;
        let has_valid_shared_lm_head = self
            .shared_lm_head_int8
            .as_ref()
            .is_some_and(|lm| lm.weight.n == vocab_local && lm.weight.k == h_cfg);
        if vocab_local == 0 || (!has_valid_shared_lm_head && refs.lm_head_tp.is_null()) {
            return Err(Sm75Error::InvalidConfig(
                "DFlash2 requires valid shared lm_head_tp and non-zero vocab_local".to_string(),
            ));
        }

        let mut dma_guard = StreamSyncOnDrop::new(refs.stream);
        let allow_cuda_graph = self.graph_enabled
            && refs.config.enable_cuda_graph
            && refs.runtime.backend() == CudaBackend::RealCuda;

        // 1. Optional Context KV Append (skips rows already projected asynchronously by
        //    `launch_ctx_kv_async` during Verify D2H overlap!).
        let prefilled = std::mem::take(&mut self.pending_async_ctx);
        if !d_dflash_aux.is_null() {
            let total_committed: usize = committed_counts[..batch_size].iter().sum();
            if total_committed > 0 {
                let mut items = Vec::with_capacity(total_committed);
                for s in 0..batch_size {
                    let slot = (seq_slots[s] as usize) % self.max_seq_slots;
                    let committed = committed_counts[s];
                    if committed == 0 {
                        continue;
                    }
                    let base_pos = next_positions[s].saturating_sub(committed as u32);
                    if base_pos == 0 {
                        self.ctx_lens[slot] = 0;
                    }
                    let skip_rows = prefilled
                        .get(s)
                        .and_then(|&(pslot, ppos, cov)| {
                            if pslot == slot as u32 && ppos == base_pos {
                                Some(cov.min(committed))
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    for j in skip_rows..committed {
                        items.push(CtxKvItem {
                            src_row: row_offsets[s] + j,
                            seq_slot: slot as u32,
                            pos: base_pos + j as u32,
                        });
                    }
                    self.ctx_lens[slot] = next_positions[s];
                }
                if !items.is_empty() {
                    self.wait_ctx_meta_ready()?;
                    if let Some(cap) = if allow_cuda_graph {
                        select_ctx_graph_cap(items.len())
                    } else {
                        None
                    } {
                        self.append_context_kv_items_graph(
                            refs,
                            d_dflash_aux,
                            &items,
                            cap,
                            &mut dma_guard,
                        )?;
                    } else {
                        dma_guard.arm();
                        self.append_context_kv_items_eager(refs, d_dflash_aux, &items)?;
                    }
                }
            }
        }

        // 2. Pack all 4 draft metadata arrays into 1 single 16B-aligned pinned H2D transfer!
        let block_size = self.cfg.block_size;
        let t_draft = batch_size * block_size;
        let k_steps = self.num_spec_tokens;
        let m_mask = batch_size * k_steps;
        let top_k = self.cfg.selector_top_k.max(1);
        let eff_top_k = top_k.min(vocab_local);
        let topk_elems = m_mask * eff_top_k;
        let off_topk_vals_elems = align4(topk_elems);
        let total_topk_packed_elems = off_topk_vals_elems + topk_elems;

        let h = self.cfg.hidden_size;
        let q_h = self.q_heads_local;
        let kv_h = self.kv_heads_local;
        let hd = self.cfg.head_dim;
        let q_dim = q_h * hd;
        let kv_dim = kv_h * hd;
        let conv_both_dim = 2 * self.cfg.conv_kernel_size * (h / self.cfg.conv_group_size);
        let inter_local = self.inter_local;

        let off_ids = 0usize;
        let off_pos = align4(t_draft);
        let off_slots = off_pos + align4(t_draft);
        let off_ctx = off_slots + align4(batch_size);
        let total_meta_i32 = off_ctx + align4(batch_size);
        let total_meta_bytes = total_meta_i32 * 4;

        ensure_pinned_bytes(
            &self.staging.runtime,
            &mut self.staging.draft_meta,
            total_meta_bytes,
        )?;
        {
            let meta_i32: &mut [i32] = bytemuck::cast_slice_mut(
                &mut self.staging.draft_meta.as_mut_slice()[..total_meta_bytes],
            );
            for b in 0..batch_size {
                let slot = (seq_slots[b] as usize) % self.max_seq_slots;
                meta_i32[off_slots + b] = slot as i32;
                meta_i32[off_ctx + b] = self.ctx_lens[slot] as i32;

                let row_base = b * block_size;
                meta_i32[off_ids + row_base] = bonus_tokens[b] as i32;
                for j in 1..block_size {
                    meta_i32[off_ids + row_base + j] = self.cfg.mask_token_id as i32;
                }
                let pos0 = next_positions[b];
                for j in 0..block_size {
                    meta_i32[off_pos + row_base + j] = (pos0 + j as u32) as i32;
                }
            }
        }

        // 3. CUDA Graph Fast Path (5-layer draft + h_sel + lm_head_tp + topk in 1 Graph Launch!)
        let p2p_ok = refs.world_size <= 1
            || refs.p2p_buffers.is_some_and(|p| p.peers_initialized);
        let use_draft_graph = allow_cuda_graph
            && batch_size <= DFLASH2_DRAFT_GRAPH_MAX_BATCH
            && p2p_ok;

        if use_draft_graph {
            let (lm_head_ptr, lm_head_scale_ptr, lm_head_mode_u8) = match self
                .shared_lm_head_int8
                .as_ref()
                .filter(|lm| lm.weight.n == vocab_local && lm.weight.k == h)
            {
                Some(lm) => (
                    lm.weight.qweight_flat.as_ptr() as usize,
                    lm.weight.w_scale.as_ptr() as usize,
                    match lm.mode {
                        LmHeadQuantMode::Fp16 => 0u8,
                        LmHeadQuantMode::W8A16 => 1u8,
                        LmHeadQuantMode::Int8Group128 => 2u8,
                    },
                ),
                None => (refs.lm_head_tp as usize, 0usize, 0u8),
            };
            let bindings = DFlash2DraftGraphBindings {
                stream_raw: refs.stream.raw() as usize,
                embed_tokens_tp: refs.embed_tokens_tp as usize,
                lm_head_tp: lm_head_ptr,
                lm_head_scale: lm_head_scale_ptr,
                lm_head_mode: lm_head_mode_u8,
                vocab_start: refs.vocab_start,
                vocab_end: refs.vocab_end,
                world_size: refs.world_size,
                p2p_staging_addr: refs
                    .p2p_buffers
                    .map_or(0, |p| p.local_staging.device_addr()),
            };
            let needs_rebuild = match self.draft_graph_slots.get(&batch_size) {
                Some(slot) => slot.bindings != bindings,
                None => true,
            };
            if needs_rebuild {
                if let Some(mut old_slot) = self.draft_graph_slots.remove(&batch_size) {
                    let _ = refs.stream.synchronize();
                    old_slot
                        .graph
                        .get_mut()
                        .unwrap_or_else(|e| e.into_inner())
                        .clear();
                    drop(old_slot);
                }
                let slot = DFlash2DraftGraphSlot::new(
                    &self.runtime,
                    bindings,
                    batch_size,
                    block_size,
                    k_steps,
                    h,
                    q_dim,
                    kv_dim,
                    conv_both_dim,
                    inter_local,
                    self.selector.rank_local,
                    vocab_local,
                    top_k,
                    eff_top_k,
                    self.use_sm75_transport,
                    self.need_w8a8_scratch,
                )?;
                self.draft_graph_slots.insert(batch_size, slot);
            }

            let slot = self
                .draft_graph_slots
                .get_mut(&batch_size)
                .expect("draft graph slot inserted");
            let staging = &mut self.staging;
            let cfg = &self.cfg;
            let layers = &self.layers;
            let kv_rings = &self.kv_rings;
            let selector = &self.selector;
            let final_norm = &self.final_norm;
            let mask_embedding = self.mask_embedding.as_ref();
            let shared_lm_head = self
                .shared_lm_head_int8
                .as_ref()
                .filter(|lm| lm.weight.n == vocab_local && lm.weight.k == h);
            let num_sms = self.num_sms;
            let decode_w8a8 = self.decode_w8a8;
            let humming_locks = if self.humming_locks.len() >= 65_536 * std::mem::size_of::<i32>()
            {
                self.humming_locks.raw_mut_ptr() as *mut i32
            } else {
                std::ptr::null_mut()
            };
            let qkv_split_tbl = &self.qkv_split_tbl;
            let use_sm75_transport = self.use_sm75_transport;
            let mlp_accum_limit = self.mlp_accum_limit;
            let rotary_dim = self.rotary_dim;

            let refs_ref: &SpecRuntimeRefs<'_> = &*refs;
            let h2d_res = unsafe {
                dma_guard.arm();
                refs_ref.runtime.memcpy_h2d_async(
                    slot.d_draft_meta.raw_mut_ptr(),
                    &staging.draft_meta.as_slice()[..total_meta_bytes],
                    refs_ref.stream,
                )
            };

            let bufs = slot.as_bufs();
            let launch_body = || unsafe {
                launch_draft_propose_ops(
                    refs_ref,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    qkv_split_tbl,
                    cfg,
                    layers,
                    kv_rings,
                    selector,
                    final_norm,
                    mask_embedding,
                    shared_lm_head,
                    q_h,
                    kv_h,
                    inter_local,
                    rotary_dim,
                    use_sm75_transport,
                    mlp_accum_limit,
                    batch_size,
                    k_steps,
                    eff_top_k,
                    vocab_local,
                    bufs,
                )
            };

            let draft_graph = slot.graph.get_mut().unwrap_or_else(|e| e.into_inner());
            if slot.captured && !slot.capture_failed {
                h2d_res?;
                unsafe {
                    draft_graph.replay_key_on_raw_stream(batch_size, refs_ref.stream.raw())?;
                }
            } else if !slot.warmed_up {
                // 1st call for this batch_size: warm up cuBLAS Tensor Core heuristics + kernels eagerly.
                h2d_res?;
                refs_ref.cublas.set_stream(refs_ref.stream)?;
                launch_body()?;
                slot.warmed_up = true;
            } else if !slot.capture_failed {
                // 2nd call: collect H2D / cublas / sync status BEFORE the TP barrier so a
                // single-rank error never strands sibling TP ranks in `Barrier::wait()`.
                let mut pre_err: Option<Sm75Error> = h2d_res.err();
                if pre_err.is_none() {
                    if let Err(e) = refs_ref.cublas.set_stream(refs_ref.stream) {
                        pre_err = Some(e);
                    }
                }
                if pre_err.is_none() {
                    match refs_ref.stream.synchronize() {
                        Ok(()) => dma_guard.disarm(),
                        Err(e) => pre_err = Some(e),
                    }
                }
                let local_pre_ok = if pre_err.is_none() { 1.0f32 } else { 0.0f32 };
                let sum_pre_ok =
                    refs_ref.tp_sync.sum_f32_slice(refs_ref.rank, &[local_pre_ok])[0];
                let all_pre_ok = sum_pre_ok >= (refs_ref.world_size.max(1) as f32) - 0.5;
                if !all_pre_ok {
                    slot.capture_failed = true;
                    draft_graph.clear();
                    return Err(pre_err.unwrap_or_else(|| Sm75Error::Cuda {
                        code: -1,
                        msg: format!(
                            "DFlash2 draft CUDA Graph pre-capture failed on >=1 peer TP rank (batch_size={batch_size})"
                        ),
                    }));
                }

                let cap_res = unsafe {
                    draft_graph.capture_key_on_raw_stream(
                        batch_size,
                        refs_ref.stream.raw(),
                        || launch_body(),
                    )
                };
                let local_ok = if cap_res.is_ok() { 1.0f32 } else { 0.0f32 };
                let sum_ok = refs_ref.tp_sync.sum_f32_slice(refs_ref.rank, &[local_ok])[0];
                let all_ranks_ok = sum_ok >= (refs_ref.world_size.max(1) as f32) - 0.5;

                if all_ranks_ok {
                    slot.captured = true;
                    tracing::info!(
                        rank = refs_ref.rank,
                        batch_size,
                        t_draft,
                        m_mask,
                        "captured DFlash2 5-layer draft + lm_head + topk CUDA Graph"
                    );
                    unsafe {
                        draft_graph.replay_key_on_raw_stream(batch_size, refs_ref.stream.raw())?;
                    }
                } else {
                    slot.capture_failed = true;
                    draft_graph.clear();
                    tracing::warn!(
                        rank = refs_ref.rank,
                        batch_size,
                        err = ?cap_res.err(),
                        "DFlash2 draft CUDA Graph capture failed on >=1 TP rank; falling back to eager"
                    );
                    launch_body()?;
                }
            } else {
                h2d_res?;
                refs_ref.cublas.set_stream(refs_ref.stream)?;
                launch_body()?;
            }

            let d_h_sel_ptr = slot.d_h_sel.as_ptr();
            let d_topk_packed_ptr = slot.d_topk_packed.as_ptr();
            let d_edge_in_ptr = slot.d_edge_in.raw_mut_ptr();
            let d_edge_out_ptr = slot.d_edge_out.raw_mut_ptr();
            return finish_topk_and_all_edges(
                refs_ref,
                cfg,
                selector,
                staging,
                &mut dma_guard,
                bonus_tokens,
                batch_size,
                k_steps,
                top_k,
                eff_top_k,
                off_topk_vals_elems,
                total_topk_packed_elems,
                d_h_sel_ptr,
                d_topk_packed_ptr,
                d_edge_in_ptr,
                d_edge_out_ptr,
            );
        }

        // 4. Eager Fallback Path (`MockCpu`, `SM75_DFLASH2_DISABLE_GRAPH=1`, `!enable_cuda_graph`, or `B > 16`).
        let cfg = &self.cfg;
        let layers = &self.layers;
        let kv_rings = &self.kv_rings;
        let selector = &self.selector;
        let final_norm = &self.final_norm;
        let mask_embedding = self.mask_embedding.as_ref();
        let shared_lm_head = self
            .shared_lm_head_int8
            .as_ref()
            .filter(|lm| lm.weight.n == vocab_local && lm.weight.k == h);
        let num_sms = self.num_sms;
        let decode_w8a8 = self.decode_w8a8;
        let humming_locks = if self.humming_locks.len() >= 65_536 * std::mem::size_of::<i32>() {
            self.humming_locks.raw_mut_ptr() as *mut i32
        } else {
            std::ptr::null_mut()
        };
        let qkv_split_tbl = &self.qkv_split_tbl;
        let need_w8a8_scratch = self.need_w8a8_scratch;
        let use_sm75_transport = self.use_sm75_transport;
        let mlp_accum_limit = self.mlp_accum_limit;
        let rotary_dim = self.rotary_dim;
        let staging = &mut self.staging;

        let step_mark = refs.arena.checkpoint();
        let result = (|refs: &mut SpecRuntimeRefs<'_>,
                       staging: &mut DFlash2PinnedStaging,
                       dma_guard: &mut StreamSyncOnDrop<'_>|
         -> Result<Vec<Vec<u32>>> {
            let d_draft_meta = refs.arena.alloc_typed::<i32>(total_meta_i32)?;
            let d_x_f16 = refs.arena.alloc(t_draft * h * 2)?;
            let d_res_f32 = refs.arena.alloc_typed::<f32>(t_draft * h)?;
            let d_h_f16 = refs.arena.alloc(t_draft * h * 2)?;
            let d_h_f32 = refs.arena.alloc_typed::<f32>(t_draft * h)?;
            let d_delta_both = refs.arena.alloc(t_draft * conv_both_dim * 2)?;
            let d_conv_in = refs.arena.alloc(t_draft * h * 2)?;
            let d_qkv = refs.arena.alloc(t_draft * (q_dim + 2 * kv_dim) * 2)?;
            let d_q = refs.arena.alloc(t_draft * q_dim * 2)?;
            let d_k = refs.arena.alloc(t_draft * kv_dim * 2)?;
            let d_v = refs.arena.alloc(t_draft * kv_dim * 2)?;
            let d_attn_out = refs.arena.alloc(t_draft * q_dim * 2)?;
            let d_o_local = refs.arena.alloc(t_draft * h * 2)?;
            let d_o_reduced = refs.arena.alloc(t_draft * h * 2)?;
            let d_gu = refs.arena.alloc(t_draft * (2 * inter_local) * 2)?;
            let d_act = refs.arena.alloc(t_draft * inter_local * 2)?;
            let max_k = h.max(q_dim).max(inter_local);
            let max_groups = (max_k / INT8_GROUP_SIZE).max(1);
            let d_act_q = refs.arena.alloc(if need_w8a8_scratch {
                (t_draft * max_k).max(16)
            } else {
                16
            })?;
            let d_act_s = refs.arena.alloc_typed::<f32>(if need_w8a8_scratch {
                (t_draft * max_groups).max(1)
            } else {
                1
            })?;
            let ws = refs.world_size.max(1) as usize;
            let d_scales_local = refs
                .arena
                .alloc_typed::<f32>(if use_sm75_transport { t_draft } else { 1 })?;
            let d_scales_gathered = refs.arena.alloc_typed::<f32>(
                if use_sm75_transport && ws > 1 {
                    t_draft * ws
                } else {
                    1
                },
            )?;
            let d_scales_shared = refs.arena.alloc_typed::<f32>(
                if use_sm75_transport && ws > 1 {
                    t_draft
                } else {
                    1
                },
            )?;
            let d_mask = if batch_size > 1 {
                Some(refs.arena.alloc(m_mask * h * 2)?)
            } else {
                None
            };
            let d_h_sel = refs.arena.alloc(m_mask * selector.rank_local * 2)?;
            let lm_chunk = m_mask.min(DFLASH2_LM_HEAD_CHUNK_ROWS).max(1);
            let d_lm_logits = refs.arena.alloc(lm_chunk * vocab_local * 2)?;
            let d_topk_packed = refs.arena.alloc_typed::<i32>(total_topk_packed_elems)?;

            let rows_per_seq = 1 + (k_steps - 1) * top_k;
            let total_edge_in_i32 = align4(batch_size) + align4(m_mask * top_k) + m_mask;
            let total_edge_elems = batch_size * rows_per_seq * top_k + m_mask * top_k;
            let d_edge_in = refs.arena.alloc_typed::<i32>(total_edge_in_i32)?;
            let d_edge_out = refs.arena.alloc_typed::<f32>(total_edge_elems)?;

            let d_draft_ids = d_draft_meta.as_ptr() as *const i32;
            let d_topk_ids = d_topk_packed.as_mut_ptr() as *mut i32;
            let d_topk_vals =
                unsafe { (d_topk_packed.as_mut_ptr() as *mut f32).add(off_topk_vals_elems) };
            let bufs = DFlash2DraftBufs {
                d_draft_ids,
                d_draft_pos: unsafe { d_draft_ids.add(off_pos) },
                d_seq_slots: unsafe { d_draft_ids.add(off_slots) },
                d_ctx_lens: unsafe { d_draft_ids.add(off_ctx) },
                d_x_f16: d_x_f16.as_mut_ptr(),
                d_res_f32: d_res_f32.as_mut_ptr() as *mut f32,
                d_h_f16: d_h_f16.as_mut_ptr(),
                d_h_f32: d_h_f32.as_mut_ptr(),
                d_delta_both: d_delta_both.as_mut_ptr(),
                d_conv_in: d_conv_in.as_mut_ptr(),
                d_qkv: d_qkv.as_mut_ptr(),
                d_q: d_q.as_mut_ptr(),
                d_k: d_k.as_mut_ptr(),
                d_v: d_v.as_mut_ptr(),
                d_attn_out: d_attn_out.as_mut_ptr(),
                d_o_local: d_o_local.as_mut_ptr(),
                d_o_reduced: d_o_reduced.as_mut_ptr(),
                d_gu: d_gu.as_mut_ptr(),
                d_act: d_act.as_mut_ptr(),
                d_act_q: d_act_q.as_mut_ptr() as *mut i8,
                d_act_s: d_act_s.as_mut_ptr() as *mut f32,
                d_scales_local: d_scales_local.as_mut_ptr() as *mut f32,
                d_scales_gathered: d_scales_gathered.as_mut_ptr() as *mut f32,
                d_scales_shared: d_scales_shared.as_mut_ptr() as *mut f32,
                d_mask: d_mask.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()),
                d_h_sel: d_h_sel.as_mut_ptr(),
                d_lm_logits: d_lm_logits.as_mut_ptr(),
                d_topk_ids,
                d_topk_vals,
            };

            unsafe {
                dma_guard.arm();
                refs.runtime.memcpy_h2d_async(
                    d_draft_meta.as_mut_ptr(),
                    &staging.draft_meta.as_slice()[..total_meta_bytes],
                    refs.stream,
                )?;
                launch_draft_propose_ops(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    qkv_split_tbl,
                    cfg,
                    layers,
                    kv_rings,
                    selector,
                    final_norm,
                    mask_embedding,
                    shared_lm_head,
                    q_h,
                    kv_h,
                    inter_local,
                    rotary_dim,
                    use_sm75_transport,
                    mlp_accum_limit,
                    batch_size,
                    k_steps,
                    eff_top_k,
                    vocab_local,
                    bufs,
                )?;
            }

            finish_topk_and_all_edges(
                refs,
                cfg,
                selector,
                staging,
                dma_guard,
                bonus_tokens,
                batch_size,
                k_steps,
                top_k,
                eff_top_k,
                off_topk_vals_elems,
                total_topk_packed_elems,
                d_h_sel.as_ptr(),
                d_topk_packed.as_ptr(),
                d_edge_in.as_mut_ptr(),
                d_edge_out.as_mut_ptr(),
            )
        })(refs, staging, &mut dma_guard);

        drop(dma_guard);
        refs.arena.restore(step_mark);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

    fn write_synthetic_safetensors(
        path: &Path,
        tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
    ) {
        let mut header_map = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".into(), serde_json::Value::String((*dtype).into()));
            entry.insert(
                "shape".into(),
                serde_json::Value::Array(shape.iter().map(|&s| serde_json::json!(s)).collect()),
            );
            entry.insert("data_offsets".into(), serde_json::json!([start, end]));
            header_map.insert((*name).into(), serde_json::Value::Object(entry));
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&data);
        std::fs::write(path, file_bytes).unwrap();
    }

    #[test]
    fn dflash2_config_parses_real_qwen4_dflash2_schema() {
        let json = r#"{
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 5,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sliding_window": 2048,
            "torch_dtype": "bfloat16",
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 1.0,
            "vocab_size": 248320,
            "dflash_config": {
                "block_size": 8,
                "mask_token_id": 248077,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16,
                "attention_value_scale": 0.70710678,
                "output_multiplier": 1.25,
                "input_embedding_scale": 0.9,
                "final_logit_softcapping": 30.0
            }
        }"#;
        let cfg = DFlash2DraftConfig::from_json_str(json).unwrap();
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_hidden_layers, 5);
        assert!(!cfg.is_causal);
        assert!(cfg.is_neox_style);
        assert!(cfg.is_bf16_checkpoint);
        assert!((cfg.attention_value_scale - 0.70710678).abs() < 1e-6);
        assert_eq!(cfg.block_size, 8);
        assert_eq!(cfg.mask_token_id, 248_077);
        assert_eq!(cfg.target_layer_ids, vec![19, 23, 27, 31, 35]);
        assert_eq!(cfg.conv_kernel_size, 2);
        assert_eq!(cfg.conv_group_size, 16);
        assert_eq!(cfg.selector_rank, 256);
        assert_eq!(cfg.selector_top_k, 16);
        assert!((cfg.output_multiplier - 1.25).abs() < 1e-6);
        assert!((cfg.input_embedding_scale - 0.9).abs() < 1e-6);
        assert_eq!(cfg.final_logit_softcapping, Some(30.0));

        // Verify explicit top-level `is_causal` & `is_neox_style` parsing + graph cap buckets.
        let causal_json = r#"{"is_causal": true, "is_neox_style": false, "dflash_config": {"causal": false}}"#;
        let causal_cfg = DFlash2DraftConfig::from_json_str(causal_json).unwrap();
        assert!(causal_cfg.is_causal);
        assert!(!causal_cfg.is_neox_style);
        assert_eq!(select_ctx_graph_cap(0), None);
        assert_eq!(select_ctx_graph_cap(1), Some(8));
        assert_eq!(select_ctx_graph_cap(8), Some(8));
        assert_eq!(select_ctx_graph_cap(9), Some(16));
        assert_eq!(select_ctx_graph_cap(32), Some(32));
        assert_eq!(select_ctx_graph_cap(64), Some(64));
        assert_eq!(select_ctx_graph_cap(65), None);
    }

    #[test]
    fn dflash2_drafter_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Qwen4DFlash2GpuDrafter>();
    }

    #[test]
    fn dflash2_loads_real_bf16_safetensors_and_shards_tp4_correctly() {
        let dir = std::env::temp_dir().join(format!(
            "sm75_dflash2_unit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let h = 64usize;
        let inter = 128usize;
        let layers = 2usize;
        let q_heads = 16usize;
        let kv_heads = 2usize;
        let hd = 4usize;
        let taps = 2usize;
        let group_size = 16usize;
        let num_groups = h / group_size; // 4
        let rank_sel = 16usize;
        let vocab = 32usize;
        let fc_in = h * 5;

        let cfg_json = serde_json::json!({
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": layers,
            "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": hd,
            "sliding_window": 32,
            "torch_dtype": "bfloat16",
            "rms_norm_eps": 1e-6,
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 1.0,
            "vocab_size": vocab,
            "dflash_config": {
                "block_size": 8,
                "mask_token_id": 7,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "conv_kernel_size": taps,
                "conv_group_size": group_size,
                "selector_rank": rank_sel,
                "selector_top_k": 4,
                "attention_value_scale": 1.0,
                "output_multiplier": 1.0,
                "input_embedding_scale": 1.0
            }
        });
        std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();

        let bf16_zeros = |n: usize| vec![0u8; n * 2];
        let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        owned.insert("fc.weight".into(), (vec![h, fc_in], bf16_zeros(h * fc_in)));
        owned.insert("hidden_norm.weight".into(), (vec![h], bf16_zeros(h)));
        owned.insert("norm.weight".into(), (vec![h], bf16_zeros(h)));
        for l in 0..layers {
            let p = format!("layers.{l}.");
            owned.insert(format!("{p}input_layernorm.weight"), (vec![h], bf16_zeros(h)));
            owned.insert(
                format!("{p}post_attention_layernorm.weight"),
                (vec![h], bf16_zeros(h)),
            );
            for c in ["attention_conv", "mlp_conv"] {
                owned.insert(
                    format!("{p}{c}.base_kernel"),
                    (vec![2, taps, h], bf16_zeros(2 * taps * h)),
                );
                owned.insert(
                    format!("{p}{c}.kernel_projection.weight"),
                    (
                        vec![2 * taps * num_groups, h],
                        bf16_zeros(2 * taps * num_groups * h),
                    ),
                );
            }
            owned.insert(
                format!("{p}self_attn.q_proj.weight"),
                (vec![q_heads * hd, h], bf16_zeros(q_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.k_proj.weight"),
                (vec![kv_heads * hd, h], bf16_zeros(kv_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.v_proj.weight"),
                (vec![kv_heads * hd, h], bf16_zeros(kv_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.q_norm.weight"),
                (vec![hd], bf16_zeros(hd)),
            );
            owned.insert(
                format!("{p}self_attn.k_norm.weight"),
                (vec![hd], bf16_zeros(hd)),
            );
            owned.insert(
                format!("{p}self_attn.o_proj.weight"),
                (vec![h, q_heads * hd], bf16_zeros(h * q_heads * hd)),
            );
            owned.insert(
                format!("{p}mlp.gate_proj.weight"),
                (vec![inter, h], bf16_zeros(inter * h)),
            );
            owned.insert(
                format!("{p}mlp.up_proj.weight"),
                (vec![inter, h], bf16_zeros(inter * h)),
            );
            owned.insert(
                format!("{p}mlp.down_proj.weight"),
                (vec![h, inter], bf16_zeros(h * inter)),
            );
        }
        owned.insert(
            "candidate_selector.hidden_projection.weight".into(),
            (vec![rank_sel, h], bf16_zeros(rank_sel * h)),
        );
        owned.insert(
            "candidate_selector.predecessor_codebook".into(),
            (vec![vocab, rank_sel], bf16_zeros(vocab * rank_sel)),
        );
        owned.insert(
            "candidate_selector.successor_codebook".into(),
            (vec![vocab, rank_sel], bf16_zeros(vocab * rank_sel)),
        );

        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = owned
            .iter()
            .map(|(k, (s, b))| (k.as_str(), "BF16", s.clone(), b.clone()))
            .collect();
        write_synthetic_safetensors(&dir.join("model.safetensors"), &refs);

        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        for rank in 0..4u32 {
            let mut d = Qwen4DFlash2GpuDrafter::load(
                dir.to_str().unwrap(),
                7,
                8,
                rank,
                4,
                rank as i32,
                &rt,
                4,
            )
            .unwrap();
            assert_eq!(d.num_spec_tokens(), 7);
            assert!(!d.config().is_causal);
            assert!(d.use_sm75_transport);
            assert!((d.mlp_accum_limit - (32752.0 / 4.0)).abs() < 1e-4);
            assert_eq!(d.q_heads_local, 4);
            assert_eq!(d.kv_heads_local, 1);
            assert_eq!(d.inter_local, 32);
            assert_eq!(d.selector.rank_local, 4);
            assert!(d.weights_vram_bytes() > 0);
            d.ctx_lens[0] = 42;
            d.reset_seq_slot(0);
            assert_eq!(d.ctx_lens[0], 0);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn int8_w8a8_dual_path_routing_policy_matches_contract_c_r1b() {
        for m in 0..=8 {
            assert_eq!(
                select_w8a8_dispatch_path(m, true, true),
                Int8W8A8DispatchPath::Dp4aGemv
            );
            // Wave R1-B.2 Turbo default (`decode_w8a8=false`): ALL M <= 8 route to zero-act-quant W8A16!
            assert_eq!(
                select_int8_dispatch_path(m, 256, 8192, false, true, true, true, true),
                Int8DispatchPath::W8A16Gemv
            );
            // Opt-in `SM75_RT_INT8_DECODE_W8A8=1` switches M <= 8 back to __dp4a W8A8 for A/B.
            assert_eq!(
                select_int8_dispatch_path(m, 256, 8192, true, true, true, true, true),
                Int8DispatchPath::Dp4aW8A8Gemv
            );
        }
        assert_eq!(
            select_w8a8_dispatch_path(9, true, true),
            Int8W8A8DispatchPath::HummingImma
        );
        assert_eq!(
            select_w8a8_dispatch_path(64, true, true),
            Int8W8A8DispatchPath::HummingImma
        );
        // Wave R1-B.2 Turbo Prefill (`M > 8`): skinny-N (`N <= 512 && K >= 2048`) selects Stream-K!
        assert_eq!(
            select_int8_dispatch_path(32, 256, 8192, false, true, true, true, true),
            Int8DispatchPath::HummingImmaSk
        );
        assert_eq!(
            select_int8_dispatch_path(32, 256, 2048, false, true, true, true, true),
            Int8DispatchPath::HummingImmaSk
        );
        assert_eq!(
            select_int8_dispatch_path(32, 512, 2048, false, true, true, true, true),
            Int8DispatchPath::HummingImmaSk
        );
        // Without locks or when `sk_supported` latched false -> clean sk=0 Humming IMMA.
        assert_eq!(
            select_int8_dispatch_path(32, 256, 8192, false, true, true, true, false),
            Int8DispatchPath::HummingImma
        );
        assert_eq!(
            select_int8_dispatch_path(32, 256, 8192, false, true, false, true, true),
            Int8DispatchPath::HummingImma
        );
        // Large-N (`N > 512`) or short-K (`K < 2048`) uses standard deterministic `sk=0` Humming.
        assert_eq!(
            select_int8_dispatch_path(32, 3072, 2048, false, true, true, true, true),
            Int8DispatchPath::HummingImma
        );
        assert_eq!(
            select_int8_dispatch_path(32, 256, 1024, false, true, true, true, true),
            Int8DispatchPath::HummingImma
        );
        // Missing Humming registry or non-Humming scale layout cleanly falls back to __dp4a GEMV.
        assert_eq!(
            select_w8a8_dispatch_path(64, false, true),
            Int8W8A8DispatchPath::Dp4aGemv
        );
        assert_eq!(
            select_w8a8_dispatch_path(64, true, false),
            Int8W8A8DispatchPath::Dp4aGemv
        );
        assert_eq!(
            select_int8_dispatch_path(64, 256, 8192, false, false, true, true, true),
            Int8DispatchPath::Dp4aW8A8Gemv
        );
    }

    #[test]
    fn dflash2_int8_group128_quantizes_aligned_layers_and_respects_sqnr_fallback() {
        let dir = std::env::temp_dir().join(format!(
            "sm75_dflash2_int8_unit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let h = 128usize;
        let inter = 512usize; // inter_local = 128 on TP4
        let layers = 2usize;
        let q_heads = 4usize;
        let kv_heads = 4usize;
        let hd = 128usize; // q_rows = 128, kv_rows = 128 on TP4
        let taps = 2usize;
        let group_size = 4usize;
        let num_groups = h / group_size; // 32 -> conv_both = 128
        let rank_sel = 256usize; // rank_local = 64 on TP4
        let vocab = 64usize;
        let fc_in = h * 5; // 640 (% 128 == 0)

        let cfg_json = serde_json::json!({
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": layers,
            "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": hd,
            "sliding_window": 32,
            "torch_dtype": "bfloat16",
            "rms_norm_eps": 1e-6,
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 1.0,
            "vocab_size": vocab,
            "dflash_config": {
                "block_size": 8,
                "mask_token_id": 7,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "conv_kernel_size": taps,
                "conv_group_size": group_size,
                "selector_rank": rank_sel,
                "selector_top_k": 4,
                "attention_value_scale": 1.0,
                "output_multiplier": 1.0,
                "input_embedding_scale": 1.0
            }
        });
        std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();

        // Smooth deterministic non-zero BF16 weights yield high INT8 Group128 SQNR (~45+ dB).
        let bf16_smooth = |n: usize| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(n * 2);
            for i in 0..n {
                let v = (((i % 29) as f32) - 14.0) * 0.05;
                let bf16 = ((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
                bytes.extend_from_slice(&bf16.to_le_bytes());
            }
            bytes
        };
        let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        owned.insert("fc.weight".into(), (vec![h, fc_in], bf16_smooth(h * fc_in)));
        owned.insert("hidden_norm.weight".into(), (vec![h], bf16_smooth(h)));
        owned.insert("norm.weight".into(), (vec![h], bf16_smooth(h)));
        for l in 0..layers {
            let p = format!("layers.{l}.");
            owned.insert(
                format!("{p}input_layernorm.weight"),
                (vec![h], bf16_smooth(h)),
            );
            owned.insert(
                format!("{p}post_attention_layernorm.weight"),
                (vec![h], bf16_smooth(h)),
            );
            for c in ["attention_conv", "mlp_conv"] {
                owned.insert(
                    format!("{p}{c}.base_kernel"),
                    (vec![2, taps, h], bf16_smooth(2 * taps * h)),
                );
                owned.insert(
                    format!("{p}{c}.kernel_projection.weight"),
                    (
                        vec![2 * taps * num_groups, h],
                        bf16_smooth(2 * taps * num_groups * h),
                    ),
                );
            }
            owned.insert(
                format!("{p}self_attn.q_proj.weight"),
                (vec![q_heads * hd, h], bf16_smooth(q_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.k_proj.weight"),
                (vec![kv_heads * hd, h], bf16_smooth(kv_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.v_proj.weight"),
                (vec![kv_heads * hd, h], bf16_smooth(kv_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.q_norm.weight"),
                (vec![hd], bf16_smooth(hd)),
            );
            owned.insert(
                format!("{p}self_attn.k_norm.weight"),
                (vec![hd], bf16_smooth(hd)),
            );
            owned.insert(
                format!("{p}self_attn.o_proj.weight"),
                (vec![h, q_heads * hd], bf16_smooth(h * q_heads * hd)),
            );
            owned.insert(
                format!("{p}mlp.gate_proj.weight"),
                (vec![inter, h], bf16_smooth(inter * h)),
            );
            owned.insert(
                format!("{p}mlp.up_proj.weight"),
                (vec![inter, h], bf16_smooth(inter * h)),
            );
            owned.insert(
                format!("{p}mlp.down_proj.weight"),
                (vec![h, inter], bf16_smooth(h * inter)),
            );
        }
        owned.insert(
            "candidate_selector.hidden_projection.weight".into(),
            (vec![rank_sel, h], bf16_smooth(rank_sel * h)),
        );
        owned.insert(
            "candidate_selector.predecessor_codebook".into(),
            (vec![vocab, rank_sel], bf16_smooth(vocab * rank_sel)),
        );
        owned.insert(
            "candidate_selector.successor_codebook".into(),
            (vec![vocab, rank_sel], bf16_smooth(vocab * rank_sel)),
        );

        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = owned
            .iter()
            .map(|(k, (s, b))| (k.as_str(), "BF16", s.clone(), b.clone()))
            .collect();
        write_synthetic_safetensors(&dir.join("model.safetensors"), &refs);

        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let fp16_drafter = Qwen4DFlash2GpuDrafter::load_with_quant(
            dir.to_str().unwrap(),
            7,
            8,
            0,
            4,
            0,
            &rt,
            4,
            DenseQuantMode::Fp16,
            LmHeadQuantMode::Fp16,
            DEFAULT_INT8_SQNR_MIN_DB,
            false,
            56,
        )
        .unwrap();
        assert!(fp16_drafter.fc_weight.is_fp16());
        assert_eq!(fp16_drafter.quant_summary().quantized_tensors, 0);

        let mut int8_drafter = Qwen4DFlash2GpuDrafter::load_with_quant(
            dir.to_str().unwrap(),
            7,
            8,
            0,
            4,
            0,
            &rt,
            4,
            DenseQuantMode::Int8Group128,
            LmHeadQuantMode::W8A16,
            DEFAULT_INT8_SQNR_MIN_DB,
            true,
            56,
        )
        .unwrap();
        // Wave R1-B.2 Turbo: fc (1) + 2 layers x (attn_conv, mlp_conv, fused qkv, fused kv, o, gate_up, down = 7) = 15
        // (`CandidateSelector.hidden_projection` is hard-locked FP16 per Upgrade 5!).
        assert_eq!(int8_drafter.quant_summary().quantized_tensors, 15);
        assert_eq!(int8_drafter.quant_summary().fp16_fallback_tensors, 0);
        assert!(int8_drafter.quant_summary().min_sqnr_db_reported() >= DEFAULT_INT8_SQNR_MIN_DB);
        assert!(int8_drafter.quant_summary().saved_vram_bytes > 0);
        assert!(int8_drafter.weights_vram_bytes() < fp16_drafter.weights_vram_bytes());
        assert!(int8_drafter.fc_weight.is_w8a8());
        // CandidateSelector.hidden_projection MUST stay exact FP16 (`rank_local * h * 2` bytes).
        assert_eq!(
            int8_drafter.selector.hidden_projection.len(),
            int8_drafter.selector.rank_local * h * 2
        );
        assert_eq!(
            int8_drafter.selector.hidden_projection.len(),
            fp16_drafter.selector.hidden_projection.len()
        );
        match &int8_drafter.layers[0].qkv {
            DFlash2QkvWeights::FusedInt8 { qkv_proj, kv_proj } => {
                assert!(qkv_proj.is_w8a8());
                assert!(kv_proj.is_w8a8());
                assert_eq!(qkv_proj.as_int8_flat().unwrap().n, 384);
                assert_eq!(kv_proj.as_int8_flat().unwrap().n, 256);
            }
            DFlash2QkvWeights::Split { .. } => panic!("expected FusedInt8 QKV in DFlash2 INT8 mode"),
        }
        assert!(int8_drafter.layers[0].down_proj.is_w8a8());
        assert!(int8_drafter.layers[0].down_proj_l2_bound > 0.0);
        // Verify 3-way QKV gather table geometry for `q_dim=128, kv_dim=128`.
        assert_eq!(int8_drafter.qkv_split_tbl.unit_cols, 128);
        assert_eq!(int8_drafter.qkv_split_tbl.u0, 1);
        assert_eq!(int8_drafter.qkv_split_tbl.u1, 1);
        assert_eq!(int8_drafter.qkv_split_tbl.u2, 1);

        // Attach shared W8A16 lm_head with zero extra VRAM allocation.
        let mut lm_summary = Int8QuantSummary::default();
        let lm_bf16: Vec<u16> = (0..(64 * h))
            .map(|i| {
                let v = (((i % 29) as f32) - 14.0) * 0.05;
                ((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16
            })
            .collect();
        let lm_host = SlicedWeightHost::Bf16(lm_bf16);
        let lm_weight = quantize_and_upload_lm_head_weight(
            &rt,
            "lm_head.weight",
            lm_host,
            64,
            h,
            LmHeadQuantMode::W8A16,
            DEFAULT_INT8_SQNR_MIN_DB,
            true,
            0,
            &mut lm_summary,
        )
        .unwrap();
        assert!(lm_weight.is_w8a16());
        assert_eq!(lm_summary.quantized_tensors, 1);
        assert_eq!(lm_summary.w8a16_tensors, 1);
        assert!(lm_summary.saved_vram_bytes > 0);
        assert!(lm_summary.min_sqnr_db_reported() >= DEFAULT_INT8_SQNR_MIN_DB);
        let shared = lm_weight.as_shared_lm_head().unwrap();
        assert_eq!(shared.mode, LmHeadQuantMode::W8A16);
        int8_drafter.set_shared_lm_head_int8(Some(shared));
        assert!(int8_drafter.shared_lm_head_int8.is_some());
        assert_eq!(int8_drafter.lm_head_quant, LmHeadQuantMode::W8A16);
        // Clearing shared INT8 lm_head (e.g. SQNR fallback to FP16) syncs telemetry to Fp16.
        int8_drafter.set_shared_lm_head_int8(None);
        assert!(int8_drafter.shared_lm_head_int8.is_none());
        assert_eq!(int8_drafter.lm_head_quant, LmHeadQuantMode::Fp16);

        // Strict impossible SQNR threshold forces clean auto-fallback to FP16 on every tensor.
        let fallback_drafter = Qwen4DFlash2GpuDrafter::load_with_quant(
            dir.to_str().unwrap(),
            7,
            8,
            0,
            4,
            0,
            &rt,
            4,
            DenseQuantMode::Int8Group128,
            LmHeadQuantMode::W8A16,
            99.0,
            true,
            56,
        )
        .unwrap();
        assert_eq!(fallback_drafter.quant_summary().quantized_tensors, 0);
        assert_eq!(fallback_drafter.quant_summary().fp16_fallback_tensors, 15);
        assert!(fallback_drafter.fc_weight.is_fp16());
        assert!(matches!(
            fallback_drafter.layers[0].qkv,
            DFlash2QkvWeights::Split { .. }
        ));
        assert_eq!(
            fallback_drafter.weights_vram_bytes(),
            fp16_drafter.weights_vram_bytes()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
