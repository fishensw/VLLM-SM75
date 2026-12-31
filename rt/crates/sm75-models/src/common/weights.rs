//! Shared zero-overhead GPU weight representations, quantization/dequantization codecs
//! (BF16/FP16/FP8 E4M3FN/NVFP4 E2M1/INT8 Group128/Per-Channel INT8), Safetensors slicing &
//! TP sharding helpers, and RAII deferred GPU repack synchronization.
//!
//! Extracted from `spec_dflash2.rs`, `qwen4_full.rs`, `qwen35.rs`, `muse_glimmer.rs`, and
//! `spec_gpu.rs` with 100% bit-identical math and zero dynamic dispatch.

use crate::context::env_int8_cublaslt_prefill;
use rayon::prelude::*;
use sm75_aot_sys::{Sm75AotLibrary, Sm75HummingRepackArgs};
use sm75_core::{DenseQuantMode, LmHeadQuantMode, Result, Sm75Error};
use sm75_cuda::{CudaRuntime, CudaStream, DeviceBuffer};
use sm75_loader::quant_int8::quantize_f32_to_int8_g128_flat;
use sm75_loader::{
    bf16_bits_to_f32, decode_scale_bytes_to_f32, f16_bits_to_f32, f32_to_f16_bits_clamped,
    quantize_bf16_to_int8_g128_flat, quantize_fp16_to_int8_g128_flat,
    resolve_fp8_scale_block_dims, should_never_quantize_tensor,
    transform_humming_nvfp4_weight_scale, PrefetchedLayerRaw, QuantInt8Weight,
    RealCheckpointInspector, SafeDType, INT8_BS_TILE_N, INT8_GROUP_SIZE,
};
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Minimum per-channel SQNR (dB) required for opt-in `SM75_INT8_CUBLASLT_PREFILL=1` (F08).
pub const CUBLASLT_INT8_PER_CH_SQNR_MIN_DB: f32 = 38.0;

/// E2M1 4-bit NVFP4 nibble lookup table (`[0..16]`).
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Return `true` when `path` points to a real HuggingFace Safetensors directory (or `.safetensors` file).
#[inline]
pub fn is_real_safetensors_dir(path: &str) -> bool {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return false;
    }
    let p = Path::new(trimmed);
    if !p.exists() {
        return false;
    }
    if p.is_file() {
        return p.extension().and_then(|e| e.to_str()) == Some("safetensors");
    }
    p.join("model.safetensors.index.json").is_file() || p.join("model.safetensors").is_file()
}

/// Convert a single IEEE-754 BF16 bit pattern to clamped FP16 bits (bit-exact with `sm75-loader`).
#[inline(always)]
pub fn bf16_to_fp16(bits: u16) -> u16 {
    f32_to_f16_bits_clamped(bf16_bits_to_f32(bits))
}

/// Parallel BF16 -> clamped FP16 conversion over a slice of raw `u16` BF16 values.
#[inline]
pub fn bf16_slice_to_fp16(vals: &[u16]) -> Vec<u16> {
    vals.par_iter().map(|&b| bf16_to_fp16(b)).collect()
}

/// Pre-add `+1.0f32` to 0-centered RMSNorm weights (Qwen3.8 / Gemma-style) in FP32 and convert to FP16.
#[inline]
pub fn f32_add_unit_offset_to_f16(vals: &[f32]) -> Vec<u16> {
    vals.iter()
        .map(|&v| f32_to_f16_bits_clamped(v + 1.0f32))
        .collect()
}

/// Convert a slice of FP32 values to clamped FP16 bits.
#[inline]
pub fn f32_plain_to_f16(vals: &[f32]) -> Vec<u16> {
    vals.iter()
        .map(|&v| f32_to_f16_bits_clamped(v))
        .collect()
}

/// Exact software IEEE-754 FP8 E4M3FN -> FP32 decode (maps NaN `0x7F`/`0xFF` to `0.0`).
#[inline(always)]
pub fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let man = (b & 0x07) as i32;
    if exp == 0 {
        sign * (man as f32) * (1.0f32 / 512.0f32)
    } else if exp == 15 && man == 7 {
        0.0f32
    } else {
        let f32_sign = ((b as u32) & 0x80) << 24;
        let f32_exp = ((exp + 120) as u32) << 23;
        let f32_man = (man as u32) << 20;
        f32::from_bits(f32_sign | f32_exp | f32_man)
    }
}

/// Exact software IEEE-754 RNE FP32 -> FP8 E4M3FN encode matching `qsa_pipeline.cu` bit-for-bit.
#[inline(always)]
pub fn f32_to_fp8_e4m3fn(x: f32) -> u8 {
    let bits = x.to_bits();
    let abits = bits & 0x7FFF_FFFF;
    if abits > 0x7F80_0000 {
        return 0x7F;
    }
    let sign = ((bits >> 24) & 0x80) as u8;
    let ax = f32::from_bits(abits);
    if ax >= 448.0 {
        return sign | 0x7E;
    }
    if ax < 0.015625 {
        let q = (ax * 512.0).round_ties_even() as u32;
        return sign | ((q & 0x7F) as u8);
    }
    let mut exp_f32 = ((abits >> 23) & 0xFF) as i32;
    let man_f32 = abits & 0x007F_FFFF;
    let mut man3 = man_f32 >> 20;
    let rem = man_f32 & 0x000F_FFFF;
    if rem > 0x0008_0000 || (rem == 0x0008_0000 && (man3 & 1) != 0) {
        man3 += 1;
        if man3 == 8 {
            man3 = 0;
            exp_f32 += 1;
        }
    }
    let exp_fp8 = exp_f32 - 120;
    if exp_fp8 >= 15 && man3 >= 7 {
        return sign | 0x7E;
    }
    sign | (((exp_fp8 as u32) << 3) as u8) | (man3 as u8)
}

/// Build the 256-entry FP16 LUT for `sm75_qsa_paged_wmma` (FP8 E4M3FN & NVFP4 144B scales),
/// matching `qsa_sm75_paged.cu` bit-for-bit.
pub fn build_fp8_e4m3_to_f16_lut() -> [u16; 256] {
    let mut lut = [0u16; 256];
    for b in 0..256usize {
        let byte = b as u8;
        let exp = (byte >> 3) & 0x0F;
        let man = byte & 0x07;
        let val = if exp == 15 && man == 7 {
            if (byte & 0x80) != 0 {
                -480.0f32
            } else {
                480.0f32
            }
        } else {
            fp8_e4m3fn_to_f32(byte)
        };
        lut[b] = f32_to_f16_bits_clamped(val);
    }
    lut
}

/// Build a 256-entry FP16 LUT scaling every FP8 E4M3FN value by `scale` (used by PLE/Engram shards).
pub fn build_scaled_fp8_f16_lut(scale: f32) -> [u16; 256] {
    let mut lut = [0u16; 256];
    for b in 0..256usize {
        let v = fp8_e4m3fn_to_f32(b as u8) * scale;
        lut[b] = f32_to_f16_bits_clamped(v);
    }
    lut
}

/// Rescale FP8 E4M3FN group-16 scales for fused `w13 = [gate_proj, up_proj]` so both halves
/// share ONE tensor-level FP32 `s2_fused = max(gate_s2, up_s2)` with zero FP8 overflow.
pub fn fuse_nvfp4_w13_scales(
    gate_scale: &[u8],
    gate_s2: f32,
    up_scale: &[u8],
    up_s2: f32,
) -> (Vec<u8>, f32) {
    let s2_fused = gate_s2.abs().max(up_s2.abs()).max(1e-30);
    let ratio_g = gate_s2 / s2_fused;
    let ratio_u = up_s2 / s2_fused;
    let mut fused = Vec::with_capacity(gate_scale.len() + up_scale.len());
    if (ratio_g - 1.0).abs() < 1e-7 {
        fused.extend_from_slice(gate_scale);
    } else {
        for &b in gate_scale {
            fused.push(f32_to_fp8_e4m3fn(fp8_e4m3fn_to_f32(b) * ratio_g));
        }
    }
    if (ratio_u - 1.0).abs() < 1e-7 {
        fused.extend_from_slice(up_scale);
    } else {
        for &b in up_scale {
            fused.push(f32_to_fp8_e4m3fn(fp8_e4m3fn_to_f32(b) * ratio_u));
        }
    }
    (fused, s2_fused)
}

/// Rescale FP8 E4M3FN group-16 scales across an arbitrary list of fused projections
/// (e.g. `[Q, K, V, Gate]` or `[gate_proj, up_proj]`) onto one shared `s2_fused = max(|s2_i|)`.
pub fn fuse_nvfp4_multi_scales(parts: &[(&[u8], f32)]) -> (Vec<u8>, f32) {
    let s2_fused = parts
        .iter()
        .map(|&(_, s2)| s2.abs())
        .fold(0.0f32, f32::max)
        .max(1e-30);
    let total_bytes: usize = parts.iter().map(|&(s, _)| s.len()).sum();
    let mut fused = Vec::with_capacity(total_bytes);
    for &(scale_bytes, s2) in parts {
        let ratio = s2 / s2_fused;
        if (ratio - 1.0).abs() < 1e-7 {
            fused.extend_from_slice(scale_bytes);
        } else {
            for &b in scale_bytes {
                fused.push(f32_to_fp8_e4m3fn(fp8_e4m3fn_to_f32(b) * ratio));
            }
        }
    }
    (fused, s2_fused)
}

/// Decode a packed NVFP4 E2M1 matrix (`[rows, cols / 2]` U8 + `[rows, cols / 16]` FP8 E4M3FN scales
/// + scalar `scale2`) into clamped FP16 bits.
pub fn dequantize_nvfp4_to_f16(
    packed_u8: &[u8],
    scale_fp8: &[u8],
    scale2: f32,
    rows: usize,
    logical_cols: usize,
) -> Result<Vec<u16>> {
    if (logical_cols % 16) != 0 {
        return Err(Sm75Error::Loader(format!(
            "NVFP4 logical_cols={logical_cols} must be a multiple of 16"
        )));
    }
    let packed_cols = logical_cols / 2;
    let g_k = logical_cols / 16;
    if packed_u8.len() < rows * packed_cols || scale_fp8.len() < rows * g_k {
        return Err(Sm75Error::Loader(format!(
            "NVFP4 buffer truncated for [{rows}, {logical_cols}]"
        )));
    }
    let mut out = Vec::with_capacity(rows * logical_cols);
    for r in 0..rows {
        let w_row = &packed_u8[r * packed_cols..(r + 1) * packed_cols];
        let sc_row = &scale_fp8[r * g_k..(r + 1) * g_k];
        for (byte_idx, &packed) in w_row.iter().enumerate() {
            let scale = fp8_e4m3fn_to_f32(sc_row[(byte_idx * 2) / 16]) * scale2;
            let lo = E2M1_LUT[(packed & 0x0F) as usize] * scale;
            let hi = E2M1_LUT[(packed >> 4) as usize] * scale;
            out.push(f32_to_f16_bits_clamped(lo));
            out.push(f32_to_f16_bits_clamped(hi));
        }
    }
    Ok(out)
}

/// Compute contiguous TP shard range `[start, end)` for `rank` out of `tp` ranks.
#[inline(always)]
pub const fn tp_shard_range(total: usize, tp: usize, rank: usize) -> (usize, usize) {
    let t = if tp == 0 { 1 } else { tp };
    let r = if rank >= t { t - 1 } else { rank };
    ((total * r) / t, (total * (r + 1)) / t)
}

/// Compute alignment-preserving TP shard range `[start, end)` rounded to multiples of `align`
/// (with the final rank absorbing any remainder).
#[inline(always)]
pub const fn tp_shard_range_aligned(
    total: usize,
    tp: usize,
    rank: usize,
    align: usize,
) -> (usize, usize) {
    let t = if tp == 0 { 1 } else { tp };
    let a = if align == 0 { 1 } else { align };
    let r = if rank >= t { t - 1 } else { rank };
    let raw_s = ((total * r) / t / a) * a;
    let raw_e = if r + 1 == t {
        total
    } else {
        ((total * (r + 1)) / t / a) * a
    };
    (raw_s, raw_e)
}

/// RAII guard keeping temporary GPU source buffers alive until a single per-layer
/// `stream.synchronize()` finishes (eliminating per-tensor repack stalls with 100% Drop safety).
pub struct DeferredSyncDrop<'a> {
    stream: &'a CudaStream,
    temps: Vec<DeviceBuffer>,
    synced: bool,
}

impl<'a> DeferredSyncDrop<'a> {
    #[inline]
    pub fn new(stream: &'a CudaStream) -> Self {
        Self {
            stream,
            temps: Vec::new(),
            synced: false,
        }
    }

    #[inline]
    pub fn keep(&mut self, buf: DeviceBuffer) {
        self.temps.push(buf);
        self.synced = false;
    }

    pub fn sync_and_release(mut self) -> Result<()> {
        if !self.temps.is_empty() && !self.synced {
            self.stream.synchronize()?;
            self.synced = true;
        }
        self.temps.clear();
        Ok(())
    }
}

impl Drop for DeferredSyncDrop<'_> {
    fn drop(&mut self) {
        if !self.temps.is_empty() && !self.synced {
            let _ = self.stream.synchronize();
            self.synced = true;
        }
    }
}

/* ========================================================================= */
/* Unified GPU Weight Representations (Moved Out of spec_dflash2.rs)         */
/* ========================================================================= */

/// Optional row-major per-channel INT8 weight shadow for opt-in `SM75_INT8_CUBLASLT_PREFILL=1` (F08).
/// Strictly `None` when disabled -> 0 bytes VRAM overhead.
pub struct CublasLtInt8PerChannel {
    pub qweight_rowmajor: DeviceBuffer, // [N, K] row-major i8
    pub w_scale_ch: DeviceBuffer,       // [N] per-output-channel f32 on GPU
    pub sqnr_db: f32,
}

/// Zero-redundancy single-copy SM75 INT8 Group128 GPU weight (`[K/16, N, 16]` i8 + `[K/128, N]` f32).
/// Directly consumed by BOTH Humming `m8n8k16` (`M > 8`) and custom `W8A16`/`__dp4a` GEMV (`M <= 8`).
pub struct Int8FlatWeight {
    pub qweight_flat: DeviceBuffer,
    pub w_scale: DeviceBuffer,
    pub n: usize,
    pub k: usize,
    pub bs_is_humming_layout: bool,
    /// Per-weight Humming IMMA gate initialized at load time and atomically latched to `false`
    /// on first `SM75_ERR_UNSUPPORTED` (during warmup) so CUDA Graph capture never probes.
    pub humming_supported: AtomicBool,
    /// Per-weight Humming Stream-K (`use_stream_k = 1`) gate for skinny-N (`N <= 512 && K >= 2048`),
    /// atomically latched to `false` on `SM75_ERR_UNSUPPORTED` with instant `sk=0` retry.
    pub humming_sk_supported: AtomicBool,
    /// Optional opt-in (`SM75_INT8_CUBLASLT_PREFILL=1`) per-channel INT8 shadow for smooth `M >= 256`
    /// projections passing the `>= 38 dB` per-channel SQNR guard (F08).
    pub cublaslt_per_ch: Option<CublasLtInt8PerChannel>,
}

/// Canonical alias highlighting the SM75 Group128 layout of [`Int8FlatWeight`].
pub type Int8Group128Weight = Int8FlatWeight;

impl Int8FlatWeight {
    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.qweight_flat.len()
            + self.w_scale.len()
            + self
                .cublaslt_per_ch
                .as_ref()
                .map_or(0, |pc| pc.qweight_rowmajor.len() + pc.w_scale_ch.len())
    }
}

/// Shared quantized `lm_head_tp` reference passed from target runners to speculative drafters
/// with zero weight duplication (`Arc` over the single GPU `Int8FlatWeight`).
#[derive(Clone)]
pub struct SharedLmHeadInt8 {
    pub weight: Arc<Int8FlatWeight>,
    pub mode: LmHeadQuantMode,
}

/// Shared target `W4A16_NVFP4` embedding table borrowed by speculative drafters
/// (zero weight duplication on Muse-Glimmer / NVFP4 targets).
/// Zero-copy shared reference to a target model's replicated NVFP4 `embed_tokens` table
/// (`sm75_nvfp4_embedding_lookup_fp16`, Contract C-003/C-006 for Muse-Glimmer-1.5-30B-NVFP4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SharedTargetNvfp4Embed {
    pub w_packed_addr: usize,
    pub w_scale_fp8_addr: usize,
    pub w_scale2: f32,
    pub apply_unit_rmsnorm: bool,
    pub rms_eps: f32,
}

/// Humming-repacked ModelOpt `W4A16_NVFP4` dense linear weight (`group_size = 16`).
pub struct Nvfp4LinearWeight {
    pub repacked: DeviceBuffer,
    pub scale: DeviceBuffer,
    pub scale2: DeviceBuffer,
    pub scale2_host: f32,
    pub shape_n: usize,
    pub shape_k: usize,
}

impl Nvfp4LinearWeight {
    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.repacked.len() + self.scale.len() + self.scale2.len()
    }
}

/// Block size (`128x128`) for native Humming SM75 `FP8_E4M3` block-scaled dense linear weights.
pub const FP8_BLOCK_SIZE: usize = 128;

/// Humming-repacked native 1-byte `W8A16_FP8` (`FP8_E4M3` block `128x128`) dense linear weight.
///
/// - `repacked`: `[K/16, N*4] u32` (`N * K` bytes) produced by `sm75_humming_repack_weight(weight_bits = 8)`.
/// - `scale_f32`: `[K/128, N/128] f32` row-major contiguous pure transpose of checkpoint `[N/128, K/128]`
///   `weight_scale_inv` (zero 8x8 permutation; matches Humming `fp8_block_128x128_fp32` bit-for-bit).
pub struct HummingFp8LinearWeight {
    pub repacked: DeviceBuffer,
    pub scale_f32: DeviceBuffer,
    pub shape_n: usize,
    pub shape_k: usize,
}

impl HummingFp8LinearWeight {
    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.repacked.len() + self.scale_f32.len()
    }
}

/// Unified dense linear weight representation supporting FP16, W8A8 (`Int8Group128`), and `W8A16`.
pub enum DenseLinearWeight {
    Fp16(DeviceBuffer),
    Int8W8A8(Arc<Int8FlatWeight>),
    Int8W8A16(Arc<Int8FlatWeight>),
}

impl DenseLinearWeight {
    #[inline(always)]
    pub fn is_w8a8(&self) -> bool {
        matches!(self, Self::Int8W8A8(_))
    }

    #[inline(always)]
    pub fn is_w8a16(&self) -> bool {
        matches!(self, Self::Int8W8A16(_))
    }

    #[inline(always)]
    pub fn is_fp16(&self) -> bool {
        matches!(self, Self::Fp16(_))
    }

    #[inline(always)]
    pub fn is_int8(&self) -> bool {
        matches!(self, Self::Int8W8A8(_) | Self::Int8W8A16(_))
    }

    #[inline(always)]
    pub fn as_int8_flat(&self) -> Option<&Int8FlatWeight> {
        match self {
            Self::Int8W8A8(w) | Self::Int8W8A16(w) => Some(w.as_ref()),
            Self::Fp16(_) => None,
        }
    }

    #[inline(always)]
    pub fn raw_weight_ptr(&self) -> *const c_void {
        match self {
            Self::Fp16(buf) => buf.as_ptr(),
            Self::Int8W8A8(w) | Self::Int8W8A16(w) => w.qweight_flat.as_ptr(),
        }
    }

    #[inline]
    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Fp16(buf) => buf.len(),
            Self::Int8W8A8(w) | Self::Int8W8A16(w) => w.vram_bytes(),
        }
    }

    #[inline]
    pub fn as_shared_lm_head(&self) -> Option<SharedLmHeadInt8> {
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
    pub fn shared_int8_view(&self) -> Option<SharedLmHeadInt8> {
        self.as_shared_lm_head()
    }
}

/// Aggregated load-time INT8 quantization telemetry for Rank-0 structured summary logging.
#[derive(Debug, Clone)]
pub struct Int8QuantSummary {
    pub quantized_tensors: usize,
    pub w8a16_tensors: usize,
    pub fp16_fallback_tensors: usize,
    pub sqnr_count: usize,
    pub sqnr_sum_db: f64,
    pub min_sqnr_db: f32,
    pub saved_vram_bytes: u64,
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
    pub fn record_quantized(&mut self, is_w8a16: bool, sqnr_db: f32, saved_bytes: u64) {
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

    pub fn record_fallback(&mut self) {
        self.fp16_fallback_tensors += 1;
    }

    pub fn merge(&mut self, other: &Self) {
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
    pub fn min_sqnr_db_reported(&self) -> f32 {
        if self.min_sqnr_db.is_finite() {
            self.min_sqnr_db
        } else {
            0.0
        }
    }

    #[inline]
    pub fn mean_sqnr_db_reported(&self) -> f32 {
        if self.sqnr_count > 0 {
            (self.sqnr_sum_db / self.sqnr_count as f64) as f32
        } else {
            0.0
        }
    }

    #[inline]
    pub fn saved_vram_mib(&self) -> f64 {
        (self.saved_vram_bytes as f64) / (1024.0 * 1024.0)
    }
}

/// Raw sliced host weight preserving exact checkpoint BF16/FP16/FP32 (including direct
/// FP8 -> FP32 dequantized slices, F01) for direct online INT8 quantization without intermediate
/// FP16 clamping or GPU double-upload.
pub enum SlicedWeightHost {
    Bf16(Vec<u16>),
    Fp16(Vec<u16>),
    Fp32(Vec<f32>),
}

impl SlicedWeightHost {
    pub fn into_f16_vec(self) -> Vec<u16> {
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

    pub fn into_f32_vec(self) -> Vec<f32> {
        match self {
            Self::Fp32(v) => v,
            Self::Bf16(v) => v.into_par_iter().map(bf16_bits_to_f32).collect(),
            Self::Fp16(v) => v.into_par_iter().map(f16_bits_to_f32).collect(),
        }
    }

    pub fn concat(a: Self, b: Self) -> Self {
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

    pub fn quantize_int8_g128(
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
    pub fn quantize_per_channel_i8(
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

    pub fn max_row_l2_norm(&self, rows: usize, cols: usize) -> f32 {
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

/* ========================================================================= */
/* Device Upload & Safetensors Decode / Slicing / Quantization Helpers       */
/* ========================================================================= */

pub fn upload_bytes(runtime: &Arc<CudaRuntime>, bytes: &[u8]) -> Result<DeviceBuffer> {
    let mut buf = runtime.alloc_device(bytes.len().max(16))?;
    if !bytes.is_empty() {
        buf.copy_from_host(bytes)?;
    }
    Ok(buf)
}

pub fn upload_f16(runtime: &Arc<CudaRuntime>, vals: &[u16]) -> Result<DeviceBuffer> {
    upload_bytes(runtime, bytemuck::cast_slice(vals))
}

pub fn upload_f32(runtime: &Arc<CudaRuntime>, vals: &[f32]) -> Result<DeviceBuffer> {
    upload_bytes(runtime, bytemuck::cast_slice(vals))
}

pub fn read_scalar_f32(inspector: &RealCheckpointInspector, name: &str) -> Result<f32> {
    let (vals, _) = inspector.read_tensor_as_f32(name)?;
    vals.first()
        .copied()
        .ok_or_else(|| Sm75Error::Loader(format!("scalar tensor '{name}' is empty")))
}

pub fn read_scalar_f32_with_prefetch(
    inspector: &RealCheckpointInspector,
    name: &str,
    prefetched: Option<&PrefetchedLayerRaw>,
) -> Result<f32> {
    if let Some(pf) = prefetched {
        if let Some(t) = pf.get(name) {
            let vals = decode_scale_bytes_to_f32(&t.bytes, t.dtype, name)?;
            return Ok(vals.first().copied().unwrap_or(1.0));
        }
    }
    let (s2_vals, _) = inspector.read_tensor_as_f32_any(name)?;
    Ok(s2_vals.first().copied().unwrap_or(1.0))
}

pub fn read_i64_vec(inspector: &RealCheckpointInspector, name: &str) -> Result<Vec<i64>> {
    let (raw, meta) = inspector.read_tensor_bytes(name)?;
    match meta.dtype {
        SafeDType::I64 => Ok(raw
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect()),
        SafeDType::I32 => Ok(raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
            .collect()),
        SafeDType::U32 => Ok(raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
            .collect()),
        other => Err(Sm75Error::Loader(format!(
            "metadata tensor '{name}' has dtype {:?}, expected I64/I32/U32",
            other
        ))),
    }
}

pub fn read_fp8_scale_info(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
    rows: usize,
    cols: usize,
) -> Result<(Vec<f32>, usize, usize, usize)> {
    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    let scale_name = inspector.resolve_first_present(&[
        &format!("{stem}.weight_scale_inv"),
        &format!("{stem}.weight_scale"),
    ]);
    let Some(sname) = scale_name else {
        return Ok((vec![1.0f32], 1, rows.max(1), cols.max(1)));
    };
    let (vals, shape) = inspector.read_tensor_as_f32(&sname)?;
    if vals.len() <= 1 {
        let s = vals.first().copied().unwrap_or(1.0);
        return Ok((vec![s], 1, rows.max(1), cols.max(1)));
    }
    if shape.len() == 2 {
        let sr = shape[0].max(1);
        let sc = shape[1].max(1);
        let br = rows.div_ceil(sr).max(1);
        let bc = cols.div_ceil(sc).max(1);
        return Ok((vals, sc, br, bc));
    }
    if shape.len() == 1 && shape[0] == rows {
        return Ok((vals, 1, 1, cols.max(1)));
    }
    Ok((vec![vals[0]], 1, rows.max(1), cols.max(1)))
}

/// Resolve the first existing tensor name among `candidates` or return a descriptive error.
pub fn resolve_required(
    inspector: &RealCheckpointInspector,
    candidates: &[String],
    label: &str,
) -> Result<String> {
    let refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
    inspector.resolve_first_present(&refs).ok_or_else(|| {
        Sm75Error::Loader(format!(
            "missing required {label} tensor; tried: {}",
            refs.join(", ")
        ))
    })
}

/// Decode a raw BF16/F16/F32 byte slice of `num_elems` elements into clamped FP16 bits.
pub fn decode_raw_slice_f16(
    raw: &[u8],
    dtype: SafeDType,
    num_elems: usize,
    tensor_name: &str,
) -> Result<Vec<u16>> {
    let mut out = Vec::with_capacity(num_elems);
    match dtype {
        SafeDType::BF16 => {
            let expected = num_elems * 2;
            if raw.len() < expected {
                return Err(Sm75Error::Loader(format!(
                    "BF16 tensor '{tensor_name}' slice {} B < expected {expected} B",
                    raw.len()
                )));
            }
            for chunk in raw[..expected].chunks_exact(2) {
                let v = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                out.push(f32_to_f16_bits_clamped(v));
            }
        }
        SafeDType::F16 => {
            let expected = num_elems * 2;
            if raw.len() < expected {
                return Err(Sm75Error::Loader(format!(
                    "F16 tensor '{tensor_name}' slice {} B < expected {expected} B",
                    raw.len()
                )));
            }
            for chunk in raw[..expected].chunks_exact(2) {
                out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        SafeDType::F32 => {
            let expected = num_elems * 4;
            if raw.len() < expected {
                return Err(Sm75Error::Loader(format!(
                    "F32 tensor '{tensor_name}' slice {} B < expected {expected} B",
                    raw.len()
                )));
            }
            for chunk in raw[..expected].chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(f32_to_f16_bits_clamped(v));
            }
        }
        other => {
            return Err(Sm75Error::Loader(format!(
                "unsupported raw slice dtype {:?} for '{tensor_name}'",
                other
            )));
        }
    }
    Ok(out)
}

/// Decode one or more row ranges `[start..end)` of a `>= 2D` tensor into exact FP16 bits.
pub fn decode_rows_f16(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
    row_ranges: &[(usize, usize)],
) -> Result<(Vec<u16>, usize, usize)> {
    let (raw, meta) = inspector.read_tensor_bytes(weight_name)?;
    if meta.shape.len() < 2 {
        return Err(Sm75Error::Loader(format!(
            "tensor '{weight_name}' expected >=2D, got {:?}",
            meta.shape
        )));
    }
    let total_rows = meta.shape[0];
    let packed_cols: usize = meta.shape[1..].iter().product();
    let logical_cols = if meta.dtype == SafeDType::U8 {
        packed_cols * 2
    } else {
        packed_cols
    };
    let out_rows: usize = row_ranges.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
    for &(s, e) in row_ranges {
        if s > e || e > total_rows {
            return Err(Sm75Error::Loader(format!(
                "row slice [{s}..{e}] out of bounds for '{weight_name}' rows={total_rows}"
            )));
        }
    }

    let mut out = Vec::with_capacity(out_rows * logical_cols);
    match meta.dtype {
        SafeDType::BF16 => {
            for &(s, e) in row_ranges {
                let bytes = &raw[s * packed_cols * 2..e * packed_cols * 2];
                for chunk in bytes.chunks_exact(2) {
                    let v = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                    out.push(f32_to_f16_bits_clamped(v));
                }
            }
        }
        SafeDType::F16 => {
            for &(s, e) in row_ranges {
                let bytes = &raw[s * packed_cols * 2..e * packed_cols * 2];
                for chunk in bytes.chunks_exact(2) {
                    out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
        }
        SafeDType::F32 => {
            for &(s, e) in row_ranges {
                let bytes = &raw[s * packed_cols * 4..e * packed_cols * 4];
                for chunk in bytes.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    out.push(f32_to_f16_bits_clamped(v));
                }
            }
        }
        SafeDType::F8E4M3 => {
            let (scales, scale_cols, br, bc) =
                read_fp8_scale_info(inspector, weight_name, total_rows, logical_cols)?;
            for &(s, e) in row_ranges {
                for r in s..e {
                    let sr = r / br;
                    let row_bytes = &raw[r * logical_cols..(r + 1) * logical_cols];
                    for (c, &b) in row_bytes.iter().enumerate() {
                        let sc = c / bc;
                        let scale = scales[sr * scale_cols + sc];
                        out.push(f32_to_f16_bits_clamped(fp8_e4m3fn_to_f32(b) * scale));
                    }
                }
            }
        }
        SafeDType::U8 => {
            let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
            let (sc_bytes, _) = inspector.read_tensor_bytes(&format!("{stem}.weight_scale"))?;
            let s2 = read_scalar_f32(inspector, &format!("{stem}.weight_scale_2"))?;
            let g_k = logical_cols / 16;
            for &(s, e) in row_ranges {
                for r in s..e {
                    let w_row = &raw[r * packed_cols..(r + 1) * packed_cols];
                    let sc_row = &sc_bytes[r * g_k..(r + 1) * g_k];
                    for (byte_idx, &packed) in w_row.iter().enumerate() {
                        let scale = fp8_e4m3fn_to_f32(sc_row[(byte_idx * 2) / 16]) * s2;
                        let lo = E2M1_LUT[(packed & 0x0F) as usize] * scale;
                        let hi = E2M1_LUT[(packed >> 4) as usize] * scale;
                        out.push(f32_to_f16_bits_clamped(lo));
                        out.push(f32_to_f16_bits_clamped(hi));
                    }
                }
            }
        }
        other => {
            return Err(Sm75Error::Loader(format!(
                "unsupported weight dtype {:?} for '{weight_name}'",
                other
            )));
        }
    }
    Ok((out, out_rows, logical_cols))
}

/// Decode column slice `[col_start..col_end)` of a 2D tensor into exact FP16 bits.
pub fn decode_cols_f16(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
    col_start: usize,
    col_end: usize,
) -> Result<(Vec<u16>, usize, usize)> {
    let (raw, meta) = inspector.read_tensor_bytes(weight_name)?;
    if meta.shape.len() != 2 {
        return Err(Sm75Error::Loader(format!(
            "tensor '{weight_name}' expected 2D, got {:?}",
            meta.shape
        )));
    }
    let rows = meta.shape[0];
    let packed_cols = meta.shape[1];
    let logical_cols = if meta.dtype == SafeDType::U8 {
        packed_cols * 2
    } else {
        packed_cols
    };
    if col_start > col_end || col_end > logical_cols {
        return Err(Sm75Error::Loader(format!(
            "col slice [{col_start}..{col_end}] out of bounds for '{weight_name}' cols={logical_cols}"
        )));
    }
    let out_cols = col_end - col_start;
    let mut out = Vec::with_capacity(rows * out_cols);

    match meta.dtype {
        SafeDType::BF16 => {
            for r in 0..rows {
                let row_off = r * logical_cols * 2;
                let sl = &raw[row_off + col_start * 2..row_off + col_end * 2];
                for chunk in sl.chunks_exact(2) {
                    let v = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                    out.push(f32_to_f16_bits_clamped(v));
                }
            }
        }
        SafeDType::F16 => {
            for r in 0..rows {
                let row_off = r * logical_cols * 2;
                let sl = &raw[row_off + col_start * 2..row_off + col_end * 2];
                for chunk in sl.chunks_exact(2) {
                    out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
        }
        SafeDType::F32 => {
            for r in 0..rows {
                let row_off = r * logical_cols * 4;
                let sl = &raw[row_off + col_start * 4..row_off + col_end * 4];
                for chunk in sl.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    out.push(f32_to_f16_bits_clamped(v));
                }
            }
        }
        SafeDType::F8E4M3 => {
            let (scales, scale_cols, br, bc) =
                read_fp8_scale_info(inspector, weight_name, rows, logical_cols)?;
            for r in 0..rows {
                let sr = r / br;
                let row_off = r * logical_cols;
                for c in col_start..col_end {
                    let sc = c / bc;
                    let scale = scales[sr * scale_cols + sc];
                    out.push(f32_to_f16_bits_clamped(
                        fp8_e4m3fn_to_f32(raw[row_off + c]) * scale,
                    ));
                }
            }
        }
        SafeDType::U8 => {
            if col_start % 2 != 0 || col_end % 2 != 0 {
                return Err(Sm75Error::Loader(format!(
                    "NVFP4 col slice [{col_start}..{col_end}] must be even for '{weight_name}'"
                )));
            }
            let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
            let (sc_bytes, _) = inspector.read_tensor_bytes(&format!("{stem}.weight_scale"))?;
            let s2 = read_scalar_f32(inspector, &format!("{stem}.weight_scale_2"))?;
            let g_k = logical_cols / 16;
            for r in 0..rows {
                let w_row = &raw[r * packed_cols..(r + 1) * packed_cols];
                let sc_row = &sc_bytes[r * g_k..(r + 1) * g_k];
                for byte_idx in (col_start / 2)..(col_end / 2) {
                    let packed = w_row[byte_idx];
                    let scale = fp8_e4m3fn_to_f32(sc_row[(byte_idx * 2) / 16]) * s2;
                    let lo = E2M1_LUT[(packed & 0x0F) as usize] * scale;
                    let hi = E2M1_LUT[(packed >> 4) as usize] * scale;
                    out.push(f32_to_f16_bits_clamped(lo));
                    out.push(f32_to_f16_bits_clamped(hi));
                }
            }
        }
        other => {
            return Err(Sm75Error::Loader(format!(
                "unsupported weight dtype {:?} for '{weight_name}'",
                other
            )));
        }
    }
    Ok((out, rows, out_cols))
}

/// Load an entire 1D or 2D tensor into FP16 device memory.
pub fn load_full_f16(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    name: &str,
) -> Result<(DeviceBuffer, Vec<usize>)> {
    let meta = inspector
        .tensor_meta(name)
        .ok_or_else(|| Sm75Error::Loader(format!("missing tensor '{name}' in checkpoint")))?;
    if meta.shape.len() == 1 {
        let (vals, shape) = inspector.read_tensor_as_f16(name)?;
        return Ok((upload_f16(runtime, &vals)?, shape));
    }
    let rows = meta.shape[0];
    let (vals, out_r, out_c) = decode_rows_f16(inspector, name, &[(0, rows)])?;
    Ok((upload_f16(runtime, &vals)?, vec![out_r, out_c]))
}

/// Alias for [`load_full_f16`]: load any Safetensors tensor directly into FP16 device memory.
#[inline]
pub fn load_fp16_from_safetensors(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    name: &str,
) -> Result<(DeviceBuffer, Vec<usize>)> {
    load_full_f16(inspector, runtime, name)
}

/// Load any Safetensors tensor directly into FP32 device memory.
pub fn load_fp32_from_safetensors(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    name: &str,
) -> Result<(DeviceBuffer, Vec<usize>)> {
    let (vals, shape) = inspector.read_tensor_as_f32(name)?;
    Ok((upload_f32(runtime, &vals)?, shape))
}

/// Load a 1D 0-centered RMSNorm weight with `+1.0f32` pre-added in FP32 and uploaded as FP16.
pub fn load_full_f16_plus_one(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    name: &str,
) -> Result<(DeviceBuffer, Vec<usize>)> {
    let (vals, shape) = inspector.read_tensor_as_f32(name)?;
    let f16 = f32_add_unit_offset_to_f16(&vals);
    Ok((upload_f16(runtime, &f16)?, shape))
}

/// Slice one or more row ranges `[start..end)` from a `>= 2D` checkpoint tensor preserving raw
/// BF16/FP16 bits or exact FP32 (direct FP8 -> FP32 without intermediate FP16 clamping, F01).
pub fn decode_rows_host(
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
pub fn decode_cols_host(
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

/// Read an entire 2D tensor preserving raw BF16/FP16/FP32 bits.
pub fn decode_full_2d_host(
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

/// Returns `true` when `tensor_name` is a smooth projection eligible for opt-in F08 cuBLASLt INT8 prefill.
#[inline]
pub fn is_smooth_cublaslt_int8_proj(tensor_name: &str) -> bool {
    let lower = tensor_name.to_ascii_lowercase();
    lower.contains("qkv")
        || lower.contains("gate_up")
        || lower.contains("in_proj_qkvz")
        || lower.contains("q_proj")
        || lower.contains("gate_proj")
        || lower.contains("up_proj")
}

/// Returns `true` for Qwen4 dense layers eligible for `cublasLt` INT8 Prefill (`T >= 32`):
/// QKV / O / Shared Expert / GDN projections (strictly excluding router, indexer, embed, lm_head, HC).
#[inline]
pub fn is_qwen4_cublaslt_dense_proj(tensor_name: &str) -> bool {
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

/// Build an optional F08 per-channel cuBLASLt INT8 weight shadow strictly when opt-in
/// `SM75_INT8_CUBLASLT_PREFILL=1` is active on smooth projections passing SQNR >= 38 dB.
pub fn maybe_build_cublaslt_per_ch(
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

/// Online-quantize a dense projection into single-copy SM75 flat INT8 Group128 (or keep FP16 when
/// `--dense-quant fp16`, blocked by `should_never_quantize_tensor`, or `sqnr_db < int8_sqnr_min_db`).
#[allow(clippy::too_many_arguments)]
pub fn quantize_and_upload_dense_weight(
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
            has_humming_int8 && qw.bs_is_humming_layout && qw.n <= 512 && qw.k >= 2048,
        ),
        cublaslt_per_ch,
    });
    if is_w8a16 {
        Ok(DenseLinearWeight::Int8W8A16(flat))
    } else {
        Ok(DenseLinearWeight::Int8W8A8(flat))
    }
}

/// Variant of [`quantize_and_upload_dense_weight`] allowing architecture-specific cuBLASLt
/// per-channel INT8 shadow attachment (e.g. Qwen4's `is_qwen4_cublaslt_dense_proj` filter).
#[allow(clippy::too_many_arguments)]
pub fn quantize_and_upload_dense_weight_with_cublaslt_filter<F>(
    runtime: &Arc<CudaRuntime>,
    tensor_name: &str,
    host: SlicedWeightHost,
    n: usize,
    k: usize,
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    enable_cublaslt_shadow: bool,
    cublaslt_proj_filter: F,
    rank: u32,
    summary: &mut Int8QuantSummary,
) -> Result<DenseLinearWeight>
where
    F: FnOnce(&str) -> bool,
{
    let pc_host = if dense_quant != DenseQuantMode::Fp16
        && enable_cublaslt_shadow
        && cublaslt_proj_filter(tensor_name)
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
        summary,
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

/// Online-quantize `lm_head_tp` according to `--lm-head-quant` (strict default `W8A16`) with
/// alignment and SQNR auto-fallback guard.
#[allow(clippy::too_many_arguments)]
pub fn quantize_and_upload_lm_head_weight(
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
            has_humming_int8 && qw.bs_is_humming_layout && qw.n <= 512 && qw.k >= 2048,
        ),
        cublaslt_per_ch: None,
    });
    match lm_head_quant {
        LmHeadQuantMode::W8A16 => Ok(DenseLinearWeight::Int8W8A16(flat)),
        LmHeadQuantMode::Int8Group128 => Ok(DenseLinearWeight::Int8W8A8(flat)),
        LmHeadQuantMode::Fp16 => unreachable!(),
    }
}

/// High-level Safetensors loader for a full or TP-sharded dense linear projection (`RowShard`,
/// `ColShard`, or `Replicated`), applying online INT8 Group128 quantization + SQNR guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearShardSpec {
    /// Load full unsharded `[N, K]` matrix.
    Replicated,
    /// Column-parallel projection (split output rows `[row_start..row_end)`).
    RowSlice { row_start: usize, row_end: usize },
    /// Row-parallel projection (split input columns `[col_start..col_end)`).
    ColSlice { col_start: usize, col_end: usize },
}

#[allow(clippy::too_many_arguments)]
pub fn load_linear_weight(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    weight_name: &str,
    shard: LinearShardSpec,
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    summary: &mut Int8QuantSummary,
) -> Result<(DenseLinearWeight, usize, usize)> {
    let (host, n, k) = match shard {
        LinearShardSpec::Replicated => decode_full_2d_host(inspector, weight_name)?,
        LinearShardSpec::RowSlice { row_start, row_end } => {
            decode_rows_host(inspector, weight_name, &[(row_start, row_end)])?
        }
        LinearShardSpec::ColSlice { col_start, col_end } => {
            decode_cols_host(inspector, weight_name, col_start, col_end)?
        }
    };
    let w = quantize_and_upload_dense_weight(
        runtime,
        weight_name,
        host,
        n,
        k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        summary,
    )?;
    Ok((w, n, k))
}

/* ========================================================================= */
/* ModelOpt NVFP4 Slicing, Scale Transform & Humming SM75 Repack Helpers     */
/* ========================================================================= */

/// Return `true` when checkpoint contains complete ModelOpt NVFP4 tensors for `stem`.
#[inline]
pub fn has_nvfp4_stem(inspector: &RealCheckpointInspector, stem: &str) -> bool {
    inspector.has_tensor(&format!("{stem}.weight"))
        && inspector.has_tensor(&format!("{stem}.weight_scale"))
        && inspector.has_tensor(&format!("{stem}.weight_scale_2"))
}

/// Slice `[row_start..row_end)` from a 2D ModelOpt NVFP4 projection (`weight`, `weight_scale`, `weight_scale_2`).
pub fn slice_nvfp4_rows_with_prefetch(
    inspector: &RealCheckpointInspector,
    stem: &str,
    row_start: usize,
    row_end: usize,
    prefetched: Option<&PrefetchedLayerRaw>,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize)> {
    let w_name = format!("{stem}.weight");
    let s_name = format!("{stem}.weight_scale");
    let s2_name = format!("{stem}.weight_scale_2");
    let (w_bytes, w_dtype, w_shape) =
        inspector.read_tensor_bytes_with_prefetch(&w_name, prefetched)?;
    let (s_bytes, _, _) = inspector.read_tensor_bytes_with_prefetch(&s_name, prefetched)?;
    let s2 = read_scalar_f32_with_prefetch(inspector, &s2_name, prefetched)?;
    if w_shape.len() != 2 || w_dtype != SafeDType::U8 {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: expected 2D U8 NVFP4 packed tensor, got {:?} {:?}",
            w_dtype, w_shape
        )));
    }
    let total_rows = w_shape[0];
    let packed_k = w_shape[1];
    let shape_k = packed_k * 2;
    let groups_k = shape_k / 16;
    if row_start > row_end || row_end > total_rows {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: row slice [{row_start}..{row_end}) out of bounds for rows={total_rows}"
        )));
    }
    let w_end_b = row_end * packed_k;
    let s_end_b = row_end * groups_k;
    if w_end_b > w_bytes.len() || s_end_b > s_bytes.len() {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: NVFP4 byte slice overflow (w {} > {}, s {} > {})",
            w_end_b,
            w_bytes.len(),
            s_end_b,
            s_bytes.len()
        )));
    }
    let w_slice = w_bytes[row_start * packed_k..w_end_b].to_vec();
    let s_slice = s_bytes[row_start * groups_k..s_end_b].to_vec();
    Ok((w_slice, s_slice, s2, shape_k))
}

#[inline]
pub fn slice_nvfp4_rows(
    inspector: &RealCheckpointInspector,
    stem: &str,
    row_start: usize,
    row_end: usize,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize)> {
    slice_nvfp4_rows_with_prefetch(inspector, stem, row_start, row_end, None)
}

/// Slice `[col_start..col_end)` (both multiples of 16) from a 2D ModelOpt NVFP4 projection.
pub fn slice_nvfp4_cols_with_prefetch(
    inspector: &RealCheckpointInspector,
    stem: &str,
    col_start: usize,
    col_end: usize,
    prefetched: Option<&PrefetchedLayerRaw>,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize)> {
    let w_name = format!("{stem}.weight");
    let s_name = format!("{stem}.weight_scale");
    let s2_name = format!("{stem}.weight_scale_2");
    let (w_bytes, w_dtype, w_shape) =
        inspector.read_tensor_bytes_with_prefetch(&w_name, prefetched)?;
    let (s_bytes, _, _) = inspector.read_tensor_bytes_with_prefetch(&s_name, prefetched)?;
    let s2 = read_scalar_f32_with_prefetch(inspector, &s2_name, prefetched)?;
    if w_shape.len() != 2 || w_dtype != SafeDType::U8 {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: expected 2D U8 NVFP4 packed tensor, got {:?} {:?}",
            w_dtype, w_shape
        )));
    }
    if col_start % 16 != 0 || col_end % 16 != 0 || col_start > col_end {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: NVFP4 col slice [{col_start}..{col_end}) must be 16-aligned"
        )));
    }
    let shape_n = w_shape[0];
    let packed_k_full = w_shape[1];
    let full_k = packed_k_full * 2;
    let groups_k_full = full_k / 16;
    if col_end > full_k {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: col slice [{col_start}..{col_end}) exceeds K={full_k}"
        )));
    }
    if shape_n * packed_k_full > w_bytes.len() || shape_n * groups_k_full > s_bytes.len() {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: NVFP4 buffer shorter than expected for [{shape_n}, {full_k}]"
        )));
    }
    let p_s = col_start / 2;
    let p_e = col_end / 2;
    let g_s = col_start / 16;
    let g_e = col_end / 16;
    let p_w = p_e - p_s;
    let g_w = g_e - g_s;
    let mut w_out = Vec::with_capacity(shape_n * p_w);
    let mut s_out = Vec::with_capacity(shape_n * g_w);
    for r in 0..shape_n {
        let wr = r * packed_k_full;
        w_out.extend_from_slice(&w_bytes[wr + p_s..wr + p_e]);
        let sr = r * groups_k_full;
        s_out.extend_from_slice(&s_bytes[sr + g_s..sr + g_e]);
    }
    Ok((w_out, s_out, s2, shape_n))
}

#[inline]
pub fn slice_nvfp4_cols(
    inspector: &RealCheckpointInspector,
    stem: &str,
    col_start: usize,
    col_end: usize,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize)> {
    slice_nvfp4_cols_with_prefetch(inspector, stem, col_start, col_end, None)
}

/// Enqueue Humming SM75 NVFP4 weight repack on `stream`, keeping temporary source GPU memory
/// alive in `repack_guard` until a single batch `sync_and_release()` completes.
#[allow(clippy::too_many_arguments)]
pub fn repack_nvfp4_to_device_deferred(
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    repack_guard: &mut DeferredSyncDrop<'_>,
    packed_bytes: &[u8],
    scale_humming: &[u8],
    scale2_val: f32,
    shape_n: usize,
    shape_k: usize,
) -> Result<Nvfp4LinearWeight> {
    let expected_packed = (shape_n * shape_k) / 2;
    if packed_bytes.len() != expected_packed {
        return Err(Sm75Error::InvalidConfig(format!(
            "NVFP4 packed weight mismatch for [{shape_n}, {shape_k}]: got {} B, expected {expected_packed} B",
            packed_bytes.len()
        )));
    }
    let src_dev = upload_bytes(runtime, packed_bytes)?;
    let dst_repacked = runtime.alloc_device(expected_packed)?;
    let repack_args = Sm75HummingRepackArgs {
        src_weight: src_dev.as_ptr(),
        dst_repacked: dst_repacked.raw_mut_ptr(),
        num_experts: 1,
        shape_n: shape_n as i32,
        shape_k: shape_k as i32,
        weight_bits: 4,
    };
    unsafe {
        aot.humming_repack_weight(&repack_args, stream.raw())?;
    }
    repack_guard.keep(src_dev);
    let scale = upload_bytes(runtime, scale_humming)?;
    let scale2 = upload_f32(runtime, &[scale2_val])?;
    Ok(Nvfp4LinearWeight {
        repacked: dst_repacked,
        scale,
        scale2,
        scale2_host: scale2_val,
        shape_n,
        shape_k,
    })
}

/// Synchronously repack one NVFP4 projection onto device memory.
#[allow(clippy::too_many_arguments)]
pub fn repack_nvfp4_to_device(
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    packed_bytes: &[u8],
    scale_humming: &[u8],
    scale2_val: f32,
    shape_n: usize,
    shape_k: usize,
) -> Result<Nvfp4LinearWeight> {
    let mut guard = DeferredSyncDrop::new(stream);
    let w = repack_nvfp4_to_device_deferred(
        runtime,
        aot,
        stream,
        &mut guard,
        packed_bytes,
        scale_humming,
        scale2_val,
        shape_n,
        shape_k,
    )?;
    guard.sync_and_release()?;
    Ok(w)
}

/// Decode raw checkpoint FP8 block-scale bytes (`BF16`, `F16`, or `F32`) into `Vec<f32>`.
pub fn decode_fp8_block_scale_to_f32(
    raw: &[u8],
    dtype: SafeDType,
    num_elems: usize,
    tensor_name: &str,
) -> Result<Vec<f32>> {
    let elem_bytes = match dtype {
        SafeDType::BF16 | SafeDType::F16 => 2,
        SafeDType::F32 => 4,
        other => {
            return Err(Sm75Error::Loader(format!(
                "unsupported FP8 block scale dtype {:?} for '{tensor_name}'",
                other
            )));
        }
    };
    let expected = num_elems.saturating_mul(elem_bytes);
    if raw.len() < expected {
        return Err(Sm75Error::Loader(format!(
            "FP8 block scale '{tensor_name}' truncated: {} B < expected {expected} B",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(num_elems);
    match dtype {
        SafeDType::BF16 => {
            for chunk in raw[..expected].chunks_exact(2) {
                out.push(bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
        }
        SafeDType::F16 => {
            for chunk in raw[..expected].chunks_exact(2) {
                out.push(f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
        }
        SafeDType::F32 => {
            for chunk in raw[..expected].chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

/// Pure row-major transpose of FP8 block-128x128 weight scales from `[n_blocks, k_blocks]`
/// into `[k_blocks, n_blocks]` contiguous FP32 (matching Humming `transform_humming_weight_scale`
/// with `is_blockwise = True` — zero 8x8 permutation).
pub fn transpose_fp8_block_scales_nk_to_kn(
    scales_nk: &[f32],
    n_blocks: usize,
    k_blocks: usize,
) -> Result<Vec<f32>> {
    let expected = n_blocks.saturating_mul(k_blocks);
    if scales_nk.len() != expected {
        return Err(Sm75Error::InvalidConfig(format!(
            "FP8 block scale transpose len={} != n_blocks({n_blocks}) * k_blocks({k_blocks}) = {expected}",
            scales_nk.len()
        )));
    }
    let mut out = vec![0.0f32; expected];
    for nb in 0..n_blocks {
        let src_row = &scales_nk[nb * k_blocks..(nb + 1) * k_blocks];
        for kb in 0..k_blocks {
            out[kb * n_blocks + nb] = src_row[kb];
        }
    }
    Ok(out)
}

/// Concatenate `[n_blocks_i, k_blocks]` FP32 block scales along `N` (e.g. fused `in_proj_qkvz`,
/// `qkv_proj`, or `gate_up_proj`) and transpose once into Humming `[k_blocks, sum(n_blocks_i)]`.
pub fn concat_and_transpose_fp8_block128_scales(
    parts_nk: &[(&[f32], usize)],
    k_blocks: usize,
) -> Result<Vec<f32>> {
    let mut total_n_blocks = 0usize;
    for &(part, nb) in parts_nk {
        let expected = nb.saturating_mul(k_blocks);
        if part.len() != expected {
            return Err(Sm75Error::InvalidConfig(format!(
                "FP8 fused block scale part len={} != nb({nb}) * k_blocks({k_blocks}) = {expected}",
                part.len()
            )));
        }
        total_n_blocks = total_n_blocks.saturating_add(nb);
    }
    let mut cat_nk = Vec::with_capacity(total_n_blocks.saturating_mul(k_blocks));
    for &(part, _) in parts_nk {
        cat_nk.extend_from_slice(part);
    }
    transpose_fp8_block_scales_nk_to_kn(&cat_nk, total_n_blocks, k_blocks)
}

/// Slice raw 1-byte `F8E4M3` rows and aligned `[local_n / 128, K / 128]` FP32 block scales
/// from a block-128x128 FP8 checkpoint tensor (returning `Ok(None)` when ineligible).
pub fn slice_fp8_block128_rows(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
    row_ranges: &[(usize, usize)],
) -> Result<Option<(Vec<u8>, Vec<f32>, usize, usize)>> {
    let Some(meta) = inspector.tensor_meta(weight_name) else {
        return Ok(None);
    };
    if meta.dtype != SafeDType::F8E4M3 || meta.shape.len() != 2 || row_ranges.is_empty() {
        return Ok(None);
    }
    let full_n = meta.shape[0];
    let full_k = meta.shape[1];
    if full_n == 0
        || full_k == 0
        || (full_n % FP8_BLOCK_SIZE) != 0
        || (full_k % FP8_BLOCK_SIZE) != 0
    {
        return Ok(None);
    }
    let mut local_n = 0usize;
    for &(rs, re) in row_ranges {
        if rs >= re
            || re > full_n
            || (rs % FP8_BLOCK_SIZE) != 0
            || (re % FP8_BLOCK_SIZE) != 0
        {
            return Ok(None);
        }
        local_n = local_n.saturating_add(re - rs);
    }
    if local_n == 0 {
        return Ok(None);
    }

    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    let Some(scale_name) = inspector.resolve_first_present(&[
        &format!("{stem}.weight_scale_inv"),
        &format!("{stem}.weight_scale"),
        &format!("{stem}.scale_inv"),
    ]) else {
        return Ok(None);
    };
    let Some(s_meta) = inspector.tensor_meta(&scale_name) else {
        return Ok(None);
    };
    let full_nb = full_n / FP8_BLOCK_SIZE;
    let full_kb = full_k / FP8_BLOCK_SIZE;
    if s_meta.shape != [full_nb, full_kb] {
        return Ok(None);
    }
    if !matches!(s_meta.dtype, SafeDType::BF16 | SafeDType::F16 | SafeDType::F32) {
        return Ok(None);
    }

    let (w_raw, _) = inspector.read_tensor_bytes(weight_name)?;
    if w_raw.len() < full_n.saturating_mul(full_k) {
        return Err(Sm75Error::Loader(format!(
            "FP8 weight '{weight_name}' truncated: {} B < expected {} B",
            w_raw.len(),
            full_n * full_k
        )));
    }
    let (s_raw, _) = inspector.read_tensor_bytes(&scale_name)?;
    let s_all_f32 = decode_fp8_block_scale_to_f32(&s_raw, s_meta.dtype, full_nb * full_kb, &scale_name)?;

    let mut w_out = Vec::with_capacity(local_n * full_k);
    let mut s_nk_out = Vec::with_capacity((local_n / FP8_BLOCK_SIZE) * full_kb);
    for &(rs, re) in row_ranges {
        w_out.extend_from_slice(&w_raw[rs * full_k..re * full_k]);
        let sr0 = rs / FP8_BLOCK_SIZE;
        let sr1 = re / FP8_BLOCK_SIZE;
        s_nk_out.extend_from_slice(&s_all_f32[sr0 * full_kb..sr1 * full_kb]);
    }
    Ok(Some((w_out, s_nk_out, local_n, full_k)))
}

/// Slice raw 1-byte `F8E4M3` columns `[col_start..col_end)` and aligned `[local_k / 128, N / 128]`
/// transposed FP32 block scales from a block-128x128 FP8 checkpoint tensor (returning `Ok(None)`
/// when ineligible).
pub fn slice_fp8_block128_cols(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
    col_start: usize,
    col_end: usize,
) -> Result<Option<(Vec<u8>, Vec<f32>, usize, usize)>> {
    let Some(meta) = inspector.tensor_meta(weight_name) else {
        return Ok(None);
    };
    if meta.dtype != SafeDType::F8E4M3 || meta.shape.len() != 2 {
        return Ok(None);
    }
    let full_n = meta.shape[0];
    let full_k = meta.shape[1];
    if full_n == 0
        || full_k == 0
        || (full_n % FP8_BLOCK_SIZE) != 0
        || (full_k % FP8_BLOCK_SIZE) != 0
        || col_start >= col_end
        || col_end > full_k
        || (col_start % FP8_BLOCK_SIZE) != 0
        || (col_end % FP8_BLOCK_SIZE) != 0
    {
        return Ok(None);
    }

    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    let Some(scale_name) = inspector.resolve_first_present(&[
        &format!("{stem}.weight_scale_inv"),
        &format!("{stem}.weight_scale"),
        &format!("{stem}.scale_inv"),
    ]) else {
        return Ok(None);
    };
    let Some(s_meta) = inspector.tensor_meta(&scale_name) else {
        return Ok(None);
    };
    let full_nb = full_n / FP8_BLOCK_SIZE;
    let full_kb = full_k / FP8_BLOCK_SIZE;
    if s_meta.shape != [full_nb, full_kb] {
        return Ok(None);
    }
    if !matches!(s_meta.dtype, SafeDType::BF16 | SafeDType::F16 | SafeDType::F32) {
        return Ok(None);
    }

    let (w_raw, _) = inspector.read_tensor_bytes(weight_name)?;
    if w_raw.len() < full_n.saturating_mul(full_k) {
        return Err(Sm75Error::Loader(format!(
            "FP8 weight '{weight_name}' truncated: {} B < expected {} B",
            w_raw.len(),
            full_n * full_k
        )));
    }
    let (s_raw, _) = inspector.read_tensor_bytes(&scale_name)?;
    let s_all_f32 = decode_fp8_block_scale_to_f32(&s_raw, s_meta.dtype, full_nb * full_kb, &scale_name)?;

    let local_k = col_end - col_start;
    let local_kb = local_k / FP8_BLOCK_SIZE;
    let kb_start = col_start / FP8_BLOCK_SIZE;
    let kb_end = col_end / FP8_BLOCK_SIZE;

    let w_out = if col_start == 0 && local_k == full_k {
        w_raw[..full_n * full_k].to_vec()
    } else {
        let mut buf = Vec::with_capacity(full_n * local_k);
        for r in 0..full_n {
            let row_off = r * full_k;
            buf.extend_from_slice(&w_raw[row_off + col_start..row_off + col_end]);
        }
        buf
    };

    let mut s_nk_out = Vec::with_capacity(full_nb * local_kb);
    for nb in 0..full_nb {
        let s_row_off = nb * full_kb;
        s_nk_out.extend_from_slice(&s_all_f32[s_row_off + kb_start..s_row_off + kb_end]);
    }
    let s_kn_out = transpose_fp8_block_scales_nk_to_kn(&s_nk_out, full_nb, local_kb)?;
    Ok(Some((w_out, s_kn_out, full_n, local_k)))
}

/// Enqueue Humming SM75 `FP8_E4M3` (`weight_bits = 8`) weight repack on `stream`, keeping
/// temporary source GPU memory alive in `repack_guard` until one per-layer `sync_and_release()`.
#[allow(clippy::too_many_arguments)]
pub fn enqueue_humming_fp8_repack_deferred(
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    repack_guard: &mut DeferredSyncDrop<'_>,
    raw_fp8_bytes: &[u8],
    scale_kn_f32: &[f32],
    shape_n: usize,
    shape_k: usize,
) -> Result<HummingFp8LinearWeight> {
    if shape_n == 0
        || shape_k == 0
        || (shape_n % FP8_BLOCK_SIZE) != 0
        || (shape_k % FP8_BLOCK_SIZE) != 0
    {
        return Err(Sm75Error::InvalidConfig(format!(
            "Humming FP8 shape [{shape_n}, {shape_k}] must be non-zero multiples of {FP8_BLOCK_SIZE}"
        )));
    }
    let expected_bytes = shape_n.saturating_mul(shape_k);
    if raw_fp8_bytes.len() != expected_bytes {
        return Err(Sm75Error::InvalidConfig(format!(
            "Humming FP8 weight len mismatch for [{shape_n}, {shape_k}]: got {} B, expected {expected_bytes} B",
            raw_fp8_bytes.len()
        )));
    }
    let expected_scales = (shape_k / FP8_BLOCK_SIZE).saturating_mul(shape_n / FP8_BLOCK_SIZE);
    if scale_kn_f32.len() != expected_scales {
        return Err(Sm75Error::InvalidConfig(format!(
            "Humming FP8 scale len mismatch for [{shape_n}, {shape_k}]: got {}, expected {expected_scales}",
            scale_kn_f32.len()
        )));
    }
    let src_dev = upload_bytes(runtime, raw_fp8_bytes)?;
    let dst_repacked = runtime.alloc_device(expected_bytes)?;
    let repack_args = Sm75HummingRepackArgs {
        src_weight: src_dev.as_ptr(),
        dst_repacked: dst_repacked.raw_mut_ptr(),
        num_experts: 1,
        shape_n: shape_n as i32,
        shape_k: shape_k as i32,
        weight_bits: 8,
    };
    unsafe {
        aot.humming_repack_weight(&repack_args, stream.raw())?;
    }
    repack_guard.keep(src_dev);
    let scale_f32 = upload_f32(runtime, scale_kn_f32)?;
    Ok(HummingFp8LinearWeight {
        repacked: dst_repacked,
        scale_f32,
        shape_n,
        shape_k,
    })
}

/// CPU-prepare fused NVFP4 `[gate_proj, up_proj]` rows `[row_start..row_end)` with shared `s2_fused`
/// and Humming scale transform (zero CUDA sync).
pub fn prep_fused_nvfp4_gate_up(
    inspector: &RealCheckpointInspector,
    gate_stem: &str,
    up_stem: &str,
    row_start: usize,
    row_end: usize,
    prefetched: Option<&PrefetchedLayerRaw>,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize, usize)> {
    let (gw, gs, gs2, k_dim) =
        slice_nvfp4_rows_with_prefetch(inspector, gate_stem, row_start, row_end, prefetched)?;
    let (uw, us, us2, _) =
        slice_nvfp4_rows_with_prefetch(inspector, up_stem, row_start, row_end, prefetched)?;
    let mut packed = Vec::with_capacity(gw.len() + uw.len());
    packed.extend_from_slice(&gw);
    packed.extend_from_slice(&uw);
    let (fused_scales, s2_fused) = fuse_nvfp4_w13_scales(&gs, gs2, &us, us2);
    let shape_n = (row_end - row_start) * 2;
    let scale_humming = transform_humming_nvfp4_weight_scale(&fused_scales, shape_n, k_dim / 16)?;
    Ok((packed, scale_humming, s2_fused, shape_n, k_dim))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_e4m3fn_and_nvfp4_scale_fusion_exact() {
        for &val in &[0.0f32, 0.015625, 0.25, 1.0, 1.5, 6.0, 64.0, 448.0, -3.5] {
            let enc = f32_to_fp8_e4m3fn(val);
            let dec = fp8_e4m3fn_to_f32(enc);
            assert!((dec - val).abs() <= 1e-5, "mismatch for {val}: {dec}");
        }
        let g = [f32_to_fp8_e4m3fn(4.0), f32_to_fp8_e4m3fn(2.0)];
        let u = [f32_to_fp8_e4m3fn(8.0), f32_to_fp8_e4m3fn(1.0)];
        let (fused, s2) = fuse_nvfp4_w13_scales(&g, 0.25, &u, 0.50);
        assert!((s2 - 0.50).abs() < 1e-7);
        assert!((fp8_e4m3fn_to_f32(fused[0]) * s2 - 1.0).abs() < 1e-4);
        assert!((fp8_e4m3fn_to_f32(fused[2]) * s2 - 4.0).abs() < 1e-4);

        let (multi, s2m) = fuse_nvfp4_multi_scales(&[(&g, 0.25), (&u, 0.50)]);
        assert_eq!(multi, fused);
        assert!((s2m - s2).abs() < 1e-7);
    }

    #[test]
    fn tp_shard_ranges_exact() {
        assert_eq!(tp_shard_range(248_320, 4, 0), (0, 62_080));
        assert_eq!(tp_shard_range(248_320, 4, 3), (186_240, 248_320));
        assert_eq!(tp_shard_range_aligned(1024, 4, 1, 64), (256, 512));
    }

    #[test]
    fn fp8_block128_bf16_scale_decode_and_pure_transpose_exact() {
        // Construct a 2x3 [N/128, K/128] BF16 scale matrix:
        // row 0: [1.0, 2.5, -0.5]
        // row 1: [4.0, 0.25, 3.0]
        let src_vals = [1.0f32, 2.5, -0.5, 4.0, 0.25, 3.0];
        let mut bf16_bytes = Vec::with_capacity(src_vals.len() * 2);
        for &v in &src_vals {
            let bf16 = (v.to_bits() >> 16) as u16;
            bf16_bytes.extend_from_slice(&bf16.to_le_bytes());
        }
        let decoded =
            decode_fp8_block_scale_to_f32(&bf16_bytes, SafeDType::BF16, src_vals.len(), "test")
                .unwrap();
        assert_eq!(decoded, src_vals);

        // Pure transpose [2, 3] -> [3, 2] contiguous FP32 (ZERO 8x8 permutation):
        // kb=0: [1.0, 4.0], kb=1: [2.5, 0.25], kb=2: [-0.5, 3.0]
        let transposed = transpose_fp8_block_scales_nk_to_kn(&decoded, 2, 3).unwrap();
        assert_eq!(transposed, vec![1.0, 4.0, 2.5, 0.25, -0.5, 3.0]);
    }

    #[test]
    fn fp8_block128_concat_row_slice_scale_alignment_exact() {
        // Simulate fused TP4 QKV/GateUp concatenation along N:
        // part A: [2, 4] (e.g. 256 rows x 512 cols)
        // part B: [1, 4] (e.g. 128 rows x 512 cols)
        // part C: [1, 4] (e.g. 128 rows x 512 cols)
        let part_a = [
            10.0f32, 11.0, 12.0, 13.0, // nb=0
            20.0, 21.0, 22.0, 23.0, // nb=1
        ];
        let part_b = [30.0f32, 31.0, 32.0, 33.0]; // nb=2
        let part_c = [40.0f32, 41.0, 42.0, 43.0]; // nb=3
        let kn = concat_and_transpose_fp8_block128_scales(
            &[(&part_a, 2), (&part_b, 1), (&part_c, 1)],
            4,
        )
        .unwrap();
        // Expect [K/128=4, N/128=4] row-major: kn[kb * 4 + nb] == part_nb[kb]
        assert_eq!(kn.len(), 16);
        for kb in 0..4usize {
            assert_eq!(kn[kb * 4 + 0], part_a[kb]);
            assert_eq!(kn[kb * 4 + 1], part_a[4 + kb]);
            assert_eq!(kn[kb * 4 + 2], part_b[kb]);
            assert_eq!(kn[kb * 4 + 3], part_c[kb]);
        }
    }
}
