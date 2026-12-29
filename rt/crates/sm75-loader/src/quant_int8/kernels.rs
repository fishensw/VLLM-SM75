use super::{
    decode_scale_bytes_to_f32, fp8_e4m3fn_to_f32, humming_bs_perm,
    resolve_fp8_scale_block_dims, should_never_quantize_fp8_expert,
    should_never_quantize_tensor, validate_nk, Fp8ExpertSource, Int8ConversionAudit,
    Int8FallbackReason, QuantConversionOutcome, QuantInt8ExpertBank, QuantInt8Weight,
    INT8_BS_TILE_N, INT8_GROUP_SIZE, INT8_PACK_K, PACKS_PER_GROUP,
};
use crate::real_weights::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_f16_bits_clamped};
use crate::safetensors::SafeDType;
use rayon::prelude::*;
use sm75_core::{Result, Sm75Error};

#[derive(Clone, Copy)]
struct GroupStats {
    signal_sum: f64,
    noise_sum: f64,
    max_abs_err: f32,
    has_non_finite: bool,
}

impl GroupStats {
    const ZERO: Self = Self {
        signal_sum: 0.0,
        noise_sum: 0.0,
        max_abs_err: 0.0,
        has_non_finite: false,
    };

    #[inline]
    fn combine(self, other: Self) -> Self {
        Self {
            signal_sum: self.signal_sum + other.signal_sum,
            noise_sum: self.noise_sum + other.noise_sum,
            max_abs_err: self.max_abs_err.max(other.max_abs_err),
            has_non_finite: self.has_non_finite || other.has_non_finite,
        }
    }
}

/// Core parallel Group128 quantizer writing directly to Humming flat `[K/16, N, 16]` layout.
fn quantize_group128_flat_parallel<F>(
    n: usize,
    k: usize,
    bs_humming_layout: bool,
    sqnr_min_db: f32,
    load_group: F,
) -> QuantInt8Weight
where
    F: Fn(usize, usize, &mut [f32; INT8_GROUP_SIZE]) + Sync,
{
    let num_groups = k / INT8_GROUP_SIZE;
    let total_elems = n * k;
    let use_bs_humming = bs_humming_layout && (n % INT8_BS_TILE_N == 0);
    let group_q_stride = PACKS_PER_GROUP * n * INT8_PACK_K; // 8 * n * 16 = 128 * n

    let mut qweight_flat = vec![0i8; total_elems];
    let mut w_scale = vec![0.0f32; num_groups * n];

    let stats = qweight_flat
        .par_chunks_mut(group_q_stride)
        .zip(w_scale.par_chunks_mut(n))
        .enumerate()
        .map(|(g, (q_grp, s_grp))| {
            let mut acc = GroupStats::ZERO;
            let mut vals = [0.0f32; INT8_GROUP_SIZE];

            for row in 0..n {
                load_group(g, row, &mut vals);

                let mut amax = 0.0f32;
                let mut row_non_finite = false;
                for &w in &vals {
                    if !w.is_finite() {
                        row_non_finite = true;
                        break;
                    }
                    let aw = w.abs();
                    if aw > amax {
                        amax = aw;
                    }
                }

                let scale_dst = if use_bs_humming {
                    humming_bs_perm(row)
                } else {
                    row
                };

                if row_non_finite {
                    acc.has_non_finite = true;
                    s_grp[scale_dst] = 1.0f32;
                    for kc_local in 0..PACKS_PER_GROUP {
                        let dst_off = (kc_local * n + row) * INT8_PACK_K;
                        q_grp[dst_off..dst_off + INT8_PACK_K].fill(0i8);
                    }
                    continue;
                }

                let scale = amax / 127.0f32;
                if scale > 0.0f32 {
                    s_grp[scale_dst] = scale;

                    for kc_local in 0..PACKS_PER_GROUP {
                        let src_off = kc_local * INT8_PACK_K;
                        let dst_off = (kc_local * n + row) * INT8_PACK_K;
                        for lane in 0..INT8_PACK_K {
                            let w = vals[src_off + lane];
                            let q = (w / scale).round_ties_even().clamp(-127.0f32, 127.0f32) as i8;
                            q_grp[dst_off + lane] = q;

                            let deq = (q as f32) * scale;
                            let err = w - deq;
                            let w64 = w as f64;
                            let e64 = err as f64;
                            acc.signal_sum += w64 * w64;
                            acc.noise_sum += e64 * e64;
                            let abs_err = err.abs();
                            if abs_err > acc.max_abs_err {
                                acc.max_abs_err = abs_err;
                            }
                        }
                    }
                } else {
                    s_grp[scale_dst] = 1.0f32;
                    for kc_local in 0..PACKS_PER_GROUP {
                        let dst_off = (kc_local * n + row) * INT8_PACK_K;
                        q_grp[dst_off..dst_off + INT8_PACK_K].fill(0i8);
                    }
                }
            }

            acc
        })
        .reduce(|| GroupStats::ZERO, GroupStats::combine);

    let (sqnr_db, max_abs_err, passed_sqnr) = if stats.has_non_finite
        || !stats.signal_sum.is_finite()
        || !stats.noise_sum.is_finite()
    {
        (f32::NEG_INFINITY, f32::INFINITY, false)
    } else if stats.signal_sum == 0.0 || stats.noise_sum == 0.0 {
        (f32::INFINITY, stats.max_abs_err, f32::INFINITY >= sqnr_min_db)
    } else {
        let sqnr = (10.0 * (stats.signal_sum / stats.noise_sum).log10()) as f32;
        (sqnr, stats.max_abs_err, sqnr >= sqnr_min_db)
    };

    QuantInt8Weight {
        qweight_flat,
        w_scale,
        n,
        k,
        bs_is_humming_layout: use_bs_humming,
        sqnr_db,
        max_abs_err,
        passed_sqnr,
    }
}

/// Parallel online BF16 (`[N, K]` row-major `u16` bits) -> Humming flat INT8 Group128.
pub fn quantize_bf16_to_int8_g128_flat(
    src_bf16: &[u16],
    n: usize,
    k: usize,
    bs_humming_layout: bool,
    sqnr_min_db: f32,
) -> Result<QuantInt8Weight> {
    validate_nk(n, k, src_bf16.len(), "quantize_bf16_to_int8_g128_flat")?;
    Ok(quantize_group128_flat_parallel(
        n,
        k,
        bs_humming_layout,
        sqnr_min_db,
        |g, row, out| {
            let base = row * k + g * INT8_GROUP_SIZE;
            for (dst, &bits) in out.iter_mut().zip(&src_bf16[base..base + INT8_GROUP_SIZE]) {
                *dst = bf16_bits_to_f32(bits);
            }
        },
    ))
}

/// Parallel online FP16 (`[N, K]` row-major `u16` bits) -> Humming flat INT8 Group128.
/// Parallel online FP32 (`[N, K]` row-major `f32`) -> Humming flat INT8 Group128.
/// Eliminates intermediate FP16 clamping when quantizing TP-sharded FP8/BF16 projections (F01).
pub fn quantize_f32_to_int8_g128_flat(
    src_f32: &[f32],
    n: usize,
    k: usize,
    bs_humming_layout: bool,
    sqnr_min_db: f32,
) -> Result<QuantInt8Weight> {
    validate_nk(n, k, src_f32.len(), "quantize_f32_to_int8_g128_flat")?;
    Ok(quantize_group128_flat_parallel(
        n,
        k,
        bs_humming_layout,
        sqnr_min_db,
        |g, row, out| {
            let base = row * k + g * INT8_GROUP_SIZE;
            out.copy_from_slice(&src_f32[base..base + INT8_GROUP_SIZE]);
        },
    ))
}

/// Direct sliced row-range `FP8 E4M3FN -> FP32 -> INT8 Group128` conversion (F01):
/// extracts concatenated row ranges `(row_start, row_len)` from a full `[full_n, k]` FP8 tensor
/// and quantizes directly in FP32 without intermediate FP16 rounding or clamping.
#[allow(clippy::too_many_arguments)]
pub fn quantize_fp8_row_ranges_to_int8_g128_flat(
    src_fp8_e4m3: &[u8],
    full_n: usize,
    k: usize,
    row_ranges: &[(usize, usize)],
    scale_bytes: &[u8],
    scale_dtype: SafeDType,
    scale_shape: &[usize],
    default_block: (usize, usize),
    bs_humming_layout: bool,
    sqnr_min_db: f32,
    label: &str,
) -> Result<QuantInt8Weight> {
    validate_nk(full_n, k, src_fp8_e4m3.len(), label)?;
    let scales = decode_scale_bytes_to_f32(scale_bytes, scale_dtype, label)?;
    let (block_n, block_k) = resolve_fp8_scale_block_dims(
        full_n,
        k,
        scale_shape,
        scales.len(),
        default_block,
        label,
    )?;
    let scale_k = k.div_ceil(block_k);

    let mut row_map = Vec::new();
    for &(r0, rlen) in row_ranges {
        if r0.checked_add(rlen).is_none_or(|end| end > full_n) {
            return Err(Sm75Error::InvalidConfig(format!(
                "{label}: row range ({r0}, {rlen}) out of bounds for full_n={full_n}"
            )));
        }
        row_map.extend(r0..r0 + rlen);
    }
    let out_n = row_map.len();
    if out_n == 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "{label}: row_ranges resolved to 0 output rows"
        )));
    }

    Ok(quantize_group128_flat_parallel(
        out_n,
        k,
        bs_humming_layout,
        sqnr_min_db,
        |g, local_row, out| {
            let full_row = row_map[local_row];
            let k_start = g * INT8_GROUP_SIZE;
            let base = full_row * k + k_start;
            let scale_row = (full_row / block_n) * scale_k;
            if block_k == INT8_GROUP_SIZE {
                let s_inv = scales[scale_row + g];
                for (dst, &bits) in out
                    .iter_mut()
                    .zip(&src_fp8_e4m3[base..base + INT8_GROUP_SIZE])
                {
                    *dst = fp8_e4m3fn_to_f32(bits) * s_inv;
                }
            } else {
                for (idx, (dst, &bits)) in out
                    .iter_mut()
                    .zip(&src_fp8_e4m3[base..base + INT8_GROUP_SIZE])
                    .enumerate()
                {
                    let sk = (k_start + idx) / block_k;
                    *dst = fp8_e4m3fn_to_f32(bits) * scales[scale_row + sk];
                }
            }
        },
    ))
}

/// Direct sliced column-range `FP8 E4M3FN -> FP32 -> INT8 Group128` conversion (F01):
/// extracts columns `[col_start .. col_start + col_len)` from a full `[n, full_k]` FP8 tensor
/// and quantizes directly in FP32 without intermediate FP16 rounding or clamping.
#[allow(clippy::too_many_arguments)]
pub fn quantize_fp8_col_slice_to_int8_g128_flat(
    src_fp8_e4m3: &[u8],
    n: usize,
    full_k: usize,
    col_start: usize,
    col_len: usize,
    scale_bytes: &[u8],
    scale_dtype: SafeDType,
    scale_shape: &[usize],
    default_block: (usize, usize),
    bs_humming_layout: bool,
    sqnr_min_db: f32,
    label: &str,
) -> Result<QuantInt8Weight> {
    if n == 0
        || full_k == 0
        || col_len == 0
        || (col_len % INT8_GROUP_SIZE) != 0
        || col_start.checked_add(col_len).is_none_or(|end| end > full_k)
    {
        return Err(Sm75Error::InvalidConfig(format!(
            "{label}: invalid col slice [col_start={col_start}, col_len={col_len}] for [{n}, {full_k}]"
        )));
    }
    let expected = n.checked_mul(full_k).ok_or_else(|| {
        Sm75Error::InvalidConfig(format!("{label}: shape [{n}, {full_k}] overflows usize"))
    })?;
    if src_fp8_e4m3.len() != expected {
        return Err(Sm75Error::InvalidConfig(format!(
            "{label}: source length mismatch: expected {expected}, got {}",
            src_fp8_e4m3.len()
        )));
    }
    let scales = decode_scale_bytes_to_f32(scale_bytes, scale_dtype, label)?;
    let (block_n, block_k) = resolve_fp8_scale_block_dims(
        n,
        full_k,
        scale_shape,
        scales.len(),
        default_block,
        label,
    )?;
    let scale_k = full_k.div_ceil(block_k);

    Ok(quantize_group128_flat_parallel(
        n,
        col_len,
        bs_humming_layout,
        sqnr_min_db,
        |g, row, out| {
            let k_full_start = col_start + g * INT8_GROUP_SIZE;
            let base = row * full_k + k_full_start;
            let scale_row = (row / block_n) * scale_k;
            if block_k == INT8_GROUP_SIZE && (k_full_start % INT8_GROUP_SIZE) == 0 {
                let s_inv = scales[scale_row + (k_full_start / INT8_GROUP_SIZE)];
                for (dst, &bits) in out
                    .iter_mut()
                    .zip(&src_fp8_e4m3[base..base + INT8_GROUP_SIZE])
                {
                    *dst = fp8_e4m3fn_to_f32(bits) * s_inv;
                }
            } else {
                for (idx, (dst, &bits)) in out
                    .iter_mut()
                    .zip(&src_fp8_e4m3[base..base + INT8_GROUP_SIZE])
                    .enumerate()
                {
                    let sk = (k_full_start + idx) / block_k;
                    *dst = fp8_e4m3fn_to_f32(bits) * scales[scale_row + sk];
                }
            }
        },
    ))
}

/// Parallel online FP16 (`[N, K]` row-major `u16` bits) -> Humming flat INT8 Group128.
pub fn quantize_fp16_to_int8_g128_flat(
    src_fp16: &[u16],
    n: usize,
    k: usize,
    bs_humming_layout: bool,
    sqnr_min_db: f32,
) -> Result<QuantInt8Weight> {
    validate_nk(n, k, src_fp16.len(), "quantize_fp16_to_int8_g128_flat")?;
    Ok(quantize_group128_flat_parallel(
        n,
        k,
        bs_humming_layout,
        sqnr_min_db,
        |g, row, out| {
            let base = row * k + g * INT8_GROUP_SIZE;
            for (dst, &bits) in out.iter_mut().zip(&src_fp16[base..base + INT8_GROUP_SIZE]) {
                *dst = f16_bits_to_f32(bits);
            }
        },
    ))
}

/// Parallel online FP8 E4M3FN block-scaled (`[N, K]` + `w_scale_inv[ceil(N/block_n), ceil(K/block_k)]`)
/// -> Humming flat INT8 Group128. Ready for Wave R2 `Qwen4-FP8` & `Qwen3.8-27B-FP8`.
#[allow(clippy::too_many_arguments)]
pub fn quantize_fp8_block128_to_int8_g128_flat(
    src_fp8_e4m3: &[u8],
    w_scale_inv: &[f32],
    n: usize,
    k: usize,
    block_n: usize,
    block_k: usize,
    bs_humming_layout: bool,
    sqnr_min_db: f32,
) -> Result<QuantInt8Weight> {
    validate_nk(
        n,
        k,
        src_fp8_e4m3.len(),
        "quantize_fp8_block128_to_int8_g128_flat",
    )?;
    if block_n == 0 || block_k == 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "quantize_fp8_block128_to_int8_g128_flat: invalid block size [block_n={block_n}, block_k={block_k}]"
        )));
    }
    let scale_n = n.div_ceil(block_n);
    let scale_k = k.div_ceil(block_k);
    let expected_scales = scale_n.checked_mul(scale_k).ok_or_else(|| {
        Sm75Error::InvalidConfig(
            "quantize_fp8_block128_to_int8_g128_flat: scale grid overflows usize".to_string(),
        )
    })?;
    if w_scale_inv.len() != expected_scales {
        return Err(Sm75Error::InvalidConfig(format!(
            "quantize_fp8_block128_to_int8_g128_flat: w_scale_inv length mismatch: expected {expected_scales} ([{scale_n}, {scale_k}]), got {}",
            w_scale_inv.len()
        )));
    }

    Ok(quantize_group128_flat_parallel(
        n,
        k,
        bs_humming_layout,
        sqnr_min_db,
        |g, row, out| {
            let k_start = g * INT8_GROUP_SIZE;
            let base = row * k + k_start;
            let scale_row = (row / block_n) * scale_k;
            if block_k == INT8_GROUP_SIZE {
                let s_inv = w_scale_inv[scale_row + g];
                for (dst, &bits) in out
                    .iter_mut()
                    .zip(&src_fp8_e4m3[base..base + INT8_GROUP_SIZE])
                {
                    *dst = fp8_e4m3fn_to_f32(bits) * s_inv;
                }
            } else {
                for (idx, (dst, &bits)) in out
                    .iter_mut()
                    .zip(&src_fp8_e4m3[base..base + INT8_GROUP_SIZE])
                    .enumerate()
                {
                    let sk = (k_start + idx) / block_k;
                    *dst = fp8_e4m3fn_to_f32(bits) * w_scale_inv[scale_row + sk];
                }
            }
        },
    ))
}

/// Convenience wrapper decoding `weight_scale_inv` from raw `F32`/`BF16`/`F16` bytes before
/// calling `quantize_fp8_block128_to_int8_g128_flat`.
#[allow(clippy::too_many_arguments)]
pub fn quantize_fp8_block128_bytes_to_int8_g128_flat(
    src_fp8_e4m3: &[u8],
    scale_inv_bytes: &[u8],
    scale_dtype: SafeDType,
    n: usize,
    k: usize,
    block_n: usize,
    block_k: usize,
    bs_humming_layout: bool,
    sqnr_min_db: f32,
) -> Result<QuantInt8Weight> {
    let scales = decode_scale_bytes_to_f32(
        scale_inv_bytes,
        scale_dtype,
        "quantize_fp8_block128_bytes_to_int8_g128_flat",
    )?;
    quantize_fp8_block128_to_int8_g128_flat(
        src_fp8_e4m3,
        &scales,
        n,
        k,
        block_n,
        block_k,
        bs_humming_layout,
        sqnr_min_db,
    )
}

/// Quantize an FP8 E4M3FN matrix supporting block-128, arbitrary exact block, per-channel,
/// or per-tensor scalar scale tensors (`weight_scale_inv` or `weight_scale`).
#[allow(clippy::too_many_arguments)]
pub fn quantize_fp8_tensor_to_int8_g128_flat(
    src_fp8_e4m3: &[u8],
    scale_bytes: &[u8],
    scale_dtype: SafeDType,
    scale_shape: &[usize],
    n: usize,
    k: usize,
    default_block: (usize, usize),
    bs_humming_layout: bool,
    sqnr_min_db: f32,
    label: &str,
) -> Result<QuantInt8Weight> {
    let scales = decode_scale_bytes_to_f32(scale_bytes, scale_dtype, label)?;
    let (block_n, block_k) =
        resolve_fp8_scale_block_dims(n, k, scale_shape, scales.len(), default_block, label)?;
    quantize_fp8_block128_to_int8_g128_flat(
        src_fp8_e4m3,
        &scales,
        n,
        k,
        block_n,
        block_k,
        bs_humming_layout,
        sqnr_min_db,
    )
}

/// Dequantize a block-scaled FP8 E4M3FN weight `[N, K]` into finite-clamped IEEE-754 RNE FP16 bits
/// for clean automatic fallback when an FP8 tensor fails the SQNR gate.
pub fn dequant_fp8_block_to_f16_bits(
    src_fp8_e4m3: &[u8],
    w_scale_inv: &[f32],
    n: usize,
    k: usize,
    block_n: usize,
    block_k: usize,
) -> Result<Vec<u16>> {
    if n == 0 || k == 0 || block_n == 0 || block_k == 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "dequant_fp8_block_to_f16_bits: invalid dims n={n}, k={k}, block_n={block_n}, block_k={block_k}"
        )));
    }
    let expected = n.checked_mul(k).ok_or_else(|| {
        Sm75Error::InvalidConfig("dequant_fp8_block_to_f16_bits: n*k overflow".to_string())
    })?;
    if src_fp8_e4m3.len() != expected {
        return Err(Sm75Error::InvalidConfig(format!(
            "dequant_fp8_block_to_f16_bits: weight len mismatch expected {expected}, got {}",
            src_fp8_e4m3.len()
        )));
    }
    let scale_n = n.div_ceil(block_n);
    let scale_k = k.div_ceil(block_k);
    if w_scale_inv.len() != scale_n * scale_k {
        return Err(Sm75Error::InvalidConfig(format!(
            "dequant_fp8_block_to_f16_bits: scale len mismatch expected {}, got {}",
            scale_n * scale_k,
            w_scale_inv.len()
        )));
    }
    let mut out = vec![0u16; expected];
    out.par_chunks_mut(k)
        .enumerate()
        .for_each(|(row, dst_row)| {
            let src_row = &src_fp8_e4m3[row * k..(row + 1) * k];
            let s_row = (row / block_n) * scale_k;
            for (c, (dst, &bits)) in dst_row.iter_mut().zip(src_row.iter()).enumerate() {
                let s = w_scale_inv[s_row + (c / block_k)];
                *dst = f32_to_f16_bits_clamped(fp8_e4m3fn_to_f32(bits) * s);
            }
        });
    Ok(out)
}

/// Emit structured `tracing` log and build an `Int8ConversionAudit` from a `QuantInt8Weight`.
pub fn audit_int8_conversion(
    tensor_name: &str,
    source_dtype: SafeDType,
    qw: &QuantInt8Weight,
    sqnr_min_db: f32,
) -> (Int8ConversionAudit, Int8FallbackReason) {
    let reason = if qw.passed_sqnr {
        Int8FallbackReason::None
    } else if qw.sqnr_db == f32::NEG_INFINITY && !qw.max_abs_err.is_finite() {
        Int8FallbackReason::NonFiniteWeight
    } else {
        Int8FallbackReason::SqnrBelowThreshold
    };
    if qw.passed_sqnr {
        tracing::debug!(
            tensor = tensor_name,
            dtype = source_dtype.as_tag(),
            n = qw.n,
            k = qw.k,
            sqnr_db = qw.sqnr_db,
            max_abs_err = qw.max_abs_err,
            threshold_db = sqnr_min_db,
            bs_humming = qw.bs_is_humming_layout,
            "int8_g128 conversion accepted"
        );
    } else {
        tracing::warn!(
            tensor = tensor_name,
            dtype = source_dtype.as_tag(),
            n = qw.n,
            k = qw.k,
            sqnr_db = qw.sqnr_db,
            max_abs_err = qw.max_abs_err,
            threshold_db = sqnr_min_db,
            reason = reason.as_str(),
            "int8_g128 SQNR gate failed; falling back to FP16/FP8"
        );
    }
    let audit = Int8ConversionAudit {
        tensor_name: tensor_name.to_string(),
        source_dtype: source_dtype.as_tag().to_string(),
        n: qw.n,
        k: qw.k,
        sqnr_db: qw.sqnr_db,
        max_abs_err: qw.max_abs_err,
        threshold_db: sqnr_min_db,
        accepted_int8: qw.passed_sqnr,
        fallback_reason: reason,
    };
    (audit, reason)
}

/// Gate-checked dense/expert conversion returning either accepted `QuantInt8Weight` or a
/// structured fallback decision with `tracing::warn!` logging.
#[allow(clippy::too_many_arguments)]
pub fn quantize_raw_with_sqnr_gate(
    tensor_name: &str,
    src_bytes: &[u8],
    src_dtype: SafeDType,
    scale_opt: Option<(&[u8], SafeDType, &[usize])>,
    n: usize,
    k: usize,
    default_fp8_block: (usize, usize),
    bs_humming_layout: bool,
    sqnr_min_db: f32,
    allow_fp8_expert: bool,
) -> Result<(QuantConversionOutcome, Int8ConversionAudit)> {
    let has_scale = scale_opt.is_some();
    if src_dtype == SafeDType::U8 || src_dtype == SafeDType::I32 || src_dtype == SafeDType::U32 {
        let reason = Int8FallbackReason::AlreadyNvfp4;
        tracing::warn!(
            tensor = tensor_name,
            dtype = src_dtype.as_tag(),
            n,
            k,
            reason = reason.as_str(),
            "int8_g128 conversion skipped; tensor is already packed NVFP4"
        );
        let audit = Int8ConversionAudit {
            tensor_name: tensor_name.to_string(),
            source_dtype: src_dtype.as_tag().to_string(),
            n,
            k,
            sqnr_db: f32::NAN,
            max_abs_err: f32::NAN,
            threshold_db: sqnr_min_db,
            accepted_int8: false,
            fallback_reason: reason,
        };
        return Ok((
            QuantConversionOutcome::FallbackFp16 {
                reason,
                sqnr_db: f32::NAN,
                max_abs_err: f32::NAN,
                threshold_db: sqnr_min_db,
                n,
                k,
            },
            audit,
        ));
    }
    let blocked = if allow_fp8_expert && tensor_name.to_ascii_lowercase().contains(".experts.") {
        should_never_quantize_fp8_expert(tensor_name, src_dtype, has_scale, n, k)
    } else {
        should_never_quantize_tensor(tensor_name, n, k)
    };
    if blocked {
        let reason = if src_dtype == SafeDType::U8 {
            Int8FallbackReason::AlreadyNvfp4
        } else if n < INT8_BS_TILE_N
            || (n % INT8_BS_TILE_N) != 0
            || k < INT8_GROUP_SIZE
            || (k % INT8_GROUP_SIZE) != 0
        {
            Int8FallbackReason::ShapeUnaligned
        } else if src_dtype == SafeDType::F8E4M3 && !has_scale {
            Int8FallbackReason::MissingScale
        } else if !matches!(src_dtype, SafeDType::BF16 | SafeDType::F16 | SafeDType::F8E4M3) {
            Int8FallbackReason::UnsupportedDType
        } else {
            Int8FallbackReason::ProtectedCategory
        };
        tracing::warn!(
            tensor = tensor_name,
            dtype = src_dtype.as_tag(),
            n,
            k,
            reason = reason.as_str(),
            "int8_g128 conversion skipped by guard; keeping FP16/FP8/NVFP4"
        );
        let audit = Int8ConversionAudit {
            tensor_name: tensor_name.to_string(),
            source_dtype: src_dtype.as_tag().to_string(),
            n,
            k,
            sqnr_db: f32::NAN,
            max_abs_err: f32::NAN,
            threshold_db: sqnr_min_db,
            accepted_int8: false,
            fallback_reason: reason,
        };
        return Ok((
            QuantConversionOutcome::FallbackFp16 {
                reason,
                sqnr_db: f32::NAN,
                max_abs_err: f32::NAN,
                threshold_db: sqnr_min_db,
                n,
                k,
            },
            audit,
        ));
    }

    let qw = match src_dtype {
        SafeDType::BF16 => {
            if src_bytes.len() != n * k * 2 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "{tensor_name}: BF16 byte length mismatch expected {}, got {}",
                    n * k * 2,
                    src_bytes.len()
                )));
            }
            let u16s: Vec<u16> = src_bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            quantize_bf16_to_int8_g128_flat(&u16s, n, k, bs_humming_layout, sqnr_min_db)?
        }
        SafeDType::F16 => {
            if src_bytes.len() != n * k * 2 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "{tensor_name}: F16 byte length mismatch expected {}, got {}",
                    n * k * 2,
                    src_bytes.len()
                )));
            }
            let u16s: Vec<u16> = src_bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            quantize_fp16_to_int8_g128_flat(&u16s, n, k, bs_humming_layout, sqnr_min_db)?
        }
        SafeDType::F8E4M3 => {
            let Some((s_bytes, s_dtype, s_shape)) = scale_opt else {
                let reason = Int8FallbackReason::MissingScale;
                tracing::warn!(
                    tensor = tensor_name,
                    dtype = src_dtype.as_tag(),
                    n,
                    k,
                    reason = reason.as_str(),
                    "FP8 tensor missing weight_scale_inv/weight_scale; keeping FP16/FP8"
                );
                let audit = Int8ConversionAudit {
                    tensor_name: tensor_name.to_string(),
                    source_dtype: src_dtype.as_tag().to_string(),
                    n,
                    k,
                    sqnr_db: f32::NAN,
                    max_abs_err: f32::NAN,
                    threshold_db: sqnr_min_db,
                    accepted_int8: false,
                    fallback_reason: reason,
                };
                return Ok((
                    QuantConversionOutcome::FallbackFp16 {
                        reason,
                        sqnr_db: f32::NAN,
                        max_abs_err: f32::NAN,
                        threshold_db: sqnr_min_db,
                        n,
                        k,
                    },
                    audit,
                ));
            };
            quantize_fp8_tensor_to_int8_g128_flat(
                src_bytes,
                s_bytes,
                s_dtype,
                s_shape,
                n,
                k,
                default_fp8_block,
                bs_humming_layout,
                sqnr_min_db,
                tensor_name,
            )?
        }
        other => {
            let reason = Int8FallbackReason::UnsupportedDType;
            tracing::warn!(
                tensor = tensor_name,
                dtype = other.as_tag(),
                n,
                k,
                reason = reason.as_str(),
                "unsupported source dtype for int8_g128 conversion"
            );
            let audit = Int8ConversionAudit {
                tensor_name: tensor_name.to_string(),
                source_dtype: other.as_tag().to_string(),
                n,
                k,
                sqnr_db: f32::NAN,
                max_abs_err: f32::NAN,
                threshold_db: sqnr_min_db,
                accepted_int8: false,
                fallback_reason: reason,
            };
            return Ok((
                QuantConversionOutcome::FallbackFp16 {
                    reason,
                    sqnr_db: f32::NAN,
                    max_abs_err: f32::NAN,
                    threshold_db: sqnr_min_db,
                    n,
                    k,
                },
                audit,
            ));
        }
    };

    let (audit, reason) = audit_int8_conversion(tensor_name, src_dtype, &qw, sqnr_min_db);
    let outcome = if qw.passed_sqnr {
        QuantConversionOutcome::Int8(qw)
    } else {
        QuantConversionOutcome::FallbackFp16 {
            reason,
            sqnr_db: qw.sqnr_db,
            max_abs_err: qw.max_abs_err,
            threshold_db: sqnr_min_db,
            n: qw.n,
            k: qw.k,
        }
    };
    Ok((outcome, audit))
}

/// Parallel batch conversion of FP8 block-scaled routed MoE experts (`Qwen4-35B-A3B-FP8`)
/// directly into contiguous Humming flat INT8 `[E, K/16, N, 16]` + `bs_humming` `[E, K/128, N]`.
/// Evaluates `SQNR >= sqnr_min_db` independently for EVERY expert and emits structured
/// `tracing::warn!` logs for any expert falling below threshold.
#[allow(clippy::too_many_arguments)]
pub fn quantize_fp8_expert_bank_to_int8_g128_flat(
    experts: &[Fp8ExpertSource<'_>],
    n: usize,
    k: usize,
    default_block: (usize, usize),
    bs_humming_layout: bool,
    sqnr_min_db: f32,
) -> Result<QuantInt8ExpertBank> {
    if experts.is_empty() {
        return Err(Sm75Error::InvalidConfig(
            "quantize_fp8_expert_bank_to_int8_g128_flat: empty expert list".to_string(),
        ));
    }
    if n == 0 || k == 0 || (k % INT8_GROUP_SIZE) != 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "quantize_fp8_expert_bank_to_int8_g128_flat: invalid shape [n={n}, k={k}]"
        )));
    }
    let num_experts = experts.len();
    let per_exp_q = n.checked_mul(k).ok_or_else(|| {
        Sm75Error::InvalidConfig("quantize_fp8_expert_bank: n*k overflow".to_string())
    })?;
    let num_groups = k / INT8_GROUP_SIZE;
    let per_exp_s = num_groups.checked_mul(n).ok_or_else(|| {
        Sm75Error::InvalidConfig("quantize_fp8_expert_bank: scale size overflow".to_string())
    })?;
    let use_bs_humming = bs_humming_layout && (n % INT8_BS_TILE_N == 0);

    let mut qweight_flat = vec![0i8; num_experts * per_exp_q];
    let mut w_scale = vec![0.0f32; num_experts * per_exp_s];

    let results: Vec<Result<(usize, f32, f32, bool)>> = qweight_flat
        .par_chunks_mut(per_exp_q)
        .zip(w_scale.par_chunks_mut(per_exp_s))
        .zip(experts.par_iter())
        .map(|((q_dst, s_dst), exp)| {
            let qw = quantize_fp8_tensor_to_int8_g128_flat(
                exp.weight_fp8,
                exp.scale_inv_bytes,
                exp.scale_dtype,
                exp.scale_shape,
                n,
                k,
                default_block,
                use_bs_humming,
                sqnr_min_db,
                exp.name,
            )?;
            q_dst.copy_from_slice(&qw.qweight_flat);
            s_dst.copy_from_slice(&qw.w_scale);
            let _ = audit_int8_conversion(exp.name, SafeDType::F8E4M3, &qw, sqnr_min_db);
            Ok((exp.expert_id, qw.sqnr_db, qw.max_abs_err, qw.passed_sqnr))
        })
        .collect();

    let mut per_expert_sqnr_db = Vec::with_capacity(num_experts);
    let mut per_expert_max_abs_err = Vec::with_capacity(num_experts);
    let mut failed_experts = Vec::new();
    let mut min_sqnr_db = f32::INFINITY;

    for r in results {
        let (eid, sqnr, max_err, passed) = r?;
        per_expert_sqnr_db.push(sqnr);
        per_expert_max_abs_err.push(max_err);
        if sqnr < min_sqnr_db {
            min_sqnr_db = sqnr;
        }
        if !passed {
            failed_experts.push(eid);
        }
    }
    let all_passed = failed_experts.is_empty();
    if !all_passed {
        tracing::warn!(
            num_experts,
            failed_count = failed_experts.len(),
            min_sqnr_db,
            threshold_db = sqnr_min_db,
            failed_experts = ?failed_experts,
            "FP8 MoE expert bank has experts below SQNR gate; fallback recommended"
        );
    }

    Ok(QuantInt8ExpertBank {
        qweight_flat,
        w_scale,
        num_experts,
        n,
        k,
        bs_is_humming_layout: use_bs_humming,
        per_expert_sqnr_db,
        per_expert_max_abs_err,
        min_sqnr_db,
        failed_experts,
        all_passed,
    })
}

/// Fuse two Humming flat INT8 matrices (`[K/16, N1, 16]` + `[K/16, N2, 16]`) along `N`
/// into `[K/16, N1 + N2, 16]` (e.g. `gate_proj` + `up_proj` -> `gate_up_proj`).
/// Preserves `bs_humming` 8x8 tile permutation strictly when `N1 % 64 == 0 && N2 % 64 == 0`.
pub fn concat_int8_flat_along_n(a: &QuantInt8Weight, b: &QuantInt8Weight) -> Result<QuantInt8Weight> {
    if a.k != b.k {
        return Err(Sm75Error::InvalidConfig(format!(
            "concat_int8_flat_along_n: K mismatch {} vs {}",
            a.k, b.k
        )));
    }
    if a.bs_is_humming_layout != b.bs_is_humming_layout {
        return Err(Sm75Error::InvalidConfig(
            "concat_int8_flat_along_n: bs_is_humming_layout mismatch".to_string(),
        ));
    }
    if a.bs_is_humming_layout && (a.n % INT8_BS_TILE_N != 0 || b.n % INT8_BS_TILE_N != 0) {
        return Err(Sm75Error::InvalidConfig(format!(
            "concat_int8_flat_along_n: humming bs_perm concat requires N1, N2 % 64 == 0, got {} and {}",
            a.n, b.n
        )));
    }
    let k = a.k;
    let kc_total = k / INT8_PACK_K;
    let num_groups = k / INT8_GROUP_SIZE;
    let n_out = a.n + b.n;

    let mut qweight_flat = vec![0i8; n_out * k];
    for kc in 0..kc_total {
        let a_src = kc * a.n * INT8_PACK_K;
        let a_len = a.n * INT8_PACK_K;
        let b_src = kc * b.n * INT8_PACK_K;
        let b_len = b.n * INT8_PACK_K;
        let dst = kc * n_out * INT8_PACK_K;
        qweight_flat[dst..dst + a_len].copy_from_slice(&a.qweight_flat[a_src..a_src + a_len]);
        qweight_flat[dst + a_len..dst + a_len + b_len]
            .copy_from_slice(&b.qweight_flat[b_src..b_src + b_len]);
    }

    let mut w_scale = vec![0.0f32; num_groups * n_out];
    for g in 0..num_groups {
        let dst = g * n_out;
        w_scale[dst..dst + a.n].copy_from_slice(&a.w_scale[g * a.n..(g + 1) * a.n]);
        w_scale[dst + a.n..dst + n_out].copy_from_slice(&b.w_scale[g * b.n..(g + 1) * b.n]);
    }

    Ok(QuantInt8Weight {
        qweight_flat,
        w_scale,
        n: n_out,
        k,
        bs_is_humming_layout: a.bs_is_humming_layout,
        // Conservative lower bound (strictly <= true combined SQNR).
        sqnr_db: a.sqnr_db.min(b.sqnr_db),
        max_abs_err: a.max_abs_err.max(b.max_abs_err),
        passed_sqnr: a.passed_sqnr && b.passed_sqnr,
    })
}

/// Fuse two stacked expert banks (`[E, K/16, N1, 16]` + `[E, K/16, N2, 16]`) along `N`
/// into `[E, K/16, N1 + N2, 16]` (e.g. `gate_proj` + `up_proj` -> `w13`).
pub fn concat_int8_expert_banks_along_n(
    a: &QuantInt8ExpertBank,
    b: &QuantInt8ExpertBank,
) -> Result<QuantInt8ExpertBank> {
    if a.num_experts != b.num_experts || a.k != b.k {
        return Err(Sm75Error::InvalidConfig(format!(
            "concat_int8_expert_banks_along_n: shape mismatch (E={}, K={}) vs (E={}, K={})",
            a.num_experts, a.k, b.num_experts, b.k
        )));
    }
    if a.bs_is_humming_layout != b.bs_is_humming_layout {
        return Err(Sm75Error::InvalidConfig(
            "concat_int8_expert_banks_along_n: bs_is_humming_layout mismatch".to_string(),
        ));
    }
    if a.bs_is_humming_layout && (a.n % INT8_BS_TILE_N != 0 || b.n % INT8_BS_TILE_N != 0) {
        return Err(Sm75Error::InvalidConfig(
            "concat_int8_expert_banks_along_n: humming bs_perm requires N1, N2 % 64 == 0".to_string(),
        ));
    }
    let e = a.num_experts;
    let k = a.k;
    let kc_total = k / INT8_PACK_K;
    let num_groups = k / INT8_GROUP_SIZE;
    let n_out = a.n + b.n;

    let mut qweight_flat = vec![0i8; e * n_out * k];
    let mut w_scale = vec![0.0f32; e * num_groups * n_out];

    let a_q_stride = a.n * k;
    let b_q_stride = b.n * k;
    let o_q_stride = n_out * k;
    let a_s_stride = num_groups * a.n;
    let b_s_stride = num_groups * b.n;
    let o_s_stride = num_groups * n_out;

    for ei in 0..e {
        for kc in 0..kc_total {
            let a_src = ei * a_q_stride + kc * a.n * INT8_PACK_K;
            let b_src = ei * b_q_stride + kc * b.n * INT8_PACK_K;
            let dst = ei * o_q_stride + kc * n_out * INT8_PACK_K;
            let a_len = a.n * INT8_PACK_K;
            let b_len = b.n * INT8_PACK_K;
            qweight_flat[dst..dst + a_len].copy_from_slice(&a.qweight_flat[a_src..a_src + a_len]);
            qweight_flat[dst + a_len..dst + a_len + b_len]
                .copy_from_slice(&b.qweight_flat[b_src..b_src + b_len]);
        }
        for g in 0..num_groups {
            let dst = ei * o_s_stride + g * n_out;
            let a_src = ei * a_s_stride + g * a.n;
            let b_src = ei * b_s_stride + g * b.n;
            w_scale[dst..dst + a.n].copy_from_slice(&a.w_scale[a_src..a_src + a.n]);
            w_scale[dst + a.n..dst + n_out].copy_from_slice(&b.w_scale[b_src..b_src + b.n]);
        }
    }

    let mut per_expert_sqnr_db = Vec::with_capacity(e);
    let mut per_expert_max_abs_err = Vec::with_capacity(e);
    let mut min_sqnr_db = f32::INFINITY;
    for ei in 0..e {
        let s = a.per_expert_sqnr_db[ei].min(b.per_expert_sqnr_db[ei]);
        per_expert_sqnr_db.push(s);
        if s < min_sqnr_db {
            min_sqnr_db = s;
        }
        per_expert_max_abs_err.push(a.per_expert_max_abs_err[ei].max(b.per_expert_max_abs_err[ei]));
    }
    let mut failed_experts = a.failed_experts.clone();
    failed_experts.extend(b.failed_experts.iter().copied());
    failed_experts.sort();
    failed_experts.dedup();
    let all_passed = failed_experts.is_empty();

    Ok(QuantInt8ExpertBank {
        qweight_flat,
        w_scale,
        num_experts: e,
        n: n_out,
        k,
        bs_is_humming_layout: a.bs_is_humming_layout,
        per_expert_sqnr_db,
        per_expert_max_abs_err,
        min_sqnr_db,
        failed_experts,
        all_passed,
    })
}

