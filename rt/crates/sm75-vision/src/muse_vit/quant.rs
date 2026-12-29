//! FP4/FP8/BF16/FP16 conversion and NVFP4/MXFP8 dequantization helpers for `MuseVisionTransformer`.

use super::{
    f16_to_f32, f32_to_f16, fp8_e4m3fn_lut, muse_num_threads, Result, Sm75Error,
    MUSE_PARALLEL_MIN_ELEMS,
};

/// Exact OCP FP4 E2M1 lookup table (low nibble = even column, high nibble = odd column).
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];


/// Decode a single 4-bit FP4 E2M1 nibble to FP32.
#[inline]
pub fn fp4_e2m1_to_f32(nibble: u8) -> f32 {
    E2M1_LUT[(nibble & 0x0f) as usize]
}

/// Exact OCP FP8 E4M3FN -> FP32 decoding (max finite `448.0`, `0x7F`/`0xFF` -> `NaN`).
#[inline]
pub fn fp8_e4m3fn_to_f32(bits: u8) -> f32 {
    let sign_bit = ((bits as u32) & 0x80) << 24;
    let exp = (bits >> 3) & 0x0f;
    let mant = bits & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign_bit);
        }
        let mag = (mant as f32) * (1.0f32 / 512.0f32);
        return if sign_bit != 0 { -mag } else { mag };
    }
    f32::from_bits(sign_bit | (((exp as u32) + 120) << 23) | ((mant as u32) << 20))
}

/// Exact OCP MX E8M0 unsigned shared exponent -> FP32 scale (`2^(exp - 127)`, `0xFF` -> `NaN`).
#[inline]
pub fn e8m0_to_f32(exp: u8) -> f32 {
    match exp {
        0 => f32::from_bits(0x0040_0000), // exact subnormal 2^-127
        255 => f32::NAN,
        e => f32::from_bits((e as u32) << 23),
    }
}

/// Lossless IEEE-754 BF16 -> FP32 conversion.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// IEEE-754 FP32 -> BF16 conversion (round-to-nearest-even).
#[inline]
pub fn f32_to_bf16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = (bits >> 23) & 0xff;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff && mant != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let round_bias = 0x7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(round_bias) >> 16) as u16
}

/// Finite-clamped FP32 -> FP16 conversion so BF16 checkpoint weights never emit FP16 Inf/NaN.
#[inline]
pub(super) fn f32_to_f16_clamped(val: f32) -> u16 {
    if val.is_nan() {
        return 0;
    }
    if val > 65504.0 {
        return 0x7bff;
    }
    if val < -65504.0 {
        return 0xfbff;
    }
    f32_to_f16(val)
}

/// Dequantize a single ModelOpt `W4A16_NVFP4` row (`k % 16 == 0`, low nibble = even col).
pub fn dequantize_nvfp4_row(
    packed_row: &[u8],
    scale_row_e4m3: &[u8],
    weight_scale_2: f32,
    out: &mut [f32],
) -> Result<()> {
    let k = out.len();
    if k % 16 != 0 {
        return Err(Sm75Error::Vision(format!(
            "dequantize_nvfp4_row requires k % 16 == 0, got k={k}"
        )));
    }
    if packed_row.len() != k / 2 || scale_row_e4m3.len() != k / 16 {
        return Err(Sm75Error::Vision(format!(
            "dequantize_nvfp4_row shape mismatch: k={k}, packed={}, scales={}",
            packed_row.len(),
            scale_row_e4m3.len()
        )));
    }
    if !weight_scale_2.is_finite() {
        return Err(Sm75Error::Vision(format!(
            "dequantize_nvfp4_row non-finite weight_scale_2={weight_scale_2}"
        )));
    }
    let groups = k / 16;
    for g in 0..groups {
        let block_scale = fp8_e4m3fn_to_f32(scale_row_e4m3[g]) * weight_scale_2;
        let p_base = g * 8;
        let o_base = g * 16;
        for b in 0..8 {
            let byte = packed_row[p_base + b];
            out[o_base + b * 2] = fp4_e2m1_to_f32(byte & 0x0f) * block_scale;
            out[o_base + b * 2 + 1] = fp4_e2m1_to_f32(byte >> 4) * block_scale;
        }
    }
    Ok(())
}

/// Dequantize a full `[n, k]` ModelOpt `W4A16_NVFP4` matrix to FP32 row-major.
pub fn dequantize_nvfp4_matrix(
    packed: &[u8],
    scales_e4m3: &[u8],
    weight_scale_2: f32,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    if k % 16 != 0 {
        return Err(Sm75Error::Vision(format!(
            "dequantize_nvfp4_matrix requires k % 16 == 0, got k={k}"
        )));
    }
    let row_p = k / 2;
    let row_s = k / 16;
    if packed.len() != n * row_p || scales_e4m3.len() != n * row_s {
        return Err(Sm75Error::Vision(format!(
            "dequantize_nvfp4_matrix shape mismatch: n={n}, k={k}, packed={}, scales={}",
            packed.len(),
            scales_e4m3.len()
        )));
    }
    let mut out = vec![0.0f32; n * k];
    for r in 0..n {
        dequantize_nvfp4_row(
            &packed[r * row_p..(r + 1) * row_p],
            &scales_e4m3[r * row_s..(r + 1) * row_s],
            weight_scale_2,
            &mut out[r * k..(r + 1) * k],
        )?;
    }
    Ok(out)
}

/// Dequantize a single `MXFP8` row (`k % 32 == 0`, E4M3FN weights, E8M0 scale per 32 weights).
pub fn dequantize_mxfp8_row(
    weight_row_e4m3: &[u8],
    scale_row_e8m0: &[u8],
    out: &mut [f32],
) -> Result<()> {
    let k = out.len();
    if k % 32 != 0 {
        return Err(Sm75Error::Vision(format!(
            "dequantize_mxfp8_row requires k % 32 == 0, got k={k}"
        )));
    }
    if weight_row_e4m3.len() != k || scale_row_e8m0.len() != k / 32 {
        return Err(Sm75Error::Vision(format!(
            "dequantize_mxfp8_row shape mismatch: k={k}, weight={}, scales={}",
            weight_row_e4m3.len(),
            scale_row_e8m0.len()
        )));
    }
    let groups = k / 32;
    for g in 0..groups {
        let block_scale = e8m0_to_f32(scale_row_e8m0[g]);
        let base = g * 32;
        for j in 0..32 {
            out[base + j] = fp8_e4m3fn_to_f32(weight_row_e4m3[base + j]) * block_scale;
        }
    }
    Ok(())
}

/// Dequantize a full `[n, k]` `MXFP8` matrix to FP32 row-major.
pub fn dequantize_mxfp8_matrix(
    weight_e4m3: &[u8],
    scales_e8m0: &[u8],
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    if k % 32 != 0 {
        return Err(Sm75Error::Vision(format!(
            "dequantize_mxfp8_matrix requires k % 32 == 0, got k={k}"
        )));
    }
    let row_s = k / 32;
    if weight_e4m3.len() != n * k || scales_e8m0.len() != n * row_s {
        return Err(Sm75Error::Vision(format!(
            "dequantize_mxfp8_matrix shape mismatch: n={n}, k={k}, weight={}, scales={}",
            weight_e4m3.len(),
            scales_e8m0.len()
        )));
    }
    let mut out = vec![0.0f32; n * k];
    for r in 0..n {
        dequantize_mxfp8_row(
            &weight_e4m3[r * k..(r + 1) * k],
            &scales_e8m0[r * row_s..(r + 1) * row_s],
            &mut out[r * k..(r + 1) * k],
        )?;
    }
    Ok(out)
}

pub(super) fn dequantize_nvfp4_f16_rows(
    packed: &[u8],
    scales: &[u8],
    s2: f32,
    lut: &[f32; 256],
    r_start: usize,
    k: usize,
    dst_chunk: &mut [u16],
) {
    let row_p = k / 2;
    let row_s = k / 16;
    let groups = k / 16;
    let chunk_rows = dst_chunk.len() / k;
    for lr in 0..chunk_rows {
        let r = r_start + lr;
        let packed_row = &packed[r * row_p..(r + 1) * row_p];
        let scale_row = &scales[r * row_s..(r + 1) * row_s];
        let dst_row = &mut dst_chunk[lr * k..(lr + 1) * k];
        for g in 0..groups {
            let scale = lut[scale_row[g] as usize] * s2;
            let dst_group = &mut dst_row[g * 16..(g + 1) * 16];
            if scale.is_nan() {
                dst_group.fill(0);
            } else {
                let pos_f16 = [
                    f32_to_f16_clamped(0.0 * scale),
                    f32_to_f16_clamped(0.5 * scale),
                    f32_to_f16_clamped(1.0 * scale),
                    f32_to_f16_clamped(1.5 * scale),
                    f32_to_f16_clamped(2.0 * scale),
                    f32_to_f16_clamped(3.0 * scale),
                    f32_to_f16_clamped(4.0 * scale),
                    f32_to_f16_clamped(6.0 * scale),
                ];
                let p_base = g * 8;
                for b in 0..8 {
                    let byte = packed_row[p_base + b];
                    let lo = byte & 0x0f;
                    let hi = byte >> 4;
                    dst_group[b * 2] = pos_f16[(lo & 7) as usize] ^ (((lo >> 3) as u16) << 15);
                    dst_group[b * 2 + 1] =
                        pos_f16[(hi & 7) as usize] ^ (((hi >> 3) as u16) << 15);
                }
            }
        }
    }
}

pub(super) fn dequantize_mxfp8_f16_rows(
    weights: &[u8],
    scales: &[u8],
    lut: &[f32; 256],
    r_start: usize,
    k: usize,
    dst_chunk: &mut [u16],
) {
    let row_s = k / 32;
    let groups = k / 32;
    let chunk_rows = dst_chunk.len() / k;
    for lr in 0..chunk_rows {
        let r = r_start + lr;
        let w_row = &weights[r * k..(r + 1) * k];
        let s_row = &scales[r * row_s..(r + 1) * row_s];
        let dst_row = &mut dst_chunk[lr * k..(lr + 1) * k];
        for g in 0..groups {
            let exp = s_row[g];
            let base = g * 32;
            let dst_group = &mut dst_row[base..base + 32];
            if exp == 255 {
                dst_group.fill(0);
            } else {
                let scale = e8m0_to_f32(exp);
                let w_group = &w_row[base..base + 32];
                for j in 0..32 {
                    dst_group[j] = f32_to_f16_clamped(lut[w_group[j] as usize] * scale);
                }
            }
        }
    }
}

#[inline]
pub(super) fn write_f32_to_f16_slice(src: &[f32], dst: &mut [u16]) {
    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        *d = f32_to_f16_clamped(v);
    }
}

#[inline]
pub(super) fn write_f16_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    for (d, &bits) in dst.iter_mut().zip(src.iter()) {
        *d = f16_to_f32(bits);
    }
}



pub(super) fn f32_slice_to_f16(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| f32_to_f16_clamped(v)).collect()
}

pub(super) fn check_eq(name: &str, actual: usize, expected: usize) -> Result<()> {
    if actual != expected {
        return Err(Sm75Error::InvalidConfig(format!(
            "MuseVisionHostWeights {name} len={actual}, expected={expected}"
        )));
    }
    Ok(())
}

#[inline]
pub(super) fn u16_as_bytes(slice: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

#[inline]
pub(super) fn u16_as_mut_bytes(slice: &mut [u16]) -> &mut [u8] {
    unsafe {
        std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(slice))
    }
}
