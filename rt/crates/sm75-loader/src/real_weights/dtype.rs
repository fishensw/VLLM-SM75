use crate::safetensors::SafeDType;
use sm75_core::{Result, Sm75Error};

/// Convert a single IEEE-754 BF16 bit pattern to FP32 (exact lossless shift).
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert a single IEEE-754 FP16 bit pattern to FP32 (exact).
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: u32 = 113; // 127 - 14
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f32_exp = exp + 112; // 127 - 15
    f32::from_bits(sign | (f32_exp << 23) | (mant << 13))
}

/// Exact IEEE-754 round-to-nearest-even FP32 -> FP16 conversion with finite clamping
/// to `[-65504.0, +65504.0]` so BF16 checkpoint weights NEVER produce FP16 Inf or NaN.
#[inline]
pub fn f32_to_f16_bits_clamped(x: f32) -> u16 {
    if x.is_nan() {
        return 0x0000;
    }
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs_bits = bits & 0x7FFF_FFFF;

    // Max finite FP16 is 65504.0 (0x477F_E000 in FP32). Clamp >= 65504.0 (incl. +/-Inf)
    // to +/-65504.0 (0x7BFF / 0xFBFF) so zero Inf can ever enter SM75 Tensor Cores.
    if abs_bits >= 0x477F_E000 {
        return sign | 0x7BFF;
    }

    // Subnormal / underflow range: smallest normal FP16 is 2^-14 (exp_f32 = 113 -> 0x3880_0000).
    if abs_bits < 0x3880_0000 {
        // Strictly smaller than 2^-25 (half of smallest subnormal 2^-24) rounds to signed zero.
        if abs_bits < 0x3300_0000 {
            return sign;
        }
        let exp_f32 = (abs_bits >> 23) as i32;
        let mant = (abs_bits & 0x007F_FFFF) | 0x0080_0000;
        let shift = (126 - exp_f32) as u32; // in [14, 24]
        let quot = mant >> shift;
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = mant & mask;
        let rounded = if rem > half || (rem == half && (quot & 1) != 0) {
            quot + 1
        } else {
            quot
        };
        return sign | (rounded as u16);
    }

    // Normal FP16 range: exp_f32 in [113, 142].
    let exp_f16 = ((abs_bits >> 23) - 112) as u32;
    let mant_f32 = abs_bits & 0x007F_FFFF;
    let mant_f16 = mant_f32 >> 13;
    let rem = mant_f32 & 0x1FFF;
    let mut rounded = (exp_f16 << 10) | mant_f16;
    if rem > 0x1000 || (rem == 0x1000 && (mant_f16 & 1) != 0) {
        rounded += 1;
    }
    if rounded >= 0x7C00 {
        return sign | 0x7BFF;
    }
    sign | (rounded as u16)
}

/// Convert raw little-endian BF16 bytes into IEEE-754 RNE finite-clamped FP16 bit patterns.
pub fn bf16_bytes_to_f16_bits(raw: &[u8]) -> Vec<u16> {
    let n = raw.len() / 2;
    let mut out = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(2) {
        let bf16 = u16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(f32_to_f16_bits_clamped(bf16_bits_to_f32(bf16)));
    }
    out
}

/// Convert raw little-endian BF16 bytes into FP32 values.
pub fn bf16_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    let n = raw.len() / 2;
    let mut out = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(2) {
        let bf16 = u16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(bf16_bits_to_f32(bf16));
    }
    out
}

/// Convert raw little-endian FP16 bytes into FP32 values.
pub fn f16_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    let n = raw.len() / 2;
    let mut out = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(2) {
        let f16_bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(f16_bits_to_f32(f16_bits));
    }
    out
}

/// Transform a checkpoint-native NVFP4 group-16 `weight_scale` (`F8_E4M3` bytes,
/// row-major `[shape_n, num_groups_k]`) into Humming SM75 kernel layout:
/// transpose to `[num_groups_k, shape_n]` followed by the 8x8 block transpose
/// (`perm_new[row8 * 8 + col8] = col8 * 8 + row8`) inside every 64-channel tile.
/// Matches `humming.transform.transform_humming_weight_scale(w_scale)` bit-for-bit.
pub fn transform_humming_nvfp4_weight_scale(
    raw_scale: &[u8],
    shape_n: usize,
    num_groups_k: usize,
) -> Result<Vec<u8>> {
    if shape_n == 0 || num_groups_k == 0 || shape_n % 64 != 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "Humming NVFP4 weight_scale requires shape_n > 0 multiple of 64 and num_groups_k > 0, got [{shape_n}, {num_groups_k}]"
        )));
    }
    let expected = shape_n * num_groups_k;
    if raw_scale.len() != expected {
        return Err(Sm75Error::InvalidConfig(format!(
            "Humming NVFP4 weight_scale length mismatch: expected {expected} bytes, got {}",
            raw_scale.len()
        )));
    }
    let mut out = vec![0u8; expected];
    let tiles = shape_n / 64;
    for g in 0..num_groups_k {
        let dst_row = g * shape_n;
        for tile in 0..tiles {
            let n_base = tile * 64;
            for row8 in 0..8 {
                for col8 in 0..8 {
                    let src_n = n_base + col8 * 8 + row8;
                    let dst_n = n_base + row8 * 8 + col8;
                    out[dst_row + dst_n] = raw_scale[src_n * num_groups_k + g];
                }
            }
        }
    }
    Ok(out)
}


pub(super) fn convert_raw_bytes_to_f16(name: &str, raw: &[u8], dtype: SafeDType) -> Result<Vec<u16>> {
    match dtype {
        SafeDType::BF16 => Ok(bf16_bytes_to_f16_bits(raw)),
        SafeDType::F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()),
        SafeDType::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32_to_f16_bits_clamped(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect()),
        other => Err(Sm75Error::Loader(format!(
            "tensor '{name}' has dtype {:?}, expected BF16/F16/F32 for FP16 conversion",
            other
        ))),
    }
}

