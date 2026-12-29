//! Parallel online BF16/FP16/FP8 -> SM75 Humming flat INT8 Group128 quantization.
//!
//! Layout contract (`Contract C-R1B`):
//! - Symmetric per-row group-128 quantization (`K % 128 == 0`):
//!   - `amax = max(|w[row, g*128 .. (g+1)*128]|)`
//!   - If `amax > 0.0`: `scale = amax / 127.0`, `q = round_ties_even(w / scale).clamp(-127.0, 127.0) as i8`
//!   - If `amax == 0.0`: `scale = 1.0`, `q = 0i8`
//! - Weight layout `qweight_flat: Vec<i8>` of length `N * K`:
//!   logical `(row, k_idx)` with `kc = k_idx / 16`, `lane = k_idx % 16` stored at
//!   `((kc * N + row) * 16 + lane)` (Humming `use_flat_weight=True` `[K/16, N, 16]`).
//! - Weight scale layout `w_scale: Vec<f32>` of length `(K / 128) * N`:
//!   when `bs_humming_layout && (N % 64 == 0)`, applies the involutive 8x8 block transpose
//!   inside every 64-channel tile: `n_perm = (row & !63) | ((row & 7) << 3) | ((row >> 3) & 7)`.
//!   Otherwise writes `w_scale[g * N + row]` with `bs_is_humming_layout = false`.

use crate::real_weights::{bf16_bits_to_f32, f16_bits_to_f32};
use crate::safetensors::SafeDType;
use serde::{Deserialize, Serialize};
use sm75_core::{Result, Sm75Error};


mod kernels;

pub use kernels::{
    audit_int8_conversion, concat_int8_expert_banks_along_n, concat_int8_flat_along_n,
    dequant_fp8_block_to_f16_bits, quantize_bf16_to_int8_g128_flat,
    quantize_f32_to_int8_g128_flat, quantize_fp16_to_int8_g128_flat,
    quantize_fp8_block128_bytes_to_int8_g128_flat, quantize_fp8_block128_to_int8_g128_flat,
    quantize_fp8_col_slice_to_int8_g128_flat, quantize_fp8_expert_bank_to_int8_g128_flat,
    quantize_fp8_row_ranges_to_int8_g128_flat, quantize_fp8_tensor_to_int8_g128_flat,
    quantize_raw_with_sqnr_gate,
};

/// Group size along `K` for SM75 symmetric INT8 quantization.
pub const INT8_GROUP_SIZE: usize = 128;

/// Inner K packing width for Humming flat `[K/16, N, 16]` INT8 layout.
pub const INT8_PACK_K: usize = 16;

/// Channel tile width for Humming 8x8 involutive `w_scale` permutation.
pub const INT8_BS_TILE_N: usize = 64;

/// Default minimum acceptable per-tensor SQNR (dB) before automatic fallback.
pub const DEFAULT_INT8_SQNR_MIN_DB: f32 = sm75_core::config::DEFAULT_INT8_SQNR_MIN_DB;

pub(super) const PACKS_PER_GROUP: usize = INT8_GROUP_SIZE / INT8_PACK_K; // 8

/// Reason why a tensor or MoE expert was kept in FP16/FP8 instead of INT8 Group128.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Int8FallbackReason {
    None,
    SqnrBelowThreshold,
    NonFiniteWeight,
    ProtectedCategory,
    ShapeUnaligned,
    AlreadyNvfp4,
    UnsupportedDType,
    MissingScale,
}

impl Int8FallbackReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::SqnrBelowThreshold => "sqnr_below_threshold",
            Self::NonFiniteWeight => "non_finite_weight",
            Self::ProtectedCategory => "protected_category",
            Self::ShapeUnaligned => "shape_unaligned",
            Self::AlreadyNvfp4 => "already_nvfp4",
            Self::UnsupportedDType => "unsupported_dtype",
            Self::MissingScale => "missing_scale",
        }
    }
}

/// Structured audit record emitted for every online INT8 conversion & SQNR gate check.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Int8ConversionAudit {
    pub tensor_name: String,
    pub source_dtype: String,
    pub n: usize,
    pub k: usize,
    pub sqnr_db: f32,
    pub max_abs_err: f32,
    pub threshold_db: f32,
    pub accepted_int8: bool,
    pub fallback_reason: Int8FallbackReason,
}

/// Outcome of an SQNR-gated BF16/FP16/FP8 -> SM75 Humming flat INT8 Group128 conversion.
#[derive(Debug, Clone)]
pub enum QuantConversionOutcome {
    Int8(QuantInt8Weight),
    FallbackFp16 {
        reason: Int8FallbackReason,
        sqnr_db: f32,
        max_abs_err: f32,
        threshold_db: f32,
        n: usize,
        k: usize,
    },
}

impl QuantConversionOutcome {
    pub fn is_int8(&self) -> bool {
        matches!(self, Self::Int8(_))
    }
}

/// Stacked multi-expert SM75 Humming flat INT8 Group128 weights (`[E, K/16, N, 16]`)
/// with per-expert SQNR gate diagnostics for `Qwen4-35B-A3B-FP8`.
#[derive(Debug, Clone)]
pub struct QuantInt8ExpertBank {
    pub qweight_flat: Vec<i8>,
    pub w_scale: Vec<f32>,
    pub num_experts: usize,
    pub n: usize,
    pub k: usize,
    pub bs_is_humming_layout: bool,
    pub per_expert_sqnr_db: Vec<f32>,
    pub per_expert_max_abs_err: Vec<f32>,
    pub min_sqnr_db: f32,
    pub failed_experts: Vec<usize>,
    pub all_passed: bool,
}

/// Input view for one FP8 block-scaled routed MoE expert matrix (`[N, K]` + `w_scale_inv`).
pub struct Fp8ExpertSource<'a> {
    pub expert_id: usize,
    pub name: &'a str,
    pub weight_fp8: &'a [u8],
    pub scale_inv_bytes: &'a [u8],
    pub scale_dtype: SafeDType,
    pub scale_shape: &'a [usize],
}

/// Output of online BF16/FP16/FP8 -> SM75 Humming flat INT8 Group128 quantization.
#[derive(Debug, Clone)]
pub struct QuantInt8Weight {
    pub qweight_flat: Vec<i8>,
    pub w_scale: Vec<f32>,
    pub n: usize,
    pub k: usize,
    pub bs_is_humming_layout: bool,
    pub sqnr_db: f32,
    pub max_abs_err: f32,
    pub passed_sqnr: bool,
}

/// Involutive 8x8 block transpose inside every 64-channel tile for Humming `w_scale`.
#[inline]
pub fn humming_bs_perm(row: usize) -> usize {
    (row & !63) | ((row & 7) << 3) | ((row >> 3) & 7)
}

/// Exact IEEE / OCP FP8 E4M3FN -> FP32 decoding (finite max `448.0`, `0x7F`/`0xFF` -> `NaN`).
#[inline]
pub fn fp8_e4m3fn_to_f32(bits: u8) -> f32 {
    let sign_bit = ((bits as u32) & 0x80) << 24;
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign_bit);
        }
        // Subnormal: (-1)^sign * mant * 2^-9 (1/512 is exact in IEEE-754 f32).
        let mag = (mant as f32) * (1.0f32 / 512.0f32);
        return if sign_bit != 0 { -mag } else { mag };
    }
    // Normal: bias shift 127 - 7 = 120.
    let f32_exp = (exp as u32) + 120;
    let f32_mant = (mant as u32) << 20;
    f32::from_bits(sign_bit | (f32_exp << 23) | f32_mant)
}

/// Returns `true` if `name` refers to an `lm_head` tensor (governed by `--lm-head-quant`).
pub fn is_lm_head_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("lm_head")
}

/// Five-category hard lock preventing unsafe or misaligned tensors from entering INT8 quantization.
///
/// Categories blocked (always return `true`):
/// 1. MoE Router (`mlp.gate`, `.gate.weight`, `.router`) and Shared Expert Gate (`shared_expert_gate`);
///    note that SwiGLU projections `gate_proj` and `gate_up_proj` remain eligible.
/// 2. QSA Indexer (`indexer`, `index_qk_proj`, `wq_b`).
/// 3. `embed_tokens`, `lm_head` (handled separately via `--lm-head-quant`), and all Norms (`norm`).
/// 4. GDN SSM scalars/conv (`A_log`, `dt_bias`, `conv1d`) and PLE/Engram conv & gate tensors.
/// 5. Already 4-bit `NVFP4` routed expert tensors (`weight_packed`, `weight_scale`, `experts.`).
/// 6. Small or unaligned shapes: `n < 64 || (n % 64) != 0 || k < 128 || (k % 128) != 0`.
pub fn should_never_quantize_tensor(name: &str, n: usize, k: usize) -> bool {
    // 6. Shape and SM75 Humming alignment hard gate.
    if n < INT8_BS_TILE_N
        || (n % INT8_BS_TILE_N) != 0
        || k < INT8_GROUP_SIZE
        || (k % INT8_GROUP_SIZE) != 0
    {
        return true;
    }

    let lower = name.to_ascii_lowercase();
    let mod_lower = strip_weight_suffix(&lower);

    // 3. Embeddings, lm_head (independent --lm-head-quant policy), and all norms.
    if is_lm_head_tensor(&lower) || lower.contains("embed_tokens") || lower.contains("norm") {
        return true;
    }

    // 2. QSA Indexer tensors.
    if lower.contains("indexer") || lower.contains("index_qk_proj") || lower.contains("wq_b") {
        return true;
    }

    // 4. GDN SSM scalars/conv and PLE/Engram conv/gate tensors.
    if lower.contains("a_log")
        || lower.contains("dt_bias")
        || lower.contains("conv1d")
        || lower.contains("engram")
        || lower.starts_with("ple_")
        || lower.contains(".ple_")
        || lower.contains(".ple.")
        || lower.starts_with("ple.")
        || mod_lower == "ple"
        || mod_lower.ends_with(".ple")
    {
        return true;
    }

    // 5. Already 4-bit NVFP4 / routed MoE expert tensors (does not match `shared_expert.`).
    if lower.contains("weight_packed")
        || lower.contains("weight_scale")
        || lower.contains("experts.")
    {
        return true;
    }

    // 1. MoE Router and Shared Expert Gate (never matches `gate_proj` or `gate_up_proj`).
    if lower.contains("shared_expert_gate")
        || lower.contains(".router")
        || lower.starts_with("router.")
        || mod_lower == "router"
        || lower.ends_with(".gate.weight")
        || lower.contains(".mlp.gate.")
        || mod_lower == "mlp.gate"
        || mod_lower.ends_with(".mlp.gate")
        || mod_lower.ends_with(".moe.gate")
        || mod_lower.ends_with(".block_sparse_moe.gate")
        || mod_lower == "gate"
    {
        return true;
    }

    false
}

/// Explicit guard for routed FP8 MoE experts (`Qwen4-35B-A3B-FP8`).
/// Keeps `should_never_quantize_tensor` 100% unchanged for existing NVFP4/dense callers,
/// while allowing `*.experts.<id>.*.weight` ONLY when `dtype == F8E4M3`, `has_scale_inv == true`,
/// shape is SM75-aligned, and none of the other 4 never-quantize categories match.
pub fn should_never_quantize_fp8_expert(
    name: &str,
    dtype: SafeDType,
    has_scale_inv: bool,
    n: usize,
    k: usize,
) -> bool {
    if dtype != SafeDType::F8E4M3 || !has_scale_inv {
        return true;
    }
    if n < INT8_BS_TILE_N
        || (n % INT8_BS_TILE_N) != 0
        || k < INT8_GROUP_SIZE
        || (k % INT8_GROUP_SIZE) != 0
    {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    if !lower.ends_with(".weight") {
        return true;
    }
    if !lower.contains(".experts.") {
        return true;
    }
    // Reject packed NVFP4 / metadata tensors and all other protected categories.
    if lower.contains("weight_packed")
        || lower.contains("weight_scale")
        || is_lm_head_tensor(&lower)
        || lower.contains("embed_tokens")
        || lower.contains("norm")
        || lower.contains("indexer")
        || lower.contains("index_qk_proj")
        || lower.contains("wq_b")
        || lower.contains("a_log")
        || lower.contains("dt_bias")
        || lower.contains("conv1d")
        || lower.contains("engram")
        || lower.contains(".ple.")
        || lower.contains(".ple_")
        || lower.starts_with("ple_")
        || lower.contains("shared_expert_gate")
        || lower.contains(".router")
        || lower.ends_with(".gate.weight")
        || lower.contains(".mlp.gate.")
    {
        return true;
    }
    false
}

/// Decode raw scale tensor bytes (`F32`, `BF16`, `F16`, or `F8E4M3`) into `Vec<f32>`.
pub fn decode_scale_bytes_to_f32(raw: &[u8], dtype: SafeDType, label: &str) -> Result<Vec<f32>> {
    match dtype {
        SafeDType::F32 => {
            if raw.len() % 4 != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "{label}: F32 scale byte length {} not divisible by 4",
                    raw.len()
                )));
            }
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        SafeDType::BF16 => {
            if raw.len() % 2 != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "{label}: BF16 scale byte length {} not divisible by 2",
                    raw.len()
                )));
            }
            Ok(raw
                .chunks_exact(2)
                .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        SafeDType::F16 => {
            if raw.len() % 2 != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "{label}: F16 scale byte length {} not divisible by 2",
                    raw.len()
                )));
            }
            Ok(raw
                .chunks_exact(2)
                .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
        SafeDType::F8E4M3 => Ok(raw.iter().map(|&b| fp8_e4m3fn_to_f32(b)).collect()),
        other => Err(Sm75Error::InvalidConfig(format!(
            "{label}: unsupported scale dtype {other:?} (expected F32/BF16/F16/F8E4M3)"
        ))),
    }
}

/// Resolve `(block_n, block_k)` for an FP8 weight `[n, k]` given its scale tensor shape and count.
/// Supports `128x128` (or arbitrary `default_block`) block scaling, per-tensor scalar scaling
/// (`[]`, `[1]`, `[1, 1]`), and per-output-channel scaling (`[n]`, `[n, 1]`).
pub fn resolve_fp8_scale_block_dims(
    n: usize,
    k: usize,
    scale_shape: &[usize],
    scale_len: usize,
    default_block: (usize, usize),
    label: &str,
) -> Result<(usize, usize)> {
    if n == 0 || k == 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "{label}: invalid weight shape [n={n}, k={k}]"
        )));
    }
    if scale_len == 1 {
        return Ok((n, k));
    }
    let (def_bn, def_bk) = default_block;
    if def_bn > 0 && def_bk > 0 {
        let sn = n.div_ceil(def_bn);
        let sk = k.div_ceil(def_bk);
        if scale_shape.len() == 2 && scale_shape[0] == sn && scale_shape[1] == sk && sn * sk == scale_len {
            return Ok((def_bn, def_bk));
        }
    }
    if (scale_shape.len() == 1 && scale_shape[0] == n)
        || (scale_shape.len() == 2 && scale_shape[0] == n && scale_shape[1] == 1)
    {
        if scale_len == n {
            return Ok((1, k));
        }
    }
    if scale_shape.len() == 2 {
        let sn = scale_shape[0];
        let sk = scale_shape[1];
        if sn > 0 && sk > 0 && sn * sk == scale_len && n % sn == 0 && k % sk == 0 {
            return Ok((n / sn, k / sk));
        }
    }
    Err(Sm75Error::InvalidConfig(format!(
        "{label}: cannot match FP8 scale shape {scale_shape:?} (len={scale_len}) to weight [{n}, {k}] (default block={default_block:?})"
    )))
}

fn strip_weight_suffix(lower_name: &str) -> &str {
    for suffix in [
        ".weight_packed",
        ".weight_scale_2",
        ".weight_scale",
        ".input_scale",
        ".scale_inv",
        ".scale",
        ".weight",
        ".bias",
    ] {
        if let Some(stripped) = lower_name.strip_suffix(suffix) {
            return stripped;
        }
    }
    lower_name
}

pub(super) fn validate_nk(n: usize, k: usize, actual_len: usize, label: &str) -> Result<usize> {
    if n == 0 || k == 0 || (k % INT8_GROUP_SIZE) != 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "{label}: invalid shape [n={n}, k={k}] (require n > 0, k > 0, k % 128 == 0)"
        )));
    }
    let expected = n.checked_mul(k).ok_or_else(|| {
        Sm75Error::InvalidConfig(format!("{label}: shape [n={n}, k={k}] overflows usize"))
    })?;
    if actual_len != expected {
        return Err(Sm75Error::InvalidConfig(format!(
            "{label}: source length mismatch: expected {expected}, got {actual_len}"
        )));
    }
    Ok(expected)
}

#[cfg(test)]
mod tests;
