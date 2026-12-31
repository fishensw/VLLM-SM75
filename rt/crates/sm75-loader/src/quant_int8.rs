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

use crate::real_weights::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_f16_bits_clamped};
use crate::safetensors::SafeDType;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sm75_core::{Result, Sm75Error};

/// Group size along `K` for SM75 symmetric INT8 quantization.
pub const INT8_GROUP_SIZE: usize = 128;

/// Inner K packing width for Humming flat `[K/16, N, 16]` INT8 layout.
pub const INT8_PACK_K: usize = 16;

/// Channel tile width for Humming 8x8 involutive `w_scale` permutation.
pub const INT8_BS_TILE_N: usize = 64;

/// Default minimum acceptable per-tensor SQNR (dB) before automatic fallback.
pub const DEFAULT_INT8_SQNR_MIN_DB: f32 = sm75_core::config::DEFAULT_INT8_SQNR_MIN_DB;

const PACKS_PER_GROUP: usize = INT8_GROUP_SIZE / INT8_PACK_K; // 8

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

/// Compile-time 256-entry IEEE / OCP FP8 E4M3FN -> FP32 IEEE-754 bit-pattern LUT
/// (1 KiB L1-resident table: 1-cycle branchless decode, 100% bit-exact including `-0.0`,
/// all subnormals, and `NaN` for `0x7F`/`0xFF`).
const fn build_fp8_e4m3fn_bits_lut() -> [u32; 256] {
    let mut lut = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let bits = i as u8;
        let sign_bit = ((bits as u32) & 0x80) << 24;
        let exp = (bits >> 3) & 0x0F;
        let mant = bits & 0x07;
        lut[i] = if exp == 0x0F && mant == 0x07 {
            0x7FC0_0000u32
        } else if exp == 0 {
            match mant {
                0 => sign_bit,
                1 => sign_bit | (118u32 << 23),
                2 => sign_bit | (119u32 << 23),
                3 => sign_bit | (119u32 << 23) | 0x0040_0000,
                4 => sign_bit | (120u32 << 23),
                5 => sign_bit | (120u32 << 23) | 0x0020_0000,
                6 => sign_bit | (120u32 << 23) | 0x0040_0000,
                _ => sign_bit | (120u32 << 23) | 0x0060_0000,
            }
        } else {
            let f32_exp = (exp as u32) + 120;
            let f32_mant = (mant as u32) << 20;
            sign_bit | (f32_exp << 23) | f32_mant
        };
        i += 1;
    }
    lut
}

const FP8_E4M3FN_BITS_LUT: [u32; 256] = build_fp8_e4m3fn_bits_lut();

/// Exact IEEE / OCP FP8 E4M3FN -> FP32 decoding (finite max `448.0`, `0x7F`/`0xFF` -> `NaN`).
#[inline(always)]
pub fn fp8_e4m3fn_to_f32(bits: u8) -> f32 {
    f32::from_bits(FP8_E4M3FN_BITS_LUT[bits as usize])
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

fn validate_nk(n: usize, k: usize, actual_len: usize, label: &str) -> Result<usize> {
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

#[inline]
fn finalize_group_stats(stats: GroupStats, sqnr_min_db: f32) -> (f32, f32, bool) {
    if stats.has_non_finite || !stats.signal_sum.is_finite() || !stats.noise_sum.is_finite() {
        (f32::NEG_INFINITY, f32::INFINITY, false)
    } else if stats.signal_sum == 0.0 || stats.noise_sum == 0.0 {
        (f32::INFINITY, stats.max_abs_err, f32::INFINITY >= sqnr_min_db)
    } else {
        let sqnr = (10.0 * (stats.signal_sum / stats.noise_sum).log10()) as f32;
        (sqnr, stats.max_abs_err, sqnr >= sqnr_min_db)
    }
}

/// Zero-alloc serial FP8 E4M3FN -> Humming flat INT8 Group128 quantizer writing directly
/// into caller-provided `q_dst` (`[K/16, N, 16]`) and `s_dst` (`[K/128, N]`) slices.
/// Eliminates nested Rayon overhead, temporary `Vec` allocs, and redundant `copy_from_slice`
/// when called inside an outer expert-level parallel loop.
#[allow(clippy::too_many_arguments)]
fn quantize_fp8_tensor_serial_into(
    src_fp8_e4m3: &[u8],
    scale_bytes: &[u8],
    scale_dtype: SafeDType,
    scale_shape: &[usize],
    n: usize,
    k: usize,
    default_block: (usize, usize),
    use_bs_humming: bool,
    sqnr_min_db: f32,
    label: &str,
    q_dst: &mut [i8],
    s_dst: &mut [f32],
) -> Result<(f32, f32, bool)> {
    validate_nk(n, k, src_fp8_e4m3.len(), label)?;
    let scale_elem_bytes = match scale_dtype {
        SafeDType::F32 => 4usize,
        SafeDType::BF16 | SafeDType::F16 => 2usize,
        SafeDType::F8E4M3 => 1usize,
        other => {
            return Err(Sm75Error::InvalidConfig(format!(
                "{label}: unsupported scale dtype {other:?} (expected F32/BF16/F16/F8E4M3)"
            )));
        }
    };
    if scale_bytes.len() % scale_elem_bytes != 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "{label}: scale byte length {} not divisible by {scale_elem_bytes}",
            scale_bytes.len()
        )));
    }
    let scale_len = scale_bytes.len() / scale_elem_bytes;
    let (block_n, block_k) =
        resolve_fp8_scale_block_dims(n, k, scale_shape, scale_len, default_block, label)?;
    if block_n == 0 || block_k == 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "{label}: invalid block size [block_n={block_n}, block_k={block_k}]"
        )));
    }
    let scale_n = n.div_ceil(block_n);
    let scale_k = k.div_ceil(block_k);
    let expected_scales = scale_n.checked_mul(scale_k).ok_or_else(|| {
        Sm75Error::InvalidConfig(format!("{label}: scale grid overflows usize"))
    })?;
    if scale_len != expected_scales {
        return Err(Sm75Error::InvalidConfig(format!(
            "{label}: w_scale_inv length mismatch: expected {expected_scales} ([{scale_n}, {scale_k}]), got {scale_len}"
        )));
    }

    // Decode scales onto the stack for standard <= 256-block experts (64 scales for Qwen4-FP8 -> 0 heap allocs!).
    const STACK_SCALE_CAP: usize = 256;
    let mut stack_scales = [0.0f32; STACK_SCALE_CAP];
    let mut heap_scales = Vec::new();
    let scales: &[f32] = if scale_len <= STACK_SCALE_CAP {
        let dst = &mut stack_scales[..scale_len];
        match scale_dtype {
            SafeDType::F32 => {
                for (d, c) in dst.iter_mut().zip(scale_bytes.chunks_exact(4)) {
                    *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            SafeDType::BF16 => {
                for (d, c) in dst.iter_mut().zip(scale_bytes.chunks_exact(2)) {
                    *d = bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            SafeDType::F16 => {
                for (d, c) in dst.iter_mut().zip(scale_bytes.chunks_exact(2)) {
                    *d = f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            SafeDType::F8E4M3 => {
                for (d, &b) in dst.iter_mut().zip(scale_bytes.iter()) {
                    *d = fp8_e4m3fn_to_f32(b);
                }
            }
            _ => unreachable!(),
        }
        &stack_scales[..scale_len]
    } else {
        heap_scales = decode_scale_bytes_to_f32(scale_bytes, scale_dtype, label)?;
        heap_scales.as_slice()
    };

    let num_groups = k / INT8_GROUP_SIZE;
    let group_q_stride = PACKS_PER_GROUP * n * INT8_PACK_K;
    debug_assert_eq!(q_dst.len(), num_groups * group_q_stride);
    debug_assert_eq!(s_dst.len(), num_groups * n);

    let mut acc = GroupStats::ZERO;
    let mut vals = [0.0f32; INT8_GROUP_SIZE];

    for g in 0..num_groups {
        let q_grp = &mut q_dst[g * group_q_stride..(g + 1) * group_q_stride];
        let s_grp = &mut s_dst[g * n..(g + 1) * n];
        let k_start = g * INT8_GROUP_SIZE;

        for row in 0..n {
            let base = row * k + k_start;
            let src_slice = &src_fp8_e4m3[base..base + INT8_GROUP_SIZE];
            let scale_row = (row / block_n) * scale_k;

            // Single-pass FP8 LUT decode + amax + finiteness check (avoids a second scan over `vals`).
            let mut amax = 0.0f32;
            let mut row_non_finite = false;
            if block_k == INT8_GROUP_SIZE {
                let s_inv = scales[scale_row + g];
                if !s_inv.is_finite() {
                    row_non_finite = true;
                } else {
                    for (dst, &bits) in vals.iter_mut().zip(src_slice.iter()) {
                        let w = fp8_e4m3fn_to_f32(bits) * s_inv;
                        *dst = w;
                        if !w.is_finite() {
                            row_non_finite = true;
                            break;
                        }
                        let aw = w.abs();
                        if aw > amax {
                            amax = aw;
                        }
                    }
                }
            } else {
                for (idx, (dst, &bits)) in vals.iter_mut().zip(src_slice.iter()).enumerate() {
                    let sk = (k_start + idx) / block_k;
                    let w = fp8_e4m3fn_to_f32(bits) * scales[scale_row + sk];
                    *dst = w;
                    if !w.is_finite() {
                        row_non_finite = true;
                        break;
                    }
                    let aw = w.abs();
                    if aw > amax {
                        amax = aw;
                    }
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
                    let q_pack = &mut q_grp[dst_off..dst_off + INT8_PACK_K];
                    let v_pack = &vals[src_off..src_off + INT8_PACK_K];
                    for lane in 0..INT8_PACK_K {
                        let w = v_pack[lane];
                        let q = (w / scale).round_ties_even().clamp(-127.0f32, 127.0f32) as i8;
                        q_pack[lane] = q;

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
    }

    Ok(finalize_group_stats(acc, sqnr_min_db))
}

/// Parallel batch conversion of FP8 block-scaled routed MoE experts (`Qwen4-35B-A3B-FP8`)
/// directly into contiguous Humming flat INT8 `[E, K/16, N, 16]` + `bs_humming` `[E, K/128, N]`.
/// Uses a single outer Rayon parallel fan-out across experts (zero nested Rayon contention,
/// zero per-expert temporary `Vec` allocs or `copy_from_slice`) while evaluating exact
/// `SQNR >= sqnr_min_db` independently for EVERY expert.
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

    let total_q_len = num_experts.checked_mul(per_exp_q).ok_or_else(|| {
        Sm75Error::InvalidConfig(
            "quantize_fp8_expert_bank: total qweight size overflow".to_string(),
        )
    })?;
    let total_s_len = num_experts.checked_mul(per_exp_s).ok_or_else(|| {
        Sm75Error::InvalidConfig(
            "quantize_fp8_expert_bank: total scale size overflow".to_string(),
        )
    })?;
    let mut qweight_flat = vec![0i8; total_q_len];
    let mut w_scale = vec![0.0f32; total_s_len];

    let results: Vec<Result<(usize, f32, f32, bool)>> = qweight_flat
        .par_chunks_mut(per_exp_q)
        .zip(w_scale.par_chunks_mut(per_exp_s))
        .zip(experts.par_iter())
        .map(|((q_dst, s_dst), exp)| {
            let (sqnr_db, max_abs_err, passed_sqnr) = quantize_fp8_tensor_serial_into(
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
                q_dst,
                s_dst,
            )?;
            if passed_sqnr {
                tracing::debug!(
                    tensor = exp.name,
                    dtype = SafeDType::F8E4M3.as_tag(),
                    n,
                    k,
                    sqnr_db,
                    max_abs_err,
                    threshold_db = sqnr_min_db,
                    bs_humming = use_bs_humming,
                    "int8_g128 conversion accepted"
                );
            } else {
                let reason = if sqnr_db == f32::NEG_INFINITY && !max_abs_err.is_finite() {
                    Int8FallbackReason::NonFiniteWeight
                } else {
                    Int8FallbackReason::SqnrBelowThreshold
                };
                tracing::warn!(
                    tensor = exp.name,
                    dtype = SafeDType::F8E4M3.as_tag(),
                    n,
                    k,
                    sqnr_db,
                    max_abs_err,
                    threshold_db = sqnr_min_db,
                    reason = reason.as_str(),
                    "int8_g128 SQNR gate failed; falling back to FP16/FP8"
                );
            }
            Ok((exp.expert_id, sqnr_db, max_abs_err, passed_sqnr))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::real_weights::f32_to_f16_bits_clamped;

    fn f32_to_bf16_bits_rne(x: f32) -> u16 {
        let bits = x.to_bits();
        let lsb = (bits >> 16) & 1;
        let round_bias = 0x7FFFu32 + lsb;
        ((bits.wrapping_add(round_bias)) >> 16) as u16
    }

    fn f32_to_fp8_e4m3fn_nearest(x: f32) -> u8 {
        if x.is_nan() {
            return 0x7F;
        }
        let mut best_code = 0u8;
        let mut best_err = f32::INFINITY;
        for code in 0u8..=255u8 {
            let v = fp8_e4m3fn_to_f32(code);
            if v.is_nan() {
                continue;
            }
            let err = (x - v).abs();
            if err < best_err {
                best_err = err;
                best_code = code;
            }
        }
        best_code
    }

    fn dequant_flat(qw: &QuantInt8Weight, row: usize, k_idx: usize) -> f32 {
        let kc = k_idx / INT8_PACK_K;
        let lane = k_idx % INT8_PACK_K;
        let q = qw.qweight_flat[(kc * qw.n + row) * INT8_PACK_K + lane];
        let g = k_idx / INT8_GROUP_SIZE;
        let n_idx = if qw.bs_is_humming_layout {
            humming_bs_perm(row)
        } else {
            row
        };
        let scale = qw.w_scale[g * qw.n + n_idx];
        (q as f32) * scale
    }

    #[test]
    fn fp8_e4m3fn_decoder_matches_ocp_vectors() {
        assert_eq!(fp8_e4m3fn_to_f32(0x00).to_bits(), 0.0f32.to_bits());
        assert_eq!(fp8_e4m3fn_to_f32(0x80).to_bits(), (-0.0f32).to_bits());
        assert_eq!(fp8_e4m3fn_to_f32(0x01), 1.0 / 512.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x07), 7.0 / 512.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x08), 1.0 / 64.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3fn_to_f32(0xB8), -1.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x40), 2.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x7E), 448.0);
        assert_eq!(fp8_e4m3fn_to_f32(0xFE), -448.0);
        assert!(fp8_e4m3fn_to_f32(0x7F).is_nan());
        assert!(fp8_e4m3fn_to_f32(0xFF).is_nan());
    }

    #[test]
    fn humming_bs_perm_is_involution_matching_tile_transpose() {
        for r in 0..256 {
            let p = humming_bs_perm(r);
            assert_eq!(humming_bs_perm(p), r);
            let tile = r / 64;
            let local = r % 64;
            let col8 = local / 8;
            let row8 = local % 8;
            assert_eq!(p, tile * 64 + row8 * 8 + col8);
        }
    }

    #[test]
    fn bf16_and_fp16_quantize_flat_layout_and_sqnr_pass() {
        let (n, k) = (128usize, 256usize);
        let mut src_f32 = vec![0.0f32; n * k];
        for r in 0..n {
            for c in 0..k {
                let s = ((r * 131 + c * 17) as f32 * 0.037).sin();
                let t = ((r * 7 + c * 53) as f32 * 0.019).cos();
                src_f32[r * k + c] = 0.25 * (s + 0.5 * t);
            }
        }
        let bf16: Vec<u16> = src_f32.iter().map(|&v| f32_to_bf16_bits_rne(v)).collect();
        let fp16: Vec<u16> = src_f32.iter().map(|&v| f32_to_f16_bits_clamped(v)).collect();

        let q_bf16 = quantize_bf16_to_int8_g128_flat(&bf16, n, k, true, 35.0).unwrap();
        assert_eq!(q_bf16.qweight_flat.len(), n * k);
        assert_eq!(q_bf16.w_scale.len(), (k / 128) * n);
        assert!(q_bf16.bs_is_humming_layout);
        assert!(q_bf16.sqnr_db >= 40.0, "got {}", q_bf16.sqnr_db);
        assert!(q_bf16.passed_sqnr);

        let q_bf16_plain = quantize_bf16_to_int8_g128_flat(&bf16, n, k, false, 35.0).unwrap();
        assert!(!q_bf16_plain.bs_is_humming_layout);
        assert_eq!(q_bf16.qweight_flat, q_bf16_plain.qweight_flat);
        for g in 0..(k / 128) {
            for r in 0..n {
                assert_eq!(
                    q_bf16.w_scale[g * n + humming_bs_perm(r)].to_bits(),
                    q_bf16_plain.w_scale[g * n + r].to_bits()
                );
            }
        }

        // Verify exact flat coordinate decoding against source BF16.
        for r in [0, 7, 8, 63, 64, 127] {
            for c in [0, 15, 16, 127, 128, 255] {
                let w = bf16_bits_to_f32(bf16[r * k + c]);
                let d = dequant_flat(&q_bf16, r, c);
                assert!((w - d).abs() <= q_bf16.max_abs_err + 1e-6);
            }
        }

        let q_fp16 = quantize_fp16_to_int8_g128_flat(&fp16, n, k, true, 35.0).unwrap();
        assert!(q_fp16.passed_sqnr);
        assert!(q_fp16.sqnr_db >= 40.0, "got {}", q_fp16.sqnr_db);

        // High threshold triggers fallback flag (`passed_sqnr == false`) cleanly.
        let q_strict = quantize_fp16_to_int8_g128_flat(&fp16, n, k, true, 80.0).unwrap();
        assert!(!q_strict.passed_sqnr);
    }

    #[test]
    fn unaligned_n_disables_bs_humming_layout_and_zero_group_uses_unit_scale() {
        let (n, k) = (40usize, 128usize);
        let mut bf16 = vec![0u16; n * k];
        // Leave row 0 all zeros; populate row 1 with exact integers 1..=127.
        for c in 1..128 {
            bf16[k + c] = f32_to_bf16_bits_rne(c as f32);
        }
        let qw = quantize_bf16_to_int8_g128_flat(&bf16, n, k, true, 35.0).unwrap();
        assert!(!qw.bs_is_humming_layout);
        assert_eq!(qw.w_scale[0], 1.0f32);
        for c in 0..k {
            assert_eq!(dequant_flat(&qw, 0, c), 0.0f32);
        }
        assert_eq!(qw.w_scale[1], 1.0f32);
        for c in 0..128 {
            assert_eq!(dequant_flat(&qw, 1, c), c as f32);
        }
        assert!(qw.passed_sqnr);
        assert!(qw.sqnr_db.is_infinite());

        // All-zero tensor -> signal == 0 => SQNR == +inf.
        let zeros = vec![0u16; 64 * 128];
        let qz = quantize_fp16_to_int8_g128_flat(&zeros, 64, 128, true, 35.0).unwrap();
        assert!(qz.bs_is_humming_layout);
        assert!(qz.sqnr_db.is_infinite() && qz.sqnr_db.is_sign_positive());
        assert!(qz.passed_sqnr);
        assert!(qz.w_scale.iter().all(|&s| s == 1.0f32));
        assert!(qz.qweight_flat.iter().all(|&q| q == 0i8));
    }

    #[test]
    fn fp8_block128_quantize_roundtrip_and_non_128_block_k() {
        let (n, k) = (256usize, 256usize);
        let (bn, bk) = (128usize, 128usize);
        let scale_n = n / bn;
        let scale_k = k / bk;
        let w_scale_inv = vec![0.02f32, 0.04f32, 0.03f32, 0.05f32];
        assert_eq!(w_scale_inv.len(), scale_n * scale_k);

        let mut fp8 = vec![0u8; n * k];
        for r in 0..n {
            for c in 0..k {
                let target = ((r * 29 + c * 13) as f32 * 0.071).sin() * 6.0;
                fp8[r * k + c] = f32_to_fp8_e4m3fn_nearest(target);
            }
        }
        let qw =
            quantize_fp8_block128_to_int8_g128_flat(&fp8, &w_scale_inv, n, k, bn, bk, true, 35.0)
                .unwrap();
        assert!(qw.bs_is_humming_layout);
        assert!(qw.passed_sqnr);
        assert!(qw.sqnr_db >= 40.0, "got {}", qw.sqnr_db);

        // Check a non-128 block_k (block_n=64, block_k=64) also works cleanly.
        let s_inv_64 = vec![0.01f32; (n / 64) * (k / 64)];
        let qw64 =
            quantize_fp8_block128_to_int8_g128_flat(&fp8, &s_inv_64, n, k, 64, 64, true, 35.0)
                .unwrap();
        assert!(qw64.passed_sqnr);
        assert!(qw64.sqnr_db >= 40.0, "got {}", qw64.sqnr_db);

        // NaN FP8 input triggers clean fallback rather than leaking NaN scales.
        let mut bad_fp8 = fp8.clone();
        bad_fp8[5] = 0x7F;
        let qbad =
            quantize_fp8_block128_to_int8_g128_flat(&bad_fp8, &w_scale_inv, n, k, bn, bk, true, 35.0)
                .unwrap();
        assert!(!qbad.passed_sqnr);
        assert!(qbad.w_scale.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn shape_and_length_validation_errors() {
        assert!(quantize_bf16_to_int8_g128_flat(&[], 0, 128, true, 35.0).is_err());
        assert!(quantize_bf16_to_int8_g128_flat(&[0; 64 * 64], 64, 64, true, 35.0).is_err());
        assert!(quantize_fp16_to_int8_g128_flat(&[0; 10], 64, 128, true, 35.0).is_err());
        assert!(quantize_fp8_block128_to_int8_g128_flat(
            &[0; 128 * 128],
            &[1.0; 2],
            128,
            128,
            128,
            128,
            true,
            35.0
        )
        .is_err());
        assert!(quantize_fp8_block128_to_int8_g128_flat(
            &[0; 128 * 128],
            &[],
            128,
            128,
            0,
            128,
            true,
            35.0
        )
        .is_err());
    }

    #[test]
    fn round_ties_even_behavior_matches_contract() {
        // Construct values strictly hitting 0.5 and 1.5 ties with amax = 127.0 -> scale = 1.0.
        let (n, k) = (1usize, 128usize);
        let mut fp16 = vec![0u16; k];
        fp16[0] = f32_to_f16_bits_clamped(127.0);
        fp16[1] = f32_to_f16_bits_clamped(0.5); // ties-to-even -> 0
        fp16[2] = f32_to_f16_bits_clamped(1.5); // ties-to-even -> 2
        fp16[3] = f32_to_f16_bits_clamped(2.5); // ties-to-even -> 2
        fp16[4] = f32_to_f16_bits_clamped(-1.5); // ties-to-even -> -2
        fp16[5] = f32_to_f16_bits_clamped(-0.5); // ties-to-even -> 0
        let qw = quantize_fp16_to_int8_g128_flat(&fp16, n, k, false, 35.0).unwrap();
        assert_eq!(qw.w_scale[0], 1.0f32);
        assert_eq!(qw.qweight_flat[0], 127);
        assert_eq!(qw.qweight_flat[1], 0);
        assert_eq!(qw.qweight_flat[2], 2);
        assert_eq!(qw.qweight_flat[3], 2);
        assert_eq!(qw.qweight_flat[4], -2);
        assert_eq!(qw.qweight_flat[5], 0);
    }

    #[test]
    fn never_quantize_hard_locks_all_five_categories_and_alignment() {
        // Category 1: MoE router & shared expert gate.
        assert!(should_never_quantize_tensor("model.layers.0.mlp.gate.weight", 256, 2048));
        assert!(should_never_quantize_tensor("model.layers.0.block_sparse_moe.gate.weight", 256, 2048));
        assert!(should_never_quantize_tensor("model.layers.0.mlp.shared_expert_gate.weight", 64, 2048));
        assert!(should_never_quantize_tensor("model.layers.0.mlp.router.weight", 256, 2048));

        // Category 2: QSA Indexer.
        assert!(should_never_quantize_tensor("model.layers.3.self_attn.index_qk_proj.weight", 512, 2048));
        assert!(should_never_quantize_tensor("model.layers.3.self_attn.indexer.wq_b.weight", 512, 2048));
        assert!(should_never_quantize_tensor("model.layers.3.self_attn.indexer.k_proj.weight", 128, 2048));

        // Category 3: embed_tokens, lm_head, norms.
        assert!(should_never_quantize_tensor("model.embed_tokens.weight", 248320, 2048));
        assert!(should_never_quantize_tensor("lm_head.weight", 62080, 2048));
        assert!(is_lm_head_tensor("lm_head.weight"));
        assert!(is_lm_head_tensor("model.lm_head.weight"));
        assert!(!is_lm_head_tensor("model.layers.0.self_attn.q_proj.weight"));
        assert!(should_never_quantize_tensor("model.layers.0.input_layernorm.weight", 2048, 2048));
        assert!(should_never_quantize_tensor("model.layers.0.self_attn.q_norm.weight", 256, 256));
        assert!(should_never_quantize_tensor("model.norm.weight", 2048, 2048));

        // Category 4: GDN SSM scalars/conv & PLE/Engram.
        assert!(should_never_quantize_tensor("model.layers.0.linear_attn.A_log", 64, 128));
        assert!(should_never_quantize_tensor("model.layers.0.linear_attn.dt_bias", 64, 128));
        assert!(should_never_quantize_tensor("model.layers.0.linear_attn.conv1d.weight", 8192, 128));
        assert!(should_never_quantize_tensor("model.layers.2.ple.conv1d.weight", 8192, 128));
        assert!(should_never_quantize_tensor("model.layers.2.ple.gate_proj.weight", 2048, 2048));
        assert!(should_never_quantize_tensor("model.layers.2.ple_engram.weight", 2048, 2048));

        // Category 5: NVFP4 routed expert weights.
        assert!(should_never_quantize_tensor("model.layers.0.mlp.experts.0.down_proj.weight", 2048, 512));
        assert!(should_never_quantize_tensor("model.layers.0.mlp.experts.0.gate_proj.weight_packed", 512, 1024));
        assert!(should_never_quantize_tensor("model.layers.0.mlp.experts.0.gate_proj.weight_scale", 512, 128));

        // Category 6: Small or unaligned projections (including zero dimensions).
        assert!(should_never_quantize_tensor("model.layers.0.self_attn.q_proj.weight", 0, 2048));
        assert!(should_never_quantize_tensor("model.layers.0.self_attn.q_proj.weight", 2048, 0));
        assert!(should_never_quantize_tensor("model.layers.0.self_attn.q_proj.weight", 32, 2048));
        assert!(should_never_quantize_tensor("model.layers.0.self_attn.q_proj.weight", 96, 2048));
        assert!(should_never_quantize_tensor("model.layers.0.self_attn.q_proj.weight", 2048, 64));
        assert!(should_never_quantize_tensor("model.layers.0.self_attn.q_proj.weight", 2048, 192));

        // Eligible dense projections (including SwiGLU gate_proj, shared_expert, and names
        // merely containing "ple_" as an inner substring like "example_proj") MUST pass!
        assert!(!should_never_quantize_tensor("model.layers.0.mlp.example_proj.weight", 2048, 2048));
        assert!(!should_never_quantize_tensor("model.layers.0.self_attn.q_proj.weight", 4096, 2048));
        assert!(!should_never_quantize_tensor("model.layers.0.self_attn.o_proj.weight", 2048, 4096));
        assert!(!should_never_quantize_tensor("model.layers.0.linear_attn.in_proj_qkv.weight", 6144, 2048));
        assert!(!should_never_quantize_tensor("model.layers.0.mlp.shared_expert.gate_proj.weight", 512, 2048));
        assert!(!should_never_quantize_tensor("model.layers.0.mlp.shared_expert.gate_up_proj.weight", 1024, 2048));
        assert!(!should_never_quantize_tensor("model.layers.0.mlp.down_proj.weight", 5120, 17408));
        assert!(!should_never_quantize_tensor("model.layers.0.hc.phi_pre.weight", 256, 8192));
    }

    #[test]
    fn direct_fp8_sliced_quant_avoids_fp16_clamping_and_matches_full() {
        // Construct a [128, 256] FP8 E4M3FN matrix with block-128 scale 200.0 so max FP8 (448.0 * 200 = 89600.0)
        // exceeds FP16 max (65504.0): direct FP8 -> FP32 -> INT8-G128 preserves exact dynamic range!
        let (full_n, full_k) = (128usize, 256usize);
        let mut raw_fp8 = vec![0u8; full_n * full_k];
        for r in 0..full_n {
            for c in 0..full_k {
                // Mix normal FP8 codes including 0x7E (448.0) and signed values.
                let code = match (r + c) % 6 {
                    0 => 0x7Eu8, // +448.0 -> +89600.0 (would clamp to 65504.0 via FP16!)
                    1 => 0xFEu8, // -448.0 -> -89600.0
                    2 => 0x48u8, // +4.0
                    3 => 0xC8u8, // -4.0
                    4 => 0x38u8, // +1.0
                    _ => 0xB8u8, // -1.0
                };
                raw_fp8[r * full_k + c] = code;
            }
        }
        let scales = vec![200.0f32, 0.5f32]; // [1, 2] block-128 scales
        let scale_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();

        // 1. Row-range slice [64..128) (TP=2 row shard) directly FP8 -> FP32 -> INT8-G128.
        let q_rows = quantize_fp8_row_ranges_to_int8_g128_flat(
            &raw_fp8,
            full_n,
            full_k,
            &[(64, 64)],
            &scale_bytes,
            SafeDType::F32,
            &[1, 2],
            (128, 128),
            true,
            35.0,
            "test_row_slice",
        )
        .unwrap();
        assert_eq!(q_rows.n, 64);
        assert_eq!(q_rows.k, 256);
        assert!(q_rows.passed_sqnr && q_rows.sqnr_db > 45.0);
        // Group 0 has amax = 448 * 200 = 89600 -> scale = 89600 / 127 = 705.5118 (NOT clamped to 65504 / 127 = 515.78!).
        let s0 = q_rows.w_scale[humming_bs_perm(0)];
        assert!((s0 - (89600.0f32 / 127.0f32)).abs() < 1e-2, "expected ~705.51, got {s0}");

        // 2. Column-slice [0..128) (TP=2 col shard) directly FP8 -> FP32 -> INT8-G128.
        let q_cols = quantize_fp8_col_slice_to_int8_g128_flat(
            &raw_fp8,
            full_n,
            full_k,
            0,
            128,
            &scale_bytes,
            SafeDType::F32,
            &[1, 2],
            (128, 128),
            true,
            35.0,
            "test_col_slice",
        )
        .unwrap();
        assert_eq!(q_cols.n, 128);
        assert_eq!(q_cols.k, 128);
        assert!(q_cols.passed_sqnr && q_cols.sqnr_db > 45.0);
        let s_col0 = q_cols.w_scale[humming_bs_perm(0)];
        assert!((s_col0 - (89600.0f32 / 127.0f32)).abs() < 1e-2);

        // 3. Direct F32 quant matches FP8 col-slice bit-for-bit.
        let mut f32_col = vec![0.0f32; full_n * 128];
        for r in 0..full_n {
            for c in 0..128 {
                f32_col[r * 128 + c] = fp8_e4m3fn_to_f32(raw_fp8[r * full_k + c]) * 200.0f32;
            }
        }
        let q_f32 = quantize_f32_to_int8_g128_flat(&f32_col, full_n, 128, true, 35.0).unwrap();
        assert_eq!(q_cols.qweight_flat, q_f32.qweight_flat);
        assert_eq!(q_cols.w_scale, q_f32.w_scale);
    }

    #[test]
    fn fp8_lut_matches_reference_all_256_codes_and_direct_expert_bank_is_bit_exact() {
        for bits in 0u8..=255u8 {
            let sign_bit = ((bits as u32) & 0x80) << 24;
            let exp = (bits >> 3) & 0x0F;
            let mant = bits & 0x07;
            let expected = if exp == 0x0F && mant == 0x07 {
                f32::NAN
            } else if exp == 0 {
                if mant == 0 {
                    f32::from_bits(sign_bit)
                } else {
                    let mag = (mant as f32) * (1.0f32 / 512.0f32);
                    if sign_bit != 0 { -mag } else { mag }
                }
            } else {
                f32::from_bits(sign_bit | (((exp as u32) + 120) << 23) | ((mant as u32) << 20))
            };
            let got = fp8_e4m3fn_to_f32(bits);
            if expected.is_nan() {
                assert!(got.is_nan(), "expected NaN for code 0x{bits:02X}");
            } else {
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "bit mismatch for FP8 code 0x{bits:02X}"
                );
            }
        }

        let (n, k) = (128usize, 256usize);
        let scales_ok = [0.02f32, 0.04f32];
        let scale_bytes: Vec<u8> = scales_ok.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut e0 = vec![0u8; n * k];
        let mut e1 = vec![0u8; n * k];
        for i in 0..(n * k) {
            e0[i] = f32_to_fp8_e4m3fn_nearest(((i as f32) * 0.031).sin() * 5.0);
            e1[i] = f32_to_fp8_e4m3fn_nearest(((i as f32) * 0.057).cos() * 3.0);
        }
        // Inject a NaN into expert 1 to verify per-expert SQNR failure tracking matches bit-for-bit.
        e1[17] = 0x7F;

        let srcs = [
            Fp8ExpertSource {
                expert_id: 0,
                name: "layers.0.mlp.experts.0.gate_proj.weight",
                weight_fp8: &e0,
                scale_inv_bytes: &scale_bytes,
                scale_dtype: SafeDType::F32,
                scale_shape: &[1, 2],
            },
            Fp8ExpertSource {
                expert_id: 1,
                name: "layers.0.mlp.experts.1.gate_proj.weight",
                weight_fp8: &e1,
                scale_inv_bytes: &scale_bytes,
                scale_dtype: SafeDType::F32,
                scale_shape: &[1, 2],
            },
        ];

        let bank = quantize_fp8_expert_bank_to_int8_g128_flat(
            &srcs,
            n,
            k,
            (128, 128),
            true,
            35.0,
        )
        .unwrap();
        let ref0 = quantize_fp8_tensor_to_int8_g128_flat(
            &e0,
            &scale_bytes,
            SafeDType::F32,
            &[1, 2],
            n,
            k,
            (128, 128),
            true,
            35.0,
            srcs[0].name,
        )
        .unwrap();
        let ref1 = quantize_fp8_tensor_to_int8_g128_flat(
            &e1,
            &scale_bytes,
            SafeDType::F32,
            &[1, 2],
            n,
            k,
            (128, 128),
            true,
            35.0,
            srcs[1].name,
        )
        .unwrap();

        let q_stride = n * k;
        let s_stride = (k / INT8_GROUP_SIZE) * n;
        assert_eq!(&bank.qweight_flat[..q_stride], ref0.qweight_flat.as_slice());
        assert_eq!(&bank.qweight_flat[q_stride..], ref1.qweight_flat.as_slice());
        assert_eq!(&bank.w_scale[..s_stride], ref0.w_scale.as_slice());
        assert_eq!(&bank.w_scale[s_stride..], ref1.w_scale.as_slice());
        assert_eq!(bank.per_expert_sqnr_db[0].to_bits(), ref0.sqnr_db.to_bits());
        assert_eq!(bank.per_expert_sqnr_db[1].to_bits(), ref1.sqnr_db.to_bits());
        assert_eq!(bank.failed_experts, vec![1]);
        assert!(!bank.all_passed);
    }
}
