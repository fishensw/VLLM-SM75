//! Canonical tuning configuration, hardware topology profile, named presets, deterministic
//! `auto` resolver, reproducible pure-CLI emitter, and debug-env override guardrail
//! (Contracts `C-701`, `C-702`, `C-703` for `VLLM-SM75-RT v0.2.2-beta2`).
//!
//! Single Source of Truth shared across `sm75-core`, `sm75-rt`, `sm75-engine`, `sm75-models`,
//! `sm75-kvcache`, `sm75-scheduler`, and `sm75-console`.

pub use crate::config::{
    MoePrefillAccumMode, PrecisionMode, PrefillArDType, QsaIndexerDType,
};
use crate::config::{
    DenseQuantMode, KvCacheDType, LmHeadQuantMode, ModelArch, ParallelTopology, ParamSchemaEntry,
    QuantScheme, DEFAULT_DISABLE_CUDA_GRAPH, DEFAULT_ENABLE_PREFIX_CACHING,
    DEFAULT_HOST_MALLOC_TRIM_SECS, DEFAULT_IDLE_COALESCE_MS, DEFAULT_IMAGE_DECODE_CONCURRENCY,
    DEFAULT_IMAGE_EMBED_CACHE_MB, DEFAULT_INT8_SQNR_MIN_DB, DEFAULT_LOAD_PREFETCH_BUDGET_GB,
    DEFAULT_MAX_AUDIOS_PER_PROMPT, DEFAULT_MAX_BODY_BYTES, DEFAULT_MAX_IMAGES_PER_PROMPT,
    DEFAULT_MAX_VIDEOS_PER_PROMPT, DEFAULT_MUSE_RADIX_SLOTS, DEFAULT_PACK_ASYNC_COMMIT,
    DEFAULT_PACK_CACHE_MAX_GB, DEFAULT_REQUEST_TIMEOUT_SECS,
    DEFAULT_SPEC_ADAPTIVE, DEFAULT_SSD_CACHE_INTERVAL_TOKENS, DEFAULT_SSD_CACHE_MAX_GB,
    DEFAULT_VIDEO_FPS, DEFAULT_VIDEO_MAX_FRAMES, DEFAULT_WORKER_SPIN_US,
    MAX_CONFIG_IMAGES_PER_PROMPT, MAX_CONFIG_VIDEOS_PER_PROMPT, MAX_CONFIG_VIDEO_FRAMES,
    MAX_MUSE_RADIX_SLOTS, MIN_MAX_BODY_BYTES,
};
use crate::error::{Result, Sm75Error};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;
use std::str::FromStr;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;
const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;

/// Schema version tag for Contract `C-701` unified tuning descriptors.
pub const TUNING_SCHEMA_VERSION: &str = "c-701-v2";

/// Stable canonical schema identifier/hash shared by `sm75-rt`, `sm75-console`, and WebUI.
pub const SCHEMA_HASH: &str = "c701-v022-beta11-int8v2-ssot-20261231";

/// Resolved 5-tuple precision bundle for `(arch, quant)` (v0.2.2-beta11 full PR #797 INT8 Turbo SSOT).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrecisionBundle {
    pub dense_quant: DenseQuantMode,
    pub lm_head_quant: LmHeadQuantMode,
    pub prefill_ar_dtype: PrefillArDType,
    pub qsa_indexer_dtype: QsaIndexerDType,
    pub moe_prefill_accum: MoePrefillAccumMode,
}

/// Resolve concrete `MoePrefillAccumMode` (`Fp32` or `Fp16Prescaled`) from `(arch, quant, precision_mode, requested)`.
/// - `MuseGlimmer15_30B` / `Qwen38Dense27B`: always `Fp32`.
/// - `PrecisionMode::Fp16Quality`: strictly lossless `Fp32`.
/// - `PrecisionMode::Int8Speed` + `Qwen4Moe35BA3B` + `QuantScheme::Fp8` + `Auto`: `Fp16Prescaled` (2 CTA/SM 130 TFLOPS).
/// - `PrecisionMode::Int8Speed` + `Qwen4Moe35BA3B` + `QuantScheme::Nvfp4Mixed` + `Auto`: `Fp32` (preserves 2-CTA NVFP4 + E2M1 range).
pub const fn resolve_moe_prefill_accum(
    arch: ModelArch,
    quant: QuantScheme,
    precision_mode: PrecisionMode,
    requested: MoePrefillAccumMode,
) -> MoePrefillAccumMode {
    match arch {
        ModelArch::MuseGlimmer15_30B | ModelArch::Qwen38Dense27B => MoePrefillAccumMode::Fp32,
        ModelArch::Qwen4Moe35BA3B => match precision_mode {
            PrecisionMode::Fp16Quality => MoePrefillAccumMode::Fp32,
            PrecisionMode::Int8Speed => match requested {
                MoePrefillAccumMode::Auto => match quant {
                    QuantScheme::Fp8 => MoePrefillAccumMode::Fp16Prescaled,
                    QuantScheme::Nvfp4Mixed => MoePrefillAccumMode::Fp32,
                },
                MoePrefillAccumMode::Fp32 => MoePrefillAccumMode::Fp32,
                MoePrefillAccumMode::Fp16Prescaled => MoePrefillAccumMode::Fp16Prescaled,
            },
            PrecisionMode::Custom => match requested {
                MoePrefillAccumMode::Fp16Prescaled => MoePrefillAccumMode::Fp16Prescaled,
                MoePrefillAccumMode::Auto | MoePrefillAccumMode::Fp32 => MoePrefillAccumMode::Fp32,
            },
        },
    }
}

/// Arch-aware canonical bijection: expand `PrecisionMode` into a full [`PrecisionBundle`].
#[allow(clippy::too_many_arguments)]
pub const fn expand_precision_mode_for_arch(
    arch: ModelArch,
    quant: QuantScheme,
    mode: PrecisionMode,
    custom_dense: DenseQuantMode,
    custom_lm_head: LmHeadQuantMode,
    custom_prefill_ar: PrefillArDType,
    custom_qsa_indexer: QsaIndexerDType,
    custom_moe_accum: MoePrefillAccumMode,
) -> PrecisionBundle {
    match arch {
        ModelArch::MuseGlimmer15_30B => PrecisionBundle {
            dense_quant: DenseQuantMode::Fp16,
            lm_head_quant: LmHeadQuantMode::Fp16,
            prefill_ar_dtype: PrefillArDType::Fp16,
            qsa_indexer_dtype: QsaIndexerDType::Fp16,
            moe_prefill_accum: MoePrefillAccumMode::Fp32,
        },
        ModelArch::Qwen38Dense27B => match mode {
            PrecisionMode::Fp16Quality => PrecisionBundle {
                dense_quant: DenseQuantMode::Fp16,
                lm_head_quant: LmHeadQuantMode::Fp16,
                prefill_ar_dtype: PrefillArDType::Fp16,
                qsa_indexer_dtype: QsaIndexerDType::Fp16,
                moe_prefill_accum: MoePrefillAccumMode::Fp32,
            },
            PrecisionMode::Int8Speed => PrecisionBundle {
                dense_quant: DenseQuantMode::Int8Group128,
                lm_head_quant: LmHeadQuantMode::W8A16,
                prefill_ar_dtype: PrefillArDType::Int8,
                qsa_indexer_dtype: QsaIndexerDType::Fp16,
                moe_prefill_accum: MoePrefillAccumMode::Fp32,
            },
            PrecisionMode::Custom => PrecisionBundle {
                dense_quant: custom_dense,
                lm_head_quant: custom_lm_head,
                prefill_ar_dtype: custom_prefill_ar,
                qsa_indexer_dtype: QsaIndexerDType::Fp16,
                moe_prefill_accum: MoePrefillAccumMode::Fp32,
            },
        },
        ModelArch::Qwen4Moe35BA3B => match mode {
            PrecisionMode::Fp16Quality => PrecisionBundle {
                dense_quant: DenseQuantMode::Fp16,
                lm_head_quant: LmHeadQuantMode::Fp16,
                prefill_ar_dtype: PrefillArDType::Fp16,
                qsa_indexer_dtype: QsaIndexerDType::Fp16,
                moe_prefill_accum: MoePrefillAccumMode::Fp32,
            },
            PrecisionMode::Int8Speed => PrecisionBundle {
                dense_quant: DenseQuantMode::Int8Group128,
                lm_head_quant: LmHeadQuantMode::W8A16,
                prefill_ar_dtype: PrefillArDType::Int8,
                qsa_indexer_dtype: QsaIndexerDType::Int8,
                moe_prefill_accum: resolve_moe_prefill_accum(
                    arch,
                    quant,
                    PrecisionMode::Int8Speed,
                    MoePrefillAccumMode::Auto,
                ),
            },
            PrecisionMode::Custom => PrecisionBundle {
                dense_quant: custom_dense,
                lm_head_quant: custom_lm_head,
                prefill_ar_dtype: custom_prefill_ar,
                qsa_indexer_dtype: custom_qsa_indexer,
                moe_prefill_accum: resolve_moe_prefill_accum(
                    arch,
                    quant,
                    PrecisionMode::Custom,
                    custom_moe_accum,
                ),
            },
        },
    }
}

/// Arch-aware canonical bijection: infer `PrecisionMode` from the orthogonal precision knobs
/// without false `Custom` flips on Qwen3.8 (no QSA Indexer/MoE) or Qwen4 FP8/NVFP4 `Auto` MoE accum.
#[allow(clippy::too_many_arguments)]
pub const fn infer_precision_mode_for_arch(
    arch: ModelArch,
    quant: QuantScheme,
    dense: DenseQuantMode,
    lm_head: LmHeadQuantMode,
    prefill_ar: PrefillArDType,
    qsa_indexer: QsaIndexerDType,
    moe_accum: MoePrefillAccumMode,
) -> PrecisionMode {
    match arch {
        ModelArch::MuseGlimmer15_30B => PrecisionMode::Fp16Quality,
        ModelArch::Qwen38Dense27B => match (dense, lm_head, prefill_ar) {
            (DenseQuantMode::Fp16, LmHeadQuantMode::Fp16, PrefillArDType::Fp16) => {
                PrecisionMode::Fp16Quality
            }
            (DenseQuantMode::Int8Group128, LmHeadQuantMode::W8A16, PrefillArDType::Int8) => {
                PrecisionMode::Int8Speed
            }
            _ => PrecisionMode::Custom,
        },
        ModelArch::Qwen4Moe35BA3B => match (dense, lm_head, prefill_ar, qsa_indexer) {
            (
                DenseQuantMode::Fp16,
                LmHeadQuantMode::Fp16,
                PrefillArDType::Fp16,
                QsaIndexerDType::Fp16,
            ) => match moe_accum {
                MoePrefillAccumMode::Auto | MoePrefillAccumMode::Fp32 => {
                    PrecisionMode::Fp16Quality
                }
                MoePrefillAccumMode::Fp16Prescaled => PrecisionMode::Custom,
            },
            (
                DenseQuantMode::Int8Group128,
                LmHeadQuantMode::W8A16,
                PrefillArDType::Int8,
                QsaIndexerDType::Int8,
            ) => match moe_accum {
                MoePrefillAccumMode::Auto => PrecisionMode::Int8Speed,
                MoePrefillAccumMode::Fp16Prescaled => match quant {
                    QuantScheme::Fp8 => PrecisionMode::Int8Speed,
                    QuantScheme::Nvfp4Mixed => PrecisionMode::Custom,
                },
                MoePrefillAccumMode::Fp32 => match quant {
                    QuantScheme::Nvfp4Mixed => PrecisionMode::Int8Speed,
                    QuantScheme::Fp8 => PrecisionMode::Custom,
                },
            },
            _ => PrecisionMode::Custom,
        },
    }
}

/// Legacy 2-field bijection: infer `PrecisionMode` from `(dense_quant, lm_head_quant)`.
pub const fn infer_precision_mode(
    dense: DenseQuantMode,
    lm_head: LmHeadQuantMode,
) -> PrecisionMode {
    match (dense, lm_head) {
        (DenseQuantMode::Fp16, LmHeadQuantMode::Fp16) => PrecisionMode::Fp16Quality,
        (DenseQuantMode::Int8Group128, LmHeadQuantMode::W8A16) => PrecisionMode::Int8Speed,
        _ => PrecisionMode::Custom,
    }
}

/// Pure bijection: expand a `PrecisionMode` into concrete `(DenseQuantMode, LmHeadQuantMode)`.
pub const fn expand_precision_mode(
    mode: PrecisionMode,
    custom_dense: DenseQuantMode,
    custom_lm_head: LmHeadQuantMode,
) -> (DenseQuantMode, LmHeadQuantMode) {
    match mode {
        PrecisionMode::Fp16Quality => (DenseQuantMode::Fp16, LmHeadQuantMode::Fp16),
        PrecisionMode::Int8Speed => (DenseQuantMode::Int8Group128, LmHeadQuantMode::W8A16),
        PrecisionMode::Custom => (custom_dense, custom_lm_head),
    }
}

/// Recommended default `PrecisionMode` for `(arch, quant, tp, per_gpu_vram_bytes)`.
///
/// Always defaults to lossless `Fp16Quality` (INT8 Turbo OFF): models keep their native
/// precision out of the box (including `Qwen3.8-27B-FP8`, which executes native 1-byte
/// Humming FP8 weights at ~6.88 GiB/GPU on TP=4 without FP16 dequant bloat).
/// Users can opt into `PrecisionMode::Int8Speed` via the single `⚡ 极速 INT8` toggle.
pub const fn recommended_precision_mode(
    _arch: ModelArch,
    _quant: QuantScheme,
    _tp: u32,
    _per_gpu_vram_bytes: u64,
) -> PrecisionMode {
    PrecisionMode::Fp16Quality
}

fn default_true_bool() -> bool {
    true
}

/// Convert an `f32` to a clean `f64` rounded to 4 decimal places so IEEE-754 widening
/// artifacts like `0.90_f32 as f64 == 0.8999999761581421` never leak into JSON.
#[inline]
fn clean_f32_to_f64(v: f32) -> f64 {
    let d = f64::from(v);
    if !d.is_finite() {
        return d;
    }
    let rounded = (d * 10_000.0).round() / 10_000.0;
    if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}

fn serialize_clean_f32<S: Serializer>(
    v: &f32,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.serialize_f64(clean_f32_to_f64(*v))
}

fn serialize_clean_opt_f32<S: Serializer>(
    v: &Option<f32>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    match v {
        Some(val) => serializer.serialize_some(&clean_f32_to_f64(*val)),
        None => serializer.serialize_none(),
    }
}

/// Maximum auto decode CUDA Graph context length (`1M` tokens, removing the legacy 524,288 cliff).
pub const DEFAULT_MAX_AUTO_DECODE_GRAPH_CTX: u32 = 1_048_576;

/// Default DP queued-token imbalance threshold (`32768` tokens).
pub const DEFAULT_DP_MAX_QUEUED_TOKEN_IMBALANCE: u64 = 32_768;

/// Default packed prefill coalescing knobs (matching `sm75-scheduler::policy`).
pub const DEFAULT_PACKED_PREFILL_WAIT_MS: u64 = 120;
pub const DEFAULT_PACKED_PREFILL_MIN_DECODE: usize = 4;
pub const DEFAULT_PACKED_PREFILL_MAX_BATCH: usize = 4;
pub const DEFAULT_PACKED_PREFILL_MAX_TOKENS: usize = 8192;
pub const DEFAULT_PACKED_PREFILL_MIN_LEN: usize = 128;

/// Default Premix L2 state tier enablement.
pub const DEFAULT_ENABLE_PREMIX_L2: bool = true;

/// Default tool-call parser compatibility switches.
pub const DEFAULT_TOOLCALL_FORWARD_UNKNOWN: bool = true;
pub const DEFAULT_TOOLCALL_COMPAT_MODE: bool = true;

/// Standard RFC 6234 pure-Rust SHA-256 implementation (zero external crate dependencies).
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in msg.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (idx, word) in h.iter().enumerate() {
        out[idx * 4..idx * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Lowercase hexadecimal SHA-256 digest of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_bytes(data);
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Short lowercase hexadecimal SHA-256 prefix of `data` (`chars` clamped to `1..=64`).
pub fn sha256_short_hex(data: &[u8], chars: usize) -> String {
    let full = sha256_hex(data);
    let take = chars.clamp(1, 64);
    full[..take].to_string()
}

/// Compute the live SHA-256 content hash of `canonical_tuning_descriptors()`.
pub fn compute_schema_content_hash() -> String {
    let descriptors = canonical_tuning_descriptors();
    let payload = serde_json::to_vec(&descriptors).unwrap_or_default();
    sha256_short_hex(&payload, 16)
}

/// Largest power of two `<= n`, clamped to `[1, 8]` (with `0 -> 1`).
#[inline]
pub fn floor_pow2_gpus(n: u32) -> u32 {
    match n {
        0 | 1 => 1,
        v => (1u32 << (31 - v.leading_zeros())).min(8),
    }
}

/// Three-state toggle (`auto | on | off`) accepting `1/0/true/false` parse aliases and JSON bools.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AutoBool {
    #[default]
    Auto,
    On,
    Off,
}

impl AutoBool {
    pub fn parse_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "1" | "on" | "true" | "yes" | "enabled" => Ok(Self::On),
            "0" | "off" | "false" | "no" | "disabled" => Ok(Self::Off),
            other => Err(Sm75Error::InvalidConfig(format!(
                "invalid tri-state value '{other}': expected auto, on, or off"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }

    #[inline]
    pub fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }
}

impl FromStr for AutoBool {
    type Err = Sm75Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse_str(s)
    }
}

impl Serialize for AutoBool {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for AutoBool {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let val = serde_json::Value::deserialize(deserializer)?;
        match val {
            serde_json::Value::Null => Ok(Self::Auto),
            serde_json::Value::Bool(true) => Ok(Self::On),
            serde_json::Value::Bool(false) => Ok(Self::Off),
            serde_json::Value::String(s) => Self::parse_str(&s).map_err(serde::de::Error::custom),
            serde_json::Value::Number(n) => match n.as_i64() {
                Some(1) => Ok(Self::On),
                Some(0) => Ok(Self::Off),
                _ => Err(serde::de::Error::custom(format!(
                    "expected auto/on/off or 0/1, got {n}"
                ))),
            },
            other => Err(serde::de::Error::custom(format!(
                "expected auto/on/off, got {other}"
            ))),
        }
    }
}

/// Optional `u32` that explicitly distinguishes `auto` from a user-pinned value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AutoU32 {
    #[default]
    Auto,
    Explicit(u32),
}

impl AutoU32 {
    pub fn parse_str(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        let v = trimmed.parse::<u32>().map_err(|_| {
            Sm75Error::InvalidConfig(format!(
                "invalid value '{raw}': expected 'auto' or non-negative integer"
            ))
        })?;
        Ok(Self::Explicit(v))
    }

    pub fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }

    pub fn to_cli_string(self) -> String {
        match self {
            Self::Auto => "auto".to_string(),
            Self::Explicit(v) => v.to_string(),
        }
    }
}

impl FromStr for AutoU32 {
    type Err = Sm75Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse_str(s)
    }
}

impl Serialize for AutoU32 {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Auto => serializer.serialize_str("auto"),
            Self::Explicit(v) => serializer.serialize_u32(*v),
        }
    }
}

impl<'de> Deserialize<'de> for AutoU32 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let val = serde_json::Value::deserialize(deserializer)?;
        match val {
            serde_json::Value::Null => Ok(Self::Auto),
            serde_json::Value::String(s) => Self::parse_str(&s).map_err(serde::de::Error::custom),
            serde_json::Value::Number(n) => {
                let v = n.as_u64().ok_or_else(|| {
                    serde::de::Error::custom(format!("expected non-negative integer, got {n}"))
                })?;
                Ok(Self::Explicit(v.min(u32::MAX as u64) as u32))
            }
            other => Err(serde::de::Error::custom(format!(
                "expected 'auto' or u32, got {other}"
            ))),
        }
    }
}

/// Optional `usize` that explicitly distinguishes `auto` from a user-pinned value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AutoUsize {
    #[default]
    Auto,
    Explicit(usize),
}

impl AutoUsize {
    pub fn parse_str(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") || trimmed == "0" {
            return Ok(Self::Auto);
        }
        let v = trimmed.parse::<usize>().map_err(|_| {
            Sm75Error::InvalidConfig(format!(
                "invalid value '{raw}': expected 'auto' or positive integer"
            ))
        })?;
        Ok(Self::Explicit(v))
    }

    pub fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }

    pub fn to_cli_string(self) -> String {
        match self {
            Self::Auto => "auto".to_string(),
            Self::Explicit(v) => v.to_string(),
        }
    }
}

impl FromStr for AutoUsize {
    type Err = Sm75Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse_str(s)
    }
}

impl Serialize for AutoUsize {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Auto => serializer.serialize_str("auto"),
            Self::Explicit(v) => serializer.serialize_u64(*v as u64),
        }
    }
}

impl<'de> Deserialize<'de> for AutoUsize {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let val = serde_json::Value::deserialize(deserializer)?;
        match val {
            serde_json::Value::Null => Ok(Self::Auto),
            serde_json::Value::String(s) => Self::parse_str(&s).map_err(serde::de::Error::custom),
            serde_json::Value::Number(n) => {
                let v = n.as_u64().ok_or_else(|| {
                    serde::de::Error::custom(format!("expected non-negative integer, got {n}"))
                })?;
                if v == 0 {
                    Ok(Self::Auto)
                } else {
                    Ok(Self::Explicit(v as usize))
                }
            }
            other => Err(serde::de::Error::custom(format!(
                "expected 'auto' or usize, got {other}"
            ))),
        }
    }
}

/// Vision/ViT VRAM residency policy (`ephemeral | resident | off`; accepts `"eager"` -> `resident`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VisionMode {
    #[default]
    Ephemeral,
    Resident,
    Off,
}

impl VisionMode {
    pub fn parse_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "ephemeral" | "1" | "true" | "on" | "yes" => Ok(Self::Ephemeral),
            "resident" | "eager" => Ok(Self::Resident),
            "off" | "disabled" | "0" | "false" | "no" => Ok(Self::Off),
            other => Err(Sm75Error::InvalidConfig(format!(
                "invalid vision_mode '{other}': expected ephemeral, resident, or off"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ephemeral => "ephemeral",
            Self::Resident => "resident",
            Self::Off => "off",
        }
    }

    #[inline]
    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    #[inline]
    pub fn is_resident(self) -> bool {
        matches!(self, Self::Resident)
    }
}

impl FromStr for VisionMode {
    type Err = Sm75Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse_str(s)
    }
}

impl Serialize for VisionMode {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for VisionMode {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let val = serde_json::Value::deserialize(deserializer)?;
        match val {
            serde_json::Value::Null => Ok(Self::Ephemeral),
            serde_json::Value::Bool(true) => Ok(Self::Ephemeral),
            serde_json::Value::Bool(false) => Ok(Self::Off),
            serde_json::Value::String(s) => Self::parse_str(&s).map_err(serde::de::Error::custom),
            other => Err(serde::de::Error::custom(format!(
                "expected vision_mode string, got {other}"
            ))),
        }
    }
}

/// Strictly lossless FP16+FP32 Prefill AllReduce route policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PrefillArRouteMode {
    #[default]
    Auto,
    DirectP2p,
    HierP2p,
    HostPinnedAsync,
    HostPinnedPipelined,
    Nccl,
    None,
}

impl PrefillArRouteMode {
    pub fn parse_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "nccl" => Ok(Self::Nccl),
            "none" => Ok(Self::None),
            "p2p" | "direct_p2p" | "direct-p2p" | "direct" | "butterfly" | "ce_butterfly" => {
                Ok(Self::DirectP2p)
            }
            "hier_p2p" | "hier-p2p" | "hier" | "pair_p2p" | "pair-p2p" => Ok(Self::HierP2p),
            "host" | "host_pinned_async" | "host-pinned-async" | "async_coarse" | "host_pinned" => {
                Ok(Self::HostPinnedAsync)
            }
            "host_pinned_pipelined"
            | "host-pinned-pipelined"
            | "host_pinned_pipe"
            | "pipelined" => Ok(Self::HostPinnedPipelined),
            other => Err(Sm75Error::InvalidConfig(format!(
                "invalid prefill_ar_route '{other}': expected lossless auto, direct_p2p, hier_p2p, host_pinned_async, host_pinned_pipelined, or nccl"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::DirectP2p => "direct_p2p",
            Self::HierP2p => "hier_p2p",
            Self::HostPinnedAsync => "host_pinned_async",
            Self::HostPinnedPipelined => "host_pinned_pipelined",
            Self::Nccl => "nccl",
            Self::None => "none",
        }
    }
}

impl FromStr for PrefillArRouteMode {
    type Err = Sm75Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse_str(s)
    }
}

impl Serialize for PrefillArRouteMode {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for PrefillArRouteMode {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let val = serde_json::Value::deserialize(deserializer)?;
        match val {
            serde_json::Value::Null => Ok(Self::Auto),
            serde_json::Value::String(s) => Self::parse_str(&s).map_err(serde::de::Error::custom),
            other => Err(serde::de::Error::custom(format!(
                "expected prefill_ar_route string, got {other}"
            ))),
        }
    }
}

/// Lossless FP16 P2P DMA collective mode (`auto | on | off | pinned | direct`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum P2pDmaModePolicy {
    #[default]
    Auto,
    On,
    Off,
    Pinned,
    Direct,
}

impl P2pDmaModePolicy {
    pub fn parse_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "1" | "on" | "true" | "yes" | "enabled" => Ok(Self::On),
            "0" | "off" | "false" | "no" | "disabled" => Ok(Self::Off),
            "pinned" | "host_pinned" | "host-pinned" => Ok(Self::Pinned),
            "direct" => Ok(Self::Direct),
            other => Err(Sm75Error::InvalidConfig(format!(
                "invalid p2p_dma_mode '{other}': expected lossless auto, on, off, pinned, or direct"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
            Self::Pinned => "pinned",
            Self::Direct => "direct",
        }
    }
}

impl FromStr for P2pDmaModePolicy {
    type Err = Sm75Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse_str(s)
    }
}

impl Serialize for P2pDmaModePolicy {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for P2pDmaModePolicy {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let val = serde_json::Value::deserialize(deserializer)?;
        match val {
            serde_json::Value::Null => Ok(Self::Auto),
            serde_json::Value::Bool(true) => Ok(Self::On),
            serde_json::Value::Bool(false) => Ok(Self::Off),
            serde_json::Value::String(s) => Self::parse_str(&s).map_err(serde::de::Error::custom),
            other => Err(serde::de::Error::custom(format!(
                "expected p2p_dma_mode string, got {other}"
            ))),
        }
    }
}

/// `.sm75pack` v2 weight cache mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PackCacheMode {
    #[default]
    Auto,
    Off,
    Readonly,
    Rebuild,
}

impl PackCacheMode {
    pub fn parse_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "1" | "true" | "on" | "yes" => Ok(Self::Auto),
            "off" | "0" | "false" | "no" | "disabled" => Ok(Self::Off),
            "readonly" | "read_only" | "read-only" | "ro" => Ok(Self::Readonly),
            "rebuild" | "force" | "overwrite" => Ok(Self::Rebuild),
            other => Err(Sm75Error::InvalidConfig(format!(
                "invalid pack_cache_mode '{other}': expected auto, off, readonly, or rebuild"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::Readonly => "readonly",
            Self::Rebuild => "rebuild",
        }
    }
}

impl FromStr for PackCacheMode {
    type Err = Sm75Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse_str(s)
    }
}

impl Serialize for PackCacheMode {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for PackCacheMode {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let val = serde_json::Value::deserialize(deserializer)?;
        match val {
            serde_json::Value::Null => Ok(Self::Auto),
            serde_json::Value::String(s) => Self::parse_str(&s).map_err(serde::de::Error::custom),
            other => Err(serde::de::Error::custom(format!(
                "expected pack_cache_mode string, got {other}"
            ))),
        }
    }
}

/// Qwen4 PLE/Engram host RAM residency policy (`auto | ram | mmap`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PleRamMode {
    #[default]
    Auto,
    Ram,
    Mmap,
}

impl PleRamMode {
    pub fn parse_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "ram" | "1" | "true" | "on" => Ok(Self::Ram),
            "mmap" | "disk" | "0" | "false" | "off" => Ok(Self::Mmap),
            other => Err(Sm75Error::InvalidConfig(format!(
                "invalid ple_ram_mode '{other}': expected auto, ram, or mmap"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ram => "ram",
            Self::Mmap => "mmap",
        }
    }
}

impl FromStr for PleRamMode {
    type Err = Sm75Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse_str(s)
    }
}

impl Serialize for PleRamMode {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for PleRamMode {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let val = serde_json::Value::deserialize(deserializer)?;
        match val {
            serde_json::Value::Null => Ok(Self::Auto),
            serde_json::Value::String(s) => Self::parse_str(&s).map_err(serde::de::Error::custom),
            other => Err(serde::de::Error::custom(format!(
                "expected ple_ram_mode string, got {other}"
            ))),
        }
    }
}

/// Resolved Dual-FP16 persistent weight cache level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DualFp16ResolvedMode {
    Off,
    SharedOnly,
    Full,
}

impl DualFp16ResolvedMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::SharedOnly => "shared_only",
            Self::Full => "full",
        }
    }
}

/// Provenance of one resolved runtime parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamSource {
    Cli,
    ConfigJson,
    Preset,
    Env,
    HwAuto,
    Default,
}

impl ParamSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cli => "cli",
            Self::ConfigJson => "config_json",
            Self::Preset => "preset",
            Self::Env => "env",
            Self::HwAuto => "hw_auto",
            Self::Default => "default",
        }
    }
}

/// One resolved runtime parameter entry with provenance and Chinese rationale.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedParam {
    pub key: String,
    pub value: serde_json::Value,
    pub source: ParamSource,
    pub reason_zh: String,
}

/// Non-default internal/debug `SM75_*` environment override detected in the host process.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugEnvOverride {
    pub env_var: String,
    pub value: String,
    pub category: String,
    pub description_zh: String,
}

/// Consolidated typed debug & tuning environment overrides scanned once via
/// `DebugOverrides::from_env()` and hashed directly into `EffectiveRuntimeConfig::config_fingerprint`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugOverrides {
    pub entries: Vec<DebugEnvOverride>,
    /// Explicit `SM75_IDLE_COALESCE_MS` override (`0..=500`, Issue #20 Arm 04 fix).
    pub idle_coalesce_ms_env: Option<u64>,
    /// Explicit `SM75_PACKED_PREFILL_WAIT_MS` override (`0..=2000`).
    pub packed_prefill_wait_ms_env: Option<u64>,
    /// Explicit `SM75_MUSE_RADIX_SLOTS` override (`0..=16`).
    pub muse_radix_slots_env: Option<u32>,
    /// Explicit `SM75_BETA9_HC_FP16_FUSED` A/B rollback override (`None` = lossless fast-path `true`).
    #[serde(default)]
    pub beta9_hc_fp16_fused: Option<bool>,
    /// Explicit `SM75_BETA9_QSA_REV32K` A/B rollback override (`None` = lossless fast-path `true`).
    #[serde(default)]
    pub beta9_qsa_rev32k: Option<bool>,
    /// Explicit `SM75_BETA9_SPLIT_INDEX_QK` A/B rollback override (`None` = lossless fast-path `true`).
    #[serde(default)]
    pub beta9_split_index_qk: Option<bool>,
    /// Explicit `SM75_BETA9_MOE_GDN_STRIDED` A/B rollback override (`None` = lossless fast-path `true`).
    #[serde(default)]
    pub beta9_moe_gdn_strided: Option<bool>,
    /// Explicit `SM75_BETA9_ASYNC_AG_I32` A/B rollback override (`None` = lossless fast-path `true`).
    #[serde(default)]
    pub beta9_async_ag_i32: Option<bool>,
    /// Explicit `SM75_BETA9_SP4_L0_PLE` A/B rollback override (`None` = lossless fast-path `true`).
    #[serde(default)]
    pub beta9_sp4_l0_ple: Option<bool>,
    /// Explicit `SM75_PREFILL_AR_FORCE_FP16=1` rollback forcing lossless FP16 Prefill AR.
    #[serde(default)]
    pub prefill_ar_force_fp16: bool,
    /// Explicit `SM75_PREFILL_AR_ONEWAY_D2H=1` debug mode (INT8 D2H only, FP16 H2D).
    #[serde(default)]
    pub prefill_ar_oneway_d2h: bool,
    /// Explicit `SM75_QSA_INDEXER_FORCE_FP16=1` rollback forcing lossless FP16 QSA Pool-2.
    #[serde(default)]
    pub qsa_indexer_force_fp16: bool,
    pub force_prefill_ar_probe: bool,
    pub force_eager: bool,
    pub skip_warmup: bool,
    pub allow_synthetic_gpu: bool,
    /// Deterministic 16-char SHA-256 fingerprint covering all active override key=value pairs.
    pub fingerprint: String,
}

impl DebugOverrides {
    fn parse_bool_flag(raw: &str) -> bool {
        matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        )
    }

    fn parse_opt_bool_flag(raw: &str) -> Option<bool> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "yes" => Some(true),
            "0" | "false" | "off" | "no" => Some(false),
            _ => None,
        }
    }

    #[inline]
    pub fn hc_fp16_fused_enabled(&self) -> bool {
        self.beta9_hc_fp16_fused.unwrap_or(true)
    }

    #[inline]
    pub fn qsa_rev32k_enabled(&self) -> bool {
        self.beta9_qsa_rev32k.unwrap_or(true)
    }

    #[inline]
    pub fn split_index_qk_enabled(&self) -> bool {
        self.beta9_split_index_qk.unwrap_or(true)
    }

    #[inline]
    pub fn moe_gdn_strided_enabled(&self) -> bool {
        self.beta9_moe_gdn_strided.unwrap_or(true)
    }

    #[inline]
    pub fn async_ag_i32_enabled(&self) -> bool {
        self.beta9_async_ag_i32.unwrap_or(true)
    }

    #[inline]
    pub fn sp4_l0_ple_enabled(&self) -> bool {
        self.beta9_sp4_l0_ple.unwrap_or(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_fingerprint(
        entries: &[DebugEnvOverride],
        idle_coalesce_ms_env: Option<u64>,
        packed_prefill_wait_ms_env: Option<u64>,
        muse_radix_slots_env: Option<u32>,
        beta9_hc_fp16_fused: Option<bool>,
        beta9_qsa_rev32k: Option<bool>,
        beta9_split_index_qk: Option<bool>,
        beta9_moe_gdn_strided: Option<bool>,
        beta9_async_ag_i32: Option<bool>,
        beta9_sp4_l0_ple: Option<bool>,
        prefill_ar_force_fp16: bool,
        prefill_ar_oneway_d2h: bool,
        qsa_indexer_force_fp16: bool,
    ) -> String {
        let payload = serde_json::json!({
            "entries": entries.iter().map(|e| (&e.env_var, &e.value)).collect::<Vec<_>>(),
            "idle_coalesce_ms_env": idle_coalesce_ms_env,
            "packed_prefill_wait_ms_env": packed_prefill_wait_ms_env,
            "muse_radix_slots_env": muse_radix_slots_env,
            "beta9_hc_fp16_fused": beta9_hc_fp16_fused,
            "beta9_qsa_rev32k": beta9_qsa_rev32k,
            "beta9_split_index_qk": beta9_split_index_qk,
            "beta9_moe_gdn_strided": beta9_moe_gdn_strided,
            "beta9_async_ag_i32": beta9_async_ag_i32,
            "beta9_sp4_l0_ple": beta9_sp4_l0_ple,
            "prefill_ar_force_fp16": prefill_ar_force_fp16,
            "prefill_ar_oneway_d2h": prefill_ar_oneway_d2h,
            "qsa_indexer_force_fp16": qsa_indexer_force_fp16,
        });
        sha256_short_hex(&serde_json::to_vec(&payload).unwrap_or_default(), 16)
    }

    /// Pure constructor from an iterator of `(key, value)` pairs (ideal for deterministic tests).
    pub fn from_iter<I, K, V>(vars: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
        V: AsRef<str>,
    {
        let collected: Vec<(String, String)> = vars
            .into_iter()
            .map(|(k, v)| (k.as_ref().trim().to_string(), v.as_ref().trim().to_string()))
            .filter(|(k, v)| k.starts_with("SM75_") && !v.is_empty())
            .collect();

        let entries = scan_debug_env_overrides_from_iter(
            collected.iter().map(|(k, v)| (k.as_str(), v.as_str())),
        );
        let mut idle_coalesce_ms_env = None;
        let mut packed_prefill_wait_ms_env = None;
        let mut muse_radix_slots_env = None;
        let mut beta9_hc_fp16_fused = None;
        let mut beta9_qsa_rev32k = None;
        let mut beta9_split_index_qk = None;
        let mut beta9_moe_gdn_strided = None;
        let mut beta9_async_ag_i32 = None;
        let mut beta9_sp4_l0_ple = None;
        let mut prefill_ar_force_fp16 = false;
        let mut prefill_ar_oneway_d2h = false;
        let mut qsa_indexer_force_fp16 = false;
        let mut force_prefill_ar_probe = false;
        let mut force_eager = false;
        let mut skip_warmup = false;
        let mut allow_synthetic_gpu = false;

        for (k, v) in &collected {
            match k.as_str() {
                "SM75_IDLE_COALESCE_MS" => {
                    if let Ok(ms) = v.parse::<u64>() {
                        idle_coalesce_ms_env = Some(ms.min(500));
                    }
                }
                "SM75_PACKED_PREFILL_WAIT_MS" => {
                    if let Ok(ms) = v.parse::<u64>() {
                        packed_prefill_wait_ms_env = Some(ms.min(2000));
                    }
                }
                "SM75_MUSE_RADIX_SLOTS" => {
                    if let Ok(slots) = v.parse::<u32>() {
                        muse_radix_slots_env = Some(slots.min(MAX_MUSE_RADIX_SLOTS));
                    }
                }
                "SM75_BETA9_HC_FP16_FUSED" => beta9_hc_fp16_fused = Self::parse_opt_bool_flag(v),
                "SM75_BETA9_QSA_REV32K" => beta9_qsa_rev32k = Self::parse_opt_bool_flag(v),
                "SM75_BETA9_SPLIT_INDEX_QK" => beta9_split_index_qk = Self::parse_opt_bool_flag(v),
                "SM75_BETA9_MOE_GDN_STRIDED" => {
                    beta9_moe_gdn_strided = Self::parse_opt_bool_flag(v)
                }
                "SM75_BETA9_ASYNC_AG_I32" => beta9_async_ag_i32 = Self::parse_opt_bool_flag(v),
                "SM75_BETA9_SP4_L0_PLE" => beta9_sp4_l0_ple = Self::parse_opt_bool_flag(v),
                "SM75_PREFILL_AR_FORCE_FP16" => prefill_ar_force_fp16 = Self::parse_bool_flag(v),
                "SM75_PREFILL_AR_ONEWAY_D2H" => prefill_ar_oneway_d2h = Self::parse_bool_flag(v),
                "SM75_QSA_INDEXER_FORCE_FP16" => qsa_indexer_force_fp16 = Self::parse_bool_flag(v),
                "SM75_FORCE_PREFILL_AR_PROBE" => force_prefill_ar_probe = Self::parse_bool_flag(v),
                "SM75_FORCE_EAGER" => force_eager = Self::parse_bool_flag(v),
                "SM75_SKIP_WARMUP" => skip_warmup = Self::parse_bool_flag(v),
                "SM75_ALLOW_SYNTHETIC_GPU" => allow_synthetic_gpu = Self::parse_bool_flag(v),
                _ => {}
            }
        }

        let fingerprint = Self::compute_fingerprint(
            &entries,
            idle_coalesce_ms_env,
            packed_prefill_wait_ms_env,
            muse_radix_slots_env,
            beta9_hc_fp16_fused,
            beta9_qsa_rev32k,
            beta9_split_index_qk,
            beta9_moe_gdn_strided,
            beta9_async_ag_i32,
            beta9_sp4_l0_ple,
            prefill_ar_force_fp16,
            prefill_ar_oneway_d2h,
            qsa_indexer_force_fp16,
        );
        Self {
            entries,
            idle_coalesce_ms_env,
            packed_prefill_wait_ms_env,
            muse_radix_slots_env,
            beta9_hc_fp16_fused,
            beta9_qsa_rev32k,
            beta9_split_index_qk,
            beta9_moe_gdn_strided,
            beta9_async_ag_i32,
            beta9_sp4_l0_ple,
            prefill_ar_force_fp16,
            prefill_ar_oneway_d2h,
            qsa_indexer_force_fp16,
            force_prefill_ar_probe,
            force_eager,
            skip_warmup,
            allow_synthetic_gpu,
            fingerprint,
        }
    }

    /// Construct from an explicit `Vec<DebugEnvOverride>` without reading process env.
    pub fn from_entries(mut entries: Vec<DebugEnvOverride>) -> Self {
        entries.sort_by(|a, b| a.env_var.cmp(&b.env_var));
        let find_opt_bool = |name: &str| {
            entries
                .iter()
                .find(|e| e.env_var == name)
                .and_then(|e| Self::parse_opt_bool_flag(&e.value))
        };
        let beta9_hc_fp16_fused = find_opt_bool("SM75_BETA9_HC_FP16_FUSED");
        let beta9_qsa_rev32k = find_opt_bool("SM75_BETA9_QSA_REV32K");
        let beta9_split_index_qk = find_opt_bool("SM75_BETA9_SPLIT_INDEX_QK");
        let beta9_moe_gdn_strided = find_opt_bool("SM75_BETA9_MOE_GDN_STRIDED");
        let beta9_async_ag_i32 = find_opt_bool("SM75_BETA9_ASYNC_AG_I32");
        let beta9_sp4_l0_ple = find_opt_bool("SM75_BETA9_SP4_L0_PLE");
        let prefill_ar_force_fp16 = entries
            .iter()
            .any(|e| e.env_var == "SM75_PREFILL_AR_FORCE_FP16" && Self::parse_bool_flag(&e.value));
        let prefill_ar_oneway_d2h = entries
            .iter()
            .any(|e| e.env_var == "SM75_PREFILL_AR_ONEWAY_D2H" && Self::parse_bool_flag(&e.value));
        let qsa_indexer_force_fp16 = entries
            .iter()
            .any(|e| e.env_var == "SM75_QSA_INDEXER_FORCE_FP16" && Self::parse_bool_flag(&e.value));
        let force_prefill_ar_probe = entries
            .iter()
            .any(|e| e.env_var == "SM75_FORCE_PREFILL_AR_PROBE" && Self::parse_bool_flag(&e.value));
        let force_eager = entries
            .iter()
            .any(|e| e.env_var == "SM75_FORCE_EAGER" && Self::parse_bool_flag(&e.value));
        let skip_warmup = entries
            .iter()
            .any(|e| e.env_var == "SM75_SKIP_WARMUP" && Self::parse_bool_flag(&e.value));
        let allow_synthetic_gpu = entries
            .iter()
            .any(|e| e.env_var == "SM75_ALLOW_SYNTHETIC_GPU" && Self::parse_bool_flag(&e.value));
        let fingerprint = Self::compute_fingerprint(
            &entries,
            None,
            None,
            None,
            beta9_hc_fp16_fused,
            beta9_qsa_rev32k,
            beta9_split_index_qk,
            beta9_moe_gdn_strided,
            beta9_async_ag_i32,
            beta9_sp4_l0_ple,
            prefill_ar_force_fp16,
            prefill_ar_oneway_d2h,
            qsa_indexer_force_fp16,
        );
        Self {
            entries,
            idle_coalesce_ms_env: None,
            packed_prefill_wait_ms_env: None,
            muse_radix_slots_env: None,
            beta9_hc_fp16_fused,
            beta9_qsa_rev32k,
            beta9_split_index_qk,
            beta9_moe_gdn_strided,
            beta9_async_ag_i32,
            beta9_sp4_l0_ple,
            prefill_ar_force_fp16,
            prefill_ar_oneway_d2h,
            qsa_indexer_force_fp16,
            force_prefill_ar_probe,
            force_eager,
            skip_warmup,
            allow_synthetic_gpu,
            fingerprint,
        }
    }

    /// Scan live process environment variables into a single typed `DebugOverrides` snapshot.
    pub fn from_env() -> Self {
        Self::from_iter(std::env::vars())
    }
}

/// Mode for `EffectiveRuntimeConfig::to_cli_args`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CliEmitMode {
    /// Only emit flags differing from canonical `auto`/default values (plus model/topology essentials).
    Minimal,
    /// Emit all resolved parameters explicitly as pure CLI flags (0 `SM75_*` env vars).
    Explicit,
}

/// Probed or synthetically injected hardware topology profile driving deterministic `auto` scaling.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HardwareTopologyProfile {
    pub visible_gpus: u32,
    pub device_ids: Vec<i32>,
    pub per_gpu_vram_bytes: u64,
    pub num_sms: u32,
    pub host_ram_bytes: u64,
    pub cpu_cores: usize,
    pub all_pairs_p2p: bool,
    pub intra_pair_p2p: bool,
    pub switch_full_mesh: bool,
    pub has_pcie_switch_pairs: bool,
    pub dual_root_complex: bool,
    pub numa_node_count: u32,
    pub probed_pix_group_size: u32,
    pub has_nccl: bool,
    pub gpu_name: String,
}

impl Default for HardwareTopologyProfile {
    fn default() -> Self {
        Self::for_synthetic(4, 16.0, 56, false, 64.0)
    }
}

/// Parse a `CUDA_VISIBLE_DEVICES` CSV string (e.g. `"0,1,2,3"` or `"2,3"`) into device IDs.
pub fn parse_cuda_visible_devices(raw: &str) -> Option<Vec<i32>> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("nodevfiles")
        || trimmed == "-1"
    {
        return None;
    }
    let mut ids = Vec::new();
    for tok in trimmed.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(id) = t.parse::<i32>() {
            if id >= 0 {
                ids.push(id);
            }
        } else {
            // UUID / MIG token counts as one visible GPU slot.
            ids.push(ids.len() as i32);
        }
    }
    if ids.is_empty() {
        None
    } else {
        Some(ids)
    }
}

impl HardwareTopologyProfile {
    /// Construct a deterministic synthetic hardware profile for unit tests and offline planning.
    pub fn for_synthetic(
        gpus: u32,
        vram_gib: f64,
        num_sms: u32,
        switch_full_mesh: bool,
        host_ram_gib: f64,
    ) -> Self {
        let visible_gpus = gpus.max(1);
        let device_ids: Vec<i32> = (0..visible_gpus as i32).collect();
        let per_gpu_vram_bytes = if vram_gib.is_finite() && vram_gib > 0.0 {
            (vram_gib * GIB_F64).round() as u64
        } else {
            16 * GIB
        };
        let host_ram_bytes = if host_ram_gib.is_finite() && host_ram_gib > 0.0 {
            (host_ram_gib * GIB_F64).round() as u64
        } else {
            64 * GIB
        };
        let all_pairs_p2p = switch_full_mesh && visible_gpus > 1;
        let intra_pair_p2p = visible_gpus >= 2;
        let probed_pix_group_size = if visible_gpus <= 1 {
            1
        } else if switch_full_mesh {
            visible_gpus.min(4)
        } else if visible_gpus >= 8 {
            4
        } else {
            2
        };
        let gpu_name = if per_gpu_vram_bytes >= 20 * GIB {
            "Titan RTX (24 GiB)".to_string()
        } else if per_gpu_vram_bytes <= 12 * GIB {
            "RTX 2080 Ti (11 GiB)".to_string()
        } else {
            "Tesla T10 (16 GiB)".to_string()
        };
        Self {
            visible_gpus,
            device_ids,
            per_gpu_vram_bytes,
            num_sms: num_sms.max(1),
            host_ram_bytes,
            cpu_cores: 32,
            all_pairs_p2p,
            intra_pair_p2p,
            switch_full_mesh,
            has_pcie_switch_pairs: switch_full_mesh,
            dual_root_complex: false,
            numa_node_count: 1,
            probed_pix_group_size,
            has_nccl: visible_gpus > 1,
            gpu_name,
        }
    }

    /// Construct a `HardwareTopologyProfile` from the authoritative `crate::hw::HostTopology`.
    pub fn from_host_topology(topo: &crate::hw::HostTopology) -> Self {
        let visible_gpus = topo.visible_gpus();
        Self {
            visible_gpus,
            device_ids: topo.device_ids(),
            per_gpu_vram_bytes: topo.min_vram_bytes(),
            num_sms: topo.min_sm_count(),
            host_ram_bytes: topo.cgroup_mem.effective_ram_bytes,
            cpu_cores: topo.limits.cpu_cores.max(1),
            all_pairs_p2p: topo.all_pairs_p2p,
            intra_pair_p2p: topo.intra_pair_p2p,
            switch_full_mesh: topo.switch_full_mesh,
            has_pcie_switch_pairs: topo.switch_full_mesh || topo.has_pcie_switch_pairs,
            dual_root_complex: topo.dual_root_complex,
            numa_node_count: topo.distinct_numa_nodes().max(1) as u32,
            probed_pix_group_size: topo.pix_group_size.clamp(1, visible_gpus),
            has_nccl: topo.has_nccl,
            gpu_name: topo.primary_gpu_name().to_string(),
        }
    }

    /// Verified intra-group UVA P2P DCP upper bound for `(tp, arch)` (never trusts `has_nccl`).
    pub fn max_dcp_for_tp(&self, tp: u32, arch: ModelArch) -> u32 {
        crate::hw::max_dcp_for_tp_raw(
            tp,
            arch,
            self.all_pairs_p2p,
            self.intra_pair_p2p,
            self.probed_pix_group_size,
            self.dual_root_complex,
        )
    }

    /// Reference 4×T10 (`16 GiB`, `56 SM`, `64 GiB RAM`, non-switch) hardware profile.
    pub fn reference_4xt10() -> Self {
        Self::for_synthetic(4, 16.0, 56, false, 64.0)
    }

    /// Detect host GPUs/VRAM/RAM/NUMA respecting `cuda_visible_devices` (CLI or
    /// `CUDA_VISIBLE_DEVICES`), delegating to `HostTopology::detect_host_only` so
    /// `dual_root_complex` and `numa_node_count` are populated from real PCIe/NUMA topology.
    pub fn detect_or_fallback(cuda_visible_devices: Option<&str>) -> Self {
        let host_topo = crate::hw::HostTopology::detect_host_only(cuda_visible_devices);
        Self::from_host_topology(&host_topo)
    }

    #[inline]
    pub fn per_gpu_vram_gib(&self) -> f64 {
        (self.per_gpu_vram_bytes as f64) / GIB_F64
    }

    #[inline]
    pub fn host_ram_gib(&self) -> f64 {
        (self.host_ram_bytes as f64) / GIB_F64
    }
}

/// First-class named hardware/workload presets (`--preset <name>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NamedPreset {
    #[serde(rename = "auto")]
    Auto,
    #[serde(rename = "long")]
    Long,
    #[serde(rename = "multi")]
    Multi,
    #[serde(rename = "4xt10-peak")]
    FourXT10Peak,
    #[serde(rename = "2xt10")]
    TwoXT10,
    #[serde(rename = "8xt10-tp8")]
    EightXT10Tp8,
    #[serde(rename = "8xt10-dp2tp4")]
    EightXT10Dp2Tp4,
    #[serde(rename = "4xt10-dp2tp2")]
    FourXT10Dp2Tp2,
    #[serde(rename = "11g")]
    Vram11g,
    #[serde(rename = "24g")]
    Vram24g,
}

impl NamedPreset {
    pub const ALL: &'static [NamedPreset] = &[
        Self::Auto,
        Self::Long,
        Self::Multi,
        Self::FourXT10Peak,
        Self::TwoXT10,
        Self::EightXT10Tp8,
        Self::EightXT10Dp2Tp4,
        Self::FourXT10Dp2Tp2,
        Self::Vram11g,
        Self::Vram24g,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Long => "long",
            Self::Multi => "multi",
            Self::FourXT10Peak => "4xt10-peak",
            Self::TwoXT10 => "2xt10",
            Self::EightXT10Tp8 => "8xt10-tp8",
            Self::EightXT10Dp2Tp4 => "8xt10-dp2tp4",
            Self::FourXT10Dp2Tp2 => "4xt10-dp2tp2",
            Self::Vram11g => "11g",
            Self::Vram24g => "24g",
        }
    }

    pub fn description_zh(self) -> &'static str {
        match self {
            Self::Auto => "按探测硬件自动动态缩放（4×T10 精确命中 v0.2.1 峰值）",
            Self::Long => "单流超长上下文优先（最大化单请求 KV 窗口、0ms 合并延迟）",
            Self::Multi => "高并发吞吐优先（8 卡自动推荐 DP=2×TP=4，4 卡提升并发槽位）",
            Self::FourXT10Peak => "4×T10 (16 GiB) 实测峰值基准（TP=4, EP=4, DCP=2, 12K Prefill）",
            Self::TwoXT10 => "2×T10 (16 GiB) 双卡平衡配置（TP=2, EP=2, DCP=1）",
            Self::EightXT10Tp8 => "8×T10 单岛超长上下文（TP=8, EP=4, DCP=4, 自动开启 Skinny MoE）",
            Self::EightXT10Dp2Tp4 => "8×T10 双岛高吞吐（DP=2×TP=4, EP=4, DCP=2）",
            Self::FourXT10Dp2Tp2 => "4×T10 双岛低时延（DP=2×TP=2, EP=2, DCP=1）",
            Self::Vram11g => "11 GiB 紧显存护航（RTX 2080 Ti 等，保守 Arena 与 2K/5K 分块防 OOM）",
            Self::Vram24g => "24 GiB 大显存加速（Titan RTX / RTX 6000，自动启用 Dual-FP16 与 Skinny MoE）",
        }
    }

    pub fn apply_to(self, cfg: &mut RtTuningConfig, hw: &HardwareTopologyProfile) {
        cfg.preset = Some(self.as_str().to_string());
        match self {
            Self::Auto => {}
            Self::Long => {
                cfg.max_model_len = -1;
                cfg.max_num_seqs = 1;
                cfg.idle_coalesce_ms = Some(0);
                cfg.kv_cache_dtype = KvCacheDType::Fp8;
                cfg.vision_mode = VisionMode::Ephemeral;
            }
            Self::Multi => {
                if hw.visible_gpus >= 8 {
                    cfg.tp = Some(4);
                    cfg.dp = Some(2);
                    cfg.max_num_seqs = 4;
                } else {
                    cfg.tp = Some(floor_pow2_gpus(hw.visible_gpus));
                    cfg.dp = Some(1);
                    cfg.max_num_seqs = 8;
                }
                cfg.idle_coalesce_ms = Some(DEFAULT_IDLE_COALESCE_MS);
                cfg.kv_cache_dtype = KvCacheDType::Fp8;
                cfg.vision_mode = VisionMode::Ephemeral;
            }
            Self::FourXT10Peak => {
                cfg.tp = Some(4);
                cfg.dp = Some(1);
                cfg.ep = None;
                cfg.dcp = None;
                cfg.max_model_len = -1;
                cfg.max_num_seqs = 4;
                cfg.kv_cache_dtype = KvCacheDType::Fp8;
                cfg.precision_mode = PrecisionMode::Fp16Quality;
                cfg.dense_quant = DenseQuantMode::Fp16;
                cfg.lm_head_quant = LmHeadQuantMode::Fp16;
                cfg.prefill_chunk_12k = AutoBool::Auto;
                cfg.prefill_ws_mb = AutoUsize::Auto;
                cfg.dual_fp16_cache = AutoBool::Auto;
                cfg.prefill_pingpong = AutoBool::Auto;
                cfg.vision_mode = VisionMode::Ephemeral;
            }
            Self::TwoXT10 => {
                cfg.tp = Some(2);
                cfg.dp = Some(1);
                cfg.ep = None;
                cfg.dcp = None;
                cfg.max_model_len = -1;
                cfg.max_num_seqs = 4;
                cfg.kv_cache_dtype = KvCacheDType::Fp8;
                cfg.vision_mode = VisionMode::Ephemeral;
            }
            Self::EightXT10Tp8 => {
                cfg.tp = Some(8);
                cfg.dp = Some(1);
                cfg.ep = None;
                cfg.dcp = None;
                cfg.max_model_len = -1;
                cfg.max_num_seqs = 4;
                cfg.kv_cache_dtype = KvCacheDType::Fp8;
                cfg.skinny_moe_nvfp4 = AutoBool::Auto;
                cfg.vision_mode = VisionMode::Ephemeral;
            }
            Self::EightXT10Dp2Tp4 => {
                cfg.tp = Some(4);
                cfg.dp = Some(2);
                cfg.ep = None;
                cfg.dcp = None;
                cfg.max_model_len = -1;
                cfg.max_num_seqs = 4;
                cfg.kv_cache_dtype = KvCacheDType::Fp8;
                cfg.dp_max_queued_token_imbalance = Some(DEFAULT_DP_MAX_QUEUED_TOKEN_IMBALANCE);
                cfg.vision_mode = VisionMode::Ephemeral;
            }
            Self::FourXT10Dp2Tp2 => {
                cfg.tp = Some(2);
                cfg.dp = Some(2);
                cfg.ep = None;
                cfg.dcp = None;
                cfg.max_model_len = -1;
                cfg.max_num_seqs = 4;
                cfg.kv_cache_dtype = KvCacheDType::Fp8;
                cfg.dp_max_queued_token_imbalance = Some(DEFAULT_DP_MAX_QUEUED_TOKEN_IMBALANCE);
                cfg.vision_mode = VisionMode::Ephemeral;
            }
            Self::Vram11g => {
                cfg.kv_cache_dtype = KvCacheDType::Fp8;
                cfg.max_num_seqs = 2;
                cfg.gpu_memory_utilization = 0.88;
                cfg.prefill_chunk_12k = AutoBool::Off;
                cfg.prefill_ws_mb = AutoUsize::Auto;
                cfg.dual_fp16_cache = AutoBool::Off;
                cfg.skinny_moe_nvfp4 = AutoBool::Off;
                cfg.vision_mode = VisionMode::Ephemeral;
            }
            Self::Vram24g => {
                cfg.kv_cache_dtype = KvCacheDType::Fp8;
                cfg.max_num_seqs = 4;
                cfg.gpu_memory_utilization = 0.90;
                cfg.prefill_chunk_12k = AutoBool::Auto;
                cfg.dual_fp16_cache = AutoBool::Auto;
                cfg.skinny_moe_nvfp4 = AutoBool::Auto;
                cfg.vision_mode = VisionMode::Ephemeral;
            }
        }
    }
}

impl FromStr for NamedPreset {
    type Err = Sm75Error;

    fn from_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "long" => Ok(Self::Long),
            "multi" => Ok(Self::Multi),
            "4xt10-peak" | "4xt10_peak" | "4xt10" => Ok(Self::FourXT10Peak),
            "2xt10" | "2xt10-peak" | "2xt10_peak" => Ok(Self::TwoXT10),
            "8xt10-tp8" | "8xt10_tp8" | "tp8" => Ok(Self::EightXT10Tp8),
            "8xt10-dp2tp4" | "8xt10_dp2tp4" | "dp2tp4" => Ok(Self::EightXT10Dp2Tp4),
            "4xt10-dp2tp2" | "4xt10_dp2tp2" | "dp2tp2" => Ok(Self::FourXT10Dp2Tp2),
            "11g" | "vram-11g" | "vram_11g" | "2080ti" => Ok(Self::Vram11g),
            "24g" | "vram-24g" | "vram_24g" | "titan" | "rtx6000" => Ok(Self::Vram24g),
            other => Err(Sm75Error::InvalidConfig(format!(
                "unknown preset '{other}': expected one of auto, long, multi, 4xt10-peak, 2xt10, 8xt10-tp8, 8xt10-dp2tp4, 4xt10-dp2tp2, 11g, 24g"
            ))),
        }
    }
}

/// Complete requested runtime tuning configuration covering all C-508 fields plus all 15+
/// promoted first-class v0.2.2-beta2 parameters (Single Source of Truth, Contract `C-701`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RtTuningConfig {
    // Tier 1: Model, preset, topology, capacity & speculative decoding
    pub model_path: String,
    pub served_model_name: String,
    pub arch: String,
    pub quant: String,
    pub preset: Option<String>,
    /// Tensor parallel degree (`None` = `auto` via `floor_pow2(visible_gpus / dp)`).
    pub tp: Option<u32>,
    /// Data parallel replica count (`None` = `auto` -> `1`, or `2` under `multi`/8-GPU preset).
    pub dp: Option<u32>,
    /// Expert parallel degree (`None` = `auto` -> `min(tp, 4)` for Qwen4 MoE, `1` for dense).
    pub ep: Option<u32>,
    /// Decode context parallel degree (`None` = `auto`).
    pub dcp: Option<u32>,
    pub cuda_visible_devices: Option<String>,
    pub max_model_len: i64,
    pub max_num_seqs: u32,
    #[serde(serialize_with = "serialize_clean_f32")]
    pub gpu_memory_utilization: f32,
    pub spec_method: String,
    pub draft_model: Option<String>,
    pub num_speculative_tokens: Option<u32>,
    /// Adaptive speculative drafting switch (explicitly defaults to `true`!).
    pub spec_adaptive: bool,

    // Tier 2: KV cache, multi-tier state, multimodal & fast loading
    pub kv_cache_dtype: KvCacheDType,
    pub enable_prefix_caching: bool,
    /// Opt-in Muse-Glimmer same-island Radix SWA snapshot slots (`0` = off, `1..=16`, PR #23).
    pub muse_radix_slots: u32,
    /// Host pinned RAM KV offload quota in GiB (`None` = `auto` dynamically capped up to `16.0 GiB`).
    #[serde(serialize_with = "serialize_clean_opt_f32")]
    pub kv_cpu_offload_gb: Option<f32>,
    /// Optional L3 V5 SSD prefix cache directory (`None` = disabled by default).
    pub ssd_cache_dir: Option<String>,
    pub ssd_cache_max_gb: u64,
    pub ssd_cache_interval_tokens: u32,
    /// Promoted: Pool 3 GPU checkpoint slot cap (`None` = auto, clamped `0..=64`).
    pub pool3_max_slots: Option<u32>,
    /// Promoted: Pool 3 host spill slot count (`None` = auto, `64` on 4×T10 64G DP=1).
    pub pool3_host_spill_slots: Option<usize>,
    /// Promoted: Enable Premix L2 host state tier (default `true`).
    pub enable_premix_l2: bool,
    /// Promoted: Optional L2 host state tier maximum slot cap (`None` = auto from RAM budget).
    pub l2_state_max_slots: Option<usize>,
    /// Vision/ViT residency mode (`ephemeral | resident | off`; accepts `"eager"` -> `resident`).
    pub vision_mode: VisionMode,
    pub max_images_per_prompt: u32,
    pub max_videos_per_prompt: u32,
    #[serde(serialize_with = "serialize_clean_f32")]
    pub video_fps: f32,
    pub video_max_frames: u32,
    pub max_audios_per_prompt: u32,
    pub image_embed_cache_mb: usize,
    pub image_decode_concurrency: usize,
    /// Promoted: Allowed remote image download hostnames (comma-separated allowlist).
    pub image_allowed_hosts: Option<String>,
    pub pack_cache_mode: PackCacheMode,
    pub pack_cache_dir: Option<String>,
    /// Optional `.sm75pack` disk quota in GiB (`0` = unlimited, `>0` enables LRU eviction).
    pub pack_cache_max_gb: u32,
    pub pack_read_threads: Option<usize>,
    pub pack_async_commit: bool,
    #[serde(serialize_with = "serialize_clean_f32")]
    pub load_prefetch_budget_gb: f32,
    pub ple_ram_mode: PleRamMode,
    pub host_malloc_trim_secs: u64,
    /// Promoted: Optional explicit `libvllm_sm75_aot.so` path override.
    pub aot_lib_path: Option<String>,
    /// Promoted: Optional explicit `libhumming_sm75_aot.so` path override.
    pub humming_lib_path: Option<String>,

    // Tier 3: Precision, prefill, kernel tuning, scheduler coalescing, collectives & server
    pub precision_mode: PrecisionMode,
    pub dense_quant: DenseQuantMode,
    pub lm_head_quant: LmHeadQuantMode,
    /// Orthogonal Prefill AllReduce wire precision (`fp16` lossless default | `int8`).
    pub prefill_ar_dtype: PrefillArDType,
    /// Orthogonal QSA10 Indexer Pool-2 compressed-K dtype (`fp16` default | `int8` SoA 132B).
    pub qsa_indexer_dtype: QsaIndexerDType,
    /// Orthogonal Qwen4 MoE Prefill accumulator policy (`auto` default | `fp32` | `fp16_prescaled`).
    pub moe_prefill_accum: MoePrefillAccumMode,
    #[serde(serialize_with = "serialize_clean_f32")]
    pub int8_sqnr_min_db: f32,
    pub prefill_chunk_12k: AutoBool,
    pub max_num_batched_tokens: Option<u32>,
    pub long_prefill_token_threshold: u32,
    pub prefill_ws_mb: AutoUsize,
    pub dual_fp16_cache: AutoBool,
    /// Promoted (beta9): 4-slot LRU FP8->FP16 half-precision dense weight ring (`auto | on | off`).
    pub fp8_half_ring: AutoBool,
    /// Promoted: 2-MB prefill ping-pong overlap (`auto | on | off`).
    pub prefill_pingpong: AutoBool,
    /// Promoted: Skinny NVFP4 MoE duplicate VEC4 layout (`auto | on | off`).
    pub skinny_moe_nvfp4: AutoBool,
    /// Promoted: Adaptive QSA Bq=2 minimum visible sequence length (`auto | u32`, auto = `0`).
    pub qsa_bq2_min_vis: AutoU32,
    /// Promoted: 2-CTA FP32 NVFP4 MoE prefill kernel (`auto | on | off`).
    pub moe_nvfp4_2cta: AutoBool,
    /// Promoted: Active MoE experts per token (`None` = arch default, `8` on Qwen4).
    pub moe_top_k: Option<usize>,
    /// Promoted: Idle request coalesce window in ms (`None` = `0` if `max_num_seqs <= 1` else `10`).
    pub idle_coalesce_ms: Option<u64>,
    /// Promoted: Packed prefill hold-off wait window in ms (default `120`; `0` disables).
    pub packed_prefill_wait_ms: u64,
    /// Promoted: Packed prefill minimum active decode sequences (default `4`).
    pub packed_prefill_min_decode: usize,
    /// Promoted: Packed prefill max prompts per batch (default `4`).
    pub packed_prefill_max_batch: usize,
    /// Promoted: Packed prefill max combined tokens per batch (default `8192`).
    pub packed_prefill_max_tokens: usize,
    /// Promoted: Packed prefill minimum prompt length (default `128`).
    pub packed_prefill_min_len: usize,
    /// Promoted: DP router queued-token imbalance circuit breaker (default `Some(32768)`).
    pub dp_max_queued_token_imbalance: Option<u64>,
    pub disable_cuda_graph: bool,
    /// Promoted: Decode CUDA Graph batch capture sizes (`None` = auto powers of 2 `<= max_num_seqs`).
    pub cuda_graph_capture_sizes: Option<Vec<usize>>,
    /// Promoted: Per-category CUDA Event microsecond layer profiler (default `false`).
    pub profile_layers: bool,
    pub p2p_dma_mode: P2pDmaModePolicy,
    pub prefill_ar_route: PrefillArRouteMode,
    pub prefill_hc_sp: AutoBool,
    /// Promoted: Optional explicit PCIe `PIX` group size override (`None` = auto probed).
    pub pix_group_size: Option<u32>,
    pub request_timeout_secs: u64,
    pub max_body_bytes: usize,
    pub worker_spin_us: u64,
    /// Promoted: Forward unknown tool-call names cleanly (default `true`).
    pub toolcall_forward_unknown: bool,
    /// Promoted: Enable tool-call compatibility parser heuristics (default `true`).
    pub toolcall_compat_mode: bool,
    /// Promoted: Optional P-State supervisor state file path.
    pub pstate_state_path: Option<String>,
    pub host: String,
    pub port: u16,
}

impl Default for RtTuningConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            served_model_name: String::new(),
            arch: "auto".to_string(),
            quant: "auto".to_string(),
            preset: None,
            tp: None,
            dp: None,
            ep: None,
            dcp: None,
            cuda_visible_devices: None,
            max_model_len: -1,
            max_num_seqs: 4,
            gpu_memory_utilization: 0.90,
            spec_method: "off".to_string(),
            draft_model: None,
            num_speculative_tokens: None,
            spec_adaptive: DEFAULT_SPEC_ADAPTIVE,
            kv_cache_dtype: KvCacheDType::Fp8,
            enable_prefix_caching: DEFAULT_ENABLE_PREFIX_CACHING,
            muse_radix_slots: DEFAULT_MUSE_RADIX_SLOTS,
            kv_cpu_offload_gb: None,
            ssd_cache_dir: None,
            ssd_cache_max_gb: DEFAULT_SSD_CACHE_MAX_GB,
            ssd_cache_interval_tokens: DEFAULT_SSD_CACHE_INTERVAL_TOKENS,
            pool3_max_slots: None,
            pool3_host_spill_slots: None,
            enable_premix_l2: DEFAULT_ENABLE_PREMIX_L2,
            l2_state_max_slots: None,
            vision_mode: VisionMode::Ephemeral,
            max_images_per_prompt: DEFAULT_MAX_IMAGES_PER_PROMPT,
            max_videos_per_prompt: DEFAULT_MAX_VIDEOS_PER_PROMPT,
            video_fps: DEFAULT_VIDEO_FPS,
            video_max_frames: DEFAULT_VIDEO_MAX_FRAMES,
            max_audios_per_prompt: DEFAULT_MAX_AUDIOS_PER_PROMPT,
            image_embed_cache_mb: DEFAULT_IMAGE_EMBED_CACHE_MB,
            image_decode_concurrency: DEFAULT_IMAGE_DECODE_CONCURRENCY,
            image_allowed_hosts: None,
            pack_cache_mode: PackCacheMode::Auto,
            pack_cache_dir: None,
            pack_cache_max_gb: DEFAULT_PACK_CACHE_MAX_GB,
            pack_read_threads: None,
            pack_async_commit: DEFAULT_PACK_ASYNC_COMMIT,
            load_prefetch_budget_gb: DEFAULT_LOAD_PREFETCH_BUDGET_GB,
            ple_ram_mode: PleRamMode::Auto,
            host_malloc_trim_secs: DEFAULT_HOST_MALLOC_TRIM_SECS,
            aot_lib_path: None,
            humming_lib_path: None,
            precision_mode: PrecisionMode::Fp16Quality,
            dense_quant: DenseQuantMode::Fp16,
            lm_head_quant: LmHeadQuantMode::Fp16,
            prefill_ar_dtype: PrefillArDType::Fp16,
            qsa_indexer_dtype: QsaIndexerDType::Fp16,
            moe_prefill_accum: MoePrefillAccumMode::Auto,
            int8_sqnr_min_db: DEFAULT_INT8_SQNR_MIN_DB,
            prefill_chunk_12k: AutoBool::Auto,
            max_num_batched_tokens: None,
            long_prefill_token_threshold: 1920,
            prefill_ws_mb: AutoUsize::Auto,
            dual_fp16_cache: AutoBool::Auto,
            fp8_half_ring: AutoBool::Auto,
            prefill_pingpong: AutoBool::Auto,
            skinny_moe_nvfp4: AutoBool::Auto,
            qsa_bq2_min_vis: AutoU32::Auto,
            moe_nvfp4_2cta: AutoBool::Auto,
            moe_top_k: None,
            idle_coalesce_ms: None,
            packed_prefill_wait_ms: DEFAULT_PACKED_PREFILL_WAIT_MS,
            packed_prefill_min_decode: DEFAULT_PACKED_PREFILL_MIN_DECODE,
            packed_prefill_max_batch: DEFAULT_PACKED_PREFILL_MAX_BATCH,
            packed_prefill_max_tokens: DEFAULT_PACKED_PREFILL_MAX_TOKENS,
            packed_prefill_min_len: DEFAULT_PACKED_PREFILL_MIN_LEN,
            dp_max_queued_token_imbalance: Some(DEFAULT_DP_MAX_QUEUED_TOKEN_IMBALANCE),
            disable_cuda_graph: DEFAULT_DISABLE_CUDA_GRAPH,
            cuda_graph_capture_sizes: None,
            profile_layers: false,
            p2p_dma_mode: P2pDmaModePolicy::Auto,
            prefill_ar_route: PrefillArRouteMode::Auto,
            prefill_hc_sp: AutoBool::Auto,
            pix_group_size: None,
            request_timeout_secs: DEFAULT_REQUEST_TIMEOUT_SECS,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            worker_spin_us: DEFAULT_WORKER_SPIN_US,
            toolcall_forward_unknown: DEFAULT_TOOLCALL_FORWARD_UNKNOWN,
            toolcall_compat_mode: DEFAULT_TOOLCALL_COMPAT_MODE,
            pstate_state_path: None,
            host: "0.0.0.0".to_string(),
            port: 8000,
        }
    }
}

/// Complete, fully resolved effective runtime configuration after evaluating all `auto`
/// formulas against `HardwareTopologyProfile`, `ModelArch`, and `QuantScheme`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EffectiveRuntimeConfig {
    pub schema_version: String,
    pub schema_hash: String,
    pub config_fingerprint: String,

    // Identity & topology
    pub model_path: String,
    pub served_model_name: String,
    pub arch: ModelArch,
    pub quant: QuantScheme,
    pub preset: Option<String>,
    pub tp: u32,
    pub ep: u32,
    pub dcp: u32,
    pub dp: u32,
    pub cuda_visible_devices: Option<String>,

    // Capacity & speculative
    pub max_model_len: i64,
    pub max_num_seqs: u32,
    #[serde(serialize_with = "serialize_clean_f32")]
    pub gpu_memory_utilization: f32,
    pub spec_method: String,
    pub draft_model: Option<String>,
    pub num_speculative_tokens: Option<u32>,
    pub spec_adaptive: bool,

    // KV cache & multi-tier state
    pub kv_cache_dtype: KvCacheDType,
    pub enable_prefix_caching: bool,
    pub muse_radix_slots: u32,
    #[serde(serialize_with = "serialize_clean_f32")]
    pub kv_cpu_offload_gb: f32,
    pub ssd_enabled: bool,
    pub ssd_cache_dir: Option<String>,
    pub ssd_cache_max_gb: u64,
    pub ssd_cache_interval_tokens: u32,
    pub pool3_max_slots: u32,
    pub pool3_host_spill_slots: usize,
    pub enable_premix_l2: bool,
    pub l2_state_max_slots: Option<usize>,

    // Multimodal
    pub vision_mode: VisionMode,
    pub vision_enabled: bool,
    pub max_images_per_prompt: u32,
    pub max_videos_per_prompt: u32,
    #[serde(serialize_with = "serialize_clean_f32")]
    pub video_fps: f32,
    pub video_max_frames: u32,
    pub max_audios_per_prompt: u32,
    pub image_embed_cache_mb: usize,
    pub image_decode_concurrency: usize,
    pub image_allowed_hosts: Option<String>,

    // Loader & host memory
    pub pack_cache_mode: PackCacheMode,
    pub pack_cache_dir: Option<String>,
    pub pack_cache_max_gb: u32,
    pub pack_read_threads: usize,
    pub pack_async_commit: bool,
    #[serde(serialize_with = "serialize_clean_f32")]
    pub load_prefetch_budget_gb: f32,
    pub ple_ram_mode: PleRamMode,
    pub host_malloc_trim_secs: u64,
    pub aot_lib_path: Option<String>,
    pub humming_lib_path: Option<String>,

    // Precision, prefill & kernel tuning
    #[serde(default)]
    pub precision_mode: PrecisionMode,
    pub dense_quant: DenseQuantMode,
    pub lm_head_quant: LmHeadQuantMode,
    #[serde(default)]
    pub prefill_ar_dtype: PrefillArDType,
    #[serde(default)]
    pub prefill_ar_oneway_d2h: bool,
    #[serde(default)]
    pub qsa_indexer_dtype: QsaIndexerDType,
    #[serde(default)]
    pub moe_prefill_accum_policy: MoePrefillAccumMode,
    #[serde(default)]
    pub moe_prefill_accum: MoePrefillAccumMode,
    #[serde(default)]
    pub hc_prefill_imma: bool,
    #[serde(default)]
    pub int8_cublaslt_prefill: bool,
    #[serde(default)]
    pub decode_w8a8: bool,
    #[serde(serialize_with = "serialize_clean_f32")]
    pub int8_sqnr_min_db: f32,
    pub prefill_chunk_tokens: u32,
    pub long_prefill_token_threshold: u32,
    pub prefill_ws_mb: usize,
    pub cublaslt_int8_scratch_mb: usize,
    pub dual_fp16_cache_policy: AutoBool,
    pub dual_fp16_cache: DualFp16ResolvedMode,
    pub dual_fp16_full_min_mib: u64,
    pub dual_fp16_shared_min_mib: u64,
    #[serde(default)]
    pub fp8_half_ring_policy: AutoBool,
    #[serde(default)]
    pub fp8_half_ring: bool,
    #[serde(default = "default_true_bool")]
    pub beta9_hc_fp16_fused: bool,
    #[serde(default = "default_true_bool")]
    pub beta9_qsa_rev32k: bool,
    #[serde(default = "default_true_bool")]
    pub beta9_split_index_qk: bool,
    #[serde(default = "default_true_bool")]
    pub beta9_moe_gdn_strided: bool,
    #[serde(default = "default_true_bool")]
    pub beta9_async_ag_i32: bool,
    #[serde(default = "default_true_bool")]
    pub beta9_sp4_l0_ple: bool,
    pub skinny_moe_nvfp4: bool,
    pub prefill_pingpong: bool,
    pub prefill_pingpong_min_tokens: usize,
    pub qsa_bq2_min_vis: u32,
    pub moe_nvfp4_2cta: AutoBool,
    pub moe_top_k: Option<usize>,

    // Scheduler & coalescing
    pub idle_coalesce_ms: u64,
    pub packed_prefill_wait_ms: u64,
    pub packed_prefill_min_decode: usize,
    pub packed_prefill_max_batch: usize,
    pub packed_prefill_max_tokens: usize,
    pub packed_prefill_min_len: usize,
    pub dp_max_queued_token_imbalance: Option<u64>,

    // CUDA Graph & arch-specific dynamic knobs
    pub disable_cuda_graph: bool,
    pub cuda_graph_capture_sizes: Vec<usize>,
    pub max_auto_decode_graph_ctx: u32,
    pub muse_split_kv_waves: u32,
    pub profile_layers: bool,

    // Collectives
    pub p2p_dma_mode: P2pDmaModePolicy,
    pub prefill_ar_route: PrefillArRouteMode,
    pub prefill_ar_run_switch_probe: bool,
    #[serde(default)]
    pub switch_full_mesh: bool,
    pub prefill_hc_sp: bool,
    pub pix_group_size: u32,

    // Server, tool-call & P-State
    pub request_timeout_secs: u64,
    pub max_body_bytes: usize,
    pub worker_spin_us: u64,
    pub toolcall_forward_unknown: bool,
    pub toolcall_compat_mode: bool,
    pub pstate_state_path: Option<String>,
    pub host: String,
    pub port: u16,

    // Derived diagnostics & transparency
    pub estimated_free_after_weights_bytes: u64,
    pub estimated_kv_bytes_per_rank: u64,
    pub resolved_params: Vec<ResolvedParam>,
    pub active_debug_overrides: Vec<DebugEnvOverride>,
}

const KNOWN_DEBUG_ENV_VARS: &[(&str, &str, &str)] = &[
    ("SM75_ALLOW_SYNTHETIC_GPU", "debug", "允许合成权重/虚拟 GPU 启动"),
    ("SM75_PROFILE_DISABLE_GRAPH", "profile", "剖析模式禁用 CUDA Graph"),
    ("SM75_QSA_UNION_VERIFY", "kernel_ab", "实验性 QSA union page verify 核开关"),
    ("SM75_SPLIT_VERIFY_GRAPH", "kernel_ab", "Zero-Bubble Split-Verify L0/L1 双图开关"),
    ("SM75_DENSE_INT8_FUSED_PREFILL", "kernel_ab", "Dense INT8 融合 Prefill 路径覆写"),
    ("SM75_INT8_CUBLASLT_PREFILL", "kernel_ab", "INT8 cuBLASLt Prefill 开关覆写"),
    ("SM75_INT8_CUBLASLT_FORCE", "kernel_ab", "强制使用 INT8 cuBLASLt 路径"),
    ("SM75_QWEN4_INT8_CUBLASLT", "kernel_ab", "Qwen4 INT8 cuBLASLt Prefill 开关覆写"),
    ("SM75_PREFILL_HC_IMMA", "kernel_ab", "Qwen4 超连接 Prefill INT8 IMMA 核开关覆写"),
    ("SM75_RT_INT8_DECODE_W8A8", "kernel_ab", "Decode 小批量 INT8 W8A8 路径覆写（默认关闭）"),
    ("SM75_RT_TRANSPOSED_TC_MIN_M", "kernel_ab", "转置 Tensor Core INT8 GEMM 最小批大小 M 门限覆写"),
    ("SM75_CUBLASLT_WORKSPACE_BYTES", "kernel_ab", "cuBLASLt 工作区字节数覆写"),
    ("SM75_PREFILL_AR_FORCE_FP16", "collectives_ab", "强制回退无损 FP16 Prefill AllReduce（即使开启极速 INT8）"),
    ("SM75_PREFILL_AR_ONEWAY_D2H", "collectives_ab", "Prefill INT8 AllReduce 单向 D2H 压缩降噪模式（H2D 保持 FP16）"),
    ("SM75_QSA_INDEXER_FORCE_FP16", "kernel_ab", "强制回退无损 FP16 QSA10 Indexer Pool-2（即使开启极速 INT8）"),
    ("SM75_MOE_PREFILL_FUSED", "kernel_ab", "MoE Prefill 融合核开关覆写"),
    ("SM75_MOE_PREFILL_DOWN_BAND_NTILES", "kernel_ab", "MoE Down 投影分带 Tile 数覆写"),
    ("SM75_MOE_DISABLE_STREAM_K", "kernel_ab", "禁用 Humming Stream-K 调度"),
    ("SM75_DISABLE_DFLASH_GRAPH", "debug", "单独禁用 DFlash2 CUDA Graph"),
    ("SM75_DISABLE_MTP_GRAPH", "debug", "单独禁用 MTP CUDA Graph"),
    ("SM75_DISABLE_GRAPH_CAPTURE", "debug", "禁用全部 CUDA Graph 捕获"),
    ("SM75_FORCE_PREFILL_AR_PROBE", "debug", "强制执行启动期 Prefill AllReduce 实测探针"),
    ("SM75_HOST_COMM_ASYNC", "collectives_ab", "HostPinned 通信异步模式覆写"),
    ("SM75_HOST_COMM_THREADS", "collectives_ab", "HostPinned 通信工作线程数覆写"),
    ("SM75_P2P_DEBUG", "debug", "P2P 通信调试日志开关"),
    ("SM75_DEBUG_LOGITS", "debug", "Logits 数值调试转储开关"),
    ("SM75_DEBUG_TOKENS", "debug", "Token 序列调试日志开关"),
    ("SM75_DEBUG_KV", "debug", "KV Cache 分配调试日志开关"),
    ("SM75_DEBUG_STEP", "debug", "单步推理调试日志开关"),
    ("SM75_BENCH_MOCK", "debug", "模拟基准模式开关"),
    ("SM75_MOCK_GPU", "debug", "强制 MockCpu GPU 后端"),
    ("SM75_MUSE_SPLIT_KV_WAVES", "kernel_ab", "Muse Split-KV 波数手动覆写"),
    ("SM75_MAX_AUTO_DECODE_GRAPH_CTX", "kernel_ab", "自动解码图最大上下文手动覆写"),
    ("SM75_QSA_PREFILL_CHUNK_KV", "kernel_ab", "QSA Prefill KV 分块大小覆写"),
    ("SM75_GDN_CHUNK_SIZE", "kernel_ab", "GDN 分块大小覆写"),
    ("SM75_FORCE_EAGER", "debug", "强制 Eager 非图执行"),
    ("SM75_SKIP_WARMUP", "debug", "跳过启动预热"),
    ("SM75_BETA9_HC_FP16_FUSED", "kernel_ab", "Beta9 超连接 FP16 融合核 A/B 回退开关"),
    ("SM75_BETA9_QSA_REV32K", "kernel_ab", "Beta9 QSA 反向 32K 扫描优化 A/B 回退开关"),
    ("SM75_BETA9_SPLIT_INDEX_QK", "kernel_ab", "Beta9 QSA 索引 Q/K 拆分预计算 A/B 回退开关"),
    ("SM75_BETA9_MOE_GDN_STRIDED", "kernel_ab", "Beta9 MoE/GDN 步进融合访存 A/B 回退开关"),
    ("SM75_BETA9_ASYNC_AG_I32", "collectives_ab", "Beta9 异步 INT32 AllGather 重叠 A/B 回退开关"),
    ("SM75_BETA9_SP4_L0_PLE", "kernel_ab", "Beta9 L0 PLE 序列并行 SP4 优化 A/B 回退开关"),
    ("SM75_P2P_DMA", "legacy_dead", "已废弃的旧环境变量（请改用 --p2p-dma-mode）"),
];

const KNOWN_STANDARD_ENV_VARS: &[&str] = &[
    "SM75_ENGINE_RUNTIME",
    "SM75_PRESET",
    "SM75_ARCH",
    "SM75_QUANT",
    "SM75_TP",
    "SM75_DP",
    "SM75_EP",
    "SM75_DCP",
    "SM75_MAX_MODEL_LEN",
    "SM75_MAX_NUM_SEQS",
    "SM75_MAX_NUM_BATCHED_TOKENS",
    "SM75_LONG_PREFILL_TOKEN_THRESHOLD",
    "SM75_GPU_MEMORY_UTILIZATION",
    "SM75_KV_CACHE_DTYPE",
    "SM75_KV_CPU_OFFLOAD_GB",
    "SM75_KV_OFFLOAD_MODE",
    "SM75_KV_OFFLOADING_SIZE",
    "SM75_DP_KV_P2P",
    "SM75_ENABLE_PREFIX_CACHING",
    "SM75_PREFIX_CACHING",
    "SM75_MUSE_RADIX_SLOTS",
    "SM75_SPEC_METHOD",
    "SM75_NUM_SPECULATIVE_TOKENS",
    "SM75_SPEC_ADAPTIVE",
    "SM75_DFLASH_ADAPTIVE",
    "SM75_SSD_CACHE_DIR",
    "SM75_SSD_CACHE_MAX_GB",
    "SM75_SSD_CACHE_INTERVAL_TOKENS",
    "SM75_VISION",
    "SM75_MAX_IMAGES_PER_PROMPT",
    "SM75_MAX_VIDEOS_PER_PROMPT",
    "SM75_VIDEO_FPS",
    "SM75_VIDEO_MAX_FRAMES",
    "SM75_IMAGE_EMBED_CACHE_MB",
    "SM75_IMAGE_DECODE_CONCURRENCY",
    "SM75_IMAGE_ALLOWED_HOSTS",
    "SM75_PACK_CACHE",
    "SM75_PACK_CACHE_DIR",
    "SM75_PACK_CACHE_MAX_GB",
    "SM75_PACK_CACHE_QUOTA_MODE",
    "SM75_PACK_READ_THREADS",
    "SM75_PACK_ASYNC_COMMIT",
    "SM75_LOAD_PREFETCH_BUDGET_GB",
    "SM75_PLE_RAM_MODE",
    "SM75_HOST_MALLOC_TRIM_SECS",
    "SM75_PRECISION_MODE",
    "SM75_DENSE_QUANT",
    "SM75_LM_HEAD_QUANT",
    "SM75_LM_HEAD_CERTIFY",
    "SM75_INT8_SQNR_MIN_DB",
    "SM75_PREFILL_CHUNK_12K",
    "SM75_PREFILL_WS_MB",
    "SM75_DUAL_FP16_CACHE",
    "SM75_FP8_HALF_RING",
    "SM75_DISABLE_CUDA_GRAPH",
    "SM75_ENABLE_P2P_DMA",
    "SM75_PREFILL_AR_ROUTE",
    "SM75_PREFILL_HC_SP",
    "SM75_REQUEST_TIMEOUT_SECS",
    "SM75_MAX_BODY_BYTES",
    "SM75_WORKER_SPIN_US",
    "SM75_PREFILL_PINGPONG",
    "SM75_SKINNY_MOE_NVFP4",
    "SM75_QSA_BQ2_MIN_VIS",
    "SM75_MOE_NVFP4_2CTA",
    "SM75_MOE_NVFP4_2CTA_FP32",
    "SM75_IDLE_COALESCE_MS",
    "SM75_PACKED_PREFILL_WAIT_MS",
    "SM75_PACKED_PREFILL_MIN_DECODE",
    "SM75_PACKED_PREFILL_MAX_BATCH",
    "SM75_PACKED_PREFILL_MAX_TOKENS",
    "SM75_PACKED_PREFILL_MIN_LEN",
    "SM75_POOL3_MAX_SLOTS",
    "SM75_POOL3_HOST_SPILL_SLOTS",
    "SM75_ENABLE_PREMIX_L2",
    "SM75_L2_STATE_MAX_SLOTS",
    "SM75_DP_MAX_QUEUED_TOKEN_IMBALANCE",
    "SM75_CUDA_GRAPH_CAPTURE_SIZES",
    "SM75_PIX_GROUP_SIZE",
    "SM75_TOOLCALL_FORWARD_UNKNOWN",
    "SM75_TOOLCALL_COMPAT_MODE",
    "SM75_PSTATE_STATE_PATH",
    "SM75_AOT_LIB_PATH",
    "SM75_HUMMING_LIB_PATH",
    "SM75_HUMMING_AOT_LIB_PATH",
    "SM75_MOE_TOP_K",
    "SM75_PREFILL_AR_DTYPE",
    "SM75_QSA_INDEXER_DTYPE",
    "SM75_MOE_PREFILL_ACCUM",
    "SM75_PROFILE_LAYERS",
    // Standard container / console / DSH runtime metadata env vars (NOT engine debug overrides)
    "SM75_EDITION",
    "SM75_VERSION",
    "SM75_RT_RELEASE_VERSION",
    "SM75_BUILD_MANIFEST_PATH",
    "SM75_SINGLE_CONTAINER",
    "SM75_CONSOLE_ROOT",
    "SM75_CONSOLE_PORT",
    "SM75_CONSOLE_HOST",
    "SM75_CONSOLE_PUBLIC_HOST",
    "SM75_CONTAINER_IP",
    "SM75_ENGINE_PORT",
    "SM75_SESSION_TTL_SECONDS",
    "SM75_TRUSTED_PROXIES",
    "SM75_PROFILE",
    "SM75_ENGINE_KEY",
    "SM75_WORKBENCH_CONTROL_KEY",
    "SM75_WEB_DIST_DIR",
    "SM75_DSH_WORKER_SCRIPT",
    "SM75_DSH_MAX_WORKERS",
    "SM75_DSH_IDLE_SECS",
    "SM75_DSH_PREWARM",
    "SM75_DSH_MIN_WARM_WORKERS",
    "SM75_DSH_PUBLIC_BASE",
    "SM75_RT_BIN",
    "SM75_TOOLS_PYTHON",
    "SM75_EXTRA_MODEL_ROOTS",
    "SM75_HOST_BROKER_SOCKET",
    "SM75_BENCH_BROKER_SOCKET",
    "SM75_BENCHLOCAL_ENABLED",
    "SM75_BENCHLOCAL_RUNTIME",
    "SM75_SPEEDTEST_APP_DIR",
    "SM75_SPEEDTEST_SERVER_SCRIPT",
    "SM75_SPEEDTEST_PORT",
];

/// Pure testable scanner for non-default internal/debug `SM75_*` environment overrides.
pub fn scan_debug_env_overrides_from_iter<I, K, V>(vars: I) -> Vec<DebugEnvOverride>
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<str>,
    V: AsRef<str>,
{
    let mut found = Vec::new();
    for (k_raw, v_raw) in vars {
        let k = k_raw.as_ref().trim();
        let v = v_raw.as_ref().trim();
        if !k.starts_with("SM75_") || v.is_empty() {
            continue;
        }
        if let Some(&(_, cat, desc)) = KNOWN_DEBUG_ENV_VARS.iter().find(|&&(name, _, _)| name == k) {
            found.push(DebugEnvOverride {
                env_var: k.to_string(),
                value: v.to_string(),
                category: cat.to_string(),
                description_zh: desc.to_string(),
            });
        } else if !k.starts_with("SM75_CONSOLE_")
            && !k.starts_with("SM75_DSH_")
            && !KNOWN_STANDARD_ENV_VARS.contains(&k)
        {
            found.push(DebugEnvOverride {
                env_var: k.to_string(),
                value: v.to_string(),
                category: "custom_debug".to_string(),
                description_zh: "未注册的内部/调试 SM75_* 环境变量覆写".to_string(),
            });
        }
    }
    found.sort_by(|a, b| a.env_var.cmp(&b.env_var));
    found
}

/// Scan the live process environment for any active internal/debug `SM75_*` overrides.
pub fn scan_debug_env_overrides() -> Vec<DebugEnvOverride> {
    scan_debug_env_overrides_from_iter(std::env::vars())
}

#[allow(clippy::too_many_arguments)]
fn estimate_weights_and_free_bytes(
    cfg: &RtTuningConfig,
    hw: &HardwareTopologyProfile,
    arch: ModelArch,
    quant: QuantScheme,
    tp: u32,
    dcp: u32,
    eff_dense: DenseQuantMode,
    eff_lm_head: LmHeadQuantMode,
) -> (u64, u64, u64) {
    let tp_f = tp.max(1) as f64;
    let usable = ((hw.per_gpu_vram_bytes as f64) * (cfg.gpu_memory_utilization as f64)) as u64;
    let resident_vit_bytes = if arch != ModelArch::MuseGlimmer15_30B && cfg.vision_mode.is_resident()
    {
        (0.96 * GIB_F64) as u64
    } else {
        0
    };
    let base_weights_bytes: u64 = match (arch, quant) {
        (ModelArch::Qwen4Moe35BA3B, QuantScheme::Nvfp4Mixed) => (((18.1 + 4.2) / tp_f) * GIB_F64) as u64,
        (ModelArch::Qwen4Moe35BA3B, QuantScheme::Fp8) => (((31.2 + 5.4) / tp_f) * GIB_F64) as u64,
        (ModelArch::Qwen38Dense27B, QuantScheme::Nvfp4Mixed) => ((16.4 / tp_f) * GIB_F64) as u64,
        (ModelArch::Qwen38Dense27B, QuantScheme::Fp8) => ((27.6 / tp_f) * GIB_F64) as u64,
        (ModelArch::MuseGlimmer15_30B, QuantScheme::Nvfp4Mixed) => {
            let replica_group = (tp.max(1) / 2).max(1);
            let replica_extra = 25.0e6 * ((replica_group - 1) as f64);
            (15.5e9 / tp_f + replica_extra) as u64
        }
        (ModelArch::MuseGlimmer15_30B, QuantScheme::Fp8) => {
            let replica_group = (tp.max(1) / 2).max(1);
            let replica_extra = 25.0e6 * ((replica_group - 1) as f64);
            (30.0e9 / tp_f + replica_extra) as u64
        }
    };
    let dense_delta_gib = match (arch, quant, eff_dense) {
        (_, _, DenseQuantMode::Int8Group128 | DenseQuantMode::W8A16) => 0.0,
        // Muse-Glimmer is 100% NVFP4/FP16 and ignores `dense_quant`.
        (ModelArch::MuseGlimmer15_30B, _, DenseQuantMode::Fp16) => 0.0,
        // Qwen4: 81 Hyper-Connection blocks are replicated per rank (+0.31 GiB/rank independent
        // of TP), whereas GDN+QSA+Shared FP16 vs int8+cuBLASLt shadow is ~0 GiB net.
        (ModelArch::Qwen4Moe35BA3B, _, DenseQuantMode::Fp16) => 0.31,
        // Qwen3.8 NVFP4-Mixed: only 48 GDN + 16 FullAttn (~7.214B params) switch to FP16 while
        // all 64 MLPs stay NVFP4 (~6.51 GiB total / TP).
        (ModelArch::Qwen38Dense27B, QuantScheme::Nvfp4Mixed, DenseQuantMode::Fp16) => 6.51 / tp_f,
        // Qwen3.8 FP8: native 1-byte Humming FP8_E4M3 linear execution (~6.88 GiB/GPU at TP=4)
        // with zero 2-byte FP16 dequant bloat.
        (ModelArch::Qwen38Dense27B, QuantScheme::Fp8, DenseQuantMode::Fp16) => 0.0,
    };
    let (vocab, hidden) = match arch {
        ModelArch::Qwen4Moe35BA3B => (248_320.0_f64, 2048.0_f64),
        ModelArch::Qwen38Dense27B => (248_320.0_f64, 5120.0_f64),
        ModelArch::MuseGlimmer15_30B => (202_048.0_f64, 6656.0_f64),
    };
    let lm_head_delta_gib = match (arch, quant, eff_lm_head) {
        (_, _, LmHeadQuantMode::W8A16 | LmHeadQuantMode::Int8Group128) => 0.0,
        // Muse-Glimmer ignores `lm_head_quant`; Qwen3.8 NVFP4 keeps `lm_head` in NVFP4.
        (ModelArch::MuseGlimmer15_30B, _, LmHeadQuantMode::Fp16)
        | (ModelArch::Qwen38Dense27B, QuantScheme::Nvfp4Mixed, LmHeadQuantMode::Fp16) => 0.0,
        // Qwen4 (all quants) and Qwen3.8 FP8 dequantize `lm_head` to FP16.
        (ModelArch::Qwen4Moe35BA3B, _, LmHeadQuantMode::Fp16)
        | (ModelArch::Qwen38Dense27B, QuantScheme::Fp8, LmHeadQuantMode::Fp16) => {
            (vocab * hidden) / GIB_F64 / tp_f
        }
    };
    let draft_gib = match (cfg.spec_method.trim().to_ascii_lowercase().as_str(), arch) {
        ("off" | "" | "none", _) => 0.0,
        ("mtp", _) => 0.5 / tp_f,
        ("dflash2" | "dflash", ModelArch::MuseGlimmer15_30B) => (1.87e9 / GIB_F64) / tp_f,
        ("dflash2" | "dflash", _) => 1.2 / tp_f,
        ("dspark", _) => 1.5 / tp_f,
        _ => 0.0,
    };
    let total_weights = base_weights_bytes
        .saturating_add(((dense_delta_gib + lm_head_delta_gib + draft_gib) * GIB_F64) as u64);
    let free_after_weights = usable
        .saturating_sub(total_weights)
        .saturating_sub(resident_vit_bytes);
    let cuda_graph_buckets = if cfg.disable_cuda_graph {
        0usize
    } else if let Some(ref explicit) = cfg.cuda_graph_capture_sizes {
        explicit.len().max(1)
    } else {
        let max_s = cfg.max_num_seqs.clamp(1, 64) as usize;
        let mut count = 0usize;
        let mut p = 1usize;
        while p <= max_s {
            count += 1;
            p <<= 1;
        }
        count.max(1)
    };
    let nccl_active = tp > 1 && hw.has_nccl;
    let p2p_active = tp > 1 && (hw.all_pairs_p2p || hw.intra_pair_p2p);
    let runtime_overhead = crate::hw::estimate_runtime_vram_overhead_bytes(
        tp,
        dcp,
        arch,
        nccl_active,
        p2p_active,
        cuda_graph_buckets,
    );
    let estimated_kv = free_after_weights.saturating_sub(runtime_overhead);
    (total_weights, free_after_weights, estimated_kv)
}

impl EffectiveRuntimeConfig {
    /// Deterministically resolve every `auto` parameter in `cfg` using `hw`, `arch`, and `quant`
    /// per Contract `C-702`, scanning live process debug/tuning overrides via `DebugOverrides::from_env()`.
    pub fn resolve(
        cfg: &RtTuningConfig,
        hw: &HardwareTopologyProfile,
        arch: ModelArch,
        quant: QuantScheme,
    ) -> Self {
        Self::resolve_with_typed_debug_overrides(cfg, hw, arch, quant, DebugOverrides::from_env())
    }

    /// Pure deterministic resolver accepting explicit `active_debug_overrides` (ideal for unit tests
    /// and offline `/console-api/profiles/resolve`).
    pub fn resolve_with_debug_overrides(
        cfg: &RtTuningConfig,
        hw: &HardwareTopologyProfile,
        arch: ModelArch,
        quant: QuantScheme,
        active_debug_overrides: Vec<DebugEnvOverride>,
    ) -> Self {
        Self::resolve_with_typed_debug_overrides(
            cfg,
            hw,
            arch,
            quant,
            DebugOverrides::from_entries(active_debug_overrides),
        )
    }

    /// Pure deterministic resolver accepting a consolidated typed [`DebugOverrides`] snapshot.
    pub fn resolve_with_typed_debug_overrides(
        cfg: &RtTuningConfig,
        hw: &HardwareTopologyProfile,
        arch: ModelArch,
        quant: QuantScheme,
        debug_overrides: DebugOverrides,
    ) -> Self {
        let active_debug_overrides = debug_overrides.entries.clone();
        let mut params: Vec<ResolvedParam> = Vec::with_capacity(48);
        let mut record =
            |key: &str, value: serde_json::Value, source: ParamSource, reason_zh: String| {
                params.push(ResolvedParam {
                    key: key.to_string(),
                    value,
                    source,
                    reason_zh,
                });
            };

        let preset_src = if cfg.preset.is_some() {
            ParamSource::Preset
        } else {
            ParamSource::Cli
        };

        // 1. Parallel topology: dp, tp, ep, dcp
        let dp = cfg.dp.unwrap_or(1).max(1);
        record(
            "dp",
            serde_json::json!(dp),
            if cfg.dp.is_some() {
                preset_src
            } else {
                ParamSource::Default
            },
            if cfg.dp.is_some() {
                format!("显式指定数据并行副本数 DP={dp}")
            } else {
                "默认单岛部署 DP=1".to_string()
            },
        );

        let tp = match cfg.tp {
            Some(v) => floor_pow2_gpus(v.max(1)),
            None => floor_pow2_gpus((hw.visible_gpus / dp).max(1)),
        };
        record(
            "tp",
            serde_json::json!(tp),
            if cfg.tp.is_some() {
                preset_src
            } else {
                ParamSource::HwAuto
            },
            if cfg.tp.is_some() {
                format!("显式指定张量并行度 TP={tp}")
            } else {
                format!(
                    "按可见 {} 卡 ÷ DP={} 向下取 2 的幂推导 TP={tp}",
                    hw.visible_gpus, dp
                )
            },
        );

        let ep = match cfg.ep {
            Some(v) => floor_pow2_gpus(v.clamp(1, tp)),
            None => match arch {
                ModelArch::Qwen4Moe35BA3B => tp.min(4),
                ModelArch::Qwen38Dense27B | ModelArch::MuseGlimmer15_30B => 1,
            },
        };
        record(
            "ep",
            serde_json::json!(ep),
            if cfg.ep.is_some() {
                preset_src
            } else {
                ParamSource::HwAuto
            },
            match arch {
                ModelArch::Qwen4Moe35BA3B => {
                    format!("Qwen4 MoE 自动取 min(TP={tp}, 4) = EP={ep}（兼顾显存与负载均衡）")
                }
                _ => "稠密架构固定 EP=1".to_string(),
            },
        );

        // Gate auto DCP strictly on verified intra-group UVA P2P capacity (NEVER `|| hw.has_nccl`!)
        // so non-P2P / ACS-blocked / pix=2 hosts auto-resolve dcp=1 (or dcp=2 on pix=2) cleanly.
        let max_p2p_dcp = hw.max_dcp_for_tp(tp, arch);
        let can_dcp = max_p2p_dcp > 1;
        let dcp = match cfg.dcp {
            Some(v) => {
                if arch == ModelArch::MuseGlimmer15_30B {
                    1
                } else if v > 0 && tp % v == 0 {
                    v
                } else {
                    1
                }
            }
            None => max_p2p_dcp,
        };
        record(
            "dcp",
            serde_json::json!(dcp),
            if cfg.dcp.is_some() {
                preset_src
            } else {
                ParamSource::HwAuto
            },
            if arch == ModelArch::MuseGlimmer15_30B {
                "Muse-Glimmer 使用 KV 头复制与混合 SWA 池，锁定 DCP=1".to_string()
            } else if !can_dcp && tp >= 4 {
                "当前无可用组内 UVA P2P 通道（拒绝仅凭 NCCL 开启 DCP），安全回退 DCP=1".to_string()
            } else {
                format!(
                    "按架构 {}、TP={tp} 与实测组内 P2P 上限 ({max_p2p_dcp}) 自动推导 DCP={dcp}",
                    friendly_arch_name(arch)
                )
            },
        );

        // 1b. Canonical arch-aware PrecisionMode SSOT resolution BEFORE VRAM budget estimation
        //     so KV budget, prefill_chunk_tokens, and prefill_ws_mb react automatically.
        let (
            eff_mode,
            eff_dense,
            eff_lm_head,
            bundle_prefill_ar,
            bundle_qsa_idx,
            eff_moe_accum_policy,
            eff_moe_accum,
            precision_src,
            precision_reason,
        ) = if arch == ModelArch::MuseGlimmer15_30B {
            (
                PrecisionMode::Fp16Quality,
                DenseQuantMode::Fp16,
                LmHeadQuantMode::Fp16,
                PrefillArDType::Fp16,
                QsaIndexerDType::Fp16,
                MoePrefillAccumMode::Fp32,
                MoePrefillAccumMode::Fp32,
                ParamSource::HwAuto,
                "Muse-Glimmer 全层原生 NVFP4，无需 INT8 量化（已锁定原生模式）".to_string(),
            )
        } else {
            let has_custom_sub = cfg.dense_quant != DenseQuantMode::Fp16
                || cfg.lm_head_quant != LmHeadQuantMode::Fp16
                || cfg.prefill_ar_dtype != PrefillArDType::Fp16
                || (arch == ModelArch::Qwen4Moe35BA3B
                    && (cfg.qsa_indexer_dtype != QsaIndexerDType::Fp16
                        || cfg.moe_prefill_accum == MoePrefillAccumMode::Fp16Prescaled));
            let requested_mode = if cfg.precision_mode == PrecisionMode::Fp16Quality && has_custom_sub
            {
                PrecisionMode::Custom
            } else {
                cfg.precision_mode
            };
            let bundle = expand_precision_mode_for_arch(
                arch,
                quant,
                requested_mode,
                cfg.dense_quant,
                cfg.lm_head_quant,
                cfg.prefill_ar_dtype,
                cfg.qsa_indexer_dtype,
                cfg.moe_prefill_accum,
            );
            let moe_policy = match arch {
                ModelArch::Qwen4Moe35BA3B => match requested_mode {
                    PrecisionMode::Fp16Quality => MoePrefillAccumMode::Fp32,
                    PrecisionMode::Int8Speed => cfg.moe_prefill_accum,
                    PrecisionMode::Custom => cfg.moe_prefill_accum,
                },
                _ => MoePrefillAccumMode::Fp32,
            };
            let canonical_mode = infer_precision_mode_for_arch(
                arch,
                quant,
                bundle.dense_quant,
                bundle.lm_head_quant,
                bundle.prefill_ar_dtype,
                bundle.qsa_indexer_dtype,
                moe_policy,
            );
            let moe_resolved = resolve_moe_prefill_accum(arch, quant, canonical_mode, moe_policy);
            let (src, reason) = match canonical_mode {
                PrecisionMode::Fp16Quality => (
                    ParamSource::Default,
                    "默认原生无损模式（关闭极速 INT8；dense=fp16, lm_head=fp16, prefill_ar=fp16, qsa_idx=fp16, moe_accum=fp32，FP8 模型保持原生 1-byte 权重）"
                        .to_string(),
                ),
                PrecisionMode::Int8Speed => (
                    ParamSource::Cli,
                    format!(
                        "极速 INT8 模式（dense=int8-group128, lm_head=w8a16, prefill_ar={}, qsa_idx={}, moe_accum={}，SM75 一键全量提速省显存）",
                        bundle.prefill_ar_dtype.as_str(),
                        bundle.qsa_indexer_dtype.as_str(),
                        moe_resolved.as_str()
                    ),
                ),
                PrecisionMode::Custom => (
                    ParamSource::Cli,
                    format!(
                        "自定义精度组合（dense={}, lm_head={}, prefill_ar={}, qsa_idx={}, moe_accum={}）",
                        bundle.dense_quant.as_str(),
                        bundle.lm_head_quant.as_str(),
                        bundle.prefill_ar_dtype.as_str(),
                        bundle.qsa_indexer_dtype.as_str(),
                        moe_resolved.as_str()
                    ),
                ),
            };
            (
                canonical_mode,
                bundle.dense_quant,
                bundle.lm_head_quant,
                bundle.prefill_ar_dtype,
                bundle.qsa_indexer_dtype,
                moe_policy,
                moe_resolved,
                src,
                reason,
            )
        };
        let eff_prefill_ar = if debug_overrides.prefill_ar_force_fp16 {
            PrefillArDType::Fp16
        } else {
            bundle_prefill_ar
        };
        let prefill_ar_oneway_d2h =
            debug_overrides.prefill_ar_oneway_d2h && eff_prefill_ar == PrefillArDType::Int8;
        let eff_qsa_idx = if debug_overrides.qsa_indexer_force_fp16 {
            QsaIndexerDType::Fp16
        } else {
            bundle_qsa_idx
        };
        record(
            "precision_mode",
            serde_json::json!(eff_mode.as_str()),
            precision_src,
            precision_reason.clone(),
        );
        record(
            "dense_quant",
            serde_json::json!(eff_dense.as_str()),
            if arch == ModelArch::MuseGlimmer15_30B {
                ParamSource::HwAuto
            } else if eff_dense == DenseQuantMode::Fp16 {
                ParamSource::Default
            } else {
                ParamSource::Cli
            },
            if arch == ModelArch::MuseGlimmer15_30B {
                precision_reason.clone()
            } else {
                format!("稠密投影量化模式 = {}", eff_dense.as_str())
            },
        );
        record(
            "lm_head_quant",
            serde_json::json!(eff_lm_head.as_str()),
            if arch == ModelArch::MuseGlimmer15_30B {
                ParamSource::HwAuto
            } else if eff_lm_head == LmHeadQuantMode::Fp16 {
                ParamSource::Default
            } else {
                ParamSource::Cli
            },
            if arch == ModelArch::MuseGlimmer15_30B {
                precision_reason.clone()
            } else {
                format!("输出头 lm_head 量化模式 = {}", eff_lm_head.as_str())
            },
        );
        record(
            "prefill_ar_dtype",
            serde_json::json!(eff_prefill_ar.as_str()),
            if debug_overrides.prefill_ar_force_fp16 && bundle_prefill_ar != PrefillArDType::Fp16 {
                ParamSource::Env
            } else if arch == ModelArch::MuseGlimmer15_30B {
                ParamSource::HwAuto
            } else if eff_prefill_ar == PrefillArDType::Fp16 {
                ParamSource::Default
            } else {
                ParamSource::Cli
            },
            if debug_overrides.prefill_ar_force_fp16 && bundle_prefill_ar != PrefillArDType::Fp16 {
                "环境变量 SM75_PREFILL_AR_FORCE_FP16=1 强制回退无损 FP16 Prefill AllReduce"
                    .to_string()
            } else if arch == ModelArch::MuseGlimmer15_30B {
                precision_reason.clone()
            } else if eff_prefill_ar == PrefillArDType::Int8 {
                if prefill_ar_oneway_d2h {
                    "Prefill AllReduce INT8-g128 单向 D2H 压缩模式（H2D 保持 FP16）".to_string()
                } else {
                    "Prefill AllReduce INT8-g128 压缩传输（PCIe 字节减半 48.4%，FP32 平衡树归约）"
                        .to_string()
                }
            } else {
                "Prefill AllReduce 保持严格无损 FP16".to_string()
            },
        );
        record(
            "qsa_indexer_dtype",
            serde_json::json!(eff_qsa_idx.as_str()),
            if debug_overrides.qsa_indexer_force_fp16 && bundle_qsa_idx != QsaIndexerDType::Fp16 {
                ParamSource::Env
            } else if arch != ModelArch::Qwen4Moe35BA3B {
                ParamSource::HwAuto
            } else if eff_qsa_idx == QsaIndexerDType::Fp16 {
                ParamSource::Default
            } else {
                ParamSource::Cli
            },
            if debug_overrides.qsa_indexer_force_fp16 && bundle_qsa_idx != QsaIndexerDType::Fp16 {
                "环境变量 SM75_QSA_INDEXER_FORCE_FP16=1 强制回退无损 FP16 QSA Pool-2".to_string()
            } else if arch != ModelArch::Qwen4Moe35BA3B {
                format!(
                    "{} 无 QSA10 Indexer Pool-2（锁定 fp16 N/A）",
                    friendly_arch_name(arch)
                )
            } else if eff_qsa_idx == QsaIndexerDType::Int8 {
                "QSA10 Indexer Pool-2 INT8 页内 SoA（132 B/block，130-TOPS IMMA，Pool-2 显存减半 48.4%）"
                    .to_string()
            } else {
                "QSA10 Indexer Pool-2 保持无损 FP16（256 B/block）".to_string()
            },
        );
        record(
            "moe_prefill_accum",
            serde_json::json!(eff_moe_accum.as_str()),
            if arch != ModelArch::Qwen4Moe35BA3B {
                ParamSource::HwAuto
            } else if eff_moe_accum_policy != MoePrefillAccumMode::Auto {
                ParamSource::Cli
            } else if eff_moe_accum == MoePrefillAccumMode::Fp16Prescaled {
                ParamSource::HwAuto
            } else {
                ParamSource::Default
            },
            if arch != ModelArch::Qwen4Moe35BA3B {
                format!(
                    "{} 非 Qwen4 MoE 架构，锁定精确 FP32 累加",
                    friendly_arch_name(arch)
                )
            } else if eff_moe_accum == MoePrefillAccumMode::Fp16Prescaled {
                "Qwen4-FP8 极速 INT8 启用精确 1/512 PRMT 2× HMMA + FP32 跨组累加".to_string()
            } else if eff_mode == PrecisionMode::Int8Speed && quant == QuantScheme::Nvfp4Mixed {
                "Qwen4-NVFP4 保持精确 FP32 累加（保护 E2M1 动态范围与 2-CTA 核）".to_string()
            } else {
                "MoE Prefill 保持严格无损 FP32 精确累加".to_string()
            },
        );

        let debug_opt_bool = |name: &str| -> Option<bool> {
            debug_overrides
                .entries
                .iter()
                .find(|e| e.env_var == name)
                .and_then(|e| DebugOverrides::parse_opt_bool_flag(&e.value))
        };
        let hc_prefill_imma = arch == ModelArch::Qwen4Moe35BA3B
            && eff_dense == DenseQuantMode::Int8Group128
            && debug_opt_bool("SM75_PREFILL_HC_IMMA").unwrap_or(true);
        let int8_cublaslt_prefill = if eff_dense == DenseQuantMode::Int8Group128 {
            match arch {
                ModelArch::Qwen4Moe35BA3B => debug_opt_bool("SM75_QWEN4_INT8_CUBLASLT")
                    .or_else(|| debug_opt_bool("SM75_INT8_CUBLASLT_PREFILL"))
                    .unwrap_or(true),
                ModelArch::Qwen38Dense27B => {
                    debug_opt_bool("SM75_INT8_CUBLASLT_PREFILL").unwrap_or(false)
                }
                ModelArch::MuseGlimmer15_30B => false,
            }
        } else {
            false
        };
        let decode_w8a8 = eff_dense == DenseQuantMode::Int8Group128
            && debug_opt_bool("SM75_RT_INT8_DECODE_W8A8").unwrap_or(false);

        // 2. Per-rank VRAM budget estimate (using dynamic runtime overhead model)
        let (base_weights_bytes, free_after_weights, estimated_kv_bytes) =
            estimate_weights_and_free_bytes(
                cfg,
                hw,
                arch,
                quant,
                tp,
                dcp,
                eff_dense,
                eff_lm_head,
            );
        let vram_bytes = hw.per_gpu_vram_bytes;
        let vram_mib = vram_bytes / MIB;

        // 3. Prefill chunk tokens (`max_num_batched_tokens`)
        let (prefill_chunk_tokens, chunk_src, chunk_reason) =
            if arch == ModelArch::MuseGlimmer15_30B {
                (
                    2048u32,
                    ParamSource::HwAuto,
                    "Muse-Glimmer SWA-2048 环形窗口锁定 prefill_chunk_tokens=2048".to_string(),
                )
            } else if let Some(explicit) = cfg.max_num_batched_tokens {
                (
                    explicit.clamp(128, 32_768),
                    ParamSource::Cli,
                    format!("显式指定 --max-num-batched-tokens={explicit}"),
                )
            } else {
                match cfg.prefill_chunk_12k {
                    AutoBool::On => {
                        if arch == ModelArch::Qwen4Moe35BA3B && tp >= 4 {
                            (
                                12_288u32,
                                ParamSource::Cli,
                                "显式启用 --prefill-chunk-12k=on（Qwen4 TP>=4 -> 12288）"
                                    .to_string(),
                            )
                        } else {
                            (
                                5_120u32,
                                ParamSource::HwAuto,
                                format!(
                                    "当前 {} TP={tp} 不满足 12K 条件，回退 5120",
                                    friendly_arch_name(arch)
                                ),
                            )
                        }
                    }
                    AutoBool::Off => {
                        if estimated_kv_bytes < 2 * GIB {
                            (
                                2_048u32,
                                ParamSource::HwAuto,
                                format!(
                                    "禁用 12K 且可用 KV {:.2} GiB < 2 GiB，紧显存护航收紧至 2048",
                                    (estimated_kv_bytes as f64) / GIB_F64
                                ),
                            )
                        } else {
                            (
                                5_120u32,
                                ParamSource::Cli,
                                "显式关闭 12K 分块，使用标准 5120".to_string(),
                            )
                        }
                    }
                    AutoBool::Auto => match arch {
                        ModelArch::Qwen4Moe35BA3B => {
                            if tp >= 4 && estimated_kv_bytes >= GIB {
                                (
                                    12_288u32,
                                    ParamSource::HwAuto,
                                    format!(
                                        "Qwen4 TP={tp}>=4 且单卡 KV {:.2} GiB>=1 GiB，自动启用 12288 峰值分块",
                                        (estimated_kv_bytes as f64) / GIB_F64
                                    ),
                                )
                            } else if tp == 2
                                && vram_bytes >= 20 * GIB
                                && estimated_kv_bytes >= 4 * GIB
                            {
                                (
                                    8_192u32,
                                    ParamSource::HwAuto,
                                    format!(
                                        "Qwen4 TP=2 大显存 ({:.0} GiB, KV {:.2} GiB>=4 GiB)，自动释放 8192 分块",
                                        hw.per_gpu_vram_gib(),
                                        (estimated_kv_bytes as f64) / GIB_F64
                                    ),
                                )
                            } else if estimated_kv_bytes < 2 * GIB {
                                (
                                    2_048u32,
                                    ParamSource::HwAuto,
                                    format!(
                                        "单卡可用 KV {:.2} GiB < 2 GiB（紧显存护航），自动收紧至 2048 防 OOM",
                                        (estimated_kv_bytes as f64) / GIB_F64
                                    ),
                                )
                            } else {
                                (
                                    5_120u32,
                                    ParamSource::HwAuto,
                                    format!(
                                        "Qwen4 TP={tp} 16 GiB 标准余量，自动使用 5120 分块"
                                    ),
                                )
                            }
                        }
                        ModelArch::Qwen38Dense27B => {
                            if estimated_kv_bytes < 2 * GIB {
                                (
                                    2_048u32,
                                    ParamSource::HwAuto,
                                    format!(
                                        "Qwen3.8 单卡 KV {:.2} GiB < 2 GiB，紧显存自动收紧至 2048",
                                        (estimated_kv_bytes as f64) / GIB_F64
                                    ),
                                )
                            } else {
                                (
                                    5_120u32,
                                    ParamSource::HwAuto,
                                    "Qwen3.8 标准自动分块 5120".to_string(),
                                )
                            }
                        }
                        ModelArch::MuseGlimmer15_30B => unreachable!(),
                    },
                }
            };
        record(
            "prefill_chunk_tokens",
            serde_json::json!(prefill_chunk_tokens),
            chunk_src,
            chunk_reason,
        );

        // 4. Prefill workspace MiB & cuBLASLt INT8 scratch MiB
        let reserve_tail = (1024 * MIB).min(free_after_weights.saturating_mul(15) / 100);
        let safe_max_ws_mb = (free_after_weights
            .saturating_sub(reserve_tail)
            .clamp(128 * MIB, 1024 * MIB)
            / MIB) as usize;
        let (prefill_ws_mb, ws_src, ws_reason) = match cfg.prefill_ws_mb {
            AutoUsize::Explicit(mb) => {
                let clamped = mb.clamp(128, 4096);
                (
                    clamped,
                    ParamSource::Cli,
                    format!("显式指定 Prefill StaticArena = {clamped} MiB"),
                )
            }
            AutoUsize::Auto => {
                let target = match arch {
                    ModelArch::Qwen4Moe35BA3B => {
                        if prefill_chunk_tokens >= 12_288 {
                            800
                        } else if prefill_chunk_tokens >= 8_192 {
                            640
                        } else if prefill_chunk_tokens >= 5_120 {
                            512
                        } else {
                            256
                        }
                    }
                    ModelArch::MuseGlimmer15_30B => {
                        if vram_bytes >= 20 * GIB {
                            384
                        } else {
                            256
                        }
                    }
                    ModelArch::Qwen38Dense27B => {
                        ((prefill_chunk_tokens as usize) * 64 / 1024).clamp(128, 512)
                    }
                };
                let resolved = target.min(safe_max_ws_mb).max(128);
                (
                    resolved,
                    ParamSource::HwAuto,
                    format!(
                        "按 {} 分块 {} 与安全上限 {} MiB 自动分配 Prefill Arena = {} MiB",
                        friendly_arch_name(arch),
                        prefill_chunk_tokens,
                        safe_max_ws_mb,
                        resolved
                    ),
                )
            }
        };
        record(
            "prefill_ws_mb",
            serde_json::json!(prefill_ws_mb),
            ws_src,
            ws_reason,
        );

        let cublaslt_int8_scratch_mb = (prefill_ws_mb / 8).min(96).clamp(16, 128);
        record(
            "cublaslt_int8_scratch_mb",
            serde_json::json!(cublaslt_int8_scratch_mb),
            ParamSource::HwAuto,
            format!(
                "min(96, Arena({prefill_ws_mb} MiB)/8) 限幅至 [16, 128] -> {cublaslt_int8_scratch_mb} MiB"
            ),
        );

        // 5. Dual-FP16 persistent dense cache
        let dual_fp16_full_min_mib = 7680u64.max((vram_mib * 48) / 100);
        let dual_fp16_shared_min_mib = 4096u64.max((vram_mib * 25) / 100);
        let free_w_mib = free_after_weights / MIB;
        let (dual_fp16_cache, dual_src, dual_reason) = match cfg.dual_fp16_cache {
            AutoBool::On => (
                DualFp16ResolvedMode::Full,
                ParamSource::Cli,
                "显式强制开启全量 Dual-FP16 常驻缓存".to_string(),
            ),
            AutoBool::Off => (
                DualFp16ResolvedMode::Off,
                ParamSource::Cli,
                "显式关闭 Dual-FP16 常驻缓存以优先保 KV".to_string(),
            ),
            AutoBool::Auto => {
                if arch != ModelArch::Qwen4Moe35BA3B {
                    (
                        DualFp16ResolvedMode::Off,
                        ParamSource::HwAuto,
                        "仅 Qwen4 架构启用 Dual-FP16 权重缓存".to_string(),
                    )
                } else if eff_dense == DenseQuantMode::Fp16 {
                    (
                        DualFp16ResolvedMode::Off,
                        ParamSource::HwAuto,
                        "当前稠密层已是原生 FP16，无需额外双份 FP16 权重缓存（零冗余显存）"
                            .to_string(),
                    )
                } else if eff_dense == DenseQuantMode::Int8Group128 {
                    (
                        DualFp16ResolvedMode::Off,
                        ParamSource::HwAuto,
                        "极速 INT8 模式直通 INT8 Tensor Core Prefill，自动关闭 Dual-FP16 副本以最大化 KV 显存"
                            .to_string(),
                    )
                } else if free_w_mib >= dual_fp16_full_min_mib {
                    (
                        DualFp16ResolvedMode::Full,
                        ParamSource::HwAuto,
                        format!(
                            "载入后剩余 {free_w_mib} MiB >= 全量阈值 {dual_fp16_full_min_mib} MiB，自动启用全量 Dual-FP16 缓存"
                        ),
                    )
                } else if quant != QuantScheme::Fp8 && free_w_mib >= dual_fp16_shared_min_mib {
                    (
                        DualFp16ResolvedMode::SharedOnly,
                        ParamSource::HwAuto,
                        format!(
                            "载入后剩余 {free_w_mib} MiB >= 共享专家阈值 {dual_fp16_shared_min_mib} MiB，自动启用共享专家 Dual-FP16 缓存"
                        ),
                    )
                } else {
                    (
                        DualFp16ResolvedMode::Off,
                        ParamSource::HwAuto,
                        format!(
                            "载入后剩余 {free_w_mib} MiB 低于阈值 ({dual_fp16_shared_min_mib}/{dual_fp16_full_min_mib} MiB)，自动关闭以保 KV"
                        ),
                    )
                }
            }
        };
        record(
            "dual_fp16_cache",
            serde_json::json!(dual_fp16_cache.as_str()),
            dual_src,
            dual_reason,
        );

        // 5b. Beta9 4-slot LRU FP8->FP16 half-precision dense weight ring & A/B rollback flags
        let (fp8_half_ring, ring_src, ring_reason) = match cfg.fp8_half_ring {
            AutoBool::On => (
                true,
                ParamSource::Cli,
                "显式强制开启 FP8 稠密权重半精度环形缓存（4 槽 LRU FP8→FP16）".to_string(),
            ),
            AutoBool::Off => (
                false,
                ParamSource::Cli,
                "显式关闭 FP8 稠密权重半精度环形缓存（零显存占用）".to_string(),
            ),
            AutoBool::Auto => {
                let active = quant == QuantScheme::Fp8;
                (
                    active,
                    ParamSource::HwAuto,
                    if active {
                        "启用原生 FP8 权重格式时自动激活 4 槽 LRU FP8→FP16 半精度环形缓存"
                            .to_string()
                    } else {
                        "非 FP8 权重格式自动关闭半精度环形缓存（零额外显存占用）".to_string()
                    },
                )
            }
        };
        record(
            "fp8_half_ring",
            serde_json::json!(fp8_half_ring),
            ring_src,
            ring_reason,
        );

        let beta9_hc_fp16_fused = debug_overrides.hc_fp16_fused_enabled();
        let beta9_qsa_rev32k = debug_overrides.qsa_rev32k_enabled();
        let beta9_split_index_qk = debug_overrides.split_index_qk_enabled();
        let beta9_moe_gdn_strided = debug_overrides.moe_gdn_strided_enabled();
        let beta9_async_ag_i32 = debug_overrides.async_ag_i32_enabled();
        let beta9_sp4_l0_ple = debug_overrides.sp4_l0_ple_enabled();

        // 6. Skinny MoE NVFP4 duplicate VEC4 layout
        let (skinny_moe_nvfp4, skinny_src, skinny_reason) = match cfg.skinny_moe_nvfp4 {
            AutoBool::On => (
                true,
                ParamSource::Cli,
                "显式开启 Skinny MoE NVFP4 VEC4 双布局加速".to_string(),
            ),
            AutoBool::Off => (
                false,
                ParamSource::Cli,
                "显式关闭 Skinny MoE NVFP4 VEC4".to_string(),
            ),
            AutoBool::Auto => {
                if arch != ModelArch::Qwen4Moe35BA3B || quant != QuantScheme::Nvfp4Mixed {
                    (
                        false,
                        ParamSource::HwAuto,
                        "仅 Qwen4-NVFP4 支持 Skinny MoE VEC4".to_string(),
                    )
                } else {
                    let usable_bytes =
                        ((vram_bytes as f64) * (cfg.gpu_memory_utilization as f64)) as u64;
                    let vec4_bytes = ((16.8 / (tp.max(1) as f64)) * GIB_F64) as u64;
                    let kv_floor = (4 * GIB).max(vram_bytes.saturating_mul(35) / 100);
                    let needed = base_weights_bytes
                        .saturating_add(vec4_bytes)
                        .saturating_add(kv_floor);
                    let eligible_hw = vram_bytes >= 20 * GIB || tp >= 8;
                    let enable = eligible_hw && usable_bytes >= needed;
                    let reason = if enable {
                        format!(
                            "满足 (V={:.0}G>=20G || TP={tp}>=8) 且可用显存 {:.2}G >= 需用 {:.2}G，自动启用 Skinny MoE",
                            hw.per_gpu_vram_gib(),
                            (usable_bytes as f64) / GIB_F64,
                            (needed as f64) / GIB_F64
                        )
                    } else {
                        format!(
                            "16G TP={tp} 优先保 KV 余量（需 V>=20G 或 TP>=8 且余量达标），自动保持关闭"
                        )
                    };
                    (enable, ParamSource::HwAuto, reason)
                }
            }
        };
        record(
            "skinny_moe_nvfp4",
            serde_json::json!(skinny_moe_nvfp4),
            skinny_src,
            skinny_reason,
        );

        // 7. Collectives: prefill_ar_route, p2p_dma_mode, prefill_hc_sp, pix_group_size
        let (prefill_ar_route, prefill_ar_run_switch_probe, ar_src, ar_reason) = if tp <= 1 {
            (
                PrefillArRouteMode::None,
                false,
                ParamSource::HwAuto,
                "TP=1 无需跨卡通信，零缓冲直通 none".to_string(),
            )
        } else {
            let per_socket_gpus = (hw.visible_gpus / hw.numa_node_count.max(1)).max(1);
            let island_dual_rc = hw.dual_root_complex && (dp <= 1 || tp > per_socket_gpus);
            match cfg.prefill_ar_route {
                PrefillArRouteMode::Auto => {
                    if hw.switch_full_mesh {
                        (
                            PrefillArRouteMode::Auto,
                            true,
                            ParamSource::HwAuto,
                            "检测到全互联 PCIe Switch，启动期执行 10ms 实测路由（优先 direct_p2p）"
                                .to_string(),
                        )
                    } else if hw.has_pcie_switch_pairs && hw.all_pairs_p2p && !island_dual_rc {
                        (
                            PrefillArRouteMode::DirectP2p,
                            true,
                            ParamSource::HwAuto,
                            "检测到物理 PCIe Switch 半网格拓扑（如 4×Switchtec pix=2 或 DP2×TP4 单 Socket 岛），自动启用 direct_p2p 与实测探针避免退回 HostPinnedPipe"
                                .to_string(),
                        )
                    } else {
                        (
                            PrefillArRouteMode::HostPinnedPipelined,
                            false,
                            ParamSource::HwAuto,
                            "非 PCIe Switch 拓扑默认采用零 SM 占用 16 分块流水线 host_pinned_pipelined"
                                .to_string(),
                        )
                    }
                }
                explicit => (
                    explicit,
                    false,
                    ParamSource::Cli,
                    format!("显式指定无损 Prefill AllReduce 路由 = {}", explicit.as_str()),
                ),
            }
        };
        record(
            "prefill_ar_route",
            serde_json::json!(prefill_ar_route.as_str()),
            ar_src,
            ar_reason,
        );

        let (p2p_dma_mode, p2p_src, p2p_reason) = if tp <= 1 {
            (
                P2pDmaModePolicy::Off,
                ParamSource::HwAuto,
                "TP=1 关闭 P2P DMA 集合通信".to_string(),
            )
        } else if cfg.p2p_dma_mode != P2pDmaModePolicy::Auto {
            (
                cfg.p2p_dma_mode,
                ParamSource::Cli,
                format!("显式指定 P2P DMA 模式 = {}", cfg.p2p_dma_mode.as_str()),
            )
        } else if prefill_ar_route == PrefillArRouteMode::Nccl {
            (
                P2pDmaModePolicy::Off,
                ParamSource::Cli,
                "路由指定 nccl，联动关闭自定义 P2P DMA 以确保走无损 NCCL FP16".to_string(),
            )
        } else {
            (
                P2pDmaModePolicy::Auto,
                ParamSource::HwAuto,
                "自动按 PCIe 拓扑选择无损 FP16 通信路径".to_string(),
            )
        };
        record(
            "p2p_dma_mode",
            serde_json::json!(p2p_dma_mode.as_str()),
            p2p_src,
            p2p_reason,
        );

        let (prefill_hc_sp, hc_src, hc_reason) = if tp < 4 || arch != ModelArch::Qwen4Moe35BA3B {
            (
                false,
                ParamSource::HwAuto,
                format!(
                    "当前 {} TP={tp} 不启用 Qwen4 Prefill HC-SP4",
                    friendly_arch_name(arch)
                ),
            )
        } else {
            match cfg.prefill_hc_sp {
                AutoBool::On => (
                    true,
                    ParamSource::Cli,
                    "显式开启 Qwen4 Prefill HC-SP4".to_string(),
                ),
                AutoBool::Off => (
                    false,
                    ParamSource::Cli,
                    "显式关闭 Qwen4 Prefill HC-SP4".to_string(),
                ),
                AutoBool::Auto => {
                    let on = hw.switch_full_mesh;
                    (
                        on,
                        ParamSource::HwAuto,
                        if on {
                            "检测到 PCIe Switch 全互联，自动开启 Prefill HC-SP4".to_string()
                        } else {
                            "非 PCIe Switch 拓扑自动关闭 Prefill HC-SP4 避免跨 RC 拥塞".to_string()
                        },
                    )
                }
            }
        };
        record(
            "prefill_hc_sp",
            serde_json::json!(prefill_hc_sp),
            hc_src,
            hc_reason,
        );

        let pix_group_size = cfg
            .pix_group_size
            .unwrap_or(hw.probed_pix_group_size)
            .clamp(1, tp.max(1));
        record(
            "pix_group_size",
            serde_json::json!(pix_group_size),
            if cfg.pix_group_size.is_some() {
                ParamSource::Cli
            } else {
                ParamSource::HwAuto
            },
            format!("PCIe 同域 PIX 组大小 = {pix_group_size}"),
        );

        // 8. Prefill Ping-Pong overlap
        let prefill_pingpong_min_tokens = if arch == ModelArch::MuseGlimmer15_30B {
            512
        } else {
            1024
        };
        let (prefill_pingpong, pp_src, pp_reason) = if tp <= 1 {
            (
                false,
                ParamSource::HwAuto,
                "TP=1 无跨卡通信可掩盖，自动关闭 2-MB Ping-Pong 拆分开销".to_string(),
            )
        } else {
            match cfg.prefill_pingpong {
                AutoBool::On => (
                    true,
                    ParamSource::Cli,
                    "显式开启 2-MB Prefill Ping-Pong 通信计算重叠".to_string(),
                ),
                AutoBool::Off => (
                    false,
                    ParamSource::Cli,
                    "显式关闭 2-MB Prefill Ping-Pong".to_string(),
                ),
                AutoBool::Auto => (
                    true,
                    ParamSource::HwAuto,
                    format!(
                        "TP={tp}>1 自动开启 2-MB Prefill Ping-Pong（触发阈值 >= {prefill_pingpong_min_tokens} tokens）"
                    ),
                ),
            }
        };
        record(
            "prefill_pingpong",
            serde_json::json!(prefill_pingpong),
            pp_src,
            pp_reason,
        );

        // 9. Host RAM guardrails: ple_ram_mode, kv_cpu_offload_gb, pool3_max_slots, pool3_host_spill_slots
        let ple_reserve_bytes = if arch == ModelArch::Qwen4Moe35BA3B
            && cfg.ple_ram_mode != PleRamMode::Mmap
        {
            (191u64 * GIB) / 10
        } else {
            0
        };
        let os_reserve_bytes = (hw.host_ram_bytes / 4).clamp(8 * GIB, 16 * GIB);
        let safe_host_ram_bytes = hw
            .host_ram_bytes
            .saturating_sub(ple_reserve_bytes)
            .saturating_sub(os_reserve_bytes);
        let per_dp_safe_ram_gib = (safe_host_ram_bytes as f64 / GIB_F64) / (dp.max(1) as f64);

        let (kv_cpu_offload_gb, offload_src, offload_reason) = match cfg.kv_cpu_offload_gb {
            Some(explicit) => {
                let v = if explicit.is_finite() {
                    explicit.clamp(0.0, 512.0)
                } else {
                    0.0
                };
                (
                    v,
                    ParamSource::Cli,
                    format!("显式指定 Tier-2 CPU KV 卸载配额 = {v:.1} GiB"),
                )
            }
            None if arch == ModelArch::MuseGlimmer15_30B && !cfg.enable_prefix_caching => (
                0.0f32,
                ParamSource::HwAuto,
                "Muse-Glimmer 已关闭前缀缓存，Tier-2 CPU KV/SWA 卸载配额归零 (0.0 GiB)".to_string(),
            ),
            None if arch == ModelArch::MuseGlimmer15_30B => {
                // Bug A fix: cap Muse auto Tier-2 Host offload cleanly at 8.0 GiB (serving real
                // Pool 1B Global KV + Pool 1A SWA-2048 L2 checkpoints) instead of wasting 16 GiB.
                let auto_gb = (per_dp_safe_ram_gib * 0.50).floor().clamp(0.0, 8.0) as f32;
                (
                    auto_gb,
                    ParamSource::HwAuto,
                    format!(
                        "Muse-Glimmer 原生 L2 前缀缓存（Pool 1B 全局 KV + Pool 1A SWA 卸载）按主机安全内存 ÷ DP={dp} 上限 8 GiB -> {auto_gb:.1} GiB"
                    ),
                )
            }
            None => {
                let auto_gb = (per_dp_safe_ram_gib * 0.65).floor().clamp(0.0, 16.0) as f32;
                (
                    auto_gb,
                    ParamSource::HwAuto,
                    format!(
                        "主机内存 {:.0} GiB 扣 PLE({:.1}G)+OS({:.1}G) ÷ DP={dp} 安全护航上限 16 GiB -> {auto_gb:.1} GiB",
                        hw.host_ram_gib(),
                        (ple_reserve_bytes as f64) / GIB_F64,
                        (os_reserve_bytes as f64) / GIB_F64
                    ),
                )
            }
        };
        record(
            "kv_cpu_offload_gb",
            serde_json::json!(clean_f32_to_f64(kv_cpu_offload_gb)),
            offload_src,
            offload_reason,
        );

        let (pool3_max_slots, p3_src, p3_reason) = if !cfg.enable_prefix_caching {
            (
                0u32,
                ParamSource::HwAuto,
                "已关闭前缀缓存，Pool3 GPU 检查点槽位归零 (0)".to_string(),
            )
        } else if arch == ModelArch::MuseGlimmer15_30B {
            (
                0u32,
                ParamSource::HwAuto,
                "Muse-Glimmer 无 GDN 状态层，Pool3 槽位为 0".to_string(),
            )
        } else if let Some(explicit) = cfg.pool3_max_slots {
            let clamped = explicit.min(64);
            (
                clamped,
                ParamSource::Cli,
                format!("显式指定 Pool3 GPU 检查点上限 = {clamped}"),
            )
        } else {
            let slots = match arch {
                ModelArch::Qwen4Moe35BA3B => {
                    if estimated_kv_bytes < 2 * GIB {
                        8
                    } else {
                        16
                    }
                }
                ModelArch::Qwen38Dense27B => 8,
                ModelArch::MuseGlimmer15_30B => 0,
            };
            (
                slots,
                ParamSource::HwAuto,
                format!(
                    "按 {} 显存余量自动配置 Pool3 GPU 检查点槽位 = {slots}",
                    friendly_arch_name(arch)
                ),
            )
        };
        record(
            "pool3_max_slots",
            serde_json::json!(pool3_max_slots),
            p3_src,
            p3_reason,
        );

        let (pool3_host_spill_slots, spill_src, spill_reason) =
            if !cfg.enable_prefix_caching || arch == ModelArch::MuseGlimmer15_30B {
                (
                    0usize,
                    ParamSource::HwAuto,
                    "无 Pool3 状态层或前缀缓存关闭，Host Spill 槽位为 0".to_string(),
                )
            } else if let Some(explicit) = cfg.pool3_host_spill_slots {
                (
                    explicit,
                    ParamSource::Cli,
                    format!("显式指定 Pool3 Host Spill 槽位 = {explicit}"),
                )
            } else {
                let ram_tier_base = if per_dp_safe_ram_gib >= 16.0 {
                    64usize
                } else if per_dp_safe_ram_gib >= 8.0 {
                    32usize
                } else {
                    16usize
                };
                let slots = (ram_tier_base / (dp.max(1) as usize)).max(8);
                let final_slots = if dp == 1 && per_dp_safe_ram_gib >= 16.0 {
                    64usize
                } else {
                    slots
                };
                (
                    final_slots,
                    ParamSource::HwAuto,
                    format!(
                        "按单岛可用主机内存 {:.1} GiB 与 DP={dp} 自动配置 Pool3 Host Spill = {final_slots} 槽",
                        per_dp_safe_ram_gib
                    ),
                )
            };
        record(
            "pool3_host_spill_slots",
            serde_json::json!(pool3_host_spill_slots),
            spill_src,
            spill_reason,
        );

        // 10. CUDA Graph capture sizes, 1M decode graph cap & Muse Split-KV waves
        let (cuda_graph_capture_sizes, cg_src, cg_reason) = if cfg.disable_cuda_graph {
            (
                Vec::new(),
                ParamSource::Cli,
                "已禁用 CUDA Graph（同步关闭主模型、DFlash2 与 MTP 图捕获）".to_string(),
            )
        } else if let Some(ref explicit) = cfg.cuda_graph_capture_sizes {
            let mut sizes: Vec<usize> = explicit
                .iter()
                .copied()
                .filter(|&s| (1..=64).contains(&s))
                .collect();
            sizes.sort_unstable();
            sizes.dedup();
            if sizes.is_empty() {
                sizes.push(1);
            }
            (
                sizes.clone(),
                ParamSource::Cli,
                format!("显式指定 CUDA Graph 批大小捕获表 = {sizes:?}"),
            )
        } else {
            let max_s = cfg.max_num_seqs.clamp(1, 64) as usize;
            let mut sizes = Vec::new();
            let mut p = 1usize;
            while p <= max_s {
                sizes.push(p);
                p <<= 1;
            }
            if sizes.is_empty() {
                sizes.push(1);
            }
            (
                sizes.clone(),
                ParamSource::HwAuto,
                format!("按 <= max_num_seqs({max_s}) 自动生成 2 的幂次捕获表 {sizes:?}"),
            )
        };
        record(
            "cuda_graph_capture_sizes",
            serde_json::json!(cuda_graph_capture_sizes),
            cg_src,
            cg_reason,
        );

        let max_auto_decode_graph_ctx = DEFAULT_MAX_AUTO_DECODE_GRAPH_CTX;
        record(
            "max_auto_decode_graph_ctx",
            serde_json::json!(max_auto_decode_graph_ctx),
            ParamSource::Default,
            "解除旧 524,288 截断限制，原生直通 1M (1,048,576) 解码图".to_string(),
        );

        let muse_split_kv_waves = (hw.num_sms / 2).max(1);
        record(
            "muse_split_kv_waves",
            serde_json::json!(muse_split_kv_waves),
            ParamSource::HwAuto,
            format!(
                "按真实 GPU SM 数 ({}) ÷ 2 对齐 Split-KV 波数 = {muse_split_kv_waves}",
                hw.num_sms
            ),
        );

        // 11. Scheduler coalescing, Muse Radix slots, QSA Bq2, MoE 2-CTA, pack threads, SSD, vision
        let (idle_coalesce_ms, idle_src, idle_reason) = if let Some(v) = cfg.idle_coalesce_ms {
            let clamped = v.min(500);
            (
                clamped,
                ParamSource::Cli,
                format!("显式指定空闲请求合并窗口 = {clamped} ms"),
            )
        } else if let Some(env_v) = debug_overrides.idle_coalesce_ms_env {
            let clamped = env_v.min(500);
            (
                clamped,
                ParamSource::Env,
                format!("环境变量 SM75_IDLE_COALESCE_MS={clamped} ms 覆写空闲请求合并窗口"),
            )
        } else if cfg.max_num_seqs <= 1 {
            (
                0,
                ParamSource::HwAuto,
                "单并发 (max_num_seqs<=1) 自动设为 0ms 消除首包等待".to_string(),
            )
        } else {
            (
                DEFAULT_IDLE_COALESCE_MS,
                ParamSource::HwAuto,
                format!("空闲请求合并窗口 = {DEFAULT_IDLE_COALESCE_MS} ms"),
            )
        };
        record(
            "idle_coalesce_ms",
            serde_json::json!(idle_coalesce_ms),
            idle_src,
            idle_reason,
        );

        let (packed_prefill_wait_ms, packed_wait_src) =
            if cfg.packed_prefill_wait_ms != DEFAULT_PACKED_PREFILL_WAIT_MS {
                (cfg.packed_prefill_wait_ms, ParamSource::Cli)
            } else if let Some(env_wait) = debug_overrides.packed_prefill_wait_ms_env {
                (env_wait.min(2000), ParamSource::Env)
            } else if cfg.idle_coalesce_ms == Some(0) {
                (0, ParamSource::Cli)
            } else if debug_overrides.idle_coalesce_ms_env == Some(0)
                && cfg.idle_coalesce_ms.is_none()
            {
                (0, ParamSource::Env)
            } else {
                (cfg.packed_prefill_wait_ms, ParamSource::Default)
            };
        record(
            "packed_prefill_wait_ms",
            serde_json::json!(packed_prefill_wait_ms),
            packed_wait_src,
            format!("打包 Prefill 攒批等待上限 = {packed_prefill_wait_ms} ms"),
        );

        let (muse_radix_slots, muse_radix_src, muse_radix_reason) = if cfg.muse_radix_slots > 0 {
            let clamped = cfg.muse_radix_slots.min(MAX_MUSE_RADIX_SLOTS);
            (
                clamped,
                ParamSource::Cli,
                format!("显式启用 Muse Radix SWA 快照复用槽位 = {clamped} (0..={MAX_MUSE_RADIX_SLOTS})"),
            )
        } else if let Some(env_slots) = debug_overrides.muse_radix_slots_env {
            let clamped = env_slots.min(MAX_MUSE_RADIX_SLOTS);
            (
                clamped,
                ParamSource::Env,
                format!("环境变量 SM75_MUSE_RADIX_SLOTS={clamped} 启用 Muse Radix SWA 快照槽位"),
            )
        } else {
            (
                DEFAULT_MUSE_RADIX_SLOTS,
                ParamSource::Default,
                "默认关闭 Muse Radix SWA 快照复用（0 = 关闭，1..=16 显式开启）".to_string(),
            )
        };
        record(
            "muse_radix_slots",
            serde_json::json!(muse_radix_slots),
            muse_radix_src,
            muse_radix_reason,
        );

        let qsa_bq2_min_vis = match cfg.qsa_bq2_min_vis {
            AutoU32::Auto => 0,
            AutoU32::Explicit(v) => v,
        };
        record(
            "qsa_bq2_min_vis",
            serde_json::json!(qsa_bq2_min_vis),
            if cfg.qsa_bq2_min_vis.is_auto() {
                ParamSource::Default
            } else {
                ParamSource::Cli
            },
            if qsa_bq2_min_vis == 0 {
                "默认 0（禁用 Bq=2 自适应，保持 16K..131K 最优 Bq=4）".to_string()
            } else {
                format!("当可见长度 >= {qsa_bq2_min_vis} 时启用 QSA Bq=2")
            },
        );

        let pack_cache_max_gb = cfg.pack_cache_max_gb.min(16_384);
        record(
            "pack_cache_max_gb",
            serde_json::json!(pack_cache_max_gb),
            if pack_cache_max_gb > 0 {
                ParamSource::Cli
            } else {
                ParamSource::Default
            },
            if pack_cache_max_gb > 0 {
                format!(
                    ".sm75pack 缓存容量上限 = {pack_cache_max_gb} GiB（>0 时按最久未用指纹组自动淘汰并保护当前模型）"
                )
            } else {
                "0 = 不限制（不自动淘汰用户宿主机 .sm75pack 缓存目录）".to_string()
            },
        );

        let pack_read_threads = cfg
            .pack_read_threads
            .unwrap_or_else(|| hw.cpu_cores.clamp(1, 8))
            .clamp(1, 32);
        record(
            "pack_read_threads",
            serde_json::json!(pack_read_threads),
            if cfg.pack_read_threads.is_some() {
                ParamSource::Cli
            } else {
                ParamSource::HwAuto
            },
            format!(
                ".sm75pack 并行 pread 线程数 = {pack_read_threads}（CPU 核数={}）",
                hw.cpu_cores
            ),
        );

        let ssd_cache_dir = cfg
            .ssd_cache_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let ssd_enabled = ssd_cache_dir.is_some();
        record(
            "ssd_enabled",
            serde_json::json!(ssd_enabled),
            if ssd_enabled {
                ParamSource::Cli
            } else {
                ParamSource::Default
            },
            if ssd_enabled {
                format!(
                    "启用 Tier-3 V5 O_DIRECT SSD 缓存 ({})",
                    ssd_cache_dir.as_deref().unwrap_or("")
                )
            } else {
                "默认关闭 Tier-3 SSD 前缀缓存".to_string()
            },
        );

        let moe_top_k = match arch {
            ModelArch::Qwen4Moe35BA3B => Some(cfg.moe_top_k.unwrap_or(8)),
            _ => None,
        };
        record(
            "moe_top_k",
            serde_json::json!(moe_top_k),
            match (arch, cfg.moe_top_k) {
                (ModelArch::Qwen4Moe35BA3B, Some(_)) => ParamSource::Cli,
                (ModelArch::Qwen4Moe35BA3B, None) => ParamSource::Default,
                _ => ParamSource::HwAuto,
            },
            match (arch, moe_top_k) {
                (ModelArch::Qwen4Moe35BA3B, Some(k)) if cfg.moe_top_k.is_some() => {
                    format!("显式指定 Qwen4 MoE 激活专家数 top_k = {k}")
                }
                (ModelArch::Qwen4Moe35BA3B, Some(k)) => {
                    format!("Qwen4 MoE 默认激活专家数 top_k = {k}")
                }
                _ => format!(
                    "{} 非 Qwen4 MoE 架构，无需 moe_top_k",
                    friendly_arch_name(arch)
                ),
            },
        );
        let dp_imbalance = cfg.dp_max_queued_token_imbalance.filter(|&v| v > 0);
        let vision_enabled = cfg.vision_mode.is_enabled();
        record(
            "vision_mode",
            serde_json::json!(cfg.vision_mode.as_str()),
            ParamSource::Default,
            match cfg.vision_mode {
                VisionMode::Ephemeral => "默认 ephemeral 按需加载（空闲 0 GiB 显存）".to_string(),
                VisionMode::Resident => "常驻显存模式 resident（占约 0.96 GiB/卡）".to_string(),
                VisionMode::Off => "已禁用视觉编码器 off".to_string(),
            },
        );
        record(
            "spec_adaptive",
            serde_json::json!(cfg.spec_adaptive),
            ParamSource::Default,
            format!(
                "自适应投机宽度显式状态 = {}",
                if cfg.spec_adaptive { "true" } else { "false" }
            ),
        );

        // Stable config fingerprint covering all effective behavioral fields (excluding secrets).
        // Built via `serde_json::Map` (preserving exact key order & values) to avoid deep
        // `serde_json::json!` macro recursion limits on rustc 1.89+.
        let mut fp_map = serde_json::Map::with_capacity(58);
        fp_map.insert("schema_version".to_string(), serde_json::json!(TUNING_SCHEMA_VERSION));
        fp_map.insert("arch".to_string(), serde_json::json!(arch));
        fp_map.insert("quant".to_string(), serde_json::json!(quant));
        fp_map.insert("tp".to_string(), serde_json::json!(tp));
        fp_map.insert("ep".to_string(), serde_json::json!(ep));
        fp_map.insert("dcp".to_string(), serde_json::json!(dcp));
        fp_map.insert("dp".to_string(), serde_json::json!(dp));
        fp_map.insert("max_model_len".to_string(), serde_json::json!(cfg.max_model_len));
        fp_map.insert("max_num_seqs".to_string(), serde_json::json!(cfg.max_num_seqs));
        fp_map.insert(
            "gpu_memory_utilization".to_string(),
            serde_json::json!((cfg.gpu_memory_utilization * 1000.0).round() as i64),
        );
        fp_map.insert("kv_cache_dtype".to_string(), serde_json::json!(cfg.kv_cache_dtype));
        fp_map.insert(
            "enable_prefix_caching".to_string(),
            serde_json::json!(cfg.enable_prefix_caching),
        );
        fp_map.insert("muse_radix_slots".to_string(), serde_json::json!(muse_radix_slots));
        fp_map.insert(
            "kv_cpu_offload_gb".to_string(),
            serde_json::json!((kv_cpu_offload_gb * 100.0).round() as i64),
        );
        fp_map.insert("ssd_enabled".to_string(), serde_json::json!(ssd_enabled));
        fp_map.insert("precision_mode".to_string(), serde_json::json!(eff_mode));
        fp_map.insert("dense_quant".to_string(), serde_json::json!(eff_dense));
        fp_map.insert("lm_head_quant".to_string(), serde_json::json!(eff_lm_head));
        fp_map.insert(
            "prefill_ar_dtype".to_string(),
            serde_json::json!(eff_prefill_ar),
        );
        fp_map.insert(
            "prefill_ar_oneway_d2h".to_string(),
            serde_json::json!(prefill_ar_oneway_d2h),
        );
        fp_map.insert(
            "qsa_indexer_dtype".to_string(),
            serde_json::json!(eff_qsa_idx),
        );
        fp_map.insert(
            "moe_prefill_accum".to_string(),
            serde_json::json!(eff_moe_accum),
        );
        fp_map.insert(
            "hc_prefill_imma".to_string(),
            serde_json::json!(hc_prefill_imma),
        );
        fp_map.insert(
            "int8_cublaslt_prefill".to_string(),
            serde_json::json!(int8_cublaslt_prefill),
        );
        fp_map.insert("decode_w8a8".to_string(), serde_json::json!(decode_w8a8));
        fp_map.insert(
            "prefill_chunk_tokens".to_string(),
            serde_json::json!(prefill_chunk_tokens),
        );
        fp_map.insert("prefill_ws_mb".to_string(), serde_json::json!(prefill_ws_mb));
        fp_map.insert(
            "cublaslt_int8_scratch_mb".to_string(),
            serde_json::json!(cublaslt_int8_scratch_mb),
        );
        fp_map.insert("dual_fp16_cache".to_string(), serde_json::json!(dual_fp16_cache));
        fp_map.insert("fp8_half_ring".to_string(), serde_json::json!(fp8_half_ring));
        fp_map.insert(
            "beta9_hc_fp16_fused".to_string(),
            serde_json::json!(beta9_hc_fp16_fused),
        );
        fp_map.insert(
            "beta9_qsa_rev32k".to_string(),
            serde_json::json!(beta9_qsa_rev32k),
        );
        fp_map.insert(
            "beta9_split_index_qk".to_string(),
            serde_json::json!(beta9_split_index_qk),
        );
        fp_map.insert(
            "beta9_moe_gdn_strided".to_string(),
            serde_json::json!(beta9_moe_gdn_strided),
        );
        fp_map.insert(
            "beta9_async_ag_i32".to_string(),
            serde_json::json!(beta9_async_ag_i32),
        );
        fp_map.insert(
            "beta9_sp4_l0_ple".to_string(),
            serde_json::json!(beta9_sp4_l0_ple),
        );
        fp_map.insert("skinny_moe_nvfp4".to_string(), serde_json::json!(skinny_moe_nvfp4));
        fp_map.insert("prefill_ar_route".to_string(), serde_json::json!(prefill_ar_route));
        fp_map.insert("p2p_dma_mode".to_string(), serde_json::json!(p2p_dma_mode));
        fp_map.insert("prefill_hc_sp".to_string(), serde_json::json!(prefill_hc_sp));
        fp_map.insert("prefill_pingpong".to_string(), serde_json::json!(prefill_pingpong));
        fp_map.insert("pool3_max_slots".to_string(), serde_json::json!(pool3_max_slots));
        fp_map.insert(
            "pool3_host_spill_slots".to_string(),
            serde_json::json!(pool3_host_spill_slots),
        );
        fp_map.insert(
            "enable_premix_l2".to_string(),
            serde_json::json!(cfg.enable_premix_l2),
        );
        fp_map.insert(
            "cuda_graph_capture_sizes".to_string(),
            serde_json::json!(cuda_graph_capture_sizes),
        );
        fp_map.insert(
            "disable_cuda_graph".to_string(),
            serde_json::json!(cfg.disable_cuda_graph),
        );
        fp_map.insert(
            "max_auto_decode_graph_ctx".to_string(),
            serde_json::json!(max_auto_decode_graph_ctx),
        );
        fp_map.insert(
            "muse_split_kv_waves".to_string(),
            serde_json::json!(muse_split_kv_waves),
        );
        fp_map.insert("vision_mode".to_string(), serde_json::json!(cfg.vision_mode));
        fp_map.insert("spec_method".to_string(), serde_json::json!(cfg.spec_method));
        fp_map.insert("spec_adaptive".to_string(), serde_json::json!(cfg.spec_adaptive));
        fp_map.insert("qsa_bq2_min_vis".to_string(), serde_json::json!(qsa_bq2_min_vis));
        fp_map.insert("moe_nvfp4_2cta".to_string(), serde_json::json!(cfg.moe_nvfp4_2cta));
        fp_map.insert("moe_top_k".to_string(), serde_json::json!(moe_top_k));
        fp_map.insert("idle_coalesce_ms".to_string(), serde_json::json!(idle_coalesce_ms));
        fp_map.insert(
            "packed_prefill_wait_ms".to_string(),
            serde_json::json!(packed_prefill_wait_ms),
        );
        fp_map.insert(
            "dp_max_queued_token_imbalance".to_string(),
            serde_json::json!(dp_imbalance),
        );
        fp_map.insert(
            "debug_override_count".to_string(),
            serde_json::json!(active_debug_overrides.len()),
        );
        fp_map.insert(
            "debug_overrides_fingerprint".to_string(),
            serde_json::json!(debug_overrides.fingerprint),
        );
        let fp_payload = serde_json::Value::Object(fp_map);
        let config_fingerprint =
            sha256_short_hex(&serde_json::to_vec(&fp_payload).unwrap_or_default(), 16);

        Self {
            schema_version: TUNING_SCHEMA_VERSION.to_string(),
            schema_hash: SCHEMA_HASH.to_string(),
            config_fingerprint,
            model_path: cfg.model_path.clone(),
            served_model_name: cfg.served_model_name.clone(),
            arch,
            quant,
            preset: cfg.preset.clone(),
            tp,
            ep,
            dcp,
            dp,
            cuda_visible_devices: cfg.cuda_visible_devices.clone(),
            max_model_len: cfg.max_model_len,
            max_num_seqs: cfg.max_num_seqs,
            gpu_memory_utilization: cfg.gpu_memory_utilization,
            spec_method: cfg.spec_method.clone(),
            draft_model: cfg.draft_model.clone(),
            num_speculative_tokens: cfg.num_speculative_tokens,
            spec_adaptive: cfg.spec_adaptive,
            kv_cache_dtype: cfg.kv_cache_dtype,
            enable_prefix_caching: cfg.enable_prefix_caching,
            muse_radix_slots,
            kv_cpu_offload_gb,
            ssd_enabled,
            ssd_cache_dir,
            ssd_cache_max_gb: cfg.ssd_cache_max_gb,
            ssd_cache_interval_tokens: cfg.ssd_cache_interval_tokens,
            pool3_max_slots,
            pool3_host_spill_slots,
            enable_premix_l2: cfg.enable_premix_l2,
            l2_state_max_slots: cfg.l2_state_max_slots,
            vision_mode: cfg.vision_mode,
            vision_enabled,
            max_images_per_prompt: cfg.max_images_per_prompt,
            max_videos_per_prompt: cfg.max_videos_per_prompt,
            video_fps: cfg.video_fps,
            video_max_frames: cfg.video_max_frames,
            max_audios_per_prompt: cfg.max_audios_per_prompt,
            image_embed_cache_mb: cfg.image_embed_cache_mb,
            image_decode_concurrency: cfg.image_decode_concurrency,
            image_allowed_hosts: cfg.image_allowed_hosts.clone(),
            pack_cache_mode: cfg.pack_cache_mode,
            pack_cache_dir: cfg.pack_cache_dir.clone(),
            pack_cache_max_gb,
            pack_read_threads,
            pack_async_commit: cfg.pack_async_commit,
            load_prefetch_budget_gb: cfg.load_prefetch_budget_gb,
            ple_ram_mode: cfg.ple_ram_mode,
            host_malloc_trim_secs: cfg.host_malloc_trim_secs,
            aot_lib_path: cfg.aot_lib_path.clone(),
            humming_lib_path: cfg.humming_lib_path.clone(),
            precision_mode: eff_mode,
            dense_quant: eff_dense,
            lm_head_quant: eff_lm_head,
            prefill_ar_dtype: eff_prefill_ar,
            prefill_ar_oneway_d2h,
            qsa_indexer_dtype: eff_qsa_idx,
            moe_prefill_accum_policy: eff_moe_accum_policy,
            moe_prefill_accum: eff_moe_accum,
            hc_prefill_imma,
            int8_cublaslt_prefill,
            decode_w8a8,
            int8_sqnr_min_db: cfg.int8_sqnr_min_db,
            prefill_chunk_tokens,
            long_prefill_token_threshold: cfg.long_prefill_token_threshold,
            prefill_ws_mb,
            cublaslt_int8_scratch_mb,
            dual_fp16_cache_policy: cfg.dual_fp16_cache,
            dual_fp16_cache,
            dual_fp16_full_min_mib,
            dual_fp16_shared_min_mib,
            fp8_half_ring_policy: cfg.fp8_half_ring,
            fp8_half_ring,
            beta9_hc_fp16_fused,
            beta9_qsa_rev32k,
            beta9_split_index_qk,
            beta9_moe_gdn_strided,
            beta9_async_ag_i32,
            beta9_sp4_l0_ple,
            skinny_moe_nvfp4,
            prefill_pingpong,
            prefill_pingpong_min_tokens,
            qsa_bq2_min_vis,
            moe_nvfp4_2cta: cfg.moe_nvfp4_2cta,
            moe_top_k,
            idle_coalesce_ms,
            packed_prefill_wait_ms,
            packed_prefill_min_decode: cfg.packed_prefill_min_decode,
            packed_prefill_max_batch: cfg.packed_prefill_max_batch,
            packed_prefill_max_tokens: cfg.packed_prefill_max_tokens,
            packed_prefill_min_len: cfg.packed_prefill_min_len,
            dp_max_queued_token_imbalance: dp_imbalance,
            disable_cuda_graph: cfg.disable_cuda_graph,
            cuda_graph_capture_sizes,
            max_auto_decode_graph_ctx,
            muse_split_kv_waves,
            profile_layers: cfg.profile_layers,
            p2p_dma_mode,
            prefill_ar_route,
            prefill_ar_run_switch_probe,
            switch_full_mesh: hw.switch_full_mesh,
            prefill_hc_sp,
            pix_group_size,
            request_timeout_secs: cfg.request_timeout_secs,
            max_body_bytes: cfg.max_body_bytes,
            worker_spin_us: cfg.worker_spin_us,
            toolcall_forward_unknown: cfg.toolcall_forward_unknown,
            toolcall_compat_mode: cfg.toolcall_compat_mode,
            pstate_state_path: cfg.pstate_state_path.clone(),
            host: cfg.host.clone(),
            port: cfg.port,
            estimated_free_after_weights_bytes: free_after_weights,
            estimated_kv_bytes_per_rank: estimated_kv_bytes,
            resolved_params: params,
            active_debug_overrides,
        }
    }

    /// Return the resolved `ParallelTopology`.
    pub fn topology(&self) -> ParallelTopology {
        ParallelTopology {
            tp: self.tp,
            ep: self.ep,
            dcp: self.dcp,
            dp: self.dp,
        }
    }

    /// Active beta9/beta11 prefill fast-path flags resolved from typed config & `DebugOverrides`.
    #[inline]
    pub fn prefill_fast_path_flags(&self) -> crate::metrics::PrefillFastPathFlags {
        crate::metrics::PrefillFastPathFlags {
            hc_fp16_fused: self.beta9_hc_fp16_fused,
            qsa_rev32k: self.beta9_qsa_rev32k,
            split_index_qk: self.beta9_split_index_qk,
            moe_gdn_strided: self.beta9_moe_gdn_strided,
            async_ag_i32: self.beta9_async_ag_i32,
            fp8_half_ring: self.fp8_half_ring,
            sp4_l0_ple: self.beta9_sp4_l0_ple,
            hc_int8_imma: self.hc_prefill_imma,
            prefill_ar_i8: self.prefill_ar_dtype == PrefillArDType::Int8 && self.tp > 1,
            qsa_indexer_i8: self.arch == ModelArch::Qwen4Moe35BA3B
                && self.qsa_indexer_dtype == QsaIndexerDType::Int8,
            moe_fp16_prescaled: self.moe_prefill_accum == MoePrefillAccumMode::Fp16Prescaled,
        }
    }

    /// Alias for `packed_prefill_wait_ms` used by scheduler prefill coalescing.
    #[inline]
    pub fn prefill_coalesce_wait_ms(&self) -> u64 {
        self.packed_prefill_wait_ms
    }

    /// Map of parameter key -> `ResolvedParam` for JSON API responses.
    pub fn sources_map(&self) -> BTreeMap<String, ResolvedParam> {
        self.resolved_params
            .iter()
            .cloned()
            .map(|p| (p.key.clone(), p))
            .collect()
    }

    /// Emit **100% pure CLI flags** (`0` `SM75_*` env vars, `0` secrets) reproducing this exact
    /// effective runtime configuration in either `Minimal` or `Explicit` mode.
    pub fn to_cli_args(&self, mode: CliEmitMode) -> Vec<String> {
        let mut args = Vec::with_capacity(64);
        let push_kv = |args: &mut Vec<String>, flag: &str, val: String| {
            args.push(flag.to_string());
            args.push(val);
        };

        let arch_str = match self.arch {
            ModelArch::Qwen4Moe35BA3B => "qwen4",
            ModelArch::Qwen38Dense27B => "qwen38",
            ModelArch::MuseGlimmer15_30B => "muse_glimmer",
        };
        let quant_str = match self.quant {
            QuantScheme::Nvfp4Mixed => "nvfp4",
            QuantScheme::Fp8 => "fp8",
        };
        let kv_str = match self.kv_cache_dtype {
            KvCacheDType::Fp16 => "fp16",
            KvCacheDType::Fp8 => "fp8",
            KvCacheDType::Nvfp4 => "nvfp4",
        };

        if !self.model_path.trim().is_empty() {
            push_kv(&mut args, "--model", self.model_path.clone());
        }
        if !self.served_model_name.trim().is_empty() {
            push_kv(&mut args, "--served-model-name", self.served_model_name.clone());
        }
        if let Some(ref p) = self.preset {
            if !p.is_empty() && p != "auto" {
                push_kv(&mut args, "--preset", p.clone());
            }
        }

        if mode == CliEmitMode::Minimal {
            push_kv(&mut args, "--tp", self.tp.to_string());
            if self.dp != 1 {
                push_kv(&mut args, "--dp", self.dp.to_string());
            }
            if let Some(ref devs) = self.cuda_visible_devices {
                if !devs.trim().is_empty() {
                    push_kv(&mut args, "--cuda-visible-devices", devs.trim().to_string());
                }
            }
            if self.max_model_len != -1 {
                push_kv(&mut args, "--max-model-len", self.max_model_len.to_string());
            }
            let implicit_max_num_seqs = match self.preset.as_deref() {
                Some("long") => 1,
                Some("multi") => {
                    if self.dp >= 2 {
                        4
                    } else {
                        8
                    }
                }
                _ => 4,
            };
            if self.max_num_seqs != implicit_max_num_seqs {
                push_kv(&mut args, "--max-num-seqs", self.max_num_seqs.to_string());
            }
            if (self.gpu_memory_utilization - 0.90).abs() > 1e-4 {
                push_kv(
                    &mut args,
                    "--gpu-memory-utilization",
                    format!("{:.2}", self.gpu_memory_utilization),
                );
            }
            if self.kv_cache_dtype != KvCacheDType::Fp8 {
                push_kv(&mut args, "--kv-cache-dtype", kv_str.to_string());
            }
            if !self.enable_prefix_caching {
                args.push("--enable-prefix-caching=false".to_string());
            }
            if self.muse_radix_slots > 0 {
                push_kv(
                    &mut args,
                    "--muse-radix-slots",
                    self.muse_radix_slots.to_string(),
                );
            }
            if (self.kv_cpu_offload_gb - 16.0).abs() > 0.05 {
                push_kv(
                    &mut args,
                    "--kv-cpu-offload-gb",
                    format!("{:.1}", self.kv_cpu_offload_gb),
                );
            }
            if self.spec_method != "off" {
                push_kv(&mut args, "--spec-method", self.spec_method.clone());
                if let Some(ref dm) = self.draft_model {
                    if !dm.trim().is_empty() {
                        push_kv(&mut args, "--draft-model", dm.clone());
                    }
                }
                if let Some(k) = self.num_speculative_tokens {
                    push_kv(&mut args, "--num-spec-tokens", k.to_string());
                }
                args.push(format!(
                    "--spec-adaptive={}",
                    if self.spec_adaptive { "true" } else { "false" }
                ));
            } else if !self.spec_adaptive {
                args.push("--spec-adaptive=false".to_string());
            }
            if let Some(ref ssd) = self.ssd_cache_dir {
                push_kv(&mut args, "--ssd-cache-dir", ssd.clone());
                if self.ssd_cache_max_gb != DEFAULT_SSD_CACHE_MAX_GB {
                    push_kv(&mut args, "--ssd-cache-max-gb", self.ssd_cache_max_gb.to_string());
                }
            }
            if self.pack_cache_max_gb > 0 {
                push_kv(
                    &mut args,
                    "--pack-cache-max-gb",
                    self.pack_cache_max_gb.to_string(),
                );
            }
            if self.vision_mode != VisionMode::Ephemeral {
                push_kv(&mut args, "--vision-mode", self.vision_mode.as_str().to_string());
            }
            if (self.video_fps - DEFAULT_VIDEO_FPS).abs() > 1e-4 {
                push_kv(&mut args, "--video-fps", format_video_fps(self.video_fps));
            }
            match self.precision_mode {
                PrecisionMode::Fp16Quality => {}
                PrecisionMode::Int8Speed => {
                    push_kv(
                        &mut args,
                        "--precision-mode",
                        self.precision_mode.as_str().to_string(),
                    );
                }
                PrecisionMode::Custom => {
                    if self.dense_quant != DenseQuantMode::Fp16 {
                        push_kv(
                            &mut args,
                            "--dense-quant",
                            self.dense_quant.as_str().to_string(),
                        );
                    }
                    if self.lm_head_quant != LmHeadQuantMode::Fp16 {
                        push_kv(
                            &mut args,
                            "--lm-head-quant",
                            self.lm_head_quant.as_str().to_string(),
                        );
                    }
                    if self.prefill_ar_dtype != PrefillArDType::Fp16 {
                        push_kv(
                            &mut args,
                            "--prefill-ar-dtype",
                            self.prefill_ar_dtype.as_str().to_string(),
                        );
                    }
                    if self.arch == ModelArch::Qwen4Moe35BA3B
                        && self.qsa_indexer_dtype != QsaIndexerDType::Fp16
                    {
                        push_kv(
                            &mut args,
                            "--qsa-indexer-dtype",
                            self.qsa_indexer_dtype.as_str().to_string(),
                        );
                    }
                    if self.arch == ModelArch::Qwen4Moe35BA3B
                        && self.moe_prefill_accum_policy != MoePrefillAccumMode::Auto
                    {
                        push_kv(
                            &mut args,
                            "--moe-prefill-accum",
                            self.moe_prefill_accum_policy.as_str().to_string(),
                        );
                    }
                }
            }
            if self.fp8_half_ring_policy != AutoBool::Auto {
                push_kv(
                    &mut args,
                    "--fp8-half-ring",
                    self.fp8_half_ring_policy.as_str().to_string(),
                );
            }
            if let Some(k) = self.moe_top_k.filter(|&k| k != 8) {
                push_kv(&mut args, "--moe-top-k", k.to_string());
            }
            if self.disable_cuda_graph {
                args.push("--disable-cuda-graph=true".to_string());
            }
            let prefill_ar_explicit = self
                .resolved_params
                .iter()
                .find(|p| p.key == "prefill_ar_route")
                .map(|p| !matches!(p.source, ParamSource::HwAuto | ParamSource::Default))
                .unwrap_or(false);
            let emit_prefill_ar_route = match self.prefill_ar_route {
                PrefillArRouteMode::Auto | PrefillArRouteMode::None => false,
                PrefillArRouteMode::HostPinnedPipelined => {
                    prefill_ar_explicit || self.switch_full_mesh
                }
                _ => true,
            };
            if emit_prefill_ar_route {
                push_kv(
                    &mut args,
                    "--prefill-ar-route",
                    self.prefill_ar_route.as_str().to_string(),
                );
            }
            if self.profile_layers {
                args.push("--profile-layers".to_string());
            }
            if self.host != "0.0.0.0" {
                push_kv(&mut args, "--host", self.host.clone());
            }
            if self.port != 8000 {
                push_kv(&mut args, "--port", self.port.to_string());
            }
            return args;
        }

        // CliEmitMode::Explicit: emit every effective parameter as pure CLI flags.
        push_kv(&mut args, "--arch", arch_str.to_string());
        push_kv(&mut args, "--quant", quant_str.to_string());
        push_kv(&mut args, "--tp", self.tp.to_string());
        push_kv(&mut args, "--dp", self.dp.to_string());
        push_kv(&mut args, "--ep", self.ep.to_string());
        push_kv(&mut args, "--dcp", self.dcp.to_string());
        if let Some(ref devs) = self.cuda_visible_devices {
            if !devs.trim().is_empty() {
                push_kv(&mut args, "--cuda-visible-devices", devs.trim().to_string());
            }
        }
        push_kv(&mut args, "--max-model-len", self.max_model_len.to_string());
        push_kv(&mut args, "--max-num-seqs", self.max_num_seqs.to_string());
        push_kv(
            &mut args,
            "--gpu-memory-utilization",
            format!("{:.2}", self.gpu_memory_utilization),
        );
        push_kv(&mut args, "--kv-cache-dtype", kv_str.to_string());
        args.push(format!(
            "--enable-prefix-caching={}",
            if self.enable_prefix_caching { "true" } else { "false" }
        ));
        if self.muse_radix_slots > 0 {
            push_kv(
                &mut args,
                "--muse-radix-slots",
                self.muse_radix_slots.to_string(),
            );
        }
        push_kv(
            &mut args,
            "--kv-cpu-offload-gb",
            format!("{:.1}", self.kv_cpu_offload_gb),
        );
        if let Some(ref ssd) = self.ssd_cache_dir {
            push_kv(&mut args, "--ssd-cache-dir", ssd.clone());
            push_kv(&mut args, "--ssd-cache-max-gb", self.ssd_cache_max_gb.to_string());
            push_kv(
                &mut args,
                "--ssd-cache-interval-tokens",
                self.ssd_cache_interval_tokens.to_string(),
            );
        }
        push_kv(&mut args, "--spec-method", self.spec_method.clone());
        if let Some(ref dm) = self.draft_model {
            if !dm.trim().is_empty() {
                push_kv(&mut args, "--draft-model", dm.clone());
            }
        }
        if let Some(k) = self.num_speculative_tokens {
            push_kv(&mut args, "--num-spec-tokens", k.to_string());
        }
        args.push(format!(
            "--spec-adaptive={}",
            if self.spec_adaptive { "true" } else { "false" }
        ));
        push_kv(
            &mut args,
            "--precision-mode",
            self.precision_mode.as_str().to_string(),
        );
        push_kv(&mut args, "--dense-quant", self.dense_quant.as_str().to_string());
        push_kv(&mut args, "--lm-head-quant", self.lm_head_quant.as_str().to_string());
        push_kv(
            &mut args,
            "--prefill-ar-dtype",
            self.prefill_ar_dtype.as_str().to_string(),
        );
        push_kv(
            &mut args,
            "--qsa-indexer-dtype",
            self.qsa_indexer_dtype.as_str().to_string(),
        );
        push_kv(
            &mut args,
            "--moe-prefill-accum",
            self.moe_prefill_accum.as_str().to_string(),
        );
        push_kv(
            &mut args,
            "--int8-sqnr-min-db",
            format!("{:.1}", self.int8_sqnr_min_db),
        );
        push_kv(
            &mut args,
            "--max-num-batched-tokens",
            self.prefill_chunk_tokens.to_string(),
        );
        push_kv(
            &mut args,
            "--long-prefill-token-threshold",
            self.long_prefill_token_threshold.to_string(),
        );
        push_kv(&mut args, "--prefill-ws-mb", self.prefill_ws_mb.to_string());
        push_kv(
            &mut args,
            "--dual-fp16-cache",
            self.dual_fp16_cache_policy.as_str().to_string(),
        );
        push_kv(
            &mut args,
            "--fp8-half-ring",
            self.fp8_half_ring_policy.as_str().to_string(),
        );
        push_kv(
            &mut args,
            "--prefill-pingpong",
            if self.prefill_pingpong { "on" } else { "off" }.to_string(),
        );
        push_kv(
            &mut args,
            "--skinny-moe-nvfp4",
            if self.skinny_moe_nvfp4 { "on" } else { "off" }.to_string(),
        );
        push_kv(&mut args, "--qsa-bq2-min-vis", self.qsa_bq2_min_vis.to_string());
        push_kv(
            &mut args,
            "--moe-nvfp4-2cta",
            self.moe_nvfp4_2cta.as_str().to_string(),
        );
        if let Some(k) = self.moe_top_k {
            push_kv(&mut args, "--moe-top-k", k.to_string());
        }
        push_kv(
            &mut args,
            "--idle-coalesce-ms",
            self.idle_coalesce_ms.to_string(),
        );
        push_kv(
            &mut args,
            "--packed-prefill-wait-ms",
            self.packed_prefill_wait_ms.to_string(),
        );
        push_kv(
            &mut args,
            "--packed-prefill-min-decode",
            self.packed_prefill_min_decode.to_string(),
        );
        push_kv(
            &mut args,
            "--packed-prefill-max-batch",
            self.packed_prefill_max_batch.to_string(),
        );
        push_kv(
            &mut args,
            "--packed-prefill-max-tokens",
            self.packed_prefill_max_tokens.to_string(),
        );
        push_kv(
            &mut args,
            "--packed-prefill-min-len",
            self.packed_prefill_min_len.to_string(),
        );
        push_kv(&mut args, "--pool3-max-slots", self.pool3_max_slots.to_string());
        push_kv(
            &mut args,
            "--pool3-host-spill-slots",
            self.pool3_host_spill_slots.to_string(),
        );
        args.push(format!(
            "--enable-premix-l2={}",
            if self.enable_premix_l2 { "true" } else { "false" }
        ));
        if let Some(slots) = self.l2_state_max_slots {
            push_kv(&mut args, "--l2-state-max-slots", slots.to_string());
        }
        push_kv(
            &mut args,
            "--dp-max-queued-token-imbalance",
            self.dp_max_queued_token_imbalance
                .map(|v| v.to_string())
                .unwrap_or_else(|| "0".to_string()),
        );
        args.push(format!(
            "--disable-cuda-graph={}",
            if self.disable_cuda_graph { "true" } else { "false" }
        ));
        if !self.cuda_graph_capture_sizes.is_empty() {
            let csv = self
                .cuda_graph_capture_sizes
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(",");
            push_kv(&mut args, "--cuda-graph-capture-sizes", csv);
        }
        push_kv(&mut args, "--p2p-dma-mode", self.p2p_dma_mode.as_str().to_string());
        if self.prefill_ar_route != PrefillArRouteMode::None {
            push_kv(
                &mut args,
                "--prefill-ar-route",
                self.prefill_ar_route.as_str().to_string(),
            );
        }
        args.push(format!(
            "--prefill-hc-sp={}",
            if self.prefill_hc_sp { "on" } else { "off" }
        ));
        push_kv(&mut args, "--pix-group-size", self.pix_group_size.to_string());
        push_kv(&mut args, "--vision-mode", self.vision_mode.as_str().to_string());
        push_kv(
            &mut args,
            "--max-images-per-prompt",
            self.max_images_per_prompt.to_string(),
        );
        push_kv(
            &mut args,
            "--max-videos-per-prompt",
            self.max_videos_per_prompt.to_string(),
        );
        push_kv(&mut args, "--video-fps", format_video_fps(self.video_fps));
        push_kv(
            &mut args,
            "--video-max-frames",
            self.video_max_frames.to_string(),
        );
        push_kv(
            &mut args,
            "--image-embed-cache-mb",
            self.image_embed_cache_mb.to_string(),
        );
        push_kv(
            &mut args,
            "--image-decode-concurrency",
            self.image_decode_concurrency.to_string(),
        );
        if let Some(ref hosts) = self.image_allowed_hosts {
            if !hosts.trim().is_empty() {
                push_kv(&mut args, "--image-allowed-hosts", hosts.trim().to_string());
            }
        }
        push_kv(
            &mut args,
            "--pack-cache-mode",
            self.pack_cache_mode.as_str().to_string(),
        );
        if let Some(ref dir) = self.pack_cache_dir {
            if !dir.trim().is_empty() {
                push_kv(&mut args, "--pack-cache-dir", dir.trim().to_string());
            }
        }
        if self.pack_cache_max_gb > 0 {
            push_kv(
                &mut args,
                "--pack-cache-max-gb",
                self.pack_cache_max_gb.to_string(),
            );
        }
        push_kv(
            &mut args,
            "--pack-read-threads",
            self.pack_read_threads.to_string(),
        );
        args.push(format!(
            "--pack-async-commit={}",
            if self.pack_async_commit { "true" } else { "false" }
        ));
        push_kv(
            &mut args,
            "--load-prefetch-budget-gb",
            format!("{:.1}", self.load_prefetch_budget_gb),
        );
        push_kv(&mut args, "--ple-ram-mode", self.ple_ram_mode.as_str().to_string());
        push_kv(
            &mut args,
            "--host-malloc-trim-secs",
            self.host_malloc_trim_secs.to_string(),
        );
        if let Some(ref p) = self.aot_lib_path {
            if !p.trim().is_empty() {
                push_kv(&mut args, "--aot-lib-path", p.trim().to_string());
            }
        }
        if let Some(ref p) = self.humming_lib_path {
            if !p.trim().is_empty() {
                push_kv(&mut args, "--humming-lib-path", p.trim().to_string());
            }
        }
        push_kv(
            &mut args,
            "--request-timeout-secs",
            self.request_timeout_secs.to_string(),
        );
        push_kv(&mut args, "--max-body-bytes", self.max_body_bytes.to_string());
        push_kv(&mut args, "--worker-spin-us", self.worker_spin_us.to_string());
        args.push(format!(
            "--toolcall-forward-unknown={}",
            if self.toolcall_forward_unknown { "true" } else { "false" }
        ));
        args.push(format!(
            "--toolcall-compat-mode={}",
            if self.toolcall_compat_mode { "true" } else { "false" }
        ));
        if let Some(ref p) = self.pstate_state_path {
            if !p.trim().is_empty() {
                push_kv(&mut args, "--pstate-state-path", p.trim().to_string());
            }
        }
        if self.profile_layers {
            args.push("--profile-layers".to_string());
        }
        push_kv(&mut args, "--host", self.host.clone());
        push_kv(&mut args, "--port", self.port.to_string());
        args
    }

    /// Format a shell-safe pure CLI command string (ZERO `SM75_*` env vars).
    pub fn format_reproducible_cli(&self, bin: &str, mode: CliEmitMode) -> String {
        let mut parts = Vec::new();
        parts.push(shell_escape_token(bin));
        for arg in self.to_cli_args(mode) {
            parts.push(shell_escape_token(&arg));
        }
        parts.join(" ")
    }
}

fn friendly_arch_name(arch: ModelArch) -> &'static str {
    match arch {
        ModelArch::Qwen4Moe35BA3B => "Qwen4",
        ModelArch::Qwen38Dense27B => "Qwen3.8",
        ModelArch::MuseGlimmer15_30B => "Muse-Glimmer",
    }
}

fn format_video_fps(fps: f32) -> String {
    let s = format!("{fps:.2}");
    if let Some(trimmed) = s.strip_suffix('0') {
        if trimmed.ends_with('.') {
            s
        } else {
            trimmed.to_string()
        }
    } else {
        s
    }
}

fn shell_escape_token(tok: &str) -> String {
    if tok.is_empty() {
        return "''".to_string();
    }
    let safe = tok
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | ':' | '=' | ','));
    if safe {
        tok.to_string()
    } else {
        format!("'{}'", tok.replace('\'', "'\"'\"'"))
    }
}

/// Parse model family hint (`qwen4`, `qwen38`, `muse_glimmer`) into `ModelArch`.
pub fn parse_model_family(raw: &str) -> ModelArch {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.contains("muse") || lower.contains("glimmer") {
        ModelArch::MuseGlimmer15_30B
    } else if lower.contains("qwen3.8") || lower.contains("qwen38") || lower.contains("27b") {
        ModelArch::Qwen38Dense27B
    } else {
        ModelArch::Qwen4Moe35BA3B
    }
}

/// Hardware-aware recommendation generator for `sm75-console` & CLI wizards:
/// - 8-GPU `multi == true` -> `DP=2 × TP=4`
/// - Non-power-of-2 GPU counts (`3 -> 2`, `5/6/7 -> 4`) -> `floor_pow2`
/// - Maps `cuda_visible_devices` cleanly to real `hw.device_ids` (never hardcodes `0,1,2,3`)
/// - Adapts safely to 11 GiB (2080Ti) and 24 GiB (Titan/RTX6000) VRAM tiers.
pub fn recommended_for_hardware(
    hw: &HardwareTopologyProfile,
    model_family: &str,
    multi: bool,
) -> RtTuningConfig {
    let arch = parse_model_family(model_family);
    let mut cfg = RtTuningConfig::default();
    cfg.arch = match arch {
        ModelArch::Qwen4Moe35BA3B => "qwen4".to_string(),
        ModelArch::Qwen38Dense27B => "qwen38".to_string(),
        ModelArch::MuseGlimmer15_30B => "muse_glimmer".to_string(),
    };
    cfg.quant = "nvfp4".to_string();

    let (tp, dp) = if hw.visible_gpus >= 8 && multi {
        (4u32, 2u32)
    } else {
        (floor_pow2_gpus(hw.visible_gpus), 1u32)
    };
    let used_gpus = (tp * dp) as usize;
    cfg.tp = Some(tp);
    cfg.dp = Some(dp);
    cfg.ep = Some(match arch {
        ModelArch::Qwen4Moe35BA3B => tp.min(4),
        ModelArch::Qwen38Dense27B | ModelArch::MuseGlimmer15_30B => 1,
    });
    cfg.dcp = Some(hw.max_dcp_for_tp(tp, arch));

    if !hw.device_ids.is_empty() {
        let selected: Vec<String> = hw
            .device_ids
            .iter()
            .take(used_gpus.max(1))
            .map(|id| id.to_string())
            .collect();
        if !selected.is_empty() {
            cfg.cuda_visible_devices = Some(selected.join(","));
        }
    }

    let is_vram_11g = hw.per_gpu_vram_bytes <= 12 * GIB;
    if is_vram_11g {
        NamedPreset::Vram11g.apply_to(&mut cfg, hw);
        cfg.tp = Some(tp);
        cfg.dp = Some(dp);
    } else if hw.per_gpu_vram_bytes >= 20 * GIB {
        NamedPreset::Vram24g.apply_to(&mut cfg, hw);
        cfg.tp = Some(tp);
        cfg.dp = Some(dp);
    }

    if multi {
        cfg.max_num_seqs = if is_vram_11g {
            if tp <= 2 { 2 } else { 4 }
        } else if dp >= 2 {
            4
        } else {
            8
        };
        cfg.idle_coalesce_ms = Some(DEFAULT_IDLE_COALESCE_MS);
        cfg.preset = Some(if is_vram_11g {
            NamedPreset::Vram11g.as_str().to_string()
        } else if hw.visible_gpus >= 8 {
            NamedPreset::EightXT10Dp2Tp4.as_str().to_string()
        } else {
            NamedPreset::Multi.as_str().to_string()
        });
    } else {
        cfg.max_num_seqs = if is_vram_11g {
            if tp <= 2 { 2 } else { 4 }
        } else {
            4
        };
        cfg.max_model_len = -1;
        cfg.preset = Some(if is_vram_11g {
            NamedPreset::Vram11g.as_str().to_string()
        } else if hw.visible_gpus >= 8 {
            NamedPreset::EightXT10Tp8.as_str().to_string()
        } else if tp == 4 && hw.per_gpu_vram_bytes > 12 * GIB && hw.per_gpu_vram_bytes < 20 * GIB {
            NamedPreset::FourXT10Peak.as_str().to_string()
        } else if tp == 2 && hw.per_gpu_vram_bytes > 12 * GIB && hw.per_gpu_vram_bytes < 20 * GIB {
            NamedPreset::TwoXT10.as_str().to_string()
        } else {
            NamedPreset::Auto.as_str().to_string()
        });
    }

    cfg
}

/// Canonical parameter schema list for `sm75-rt --print-schema` & `sm75-console` (Contract `C-701`).
/// Strictly lossless: zero lossy AllReduce compression flags or env vars are ever exposed.
pub fn canonical_tuning_descriptors() -> Vec<ParamSchemaEntry> {
    let all_models = || {
        vec![
            "qwen4".to_string(),
            "qwen38".to_string(),
            "muse_glimmer".to_string(),
        ]
    };
    let qwen_only = || vec!["qwen4".to_string(), "qwen38".to_string()];
    let qwen4_only = || vec!["qwen4".to_string()];
    let enums = |vals: &[&str]| Some(vals.iter().map(|s| (*s).to_string()).collect());
    #[allow(clippy::too_many_arguments)]
    let entry = |key: &str,
                 tier: u8,
                 group: &str,
                 cli_flag: &str,
                 env_var: &str,
                 value_type: &str,
                 default: serde_json::Value,
                 min: Option<serde_json::Value>,
                 max: Option<serde_json::Value>,
                 enum_values: Option<Vec<String>>,
                 models: Vec<String>,
                 description_zh: &str,
                 restart_required: bool| ParamSchemaEntry {
        key: key.to_string(),
        tier,
        group: group.to_string(),
        cli_flag: cli_flag.to_string(),
        env_var: env_var.to_string(),
        value_type: value_type.to_string(),
        default,
        min,
        max,
        enum_values,
        models,
        description_zh: description_zh.to_string(),
        restart_required,
    };

    vec![
        // Tier 1: Model, preset, topology, capacity & speculative decoding
        entry("model_path", 1, "model", "--model", "MODEL", "string", serde_json::json!(""), None, None, None, all_models(), "本地 HuggingFace/ModelScope 模型权重目录路径", true),
        entry("served_model_name", 1, "model", "--served-model-name", "SERVED_MODEL_NAME", "string", serde_json::json!(""), None, None, None, all_models(), "对外暴露的模型名称（用于 /v1/models 与 /metrics）", true),
        entry("arch", 1, "model", "--arch", "SM75_ARCH", "enum", serde_json::json!("auto"), None, None, enums(&["auto", "qwen4", "qwen38", "muse_glimmer"]), all_models(), "模型架构类型；auto 时从 config.json 自动识别", true),
        entry("quant", 1, "model", "--quant", "SM75_QUANT", "enum", serde_json::json!("auto"), None, None, enums(&["auto", "nvfp4", "fp8"]), all_models(), "权重主量化格式；auto 时从 Safetensors 自动识别", true),
        entry("precision_mode", 1, "precision", "--precision-mode", "SM75_PRECISION_MODE", "enum", serde_json::json!("fp16_quality"), None, None, enums(&["fp16_quality", "int8_speed", "custom"]), qwen_only(), "权重精度模式（fp16_quality 默认无损 / int8_speed 一键 SM75 提速省显存 / custom 自定义）", true),
        entry("preset", 1, "topology", "--preset", "SM75_PRESET", "enum", serde_json::json!("auto"), None, None, enums(&["auto", "long", "multi", "4xt10-peak", "2xt10", "8xt10-tp8", "8xt10-dp2tp4", "4xt10-dp2tp2", "11g", "24g"]), all_models(), "一键多卡/显存/负载预设（零参数默认等效 4×T10 峰值）", true),
        entry("tp", 1, "topology", "--tp", "SM75_TP", "string", serde_json::json!("auto"), Some(serde_json::json!(1)), Some(serde_json::json!(8)), enums(&["auto", "1", "2", "4", "8"]), all_models(), "张量并行度（auto 按可见 GPU 数向下取 2 的幂动态推导）", true),
        entry("dp", 1, "topology", "--dp", "SM75_DP", "integer", serde_json::json!(1), Some(serde_json::json!(1)), Some(serde_json::json!(16)), None, all_models(), "数据并行副本数（Data Parallelism 独立岛数量）", true),
        entry("ep", 1, "topology", "--ep", "SM75_EP", "integer", serde_json::json!(null), Some(serde_json::json!(1)), Some(serde_json::json!(8)), enums(&["1", "2", "4", "8"]), qwen4_only(), "专家并行度（MoE Expert Parallelism；留空自动取 min(TP, 4)）", true),
        entry("dcp", 1, "topology", "--dcp", "SM75_DCP", "integer", serde_json::json!(null), Some(serde_json::json!(1)), Some(serde_json::json!(4)), enums(&["1", "2", "4"]), qwen_only(), "解码上下文并行度（Decode Context Parallelism，留空按架构与 TP 推导）", true),
        entry("cuda_visible_devices", 1, "topology", "--cuda-visible-devices", "CUDA_VISIBLE_DEVICES", "string", serde_json::json!(null), None, None, None, all_models(), "可见物理 GPU 列表（如 0,1,2,3）", true),
        entry("max_model_len", 1, "capacity", "--max-model-len", "SM75_MAX_MODEL_LEN", "integer", serde_json::json!(-1), Some(serde_json::json!(-1)), Some(serde_json::json!(1_048_576)), None, all_models(), "最大上下文长度（-1 或 auto 按显存自动最大化 KV 池）", true),
        entry("max_num_seqs", 1, "capacity", "--max-num-seqs", "SM75_MAX_NUM_SEQS", "integer", serde_json::json!(4), Some(serde_json::json!(1)), Some(serde_json::json!(64)), None, all_models(), "单岛最大并发活跃序列数", true),
        entry("gpu_memory_utilization", 1, "capacity", "--gpu-memory-utilization", "SM75_GPU_MEMORY_UTILIZATION", "number", serde_json::json!(0.9), Some(serde_json::json!(0.2)), Some(serde_json::json!(0.98)), None, all_models(), "单卡显存占用比例上限（用于权重与 KV 缓存分配）", true),
        entry("spec_method", 1, "speculative", "--spec-method", "SM75_SPEC_METHOD", "enum", serde_json::json!("off"), None, None, enums(&["off", "mtp", "dflash2", "dspark"]), all_models(), "投机解码方法（无损验证）", true),
        entry("draft_model", 1, "speculative", "--draft-model", "DRAFT_MODEL", "string", serde_json::json!(null), None, None, None, all_models(), "DFlash2 / DSpark 外部草稿模型本地目录", true),
        entry("num_speculative_tokens", 1, "speculative", "--num-spec-tokens", "SM75_NUM_SPECULATIVE_TOKENS", "integer", serde_json::json!(null), Some(serde_json::json!(1)), Some(serde_json::json!(16)), None, all_models(), "每步投机生成的草稿 token 数（留空按方法自动选择）", true),
        entry("spec_adaptive", 1, "speculative", "--spec-adaptive", "SM75_SPEC_ADAPTIVE", "boolean", serde_json::json!(DEFAULT_SPEC_ADAPTIVE), None, None, None, all_models(), "是否启用自适应投机草稿宽度调控（默认显式 true）", true),

        // Tier 2: KV cache tiers, Pool3/L2 state, multimodal vision/video, fast model loading
        entry("kv_cache_dtype", 2, "kv_cache", "--kv-cache-dtype", "SM75_KV_CACHE_DTYPE", "enum", serde_json::json!("fp8"), None, None, enums(&["fp16", "fp8", "nvfp4"]), all_models(), "主注意力 KV Cache 精度格式", true),
        entry("enable_prefix_caching", 2, "kv_cache", "--enable-prefix-caching", "SM75_ENABLE_PREFIX_CACHING", "boolean", serde_json::json!(DEFAULT_ENABLE_PREFIX_CACHING), None, None, None, all_models(), "是否启用 GPU/分级前缀缓存复用", true),
        entry("muse_radix_slots", 2, "kv_cache", "--muse-radix-slots", "SM75_MUSE_RADIX_SLOTS", "integer", serde_json::json!(DEFAULT_MUSE_RADIX_SLOTS), Some(serde_json::json!(0)), Some(serde_json::json!(MAX_MUSE_RADIX_SLOTS)), None, vec!["muse_glimmer".to_string()], "Muse-Glimmer 同岛 Radix SWA-2048 快照复用槽位数（0 = 关闭，1..=16 显式启用）", true),
        entry("kv_cpu_offload_gb", 2, "kv_cache", "--kv-cpu-offload-gb", "SM75_KV_CPU_OFFLOAD_GB", "number", serde_json::json!(16.0), Some(serde_json::json!(0.0)), Some(serde_json::json!(512.0)), None, all_models(), "Tier-2 锁页主机内存 KV 卸载配额（GiB，auto 按主机 RAM/DP 动态护航上限 16G）", true),
        entry("ssd_cache_dir", 2, "kv_cache", "--ssd-cache-dir", "SM75_SSD_CACHE_DIR", "string", serde_json::json!(null), None, None, None, all_models(), "Tier-3 V5 O_DIRECT SSD 前缀缓存根目录（留空禁用）", true),
        entry("ssd_cache_max_gb", 2, "kv_cache", "--ssd-cache-max-gb", "SM75_SSD_CACHE_MAX_GB", "integer", serde_json::json!(DEFAULT_SSD_CACHE_MAX_GB), Some(serde_json::json!(1)), Some(serde_json::json!(16384)), None, all_models(), "Tier-3 V5 SSD 前缀缓存磁盘配额上限（GiB）", true),
        entry("ssd_cache_interval_tokens", 2, "kv_cache", "--ssd-cache-interval-tokens", "SM75_SSD_CACHE_INTERVAL_TOKENS", "integer", serde_json::json!(DEFAULT_SSD_CACHE_INTERVAL_TOKENS), Some(serde_json::json!(1024)), Some(serde_json::json!(1_048_576)), None, all_models(), "Tier-3 V5 SSD 检查点落盘间隔（tokens）", true),
        entry("pool3_max_slots", 2, "kv_cache", "--pool3-max-slots", "SM75_POOL3_MAX_SLOTS", "integer", serde_json::json!(null), Some(serde_json::json!(0)), Some(serde_json::json!(64)), None, qwen_only(), "Pool 3 GPU 递归状态检查点槽位上限（0..=64，留空自动推导）", true),
        entry("pool3_host_spill_slots", 2, "kv_cache", "--pool3-host-spill-slots", "SM75_POOL3_HOST_SPILL_SLOTS", "integer", serde_json::json!(null), Some(serde_json::json!(0)), Some(serde_json::json!(1024)), None, qwen_only(), "Pool 3 主机溢出槽位上限（留空按主机内存与 DP 自动缩放）", true),
        entry("enable_premix_l2", 2, "kv_cache", "--enable-premix-l2", "SM75_ENABLE_PREMIX_L2", "boolean", serde_json::json!(DEFAULT_ENABLE_PREMIX_L2), None, None, None, qwen_only(), "是否启用 Premix L2 锁页状态分级缓存", true),
        entry("l2_state_max_slots", 2, "kv_cache", "--l2-state-max-slots", "SM75_L2_STATE_MAX_SLOTS", "integer", serde_json::json!(null), Some(serde_json::json!(1)), Some(serde_json::json!(4096)), None, qwen_only(), "Premix L2 锁页状态池最大槽位数（留空按安全主机内存自动推导）", true),
        entry("vision_mode", 2, "multimodal", "--vision-mode", "SM75_VISION", "enum", serde_json::json!("ephemeral"), None, None, enums(&["ephemeral", "resident", "off"]), all_models(), "视觉编码器 ViT 显存驻留模式（ephemeral 空闲 0 GiB 显存）", true),
        entry("max_images_per_prompt", 2, "multimodal", "--max-images-per-prompt", "SM75_MAX_IMAGES_PER_PROMPT", "integer", serde_json::json!(DEFAULT_MAX_IMAGES_PER_PROMPT), Some(serde_json::json!(1)), Some(serde_json::json!(MAX_CONFIG_IMAGES_PER_PROMPT)), None, all_models(), "单条多模态请求允许的最大图片数量", true),
        entry("max_videos_per_prompt", 2, "multimodal", "--max-videos-per-prompt", "SM75_MAX_VIDEOS_PER_PROMPT", "integer", serde_json::json!(DEFAULT_MAX_VIDEOS_PER_PROMPT), Some(serde_json::json!(0)), Some(serde_json::json!(MAX_CONFIG_VIDEOS_PER_PROMPT)), None, all_models(), "单条多模态请求允许的最大视频数量（0 禁用视频）", true),
        entry("video_fps", 2, "multimodal", "--video-fps", "SM75_VIDEO_FPS", "number", serde_json::json!(clean_f32_to_f64(DEFAULT_VIDEO_FPS)), Some(serde_json::json!(0.25)), Some(serde_json::json!(60.0)), None, all_models(), "视频抽帧目标帧率（FPS）", true),
        entry("video_max_frames", 2, "multimodal", "--video-max-frames", "SM75_VIDEO_MAX_FRAMES", "integer", serde_json::json!(DEFAULT_VIDEO_MAX_FRAMES), Some(serde_json::json!(1)), Some(serde_json::json!(MAX_CONFIG_VIDEO_FRAMES)), None, all_models(), "单个视频最大采样帧数上限", true),
        entry("image_embed_cache_mb", 2, "multimodal", "--image-embed-cache-mb", "SM75_IMAGE_EMBED_CACHE_MB", "integer", serde_json::json!(DEFAULT_IMAGE_EMBED_CACHE_MB), Some(serde_json::json!(0)), Some(serde_json::json!(32768)), None, all_models(), "多模态图像特征向量缓存预算（MiB，0 禁用）", true),
        entry("image_decode_concurrency", 2, "multimodal", "--image-decode-concurrency", "SM75_IMAGE_DECODE_CONCURRENCY", "integer", serde_json::json!(DEFAULT_IMAGE_DECODE_CONCURRENCY), Some(serde_json::json!(1)), Some(serde_json::json!(64)), None, all_models(), "并发图像解码工作线程上限", true),
        entry("image_allowed_hosts", 2, "multimodal", "--image-allowed-hosts", "SM75_IMAGE_ALLOWED_HOSTS", "string", serde_json::json!(null), None, None, None, all_models(), "远程图片 URL 拉取白名单主机（逗号分隔）", true),
        entry("pack_cache_mode", 2, "loader", "--pack-cache-mode", "SM75_PACK_CACHE", "enum", serde_json::json!("auto"), None, None, enums(&["auto", "off", "readonly", "rebuild"]), all_models(), ".sm75pack v2 预重排权重缓存模式", true),
        entry("pack_cache_dir", 2, "loader", "--pack-cache-dir", "SM75_PACK_CACHE_DIR", "string", serde_json::json!(null), None, None, None, all_models(), ".sm75pack 权重缓存目录覆盖路径（默认模型目录下 .sm75pack_cache）", true),
        entry("pack_cache_max_gb", 2, "loader", "--pack-cache-max-gb", "SM75_PACK_CACHE_MAX_GB", "integer", serde_json::json!(DEFAULT_PACK_CACHE_MAX_GB), Some(serde_json::json!(0)), Some(serde_json::json!(16384)), None, all_models(), ".sm75pack 缓存容量上限（GiB；0 = 不限制，>0 时按最久未用指纹组自动淘汰并保护当前模型）", true),
        entry("pack_read_threads", 2, "loader", "--pack-read-threads", "SM75_PACK_READ_THREADS", "integer", serde_json::json!(null), Some(serde_json::json!(1)), Some(serde_json::json!(32)), None, all_models(), ".sm75pack 并行 pread 线程数（留空自动取 min(CPU, 8)）", true),
        entry("pack_async_commit", 2, "loader", "--pack-async-commit", "SM75_PACK_ASYNC_COMMIT", "boolean", serde_json::json!(DEFAULT_PACK_ASYNC_COMMIT), None, None, None, all_models(), "冷加载生成 .sm75pack 时是否后台异步落盘提交（不阻塞 /health 就绪）", true),
        entry("load_prefetch_budget_gb", 2, "loader", "--load-prefetch-budget-gb", "SM75_LOAD_PREFETCH_BUDGET_GB", "number", serde_json::json!(clean_f32_to_f64(DEFAULT_LOAD_PREFETCH_BUDGET_GB)), Some(serde_json::json!(0.0)), Some(serde_json::json!(64.0)), None, all_models(), "冷加载跨层原始字节后台预取的内存预算上限（GiB，0 禁用预取）", true),
        entry("ple_ram_mode", 2, "loader", "--ple-ram-mode", "SM75_PLE_RAM_MODE", "enum", serde_json::json!("auto"), None, None, enums(&["auto", "ram", "mmap"]), qwen4_only(), "Qwen4 PLE/Engram 词表主机内存驻留策略（ram 消除 NVMe 缺页）", true),
        entry("host_malloc_trim_secs", 2, "loader", "--host-malloc-trim-secs", "SM75_HOST_MALLOC_TRIM_SECS", "integer", serde_json::json!(DEFAULT_HOST_MALLOC_TRIM_SECS), Some(serde_json::json!(0)), Some(serde_json::json!(86400)), None, all_models(), "周期性调用 glibc malloc_trim(0) 释放主机堆碎片的间隔秒数（0 仅启动后执行一次）", true),
        entry("aot_lib_path", 2, "loader", "--aot-lib-path", "SM75_AOT_LIB_PATH", "string", serde_json::json!(null), None, None, None, all_models(), "自定义 libvllm_sm75_aot.so 动态库路径覆盖", true),
        entry("humming_lib_path", 2, "loader", "--humming-lib-path", "SM75_HUMMING_LIB_PATH", "string", serde_json::json!(null), None, None, None, all_models(), "自定义 libhumming_sm75_aot.so 动态库路径覆盖", true),

        // Tier 3: Precision, prefill, kernel tuning, scheduler coalescing, collectives & server
        entry("dense_quant", 3, "precision", "--dense-quant", "SM75_DENSE_QUANT", "enum", serde_json::json!("fp16"), None, None, enums(&["fp16", "int8-group128", "w8a16"]), qwen_only(), "稠密线性投影量化模式（默认 fp16 无损，可选 int8-group128 / w8a16）", true),
        entry("lm_head_quant", 3, "precision", "--lm-head-quant", "SM75_LM_HEAD_QUANT", "enum", serde_json::json!("fp16"), None, None, enums(&["fp16", "w8a16", "int8-group128"]), qwen_only(), "输出头 lm_head 量化模式（默认 fp16 无损，可选 w8a16 / int8-group128）", true),
        entry("prefill_ar_dtype", 3, "precision", "--prefill-ar-dtype", "SM75_PREFILL_AR_DTYPE", "enum", serde_json::json!("fp16"), None, None, enums(&["fp16", "int8"]), qwen_only(), "Prefill AllReduce 线缆传输精度（默认 fp16 严格无损；极速 INT8 自动启用 int8-g128 减半 PCIe 流量）", true),
        entry("qsa_indexer_dtype", 3, "precision", "--qsa-indexer-dtype", "SM75_QSA_INDEXER_DTYPE", "enum", serde_json::json!("fp16"), None, None, enums(&["fp16", "int8"]), qwen4_only(), "Qwen4 QSA10 Indexer Pool-2 缓存精度（默认 fp16 256B/块；极速 INT8 启用 132B 页内 SoA + 130-TOPS IMMA）", true),
        entry("moe_prefill_accum", 3, "precision", "--moe-prefill-accum", "SM75_MOE_PREFILL_ACCUM", "enum", serde_json::json!("auto"), None, None, enums(&["auto", "fp32", "fp16_prescaled"]), qwen4_only(), "Qwen4 MoE Prefill 内部累加精度（auto 在 FP8 极速 INT8 下自动启用 fp16_prescaled 2× HMMA，NVFP4 与质量模式保持精确 fp32）", true),
        entry("int8_sqnr_min_db", 3, "precision", "--int8-sqnr-min-db", "SM75_INT8_SQNR_MIN_DB", "number", serde_json::json!(clean_f32_to_f64(DEFAULT_INT8_SQNR_MIN_DB)), Some(serde_json::json!(0.0)), Some(serde_json::json!(120.0)), None, qwen_only(), "INT8 Group128 量化最小信噪比门限（dB），低于阈值自动回退 FP16", true),
        entry("moe_top_k", 3, "precision", "--moe-top-k", "SM75_MOE_TOP_K", "integer", serde_json::json!(null), Some(serde_json::json!(1)), Some(serde_json::json!(32)), None, qwen4_only(), "MoE 每 token 激活专家数（Qwen4 训练值 8，修改时自动联动 Watch Your Norms）", true),
        entry("prefill_chunk_12k", 3, "prefill", "--prefill-chunk-12k", "SM75_PREFILL_CHUNK_12K", "enum", serde_json::json!("auto"), None, None, enums(&["auto", "on", "off"]), qwen_only(), "12K 大分块 Prefill 模式（Muse-Glimmer 始终锁定 2048）", true),
        entry("max_num_batched_tokens", 3, "prefill", "--max-num-batched-tokens", "SM75_MAX_NUM_BATCHED_TOKENS", "integer", serde_json::json!(null), Some(serde_json::json!(128)), Some(serde_json::json!(32768)), None, all_models(), "单次 Chunked Prefill 批处理最大 token 数（留空按架构与显存自动解析）", true),
        entry("long_prefill_token_threshold", 3, "prefill", "--long-prefill-token-threshold", "SM75_LONG_PREFILL_TOKEN_THRESHOLD", "integer", serde_json::json!(1920), Some(serde_json::json!(128)), Some(serde_json::json!(65536)), None, all_models(), "长 Prefill 混合调度 token 门限", true),
        entry("prefill_ws_mb", 3, "prefill", "--prefill-ws-mb", "SM75_PREFILL_WS_MB", "string", serde_json::json!("auto"), Some(serde_json::json!(128)), Some(serde_json::json!(4096)), None, all_models(), "Prefill StaticArena 工作区显存大小（auto 或 MiB 整数）", true),
        entry("dual_fp16_cache", 3, "prefill", "--dual-fp16-cache", "SM75_DUAL_FP16_CACHE", "enum", serde_json::json!("auto"), None, None, enums(&["auto", "on", "off"]), qwen4_only(), "Prefill 双份 FP16 常驻权重缓存策略（加速 Prefill 且 100% 无损）", true),
        entry("fp8_half_ring", 3, "prefill", "--fp8-half-ring", "SM75_FP8_HALF_RING", "enum", serde_json::json!("auto"), None, None, enums(&["auto", "on", "off"]), all_models(), "FP8 稠密权重半精度环形缓存（启用原生 FP8 稠密权重时自动激活 4 槽 LRU FP8→FP16，关闭零显存）", true),
        entry("prefill_pingpong", 3, "prefill", "--prefill-pingpong", "SM75_PREFILL_PINGPONG", "enum", serde_json::json!("auto"), None, None, enums(&["auto", "on", "off"]), all_models(), "2-MB Prefill Ping-Pong 通信与计算重叠（TP>1 自动开启，TP=1 自动关闭）", true),
        entry("skinny_moe_nvfp4", 3, "prefill", "--skinny-moe-nvfp4", "SM75_SKINNY_MOE_NVFP4", "enum", serde_json::json!("auto"), None, None, enums(&["auto", "on", "off"]), qwen4_only(), "Skinny MoE NVFP4 VEC4 双布局加速（24G/TP8 显存充裕时自动开启）", true),
        entry("qsa_bq2_min_vis", 3, "prefill", "--qsa-bq2-min-vis", "SM75_QSA_BQ2_MIN_VIS", "string", serde_json::json!("auto"), Some(serde_json::json!(0)), Some(serde_json::json!(1_048_576)), None, qwen4_only(), "QSA 自适应 Bq=2 最小可见长度（auto/0 为关闭，保持最优 Bq=4）", true),
        entry("moe_nvfp4_2cta", 3, "prefill", "--moe-nvfp4-2cta", "SM75_MOE_NVFP4_2CTA_FP32", "enum", serde_json::json!("auto"), None, None, enums(&["auto", "on", "off"]), qwen4_only(), "NVFP4 MoE 2-CTA FP32 融合 Prefill 核策略", true),
        entry("idle_coalesce_ms", 3, "scheduler", "--idle-coalesce-ms", "SM75_IDLE_COALESCE_MS", "integer", serde_json::json!(null), Some(serde_json::json!(0)), Some(serde_json::json!(500)), None, all_models(), "空闲突发请求合并窗口毫秒数（max_num_seqs<=1 自动 0ms，否则 10ms）", true),
        entry("packed_prefill_wait_ms", 3, "scheduler", "--packed-prefill-wait-ms", "SM75_PACKED_PREFILL_WAIT_MS", "integer", serde_json::json!(DEFAULT_PACKED_PREFILL_WAIT_MS), Some(serde_json::json!(0)), Some(serde_json::json!(2000)), None, all_models(), "并发打包 Prefill 攒批等待上限毫秒数（0 禁用）", true),
        entry("packed_prefill_min_decode", 3, "scheduler", "--packed-prefill-min-decode", "SM75_PACKED_PREFILL_MIN_DECODE", "integer", serde_json::json!(DEFAULT_PACKED_PREFILL_MIN_DECODE), Some(serde_json::json!(1)), Some(serde_json::json!(64)), None, all_models(), "触发打包 Prefill 攒批的最小活跃 Decode 数", true),
        entry("packed_prefill_max_batch", 3, "scheduler", "--packed-prefill-max-batch", "SM75_PACKED_PREFILL_MAX_BATCH", "integer", serde_json::json!(DEFAULT_PACKED_PREFILL_MAX_BATCH), Some(serde_json::json!(1)), Some(serde_json::json!(32)), None, all_models(), "单次打包 Prefill 最多合并的请求数", true),
        entry("packed_prefill_max_tokens", 3, "scheduler", "--packed-prefill-max-tokens", "SM75_PACKED_PREFILL_MAX_TOKENS", "integer", serde_json::json!(DEFAULT_PACKED_PREFILL_MAX_TOKENS), Some(serde_json::json!(256)), Some(serde_json::json!(65536)), None, all_models(), "单次打包 Prefill 最大合并 token 数", true),
        entry("packed_prefill_min_len", 3, "scheduler", "--packed-prefill-min-len", "SM75_PACKED_PREFILL_MIN_LEN", "integer", serde_json::json!(DEFAULT_PACKED_PREFILL_MIN_LEN), Some(serde_json::json!(1)), Some(serde_json::json!(16384)), None, all_models(), "参与打包 Prefill 攒批的最小提示词长度", true),
        entry("dp_max_queued_token_imbalance", 3, "scheduler", "--dp-max-queued-token-imbalance", "SM75_DP_MAX_QUEUED_TOKEN_IMBALANCE", "integer", serde_json::json!(DEFAULT_DP_MAX_QUEUED_TOKEN_IMBALANCE), Some(serde_json::json!(0)), Some(serde_json::json!(1_048_576)), None, all_models(), "DP 多岛路由排队 token 不均衡熔断阈值（0 禁用）", true),
        entry("disable_cuda_graph", 3, "runtime", "--disable-cuda-graph", "SM75_DISABLE_CUDA_GRAPH", "boolean", serde_json::json!(DEFAULT_DISABLE_CUDA_GRAPH), None, None, None, all_models(), "禁用 Decode/DFlash2/MTP 全部 CUDA Graph 捕获与回放", true),
        entry("cuda_graph_capture_sizes", 3, "runtime", "--cuda-graph-capture-sizes", "SM75_CUDA_GRAPH_CAPTURE_SIZES", "string", serde_json::json!(null), None, None, None, all_models(), "自定义 CUDA Graph 预捕获批大小列表（逗号分隔；留空按 2 的幂次自动生成）", true),
        entry("profile_layers", 3, "runtime", "--profile-layers", "SM75_PROFILE_LAYERS", "boolean", serde_json::json!(false), None, None, None, all_models(), "启用 CUDA Event 逐层微秒级性能剖析", true),
        entry("p2p_dma_mode", 3, "collectives", "--p2p-dma-mode", "SM75_ENABLE_P2P_DMA", "enum", serde_json::json!("auto"), None, None, enums(&["auto", "on", "off", "pinned", "direct"]), all_models(), "无损 FP16 Prefill P2P/DMA 集合通信模式", true),
        entry("prefill_ar_route", 3, "collectives", "--prefill-ar-route", "SM75_PREFILL_AR_ROUTE", "enum", serde_json::json!("auto"), None, None, enums(&["auto", "direct_p2p", "hier_p2p", "host_pinned_async", "host_pinned_pipelined", "nccl"]), all_models(), "无损 FP16 Prefill AllReduce 路由策略（严禁任何有损压缩）", true),
        entry("prefill_hc_sp", 3, "collectives", "--prefill-hc-sp", "SM75_PREFILL_HC_SP", "enum", serde_json::json!("auto"), None, None, enums(&["auto", "on", "off"]), qwen4_only(), "Qwen4 Prefill Hyper-Connection SP4 通信策略", true),
        entry("pix_group_size", 3, "collectives", "--pix-group-size", "SM75_PIX_GROUP_SIZE", "integer", serde_json::json!(null), Some(serde_json::json!(1)), Some(serde_json::json!(8)), None, all_models(), "PCIe 同域 PIX 组大小覆盖（留空由拓扑自动探测）", true),
        entry("request_timeout_secs", 3, "server", "--request-timeout-secs", "SM75_REQUEST_TIMEOUT_SECS", "integer", serde_json::json!(DEFAULT_REQUEST_TIMEOUT_SECS), Some(serde_json::json!(0)), Some(serde_json::json!(86400)), None, all_models(), "单请求超时秒数（0 表示不限时长以支持 1M 长文本 Prefill）", true),
        entry("max_body_bytes", 3, "server", "--max-body-bytes", "SM75_MAX_BODY_BYTES", "integer", serde_json::json!(DEFAULT_MAX_BODY_BYTES), Some(serde_json::json!(MIN_MAX_BODY_BYTES)), Some(serde_json::json!(2_147_483_648u64)), None, all_models(), "HTTP 请求体最大字节数（默认 256 MiB，支持多图/视频请求）", true),
        entry("worker_spin_us", 3, "runtime", "--worker-spin-us", "SM75_WORKER_SPIN_US", "integer", serde_json::json!(DEFAULT_WORKER_SPIN_US), Some(serde_json::json!(0)), Some(serde_json::json!(10_000)), None, all_models(), "GPU 工作线程休眠前短自旋微秒数（默认 50 us，保障 P8 空闲降频）", true),
        entry("toolcall_forward_unknown", 3, "server", "--toolcall-forward-unknown", "SM75_TOOLCALL_FORWARD_UNKNOWN", "boolean", serde_json::json!(DEFAULT_TOOLCALL_FORWARD_UNKNOWN), None, None, None, all_models(), "是否透传未声明名称的工具调用", true),
        entry("toolcall_compat_mode", 3, "server", "--toolcall-compat-mode", "SM75_TOOLCALL_COMPAT_MODE", "boolean", serde_json::json!(DEFAULT_TOOLCALL_COMPAT_MODE), None, None, None, all_models(), "是否启用工具调用多方言兼容解析", true),
        entry("pstate_state_path", 3, "runtime", "--pstate-state-path", "SM75_PSTATE_STATE_PATH", "string", serde_json::json!(null), None, None, None, all_models(), "P-State 电源管理状态文件路径覆盖", true),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_standard_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn golden_4xt10_non_switch_default_auto_matches_exact_v021_peak() {
        let hw = HardwareTopologyProfile::for_synthetic(4, 16.0, 56, false, 64.0);
        let cfg = RtTuningConfig::default();
        let eff = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg,
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );

        assert_eq!(eff.tp, 4);
        assert_eq!(eff.ep, 4);
        assert_eq!(eff.dcp, 2);
        assert_eq!(eff.dp, 1);
        assert_eq!(eff.kv_cache_dtype, KvCacheDType::Fp8);
        assert!((eff.kv_cpu_offload_gb - 16.0).abs() < 1e-5);
        assert_eq!(eff.precision_mode, PrecisionMode::Fp16Quality);
        assert_eq!(eff.dense_quant, DenseQuantMode::Fp16);
        assert_eq!(eff.lm_head_quant, LmHeadQuantMode::Fp16);
        assert!(!eff.hc_prefill_imma);
        assert!(!eff.int8_cublaslt_prefill);
        assert!(!eff.decode_w8a8);
        assert_eq!(eff.prefill_chunk_tokens, 12_288);
        assert_eq!(eff.prefill_ws_mb, 800);
        assert_eq!(eff.cublaslt_int8_scratch_mb, 96);
        assert_eq!(eff.dual_fp16_cache_policy, AutoBool::Auto);
        assert_eq!(eff.dual_fp16_cache, DualFp16ResolvedMode::Off);
        assert!(eff.dual_fp16_full_min_mib >= 7680);
        assert_eq!(eff.dual_fp16_shared_min_mib, 4096);
        assert!(!eff.skinny_moe_nvfp4);
        assert_eq!(eff.prefill_ar_route, PrefillArRouteMode::HostPinnedPipelined);
        assert!(!eff.prefill_ar_run_switch_probe);
        assert!(!eff.prefill_hc_sp);
        assert!(eff.prefill_pingpong);
        assert_eq!(eff.pool3_max_slots, 16);
        assert_eq!(eff.pool3_host_spill_slots, 64);
        assert_eq!(eff.cuda_graph_capture_sizes, vec![1, 2, 4]);
        assert_eq!(eff.max_auto_decode_graph_ctx, 1_048_576);
        assert_eq!(eff.muse_split_kv_waves, 28);
        assert_eq!(eff.vision_mode, VisionMode::Ephemeral);
        assert!(!eff.ssd_enabled);
        assert!(eff.spec_adaptive);
        assert_eq!(eff.qsa_bq2_min_vis, 0);
        assert_eq!(eff.idle_coalesce_ms, 10);
        assert!(eff.active_debug_overrides.is_empty());
        assert_eq!(eff.config_fingerprint.len(), 16);
    }

    #[test]
    fn golden_4xt10_switch_full_mesh_enables_hc_sp_and_switch_probe() {
        let hw = HardwareTopologyProfile::for_synthetic(4, 16.0, 56, true, 64.0);
        let cfg = RtTuningConfig::default();
        let eff = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg,
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert!(eff.prefill_hc_sp);
        assert_eq!(eff.prefill_ar_route, PrefillArRouteMode::Auto);
        assert!(eff.prefill_ar_run_switch_probe);
    }

    #[test]
    fn golden_multi_tp_and_vram_scaling_matrix() {
        // 1. TP=1 single card: pingpong=false, prefill_ar_route=none, p2p=off, ep=1, dcp=1.
        let hw1 = HardwareTopologyProfile::for_synthetic(1, 24.0, 72, false, 64.0);
        let eff1 = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &RtTuningConfig::default(),
            &hw1,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff1.tp, 1);
        assert_eq!(eff1.ep, 1);
        assert_eq!(eff1.dcp, 1);
        assert!(!eff1.prefill_pingpong);
        assert_eq!(eff1.prefill_ar_route, PrefillArRouteMode::None);
        assert_eq!(eff1.p2p_dma_mode, P2pDmaModePolicy::Off);
        assert!(!eff1.prefill_hc_sp);
        assert_eq!(eff1.muse_split_kv_waves, 36);

        // 2. TP=2 16G T10: default FP16/FP16 yields ~1.55 GiB KV (<2 GiB guardrail -> chunk=2048),
        //    ep=2, dcp=1, skinny=false, dual_fp16=off; opt-in int8-group128 + w8a16 restores 5120.
        let hw2_16 = HardwareTopologyProfile::for_synthetic(2, 16.0, 56, false, 64.0);
        let eff2_16 = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &RtTuningConfig::default(),
            &hw2_16,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff2_16.tp, 2);
        assert_eq!(eff2_16.ep, 2);
        assert_eq!(eff2_16.dcp, 1);
        assert_eq!(eff2_16.prefill_chunk_tokens, 2_048);
        assert!(!eff2_16.skinny_moe_nvfp4);
        assert_eq!(eff2_16.dual_fp16_cache, DualFp16ResolvedMode::Off);
        assert!(eff2_16.prefill_pingpong);

        let mut cfg2_16_int8 = RtTuningConfig::default();
        cfg2_16_int8.precision_mode = PrecisionMode::Int8Speed;
        cfg2_16_int8.dense_quant = DenseQuantMode::Int8Group128;
        cfg2_16_int8.lm_head_quant = LmHeadQuantMode::W8A16;
        cfg2_16_int8.prefill_ar_dtype = PrefillArDType::Int8;
        cfg2_16_int8.qsa_indexer_dtype = QsaIndexerDType::Int8;
        let eff2_16_int8 = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg2_16_int8,
            &hw2_16,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff2_16_int8.precision_mode, PrecisionMode::Int8Speed);
        assert_eq!(eff2_16_int8.prefill_chunk_tokens, 5_120);
        let min_int8_cli = eff2_16_int8.to_cli_args(CliEmitMode::Minimal);
        assert!(min_int8_cli
            .windows(2)
            .any(|w| w[0] == "--precision-mode" && w[1] == "int8_speed"));
        assert!(!min_int8_cli.iter().any(|t| t == "--dense-quant"));
        assert!(!min_int8_cli.iter().any(|t| t == "--lm-head-quant"));
        let min_fp16_cli = eff2_16.to_cli_args(CliEmitMode::Minimal);
        assert!(!min_fp16_cli.iter().any(|t| t == "--precision-mode"));
        assert!(!min_fp16_cli.iter().any(|t| t == "--dense-quant"));
        assert!(!min_fp16_cli.iter().any(|t| t == "--lm-head-quant"));

        // 3. TP=2 24G Titan (72 SM): chunk=8192, muse_waves=36, dual_fp16=off under native FP16.
        let hw2_24 = HardwareTopologyProfile::for_synthetic(2, 24.0, 72, false, 64.0);
        let eff2_24 = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &RtTuningConfig::default(),
            &hw2_24,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff2_24.tp, 2);
        assert_eq!(eff2_24.prefill_chunk_tokens, 8_192);
        assert_eq!(eff2_24.muse_split_kv_waves, 36);
        assert_eq!(eff2_24.dual_fp16_cache, DualFp16ResolvedMode::Off);

        // 4. TP=8 16G T10: skinny_moe=true, ep=4, dcp=4, chunk=12288.
        let hw8 = HardwareTopologyProfile::for_synthetic(8, 16.0, 56, false, 128.0);
        let eff8 = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &RtTuningConfig::default(),
            &hw8,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff8.tp, 8);
        assert_eq!(eff8.ep, 4);
        assert_eq!(eff8.dcp, 4);
        assert!(eff8.skinny_moe_nvfp4);
        assert_eq!(eff8.prefill_chunk_tokens, 12_288);

        // 5. 8-GPU multi -> DP=2xTP=4; 3-GPU -> floor_pow2=2.
        let rec8_multi = recommended_for_hardware(&hw8, "qwen4", true);
        assert_eq!(rec8_multi.tp, Some(4));
        assert_eq!(rec8_multi.dp, Some(2));
        assert_eq!(rec8_multi.ep, Some(4));
        assert_eq!(rec8_multi.dcp, Some(2));
        assert_eq!(
            rec8_multi.cuda_visible_devices.as_deref(),
            Some("0,1,2,3,4,5,6,7")
        );

        let hw3 = HardwareTopologyProfile::for_synthetic(3, 16.0, 56, false, 64.0);
        let rec3 = recommended_for_hardware(&hw3, "qwen4", false);
        assert_eq!(rec3.tp, Some(2));
        assert_eq!(rec3.dp, Some(1));
        assert_eq!(rec3.cuda_visible_devices.as_deref(), Some("0,1"));
        let eff3 = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &RtTuningConfig::default(),
            &hw3,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff3.tp, 2);

        // 6. 11G 2080Ti (68 SM): tight KV budget shrinks chunk to 2048 & disables dual/skinny.
        let hw_11g = HardwareTopologyProfile::for_synthetic(2, 11.0, 68, false, 64.0);
        let mut cfg_11g = RtTuningConfig::default();
        NamedPreset::Vram11g.apply_to(&mut cfg_11g, &hw_11g);
        let eff_11g = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg_11g,
            &hw_11g,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff_11g.prefill_chunk_tokens, 2_048);
        assert_eq!(eff_11g.dual_fp16_cache, DualFp16ResolvedMode::Off);
        assert!(!eff_11g.skinny_moe_nvfp4);
        assert_eq!(eff_11g.muse_split_kv_waves, 34);
        assert!(eff_11g.prefill_ws_mb <= 512);

        // 7. DP=2 CPU offload RAM cap on 64G RAM protects against host OOM (< 16 GiB).
        let hw8_64g = HardwareTopologyProfile::for_synthetic(8, 16.0, 56, false, 64.0);
        let mut cfg_dp2 = RtTuningConfig::default();
        NamedPreset::EightXT10Dp2Tp4.apply_to(&mut cfg_dp2, &hw8_64g);
        let eff_dp2 = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg_dp2,
            &hw8_64g,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff_dp2.dp, 2);
        assert_eq!(eff_dp2.tp, 4);
        assert!(eff_dp2.kv_cpu_offload_gb < 16.0);
        assert!(eff_dp2.kv_cpu_offload_gb >= 8.0);
        assert!(eff_dp2.pool3_host_spill_slots < 64);

        // 8. Explicit prefill_ar_route=nccl disables P2P DMA cleanly.
        let mut cfg_nccl = RtTuningConfig::default();
        cfg_nccl.prefill_ar_route = PrefillArRouteMode::Nccl;
        let eff_nccl = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg_nccl,
            &HardwareTopologyProfile::reference_4xt10(),
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff_nccl.prefill_ar_route, PrefillArRouteMode::Nccl);
        assert_eq!(eff_nccl.p2p_dma_mode, P2pDmaModePolicy::Off);
    }

    #[test]
    fn to_cli_args_zero_sm75_env_serde_roundtrip_and_debug_override_detection() {
        let hw = HardwareTopologyProfile::reference_4xt10();
        let mut cfg = RtTuningConfig::default();
        cfg.model_path = "/models/Qwen4-35B-A3B-NVFP4".to_string();
        cfg.served_model_name = "Qwen4-35B-A3B-NVFP4".to_string();
        cfg.max_num_seqs = 8;

        // Round-trip serde & alias checks ("1"/"0" dual_fp16_cache, "eager" -> resident).
        let json_str = serde_json::to_string(&cfg).unwrap();
        let back: RtTuningConfig = serde_json::from_str(&json_str).unwrap();
        assert_eq!(back, cfg);

        let alias_json = r#"{"dual_fp16_cache":"1","vision_mode":"eager","prefill_ar_route":"nccl"}"#;
        let alias_cfg: RtTuningConfig = serde_json::from_str(alias_json).unwrap();
        assert_eq!(alias_cfg.dual_fp16_cache, AutoBool::On);
        assert_eq!(alias_cfg.vision_mode, VisionMode::Resident);
        assert_eq!(alias_cfg.prefill_ar_route, PrefillArRouteMode::Nccl);
        assert!(alias_cfg.spec_adaptive);

        let debug_overrides = scan_debug_env_overrides_from_iter([
            ("SM75_QSA_UNION_VERIFY", "1"),
            ("SM75_TP", "4"),
            ("SM75_EXPERIMENTAL_X", "42"),
            ("RUST_LOG", "info"),
        ]);
        assert_eq!(debug_overrides.len(), 2);
        assert_eq!(debug_overrides[0].env_var, "SM75_EXPERIMENTAL_X");
        assert_eq!(debug_overrides[1].env_var, "SM75_QSA_UNION_VERIFY");

        let eff = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg,
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            debug_overrides,
        );
        assert_eq!(eff.cuda_graph_capture_sizes, vec![1, 2, 4, 8]);
        assert_eq!(eff.active_debug_overrides.len(), 2);

        for mode in [CliEmitMode::Minimal, CliEmitMode::Explicit] {
            let cli_args = eff.to_cli_args(mode);
            assert!(!cli_args.is_empty());
            for tok in &cli_args {
                assert!(
                    !tok.contains("SM75_"),
                    "to_cli_args({mode:?}) must emit ZERO SM75_* env vars, found: {tok}"
                );
            }
            let cmd = eff.format_reproducible_cli("sm75-rt", mode);
            assert!(!cmd.contains("SM75_"));
        }

        // All 10 named presets parse cleanly and have non-empty descriptions.
        for &preset in NamedPreset::ALL {
            assert_eq!(NamedPreset::from_str(preset.as_str()).unwrap(), preset);
            assert!(!preset.description_zh().is_empty());
        }

        // Canonical descriptors contain zero lossy AR flags and include nccl + promoted knobs.
        let desc = canonical_tuning_descriptors();
        assert!(desc.len() >= 70);
        assert!(desc.iter().any(|p| p.key == "prefill_pingpong"));
        assert!(desc.iter().any(|p| p.key == "skinny_moe_nvfp4"));
        assert!(desc.iter().any(|p| p.key == "cuda_graph_capture_sizes"));
        let ar = desc.iter().find(|p| p.key == "prefill_ar_route").unwrap();
        let ar_opts = ar.enum_values.as_ref().unwrap();
        assert!(ar_opts.contains(&"nccl".to_string()));
        assert!(ar_opts.contains(&"host_pinned_pipelined".to_string()));
        for p in &desc {
            assert!(!p.key.contains("lossy"));
            assert!(!p.env_var.contains("LOSSY"));
        }
    }

    #[test]
    fn recommended_for_hardware_respects_11g_concurrency_cap() {
        let hw1_11g = HardwareTopologyProfile::for_synthetic(1, 11.0, 68, false, 64.0);
        let rec1_multi = recommended_for_hardware(&hw1_11g, "qwen4", true);
        let rec1_single = recommended_for_hardware(&hw1_11g, "qwen4", false);
        assert_eq!(rec1_multi.max_num_seqs, 2);
        assert_eq!(rec1_single.max_num_seqs, 2);
        assert_eq!(rec1_multi.preset.as_deref(), Some("11g"));

        let hw2_11g = HardwareTopologyProfile::for_synthetic(2, 11.0, 68, false, 64.0);
        let rec2_multi = recommended_for_hardware(&hw2_11g, "qwen4", true);
        let rec2_single = recommended_for_hardware(&hw2_11g, "qwen4", false);
        assert_eq!(rec2_multi.tp, Some(2));
        assert_eq!(rec2_multi.max_num_seqs, 2);
        assert_eq!(rec2_single.max_num_seqs, 2);

        let hw4_11g = HardwareTopologyProfile::for_synthetic(4, 11.0, 68, false, 64.0);
        let rec4_multi = recommended_for_hardware(&hw4_11g, "qwen4", true);
        let rec4_single = recommended_for_hardware(&hw4_11g, "qwen4", false);
        assert_eq!(rec4_multi.tp, Some(4));
        assert_eq!(rec4_multi.max_num_seqs, 4);
        assert_eq!(rec4_single.max_num_seqs, 4);

        let hw8_11g = HardwareTopologyProfile::for_synthetic(8, 11.0, 68, false, 128.0);
        let rec8_multi = recommended_for_hardware(&hw8_11g, "qwen4", true);
        assert_eq!(rec8_multi.tp, Some(4));
        assert_eq!(rec8_multi.dp, Some(2));
        assert_eq!(rec8_multi.max_num_seqs, 4);

        // 16 GiB non-11G hosts retain full multi-user concurrency.
        let hw4_16g = HardwareTopologyProfile::reference_4xt10();
        let rec4_16g_multi = recommended_for_hardware(&hw4_16g, "qwen4", true);
        assert_eq!(rec4_16g_multi.max_num_seqs, 8);
    }

    #[test]
    fn minimal_cli_emits_explicit_or_switch_host_pinned_pipelined() {
        let has_flag_pair = |args: &[String], flag: &str, val: &str| {
            args.windows(2).any(|w| w[0] == flag && w[1] == val)
        };

        // 1. Non-switch host with default Auto omits --prefill-ar-route in Minimal CLI.
        let hw_no_sw = HardwareTopologyProfile::reference_4xt10();
        let eff_auto_no_sw = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &RtTuningConfig::default(),
            &hw_no_sw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert!(!eff_auto_no_sw.switch_full_mesh);
        assert_eq!(
            eff_auto_no_sw.prefill_ar_route,
            PrefillArRouteMode::HostPinnedPipelined
        );
        let min_auto_no_sw = eff_auto_no_sw.to_cli_args(CliEmitMode::Minimal);
        assert!(!min_auto_no_sw.iter().any(|t| t == "--prefill-ar-route"));

        // 2. Non-switch host with EXPLICIT host_pinned_pipelined emits it in Minimal CLI.
        let mut cfg_explicit = RtTuningConfig::default();
        cfg_explicit.prefill_ar_route = PrefillArRouteMode::HostPinnedPipelined;
        let eff_exp_no_sw = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg_explicit,
            &hw_no_sw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        let min_exp_no_sw = eff_exp_no_sw.to_cli_args(CliEmitMode::Minimal);
        assert!(has_flag_pair(
            &min_exp_no_sw,
            "--prefill-ar-route",
            "host_pinned_pipelined"
        ));

        // 3. Switch full-mesh host with EXPLICIT host_pinned_pipelined emits it in Minimal CLI
        //    so replaying on the switch host does not fall back to Auto switch probe.
        let hw_sw = HardwareTopologyProfile::for_synthetic(4, 16.0, 56, true, 64.0);
        let eff_exp_sw = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg_explicit,
            &hw_sw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert!(eff_exp_sw.switch_full_mesh);
        let min_exp_sw = eff_exp_sw.to_cli_args(CliEmitMode::Minimal);
        assert!(has_flag_pair(
            &min_exp_sw,
            "--prefill-ar-route",
            "host_pinned_pipelined"
        ));

        // Even if resolved_params metadata is stripped, switch_full_mesh=true still forces emission.
        let mut eff_sw_no_meta = eff_exp_sw.clone();
        eff_sw_no_meta.resolved_params.clear();
        let min_sw_no_meta = eff_sw_no_meta.to_cli_args(CliEmitMode::Minimal);
        assert!(has_flag_pair(
            &min_sw_no_meta,
            "--prefill-ar-route",
            "host_pinned_pipelined"
        ));

        // 4. Switch full-mesh host with default Auto keeps --prefill-ar-route omitted in Minimal CLI.
        let eff_auto_sw = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &RtTuningConfig::default(),
            &hw_sw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert!(eff_auto_sw.switch_full_mesh);
        assert_eq!(eff_auto_sw.prefill_ar_route, PrefillArRouteMode::Auto);
        let min_auto_sw = eff_auto_sw.to_cli_args(CliEmitMode::Minimal);
        assert!(!min_auto_sw.iter().any(|t| t == "--prefill-ar-route"));
    }

    #[test]
    fn video_fps_formatting_and_schema_min_bound() {
        assert_eq!(format_video_fps(0.25), "0.25");
        assert_eq!(format_video_fps(2.0), "2.0");
        assert_eq!(format_video_fps(1.5), "1.5");
        assert_eq!(format_video_fps(0.5), "0.5");
        assert_eq!(format_video_fps(2.05), "2.05");

        let hw = HardwareTopologyProfile::reference_4xt10();
        let mut cfg = RtTuningConfig::default();
        cfg.video_fps = 0.25;
        let eff = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg,
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        let explicit = eff.to_cli_args(CliEmitMode::Explicit);
        assert!(explicit
            .windows(2)
            .any(|w| w[0] == "--video-fps" && w[1] == "0.25"));
        let minimal = eff.to_cli_args(CliEmitMode::Minimal);
        assert!(minimal
            .windows(2)
            .any(|w| w[0] == "--video-fps" && w[1] == "0.25"));

        // Default 2.0 formats cleanly as "2.0" in Explicit and is omitted in Minimal.
        let eff_default = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &RtTuningConfig::default(),
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        let explicit_def = eff_default.to_cli_args(CliEmitMode::Explicit);
        assert!(explicit_def
            .windows(2)
            .any(|w| w[0] == "--video-fps" && w[1] == "2.0"));
        let minimal_def = eff_default.to_cli_args(CliEmitMode::Minimal);
        assert!(!minimal_def.iter().any(|t| t == "--video-fps"));

        // Schema lower bound matches rt_schema.rs (0.25).
        let desc = canonical_tuning_descriptors();
        let vf = desc.iter().find(|p| p.key == "video_fps").unwrap();
        assert_eq!(vf.min, Some(serde_json::json!(0.25)));
    }

    #[test]
    fn muse_bug_a_auto_cpu_offload_caps_at_8gib_when_prefix_on_and_zero_when_off() {
        let hw = HardwareTopologyProfile::reference_4xt10();
        let cfg_on = RtTuningConfig::default();
        let eff_on = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg_on,
            &hw,
            ModelArch::MuseGlimmer15_30B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert!(eff_on.enable_prefix_caching);
        assert!((eff_on.kv_cpu_offload_gb - 8.0).abs() < 1e-5);

        let mut cfg_off = RtTuningConfig::default();
        cfg_off.enable_prefix_caching = false;
        let eff_off = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg_off,
            &hw,
            ModelArch::MuseGlimmer15_30B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert!(!eff_off.enable_prefix_caching);
        assert!((eff_off.kv_cpu_offload_gb - 0.0).abs() < 1e-5);

        // Explicit user override is always honored.
        let mut cfg_explicit = RtTuningConfig::default();
        cfg_explicit.kv_cpu_offload_gb = Some(12.0);
        let eff_explicit = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg_explicit,
            &hw,
            ModelArch::MuseGlimmer15_30B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert!((eff_explicit.kv_cpu_offload_gb - 12.0).abs() < 1e-5);
    }

    #[test]
    fn clean_f32_json_serialization_eliminates_ieee754_widening_artifacts() {
        let cfg = RtTuningConfig::default();
        let cfg_json = serde_json::to_string(&cfg).expect("serialize default RtTuningConfig");
        assert!(
            cfg_json.contains("\"gpu_memory_utilization\":0.9,"),
            "expected exact 0.9 in RtTuningConfig JSON, got: {cfg_json}"
        );
        assert!(
            !cfg_json.contains("0.899999"),
            "RtTuningConfig JSON leaked raw f32 widening artifact: {cfg_json}"
        );

        let hw = HardwareTopologyProfile::reference_4xt10();
        let eff = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg,
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        let eff_json = serde_json::to_string(&eff).expect("serialize EffectiveRuntimeConfig");
        assert!(
            eff_json.contains("\"gpu_memory_utilization\":0.9,"),
            "expected exact 0.9 in EffectiveRuntimeConfig JSON, got: {eff_json}"
        );
        assert!(
            !eff_json.contains("0.899999"),
            "EffectiveRuntimeConfig JSON leaked raw f32 widening artifact: {eff_json}"
        );
        assert!(eff_json.contains("\"kv_cpu_offload_gb\":16.0,"));
        assert!(eff_json.contains("\"int8_sqnr_min_db\":35.0,"));

        // Verify non-binary-exact f32 values across all 5 float fields serialize cleanly.
        let mut custom = RtTuningConfig::default();
        custom.gpu_memory_utilization = 0.88_f32;
        custom.kv_cpu_offload_gb = Some(12.3_f32);
        custom.video_fps = 0.25_f32;
        custom.load_prefetch_budget_gb = 4.5_f32;
        custom.int8_sqnr_min_db = 35.2_f32;
        let custom_val = serde_json::to_value(&custom).unwrap();
        assert_eq!(custom_val["gpu_memory_utilization"], serde_json::json!(0.88));
        assert_eq!(custom_val["kv_cpu_offload_gb"], serde_json::json!(12.3));
        assert_eq!(custom_val["video_fps"], serde_json::json!(0.25));
        assert_eq!(custom_val["load_prefetch_budget_gb"], serde_json::json!(4.5));
        assert_eq!(custom_val["int8_sqnr_min_db"], serde_json::json!(35.2));

        let eff_custom = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &custom,
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        let eff_custom_json = serde_json::to_string(&eff_custom).unwrap();
        assert!(!eff_custom_json.contains("0.879999"));
        assert!(!eff_custom_json.contains("12.30000"));
        assert!(!eff_custom_json.contains("35.20000"));
        let eff_custom_val = serde_json::to_value(&eff_custom).unwrap();
        assert_eq!(eff_custom_val["gpu_memory_utilization"], serde_json::json!(0.88));
        assert_eq!(eff_custom_val["kv_cpu_offload_gb"], serde_json::json!(12.3));
        assert_eq!(eff_custom_val["video_fps"], serde_json::json!(0.25));
        assert_eq!(eff_custom_val["load_prefetch_budget_gb"], serde_json::json!(4.5));
        assert_eq!(eff_custom_val["int8_sqnr_min_db"], serde_json::json!(35.2));

        // Verify SM75_BENCH_BROKER_SOCKET and SM75_PACK_CACHE_MAX_GB are whitelisted as standard env vars.
        let overrides = scan_debug_env_overrides_from_iter([
            ("SM75_BENCH_BROKER_SOCKET", "/run/sm75-benchlocal/control.sock"),
            ("SM75_HOST_BROKER_SOCKET", "/run/sm75-benchlocal/control.sock"),
            ("SM75_PACK_CACHE_MAX_GB", "0"),
            ("SM75_SPEEDTEST_PORT", "18001"),
        ]);
        assert!(
            overrides.is_empty(),
            "standard runtime env vars must not be flagged as debug overrides: {overrides:?}"
        );
    }

    #[test]
    fn pack_cache_max_gb_defaults_unlimited_and_emits_cli_only_when_nonzero() {
        assert_eq!(SCHEMA_HASH, "c701-v022-beta11-int8v2-ssot-20261231");
        let hw = HardwareTopologyProfile::reference_4xt10();

        // Default 0 = unlimited: omitted from both Minimal and Explicit CLI.
        let def = RtTuningConfig::default();
        assert_eq!(def.pack_cache_max_gb, 0);
        let eff0 = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &def,
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff0.pack_cache_max_gb, 0);
        assert!(!eff0
            .to_cli_args(CliEmitMode::Minimal)
            .iter()
            .any(|t| t == "--pack-cache-max-gb"));
        assert!(!eff0
            .to_cli_args(CliEmitMode::Explicit)
            .iter()
            .any(|t| t == "--pack-cache-max-gb"));

        // Non-zero quota emits --pack-cache-max-gb in both Minimal and Explicit CLI.
        let mut capped = RtTuningConfig::default();
        capped.pack_cache_max_gb = 120;
        let eff120 = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &capped,
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff120.pack_cache_max_gb, 120);
        for mode in [CliEmitMode::Minimal, CliEmitMode::Explicit] {
            assert!(eff120
                .to_cli_args(mode)
                .windows(2)
                .any(|w| w[0] == "--pack-cache-max-gb" && w[1] == "120"));
        }

        let desc = canonical_tuning_descriptors();
        let entry = desc
            .iter()
            .find(|p| p.key == "pack_cache_max_gb")
            .expect("pack_cache_max_gb must be in canonical_tuning_descriptors");
        assert_eq!(entry.cli_flag, "--pack-cache-max-gb");
        assert_eq!(entry.env_var, "SM75_PACK_CACHE_MAX_GB");
        assert_eq!(entry.default, serde_json::json!(0));
        assert_eq!(entry.min, Some(serde_json::json!(0)));
        assert_eq!(entry.max, Some(serde_json::json!(16384)));
    }

    #[test]
    fn can_dcp_removes_nccl_and_resolves_non_p2p_to_1_and_pix2_to_2() {
        // Non-P2P / ACS-blocked 4-GPU & 8-GPU hosts with has_nccl=true MUST resolve dcp=1!
        let mut no_p2p_4 = HardwareTopologyProfile::for_synthetic(4, 16.0, 56, false, 64.0);
        no_p2p_4.all_pairs_p2p = false;
        no_p2p_4.intra_pair_p2p = false;
        no_p2p_4.probed_pix_group_size = 1;
        no_p2p_4.has_nccl = true;
        let eff4 = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &RtTuningConfig::default(),
            &no_p2p_4,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff4.tp, 4);
        assert_eq!(eff4.dcp, 1);

        let mut no_p2p_8 = HardwareTopologyProfile::for_synthetic(8, 16.0, 56, false, 128.0);
        no_p2p_8.all_pairs_p2p = false;
        no_p2p_8.intra_pair_p2p = false;
        no_p2p_8.probed_pix_group_size = 1;
        no_p2p_8.has_nccl = true;
        let eff8 = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &RtTuningConfig::default(),
            &no_p2p_8,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff8.tp, 8);
        assert_eq!(eff8.dcp, 1);

        // 8-GPU 4xSwitchtec pix=2 host auto-resolves dcp=2 instead of crashing with dcp=4!
        let mut pix2_8 = HardwareTopologyProfile::for_synthetic(8, 16.0, 56, false, 256.0);
        pix2_8.all_pairs_p2p = false;
        pix2_8.intra_pair_p2p = true;
        pix2_8.probed_pix_group_size = 2;
        pix2_8.dual_root_complex = true;
        let eff8_pix2 = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &RtTuningConfig::default(),
            &pix2_8,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff8_pix2.tp, 8);
        assert_eq!(eff8_pix2.dcp, 2);
    }

    #[test]
    fn half_mesh_auto_route_selects_direct_p2p_and_idle_coalesce_env_binds_cleanly() {
        // Half-mesh Switchtec: switch_full_mesh=false, has_pcie_switch_pairs=true, all_pairs_p2p=true, dual_root_complex=false -> DirectP2p!
        let mut half_mesh = HardwareTopologyProfile::for_synthetic(4, 16.0, 56, false, 64.0);
        half_mesh.all_pairs_p2p = true;
        half_mesh.has_pcie_switch_pairs = true;
        half_mesh.dual_root_complex = false;
        let eff_hm = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &RtTuningConfig::default(),
            &half_mesh,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff_hm.prefill_ar_route, PrefillArRouteMode::DirectP2p);
        assert!(eff_hm.prefill_ar_run_switch_probe);

        // Non-switch PHB/NODE single-socket host (e.g. X299 4xT10: all_pairs_p2p=true,
        // has_pcie_switch_pairs=false) MUST stay on HostPinnedPipelined (2x faster on X299!).
        let mut x299_phb = HardwareTopologyProfile::for_synthetic(4, 16.0, 56, false, 64.0);
        x299_phb.all_pairs_p2p = true;
        x299_phb.has_pcie_switch_pairs = false;
        x299_phb.dual_root_complex = false;
        let eff_x299 = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &RtTuningConfig::default(),
            &x299_phb,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(
            eff_x299.prefill_ar_route,
            PrefillArRouteMode::HostPinnedPipelined
        );
        assert!(!eff_x299.prefill_ar_run_switch_probe);

        // SM75_IDLE_COALESCE_MS=0 cleanly binds idle_coalesce_ms=0 & packed_prefill_wait_ms=0!
        let hw = HardwareTopologyProfile::reference_4xt10();
        let ov0 = DebugOverrides::from_iter([("SM75_IDLE_COALESCE_MS", "0")]);
        let eff_ov0 = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
            &RtTuningConfig::default(),
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            ov0,
        );
        assert_eq!(eff_ov0.idle_coalesce_ms, 0);
        assert_eq!(eff_ov0.packed_prefill_wait_ms, 0);
        assert_eq!(eff_ov0.prefill_coalesce_wait_ms(), 0);

        let ov25 = DebugOverrides::from_iter([
            ("SM75_IDLE_COALESCE_MS", "25"),
            ("SM75_MUSE_RADIX_SLOTS", "4"),
        ]);
        let eff_ov25 = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
            &RtTuningConfig::default(),
            &hw,
            ModelArch::MuseGlimmer15_30B,
            QuantScheme::Nvfp4Mixed,
            ov25,
        );
        assert_eq!(eff_ov25.idle_coalesce_ms, 25);
        assert_eq!(eff_ov25.muse_radix_slots, 4);
        assert_ne!(eff_ov0.config_fingerprint, eff_ov25.config_fingerprint);
        assert!(eff_ov25
            .to_cli_args(CliEmitMode::Minimal)
            .windows(2)
            .any(|w| w[0] == "--muse-radix-slots" && w[1] == "4"));

        // Different debug override values change config_fingerprint even at identical count!
        let d_a = DebugOverrides::from_iter([("SM75_QSA_UNION_VERIFY", "1")]);
        let d_b = DebugOverrides::from_iter([("SM75_QSA_UNION_VERIFY", "0")]);
        let eff_a = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
            &RtTuningConfig::default(),
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            d_a,
        );
        let eff_b = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
            &RtTuningConfig::default(),
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            d_b,
        );
        assert_ne!(eff_a.config_fingerprint, eff_b.config_fingerprint);

        // Dual-socket 8-GPU Switchtec half-mesh: DP2xTP4 keeps each TP4 island intra-socket -> DirectP2p,
        // while DP1xTP8 crosses sockets -> HostPinnedPipelined.
        let mut dual_8 = HardwareTopologyProfile::for_synthetic(8, 16.0, 56, false, 256.0);
        dual_8.all_pairs_p2p = true;
        dual_8.has_pcie_switch_pairs = true;
        dual_8.dual_root_complex = true;
        dual_8.numa_node_count = 2;

        let mut cfg_dp2_tp4 = RtTuningConfig::default();
        cfg_dp2_tp4.dp = Some(2);
        cfg_dp2_tp4.tp = Some(4);
        let eff_dp2_tp4 = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg_dp2_tp4,
            &dual_8,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff_dp2_tp4.prefill_ar_route, PrefillArRouteMode::DirectP2p);
        assert!(eff_dp2_tp4.prefill_ar_run_switch_probe);

        let mut cfg_dp1_tp8 = RtTuningConfig::default();
        cfg_dp1_tp8.dp = Some(1);
        cfg_dp1_tp8.tp = Some(8);
        let eff_dp1_tp8 = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg_dp1_tp8,
            &dual_8,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(
            eff_dp1_tp8.prefill_ar_route,
            PrefillArRouteMode::HostPinnedPipelined
        );

        // CLI idle_coalesce_ms == Some(0) zeroes packed_prefill_wait_ms with ParamSource::Cli.
        let mut cfg_cli_zero = RtTuningConfig::default();
        cfg_cli_zero.idle_coalesce_ms = Some(0);
        let eff_cli_zero = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
            &cfg_cli_zero,
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            DebugOverrides::default(),
        );
        assert_eq!(eff_cli_zero.idle_coalesce_ms, 0);
        assert_eq!(eff_cli_zero.packed_prefill_wait_ms, 0);
        assert_eq!(
            eff_cli_zero
                .resolved_params
                .iter()
                .find(|p| p.key == "packed_prefill_wait_ms")
                .map(|p| p.source),
            Some(ParamSource::Cli)
        );
    }

    #[test]
    fn moe_top_k_recording_fingerprint_minimal_cli_and_friendly_arch_names() {
        let hw = HardwareTopologyProfile::reference_4xt10();

        // 1. Default Qwen4 moe_top_k=8: recorded in resolved_params, omitted in Minimal CLI,
        //    emitted in Explicit CLI.
        let eff_default = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &RtTuningConfig::default(),
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff_default.moe_top_k, Some(8));
        let rec_def = eff_default
            .resolved_params
            .iter()
            .find(|p| p.key == "moe_top_k")
            .expect("moe_top_k must be recorded in resolved_params");
        assert_eq!(rec_def.value, serde_json::json!(8));
        assert_eq!(rec_def.source, ParamSource::Default);
        let min_def = eff_default.to_cli_args(CliEmitMode::Minimal);
        assert!(
            !min_def.iter().any(|a| a == "--moe-top-k"),
            "default moe_top_k=8 should not be emitted in Minimal CLI: {min_def:?}"
        );
        let exp_def = eff_default.to_cli_args(CliEmitMode::Explicit);
        assert!(exp_def
            .windows(2)
            .any(|w| w[0] == "--moe-top-k" && w[1] == "8"));

        // 2. Custom Qwen4 moe_top_k=6: recorded with ParamSource::Cli, changes config_fingerprint,
        //    and emitted in BOTH Minimal and Explicit CLI.
        let mut cfg_k6 = RtTuningConfig::default();
        cfg_k6.moe_top_k = Some(6);
        let eff_k6 = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg_k6,
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        assert_eq!(eff_k6.moe_top_k, Some(6));
        assert_ne!(eff_k6.config_fingerprint, eff_default.config_fingerprint);
        let rec_k6 = eff_k6
            .resolved_params
            .iter()
            .find(|p| p.key == "moe_top_k")
            .expect("custom moe_top_k must be recorded");
        assert_eq!(rec_k6.value, serde_json::json!(6));
        assert_eq!(rec_k6.source, ParamSource::Cli);
        let min_k6 = eff_k6.to_cli_args(CliEmitMode::Minimal);
        assert!(
            min_k6
                .windows(2)
                .any(|w| w[0] == "--moe-top-k" && w[1] == "6"),
            "non-default moe_top_k=6 must emit --moe-top-k 6 in Minimal CLI: {min_k6:?}"
        );

        // 3. Friendly arch names across all 3 architectures: ZERO raw ModelArch debug names in reason_zh.
        let mut cfg_12k = RtTuningConfig::default();
        cfg_12k.prefill_chunk_12k = AutoBool::On;
        for arch in [
            ModelArch::Qwen4Moe35BA3B,
            ModelArch::Qwen38Dense27B,
            ModelArch::MuseGlimmer15_30B,
        ] {
            let eff = EffectiveRuntimeConfig::resolve_with_debug_overrides(
                &cfg_12k,
                &hw,
                arch,
                QuantScheme::Nvfp4Mixed,
                Vec::new(),
            );
            let rec_k = eff
                .resolved_params
                .iter()
                .find(|p| p.key == "moe_top_k")
                .expect("moe_top_k must be recorded for every arch");
            if arch == ModelArch::Qwen4Moe35BA3B {
                assert_eq!(rec_k.value, serde_json::json!(8));
            } else {
                assert_eq!(eff.moe_top_k, None);
                assert_eq!(rec_k.value, serde_json::Value::Null);
                assert!(!eff
                    .to_cli_args(CliEmitMode::Minimal)
                    .iter()
                    .any(|a| a == "--moe-top-k"));
            }
            for param in &eff.resolved_params {
                assert!(
                    !param.reason_zh.contains("Qwen4Moe35BA3B")
                        && !param.reason_zh.contains("Qwen38Dense27B")
                        && !param.reason_zh.contains("MuseGlimmer15_30B"),
                    "raw ModelArch Debug format leaked in reason_zh for {} ({:?}): {}",
                    param.key,
                    arch,
                    param.reason_zh
                );
            }
        }
    }

    #[test]
    fn beta9_fp8_half_ring_and_debug_overrides_fingerprint_contract() {
        assert_eq!(SCHEMA_HASH, "c701-v022-beta11-int8v2-ssot-20261231");
        let hw = HardwareTopologyProfile::reference_4xt10();

        // 1. Standard env var SM75_FP8_HALF_RING is NOT flagged as a debug override.
        let std_scan = scan_debug_env_overrides_from_iter([("SM75_FP8_HALF_RING", "auto")]);
        assert!(std_scan.is_empty());

        // 2. Auto resolves false on NVFP4 (zero VRAM) and true on FP8.
        let def = RtTuningConfig::default();
        assert_eq!(def.fp8_half_ring, AutoBool::Auto);
        let eff_nvfp4 = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
            &def,
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            DebugOverrides::default(),
        );
        assert!(!eff_nvfp4.fp8_half_ring);
        assert_eq!(eff_nvfp4.fp8_half_ring_policy, AutoBool::Auto);
        assert!(eff_nvfp4.beta9_hc_fp16_fused);
        assert!(eff_nvfp4.beta9_qsa_rev32k);
        assert!(eff_nvfp4.beta9_split_index_qk);
        assert!(eff_nvfp4.beta9_moe_gdn_strided);
        assert!(eff_nvfp4.beta9_async_ag_i32);
        assert!(eff_nvfp4.beta9_sp4_l0_ple);
        assert!(!eff_nvfp4
            .to_cli_args(CliEmitMode::Minimal)
            .iter()
            .any(|a| a == "--fp8-half-ring"));
        assert!(eff_nvfp4
            .to_cli_args(CliEmitMode::Explicit)
            .windows(2)
            .any(|w| w[0] == "--fp8-half-ring" && w[1] == "auto"));

        let eff_fp8 = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
            &def,
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Fp8,
            DebugOverrides::default(),
        );
        assert!(eff_fp8.fp8_half_ring);
        assert!(eff_fp8.prefill_fast_path_flags().fp8_half_ring);

        // Explicit --fp8-half-ring off overrides FP8 auto and emits in Minimal CLI.
        let mut cfg_off = def.clone();
        cfg_off.fp8_half_ring = AutoBool::Off;
        let eff_off = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
            &cfg_off,
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Fp8,
            DebugOverrides::default(),
        );
        assert!(!eff_off.fp8_half_ring);
        assert_ne!(eff_off.config_fingerprint, eff_fp8.config_fingerprint);
        assert!(eff_off
            .to_cli_args(CliEmitMode::Minimal)
            .windows(2)
            .any(|w| w[0] == "--fp8-half-ring" && w[1] == "off"));

        // 3. All 6 beta9 DebugOverrides A/B rollback switches are registered, disable their
        //    respective fast paths when set to "0", and mutate config_fingerprint cleanly.
        let all_six = [
            "SM75_BETA9_HC_FP16_FUSED",
            "SM75_BETA9_QSA_REV32K",
            "SM75_BETA9_SPLIT_INDEX_QK",
            "SM75_BETA9_MOE_GDN_STRIDED",
            "SM75_BETA9_ASYNC_AG_I32",
            "SM75_BETA9_SP4_L0_PLE",
        ];
        for env_key in all_six {
            let ov = DebugOverrides::from_iter([(env_key, "0")]);
            assert_eq!(ov.entries.len(), 1);
            assert_eq!(ov.entries[0].env_var, env_key);
            assert_ne!(ov.entries[0].category, "custom_debug");
            let eff_ov = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
                &def,
                &hw,
                ModelArch::Qwen4Moe35BA3B,
                QuantScheme::Nvfp4Mixed,
                ov,
            );
            assert_ne!(eff_ov.config_fingerprint, eff_nvfp4.config_fingerprint);
            let fp = eff_ov.prefill_fast_path_flags();
            match env_key {
                "SM75_BETA9_HC_FP16_FUSED" => assert!(!fp.hc_fp16_fused),
                "SM75_BETA9_QSA_REV32K" => assert!(!fp.qsa_rev32k),
                "SM75_BETA9_SPLIT_INDEX_QK" => assert!(!fp.split_index_qk),
                "SM75_BETA9_MOE_GDN_STRIDED" => assert!(!fp.moe_gdn_strided),
                "SM75_BETA9_ASYNC_AG_I32" => assert!(!fp.async_ag_i32),
                "SM75_BETA9_SP4_L0_PLE" => assert!(!fp.sp4_l0_ple),
                _ => unreachable!(),
            }
        }

        // 4. fp8_half_ring descriptor is present in canonical_tuning_descriptors().
        let desc = canonical_tuning_descriptors();
        let entry = desc
            .iter()
            .find(|p| p.key == "fp8_half_ring")
            .expect("fp8_half_ring must be in canonical_tuning_descriptors");
        assert_eq!(entry.cli_flag, "--fp8-half-ring");
        assert_eq!(entry.env_var, "SM75_FP8_HALF_RING");
        assert_eq!(entry.default, serde_json::json!("auto"));
    }

    #[test]
    fn beta10_precision_mode_ssot_bijection_dual_fp16_muse_lock_and_cli() {
        assert_eq!(SCHEMA_HASH, "c701-v022-beta11-int8v2-ssot-20261231");

        // 1. Pure const bijection & recommended_precision_mode checks.
        assert_eq!(
            infer_precision_mode(DenseQuantMode::Fp16, LmHeadQuantMode::Fp16),
            PrecisionMode::Fp16Quality
        );
        assert_eq!(
            infer_precision_mode(DenseQuantMode::Int8Group128, LmHeadQuantMode::W8A16),
            PrecisionMode::Int8Speed
        );
        assert_eq!(
            infer_precision_mode(DenseQuantMode::W8A16, LmHeadQuantMode::Fp16),
            PrecisionMode::Custom
        );
        assert_eq!(
            expand_precision_mode(
                PrecisionMode::Int8Speed,
                DenseQuantMode::Fp16,
                LmHeadQuantMode::Fp16
            ),
            (DenseQuantMode::Int8Group128, LmHeadQuantMode::W8A16)
        );
        assert_eq!(
            recommended_precision_mode(
                ModelArch::Qwen38Dense27B,
                QuantScheme::Fp8,
                4,
                16 * GIB
            ),
            PrecisionMode::Fp16Quality
        );
        assert_eq!(
            recommended_precision_mode(
                ModelArch::Qwen38Dense27B,
                QuantScheme::Fp8,
                4,
                24 * GIB
            ),
            PrecisionMode::Fp16Quality
        );
        assert_eq!(
            recommended_precision_mode(
                ModelArch::Qwen38Dense27B,
                QuantScheme::Fp8,
                8,
                16 * GIB
            ),
            PrecisionMode::Fp16Quality
        );
        assert_eq!(
            recommended_precision_mode(
                ModelArch::Qwen4Moe35BA3B,
                QuantScheme::Fp8,
                4,
                16 * GIB
            ),
            PrecisionMode::Fp16Quality
        );

        // 2. Setting precision_mode=Int8Speed alone updates KV budget, chunk (2048 -> 5120),
        //    ws_mb (256 -> 512), derived flags, and resolves dual_fp16_cache=Off on Qwen4 TP2 16G.
        let hw2 = HardwareTopologyProfile::for_synthetic(2, 16.0, 56, false, 64.0);
        let mut cfg_int8 = RtTuningConfig::default();
        cfg_int8.precision_mode = PrecisionMode::Int8Speed;
        let eff_int8 = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
            &cfg_int8,
            &hw2,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            DebugOverrides::default(),
        );
        assert_eq!(eff_int8.precision_mode, PrecisionMode::Int8Speed);
        assert_eq!(eff_int8.dense_quant, DenseQuantMode::Int8Group128);
        assert_eq!(eff_int8.lm_head_quant, LmHeadQuantMode::W8A16);
        assert_eq!(eff_int8.prefill_chunk_tokens, 5_120);
        assert_eq!(eff_int8.prefill_ws_mb, 512);
        assert!(eff_int8.hc_prefill_imma);
        assert!(eff_int8.int8_cublaslt_prefill);
        assert!(!eff_int8.decode_w8a8);
        assert_eq!(eff_int8.dual_fp16_cache, DualFp16ResolvedMode::Off);

        // 3. Explicit CLI emits all 4 precision flags; Custom Minimal emits only non-default overrides.
        let exp_cli = eff_int8.to_cli_args(CliEmitMode::Explicit);
        assert!(exp_cli
            .windows(2)
            .any(|w| w[0] == "--precision-mode" && w[1] == "int8_speed"));
        assert!(exp_cli
            .windows(2)
            .any(|w| w[0] == "--dense-quant" && w[1] == "int8-group128"));
        assert!(exp_cli
            .windows(2)
            .any(|w| w[0] == "--lm-head-quant" && w[1] == "w8a16"));
        assert!(exp_cli
            .windows(2)
            .any(|w| w[0] == "--int8-sqnr-min-db" && w[1] == "35.0"));

        let hw4 = HardwareTopologyProfile::reference_4xt10();
        let mut cfg_custom = RtTuningConfig::default();
        cfg_custom.precision_mode = PrecisionMode::Custom;
        cfg_custom.dense_quant = DenseQuantMode::W8A16;
        cfg_custom.lm_head_quant = LmHeadQuantMode::Fp16;
        let eff_custom = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
            &cfg_custom,
            &hw4,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            DebugOverrides::default(),
        );
        assert_eq!(eff_custom.precision_mode, PrecisionMode::Custom);
        assert_eq!(eff_custom.dual_fp16_cache, DualFp16ResolvedMode::Full);
        let min_custom = eff_custom.to_cli_args(CliEmitMode::Minimal);
        assert!(!min_custom.iter().any(|t| t == "--precision-mode"));
        assert!(min_custom
            .windows(2)
            .any(|w| w[0] == "--dense-quant" && w[1] == "w8a16"));
        assert!(!min_custom.iter().any(|t| t == "--lm-head-quant"));

        // 4. Muse-Glimmer hard lock to (Fp16Quality, Fp16, Fp16) with Chinese rationale.
        let eff_muse = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
            &cfg_int8,
            &hw4,
            ModelArch::MuseGlimmer15_30B,
            QuantScheme::Nvfp4Mixed,
            DebugOverrides::default(),
        );
        assert_eq!(eff_muse.precision_mode, PrecisionMode::Fp16Quality);
        assert_eq!(eff_muse.dense_quant, DenseQuantMode::Fp16);
        assert_eq!(eff_muse.lm_head_quant, LmHeadQuantMode::Fp16);
        assert!(!eff_muse.hc_prefill_imma);
        assert!(!eff_muse.int8_cublaslt_prefill);
        assert!(!eff_muse.decode_w8a8);
        let muse_pm = eff_muse
            .resolved_params
            .iter()
            .find(|p| p.key == "precision_mode")
            .expect("precision_mode recorded");
        assert_eq!(
            muse_pm.reason_zh,
            "Muse-Glimmer 全层原生 NVFP4，无需 INT8 量化（已锁定原生模式）"
        );

        // 5. Env var registration & canonical_tuning_descriptors verification.
        assert!(scan_debug_env_overrides_from_iter([("SM75_PRECISION_MODE", "int8_speed")]).is_empty());
        for dbg in [
            "SM75_PREFILL_HC_IMMA",
            "SM75_RT_INT8_DECODE_W8A8",
            "SM75_QWEN4_INT8_CUBLASLT",
            "SM75_RT_TRANSPOSED_TC_MIN_M",
        ] {
            let scanned = scan_debug_env_overrides_from_iter([(dbg, "1")]);
            assert_eq!(scanned.len(), 1);
            assert_eq!(scanned[0].category, "kernel_ab");
        }
        let desc = canonical_tuning_descriptors();
        let pm_desc = desc
            .iter()
            .find(|p| p.key == "precision_mode")
            .expect("precision_mode descriptor");
        assert_eq!(pm_desc.tier, 1);
        assert_eq!(pm_desc.group, "precision");
        assert_eq!(pm_desc.cli_flag, "--precision-mode");
        assert_eq!(pm_desc.env_var, "SM75_PRECISION_MODE");
        assert_eq!(pm_desc.default, serde_json::json!("fp16_quality"));
        assert_eq!(pm_desc.models, vec!["qwen4".to_string(), "qwen38".to_string()]);
        assert!(pm_desc.restart_required);
    }

    #[test]
    fn control_plane_env_vars_are_not_flagged_as_debug_overrides_and_have_no_duplicates() {
        let mut seen = std::collections::HashSet::new();
        for &var in KNOWN_STANDARD_ENV_VARS {
            assert!(
                seen.insert(var),
                "duplicate entry in KNOWN_STANDARD_ENV_VARS: {var}"
            );
        }
        let standard_control_vars = [
            ("SM75_CONSOLE_PUBLIC_HOST", "https://example.local"),
            ("SM75_CONSOLE_CUSTOM_FLAG", "1"),
            ("SM75_DSH_HOME", "/var/lib/dsh"),
            ("SM75_DSH_WORKSPACE", "/workspace"),
            ("SM75_CONTAINER_IP", "127.0.0.1"),
            ("SM75_ENGINE_PORT", "8000"),
            ("SM75_SESSION_TTL_SECONDS", "86400"),
            ("SM75_TRUSTED_PROXIES", "127.0.0.1"),
            ("SM75_PROFILE", "ultra"),
            ("SM75_ENGINE_KEY", "test-key"),
            ("SM75_WORKBENCH_CONTROL_KEY", "ctrl-key"),
            ("SM75_DP_KV_P2P", "auto"),
            ("SM75_KV_OFFLOAD_MODE", "auto"),
            ("SM75_PACK_CACHE_QUOTA_MODE", "auto"),
        ];
        let overrides = scan_debug_env_overrides_from_iter(standard_control_vars);
        assert!(
            overrides.is_empty(),
            "control-plane env vars must never trigger debug override warnings: {overrides:?}"
        );
    }
}
