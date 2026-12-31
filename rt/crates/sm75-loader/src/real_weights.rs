//! Lazy `memmap2` real-checkpoint Safetensors inspector, exact IEEE-754 RNE BF16->FP16
//! finite-clamped conversion utilities, and Qwen4 / Qwen3.8 checkpoint layout verification.

use crate::quant_int8::{
    decode_scale_bytes_to_f32, quantize_fp8_expert_bank_to_int8_g128_flat,
    quantize_raw_with_sqnr_gate, should_never_quantize_fp8_expert, Fp8ExpertSource,
    Int8ConversionAudit, QuantConversionOutcome, QuantInt8ExpertBank,
};
use crate::recipe::ModeloptMixedRecipe;
use crate::safetensors::{SafeDType, SafetensorsShard, TensorMeta};
use crate::streaming_budget::{PrefetchTensorRequest, PrefetchedLayerRaw};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sm75_core::{Result, Sm75Error};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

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
/// Uses Rayon parallel conversion for tensors >= 65,536 elements (bit-exact identical output).
pub fn bf16_bytes_to_f16_bits(raw: &[u8]) -> Vec<u16> {
    let n = raw.len() / 2;
    if n >= 65_536 {
        let mut out = vec![0u16; n];
        out.par_chunks_mut(16_384)
            .enumerate()
            .for_each(|(chunk_idx, dst)| {
                let start = chunk_idx * 16_384;
                let src = &raw[start * 2..(start + dst.len()) * 2];
                for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                    let bf16 = u16::from_le_bytes([c[0], c[1]]);
                    *d = f32_to_f16_bits_clamped(bf16_bits_to_f32(bf16));
                }
            });
        return out;
    }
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
    if n >= 65_536 {
        let mut out = vec![0.0f32; n];
        out.par_chunks_mut(16_384)
            .enumerate()
            .for_each(|(chunk_idx, dst)| {
                let start = chunk_idx * 16_384;
                let src = &raw[start * 2..(start + dst.len()) * 2];
                for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                    let bf16 = u16::from_le_bytes([c[0], c[1]]);
                    *d = bf16_bits_to_f32(bf16);
                }
            });
        return out;
    }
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
    if n >= 65_536 {
        let mut out = vec![0.0f32; n];
        out.par_chunks_mut(16_384)
            .enumerate()
            .for_each(|(chunk_idx, dst)| {
                let start = chunk_idx * 16_384;
                let src = &raw[start * 2..(start + dst.len()) * 2];
                for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                    let f16_bits = u16::from_le_bytes([c[0], c[1]]);
                    *d = f16_bits_to_f32(f16_bits);
                }
            });
        return out;
    }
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
/// Parallelized with Rayon across `num_groups_k` rows for tensors >= 16 KiB (Contract C-502).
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
    if expected >= 16_384 && num_groups_k >= 4 {
        out.par_chunks_mut(shape_n)
            .enumerate()
            .for_each(|(g, dst_row)| {
                for tile in 0..tiles {
                    let n_base = tile * 64;
                    for row8 in 0..8 {
                        for col8 in 0..8 {
                            let src_n = n_base + col8 * 8 + row8;
                            let dst_n = n_base + row8 * 8 + col8;
                            dst_row[dst_n] = raw_scale[src_n * num_groups_k + g];
                        }
                    }
                }
            });
    } else {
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
    }
    Ok(out)
}

/// Detected production checkpoint family and quantization format.
/// Note: Phase 1 supports ModelOpt `MIXED_PRECISION` NVFP4 Muse-Glimmer checkpoints
/// (`MuseGlimmerNvfp4`). Non-NVFP4 Muse-Glimmer formats (FP8 / INT4 / BF16) are reserved for Phase 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointKind {
    Qwen4Nvfp4,
    Qwen4Fp8,
    Qwen38Fp8,
    Qwen38Nvfp4,
    MuseGlimmerNvfp4,
    DSparkDraft,
    Unknown,
}

impl CheckpointKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen4Nvfp4 => "qwen4_nvfp4",
            Self::Qwen4Fp8 => "qwen4_fp8",
            Self::Qwen38Fp8 => "qwen38_fp8",
            Self::Qwen38Nvfp4 => "qwen38_nvfp4",
            Self::MuseGlimmerNvfp4 => "muse_glimmer_nvfp4",
            Self::DSparkDraft => "dspark_draft",
            Self::Unknown => "unknown",
        }
    }

    pub fn is_qwen4(self) -> bool {
        matches!(self, Self::Qwen4Nvfp4 | Self::Qwen4Fp8)
    }

    pub fn is_qwen38(self) -> bool {
        matches!(self, Self::Qwen38Fp8 | Self::Qwen38Nvfp4)
    }

    pub fn is_muse_glimmer(self) -> bool {
        matches!(self, Self::MuseGlimmerNvfp4)
    }

    pub fn is_draft(self) -> bool {
        matches!(self, Self::DSparkDraft)
    }

    pub fn uses_fp8_weights(self) -> bool {
        matches!(self, Self::Qwen4Fp8 | Self::Qwen38Fp8 | Self::Qwen38Nvfp4)
    }

    pub fn uses_nvfp4_weights(self) -> bool {
        matches!(
            self,
            Self::Qwen4Nvfp4 | Self::Qwen38Nvfp4 | Self::MuseGlimmerNvfp4
        )
    }
}

/// Raw NVFP4 (`group_size=16`) linear projection bundle pre-transformed to Humming SM75 scale layout.
#[derive(Debug, Clone)]
pub struct Nvfp4WeightBundle {
    pub weight_packed: Vec<u8>,
    pub weight_scale_humming: Vec<u8>,
    pub weight_scale_2: f32,
    pub input_scale: Option<f32>,
    pub shape_n: usize,
    pub shape_k: usize,
}

/// Verification record for one expected tensor in a real checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorCheckRecord {
    pub logical_role: String,
    pub name: String,
    pub present: bool,
    pub dtype: Option<SafeDType>,
    pub shape: Vec<usize>,
    pub byte_len: usize,
}

/// Summary of verified key layer tensors and any missing expected checkpoint entries.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RealLayerBindingSummary {
    pub verified_key_tensors: Vec<TensorCheckRecord>,
    pub missing_expected_tensors: Vec<String>,
}

/// Pre-resolved raw byte slice pointing directly into an immutable `memmap2` shard owned by
/// `RealCheckpointInspector` (zero HashMap lookups, zero `TensorMeta` clones, zero heap allocations).
#[derive(Debug, Clone)]
pub struct RawTensorSlice {
    pub data: *const u8,
    pub len: usize,
    pub dtype: SafeDType,
    pub shape: Vec<usize>,
}

// SAFETY: Points into read-only immutable safetensors shard backing owned by `RealCheckpointInspector`.
unsafe impl Send for RawTensorSlice {}
unsafe impl Sync for RawTensorSlice {}

impl RawTensorSlice {
    /// Borrow the underlying immutable byte slice.
    ///
    /// # Safety
    /// The parent `RealCheckpointInspector` that produced this slice must remain alive.
    #[inline]
    pub unsafe fn as_bytes(&self) -> &[u8] {
        if self.len == 0 || self.data.is_null() {
            &[]
        } else {
            std::slice::from_raw_parts(self.data, self.len)
        }
    }
}

/// Complete structural inspection summary of a real HuggingFace Safetensors checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedCheckpoint {
    pub kind: CheckpointKind,
    pub lm_prefix: String,
    pub visual_prefix: Option<String>,
    pub has_mtp: bool,
    pub mtp_prefix: Option<String>,
    pub tensor_count: usize,
    pub shard_count: usize,
    pub num_layers: usize,
    pub num_gdn_layers: usize,
    pub num_attn_layers: usize,
    pub num_experts: usize,
    pub ple_layer_index: Option<usize>,
    pub ple_shard_count: usize,
    pub ple_engram_total_bytes: u64,
    pub has_embed_tokens: bool,
    pub has_lm_head: bool,
    pub has_gdn_layer0: bool,
    pub has_ple_layer: bool,
    pub has_qsa_layer3: bool,
    pub has_hc_gated_residual: bool,
    pub has_moe_experts: bool,
    pub moe_weight_dtype: Option<SafeDType>,
    pub dense_weight_dtype: Option<SafeDType>,
    pub has_vision_encoder: bool,
    pub vision_block_count: usize,
    pub vision_pos_embed_shape: Option<Vec<usize>>,
    pub layer_binding_summary: RealLayerBindingSummary,
}

#[derive(Debug, Deserialize)]
struct LazyIndexJson {
    #[serde(default)]
    metadata: BTreeMap<String, serde_json::Value>,
    weight_map: BTreeMap<String, String>,
}

struct LazyShardSlot {
    file_name: String,
    path: PathBuf,
    shard: OnceLock<SafetensorsShard>,
}

impl LazyShardSlot {
    fn new_lazy(file_name: String, path: PathBuf) -> Self {
        Self {
            file_name,
            path,
            shard: OnceLock::new(),
        }
    }

    fn new_loaded(file_name: String, path: PathBuf, loaded: SafetensorsShard) -> Self {
        let cell = OnceLock::new();
        let _ = cell.set(loaded);
        Self {
            file_name,
            path,
            shard: cell,
        }
    }

    fn is_loaded(&self) -> bool {
        self.shard.get().is_some()
    }

    fn get_or_open(&self) -> Result<&SafetensorsShard> {
        if let Some(s) = self.shard.get() {
            return Ok(s);
        }
        let opened = SafetensorsShard::open(&self.path)?;
        let _ = self.shard.set(opened);
        self.shard.get().ok_or_else(|| {
            Sm75Error::Loader(format!(
                "failed to initialize lazy shard slot '{}'",
                self.file_name
            ))
        })
    }
}

/// Lazy `memmap2` checkpoint inspector supporting sharded (`model.safetensors.index.json`)
/// and single-file (`model.safetensors`) checkpoints without loading 35+ GB into RAM.
pub struct RealCheckpointInspector {
    model_dir: PathBuf,
    shards: Vec<LazyShardSlot>,
    tensor_to_shard: HashMap<String, usize>,
    index_metadata: BTreeMap<String, String>,
}

impl std::fmt::Debug for RealCheckpointInspector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RealCheckpointInspector")
            .field("model_dir", &self.model_dir)
            .field("shard_count", &self.shards.len())
            .field("loaded_shards", &self.loaded_shard_count())
            .field("tensor_count", &self.tensor_to_shard.len())
            .finish()
    }
}

impl RealCheckpointInspector {
    /// Open a checkpoint directory (or single `.safetensors` file) lazily.
    /// For sharded checkpoints with `model.safetensors.index.json`, ZERO shards are mmapped
    /// until tensors residing in those shards are queried.
    pub fn open(model_dir: impl AsRef<Path>) -> Result<Self> {
        let root = model_dir.as_ref();
        if !root.exists() {
            return Err(Sm75Error::Loader(format!(
                "checkpoint path does not exist: {}",
                root.display()
            )));
        }

        if root.is_file() {
            let shard = SafetensorsShard::open(root)?;
            let mut tensor_to_shard = HashMap::with_capacity(shard.tensor_count());
            for name in shard.tensor_names() {
                tensor_to_shard.insert(name.to_string(), 0);
            }
            let file_name = shard.name().to_string();
            let dir = root.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
            return Ok(Self {
                model_dir: dir,
                shards: vec![LazyShardSlot::new_loaded(file_name, root.to_path_buf(), shard)],
                tensor_to_shard,
                index_metadata: BTreeMap::new(),
            });
        }

        let index_path = root.join("model.safetensors.index.json");
        if index_path.is_file() {
            let raw = std::fs::read_to_string(&index_path)?;
            let index: LazyIndexJson = serde_json::from_str(&raw)?;
            let unique_files: BTreeSet<String> = index.weight_map.values().cloned().collect();
            let mut shards = Vec::with_capacity(unique_files.len());
            let mut file_to_idx = HashMap::with_capacity(unique_files.len());
            for (idx, file_name) in unique_files.into_iter().enumerate() {
                let path = root.join(&file_name);
                if !path.is_file() {
                    return Err(Sm75Error::Loader(format!(
                        "shard '{}' listed in model.safetensors.index.json not found at {}",
                        file_name,
                        path.display()
                    )));
                }
                file_to_idx.insert(file_name.clone(), idx);
                shards.push(LazyShardSlot::new_lazy(file_name, path));
            }

            let mut tensor_to_shard = HashMap::with_capacity(index.weight_map.len());
            for (tensor_name, file_name) in index.weight_map {
                let &idx = file_to_idx.get(&file_name).ok_or_else(|| {
                    Sm75Error::Loader(format!(
                        "weight_map shard '{file_name}' missing for tensor '{tensor_name}'"
                    ))
                })?;
                tensor_to_shard.insert(tensor_name, idx);
            }

            let mut index_metadata = BTreeMap::new();
            for (k, v) in index.metadata {
                index_metadata.insert(k, v.to_string());
            }

            return Ok(Self {
                model_dir: root.to_path_buf(),
                shards,
                tensor_to_shard,
                index_metadata,
            });
        }

        let single = root.join("model.safetensors");
        if single.is_file() {
            let shard = SafetensorsShard::open(&single)?;
            let mut tensor_to_shard = HashMap::with_capacity(shard.tensor_count());
            for name in shard.tensor_names() {
                tensor_to_shard.insert(name.to_string(), 0);
            }
            return Ok(Self {
                model_dir: root.to_path_buf(),
                shards: vec![LazyShardSlot::new_loaded(
                    "model.safetensors".to_string(),
                    single,
                    shard,
                )],
                tensor_to_shard,
                index_metadata: BTreeMap::new(),
            });
        }

        // Fallback: scan directory for `.safetensors` files deterministically.
        let mut found = Vec::new();
        for entry in std::fs::read_dir(root)? {
            let p = entry?.path();
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                found.push(p);
            }
        }
        found.sort();
        if found.is_empty() {
            return Err(Sm75Error::Loader(format!(
                "no .safetensors shards or model.safetensors.index.json found in {}",
                root.display()
            )));
        }

        let mut shards = Vec::with_capacity(found.len());
        let mut tensor_to_shard = HashMap::new();
        for (idx, path) in found.into_iter().enumerate() {
            let shard = SafetensorsShard::open(&path)?;
            for name in shard.tensor_names() {
                tensor_to_shard.insert(name.to_string(), idx);
            }
            let file_name = shard.name().to_string();
            shards.push(LazyShardSlot::new_loaded(file_name, path, shard));
        }

        Ok(Self {
            model_dir: root.to_path_buf(),
            shards,
            tensor_to_shard,
            index_metadata: BTreeMap::new(),
        })
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn tensor_count(&self) -> usize {
        self.tensor_to_shard.len()
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Number of `.safetensors` shards that have actually been lazily mmapped so far.
    pub fn loaded_shard_count(&self) -> usize {
        self.shards.iter().filter(|s| s.is_loaded()).count()
    }

    pub fn index_metadata(&self) -> &BTreeMap<String, String> {
        &self.index_metadata
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensor_to_shard.contains_key(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensor_to_shard.keys().map(String::as_str)
    }

    /// Return the first candidate tensor name that exists in this checkpoint.
    pub fn resolve_first_present(&self, candidates: &[&str]) -> Option<String> {
        candidates
            .iter()
            .find(|&&c| self.has_tensor(c))
            .map(|&c| c.to_string())
    }

    /// Lazily mmap the owning shard (if not yet mapped) and return tensor metadata.
    pub fn tensor_meta(&self, name: &str) -> Option<TensorMeta> {
        let &shard_idx = self.tensor_to_shard.get(name)?;
        let shard = self.shards[shard_idx].get_or_open().ok()?;
        shard.tensor_meta(name).cloned()
    }

    /// Zero-copy borrowed byte slice directly into the lazily memory-mapped shard.
    pub fn read_tensor_bytes(&self, name: &str) -> Result<(&[u8], TensorMeta)> {
        let &shard_idx = self.tensor_to_shard.get(name).ok_or_else(|| {
            Sm75Error::Loader(format!("tensor '{name}' not found in checkpoint"))
        })?;
        let shard = self.shards[shard_idx].get_or_open()?;
        let view = shard.tensor_view(name)?;
        Ok((view.as_bytes(), view.meta.clone()))
    }

    /// Zero-copy borrowed byte slice + `SafeDType` without cloning `TensorMeta`.
    pub fn read_tensor_bytes_ref(&self, name: &str) -> Result<(&[u8], SafeDType)> {
        let &shard_idx = self.tensor_to_shard.get(name).ok_or_else(|| {
            Sm75Error::Loader(format!("tensor '{name}' not found in checkpoint"))
        })?;
        let shard = self.shards[shard_idx].get_or_open()?;
        let view = shard.tensor_view(name)?;
        Ok((view.as_bytes(), view.meta.dtype))
    }

    /// Resolve a tensor into a [`PrefetchTensorRequest`] for [`BoundedLayerRawPrefetch`].
    pub fn resolve_prefetch_request(&self, name: &str) -> Result<PrefetchTensorRequest> {
        let &file_idx = self.tensor_to_shard.get(name).ok_or_else(|| {
            Sm75Error::Loader(format!("tensor '{name}' not found in checkpoint"))
        })?;
        let slot = &self.shards[file_idx];
        let shard = slot.get_or_open()?;
        let meta = shard.tensor_meta(name).ok_or_else(|| {
            Sm75Error::Loader(format!("tensor '{name}' missing in shard '{}'", slot.file_name))
        })?;
        let (file_offset, byte_len, dtype) = shard.tensor_file_range(name)?;
        Ok(PrefetchTensorRequest {
            name: name.to_string(),
            path: slot.path.clone(),
            file_offset: file_offset as u64,
            byte_len,
            dtype,
            shape: meta.shape.clone(),
        })
    }

    /// Resolve all present tensors from `names` into [`PrefetchTensorRequest`]s (skipping absent
    /// optional tensors without failing).
    pub fn resolve_prefetch_requests_present(&self, names: &[String]) -> Vec<PrefetchTensorRequest> {
        let mut out = Vec::with_capacity(names.len());
        for name in names {
            if self.has_tensor(name) {
                if let Ok(req) = self.resolve_prefetch_request(name) {
                    out.push(req);
                }
            }
        }
        out
    }

    /// Read tensor bytes from a [`PrefetchedLayerRaw`] payload in O(1) if present,
    /// falling back transparently to `self.read_tensor_bytes(name)` when prefetch was denied or omitted.
    pub fn read_tensor_bytes_with_prefetch<'a>(
        &'a self,
        name: &str,
        prefetched: Option<&'a PrefetchedLayerRaw>,
    ) -> Result<(&'a [u8], SafeDType, Vec<usize>)> {
        if let Some(pf) = prefetched {
            if let Some(t) = pf.get(name) {
                return Ok((t.bytes.as_slice(), t.dtype, t.shape.clone()));
            }
        }
        let (raw, meta) = self.read_tensor_bytes(name)?;
        Ok((raw, meta.dtype, meta.shape))
    }

    /// Parallel batch conversion of multiple tensors to FP16 via Rayon (used by Vision ViT host loaders).
    pub fn read_tensors_as_f16_parallel(&self, names: &[String]) -> Result<Vec<(Vec<u16>, Vec<usize>)>> {
        let _ = self.prefetch_shards_for_tensors(names)?;
        names
            .par_iter()
            .map(|name| self.read_tensor_as_f16(name))
            .collect()
    }

    /// Resolve a tensor once at startup into `(file_idx, file_byte_offset, byte_len, dtype)`,
    /// eagerly opening its owning shard so subsequent `shard_bytes_at(file_idx, offset, len)`
    /// calls perform zero HashMap lookups, zero `TensorMeta` clones, and zero heap allocations.
    pub fn resolve_shard_view(&self, name: &str) -> Result<(usize, usize, usize, SafeDType)> {
        let &file_idx = self.tensor_to_shard.get(name).ok_or_else(|| {
            Sm75Error::Loader(format!("tensor '{name}' not found in checkpoint"))
        })?;
        let shard = self.shards[file_idx].get_or_open()?;
        let (file_offset, byte_len, dtype) = shard.tensor_file_range(name)?;
        Ok((file_idx, file_offset, byte_len, dtype))
    }

    /// Zero-alloc O(1) borrowed slice into an already-opened shard resolved via `resolve_shard_view`.
    #[inline]
    pub fn shard_bytes_at(&self, file_idx: usize, offset: usize, len: usize) -> &[u8] {
        let Some(slot) = self.shards.get(file_idx) else {
            return &[];
        };
        let Some(shard) = slot.shard.get() else {
            return &[];
        };
        let raw = shard.raw_file_bytes();
        match offset.checked_add(len) {
            Some(end) if end <= raw.len() => &raw[offset..end],
            _ => &[],
        }
    }

    /// Return the filesystem path of shard `file_idx` (for bounded positional `pread` loaders).
    #[inline]
    pub fn shard_file_path(&self, file_idx: usize) -> Option<&Path> {
        self.shards.get(file_idx).map(|slot| slot.path.as_path())
    }

    /// Advise the OS kernel to drop cached pages for all currently-mmapped shards (after GPU load).
    pub fn advise_dontneed_loaded_shards(&self) {
        for slot in &self.shards {
            if let Some(shard) = slot.shard.get() {
                shard.advise_dontneed();
            }
        }
    }

    /// Advise random access on a specific opened shard (avoids wasteful readahead on fallback mmap PLE).
    pub fn advise_random_shard(&self, file_idx: usize) {
        if let Some(shard) = self.shards.get(file_idx).and_then(|s| s.shard.get()) {
            shard.advise_random();
        }
    }

    /// Advise sequential access on a specific opened shard before bulk copy into resident RAM.
    pub fn advise_sequential_shard(&self, file_idx: usize) {
        if let Some(shard) = self.shards.get(file_idx).and_then(|s| s.shard.get()) {
            shard.advise_sequential();
        }
    }

    /// Resolve a tensor once at startup into a raw immutable pointer + length backed by this
    /// inspector's `OnceLock<SafetensorsShard>` mmap.
    pub fn resolve_raw_tensor_slice(&self, name: &str) -> Result<RawTensorSlice> {
        let &shard_idx = self.tensor_to_shard.get(name).ok_or_else(|| {
            Sm75Error::Loader(format!("tensor '{name}' not found in checkpoint"))
        })?;
        let shard = self.shards[shard_idx].get_or_open()?;
        let view = shard.tensor_view(name)?;
        let bytes = view.as_bytes();
        Ok(RawTensorSlice {
            data: bytes.as_ptr(),
            len: bytes.len(),
            dtype: view.meta.dtype,
            shape: view.meta.shape.clone(),
        })
    }

    /// Read a BF16, F16, or F32 tensor as IEEE-754 finite-clamped FP16 bit patterns (`Vec<u16>`).
    pub fn read_tensor_as_f16(&self, name: &str) -> Result<(Vec<u16>, Vec<usize>)> {
        let (raw, meta) = self.read_tensor_bytes(name)?;
        let data = convert_raw_bytes_to_f16(name, raw, meta.dtype)?;
        Ok((data, meta.shape))
    }

    /// Read only the first `max_rows` outer rows of a 2D+ tensor as FP16 without decoding
    /// the entire tensor (e.g., reads 32 KiB for 8 rows of `[248320, 2048]` `embed_tokens`).
    pub fn read_tensor_rows_as_f16(
        &self,
        name: &str,
        max_rows: usize,
    ) -> Result<(Vec<u16>, Vec<usize>)> {
        let (raw, meta) = self.read_tensor_bytes(name)?;
        if meta.shape.is_empty() {
            return Err(Sm75Error::Loader(format!(
                "tensor '{name}' is scalar; cannot slice rows"
            )));
        }
        let rows = meta.shape[0].min(max_rows);
        let row_elems: usize = meta.shape[1..]
            .iter()
            .copied()
            .fold(1usize, |acc, d| acc.saturating_mul(d));
        let elem_bytes = meta.dtype.element_bytes();
        let slice_bytes = rows
            .checked_mul(row_elems)
            .and_then(|n| n.checked_mul(elem_bytes))
            .ok_or_else(|| Sm75Error::Loader(format!("row slice overflow for tensor '{name}'")))?;
        if slice_bytes > raw.len() {
            return Err(Sm75Error::Loader(format!(
                "row slice ({slice_bytes} B) exceeds tensor '{name}' ({} B)",
                raw.len()
            )));
        }
        let data = convert_raw_bytes_to_f16(name, &raw[..slice_bytes], meta.dtype)?;
        let mut out_shape = meta.shape.clone();
        out_shape[0] = rows;
        Ok((data, out_shape))
    }

    /// Read a BF16, F16, or F32 tensor as FP32 values (`Vec<f32>`).
    pub fn read_tensor_as_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (raw, meta) = self.read_tensor_bytes(name)?;
        let data = match meta.dtype {
            SafeDType::F32 => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            SafeDType::BF16 => bf16_bytes_to_f32(raw),
            SafeDType::F16 => f16_bytes_to_f32(raw),
            other => {
                return Err(Sm75Error::Loader(format!(
                    "tensor '{name}' has dtype {:?}, expected F32/BF16/F16",
                    other
                )));
            }
        };
        Ok((data, meta.shape))
    }

    /// Read an F32, BF16, F16, or F8E4M3 tensor as FP32 values (`Vec<f32>`).
    pub fn read_tensor_as_f32_any(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (raw, meta) = self.read_tensor_bytes(name)?;
        let data = match meta.dtype {
            SafeDType::F32 | SafeDType::BF16 | SafeDType::F16 | SafeDType::F8E4M3 => {
                decode_scale_bytes_to_f32(raw, meta.dtype, name)?
            }
            other => {
                return Err(Sm75Error::Loader(format!(
                    "tensor '{name}' has dtype {other:?}, expected F32/BF16/F16/F8E4M3"
                )));
            }
        };
        Ok((data, meta.shape))
    }

    /// Read `config.json` from the checkpoint directory if present.
    pub fn read_config_json(&self) -> Result<Option<String>> {
        let p = self.model_dir.join("config.json");
        if p.is_file() {
            Ok(Some(std::fs::read_to_string(p)?))
        } else {
            Ok(None)
        }
    }

    /// Read `hf_quant_config.json` from the checkpoint directory if present.
    pub fn read_hf_quant_config_json(&self) -> Result<Option<String>> {
        let p = self.model_dir.join("hf_quant_config.json");
        if p.is_file() {
            Ok(Some(std::fs::read_to_string(p)?))
        } else {
            Ok(None)
        }
    }

    /// Detect checkpoint family and load the matching `ModeloptMixedRecipe` + FP8 block size.
    pub fn load_recipe(&self) -> Result<(ModeloptMixedRecipe, (usize, usize))> {
        let det = self.detect_model_arch();
        let cfg = self.read_config_json()?;
        let hf_q = self.read_hf_quant_config_json()?;
        let recipe = ModeloptMixedRecipe::from_json_strs_for_checkpoint(
            cfg.as_deref(),
            hf_q.as_deref(),
            det.kind,
        )?;
        let block = ModeloptMixedRecipe::parse_fp8_block_size(cfg.as_deref(), hf_q.as_deref());
        Ok((recipe, block))
    }

    /// Resolve the companion scale tensor name for an FP8 weight tensor (`weight_scale_inv` first,
    /// then `weight_scale`, then `scale_inv`).
    pub fn resolve_fp8_scale_name(&self, weight_name: &str) -> Option<String> {
        let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
        let c0 = format!("{stem}.weight_scale_inv");
        if self.has_tensor(&c0) {
            return Some(c0);
        }
        let c1 = format!("{stem}.weight_scale");
        if self.has_tensor(&c1) {
            return Some(c1);
        }
        let c2 = format!("{stem}.scale_inv");
        if self.has_tensor(&c2) {
            return Some(c2);
        }
        None
    }

    /// Open (lazily mmap) all shards owning the listed tensor names in parallel.
    pub fn prefetch_shards_for_tensors(&self, names: &[String]) -> Result<usize> {
        let mut shard_ids: BTreeSet<usize> = BTreeSet::new();
        for name in names {
            if let Some(&idx) = self.tensor_to_shard.get(name) {
                shard_ids.insert(idx);
            }
        }
        let ids: Vec<usize> = shard_ids.into_iter().collect();
        ids.par_iter().try_for_each(|&idx| {
            self.shards[idx].get_or_open().map(|_| ())
        })?;
        Ok(ids.len())
    }

    /// Load a checkpoint-native NVFP4 (`group_size=16`) linear projection and transform its
    /// `weight_scale` into SM75 Humming 8x8 block-transposed layout.
    pub fn read_nvfp4_linear_bundle(&self, weight_or_stem: &str) -> Result<Nvfp4WeightBundle> {
        let stem = weight_or_stem
            .strip_suffix(".weight")
            .unwrap_or(weight_or_stem);
        let w_name = format!("{stem}.weight");
        let s_name = format!("{stem}.weight_scale");
        let s2_name = format!("{stem}.weight_scale_2");
        let in_s_name = format!("{stem}.input_scale");

        let (w_bytes, w_meta) = self.read_tensor_bytes(&w_name)?;
        if w_meta.shape.len() != 2 {
            return Err(Sm75Error::InvalidConfig(format!(
                "{w_name}: expected 2D NVFP4 packed weight, got shape {:?}",
                w_meta.shape
            )));
        }
        if w_meta.dtype != SafeDType::U8 {
            return Err(Sm75Error::InvalidConfig(format!(
                "{w_name}: expected U8 NVFP4 packed weight, got {:?}",
                w_meta.dtype
            )));
        }
        let shape_n = w_meta.shape[0];
        let shape_k = w_meta.shape[1] * 2;
        if shape_k % 16 != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "{w_name}: NVFP4 shape_k={shape_k} must be divisible by 16"
            )));
        }
        let num_groups_k = shape_k / 16;

        let (s_bytes, s_meta) = self.read_tensor_bytes(&s_name)?;
        if !matches!(s_meta.dtype, SafeDType::F8E4M3 | SafeDType::U8) {
            return Err(Sm75Error::InvalidConfig(format!(
                "{s_name}: expected F8E4M3/U8 NVFP4 weight_scale, got {:?}",
                s_meta.dtype
            )));
        }
        let weight_scale_humming =
            transform_humming_nvfp4_weight_scale(s_bytes, shape_n, num_groups_k)?;

        let (s2_vals, _) = self.read_tensor_as_f32_any(&s2_name)?;
        if s2_vals.len() != 1 || !s2_vals[0].is_finite() {
            return Err(Sm75Error::InvalidConfig(format!(
                "{s2_name}: expected finite scalar weight_scale_2, got {s2_vals:?}"
            )));
        }
        let input_scale = if self.has_tensor(&in_s_name) {
            let (in_vals, _) = self.read_tensor_as_f32_any(&in_s_name)?;
            if in_vals.len() == 1 && in_vals[0].is_finite() {
                Some(in_vals[0])
            } else {
                None
            }
        } else {
            None
        };

        Ok(Nvfp4WeightBundle {
            weight_packed: w_bytes.to_vec(),
            weight_scale_humming,
            weight_scale_2: s2_vals[0],
            input_scale,
            shape_n,
            shape_k,
        })
    }

    /// Read a BF16/FP16/FP8 dense (or explicitly enabled FP8 routed expert) linear weight
    /// and convert to Humming flat INT8 Group128 with `SQNR >= sqnr_min_db` gating and
    /// structured fallback logging.
    #[allow(clippy::too_many_arguments)]
    pub fn read_linear_as_int8_g128_or_fallback(
        &self,
        weight_name: &str,
        bs_humming_layout: bool,
        sqnr_min_db: f32,
        default_fp8_block: (usize, usize),
        allow_fp8_expert: bool,
    ) -> Result<(QuantConversionOutcome, Int8ConversionAudit)> {
        let (w_bytes, w_meta) = self.read_tensor_bytes(weight_name)?;
        if w_meta.shape.len() != 2 {
            return Err(Sm75Error::InvalidConfig(format!(
                "{weight_name}: expected 2D linear weight, got shape {:?}",
                w_meta.shape
            )));
        }
        let (n, k) = (w_meta.shape[0], w_meta.shape[1]);
        let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
        // Never allow NVFP4 tensors (weight_scale_2 present) into INT8 conversion.
        if self.has_tensor(&format!("{stem}.weight_scale_2")) {
            return quantize_raw_with_sqnr_gate(
                weight_name,
                w_bytes,
                SafeDType::U8,
                None,
                n,
                k,
                default_fp8_block,
                bs_humming_layout,
                sqnr_min_db,
                false,
            );
        }
        let scale_owned = if w_meta.dtype == SafeDType::F8E4M3 {
            if let Some(s_name) = self.resolve_fp8_scale_name(weight_name) {
                Some(self.read_tensor_bytes(&s_name)?)
            } else {
                None
            }
        } else {
            None
        };
        let scale_ref = scale_owned
            .as_ref()
            .map(|(b, m)| (*b, m.dtype, m.shape.as_slice()));
        quantize_raw_with_sqnr_gate(
            weight_name,
            w_bytes,
            w_meta.dtype,
            scale_ref,
            n,
            k,
            default_fp8_block,
            bs_humming_layout,
            sqnr_min_db,
            allow_fp8_expert,
        )
    }

    /// Parallel load + FP8 `128x128` block-scale -> SM75 Humming flat INT8 `[E, K/16, N, 16]`
    /// conversion for one projection (`gate_proj`, `up_proj`, or `down_proj`) across `expert_ids`.
    /// Pre-opens owning shards once before Rayon fan-out to avoid duplicate mmap races.
    #[allow(clippy::too_many_arguments)]
    pub fn load_fp8_expert_bank_int8_g128(
        &self,
        layer_experts_prefix: &str,
        proj_name: &str,
        expert_ids: &[usize],
        default_block: (usize, usize),
        bs_humming_layout: bool,
        sqnr_min_db: f32,
    ) -> Result<QuantInt8ExpertBank> {
        self.load_fp8_expert_bank_int8_g128_with_prefetch(
            layer_experts_prefix,
            proj_name,
            expert_ids,
            default_block,
            bs_humming_layout,
            sqnr_min_db,
            None,
        )
    }

    /// Prefetch-aware variant of [`Self::load_fp8_expert_bank_int8_g128`]: consumes raw FP8
    /// weights & scales directly from `prefetched` (`BoundedLayerRawPrefetch`) when present,
    /// transparently falling back to lazy mmap reads only for tensors not in `prefetched`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_fp8_expert_bank_int8_g128_with_prefetch(
        &self,
        layer_experts_prefix: &str,
        proj_name: &str,
        expert_ids: &[usize],
        default_block: (usize, usize),
        bs_humming_layout: bool,
        sqnr_min_db: f32,
        prefetched: Option<&PrefetchedLayerRaw>,
    ) -> Result<QuantInt8ExpertBank> {
        if expert_ids.is_empty() {
            return Err(Sm75Error::InvalidConfig(format!(
                "load_fp8_expert_bank_int8_g128({layer_experts_prefix}.{proj_name}): empty expert_ids"
            )));
        }
        let mut w_names = Vec::with_capacity(expert_ids.len());
        let mut s_names = Vec::with_capacity(expert_ids.len());
        let mut missing_from_pf = Vec::new();
        for &eid in expert_ids {
            let wn = format!("{layer_experts_prefix}.{eid}.{proj_name}.weight");
            let sn = self.resolve_fp8_scale_name(&wn).ok_or_else(|| {
                Sm75Error::Loader(format!(
                    "FP8 expert weight '{wn}' missing companion weight_scale_inv/weight_scale"
                ))
            })?;
            if !prefetched.is_some_and(|pf| pf.contains(&wn)) {
                missing_from_pf.push(wn.clone());
            }
            if !prefetched.is_some_and(|pf| pf.contains(&sn)) {
                missing_from_pf.push(sn.clone());
            }
            w_names.push(wn);
            s_names.push(sn);
        }
        // Only open mmap shards for tensors not already resident in `prefetched`.
        if !missing_from_pf.is_empty() {
            let _ = self.prefetch_shards_for_tensors(&missing_from_pf)?;
        }

        let (n, k) = if let Some(t) = prefetched.and_then(|pf| pf.get(&w_names[0])) {
            if t.shape.len() != 2 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "{}: expected 2D FP8 expert weight, got {:?}",
                    w_names[0], t.shape
                )));
            }
            (t.shape[0], t.shape[1])
        } else {
            let first_meta = self.tensor_meta(&w_names[0]).ok_or_else(|| {
                Sm75Error::Loader(format!("missing expert weight '{}'", w_names[0]))
            })?;
            if first_meta.shape.len() != 2 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "{}: expected 2D FP8 expert weight, got {:?}",
                    w_names[0], first_meta.shape
                )));
            }
            (first_meta.shape[0], first_meta.shape[1])
        };

        let mut sources_meta = Vec::with_capacity(expert_ids.len());
        for i in 0..expert_ids.len() {
            let (wb, w_dtype, w_shape) =
                self.read_tensor_bytes_with_prefetch(&w_names[i], prefetched)?;
            if w_dtype != SafeDType::F8E4M3 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "{}: expected F8E4M3 expert weight, got {:?}",
                    w_names[i], w_dtype
                )));
            }
            if w_shape.len() != 2 || w_shape[0] != n || w_shape[1] != k {
                return Err(Sm75Error::InvalidConfig(format!(
                    "{}: inconsistent expert shape {:?} vs [{n}, {k}]",
                    w_names[i], w_shape
                )));
            }
            if should_never_quantize_fp8_expert(&w_names[i], w_dtype, true, n, k) {
                return Err(Sm75Error::InvalidConfig(format!(
                    "{}: blocked by should_never_quantize_fp8_expert (shape=[{n}, {k}], dtype={:?})",
                    w_names[i], w_dtype
                )));
            }
            let (sb, s_dtype, s_shape) =
                self.read_tensor_bytes_with_prefetch(&s_names[i], prefetched)?;
            sources_meta.push((expert_ids[i], w_names[i].as_str(), wb, sb, s_dtype, s_shape));
        }

        let sources: Vec<Fp8ExpertSource<'_>> = sources_meta
            .iter()
            .map(|(eid, name, wb, sb, sd, ss)| Fp8ExpertSource {
                expert_id: *eid,
                name: *name,
                weight_fp8: *wb,
                scale_inv_bytes: *sb,
                scale_dtype: *sd,
                scale_shape: ss.as_slice(),
            })
            .collect();

        quantize_fp8_expert_bank_to_int8_g128_flat(
            &sources,
            n,
            k,
            default_block,
            bs_humming_layout,
            sqnr_min_db,
        )
    }

    /// Inspect checkpoint tensor names & key metadata lazily to detect Qwen4-NVFP4,
    /// Qwen4-FP8, Qwen3.8-FP8, or Qwen3.8-NVFP4 and validate layer/expert/PLE/ViT coverage.
    pub fn detect_model_arch(&self) -> DetectedCheckpoint {
        let lm_prefix = if self.has_tensor("model.language_model.embed_tokens.weight")
            || self
                .tensor_names()
                .any(|n| n.starts_with("model.language_model.layers."))
        {
            "model.language_model.".to_string()
        } else {
            "model.".to_string()
        };

        let visual_prefix = if self
            .tensor_names()
            .any(|n| n.starts_with("model.visual."))
        {
            Some("model.visual.".to_string())
        } else if self.tensor_names().any(|n| n.starts_with("visual.")) {
            Some("visual.".to_string())
        } else if self
            .tensor_names()
            .any(|n| n.starts_with("model.vision_tower."))
        {
            Some("model.vision_tower.".to_string())
        } else if self.tensor_names().any(|n| n.starts_with("vision_tower.")) {
            Some("vision_tower.".to_string())
        } else {
            None
        };

        let mtp_prefix = if self
            .tensor_names()
            .any(|n| n.starts_with("model.language_model.mtp.layers.0."))
        {
            Some("model.language_model.mtp.".to_string())
        } else if self
            .tensor_names()
            .any(|n| n.starts_with("model.mtp.layers.0."))
        {
            Some("model.mtp.".to_string())
        } else if self
            .tensor_names()
            .any(|n| n.starts_with("mtp.layers.0."))
        {
            Some("mtp.".to_string())
        } else if self.has_tensor("model.language_model.mtp.fc.weight") {
            Some("model.language_model.mtp.".to_string())
        } else if self.has_tensor("mtp.fc.weight") {
            Some("mtp.".to_string())
        } else {
            None
        };
        let has_mtp = mtp_prefix.is_some();

        let layers_prefix = format!("{lm_prefix}layers.");
        let mut all_layers: BTreeSet<usize> = BTreeSet::new();
        let mut gdn_layers: BTreeSet<usize> = BTreeSet::new();
        let mut attn_layers: BTreeSet<usize> = BTreeSet::new();
        let mut expert_ids: BTreeSet<usize> = BTreeSet::new();
        let mut ple_layers: BTreeSet<usize> = BTreeSet::new();
        let mut ple_shard_names: Vec<String> = Vec::new();
        let mut vision_blocks: BTreeSet<usize> = BTreeSet::new();

        for name in self.tensor_names() {
            if let Some(rest) = name.strip_prefix(&layers_prefix) {
                if let Some((idx_str, tail)) = rest.split_once('.') {
                    if let Ok(layer_idx) = idx_str.parse::<usize>() {
                        all_layers.insert(layer_idx);
                        if tail.starts_with("linear_attn.") {
                            gdn_layers.insert(layer_idx);
                        } else if tail.starts_with("self_attn.") {
                            attn_layers.insert(layer_idx);
                        }
                        if tail.starts_with("ple.") {
                            ple_layers.insert(layer_idx);
                            if tail.contains("ngram_embedding.shard_") && tail.ends_with(".weight")
                            {
                                ple_shard_names.push(name.to_string());
                            }
                        }
                        if let Some(exp_rest) = tail.strip_prefix("mlp.experts.") {
                            if let Some((exp_str, _)) = exp_rest.split_once('.') {
                                if let Ok(eid) = exp_str.parse::<usize>() {
                                    expert_ids.insert(eid);
                                }
                            }
                        }
                    }
                }
            }
            if let Some(ref vp) = visual_prefix {
                let blocks_prefix = format!("{vp}blocks.");
                let layers_vis_prefix = format!("{vp}layers.");
                if let Some(rest) = name
                    .strip_prefix(&blocks_prefix)
                    .or_else(|| name.strip_prefix(&layers_vis_prefix))
                {
                    if let Some((blk_str, _)) = rest.split_once('.') {
                        if let Ok(bidx) = blk_str.parse::<usize>() {
                            vision_blocks.insert(bidx);
                        }
                    }
                }
            }
        }

        let embed_name = format!("{lm_prefix}embed_tokens.weight");
        let lm_head_name = "lm_head.weight".to_string();
        let has_embed_tokens = self.has_tensor(&embed_name);
        let has_lm_head = self.has_tensor(&lm_head_name);

        let gdn_qkv_cand_a = format!("{lm_prefix}layers.0.linear_attn.in_proj_qkv.weight");
        let gdn_qkv_cand_b = format!("{lm_prefix}layers.0.linear_attn.in_proj_qkvz.weight");
        let gdn_qkv_base = if self.has_tensor(&gdn_qkv_cand_a) {
            format!("{lm_prefix}layers.0.linear_attn.in_proj_qkv")
        } else if self.has_tensor(&gdn_qkv_cand_b) {
            format!("{lm_prefix}layers.0.linear_attn.in_proj_qkvz")
        } else {
            format!("{lm_prefix}layers.0.linear_attn.in_proj_qkv")
        };
        let gdn_qkv_name = format!("{gdn_qkv_base}.weight");
        let gdn_alog_name = format!("{lm_prefix}layers.0.linear_attn.A_log");
        let gdn_dt_name = format!("{lm_prefix}layers.0.linear_attn.dt_bias");
        let has_gdn_layer0 = self.has_tensor(&gdn_qkv_name) && self.has_tensor(&gdn_alog_name);

        let hc_norm_name = format!("{lm_prefix}layers.0.attn_hyper_connection.hc_norm.weight");
        let hc_down_name =
            format!("{lm_prefix}layers.0.attn_hyper_connection.input_mix_weight_down.weight");
        let hc_up_name =
            format!("{lm_prefix}layers.0.attn_hyper_connection.input_mix_weight_up.weight");
        let hc_inj_name =
            format!("{lm_prefix}layers.0.attn_hyper_connection.block_inject_weight.weight");
        let has_hc_gated_residual = self.has_tensor(&hc_norm_name)
            && self.has_tensor(&hc_down_name)
            && self.has_tensor(&hc_up_name)
            && self.has_tensor(&hc_inj_name);

        let moe_gate_name = format!("{lm_prefix}layers.0.mlp.gate.weight");
        let moe_exp0_gate_name = format!("{lm_prefix}layers.0.mlp.experts.0.gate_proj.weight");
        let moe_exp0_gate_s2 =
            format!("{lm_prefix}layers.0.mlp.experts.0.gate_proj.weight_scale_2");
        let moe_exp0_gate_sinv =
            format!("{lm_prefix}layers.0.mlp.experts.0.gate_proj.weight_scale_inv");
        let has_moe_experts = !expert_ids.is_empty() || self.has_tensor(&moe_exp0_gate_name);

        let qsa_q_name = format!("{lm_prefix}layers.3.self_attn.q_proj.weight");
        let qsa_idx_cand_a = format!("{lm_prefix}layers.3.self_attn.index_qk_proj.weight");
        let qsa_idx_cand_b = format!("{lm_prefix}layers.3.self_attn.indexer.index_qk_proj.weight");
        let qsa_idx_name = if self.has_tensor(&qsa_idx_cand_a) {
            Some(qsa_idx_cand_a.clone())
        } else if self.has_tensor(&qsa_idx_cand_b) {
            Some(qsa_idx_cand_b.clone())
        } else {
            None
        };
        let has_qsa_layer3 = self.has_tensor(&qsa_q_name) && qsa_idx_name.is_some();

        let ple_layer_index = ple_layers.iter().next().copied();
        let has_ple_layer = ple_layer_index.is_some();
        ple_shard_names.sort();

        // Compute exact PLE Engram total bytes from shard metadata (reads headers only, zero data faults).
        let mut ple_engram_total_bytes = 0u64;
        for name in &ple_shard_names {
            if let Some(meta) = self.tensor_meta(name) {
                ple_engram_total_bytes = ple_engram_total_bytes.saturating_add(meta.byte_len() as u64);
            }
        }

        let moe_weight_dtype = self.tensor_meta(&moe_exp0_gate_name).map(|m| m.dtype);
        let dense_probe_name = if self.has_tensor(&gdn_qkv_name) {
            gdn_qkv_name.clone()
        } else {
            format!("{lm_prefix}layers.0.mlp.gate_proj.weight")
        };
        let dense_weight_dtype = self.tensor_meta(&dense_probe_name).map(|m| m.dtype);

        let dense_s2_name = format!("{gdn_qkv_base}.weight_scale_2");
        let dense_sinv_name = format!("{gdn_qkv_base}.weight_scale_inv");
        let mlp0_gate_base = format!("{lm_prefix}layers.0.mlp.gate_proj");
        let mlp0_gate_w = format!("{mlp0_gate_base}.weight");
        let mlp0_gate_s = format!("{mlp0_gate_base}.weight_scale");
        let mlp0_gate_s2 = format!("{mlp0_gate_base}.weight_scale_2");
        let mlp0_gate_sinv = format!("{mlp0_gate_base}.weight_scale_inv");
        let mlp0_gate_dtype = self.tensor_meta(&mlp0_gate_w).map(|m| m.dtype);
        let lm_head_s2_name = "lm_head.weight_scale_2".to_string();

        // Check `config.json` hints for Muse-Glimmer NVFP4 (`modelopt` + `NVFP4` / `W4A16_NVFP4`)
        // and DSparkDraftModel (`model_type="qwen3"`, 5L full_attention).
        let cfg_text = self.read_config_json().ok().flatten();
        let hf_quant_text = self.read_hf_quant_config_json().ok().flatten();
        let (is_muse_model, is_muse_modelopt_nvfp4) =
            parse_muse_config_flags(cfg_text.as_deref(), hf_quant_text.as_deref());
        let muse_gate_proj_name =
            "model.language_model.layers.0.self_attn.gate_proj.weight".to_string();
        let has_muse_gate_proj = self.has_tensor(&muse_gate_proj_name);
        let cfg_is_dspark = cfg_text
            .as_deref()
            .map(|raw| {
                let low = raw.to_ascii_lowercase();
                low.contains("dsparkdraftmodel") || low.contains("\"dspark\"")
            })
            .unwrap_or(false);
        let has_dspark_keys = self.tensor_names().any(|n| {
            let low = n.to_ascii_lowercase();
            low.contains("dspark") || low.contains("markov") || low.contains("confidence_head")
        });
        let l0_self_q_name = format!("{lm_prefix}layers.0.self_attn.q_proj.weight");
        let l0_self_k_name = format!("{lm_prefix}layers.0.self_attn.k_proj.weight");
        let l0_self_q_shape = self.tensor_meta(&l0_self_q_name).map(|m| m.shape.clone());
        let l0_self_k_shape = self.tensor_meta(&l0_self_k_name).map(|m| m.shape.clone());
        let looks_like_qwen38_dspark = all_layers.len() == 5
            && gdn_layers.is_empty()
            && attn_layers.len() == 5
            && l0_self_q_shape.as_deref() == Some(&[4096, 5120][..])
            && l0_self_k_shape.as_deref() == Some(&[1024, 5120][..]);

        // NOTE: In `Qwen3.8-27B-NVFP4` (`modelopt MIXED_PRECISION`), `linear_attn.*` and
        // `self_attn.*` are FP8 while `mlp.{gate,up,down}_proj` and `lm_head` are NVFP4!
        // Always check BOTH `gdn_qkv` AND `mlp.gate_proj` / `lm_head` before picking Qwen38Fp8.
        let has_dense_nvfp4 = self.has_tensor(&dense_s2_name)
            || dense_weight_dtype == Some(SafeDType::U8)
            || self.has_tensor(&mlp0_gate_s2)
            || mlp0_gate_dtype == Some(SafeDType::U8)
            || self.has_tensor(&lm_head_s2_name);
        let has_dense_fp8 = self.has_tensor(&dense_sinv_name)
            || dense_weight_dtype == Some(SafeDType::F8E4M3)
            || mlp0_gate_dtype == Some(SafeDType::F8E4M3);

        let kind = if is_muse_model {
            if is_muse_modelopt_nvfp4 && has_muse_gate_proj {
                CheckpointKind::MuseGlimmerNvfp4
            } else if !is_muse_modelopt_nvfp4 {
                tracing::warn!(
                    model_dir = %self.model_dir.display(),
                    "Detected Muse-Glimmer checkpoint, but only ModelOpt MIXED_PRECISION NVFP4 checkpoints are supported in Phase 1; non-NVFP4 variants (FP8/INT4/BF16) are reserved for Phase 2."
                );
                CheckpointKind::Unknown
            } else {
                tracing::warn!(
                    model_dir = %self.model_dir.display(),
                    missing = %muse_gate_proj_name,
                    "Detected Muse-Glimmer ModelOpt NVFP4 config, but required attention gate tensor is missing."
                );
                CheckpointKind::Unknown
            }
        } else if has_moe_experts || has_hc_gated_residual {
            if self.has_tensor(&moe_exp0_gate_s2) || moe_weight_dtype == Some(SafeDType::U8) {
                CheckpointKind::Qwen4Nvfp4
            } else if self.has_tensor(&moe_exp0_gate_sinv)
                || moe_weight_dtype == Some(SafeDType::F8E4M3)
            {
                CheckpointKind::Qwen4Fp8
            } else {
                CheckpointKind::Unknown
            }
        } else if has_gdn_layer0 {
            if has_dense_nvfp4 {
                CheckpointKind::Qwen38Nvfp4
            } else if has_dense_fp8 {
                CheckpointKind::Qwen38Fp8
            } else {
                CheckpointKind::Unknown
            }
        } else if !attn_layers.is_empty()
            && (cfg_is_dspark || has_dspark_keys || looks_like_qwen38_dspark)
        {
            CheckpointKind::DSparkDraft
        } else {
            CheckpointKind::Unknown
        };

        let mut has_vision_encoder = false;
        let mut vision_pos_embed_shape = None;
        let mut vis_pos_name = None;
        let mut vis_blk0_qkv = None;
        if let Some(ref vp) = visual_prefix {
            if vp.ends_with("vision_tower.") {
                let layer0_prefix = format!("{vp}layers.0.");
                let patch_prefix = format!("{vp}patch_embedder.");
                has_vision_encoder = self
                    .tensor_names()
                    .any(|n| n.starts_with(&layer0_prefix) || n.starts_with(&patch_prefix));
                let pos_n = format!("{vp}pos_embed.weight");
                if let Some(meta) = self.tensor_meta(&pos_n) {
                    vision_pos_embed_shape = Some(meta.shape.clone());
                    vis_pos_name = Some(pos_n);
                }
            } else {
                let pos_n = format!("{vp}pos_embed.weight");
                let qkv_n = format!("{vp}blocks.0.attn.qkv.weight");
                if let Some(meta) = self.tensor_meta(&pos_n) {
                    vision_pos_embed_shape = Some(meta.shape.clone());
                    has_vision_encoder = self.has_tensor(&qkv_n) || !vision_blocks.is_empty();
                }
                vis_pos_name = Some(pos_n);
                vis_blk0_qkv = Some(qkv_n);
            }
        }

        // Build structured `RealLayerBindingSummary`.
        let mut summary = RealLayerBindingSummary::default();
        let mut extra_missing: Vec<String> = Vec::new();
        let mut check_tensor = |role: &str, name: &str, required: bool| {
            if let Some(meta) = self.tensor_meta(name) {
                summary.verified_key_tensors.push(TensorCheckRecord {
                    logical_role: role.to_string(),
                    name: name.to_string(),
                    present: true,
                    dtype: Some(meta.dtype),
                    shape: meta.shape.clone(),
                    byte_len: meta.byte_len(),
                });
            } else {
                summary.verified_key_tensors.push(TensorCheckRecord {
                    logical_role: role.to_string(),
                    name: name.to_string(),
                    present: false,
                    dtype: None,
                    shape: Vec::new(),
                    byte_len: 0,
                });
                if required {
                    summary.missing_expected_tensors.push(name.to_string());
                }
            }
        };

        let is_dspark = kind == CheckpointKind::DSparkDraft;
        let is_muse_glimmer = kind == CheckpointKind::MuseGlimmerNvfp4;
        check_tensor("embed_tokens", &embed_name, !is_dspark);
        check_tensor("lm_head", &lm_head_name, false);
        if !is_dspark && !is_muse_model {
            check_tensor("layer0.gdn.in_proj_qkv", &gdn_qkv_name, true);
            check_tensor("layer0.gdn.A_log", &gdn_alog_name, true);
            check_tensor("layer0.gdn.dt_bias", &gdn_dt_name, true);
            check_tensor(
                "layer0.gdn.conv1d",
                &format!("{lm_prefix}layers.0.linear_attn.conv1d.weight"),
                true,
            );
            check_tensor(
                "layer0.gdn.out_proj",
                &format!("{lm_prefix}layers.0.linear_attn.out_proj.weight"),
                true,
            );
        }

        let is_qwen4 = matches!(kind, CheckpointKind::Qwen4Nvfp4 | CheckpointKind::Qwen4Fp8);
        if is_qwen4 {
            check_tensor("layer0.hc.attn.hc_norm", &hc_norm_name, true);
            check_tensor("layer0.hc.attn.down", &hc_down_name, true);
            check_tensor("layer0.hc.attn.up", &hc_up_name, true);
            check_tensor("layer0.hc.attn.block_inject", &hc_inj_name, true);
            check_tensor("layer0.moe.gate", &moe_gate_name, true);
            check_tensor("layer0.moe.expert0.gate_proj", &moe_exp0_gate_name, true);
            check_tensor(
                "layer0.moe.expert0.up_proj",
                &format!("{lm_prefix}layers.0.mlp.experts.0.up_proj.weight"),
                true,
            );
            check_tensor(
                "layer0.moe.expert0.down_proj",
                &format!("{lm_prefix}layers.0.mlp.experts.0.down_proj.weight"),
                true,
            );
            if kind == CheckpointKind::Qwen4Nvfp4 {
                check_tensor(
                    "layer0.moe.expert0.gate_proj.weight_scale",
                    &format!("{lm_prefix}layers.0.mlp.experts.0.gate_proj.weight_scale"),
                    true,
                );
                check_tensor(
                    "layer0.moe.expert0.gate_proj.weight_scale_2",
                    &moe_exp0_gate_s2,
                    true,
                );
            } else if kind == CheckpointKind::Qwen4Fp8 {
                check_tensor(
                    "layer0.moe.expert0.gate_proj.weight_scale_inv",
                    &moe_exp0_gate_sinv,
                    true,
                );
            }
            if let Some(ple_idx) = ple_layer_index {
                check_tensor(
                    "ple.conv1d",
                    &format!("{lm_prefix}layers.{ple_idx}.ple.conv1d.weight"),
                    true,
                );
                check_tensor(
                    "ple.key_proj",
                    &format!("{lm_prefix}layers.{ple_idx}.ple.key_proj.weight"),
                    true,
                );
                check_tensor(
                    "ple.value_proj",
                    &format!("{lm_prefix}layers.{ple_idx}.ple.value_proj.weight"),
                    true,
                );
                if let Some(first_shard) = ple_shard_names.first() {
                    check_tensor("ple.ngram_embedding.shard_sample", first_shard, false);
                }
            }
            check_tensor("layer3.qsa.q_proj", &qsa_q_name, true);
            check_tensor(
                "layer3.qsa.k_proj",
                &format!("{lm_prefix}layers.3.self_attn.k_proj.weight"),
                true,
            );
            check_tensor(
                "layer3.qsa.v_proj",
                &format!("{lm_prefix}layers.3.self_attn.v_proj.weight"),
                true,
            );
            check_tensor(
                "layer3.qsa.o_proj",
                &format!("{lm_prefix}layers.3.self_attn.o_proj.weight"),
                true,
            );
            let idx_name = qsa_idx_name.as_deref().unwrap_or(&qsa_idx_cand_a);
            check_tensor("layer3.qsa.index_qk_proj", idx_name, true);
        } else if matches!(kind, CheckpointKind::Qwen38Fp8 | CheckpointKind::Qwen38Nvfp4) {
            check_tensor(
                "layer0.input_layernorm",
                &format!("{lm_prefix}layers.0.input_layernorm.weight"),
                false,
            );
            check_tensor("layer0.mlp.gate_proj", &mlp0_gate_w, false);
            check_tensor("layer3.attn.q_proj", &qsa_q_name, false);
            if kind == CheckpointKind::Qwen38Fp8 {
                check_tensor("layer0.gdn.in_proj_qkv.weight_scale_inv", &dense_sinv_name, false);
                check_tensor("layer0.mlp.gate_proj.weight_scale_inv", &mlp0_gate_sinv, false);
            } else {
                check_tensor("layer0.mlp.gate_proj.weight_scale", &mlp0_gate_s, false);
                check_tensor("layer0.mlp.gate_proj.weight_scale_2", &mlp0_gate_s2, false);
                check_tensor("lm_head.weight_scale_2", &lm_head_s2_name, false);
            }
        } else if is_muse_glimmer {
            check_tensor("layer0.self_attn.gate_proj", &muse_gate_proj_name, true);
            check_tensor("layer0.self_attn.q_proj", &l0_self_q_name, false);
            check_tensor("layer0.self_attn.k_proj", &l0_self_k_name, false);
            check_tensor(
                "layer0.self_attn.v_proj",
                &format!("{lm_prefix}layers.0.self_attn.v_proj.weight"),
                false,
            );
            check_tensor(
                "layer0.self_attn.o_proj",
                &format!("{lm_prefix}layers.0.self_attn.o_proj.weight"),
                false,
            );
            check_tensor("layer0.mlp.gate_proj", &mlp0_gate_w, false);
            check_tensor("layer0.mlp.gate_proj.weight_scale", &mlp0_gate_s, false);
            check_tensor("layer0.mlp.gate_proj.weight_scale_2", &mlp0_gate_s2, false);
        } else if is_muse_model {
            if is_muse_modelopt_nvfp4 {
                check_tensor("layer0.self_attn.gate_proj", &muse_gate_proj_name, true);
            } else {
                // Phase 2 placeholder: surface readable error when non-NVFP4 Muse-Glimmer is loaded.
                extra_missing.push(
                    "unsupported_muse_glimmer_quant: only ModelOpt MIXED_PRECISION NVFP4 checkpoints are supported in Phase 1 (FP8/INT4/BF16 deferred to Phase 2)"
                        .to_string(),
                );
            }
        } else if is_dspark {
            check_tensor("layer0.self_attn.q_proj", &l0_self_q_name, true);
            check_tensor("layer0.self_attn.k_proj", &l0_self_k_name, true);
            check_tensor(
                "layer0.self_attn.v_proj",
                &format!("{lm_prefix}layers.0.self_attn.v_proj.weight"),
                true,
            );
            check_tensor(
                "layer0.self_attn.o_proj",
                &format!("{lm_prefix}layers.0.self_attn.o_proj.weight"),
                true,
            );
            check_tensor("layer0.mlp.gate_proj", &mlp0_gate_w, true);
            check_tensor(
                "layer0.mlp.down_proj",
                &format!("{lm_prefix}layers.0.mlp.down_proj.weight"),
                true,
            );
        }

        if let Some(ref pos_n) = vis_pos_name {
            check_tensor("visual.pos_embed", pos_n, false);
        }
        if let Some(ref qkv_n) = vis_blk0_qkv {
            check_tensor("visual.blocks.0.attn.qkv", qkv_n, false);
        }
        summary.missing_expected_tensors.extend(extra_missing);

        DetectedCheckpoint {
            kind,
            lm_prefix,
            visual_prefix,
            has_mtp,
            mtp_prefix,
            tensor_count: self.tensor_count(),
            shard_count: self.shard_count(),
            num_layers: all_layers.len(),
            num_gdn_layers: gdn_layers.len(),
            num_attn_layers: attn_layers.len(),
            num_experts: expert_ids.len(),
            ple_layer_index,
            ple_shard_count: ple_shard_names.len(),
            ple_engram_total_bytes,
            has_embed_tokens,
            has_lm_head,
            has_gdn_layer0,
            has_ple_layer,
            has_qsa_layer3,
            has_hc_gated_residual,
            has_moe_experts,
            moe_weight_dtype,
            dense_weight_dtype,
            has_vision_encoder,
            vision_block_count: vision_blocks.len(),
            vision_pos_embed_shape,
            layer_binding_summary: summary,
        }
    }
}

const AUDIO_TOWER_TENSOR_PREFIXES: &[&str] = &[
    "model.audio.",
    "audio_tower.",
    "model.audio_tower.",
    "thinker.audio_tower.",
    "audio_encoder.",
];

fn is_audio_tower_tensor_key(name: &str) -> bool {
    AUDIO_TOWER_TENSOR_PREFIXES
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

fn config_json_has_audio_tower(val: &serde_json::Value) -> bool {
    let check_obj = |obj: &serde_json::Map<String, serde_json::Value>| -> bool {
        if obj
            .get("audio_config")
            .and_then(serde_json::Value::as_object)
            .is_some()
        {
            return true;
        }
        if obj
            .get("audio_token_id")
            .is_some_and(serde_json::Value::is_number)
        {
            return true;
        }
        false
    };
    let Some(root) = val.as_object() else {
        return false;
    };
    if check_obj(root) {
        return true;
    }
    if let Some(thinker) = root
        .get("thinker_config")
        .and_then(serde_json::Value::as_object)
    {
        if check_obj(thinker) {
            return true;
        }
    }
    false
}

fn safetensors_header_has_audio_key(path: &Path) -> bool {
    use std::io::Read as _;
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut len_buf = [0u8; 8];
    if file.read_exact(&mut len_buf).is_err() {
        return false;
    }
    let header_len_u64 = u64::from_le_bytes(len_buf);
    let Ok(header_len) = usize::try_from(header_len_u64) else {
        return false;
    };
    if header_len == 0 || header_len > 256 * 1024 * 1024 {
        return false;
    }
    let mut hdr = vec![0u8; header_len];
    if file.read_exact(&mut hdr).is_err() {
        return false;
    }
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&hdr) else {
        return false;
    };
    val.as_object().is_some_and(|obj| {
        obj.keys()
            .any(|k| k != "__metadata__" && is_audio_tower_tensor_key(k))
    })
}

/// Probe whether a checkpoint directory (or single `.safetensors` file) carries an audio tower.
///
/// Returns `true` ONLY if:
/// (a) `config.json` contains a non-null JSON object `audio_config` or numeric `audio_token_id`, OR
/// (b) `model.safetensors.index.json` (or single `model.safetensors` header) contains any tensor
///     key starting with `model.audio.`, `audio_tower.`, `model.audio_tower.`,
///     `thinker.audio_tower.`, or `audio_encoder.`.
pub fn probe_audio_tower_presence(model_dir: &Path) -> bool {
    if !model_dir.exists() {
        return false;
    }
    if model_dir.is_file() {
        return safetensors_header_has_audio_key(model_dir);
    }

    let config_path = model_dir.join("config.json");
    if config_path.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&config_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                if config_json_has_audio_tower(&val) {
                    return true;
                }
            }
        }
    }

    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&index_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                if val
                    .get("weight_map")
                    .and_then(serde_json::Value::as_object)
                    .is_some_and(|wmap| wmap.keys().any(|k| is_audio_tower_tensor_key(k)))
                {
                    return true;
                }
            }
        }
    }

    let single_path = model_dir.join("model.safetensors");
    if single_path.is_file() && safetensors_header_has_audio_key(&single_path) {
        return true;
    }

    false
}

fn json_contains_nvfp4(val: &serde_json::Value) -> bool {
    match val {
        serde_json::Value::String(s) => {
            let up = s.to_ascii_uppercase();
            up.contains("NVFP4") || up.contains("W4A16_NVFP4")
        }
        serde_json::Value::Array(arr) => arr.iter().any(json_contains_nvfp4),
        serde_json::Value::Object(map) => map.values().any(json_contains_nvfp4),
        _ => false,
    }
}

fn parse_muse_config_flags(cfg_text: Option<&str>, hf_quant_text: Option<&str>) -> (bool, bool) {
    let Some(raw) = cfg_text else {
        return (false, false);
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) else {
        return (false, false);
    };
    let top_model_type = val.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
    let text_model_type = val
        .get("text_config")
        .and_then(|tc| tc.get("model_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let is_muse_arch = val
        .get("architectures")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str())
                .any(|s| s.contains("MuseGlimmerForConditionalGeneration") || s.contains("MuseGlimmer"))
        })
        .unwrap_or(false);
    let is_muse_model = top_model_type == "muse_glimmer"
        || top_model_type == "muse_glimmer_text"
        || text_model_type == "muse_glimmer"
        || text_model_type == "muse_glimmer_text"
        || is_muse_arch;
    if !is_muse_model {
        return (false, false);
    }

    let hf_q_val = hf_quant_text.and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok());
    let qc = val
        .get("quantization_config")
        .or_else(|| val.get("text_config").and_then(|tc| tc.get("quantization_config")))
        .or(hf_q_val.as_ref());
    let Some(qc) = qc else {
        return (true, false);
    };
    let quant_method_ok = qc
        .get("quant_method")
        .and_then(|v| v.as_str())
        .map(|s| s.eq_ignore_ascii_case("modelopt"))
        .unwrap_or(false);
    let has_nvfp4 = qc
        .get("quantized_layers")
        .map(json_contains_nvfp4)
        .unwrap_or(false)
        || qc.get("quant_algo").map(json_contains_nvfp4).unwrap_or(false);
    (true, quant_method_ok && has_nvfp4)
}

fn convert_raw_bytes_to_f16(name: &str, raw: &[u8], dtype: SafeDType) -> Result<Vec<u16>> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::encode_safetensors_bytes;

    fn f32_to_bf16_le(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    #[test]
    fn bf16_to_f16_exact_rne_and_finite_clamping() {
        // Exact representable values
        assert_eq!(f32_to_f16_bits_clamped(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits_clamped(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits_clamped(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits_clamped(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits_clamped(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits_clamped(-65504.0), 0xFBFF);

        // Overflowing BF16 / Inf / NaN values MUST clamp to finite FP16 (zero Inf/NaN!)
        assert_eq!(f32_to_f16_bits_clamped(100_000.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits_clamped(-1.0e20), 0xFBFF);
        assert_eq!(f32_to_f16_bits_clamped(f32::INFINITY), 0x7BFF);
        assert_eq!(f32_to_f16_bits_clamped(f32::NEG_INFINITY), 0xFBFF);
        assert_eq!(f32_to_f16_bits_clamped(f32::NAN), 0x0000);

        // Subnormal boundaries and IEEE-754 RNE ties-to-even
        assert_eq!(f32_to_f16_bits_clamped(2.0f32.powi(-14)), 0x0400); // smallest normal
        assert_eq!(f32_to_f16_bits_clamped(2.0f32.powi(-15)), 0x0200); // half smallest normal
        assert_eq!(f32_to_f16_bits_clamped(2.0f32.powi(-24)), 0x0001); // smallest subnormal
        assert_eq!(f32_to_f16_bits_clamped(2.0f32.powi(-25)), 0x0000); // exact tie -> even (0)
        assert_eq!(f32_to_f16_bits_clamped(1.5 * 2.0f32.powi(-25)), 0x0001);

        // Normal ties-to-even: 1.0 + 2^-11 ties between 0x3C00 (even) and 0x3C01 (odd) -> 0x3C00
        assert_eq!(f32_to_f16_bits_clamped(1.0 + 2.0f32.powi(-11)), 0x3C00);
        // 1.0 + 2^-10 + 2^-11 ties between 0x3C01 (odd) and 0x3C02 (even) -> 0x3C02
        assert_eq!(
            f32_to_f16_bits_clamped(1.0 + 2.0f32.powi(-10) + 2.0f32.powi(-11)),
            0x3C02
        );

        // Batch BF16 bytes conversion & round-trip check
        let src = [-12.5f32, -0.25, 0.0, 0.125, 3.5, 131072.0, -262144.0];
        let bf16_raw = f32_to_bf16_le(&src);
        let f32_back = bf16_bytes_to_f32(&bf16_raw);
        for (a, b) in src.iter().zip(f32_back.iter()) {
            assert!((a - b).abs() < 1e-3, "bf16->f32 mismatch: {a} vs {b}");
        }
        let f16_bits = bf16_bytes_to_f16_bits(&bf16_raw);
        assert_eq!(f16_bits.len(), src.len());
        for &bits in &f16_bits {
            let v = f16_bits_to_f32(bits);
            assert!(v.is_finite(), "FP16 output must be strictly finite, got {v}");
        }
        assert_eq!(f16_bits_to_f32(f16_bits[5]), 65504.0);
        assert_eq!(f16_bits_to_f32(f16_bits[6]), -65504.0);
    }

    #[test]
    fn lazy_mmap_inspector_detects_qwen4_nvfp4_and_slices_rows() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_real_weights_qwen4_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let embed_vals: Vec<f32> = (0..(16 * 8)).map(|i| (i as f32) * 0.01 - 0.5).collect();
        let embed_bytes = f32_to_bf16_le(&embed_vals);
        let small_bf16 = f32_to_bf16_le(&[0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8]);
        let alog_f32 = [0.25f32, -0.5, 0.1, 0.0];
        let dt_bf16 = f32_to_bf16_le(&[0.5, 0.25, -0.1, 0.75]);
        let conv_bf16 = f32_to_bf16_le(&vec![0.1f32; 8 * 4]);
        let hc_norm_bf16 = f32_to_bf16_le(&vec![0.05f32; 32]);
        let hc_down_bf16 = f32_to_bf16_le(&vec![0.02f32; 4 * 32]);
        let hc_up_bf16 = f32_to_bf16_le(&vec![0.02f32; 32 * 4]);
        let hc_inj_bf16 = f32_to_bf16_le(&vec![0.1f32; 4 * 32]);
        let gate_bf16 = f32_to_bf16_le(&vec![0.1f32; 2 * 8]);

        let shard0 = encode_safetensors_bytes(
            &[
                (
                    "model.language_model.embed_tokens.weight",
                    SafeDType::BF16,
                    &[16, 8],
                    &embed_bytes,
                ),
                (
                    "lm_head.weight",
                    SafeDType::BF16,
                    &[16, 8],
                    &embed_bytes,
                ),
                (
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.language_model.layers.0.linear_attn.A_log",
                    SafeDType::F32,
                    &[4],
                    bytemuck::cast_slice(&alog_f32),
                ),
                (
                    "model.language_model.layers.0.linear_attn.dt_bias",
                    SafeDType::BF16,
                    &[4],
                    &dt_bf16,
                ),
                (
                    "model.language_model.layers.0.linear_attn.conv1d.weight",
                    SafeDType::BF16,
                    &[8, 1, 4],
                    &conv_bf16,
                ),
                (
                    "model.language_model.layers.0.linear_attn.out_proj.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
                    SafeDType::BF16,
                    &[32],
                    &hc_norm_bf16,
                ),
                (
                    "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
                    SafeDType::BF16,
                    &[4, 32],
                    &hc_down_bf16,
                ),
                (
                    "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
                    SafeDType::BF16,
                    &[32, 4],
                    &hc_up_bf16,
                ),
                (
                    "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
                    SafeDType::BF16,
                    &[4, 32],
                    &hc_inj_bf16,
                ),
                (
                    "model.language_model.layers.0.mlp.gate.weight",
                    SafeDType::BF16,
                    &[2, 8],
                    &gate_bf16,
                ),
            ],
            None,
        );

        let exp_u8 = vec![0x21u8; 8 * 4];
        let exp_sc = vec![0x38u8; 8];
        let exp_s2 = [0.5f32];
        let ple_shard = vec![0x38u8; 16 * 8];
        let vis_pos = f32_to_bf16_le(&vec![0.05f32; 16 * 8]);

        let shard1 = encode_safetensors_bytes(
            &[
                (
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
                    SafeDType::U8,
                    &[8, 4],
                    &exp_u8,
                ),
                (
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale",
                    SafeDType::F8E4M3,
                    &[8, 1],
                    &exp_sc,
                ),
                (
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2",
                    SafeDType::F32,
                    &[],
                    bytemuck::cast_slice(&exp_s2),
                ),
                (
                    "model.language_model.layers.0.mlp.experts.0.up_proj.weight",
                    SafeDType::U8,
                    &[8, 4],
                    &exp_u8,
                ),
                (
                    "model.language_model.layers.0.mlp.experts.0.down_proj.weight",
                    SafeDType::U8,
                    &[8, 4],
                    &exp_u8,
                ),
                (
                    "model.language_model.layers.0.mlp.experts.1.gate_proj.weight",
                    SafeDType::U8,
                    &[8, 4],
                    &exp_u8,
                ),
                (
                    "model.language_model.layers.1.ple.conv1d.weight",
                    SafeDType::BF16,
                    &[8, 1, 4],
                    &conv_bf16,
                ),
                (
                    "model.language_model.layers.1.ple.key_proj.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.language_model.layers.1.ple.value_proj.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                    SafeDType::F8E4M3,
                    &[16, 8],
                    &ple_shard,
                ),
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight",
                    SafeDType::F8E4M3,
                    &[16, 8],
                    &ple_shard,
                ),
                (
                    "model.language_model.layers.3.self_attn.q_proj.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.language_model.layers.3.self_attn.k_proj.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.language_model.layers.3.self_attn.v_proj.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.language_model.layers.3.self_attn.o_proj.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.language_model.layers.3.self_attn.index_qk_proj.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.visual.pos_embed.weight",
                    SafeDType::BF16,
                    &[16, 8],
                    &vis_pos,
                ),
                (
                    "model.visual.blocks.0.attn.qkv.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
            ],
            None,
        );

        let f0 = "model-00001-of-00002.safetensors";
        let f1 = "model-00002-of-00002.safetensors";
        std::fs::write(tmp_dir.join(f0), &shard0).unwrap();
        std::fs::write(tmp_dir.join(f1), &shard1).unwrap();

        let s0_parsed = SafetensorsShard::from_bytes(f0, shard0).unwrap();
        let s1_parsed = SafetensorsShard::from_bytes(f1, shard1).unwrap();
        let mut wmap = serde_json::Map::new();
        for n in s0_parsed.tensor_names() {
            wmap.insert(n.to_string(), serde_json::Value::String(f0.to_string()));
        }
        for n in s1_parsed.tensor_names() {
            wmap.insert(n.to_string(), serde_json::Value::String(f1.to_string()));
        }
        let idx_doc = serde_json::json!({
            "metadata": {"total_size": 1024},
            "weight_map": wmap,
        });
        std::fs::write(
            tmp_dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&idx_doc).unwrap(),
        )
        .unwrap();

        let insp = RealCheckpointInspector::open(&tmp_dir).unwrap();
        assert_eq!(insp.shard_count(), 2);
        assert_eq!(insp.tensor_count(), 30);
        // Lazy guarantee: ZERO shards mmapped on open()!
        assert_eq!(insp.loaded_shard_count(), 0);

        // Partial row slice from shard 0 maps ONLY shard 0.
        let (rows_f16, rows_shape) = insp
            .read_tensor_rows_as_f16("model.language_model.embed_tokens.weight", 4)
            .unwrap();
        assert_eq!(insp.loaded_shard_count(), 1);
        assert_eq!(rows_shape, vec![4, 8]);
        assert_eq!(rows_f16.len(), 32);
        assert!((f16_bits_to_f32(rows_f16[0]) - (-0.5)).abs() < 1e-2);

        // Full arch detection verifies Qwen4Nvfp4 with zero missing expected tensors.
        let det = insp.detect_model_arch();
        assert_eq!(det.kind, CheckpointKind::Qwen4Nvfp4);
        assert_eq!(det.lm_prefix, "model.language_model.");
        assert_eq!(det.num_layers, 3); // layers 0, 1, 3
        assert_eq!(det.num_experts, 2);
        assert_eq!(det.ple_layer_index, Some(1));
        assert_eq!(det.ple_shard_count, 2);
        assert_eq!(det.ple_engram_total_bytes, 256);
        assert!(det.has_hc_gated_residual);
        assert!(det.has_qsa_layer3);
        assert!(det.has_vision_encoder);
        assert_eq!(det.vision_block_count, 1);
        assert_eq!(det.vision_pos_embed_shape, Some(vec![16, 8]));
        assert!(
            det.layer_binding_summary.missing_expected_tensors.is_empty(),
            "missing: {:?}",
            det.layer_binding_summary.missing_expected_tensors
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn lazy_mmap_inspector_detects_qwen38_fp8() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_real_weights_qwen38_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let embed_bf16 = f32_to_bf16_le(&vec![0.1f32; 8 * 8]);
        let fp8_w = vec![0x38u8; 8 * 8];
        let sinv_bf16 = f32_to_bf16_le(&[0.5f32]);
        let alog_f32 = [0.2f32; 4];
        let dt_bf16 = f32_to_bf16_le(&[0.3f32; 4]);
        let conv_bf16 = f32_to_bf16_le(&vec![0.1f32; 8 * 4]);
        let pos_bf16 = f32_to_bf16_le(&vec![0.02f32; 16 * 8]);

        let shard = encode_safetensors_bytes(
            &[
                (
                    "model.language_model.embed_tokens.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &embed_bf16,
                ),
                (
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                    SafeDType::F8E4M3,
                    &[8, 8],
                    &fp8_w,
                ),
                (
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale_inv",
                    SafeDType::BF16,
                    &[1, 1],
                    &sinv_bf16,
                ),
                (
                    "model.language_model.layers.0.linear_attn.A_log",
                    SafeDType::F32,
                    &[4],
                    bytemuck::cast_slice(&alog_f32),
                ),
                (
                    "model.language_model.layers.0.linear_attn.dt_bias",
                    SafeDType::BF16,
                    &[4],
                    &dt_bf16,
                ),
                (
                    "model.language_model.layers.0.linear_attn.conv1d.weight",
                    SafeDType::BF16,
                    &[8, 1, 4],
                    &conv_bf16,
                ),
                (
                    "model.language_model.layers.0.linear_attn.out_proj.weight",
                    SafeDType::F8E4M3,
                    &[8, 8],
                    &fp8_w,
                ),
                (
                    "model.language_model.layers.3.self_attn.q_proj.weight",
                    SafeDType::F8E4M3,
                    &[8, 8],
                    &fp8_w,
                ),
                (
                    "model.visual.pos_embed.weight",
                    SafeDType::BF16,
                    &[16, 8],
                    &pos_bf16,
                ),
                (
                    "model.visual.blocks.0.attn.qkv.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &embed_bf16,
                ),
            ],
            None,
        );
        std::fs::write(tmp_dir.join("model.safetensors"), &shard).unwrap();

        let insp = RealCheckpointInspector::open(&tmp_dir).unwrap();
        let det = insp.detect_model_arch();
        assert_eq!(det.kind, CheckpointKind::Qwen38Fp8);
        assert!(!det.has_moe_experts);
        assert!(det.has_gdn_layer0);
        assert_eq!(det.dense_weight_dtype, Some(SafeDType::F8E4M3));
        assert!(det.has_vision_encoder);
        assert_eq!(det.vision_pos_embed_shape, Some(vec![16, 8]));
        assert!(det.layer_binding_summary.missing_expected_tensors.is_empty());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn humming_nvfp4_weight_scale_8x8_block_transpose_matches_humming() {
        // Shape [N=64, G=2] -> [G=2, N=64] with 8x8 transpose inside each 64-byte tile.
        let mut src = vec![0u8; 64 * 2];
        for n in 0..64usize {
            src[n * 2] = n as u8;
            src[n * 2 + 1] = (100 + n) as u8;
        }
        let dst = transform_humming_nvfp4_weight_scale(&src, 64, 2).unwrap();
        assert_eq!(dst.len(), 128);
        // First 8 entries of g=0 are [0, 8, 16, 24, 32, 40, 48, 56]
        assert_eq!(&dst[0..8], &[0, 8, 16, 24, 32, 40, 48, 56]);
        // Second 8 entries of g=0 are [1, 9, 17, 25, 33, 41, 49, 57]
        assert_eq!(&dst[8..16], &[1, 9, 17, 25, 33, 41, 49, 57]);
        // First 8 entries of g=1 are [100, 108, 116, 124, 132, 140, 148, 156]
        assert_eq!(&dst[64..72], &[100, 108, 116, 124, 132, 140, 148, 156]);
    }

    #[test]
    fn zero_alloc_shard_view_raw_slice_and_mtp_detection() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_real_weights_mtp_slice_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let ple_bytes: Vec<u8> = (0..64u8).collect();
        let mtp_bf16 = f32_to_bf16_le(&[0.5, -0.5, 0.25, -0.25]);
        let shard = encode_safetensors_bytes(
            &[
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                    SafeDType::F8E4M3,
                    &[8, 8],
                    &ple_bytes,
                ),
                (
                    "mtp.layers.0.self_attn.q_proj.weight",
                    SafeDType::BF16,
                    &[2, 2],
                    &mtp_bf16,
                ),
            ],
            None,
        );
        std::fs::write(tmp_dir.join("model.safetensors"), &shard).unwrap();

        let insp = RealCheckpointInspector::open(&tmp_dir).unwrap();
        let det = insp.detect_model_arch();
        assert!(det.has_mtp);
        assert_eq!(det.mtp_prefix.as_deref(), Some("mtp."));

        let (file_idx, off, len, dtype) = insp
            .resolve_shard_view(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            )
            .unwrap();
        assert_eq!(len, 64);
        assert_eq!(dtype, SafeDType::F8E4M3);
        assert_eq!(insp.shard_bytes_at(file_idx, off, len), &ple_bytes[..]);
        assert_eq!(insp.shard_bytes_at(file_idx, off + 16, 8), &ple_bytes[16..24]);

        let raw = insp
            .resolve_raw_tensor_slice(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            )
            .unwrap();
        assert_eq!(raw.len, 64);
        assert_eq!(raw.dtype, SafeDType::F8E4M3);
        assert_eq!(raw.shape, vec![8, 8]);
        assert_eq!(unsafe { raw.as_bytes() }, &ple_bytes[..]);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn lazy_mmap_inspector_detects_muse_glimmer_nvfp4_and_flags_non_nvfp4() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_real_weights_muse_nvfp4_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let embed_bf16 = f32_to_bf16_le(&vec![0.1f32; 8 * 8]);
        let gate_bf16 = f32_to_bf16_le(&vec![0.05f32; 8 * 8]);
        let nvfp4_w = vec![0x21u8; 8 * 4];
        let nvfp4_s = vec![0x38u8; 8];
        let nvfp4_s2 = [0.5f32];
        let shard = encode_safetensors_bytes(
            &[
                (
                    "model.language_model.embed_tokens.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &embed_bf16,
                ),
                (
                    "model.language_model.layers.0.self_attn.gate_proj.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &gate_bf16,
                ),
                (
                    "model.language_model.layers.0.self_attn.q_proj.weight",
                    SafeDType::U8,
                    &[8, 4],
                    &nvfp4_w,
                ),
                (
                    "model.language_model.layers.0.mlp.gate_proj.weight",
                    SafeDType::U8,
                    &[8, 4],
                    &nvfp4_w,
                ),
                (
                    "model.language_model.layers.0.mlp.gate_proj.weight_scale",
                    SafeDType::F8E4M3,
                    &[8, 1],
                    &nvfp4_s,
                ),
                (
                    "model.language_model.layers.0.mlp.gate_proj.weight_scale_2",
                    SafeDType::F32,
                    &[],
                    bytemuck::cast_slice(&nvfp4_s2),
                ),
            ],
            None,
        );
        std::fs::write(tmp_dir.join("model.safetensors"), &shard).unwrap();

        let cfg_nvfp4 = serde_json::json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "quantization_config": {
                "quant_method": "modelopt",
                "quantized_layers": {
                    "model.language_model.layers.0.mlp.gate_proj": {"quant_algo": "W4A16_NVFP4"},
                    "model.language_model.layers.0.self_attn.q_proj": "NVFP4"
                }
            }
        });
        std::fs::write(
            tmp_dir.join("config.json"),
            serde_json::to_string(&cfg_nvfp4).unwrap(),
        )
        .unwrap();

        let insp = RealCheckpointInspector::open(&tmp_dir).unwrap();
        let det = insp.detect_model_arch();
        assert_eq!(det.kind, CheckpointKind::MuseGlimmerNvfp4);
        assert!(det.kind.is_muse_glimmer());
        assert!(det.kind.uses_nvfp4_weights());
        assert_eq!(det.kind.as_str(), "muse_glimmer_nvfp4");
        assert!(det.layer_binding_summary.missing_expected_tensors.is_empty());

        // Non-NVFP4 Muse-Glimmer checkpoint (e.g. FP8) must NOT be misclassified as MuseGlimmerNvfp4.
        let cfg_fp8 = serde_json::json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "quantization_config": {
                "quant_method": "fp8"
            }
        });
        std::fs::write(
            tmp_dir.join("config.json"),
            serde_json::to_string(&cfg_fp8).unwrap(),
        )
        .unwrap();
        let det_fp8 = insp.detect_model_arch();
        assert_eq!(det_fp8.kind, CheckpointKind::Unknown);
        assert!(!det_fp8.layer_binding_summary.missing_expected_tensors.is_empty());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn lazy_mmap_inspector_detects_muse_glimmer_vision_tower() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_real_weights_muse_vision_tower_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let bf16 = f32_to_bf16_le(&vec![0.05f32; 8 * 8]);
        let shard = encode_safetensors_bytes(
            &[
                (
                    "model.language_model.embed_tokens.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &bf16,
                ),
                (
                    "model.language_model.layers.0.self_attn.gate_proj.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &bf16,
                ),
                (
                    "model.vision_tower.patch_embedder.proj.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &bf16,
                ),
                (
                    "model.vision_tower.layers.0.self_attn.q_proj.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &bf16,
                ),
                (
                    "model.vision_adapter.fc1.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &bf16,
                ),
                (
                    "model.vision_projection.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &bf16,
                ),
            ],
            None,
        );
        std::fs::write(tmp_dir.join("model.safetensors"), &shard).unwrap();

        let cfg_nvfp4 = serde_json::json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "quantization_config": {
                "quant_method": "modelopt",
                "quantized_layers": {
                    "model.language_model.layers.0.mlp.gate_proj": {"quant_algo": "W4A16_NVFP4"}
                }
            }
        });
        std::fs::write(
            tmp_dir.join("config.json"),
            serde_json::to_string(&cfg_nvfp4).unwrap(),
        )
        .unwrap();

        let insp = RealCheckpointInspector::open(&tmp_dir).unwrap();
        let det = insp.detect_model_arch();
        assert_eq!(det.kind, CheckpointKind::MuseGlimmerNvfp4);
        assert_eq!(det.visual_prefix.as_deref(), Some("model.vision_tower."));
        assert!(det.has_vision_encoder);
        assert_eq!(det.vision_block_count, 1);
        assert!(det.layer_binding_summary.missing_expected_tensors.is_empty());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn probe_audio_tower_presence_distinguishes_vision_only_and_audio_checkpoints() {
        let base = std::env::temp_dir().join(format!(
            "sm75_probe_audio_tower_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);

        // 1. Qwen4-35B-A3B vision-only checkpoint (audio_token_id: null, no audio tensors) -> false
        let vis_dir = base.join("qwen4_vision_only");
        std::fs::create_dir_all(&vis_dir).unwrap();
        let vis_cfg = serde_json::json!({
            "model_type": "qwen4_moe",
            "audio_token_id": null,
            "audio_config": null,
            "vision_config": {"depth": 27}
        });
        std::fs::write(
            vis_dir.join("config.json"),
            serde_json::to_string(&vis_cfg).unwrap(),
        )
        .unwrap();
        let vis_idx = serde_json::json!({
            "metadata": {"total_size": 128},
            "weight_map": {
                "model.language_model.embed_tokens.weight": "model-00001.safetensors",
                "model.visual.blocks.0.attn.qkv.weight": "model-00001.safetensors",
                "mtp.layers.0.self_attn.q_proj.weight": "model-00001.safetensors",
                "lm_head.weight": "model-00001.safetensors"
            }
        });
        std::fs::write(
            vis_dir.join("model.safetensors.index.json"),
            serde_json::to_string(&vis_idx).unwrap(),
        )
        .unwrap();
        assert!(!probe_audio_tower_presence(&vis_dir));

        // 2. Audio checkpoint via non-null JSON object `audio_config` in config.json -> true
        let cfg_obj_dir = base.join("omni_audio_config");
        std::fs::create_dir_all(&cfg_obj_dir).unwrap();
        let audio_cfg = serde_json::json!({
            "model_type": "qwen_omni",
            "audio_config": {"d_model": 1280, "encoder_layers": 32},
            "audio_token_id": null
        });
        std::fs::write(
            cfg_obj_dir.join("config.json"),
            serde_json::to_string(&audio_cfg).unwrap(),
        )
        .unwrap();
        assert!(probe_audio_tower_presence(&cfg_obj_dir));

        // 3. Audio checkpoint via numeric `audio_token_id` in config.json -> true
        let cfg_tok_dir = base.join("omni_audio_token_id");
        std::fs::create_dir_all(&cfg_tok_dir).unwrap();
        let audio_tok_cfg = serde_json::json!({
            "model_type": "qwen_omni",
            "audio_token_id": 248058
        });
        std::fs::write(
            cfg_tok_dir.join("config.json"),
            serde_json::to_string(&audio_tok_cfg).unwrap(),
        )
        .unwrap();
        assert!(probe_audio_tower_presence(&cfg_tok_dir));

        // 4. Audio checkpoint via sharded index tensor key prefix (`thinker.audio_tower.*`) -> true
        let idx_audio_dir = base.join("omni_index_audio");
        std::fs::create_dir_all(&idx_audio_dir).unwrap();
        std::fs::write(
            idx_audio_dir.join("config.json"),
            serde_json::to_string(&vis_cfg).unwrap(),
        )
        .unwrap();
        let audio_idx = serde_json::json!({
            "weight_map": {
                "model.language_model.embed_tokens.weight": "model-00001.safetensors",
                "thinker.audio_tower.conv1.weight": "model-00002.safetensors"
            }
        });
        std::fs::write(
            idx_audio_dir.join("model.safetensors.index.json"),
            serde_json::to_string(&audio_idx).unwrap(),
        )
        .unwrap();
        assert!(probe_audio_tower_presence(&idx_audio_dir));

        // 5. Single `model.safetensors` header check: audio prefix -> true, vision-only -> false
        let single_audio_dir = base.join("single_audio");
        std::fs::create_dir_all(&single_audio_dir).unwrap();
        let dummy_bf16 = f32_to_bf16_le(&[0.1, 0.2, 0.3, 0.4]);
        let audio_shard = encode_safetensors_bytes(
            &[(
                "model.audio_tower.layers.0.self_attn.q_proj.weight",
                SafeDType::BF16,
                &[2, 2],
                &dummy_bf16,
            )],
            None,
        );
        std::fs::write(single_audio_dir.join("model.safetensors"), &audio_shard).unwrap();
        assert!(probe_audio_tower_presence(&single_audio_dir));

        let single_vis_dir = base.join("single_vision_only");
        std::fs::create_dir_all(&single_vis_dir).unwrap();
        let vis_shard = encode_safetensors_bytes(
            &[(
                "model.visual.blocks.0.attn.qkv.weight",
                SafeDType::BF16,
                &[2, 2],
                &dummy_bf16,
            )],
            None,
        );
        std::fs::write(single_vis_dir.join("model.safetensors"), &vis_shard).unwrap();
        assert!(!probe_audio_tower_presence(&single_vis_dir));

        let _ = std::fs::remove_dir_all(&base);
    }
}
