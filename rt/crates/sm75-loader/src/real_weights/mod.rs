//! Lazy `memmap2` real-checkpoint Safetensors inspector, exact IEEE-754 RNE BF16->FP16
//! finite-clamped conversion utilities, and Qwen4 / Qwen3.8 checkpoint layout verification.

use crate::quant_int8::{
    decode_scale_bytes_to_f32, quantize_fp8_expert_bank_to_int8_g128_flat,
    quantize_raw_with_sqnr_gate, should_never_quantize_fp8_expert, Fp8ExpertSource,
    Int8ConversionAudit, QuantConversionOutcome, QuantInt8ExpertBank,
};
use crate::recipe::ModeloptMixedRecipe;
use crate::safetensors::{SafeDType, SafetensorsShard, TensorMeta};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sm75_core::{Result, Sm75Error};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;


mod detect;
mod dtype;

pub use detect::probe_audio_tower_presence;
pub use dtype::{
    bf16_bits_to_f32, bf16_bytes_to_f16_bits, bf16_bytes_to_f32, f16_bits_to_f32,
    f16_bytes_to_f32, f32_to_f16_bits_clamped, transform_humming_nvfp4_weight_scale,
};
use dtype::convert_raw_bytes_to_f16;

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
        if expert_ids.is_empty() {
            return Err(Sm75Error::InvalidConfig(format!(
                "load_fp8_expert_bank_int8_g128({layer_experts_prefix}.{proj_name}): empty expert_ids"
            )));
        }
        let mut w_names = Vec::with_capacity(expert_ids.len());
        let mut s_names = Vec::with_capacity(expert_ids.len());
        let mut all_names = Vec::with_capacity(expert_ids.len() * 2);
        for &eid in expert_ids {
            let wn = format!("{layer_experts_prefix}.{eid}.{proj_name}.weight");
            let sn = self.resolve_fp8_scale_name(&wn).ok_or_else(|| {
                Sm75Error::Loader(format!(
                    "FP8 expert weight '{wn}' missing companion weight_scale_inv/weight_scale"
                ))
            })?;
            all_names.push(wn.clone());
            all_names.push(sn.clone());
            w_names.push(wn);
            s_names.push(sn);
        }
        // Pre-open all required shards sequentially/parallel once before zero-copy borrowing.
        let _ = self.prefetch_shards_for_tensors(&all_names)?;

        let first_meta = self.tensor_meta(&w_names[0]).ok_or_else(|| {
            Sm75Error::Loader(format!("missing expert weight '{}'", w_names[0]))
        })?;
        if first_meta.shape.len() != 2 {
            return Err(Sm75Error::InvalidConfig(format!(
                "{}: expected 2D FP8 expert weight, got {:?}",
                w_names[0], first_meta.shape
            )));
        }
        let (n, k) = (first_meta.shape[0], first_meta.shape[1]);

        let mut sources_meta = Vec::with_capacity(expert_ids.len());
        for i in 0..expert_ids.len() {
            let (wb, wm) = self.read_tensor_bytes(&w_names[i])?;
            if wm.dtype != SafeDType::F8E4M3 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "{}: expected F8E4M3 expert weight, got {:?}",
                    w_names[i], wm.dtype
                )));
            }
            if wm.shape != vec![n, k] {
                return Err(Sm75Error::InvalidConfig(format!(
                    "{}: inconsistent expert shape {:?} vs [{n}, {k}]",
                    w_names[i], wm.shape
                )));
            }
            if should_never_quantize_fp8_expert(&w_names[i], wm.dtype, true, n, k) {
                return Err(Sm75Error::InvalidConfig(format!(
                    "{}: blocked by should_never_quantize_fp8_expert (shape=[{n}, {k}], dtype={:?})",
                    w_names[i], wm.dtype
                )));
            }
            let (sb, sm) = self.read_tensor_bytes(&s_names[i])?;
            sources_meta.push((expert_ids[i], w_names[i].as_str(), wb, sb, sm.dtype, sm.shape));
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

}

#[cfg(test)]
mod tests;
