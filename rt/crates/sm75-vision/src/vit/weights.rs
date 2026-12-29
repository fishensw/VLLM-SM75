//! Weight structures, checkpoint key mapping, fingerprinting, and upload helpers for `Qwen3VisionTransformer`.

use super::{
    compute_qwen_geom_digest, compute_qwen_video_geom_digest, CudaRuntime, DeviceBuffer, Digest,
    Path, PreprocessConfig, Result, Sha256, Sm75Error, VideoPreprocessConfig, VisionGeometry,
    DEFAULT_POS_TABLE_GRID, DEFAULT_VIT_NORM_EPS, FULL_FINGERPRINT_MAX_BYTES,
};
use std::ffi::c_void;
use std::sync::Arc;

/// Canonical safetensors key naming for Qwen4 / Qwen3.8 Vision ViT checkpoints
/// (real checkpoints use `model.visual.*` prefix).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionWeightKeys {
    pub prefix: String,
}

impl VisionWeightKeys {
    /// Default HF safetensors prefix (`model.visual`) used by Qwen4-35B-A3B & Qwen3.8-27B.
    pub fn qwen_default() -> Self {
        Self {
            prefix: "model.visual".to_string(),
        }
    }

    pub fn new(prefix: impl Into<String>) -> Self {
        let p = prefix.into();
        Self {
            prefix: p.trim_end_matches('.').to_string(),
        }
    }

    pub fn patch_embed_proj_weight(&self) -> String {
        format!("{}.patch_embed.proj.weight", self.prefix)
    }

    pub fn patch_embed_proj_bias(&self) -> String {
        format!("{}.patch_embed.proj.bias", self.prefix)
    }

    pub fn pos_embed_weight(&self) -> String {
        format!("{}.pos_embed.weight", self.prefix)
    }

    pub fn block_norm1_weight(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.norm1.weight", self.prefix)
    }

    pub fn block_norm1_bias(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.norm1.bias", self.prefix)
    }

    pub fn block_norm2_weight(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.norm2.weight", self.prefix)
    }

    pub fn block_norm2_bias(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.norm2.bias", self.prefix)
    }

    pub fn block_attn_qkv_weight(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.attn.qkv.weight", self.prefix)
    }

    pub fn block_attn_qkv_bias(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.attn.qkv.bias", self.prefix)
    }

    pub fn block_attn_proj_weight(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.attn.proj.weight", self.prefix)
    }

    pub fn block_attn_proj_bias(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.attn.proj.bias", self.prefix)
    }

    pub fn block_mlp_fc1_weight(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.mlp.linear_fc1.weight", self.prefix)
    }

    pub fn block_mlp_fc1_bias(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.mlp.linear_fc1.bias", self.prefix)
    }

    pub fn block_mlp_fc2_weight(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.mlp.linear_fc2.weight", self.prefix)
    }

    pub fn block_mlp_fc2_bias(&self, layer: u32) -> String {
        format!("{}.blocks.{layer}.mlp.linear_fc2.bias", self.prefix)
    }

    pub fn merger_norm_weight(&self) -> String {
        format!("{}.merger.norm.weight", self.prefix)
    }

    pub fn merger_norm_bias(&self) -> String {
        format!("{}.merger.norm.bias", self.prefix)
    }

    pub fn merger_fc1_weight(&self) -> String {
        format!("{}.merger.linear_fc1.weight", self.prefix)
    }

    pub fn merger_fc1_bias(&self) -> String {
        format!("{}.merger.linear_fc1.bias", self.prefix)
    }

    pub fn merger_fc2_weight(&self) -> String {
        format!("{}.merger.linear_fc2.weight", self.prefix)
    }

    pub fn merger_fc2_bias(&self) -> String {
        format!("{}.merger.linear_fc2.bias", self.prefix)
    }

    pub fn deepstack_merger_norm_weight(&self, tap_idx: usize) -> String {
        format!("{}.deepstack_merger_list.{tap_idx}.norm.weight", self.prefix)
    }

    pub fn deepstack_merger_norm_bias(&self, tap_idx: usize) -> String {
        format!("{}.deepstack_merger_list.{tap_idx}.norm.bias", self.prefix)
    }

    pub fn deepstack_merger_fc1_weight(&self, tap_idx: usize) -> String {
        format!(
            "{}.deepstack_merger_list.{tap_idx}.linear_fc1.weight",
            self.prefix
        )
    }

    pub fn deepstack_merger_fc1_bias(&self, tap_idx: usize) -> String {
        format!(
            "{}.deepstack_merger_list.{tap_idx}.linear_fc1.bias",
            self.prefix
        )
    }

    pub fn deepstack_merger_fc2_weight(&self, tap_idx: usize) -> String {
        format!(
            "{}.deepstack_merger_list.{tap_idx}.linear_fc2.weight",
            self.prefix
        )
    }

    pub fn deepstack_merger_fc2_bias(&self, tap_idx: usize) -> String {
        format!(
            "{}.deepstack_merger_list.{tap_idx}.linear_fc2.bias",
            self.prefix
        )
    }

    /// Return the full ordered list of expected safetensors keys for `geom`
    /// (including `deepstack_merger_list.{k}.*` only when `deepstack_visual_indexes` is non-empty).
    pub fn all_required_keys(&self, geom: &VisionGeometry) -> Vec<String> {
        let mut keys = Vec::with_capacity(
            3 + (geom.depth as usize) * 12 + 6 + geom.deepstack_visual_indexes.len() * 6,
        );
        keys.push(self.patch_embed_proj_weight());
        keys.push(self.patch_embed_proj_bias());
        keys.push(self.pos_embed_weight());
        for layer in 0..geom.depth {
            keys.push(self.block_norm1_weight(layer));
            keys.push(self.block_norm1_bias(layer));
            keys.push(self.block_attn_qkv_weight(layer));
            keys.push(self.block_attn_qkv_bias(layer));
            keys.push(self.block_attn_proj_weight(layer));
            keys.push(self.block_attn_proj_bias(layer));
            keys.push(self.block_norm2_weight(layer));
            keys.push(self.block_norm2_bias(layer));
            keys.push(self.block_mlp_fc1_weight(layer));
            keys.push(self.block_mlp_fc1_bias(layer));
            keys.push(self.block_mlp_fc2_weight(layer));
            keys.push(self.block_mlp_fc2_bias(layer));
        }
        keys.push(self.merger_norm_weight());
        keys.push(self.merger_norm_bias());
        keys.push(self.merger_fc1_weight());
        keys.push(self.merger_fc1_bias());
        keys.push(self.merger_fc2_weight());
        keys.push(self.merger_fc2_bias());
        for tap_idx in 0..geom.deepstack_visual_indexes.len() {
            keys.push(self.deepstack_merger_norm_weight(tap_idx));
            keys.push(self.deepstack_merger_norm_bias(tap_idx));
            keys.push(self.deepstack_merger_fc1_weight(tap_idx));
            keys.push(self.deepstack_merger_fc1_bias(tap_idx));
            keys.push(self.deepstack_merger_fc2_weight(tap_idx));
            keys.push(self.deepstack_merger_fc2_bias(tap_idx));
        }
        keys
    }
}

/// Parse `(VisionGeometry, pos_table_grid_h, pos_table_grid_w)` from a HuggingFace
/// `config.json` string (either a full model config containing `"vision_config": { ... }`
/// or a standalone `vision_config` JSON object) without external JSON crate dependencies.
pub fn parse_vision_geometry_from_config_json(config_json: &str) -> Result<(VisionGeometry, u32, u32)> {
    let section = extract_json_object_for_key(config_json, "vision_config").unwrap_or(config_json);
    let out_hidden = parse_json_u32_in_obj(section, "out_hidden_size").unwrap_or(2048);
    let mut geom = VisionGeometry::qwen_default(out_hidden);

    if let Some(v) = parse_json_u32_in_obj(section, "depth") {
        geom.depth = v;
    }
    if let Some(v) = parse_json_u32_in_obj(section, "hidden_size") {
        geom.hidden_size = v;
    }
    if let Some(v) = parse_json_u32_in_obj(section, "intermediate_size") {
        geom.intermediate_size = v;
    }
    if let Some(v) = parse_json_u32_in_obj(section, "num_heads") {
        geom.num_heads = v;
    }
    if let Some(v) = parse_json_u32_in_obj(section, "patch_size") {
        geom.patch_size = v;
    }
    if let Some(v) = parse_json_u32_in_obj(section, "spatial_merge_size") {
        geom.spatial_merge_size = v;
    }
    if let Some(v) = parse_json_u32_in_obj(section, "temporal_patch_size") {
        geom.temporal_patch_size = v;
    }
    if let Some(indexes) = parse_json_u32_array_in_obj(section, "deepstack_visual_indexes")? {
        geom.deepstack_visual_indexes = indexes;
    }
    if let Some(v) = parse_json_u32_in_obj(config_json, "video_token_id")
        .or_else(|| parse_json_u32_in_obj(section, "video_token_id"))
    {
        geom.video_token_id = Some(v);
    }
    if let Some(v) = parse_json_u32_in_obj(section, "video_min_pixels") {
        geom.video_min_pixels = v;
    }
    if let Some(v) = parse_json_u32_in_obj(section, "video_max_pixels") {
        geom.video_max_pixels = v;
    }

    let num_pos = parse_json_u32_in_obj(section, "num_position_embeddings")
        .unwrap_or(DEFAULT_POS_TABLE_GRID * DEFAULT_POS_TABLE_GRID);
    let grid_side = (num_pos as f64).sqrt().round() as u32;
    if grid_side == 0 || grid_side.saturating_mul(grid_side) != num_pos {
        return Err(Sm75Error::InvalidConfig(format!(
            "vision_config.num_position_embeddings={num_pos} must be a positive perfect square"
        )));
    }
    for &idx in &geom.deepstack_visual_indexes {
        if idx >= geom.depth {
            return Err(Sm75Error::InvalidConfig(format!(
                "deepstack_visual_indexes contains layer {idx} >= depth {}",
                geom.depth
            )));
        }
    }
    Ok((geom, grid_side, grid_side))
}

/// Load optional `<model_dir>/video_preprocessor_config.json` overrides when present,
/// falling back cleanly to `VideoPreprocessConfig::from_geometry(geom)` when absent or unreadable.
pub fn load_video_preprocess_config(
    model_dir: impl AsRef<Path>,
    geom: &VisionGeometry,
) -> VideoPreprocessConfig {
    let base = VideoPreprocessConfig::from_geometry(geom);
    let path = model_dir.as_ref().join("video_preprocessor_config.json");
    if !path.is_file() {
        return base;
    }
    match base.with_video_preprocessor_json_file(&path) {
        Ok(loaded) => loaded,
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "failed to read optional video_preprocessor_config.json; using defaults"
            );
            base
        }
    }
}

/// Host-side FP16 weights for a single ViT transformer block (`model.visual.blocks.{i}.*`).
#[derive(Debug, Clone)]
pub struct VisionLayerHostWeights {
    pub norm1_weight: Vec<u16>,
    pub norm1_bias: Option<Vec<u16>>,
    /// `[3 * hidden_size, hidden_size]` FP16 row-major (`[W_q; W_k; W_v]`).
    pub qkv_weight: Vec<u16>,
    /// Optional `[3 * hidden_size]` FP16 (`[b_q; b_k; b_v]`).
    pub qkv_bias: Option<Vec<u16>>,
    /// `[hidden_size, hidden_size]` FP16 row-major.
    pub proj_weight: Vec<u16>,
    /// Optional `[hidden_size]` FP16.
    pub proj_bias: Option<Vec<u16>>,
    pub norm2_weight: Vec<u16>,
    pub norm2_bias: Option<Vec<u16>>,
    /// `[intermediate_size, hidden_size]` FP16 row-major.
    pub mlp_fc1_weight: Vec<u16>,
    /// Optional `[intermediate_size]` FP16.
    pub mlp_fc1_bias: Option<Vec<u16>>,
    /// `[hidden_size, intermediate_size]` FP16 row-major.
    pub mlp_fc2_weight: Vec<u16>,
    /// Optional `[hidden_size]` FP16.
    pub mlp_fc2_bias: Option<Vec<u16>>,
}

/// Host-side FP16 weights for a `VisionPatchMerger` (`merger.*` or `deepstack_merger_list.{k}.*`).
#[derive(Debug, Clone)]
pub struct VisionMergerHostWeights {
    /// `false` for main `merger` (`LayerNorm(hidden_size)` before 2x2 reshape);
    /// `true` for `deepstack_merger_list.{k}` (`LayerNorm(merge^2 * hidden_size)` after reshape).
    pub use_postshuffle_norm: bool,
    pub norm_weight: Vec<u16>,
    pub norm_bias: Option<Vec<u16>>,
    /// `[merged_dim, merged_dim]` FP16 row-major.
    pub fc1_weight: Vec<u16>,
    /// Optional `[merged_dim]` FP16.
    pub fc1_bias: Option<Vec<u16>>,
    /// `[out_hidden_size, merged_dim]` FP16 row-major.
    pub fc2_weight: Vec<u16>,
    /// Optional `[out_hidden_size]` FP16.
    pub fc2_bias: Option<Vec<u16>>,
}

/// Complete host-side FP16 weight set for `Qwen3VisionTransformer`.
/// Can either execute directly on CPU (`with_host_weights`) for bit-exact reference verification
/// or be uploaded to SM75 GPU memory via `VisionGpuWeights::upload_from_host`.
#[derive(Debug, Clone)]
pub struct VisionHostWeights {
    /// Conv3d patch embed flattened as FP16 `[hidden_size, patch_dim]` row-major.
    pub patch_embed_weight: Vec<u16>,
    /// Optional `[hidden_size]` FP16 (`patch_embed.proj.bias`).
    pub patch_embed_bias: Option<Vec<u16>>,
    /// Learned 2D positional embedding table `[table_grid_h, table_grid_w, hidden_size]` FP16.
    pub pos_table: Vec<u16>,
    pub table_grid_h: u32,
    pub table_grid_w: u32,
    pub layers: Vec<VisionLayerHostWeights>,
    pub merger: VisionMergerHostWeights,
    /// Optional per-layer DeepStack patch mergers keyed by ViT layer index.
    pub deepstack_mergers: Vec<(u32, VisionMergerHostWeights)>,
}

impl VisionLayerHostWeights {
    /// Total FP16 host RAM bytes occupied by this layer's weights and biases.
    pub fn byte_len(&self) -> usize {
        let opt = |v: &Option<Vec<u16>>| v.as_ref().map_or(0, |b| b.len().saturating_mul(2));
        (self.norm1_weight.len()
            + self.qkv_weight.len()
            + self.proj_weight.len()
            + self.norm2_weight.len()
            + self.mlp_fc1_weight.len()
            + self.mlp_fc2_weight.len())
            .saturating_mul(2)
            + opt(&self.norm1_bias)
            + opt(&self.qkv_bias)
            + opt(&self.proj_bias)
            + opt(&self.norm2_bias)
            + opt(&self.mlp_fc1_bias)
            + opt(&self.mlp_fc2_bias)
    }
}

impl VisionMergerHostWeights {
    /// Total FP16 host RAM bytes occupied by this merger's weights and biases.
    pub fn byte_len(&self) -> usize {
        let opt = |v: &Option<Vec<u16>>| v.as_ref().map_or(0, |b| b.len().saturating_mul(2));
        (self.norm_weight.len() + self.fc1_weight.len() + self.fc2_weight.len()).saturating_mul(2)
            + opt(&self.norm_bias)
            + opt(&self.fc1_bias)
            + opt(&self.fc2_bias)
    }
}

impl VisionHostWeights {
    /// Total FP16 host RAM bytes occupied by all tensors in this weight set.
    pub fn byte_len(&self) -> usize {
        let opt = |v: &Option<Vec<u16>>| v.as_ref().map_or(0, |b| b.len().saturating_mul(2));
        let mut total = (self.patch_embed_weight.len() + self.pos_table.len()).saturating_mul(2)
            + opt(&self.patch_embed_bias)
            + self.merger.byte_len();
        for lw in &self.layers {
            total = total.saturating_add(lw.byte_len());
        }
        for (_, mw) in &self.deepstack_mergers {
            total = total.saturating_add(mw.byte_len());
        }
        total
    }

    /// Validate every tensor shape against `geom` and `patch_dim`.
    pub fn validate(&self, geom: &VisionGeometry, patch_dim: usize) -> Result<()> {
        let hidden = geom.hidden_size as usize;
        let inter = geom.intermediate_size as usize;
        let out_hidden = geom.out_hidden_size as usize;
        let merge = geom.spatial_merge_size as usize;
        let merged_dim = merge * merge * hidden;

        if self.table_grid_h == 0 || self.table_grid_w == 0 {
            return Err(Sm75Error::InvalidConfig(
                "VisionHostWeights table_grid_h/w must be > 0".to_string(),
            ));
        }
        check_len("patch_embed_weight", self.patch_embed_weight.len(), hidden * patch_dim)?;
        if let Some(ref b) = self.patch_embed_bias {
            check_len("patch_embed_bias", b.len(), hidden)?;
        }
        check_len(
            "pos_table",
            self.pos_table.len(),
            (self.table_grid_h as usize) * (self.table_grid_w as usize) * hidden,
        )?;
        if self.layers.len() != geom.depth as usize {
            return Err(Sm75Error::InvalidConfig(format!(
                "VisionHostWeights has {} layers, expected depth={}",
                self.layers.len(),
                geom.depth
            )));
        }
        for (idx, lw) in self.layers.iter().enumerate() {
            check_len(&format!("blocks.{idx}.norm1.weight"), lw.norm1_weight.len(), hidden)?;
            if let Some(ref b) = lw.norm1_bias {
                check_len(&format!("blocks.{idx}.norm1.bias"), b.len(), hidden)?;
            }
            check_len(
                &format!("blocks.{idx}.attn.qkv.weight"),
                lw.qkv_weight.len(),
                3 * hidden * hidden,
            )?;
            if let Some(ref b) = lw.qkv_bias {
                check_len(&format!("blocks.{idx}.attn.qkv.bias"), b.len(), 3 * hidden)?;
            }
            check_len(
                &format!("blocks.{idx}.attn.proj.weight"),
                lw.proj_weight.len(),
                hidden * hidden,
            )?;
            if let Some(ref b) = lw.proj_bias {
                check_len(&format!("blocks.{idx}.attn.proj.bias"), b.len(), hidden)?;
            }
            check_len(&format!("blocks.{idx}.norm2.weight"), lw.norm2_weight.len(), hidden)?;
            if let Some(ref b) = lw.norm2_bias {
                check_len(&format!("blocks.{idx}.norm2.bias"), b.len(), hidden)?;
            }
            check_len(
                &format!("blocks.{idx}.mlp.linear_fc1.weight"),
                lw.mlp_fc1_weight.len(),
                inter * hidden,
            )?;
            if let Some(ref b) = lw.mlp_fc1_bias {
                check_len(&format!("blocks.{idx}.mlp.linear_fc1.bias"), b.len(), inter)?;
            }
            check_len(
                &format!("blocks.{idx}.mlp.linear_fc2.weight"),
                lw.mlp_fc2_weight.len(),
                hidden * inter,
            )?;
            if let Some(ref b) = lw.mlp_fc2_bias {
                check_len(&format!("blocks.{idx}.mlp.linear_fc2.bias"), b.len(), hidden)?;
            }
        }
        validate_host_merger("merger", &self.merger, hidden, merged_dim, out_hidden)?;
        for &(layer_idx, ref mw) in &self.deepstack_mergers {
            if layer_idx >= geom.depth {
                return Err(Sm75Error::InvalidConfig(format!(
                    "deepstack_mergers layer_idx={layer_idx} >= depth={}",
                    geom.depth
                )));
            }
            validate_host_merger(
                &format!("deepstack_merger[{layer_idx}]"),
                mw,
                hidden,
                merged_dim,
                out_hidden,
            )?;
        }
        for &layer_idx in &geom.deepstack_visual_indexes {
            if !self
                .deepstack_mergers
                .iter()
                .any(|(idx, _)| *idx == layer_idx)
            {
                return Err(Sm75Error::InvalidConfig(format!(
                    "VisionHostWeights missing deepstack_mergers entry for configured deepstack_visual_indexes layer {layer_idx}"
                )));
            }
        }
        Ok(())
    }
}

/// GPU device weights for a single ViT transformer block (`model.visual.blocks.{i}.*`).
#[derive(Debug)]
pub struct VisionLayerWeights {
    pub norm1_weight: DeviceBuffer,
    pub norm1_bias: Option<DeviceBuffer>,
    /// `[3 * hidden_size, hidden_size]` FP16 row-major (`[W_q; W_k; W_v]`).
    pub qkv_weight: DeviceBuffer,
    /// Optional `[3 * hidden_size]` FP16 (`[b_q; b_k; b_v]`).
    pub qkv_bias: Option<DeviceBuffer>,
    /// `[hidden_size, hidden_size]` FP16 row-major.
    pub proj_weight: DeviceBuffer,
    /// Optional `[hidden_size]` FP16.
    pub proj_bias: Option<DeviceBuffer>,
    pub norm2_weight: DeviceBuffer,
    pub norm2_bias: Option<DeviceBuffer>,
    /// `[intermediate_size, hidden_size]` FP16 row-major.
    pub mlp_fc1_weight: DeviceBuffer,
    /// Optional `[intermediate_size]` FP16.
    pub mlp_fc1_bias: Option<DeviceBuffer>,
    /// `[hidden_size, intermediate_size]` FP16 row-major.
    pub mlp_fc2_weight: DeviceBuffer,
    /// Optional `[hidden_size]` FP16.
    pub mlp_fc2_bias: Option<DeviceBuffer>,
}

/// GPU device weights for a `VisionPatchMerger` (`m * m * hidden_size -> out_hidden_size`).
#[derive(Debug)]
pub struct VisionMergerWeights {
    /// `false` for main `merger` (`LayerNorm(hidden_size)` before 2x2 reshape);
    /// `true` for `deepstack_merger_list.{k}` (`LayerNorm(merge^2 * hidden_size)` after reshape).
    pub use_postshuffle_norm: bool,
    pub norm_weight: DeviceBuffer,
    pub norm_bias: Option<DeviceBuffer>,
    /// `[merged_dim, merged_dim]` FP16 row-major (`merged_dim = merge^2 * hidden_size`).
    pub fc1_weight: DeviceBuffer,
    /// Optional `[merged_dim]` FP16.
    pub fc1_bias: Option<DeviceBuffer>,
    /// `[out_hidden_size, merged_dim]` FP16 row-major.
    pub fc2_weight: DeviceBuffer,
    /// Optional `[out_hidden_size]` FP16.
    pub fc2_bias: Option<DeviceBuffer>,
}

/// Complete GPU weight set for `Qwen3VisionTransformer` real-GPU execution.
#[derive(Debug)]
pub struct VisionGpuWeights {
    /// Target CUDA device ordinal where these ViT weights reside (G06 multi-GPU safety).
    pub device_id: i32,
    /// Conv3d patch embed flattened as FP16 `[hidden_size, patch_dim]` row-major.
    pub patch_embed_weight: DeviceBuffer,
    /// Optional `[hidden_size]` FP16 (`patch_embed.proj.bias`).
    pub patch_embed_bias: Option<DeviceBuffer>,
    /// Learned 2D positional embedding table `[table_grid_h, table_grid_w, hidden_size]` FP16.
    pub pos_table: DeviceBuffer,
    pub table_grid_h: u32,
    pub table_grid_w: u32,
    pub layers: Vec<VisionLayerWeights>,
    pub merger: VisionMergerWeights,
    /// Optional per-layer DeepStack patch mergers keyed by ViT layer index.
    pub deepstack_mergers: Vec<(u32, VisionMergerWeights)>,
}

impl VisionLayerWeights {
    /// Total GPU VRAM bytes occupied by this layer's device buffers.
    pub fn byte_len(&self) -> usize {
        let opt = |b: &Option<DeviceBuffer>| b.as_ref().map_or(0, DeviceBuffer::len);
        self.norm1_weight.len()
            + opt(&self.norm1_bias)
            + self.qkv_weight.len()
            + opt(&self.qkv_bias)
            + self.proj_weight.len()
            + opt(&self.proj_bias)
            + self.norm2_weight.len()
            + opt(&self.norm2_bias)
            + self.mlp_fc1_weight.len()
            + opt(&self.mlp_fc1_bias)
            + self.mlp_fc2_weight.len()
            + opt(&self.mlp_fc2_bias)
    }
}

impl VisionMergerWeights {
    /// Total GPU VRAM bytes occupied by this merger's device buffers.
    pub fn byte_len(&self) -> usize {
        let opt = |b: &Option<DeviceBuffer>| b.as_ref().map_or(0, DeviceBuffer::len);
        self.norm_weight.len()
            + opt(&self.norm_bias)
            + self.fc1_weight.len()
            + opt(&self.fc1_bias)
            + self.fc2_weight.len()
            + opt(&self.fc2_bias)
    }
}

impl VisionGpuWeights {
    /// Total GPU VRAM bytes occupied by all device buffers in this weight set.
    pub fn byte_len(&self) -> usize {
        let opt = |b: &Option<DeviceBuffer>| b.as_ref().map_or(0, DeviceBuffer::len);
        let mut total = self.patch_embed_weight.len()
            + opt(&self.patch_embed_bias)
            + self.pos_table.len()
            + self.merger.byte_len();
        for lw in &self.layers {
            total = total.saturating_add(lw.byte_len());
        }
        for (_, mw) in &self.deepstack_mergers {
            total = total.saturating_add(mw.byte_len());
        }
        total
    }

    /// Validate every device buffer byte length against `geom` and `patch_dim`.
    pub fn validate(&self, geom: &VisionGeometry, patch_dim: usize) -> Result<()> {
        let hidden = geom.hidden_size as usize;
        let inter = geom.intermediate_size as usize;
        let out_hidden = geom.out_hidden_size as usize;
        let merge = geom.spatial_merge_size as usize;
        let merged_dim = merge * merge * hidden;

        if self.table_grid_h == 0 || self.table_grid_w == 0 {
            return Err(Sm75Error::InvalidConfig(
                "VisionGpuWeights table_grid_h/w must be > 0".to_string(),
            ));
        }
        check_bytes("patch_embed_weight", self.patch_embed_weight.len(), hidden * patch_dim * 2)?;
        if let Some(ref b) = self.patch_embed_bias {
            check_bytes("patch_embed_bias", b.len(), hidden * 2)?;
        }
        check_bytes(
            "pos_table",
            self.pos_table.len(),
            (self.table_grid_h as usize) * (self.table_grid_w as usize) * hidden * 2,
        )?;
        if self.layers.len() != geom.depth as usize {
            return Err(Sm75Error::InvalidConfig(format!(
                "VisionGpuWeights has {} layers, expected depth={}",
                self.layers.len(),
                geom.depth
            )));
        }
        for (idx, lw) in self.layers.iter().enumerate() {
            check_bytes(&format!("blocks.{idx}.norm1.weight"), lw.norm1_weight.len(), hidden * 2)?;
            if let Some(ref b) = lw.norm1_bias {
                check_bytes(&format!("blocks.{idx}.norm1.bias"), b.len(), hidden * 2)?;
            }
            check_bytes(
                &format!("blocks.{idx}.attn.qkv.weight"),
                lw.qkv_weight.len(),
                3 * hidden * hidden * 2,
            )?;
            if let Some(ref b) = lw.qkv_bias {
                check_bytes(&format!("blocks.{idx}.attn.qkv.bias"), b.len(), 3 * hidden * 2)?;
            }
            check_bytes(
                &format!("blocks.{idx}.attn.proj.weight"),
                lw.proj_weight.len(),
                hidden * hidden * 2,
            )?;
            if let Some(ref b) = lw.proj_bias {
                check_bytes(&format!("blocks.{idx}.attn.proj.bias"), b.len(), hidden * 2)?;
            }
            check_bytes(&format!("blocks.{idx}.norm2.weight"), lw.norm2_weight.len(), hidden * 2)?;
            if let Some(ref b) = lw.norm2_bias {
                check_bytes(&format!("blocks.{idx}.norm2.bias"), b.len(), hidden * 2)?;
            }
            check_bytes(
                &format!("blocks.{idx}.mlp.linear_fc1.weight"),
                lw.mlp_fc1_weight.len(),
                inter * hidden * 2,
            )?;
            if let Some(ref b) = lw.mlp_fc1_bias {
                check_bytes(&format!("blocks.{idx}.mlp.linear_fc1.bias"), b.len(), inter * 2)?;
            }
            check_bytes(
                &format!("blocks.{idx}.mlp.linear_fc2.weight"),
                lw.mlp_fc2_weight.len(),
                hidden * inter * 2,
            )?;
            if let Some(ref b) = lw.mlp_fc2_bias {
                check_bytes(&format!("blocks.{idx}.mlp.linear_fc2.bias"), b.len(), hidden * 2)?;
            }
        }
        validate_gpu_merger("merger", &self.merger, hidden, merged_dim, out_hidden)?;
        for &(layer_idx, ref mw) in &self.deepstack_mergers {
            if layer_idx >= geom.depth {
                return Err(Sm75Error::InvalidConfig(format!(
                    "deepstack_mergers layer_idx={layer_idx} >= depth={}",
                    geom.depth
                )));
            }
            validate_gpu_merger(
                &format!("deepstack_merger[{layer_idx}]"),
                mw,
                hidden,
                merged_dim,
                out_hidden,
            )?;
        }
        for &layer_idx in &geom.deepstack_visual_indexes {
            if !self
                .deepstack_mergers
                .iter()
                .any(|(idx, _)| *idx == layer_idx)
            {
                return Err(Sm75Error::InvalidConfig(format!(
                    "VisionGpuWeights missing deepstack_mergers entry for configured deepstack_visual_indexes layer {layer_idx}"
                )));
            }
        }
        Ok(())
    }

    /// Validate and upload a complete `VisionHostWeights` set into device memory on device 0.
    pub fn upload_from_host(
        runtime: &Arc<CudaRuntime>,
        geom: &VisionGeometry,
        host: &VisionHostWeights,
    ) -> Result<Self> {
        Self::upload_from_host_on_device(runtime, geom, host, 0)
    }

    /// Validate and upload a complete `VisionHostWeights` set into device memory on `device_id`,
    /// explicitly setting the thread-local CUDA device context prior to every allocation/H2D copy.
    pub fn upload_from_host_on_device(
        runtime: &Arc<CudaRuntime>,
        geom: &VisionGeometry,
        host: &VisionHostWeights,
        device_id: i32,
    ) -> Result<Self> {
        let patch_dim = PreprocessConfig::from_geometry(geom).patch_dim();
        host.validate(geom, patch_dim)?;
        runtime.set_device(device_id)?;

        let mut layers = Vec::with_capacity(host.layers.len());
        for lw in &host.layers {
            layers.push(VisionLayerWeights {
                norm1_weight: upload_f16_buf(runtime, &lw.norm1_weight)?,
                norm1_bias: upload_opt_f16_buf(runtime, lw.norm1_bias.as_deref())?,
                qkv_weight: upload_f16_buf(runtime, &lw.qkv_weight)?,
                qkv_bias: upload_opt_f16_buf(runtime, lw.qkv_bias.as_deref())?,
                proj_weight: upload_f16_buf(runtime, &lw.proj_weight)?,
                proj_bias: upload_opt_f16_buf(runtime, lw.proj_bias.as_deref())?,
                norm2_weight: upload_f16_buf(runtime, &lw.norm2_weight)?,
                norm2_bias: upload_opt_f16_buf(runtime, lw.norm2_bias.as_deref())?,
                mlp_fc1_weight: upload_f16_buf(runtime, &lw.mlp_fc1_weight)?,
                mlp_fc1_bias: upload_opt_f16_buf(runtime, lw.mlp_fc1_bias.as_deref())?,
                mlp_fc2_weight: upload_f16_buf(runtime, &lw.mlp_fc2_weight)?,
                mlp_fc2_bias: upload_opt_f16_buf(runtime, lw.mlp_fc2_bias.as_deref())?,
            });
        }

        let merger = upload_merger_weights(runtime, &host.merger)?;
        let mut deepstack_mergers = Vec::with_capacity(host.deepstack_mergers.len());
        for &(layer_idx, ref mw) in &host.deepstack_mergers {
            deepstack_mergers.push((layer_idx, upload_merger_weights(runtime, mw)?));
        }

        Ok(Self {
            device_id,
            patch_embed_weight: upload_f16_buf(runtime, &host.patch_embed_weight)?,
            patch_embed_bias: upload_opt_f16_buf(runtime, host.patch_embed_bias.as_deref())?,
            pos_table: upload_f16_buf(runtime, &host.pos_table)?,
            table_grid_h: host.table_grid_h,
            table_grid_w: host.table_grid_w,
            layers,
            merger,
            deepstack_mergers,
        })
    }
}

/// Build a canonical model/weight identity tag for `VisionEmbedKey`.
pub fn compute_qwen_model_tag(
    geom: &VisionGeometry,
    table_grid_h: u32,
    table_grid_w: u32,
    weight_fingerprint: Option<[u8; 32]>,
) -> String {
    let suffix = match weight_fingerprint {
        Some(fp) => {
            let mut hex = String::with_capacity(16);
            for &b in &fp[..8] {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                hex.push(HEX[(b >> 4) as usize] as char);
                hex.push(HEX[(b & 0x0f) as usize] as char);
            }
            format!("fp={hex}")
        }
        None => "mock".to_string(),
    };
    format!(
        "qwen3_vit:d{}_h{}_o{}_g{}x{}:{suffix}",
        geom.depth, geom.hidden_size, geom.out_hidden_size, table_grid_h, table_grid_w
    )
}

pub(super) fn hash_u16_slice(hasher: &mut Sha256, label: &[u8], data: &[u16], full: bool) {
    hasher.update(label);
    hasher.update((data.len() as u64).to_le_bytes());
    let bytes = u16_slice_as_bytes(data);
    if full || bytes.len() <= 8192 {
        hasher.update(bytes);
        return;
    }
    // Sample evenly spaced 4 KiB-aligned windows plus head/tail so 1 GiB weights fingerprint in <1 ms.
    let windows = 8usize;
    let win_len = 512usize.min(bytes.len());
    let span = bytes.len() - win_len;
    for w in 0..windows {
        let off = (span * w) / (windows - 1);
        hasher.update(&bytes[off..off + win_len]);
    }
}

pub(super) fn hash_weights_inner(weights: &VisionHostWeights, full: bool) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(if full {
        b"sm75-qwen-vit-wfp-full-v1:".as_slice()
    } else {
        b"sm75-qwen-vit-wfp-fast-v1:".as_slice()
    });
    hasher.update(weights.table_grid_h.to_le_bytes());
    hasher.update(weights.table_grid_w.to_le_bytes());
    hasher.update((weights.layers.len() as u32).to_le_bytes());
    hasher.update((weights.deepstack_mergers.len() as u32).to_le_bytes());

    let hash_opt = |h: &mut Sha256, label: &[u8], opt: &Option<Vec<u16>>| match opt {
        Some(v) => {
            h.update([1u8]);
            hash_u16_slice(h, label, v, true);
        }
        None => h.update([0u8]),
    };

    hash_u16_slice(&mut hasher, b"pe", &weights.patch_embed_weight, full);
    hash_opt(&mut hasher, b"peb", &weights.patch_embed_bias);
    hash_u16_slice(&mut hasher, b"pos", &weights.pos_table, full);

    for (idx, lw) in weights.layers.iter().enumerate() {
        hasher.update((idx as u32).to_le_bytes());
        hash_u16_slice(&mut hasher, b"n1", &lw.norm1_weight, true);
        hash_opt(&mut hasher, b"n1b", &lw.norm1_bias);
        hash_u16_slice(&mut hasher, b"qkv", &lw.qkv_weight, full);
        hash_opt(&mut hasher, b"qkvb", &lw.qkv_bias);
        hash_u16_slice(&mut hasher, b"pj", &lw.proj_weight, full);
        hash_opt(&mut hasher, b"pjb", &lw.proj_bias);
        hash_u16_slice(&mut hasher, b"n2", &lw.norm2_weight, true);
        hash_opt(&mut hasher, b"n2b", &lw.norm2_bias);
        hash_u16_slice(&mut hasher, b"fc1", &lw.mlp_fc1_weight, full);
        hash_opt(&mut hasher, b"fc1b", &lw.mlp_fc1_bias);
        hash_u16_slice(&mut hasher, b"fc2", &lw.mlp_fc2_weight, full);
        hash_opt(&mut hasher, b"fc2b", &lw.mlp_fc2_bias);
    }

    let hash_merger = |h: &mut Sha256, tag: &[u8], mw: &VisionMergerHostWeights| {
        h.update(tag);
        h.update([u8::from(mw.use_postshuffle_norm)]);
        hash_u16_slice(h, b"mn", &mw.norm_weight, true);
        hash_opt(h, b"mnb", &mw.norm_bias);
        hash_u16_slice(h, b"mfc1", &mw.fc1_weight, full);
        hash_opt(h, b"mfc1b", &mw.fc1_bias);
        hash_u16_slice(h, b"mfc2", &mw.fc2_weight, full);
        hash_opt(h, b"mfc2b", &mw.fc2_bias);
    };

    hash_merger(&mut hasher, b"merger", &weights.merger);
    for &(layer_idx, ref mw) in &weights.deepstack_mergers {
        hasher.update(layer_idx.to_le_bytes());
        hash_merger(&mut hasher, b"ds", mw);
    }
    hasher.finalize().into()
}

/// Compute a full SHA-256 fingerprint over every tensor byte in `VisionHostWeights`.
pub fn compute_host_weights_fingerprint(weights: &VisionHostWeights) -> [u8; 32] {
    hash_weights_inner(weights, true)
}

/// Compute a fast fingerprint over `VisionHostWeights`: full SHA-256 when `<= 16 MiB`, or full
/// shapes/norms/biases + evenly sampled pages across large matrices when `> 16 MiB`.
pub fn compute_fast_weights_fingerprint(weights: &VisionHostWeights) -> [u8; 32] {
    let full = weights.byte_len() <= FULL_FINGERPRINT_MAX_BYTES;
    hash_weights_inner(weights, full)
}


pub(super) fn check_len(name: &str, actual: usize, expected: usize) -> Result<()> {
    if actual != expected {
        return Err(Sm75Error::InvalidConfig(format!(
            "VisionHostWeights {name} len={actual}, expected={expected}"
        )));
    }
    Ok(())
}

pub(super) fn check_bytes(name: &str, actual: usize, expected: usize) -> Result<()> {
    if actual != expected {
        return Err(Sm75Error::InvalidConfig(format!(
            "VisionGpuWeights {name} bytes={actual}, expected={expected}"
        )));
    }
    Ok(())
}

pub(super) fn validate_host_merger(
    name: &str,
    mw: &VisionMergerHostWeights,
    hidden: usize,
    merged_dim: usize,
    out_hidden: usize,
) -> Result<()> {
    let norm_dim = if mw.use_postshuffle_norm {
        merged_dim
    } else {
        hidden
    };
    check_len(&format!("{name}.norm.weight"), mw.norm_weight.len(), norm_dim)?;
    if let Some(ref b) = mw.norm_bias {
        check_len(&format!("{name}.norm.bias"), b.len(), norm_dim)?;
    }
    check_len(
        &format!("{name}.linear_fc1.weight"),
        mw.fc1_weight.len(),
        merged_dim * merged_dim,
    )?;
    if let Some(ref b) = mw.fc1_bias {
        check_len(&format!("{name}.linear_fc1.bias"), b.len(), merged_dim)?;
    }
    check_len(
        &format!("{name}.linear_fc2.weight"),
        mw.fc2_weight.len(),
        out_hidden * merged_dim,
    )?;
    if let Some(ref b) = mw.fc2_bias {
        check_len(&format!("{name}.linear_fc2.bias"), b.len(), out_hidden)?;
    }
    Ok(())
}

pub(super) fn validate_gpu_merger(
    name: &str,
    mw: &VisionMergerWeights,
    hidden: usize,
    merged_dim: usize,
    out_hidden: usize,
) -> Result<()> {
    let norm_dim = if mw.use_postshuffle_norm {
        merged_dim
    } else {
        hidden
    };
    check_bytes(&format!("{name}.norm.weight"), mw.norm_weight.len(), norm_dim * 2)?;
    if let Some(ref b) = mw.norm_bias {
        check_bytes(&format!("{name}.norm.bias"), b.len(), norm_dim * 2)?;
    }
    check_bytes(
        &format!("{name}.linear_fc1.weight"),
        mw.fc1_weight.len(),
        merged_dim * merged_dim * 2,
    )?;
    if let Some(ref b) = mw.fc1_bias {
        check_bytes(&format!("{name}.linear_fc1.bias"), b.len(), merged_dim * 2)?;
    }
    check_bytes(
        &format!("{name}.linear_fc2.weight"),
        mw.fc2_weight.len(),
        out_hidden * merged_dim * 2,
    )?;
    if let Some(ref b) = mw.fc2_bias {
        check_bytes(&format!("{name}.linear_fc2.bias"), b.len(), out_hidden * 2)?;
    }
    Ok(())
}

pub(super) fn upload_f16_buf(runtime: &Arc<CudaRuntime>, data: &[u16]) -> Result<DeviceBuffer> {
    let bytes = u16_slice_as_bytes(data);
    let mut buf = runtime.alloc_device(bytes.len())?;
    buf.copy_from_host(bytes)?;
    Ok(buf)
}

pub(super) fn upload_opt_f16_buf(
    runtime: &Arc<CudaRuntime>,
    data: Option<&[u16]>,
) -> Result<Option<DeviceBuffer>> {
    match data {
        Some(slice) => Ok(Some(upload_f16_buf(runtime, slice)?)),
        None => Ok(None),
    }
}

pub(super) fn upload_merger_weights(
    runtime: &Arc<CudaRuntime>,
    mw: &VisionMergerHostWeights,
) -> Result<VisionMergerWeights> {
    Ok(VisionMergerWeights {
        use_postshuffle_norm: mw.use_postshuffle_norm,
        norm_weight: upload_f16_buf(runtime, &mw.norm_weight)?,
        norm_bias: upload_opt_f16_buf(runtime, mw.norm_bias.as_deref())?,
        fc1_weight: upload_f16_buf(runtime, &mw.fc1_weight)?,
        fc1_bias: upload_opt_f16_buf(runtime, mw.fc1_bias.as_deref())?,
        fc2_weight: upload_f16_buf(runtime, &mw.fc2_weight)?,
        fc2_bias: upload_opt_f16_buf(runtime, mw.fc2_bias.as_deref())?,
    })
}

#[inline]
pub(super) fn opt_dev_ptr(buf: Option<&DeviceBuffer>) -> *const c_void {
    match buf {
        Some(b) => b.as_ptr().cast(),
        None => std::ptr::null(),
    }
}

pub(super) fn extract_json_object_for_key<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let pos = json.find(&needle)?;
    let rest = &json[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if !after.starts_with('{') {
        return None;
    }
    let bytes = after.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&after[..=i]);
                }
            }
            _ => {}
        }
    }
    None
}

pub(super) fn parse_json_u32_in_obj(json: &str, key: &str) -> Option<u32> {
    let needle = format!("\"{key}\"");
    let pos = json.find(&needle)?;
    let rest = &json[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let end = after
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(after.len());
    if end == 0 {
        return None;
    }
    after[..end].parse::<u32>().ok()
}

pub(super) fn parse_json_u32_array_in_obj(json: &str, key: &str) -> Result<Option<Vec<u32>>> {
    let needle = format!("\"{key}\"");
    let Some(pos) = json.find(&needle) else {
        return Ok(None);
    };
    let rest = &json[pos + needle.len()..];
    let Some(colon) = rest.find(':') else {
        return Ok(None);
    };
    let after = rest[colon + 1..].trim_start();
    if after.starts_with("null") {
        return Ok(Some(Vec::new()));
    }
    if !after.starts_with('[') {
        return Err(Sm75Error::InvalidConfig(format!(
            "vision_config.{key} expected JSON array"
        )));
    }
    let close = after.find(']').ok_or_else(|| {
        Sm75Error::InvalidConfig(format!("vision_config.{key} unterminated JSON array"))
    })?;
    let inner = after[1..close].trim();
    if inner.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let mut vals = Vec::new();
    for item in inner.split(',') {
        let tok = item.trim();
        let v = tok.parse::<u32>().map_err(|_| {
            Sm75Error::InvalidConfig(format!(
                "vision_config.{key} invalid unsigned integer entry '{tok}'"
            ))
        })?;
        vals.push(v);
    }
    Ok(Some(vals))
}

#[inline]
pub(super) fn u16_slice_as_bytes(slice: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

#[inline]
pub(super) fn u16_slice_as_mut_bytes(slice: &mut [u16]) -> &mut [u8] {
    unsafe {
        std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(slice))
    }
}

#[inline]
pub(super) fn i32_slice_as_bytes(slice: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

#[inline]
pub(super) fn f32_slice_as_bytes(slice: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

