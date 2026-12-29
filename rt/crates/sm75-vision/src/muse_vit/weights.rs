//! Configuration, weight structs, checkpoint keys, fingerprinting, and upload helpers for `MuseVisionTransformer`.

use super::*;

/// Architecture configuration for `MuseVisionTransformer` (`Muse-Glimmer-1.5-30B-NVFP4`).
#[derive(Debug, Clone, PartialEq)]
pub struct MuseVisionConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub layer_norm_eps: f32,
    pub pos_emb_height: usize,
    pub pos_emb_width: usize,
    pub rope_theta: f64,
    pub use_ij_pos_encoding: bool,
    pub patch_size: usize,
    pub merge_size: usize,
    pub temporal_patch_size: usize,
    pub max_image_tokens: u32,
    pub adapter_hidden_size: usize,
    pub out_hidden_size: usize,
    /// `true` for `window_attention`, `false` for `full_attention`.
    pub layer_is_window: Vec<bool>,
}

impl MuseVisionConfig {
    /// Exact default geometry for `Muse-Glimmer-1.5-30B-NVFP4` (50L ViT-G/14, 3:1 window/full).
    pub fn muse_glimmer_1_5_default() -> Self {
        let mut layer_is_window = Vec::with_capacity(MUSE_VISION_NUM_LAYERS);
        for i in 0..MUSE_VISION_NUM_LAYERS {
            // L0..L47: 3:1 window/full (full at 3,7,...,47); L48: window; L49: full.
            let is_full = (i + 1) % 4 == 0 || i == MUSE_VISION_NUM_LAYERS - 1;
            layer_is_window.push(!is_full);
        }
        Self {
            num_layers: MUSE_VISION_NUM_LAYERS,
            hidden_size: MUSE_VISION_HIDDEN_SIZE,
            intermediate_size: MUSE_VISION_INTERMEDIATE_SIZE,
            num_heads: MUSE_VISION_NUM_HEADS,
            layer_norm_eps: MUSE_VISION_NORM_EPS,
            pos_emb_height: MUSE_VISION_POS_EMB_SIDE,
            pos_emb_width: MUSE_VISION_POS_EMB_SIDE,
            rope_theta: MUSE_VISION_ROPE_THETA,
            use_ij_pos_encoding: true,
            patch_size: MUSE_PATCH_SIZE as usize,
            merge_size: MUSE_MERGE_SIZE as usize,
            temporal_patch_size: MUSE_TEMPORAL_PATCH_SIZE as usize,
            max_image_tokens: MUSE_MAX_IMAGE_TOKENS,
            adapter_hidden_size: MUSE_VISION_ADAPTER_HIDDEN_SIZE,
            out_hidden_size: MUSE_VISION_OUT_HIDDEN_SIZE,
            layer_is_window,
        }
    }

    /// Parse `MuseVisionConfig` from a HuggingFace `config.json` string.
    ///
    /// Note: top-level `out_hidden_size` in Muse's `config.json` is `6144` (adapter input),
    /// while the final `model.vision_projection.weight` outputs `text_config.hidden_size` (`6656`).
    pub fn from_config_json(config_json: &str) -> Result<Self> {
        let mut cfg = Self::muse_glimmer_1_5_default();
        if let Some(val) = parse_json_usize_in_obj(config_json, "projector_hidden_size") {
            cfg.adapter_hidden_size = val;
        }
        if let Some(tc) = extract_json_object_for_key(config_json, "text_config") {
            if let Some(val) = parse_json_usize_in_obj(tc, "hidden_size") {
                cfg.out_hidden_size = val;
            }
        }
        let vc = extract_json_object_for_key(config_json, "vision_config").unwrap_or(config_json);
        if let Some(v) = parse_json_usize_in_obj(vc, "num_hidden_layers") {
            cfg.num_layers = v;
        }
        if let Some(v) = parse_json_usize_in_obj(vc, "hidden_size") {
            cfg.hidden_size = v;
        }
        if let Some(v) = parse_json_usize_in_obj(vc, "intermediate_size") {
            cfg.intermediate_size = v;
        }
        if let Some(v) = parse_json_usize_in_obj(vc, "num_attention_heads") {
            cfg.num_heads = v;
        }
        if let Some(v) = parse_json_f32_in_obj(vc, "layer_norm_eps") {
            cfg.layer_norm_eps = v;
        }
        if let Some(v) = parse_json_usize_in_obj(vc, "pos_emb_height") {
            cfg.pos_emb_height = v;
        }
        if let Some(v) = parse_json_usize_in_obj(vc, "pos_emb_width") {
            cfg.pos_emb_width = v;
        }
        if let Some(v) = parse_json_usize_in_obj(vc, "patch_size") {
            cfg.patch_size = v;
        }
        if let Some(v) = parse_json_usize_in_obj(vc, "merge_size") {
            cfg.merge_size = v;
        }
        if let Some(v) = parse_json_usize_in_obj(vc, "patch_temporal") {
            cfg.temporal_patch_size = v;
        }
        if let Some(v) = parse_json_bool_in_obj(vc, "use_ij_pos_encoding") {
            cfg.use_ij_pos_encoding = v;
        }
        if let Some(rope) = extract_json_object_for_key(vc, "rope_parameters") {
            if let Some(v) = parse_json_f64_in_obj(rope, "rope_theta") {
                cfg.rope_theta = v;
            }
        }
        if let Some(types) = parse_json_string_array_in_obj(vc, "layer_types")? {
            cfg.layer_is_window = types
                .into_iter()
                .map(|s| match s.as_str() {
                    "window_attention" => Ok(true),
                    "full_attention" => Ok(false),
                    other => Err(Sm75Error::InvalidConfig(format!(
                        "unsupported Muse vision layer_type '{other}'"
                    ))),
                })
                .collect::<Result<Vec<_>>>()?;
        } else if cfg.layer_is_window.len() != cfg.num_layers {
            cfg.layer_is_window = (0..cfg.num_layers)
                .map(|i| !((i + 1) % 4 == 0 || i + 1 == cfg.num_layers))
                .collect();
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.num_layers == 0 || self.layer_is_window.len() != self.num_layers {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseVisionConfig layer_is_window len={} != num_layers={}",
                self.layer_is_window.len(),
                self.num_layers
            )));
        }
        if self.hidden_size == 0 || self.num_heads == 0 || self.hidden_size % self.num_heads != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseVisionConfig hidden_size={} must be positive and divisible by num_heads={}",
                self.hidden_size, self.num_heads
            )));
        }
        let head_dim = self.head_dim();
        if head_dim == 0 || head_dim % 4 != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseVisionConfig head_dim={head_dim} must be positive and divisible by 4"
            )));
        }
        if self.pos_emb_height == 0 || self.pos_emb_height != self.pos_emb_width {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseVisionConfig requires square pos_emb table, got {}x{}",
                self.pos_emb_height, self.pos_emb_width
            )));
        }
        if self.patch_size == 0
            || self.merge_size == 0
            || self.temporal_patch_size == 0
            || self.intermediate_size == 0
            || self.adapter_hidden_size == 0
            || self.out_hidden_size == 0
        {
            return Err(Sm75Error::InvalidConfig(
                "MuseVisionConfig dimensions must all be > 0".to_string(),
            ));
        }
        if self.max_image_tokens == 0 || self.max_image_tokens > MUSE_MAX_IMAGE_TOKENS {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseVisionConfig max_image_tokens={} must be in [1, {MUSE_MAX_IMAGE_TOKENS}]",
                self.max_image_tokens
            )));
        }
        if !self.layer_norm_eps.is_finite() || self.layer_norm_eps < 0.0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseVisionConfig invalid layer_norm_eps={}",
                self.layer_norm_eps
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseVisionConfig invalid rope_theta={}",
                self.rope_theta
            )));
        }
        Ok(())
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    #[inline]
    pub fn patch_width(&self) -> usize {
        3 * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    #[inline]
    pub fn merged_dim(&self) -> usize {
        self.merge_size * self.merge_size * self.hidden_size
    }
}

/// Canonical safetensors keys for `Muse-Glimmer-1.5-30B-NVFP4` vision weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseVisionWeightKeys;

impl MuseVisionWeightKeys {
    pub const PATCH_EMBED_WEIGHT: &'static str =
        "model.vision_tower.patch_embedder.patch_embedding.weight";
    pub const POS_EMBED_TABLE: &'static str =
        "model.vision_tower.patch_embedder.position_embedding_table.weight";
    pub const LN_PRE_WEIGHT: &'static str = "model.vision_tower.ln_pre.weight";
    pub const LN_PRE_BIAS: &'static str = "model.vision_tower.ln_pre.bias";
    pub const LN_POST_WEIGHT: &'static str = "model.vision_tower.ln_post.weight";
    pub const LN_POST_BIAS: &'static str = "model.vision_tower.ln_post.bias";
    pub const ADAPTER_FC1_WEIGHT: &'static str = "model.vision_adapter.fc1.weight";
    pub const ADAPTER_FC2_WEIGHT: &'static str = "model.vision_adapter.fc2.weight";
    pub const PROJECTION_WEIGHT: &'static str = "model.vision_projection.weight";

    pub fn layer_prefix(layer: usize) -> String {
        format!("model.vision_tower.layers.{layer}")
    }

    pub fn all_required_keys(cfg: &MuseVisionConfig) -> Vec<String> {
        let mut keys = Vec::with_capacity(9 + cfg.num_layers * 23);
        keys.push(Self::PATCH_EMBED_WEIGHT.to_string());
        keys.push(Self::POS_EMBED_TABLE.to_string());
        keys.push(Self::LN_PRE_WEIGHT.to_string());
        keys.push(Self::LN_PRE_BIAS.to_string());
        keys.push(Self::LN_POST_WEIGHT.to_string());
        keys.push(Self::LN_POST_BIAS.to_string());
        for i in 0..cfg.num_layers {
            let p = Self::layer_prefix(i);
            keys.push(format!("{p}.norm1.weight"));
            keys.push(format!("{p}.norm1.bias"));
            for proj in ["q_proj", "k_proj", "v_proj", "proj"] {
                keys.push(format!("{p}.attn.{proj}.weight"));
                keys.push(format!("{p}.attn.{proj}.weight_scale_inv"));
                keys.push(format!("{p}.attn.{proj}.bias"));
            }
            keys.push(format!("{p}.norm2.weight"));
            keys.push(format!("{p}.norm2.bias"));
            keys.push(format!("{p}.mlp.fc1.weight"));
            keys.push(format!("{p}.mlp.fc1.weight_scale"));
            keys.push(format!("{p}.mlp.fc1.weight_scale_2"));
            keys.push(format!("{p}.mlp.fc1.bias"));
            keys.push(format!("{p}.mlp.fc2.weight"));
            keys.push(format!("{p}.mlp.fc2.weight_scale_inv"));
            keys.push(format!("{p}.mlp.fc2.bias"));
        }
        keys.push(Self::ADAPTER_FC1_WEIGHT.to_string());
        keys.push(Self::ADAPTER_FC2_WEIGHT.to_string());
        keys.push(Self::PROJECTION_WEIGHT.to_string());
        keys
    }
}

/// Unquantized BF16/FP32 matrix stored natively in Host RAM (`patch_embed`, `adapter`, `projection`).
#[derive(Debug, Clone)]
pub enum MuseDenseWeight {
    Bf16 { data: Vec<u16>, n: usize, k: usize },
    F32 { data: Vec<f32>, n: usize, k: usize },
}

impl MuseDenseWeight {
    pub fn shape(&self) -> (usize, usize) {
        match self {
            Self::Bf16 { n, k, .. } | Self::F32 { n, k, .. } => (*n, *k),
        }
    }

    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf16 { data, .. } => data.len() * 2,
            Self::F32 { data, .. } => data.len() * 4,
        }
    }

    pub fn validate(&self, name: &str, exp_n: usize, exp_k: usize) -> Result<()> {
        let (n, k) = self.shape();
        if n != exp_n || k != exp_k {
            return Err(Sm75Error::InvalidConfig(format!(
                "{name} shape [{n}, {k}] != expected [{exp_n}, {exp_k}]"
            )));
        }
        let actual_len = match self {
            Self::Bf16 { data, .. } => data.len(),
            Self::F32 { data, .. } => data.len(),
        };
        check_eq(name, actual_len, exp_n * exp_k)
    }

    pub fn decode_row_f32(&self, row: usize, dst: &mut [f32]) {
        match self {
            Self::Bf16 { data, k, .. } => {
                let src = &data[row * *k..(row + 1) * *k];
                for (d, &bits) in dst.iter_mut().zip(src.iter()) {
                    *d = bf16_to_f32(bits);
                }
            }
            Self::F32 { data, k, .. } => {
                dst.copy_from_slice(&data[row * *k..(row + 1) * *k]);
            }
        }
    }

    pub fn to_f16_vec(&self) -> Vec<u16> {
        let (n, k) = self.shape();
        let mut out = vec![0u16; n * k];
        self.write_to_f16_unchecked(&mut out);
        out
    }

    /// Parallel-accelerated BF16/FP32 -> FP16 conversion directly into a reusable staging slice.
    pub fn to_f16_into(&self, dst: &mut [u16]) -> Result<()> {
        let (n, k) = self.shape();
        let expected = n * k;
        if dst.len() != expected {
            return Err(Sm75Error::Vision(format!(
                "MuseDenseWeight::to_f16_into len mismatch: dst={}, expected={expected}",
                dst.len()
            )));
        }
        self.write_to_f16_unchecked(dst);
        Ok(())
    }

    fn write_to_f16_unchecked(&self, dst: &mut [u16]) {
        let total = dst.len();
        if total == 0 {
            return;
        }
        let threads = muse_num_threads();
        match self {
            Self::Bf16 { data, .. } => {
                if total < MUSE_PARALLEL_MIN_ELEMS || threads <= 1 {
                    for (d, &bits) in dst.iter_mut().zip(data.iter()) {
                        *d = f32_to_f16_clamped(bf16_to_f32(bits));
                    }
                } else {
                    let chunk_len = total.div_ceil(threads);
                    std::thread::scope(|scope| {
                        let mut it = dst.chunks_mut(chunk_len).zip(data.chunks(chunk_len));
                        let first = it.next();
                        for (dc, sc) in it {
                            scope.spawn(move || {
                                for (d, &bits) in dc.iter_mut().zip(sc.iter()) {
                                    *d = f32_to_f16_clamped(bf16_to_f32(bits));
                                }
                            });
                        }
                        if let Some((dc, sc)) = first {
                            for (d, &bits) in dc.iter_mut().zip(sc.iter()) {
                                *d = f32_to_f16_clamped(bf16_to_f32(bits));
                            }
                        }
                    });
                }
            }
            Self::F32 { data, .. } => {
                if total < MUSE_PARALLEL_MIN_ELEMS || threads <= 1 {
                    write_f32_to_f16_slice(data, dst);
                } else {
                    let chunk_len = total.div_ceil(threads);
                    std::thread::scope(|scope| {
                        let mut it = dst.chunks_mut(chunk_len).zip(data.chunks(chunk_len));
                        let first = it.next();
                        for (dc, sc) in it {
                            scope.spawn(move || write_f32_to_f16_slice(sc, dc));
                        }
                        if let Some((dc, sc)) = first {
                            write_f32_to_f16_slice(sc, dc);
                        }
                    });
                }
            }
        }
    }
}

/// Packed ModelOpt `W4A16_NVFP4` linear weight (`mlp.fc1`).
#[derive(Debug, Clone)]
pub struct MuseNvfp4Weight {
    /// `[n, k/2]` packed FP4 E2M1 nibbles (low nibble = even col, high nibble = odd col).
    pub packed: Vec<u8>,
    /// `[n, k/16]` FP8 E4M3FN block scales (one per 16 weights).
    pub scales_e4m3: Vec<u8>,
    /// Per-tensor FP32 global scale (`amax / 2688.0`).
    pub weight_scale_2: f32,
    /// Optional `[n]` FP32 bias.
    pub bias: Option<Vec<f32>>,
    pub n: usize,
    pub k: usize,
}

impl MuseNvfp4Weight {
    pub fn byte_len(&self) -> usize {
        self.packed.len()
            + self.scales_e4m3.len()
            + 4
            + self.bias.as_ref().map_or(0, |b| b.len() * 4)
    }

    pub fn validate(&self, name: &str, exp_n: usize, exp_k: usize) -> Result<()> {
        if self.n != exp_n || self.k != exp_k || exp_k % 16 != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "{name} NVFP4 shape [{}, {}] invalid (expected [{exp_n}, {exp_k}], k % 16 == 0)",
                self.n, self.k
            )));
        }
        check_eq(&format!("{name}.weight"), self.packed.len(), exp_n * (exp_k / 2))?;
        check_eq(
            &format!("{name}.weight_scale"),
            self.scales_e4m3.len(),
            exp_n * (exp_k / 16),
        )?;
        if !self.weight_scale_2.is_finite() {
            return Err(Sm75Error::InvalidConfig(format!(
                "{name}.weight_scale_2 must be finite, got {}",
                self.weight_scale_2
            )));
        }
        if let Some(ref b) = self.bias {
            check_eq(&format!("{name}.bias"), b.len(), exp_n)?;
        }
        Ok(())
    }

    pub fn decode_row_f32(&self, row: usize, dst: &mut [f32]) -> Result<()> {
        let row_p = self.k / 2;
        let row_s = self.k / 16;
        dequantize_nvfp4_row(
            &self.packed[row * row_p..(row + 1) * row_p],
            &self.scales_e4m3[row * row_s..(row + 1) * row_s],
            self.weight_scale_2,
            dst,
        )
    }

    pub fn dequantize_f32(&self) -> Result<Vec<f32>> {
        dequantize_nvfp4_matrix(&self.packed, &self.scales_e4m3, self.weight_scale_2, self.n, self.k)
    }

    pub fn dequantize_f16(&self) -> Result<Vec<u16>> {
        let mut out = vec![0u16; self.n * self.k];
        self.dequantize_f16_into(&mut out)?;
        Ok(out)
    }

    /// Parallel LUT-accelerated `W4A16_NVFP4 -> FP16` dequantization directly into `dst`
    /// (zero extra heap allocations; bit-exact to `f32_to_f16_clamped(E2M1 * e4m3 * s2)`).
    pub fn dequantize_f16_into(&self, dst: &mut [u16]) -> Result<()> {
        let n = self.n;
        let k = self.k;
        if k % 16 != 0 {
            return Err(Sm75Error::Vision(format!(
                "MuseNvfp4Weight::dequantize_f16_into requires k % 16 == 0, got k={k}"
            )));
        }
        let expected = n * k;
        let row_p = k / 2;
        let row_s = k / 16;
        if dst.len() != expected
            || self.packed.len() != n * row_p
            || self.scales_e4m3.len() != n * row_s
        {
            return Err(Sm75Error::Vision(format!(
                "MuseNvfp4Weight::dequantize_f16_into shape mismatch: n={n}, k={k}, dst={}",
                dst.len()
            )));
        }
        if !self.weight_scale_2.is_finite() {
            return Err(Sm75Error::Vision(format!(
                "MuseNvfp4Weight::dequantize_f16_into non-finite weight_scale_2={}",
                self.weight_scale_2
            )));
        }
        if expected == 0 {
            return Ok(());
        }

        let packed = self.packed.as_slice();
        let scales = self.scales_e4m3.as_slice();
        let s2 = self.weight_scale_2;
        let lut = fp8_e4m3fn_lut();
        let threads = muse_num_threads().min(n);

        if expected < MUSE_PARALLEL_MIN_ELEMS || threads <= 1 {
            dequantize_nvfp4_f16_rows(packed, scales, s2, lut, 0, k, dst);
        } else {
            let rows_per_chunk = n.div_ceil(threads);
            let chunk_elems = rows_per_chunk * k;
            std::thread::scope(|scope| {
                let mut it = dst.chunks_mut(chunk_elems).enumerate();
                let first = it.next();
                for (tid, dst_chunk) in it {
                    let r_start = tid * rows_per_chunk;
                    scope.spawn(move || {
                        dequantize_nvfp4_f16_rows(packed, scales, s2, lut, r_start, k, dst_chunk);
                    });
                }
                if let Some((tid, dst_chunk)) = first {
                    let r_start = tid * rows_per_chunk;
                    dequantize_nvfp4_f16_rows(packed, scales, s2, lut, r_start, k, dst_chunk);
                }
            });
        }
        Ok(())
    }
}

/// Packed `MXFP8` linear weight (`attn.{q_proj,k_proj,v_proj,proj}` & `mlp.fc2`).
#[derive(Debug, Clone)]
pub struct MuseMxfp8Weight {
    /// `[n, k]` FP8 E4M3FN quantized weights.
    pub weight_e4m3: Vec<u8>,
    /// `[n, k/32]` E8M0 unsigned shared exponent scales (one per 32 weights).
    pub scales_e8m0: Vec<u8>,
    /// Optional `[n]` FP32 bias.
    pub bias: Option<Vec<f32>>,
    pub n: usize,
    pub k: usize,
}

impl MuseMxfp8Weight {
    pub fn byte_len(&self) -> usize {
        self.weight_e4m3.len()
            + self.scales_e8m0.len()
            + self.bias.as_ref().map_or(0, |b| b.len() * 4)
    }

    pub fn validate(&self, name: &str, exp_n: usize, exp_k: usize) -> Result<()> {
        if self.n != exp_n || self.k != exp_k || exp_k % 32 != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "{name} MXFP8 shape [{}, {}] invalid (expected [{exp_n}, {exp_k}], k % 32 == 0)",
                self.n, self.k
            )));
        }
        check_eq(&format!("{name}.weight"), self.weight_e4m3.len(), exp_n * exp_k)?;
        check_eq(
            &format!("{name}.weight_scale_inv"),
            self.scales_e8m0.len(),
            exp_n * (exp_k / 32),
        )?;
        if let Some(ref b) = self.bias {
            check_eq(&format!("{name}.bias"), b.len(), exp_n)?;
        }
        Ok(())
    }

    pub fn decode_row_f32(&self, row: usize, dst: &mut [f32]) -> Result<()> {
        let row_s = self.k / 32;
        dequantize_mxfp8_row(
            &self.weight_e4m3[row * self.k..(row + 1) * self.k],
            &self.scales_e8m0[row * row_s..(row + 1) * row_s],
            dst,
        )
    }

    pub fn dequantize_f32(&self) -> Result<Vec<f32>> {
        dequantize_mxfp8_matrix(&self.weight_e4m3, &self.scales_e8m0, self.n, self.k)
    }

    pub fn dequantize_f16(&self) -> Result<Vec<u16>> {
        let mut out = vec![0u16; self.n * self.k];
        self.dequantize_f16_into(&mut out)?;
        Ok(out)
    }

    /// Parallel LUT-accelerated `MXFP8 (e4m3fn + e8m0) -> FP16` dequantization directly into `dst`
    /// (zero extra heap allocations).
    pub fn dequantize_f16_into(&self, dst: &mut [u16]) -> Result<()> {
        let n = self.n;
        let k = self.k;
        if k % 32 != 0 {
            return Err(Sm75Error::Vision(format!(
                "MuseMxfp8Weight::dequantize_f16_into requires k % 32 == 0, got k={k}"
            )));
        }
        let expected = n * k;
        let row_s = k / 32;
        if dst.len() != expected
            || self.weight_e4m3.len() != expected
            || self.scales_e8m0.len() != n * row_s
        {
            return Err(Sm75Error::Vision(format!(
                "MuseMxfp8Weight::dequantize_f16_into shape mismatch: n={n}, k={k}, dst={}",
                dst.len()
            )));
        }
        if expected == 0 {
            return Ok(());
        }

        let weights = self.weight_e4m3.as_slice();
        let scales = self.scales_e8m0.as_slice();
        let lut = fp8_e4m3fn_lut();
        let threads = muse_num_threads().min(n);

        if expected < MUSE_PARALLEL_MIN_ELEMS || threads <= 1 {
            dequantize_mxfp8_f16_rows(weights, scales, lut, 0, k, dst);
        } else {
            let rows_per_chunk = n.div_ceil(threads);
            let chunk_elems = rows_per_chunk * k;
            std::thread::scope(|scope| {
                let mut it = dst.chunks_mut(chunk_elems).enumerate();
                let first = it.next();
                for (tid, dst_chunk) in it {
                    let r_start = tid * rows_per_chunk;
                    scope.spawn(move || {
                        dequantize_mxfp8_f16_rows(weights, scales, lut, r_start, k, dst_chunk);
                    });
                }
                if let Some((tid, dst_chunk)) = first {
                    let r_start = tid * rows_per_chunk;
                    dequantize_mxfp8_f16_rows(weights, scales, lut, r_start, k, dst_chunk);
                }
            });
        }
        Ok(())
    }
}

/// Host-packed quantized weights for one Muse-Glimmer ViT block.
#[derive(Debug, Clone)]
pub struct MuseVisionLayerWeights {
    pub norm1_weight: Vec<f32>,
    pub norm1_bias: Vec<f32>,
    pub q_proj: MuseMxfp8Weight,
    pub k_proj: MuseMxfp8Weight,
    pub v_proj: MuseMxfp8Weight,
    pub o_proj: MuseMxfp8Weight,
    pub norm2_weight: Vec<f32>,
    pub norm2_bias: Vec<f32>,
    pub mlp_fc1: MuseNvfp4Weight,
    pub mlp_fc2: MuseMxfp8Weight,
}

impl MuseVisionLayerWeights {
    pub fn byte_len(&self) -> usize {
        (self.norm1_weight.len()
            + self.norm1_bias.len()
            + self.norm2_weight.len()
            + self.norm2_bias.len())
            * 4
            + self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.byte_len()
            + self.o_proj.byte_len()
            + self.mlp_fc1.byte_len()
            + self.mlp_fc2.byte_len()
    }
}

/// Complete host-resident weight set for `MuseVisionTransformer` (`W4A16_NVFP4 + MXFP8 + BF16/FP32`).
#[derive(Debug, Clone)]
pub struct MuseVisionHostWeights {
    pub patch_embed_weight: MuseDenseWeight,
    /// `[pos_emb_height * pos_emb_width, hidden_size]` FP32 (`[1024, 1536]`).
    pub pos_table: Vec<f32>,
    pub ln_pre_weight: Vec<f32>,
    pub ln_pre_bias: Vec<f32>,
    pub ln_post_weight: Vec<f32>,
    pub ln_post_bias: Vec<f32>,
    pub layers: Vec<MuseVisionLayerWeights>,
    pub adapter_fc1: MuseDenseWeight,
    pub adapter_fc2: MuseDenseWeight,
    pub vision_projection: MuseDenseWeight,
}

impl MuseVisionHostWeights {
    pub fn host_bytes(&self) -> usize {
        self.patch_embed_weight.byte_len()
            + (self.pos_table.len()
                + self.ln_pre_weight.len()
                + self.ln_pre_bias.len()
                + self.ln_post_weight.len()
                + self.ln_post_bias.len())
                * 4
            + self.layers.iter().map(MuseVisionLayerWeights::byte_len).sum::<usize>()
            + self.adapter_fc1.byte_len()
            + self.adapter_fc2.byte_len()
            + self.vision_projection.byte_len()
    }

    pub fn validate(&self, cfg: &MuseVisionConfig) -> Result<()> {
        cfg.validate()?;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let pw = cfg.patch_width();
        let merged = cfg.merged_dim();
        let ah = cfg.adapter_hidden_size;
        let out_h = cfg.out_hidden_size;
        let pos_rows = cfg.pos_emb_height * cfg.pos_emb_width;

        self.patch_embed_weight
            .validate(MuseVisionWeightKeys::PATCH_EMBED_WEIGHT, h, pw)?;
        check_eq(
            MuseVisionWeightKeys::POS_EMBED_TABLE,
            self.pos_table.len(),
            pos_rows * h,
        )?;
        check_eq(MuseVisionWeightKeys::LN_PRE_WEIGHT, self.ln_pre_weight.len(), h)?;
        check_eq(MuseVisionWeightKeys::LN_PRE_BIAS, self.ln_pre_bias.len(), h)?;
        check_eq(MuseVisionWeightKeys::LN_POST_WEIGHT, self.ln_post_weight.len(), h)?;
        check_eq(MuseVisionWeightKeys::LN_POST_BIAS, self.ln_post_bias.len(), h)?;
        if self.layers.len() != cfg.num_layers {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseVisionHostWeights has {} layers, expected {}",
                self.layers.len(),
                cfg.num_layers
            )));
        }
        for (i, lw) in self.layers.iter().enumerate() {
            let p = MuseVisionWeightKeys::layer_prefix(i);
            check_eq(&format!("{p}.norm1.weight"), lw.norm1_weight.len(), h)?;
            check_eq(&format!("{p}.norm1.bias"), lw.norm1_bias.len(), h)?;
            lw.q_proj.validate(&format!("{p}.attn.q_proj"), h, h)?;
            lw.k_proj.validate(&format!("{p}.attn.k_proj"), h, h)?;
            lw.v_proj.validate(&format!("{p}.attn.v_proj"), h, h)?;
            lw.o_proj.validate(&format!("{p}.attn.proj"), h, h)?;
            check_eq(&format!("{p}.norm2.weight"), lw.norm2_weight.len(), h)?;
            check_eq(&format!("{p}.norm2.bias"), lw.norm2_bias.len(), h)?;
            lw.mlp_fc1.validate(&format!("{p}.mlp.fc1"), inter, h)?;
            lw.mlp_fc2.validate(&format!("{p}.mlp.fc2"), h, inter)?;
        }
        self.adapter_fc1
            .validate(MuseVisionWeightKeys::ADAPTER_FC1_WEIGHT, ah, merged)?;
        self.adapter_fc2
            .validate(MuseVisionWeightKeys::ADAPTER_FC2_WEIGHT, ah, ah)?;
        self.vision_projection
            .validate(MuseVisionWeightKeys::PROJECTION_WEIGHT, out_h, ah)?;
        Ok(())
    }
}

/// Contiguous window range inside the window-packed patch sequence.


#[inline]
pub(super) fn muse_canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0f32.to_bits()
    } else {
        v.to_bits()
    }
}

#[inline]
pub(super) fn muse_canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0f64.to_bits()
    } else {
        v.to_bits()
    }
}

/// Compute a domain-separated SHA-256 geometry digest for Muse-Glimmer ViT-G/14.
///
/// Uses domain tag `sm75-muse-vit-geom-v1:` so Muse entries can never collide with Qwen4/Qwen3.8.
pub fn compute_muse_geom_digest(cfg: &MuseVisionConfig) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"sm75-muse-vit-geom-v1:");
    for &v in &[
        cfg.num_layers,
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.num_heads,
        cfg.pos_emb_height,
        cfg.pos_emb_width,
        cfg.patch_size,
        cfg.merge_size,
        cfg.temporal_patch_size,
        cfg.max_image_tokens as usize,
        cfg.adapter_hidden_size,
        cfg.out_hidden_size,
        cfg.layer_is_window.len(),
    ] {
        hasher.update((v as u64).to_le_bytes());
    }
    hasher.update(muse_canonical_f32_bits(cfg.layer_norm_eps).to_le_bytes());
    hasher.update(muse_canonical_f64_bits(cfg.rope_theta).to_le_bytes());
    hasher.update([u8::from(cfg.use_ij_pos_encoding)]);
    for &is_win in &cfg.layer_is_window {
        hasher.update([u8::from(is_win)]);
    }
    hasher.finalize().into()
}

pub(super) fn muse_hash_bytes_sampled(hasher: &mut Sha256, label: &[u8], bytes: &[u8]) {
    hasher.update(label);
    hasher.update((bytes.len() as u64).to_le_bytes());
    if bytes.len() <= 8192 {
        hasher.update(bytes);
        return;
    }
    let windows = 8usize;
    let win_len = 512usize.min(bytes.len());
    let span = bytes.len() - win_len;
    for w in 0..windows {
        let off = (span * w) / (windows - 1);
        hasher.update(&bytes[off..off + win_len]);
    }
}

pub(super) fn muse_hash_dense_weight(hasher: &mut Sha256, label: &[u8], w: &MuseDenseWeight) {
    hasher.update(label);
    let (n, k) = w.shape();
    hasher.update((n as u64).to_le_bytes());
    hasher.update((k as u64).to_le_bytes());
    match w {
        MuseDenseWeight::Bf16 { data, .. } => {
            hasher.update([1u8]);
            // SAFETY: u16 slice viewed as raw bytes for hashing only.
            let raw = unsafe {
                std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data.as_slice()))
            };
            muse_hash_bytes_sampled(hasher, b"bf16", raw);
        }
        MuseDenseWeight::F32 { data, .. } => {
            hasher.update([2u8]);
            // SAFETY: f32 slice viewed as raw bytes for hashing only.
            let raw = unsafe {
                std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data.as_slice()))
            };
            muse_hash_bytes_sampled(hasher, b"f32", raw);
        }
    }
}

pub(super) fn muse_hash_f32_slice(hasher: &mut Sha256, label: &[u8], data: &[f32]) {
    // SAFETY: f32 slice viewed as raw bytes for hashing only.
    let raw = unsafe {
        std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
    };
    muse_hash_bytes_sampled(hasher, label, raw);
}

pub(super) fn muse_hash_mxfp8(hasher: &mut Sha256, label: &[u8], w: &MuseMxfp8Weight) {
    hasher.update(label);
    hasher.update((w.n as u64).to_le_bytes());
    hasher.update((w.k as u64).to_le_bytes());
    muse_hash_bytes_sampled(hasher, b"w", &w.weight_e4m3);
    muse_hash_bytes_sampled(hasher, b"s", &w.scales_e8m0);
    match w.bias.as_deref() {
        Some(b) => {
            hasher.update([1u8]);
            muse_hash_f32_slice(hasher, b"b", b);
        }
        None => hasher.update([0u8]),
    }
}

pub(super) fn muse_hash_nvfp4(hasher: &mut Sha256, label: &[u8], w: &MuseNvfp4Weight) {
    hasher.update(label);
    hasher.update((w.n as u64).to_le_bytes());
    hasher.update((w.k as u64).to_le_bytes());
    hasher.update(muse_canonical_f32_bits(w.weight_scale_2).to_le_bytes());
    muse_hash_bytes_sampled(hasher, b"p", &w.packed);
    muse_hash_bytes_sampled(hasher, b"s", &w.scales_e4m3);
    match w.bias.as_deref() {
        Some(b) => {
            hasher.update([1u8]);
            muse_hash_f32_slice(hasher, b"b", b);
        }
        None => hasher.update([0u8]),
    }
}

/// Compute a fast deterministic weight fingerprint over `MuseVisionHostWeights` (< 1 ms on 1 GiB).
pub fn compute_muse_weights_fingerprint(weights: &MuseVisionHostWeights) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"sm75-muse-vit-wfp-v1:");
    muse_hash_dense_weight(&mut hasher, b"pe", &weights.patch_embed_weight);
    muse_hash_f32_slice(&mut hasher, b"pos", &weights.pos_table);
    muse_hash_f32_slice(&mut hasher, b"lnprew", &weights.ln_pre_weight);
    muse_hash_f32_slice(&mut hasher, b"lnpreb", &weights.ln_pre_bias);
    muse_hash_f32_slice(&mut hasher, b"lnpostw", &weights.ln_post_weight);
    muse_hash_f32_slice(&mut hasher, b"lnpostb", &weights.ln_post_bias);
    hasher.update((weights.layers.len() as u32).to_le_bytes());
    for (idx, lw) in weights.layers.iter().enumerate() {
        hasher.update((idx as u32).to_le_bytes());
        muse_hash_f32_slice(&mut hasher, b"n1w", &lw.norm1_weight);
        muse_hash_f32_slice(&mut hasher, b"n1b", &lw.norm1_bias);
        muse_hash_mxfp8(&mut hasher, b"q", &lw.q_proj);
        muse_hash_mxfp8(&mut hasher, b"k", &lw.k_proj);
        muse_hash_mxfp8(&mut hasher, b"v", &lw.v_proj);
        muse_hash_mxfp8(&mut hasher, b"o", &lw.o_proj);
        muse_hash_f32_slice(&mut hasher, b"n2w", &lw.norm2_weight);
        muse_hash_f32_slice(&mut hasher, b"n2b", &lw.norm2_bias);
        muse_hash_nvfp4(&mut hasher, b"fc1", &lw.mlp_fc1);
        muse_hash_mxfp8(&mut hasher, b"fc2", &lw.mlp_fc2);
    }
    muse_hash_dense_weight(&mut hasher, b"afc1", &weights.adapter_fc1);
    muse_hash_dense_weight(&mut hasher, b"afc2", &weights.adapter_fc2);
    muse_hash_dense_weight(&mut hasher, b"proj", &weights.vision_projection);
    hasher.finalize().into()
}

/// Build a canonical Muse-Glimmer model/weight identity tag for `VisionEmbedKey`.
///
/// Prefix `muse_vit:` guarantees zero collision with Qwen (`qwen3_vit:`) cache entries.
pub fn compute_muse_model_tag(cfg: &MuseVisionConfig, weight_fingerprint: Option<[u8; 32]>) -> String {
    let suffix = match weight_fingerprint {
        Some(fp) => {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            let mut hex = String::with_capacity(16);
            for &b in &fp[..8] {
                hex.push(HEX[(b >> 4) as usize] as char);
                hex.push(HEX[(b & 0x0f) as usize] as char);
            }
            format!("fp={hex}")
        }
        None => "mock".to_string(),
    };
    format!(
        "muse_vit:l{}_h{}_o{}_p{}:{suffix}",
        cfg.num_layers, cfg.hidden_size, cfg.out_hidden_size, cfg.patch_size
    )
}

/// Muse-Glimmer-1.5 ViT-G/14 Vision Encoder with `ephemeral | resident | 0` lifecycle.
///
/// In the default `MuseVisionMode::Ephemeral` mode, packed `W4A16_NVFP4 + MXFP8` weights stay


pub(super) fn upload_f16_vec(
    runtime: &Arc<CudaRuntime>,
    data: &[u16],
    total: &mut usize,
) -> Result<DeviceBuffer> {
    let bytes = u16_as_bytes(data);
    let mut buf = runtime.alloc_device(bytes.len())?;
    buf.copy_from_host(bytes)?;
    *total += buf.len();
    Ok(buf)
}

pub(super) fn upload_opt_f32_as_f16(
    runtime: &Arc<CudaRuntime>,
    data: Option<&[f32]>,
    total: &mut usize,
) -> Result<Option<DeviceBuffer>> {
    match data {
        Some(slice) => Ok(Some(upload_f16_vec(runtime, &f32_slice_to_f16(slice), total)?)),
        None => Ok(None),
    }
}

pub(super) fn upload_muse_resident_weights(
    runtime: &Arc<CudaRuntime>,
    device_id: i32,
    w: &MuseVisionHostWeights,
) -> Result<MuseResidentGpuWeights> {
    runtime.set_device(device_id)?;
    let mut total_bytes = 0usize;
    let patch_embed = upload_f16_vec(runtime, &w.patch_embed_weight.to_f16_vec(), &mut total_bytes)?;
    let ln_pre_weight = upload_f16_vec(runtime, &f32_slice_to_f16(&w.ln_pre_weight), &mut total_bytes)?;
    let ln_pre_bias = upload_f16_vec(runtime, &f32_slice_to_f16(&w.ln_pre_bias), &mut total_bytes)?;
    let ln_post_weight = upload_f16_vec(runtime, &f32_slice_to_f16(&w.ln_post_weight), &mut total_bytes)?;
    let ln_post_bias = upload_f16_vec(runtime, &f32_slice_to_f16(&w.ln_post_bias), &mut total_bytes)?;
    let mut layers = Vec::with_capacity(w.layers.len());
    for lw in &w.layers {
        layers.push(MuseResidentLayerGpu {
            norm1_weight: upload_f16_vec(runtime, &f32_slice_to_f16(&lw.norm1_weight), &mut total_bytes)?,
            norm1_bias: upload_f16_vec(runtime, &f32_slice_to_f16(&lw.norm1_bias), &mut total_bytes)?,
            q_proj: upload_f16_vec(runtime, &lw.q_proj.dequantize_f16()?, &mut total_bytes)?,
            q_bias: upload_opt_f32_as_f16(runtime, lw.q_proj.bias.as_deref(), &mut total_bytes)?,
            k_proj: upload_f16_vec(runtime, &lw.k_proj.dequantize_f16()?, &mut total_bytes)?,
            k_bias: upload_opt_f32_as_f16(runtime, lw.k_proj.bias.as_deref(), &mut total_bytes)?,
            v_proj: upload_f16_vec(runtime, &lw.v_proj.dequantize_f16()?, &mut total_bytes)?,
            v_bias: upload_opt_f32_as_f16(runtime, lw.v_proj.bias.as_deref(), &mut total_bytes)?,
            o_proj: upload_f16_vec(runtime, &lw.o_proj.dequantize_f16()?, &mut total_bytes)?,
            o_bias: upload_opt_f32_as_f16(runtime, lw.o_proj.bias.as_deref(), &mut total_bytes)?,
            norm2_weight: upload_f16_vec(runtime, &f32_slice_to_f16(&lw.norm2_weight), &mut total_bytes)?,
            norm2_bias: upload_f16_vec(runtime, &f32_slice_to_f16(&lw.norm2_bias), &mut total_bytes)?,
            mlp_fc1: upload_f16_vec(runtime, &lw.mlp_fc1.dequantize_f16()?, &mut total_bytes)?,
            mlp_fc1_bias: upload_opt_f32_as_f16(runtime, lw.mlp_fc1.bias.as_deref(), &mut total_bytes)?,
            mlp_fc2: upload_f16_vec(runtime, &lw.mlp_fc2.dequantize_f16()?, &mut total_bytes)?,
            mlp_fc2_bias: upload_opt_f32_as_f16(runtime, lw.mlp_fc2.bias.as_deref(), &mut total_bytes)?,
        });
    }
    let adapter_fc1 = upload_f16_vec(runtime, &w.adapter_fc1.to_f16_vec(), &mut total_bytes)?;
    let adapter_fc2 = upload_f16_vec(runtime, &w.adapter_fc2.to_f16_vec(), &mut total_bytes)?;
    let vision_projection =
        upload_f16_vec(runtime, &w.vision_projection.to_f16_vec(), &mut total_bytes)?;

    Ok(MuseResidentGpuWeights {
        patch_embed,
        ln_pre_weight,
        ln_pre_bias,
        ln_post_weight,
        ln_post_bias,
        layers,
        adapter_fc1,
        adapter_fc2,
        vision_projection,
        total_bytes,
    })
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

pub(super) fn parse_json_value_after_key<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let mut search_from = 0usize;
    while let Some(rel) = json[search_from..].find(&needle) {
        let after_key = search_from + rel + needle.len();
        let rest = json[after_key..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            return Some(after_colon.trim_start());
        }
        search_from = after_key;
    }
    None
}

pub(super) fn parse_json_usize_in_obj(json: &str, key: &str) -> Option<usize> {
    let val = parse_json_value_after_key(json, key)?;
    let end = val.bytes().take_while(|b| b.is_ascii_digit()).count();
    if end == 0 {
        return None;
    }
    val[..end].parse::<usize>().ok()
}

pub(super) fn parse_json_f64_in_obj(json: &str, key: &str) -> Option<f64> {
    let val = parse_json_value_after_key(json, key)?;
    let end = val
        .bytes()
        .take_while(|b| matches!(b, b'0'..=b'9' | b'.' | b'-' | b'+' | b'e' | b'E'))
        .count();
    if end == 0 {
        return None;
    }
    val[..end].parse::<f64>().ok()
}

pub(super) fn parse_json_f32_in_obj(json: &str, key: &str) -> Option<f32> {
    parse_json_f64_in_obj(json, key).map(|v| v as f32)
}

pub(super) fn parse_json_bool_in_obj(json: &str, key: &str) -> Option<bool> {
    let val = parse_json_value_after_key(json, key)?;
    if val.starts_with("true") {
        Some(true)
    } else if val.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

pub(super) fn parse_json_string_array_in_obj(json: &str, key: &str) -> Result<Option<Vec<String>>> {
    let Some(val) = parse_json_value_after_key(json, key) else {
        return Ok(None);
    };
    if val.starts_with("null") {
        return Ok(None);
    }
    let Some(inner) = val.strip_prefix('[') else {
        return Err(Sm75Error::InvalidConfig(format!(
            "vision_config.{key} expected JSON array"
        )));
    };
    let close = inner.find(']').ok_or_else(|| {
        Sm75Error::InvalidConfig(format!("vision_config.{key} unterminated JSON array"))
    })?;
    let body = inner[..close].trim();
    if body.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let mut items = Vec::new();
    for raw in body.split(',') {
        let trimmed = raw.trim();
        let unquoted = trimmed
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .ok_or_else(|| {
                Sm75Error::InvalidConfig(format!(
                    "vision_config.{key} expected quoted string entry, got '{trimmed}'"
                ))
            })?;
        items.push(unquoted.to_string());
    }
    Ok(Some(items))
}

