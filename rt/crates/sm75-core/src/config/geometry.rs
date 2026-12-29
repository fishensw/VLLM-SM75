use super::{
    default_one_f32, default_post_norm_eps, default_video_max_pixels,
    default_video_min_pixels, LayerAttnKind, ModelArch,
};
use crate::error::Result;
use serde::{Deserialize, Serialize};
use std::path::Path;


#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionGeometry {
    pub depth: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_heads: u32,
    pub out_hidden_size: u32,
    pub patch_size: u32,
    pub spatial_merge_size: u32,
    pub temporal_patch_size: u32,
    pub deepstack_visual_indexes: Vec<u32>,
    #[serde(default)]
    pub video_token_id: Option<u32>,
    #[serde(default = "default_video_min_pixels")]
    pub video_min_pixels: u32,
    #[serde(default = "default_video_max_pixels")]
    pub video_max_pixels: u32,
}

impl Default for VisionGeometry {
    fn default() -> Self {
        Self::qwen_default(2048)
    }
}

impl VisionGeometry {
    pub fn qwen_default(out_hidden_size: u32) -> Self {
        Self {
            depth: 27,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_heads: 16,
            out_hidden_size,
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            deepstack_visual_indexes: Vec::new(),
            video_token_id: None,
            video_min_pixels: 4096,
            video_max_pixels: 25_165_824,
        }
    }

    pub fn muse_glimmer_default(out_hidden_size: u32) -> Self {
        Self {
            depth: 50,
            hidden_size: 1536,
            intermediate_size: 8960,
            num_heads: 16,
            out_hidden_size,
            patch_size: 14,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            deepstack_visual_indexes: Vec::new(),
            video_token_id: None,
            video_min_pixels: 4096,
            video_max_pixels: 25_165_824,
        }
    }

    pub fn head_dim(&self) -> u32 {
        self.hidden_size / self.num_heads
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelGeometry {
    pub arch: ModelArch,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub moe_intermediate_size: u32,
    pub shared_expert_intermediate_size: u32,
    pub num_hidden_layers: u32,
    pub num_gdn_layers: u32,
    pub num_attn_layers: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub num_experts: u32,
    pub k_train: u32,
    pub vocab_size: u32,
    pub linear_conv_kernel_dim: u32,
    pub linear_key_head_dim: u32,
    pub linear_value_head_dim: u32,
    pub linear_num_key_heads: u32,
    pub linear_num_value_heads: u32,
    pub hc_count: u32,
    pub hc_lowrank: u32,
    pub ple_conv_kernel_size: u32,
    pub ple_embed_dim: u32,
    pub ple_layer_ids: Vec<u32>,
    pub qsa_indexer_heads: u32,
    pub qsa_indexer_dim: u32,
    pub qsa_top_k: u32,
    pub mtp_num_hidden_layers: u32,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub max_position_embeddings: u32,
    pub vision: Option<VisionGeometry>,
    #[serde(default)]
    pub layer_types: Vec<LayerAttnKind>,
    #[serde(default)]
    pub layer_rope_theta: Vec<f32>,
    #[serde(default)]
    pub sliding_window: Option<u32>,
    #[serde(default = "default_one_f32")]
    pub qk_scale_factor: f32,
    #[serde(default = "default_one_f32")]
    pub output_multiplier: f32,
    #[serde(default)]
    pub final_logit_softcapping: f32,
    #[serde(default = "default_post_norm_eps")]
    pub post_norm_eps: f32,
    #[serde(default)]
    pub use_gemma_layer_norm_offset: bool,
    #[serde(default)]
    pub has_embed_norm: bool,
    #[serde(default)]
    pub has_attn_gate: bool,
    #[serde(default)]
    pub has_audio_tower: bool,
}

impl ModelGeometry {
    /// Exact production geometry verified from /root/.cache/modelscope/hub/models/Qwen/Qwen4-35B-A3B-*.
    pub fn qwen4_35b_a3b() -> Self {
        let num_hidden_layers = 40u32;
        let rope_theta = 10_000_000.0;
        let layer_types: Vec<LayerAttnKind> = (0..num_hidden_layers)
            .map(|l| {
                if (l + 1) % 4 == 0 {
                    LayerAttnKind::QsaSparse
                } else {
                    LayerAttnKind::GdnRecurrent
                }
            })
            .collect();
        let layer_rope_theta: Vec<f32> = layer_types
            .iter()
            .map(|&k| {
                if k == LayerAttnKind::QsaSparse {
                    rope_theta as f32
                } else {
                    0.0
                }
            })
            .collect();
        Self {
            arch: ModelArch::Qwen4Moe35BA3B,
            hidden_size: 2048,
            intermediate_size: 0,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            num_hidden_layers,
            num_gdn_layers: 30,
            num_attn_layers: 10,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            num_experts: 256,
            k_train: 8,
            vocab_size: 248_320,
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            hc_count: 4,
            hc_lowrank: 256,
            ple_conv_kernel_size: 4,
            ple_embed_dim: 2048,
            ple_layer_ids: vec![2],
            qsa_indexer_heads: 4,
            qsa_indexer_dim: 128,
            qsa_top_k: 2048,
            mtp_num_hidden_layers: 1,
            rms_norm_eps: 1e-6,
            rope_theta,
            max_position_embeddings: 1_048_576,
            vision: Some(VisionGeometry::qwen_default(2048)),
            layer_types,
            layer_rope_theta,
            sliding_window: None,
            qk_scale_factor: 1.0,
            output_multiplier: 1.0,
            final_logit_softcapping: 0.0,
            post_norm_eps: 1e-5,
            use_gemma_layer_norm_offset: false,
            has_embed_norm: false,
            has_attn_gate: false,
            has_audio_tower: false,
        }
    }

    /// Exact production geometry verified from /root/.cache/modelscope/hub/models/Qwen/Qwen3.8-27B-*.
    pub fn qwen38_27b() -> Self {
        let num_hidden_layers = 64u32;
        let rope_theta = 10_000_000.0;
        let layer_types: Vec<LayerAttnKind> = (0..num_hidden_layers)
            .map(|l| {
                if (l + 1) % 4 == 0 {
                    LayerAttnKind::FullAttention
                } else {
                    LayerAttnKind::GdnRecurrent
                }
            })
            .collect();
        let layer_rope_theta: Vec<f32> = layer_types
            .iter()
            .map(|&k| {
                if k == LayerAttnKind::FullAttention {
                    rope_theta as f32
                } else {
                    0.0
                }
            })
            .collect();
        Self {
            arch: ModelArch::Qwen38Dense27B,
            hidden_size: 5120,
            intermediate_size: 17408,
            moe_intermediate_size: 0,
            shared_expert_intermediate_size: 0,
            num_hidden_layers,
            num_gdn_layers: 48,
            num_attn_layers: 16,
            num_attention_heads: 24,
            num_key_value_heads: 4,
            head_dim: 256,
            num_experts: 0,
            k_train: 0,
            vocab_size: 248_320,
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_num_key_heads: 16,
            linear_num_value_heads: 48,
            hc_count: 1,
            hc_lowrank: 0,
            ple_conv_kernel_size: 0,
            ple_embed_dim: 0,
            ple_layer_ids: Vec::new(),
            qsa_indexer_heads: 0,
            qsa_indexer_dim: 0,
            qsa_top_k: 0,
            mtp_num_hidden_layers: 1,
            rms_norm_eps: 1e-6,
            rope_theta,
            max_position_embeddings: 262_144,
            vision: Some(VisionGeometry::qwen_default(5120)),
            layer_types,
            layer_rope_theta,
            sliding_window: None,
            qk_scale_factor: 1.0,
            output_multiplier: 1.0,
            final_logit_softcapping: 0.0,
            post_norm_eps: 1e-5,
            use_gemma_layer_norm_offset: false,
            has_embed_norm: false,
            has_attn_gate: false,
            has_audio_tower: false,
        }
    }

    /// Exact production geometry verified from ModelScope `Muse-Glimmer-1.5-30B-NVFP4` `config.json`:
    /// 52 layers = 39 SWA-2048 (`l % 4 != 3`, `rope_theta = 500000.0`) + 13 Global NoPE (`l % 4 == 3`).
    pub fn muse_glimmer_1_5_30b() -> Self {
        let num_hidden_layers = 52u32;
        let rope_theta = 500_000.0;
        let layer_types: Vec<LayerAttnKind> = (0..num_hidden_layers)
            .map(|l| {
                if l % 4 == 3 {
                    LayerAttnKind::FullAttention
                } else {
                    LayerAttnKind::SlidingAttention
                }
            })
            .collect();
        let layer_rope_theta: Vec<f32> = layer_types
            .iter()
            .map(|&k| {
                if k == LayerAttnKind::SlidingAttention {
                    rope_theta as f32
                } else {
                    0.0
                }
            })
            .collect();
        Self {
            arch: ModelArch::MuseGlimmer15_30B,
            hidden_size: 6656,
            intermediate_size: 19968,
            moe_intermediate_size: 0,
            shared_expert_intermediate_size: 0,
            num_hidden_layers,
            num_gdn_layers: 0,
            num_attn_layers: num_hidden_layers,
            num_attention_heads: 32,
            num_key_value_heads: 2,
            head_dim: 128,
            num_experts: 0,
            k_train: 0,
            vocab_size: 202_048,
            linear_conv_kernel_dim: 0,
            linear_key_head_dim: 0,
            linear_value_head_dim: 0,
            linear_num_key_heads: 0,
            linear_num_value_heads: 0,
            hc_count: 1,
            hc_lowrank: 0,
            ple_conv_kernel_size: 0,
            ple_embed_dim: 0,
            ple_layer_ids: Vec::new(),
            qsa_indexer_heads: 0,
            qsa_indexer_dim: 0,
            qsa_top_k: 0,
            mtp_num_hidden_layers: 0,
            rms_norm_eps: 1e-5,
            rope_theta,
            max_position_embeddings: 1_048_576,
            vision: Some(VisionGeometry::muse_glimmer_default(6656)),
            layer_types,
            layer_rope_theta,
            sliding_window: Some(2048),
            qk_scale_factor: 3.87,
            output_multiplier: 0.196_116_14,
            final_logit_softcapping: 20.0,
            post_norm_eps: 1e-8,
            use_gemma_layer_norm_offset: true,
            has_embed_norm: true,
            has_attn_gate: true,
            has_audio_tower: false,
        }
    }

    pub fn num_swa_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| k == LayerAttnKind::SlidingAttention)
            .count()
    }

    pub fn num_global_attn_layers(&self) -> usize {
        if !self.layer_types.is_empty() {
            self.layer_types
                .iter()
                .filter(|&&k| matches!(k, LayerAttnKind::FullAttention | LayerAttnKind::QsaSparse))
                .count()
        } else {
            self.num_attn_layers as usize
        }
    }

    pub fn layer_kind(&self, layer: usize) -> LayerAttnKind {
        if let Some(&k) = self.layer_types.get(layer) {
            return k;
        }
        match self.arch {
            ModelArch::Qwen4Moe35BA3B => {
                if (layer + 1) % 4 == 0 {
                    LayerAttnKind::QsaSparse
                } else {
                    LayerAttnKind::GdnRecurrent
                }
            }
            ModelArch::Qwen38Dense27B => {
                if (layer + 1) % 4 == 0 {
                    LayerAttnKind::FullAttention
                } else {
                    LayerAttnKind::GdnRecurrent
                }
            }
            ModelArch::MuseGlimmer15_30B => {
                if layer % 4 == 3 {
                    LayerAttnKind::FullAttention
                } else {
                    LayerAttnKind::SlidingAttention
                }
            }
        }
    }

    pub fn is_sliding_layer(&self, layer: usize) -> bool {
        self.layer_kind(layer) == LayerAttnKind::SlidingAttention
    }

    pub fn layer_uses_rope(&self, layer: usize) -> bool {
        self.layer_rope_theta
            .get(layer)
            .copied()
            .map(|t| t > 0.0)
            .unwrap_or_else(|| {
                if self.arch == ModelArch::MuseGlimmer15_30B {
                    self.is_sliding_layer(layer) && self.rope_theta > 0.0
                } else {
                    self.rope_theta > 0.0 && self.is_attention_layer(layer as u32)
                }
            })
    }

    /// Layer type predicate: Qwen4 has 3 GDN + 1 QSA repeating (indices 3,7,..,39);
    /// Qwen3.8 has 3 GDN + 1 Full repeating (indices 3,7,..,63); Muse has all 52 layers as attention.
    pub fn is_attention_layer(&self, layer_idx: u32) -> bool {
        match self.layer_types.get(layer_idx as usize).copied() {
            Some(
                LayerAttnKind::FullAttention
                | LayerAttnKind::SlidingAttention
                | LayerAttnKind::QsaSparse,
            ) => true,
            Some(LayerAttnKind::GdnRecurrent) => false,
            None => (layer_idx + 1) % 4 == 0,
        }
    }

    /// Parse HuggingFace `config.json` into concrete `ModelGeometry`.
    pub fn from_hf_config_json(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let val: serde_json::Value = serde_json::from_str(&raw)?;
        let tc = val.get("text_config").unwrap_or(&val);
        let top_model_type = val
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let model_type = tc
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or(if top_model_type.is_empty() {
                "qwen4_moe_text"
            } else {
                top_model_type
            });
        let is_muse_arch = val
            .get("architectures")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str())
                    .any(|s| s.contains("MuseGlimmerForConditionalGeneration") || s.contains("MuseGlimmer"))
            })
            .unwrap_or(false);
        let is_muse = model_type == "muse_glimmer"
            || model_type == "muse_glimmer_text"
            || top_model_type == "muse_glimmer"
            || top_model_type == "muse_glimmer_text"
            || is_muse_arch;

        let mut g = if is_muse {
            Self::muse_glimmer_1_5_30b()
        } else if model_type.contains("qwen3_5") || model_type.contains("qwen3.8") {
            Self::qwen38_27b()
        } else {
            Self::qwen4_35b_a3b()
        };

        macro_rules! u32_field {
            ($key:expr, $dst:expr) => {
                if let Some(v) = tc.get($key).and_then(|x| x.as_u64()) {
                    $dst = v as u32;
                }
            };
        }
        u32_field!("hidden_size", g.hidden_size);
        u32_field!("intermediate_size", g.intermediate_size);
        u32_field!("moe_intermediate_size", g.moe_intermediate_size);
        u32_field!(
            "shared_expert_intermediate_size",
            g.shared_expert_intermediate_size
        );
        u32_field!("num_hidden_layers", g.num_hidden_layers);
        u32_field!("num_attention_heads", g.num_attention_heads);
        u32_field!("num_key_value_heads", g.num_key_value_heads);
        u32_field!("head_dim", g.head_dim);
        u32_field!("num_experts", g.num_experts);
        u32_field!("num_experts_per_tok", g.k_train);
        u32_field!("vocab_size", g.vocab_size);
        u32_field!("linear_conv_kernel_dim", g.linear_conv_kernel_dim);
        u32_field!("linear_key_head_dim", g.linear_key_head_dim);
        u32_field!("linear_value_head_dim", g.linear_value_head_dim);
        u32_field!("linear_num_key_heads", g.linear_num_key_heads);
        u32_field!("linear_num_value_heads", g.linear_num_value_heads);
        u32_field!("hc_count", g.hc_count);
        u32_field!("hc_lowrank", g.hc_lowrank);
        u32_field!("ple_conv_kernel_size", g.ple_conv_kernel_size);
        u32_field!("ple_embed_dim", g.ple_embed_dim);
        u32_field!("mtp_num_hidden_layers", g.mtp_num_hidden_layers);
        u32_field!("max_position_embeddings", g.max_position_embeddings);

        if let Some(sw) = tc.get("sliding_window") {
            if sw.is_null() {
                g.sliding_window = None;
            } else if let Some(v) = sw.as_u64() {
                g.sliding_window = Some(v as u32);
            }
        }
        if let Some(v) = tc.get("rms_norm_eps").and_then(|x| x.as_f64()) {
            g.rms_norm_eps = v as f32;
        }
        if let Some(v) = tc.get("post_norm_eps").and_then(|x| x.as_f64()) {
            g.post_norm_eps = v as f32;
        }
        if let Some(v) = tc.get("qk_scale_factor").and_then(|x| x.as_f64()) {
            g.qk_scale_factor = v as f32;
        }
        if let Some(v) = tc.get("output_multiplier").and_then(|x| x.as_f64()) {
            g.output_multiplier = v as f32;
        }
        if let Some(v) = tc.get("final_logit_softcapping").and_then(|x| x.as_f64()) {
            g.final_logit_softcapping = v as f32;
        }
        if let Some(v) = tc.get("rope_theta").and_then(|x| x.as_f64()) {
            g.rope_theta = v;
        } else if let Some(v) = tc
            .get("rope_parameters")
            .and_then(|rp| rp.get("sliding_attention").or_else(|| rp.get("default")))
            .and_then(|s| s.get("rope_theta"))
            .and_then(|x| x.as_f64())
        {
            g.rope_theta = v;
        }
        if let Some(v) = tc
            .get("use_gemma_layer_norm_offset")
            .and_then(|x| x.as_bool())
        {
            g.use_gemma_layer_norm_offset = v;
        }
        if let Some(v) = tc.get("has_embed_norm").and_then(|x| x.as_bool()) {
            g.has_embed_norm = v;
        }
        if let Some(v) = tc.get("has_attn_gate").and_then(|x| x.as_bool()) {
            g.has_attn_gate = v;
        }
        if let Some(v) = val
            .get("has_audio_tower")
            .or_else(|| tc.get("has_audio_tower"))
            .and_then(|x| x.as_bool())
        {
            g.has_audio_tower = v;
        } else if val.get("audio_config").is_some_and(|x| !x.is_null()) {
            g.has_audio_tower = true;
        }

        let explicit_layer_types = tc.get("layer_types").and_then(|x| x.as_array());
        let has_num_layers_override = tc.get("num_hidden_layers").and_then(|x| x.as_u64()).is_some();
        if let Some(arr) = explicit_layer_types {
            g.layer_types = arr
                .iter()
                .enumerate()
                .map(|(i, v)| match v.as_str() {
                    Some("full_attention") => LayerAttnKind::FullAttention,
                    Some("sliding_attention") => LayerAttnKind::SlidingAttention,
                    Some("linear_attention" | "gdn" | "gdn_recurrent") => {
                        LayerAttnKind::GdnRecurrent
                    }
                    Some("qsa_sparse" | "sparse_attention") => LayerAttnKind::QsaSparse,
                    _ => g.layer_kind(i),
                })
                .collect();
            if !has_num_layers_override {
                g.num_hidden_layers = g.layer_types.len() as u32;
            }
        } else if has_num_layers_override {
            let n = g.num_hidden_layers as usize;
            g.layer_types = (0..n)
                .map(|l| match g.arch {
                    ModelArch::Qwen4Moe35BA3B => {
                        if (l + 1) % 4 == 0 {
                            LayerAttnKind::QsaSparse
                        } else {
                            LayerAttnKind::GdnRecurrent
                        }
                    }
                    ModelArch::Qwen38Dense27B => {
                        if (l + 1) % 4 == 0 {
                            LayerAttnKind::FullAttention
                        } else {
                            LayerAttnKind::GdnRecurrent
                        }
                    }
                    ModelArch::MuseGlimmer15_30B => {
                        if l % 4 == 3 {
                            LayerAttnKind::FullAttention
                        } else {
                            LayerAttnKind::SlidingAttention
                        }
                    }
                })
                .collect();
        }

        if let Some(arr) = tc.get("layer_rope_theta").and_then(|x| x.as_array()) {
            g.layer_rope_theta = arr
                .iter()
                .filter_map(|v| v.as_f64().map(|f| f as f32))
                .collect();
        } else if explicit_layer_types.is_some()
            || has_num_layers_override
            || tc.get("rope_theta").is_some()
            || tc.get("rope_parameters").is_some()
        {
            g.layer_rope_theta = g
                .layer_types
                .iter()
                .map(|&k| match (g.arch, k) {
                    (ModelArch::MuseGlimmer15_30B, LayerAttnKind::SlidingAttention) => {
                        g.rope_theta as f32
                    }
                    (ModelArch::MuseGlimmer15_30B, _) => 0.0,
                    (_, LayerAttnKind::GdnRecurrent) => 0.0,
                    (_, _) => g.rope_theta as f32,
                })
                .collect();
        }

        if explicit_layer_types.is_some() || has_num_layers_override {
            let gdn_layers = g
                .layer_types
                .iter()
                .filter(|&&k| k == LayerAttnKind::GdnRecurrent)
                .count() as u32;
            g.num_gdn_layers = gdn_layers;
            g.num_attn_layers = g.num_hidden_layers.saturating_sub(gdn_layers);
        }

        if let Some(arr) = tc.get("ple_layer_ids").and_then(|x| x.as_array()) {
            g.ple_layer_ids = arr
                .iter()
                .filter_map(|v| v.as_u64().map(|n| n as u32))
                .collect();
        }
        if let Some(vc) = val.get("vision_config") {
            let mut v = if is_muse {
                VisionGeometry::muse_glimmer_default(g.hidden_size)
            } else {
                VisionGeometry::qwen_default(g.hidden_size)
            };
            if let Some(x) = vc
                .get("depth")
                .or_else(|| vc.get("num_hidden_layers"))
                .and_then(|x| x.as_u64())
            {
                v.depth = x as u32;
            }
            if let Some(x) = vc.get("hidden_size").and_then(|x| x.as_u64()) {
                v.hidden_size = x as u32;
            }
            if let Some(x) = vc.get("intermediate_size").and_then(|x| x.as_u64()) {
                v.intermediate_size = x as u32;
            }
            if let Some(x) = vc
                .get("num_heads")
                .or_else(|| vc.get("num_attention_heads"))
                .and_then(|x| x.as_u64())
            {
                v.num_heads = x as u32;
            }
            if let Some(x) = vc.get("out_hidden_size").and_then(|x| x.as_u64()) {
                v.out_hidden_size = x as u32;
            }
            if let Some(x) = vc.get("patch_size").and_then(|x| x.as_u64()) {
                v.patch_size = x as u32;
            }
            if let Some(x) = vc.get("spatial_merge_size").and_then(|x| x.as_u64()) {
                v.spatial_merge_size = x as u32;
            }
            if let Some(x) = vc.get("temporal_patch_size").and_then(|x| x.as_u64()) {
                v.temporal_patch_size = x as u32;
            }
            if let Some(arr) = vc.get("deepstack_visual_indexes").and_then(|x| x.as_array()) {
                v.deepstack_visual_indexes = arr
                    .iter()
                    .filter_map(|n| n.as_u64().map(|u| u as u32))
                    .collect();
            }
            if let Some(x) = val
                .get("video_token_id")
                .or_else(|| vc.get("video_token_id"))
                .and_then(|x| x.as_u64())
            {
                v.video_token_id = Some(x as u32);
            }
            if let Some(x) = vc.get("video_min_pixels").and_then(|x| x.as_u64()) {
                v.video_min_pixels = x as u32;
            }
            if let Some(x) = vc.get("video_max_pixels").and_then(|x| x.as_u64()) {
                v.video_max_pixels = x as u32;
            }
            g.vision = Some(v);
        }
        Ok(g)
    }
}
