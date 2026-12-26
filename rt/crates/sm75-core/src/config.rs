use crate::error::{Result, Sm75Error};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelArch {
    Qwen4Moe35BA3B,
    Qwen38Dense27B,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantScheme {
    Fp8,
    Nvfp4Mixed,
}

/// Default minimum per-tensor SQNR (dB) required before INT8 Group128 auto-fallback.
pub const DEFAULT_INT8_SQNR_MIN_DB: f32 = 35.0;

/// Default unified Vision/ViT enable switch (`SM75_VISION`).
pub const DEFAULT_VISION_ENABLED: bool = true;

/// Default experimental certified INT4 `lm_head` QPN4 switch (`SM75_LM_HEAD_CERTIFY`).
pub const DEFAULT_LM_HEAD_CERTIFY_QPN4: bool = false;

/// Default decode stall budget (ms) allowed during chunked prefill scheduling.
pub const DEFAULT_PREFILL_STALL_BUDGET_MS: u32 = 150;

/// Default pure-phase prefill/decode interleaving switch.
pub const DEFAULT_PURE_PHASE_INTERLEAVE: bool = true;

fn default_int8_sqnr_min_db() -> f32 {
    DEFAULT_INT8_SQNR_MIN_DB
}

fn default_vision_enabled() -> bool {
    DEFAULT_VISION_ENABLED
}

fn default_lm_head_certify_qpn4() -> bool {
    DEFAULT_LM_HEAD_CERTIFY_QPN4
}

fn default_prefill_stall_budget_ms() -> u32 {
    DEFAULT_PREFILL_STALL_BUDGET_MS
}

fn default_pure_phase_interleave() -> bool {
    DEFAULT_PURE_PHASE_INTERLEAVE
}

/// Pure helper parsing `SM75_VISION` value (`0|off|false|no` -> `false`, everything else -> `true`).
pub fn parse_vision_env_value(raw: Option<&str>) -> bool {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        _ => true,
    }
}

/// Parse `SM75_VISION` environment variable for shared CLI/planner Vision enablement.
pub fn parse_vision_env() -> bool {
    parse_vision_env_value(std::env::var("SM75_VISION").ok().as_deref())
}

/// Pure helper parsing `SM75_LM_HEAD_CERTIFY` value (`1|true|on` -> `true`, default `false`).
pub fn parse_lm_head_certify_env_value(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "on")
    )
}

/// Parse `SM75_LM_HEAD_CERTIFY` environment variable (defaults to `false`; keeps `W8A16` default).
pub fn parse_lm_head_certify_env() -> bool {
    parse_lm_head_certify_env_value(std::env::var("SM75_LM_HEAD_CERTIFY").ok().as_deref())
}

/// Dense projection quantization mode (`--dense-quant`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DenseQuantMode {
    #[default]
    #[serde(rename = "int8-group128")]
    Int8Group128,
    #[serde(rename = "w8a16")]
    W8A16,
    #[serde(rename = "fp16")]
    Fp16,
}

impl DenseQuantMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Int8Group128 => "int8-group128",
            Self::W8A16 => "w8a16",
            Self::Fp16 => "fp16",
        }
    }
}

/// `lm_head` quantization mode (`--lm-head-quant`, strictly defaults to `w8a16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum LmHeadQuantMode {
    #[default]
    #[serde(rename = "w8a16")]
    W8A16,
    #[serde(rename = "fp16")]
    Fp16,
    #[serde(rename = "int8-group128")]
    Int8Group128,
}

impl LmHeadQuantMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::W8A16 => "w8a16",
            Self::Fp16 => "fp16",
            Self::Int8Group128 => "int8-group128",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheDType {
    Fp16,
    Fp8,
    Nvfp4,
}

impl KvCacheDType {
    /// Bytes per (K or V) token per KV head for head_dim=256.
    pub fn bytes_per_kv_head_token(self, head_dim: u32) -> usize {
        match self {
            KvCacheDType::Fp16 => (head_dim as usize) * 2,
            KvCacheDType::Fp8 => head_dim as usize,
            // NVFP4 144B format: D/2 nibble bytes + D/16 FP8 scale bytes
            KvCacheDType::Nvfp4 => (head_dim as usize) / 2 + (head_dim as usize) / 16,
        }
    }

    pub fn aot_format_id(self) -> i32 {
        match self {
            KvCacheDType::Fp16 => 0,
            KvCacheDType::Fp8 => 1,
            KvCacheDType::Nvfp4 => 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum SpecMode {
    Off,
    Mtp {
        num_spec_tokens: u32,
    },
    DFlash2 {
        draft_model_path: String,
        num_spec_tokens: u32,
        block_size: u32,
    },
    DSpark {
        draft_model_path: String,
        num_spec_tokens: u32,
        block_size: u32,
        confidence_alpha: f32,
        markov_rank: u32,
    },
}

impl SpecMode {
    pub fn num_draft_tokens(&self) -> u32 {
        match self {
            SpecMode::Off => 0,
            SpecMode::Mtp { num_spec_tokens } => *num_spec_tokens,
            SpecMode::DFlash2 { num_spec_tokens, .. } => *num_spec_tokens,
            SpecMode::DSpark { num_spec_tokens, .. } => *num_spec_tokens,
        }
    }

    pub fn method_name(&self) -> &'static str {
        match self {
            SpecMode::Off => "off",
            SpecMode::Mtp { .. } => "mtp",
            SpecMode::DFlash2 { .. } => "dflash2",
            SpecMode::DSpark { .. } => "dspark",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParallelTopology {
    pub tp: u32,
    pub ep: u32,
    pub dcp: u32,
    pub dp: u32,
}

impl ParallelTopology {
    pub fn world_size(self) -> u32 {
        self.tp * self.dp
    }

    /// Adaptive SM75 topology selection matching real 1/2/4/8x T10 hardware benchmarks.
    pub fn auto_for_gpus(num_gpus: u32, arch: ModelArch, prefer_dp_throughput: bool) -> Self {
        let eff_gpus = match num_gpus {
            0 | 1 => 1,
            n => (1u32 << (31 - n.leading_zeros())).min(8),
        };
        match (eff_gpus, arch) {
            (8, ModelArch::Qwen4Moe35BA3B) if prefer_dp_throughput => Self {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 2,
            },
            (8, ModelArch::Qwen4Moe35BA3B) => Self {
                tp: 8,
                ep: 4,
                dcp: 4,
                dp: 1,
            },
            (8, ModelArch::Qwen38Dense27B) => Self {
                tp: 8,
                ep: 1,
                dcp: 4,
                dp: 1,
            },
            (4, ModelArch::Qwen4Moe35BA3B) => Self {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 1,
            },
            (4, ModelArch::Qwen38Dense27B) => Self {
                tp: 4,
                ep: 1,
                dcp: 1,
                dp: 1,
            },
            (2, ModelArch::Qwen4Moe35BA3B) => Self {
                tp: 2,
                ep: 2,
                dcp: 1,
                dp: 1,
            },
            (2, ModelArch::Qwen38Dense27B) => Self {
                tp: 2,
                ep: 1,
                dcp: 1,
                dp: 1,
            },
            _ => Self {
                tp: eff_gpus,
                ep: 1,
                dcp: 1,
                dp: 1,
            },
        }
    }
}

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
}

impl ModelGeometry {
    /// Exact production geometry verified from /root/.cache/modelscope/hub/models/Qwen/Qwen4-35B-A3B-*.
    pub fn qwen4_35b_a3b() -> Self {
        Self {
            arch: ModelArch::Qwen4Moe35BA3B,
            hidden_size: 2048,
            intermediate_size: 0,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            num_hidden_layers: 40,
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
            rope_theta: 10_000_000.0,
            max_position_embeddings: 1_048_576,
            vision: Some(VisionGeometry::qwen_default(2048)),
        }
    }

    /// Exact production geometry verified from /root/.cache/modelscope/hub/models/Qwen/Qwen3.8-27B-*.
    pub fn qwen38_27b() -> Self {
        Self {
            arch: ModelArch::Qwen38Dense27B,
            hidden_size: 5120,
            intermediate_size: 17408,
            moe_intermediate_size: 0,
            shared_expert_intermediate_size: 0,
            num_hidden_layers: 64,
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
            rope_theta: 10_000_000.0,
            max_position_embeddings: 262_144,
            vision: Some(VisionGeometry::qwen_default(5120)),
        }
    }

    /// Layer type predicate: Qwen4 has 3 GDN + 1 QSA repeating (every 4th layer index 3,7,..,39);
    /// Qwen3.8 has 3 GDN + 1 Full repeating (every 4th layer index 3,7,..,63).
    pub fn is_attention_layer(&self, layer_idx: u32) -> bool {
        (layer_idx + 1) % 4 == 0
    }

    /// Parse HuggingFace `config.json` into concrete `ModelGeometry`.
    pub fn from_hf_config_json(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let val: serde_json::Value = serde_json::from_str(&raw)?;
        let tc = val.get("text_config").unwrap_or(&val);
        let model_type = tc
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("qwen4_moe_text");

        let mut g = if model_type.contains("qwen3_5") || model_type.contains("qwen3.8") {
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
        if tc.get("num_hidden_layers").and_then(|x| x.as_u64()).is_some() {
            let attn_layers = (0..g.num_hidden_layers)
                .filter(|&l| g.is_attention_layer(l))
                .count() as u32;
            g.num_attn_layers = attn_layers;
            g.num_gdn_layers = g.num_hidden_layers.saturating_sub(attn_layers);
        }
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

        if let Some(arr) = tc.get("ple_layer_ids").and_then(|x| x.as_array()) {
            g.ple_layer_ids = arr
                .iter()
                .filter_map(|v| v.as_u64().map(|n| n as u32))
                .collect();
        }
        if let Some(vc) = val.get("vision_config") {
            let mut v = VisionGeometry::qwen_default(g.hidden_size);
            if let Some(x) = vc.get("depth").and_then(|x| x.as_u64()) {
                v.depth = x as u32;
            }
            if let Some(x) = vc.get("hidden_size").and_then(|x| x.as_u64()) {
                v.hidden_size = x as u32;
            }
            if let Some(x) = vc.get("intermediate_size").and_then(|x| x.as_u64()) {
                v.intermediate_size = x as u32;
            }
            if let Some(x) = vc.get("num_heads").and_then(|x| x.as_u64()) {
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
            g.vision = Some(v);
        }
        Ok(g)
    }
}

/// Unified 18-parameter runtime configuration matching VLLM-SM75 v0.1.8+ profiles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sm75Config {
    pub model_path: String,
    pub served_model_name: String,
    pub arch: ModelArch,
    pub quant: QuantScheme,
    /// Dense BF16/FP16/FP8 projection quantization mode (`--dense-quant`, default `int8-group128`).
    #[serde(default)]
    pub dense_quant: DenseQuantMode,
    /// `lm_head` quantization mode (`--lm-head-quant`, strictly defaults to `w8a16`).
    #[serde(default)]
    pub lm_head_quant: LmHeadQuantMode,
    /// Minimum per-tensor SQNR (dB) before automatic fallback from INT8 (`--int8-sqnr-min-db`).
    #[serde(default = "default_int8_sqnr_min_db")]
    pub int8_sqnr_min_db: f32,
    pub kv_dtype: KvCacheDType,
    /// `-1` enables auto-max GPU KV allocation across all SpecModes (Off / MTP / DFlash2 / DSpark).
    pub max_model_len: i64,
    pub max_num_seqs: u32,
    pub max_num_batched_tokens: u32,
    pub long_prefill_token_threshold: u32,
    pub gpu_memory_utilization: f32,
    pub cpu_kv_offload_gib: f32,
    /// Optional Tier-3 disk KV offload directory (`--disk-kv-offload-dir` / `SM75_DISK_KV_DIR`).
    #[serde(default)]
    pub disk_kv_offload_dir: Option<String>,
    /// Fixed quota for Tier-3 disk KV offload arena in GiB (`0.0` disables disk offload).
    #[serde(default)]
    pub disk_kv_offload_gib: f32,
    pub moe_top_k: Option<u32>,
    pub moe_norm_calibration: bool,
    pub moe_alpha_max: f32,
    pub spec_mode: SpecMode,
    pub topology: ParallelTopology,
    pub max_images_per_prompt: u32,
    pub enable_cuda_graph: bool,
    pub pstate_blocking_sync: bool,
    /// Enable per-category CUDA Event microsecond layer profiling (`--profile-layers` / `SM75_PROFILE_LAYERS=1`).
    #[serde(default)]
    pub profile_layers: bool,
    /// Unified Vision/ViT enable switch (`SM75_VISION=0|off|false|no` -> `false`, default `true`).
    #[serde(default = "default_vision_enabled")]
    pub vision_enabled: bool,
    /// Enable experimental certified INT4 `lm_head` QPN4 path (`SM75_LM_HEAD_CERTIFY=1|true|on`, default `false`).
    /// Tracked separately from `LmHeadQuantMode` to keep `W8A16` default and preserve exhaustive matches.
    #[serde(default = "default_lm_head_certify_qpn4")]
    pub lm_head_certify_qpn4: bool,
    /// Maximum decode stall budget (ms) permitted during chunked prefill scheduling (default `150`).
    #[serde(default = "default_prefill_stall_budget_ms")]
    pub prefill_stall_budget_ms: u32,
    /// Enable pure-phase prefill/decode interleaving (default `true`).
    #[serde(default = "default_pure_phase_interleave")]
    pub pure_phase_interleave: bool,
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
}

impl Default for Sm75Config {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            served_model_name: "Qwen4-35B-A3B-NVFP4".to_string(),
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            dense_quant: DenseQuantMode::Int8Group128,
            lm_head_quant: LmHeadQuantMode::W8A16,
            int8_sqnr_min_db: DEFAULT_INT8_SQNR_MIN_DB,
            kv_dtype: KvCacheDType::Fp8,
            max_model_len: -1,
            max_num_seqs: 4,
            max_num_batched_tokens: 5120,
            long_prefill_token_threshold: 1920,
            gpu_memory_utilization: 0.90,
            cpu_kv_offload_gib: 16.0,
            disk_kv_offload_dir: None,
            disk_kv_offload_gib: 0.0,
            moe_top_k: Some(8),
            moe_norm_calibration: false,
            moe_alpha_max: 2.0,
            spec_mode: SpecMode::Off,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            max_images_per_prompt: 8,
            enable_cuda_graph: true,
            pstate_blocking_sync: true,
            profile_layers: false,
            vision_enabled: DEFAULT_VISION_ENABLED,
            lm_head_certify_qpn4: DEFAULT_LM_HEAD_CERTIFY_QPN4,
            prefill_stall_budget_ms: DEFAULT_PREFILL_STALL_BUDGET_MS,
            pure_phase_interleave: DEFAULT_PURE_PHASE_INTERLEAVE,
            host: "0.0.0.0".to_string(),
            port: 8000,
            api_key: None,
        }
    }
}

impl Sm75Config {
    pub fn geometry(&self) -> ModelGeometry {
        match self.arch {
            ModelArch::Qwen4Moe35BA3B => ModelGeometry::qwen4_35b_a3b(),
            ModelArch::Qwen38Dense27B => ModelGeometry::qwen38_27b(),
        }
    }

    pub fn effective_moe_top_k(&self) -> u32 {
        let g = self.geometry();
        if g.num_experts == 0 {
            return 0;
        }
        self.moe_top_k.unwrap_or(g.k_train)
    }

    /// Enforce Watch Your Norms strong coupling and SM75 invariants.
    pub fn normalize_and_validate(&mut self) -> Result<()> {
        let g = self.geometry();
        if self.max_num_seqs == 0 || self.max_num_seqs > 64 {
            return Err(Sm75Error::InvalidConfig(format!(
                "max_num_seqs={} out of range [1, 64]",
                self.max_num_seqs
            )));
        }
        if !(0.2..=0.98).contains(&self.gpu_memory_utilization) {
            return Err(Sm75Error::InvalidConfig(format!(
                "gpu_memory_utilization={} out of range [0.2, 0.98]",
                self.gpu_memory_utilization
            )));
        }
        if self.max_images_per_prompt == 0 || self.max_images_per_prompt > 8 {
            return Err(Sm75Error::InvalidConfig(format!(
                "max_images_per_prompt={} must be in [1, 8]",
                self.max_images_per_prompt
            )));
        }
        if g.num_experts > 0 {
            let k = self.effective_moe_top_k();
            if k == 0 || k > 32 || k > g.num_experts {
                return Err(Sm75Error::InvalidConfig(format!(
                    "moe_top_k={} invalid for num_experts={}",
                    k, g.num_experts
                )));
            }
            // Strong coupling: whenever top-k != k_train, Watch Your Norms token_alpha MUST be enabled.
            self.moe_norm_calibration = k != g.k_train;
        } else {
            self.moe_top_k = None;
            self.moe_norm_calibration = false;
        }
        if self.max_model_len != -1 && self.max_model_len <= 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "max_model_len={} must be -1 (auto) or > 0",
                self.max_model_len
            )));
        }
        if self.max_num_batched_tokens == 0 {
            return Err(Sm75Error::InvalidConfig(
                "max_num_batched_tokens must be > 0".to_string(),
            ));
        }
        if !self.cpu_kv_offload_gib.is_finite() || self.cpu_kv_offload_gib < 0.0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "cpu_kv_offload_gib={} must be finite and >= 0.0",
                self.cpu_kv_offload_gib
            )));
        }
        if !self.disk_kv_offload_gib.is_finite() || self.disk_kv_offload_gib < 0.0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "disk_kv_offload_gib={} must be finite and >= 0.0",
                self.disk_kv_offload_gib
            )));
        }
        if self.topology.tp == 0 || !self.topology.tp.is_power_of_two() || self.topology.tp > 8 {
            return Err(Sm75Error::InvalidConfig(format!(
                "topology.tp={} must be 1, 2, 4, or 8",
                self.topology.tp
            )));
        }
        if self.topology.dp == 0 {
            return Err(Sm75Error::InvalidConfig(
                "topology.dp must be >= 1".to_string(),
            ));
        }
        if self.topology.ep == 0
            || self.topology.ep > self.topology.tp
            || !self.topology.ep.is_power_of_two()
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "topology.ep={} must be a power of two in [1, tp={}]",
                self.topology.ep, self.topology.tp
            )));
        }
        if self.topology.dcp == 0 || self.topology.tp % self.topology.dcp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "topology.dcp={} must divide tp={}",
                self.topology.dcp, self.topology.tp
            )));
        }
        if g.num_attention_heads % self.topology.tp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "num_attention_heads={} must be divisible by tp={}",
                g.num_attention_heads, self.topology.tp
            )));
        }
        if self.arch == ModelArch::Qwen4Moe35BA3B {
            if g.num_experts % self.topology.ep != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "topology.ep={} must divide num_experts={} for Qwen4Moe35BA3B",
                    self.topology.ep, g.num_experts
                )));
            }
            let packed_m = (g.num_attention_heads / self.topology.tp) * self.topology.dcp;
            if self.topology.dcp > 1 && packed_m > 8 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Qwen4Moe35BA3B TP={}+DCP={} packs (16/tp)*dcp={packed_m} > QSA_BLOCK_M=8",
                    self.topology.tp, self.topology.dcp
                )));
            }
        }
        if !self.int8_sqnr_min_db.is_finite() || self.int8_sqnr_min_db < 0.0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "int8_sqnr_min_db={} must be finite and >= 0.0",
                self.int8_sqnr_min_db
            )));
        }
        // Notice: NO artificial restriction between weight quant x spec mode x KV format!
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_kv_dtype_is_fp8() {
        let mut cfg = Sm75Config::default();
        assert_eq!(cfg.kv_dtype, KvCacheDType::Fp8);
        cfg.normalize_and_validate().unwrap();
    }

    #[test]
    fn default_quant_modes_and_sqnr_threshold() {
        let mut cfg = Sm75Config::default();
        assert_eq!(cfg.dense_quant, DenseQuantMode::Int8Group128);
        assert_eq!(cfg.lm_head_quant, LmHeadQuantMode::W8A16);
        assert_eq!(cfg.int8_sqnr_min_db, 35.0);
        assert_eq!(cfg.dense_quant.as_str(), "int8-group128");
        assert_eq!(cfg.lm_head_quant.as_str(), "w8a16");
        cfg.normalize_and_validate().unwrap();

        let json = serde_json::to_string(&cfg).unwrap();
        assert!(json.contains("\"dense_quant\":\"int8-group128\""));
        assert!(json.contains("\"lm_head_quant\":\"w8a16\""));
        assert!(json.contains("\"int8_sqnr_min_db\":35.0"));

        let decoded: Sm75Config = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.dense_quant, DenseQuantMode::Int8Group128);
        assert_eq!(decoded.lm_head_quant, LmHeadQuantMode::W8A16);
        assert_eq!(decoded.int8_sqnr_min_db, 35.0);
    }

    #[test]
    fn free_dense_and_lm_head_quant_matrix() {
        for dense in [
            DenseQuantMode::Int8Group128,
            DenseQuantMode::W8A16,
            DenseQuantMode::Fp16,
        ] {
            for lm_head in [
                LmHeadQuantMode::W8A16,
                LmHeadQuantMode::Fp16,
                LmHeadQuantMode::Int8Group128,
            ] {
                for kv in [KvCacheDType::Fp16, KvCacheDType::Fp8, KvCacheDType::Nvfp4] {
                    let mut cfg = Sm75Config {
                        dense_quant: dense,
                        lm_head_quant: lm_head,
                        kv_dtype: kv,
                        spec_mode: SpecMode::Mtp { num_spec_tokens: 4 },
                        ..Default::default()
                    };
                    cfg.normalize_and_validate().unwrap();
                }
            }
        }
    }

    #[test]
    fn validates_int8_sqnr_min_db_and_serde_backward_compat() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.5] {
            let mut cfg = Sm75Config {
                int8_sqnr_min_db: bad,
                ..Default::default()
            };
            assert!(cfg.normalize_and_validate().is_err());
        }
        for ok in [0.0, 35.0, 999.0] {
            let mut cfg = Sm75Config {
                int8_sqnr_min_db: ok,
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
        }

        let mut val: serde_json::Value = serde_json::to_value(Sm75Config::default()).unwrap();
        let obj = val.as_object_mut().unwrap();
        obj.remove("dense_quant");
        obj.remove("lm_head_quant");
        obj.remove("int8_sqnr_min_db");
        let parsed: Sm75Config = serde_json::from_value(val).unwrap();
        assert_eq!(parsed.dense_quant, DenseQuantMode::Int8Group128);
        assert_eq!(parsed.lm_head_quant, LmHeadQuantMode::W8A16);
        assert_eq!(parsed.int8_sqnr_min_db, 35.0);
    }

    #[test]
    fn v030_env_parsers_and_serde_defaults() {
        for off in ["0", "off", "OFF", "false", "False", "no", " no "] {
            assert!(!parse_vision_env_value(Some(off)), "expected false for {off:?}");
        }
        for on in [None, Some(""), Some("1"), Some("true"), Some("yes"), Some("on"), Some("auto")] {
            assert!(parse_vision_env_value(on), "expected true for {on:?}");
        }

        for on in ["1", "true", "TRUE", "on", " On "] {
            assert!(parse_lm_head_certify_env_value(Some(on)), "expected true for {on:?}");
        }
        for off in [None, Some(""), Some("0"), Some("false"), Some("off"), Some("no")] {
            assert!(!parse_lm_head_certify_env_value(off), "expected false for {off:?}");
        }

        let mut val: serde_json::Value = serde_json::to_value(Sm75Config::default()).unwrap();
        let obj = val.as_object_mut().unwrap();
        obj.remove("vision_enabled");
        obj.remove("lm_head_certify_qpn4");
        obj.remove("prefill_stall_budget_ms");
        obj.remove("pure_phase_interleave");
        let parsed: Sm75Config = serde_json::from_value(val).unwrap();
        assert!(parsed.vision_enabled);
        assert!(!parsed.lm_head_certify_qpn4);
        assert_eq!(parsed.prefill_stall_budget_ms, 150);
        assert!(parsed.pure_phase_interleave);
    }

    #[test]
    fn auto_for_gpus_unified_defaults_and_non_pow2_rounding() {
        assert_eq!(
            ParallelTopology::auto_for_gpus(1, ModelArch::Qwen4Moe35BA3B, false),
            ParallelTopology { tp: 1, ep: 1, dcp: 1, dp: 1 }
        );
        assert_eq!(
            ParallelTopology::auto_for_gpus(2, ModelArch::Qwen4Moe35BA3B, false),
            ParallelTopology { tp: 2, ep: 2, dcp: 1, dp: 1 }
        );
        assert_eq!(
            ParallelTopology::auto_for_gpus(3, ModelArch::Qwen4Moe35BA3B, false),
            ParallelTopology { tp: 2, ep: 2, dcp: 1, dp: 1 }
        );
        assert_eq!(
            ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ParallelTopology { tp: 4, ep: 4, dcp: 2, dp: 1 }
        );
        for n in [5, 6, 7] {
            assert_eq!(
                ParallelTopology::auto_for_gpus(n, ModelArch::Qwen4Moe35BA3B, false),
                ParallelTopology { tp: 4, ep: 4, dcp: 2, dp: 1 }
            );
            assert_eq!(
                ParallelTopology::auto_for_gpus(n, ModelArch::Qwen38Dense27B, false),
                ParallelTopology { tp: 4, ep: 1, dcp: 1, dp: 1 }
            );
        }
        assert_eq!(
            ParallelTopology::auto_for_gpus(8, ModelArch::Qwen4Moe35BA3B, false),
            ParallelTopology { tp: 8, ep: 4, dcp: 4, dp: 1 }
        );
        assert_eq!(
            ParallelTopology::auto_for_gpus(8, ModelArch::Qwen4Moe35BA3B, true),
            ParallelTopology { tp: 4, ep: 4, dcp: 2, dp: 2 }
        );
        assert_eq!(
            ParallelTopology::auto_for_gpus(2, ModelArch::Qwen38Dense27B, false),
            ParallelTopology { tp: 2, ep: 1, dcp: 1, dp: 1 }
        );
        assert_eq!(
            ParallelTopology::auto_for_gpus(8, ModelArch::Qwen38Dense27B, false),
            ParallelTopology { tp: 8, ep: 1, dcp: 4, dp: 1 }
        );
    }

    #[test]
    fn normalize_and_validate_rejects_invalid_topology_and_scalar_bounds() {
        // Reject TP=2+DCP=2 and TP=4+DCP=4 on Qwen4 (exceed QSA_BLOCK_M=8), allow TP=1+DCP=1.
        for bad_topo in [
            ParallelTopology { tp: 2, ep: 2, dcp: 2, dp: 1 },
            ParallelTopology { tp: 4, ep: 4, dcp: 4, dp: 1 },
            ParallelTopology { tp: 4, ep: 0, dcp: 2, dp: 1 },
            ParallelTopology { tp: 4, ep: 3, dcp: 2, dp: 1 },
            ParallelTopology { tp: 4, ep: 8, dcp: 2, dp: 1 },
            ParallelTopology { tp: 4, ep: 4, dcp: 2, dp: 0 },
            ParallelTopology { tp: 3, ep: 1, dcp: 1, dp: 1 },
        ] {
            let mut cfg = Sm75Config {
                arch: ModelArch::Qwen4Moe35BA3B,
                topology: bad_topo,
                ..Default::default()
            };
            assert!(
                cfg.normalize_and_validate().is_err(),
                "expected error for {bad_topo:?}"
            );
        }

        for good_topo in [
            ParallelTopology { tp: 1, ep: 1, dcp: 1, dp: 1 },
            ParallelTopology { tp: 2, ep: 2, dcp: 1, dp: 1 },
            ParallelTopology { tp: 4, ep: 4, dcp: 2, dp: 1 },
            ParallelTopology { tp: 8, ep: 4, dcp: 4, dp: 1 },
            ParallelTopology { tp: 4, ep: 4, dcp: 2, dp: 2 },
            ParallelTopology { tp: 2, ep: 2, dcp: 1, dp: 4 },
        ] {
            let mut cfg = Sm75Config {
                arch: ModelArch::Qwen4Moe35BA3B,
                topology: good_topo,
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
        }

        for bad_len in [-2, 0] {
            let mut cfg = Sm75Config {
                max_model_len: bad_len,
                ..Default::default()
            };
            assert!(cfg.normalize_and_validate().is_err());
        }
        let mut bad_batch = Sm75Config {
            max_num_batched_tokens: 0,
            ..Default::default()
        };
        assert!(bad_batch.normalize_and_validate().is_err());
        for bad_offload in [-1.0, f32::NAN, f32::INFINITY] {
            let mut cfg = Sm75Config {
                cpu_kv_offload_gib: bad_offload,
                ..Default::default()
            };
            assert!(cfg.normalize_and_validate().is_err());
        }

        // Verify ModelGeometry::from_hf_config_json keeps gdn/attn counts consistent on override.
        let tmp = std::env::temp_dir().join(format!(
            "sm75_geom_override_{}.json",
            std::process::id()
        ));
        std::fs::write(
            &tmp,
            r#"{"text_config":{"model_type":"qwen4_moe_text","num_hidden_layers":16}}"#,
        )
        .unwrap();
        let g = ModelGeometry::from_hf_config_json(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(g.num_hidden_layers, 16);
        assert_eq!(g.num_attn_layers, 4);
        assert_eq!(g.num_gdn_layers, 12);
    }
}
