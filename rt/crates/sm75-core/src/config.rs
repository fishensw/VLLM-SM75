use crate::error::{Result, Sm75Error};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelArch {
    Qwen4Moe35BA3B,
    Qwen38Dense27B,
    #[serde(rename = "muse_glimmer_1_5_30b")]
    MuseGlimmer15_30B,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerAttnKind {
    FullAttention,
    SlidingAttention,
    GdnRecurrent,
    QsaSparse,
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_post_norm_eps() -> f32 {
    1e-5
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

/// Default idle request coalesce window (ms) (`SM75_IDLE_COALESCE_MS`, Contract `C-401`).
/// `10 ms` coalesces concurrent `C=4`/`C=8` bursts arriving a few ms apart into lockstep batching
/// (still overridable via `SM75_IDLE_COALESCE_MS`, e.g. `0` to disable coalescing).
pub const DEFAULT_IDLE_COALESCE_MS: u64 = 10;

/// Default SSD L3 prefix cache capacity (GiB).
pub const DEFAULT_SSD_CACHE_MAX_GB: u64 = 256;

/// Default SSD L3 interval checkpoint spacing (tokens).
pub const DEFAULT_SSD_CACHE_INTERVAL_TOKENS: u32 = 98_304;

/// Default minimum context length (tokens) eligible for SSD L3 caching.
pub const DEFAULT_SSD_CACHE_MIN_CONTEXT_TOKENS: u32 = 2_048;

/// Default long-context eviction protection threshold (tokens).
pub const DEFAULT_SSD_CACHE_PROTECT_LONG_TOKENS: u32 = 32_768;

/// Default persistent LBA-sorted `O_DIRECT` reader thread count.
pub const DEFAULT_SSD_CACHE_READ_THREADS: usize = 8;

/// Default D2 write coordinator pinned staging slot count (fixes FastLLM 4-slot 94.8% wait bottleneck).
pub const DEFAULT_SSD_CACHE_PINNED_SLOTS: usize = 8;

/// Default graceful shutdown drain timeout (ms) for SSD L3 writes.
pub const DEFAULT_SSD_CACHE_DRAIN_TIMEOUT_MS: u64 = 150_000;

/// Default `O_DIRECT` preference for V5 SSD reads (falls back to buffered `pread` with warning).
pub const DEFAULT_SSD_CACHE_DIRECT_IO: bool = true;

/// Default multimodal image embedding cache budget (MiB).
pub const DEFAULT_IMAGE_EMBED_CACHE_MB: usize = 2048;

/// Default maximum images permitted per multimodal prompt (`max_images_per_prompt`).
pub const DEFAULT_MAX_IMAGES_PER_PROMPT: u32 = 64;

/// Hard upper ceiling for configurable `max_images_per_prompt`.
pub const MAX_CONFIG_IMAGES_PER_PROMPT: u32 = 128;

/// Default maximum videos permitted per multimodal prompt (`max_videos_per_prompt`).
pub const DEFAULT_MAX_VIDEOS_PER_PROMPT: u32 = 2;

/// Hard upper ceiling for configurable `max_videos_per_prompt`.
pub const MAX_CONFIG_VIDEOS_PER_PROMPT: u32 = 8;

/// Default video frame sampling rate in frames per second (`video_fps`).
pub const DEFAULT_VIDEO_FPS: f32 = 2.0;

/// Default maximum sampled frames per video (`video_max_frames`).
pub const DEFAULT_VIDEO_MAX_FRAMES: u32 = 32;

/// Hard upper ceiling for configurable `video_max_frames`.
pub const MAX_CONFIG_VIDEO_FRAMES: u32 = 128;

/// Default maximum audios permitted per multimodal prompt (`max_audios_per_prompt`).
pub const DEFAULT_MAX_AUDIOS_PER_PROMPT: u32 = 0;

/// Hard upper ceiling for configurable `max_audios_per_prompt`.
pub const MAX_CONFIG_AUDIOS_PER_PROMPT: u32 = 8;

/// Default 12K prefill chunking mode.
pub const DEFAULT_PREFILL_CHUNK_12K_MODE: &str = "auto";

/// Physical SWA ring buffer slots per sequence for Muse-Glimmer (`2048 + 16`, aligned to 16).
/// Reserves 16 headroom slots beyond `sliding_window = 2048` (`window_left = 2047`) so max
/// DFlash2-15 (16-token verify) rollback at `context_len >= 2048` never overwrites live tokens.
pub const MUSE_SWA_RING_CAP: u32 = 2064;

/// Maximum per-rank Pool 1A SWA ring sequence slots matching the GPU Runner limit.
pub const MAX_MUSE_SWA_RING_SLOTS: u32 = 64;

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

fn default_ssd_cache_max_gb() -> u64 {
    DEFAULT_SSD_CACHE_MAX_GB
}

fn default_ssd_cache_interval_tokens() -> u32 {
    DEFAULT_SSD_CACHE_INTERVAL_TOKENS
}

fn default_ssd_cache_min_context_tokens() -> u32 {
    DEFAULT_SSD_CACHE_MIN_CONTEXT_TOKENS
}

fn default_ssd_cache_protect_long_tokens() -> u32 {
    DEFAULT_SSD_CACHE_PROTECT_LONG_TOKENS
}

fn default_ssd_cache_read_threads() -> usize {
    DEFAULT_SSD_CACHE_READ_THREADS
}

fn default_ssd_cache_pinned_slots() -> usize {
    DEFAULT_SSD_CACHE_PINNED_SLOTS
}

fn default_ssd_cache_drain_timeout_ms() -> u64 {
    DEFAULT_SSD_CACHE_DRAIN_TIMEOUT_MS
}

fn default_ssd_cache_direct_io() -> bool {
    DEFAULT_SSD_CACHE_DIRECT_IO
}

fn default_image_embed_cache_mb() -> usize {
    DEFAULT_IMAGE_EMBED_CACHE_MB
}

fn default_prefill_chunk_12k_mode() -> String {
    DEFAULT_PREFILL_CHUNK_12K_MODE.to_string()
}

fn default_max_videos_per_prompt() -> u32 {
    DEFAULT_MAX_VIDEOS_PER_PROMPT
}

fn default_video_fps() -> f32 {
    DEFAULT_VIDEO_FPS
}

fn default_video_max_frames() -> u32 {
    DEFAULT_VIDEO_MAX_FRAMES
}

fn default_max_audios_per_prompt() -> u32 {
    DEFAULT_MAX_AUDIOS_PER_PROMPT
}

fn default_video_min_pixels() -> u32 {
    4096
}

fn default_video_max_pixels() -> u32 {
    25_165_824
}

/// Configuration for the native Rust L3 V5 `O_DIRECT` SSD Prefix Cache & Write Coordinator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SsdPrefixCacheConfig {
    /// Directory root for V5 SSD prefix cache (`SM75_SSD_CACHE_DIR`, `--ssd-cache-dir`).
    pub ssd_cache_dir: Option<String>,
    /// Maximum disk quota in GiB (default `256`).
    #[serde(default = "default_ssd_cache_max_gb")]
    pub ssd_cache_max_gb: u64,
    /// Interval checkpoint spacing in tokens (default `98304`).
    #[serde(default = "default_ssd_cache_interval_tokens")]
    pub ssd_cache_interval_tokens: u32,
    /// Minimum context length in tokens before caching to SSD (default `2048`).
    #[serde(default = "default_ssd_cache_min_context_tokens")]
    pub ssd_cache_min_context_tokens: u32,
    /// Threshold in tokens above which long contexts receive eviction protection (default `32768`).
    #[serde(default = "default_ssd_cache_protect_long_tokens")]
    pub ssd_cache_protect_long_tokens: u32,
    /// Persistent LBA-sorted `O_DIRECT` read worker count (default `8`).
    #[serde(default = "default_ssd_cache_read_threads")]
    pub ssd_cache_read_threads: usize,
    /// D2 coordinator pinned staging slot count (default `8`).
    #[serde(default = "default_ssd_cache_pinned_slots")]
    pub ssd_cache_pinned_slots: usize,
    /// Graceful shutdown drain timeout in milliseconds (default `150_000`).
    #[serde(default = "default_ssd_cache_drain_timeout_ms")]
    pub ssd_cache_drain_timeout_ms: u64,
    /// Prefer `O_DIRECT` on Linux (gracefully falls back to buffered `pread`/`pwrite` with warning).
    #[serde(default = "default_ssd_cache_direct_io")]
    pub ssd_cache_direct_io: bool,
}

impl Default for SsdPrefixCacheConfig {
    fn default() -> Self {
        Self {
            ssd_cache_dir: None,
            ssd_cache_max_gb: DEFAULT_SSD_CACHE_MAX_GB,
            ssd_cache_interval_tokens: DEFAULT_SSD_CACHE_INTERVAL_TOKENS,
            ssd_cache_min_context_tokens: DEFAULT_SSD_CACHE_MIN_CONTEXT_TOKENS,
            ssd_cache_protect_long_tokens: DEFAULT_SSD_CACHE_PROTECT_LONG_TOKENS,
            ssd_cache_read_threads: DEFAULT_SSD_CACHE_READ_THREADS,
            ssd_cache_pinned_slots: DEFAULT_SSD_CACHE_PINNED_SLOTS,
            ssd_cache_drain_timeout_ms: DEFAULT_SSD_CACHE_DRAIN_TIMEOUT_MS,
            ssd_cache_direct_io: DEFAULT_SSD_CACHE_DIRECT_IO,
        }
    }
}

impl SsdPrefixCacheConfig {
    /// Returns `true` when `ssd_cache_dir` is set to a non-empty path.
    pub fn is_enabled(&self) -> bool {
        self.ssd_cache_dir
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
    }

    /// Disk quota converted from GiB to bytes (`saturating_mul`).
    pub fn quota_bytes(&self) -> u64 {
        self.ssd_cache_max_gb
            .saturating_mul(1024 * 1024 * 1024)
    }

    /// Apply `SM75_SSD_CACHE_DIR` when `ssd_cache_dir` is unset or blank.
    pub fn apply_env_overrides(&mut self) {
        if !self.is_enabled() {
            if let Ok(raw) = std::env::var("SM75_SSD_CACHE_DIR") {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    self.ssd_cache_dir = Some(trimmed.to_string());
                }
            }
        }
    }

    /// Construct default config hydrated from `SM75_SSD_CACHE_DIR`.
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        cfg.apply_env_overrides();
        cfg
    }
}

/// Pure helper parsing `SM75_VISION` value (`0|off|false|no` -> `false`, everything else -> `true`).
pub fn parse_vision_env_value(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Parse `SM75_VISION` environment variable for shared CLI/planner Vision enablement.
pub fn parse_vision_env() -> bool {
    parse_vision_env_value(std::env::var("SM75_VISION").ok().as_deref())
}

/// Pure helper checking whether `config.vision_enabled` and a `SM75_VISION` value request
/// resident ViT VRAM (`"resident"` / `"eager"` -> `true`; unset / `"ephemeral"` / off -> `false`).
pub fn vision_residency_is_resident_value(config: &Sm75Config, raw: Option<&str>) -> bool {
    config.vision_enabled
        && matches!(
            raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
            Some("resident" | "eager")
        )
}

/// Returns `true` iff Vision is enabled and `SM75_VISION` selects resident VRAM (`"resident"` / `"eager"`).
pub fn vision_residency_is_resident(config: &Sm75Config) -> bool {
    vision_residency_is_resident_value(config, std::env::var("SM75_VISION").ok().as_deref())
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

    /// Number of KV heads stored locally per TP rank (enables deterministic KV-head replication
    /// when `num_kv_heads < tp`, e.g. Muse-Glimmer `num_kv_heads = 2` on TP4 / TP8).
    pub fn local_kv_heads(self, num_kv_heads: u32) -> u32 {
        (num_kv_heads / self.tp.max(1)).max(1)
    }

    /// Number of TP ranks sharing each replicated KV head (`1` when `num_kv_heads >= tp`).
    pub fn kv_head_replica_group(self, num_kv_heads: u32) -> u32 {
        (self.tp.max(1) / num_kv_heads.max(1)).max(1)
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
            (8, ModelArch::MuseGlimmer15_30B) => Self {
                tp: 8,
                ep: 1,
                dcp: 1,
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
            (4, ModelArch::MuseGlimmer15_30B) => Self {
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
            (2, ModelArch::MuseGlimmer15_30B) => Self {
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
    pub moe_top_k: Option<u32>,
    pub moe_norm_calibration: bool,
    pub moe_alpha_max: f32,
    pub spec_mode: SpecMode,
    pub topology: ParallelTopology,
    pub max_images_per_prompt: u32,
    #[serde(default = "default_max_videos_per_prompt")]
    pub max_videos_per_prompt: u32,
    #[serde(default = "default_video_fps")]
    pub video_fps: f32,
    #[serde(default = "default_video_max_frames")]
    pub video_max_frames: u32,
    #[serde(default = "default_max_audios_per_prompt")]
    pub max_audios_per_prompt: u32,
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
    /// Native Rust L3 V5 `O_DIRECT` SSD prefix cache configuration.
    #[serde(default)]
    pub ssd_cache: SsdPrefixCacheConfig,
    /// Multimodal image embedding cache budget in MiB (default `2048`).
    #[serde(default = "default_image_embed_cache_mb")]
    pub image_embed_cache_mb: usize,
    /// 12K prefill chunking mode (default `"auto"`).
    #[serde(default = "default_prefill_chunk_12k_mode")]
    pub prefill_chunk_12k_mode: String,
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
            moe_top_k: Some(8),
            moe_norm_calibration: false,
            moe_alpha_max: 2.0,
            spec_mode: SpecMode::Off,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            max_images_per_prompt: DEFAULT_MAX_IMAGES_PER_PROMPT,
            max_videos_per_prompt: DEFAULT_MAX_VIDEOS_PER_PROMPT,
            video_fps: DEFAULT_VIDEO_FPS,
            video_max_frames: DEFAULT_VIDEO_MAX_FRAMES,
            max_audios_per_prompt: DEFAULT_MAX_AUDIOS_PER_PROMPT,
            enable_cuda_graph: true,
            pstate_blocking_sync: true,
            profile_layers: false,
            vision_enabled: DEFAULT_VISION_ENABLED,
            lm_head_certify_qpn4: DEFAULT_LM_HEAD_CERTIFY_QPN4,
            prefill_stall_budget_ms: DEFAULT_PREFILL_STALL_BUDGET_MS,
            pure_phase_interleave: DEFAULT_PURE_PHASE_INTERLEAVE,
            ssd_cache: SsdPrefixCacheConfig::default(),
            image_embed_cache_mb: DEFAULT_IMAGE_EMBED_CACHE_MB,
            prefill_chunk_12k_mode: DEFAULT_PREFILL_CHUNK_12K_MODE.to_string(),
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
            ModelArch::MuseGlimmer15_30B => ModelGeometry::muse_glimmer_1_5_30b(),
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
        if self.max_images_per_prompt == 0
            || self.max_images_per_prompt > MAX_CONFIG_IMAGES_PER_PROMPT
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "max_images_per_prompt={} must be in [1, {MAX_CONFIG_IMAGES_PER_PROMPT}]",
                self.max_images_per_prompt
            )));
        }
        if self.max_videos_per_prompt > MAX_CONFIG_VIDEOS_PER_PROMPT {
            return Err(Sm75Error::InvalidConfig(format!(
                "max_videos_per_prompt={} must be in [0, {MAX_CONFIG_VIDEOS_PER_PROMPT}]",
                self.max_videos_per_prompt
            )));
        }
        if !self.video_fps.is_finite() || self.video_fps <= 0.0 || self.video_fps > 60.0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "video_fps={} must be finite and in (0.0, 60.0]",
                self.video_fps
            )));
        }
        if self.video_max_frames == 0 || self.video_max_frames > MAX_CONFIG_VIDEO_FRAMES {
            return Err(Sm75Error::InvalidConfig(format!(
                "video_max_frames={} must be in [1, {MAX_CONFIG_VIDEO_FRAMES}]",
                self.video_max_frames
            )));
        }
        if self.max_audios_per_prompt > MAX_CONFIG_AUDIOS_PER_PROMPT {
            return Err(Sm75Error::InvalidConfig(format!(
                "max_audios_per_prompt={} must be in [0, {MAX_CONFIG_AUDIOS_PER_PROMPT}]",
                self.max_audios_per_prompt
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
        if self.topology.dcp == 0 || !self.topology.tp.is_multiple_of(self.topology.dcp) {
            return Err(Sm75Error::InvalidConfig(format!(
                "topology.dcp={} must divide tp={}",
                self.topology.dcp, self.topology.tp
            )));
        }
        if !g.num_attention_heads.is_multiple_of(self.topology.tp) {
            return Err(Sm75Error::InvalidConfig(format!(
                "num_attention_heads={} must be divisible by tp={}",
                g.num_attention_heads, self.topology.tp
            )));
        }
        if self.arch == ModelArch::Qwen4Moe35BA3B {
            if !g.num_experts.is_multiple_of(self.topology.ep) {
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
        if self.arch == ModelArch::MuseGlimmer15_30B && self.topology.dcp != 1 {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseGlimmer15_30B does not support topology.dcp={} yet: uses deterministic KV-head replication + hybrid SWA/Global pools (dcp=1 only)",
                self.topology.dcp
            )));
        }
        if !self.int8_sqnr_min_db.is_finite() || self.int8_sqnr_min_db < 0.0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "int8_sqnr_min_db={} must be finite and >= 0.0",
                self.int8_sqnr_min_db
            )));
        }
        if self.ssd_cache.ssd_cache_read_threads == 0
            || self.ssd_cache.ssd_cache_read_threads > 64
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "ssd_cache_read_threads={} out of range [1, 64]",
                self.ssd_cache.ssd_cache_read_threads
            )));
        }
        if self.ssd_cache.ssd_cache_pinned_slots == 0
            || self.ssd_cache.ssd_cache_pinned_slots > 64
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "ssd_cache_pinned_slots={} out of range [1, 64]",
                self.ssd_cache.ssd_cache_pinned_slots
            )));
        }
        if self.ssd_cache.ssd_cache_interval_tokens == 0 {
            return Err(Sm75Error::InvalidConfig(
                "ssd_cache_interval_tokens must be > 0".to_string(),
            ));
        }
        if self.ssd_cache.is_enabled() && self.ssd_cache.ssd_cache_max_gb == 0 {
            return Err(Sm75Error::InvalidConfig(
                "ssd_cache_max_gb must be > 0 when ssd_cache_dir is set".to_string(),
            ));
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

    #[test]
    fn muse_glimmer_from_hf_config_json_and_topology_contract() {
        let arch_json = serde_json::to_string(&ModelArch::MuseGlimmer15_30B).unwrap();
        assert_eq!(arch_json, "\"muse_glimmer_1_5_30b\"");
        let arch_back: ModelArch = serde_json::from_str(&arch_json).unwrap();
        assert_eq!(arch_back, ModelArch::MuseGlimmer15_30B);

        let mut layer_types = Vec::with_capacity(52);
        for l in 0..52u32 {
            if l % 4 == 3 {
                layer_types.push("full_attention");
            } else {
                layer_types.push("sliding_attention");
            }
        }
        let cfg_doc = serde_json::json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "vocab_size": 202048,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "sliding_window": 2048,
                "max_position_embeddings": 1048576,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "rope_theta": 500000.0,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "layer_types": layer_types,
            },
            "vision_config": {
                "depth": 50,
                "hidden_size": 1536,
                "intermediate_size": 8960,
                "num_heads": 16,
                "out_hidden_size": 6656,
                "patch_size": 14,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
            }
        });
        let tmp = std::env::temp_dir().join(format!(
            "sm75_muse_geom_{}.json",
            std::process::id()
        ));
        std::fs::write(&tmp, serde_json::to_string(&cfg_doc).unwrap()).unwrap();
        let g = ModelGeometry::from_hf_config_json(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(g.arch, ModelArch::MuseGlimmer15_30B);
        assert_eq!(g.hidden_size, 6656);
        assert_eq!(g.intermediate_size, 19968);
        assert_eq!(g.vocab_size, 202_048);
        assert_eq!(g.num_hidden_layers, 52);
        assert_eq!(g.num_gdn_layers, 0);
        assert_eq!(g.num_attn_layers, 52);
        assert_eq!(g.num_swa_layers(), 39);
        assert_eq!(g.num_global_attn_layers(), 13);
        assert_eq!(g.num_attention_heads, 32);
        assert_eq!(g.num_key_value_heads, 2);
        assert_eq!(g.head_dim, 128);
        assert_eq!(g.sliding_window, Some(2048));
        assert_eq!(g.max_position_embeddings, 1_048_576);
        assert!((g.rms_norm_eps - 1e-5).abs() < 1e-9);
        assert!((g.post_norm_eps - 1e-8).abs() < 1e-12);
        assert!((g.qk_scale_factor - 3.87).abs() < 1e-6);
        assert!((g.output_multiplier - 0.196_116_14_f32).abs() < 1e-7);
        assert!((g.final_logit_softcapping - 20.0).abs() < 1e-6);
        assert!(g.use_gemma_layer_norm_offset);
        assert!(g.has_embed_norm);
        assert!(g.has_attn_gate);
        for l in 0..52usize {
            if l % 4 == 3 {
                assert_eq!(g.layer_kind(l), LayerAttnKind::FullAttention);
                assert!(!g.is_sliding_layer(l));
                assert!(!g.layer_uses_rope(l));
                assert_eq!(g.layer_rope_theta[l], 0.0);
            } else {
                assert_eq!(g.layer_kind(l), LayerAttnKind::SlidingAttention);
                assert!(g.is_sliding_layer(l));
                assert!(g.layer_uses_rope(l));
                assert_eq!(g.layer_rope_theta[l], 500_000.0);
            }
        }
        let v = g.vision.expect("muse vision config must be parsed");
        assert_eq!(v.depth, 50);
        assert_eq!(v.hidden_size, 1536);
        assert_eq!(v.intermediate_size, 8960);
        assert_eq!(v.num_heads, 16);
        assert_eq!(v.out_hidden_size, 6656);
        assert_eq!(v.patch_size, 14);
        assert_eq!(v.spatial_merge_size, 2);
        assert_eq!(v.temporal_patch_size, 2);

        // Topology defaults + deterministic KV-head replication on TP4 / TP8.
        for (gpus, tp) in [(1, 1), (2, 2), (4, 4), (8, 8)] {
            let topo = ParallelTopology::auto_for_gpus(gpus, ModelArch::MuseGlimmer15_30B, false);
            assert_eq!(topo, ParallelTopology { tp, ep: 1, dcp: 1, dp: 1 });
            let mut cfg = Sm75Config {
                arch: ModelArch::MuseGlimmer15_30B,
                topology: topo,
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
        }
        assert_eq!(
            ParallelTopology { tp: 4, ep: 1, dcp: 1, dp: 1 }.local_kv_heads(2),
            1
        );
        assert_eq!(
            ParallelTopology { tp: 4, ep: 1, dcp: 1, dp: 1 }.kv_head_replica_group(2),
            2
        );
        assert_eq!(
            ParallelTopology { tp: 8, ep: 1, dcp: 1, dp: 1 }.kv_head_replica_group(2),
            4
        );
        for dp_topo in [
            ParallelTopology { tp: 2, ep: 1, dcp: 1, dp: 2 },
            ParallelTopology { tp: 4, ep: 1, dcp: 1, dp: 2 },
            ParallelTopology { tp: 2, ep: 1, dcp: 1, dp: 4 },
        ] {
            let mut cfg = Sm75Config {
                arch: ModelArch::MuseGlimmer15_30B,
                topology: dp_topo,
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
        }
        assert_eq!(MUSE_SWA_RING_CAP, 2064);
        assert_eq!(MAX_MUSE_SWA_RING_SLOTS, 64);
        for bad_dcp in [2u32, 4] {
            let mut cfg = Sm75Config {
                arch: ModelArch::MuseGlimmer15_30B,
                topology: ParallelTopology {
                    tp: 4,
                    ep: 1,
                    dcp: bad_dcp,
                    dp: 1,
                },
                ..Default::default()
            };
            assert!(
                cfg.normalize_and_validate().is_err(),
                "MuseGlimmer15_30B must reject dcp={bad_dcp}"
            );
        }

        // Backward compat: JSON missing new ModelGeometry fields deserializes cleanly.
        let mut val: serde_json::Value = serde_json::to_value(ModelGeometry::qwen4_35b_a3b()).unwrap();
        let obj = val.as_object_mut().unwrap();
        for k in [
            "layer_types",
            "layer_rope_theta",
            "sliding_window",
            "qk_scale_factor",
            "output_multiplier",
            "final_logit_softcapping",
            "post_norm_eps",
            "use_gemma_layer_norm_offset",
            "has_embed_norm",
            "has_attn_gate",
        ] {
            obj.remove(k);
        }
        let decoded: ModelGeometry = serde_json::from_value(val).unwrap();
        assert_eq!(decoded.qk_scale_factor, 1.0);
        assert_eq!(decoded.output_multiplier, 1.0);
        assert_eq!(decoded.final_logit_softcapping, 0.0);
        assert!((decoded.post_norm_eps - 1e-5).abs() < 1e-9);
        assert!(!decoded.use_gemma_layer_norm_offset);
        assert!(!decoded.has_embed_norm);
        assert!(!decoded.has_attn_gate);
        assert_eq!(decoded.sliding_window, None);
    }

    #[test]
    fn ssd_cache_and_c103_fields_serde_defaults_and_validation() {
        let mut cfg = Sm75Config::default();
        assert_eq!(cfg.ssd_cache.ssd_cache_dir, None);
        assert!(!cfg.ssd_cache.is_enabled());
        assert_eq!(cfg.ssd_cache.ssd_cache_max_gb, 256);
        assert_eq!(cfg.ssd_cache.ssd_cache_interval_tokens, 98_304);
        assert_eq!(cfg.ssd_cache.ssd_cache_min_context_tokens, 2_048);
        assert_eq!(cfg.ssd_cache.ssd_cache_protect_long_tokens, 32_768);
        assert_eq!(cfg.ssd_cache.ssd_cache_read_threads, 8);
        assert_eq!(cfg.ssd_cache.ssd_cache_pinned_slots, 8);
        assert_eq!(cfg.ssd_cache.ssd_cache_drain_timeout_ms, 150_000);
        assert!(cfg.ssd_cache.ssd_cache_direct_io);
        assert_eq!(cfg.image_embed_cache_mb, 2048);
        assert_eq!(cfg.prefill_chunk_12k_mode, "auto");
        assert_eq!(DEFAULT_IDLE_COALESCE_MS, 10);
        cfg.normalize_and_validate().unwrap();

        let mut val: serde_json::Value = serde_json::to_value(&cfg).unwrap();
        let obj = val.as_object_mut().unwrap();
        obj.remove("ssd_cache");
        obj.remove("image_embed_cache_mb");
        obj.remove("prefill_chunk_12k_mode");
        let parsed: Sm75Config = serde_json::from_value(val).unwrap();
        assert_eq!(parsed.ssd_cache, SsdPrefixCacheConfig::default());
        assert_eq!(parsed.image_embed_cache_mb, 2048);
        assert_eq!(parsed.prefill_chunk_12k_mode, "auto");

        // Partial ssd_cache JSON fills remaining defaults cleanly.
        let partial: SsdPrefixCacheConfig =
            serde_json::from_str(r#"{"ssd_cache_dir":"/mnt/nvme/sm75"}"#).unwrap();
        assert!(partial.is_enabled());
        assert_eq!(partial.ssd_cache_pinned_slots, 8);
        assert_eq!(partial.ssd_cache_read_threads, 8);
        assert_eq!(partial.quota_bytes(), 256u64 * 1024 * 1024 * 1024);

        // Validation catches out-of-range settings.
        let mut bad = Sm75Config::default();
        bad.ssd_cache.ssd_cache_pinned_slots = 0;
        assert!(bad.normalize_and_validate().is_err());

        let mut bad2 = Sm75Config::default();
        bad2.ssd_cache.ssd_cache_dir = Some("/tmp/v5".to_string());
        bad2.ssd_cache.ssd_cache_max_gb = 0;
        assert!(bad2.normalize_and_validate().is_err());

        // Non-destructive CapacityUnavailable error variant exists and formats cleanly.
        let err = Sm75Error::CapacityUnavailable("ledger full".to_string());
        assert!(err.to_string().contains("capacity unavailable"));
    }

    #[test]
    fn max_images_per_prompt_defaults_to_64_and_caps_at_128() {
        let cfg = Sm75Config::default();
        assert_eq!(DEFAULT_MAX_IMAGES_PER_PROMPT, 64);
        assert_eq!(MAX_CONFIG_IMAGES_PER_PROMPT, 128);
        assert_eq!(cfg.max_images_per_prompt, 64);

        for ok in [1u32, 8, 64, 128] {
            let mut c = Sm75Config {
                max_images_per_prompt: ok,
                ..Default::default()
            };
            c.normalize_and_validate().unwrap();
        }
        for bad in [0u32, 129, 256] {
            let mut c = Sm75Config {
                max_images_per_prompt: bad,
                ..Default::default()
            };
            assert!(c.normalize_and_validate().is_err(), "expected err for max_images_per_prompt={bad}");
        }
    }

    #[test]
    fn video_and_audio_config_defaults_validation_and_geometry_fields() {
        let mut cfg = Sm75Config::default();
        assert_eq!(DEFAULT_MAX_VIDEOS_PER_PROMPT, 2);
        assert_eq!(MAX_CONFIG_VIDEOS_PER_PROMPT, 8);
        assert_eq!(DEFAULT_VIDEO_FPS, 2.0);
        assert_eq!(DEFAULT_VIDEO_MAX_FRAMES, 32);
        assert_eq!(MAX_CONFIG_VIDEO_FRAMES, 128);
        assert_eq!(DEFAULT_MAX_AUDIOS_PER_PROMPT, 0);
        assert_eq!(MAX_CONFIG_AUDIOS_PER_PROMPT, 8);
        assert_eq!(cfg.max_videos_per_prompt, 2);
        assert_eq!(cfg.video_fps, 2.0);
        assert_eq!(cfg.video_max_frames, 32);
        assert_eq!(cfg.max_audios_per_prompt, 0);
        cfg.normalize_and_validate().unwrap();

        // Serde backward compatibility when new fields are omitted from JSON.
        let mut val: serde_json::Value = serde_json::to_value(&cfg).unwrap();
        let obj = val.as_object_mut().unwrap();
        for key in [
            "max_videos_per_prompt",
            "video_fps",
            "video_max_frames",
            "max_audios_per_prompt",
        ] {
            obj.remove(key);
        }
        let parsed: Sm75Config = serde_json::from_value(val).unwrap();
        assert_eq!(parsed.max_videos_per_prompt, DEFAULT_MAX_VIDEOS_PER_PROMPT);
        assert_eq!(parsed.video_fps, DEFAULT_VIDEO_FPS);
        assert_eq!(parsed.video_max_frames, DEFAULT_VIDEO_MAX_FRAMES);
        assert_eq!(parsed.max_audios_per_prompt, DEFAULT_MAX_AUDIOS_PER_PROMPT);

        // Validation boundaries.
        for ok_v in [0u32, 2, 8] {
            let mut c = Sm75Config {
                max_videos_per_prompt: ok_v,
                ..Default::default()
            };
            c.normalize_and_validate().unwrap();
        }
        assert!(Sm75Config {
            max_videos_per_prompt: 9,
            ..Default::default()
        }
        .normalize_and_validate()
        .is_err());

        for bad_fps in [0.0f32, -1.0, 61.0, f32::NAN, f32::INFINITY] {
            let mut c = Sm75Config {
                video_fps: bad_fps,
                ..Default::default()
            };
            assert!(c.normalize_and_validate().is_err());
        }
        for bad_frames in [0u32, 129] {
            let mut c = Sm75Config {
                video_max_frames: bad_frames,
                ..Default::default()
            };
            assert!(c.normalize_and_validate().is_err());
        }
        assert!(Sm75Config {
            max_audios_per_prompt: 9,
            ..Default::default()
        }
        .normalize_and_validate()
        .is_err());

        // VisionGeometry & ModelGeometry video/audio fields + HF config.json parsing.
        let g = ModelGeometry::qwen4_35b_a3b();
        assert!(!g.has_audio_tower);
        let vg = g.vision.unwrap();
        assert_eq!(vg.video_token_id, None);
        assert_eq!(vg.video_min_pixels, 4096);
        assert_eq!(vg.video_max_pixels, 25_165_824);

        let tmp = std::env::temp_dir().join(format!(
            "sm75_video_audio_geom_{}.json",
            std::process::id()
        ));
        std::fs::write(
            &tmp,
            r#"{"video_token_id":151656,"audio_config":{"d_model":1280},"vision_config":{"depth":27,"hidden_size":1152,"intermediate_size":4304,"num_heads":16,"out_hidden_size":2048,"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2,"video_min_pixels":8192,"video_max_pixels":12582912}}"#,
        )
        .unwrap();
        let loaded = ModelGeometry::from_hf_config_json(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(loaded.has_audio_tower);
        let lv = loaded.vision.unwrap();
        assert_eq!(lv.video_token_id, Some(151_656));
        assert_eq!(lv.video_min_pixels, 8192);
        assert_eq!(lv.video_max_pixels, 12_582_912);
    }
}
