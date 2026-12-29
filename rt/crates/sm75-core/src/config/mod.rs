use crate::error::{Result, Sm75Error};
use serde::{Deserialize, Serialize};


mod geometry;

pub use geometry::{ModelGeometry, VisionGeometry};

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

pub(super) fn default_one_f32() -> f32 {
    1.0
}

pub(super) fn default_post_norm_eps() -> f32 {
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

pub(super) fn default_video_min_pixels() -> u32 {
    4096
}

pub(super) fn default_video_max_pixels() -> u32 {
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
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        _ => true,
    }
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
mod tests;
