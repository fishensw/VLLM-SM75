use crate::config::{validate_profile_id, AppError, AppResult};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sm75_core::config::{
    DenseQuantMode, DpKvP2pMode, KvCacheDType, KvOffloadMode, LmHeadQuantMode, ModelArch,
    ModelGeometry, MoePrefillAccumMode, PrecisionMode, PrefillArDType, QsaIndexerDType,
    QuantScheme, DEFAULT_MUSE_RADIX_SLOTS, MAX_MUSE_RADIX_SLOTS,
};
use sm75_core::hw::HostTopology;
use sm75_core::tuning::{
    canonical_tuning_descriptors, expand_precision_mode_for_arch, floor_pow2_gpus,
    infer_precision_mode_for_arch, parse_model_family, recommended_for_hardware,
    recommended_precision_mode, scan_debug_env_overrides, AutoBool, AutoU32, AutoUsize,
    CliEmitMode, EffectiveRuntimeConfig, HardwareTopologyProfile, NamedPreset, P2pDmaModePolicy,
    PackCacheMode, PleRamMode, PrefillArRouteMode, RtTuningConfig, VisionMode,
    DEFAULT_DP_MAX_QUEUED_TOKEN_IMBALANCE, DEFAULT_ENABLE_PREMIX_L2,
    DEFAULT_PACKED_PREFILL_MAX_BATCH, DEFAULT_PACKED_PREFILL_MAX_TOKENS,
    DEFAULT_PACKED_PREFILL_MIN_DECODE, DEFAULT_PACKED_PREFILL_MIN_LEN,
    DEFAULT_PACKED_PREFILL_WAIT_MS, DEFAULT_TOOLCALL_COMPAT_MODE,
    DEFAULT_TOOLCALL_FORWARD_UNKNOWN, SCHEMA_HASH, TUNING_SCHEMA_VERSION,
};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::str::FromStr;

pub const DEFAULT_KV_CACHE_DTYPE: &str = "fp8";
pub const DEFAULT_CPU_KV_OFFLOAD_GB: f64 = 16.0;
pub const DEFAULT_SSD_CACHE_MAX_GB: u64 = 256;
pub const DEFAULT_SSD_CACHE_INTERVAL_TOKENS: u32 = 98_304;
pub const DEFAULT_IMAGE_EMBED_CACHE_MB: u32 = 2048;
pub const DEFAULT_IMAGE_DECODE_CONCURRENCY: u32 = 8;
pub const DEFAULT_PACK_CACHE_DIR: &str = "/var/cache/sm75-pack";
pub const DEFAULT_PACK_CACHE_MAX_GB: u32 = 0;
pub const DEFAULT_PACK_READ_THREADS: u32 = 4;
pub const DEFAULT_LOAD_PREFETCH_BUDGET_GB: u32 = 4;
pub const DEFAULT_DENSE_QUANT: &str = "fp16";
pub const DEFAULT_LM_HEAD_QUANT: &str = "fp16";
pub const DEFAULT_PREFILL_AR_DTYPE: &str = "fp16";
pub const DEFAULT_QSA_INDEXER_DTYPE: &str = "fp16";
pub const DEFAULT_MOE_PREFILL_ACCUM: &str = "auto";
pub const DEFAULT_INT8_SQNR_MIN_DB: f64 = 35.0;
pub const DEFAULT_GPU_MEMORY_UTILIZATION: f64 = 0.90;
pub const DEFAULT_REQUEST_TIMEOUT_SECS: u64 = 0;
pub const DEFAULT_MAX_BODY_BYTES: u64 = 256 * 1024 * 1024;
pub const DEFAULT_WORKER_SPIN_US: u64 = 50;
pub const DEFAULT_PSTATE_IDLE_SECS: u32 = 30;

const MIB_U64: u64 = 1024 * 1024;

/// Round a finite `f64` to `decimals` decimal places to eliminate IEEE-754 `f32 -> f64`
/// widening artifacts (e.g., `0.90_f32 as f64 == 0.8999999761581421 -> 0.9`).
#[inline]
pub fn round_clean_f64(v: f64, decimals: i32) -> f64 {
    if !v.is_finite() {
        return v;
    }
    let factor = 10_f64.powi(decimals.clamp(0, 9));
    let rounded = (v * factor).round() / factor;
    if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}

fn deserialize_bool_or_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Value::deserialize(deserializer)?;
    match val {
        Value::Bool(true) => Ok("on".to_string()),
        Value::Bool(false) => Ok("off".to_string()),
        Value::String(s) => Ok(s),
        Value::Number(n) => Ok(n.to_string()),
        Value::Null => Ok("auto".to_string()),
        other => Err(serde::de::Error::custom(format!(
            "expected string or bool, got {other}"
        ))),
    }
}

fn default_arch() -> String {
    "qwen4".to_string()
}
fn default_quant() -> String {
    "nvfp4".to_string()
}
fn default_tp() -> u32 {
    4
}
fn default_dp() -> u32 {
    1
}
fn default_ep() -> u32 {
    4
}
fn default_dcp() -> u32 {
    2
}
fn default_max_model_len() -> i64 {
    -1
}
fn default_max_num_seqs() -> u32 {
    4
}
fn default_gpu_util() -> f64 {
    DEFAULT_GPU_MEMORY_UTILIZATION
}
fn default_spec_method() -> String {
    "off".to_string()
}
fn default_num_spec_tokens() -> u32 {
    7
}
fn default_kv_dtype() -> String {
    DEFAULT_KV_CACHE_DTYPE.to_string()
}
fn default_true() -> bool {
    true
}
fn default_cpu_kv_gb() -> f64 {
    DEFAULT_CPU_KV_OFFLOAD_GB
}
fn default_ssd_max_gb() -> u64 {
    DEFAULT_SSD_CACHE_MAX_GB
}
fn default_ssd_interval() -> u32 {
    DEFAULT_SSD_CACHE_INTERVAL_TOKENS
}
fn default_vision_mode() -> String {
    "ephemeral".to_string()
}
fn default_max_images() -> u32 {
    64
}
fn default_max_videos() -> u32 {
    2
}
fn default_video_fps() -> f64 {
    2.0
}
fn default_video_max_frames() -> u32 {
    32
}
fn default_image_embed_cache_mb() -> u32 {
    DEFAULT_IMAGE_EMBED_CACHE_MB
}
fn default_image_decode_concurrency() -> u32 {
    DEFAULT_IMAGE_DECODE_CONCURRENCY
}
fn default_pack_cache_mode() -> String {
    "auto".to_string()
}
fn default_pack_cache_dir() -> String {
    DEFAULT_PACK_CACHE_DIR.to_string()
}
fn default_pack_read_threads() -> u32 {
    DEFAULT_PACK_READ_THREADS
}
fn default_load_prefetch_budget_gb() -> u32 {
    DEFAULT_LOAD_PREFETCH_BUDGET_GB
}
fn default_ple_ram_mode() -> String {
    "auto".to_string()
}
fn default_dense_quant() -> String {
    DEFAULT_DENSE_QUANT.to_string()
}
fn default_lm_head_quant() -> String {
    DEFAULT_LM_HEAD_QUANT.to_string()
}
fn default_moe_prefill_accum() -> String {
    DEFAULT_MOE_PREFILL_ACCUM.to_string()
}
fn default_int8_sqnr_min_db() -> f64 {
    DEFAULT_INT8_SQNR_MIN_DB
}
fn default_prefill_chunk_mode() -> String {
    "auto".to_string()
}
fn default_long_prefill_threshold() -> u32 {
    1920
}
fn default_auto_str() -> String {
    "auto".to_string()
}
fn default_request_timeout_secs() -> u64 {
    DEFAULT_REQUEST_TIMEOUT_SECS
}
fn default_max_body_bytes() -> u64 {
    DEFAULT_MAX_BODY_BYTES
}
fn default_worker_spin_us() -> u64 {
    DEFAULT_WORKER_SPIN_US
}
fn default_power_mode() -> String {
    "pstate".to_string()
}
fn default_pstate_idle_secs() -> u32 {
    DEFAULT_PSTATE_IDLE_SECS
}
fn default_packed_prefill_wait_ms() -> u64 {
    DEFAULT_PACKED_PREFILL_WAIT_MS
}
fn default_packed_prefill_min_decode() -> usize {
    DEFAULT_PACKED_PREFILL_MIN_DECODE
}
fn default_packed_prefill_max_batch() -> usize {
    DEFAULT_PACKED_PREFILL_MAX_BATCH
}
fn default_packed_prefill_max_tokens() -> usize {
    DEFAULT_PACKED_PREFILL_MAX_TOKENS
}
fn default_packed_prefill_min_len() -> usize {
    DEFAULT_PACKED_PREFILL_MIN_LEN
}
fn default_dp_imbalance() -> Option<u64> {
    Some(DEFAULT_DP_MAX_QUEUED_TOKEN_IMBALANCE)
}

/// Structured C-508 / C-701 RT runtime configuration covering all 3 tiers + promoted
/// `v0.2.2-beta2` parametric tuning fields (Single Source of Truth backed by `sm75-core::tuning`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct RtConfig {
    // Tier 1: Model & Quant
    pub model_path: String,
    pub served_model_name: String,
    #[serde(default = "default_arch")]
    pub arch: String,
    #[serde(default = "default_quant")]
    pub quant: String,

    // Tier 1: Parallelism & GPU selection
    #[serde(default = "default_tp")]
    pub tp: u32,
    #[serde(default = "default_dp")]
    pub dp: u32,
    #[serde(default = "default_ep")]
    pub ep: u32,
    #[serde(default = "default_dcp")]
    pub dcp: u32,
    pub cuda_visible_devices: String,

    // Tier 1: Context & Concurrency
    #[serde(default = "default_max_model_len")]
    pub max_model_len: i64,
    #[serde(default = "default_max_num_seqs")]
    pub max_num_seqs: u32,
    #[serde(default = "default_gpu_util")]
    pub gpu_memory_utilization: f64,

    // Tier 1: Speculative decoding
    #[serde(default = "default_spec_method")]
    pub spec_method: String,
    pub draft_model: String,
    #[serde(default = "default_num_spec_tokens")]
    pub num_speculative_tokens: u32,
    #[serde(default = "default_true")]
    pub spec_adaptive: bool,

    // Tier 2: KV & Multi-tier Cache
    #[serde(default = "default_kv_dtype")]
    pub kv_cache_dtype: String,
    #[serde(default = "default_true")]
    pub prefix_caching: bool,
    #[serde(default)]
    pub muse_radix_slots: u32,
    #[serde(default = "default_cpu_kv_gb")]
    pub kv_cpu_offload_gb: f64,
    #[serde(default)]
    pub kv_offload_mode: Option<String>,
    #[serde(default)]
    pub dp_kv_p2p: Option<String>,
    #[serde(default)]
    pub ssd_cache_enabled: Option<bool>,
    pub ssd_cache_dir: String,
    #[serde(default = "default_ssd_max_gb")]
    pub ssd_cache_max_gb: u64,
    #[serde(default = "default_ssd_interval")]
    pub ssd_cache_interval_tokens: u32,

    // Tier 2: Multimodal
    #[serde(default = "default_vision_mode")]
    pub vision_mode: String,
    #[serde(default = "default_max_images")]
    pub max_images_per_prompt: u32,
    #[serde(default = "default_max_videos")]
    pub max_videos_per_prompt: u32,
    #[serde(default = "default_video_fps")]
    pub video_fps: f64,
    #[serde(default = "default_video_max_frames")]
    pub video_max_frames: u32,
    #[serde(default = "default_image_embed_cache_mb")]
    pub image_embed_cache_mb: u32,
    #[serde(default = "default_image_decode_concurrency")]
    pub image_decode_concurrency: u32,

    // Tier 2: Fast Load & Host Memory
    #[serde(default = "default_pack_cache_mode")]
    pub pack_cache_mode: String,
    #[serde(default = "default_pack_cache_dir")]
    pub pack_cache_dir: String,
    #[serde(default)]
    pub pack_cache_max_gb: u32,
    #[serde(default = "default_pack_read_threads")]
    pub pack_read_threads: u32,
    #[serde(default = "default_true")]
    pub pack_async_commit: bool,
    #[serde(default = "default_load_prefetch_budget_gb")]
    pub load_prefetch_budget_gb: u32,
    #[serde(default = "default_ple_ram_mode")]
    pub ple_ram_mode: String,
    pub host_malloc_trim_secs: u32,

    // Tier 3: Operators & Precision
    /// Unified weight precision mode (`fp16_quality` | `int8_speed` | `custom`; empty string auto-infers from sub-fields).
    #[serde(default)]
    pub precision_mode: String,
    #[serde(default = "default_dense_quant")]
    pub dense_quant: String,
    #[serde(default = "default_lm_head_quant")]
    pub lm_head_quant: String,
    /// Orthogonal Prefill AllReduce wire precision (`""` on legacy SQLite -> expands under `int8_speed`, else `fp16`).
    #[serde(default)]
    pub prefill_ar_dtype: String,
    /// Orthogonal QSA10 Indexer Pool-2 dtype (`""` on legacy SQLite -> expands under Qwen4 `int8_speed`, else `fp16`).
    #[serde(default)]
    pub qsa_indexer_dtype: String,
    /// Orthogonal Qwen4 MoE Prefill accumulator policy (`auto` | `fp32` | `fp16_prescaled`).
    #[serde(default = "default_moe_prefill_accum")]
    pub moe_prefill_accum: String,
    #[serde(default = "default_int8_sqnr_min_db")]
    pub int8_sqnr_min_db: f64,
    #[serde(default = "default_prefill_chunk_mode")]
    pub prefill_chunk_mode: String,
    pub max_num_batched_tokens: Option<u32>,
    #[serde(default = "default_long_prefill_threshold")]
    pub long_prefill_token_threshold: u32,
    #[serde(default = "default_auto_str")]
    pub prefill_ws_mb: String,
    #[serde(default = "default_auto_str", deserialize_with = "deserialize_bool_or_string")]
    pub dual_fp16_cache: String,
    #[serde(default = "default_auto_str", deserialize_with = "deserialize_bool_or_string")]
    pub fp8_half_ring: String,
    pub disable_cuda_graph: bool,

    // Tier 3: Collectives, Server & Power
    #[serde(default = "default_auto_str")]
    pub p2p_dma_mode: String,
    #[serde(default = "default_auto_str")]
    pub prefill_ar_route: String,
    #[serde(default = "default_auto_str", deserialize_with = "deserialize_bool_or_string")]
    pub prefill_hc_sp: String,
    #[serde(default = "default_request_timeout_secs")]
    pub request_timeout_secs: u64,
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: u64,
    #[serde(default = "default_worker_spin_us")]
    pub worker_spin_us: u64,
    #[serde(default = "default_power_mode")]
    pub power_mode: String,
    #[serde(default = "default_pstate_idle_secs")]
    pub pstate_idle_secs: u32,

    // Tier 3: Expert Passthrough (strictly validated)
    pub extra_args: Vec<String>,
    pub extra_env: BTreeMap<String, String>,

    // v0.2.2-beta2 promoted C-701 parametric fields (additive & backward-compatible)
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default = "default_auto_str", deserialize_with = "deserialize_bool_or_string")]
    pub skinny_moe_nvfp4: String,
    #[serde(default = "default_auto_str", deserialize_with = "deserialize_bool_or_string")]
    pub prefill_pingpong: String,
    #[serde(default)]
    pub pool3_max_slots: Option<u32>,
    #[serde(default)]
    pub pool3_host_spill_slots: Option<usize>,
    #[serde(default = "default_true")]
    pub enable_premix_l2: bool,
    #[serde(default)]
    pub l2_state_max_slots: Option<usize>,
    #[serde(default)]
    pub cuda_graph_capture_sizes: String,
    #[serde(default)]
    pub idle_coalesce_ms: Option<u64>,
    #[serde(default)]
    pub qsa_bq2_min_vis: Option<u32>,
    #[serde(default = "default_auto_str", deserialize_with = "deserialize_bool_or_string")]
    pub moe_nvfp4_2cta: String,
    #[serde(default)]
    pub moe_top_k: Option<usize>,
    #[serde(default)]
    pub pix_group_size: Option<u32>,
    #[serde(default = "default_auto_str", deserialize_with = "deserialize_bool_or_string")]
    pub packed_prefill_enabled: String,
    #[serde(default = "default_packed_prefill_wait_ms")]
    pub packed_prefill_wait_ms: u64,
    #[serde(default = "default_packed_prefill_min_decode")]
    pub packed_prefill_min_decode: usize,
    #[serde(default = "default_packed_prefill_max_batch")]
    pub packed_prefill_max_batch: usize,
    #[serde(default = "default_packed_prefill_max_tokens")]
    pub packed_prefill_max_tokens: usize,
    #[serde(default = "default_packed_prefill_min_len")]
    pub packed_prefill_min_len: usize,
    #[serde(default = "default_dp_imbalance")]
    pub dp_max_queued_token_imbalance: Option<u64>,
    #[serde(default)]
    pub image_allowed_hosts: String,
    #[serde(default)]
    pub toolcall_parser: String,
    #[serde(default = "default_true")]
    pub toolcall_forward_unknown: bool,
    #[serde(default = "default_true")]
    pub toolcall_compat_mode: bool,
    #[serde(default)]
    pub aot_lib_path: String,
    #[serde(default)]
    pub humming_lib_path: String,
    #[serde(default)]
    pub profile_layers: bool,
}

impl Default for RtConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            served_model_name: String::new(),
            arch: default_arch(),
            quant: default_quant(),
            tp: default_tp(),
            dp: default_dp(),
            ep: default_ep(),
            dcp: default_dcp(),
            cuda_visible_devices: String::new(),
            max_model_len: default_max_model_len(),
            max_num_seqs: default_max_num_seqs(),
            gpu_memory_utilization: default_gpu_util(),
            spec_method: default_spec_method(),
            draft_model: String::new(),
            num_speculative_tokens: default_num_spec_tokens(),
            spec_adaptive: true,
            kv_cache_dtype: default_kv_dtype(),
            prefix_caching: true,
            muse_radix_slots: DEFAULT_MUSE_RADIX_SLOTS,
            kv_cpu_offload_gb: DEFAULT_CPU_KV_OFFLOAD_GB,
            kv_offload_mode: None,
            dp_kv_p2p: None,
            ssd_cache_enabled: Some(false),
            ssd_cache_dir: String::new(),
            ssd_cache_max_gb: DEFAULT_SSD_CACHE_MAX_GB,
            ssd_cache_interval_tokens: DEFAULT_SSD_CACHE_INTERVAL_TOKENS,
            vision_mode: default_vision_mode(),
            max_images_per_prompt: default_max_images(),
            max_videos_per_prompt: default_max_videos(),
            video_fps: default_video_fps(),
            video_max_frames: default_video_max_frames(),
            image_embed_cache_mb: DEFAULT_IMAGE_EMBED_CACHE_MB,
            image_decode_concurrency: DEFAULT_IMAGE_DECODE_CONCURRENCY,
            pack_cache_mode: default_pack_cache_mode(),
            pack_cache_dir: default_pack_cache_dir(),
            pack_cache_max_gb: DEFAULT_PACK_CACHE_MAX_GB,
            pack_read_threads: DEFAULT_PACK_READ_THREADS,
            pack_async_commit: true,
            load_prefetch_budget_gb: DEFAULT_LOAD_PREFETCH_BUDGET_GB,
            ple_ram_mode: default_ple_ram_mode(),
            host_malloc_trim_secs: 0,
            precision_mode: String::new(),
            dense_quant: default_dense_quant(),
            lm_head_quant: default_lm_head_quant(),
            prefill_ar_dtype: DEFAULT_PREFILL_AR_DTYPE.to_string(),
            qsa_indexer_dtype: DEFAULT_QSA_INDEXER_DTYPE.to_string(),
            moe_prefill_accum: default_moe_prefill_accum(),
            int8_sqnr_min_db: DEFAULT_INT8_SQNR_MIN_DB,
            prefill_chunk_mode: default_prefill_chunk_mode(),
            max_num_batched_tokens: None,
            long_prefill_token_threshold: default_long_prefill_threshold(),
            prefill_ws_mb: default_auto_str(),
            dual_fp16_cache: default_auto_str(),
            fp8_half_ring: default_auto_str(),
            disable_cuda_graph: false,
            p2p_dma_mode: default_auto_str(),
            prefill_ar_route: default_auto_str(),
            prefill_hc_sp: default_auto_str(),
            request_timeout_secs: DEFAULT_REQUEST_TIMEOUT_SECS,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            worker_spin_us: DEFAULT_WORKER_SPIN_US,
            power_mode: default_power_mode(),
            pstate_idle_secs: default_pstate_idle_secs(),
            extra_args: Vec::new(),
            extra_env: BTreeMap::new(),
            preset: None,
            skinny_moe_nvfp4: default_auto_str(),
            prefill_pingpong: default_auto_str(),
            pool3_max_slots: None,
            pool3_host_spill_slots: None,
            enable_premix_l2: DEFAULT_ENABLE_PREMIX_L2,
            l2_state_max_slots: None,
            cuda_graph_capture_sizes: String::new(),
            idle_coalesce_ms: None,
            qsa_bq2_min_vis: None,
            moe_nvfp4_2cta: default_auto_str(),
            moe_top_k: None,
            pix_group_size: None,
            packed_prefill_enabled: default_auto_str(),
            packed_prefill_wait_ms: DEFAULT_PACKED_PREFILL_WAIT_MS,
            packed_prefill_min_decode: DEFAULT_PACKED_PREFILL_MIN_DECODE,
            packed_prefill_max_batch: DEFAULT_PACKED_PREFILL_MAX_BATCH,
            packed_prefill_max_tokens: DEFAULT_PACKED_PREFILL_MAX_TOKENS,
            packed_prefill_min_len: DEFAULT_PACKED_PREFILL_MIN_LEN,
            dp_max_queued_token_imbalance: Some(DEFAULT_DP_MAX_QUEUED_TOKEN_IMBALANCE),
            image_allowed_hosts: String::new(),
            toolcall_parser: String::new(),
            toolcall_forward_unknown: DEFAULT_TOOLCALL_FORWARD_UNKNOWN,
            toolcall_compat_mode: DEFAULT_TOOLCALL_COMPAT_MODE,
            aot_lib_path: String::new(),
            humming_lib_path: String::new(),
            profile_layers: false,
        }
    }
}

impl RtConfig {
    /// Whether L3 SSD prefix caching is enabled.
    /// Legacy profiles persisted without `ssd_cache_enabled` fall back to `!ssd_cache_dir.trim().is_empty()`.
    pub fn is_ssd_cache_enabled(&self) -> bool {
        self.ssd_cache_enabled
            .unwrap_or_else(|| !self.ssd_cache_dir.trim().is_empty())
    }

    /// Resolve canonical Tier-2 Host KV offload mode while keeping legacy `kv_cpu_offload_gb: f64`
    /// SQLite profiles 100% lossless (`None` + `> 0.0` => `ManualGib`, `None` + `0.0` => `Off`).
    pub fn effective_kv_offload_mode(&self) -> KvOffloadMode {
        KvOffloadMode::from_legacy_gb(self.kv_cpu_offload_gb, self.kv_offload_mode.as_deref())
    }

    /// Resolve canonical Phase-3 cross-DP KV P2P mode (`auto | off | on`; defaults to `auto`).
    pub fn effective_dp_kv_p2p(&self) -> DpKvP2pMode {
        self.dp_kv_p2p
            .as_deref()
            .and_then(|s| DpKvP2pMode::parse_str(s).ok())
            .unwrap_or_default()
    }
}

/// Persisted Profile record stored in SQLite and returned by `/console-api/profiles`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProfileRecord {
    pub id: String,
    pub name: String,
    pub is_builtin: bool,
    pub is_personal: bool,
    pub owner_id: Option<String>,
    pub model_family: String,
    pub format: String,
    pub engine_runtime: String,
    pub rt_config: RtConfig,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MediaLimits {
    pub max_images: u32,
    pub max_videos: u32,
    pub video_fps: f64,
    pub video_max_frames: u32,
    pub allow_image: bool,
    pub allow_video: bool,
    pub allow_audio: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LaunchPlan {
    pub bin: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub display_command: Vec<String>,
    pub served_model_name: String,
    pub arch: String,
    pub parser: String,
    pub media_limits: MediaLimits,
    pub config_fingerprint: String,
}

/// Lossless-AR guard rejecting any lossy INT8/FP8/compressed all-reduce env var.
pub fn is_forbidden_ar_env_key(key: &str) -> bool {
    let upper = key.trim().to_ascii_uppercase();
    if upper.is_empty() {
        return false;
    }
    let has_lossy = upper.contains("INT8") || upper.contains("FP8") || upper.contains("COMPRESS");
    if !has_lossy {
        return false;
    }
    let norm: String = upper
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    upper.contains("_AR")
        || upper.ends_with("AR")
        || upper.contains("ALL_REDUCE")
        || upper.contains("ALL-REDUCE")
        || norm.contains("ALLREDUCE")
        || norm.contains("ARINT8")
        || norm.contains("ARFP8")
        || norm.contains("ARCOMPRESS")
}

pub fn normalize_arch(raw: &str) -> AppResult<String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "qwen4" | "qwen4_exp" | "qwen4_moe_35b_a3b" | "qwen4-35b-a3b" => Ok("qwen4".to_string()),
        "qwen38" | "qwen3_5" | "qwen3_8" | "qwen38_dense_27b" | "qwen3.8" | "qwen38-27b" => {
            Ok("qwen38".to_string())
        }
        "muse" | "muse_glimmer" | "muse-glimmer" | "muse_glimmer_1_5_30b" => {
            Ok("muse_glimmer".to_string())
        }
        other => Err(AppError::BadRequest(format!(
            "不支持的模型架构: {other}（仅支持 qwen4、qwen38、muse_glimmer）"
        ))),
    }
}

pub fn arch_to_model_arch(arch: &str) -> ModelArch {
    parse_model_family(arch)
}

pub fn quant_to_scheme(quant: &str) -> QuantScheme {
    if quant.trim().eq_ignore_ascii_case("fp8") {
        QuantScheme::Fp8
    } else {
        QuantScheme::Nvfp4Mixed
    }
}

pub fn arch_to_model_family(arch: &str) -> &'static str {
    match arch {
        "qwen38" => "qwen3_5",
        "muse_glimmer" => "muse_glimmer",
        _ => "qwen4_exp",
    }
}

pub fn vram_tier_from_mib(per_gpu_mib: Option<u64>) -> &'static str {
    match per_gpu_mib {
        Some(m) if m <= 12_288 => "11g",
        Some(m) if m > 19_456 => "24g",
        _ => "16g",
    }
}

pub fn read_host_ram_gib() -> (f64, Option<f64>) {
    let total_gib = sm75_core::hw::detect_host_ram_gib();
    let avail_gib = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|raw| {
            raw.lines().find_map(|line| {
                line.strip_prefix("MemAvailable:")
                    .and_then(|rest| rest.split_whitespace().next())
                    .and_then(|v| v.parse::<u64>().ok())
            })
        })
        .map(|akb| ((akb as f64) / (1024.0 * 1024.0)).min(total_gib));
    (total_gib, avail_gib)
}

pub fn hardware_profile_from_summary(
    gpu_count: u32,
    per_gpu_mib: Option<u64>,
    switch_full_mesh: bool,
    host_ram_gib: Option<f64>,
) -> HardwareTopologyProfile {
    let gpus = gpu_count.max(1);
    let vram_gib = per_gpu_mib
        .filter(|&m| m > 0)
        .map(|m| (m as f64) / 1024.0)
        .unwrap_or(16.0);
    let num_sms = if vram_gib >= 20.0 {
        72
    } else if vram_gib <= 12.0 {
        68
    } else {
        56
    };
    let ram_gib = host_ram_gib
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| read_host_ram_gib().0);
    let mut hw =
        HardwareTopologyProfile::for_synthetic(gpus, vram_gib, num_sms, switch_full_mesh, ram_gib);
    hw.cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(16);
    hw
}

pub fn recommended_max_images_per_prompt(
    arch: &str,
    tp: u32,
    vram_tier: &str,
    seqs: u32,
) -> u32 {
    let is_muse = arch == "muse_glimmer";
    let bucket = floor_pow2_gpus(tp);
    let low_seq = seqs <= 2;

    match vram_tier {
        "11g" => {
            if is_muse {
                match bucket {
                    1 => 4,
                    2 => 8,
                    4 => 16,
                    _ => 32,
                }
            } else {
                match bucket {
                    1 => 8,
                    2 => 16,
                    4 => 32,
                    _ => 48,
                }
            }
        }
        "24g" => {
            if is_muse {
                match bucket {
                    1 => 16,
                    2 => 32,
                    4 => 64,
                    _ => 96,
                }
            } else {
                match bucket {
                    1 => 32,
                    2 => 48,
                    4 => 64,
                    _ => 128,
                }
            }
        }
        _ => {
            if is_muse {
                match bucket {
                    1 => 8,
                    2 => 16,
                    4 => if low_seq { 32 } else { 16 },
                    _ => 64,
                }
            } else {
                match bucket {
                    1 => 16,
                    2 => 32,
                    4 => if low_seq { 64 } else { 32 },
                    _ => 64,
                }
            }
        }
    }
}

pub fn recommended_video_config(arch: &str, tp: u32, vram_tier: &str, seqs: u32) -> (u32, f64, u32) {
    if arch == "muse_glimmer" {
        return (0, 2.0, 16);
    }
    let bucket = floor_pow2_gpus(tp);
    let low_seq = seqs <= 2;
    match vram_tier {
        "11g" => match bucket {
            1 => (1, 2.0, 8),
            2 => (1, 2.0, 16),
            4 => (2, 2.0, 24),
            _ => (2, 2.0, 32),
        },
        "24g" => match bucket {
            1 | 2 => (2, 2.0, 32),
            _ => (4, 2.0, 64),
        },
        _ => match bucket {
            1 => (1, 2.0, 16),
            2 => (2, 2.0, 24),
            4 => (2, 2.0, if low_seq { 32 } else { 16 }),
            _ => (4, 2.0, 64),
        },
    }
}

/// Hardware-aware recommendation delegating directly to `sm75_core::tuning::recommended_for_hardware`:
/// - 8-GPU `multi` recommends `DP=2 × TP=4`
/// - Non-power-of-2 hosts (3/5/6/7 GPUs) safely `floor_pow2` instead of illegal `TP=4`
/// - Respects 11G / 16G / 24G VRAM tiers and Muse-Glimmer SWA-2048 lock.
pub fn recommended_rt_config(
    arch: &str,
    scene: &str,
    gpu_count: u32,
    per_gpu_mib: Option<u64>,
) -> RtConfig {
    let arch_norm = normalize_arch(arch).unwrap_or_else(|_| "qwen4".to_string());
    let multi = scene == "multi";
    let tier = vram_tier_from_mib(per_gpu_mib);
    let hw = hardware_profile_from_summary(gpu_count.max(1), per_gpu_mib, false, Some(64.0));
    let tuning = recommended_for_hardware(&hw, &arch_norm, multi);
    rt_config_from_tuning(&tuning, scene, gpu_count.max(1), per_gpu_mib, tier)
}

fn rt_config_from_tuning(
    t: &RtTuningConfig,
    scene: &str,
    gpu_count: u32,
    per_gpu_mib: Option<u64>,
    tier: &str,
) -> RtConfig {
    let arch = normalize_arch(&t.arch).unwrap_or_else(|_| "qwen4".to_string());
    let multi = scene == "multi";
    let tp = t.tp.unwrap_or_else(|| floor_pow2_gpus(gpu_count));
    let dp = t.dp.unwrap_or(1);
    let ep = t
        .ep
        .unwrap_or_else(|| if arch == "qwen4" { tp.min(4) } else { 1 });
    let dcp = t.dcp.unwrap_or_else(|| match arch.as_str() {
        "qwen4" => match tp {
            8 => 4,
            4 => 2,
            _ => 1,
        },
        "qwen38" => if tp >= 8 { 4 } else { 1 },
        _ => 1,
    });

    let seqs = if multi {
        if arch == "qwen38" {
            2
        } else {
            t.max_num_seqs.clamp(2, 8)
        }
    } else if scene == "long" {
        1
    } else {
        t.max_num_seqs.clamp(1, 64)
    };
    let quant = if arch == "muse_glimmer" || !multi {
        "nvfp4"
    } else {
        "fp8"
    };

    let cvd = t.cuda_visible_devices.clone().unwrap_or_else(|| {
        let ws = (tp * dp).max(1);
        (0..ws)
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",")
    });

    let max_images = recommended_max_images_per_prompt(&arch, tp, tier, seqs);
    let (max_videos, video_fps, video_max_frames) =
        recommended_video_config(&arch, tp, tier, seqs);

    let (default_model, default_served, default_max_len, chunk_mode, max_batched) =
        match arch.as_str() {
            "muse_glimmer" => (
                "/data/models/Muse-Glimmer-1.5-30B-NVFP4".to_string(),
                "Muse-Glimmer-1.5-30B-NVFP4".to_string(),
                if multi { 131_072 } else { 262_144 },
                "locked_2048".to_string(),
                Some(2048),
            ),
            "qwen38" => (
                format!("/data/models/Qwen3.8-27B-{}", quant.to_ascii_uppercase()),
                format!("Qwen3.8-27B-{}", quant.to_ascii_uppercase()),
                t.max_model_len,
                match t.prefill_chunk_12k {
                    AutoBool::On => "12288".to_string(),
                    AutoBool::Off => "5120".to_string(),
                    AutoBool::Auto => "auto".to_string(),
                },
                t.max_num_batched_tokens,
            ),
            _ => (
                format!("/data/models/Qwen4-35B-A3B-{}", quant.to_ascii_uppercase()),
                format!("Qwen4-35B-A3B-{}", quant.to_ascii_uppercase()),
                t.max_model_len,
                match t.prefill_chunk_12k {
                    AutoBool::On => "12288".to_string(),
                    AutoBool::Off => "5120".to_string(),
                    AutoBool::Auto => "auto".to_string(),
                },
                t.max_num_batched_tokens,
            ),
        };

    let per_gpu_vram_bytes = per_gpu_mib
        .filter(|&m| m > 0)
        .unwrap_or(16_384)
        .saturating_mul(MIB_U64);
    let mut t_eff = t.clone();
    // Delegate hardware-aware precision recommendation directly to `sm75_core::tuning::recommended_precision_mode`.
    let model_arch = arch_to_model_arch(&arch);
    let quant_scheme = quant_to_scheme(quant);
    let rec_pm = recommended_precision_mode(model_arch, quant_scheme, tp, per_gpu_vram_bytes);
    let rec_bundle = expand_precision_mode_for_arch(
        model_arch,
        quant_scheme,
        rec_pm,
        t_eff.dense_quant,
        t_eff.lm_head_quant,
        t_eff.prefill_ar_dtype,
        t_eff.qsa_indexer_dtype,
        t_eff.moe_prefill_accum,
    );
    t_eff.precision_mode = rec_pm;
    t_eff.dense_quant = rec_bundle.dense_quant;
    t_eff.lm_head_quant = rec_bundle.lm_head_quant;
    t_eff.prefill_ar_dtype = rec_bundle.prefill_ar_dtype;
    t_eff.qsa_indexer_dtype = rec_bundle.qsa_indexer_dtype;
    t_eff.moe_prefill_accum = if model_arch == ModelArch::Qwen4Moe35BA3B {
        MoePrefillAccumMode::Auto
    } else {
        MoePrefillAccumMode::Fp32
    };

    let hw = hardware_profile_from_summary(gpu_count.max(1), per_gpu_mib, false, Some(64.0));
    let eff = EffectiveRuntimeConfig::resolve_with_debug_overrides(
        &t_eff,
        &hw,
        arch_to_model_arch(&arch),
        quant_to_scheme(quant),
        Vec::new(),
    );
    let cpu_kv_gb = round_clean_f64(
        t.kv_cpu_offload_gb
            .map(f64::from)
            .unwrap_or_else(|| {
                if tier == "16g" && dp == 1 {
                    DEFAULT_CPU_KV_OFFLOAD_GB
                } else {
                    f64::from(eff.kv_cpu_offload_gb)
                }
            }),
        2,
    );

    RtConfig {
        model_path: if t.model_path.is_empty() {
            default_model
        } else {
            t.model_path.clone()
        },
        served_model_name: if t.served_model_name.is_empty() {
            default_served
        } else {
            t.served_model_name.clone()
        },
        arch,
        quant: quant.to_string(),
        tp,
        dp,
        ep,
        dcp,
        cuda_visible_devices: cvd,
        max_model_len: default_max_len,
        max_num_seqs: seqs,
        gpu_memory_utilization: round_clean_f64(f64::from(t.gpu_memory_utilization), 4)
            .clamp(0.50, 0.96),
        spec_method: t.spec_method.clone(),
        draft_model: t.draft_model.clone().unwrap_or_default(),
        num_speculative_tokens: t.num_speculative_tokens.unwrap_or(7),
        spec_adaptive: t.spec_adaptive,
        kv_cache_dtype: match t.kv_cache_dtype {
            KvCacheDType::Fp16 => "fp16",
            KvCacheDType::Fp8 => "fp8",
            KvCacheDType::Nvfp4 => "nvfp4",
        }
        .to_string(),
        prefix_caching: t.enable_prefix_caching,
        muse_radix_slots: t.muse_radix_slots,
        kv_cpu_offload_gb: cpu_kv_gb,
        kv_offload_mode: None,
        dp_kv_p2p: None,
        ssd_cache_enabled: Some(
            t.ssd_cache_dir
                .as_deref()
                .map(str::trim)
                .is_some_and(|s| !s.is_empty()),
        ),
        ssd_cache_dir: t.ssd_cache_dir.clone().unwrap_or_default(),
        ssd_cache_max_gb: t.ssd_cache_max_gb,
        ssd_cache_interval_tokens: t.ssd_cache_interval_tokens,
        vision_mode: t.vision_mode.as_str().to_string(),
        max_images_per_prompt: max_images,
        max_videos_per_prompt: max_videos,
        video_fps: round_clean_f64(video_fps, 2),
        video_max_frames,
        image_embed_cache_mb: t.image_embed_cache_mb as u32,
        image_decode_concurrency: t.image_decode_concurrency as u32,
        pack_cache_mode: t.pack_cache_mode.as_str().to_string(),
        pack_cache_dir: t
            .pack_cache_dir
            .clone()
            .unwrap_or_else(|| DEFAULT_PACK_CACHE_DIR.to_string()),
        pack_cache_max_gb: t.pack_cache_max_gb,
        pack_read_threads: t
            .pack_read_threads
            .map(|v| v as u32)
            .unwrap_or(DEFAULT_PACK_READ_THREADS),
        pack_async_commit: t.pack_async_commit,
        load_prefetch_budget_gb: (t.load_prefetch_budget_gb.round() as u32).clamp(1, 64),
        ple_ram_mode: t.ple_ram_mode.as_str().to_string(),
        host_malloc_trim_secs: t.host_malloc_trim_secs as u32,
        precision_mode: t_eff.precision_mode.as_str().to_string(),
        dense_quant: t_eff.dense_quant.as_str().to_string(),
        lm_head_quant: t_eff.lm_head_quant.as_str().to_string(),
        prefill_ar_dtype: t_eff.prefill_ar_dtype.as_str().to_string(),
        qsa_indexer_dtype: t_eff.qsa_indexer_dtype.as_str().to_string(),
        moe_prefill_accum: t_eff.moe_prefill_accum.as_str().to_string(),
        int8_sqnr_min_db: round_clean_f64(f64::from(t.int8_sqnr_min_db), 2),
        prefill_chunk_mode: chunk_mode,
        max_num_batched_tokens: max_batched,
        long_prefill_token_threshold: if seqs <= 1 {
            0
        } else {
            t.long_prefill_token_threshold
        },
        prefill_ws_mb: t.prefill_ws_mb.to_cli_string(),
        dual_fp16_cache: t.dual_fp16_cache.as_str().to_string(),
        fp8_half_ring: t.fp8_half_ring.as_str().to_string(),
        disable_cuda_graph: t.disable_cuda_graph,
        p2p_dma_mode: t.p2p_dma_mode.as_str().to_string(),
        prefill_ar_route: t.prefill_ar_route.as_str().to_string(),
        prefill_hc_sp: t.prefill_hc_sp.as_str().to_string(),
        request_timeout_secs: t.request_timeout_secs,
        max_body_bytes: t.max_body_bytes as u64,
        worker_spin_us: t.worker_spin_us,
        power_mode: "pstate".to_string(),
        pstate_idle_secs: DEFAULT_PSTATE_IDLE_SECS,
        extra_args: Vec::new(),
        extra_env: BTreeMap::new(),
        preset: t.preset.clone(),
        skinny_moe_nvfp4: t.skinny_moe_nvfp4.as_str().to_string(),
        prefill_pingpong: t.prefill_pingpong.as_str().to_string(),
        pool3_max_slots: t.pool3_max_slots,
        pool3_host_spill_slots: t.pool3_host_spill_slots,
        enable_premix_l2: t.enable_premix_l2,
        l2_state_max_slots: t.l2_state_max_slots,
        cuda_graph_capture_sizes: t
            .cuda_graph_capture_sizes
            .as_ref()
            .map(|v| {
                v.iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            })
            .unwrap_or_default(),
        idle_coalesce_ms: if seqs <= 1 { Some(0) } else { t.idle_coalesce_ms },
        qsa_bq2_min_vis: match t.qsa_bq2_min_vis {
            AutoU32::Auto => None,
            AutoU32::Explicit(v) => Some(v),
        },
        moe_nvfp4_2cta: t.moe_nvfp4_2cta.as_str().to_string(),
        moe_top_k: t.moe_top_k,
        pix_group_size: t.pix_group_size,
        packed_prefill_enabled: if t.packed_prefill_wait_ms == 0 {
            "off".to_string()
        } else {
            "auto".to_string()
        },
        packed_prefill_wait_ms: t.packed_prefill_wait_ms,
        packed_prefill_min_decode: t.packed_prefill_min_decode,
        packed_prefill_max_batch: t.packed_prefill_max_batch,
        packed_prefill_max_tokens: t.packed_prefill_max_tokens,
        packed_prefill_min_len: t.packed_prefill_min_len,
        dp_max_queued_token_imbalance: t.dp_max_queued_token_imbalance,
        image_allowed_hosts: t.image_allowed_hosts.clone().unwrap_or_default(),
        toolcall_parser: String::new(),
        toolcall_forward_unknown: t.toolcall_forward_unknown,
        toolcall_compat_mode: t.toolcall_compat_mode,
        aot_lib_path: t.aot_lib_path.clone().unwrap_or_default(),
        humming_lib_path: t.humming_lib_path.clone().unwrap_or_default(),
        profile_layers: t.profile_layers,
    }
}

/// Convert validated `RtConfig` into the canonical `sm75_core::tuning::RtTuningConfig`.
pub fn rt_config_to_tuning_config(cfg: &RtConfig, port: u16) -> AppResult<RtTuningConfig> {
    let clean = normalize_and_validate_rt_config(cfg, None)?;

    let kv_cache_dtype = match clean.kv_cache_dtype.as_str() {
        "fp16" => KvCacheDType::Fp16,
        "nvfp4" => KvCacheDType::Nvfp4,
        _ => KvCacheDType::Fp8,
    };
    let model_arch = arch_to_model_arch(&clean.arch);
    let quant_scheme = quant_to_scheme(&clean.quant);
    let dense_quant = match clean.dense_quant.as_str() {
        "int8-group128" | "int8" => DenseQuantMode::Int8Group128,
        "w8a16" => DenseQuantMode::W8A16,
        _ => DenseQuantMode::Fp16,
    };
    let lm_head_quant = match clean.lm_head_quant.as_str() {
        "w8a16" => LmHeadQuantMode::W8A16,
        "int8-group128" | "int8" => LmHeadQuantMode::Int8Group128,
        _ => LmHeadQuantMode::Fp16,
    };
    let prefill_ar_dtype =
        PrefillArDType::parse_str(&clean.prefill_ar_dtype).unwrap_or(PrefillArDType::Fp16);
    let qsa_indexer_dtype =
        QsaIndexerDType::parse_str(&clean.qsa_indexer_dtype).unwrap_or(QsaIndexerDType::Fp16);
    let moe_prefill_accum =
        MoePrefillAccumMode::parse_str(&clean.moe_prefill_accum).unwrap_or(MoePrefillAccumMode::Auto);
    let precision_mode = if clean.precision_mode.trim().is_empty() {
        infer_precision_mode_for_arch(
            model_arch,
            quant_scheme,
            dense_quant,
            lm_head_quant,
            prefill_ar_dtype,
            qsa_indexer_dtype,
            moe_prefill_accum,
        )
    } else {
        PrecisionMode::parse_str(&clean.precision_mode).unwrap_or_else(|_| {
            infer_precision_mode_for_arch(
                model_arch,
                quant_scheme,
                dense_quant,
                lm_head_quant,
                prefill_ar_dtype,
                qsa_indexer_dtype,
                moe_prefill_accum,
            )
        })
    };
    let vision_mode = VisionMode::parse_str(&clean.vision_mode)
        .map_err(|e| AppError::BadRequest(e.to_string()))?;
    let pack_cache_mode = PackCacheMode::parse_str(&clean.pack_cache_mode)
        .map_err(|e| AppError::BadRequest(e.to_string()))?;
    let ple_ram_mode = PleRamMode::parse_str(&clean.ple_ram_mode)
        .map_err(|e| AppError::BadRequest(e.to_string()))?;
    let prefill_ws_mb = AutoUsize::parse_str(&clean.prefill_ws_mb)
        .map_err(|e| AppError::BadRequest(e.to_string()))?;
    let dual_fp16_cache = AutoBool::parse_str(&clean.dual_fp16_cache)
        .map_err(|e| AppError::BadRequest(e.to_string()))?;
    let fp8_half_ring = AutoBool::parse_str(&clean.fp8_half_ring)
        .map_err(|e| AppError::BadRequest(e.to_string()))?;
    let prefill_pingpong = AutoBool::parse_str(&clean.prefill_pingpong)
        .map_err(|e| AppError::BadRequest(e.to_string()))?;
    let skinny_moe_nvfp4 = AutoBool::parse_str(&clean.skinny_moe_nvfp4)
        .map_err(|e| AppError::BadRequest(e.to_string()))?;
    let moe_nvfp4_2cta = AutoBool::parse_str(&clean.moe_nvfp4_2cta)
        .map_err(|e| AppError::BadRequest(e.to_string()))?;
    let p2p_dma_mode = P2pDmaModePolicy::parse_str(&clean.p2p_dma_mode)
        .map_err(|e| AppError::BadRequest(e.to_string()))?;
    let prefill_ar_route = PrefillArRouteMode::parse_str(&clean.prefill_ar_route)
        .map_err(|e| AppError::BadRequest(e.to_string()))?;
    let prefill_hc_sp = AutoBool::parse_str(&clean.prefill_hc_sp)
        .map_err(|e| AppError::BadRequest(e.to_string()))?;
    let prefill_chunk_12k = match clean.prefill_chunk_mode.as_str() {
        "12288" => AutoBool::On,
        "5120" | "locked_2048" => AutoBool::Off,
        _ => AutoBool::Auto,
    };

    let cuda_graph_capture_sizes = if clean.cuda_graph_capture_sizes.trim().is_empty() {
        None
    } else {
        let mut sizes = Vec::new();
        for tok in clean.cuda_graph_capture_sizes.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            let n = t.parse::<usize>().map_err(|_| {
                AppError::BadRequest(format!(
                    "cuda_graph_capture_sizes 包含无效整数: {t}"
                ))
            })?;
            if !(1..=64).contains(&n) {
                return Err(AppError::BadRequest(
                    "cuda_graph_capture_sizes 每个批大小须在 1..=64 之间".to_string(),
                ));
            }
            sizes.push(n);
        }
        if sizes.is_empty() { None } else { Some(sizes) }
    };

    let packed_wait_ms = match AutoBool::parse_str(&clean.packed_prefill_enabled)
        .unwrap_or(AutoBool::Auto)
    {
        AutoBool::Off => 0,
        AutoBool::On => clean.packed_prefill_wait_ms.max(1),
        AutoBool::Auto => clean.packed_prefill_wait_ms,
    };

    let preset_opt = clean
        .preset
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && NamedPreset::from_str(s).is_ok())
        .map(|s| NamedPreset::from_str(s).unwrap().as_str().to_string());

    Ok(RtTuningConfig {
        model_path: clean.model_path.clone(),
        served_model_name: clean.served_model_name.clone(),
        arch: clean.arch.clone(),
        quant: clean.quant.clone(),
        preset: preset_opt,
        tp: Some(clean.tp),
        dp: Some(clean.dp),
        ep: Some(clean.ep),
        dcp: Some(clean.dcp),
        cuda_visible_devices: if clean.cuda_visible_devices.trim().is_empty() {
            None
        } else {
            Some(clean.cuda_visible_devices.trim().to_string())
        },
        max_model_len: clean.max_model_len,
        max_num_seqs: clean.max_num_seqs,
        gpu_memory_utilization: clean.gpu_memory_utilization as f32,
        spec_method: clean.spec_method.clone(),
        draft_model: if clean.draft_model.trim().is_empty() {
            None
        } else {
            Some(clean.draft_model.trim().to_string())
        },
        num_speculative_tokens: if clean.spec_method == "off" {
            None
        } else {
            Some(clean.num_speculative_tokens)
        },
        spec_adaptive: clean.spec_adaptive,
        kv_cache_dtype,
        enable_prefix_caching: clean.prefix_caching,
        muse_radix_slots: clean.muse_radix_slots,
        kv_cpu_offload_gb: match clean.effective_kv_offload_mode() {
            KvOffloadMode::Auto => None,
            KvOffloadMode::Off => Some(0.0),
            KvOffloadMode::ManualGib(gb) => Some(gb as f32),
        },
        ssd_cache_dir: if clean.is_ssd_cache_enabled() && !clean.ssd_cache_dir.trim().is_empty() {
            Some(clean.ssd_cache_dir.trim().to_string())
        } else {
            None
        },
        ssd_cache_max_gb: clean.ssd_cache_max_gb,
        ssd_cache_interval_tokens: clean.ssd_cache_interval_tokens,
        pool3_max_slots: clean.pool3_max_slots,
        pool3_host_spill_slots: clean.pool3_host_spill_slots,
        enable_premix_l2: clean.enable_premix_l2,
        l2_state_max_slots: clean.l2_state_max_slots,
        vision_mode,
        max_images_per_prompt: clean.max_images_per_prompt,
        max_videos_per_prompt: if clean.vision_mode == "off" {
            0
        } else {
            clean.max_videos_per_prompt
        },
        video_fps: clean.video_fps as f32,
        video_max_frames: clean.video_max_frames,
        max_audios_per_prompt: 0,
        image_embed_cache_mb: clean.image_embed_cache_mb as usize,
        image_decode_concurrency: clean.image_decode_concurrency as usize,
        image_allowed_hosts: if clean.image_allowed_hosts.trim().is_empty() {
            None
        } else {
            Some(clean.image_allowed_hosts.trim().to_string())
        },
        pack_cache_mode,
        pack_cache_dir: if clean.pack_cache_dir.trim().is_empty() {
            None
        } else {
            Some(clean.pack_cache_dir.trim().to_string())
        },
        pack_cache_max_gb: clean.pack_cache_max_gb,
        pack_read_threads: Some(clean.pack_read_threads as usize),
        pack_async_commit: clean.pack_async_commit,
        load_prefetch_budget_gb: clean.load_prefetch_budget_gb as f32,
        ple_ram_mode,
        host_malloc_trim_secs: u64::from(clean.host_malloc_trim_secs),
        aot_lib_path: if clean.aot_lib_path.trim().is_empty() {
            None
        } else {
            Some(clean.aot_lib_path.trim().to_string())
        },
        humming_lib_path: if clean.humming_lib_path.trim().is_empty() {
            None
        } else {
            Some(clean.humming_lib_path.trim().to_string())
        },
        precision_mode,
        dense_quant,
        lm_head_quant,
        prefill_ar_dtype,
        qsa_indexer_dtype,
        moe_prefill_accum,
        int8_sqnr_min_db: clean.int8_sqnr_min_db as f32,
        prefill_chunk_12k,
        max_num_batched_tokens: clean.max_num_batched_tokens,
        long_prefill_token_threshold: clean.long_prefill_token_threshold,
        prefill_ws_mb,
        dual_fp16_cache,
        fp8_half_ring,
        prefill_pingpong,
        skinny_moe_nvfp4,
        qsa_bq2_min_vis: match clean.qsa_bq2_min_vis {
            None => AutoU32::Auto,
            Some(v) => AutoU32::Explicit(v),
        },
        moe_nvfp4_2cta,
        moe_top_k: clean.moe_top_k,
        idle_coalesce_ms: clean.idle_coalesce_ms,
        packed_prefill_wait_ms: packed_wait_ms,
        packed_prefill_min_decode: clean.packed_prefill_min_decode,
        packed_prefill_max_batch: clean.packed_prefill_max_batch,
        packed_prefill_max_tokens: clean.packed_prefill_max_tokens,
        packed_prefill_min_len: clean.packed_prefill_min_len,
        dp_max_queued_token_imbalance: clean.dp_max_queued_token_imbalance,
        disable_cuda_graph: clean.disable_cuda_graph,
        cuda_graph_capture_sizes,
        profile_layers: clean.profile_layers,
        p2p_dma_mode,
        prefill_ar_route,
        prefill_hc_sp,
        pix_group_size: clean.pix_group_size,
        request_timeout_secs: clean.request_timeout_secs,
        max_body_bytes: clean.max_body_bytes as usize,
        worker_spin_us: clean.worker_spin_us,
        toolcall_forward_unknown: clean.toolcall_forward_unknown,
        toolcall_compat_mode: clean.toolcall_compat_mode,
        pstate_state_path: if clean.power_mode == "pstate" {
            Some("/tmp/pstate-state.json".to_string())
        } else {
            None
        },
        host: "0.0.0.0".to_string(),
        port,
    })
}

/// Resolve an `RtConfig` against a `HardwareTopologyProfile` into `EffectiveRuntimeConfig`.
pub fn rt_config_to_effective(
    cfg: &RtConfig,
    hw: &HardwareTopologyProfile,
    port: u16,
) -> AppResult<EffectiveRuntimeConfig> {
    let tuning = rt_config_to_tuning_config(cfg, port)?;
    let arch = arch_to_model_arch(&tuning.arch);
    let quant = quant_to_scheme(&tuning.quant);
    Ok(EffectiveRuntimeConfig::resolve_with_debug_overrides(
        &tuning,
        hw,
        arch,
        quant,
        scan_debug_env_overrides(),
    ))
}

/// Validate and normalize `RtConfig`, enforcing C-508/C-701 constraints and lossless-AR redlines.
pub fn normalize_and_validate_rt_config(
    input: &RtConfig,
    host_gpu_count: Option<u32>,
) -> AppResult<RtConfig> {
    let mut cfg = input.clone();
    cfg.arch = normalize_arch(&cfg.arch)?;

    let quant = cfg.quant.trim().to_ascii_lowercase();
    if !matches!(quant.as_str(), "fp8" | "nvfp4") {
        return Err(AppError::BadRequest(
            "权重格式 quant 仅支持 fp8 或 nvfp4".to_string(),
        ));
    }
    cfg.quant = quant;

    if cfg.model_path.contains('\0')
        || cfg.model_path.contains('\r')
        || cfg.model_path.contains('\n')
    {
        return Err(AppError::BadRequest("模型路径包含非法控制字符".to_string()));
    }
    cfg.model_path = cfg.model_path.trim().to_string();
    cfg.served_model_name = cfg.served_model_name.trim().to_string();
    if cfg.served_model_name.is_empty() && !cfg.model_path.is_empty() {
        if let Some(name) = Path::new(&cfg.model_path)
            .file_name()
            .and_then(|s| s.to_str())
        {
            cfg.served_model_name = name.to_string();
        }
    }

    if !matches!(cfg.tp, 1 | 2 | 4 | 8) {
        return Err(AppError::BadRequest(
            "并行卡数 tp 须为 1、2、4 或 8".to_string(),
        ));
    }
    if !matches!(cfg.dp, 1 | 2 | 4) {
        return Err(AppError::BadRequest(
            "数据并行 dp 须为 1、2 或 4".to_string(),
        ));
    }
    let world_size = cfg.tp * cfg.dp;
    if world_size > 8 {
        return Err(AppError::BadRequest(format!(
            "并行总卡数 TP({}) × DP({}) = {} 不能超过 8",
            cfg.tp, cfg.dp, world_size
        )));
    }
    if let Some(avail) = host_gpu_count {
        if avail > 0 && world_size > avail {
            return Err(AppError::BadRequest(format!(
                "TP({}) × DP({}) = {} 超过宿主可用 GPU 数({})",
                cfg.tp, cfg.dp, world_size, avail
            )));
        }
    }

    if cfg.dcp == 0 || cfg.tp % cfg.dcp != 0 {
        return Err(AppError::BadRequest(
            "dcp 须为正整数且整除 tp".to_string(),
        ));
    }
    if cfg.arch == "muse_glimmer" && cfg.dcp != 1 {
        return Err(AppError::BadRequest(
            "Muse-Glimmer 仅支持 dcp=1".to_string(),
        ));
    }
    if cfg.arch == "qwen4" && cfg.dcp > (cfg.tp / 2).max(1) {
        return Err(AppError::BadRequest(
            "Qwen4 须满足 dcp <= max(1, tp/2)".to_string(),
        ));
    }

    if !matches!(cfg.ep, 1 | 2 | 4 | 8) || cfg.ep > cfg.tp || cfg.tp % cfg.ep != 0 {
        return Err(AppError::BadRequest(
            "专家并行 ep 须为 1/2/4/8 且不超过并整除 tp".to_string(),
        ));
    }
    if cfg.arch != "qwen4" && cfg.ep > 1 {
        return Err(AppError::BadRequest(
            "仅 Qwen4 MoE 模型支持 ep > 1".to_string(),
        ));
    }

    let cvd = cfg.cuda_visible_devices.trim();
    if !cvd.is_empty() {
        let parts: Vec<&str> = cvd
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        let mut seen = HashSet::new();
        for p in &parts {
            if p.parse::<u32>().is_err() || !seen.insert(*p) {
                return Err(AppError::BadRequest(
                    "cuda_visible_devices 须为不重复的非负整数列表（如 0,1,2,3）".to_string(),
                ));
            }
        }
        if parts.len() as u32 != world_size {
            return Err(AppError::BadRequest(format!(
                "cuda_visible_devices 选卡数量({}) 必须等于 TP×DP({})",
                parts.len(),
                world_size
            )));
        }
        cfg.cuda_visible_devices = parts.join(",");
    }

    if cfg.max_model_len != -1 && (cfg.max_model_len <= 0 || cfg.max_model_len > 1_048_576) {
        return Err(AppError::BadRequest(
            "max_model_len 须为 -1（自动）或 1..=1048576".to_string(),
        ));
    }
    if cfg.max_num_seqs == 0 || cfg.max_num_seqs > 64 {
        return Err(AppError::BadRequest(
            "max_num_seqs 范围须为 1..=64".to_string(),
        ));
    }
    if !cfg.gpu_memory_utilization.is_finite()
        || cfg.gpu_memory_utilization < 0.50
        || cfg.gpu_memory_utilization > 0.96
    {
        return Err(AppError::BadRequest(
            "gpu_memory_utilization 范围须为 0.50..=0.96".to_string(),
        ));
    }
    cfg.gpu_memory_utilization = round_clean_f64(cfg.gpu_memory_utilization, 4);

    // Speculative decoding validation (preserve `spec_adaptive` boolean cleanly!)
    let spec_method = match cfg.spec_method.trim().to_ascii_lowercase().as_str() {
        "" | "none" | "off" => "off".to_string(),
        "dflash" | "dflash2" => "dflash2".to_string(),
        "mtp" | "qwen3_5_mtp" => "mtp".to_string(),
        "dspark" => "dspark".to_string(),
        other => {
            return Err(AppError::BadRequest(format!(
                "未知投机解码方式: {other}（支持 off、dflash2、mtp、dspark）"
            )))
        }
    };
    if cfg.arch == "muse_glimmer" && !matches!(spec_method.as_str(), "off" | "dflash2") {
        return Err(AppError::BadRequest(
            "Muse-Glimmer 仅支持 off 或 dflash2 投机解码".to_string(),
        ));
    }
    if cfg.arch == "qwen4" && spec_method == "dspark" {
        return Err(AppError::BadRequest(
            "Qwen4 暂不支持 dspark 投机解码".to_string(),
        ));
    }
    cfg.spec_method = spec_method;
    if cfg.spec_method != "off" {
        if cfg.num_speculative_tokens == 0 {
            cfg.num_speculative_tokens = if cfg.spec_method == "mtp" { 4 } else { 7 };
        }
        if cfg.num_speculative_tokens > 16 {
            return Err(AppError::BadRequest(
                "num_speculative_tokens 范围须为 1..=16".to_string(),
            ));
        }
    }

    // KV Cache & multi-tier cache
    let kv = match cfg.kv_cache_dtype.trim().to_ascii_lowercase().as_str() {
        "" | "auto" | "fp8" | "fp8_e4m3" => "fp8".to_string(),
        "nvfp4" | "fp4" => "nvfp4".to_string(),
        "fp16" | "half" | "float16" => "fp16".to_string(),
        other => {
            return Err(AppError::BadRequest(format!(
                "kv_cache_dtype 无效: {other}（仅支持 fp8、nvfp4、fp16）"
            )))
        }
    };
    if kv == "nvfp4" && cfg.arch == "qwen38" {
        return Err(AppError::BadRequest(
            "Qwen3.8 不支持 nvfp4 主 KV，请使用 fp8 或 fp16".to_string(),
        ));
    }
    if kv == "nvfp4" && cfg.arch == "qwen4" && cfg.tp < 2 {
        return Err(AppError::BadRequest(
            "Qwen4 启用 nvfp4 主 KV 至少需要 tp >= 2".to_string(),
        ));
    }
    cfg.kv_cache_dtype = kv;

    if cfg.muse_radix_slots > MAX_MUSE_RADIX_SLOTS {
        return Err(AppError::BadRequest(format!(
            "muse_radix_slots 范围须为 0..={MAX_MUSE_RADIX_SLOTS}（0 表示关闭）"
        )));
    }

    if !cfg.kv_cpu_offload_gb.is_finite()
        || cfg.kv_cpu_offload_gb < 0.0
        || cfg.kv_cpu_offload_gb > 512.0
    {
        return Err(AppError::BadRequest(
            "kv_cpu_offload_gb 范围须为 0..=512 GiB".to_string(),
        ));
    }
    cfg.kv_cpu_offload_gb = round_clean_f64(cfg.kv_cpu_offload_gb, 2);
    if let Some(ref raw_mode) = cfg.kv_offload_mode {
        let trimmed = raw_mode.trim().to_ascii_lowercase();
        if trimmed.is_empty() {
            cfg.kv_offload_mode = None;
        } else {
            match trimmed.as_str() {
                "auto" => cfg.kv_offload_mode = Some("auto".to_string()),
                "off" => {
                    cfg.kv_offload_mode = Some("off".to_string());
                    cfg.kv_cpu_offload_gb = 0.0;
                }
                "manual" => cfg.kv_offload_mode = Some("manual".to_string()),
                other => {
                    return Err(AppError::BadRequest(format!(
                        "kv_offload_mode 无效: {other}（仅支持 auto、manual、off）"
                    )));
                }
            }
        }
    }
    if let Some(ref raw_p2p) = cfg.dp_kv_p2p {
        let trimmed = raw_p2p.trim().to_ascii_lowercase();
        if trimmed.is_empty() {
            cfg.dp_kv_p2p = None;
        } else {
            let parsed = DpKvP2pMode::parse_str(&trimmed).map_err(|_| {
                AppError::BadRequest(format!(
                    "dp_kv_p2p 无效: {trimmed}（仅支持 auto、off、on）"
                ))
            })?;
            cfg.dp_kv_p2p = Some(parsed.as_str().to_string());
        }
    }
    cfg.ssd_cache_dir = cfg.ssd_cache_dir.trim().to_string();
    if cfg.ssd_cache_dir.contains('\0')
        || cfg.ssd_cache_dir.contains('\r')
        || cfg.ssd_cache_dir.contains('\n')
    {
        return Err(AppError::BadRequest(
            "ssd_cache_dir 包含非法控制字符".to_string(),
        ));
    }
    let ssd_enabled = cfg.is_ssd_cache_enabled();
    cfg.ssd_cache_enabled = Some(ssd_enabled);
    if ssd_enabled && !cfg.ssd_cache_dir.is_empty() && cfg.ssd_cache_max_gb == 0 {
        return Err(AppError::BadRequest(
            "ssd_cache_max_gb 须 >= 1 GiB".to_string(),
        ));
    }
    if cfg.ssd_cache_interval_tokens < 1024 {
        return Err(AppError::BadRequest(
            "ssd_cache_interval_tokens 须 >= 1024".to_string(),
        ));
    }

    // Multimodal (delegated to sm75-core::tuning::VisionMode)
    cfg.vision_mode = VisionMode::parse_str(&cfg.vision_mode)
        .map_err(|e| AppError::BadRequest(e.to_string()))?
        .as_str()
        .to_string();
    if cfg.max_images_per_prompt == 0 || cfg.max_images_per_prompt > 128 {
        return Err(AppError::BadRequest(
            "max_images_per_prompt 范围须为 1..=128".to_string(),
        ));
    }
    if cfg.max_videos_per_prompt > 8 {
        return Err(AppError::BadRequest(
            "max_videos_per_prompt 范围须为 0..=8".to_string(),
        ));
    }
    if !cfg.video_fps.is_finite() || cfg.video_fps < 0.25 || cfg.video_fps > 8.0 {
        return Err(AppError::BadRequest(
            "video_fps 范围须为 0.25..=8.0".to_string(),
        ));
    }
    cfg.video_fps = round_clean_f64(cfg.video_fps, 2);
    if cfg.video_max_frames < 4 || cfg.video_max_frames > 128 {
        return Err(AppError::BadRequest(
            "video_max_frames 范围须为 4..=128".to_string(),
        ));
    }
    if cfg.image_embed_cache_mb > 32_768 {
        return Err(AppError::BadRequest(
            "image_embed_cache_mb 上限为 32768 MiB".to_string(),
        ));
    }
    if cfg.image_decode_concurrency == 0 || cfg.image_decode_concurrency > 64 {
        return Err(AppError::BadRequest(
            "image_decode_concurrency 范围须为 1..=64".to_string(),
        ));
    }

    // Fast load & host memory (delegated to sm75-core::tuning)
    cfg.pack_cache_mode = PackCacheMode::parse_str(&cfg.pack_cache_mode)
        .map_err(|e| AppError::BadRequest(e.to_string()))?
        .as_str()
        .to_string();
    if cfg.pack_cache_max_gb > 16_384 {
        return Err(AppError::BadRequest(
            "pack_cache_max_gb 范围须为 0..=16384 GiB（0 表示不限制）".to_string(),
        ));
    }
    if cfg.pack_read_threads == 0 || cfg.pack_read_threads > 32 {
        return Err(AppError::BadRequest(
            "pack_read_threads 范围须为 1..=32".to_string(),
        ));
    }
    if cfg.load_prefetch_budget_gb == 0 || cfg.load_prefetch_budget_gb > 64 {
        return Err(AppError::BadRequest(
            "load_prefetch_budget_gb 范围须为 1..=64 GiB".to_string(),
        ));
    }
    cfg.ple_ram_mode = PleRamMode::parse_str(&cfg.ple_ram_mode)
        .map_err(|e| AppError::BadRequest(e.to_string()))?
        .as_str()
        .to_string();
    if cfg.host_malloc_trim_secs != 0 && !(10..=3600).contains(&cfg.host_malloc_trim_secs) {
        return Err(AppError::BadRequest(
            "host_malloc_trim_secs 范围须为 0 或 10..=3600".to_string(),
        ));
    }

    // Operators & precision (unified arch-aware PrecisionMode SSOT + lossless SQLite migration)
    let model_arch = arch_to_model_arch(&cfg.arch);
    let quant_scheme = quant_to_scheme(&cfg.quant);
    let norm_dense = match cfg
        .dense_quant
        .trim()
        .to_ascii_lowercase()
        .replace('_', "-")
        .as_str()
    {
        "" | "fp16" => DenseQuantMode::Fp16,
        "int8" | "int8-group128" => DenseQuantMode::Int8Group128,
        "w8a16" => DenseQuantMode::W8A16,
        other => {
            return Err(AppError::BadRequest(format!(
                "dense_quant 无效: {other}（仅支持 fp16、int8-group128、w8a16）"
            )))
        }
    };
    let norm_lm_head = match cfg
        .lm_head_quant
        .trim()
        .to_ascii_lowercase()
        .replace('_', "-")
        .as_str()
    {
        "" | "fp16" => LmHeadQuantMode::Fp16,
        "w8a16" => LmHeadQuantMode::W8A16,
        "int8" | "int8-group128" => LmHeadQuantMode::Int8Group128,
        other => {
            return Err(AppError::BadRequest(format!(
                "lm_head_quant 无效: {other}（仅支持 fp16、w8a16、int8-group128）"
            )))
        }
    };
    let ar_raw = cfg.prefill_ar_dtype.trim();
    let norm_prefill_ar = if ar_raw.is_empty() {
        PrefillArDType::Fp16
    } else {
        PrefillArDType::parse_str(ar_raw).map_err(|_| {
            AppError::BadRequest(format!(
                "prefill_ar_dtype 无效: {ar_raw}（仅支持 fp16、int8）"
            ))
        })?
    };
    let idx_raw = cfg.qsa_indexer_dtype.trim();
    let norm_qsa_idx = if idx_raw.is_empty() {
        QsaIndexerDType::Fp16
    } else {
        QsaIndexerDType::parse_str(idx_raw).map_err(|_| {
            AppError::BadRequest(format!(
                "qsa_indexer_dtype 无效: {idx_raw}（仅支持 fp16、int8）"
            ))
        })?
    };
    let accum_raw = cfg.moe_prefill_accum.trim();
    let norm_moe_accum = if accum_raw.is_empty() {
        MoePrefillAccumMode::Auto
    } else {
        MoePrefillAccumMode::parse_str(accum_raw).map_err(|_| {
            AppError::BadRequest(format!(
                "moe_prefill_accum 无效: {accum_raw}（仅支持 auto、fp32、fp16_prescaled）"
            ))
        })?
    };

    let (eff_pm, eff_dense, eff_lm_head, eff_prefill_ar, eff_qsa_idx, eff_moe_accum) =
        if cfg.arch == "muse_glimmer" {
            (
                PrecisionMode::Fp16Quality,
                DenseQuantMode::Fp16,
                LmHeadQuantMode::Fp16,
                PrefillArDType::Fp16,
                QsaIndexerDType::Fp16,
                MoePrefillAccumMode::Fp32,
            )
        } else {
            let raw_pm = cfg.precision_mode.trim();
            if raw_pm.is_empty() {
                // Pre-beta10 / partial sub-field patch: omitted new columns stay lossless fp16
                // (ZERO surprise lossy AR on pre-beta10 profiles!).
                let qsa_eff = if model_arch == ModelArch::Qwen4Moe35BA3B {
                    norm_qsa_idx
                } else {
                    QsaIndexerDType::Fp16
                };
                let accum_eff = if model_arch == ModelArch::Qwen4Moe35BA3B {
                    norm_moe_accum
                } else {
                    MoePrefillAccumMode::Fp32
                };
                let inferred = infer_precision_mode_for_arch(
                    model_arch,
                    quant_scheme,
                    norm_dense,
                    norm_lm_head,
                    norm_prefill_ar,
                    qsa_eff,
                    accum_eff,
                );
                (
                    inferred,
                    norm_dense,
                    norm_lm_head,
                    norm_prefill_ar,
                    qsa_eff,
                    accum_eff,
                )
            } else {
                let parsed_pm = PrecisionMode::parse_str(raw_pm).map_err(|_| {
                    AppError::BadRequest(format!(
                        "precision_mode 无效: {raw_pm}（仅支持 fp16_quality、int8_speed、custom）"
                    ))
                })?;
                if parsed_pm == PrecisionMode::Fp16Quality
                    && model_arch == ModelArch::Qwen4Moe35BA3B
                    && norm_moe_accum == MoePrefillAccumMode::Fp16Prescaled
                {
                    return Err(AppError::BadRequest(
                        "fp16_quality 严格无损模式禁止启用 moe_prefill_accum=fp16_prescaled（请切换 int8_speed 或 custom）"
                            .to_string(),
                    ));
                }
                let bundle = expand_precision_mode_for_arch(
                    model_arch,
                    quant_scheme,
                    parsed_pm,
                    norm_dense,
                    norm_lm_head,
                    norm_prefill_ar,
                    norm_qsa_idx,
                    norm_moe_accum,
                );
                let accum_policy = if model_arch != ModelArch::Qwen4Moe35BA3B {
                    MoePrefillAccumMode::Fp32
                } else {
                    match parsed_pm {
                        PrecisionMode::Fp16Quality | PrecisionMode::Int8Speed => {
                            MoePrefillAccumMode::Auto
                        }
                        PrecisionMode::Custom => norm_moe_accum,
                    }
                };
                let canonical = infer_precision_mode_for_arch(
                    model_arch,
                    quant_scheme,
                    bundle.dense_quant,
                    bundle.lm_head_quant,
                    bundle.prefill_ar_dtype,
                    bundle.qsa_indexer_dtype,
                    accum_policy,
                );
                (
                    canonical,
                    bundle.dense_quant,
                    bundle.lm_head_quant,
                    bundle.prefill_ar_dtype,
                    bundle.qsa_indexer_dtype,
                    accum_policy,
                )
            }
        };
    cfg.precision_mode = eff_pm.as_str().to_string();
    cfg.dense_quant = eff_dense.as_str().to_string();
    cfg.lm_head_quant = eff_lm_head.as_str().to_string();
    cfg.prefill_ar_dtype = eff_prefill_ar.as_str().to_string();
    cfg.qsa_indexer_dtype = eff_qsa_idx.as_str().to_string();
    cfg.moe_prefill_accum = eff_moe_accum.as_str().to_string();
    if !cfg.int8_sqnr_min_db.is_finite()
        || cfg.int8_sqnr_min_db < 20.0
        || cfg.int8_sqnr_min_db > 60.0
    {
        return Err(AppError::BadRequest(
            "int8_sqnr_min_db 范围须为 20.0..=60.0 dB".to_string(),
        ));
    }
    cfg.int8_sqnr_min_db = round_clean_f64(cfg.int8_sqnr_min_db, 2);

    // Hard SWA-2048 ring safety lock for Muse-Glimmer
    if cfg.arch == "muse_glimmer" {
        cfg.prefill_chunk_mode = "locked_2048".to_string();
        cfg.max_num_batched_tokens = Some(cfg.max_num_batched_tokens.unwrap_or(2048).min(2048));
        if cfg.long_prefill_token_threshold > 2048 {
            cfg.long_prefill_token_threshold = 2048;
        }
    } else {
        cfg.prefill_chunk_mode = match cfg.prefill_chunk_mode.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => "auto".to_string(),
            "12288" | "12k" | "1" | "true" | "on" => "12288".to_string(),
            "5120" | "5k" | "0" | "false" | "off" => "5120".to_string(),
            other => {
                return Err(AppError::BadRequest(format!(
                    "prefill_chunk_mode 无效: {other}（支持 auto、12288、5120）"
                )))
            }
        };
    }

    // Tri-state & lossless collective normalization via sm75-core::tuning
    cfg.prefill_ws_mb = AutoUsize::parse_str(&cfg.prefill_ws_mb)
        .map_err(|e| AppError::BadRequest(e.to_string()))?
        .to_cli_string();
    cfg.dual_fp16_cache = AutoBool::parse_str(&cfg.dual_fp16_cache)
        .map_err(|e| AppError::BadRequest(e.to_string()))?
        .as_str()
        .to_string();
    cfg.fp8_half_ring = AutoBool::parse_str(&cfg.fp8_half_ring)
        .map_err(|e| AppError::BadRequest(e.to_string()))?
        .as_str()
        .to_string();
    cfg.p2p_dma_mode = P2pDmaModePolicy::parse_str(&cfg.p2p_dma_mode)
        .map_err(|e| AppError::BadRequest(e.to_string()))?
        .as_str()
        .to_string();
    cfg.prefill_ar_route = PrefillArRouteMode::parse_str(&cfg.prefill_ar_route)
        .map_err(|e| AppError::BadRequest(e.to_string()))?
        .as_str()
        .to_string();
    cfg.prefill_hc_sp = AutoBool::parse_str(&cfg.prefill_hc_sp)
        .map_err(|e| AppError::BadRequest(e.to_string()))?
        .as_str()
        .to_string();
    cfg.skinny_moe_nvfp4 = AutoBool::parse_str(&cfg.skinny_moe_nvfp4)
        .map_err(|e| AppError::BadRequest(e.to_string()))?
        .as_str()
        .to_string();
    cfg.prefill_pingpong = AutoBool::parse_str(&cfg.prefill_pingpong)
        .map_err(|e| AppError::BadRequest(e.to_string()))?
        .as_str()
        .to_string();
    cfg.moe_nvfp4_2cta = AutoBool::parse_str(&cfg.moe_nvfp4_2cta)
        .map_err(|e| AppError::BadRequest(e.to_string()))?
        .as_str()
        .to_string();
    cfg.packed_prefill_enabled = AutoBool::parse_str(&cfg.packed_prefill_enabled)
        .map_err(|e| AppError::BadRequest(e.to_string()))?
        .as_str()
        .to_string();

    if let Some(top_k) = cfg.moe_top_k {
        if cfg.arch != "qwen4" {
            cfg.moe_top_k = None;
        } else if !(1..=32).contains(&top_k) {
            return Err(AppError::BadRequest(
                "moe_top_k 范围须为 1..=32（Qwen4 MoE 默认 8）".to_string(),
            ));
        }
    }
    if let Some(slots) = cfg.pool3_max_slots {
        if slots > 64 {
            return Err(AppError::BadRequest(
                "pool3_max_slots 范围须为 0..=64".to_string(),
            ));
        }
    }
    if let Some(pix) = cfg.pix_group_size {
        if pix == 0 || pix > 8 {
            return Err(AppError::BadRequest(
                "pix_group_size 范围须为 1..=8".to_string(),
            ));
        }
    }
    if cfg.request_timeout_secs > 86_400 {
        return Err(AppError::BadRequest(
            "request_timeout_secs 范围须为 0..=86400（0 表示不限时长）".to_string(),
        ));
    }
    if cfg.max_body_bytes < 1024 * 1024 || cfg.max_body_bytes > 2 * 1024 * 1024 * 1024 {
        return Err(AppError::BadRequest(
            "max_body_bytes 范围须为 1 MiB..=2 GiB".to_string(),
        ));
    }
    cfg.power_mode = match cfg.power_mode.trim().to_ascii_lowercase().as_str() {
        "" | "pstate" => "pstate".to_string(),
        "off" | "none" | "sleep" => "off".to_string(),
        other => {
            return Err(AppError::BadRequest(format!(
                "power_mode 无效: {other}（支持 pstate、off）"
            )))
        }
    };
    if cfg.pstate_idle_secs == 0 || cfg.pstate_idle_secs > 86_400 {
        return Err(AppError::BadRequest(
            "pstate_idle_secs 范围须为 1..=86400".to_string(),
        ));
    }

    // Validate extra_args & extra_env against redlines
    for arg in &cfg.extra_args {
        if arg.contains('\0') {
            return Err(AppError::BadRequest("extra_args 包含空字节".to_string()));
        }
        let lower = arg.to_ascii_lowercase();
        if lower == "--api-key" || lower.starts_with("--api-key=") {
            return Err(AppError::BadRequest(
                "API Key 由控制面统一管理，禁止在 extra_args 中传入 --api-key".to_string(),
            ));
        }
    }
    for (k, v) in &cfg.extra_env {
        if k.is_empty()
            || !k
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
            || !k.as_bytes()[0].is_ascii_uppercase()
        {
            return Err(AppError::BadRequest(format!(
                "extra_env 变量名格式无效: {k}"
            )));
        }
        if v.contains('\0') {
            return Err(AppError::BadRequest(format!(
                "extra_env 变量值包含空字节: {k}"
            )));
        }
        if is_forbidden_ar_env_key(k) {
            return Err(AppError::BadRequest(format!(
                "禁止启用有损压缩集合通信环境变量: {k}"
            )));
        }
        let lossless_locked = cfg.precision_mode == "fp16_quality" || cfg.arch == "muse_glimmer";
        let v_norm = v.trim().to_ascii_lowercase();
        if k == "SM75_MOE_PREFILL_ACCUM" {
            if !matches!(v_norm.as_str(), "auto" | "fp32" | "fp16_prescaled") {
                return Err(AppError::BadRequest(format!(
                    "SM75_MOE_PREFILL_ACCUM 无效值: {v}（仅支持 auto、fp32、fp16_prescaled）"
                )));
            }
            if lossless_locked && v_norm != "fp32" {
                return Err(AppError::BadRequest(
                    "原生无损与 Muse-Glimmer 模式下 SM75_MOE_PREFILL_ACCUM 仅允许无损默认值 fp32"
                        .to_string(),
                ));
            }
        }
        if k == "SM75_PREFILL_AR_DTYPE" {
            if v_norm.is_empty() || PrefillArDType::parse_str(&v_norm).is_err() {
                return Err(AppError::BadRequest(format!(
                    "SM75_PREFILL_AR_DTYPE 无效值: {v}（仅支持 fp16、int8）"
                )));
            }
            if lossless_locked
                && PrefillArDType::parse_str(&v_norm).ok() != Some(PrefillArDType::Fp16)
            {
                return Err(AppError::BadRequest(
                    "原生无损与 Muse-Glimmer 模式下禁止通过 SM75_PREFILL_AR_DTYPE 启用 INT8 预填通信"
                        .to_string(),
                ));
            }
        }
        if k == "SM75_QSA_INDEXER_DTYPE" {
            if v_norm.is_empty() || QsaIndexerDType::parse_str(&v_norm).is_err() {
                return Err(AppError::BadRequest(format!(
                    "SM75_QSA_INDEXER_DTYPE 无效值: {v}（仅支持 fp16、int8）"
                )));
            }
            if (lossless_locked || cfg.arch != "qwen4")
                && QsaIndexerDType::parse_str(&v_norm).ok() != Some(QsaIndexerDType::Fp16)
            {
                return Err(AppError::BadRequest(
                    "原生无损或非 Qwen4 模式下禁止通过 SM75_QSA_INDEXER_DTYPE 启用 INT8 稀疏索引"
                        .to_string(),
                ));
            }
        }
        if k == "SM75_DENSE_QUANT" {
            if !matches!(v_norm.as_str(), "fp16" | "int8-group128" | "int8" | "w8a16") {
                return Err(AppError::BadRequest(format!(
                    "SM75_DENSE_QUANT 无效值: {v}（仅支持 fp16、int8-group128、w8a16）"
                )));
            }
            if lossless_locked && v_norm != "fp16" {
                return Err(AppError::BadRequest(
                    "原生无损与 Muse-Glimmer 模式下禁止通过 SM75_DENSE_QUANT 覆盖原生无损配置"
                        .to_string(),
                ));
            }
        }
        if k == "SM75_LM_HEAD_QUANT" {
            if !matches!(v_norm.as_str(), "fp16" | "w8a16" | "int8-group128" | "int8") {
                return Err(AppError::BadRequest(format!(
                    "SM75_LM_HEAD_QUANT 无效值: {v}（仅支持 fp16、w8a16、int8-group128）"
                )));
            }
            if lossless_locked && v_norm != "fp16" {
                return Err(AppError::BadRequest(
                    "原生无损与 Muse-Glimmer 模式下禁止通过 SM75_LM_HEAD_QUANT 覆盖原生无损配置"
                        .to_string(),
                ));
            }
        }
        if k == "SM75_PRECISION_MODE" {
            let parsed_env_pm = if v_norm.is_empty() {
                None
            } else {
                PrecisionMode::parse_str(&v_norm).ok()
            };
            let Some(parsed_env_pm) = parsed_env_pm else {
                return Err(AppError::BadRequest(format!(
                    "SM75_PRECISION_MODE 无效值: {v}（仅支持 fp16_quality、int8_speed、custom）"
                )));
            };
            if lossless_locked && parsed_env_pm != PrecisionMode::Fp16Quality {
                return Err(AppError::BadRequest(
                    "原生无损与 Muse-Glimmer 模式下禁止通过 SM75_PRECISION_MODE 绕过无损模式"
                        .to_string(),
                ));
            }
        }
        if k == "VLLM_API_KEY" {
            return Err(AppError::BadRequest(
                "VLLM_API_KEY 由控制面管理，禁止在 extra_env 覆盖".to_string(),
            ));
        }
    }

    Ok(cfg)
}

pub fn media_limits_for_rt_config(cfg: &RtConfig) -> MediaLimits {
    if cfg.vision_mode == "off" {
        return MediaLimits {
            max_images: 0,
            max_videos: 0,
            video_fps: cfg.video_fps,
            video_max_frames: cfg.video_max_frames,
            allow_image: false,
            allow_video: false,
            allow_audio: false,
        };
    }
    MediaLimits {
        max_images: cfg.max_images_per_prompt,
        max_videos: cfg.max_videos_per_prompt,
        video_fps: cfg.video_fps,
        video_max_frames: cfg.video_max_frames,
        allow_image: cfg.max_images_per_prompt > 0,
        allow_video: cfg.max_images_per_prompt > 0 && cfg.max_videos_per_prompt > 0,
        allow_audio: false,
    }
}

/// Pure-CLI launch plan generator backed by `sm75_core::tuning::EffectiveRuntimeConfig::to_cli_args`.
/// Emits `CliEmitMode::Minimal` (only explicitly customized flags + essentials, letting `sm75-rt`'s
/// live `HostTopology` auto-tune on real silicon) and ZERO hidden `SM75_*` tuning environment variables:
/// `plan.env` contains ONLY `RUST_LOG`, `VLLM_API_KEY` (if set), and explicit user `extra_env` overrides.
pub fn rt_config_to_launch_plan(
    cfg: &RtConfig,
    rt_bin: &Path,
    port: u16,
    api_key: &str,
) -> AppResult<LaunchPlan> {
    let topo = HostTopology::detect_host_only(
        (!cfg.cuda_visible_devices.trim().is_empty()).then_some(cfg.cuda_visible_devices.as_str()),
    );
    let mut hw = HardwareTopologyProfile::from_host_topology(&topo);
    let target_ws = (cfg.tp * cfg.dp).max(1);
    if hw.visible_gpus < target_ws {
        hw.visible_gpus = target_ws;
    }
    rt_config_to_launch_plan_with_hw(cfg, &hw, rt_bin, port, api_key)
}

fn push_cli_flag_if_missing(args: &mut Vec<String>, flag: &str, value: String) {
    if !args.iter().any(|a| a == flag || a.starts_with(&format!("{flag}="))) {
        args.push(flag.to_string());
        args.push(value);
    }
}

pub fn rt_config_to_launch_plan_with_hw(
    cfg: &RtConfig,
    hw: &HardwareTopologyProfile,
    rt_bin: &Path,
    port: u16,
    api_key: &str,
) -> AppResult<LaunchPlan> {
    let clean = normalize_and_validate_rt_config(cfg, None)?;
    if clean.model_path.is_empty() {
        return Err(AppError::BadRequest("缺少模型路径 model_path".to_string()));
    }
    let parser = match clean.toolcall_parser.trim().to_ascii_lowercase().as_str() {
        "qwen4" => "qwen4",
        "qwen3-coder" | "qwen3_coder" => "qwen3-coder",
        "muse_glimmer" | "muse-glimmer" => "muse_glimmer",
        _ => match clean.arch.as_str() {
            "muse_glimmer" => "muse_glimmer",
            "qwen38" => "qwen3-coder",
            _ => "qwen4",
        },
    };
    let served_name = if clean.served_model_name.is_empty() {
        Path::new(&clean.model_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("sm75-model")
            .to_string()
    } else {
        clean.served_model_name.clone()
    };

    let tuning = rt_config_to_tuning_config(&clean, port)?;
    let eff = EffectiveRuntimeConfig::resolve_with_debug_overrides(
        &tuning,
        hw,
        arch_to_model_arch(&clean.arch),
        quant_to_scheme(&clean.quant),
        Vec::new(),
    );

    // Minimal pure-CLI flags so `sm75-rt` auto-tunes from live `HostTopology` on real silicon,
    // plus only explicitly user-customized non-default overrides (ZERO hidden SM75_* env vars!).
    let mut args = eff.to_cli_args(CliEmitMode::Minimal);
    let auto_ep = match clean.arch.as_str() {
        "qwen4" => eff.tp.min(4),
        _ => 1,
    };
    if clean.ep != auto_ep {
        push_cli_flag_if_missing(&mut args, "--ep", clean.ep.to_string());
    }
    let auto_dcp = match clean.arch.as_str() {
        "qwen4" => match eff.tp {
            8 => 4,
            4 => 2,
            _ => 1,
        },
        "qwen38" => {
            if eff.tp >= 8 {
                4
            } else {
                1
            }
        }
        _ => 1,
    };
    if clean.dcp != auto_dcp {
        push_cli_flag_if_missing(&mut args, "--dcp", clean.dcp.to_string());
    }
    if clean.ssd_cache_interval_tokens != DEFAULT_SSD_CACHE_INTERVAL_TOKENS {
        push_cli_flag_if_missing(
            &mut args,
            "--ssd-cache-interval-tokens",
            clean.ssd_cache_interval_tokens.to_string(),
        );
    }
    if (clean.int8_sqnr_min_db - DEFAULT_INT8_SQNR_MIN_DB).abs() > 1e-4 {
        let formatted = format!("{:.2}", clean.int8_sqnr_min_db)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string();
        push_cli_flag_if_missing(&mut args, "--int8-sqnr-min-db", formatted);
    }
    match clean.dp_max_queued_token_imbalance {
        None => {
            push_cli_flag_if_missing(
                &mut args,
                "--dp-max-queued-token-imbalance",
                "0".to_string(),
            );
        }
        Some(imb) if imb != DEFAULT_DP_MAX_QUEUED_TOKEN_IMBALANCE => {
            push_cli_flag_if_missing(
                &mut args,
                "--dp-max-queued-token-imbalance",
                imb.to_string(),
            );
        }
        _ => {}
    }
    if !clean.pack_cache_dir.trim().is_empty() {
        push_cli_flag_if_missing(
            &mut args,
            "--pack-cache-dir",
            clean.pack_cache_dir.trim().to_string(),
        );
    }
    if clean.pack_cache_mode != "auto" {
        push_cli_flag_if_missing(&mut args, "--pack-cache-mode", clean.pack_cache_mode.clone());
    }
    if !clean.pack_async_commit {
        args.push("--pack-async-commit=false".to_string());
    }
    if clean.pack_read_threads != DEFAULT_PACK_READ_THREADS {
        push_cli_flag_if_missing(
            &mut args,
            "--pack-read-threads",
            clean.pack_read_threads.to_string(),
        );
    }
    if clean.load_prefetch_budget_gb != DEFAULT_LOAD_PREFETCH_BUDGET_GB {
        push_cli_flag_if_missing(
            &mut args,
            "--load-prefetch-budget-gb",
            clean.load_prefetch_budget_gb.to_string(),
        );
    }
    if clean.ple_ram_mode != "auto" {
        push_cli_flag_if_missing(&mut args, "--ple-ram-mode", clean.ple_ram_mode.clone());
    }
    if clean.host_malloc_trim_secs > 0 {
        push_cli_flag_if_missing(
            &mut args,
            "--host-malloc-trim-secs",
            clean.host_malloc_trim_secs.to_string(),
        );
    }
    if clean.prefill_chunk_mode == "12288" {
        push_cli_flag_if_missing(&mut args, "--prefill-chunk-12k", "1".to_string());
    } else if clean.prefill_chunk_mode == "5120" {
        push_cli_flag_if_missing(&mut args, "--prefill-chunk-12k", "0".to_string());
    }
    if let Some(mbt) = clean.max_num_batched_tokens {
        if !(clean.arch == "muse_glimmer" && mbt == 2048) {
            push_cli_flag_if_missing(&mut args, "--max-num-batched-tokens", mbt.to_string());
        }
    }
    if clean.long_prefill_token_threshold != default_long_prefill_threshold() {
        push_cli_flag_if_missing(
            &mut args,
            "--long-prefill-token-threshold",
            clean.long_prefill_token_threshold.to_string(),
        );
    }
    if clean.prefill_ws_mb != "auto" {
        push_cli_flag_if_missing(&mut args, "--prefill-ws-mb", clean.prefill_ws_mb.clone());
    }
    if clean.dual_fp16_cache != "auto" {
        push_cli_flag_if_missing(&mut args, "--dual-fp16-cache", clean.dual_fp16_cache.clone());
    }
    if clean.fp8_half_ring != "auto" {
        push_cli_flag_if_missing(&mut args, "--fp8-half-ring", clean.fp8_half_ring.clone());
    }
    if clean.prefill_pingpong != "auto" {
        push_cli_flag_if_missing(
            &mut args,
            "--prefill-pingpong",
            clean.prefill_pingpong.clone(),
        );
    }
    if clean.skinny_moe_nvfp4 != "auto" {
        push_cli_flag_if_missing(
            &mut args,
            "--skinny-moe-nvfp4",
            clean.skinny_moe_nvfp4.clone(),
        );
    }
    if let Some(bq2) = clean.qsa_bq2_min_vis {
        push_cli_flag_if_missing(&mut args, "--qsa-bq2-min-vis", bq2.to_string());
    }
    if clean.moe_nvfp4_2cta != "auto" {
        push_cli_flag_if_missing(&mut args, "--moe-nvfp4-2cta", clean.moe_nvfp4_2cta.clone());
    }
    if let Some(top_k) = clean.moe_top_k {
        if clean.arch == "qwen4" && top_k != 8 {
            push_cli_flag_if_missing(&mut args, "--moe-top-k", top_k.to_string());
        }
    }
    if clean.p2p_dma_mode != "auto" {
        push_cli_flag_if_missing(&mut args, "--p2p-dma-mode", clean.p2p_dma_mode.clone());
    }
    if clean.prefill_ar_route != "auto" {
        push_cli_flag_if_missing(
            &mut args,
            "--prefill-ar-route",
            clean.prefill_ar_route.clone(),
        );
    }
    if clean.prefill_hc_sp != "auto" {
        args.push(format!("--prefill-hc-sp={}", clean.prefill_hc_sp));
    }
    if let Some(pix) = clean.pix_group_size {
        push_cli_flag_if_missing(&mut args, "--pix-group-size", pix.to_string());
    }
    // Canonicalize Tier-2 CPU offload flag & value to `--kv-offloading-size` using
    // `KvOffloadMode::as_cli_value()` (e.g. `24`, `12.5`, `auto`), plus Phase-3 `--dp-kv-p2p` on DP>1.
    let offload_mode = clean.effective_kv_offload_mode();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--kv-cpu-offload-gb"
            || args[i] == "--cpu-kv-offload-gib"
            || args[i] == "--kv-offloading-size"
        {
            args[i] = "--kv-offloading-size".to_string();
            if i + 1 < args.len() {
                args[i + 1] = offload_mode.as_cli_value();
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    if matches!(offload_mode, KvOffloadMode::Auto) {
        push_cli_flag_if_missing(&mut args, "--kv-offloading-size", "auto".to_string());
    }
    let dp_p2p = clean.effective_dp_kv_p2p();
    if clean.dp > 1 && dp_p2p != DpKvP2pMode::Auto {
        push_cli_flag_if_missing(&mut args, "--dp-kv-p2p", dp_p2p.as_str().to_string());
    }
    if let Some(ms) = clean.idle_coalesce_ms {
        push_cli_flag_if_missing(&mut args, "--idle-coalesce-ms", ms.to_string());
    }
    if clean.packed_prefill_enabled == "off" {
        push_cli_flag_if_missing(&mut args, "--packed-prefill-wait-ms", "0".to_string());
    } else if clean.packed_prefill_wait_ms != DEFAULT_PACKED_PREFILL_WAIT_MS {
        push_cli_flag_if_missing(
            &mut args,
            "--packed-prefill-wait-ms",
            clean.packed_prefill_wait_ms.to_string(),
        );
    }
    if let Some(slots) = clean.pool3_max_slots {
        push_cli_flag_if_missing(&mut args, "--pool3-max-slots", slots.to_string());
    }
    if let Some(spill) = clean.pool3_host_spill_slots {
        push_cli_flag_if_missing(&mut args, "--pool3-host-spill-slots", spill.to_string());
    }
    if !clean.enable_premix_l2 {
        args.push("--enable-premix-l2=false".to_string());
    }
    if let Some(l2_max) = clean.l2_state_max_slots {
        push_cli_flag_if_missing(&mut args, "--l2-state-max-slots", l2_max.to_string());
    }
    if !clean.cuda_graph_capture_sizes.trim().is_empty() {
        push_cli_flag_if_missing(
            &mut args,
            "--cuda-graph-capture-sizes",
            clean.cuda_graph_capture_sizes.trim().to_string(),
        );
    }
    if clean.max_images_per_prompt != default_max_images() {
        push_cli_flag_if_missing(
            &mut args,
            "--max-images-per-prompt",
            clean.max_images_per_prompt.to_string(),
        );
    }
    if clean.vision_mode != "off" && clean.max_videos_per_prompt != default_max_videos() {
        push_cli_flag_if_missing(
            &mut args,
            "--max-videos-per-prompt",
            clean.max_videos_per_prompt.to_string(),
        );
    }
    if clean.video_max_frames != default_video_max_frames() {
        push_cli_flag_if_missing(
            &mut args,
            "--video-max-frames",
            clean.video_max_frames.to_string(),
        );
    }
    if clean.image_embed_cache_mb != DEFAULT_IMAGE_EMBED_CACHE_MB {
        push_cli_flag_if_missing(
            &mut args,
            "--image-embed-cache-mb",
            clean.image_embed_cache_mb.to_string(),
        );
    }
    if clean.image_decode_concurrency != DEFAULT_IMAGE_DECODE_CONCURRENCY {
        push_cli_flag_if_missing(
            &mut args,
            "--image-decode-concurrency",
            clean.image_decode_concurrency.to_string(),
        );
    }
    if !clean.image_allowed_hosts.trim().is_empty() {
        push_cli_flag_if_missing(
            &mut args,
            "--image-allowed-hosts",
            clean.image_allowed_hosts.trim().to_string(),
        );
    }
    if !clean.aot_lib_path.trim().is_empty() {
        push_cli_flag_if_missing(
            &mut args,
            "--aot-lib-path",
            clean.aot_lib_path.trim().to_string(),
        );
    }
    if !clean.humming_lib_path.trim().is_empty() {
        push_cli_flag_if_missing(
            &mut args,
            "--humming-lib-path",
            clean.humming_lib_path.trim().to_string(),
        );
    }
    if clean.request_timeout_secs != DEFAULT_REQUEST_TIMEOUT_SECS {
        push_cli_flag_if_missing(
            &mut args,
            "--request-timeout-secs",
            clean.request_timeout_secs.to_string(),
        );
    }
    if clean.max_body_bytes != DEFAULT_MAX_BODY_BYTES {
        push_cli_flag_if_missing(
            &mut args,
            "--max-body-bytes",
            clean.max_body_bytes.to_string(),
        );
    }
    if clean.worker_spin_us != DEFAULT_WORKER_SPIN_US {
        push_cli_flag_if_missing(
            &mut args,
            "--worker-spin-us",
            clean.worker_spin_us.to_string(),
        );
    }
    if !clean.toolcall_forward_unknown {
        args.push("--toolcall-forward-unknown=false".to_string());
    }
    if !clean.toolcall_compat_mode {
        args.push("--toolcall-compat-mode=false".to_string());
    }
    if clean.power_mode == "pstate" {
        push_cli_flag_if_missing(
            &mut args,
            "--pstate-state-path",
            "/tmp/pstate-state.json".to_string(),
        );
    }
    push_cli_flag_if_missing(&mut args, "--parser", parser.to_string());
    for extra in &clean.extra_args {
        args.push(extra.clone());
    }

    // Strict env hygiene: ONLY `RUST_LOG`, `VLLM_API_KEY` (if set), and explicit user `extra_env`.
    let mut env = BTreeMap::new();
    env.insert("RUST_LOG".to_string(), "info".to_string());
    for (k, v) in &clean.extra_env {
        if !is_forbidden_ar_env_key(k) && k != "VLLM_API_KEY" {
            env.insert(k.clone(), v.clone());
        }
    }
    if !api_key.is_empty() {
        env.insert("VLLM_API_KEY".to_string(), api_key.to_string());
    }

    let bin_str = rt_bin.to_string_lossy().to_string();
    let mut display_command = Vec::with_capacity(args.len() + 1);
    display_command.push(bin_str.clone());
    display_command.extend(args.iter().cloned());

    Ok(LaunchPlan {
        bin: bin_str,
        args,
        env,
        display_command,
        served_model_name: served_name,
        arch: clean.arch.clone(),
        parser: parser.to_string(),
        media_limits: media_limits_for_rt_config(&clean),
        config_fingerprint: eff.config_fingerprint,
    })
}

/// In-process (<1 ms) real-time profile resolver backing `POST /console-api/profiles/resolve`.
/// Returns the exact `ProfileResolveResponse` shape expected by `web-ui/src/api/types.ts`.
pub fn resolve_profile_config(
    rt_config: &RtConfig,
    hw: &HardwareTopologyProfile,
    active_running_config: Option<&RtConfig>,
    rt_bin: &Path,
    port: u16,
) -> Value {
    let mut validation_errors: Vec<String> = Vec::new();
    let mut validation_warnings: Vec<String> = Vec::new();

    let clean = match normalize_and_validate_rt_config(rt_config, Some(hw.visible_gpus)) {
        Ok(c) => c,
        Err(e) => {
            validation_errors.push(e.to_string());
            // Fallback validation without host GPU count cap so we can still show resolved previews
            normalize_and_validate_rt_config(rt_config, None).unwrap_or_else(|e2| {
                if validation_errors.is_empty() {
                    validation_errors.push(e2.to_string());
                }
                let mut safe = RtConfig::default();
                safe.model_path = rt_config.model_path.clone();
                safe.served_model_name = rt_config.served_model_name.clone();
                safe.arch = normalize_arch(&rt_config.arch).unwrap_or_else(|_| "qwen4".to_string());
                safe.tp = floor_pow2_gpus(rt_config.tp.max(1));
                safe.dp = rt_config.dp.clamp(1, 4);
                safe.ep = if safe.arch == "qwen4" {
                    safe.tp.min(4)
                } else {
                    1
                };
                safe.dcp = match safe.arch.as_str() {
                    "qwen4" => if safe.tp >= 8 { 4 } else if safe.tp >= 4 { 2 } else { 1 },
                    "qwen38" => if safe.tp >= 8 { 4 } else { 1 },
                    _ => 1,
                };
                safe
            })
        }
    };

    let tuning = rt_config_to_tuning_config(&clean, port).unwrap_or_else(|e| {
        validation_errors.push(e.to_string());
        RtTuningConfig::default()
    });
    let arch = arch_to_model_arch(&clean.arch);
    let quant = quant_to_scheme(&clean.quant);
    let debug_overrides = scan_debug_env_overrides();
    let eff = EffectiveRuntimeConfig::resolve_with_debug_overrides(
        &tuning,
        hw,
        arch,
        quant,
        debug_overrides.clone(),
    );

    if (clean.tp * clean.dp) > hw.visible_gpus {
        validation_warnings.push(format!(
            "当前拓扑 TP({}) × DP({}) = {} 超过可用 GPU 数({})",
            clean.tp,
            clean.dp,
            clean.tp * clean.dp,
            hw.visible_gpus
        ));
    }
    if clean.kv_cpu_offload_gb > hw.host_ram_gib() * 0.6 {
        validation_warnings.push(format!(
            "CPU KV 卸载 ({:.1} GiB) 占主机内存 ({:.0} GiB) 比例偏高，建议调低避免 OOM",
            clean.kv_cpu_offload_gb,
            hw.host_ram_gib()
        ));
    }
    if !debug_overrides.is_empty() {
        validation_warnings.push(format!(
            "宿主机进程检测到 {} 项非默认调试 SM75_* 环境变量覆写",
            debug_overrides.len()
        ));
    }

    // Build `resolved` map matching `Record<string, ResolvedParamEntry>` in types.ts
    let cli_flag_map: BTreeMap<String, String> = canonical_tuning_descriptors()
        .into_iter()
        .map(|d| (d.key, d.cli_flag))
        .collect();
    let req_json = serde_json::to_value(&clean).unwrap_or_else(|_| json!({}));

    let mut resolved_map: BTreeMap<String, Value> = BTreeMap::new();
    for rp in &eff.resolved_params {
        let ui_key = match rp.key.as_str() {
            "prefill_chunk_tokens" => "prefill_chunk_mode",
            "enable_prefix_caching" => "prefix_caching",
            other => other,
        };
        let requested_val = req_json
            .get(ui_key)
            .or_else(|| req_json.get(&rp.key))
            .cloned()
            .unwrap_or(Value::Null);
        let is_auto = matches!(
            rp.source,
            sm75_core::tuning::ParamSource::HwAuto | sm75_core::tuning::ParamSource::Default
        ) || requested_val.as_str() == Some("auto")
            || requested_val.is_null();
        let locked = (clean.arch == "muse_glimmer"
            && matches!(
                ui_key,
                "prefill_chunk_mode"
                    | "dcp"
                    | "precision_mode"
                    | "dense_quant"
                    | "lm_head_quant"
                    | "prefill_ar_dtype"
                    | "qsa_indexer_dtype"
                    | "moe_prefill_accum"
            ))
            || (clean.arch != "qwen4"
                && matches!(ui_key, "ep" | "qsa_indexer_dtype" | "moe_prefill_accum"));
        let entry = json!({
            "key": ui_key,
            "cliFlag": cli_flag_map.get(&rp.key).cloned().unwrap_or_default(),
            "requested": requested_val,
            "effective": rp.value,
            "source": if locked { "locked" } else { rp.source.as_str() },
            "reason": rp.reason_zh,
            "isAuto": is_auto,
            "locked": locked,
            "warning": Value::Null,
        });
        resolved_map.insert(ui_key.to_string(), entry.clone());
        if ui_key != rp.key {
            resolved_map.insert(rp.key.clone(), entry);
        }
    }

    // Suggested safe cascade changes when topology/arch mismatches recommended values
    let mut suggested_cascade: Vec<Value> = Vec::new();
    let rec_ep = if clean.arch == "qwen4" {
        clean.tp.min(4)
    } else {
        1
    };
    if clean.ep != rec_ep {
        suggested_cascade.push(json!({
            "key": "ep",
            "currentValue": clean.ep,
            "suggestedValue": rec_ep,
            "reason": format!("{} 在 TP={} 下推荐 EP={}", clean.arch, clean.tp, rec_ep),
        }));
    }
    let rec_dcp = match clean.arch.as_str() {
        "qwen4" => match clean.tp {
            8 => 4,
            4 => 2,
            _ => 1,
        },
        "qwen38" => if clean.tp >= 8 { 4 } else { 1 },
        _ => 1,
    };
    if clean.dcp != rec_dcp {
        suggested_cascade.push(json!({
            "key": "dcp",
            "currentValue": clean.dcp,
            "suggestedValue": rec_dcp,
            "reason": format!("{} 在 TP={} 下推荐 DCP={}", clean.arch, clean.tp, rec_dcp),
        }));
    }
    let tier = vram_tier_from_mib(Some(hw.per_gpu_vram_bytes / MIB_U64));
    let rec_imgs = recommended_max_images_per_prompt(&clean.arch, clean.tp, tier, clean.max_num_seqs);
    if clean.vision_mode != "off" && clean.max_images_per_prompt > rec_imgs {
        suggested_cascade.push(json!({
            "key": "max_images_per_prompt",
            "currentValue": clean.max_images_per_prompt,
            "suggestedValue": rec_imgs,
            "reason": format!("当前 {} TP={} 显存档位建议图片上限 <= {}", tier, clean.tp, rec_imgs),
        }));
    }

    // Capacity estimate matching `CapacityEstimate` in web-ui/src/api/types.ts
    let per_gpu_mib = hw.per_gpu_vram_bytes / MIB_U64;
    let total_vram_mib = per_gpu_mib.saturating_mul(u64::from(eff.tp * eff.dp));
    let usable_mib = ((per_gpu_mib as f64) * (eff.gpu_memory_utilization as f64)).round() as u64;
    let free_after_w_mib = eff.estimated_free_after_weights_bytes / MIB_U64;
    let weights_mib = usable_mib.saturating_sub(free_after_w_mib);
    let kv_budget_mib = eff.estimated_kv_bytes_per_rank / MIB_U64;

    // Exact Pool-1 + Pool-2 decoupled KV page sizing (SSOT parity with `sm75-kvcache::capacity.rs`)
    // so toggling `Fp16Quality <-> Int8Speed` or `qsa_indexer_dtype` updates live KV tokens immediately
    // (+10.7% on Qwen4 FP8 KV, +17.5% on Qwen4 NVFP4 KV from Pool-2 132B INT8-SoA alone!).
    let geom = match arch {
        ModelArch::Qwen4Moe35BA3B => ModelGeometry::qwen4_35b_a3b(),
        ModelArch::Qwen38Dense27B => ModelGeometry::qwen38_27b(),
        ModelArch::MuseGlimmer15_30B => ModelGeometry::muse_glimmer_1_5_30b(),
    };
    const PAGE_SIZE_U64: u64 = 16;
    let dcp_u32 = eff.dcp.max(1);
    let head_tp = (eff.tp.max(1) / dcp_u32).max(1);
    let kv_heads_per_rank = (geom.num_key_value_heads / head_tp).max(1) as u64;
    let num_global_attn = geom.num_global_attn_layers().max(1) as u64;
    let bytes_per_head_tok = eff.kv_cache_dtype.bytes_per_kv_head_token(geom.head_dim) as u64;
    let main_all_layers_page_bytes =
        2u64 * PAGE_SIZE_U64 * kv_heads_per_rank * bytes_per_head_tok * num_global_attn;
    let indexer_all_layers_page_bytes =
        if geom.qsa_indexer_heads > 0 && geom.qsa_indexer_dim > 0 {
            let comp_page_size = (PAGE_SIZE_U64 * u64::from(dcp_u32) / 4).max(1);
            eff.qsa_indexer_dtype
                .bytes_per_compressed_page(comp_page_size, geom.qsa_indexer_dim as u64)
                * num_global_attn
        } else {
            0
        };
    let decoupled_page_bytes = (main_all_layers_page_bytes + indexer_all_layers_page_bytes).max(2048);

    let kv_pages_per_gpu = eff.estimated_kv_bytes_per_rank / decoupled_page_bytes;
    let kv_tokens_per_gpu = kv_pages_per_gpu.saturating_mul(PAGE_SIZE_U64);
    let kv_pool_tokens_total = kv_tokens_per_gpu.saturating_mul(u64::from(dcp_u32));
    let max_safe_ctx = if eff.max_model_len > 0 {
        (eff.max_model_len as u64).min(kv_pool_tokens_total.max(4096))
    } else {
        kv_pool_tokens_total.min(1_048_576)
    };
    let est_concurrency = (kv_pool_tokens_total / 32_768)
        .max(1)
        .min(u64::from(eff.max_num_seqs * eff.dp));

    let mut notes = Vec::new();
    notes.push(format!(
        "拓扑 TP={} EP={} DCP={} DP={} · Prefill 分块 {} · Arena {} MiB",
        eff.tp, eff.ep, eff.dcp, eff.dp, eff.prefill_chunk_tokens, eff.prefill_ws_mb
    ));
    if eff.skinny_moe_nvfp4 {
        notes.push("已自动启用 Skinny MoE NVFP4 VEC4 双布局加速".to_string());
    }
    if active_running_config.is_some() {
        notes.push("修改后需重启或重新应用配置生效".to_string());
    }

    let bin_name = rt_bin
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("sm75-rt");
    let cli_args_minimal = eff.to_cli_args(CliEmitMode::Minimal);
    let cli_args_full = eff.to_cli_args(CliEmitMode::Explicit);
    let reproducible_cli_minimal = eff.format_reproducible_cli(bin_name, CliEmitMode::Minimal);
    let reproducible_cli_full = eff.format_reproducible_cli(bin_name, CliEmitMode::Explicit);

    let active_debug_json: Vec<Value> = debug_overrides
        .iter()
        .map(|d| {
            json!({
                "name": d.env_var,
                "value": d.value,
                "category": d.category,
                "reason": d.description_zh,
            })
        })
        .collect();

    json!({
        "ok": validation_errors.is_empty(),
        "schemaVersion": TUNING_SCHEMA_VERSION,
        "schemaHash": SCHEMA_HASH,
        "configFingerprint": eff.config_fingerprint,
        "resolved": resolved_map,
        "reproducibleCliMinimal": reproducible_cli_minimal,
        "reproducibleCliFull": reproducible_cli_full,
        "cliArgsMinimal": cli_args_minimal,
        "cliArgsFull": cli_args_full,
        "configJson": serde_json::to_value(&tuning).unwrap_or_else(|_| json!({})),
        "capacityEstimate": {
            "perGpuVramMiB": per_gpu_mib,
            "totalVramMiB": total_vram_mib,
            "weightsMiB": weights_mib,
            "kvBudgetMiB": kv_budget_mib,
            "kvTokensPerGpu": kv_tokens_per_gpu,
            "kvPoolTokensTotal": kv_pool_tokens_total,
            "cpuOffloadGiB": round_clean_f64(f64::from(eff.kv_cpu_offload_gb), 2),
            "prefillWsMiB": eff.prefill_ws_mb,
            "maxSafeCtxTokens": max_safe_ctx,
            "estimatedConcurrency": est_concurrency,
            "notes": notes,
        },
        "validationErrors": validation_errors,
        "validationWarnings": validation_warnings,
        "suggestedCascade": suggested_cascade,
        "activeDebugOverrides": active_debug_json,
        "effectiveConfig": eff,
    })
}

fn find_cli_arg(args: &[String], flag: &str) -> Option<String> {
    let mut found = None;
    for i in 1..args.len() {
        let tok = &args[i];
        if let Some((k, v)) = tok.split_once('=') {
            if k.replace('_', "-") == flag {
                found = Some(v.to_string());
            }
        } else if tok.replace('_', "-") == flag {
            if let Some(next) = args.get(i + 1) {
                found = Some(next.clone());
            }
        }
    }
    found
}

/// Lossless migration from legacy `profiles.json` entry to `ProfileRecord` with structured `RtConfig`.
pub fn parse_legacy_profile(raw: &Value) -> AppResult<ProfileRecord> {
    let id = raw
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    validate_profile_id(&id)?;

    let name = raw
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or(&id)
        .trim()
        .to_string();

    if let Some(rt_val) = raw.get("rtConfig").or_else(|| raw.get("rt_config")) {
        if let Ok(parsed) = serde_json::from_value::<RtConfig>(rt_val.clone()) {
            let clean = normalize_and_validate_rt_config(&parsed, None)?;
            return Ok(ProfileRecord {
                id,
                name,
                is_builtin: raw
                    .get("isBuiltin")
                    .or_else(|| raw.get("is_builtin"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                is_personal: raw
                    .get("isPersonal")
                    .or_else(|| raw.get("personal"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                owner_id: raw
                    .get("ownerId")
                    .or_else(|| raw.get("owner_id"))
                    .and_then(Value::as_str)
                    .map(str::to_string),
                model_family: arch_to_model_family(&clean.arch).to_string(),
                format: clean.quant.clone(),
                engine_runtime: "sm75-rt".to_string(),
                rt_config: clean,
                updated_at: crate::config::now_ms(),
            });
        }
    }

    let args: Vec<String> = raw
        .get("args")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let env_map: BTreeMap<String, String> = raw
        .get("env")
        .and_then(Value::as_object)
        .map(|obj| {
            obj.iter()
                .filter_map(|(k, v)| {
                    if is_forbidden_ar_env_key(k) {
                        return None;
                    }
                    v.as_str()
                        .map(|s| (k.clone(), s.to_string()))
                        .or_else(|| Some((k.clone(), v.to_string())))
                })
                .collect()
        })
        .unwrap_or_default();

    let model_path = args
        .first()
        .filter(|s| *s != "${MODEL}")
        .cloned()
        .or_else(|| {
            raw.get("defaultModel")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_default();

    let family_hint = raw
        .get("modelFamily")
        .and_then(Value::as_str)
        .unwrap_or("");
    let arch = if family_hint.to_ascii_lowercase().contains("muse")
        || model_path.to_ascii_lowercase().contains("muse")
        || id.contains("muse")
    {
        "muse_glimmer".to_string()
    } else if family_hint.to_ascii_lowercase().contains("qwen3")
        || model_path.to_ascii_lowercase().contains("qwen3.8")
        || id.contains("qwen38")
    {
        "qwen38".to_string()
    } else {
        "qwen4".to_string()
    };

    let quant = raw
        .get("format")
        .and_then(Value::as_str)
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| s == "fp8" || s == "nvfp4")
        .unwrap_or_else(|| {
            if model_path.to_ascii_lowercase().contains("fp8") {
                "fp8".to_string()
            } else {
                "nvfp4".to_string()
            }
        });

    let tp = find_cli_arg(&args, "--tensor-parallel-size")
        .or_else(|| find_cli_arg(&args, "--tp"))
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(4);
    let dp = find_cli_arg(&args, "--data-parallel-size")
        .or_else(|| find_cli_arg(&args, "--dp"))
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(1);
    let ep = find_cli_arg(&args, "--expert-parallel-size")
        .or_else(|| find_cli_arg(&args, "--ep"))
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or_else(|| if arch == "qwen4" { tp.min(4) } else { 1 });
    let dcp = find_cli_arg(&args, "--decode-context-parallel-size")
        .or_else(|| find_cli_arg(&args, "--dcp"))
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or_else(|| match arch.as_str() {
            "qwen4" => if tp >= 8 { 4 } else if tp >= 4 { 2 } else { 1 },
            "muse_glimmer" => 1,
            _ => if tp >= 8 { 4 } else { 1 },
        });

    let max_model_len = find_cli_arg(&args, "--max-model-len")
        .and_then(|v| {
            if v.eq_ignore_ascii_case("auto") {
                Some(-1)
            } else {
                v.parse::<i64>().ok()
            }
        })
        .unwrap_or(-1);
    let max_num_seqs = find_cli_arg(&args, "--max-num-seqs")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(1)
        .clamp(1, 64);
    let gpu_memory_utilization = find_cli_arg(&args, "--gpu-memory-utilization")
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(DEFAULT_GPU_MEMORY_UTILIZATION)
        .clamp(0.50, 0.96);

    let kv_cache_dtype = find_cli_arg(&args, "--kv-cache-dtype")
        .map(|s| {
            let l = s.to_ascii_lowercase();
            if l.contains("nvfp4") {
                "nvfp4".to_string()
            } else if l == "fp16" || l == "half" {
                "fp16".to_string()
            } else {
                "fp8".to_string()
            }
        })
        .unwrap_or_else(|| DEFAULT_KV_CACHE_DTYPE.to_string());

    let kv_cpu_offload_gb = find_cli_arg(&args, "--cpu-kv-offload-gib")
        .or_else(|| find_cli_arg(&args, "--kv-cpu-offload-gb"))
        .or_else(|| find_cli_arg(&args, "--kv-offloading-size"))
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(DEFAULT_CPU_KV_OFFLOAD_GB);

    let mut spec_method = "off".to_string();
    let mut draft_model = String::new();
    let mut num_speculative_tokens = 7u32;
    let mut spec_adaptive = true;

    if let Some(spec_raw) = find_cli_arg(&args, "--speculative-config") {
        if let Ok(spec_json) = serde_json::from_str::<Value>(&spec_raw) {
            let raw_m = spec_json
                .get("method")
                .and_then(Value::as_str)
                .unwrap_or("off")
                .to_ascii_lowercase();
            spec_method = match raw_m.as_str() {
                "dflash" | "dflash2" => "dflash2".to_string(),
                "mtp" | "qwen3_5_mtp" => "mtp".to_string(),
                "dspark" => "dspark".to_string(),
                _ => "off".to_string(),
            };
            if let Some(m) = spec_json.get("model").and_then(Value::as_str) {
                if m == "${DRAFT_MODEL}" {
                    draft_model = raw
                        .get("defaultDraftModel")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                } else {
                    draft_model = m.to_string();
                }
            }
            if let Some(n) = spec_json
                .get("num_speculative_tokens")
                .and_then(Value::as_u64)
            {
                num_speculative_tokens = (n as u32).clamp(1, 16);
            }
            spec_adaptive = spec_json
                .get("enable_adaptive_verification")
                .and_then(Value::as_bool)
                .unwrap_or(true);
        }
    }

    let served_model_name = find_cli_arg(&args, "--served-model-name").unwrap_or_else(|| {
        Path::new(&model_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&id)
            .to_string()
    });

    let vision_mode = if raw
        .get("disableVision")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        "off".to_string()
    } else if let Some(v) = raw
        .get("visionResidencyMode")
        .and_then(Value::as_str)
        .or_else(|| env_map.get("SM75_VISION").map(String::as_str))
    {
        VisionMode::parse_str(v)
            .map(|m| m.as_str().to_string())
            .unwrap_or_else(|_| "ephemeral".to_string())
    } else {
        "ephemeral".to_string()
    };

    let ssd_cache_dir = find_cli_arg(&args, "--ssd-cache-dir")
        .or_else(|| {
            raw.get("ssdCacheDir")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .or_else(|| env_map.get("SM75_SSD_CACHE_DIR").cloned())
        .unwrap_or_default();
    let ssd_cache_enabled = raw
        .get("ssdCacheEnabled")
        .or_else(|| raw.get("ssd_cache_enabled"))
        .and_then(Value::as_bool)
        .unwrap_or_else(|| !ssd_cache_dir.trim().is_empty());
    let moe_top_k = find_cli_arg(&args, "--moe-top-k")
        .or_else(|| {
            raw.get("moeTopK")
                .or_else(|| raw.get("moe_top_k"))
                .and_then(Value::as_u64)
                .map(|v| v.to_string())
        })
        .or_else(|| env_map.get("SM75_MOE_TOP_K").cloned())
        .and_then(|v| v.parse::<usize>().ok());

    let power_mode = raw
        .get("power")
        .and_then(|p| p.get("mode"))
        .and_then(Value::as_str)
        .map(|s| if s == "pstate" { "pstate" } else { "off" })
        .unwrap_or("pstate")
        .to_string();
    let pstate_idle_secs = raw
        .get("power")
        .and_then(|p| p.get("idleSeconds"))
        .and_then(Value::as_u64)
        .map(|n| (n as u32).clamp(1, 86_400))
        .unwrap_or(DEFAULT_PSTATE_IDLE_SECS);

    let max_images_per_prompt = find_cli_arg(&args, "--max-images-per-prompt")
        .and_then(|v| v.parse::<u32>().ok())
        .or_else(|| {
            raw.get("maxImagesPerPrompt")
                .and_then(Value::as_u64)
                .map(|v| v as u32)
        })
        .unwrap_or_else(|| recommended_max_images_per_prompt(&arch, tp, "16g", max_num_seqs))
        .clamp(1, 128);
    let (rec_vid, rec_fps, rec_frames) = recommended_video_config(&arch, tp, "16g", max_num_seqs);
    let max_videos_per_prompt = find_cli_arg(&args, "--max-videos-per-prompt")
        .and_then(|v| v.parse::<u32>().ok())
        .or_else(|| {
            raw.get("maxVideosPerPrompt")
                .and_then(Value::as_u64)
                .map(|v| v as u32)
        })
        .unwrap_or(rec_vid)
        .min(8);

    let prefill_chunk_mode = if arch == "muse_glimmer" {
        "locked_2048".to_string()
    } else {
        raw.get("prefillChunkMode")
            .or_else(|| raw.get("prefill_chunk_mode"))
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "auto".to_string())
    };
    let chunk_mode_is_auto =
        arch != "muse_glimmer" && matches!(prefill_chunk_mode.as_str(), "" | "auto");

    let raw_batched = find_cli_arg(&args, "--max-num-batched-tokens")
        .and_then(|v| v.parse::<u32>().ok())
        .or_else(|| {
            raw.get("maxNumBatchedTokens")
                .or_else(|| raw.get("max_num_batched_tokens"))
                .and_then(Value::as_u64)
                .map(|v| v as u32)
        });
    // Upgrade legacy v0.2.1 hardcoded `--max-num-batched-tokens 5120` default to `None`
    // when `prefill_chunk_mode == "auto"` so hardware-optimal resolution (12288 on 4xT10,
    // 5120 on TP<=2) takes effect, while preserving explicit `"5120"` pins or custom values.
    let max_num_batched_tokens = if chunk_mode_is_auto && raw_batched == Some(5120) {
        None
    } else {
        raw_batched
    };

    let raw_ws_mb = find_cli_arg(&args, "--prefill-ws-mb")
        .or_else(|| {
            raw.get("prefillWsMb")
                .or_else(|| raw.get("prefill_ws_mb"))
                .and_then(|v| {
                    v.as_str()
                        .map(str::to_string)
                        .or_else(|| v.as_u64().map(|n| n.to_string()))
                })
        })
        .or_else(|| env_map.get("SM75_PREFILL_WS_MB").cloned());
    let prefill_ws_mb = match raw_ws_mb.as_deref().map(str::trim) {
        None | Some("") | Some("auto") => "auto".to_string(),
        Some("512") if chunk_mode_is_auto && matches!(raw_batched, None | Some(5120)) => {
            "auto".to_string()
        }
        Some(other) if AutoUsize::parse_str(other).is_ok() => other.to_string(),
        Some(_) => "auto".to_string(),
    };

    let mut cfg = RtConfig {
        model_path,
        served_model_name,
        arch: arch.clone(),
        quant: quant.clone(),
        tp,
        dp,
        ep,
        dcp,
        cuda_visible_devices: env_map
            .get("CUDA_VISIBLE_DEVICES")
            .cloned()
            .unwrap_or_default(),
        max_model_len,
        max_num_seqs,
        gpu_memory_utilization,
        spec_method,
        draft_model,
        num_speculative_tokens,
        spec_adaptive,
        kv_cache_dtype,
        kv_cpu_offload_gb,
        kv_offload_mode: None,
        dp_kv_p2p: None,
        ssd_cache_enabled: Some(ssd_cache_enabled),
        ssd_cache_dir,
        pack_cache_max_gb: find_cli_arg(&args, "--pack-cache-max-gb")
            .or_else(|| env_map.get("SM75_PACK_CACHE_MAX_GB").cloned())
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(DEFAULT_PACK_CACHE_MAX_GB),
        vision_mode,
        max_images_per_prompt,
        max_videos_per_prompt,
        video_fps: rec_fps,
        video_max_frames: rec_frames,
        precision_mode: find_cli_arg(&args, "--precision-mode")
            .or_else(|| {
                raw.get("precisionMode")
                    .or_else(|| raw.get("precision_mode"))
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .or_else(|| env_map.get("SM75_PRECISION_MODE").cloned())
            .unwrap_or_default(),
        dense_quant: raw
            .get("denseQuant")
            .and_then(Value::as_str)
            .unwrap_or(DEFAULT_DENSE_QUANT)
            .to_string(),
        lm_head_quant: raw
            .get("lmHeadQuant")
            .and_then(Value::as_str)
            .unwrap_or(DEFAULT_LM_HEAD_QUANT)
            .to_string(),
        prefill_ar_dtype: find_cli_arg(&args, "--prefill-ar-dtype")
            .or_else(|| {
                raw.get("prefillArDtype")
                    .or_else(|| raw.get("prefill_ar_dtype"))
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .or_else(|| env_map.get("SM75_PREFILL_AR_DTYPE").cloned())
            .unwrap_or_default(),
        qsa_indexer_dtype: find_cli_arg(&args, "--qsa-indexer-dtype")
            .or_else(|| {
                raw.get("qsaIndexerDtype")
                    .or_else(|| raw.get("qsa_indexer_dtype"))
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .or_else(|| env_map.get("SM75_QSA_INDEXER_DTYPE").cloned())
            .unwrap_or_default(),
        moe_prefill_accum: find_cli_arg(&args, "--moe-prefill-accum")
            .or_else(|| {
                raw.get("moePrefillAccum")
                    .or_else(|| raw.get("moe_prefill_accum"))
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .or_else(|| env_map.get("SM75_MOE_PREFILL_ACCUM").cloned())
            .unwrap_or_else(default_moe_prefill_accum),
        prefill_chunk_mode,
        max_num_batched_tokens,
        long_prefill_token_threshold: find_cli_arg(&args, "--long-prefill-token-threshold")
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(if max_num_seqs <= 1 { 0 } else { 1920 }),
        prefill_ws_mb,
        fp8_half_ring: find_cli_arg(&args, "--fp8-half-ring")
            .or_else(|| {
                raw.get("fp8HalfRing")
                    .or_else(|| raw.get("fp8_half_ring"))
                    .and_then(|v| match v {
                        Value::Bool(true) => Some("on".to_string()),
                        Value::Bool(false) => Some("off".to_string()),
                        Value::String(s) => Some(s.clone()),
                        _ => None,
                    })
            })
            .or_else(|| env_map.get("SM75_FP8_HALF_RING").cloned())
            .and_then(|s| AutoBool::parse_str(&s).ok())
            .map(|b| b.as_str().to_string())
            .unwrap_or_else(default_auto_str),
        moe_top_k,
        power_mode,
        pstate_idle_secs,
        ..RtConfig::default()
    };

    if normalize_and_validate_rt_config(&cfg, None).is_err() {
        cfg.cuda_visible_devices.clear();
    }
    let clean = normalize_and_validate_rt_config(&cfg, None)?;
    let is_builtin = builtin_profile_order_index(&id).is_some();

    Ok(ProfileRecord {
        id,
        name,
        is_builtin,
        is_personal: raw
            .get("personal")
            .and_then(Value::as_bool)
            .unwrap_or(!is_builtin),
        owner_id: None,
        model_family: arch_to_model_family(&clean.arch).to_string(),
        format: clean.quant.clone(),
        engine_runtime: "sm75-rt".to_string(),
        rt_config: clean,
        updated_at: crate::config::now_ms(),
    })
}

/// Canonical deterministic display order for the 6 built-in scene profiles.
pub const BUILTIN_PROFILE_ORDER: [&str; 6] = [
    "qwen4-35b-a3b-long",
    "qwen4-35b-a3b-multi",
    "qwen38-27b-long",
    "qwen38-27b-multi",
    "muse-glimmer-1.5-30b-long",
    "muse-glimmer-1.5-30b-multi",
];

/// Return canonical sort rank (0..6) for a built-in profile ID, or `None` for custom profiles.
pub fn builtin_profile_order_index(id: &str) -> Option<usize> {
    BUILTIN_PROFILE_ORDER.iter().position(|&item| item == id)
}

pub fn builtin_scene_profiles(gpu_count: u32, per_gpu_mib: Option<u64>) -> Vec<ProfileRecord> {
    let now = crate::config::now_ms();
    let specs = [
        ("qwen4-35b-a3b-long", "Qwen4-35B-A3B · 长上下文", "qwen4", "long"),
        ("qwen4-35b-a3b-multi", "Qwen4-35B-A3B · 多并发", "qwen4", "multi"),
        ("qwen38-27b-long", "Qwen3.8-27B · 长上下文", "qwen38", "long"),
        ("qwen38-27b-multi", "Qwen3.8-27B · 多并发", "qwen38", "multi"),
        (
            "muse-glimmer-1.5-30b-long",
            "Muse-Glimmer-1.5-30B · 长上下文",
            "muse_glimmer",
            "long",
        ),
        (
            "muse-glimmer-1.5-30b-multi",
            "Muse-Glimmer-1.5-30B · 多并发",
            "muse_glimmer",
            "multi",
        ),
    ];
    specs
        .into_iter()
        .map(|(id, name, arch, scene)| {
            let rt_config = recommended_rt_config(arch, scene, gpu_count, per_gpu_mib);
            ProfileRecord {
                id: id.to_string(),
                name: name.to_string(),
                is_builtin: true,
                is_personal: false,
                owner_id: None,
                model_family: arch_to_model_family(arch).to_string(),
                format: rt_config.quant.clone(),
                engine_runtime: "sm75-rt".to_string(),
                rt_config,
                updated_at: now,
            }
        })
        .collect()
}

fn preset_rt_config(arch: &str, preset: NamedPreset, gpus: u32, per_gpu_mib: Option<u64>) -> RtConfig {
    let hw = hardware_profile_from_summary(gpus, per_gpu_mib, false, Some(64.0));
    let mut t = recommended_for_hardware(&hw, arch, matches!(preset, NamedPreset::Multi | NamedPreset::EightXT10Dp2Tp4 | NamedPreset::FourXT10Dp2Tp2));
    preset.apply_to(&mut t, &hw);
    let tier = vram_tier_from_mib(per_gpu_mib);
    let scene = if matches!(preset, NamedPreset::Multi | NamedPreset::EightXT10Dp2Tp4 | NamedPreset::FourXT10Dp2Tp2) {
        "multi"
    } else if matches!(preset, NamedPreset::Long) {
        "long"
    } else {
        "peak"
    };
    rt_config_from_tuning(&t, scene, gpus, per_gpu_mib, tier)
}

/// Self-describing C-701 unified RT Schema payload returned by `GET /console-api/rt-schema`,
/// sourced directly from `sm75_core::tuning::{SCHEMA_HASH, canonical_tuning_descriptors}`.
pub fn build_rt_schema_response(
    arch_filter: Option<&str>,
    gpu_count: u32,
    per_gpu_mib: Option<u64>,
) -> Value {
    let arch = arch_filter
        .and_then(|a| normalize_arch(a).ok())
        .unwrap_or_else(|| "qwen4".to_string());
    let tier = vram_tier_from_mib(per_gpu_mib);
    let (host_ram_gib, _) = read_host_ram_gib();
    let rec_long = recommended_rt_config(&arch, "long", gpu_count.max(1), per_gpu_mib);
    let rec_multi = recommended_rt_config(&arch, "multi", gpu_count.max(1), per_gpu_mib);

    let p_4xt10 = preset_rt_config(&arch, NamedPreset::FourXT10Peak, 4, Some(16_384));
    let p_2xt10 = preset_rt_config(&arch, NamedPreset::TwoXT10, 2, Some(16_384));
    let p_8xt10_tp8 = preset_rt_config(&arch, NamedPreset::EightXT10Tp8, 8, Some(16_384));
    let p_8xt10_dp2tp4 = preset_rt_config(&arch, NamedPreset::EightXT10Dp2Tp4, 8, Some(16_384));
    let p_4xt10_dp2tp2 = preset_rt_config(&arch, NamedPreset::FourXT10Dp2Tp2, 4, Some(16_384));
    let p_24g = preset_rt_config(&arch, NamedPreset::Vram24g, gpu_count.max(1), Some(24_576));
    let p_11g = preset_rt_config(&arch, NamedPreset::Vram11g, gpu_count.max(1).min(4), Some(11_264));

    let param = |key: &str,
                 tier_num: u8,
                 group: &str,
                 label: &str,
                 ptype: &str,
                 cli: &str,
                 env: &str,
                 default_val: Value,
                 models: &[&str],
                 constraints: Value| {
        json!({
            "key": key,
            "tier": tier_num,
            "group": group,
            "label": label,
            "type": ptype,
            "cli": cli,
            "env": env,
            "default": default_val,
            "models": models,
            "constraints": constraints,
        })
    };

    let all_models = ["qwen4", "qwen38", "muse_glimmer"];
    let qwen_only = ["qwen4", "qwen38"];
    let qwen4_only = ["qwen4"];
    let muse_only = ["muse_glimmer"];

    let parameters = vec![
        // Tier 1: Model, Quant & MoE Routing
        param("model_path", 1, "model", "模型权重目录", "string", "--model", "MODEL", json!(rec_long.model_path), &all_models, json!({
            "required": true,
            "placeholder": "/data/models/Qwen4-35B-A3B-NVFP4",
            "hint": "本地 HuggingFace / ModelScope 模型权重目录路径"
        })),
        param("served_model_name", 1, "model", "对外模型名称", "string", "--served-model-name", "SERVED_MODEL_NAME", json!(rec_long.served_model_name), &all_models, json!({
            "hint": "对外 API（/v1/models、对话与监控）展示的模型标识，留空取目录名"
        })),
        param("arch", 1, "model", "模型架构", "enum", "--arch", "", json!(arch), &all_models, json!({
            "options": ["qwen4", "qwen38", "muse_glimmer"],
            "optionLabels": {
                "qwen4": "Qwen4 MoE（混合稀疏专家）",
                "qwen38": "Qwen3.8 Dense（稠密架构）",
                "muse_glimmer": "Muse-Glimmer（滑动窗口注意力）"
            },
            "hint": "按模型权重架构选择；不同架构会自动联动可用的并行度、量化与注意力约束"
        })),
        param("quant", 1, "model", "权重精度格式", "enum", "--quant", "", json!(rec_long.quant), &all_models, json!({
            "options": ["nvfp4", "fp8"],
            "optionLabels": {
                "nvfp4": "NVFP4（4-bit 混合精度 · 显存最省）",
                "fp8": "FP8（8-bit 浮点 · 更高精度）"
            },
            "hint": "需与磁盘权重格式一致；NVFP4 适合超长上下文，FP8 适合多并发与高精度场景"
        })),
        param("precision_mode", 1, "model", "权重精度模式", "enum", "--precision-mode", "SM75_PRECISION_MODE", json!("fp16_quality"), &qwen_only, json!({
            "options": ["fp16_quality", "int8_speed", "custom"],
            "optionLabels": {
                "fp16_quality": "原生无损（默认 · 关闭极速 INT8）",
                "int8_speed": "极速 INT8（一键 SM75 提速省显存）",
                "custom": "自定义"
            },
            "hint": "默认关闭极速 INT8（保持模型原生无损精度，FP8 模型使用原生 1-byte FP8 权重）；开启极速 INT8 一键联动启用 SM75 提速与省显存量化，或选择自定义分别设置各层精度"
        })),
        param("moe_top_k", 1, "model", "MoE 激活专家数 (Top-K)", "enum_int", "--moe-top-k", "SM75_MOE_TOP_K", json!(8), &qwen4_only, json!({
            "options": [4, 8, 16],
            "min": 1,
            "max": 32,
            "optionLabels": {
                "4": "4（提速 · 减半激活专家，自动开启范数校准）",
                "8": "8（默认 · 训练原生，平衡速度与质量）",
                "16": "16（提质 · 2× 激活专家，自动开启范数校准）"
            },
            "hint": "默认 8（训练原生）；选 4 提速、选 16 提质，偏离 8 时自动启用 Watch Your Norms 校准"
        })),
        param("preset", 1, "parallel", "硬件与场景预设", "enum", "--preset", "", json!("auto"), &all_models, json!({
            "options": ["auto", "long", "multi", "4xt10-peak", "2xt10", "8xt10-tp8", "8xt10-dp2tp4", "4xt10-dp2tp2", "11g", "24g"],
            "optionLabels": {
                "auto": "自动探测（按当前 GPU 拓扑最优配置）",
                "long": "长上下文优先（单请求大上下文）",
                "multi": "高并发吞吐优先（多请求并行）",
                "4xt10-peak": "4×16G 峰值配置",
                "2xt10": "2×16G 双卡配置",
                "8xt10-tp8": "8×16G 单岛 TP=8",
                "8xt10-dp2tp4": "8×16G 双岛 DP=2×TP=4",
                "4xt10-dp2tp2": "4×16G 双岛 DP=2×TP=2",
                "11g": "11G 显存紧凑配置",
                "24g": "24G 大显存配置"
            },
            "hint": "一键套用针对卡数与显存档位验证过的推荐参数组合"
        })),
        // Tier 1: Parallelism
        param("tp", 1, "parallel", "张量并行度 (TP)", "enum_int", "--tp", "", json!(rec_long.tp), &all_models, json!({
            "options": [1, 2, 4, 8],
            "hint": "单副本切分到多少张 GPU 上并行计算；须为 2 的幂且 TP × DP ≤ 可用 GPU 数"
        })),
        param("dp", 1, "parallel", "数据并行副本数 (DP)", "enum_int", "--dp", "", json!(rec_long.dp), &all_models, json!({
            "options": [1, 2, 4],
            "hint": "独立推理副本（岛）数量；8 卡多并发推荐 DP=2 × TP=4 提升总吞吐"
        })),
        param("ep", 1, "parallel", "专家并行度 (EP)", "enum_int", "--ep", "", json!(rec_long.ep), &qwen4_only, json!({
            "options": [1, 2, 4, 8],
            "hint": "仅 Qwen4 MoE 支持；将稀疏专家分散到多卡，默认自动取 min(TP, 4)"
        })),
        param("dcp", 1, "parallel", "解码上下文并行 (DCP)", "enum_int", "--dcp", "", json!(rec_long.dcp), &all_models, json!({
            "options": [1, 2, 4],
            "museLocked": 1,
            "hint": "长上下文解码阶段跨卡分片 KV 缓存；Qwen4 在 TP=4 推荐 2、TP=8 推荐 4，Muse 锁定为 1"
        })),
        param("cuda_visible_devices", 1, "parallel", "指定 GPU 卡号", "string", "--cuda-visible-devices", "", json!(rec_long.cuda_visible_devices), &all_models, json!({
            "pattern": "^[0-9]+(,[0-9]+)*$",
            "placeholder": "0,1,2,3",
            "hint": "逗号分隔的物理 GPU 编号，数量须等于 TP × DP；留空按顺序自动分配"
        })),
        // Tier 1: Context & Concurrency
        param("max_model_len", 1, "context", "最大上下文长度", "int", "--max-model-len", "", json!(rec_long.max_model_len), &all_models, json!({
            "autoValue": -1,
            "min": 1024,
            "max": 1_048_576,
            "presets": [-1, 32_768, 65_536, 131_072, 262_144],
            "hint": "-1 表示根据剩余显存自动最大化上下文长度；也可指定固定上限（tokens）"
        })),
        param("max_num_seqs", 1, "context", "最大并发序列数", "int", "--max-num-seqs", "", json!(rec_long.max_num_seqs), &all_models, json!({
            "min": 1,
            "max": 64,
            "presets": [1, 2, 4, 8, 16],
            "hint": "单副本同时活跃推理的请求上限；长文本场景选 1~2，多用户并发选 4~8"
        })),
        param("gpu_memory_utilization", 1, "context", "显存利用率上限", "float", "--gpu-memory-utilization", "", json!(rec_long.gpu_memory_utilization), &all_models, json!({
            "min": 0.50,
            "max": 0.96,
            "step": 0.01,
            "hint": "单卡分配给权重与 KV 缓存的显存占比（默认 0.90）；与其他服务共卡时可适当调低"
        })),
        // Tier 1: Speculative decoding (spec_adaptive defaults to true!)
        param("spec_method", 1, "spec", "投机解码方式", "enum", "--spec-method", "", json!(rec_long.spec_method), &all_models, json!({
            "options": ["off", "dflash2", "mtp", "dspark"],
            "museOptions": ["off", "dflash2"],
            "optionLabels": {
                "off": "关闭（标准自回归解码）",
                "dflash2": "DFlash2（外部草稿模型加速 · 无损验证）",
                "mtp": "MTP（原生多词元预测 · 无需草稿模型）",
                "dspark": "DSpark（轻量草稿加速 · Qwen3.8）"
            },
            "hint": "严格无损验证的解码加速方式；需搭配草稿模型（DFlash2/DSpark）或原生头（MTP）"
        })),
        param("draft_model", 1, "spec", "草稿模型目录", "string", "--draft-model", "", json!(""), &all_models, json!({
            "dependsOn": {"spec_method": ["dflash2", "dspark"]},
            "placeholder": "/data/models/...",
            "hint": "启用 DFlash2 或 DSpark 时指定的本地草稿模型目录路径"
        })),
        param("num_speculative_tokens", 1, "spec", "单步投机草稿词元数", "int", "--num-spec-tokens", "", json!(7), &all_models, json!({
            "min": 1,
            "max": 16,
            "dflash2Default": 7,
            "hint": "每步前瞻生成的草稿 token 数量；DFlash2 默认 7，MTP 默认 4"
        })),
        param("spec_adaptive", 1, "spec", "自适应草稿宽度验证", "bool", "--spec-adaptive", "", json!(true), &all_models, json!({
            "hint": "根据实时接受率动态调节投机步长，避免低命中文本下的无效草稿开销（默认开启）"
        })),
        // Tier 2: KV & Multi-tier Cache
        param("kv_cache_dtype", 2, "cache", "KV 缓存精度格式", "enum", "--kv-cache-dtype", "", json!("fp8"), &all_models, json!({
            "options": ["fp8", "nvfp4", "fp16"],
            "qwen38Options": ["fp8", "fp16"],
            "optionLabels": {
                "fp8": "FP8（默认 · 兼顾容量与无损级精度）",
                "nvfp4": "NVFP4（超长上下文 · 显存占用再减半）",
                "fp16": "FP16（全精度 · 显存占用翻倍）"
            },
            "hint": "默认 FP8；Qwen4 在 TP≥2 可选 NVFP4 进一步扩大上下文池，Qwen3.8 支持 FP8 / FP16"
        })),
        param("prefix_caching", 2, "cache", "前缀缓存复用 (APC)", "bool", "--enable-prefix-caching", "", json!(true), &all_models, json!({
            "hint": "自动复用多轮对话与系统提示词的公共前缀 KV，大幅缩短首字延迟 (TTFT)"
        })),
        param("muse_radix_slots", 2, "cache", "滑动窗口前缀快照槽位 (Muse)", "int", "--muse-radix-slots", "SM75_MUSE_RADIX_SLOTS", json!(0), &muse_only, json!({
            "min": 0,
            "max": 16,
            "hint": "0 = 关闭，1..=16 启用同岛 Radix SWA-2048 快照复用以加速多轮前缀命中"
        })),
        param("kv_offload_mode", 2, "cache", "L2 主机内存 KV 卸载策略", "enum", "--kv-offloading-size", "SM75_KV_OFFLOAD_MODE", json!("auto"), &all_models, json!({
            "options": ["auto", "manual", "off"],
            "optionLabels": {
                "auto": "自动（推荐 · 惰性 0 B 启动，主机内存充裕且无倒挂时自动激活 L2）",
                "manual": "手动指定配额（自定义主机内存上限 GiB）",
                "off": "关闭（仅使用显存 KV 与可选 SSD）"
            },
            "hint": "auto 模式下主机内存不足 1.1× 显存 KV 池时自动关闭，彻底消除容量倒挂告警"
        })),
        param("kv_cpu_offload_gb", 2, "cache", "L2 主机内存 KV 卸载配额 (GiB)", "float", "--kv-offloading-size", "SM75_KV_OFFLOADING_SIZE", json!(rec_long.kv_cpu_offload_gb), &all_models, json!({
            "min": 0,
            "max": 512,
            "default": 16,
            "presets": [0, 16, 32, 64, 128],
            "hint": "手动指定锁页主机内存二级 KV 缓存池容量（GiB）；仅在手动模式下生效，0 表示关闭"
        })),
        param("ssd_cache_enabled", 2, "cache", "启用 SSD 前缀缓存 (L3)", "bool", "", "", json!(false), &all_models, json!({
            "defaultOff": true,
            "hint": "默认关闭；开启后将超长前缀 KV 持久化至本地 NVMe SSD 跨请求复用，关闭时保留目录配置但不生效"
        })),
        param("ssd_cache_dir", 2, "cache", "SSD 前缀缓存目录", "string", "--ssd-cache-dir", "", json!(""), &all_models, json!({
            "defaultOff": true,
            "placeholder": "/var/cache/sm75-ssd",
            "hint": "本地 NVMe SSD 缓存目录路径（仅在启用 SSD 前缀缓存后向引擎传递）"
        })),
        param("ssd_cache_max_gb", 2, "cache", "SSD 缓存磁盘配额 (GiB)", "int", "--ssd-cache-max-gb", "", json!(256), &all_models, json!({
            "min": 1,
            "max": 16384,
            "hint": "SSD 前缀缓存允许占用的最大磁盘容量（GiB），超出后按 LRU 自动淘汰"
        })),
        param("ssd_cache_interval_tokens", 2, "cache", "SSD 检查点写入间隔 (tokens)", "int", "--ssd-cache-interval-tokens", "", json!(98_304), &all_models, json!({
            "min": 1024,
            "max": 1_048_576,
            "hint": "每间隔多少 tokens 写入磁盘一次前缀检查点，越小命中粒度越细但磁盘写入越多"
        })),
        param("pool3_max_slots", 2, "cache", "递归状态显存检查点槽位 (GDN)", "int_optional", "--pool3-max-slots", "", json!(null), &qwen_only, json!({
            "min": 0,
            "max": 64,
            "hint": "线性注意力递归状态在显存中保留的检查点槽位上限（0..=64，留空自动推导）"
        })),
        param("pool3_host_spill_slots", 2, "cache", "递归状态主机溢出槽位 (GDN)", "int_optional", "--pool3-host-spill-slots", "", json!(null), &qwen_only, json!({
            "min": 0,
            "max": 1024,
            "hint": "显存检查点满时溢出至主机内存的递归状态槽位上限（留空按主机内存自动缩放）"
        })),
        param("enable_premix_l2", 2, "cache", "递归状态主机内存缓存 (L2)", "bool", "--enable-premix-l2", "", json!(true), &qwen_only, json!({
            "hint": "开启后使用锁页主机内存分级缓存线性注意力递归状态，提高长对话回溯命中率"
        })),
        param("l2_state_max_slots", 2, "cache", "递归状态主机缓存槽位上限 (L2)", "int_optional", "--l2-state-max-slots", "", json!(null), &qwen_only, json!({
            "min": 1,
            "max": 4096,
            "hint": "主机内存 L2 递归状态缓存的最大槽位数（留空按安全可用内存自动推导）"
        })),
        // Tier 2: Multimodal
        param("vision_mode", 2, "multimodal", "视觉编码器驻留模式", "enum", "--vision-mode", "", json!("ephemeral"), &all_models, json!({
            "options": ["ephemeral", "resident", "off"],
            "optionLabels": {
                "ephemeral": "按需加载（推荐 · 无图像请求时占 0 显存）",
                "resident": "常驻显存（多图高频请求零切换延迟）",
                "off": "关闭视觉（纯文本模式，节省显存）"
            },
            "hint": "控制多模态视觉编码器（ViT）显存驻留策略；默认 ephemeral 兼顾多模态与显存利用率"
        })),
        param("max_images_per_prompt", 2, "multimodal", "单请求最大图片数", "int", "--max-images-per-prompt", "", json!(rec_long.max_images_per_prompt), &all_models, json!({
            "min": 1,
            "max": 128,
            "hint": "单条多模态请求允许传入的图片数量上限"
        })),
        param("max_videos_per_prompt", 2, "multimodal", "单请求最大视频数", "int", "--max-videos-per-prompt", "", json!(rec_long.max_videos_per_prompt), &all_models, json!({
            "min": 0,
            "max": 8,
            "hint": "单条请求允许传入的视频数量上限（0 表示禁用视频输入）"
        })),
        param("video_fps", 2, "multimodal", "视频抽帧帧率 (FPS)", "float", "--video-fps", "", json!(rec_long.video_fps), &qwen_only, json!({
            "min": 0.25,
            "max": 8.0,
            "step": 0.25,
            "hint": "视频理解时每秒抽取的帧数；越高细节越丰富但消耗的视觉 token 越多"
        })),
        param("video_max_frames", 2, "multimodal", "单视频最大采样帧数", "int", "--video-max-frames", "", json!(rec_long.video_max_frames), &qwen_only, json!({
            "min": 4,
            "max": 128,
            "hint": "单个视频抽帧总数上限，防止超长视频撑爆上下文窗口"
        })),
        param("image_embed_cache_mb", 2, "multimodal", "图像特征缓存上限 (MiB)", "int", "--image-embed-cache-mb", "", json!(2048), &all_models, json!({
            "min": 0,
            "max": 32_768,
            "hint": "多轮对话重复引用同一张图片时复用视觉特征的缓存大小（0 禁用）"
        })),
        param("image_decode_concurrency", 2, "multimodal", "多图并发解码线程数", "int", "--image-decode-concurrency", "", json!(DEFAULT_IMAGE_DECODE_CONCURRENCY), &all_models, json!({
            "min": 1,
            "max": 64,
            "hint": "批量图片请求在 CPU 端并行解码预处理的工作线程数"
        })),
        param("image_allowed_hosts", 2, "multimodal", "远程图片域名白名单", "string", "--image-allowed-hosts", "", json!(""), &all_models, json!({
            "placeholder": "留空禁止外网抓图",
            "hint": "逗号分隔允许引擎拉取远程图片 URL 的主机名；留空仅接受内联 Base64/本地附件"
        })),
        // Tier 2: Fast Load & Memory
        param("pack_cache_mode", 2, "loading", "权重缓存模式", "enum", "--pack-cache-mode", "", json!("auto"), &all_models, json!({
            "options": ["auto", "readonly", "off", "rebuild"],
            "optionLabels": {
                "auto": "自动（命中快速加载，未命中自动生成）",
                "readonly": "只读（仅复用已有缓存，不写入磁盘）",
                "off": "关闭（每次直接加载原始 Safetensors）",
                "rebuild": "强制重建（覆盖刷新权重缓存）"
            },
            "hint": "预重排二进制权重缓存可将模型切换与冷启耗时降至数秒级"
        })),
        param("pack_cache_dir", 2, "loading", "权重缓存目录", "string", "--pack-cache-dir", "", json!(DEFAULT_PACK_CACHE_DIR), &all_models, json!({
            "hint": "存放预重排权重缓存文件的本地目录（建议位于高速 NVMe 分区）"
        })),
        param("pack_cache_max_gb", 2, "loading", "权重缓存容量上限 (GiB)", "int", "--pack-cache-max-gb", "", json!(0), &all_models, json!({
            "min": 0,
            "max": 16_384,
            "presets": [0, 50, 100, 200],
            "hint": "0 = 不限制，>0 时按最久未用指纹组自动淘汰并保护当前模型"
        })),
        param("pack_read_threads", 2, "loading", "权重缓存并发读线程数", "int", "--pack-read-threads", "", json!(4), &all_models, json!({
            "min": 1,
            "max": 32,
            "hint": "并行读取权重缓存文件的 IO 线程数（NVMe 建议 4~8）"
        })),
        param("pack_async_commit", 2, "loading", "权重缓存后台异步写入", "bool", "--pack-async-commit", "", json!(true), &all_models, json!({
            "hint": "首次冷加载生成权重缓存时在后台异步写入磁盘，不阻塞服务就绪"
        })),
        param("load_prefetch_budget_gb", 2, "loading", "权重加载预取内存预算 (GiB)", "int", "--load-prefetch-budget-gb", "", json!(4), &all_models, json!({
            "min": 1,
            "max": 64,
            "hint": "冷加载时后台流式预读权重分片允许占用的主机内存上限"
        })),
        param("ple_ram_mode", 2, "loading", "大词表内存驻留策略 (PLE)", "enum", "--ple-ram-mode", "", json!("auto"), &qwen4_only, json!({
            "options": ["auto", "ram", "mmap"],
            "optionLabels": {
                "auto": "自动（内存充裕时常驻 RAM）",
                "ram": "常驻内存（消除磁盘缺页抖动）",
                "mmap": "内存映射（节省常驻主机内存）"
            },
            "hint": "仅 Qwen4 支持；控制超大词表嵌入在主机内存中的加载方式"
        })),
        param("host_malloc_trim_secs", 2, "loading", "主机堆内存周期回收 (秒)", "int", "--host-malloc-trim-secs", "", json!(0), &all_models, json!({
            "min": 0,
            "max": 3600,
            "hint": "周期性归还空闲主机堆内存的间隔秒数（0 表示仅加载完成后回收一次）"
        })),
        param("aot_lib_path", 3, "loading", "AOT 加速内核库路径", "string", "--aot-lib-path", "", json!(""), &all_models, json!({
            "placeholder": "留空使用内置默认内核库",
            "hint": "高级覆盖：自定义 libvllm_sm75_aot.so 动态库路径"
        })),
        param("humming_lib_path", 3, "loading", "Humming 低比特内核库路径", "string", "--humming-lib-path", "", json!(""), &all_models, json!({
            "placeholder": "留空使用内置默认内核库",
            "hint": "高级覆盖：自定义 libhumming_sm75_aot.so 动态库路径"
        })),
        // Tier 3: Operators, Precision & Promoted C-701 Tuning
        param("dense_quant", 3, "operators", "稠密层在线量化模式", "enum", "--dense-quant", "", json!("fp16"), &qwen_only, json!({
            "options": ["fp16", "int8-group128", "w8a16"],
            "optionLabels": {
                "fp16": "原生无损（默认 · FP8 原生 / 稠密 FP16）",
                "int8-group128": "int8-group128（SM75 推荐 · 提速并显著省显存）",
                "w8a16": "w8a16（权重量化 · 省显存）"
            },
            "hint": "默认原生无损（FP8 模型保持原生 1-byte 权重）；SM75 提速/省显存可选 int8-group128"
        })),
        param("lm_head_quant", 3, "operators", "输出头量化模式 (LM Head)", "enum", "--lm-head-quant", "", json!("fp16"), &qwen_only, json!({
            "options": ["fp16", "w8a16", "int8-group128"],
            "optionLabels": {
                "fp16": "fp16（默认 · 原生无损）",
                "w8a16": "w8a16（SM75 推荐 · 显存减半且高精度）",
                "int8-group128": "int8-group128（分组量化）"
            },
            "hint": "默认 fp16 原生无损；SM75 省显存可选 w8a16（显存减半且高精度）"
        })),
        param("prefill_ar_dtype", 3, "operators", "预填跨卡通信精度", "enum", "--prefill-ar-dtype", "SM75_PREFILL_AR_DTYPE", json!("fp16"), &qwen_only, json!({
            "options": ["fp16", "int8"],
            "optionLabels": {
                "fp16": "fp16（默认 · 严格无损通信）",
                "int8": "int8（极速 INT8 · 传输流量减半 48.4%）"
            },
            "hint": "控制多卡预填充阶段集合通信精度；默认 fp16 严格无损，极速 INT8 下自动启用 int8-g128 压缩并保持 FP32 平衡树归约"
        })),
        param("qsa_indexer_dtype", 3, "operators", "稀疏索引缓存精度", "enum", "--qsa-indexer-dtype", "SM75_QSA_INDEXER_DTYPE", json!("fp16"), &qwen4_only, json!({
            "options": ["fp16", "int8"],
            "optionLabels": {
                "fp16": "fp16（默认 · 256B/块无损）",
                "int8": "int8（极速 INT8 · 132B 页内 SoA + 130-TOPS）"
            },
            "hint": "仅 Qwen4 稀疏索引缓存生效；极速 INT8 下单块体积减半（+10.7%～+17.5% KV 池容量）且与 FP16 持久化缓存物理隔离"
        })),
        param("moe_prefill_accum", 3, "operators", "MoE 预填充累加精度", "enum", "--moe-prefill-accum", "SM75_MOE_PREFILL_ACCUM", json!("auto"), &qwen4_only, json!({
            "options": ["auto", "fp32", "fp16_prescaled"],
            "optionLabels": {
                "auto": "自动（FP8 极速自动提速 · NVFP4 与质量模式保 fp32）",
                "fp32": "fp32（严格无损精确累加）",
                "fp16_prescaled": "fp16_prescaled（2× HMMA 精确预缩放提速）"
            },
            "hint": "仅 Qwen4 MoE 生效；auto 在 FP8 极速模式下启用 1/512 精确预缩放提速，原生无损模式与 NVFP4 保持精确 fp32"
        })),
        param("int8_sqnr_min_db", 3, "operators", "INT8 量化信噪比保护阈值 (dB)", "float", "--int8-sqnr-min-db", "", json!(35.0), &qwen_only, json!({
            "min": 20.0,
            "max": 60.0,
            "hint": "启用 INT8 分组量化时，低于此 SQNR 门限的敏感张量自动回退 FP16 保护精度"
        })),
        param("prefill_chunk_mode", 3, "operators", "预填充块大小模式", "enum", "--prefill-chunk-12k", "", json!(rec_long.prefill_chunk_mode), &all_models, json!({
            "options": ["auto", "12288", "5120"],
            "museLocked": "locked_2048",
            "optionLabels": {
                "auto": "自动（按显存与拓扑推导最优分块）",
                "12288": "12288 tokens（高吞吐大分块）",
                "5120": "5120 tokens（省显存中小分块）",
                "locked_2048": "2048 tokens（Muse 滑动窗口锁定）"
            },
            "hint": "单次分块预填充处理的 token 规模；4×16G 自动使用 12288，Muse 锁定为 2048"
        })),
        param("max_num_batched_tokens", 3, "operators", "单步最大批处理 Token 数", "int_optional", "--max-num-batched-tokens", "", json!(rec_long.max_num_batched_tokens), &all_models, json!({
            "museMax": 2048,
            "hint": "单步调度批处理的最大 token 预算（留空按预填充块大小模式自动解析）"
        })),
        param("long_prefill_token_threshold", 3, "operators", "长预填充切分阈值", "int", "--long-prefill-token-threshold", "", json!(rec_long.long_prefill_token_threshold), &all_models, json!({
            "min": 0,
            "max": 65536,
            "hint": "多并发时超过此长度的提示词将切分调度以避免阻塞正在解码的请求（单并发自动 0）"
        })),
        param("prefill_ws_mb", 3, "operators", "预填充显存工作区 (MiB)", "string", "--prefill-ws-mb", "", json!("auto"), &all_models, json!({
            "placeholder": "auto",
            "hint": "预填充临时激活缓冲区大小（auto 或 MiB 整数，留 auto 按分块大小自动匹配）"
        })),
        param("dual_fp16_cache", 3, "operators", "预填充双份 FP16 权重缓存", "enum", "--dual-fp16-cache", "", json!("auto"), &qwen4_only, json!({
            "options": ["auto", "on", "off"],
            "optionLabels": {"auto": "自动", "on": "强制开启", "off": "强制关闭"},
            "hint": "显存充裕时缓存无损 FP16 权重副本以加速长提示词预填充"
        })),
        param("fp8_half_ring", 3, "operators", "FP8 稠密权重半精度环形缓存", "enum", "--fp8-half-ring", "SM75_FP8_HALF_RING", json!("auto"), &all_models, json!({
            "options": ["auto", "on", "off"],
            "optionLabels": {
                "auto": "自动（启用原生 FP8 稠密权重时激活 4 槽半精度环形缓存）",
                "on": "强制开启（4 槽 LRU 半精度环形缓存）",
                "off": "关闭（零额外显存占用）"
            },
            "hint": "当模型使用原生 FP8 稠密权重时自动激活 4 槽 LRU FP8→FP16 半精度环形缓存以加速预填充；关闭或非 FP8 权重时零显存开销"
        })),
        param("skinny_moe_nvfp4", 3, "operators", "轻量 MoE NVFP4 快速内核", "enum", "--skinny-moe-nvfp4", "", json!("auto"), &qwen4_only, json!({
            "options": ["auto", "on", "off"],
            "optionLabels": {"auto": "自动", "on": "强制开启", "off": "强制关闭"},
            "hint": "针对小批量解码优化的 MoE NVFP4 向量化双布局内核（大显存自动开启）"
        })),
        param("prefill_pingpong", 3, "operators", "预填充双流通信计算重叠", "enum", "--prefill-pingpong", "", json!("auto"), &all_models, json!({
            "options": ["auto", "on", "off"],
            "optionLabels": {"auto": "自动（TP>1 开启）", "on": "强制开启", "off": "强制关闭"},
            "hint": "将预填充微批拆分为双流交替执行，隐藏多卡通信开销"
        })),
        param("qsa_bq2_min_vis", 3, "operators", "稀疏注意力精细分块阈值 (QSA)", "int_optional", "--qsa-bq2-min-vis", "", json!(null), &qwen4_only, json!({
            "min": 0,
            "max": 1_048_576,
            "hint": "稀疏注意力切换到更细查询分块的最小可见上下文长度（留空/0 为关闭）"
        })),
        param("moe_nvfp4_2cta", 3, "operators", "MoE NVFP4 双 CTA 融合预填充核", "enum", "--moe-nvfp4-2cta", "", json!("auto"), &qwen4_only, json!({
            "options": ["auto", "on", "off"],
            "optionLabels": {"auto": "自动", "on": "强制开启", "off": "强制关闭"},
            "hint": "NVFP4 MoE 预填充阶段双协作线程阵列 FP32 累加融合内核策略"
        })),
        param("idle_coalesce_ms", 3, "operators", "空闲突发请求微批合并等待 (ms)", "int_optional", "--idle-coalesce-ms", "", json!(null), &all_models, json!({
            "min": 0,
            "max": 500,
            "hint": "引擎空闲时短暂停留合并同时到达的请求（单并发自动 0ms，多并发默认 10ms）"
        })),
        param("packed_prefill_enabled", 3, "operators", "并发预填充合并批处理", "enum", "--packed-prefill-wait-ms", "", json!("auto"), &all_models, json!({
            "options": ["auto", "on", "off"],
            "optionLabels": {"auto": "自动", "on": "强制开启", "off": "关闭"},
            "hint": "将并发到达的多个短提示词打包在同一批预填充中执行以提升吞吐"
        })),
        param("packed_prefill_wait_ms", 3, "operators", "合并预填充攒批等待上限 (ms)", "int", "--packed-prefill-wait-ms", "", json!(DEFAULT_PACKED_PREFILL_WAIT_MS), &all_models, json!({
            "min": 0,
            "max": 2000,
            "hint": "并发预填充合并攒批的最长等待毫秒数（0 表示不等待/关闭）"
        })),
        param("packed_prefill_min_decode", 3, "operators", "触发合并预填充最小解码数", "int", "--packed-prefill-min-decode", "", json!(DEFAULT_PACKED_PREFILL_MIN_DECODE), &all_models, json!({
            "min": 1,
            "max": 64,
            "hint": "活跃解码序列数达到该值时启用并发预填充合并"
        })),
        param("packed_prefill_max_batch", 3, "operators", "单次合并预填充最大请求数", "int", "--packed-prefill-max-batch", "", json!(DEFAULT_PACKED_PREFILL_MAX_BATCH), &all_models, json!({
            "min": 1,
            "max": 32,
            "hint": "单次合并预填充批处理允许打包的最大请求数"
        })),
        param("packed_prefill_max_tokens", 3, "operators", "单次合并预填充最大 Token 数", "int", "--packed-prefill-max-tokens", "", json!(DEFAULT_PACKED_PREFILL_MAX_TOKENS), &all_models, json!({
            "min": 256,
            "max": 65536,
            "hint": "单次合并预填充批处理的总 token 上限"
        })),
        param("packed_prefill_min_len", 3, "operators", "参与合并预填充最小提示长度", "int", "--packed-prefill-min-len", "", json!(DEFAULT_PACKED_PREFILL_MIN_LEN), &all_models, json!({
            "min": 1,
            "max": 16384,
            "hint": "提示词 token 数达到该值才参与合并预填充攒批"
        })),
        param("dp_max_queued_token_imbalance", 3, "operators", "数据并行队列不均衡阈值 (DP)", "int_optional", "--dp-max-queued-token-imbalance", "", json!(DEFAULT_DP_MAX_QUEUED_TOKEN_IMBALANCE), &all_models, json!({
            "min": 0,
            "max": 1_048_576,
            "hint": "多副本 DP 路由时排队 token 差值熔断保护阈值（0 或留空关闭）"
        })),
        param("disable_cuda_graph", 3, "operators", "禁用 CUDA Graph 捕获", "bool", "--disable-cuda-graph", "", json!(false), &all_models, json!({
            "hint": "仅排障时开启；禁用后会显著降低小批量解码速度"
        })),
        param("cuda_graph_capture_sizes", 3, "operators", "CUDA Graph 预捕获批大小列表", "string", "--cuda-graph-capture-sizes", "", json!(""), &all_models, json!({
            "placeholder": "留空自动（如 1,2,4,8）",
            "hint": "逗号分隔需预捕获 CUDA Graph 的批大小列表，留空按 2 的幂自动生成"
        })),
        param("profile_layers", 3, "operators", "逐层性能剖析 (CUDA Event)", "bool", "--profile-layers", "", json!(false), &all_models, json!({
            "hint": "开启后记录逐层微秒级耗时日志用于内核性能调优（生产环境保持关闭）"
        })),
        // Tier 3: Collectives & Server
        param("p2p_dma_mode", 3, "comm", "多卡 P2P / DMA 传输模式", "enum", "--p2p-dma-mode", "", json!("auto"), &all_models, json!({
            "options": ["auto", "on", "off", "pinned", "direct"],
            "optionLabels": {
                "auto": "自动（按 PCIe 拓扑探测最优无损路径）",
                "on": "启用 P2P DMA",
                "off": "关闭（使用标准 NCCL）",
                "pinned": "主机锁页中转 (Pinned)",
                "direct": "直连显存 P2P (Direct)"
            },
            "hint": "多卡无损 FP16 通信的数据搬运策略，默认 auto 自动适配硬件拓扑"
        })),
        param("prefill_ar_route", 3, "comm", "无损 AllReduce 集合通信路由", "enum", "--prefill-ar-route", "", json!("auto"), &all_models, json!({
            "options": ["auto", "nccl", "direct_p2p", "hier_p2p", "host_pinned_async", "host_pinned_pipelined"],
            "losslessOnly": true,
            "optionLabels": {
                "auto": "自动（拓扑感知无损路由）",
                "nccl": "NCCL 原生集合通信",
                "direct_p2p": "全互联直连 P2P",
                "hier_p2p": "分层 PCIe Switch P2P",
                "host_pinned_async": "主机锁页异步中转",
                "host_pinned_pipelined": "主机锁页流水线中转"
            },
            "hint": "预填充阶段多卡规约通信路径（严格无损 FP16，禁用任何有损压缩）"
        })),
        param("prefill_hc_sp", 3, "comm", "超连接序列并行加速", "enum", "--prefill-hc-sp", "", json!("auto"), &qwen4_only, json!({
            "options": ["auto", "on", "off"],
            "optionLabels": {"auto": "自动", "on": "强制开启", "off": "强制关闭"},
            "hint": "仅 Qwen4 支持；预填充阶段超连接序列并行通信优化策略"
        })),
        param("pix_group_size", 3, "comm", "PCIe 同域互联卡组大小 (PIX)", "int_optional", "--pix-group-size", "", json!(null), &all_models, json!({
            "min": 1,
            "max": 8,
            "hint": "同一 PCIe 交换域内的 GPU 数量覆盖（留空由拓扑自动探测）"
        })),
        param("dp_kv_p2p", 3, "comm", "跨 DP 岛 KV P2P 传输", "enum", "--dp-kv-p2p", "SM75_DP_KV_P2P", json!("auto"), &all_models, json!({
            "options": ["auto", "off", "on"],
            "optionLabels": {
                "auto": "自动（仅 DP>1 且单交换机 PIX 互联时激活，其余走共享 L2 内存池）",
                "off": "关闭（跨岛复用仅走共享主机内存 L2）",
                "on": "强制开启（DP>1 分块 P2P 传输，带解码 ITL 保护）"
            },
            "hint": "仅在 DP > 1 多岛部署时生效；X299/双路 SYS 拓扑下自动回退共享 L2 主机内存"
        })),
        param("request_timeout_secs", 3, "comm", "单请求超时上限 (秒)", "int", "--request-timeout-secs", "", json!(0), &all_models, json!({
            "min": 0,
            "max": 86_400,
            "hint": "0 表示不限时长（推荐，支持超长上下文预填充与深度推理）"
        })),
        param("max_body_bytes", 3, "comm", "HTTP 请求体大小上限 (字节)", "int", "--max-body-bytes", "", json!(DEFAULT_MAX_BODY_BYTES), &all_models, json!({
            "min": 1_048_576,
            "max": 2_147_483_648_u64,
            "hint": "推理服务接受的单次 HTTP 请求体上限（默认 256 MiB，满足多图/视频请求）"
        })),
        param("worker_spin_us", 3, "comm", "调度线程空闲自旋等待 (μs)", "int", "--worker-spin-us", "", json!(DEFAULT_WORKER_SPIN_US), &all_models, json!({
            "min": 0,
            "max": 10_000,
            "hint": "GPU 工作线程休眠前短自旋微秒数（默认 50 μs，平衡低延迟与空闲 P8 降频）"
        })),
        param("toolcall_parser", 3, "comm", "工具调用解析器", "string", "--parser", "", json!(""), &all_models, json!({
            "placeholder": "auto",
            "hint": "留空按架构自动匹配（qwen4 / qwen3-coder / muse_glimmer）"
        })),
        param("toolcall_forward_unknown", 3, "comm", "透传未声明工具调用", "bool", "--toolcall-forward-unknown", "", json!(DEFAULT_TOOLCALL_FORWARD_UNKNOWN), &all_models, json!({
            "hint": "开启后模型输出未在 tools 列表中声明的工具名时仍原样透传，兼容动态工具流"
        })),
        param("toolcall_compat_mode", 3, "comm", "工具调用多方言兼容解析", "bool", "--toolcall-compat-mode", "", json!(DEFAULT_TOOLCALL_COMPAT_MODE), &all_models, json!({
            "hint": "自动兼容多种模型工具调用标签与 JSON 格式，降低智能体解析失败率"
        })),
        param("power_mode", 3, "comm", "GPU 电源管理模式", "enum", "", "POWER_MODE", json!("pstate"), &all_models, json!({
            "options": ["pstate", "off"],
            "optionLabels": {
                "pstate": "P-State 智能空闲降频（推荐 · 自动切换 P0/P8 省电）",
                "off": "关闭电源管理"
            },
            "hint": "空闲时自动降频至 P8 节能降温，有请求到达时毫秒级唤醒至 P0 满频"
        })),
        param("pstate_idle_secs", 3, "comm", "P8 空闲降频等待时长 (秒)", "int", "", "PSTATE_IDLE_TIMEOUT", json!(DEFAULT_PSTATE_IDLE_SECS), &all_models, json!({
            "min": 1,
            "max": 86_400,
            "hint": "无活跃推理请求持续超过该秒数后切入 P8 节能状态（默认 30 秒）"
        })),
        // Tier 3: Expert Passthrough
        param("extra_args", 3, "expert", "附加启动参数 (CLI)", "string_array", "", "", json!([]), &all_models, json!({
            "forbiddenFlags": ["--api-key"],
            "hint": "专家透传 CLI 参数数组；严禁覆盖由控制台统一托管的 --api-key"
        })),
        param("extra_env", 3, "expert", "附加环境变量", "string_map", "", "", json!({}), &all_models, json!({
            "losslessArGuard": true,
            "hint": "专家透传环境变量键值对；自动拦截有损通信压缩与 VLLM_API_KEY 覆写"
        })),
    ];

    let core_descriptors = canonical_tuning_descriptors();
    let core_descriptor_count = core_descriptors.len();

    json!({
        "schemaVersion": TUNING_SCHEMA_VERSION,
        "schemaHash": SCHEMA_HASH,
        "coreDescriptorCount": core_descriptor_count,
        "canonicalDescriptors": core_descriptors,
        "arch": arch,
        "hardware": {
            "gpuCount": gpu_count,
            "perGpuMiB": per_gpu_mib,
            "vramTier": tier,
            "hostRamGiB": round_clean_f64(host_ram_gib, 1),
        },
        "presets": {
            "4xT10": &p_4xt10,
            "4xt10-peak": &p_4xt10,
            "2xT10": &p_2xt10,
            "2xt10": &p_2xt10,
            "8xT10": &p_8xt10_tp8,
            "8xT10-tp8": &p_8xt10_tp8,
            "8xt10-tp8": &p_8xt10_tp8,
            "8xT10-dp2tp4": &p_8xt10_dp2tp4,
            "8xt10-dp2tp4": &p_8xt10_dp2tp4,
            "4xT10-dp2tp2": &p_4xt10_dp2tp2,
            "4xt10-dp2tp2": &p_4xt10_dp2tp2,
            "24G": &p_24g,
            "24g": &p_24g,
            "11G": &p_11g,
            "11g": &p_11g,
            "recommendedLong": &rec_long,
            "recommendedMulti": &rec_multi,
        },
        "tiers": [
            {"tier": 1, "id": "basic", "title": "基础运行", "defaultExpanded": true},
            {"tier": 2, "id": "cache_media_load", "title": "缓存 · 多模态 · 加载", "defaultExpanded": true},
            {"tier": 3, "id": "advanced", "title": "高级算子与通信", "defaultExpanded": false},
        ],
        "parameters": parameters,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_legacy_profile_upgrades_default_5120_and_preserves_explicit_overrides() {
        // 1. Legacy v0.2.1 profile with default `--max-num-batched-tokens 5120` & `--prefill-ws-mb 512`
        //    and no explicit `prefillChunkMode` -> upgraded to auto (`None` / `"auto"`).
        let legacy_default = json!({
            "id": "qwen4-35b-a3b-long",
            "name": "Qwen4 Legacy",
            "modelFamily": "qwen4",
            "format": "nvfp4",
            "args": [
                "/models/Qwen4-35B-A3B-NVFP4",
                "--tp", "4",
                "--max-num-batched-tokens", "5120",
                "--prefill-ws-mb", "512"
            ]
        });
        let migrated = parse_legacy_profile(&legacy_default).expect("migrate legacy default");
        assert_eq!(migrated.rt_config.prefill_chunk_mode, "auto");
        assert_eq!(migrated.rt_config.max_num_batched_tokens, None);
        assert_eq!(migrated.rt_config.prefill_ws_mb, "auto");
        assert_eq!(migrated.rt_config.dense_quant, "fp16");
        assert_eq!(migrated.rt_config.lm_head_quant, "fp16");

        // Confirm upgraded profile resolves to hardware-optimal 12288 / 800 MiB on 4xT10,
        // and on 2xT10 tightens to 2048 / 256 MiB under default fp16/fp16 (~1.55 GiB KV < 2 GiB),
        // while opt-in int8-group128/w8a16 restores 5120 / 512 MiB.
        let hw4 = hardware_profile_from_summary(4, Some(16_384), false, Some(64.0));
        let eff4 = rt_config_to_effective(&migrated.rt_config, &hw4, 8000).expect("eff 4xT10");
        assert_eq!(eff4.prefill_chunk_tokens, 12_288);
        assert_eq!(eff4.prefill_ws_mb, 800);

        let mut cfg2 = migrated.rt_config.clone();
        cfg2.tp = 2;
        cfg2.ep = 2;
        cfg2.dcp = 1;
        let hw2 = hardware_profile_from_summary(2, Some(16_384), false, Some(64.0));
        let eff2 = rt_config_to_effective(&cfg2, &hw2, 8000).expect("eff 2xT10 fp16");
        assert_eq!(eff2.prefill_chunk_tokens, 2_048);
        assert_eq!(eff2.prefill_ws_mb, 256);

        let mut cfg2_int8 = cfg2.clone();
        cfg2_int8.precision_mode = "int8_speed".to_string();
        cfg2_int8.dense_quant = "int8-group128".to_string();
        cfg2_int8.lm_head_quant = "w8a16".to_string();
        let eff2_int8 = rt_config_to_effective(&cfg2_int8, &hw2, 8000).expect("eff 2xT10 int8");
        assert_eq!(eff2_int8.precision_mode, PrecisionMode::Int8Speed);
        assert_eq!(eff2_int8.prefill_chunk_tokens, 5_120);
        assert_eq!(eff2_int8.prefill_ws_mb, 512);

        // 2. Explicit `prefillChunkMode: "5120"` MUST preserve 5120 and 512 MiB.
        let explicit_5120 = json!({
            "id": "custom-pinned-5k",
            "name": "Pinned 5K",
            "modelFamily": "qwen4",
            "format": "nvfp4",
            "prefillChunkMode": "5120",
            "args": [
                "/models/Qwen4-35B-A3B-NVFP4",
                "--tp", "4",
                "--max-num-batched-tokens", "5120",
                "--prefill-ws-mb", "512"
            ]
        });
        let pinned = parse_legacy_profile(&explicit_5120).expect("migrate explicit 5120");
        assert_eq!(pinned.rt_config.prefill_chunk_mode, "5120");
        assert_eq!(pinned.rt_config.max_num_batched_tokens, Some(5120));
        assert_eq!(pinned.rt_config.prefill_ws_mb, "512");

        // 3. Non-5120 custom value (`8192` / `768`) with `prefillChunkMode: "auto"` MUST be preserved.
        let custom_8192 = json!({
            "id": "custom-8k",
            "name": "Custom 8K",
            "modelFamily": "qwen4",
            "format": "nvfp4",
            "prefillChunkMode": "auto",
            "args": [
                "/models/Qwen4-35B-A3B-NVFP4",
                "--tp", "4",
                "--max-num-batched-tokens", "8192",
                "--prefill-ws-mb", "768"
            ]
        });
        let custom = parse_legacy_profile(&custom_8192).expect("migrate custom 8192");
        assert_eq!(custom.rt_config.prefill_chunk_mode, "auto");
        assert_eq!(custom.rt_config.max_num_batched_tokens, Some(8192));
        assert_eq!(custom.rt_config.prefill_ws_mb, "768");

        // 3b. Custom non-5120 batched tokens (`8192`) paired with explicit `--prefill-ws-mb 512`
        //     MUST preserve `512` rather than upgrading it to `"auto"`.
        let custom_8192_ws512 = json!({
            "id": "custom-8k-ws512",
            "name": "Custom 8K WS512",
            "modelFamily": "qwen4",
            "format": "nvfp4",
            "prefillChunkMode": "auto",
            "args": [
                "/models/Qwen4-35B-A3B-NVFP4",
                "--tp", "4",
                "--max-num-batched-tokens", "8192",
                "--prefill-ws-mb", "512"
            ]
        });
        let custom_ws512 =
            parse_legacy_profile(&custom_8192_ws512).expect("migrate custom 8192 ws 512");
        assert_eq!(custom_ws512.rt_config.max_num_batched_tokens, Some(8192));
        assert_eq!(custom_ws512.rt_config.prefill_ws_mb, "512");

        // 4. Muse-Glimmer remains hard-locked at 2048.
        let muse = json!({
            "id": "muse-glimmer-1.5-30b-long",
            "name": "Muse Legacy",
            "modelFamily": "muse_glimmer",
            "format": "nvfp4",
            "args": [
                "/models/Muse-Glimmer-1.5-30B-NVFP4",
                "--tp", "4",
                "--max-num-batched-tokens", "5120"
            ]
        });
        let muse_rec = parse_legacy_profile(&muse).expect("migrate muse");
        assert_eq!(muse_rec.rt_config.prefill_chunk_mode, "locked_2048");
        assert_eq!(muse_rec.rt_config.max_num_batched_tokens, Some(2048));
    }

    #[test]
    fn test_builtin_scene_profiles_canonical_order() {
        let profiles = builtin_scene_profiles(4, Some(16_384));
        let ids: Vec<&str> = profiles.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, BUILTIN_PROFILE_ORDER);
    }

    #[test]
    fn test_fp16_defaults_and_qwen38_fp8_oom_guard() {
        // 1. 4x16G built-in profiles: ALL 6 cards (including qwen38-27b-multi FP8, which now
        //    executes native 1-byte Humming FP8 weights ~6.88 GiB/GPU at TP=4) default to
        //    precision_mode=fp16_quality (INT8 Turbo OFF) and fp16/fp16.
        let profiles_4x16 = builtin_scene_profiles(4, Some(16_384));
        for p in &profiles_4x16 {
            assert_eq!(
                p.rt_config.precision_mode, "fp16_quality",
                "{} must default to precision_mode=fp16_quality on 4x16G",
                p.id
            );
            assert_eq!(
                p.rt_config.dense_quant, "fp16",
                "{} must default to dense_quant=fp16 on 4x16G",
                p.id
            );
            assert_eq!(
                p.rt_config.lm_head_quant, "fp16",
                "{} must default to lm_head_quant=fp16 on 4x16G",
                p.id
            );
        }

        // 2. 4x24G built-in profiles: all 6 cards use fp16/fp16.
        let profiles_4x24 = builtin_scene_profiles(4, Some(24_576));
        for p in &profiles_4x24 {
            assert_eq!(
                p.rt_config.dense_quant, "fp16",
                "{} must use dense_quant=fp16 on 4x24G",
                p.id
            );
            assert_eq!(
                p.rt_config.lm_head_quant, "fp16",
                "{} must use lm_head_quant=fp16 on 4x24G",
                p.id
            );
        }

        // 3. 8x16G TP=8 and DP=2xTP=4: both keep native lossless fp16/fp16 defaults.
        let mut t_tp8 = RtTuningConfig::default();
        t_tp8.arch = "qwen38".to_string();
        t_tp8.tp = Some(8);
        t_tp8.dp = Some(1);
        let q38_8x16_tp8 = rt_config_from_tuning(&t_tp8, "multi", 8, Some(16_384), "16g");
        assert_eq!(q38_8x16_tp8.quant, "fp8");
        assert_eq!(q38_8x16_tp8.tp, 8);
        assert_eq!(q38_8x16_tp8.dense_quant, "fp16");
        assert_eq!(q38_8x16_tp8.lm_head_quant, "fp16");

        let q38_8x16_dp2tp4 = recommended_rt_config("qwen38", "multi", 8, Some(16_384));
        assert_eq!(q38_8x16_dp2tp4.tp, 4);
        assert_eq!(q38_8x16_dp2tp4.dp, 2);
        assert_eq!(q38_8x16_dp2tp4.precision_mode, "fp16_quality");
        assert_eq!(q38_8x16_dp2tp4.dense_quant, "fp16");
        assert_eq!(q38_8x16_dp2tp4.lm_head_quant, "fp16");

        // 4. Native Qwen3.8-27B FP8 on 4x16G with fp16_quality resolves cleanly with ZERO OOM
        //    warning and healthy native 1-byte weight footprint (~7.2 GiB/GPU including FP16 lm_head).
        let explicit_fp16 = recommended_rt_config("qwen38", "multi", 4, Some(16_384));
        assert_eq!(explicit_fp16.precision_mode, "fp16_quality");
        assert_eq!(explicit_fp16.dense_quant, "fp16");
        assert_eq!(explicit_fp16.lm_head_quant, "fp16");
        let hw4_16 = hardware_profile_from_summary(4, Some(16_384), false, Some(64.0));
        let res_4x16 = resolve_profile_config(
            &explicit_fp16,
            &hw4_16,
            None,
            Path::new("/usr/local/bin/sm75-rt"),
            8000,
        );
        assert_eq!(res_4x16["ok"], json!(true));
        assert!(res_4x16["validationErrors"].as_array().unwrap().is_empty());
        let warns_4x16 = res_4x16["validationWarnings"].as_array().unwrap();
        assert!(
            !warns_4x16
                .iter()
                .any(|w| w.as_str().unwrap_or("").contains("Qwen3.8-27B FP8")),
            "native Qwen3.8-27B FP8 must NOT emit legacy FP16 OOM warning on 4x16G, got {warns_4x16:?}"
        );
        assert!(res_4x16["resolved"]["precision_mode"]["warning"].is_null());
        assert!(res_4x16["resolved"]["dense_quant"]["warning"].is_null());

        let hw4_24 = hardware_profile_from_summary(4, Some(24_576), false, Some(64.0));
        let res_4x24 = resolve_profile_config(
            &explicit_fp16,
            &hw4_24,
            None,
            Path::new("/usr/local/bin/sm75-rt"),
            8000,
        );
        assert_eq!(res_4x24["ok"], json!(true));
        assert!(res_4x24["resolved"]["precision_mode"]["warning"].is_null());
        assert!(res_4x24["resolved"]["dense_quant"]["warning"].is_null());
        assert!(
            !res_4x24["validationWarnings"]
                .as_array()
                .unwrap()
                .iter()
                .any(|w| w.as_str().unwrap_or("").contains("Qwen3.8-27B FP8")),
            "unexpected Qwen3.8-27B FP8 warning on 4x24G"
        );

        let hw8_16 = hardware_profile_from_summary(8, Some(16_384), false, Some(128.0));
        let res_8x16_tp8 = resolve_profile_config(
            &q38_8x16_tp8,
            &hw8_16,
            None,
            Path::new("/usr/local/bin/sm75-rt"),
            8000,
        );
        assert_eq!(res_8x16_tp8["ok"], json!(true));
        assert!(res_8x16_tp8["resolved"]["dense_quant"]["warning"].is_null());
        assert!(
            !res_8x16_tp8["validationWarnings"]
                .as_array()
                .unwrap()
                .iter()
                .any(|w| w.as_str().unwrap_or("").contains("Qwen3.8-27B FP8")),
            "unexpected Qwen3.8-27B FP8 warning on 8x16G TP=8"
        );

        // 5. Empty dense_quant / lm_head_quant normalize to fp16; explicit int8/w8a16 remain valid.
        let mut empty_q = RtConfig::default();
        empty_q.dense_quant = String::new();
        empty_q.lm_head_quant = String::new();
        let norm_empty = normalize_and_validate_rt_config(&empty_q, None).expect("empty -> fp16");
        assert_eq!(norm_empty.dense_quant, "fp16");
        assert_eq!(norm_empty.lm_head_quant, "fp16");

        let mut int8_q = RtConfig::default();
        int8_q.dense_quant = "int8".to_string();
        int8_q.lm_head_quant = "w8a16".to_string();
        let norm_int8 = normalize_and_validate_rt_config(&int8_q, None).expect("int8/w8a16 valid");
        assert_eq!(norm_int8.dense_quant, "int8-group128");
        assert_eq!(norm_int8.lm_head_quant, "w8a16");
    }

    #[test]
    fn test_clean_float_serialization_in_recommended_schema_and_resolve() {
        assert_eq!(round_clean_f64(f64::from(0.90_f32), 4), 0.9);
        assert_eq!(round_clean_f64(f64::from(0.88_f32), 4), 0.88);
        assert!(round_clean_f64(f64::NAN, 4).is_nan());
        assert!(round_clean_f64(f64::INFINITY, 4).is_infinite());

        let rec = recommended_rt_config("qwen4", "long", 4, Some(16_384));
        assert_eq!(rec.gpu_memory_utilization, 0.9);
        let rec_json = serde_json::to_string(&rec).expect("serialize recommended RtConfig");
        assert!(
            rec_json.contains("\"gpu_memory_utilization\":0.9,"),
            "recommended_rt_config must emit exact 0.9: {rec_json}"
        );
        assert!(!rec_json.contains("0.899999"));

        let rec_11g = recommended_rt_config("qwen4", "long", 4, Some(11_264));
        assert_eq!(rec_11g.gpu_memory_utilization, 0.88);
        let rec_11g_json = serde_json::to_string(&rec_11g).unwrap();
        assert!(!rec_11g_json.contains("0.879999"));

        let schema = build_rt_schema_response(Some("qwen4"), 4, Some(16_384));
        let schema_json = serde_json::to_string(&schema).expect("serialize rt-schema");
        assert!(
            !schema_json.contains("0.899999"),
            "build_rt_schema_response leaked f32 artifact: {schema_json}"
        );
        assert!(!schema_json.contains("0.879999"));
        assert_eq!(
            schema["presets"]["recommendedLong"]["gpu_memory_utilization"],
            json!(0.9)
        );
        assert_eq!(schema["presets"]["11g"]["gpu_memory_utilization"], json!(0.88));

        // Normalization cleans legacy widened f32 inputs too.
        let mut dirty = RtConfig::default();
        dirty.gpu_memory_utilization = f64::from(0.90_f32);
        dirty.kv_cpu_offload_gb = f64::from(12.3_f32);
        dirty.video_fps = f64::from(1.25_f32);
        dirty.int8_sqnr_min_db = f64::from(35.2_f32);
        let clean = normalize_and_validate_rt_config(&dirty, None).unwrap();
        assert_eq!(clean.gpu_memory_utilization, 0.9);
        assert_eq!(clean.kv_cpu_offload_gb, 12.3);
        assert_eq!(clean.video_fps, 1.25);
        assert_eq!(clean.int8_sqnr_min_db, 35.2);

        let hw = hardware_profile_from_summary(4, Some(16_384), false, Some(64.0));
        let resolved = resolve_profile_config(
            &rec,
            &hw,
            None,
            Path::new("/usr/local/bin/sm75-rt"),
            8000,
        );
        let resolved_json = serde_json::to_string(&resolved).unwrap();
        assert!(!resolved_json.contains("0.899999"));
        assert_eq!(
            resolved["effectiveConfig"]["gpu_memory_utilization"],
            json!(0.9)
        );
    }

    #[test]
    fn test_pack_cache_max_gb_default_validation_cli_and_schema() {
        let def = RtConfig::default();
        assert_eq!(def.pack_cache_max_gb, 0);

        // Missing field in JSON deserializes cleanly to 0 (unlimited).
        let mut val = serde_json::to_value(&def).unwrap();
        val.as_object_mut().unwrap().remove("pack_cache_max_gb");
        let parsed: RtConfig = serde_json::from_value(val).unwrap();
        assert_eq!(parsed.pack_cache_max_gb, 0);

        // Validation accepts 0..=16384 and rejects >16384.
        let mut ok_cfg = RtConfig::default();
        ok_cfg.model_path = "/models/Qwen4-35B-A3B-NVFP4".to_string();
        ok_cfg.pack_cache_max_gb = 16_384;
        assert!(normalize_and_validate_rt_config(&ok_cfg, None).is_ok());

        let mut bad_cfg = ok_cfg.clone();
        bad_cfg.pack_cache_max_gb = 16_385;
        assert!(normalize_and_validate_rt_config(&bad_cfg, None).is_err());

        // Launch plan omits --pack-cache-max-gb when 0, emits it when >0.
        let mut cfg0 = RtConfig::default();
        cfg0.model_path = "/models/Qwen4-35B-A3B-NVFP4".to_string();
        let plan0 =
            rt_config_to_launch_plan(&cfg0, Path::new("/usr/local/bin/sm75-rt"), 8000, "").unwrap();
        assert!(!plan0.args.iter().any(|a| a == "--pack-cache-max-gb"));

        let mut cfg120 = cfg0.clone();
        cfg120.pack_cache_max_gb = 120;
        let plan120 =
            rt_config_to_launch_plan(&cfg120, Path::new("/usr/local/bin/sm75-rt"), 8000, "")
                .unwrap();
        assert!(plan120
            .args
            .windows(2)
            .any(|w| w[0] == "--pack-cache-max-gb" && w[1] == "120"));

        // Schema response exposes pack_cache_max_gb, fp8_half_ring, precision_mode, and beta11 SCHEMA_HASH.
        let schema = build_rt_schema_response(Some("qwen4"), 4, Some(16_384));
        assert_eq!(schema["schemaHash"], json!("c701-v022-beta11-int8v2-ssot-20261231"));
        let params = schema["parameters"].as_array().unwrap();
        let entry = params
            .iter()
            .find(|p| p["key"] == "pack_cache_max_gb")
            .expect("pack_cache_max_gb must be present in rt-schema parameters");
        assert_eq!(entry["cli"], json!("--pack-cache-max-gb"));
        assert_eq!(entry["default"], json!(0));
        assert_eq!(entry["constraints"]["min"], json!(0));
        assert_eq!(entry["constraints"]["max"], json!(16_384));

        // Verify muse_radix_slots schema, bounds, and Minimal CLI emission.
        let muse_entry = params
            .iter()
            .find(|p| p["key"] == "muse_radix_slots")
            .expect("muse_radix_slots must be present in rt-schema parameters");
        assert_eq!(muse_entry["cli"], json!("--muse-radix-slots"));
        assert_eq!(muse_entry["default"], json!(0));
        assert_eq!(muse_entry["constraints"]["max"], json!(16));

        let mut muse_cfg = RtConfig::default();
        muse_cfg.model_path = "/models/Muse-Glimmer-1.5-30B-NVFP4".to_string();
        muse_cfg.arch = "muse_glimmer".to_string();
        muse_cfg.ep = 1;
        muse_cfg.dcp = 1;
        muse_cfg.muse_radix_slots = 8;
        let muse_plan =
            rt_config_to_launch_plan(&muse_cfg, Path::new("/usr/local/bin/sm75-rt"), 8000, "")
                .unwrap();
        assert!(muse_plan
            .args
            .windows(2)
            .any(|w| w[0] == "--muse-radix-slots" && w[1] == "8"));
        // Minimal mode must NOT emit explicit internal auto flags like --prefill-ws-mb or --ep.
        assert!(!muse_plan.args.iter().any(|a| a == "--prefill-ws-mb"));
        assert!(!muse_plan.args.iter().any(|a| a == "--ep"));

        muse_cfg.muse_radix_slots = 17;
        assert!(normalize_and_validate_rt_config(&muse_cfg, None).is_err());

        // Non-default ep/dcp, ssd_cache_interval_tokens, int8_sqnr_min_db, and dp_max_queued_token_imbalance
        // MUST be emitted explicitly in Minimal launch plans.
        let mut custom_cfg = RtConfig::default();
        custom_cfg.model_path = "/models/Qwen4-35B-A3B-NVFP4".to_string();
        custom_cfg.tp = 4;
        custom_cfg.ep = 2;
        custom_cfg.dcp = 1;
        custom_cfg.ssd_cache_interval_tokens = 65_536;
        custom_cfg.int8_sqnr_min_db = 38.5;
        custom_cfg.dp_max_queued_token_imbalance = Some(16_384);
        let custom_plan = rt_config_to_launch_plan(
            &custom_cfg,
            Path::new("/usr/local/bin/sm75-rt"),
            8000,
            "",
        )
        .unwrap();
        assert!(custom_plan.args.windows(2).any(|w| w[0] == "--ep" && w[1] == "2"));
        assert!(custom_plan.args.windows(2).any(|w| w[0] == "--dcp" && w[1] == "1"));
        assert!(custom_plan
            .args
            .windows(2)
            .any(|w| w[0] == "--ssd-cache-interval-tokens" && w[1] == "65536"));
        assert!(custom_plan
            .args
            .windows(2)
            .any(|w| w[0] == "--int8-sqnr-min-db" && w[1] == "38.5"));
        assert!(custom_plan
            .args
            .windows(2)
            .any(|w| w[0] == "--dp-max-queued-token-imbalance" && w[1] == "16384"));

        // Explicit None disables DP queue-imbalance guard (`--dp-max-queued-token-imbalance 0`).
        custom_cfg.dp_max_queued_token_imbalance = None;
        let disabled_imb_plan = rt_config_to_launch_plan(
            &custom_cfg,
            Path::new("/usr/local/bin/sm75-rt"),
            8000,
            "",
        )
        .unwrap();
        assert!(disabled_imb_plan
            .args
            .windows(2)
            .any(|w| w[0] == "--dp-max-queued-token-imbalance" && w[1] == "0"));
    }

    #[test]
    fn test_all_canonical_tuning_descriptors_exposed_in_rt_schema() {
        let schema = build_rt_schema_response(Some("qwen4"), 4, Some(16_384));
        let params = schema["parameters"]
            .as_array()
            .expect("rt-schema parameters must be an array");
        let param_keys: HashSet<&str> = params
            .iter()
            .filter_map(|p| p.get("key").and_then(Value::as_str))
            .collect();

        for desc in canonical_tuning_descriptors() {
            let expected_ui_key = match desc.key.as_str() {
                "enable_prefix_caching" => "prefix_caching",
                "prefill_chunk_12k" => "prefill_chunk_mode",
                "pstate_state_path" => "power_mode",
                other => other,
            };
            assert!(
                param_keys.contains(expected_ui_key),
                "canonical_tuning_descriptors() key '{}' (ui key '{}') missing from build_rt_schema_response().parameters",
                desc.key,
                expected_ui_key
            );
        }

        // Verify beta9 clean terminology (no cryptic internal jargon in parameter labels or hints)
        let forbidden_labels = [
            "Pool3",
            "Premix",
            "QSA BQ2",
            "HC-SP 序列并行",
            "HC-SP",
            "Packed Prefill",
            "PIX 同域",
            ".sm75pack",
            "L3 V5",
            "PLE 驻留",
            "Worker 自旋",
            "落盘",
        ];
        for p in params {
            let label = p["label"].as_str().unwrap_or("");
            let hint = p["constraints"]["hint"].as_str().unwrap_or("");
            for bad in forbidden_labels {
                assert!(
                    !label.contains(bad),
                    "parameter '{}' label '{}' still contains cryptic jargon '{}'",
                    p["key"],
                    label,
                    bad
                );
                assert!(
                    !hint.contains(bad),
                    "parameter '{}' hint '{}' still contains cryptic jargon '{}'",
                    p["key"],
                    hint,
                    bad
                );
            }
        }

        // Verify dense_quant and lm_head_quant SM75 hints & qwen-only scope
        let dq = params.iter().find(|p| p["key"] == "dense_quant").unwrap();
        assert_eq!(dq["default"], json!("fp16"));
        assert_eq!(dq["models"], json!(["qwen4", "qwen38"]));
        assert!(dq["constraints"]["optionLabels"]["int8-group128"]
            .as_str()
            .unwrap()
            .contains("SM75 推荐"));
        let dq_hint = dq["constraints"]["hint"].as_str().unwrap();
        assert!(
            dq_hint.contains("原生 1-byte 权重") && !dq_hint.contains("防 OOM"),
            "unexpected dense_quant hint: {dq_hint}"
        );

        let lm = params.iter().find(|p| p["key"] == "lm_head_quant").unwrap();
        assert_eq!(lm["default"], json!("fp16"));
        assert_eq!(lm["models"], json!(["qwen4", "qwen38"]));
        assert!(lm["constraints"]["optionLabels"]["w8a16"]
            .as_str()
            .unwrap()
            .contains("SM75 推荐"));

        // Verify moe_top_k schema contract (Tier 1, model, qwen4-only, enum_int [4,8,16], default 8)
        let mtk = params.iter().find(|p| p["key"] == "moe_top_k").unwrap();
        assert_eq!(mtk["tier"], json!(1));
        assert_eq!(mtk["group"], json!("model"));
        assert_eq!(mtk["type"], json!("enum_int"));
        assert_eq!(mtk["default"], json!(8));
        assert_eq!(mtk["models"], json!(["qwen4"]));
        assert_eq!(mtk["constraints"]["options"], json!([4, 8, 16]));
        assert!(mtk["constraints"]["hint"]
            .as_str()
            .unwrap()
            .contains("Watch Your Norms"));

        // Verify ssd_cache_enabled boolean param exists and defaults OFF
        let ssd_en = params
            .iter()
            .find(|p| p["key"] == "ssd_cache_enabled")
            .unwrap();
        assert_eq!(ssd_en["type"], json!("bool"));
        assert_eq!(ssd_en["default"], json!(false));

        // Verify fp8_half_ring schema contract (Tier 3, operators/advanced, default "auto")
        let ring = params
            .iter()
            .find(|p| p["key"] == "fp8_half_ring")
            .expect("fp8_half_ring must be present in rt-schema parameters");
        assert_eq!(ring["tier"], json!(3));
        assert_eq!(ring["group"], json!("operators"));
        assert_eq!(ring["label"], json!("FP8 稠密权重半精度环形缓存"));
        assert_eq!(ring["cli"], json!("--fp8-half-ring"));
        assert_eq!(ring["env"], json!("SM75_FP8_HALF_RING"));
        assert_eq!(ring["default"], json!("auto"));
        assert_eq!(ring["constraints"]["options"], json!(["auto", "on", "off"]));
        assert!(ring["constraints"]["optionLabels"]["auto"].is_string());
    }

    #[test]
    fn test_ssd_cache_enabled_and_moe_top_k_contract() {
        // 1. Default RtConfig has SSD cache disabled
        let def = RtConfig::default();
        assert!(!def.is_ssd_cache_enabled());
        assert_eq!(def.ssd_cache_enabled, Some(false));

        // 2. Legacy JSON without `ssd_cache_enabled` falls back to `!ssd_cache_dir.is_empty()`
        let legacy_on: RtConfig = serde_json::from_value(json!({
            "model_path": "/models/Qwen4-35B-A3B-NVFP4",
            "ssd_cache_dir": "/var/cache/sm75-ssd"
        }))
        .unwrap();
        assert_eq!(legacy_on.ssd_cache_enabled, None);
        assert!(legacy_on.is_ssd_cache_enabled());
        let plan_on =
            rt_config_to_launch_plan(&legacy_on, Path::new("/usr/local/bin/sm75-rt"), 8000, "")
                .unwrap();
        assert!(plan_on
            .args
            .windows(2)
            .any(|w| w[0] == "--ssd-cache-dir" && w[1] == "/var/cache/sm75-ssd"));

        // 3. Explicitly disabled preserves `ssd_cache_dir` on disk while emitting NO `--ssd-cache-dir`
        let mut disabled_keep_dir = legacy_on.clone();
        disabled_keep_dir.ssd_cache_enabled = Some(false);
        let norm_off = normalize_and_validate_rt_config(&disabled_keep_dir, None).unwrap();
        assert_eq!(norm_off.ssd_cache_enabled, Some(false));
        assert_eq!(norm_off.ssd_cache_dir, "/var/cache/sm75-ssd");
        let tuning_off = rt_config_to_tuning_config(&norm_off, 8000).unwrap();
        assert!(tuning_off.ssd_cache_dir.is_none());
        let plan_off =
            rt_config_to_launch_plan(&norm_off, Path::new("/usr/local/bin/sm75-rt"), 8000, "")
                .unwrap();
        assert!(!plan_off.args.iter().any(|a| a == "--ssd-cache-dir"));

        // 4. moe_top_k validation, CLI emission, non-qwen4 clearing, and legacy parsing
        let mut q4 = RtConfig::default();
        q4.model_path = "/models/Qwen4-35B-A3B-NVFP4".to_string();
        q4.arch = "qwen4".to_string();
        q4.moe_top_k = Some(4);
        let plan_k4 =
            rt_config_to_launch_plan(&q4, Path::new("/usr/local/bin/sm75-rt"), 8000, "").unwrap();
        assert!(plan_k4
            .args
            .windows(2)
            .any(|w| w[0] == "--moe-top-k" && w[1] == "4"));

        q4.moe_top_k = Some(8);
        let plan_k8 =
            rt_config_to_launch_plan(&q4, Path::new("/usr/local/bin/sm75-rt"), 8000, "").unwrap();
        assert!(!plan_k8.args.iter().any(|a| a == "--moe-top-k"));

        q4.moe_top_k = Some(0);
        assert!(normalize_and_validate_rt_config(&q4, None).is_err());
        q4.moe_top_k = Some(33);
        assert!(normalize_and_validate_rt_config(&q4, None).is_err());

        // Non-qwen4 clears moe_top_k cleanly
        let mut q38 = RtConfig::default();
        q38.model_path = "/models/Qwen3.8-27B-NVFP4".to_string();
        q38.arch = "qwen38".to_string();
        q38.ep = 1;
        q38.dcp = 1;
        q38.moe_top_k = Some(16);
        let norm_q38 = normalize_and_validate_rt_config(&q38, None).unwrap();
        assert_eq!(norm_q38.moe_top_k, None);

        // parse_legacy_profile parses --moe-top-k and --fp8-half-ring
        let legacy_k16 = json!({
            "id": "qwen4-k16",
            "name": "Qwen4 K16",
            "modelFamily": "qwen4",
            "format": "nvfp4",
            "args": ["/models/Qwen4-35B-A3B-NVFP4", "--tp", "4", "--moe-top-k", "16", "--fp8-half-ring", "off"]
        });
        let parsed_k16 = parse_legacy_profile(&legacy_k16).unwrap();
        assert_eq!(parsed_k16.rt_config.moe_top_k, Some(16));
        assert_eq!(parsed_k16.rt_config.fp8_half_ring, "off");

        let plan_ring_off = rt_config_to_launch_plan(
            &parsed_k16.rt_config,
            Path::new("/usr/local/bin/sm75-rt"),
            8000,
            "",
        )
        .unwrap();
        assert!(plan_ring_off
            .args
            .windows(2)
            .any(|w| w[0] == "--fp8-half-ring" && w[1] == "off"));

        // parse_legacy_profile also accepts JSON booleans for fp8HalfRing / fp8_half_ring
        let legacy_ring_bool_true = json!({
            "id": "qwen4-ring-true",
            "name": "Qwen4 Ring True",
            "modelFamily": "qwen4",
            "format": "fp8",
            "fp8HalfRing": true,
            "args": ["/models/Qwen4-35B-A3B-FP8", "--tp", "4"]
        });
        assert_eq!(
            parse_legacy_profile(&legacy_ring_bool_true)
                .unwrap()
                .rt_config
                .fp8_half_ring,
            "on"
        );

        let legacy_ring_bool_false = json!({
            "id": "qwen4-ring-false",
            "name": "Qwen4 Ring False",
            "modelFamily": "qwen4",
            "format": "fp8",
            "fp8_half_ring": false,
            "args": ["/models/Qwen4-35B-A3B-FP8", "--tp", "4"]
        });
        assert_eq!(
            parse_legacy_profile(&legacy_ring_bool_false)
                .unwrap()
                .rt_config
                .fp8_half_ring,
            "off"
        );
    }

    #[test]
    fn test_beta10_precision_mode_normalization_launch_plan_and_schema() {
        // 1. Pre-beta10 legacy JSON without `precision_mode` or new columns keeps prefill_ar/qsa_idx lossless fp16
        //    (no surprise lossy AR on pre-beta10 profiles -> canonicalizes to custom).
        let legacy_int8: RtConfig = serde_json::from_value(json!({
            "model_path": "/models/Qwen4-35B-A3B-NVFP4",
            "dense_quant": "int8-group128",
            "lm_head_quant": "w8a16"
        }))
        .unwrap();
        assert!(legacy_int8.precision_mode.is_empty());
        assert!(legacy_int8.prefill_ar_dtype.is_empty());
        assert!(legacy_int8.qsa_indexer_dtype.is_empty());
        let norm_legacy = normalize_and_validate_rt_config(&legacy_int8, None).unwrap();
        assert_eq!(norm_legacy.precision_mode, "custom");
        assert_eq!(norm_legacy.dense_quant, "int8-group128");
        assert_eq!(norm_legacy.lm_head_quant, "w8a16");
        assert_eq!(norm_legacy.prefill_ar_dtype, "fp16");
        assert_eq!(norm_legacy.qsa_indexer_dtype, "fp16");

        // 1b. Beta10 profile with explicit `precision_mode: "int8_speed"` auto-expands omitted new columns!
        let beta10_int8: RtConfig = serde_json::from_value(json!({
            "model_path": "/models/Qwen4-35B-A3B-FP8",
            "arch": "qwen4",
            "quant": "fp8",
            "precision_mode": "int8_speed",
            "dense_quant": "int8-group128",
            "lm_head_quant": "w8a16"
        }))
        .unwrap();
        let norm_b10 = normalize_and_validate_rt_config(&beta10_int8, None).unwrap();
        assert_eq!(norm_b10.precision_mode, "int8_speed");
        assert_eq!(norm_b10.prefill_ar_dtype, "int8");
        assert_eq!(norm_b10.qsa_indexer_dtype, "int8");
        assert_eq!(norm_b10.moe_prefill_accum, "auto");

        // 2. Switching precision_mode expands all 4 Qwen4 sub-fields cleanly.
        let mut expand_cfg = RtConfig::default();
        expand_cfg.model_path = "/models/Qwen4-35B-A3B-NVFP4".to_string();
        expand_cfg.precision_mode = "int8_speed".to_string();
        let norm_exp = normalize_and_validate_rt_config(&expand_cfg, None).unwrap();
        assert_eq!(norm_exp.precision_mode, "int8_speed");
        assert_eq!(norm_exp.dense_quant, "int8-group128");
        assert_eq!(norm_exp.lm_head_quant, "w8a16");
        assert_eq!(norm_exp.prefill_ar_dtype, "int8");
        assert_eq!(norm_exp.qsa_indexer_dtype, "int8");

        // 3. Minimal launch plan emits single `--precision-mode int8_speed` without duplicate flags.
        let plan_int8 =
            rt_config_to_launch_plan(&norm_exp, Path::new("/usr/local/bin/sm75-rt"), 8000, "")
                .unwrap();
        assert_eq!(
            plan_int8
                .args
                .iter()
                .filter(|a| a.as_str() == "--precision-mode")
                .count(),
            1
        );
        assert!(plan_int8
            .args
            .windows(2)
            .any(|w| w[0] == "--precision-mode" && w[1] == "int8_speed"));
        assert!(!plan_int8.args.iter().any(|a| a == "--dense-quant"));
        assert!(!plan_int8.args.iter().any(|a| a == "--lm-head-quant"));

        // 4. Custom precision_mode canonicalizes & emits only non-default flags.
        let mut custom_cfg = RtConfig::default();
        custom_cfg.model_path = "/models/Qwen4-35B-A3B-NVFP4".to_string();
        custom_cfg.precision_mode = "custom".to_string();
        custom_cfg.dense_quant = "w8a16".to_string();
        custom_cfg.lm_head_quant = "fp16".to_string();
        let norm_custom = normalize_and_validate_rt_config(&custom_cfg, None).unwrap();
        assert_eq!(norm_custom.precision_mode, "custom");
        let plan_custom = rt_config_to_launch_plan(
            &norm_custom,
            Path::new("/usr/local/bin/sm75-rt"),
            8000,
            "",
        )
        .unwrap();
        assert!(!plan_custom.args.iter().any(|a| a == "--precision-mode"));
        assert!(plan_custom
            .args
            .windows(2)
            .any(|w| w[0] == "--dense-quant" && w[1] == "w8a16"));
        assert!(!plan_custom.args.iter().any(|a| a == "--lm-head-quant"));

        // 5. Muse-Glimmer locks precision_mode to fp16_quality/fp16/fp16.
        let mut muse_cfg = RtConfig::default();
        muse_cfg.model_path = "/models/Muse-Glimmer-1.5-30B-NVFP4".to_string();
        muse_cfg.arch = "muse_glimmer".to_string();
        muse_cfg.ep = 1;
        muse_cfg.dcp = 1;
        muse_cfg.precision_mode = "int8_speed".to_string();
        let norm_muse = normalize_and_validate_rt_config(&muse_cfg, None).unwrap();
        assert_eq!(norm_muse.precision_mode, "fp16_quality");
        assert_eq!(norm_muse.dense_quant, "fp16");
        assert_eq!(norm_muse.lm_head_quant, "fp16");

        // 6. Schema exposes precision_mode with required Chinese optionLabels.
        let schema = build_rt_schema_response(Some("qwen4"), 4, Some(16_384));
        let pm = schema["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["key"] == "precision_mode")
            .expect("precision_mode must be in rt-schema");
        assert_eq!(pm["tier"], json!(1));
        assert_eq!(
            pm["constraints"]["optionLabels"]["fp16_quality"],
            json!("原生无损（默认 · 关闭极速 INT8）")
        );
        assert_eq!(
            pm["constraints"]["optionLabels"]["int8_speed"],
            json!("极速 INT8（一键 SM75 提速省显存）")
        );
        assert_eq!(
            pm["constraints"]["optionLabels"]["custom"],
            json!("自定义")
        );
    }
}
