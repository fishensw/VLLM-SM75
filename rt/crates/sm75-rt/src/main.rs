mod audit_ptx;
mod doctor;
mod plan;

use clap::{Parser, Subcommand, ValueEnum};
use sm75_core::config::{DenseQuantMode, LmHeadQuantMode, DEFAULT_INT8_SQNR_MIN_DB};
use sm75_core::{
    DecodedImage, EngineHandle, EngineMetrics, KvCacheDType, KvPoolStats, ModelArch, ModelGeometry,
    ParallelTopology, QuantScheme, Result as Sm75Result, SamplingParams, Sm75Config, Sm75Error,
    SpecMode, TokenDelta, VisionEncoder, VisionGeometry,
};
use sm75_cuda::CudaRuntime;
use sm75_engine::{EngineTopologyPlan, Sm75Engine, ENGINE_RUNTIME_NAME};
use sm75_models::AutoDetectedCheckpoint;
use sm75_server::{
    estimate_kv_stats, serve, DpIslandMetric, DpTelemetrySummary, EchoMockExecutor,
    ExecutionRequest, ParserKind, RequestExecutor, ServerState, Sm75Tokenizer,
};
use sm75_tokenizer::{ChatEncodingOptions, ChatMessage, Qwen38ChatTemplate, Qwen4ChatEncoder};
use sm75_vision::{
    build_mrope_3d_positions_with_delta, compute_images_mm_block_hashes, decode_image_sources,
    estimate_decoded_image_tokens, PreprocessConfig, Qwen3VisionTransformer, VisionGpuWeights,
    VisionHostWeights, VisionLayerHostWeights, VisionMergerHostWeights, VisionWeightKeys,
    DEFAULT_VIT_ARENA_BYTES, MAX_VISION_IMAGES,
};
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tracing_subscriber::EnvFilter;

struct EngineServerAdapter {
    engine: Arc<Sm75Engine>,
    vision: Option<Qwen3VisionTransformer>,
    vision_enabled: bool,
    tokenizer: Arc<Sm75Tokenizer>,
    preprocess_cfg: PreprocessConfig,
    spatial_merge_size: u32,
    parser_kind: ParserKind,
}

impl EngineHandle for EngineServerAdapter {
    fn config(&self) -> &Sm75Config {
        self.engine.config()
    }

    fn metrics(&self) -> Arc<EngineMetrics> {
        self.engine.metrics()
    }

    fn kv_stats(&self) -> KvPoolStats {
        self.engine.kv_stats()
    }

    fn is_ready(&self) -> bool {
        self.engine.is_ready()
    }
}

impl RequestExecutor for EngineServerAdapter {
    fn submit(&self, req: ExecutionRequest) -> Sm75Result<mpsc::UnboundedReceiver<TokenDelta>> {
        self.submit_with_grammar(req, None)
    }

    fn submit_with_grammar(
        &self,
        req: ExecutionRequest,
        grammar: Option<sm75_engine::BoxedTokenGrammar>,
    ) -> Sm75Result<mpsc::UnboundedReceiver<TokenDelta>> {
        let vision_batch = if !req.images.is_empty() {
            if !self.vision_enabled {
                return Err(Sm75Error::InvalidConfig(
                    "vision disabled (SM75_VISION=0)".to_string(),
                ));
            }
            if let Some(ref vit) = self.vision {
                let mut vb = vit.encode_images(&req.images)?;
                if req.mm_block_hashes.len() == req.images.len() {
                    vb.mm_block_hashes = req.mm_block_hashes;
                }
                let sp = self.tokenizer.special_tokens();
                if !vb.grid_thw.is_empty() && !req.prompt_token_ids.is_empty() {
                    if let Ok((mrope_pos, _delta)) = build_mrope_3d_positions_with_delta(
                        &req.prompt_token_ids,
                        sp.image_pad,
                        sp.vision_start,
                        &vb.grid_thw,
                        self.spatial_merge_size,
                    ) {
                        vb.mrope_pos_ids = mrope_pos;
                    }
                }
                Some(vb)
            } else {
                return Err(Sm75Error::Vision(
                    "multimodal request received but vision encoder is not loaded for this model"
                        .to_string(),
                ));
            }
        } else {
            None
        };
        if grammar.is_some() {
            self.engine.submit_generation_unbounded_with_grammar(
                req.request_id,
                req.prompt_token_ids,
                req.sampling,
                vision_batch,
                req.vision_token_positions,
                grammar,
            )
        } else {
            self.engine.submit_generation_unbounded(
                req.request_id,
                req.prompt_token_ids,
                req.sampling,
                vision_batch,
                req.vision_token_positions,
            )
        }
    }

    fn cancel(&self, request_id: &str) {
        let _ = self.engine.abort_request(request_id);
    }

    fn parser_kind(&self) -> ParserKind {
        self.parser_kind
    }

    fn spec_enabled(&self) -> bool {
        self.engine.spec_enabled()
    }

    fn set_spec_enabled(&self, enabled: bool) -> bool {
        self.engine.set_spec_enabled(enabled)
    }

    fn decode_images_from_sources(
        &self,
        sources: &[&str],
        max_images: usize,
    ) -> Sm75Result<Option<(Vec<DecodedImage>, Vec<[u8; 32]>)>> {
        if !self.vision_enabled {
            return Err(Sm75Error::InvalidConfig(
                "vision disabled (SM75_VISION=0)".to_string(),
            ));
        }
        let limit = max_images.min(MAX_VISION_IMAGES as usize);
        if sources.len() > limit {
            return Err(Sm75Error::InvalidConfig(format!(
                "request contains {} images, exceeding max_images_per_prompt={limit}",
                sources.len()
            )));
        }
        let images = decode_image_sources(sources)?;
        let hashes = compute_images_mm_block_hashes(&images)?;
        Ok(Some((images, hashes)))
    }

    fn estimate_image_token_counts(
        &self,
        images: &[DecodedImage],
        _default_image_tokens: usize,
    ) -> Sm75Result<Vec<usize>> {
        if !self.vision_enabled {
            return Err(Sm75Error::InvalidConfig(
                "vision disabled (SM75_VISION=0)".to_string(),
            ));
        }
        let mut counts = Vec::with_capacity(images.len());
        for img in images {
            let (_grid, num_toks) = estimate_decoded_image_tokens(img, &self.preprocess_cfg)?;
            counts.push(num_toks as usize);
        }
        Ok(counts)
    }

    fn dp_telemetry(&self) -> Option<DpTelemetrySummary> {
        let r = self.engine.router_snapshot();
        let statuses = self.engine.island_statuses();
        let islands = statuses
            .into_iter()
            .map(|s| DpIslandMetric {
                island_id: s.island_id,
                device_ids: s.device_ids,
                root_complex_ids: s.root_complex_ids,
                healthy: s.healthy,
                is_idle: s.is_idle,
                active_requests: s.active_requests,
                queued_tokens: s.queued_tokens,
                kv_usage_ratio: s.kv_usage_ratio,
                kv_used_blocks: s.kv_used_blocks,
                kv_total_blocks: s.kv_total_blocks,
                prefix_hit_tokens: s.prefix_hit_tokens,
                prefix_query_tokens: s.prefix_query_tokens,
                tracked_prefix_blocks: s.tracked_prefix_blocks,
                routed_requests_total: s.routed_requests_total,
                prefix_hit_requests_total: s.prefix_hit_requests_total,
                overload_redirects_total: s.overload_redirects_total,
                unhealthy_failovers_total: s.unhealthy_failovers_total,
                cuda_graph_captures: s.cuda_graph_captures,
                cuda_graph_replays: s.cuda_graph_replays,
            })
            .collect();
        Some(DpTelemetrySummary {
            num_islands: r.num_islands,
            healthy_islands: r.healthy_islands,
            total_routed_requests: r.total_routed_requests,
            total_prefix_hits: r.total_prefix_hits,
            total_overload_redirects: r.total_overload_redirects,
            total_unhealthy_failovers: r.total_unhealthy_failovers,
            islands,
        })
    }

    fn stop_island(&self, island_id: usize) -> sm75_core::Result<bool> {
        self.engine.stop_island(island_id)
    }

    fn start_island(&self, island_id: usize) -> sm75_core::Result<bool> {
        self.engine.start_island(island_id)
    }

    fn sleep_all(&self, flush_to_disk: bool) -> sm75_core::Result<serde_json::Value> {
        let summary = self.engine.sleep_all_islands(flush_to_disk)?;
        Ok(serde_json::json!({
            "stopped_islands": summary.stopped_islands,
            "total_islands": summary.total_islands,
            "flushed_to_disk_blocks": summary.flushed_to_disk_blocks,
            "disk_flush_requested": summary.disk_flush_requested,
        }))
    }

    fn wake_all(&self) -> sm75_core::Result<serde_json::Value> {
        let summary = self.engine.wake_all_islands()?;
        Ok(serde_json::json!({
            "started_islands": summary.started_islands,
            "total_islands": summary.total_islands,
            "healthy_islands": summary.healthy_islands,
        }))
    }

    fn shutdown(&self) {
        self.engine.shutdown();
    }

    fn shutdown_drain_failed(&self) -> bool {
        self.engine.shutdown_drain_failed()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ArchArg {
    #[value(alias = "qwen4_moe_35b_a3b", alias = "qwen4-35b-a3b")]
    Qwen4,
    #[value(alias = "qwen38_dense_27b", alias = "qwen3.8", alias = "qwen38-27b")]
    Qwen38,
}

impl From<ArchArg> for ModelArch {
    fn from(value: ArchArg) -> Self {
        match value {
            ArchArg::Qwen4 => ModelArch::Qwen4Moe35BA3B,
            ArchArg::Qwen38 => ModelArch::Qwen38Dense27B,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum QuantArg {
    Fp8,
    #[value(alias = "nvfp4_mixed", alias = "nvfp4-mixed")]
    Nvfp4,
}

impl From<QuantArg> for QuantScheme {
    fn from(value: QuantArg) -> Self {
        match value {
            QuantArg::Fp8 => QuantScheme::Fp8,
            QuantArg::Nvfp4 => QuantScheme::Nvfp4Mixed,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DenseQuantArg {
    #[value(name = "int8-group128", alias = "int8_group128", alias = "int8")]
    Int8Group128,
    #[value(name = "w8a16")]
    W8a16,
    #[value(name = "fp16")]
    Fp16,
}

impl From<DenseQuantArg> for DenseQuantMode {
    fn from(value: DenseQuantArg) -> Self {
        match value {
            DenseQuantArg::Int8Group128 => DenseQuantMode::Int8Group128,
            DenseQuantArg::W8a16 => DenseQuantMode::W8A16,
            DenseQuantArg::Fp16 => DenseQuantMode::Fp16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum LmHeadQuantArg {
    #[value(name = "w8a16")]
    W8a16,
    #[value(name = "fp16")]
    Fp16,
    #[value(name = "int8-group128", alias = "int8_group128", alias = "int8")]
    Int8Group128,
}

impl From<LmHeadQuantArg> for LmHeadQuantMode {
    fn from(value: LmHeadQuantArg) -> Self {
        match value {
            LmHeadQuantArg::W8a16 => LmHeadQuantMode::W8A16,
            LmHeadQuantArg::Fp16 => LmHeadQuantMode::Fp16,
            LmHeadQuantArg::Int8Group128 => LmHeadQuantMode::Int8Group128,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum KvDTypeArg {
    Fp16,
    Fp8,
    Nvfp4,
}

impl From<KvDTypeArg> for KvCacheDType {
    fn from(value: KvDTypeArg) -> Self {
        match value {
            KvDTypeArg::Fp16 => KvCacheDType::Fp16,
            KvDTypeArg::Fp8 => KvCacheDType::Fp8,
            KvDTypeArg::Nvfp4 => KvCacheDType::Nvfp4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SpecMethodArg {
    #[value(alias = "none")]
    Off,
    Mtp,
    #[value(alias = "dflash")]
    Dflash2,
    Dspark,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ParserArg {
    Qwen4,
    #[value(alias = "qwen3_coder", alias = "qwen3-coder")]
    Qwen3Coder,
}

impl From<ParserArg> for ParserKind {
    fn from(value: ParserArg) -> Self {
        match value {
            ParserArg::Qwen4 => ParserKind::Qwen4,
            ParserArg::Qwen3Coder => ParserKind::Qwen3Coder,
        }
    }
}

fn parse_max_model_len(raw: &str) -> std::result::Result<i64, String> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("auto") || trimmed == "-1" {
        return Ok(-1);
    }
    if let Some(prefix) = trimmed.strip_suffix('K') {
        let n: f64 = prefix
            .parse()
            .map_err(|_| format!("invalid max-model-len '{raw}'"))?;
        return Ok((n * 1024.0).round() as i64);
    }
    if let Some(prefix) = trimmed.strip_suffix('k') {
        let n: f64 = prefix
            .parse()
            .map_err(|_| format!("invalid max-model-len '{raw}'"))?;
        return Ok((n * 1000.0).round() as i64);
    }
    trimmed
        .parse::<i64>()
        .map_err(|_| format!("invalid max-model-len '{raw}': expected integer, -1, or auto"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum VisionArg {
    Auto,
    Off,
}

fn resolve_vision_enabled(vision_arg: VisionArg, env_vision_enabled: bool) -> bool {
    match vision_arg {
        VisionArg::Off => false,
        VisionArg::Auto => env_vision_enabled,
    }
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Start the HTTP/SSE inference server (default when no subcommand is given).
    Serve,
    /// Read-only live hardware, P2P silicon probe, P8/ECC, and mapped library self-check.
    Doctor(doctor::DoctorArgs),
    /// Zero-GPU read-only pre-launch capacity, vision VRAM delta, and .sm75pack header planner.
    Plan(plan::PlanArgs),
    /// Pure-Rust cuobjdump SM75 zero-spill and architecture PTX/SASS auditor.
    #[command(name = "audit-ptx")]
    AuditPtx(audit_ptx::AuditPtxArgs),
}

/// VLLM-SM75-RT pure-Rust + AOT CUDA SM75 inference runtime.
#[derive(Debug, Parser)]
#[command(
    name = "sm75-rt",
    version = sm75_core::metrics::SM75_RT_RELEASE_VERSION,
    about = "Pure-Rust + AOT CUDA SM75 inference runtime for Qwen4-35B-A3B and Qwen3.8-27B"
)]
struct Cli {
    /// Optional diagnostic/serving subcommand (omitted = default serve / CLI flags mode).
    #[command(subcommand)]
    command: Option<Command>,

    /// Local HuggingFace model checkpoint directory.
    #[arg(long, env = "MODEL", global = true, default_value = "")]
    model: String,

    /// Model identifier exposed in `/v1/models` and `/metrics`.
    #[arg(long, env = "SERVED_MODEL_NAME", global = true)]
    served_model_name: Option<String>,

    /// Target model architecture (`qwen4` or `qwen38`); auto-detected from `config.json` if omitted.
    #[arg(long, value_enum, global = true)]
    arch: Option<ArchArg>,

    /// Weight quantization scheme (`fp8` or `nvfp4`); auto-detected from Safetensors checkpoint if omitted.
    #[arg(long, value_enum, global = true)]
    quant: Option<QuantArg>,

    /// Dense projection quantization mode (`int8-group128`, `w8a16`, or `fp16`).
    #[arg(long, value_enum, global = true, default_value_t = DenseQuantArg::Int8Group128)]
    dense_quant: DenseQuantArg,

    /// `lm_head` quantization mode (`w8a16`, `fp16`, or `int8-group128`; strictly defaults to `w8a16`).
    #[arg(long, value_enum, global = true, default_value_t = LmHeadQuantArg::W8a16)]
    lm_head_quant: LmHeadQuantArg,

    /// Minimum per-tensor SQNR (dB) required before INT8 Group128 auto-fallback (default: `35.0`).
    #[arg(long, global = true, default_value_t = DEFAULT_INT8_SQNR_MIN_DB)]
    int8_sqnr_min_db: f32,

    /// Main attention KV cache format (`fp16`, `fp8`, or `nvfp4`).
    #[arg(long, value_enum, global = true, default_value_t = KvDTypeArg::Fp8)]
    kv_cache_dtype: KvDTypeArg,

    /// Context length (`-1` or `auto` fits maximum GPU KV pool across all SpecModes).
    #[arg(
        long,
        global = true,
        default_value = "-1",
        allow_hyphen_values = true,
        value_parser = parse_max_model_len
    )]
    max_model_len: i64,

    /// Maximum concurrent active sequences (`[1, 64]`).
    #[arg(long, global = true, default_value_t = 4)]
    max_num_seqs: u32,

    /// Maximum total tokens scheduled per chunked-prefill batch.
    #[arg(long, global = true, default_value_t = 5120)]
    max_num_batched_tokens: u32,

    /// Long-prefill token budget threshold for mixed decode/prefill scheduling.
    #[arg(long, global = true, default_value_t = 1920)]
    long_prefill_token_threshold: u32,

    /// Fraction of per-GPU VRAM allocated to runtime + KV cache (`[0.2, 0.98]`).
    #[arg(long, global = true, default_value_t = 0.90)]
    gpu_memory_utilization: f32,

    /// Host pinned RAM allocated for Tier-2 CPU KV prefix offload (GiB).
    #[arg(long, global = true, default_value_t = 16.0)]
    cpu_kv_offload_gib: f32,

    /// Directory for Tier-3 disk KV prefix offload arena (`SM75_DISK_KV_DIR`).
    #[arg(long, env = "SM75_DISK_KV_DIR", global = true)]
    disk_kv_offload_dir: Option<String>,

    /// Fixed quota for Tier-3 disk KV prefix offload arena in GiB (`0` disables).
    #[arg(long, env = "SM75_DISK_KV_GIB", global = true, default_value_t = 0.0)]
    disk_kv_offload_gib: f32,

    /// Active MoE experts per token (Qwen4 `k_train=8`; setting != 8 enables Watch Your Norms calibration).
    #[arg(long, global = true)]
    moe_top_k: Option<u32>,

    /// Speculative decoding method (`off`, `mtp`, `dflash2`, `dspark`).
    #[arg(long, value_enum, global = true, default_value_t = SpecMethodArg::Off)]
    spec_method: SpecMethodArg,

    /// Local path to DFlash2 / DSpark draft checkpoint.
    #[arg(long, env = "DRAFT_MODEL", global = true)]
    draft_model: Option<String>,

    /// Number of speculative draft tokens per verification step.
    #[arg(long, global = true)]
    num_spec_tokens: Option<u32>,

    /// Tensor-parallel degree (`1`, `2`, `4`, or `8`).
    #[arg(long, alias = "tensor-parallel-size", global = true, default_value_t = 4)]
    tp: u32,

    /// Expert-parallel degree (defaults to 4 for Qwen4 TP4, else 1).
    #[arg(long, alias = "expert-parallel-size", global = true)]
    ep: Option<u32>,

    /// Decode context-parallel degree dividing `--tp`.
    #[arg(long, alias = "decode-context-parallel-size", global = true)]
    dcp: Option<u32>,

    /// Data-parallel replica count.
    #[arg(long, alias = "data-parallel-size", global = true, default_value_t = 1)]
    dp: u32,

    /// Vision/ViT encoder mode (`auto` honors `SM75_VISION`, `off` skips GPU 0 ViT load and reclaims ~0.96 GiB).
    #[arg(long, value_enum, global = true, default_value_t = VisionArg::Auto)]
    vision: VisionArg,

    /// Maximum multimodal images accepted per chat prompt (`[1, 8]`).
    #[arg(long, global = true, default_value_t = 8)]
    max_images_per_prompt: u32,

    /// Output reasoning/tool parser dialect (`qwen4` or `qwen3-coder`).
    #[arg(long, value_enum, global = true, default_value_t = ParserArg::Qwen4)]
    parser: ParserArg,

    /// HTTP bind host.
    #[arg(long, global = true, default_value = "0.0.0.0")]
    host: String,

    /// HTTP bind port.
    #[arg(long, global = true, default_value_t = 8000)]
    port: u16,

    /// Optional API key protecting `/v1/*` (Bearer) and `/monitor/spec_decode` (`x-api-key-hash` / Bearer).
    #[arg(long, env = "VLLM_API_KEY", global = true)]
    api_key: Option<String>,

    /// Validate `Sm75Config`, print Watch Your Norms + capacity summary JSON, and exit 0.
    #[arg(long, global = true, default_value_t = false)]
    check_config: bool,

    /// Enable per-category CUDA Event microsecond layer profiling (zero overhead when off).
    #[arg(long, env = "SM75_PROFILE_LAYERS", global = true, default_value_t = false)]
    profile_layers: bool,

    /// Run HTTP/SSE server backed by deterministic in-process `EchoMockExecutor` (no GPU required).
    #[arg(long, global = true, default_value_t = false)]
    mock_engine: bool,

    /// Inspect a real Safetensors checkpoint directory and run live SM75 GPU kernel verification (< 64 MiB VRAM).
    #[arg(long, value_name = "MODEL_DIR")]
    verify_real_weights: Option<PathBuf>,

    /// CUDA device index used with `--verify-real-weights` (default: 0).
    #[arg(long, default_value_t = 0)]
    device: i32,

    /// Optional output path to write structured JSON verification report from `--verify-real-weights`.
    #[arg(long, value_name = "PATH")]
    verify_output_json: Option<PathBuf>,

    /// Boot the real multi-GPU engine on a Safetensors checkpoint, run coherent greedy generation
    /// + optional Prefill/Decode throughput benchmarks, verify P8 idle parking, and print JSON.
    #[arg(long, value_name = "MODEL_DIR")]
    bench_real_model: Option<PathBuf>,

    /// Prompt text used for the coherent generation test in `--bench-real-model`.
    #[arg(
        long,
        default_value = "Explain in three clear sentences why tensor parallelism speeds up large language model inference."
    )]
    prompt: String,

    /// Maximum new tokens to generate in `--bench-real-model` (default: 64).
    #[arg(long, default_value_t = 64)]
    max_new_tokens: u32,

    /// Optional comma-separated prompt token lengths for Prefill/Decode throughput sweeps (e.g. `512,2048,4096`).
    #[arg(long, value_name = "CSV")]
    prompt_lens: Option<String>,

    /// Concurrent sequences per throughput benchmark sweep in `--bench-real-model` (default: 1).
    #[arg(long, default_value_t = 1)]
    concurrency: u32,

    /// Optional comma-separated concurrency levels for `--bench-real-model` (e.g. `1,4`), overriding `--concurrency`.
    #[arg(long, value_name = "CSV")]
    concurrency_list: Option<String>,

    /// Enable `<think>` reasoning block in `--bench-real-model` prompt template.
    #[arg(long, default_value_t = false)]
    enable_thinking: bool,

    /// Optional output path to write structured JSON benchmark report from `--bench-real-model`.
    #[arg(long, value_name = "PATH")]
    bench_output_json: Option<PathBuf>,
}

fn resolve_local_model_dir(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || Path::new(trimmed).is_dir() {
        return trimmed.to_string();
    }
    let parts: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
    if parts.len() != 2 || parts.iter().any(|p| *p == "." || *p == "..") {
        return trimmed.to_string();
    }
    let (org, repo) = (parts[0], parts[1]);

    // 1. Check HuggingFace hub cache (`models--{org}--{repo}/refs/main` -> `snapshots/<rev>`).
    let mut hf_roots: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("HF_HUB_CACHE") {
        if !v.trim().is_empty() {
            hf_roots.push(PathBuf::from(v));
        }
    }
    if let Ok(v) = std::env::var("HF_HOME") {
        if !v.trim().is_empty() {
            hf_roots.push(PathBuf::from(v).join("hub"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            hf_roots.push(PathBuf::from(home).join(".cache/huggingface/hub"));
        }
    }
    hf_roots.push(PathBuf::from("/root/.cache/huggingface/hub"));
    hf_roots.push(PathBuf::from("/data/cache/huggingface/hub"));

    let hf_model_dir_name = format!("models--{org}--{repo}");
    for root in hf_roots {
        let model_root = root.join(&hf_model_dir_name);
        if !model_root.is_dir() {
            continue;
        }
        let ref_main = model_root.join("refs/main");
        if let Ok(rev) = std::fs::read_to_string(&ref_main) {
            let snap = model_root.join("snapshots").join(rev.trim());
            if snap.join("config.json").is_file() {
                return snap.display().to_string();
            }
        }
        let snaps_dir = model_root.join("snapshots");
        if let Ok(entries) = std::fs::read_dir(&snaps_dir) {
            let mut candidates: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir() && p.join("config.json").is_file())
                .collect();
            candidates.sort();
            if let Some(best) = candidates.pop() {
                return best.display().to_string();
            }
        }
    }

    // 2. Check ModelScope hub cache (`hub/models/{org}/{repo}` or `hub/{org}/{repo}`).
    let mut ms_roots: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("MODELSCOPE_CACHE") {
        if !v.trim().is_empty() {
            let base = PathBuf::from(v);
            ms_roots.push(base.join("hub/models"));
            ms_roots.push(base.join("hub"));
            ms_roots.push(base);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            let base = PathBuf::from(home).join(".cache/modelscope");
            ms_roots.push(base.join("hub/models"));
            ms_roots.push(base.join("hub"));
        }
    }
    ms_roots.push(PathBuf::from("/root/.cache/modelscope/hub/models"));
    ms_roots.push(PathBuf::from("/root/.cache/modelscope/hub"));

    for root in ms_roots {
        let cand = root.join(org).join(repo);
        if cand.join("config.json").is_file()
            || cand.join("model.safetensors").is_file()
            || cand.join("model.safetensors.index.json").is_file()
        {
            return cand.display().to_string();
        }
    }

    trimmed.to_string()
}

fn detect_arch_and_quant(
    cli: &Cli,
    resolved_model_path: &str,
) -> (ModelArch, QuantScheme, Option<AutoDetectedCheckpoint>) {
    let auto_det = if !resolved_model_path.is_empty()
        && Path::new(resolved_model_path).is_dir()
        && sm75_models::is_real_safetensors_dir(resolved_model_path)
    {
        match sm75_models::auto_detect_checkpoint(Path::new(resolved_model_path)) {
            Ok(det) => Some(det),
            Err(err) => {
                eprintln!(
                    "sm75-rt warning: failed to inspect Safetensors checkpoint at {resolved_model_path}: {err}"
                );
                None
            }
        }
    } else {
        None
    };

    let arch = if let Some(a) = cli.arch {
        let explicit: ModelArch = a.into();
        if let Some(ref det) = auto_det {
            if let Some(det_arch) = det.arch {
                if det_arch != explicit {
                    eprintln!(
                        "sm75-rt warning: explicit --arch {explicit:?} differs from auto-detected checkpoint arch {det_arch:?} ({:?}); using explicit --arch",
                        det.kind
                    );
                }
            }
        }
        explicit
    } else if let Some(det_arch) = auto_det.as_ref().and_then(|d| d.arch) {
        det_arch
    } else {
        detect_arch_fallback(cli, resolved_model_path)
    };

    let quant = if let Some(q) = cli.quant {
        let explicit: QuantScheme = q.into();
        if let Some(ref det) = auto_det {
            if let Some(det_quant) = det.quant {
                if det_quant != explicit {
                    eprintln!(
                        "sm75-rt warning: explicit --quant {explicit:?} differs from auto-detected checkpoint quant {det_quant:?} ({:?}); using explicit --quant",
                        det.kind
                    );
                }
            }
        }
        explicit
    } else if let Some(det_quant) = auto_det.as_ref().and_then(|d| d.quant) {
        det_quant
    } else {
        let lower = cli.model.to_ascii_lowercase();
        if lower.contains("fp8") {
            QuantScheme::Fp8
        } else {
            QuantScheme::Nvfp4Mixed
        }
    };

    (arch, quant, auto_det)
}

fn detect_arch_fallback(cli: &Cli, resolved_model_path: &str) -> ModelArch {
    if !resolved_model_path.is_empty() {
        let cfg_path = Path::new(resolved_model_path).join("config.json");
        if cfg_path.is_file() {
            if let Ok(geom) = ModelGeometry::from_hf_config_json(&cfg_path) {
                return geom.arch;
            }
        }
        let lower = cli.model.to_ascii_lowercase();
        if lower.contains("qwen3.8") || lower.contains("qwen38") || lower.contains("27b") {
            return ModelArch::Qwen38Dense27B;
        }
    }
    ModelArch::Qwen4Moe35BA3B
}

fn build_config_with_detection(
    cli: &Cli,
) -> std::result::Result<(Sm75Config, Option<AutoDetectedCheckpoint>), String> {
    let resolved_model_path = resolve_local_model_dir(&cli.model);
    let (arch, quant, auto_det) = detect_arch_and_quant(cli, &resolved_model_path);
    let served_model_name = cli
        .served_model_name
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            Path::new(&cli.model)
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| match (arch, quant) {
            (ModelArch::Qwen4Moe35BA3B, QuantScheme::Nvfp4Mixed) => {
                "Qwen4-35B-A3B-NVFP4".to_string()
            }
            (ModelArch::Qwen4Moe35BA3B, QuantScheme::Fp8) => "Qwen4-35B-A3B-FP8".to_string(),
            (ModelArch::Qwen38Dense27B, QuantScheme::Fp8) => "Qwen3.8-27B-FP8".to_string(),
            (ModelArch::Qwen38Dense27B, QuantScheme::Nvfp4Mixed) => "Qwen3.8-27B-NVFP4".to_string(),
        });

    let dp = cli.dp.max(1);
    let auto_topo = ParallelTopology::auto_for_gpus(cli.tp, arch, false);
    let topology = ParallelTopology {
        tp: cli.tp,
        ep: cli.ep.unwrap_or(auto_topo.ep),
        dcp: cli.dcp.unwrap_or(auto_topo.dcp),
        dp,
    };

    let spec_mode = match cli.spec_method {
        SpecMethodArg::Off => SpecMode::Off,
        SpecMethodArg::Mtp => SpecMode::Mtp {
            num_spec_tokens: cli.num_spec_tokens.unwrap_or(4),
        },
        SpecMethodArg::Dflash2 => {
            let draft_path = cli
                .draft_model
                .clone()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    "--draft-model is required when --spec-method dflash2 is selected".to_string()
                })?;
            let resolved_draft_path = resolve_local_model_dir(&draft_path);
            let k = cli.num_spec_tokens.unwrap_or(7);
            SpecMode::DFlash2 {
                draft_model_path: resolved_draft_path,
                num_spec_tokens: k,
                block_size: k + 1,
            }
        }
        SpecMethodArg::Dspark => {
            let draft_path = cli
                .draft_model
                .clone()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    "--draft-model is required when --spec-method dspark is selected".to_string()
                })?;
            let resolved_draft_path = resolve_local_model_dir(&draft_path);
            let k = cli.num_spec_tokens.unwrap_or(7);
            SpecMode::DSpark {
                draft_model_path: resolved_draft_path,
                num_spec_tokens: k,
                block_size: k,
                confidence_alpha: 1.0,
                markov_rank: 256,
            }
        }
    };

    let mut cfg = Sm75Config {
        model_path: resolved_model_path,
        served_model_name,
        arch,
        quant,
        dense_quant: cli.dense_quant.into(),
        lm_head_quant: cli.lm_head_quant.into(),
        int8_sqnr_min_db: cli.int8_sqnr_min_db,
        kv_dtype: cli.kv_cache_dtype.into(),
        max_model_len: cli.max_model_len,
        max_num_seqs: cli.max_num_seqs,
        max_num_batched_tokens: cli.max_num_batched_tokens,
        long_prefill_token_threshold: cli.long_prefill_token_threshold,
        gpu_memory_utilization: cli.gpu_memory_utilization,
        cpu_kv_offload_gib: cli.cpu_kv_offload_gib,
        disk_kv_offload_dir: cli.disk_kv_offload_dir.clone(),
        disk_kv_offload_gib: cli.disk_kv_offload_gib,
        moe_top_k: cli.moe_top_k.or(match arch {
            ModelArch::Qwen4Moe35BA3B => Some(8),
            ModelArch::Qwen38Dense27B => None,
        }),
        moe_norm_calibration: false,
        moe_alpha_max: 2.0,
        spec_mode,
        topology,
        max_images_per_prompt: cli.max_images_per_prompt,
        enable_cuda_graph: true,
        pstate_blocking_sync: true,
        profile_layers: cli.profile_layers,
        host: cli.host.clone(),
        port: cli.port,
        api_key: cli.api_key.clone().filter(|k| !k.is_empty()),
        vision_enabled: resolve_vision_enabled(cli.vision, sm75_core::parse_vision_env()),
        lm_head_certify_qpn4: sm75_core::parse_lm_head_certify_env(),
        prefill_stall_budget_ms: sm75_core::DEFAULT_PREFILL_STALL_BUDGET_MS,
        pure_phase_interleave: sm75_core::DEFAULT_PURE_PHASE_INTERLEAVE,
    };

    cfg.normalize_and_validate()
        .map_err(|e| e.to_string())?;
    Ok((cfg, auto_det))
}

#[cfg(test)]
fn build_config(cli: &Cli) -> std::result::Result<Sm75Config, String> {
    build_config_with_detection(cli).map(|(cfg, _)| cfg)
}

/// 24 GiB Turing SM75 VRAM budget (Titan RTX) used exclusively for offline `--check-config`
/// fallback when a profile exceeds 16 GiB Tesla T10 VRAM (`Sm75Error::OutOfKvBlocks`).
const TITAN_RTX_24GIB_BYTES: u64 = 24 * 1024 * 1024 * 1024;

fn plan_topology_for_check_config(cfg: &Sm75Config) -> Sm75Result<(EngineTopologyPlan, bool)> {
    match EngineTopologyPlan::from_config(cfg) {
        Ok(plan) => Ok((plan, false)),
        Err(Sm75Error::OutOfKvBlocks(_)) => {
            let plan = EngineTopologyPlan::from_config_with_gpu_mem(cfg, TITAN_RTX_24GIB_BYTES)?;
            Ok((plan, true))
        }
        Err(err) => Err(err),
    }
}

fn kv_stats_from_topology_plan(cfg: &Sm75Config, plan: &EngineTopologyPlan) -> KvPoolStats {
    let cpu_kv_bytes = if cfg.cpu_kv_offload_gib > 0.0 && cfg.cpu_kv_offload_gib.is_finite() {
        ((cfg.cpu_kv_offload_gib as f64) * 1024.0 * 1024.0 * 1024.0) as u64
    } else {
        0
    };
    KvPoolStats {
        total_blocks: plan.total_blocks_per_island.saturating_mul(plan.dp as u64),
        used_blocks: 0,
        page_size: 16u32.saturating_mul(cfg.topology.dcp.max(1)),
        gpu_kv_bytes_per_rank: plan.estimated_kv_bytes_per_rank,
        cpu_kv_bytes,
        effective_max_model_len: plan.effective_max_model_len,
        total_gpu_kv_tokens: plan.aggregate_gpu_kv_tokens,
        max_concurrency_ratio: plan.max_concurrency_ratio,
        padding_reclaimed_bytes_per_rank: 0,
        prefix_hit_tokens: 0,
        prefix_query_tokens: 0,
        cpu_to_gpu_bytes: 0,
        gpu_to_cpu_bytes: 0,
        preemptions: 0,
    }
}

fn load_host_vision_weights(
    inspector: &sm75_models::RealCheckpointInspector,
    geom: &VisionGeometry,
    prefix: &str,
) -> Sm75Result<VisionHostWeights> {
    let keys = VisionWeightKeys::new(prefix);
    let read_req = |name: String| -> Sm75Result<Vec<u16>> {
        let (data, _shape) = inspector.read_tensor_as_f16(&name)?;
        Ok(data)
    };
    let read_opt = |name: String| -> Sm75Result<Option<Vec<u16>>> {
        if inspector.has_tensor(&name) {
            let (data, _shape) = inspector.read_tensor_as_f16(&name)?;
            Ok(Some(data))
        } else {
            Ok(None)
        }
    };

    let patch_embed_weight = read_req(keys.patch_embed_proj_weight())?;
    let patch_embed_bias = read_opt(keys.patch_embed_proj_bias())?;
    let (pos_table, pos_shape) = inspector.read_tensor_as_f16(&keys.pos_embed_weight())?;
    let (table_grid_h, table_grid_w) = if pos_shape.len() == 2 && pos_shape[0] > 0 {
        let num_pos = pos_shape[0] as u32;
        let side = (num_pos as f64).sqrt().round() as u32;
        if side == 0 || side.saturating_mul(side) != num_pos {
            return Err(Sm75Error::Vision(format!(
                "visual pos_embed num_pos={num_pos} is not a positive perfect square"
            )));
        }
        (side, side)
    } else if pos_shape.len() == 3 && pos_shape[0] > 0 && pos_shape[1] > 0 {
        (pos_shape[0] as u32, pos_shape[1] as u32)
    } else {
        return Err(Sm75Error::Vision(format!(
            "unexpected visual pos_embed shape: {pos_shape:?}"
        )));
    };

    let mut layers = Vec::with_capacity(geom.depth as usize);
    for layer in 0..geom.depth {
        layers.push(VisionLayerHostWeights {
            norm1_weight: read_req(keys.block_norm1_weight(layer))?,
            norm1_bias: read_opt(keys.block_norm1_bias(layer))?,
            qkv_weight: read_req(keys.block_attn_qkv_weight(layer))?,
            qkv_bias: read_opt(keys.block_attn_qkv_bias(layer))?,
            proj_weight: read_req(keys.block_attn_proj_weight(layer))?,
            proj_bias: read_opt(keys.block_attn_proj_bias(layer))?,
            norm2_weight: read_req(keys.block_norm2_weight(layer))?,
            norm2_bias: read_opt(keys.block_norm2_bias(layer))?,
            mlp_fc1_weight: read_req(keys.block_mlp_fc1_weight(layer))?,
            mlp_fc1_bias: read_opt(keys.block_mlp_fc1_bias(layer))?,
            mlp_fc2_weight: read_req(keys.block_mlp_fc2_weight(layer))?,
            mlp_fc2_bias: read_opt(keys.block_mlp_fc2_bias(layer))?,
        });
    }

    let merger = VisionMergerHostWeights {
        use_postshuffle_norm: false,
        norm_weight: read_req(keys.merger_norm_weight())?,
        norm_bias: read_opt(keys.merger_norm_bias())?,
        fc1_weight: read_req(keys.merger_fc1_weight())?,
        fc1_bias: read_opt(keys.merger_fc1_bias())?,
        fc2_weight: read_req(keys.merger_fc2_weight())?,
        fc2_bias: read_opt(keys.merger_fc2_bias())?,
    };

    let mut deepstack_mergers = Vec::with_capacity(geom.deepstack_visual_indexes.len());
    for (tap_idx, &layer_idx) in geom.deepstack_visual_indexes.iter().enumerate() {
        deepstack_mergers.push((
            layer_idx,
            VisionMergerHostWeights {
                use_postshuffle_norm: true,
                norm_weight: read_req(keys.deepstack_merger_norm_weight(tap_idx))?,
                norm_bias: read_opt(keys.deepstack_merger_norm_bias(tap_idx))?,
                fc1_weight: read_req(keys.deepstack_merger_fc1_weight(tap_idx))?,
                fc1_bias: read_opt(keys.deepstack_merger_fc1_bias(tap_idx))?,
                fc2_weight: read_req(keys.deepstack_merger_fc2_weight(tap_idx))?,
                fc2_bias: read_opt(keys.deepstack_merger_fc2_bias(tap_idx))?,
            },
        ));
    }

    Ok(VisionHostWeights {
        patch_embed_weight,
        patch_embed_bias,
        pos_table,
        table_grid_h,
        table_grid_w,
        layers,
        merger,
        deepstack_mergers,
    })
}

fn load_vision_transformer(
    cfg: &Sm75Config,
    runtime: &Arc<CudaRuntime>,
) -> Sm75Result<(Option<Qwen3VisionTransformer>, PreprocessConfig, u32)> {
    if !cfg.vision_enabled {
        let geom = cfg.geometry();
        let vg = geom
            .vision
            .unwrap_or_else(|| VisionGeometry::qwen_default(geom.hidden_size));
        let spatial_merge_size = vg.spatial_merge_size.max(1);
        let preprocess_cfg = PreprocessConfig::from_geometry(&vg);
        tracing::info!(
            vision_enabled = false,
            "vision disabled (SM75_VISION=0); skipping Vision ViT weight load"
        );
        return Ok((None, preprocess_cfg, spatial_merge_size));
    }
    let model_dir = Path::new(&cfg.model_path);
    let geom = cfg.geometry();
    let cfg_json_path = model_dir.join("config.json");
    let raw_cfg_json = if cfg_json_path.is_file() {
        let raw = std::fs::read_to_string(&cfg_json_path)?;
        raw.contains("\"vision_config\"").then_some(raw)
    } else {
        None
    };
    let fallback_vg = geom
        .vision
        .unwrap_or_else(|| VisionGeometry::qwen_default(geom.hidden_size));
    let build_base_vit = |pp_override: Option<PreprocessConfig>| -> Sm75Result<Qwen3VisionTransformer> {
        let mut v = if let Some(ref raw_cfg) = raw_cfg_json {
            Qwen3VisionTransformer::from_config_json(raw_cfg)?
        } else {
            Qwen3VisionTransformer::new(fallback_vg.clone())?
        };
        if let Some(pp) = pp_override {
            v = v.with_preprocess(pp);
        }
        Ok(v)
    };
    let mut vit = build_base_vit(None)?;

    let spatial_merge_size = vit.geometry().spatial_merge_size.max(1);
    let mut preprocess_cfg = PreprocessConfig::from_geometry(vit.geometry());
    let pp_path = model_dir.join("preprocessor_config.json");
    if pp_path.is_file() {
        match preprocess_cfg.with_preprocessor_json_file(&pp_path) {
            Ok(loaded) => preprocess_cfg = loaded,
            Err(err) => tracing::warn!(
                path = %pp_path.display(),
                error = %err,
                "failed to parse preprocessor_config.json; using vision geometry defaults"
            ),
        }
    }
    vit = vit.with_preprocess(preprocess_cfg);

    let is_real = !cfg.model_path.is_empty() && sm75_models::is_real_safetensors_dir(&cfg.model_path);
    if !is_real {
        return Ok((Some(vit), preprocess_cfg, spatial_merge_size));
    }

    let inspector = sm75_models::RealCheckpointInspector::open(model_dir)?;
    let det = inspector.detect_model_arch();
    if !det.has_vision_encoder {
        tracing::info!(
            model_path = %cfg.model_path,
            "checkpoint contains no model.visual.* weights; disabling vision encoder"
        );
        return Ok((None, preprocess_cfg, spatial_merge_size));
    }

    let visual_prefix = det.visual_prefix.as_deref().unwrap_or("model.visual");
    let host_weights = load_host_vision_weights(&inspector, vit.geometry(), visual_prefix)?;
    if !runtime.is_mock() {
        let gpu_attempt: Sm75Result<Qwen3VisionTransformer> = (|| {
            runtime.set_device(0)?;
            let aot = sm75_models::try_load_aot_library()?;
            let gpu_weights =
                VisionGpuWeights::upload_from_host(runtime, vit.geometry(), &host_weights)?;
            let gpu_vit = vit.with_gpu_backend(
                Arc::clone(runtime),
                Arc::new(aot),
                gpu_weights,
                DEFAULT_VIT_ARENA_BYTES,
            )?;
            Ok(gpu_vit)
        })();
        match gpu_attempt {
            Ok(gpu_vit) => {
                tracing::info!(
                    prefix = visual_prefix,
                    layers = det.vision_block_count,
                    device_id = 0,
                    "attached real SM75 GPU Vision ViT weights"
                );
                return Ok((Some(gpu_vit), preprocess_cfg, spatial_merge_size));
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    device_id = 0,
                    "GPU Vision ViT initialization failed (OOM/AOT/device); falling back cleanly to exact FP16 host weights"
                );
                vit = build_base_vit(Some(preprocess_cfg))?;
            }
        }
    }

    vit = vit.with_host_weights(host_weights)?;
    tracing::info!(
        prefix = visual_prefix,
        layers = det.vision_block_count,
        "attached exact FP16 host Vision ViT weights"
    );
    Ok((Some(vit), preprocess_cfg, spatial_merge_size))
}

fn topology_plan_to_json(plan: &EngineTopologyPlan) -> serde_json::Value {
    let islands: Vec<serde_json::Value> = plan
        .island_plans
        .iter()
        .map(|isl| {
            serde_json::json!({
                "island_id": isl.island_id,
                "device_ids": isl.device_ids,
                "root_complex_ids": isl.root_complex_ids,
                "tp": isl.tp,
                "ep": isl.ep,
                "dcp": isl.dcp,
            })
        })
        .collect();
    serde_json::json!({
        "arch": plan.arch,
        "tp": plan.tp,
        "ep": plan.ep,
        "effective_ep": plan.effective_ep,
        "dcp": plan.dcp,
        "dp": plan.dp,
        "world_size": plan.world_size,
        "num_islands": plan.num_islands,
        "all_islands_disjoint": plan.all_islands_disjoint(),
        "island_plans": islands,
        "q_heads_per_rank": plan.q_heads_per_rank,
        "kv_heads_per_rank": plan.kv_heads_per_rank,
        "kv_replication_factor": plan.kv_replication_factor,
        "dcp_qsa_packed_m": plan.dcp_qsa_packed_m,
        "qsa_block_m_full": plan.qsa_block_m_full,
        "local_experts_per_rank": plan.local_experts_per_rank,
        "total_gpu_mem_bytes_per_rank": plan.total_gpu_mem_bytes_per_rank,
        "estimated_weights_and_overhead_bytes_per_rank": plan.estimated_weights_and_overhead_bytes_per_rank,
        "estimated_kv_bytes_per_rank": plan.estimated_kv_bytes_per_rank,
        "total_blocks_per_island": plan.total_blocks_per_island,
        "total_gpu_kv_tokens_per_island": plan.total_gpu_kv_tokens_per_island,
        "aggregate_gpu_kv_tokens": plan.aggregate_gpu_kv_tokens,
        "effective_max_model_len": plan.effective_max_model_len,
        "max_concurrency_ratio": (plan.max_concurrency_ratio * 100.0).round() / 100.0,
        "expected_pix_group_size": plan.expected_pix_group_size,
        "dual_root_complex": plan.dual_root_complex,
    })
}

fn format_ultra_combined_capacity_line(stats: &sm75_core::KvPoolStats) -> String {
    format!(
        "GPU KV cache size: {} tokens, Maximum concurrency for {} tokens per request: {:.2}x",
        stats.total_gpu_kv_tokens, stats.effective_max_model_len, stats.max_concurrency_ratio
    )
}

fn emit_startup_capacity_lines(stats: &sm75_core::KvPoolStats) {
    for line in stats.vllm_compat_startup_lines() {
        eprintln!("{line}");
    }
    // Single-line combined format matched verbatim by Ultra console's `standalone.mjs` regex.
    eprintln!("{}", format_ultra_combined_capacity_line(stats));
}

fn parse_u32_csv(raw: &str) -> std::result::Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let s = part.trim();
        if s.is_empty() {
            continue;
        }
        let v = s
            .parse::<u32>()
            .map_err(|_| format!("invalid integer '{s}' in CSV '{raw}'"))?;
        if v == 0 {
            return Err(format!("CSV '{raw}' contains 0; values must be >= 1"));
        }
        out.push(v);
    }
    Ok(out)
}

fn percentile_ms(sorted_ms: &[f64], pct: f64) -> f64 {
    if sorted_ms.is_empty() {
        return 0.0;
    }
    let idx = (((sorted_ms.len() - 1) as f64) * pct).round() as usize;
    sorted_ms[idx.min(sorted_ms.len() - 1)]
}

fn build_synthetic_prompt_tokens(tokenizer: &Sm75Tokenizer, target_len: usize) -> Vec<u32> {
    let base_text = concat!(
        "Large language model inference on SM75 Turing GPUs combines tensor parallelism, ",
        "expert parallelism, paged sparse attention, and gated delta rule recurrence to ",
        "deliver high throughput with compact NVFP4 quantization and low idle power. "
    );
    let mut chunk = tokenizer.encode_ordinary(base_text);
    if chunk.is_empty() {
        chunk = (1000u32..1064u32).collect();
    }
    let mut out = Vec::with_capacity(target_len);
    while out.len() < target_len {
        let rem = target_len - out.len();
        let take = rem.min(chunk.len());
        out.extend_from_slice(&chunk[..take]);
    }
    out
}

/// Proven 4xT10 dual-root-complex PCIe NCCL P2P defaults (`beta11` parity).
/// Without these, default NCCL disables cross-PIX P2P and falls back to CPU SHM/Socket.
const DEFAULT_NCCL_ENV: &[(&str, &str)] = &[
    ("NCCL_P2P_LEVEL", "SYS"),
    ("NCCL_P2P_DISABLE", "0"),
    ("NCCL_IB_DISABLE", "1"),
    ("NCCL_NET", "Socket"),
    ("NCCL_SOCKET_IFNAME", "lo"),
    ("NCCL_BUFFSIZE", "4194304"),
    ("NCCL_GIN_ENABLE", "0"),
    ("NCCL_SHM_DISABLE", "0"),
    ("NCCL_CUMEM_ENABLE", "0"),
    ("NCCL_IGNORE_CPU_AFFINITY", "1"),
];

fn apply_default_nccl_env_with<G, S>(mut is_set: G, mut set: S) -> Vec<(&'static str, &'static str)>
where
    G: FnMut(&str) -> bool,
    S: FnMut(&str, &str),
{
    let mut applied = Vec::new();
    for &(key, value) in DEFAULT_NCCL_ENV {
        if !is_set(key) {
            set(key, value);
            applied.push((key, value));
        }
    }
    applied
}

/// Apply proven 4xT10 PCIe NCCL P2P env defaults for any variable not already set by the user.
///
/// Must be called at the very top of `main()` before spawning worker threads (including the Tokio
/// runtime) or initializing CUDA/NCCL so `std::env::set_var` executes strictly single-threaded.
fn set_default_nccl_env() -> Vec<(&'static str, &'static str)> {
    let applied = apply_default_nccl_env_with(
        |k| std::env::var_os(k).is_some(),
        |k, v| std::env::set_var(k, v),
    );
    if !applied.is_empty() {
        tracing::debug!(
            defaults = ?applied,
            "applied default 4xT10 PCIe NCCL P2P environment variables"
        );
    }
    applied
}

async fn run_bench_real_model(
    mut cli: Cli,
    model_dir: PathBuf,
    applied_nccl_defaults: &[(&'static str, &'static str)],
) -> ExitCode {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(filter)
        .init();
    if !applied_nccl_defaults.is_empty() {
        tracing::debug!(
            defaults = ?applied_nccl_defaults,
            "applied default 4xT10 PCIe NCCL P2P environment variables"
        );
    }

    let resolved_model_dir = PathBuf::from(resolve_local_model_dir(&model_dir.display().to_string()));
    cli.model = resolved_model_dir.display().to_string();

    let prompt_lens = match cli.prompt_lens.as_deref() {
        Some(csv) => match parse_u32_csv(csv) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("invalid --prompt-lens: {e}");
                return ExitCode::from(2);
            }
        },
        None => Vec::new(),
    };
    let concurrencies = match cli.concurrency_list.as_deref() {
        Some(csv) => match parse_u32_csv(csv) {
            Ok(v) if !v.is_empty() => v,
            Ok(_) => vec![cli.concurrency.max(1)],
            Err(e) => {
                eprintln!("invalid --concurrency-list: {e}");
                return ExitCode::from(2);
            }
        },
        None => vec![cli.concurrency.max(1)],
    };
    let max_conc = concurrencies.iter().copied().max().unwrap_or(1);
    if cli.max_num_seqs < max_conc {
        cli.max_num_seqs = max_conc;
    }

    let (cfg, auto_det) = match build_config_with_detection(&cli) {
        Ok(pair) => pair,
        Err(msg) => {
            eprintln!("sm75-rt --bench-real-model configuration error: {msg}");
            return ExitCode::from(2);
        }
    };
    if let Some(ref det) = auto_det {
        tracing::info!(
            kind = det.kind.as_str(),
            arch = ?det.arch,
            quant = ?det.quant,
            layers = det.num_layers,
            experts = det.num_experts,
            has_mtp = det.has_mtp,
            has_vision = det.has_vision_encoder,
            "auto-detected Safetensors checkpoint"
        );
    }

    let tokenizer = match Sm75Tokenizer::from_dir(&resolved_model_dir) {
        Ok(tok) => Arc::new(tok),
        Err(err) => {
            eprintln!(
                "sm75-rt --bench-real-model failed to load tokenizer from {}: {err}",
                resolved_model_dir.display()
            );
            return ExitCode::FAILURE;
        }
    };

    let runtime = match CudaRuntime::new_real() {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("sm75-rt --bench-real-model requires real CUDA GPUs: {err}");
            return ExitCode::FAILURE;
        }
    };

    let load_start = Instant::now();
    let engine = match Sm75Engine::start(cfg.clone(), runtime) {
        Ok(e) => Arc::new(e),
        Err(err) => {
            eprintln!("sm75-rt --bench-real-model failed to boot Sm75Engine: {err}");
            return ExitCode::FAILURE;
        }
    };
    let load_secs = load_start.elapsed().as_secs_f64();

    if !engine.uses_real_weights() {
        eprintln!(
            "sm75-rt --bench-real-model: engine did not load real GPU weights (check libvllm_sm75_aot.so & Safetensors directory)"
        );
        engine.shutdown();
        return ExitCode::FAILURE;
    }

    let kv_stats = engine.kv_stats();
    emit_startup_capacity_lines(&kv_stats);

    // ------------------------------------------------------------------
    // 1. Live Real-Weight Coherent Greedy Generation Test
    // ------------------------------------------------------------------
    let chat_msgs = [ChatMessage::user(&cli.prompt)];
    let chat_opts = ChatEncodingOptions {
        enable_thinking: cli.enable_thinking,
        add_generation_prompt: true,
        ..Default::default()
    };
    let encoded_prompt = match match cfg.arch {
        ModelArch::Qwen4Moe35BA3B => Qwen4ChatEncoder::new(&tokenizer).encode(&chat_msgs, &chat_opts),
        ModelArch::Qwen38Dense27B => {
            let tpl = tokenizer
                .chat_template()
                .and_then(|src| Qwen38ChatTemplate::new(src).ok())
                .unwrap_or_default();
            tpl.encode(&tokenizer, &chat_msgs, &chat_opts)
        }
    } {
        Ok(enc) => enc,
        Err(err) => {
            eprintln!("failed to encode chat prompt: {err}");
            engine.shutdown();
            return ExitCode::FAILURE;
        }
    };

    let prompt_tokens = encoded_prompt.token_ids;
    let prompt_len = prompt_tokens.len();
    let stop_ids = tokenizer.special_tokens().default_stop_token_ids();
    let greedy_sampling = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 1,
        max_tokens: cli.max_new_tokens.max(1),
        stop_token_ids: stop_ids,
        seed: Some(0),
        ..Default::default()
    };

    let gen_start = Instant::now();
    let mut rx = match engine.submit_request(
        "bench-coherent-0".to_string(),
        prompt_tokens,
        greedy_sampling,
        None,
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("failed to submit coherent generation request: {err}");
            engine.shutdown();
            return ExitCode::FAILURE;
        }
    };

    let mut generated_ids: Vec<u32> = Vec::new();
    let mut ttft_ms = 0.0f64;
    let mut first_tok_at: Option<Instant> = None;
    let mut prev_tok_at: Option<Instant> = None;
    let mut itl_ms_samples: Vec<f64> = Vec::new();
    let mut finish_reason: Option<String> = None;

    while let Some(delta) = rx.recv().await {
        let now = Instant::now();
        if !delta.token_ids.is_empty() {
            if first_tok_at.is_none() {
                ttft_ms = now.duration_since(gen_start).as_secs_f64() * 1000.0;
                first_tok_at = Some(now);
            } else if let Some(prev) = prev_tok_at {
                let dt_ms = now.duration_since(prev).as_secs_f64() * 1000.0;
                itl_ms_samples.push(dt_ms / (delta.token_ids.len() as f64));
            }
            prev_tok_at = Some(now);
            generated_ids.extend_from_slice(&delta.token_ids);
        }
        if delta.finished {
            finish_reason = delta.finish_reason;
            break;
        }
    }
    let gen_total_s = gen_start.elapsed().as_secs_f64().max(1e-6);
    let decode_phase_s = first_tok_at
        .map(|t0| Instant::now().duration_since(t0).as_secs_f64())
        .unwrap_or(gen_total_s)
        .max(1e-6);
    let decode_tok_s = if generated_ids.len() > 1 {
        ((generated_ids.len() - 1) as f64) / decode_phase_s
    } else {
        (generated_ids.len() as f64) / gen_total_s
    };
    let generated_text = tokenizer.decode(&generated_ids, true);

    itl_ms_samples.sort_by(|a, b| a.total_cmp(b));
    let itl_avg_ms = if itl_ms_samples.is_empty() {
        0.0
    } else {
        itl_ms_samples.iter().sum::<f64>() / (itl_ms_samples.len() as f64)
    };
    let gen_ok = !generated_ids.is_empty()
        && !finish_reason
            .as_deref()
            .is_some_and(|r| r.starts_with("error:"));

    // ------------------------------------------------------------------
    // 2. Optional Prefill & Decode Throughput Sweeps (`--prompt-lens`)
    // ------------------------------------------------------------------
    let mut throughput_sweeps = Vec::new();
    let sweep_decode_tokens = cli.max_new_tokens.clamp(16, 64);

    for &plen in &prompt_lens {
        let base_prompt = build_synthetic_prompt_tokens(&tokenizer, plen as usize);
        for &conc in &concurrencies {
            let sweep_start = Instant::now();
            let mut tasks = Vec::with_capacity(conc as usize);
            for s in 0..conc {
                let eng = Arc::clone(&engine);
                let mut p_toks = base_prompt.clone();
                // Slightly perturb the first token per concurrent request for realistic distinct batches.
                if let Some(first) = p_toks.first_mut() {
                    *first = first.wrapping_add(s);
                }
                let req_id = format!("bench-p{plen}-c{conc}-r{s}");
                let sampling = SamplingParams {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 1,
                    max_tokens: sweep_decode_tokens,
                    seed: Some(s as u64),
                    ..Default::default()
                };
                tasks.push(tokio::spawn(async move {
                    let t_sub = Instant::now();
                    let mut rx = eng.submit_request(req_id, p_toks, sampling, None)?;
                    let mut first_at: Option<Instant> = None;
                    let mut last_at: Option<Instant> = None;
                    let mut gen_cnt = 0usize;
                    let mut err_reason: Option<String> = None;
                    while let Some(d) = rx.recv().await {
                        let now = Instant::now();
                        if !d.token_ids.is_empty() {
                            if first_at.is_none() {
                                first_at = Some(now);
                            }
                            last_at = Some(now);
                            gen_cnt += d.token_ids.len();
                        }
                        if d.finished {
                            if d.finish_reason
                                .as_deref()
                                .is_some_and(|r| r.starts_with("error:"))
                            {
                                err_reason = d.finish_reason;
                            }
                            break;
                        }
                    }
                    let ttft_s = first_at
                        .map(|t| t.duration_since(t_sub).as_secs_f64())
                        .unwrap_or_else(|| t_sub.elapsed().as_secs_f64());
                    let dec_s = match (first_at, last_at) {
                        (Some(f), Some(l)) if l > f => l.duration_since(f).as_secs_f64(),
                        _ => t_sub.elapsed().as_secs_f64().max(1e-6),
                    };
                    Sm75Result::Ok((ttft_s, dec_s, gen_cnt, err_reason))
                }));
            }

            let mut ttft_list = Vec::new();
            let mut dec_secs_list = Vec::new();
            let mut total_gen = 0usize;
            let mut sweep_err: Option<String> = None;
            for task in tasks {
                match task.await {
                    Ok(Ok((ttft_s, dec_s, gcnt, err_r))) => {
                        ttft_list.push(ttft_s);
                        dec_secs_list.push(dec_s);
                        total_gen += gcnt;
                        if sweep_err.is_none() {
                            sweep_err = err_r;
                        }
                    }
                    Ok(Err(e)) => {
                        if sweep_err.is_none() {
                            sweep_err = Some(e.to_string());
                        }
                    }
                    Err(e) => {
                        if sweep_err.is_none() {
                            sweep_err = Some(e.to_string());
                        }
                    }
                }
            }
            let wall_s = sweep_start.elapsed().as_secs_f64().max(1e-6);
            let ttft_max_s = ttft_list
                .iter()
                .copied()
                .fold(0.0f64, f64::max)
                .max(1e-6);
            let ttft_avg_ms = if ttft_list.is_empty() {
                0.0
            } else {
                (ttft_list.iter().sum::<f64>() / (ttft_list.len() as f64)) * 1000.0
            };
            let dec_max_s = dec_secs_list
                .iter()
                .copied()
                .fold(0.0f64, f64::max)
                .max(1e-6);
            let prefill_tok_s = ((plen as f64) * (conc as f64)) / ttft_max_s;
            let gen_after_first = total_gen.saturating_sub(conc as usize);
            let decode_tok_s_agg = if gen_after_first > 0 {
                (gen_after_first as f64) / dec_max_s
            } else {
                (total_gen as f64) / wall_s
            };
            let decode_tok_s_per_seq = decode_tok_s_agg / (conc as f64);
            let itl_ms = if decode_tok_s_per_seq > 0.0 {
                1000.0 / decode_tok_s_per_seq
            } else {
                0.0
            };

            throughput_sweeps.push(serde_json::json!({
                "prompt_len": plen,
                "concurrency": conc,
                "decode_tokens_target": sweep_decode_tokens,
                "total_generated_tokens": total_gen,
                "ttft_avg_ms": (ttft_avg_ms * 100.0).round() / 100.0,
                "ttft_max_ms": (ttft_max_s * 1000.0 * 100.0).round() / 100.0,
                "prefill_tok_per_s": (prefill_tok_s * 100.0).round() / 100.0,
                "decode_tok_per_s_agg": (decode_tok_s_agg * 100.0).round() / 100.0,
                "decode_tok_per_s_per_seq": (decode_tok_s_per_seq * 100.0).round() / 100.0,
                "itl_avg_ms": (itl_ms * 100.0).round() / 100.0,
                "wall_s": (wall_s * 1000.0).round() / 1000.0,
                "error": sweep_err,
            }));
        }
    }

    // ------------------------------------------------------------------
    // 3. P8 Idle Parking Verification & Per-GPU VRAM Snapshot
    // ------------------------------------------------------------------
    let mut workers_idle_parked = false;
    for _ in 0..50 {
        if engine.all_workers_idle() {
            workers_idle_parked = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let vram_weights_kv = engine.worker_vram_reports();
    let vram_live = engine.gpu_mem_info();
    let mut per_gpu_vram = Vec::new();
    for (idx, &(dev, free_b, total_b)) in vram_live.iter().enumerate() {
        let used_b = total_b.saturating_sub(free_b);
        let (w_b, k_b) = vram_weights_kv
            .get(idx)
            .map(|&(_, w, k)| (w, k))
            .unwrap_or((0, 0));
        per_gpu_vram.push(serde_json::json!({
            "device_id": dev,
            "weights_mib": w_b / (1024 * 1024),
            "kv_cache_mib": k_b / (1024 * 1024),
            "used_mib": used_b / (1024 * 1024),
            "free_mib": free_b / (1024 * 1024),
            "total_mib": total_b / (1024 * 1024),
        }));
    }

    let spec_snap = engine.metrics().spec_snapshot(cfg.spec_mode.method_name());
    let cuda_graph_replays = engine.cuda_graph_replays();
    let cuda_graph_captures = engine.cuda_graph_captures();
    let has_nccl = engine.has_nccl();
    let dcp_size = cfg.topology.dcp.max(1);

    let report = serde_json::json!({
        "status": if gen_ok { "passed" } else { "failed" },
        "engine_runtime": ENGINE_RUNTIME_NAME,
        "model_dir": resolved_model_dir.display().to_string(),
        "served_model_name": cfg.served_model_name,
        "topology": {
            "tp": cfg.topology.tp,
            "ep": cfg.topology.ep,
            "dcp": cfg.topology.dcp,
            "dp": cfg.topology.dp,
        },
        "dcp_size": dcp_size,
        "has_nccl": has_nccl,
        "spec_method": cfg.spec_mode.method_name(),
        "mean_accepted_tokens": (spec_snap.mean_acceptance_length * 100.0).round() / 100.0,
        "spec_decode_stats": spec_snap,
        "cuda_graph_captures": cuda_graph_captures,
        "cuda_graph_replays": cuda_graph_replays,
        "dense_quant": cfg.dense_quant.as_str(),
        "lm_head_quant": cfg.lm_head_quant.as_str(),
        "int8_sqnr_min_db": cfg.int8_sqnr_min_db,
        "kv_cache_dtype": format!("{:?}", cfg.kv_dtype),
        "moe_top_k": cfg.effective_moe_top_k(),
        "watch_your_norms_active": cfg.moe_norm_calibration,
        "startup_load_seconds": (load_secs * 100.0).round() / 100.0,
        "kv_pool_stats": kv_stats,
        "per_gpu_vram": per_gpu_vram,
        "p8_idle_check": {
            "blocking_sync_enabled": cfg.pstate_blocking_sync,
            "all_workers_parked_idle": workers_idle_parked,
        },
        "generation_test": {
            "prompt": cli.prompt,
            "prompt_tokens": prompt_len,
            "max_new_tokens": cli.max_new_tokens,
            "generated_tokens": generated_ids.len(),
            "finish_reason": finish_reason,
            "ttft_ms": (ttft_ms * 100.0).round() / 100.0,
            "itl_avg_ms": (itl_avg_ms * 100.0).round() / 100.0,
            "itl_p50_ms": (percentile_ms(&itl_ms_samples, 0.50) * 100.0).round() / 100.0,
            "itl_p95_ms": (percentile_ms(&itl_ms_samples, 0.95) * 100.0).round() / 100.0,
            "decode_tok_per_s": (decode_tok_s * 100.0).round() / 100.0,
            "e2e_tok_per_s": ((generated_ids.len() as f64 / gen_total_s) * 100.0).round() / 100.0,
            "generated_token_ids": generated_ids,
            "generated_text": generated_text,
        },
        "throughput_sweeps": throughput_sweeps,
    });

    engine.shutdown();

    let json = match serde_json::to_string_pretty(&report) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to serialize benchmark JSON: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(ref out_path) = cli.bench_output_json {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        if let Err(e) = std::fs::write(out_path, format!("{json}\n")) {
            eprintln!("failed to write {}: {e}", out_path.display());
            return ExitCode::FAILURE;
        }
    }
    println!("{json}");

    if gen_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn main() -> ExitCode {
    // Apply proven 4xT10 PCIe NCCL P2P defaults while strictly single-threaded
    // (before Tokio spawns worker threads, CudaRuntime::new_real, or Sm75Engine::start).
    let applied_nccl_defaults = set_default_nccl_env();

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("failed to initialize tokio runtime: {e}");
            return ExitCode::FAILURE;
        }
    };
    rt.block_on(async_main(applied_nccl_defaults))
}

async fn async_main(applied_nccl_defaults: Vec<(&'static str, &'static str)>) -> ExitCode {
    let cli = Cli::parse();

    match cli.command {
        Some(Command::Doctor(ref args)) => {
            return doctor::run_doctor(args);
        }
        Some(Command::AuditPtx(ref args)) => {
            return audit_ptx::run_audit_ptx(args);
        }
        Some(Command::Plan(ref args)) => {
            let (cfg, _) = match build_config_with_detection(&cli) {
                Ok(pair) => pair,
                Err(msg) => {
                    eprintln!("sm75-rt plan configuration error: {msg}");
                    return ExitCode::from(2);
                }
            };
            return plan::run_plan(&cfg, args);
        }
        Some(Command::Serve) | None => {}
    }

    if let Some(model_dir) = cli.bench_real_model.clone() {
        return run_bench_real_model(cli, model_dir, &applied_nccl_defaults).await;
    }

    if let Some(ref model_dir) = cli.verify_real_weights {
        match sm75_models::verify_real_weights_dir(model_dir, cli.device) {
            Ok(report) => {
                let json = match serde_json::to_string_pretty(&report) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("failed to serialize real-weight verification report: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                if let Some(ref out_path) = cli.verify_output_json {
                    if let Some(parent) = out_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            let _ = std::fs::create_dir_all(parent);
                        }
                    }
                    if let Err(e) = std::fs::write(out_path, format!("{json}\n")) {
                        eprintln!("failed to write {}: {e}", out_path.display());
                        return ExitCode::FAILURE;
                    }
                }
                println!("{json}");
                return if report.passed {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                };
            }
            Err(err) => {
                eprintln!("sm75-rt --verify-real-weights failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let (cfg, auto_det) = match build_config_with_detection(&cli) {
        Ok(pair) => pair,
        Err(msg) => {
            eprintln!("sm75-rt configuration error: {msg}");
            return ExitCode::from(2);
        }
    };

    if cli.check_config {
        let (topo_plan, used_24gib_fallback) = match plan_topology_for_check_config(&cfg) {
            Ok(pair) => pair,
            Err(err) => {
                eprintln!("sm75-rt topology validation error: {err}");
                return ExitCode::from(2);
            }
        };
        if used_24gib_fallback {
            eprintln!(
                "sm75-rt notice: profile exceeds 16 GiB T10 VRAM; validated against 24 GiB SM75 Titan RTX"
            );
        }
        let kv_stats = kv_stats_from_topology_plan(&cfg, &topo_plan);
        let geom = cfg.geometry();
        let mut safe_cfg = cfg.clone();
        if safe_cfg.api_key.is_some() {
            safe_cfg.api_key = Some("***".to_string());
        }
        let mut capacity_lines = kv_stats.vllm_compat_startup_lines();
        capacity_lines.push(format_ultra_combined_capacity_line(&kv_stats));

        let report = serde_json::json!({
            "engine_runtime": ENGINE_RUNTIME_NAME,
            "status": "valid",
            "supported_real_model": sm75_models::is_supported_real_model(cfg.arch, cfg.quant),
            "auto_detected_checkpoint": auto_det,
            "config": safe_cfg,
            "topology_plan": topology_plan_to_json(&topo_plan),
            "watch_your_norms": {
                "is_moe": geom.num_experts > 0,
                "k_train": geom.k_train,
                "effective_moe_top_k": cfg.effective_moe_top_k(),
                "token_alpha_enabled": cfg.moe_norm_calibration,
                "moe_alpha_max": cfg.moe_alpha_max,
            },
            "kv_pool_stats": kv_stats,
            "startup_capacity_lines": capacity_lines,
        });

        emit_startup_capacity_lines(&kv_stats);
        match serde_json::to_string_pretty(&report) {
            Ok(json) => {
                println!("{json}");
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("failed to serialize config report: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    let kv_stats = match plan_topology_for_check_config(&cfg) {
        Ok((topo_plan, _)) => kv_stats_from_topology_plan(&cfg, &topo_plan),
        Err(_) => estimate_kv_stats(&cfg),
    };

    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
    if !applied_nccl_defaults.is_empty() {
        tracing::debug!(
            defaults = ?applied_nccl_defaults,
            "applied default 4xT10 PCIe NCCL P2P environment variables"
        );
    }
    if let Some(ref det) = auto_det {
        tracing::info!(
            kind = det.kind.as_str(),
            arch = ?det.arch,
            quant = ?det.quant,
            is_draft = det.is_draft,
            layers = det.num_layers,
            experts = det.num_experts,
            has_mtp = det.has_mtp,
            has_vision = det.has_vision_encoder,
            shards = det.shard_count,
            tensors = det.tensor_count,
            "auto-detected Safetensors checkpoint routing"
        );
        if det.is_draft {
            tracing::warn!(
                model_path = %cfg.model_path,
                "detected DSpark draft checkpoint passed as --model; pass it via --draft-model instead"
            );
        }
    }

    let tokenizer = if !cfg.model_path.is_empty() && Path::new(&cfg.model_path).is_dir() {
        match Sm75Tokenizer::from_dir(Path::new(&cfg.model_path)) {
            Ok(tok) => Arc::new(tok),
            Err(err) if cli.mock_engine => {
                tracing::warn!(error = %err, "using fallback byte tokenizer in --mock-engine mode");
                Arc::new(Sm75Tokenizer::fallback_byte())
            }
            Err(err) => {
                tracing::error!(error = %err, path = %cfg.model_path, "failed to load tokenizer");
                return ExitCode::FAILURE;
            }
        }
    } else if cli.mock_engine {
        Arc::new(Sm75Tokenizer::fallback_byte())
    } else {
        tracing::error!(
            model_path = %cfg.model_path,
            "model directory not found; pass a valid --model path or use --mock-engine"
        );
        return ExitCode::FAILURE;
    };

    tracing::info!(
        runtime = ENGINE_RUNTIME_NAME,
        model = %cfg.served_model_name,
        arch = ?cfg.arch,
        quant = ?cfg.quant,
        dense_quant = cfg.dense_quant.as_str(),
        lm_head_quant = cfg.lm_head_quant.as_str(),
        int8_sqnr_min_db = cfg.int8_sqnr_min_db,
        kv_dtype = ?cfg.kv_dtype,
        spec_method = cfg.spec_mode.method_name(),
        moe_top_k = cfg.effective_moe_top_k(),
        watch_your_norms = cfg.moe_norm_calibration,
        tp = cfg.topology.tp,
        ep = cfg.topology.ep,
        dcp = cfg.topology.dcp,
        dp = cfg.topology.dp,
        vision_enabled = cfg.vision_enabled,
        mock_engine = cli.mock_engine,
        "starting sm75-rt runtime"
    );

    let executor: Arc<dyn RequestExecutor> = if cli.mock_engine {
        emit_startup_capacity_lines(&kv_stats);
        Arc::new(
            EchoMockExecutor::new(cfg.clone(), Arc::clone(&tokenizer))
                .with_parser_kind(cli.parser.into()),
        )
    } else {
        let allow_synthetic = std::env::var("SM75_ALLOW_SYNTHETIC_GPU").as_deref() == Ok("1");
        if !allow_synthetic && !sm75_models::is_supported_real_model(cfg.arch, cfg.quant) {
            tracing::error!(
                arch = ?cfg.arch,
                quant = ?cfg.quant,
                "sm75-rt real-weight GPU serving supports Qwen4-(NVFP4/FP8) and Qwen3.8-27B-(FP8/NVFP4); exiting so Ultra can fall back to vLLM"
            );
            return ExitCode::FAILURE;
        }
        let num_gpus = cfg.topology.world_size().max(1);
        let runtime = CudaRuntime::try_real_or_mock(num_gpus as usize);
        let engine = match Sm75Engine::start(cfg.clone(), Arc::clone(&runtime)) {
            Ok(e) => Arc::new(e),
            Err(err) => {
                tracing::error!(error = %err, "failed to initialize Sm75Engine");
                return ExitCode::FAILURE;
            }
        };
        if !allow_synthetic && !engine.uses_real_weights() {
            tracing::error!(
                model_path = %cfg.model_path,
                "sm75-rt did not attach real GPU weights; exiting so Ultra can fall back to vLLM"
            );
            engine.shutdown();
            return ExitCode::FAILURE;
        }
        let live_kv_stats = engine.kv_stats();
        emit_startup_capacity_lines(&live_kv_stats);
        let (vision, preprocess_cfg, spatial_merge_size) = if !cfg.vision_enabled {
            let geom = cfg.geometry();
            let vg = geom
                .vision
                .unwrap_or_else(|| VisionGeometry::qwen_default(geom.hidden_size));
            let sm = vg.spatial_merge_size.max(1);
            let pp = PreprocessConfig::from_geometry(&vg);
            tracing::info!(
                vision_enabled = false,
                estimated_vram_saved_gib = 0.96_f64,
                "vision disabled (SM75_VISION=0 / --vision off): skipping 27L Vision ViT load on GPU 0 (reclaiming ~0.96 GiB VRAM and 1-3s startup)"
            );
            (None, pp, sm)
        } else {
            match load_vision_transformer(&cfg, &runtime) {
                Ok(v) => v,
                Err(err) => {
                    tracing::error!(
                        model_path = %cfg.model_path,
                        error = %err,
                        "failed to load Vision ViT weights; refusing to degrade to synthetic mock"
                    );
                    engine.shutdown();
                    return ExitCode::FAILURE;
                }
            }
        };
        Arc::new(EngineServerAdapter {
            engine,
            vision,
            vision_enabled: cfg.vision_enabled,
            tokenizer: Arc::clone(&tokenizer),
            preprocess_cfg,
            spatial_merge_size,
            parser_kind: cli.parser.into(),
        })
    };
    let state = Arc::new(ServerState::new(executor, tokenizer));

    let ip: IpAddr = match cfg.host.parse() {
        Ok(addr) => addr,
        Err(e) => {
            tracing::error!(host = %cfg.host, error = %e, "invalid --host address");
            return ExitCode::from(2);
        }
    };
    let bind_addr = SocketAddr::new(ip, cfg.port);

    let exec_for_shutdown = Arc::clone(&state.executor);
    let serve_res = serve(state, bind_addr).await;
    if let Err(e) = serve_res {
        tracing::error!(error = %e, "sm75-rt server exited with error");
        exec_for_shutdown.shutdown();
        return ExitCode::FAILURE;
    }
    exec_for_shutdown.shutdown();
    if exec_for_shutdown.shutdown_drain_failed() {
        tracing::error!("sm75-rt exiting with failure due to KV drain/flush errors during shutdown");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_auto_max_len_and_watch_your_norms() {
        let cli = Cli::try_parse_from([
            "sm75-rt",
            "--arch",
            "qwen4",
            "--quant",
            "nvfp4",
            "--kv-cache-dtype",
            "nvfp4",
            "--max-model-len",
            "-1",
            "--moe-top-k",
            "4",
            "--spec-method",
            "dflash2",
            "--draft-model",
            "/models/dflash2",
            "--num-spec-tokens",
            "7",
            "--tp",
            "4",
            "--ep",
            "4",
            "--dcp",
            "2",
            "--check-config",
        ])
        .unwrap();

        let cfg = build_config(&cli).unwrap();
        assert_eq!(cfg.max_model_len, -1);
        assert_eq!(cfg.effective_moe_top_k(), 4);
        assert!(cfg.moe_norm_calibration, "k=4 != k_train=8 must enable token_alpha");
        assert_eq!(cfg.spec_mode.method_name(), "dflash2");
        assert_eq!(cfg.topology.tp, 4);
        assert_eq!(cfg.topology.ep, 4);
        assert_eq!(cfg.topology.dcp, 2);

        let stats = estimate_kv_stats(&cfg);
        let combined = format_ultra_combined_capacity_line(&stats);
        assert!(combined.contains("GPU KV cache size:"));
        assert!(combined.contains("Maximum concurrency for"));
    }

    #[test]
    fn cli_parses_qwen38_dspark_and_auto_keyword() {
        let cli = Cli::try_parse_from([
            "sm75-rt",
            "--arch",
            "qwen38",
            "--quant",
            "fp8",
            "--kv-cache-dtype",
            "fp8",
            "--max-model-len",
            "auto",
            "--spec-method",
            "dspark",
            "--draft-model",
            "/models/dspark",
            "--tp",
            "8",
            "--check-config",
        ])
        .unwrap();

        let cfg = build_config(&cli).unwrap();
        assert_eq!(cfg.arch, ModelArch::Qwen38Dense27B);
        assert_eq!(cfg.max_model_len, -1);
        assert!(!cfg.moe_norm_calibration);
        assert_eq!(cfg.spec_mode.method_name(), "dspark");
        assert_eq!(cfg.topology.tp, 8);
        assert_eq!(cfg.topology.dcp, 4);
    }

    #[test]
    fn cli_parses_verify_real_weights_flags() {
        let cli = Cli::try_parse_from([
            "sm75-rt",
            "--verify-real-weights",
            "/models/RadixArk/Qwen4-35B-A3B-NVFP4",
            "--device",
            "2",
            "--verify-output-json",
            "/tmp/verify.json",
        ])
        .unwrap();
        assert_eq!(
            cli.verify_real_weights.as_deref(),
            Some(Path::new("/models/RadixArk/Qwen4-35B-A3B-NVFP4"))
        );
        assert_eq!(cli.device, 2);
        assert_eq!(
            cli.verify_output_json.as_deref(),
            Some(Path::new("/tmp/verify.json"))
        );
    }

    #[test]
    fn cli_parses_bench_real_model_flags() {
        let cli = Cli::try_parse_from([
            "sm75-rt",
            "--bench-real-model",
            "/models/RadixArk/Qwen4-35B-A3B-NVFP4",
            "--tp",
            "4",
            "--ep",
            "4",
            "--kv-cache-dtype",
            "nvfp4",
            "--prompt",
            "Hello Qwen4",
            "--max-new-tokens",
            "32",
            "--prompt-lens",
            "512,2048,4096",
            "--concurrency-list",
            "1,4",
            "--bench-output-json",
            "/tmp/bench.json",
        ])
        .unwrap();
        assert_eq!(
            cli.bench_real_model.as_deref(),
            Some(Path::new("/models/RadixArk/Qwen4-35B-A3B-NVFP4"))
        );
        assert_eq!(cli.tp, 4);
        assert_eq!(cli.ep, Some(4));
        assert_eq!(cli.prompt, "Hello Qwen4");
        assert_eq!(cli.max_new_tokens, 32);
        assert_eq!(parse_u32_csv(cli.prompt_lens.as_deref().unwrap()).unwrap(), vec![512, 2048, 4096]);
        assert_eq!(
            parse_u32_csv(cli.concurrency_list.as_deref().unwrap()).unwrap(),
            vec![1, 4]
        );
        assert_eq!(
            cli.bench_output_json.as_deref(),
            Some(Path::new("/tmp/bench.json"))
        );
    }

    #[test]
    fn default_nccl_env_applies_missing_and_preserves_overrides() {
        let store = std::cell::RefCell::new(std::collections::HashMap::<String, String>::new());
        store
            .borrow_mut()
            .insert("NCCL_P2P_LEVEL".to_string(), "NVL".to_string());
        store
            .borrow_mut()
            .insert("NCCL_BUFFSIZE".to_string(), "16777216".to_string());

        let applied = apply_default_nccl_env_with(
            |k| store.borrow().contains_key(k),
            |k, v| {
                store.borrow_mut().insert(k.to_string(), v.to_string());
            },
        );

        let store = store.into_inner();
        assert_eq!(DEFAULT_NCCL_ENV.len(), 10);
        assert!(DEFAULT_NCCL_ENV.contains(&("NCCL_BUFFSIZE", "4194304")));
        assert_eq!(applied.len(), 8);
        assert_eq!(store.get("NCCL_P2P_LEVEL").map(String::as_str), Some("NVL"));
        assert_eq!(store.get("NCCL_BUFFSIZE").map(String::as_str), Some("16777216"));
        assert_eq!(store.get("NCCL_P2P_DISABLE").map(String::as_str), Some("0"));
        assert_eq!(store.get("NCCL_IB_DISABLE").map(String::as_str), Some("1"));
        assert_eq!(store.get("NCCL_NET").map(String::as_str), Some("Socket"));
        assert_eq!(store.get("NCCL_SOCKET_IFNAME").map(String::as_str), Some("lo"));
        assert_eq!(store.get("NCCL_GIN_ENABLE").map(String::as_str), Some("0"));
        assert_eq!(store.get("NCCL_SHM_DISABLE").map(String::as_str), Some("0"));
        assert_eq!(store.get("NCCL_CUMEM_ENABLE").map(String::as_str), Some("0"));
        assert_eq!(
            store.get("NCCL_IGNORE_CPU_AFFINITY").map(String::as_str),
            Some("1")
        );
        assert_eq!(store.get("NCCL_ALGO"), None);
    }

    #[test]
    fn cli_defaults_kv_cache_dtype_to_fp8_and_allows_all_overrides() {
        let cli = Cli::try_parse_from(["sm75-rt", "--check-config"]).unwrap();
        let cfg = build_config(&cli).unwrap();
        assert_eq!(cfg.kv_dtype, KvCacheDType::Fp8);

        for (raw, expected) in [
            ("fp16", KvCacheDType::Fp16),
            ("fp8", KvCacheDType::Fp8),
            ("nvfp4", KvCacheDType::Nvfp4),
        ] {
            let cli_ovr = Cli::try_parse_from([
                "sm75-rt",
                "--kv-cache-dtype",
                raw,
                "--check-config",
            ])
            .unwrap();
            let cfg_ovr = build_config(&cli_ovr).unwrap();
            assert_eq!(cfg_ovr.kv_dtype, expected);
        }
    }

    #[test]
    fn cli_defaults_dense_and_lm_head_quant_and_allows_all_combos() {
        let cli = Cli::try_parse_from(["sm75-rt", "--check-config"]).unwrap();
        let cfg = build_config(&cli).unwrap();
        assert_eq!(cfg.dense_quant, DenseQuantMode::Int8Group128);
        assert_eq!(cfg.lm_head_quant, LmHeadQuantMode::W8A16);
        assert_eq!(cfg.int8_sqnr_min_db, 35.0);

        for (dense_raw, dense_exp) in [
            ("int8-group128", DenseQuantMode::Int8Group128),
            ("w8a16", DenseQuantMode::W8A16),
            ("fp16", DenseQuantMode::Fp16),
        ] {
            for (lm_raw, lm_exp) in [
                ("w8a16", LmHeadQuantMode::W8A16),
                ("fp16", LmHeadQuantMode::Fp16),
                ("int8-group128", LmHeadQuantMode::Int8Group128),
            ] {
                let cli_ovr = Cli::try_parse_from([
                    "sm75-rt",
                    "--dense-quant",
                    dense_raw,
                    "--lm-head-quant",
                    lm_raw,
                    "--int8-sqnr-min-db",
                    "38.5",
                    "--kv-cache-dtype",
                    "nvfp4",
                    "--spec-method",
                    "dflash2",
                    "--draft-model",
                    "/models/dflash2",
                    "--check-config",
                ])
                .unwrap();
                let cfg_ovr = build_config(&cli_ovr).unwrap();
                assert_eq!(cfg_ovr.dense_quant, dense_exp);
                assert_eq!(cfg_ovr.lm_head_quant, lm_exp);
                assert_eq!(cfg_ovr.int8_sqnr_min_db, 38.5);
                assert_eq!(cfg_ovr.kv_dtype, KvCacheDType::Nvfp4);
                assert_eq!(cfg_ovr.spec_mode.method_name(), "dflash2");
            }
        }
    }

    #[test]
    fn check_config_topology_plan_8gpu_tp8_dcp4_and_dp2_tp4() {
        let cli_tp8 = Cli::try_parse_from([
            "sm75-rt",
            "--arch",
            "qwen4",
            "--quant",
            "nvfp4",
            "--kv-cache-dtype",
            "nvfp4",
            "--tp",
            "8",
            "--ep",
            "8",
            "--dcp",
            "4",
            "--dp",
            "1",
            "--check-config",
        ])
        .unwrap();
        let cfg_tp8 = build_config(&cli_tp8).unwrap();
        let plan_tp8 = EngineTopologyPlan::from_config(&cfg_tp8).unwrap();
        assert_eq!(plan_tp8.world_size, 8);
        assert_eq!(plan_tp8.num_islands, 1);
        assert_eq!(plan_tp8.local_experts_per_rank, 32);
        assert_eq!(plan_tp8.dcp_qsa_packed_m, 8);
        assert!(plan_tp8.qsa_block_m_full);
        assert!(plan_tp8.dual_root_complex);
        assert!(plan_tp8.all_islands_disjoint());
        let json_tp8 = topology_plan_to_json(&plan_tp8);
        assert_eq!(json_tp8["world_size"], 8);
        assert_eq!(json_tp8["all_islands_disjoint"], true);

        let cli_dp2 = Cli::try_parse_from([
            "sm75-rt",
            "--arch",
            "qwen4",
            "--quant",
            "nvfp4",
            "--kv-cache-dtype",
            "nvfp4",
            "--tp",
            "4",
            "--ep",
            "4",
            "--dcp",
            "2",
            "--dp",
            "2",
            "--check-config",
        ])
        .unwrap();
        let cfg_dp2 = build_config(&cli_dp2).unwrap();
        let plan_dp2 = EngineTopologyPlan::from_config(&cfg_dp2).unwrap();
        assert_eq!(plan_dp2.world_size, 8);
        assert_eq!(plan_dp2.num_islands, 2);
        assert_eq!(plan_dp2.island_plans[0].device_ids, vec![0, 1, 2, 3]);
        assert_eq!(plan_dp2.island_plans[1].device_ids, vec![4, 5, 6, 7]);
        assert!(plan_dp2.all_islands_disjoint());
        assert!(plan_dp2.dual_root_complex);

        let cli_bad = Cli::try_parse_from([
            "sm75-rt",
            "--arch",
            "qwen4",
            "--tp",
            "4",
            "--ep",
            "8",
            "--dcp",
            "2",
            "--dp",
            "2",
            "--check-config",
        ])
        .unwrap();
        assert!(build_config(&cli_bad).is_err());

        // Default quant when omitted without a checkpoint dir remains Nvfp4Mixed.
        let cli_def = Cli::try_parse_from(["sm75-rt", "--check-config"]).unwrap();
        assert_eq!(build_config(&cli_def).unwrap().quant, QuantScheme::Nvfp4Mixed);
        let cli_fp8 = Cli::try_parse_from(["sm75-rt", "--quant", "fp8", "--check-config"]).unwrap();
        assert_eq!(build_config(&cli_fp8).unwrap().quant, QuantScheme::Fp8);

        // Unified topology contract: 8-GPU Qwen4 defaults to ep=4, dcp=4 when omitted.
        let cli_8gpu_auto = Cli::try_parse_from([
            "sm75-rt",
            "--arch",
            "qwen4",
            "--tp",
            "8",
            "--dp",
            "1",
            "--check-config",
        ])
        .unwrap();
        let cfg_8gpu_auto = build_config(&cli_8gpu_auto).unwrap();
        assert_eq!(cfg_8gpu_auto.topology.ep, 4);
        assert_eq!(cfg_8gpu_auto.topology.dcp, 4);
        let plan_8gpu_auto = EngineTopologyPlan::from_config(&cfg_8gpu_auto).unwrap();
        let stats_8gpu_auto = kv_stats_from_topology_plan(&cfg_8gpu_auto, &plan_8gpu_auto);
        assert_eq!(stats_8gpu_auto.total_gpu_kv_tokens, plan_8gpu_auto.aggregate_gpu_kv_tokens);
        assert_eq!(stats_8gpu_auto.gpu_kv_bytes_per_rank, plan_8gpu_auto.estimated_kv_bytes_per_rank);
        assert_eq!(stats_8gpu_auto.effective_max_model_len, plan_8gpu_auto.effective_max_model_len);

        // DP=4 x TP=2 on Qwen4 derives per-island TP=2 defaults (ep=2, dcp=1) instead of world=8 defaults.
        let cli_dp4_tp2 = Cli::try_parse_from([
            "sm75-rt",
            "--arch",
            "qwen4",
            "--tp",
            "2",
            "--dp",
            "4",
            "--check-config",
        ])
        .unwrap();
        let cfg_dp4_tp2 = build_config(&cli_dp4_tp2).unwrap();
        assert_eq!(cfg_dp4_tp2.topology.ep, 2);
        assert_eq!(cfg_dp4_tp2.topology.dcp, 1);
        assert!(EngineTopologyPlan::from_config(&cfg_dp4_tp2).unwrap().dual_root_complex);
    }

    #[test]
    fn check_config_24gib_titan_fallback_only_for_out_of_kv_blocks() {
        // 1. Default 16 GiB T10 path: Qwen4-NVFP4 TP4 fits without fallback.
        let cli_t10 = Cli::try_parse_from([
            "sm75-rt",
            "--arch",
            "qwen4",
            "--quant",
            "nvfp4",
            "--kv-cache-dtype",
            "nvfp4",
            "--tp",
            "4",
            "--ep",
            "4",
            "--dcp",
            "2",
            "--dp",
            "1",
            "--check-config",
        ])
        .unwrap();
        let cfg_t10 = build_config(&cli_t10).unwrap();
        let (plan_t10, used_fb_t10) = plan_topology_for_check_config(&cfg_t10).unwrap();
        assert!(!used_fb_t10);
        assert_eq!(plan_t10.total_gpu_mem_bytes_per_rank, 16 * 1024 * 1024 * 1024);

        // 2. Qwen4-FP8 TP2 exceeds 16 GiB T10 (OutOfKvBlocks) -> falls back to 24 GiB Titan RTX.
        let cli_titan = Cli::try_parse_from([
            "sm75-rt",
            "--arch",
            "qwen4",
            "--quant",
            "fp8",
            "--kv-cache-dtype",
            "fp8",
            "--tp",
            "2",
            "--ep",
            "1",
            "--dcp",
            "1",
            "--dp",
            "1",
            "--check-config",
        ])
        .unwrap();
        let cfg_titan = build_config(&cli_titan).unwrap();
        assert!(matches!(
            EngineTopologyPlan::from_config(&cfg_titan),
            Err(Sm75Error::OutOfKvBlocks(_))
        ));
        let (plan_titan, used_fb_titan) = plan_topology_for_check_config(&cfg_titan).unwrap();
        assert!(used_fb_titan);
        assert_eq!(plan_titan.total_gpu_mem_bytes_per_rank, TITAN_RTX_24GIB_BYTES);
        assert!(plan_titan.estimated_kv_bytes_per_rank > 0);

        // 3. InvalidConfig (ep=8 on tp=4) is rejected upfront by build_config() and must NOT
        // trigger 24 GiB fallback in plan_topology_for_check_config().
        let cli_bad = Cli::try_parse_from([
            "sm75-rt",
            "--arch",
            "qwen4",
            "--tp",
            "4",
            "--ep",
            "8",
            "--dcp",
            "2",
            "--dp",
            "2",
            "--check-config",
        ])
        .unwrap();
        assert!(build_config(&cli_bad).is_err());
        let cfg_bad = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            topology: ParallelTopology {
                tp: 4,
                ep: 8,
                dcp: 2,
                dp: 2,
            },
            ..Default::default()
        };
        assert!(matches!(
            plan_topology_for_check_config(&cfg_bad),
            Err(Sm75Error::InvalidConfig(_))
        ));
    }

    #[test]
    fn cli_vision_flag_and_diagnostic_subcommands_preserve_compat() {
        assert!(resolve_vision_enabled(VisionArg::Auto, true));
        assert!(!resolve_vision_enabled(VisionArg::Auto, false));
        assert!(!resolve_vision_enabled(VisionArg::Off, true));
        assert!(!resolve_vision_enabled(VisionArg::Off, false));

        let cli_off = Cli::try_parse_from(["sm75-rt", "--vision", "off", "--check-config"]).unwrap();
        assert_eq!(cli_off.vision, VisionArg::Off);
        assert!(cli_off.command.is_none());
        assert!(!build_config(&cli_off).unwrap().vision_enabled);

        let cli_serve =
            Cli::try_parse_from(["sm75-rt", "serve", "--model", "/models/qwen4", "--port", "9000"])
                .unwrap();
        assert!(matches!(cli_serve.command, Some(Command::Serve)));
        assert_eq!(cli_serve.model, "/models/qwen4");
        assert_eq!(cli_serve.port, 9000);

        let cli_doc = Cli::try_parse_from(["sm75-rt", "doctor", "--json", "--skip-p2p"]).unwrap();
        match cli_doc.command {
            Some(Command::Doctor(ref d)) => {
                assert!(d.json);
                assert!(d.skip_p2p);
            }
            other => panic!("expected Doctor subcommand, got {other:?}"),
        }

        let cli_plan_after = Cli::try_parse_from([
            "sm75-rt",
            "plan",
            "--model",
            "/models/qwen4",
            "--tp",
            "4",
            "--vision",
            "off",
            "--pack",
            "/cache/rank0.sm75pack",
            "--json",
        ])
        .unwrap();
        assert_eq!(cli_plan_after.model, "/models/qwen4");
        assert_eq!(cli_plan_after.tp, 4);
        assert_eq!(cli_plan_after.vision, VisionArg::Off);
        match cli_plan_after.command {
            Some(Command::Plan(ref p)) => {
                assert!(p.json);
                assert_eq!(p.pack.as_deref(), Some(Path::new("/cache/rank0.sm75pack")));
            }
            other => panic!("expected Plan subcommand, got {other:?}"),
        }

        let cli_plan_before =
            Cli::try_parse_from(["sm75-rt", "--model", "/models/qwen4", "plan", "--json"]).unwrap();
        assert_eq!(cli_plan_before.model, "/models/qwen4");
        assert!(matches!(cli_plan_before.command, Some(Command::Plan(_))));

        let cli_audit = Cli::try_parse_from([
            "sm75-rt",
            "audit-ptx",
            "--strict",
            "--aot-so",
            "/opt/libvllm_sm75_aot.so",
            "--humming-so",
            "/opt/libhumming_sm75_aot.so",
            "--json",
        ])
        .unwrap();
        match cli_audit.command {
            Some(Command::AuditPtx(ref a)) => {
                assert!(a.strict);
                assert!(a.json);
                assert_eq!(
                    a.aot_so.as_deref(),
                    Some(Path::new("/opt/libvllm_sm75_aot.so"))
                );
                assert_eq!(
                    a.humming_so.as_deref(),
                    Some(Path::new("/opt/libhumming_sm75_aot.so"))
                );
            }
            other => panic!("expected AuditPtx subcommand, got {other:?}"),
        }
    }

    #[test]
    fn vision_disabled_adapter_rejects_image_requests_with_clear_400_message() {
        let rt = CudaRuntime::new_mock(2, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            vision_enabled: false,
            topology: ParallelTopology::auto_for_gpus(2, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let engine = Arc::new(Sm75Engine::start(cfg.clone(), rt).unwrap());
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let vg = cfg
            .geometry()
            .vision
            .unwrap_or_else(|| VisionGeometry::qwen_default(cfg.geometry().hidden_size));
        let adapter = EngineServerAdapter {
            engine: Arc::clone(&engine),
            vision: None,
            vision_enabled: false,
            tokenizer: tok,
            preprocess_cfg: PreprocessConfig::from_geometry(&vg),
            spatial_merge_size: vg.spatial_merge_size.max(1),
            parser_kind: ParserKind::Qwen4,
        };
        let err = adapter
            .decode_images_from_sources(&["/tmp/img.png"], 8)
            .unwrap_err();
        assert_eq!(err.to_string(), "invalid configuration: vision disabled (SM75_VISION=0)");
        assert!(err.to_string().contains("vision disabled (SM75_VISION=0)"));
        engine.shutdown();
    }
}
