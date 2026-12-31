use crate::grammar::CompiledGrammarConstraint;
use serde::{Deserialize, Serialize};
use sm75_core::step::{DecodedVideo, MediaInput};
use sm75_core::{
    DecodedImage, EngineHandle, EngineMetrics, KvPoolStats, ModelArch, QuantScheme, RequestId,
    Result, SamplingParams, Sm75Config, Sm75Error, SpecMode, TokenDelta, TokenLogprobEntry,
};
use sm75_engine::{BoxedTokenGrammar, TokenGrammarController};
use sm75_tokenizer::{ParserKind, Sm75Tokenizer};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

/// Adapter bridging `sm75-server`'s `CompiledGrammarConstraint` + `Arc<Sm75Tokenizer>` into
/// `sm75_engine::TokenGrammarController` without introducing a circular crate dependency.
pub struct GrammarControllerAdapter {
    constraint: CompiledGrammarConstraint,
    tokenizer: Arc<Sm75Tokenizer>,
}

impl GrammarControllerAdapter {
    pub fn new(constraint: CompiledGrammarConstraint, tokenizer: Arc<Sm75Tokenizer>) -> Self {
        Self {
            constraint,
            tokenizer,
        }
    }

    pub fn into_boxed(self) -> BoxedTokenGrammar {
        Box::new(self)
    }

    pub fn inner(&self) -> &CompiledGrammarConstraint {
        &self.constraint
    }

    pub fn inner_mut(&mut self) -> &mut CompiledGrammarConstraint {
        &mut self.constraint
    }
}

impl TokenGrammarController for GrammarControllerAdapter {
    fn vocab_size(&self) -> usize {
        self.constraint.vocab_size()
    }

    fn next_token_mask(&mut self) -> Result<Option<Arc<[u32]>>> {
        self.constraint.compute_mask()
    }

    fn accept_token(&mut self, token_id: u32) -> Result<bool> {
        let out = self.constraint.commit_token(token_id, &self.tokenizer)?;
        Ok(out.stop)
    }

    fn is_finished(&self) -> bool {
        self.constraint.is_finished()
    }
}

/// Convenience helper wrapping a `CompiledGrammarConstraint` into `sm75_engine::BoxedTokenGrammar`.
pub fn adapt_compiled_grammar(
    constraint: CompiledGrammarConstraint,
    tokenizer: Arc<Sm75Tokenizer>,
) -> BoxedTokenGrammar {
    GrammarControllerAdapter::new(constraint, tokenizer).into_boxed()
}

/// Per-DP-island real telemetry snapshot bridged from `sm75_engine::IslandStatus`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DpIslandMetric {
    pub island_id: usize,
    pub device_ids: Vec<i32>,
    pub root_complex_ids: Vec<u32>,
    pub healthy: bool,
    pub is_idle: bool,
    pub active_requests: u32,
    pub queued_tokens: u64,
    pub kv_usage_ratio: f64,
    pub kv_used_blocks: u64,
    pub kv_total_blocks: u64,
    pub prefix_hit_tokens: u64,
    pub prefix_query_tokens: u64,
    pub tracked_prefix_blocks: usize,
    pub routed_requests_total: u64,
    pub prefix_hit_requests_total: u64,
    pub overload_redirects_total: u64,
    pub unhealthy_failovers_total: u64,
    pub cuda_graph_captures: u64,
    pub cuda_graph_replays: u64,
}

/// Aggregate DP router and island telemetry bridged from `Sm75Engine`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DpTelemetrySummary {
    pub num_islands: usize,
    pub healthy_islands: usize,
    pub total_routed_requests: u64,
    pub total_prefix_hits: u64,
    pub total_overload_redirects: u64,
    pub total_unhealthy_failovers: u64,
    pub islands: Vec<DpIslandMetric>,
}

/// Snapshot of L3 V5 `O_DIRECT` SSD prefix cache telemetry bridged into `/metrics` (Contract C-107).
///
/// Mirrors `sm75_kvcache::SsdKvMetricsSnapshot` field-for-field so `sm75-server` exports all 7
/// `sm75_ssd_kv_*` metrics without adding a direct `sm75-kvcache` dependency or conflicting with
/// concurrent `sm75-core/src/metrics.rs` edits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SsdKvTelemetrySnapshot {
    pub used_bytes: u64,
    pub quota_bytes: u64,
    pub restore_bytes_total: u64,
    pub last_restore_mib_per_s: f64,
    pub hit_tokens_total: u64,
    pub skipped_quota_total: u64,
    pub d2_defer_timeouts_total: u64,
}

/// Default `Retry-After` hint (seconds) emitted when `Sm75Error::CapacityUnavailable` surfaces.
pub const DEFAULT_CAPACITY_RETRY_AFTER_SECS: u64 = 1;

/// Non-destructive classification of `Sm75Error` at the executor/server boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionErrorDisposition {
    /// Transient cache-tier / capacity backpressure (retryable HTTP 503 + `Retry-After`).
    RetryableCapacity {
        message: String,
        retry_after_secs: u64,
    },
    /// Invalid client request or configuration error (HTTP 400).
    InvalidRequest(String),
    /// Non-retryable internal failure (HTTP 500).
    Internal(String),
}

/// Returns `true` when `err` represents retryable cache-tier pressure (`CapacityUnavailable`).
#[inline]
pub fn is_retryable_capacity_error(err: &Sm75Error) -> bool {
    matches!(err, Sm75Error::CapacityUnavailable(_))
}

/// Classify `Sm75Error` so `CapacityUnavailable` never crashes workers or tears down SSE sessions
/// as an unrecoverable HTTP 500 error.
pub fn classify_execution_error(err: Sm75Error) -> ExecutionErrorDisposition {
    match err {
        Sm75Error::CapacityUnavailable(msg) => {
            tracing::warn!(
                error = %msg,
                retry_after_secs = DEFAULT_CAPACITY_RETRY_AFTER_SECS,
                "cache-tier capacity unavailable; returning retryable backpressure"
            );
            ExecutionErrorDisposition::RetryableCapacity {
                message: msg,
                retry_after_secs: DEFAULT_CAPACITY_RETRY_AFTER_SECS,
            }
        }
        Sm75Error::InvalidConfig(msg) | Sm75Error::Tokenizer(msg) | Sm75Error::Vision(msg) => {
            ExecutionErrorDisposition::InvalidRequest(msg)
        }
        other => ExecutionErrorDisposition::Internal(other.to_string()),
    }
}

/// Non-destructive submit error handler carrying the request identifier for structured logging.
pub fn handle_submit_error(request_id: &str, err: Sm75Error) -> ExecutionErrorDisposition {
    match err {
        Sm75Error::CapacityUnavailable(msg) => {
            tracing::warn!(
                request_id = %request_id,
                error = %msg,
                retry_after_secs = DEFAULT_CAPACITY_RETRY_AFTER_SECS,
                "request deferred due to temporary cache-tier CapacityUnavailable"
            );
            ExecutionErrorDisposition::RetryableCapacity {
                message: msg,
                retry_after_secs: DEFAULT_CAPACITY_RETRY_AFTER_SECS,
            }
        }
        other => classify_execution_error(other),
    }
}

/// Log non-zero OpenAI additive `frequency_penalty` / `presence_penalty` once per request
/// without mis-mapping them onto multiplicative `repetition_penalty`.
pub fn log_unsupported_additive_penalties(
    request_id: &str,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
) {
    let fp = frequency_penalty.filter(|v| v.is_finite() && *v != 0.0);
    let pp = presence_penalty.filter(|v| v.is_finite() && *v != 0.0);
    if fp.is_some() || pp.is_some() {
        tracing::warn!(
            request_id = %request_id,
            frequency_penalty = ?fp,
            presence_penalty = ?pp,
            "preserving non-zero additive frequency_penalty/presence_penalty without mapping to multiplicative repetition_penalty"
        );
    }
}

/// Video input representation passed from HTTP gateways to `RequestExecutor::decode_videos_from_sources`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VideoInputSource {
    /// Ordered list of frame image sources (`data:image/...;base64,...`, `file://`, or local path).
    FrameList(Vec<String>),
    /// Single video container (`data:video/<fmt>;base64,...`, `file://`, or local path).
    DataUrlOrPath(String),
}

/// Unified inference request submitted from `sm75-server` to `RequestExecutor` (`sm75-engine` or mock).
#[derive(Debug, Clone)]
pub struct ExecutionRequest {
    pub request_id: RequestId,
    pub prompt_token_ids: Vec<u32>,
    pub sampling: SamplingParams,
    pub images: Vec<DecodedImage>,
    /// Ordered multimodal media items (`MediaInput::Image` / `MediaInput::Video`) preserving exact
    /// prompt reading order (e.g. `[image, video, image]`). When empty, adapters fall back to `images`.
    pub media: Vec<MediaInput>,
    pub mm_block_hashes: Vec<[u8; 32]>,
    pub vision_token_positions: Vec<u32>,
    pub enable_thinking: bool,
    pub has_tools: bool,
    pub first_tool_name: Option<String>,
}

/// Execution boundary between `sm75-server` and `sm75-engine` (implemented by the real
/// engine in Wave 2 and by `EchoMockExecutor` for standalone Wave 1 server testing).
pub trait RequestExecutor: EngineHandle + Send + Sync {
    /// Enqueue a tokenized prompt + optional multimodal images and stream token deltas.
    fn submit(&self, req: ExecutionRequest) -> Result<mpsc::UnboundedReceiver<TokenDelta>>;

    /// Optional grammar-aware submission entry point allowing `sm75-server` to pass a compiled
    /// `sm75_engine::TokenGrammarController` (`BoxedTokenGrammar`) straight to `Sm75Engine`.
    /// Defaults to `self.submit(req)` for backward compatibility with existing executors.
    fn submit_with_grammar(
        &self,
        req: ExecutionRequest,
        _grammar: Option<BoxedTokenGrammar>,
    ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
        self.submit(req)
    }

    /// Best-effort request cancellation when a client disconnects.
    fn cancel(&self, _request_id: &str) {}

    /// Output parser family for this model (`Qwen4`, `Qwen3Coder`, or `MuseGlimmer`).
    fn parser_kind(&self) -> ParserKind {
        match self.config().arch {
            ModelArch::MuseGlimmer15_30B => ParserKind::MuseGlimmer,
            ModelArch::Qwen4Moe35BA3B | ModelArch::Qwen38Dense27B => ParserKind::Qwen4,
        }
    }

    /// Whether speculative decoding is currently active.
    fn spec_enabled(&self) -> bool {
        !matches!(self.config().spec_mode, SpecMode::Off)
    }

    /// Optional hook allowing runtime adapters (`sm75-rt`) to decode up to `max_images`
    /// sources via `sm75_vision::{decode_image_sources, compute_images_mm_block_hashes}`
    /// (and `sm75_vision::preprocess_muse_image` for `ModelArch::MuseGlimmer15_30B`).
    ///
    /// Returning `Ok(None)` instructs `sm75-server` to use its built-in lightweight decoder.
    fn decode_images_from_sources(
        &self,
        sources: &[&str],
        max_images: usize,
    ) -> Result<Option<(Vec<DecodedImage>, Vec<[u8; 32]>)>> {
        let _ = (sources, max_images);
        Ok(None)
    }

    /// Optional hook allowing runtime adapters (`sm75-rt`) to estimate exact merged visual
    /// token counts per decoded image via `sm75_vision::estimate_decoded_image_tokens`
    /// (or `sm75_vision::estimate_muse_image_tokens(..., 4096)` for `ModelArch::MuseGlimmer15_30B`).
    fn estimate_image_token_counts(
        &self,
        images: &[DecodedImage],
        default_image_tokens: usize,
    ) -> Result<Vec<usize>> {
        Ok(vec![default_image_tokens; images.len()])
    }

    /// Decode video sources (frame lists or local/base64 video containers) into `DecodedVideo`s.
    /// Runtime adapters (`sm75-rt`) override this to invoke `sm75_vision::decode_video_source`.
    fn decode_videos_from_sources(
        &self,
        sources: &[VideoInputSource],
        fps_override: Option<f32>,
        max_frames_override: Option<u32>,
    ) -> Result<Vec<DecodedVideo>> {
        let cfg = self.config();
        if !cfg.vision_enabled {
            return Err(Sm75Error::InvalidConfig(
                "vision disabled (SM75_VISION=0)".to_string(),
            ));
        }
        let max_videos = cfg.max_videos_per_prompt as usize;
        if max_videos == 0 && !sources.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "video input is disabled (max_videos_per_prompt=0)".to_string(),
            ));
        }
        if sources.len() > max_videos {
            return Err(Sm75Error::InvalidConfig(format!(
                "request contains {} videos, exceeding max_videos_per_prompt={max_videos}",
                sources.len()
            )));
        }
        let fps = fps_override.unwrap_or(cfg.video_fps);
        let max_frames = max_frames_override.unwrap_or(cfg.video_max_frames);
        crate::media_policy::decode_fallback_video_sources(sources, fps, max_frames)
    }

    /// Estimate per-temporal-slice `(midpoint_ts_sec, num_merged_tokens)` for each decoded video.
    /// Runtime adapters (`sm75-rt`) override this via `sm75_vision::estimate_video_frame_tokens`.
    fn estimate_video_frame_token_counts(
        &self,
        videos: &[DecodedVideo],
    ) -> Result<Vec<Vec<(f32, usize)>>> {
        let arch = self.config().arch;
        let mut out = Vec::with_capacity(videos.len());
        for vid in videos {
            if vid.frames.is_empty() {
                return Err(Sm75Error::Vision(
                    "cannot estimate video tokens for empty video (0 frames)".to_string(),
                ));
            }
            let fallback_fps = if vid.fps.is_finite() && vid.fps > 0.0 {
                vid.fps.max(0.25)
            } else {
                2.0
            };
            if arch == ModelArch::MuseGlimmer15_30B {
                let mut slices = Vec::with_capacity(vid.frames.len());
                for (idx, frame) in vid.frames.iter().enumerate() {
                    let ts = vid
                        .timestamps_sec
                        .get(idx)
                        .copied()
                        .filter(|v| v.is_finite())
                        .unwrap_or_else(|| (idx as f32) / fallback_fps);
                    let n_tok = estimate_muse_image_tokens_pure(frame.height, frame.width, 4096)?;
                    slices.push((ts, n_tok));
                }
                out.push(slices);
            } else {
                let mut padded_ts: Vec<f32> = (0..vid.frames.len())
                    .map(|i| {
                        vid.timestamps_sec
                            .get(i)
                            .copied()
                            .filter(|v| v.is_finite())
                            .unwrap_or_else(|| (i as f32) / fallback_fps)
                    })
                    .collect();
                if padded_ts.len() % 2 != 0 {
                    let last = *padded_ts.last().unwrap_or(&0.0);
                    padded_ts.push(last);
                }
                let mut slices = Vec::with_capacity(padded_ts.len() / 2);
                for pair in padded_ts.chunks_exact(2) {
                    let midpoint = 0.5 * (pair[0] + pair[1]);
                    slices.push((midpoint, crate::routes::DEFAULT_IMAGE_TOKENS_FALLBACK));
                }
                out.push(slices);
            }
        }
        Ok(out)
    }

    /// Whether the loaded model checkpoint includes an active native `audio_tower`.
    fn has_audio_tower(&self) -> bool {
        false
    }

    /// Configured multimodal media limits `(max_images, max_videos, video_fps, video_max_frames)`.
    fn media_limits(&self) -> (u32, u32, f32, u32) {
        let cfg = self.config();
        (
            cfg.max_images_per_prompt,
            cfg.max_videos_per_prompt,
            cfg.video_fps,
            cfg.video_max_frames,
        )
    }

    /// Optional real DP island/router telemetry bridged from `Sm75Engine`.
    /// Returns `None` when running standalone mock without an engine instance.
    fn dp_telemetry(&self) -> Option<DpTelemetrySummary> {
        None
    }

    /// Optional L3 V5 SSD prefix cache telemetry bridged from `KvCacheManager::ssd_kv_metrics()`.
    /// Returns `None` when SSD caching is disabled or unbridged.
    fn ssd_kv_telemetry(&self) -> Option<SsdKvTelemetrySnapshot> {
        None
    }

    /// Optional post-probe live GPU runtime facts/overrides reported by `Sm75Engine`
    /// (`GET /v1/runtime/config` & `/health` introspection, Contract C-703).
    fn live_runtime_overrides(&self) -> Option<serde_json::Value> {
        None
    }
}

/// RAII guard that calls `executor.cancel(&request_id)` on drop unless `.disarm()`ed
/// or explicitly cancelled via `.cancel_now()`.
pub struct CancelOnDrop {
    executor: Arc<dyn RequestExecutor>,
    request_id: String,
    armed: bool,
}

impl CancelOnDrop {
    pub fn new(executor: Arc<dyn RequestExecutor>, request_id: impl Into<String>) -> Self {
        Self {
            executor,
            request_id: request_id.into(),
            armed: true,
        }
    }

    #[inline]
    pub fn disarm(&mut self) {
        self.armed = false;
    }

    #[inline]
    pub fn is_armed(&self) -> bool {
        self.armed
    }

    pub fn cancel_now(&mut self) {
        if self.armed {
            self.armed = false;
            self.executor.cancel(&self.request_id);
        }
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            self.executor.cancel(&self.request_id);
        }
    }
}

/// Estimate realistic 4-pool Turing KV capacity stats for `--check-config` and standalone mock
/// execution without requiring a live CUDA driver. Prefers `effective_tuning.estimated_kv_bytes_per_rank`
/// or live probed per-GPU VRAM when available, falling back to `16 GiB` Tesla T10/T4 class VRAM.
pub fn estimate_kv_stats(cfg: &Sm75Config) -> KvPoolStats {
    let probed_vram = sm75_engine::worker::last_live_runtime_facts()
        .filter(|f| {
            f.arch.as_deref() == Some(sm75_engine::worker::model_arch_label(cfg.arch))
                && f.tp == Some(cfg.topology.tp.max(1))
        })
        .and_then(|f| f.per_gpu_vram_bytes)
        .filter(|&b| b >= 1024 * 1024 * 1024);
    let gpu_total_bytes = probed_vram.unwrap_or(16 * 1024 * 1024 * 1024);
    estimate_kv_stats_with_vram(cfg, gpu_total_bytes)
}

/// Estimate realistic 4-pool Turing KV capacity stats for an explicit per-GPU VRAM capacity.
pub fn estimate_kv_stats_with_vram(cfg: &Sm75Config, gpu_total_bytes: u64) -> KvPoolStats {
    let g = cfg.geometry();
    let tp = cfg.topology.tp.max(1) as u64;
    let dcp = cfg.topology.dcp.max(1) as u64;
    let physical_page_size: u64 = 16;
    let logical_page_size: u64 = physical_page_size.saturating_mul(dcp);

    let gpu_total_bytes = gpu_total_bytes.max(1024 * 1024 * 1024);
    let total_weight_gib: f64 = match (cfg.arch, cfg.quant) {
        (ModelArch::Qwen4Moe35BA3B, QuantScheme::Nvfp4Mixed) => 22.5,
        (ModelArch::Qwen4Moe35BA3B, QuantScheme::Fp8) => 36.0,
        (ModelArch::Qwen38Dense27B, QuantScheme::Nvfp4Mixed) => 17.5,
        (ModelArch::Qwen38Dense27B, QuantScheme::Fp8) => 28.5,
        (ModelArch::MuseGlimmer15_30B, _) => 18.4,
    };
    let weights_per_rank =
        ((total_weight_gib * 1024.0 * 1024.0 * 1024.0) / tp as f64) as u64;
    let usable_per_rank = (gpu_total_bytes as f64 * cfg.gpu_memory_utilization as f64) as u64;
    let runtime_overhead: u64 = 1_100 * 1024 * 1024; // CUDA context + GDN recurrent states + activations
    let gpu_kv_bytes_per_rank = cfg
        .effective_tuning
        .as_ref()
        .map(|e| e.estimated_kv_bytes_per_rank)
        .filter(|&b| b >= 512 * 1024 * 1024)
        .unwrap_or_else(|| {
            usable_per_rank
                .saturating_sub(weights_per_rank)
                .saturating_sub(runtime_overhead)
                .max(512 * 1024 * 1024)
        });

    // Effective KV bytes per token per rank across attention layers (K + V).
    let kv_heads_per_rank = (g.num_key_value_heads as u64).div_ceil(tp).max(1);
    let bytes_per_kv_vec = cfg.kv_dtype.bytes_per_kv_head_token(g.head_dim) as u64;
    let main_attn_bytes_per_tok = (g.num_attn_layers as u64) * 2 * kv_heads_per_rank * bytes_per_kv_vec;
    // QSA indexer adds unpadded FP16 [H_idx, 128] = 1 KiB/token/layer (decoupled pool!).
    let indexer_bytes_per_tok = if g.qsa_indexer_heads > 0 {
        (g.num_attn_layers as u64) * (g.qsa_indexer_heads as u64) * (g.qsa_indexer_dim as u64) * 2
    } else {
        0
    };
    let total_bytes_per_tok_per_rank = (main_attn_bytes_per_tok + indexer_bytes_per_tok).max(256);

    // DCP shards sequence length across `dcp` ranks, multiplying aggregate sequence token capacity.
    let tokens_per_rank = gpu_kv_bytes_per_rank / total_bytes_per_tok_per_rank;
    let total_gpu_kv_tokens = (tokens_per_rank * dcp / logical_page_size) * logical_page_size;
    let total_blocks = (total_gpu_kv_tokens / logical_page_size).max(1);

    let effective_max_model_len = if cfg.max_model_len <= 0 {
        (total_gpu_kv_tokens as u32).min(g.max_position_embeddings)
    } else {
        (cfg.max_model_len as u32).min(g.max_position_embeddings)
    }
    .max(logical_page_size as u32);

    let max_concurrency_ratio = if effective_max_model_len > 0 {
        total_gpu_kv_tokens as f64 / effective_max_model_len as f64
    } else {
        1.0
    };

    // Reclaimed padding vs vLLM's uniform 1.49-2.01 GiB/GPU padded page pool.
    let padding_reclaimed_bytes_per_rank: u64 = if g.qsa_indexer_heads > 0 {
        1_650 * 1024 * 1024
    } else {
        640 * 1024 * 1024
    };

    KvPoolStats {
        total_blocks,
        used_blocks: 0,
        page_size: logical_page_size as u32,
        gpu_kv_bytes_per_rank,
        cpu_kv_bytes: (cfg.cpu_kv_offload_gib.max(0.0) * 1024.0 * 1024.0 * 1024.0) as u64,
        effective_max_model_len,
        total_gpu_kv_tokens,
        max_concurrency_ratio,
        padding_reclaimed_bytes_per_rank,
        prefix_hit_tokens: 0,
        prefix_query_tokens: 0,
        cpu_to_gpu_bytes: 0,
        gpu_to_cpu_bytes: 0,
        preemptions: 0,
    }
}

/// Deterministic in-process mock executor for standalone Wave 1 server & CLI testing.
pub struct EchoMockExecutor {
    config: Sm75Config,
    metrics: Arc<EngineMetrics>,
    tokenizer: Arc<Sm75Tokenizer>,
    kv_stats: KvPoolStats,
    parser_kind: ParserKind,
    spec_enabled: AtomicBool,
    next_seq_id: AtomicU64,
    scripted_output: Option<String>,
    has_audio_tower: bool,
}

impl EchoMockExecutor {
    pub fn new(config: Sm75Config, tokenizer: Arc<Sm75Tokenizer>) -> Self {
        let metrics = Arc::new(EngineMetrics::default());
        let spec_k = config.spec_mode.num_draft_tokens();
        metrics.active_spec_k.store(spec_k as u64, Ordering::Relaxed);
        let spec_active = !matches!(config.spec_mode, SpecMode::Off);
        let kv_stats = estimate_kv_stats(&config);
        let parser_kind = match config.arch {
            ModelArch::MuseGlimmer15_30B => ParserKind::MuseGlimmer,
            ModelArch::Qwen4Moe35BA3B | ModelArch::Qwen38Dense27B => ParserKind::Qwen4,
        };
        Self {
            config,
            metrics,
            tokenizer,
            kv_stats,
            parser_kind,
            spec_enabled: AtomicBool::new(spec_active),
            next_seq_id: AtomicU64::new(1),
            scripted_output: None,
            has_audio_tower: false,
        }
    }

    pub fn with_parser_kind(mut self, kind: ParserKind) -> Self {
        self.parser_kind = kind;
        self
    }

    /// Force every submitted request to stream an exact scripted text payload (great for HTTP tests).
    pub fn with_scripted_output(mut self, output: impl Into<String>) -> Self {
        self.scripted_output = Some(output.into());
        self
    }

    /// Override `has_audio_tower` capability reporting for Omni capability tests.
    pub fn with_audio_tower(mut self, has_audio_tower: bool) -> Self {
        self.has_audio_tower = has_audio_tower;
        self
    }
}

impl EngineHandle for EchoMockExecutor {
    fn config(&self) -> &Sm75Config {
        &self.config
    }

    fn metrics(&self) -> Arc<EngineMetrics> {
        Arc::clone(&self.metrics)
    }

    fn kv_stats(&self) -> KvPoolStats {
        self.kv_stats.clone()
    }

    fn is_ready(&self) -> bool {
        true
    }
}

impl RequestExecutor for EchoMockExecutor {
    fn parser_kind(&self) -> ParserKind {
        self.parser_kind
    }

    fn spec_enabled(&self) -> bool {
        self.spec_enabled.load(Ordering::Relaxed)
    }

    fn has_audio_tower(&self) -> bool {
        self.has_audio_tower
    }

    fn estimate_image_token_counts(
        &self,
        images: &[DecodedImage],
        default_image_tokens: usize,
    ) -> Result<Vec<usize>> {
        if self.config.arch == ModelArch::MuseGlimmer15_30B {
            let mut counts = Vec::with_capacity(images.len());
            for img in images {
                counts.push(estimate_muse_image_tokens_pure(img.height, img.width, 4096)?);
            }
            return Ok(counts);
        }
        Ok(vec![default_image_tokens; images.len()])
    }

    fn submit(&self, req: ExecutionRequest) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
        let (tx, rx) = mpsc::unbounded_channel();
        let seq_id = self.next_seq_id.fetch_add(1, Ordering::Relaxed);
        let prompt_tokens = req.prompt_token_ids.len() as u32;
        let metrics = Arc::clone(&self.metrics);
        let tokenizer = Arc::clone(&self.tokenizer);
        let spec_active = self.spec_enabled.load(Ordering::Relaxed);
        let spec_k = self.config.spec_mode.num_draft_tokens().max(1) as u64;

        let prompt_opened_think =
            matches!(self.config.arch, ModelArch::Qwen4Moe35BA3B) && req.enable_thinking;
        let think_open = if prompt_opened_think { "" } else { "<think>" };

        let output_text = if let Some(scripted) = &self.scripted_output {
            scripted.clone()
        } else if req.has_tools {
            let fn_name = req
                .first_tool_name
                .clone()
                .unwrap_or_else(|| "mock_tool".to_string());
            match self.parser_kind {
                ParserKind::Qwen3Coder | ParserKind::Qwen4 => format!(
                    "{think_open}Planning tool invocation.</think><tool_call>\n<function={fn_name}>\n<parameter=ok>\ntrue\n</parameter>\n</function>\n</tool_call>"
                ),
                ParserKind::MuseGlimmer => {
                    if req.enable_thinking {
                        format!(
                            " to=self<|message|>Planning tool invocation.<|eom|><|start|>assistant to={fn_name}<|message|><atem:function_calls>\n<atem:invoke name=\"{fn_name}\">\n<atem:parameter name=\"ok\">true</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>"
                        )
                    } else {
                        format!(
                            " to={fn_name}<|message|><atem:function_calls>\n<atem:invoke name=\"{fn_name}\">\n<atem:parameter name=\"ok\">true</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>"
                        )
                    }
                }
            }
        } else {
            let (num_images, num_videos) = if !req.media.is_empty() {
                let mut imgs = 0usize;
                let mut vids = 0usize;
                for m in &req.media {
                    match m {
                        MediaInput::Image(_) => imgs += 1,
                        MediaInput::Video(_) => vids += 1,
                    }
                }
                (imgs, vids)
            } else {
                (req.images.len(), 0usize)
            };
            let img_note = match (num_images, num_videos) {
                (0, 0) => String::new(),
                (i, 0) => format!(" [images={i}]"),
                (0, v) => format!(" [videos={v}]"),
                (i, v) => format!(" [images={i}, videos={v}]"),
            };
            if self.parser_kind == ParserKind::MuseGlimmer {
                if req.enable_thinking {
                    format!(
                        " to=self<|message|>Mock reasoning over {prompt_tokens} prompt tokens.<|eom|><|start|>assistant to=user<|message|>sm75-rt mock reply ({prompt_tokens} prompt tokens{img_note}).<|eot|>"
                    )
                } else {
                    format!(
                        "sm75-rt mock reply ({prompt_tokens} prompt tokens{img_note}).<|eot|>"
                    )
                }
            } else if req.enable_thinking {
                format!(
                    "{think_open}Mock reasoning over {prompt_tokens} prompt tokens.</think>sm75-rt mock reply ({prompt_tokens} prompt tokens{img_note})."
                )
            } else {
                format!("sm75-rt mock reply ({prompt_tokens} prompt tokens{img_note}).")
            }
        };

        let mut token_ids = tokenizer.encode(&output_text, true);
        let max_tokens = req.sampling.max_tokens.max(1) as usize;
        let truncated = token_ids.len() > max_tokens;
        if truncated {
            token_ids.truncate(max_tokens);
        }

        let request_id = req.request_id.clone();
        let want_logprobs = req.sampling.logprobs;
        let top_k = req.sampling.top_logprobs as usize;

        tokio::spawn(async move {
            metrics.num_requests_running.fetch_add(1, Ordering::Relaxed);
            metrics
                .prompt_tokens_total
                .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
            metrics
                .prefix_cache_queries_total
                .fetch_add(prompt_tokens as u64, Ordering::Relaxed);

            // Chunk into small groups (3 tokens per delta) to exercise multi-chunk boundary parsing.
            let total_gen = token_ids.len();
            let mut emitted = 0usize;
            for chunk in token_ids.chunks(3) {
                emitted += chunk.len();
                let is_last = emitted >= total_gen;
                if spec_active {
                    let accepted = (chunk.len() as u64).min(spec_k);
                    metrics.record_spec_step(spec_k, accepted);
                }
                metrics
                    .generation_tokens_total
                    .fetch_add(chunk.len() as u64, Ordering::Relaxed);
                let token_logprobs = if want_logprobs {
                    chunk
                        .iter()
                        .map(|&tid| {
                            let mut top_logprobs = Vec::with_capacity(top_k);
                            if top_k > 0 {
                                top_logprobs.push((tid, -0.05f32));
                                let base = tid.saturating_sub(32) % 95;
                                for rank in 1..top_k {
                                    let alt_tid = 32 + ((base + rank as u32) % 95);
                                    let alt_lp = -0.05f32 - (rank as f32) * 1.25f32;
                                    top_logprobs.push((alt_tid, alt_lp));
                                }
                            }
                            TokenLogprobEntry {
                                token_id: tid,
                                logprob: -0.05f32,
                                top_logprobs,
                            }
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let delta = TokenDelta {
                    seq_id,
                    request_id: request_id.clone(),
                    token_ids: chunk.to_vec(),
                    finished: is_last,
                    finish_reason: if is_last {
                        Some(if truncated { "length" } else { "stop" }.to_string())
                    } else {
                        None
                    },
                    prompt_tokens,
                    completion_tokens: emitted as u32,
                    cached_tokens: 0,
                    token_logprobs,
                };
                if tx.send(delta).is_err() {
                    metrics
                        .request_success_abort_total
                        .fetch_add(1, Ordering::Relaxed);
                    metrics.num_requests_running.fetch_sub(1, Ordering::Relaxed);
                    return;
                }
                tokio::task::yield_now().await;
            }

            if total_gen == 0 {
                let _ = tx.send(TokenDelta {
                    seq_id,
                    request_id,
                    token_ids: Vec::new(),
                    finished: true,
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens,
                    completion_tokens: 0,
                    cached_tokens: 0,
                    token_logprobs: Vec::new(),
                });
            }

            if truncated {
                metrics
                    .request_success_length_total
                    .fetch_add(1, Ordering::Relaxed);
            } else {
                metrics
                    .request_success_stop_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            metrics.ttft_sum_us.fetch_add(1_500, Ordering::Relaxed);
            metrics.ttft_count.fetch_add(1, Ordering::Relaxed);
            metrics.e2e_sum_us.fetch_add(5_000, Ordering::Relaxed);
            metrics.e2e_count.fetch_add(1, Ordering::Relaxed);
            metrics.num_requests_running.fetch_sub(1, Ordering::Relaxed);
        });

        Ok(rx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::{GrammarCompiler, GrammarConstraintSpec};
    use sm75_core::GrammarMaskHook;

    #[test]
    fn grammar_controller_adapter_bridges_compiled_constraint_and_bitmask() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let sp = tok.special_tokens();
        let compiler = GrammarCompiler::new(Arc::clone(&tok));
        let compiled = compiler
            .compile(GrammarConstraintSpec::JsonObject, true, false)
            .unwrap();

        let mut controller: BoxedTokenGrammar =
            adapt_compiled_grammar(compiled, Arc::clone(&tok));
        assert_eq!(controller.vocab_size(), tok.vocab_size());
        assert!(!controller.is_finished());

        // Inside `<think>`, grammar emits `Ok(None)` (zero masking overhead).
        assert!(controller.next_token_mask().unwrap().is_none());
        assert!(!controller.accept_token(b'x' as u32).unwrap());
        assert!(!controller.accept_token(sp.think_end).unwrap());

        // After `</think>`, grammar emits a packed bitmask allowing `{` and rejecting `a`.
        let mask = controller
            .next_token_mask()
            .unwrap()
            .expect("expected JSON object mask after </think>");
        let mut hook = GrammarMaskHook::new(controller.vocab_size(), 1);
        hook.set_slot_mask(0, Some(mask));
        let mut logits = vec![2.0f32; controller.vocab_size()];
        let masked = hook.apply_to_logits(0, &mut logits);
        assert!(masked > 0);
        assert_eq!(logits[b'{' as usize], 2.0);
        assert_eq!(logits[b'a' as usize], f32::NEG_INFINITY);

        assert!(!controller.accept_token(b'{' as u32).unwrap());
        let _ = controller.next_token_mask().unwrap();
        assert!(!controller.accept_token(b'}' as u32).unwrap());
        let eos_mask = controller
            .next_token_mask()
            .unwrap()
            .expect("expected mask allowing EOS after closing brace");
        let mut eos_hook = GrammarMaskHook::new(controller.vocab_size(), 1);
        eos_hook.set_slot_mask(0, Some(eos_mask));
        assert!(eos_hook.is_token_allowed(0, sp.im_end as usize));
        assert!(controller.is_finished() || controller.accept_token(sp.im_end).unwrap());
    }

    #[tokio::test]
    async fn echo_mock_executor_emits_native_xml_tool_call_for_qwen4() {
        let cfg = Sm75Config::default();
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = EchoMockExecutor::new(cfg, Arc::clone(&tok)).with_parser_kind(ParserKind::Qwen4);
        let mut rx = exec
            .submit(ExecutionRequest {
                request_id: "req-xml".to_string(),
                prompt_token_ids: vec![1, 2, 3],
                sampling: SamplingParams::default(),
                images: Vec::new(),
                media: Vec::new(),
                mm_block_hashes: Vec::new(),
                vision_token_positions: Vec::new(),
                enable_thinking: true,
                has_tools: true,
                first_tool_name: Some("get_weather".to_string()),
            })
            .unwrap();
        let mut ids = Vec::new();
        while let Some(td) = rx.recv().await {
            ids.extend(td.token_ids);
            if td.finished {
                break;
            }
        }
        let decoded = tok.decode(&ids, false);
        assert!(
            decoded.contains(
                "<tool_call>\n<function=get_weather>\n<parameter=ok>\ntrue\n</parameter>\n</function>\n</tool_call>"
            ),
            "expected native XML tool call, got: {decoded}"
        );
    }

    #[test]
    fn cancel_on_drop_cancels_once_unless_disarmed() {
        use std::sync::Mutex;

        struct RecordingCancelExecutor {
            inner: EchoMockExecutor,
            cancelled: Arc<Mutex<Vec<String>>>,
        }

        impl EngineHandle for RecordingCancelExecutor {
            fn config(&self) -> &Sm75Config {
                self.inner.config()
            }
            fn metrics(&self) -> Arc<EngineMetrics> {
                self.inner.metrics()
            }
            fn kv_stats(&self) -> KvPoolStats {
                self.inner.kv_stats()
            }
            fn is_ready(&self) -> bool {
                true
            }
        }

        impl RequestExecutor for RecordingCancelExecutor {
            fn submit(
                &self,
                req: ExecutionRequest,
            ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
                self.inner.submit(req)
            }
            fn cancel(&self, request_id: &str) {
                self.cancelled.lock().unwrap().push(request_id.to_string());
            }
        }

        let cfg = Sm75Config::default();
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let cancelled = Arc::new(Mutex::new(Vec::new()));
        let exec: Arc<dyn RequestExecutor> = Arc::new(RecordingCancelExecutor {
            inner: EchoMockExecutor::new(cfg, tok),
            cancelled: Arc::clone(&cancelled),
        });

        // 1. Dropping armed guard cancels once.
        {
            let guard = CancelOnDrop::new(Arc::clone(&exec), "req-drop");
            assert!(guard.is_armed());
        }
        assert_eq!(*cancelled.lock().unwrap(), vec!["req-drop".to_string()]);

        // 2. Disarming suppresses cancel on drop.
        {
            let mut guard = CancelOnDrop::new(Arc::clone(&exec), "req-ok");
            guard.disarm();
            assert!(!guard.is_armed());
        }
        assert_eq!(cancelled.lock().unwrap().len(), 1);

        // 3. Explicit cancel_now() cancels once and drop does not double-cancel.
        {
            let mut guard = CancelOnDrop::new(Arc::clone(&exec), "req-now");
            guard.cancel_now();
            assert!(!guard.is_armed());
            guard.cancel_now();
        }
        assert_eq!(
            *cancelled.lock().unwrap(),
            vec!["req-drop".to_string(), "req-now".to_string()]
        );
    }

    #[test]
    fn estimate_kv_stats_uses_logical_page_size_for_dcp() {
        for dcp in [1u32, 2, 4] {
            let mut cfg = Sm75Config::default();
            cfg.topology.tp = 4;
            cfg.topology.dcp = dcp;
            let stats = estimate_kv_stats(&cfg);
            assert_eq!(stats.page_size, 16 * dcp);
            assert_eq!(stats.total_blocks * stats.page_size as u64, stats.total_gpu_kv_tokens);
        }
    }

    #[tokio::test]
    async fn muse_glimmer_mock_defaults_vram_image_tokens_and_atem_output() {
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            ..Default::default()
        };
        cfg.topology = sm75_core::ParallelTopology::auto_for_gpus(4, cfg.arch, false);
        cfg.normalize_and_validate().unwrap();

        let kv = estimate_kv_stats(&cfg);
        assert!(kv.gpu_kv_bytes_per_rank > 512 * 1024 * 1024);
        assert_eq!(kv.total_blocks * kv.page_size as u64, kv.total_gpu_kv_tokens);

        let tok = Arc::new(Sm75Tokenizer::fallback_muse());
        let exec = EchoMockExecutor::new(cfg, Arc::clone(&tok));
        assert_eq!(exec.parser_kind(), ParserKind::MuseGlimmer);

        // Muse image token estimation matches `sm75_vision::estimate_muse_image_tokens(..., 4096)`.
        let img = DecodedImage {
            width: 56,
            height: 28,
            rgb_bytes: Vec::new(),
            content_hash: [0u8; 32],
        };
        let counts = exec.estimate_image_token_counts(&[img], 64).unwrap();
        assert_eq!(counts, vec![2]);

        let mut rx = exec
            .submit(ExecutionRequest {
                request_id: "req-muse".to_string(),
                prompt_token_ids: vec![200_000, 1, 2],
                sampling: SamplingParams::default(),
                images: Vec::new(),
                media: Vec::new(),
                mm_block_hashes: Vec::new(),
                vision_token_positions: Vec::new(),
                enable_thinking: true,
                has_tools: true,
                first_tool_name: Some("get_weather".to_string()),
            })
            .unwrap();
        let mut ids = Vec::new();
        while let Some(td) = rx.recv().await {
            ids.extend(td.token_ids);
            if td.finished {
                break;
            }
        }
        let decoded = tok.decode(&ids, false);
        assert!(decoded.contains(" to=self<|message|>"));
        assert!(decoded.contains("<atem:function_calls>"));
        assert!(decoded.contains("<atem:invoke name=\"get_weather\">"));
        assert!(decoded.contains("<|eot|>"));
    }

    #[test]
    fn capacity_unavailable_classified_as_retryable_and_penalties_log_cleanly() {
        let err = Sm75Error::CapacityUnavailable("L3 V5 staging slots busy".to_string());
        assert!(is_retryable_capacity_error(&err));
        assert_eq!(
            handle_submit_error("req-cap-1", err),
            ExecutionErrorDisposition::RetryableCapacity {
                message: "L3 V5 staging slots busy".to_string(),
                retry_after_secs: DEFAULT_CAPACITY_RETRY_AFTER_SECS,
            }
        );

        let inv = Sm75Error::InvalidConfig("bad config".to_string());
        assert!(!is_retryable_capacity_error(&inv));
        assert_eq!(
            classify_execution_error(inv),
            ExecutionErrorDisposition::InvalidRequest("bad config".to_string())
        );

        let internal = Sm75Error::Internal("boom".to_string());
        assert!(!is_retryable_capacity_error(&internal));
        assert_eq!(
            classify_execution_error(internal),
            ExecutionErrorDisposition::Internal("internal error: boom".to_string())
        );

        let cfg = Sm75Config::default();
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = EchoMockExecutor::new(cfg, tok);
        assert!(exec.ssd_kv_telemetry().is_none());

        // Additive penalty logging never panics and does not touch SamplingParams.
        let mut sampling = SamplingParams::default();
        sampling.repetition_penalty = 1.05;
        log_unsupported_additive_penalties("req-pen-0", None, Some(0.0));
        log_unsupported_additive_penalties("req-pen-1", Some(0.5), Some(-0.25));
        assert_eq!(sampling.repetition_penalty, 1.05);
    }
}

/// Pure-Rust Muse-Glimmer-1.5 visual token estimator matching
/// `sm75_vision::estimate_muse_image_tokens(height, width, max_image_tokens)` without
/// requiring a `sm75-vision` crate dependency inside `sm75-server`.
fn estimate_muse_image_tokens_pure(
    height: u32,
    width: u32,
    max_image_tokens: u32,
) -> Result<usize> {
    const PATCH: u32 = 14;
    const MERGE: u32 = 2;
    const FACTOR: u32 = PATCH * MERGE;
    const MAX_ASPECT_RATIO: f64 = 200.0;
    const MIN_PIXELS: u32 = FACTOR * FACTOR;
    if height == 0 || width == 0 {
        return Err(sm75_core::Sm75Error::Vision(format!(
            "smart_resize requires positive dimensions, got {height}x{width}"
        )));
    }
    if max_image_tokens == 0 || max_image_tokens > 4096 {
        return Err(sm75_core::Sm75Error::Vision(format!(
            "Muse max_image_tokens ({max_image_tokens}) must be in [1, 4096]"
        )));
    }
    let aspect = (height.max(width) as f64) / (height.min(width) as f64);
    if aspect > MAX_ASPECT_RATIO {
        return Err(sm75_core::Sm75Error::Vision(format!(
            "image aspect ratio {aspect:.2} ({height}x{width}) exceeds maximum {MAX_ASPECT_RATIO}"
        )));
    }
    let round_even = |x: f64| -> f64 {
        let floor = x.floor();
        let diff = x - floor;
        if diff < 0.5 {
            floor
        } else if diff > 0.5 {
            floor + 1.0
        } else if ((floor as i64) & 1) == 0 {
            floor
        } else {
            floor + 1.0
        }
    };
    let round_by = |n: u32| -> u32 {
        (round_even((n as f64) / (FACTOR as f64)).max(0.0) as u32).saturating_mul(FACTOR)
    };
    let floor_by = |n: f64| -> u32 { ((n / (FACTOR as f64)).floor().max(0.0) as u32).saturating_mul(FACTOR) };
    let ceil_by = |n: f64| -> u32 { ((n / (FACTOR as f64)).ceil().max(0.0) as u32).saturating_mul(FACTOR) };

    let max_pixels = max_image_tokens.saturating_mul(FACTOR).saturating_mul(FACTOR);
    let max_px_u64 = max_pixels as u64;
    let min_px_u64 = MIN_PIXELS as u64;
    let mut h_bar = round_by(height).max(FACTOR);
    let mut w_bar = round_by(width).max(FACTOR);
    if (h_bar as u64) * (w_bar as u64) > max_px_u64 {
        let beta = ((height as f64) * (width as f64) / (max_pixels as f64)).sqrt();
        h_bar = floor_by((height as f64) / beta).max(FACTOR);
        w_bar = floor_by((width as f64) / beta).max(FACTOR);
        if (h_bar as u64) * (w_bar as u64) > max_px_u64 {
            if h_bar >= w_bar {
                h_bar = floor_by((max_pixels as f64) / (w_bar as f64)).max(FACTOR);
            } else {
                w_bar = floor_by((max_pixels as f64) / (h_bar as f64)).max(FACTOR);
            }
        }
    } else if (h_bar as u64) * (w_bar as u64) < min_px_u64 {
        let beta = ((MIN_PIXELS as f64) / ((height as f64) * (width as f64))).sqrt();
        h_bar = ceil_by((height as f64) * beta).max(FACTOR);
        w_bar = ceil_by((width as f64) * beta).max(FACTOR);
        while (h_bar as u64) * (w_bar as u64) > max_px_u64 && (h_bar > FACTOR || w_bar > FACTOR) {
            if h_bar >= w_bar && h_bar > FACTOR {
                h_bar -= FACTOR;
            } else if w_bar > FACTOR {
                w_bar -= FACTOR;
            } else {
                break;
            }
        }
    }
    let grid_h = h_bar / PATCH;
    let grid_w = w_bar / PATCH;
    Ok(((grid_h / MERGE) * (grid_w / MERGE)) as usize)
}
