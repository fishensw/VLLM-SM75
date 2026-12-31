#![recursion_limit = "256"]

mod audit_ptx;
mod doctor;
mod plan;

use clap::parser::ValueSource;
use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use sm75_core::config::{
    canonical_param_schema_json, normalize_dual_fp16_cache, normalize_fp8_half_ring,
    normalize_p2p_dma_mode, normalize_pack_cache_mode, normalize_ple_ram_mode,
    normalize_prefill_ar_route, normalize_prefill_hc_sp, normalize_prefill_ws_mb,
    normalize_vision_mode, resolve_pack_cache_quota_bytes, DenseQuantMode, DpKvP2pMode,
    KvOffloadMode, LmHeadQuantMode, PackCacheQuotaMode, PrecisionMode, SsdPrefixCacheConfig,
    DEFAULT_DISABLE_CUDA_GRAPH, DEFAULT_DUAL_FP16_CACHE, DEFAULT_ENABLE_PREFIX_CACHING,
    DEFAULT_HOST_MALLOC_TRIM_SECS, DEFAULT_IMAGE_DECODE_CONCURRENCY,
    DEFAULT_IMAGE_EMBED_CACHE_MB, DEFAULT_INT8_SQNR_MIN_DB, DEFAULT_LOAD_PREFETCH_BUDGET_GB,
    DEFAULT_MAX_AUDIOS_PER_PROMPT, DEFAULT_MAX_BODY_BYTES, DEFAULT_MAX_VIDEOS_PER_PROMPT,
    DEFAULT_P2P_DMA_MODE, DEFAULT_PACK_ASYNC_COMMIT, DEFAULT_PACK_CACHE_MAX_GB,
    DEFAULT_PACK_CACHE_MODE, DEFAULT_PLE_RAM_MODE,
    DEFAULT_PREFILL_AR_ROUTE, DEFAULT_PREFILL_CHUNK_12K_MODE, DEFAULT_PREFILL_HC_SP,
    DEFAULT_PREFILL_WS_MB, DEFAULT_REQUEST_TIMEOUT_SECS, DEFAULT_SPEC_ADAPTIVE,
    DEFAULT_SSD_CACHE_INTERVAL_TOKENS, DEFAULT_SSD_CACHE_MAX_GB, DEFAULT_VIDEO_FPS,
    DEFAULT_VIDEO_MAX_FRAMES, DEFAULT_VISION_MODE, DEFAULT_WORKER_SPIN_US,
};
use sm75_core::hw::HostTopology;
use sm75_core::metrics::{emit_startup_stage, StartupTimingSnapshot};
use sm75_core::step::{DecodedVideo, MediaInput};
use sm75_core::tuning::{
    expand_precision_mode_for_arch, infer_precision_mode_for_arch, parse_cuda_visible_devices,
    AutoBool, AutoU32, AutoUsize, CliEmitMode, DebugOverrides, EffectiveRuntimeConfig,
    HardwareTopologyProfile, MoePrefillAccumMode, NamedPreset, P2pDmaModePolicy, PackCacheMode,
    PleRamMode, PrefillArDType, PrefillArRouteMode, QsaIndexerDType, RtTuningConfig, VisionMode,
    DEFAULT_DP_MAX_QUEUED_TOKEN_IMBALANCE, DEFAULT_ENABLE_PREMIX_L2,
    DEFAULT_PACKED_PREFILL_MAX_BATCH, DEFAULT_PACKED_PREFILL_MAX_TOKENS,
    DEFAULT_PACKED_PREFILL_MIN_DECODE, DEFAULT_PACKED_PREFILL_MIN_LEN,
    DEFAULT_PACKED_PREFILL_WAIT_MS, DEFAULT_TOOLCALL_COMPAT_MODE,
    DEFAULT_TOOLCALL_FORWARD_UNKNOWN, SCHEMA_HASH, TUNING_SCHEMA_VERSION,
};
use sm75_core::{
    DecodedImage, EngineHandle, EngineMetrics, KvCacheDType, KvPoolStats, ModelArch, ModelGeometry,
    ParallelTopology, QuantScheme, Result as Sm75Result, SamplingParams, Sm75Config, Sm75Error,
    SpecMode, TokenDelta, VisionEncoder, VisionGeometry, DEFAULT_MUSE_RADIX_SLOTS,
    MAX_MUSE_RADIX_SLOTS,
};
use sm75_cuda::{CudaBackend, CudaRuntime};
use sm75_engine::{EngineTopologyPlan, Sm75Engine, ENGINE_RUNTIME_NAME};
use sm75_models::AutoDetectedCheckpoint;
use sm75_server::{
    estimate_kv_stats, serve_with_shutdown_hook, DpIslandMetric, DpTelemetrySummary,
    EchoMockExecutor, ExecutionRequest, ParserKind, RequestExecutor, ServerState, Sm75Tokenizer,
    VideoInputSource as ServerVideoInputSource,
};
use sm75_tokenizer::chat::MuseGlimmerChatTemplate;
use sm75_tokenizer::{ChatEncodingOptions, ChatMessage, Qwen38ChatTemplate, Qwen4ChatEncoder};
use sm75_vision::{
    build_mrope_3d_positions_with_delta_multi, compute_images_mm_block_hashes,
    decode_image_sources, decode_video_source, estimate_decoded_image_tokens,
    estimate_muse_image_tokens, estimate_video_frame_tokens, load_video_preprocess_config,
    validate_video_count, MuseDenseWeight, MuseMxfp8Weight, MuseNvfp4Weight, MuseVisionConfig,
    MuseVisionHostWeights, MuseVisionLayerWeights, MuseVisionMode, MuseVisionTransformer,
    MuseVisionWeightKeys, PreprocessConfig, Qwen3VisionTransformer, QwenVisionHolder,
    VideoDecodeConfig, VideoInputSource as VisionVideoInputSource, VideoPreprocessConfig,
    VisionEmbedCache, VisionGpuWeights, VisionHostWeights, VisionLayerHostWeights,
    VisionMergerHostWeights, VisionResidencyMode, VisionWeightKeys, DEFAULT_VIT_ARENA_BYTES,
    MAX_VISION_IMAGES, MUSE_MAX_IMAGE_TOKENS,
};
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tracing_subscriber::EnvFilter;

struct EngineServerAdapter {
    engine: Arc<Sm75Engine>,
    vision: Option<QwenVisionHolder>,
    muse_vision: Option<MuseVisionTransformer>,
    vision_enabled: bool,
    has_audio_tower: bool,
    tokenizer: Arc<Sm75Tokenizer>,
    preprocess_cfg: PreprocessConfig,
    video_preprocess_cfg: VideoPreprocessConfig,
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

fn encode_muse_vision_batch(
    muse_vit: &MuseVisionTransformer,
    images: &[DecodedImage],
) -> Sm75Result<sm75_core::VisionBatch> {
    let is_multi_thread = tokio::runtime::Handle::try_current()
        .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread);
    if is_multi_thread {
        tokio::task::block_in_place(|| muse_vit.encode_images(images))
    } else {
        muse_vit.encode_images(images)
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
        let media: Vec<MediaInput> = if !req.media.is_empty() {
            req.media
        } else if !req.images.is_empty() {
            req.images.into_iter().map(MediaInput::Image).collect()
        } else {
            Vec::new()
        };
        let vision_batch = if !media.is_empty() {
            if !self.vision_enabled {
                return Err(Sm75Error::InvalidConfig(
                    "vision disabled (SM75_VISION=0)".to_string(),
                ));
            }
            if let Some(ref muse_vit) = self.muse_vision {
                if !muse_vit.is_enabled() {
                    return Err(Sm75Error::InvalidConfig(
                        "vision disabled (SM75_VISION=0)".to_string(),
                    ));
                }
                let mut flat_images: Vec<DecodedImage> = Vec::with_capacity(media.len());
                for item in media {
                    match item {
                        MediaInput::Image(img) => flat_images.push(img),
                        MediaInput::Video(vid) => flat_images.extend(vid.frames),
                    }
                }
                let t0 = Instant::now();
                let mut vb = encode_muse_vision_batch(muse_vit, &flat_images)?;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let vision_tokens: u32 = vb.tokens_per_image.iter().sum();
                tracing::info!(
                    num_images = flat_images.len(),
                    vision_tokens,
                    elapsed_ms,
                    "encoded Muse vision batch"
                );
                if req.mm_block_hashes.len() == flat_images.len() {
                    vb.mm_block_hashes = req.mm_block_hashes;
                }
                // Muse-Glimmer uses 1D RoPE; clear any vision-only mrope_pos_ids emitted by ViT.
                vb.mrope_pos_ids = [Vec::new(), Vec::new(), Vec::new()];
                vb.mrope_position_delta = 0;
                Some(vb)
            } else if let Some(ref vit) = self.vision {
                let is_multi_thread = tokio::runtime::Handle::try_current().is_ok_and(|h| {
                    h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread
                });
                let video_cfg = self.video_preprocess_cfg;
                let mut vb = if is_multi_thread {
                    tokio::task::block_in_place(|| {
                        vit.spawn_preencode_media(media, video_cfg).wait()
                    })?
                } else {
                    vit.spawn_preencode_media(media, video_cfg).wait()?
                };
                if vb.mm_block_hashes.len() != vb.grid_thw.len()
                    && req.mm_block_hashes.len() == vb.grid_thw.len()
                {
                    vb.mm_block_hashes = req.mm_block_hashes;
                }
                let sp = self.tokenizer.special_tokens();
                if !vb.grid_thw.is_empty() && !req.prompt_token_ids.is_empty() {
                    let mut pad_ids = vec![sp.image_pad];
                    if let Some(vid_pad) = sp.id_of(sm75_tokenizer::TOK_VIDEO_PAD) {
                        if vid_pad != sp.image_pad {
                            pad_ids.push(vid_pad);
                        }
                    }
                    match build_mrope_3d_positions_with_delta_multi(
                        &req.prompt_token_ids,
                        &pad_ids,
                        sp.vision_start,
                        &vb.grid_thw,
                        self.spatial_merge_size,
                    ) {
                        Ok((mrope_pos, delta)) => {
                            vb.mrope_pos_ids = mrope_pos;
                            vb.mrope_position_delta = delta;
                        }
                        Err(err) => {
                            tracing::warn!(
                                %err,
                                "failed to build full-prompt 3D MRoPE positions; clearing vision-only mrope_pos_ids"
                            );
                            vb.mrope_pos_ids = [Vec::new(), Vec::new(), Vec::new()];
                            vb.mrope_position_delta = 0;
                        }
                    }
                } else {
                    vb.mrope_pos_ids = [Vec::new(), Vec::new(), Vec::new()];
                    vb.mrope_position_delta = 0;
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
        if self.engine.config().arch == ModelArch::MuseGlimmer15_30B {
            for img in images {
                let (_grid, num_toks) =
                    estimate_muse_image_tokens(img.height, img.width, MUSE_MAX_IMAGE_TOKENS)?;
                counts.push(num_toks as usize);
            }
            return Ok(counts);
        }
        for img in images {
            let (_grid, num_toks) = estimate_decoded_image_tokens(img, &self.preprocess_cfg)?;
            counts.push(num_toks as usize);
        }
        Ok(counts)
    }

    fn decode_videos_from_sources(
        &self,
        sources: &[ServerVideoInputSource],
        fps_override: Option<f32>,
        max_frames_override: Option<u32>,
    ) -> Sm75Result<Vec<DecodedVideo>> {
        if !self.vision_enabled {
            return Err(Sm75Error::InvalidConfig(
                "vision disabled (SM75_VISION=0)".to_string(),
            ));
        }
        let cfg = self.engine.config();
        if cfg.max_videos_per_prompt == 0 && !sources.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "video input is disabled (max_videos_per_prompt=0)".to_string(),
            ));
        }
        validate_video_count(sources.len(), cfg.max_videos_per_prompt)?;
        let decode_cfg = VideoDecodeConfig {
            fps: fps_override.unwrap_or(cfg.video_fps),
            max_frames: max_frames_override.unwrap_or(cfg.video_max_frames),
            ..VideoDecodeConfig::default()
        };
        let mut decoded = Vec::with_capacity(sources.len());
        for (idx, src) in sources.iter().enumerate() {
            let vision_src = match src {
                ServerVideoInputSource::FrameList(frames) => {
                    VisionVideoInputSource::FrameList(frames.clone())
                }
                ServerVideoInputSource::DataUrlOrPath(raw) => {
                    VisionVideoInputSource::DataUrlOrPath(raw.clone())
                }
            };
            let vid = decode_video_source(&vision_src, &decode_cfg)
                .map_err(|e| Sm75Error::Vision(format!("video[{idx}]: {e}")))?;
            decoded.push(vid);
        }
        Ok(decoded)
    }

    fn estimate_video_frame_token_counts(
        &self,
        videos: &[DecodedVideo],
    ) -> Sm75Result<Vec<Vec<(f32, usize)>>> {
        if !self.vision_enabled {
            return Err(Sm75Error::InvalidConfig(
                "vision disabled (SM75_VISION=0)".to_string(),
            ));
        }
        let mut out = Vec::with_capacity(videos.len());
        if self.engine.config().arch == ModelArch::MuseGlimmer15_30B {
            for vid in videos {
                let mut per_frame = Vec::with_capacity(vid.frames.len());
                let fallback_fps = if vid.fps.is_finite() && vid.fps > 0.0 {
                    vid.fps.max(0.25)
                } else {
                    2.0
                };
                for (idx, frame) in vid.frames.iter().enumerate() {
                    let (_grid, num_toks) = estimate_muse_image_tokens(
                        frame.height,
                        frame.width,
                        MUSE_MAX_IMAGE_TOKENS,
                    )?;
                    let ts = vid
                        .timestamps_sec
                        .get(idx)
                        .copied()
                        .filter(|v| v.is_finite())
                        .unwrap_or_else(|| (idx as f32) / fallback_fps);
                    per_frame.push((ts, num_toks as usize));
                }
                out.push(per_frame);
            }
            return Ok(out);
        }
        for vid in videos {
            out.push(estimate_video_frame_tokens(vid, &self.video_preprocess_cfg)?);
        }
        Ok(out)
    }

    fn has_audio_tower(&self) -> bool {
        self.has_audio_tower
    }

    fn media_limits(&self) -> (u32, u32, f32, u32) {
        let cfg = self.engine.config();
        (
            cfg.max_images_per_prompt,
            cfg.max_videos_per_prompt,
            cfg.video_fps,
            cfg.video_max_frames,
        )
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

    fn ssd_kv_telemetry(&self) -> Option<sm75_server::executor::SsdKvTelemetrySnapshot> {
        self.engine.sync_ssd_kv_metrics();
        let s = self.engine.metrics().ssd_kv_metrics();
        Some(sm75_server::executor::SsdKvTelemetrySnapshot {
            used_bytes: s.used_bytes,
            quota_bytes: s.quota_bytes,
            restore_bytes_total: s.restore_bytes_total,
            last_restore_mib_per_s: s.last_restore_mib_per_s,
            hit_tokens_total: s.hit_tokens_total,
            skipped_quota_total: s.skipped_quota_total,
            d2_defer_timeouts_total: s.d2_defer_timeouts_total,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ArchArg {
    Auto,
    #[value(alias = "qwen4_moe_35b_a3b", alias = "qwen4-35b-a3b")]
    Qwen4,
    #[value(alias = "qwen38_dense_27b", alias = "qwen3.8", alias = "qwen38-27b")]
    Qwen38,
    #[value(
        name = "muse_glimmer",
        alias = "muse-glimmer",
        alias = "muse",
        alias = "muse_glimmer_1_5_30b"
    )]
    MuseGlimmer,
}

impl ArchArg {
    fn into_model_arch(self) -> Option<ModelArch> {
        match self {
            ArchArg::Auto => None,
            ArchArg::Qwen4 => Some(ModelArch::Qwen4Moe35BA3B),
            ArchArg::Qwen38 => Some(ModelArch::Qwen38Dense27B),
            ArchArg::MuseGlimmer => Some(ModelArch::MuseGlimmer15_30B),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum QuantArg {
    Auto,
    Fp8,
    #[value(alias = "nvfp4_mixed", alias = "nvfp4-mixed")]
    Nvfp4,
}

impl QuantArg {
    fn into_quant_scheme(self) -> Option<QuantScheme> {
        match self {
            QuantArg::Auto => None,
            QuantArg::Fp8 => Some(QuantScheme::Fp8),
            QuantArg::Nvfp4 => Some(QuantScheme::Nvfp4Mixed),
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
    #[value(name = "muse_glimmer", alias = "muse-glimmer", alias = "muse")]
    MuseGlimmer,
}

impl From<ParserArg> for ParserKind {
    fn from(value: ParserArg) -> Self {
        match value {
            ParserArg::Qwen4 => ParserKind::Qwen4,
            ParserArg::Qwen3Coder => ParserKind::Qwen3Coder,
            ParserArg::MuseGlimmer => ParserKind::MuseGlimmer,
        }
    }
}

fn resolve_parser_kind(parser: Option<ParserArg>, arch: ModelArch) -> ParserKind {
    match parser {
        Some(p) => p.into(),
        None if arch == ModelArch::MuseGlimmer15_30B => ParserKind::MuseGlimmer,
        None => ParserKind::Qwen4,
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
    #[value(alias = "0", alias = "false", alias = "no", alias = "disabled")]
    Off,
    #[value(alias = "1", alias = "true", alias = "on", alias = "yes")]
    Ephemeral,
    #[value(alias = "eager")]
    Resident,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TpArg {
    Auto,
    Fixed(u32),
}

impl TpArg {
    fn as_opt(self) -> Option<u32> {
        match self {
            Self::Auto => None,
            Self::Fixed(v) => Some(v),
        }
    }
}

fn parse_tp_arg(raw: &str) -> std::result::Result<TpArg, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return Ok(TpArg::Auto);
    }
    let v = trimmed
        .parse::<u32>()
        .map_err(|_| format!("invalid --tp '{raw}': expected auto, 1, 2, 4, or 8"))?;
    if matches!(v, 1 | 2 | 4 | 8) {
        Ok(TpArg::Fixed(v))
    } else {
        Err(format!(
            "invalid --tp '{v}': expected auto, 1, 2, 4, or 8"
        ))
    }
}

fn parse_kv_offload_mode_arg(raw: &str) -> std::result::Result<KvOffloadMode, String> {
    KvOffloadMode::parse_str(raw).map_err(|e| e.to_string())
}

fn parse_dp_kv_p2p_arg(raw: &str) -> std::result::Result<DpKvP2pMode, String> {
    DpKvP2pMode::parse_str(raw).map_err(|e| e.to_string())
}

fn parse_pack_cache_quota_mode_arg(raw: &str) -> std::result::Result<PackCacheQuotaMode, String> {
    PackCacheQuotaMode::parse_str(raw).map_err(|e| e.to_string())
}

fn resolve_pack_cache_max_gb_for_cli(
    mode_opt: Option<PackCacheQuotaMode>,
    manual_gb: u32,
    pack_dir: Option<&Path>,
) -> u32 {
    const GIB: u64 = 1024 * 1024 * 1024;
    match mode_opt {
        None => manual_gb,
        Some(PackCacheQuotaMode::Unlimited) => 0,
        Some(PackCacheQuotaMode::Manual) => manual_gb,
        Some(PackCacheQuotaMode::Auto) => {
            let mount_free = pack_dir
                .and_then(|d| sm75_loader::cache::available_disk_bytes(d).ok().flatten())
                .unwrap_or(0);
            let existing = pack_dir
                .map(|d| sm75_loader::cache::inspect_pack_cache_directory(d).total_pack_bytes)
                .unwrap_or(0);
            let bytes =
                resolve_pack_cache_quota_bytes(PackCacheQuotaMode::Auto, manual_gb, mount_free, existing);
            if bytes > 0 {
                ((bytes / GIB).max(1)).min(u64::from(u32::MAX)) as u32
            } else {
                0
            }
        }
    }
}

fn parse_precision_mode_arg(raw: &str) -> std::result::Result<PrecisionMode, String> {
    PrecisionMode::parse_str(raw).map_err(|e| e.to_string())
}

fn parse_prefill_ar_dtype_arg(raw: &str) -> std::result::Result<PrefillArDType, String> {
    PrefillArDType::parse_str(raw).map_err(|e| e.to_string())
}

fn parse_qsa_indexer_dtype_arg(raw: &str) -> std::result::Result<QsaIndexerDType, String> {
    QsaIndexerDType::parse_str(raw).map_err(|e| e.to_string())
}

fn parse_moe_prefill_accum_arg(raw: &str) -> std::result::Result<MoePrefillAccumMode, String> {
    MoePrefillAccumMode::parse_str(raw).map_err(|e| e.to_string())
}

fn parse_preset_arg(raw: &str) -> std::result::Result<String, String> {
    NamedPreset::from_str(raw)
        .map(|p| p.as_str().to_string())
        .map_err(|e| e.to_string())
}

fn parse_auto_bool_arg(raw: &str) -> std::result::Result<String, String> {
    AutoBool::parse_str(raw)
        .map(|v| v.as_str().to_string())
        .map_err(|e| e.to_string())
}

fn parse_auto_u32_arg(raw: &str) -> std::result::Result<String, String> {
    AutoU32::parse_str(raw)
        .map(AutoU32::to_cli_string)
        .map_err(|e| e.to_string())
}

fn parse_dp_imbalance_arg(raw: &str) -> std::result::Result<u64, String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if matches!(trimmed.as_str(), "0" | "off" | "none" | "false" | "disabled") {
        return Ok(0);
    }
    trimmed.parse::<u64>().map_err(|_| {
        format!("invalid --dp-max-queued-token-imbalance '{raw}': expected integer >= 0 or off")
    })
}

fn parse_usize_csv_opt(raw: &str) -> std::result::Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for tok in raw.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let v = t.parse::<usize>().map_err(|_| {
            format!("invalid integer '{t}' in comma-separated list '{raw}'")
        })?;
        if v == 0 || v > 64 {
            return Err(format!(
                "capture size {v} out of valid range [1, 64] in '{raw}'"
            ));
        }
        out.push(v);
    }
    if out.is_empty() {
        return Err(format!("empty capture size list '{raw}'"));
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

fn parse_prefill_chunk_12k_mode(raw: &str) -> std::result::Result<String, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok("auto".to_string()),
        "1" | "on" | "true" => Ok("1".to_string()),
        "0" | "off" | "false" => Ok("0".to_string()),
        _ => Err(format!(
            "invalid --prefill-chunk-12k value '{raw}': expected auto, 1/on, or 0/off"
        )),
    }
}

fn parse_spec_adaptive_arg(raw: &str) -> std::result::Result<bool, String> {
    parse_bool_flag_arg(raw).map_err(|_| {
        format!("invalid --spec-adaptive value '{raw}': expected true/false/1/0/on/off")
    })
}

fn parse_bool_flag_arg(raw: &str) -> std::result::Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Ok(true),
        "0" | "false" | "off" | "no" => Ok(false),
        _ => Err(format!(
            "invalid boolean value '{raw}': expected true/false/1/0/on/off"
        )),
    }
}

fn parse_vision_mode_arg(raw: &str) -> std::result::Result<String, String> {
    normalize_vision_mode(raw).map_err(|e| e.to_string())
}

fn parse_pack_cache_mode_arg(raw: &str) -> std::result::Result<String, String> {
    normalize_pack_cache_mode(raw).map_err(|e| e.to_string())
}

fn parse_ple_ram_mode_arg(raw: &str) -> std::result::Result<String, String> {
    normalize_ple_ram_mode(raw).map_err(|e| e.to_string())
}

fn parse_prefill_ws_mb_arg(raw: &str) -> std::result::Result<String, String> {
    normalize_prefill_ws_mb(raw).map_err(|e| e.to_string())
}

fn parse_dual_fp16_cache_arg(raw: &str) -> std::result::Result<String, String> {
    normalize_dual_fp16_cache(raw).map_err(|e| e.to_string())
}

fn parse_fp8_half_ring_arg(raw: &str) -> std::result::Result<String, String> {
    normalize_fp8_half_ring(raw).map_err(|e| e.to_string())
}

fn parse_p2p_dma_mode_arg(raw: &str) -> std::result::Result<String, String> {
    normalize_p2p_dma_mode(raw).map_err(|e| e.to_string())
}

fn parse_prefill_ar_route_arg(raw: &str) -> std::result::Result<String, String> {
    normalize_prefill_ar_route(raw).map_err(|e| e.to_string())
}

fn parse_prefill_hc_sp_arg(raw: &str) -> std::result::Result<String, String> {
    normalize_prefill_hc_sp(raw).map_err(|e| e.to_string())
}

fn parse_muse_radix_slots_arg(raw: &str) -> std::result::Result<u32, String> {
    let trimmed = raw.trim();
    let val = trimmed.parse::<u32>().map_err(|_| {
        format!("invalid --muse-radix-slots '{raw}': expected integer in 0..={MAX_MUSE_RADIX_SLOTS}")
    })?;
    if val > MAX_MUSE_RADIX_SLOTS {
        return Err(format!(
            "invalid --muse-radix-slots '{val}': expected integer in 0..={MAX_MUSE_RADIX_SLOTS}"
        ));
    }
    Ok(val)
}

fn resolve_vision_enabled(vision_arg: VisionArg, env_vision_enabled: bool) -> bool {
    match vision_arg {
        VisionArg::Off => false,
        VisionArg::Auto => env_vision_enabled,
        VisionArg::Ephemeral | VisionArg::Resident => true,
    }
}

fn resolve_enable_prefix_caching(cli: &Cli) -> bool {
    cli.enable_prefix_caching.unwrap_or_else(|| {
        std::env::var("SM75_PREFIX_CACHING")
            .ok()
            .and_then(|v| parse_bool_flag_arg(&v).ok())
            .unwrap_or(DEFAULT_ENABLE_PREFIX_CACHING)
    })
}

fn resolve_pack_async_commit(cli: &Cli) -> bool {
    cli.pack_async_commit.unwrap_or(DEFAULT_PACK_ASYNC_COMMIT)
}

fn resolve_disable_cuda_graph(cli: &Cli) -> bool {
    cli.disable_cuda_graph.unwrap_or(DEFAULT_DISABLE_CUDA_GRAPH)
}

fn resolve_prefill_hc_sp(cli: &Cli) -> String {
    cli.prefill_hc_sp
        .clone()
        .unwrap_or_else(|| DEFAULT_PREFILL_HC_SP.to_string())
}

#[derive(Debug, Clone, Args)]
struct PcieThroughputArgs {
    /// Emit compact JSON array `[{"index":0,"rxKBps":...,"txKBps":...}]`.
    #[arg(long, default_value_t = false)]
    json: bool,
}

fn run_pcie_throughput(args: &PcieThroughputArgs) -> ExitCode {
    match sm75_cuda::nvml::sample_all_pcie_throughput() {
        Ok(samples) => {
            if args.json {
                println!("{}", sm75_cuda::nvml::format_pcie_samples_json(&samples));
            } else {
                println!("{:<6} {:>12} {:>12}", "GPU", "RX (KB/s)", "TX (KB/s)");
                for s in &samples {
                    println!("{:<6} {:>12} {:>12}", s.index, s.rx_kbps, s.tx_kbps);
                }
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("sm75-rt pcie-throughput error: {err}");
            ExitCode::FAILURE
        }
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
    /// cuobjdump SM75 zero-spill and architecture PTX/SASS auditor.
    #[command(name = "audit-ptx")]
    AuditPtx(audit_ptx::AuditPtxArgs),
    /// P8-safe NVML PCIe RX/TX throughput probe (zero CUDA/model init).
    #[command(name = "pcie-throughput")]
    PcieThroughput(PcieThroughputArgs),
}

/// VLLM-SM75-RT SM75 inference runtime.
#[derive(Debug, Parser)]
#[command(
    name = "sm75-rt",
    version = sm75_core::metrics::SM75_RT_RELEASE_VERSION,
    about = "SM75-RT inference runtime for Qwen4-35B-A3B, Qwen3.8-27B, and Muse-Glimmer-1.5-30B-NVFP4"
)]
struct Cli {
    /// Optional diagnostic/serving subcommand (omitted = default serve / CLI flags mode).
    #[command(subcommand)]
    command: Option<Command>,

    /// Print canonical JSON schema of all standardized user-tunable parameters (Contract C-508/C-701) and exit 0.
    #[arg(long, global = true, default_value_t = false)]
    print_schema: bool,

    /// Probe hardware (or use `--gpus`/`--vram-gib`), resolve all `auto` tuning parameters, print
    /// structured effective config + reproducible pure CLI commands as JSON, and exit 0 (Contract C-703).
    #[arg(long, global = true, default_value_t = false)]
    print_effective_config: bool,

    /// Optional named hardware/workload preset (`auto`, `long`, `multi`, `4xt10-peak`, `2xt10`,
    /// `8xt10-tp8`, `8xt10-dp2tp4`, `4xt10-dp2tp2`, `11g`, `24g`).
    #[arg(long, env = "SM75_PRESET", global = true, value_parser = parse_preset_arg)]
    preset: Option<String>,

    /// Optional synthetic GPU count override for offline `--print-effective-config`.
    #[arg(long, value_name = "N")]
    gpus: Option<u32>,

    /// Optional synthetic per-GPU VRAM override in GiB for offline `--print-effective-config`.
    #[arg(long, value_name = "GIB")]
    vram_gib: Option<f64>,

    /// Optional synthetic host RAM override in GiB for offline `--print-effective-config`.
    #[arg(long, value_name = "GIB")]
    host_ram_gib: Option<f64>,

    /// Optional synthetic PCIe Switch full-mesh topology override (`true|false`) for `--print-effective-config`.
    #[arg(long, value_parser = parse_bool_flag_arg)]
    switch_full_mesh: Option<bool>,

    /// Optional JSON configuration file loaded before CLI flags (precedence: defaults < env < preset < JSON < CLI).
    #[arg(long, value_name = "PATH", global = true)]
    config_json: Option<PathBuf>,

    /// Local HuggingFace model checkpoint directory.
    #[arg(long, env = "MODEL", global = true, default_value = "")]
    model: String,

    /// Model identifier exposed in `/v1/models` and `/metrics`.
    #[arg(long, env = "SERVED_MODEL_NAME", global = true)]
    served_model_name: Option<String>,

    /// Target model architecture (`auto`, `qwen4`, `qwen38`, or `muse_glimmer`); auto-detected from `config.json` if omitted.
    #[arg(long, env = "SM75_ARCH", value_enum, global = true)]
    arch: Option<ArchArg>,

    /// Weight quantization scheme (`auto`, `fp8`, or `nvfp4`); auto-detected from Safetensors checkpoint if omitted.
    #[arg(long, env = "SM75_QUANT", value_enum, global = true)]
    quant: Option<QuantArg>,

    /// Unified weight precision mode (`fp16_quality` default lossless, `int8_speed` one-click SM75 speed/VRAM, or `custom`).
    #[arg(
        long,
        env = "SM75_PRECISION_MODE",
        global = true,
        value_parser = parse_precision_mode_arg
    )]
    precision_mode: Option<PrecisionMode>,

    /// Dense projection quantization mode (`fp16` default; `int8-group128` or `w8a16` optional).
    #[arg(long, env = "SM75_DENSE_QUANT", value_enum, global = true)]
    dense_quant: Option<DenseQuantArg>,

    /// `lm_head` quantization mode (`fp16` default; `w8a16` or `int8-group128` optional).
    #[arg(long, env = "SM75_LM_HEAD_QUANT", value_enum, global = true)]
    lm_head_quant: Option<LmHeadQuantArg>,

    /// Prefill AllReduce wire precision (`fp16` default lossless, or `int8` under opt-in Int8Speed/Custom).
    #[arg(
        long,
        env = "SM75_PREFILL_AR_DTYPE",
        global = true,
        value_parser = parse_prefill_ar_dtype_arg
    )]
    prefill_ar_dtype: Option<PrefillArDType>,

    /// QSA10 Indexer Pool-2 compressed-K cache dtype (`fp16` default 256B/blk, or `int8` 132B SoA on Qwen4).
    #[arg(
        long,
        env = "SM75_QSA_INDEXER_DTYPE",
        global = true,
        value_parser = parse_qsa_indexer_dtype_arg
    )]
    qsa_indexer_dtype: Option<QsaIndexerDType>,

    /// Qwen4 MoE Prefill inner accumulator policy (`auto` default, `fp32` exact, or `fp16_prescaled`).
    #[arg(
        long,
        env = "SM75_MOE_PREFILL_ACCUM",
        global = true,
        value_parser = parse_moe_prefill_accum_arg
    )]
    moe_prefill_accum: Option<MoePrefillAccumMode>,

    /// Minimum per-tensor SQNR (dB) required before INT8 Group128 auto-fallback (default: `35.0`).
    #[arg(long, env = "SM75_INT8_SQNR_MIN_DB", global = true)]
    int8_sqnr_min_db: Option<f32>,

    /// Main attention KV cache format (`fp16`, `fp8`, or `nvfp4`; default: `fp8`).
    #[arg(long, env = "SM75_KV_CACHE_DTYPE", value_enum, global = true)]
    kv_cache_dtype: Option<KvDTypeArg>,

    /// Enable GPU / tiered prefix caching reuse (`SM75_ENABLE_PREFIX_CACHING`, default: `true`).
    /// Accepts both bare `--enable-prefix-caching` and `--enable-prefix-caching=true|false`.
    #[arg(
        long,
        env = "SM75_ENABLE_PREFIX_CACHING",
        global = true,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true,
        value_parser = parse_bool_flag_arg
    )]
    enable_prefix_caching: Option<bool>,

    /// Legacy hidden alias: Muse-Glimmer intra-island Radix SWA-2048 snapshot reuse slots (`0..=16`).
    #[arg(
        long,
        env = "SM75_MUSE_RADIX_SLOTS",
        global = true,
        hide = true,
        value_parser = parse_muse_radix_slots_arg
    )]
    muse_radix_slots: Option<u32>,

    /// Context length (`-1` or `auto` fits maximum GPU KV pool across all SpecModes).
    #[arg(
        long,
        env = "SM75_MAX_MODEL_LEN",
        global = true,
        allow_hyphen_values = true,
        value_parser = parse_max_model_len
    )]
    max_model_len: Option<i64>,

    /// Maximum concurrent active sequences (`[1, 64]`, default: `4` unless overridden by `--preset`).
    #[arg(long, env = "SM75_MAX_NUM_SEQS", global = true)]
    max_num_seqs: Option<u32>,

    /// Maximum total tokens scheduled per chunked-prefill batch.
    /// When omitted, resolves to `2048` on Muse-Glimmer, `12288` on Qwen4 TP>=4 when
    /// `--prefill-chunk-12k != 0` and VRAM headroom permits, else `5120`.
    #[arg(long, env = "SM75_MAX_NUM_BATCHED_TOKENS", global = true)]
    max_num_batched_tokens: Option<u32>,

    /// Long-prefill token budget threshold for mixed decode/prefill scheduling (default: `1920`).
    #[arg(long, env = "SM75_LONG_PREFILL_TOKEN_THRESHOLD", global = true)]
    long_prefill_token_threshold: Option<u32>,

    /// Fraction of per-GPU VRAM allocated to runtime + KV cache (`[0.2, 0.98]`, default: `0.90`).
    #[arg(long, env = "SM75_GPU_MEMORY_UTILIZATION", global = true)]
    gpu_memory_utilization: Option<f32>,

    /// Host pinned RAM allocated for Tier-2 CPU KV prefix offload (`auto`, `0`/`off`, or GiB).
    /// Under `auto`, uses anti-inversion host RAM guardrails (`resolve_auto_kv_offload_gib`).
    #[arg(
        long = "kv-offloading-size",
        aliases = ["cpu-kv-offload-gib", "kv-cpu-offload-gb"],
        env = "SM75_KV_CPU_OFFLOAD_GB",
        global = true,
        default_value = "auto",
        value_parser = parse_kv_offload_mode_arg
    )]
    cpu_kv_offload_gib: KvOffloadMode,

    /// Cross-DP L1.5 GPU-to-GPU KV peer transfer policy (`auto`, `off`, or `on`; default: `auto`).
    #[arg(
        long,
        env = "SM75_DP_KV_P2P",
        global = true,
        default_value = "auto",
        value_parser = parse_dp_kv_p2p_arg
    )]
    dp_kv_p2p: DpKvP2pMode,

    /// Optional L3 V5 `O_DIRECT` SSD prefix cache directory (`SM75_SSD_CACHE_DIR`).
    #[arg(long, env = "SM75_SSD_CACHE_DIR", global = true)]
    ssd_cache_dir: Option<String>,

    /// Maximum L3 V5 SSD prefix cache disk quota in GiB (default: `256`).
    #[arg(
        long,
        env = "SM75_SSD_CACHE_MAX_GB",
        global = true,
        default_value_t = DEFAULT_SSD_CACHE_MAX_GB
    )]
    ssd_cache_max_gb: u64,

    /// Legacy hidden alias: interval checkpoint spacing in tokens for L3 V5 SSD prefix cache.
    #[arg(
        long,
        env = "SM75_SSD_CACHE_INTERVAL_TOKENS",
        global = true,
        hide = true,
        default_value_t = DEFAULT_SSD_CACHE_INTERVAL_TOKENS
    )]
    ssd_cache_interval_tokens: u32,

    /// Multimodal image embedding cache budget in MiB (default: `2048`, `0` disables).
    #[arg(
        long,
        env = "SM75_IMAGE_EMBED_CACHE_MB",
        global = true,
        default_value_t = DEFAULT_IMAGE_EMBED_CACHE_MB
    )]
    image_embed_cache_mb: usize,

    /// Multimodal image decode worker concurrency (`SM75_IMAGE_DECODE_CONCURRENCY`, default: `8`).
    #[arg(
        long,
        env = "SM75_IMAGE_DECODE_CONCURRENCY",
        global = true,
        default_value_t = DEFAULT_IMAGE_DECODE_CONCURRENCY
    )]
    image_decode_concurrency: usize,

    /// `.sm75pack` v2 weight cache mode (`auto`, `off`, `readonly`, or `rebuild`).
    #[arg(
        long,
        alias = "pack-cache",
        env = "SM75_PACK_CACHE",
        global = true,
        default_value = DEFAULT_PACK_CACHE_MODE,
        value_parser = parse_pack_cache_mode_arg
    )]
    pack_cache_mode: String,

    /// Optional `.sm75pack` cache directory override (`SM75_PACK_CACHE_DIR`).
    #[arg(long, env = "SM75_PACK_CACHE_DIR", global = true)]
    pack_cache_dir: Option<String>,

    /// Optional `.sm75pack` cache disk quota in GiB (`0` = unlimited unless `--pack-cache-quota-mode auto`).
    #[arg(
        long,
        env = "SM75_PACK_CACHE_MAX_GB",
        global = true,
        default_value_t = DEFAULT_PACK_CACHE_MAX_GB
    )]
    pack_cache_max_gb: u32,

    /// Optional `.sm75pack` disk quota governance mode (`auto`, `manual`, or `unlimited`).
    #[arg(
        long,
        env = "SM75_PACK_CACHE_QUOTA_MODE",
        global = true,
        value_parser = parse_pack_cache_quota_mode_arg
    )]
    pack_cache_quota_mode: Option<PackCacheQuotaMode>,

    /// Optional parallel `pread` thread count for `.sm75pack` hydration (`[1, 32]`).
    #[arg(long, env = "SM75_PACK_READ_THREADS", global = true)]
    pack_read_threads: Option<usize>,

    /// Commit cold-loaded `.sm75pack` v2 caches asynchronously post-ready (default: `true`).
    /// Accepts both bare `--pack-async-commit` and `--pack-async-commit=true|false`.
    #[arg(
        long,
        env = "SM75_PACK_ASYNC_COMMIT",
        global = true,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true,
        value_parser = parse_bool_flag_arg
    )]
    pack_async_commit: Option<bool>,

    /// Bounded raw-layer background prefetch host RAM cap in GiB (default: `4.0`, `0` disables).
    #[arg(
        long,
        env = "SM75_LOAD_PREFETCH_BUDGET_GB",
        global = true,
        default_value_t = DEFAULT_LOAD_PREFETCH_BUDGET_GB
    )]
    load_prefetch_budget_gb: f32,

    /// Qwen4 PLE/Engram host RAM residency mode (`auto`, `ram`, or `mmap`).
    #[arg(
        long,
        env = "SM75_PLE_RAM_MODE",
        global = true,
        default_value = DEFAULT_PLE_RAM_MODE,
        value_parser = parse_ple_ram_mode_arg
    )]
    ple_ram_mode: String,

    /// Optional periodic glibc `malloc_trim(0)` interval in seconds (`0` = trim once after load).
    #[arg(
        long,
        env = "SM75_HOST_MALLOC_TRIM_SECS",
        global = true,
        default_value_t = DEFAULT_HOST_MALLOC_TRIM_SECS
    )]
    host_malloc_trim_secs: u64,

    /// Prefill `StaticArena` workspace MiB (`auto` or integer in `[128, 4096]`).
    #[arg(
        long,
        env = "SM75_PREFILL_WS_MB",
        global = true,
        value_parser = parse_prefill_ws_mb_arg
    )]
    prefill_ws_mb: Option<String>,

    /// Persistent Dual-FP16 dense cache policy (`auto`, `on`, or `off`).
    #[arg(
        long,
        env = "SM75_DUAL_FP16_CACHE",
        global = true,
        value_parser = parse_dual_fp16_cache_arg
    )]
    dual_fp16_cache: Option<String>,

    /// 4-slot LRU FP8->FP16 half-precision dense weight ring policy (`auto`, `on`, or `off`).
    #[arg(
        long,
        env = "SM75_FP8_HALF_RING",
        global = true,
        value_parser = parse_fp8_half_ring_arg
    )]
    fp8_half_ring: Option<String>,

    /// Disable decode CUDA Graph capture/replay (default: `false`).
    /// Accepts both bare `--disable-cuda-graph` and `--disable-cuda-graph=true|false`.
    #[arg(
        long,
        env = "SM75_DISABLE_CUDA_GRAPH",
        global = true,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true,
        value_parser = parse_bool_flag_arg
    )]
    disable_cuda_graph: Option<bool>,

    /// Lossless FP16 P2P DMA collective mode (`auto`, `on`, `off`, `pinned`, or `direct`).
    #[arg(
        long,
        alias = "p2p-dma",
        env = "SM75_ENABLE_P2P_DMA",
        global = true,
        value_parser = parse_p2p_dma_mode_arg
    )]
    p2p_dma_mode: Option<String>,

    /// Lossless FP16 Prefill AllReduce route (`auto`, `nccl`, `p2p`/`direct_p2p`, `hier_p2p`, or `host`/`host_pinned_async`).
    #[arg(
        long,
        env = "SM75_PREFILL_AR_ROUTE",
        global = true,
        value_parser = parse_prefill_ar_route_arg
    )]
    prefill_ar_route: Option<String>,

    /// Lossless Prefill Hyper-Connection SP4 policy (`auto`, `on`, or `off`).
    /// Accepts both bare `--prefill-hc-sp` and `--prefill-hc-sp=true|false|on|off|auto`.
    #[arg(
        long,
        env = "SM75_PREFILL_HC_SP",
        global = true,
        num_args = 0..=1,
        default_missing_value = "on",
        require_equals = true,
        value_parser = parse_prefill_hc_sp_arg
    )]
    prefill_hc_sp: Option<String>,

    /// Per-request HTTP timeout in seconds (`0` = disabled for 1M long prefills).
    #[arg(
        long,
        env = "SM75_REQUEST_TIMEOUT_SECS",
        global = true,
        default_value_t = DEFAULT_REQUEST_TIMEOUT_SECS
    )]
    request_timeout_secs: u64,

    /// Maximum HTTP request body size in bytes (default: `268435456` = 256 MiB).
    #[arg(
        long,
        env = "SM75_MAX_BODY_BYTES",
        global = true,
        default_value_t = DEFAULT_MAX_BODY_BYTES
    )]
    max_body_bytes: usize,

    /// GPU worker tail-spin duration in microseconds before blocking wait (default: `50`).
    #[arg(
        long,
        env = "SM75_WORKER_SPIN_US",
        global = true,
        default_value_t = DEFAULT_WORKER_SPIN_US
    )]
    worker_spin_us: u64,

    /// 12K prefill chunking mode (`auto`, `1`, or `0`; Muse-Glimmer remains locked to 2048).
    #[arg(
        long = "prefill-chunk-12k",
        env = "SM75_PREFILL_CHUNK_12K",
        global = true,
        value_parser = parse_prefill_chunk_12k_mode
    )]
    prefill_chunk_12k: Option<String>,

    /// Active MoE experts per token (Qwen4 `k_train=8`; setting != 8 enables Watch Your Norms calibration).
    #[arg(long, global = true)]
    moe_top_k: Option<u32>,

    /// Speculative decoding method (`off`, `mtp`, `dflash2`, `dspark`; default: `off`).
    #[arg(
        long,
        alias = "speculative-method",
        env = "SM75_SPEC_METHOD",
        value_enum,
        global = true
    )]
    spec_method: Option<SpecMethodArg>,

    /// Local path to DFlash2 / DSpark draft checkpoint.
    #[arg(
        long,
        alias = "speculative-draft-model",
        env = "DRAFT_MODEL",
        global = true
    )]
    draft_model: Option<String>,

    /// Number of speculative draft tokens per verification step.
    #[arg(
        long,
        alias = "num-speculative-tokens",
        env = "SM75_NUM_SPECULATIVE_TOKENS",
        global = true
    )]
    num_spec_tokens: Option<u32>,

    /// Adaptive speculative drafting switch (`--spec-adaptive` or `--spec-adaptive=true|false|1|0`;
    /// falls back to `SM75_SPEC_ADAPTIVE` / `SM75_DFLASH_ADAPTIVE`).
    #[arg(
        long,
        env = "SM75_SPEC_ADAPTIVE",
        global = true,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true,
        value_parser = parse_spec_adaptive_arg
    )]
    spec_adaptive: Option<bool>,

    /// Tensor-parallel degree (`auto`, `1`, `2`, `4`, or `8`; `auto` probes visible GPUs via `floor_pow2`).
    #[arg(
        long,
        alias = "tensor-parallel-size",
        env = "SM75_TP",
        global = true,
        default_value = "auto",
        value_parser = parse_tp_arg
    )]
    tp: TpArg,

    /// Expert-parallel degree (defaults to `min(tp, 4)` for Qwen4 MoE, else 1).
    #[arg(
        long,
        alias = "expert-parallel-size",
        env = "SM75_EP",
        global = true
    )]
    ep: Option<u32>,

    /// Decode context-parallel degree dividing `--tp`.
    #[arg(
        long,
        alias = "decode-context-parallel-size",
        env = "SM75_DCP",
        global = true
    )]
    dcp: Option<u32>,

    /// Data-parallel replica count (default `1`, or `2` under `8xt10-dp2tp4` / 8-GPU `multi` preset).
    #[arg(
        long,
        alias = "data-parallel-size",
        env = "SM75_DP",
        global = true
    )]
    dp: Option<u32>,

    /// Promoted: 2-MB prefill ping-pong compute/comm overlap (`auto`, `on`, or `off`).
    #[arg(
        long,
        env = "SM75_PREFILL_PINGPONG",
        global = true,
        value_parser = parse_auto_bool_arg
    )]
    prefill_pingpong: Option<String>,

    /// Promoted: Skinny MoE NVFP4 duplicate VEC4 weight layout (`auto`, `on`, or `off`).
    #[arg(
        long,
        env = "SM75_SKINNY_MOE_NVFP4",
        global = true,
        value_parser = parse_auto_bool_arg
    )]
    skinny_moe_nvfp4: Option<String>,

    /// Promoted: QSA adaptive Bq=2 minimum visible sequence length (`auto` = 0, or integer).
    #[arg(
        long,
        env = "SM75_QSA_BQ2_MIN_VIS",
        global = true,
        value_parser = parse_auto_u32_arg
    )]
    qsa_bq2_min_vis: Option<String>,

    /// Promoted: NVFP4 MoE 2-CTA FP32 fused prefill kernel policy (`auto`, `on`, or `off`).
    #[arg(
        long,
        env = "SM75_MOE_NVFP4_2CTA_FP32",
        global = true,
        value_parser = parse_auto_bool_arg
    )]
    moe_nvfp4_2cta: Option<String>,

    /// Promoted: Idle burst request coalesce window in ms (`0` if `max_num_seqs <= 1` else `10` when omitted).
    #[arg(long, env = "SM75_IDLE_COALESCE_MS", global = true)]
    idle_coalesce_ms: Option<u64>,

    /// Promoted: Packed multi-request prefill hold-off wait window in ms (default `120`; `0` disables).
    #[arg(long, env = "SM75_PACKED_PREFILL_WAIT_MS", global = true)]
    packed_prefill_wait_ms: Option<u64>,

    /// Promoted: Packed prefill minimum active decode sequence count (default `4`).
    #[arg(
        long,
        env = "SM75_PACKED_PREFILL_MIN_DECODE",
        global = true,
        default_value_t = DEFAULT_PACKED_PREFILL_MIN_DECODE
    )]
    packed_prefill_min_decode: usize,

    /// Promoted: Packed prefill maximum prompts per coalesced batch (default `4`).
    #[arg(
        long,
        env = "SM75_PACKED_PREFILL_MAX_BATCH",
        global = true,
        default_value_t = DEFAULT_PACKED_PREFILL_MAX_BATCH
    )]
    packed_prefill_max_batch: usize,

    /// Promoted: Packed prefill maximum combined prompt tokens per batch (default `8192`).
    #[arg(
        long,
        env = "SM75_PACKED_PREFILL_MAX_TOKENS",
        global = true,
        default_value_t = DEFAULT_PACKED_PREFILL_MAX_TOKENS
    )]
    packed_prefill_max_tokens: usize,

    /// Promoted: Packed prefill minimum prompt length eligible for coalescing (default `128`).
    #[arg(
        long,
        env = "SM75_PACKED_PREFILL_MIN_LEN",
        global = true,
        default_value_t = DEFAULT_PACKED_PREFILL_MIN_LEN
    )]
    packed_prefill_min_len: usize,

    /// Legacy hidden alias: Pool 3 GPU recurrent checkpoint slot cap (`0..=64`; omitted = auto).
    #[arg(long, env = "SM75_POOL3_MAX_SLOTS", global = true, hide = true)]
    pool3_max_slots: Option<u32>,

    /// Legacy hidden alias: Pool 3 host spill slot count (omitted = auto scaled by RAM/DP).
    #[arg(long, env = "SM75_POOL3_HOST_SPILL_SLOTS", global = true, hide = true)]
    pool3_host_spill_slots: Option<usize>,

    /// Legacy hidden alias: Enable Premix L2 pinned host state tier (default `true`).
    #[arg(
        long,
        env = "SM75_ENABLE_PREMIX_L2",
        global = true,
        hide = true,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true,
        value_parser = parse_bool_flag_arg
    )]
    enable_premix_l2: Option<bool>,

    /// Legacy hidden alias: Optional Premix L2 host state tier slot ceiling.
    #[arg(long, env = "SM75_L2_STATE_MAX_SLOTS", global = true, hide = true)]
    l2_state_max_slots: Option<usize>,

    /// Promoted: DP router queued-token imbalance circuit breaker (`32768` default; `0`/`off` disables).
    #[arg(
        long,
        env = "SM75_DP_MAX_QUEUED_TOKEN_IMBALANCE",
        global = true,
        value_parser = parse_dp_imbalance_arg
    )]
    dp_max_queued_token_imbalance: Option<u64>,

    /// Promoted: Comma-separated decode CUDA Graph batch capture sizes (omitted = auto powers of 2 `<= max_num_seqs`).
    #[arg(long, env = "SM75_CUDA_GRAPH_CAPTURE_SIZES", global = true)]
    cuda_graph_capture_sizes: Option<String>,

    /// Promoted: Explicit PCIe `PIX` domain group size override (omitted = auto probed).
    #[arg(long, env = "SM75_PIX_GROUP_SIZE", global = true)]
    pix_group_size: Option<u32>,

    /// Promoted: Comma-separated allowlist of remote hostnames permitted for image URL downloads.
    #[arg(long, env = "SM75_IMAGE_ALLOWED_HOSTS", global = true)]
    image_allowed_hosts: Option<String>,

    /// Promoted: Forward unknown tool-call names cleanly instead of dropping (default `true`).
    #[arg(
        long,
        env = "SM75_TOOLCALL_FORWARD_UNKNOWN",
        global = true,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true,
        value_parser = parse_bool_flag_arg
    )]
    toolcall_forward_unknown: Option<bool>,

    /// Promoted: Enable tool-call compatibility parser heuristics (default `true`).
    #[arg(
        long,
        env = "SM75_TOOLCALL_COMPAT_MODE",
        global = true,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true,
        value_parser = parse_bool_flag_arg
    )]
    toolcall_compat_mode: Option<bool>,

    /// Promoted: Optional P-State supervisor state file path override.
    #[arg(long, env = "SM75_PSTATE_STATE_PATH", global = true)]
    pstate_state_path: Option<String>,

    /// Promoted: Optional explicit path to `libvllm_sm75_aot.so`.
    #[arg(long, env = "SM75_AOT_LIB_PATH", global = true)]
    aot_lib_path: Option<String>,

    /// Promoted: Optional explicit path to `libhumming_sm75_aot.so`.
    #[arg(long, env = "SM75_HUMMING_LIB_PATH", global = true)]
    humming_lib_path: Option<String>,

    /// Optional visible GPU list (`CUDA_VISIBLE_DEVICES`, e.g. `0,1,2,3`).
    #[arg(long, env = "CUDA_VISIBLE_DEVICES", global = true)]
    cuda_visible_devices: Option<String>,

    /// Vision/ViT encoder mode (`auto` honors `SM75_VISION`, `off` skips GPU 0 ViT load and reclaims ~0.96 GiB).
    #[arg(long, value_enum, global = true, default_value_t = VisionArg::Auto)]
    vision: VisionArg,

    /// Vision/ViT residency mode (`ephemeral`, `resident`, or `off`; `SM75_VISION`).
    #[arg(
        long,
        env = "SM75_VISION",
        global = true,
        value_parser = parse_vision_mode_arg
    )]
    vision_mode: Option<String>,

    /// Maximum multimodal images accepted per chat prompt (`[1, 128]`).
    #[arg(
        long,
        env = "SM75_MAX_IMAGES_PER_PROMPT",
        global = true,
        default_value_t = sm75_core::config::DEFAULT_MAX_IMAGES_PER_PROMPT
    )]
    max_images_per_prompt: u32,

    /// Maximum multimodal videos accepted per prompt (`[0, 8]`; `0` disables video input).
    #[arg(
        long,
        env = "SM75_MAX_VIDEOS_PER_PROMPT",
        global = true,
        default_value_t = DEFAULT_MAX_VIDEOS_PER_PROMPT
    )]
    max_videos_per_prompt: u32,

    /// Target video frame sampling rate in frames per second (`(0.0, 60.0]`, default: `2.0`).
    #[arg(
        long,
        env = "SM75_VIDEO_FPS",
        global = true,
        default_value_t = DEFAULT_VIDEO_FPS
    )]
    video_fps: f32,

    /// Maximum sampled frames per video (`[1, 128]`, default: `32`).
    #[arg(
        long,
        env = "SM75_VIDEO_MAX_FRAMES",
        global = true,
        default_value_t = DEFAULT_VIDEO_MAX_FRAMES
    )]
    video_max_frames: u32,

    /// Maximum multimodal audio inputs accepted per prompt (`[0, 8]`, default: `0`).
    #[arg(
        long,
        global = true,
        default_value_t = DEFAULT_MAX_AUDIOS_PER_PROMPT
    )]
    max_audios_per_prompt: u32,

    /// Output reasoning/tool parser dialect (`qwen4`, `qwen3-coder`, or `muse_glimmer`; defaults to arch dialect).
    #[arg(long, value_enum, global = true)]
    parser: Option<ParserArg>,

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

    /// Attach reproducibility manifest metadata (GPU props, HostTopology, AOT manifest hash,
    /// effective config fingerprint) to `--bench-real-model` output.
    #[arg(long, default_value_t = false)]
    manifest: bool,

    #[arg(skip)]
    config_json_precision_mode: Option<PrecisionMode>,
    #[arg(skip)]
    config_json_dense_quant: Option<DenseQuantMode>,
    #[arg(skip)]
    config_json_lm_head_quant: Option<LmHeadQuantMode>,
    #[arg(skip)]
    config_json_prefill_ar_dtype: Option<PrefillArDType>,
    #[arg(skip)]
    config_json_qsa_indexer_dtype: Option<QsaIndexerDType>,
    #[arg(skip)]
    config_json_moe_prefill_accum: Option<MoePrefillAccumMode>,
    #[arg(skip)]
    precision_mode_from_cli: bool,
    #[arg(skip)]
    dense_quant_from_cli: bool,
    #[arg(skip)]
    lm_head_quant_from_cli: bool,
    #[arg(skip)]
    prefill_ar_dtype_from_cli: bool,
    #[arg(skip)]
    qsa_indexer_dtype_from_cli: bool,
    #[arg(skip)]
    moe_prefill_accum_from_cli: bool,
}

fn apply_precision_arg_sources(cli: &mut Cli, matches: &clap::ArgMatches) {
    cli.precision_mode_from_cli =
        matches.value_source("precision_mode") == Some(ValueSource::CommandLine);
    cli.dense_quant_from_cli =
        matches.value_source("dense_quant") == Some(ValueSource::CommandLine);
    cli.lm_head_quant_from_cli =
        matches.value_source("lm_head_quant") == Some(ValueSource::CommandLine);
    cli.prefill_ar_dtype_from_cli =
        matches.value_source("prefill_ar_dtype") == Some(ValueSource::CommandLine);
    cli.qsa_indexer_dtype_from_cli =
        matches.value_source("qsa_indexer_dtype") == Some(ValueSource::CommandLine);
    cli.moe_prefill_accum_from_cli =
        matches.value_source("moe_prefill_accum") == Some(ValueSource::CommandLine);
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

    let arch = if let Some(explicit) = cli.arch.and_then(ArchArg::into_model_arch) {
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

    let quant = if let Some(explicit) = cli.quant.and_then(QuantArg::into_quant_scheme) {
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
            if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                    let mt = val
                        .get("model_type")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let tc_mt = val
                        .get("text_config")
                        .and_then(|tc| tc.get("model_type"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if mt == "muse_glimmer"
                        || mt == "muse_glimmer_text"
                        || tc_mt == "muse_glimmer"
                        || tc_mt == "muse_glimmer_text"
                    {
                        return ModelArch::MuseGlimmer15_30B;
                    }
                }
            }
            if let Ok(geom) = ModelGeometry::from_hf_config_json(&cfg_path) {
                return geom.arch;
            }
        }
    }
    let lower = cli.model.to_ascii_lowercase();
    let resolved_lower = resolved_model_path.to_ascii_lowercase();
    if lower.contains("muse")
        || lower.contains("glimmer")
        || resolved_lower.contains("muse")
        || resolved_lower.contains("glimmer")
    {
        return ModelArch::MuseGlimmer15_30B;
    }
    if lower.contains("qwen3.8")
        || lower.contains("qwen38")
        || lower.contains("27b")
        || resolved_lower.contains("qwen3.8")
        || resolved_lower.contains("qwen38")
    {
        return ModelArch::Qwen38Dense27B;
    }
    ModelArch::Qwen4Moe35BA3B
}

/// Probe live authoritative `HostTopology` via real CUDA `query_device_props` + sysfs NUMA/PCIe,
/// falling back cleanly to `HostTopology::detect_host_only` when CUDA is unavailable.
pub(crate) fn probe_live_host_topology(cuda_visible_devices: Option<&str>) -> HostTopology {
    if let Ok(rt) = CudaRuntime::new_real() {
        if rt.backend() == CudaBackend::RealCuda && !rt.devices().is_empty() {
            let all_ids: Vec<i32> = rt.devices().iter().map(|d| d.device_id).collect();
            let chosen_ids = match cuda_visible_devices
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .and_then(parse_cuda_visible_devices)
            {
                Some(mask) => {
                    let filtered: Vec<i32> = mask
                        .iter()
                        .copied()
                        .filter(|id| all_ids.contains(id))
                        .collect();
                    if filtered.is_empty() {
                        all_ids
                    } else {
                        filtered
                    }
                }
                None => all_ids,
            };
            let probed_p2p = if chosen_ids.len() >= 2 {
                sm75_cuda::p2p::P2pTopologyMatrix::probe(&rt, &chosen_ids).ok()
            } else {
                None
            };
            if let Ok(topo) = rt.probe_host_topology(&chosen_ids, probed_p2p.as_ref()) {
                return topo;
            }
        }
    }
    HostTopology::detect_host_only(cuda_visible_devices)
}

/// Minimal zero-dependency SHA-256 hex digest helper for reproducibility manifests.
fn sha256_hex_bytes(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

/// Build structured reproducibility metadata manifest (`--manifest` on `plan` & `--bench-real-model`).
pub(crate) fn build_reproducibility_manifest(
    cfg: &Sm75Config,
    eff_override: Option<&EffectiveRuntimeConfig>,
    topo_override: Option<&HostTopology>,
) -> serde_json::Value {
    let eff = eff_override.or(cfg.effective_tuning.as_ref());
    let owned_topo;
    let topo = match topo_override {
        Some(t) => t,
        None => {
            owned_topo = probe_live_host_topology(cfg.cuda_visible_devices.as_deref());
            &owned_topo
        }
    };
    let manifest_path = Path::new("/opt/sm75/build-manifest.json");
    let (build_manifest_json, aot_manifest_hash) = match std::fs::read(manifest_path) {
        Ok(raw) => {
            let digest = sha256_hex_bytes(&raw);
            let parsed = serde_json::from_slice::<serde_json::Value>(&raw).ok();
            (parsed, Some(digest))
        }
        Err(_) => (None, None),
    };
    let gpu_props: Vec<serde_json::Value> = topo
        .gpus
        .iter()
        .map(|g| {
            serde_json::json!({
                "device_id": g.device_id,
                "name": g.name,
                "compute_capability": format!("{}.{}", g.compute_major, g.compute_minor),
                "multi_processor_count": g.multi_processor_count,
                "total_vram_bytes": g.total_vram_bytes,
                "pci_bdf": g.pci_bdf,
                "numa_node": g.numa_node,
            })
        })
        .collect();
    serde_json::json!({
        "release_version": sm75_core::metrics::SM75_RT_RELEASE_VERSION,
        "engine_runtime": ENGINE_RUNTIME_NAME,
        "schema_version": TUNING_SCHEMA_VERSION,
        "schema_hash": SCHEMA_HASH,
        "config_fingerprint": eff.map(|e| e.config_fingerprint.as_str()),
        "active_debug_overrides": eff.map(|e| &e.active_debug_overrides),
        "aot_manifest_path": if build_manifest_json.is_some() {
            serde_json::json!(manifest_path.display().to_string())
        } else {
            serde_json::Value::Null
        },
        "aot_manifest_hash": aot_manifest_hash,
        "build_manifest": build_manifest_json,
        "gpu_props": gpu_props,
        "host_topology": topo,
        "recommended_nccl_env": topo.recommended_nccl_env(),
    })
}

fn detect_hardware_for_cli(cli: &Cli) -> HardwareTopologyProfile {
    let has_synth = cli.gpus.is_some()
        || cli.vram_gib.is_some()
        || cli.host_ram_gib.is_some()
        || cli.switch_full_mesh.is_some();
    if !has_synth {
        let topo = probe_live_host_topology(cli.cuda_visible_devices.as_deref());
        return HardwareTopologyProfile::from_host_topology(&topo);
    }
    let base_topo = HostTopology::detect_host_only(cli.cuda_visible_devices.as_deref());
    let base = HardwareTopologyProfile::from_host_topology(&base_topo);
    let gpus = cli.gpus.unwrap_or(base.visible_gpus).max(1);
    let vram_gib = cli.vram_gib.unwrap_or_else(|| base.per_gpu_vram_gib());
    // Always preserve real probed SM count instead of hardcoded VRAM->SM lookup tables.
    let num_sms = base.num_sms.max(1);
    let switch = cli.switch_full_mesh.unwrap_or(base.switch_full_mesh);
    let ram_gib = cli.host_ram_gib.unwrap_or_else(|| base.host_ram_gib());
    let mut hw = HardwareTopologyProfile::for_synthetic(gpus, vram_gib, num_sms, switch, ram_gib);
    if let Some(ref cvd) = cli.cuda_visible_devices {
        if let Some(ids) = parse_cuda_visible_devices(cvd) {
            if cli.gpus.is_none() || ids.len() as u32 == gpus {
                hw.device_ids = ids;
                hw.visible_gpus = hw.device_ids.len().max(1) as u32;
            }
        }
    }
    hw
}

fn build_config_with_detection(
    cli: &Cli,
) -> std::result::Result<(Sm75Config, Option<AutoDetectedCheckpoint>), String> {
    build_config_with_context(cli, None, DebugOverrides::from_env())
}

fn build_config_with_context(
    cli: &Cli,
    hw_override: Option<&HardwareTopologyProfile>,
    debug_overrides: DebugOverrides,
) -> std::result::Result<(Sm75Config, Option<AutoDetectedCheckpoint>), String> {
    let resolved_model_path = resolve_local_model_dir(&cli.model);
    let (arch, quant, auto_det) = detect_arch_and_quant(cli, &resolved_model_path);
    let hw = hw_override
        .cloned()
        .unwrap_or_else(|| detect_hardware_for_cli(cli));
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
            (ModelArch::MuseGlimmer15_30B, QuantScheme::Nvfp4Mixed) => {
                "Muse-Glimmer-1.5-30B-NVFP4".to_string()
            }
            (ModelArch::MuseGlimmer15_30B, QuantScheme::Fp8) => {
                "Muse-Glimmer-1.5-30B-FP8".to_string()
            }
        });

    let mut tuning = RtTuningConfig::default();
    if let Some(ref preset_name) = cli.preset {
        let preset = NamedPreset::from_str(preset_name).map_err(|e| e.to_string())?;
        preset.apply_to(&mut tuning, &hw);
    }

    let (vision_enabled, vision_mode_str) = match cli.vision {
        VisionArg::Off => (false, "off".to_string()),
        VisionArg::Ephemeral => (true, "ephemeral".to_string()),
        VisionArg::Resident => (true, "resident".to_string()),
        VisionArg::Auto => {
            if let Some(ref vm) = cli.vision_mode {
                let norm = normalize_vision_mode(vm).map_err(|e| e.to_string())?;
                (norm != "off", norm)
            } else if cli.preset.is_some() && tuning.vision_mode != VisionMode::default() {
                (tuning.vision_mode != VisionMode::Off, tuning.vision_mode.as_str().to_string())
            } else {
                let env_enabled = resolve_vision_enabled(cli.vision, sm75_core::parse_vision_env());
                if !env_enabled {
                    (false, "off".to_string())
                } else {
                    let mode = std::env::var("SM75_VISION")
                        .ok()
                        .and_then(|v| normalize_vision_mode(&v).ok())
                        .unwrap_or_else(|| DEFAULT_VISION_MODE.to_string());
                    (mode != "off", mode)
                }
            }
        }
    };
    let spec_adaptive = cli.spec_adaptive.unwrap_or(DEFAULT_SPEC_ADAPTIVE);
    let enable_prefix_caching = resolve_enable_prefix_caching(cli);
    let pack_async_commit = resolve_pack_async_commit(cli);
    let disable_cuda_graph = resolve_disable_cuda_graph(cli);
    let prefill_hc_sp = resolve_prefill_hc_sp(cli);
    let enable_cuda_graph = !disable_cuda_graph;

    tuning.model_path = resolved_model_path.clone();
    tuning.served_model_name = served_model_name.clone();
    tuning.arch = match arch {
        ModelArch::Qwen4Moe35BA3B => "qwen4".to_string(),
        ModelArch::Qwen38Dense27B => "qwen38".to_string(),
        ModelArch::MuseGlimmer15_30B => "muse_glimmer".to_string(),
    };
    tuning.quant = match quant {
        QuantScheme::Nvfp4Mixed => "nvfp4".to_string(),
        QuantScheme::Fp8 => "fp8".to_string(),
    };
    if let Some(explicit_tp) = cli.tp.as_opt() {
        tuning.tp = Some(explicit_tp);
    }
    if let Some(explicit_dp) = cli.dp {
        tuning.dp = Some(explicit_dp);
    }
    if let Some(explicit_ep) = cli.ep {
        tuning.ep = Some(explicit_ep);
    }
    if let Some(explicit_dcp) = cli.dcp {
        tuning.dcp = Some(explicit_dcp);
    }
    tuning.cuda_visible_devices = cli
        .cuda_visible_devices
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if let Some(v) = cli.max_model_len {
        tuning.max_model_len = v;
    }
    if let Some(v) = cli.max_num_seqs {
        tuning.max_num_seqs = v;
    }
    if let Some(v) = cli.gpu_memory_utilization {
        tuning.gpu_memory_utilization = v;
    }
    if let Some(sm) = cli.spec_method {
        tuning.spec_method = match sm {
            SpecMethodArg::Off => "off",
            SpecMethodArg::Mtp => "mtp",
            SpecMethodArg::Dflash2 => "dflash2",
            SpecMethodArg::Dspark => "dspark",
        }
        .to_string();
    }
    tuning.draft_model = cli
        .draft_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(resolve_local_model_dir);
    tuning.num_speculative_tokens = cli.num_spec_tokens;
    tuning.spec_adaptive = spec_adaptive;
    if let Some(kd) = cli.kv_cache_dtype {
        tuning.kv_cache_dtype = kd.into();
    }
    tuning.enable_prefix_caching = enable_prefix_caching;
    if let Some(slots) = cli.muse_radix_slots {
        tuning.muse_radix_slots = slots;
    }
    match cli.cpu_kv_offload_gib {
        KvOffloadMode::Auto => {}
        KvOffloadMode::Off => tuning.kv_cpu_offload_gb = Some(0.0),
        KvOffloadMode::ManualGib(gb) => tuning.kv_cpu_offload_gb = Some(gb as f32),
    }
    tuning.ssd_cache_dir = cli
        .ssd_cache_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    tuning.ssd_cache_max_gb = cli.ssd_cache_max_gb;
    tuning.ssd_cache_interval_tokens = cli.ssd_cache_interval_tokens;
    tuning.pool3_max_slots = cli.pool3_max_slots;
    tuning.pool3_host_spill_slots = cli.pool3_host_spill_slots;
    tuning.enable_premix_l2 = cli.enable_premix_l2.unwrap_or(DEFAULT_ENABLE_PREMIX_L2);
    tuning.l2_state_max_slots = cli.l2_state_max_slots;
    tuning.vision_mode = VisionMode::parse_str(&vision_mode_str).map_err(|e| e.to_string())?;
    tuning.max_images_per_prompt = cli.max_images_per_prompt;
    tuning.max_videos_per_prompt = cli.max_videos_per_prompt;
    tuning.video_fps = cli.video_fps;
    tuning.video_max_frames = cli.video_max_frames;
    tuning.max_audios_per_prompt = cli.max_audios_per_prompt;
    tuning.image_embed_cache_mb = cli.image_embed_cache_mb;
    tuning.image_decode_concurrency = cli.image_decode_concurrency;
    tuning.image_allowed_hosts = cli
        .image_allowed_hosts
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    tuning.pack_cache_mode =
        PackCacheMode::parse_str(&cli.pack_cache_mode).map_err(|e| e.to_string())?;
    tuning.pack_cache_dir = cli
        .pack_cache_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let pack_dir_for_quota: Option<PathBuf> = tuning
        .pack_cache_dir
        .as_deref()
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("SM75_PACK_CACHE_DIR")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        })
        .or_else(|| {
            let trimmed = resolved_model_path.trim();
            (!trimmed.is_empty()).then(|| Path::new(trimmed).join(".sm75pack_cache"))
        });
    let effective_pack_cache_max_gb = resolve_pack_cache_max_gb_for_cli(
        cli.pack_cache_quota_mode,
        cli.pack_cache_max_gb,
        pack_dir_for_quota.as_deref(),
    );
    tuning.pack_cache_max_gb = effective_pack_cache_max_gb;
    tuning.pack_read_threads = cli.pack_read_threads;
    tuning.pack_async_commit = pack_async_commit;
    tuning.load_prefetch_budget_gb = cli.load_prefetch_budget_gb;
    tuning.ple_ram_mode = PleRamMode::parse_str(&cli.ple_ram_mode).map_err(|e| e.to_string())?;
    tuning.host_malloc_trim_secs = cli.host_malloc_trim_secs;
    tuning.aot_lib_path = cli
        .aot_lib_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    tuning.humming_lib_path = cli
        .humming_lib_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    // Arch-aware precision precedence:
    // default < --preset < --config-json < env < --precision-mode < explicit sub-flags,
    // re-deriving canonical `precision_mode = infer_precision_mode_for_arch(...)` after explicit overrides.
    let apply_pm_bundle = |t: &mut RtTuningConfig, pm: PrecisionMode| {
        let b = expand_precision_mode_for_arch(
            arch,
            quant,
            pm,
            t.dense_quant,
            t.lm_head_quant,
            t.prefill_ar_dtype,
            t.qsa_indexer_dtype,
            t.moe_prefill_accum,
        );
        t.dense_quant = b.dense_quant;
        t.lm_head_quant = b.lm_head_quant;
        t.prefill_ar_dtype = b.prefill_ar_dtype;
        t.qsa_indexer_dtype = b.qsa_indexer_dtype;
        if pm != PrecisionMode::Custom {
            t.moe_prefill_accum = if arch == ModelArch::Qwen4Moe35BA3B {
                MoePrefillAccumMode::Auto
            } else {
                MoePrefillAccumMode::Fp32
            };
        }
    };
    if let Some(pm) = cli.config_json_precision_mode {
        apply_pm_bundle(&mut tuning, pm);
    }
    if let Some(dq) = cli.config_json_dense_quant {
        tuning.dense_quant = dq;
    }
    if let Some(lq) = cli.config_json_lm_head_quant {
        tuning.lm_head_quant = lq;
    }
    if let Some(ar) = cli.config_json_prefill_ar_dtype {
        tuning.prefill_ar_dtype = ar;
    }
    if let Some(idx) = cli.config_json_qsa_indexer_dtype {
        tuning.qsa_indexer_dtype = idx;
    }
    if let Some(acc) = cli.config_json_moe_prefill_accum {
        tuning.moe_prefill_accum = acc;
    }
    if !cli.precision_mode_from_cli {
        if let Some(pm) = cli.precision_mode {
            apply_pm_bundle(&mut tuning, pm);
        }
    }
    if !cli.dense_quant_from_cli {
        if let Some(dq) = cli.dense_quant {
            tuning.dense_quant = dq.into();
        }
    }
    if !cli.lm_head_quant_from_cli {
        if let Some(lq) = cli.lm_head_quant {
            tuning.lm_head_quant = lq.into();
        }
    }
    if !cli.prefill_ar_dtype_from_cli {
        if let Some(ar) = cli.prefill_ar_dtype {
            tuning.prefill_ar_dtype = ar;
        }
    }
    if !cli.qsa_indexer_dtype_from_cli {
        if let Some(idx) = cli.qsa_indexer_dtype {
            tuning.qsa_indexer_dtype = idx;
        }
    }
    if !cli.moe_prefill_accum_from_cli {
        if let Some(acc) = cli.moe_prefill_accum {
            tuning.moe_prefill_accum = acc;
        }
    }
    if cli.precision_mode_from_cli {
        if let Some(pm) = cli.precision_mode {
            apply_pm_bundle(&mut tuning, pm);
        }
    }
    if cli.dense_quant_from_cli {
        if let Some(dq) = cli.dense_quant {
            tuning.dense_quant = dq.into();
        }
    }
    if cli.lm_head_quant_from_cli {
        if let Some(lq) = cli.lm_head_quant {
            tuning.lm_head_quant = lq.into();
        }
    }
    if cli.prefill_ar_dtype_from_cli {
        if let Some(ar) = cli.prefill_ar_dtype {
            tuning.prefill_ar_dtype = ar;
        }
    }
    if cli.qsa_indexer_dtype_from_cli {
        if let Some(idx) = cli.qsa_indexer_dtype {
            tuning.qsa_indexer_dtype = idx;
        }
    }
    if cli.moe_prefill_accum_from_cli {
        if let Some(acc) = cli.moe_prefill_accum {
            tuning.moe_prefill_accum = acc;
        }
    }
    tuning.precision_mode = infer_precision_mode_for_arch(
        arch,
        quant,
        tuning.dense_quant,
        tuning.lm_head_quant,
        tuning.prefill_ar_dtype,
        tuning.qsa_indexer_dtype,
        tuning.moe_prefill_accum,
    );
    if let Some(sqnr) = cli.int8_sqnr_min_db {
        tuning.int8_sqnr_min_db = sqnr;
    }
    if let Some(ref c12k) = cli.prefill_chunk_12k {
        tuning.prefill_chunk_12k = AutoBool::parse_str(c12k).map_err(|e| e.to_string())?;
    }
    tuning.max_num_batched_tokens = cli.max_num_batched_tokens;
    if let Some(thr) = cli.long_prefill_token_threshold {
        tuning.long_prefill_token_threshold = thr;
    }
    if let Some(ref ws) = cli.prefill_ws_mb {
        tuning.prefill_ws_mb = AutoUsize::parse_str(ws).map_err(|e| e.to_string())?;
    }
    if let Some(ref dual) = cli.dual_fp16_cache {
        tuning.dual_fp16_cache = AutoBool::parse_str(dual).map_err(|e| e.to_string())?;
    }
    if let Some(ref ring) = cli.fp8_half_ring {
        tuning.fp8_half_ring = AutoBool::parse_str(ring).map_err(|e| e.to_string())?;
    }
    if let Some(ref pp) = cli.prefill_pingpong {
        tuning.prefill_pingpong = AutoBool::parse_str(pp).map_err(|e| e.to_string())?;
    }
    if let Some(ref sk) = cli.skinny_moe_nvfp4 {
        tuning.skinny_moe_nvfp4 = AutoBool::parse_str(sk).map_err(|e| e.to_string())?;
    }
    if let Some(ref bq2) = cli.qsa_bq2_min_vis {
        tuning.qsa_bq2_min_vis = AutoU32::parse_str(bq2).map_err(|e| e.to_string())?;
    }
    if let Some(ref m2) = cli.moe_nvfp4_2cta {
        tuning.moe_nvfp4_2cta = AutoBool::parse_str(m2).map_err(|e| e.to_string())?;
    }
    tuning.moe_top_k = cli.moe_top_k.map(|v| v as usize);
    if let Some(ms) = cli.idle_coalesce_ms {
        tuning.idle_coalesce_ms = Some(ms);
    }
    if let Some(wait_ms) = cli.packed_prefill_wait_ms {
        tuning.packed_prefill_wait_ms = wait_ms;
    } else if (tuning.idle_coalesce_ms == Some(0)
        || (tuning.idle_coalesce_ms.is_none()
            && debug_overrides.idle_coalesce_ms_env == Some(0)))
        && debug_overrides.packed_prefill_wait_ms_env.is_none()
    {
        // Issue #20 Arm 04: `SM75_IDLE_COALESCE_MS=0` / `--idle-coalesce-ms 0` cleanly disables
        // packed-prefill hold-off wait unless `--packed-prefill-wait-ms` is explicitly set.
        tuning.packed_prefill_wait_ms = 0;
    }
    tuning.packed_prefill_min_decode = cli.packed_prefill_min_decode;
    tuning.packed_prefill_max_batch = cli.packed_prefill_max_batch;
    tuning.packed_prefill_max_tokens = cli.packed_prefill_max_tokens;
    tuning.packed_prefill_min_len = cli.packed_prefill_min_len;
    if let Some(imb) = cli.dp_max_queued_token_imbalance {
        tuning.dp_max_queued_token_imbalance = if imb == 0 { None } else { Some(imb) };
    }
    tuning.disable_cuda_graph = disable_cuda_graph;
    if let Some(ref csv) = cli.cuda_graph_capture_sizes {
        let trimmed = csv.trim();
        if !trimmed.is_empty() {
            tuning.cuda_graph_capture_sizes = Some(parse_usize_csv_opt(trimmed)?);
        }
    }
    tuning.profile_layers = cli.profile_layers;
    if let Some(ref p2p) = cli.p2p_dma_mode {
        tuning.p2p_dma_mode = P2pDmaModePolicy::parse_str(p2p).map_err(|e| e.to_string())?;
    }
    if let Some(ref ar) = cli.prefill_ar_route {
        tuning.prefill_ar_route = PrefillArRouteMode::parse_str(ar).map_err(|e| e.to_string())?;
    }
    tuning.prefill_hc_sp = AutoBool::parse_str(&prefill_hc_sp).map_err(|e| e.to_string())?;
    tuning.pix_group_size = cli.pix_group_size;
    tuning.request_timeout_secs = cli.request_timeout_secs;
    tuning.max_body_bytes = cli.max_body_bytes;
    tuning.worker_spin_us = cli.worker_spin_us;
    tuning.toolcall_forward_unknown = cli
        .toolcall_forward_unknown
        .unwrap_or(DEFAULT_TOOLCALL_FORWARD_UNKNOWN);
    tuning.toolcall_compat_mode = cli
        .toolcall_compat_mode
        .unwrap_or(DEFAULT_TOOLCALL_COMPAT_MODE);
    tuning.pstate_state_path = cli
        .pstate_state_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    tuning.host = cli.host.clone();
    tuning.port = cli.port;

    let eff = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &tuning,
        &hw,
        arch,
        quant,
        debug_overrides,
    );

    // Preserve raw explicit topology overrides so `cfg.normalize_and_validate()` strictly rejects
    // invalid combinations such as `--tp 4 --ep 8` or `--arch muse --dcp 2`.
    let topology = ParallelTopology {
        tp: cli.tp.as_opt().unwrap_or(eff.tp),
        ep: cli.ep.unwrap_or(eff.ep),
        dcp: cli.dcp.unwrap_or(eff.dcp),
        dp: cli.dp.unwrap_or(eff.dp),
    };

    let spec_mode = match tuning.spec_method.trim().to_ascii_lowercase().as_str() {
        "" | "off" | "none" => SpecMode::Off,
        "mtp" => SpecMode::Mtp {
            num_spec_tokens: cli.num_spec_tokens.unwrap_or(4),
        },
        "dflash2" | "dflash" => {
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
        "dspark" => {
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
        other => {
            return Err(format!("invalid --spec-method '{other}'"));
        }
    };

    let mut ssd_cache = SsdPrefixCacheConfig {
        ssd_cache_dir: tuning.ssd_cache_dir.clone(),
        ssd_cache_max_gb: cli.ssd_cache_max_gb,
        ssd_cache_interval_tokens: cli.ssd_cache_interval_tokens,
        ..SsdPrefixCacheConfig::default()
    };
    ssd_cache.apply_env_overrides();

    let prefill_chunk_12k_mode_str = cli.prefill_chunk_12k.clone().unwrap_or_else(|| {
        match tuning.prefill_chunk_12k {
            AutoBool::On => "1",
            AutoBool::Off => "0",
            AutoBool::Auto => "auto",
        }
        .to_string()
    });
    let max_num_batched_tokens = match cli.max_num_batched_tokens {
        Some(explicit) if arch == ModelArch::MuseGlimmer15_30B && explicit > 2048 => {
            eprintln!(
                "sm75-rt warning: clamping --max-num-batched-tokens={explicit} to 2048 on Muse-Glimmer for Pool 1A SWA ring safety"
            );
            2048
        }
        Some(explicit) => {
            let mode_lower = prefill_chunk_12k_mode_str.trim().to_ascii_lowercase();
            if arch != ModelArch::MuseGlimmer15_30B
                && matches!(mode_lower.as_str(), "1" | "true" | "on" | "yes")
                && explicit < plan::PREFILL_CHUNK_12K_TOKENS
            {
                let msg = format!(
                    "explicit --max-num-batched-tokens={explicit} overrides --prefill-chunk-12k={prefill_chunk_12k_mode_str}"
                );
                tracing::warn!(
                    explicit_max_num_batched_tokens = explicit,
                    prefill_chunk_12k = %prefill_chunk_12k_mode_str,
                    "{msg}"
                );
                eprintln!("sm75-rt warning: {msg}");
            }
            explicit
        }
        None => eff.prefill_chunk_tokens,
    };

    let precision_mode = eff.precision_mode;
    let dense_quant = eff.dense_quant;
    let lm_head_quant = eff.lm_head_quant;
    let prefill_ar_dtype = eff.prefill_ar_dtype;
    let qsa_indexer_dtype = eff.qsa_indexer_dtype;
    let moe_prefill_accum = eff.moe_prefill_accum;
    let prefill_ar_oneway_d2h = eff.prefill_ar_oneway_d2h;
    let kv_dtype = tuning.kv_cache_dtype;
    let prefill_ws_mb_str = tuning.prefill_ws_mb.to_cli_string();
    let dual_fp16_cache_str = tuning.dual_fp16_cache.as_str().to_string();
    let fp8_half_ring_str = tuning.fp8_half_ring.as_str().to_string();
    let p2p_dma_mode_str = tuning.p2p_dma_mode.as_str().to_string();
    let prefill_ar_route_str = tuning.prefill_ar_route.as_str().to_string();

    let mut cfg = Sm75Config {
        model_path: resolved_model_path,
        served_model_name,
        arch,
        quant,
        precision_mode,
        dense_quant,
        lm_head_quant,
        prefill_ar_dtype,
        qsa_indexer_dtype,
        moe_prefill_accum,
        prefill_ar_oneway_d2h,
        int8_sqnr_min_db: tuning.int8_sqnr_min_db,
        kv_dtype,
        max_model_len: tuning.max_model_len,
        max_num_seqs: tuning.max_num_seqs,
        max_num_batched_tokens,
        long_prefill_token_threshold: tuning.long_prefill_token_threshold,
        gpu_memory_utilization: tuning.gpu_memory_utilization,
        cpu_kv_offload_gib: eff.kv_cpu_offload_gb,
        moe_top_k: cli.moe_top_k.or(match arch {
            ModelArch::Qwen4Moe35BA3B => Some(8),
            ModelArch::Qwen38Dense27B | ModelArch::MuseGlimmer15_30B => None,
        }),
        moe_norm_calibration: false,
        moe_alpha_max: 2.0,
        spec_mode,
        topology,
        max_images_per_prompt: cli.max_images_per_prompt,
        max_videos_per_prompt: cli.max_videos_per_prompt,
        video_fps: cli.video_fps,
        video_max_frames: cli.video_max_frames,
        max_audios_per_prompt: cli.max_audios_per_prompt,
        enable_cuda_graph,
        pstate_blocking_sync: true,
        profile_layers: cli.profile_layers,
        host: cli.host.clone(),
        port: cli.port,
        api_key: cli.api_key.clone().filter(|k| !k.is_empty()),
        vision_enabled,
        lm_head_certify_qpn4: sm75_core::parse_lm_head_certify_env(),
        prefill_stall_budget_ms: sm75_core::DEFAULT_PREFILL_STALL_BUDGET_MS,
        pure_phase_interleave: sm75_core::DEFAULT_PURE_PHASE_INTERLEAVE,
        ssd_cache,
        image_embed_cache_mb: cli.image_embed_cache_mb,
        prefill_chunk_12k_mode: prefill_chunk_12k_mode_str,
        cuda_visible_devices: tuning.cuda_visible_devices.clone(),
        spec_adaptive,
        enable_prefix_caching: eff.enable_prefix_caching,
        muse_radix_slots: eff.muse_radix_slots,
        vision_mode: vision_mode_str,
        image_decode_concurrency: cli.image_decode_concurrency,
        pack_cache_mode: cli.pack_cache_mode.clone(),
        pack_cache_dir: tuning.pack_cache_dir.clone(),
        pack_cache_max_gb: effective_pack_cache_max_gb,
        pack_read_threads: cli.pack_read_threads,
        pack_async_commit,
        load_prefetch_budget_gb: cli.load_prefetch_budget_gb,
        ple_ram_mode: cli.ple_ram_mode.clone(),
        host_malloc_trim_secs: cli.host_malloc_trim_secs,
        prefill_ws_mb: prefill_ws_mb_str,
        dual_fp16_cache: dual_fp16_cache_str,
        fp8_half_ring: fp8_half_ring_str,
        beta9_hc_fp16_fused: eff.beta9_hc_fp16_fused,
        beta9_qsa_rev32k: eff.beta9_qsa_rev32k,
        beta9_split_index_qk: eff.beta9_split_index_qk,
        beta9_moe_gdn_strided: eff.beta9_moe_gdn_strided,
        beta9_async_ag_i32: eff.beta9_async_ag_i32,
        beta9_sp4_l0_ple: eff.beta9_sp4_l0_ple,
        disable_cuda_graph,
        p2p_dma_mode: p2p_dma_mode_str,
        prefill_ar_route: prefill_ar_route_str,
        prefill_hc_sp,
        request_timeout_secs: cli.request_timeout_secs,
        max_body_bytes: cli.max_body_bytes,
        worker_spin_us: cli.worker_spin_us,
        tuning,
        effective_tuning: Some(eff),
    };

    cfg.normalize_and_validate()
        .map_err(|e| e.to_string())?;

    // Anti-inversion auto Tier-2 CPU KV offload sizing via `KvOffloadMode::resolve_gib(...)`:
    // guarantees zero capacity-inversion alarms out-of-the-box (`L2 >= 1.1x L1` or clean `0.0` auto-off).
    if cli.cpu_kv_offload_gib == KvOffloadMode::Auto {
        let resolved_gib = if !cfg.enable_prefix_caching {
            0.0f32
        } else if hw.host_ram_bytes > 0 {
            let gpu_kv_total_bytes =
                match EngineTopologyPlan::from_config_with_gpu_mem(&cfg, hw.per_gpu_vram_bytes) {
                    Ok(plan) => plan
                        .estimated_kv_bytes_per_rank
                        .saturating_mul(u64::from(plan.tp.max(1)))
                        .saturating_mul(u64::from(plan.dp.max(1))),
                    Err(_) => (hw.per_gpu_vram_bytes.saturating_mul(45) / 100)
                        .saturating_mul(u64::from(cfg.topology.world_size().max(1))),
                };
            // Qwen4 PLE/Engram pinned host table is ~19.1 GiB when `PleRamMode::Ram` is active
            // (0 GiB pinned under `Mmap` or on Qwen3.8 / Muse-Glimmer).
            let ple_ram_bytes = if cfg.arch == ModelArch::Qwen4Moe35BA3B
                && cfg
                    .effective_tuning
                    .as_ref()
                    .is_some_and(|e| e.ple_ram_mode == PleRamMode::Ram)
            {
                19 * 1024 * 1024 * 1024
            } else {
                0
            };
            let l2_state_reserve_bytes = if cfg.arch != ModelArch::MuseGlimmer15_30B
                && cfg
                    .effective_tuning
                    .as_ref()
                    .is_some_and(|e| e.enable_premix_l2)
            {
                let slots = cfg
                    .effective_tuning
                    .as_ref()
                    .and_then(|e| e.l2_state_max_slots)
                    .unwrap_or(64) as u64;
                slots.saturating_mul(16 * 1024 * 1024)
            } else {
                0
            };
            cli.cpu_kv_offload_gib.resolve_gib(
                hw.host_ram_bytes,
                ple_ram_bytes,
                gpu_kv_total_bytes,
                l2_state_reserve_bytes,
            ) as f32
        } else {
            cfg.cpu_kv_offload_gib
        };
        cfg.cpu_kv_offload_gib = resolved_gib;
        if let Some(ref mut eff_mut) = cfg.effective_tuning {
            eff_mut.kv_cpu_offload_gb = resolved_gib;
        }
    }
    Ok((cfg, auto_det))
}

fn is_forbidden_lossy_ar_key(key: &str) -> bool {
    let lower = key.trim().to_ascii_lowercase();
    lower.contains("lossy_ar")
        || lower.contains("ar_fp8")
        || lower.contains("fp8_ar")
        || lower.contains("ar_int8")
        || lower.contains("int8_ar")
        || lower.contains("ar_compress")
        || lower.contains("ar_quant")
}

/// Apply `--config-json` overrides onto `cli` ONLY for fields not explicitly passed on the CLI
/// (`ValueSource::CommandLine`). Strictly rejects any lossy AllReduce keys (Contract C-508).
fn apply_config_json_str(
    cli: &mut Cli,
    matches: &clap::ArgMatches,
    raw_json: &str,
) -> std::result::Result<(), String> {
    let parsed: serde_json::Value =
        serde_json::from_str(raw_json).map_err(|e| format!("invalid --config-json: {e}"))?;
    let obj = parsed
        .as_object()
        .ok_or_else(|| "--config-json root must be a JSON object".to_string())?;
    for key in obj.keys() {
        if is_forbidden_lossy_ar_key(key) {
            return Err(format!(
                "--config-json key '{key}' is forbidden: VLLM-SM75-RT strictly prohibits lossy AllReduce compression"
            ));
        }
    }

    apply_precision_arg_sources(cli, matches);
    let is_cli = |id: &str| matches.value_source(id) == Some(ValueSource::CommandLine);
    let get_any = |keys: &[&str]| -> Option<&serde_json::Value> {
        keys.iter().find_map(|k| obj.get(*k).filter(|v| !v.is_null()))
    };
    let as_str_val = |v: &serde_json::Value, key: &str| -> std::result::Result<String, String> {
        if let Some(s) = v.as_str() {
            Ok(s.to_string())
        } else if let Some(b) = v.as_bool() {
            Ok(if b { "true" } else { "false" }.to_string())
        } else if let Some(n) = v.as_i64() {
            Ok(n.to_string())
        } else if let Some(n) = v.as_u64() {
            Ok(n.to_string())
        } else if let Some(f) = v.as_f64() {
            Ok(f.to_string())
        } else {
            Err(format!("--config-json '{key}' must be a scalar value"))
        }
    };
    let as_bool_val = |v: &serde_json::Value, key: &str| -> std::result::Result<bool, String> {
        if let Some(b) = v.as_bool() {
            Ok(b)
        } else if let Some(s) = v.as_str() {
            parse_bool_flag_arg(s).map_err(|e| format!("--config-json '{key}': {e}"))
        } else if let Some(n) = v.as_i64() {
            match n {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(format!("--config-json '{key}' expected boolean or 0/1")),
            }
        } else {
            Err(format!("--config-json '{key}' expected boolean"))
        }
    };
    let as_u64_val = |v: &serde_json::Value, key: &str| -> std::result::Result<u64, String> {
        v.as_u64()
            .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
            .ok_or_else(|| format!("--config-json '{key}' expected non-negative integer"))
    };
    let as_f32_val = |v: &serde_json::Value, key: &str| -> std::result::Result<f32, String> {
        v.as_f64()
            .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
            .map(|f| f as f32)
            .ok_or_else(|| format!("--config-json '{key}' expected number"))
    };

    if !is_cli("model") {
        if let Some(v) = get_any(&["model_path", "model"]) {
            cli.model = as_str_val(v, "model_path")?;
        }
    }
    if !is_cli("served_model_name") {
        if let Some(v) = get_any(&["served_model_name"]) {
            cli.served_model_name = Some(as_str_val(v, "served_model_name")?);
        }
    }
    if !is_cli("arch") {
        if let Some(v) = get_any(&["arch"]) {
            let s = as_str_val(v, "arch")?;
            cli.arch = Some(
                ArchArg::from_str(&s, true)
                    .map_err(|e| format!("--config-json 'arch': {e}"))?,
            );
        }
    }
    if !is_cli("quant") {
        if let Some(v) = get_any(&["quant"]) {
            let s = as_str_val(v, "quant")?;
            cli.quant = Some(
                QuantArg::from_str(&s, true)
                    .map_err(|e| format!("--config-json 'quant': {e}"))?,
            );
        }
    }
    if !is_cli("preset") {
        if let Some(v) = get_any(&["preset"]) {
            let s = as_str_val(v, "preset")?;
            cli.preset = Some(parse_preset_arg(&s)?);
        }
    }
    if !is_cli("tp") {
        if let Some(v) = get_any(&["tp", "tensor_parallel_size"]) {
            let s = as_str_val(v, "tp")?;
            cli.tp = parse_tp_arg(&s)?;
        }
    }
    if !is_cli("dp") {
        if let Some(v) = get_any(&["dp", "data_parallel_size"]) {
            cli.dp = Some(as_u64_val(v, "dp")? as u32);
        }
    }
    if !is_cli("ep") {
        if let Some(v) = get_any(&["ep", "expert_parallel_size"]) {
            cli.ep = Some(as_u64_val(v, "ep")? as u32);
        }
    }
    if !is_cli("dcp") {
        if let Some(v) = get_any(&["dcp", "decode_context_parallel_size"]) {
            cli.dcp = Some(as_u64_val(v, "dcp")? as u32);
        }
    }
    if !is_cli("cuda_visible_devices") {
        if let Some(v) = get_any(&["cuda_visible_devices"]) {
            cli.cuda_visible_devices = Some(as_str_val(v, "cuda_visible_devices")?);
        }
    }
    if !is_cli("max_model_len") {
        if let Some(v) = get_any(&["max_model_len"]) {
            let s = as_str_val(v, "max_model_len")?;
            cli.max_model_len = Some(parse_max_model_len(&s)?);
        }
    }
    if !is_cli("max_num_seqs") {
        if let Some(v) = get_any(&["max_num_seqs"]) {
            cli.max_num_seqs = Some(as_u64_val(v, "max_num_seqs")? as u32);
        }
    }
    if !is_cli("gpu_memory_utilization") {
        if let Some(v) = get_any(&["gpu_memory_utilization"]) {
            cli.gpu_memory_utilization = Some(as_f32_val(v, "gpu_memory_utilization")?);
        }
    }
    if !is_cli("spec_method") {
        if let Some(v) = get_any(&["spec_method", "speculative_method"]) {
            let s = as_str_val(v, "spec_method")?;
            cli.spec_method = Some(
                SpecMethodArg::from_str(&s, true)
                    .map_err(|e| format!("--config-json 'spec_method': {e}"))?,
            );
        }
    }
    if !is_cli("draft_model") {
        if let Some(v) = get_any(&["draft_model", "speculative_draft_model"]) {
            cli.draft_model = Some(as_str_val(v, "draft_model")?);
        }
    }
    if !is_cli("num_spec_tokens") {
        if let Some(v) = get_any(&["num_speculative_tokens", "num_spec_tokens"]) {
            cli.num_spec_tokens = Some(as_u64_val(v, "num_speculative_tokens")? as u32);
        }
    }
    if !is_cli("spec_adaptive") {
        if let Some(v) = get_any(&["spec_adaptive"]) {
            cli.spec_adaptive = Some(as_bool_val(v, "spec_adaptive")?);
        }
    }
    if !is_cli("kv_cache_dtype") {
        if let Some(v) = get_any(&["kv_cache_dtype", "kv_dtype"]) {
            let s = as_str_val(v, "kv_cache_dtype")?;
            cli.kv_cache_dtype = Some(
                KvDTypeArg::from_str(&s, true)
                    .map_err(|e| format!("--config-json 'kv_cache_dtype': {e}"))?,
            );
        }
    }
    if !is_cli("enable_prefix_caching") {
        if let Some(v) = get_any(&["enable_prefix_caching", "prefix_caching"]) {
            cli.enable_prefix_caching = Some(as_bool_val(v, "enable_prefix_caching")?);
        }
    }
    if !is_cli("muse_radix_slots") {
        if let Some(v) = get_any(&["muse_radix_slots"]) {
            let s = as_str_val(v, "muse_radix_slots")?;
            cli.muse_radix_slots = Some(parse_muse_radix_slots_arg(&s)?);
        }
    }
    if !is_cli("cpu_kv_offload_gib") {
        let mode_hint = get_any(&["kv_offload_mode"])
            .map(|v| as_str_val(v, "kv_offload_mode"))
            .transpose()?;
        if let Some(ref mh) = mode_hint {
            let norm = mh.trim().to_ascii_lowercase();
            if norm == "auto" {
                cli.cpu_kv_offload_gib = KvOffloadMode::Auto;
            } else if matches!(norm.as_str(), "off" | "none" | "disabled" | "0" | "0.0") {
                cli.cpu_kv_offload_gib = KvOffloadMode::Off;
            } else if norm == "manual" {
                let gb = if let Some(v) =
                    get_any(&["kv_offloading_size", "kv_cpu_offload_gb", "cpu_kv_offload_gib"])
                {
                    as_str_val(v, "kv_cpu_offload_gb")?
                        .parse::<f64>()
                        .map_err(|_| "invalid numeric kv_cpu_offload_gb in --config-json".to_string())?
                } else {
                    0.0
                };
                cli.cpu_kv_offload_gib = KvOffloadMode::from_legacy_gb(gb, Some("manual"));
            } else {
                cli.cpu_kv_offload_gib = parse_kv_offload_mode_arg(mh)?;
            }
        } else if let Some(v) =
            get_any(&["kv_offloading_size", "kv_cpu_offload_gb", "cpu_kv_offload_gib"])
        {
            let s = as_str_val(v, "kv_cpu_offload_gb")?;
            cli.cpu_kv_offload_gib = parse_kv_offload_mode_arg(&s)?;
        }
    }
    if !is_cli("dp_kv_p2p") {
        if let Some(v) = get_any(&["dp_kv_p2p"]) {
            let s = as_str_val(v, "dp_kv_p2p")?;
            cli.dp_kv_p2p = parse_dp_kv_p2p_arg(&s)?;
        }
    }
    if !is_cli("ssd_cache_dir") {
        if let Some(v) = get_any(&["ssd_cache_dir"]) {
            cli.ssd_cache_dir = Some(as_str_val(v, "ssd_cache_dir")?);
        }
    }
    if !is_cli("ssd_cache_max_gb") {
        if let Some(v) = get_any(&["ssd_cache_max_gb"]) {
            cli.ssd_cache_max_gb = as_u64_val(v, "ssd_cache_max_gb")?;
        }
    }
    if !is_cli("ssd_cache_interval_tokens") {
        if let Some(v) = get_any(&["ssd_cache_interval_tokens"]) {
            cli.ssd_cache_interval_tokens = as_u64_val(v, "ssd_cache_interval_tokens")? as u32;
        }
    }
    if !is_cli("vision_mode") && !is_cli("vision") {
        if let Some(v) = get_any(&["vision_mode"]) {
            let s = as_str_val(v, "vision_mode")?;
            cli.vision_mode = Some(parse_vision_mode_arg(&s)?);
        }
    }
    if !is_cli("max_images_per_prompt") {
        if let Some(v) = get_any(&["max_images_per_prompt"]) {
            cli.max_images_per_prompt = as_u64_val(v, "max_images_per_prompt")? as u32;
        }
    }
    if !is_cli("max_videos_per_prompt") {
        if let Some(v) = get_any(&["max_videos_per_prompt"]) {
            cli.max_videos_per_prompt = as_u64_val(v, "max_videos_per_prompt")? as u32;
        }
    }
    if !is_cli("video_fps") {
        if let Some(v) = get_any(&["video_fps"]) {
            cli.video_fps = as_f32_val(v, "video_fps")?;
        }
    }
    if !is_cli("video_max_frames") {
        if let Some(v) = get_any(&["video_max_frames"]) {
            cli.video_max_frames = as_u64_val(v, "video_max_frames")? as u32;
        }
    }
    if !is_cli("image_embed_cache_mb") {
        if let Some(v) = get_any(&["image_embed_cache_mb"]) {
            cli.image_embed_cache_mb = as_u64_val(v, "image_embed_cache_mb")? as usize;
        }
    }
    if !is_cli("image_decode_concurrency") {
        if let Some(v) = get_any(&["image_decode_concurrency"]) {
            cli.image_decode_concurrency = as_u64_val(v, "image_decode_concurrency")? as usize;
        }
    }
    if !is_cli("pack_cache_mode") {
        if let Some(v) = get_any(&["pack_cache_mode"]) {
            let s = as_str_val(v, "pack_cache_mode")?;
            cli.pack_cache_mode = parse_pack_cache_mode_arg(&s)?;
        }
    }
    if !is_cli("pack_cache_dir") {
        if let Some(v) = get_any(&["pack_cache_dir"]) {
            cli.pack_cache_dir = Some(as_str_val(v, "pack_cache_dir")?);
        }
    }
    if !is_cli("pack_cache_max_gb") {
        if let Some(v) = get_any(&["pack_cache_max_gb"]) {
            cli.pack_cache_max_gb = as_u64_val(v, "pack_cache_max_gb")? as u32;
        }
    }
    if !is_cli("pack_cache_quota_mode") {
        if let Some(v) = get_any(&["pack_cache_quota_mode"]) {
            let s = as_str_val(v, "pack_cache_quota_mode")?;
            cli.pack_cache_quota_mode = Some(parse_pack_cache_quota_mode_arg(&s)?);
        }
    }
    if !is_cli("pack_read_threads") {
        if let Some(v) = get_any(&["pack_read_threads"]) {
            cli.pack_read_threads = Some(as_u64_val(v, "pack_read_threads")? as usize);
        }
    }
    if !is_cli("pack_async_commit") {
        if let Some(v) = get_any(&["pack_async_commit"]) {
            cli.pack_async_commit = Some(as_bool_val(v, "pack_async_commit")?);
        }
    }
    if !is_cli("load_prefetch_budget_gb") {
        if let Some(v) = get_any(&["load_prefetch_budget_gb"]) {
            cli.load_prefetch_budget_gb = as_f32_val(v, "load_prefetch_budget_gb")?;
        }
    }
    if !is_cli("ple_ram_mode") {
        if let Some(v) = get_any(&["ple_ram_mode"]) {
            let s = as_str_val(v, "ple_ram_mode")?;
            cli.ple_ram_mode = parse_ple_ram_mode_arg(&s)?;
        }
    }
    if !is_cli("host_malloc_trim_secs") {
        if let Some(v) = get_any(&["host_malloc_trim_secs"]) {
            cli.host_malloc_trim_secs = as_u64_val(v, "host_malloc_trim_secs")?;
        }
    }
    if let Some(v) = get_any(&["precision_mode"]) {
        let s = as_str_val(v, "precision_mode")?;
        cli.config_json_precision_mode = Some(
            PrecisionMode::parse_str(&s)
                .map_err(|e| format!("--config-json 'precision_mode': {e}"))?,
        );
    }
    if let Some(v) = get_any(&["dense_quant"]) {
        let s = as_str_val(v, "dense_quant")?;
        cli.config_json_dense_quant = Some(
            DenseQuantArg::from_str(&s, true)
                .map_err(|e| format!("--config-json 'dense_quant': {e}"))?
                .into(),
        );
    }
    if let Some(v) = get_any(&["lm_head_quant"]) {
        let s = as_str_val(v, "lm_head_quant")?;
        cli.config_json_lm_head_quant = Some(
            LmHeadQuantArg::from_str(&s, true)
                .map_err(|e| format!("--config-json 'lm_head_quant': {e}"))?
                .into(),
        );
    }
    if let Some(v) = get_any(&["prefill_ar_dtype"]) {
        let s = as_str_val(v, "prefill_ar_dtype")?;
        cli.config_json_prefill_ar_dtype = Some(
            PrefillArDType::parse_str(&s)
                .map_err(|e| format!("--config-json 'prefill_ar_dtype': {e}"))?,
        );
    }
    if let Some(v) = get_any(&["qsa_indexer_dtype"]) {
        let s = as_str_val(v, "qsa_indexer_dtype")?;
        cli.config_json_qsa_indexer_dtype = Some(
            QsaIndexerDType::parse_str(&s)
                .map_err(|e| format!("--config-json 'qsa_indexer_dtype': {e}"))?,
        );
    }
    if let Some(v) = get_any(&["moe_prefill_accum"]) {
        let s = as_str_val(v, "moe_prefill_accum")?;
        cli.config_json_moe_prefill_accum = Some(
            MoePrefillAccumMode::parse_str(&s)
                .map_err(|e| format!("--config-json 'moe_prefill_accum': {e}"))?,
        );
    }
    if !is_cli("int8_sqnr_min_db") {
        if let Some(v) = get_any(&["int8_sqnr_min_db"]) {
            cli.int8_sqnr_min_db = Some(as_f32_val(v, "int8_sqnr_min_db")?);
        }
    }
    if !is_cli("prefill_chunk_12k") {
        if let Some(v) = get_any(&["prefill_chunk_12k", "prefill_chunk_12k_mode", "prefill_chunk_mode"]) {
            let s = as_str_val(v, "prefill_chunk_12k")?;
            let mapped = match s.trim().to_ascii_lowercase().as_str() {
                "12288" | "12k" => "1".to_string(),
                "5120" | "5k" | "locked_2048" => "0".to_string(),
                _ => s,
            };
            cli.prefill_chunk_12k = Some(parse_prefill_chunk_12k_mode(&mapped)?);
        }
    }
    if !is_cli("max_num_batched_tokens") {
        if let Some(v) = get_any(&["max_num_batched_tokens"]) {
            cli.max_num_batched_tokens = Some(as_u64_val(v, "max_num_batched_tokens")? as u32);
        }
    }
    if !is_cli("long_prefill_token_threshold") {
        if let Some(v) = get_any(&["long_prefill_token_threshold"]) {
            cli.long_prefill_token_threshold =
                Some(as_u64_val(v, "long_prefill_token_threshold")? as u32);
        }
    }
    if !is_cli("prefill_ws_mb") {
        if let Some(v) = get_any(&["prefill_ws_mb"]) {
            let s = as_str_val(v, "prefill_ws_mb")?;
            cli.prefill_ws_mb = Some(parse_prefill_ws_mb_arg(&s)?);
        }
    }
    if !is_cli("dual_fp16_cache") {
        if let Some(v) = get_any(&["dual_fp16_cache"]) {
            let s = as_str_val(v, "dual_fp16_cache")?;
            cli.dual_fp16_cache = Some(parse_dual_fp16_cache_arg(&s)?);
        }
    }
    if !is_cli("fp8_half_ring") {
        if let Some(v) = get_any(&["fp8_half_ring"]) {
            let s = as_str_val(v, "fp8_half_ring")?;
            cli.fp8_half_ring = Some(parse_fp8_half_ring_arg(&s)?);
        }
    }
    if !is_cli("disable_cuda_graph") {
        if let Some(v) = get_any(&["disable_cuda_graph"]) {
            cli.disable_cuda_graph = Some(as_bool_val(v, "disable_cuda_graph")?);
        } else if let Some(v) = get_any(&["enable_cuda_graph"]) {
            cli.disable_cuda_graph = Some(!as_bool_val(v, "enable_cuda_graph")?);
        }
    }
    if !is_cli("p2p_dma_mode") {
        if let Some(v) = get_any(&["p2p_dma_mode"]) {
            let s = as_str_val(v, "p2p_dma_mode")?;
            cli.p2p_dma_mode = Some(parse_p2p_dma_mode_arg(&s)?);
        }
    }
    if !is_cli("prefill_ar_route") {
        if let Some(v) = get_any(&["prefill_ar_route"]) {
            let s = as_str_val(v, "prefill_ar_route")?;
            cli.prefill_ar_route = Some(parse_prefill_ar_route_arg(&s)?);
        }
    }
    if !is_cli("prefill_hc_sp") {
        if let Some(v) = get_any(&["prefill_hc_sp"]) {
            let s = as_str_val(v, "prefill_hc_sp")?;
            cli.prefill_hc_sp = Some(parse_prefill_hc_sp_arg(&s)?);
        }
    }
    if !is_cli("request_timeout_secs") {
        if let Some(v) = get_any(&["request_timeout_secs"]) {
            cli.request_timeout_secs = as_u64_val(v, "request_timeout_secs")?;
        }
    }
    if !is_cli("max_body_bytes") {
        if let Some(v) = get_any(&["max_body_bytes"]) {
            cli.max_body_bytes = as_u64_val(v, "max_body_bytes")? as usize;
        }
    }
    if !is_cli("worker_spin_us") {
        if let Some(v) = get_any(&["worker_spin_us"]) {
            cli.worker_spin_us = as_u64_val(v, "worker_spin_us")?;
        }
    }
    if !is_cli("host") {
        if let Some(v) = get_any(&["host"]) {
            cli.host = as_str_val(v, "host")?;
        }
    }
    if !is_cli("port") {
        if let Some(v) = get_any(&["port"]) {
            cli.port = as_u64_val(v, "port")? as u16;
        }
    }
    if !is_cli("api_key") {
        if let Some(v) = get_any(&["api_key"]) {
            cli.api_key = Some(as_str_val(v, "api_key")?);
        }
    }
    if !is_cli("prefill_pingpong") {
        if let Some(v) = get_any(&["prefill_pingpong"]) {
            cli.prefill_pingpong =
                Some(parse_auto_bool_arg(&as_str_val(v, "prefill_pingpong")?)?);
        }
    }
    if !is_cli("skinny_moe_nvfp4") {
        if let Some(v) = get_any(&["skinny_moe_nvfp4"]) {
            cli.skinny_moe_nvfp4 =
                Some(parse_auto_bool_arg(&as_str_val(v, "skinny_moe_nvfp4")?)?);
        }
    }
    if !is_cli("qsa_bq2_min_vis") {
        if let Some(v) = get_any(&["qsa_bq2_min_vis"]) {
            cli.qsa_bq2_min_vis =
                Some(parse_auto_u32_arg(&as_str_val(v, "qsa_bq2_min_vis")?)?);
        }
    }
    if !is_cli("moe_nvfp4_2cta") {
        if let Some(v) = get_any(&["moe_nvfp4_2cta"]) {
            cli.moe_nvfp4_2cta = Some(parse_auto_bool_arg(&as_str_val(v, "moe_nvfp4_2cta")?)?);
        }
    }
    if !is_cli("idle_coalesce_ms") {
        if let Some(v) = get_any(&["idle_coalesce_ms"]) {
            cli.idle_coalesce_ms = Some(as_u64_val(v, "idle_coalesce_ms")?);
        }
    }
    if !is_cli("packed_prefill_wait_ms") {
        if let Some(v) = get_any(&["packed_prefill_wait_ms"]) {
            cli.packed_prefill_wait_ms = Some(as_u64_val(v, "packed_prefill_wait_ms")?);
        }
    }
    if !is_cli("packed_prefill_min_decode") {
        if let Some(v) = get_any(&["packed_prefill_min_decode"]) {
            cli.packed_prefill_min_decode = as_u64_val(v, "packed_prefill_min_decode")? as usize;
        }
    }
    if !is_cli("packed_prefill_max_batch") {
        if let Some(v) = get_any(&["packed_prefill_max_batch"]) {
            cli.packed_prefill_max_batch = as_u64_val(v, "packed_prefill_max_batch")? as usize;
        }
    }
    if !is_cli("packed_prefill_max_tokens") {
        if let Some(v) = get_any(&["packed_prefill_max_tokens"]) {
            cli.packed_prefill_max_tokens = as_u64_val(v, "packed_prefill_max_tokens")? as usize;
        }
    }
    if !is_cli("packed_prefill_min_len") {
        if let Some(v) = get_any(&["packed_prefill_min_len"]) {
            cli.packed_prefill_min_len = as_u64_val(v, "packed_prefill_min_len")? as usize;
        }
    }
    if !is_cli("pool3_max_slots") {
        if let Some(v) = get_any(&["pool3_max_slots"]) {
            cli.pool3_max_slots = Some(as_u64_val(v, "pool3_max_slots")? as u32);
        }
    }
    if !is_cli("pool3_host_spill_slots") {
        if let Some(v) = get_any(&["pool3_host_spill_slots"]) {
            cli.pool3_host_spill_slots = Some(as_u64_val(v, "pool3_host_spill_slots")? as usize);
        }
    }
    if !is_cli("enable_premix_l2") {
        if let Some(v) = get_any(&["enable_premix_l2"]) {
            cli.enable_premix_l2 = Some(as_bool_val(v, "enable_premix_l2")?);
        }
    }
    if !is_cli("l2_state_max_slots") {
        if let Some(v) = get_any(&["l2_state_max_slots"]) {
            cli.l2_state_max_slots = Some(as_u64_val(v, "l2_state_max_slots")? as usize);
        }
    }
    if !is_cli("dp_max_queued_token_imbalance") {
        if let Some(v) = get_any(&["dp_max_queued_token_imbalance"]) {
            cli.dp_max_queued_token_imbalance =
                Some(parse_dp_imbalance_arg(&as_str_val(v, "dp_max_queued_token_imbalance")?)?);
        }
    }
    if !is_cli("cuda_graph_capture_sizes") {
        if let Some(v) = get_any(&["cuda_graph_capture_sizes"]) {
            if let Some(arr) = v.as_array() {
                let csv = arr
                    .iter()
                    .filter_map(|x| x.as_u64().map(|n| n.to_string()))
                    .collect::<Vec<_>>()
                    .join(",");
                if !csv.is_empty() {
                    cli.cuda_graph_capture_sizes = Some(csv);
                }
            } else {
                cli.cuda_graph_capture_sizes =
                    Some(as_str_val(v, "cuda_graph_capture_sizes")?);
            }
        }
    }
    if !is_cli("pix_group_size") {
        if let Some(v) = get_any(&["pix_group_size"]) {
            cli.pix_group_size = Some(as_u64_val(v, "pix_group_size")? as u32);
        }
    }
    if !is_cli("image_allowed_hosts") {
        if let Some(v) = get_any(&["image_allowed_hosts"]) {
            cli.image_allowed_hosts = Some(as_str_val(v, "image_allowed_hosts")?);
        }
    }
    if !is_cli("toolcall_forward_unknown") {
        if let Some(v) = get_any(&["toolcall_forward_unknown"]) {
            cli.toolcall_forward_unknown = Some(as_bool_val(v, "toolcall_forward_unknown")?);
        }
    }
    if !is_cli("toolcall_compat_mode") {
        if let Some(v) = get_any(&["toolcall_compat_mode"]) {
            cli.toolcall_compat_mode = Some(as_bool_val(v, "toolcall_compat_mode")?);
        }
    }
    if !is_cli("pstate_state_path") {
        if let Some(v) = get_any(&["pstate_state_path"]) {
            cli.pstate_state_path = Some(as_str_val(v, "pstate_state_path")?);
        }
    }
    if !is_cli("aot_lib_path") {
        if let Some(v) = get_any(&["aot_lib_path"]) {
            cli.aot_lib_path = Some(as_str_val(v, "aot_lib_path")?);
        }
    }
    if !is_cli("humming_lib_path") {
        if let Some(v) = get_any(&["humming_lib_path"]) {
            cli.humming_lib_path = Some(as_str_val(v, "humming_lib_path")?);
        }
    }
    if !is_cli("moe_top_k") {
        if let Some(v) = get_any(&["moe_top_k"]) {
            cli.moe_top_k = Some(as_u64_val(v, "moe_top_k")? as u32);
        }
    }
    if !is_cli("profile_layers") {
        if let Some(v) = get_any(&["profile_layers"]) {
            cli.profile_layers = as_bool_val(v, "profile_layers")?;
        }
    }
    Ok(())
}

fn apply_config_json_from_cli(
    cli: &mut Cli,
    matches: &clap::ArgMatches,
) -> std::result::Result<(), String> {
    let Some(ref path) = cli.config_json.clone() else {
        return Ok(());
    };
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read --config-json '{}': {e}", path.display()))?;
    apply_config_json_str(cli, matches, &raw)
}

fn build_effective_config_report(
    cli: &Cli,
    debug_overrides: DebugOverrides,
) -> std::result::Result<serde_json::Value, String> {
    let hw = detect_hardware_for_cli(cli);
    let (cfg, auto_det) = build_config_with_context(cli, Some(&hw), debug_overrides)?;
    let eff = cfg
        .effective_tuning
        .clone()
        .ok_or_else(|| "internal error: effective_tuning missing after resolution".to_string())?;
    let kv_capacity_plan =
        match EngineTopologyPlan::from_config_with_gpu_mem(&cfg, hw.per_gpu_vram_bytes) {
            Ok(plan) => serde_json::json!({
                "fits": true,
                "topology_plan": topology_plan_to_json(&plan),
            }),
            Err(err) => serde_json::json!({
                "fits": false,
                "error": err.to_string(),
            }),
        };
    Ok(serde_json::json!({
        "engine_runtime": ENGINE_RUNTIME_NAME,
        "schema_version": TUNING_SCHEMA_VERSION,
        "schema_hash": SCHEMA_HASH,
        "auto_detected_checkpoint": auto_det,
        "hardware_detected": hw,
        "requested": cfg.tuning,
        "resolved": eff,
        "sources": eff.sources_map(),
        "active_debug_overrides": eff.active_debug_overrides,
        "config_fingerprint": eff.config_fingerprint,
        "kv_offload_mode": cli.cpu_kv_offload_gib.mode_str(),
        "kv_offloading_size_gib": cfg.cpu_kv_offload_gib,
        "dp_kv_p2p": cli.dp_kv_p2p.as_str(),
        "pack_cache_quota_mode": cli.pack_cache_quota_mode.map(|m| m.as_str()),
        "kv_capacity_plan": kv_capacity_plan,
        "reproducible_cli_minimal": eff.format_reproducible_cli("sm75-rt", CliEmitMode::Minimal),
        "reproducible_cli_full": eff.format_reproducible_cli("sm75-rt", CliEmitMode::Explicit),
        "reproducible_cli_minimal_args": eff.to_cli_args(CliEmitMode::Minimal),
        "reproducible_cli_full_args": eff.to_cli_args(CliEmitMode::Explicit),
    }))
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

    // Contract C-502: batch-convert all ViT BF16->FP16 layers in parallel via Rayon inside
    // `RealCheckpointInspector::read_tensors_as_f16_parallel` (zero serial layer decode stall!).
    let mut tensor_names: Vec<String> = Vec::with_capacity((geom.depth as usize) * 12 + 24);
    let push_opt = |names: &mut Vec<String>, name: String| {
        if inspector.has_tensor(&name) {
            names.push(name);
        }
    };

    tensor_names.push(keys.patch_embed_proj_weight());
    push_opt(&mut tensor_names, keys.patch_embed_proj_bias());
    tensor_names.push(keys.pos_embed_weight());
    for layer in 0..geom.depth {
        tensor_names.push(keys.block_norm1_weight(layer));
        push_opt(&mut tensor_names, keys.block_norm1_bias(layer));
        tensor_names.push(keys.block_attn_qkv_weight(layer));
        push_opt(&mut tensor_names, keys.block_attn_qkv_bias(layer));
        tensor_names.push(keys.block_attn_proj_weight(layer));
        push_opt(&mut tensor_names, keys.block_attn_proj_bias(layer));
        tensor_names.push(keys.block_norm2_weight(layer));
        push_opt(&mut tensor_names, keys.block_norm2_bias(layer));
        tensor_names.push(keys.block_mlp_fc1_weight(layer));
        push_opt(&mut tensor_names, keys.block_mlp_fc1_bias(layer));
        tensor_names.push(keys.block_mlp_fc2_weight(layer));
        push_opt(&mut tensor_names, keys.block_mlp_fc2_bias(layer));
    }
    tensor_names.push(keys.merger_norm_weight());
    push_opt(&mut tensor_names, keys.merger_norm_bias());
    tensor_names.push(keys.merger_fc1_weight());
    push_opt(&mut tensor_names, keys.merger_fc1_bias());
    tensor_names.push(keys.merger_fc2_weight());
    push_opt(&mut tensor_names, keys.merger_fc2_bias());
    for tap_idx in 0..geom.deepstack_visual_indexes.len() {
        tensor_names.push(keys.deepstack_merger_norm_weight(tap_idx));
        push_opt(&mut tensor_names, keys.deepstack_merger_norm_bias(tap_idx));
        tensor_names.push(keys.deepstack_merger_fc1_weight(tap_idx));
        push_opt(&mut tensor_names, keys.deepstack_merger_fc1_bias(tap_idx));
        tensor_names.push(keys.deepstack_merger_fc2_weight(tap_idx));
        push_opt(&mut tensor_names, keys.deepstack_merger_fc2_bias(tap_idx));
    }

    let decoded = inspector.read_tensors_as_f16_parallel(&tensor_names)?;
    let mut decoded_map: std::collections::HashMap<String, (Vec<u16>, Vec<usize>)> =
        tensor_names.into_iter().zip(decoded).collect();

    fn take_req(
        map: &mut std::collections::HashMap<String, (Vec<u16>, Vec<usize>)>,
        name: String,
    ) -> Sm75Result<Vec<u16>> {
        map.remove(&name)
            .map(|(data, _)| data)
            .ok_or_else(|| Sm75Error::Vision(format!("missing decoded vision tensor '{name}'")))
    }
    fn take_opt(
        map: &mut std::collections::HashMap<String, (Vec<u16>, Vec<usize>)>,
        name: String,
    ) -> Option<Vec<u16>> {
        map.remove(&name).map(|(data, _)| data)
    }

    let patch_embed_weight = take_req(&mut decoded_map, keys.patch_embed_proj_weight())?;
    let patch_embed_bias = take_opt(&mut decoded_map, keys.patch_embed_proj_bias());
    let (pos_table, pos_shape) = decoded_map
        .remove(&keys.pos_embed_weight())
        .ok_or_else(|| Sm75Error::Vision("missing decoded visual pos_embed tensor".to_string()))?;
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
            norm1_weight: take_req(&mut decoded_map, keys.block_norm1_weight(layer))?,
            norm1_bias: take_opt(&mut decoded_map, keys.block_norm1_bias(layer)),
            qkv_weight: take_req(&mut decoded_map, keys.block_attn_qkv_weight(layer))?,
            qkv_bias: take_opt(&mut decoded_map, keys.block_attn_qkv_bias(layer)),
            proj_weight: take_req(&mut decoded_map, keys.block_attn_proj_weight(layer))?,
            proj_bias: take_opt(&mut decoded_map, keys.block_attn_proj_bias(layer)),
            norm2_weight: take_req(&mut decoded_map, keys.block_norm2_weight(layer))?,
            norm2_bias: take_opt(&mut decoded_map, keys.block_norm2_bias(layer)),
            mlp_fc1_weight: take_req(&mut decoded_map, keys.block_mlp_fc1_weight(layer))?,
            mlp_fc1_bias: take_opt(&mut decoded_map, keys.block_mlp_fc1_bias(layer)),
            mlp_fc2_weight: take_req(&mut decoded_map, keys.block_mlp_fc2_weight(layer))?,
            mlp_fc2_bias: take_opt(&mut decoded_map, keys.block_mlp_fc2_bias(layer)),
        });
    }

    let merger = VisionMergerHostWeights {
        use_postshuffle_norm: false,
        norm_weight: take_req(&mut decoded_map, keys.merger_norm_weight())?,
        norm_bias: take_opt(&mut decoded_map, keys.merger_norm_bias()),
        fc1_weight: take_req(&mut decoded_map, keys.merger_fc1_weight())?,
        fc1_bias: take_opt(&mut decoded_map, keys.merger_fc1_bias()),
        fc2_weight: take_req(&mut decoded_map, keys.merger_fc2_weight())?,
        fc2_bias: take_opt(&mut decoded_map, keys.merger_fc2_bias()),
    };

    let mut deepstack_mergers = Vec::with_capacity(geom.deepstack_visual_indexes.len());
    for (tap_idx, &layer_idx) in geom.deepstack_visual_indexes.iter().enumerate() {
        deepstack_mergers.push((
            layer_idx,
            VisionMergerHostWeights {
                use_postshuffle_norm: true,
                norm_weight: take_req(&mut decoded_map, keys.deepstack_merger_norm_weight(tap_idx))?,
                norm_bias: take_opt(&mut decoded_map, keys.deepstack_merger_norm_bias(tap_idx)),
                fc1_weight: take_req(&mut decoded_map, keys.deepstack_merger_fc1_weight(tap_idx))?,
                fc1_bias: take_opt(&mut decoded_map, keys.deepstack_merger_fc1_bias(tap_idx)),
                fc2_weight: take_req(&mut decoded_map, keys.deepstack_merger_fc2_weight(tap_idx))?,
                fc2_bias: take_opt(&mut decoded_map, keys.deepstack_merger_fc2_bias(tap_idx)),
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

/// Resolve the effective `.sm75pack` cache directory for startup stale-temp cleanup.
fn resolve_startup_pack_cache_dir(cfg: &Sm75Config) -> Option<PathBuf> {
    if let Some(dir) = cfg
        .pack_cache_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(PathBuf::from(dir));
    }
    if let Ok(env_dir) = std::env::var("SM75_PACK_CACHE_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    let model_trimmed = cfg.model_path.trim();
    if !model_trimmed.is_empty() {
        return Some(Path::new(model_trimmed).join(".sm75pack_cache"));
    }
    None
}

fn run_startup_pack_temp_cleanup(cfg: &Sm75Config) {
    let Some(pack_dir) = resolve_startup_pack_cache_dir(cfg) else {
        return;
    };
    let report =
        sm75_loader::cache::cleanup_stale_pack_temps(&pack_dir, Duration::from_secs(6 * 3600));
    if report.removed_files > 0 || report.skipped_locked > 0 {
        tracing::info!(
            pack_dir = %pack_dir.display(),
            removed_files = report.removed_files,
            freed_mib = report.freed_bytes / (1024 * 1024),
            freed_bytes = report.freed_bytes,
            skipped_locked = report.skipped_locked,
            "cleaned stale .sm75pack .tmp-* files on startup"
        );
    }
    let lock_sweep = sm75_loader::cache::cleanup_orphan_pack_locks(&pack_dir);
    if lock_sweep.removed_locks > 0 || lock_sweep.skipped_locked > 0 {
        tracing::info!(
            pack_dir = %pack_dir.display(),
            removed_locks = lock_sweep.removed_locks,
            skipped_locked = lock_sweep.skipped_locked,
            remaining_orphan_locks = lock_sweep.remaining_orphan_locks,
            "cleaned orphaned .sm75pack.lock files on startup"
        );
    }
}

/// Probe whether a checkpoint directory (or single `.safetensors` file) carries an `audio_tower`
/// (matches `sm75_loader::real_weights::probe_audio_tower_presence` without requiring a direct
/// `sm75-loader` dependency in `sm75-rt/Cargo.toml`).
fn probe_checkpoint_audio_tower(model_dir: &Path) -> bool {
    const AUDIO_PREFIXES: &[&str] = &[
        "model.audio.",
        "audio_tower.",
        "model.audio_tower.",
        "thinker.audio_tower.",
        "audio_encoder.",
    ];
    let is_audio_key = |name: &str| AUDIO_PREFIXES.iter().any(|p| name.starts_with(p));
    let check_cfg_obj = |obj: &serde_json::Map<String, serde_json::Value>| -> bool {
        obj.get("audio_config")
            .and_then(serde_json::Value::as_object)
            .is_some()
            || obj
                .get("audio_token_id")
                .is_some_and(serde_json::Value::is_number)
            || obj
                .get("has_audio_tower")
                .and_then(serde_json::Value::as_bool)
                == Some(true)
    };
    let safetensors_has_audio = |path: &Path| -> bool {
        use std::io::Read as _;
        let Ok(mut f) = std::fs::File::open(path) else {
            return false;
        };
        let mut len_buf = [0u8; 8];
        if f.read_exact(&mut len_buf).is_err() {
            return false;
        }
        let Ok(hdr_len) = usize::try_from(u64::from_le_bytes(len_buf)) else {
            return false;
        };
        if hdr_len == 0 || hdr_len > 256 * 1024 * 1024 {
            return false;
        }
        let mut hdr = vec![0u8; hdr_len];
        if f.read_exact(&mut hdr).is_err() {
            return false;
        }
        serde_json::from_slice::<serde_json::Value>(&hdr)
            .ok()
            .and_then(|v| v.as_object().cloned())
            .is_some_and(|obj| obj.keys().any(|k| k != "__metadata__" && is_audio_key(k)))
    };

    if !model_dir.exists() {
        return false;
    }
    if model_dir.is_file() {
        return safetensors_has_audio(model_dir);
    }

    let cfg_path = model_dir.join("config.json");
    if cfg_path.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(root) = val.as_object() {
                    if check_cfg_obj(root)
                        || root
                            .get("thinker_config")
                            .and_then(serde_json::Value::as_object)
                            .is_some_and(check_cfg_obj)
                    {
                        return true;
                    }
                }
            }
        }
    }

    let idx_path = model_dir.join("model.safetensors.index.json");
    if idx_path.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&idx_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                if val
                    .get("weight_map")
                    .and_then(serde_json::Value::as_object)
                    .is_some_and(|wmap| wmap.keys().any(|k| is_audio_key(k)))
                {
                    return true;
                }
            }
        }
    }

    let single_path = model_dir.join("model.safetensors");
    single_path.is_file() && safetensors_has_audio(&single_path)
}

fn vision_residency_mode_from_cfg(cfg: &Sm75Config) -> VisionResidencyMode {
    if !cfg.vision_enabled {
        return VisionResidencyMode::Disabled;
    }
    match cfg.vision_mode.trim().to_ascii_lowercase().as_str() {
        "off" | "0" | "false" | "no" | "disabled" => VisionResidencyMode::Disabled,
        "resident" | "eager" => VisionResidencyMode::Resident,
        _ => VisionResidencyMode::Ephemeral,
    }
}

fn muse_vision_mode_from_cfg(cfg: &Sm75Config) -> MuseVisionMode {
    if !cfg.vision_enabled {
        return MuseVisionMode::Disabled;
    }
    match cfg.vision_mode.trim().to_ascii_lowercase().as_str() {
        "off" | "0" | "false" | "no" | "disabled" => MuseVisionMode::Disabled,
        "resident" | "eager" => MuseVisionMode::Resident,
        _ => MuseVisionMode::Ephemeral,
    }
}

#[allow(dead_code)]
fn load_vision_transformer(
    cfg: &Sm75Config,
    runtime: &Arc<CudaRuntime>,
) -> Sm75Result<(
    Option<Qwen3VisionTransformer>,
    PreprocessConfig,
    VideoPreprocessConfig,
    u32,
)> {
    let model_dir = Path::new(&cfg.model_path);
    if cfg.arch == ModelArch::MuseGlimmer15_30B {
        let geom = cfg.geometry();
        let vg = geom
            .vision
            .unwrap_or_else(|| VisionGeometry::muse_glimmer_default(geom.hidden_size));
        let spatial_merge_size = vg.spatial_merge_size.max(1);
        let preprocess_cfg = PreprocessConfig::from_geometry(&vg);
        let video_preprocess_cfg = load_video_preprocess_config(model_dir, &vg);
        tracing::info!(
            arch = "muse_glimmer_1_5_30b",
            idle_vit_vram_gib = 0.0_f64,
            "Muse-Glimmer uses Ephemeral Vision (0 GiB idle VRAM); skipping resident ViT load on GPU 0"
        );
        return Ok((None, preprocess_cfg, video_preprocess_cfg, spatial_merge_size));
    }
    if !cfg.vision_enabled {
        let geom = cfg.geometry();
        let vg = geom
            .vision
            .unwrap_or_else(|| VisionGeometry::qwen_default(geom.hidden_size));
        let spatial_merge_size = vg.spatial_merge_size.max(1);
        let preprocess_cfg = PreprocessConfig::from_geometry(&vg);
        let video_preprocess_cfg = load_video_preprocess_config(model_dir, &vg);
        tracing::info!(
            vision_enabled = false,
            "vision disabled (SM75_VISION=0); skipping Vision ViT weight load"
        );
        return Ok((None, preprocess_cfg, video_preprocess_cfg, spatial_merge_size));
    }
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
    let build_base_vit = |pp_override: Option<PreprocessConfig>,
                          vpp_override: Option<VideoPreprocessConfig>|
     -> Sm75Result<Qwen3VisionTransformer> {
        let mut v = if let Some(ref raw_cfg) = raw_cfg_json {
            Qwen3VisionTransformer::from_config_json(raw_cfg)?
        } else {
            Qwen3VisionTransformer::new(fallback_vg.clone())?
        }
        .with_max_images(cfg.max_images_per_prompt)?;
        if let Some(pp) = pp_override {
            v = v.with_preprocess(pp);
        }
        if let Some(vpp) = vpp_override {
            v = v.with_video_preprocess(vpp);
        }
        Ok(v)
    };
    let mut vit = build_base_vit(None, None)?;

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
    let video_preprocess_cfg = load_video_preprocess_config(model_dir, vit.geometry());
    vit = vit
        .with_preprocess(preprocess_cfg)
        .with_video_preprocess(video_preprocess_cfg);

    let is_real = !cfg.model_path.is_empty() && sm75_models::is_real_safetensors_dir(&cfg.model_path);
    if !is_real {
        return Ok((
            Some(vit),
            preprocess_cfg,
            video_preprocess_cfg,
            spatial_merge_size,
        ));
    }

    let inspector = sm75_models::RealCheckpointInspector::open(model_dir)?;
    let det = inspector.detect_model_arch();
    if !det.has_vision_encoder {
        tracing::info!(
            model_path = %cfg.model_path,
            "checkpoint contains no model.visual.* weights; disabling vision encoder"
        );
        return Ok((None, preprocess_cfg, video_preprocess_cfg, spatial_merge_size));
    }

    let visual_prefix = det.visual_prefix.as_deref().unwrap_or("model.visual");
    let host_weights = Arc::new(load_host_vision_weights(
        &inspector,
        vit.geometry(),
        visual_prefix,
    )?);
    let residency_mode = vision_residency_mode_from_cfg(cfg);
    if !residency_mode.is_enabled() {
        tracing::info!(
            vision_mode = %cfg.vision_mode,
            "vision disabled by config; skipping Vision ViT GPU attachment"
        );
        return Ok((None, preprocess_cfg, video_preprocess_cfg, spatial_merge_size));
    }
    if !runtime.is_mock() {
        let gpu_attempt: Sm75Result<Qwen3VisionTransformer> = (|| {
            runtime.set_device(0)?;
            let aot = sm75_models::try_load_aot_library()?;
            if residency_mode == VisionResidencyMode::Resident {
                let gpu_weights =
                    VisionGpuWeights::upload_from_host(runtime, vit.geometry(), &host_weights)?;
                vit.with_residency_mode(VisionResidencyMode::Resident)
                    .with_gpu_backend(
                        Arc::clone(runtime),
                        Arc::new(aot),
                        gpu_weights,
                        DEFAULT_VIT_ARENA_BYTES,
                    )
            } else {
                vit.with_ephemeral_gpu_backend(
                    Arc::clone(runtime),
                    Arc::new(aot),
                    Arc::clone(&host_weights),
                    DEFAULT_VIT_ARENA_BYTES,
                    0,
                )
            }
        })();
        match gpu_attempt {
            Ok(gpu_vit) => {
                tracing::info!(
                    prefix = visual_prefix,
                    layers = det.vision_block_count,
                    device_id = 0,
                    residency_mode = residency_mode.as_str(),
                    "attached real SM75 GPU Vision ViT weights"
                );
                return Ok((
                    Some(gpu_vit),
                    preprocess_cfg,
                    video_preprocess_cfg,
                    spatial_merge_size,
                ));
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    device_id = 0,
                    residency_mode = residency_mode.as_str(),
                    "GPU Vision ViT initialization failed (OOM/AOT/device); falling back cleanly to exact FP16 host weights"
                );
                vit = build_base_vit(Some(preprocess_cfg), Some(video_preprocess_cfg))?;
            }
        }
    }

    vit = vit.with_host_weights_arc(host_weights)?;
    tracing::info!(
        prefix = visual_prefix,
        layers = det.vision_block_count,
        "attached exact FP16 host Vision ViT weights"
    );
    Ok((
        Some(vit),
        preprocess_cfg,
        video_preprocess_cfg,
        spatial_merge_size,
    ))
}

fn load_host_muse_vision_weights(
    inspector: &sm75_models::RealCheckpointInspector,
    cfg: &MuseVisionConfig,
) -> Sm75Result<MuseVisionHostWeights> {
    let read_f32_vec = |name: &str| -> Sm75Result<Vec<f32>> {
        let (data, _shape) = inspector.read_tensor_as_f32_any(name)?;
        Ok(data)
    };
    let read_bias_opt = |name: &str| -> Sm75Result<Option<Vec<f32>>> {
        if inspector.has_tensor(name) {
            Ok(Some(read_f32_vec(name)?))
        } else {
            Ok(None)
        }
    };
    let read_dense = |name: &str, flatten_tail: bool| -> Sm75Result<MuseDenseWeight> {
        let (dtype_tag, shape, bf16_or_f32) = {
            let (raw, meta) = inspector.read_tensor_bytes(name)?;
            let tag = format!("{:?}", meta.dtype);
            let bytes = if tag == "BF16" || tag == "F32" {
                Some(raw.to_vec())
            } else {
                None
            };
            (tag, meta.shape, bytes)
        };
        let (n, k) = if flatten_tail {
            if shape.is_empty() {
                return Err(Sm75Error::Vision(format!(
                    "Muse vision dense tensor '{name}' is scalar"
                )));
            }
            let tail = shape[1..]
                .iter()
                .copied()
                .fold(1usize, |acc, d| acc.saturating_mul(d));
            (shape[0], tail)
        } else if shape.len() == 2 {
            (shape[0], shape[1])
        } else {
            return Err(Sm75Error::Vision(format!(
                "Muse vision dense tensor '{name}' expected 2D shape, got {shape:?}"
            )));
        };
        let expected_elems = n.checked_mul(k).ok_or_else(|| {
            Sm75Error::Vision(format!("Muse vision dense tensor '{name}' shape overflow"))
        })?;
        match (dtype_tag.as_str(), bf16_or_f32) {
            ("BF16", Some(raw)) => {
                if raw.len() != expected_elems * 2 {
                    return Err(Sm75Error::Vision(format!(
                        "Muse vision BF16 tensor '{name}' byte len {} != {}",
                        raw.len(),
                        expected_elems * 2
                    )));
                }
                let data = raw
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                Ok(MuseDenseWeight::Bf16 { data, n, k })
            }
            ("F32", Some(raw)) => {
                if raw.len() != expected_elems * 4 {
                    return Err(Sm75Error::Vision(format!(
                        "Muse vision F32 tensor '{name}' byte len {} != {}",
                        raw.len(),
                        expected_elems * 4
                    )));
                }
                let data = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Ok(MuseDenseWeight::F32 { data, n, k })
            }
            _ => {
                let (data, _) = inspector.read_tensor_as_f32_any(name)?;
                if data.len() != expected_elems {
                    return Err(Sm75Error::Vision(format!(
                        "Muse vision tensor '{name}' elem len {} != {}",
                        data.len(),
                        expected_elems
                    )));
                }
                Ok(MuseDenseWeight::F32 { data, n, k })
            }
        }
    };
    let read_mxfp8 = |prefix: &str| -> Sm75Result<MuseMxfp8Weight> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.weight_scale_inv");
        let b_name = format!("{prefix}.bias");
        let (w_raw, w_meta) = inspector.read_tensor_bytes(&w_name)?;
        if w_meta.shape.len() != 2 {
            return Err(Sm75Error::Vision(format!(
                "Muse vision MXFP8 tensor '{w_name}' expected 2D shape, got {:?}",
                w_meta.shape
            )));
        }
        let (n, k) = (w_meta.shape[0], w_meta.shape[1]);
        let weight_e4m3 = w_raw.to_vec();
        let (s_raw, _s_meta) = inspector.read_tensor_bytes(&s_name)?;
        let scales_e8m0 = s_raw.to_vec();
        let bias = read_bias_opt(&b_name)?;
        Ok(MuseMxfp8Weight {
            weight_e4m3,
            scales_e8m0,
            bias,
            n,
            k,
        })
    };
    let read_nvfp4 = |prefix: &str| -> Sm75Result<MuseNvfp4Weight> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.weight_scale");
        let s2_name = format!("{prefix}.weight_scale_2");
        let b_name = format!("{prefix}.bias");
        let (w_raw, w_meta) = inspector.read_tensor_bytes(&w_name)?;
        if w_meta.shape.len() != 2 {
            return Err(Sm75Error::Vision(format!(
                "Muse vision NVFP4 tensor '{w_name}' expected 2D shape, got {:?}",
                w_meta.shape
            )));
        }
        let n = w_meta.shape[0];
        let k = w_meta.shape[1].checked_mul(2).ok_or_else(|| {
            Sm75Error::Vision(format!("Muse vision NVFP4 tensor '{w_name}' k overflow"))
        })?;
        let packed = w_raw.to_vec();
        let (s_raw, _s_meta) = inspector.read_tensor_bytes(&s_name)?;
        let scales_e4m3 = s_raw.to_vec();
        let (s2_vals, _) = inspector.read_tensor_as_f32_any(&s2_name)?;
        if s2_vals.len() != 1 {
            return Err(Sm75Error::Vision(format!(
                "Muse vision NVFP4 scale '{s2_name}' expected scalar, got {} element(s)",
                s2_vals.len()
            )));
        }
        let bias = read_bias_opt(&b_name)?;
        Ok(MuseNvfp4Weight {
            packed,
            scales_e4m3,
            weight_scale_2: s2_vals[0],
            bias,
            n,
            k,
        })
    };

    // Prefetch all Muse vision shards in parallel and decode layers concurrently across OS threads.
    let mut prefetch_names: Vec<String> = Vec::with_capacity(cfg.num_layers * 8 + 8);
    prefetch_names.push(MuseVisionWeightKeys::PATCH_EMBED_WEIGHT.to_string());
    for layer_idx in 0..cfg.num_layers {
        let p = MuseVisionWeightKeys::layer_prefix(layer_idx);
        prefetch_names.push(format!("{p}.attn.q_proj.weight"));
        prefetch_names.push(format!("{p}.attn.k_proj.weight"));
        prefetch_names.push(format!("{p}.attn.v_proj.weight"));
        prefetch_names.push(format!("{p}.attn.proj.weight"));
        prefetch_names.push(format!("{p}.mlp.fc1.weight"));
        prefetch_names.push(format!("{p}.mlp.fc2.weight"));
    }
    let _ = inspector.prefetch_shards_for_tensors(&prefetch_names);

    let patch_embed_weight = read_dense(MuseVisionWeightKeys::PATCH_EMBED_WEIGHT, true)?;
    let pos_table = read_f32_vec(MuseVisionWeightKeys::POS_EMBED_TABLE)?;
    let ln_pre_weight = read_f32_vec(MuseVisionWeightKeys::LN_PRE_WEIGHT)?;
    let ln_pre_bias = read_f32_vec(MuseVisionWeightKeys::LN_PRE_BIAS)?;
    let ln_post_weight = read_f32_vec(MuseVisionWeightKeys::LN_POST_WEIGHT)?;
    let ln_post_bias = read_f32_vec(MuseVisionWeightKeys::LN_POST_BIAS)?;

    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 4)
        .min(cfg.num_layers.max(1));
    let chunk_size = cfg.num_layers.div_ceil(num_threads).max(1);
    let layers: Vec<MuseVisionLayerWeights> = std::thread::scope(|s| -> Sm75Result<Vec<_>> {
        let mut handles = Vec::with_capacity(num_threads);
        for t in 0..num_threads {
            let start = t * chunk_size;
            let end = ((t + 1) * chunk_size).min(cfg.num_layers);
            if start >= end {
                continue;
            }
            let rf = &read_f32_vec;
            let rm = &read_mxfp8;
            let rn = &read_nvfp4;
            handles.push(s.spawn(move || -> Sm75Result<Vec<MuseVisionLayerWeights>> {
                let mut part = Vec::with_capacity(end - start);
                for layer_idx in start..end {
                    let p = MuseVisionWeightKeys::layer_prefix(layer_idx);
                    part.push(MuseVisionLayerWeights {
                        norm1_weight: rf(&format!("{p}.norm1.weight"))?,
                        norm1_bias: rf(&format!("{p}.norm1.bias"))?,
                        q_proj: rm(&format!("{p}.attn.q_proj"))?,
                        k_proj: rm(&format!("{p}.attn.k_proj"))?,
                        v_proj: rm(&format!("{p}.attn.v_proj"))?,
                        o_proj: rm(&format!("{p}.attn.proj"))?,
                        norm2_weight: rf(&format!("{p}.norm2.weight"))?,
                        norm2_bias: rf(&format!("{p}.norm2.bias"))?,
                        mlp_fc1: rn(&format!("{p}.mlp.fc1"))?,
                        mlp_fc2: rm(&format!("{p}.mlp.fc2"))?,
                    });
                }
                Ok(part)
            }));
        }
        let mut out = Vec::with_capacity(cfg.num_layers);
        for h in handles {
            let part = h
                .join()
                .map_err(|_| Sm75Error::Vision("Muse vision preload worker panicked".to_string()))??;
            out.extend(part);
        }
        Ok(out)
    })?;

    let adapter_fc1 = read_dense(MuseVisionWeightKeys::ADAPTER_FC1_WEIGHT, false)?;
    let adapter_fc2 = read_dense(MuseVisionWeightKeys::ADAPTER_FC2_WEIGHT, false)?;
    let vision_projection = read_dense(MuseVisionWeightKeys::PROJECTION_WEIGHT, false)?;

    Ok(MuseVisionHostWeights {
        patch_embed_weight,
        pos_table,
        ln_pre_weight,
        ln_pre_bias,
        ln_post_weight,
        ln_post_bias,
        layers,
        adapter_fc1,
        adapter_fc2,
        vision_projection,
    })
}

/// Phase-1 pure-host Vision preload payload (ZERO CUDA calls; runs in background overlapped
/// concurrently with `Sm75Engine::start()` under Contract C-502).
enum PreloadedVisionHost {
    None {
        preprocess_cfg: PreprocessConfig,
        video_preprocess_cfg: VideoPreprocessConfig,
        spatial_merge_size: u32,
    },
    Qwen {
        vit: Qwen3VisionTransformer,
        host_weights: Option<Arc<VisionHostWeights>>,
        visual_prefix: String,
        block_count: usize,
        raw_cfg_json: Option<String>,
        fallback_vg: VisionGeometry,
        preprocess_cfg: PreprocessConfig,
        video_preprocess_cfg: VideoPreprocessConfig,
        spatial_merge_size: u32,
    },
    Muse {
        vit: MuseVisionTransformer,
        mode: MuseVisionMode,
        host_weight_mib: f64,
        preprocess_cfg: PreprocessConfig,
        video_preprocess_cfg: VideoPreprocessConfig,
        spatial_merge_size: u32,
    },
}

fn preload_vision_host_phase1(cfg: &Sm75Config) -> Sm75Result<(PreloadedVisionHost, f64)> {
    let t0 = Instant::now();
    let model_dir = Path::new(&cfg.model_path);
    let geom = cfg.geometry();
    if !cfg.vision_enabled {
        let vg = geom.vision.unwrap_or_else(|| {
            if cfg.arch == ModelArch::MuseGlimmer15_30B {
                VisionGeometry::muse_glimmer_default(geom.hidden_size)
            } else {
                VisionGeometry::qwen_default(geom.hidden_size)
            }
        });
        let sm = vg.spatial_merge_size.max(1);
        let pp = PreprocessConfig::from_geometry(&vg);
        let vpp = load_video_preprocess_config(model_dir, &vg);
        return Ok((
            PreloadedVisionHost::None {
                preprocess_cfg: pp,
                video_preprocess_cfg: vpp,
                spatial_merge_size: sm,
            },
            0.0,
        ));
    }

    if cfg.arch == ModelArch::MuseGlimmer15_30B {
        let vg = geom
            .vision
            .unwrap_or_else(|| VisionGeometry::muse_glimmer_default(geom.hidden_size));
        let preprocess_cfg = PreprocessConfig::from_geometry(&vg);
        let video_preprocess_cfg = load_video_preprocess_config(model_dir, &vg);
        let mut spatial_merge_size = vg.spatial_merge_size.max(1);
        let mode = muse_vision_mode_from_cfg(cfg);
        if !mode.is_enabled() {
            return Ok((
                PreloadedVisionHost::None {
                    preprocess_cfg,
                    video_preprocess_cfg,
                    spatial_merge_size,
                },
                t0.elapsed().as_secs_f64() * 1000.0,
            ));
        }
        let cfg_json_path = model_dir.join("config.json");
        let raw_cfg_json = if cfg_json_path.is_file() {
            let raw = std::fs::read_to_string(&cfg_json_path)?;
            raw.contains("\"vision_config\"").then_some(raw)
        } else {
            None
        };
        let mut vit = if let Some(ref raw_cfg) = raw_cfg_json {
            MuseVisionTransformer::from_config_json(raw_cfg, mode)?
        } else {
            MuseVisionTransformer::muse_glimmer_default(mode)?
        }
        .with_max_images(cfg.max_images_per_prompt)?;
        spatial_merge_size = vit.config().merge_size.max(1) as u32;
        let is_real =
            !cfg.model_path.is_empty() && sm75_models::is_real_safetensors_dir(&cfg.model_path);
        let mut host_weight_mib = 0.0f64;
        if is_real {
            let inspector = sm75_models::RealCheckpointInspector::open(model_dir)?;
            if !inspector.has_tensor(MuseVisionWeightKeys::PATCH_EMBED_WEIGHT) {
                return Ok((
                    PreloadedVisionHost::None {
                        preprocess_cfg,
                        video_preprocess_cfg,
                        spatial_merge_size,
                    },
                    t0.elapsed().as_secs_f64() * 1000.0,
                ));
            }
            let host_weights = load_host_muse_vision_weights(&inspector, vit.config())?;
            host_weight_mib = (host_weights.host_bytes() as f64) / (1024.0 * 1024.0);
            vit = vit.with_host_weights(Arc::new(host_weights))?;
            inspector.advise_dontneed_loaded_shards();
        }
        return Ok((
            PreloadedVisionHost::Muse {
                vit,
                mode,
                host_weight_mib,
                preprocess_cfg,
                video_preprocess_cfg,
                spatial_merge_size,
            },
            t0.elapsed().as_secs_f64() * 1000.0,
        ));
    }

    // Qwen4 / Qwen3.8 Vision ViT pure-host preload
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
    let mut vit = if let Some(ref raw_cfg) = raw_cfg_json {
        Qwen3VisionTransformer::from_config_json(raw_cfg)?
    } else {
        Qwen3VisionTransformer::new(fallback_vg.clone())?
    }
    .with_max_images(cfg.max_images_per_prompt)?;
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
    let video_preprocess_cfg = load_video_preprocess_config(model_dir, vit.geometry());
    vit = vit
        .with_preprocess(preprocess_cfg)
        .with_video_preprocess(video_preprocess_cfg);

    let is_real =
        !cfg.model_path.is_empty() && sm75_models::is_real_safetensors_dir(&cfg.model_path);
    if !is_real {
        return Ok((
            PreloadedVisionHost::Qwen {
                vit,
                host_weights: None,
                visual_prefix: "model.visual".to_string(),
                block_count: 0,
                raw_cfg_json,
                fallback_vg,
                preprocess_cfg,
                video_preprocess_cfg,
                spatial_merge_size,
            },
            t0.elapsed().as_secs_f64() * 1000.0,
        ));
    }

    let inspector = sm75_models::RealCheckpointInspector::open(model_dir)?;
    let det = inspector.detect_model_arch();
    if !det.has_vision_encoder {
        return Ok((
            PreloadedVisionHost::None {
                preprocess_cfg,
                video_preprocess_cfg,
                spatial_merge_size,
            },
            t0.elapsed().as_secs_f64() * 1000.0,
        ));
    }
    let visual_prefix = det
        .visual_prefix
        .as_deref()
        .unwrap_or("model.visual")
        .to_string();
    let host_weights = Arc::new(load_host_vision_weights(
        &inspector,
        vit.geometry(),
        &visual_prefix,
    )?);
    inspector.advise_dontneed_loaded_shards();
    Ok((
        PreloadedVisionHost::Qwen {
            vit,
            host_weights: Some(host_weights),
            visual_prefix,
            block_count: det.vision_block_count,
            raw_cfg_json,
            fallback_vg,
            preprocess_cfg,
            video_preprocess_cfg,
            spatial_merge_size,
        },
        t0.elapsed().as_secs_f64() * 1000.0,
    ))
}

/// Phase-2 GPU attach after `Sm75Engine::start()` completes (reuses overlapped host weights!).
fn finalize_preloaded_vision_phase2(
    preloaded: PreloadedVisionHost,
    cfg: &Sm75Config,
    runtime: &Arc<CudaRuntime>,
    embed_cache: Arc<VisionEmbedCache>,
) -> Sm75Result<(
    Option<QwenVisionHolder>,
    Option<MuseVisionTransformer>,
    PreprocessConfig,
    VideoPreprocessConfig,
    u32,
)> {
    match preloaded {
        PreloadedVisionHost::None {
            preprocess_cfg,
            video_preprocess_cfg,
            spatial_merge_size,
        } => Ok((
            None,
            None,
            preprocess_cfg,
            video_preprocess_cfg,
            spatial_merge_size,
        )),
        PreloadedVisionHost::Muse {
            mut vit,
            mode,
            host_weight_mib,
            preprocess_cfg,
            video_preprocess_cfg,
            spatial_merge_size,
        } => {
            vit = vit.with_embed_cache(embed_cache);
            if !runtime.is_mock() {
                let aot = sm75_models::try_load_aot_library().ok().map(Arc::new);
                vit = vit.with_gpu_runtime(Arc::clone(runtime), aot, 0)?;
            }
            tracing::info!(
                arch = "muse_glimmer_1_5_30b",
                mode = mode.as_str(),
                layers = vit.config().num_layers,
                host_weight_mib,
                resident_gpu_bytes = vit.resident_gpu_bytes(),
                "attached overlapped Muse-Glimmer ViT-G/14 vision encoder (0 GiB idle GPU VRAM)"
            );
            Ok((
                None,
                Some(vit),
                preprocess_cfg,
                video_preprocess_cfg,
                spatial_merge_size,
            ))
        }
        PreloadedVisionHost::Qwen {
            mut vit,
            host_weights,
            visual_prefix,
            block_count,
            raw_cfg_json,
            fallback_vg,
            preprocess_cfg,
            video_preprocess_cfg,
            spatial_merge_size,
        } => {
            if let Some(hw) = host_weights {
                let residency_mode = vision_residency_mode_from_cfg(cfg);
                if !residency_mode.is_enabled() {
                    return Ok((
                        None,
                        None,
                        preprocess_cfg,
                        video_preprocess_cfg,
                        spatial_merge_size,
                    ));
                }
                if !runtime.is_mock() {
                    let gpu_attempt: Sm75Result<Qwen3VisionTransformer> = (|| {
                        runtime.set_device(0)?;
                        let aot = sm75_models::try_load_aot_library()?;
                        if residency_mode == VisionResidencyMode::Resident {
                            let gpu_weights = VisionGpuWeights::upload_from_host(
                                runtime,
                                vit.geometry(),
                                &hw,
                            )?;
                            vit.with_residency_mode(VisionResidencyMode::Resident)
                                .with_gpu_backend(
                                    Arc::clone(runtime),
                                    Arc::new(aot),
                                    gpu_weights,
                                    DEFAULT_VIT_ARENA_BYTES,
                                )
                        } else {
                            vit.with_ephemeral_gpu_backend(
                                Arc::clone(runtime),
                                Arc::new(aot),
                                Arc::clone(&hw),
                                DEFAULT_VIT_ARENA_BYTES,
                                0,
                            )
                        }
                    })();
                    match gpu_attempt {
                        Ok(gpu_vit) => {
                            tracing::info!(
                                prefix = %visual_prefix,
                                layers = block_count,
                                device_id = 0,
                                residency_mode = residency_mode.as_str(),
                                "attached overlapped SM75 GPU Vision ViT weights"
                            );
                            let holder =
                                QwenVisionHolder::from_encoder(Arc::new(gpu_vit), embed_cache);
                            return Ok((
                                Some(holder),
                                None,
                                preprocess_cfg,
                                video_preprocess_cfg,
                                spatial_merge_size,
                            ));
                        }
                        Err(err) => {
                            tracing::warn!(
                                error = %err,
                                device_id = 0,
                                residency_mode = residency_mode.as_str(),
                                "GPU Vision ViT initialization failed; falling back to exact FP16 host weights"
                            );
                            vit = if let Some(ref raw_cfg) = raw_cfg_json {
                                Qwen3VisionTransformer::from_config_json(raw_cfg)?
                            } else {
                                Qwen3VisionTransformer::new(fallback_vg)?
                            }
                            .with_max_images(cfg.max_images_per_prompt)?
                            .with_preprocess(preprocess_cfg)
                            .with_video_preprocess(video_preprocess_cfg);
                        }
                    }
                }
                vit = vit.with_host_weights_arc(hw)?;
                tracing::info!(
                    prefix = %visual_prefix,
                    layers = block_count,
                    "attached exact FP16 host Vision ViT weights"
                );
            }
            let holder = QwenVisionHolder::from_encoder(Arc::new(vit), embed_cache);
            Ok((
                Some(holder),
                None,
                preprocess_cfg,
                video_preprocess_cfg,
                spatial_merge_size,
            ))
        }
    }
}

/// Consolidate startup timings from `engine.metrics()`, `sm75_models::last_startup_model_timings()`,
/// `vision_load_ms`, and `total_load_ms`, record into `EngineMetrics`, and emit `SM75_STAGE` `ready`.
fn finalize_and_emit_startup_timings(
    engine: &Sm75Engine,
    vision_load_ms: f64,
    total_load_ms: f64,
) -> StartupTimingSnapshot {
    let mut snap = engine.metrics().startup_timings().unwrap_or_default();
    let (ple_ram_ms, model_timing_opt) = sm75_models::last_startup_model_timings();
    if snap.ple_ram_ms == 0.0 {
        snap.ple_ram_ms = ple_ram_ms;
    }
    if let Some(mt) = model_timing_opt {
        if snap.load_source.is_empty() {
            snap.load_source = mt.load_source;
        }
        if snap.pack_or_io_ms == 0.0 {
            snap.pack_or_io_ms = mt.pack_or_io_ms;
        }
        if snap.h2d_quant_ms == 0.0 {
            snap.h2d_quant_ms = mt.h2d_quant_ms;
        }
        if snap.kv_alloc_ms == 0.0 {
            snap.kv_alloc_ms = mt.kv_alloc_ms;
        }
    }
    if snap.load_source.is_empty() {
        snap.load_source = "safetensors".to_string();
    }
    snap.vision_load_ms = vision_load_ms;
    snap.total_load_ms = total_load_ms;
    engine.metrics().set_startup_timings(snap.clone());
    emit_startup_stage(
        "ready",
        "ready",
        Some(&snap.load_source),
        Some(snap.total_load_ms),
        Some(&snap),
    );
    snap
}

#[allow(dead_code)]
fn load_muse_vision_transformer(
    cfg: &Sm75Config,
    runtime: &Arc<CudaRuntime>,
    embed_cache: Arc<VisionEmbedCache>,
) -> Sm75Result<(Option<MuseVisionTransformer>, PreprocessConfig, u32)> {
    let geom = cfg.geometry();
    let vg = geom
        .vision
        .unwrap_or_else(|| VisionGeometry::muse_glimmer_default(geom.hidden_size));
    let preprocess_cfg = PreprocessConfig::from_geometry(&vg);
    let mut spatial_merge_size = vg.spatial_merge_size.max(1);

    let mode = muse_vision_mode_from_cfg(cfg);
    if !mode.is_enabled() {
        tracing::info!(
            arch = "muse_glimmer_1_5_30b",
            vision_enabled = false,
            idle_vit_vram_gib = 0.0_f64,
            "Muse-Glimmer vision disabled (SM75_VISION=0); 0 GiB GPU VRAM used"
        );
        return Ok((None, preprocess_cfg, spatial_merge_size));
    }

    let model_dir = Path::new(&cfg.model_path);
    let cfg_json_path = model_dir.join("config.json");
    let raw_cfg_json = if cfg_json_path.is_file() {
        let raw = std::fs::read_to_string(&cfg_json_path)?;
        raw.contains("\"vision_config\"").then_some(raw)
    } else {
        None
    };
    let mut vit = if let Some(ref raw_cfg) = raw_cfg_json {
        MuseVisionTransformer::from_config_json(raw_cfg, mode)?
    } else {
        MuseVisionTransformer::muse_glimmer_default(mode)?
    }
    .with_max_images(cfg.max_images_per_prompt)?
    .with_embed_cache(embed_cache);
    spatial_merge_size = vit.config().merge_size.max(1) as u32;

    let is_real = !cfg.model_path.is_empty() && sm75_models::is_real_safetensors_dir(&cfg.model_path);
    if !is_real {
        return Ok((Some(vit), preprocess_cfg, spatial_merge_size));
    }

    let inspector = sm75_models::RealCheckpointInspector::open(model_dir)?;
    if !inspector.has_tensor(MuseVisionWeightKeys::PATCH_EMBED_WEIGHT) {
        tracing::info!(
            model_path = %cfg.model_path,
            "checkpoint contains no model.vision_tower.* weights; disabling Muse vision encoder"
        );
        return Ok((None, preprocess_cfg, spatial_merge_size));
    }

    let host_weights = load_host_muse_vision_weights(&inspector, vit.config())?;
    let host_weight_mib = (host_weights.host_bytes() as f64) / (1024.0 * 1024.0);
    vit = vit.with_host_weights(Arc::new(host_weights))?;
    if !runtime.is_mock() {
        let aot = sm75_models::try_load_aot_library().ok().map(Arc::new);
        vit = vit.with_gpu_runtime(Arc::clone(runtime), aot, 0)?;
    }

    tracing::info!(
        arch = "muse_glimmer_1_5_30b",
        mode = mode.as_str(),
        layers = vit.config().num_layers,
        host_weight_mib,
        resident_gpu_bytes = vit.resident_gpu_bytes(),
        "loaded Muse-Glimmer ViT-G/14 vision encoder (Ephemeral mode holds 0 GiB idle GPU VRAM)"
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

/// Topology-independent baseline NCCL socket/runtime transport guards (NEVER forces
/// `NCCL_P2P_LEVEL=SYS` or `NCCL_IGNORE_CPU_AFFINITY=1`; those are derived dynamically
/// from `HostTopology::recommended_nccl_env()`).
const BASELINE_NCCL_ENV: &[(&str, &str)] = &[
    ("NCCL_P2P_DISABLE", "0"),
    ("NCCL_IB_DISABLE", "1"),
    ("NCCL_NET", "Socket"),
    ("NCCL_SOCKET_IFNAME", "lo"),
    ("NCCL_GIN_ENABLE", "0"),
    ("NCCL_CUMEM_ENABLE", "0"),
];

fn apply_dynamic_nccl_env_with<G, S>(
    topology: &HostTopology,
    mut is_set: G,
    mut set: S,
) -> Vec<(String, String)>
where
    G: FnMut(&str) -> bool,
    S: FnMut(&str, &str),
{
    let rec = topology.recommended_nccl_env();
    let mut applied = Vec::new();
    for (key, value) in rec.env_vars {
        if !is_set(&key) {
            set(&key, &value);
            applied.push((key, value));
        }
    }
    if !rec.shm_disable && !is_set("NCCL_SHM_DISABLE") {
        set("NCCL_SHM_DISABLE", "0");
        applied.push(("NCCL_SHM_DISABLE".to_string(), "0".to_string()));
    }
    for &(key, value) in BASELINE_NCCL_ENV {
        if !is_set(key) {
            set(key, value);
            applied.push((key.to_string(), value.to_string()));
        }
    }
    applied
}

/// Apply topology-aware NCCL env defaults for any variable not already set by the user.
///
/// Must be called strictly single-threaded BEFORE spawning the Tokio runtime or initializing
/// CUDA/NCCL so `std::env::set_var` never races with worker threads.
fn set_dynamic_nccl_env(topology: &HostTopology) -> Vec<(String, String)> {
    let applied = apply_dynamic_nccl_env_with(
        topology,
        |k| std::env::var_os(k).is_some(),
        |k, v| std::env::set_var(k, v),
    );
    if !applied.is_empty() {
        tracing::debug!(
            defaults = ?applied,
            dual_socket = topology.is_dual_socket(),
            "applied dynamic topology-aware NCCL environment variables"
        );
    }
    applied
}

async fn run_bench_real_model(
    mut cli: Cli,
    model_dir: PathBuf,
    applied_nccl_defaults: &[(String, String)],
    startup_debug_overrides: DebugOverrides,
) -> ExitCode {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(filter)
        .init();
    if !applied_nccl_defaults.is_empty() {
        tracing::debug!(
            defaults = ?applied_nccl_defaults,
            "applied dynamic topology-aware NCCL environment variables"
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
    if cli.max_num_seqs.unwrap_or(4) < max_conc {
        cli.max_num_seqs = Some(max_conc);
    }

    let (cfg, auto_det) = match build_config_with_context(&cli, None, startup_debug_overrides) {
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

    if cli.dp_kv_p2p != DpKvP2pMode::Auto || std::env::var_os("SM75_DP_KV_P2P").is_none() {
        std::env::set_var("SM75_DP_KV_P2P", cli.dp_kv_p2p.as_str());
    }
    run_startup_pack_temp_cleanup(&cfg);
    let load_start = Instant::now();
    sm75_models::reset_startup_model_timings();
    let engine = match Sm75Engine::start(cfg.clone(), runtime) {
        Ok(e) => Arc::new(e),
        Err(err) => {
            eprintln!("sm75-rt --bench-real-model failed to boot Sm75Engine: {err}");
            return ExitCode::FAILURE;
        }
    };
    let load_secs = load_start.elapsed().as_secs_f64();
    let _ = sm75_models::host_malloc_trim();
    let _startup_snap = finalize_and_emit_startup_timings(&engine, 0.0, load_secs * 1000.0);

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
        ModelArch::MuseGlimmer15_30B => {
            MuseGlimmerChatTemplate::default().encode(&tokenizer, &chat_msgs, &chat_opts)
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

    let mut report = serde_json::json!({
        "status": if gen_ok { "passed" } else { "failed" },
        "engine_runtime": ENGINE_RUNTIME_NAME,
        "model_dir": resolved_model_dir.display().to_string(),
        "served_model_name": cfg.served_model_name,
        "config_fingerprint": cfg.effective_tuning.as_ref().map(|e| e.config_fingerprint.as_str()),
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
        "precision_mode": cfg.precision_mode.as_str(),
        "dense_quant": cfg.dense_quant.as_str(),
        "lm_head_quant": cfg.lm_head_quant.as_str(),
        "prefill_ar_dtype": cfg.prefill_ar_dtype.as_str(),
        "qsa_indexer_dtype": cfg.qsa_indexer_dtype.as_str(),
        "moe_prefill_accum": cfg.effective_moe_prefill_accum().as_str(),
        "int8_sqnr_min_db": cfg.int8_sqnr_min_db,
        "kv_cache_dtype": format!("{:?}", cfg.kv_dtype),
        "muse_radix_slots": cfg.muse_radix_slots,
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
    if cli.manifest {
        if let Some(obj) = report.as_object_mut() {
            obj.insert(
                "reproducibility_manifest".to_string(),
                build_reproducibility_manifest(&cfg, cfg.effective_tuning.as_ref(), None),
            );
        }
    }

    // Let deferred post-ready `.sm75pack` commits finish while GPU weight buffers are still live,
    // then tear down the engine cleanly (which cancels & joins any straggler before dropping VRAM).
    let _ = sm75_loader::model_pack::wait_pending_pack_commits(Duration::from_secs(30));
    let drained = engine.shutdown_drain();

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

    if !drained {
        eprintln!("sm75-rt --bench-real-model: shutdown_drain did not complete cleanly");
        return ExitCode::FAILURE;
    }
    if gen_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn main() -> ExitCode {
    // Capture consolidated typed debug & tuning overrides strictly BEFORE applying any NCCL
    // defaults or spawning Tokio worker threads (zero CLI->env write-back shadowing!).
    let startup_debug_overrides = DebugOverrides::from_env();

    let matches = Cli::command().get_matches();
    let mut cli = match Cli::from_arg_matches(&matches) {
        Ok(c) => c,
        Err(err) => {
            err.print().ok();
            return ExitCode::from(2);
        }
    };
    apply_precision_arg_sources(&mut cli, &matches);

    if cli.print_schema {
        let schema = canonical_param_schema_json();
        match serde_json::to_string_pretty(&schema) {
            Ok(json) => {
                println!("{json}");
                return ExitCode::SUCCESS;
            }
            Err(err) => {
                eprintln!("failed to serialize parameter schema: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    if let Err(err) = apply_config_json_from_cli(&mut cli, &matches) {
        eprintln!("sm75-rt --config-json error: {err}");
        return ExitCode::from(2);
    }

    if cli.print_effective_config {
        match build_effective_config_report(&cli, startup_debug_overrides) {
            Ok(report) => match serde_json::to_string_pretty(&report) {
                Ok(json) => {
                    println!("{json}");
                    return ExitCode::SUCCESS;
                }
                Err(err) => {
                    eprintln!("failed to serialize effective config report: {err}");
                    return ExitCode::FAILURE;
                }
            },
            Err(err) => {
                eprintln!("sm75-rt --print-effective-config error: {err}");
                return ExitCode::from(2);
            }
        }
    }

    let is_readonly_tool = matches!(
        cli.command,
        Some(
            Command::Doctor(_)
                | Command::Plan(_)
                | Command::AuditPtx(_)
                | Command::PcieThroughput(_)
        )
    ) || cli.check_config;

    let applied_nccl_defaults = if !is_readonly_tool {
        // Only CUDA_VISIBLE_DEVICES is forwarded to libcuda before runtime init (never SM75_*).
        if let Some(ref devs) = cli.cuda_visible_devices {
            let trimmed = devs.trim();
            if !trimmed.is_empty() && std::env::var("CUDA_VISIBLE_DEVICES").ok().as_deref() != Some(trimmed) {
                std::env::set_var("CUDA_VISIBLE_DEVICES", trimmed);
            }
        }
        let startup_topology = HostTopology::detect_host_only(cli.cuda_visible_devices.as_deref());
        set_dynamic_nccl_env(&startup_topology)
    } else {
        Vec::new()
    };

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
    rt.block_on(async_main(cli, applied_nccl_defaults, startup_debug_overrides))
}

async fn async_main(
    cli: Cli,
    applied_nccl_defaults: Vec<(String, String)>,
    startup_debug_overrides: DebugOverrides,
) -> ExitCode {

    match cli.command {
        Some(Command::Doctor(ref args)) => {
            let mut d = args.clone();
            if d.pack_cache_dir.is_none() {
                d.pack_cache_dir = cli
                    .pack_cache_dir
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from);
            }
            return doctor::run_doctor(&d);
        }
        Some(Command::AuditPtx(ref args)) => {
            return audit_ptx::run_audit_ptx(args);
        }
        Some(Command::PcieThroughput(ref args)) => {
            return run_pcie_throughput(args);
        }
        Some(Command::Plan(ref args)) => {
            let (cfg, _) =
                match build_config_with_context(&cli, None, startup_debug_overrides.clone()) {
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
        return run_bench_real_model(
            cli,
            model_dir,
            &applied_nccl_defaults,
            startup_debug_overrides,
        )
        .await;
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

    let (cfg, auto_det) =
        match build_config_with_context(&cli, None, startup_debug_overrides.clone()) {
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
            "config_fingerprint": cfg.effective_tuning.as_ref().map(|e| e.config_fingerprint.as_str()),
            "active_debug_overrides": &startup_debug_overrides.entries,
            "debug_overrides_fingerprint": &startup_debug_overrides.fingerprint,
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
    if !startup_debug_overrides.entries.is_empty() {
        let summary: Vec<String> = startup_debug_overrides
            .entries
            .iter()
            .map(|ov| format!("{}={}", ov.env_var, ov.value))
            .collect();
        tracing::warn!(
            count = startup_debug_overrides.entries.len(),
            overrides = ?summary,
            "active internal/debug SM75_* environment overrides detected (recorded in active_debug_overrides)"
        );
    }
    if !applied_nccl_defaults.is_empty() {
        tracing::debug!(
            defaults = ?applied_nccl_defaults,
            "applied dynamic topology-aware NCCL environment variables"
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
        precision_mode = cfg.precision_mode.as_str(),
        dense_quant = cfg.dense_quant.as_str(),
        lm_head_quant = cfg.lm_head_quant.as_str(),
        prefill_ar_dtype = cfg.prefill_ar_dtype.as_str(),
        qsa_indexer_dtype = cfg.qsa_indexer_dtype.as_str(),
        moe_prefill_accum = cfg.effective_moe_prefill_accum().as_str(),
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

    let has_audio_tower =
        !cfg.model_path.is_empty() && probe_checkpoint_audio_tower(Path::new(&cfg.model_path));
    let mut engine_for_shutdown: Option<Arc<Sm75Engine>> = None;
    let executor: Arc<dyn RequestExecutor> = if cli.mock_engine {
        emit_startup_capacity_lines(&kv_stats);
        Arc::new(
            EchoMockExecutor::new(cfg.clone(), Arc::clone(&tokenizer))
                .with_parser_kind(resolve_parser_kind(cli.parser, cfg.arch))
                .with_audio_tower(has_audio_tower),
        )
    } else {
        let allow_synthetic = startup_debug_overrides.allow_synthetic_gpu;
        if !allow_synthetic && !sm75_models::is_supported_real_model(cfg.arch, cfg.quant) {
            tracing::error!(
                arch = ?cfg.arch,
                quant = ?cfg.quant,
                "sm75-rt real-weight GPU serving supports Qwen4-(NVFP4/FP8), Qwen3.8-27B-(FP8/NVFP4), and Muse-Glimmer-1.5-30B-NVFP4"
            );
            return ExitCode::FAILURE;
        }
        if cli.dp_kv_p2p != DpKvP2pMode::Auto || std::env::var_os("SM75_DP_KV_P2P").is_none() {
            std::env::set_var("SM75_DP_KV_P2P", cli.dp_kv_p2p.as_str());
        }
        run_startup_pack_temp_cleanup(&cfg);
        let t_boot_start = Instant::now();
        sm75_models::reset_startup_model_timings();

        // Contract C-502: Overlap pure-host Vision ViT preload (with Rayon parallel BF16->FP16)
        // in a background OS thread concurrently with `Sm75Engine::start()`!
        let vision_preload_handle = if cfg.vision_enabled {
            let cfg_vis = cfg.clone();
            Some(
                std::thread::Builder::new()
                    .name("sm75-vision-preload".to_string())
                    .spawn(move || preload_vision_host_phase1(&cfg_vis))
                    .map_err(|e| format!("failed to spawn vision preload thread: {e}")),
            )
        } else {
            None
        };

        let num_gpus = cfg.topology.world_size().max(1);
        let runtime = CudaRuntime::try_real_or_mock(num_gpus as usize);
        let engine = match Sm75Engine::start(cfg.clone(), Arc::clone(&runtime)) {
            Ok(e) => Arc::new(e),
            Err(err) => {
                if let Some(Ok(h)) = vision_preload_handle {
                    let _ = h.join();
                }
                tracing::error!(error = %err, "failed to initialize Sm75Engine");
                return ExitCode::FAILURE;
            }
        };
        if !allow_synthetic && !engine.uses_real_weights() {
            if let Some(Ok(h)) = vision_preload_handle {
                let _ = h.join();
            }
            tracing::error!(
                model_path = %cfg.model_path,
                "sm75-rt did not attach real GPU weights"
            );
            let _ = engine.shutdown_drain();
            return ExitCode::FAILURE;
        }
        let live_kv_stats = engine.kv_stats();
        emit_startup_capacity_lines(&live_kv_stats);
        let model_dir = Path::new(&cfg.model_path);
        emit_startup_stage("stage_start", "vision_load", None, None, None);
        let t_vision_attach = Instant::now();
        let (vision, muse_vision, preprocess_cfg, video_preprocess_cfg, spatial_merge_size) =
            if !cfg.vision_enabled {
                let geom = cfg.geometry();
                let vg = geom.vision.unwrap_or_else(|| {
                    if cfg.arch == ModelArch::MuseGlimmer15_30B {
                        VisionGeometry::muse_glimmer_default(geom.hidden_size)
                    } else {
                        VisionGeometry::qwen_default(geom.hidden_size)
                    }
                });
                let sm = vg.spatial_merge_size.max(1);
                let pp = PreprocessConfig::from_geometry(&vg);
                let vpp = load_video_preprocess_config(model_dir, &vg);
                if cfg.arch == ModelArch::MuseGlimmer15_30B {
                    tracing::info!(
                        vision_enabled = false,
                        estimated_vram_saved_gib = 0.0_f64,
                        "vision disabled (SM75_VISION=0 / --vision off): Muse-Glimmer Ephemeral Vision already holds 0 GiB idle VRAM"
                    );
                } else {
                    tracing::info!(
                        vision_enabled = false,
                        estimated_vram_saved_gib = 0.96_f64,
                        "vision disabled (SM75_VISION=0 / --vision off): skipping 27L Vision ViT load on GPU 0 (reclaiming ~0.96 GiB VRAM and 1-3s startup)"
                    );
                }
                (None, None, pp, vpp, sm)
            } else {
                let preloaded_res = match vision_preload_handle {
                    Some(Ok(handle)) => match handle.join() {
                        Ok(res) => res,
                        Err(_) => Err(Sm75Error::Vision(
                            "background vision preload thread panicked".to_string(),
                        )),
                    },
                    Some(Err(spawn_err)) => {
                        tracing::warn!(error = %spawn_err, "vision preload thread spawn failed; running inline");
                        preload_vision_host_phase1(&cfg)
                    }
                    None => preload_vision_host_phase1(&cfg),
                };
                match preloaded_res.and_then(|(preloaded, host_preload_ms)| {
                    tracing::info!(
                        host_preload_ms = format_args!("{:.1}", host_preload_ms),
                        "background Vision ViT host preload completed"
                    );
                    finalize_preloaded_vision_phase2(
                        preloaded,
                        &cfg,
                        &runtime,
                        engine.vision_embed_cache(),
                    )
                }) {
                    Ok(tuple) => tuple,
                    Err(err) => {
                        tracing::error!(
                            model_path = %cfg.model_path,
                            error = %err,
                            "failed to load Vision ViT weights; refusing to degrade to synthetic mock"
                        );
                        let _ = engine.shutdown_drain();
                        return ExitCode::FAILURE;
                    }
                }
            };
        let vision_load_ms = t_vision_attach.elapsed().as_secs_f64() * 1000.0;
        let _ = sm75_models::host_malloc_trim();

        let (_, model_timing_opt) = sm75_models::last_startup_model_timings();
        let stage_load_source = model_timing_opt
            .as_ref()
            .map(|m| m.load_source.as_str())
            .unwrap_or("safetensors");
        emit_startup_stage(
            "stage_done",
            "vision_load",
            Some(stage_load_source),
            Some(vision_load_ms),
            None,
        );
        let total_load_ms = t_boot_start.elapsed().as_secs_f64() * 1000.0;
        let _startup_snap =
            finalize_and_emit_startup_timings(&engine, vision_load_ms, total_load_ms);

        tracing::info!(
            has_audio_tower,
            max_images_per_prompt = cfg.max_images_per_prompt,
            max_videos_per_prompt = cfg.max_videos_per_prompt,
            video_fps = cfg.video_fps,
            video_max_frames = cfg.video_max_frames,
            vision_load_ms = format_args!("{:.1}", vision_load_ms),
            total_load_ms = format_args!("{:.1}", total_load_ms),
            "multimodal capability summary initialized"
        );
        engine_for_shutdown = Some(Arc::clone(&engine));
        Arc::new(EngineServerAdapter {
            engine,
            vision,
            muse_vision,
            vision_enabled: cfg.vision_enabled,
            has_audio_tower,
            tokenizer: Arc::clone(&tokenizer),
            preprocess_cfg,
            video_preprocess_cfg,
            spatial_merge_size,
            parser_kind: resolve_parser_kind(cli.parser, cfg.arch),
        })
    };
    let state = Arc::new(ServerState::new(executor, tokenizer));

    let ip: IpAddr = match cfg.host.parse() {
        Ok(addr) => addr,
        Err(e) => {
            tracing::error!(host = %cfg.host, error = %e, "invalid --host address");
            if let Some(ref eng) = engine_for_shutdown {
                let _ = eng.shutdown_drain();
            }
            return ExitCode::from(2);
        }
    };
    let bind_addr = SocketAddr::new(ip, cfg.port);

    // Contract C-502: Optional periodic glibc `malloc_trim(0)` background pacer.
    let mut trim_task = if cfg.host_malloc_trim_secs > 0 {
        let interval_secs = cfg.host_malloc_trim_secs;
        Some(tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(interval_secs));
            ticker.tick().await; // skip immediate first tick (already trimmed post-load)
            loop {
                ticker.tick().await;
                let _ = tokio::task::spawn_blocking(sm75_models::host_malloc_trim).await;
            }
        }))
    } else {
        None
    };

    let serve_res = serve_with_shutdown_hook(state, bind_addr, || {
        sm75_loader::model_pack::request_cancel_pending_pack_commits();
    })
    .await;
    if let Some(handle) = trim_task.take() {
        handle.abort();
    }
    let mut shutdown_clean = true;
    if let Some(ref eng) = engine_for_shutdown {
        // `sm75_server::serve` exits cleanly on SIGINT/SIGTERM after draining HTTP connections.
        // Immediately abort any in-flight post-ready `.sm75pack` commit (unlinking its `.tmp-*`
        // file within ~200 ms) BEFORE tearing down GPU workers and draining V5 SSD prefix writes
        // so graceful stop never blocks up to 30 s waiting on NVMe packing.
        sm75_loader::model_pack::request_cancel_pending_pack_commits();
        let pack_commits_done =
            sm75_loader::model_pack::wait_pending_pack_commits(Duration::from_secs(2));
        let drained = eng.shutdown_drain();
        tracing::info!(
            drained,
            pack_commits_done,
            drain_timeout_ms = cfg.ssd_cache.ssd_cache_drain_timeout_ms,
            "sm75-rt graceful shutdown_drain completed"
        );
        if !drained {
            tracing::error!("sm75-rt graceful shutdown_drain timed out or failed");
            shutdown_clean = false;
        }
    }
    if let Err(e) = serve_res {
        tracing::error!(error = %e, "sm75-rt server exited with error");
        return ExitCode::FAILURE;
    }
    if !shutdown_clean {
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
            "--gpus",
            "8",
            "--switch-full-mesh",
            "true",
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
        assert_eq!(cli.tp, TpArg::Fixed(4));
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
    fn dynamic_nccl_env_applies_topology_safe_defaults_and_preserves_overrides() {
        let store = std::cell::RefCell::new(std::collections::HashMap::<String, String>::new());
        store
            .borrow_mut()
            .insert("NCCL_P2P_LEVEL".to_string(), "NVL".to_string());
        store
            .borrow_mut()
            .insert("NCCL_BUFFSIZE".to_string(), "16777216".to_string());

        let dual_topo = HostTopology::synthetic(8, 16.0, 56, false, false, 128.0, 2);
        let applied = apply_dynamic_nccl_env_with(
            &dual_topo,
            |k| store.borrow().contains_key(k),
            |k, v| {
                store.borrow_mut().insert(k.to_string(), v.to_string());
            },
        );

        let store = store.into_inner();
        assert!(!applied.is_empty());
        assert_eq!(store.get("NCCL_P2P_LEVEL").map(String::as_str), Some("NVL"));
        assert_eq!(store.get("NCCL_BUFFSIZE").map(String::as_str), Some("16777216"));
        assert_eq!(store.get("NCCL_P2P_DISABLE").map(String::as_str), Some("0"));
        assert_eq!(store.get("NCCL_IB_DISABLE").map(String::as_str), Some("1"));
        assert_eq!(store.get("NCCL_NET").map(String::as_str), Some("Socket"));
        assert_eq!(store.get("NCCL_SOCKET_IFNAME").map(String::as_str), Some("lo"));
        assert_eq!(store.get("NCCL_GIN_ENABLE").map(String::as_str), Some("0"));
        assert_eq!(store.get("NCCL_SHM_DISABLE").map(String::as_str), Some("0"));
        assert_eq!(store.get("NCCL_CUMEM_ENABLE").map(String::as_str), Some("0"));
        // Dynamic topology-aware policy MUST NEVER force NCCL_IGNORE_CPU_AFFINITY=1 or NCCL_P2P_LEVEL=SYS.
        assert_eq!(
            store.get("NCCL_IGNORE_CPU_AFFINITY").map(String::as_str),
            Some("0")
        );
        assert_eq!(store.get("NCCL_ALGO"), None);

        // Fresh dual-socket environment receives safe PIX/PXB (never SYS) and IGNORE_CPU_AFFINITY=0.
        let fresh = std::cell::RefCell::new(std::collections::HashMap::<String, String>::new());
        let _ = apply_dynamic_nccl_env_with(
            &dual_topo,
            |k| fresh.borrow().contains_key(k),
            |k, v| {
                fresh.borrow_mut().insert(k.to_string(), v.to_string());
            },
        );
        let fresh = fresh.into_inner();
        assert_ne!(fresh.get("NCCL_P2P_LEVEL").map(String::as_str), Some("SYS"));
        assert_eq!(
            fresh.get("NCCL_IGNORE_CPU_AFFINITY").map(String::as_str),
            Some("0")
        );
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
        assert_eq!(cfg.dense_quant, DenseQuantMode::Fp16);
        assert_eq!(cfg.lm_head_quant, LmHeadQuantMode::Fp16);
        assert_eq!(cfg.int8_sqnr_min_db, 35.0);

        for (dense_raw, dense_exp) in [
            ("fp16", DenseQuantMode::Fp16),
            ("int8-group128", DenseQuantMode::Int8Group128),
            ("w8a16", DenseQuantMode::W8A16),
        ] {
            for (lm_raw, lm_exp) in [
                ("fp16", LmHeadQuantMode::Fp16),
                ("w8a16", LmHeadQuantMode::W8A16),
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

        // Unified topology contract: 8-GPU full-mesh switch Qwen4 defaults to ep=4, dcp=4 when omitted,
        // while non-switch pix=2 safely caps dcp=2 (never trusting has_nccl).
        let cli_8gpu_auto = Cli::try_parse_from([
            "sm75-rt",
            "--arch",
            "qwen4",
            "--tp",
            "8",
            "--dp",
            "1",
            "--gpus",
            "8",
            "--switch-full-mesh",
            "true",
            "--check-config",
        ])
        .unwrap();
        let cfg_8gpu_auto = build_config(&cli_8gpu_auto).unwrap();
        assert_eq!(cfg_8gpu_auto.topology.ep, 4);
        assert_eq!(cfg_8gpu_auto.topology.dcp, 4);
        let cli_8gpu_nonswitch = Cli::try_parse_from([
            "sm75-rt",
            "--arch",
            "qwen4",
            "--tp",
            "8",
            "--dp",
            "1",
            "--gpus",
            "8",
            "--switch-full-mesh",
            "false",
            "--check-config",
        ])
        .unwrap();
        let cfg_8gpu_nonswitch = build_config(&cli_8gpu_nonswitch).unwrap();
        assert_eq!(cfg_8gpu_nonswitch.topology.ep, 4);
        assert!(matches!(cfg_8gpu_nonswitch.topology.dcp, 2 | 4));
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

        let cli_doc = Cli::try_parse_from([
            "sm75-rt",
            "doctor",
            "--preflight",
            "--json",
            "--skip-p2p",
            "--pack-cache-dir",
            "/var/cache/sm75-pack",
        ])
        .unwrap();
        assert_eq!(cli_doc.pack_cache_dir.as_deref(), Some("/var/cache/sm75-pack"));
        match cli_doc.command {
            Some(Command::Doctor(ref d)) => {
                assert!(d.preflight);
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
        assert_eq!(cli_plan_after.tp, TpArg::Fixed(4));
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
            muse_vision: None,
            vision_enabled: false,
            has_audio_tower: false,
            tokenizer: tok,
            preprocess_cfg: PreprocessConfig::from_geometry(&vg),
            video_preprocess_cfg: VideoPreprocessConfig::from_geometry(&vg),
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

    #[test]
    fn cli_parses_muse_glimmer_aliases_defaults_and_topologies() {
        for arch_alias in ["muse_glimmer", "muse-glimmer", "muse", "muse_glimmer_1_5_30b"] {
            let cli = Cli::try_parse_from([
                "sm75-rt",
                "--arch",
                arch_alias,
                "--quant",
                "nvfp4",
                "--tp",
                "4",
                "--check-config",
            ])
            .unwrap();
            let cfg = build_config(&cli).unwrap();
            assert_eq!(cfg.arch, ModelArch::MuseGlimmer15_30B);
            assert_eq!(cfg.served_model_name, "Muse-Glimmer-1.5-30B-NVFP4");
            assert_eq!(cfg.effective_moe_top_k(), 0);
            assert!(!cfg.moe_norm_calibration);
            assert_eq!(resolve_parser_kind(cli.parser, cfg.arch), ParserKind::MuseGlimmer);
            assert_eq!(cfg.topology.ep, 1);
            assert_eq!(cfg.topology.dcp, 1);
        }

        for parser_alias in ["muse_glimmer", "muse"] {
            let cli = Cli::try_parse_from([
                "sm75-rt",
                "--arch",
                "muse_glimmer",
                "--parser",
                parser_alias,
                "--check-config",
            ])
            .unwrap();
            assert_eq!(resolve_parser_kind(cli.parser, ModelArch::MuseGlimmer15_30B), ParserKind::MuseGlimmer);
        }

        // detect_arch_fallback matches name containing `muse`/`glimmer` and `config.json` `model_type == "muse_glimmer"`.
        let cli_by_name = Cli::try_parse_from([
            "sm75-rt",
            "--model",
            "Muse-Glimmer-1.5-30B-NVFP4",
            "--tp",
            "2",
            "--check-config",
        ])
        .unwrap();
        assert_eq!(
            detect_arch_fallback(&cli_by_name, "/nonexistent/Muse-Glimmer-1.5-30B-NVFP4"),
            ModelArch::MuseGlimmer15_30B
        );
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_muse_detect_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        std::fs::write(
            tmp_dir.join("config.json"),
            r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#,
        )
        .unwrap();
        let cli_by_cfg = Cli::try_parse_from([
            "sm75-rt",
            "--model",
            &tmp_dir.display().to_string(),
            "--tp",
            "2",
            "--check-config",
        ])
        .unwrap();
        assert_eq!(
            detect_arch_fallback(&cli_by_cfg, &tmp_dir.display().to_string()),
            ModelArch::MuseGlimmer15_30B
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // Validate TP2, TP4, TP8, and DP2xTP2 1M planning via check-config topology helper.
        for (tp, dp) in [("2", "1"), ("4", "1"), ("8", "1"), ("2", "2")] {
            let cli_topo = Cli::try_parse_from([
                "sm75-rt",
                "--arch",
                "muse",
                "--tp",
                tp,
                "--dp",
                dp,
                "--max-model-len",
                "1048576",
                "--check-config",
            ])
            .unwrap();
            let cfg_topo = build_config(&cli_topo).unwrap();
            let (plan, used_fb) = plan_topology_for_check_config(&cfg_topo).unwrap();
            assert!(!used_fb);
            assert!(plan.total_gpu_kv_tokens_per_island >= 1_048_576);
            assert!(plan.all_islands_disjoint());
        }

        // Verify Muse vision token estimator & preprocessor hooks compile and match 4096 cap.
        let (grid, toks) = estimate_muse_image_tokens(448, 448, MUSE_MAX_IMAGE_TOKENS).unwrap();
        assert_eq!(MUSE_MAX_IMAGE_TOKENS, 4096);
        assert_eq!(grid, [1, 32, 32]);
        assert_eq!(toks, 256);

        // Verify speculative CLI aliases (`T1B-H3` contract) & `--spec-adaptive` parsing.
        let cli_spec_alias = Cli::try_parse_from([
            "sm75-rt",
            "--arch",
            "muse_glimmer",
            "--speculative-method",
            "dflash2",
            "--speculative-draft-model",
            "/models/muse-draft",
            "--num-speculative-tokens",
            "7",
            "--spec-adaptive=true",
            "--check-config",
        ])
        .unwrap();
        let cfg_spec_alias = build_config(&cli_spec_alias).unwrap();
        assert_eq!(cfg_spec_alias.spec_mode.method_name(), "dflash2");
        assert_eq!(cfg_spec_alias.spec_mode.num_draft_tokens(), 7);
        assert_eq!(cli_spec_alias.spec_adaptive, Some(true));
        let cli_spec_bare = Cli::try_parse_from([
            "sm75-rt",
            "--spec-adaptive",
            "serve",
        ])
        .unwrap();
        assert_eq!(cli_spec_bare.spec_adaptive, Some(true));
        assert!(matches!(cli_spec_bare.command, Some(Command::Serve)));
        let cli_spec_zero = Cli::try_parse_from([
            "sm75-rt",
            "--spec-adaptive=0",
            "serve",
        ])
        .unwrap();
        assert_eq!(cli_spec_zero.spec_adaptive, Some(false));
    }

    #[test]
    fn muse_glimmer_ephemeral_vision_adapter_encodes_without_hard_reject() {
        let rt = CudaRuntime::new_mock(2, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            vision_enabled: true,
            topology: ParallelTopology::auto_for_gpus(2, ModelArch::MuseGlimmer15_30B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let engine = Arc::new(Sm75Engine::start(cfg.clone(), rt).unwrap());
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let vg = cfg
            .geometry()
            .vision
            .unwrap_or_else(|| VisionGeometry::muse_glimmer_default(cfg.geometry().hidden_size));
        let tiny_cfg = MuseVisionConfig {
            num_layers: 1,
            hidden_size: 16,
            intermediate_size: 32,
            num_heads: 4,
            layer_norm_eps: 1e-5,
            pos_emb_height: 4,
            pos_emb_width: 4,
            rope_theta: 10_000.0,
            use_ij_pos_encoding: true,
            patch_size: 14,
            merge_size: 2,
            temporal_patch_size: 2,
            max_image_tokens: MUSE_MAX_IMAGE_TOKENS,
            adapter_hidden_size: 16,
            out_hidden_size: 32,
            layer_is_window: vec![true],
        };
        let muse_vit = MuseVisionTransformer::new(tiny_cfg, MuseVisionMode::Ephemeral).unwrap();
        assert_eq!(muse_vit.resident_gpu_bytes(), 0);
        assert_eq!(muse_vit.ephemeral_active_gpu_bytes(), 0);

        let adapter = EngineServerAdapter {
            engine: Arc::clone(&engine),
            vision: None,
            muse_vision: Some(muse_vit),
            vision_enabled: true,
            has_audio_tower: false,
            tokenizer: tok,
            preprocess_cfg: PreprocessConfig::from_geometry(&vg),
            video_preprocess_cfg: VideoPreprocessConfig::from_geometry(&vg),
            spatial_merge_size: vg.spatial_merge_size.max(1),
            parser_kind: ParserKind::MuseGlimmer,
        };
        let img = DecodedImage {
            width: 448,
            height: 448,
            rgb_bytes: vec![128u8; 448 * 448 * 3],
            content_hash: [7u8; 32],
        };
        let mut prompt_token_ids = Vec::with_capacity(258);
        prompt_token_ids.push(1u32);
        prompt_token_ids.resize(257, 200_092u32);
        prompt_token_ids.push(2u32);
        let req = ExecutionRequest {
            request_id: "muse-vis-ephemeral-1".to_string(),
            prompt_token_ids,
            sampling: SamplingParams {
                max_tokens: 1,
                ..Default::default()
            },
            images: vec![img],
            media: Vec::new(),
            mm_block_hashes: vec![[7u8; 32]],
            vision_token_positions: (1..=256).collect(),
            enable_thinking: false,
            has_tools: false,
            first_tool_name: None,
        };
        let _rx = adapter
            .submit(req)
            .expect("Muse Ephemeral Vision adapter must encode images without HTTP 500 rejection");
        let mv = adapter.muse_vision.as_ref().unwrap();
        assert_eq!(mv.resident_gpu_bytes(), 0);
        assert_eq!(mv.ephemeral_active_gpu_bytes(), 0);
        engine.shutdown();
    }

    #[test]
    fn cli_parses_v0220_ssd_embed_cache_and_chunk_12k_flags() {
        let cli_def = Cli::try_parse_from(["sm75-rt", "serve"]).unwrap();
        let cfg_def = build_config(&cli_def).unwrap();
        assert_eq!(cfg_def.ssd_cache.ssd_cache_dir, None);
        assert_eq!(cfg_def.ssd_cache.ssd_cache_max_gb, 256);
        assert_eq!(cfg_def.ssd_cache.ssd_cache_interval_tokens, 98_304);
        assert_eq!(cfg_def.image_embed_cache_mb, 2048);
        assert_eq!(cfg_def.prefill_chunk_12k_mode, "auto");

        let cli_plan = Cli::try_parse_from([
            "sm75-rt",
            "plan",
            "--arch",
            "qwen4",
            "--tp",
            "8",
            "--ssd-cache-dir",
            "/tmp/sm75-ssd-cache",
            "--ssd-cache-max-gb",
            "512",
            "--ssd-cache-interval-tokens",
            "65536",
            "--image-embed-cache-mb",
            "1024",
            "--prefill-chunk-12k",
            "1",
            "--json",
        ])
        .unwrap();
        let cfg_plan = build_config(&cli_plan).unwrap();
        assert_eq!(
            cfg_plan.ssd_cache.ssd_cache_dir.as_deref(),
            Some("/tmp/sm75-ssd-cache")
        );
        assert_eq!(cfg_plan.ssd_cache.ssd_cache_max_gb, 512);
        assert_eq!(cfg_plan.ssd_cache.ssd_cache_interval_tokens, 65_536);
        assert_eq!(cfg_plan.image_embed_cache_mb, 1024);
        assert_eq!(cfg_plan.prefill_chunk_12k_mode, "1");

        assert!(Cli::try_parse_from([
            "sm75-rt",
            "plan",
            "--prefill-chunk-12k",
            "invalid",
        ])
        .is_err());

        // P1-2: --max-num-batched-tokens default tracks plan.rs (12288 / 5120 / 2048).
        let q4_tp4 = build_config(
            &Cli::try_parse_from(["sm75-rt", "serve", "--arch", "qwen4", "--tp", "4"]).unwrap(),
        )
        .unwrap();
        assert_eq!(q4_tp4.max_num_batched_tokens, 12_288);
        let q4_tp4_off = build_config(
            &Cli::try_parse_from([
                "sm75-rt",
                "serve",
                "--arch",
                "qwen4",
                "--tp",
                "4",
                "--prefill-chunk-12k",
                "0",
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(q4_tp4_off.max_num_batched_tokens, 5_120);
        let muse_tp4 = build_config(
            &Cli::try_parse_from([
                "sm75-rt",
                "serve",
                "--arch",
                "muse_glimmer",
                "--tp",
                "4",
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(muse_tp4.max_num_batched_tokens, 2_048);
        let muse_clamped = build_config(
            &Cli::try_parse_from([
                "sm75-rt",
                "serve",
                "--arch",
                "muse_glimmer",
                "--tp",
                "4",
                "--max-num-batched-tokens",
                "8192",
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(muse_clamped.max_num_batched_tokens, 2_048);
        let q4_explicit = build_config(
            &Cli::try_parse_from([
                "sm75-rt",
                "serve",
                "--arch",
                "qwen4",
                "--tp",
                "4",
                "--max-num-batched-tokens",
                "4096",
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(q4_explicit.max_num_batched_tokens, 4_096);
        assert_eq!(
            q4_explicit.max_images_per_prompt,
            sm75_core::config::DEFAULT_MAX_IMAGES_PER_PROMPT
        );
        let q4_forced_12k = build_config(
            &Cli::try_parse_from([
                "sm75-rt",
                "serve",
                "--arch",
                "qwen4",
                "--quant",
                "fp8",
                "--tp",
                "4",
                "--prefill-chunk-12k",
                "1",
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(q4_forced_12k.max_num_batched_tokens, 12_288);
        let q4_explicit_overrides_12k = build_config(
            &Cli::try_parse_from([
                "sm75-rt",
                "serve",
                "--arch",
                "qwen4",
                "--tp",
                "4",
                "--prefill-chunk-12k",
                "1",
                "--max-num-batched-tokens",
                "4096",
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(q4_explicit_overrides_12k.max_num_batched_tokens, 4_096);
    }

    #[test]
    fn cli_parses_pcie_throughput_and_video_audio_flags_and_probes_audio_tower() {
        // 1. pcie-throughput subcommand (human + --json)
        let cli_pcie = Cli::try_parse_from(["sm75-rt", "pcie-throughput", "--json"]).unwrap();
        match cli_pcie.command {
            Some(Command::PcieThroughput(ref p)) => assert!(p.json),
            other => panic!("expected PcieThroughput, got {other:?}"),
        }
        let cli_pcie_plain = Cli::try_parse_from(["sm75-rt", "pcie-throughput"]).unwrap();
        match cli_pcie_plain.command {
            Some(Command::PcieThroughput(ref p)) => assert!(!p.json),
            other => panic!("expected PcieThroughput, got {other:?}"),
        }

        // 2. Default video/audio CLI flags
        let cli_def = Cli::try_parse_from(["sm75-rt", "--check-config"]).unwrap();
        let cfg_def = build_config(&cli_def).unwrap();
        assert_eq!(cfg_def.max_videos_per_prompt, DEFAULT_MAX_VIDEOS_PER_PROMPT);
        assert_eq!(cfg_def.video_fps, DEFAULT_VIDEO_FPS);
        assert_eq!(cfg_def.video_max_frames, DEFAULT_VIDEO_MAX_FRAMES);
        assert_eq!(cfg_def.max_audios_per_prompt, DEFAULT_MAX_AUDIOS_PER_PROMPT);

        // 3. Explicit video/audio CLI flag overrides
        let cli_ovr = Cli::try_parse_from([
            "sm75-rt",
            "--max-videos-per-prompt",
            "4",
            "--video-fps",
            "1.5",
            "--video-max-frames",
            "48",
            "--max-audios-per-prompt",
            "2",
            "--check-config",
        ])
        .unwrap();
        let cfg_ovr = build_config(&cli_ovr).unwrap();
        assert_eq!(cfg_ovr.max_videos_per_prompt, 4);
        assert_eq!(cfg_ovr.video_fps, 1.5);
        assert_eq!(cfg_ovr.video_max_frames, 48);
        assert_eq!(cfg_ovr.max_audios_per_prompt, 2);

        // 4. probe_checkpoint_audio_tower distinguishes vision-only vs Omni audio checkpoints
        let base = std::env::temp_dir().join(format!(
            "sm75_audio_probe_{}",
            std::process::id()
        ));
        let vis_only = base.join("vis_only");
        let with_audio = base.join("omni_audio");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&vis_only).unwrap();
        std::fs::create_dir_all(&with_audio).unwrap();
        std::fs::write(
            vis_only.join("config.json"),
            r#"{"vision_config":{"depth":27}}"#,
        )
        .unwrap();
        std::fs::write(
            with_audio.join("config.json"),
            r#"{"audio_config":{"d_model":1280}}"#,
        )
        .unwrap();
        assert!(!probe_checkpoint_audio_tower(&vis_only));
        assert!(probe_checkpoint_audio_tower(&with_audio));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn c508_print_schema_config_json_precedence_and_lossy_ar_rejection() {
        // 1. `--print-schema` flag & canonical schema JSON completeness
        let cli_schema = Cli::try_parse_from(["sm75-rt", "--print-schema"]).unwrap();
        assert!(cli_schema.print_schema);
        let schema_json = canonical_param_schema_json();
        let params = schema_json["parameters"].as_array().unwrap();
        assert!(params.len() >= 32);
        let schema_text = serde_json::to_string(&schema_json).unwrap();
        assert!(!schema_text.to_ascii_lowercase().contains("lossy"));

        // 2. `--config-json` overrides defaults, while explicit CLI flags override JSON!
        let matches = Cli::command()
            .try_get_matches_from([
                "sm75-rt",
                "serve",
                "--tp",
                "8",
                "--pack-async-commit=false",
                "--load-prefetch-budget-gb",
                "2.5",
                "--vision-mode",
                "resident",
                "--disable-cuda-graph=true",
            ])
            .unwrap();
        let mut cli = Cli::from_arg_matches(&matches).unwrap();
        let json_overrides = r#"{
            "tp": 2,
            "max_num_seqs": 16,
            "pack_cache_mode": "readonly",
            "ple_ram_mode": "ram",
            "host_malloc_trim_secs": 300,
            "dual_fp16_cache": "on",
            "prefill_ar_route": "hier_p2p",
            "prefill_hc_sp": "off",
            "request_timeout_secs": 120,
            "worker_spin_us": 25,
            "kv_cpu_offload_gb": 8.0,
            "enable_prefix_caching": false,
            "vision_mode": "off",
            "disable_cuda_graph": false
        }"#;
        apply_config_json_str(&mut cli, &matches, json_overrides).unwrap();
        let cfg = build_config(&cli).unwrap();
        // Explicit CLI wins over JSON:
        assert_eq!(cfg.topology.tp, 8);
        assert!(!cfg.pack_async_commit);
        assert!((cfg.load_prefetch_budget_gb - 2.5).abs() < 1e-5);
        assert_eq!(cfg.vision_mode, "resident");
        assert!(cfg.vision_enabled);
        assert!(cfg.disable_cuda_graph);
        assert!(!cfg.enable_cuda_graph);
        // JSON wins over defaults:
        assert_eq!(cfg.max_num_seqs, 16);
        assert_eq!(cfg.pack_cache_mode, "readonly");
        assert_eq!(cfg.ple_ram_mode, "ram");
        assert_eq!(cfg.host_malloc_trim_secs, 300);
        assert_eq!(cfg.dual_fp16_cache, "on");
        assert_eq!(cfg.prefill_ar_route, "hier_p2p");
        assert_eq!(cfg.prefill_hc_sp, "off");
        assert_eq!(cfg.request_timeout_secs, 120);
        assert_eq!(cfg.worker_spin_us, 25);
        assert!((cfg.cpu_kv_offload_gib - 8.0).abs() < 1e-5);
        assert!(!cfg.enable_prefix_caching);

        // 3. Cross-component CLI parity (`sm75-console` rt_schema + `dual_engine_adapter.mjs`):
        // bare + `=true|false` boolean flags, aliases, and lossless route/mode values.
        let cli_bare = Cli::try_parse_from([
            "sm75-rt",
            "--pack-async-commit",
            "--prefill-hc-sp",
            "--disable-cuda-graph",
            "--enable-prefix-caching",
            "serve",
            "--pack-cache",
            "read_only",
            "--pack-cache-dir",
            "/tmp/sm75pack",
            "--pack-read-threads",
            "6",
            "--load-prefetch-budget-gb",
            "4",
            "--ple-ram-mode",
            "disk",
            "--dual-fp16-cache=true",
            "--host-malloc-trim-secs",
            "60",
            "--prefill-ws-mb",
            "0",
            "--p2p-dma",
            "on",
            "--prefill-ar-route",
            "p2p",
            "--cuda-visible-devices",
            "0,1,2,3",
            "--vision",
            "resident",
            "--kv-offloading-size",
            "12",
            "--image-decode-concurrency",
            "4",
            "--request-timeout-secs",
            "1800",
            "--max-body-bytes",
            "1048576",
            "--worker-spin-us",
            "100",
        ])
        .unwrap();
        let cfg_bare = build_config(&cli_bare).unwrap();
        assert!(cfg_bare.pack_async_commit);
        assert_eq!(cfg_bare.prefill_hc_sp, "on");
        assert!(cfg_bare.disable_cuda_graph);
        assert!(!cfg_bare.enable_cuda_graph);
        assert!(cfg_bare.enable_prefix_caching);
        assert_eq!(cfg_bare.pack_cache_mode, "readonly");
        assert_eq!(cfg_bare.pack_cache_dir.as_deref(), Some("/tmp/sm75pack"));
        assert_eq!(cfg_bare.pack_read_threads, Some(6));
        assert_eq!(cfg_bare.ple_ram_mode, "mmap");
        assert_eq!(cfg_bare.dual_fp16_cache, "on");
        assert_eq!(cfg_bare.host_malloc_trim_secs, 60);
        assert_eq!(cfg_bare.prefill_ws_mb, "auto");
        assert_eq!(cfg_bare.p2p_dma_mode, "on");
        assert_eq!(cfg_bare.prefill_ar_route, "direct_p2p");
        assert_eq!(cfg_bare.cuda_visible_devices.as_deref(), Some("0,1,2,3"));
        assert_eq!(cfg_bare.vision_mode, "resident");
        assert!(cfg_bare.vision_enabled);
        assert!((cfg_bare.cpu_kv_offload_gib - 12.0).abs() < 1e-5);
        assert_eq!(cfg_bare.image_decode_concurrency, 4);
        assert_eq!(cfg_bare.request_timeout_secs, 1800);
        assert_eq!(cfg_bare.max_body_bytes, 1_048_576);
        assert_eq!(cfg_bare.worker_spin_us, 100);

        let cli_eq_false = Cli::try_parse_from([
            "sm75-rt",
            "serve",
            "--pack-async-commit=false",
            "--prefill-hc-sp=false",
            "--disable-cuda-graph=false",
            "--enable-prefix-caching=false",
            "--dual-fp16-cache=false",
            "--prefill-ar-route",
            "host",
            "--vision",
            "ephemeral",
            "--cpu-kv-offload-gib",
            "24",
        ])
        .unwrap();
        let cfg_eq_false = build_config(&cli_eq_false).unwrap();
        assert!(!cfg_eq_false.pack_async_commit);
        assert_eq!(cfg_eq_false.prefill_hc_sp, "off");
        assert!(!cfg_eq_false.disable_cuda_graph);
        assert!(cfg_eq_false.enable_cuda_graph);
        assert!(!cfg_eq_false.enable_prefix_caching);
        assert_eq!(cfg_eq_false.dual_fp16_cache, "off");
        assert_eq!(cfg_eq_false.prefill_ar_route, "host_pinned_async");
        assert_eq!(cfg_eq_false.vision_mode, "ephemeral");
        assert!(cfg_eq_false.vision_enabled);
        assert!((cfg_eq_false.cpu_kv_offload_gib - 24.0).abs() < 1e-5);

        // 4. Reject any lossy AR key or value in `--config-json`
        let matches_plain = Cli::command()
            .try_get_matches_from(["sm75-rt", "serve"])
            .unwrap();
        let mut cli_bad = Cli::from_arg_matches(&matches_plain).unwrap();
        assert!(apply_config_json_str(&mut cli_bad, &matches_plain, r#"{"ar_fp8": true}"#).is_err());
        assert!(
            apply_config_json_str(&mut cli_bad, &matches_plain, r#"{"prefill_ar_route": "fp8"}"#)
                .is_err()
        );
    }

    #[test]
    fn c701_c703_tp_auto_presets_print_effective_config_and_promoted_cli_flags() {
        // 1. Clap definition sanity check (verifies zero conflicting flags across subcommands).
        Cli::command().debug_assert();

        // 2. Default `--tp` is `auto`; explicit values `1|2|4|8` parse; invalid `3` is rejected.
        let cli_default = Cli::try_parse_from(["sm75-rt", "serve"]).unwrap();
        assert_eq!(cli_default.tp, TpArg::Auto);
        assert!(Cli::try_parse_from(["sm75-rt", "serve", "--tp", "auto"]).is_ok());
        assert!(Cli::try_parse_from(["sm75-rt", "serve", "--tp", "3"]).is_err());

        // 3. `--print-effective-config` with 4xT10 synthetic hardware resolves exact v0.2.1 peak
        //    and emits pure CLI commands containing ZERO `SM75_*` env vars.
        let cli_eff = Cli::try_parse_from([
            "sm75-rt",
            "--print-effective-config",
            "--gpus",
            "4",
            "--vram-gib",
            "16",
            "--host-ram-gib",
            "64",
            "--switch-full-mesh",
            "false",
            "--model",
            "/models/Qwen4-35B-A3B-NVFP4",
        ])
        .unwrap();
        assert!(cli_eff.print_effective_config);
        let report = build_effective_config_report(&cli_eff, DebugOverrides::default()).unwrap();
        assert_eq!(report["resolved"]["tp"], 4);
        assert_eq!(report["resolved"]["ep"], 4);
        assert_eq!(report["resolved"]["dcp"], 2);
        assert_eq!(report["resolved"]["dp"], 1);
        assert_eq!(report["resolved"]["prefill_chunk_tokens"], 12_288);
        assert_eq!(report["resolved"]["prefill_ws_mb"], 800);
        assert_eq!(report["resolved"]["cublaslt_int8_scratch_mb"], 96);
        assert_eq!(report["resolved"]["pool3_max_slots"], 16);
        assert_eq!(report["resolved"]["pool3_host_spill_slots"], 64);
        assert_eq!(report["resolved"]["muse_split_kv_waves"], 28);
        assert_eq!(report["resolved"]["spec_adaptive"], true);
        assert_eq!(report["kv_capacity_plan"]["fits"], true);
        let cli_min = report["reproducible_cli_minimal"].as_str().unwrap();
        let cli_full = report["reproducible_cli_full"].as_str().unwrap();
        assert!(!cli_min.contains("SM75_"));
        assert!(!cli_full.contains("SM75_"));
        assert!(report["active_debug_overrides"].as_array().unwrap().is_empty());

        // 4. `--preset 8xt10-dp2tp4` & promoted CLI knobs parse and propagate into `cfg.tuning`.
        let cli_promo = Cli::try_parse_from([
            "sm75-rt",
            "serve",
            "--preset",
            "8xt10-dp2tp4",
            "--prefill-pingpong",
            "on",
            "--skinny-moe-nvfp4",
            "off",
            "--qsa-bq2-min-vis",
            "12288",
            "--moe-nvfp4-2cta",
            "on",
            "--idle-coalesce-ms",
            "5",
            "--packed-prefill-wait-ms",
            "80",
            "--packed-prefill-min-decode",
            "2",
            "--packed-prefill-max-batch",
            "6",
            "--packed-prefill-max-tokens",
            "12288",
            "--packed-prefill-min-len",
            "64",
            "--pool3-max-slots",
            "12",
            "--pool3-host-spill-slots",
            "32",
            "--enable-premix-l2=false",
            "--l2-state-max-slots",
            "48",
            "--dp-max-queued-token-imbalance",
            "16384",
            "--cuda-graph-capture-sizes",
            "1,2,4,8",
            "--pix-group-size",
            "2",
            "--image-allowed-hosts",
            "img.example.com",
            "--toolcall-forward-unknown=false",
            "--toolcall-compat-mode=false",
            "--pstate-state-path",
            "/tmp/pstate.json",
            "--aot-lib-path",
            "/opt/libvllm_sm75_aot.so",
            "--humming-lib-path",
            "/opt/libhumming_sm75_aot.so",
            "--prefill-ar-route",
            "nccl",
            "--spec-adaptive=false",
        ])
        .unwrap();
        let cfg_promo = build_config(&cli_promo).unwrap();
        assert_eq!(cfg_promo.topology.tp, 4);
        assert_eq!(cfg_promo.topology.dp, 2);
        assert!(!cfg_promo.spec_adaptive);
        assert_eq!(cfg_promo.prefill_ar_route, "nccl");
        let eff_promo = cfg_promo.effective_tuning.as_ref().unwrap();
        assert_eq!(eff_promo.prefill_ar_route, PrefillArRouteMode::Nccl);
        assert_eq!(eff_promo.p2p_dma_mode, P2pDmaModePolicy::Off);
        assert_eq!(eff_promo.qsa_bq2_min_vis, 12_288);
        assert_eq!(eff_promo.idle_coalesce_ms, 5);
        assert_eq!(eff_promo.pool3_max_slots, 12);
        assert_eq!(eff_promo.pool3_host_spill_slots, 32);
        assert!(!eff_promo.enable_premix_l2);
        assert_eq!(eff_promo.l2_state_max_slots, Some(48));
        assert_eq!(eff_promo.dp_max_queued_token_imbalance, Some(16_384));
        assert_eq!(eff_promo.cuda_graph_capture_sizes, vec![1, 2, 4, 8]);
        assert_eq!(eff_promo.pix_group_size, 2);
        assert!(!eff_promo.toolcall_forward_unknown);
        assert!(!eff_promo.toolcall_compat_mode);

        // 5. `--pack-cache-max-gb` defaults to 0 (unlimited) and propagates cleanly via CLI & JSON.
        assert_eq!(cfg_promo.pack_cache_max_gb, 0);
        let cli_pack_quota = Cli::try_parse_from([
            "sm75-rt",
            "serve",
            "--pack-cache-max-gb",
            "120",
        ])
        .unwrap();
        let cfg_pack_quota = build_config(&cli_pack_quota).unwrap();
        assert_eq!(cfg_pack_quota.pack_cache_max_gb, 120);
        assert_eq!(
            cfg_pack_quota
                .effective_tuning
                .as_ref()
                .unwrap()
                .pack_cache_max_gb,
            120
        );

        let matches_quota = Cli::command()
            .try_get_matches_from(["sm75-rt", "serve"])
            .unwrap();
        let mut cli_json_quota = Cli::from_arg_matches(&matches_quota).unwrap();
        apply_config_json_str(&mut cli_json_quota, &matches_quota, r#"{"pack_cache_max_gb": 256}"#)
            .unwrap();
        let cfg_json_quota = build_config(&cli_json_quota).unwrap();
        assert_eq!(cfg_json_quota.pack_cache_max_gb, 256);
    }

    #[test]
    fn beta7_zero_shadow_preset_override_muse_radix_slots_and_idle_coalesce_zero() {
        // 1. `--preset long` defaults max_num_seqs=1, while explicit `--max-num-seqs 4` MUST win!
        let cli_long_only = Cli::try_parse_from(["sm75-rt", "serve", "--preset", "long"]).unwrap();
        let cfg_long_only = build_config_with_context(
            &cli_long_only,
            Some(&HardwareTopologyProfile::reference_4xt10()),
            DebugOverrides::default(),
        )
        .unwrap()
        .0;
        assert_eq!(cfg_long_only.max_num_seqs, 1);

        let cli_long_ovr = Cli::try_parse_from([
            "sm75-rt",
            "serve",
            "--preset",
            "long",
            "--max-num-seqs",
            "4",
        ])
        .unwrap();
        let cfg_long_ovr = build_config_with_context(
            &cli_long_ovr,
            Some(&HardwareTopologyProfile::reference_4xt10()),
            DebugOverrides::default(),
        )
        .unwrap()
        .0;
        assert_eq!(cfg_long_ovr.max_num_seqs, 4);

        // 2. `--muse-radix-slots` defaults to 0, accepts 0..=16, rejects >16, and flows into Sm75Config.
        let cli_muse_def = Cli::try_parse_from(["sm75-rt", "serve", "--arch", "muse"]).unwrap();
        let cfg_muse_def = build_config_with_context(
            &cli_muse_def,
            Some(&HardwareTopologyProfile::reference_4xt10()),
            DebugOverrides::default(),
        )
        .unwrap()
        .0;
        assert_eq!(cfg_muse_def.muse_radix_slots, DEFAULT_MUSE_RADIX_SLOTS);
        assert_eq!(cfg_muse_def.muse_radix_slots, 0);

        let cli_muse_8 = Cli::try_parse_from([
            "sm75-rt",
            "serve",
            "--arch",
            "muse",
            "--muse-radix-slots",
            "8",
        ])
        .unwrap();
        let cfg_muse_8 = build_config_with_context(
            &cli_muse_8,
            Some(&HardwareTopologyProfile::reference_4xt10()),
            DebugOverrides::default(),
        )
        .unwrap()
        .0;
        assert_eq!(cfg_muse_8.muse_radix_slots, 8);
        assert_eq!(cfg_muse_8.effective_tuning.as_ref().unwrap().muse_radix_slots, 8);
        assert!(Cli::try_parse_from(["sm75-rt", "serve", "--muse-radix-slots", "17"]).is_err());

        // 3. `SM75_IDLE_COALESCE_MS=0` cleanly resolves idle_coalesce_ms=0 & packed_prefill_wait_ms=0.
        let ov_zero = DebugOverrides::from_iter([("SM75_IDLE_COALESCE_MS", "0")]);
        let cli_plain = Cli::try_parse_from(["sm75-rt", "serve"]).unwrap();
        let cfg_zero = build_config_with_context(
            &cli_plain,
            Some(&HardwareTopologyProfile::reference_4xt10()),
            ov_zero,
        )
        .unwrap()
        .0;
        let eff_zero = cfg_zero.effective_tuning.as_ref().unwrap();
        assert_eq!(eff_zero.idle_coalesce_ms, 0);
        assert_eq!(eff_zero.packed_prefill_wait_ms, 0);

        // Explicit `--idle-coalesce-ms 15` MUST NOT be shadowed by `SM75_IDLE_COALESCE_MS=0`.
        let ov_zero_shadow = DebugOverrides::from_iter([("SM75_IDLE_COALESCE_MS", "0")]);
        let cli_explicit_15 =
            Cli::try_parse_from(["sm75-rt", "serve", "--idle-coalesce-ms", "15"]).unwrap();
        let cfg_explicit_15 = build_config_with_context(
            &cli_explicit_15,
            Some(&HardwareTopologyProfile::reference_4xt10()),
            ov_zero_shadow,
        )
        .unwrap()
        .0;
        let eff_explicit_15 = cfg_explicit_15.effective_tuning.as_ref().unwrap();
        assert_eq!(eff_explicit_15.idle_coalesce_ms, 15);
        assert_eq!(
            eff_explicit_15.packed_prefill_wait_ms,
            DEFAULT_PACKED_PREFILL_WAIT_MS
        );

        // 4. Pure config-derived vision mode helpers ignore SM75_VISION env shadowing.
        let mut cfg_vis = Sm75Config::default();
        cfg_vis.vision_enabled = true;
        cfg_vis.vision_mode = "resident".to_string();
        assert_eq!(
            vision_residency_mode_from_cfg(&cfg_vis),
            VisionResidencyMode::Resident
        );
        assert_eq!(muse_vision_mode_from_cfg(&cfg_vis), MuseVisionMode::Resident);
        cfg_vis.vision_mode = "eager".to_string();
        assert_eq!(
            vision_residency_mode_from_cfg(&cfg_vis),
            VisionResidencyMode::Resident
        );
        assert_eq!(muse_vision_mode_from_cfg(&cfg_vis), MuseVisionMode::Resident);
        cfg_vis.vision_mode = "ephemeral".to_string();
        assert_eq!(
            vision_residency_mode_from_cfg(&cfg_vis),
            VisionResidencyMode::Ephemeral
        );
        assert_eq!(muse_vision_mode_from_cfg(&cfg_vis), MuseVisionMode::Ephemeral);
        cfg_vis.vision_mode = "off".to_string();
        assert_eq!(
            vision_residency_mode_from_cfg(&cfg_vis),
            VisionResidencyMode::Disabled
        );
        assert_eq!(muse_vision_mode_from_cfg(&cfg_vis), MuseVisionMode::Disabled);
    }

    #[test]
    fn beta10_precision_mode_cli_precedence_and_print_effective_config() {
        Cli::command().debug_assert();

        // 1. `--precision-mode int8_speed` expands cleanly and emits single flag in Minimal CLI.
        let cli_int8 = Cli::try_parse_from([
            "sm75-rt",
            "--print-effective-config",
            "--gpus",
            "2",
            "--vram-gib",
            "16",
            "--host-ram-gib",
            "64",
            "--precision-mode",
            "int8_speed",
            "--model",
            "/models/Qwen4-35B-A3B-NVFP4",
        ])
        .unwrap();
        let report = build_effective_config_report(&cli_int8, DebugOverrides::default()).unwrap();
        assert_eq!(report["resolved"]["precision_mode"], "int8_speed");
        assert_eq!(report["resolved"]["dense_quant"], "int8-group128");
        assert_eq!(report["resolved"]["lm_head_quant"], "w8a16");
        assert_eq!(report["resolved"]["prefill_ar_dtype"], "int8");
        assert_eq!(report["resolved"]["qsa_indexer_dtype"], "int8");
        assert_eq!(report["resolved"]["moe_prefill_accum"], "fp32");
        assert_eq!(report["resolved"]["prefill_chunk_tokens"], 5_120);
        assert_eq!(report["resolved"]["dual_fp16_cache"], "off");
        assert_eq!(report["resolved"]["hc_prefill_imma"], true);
        assert_eq!(report["resolved"]["int8_cublaslt_prefill"], true);
        assert_eq!(report["resolved"]["decode_w8a8"], false);
        let min_cli = report["reproducible_cli_minimal"].as_str().unwrap();
        assert!(min_cli.contains("--precision-mode int8_speed"));
        assert!(!min_cli.contains("--dense-quant"));
        assert!(!min_cli.contains("--prefill-ar-dtype"));
        assert!(!min_cli.contains("--qsa-indexer-dtype"));
        assert!(!min_cli.contains("--moe-prefill-accum"));

        // 1b. Qwen4-FP8 `--precision-mode int8_speed` auto-enables `moe_prefill_accum=fp16_prescaled`.
        let cli_fp8 = Cli::try_parse_from([
            "sm75-rt",
            "--print-effective-config",
            "--gpus",
            "4",
            "--vram-gib",
            "16",
            "--host-ram-gib",
            "64",
            "--arch",
            "qwen4",
            "--quant",
            "fp8",
            "--precision-mode",
            "int8_speed",
            "--model",
            "/models/Qwen4-35B-A3B-FP8",
        ])
        .unwrap();
        let report_fp8 = build_effective_config_report(&cli_fp8, DebugOverrides::default()).unwrap();
        assert_eq!(report_fp8["resolved"]["precision_mode"], "int8_speed");
        assert_eq!(report_fp8["resolved"]["prefill_ar_dtype"], "int8");
        assert_eq!(report_fp8["resolved"]["qsa_indexer_dtype"], "int8");
        assert_eq!(report_fp8["resolved"]["moe_prefill_accum"], "fp16_prescaled");

        // 1c. Qwen3.8 `--precision-mode int8_speed` stays `int8_speed` (no false Custom!) with qsa_idx=fp16.
        let cli_q38 = Cli::try_parse_from([
            "sm75-rt",
            "serve",
            "--arch",
            "qwen38",
            "--quant",
            "fp8",
            "--precision-mode",
            "int8_speed",
        ])
        .unwrap();
        let cfg_q38 = build_config(&cli_q38).unwrap();
        assert_eq!(cfg_q38.precision_mode, PrecisionMode::Int8Speed);
        assert_eq!(cfg_q38.prefill_ar_dtype, PrefillArDType::Int8);
        assert_eq!(cfg_q38.qsa_indexer_dtype, QsaIndexerDType::Fp16);
        assert_eq!(cfg_q38.effective_moe_prefill_accum(), MoePrefillAccumMode::Fp32);

        // 2. Explicit `--lm-head-quant fp16` overrides `--precision-mode int8_speed` -> Custom.
        let matches_ovr = Cli::command()
            .try_get_matches_from([
                "sm75-rt",
                "serve",
                "--precision-mode",
                "int8_speed",
                "--lm-head-quant",
                "fp16",
            ])
            .unwrap();
        let mut cli_ovr = Cli::from_arg_matches(&matches_ovr).unwrap();
        apply_precision_arg_sources(&mut cli_ovr, &matches_ovr);
        let cfg_ovr = build_config(&cli_ovr).unwrap();
        assert_eq!(cfg_ovr.precision_mode, PrecisionMode::Custom);
        assert_eq!(cfg_ovr.dense_quant, DenseQuantMode::Int8Group128);
        assert_eq!(cfg_ovr.lm_head_quant, LmHeadQuantMode::Fp16);

        // 3. CLI `--precision-mode fp16_quality` beats `--config-json` dense_quant/lm_head_quant.
        let matches_cli_vs_json = Cli::command()
            .try_get_matches_from(["sm75-rt", "serve", "--precision-mode", "fp16_quality"])
            .unwrap();
        let mut cli_vs_json = Cli::from_arg_matches(&matches_cli_vs_json).unwrap();
        apply_config_json_str(
            &mut cli_vs_json,
            &matches_cli_vs_json,
            r#"{"dense_quant": "int8-group128", "lm_head_quant": "w8a16"}"#,
        )
        .unwrap();
        let cfg_vs_json = build_config(&cli_vs_json).unwrap();
        assert_eq!(cfg_vs_json.precision_mode, PrecisionMode::Fp16Quality);
        assert_eq!(cfg_vs_json.dense_quant, DenseQuantMode::Fp16);
        assert_eq!(cfg_vs_json.lm_head_quant, LmHeadQuantMode::Fp16);

        // 4. `--config-json` precision_mode beats `--preset 4xt10-peak`, and explicit CLI beats JSON.
        let matches_json = Cli::command()
            .try_get_matches_from(["sm75-rt", "serve", "--preset", "4xt10-peak"])
            .unwrap();
        let mut cli_json = Cli::from_arg_matches(&matches_json).unwrap();
        apply_config_json_str(
            &mut cli_json,
            &matches_json,
            r#"{"precision_mode": "turbo"}"#,
        )
        .unwrap();
        let cfg_json = build_config(&cli_json).unwrap();
        assert_eq!(cfg_json.precision_mode, PrecisionMode::Int8Speed);
        assert_eq!(cfg_json.dense_quant, DenseQuantMode::Int8Group128);
        assert_eq!(cfg_json.lm_head_quant, LmHeadQuantMode::W8A16);

        // 5. Muse-Glimmer hard locks precision_mode to Fp16Quality even if --precision-mode int8_speed.
        let cli_muse = Cli::try_parse_from([
            "sm75-rt",
            "serve",
            "--arch",
            "muse",
            "--precision-mode",
            "int8_speed",
        ])
        .unwrap();
        let cfg_muse = build_config(&cli_muse).unwrap();
        assert_eq!(cfg_muse.precision_mode, PrecisionMode::Fp16Quality);
        assert_eq!(cfg_muse.dense_quant, DenseQuantMode::Fp16);
        assert_eq!(cfg_muse.lm_head_quant, LmHeadQuantMode::Fp16);
        assert_eq!(cfg_muse.prefill_ar_dtype, PrefillArDType::Fp16);
        assert_eq!(cfg_muse.qsa_indexer_dtype, QsaIndexerDType::Fp16);
        assert_eq!(cfg_muse.effective_moe_prefill_accum(), MoePrefillAccumMode::Fp32);
    }

    #[test]
    fn beta12_kv_offloading_size_anti_inversion_dp_kv_p2p_and_pack_quota_cli() {
        Cli::command().debug_assert();

        // 1. `--kv-offloading-size auto` uses anti-inversion `KvOffloadMode::resolve_gib`:
        //    - 128 GiB RAM + 4xT10 (~28 GiB GPU KV, 19 GiB PLE) -> L2 > L1 (zero capacity inversion!)
        //    - 64 GiB RAM + 4xT10 (~28 GiB GPU KV, 19 GiB PLE) -> bounded safe L2 (> 0 GiB, <= 36 GiB)
        //    - 32 GiB RAM + 4xT10 (~28 GiB GPU KV) -> 0.0 GiB auto-off (zero inversion / host OOM!)
        let hw_128g = HardwareTopologyProfile::for_synthetic(4, 16.0, 56, false, 128.0);
        let hw_64g = HardwareTopologyProfile::for_synthetic(4, 16.0, 56, false, 64.0);
        let hw_32g = HardwareTopologyProfile::for_synthetic(4, 16.0, 56, false, 32.0);
        let cli_auto =
            Cli::try_parse_from(["sm75-rt", "serve", "--kv-offloading-size", "auto"]).unwrap();
        let cfg_128g = build_config_with_context(&cli_auto, Some(&hw_128g), DebugOverrides::default())
            .unwrap()
            .0;
        assert!(
            cfg_128g.cpu_kv_offload_gib >= 28.0,
            "128 GiB auto L2 must exceed GPU KV (no capacity inversion), got {}",
            cfg_128g.cpu_kv_offload_gib
        );
        let cfg_64g = build_config_with_context(&cli_auto, Some(&hw_64g), DebugOverrides::default())
            .unwrap()
            .0;
        assert!(
            cfg_64g.cpu_kv_offload_gib > 0.0 && cfg_64g.cpu_kv_offload_gib <= 36.0,
            "64 GiB auto L2 must stay bounded safely below host RAM minus OS/PLE reserves, got {}",
            cfg_64g.cpu_kv_offload_gib
        );
        let cfg_32g = build_config_with_context(&cli_auto, Some(&hw_32g), DebugOverrides::default())
            .unwrap()
            .0;
        assert_eq!(
            cfg_32g.cpu_kv_offload_gib, 0.0,
            "32 GiB RAM with ~28 GiB GPU KV must auto-off L2 cleanly"
        );

        // 2. `--kv-offloading-size 0|off` disables L2; `--enable-prefix-caching=false` disables
        //    auto L2 and propagates truthfully into `MetricsRenderContext.enable_prefix_caching`.
        let cli_off =
            Cli::try_parse_from(["sm75-rt", "serve", "--kv-offloading-size", "off"]).unwrap();
        let cfg_off = build_config_with_context(&cli_off, Some(&hw_64g), DebugOverrides::default())
            .unwrap()
            .0;
        assert_eq!(cfg_off.cpu_kv_offload_gib, 0.0);

        let cli_no_pc =
            Cli::try_parse_from(["sm75-rt", "serve", "--enable-prefix-caching=false"]).unwrap();
        let cfg_no_pc =
            build_config_with_context(&cli_no_pc, Some(&hw_64g), DebugOverrides::default())
                .unwrap()
                .0;
        assert!(!cfg_no_pc.enable_prefix_caching);
        assert_eq!(cfg_no_pc.cpu_kv_offload_gib, 0.0);
        let mctx = sm75_core::metrics::MetricsRenderContext::from_config_and_kv(
            &cfg_no_pc,
            &KvPoolStats::default(),
            true,
            false,
        );
        assert!(!mctx.enable_prefix_caching);

        // 3. `--dp-kv-p2p auto|off|on` parses from CLI & JSON, rejects invalid values.
        let cli_p2p = Cli::try_parse_from(["sm75-rt", "serve", "--dp-kv-p2p", "on"]).unwrap();
        assert_eq!(cli_p2p.dp_kv_p2p, DpKvP2pMode::On);
        assert!(Cli::try_parse_from(["sm75-rt", "serve", "--dp-kv-p2p", "bogus"]).is_err());

        let matches_json = Cli::command()
            .try_get_matches_from(["sm75-rt", "serve"])
            .unwrap();
        let mut cli_json = Cli::from_arg_matches(&matches_json).unwrap();
        apply_config_json_str(
            &mut cli_json,
            &matches_json,
            r#"{"kv_offload_mode": "off", "dp_kv_p2p": "off", "pack_cache_quota_mode": "unlimited"}"#,
        )
        .unwrap();
        assert_eq!(cli_json.cpu_kv_offload_gib, KvOffloadMode::Off);
        assert_eq!(cli_json.dp_kv_p2p, DpKvP2pMode::Off);
        assert_eq!(cli_json.pack_cache_quota_mode, Some(PackCacheQuotaMode::Unlimited));

        // 4. Startup cleanup sweeps BOTH stale `.tmp-*` and orphaned `.sm75pack.lock` files.
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_rt_startup_sweep_{}_{nanos}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let orph_lock = tmp_dir.join("rank0-1111111111111111.sm75pack.lock");
        let stale_tmp = tmp_dir.join(format!(
            "rank0-2222222222222222.sm75pack.tmp-{}-1700000000",
            std::process::id()
        ));
        std::fs::write(&orph_lock, b"").unwrap();
        std::fs::write(&stale_tmp, b"partial").unwrap();

        let mut sweep_cfg = Sm75Config::default();
        sweep_cfg.pack_cache_dir = Some(tmp_dir.display().to_string());
        run_startup_pack_temp_cleanup(&sweep_cfg);
        assert!(!orph_lock.exists(), "startup sweep must remove orphan .sm75pack.lock");
        assert!(!stale_tmp.exists(), "startup sweep must remove stale .tmp-*");
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
