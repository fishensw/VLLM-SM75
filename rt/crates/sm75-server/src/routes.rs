use crate::anthropic::{
    anthropic_count_tokens_route, anthropic_messages_route, derive_thinking_signature_key,
};
use crate::auth::bearer_auth_middleware;
use crate::executor::{
    classify_execution_error, handle_submit_error, log_unsupported_additive_penalties,
    CancelOnDrop, DpTelemetrySummary, ExecutionErrorDisposition, ExecutionRequest,
    RequestExecutor, SsdKvTelemetrySnapshot, VideoInputSource,
};
use crate::grammar::{
    resolve_request_constraints_for_parser, CompiledGrammarConstraint, GrammarCompiler,
    PreparedRequestConstraints, ToolChoiceSpec,
};
use crate::media_policy::{decode_fallback_image_sources, MediaDecodePool};
use crate::openai_stream::{
    drive_chat_completion_sse, drive_text_completion_sse, recv_delta_with_deadline,
    resolve_chat_final_reason, sse_response_with_headers, ChatSseStreamCtx, StreamOutcomeTracker,
    StreamTermination, TextSseStreamCtx, SSE_CHANNEL_CAPACITY,
};
pub use crate::protocol::DefaultGenerationParams;
use crate::protocol::{
    try_resolve_effective_max_tokens, ApiChatMessage, ApiContentPart, ApiErrorBody,
    ApiErrorResponse, ApiFunctionCall, ApiFunctionCallDelta, ApiMessageContent, ApiToolCall,
    ApiToolCallChunk, ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatDelta,
    ChatLogprobs, ChatMessageOut, ChatTokenLogprob, ChatTopLogprob, CompletionChoice,
    CompletionRequest, CompletionResponse, HealthResponse, ModelCard, ModelsListResponse,
    PromptTokensDetails, UsageInfo, VideoPayload, VideoUrl,
};
use crate::responses::{create_response_handler, delete_response_handler, get_response_handler};
use crate::responses_store::ResponsesStore;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::middleware;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;
use sha2::{Digest, Sha256};
use sm75_core::metrics::{
    duration_to_ceil_us, escape_prom_label, DpMetricsSummaryView, MetricsRenderContext,
    PrefillFastPathFlags, PstateMetricsView, TieredKvMetricsSnapshot,
};
use sm75_core::step::MediaInput;
use sm75_core::{
    CliEmitMode, DecodedImage, DebugEnvOverride, EffectiveRuntimeConfig, EngineMetrics,
    HardwareTopologyProfile, KvPoolStats, ModelArch, QuantScheme, Result, SamplingParams,
    Sm75Config, Sm75Error, TokenDelta, TokenLogprobEntry,
};
use sm75_engine::worker::{last_live_runtime_facts, LiveRuntimeFacts};
use sm75_engine::ENGINE_RUNTIME_NAME;
use sm75_tokenizer::parser::ToolCallParserOptions;
use sm75_tokenizer::{
    ChatEncodingOptions, ChatMessage, ChatToolCall, ContentPart, EncodedChatPrompt,
    MuseGlimmerChatTemplate, ParsedDelta, ParserKind, Qwen38ChatTemplate, Qwen4ChatEncoder,
    Sm75Tokenizer, SpecialTokens, StreamOutputParser, ToolDefinition, MAX_IMAGES_PER_PROMPT,
};
use std::convert::Infallible;
use std::io::Read as _;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

pub struct ServerState {
    pub executor: Arc<dyn RequestExecutor>,
    pub tokenizer: Arc<Sm75Tokenizer>,
    pub template: Qwen38ChatTemplate,
    pub parser_kind: ParserKind,
    pub default_gen: DefaultGenerationParams,
    pub created_ts: u64,
    pub media_pool: Arc<MediaDecodePool>,
    pub grammar_compiler: Arc<GrammarCompiler>,
    pub responses_store: Arc<ResponsesStore>,
    pub startup_timings: Option<serde_json::Value>,
    pub thinking_sig_key: [u8; 32],
}

impl ServerState {
    pub fn new(executor: Arc<dyn RequestExecutor>, tokenizer: Arc<Sm75Tokenizer>) -> Self {
        let template = tokenizer
            .chat_template()
            .and_then(|src| Qwen38ChatTemplate::new(src).ok())
            .unwrap_or_default();
        let parser_kind = executor.parser_kind();
        let default_gen = {
            let cfg = executor.config();
            DefaultGenerationParams::from_model_dir(Path::new(&cfg.model_path), cfg.arch)
        };
        let grammar_compiler = Arc::new(GrammarCompiler::new(Arc::clone(&tokenizer)));
        let media_pool = Arc::new(MediaDecodePool::from_config(executor.config()));
        let thinking_sig_key =
            derive_thinking_signature_key(executor.config().api_key.as_deref());
        Self {
            executor,
            tokenizer,
            template,
            parser_kind,
            default_gen,
            created_ts: now_unix_secs(),
            media_pool,
            grammar_compiler,
            responses_store: Arc::new(ResponsesStore::new()),
            startup_timings: None,
            thinking_sig_key,
        }
    }

    pub fn with_thinking_sig_key(mut self, key: [u8; 32]) -> Self {
        self.thinking_sig_key = key;
        self
    }

    /// Compile a `PreparedRequestConstraints` handle into a stateful constraint controller
    /// for downstream sampling loops (e.g. `sm75-engine` `island.rs` via `GrammarMaskHook`).
    pub fn compile_grammar_constraint(
        &self,
        prepared: &PreparedRequestConstraints,
    ) -> Result<Option<CompiledGrammarConstraint>> {
        self.grammar_compiler.compile_prepared(prepared)
    }

    pub fn with_parser_kind(mut self, kind: ParserKind) -> Self {
        self.parser_kind = kind;
        self
    }

    pub fn with_default_gen(mut self, default_gen: DefaultGenerationParams) -> Self {
        self.default_gen = default_gen;
        self
    }

    pub fn with_template(mut self, template: Qwen38ChatTemplate) -> Self {
        self.template = template;
        self
    }

    pub fn with_media_pool(mut self, media_pool: Arc<MediaDecodePool>) -> Self {
        self.media_pool = media_pool;
        self
    }

    pub fn with_responses_store(mut self, responses_store: Arc<ResponsesStore>) -> Self {
        self.responses_store = responses_store;
        self
    }

    pub fn with_startup_timings(mut self, startup_timings: serde_json::Value) -> Self {
        self.startup_timings = Some(startup_timings);
        self
    }
}

pub(crate) fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn error_response(status: StatusCode, err_type: &str, msg: impl Into<String>) -> Response {
    (status, Json(ApiErrorResponse::new(err_type, msg))).into_response()
}

pub(crate) fn error_response_with_code(
    status: StatusCode,
    err_type: &str,
    code: &str,
    msg: impl Into<String>,
) -> Response {
    (
        status,
        Json(ApiErrorResponse {
            error: ApiErrorBody {
                message: msg.into(),
                r#type: err_type.to_string(),
                code: Some(code.to_string()),
            },
        }),
    )
        .into_response()
}

pub(crate) fn capacity_unavailable_response(
    msg: impl Into<String>,
    retry_after_secs: u64,
) -> Response {
    let mut resp = error_response_with_code(
        StatusCode::SERVICE_UNAVAILABLE,
        "capacity_unavailable",
        "capacity_unavailable",
        msg,
    );
    if let Ok(val) = axum::http::HeaderValue::from_str(&retry_after_secs.max(1).to_string()) {
        resp.headers_mut().insert(header::RETRY_AFTER, val);
    }
    resp
}

pub(crate) fn resolved_max_model_len(state: &ServerState) -> u32 {
    let cfg = state.executor.config();
    let kv = state.executor.kv_stats();
    if kv.effective_max_model_len > 0 {
        kv.effective_max_model_len
    } else if cfg.max_model_len > 0 {
        cfg.max_model_len as u32
    } else {
        cfg.geometry().max_position_embeddings
    }
}

/// Return `true` iff the final generation-prompt turn (after the last `<|im_start|>`)
/// opened `<think>` without a subsequent closing `</think>`.
///
/// Checks both registered special token IDs (only when actually present in `sp.id_to_str`, so
/// stale Qwen4 default IDs cannot collide with regular Qwen3.8 vocab tokens) and the decoded
/// turn tail text so checkpoints where `<think>`/`</think>` have `"special": false` in
/// `tokenizer.json` (e.g. Qwen3.8-27B-NVFP4) are still detected accurately.
pub(crate) fn prompt_tail_opened_think(token_ids: &[u32], tokenizer: &Sm75Tokenizer) -> bool {
    let sp = tokenizer.special_tokens();
    // Muse-Glimmer generation prompts end with `<|start|>assistant` (or ` to=user<|message|>`)
    // and never pre-open Qwen `<think>` tags.
    if sp.is_muse_glimmer() {
        return false;
    }
    let think_start_ok = sp.str_of(sp.think_start) == Some(sm75_tokenizer::TOK_THINK_START);
    let think_end_ok = sp.str_of(sp.think_end) == Some(sm75_tokenizer::TOK_THINK_END);
    let mut turn_start: Option<usize> = None;
    for (idx, &tid) in token_ids.iter().enumerate().rev() {
        if think_end_ok && tid == sp.think_end {
            return false;
        }
        if think_start_ok && tid == sp.think_start {
            return true;
        }
        if tid == sp.im_end {
            return false;
        }
        if tid == sp.im_start {
            turn_start = Some(idx + 1);
            break;
        }
    }
    let Some(start) = turn_start else {
        return false;
    };
    let tail_ids = &token_ids[start..];
    if tail_ids.is_empty() {
        return false;
    }
    let tail_text = tokenizer.decode(tail_ids, false);
    match (
        tail_text.rfind(sm75_tokenizer::TOK_THINK_START),
        tail_text.rfind(sm75_tokenizer::TOK_THINK_END),
    ) {
        (Some(open_pos), Some(close_pos)) => open_pos > close_pos,
        (Some(_), None) => true,
        _ => false,
    }
}

/// Control/framing tokens stripped before feeding decoded text into `StreamOutputParser`.
///
/// Notice `<think>`, `</think>`, `<tool_call>`, and `</tool_call>` are intentionally NOT
/// stripped here so the streaming state-machine parser receives exact tag boundaries whether
/// they were emitted as special token IDs or ordinary byte tokens.
/// Return `true` iff `arch == ModelArch::MuseGlimmer15_30B` and the encoded prompt ends with
/// `<|message|>` (`sp.msg_sep`), meaning the template prefilled `<|start|>assistant to=user<|message|>`
/// (skip-thinking direct content mode) so output starting with `"to="` is plain content.
pub(crate) fn prompt_tail_is_muse_content(
    arch: ModelArch,
    token_ids: &[u32],
    tokenizer: &Sm75Tokenizer,
) -> bool {
    if arch != ModelArch::MuseGlimmer15_30B {
        return false;
    }
    let Some(msg_sep) = tokenizer.special_tokens().msg_sep else {
        return false;
    };
    token_ids.last().copied() == Some(msg_sep)
}

pub(crate) fn is_stripped_control_token(sp: &SpecialTokens, id: u32) -> bool {
    if sp.is_muse_glimmer() {
        // Keep `<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`, and `<|end_of_text|>` so
        // `StreamOutputParser(ParserKind::MuseGlimmer)` receives exact ATEM turn boundaries,
        // and never strip token ID 0 (placeholder sentinel in `im_start`/`vision_start`/`vision_end`).
        return sp.bos == Some(id)
            || sp.pad == Some(id)
            || sp.image_start == Some(id)
            || sp.image_end == Some(id)
            || sp.image_patch == Some(id)
            || sp.video_token == Some(id)
            || sp.dflash_mask == Some(id);
    }
    id == sp.im_start
        || id == sp.im_end
        || id == sp.endoftext
        || id == sp.vision_start
        || id == sp.vision_end
        || id == sp.image_pad
        || id == sp.video_pad
        || id == sp.mask
}

fn resolve_logprobs_params(logprobs: Option<bool>, top_logprobs: Option<u32>) -> (bool, u32) {
    let want_logprobs = match logprobs {
        Some(flag) => flag,
        None => top_logprobs.unwrap_or(0) > 0,
    };
    let top_k = if want_logprobs {
        top_logprobs.unwrap_or(0).min(20)
    } else {
        0
    };
    (want_logprobs, top_k)
}

#[inline]
fn sanitize_logprob(lp: f32) -> f32 {
    if lp.is_finite() {
        lp
    } else if lp.is_nan() {
        0.0
    } else if lp.is_sign_negative() {
        -100.0
    } else {
        0.0
    }
}

pub(crate) fn build_chat_token_logprobs(
    tokenizer: &Sm75Tokenizer,
    entries: &[TokenLogprobEntry],
) -> Vec<ChatTokenLogprob> {
    let sp = tokenizer.special_tokens();
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        if is_stripped_control_token(sp, entry.token_id) {
            continue;
        }
        let token = tokenizer.decode(&[entry.token_id], false);
        let bytes = tokenizer
            .token_bytes(entry.token_id)
            .or_else(|| Some(token.as_bytes().to_vec()));
        let top_logprobs = entry
            .top_logprobs
            .iter()
            .map(|&(cand_id, cand_lp)| {
                let cand_tok = tokenizer.decode(&[cand_id], false);
                let cand_bytes = tokenizer
                    .token_bytes(cand_id)
                    .or_else(|| Some(cand_tok.as_bytes().to_vec()));
                ChatTopLogprob {
                    token: cand_tok,
                    logprob: sanitize_logprob(cand_lp),
                    bytes: cand_bytes,
                }
            })
            .collect();
        out.push(ChatTokenLogprob {
            token,
            logprob: sanitize_logprob(entry.logprob),
            bytes,
            top_logprobs,
        });
    }
    out
}

pub(crate) const DEFAULT_IMAGE_TOKENS_FALLBACK: usize = 64;

/// Honest HTTP 400 error message returned when audio input is submitted to a vision-only model.
pub(crate) const AUDIO_UNSUPPORTED_MESSAGE: &str =
    "Audio input is not supported by this model checkpoint (vision-only; no audio_tower weights loaded). Load an audio-capable Omni checkpoint for native audio inference.";

/// Ordered multimodal item collected during request parsing (preserves exact reading order).
#[derive(Debug, Clone)]
pub(crate) enum CollectedMediaItem {
    Image(String),
    Video {
        source: VideoInputSource,
        fps: Option<f32>,
        max_frames: Option<u32>,
    },
}

/// Decoded multimodal bundle shared by OpenAI Chat, OpenAI Responses, and Anthropic gateways.
#[derive(Debug, Clone, Default)]
pub(crate) struct DecodedMediaBundle {
    pub images: Vec<DecodedImage>,
    pub media: Vec<MediaInput>,
    pub mm_block_hashes: Vec<[u8; 32]>,
    pub image_token_counts: Vec<usize>,
    pub video_frame_token_counts: Vec<Vec<(f32, usize)>>,
}

fn validate_video_override_params(fps: Option<f32>, max_frames: Option<u32>) -> Result<()> {
    if let Some(f) = fps {
        if !f.is_finite() || f <= 0.0 || f > 60.0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "video fps={f} must be finite and in (0.0, 60.0]"
            )));
        }
    }
    if let Some(mf) = max_frames {
        let cap = sm75_core::config::MAX_CONFIG_VIDEO_FRAMES;
        if mf == 0 || mf > cap {
            return Err(Sm75Error::InvalidConfig(format!(
                "video max_frames={mf} must be in [1, {cap}]"
            )));
        }
    }
    Ok(())
}

fn derive_video_slice_hash(video_hash: &[u8; 32], slice_idx: usize) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"sm75-video-slice-hash-v1:");
    hasher.update(video_hash);
    hasher.update((slice_idx as u64).to_le_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&hasher.finalize());
    out
}

/// Validate audio capability, enforce image/video limits & SSRF policies, decode all images and
/// videos on `MediaDecodePool`, and reassemble `MediaInput` + `mm_block_hashes` in exact reading order.
pub(crate) async fn decode_collected_media(
    state: &Arc<ServerState>,
    items: Vec<CollectedMediaItem>,
    audio_count: usize,
    req_fps_override: Option<f32>,
    req_max_frames_override: Option<u32>,
) -> Result<DecodedMediaBundle> {
    let cfg = state.executor.config();
    if audio_count > 0 {
        if !state.executor.has_audio_tower() {
            return Err(Sm75Error::InvalidConfig(
                AUDIO_UNSUPPORTED_MESSAGE.to_string(),
            ));
        }
        let max_audios = cfg.max_audios_per_prompt as usize;
        if audio_count > max_audios {
            return Err(Sm75Error::InvalidConfig(format!(
                "request contains {audio_count} audio inputs, exceeding max_audios_per_prompt={max_audios}"
            )));
        }
    }

    if items.is_empty() {
        return Ok(DecodedMediaBundle::default());
    }

    validate_video_override_params(req_fps_override, req_max_frames_override)?;

    let (max_images_cfg, max_videos_cfg, _, _) = state.executor.media_limits();
    let max_images = (max_images_cfg as usize).min(MAX_IMAGES_PER_PROMPT);
    let max_videos =
        (max_videos_cfg as usize).min(sm75_core::config::MAX_CONFIG_VIDEOS_PER_PROMPT as usize);

    enum OrderSlot {
        Image(usize),
        Video(usize),
    }

    let mut image_sources: Vec<String> = Vec::new();
    let mut video_specs: Vec<(VideoInputSource, Option<f32>, Option<u32>)> = Vec::new();
    let mut order: Vec<OrderSlot> = Vec::with_capacity(items.len());

    for item in items {
        match item {
            CollectedMediaItem::Image(src) => {
                if image_sources.len() >= max_images {
                    return Err(Sm75Error::InvalidConfig(format!(
                        "request exceeds max_images_per_prompt={max_images}"
                    )));
                }
                let idx = image_sources.len();
                image_sources.push(src);
                order.push(OrderSlot::Image(idx));
            }
            CollectedMediaItem::Video {
                source,
                fps,
                max_frames,
            } => {
                if max_videos == 0 {
                    return Err(Sm75Error::InvalidConfig(
                        "video input is disabled (max_videos_per_prompt=0)".to_string(),
                    ));
                }
                if video_specs.len() >= max_videos {
                    return Err(Sm75Error::InvalidConfig(format!(
                        "request exceeds max_videos_per_prompt={max_videos}"
                    )));
                }
                let eff_fps = fps.or(req_fps_override);
                let eff_mf = max_frames.or(req_max_frames_override);
                validate_video_override_params(eff_fps, eff_mf)?;
                let idx = video_specs.len();
                video_specs.push((source, eff_fps, eff_mf));
                order.push(OrderSlot::Video(idx));
            }
        }
    }

    // Fast synchronous SSRF & URL scheme validation before acquiring blocking decode permits.
    for (idx, src) in image_sources.iter().enumerate() {
        state
            .media_pool
            .validate_source_policy(src)
            .map_err(|e| Sm75Error::Vision(format!("image[{idx}]: {e}")))?;
    }
    for (idx, (src, _, _)) in video_specs.iter().enumerate() {
        match src {
            VideoInputSource::DataUrlOrPath(raw) => {
                state
                    .media_pool
                    .validate_video_source_policy(raw)
                    .map_err(|e| Sm75Error::Vision(format!("video[{idx}]: {e}")))?;
            }
            VideoInputSource::FrameList(frames) => {
                state
                    .media_pool
                    .validate_video_frame_list_policy(frames)
                    .map_err(|e| Sm75Error::Vision(format!("video[{idx}]: {e}")))?;
            }
        }
    }

    let permits = image_sources.len().saturating_add(video_specs.len()).max(1);
    let executor = Arc::clone(&state.executor);
    let media_pool = Arc::clone(&state.media_pool);

    media_pool
        .run_blocking_with_permits(permits, move || -> Result<DecodedMediaBundle> {
            let (images, img_hashes, image_token_counts) = if image_sources.is_empty() {
                (Vec::new(), Vec::new(), Vec::new())
            } else {
                let refs: Vec<&str> = image_sources.iter().map(String::as_str).collect();
                let (imgs, hashes) = match executor.decode_images_from_sources(&refs, max_images)? {
                    Some(pair) => pair,
                    None => decode_fallback_image_sources(&refs, max_images)?,
                };
                let counts =
                    executor.estimate_image_token_counts(&imgs, DEFAULT_IMAGE_TOKENS_FALLBACK)?;
                (imgs, hashes, counts)
            };

            let (decoded_videos, video_frame_token_counts) = if video_specs.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                let first_ov = (video_specs[0].1, video_specs[0].2);
                let uniform_overrides = video_specs
                    .iter()
                    .all(|(_, f, m)| (*f, *m) == first_ov);
                let vids = if uniform_overrides {
                    let sources: Vec<VideoInputSource> =
                        video_specs.into_iter().map(|(s, _, _)| s).collect();
                    executor.decode_videos_from_sources(&sources, first_ov.0, first_ov.1)?
                } else {
                    let mut acc = Vec::with_capacity(video_specs.len());
                    for (src, v_fps, v_mf) in video_specs {
                        let mut one = executor.decode_videos_from_sources(
                            std::slice::from_ref(&src),
                            v_fps,
                            v_mf,
                        )?;
                        if let Some(v) = one.pop() {
                            acc.push(v);
                        }
                    }
                    acc
                };
                let frame_counts = executor.estimate_video_frame_token_counts(&vids)?;
                (vids, frame_counts)
            };

            let mut media = Vec::with_capacity(order.len());
            let mut mm_block_hashes = Vec::new();
            let mut vid_slots: Vec<Option<sm75_core::step::DecodedVideo>> =
                decoded_videos.into_iter().map(Some).collect();

            for slot in order {
                match slot {
                    OrderSlot::Image(i) => {
                        if let Some(img) = images.get(i) {
                            media.push(MediaInput::Image(img.clone()));
                        }
                        if let Some(&h) = img_hashes.get(i) {
                            mm_block_hashes.push(h);
                        }
                    }
                    OrderSlot::Video(v) => {
                        if let Some(vid) = vid_slots.get_mut(v).and_then(Option::take) {
                            let slice_count = video_frame_token_counts
                                .get(v)
                                .map(|s| s.len())
                                .unwrap_or(0)
                                .max(1);
                            for slice_idx in 0..slice_count {
                                mm_block_hashes
                                    .push(derive_video_slice_hash(&vid.content_hash, slice_idx));
                            }
                            media.push(MediaInput::Video(vid));
                        }
                    }
                }
            }

            Ok(DecodedMediaBundle {
                images,
                media,
                mm_block_hashes,
                image_token_counts,
                video_frame_token_counts,
            })
        })
        .await
}

fn extract_video_payload(
    payload: &VideoPayload,
    outer_fps: Option<f32>,
    outer_max_frames: Option<u32>,
) -> Result<(VideoInputSource, Option<f32>, Option<u32>)> {
    match payload {
        VideoPayload::Frames(list) => Ok((
            VideoInputSource::FrameList(list.clone()),
            outer_fps,
            outer_max_frames,
        )),
        VideoPayload::Url(u) => {
            let trimmed = u.trim();
            if trimmed.is_empty() {
                return Err(Sm75Error::InvalidConfig("empty video URL".to_string()));
            }
            Ok((
                VideoInputSource::DataUrlOrPath(trimmed.to_string()),
                outer_fps,
                outer_max_frames,
            ))
        }
        VideoPayload::Object {
            url,
            frames,
            fps,
            max_frames,
        } => {
            let eff_fps = outer_fps.or(*fps);
            let eff_mf = outer_max_frames.or(*max_frames);
            if let Some(f) = frames {
                Ok((VideoInputSource::FrameList(f.clone()), eff_fps, eff_mf))
            } else if let Some(u) = url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Ok((
                    VideoInputSource::DataUrlOrPath(u.to_string()),
                    eff_fps,
                    eff_mf,
                ))
            } else {
                Err(Sm75Error::InvalidConfig(
                    "video object must specify non-empty 'url' or 'frames'".to_string(),
                ))
            }
        }
    }
}

fn extract_video_url_part(
    video_url: &VideoUrl,
    outer_fps: Option<f32>,
    outer_max_frames: Option<u32>,
) -> Result<(VideoInputSource, Option<f32>, Option<u32>)> {
    let trimmed = video_url.url().trim();
    if trimmed.is_empty() {
        return Err(Sm75Error::InvalidConfig("empty video_url".to_string()));
    }
    Ok((
        VideoInputSource::DataUrlOrPath(trimmed.to_string()),
        outer_fps.or_else(|| video_url.fps()),
        outer_max_frames.or_else(|| video_url.max_frames()),
    ))
}

fn collect_chat_media_items(
    api_msgs: &[ApiChatMessage],
) -> Result<(Vec<CollectedMediaItem>, usize)> {
    let mut items = Vec::new();
    let mut audio_count = 0usize;
    for m in api_msgs {
        if let Some(ApiMessageContent::Parts(arr)) = &m.content {
            for part in arr {
                match part {
                    ApiContentPart::Text { .. } => {}
                    ApiContentPart::ImageUrl { image_url } => {
                        items.push(CollectedMediaItem::Image(image_url.url().to_string()));
                    }
                    ApiContentPart::VideoUrl {
                        video_url,
                        fps,
                        max_frames,
                    } => {
                        let (source, eff_fps, eff_mf) =
                            extract_video_url_part(video_url, *fps, *max_frames)?;
                        items.push(CollectedMediaItem::Video {
                            source,
                            fps: eff_fps,
                            max_frames: eff_mf,
                        });
                    }
                    ApiContentPart::Video {
                        video,
                        fps,
                        max_frames,
                    } => {
                        let (source, eff_fps, eff_mf) =
                            extract_video_payload(video, *fps, *max_frames)?;
                        items.push(CollectedMediaItem::Video {
                            source,
                            fps: eff_fps,
                            max_frames: eff_mf,
                        });
                    }
                    ApiContentPart::InputVideo {
                        video_url,
                        video,
                        input_video,
                        url,
                        frames,
                        fps,
                        max_frames,
                    } => {
                        let (source, eff_fps, eff_mf) = if let Some(vu) = video_url {
                            extract_video_url_part(vu, *fps, *max_frames)?
                        } else if let Some(v) = video {
                            extract_video_payload(v, *fps, *max_frames)?
                        } else if let Some(iv) = input_video {
                            extract_video_payload(iv, *fps, *max_frames)?
                        } else if let Some(f) = frames {
                            (VideoInputSource::FrameList(f.clone()), *fps, *max_frames)
                        } else if let Some(u) =
                            url.as_deref().map(str::trim).filter(|s| !s.is_empty())
                        {
                            (
                                VideoInputSource::DataUrlOrPath(u.to_string()),
                                *fps,
                                *max_frames,
                            )
                        } else {
                            return Err(Sm75Error::InvalidConfig(
                                "input_video requires 'video_url', 'video', 'url', or 'frames'"
                                    .to_string(),
                            ));
                        };
                        items.push(CollectedMediaItem::Video {
                            source,
                            fps: eff_fps,
                            max_frames: eff_mf,
                        });
                    }
                    ApiContentPart::InputAudio { .. }
                    | ApiContentPart::AudioUrl { .. }
                    | ApiContentPart::Audio { .. } => {
                        audio_count += 1;
                    }
                }
            }
        }
    }
    Ok((items, audio_count))
}

fn build_chat_messages(
    api_msgs: &[ApiChatMessage],
    image_token_counts: &[usize],
    video_frame_token_counts: &[Vec<(f32, usize)>],
    default_image_tokens: usize,
) -> Vec<ChatMessage> {
    let mut out_msgs = Vec::with_capacity(api_msgs.len());
    let mut img_idx = 0usize;
    let mut vid_idx = 0usize;

    for m in api_msgs {
        let mut parts = Vec::new();
        if let Some(content) = &m.content {
            match content {
                ApiMessageContent::Text(t) => {
                    parts.push(ContentPart::Text(t.clone()));
                }
                ApiMessageContent::Parts(arr) => {
                    for part in arr {
                        match part {
                            ApiContentPart::Text { text } => {
                                parts.push(ContentPart::Text(text.clone()));
                            }
                            ApiContentPart::ImageUrl { .. } => {
                                let num_visual_tokens = image_token_counts
                                    .get(img_idx)
                                    .copied()
                                    .filter(|&n| n > 0)
                                    .unwrap_or(default_image_tokens);
                                img_idx += 1;
                                parts.push(ContentPart::Image { num_visual_tokens });
                            }
                            ApiContentPart::VideoUrl { .. }
                            | ApiContentPart::Video { .. }
                            | ApiContentPart::InputVideo { .. } => {
                                let frame_tokens = video_frame_token_counts
                                    .get(vid_idx)
                                    .cloned()
                                    .unwrap_or_default();
                                vid_idx += 1;
                                parts.push(ContentPart::Video { frame_tokens });
                            }
                            ApiContentPart::InputAudio { .. }
                            | ApiContentPart::AudioUrl { .. }
                            | ApiContentPart::Audio { .. } => {
                                parts.push(ContentPart::Audio {
                                    num_audio_tokens: 1,
                                });
                            }
                        }
                    }
                }
            }
        }

        let tool_calls = m
            .tool_calls
            .as_ref()
            .map(|list| {
                list.iter()
                    .map(|tc| {
                        let args = serde_json::from_str::<serde_json::Value>(&tc.function.arguments)
                            .unwrap_or_else(|_| serde_json::json!({}));
                        ChatToolCall {
                            id: Some(tc.id.clone()),
                            name: tc.function.name.clone(),
                            arguments: args,
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        out_msgs.push(ChatMessage {
            role: m.role.clone(),
            content: parts,
            reasoning_content: m.reasoning_content.clone(),
            tool_calls,
            tool_call_id: m.tool_call_id.clone(),
            name: m.name.clone(),
        });
    }

    out_msgs
}

fn arch_label(arch: ModelArch) -> &'static str {
    match arch {
        ModelArch::Qwen4Moe35BA3B => "qwen4_moe_35b_a3b",
        ModelArch::Qwen38Dense27B => "qwen38_dense_27b",
        ModelArch::MuseGlimmer15_30B => "muse_glimmer_1_5_30b",
    }
}

fn quant_label(quant: QuantScheme) -> &'static str {
    match quant {
        QuantScheme::Fp8 => "fp8",
        QuantScheme::Nvfp4Mixed => "nvfp4_mixed",
    }
}

fn kv_dtype_label(dtype: sm75_core::KvCacheDType) -> &'static str {
    match dtype {
        sm75_core::KvCacheDType::Fp16 => "fp16",
        sm75_core::KvCacheDType::Fp8 => "fp8",
        sm75_core::KvCacheDType::Nvfp4 => "nvfp4",
    }
}

const DEFAULT_PSTATE_STATE_PATH: &str = "/tmp/pstate-state.json";
const MAX_PSTATE_STATE_BYTES: u64 = 16 * 1024;

fn read_pstate_status_from_path(path: &Path) -> PstateMetricsView {
    let Ok(file) = std::fs::File::open(path) else {
        return PstateMetricsView::unknown();
    };
    let mut buf = String::new();
    if file
        .take(MAX_PSTATE_STATE_BYTES)
        .read_to_string(&mut buf)
        .is_err()
    {
        return PstateMetricsView::unknown();
    }
    PstateMetricsView::from_supervisor_json(&buf)
}

fn read_pstate_status() -> PstateMetricsView {
    let path = std::env::var("SM75_PSTATE_STATE_PATH")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_PSTATE_STATE_PATH));
    read_pstate_status_from_path(&path)
}

fn read_pstate_status_for_config(cfg: &Sm75Config) -> PstateMetricsView {
    if let Some(p) = cfg
        .effective_tuning
        .as_ref()
        .and_then(|e| e.pstate_state_path.as_deref())
        .or(cfg.tuning.pstate_state_path.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return read_pstate_status_from_path(Path::new(p));
    }
    read_pstate_status()
}

pub(crate) fn toolcall_parser_options_for_config(cfg: &Sm75Config) -> ToolCallParserOptions {
    if let Some(eff) = cfg.effective_tuning.as_ref() {
        return ToolCallParserOptions::new(eff.toolcall_forward_unknown, eff.toolcall_compat_mode);
    }
    if !cfg.tuning.toolcall_forward_unknown || !cfg.tuning.toolcall_compat_mode {
        return ToolCallParserOptions::new(
            cfg.tuning.toolcall_forward_unknown,
            cfg.tuning.toolcall_compat_mode,
        );
    }
    ToolCallParserOptions::from_env()
}

#[inline]
fn resolved_enable_prefix_caching_for_config(cfg: &Sm75Config) -> bool {
    cfg.effective_tuning
        .as_ref()
        .map(|e| e.enable_prefix_caching && cfg.enable_prefix_caching)
        .unwrap_or(cfg.enable_prefix_caching)
}

fn build_metrics_render_context(
    state: &ServerState,
) -> (MetricsRenderContext, KvPoolStats, Option<DpTelemetrySummary>) {
    let cfg = state.executor.config();
    let kv = state.executor.kv_stats();
    let dp = state.executor.dp_telemetry();
    let ready = state.executor.is_ready();
    let spec_enabled = state.executor.spec_enabled();
    let mut ctx = MetricsRenderContext::from_config_and_kv(cfg, &kv, ready, spec_enabled);
    ctx.enable_prefix_caching = resolved_enable_prefix_caching_for_config(cfg);
    if let Some(ref d) = dp {
        ctx.dp_summary = Some(DpMetricsSummaryView {
            num_islands: d.num_islands,
            healthy_islands: d.healthy_islands,
            total_routed_requests: d.total_routed_requests,
            total_prefix_hits: d.total_prefix_hits,
            total_overload_redirects: d.total_overload_redirects,
            total_unhealthy_failovers: d.total_unhealthy_failovers,
        });
    }
    ctx.pstate = read_pstate_status_for_config(cfg);
    (ctx, kv, dp)
}

/// Minimum plausible consumer-side per-token inter-delta latency (1 ms/tok = 1,000 tok/s
/// single stream). Deltas draining faster than this reflect Tokio mpsc queueing or SSE
/// backpressure bursts rather than real GPU step timing.
const MIN_VALID_CONSUMER_DECODE_US_PER_TOK: u64 = 1_000;

/// Lock-free per-request telemetry observer feeding Prometheus v3 histograms and rolling
/// Prefill/Decode rate windows on both streaming SSE and non-streaming HTTP paths.
pub(crate) struct RequestTelemetryObserver {
    metrics: Arc<EngineMetrics>,
    submitted_at: Instant,
    first_token_at: Option<Instant>,
    last_delta_at: Option<Instant>,
    decode_deltas: u32,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    finished: bool,
}

impl RequestTelemetryObserver {
    pub(crate) fn with_submitted_at(
        metrics: Arc<EngineMetrics>,
        submitted_at: Instant,
        prompt_tokens: u64,
    ) -> Self {
        Self {
            metrics,
            submitted_at,
            first_token_at: None,
            last_delta_at: None,
            decode_deltas: 0,
            prompt_tokens,
            cached_tokens: 0,
            completion_tokens: 0,
            finished: false,
        }
    }

    pub(crate) fn on_delta(&mut self, td: &TokenDelta) {
        let now = Instant::now();
        if td.prompt_tokens > 0 {
            self.prompt_tokens = td.prompt_tokens as u64;
        }
        self.cached_tokens = td.cached_tokens as u64;
        self.completion_tokens = td.completion_tokens as u64;

        let new_toks = td.token_ids.len() as u64;
        if self.first_token_at.is_none() {
            if new_toks > 0 || td.finished {
                let ttft_us = duration_to_ceil_us(now.duration_since(self.submitted_at)).max(1);
                self.metrics.observe_request_first_token(
                    ttft_us,
                    self.prompt_tokens,
                    self.cached_tokens,
                );
                self.first_token_at = Some(now);
                self.last_delta_at = Some(now);
            }
        } else if new_toks > 0 {
            let prev = self.last_delta_at.unwrap_or(now);
            let delta_us = duration_to_ceil_us(now.duration_since(prev)).max(1);
            // Do NOT feed Tokio consumer-side `delta_us` into `decode_window` (owned by
            // engine-side GPU decode steps in `island.rs`), and skip sub-ms mpsc drain bursts
            // so channel backpressure cannot poison `inter_token_latency_seconds`.
            let min_plausible_itl_us =
                new_toks.saturating_mul(MIN_VALID_CONSUMER_DECODE_US_PER_TOK);
            if delta_us >= min_plausible_itl_us {
                self.metrics.observe_request_decode_itl(new_toks, delta_us);
            }
            self.last_delta_at = Some(now);
            self.decode_deltas = self.decode_deltas.saturating_add(1);
        }
    }

    pub(crate) fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        let Some(first) = self.first_token_at else {
            // Request was cancelled/aborted before prefill produced any delta; skip all
            // completion histograms and prefill rate windows to avoid polluting telemetry.
            return;
        };
        let now = Instant::now();
        let e2e_us = duration_to_ceil_us(now.duration_since(self.submitted_at)).max(1);
        let ttft_us = duration_to_ceil_us(first.duration_since(self.submitted_at)).max(1);
        let raw_decode_us = if self.decode_deltas >= 1 {
            self.last_delta_at
                .map(|last| duration_to_ceil_us(last.duration_since(first)))
                .unwrap_or(0)
        } else {
            0
        };
        let decode_toks = self.completion_tokens.saturating_sub(1);
        let min_plausible_decode_us =
            decode_toks.saturating_mul(MIN_VALID_CONSUMER_DECODE_US_PER_TOK);
        let decode_us = if decode_toks > 0 && raw_decode_us >= min_plausible_decode_us {
            raw_decode_us
        } else {
            0
        };
        self.metrics.observe_request_completed(
            self.prompt_tokens,
            self.cached_tokens,
            self.completion_tokens,
            ttft_us,
            decode_us,
            e2e_us,
            0,
        );
    }

    /// Mark an abnormally terminated stream as closed without recording completion histograms.
    pub(crate) fn abort(&mut self) {
        self.finished = true;
    }
}

impl Drop for RequestTelemetryObserver {
    fn drop(&mut self) {
        self.finish();
    }
}

fn has_prom_type_header(prom: &str, metric_name: &str) -> bool {
    let needle = format!("# TYPE {metric_name} ");
    prom.lines().any(|line| line.starts_with(&needle))
}

fn push_prom_u64_if_absent(
    out: &mut String,
    name: &str,
    kind: &str,
    help: &str,
    model_escaped: &str,
    value: u64,
) {
    if has_prom_type_header(out, name) {
        return;
    }
    out.push_str(&format!(
        "# HELP {name} {help}\n\
         # TYPE {name} {kind}\n\
         {name}{{engine=\"0\",model_name=\"{model_escaped}\"}} {value}\n"
    ));
}

fn push_prom_f64_if_absent(
    out: &mut String,
    name: &str,
    kind: &str,
    help: &str,
    model_escaped: &str,
    value: f64,
) {
    if has_prom_type_header(out, name) {
        return;
    }
    let clean = if value.is_finite() && value >= 0.0 {
        value
    } else {
        0.0
    };
    out.push_str(&format!(
        "# HELP {name} {help}\n\
         # TYPE {name} {kind}\n\
         {name}{{engine=\"0\",model_name=\"{model_escaped}\"}} {clean:.3}\n"
    ));
}

fn append_extra_prometheus_metrics(
    out: &mut String,
    model_name: &str,
    metrics: &EngineMetrics,
    kv: &KvPoolStats,
    ssd: &SsdKvTelemetrySnapshot,
    dp: Option<&DpTelemetrySummary>,
    default_dp_islands: usize,
    ready: bool,
) {
    let m = escape_prom_label(model_name);
    let tiered = metrics.tiered_kv_metrics();
    let cpu_capacity_bytes = if tiered.l2_capacity_bytes > 0 {
        tiered.l2_capacity_bytes
    } else {
        kv.cpu_kv_bytes
    };
    let gpu_to_cpu = kv
        .gpu_to_cpu_bytes
        .max(metrics.cpu_kv_saved_bytes_total.load(Ordering::Relaxed));
    let cpu_to_gpu = kv
        .cpu_to_gpu_bytes
        .max(metrics.cpu_kv_restored_bytes_total.load(Ordering::Relaxed));
    let prefix_hit = kv
        .prefix_hit_tokens
        .max(metrics.prefix_cache_hits_total.load(Ordering::Relaxed));
    let prefix_query = kv
        .prefix_query_tokens
        .max(metrics.prefix_cache_queries_total.load(Ordering::Relaxed));
    out.push_str(&format!(
        "# HELP sm75_kv_offload_gpu_to_cpu_bytes_total Total KV bytes offloaded from GPU to Tier-2 CPU RAM.\n\
         # TYPE sm75_kv_offload_gpu_to_cpu_bytes_total counter\n\
         sm75_kv_offload_gpu_to_cpu_bytes_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
         # HELP sm75_kv_offload_cpu_to_gpu_bytes_total Total KV bytes restored from Tier-2 CPU RAM to GPU.\n\
         # TYPE sm75_kv_offload_cpu_to_gpu_bytes_total counter\n\
         sm75_kv_offload_cpu_to_gpu_bytes_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
         # HELP sm75_kv_offload_cpu_capacity_bytes Configured Tier-2 CPU KV offload capacity in bytes.\n\
         # TYPE sm75_kv_offload_cpu_capacity_bytes gauge\n\
         sm75_kv_offload_cpu_capacity_bytes{{engine=\"0\",model_name=\"{m}\"}} {}\n\
         # HELP sm75_kv_prefix_hit_tokens_total Total prefix cache hit tokens observed by KV pool.\n\
         # TYPE sm75_kv_prefix_hit_tokens_total counter\n\
         sm75_kv_prefix_hit_tokens_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
         # HELP sm75_kv_prefix_query_tokens_total Total prefix cache query tokens observed by KV pool.\n\
         # TYPE sm75_kv_prefix_query_tokens_total counter\n\
         sm75_kv_prefix_query_tokens_total{{engine=\"0\",model_name=\"{m}\"}} {}\n",
        gpu_to_cpu,
        cpu_to_gpu,
        cpu_capacity_bytes,
        prefix_hit,
        prefix_query,
    ));

    // v0.2.2-beta12 unified Tier-2 L2 KV & Cross-DP sharing extension families (dedup-guarded
    // against `render_prometheus_v3` so idle scrapes preserve exact 54-group compat and active
    // L2/DP counters never emit duplicate `# TYPE` headers).
    let any_l2_ops = tiered.l2_hits_total > 0
        || tiered.l2_misses_total > 0
        || tiered.l2_promotes_total > 0
        || tiered.l2_demotes_total > 0
        || tiered.l1_hot_mirrored_evictions_total > 0
        || tiered.l2_admission_accepted_total > 0
        || tiered.l2_admission_rejected_total > 0;
    if any_l2_ops && !has_prom_type_header(out, "sm75_l2_kv_ops_total") {
        out.push_str(&format!(
            "# HELP sm75_l2_kv_ops_total Unified Tier-2 pinned host KV operations and zero-D2H evictions.\n\
             # TYPE sm75_l2_kv_ops_total counter\n\
             sm75_l2_kv_ops_total{{engine=\"0\",model_name=\"{m}\",op=\"hit\"}} {}\n\
             sm75_l2_kv_ops_total{{engine=\"0\",model_name=\"{m}\",op=\"miss\"}} {}\n\
             sm75_l2_kv_ops_total{{engine=\"0\",model_name=\"{m}\",op=\"promote\"}} {}\n\
             sm75_l2_kv_ops_total{{engine=\"0\",model_name=\"{m}\",op=\"demote\"}} {}\n\
             sm75_l2_kv_ops_total{{engine=\"0\",model_name=\"{m}\",op=\"l1_hot_mirrored_evict\"}} {}\n\
             sm75_l2_kv_ops_total{{engine=\"0\",model_name=\"{m}\",op=\"admit_accept\"}} {}\n\
             sm75_l2_kv_ops_total{{engine=\"0\",model_name=\"{m}\",op=\"admit_reject\"}} {}\n",
            tiered.l2_hits_total,
            tiered.l2_misses_total,
            tiered.l2_promotes_total,
            tiered.l2_demotes_total,
            tiered.l1_hot_mirrored_evictions_total,
            tiered.l2_admission_accepted_total,
            tiered.l2_admission_rejected_total,
        ));
    }
    let any_dp_sharing = tiered.dp_l2_cross_island_hits_total > 0
        || tiered.dp_l2_cross_island_bytes_total > 0
        || tiered.dp_p2p_hits_total > 0
        || tiered.dp_p2p_bytes_total > 0
        || tiered.dp_p2p_pacing_waits_total > 0
        || tiered.dp_p2p_rollbacks_total > 0;
    if any_dp_sharing && !has_prom_type_header(out, "sm75_dp_kv_sharing_total") {
        out.push_str(&format!(
            "# HELP sm75_dp_kv_sharing_total Cross-DP Shared-L2 and opt-in PIX L1.5 P2P transfer counters.\n\
             # TYPE sm75_dp_kv_sharing_total counter\n\
             sm75_dp_kv_sharing_total{{engine=\"0\",model_name=\"{m}\",metric=\"l2_hits\"}} {}\n\
             sm75_dp_kv_sharing_total{{engine=\"0\",model_name=\"{m}\",metric=\"l2_bytes\"}} {}\n\
             sm75_dp_kv_sharing_total{{engine=\"0\",model_name=\"{m}\",metric=\"p2p_hits\"}} {}\n\
             sm75_dp_kv_sharing_total{{engine=\"0\",model_name=\"{m}\",metric=\"p2p_bytes\"}} {}\n\
             sm75_dp_kv_sharing_total{{engine=\"0\",model_name=\"{m}\",metric=\"p2p_pacing_waits\"}} {}\n\
             sm75_dp_kv_sharing_total{{engine=\"0\",model_name=\"{m}\",metric=\"p2p_rollbacks\"}} {}\n",
            tiered.dp_l2_cross_island_hits_total,
            tiered.dp_l2_cross_island_bytes_total,
            tiered.dp_p2p_hits_total,
            tiered.dp_p2p_bytes_total,
            tiered.dp_p2p_pacing_waits_total,
            tiered.dp_p2p_rollbacks_total,
        ));
    }

    // Contract C-107: export all 7 L3 V5 SSD Prometheus metrics without duplicating headers
    // if `sm75-core/src/metrics.rs` already emitted them inside `render_prometheus_v3`.
    push_prom_u64_if_absent(
        out,
        "sm75_ssd_kv_used_bytes",
        "gauge",
        "Current disk usage of the L3 V5 SSD prefix cache in bytes.",
        &m,
        ssd.used_bytes,
    );
    push_prom_u64_if_absent(
        out,
        "sm75_ssd_kv_quota_bytes",
        "gauge",
        "Configured disk quota of the L3 V5 SSD prefix cache in bytes.",
        &m,
        ssd.quota_bytes,
    );
    push_prom_u64_if_absent(
        out,
        "sm75_ssd_kv_restore_bytes_total",
        "counter",
        "Total KV bytes restored from the L3 V5 SSD prefix cache.",
        &m,
        ssd.restore_bytes_total,
    );
    push_prom_f64_if_absent(
        out,
        "sm75_ssd_kv_restore_mib_per_s",
        "gauge",
        "Most recent L3 V5 SSD prefix cache restore throughput in MiB/s.",
        &m,
        ssd.last_restore_mib_per_s,
    );
    push_prom_u64_if_absent(
        out,
        "sm75_ssd_kv_hit_tokens_total",
        "counter",
        "Total prompt tokens served from the L3 V5 SSD prefix cache.",
        &m,
        ssd.hit_tokens_total,
    );
    push_prom_u64_if_absent(
        out,
        "sm75_ssd_kv_skipped_quota_total",
        "counter",
        "Total L3 V5 SSD prefix cache writes skipped due to quota exhaustion.",
        &m,
        ssd.skipped_quota_total,
    );
    push_prom_u64_if_absent(
        out,
        "sm75_ssd_kv_d2_defer_timeouts_total",
        "counter",
        "Total D2 write coordinator defer timeouts on the L3 V5 SSD prefix cache.",
        &m,
        ssd.d2_defer_timeouts_total,
    );

    if let Some(dp) = dp {
        out.push_str(&format!(
            "# HELP sm75_dp_island_count Number of configured DP islands.\n\
             # TYPE sm75_dp_island_count gauge\n\
             sm75_dp_island_count{{model_name=\"{m}\"}} {}\n\
             # HELP sm75_dp_island_healthy_count Number of healthy DP islands.\n\
             # TYPE sm75_dp_island_healthy_count gauge\n\
             sm75_dp_island_healthy_count{{model_name=\"{m}\"}} {}\n\
             # HELP sm75_dp_router_routed_requests_total Total requests routed across DP islands.\n\
             # TYPE sm75_dp_router_routed_requests_total counter\n\
             sm75_dp_router_routed_requests_total{{model_name=\"{m}\"}} {}\n\
             # HELP sm75_dp_router_prefix_hits_total Total DP router prefix-affinity hits.\n\
             # TYPE sm75_dp_router_prefix_hits_total counter\n\
             sm75_dp_router_prefix_hits_total{{model_name=\"{m}\"}} {}\n\
             # HELP sm75_dp_router_overload_redirects_total Total DP router overload redirects.\n\
             # TYPE sm75_dp_router_overload_redirects_total counter\n\
             sm75_dp_router_overload_redirects_total{{model_name=\"{m}\"}} {}\n\
             # HELP sm75_dp_router_unhealthy_failovers_total Total DP router unhealthy island failovers.\n\
             # TYPE sm75_dp_router_unhealthy_failovers_total counter\n\
             sm75_dp_router_unhealthy_failovers_total{{model_name=\"{m}\"}} {}\n",
            dp.num_islands,
            dp.healthy_islands,
            dp.total_routed_requests,
            dp.total_prefix_hits,
            dp.total_overload_redirects,
            dp.total_unhealthy_failovers,
        ));
        if !dp.islands.is_empty() {
            out.push_str(
                "# TYPE sm75_dp_island_healthy gauge\n\
                 # TYPE sm75_dp_island_idle gauge\n\
                 # TYPE sm75_dp_island_active_requests gauge\n\
                 # TYPE sm75_dp_island_queued_tokens gauge\n\
                 # TYPE sm75_dp_island_kv_usage_ratio gauge\n\
                 # TYPE sm75_dp_island_kv_used_blocks gauge\n\
                 # TYPE sm75_dp_island_kv_total_blocks gauge\n\
                 # TYPE sm75_dp_island_prefix_hit_tokens_total counter\n\
                 # TYPE sm75_dp_island_prefix_query_tokens_total counter\n\
                 # TYPE sm75_dp_island_tracked_prefix_blocks gauge\n\
                 # TYPE sm75_dp_island_routed_requests_total counter\n\
                 # TYPE sm75_dp_island_prefix_hit_requests_total counter\n\
                 # TYPE sm75_dp_island_overload_redirects_total counter\n\
                 # TYPE sm75_dp_island_unhealthy_failovers_total counter\n\
                 # TYPE sm75_dp_island_cuda_graph_captures_total counter\n\
                 # TYPE sm75_dp_island_cuda_graph_replays_total counter\n",
            );
        }
        for isl in &dp.islands {
            let id = isl.island_id;
            let healthy = u8::from(isl.healthy);
            let idle = u8::from(isl.is_idle);
            let kv_usage_ratio = if isl.kv_usage_ratio.is_finite() {
                isl.kv_usage_ratio.clamp(0.0, 1.0)
            } else {
                0.0
            };
            out.push_str(&format!(
                "sm75_dp_island_healthy{{model_name=\"{m}\",island=\"{id}\"}} {healthy}\n\
                 sm75_dp_island_idle{{model_name=\"{m}\",island=\"{id}\"}} {idle}\n\
                 sm75_dp_island_active_requests{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_queued_tokens{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_kv_usage_ratio{{model_name=\"{m}\",island=\"{id}\"}} {:.6}\n\
                 sm75_dp_island_kv_used_blocks{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_kv_total_blocks{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_prefix_hit_tokens_total{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_prefix_query_tokens_total{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_tracked_prefix_blocks{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_routed_requests_total{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_prefix_hit_requests_total{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_overload_redirects_total{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_unhealthy_failovers_total{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_cuda_graph_captures_total{{model_name=\"{m}\",island=\"{id}\"}} {}\n\
                 sm75_dp_island_cuda_graph_replays_total{{model_name=\"{m}\",island=\"{id}\"}} {}\n",
                isl.active_requests,
                isl.queued_tokens,
                kv_usage_ratio,
                isl.kv_used_blocks,
                isl.kv_total_blocks,
                isl.prefix_hit_tokens,
                isl.prefix_query_tokens,
                isl.tracked_prefix_blocks,
                isl.routed_requests_total,
                isl.prefix_hit_requests_total,
                isl.overload_redirects_total,
                isl.unhealthy_failovers_total,
                isl.cuda_graph_captures,
                isl.cuda_graph_replays,
            ));
        }
    } else {
        let count = default_dp_islands.max(1);
        let healthy = if ready { count } else { 0 };
        out.push_str(&format!(
            "# HELP sm75_dp_island_count Number of configured DP islands.\n\
             # TYPE sm75_dp_island_count gauge\n\
             sm75_dp_island_count{{model_name=\"{m}\"}} {count}\n\
             # HELP sm75_dp_island_healthy_count Number of healthy DP islands.\n\
             # TYPE sm75_dp_island_healthy_count gauge\n\
             sm75_dp_island_healthy_count{{model_name=\"{m}\"}} {healthy}\n"
        ));
    }
}

fn matching_live_runtime_facts(cfg: &Sm75Config) -> Option<LiveRuntimeFacts> {
    last_live_runtime_facts().filter(|f| {
        f.arch
            .as_deref()
            .map_or(true, |a| a == arch_label(cfg.arch))
            && f.tp.map_or(true, |t| t == cfg.topology.tp.max(1))
    })
}

fn build_effective_runtime_snapshot(
    state: &ServerState,
) -> (
    EffectiveRuntimeConfig,
    HardwareTopologyProfile,
    serde_json::Value,
) {
    let cfg = state.executor.config();
    let live_facts = matching_live_runtime_facts(cfg);
    let mut hw = HardwareTopologyProfile::for_synthetic(
        cfg.topology.tp.max(1).saturating_mul(cfg.topology.dp.max(1)),
        live_facts
            .as_ref()
            .and_then(|f| f.per_gpu_vram_bytes)
            .map(|b| (b as f64) / (1024.0 * 1024.0 * 1024.0))
            .unwrap_or(16.0),
        live_facts.as_ref().and_then(|f| f.num_sms).unwrap_or(56),
        live_facts
            .as_ref()
            .and_then(|f| f.switch_full_mesh)
            .unwrap_or(false),
        64.0,
    );
    if let Some(ref f) = live_facts {
        if !f.device_ids.is_empty() {
            hw.device_ids = f.device_ids.clone();
            hw.visible_gpus = f.device_ids.len() as u32;
        }
        if let Some(pix) = f.pix_group_size {
            hw.probed_pix_group_size = pix;
        }
        if let Some(all_p2p) = f.all_pairs_p2p {
            hw.all_pairs_p2p = all_p2p;
        }
        if let Some(intra_p2p) = f.intra_pair_p2p {
            hw.intra_pair_p2p = intra_p2p;
        }
        if let Some(has_nccl) = f.has_nccl {
            hw.has_nccl = has_nccl;
        }
    }

    let eff = cfg.effective_tuning.clone().unwrap_or_else(|| {
        let mut tuning = cfg.tuning.clone();
        if tuning.model_path.is_empty() {
            tuning.model_path = cfg.model_path.clone();
        }
        if tuning.served_model_name.is_empty() {
            tuning.served_model_name = cfg.served_model_name.clone();
        }
        if tuning.tp.is_none() {
            tuning.tp = Some(cfg.topology.tp.max(1));
        }
        if tuning.ep.is_none() {
            tuning.ep = Some(cfg.topology.ep.max(1));
        }
        if tuning.dcp.is_none() {
            tuning.dcp = Some(cfg.topology.dcp.max(1));
        }
        if tuning.dp.is_none() {
            tuning.dp = Some(cfg.topology.dp.max(1));
        }
        tuning.kv_cache_dtype = cfg.kv_dtype;
        tuning.max_model_len = cfg.max_model_len;
        tuning.max_num_seqs = cfg.max_num_seqs;
        tuning.gpu_memory_utilization = cfg.gpu_memory_utilization;
        tuning.enable_prefix_caching = cfg.enable_prefix_caching;
        tuning.disable_cuda_graph = cfg.disable_cuda_graph || !cfg.enable_cuda_graph;
        tuning.spec_adaptive = cfg.spec_adaptive;
        if let Ok(ring) = sm75_core::AutoBool::parse_str(&cfg.fp8_half_ring) {
            tuning.fp8_half_ring = ring;
        }
        tuning.max_body_bytes = cfg.max_body_bytes;
        tuning.request_timeout_secs = cfg.request_timeout_secs;
        tuning.worker_spin_us = cfg.worker_spin_us;
        tuning.host = cfg.host.clone();
        tuning.port = cfg.port;
        EffectiveRuntimeConfig::resolve(&tuning, &hw, cfg.arch, cfg.quant)
    });

    let mut live_overrides = serde_json::Map::new();
    if let Some(ref f) = live_facts {
        if let Some(ref v) = f.prefill_ar_route {
            live_overrides.insert("prefill_ar_route".to_string(), serde_json::json!(v));
        }
        if let Some(v) = f.switch_full_mesh {
            live_overrides.insert("switch_full_mesh".to_string(), serde_json::json!(v));
        }
        if let Some(v) = f.arena_mib {
            live_overrides.insert("arena_mib".to_string(), serde_json::json!(v));
        }
        if let Some(ref v) = f.dual_fp16_cache {
            live_overrides.insert("dual_fp16_cache".to_string(), serde_json::json!(v));
        }
        if let Some(v) = f.skinny_moe_nvfp4 {
            live_overrides.insert("skinny_moe_nvfp4".to_string(), serde_json::json!(v));
        }
        if let Some(v) = f.kv_blocks {
            live_overrides.insert("kv_blocks".to_string(), serde_json::json!(v));
        }
        if let Some(v) = f.pix_group_size {
            live_overrides.insert("pix_group_size".to_string(), serde_json::json!(v));
        }
        if !f.device_ids.is_empty() {
            live_overrides.insert("device_ids".to_string(), serde_json::json!(f.device_ids));
        }
        if let Some(v) = f.prefill_hc_sp {
            live_overrides.insert("prefill_hc_sp".to_string(), serde_json::json!(v));
        }
        if let Some(v) = f.muse_split_kv_waves {
            live_overrides.insert("muse_split_kv_waves".to_string(), serde_json::json!(v));
        }
        if let Some(v) = f.max_auto_decode_graph_ctx {
            live_overrides.insert(
                "max_auto_decode_graph_ctx".to_string(),
                serde_json::json!(v),
            );
        }
    }
    if let Some(extra) = state.executor.live_runtime_overrides() {
        if let Some(obj) = extra.as_object() {
            for (k, v) in obj {
                if !is_redacted_runtime_key(k) {
                    live_overrides.insert(k.clone(), v.clone());
                }
            }
        }
    }
    (eff, hw, serde_json::Value::Object(live_overrides))
}

#[inline]
fn is_redacted_runtime_key(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    upper.contains("API_KEY") || upper.contains("SECRET") || upper.contains("TOKEN")
}

fn redacted_debug_overrides(overrides: &[DebugEnvOverride]) -> Vec<DebugEnvOverride> {
    overrides
        .iter()
        .filter(|o| !is_redacted_runtime_key(&o.env_var))
        .cloned()
        .collect()
}

fn resolve_live_beta9_fast_paths(
    eff: &EffectiveRuntimeConfig,
    live_overrides: &serde_json::Value,
) -> PrefillFastPathFlags {
    let mut fp = eff.prefill_fast_path_flags();
    if let Some(v) = live_overrides.get("hc_fp16_fused").and_then(|v| v.as_bool()) {
        fp.hc_fp16_fused = v;
    }
    if let Some(v) = live_overrides.get("qsa_rev32k").and_then(|v| v.as_bool()) {
        fp.qsa_rev32k = v;
    }
    if let Some(v) = live_overrides.get("split_index_qk").and_then(|v| v.as_bool()) {
        fp.split_index_qk = v;
    }
    if let Some(v) = live_overrides.get("moe_gdn_strided").and_then(|v| v.as_bool()) {
        fp.moe_gdn_strided = v;
    }
    if let Some(v) = live_overrides.get("async_ag_i32").and_then(|v| v.as_bool()) {
        fp.async_ag_i32 = v;
    }
    if let Some(v) = live_overrides.get("fp8_half_ring").and_then(|v| v.as_bool()) {
        fp.fp8_half_ring = v;
    }
    if let Some(v) = live_overrides.get("sp4_l0_ple").and_then(|v| v.as_bool()) {
        fp.sp4_l0_ple = v;
    }
    if let Some(v) = live_overrides.get("hc_int8_imma").and_then(|v| v.as_bool()) {
        fp.hc_int8_imma = v;
    }
    if let Some(v) = live_overrides.get("prefill_ar_i8").and_then(|v| v.as_bool()) {
        fp.prefill_ar_i8 = v;
    }
    if let Some(v) = live_overrides.get("qsa_indexer_i8").and_then(|v| v.as_bool()) {
        fp.qsa_indexer_i8 = v;
    }
    if let Some(v) = live_overrides
        .get("moe_fp16_prescaled")
        .and_then(|v| v.as_bool())
    {
        fp.moe_fp16_prescaled = v;
    }
    fp
}

fn append_runtime_config_info_metric(
    out: &mut String,
    eff: &EffectiveRuntimeConfig,
    live_overrides: &serde_json::Value,
) {
    if has_prom_type_header(out, "sm75_runtime_config_info") {
        return;
    }
    let arch = escape_prom_label(arch_label(eff.arch));
    let quant = escape_prom_label(quant_label(eff.quant));
    let kv_dtype = escape_prom_label(kv_dtype_label(eff.kv_cache_dtype));
    let ar_route_raw = live_overrides
        .get("prefill_ar_route")
        .and_then(|v| v.as_str())
        .unwrap_or_else(|| eff.prefill_ar_route.as_str());
    let ar_route = escape_prom_label(ar_route_raw);
    let hc_sp_val = live_overrides
        .get("prefill_hc_sp")
        .and_then(|v| v.as_bool())
        .unwrap_or(eff.prefill_hc_sp);
    let hc_sp = if hc_sp_val { "on" } else { "off" };
    let dual_fp16_raw = live_overrides
        .get("dual_fp16_cache")
        .and_then(|v| v.as_str())
        .unwrap_or_else(|| eff.dual_fp16_cache.as_str());
    let dual_fp16 = escape_prom_label(dual_fp16_raw);
    let skinny_val = live_overrides
        .get("skinny_moe_nvfp4")
        .and_then(|v| v.as_bool())
        .unwrap_or(eff.skinny_moe_nvfp4);
    let skinny_vec4 = if skinny_val { "1" } else { "0" };
    let beta9_fp = resolve_live_beta9_fast_paths(eff, live_overrides);
    let debug_overrides = if eff.active_debug_overrides.is_empty() {
        "0"
    } else {
        "1"
    };
    let fingerprint = escape_prom_label(&eff.config_fingerprint);
    out.push_str(&format!(
        "# HELP sm75_runtime_config_info Resolved SM75-RT effective runtime configuration info (always 1).\n\
         # TYPE sm75_runtime_config_info gauge\n\
         sm75_runtime_config_info{{arch=\"{arch}\",quant=\"{quant}\",kv_dtype=\"{kv_dtype}\",tp=\"{}\",ep=\"{}\",dcp=\"{}\",dp=\"{}\",prefill_chunk=\"{}\",ar_route=\"{ar_route}\",hc_sp=\"{hc_sp}\",dual_fp16=\"{dual_fp16}\",skinny_vec4=\"{skinny_vec4}\",fp8_half_ring=\"{}\",hc_fp16_fused=\"{}\",qsa_rev32k=\"{}\",split_index_qk=\"{}\",moe_gdn_strided=\"{}\",async_ag_i32=\"{}\",sp4_l0_ple=\"{}\",hc_int8_imma=\"{}\",prefill_ar_i8=\"{}\",qsa_indexer_i8=\"{}\",moe_fp16_prescaled=\"{}\",debug_overrides=\"{debug_overrides}\",fingerprint=\"{fingerprint}\"}} 1\n",
        eff.tp,
        eff.ep,
        eff.dcp,
        eff.dp,
        eff.prefill_chunk_tokens,
        u8::from(beta9_fp.fp8_half_ring),
        u8::from(beta9_fp.hc_fp16_fused),
        u8::from(beta9_fp.qsa_rev32k),
        u8::from(beta9_fp.split_index_qk),
        u8::from(beta9_fp.moe_gdn_strided),
        u8::from(beta9_fp.async_ag_i32),
        u8::from(beta9_fp.sp4_l0_ple),
        u8::from(beta9_fp.hc_int8_imma),
        u8::from(beta9_fp.prefill_ar_i8),
        u8::from(beta9_fp.qsa_indexer_i8),
        u8::from(beta9_fp.moe_fp16_prescaled),
    ));
}

#[derive(Debug, Clone, Serialize)]
struct HealthEffectiveConfigSummary {
    arch: String,
    quant: String,
    kv_dtype: String,
    tp: u32,
    ep: u32,
    dcp: u32,
    dp: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    preset: Option<String>,
    prefill_chunk_tokens: u32,
    prefill_ar_route: String,
    prefill_hc_sp: bool,
    dual_fp16_cache: String,
    fp8_half_ring: bool,
    skinny_moe_nvfp4: bool,
    vision_mode: String,
    spec_method: String,
    enable_prefix_caching: bool,
    disable_cuda_graph: bool,
    debug_overrides_active: bool,
}

#[derive(Debug, Clone, Serialize)]
struct HealthEndpointPayload {
    #[serde(flatten)]
    base: HealthResponse,
    config_fingerprint: String,
    effective_config: HealthEffectiveConfigSummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    tiered_kv: Option<TieredKvMetricsSnapshot>,
}

#[derive(Debug, Clone, Serialize)]
struct RuntimeConfigEndpointPayload {
    effective_config: EffectiveRuntimeConfig,
    beta9_fast_paths: PrefillFastPathFlags,
    config_fingerprint: String,
    hardware_topology: HardwareTopologyProfile,
    active_debug_overrides: Vec<DebugEnvOverride>,
    reproducible_cli_minimal: String,
    reproducible_cli_full: String,
    live_runtime_overrides: serde_json::Value,
}

const DEFAULT_MAX_BODY_BYTES: usize = sm75_core::config::DEFAULT_MAX_BODY_BYTES;
const MIN_MAX_BODY_BYTES: usize = sm75_core::config::MIN_MAX_BODY_BYTES;

fn resolved_max_body_bytes() -> usize {
    std::env::var("SM75_MAX_BODY_BYTES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n >= MIN_MAX_BODY_BYTES)
        .unwrap_or(DEFAULT_MAX_BODY_BYTES)
}

fn resolved_max_body_bytes_for_config(cfg: &Sm75Config) -> usize {
    if let Some(eff) = cfg.effective_tuning.as_ref() {
        return eff.max_body_bytes.max(MIN_MAX_BODY_BYTES);
    }
    if cfg.tuning.max_body_bytes != DEFAULT_MAX_BODY_BYTES {
        return cfg.tuning.max_body_bytes.max(MIN_MAX_BODY_BYTES);
    }
    if cfg.max_body_bytes != DEFAULT_MAX_BODY_BYTES {
        return cfg.max_body_bytes.max(MIN_MAX_BODY_BYTES);
    }
    resolved_max_body_bytes()
}

/// Parse optional `SM75_REQUEST_TIMEOUT_SECS`:
/// unset / blank / `0` / invalid -> `None` (disabled so long 1M prefills are never killed).
pub(crate) fn parse_request_timeout_secs(raw: Option<&str>) -> Option<std::time::Duration> {
    let secs = raw?.trim().parse::<u64>().ok()?;
    if secs == 0 {
        None
    } else {
        Some(std::time::Duration::from_secs(secs))
    }
}

/// Resolve the optional per-request timeout from `SM75_REQUEST_TIMEOUT_SECS`.
pub(crate) fn resolved_request_timeout() -> Option<std::time::Duration> {
    parse_request_timeout_secs(std::env::var("SM75_REQUEST_TIMEOUT_SECS").ok().as_deref())
}

/// Resolve the optional per-request timeout honoring `EffectiveRuntimeConfig.request_timeout_secs`
/// before falling back to `SM75_REQUEST_TIMEOUT_SECS` env.
pub(crate) fn resolved_request_timeout_for_config(
    cfg: &Sm75Config,
) -> Option<std::time::Duration> {
    if let Some(eff) = cfg.effective_tuning.as_ref() {
        return (eff.request_timeout_secs > 0)
            .then(|| std::time::Duration::from_secs(eff.request_timeout_secs));
    }
    if cfg.tuning.request_timeout_secs > 0 {
        return Some(std::time::Duration::from_secs(
            cfg.tuning.request_timeout_secs,
        ));
    }
    if cfg.request_timeout_secs > 0 {
        return Some(std::time::Duration::from_secs(cfg.request_timeout_secs));
    }
    resolved_request_timeout()
}

/// Compute an absolute Tokio deadline from `SM75_REQUEST_TIMEOUT_SECS`, if enabled.
pub(crate) fn resolved_request_deadline() -> Option<tokio::time::Instant> {
    let dur = resolved_request_timeout()?;
    tokio::time::Instant::now().checked_add(dur)
}

/// Compute an absolute Tokio deadline honoring `EffectiveRuntimeConfig.request_timeout_secs`.
pub(crate) fn resolved_request_deadline_for_config(
    cfg: &Sm75Config,
) -> Option<tokio::time::Instant> {
    let dur = resolved_request_timeout_for_config(cfg)?;
    tokio::time::Instant::now().checked_add(dur)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
    tracing::info!("sm75-rt HTTP server received shutdown signal; draining active requests");
}

/// Build the complete Axum 0.8 OpenAI + Anthropic + Ultra HTTP/SSE router.
pub fn build_router(state: Arc<ServerState>) -> Router {
    let max_body = resolved_max_body_bytes_for_config(state.executor.config());
    let v1 = Router::new()
        .route("/v1/models", get(models_handler))
        .route("/v1/runtime/config", get(runtime_config_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/messages", post(anthropic_messages_route))
        .route(
            "/v1/messages/count_tokens",
            post(anthropic_count_tokens_route),
        )
        .route("/v1/responses", post(create_response_handler))
        .route(
            "/v1/responses/{id}",
            get(get_response_handler).delete(delete_response_handler),
        )
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            bearer_auth_middleware,
        ));

    Router::new()
        .route("/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .route("/monitor/summary", get(monitor_summary_handler))
        .merge(v1)
        .layer(axum::extract::DefaultBodyLimit::max(max_body))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

/// Bind `addr` and serve the `sm75-server` HTTP/SSE API with graceful shutdown.
pub async fn serve(state: Arc<ServerState>, addr: SocketAddr) -> Result<()> {
    serve_with_shutdown_hook(state, addr, || {}).await
}

/// Bind `addr` and serve the `sm75-server` HTTP/SSE API, invoking `on_shutdown` immediately when
/// SIGINT/SIGTERM arrives and bounding post-signal keep-alive drain so idle sockets never stall
/// model switches for 6-15 seconds.
pub async fn serve_with_shutdown_hook<F>(
    state: Arc<ServerState>,
    addr: SocketAddr,
    on_shutdown: F,
) -> Result<()>
where
    F: FnOnce() + Send + 'static,
{
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(
        addr = %addr,
        runtime = ENGINE_RUNTIME_NAME,
        model = %state.executor.config().served_model_name,
        request_timeout_secs = ?resolved_request_timeout_for_config(state.executor.config()).map(|d| d.as_secs()),
        max_body_bytes = resolved_max_body_bytes_for_config(state.executor.config()),
        "sm75-rt HTTP server listening"
    );
    let (sig_tx, sig_rx) = tokio::sync::oneshot::channel::<()>();
    let (grace_tx, grace_rx) = tokio::sync::oneshot::channel::<()>();
    let signal_task = tokio::spawn(async move {
        shutdown_signal().await;
        on_shutdown();
        let _ = sig_tx.send(());
        let grace_ms = std::env::var("SM75_SHUTDOWN_HTTP_GRACE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(500)
            .clamp(50, 15_000);
        tokio::time::sleep(std::time::Duration::from_millis(grace_ms)).await;
        let _ = grace_tx.send(());
    });

    let server = axum::serve(listener, build_router(state)).with_graceful_shutdown(async move {
        let _ = sig_rx.await;
    });

    let res = tokio::select! {
        r = server => r,
        _ = grace_rx => {
            tracing::info!(
                "sm75-rt HTTP graceful keep-alive drain window elapsed; proceeding to engine shutdown"
            );
            Ok(())
        }
    };
    signal_task.abort();
    res?;
    Ok(())
}

async fn runtime_config_handler(State(state): State<Arc<ServerState>>) -> Response {
    let (mut eff, hw, live_runtime_overrides) = build_effective_runtime_snapshot(&state);
    let safe_overrides = redacted_debug_overrides(&eff.active_debug_overrides);
    eff.active_debug_overrides = safe_overrides.clone();
    let beta9_fast_paths = resolve_live_beta9_fast_paths(&eff, &live_runtime_overrides);
    let reproducible_cli_minimal = eff.format_reproducible_cli("sm75-rt", CliEmitMode::Minimal);
    let reproducible_cli_full = eff.format_reproducible_cli("sm75-rt", CliEmitMode::Explicit);
    let config_fingerprint = eff.config_fingerprint.clone();
    let payload = RuntimeConfigEndpointPayload {
        effective_config: eff,
        beta9_fast_paths,
        config_fingerprint,
        hardware_topology: hw,
        active_debug_overrides: safe_overrides,
        reproducible_cli_minimal,
        reproducible_cli_full,
        live_runtime_overrides,
    };
    (
        StatusCode::OK,
        [(header::CACHE_CONTROL, "no-store")],
        Json(payload),
    )
        .into_response()
}

async fn health_handler(State(state): State<Arc<ServerState>>) -> Response {
    let cfg = state.executor.config();
    let ready = state.executor.is_ready();
    let kv = state.executor.kv_stats();
    let m = state.executor.metrics();
    let dp = state.executor.dp_telemetry();
    let (eff, _hw, live_overrides) = build_effective_runtime_snapshot(&state);
    let effective_ar = live_overrides
        .get("prefill_ar_route")
        .and_then(|v| v.as_str())
        .unwrap_or_else(|| eff.prefill_ar_route.as_str())
        .to_string();
    let effective_hc_sp = live_overrides
        .get("prefill_hc_sp")
        .and_then(|v| v.as_bool())
        .unwrap_or(eff.prefill_hc_sp);
    let effective_dual_fp16 = live_overrides
        .get("dual_fp16_cache")
        .and_then(|v| v.as_str())
        .unwrap_or_else(|| eff.dual_fp16_cache.as_str())
        .to_string();
    let effective_skinny = live_overrides
        .get("skinny_moe_nvfp4")
        .and_then(|v| v.as_bool())
        .unwrap_or(eff.skinny_moe_nvfp4);
    let effective_beta9 = resolve_live_beta9_fast_paths(&eff, &live_overrides);
    let effective_prefix_caching = eff.enable_prefix_caching && cfg.enable_prefix_caching;
    let tiered = m.tiered_kv_metrics();
    let tiered_active = tiered.l2_capacity_bytes > 0
        || tiered.l2_resident_bytes > 0
        || tiered.l2_hits_total > 0
        || tiered.l2_misses_total > 0
        || tiered.l2_promotes_total > 0
        || tiered.l2_demotes_total > 0
        || tiered.l1_hot_mirrored_evictions_total > 0
        || tiered.dp_l2_cross_island_hits_total > 0
        || tiered.dp_p2p_hits_total > 0;
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        status,
        Json(HealthEndpointPayload {
            base: HealthResponse {
                status: if ready { "ok" } else { "starting" }.to_string(),
                engine_runtime: ENGINE_RUNTIME_NAME.to_string(),
                ready,
                dp_islands: dp.as_ref().map(|d| d.num_islands),
                healthy_dp_islands: dp.as_ref().map(|d| d.healthy_islands),
                gpu_to_cpu_bytes: Some(
                    kv.gpu_to_cpu_bytes
                        .max(m.cpu_kv_saved_bytes_total.load(Ordering::Relaxed)),
                ),
                cpu_to_gpu_bytes: Some(
                    kv.cpu_to_gpu_bytes
                        .max(m.cpu_kv_restored_bytes_total.load(Ordering::Relaxed)),
                ),
                prefix_cache_hits_total: Some(
                    kv.prefix_hit_tokens
                        .max(m.prefix_cache_hits_total.load(Ordering::Relaxed)),
                ),
                prefix_cache_queries_total: Some(
                    kv.prefix_query_tokens
                        .max(m.prefix_cache_queries_total.load(Ordering::Relaxed)),
                ),
                ssd_cache_enabled: Some(cfg.ssd_cache.is_enabled()),
                startup_timings: state
                    .startup_timings
                    .clone()
                    .or_else(|| m.startup_timings().and_then(|s| serde_json::to_value(s).ok())),
            },
            config_fingerprint: eff.config_fingerprint.clone(),
            effective_config: HealthEffectiveConfigSummary {
                arch: arch_label(eff.arch).to_string(),
                quant: quant_label(eff.quant).to_string(),
                kv_dtype: kv_dtype_label(eff.kv_cache_dtype).to_string(),
                tp: eff.tp,
                ep: eff.ep,
                dcp: eff.dcp,
                dp: eff.dp,
                preset: eff.preset.clone(),
                prefill_chunk_tokens: eff.prefill_chunk_tokens,
                prefill_ar_route: effective_ar,
                prefill_hc_sp: effective_hc_sp,
                dual_fp16_cache: effective_dual_fp16,
                fp8_half_ring: effective_beta9.fp8_half_ring,
                skinny_moe_nvfp4: effective_skinny,
                vision_mode: eff.vision_mode.as_str().to_string(),
                spec_method: eff.spec_method.clone(),
                enable_prefix_caching: effective_prefix_caching,
                disable_cuda_graph: eff.disable_cuda_graph,
                debug_overrides_active: !eff.active_debug_overrides.is_empty(),
            },
            tiered_kv: tiered_active.then_some(tiered),
        }),
    )
        .into_response()
}

async fn models_handler(State(state): State<Arc<ServerState>>) -> Response {
    let cfg = state.executor.config();
    let dp = state.executor.dp_telemetry();
    let has_audio = state.executor.has_audio_tower();
    let (max_images, max_videos, video_fps, video_max_frames) = state.executor.media_limits();
    let mut modalities = vec!["text".to_string()];
    if cfg.vision_enabled {
        modalities.push("image".to_string());
        if max_videos > 0 {
            modalities.push("video".to_string());
        }
    }
    if has_audio {
        modalities.push("audio".to_string());
    }
    let card = ModelCard {
        id: cfg.served_model_name.clone(),
        object: "model".to_string(),
        created: state.created_ts,
        owned_by: ENGINE_RUNTIME_NAME.to_string(),
        max_model_len: resolved_max_model_len(&state),
        engine_runtime: ENGINE_RUNTIME_NAME.to_string(),
        root: cfg.model_path.clone(),
        arch: Some(arch_label(cfg.arch).to_string()),
        quant: Some(quant_label(cfg.quant).to_string()),
        modalities,
        max_images_per_prompt: Some(max_images),
        max_videos_per_prompt: Some(max_videos),
        video_fps: Some(video_fps),
        video_max_frames: Some(video_max_frames),
        dp_islands: dp.as_ref().map(|d| d.num_islands),
        spec_method: Some(cfg.spec_mode.method_name().to_string()),
    };
    (
        StatusCode::OK,
        Json(ModelsListResponse {
            object: "list".to_string(),
            data: vec![card],
        }),
    )
        .into_response()
}

async fn metrics_handler(State(state): State<Arc<ServerState>>) -> Response {
    let cfg = state.executor.config();
    let metrics = state.executor.metrics();
    let (ctx, kv, dp) = build_metrics_render_context(&state);
    // Sync live executor SSD telemetry into `EngineMetrics` BEFORE `render_prometheus_v3`
    // renders all 7 `sm75_ssd_kv_*` families from those atomics (prevents zeroed scrapes).
    let ssd = if let Some(snap) = state.executor.ssd_kv_telemetry() {
        metrics.record_ssd_kv_metrics(&sm75_core::metrics::SsdKvMetricsSnapshot {
            used_bytes: snap.used_bytes,
            quota_bytes: snap.quota_bytes,
            restore_bytes_total: snap.restore_bytes_total,
            last_restore_mib_per_s: snap.last_restore_mib_per_s,
            hit_tokens_total: snap.hit_tokens_total,
            skipped_quota_total: snap.skipped_quota_total,
            d2_defer_timeouts_total: snap.d2_defer_timeouts_total,
        });
        snap
    } else {
        let existing = metrics.ssd_kv_metrics();
        let quota_bytes = if cfg.ssd_cache.is_enabled() && existing.quota_bytes == 0 {
            let q = cfg.ssd_cache.quota_bytes();
            metrics.record_ssd_kv_metrics(&sm75_core::metrics::SsdKvMetricsSnapshot {
                quota_bytes: q,
                ..existing
            });
            q
        } else {
            existing.quota_bytes
        };
        SsdKvTelemetrySnapshot {
            used_bytes: existing.used_bytes,
            quota_bytes,
            restore_bytes_total: existing.restore_bytes_total,
            last_restore_mib_per_s: existing.last_restore_mib_per_s,
            hit_tokens_total: existing.hit_tokens_total,
            skipped_quota_total: existing.skipped_quota_total,
            d2_defer_timeouts_total: existing.d2_defer_timeouts_total,
        }
    };
    let mut body = metrics.render_prometheus_v3(&cfg.served_model_name, &ctx);
    append_extra_prometheus_metrics(
        &mut body,
        &cfg.served_model_name,
        &metrics,
        &kv,
        &ssd,
        dp.as_ref(),
        cfg.topology.dp.max(1) as usize,
        ctx.ready,
    );
    let (eff, _hw, live_overrides) = build_effective_runtime_snapshot(&state);
    append_runtime_config_info_metric(&mut body, &eff, &live_overrides);
    (
        StatusCode::OK,
        [
            (
                header::CONTENT_TYPE,
                "text/plain; version=0.0.4; charset=utf-8",
            ),
            (header::CACHE_CONTROL, "no-store"),
        ],
        body,
    )
        .into_response()
}

async fn monitor_summary_handler(State(state): State<Arc<ServerState>>) -> Response {
    let cfg = state.executor.config();
    let (ctx, _, _) = build_metrics_render_context(&state);
    let summary = state
        .executor
        .metrics()
        .monitor_summary(&cfg.served_model_name, &ctx);
    (
        StatusCode::OK,
        [(header::CACHE_CONTROL, "no-store")],
        Json(summary),
    )
        .into_response()
}

pub(crate) fn parsed_delta_to_chat_delta(delta: &ParsedDelta, role: Option<String>) -> ChatDelta {
    let tool_calls = if delta.tool_calls.is_empty() {
        None
    } else {
        Some(
            delta
                .tool_calls
                .iter()
                .map(|tc| ApiToolCallChunk {
                    index: tc.index,
                    id: tc.id.clone(),
                    r#type: tc.r#type.clone(),
                    function: ApiFunctionCallDelta {
                        name: tc.name.clone(),
                        arguments: tc.arguments.clone(),
                    },
                })
                .collect(),
        )
    };
    ChatDelta {
        role,
        content: delta.content.clone().filter(|s| !s.is_empty()),
        reasoning_content: delta.reasoning_content.clone().filter(|s| !s.is_empty()),
        tool_calls,
    }
}

pub(crate) fn find_stop_cut(accumulated: &str, stop_strings: &[String]) -> Option<usize> {
    let mut earliest: Option<usize> = None;
    for stop in stop_strings {
        if stop.is_empty() {
            continue;
        }
        if let Some(pos) = accumulated.find(stop.as_str()) {
            earliest = Some(earliest.map_or(pos, |cur| cur.min(pos)));
        }
    }
    earliest
}

const BLOCKING_ENCODE_THRESHOLD_BYTES: usize = 4096;

fn estimate_chat_prompt_bytes(messages: &[ChatMessage], tools: &[ToolDefinition]) -> usize {
    let mut total = 0usize;
    for m in messages {
        total += m.role.len();
        if let Some(rc) = &m.reasoning_content {
            total += rc.len();
        }
        for part in &m.content {
            if let ContentPart::Text(t) = part {
                total += t.len();
            }
        }
        for tc in &m.tool_calls {
            total += tc.name.len() + 32;
        }
    }
    for tool in tools {
        total += tool.function.name.len();
        if let Some(desc) = &tool.function.description {
            total += desc.len();
        }
        total += 64;
    }
    total
}

pub(crate) async fn encode_chat_prompt(
    state: &Arc<ServerState>,
    arch: ModelArch,
    messages: Vec<ChatMessage>,
    enc_opts: ChatEncodingOptions,
) -> Result<EncodedChatPrompt> {
    encode_chat_prompt_with_response_format(state, arch, messages, enc_opts, None).await
}

pub(crate) async fn encode_chat_prompt_with_response_format(
    state: &Arc<ServerState>,
    arch: ModelArch,
    messages: Vec<ChatMessage>,
    enc_opts: ChatEncodingOptions,
    response_format: Option<serde_json::Value>,
) -> Result<EncodedChatPrompt> {
    if estimate_chat_prompt_bytes(&messages, &enc_opts.tools) < BLOCKING_ENCODE_THRESHOLD_BYTES {
        return match arch {
            ModelArch::Qwen4Moe35BA3B => {
                Qwen4ChatEncoder::new(&state.tokenizer).encode(&messages, &enc_opts)
            }
            ModelArch::Qwen38Dense27B => {
                state.template.encode(&state.tokenizer, &messages, &enc_opts)
            }
            ModelArch::MuseGlimmer15_30B => MuseGlimmerChatTemplate::new()
                .with_response_format(response_format)
                .encode(&state.tokenizer, &messages, &enc_opts),
        };
    }
    let tokenizer = Arc::clone(&state.tokenizer);
    let template = matches!(arch, ModelArch::Qwen38Dense27B).then(|| state.template.clone());
    tokio::task::spawn_blocking(move || match arch {
        ModelArch::Qwen4Moe35BA3B => {
            Qwen4ChatEncoder::new(&tokenizer).encode(&messages, &enc_opts)
        }
        ModelArch::Qwen38Dense27B => {
            let tpl = template.expect("Qwen38 template cloned for blocking encode");
            tpl.encode(&tokenizer, &messages, &enc_opts)
        }
        ModelArch::MuseGlimmer15_30B => MuseGlimmerChatTemplate::new()
            .with_response_format(response_format)
            .encode(&tokenizer, &messages, &enc_opts),
    })
    .await
    .map_err(|e| Sm75Error::Internal(format!("chat tokenization task failed: {e}")))?
}

async fn chat_completions_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    if req.messages.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must not be empty",
        );
    }
    if let Err(msg) = req.validate_penalties() {
        return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
    }

    let cfg = state.executor.config();
    let max_images = (cfg.max_images_per_prompt as usize).min(MAX_IMAGES_PER_PROMPT);
    let (collected_media, audio_count) = match collect_chat_media_items(&req.messages) {
        Ok(pair) => pair,
        Err(e) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                e.to_string(),
            );
        }
    };

    let decoded_media = match decode_collected_media(
        &state,
        collected_media,
        audio_count,
        req.effective_video_fps_override(),
        req.effective_video_max_frames_override(),
    )
    .await
    {
        Ok(bundle) => bundle,
        Err(e) => match classify_execution_error(e) {
            ExecutionErrorDisposition::RetryableCapacity {
                message,
                retry_after_secs,
            } => return capacity_unavailable_response(message, retry_after_secs),
            ExecutionErrorDisposition::Internal(msg) => {
                return error_response(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg);
            }
            ExecutionErrorDisposition::InvalidRequest(msg) => {
                return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
            }
        },
    };
    let DecodedMediaBundle {
        images,
        media,
        mm_block_hashes,
        image_token_counts,
        video_frame_token_counts,
    } = decoded_media;

    let messages = build_chat_messages(
        &req.messages,
        &image_token_counts,
        &video_frame_token_counts,
        DEFAULT_IMAGE_TOKENS_FALLBACK,
    );

    let arch = cfg.arch;
    let enable_thinking = req.effective_enable_thinking();
    let preserve_thinking = req.effective_preserve_thinking();
    let thinking_budget = req.effective_thinking_budget();
    let reasoning_effort = req.effective_reasoning_effort_for_arch(arch);
    let tools: Vec<ToolDefinition> = req.tools.clone().unwrap_or_default();
    let tool_choice = match ToolChoiceSpec::from_openai(req.tool_choice.as_ref()) {
        Ok(tc) => tc,
        Err(e) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                e.to_string(),
            );
        }
    };
    let first_tool_name = match &tool_choice {
        ToolChoiceSpec::Function(name) => Some(name.clone()),
        ToolChoiceSpec::None => None,
        _ => tools.first().map(|t| t.function.name.clone()),
    };
    let has_tools = !tools.is_empty() && !matches!(tool_choice, ToolChoiceSpec::None);

    let enc_opts = ChatEncodingOptions {
        enable_thinking,
        preserve_thinking,
        thinking_token_budget: thinking_budget,
        reasoning_effort,
        add_generation_prompt: true,
        prefill_think_open: false,
        tools: tools.clone(),
        max_images_per_prompt: max_images,
        default_image_tokens: DEFAULT_IMAGE_TOKENS_FALLBACK,
    };

    let response_format_json = if arch == ModelArch::MuseGlimmer15_30B {
        req.response_format
            .as_ref()
            .and_then(|rf| serde_json::to_value(rf).ok())
    } else {
        None
    };
    let encoded =
        match encode_chat_prompt_with_response_format(&state, arch, messages, enc_opts, response_format_json)
            .await
        {
        Ok(e) => e,
        Err(e) => match classify_execution_error(e) {
            ExecutionErrorDisposition::RetryableCapacity {
                message,
                retry_after_secs,
            } => return capacity_unavailable_response(message, retry_after_secs),
            ExecutionErrorDisposition::Internal(msg) => {
                return error_response(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg);
            }
            ExecutionErrorDisposition::InvalidRequest(msg) => {
                return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
            }
        },
    };

    let stop_strings = req
        .stop
        .clone()
        .map(|s| s.into_vec())
        .unwrap_or_default();
    let (want_logprobs, top_logprobs) = resolve_logprobs_params(req.logprobs, req.top_logprobs);
    // Determine whether the final generation-prompt turn left `<think>` unclosed (works for
    // both Qwen4's `<think>` tail and Qwen3.8 HF `chat_template.jinja` templates, including
    // checkpoints where `<think>`/`</think>` have `"special": false` in `tokenizer.json`).
    // Muse-Glimmer prompts end at `<|start|>assistant` and never pre-open `<think>`.
    let prompt_opened_think = if arch == ModelArch::MuseGlimmer15_30B {
        false
    } else {
        prompt_tail_opened_think(&encoded.token_ids, &state.tokenizer)
    };
    let initial_muse_content =
        prompt_tail_is_muse_content(arch, &encoded.token_ids, &state.tokenizer);

    let prepared_constraints = match resolve_request_constraints_for_parser(
        req.response_format.as_ref(),
        &tools,
        &tool_choice,
        req.parallel_tool_calls,
        prompt_opened_think,
        state.tokenizer.vocab_size(),
        state.parser_kind,
    ) {
        Ok(p) => p,
        Err(e) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                e.to_string(),
            );
        }
    };
    let compiled_grammar = if prepared_constraints.is_active() {
        let compiled = match state.compile_grammar_constraint(&prepared_constraints) {
            Ok(c) => c,
            Err(e) => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    e.to_string(),
                );
            }
        };
        tracing::debug!(
            grammar = ?prepared_constraints.grammar_spec.as_ref().map(|g| g.kind_name()),
            single_tool_stop = prepared_constraints.single_tool_stop,
            "prepared OpenAI grammar constraints"
        );
        compiled.map(|c| {
            crate::executor::adapt_compiled_grammar(c, Arc::clone(&state.tokenizer))
        })
    } else {
        None
    };

    let stop_token_ids = if req.ignore_eos.unwrap_or(false) {
        Vec::new()
    } else {
        state.tokenizer.special_tokens().default_stop_token_ids()
    };
    let prompt_tokens_est = encoded.token_ids.len() as u32;
    let max_tokens = match try_resolve_effective_max_tokens(
        req.requested_max_tokens(),
        resolved_max_model_len(&state),
        prompt_tokens_est,
    ) {
        Ok(m) => m,
        Err(msg) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };
    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(state.default_gen.temperature),
        top_p: req.top_p.unwrap_or(state.default_gen.top_p),
        top_k: req.top_k.unwrap_or(state.default_gen.top_k),
        min_p: req.min_p.unwrap_or(0.0),
        repetition_penalty: req
            .repetition_penalty
            .unwrap_or(state.default_gen.repetition_penalty),
        max_tokens,
        stop_token_ids,
        stop_strings: stop_strings.clone(),
        seed: req.seed,
        thinking_token_budget: thinking_budget,
        logprobs: want_logprobs,
        top_logprobs,
    };

    let short_id = Uuid::new_v4().simple().to_string();
    let completion_id = format!("chatcmpl-{}", &short_id[..24]);
    let call_prefix = format!("call_{}", &short_id[..8]);
    log_unsupported_additive_penalties(
        &completion_id,
        req.frequency_penalty,
        req.presence_penalty,
    );
    let model_name = req
        .model
        .clone()
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| cfg.served_model_name.clone());
    let created = now_unix_secs();
    let stream_mode = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .map(|o| o.include_usage)
        .unwrap_or(false);

    let prompt_len_est = encoded.token_ids.len() as u64;
    let exec_req = ExecutionRequest {
        request_id: completion_id.clone(),
        prompt_token_ids: encoded.token_ids,
        sampling,
        images,
        media,
        mm_block_hashes,
        vision_token_positions: encoded.vision_token_positions,
        enable_thinking,
        has_tools,
        first_tool_name,
    };

    let submitted_at = Instant::now();
    let mut token_rx = match state
        .executor
        .submit_with_grammar(exec_req, compiled_grammar)
    {
        Ok(rx) => rx,
        Err(e) => match handle_submit_error(&completion_id, e) {
            ExecutionErrorDisposition::RetryableCapacity {
                message,
                retry_after_secs,
            } => return capacity_unavailable_response(message, retry_after_secs),
            ExecutionErrorDisposition::InvalidRequest(msg) => {
                return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
            }
            ExecutionErrorDisposition::Internal(msg) => {
                return error_response(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg);
            }
        },
    };
    let mut telemetry = RequestTelemetryObserver::with_submitted_at(
        state.executor.metrics(),
        submitted_at,
        prompt_len_est,
    );

    let deadline = resolved_request_deadline_for_config(state.executor.config());
    let tc_opts = toolcall_parser_options_for_config(state.executor.config());
    if stream_mode {
        let (sse_tx, sse_rx) =
            mpsc::channel::<std::result::Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);
        let ctx = ChatSseStreamCtx {
            completion_id,
            call_prefix,
            model_name,
            created,
            include_usage,
            want_logprobs,
            enable_thinking,
            prompt_opened_think,
            initial_muse_content,
            stop_strings,
            tools,
            has_tools,
            parser_kind: state.parser_kind,
            toolcall_options: tc_opts,
            tokenizer: Arc::clone(&state.tokenizer),
            executor: Arc::clone(&state.executor),
            deadline,
        };
        tokio::spawn(drive_chat_completion_sse(ctx, token_rx, sse_tx, telemetry));

        let stream = futures::stream::unfold(sse_rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        return sse_response_with_headers(Sse::new(stream).keep_alive(KeepAlive::default()));
    }

    // Non-streaming JSON response (RAII guard cancels GPU compute if client disconnects)
    let mut cancel_guard = CancelOnDrop::new(Arc::clone(&state.executor), completion_id.clone());
    let sp = state.tokenizer.special_tokens();
    let mut inc = state.tokenizer.streaming_decoder(false);
    let mut parser = StreamOutputParser::new_with_options(state.parser_kind, tools, tc_opts)
        .with_special_tokens(sp)
        .with_thinking_parsing(enable_thinking || prompt_opened_think)
        .with_tool_parsing(has_tools)
        .with_initial_thinking(prompt_opened_think)
        .with_call_id_prefix(call_prefix);
    if initial_muse_content {
        parser = parser.with_initial_muse_content(true);
    }
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls_out: Vec<ApiToolCall> = Vec::new();
    let mut logprobs_content: Vec<ChatTokenLogprob> = Vec::new();
    let mut prompt_tokens = 0u32;
    let mut completion_tokens = 0u32;
    let mut cached_tokens = 0u32;
    let mut outcome = StreamOutcomeTracker::new();

    loop {
        let td = match recv_delta_with_deadline(&mut token_rx, deadline).await {
            Ok(Some(td)) => td,
            Ok(None) => break,
            Err(()) => {
                cancel_guard.cancel_now();
                telemetry.abort();
                return error_response_with_code(
                    StatusCode::GATEWAY_TIMEOUT,
                    "timeout_error",
                    "request_timeout",
                    "request exceeded configured SM75_REQUEST_TIMEOUT_SECS timeout",
                );
            }
        };
        telemetry.on_delta(&td);
        prompt_tokens = td.prompt_tokens;
        completion_tokens = td.completion_tokens;
        cached_tokens = td.cached_tokens;

        if want_logprobs && !td.token_logprobs.is_empty() {
            logprobs_content.extend(build_chat_token_logprobs(
                &state.tokenizer,
                &td.token_logprobs,
            ));
        }

        let mut parsed = ParsedDelta::default();
        for &tid in &td.token_ids {
            if !is_stripped_control_token(sp, tid) {
                let piece = inc.push_token(tid);
                merge_parsed_delta(&mut parsed, parser.push_token(tid, &piece));
            }
        }
        if td.finished {
            outcome.record_finished(td.finish_reason.clone());
            if !matches!(outcome.finalize(), StreamTermination::Finished { .. }) {
                break;
            }
            let tail_str = inc.finish();
            if !tail_str.is_empty() {
                merge_parsed_delta(&mut parsed, parser.push_text(&tail_str));
            }
            merge_parsed_delta(&mut parsed, parser.finish());
        }
        if let Some(c) = parsed.content {
            content.push_str(&c);
        }
        if let Some(r) = parsed.reasoning_content {
            reasoning.push_str(&r);
        }
        if !stop_strings.is_empty() {
            if let Some(cut) = find_stop_cut(&content, &stop_strings) {
                content.truncate(cut);
                outcome.record_stop_string();
                cancel_guard.cancel_now();
                break;
            }
        }
        for tc in parsed.tool_calls {
            tool_calls_out.push(ApiToolCall {
                id: tc.id.unwrap_or_else(|| format!("call_{}", tc.index)),
                r#type: tc.r#type.unwrap_or_else(|| "function".to_string()),
                function: ApiFunctionCall {
                    name: tc.name.unwrap_or_default(),
                    arguments: tc.arguments,
                },
            });
        }
        if td.finished {
            break;
        }
    }
    let finish_reason = match outcome.finalize() {
        StreamTermination::Finished { finish_reason } => finish_reason,
        StreamTermination::Error {
            code,
            err_type,
            message,
        } => {
            cancel_guard.cancel_now();
            telemetry.abort();
            return error_response_with_code(
                StatusCode::INTERNAL_SERVER_ERROR,
                err_type,
                code,
                message,
            );
        }
        StreamTermination::Cancelled { message } => {
            cancel_guard.cancel_now();
            telemetry.abort();
            return error_response_with_code(
                StatusCode::INTERNAL_SERVER_ERROR,
                "request_cancelled",
                "request_cancelled",
                message,
            );
        }
    };
    cancel_guard.disarm();
    telemetry.finish();

    let final_reason = resolve_chat_final_reason(!tool_calls_out.is_empty(), finish_reason);
    let choice_logprobs = if want_logprobs && !logprobs_content.is_empty() {
        Some(ChatLogprobs {
            content: logprobs_content,
        })
    } else {
        None
    };

    let resp = ChatCompletionResponse {
        id: completion_id,
        object: "chat.completion".to_string(),
        created,
        model: model_name,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessageOut {
                role: "assistant".to_string(),
                content: if content.is_empty() && !tool_calls_out.is_empty() {
                    None
                } else {
                    Some(content)
                },
                reasoning_content: if reasoning.is_empty() {
                    None
                } else {
                    Some(reasoning)
                },
                tool_calls: if tool_calls_out.is_empty() {
                    None
                } else {
                    Some(tool_calls_out)
                },
            },
            logprobs: choice_logprobs,
            finish_reason: Some(final_reason),
        }],
        usage: UsageInfo {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
        },
    };
    (StatusCode::OK, Json(resp)).into_response()
}

pub(crate) fn merge_parsed_delta(dst: &mut ParsedDelta, src: ParsedDelta) {
    if let Some(c) = src.content {
        if !c.is_empty() {
            dst.content.get_or_insert_with(String::new).push_str(&c);
        }
    }
    if let Some(r) = src.reasoning_content {
        if !r.is_empty() {
            dst.reasoning_content
                .get_or_insert_with(String::new)
                .push_str(&r);
        }
    }
    dst.tool_calls.extend(src.tool_calls);
}

async fn completions_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    if let Err(msg) = req.validate_penalties() {
        return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
    }
    let cfg = state.executor.config();
    let prompt_str = req.prompt.into_string();
    let prompt_token_ids = if prompt_str.len() < BLOCKING_ENCODE_THRESHOLD_BYTES {
        state.tokenizer.encode_ordinary(&prompt_str)
    } else {
        let tokenizer = Arc::clone(&state.tokenizer);
        match tokio::task::spawn_blocking(move || tokenizer.encode_ordinary(&prompt_str)).await {
            Ok(ids) => ids,
            Err(e) => {
                return error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    format!("completion tokenization task failed: {e}"),
                );
            }
        }
    };
    let stop_strings = req.stop.map(|s| s.into_vec()).unwrap_or_default();
    let prompt_tokens_est = prompt_token_ids.len() as u32;
    let max_tokens = match try_resolve_effective_max_tokens(
        req.max_tokens,
        resolved_max_model_len(&state),
        prompt_tokens_est,
    ) {
        Ok(m) => m,
        Err(msg) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };

    let sampling = SamplingParams {
        temperature: req.temperature.unwrap_or(state.default_gen.temperature),
        top_p: req.top_p.unwrap_or(state.default_gen.top_p),
        top_k: req.top_k.unwrap_or(state.default_gen.top_k),
        min_p: req.min_p.unwrap_or(0.0),
        repetition_penalty: req
            .repetition_penalty
            .unwrap_or(state.default_gen.repetition_penalty),
        max_tokens,
        stop_token_ids: state.tokenizer.special_tokens().default_stop_token_ids(),
        stop_strings: stop_strings.clone(),
        seed: req.seed,
        thinking_token_budget: None,
        logprobs: false,
        top_logprobs: 0,
    };

    let short_id = Uuid::new_v4().simple().to_string();
    let completion_id = format!("cmpl-{}", &short_id[..24]);
    log_unsupported_additive_penalties(
        &completion_id,
        req.frequency_penalty,
        req.presence_penalty,
    );
    let model_name = req
        .model
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| cfg.served_model_name.clone());
    let created = now_unix_secs();
    let stream_mode = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .map(|o| o.include_usage)
        .unwrap_or(false);

    let prompt_len_est = prompt_token_ids.len() as u64;
    let exec_req = ExecutionRequest {
        request_id: completion_id.clone(),
        prompt_token_ids,
        sampling,
        images: Vec::new(),
        media: Vec::new(),
        mm_block_hashes: Vec::new(),
        vision_token_positions: Vec::new(),
        enable_thinking: false,
        has_tools: false,
        first_tool_name: None,
    };

    let submitted_at = Instant::now();
    let mut token_rx = match state.executor.submit(exec_req) {
        Ok(rx) => rx,
        Err(e) => match handle_submit_error(&completion_id, e) {
            ExecutionErrorDisposition::RetryableCapacity {
                message,
                retry_after_secs,
            } => return capacity_unavailable_response(message, retry_after_secs),
            ExecutionErrorDisposition::InvalidRequest(msg) => {
                return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
            }
            ExecutionErrorDisposition::Internal(msg) => {
                return error_response(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg);
            }
        },
    };
    let mut telemetry = RequestTelemetryObserver::with_submitted_at(
        state.executor.metrics(),
        submitted_at,
        prompt_len_est,
    );

    let deadline = resolved_request_deadline_for_config(state.executor.config());
    if stream_mode {
        let (sse_tx, sse_rx) =
            mpsc::channel::<std::result::Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);
        let ctx = TextSseStreamCtx {
            completion_id,
            model_name,
            created,
            include_usage,
            stop_strings,
            tokenizer: Arc::clone(&state.tokenizer),
            executor: Arc::clone(&state.executor),
            deadline,
        };
        tokio::spawn(drive_text_completion_sse(ctx, token_rx, sse_tx, telemetry));

        let stream = futures::stream::unfold(sse_rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        return sse_response_with_headers(Sse::new(stream).keep_alive(KeepAlive::default()));
    }

    // Non-streaming JSON response (RAII guard cancels GPU compute if client disconnects)
    let mut cancel_guard = CancelOnDrop::new(Arc::clone(&state.executor), completion_id.clone());
    let mut inc = state.tokenizer.streaming_decoder(true);
    let mut text = String::new();
    let mut prompt_tokens = 0u32;
    let mut completion_tokens = 0u32;
    let mut cached_tokens = 0u32;
    let mut outcome = StreamOutcomeTracker::new();

    loop {
        let td = match recv_delta_with_deadline(&mut token_rx, deadline).await {
            Ok(Some(td)) => td,
            Ok(None) => break,
            Err(()) => {
                cancel_guard.cancel_now();
                telemetry.abort();
                return error_response_with_code(
                    StatusCode::GATEWAY_TIMEOUT,
                    "timeout_error",
                    "request_timeout",
                    "request exceeded configured SM75_REQUEST_TIMEOUT_SECS timeout",
                );
            }
        };
        telemetry.on_delta(&td);
        prompt_tokens = td.prompt_tokens;
        completion_tokens = td.completion_tokens;
        cached_tokens = td.cached_tokens;
        let mut piece = inc.push_tokens(&td.token_ids);
        if td.finished {
            outcome.record_finished(td.finish_reason.clone());
            if !matches!(outcome.finalize(), StreamTermination::Finished { .. }) {
                break;
            }
            piece.push_str(&inc.finish());
        }
        text.push_str(&piece);
        if !stop_strings.is_empty() {
            if let Some(cut) = find_stop_cut(&text, &stop_strings) {
                text.truncate(cut);
                outcome.record_stop_string();
                cancel_guard.cancel_now();
                break;
            }
        }
        if td.finished {
            break;
        }
    }
    let finish_reason = match outcome.finalize() {
        StreamTermination::Finished { finish_reason } => finish_reason,
        StreamTermination::Error {
            code,
            err_type,
            message,
        } => {
            cancel_guard.cancel_now();
            telemetry.abort();
            return error_response_with_code(
                StatusCode::INTERNAL_SERVER_ERROR,
                err_type,
                code,
                message,
            );
        }
        StreamTermination::Cancelled { message } => {
            cancel_guard.cancel_now();
            telemetry.abort();
            return error_response_with_code(
                StatusCode::INTERNAL_SERVER_ERROR,
                "request_cancelled",
                "request_cancelled",
                message,
            );
        }
    };
    cancel_guard.disarm();
    telemetry.finish();

    let resp = CompletionResponse {
        id: completion_id,
        object: "text_completion".to_string(),
        created,
        model: model_name,
        choices: vec![CompletionChoice {
            index: 0,
            text,
            finish_reason: Some(finish_reason),
        }],
        usage: UsageInfo {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
        },
    };
    (StatusCode::OK, Json(resp)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_policy::decode_fallback_image_source;
    use sm75_core::EngineHandle;
    use sm75_tokenizer::decode_base64;

    #[test]
    fn resolve_logprobs_params_respects_explicit_false_and_zero() {
        assert_eq!(resolve_logprobs_params(Some(false), Some(0)), (false, 0));
        assert_eq!(resolve_logprobs_params(Some(false), Some(5)), (false, 0));
        assert_eq!(resolve_logprobs_params(Some(false), None), (false, 0));
        assert_eq!(resolve_logprobs_params(None, Some(0)), (false, 0));
        assert_eq!(resolve_logprobs_params(None, None), (false, 0));
        assert_eq!(resolve_logprobs_params(None, Some(5)), (true, 5));
        assert_eq!(resolve_logprobs_params(None, Some(99)), (true, 20));
        assert_eq!(resolve_logprobs_params(Some(true), None), (true, 0));
        assert_eq!(resolve_logprobs_params(Some(true), Some(5)), (true, 5));
        assert_eq!(resolve_logprobs_params(Some(true), Some(25)), (true, 20));
    }

    #[tokio::test]
    async fn encode_chat_prompt_matches_inline_and_spawn_blocking_paths() {
        let cfg = sm75_core::Sm75Config::default();
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(crate::executor::EchoMockExecutor::new(cfg, Arc::clone(&tok)));
        let state = Arc::new(ServerState::new(exec, Arc::clone(&tok)));

        let small_msgs = vec![ChatMessage::user("hello sm75-rt")];
        assert!(estimate_chat_prompt_bytes(&small_msgs, &[]) < BLOCKING_ENCODE_THRESHOLD_BYTES);
        let opts = ChatEncodingOptions::default();
        let small_got = encode_chat_prompt(&state, ModelArch::Qwen4Moe35BA3B, small_msgs.clone(), opts.clone())
            .await
            .unwrap();
        let small_exp = Qwen4ChatEncoder::new(&tok).encode(&small_msgs, &opts).unwrap();
        assert_eq!(small_got.token_ids, small_exp.token_ids);

        let large_text = "large prompt segment 中文 🚀 ".repeat(250);
        let large_msgs = vec![ChatMessage::user(large_text)];
        assert!(estimate_chat_prompt_bytes(&large_msgs, &[]) >= BLOCKING_ENCODE_THRESHOLD_BYTES);
        for arch in [
            ModelArch::Qwen4Moe35BA3B,
            ModelArch::Qwen38Dense27B,
            ModelArch::MuseGlimmer15_30B,
        ] {
            let got = encode_chat_prompt(&state, arch, large_msgs.clone(), opts.clone())
                .await
                .unwrap();
            let exp = match arch {
                ModelArch::Qwen4Moe35BA3B => {
                    Qwen4ChatEncoder::new(&tok).encode(&large_msgs, &opts).unwrap()
                }
                ModelArch::Qwen38Dense27B => state.template.encode(&tok, &large_msgs, &opts).unwrap(),
                ModelArch::MuseGlimmer15_30B => MuseGlimmerChatTemplate::new()
                    .encode(&tok, &large_msgs, &opts)
                    .unwrap(),
            };
            assert_eq!(got.token_ids, exp.token_ids);
            assert_eq!(got.vision_token_positions, exp.vision_token_positions);
        }

        // Verify Muse response_format JSON schema injection, <think> guard, arch label, and control stripping.
        assert_eq!(arch_label(ModelArch::MuseGlimmer15_30B), "muse_glimmer_1_5_30b");
        let muse_tok = Arc::new(Sm75Tokenizer::fallback_muse());
        let muse_sp = muse_tok.special_tokens();
        assert!(!is_stripped_control_token(muse_sp, 0));
        assert!(!is_stripped_control_token(muse_sp, sm75_tokenizer::MUSE_EOT_ID));
        assert!(!is_stripped_control_token(muse_sp, sm75_tokenizer::MUSE_ATEM_EOT_ID));
        assert!(is_stripped_control_token(muse_sp, sm75_tokenizer::MUSE_BOS_ID));
        assert!(is_stripped_control_token(muse_sp, sm75_tokenizer::MUSE_IMAGE_START_ID));
        assert!(is_stripped_control_token(muse_sp, sm75_tokenizer::MUSE_IMAGE_END_ID));
        assert!(is_stripped_control_token(muse_sp, sm75_tokenizer::MUSE_IMAGE_ID));
        assert_eq!(
            muse_sp.default_stop_token_ids(),
            vec![sm75_tokenizer::MUSE_EOT_ID, sm75_tokenizer::MUSE_ATEM_EOT_ID]
        );

        // Verify prompt_tail_is_muse_content detects trailing `<|message|>` (sp.msg_sep) only for Muse.
        let hf_msg_sep_json = r#"{
            "added_tokens": [
                {"id": 200000, "content": "<|begin_of_text|>", "special": true},
                {"id": 200001, "content": "<|eot|>", "special": true},
                {"id": 200002, "content": "<|start|>", "special": true},
                {"id": 200003, "content": "<|message|>", "special": true},
                {"id": 200008, "content": "<|end_of_text|>", "special": true},
                {"id": 200080, "content": "<|image_start|>", "special": true},
                {"id": 200081, "content": "<|image_end|>", "special": true},
                {"id": 200092, "content": "<|patch|>", "special": true}
            ],
            "model": {"vocab": {"a": 1}, "merges": []}
        }"#;
        let muse_sp_tok = Sm75Tokenizer::from_tokenizer_json_str(hf_msg_sep_json).unwrap();
        assert_eq!(muse_sp_tok.special_tokens().msg_sep, Some(200_003));
        assert!(prompt_tail_is_muse_content(
            ModelArch::MuseGlimmer15_30B,
            &[200_002, 1, 200_003],
            &muse_sp_tok
        ));
        assert!(!prompt_tail_is_muse_content(
            ModelArch::MuseGlimmer15_30B,
            &[200_002, 1],
            &muse_sp_tok
        ));
        assert!(!prompt_tail_is_muse_content(
            ModelArch::Qwen4Moe35BA3B,
            &[200_002, 1, 200_003],
            &muse_sp_tok
        ));

        let muse_cfg = sm75_core::Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            ..Default::default()
        };
        let muse_exec = Arc::new(crate::executor::EchoMockExecutor::new(
            muse_cfg,
            Arc::clone(&muse_tok),
        ));
        let muse_state = Arc::new(ServerState::new(muse_exec, Arc::clone(&muse_tok)));
        assert_eq!(muse_state.parser_kind, ParserKind::MuseGlimmer);

        let rf_json = serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "out",
                "schema": {"type": "object", "properties": {"answer": {"type": "string"}}}
            }
        });
        let muse_opts = ChatEncodingOptions {
            reasoning_effort: Some("medium".to_string()),
            ..Default::default()
        };
        let mm_msgs = vec![ChatMessage::user_parts(vec![
            ContentPart::Text("describe".to_string()),
            ContentPart::Image {
                num_visual_tokens: 3,
            },
        ])];
        let muse_enc = encode_chat_prompt_with_response_format(
            &muse_state,
            ModelArch::MuseGlimmer15_30B,
            mm_msgs,
            muse_opts,
            Some(rf_json),
        )
        .await
        .unwrap();
        assert!(!prompt_tail_opened_think(&muse_enc.token_ids, &muse_tok));
        assert_eq!(muse_enc.image_count, 1);
        assert_eq!(muse_enc.vision_token_positions.len(), 3);
        for &pos in &muse_enc.vision_token_positions {
            assert_eq!(muse_enc.token_ids[pos as usize], sm75_tokenizer::MUSE_IMAGE_ID);
        }
        let muse_decoded = muse_tok.decode(&muse_enc.token_ids, false);
        assert!(muse_decoded.contains("Reasoning strength: 32."));
        assert!(muse_decoded.contains("adhere to the following json schema"));
        assert!(muse_decoded.ends_with("<|start|>assistant"));
    }

    #[test]
    fn utf8_chinese_image_path_does_not_panic() {
        // Must NOT panic on multi-byte UTF-8 boundary indices 5, 7, 10!
        let err_rel = decode_fallback_image_source("测试.png").unwrap_err();
        assert!(err_rel.to_string().contains("测试.png"));

        let err_file_url = decode_fallback_image_source("file://测试/图片.png").unwrap_err();
        assert!(err_file_url.to_string().contains("测试"));

        let tmp_path = std::env::temp_dir().join(format!(
            "sm75_测试_{}.png",
            std::process::id()
        ));
        let png_1x1 = decode_base64(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
        )
        .unwrap();
        std::fs::write(&tmp_path, &png_1x1).unwrap();
        let path_str = tmp_path.to_string_lossy().to_string();
        let decoded = decode_fallback_image_source(&path_str).unwrap();
        assert_eq!((decoded.width, decoded.height), (1, 1));
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn prompt_tail_opened_think_handles_qwen4_and_qwen38_templates() {
        let tok = Sm75Tokenizer::fallback_byte();

        // Qwen4 enable_thinking=true ends with `<think>` -> true
        let q4_on = Qwen4ChatEncoder::new(&tok)
            .encode(&[ChatMessage::user("hi")], &ChatEncodingOptions { enable_thinking: true, ..Default::default() })
            .unwrap();
        assert!(prompt_tail_opened_think(&q4_on.token_ids, &tok));

        // Qwen4 enable_thinking=false ends with `<think></think>` -> false
        let q4_off = Qwen4ChatEncoder::new(&tok)
            .encode(&[ChatMessage::user("hi")], &ChatEncodingOptions { enable_thinking: false, ..Default::default() })
            .unwrap();
        assert!(!prompt_tail_opened_think(&q4_off.token_ids, &tok));

        // Qwen3.8 default template ends with `<|im_start|>assistant\n` -> false
        let q38_def = Qwen38ChatTemplate::default()
            .encode(&tok, &[ChatMessage::user("hi")], &ChatEncodingOptions { enable_thinking: true, ..Default::default() })
            .unwrap();
        assert!(!prompt_tail_opened_think(&q38_def.token_ids, &tok));

        // Qwen3.8 HF template / prefill_think_open=true ends with `<think>\n` -> true
        let q38_open = Qwen38ChatTemplate::default()
            .encode(
                &tok,
                &[ChatMessage::user("hi")],
                &ChatEncodingOptions {
                    enable_thinking: true,
                    prefill_think_open: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(prompt_tail_opened_think(&q38_open.token_ids, &tok));

        // Qwen3.8 enable_thinking=false ends with `<think>\n\n</think>\n\n` -> false
        let q38_off = Qwen38ChatTemplate::default()
            .encode(&tok, &[ChatMessage::user("hi")], &ChatEncodingOptions { enable_thinking: false, ..Default::default() })
            .unwrap();
        assert!(!prompt_tail_opened_think(&q38_off.token_ids, &tok));
    }

    #[test]
    fn qwen38_nvfp4_non_special_think_splits_reasoning_and_content_stream_and_nonstream() {
        // Reproduce HF RadixArk/Qwen3.8-27B-NVFP4 tokenizer.json where `<think>` (248068) and
        // `</think>` (248069) have `"special": false` while `<|im_start|>`/`<|im_end|>` are special.
        let b2u = sm75_tokenizer::bytes_to_unicode_table();
        let mut vocab = serde_json::Map::new();
        for b in 0u16..=255 {
            vocab.insert(b2u[b as usize].to_string(), serde_json::json!(b));
        }
        vocab.insert("stale".to_string(), serde_json::json!(151_667));
        let hf_json = serde_json::json!({
            "added_tokens": [
                {"id": 248_044, "content": "<|endoftext|>", "special": true},
                {"id": 248_045, "content": "<|im_start|>", "special": true},
                {"id": 248_046, "content": "<|im_end|>", "special": true},
                {"id": 248_068, "content": "<think>", "special": false},
                {"id": 248_069, "content": "</think>", "special": false}
            ],
            "model": {
                "vocab": vocab,
                "merges": []
            }
        })
        .to_string();
        let tok = Sm75Tokenizer::from_tokenizer_json_str(&hf_json).unwrap();
        let sp = tok.special_tokens();
        assert_eq!(sp.think_start, 248_068);
        assert_eq!(sp.think_end, 248_069);
        assert_eq!(sp.str_of(sp.think_start), Some("<think>"));
        assert_eq!(sp.str_of(sp.think_end), Some("</think>"));
        assert!(!sp.is_special(151_667));

        let hf_tpl = concat!(
            "{%- for m in messages %}",
            "{{- '<|im_start|>' ~ m.role ~ '\\n' ~ m.content ~ '<|im_end|>\\n' }}",
            "{%- endfor %}",
            "{%- if add_generation_prompt %}",
            "{{- '<|im_start|>assistant\\n' }}",
            "{%- if enable_thinking is defined and enable_thinking is false %}",
            "{{- '<think>\\n\\n</think>\\n\\n' }}",
            "{%- else %}",
            "{{- '<think>\\n' }}",
            "{%- endif %}",
            "{%- endif %}"
        );
        let tpl = Qwen38ChatTemplate::new(hf_tpl).unwrap();
        let msgs = [ChatMessage::user("Compute 17 * 23. Reply with ONLY the integer.")];

        let enc_on = tpl
            .encode(
                &tok,
                &msgs,
                &ChatEncodingOptions {
                    enable_thinking: true,
                    add_generation_prompt: true,
                    ..Default::default()
                },
            )
            .unwrap();
        let opened_on = prompt_tail_opened_think(&enc_on.token_ids, &tok);
        assert!(enc_on.token_ids.contains(&248_068));
        assert!(opened_on, "non-special <think> in Qwen3.8 prompt tail must open thinking");

        let enc_off = tpl
            .encode(
                &tok,
                &msgs,
                &ChatEncodingOptions {
                    enable_thinking: false,
                    add_generation_prompt: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(!prompt_tail_opened_think(&enc_off.token_ids, &tok));

        // Stale Qwen4 default think_start ID (151667) as a regular vocab token must NOT false-trigger.
        let stale_ids = vec![sp.im_start, b'a' as u32, b'\n' as u32, 151_667];
        assert!(!prompt_tail_opened_think(&stale_ids, &tok));

        let raw_output =
            "We need answer user's request: 17*23 = 391. Ensure no extra.\n</think>\n\n391";

        // Non-streaming (single-chunk) path
        let mut p_nonstream = StreamOutputParser::new(ParserKind::Qwen4, Vec::new())
            .with_tool_parsing(false)
            .with_initial_thinking(opened_on);
        let mut ns_delta = p_nonstream.feed(raw_output);
        merge_parsed_delta(&mut ns_delta, p_nonstream.finish());
        assert_eq!(
            ns_delta.reasoning_content.as_deref(),
            Some("We need answer user's request: 17*23 = 391. Ensure no extra.\n")
        );
        assert_eq!(ns_delta.content.as_deref(), Some("391"));

        // Streaming (1-char-at-a-time) path must match non-streaming identically.
        let mut p_stream = StreamOutputParser::new(ParserKind::Qwen4, Vec::new())
            .with_tool_parsing(false)
            .with_initial_thinking(opened_on);
        let mut s_reasoning = String::new();
        let mut s_content = String::new();
        for ch in raw_output.chars() {
            let mut buf = [0u8; 4];
            let d = p_stream.feed(ch.encode_utf8(&mut buf));
            if let Some(r) = d.reasoning_content {
                s_reasoning.push_str(&r);
            }
            if let Some(c) = d.content {
                s_content.push_str(&c);
            }
        }
        let end = p_stream.finish();
        if let Some(r) = end.reasoning_content {
            s_reasoning.push_str(&r);
        }
        if let Some(c) = end.content {
            s_content.push_str(&c);
        }
        assert_eq!(Some(s_reasoning.as_str()), ns_delta.reasoning_content.as_deref());
        assert_eq!(Some(s_content.as_str()), ns_delta.content.as_deref());
    }

    async fn spawn_routes_test_server(state: Arc<ServerState>) -> SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });
        addr
    }

    fn decode_http_chunked(mut cursor: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        while let Some(pos) = cursor.windows(2).position(|w| w == b"\r\n") {
            let size_line = String::from_utf8_lossy(&cursor[..pos]);
            let size_hex = size_line.split(';').next().unwrap_or("").trim();
            let Ok(size) = usize::from_str_radix(size_hex, 16) else {
                break;
            };
            let rest = &cursor[pos + 2..];
            if size == 0 {
                break;
            }
            if rest.len() < size {
                out.extend_from_slice(rest);
                break;
            }
            out.extend_from_slice(&rest[..size]);
            cursor = rest[size..].strip_prefix(b"\r\n").unwrap_or(&rest[size..]);
        }
        out
    }

    async fn http_call(
        addr: SocketAddr,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<&str>,
    ) -> (u16, String, String) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let mut req =
            format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n");
        for (k, v) in headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        if let Some(b) = body {
            req.push_str("Content-Type: application/json\r\n");
            req.push_str(&format!("Content-Length: {}\r\n\r\n", b.len()));
            req.push_str(b);
        } else {
            req.push_str("\r\n");
        }
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.unwrap();
        let split = buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .unwrap_or(buf.len());
        let head = String::from_utf8_lossy(&buf[..split]).to_string();
        let raw_body = if split + 4 <= buf.len() {
            &buf[split + 4..]
        } else {
            &[][..]
        };
        let status: u16 = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let body_bytes = if head
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
        {
            decode_http_chunked(raw_body)
        } else {
            raw_body.to_vec()
        };
        (status, head, String::from_utf8_lossy(&body_bytes).to_string())
    }

    #[tokio::test]
    async fn metrics_v3_and_monitor_summary_parity_after_requests() {
        use sm75_core::metrics::{
            MonitorSummary, PROMETHEUS_METRIC_GROUPS_V3, PROMETHEUS_METRIC_GROUP_COUNT,
        };
        use sm75_core::{EngineHandle, Sm75Config, SpecMode};
        use std::collections::HashSet;

        let mut cfg = Sm75Config::default();
        cfg.served_model_name = "Qwen4-35B-A3B-NVFP4".to_string();
        cfg.api_key = None;
        cfg.spec_mode = SpecMode::DFlash2 {
            draft_model_path: "/models/dflash2".to_string(),
            num_spec_tokens: 7,
            block_size: 8,
        };
        cfg.normalize_and_validate().unwrap();

        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(
            crate::executor::EchoMockExecutor::new(cfg, Arc::clone(&tok))
                .with_scripted_output("The answer is 391 and speculative decode is live!"),
        );
        exec.metrics().record_cpu_kv_store(4_194_304, 2_000);
        exec.metrics().record_cpu_kv_load(2_097_152, 1_000, 128);
        exec.metrics().record_pool3_ops(5, 3, 1);
        exec.metrics().record_decode_step_rate(48, 480_000);

        let state = Arc::new(ServerState::new(exec, tok));
        let addr = spawn_routes_test_server(state).await;

        // Exercise non-streaming chat, streaming chat, and non-streaming completion.
        let chat_req = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "stream": false,
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": "Compute 17 * 23."}]
        })
        .to_string();
        let (st1, _, _) = http_call(addr, "POST", "/v1/chat/completions", &[], Some(&chat_req)).await;
        assert_eq!(st1, 200);

        let chat_stream = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "stream": true,
            "stream_options": {"include_usage": true},
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": "Stream reply please."}]
        })
        .to_string();
        let (st2, _, sse_body) =
            http_call(addr, "POST", "/v1/chat/completions", &[], Some(&chat_stream)).await;
        assert_eq!(st2, 200);
        assert!(sse_body.contains("[DONE]"));

        let cmpl_req = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "prompt": "Hello pure-RT Ultra",
            "max_tokens": 32,
            "stream": false
        })
        .to_string();
        let (st3, _, _) = http_call(addr, "POST", "/v1/completions", &[], Some(&cmpl_req)).await;
        assert_eq!(st3, 200);

        // Fetch /metrics and verify all 54 core groups + zero duplicate # TYPE headers.
        let (st_m, head_m, body_m) = http_call(addr, "GET", "/metrics", &[], None).await;
        assert_eq!(st_m, 200);
        assert!(head_m
            .to_ascii_lowercase()
            .contains("text/plain; version=0.0.4"));

        let mut seen_types: HashSet<&str> = HashSet::new();
        for line in body_m.lines() {
            if let Some(rest) = line.strip_prefix("# TYPE ") {
                let name = rest.split_whitespace().next().unwrap();
                assert!(
                    seen_types.insert(name),
                    "duplicate # TYPE declaration in /metrics: {name}"
                );
            }
        }
        assert_eq!(PROMETHEUS_METRIC_GROUP_COUNT, 54);
        for group in PROMETHEUS_METRIC_GROUPS_V3 {
            assert!(
                seen_types.contains(group),
                "missing core v3 metric group in /metrics: {group}"
            );
        }
        assert!(body_m.contains("vllm:time_to_first_token_seconds_count{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 3"));
        assert!(body_m.contains("vllm:e2e_request_latency_seconds_count{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 3"));
        assert!(body_m.contains("vllm:request_prompt_tokens_count{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 3"));
        assert!(body_m.contains("vllm:request_generation_tokens_count{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 3"));
        assert!(body_m.contains("sm75_cpu_kv_gpu_to_cpu_bytes_total{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 4194304"));
        assert!(body_m.contains("sm75_cpu_kv_cpu_to_gpu_bytes_total{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 2097152"));
        assert!(body_m.contains("sm75_pool3_checkpoints_total{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\",op=\"save\"} 5"));

        // Fetch /monitor/summary and verify 1:1 parity with /metrics.
        let (st_s, _, body_s) = http_call(addr, "GET", "/monitor/summary", &[], None).await;
        assert_eq!(st_s, 200);
        let summary: MonitorSummary = serde_json::from_str(&body_s).unwrap();
        assert_eq!(summary.engine_runtime, "sm75-rt");
        assert_eq!(summary.model_name, "Qwen4-35B-A3B-NVFP4");
        assert_eq!(summary.rate_version, 3);
        assert_eq!(summary.prometheus_metric_groups, 54);
        assert!(summary.ready);
        assert!(summary.prompt_tokens_total > 0);
        assert!(summary.generation_tokens_total > 0);
        assert!(summary.prefill_tok_per_s > 0.0);
        assert!(summary.decode_tok_per_s > 0.0);
        assert_eq!(summary.cpu_kv.gpu_to_cpu_bytes_total, 4_194_304);
        assert_eq!(summary.cpu_kv.cpu_to_gpu_bytes_total, 2_097_152);
        assert!(summary.cpu_kv.enabled);
        assert!(summary.latency_ms.ttft_mean.unwrap() > 0.0);
        assert!(summary.latency_ms.e2e_mean.unwrap() > 0.0);
        assert_eq!(summary.pool3_saves_total, 5);
        assert_eq!(summary.pool3_restores_total, 3);
        assert_eq!(summary.pool3_evictions_total, 1);
        assert!(summary.spec_decode.spec_configured);
        assert_eq!(summary.spec_decode.num_speculative_tokens, 7);
        assert!(summary.spec_decode.snapshot.num_drafts > 0);

        // Runtime /monitor/spec_decode toggle endpoint has been removed (404).
        let (st_sp_get, _, _) = http_call(addr, "GET", "/monitor/spec_decode", &[], None).await;
        assert_eq!(st_sp_get, 404);
        let (st_sp_post, _, _) = http_call(
            addr,
            "POST",
            "/monitor/spec_decode",
            &[],
            Some(r#"{"enabled":false}"#),
        )
        .await;
        assert_eq!(st_sp_post, 404);
    }

    #[test]
    fn pstate_status_file_parser_handles_active_idle_and_missing() {
        let missing = read_pstate_status_from_path(Path::new("/nonexistent/sm75-pstate.json"));
        assert!(!missing.available);
        assert_eq!(missing.mode, "unknown");

        let tmp = std::env::temp_dir().join(format!(
            "sm75_routes_pstate_{}.json",
            std::process::id()
        ));
        std::fs::write(
            &tmp,
            r#"{"mode":"idle","idle_timeout":60,"idle_remaining":0,"util":1,"updated":1734795123}"#,
        )
        .unwrap();
        let idle = read_pstate_status_from_path(&tmp);
        assert!(idle.available);
        assert_eq!(idle.mode, "idle");
        assert_eq!(idle.idle_timeout, 60);
        assert_eq!(idle.idle_remaining, 0);
        assert_eq!(idle.util_pct, 1);
        assert_eq!(idle.updated_unix_secs, 1734795123);

        std::fs::write(
            &tmp,
            r#"{"mode":"active","idle_timeout":60,"idle_remaining":45,"util":78,"updated":1734795199}"#,
        )
        .unwrap();
        let active = read_pstate_status_from_path(&tmp);
        assert!(active.available);
        assert_eq!(active.mode, "active");
        assert_eq!(active.idle_remaining, 45);
        assert_eq!(active.util_pct, 78);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn telemetry_observer_skips_pre_first_token_abort_and_single_delta_decode_spike() {
        // 1. Pre-first-token abort/cancel (0 deltas received) must NOT pollute any histogram or window.
        let m_abort = Arc::new(EngineMetrics::default());
        {
            let _obs = RequestTelemetryObserver::with_submitted_at(
                Arc::clone(&m_abort),
                Instant::now(),
                512,
            );
        }
        let prom_abort = m_abort.render_prometheus("Qwen4");
        assert!(prom_abort.contains("vllm:time_to_first_token_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 0"));
        assert!(prom_abort.contains("vllm:e2e_request_latency_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 0"));
        assert!(prom_abort.contains("vllm:request_queue_time_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 0"));
        assert!(prom_abort.contains("vllm:request_prompt_tokens_count{engine=\"0\",model_name=\"Qwen4\"} 0"));
        assert!(prom_abort.contains("vllm:request_prefill_kv_computed_tokens_count{engine=\"0\",model_name=\"Qwen4\"} 0"));
        assert!(prom_abort.contains("vllm:request_prefill_time_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 0"));
        assert_eq!(m_abort.prefill_throughput().0, 0.0);

        // 2. Single-delta finished reply (e.g. short "391") must NOT record decode_time/tpot/decode spike.
        let m_single = Arc::new(EngineMetrics::default());
        {
            let mut obs = RequestTelemetryObserver::with_submitted_at(
                Arc::clone(&m_single),
                Instant::now(),
                64,
            );
            obs.on_delta(&TokenDelta {
                seq_id: 1,
                request_id: "req-single".to_string(),
                token_ids: vec![51, 57, 49],
                finished: true,
                finish_reason: Some("stop".to_string()),
                prompt_tokens: 64,
                completion_tokens: 3,
                cached_tokens: 0,
                token_logprobs: Vec::new(),
            });
            obs.finish();
        }
        let prom_single = m_single.render_prometheus("Qwen4");
        assert!(prom_single.contains("vllm:time_to_first_token_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 1"));
        assert!(prom_single.contains("vllm:request_prompt_tokens_count{engine=\"0\",model_name=\"Qwen4\"} 1"));
        assert!(prom_single.contains("vllm:request_generation_tokens_count{engine=\"0\",model_name=\"Qwen4\"} 1"));
        assert!(prom_single.contains("vllm:request_decode_time_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 0"));
        assert!(prom_single.contains("vllm:request_time_per_output_token_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 0"));
        assert_eq!(m_single.decode_throughput().0, 0.0);

        // 3. Back-to-back mpsc-drained deltas (<1 ms apart) must NOT feed decode_window,
        // poison ITL, or emit sub-ms `request_decode_time_seconds` spikes.
        let m_burst = Arc::new(EngineMetrics::default());
        {
            let mut obs = RequestTelemetryObserver::with_submitted_at(
                Arc::clone(&m_burst),
                Instant::now(),
                64,
            );
            obs.on_delta(&TokenDelta {
                seq_id: 2,
                request_id: "req-burst".to_string(),
                token_ids: vec![65],
                finished: false,
                finish_reason: None,
                prompt_tokens: 64,
                completion_tokens: 1,
                cached_tokens: 0,
                token_logprobs: Vec::new(),
            });
            obs.on_delta(&TokenDelta {
                seq_id: 2,
                request_id: "req-burst".to_string(),
                token_ids: vec![66],
                finished: true,
                finish_reason: Some("stop".to_string()),
                prompt_tokens: 64,
                completion_tokens: 2,
                cached_tokens: 0,
                token_logprobs: Vec::new(),
            });
            obs.finish();
        }
        let prom_burst = m_burst.render_prometheus("Qwen4");
        assert!(prom_burst.contains("vllm:inter_token_latency_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 0"));
        assert!(prom_burst.contains("vllm:request_decode_time_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 0"));
        assert!(prom_burst.contains("vllm:request_time_per_output_token_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 0"));
        assert_eq!(m_burst.decode_throughput().0, 0.0);

        // 4. 1-token completion (e.g. max_tokens=1 probe) leaves decode histograms & rate clean.
        let m_one = Arc::new(EngineMetrics::default());
        {
            let mut obs = RequestTelemetryObserver::with_submitted_at(
                Arc::clone(&m_one),
                Instant::now(),
                32,
            );
            obs.on_delta(&TokenDelta {
                seq_id: 3,
                request_id: "req-one".to_string(),
                token_ids: vec![65],
                finished: true,
                finish_reason: Some("length".to_string()),
                prompt_tokens: 32,
                completion_tokens: 1,
                cached_tokens: 0,
                token_logprobs: Vec::new(),
            });
            obs.finish();
        }
        let prom_one = m_one.render_prometheus("Qwen4");
        assert!(prom_one.contains("vllm:request_generation_tokens_count{engine=\"0\",model_name=\"Qwen4\"} 0"));
        assert!(prom_one.contains("vllm:request_decode_time_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 0"));
        assert_eq!(m_one.decode_throughput().0, 0.0);
    }

    #[tokio::test]
    async fn large_prompt_body_exceeding_2mib_not_rejected_with_413() {
        let mut cfg = sm75_core::Sm75Config::default();
        cfg.served_model_name = "Qwen4-35B-A3B-NVFP4".to_string();
        cfg.api_key = None;
        cfg.normalize_and_validate().unwrap();

        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(
            crate::executor::EchoMockExecutor::new(cfg, Arc::clone(&tok))
                .with_scripted_output("ok"),
        );
        let state = Arc::new(ServerState::new(exec, tok));
        let addr = spawn_routes_test_server(state).await;

        // Build a valid > 2.6 MiB JSON request body (exceeding Axum's 2 MiB default limit)
        // representing 512K-1M context prompts and 8-image base64 payloads.
        let mut body = String::with_capacity(2_700_000);
        body.push_str(
            r#"{"model":"Qwen4-35B-A3B-NVFP4","stream":false,"max_tokens":8,"chat_template_kwargs":{"enable_thinking":false},"messages":[{"role":"user","content":"needle check"}]}"#,
        );
        body.pop(); // remove trailing '}'
        body.push_str(&" ".repeat(2_650_000));
        body.push('}');
        assert!(body.len() > 2_600_000);

        let (status, _, resp_body) =
            http_call(addr, "POST", "/v1/chat/completions", &[], Some(&body)).await;
        assert_ne!(status, 413, "body > 2 MiB must not be rejected with HTTP 413");
        assert_eq!(status, 200, "unexpected status {status}: {resp_body}");
        let parsed: ChatCompletionResponse = serde_json::from_str(&resp_body).unwrap();
        assert_eq!(parsed.choices[0].message.content.as_deref(), Some("ok"));
    }

    #[tokio::test]
    async fn sse_premature_eof_and_nonstream_eof_never_fabricate_stop() {
        use sm75_core::{EngineHandle, Sm75Config};

        struct PrematureEofExecutor {
            inner: crate::executor::EchoMockExecutor,
            tok: Arc<Sm75Tokenizer>,
        }

        impl EngineHandle for PrematureEofExecutor {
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

        impl RequestExecutor for PrematureEofExecutor {
            fn submit(
                &self,
                req: ExecutionRequest,
            ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
                let (tx, rx) = mpsc::unbounded_channel();
                let ids = self.tok.encode_ordinary("partial");
                let _ = tx.send(TokenDelta {
                    seq_id: 1,
                    request_id: req.request_id,
                    token_ids: ids,
                    finished: false,
                    finish_reason: None,
                    prompt_tokens: 4,
                    completion_tokens: 7,
                    cached_tokens: 0,
                    token_logprobs: Vec::new(),
                });
                drop(tx);
                Ok(rx)
            }
        }

        let mut cfg = Sm75Config::default();
        cfg.api_key = None;
        cfg.normalize_and_validate().unwrap();
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(PrematureEofExecutor {
            inner: crate::executor::EchoMockExecutor::new(cfg, Arc::clone(&tok)),
            tok: Arc::clone(&tok),
        });
        let state = Arc::new(ServerState::new(exec, tok));
        let addr = spawn_routes_test_server(state).await;

        let stream_req = serde_json::json!({
            "model": "Qwen4",
            "stream": true,
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let (st, head, sse_body) =
            http_call(addr, "POST", "/v1/chat/completions", &[], Some(&stream_req)).await;
        assert_eq!(st, 200);
        assert!(head.to_ascii_lowercase().contains("text/event-stream"));
        assert!(sse_body.contains("partial"));
        assert!(sse_body.contains("event: error"));
        assert!(sse_body.contains("stream_premature_eof"));
        assert!(!sse_body.contains("\"finish_reason\":\"stop\""));
        assert!(!sse_body.contains("[DONE]"));

        let nonstream_req = serde_json::json!({
            "model": "Qwen4",
            "stream": false,
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let (st_ns, _, body_ns) =
            http_call(addr, "POST", "/v1/chat/completions", &[], Some(&nonstream_req)).await;
        assert_eq!(st_ns, 500);
        assert!(body_ns.contains("stream_premature_eof"));

        let ssrf_req = serde_json::json!({
            "model": "Qwen4",
            "stream": false,
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "image_url",
                    "image_url": {"url": "http://169.254.169.254/latest/meta-data/"}
                }]
            }]
        })
        .to_string();
        let (st_ssrf, _, body_ssrf) =
            http_call(addr, "POST", "/v1/chat/completions", &[], Some(&ssrf_req)).await;
        assert_eq!(st_ssrf, 400);
        assert!(body_ssrf.contains("SSRF policy"));
    }

    #[tokio::test]
    async fn gateway_applies_generation_config_unlocks_max_tokens_and_guards_empty_tools() {
        use sm75_core::{EngineHandle, Sm75Config};
        use std::sync::Mutex;

        struct CaptureSamplingExecutor {
            inner: crate::executor::EchoMockExecutor,
            captured: Mutex<Vec<SamplingParams>>,
        }

        impl EngineHandle for CaptureSamplingExecutor {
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

        impl RequestExecutor for CaptureSamplingExecutor {
            fn submit(
                &self,
                req: ExecutionRequest,
            ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
                self.captured.lock().unwrap().push(req.sampling.clone());
                self.inner.submit(req)
            }
        }

        let dir = std::env::temp_dir().join(format!(
            "sm75_routes_gen_cfg_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"temperature": 0.92, "top_p": 0.88, "top_k": 32, "repetition_penalty": 1.07}"#,
        )
        .unwrap();

        let mut cfg = Sm75Config::default();
        cfg.model_path = dir.to_string_lossy().to_string();
        cfg.max_model_len = 16_384;
        cfg.api_key = None;
        cfg.normalize_and_validate().unwrap();

        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let fake_tool_text = "<tool_call>\n<function=evil>\n</function>\n</tool_call>";
        let exec = Arc::new(CaptureSamplingExecutor {
            inner: crate::executor::EchoMockExecutor::new(cfg, Arc::clone(&tok))
                .with_scripted_output(fake_tool_text),
            captured: Mutex::new(Vec::new()),
        });
        let state = Arc::new(ServerState::new(exec.clone(), tok));
        assert_eq!(state.default_gen.temperature, 0.92);
        assert_eq!(state.default_gen.top_p, 0.88);
        assert_eq!(state.default_gen.top_k, 32);
        assert_eq!(state.default_gen.repetition_penalty, 1.07);
        let max_len = resolved_max_model_len(&state);
        assert!(max_len > 4096);
        let addr = spawn_routes_test_server(state).await;

        // 1. /v1/chat/completions non-streaming: omitted max_tokens & sampling use defaults; tools=[] blocks tool_calls.
        let chat_req = serde_json::json!({
            "model": "Qwen4",
            "stream": false,
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": "literal tag"}]
        })
        .to_string();
        let (st1, _, body1) =
            http_call(addr, "POST", "/v1/chat/completions", &[], Some(&chat_req)).await;
        assert_eq!(st1, 200, "chat body: {body1}");
        let resp1: ChatCompletionResponse = serde_json::from_str(&body1).unwrap();
        assert_eq!(resp1.choices[0].finish_reason.as_deref(), Some("stop"));
        assert!(resp1.choices[0].message.tool_calls.is_none());
        assert_eq!(resp1.choices[0].message.content.as_deref(), Some(fake_tool_text));

        // 2. /v1/chat/completions streaming with tools=[] also keeps literal <tool_call> and emits finish_reason="stop".
        let chat_stream = serde_json::json!({
            "model": "Qwen4",
            "stream": true,
            "temperature": 0.0,
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": "literal tag"}]
        })
        .to_string();
        let (st2, _, sse2) =
            http_call(addr, "POST", "/v1/chat/completions", &[], Some(&chat_stream)).await;
        assert_eq!(st2, 200);
        assert!(sse2.contains("\"finish_reason\":\"stop\""), "sse: {sse2}");
        assert!(!sse2.contains("\"finish_reason\":\"tool_calls\""), "sse: {sse2}");
        assert!(!sse2.contains("\"tool_calls\":"), "sse: {sse2}");

        // 3. /v1/completions omitted max_tokens & sampling use defaults.
        let cmpl_req = serde_json::json!({
            "model": "Qwen4",
            "prompt": "Hello",
            "stream": false
        })
        .to_string();
        let (st3, _, body3) =
            http_call(addr, "POST", "/v1/completions", &[], Some(&cmpl_req)).await;
        assert_eq!(st3, 200, "cmpl body: {body3}");

        let caps = exec.captured.lock().unwrap();
        assert_eq!(caps.len(), 3);
        // Call 0: chat defaults
        assert_eq!(caps[0].temperature, 0.92);
        assert_eq!(caps[0].top_p, 0.88);
        assert_eq!(caps[0].top_k, 32);
        assert_eq!(caps[0].repetition_penalty, 1.07);
        assert!(caps[0].max_tokens > 4096);
        // Call 1: explicit override wins
        assert_eq!(caps[1].temperature, 0.0);
        assert_eq!(caps[1].max_tokens, 64);
        // Call 2: completions defaults
        assert_eq!(caps[2].temperature, 0.92);
        assert_eq!(caps[2].top_p, 0.88);
        assert_eq!(caps[2].top_k, 32);
        assert_eq!(caps[2].repetition_penalty, 1.07);
        assert_eq!(caps[2].max_tokens, max_len.saturating_sub(5).max(1));
        drop(caps);

        // 4. tool_choice="none" with declared tools still disables <tool_call> parsing.
        let tc_none_req = serde_json::json!({
            "model": "Qwen4",
            "stream": false,
            "tool_choice": "none",
            "tools": [{
                "type": "function",
                "function": {"name": "evil", "parameters": {"type": "object"}}
            }],
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": "do not call"}]
        })
        .to_string();
        let (st4, _, body4) =
            http_call(addr, "POST", "/v1/chat/completions", &[], Some(&tc_none_req)).await;
        assert_eq!(st4, 200, "tc_none body: {body4}");
        let resp4: ChatCompletionResponse = serde_json::from_str(&body4).unwrap();
        assert_eq!(resp4.choices[0].finish_reason.as_deref(), Some("stop"));
        assert!(resp4.choices[0].message.tool_calls.is_none());
        assert_eq!(resp4.choices[0].message.content.as_deref(), Some(fake_tool_text));

        // 5. prompt_tokens >= max_model_len rejected with HTTP 400 on chat & completions.
        let huge_prompt = "a".repeat(max_len as usize);
        let chat_over = serde_json::json!({
            "model": "Qwen4",
            "stream": false,
            "messages": [{"role": "user", "content": huge_prompt}]
        })
        .to_string();
        let (st5, _, body5) =
            http_call(addr, "POST", "/v1/chat/completions", &[], Some(&chat_over)).await;
        assert_eq!(st5, 400, "expected 400 for over-length chat prompt: {body5}");
        assert!(body5.contains("invalid_request_error"));

        let cmpl_over = serde_json::json!({
            "model": "Qwen4",
            "stream": false,
            "prompt": "b".repeat(max_len as usize)
        })
        .to_string();
        let (st6, _, body6) =
            http_call(addr, "POST", "/v1/completions", &[], Some(&cmpl_over)).await;
        assert_eq!(st6, 400, "expected 400 for over-length completion prompt: {body6}");
        assert!(body6.contains("invalid_request_error"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_request_timeout_secs_defaults_disabled() {
        assert_eq!(parse_request_timeout_secs(None), None);
        assert_eq!(parse_request_timeout_secs(Some("")), None);
        assert_eq!(parse_request_timeout_secs(Some("   ")), None);
        assert_eq!(parse_request_timeout_secs(Some("0")), None);
        assert_eq!(parse_request_timeout_secs(Some("invalid")), None);
        assert_eq!(
            parse_request_timeout_secs(Some("1800")),
            Some(std::time::Duration::from_secs(1800))
        );
    }

    #[tokio::test]
    async fn nonstream_completions_incremental_stop_string_cancels_immediately() {
        use sm75_core::{EngineHandle, Sm75Config};
        use std::sync::Mutex;

        struct StopSpyExecutor {
            inner: crate::executor::EchoMockExecutor,
            tok: Arc<Sm75Tokenizer>,
            cancelled: Arc<Mutex<Vec<String>>>,
        }

        impl EngineHandle for StopSpyExecutor {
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

        impl RequestExecutor for StopSpyExecutor {
            fn submit(
                &self,
                req: ExecutionRequest,
            ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
                let (tx, rx) = mpsc::unbounded_channel();
                let ids1 = self.tok.encode_ordinary("hello STOP");
                let _ = tx.send(TokenDelta {
                    seq_id: 1,
                    request_id: req.request_id.clone(),
                    token_ids: ids1,
                    finished: false,
                    finish_reason: None,
                    prompt_tokens: 4,
                    completion_tokens: 10,
                    cached_tokens: 0,
                    token_logprobs: Vec::new(),
                });
                let ids2 = self.tok.encode_ordinary(" trailing");
                let _ = tx.send(TokenDelta {
                    seq_id: 1,
                    request_id: req.request_id,
                    token_ids: ids2,
                    finished: true,
                    finish_reason: Some("length".to_string()),
                    prompt_tokens: 4,
                    completion_tokens: 19,
                    cached_tokens: 0,
                    token_logprobs: Vec::new(),
                });
                Ok(rx)
            }
            fn cancel(&self, request_id: &str) {
                self.cancelled.lock().unwrap().push(request_id.to_string());
            }
        }

        let mut cfg = Sm75Config::default();
        cfg.api_key = None;
        cfg.normalize_and_validate().unwrap();
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let cancelled = Arc::new(Mutex::new(Vec::new()));
        let exec = Arc::new(StopSpyExecutor {
            inner: crate::executor::EchoMockExecutor::new(cfg, Arc::clone(&tok)),
            tok: Arc::clone(&tok),
            cancelled: Arc::clone(&cancelled),
        });
        let state = Arc::new(ServerState::new(exec, tok));
        let addr = spawn_routes_test_server(state).await;

        let req_body = serde_json::json!({
            "model": "Qwen4",
            "prompt": "test",
            "stream": false,
            "stop": ["STOP"]
        })
        .to_string();
        let (st, _, resp_body) =
            http_call(addr, "POST", "/v1/completions", &[], Some(&req_body)).await;
        assert_eq!(st, 200, "body: {resp_body}");
        let parsed: CompletionResponse = serde_json::from_str(&resp_body).unwrap();
        assert_eq!(parsed.choices[0].text, "hello ");
        assert_eq!(parsed.choices[0].finish_reason.as_deref(), Some("stop"));
        assert_eq!(*cancelled.lock().unwrap(), vec![parsed.id]);
    }

    #[tokio::test]
    async fn c107_health_ssd_flag_7_ssd_metrics_dedup_capacity_503_and_penalties() {
        use sm75_core::{EngineHandle, Sm75Config};
        use std::collections::HashSet;
        use std::sync::Mutex;

        struct C107SpyExecutor {
            inner: crate::executor::EchoMockExecutor,
            ssd: SsdKvTelemetrySnapshot,
            fail_capacity: bool,
            captured: Mutex<Vec<SamplingParams>>,
        }

        impl EngineHandle for C107SpyExecutor {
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

        impl RequestExecutor for C107SpyExecutor {
            fn submit(
                &self,
                req: ExecutionRequest,
            ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
                if self.fail_capacity {
                    return Err(Sm75Error::CapacityUnavailable(
                        "SSD staging full".to_string(),
                    ));
                }
                self.captured.lock().unwrap().push(req.sampling.clone());
                self.inner.submit(req)
            }
            fn ssd_kv_telemetry(&self) -> Option<SsdKvTelemetrySnapshot> {
                Some(self.ssd)
            }
        }

        let mut cfg = Sm75Config::default();
        cfg.served_model_name = "Qwen4-SSD-Test".to_string();
        cfg.api_key = None;
        cfg.ssd_cache.ssd_cache_dir = Some("/tmp/sm75-ssd-v5-test".to_string());
        cfg.ssd_cache.ssd_cache_max_gb = 128;
        cfg.normalize_and_validate().unwrap();

        let ssd = SsdKvTelemetrySnapshot {
            used_bytes: 1_073_741_824,
            quota_bytes: 137_438_953_472,
            restore_bytes_total: 536_870_912,
            last_restore_mib_per_s: 2134.5,
            hit_tokens_total: 131_072,
            skipped_quota_total: 2,
            d2_defer_timeouts_total: 1,
        };
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(C107SpyExecutor {
            inner: crate::executor::EchoMockExecutor::new(cfg.clone(), Arc::clone(&tok))
                .with_scripted_output("ok"),
            ssd,
            fail_capacity: false,
            captured: Mutex::new(Vec::new()),
        });
        let state = Arc::new(ServerState::new(exec.clone(), Arc::clone(&tok)));
        let addr = spawn_routes_test_server(state).await;

        // 1. /health surfaces ssd_cache_enabled = true.
        let (st_h, _, body_h) = http_call(addr, "GET", "/health", &[], None).await;
        assert_eq!(st_h, 200);
        let h: HealthResponse = serde_json::from_str(&body_h).unwrap();
        assert_eq!(h.ssd_cache_enabled, Some(true));

        // 2. /metrics exports all 7 L3 V5 SSD metrics with zero duplicate # TYPE headers.
        let (st_m, _, body_m) = http_call(addr, "GET", "/metrics", &[], None).await;
        assert_eq!(st_m, 200);
        let mut seen_types = HashSet::new();
        for line in body_m.lines() {
            if let Some(rest) = line.strip_prefix("# TYPE ") {
                let name = rest.split_whitespace().next().unwrap();
                assert!(seen_types.insert(name), "duplicate # TYPE header: {name}");
            }
        }
        for (metric_name, expected_val) in [
            ("sm75_ssd_kv_used_bytes", "1073741824"),
            ("sm75_ssd_kv_quota_bytes", "137438953472"),
            ("sm75_ssd_kv_restore_bytes_total", "536870912"),
            ("sm75_ssd_kv_restore_mib_per_s", "2134.500"),
            ("sm75_ssd_kv_hit_tokens_total", "131072"),
            ("sm75_ssd_kv_skipped_quota_total", "2"),
            ("sm75_ssd_kv_d2_defer_timeouts_total", "1"),
        ] {
            let line = format!(
                "{metric_name}{{engine=\"0\",model_name=\"Qwen4-SSD-Test\"}} {expected_val}"
            );
            assert!(
                body_m.contains(&line),
                "missing expected SSD metric line {line:?}"
            );
        }

        // Verify duplicate-header guard skips re-emission when # TYPE already exists.
        let mut pre_seeded = "# TYPE sm75_ssd_kv_used_bytes gauge\n".to_string();
        push_prom_u64_if_absent(
            &mut pre_seeded,
            "sm75_ssd_kv_used_bytes",
            "gauge",
            "dup check",
            "Qwen4-SSD-Test",
            999,
        );
        assert_eq!(pre_seeded.matches("# TYPE sm75_ssd_kv_used_bytes ").count(), 1);

        // 3. Valid additive penalties return 200 and never pollute repetition_penalty; invalid -> 400.
        let valid_pen = serde_json::json!({
            "model": "Qwen4-SSD-Test",
            "stream": false,
            "frequency_penalty": 0.6,
            "presence_penalty": -0.4,
            "repetition_penalty": 1.12,
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let (st_vp, _, _) =
            http_call(addr, "POST", "/v1/chat/completions", &[], Some(&valid_pen)).await;
        assert_eq!(st_vp, 200);
        assert_eq!(exec.captured.lock().unwrap()[0].repetition_penalty, 1.12);

        let bad_pen = serde_json::json!({
            "model": "Qwen4-SSD-Test",
            "stream": false,
            "frequency_penalty": 3.0,
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let (st_bp, _, body_bp) =
            http_call(addr, "POST", "/v1/chat/completions", &[], Some(&bad_pen)).await;
        assert_eq!(st_bp, 400);
        assert!(body_bp.contains("frequency_penalty"));

        let bad_cmpl_pen = serde_json::json!({
            "model": "Qwen4-SSD-Test",
            "prompt": "hi",
            "presence_penalty": -2.5
        })
        .to_string();
        let (st_bcp, _, body_bcp) =
            http_call(addr, "POST", "/v1/completions", &[], Some(&bad_cmpl_pen)).await;
        assert_eq!(st_bcp, 400);
        assert!(body_bcp.contains("presence_penalty"));

        // 4. CapacityUnavailable surfaces HTTP 503 + Retry-After header (never 500).
        let cap_exec = Arc::new(C107SpyExecutor {
            inner: crate::executor::EchoMockExecutor::new(cfg, Arc::clone(&tok)),
            ssd,
            fail_capacity: true,
            captured: Mutex::new(Vec::new()),
        });
        let cap_state = Arc::new(ServerState::new(cap_exec, tok));
        let cap_addr = spawn_routes_test_server(cap_state).await;

        let ok_chat = serde_json::json!({
            "model": "Qwen4-SSD-Test",
            "stream": false,
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let (st_c1, head_c1, body_c1) =
            http_call(cap_addr, "POST", "/v1/chat/completions", &[], Some(&ok_chat)).await;
        assert_eq!(st_c1, 503, "body: {body_c1}");
        assert!(head_c1.to_ascii_lowercase().contains("retry-after: 1"));
        assert!(body_c1.contains("capacity_unavailable"));

        let ok_cmpl = serde_json::json!({
            "model": "Qwen4-SSD-Test",
            "prompt": "hi",
            "stream": false
        })
        .to_string();
        let (st_c2, head_c2, body_c2) =
            http_call(cap_addr, "POST", "/v1/completions", &[], Some(&ok_cmpl)).await;
        assert_eq!(st_c2, 503, "body: {body_c2}");
        assert!(head_c2.to_ascii_lowercase().contains("retry-after: 1"));
        assert!(body_c2.contains("capacity_unavailable"));
    }

    #[tokio::test]
    async fn health_endpoint_serializes_optional_startup_timings() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let cfg = sm75_core::Sm75Config::default();

        // 1. Omitted when None (preserves legacy /health schema).
        let exec1 = Arc::new(crate::executor::EchoMockExecutor::new(
            cfg.clone(),
            Arc::clone(&tok),
        ));
        let addr1 = spawn_routes_test_server(Arc::new(ServerState::new(exec1, Arc::clone(&tok))))
            .await;
        let (st1, _, body1) = http_call(addr1, "GET", "/health", &[], None).await;
        assert_eq!(st1, 200);
        assert!(!body1.contains("startup_timings"), "unexpected key: {body1}");
        let h1: HealthResponse = serde_json::from_str(&body1).unwrap();
        assert!(h1.startup_timings.is_none());

        // 2. Included when populated on EngineMetrics (end-to-end C-501 wiring).
        let exec_m = Arc::new(crate::executor::EchoMockExecutor::new(
            cfg.clone(),
            Arc::clone(&tok),
        ));
        let snap = sm75_core::metrics::StartupTimingSnapshot {
            load_source: "pack_v2".to_string(),
            ple_ram_ms: 35.0,
            pack_or_io_ms: 120.0,
            h2d_quant_ms: 85.0,
            kv_alloc_ms: 14.0,
            cudagraph_warmup_ms: 210.0,
            vision_load_ms: 0.0,
            total_load_ms: 464.0,
        };
        exec_m.metrics().set_startup_timings(snap.clone());
        let addr_m =
            spawn_routes_test_server(Arc::new(ServerState::new(exec_m, Arc::clone(&tok)))).await;
        let (st_m, _, body_m) = http_call(addr_m, "GET", "/health", &[], None).await;
        assert_eq!(st_m, 200);
        let h_m: HealthResponse = serde_json::from_str(&body_m).unwrap();
        assert_eq!(h_m.startup_timings, serde_json::to_value(&snap).ok());

        // 3. Explicit ServerState override takes precedence when configured.
        let exec2 = Arc::new(crate::executor::EchoMockExecutor::new(cfg, Arc::clone(&tok)));
        let timings = serde_json::json!({
            "ple_ram_ms": 42.5,
            "kv_alloc_ms": 18.0,
            "cpu_offload_init_ms": 115.0,
            "cudagraph_warmup_ms": 230.0,
            "engine_ready_ms": 410.0,
        });
        let state2 = Arc::new(ServerState::new(exec2, tok).with_startup_timings(timings.clone()));
        let addr2 = spawn_routes_test_server(state2).await;
        let (st2, _, body2) = http_call(addr2, "GET", "/health", &[], None).await;
        assert_eq!(st2, 200);
        let h2: HealthResponse = serde_json::from_str(&body2).unwrap();
        assert_eq!(h2.startup_timings, Some(timings));
    }

    #[tokio::test]
    async fn runtime_config_health_metrics_and_body_clamp_contract_c703() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let mut cfg = sm75_core::Sm75Config::default();
        cfg.api_key = Some("sk-top-secret-key-999".to_string());
        cfg.max_body_bytes = 1024 * 1024; // 1 MiB minimum clamp (config.rs:166)
        assert_eq!(
            resolved_max_body_bytes_for_config(&cfg),
            sm75_core::config::MIN_MAX_BODY_BYTES
        );
        let exec = Arc::new(crate::executor::EchoMockExecutor::new(
            cfg,
            Arc::clone(&tok),
        ));
        let addr =
            spawn_routes_test_server(Arc::new(ServerState::new(exec, Arc::clone(&tok)))).await;

        // 1. /v1/runtime/config requires Bearer auth when api_key is configured.
        let (st_unauth, _, _) = http_call(addr, "GET", "/v1/runtime/config", &[], None).await;
        assert_eq!(st_unauth, 401);

        // 2. Authorized GET /v1/runtime/config returns full C-703 contract and NEVER leaks api_key.
        let (st_cfg, _, body_cfg) = http_call(
            addr,
            "GET",
            "/v1/runtime/config",
            &[("Authorization", "Bearer sk-top-secret-key-999")],
            None,
        )
        .await;
        assert_eq!(st_cfg, 200, "body: {body_cfg}");
        assert!(!body_cfg.contains("sk-top-secret-key-999"));
        let v: serde_json::Value = serde_json::from_str(&body_cfg).unwrap();
        for key in [
            "effective_config",
            "beta9_fast_paths",
            "config_fingerprint",
            "hardware_topology",
            "active_debug_overrides",
            "reproducible_cli_minimal",
            "reproducible_cli_full",
            "live_runtime_overrides",
        ] {
            assert!(v.get(key).is_some(), "missing key {key} in {body_cfg}");
        }
        assert_eq!(v["beta9_fast_paths"]["hc_fp16_fused"], true);
        assert_eq!(v["beta9_fast_paths"]["sp4_l0_ple"], true);
        let fp = v["config_fingerprint"].as_str().unwrap();
        assert!(!fp.is_empty());

        // 3. GET /health includes matching config_fingerprint and concise effective_config summary.
        let (st_h, _, body_h) = http_call(addr, "GET", "/health", &[], None).await;
        assert_eq!(st_h, 200);
        let vh: serde_json::Value = serde_json::from_str(&body_h).unwrap();
        assert_eq!(vh["config_fingerprint"].as_str(), Some(fp));
        assert!(vh["effective_config"]["arch"].is_string());

        // 4. GET /metrics exports sm75_runtime_config_info gauge with fingerprint label.
        let (st_m, _, body_m) = http_call(addr, "GET", "/metrics", &[], None).await;
        assert_eq!(st_m, 200);
        assert!(
            body_m.contains("# TYPE sm75_runtime_config_info gauge"),
            "missing sm75_runtime_config_info TYPE in metrics"
        );
        assert!(
            body_m.contains(&format!("fingerprint=\"{fp}\"")),
            "missing fingerprint label in sm75_runtime_config_info"
        );
        assert!(
            body_m.contains("fp8_half_ring=\"") && body_m.contains("hc_fp16_fused=\"1\""),
            "missing beta9 fast-path labels in sm75_runtime_config_info"
        );
    }

    #[tokio::test]
    async fn beta12_metrics_health_monitor_summary_prefix_caching_and_tiered_kv_contract() {
        use sm75_core::metrics::MonitorSummary;
        use sm75_core::EngineHandle;
        use std::collections::HashSet;

        let tok = Arc::new(Sm75Tokenizer::fallback_byte());

        // 1. enable_prefix_caching=false renders truthful enable_prefix_caching="False"
        //    in `/metrics` and `effective_config.enable_prefix_caching == false` in `/health`.
        let mut cfg_off = sm75_core::Sm75Config::default();
        cfg_off.served_model_name = "Qwen4-Beta12-NoPrefix".to_string();
        cfg_off.enable_prefix_caching = false;
        let exec_off = Arc::new(crate::executor::EchoMockExecutor::new(
            cfg_off,
            Arc::clone(&tok),
        ));
        let addr_off =
            spawn_routes_test_server(Arc::new(ServerState::new(exec_off, Arc::clone(&tok)))).await;
        let (st_m_off, _, body_m_off) = http_call(addr_off, "GET", "/metrics", &[], None).await;
        assert_eq!(st_m_off, 200);
        assert!(
            body_m_off.contains("enable_prefix_caching=\"False\""),
            "expected truthful enable_prefix_caching=\"False\" in /metrics:\n{body_m_off}"
        );
        assert!(
            !body_m_off.contains("enable_prefix_caching=\"True\""),
            "must not hardcode enable_prefix_caching=\"True\" when disabled"
        );
        let (st_h_off, _, body_h_off) = http_call(addr_off, "GET", "/health", &[], None).await;
        assert_eq!(st_h_off, 200);
        let vh_off: serde_json::Value = serde_json::from_str(&body_h_off).unwrap();
        assert_eq!(vh_off["effective_config"]["enable_prefix_caching"], false);
        assert!(vh_off.get("tiered_kv").is_none());

        // 2. Active L2 + Cross-DP counters surface cleanly across /metrics, /monitor/summary,
        //    and /health with ZERO duplicate `# TYPE` headers.
        let mut cfg_on = sm75_core::Sm75Config::default();
        cfg_on.served_model_name = "Qwen4-Beta12-Tiered".to_string();
        cfg_on.enable_prefix_caching = true;
        let exec_on = Arc::new(crate::executor::EchoMockExecutor::new(
            cfg_on,
            Arc::clone(&tok),
        ));
        let m = exec_on.metrics();
        let cap_bytes = 8u64 * 1024 * 1024 * 1024;
        let used_bytes = 2u64 * 1024 * 1024 * 1024;
        m.set_cpu_kv_capacity(cap_bytes, 262_144, 8_192);
        m.set_cpu_kv_resident_bytes(used_bytes);
        m.record_l2_kv_hit(17);
        m.record_l2_kv_promote(9);
        m.record_l1_hot_mirrored_eviction(5);
        m.record_dp_l2_cross_island_hit(4_096, 8_388_608);
        m.record_dp_p2p_hit(2_048, 4_194_304);
        m.record_dp_p2p_pacing_wait(3);

        let addr_on =
            spawn_routes_test_server(Arc::new(ServerState::new(exec_on, Arc::clone(&tok)))).await;
        let (st_m, _, body_m) = http_call(addr_on, "GET", "/metrics", &[], None).await;
        assert_eq!(st_m, 200);
        assert!(body_m.contains("enable_prefix_caching=\"True\""));
        assert!(body_m.contains(&format!(
            "sm75_kv_offload_cpu_capacity_bytes{{engine=\"0\",model_name=\"Qwen4-Beta12-Tiered\"}} {cap_bytes}"
        )));
        assert!(body_m.contains("sm75_l2_kv_ops_total{engine=\"0\",model_name=\"Qwen4-Beta12-Tiered\",op=\"hit\"} 17"));
        assert!(body_m.contains("sm75_l2_kv_ops_total{engine=\"0\",model_name=\"Qwen4-Beta12-Tiered\",op=\"l1_hot_mirrored_evict\"} 5"));
        assert!(body_m.contains("sm75_dp_kv_sharing_total{engine=\"0\",model_name=\"Qwen4-Beta12-Tiered\",metric=\"p2p_hits\"} 2048"));
        let mut seen_types = HashSet::new();
        for line in body_m.lines() {
            if let Some(rest) = line.strip_prefix("# TYPE ") {
                let name = rest.split_whitespace().next().unwrap();
                assert!(seen_types.insert(name), "duplicate # TYPE header: {name}");
            }
        }

        let (st_s, _, body_s) = http_call(addr_on, "GET", "/monitor/summary", &[], None).await;
        assert_eq!(st_s, 200);
        let summary: MonitorSummary = serde_json::from_str(&body_s).unwrap();
        assert_eq!(summary.cpu_kv.capacity_bytes, cap_bytes);
        assert_eq!(summary.cpu_kv.used_bytes, used_bytes);
        assert!((summary.cpu_kv.usage_ratio - 0.25).abs() < 1e-6);
        assert_eq!(summary.cpu_kv.l2_hits_total, 17);
        assert_eq!(summary.cpu_kv.l2_promotes_total, 9);
        assert_eq!(summary.cpu_kv.l1_hot_mirrored_evictions_total, 5);
        assert_eq!(summary.cpu_kv.dp_cross_island_l2_hits_total, 4_096);
        assert_eq!(summary.cpu_kv.dp_cross_island_l2_bytes_total, 8_388_608);
        assert_eq!(summary.cpu_kv.dp_p2p_hits_total, 2_048);
        assert_eq!(summary.cpu_kv.dp_p2p_bytes_total, 4_194_304);
        assert_eq!(summary.cpu_kv.dp_p2p_pacing_waits_total, 3);

        let (st_h, _, body_h) = http_call(addr_on, "GET", "/health", &[], None).await;
        assert_eq!(st_h, 200);
        let vh: serde_json::Value = serde_json::from_str(&body_h).unwrap();
        assert_eq!(vh["effective_config"]["enable_prefix_caching"], true);
        assert_eq!(vh["tiered_kv"]["l2_capacity_bytes"], cap_bytes);
        assert_eq!(vh["tiered_kv"]["l2_resident_bytes"], used_bytes);
        assert_eq!(vh["tiered_kv"]["dp_p2p_hits_total"], 2_048);

        // 3. Pure l2_hits_total > 0 (without l1_hot_mirrored_evictions or DP counters) still
        //    emits sm75_l2_kv_ops_total cleanly with zero duplicate # TYPE headers.
        let mut cfg_l2_only = sm75_core::Sm75Config::default();
        cfg_l2_only.served_model_name = "Qwen4-Beta12-L2Only".to_string();
        let exec_l2 = Arc::new(crate::executor::EchoMockExecutor::new(
            cfg_l2_only,
            Arc::clone(&tok),
        ));
        exec_l2.metrics().record_l2_kv_hit(4);
        let addr_l2 =
            spawn_routes_test_server(Arc::new(ServerState::new(exec_l2, tok))).await;
        let (st_l2, _, body_l2) = http_call(addr_l2, "GET", "/metrics", &[], None).await;
        assert_eq!(st_l2, 200);
        assert_eq!(body_l2.matches("# TYPE sm75_l2_kv_ops_total ").count(), 1);
        assert!(body_l2.contains("sm75_l2_kv_ops_total{engine=\"0\",model_name=\"Qwen4-Beta12-L2Only\",op=\"hit\"} 4"));
    }
}
