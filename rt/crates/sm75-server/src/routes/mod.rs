use crate::anthropic::{anthropic_count_tokens_handler, anthropic_messages_handler};
use crate::auth::{bearer_auth_middleware, check_spec_monitor_auth, unauthorized_response};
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
    resolve_chat_final_reason, ChatSseStreamCtx, StreamOutcomeTracker, StreamTermination,
    TextSseStreamCtx, SSE_CHANNEL_CAPACITY,
};
pub use crate::protocol::DefaultGenerationParams;
use crate::protocol::{
    try_resolve_effective_max_tokens, ApiChatMessage, ApiContentPart, ApiErrorBody,
    ApiErrorResponse, ApiFunctionCall, ApiFunctionCallDelta, ApiMessageContent, ApiToolCall,
    ApiToolCallChunk, ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatDelta,
    ChatLogprobs, ChatMessageOut, ChatTokenLogprob, ChatTopLogprob, CompletionChoice,
    CompletionRequest, CompletionResponse, HealthResponse, ModelCard, ModelsListResponse,
    PromptTokensDetails, SpecDecodeResponse, SpecDecodeToggleRequest, UsageInfo, VideoPayload,
    VideoUrl,
};
use crate::responses::{create_response_handler, delete_response_handler, get_response_handler};
use crate::responses_store::ResponsesStore;
use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;
use sha2::{Digest, Sha256};
use sm75_core::metrics::{
    duration_to_ceil_us, escape_prom_label, DpMetricsSummaryView, MetricsRenderContext,
    PstateMetricsView,
};
use sm75_core::step::MediaInput;
use sm75_core::{
    DecodedImage, EngineMetrics, KvPoolStats, ModelArch, QuantScheme, Result, SamplingParams,
    Sm75Error, SpecMode, TokenDelta, TokenLogprobEntry,
};
use sm75_engine::ENGINE_RUNTIME_NAME;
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
        Self {
            executor,
            tokenizer,
            template,
            parser_kind,
            default_gen,
            created_ts: now_unix_secs(),
            media_pool: Arc::new(MediaDecodePool::from_env()),
            grammar_compiler,
            responses_store: Arc::new(ResponsesStore::new()),
        }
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
}

pub(crate) fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(super) fn error_response(status: StatusCode, err_type: &str, msg: impl Into<String>) -> Response {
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

pub(super) fn resolve_logprobs_params(logprobs: Option<bool>, top_logprobs: Option<u32>) -> (bool, u32) {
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
pub(super) fn sanitize_logprob(lp: f32) -> f32 {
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


const DEFAULT_MAX_BODY_BYTES: usize = 256 * 1024 * 1024;
const MIN_MAX_BODY_BYTES: usize = 2 * 1024 * 1024;

fn resolved_max_body_bytes() -> usize {
    std::env::var("SM75_MAX_BODY_BYTES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n >= MIN_MAX_BODY_BYTES)
        .unwrap_or(DEFAULT_MAX_BODY_BYTES)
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

/// Compute an absolute Tokio deadline from `SM75_REQUEST_TIMEOUT_SECS`, if enabled.
pub(crate) fn resolved_request_deadline() -> Option<tokio::time::Instant> {
    let dur = resolved_request_timeout()?;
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
    let v1 = Router::new()
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/completions", post(completions_handler))
        .route("/v1/messages", post(anthropic_messages_handler))
        .route(
            "/v1/messages/count_tokens",
            post(anthropic_count_tokens_handler),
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
        .route(
            "/monitor/spec_decode",
            get(spec_decode_get_handler).post(spec_decode_post_handler),
        )
        .merge(v1)
        .layer(axum::extract::DefaultBodyLimit::max(
            resolved_max_body_bytes(),
        ))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

/// Bind `addr` and serve the `sm75-server` HTTP/SSE API with graceful shutdown.
pub async fn serve(state: Arc<ServerState>, addr: SocketAddr) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(
        addr = %addr,
        runtime = ENGINE_RUNTIME_NAME,
        model = %state.executor.config().served_model_name,
        request_timeout_secs = ?resolved_request_timeout().map(|d| d.as_secs()),
        "sm75-rt HTTP server listening"
    );
    axum::serve(listener, build_router(state))
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

mod admin;
mod completions;
mod media;
mod telemetry;

use admin::{
    health_handler, metrics_handler, models_handler, monitor_summary_handler,
    spec_decode_get_handler, spec_decode_post_handler,
};
use completions::{chat_completions_handler, completions_handler};
pub(crate) use completions::{
    encode_chat_prompt, encode_chat_prompt_with_response_format, find_stop_cut,
    merge_parsed_delta, parsed_delta_to_chat_delta,
};
pub(crate) use media::{
    decode_collected_media, CollectedMediaItem, DecodedMediaBundle, AUDIO_UNSUPPORTED_MESSAGE,
    DEFAULT_IMAGE_TOKENS_FALLBACK,
};
use media::{build_chat_messages, collect_chat_media_items};
pub(crate) use telemetry::RequestTelemetryObserver;
use telemetry::{
    append_extra_prometheus_metrics, arch_label, build_metrics_render_context, build_spec_payload,
    quant_label,
};

#[cfg(test)]
mod tests;
