use crate::anthropic::{anthropic_count_tokens_handler, anthropic_messages_handler};
use crate::auth::{bearer_auth_middleware, check_spec_monitor_auth, unauthorized_response};
use crate::executor::{CancelOnDrop, DpTelemetrySummary, ExecutionRequest, RequestExecutor};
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
    try_resolve_effective_max_tokens, ApiChatMessage, ApiErrorBody, ApiErrorResponse,
    ApiFunctionCall, ApiFunctionCallDelta, ApiMessageContent, ApiToolCall, ApiToolCallChunk,
    ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatDelta, ChatLogprobs,
    ChatMessageOut, ChatTokenLogprob, ChatTopLogprob, CompletionChoice, CompletionRequest,
    CompletionResponse, HealthResponse, ModelCard, ModelsListResponse, PromptTokensDetails,
    SpecDecodeResponse, SpecDecodeToggleRequest, UsageInfo,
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
use sm75_core::metrics::{
    duration_to_ceil_us, escape_prom_label, DpMetricsSummaryView, MetricsRenderContext,
    PstateMetricsView,
};
use sm75_core::{
    EngineMetrics, KvPoolStats, ModelArch, QuantScheme, Result, SamplingParams, Sm75Error,
    SpecMode, TokenDelta, TokenLogprobEntry,
};
use sm75_engine::ENGINE_RUNTIME_NAME;
use sm75_tokenizer::{
    ChatEncodingOptions, ChatMessage, ChatToolCall, ContentPart, EncodedChatPrompt, ParsedDelta,
    ParserKind, Qwen38ChatTemplate, Qwen4ChatEncoder, Sm75Tokenizer, SpecialTokens,
    StreamOutputParser, ToolDefinition, MAX_IMAGES_PER_PROMPT,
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
pub(crate) fn is_stripped_control_token(sp: &SpecialTokens, id: u32) -> bool {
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

fn collect_image_sources(api_msgs: &[ApiChatMessage], max_images: usize) -> Result<Vec<String>> {
    let limit = max_images.min(MAX_IMAGES_PER_PROMPT);
    let mut sources = Vec::new();
    for m in api_msgs {
        if let Some(ApiMessageContent::Parts(arr)) = &m.content {
            for part in arr {
                if let crate::protocol::ApiContentPart::ImageUrl { image_url } = part {
                    if sources.len() >= limit {
                        return Err(Sm75Error::InvalidConfig(format!(
                            "request exceeds max_images_per_prompt={limit}"
                        )));
                    }
                    sources.push(image_url.url().to_string());
                }
            }
        }
    }
    Ok(sources)
}

fn build_chat_messages(
    api_msgs: &[ApiChatMessage],
    image_token_counts: &[usize],
    default_image_tokens: usize,
) -> Vec<ChatMessage> {
    let mut out_msgs = Vec::with_capacity(api_msgs.len());
    let mut img_idx = 0usize;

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
                            crate::protocol::ApiContentPart::Text { text } => {
                                parts.push(ContentPart::Text(text.clone()));
                            }
                            crate::protocol::ApiContentPart::ImageUrl { .. } => {
                                let num_visual_tokens = image_token_counts
                                    .get(img_idx)
                                    .copied()
                                    .filter(|&n| n > 0)
                                    .unwrap_or(default_image_tokens);
                                img_idx += 1;
                                parts.push(ContentPart::Image { num_visual_tokens });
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
    }
}

fn quant_label(quant: QuantScheme) -> &'static str {
    match quant {
        QuantScheme::Fp8 => "fp8",
        QuantScheme::Nvfp4Mixed => "nvfp4_mixed",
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

fn build_metrics_render_context(
    state: &ServerState,
) -> (MetricsRenderContext, KvPoolStats, Option<DpTelemetrySummary>) {
    let cfg = state.executor.config();
    let kv = state.executor.kv_stats();
    let dp = state.executor.dp_telemetry();
    let ready = state.executor.is_ready();
    let spec_enabled = state.executor.spec_enabled();
    let mut ctx = MetricsRenderContext::from_config_and_kv(cfg, &kv, ready, spec_enabled);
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
    ctx.pstate = read_pstate_status();
    (ctx, kv, dp)
}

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
            self.metrics
                .observe_request_decode_delta(new_toks, delta_us);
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
        let decode_us = if self.decode_deltas >= 1 {
            self.last_delta_at
                .map(|last| duration_to_ceil_us(last.duration_since(first)))
                .unwrap_or(0)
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

fn append_extra_prometheus_metrics(
    out: &mut String,
    model_name: &str,
    metrics: &EngineMetrics,
    kv: &KvPoolStats,
    dp: Option<&DpTelemetrySummary>,
    default_dp_islands: usize,
    ready: bool,
) {
    let m = escape_prom_label(model_name);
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
        kv.cpu_kv_bytes,
        prefix_hit,
        prefix_query,
    ));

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

#[derive(Debug, Clone, Serialize)]
struct SpecDecodeEndpointPayload {
    #[serde(flatten)]
    base: SpecDecodeResponse,
    spec_configured: bool,
    num_speculative_tokens: u32,
}

fn build_spec_response(state: &ServerState) -> SpecDecodeResponse {
    let cfg = state.executor.config();
    let method = cfg.spec_mode.method_name();
    let snapshot = state.executor.metrics().spec_snapshot(method);
    let enabled = state.executor.spec_enabled();
    SpecDecodeResponse {
        snapshot,
        enabled,
        desired_enabled: enabled,
        pending: false,
        auth_required: cfg.api_key.as_deref().map_or(false, |k| !k.is_empty()),
    }
}

fn build_spec_payload(state: &ServerState) -> SpecDecodeEndpointPayload {
    let cfg = state.executor.config();
    let spec_configured = !matches!(cfg.spec_mode, SpecMode::Off);
    let num_speculative_tokens = cfg.spec_mode.num_draft_tokens();
    SpecDecodeEndpointPayload {
        base: build_spec_response(state),
        spec_configured,
        num_speculative_tokens,
    }
}

const DEFAULT_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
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
        .route("/admin/islands", get(admin_islands_handler))
        .route("/admin/islands/{id}/stop", post(admin_stop_island_handler))
        .route(
            "/admin/islands/{id}/start",
            post(admin_start_island_handler),
        )
        .route("/admin/sleep", post(admin_sleep_handler))
        .route("/admin/wake", post(admin_wake_handler))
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

async fn health_handler(State(state): State<Arc<ServerState>>) -> Response {
    let ready = state.executor.is_ready();
    let kv = state.executor.kv_stats();
    let m = state.executor.metrics();
    let dp = state.executor.dp_telemetry();
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        status,
        Json(HealthResponse {
            status: if ready { "ok" } else { "starting" }.to_string(),
            engine_runtime: ENGINE_RUNTIME_NAME.to_string(),
            ready,
            dp_islands: dp.as_ref().map(|d| d.num_islands),
            healthy_dp_islands: dp.as_ref().map(|d| d.healthy_islands),
            gpu_to_cpu_bytes: Some(kv.gpu_to_cpu_bytes),
            cpu_to_gpu_bytes: Some(kv.cpu_to_gpu_bytes),
            prefix_cache_hits_total: Some(m.prefix_cache_hits_total.load(Ordering::Relaxed)),
            prefix_cache_queries_total: Some(m.prefix_cache_queries_total.load(Ordering::Relaxed)),
        }),
    )
        .into_response()
}

async fn admin_islands_handler(State(state): State<Arc<ServerState>>) -> Response {
    match state.executor.dp_telemetry() {
        Some(dp) => (StatusCode::OK, Json(dp)).into_response(),
        None => (
            StatusCode::OK,
            Json(serde_json::json!({ "num_islands": 0, "healthy_islands": 0, "islands": [] })),
        )
            .into_response(),
    }
}

fn admin_mutation_allowed(state: &ServerState) -> bool {
    let has_key = state
        .executor
        .config()
        .api_key
        .as_deref()
        .is_some_and(|k| !k.trim().is_empty());
    if has_key {
        return true;
    }
    matches!(
        std::env::var("SM75_ADMIN_OPEN").ok().as_deref(),
        Some("1" | "true" | "TRUE" | "yes")
    )
}

async fn admin_sleep_handler(
    State(state): State<Arc<ServerState>>,
    body: axum::body::Bytes,
) -> Response {
    if !admin_mutation_allowed(&state) {
        return (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({
                "error": "admin sleep/wake requires --api-key (or SM75_ADMIN_OPEN=1 for trusted local testing)"
            })),
        )
            .into_response();
    }
    let flush_to_disk = if body.is_empty() {
        false
    } else {
        match serde_json::from_slice::<serde_json::Value>(&body) {
            Ok(v) => v
                .get("flush_to_disk")
                .and_then(|b| b.as_bool())
                .unwrap_or(false),
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({ "error": format!("invalid JSON body: {err}") })),
                )
                    .into_response();
            }
        }
    };
    let exec = Arc::clone(&state.executor);
    let res = tokio::task::spawn_blocking(move || exec.sleep_all(flush_to_disk)).await;
    match res {
        Ok(Ok(summary)) => (StatusCode::OK, Json(summary)).into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
        Err(join_err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("sleep_all task failed: {join_err}") })),
        )
            .into_response(),
    }
}

async fn admin_wake_handler(State(state): State<Arc<ServerState>>) -> Response {
    if !admin_mutation_allowed(&state) {
        return (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({
                "error": "admin sleep/wake requires --api-key (or SM75_ADMIN_OPEN=1 for trusted local testing)"
            })),
        )
            .into_response();
    }
    let exec = Arc::clone(&state.executor);
    let res = tokio::task::spawn_blocking(move || exec.wake_all()).await;
    match res {
        Ok(Ok(summary)) => (StatusCode::OK, Json(summary)).into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
        Err(join_err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("wake_all task failed: {join_err}") })),
        )
            .into_response(),
    }
}

async fn admin_stop_island_handler(
    State(state): State<Arc<ServerState>>,
    axum::extract::Path(id): axum::extract::Path<usize>,
) -> Response {
    if !admin_mutation_allowed(&state) {
        return (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({
                "error": "admin stop/start requires --api-key (or SM75_ADMIN_OPEN=1 for trusted local testing)"
            })),
        )
            .into_response();
    }
    let exec = Arc::clone(&state.executor);
    let res = tokio::task::spawn_blocking(move || exec.stop_island(id)).await;
    match res {
        Ok(Ok(true)) => (
            StatusCode::OK,
            Json(serde_json::json!({ "status": "stopped", "island_id": id })),
        )
            .into_response(),
        Ok(Ok(false)) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": format!("island {id} not found or unsupported") })),
        )
            .into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
        Err(join_err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("stop_island task failed: {join_err}") })),
        )
            .into_response(),
    }
}

async fn admin_start_island_handler(
    State(state): State<Arc<ServerState>>,
    axum::extract::Path(id): axum::extract::Path<usize>,
) -> Response {
    if !admin_mutation_allowed(&state) {
        return (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({
                "error": "admin stop/start requires --api-key (or SM75_ADMIN_OPEN=1 for trusted local testing)"
            })),
        )
            .into_response();
    }
    let exec = Arc::clone(&state.executor);
    let res = tokio::task::spawn_blocking(move || exec.start_island(id)).await;
    match res {
        Ok(Ok(true)) => (
            StatusCode::OK,
            Json(serde_json::json!({ "status": "started", "island_id": id })),
        )
            .into_response(),
        Ok(Ok(false)) => {
            let already_running = state
                .executor
                .dp_telemetry()
                .is_some_and(|dp| dp.islands.iter().any(|i| i.island_id == id && i.healthy));
            if already_running {
                (
                    StatusCode::OK,
                    Json(serde_json::json!({ "status": "already_running", "island_id": id })),
                )
                    .into_response()
            } else {
                (
                    StatusCode::NOT_FOUND,
                    Json(serde_json::json!({ "error": format!("island {id} not found or unsupported") })),
                )
                    .into_response()
            }
        }
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response(),
        Err(join_err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("start_island task failed: {join_err}") })),
        )
            .into_response(),
    }
}

async fn models_handler(State(state): State<Arc<ServerState>>) -> Response {
    let cfg = state.executor.config();
    let dp = state.executor.dp_telemetry();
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
        max_images_per_prompt: Some(cfg.max_images_per_prompt),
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
    let mut body = metrics.render_prometheus_v3(&cfg.served_model_name, &ctx);
    append_extra_prometheus_metrics(
        &mut body,
        &cfg.served_model_name,
        &metrics,
        &kv,
        dp.as_ref(),
        cfg.topology.dp.max(1) as usize,
        ctx.ready,
    );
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

async fn spec_decode_get_handler(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
) -> Response {
    let expected = state.executor.config().api_key.as_deref();
    if !check_spec_monitor_auth(&headers, expected) {
        return unauthorized_response(
            "Invalid or missing x-api-key-hash / Bearer credential for /monitor/spec_decode",
        );
    }
    (
        StatusCode::OK,
        [(header::CACHE_CONTROL, "no-store")],
        Json(build_spec_payload(&state)),
    )
        .into_response()
}

async fn spec_decode_post_handler(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    Json(body): Json<SpecDecodeToggleRequest>,
) -> Response {
    let expected = state.executor.config().api_key.as_deref();
    if !check_spec_monitor_auth(&headers, expected) {
        return unauthorized_response(
            "Invalid or missing x-api-key-hash / Bearer credential for /monitor/spec_decode",
        );
    }
    if matches!(state.executor.config().spec_mode, SpecMode::Off) {
        return error_response(
            StatusCode::CONFLICT,
            "spec_not_configured",
            "speculative decoding is not configured for this server instance",
        );
    }
    let _ = state.executor.set_spec_enabled(body.enabled);
    (
        StatusCode::OK,
        [(header::CACHE_CONTROL, "no-store")],
        Json(build_spec_payload(&state)),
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
    if estimate_chat_prompt_bytes(&messages, &enc_opts.tools) < BLOCKING_ENCODE_THRESHOLD_BYTES {
        return match arch {
            ModelArch::Qwen4Moe35BA3B => {
                Qwen4ChatEncoder::new(&state.tokenizer).encode(&messages, &enc_opts)
            }
            ModelArch::Qwen38Dense27B => {
                state.template.encode(&state.tokenizer, &messages, &enc_opts)
            }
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

    let cfg = state.executor.config();
    let max_images = (cfg.max_images_per_prompt as usize).min(MAX_IMAGES_PER_PROMPT);
    let image_sources = match collect_image_sources(&req.messages, max_images) {
        Ok(list) => list,
        Err(e) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                e.to_string(),
            )
        }
    };

    let (images, mm_block_hashes, image_token_counts) = if image_sources.is_empty() {
        (Vec::new(), Vec::new(), Vec::new())
    } else {
        for (idx, src) in image_sources.iter().enumerate() {
            if let Err(e) = state.media_pool.validate_source_policy(src) {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("image[{idx}]: {e}"),
                );
            }
        }
        let executor = Arc::clone(&state.executor);
        let media_pool = Arc::clone(&state.media_pool);
        let permits = image_sources.len();
        let decoded_res = media_pool
            .run_blocking_with_permits(permits, move || -> Result<_> {
                let refs: Vec<&str> = image_sources.iter().map(String::as_str).collect();
                let (imgs, hashes) = match executor.decode_images_from_sources(&refs, max_images)? {
                    Some(pair) => pair,
                    None => decode_fallback_image_sources(&refs, max_images)?,
                };
                let counts = executor
                    .estimate_image_token_counts(&imgs, DEFAULT_IMAGE_TOKENS_FALLBACK)?;
                Ok((imgs, hashes, counts))
            })
            .await;
        match decoded_res {
            Ok(triple) => triple,
            Err(Sm75Error::Internal(msg)) => {
                return error_response(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg);
            }
            Err(e) => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    e.to_string(),
                )
            }
        }
    };

    let messages = build_chat_messages(
        &req.messages,
        &image_token_counts,
        DEFAULT_IMAGE_TOKENS_FALLBACK,
    );

    let enable_thinking = req.effective_enable_thinking();
    let preserve_thinking = req.effective_preserve_thinking();
    let thinking_budget = req.effective_thinking_budget();
    let reasoning_effort = req.effective_reasoning_effort();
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

    let arch = cfg.arch;
    let encoded = match encode_chat_prompt(&state, arch, messages, enc_opts).await {
        Ok(e) => e,
        Err(Sm75Error::Internal(msg)) => {
            return error_response(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg);
        }
        Err(e) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                e.to_string(),
            )
        }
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
    let prompt_opened_think = prompt_tail_opened_think(&encoded.token_ids, &state.tokenizer);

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
        Err(e) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                e.to_string(),
            )
        }
    };
    let mut telemetry = RequestTelemetryObserver::with_submitted_at(
        state.executor.metrics(),
        submitted_at,
        prompt_len_est,
    );

    let deadline = resolved_request_deadline();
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
            prompt_opened_think,
            stop_strings,
            tools,
            has_tools,
            parser_kind: state.parser_kind,
            tokenizer: Arc::clone(&state.tokenizer),
            executor: Arc::clone(&state.executor),
            deadline,
        };
        tokio::spawn(drive_chat_completion_sse(ctx, token_rx, sse_tx, telemetry));

        let stream = futures::stream::unfold(sse_rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        return Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    // Non-streaming JSON response (RAII guard cancels GPU compute if client disconnects)
    let mut cancel_guard = CancelOnDrop::new(Arc::clone(&state.executor), completion_id.clone());
    let sp = state.tokenizer.special_tokens();
    let mut inc = state.tokenizer.streaming_decoder(false);
    let mut parser = StreamOutputParser::new(state.parser_kind, tools)
        .with_tool_parsing(has_tools)
        .with_initial_thinking(prompt_opened_think)
        .with_call_id_prefix(call_prefix);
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

        let mut text_chunk = String::new();
        for &tid in &td.token_ids {
            if !is_stripped_control_token(sp, tid) {
                text_chunk.push_str(&inc.push_token(tid));
            }
        }
        let mut parsed = parser.feed(&text_chunk);
        if td.finished {
            outcome.record_finished(td.finish_reason.clone());
            if !matches!(outcome.finalize(), StreamTermination::Finished { .. }) {
                break;
            }
            let tail_str = inc.finish();
            if !tail_str.is_empty() {
                merge_parsed_delta(&mut parsed, parser.feed(&tail_str));
            }
            merge_parsed_delta(&mut parsed, parser.finish());
        }
        if let Some(c) = parsed.content {
            content.push_str(&c);
        }
        if let Some(r) = parsed.reasoning_content {
            reasoning.push_str(&r);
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
        if !stop_strings.is_empty() {
            if let Some(cut) = find_stop_cut(&content, &stop_strings) {
                content.truncate(cut);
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
        mm_block_hashes: Vec::new(),
        vision_token_positions: Vec::new(),
        enable_thinking: false,
        has_tools: false,
        first_tool_name: None,
    };

    let submitted_at = Instant::now();
    let mut token_rx = match state.executor.submit(exec_req) {
        Ok(rx) => rx,
        Err(e) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                e.to_string(),
            )
        }
    };
    let mut telemetry = RequestTelemetryObserver::with_submitted_at(
        state.executor.metrics(),
        submitted_at,
        prompt_len_est,
    );

    let deadline = resolved_request_deadline();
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
        return Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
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
        for arch in [ModelArch::Qwen4Moe35BA3B, ModelArch::Qwen38Dense27B] {
            let got = encode_chat_prompt(&state, arch, large_msgs.clone(), opts.clone())
                .await
                .unwrap();
            let exp = match arch {
                ModelArch::Qwen4Moe35BA3B => {
                    Qwen4ChatEncoder::new(&tok).encode(&large_msgs, &opts).unwrap()
                }
                ModelArch::Qwen38Dense27B => state.template.encode(&tok, &large_msgs, &opts).unwrap(),
            };
            assert_eq!(got.token_ids, exp.token_ids);
            assert_eq!(got.vision_token_positions, exp.vision_token_positions);
        }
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

        // Verify /monitor/spec_decode returns spec_configured + num_speculative_tokens and toggles cleanly.
        let (st_sp, _, body_sp) = http_call(addr, "GET", "/monitor/spec_decode", &[], None).await;
        assert_eq!(st_sp, 200);
        let sp_val: serde_json::Value = serde_json::from_str(&body_sp).unwrap();
        assert_eq!(sp_val["spec_configured"], true);
        assert_eq!(sp_val["num_speculative_tokens"], 7);
        assert_eq!(sp_val["enabled"], true);

        let (st_off, _, body_off) = http_call(
            addr,
            "POST",
            "/monitor/spec_decode",
            &[],
            Some(r#"{"enabled":false}"#),
        )
        .await;
        assert_eq!(st_off, 200);
        let off_val: serde_json::Value = serde_json::from_str(&body_off).unwrap();
        assert_eq!(off_val["enabled"], false);
        assert_eq!(off_val["desired_enabled"], false);
    }

    #[tokio::test]
    async fn monitor_spec_decode_returns_409_when_unconfigured() {
        let mut cfg = sm75_core::Sm75Config::default();
        cfg.spec_mode = SpecMode::Off;
        cfg.api_key = None;
        cfg.normalize_and_validate().unwrap();

        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(crate::executor::EchoMockExecutor::new(cfg, Arc::clone(&tok)));
        let state = Arc::new(ServerState::new(exec, tok));
        let addr = spawn_routes_test_server(state).await;

        let (st_get, _, body_get) = http_call(addr, "GET", "/monitor/spec_decode", &[], None).await;
        assert_eq!(st_get, 200);
        let get_val: serde_json::Value = serde_json::from_str(&body_get).unwrap();
        assert_eq!(get_val["spec_configured"], false);
        assert_eq!(get_val["num_speculative_tokens"], 0);

        let (st_post, _, _) = http_call(
            addr,
            "POST",
            "/monitor/spec_decode",
            &[],
            Some(r#"{"enabled":true}"#),
        )
        .await;
        assert_eq!(st_post, 409);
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
    async fn admin_start_island_returns_ok_when_already_running_and_not_found_when_missing() {
        use sm75_core::{EngineHandle, Sm75Config};

        struct IslandMockExecutor {
            inner: crate::executor::EchoMockExecutor,
        }
        impl EngineHandle for IslandMockExecutor {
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
        impl RequestExecutor for IslandMockExecutor {
            fn submit(
                &self,
                req: ExecutionRequest,
            ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
                self.inner.submit(req)
            }
            fn cancel(&self, request_id: &str) {
                self.inner.cancel(request_id)
            }
            fn dp_telemetry(&self) -> Option<crate::executor::DpTelemetrySummary> {
                Some(crate::executor::DpTelemetrySummary {
                    num_islands: 2,
                    healthy_islands: 1,
                    islands: vec![
                        crate::executor::DpIslandMetric {
                            island_id: 0,
                            healthy: true,
                            ..Default::default()
                        },
                        crate::executor::DpIslandMetric {
                            island_id: 1,
                            healthy: false,
                            ..Default::default()
                        },
                    ],
                    ..Default::default()
                })
            }
            fn start_island(&self, _island_id: usize) -> Result<bool> {
                Ok(false)
            }
        }

        let mut cfg = Sm75Config::default();
        cfg.api_key = Some("secret".to_string());
        cfg.normalize_and_validate().unwrap();
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(IslandMockExecutor {
            inner: crate::executor::EchoMockExecutor::new(cfg, Arc::clone(&tok)),
        });
        let state = Arc::new(ServerState::new(exec, tok));
        let addr = spawn_routes_test_server(state).await;

        let (st0, _, body0) = http_call(
            addr,
            "POST",
            "/admin/islands/0/start",
            &[("authorization", "Bearer secret")],
            None,
        )
        .await;
        assert_eq!(st0, 200, "body: {body0}");
        let v0: serde_json::Value = serde_json::from_str(&body0).unwrap();
        assert_eq!(v0["status"], "already_running");
        assert_eq!(v0["island_id"], 0);

        let (st9, _, body9) = http_call(
            addr,
            "POST",
            "/admin/islands/9/start",
            &[("authorization", "Bearer secret")],
            None,
        )
        .await;
        assert_eq!(st9, 404, "body: {body9}");
    }

    #[tokio::test]
    async fn admin_sleep_and_wake_enforce_auth_gating() {
        use sm75_core::{EngineHandle, Sm75Config};

        struct SleepWakeMockExecutor {
            inner: crate::executor::EchoMockExecutor,
        }
        impl EngineHandle for SleepWakeMockExecutor {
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
        impl RequestExecutor for SleepWakeMockExecutor {
            fn submit(
                &self,
                req: ExecutionRequest,
            ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
                self.inner.submit(req)
            }
            fn cancel(&self, request_id: &str) {
                self.inner.cancel(request_id)
            }
            fn sleep_all(&self, flush_to_disk: bool) -> Result<serde_json::Value> {
                Ok(serde_json::json!({
                    "stopped_islands": 2,
                    "flush_to_disk": flush_to_disk,
                }))
            }
            fn wake_all(&self) -> Result<serde_json::Value> {
                Ok(serde_json::json!({
                    "started_islands": 2,
                }))
            }
        }

        // Closed mode: no api_key (and SM75_ADMIN_OPEN not set) -> 403.
        let mut closed_cfg = Sm75Config::default();
        closed_cfg.api_key = None;
        closed_cfg.normalize_and_validate().unwrap();
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let closed_exec = Arc::new(SleepWakeMockExecutor {
            inner: crate::executor::EchoMockExecutor::new(closed_cfg, Arc::clone(&tok)),
        });
        let closed_addr = spawn_routes_test_server(Arc::new(ServerState::new(
            closed_exec,
            Arc::clone(&tok),
        )))
        .await;

        let (st_sleep_closed, _, body_sc) =
            http_call(closed_addr, "POST", "/admin/sleep", &[], None).await;
        assert_eq!(st_sleep_closed, 403, "body: {body_sc}");
        let (st_wake_closed, _, body_wc) =
            http_call(closed_addr, "POST", "/admin/wake", &[], None).await;
        assert_eq!(st_wake_closed, 403, "body: {body_wc}");

        // Open mode: api_key configured + valid Bearer token -> 200.
        let mut open_cfg = Sm75Config::default();
        open_cfg.api_key = Some("secret".to_string());
        open_cfg.normalize_and_validate().unwrap();
        let open_exec = Arc::new(SleepWakeMockExecutor {
            inner: crate::executor::EchoMockExecutor::new(open_cfg, Arc::clone(&tok)),
        });
        let open_addr =
            spawn_routes_test_server(Arc::new(ServerState::new(open_exec, tok))).await;

        let (st_sleep_open, _, body_so) = http_call(
            open_addr,
            "POST",
            "/admin/sleep",
            &[
                ("authorization", "Bearer secret"),
                ("content-type", "application/json"),
            ],
            Some(r#"{"flush_to_disk": true}"#),
        )
        .await;
        assert_eq!(st_sleep_open, 200, "body: {body_so}");
        let vs: serde_json::Value = serde_json::from_str(&body_so).unwrap();
        assert_eq!(vs["stopped_islands"], 2);
        assert_eq!(vs["flush_to_disk"], true);

        let (st_wake_open, _, body_wo) = http_call(
            open_addr,
            "POST",
            "/admin/wake",
            &[("authorization", "Bearer secret")],
            None,
        )
        .await;
        assert_eq!(st_wake_open, 200, "body: {body_wo}");
        let vw: serde_json::Value = serde_json::from_str(&body_wo).unwrap();
        assert_eq!(vw["started_islands"], 2);
    }
}
