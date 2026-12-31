use crate::attachments::AttachmentStore;
use crate::auth::{ApiKeyAuthResult, AuthPrincipal, AuthService};
use crate::config::{AppError, AppResult, ConsoleConfig};
use crate::db::{Db, DefaultSamplingConfig, UsageLogEntry};
use crate::dsh_pool::DshProxyIdentity;
use crate::rt_schema::{media_limits_for_rt_config, round_clean_f64, MediaLimits};
use crate::supervisor::EngineSupervisor;
use axum::body::{Body, Bytes};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::Response;
use futures::StreamExt;
use serde_json::{json, Map, Value};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;

const MAX_GATEWAY_BODY_BYTES: usize = 64 * 1024 * 1024;
pub const DEFAULT_CHAT_MAX_TOKENS: u32 = 16_384;

/// Returns `true` when the `/v1/*` subpath targets Anthropic Messages endpoints (`/v1/messages*`).
pub fn is_anthropic_v1_route(sub_path: &str) -> bool {
    let clean = sub_path.trim_start_matches('/');
    clean == "messages" || clean.starts_with("messages/")
}

/// Convert a console `AppError` into a standard Anthropic API JSON error envelope:
/// `{"type":"error","error":{"type":"...","message":"..."}}`.
pub fn anthropic_error_response(err: &AppError) -> Response {
    let (status, err_type, message) = match err {
        AppError::Unauthorized(m) => (StatusCode::UNAUTHORIZED, "authentication_error", m.as_str()),
        AppError::Forbidden { message, .. } => (StatusCode::FORBIDDEN, "permission_error", message.as_str()),
        AppError::BadRequest(m) => (StatusCode::BAD_REQUEST, "invalid_request_error", m.as_str()),
        AppError::NotFound(m) => (StatusCode::NOT_FOUND, "not_found_error", m.as_str()),
        AppError::Conflict(m) => (StatusCode::CONFLICT, "invalid_request_error", m.as_str()),
        AppError::PayloadTooLarge(m) => (
            StatusCode::PAYLOAD_TOO_LARGE,
            "request_too_large",
            m.as_str(),
        ),
        AppError::Unprocessable(m) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_request_error",
            m.as_str(),
        ),
        AppError::TooManyRequests { message, .. } => (
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            message.as_str(),
        ),
        AppError::ServiceUnavailable(m) => (
            StatusCode::SERVICE_UNAVAILABLE,
            "overloaded_error",
            m.as_str(),
        ),
        AppError::BadGateway(m) => (StatusCode::BAD_GATEWAY, "api_error", m.as_str()),
        AppError::Internal(m) => (StatusCode::INTERNAL_SERVER_ERROR, "api_error", m.as_str()),
    };
    let body = serde_json::to_vec(&json!({
        "type": "error",
        "error": {
            "type": err_type,
            "message": message,
        }
    }))
    .unwrap_or_else(|_| {
        b"{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"internal error\"}}"
            .to_vec()
    });
    let mut resp = Response::new(Body::from(body));
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-store"),
    );
    resp
}

fn insert_if_absent_or_null(obj: &mut Map<String, Value>, key: &str, value: Value) -> bool {
    let missing_or_null = match obj.get(key) {
        None => true,
        Some(Value::Null) => true,
        Some(_) => false,
    };
    if missing_or_null {
        obj.insert(key.to_string(), value);
        true
    } else {
        false
    }
}

/// Apply global default sampling ONLY to absent or `null` protocol-safe fields for `/v1/*`
/// generation endpoints when `defaults.apply_to_gateway == true`. Never overrides caller values.
pub fn apply_gateway_default_sampling(
    clean_sub: &str,
    body_obj: &mut Map<String, Value>,
    defaults: &DefaultSamplingConfig,
) -> bool {
    if !defaults.apply_to_gateway {
        return false;
    }
    let mut changed = false;
    match clean_sub {
        "chat/completions" => {
            if let Some(v) = defaults.temperature {
                changed |= insert_if_absent_or_null(body_obj, "temperature", json!(v));
            }
            if let Some(v) = defaults.top_p {
                changed |= insert_if_absent_or_null(body_obj, "top_p", json!(v));
            }
            if let Some(v) = defaults.top_k {
                changed |= insert_if_absent_or_null(body_obj, "top_k", json!(v));
            }
            if let Some(v) = defaults.min_p {
                changed |= insert_if_absent_or_null(body_obj, "min_p", json!(v));
            }
            if let Some(v) = defaults.presence_penalty {
                changed |= insert_if_absent_or_null(body_obj, "presence_penalty", json!(v));
            }
            if let Some(v) = defaults.frequency_penalty {
                changed |= insert_if_absent_or_null(body_obj, "frequency_penalty", json!(v));
            }
            if let Some(v) = defaults.repetition_penalty {
                changed |= insert_if_absent_or_null(body_obj, "repetition_penalty", json!(v));
            }
            let has_max_completion = body_obj
                .get("max_completion_tokens")
                .is_some_and(|v| !v.is_null());
            if !has_max_completion {
                if let Some(v) = defaults.max_tokens.filter(|&n| n > 0) {
                    changed |= insert_if_absent_or_null(body_obj, "max_tokens", json!(v));
                }
            }
            if let Some(ref sys) = defaults.system_prompt {
                if !sys.trim().is_empty() {
                    if let Some(Value::Array(msgs)) = body_obj.get_mut("messages") {
                        let has_sys = msgs.iter().any(|m| {
                            matches!(
                                m.get("role").and_then(Value::as_str),
                                Some("system") | Some("developer")
                            )
                        });
                        if !has_sys {
                            msgs.insert(0, json!({ "role": "system", "content": sys }));
                            changed = true;
                        }
                    }
                }
            }
        }
        "completions" => {
            if let Some(v) = defaults.temperature {
                changed |= insert_if_absent_or_null(body_obj, "temperature", json!(v));
            }
            if let Some(v) = defaults.top_p {
                changed |= insert_if_absent_or_null(body_obj, "top_p", json!(v));
            }
            if let Some(v) = defaults.top_k {
                changed |= insert_if_absent_or_null(body_obj, "top_k", json!(v));
            }
            if let Some(v) = defaults.min_p {
                changed |= insert_if_absent_or_null(body_obj, "min_p", json!(v));
            }
            if let Some(v) = defaults.max_tokens.filter(|&n| n > 0) {
                changed |= insert_if_absent_or_null(body_obj, "max_tokens", json!(v));
            }
            if let Some(v) = defaults.presence_penalty {
                changed |= insert_if_absent_or_null(body_obj, "presence_penalty", json!(v));
            }
            if let Some(v) = defaults.frequency_penalty {
                changed |= insert_if_absent_or_null(body_obj, "frequency_penalty", json!(v));
            }
            if let Some(v) = defaults.repetition_penalty {
                changed |= insert_if_absent_or_null(body_obj, "repetition_penalty", json!(v));
            }
        }
        "responses" => {
            if let Some(v) = defaults.temperature {
                changed |= insert_if_absent_or_null(body_obj, "temperature", json!(v));
            }
            if let Some(v) = defaults.top_p {
                changed |= insert_if_absent_or_null(body_obj, "top_p", json!(v));
            }
            if let Some(v) = defaults.max_tokens.filter(|&n| n > 0) {
                changed |= insert_if_absent_or_null(body_obj, "max_output_tokens", json!(v));
            }
            if let Some(ref sys) = defaults.system_prompt {
                if !sys.trim().is_empty() {
                    changed |= insert_if_absent_or_null(body_obj, "instructions", json!(sys));
                }
            }
        }
        "messages" => {
            if let Some(v) = defaults.temperature {
                changed |= insert_if_absent_or_null(body_obj, "temperature", json!(v));
            }
            if let Some(v) = defaults.top_p {
                changed |= insert_if_absent_or_null(body_obj, "top_p", json!(v));
            }
            if let Some(v) = defaults.top_k {
                changed |= insert_if_absent_or_null(body_obj, "top_k", json!(v));
            }
            if let Some(v) = defaults.max_tokens.filter(|&n| n > 0) {
                changed |= insert_if_absent_or_null(body_obj, "max_tokens", json!(v));
            }
            if let Some(ref sys) = defaults.system_prompt {
                if !sys.trim().is_empty() {
                    changed |= insert_if_absent_or_null(body_obj, "system", json!(sys));
                }
            }
        }
        "messages/count_tokens" => {
            // Parity with `/v1/messages`: inject default `system` prompt when absent so token counts match!
            if let Some(ref sys) = defaults.system_prompt {
                if !sys.trim().is_empty() {
                    changed |= insert_if_absent_or_null(body_obj, "system", json!(sys));
                }
            }
        }
        _ => {}
    }
    changed
}

/// Extract request retry count, tool errors in trailing tool messages, and optional tool_ms header.
fn extract_request_telemetry_hints(
    headers: &HeaderMap,
    parsed_body: Option<&Value>,
) -> (i64, i64, i64, String) {
    let retries = headers
        .get("x-stainless-retry-count")
        .or_else(|| headers.get("x-retry-count"))
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<i64>().ok())
        .map(|n| if n > 0 { 1 } else { 0 })
        .unwrap_or(0);

    let hdr_tool_errors = headers
        .get("x-sm75-tool-errors")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<i64>().ok())
        .unwrap_or(0)
        .max(0);
    let body_tool_errors = parsed_body
        .map(count_trailing_tool_errors)
        .unwrap_or(0);
    let tool_errors = hdr_tool_errors.max(body_tool_errors);

    let tool_ms = headers
        .get("x-sm75-tool-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<i64>().ok())
        .unwrap_or(0)
        .max(0);

    let conversation_id = headers
        .get("x-dsh-session-id")
        .or_else(|| headers.get("x-session-id"))
        .or_else(|| headers.get("x-conversation-id"))
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= 128)
        .map(str::to_string)
        .or_else(|| {
            parsed_body
                .and_then(|v| v.get("metadata"))
                .and_then(Value::as_object)
                .and_then(|m| {
                    m.get("session_id")
                        .or_else(|| m.get("sessionId"))
                        .or_else(|| m.get("conversation_id"))
                        .or_else(|| m.get("conversationId"))
                        .and_then(Value::as_str)
                })
                .map(str::trim)
                .filter(|s| !s.is_empty() && s.len() <= 128)
                .map(str::to_string)
        })
        .unwrap_or_default();

    (retries, tool_errors, tool_ms, conversation_id)
}

/// Inspect ONLY tool-result messages arriving strictly after the last `assistant` message
/// so each tool error is counted at most once across multi-turn agent loops.
fn count_trailing_tool_errors(body: &Value) -> i64 {
    let Some(msgs) = body.get("messages").and_then(Value::as_array) else {
        return 0;
    };
    let start_idx = msgs
        .iter()
        .rposition(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
        .map(|i| i + 1)
        .unwrap_or(0);
    let mut errors = 0i64;
    for msg in &msgs[start_idx..] {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "tool" {
            if msg.get("is_error").and_then(Value::as_bool) == Some(true)
                || msg.get("isError").and_then(Value::as_bool) == Some(true)
            {
                errors += 1;
            } else if let Some(s) = msg.get("content").and_then(Value::as_str) {
                if let Ok(parsed) = serde_json::from_str::<Value>(s) {
                    if parsed.get("is_error").and_then(Value::as_bool) == Some(true)
                        || parsed.get("isError").and_then(Value::as_bool) == Some(true)
                    {
                        errors += 1;
                    }
                }
            }
        } else if role == "user" {
            if let Some(parts) = msg.get("content").and_then(Value::as_array) {
                for p in parts {
                    if p.get("type").and_then(Value::as_str) == Some("tool_result")
                        && p.get("is_error").and_then(Value::as_bool) == Some(true)
                    {
                        errors += 1;
                    }
                }
            }
        }
    }
    errors
}

/// Fast, zero-buffering streaming/JSON usage & latency accumulator shared by all 3 traffic sources
/// (`workbench`, `chat`, `api`) across OpenAI Chat/Responses and Anthropic Messages protocols.
#[derive(Debug)]
pub struct StreamUsageAccumulator {
    t0: Instant,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub cached_tokens: i64,
    pub explicit_reasoning_tokens: i64,
    pub counted_reasoning_chunks: i64,
    pub ttft_ms: Option<f64>,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    tool_call_keys: HashSet<String>,
    pub non_stream_tool_calls: i64,
    content_chars: usize,
    reasoning_chars: usize,
}

impl StreamUsageAccumulator {
    pub fn new(t0: Instant) -> Self {
        Self {
            t0,
            prompt_tokens: 0,
            completion_tokens: 0,
            cached_tokens: 0,
            explicit_reasoning_tokens: 0,
            counted_reasoning_chunks: 0,
            ttft_ms: None,
            first_token_at: None,
            last_token_at: None,
            tool_call_keys: HashSet::new(),
            non_stream_tool_calls: 0,
            content_chars: 0,
            reasoning_chars: 0,
        }
    }

    fn mark_token_event(&mut self) {
        let now = Instant::now();
        if self.ttft_ms.is_none() {
            self.ttft_ms = Some(round_clean_f64(
                now.saturating_duration_since(self.t0).as_secs_f64() * 1000.0,
                2,
            ));
            self.first_token_at = Some(now);
        }
        self.last_token_at = Some(now);
    }

    pub fn consume_sse_line(&mut self, line: &str) {
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            return;
        };
        if data.is_empty() || data == "[DONE]" {
            return;
        }
        let Ok(val) = serde_json::from_str::<Value>(data) else {
            return;
        };
        self.consume_sse_event_json(&val);
    }

    pub fn consume_sse_event_json(&mut self, val: &Value) {
        if let Some((pt, ct, cached, rt)) = extract_json_usage_full(val) {
            self.prompt_tokens = self.prompt_tokens.max(pt);
            self.completion_tokens = self.completion_tokens.max(ct);
            self.cached_tokens = self.cached_tokens.max(cached);
            self.explicit_reasoning_tokens = self.explicit_reasoning_tokens.max(rt);
        }

        // 1. OpenAI Chat Completions delta
        if let Some(choice) = val
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
        {
            if let Some(delta) = choice.get("delta") {
                if let Some(c) = delta.get("content").and_then(Value::as_str) {
                    if !c.is_empty() {
                        self.content_chars += c.chars().count();
                        self.mark_token_event();
                    }
                }
                if let Some(r) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                {
                    if !r.is_empty() {
                        self.reasoning_chars += r.chars().count();
                        self.counted_reasoning_chunks += 1;
                        self.mark_token_event();
                    }
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                    if !tcs.is_empty() {
                        self.mark_token_event();
                    }
                    for (pos, tc) in tcs.iter().enumerate() {
                        let key = tc
                            .get("index")
                            .and_then(Value::as_u64)
                            .map(|idx| format!("idx:{idx}"))
                            .or_else(|| {
                                tc.get("id")
                                    .and_then(Value::as_str)
                                    .filter(|s| !s.is_empty())
                                    .map(|s| format!("id:{s}"))
                            })
                            .unwrap_or_else(|| format!("pos:{pos}"));
                        self.tool_call_keys.insert(key);
                    }
                }
            }
        }

        // 2. Anthropic Messages SSE & OpenAI Responses SSE
        if let Some(ev_type) = val.get("type").and_then(Value::as_str) {
            match ev_type {
                "content_block_start" => {
                    if let Some(cb) = val.get("content_block") {
                        if cb.get("type").and_then(Value::as_str) == Some("tool_use") {
                            let key = cb
                                .get("id")
                                .and_then(Value::as_str)
                                .map(|s| format!("anth:{s}"))
                                .or_else(|| {
                                    val.get("index")
                                        .and_then(Value::as_u64)
                                        .map(|i| format!("anth_idx:{i}"))
                                })
                                .unwrap_or_else(|| format!("anth_{}", self.tool_call_keys.len()));
                            self.tool_call_keys.insert(key);
                            self.mark_token_event();
                        }
                    }
                }
                "content_block_delta" => {
                    if let Some(delta) = val.get("delta") {
                        if let Some(t) = delta.get("text").and_then(Value::as_str) {
                            if !t.is_empty() {
                                self.content_chars += t.chars().count();
                                self.mark_token_event();
                            }
                        }
                        if let Some(th) = delta.get("thinking").and_then(Value::as_str) {
                            if !th.is_empty() {
                                self.reasoning_chars += th.chars().count();
                                self.counted_reasoning_chunks += 1;
                                self.mark_token_event();
                            }
                        }
                        if let Some(pj) = delta.get("partial_json").and_then(Value::as_str) {
                            if !pj.is_empty() {
                                self.mark_token_event();
                            }
                        }
                    }
                }
                "response.output_text.delta" => {
                    if let Some(d) = val.get("delta").and_then(Value::as_str) {
                        if !d.is_empty() {
                            self.content_chars += d.chars().count();
                            self.mark_token_event();
                        }
                    }
                }
                "response.reasoning_summary_text.delta" | "response.reasoning.delta" => {
                    if let Some(d) = val.get("delta").and_then(Value::as_str) {
                        if !d.is_empty() {
                            self.reasoning_chars += d.chars().count();
                            self.counted_reasoning_chunks += 1;
                            self.mark_token_event();
                        }
                    }
                }
                "response.function_call_arguments.delta" => {
                    self.mark_token_event();
                }
                "response.output_item.added" => {
                    if let Some(item) = val.get("item") {
                        if item.get("type").and_then(Value::as_str) == Some("function_call") {
                            let key = item
                                .get("call_id")
                                .or_else(|| item.get("id"))
                                .and_then(Value::as_str)
                                .map(|s| format!("resp:{s}"))
                                .unwrap_or_else(|| format!("resp_{}", self.tool_call_keys.len()));
                            self.tool_call_keys.insert(key);
                            self.mark_token_event();
                        }
                    }
                }
                _ => {}
            }
        }
    }

    pub fn consume_non_stream_json(&mut self, val: &Value) {
        if let Some((pt, ct, cached, rt)) = extract_json_usage_full(val) {
            self.prompt_tokens = self.prompt_tokens.max(pt);
            self.completion_tokens = self.completion_tokens.max(ct);
            self.cached_tokens = self.cached_tokens.max(cached);
            self.explicit_reasoning_tokens = self.explicit_reasoning_tokens.max(rt);
        }
        // OpenAI Chat Completions JSON
        if let Some(msg) = val
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .and_then(|c| c.get("message"))
        {
            if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                self.non_stream_tool_calls = self.non_stream_tool_calls.max(tcs.len() as i64);
            }
            if let Some(c) = msg.get("content").and_then(Value::as_str) {
                self.content_chars += c.chars().count();
            }
            if let Some(r) = msg
                .get("reasoning_content")
                .or_else(|| msg.get("reasoning"))
                .and_then(Value::as_str)
            {
                self.reasoning_chars += r.chars().count();
            }
        }
        // Anthropic Messages JSON
        if let Some(blocks) = val.get("content").and_then(Value::as_array) {
            let mut tc_count = 0i64;
            for b in blocks {
                match b.get("type").and_then(Value::as_str) {
                    Some("tool_use") => tc_count += 1,
                    Some("thinking") => {
                        if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                            self.reasoning_chars += t.chars().count();
                        }
                    }
                    Some("text") => {
                        if let Some(t) = b.get("text").and_then(Value::as_str) {
                            self.content_chars += t.chars().count();
                        }
                    }
                    _ => {}
                }
            }
            self.non_stream_tool_calls = self.non_stream_tool_calls.max(tc_count);
        }
        // OpenAI Responses JSON
        if let Some(output) = val.get("output").and_then(Value::as_array) {
            let tc_count = output
                .iter()
                .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call"))
                .count() as i64;
            self.non_stream_tool_calls = self.non_stream_tool_calls.max(tc_count);
        }
    }

    pub fn reasoning_tokens(&self) -> i64 {
        if self.explicit_reasoning_tokens > 0 {
            if self.completion_tokens > 0 {
                return self.explicit_reasoning_tokens.min(self.completion_tokens);
            }
            return self.explicit_reasoning_tokens;
        }
        if self.counted_reasoning_chunks > 0 {
            if self.completion_tokens > 0 {
                return self.counted_reasoning_chunks.min(self.completion_tokens);
            }
            return self.counted_reasoning_chunks;
        }
        if self.reasoning_chars > 0 && self.completion_tokens > 0 {
            let total_chars = (self.reasoning_chars + self.content_chars).max(1) as f64;
            let est = ((self.reasoning_chars as f64 / total_chars) * (self.completion_tokens as f64))
                .round() as i64;
            return est.clamp(1, self.completion_tokens);
        }
        0
    }

    pub fn tool_calls(&self) -> i64 {
        (self.tool_call_keys.len() as i64).max(self.non_stream_tool_calls)
    }

    pub fn compute_decode_tps(&self, duration_ms: i64) -> f64 {
        if self.completion_tokens <= 0 {
            return 0.0;
        }
        if let (Some(first), Some(last)) = (self.first_token_at, self.last_token_at) {
            let decode_secs = last.saturating_duration_since(first).as_secs_f64();
            if self.completion_tokens > 1 && decode_secs >= 0.005 {
                return round_clean_f64(((self.completion_tokens - 1) as f64) / decode_secs, 2);
            }
        }
        let ttft = self.ttft_ms.unwrap_or(0.0);
        let gen_ms = (duration_ms as f64 - ttft).max(0.0);
        if gen_ms >= 5.0 {
            round_clean_f64((self.completion_tokens as f64) / (gen_ms / 1000.0), 2)
        } else if duration_ms > 0 {
            round_clean_f64((self.completion_tokens as f64) / ((duration_ms as f64) / 1000.0), 2)
        } else {
            0.0
        }
    }
}

fn percent_decode_once(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            ) {
                out.push(((hi << 4) | lo) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn percent_decode_multi(raw: &str) -> String {
    let mut cur = raw.to_string();
    for _ in 0..3 {
        let next = percent_decode_once(&cur);
        if next == cur {
            break;
        }
        cur = next;
    }
    cur
}

fn has_forbidden_path_chars(s: &str) -> bool {
    s.bytes()
        .any(|b| matches!(b, b'\0' | b'\r' | b'\n' | b'\\' | b'?' | b'#' | b'@'))
}

fn has_traversal_or_empty_segment(clean: &str) -> bool {
    if clean.is_empty() {
        return true;
    }
    for seg in clean.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return true;
        }
    }
    false
}

/// Validate and normalize a `/v1/*` or `/internal/dsh-v1/*` inference subpath.
/// - Always rejects raw or percent-decoded `..`/`.`/empty segments, `\`, `\0`, `\r`, `\n`, `?`, `#`, `@`.
/// - When `strict_dsh == true` (always on `/internal/dsh-v1/*`, and on non-admin personal keys on `/v1/*`),
///   restricts paths strictly to the inference allowlist (`models`, `chat/completions`, `completions`,
///   `messages`, `messages/count_tokens`, `responses`, `responses/<safe-id>`), blocking `runtime/config`
///   and any non-inference engine endpoints.
pub fn validate_v1_inference_subpath(sub_path: &str, strict_dsh: bool) -> AppResult<String> {
    let decoded = percent_decode_multi(sub_path);
    if has_forbidden_path_chars(sub_path) || has_forbidden_path_chars(&decoded) {
        return Err(AppError::BadRequest("无效的推理请求路径".to_string()));
    }
    let clean_raw = sub_path.trim_start_matches('/');
    let clean_decoded = decoded.trim_start_matches('/');
    if has_traversal_or_empty_segment(clean_raw) || has_traversal_or_empty_segment(clean_decoded) {
        return Err(AppError::BadRequest("无效的推理请求路径".to_string()));
    }
    // Reject encoded path separators or dots (`%2f`, `%2e`, `%5c`, etc.)
    if clean_raw != clean_decoded && clean_decoded.contains('/') {
        return Err(AppError::BadRequest("无效的推理请求路径".to_string()));
    }
    if strict_dsh {
        let allowed = matches!(
            clean_decoded,
            "models"
                | "chat/completions"
                | "completions"
                | "messages"
                | "messages/count_tokens"
                | "responses"
        ) || clean_decoded
            .strip_prefix("responses/")
            .is_some_and(|id| {
                !id.is_empty()
                    && id.len() <= 128
                    && id != "."
                    && id != ".."
                    && !id.contains("..")
                    && id
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
            });
        if !allowed {
            return Err(AppError::BadRequest(format!(
                "不允许的推理代理路径: /v1/{clean_decoded}"
            )));
        }
    }
    Ok(clean_raw.to_string())
}

/// Ensure DSH streaming `/chat/completions` payloads request `stream_options.include_usage = true`
/// even when `stream_options` is absent, `null`, or `{}` without `include_usage`.
fn ensure_dsh_stream_include_usage(body_obj: &mut Map<String, Value>) -> bool {
    let is_streaming_req = body_obj
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !is_streaming_req {
        return false;
    }
    match body_obj.get_mut("stream_options") {
        Some(Value::Object(opts)) => {
            if opts.contains_key("include_usage") {
                false
            } else {
                opts.insert("include_usage".to_string(), json!(true));
                true
            }
        }
        None | Some(Value::Null) => {
            body_obj.insert("stream_options".to_string(), json!({ "include_usage": true }));
            true
        }
        Some(_) => false,
    }
}

/// Fast, zero-buffering loopback proxy `/internal/dsh-v1/*` for Workbench DSH workers,
/// recording 100% of Workbench inference requests into `usage_logs` with `source = "workbench"`.
#[allow(clippy::too_many_arguments)]
pub async fn proxy_internal_dsh_v1(
    cfg: &ConsoleConfig,
    db: Arc<Db>,
    http: &reqwest::Client,
    identity: DshProxyIdentity,
    method: Method,
    sub_path: &str,
    query: Option<&str>,
    req_headers: HeaderMap,
    body_bytes: Bytes,
) -> AppResult<Response> {
    let is_anthropic = is_anthropic_v1_route(sub_path);
    match proxy_internal_dsh_v1_inner(
        cfg,
        db,
        http,
        identity,
        method,
        sub_path,
        query,
        req_headers,
        body_bytes,
    )
    .await
    {
        Ok(resp) => Ok(resp),
        Err(err) if is_anthropic => Ok(anthropic_error_response(&err)),
        Err(err) => Err(err),
    }
}

#[allow(clippy::too_many_arguments)]
async fn proxy_internal_dsh_v1_inner(
    cfg: &ConsoleConfig,
    db: Arc<Db>,
    http: &reqwest::Client,
    identity: DshProxyIdentity,
    method: Method,
    sub_path: &str,
    query: Option<&str>,
    req_headers: HeaderMap,
    body_bytes: Bytes,
) -> AppResult<Response> {
    if body_bytes.len() > MAX_GATEWAY_BODY_BYTES {
        return Err(AppError::PayloadTooLarge("请求体超过 64 MiB 上限".to_string()));
    }

    let mut parsed_body: Option<Value> = if !body_bytes.is_empty() {
        serde_json::from_slice(&body_bytes).ok()
    } else {
        None
    };
    let requested_model = parsed_body
        .as_ref()
        .and_then(|v| v.get("model"))
        .and_then(Value::as_str)
        .map(str::to_string);

    let clean_sub = validate_v1_inference_subpath(sub_path, true)?;
    let is_generation_route = method == Method::POST
        && clean_sub != "messages/count_tokens"
        && matches!(
            clean_sub.as_str(),
            "chat/completions" | "completions" | "messages" | "responses"
        );

    let (retries, tool_errors, tool_ms, conversation_id) =
        extract_request_telemetry_hints(&req_headers, parsed_body.as_ref());

    // Ensure streaming OpenAI chat completions from DSH always request exact final usage stats
    // (including when `stream_options` is absent, `null`, or `{}` without `include_usage`).
    let mut forward_body_bytes: Vec<u8> = body_bytes.to_vec();
    if method == Method::POST && clean_sub == "chat/completions" {
        if let Some(Value::Object(ref mut body_obj)) = parsed_body {
            if ensure_dsh_stream_include_usage(body_obj) {
                if let Ok(encoded) = serde_json::to_vec(&parsed_body) {
                    forward_body_bytes = encoded;
                }
            }
        }
    }

    let internal_key = db.get_engine_api_key()?;
    let upstream_url = match query {
        Some(q) if !q.is_empty() => format!("{}/v1/{clean_sub}?{q}", cfg.engine_base_url()),
        _ => format!("{}/v1/{clean_sub}", cfg.engine_base_url()),
    };

    let t0 = Instant::now();
    let req_method =
        reqwest::Method::from_bytes(method.as_str().as_bytes()).unwrap_or(reqwest::Method::POST);
    let mut builder = http.request(req_method, &upstream_url);

    for (name, val) in req_headers.iter() {
        let lower = name.as_str().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "host"
                | "connection"
                | "authorization"
                | "cookie"
                | "x-api-key"
                | "content-length"
                | "accept-encoding"
        ) {
            continue;
        }
        if let Ok(v) = val.to_str() {
            builder = builder.header(name.as_str(), v);
        }
    }
    if !internal_key.is_empty() {
        builder = builder.bearer_auth(&internal_key);
        builder = builder.header("x-api-key", &internal_key);
    }
    if !forward_body_bytes.is_empty() {
        builder = builder.body(forward_body_bytes);
    }

    let upstream = builder
        .send()
        .await
        .map_err(|e| AppError::BadGateway(format!("推理引擎连接失败: {e}")))?;

    let status_u16 = upstream.status().as_u16();
    let status = StatusCode::from_u16(status_u16).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = upstream
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    let is_sse = content_type.contains("text/event-stream");
    let model_label = requested_model.unwrap_or_else(|| "unknown".to_string());

    let mut resp_headers = HeaderMap::new();
    for (name, val) in upstream.headers().iter() {
        let lower = name.as_str().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "transfer-encoding" | "connection" | "content-length"
        ) {
            continue;
        }
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(name.as_str().as_bytes()),
            HeaderValue::from_bytes(val.as_bytes()),
        ) {
            resp_headers.append(hn, hv);
        }
    }
    resp_headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if is_sse {
        resp_headers.insert(
            HeaderName::from_static("x-accel-buffering"),
            HeaderValue::from_static("no"),
        );
    }

    if is_sse {
        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
        let mut upstream_stream = upstream.bytes_stream();
        tokio::spawn(async move {
            let mut acc = StreamUsageAccumulator::new(t0);
            let mut byte_buf: Vec<u8> = Vec::new();
            while let Some(chunk_res) = upstream_stream.next().await {
                match chunk_res {
                    Ok(chunk) => {
                        // Zero-latency forwarding: dispatch chunk downstream BEFORE parsing SSE lines
                        if tx.send(Ok(chunk.clone())).await.is_err() {
                            break;
                        }
                        byte_buf.extend_from_slice(&chunk);
                        for line in drain_utf8_lines(&mut byte_buf) {
                            acc.consume_sse_line(&line);
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(std::io::Error::other(e.to_string()))).await;
                        break;
                    }
                }
            }
            if !byte_buf.is_empty() {
                let tail = String::from_utf8_lossy(&byte_buf).trim().to_string();
                acc.consume_sse_line(&tail);
            }
            if is_generation_route {
                let duration_ms = t0.elapsed().as_millis() as i64;
                let _ = db.record_usage(&UsageLogEntry {
                    user_id: Some(identity.user_id),
                    api_key_id: None,
                    model: model_label,
                    source: "workbench".to_string(),
                    workspace_id: identity.workspace_id,
                    conversation_id,
                    prompt_tokens: acc.prompt_tokens,
                    completion_tokens: acc.completion_tokens,
                    cached_tokens: acc.cached_tokens,
                    reasoning_tokens: acc.reasoning_tokens(),
                    status_code: status_u16,
                    duration_ms,
                    ttft_ms: acc.ttft_ms.unwrap_or(0.0),
                    decode_tps: acc.compute_decode_tps(duration_ms),
                    tool_calls: acc.tool_calls(),
                    tool_errors,
                    tool_ms,
                    retries,
                });
            }
        });

        let body_stream = futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        let mut response = Response::new(Body::from_stream(body_stream));
        *response.status_mut() = status;
        *response.headers_mut() = resp_headers;
        Ok(response)
    } else {
        let raw = upstream
            .bytes()
            .await
            .map_err(|e| AppError::BadGateway(format!("读取推理引擎响应失败: {e}")))?;
        if is_generation_route {
            let mut acc = StreamUsageAccumulator::new(t0);
            if let Ok(v) = serde_json::from_slice::<Value>(&raw) {
                acc.consume_non_stream_json(&v);
            }
            let duration_ms = t0.elapsed().as_millis() as i64;
            let _ = db.record_usage(&UsageLogEntry {
                user_id: Some(identity.user_id),
                api_key_id: None,
                model: model_label,
                source: "workbench".to_string(),
                workspace_id: identity.workspace_id,
                conversation_id,
                prompt_tokens: acc.prompt_tokens,
                completion_tokens: acc.completion_tokens,
                cached_tokens: acc.cached_tokens,
                reasoning_tokens: acc.reasoning_tokens(),
                status_code: status_u16,
                duration_ms,
                ttft_ms: acc.ttft_ms.unwrap_or(0.0),
                decode_tps: acc.compute_decode_tps(duration_ms),
                tool_calls: acc.tool_calls(),
                tool_errors,
                tool_ms,
                retries,
            });
        }
        let mut response = Response::new(Body::from(raw.to_vec()));
        *response.status_mut() = status;
        *response.headers_mut() = resp_headers;
        Ok(response)
    }
}

/// Proxy `/v1/*` OpenAI & Anthropic requests authenticated via personal `sk-sm75-...` key or global admin key.
#[allow(clippy::too_many_arguments)]
pub async fn proxy_v1_gateway(
    cfg: &ConsoleConfig,
    db: Arc<Db>,
    auth: &AuthService,
    http: &reqwest::Client,
    method: Method,
    sub_path: &str,
    query: Option<&str>,
    req_headers: HeaderMap,
    body_bytes: Bytes,
) -> AppResult<Response> {
    let is_anthropic = is_anthropic_v1_route(sub_path);
    match proxy_v1_gateway_inner(
        cfg,
        db,
        auth,
        http,
        method,
        sub_path,
        query,
        req_headers,
        body_bytes,
    )
    .await
    {
        Ok(resp) => Ok(resp),
        Err(err) if is_anthropic => Ok(anthropic_error_response(&err)),
        Err(err) => Err(err),
    }
}

#[allow(clippy::too_many_arguments)]
async fn proxy_v1_gateway_inner(
    cfg: &ConsoleConfig,
    db: Arc<Db>,
    auth: &AuthService,
    http: &reqwest::Client,
    method: Method,
    sub_path: &str,
    query: Option<&str>,
    req_headers: HeaderMap,
    body_bytes: Bytes,
) -> AppResult<Response> {
    if body_bytes.len() > MAX_GATEWAY_BODY_BYTES {
        return Err(AppError::PayloadTooLarge("请求体超过 64 MiB 上限".to_string()));
    }

    let mut parsed_body: Option<Value> = if !body_bytes.is_empty() {
        serde_json::from_slice(&body_bytes).ok()
    } else {
        None
    };
    let requested_model = parsed_body
        .as_ref()
        .and_then(|v| v.get("model"))
        .and_then(Value::as_str)
        .map(str::to_string);

    let clean_sub = validate_v1_inference_subpath(sub_path, false)?;
    let is_generation_route = clean_sub != "messages/count_tokens"
        && (matches!(
            clean_sub.as_str(),
            "chat/completions" | "completions" | "messages" | "responses"
        ) || clean_sub.starts_with("chat/completions/")
            || clean_sub.starts_with("completions/")
            || clean_sub.starts_with("messages/")
            || clean_sub.starts_with("responses/"));

    let key_auth = auth.authenticate_api_key(
        &req_headers,
        requested_model.as_deref(),
        is_generation_route,
    )?;
    if matches!(
        &key_auth,
        ApiKeyAuthResult::PersonalKey { user, .. } if user.role != "admin"
    ) {
        validate_v1_inference_subpath(sub_path, true)?;
    }
    let (user_id, api_key_id) = match &key_auth {
        ApiKeyAuthResult::PersonalKey { key, user } => {
            (Some(user.id.clone()), Some(key.id.clone()))
        }
        ApiKeyAuthResult::GlobalAdminKey => (None, None),
    };

    // Optional admin-controlled default sampling / system-prompt fill for `/v1/*` POST requests
    let mut forward_body_bytes: Vec<u8> = body_bytes.to_vec();
    if method == Method::POST
        && matches!(
            clean_sub.as_str(),
            "chat/completions" | "completions" | "messages" | "messages/count_tokens" | "responses"
        )
    {
        if let Ok(global_defaults) = db.get_global_default_sampling() {
            if global_defaults.apply_to_gateway {
                if let Some(Value::Object(ref mut body_obj)) = parsed_body {
                    if apply_gateway_default_sampling(&clean_sub, body_obj, &global_defaults) {
                        if let Ok(encoded) = serde_json::to_vec(&parsed_body) {
                            forward_body_bytes = encoded;
                        }
                    }
                }
            }
        }
    }

    let internal_key = db.get_engine_api_key()?;
    let upstream_url = match query {
        Some(q) if !q.is_empty() => format!("{}/v1/{clean_sub}?{q}", cfg.engine_base_url()),
        _ => format!("{}/v1/{clean_sub}", cfg.engine_base_url()),
    };

    let t0 = Instant::now();
    let req_method =
        reqwest::Method::from_bytes(method.as_str().as_bytes()).unwrap_or(reqwest::Method::POST);
    let mut builder = http.request(req_method, &upstream_url);

    for (name, val) in req_headers.iter() {
        let lower = name.as_str().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "host"
                | "connection"
                | "authorization"
                | "cookie"
                | "x-api-key"
                | "content-length"
                | "accept-encoding"
        ) {
            continue;
        }
        if let Ok(v) = val.to_str() {
            builder = builder.header(name.as_str(), v);
        }
    }
    if !internal_key.is_empty() {
        builder = builder.bearer_auth(&internal_key);
        builder = builder.header("x-api-key", &internal_key);
    }
    if !forward_body_bytes.is_empty() {
        builder = builder.body(forward_body_bytes);
    }

    let upstream = builder
        .send()
        .await
        .map_err(|e| AppError::BadGateway(format!("推理引擎连接失败: {e}")))?;

    let status_u16 = upstream.status().as_u16();
    let status = StatusCode::from_u16(status_u16).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = upstream
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    let is_sse = content_type.contains("text/event-stream");
    let model_label = requested_model.unwrap_or_else(|| "unknown".to_string());

    let mut resp_headers = HeaderMap::new();
    for (name, val) in upstream.headers().iter() {
        let lower = name.as_str().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "transfer-encoding" | "connection" | "content-length"
        ) {
            continue;
        }
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(name.as_str().as_bytes()),
            HeaderValue::from_bytes(val.as_bytes()),
        ) {
            resp_headers.append(hn, hv);
        }
    }
    resp_headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if is_sse {
        resp_headers.insert(
            HeaderName::from_static("x-accel-buffering"),
            HeaderValue::from_static("no"),
        );
    }

    let (retries, tool_errors, tool_ms, conversation_id) =
        extract_request_telemetry_hints(&req_headers, parsed_body.as_ref());

    if is_sse {
        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
        let mut upstream_stream = upstream.bytes_stream();
        tokio::spawn(async move {
            let mut acc = StreamUsageAccumulator::new(t0);
            let mut byte_buf: Vec<u8> = Vec::new();
            while let Some(chunk_res) = upstream_stream.next().await {
                match chunk_res {
                    Ok(chunk) => {
                        if tx.send(Ok(chunk.clone())).await.is_err() {
                            break;
                        }
                        byte_buf.extend_from_slice(&chunk);
                        for line in drain_utf8_lines(&mut byte_buf) {
                            acc.consume_sse_line(&line);
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(std::io::Error::other(e.to_string()))).await;
                        break;
                    }
                }
            }
            if !byte_buf.is_empty() {
                let tail = String::from_utf8_lossy(&byte_buf).trim().to_string();
                acc.consume_sse_line(&tail);
            }
            let duration_ms = t0.elapsed().as_millis() as i64;
            let _ = db.record_usage(&UsageLogEntry {
                user_id,
                api_key_id,
                model: model_label,
                source: "api".to_string(),
                workspace_id: String::new(),
                conversation_id,
                prompt_tokens: acc.prompt_tokens,
                completion_tokens: acc.completion_tokens,
                cached_tokens: acc.cached_tokens,
                reasoning_tokens: acc.reasoning_tokens(),
                status_code: status_u16,
                duration_ms,
                ttft_ms: acc.ttft_ms.unwrap_or(0.0),
                decode_tps: acc.compute_decode_tps(duration_ms),
                tool_calls: acc.tool_calls(),
                tool_errors,
                tool_ms,
                retries,
            });
        });

        let body_stream = futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        let mut response = Response::new(Body::from_stream(body_stream));
        *response.status_mut() = status;
        *response.headers_mut() = resp_headers;
        Ok(response)
    } else {
        let raw = upstream
            .bytes()
            .await
            .map_err(|e| AppError::BadGateway(format!("读取推理引擎响应失败: {e}")))?;
        let mut acc = StreamUsageAccumulator::new(t0);
        if let Ok(v) = serde_json::from_slice::<Value>(&raw) {
            acc.consume_non_stream_json(&v);
        }
        let duration_ms = t0.elapsed().as_millis() as i64;
        let _ = db.record_usage(&UsageLogEntry {
            user_id,
            api_key_id,
            model: model_label,
            source: "api".to_string(),
            workspace_id: String::new(),
            conversation_id,
            prompt_tokens: acc.prompt_tokens,
            completion_tokens: acc.completion_tokens,
            cached_tokens: acc.cached_tokens,
            reasoning_tokens: acc.reasoning_tokens(),
            status_code: status_u16,
            duration_ms,
            ttft_ms: acc.ttft_ms.unwrap_or(0.0),
            decode_tps: acc.compute_decode_tps(duration_ms),
            tool_calls: acc.tool_calls(),
            tool_errors,
            tool_ms,
            retries,
        });
        let mut response = Response::new(Body::from(raw.to_vec()));
        *response.status_mut() = status;
        *response.headers_mut() = resp_headers;
        Ok(response)
    }
}

/// Conversation streaming chat proxy (`POST /console-api/conversations/{id}/chat`)
/// with multimodal attachment ACL expansion and SQLite message persistence.
#[allow(clippy::too_many_arguments)]
pub async fn conversation_chat_stream(
    cfg: &ConsoleConfig,
    db: Arc<Db>,
    attachments: &AttachmentStore,
    supervisor: &EngineSupervisor,
    http: &reqwest::Client,
    principal: &AuthPrincipal,
    conversation_id: &str,
    payload: Value,
) -> AppResult<Response> {
    let conv = db
        .get_conversation(conversation_id)?
        .ok_or_else(|| AppError::NotFound("对话不存在".to_string()))?;
    if !db.user_can_access_workspace(&conv.workspace_id, &principal.user_id, principal.is_admin())? {
        return Err(AppError::forbidden(
            "workspace_forbidden",
            "无权访问该工作区的对话",
        ));
    }

    let active_profile = supervisor.active_profile();
    let limits = active_profile
        .as_ref()
        .map(|p| media_limits_for_rt_config(&p.rt_config))
        .unwrap_or(MediaLimits {
            max_images: 64,
            max_videos: 2,
            video_fps: 2.0,
            video_max_frames: 32,
            allow_image: true,
            allow_video: true,
            allow_audio: false,
        });

    let model_name = payload
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .or_else(|| {
            active_profile
                .as_ref()
                .map(|p| p.rt_config.served_model_name.clone())
        })
        .unwrap_or_else(|| conv.model_name.clone());

    let effective_sampling = db
        .get_effective_default_sampling(&principal.user_id)
        .unwrap_or_default();

    // Build messages first and validate/expand attachments BEFORE persisting user message
    let (raw_messages, pending_user_content): (Vec<Value>, Option<Value>) =
        if let Some(arr) = payload.get("messages").and_then(Value::as_array) {
            let pending = arr
                .last()
                .filter(|m| m.get("role").and_then(Value::as_str) == Some("user"))
                .map(|m| {
                    m.get("content")
                        .cloned()
                        .unwrap_or(Value::String(String::new()))
                });
            (arr.clone(), pending)
        } else if let Some(content) = payload.get("content") {
            let history = db.list_messages(&conv.id)?;
            let mut msgs = Vec::new();
            let effective_sys = if !conv.system_prompt.trim().is_empty() {
                Some(conv.system_prompt.as_str())
            } else {
                effective_sampling
                    .system_prompt
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
            };
            if let Some(sys) = effective_sys {
                msgs.push(json!({ "role": "system", "content": sys }));
            }
            for h in history {
                msgs.push(json!({ "role": h.role, "content": h.content }));
            }
            msgs.push(json!({ "role": "user", "content": content }));
            (msgs, Some(content.clone()))
        } else {
            return Err(AppError::BadRequest(
                "请提供 messages 数组或 content 内容".to_string(),
            ));
        };

    let expanded = attachments.expand_messages(principal, &raw_messages, &limits)?;
    if let Some(ref content) = pending_user_content {
        db.append_message(&conv.id, "user", content, None, None)?;
    }

    let upstream_body = build_chat_upstream_body_with_defaults(
        &model_name,
        expanded,
        &payload,
        Some(&conv.sampling),
        Some(&effective_sampling),
    );

    let internal_key = db.get_engine_api_key()?;
    let url = format!("{}/v1/chat/completions", cfg.engine_base_url());
    let t0 = Instant::now();
    let mut builder = http.post(&url).json(&upstream_body);
    if !internal_key.is_empty() {
        builder = builder.bearer_auth(&internal_key);
    }

    let upstream = builder
        .send()
        .await
        .map_err(|e| AppError::BadGateway(format!("推理引擎未就绪或连接失败: {e}")))?;

    let status_u16 = upstream.status().as_u16();
    let status = StatusCode::from_u16(status_u16).unwrap_or(StatusCode::BAD_GATEWAY);
    if !status.is_success() {
        let err_body = upstream.bytes().await.unwrap_or_default();
        let _ = db.record_usage(&UsageLogEntry {
            user_id: Some(principal.user_id.clone()),
            api_key_id: None,
            model: model_name.clone(),
            source: "chat".to_string(),
            workspace_id: conv.workspace_id.clone(),
            conversation_id: conv.id.clone(),
            status_code: status_u16,
            duration_ms: t0.elapsed().as_millis() as i64,
            ..UsageLogEntry::default()
        });
        let mut resp = Response::new(Body::from(err_body.to_vec()));
        *resp.status_mut() = status;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        return Ok(resp);
    }

    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    let mut stream = upstream.bytes_stream();
    let conv_id = conv.id.clone();
    let ws_id = conv.workspace_id.clone();
    let uid = principal.user_id.clone();

    tokio::spawn(async move {
        let mut content_acc = String::new();
        let mut reasoning_acc = String::new();
        let mut usage_val: Option<Value> = None;
        let mut finish_reason: Option<String> = None;
        let mut saw_done = false;
        let mut client_disconnected = false;
        let mut upstream_err: Option<String> = None;
        let mut byte_buf: Vec<u8> = Vec::new();
        let mut acc = StreamUsageAccumulator::new(t0);

        while let Some(chunk_res) = stream.next().await {
            match chunk_res {
                Ok(chunk) => {
                    if tx.send(Ok(chunk.clone())).await.is_err() {
                        client_disconnected = true;
                        break;
                    }
                    byte_buf.extend_from_slice(&chunk);
                    for line in drain_utf8_lines(&mut byte_buf) {
                        acc.consume_sse_line(&line);
                        consume_chat_sse_line_full(
                            &line,
                            &mut content_acc,
                            &mut reasoning_acc,
                            &mut usage_val,
                            &mut finish_reason,
                            &mut saw_done,
                        );
                    }
                }
                Err(e) => {
                    let msg = format!("推理引擎流式连接中断: {e}");
                    upstream_err = Some(msg.clone());
                    let err_frame = format!(
                        "event: error\ndata: {}\n\n",
                        json!({
                            "error": {
                                "type": "upstream_error",
                                "message": msg,
                            }
                        })
                    );
                    let _ = tx.send(Ok(Bytes::from(err_frame))).await;
                    break;
                }
            }
        }
        if !byte_buf.is_empty() {
            let tail = String::from_utf8_lossy(&byte_buf).trim().to_string();
            acc.consume_sse_line(&tail);
            consume_chat_sse_line_full(
                &tail,
                &mut content_acc,
                &mut reasoning_acc,
                &mut usage_val,
                &mut finish_reason,
                &mut saw_done,
            );
        }

        // If upstream closed mid-stream without [DONE] or finish_reason, explicitly emit an SSE error event
        // so ChatView.tsx (B7-N8) can surface the truncation cleanly instead of silently pretending success.
        if !client_disconnected && upstream_err.is_none() && finish_reason.is_none() && !saw_done {
            let msg = "推理引擎在生成完成前意外断开连接".to_string();
            upstream_err = Some(msg.clone());
            let err_frame = format!(
                "event: error\ndata: {}\n\n",
                json!({
                    "error": {
                        "type": "upstream_error",
                        "message": msg,
                    }
                })
            );
            let _ = tx.send(Ok(Bytes::from(err_frame))).await;
        }

        let (final_finish_reason, interrupted) = if client_disconnected {
            (Some("client_disconnected".to_string()), true)
        } else if upstream_err.is_some() {
            (Some("upstream_error".to_string()), true)
        } else if let Some(fr) = finish_reason {
            let is_int = matches!(
                fr.as_str(),
                "interrupted" | "upstream_error" | "client_disconnected" | "error"
            );
            (Some(fr), is_int)
        } else if saw_done {
            (Some("stop".to_string()), false)
        } else {
            (Some("interrupted".to_string()), true)
        };

        if !content_acc.is_empty() || !reasoning_acc.is_empty() {
            let reasoning_opt = if reasoning_acc.is_empty() {
                None
            } else {
                Some(reasoning_acc.as_str())
            };
            let _ = db.append_message_with_status(
                &conv_id,
                "assistant",
                &Value::String(content_acc),
                reasoning_opt,
                usage_val.as_ref(),
                final_finish_reason.as_deref(),
                interrupted,
            );
        }
        if let Some(ref u) = usage_val {
            if let Some((pt, ct, cached, rt)) = extract_usage_obj_full(u) {
                acc.prompt_tokens = acc.prompt_tokens.max(pt);
                acc.completion_tokens = acc.completion_tokens.max(ct);
                acc.cached_tokens = acc.cached_tokens.max(cached);
                acc.explicit_reasoning_tokens = acc.explicit_reasoning_tokens.max(rt);
            }
        }
        let duration_ms = t0.elapsed().as_millis() as i64;
        let _ = db.record_usage(&UsageLogEntry {
            user_id: Some(uid),
            api_key_id: None,
            model: model_name,
            source: "chat".to_string(),
            workspace_id: ws_id,
            conversation_id: conv_id,
            prompt_tokens: acc.prompt_tokens,
            completion_tokens: acc.completion_tokens,
            cached_tokens: acc.cached_tokens,
            reasoning_tokens: acc.reasoning_tokens(),
            status_code: if upstream_err.is_some() { 502 } else { status_u16 },
            duration_ms,
            ttft_ms: acc.ttft_ms.unwrap_or(0.0),
            decode_tps: acc.compute_decode_tps(duration_ms),
            tool_calls: acc.tool_calls(),
            tool_errors: 0,
            tool_ms: 0,
            retries: 0,
        });
    });

    let body_stream = futures::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });
    let mut resp = Response::new(Body::from_stream(body_stream));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-store"),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    Ok(resp)
}

const CHAT_SAMPLING_ALLOWLIST: &[&str] = &[
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "max_tokens",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "reasoning_effort",
    "thinking_token_budget",
    "preserve_thinking",
    "chat_template_kwargs",
    "stop",
    "seed",
];

/// Build upstream `/v1/chat/completions` JSON body with allowlisted OpenAI sampling parameters
/// merged in strict precedence:
/// `request payload > conv.sampling > user/global effective defaults > engine defaults`.
pub fn build_chat_upstream_body_with_defaults(
    model_name: &str,
    expanded: Vec<Value>,
    payload: &Value,
    conv_sampling: Option<&Value>,
    effective_defaults: Option<&DefaultSamplingConfig>,
) -> Value {
    let mut upstream_body = json!({
        "model": model_name,
        "messages": expanded,
        "stream": true,
        "stream_options": {
            "include_usage": true,
            "continuous_usage_stats": true,
        }
    });
    if let Some(dst) = upstream_body.as_object_mut() {
        // Tier 1 (lowest): effective defaults (global + user override)
        if let Some(eff) = effective_defaults {
            let eff_val = eff.to_sampling_value();
            if let Some(eff_obj) = eff_val.as_object() {
                for key in CHAT_SAMPLING_ALLOWLIST {
                    if let Some(v) = eff_obj.get(*key) {
                        if !v.is_null() {
                            dst.insert((*key).to_string(), v.clone());
                        }
                    }
                }
            }
        }
        // Tier 2: conversation-level sampling override
        if let Some(conv_obj) = conv_sampling.and_then(Value::as_object) {
            for key in CHAT_SAMPLING_ALLOWLIST {
                if let Some(v) = conv_obj.get(*key) {
                    if !v.is_null() {
                        dst.insert((*key).to_string(), v.clone());
                    }
                }
            }
        }
        // Tier 3 (highest): explicit per-request payload parameters
        if let Some(src) = payload.as_object() {
            for key in CHAT_SAMPLING_ALLOWLIST {
                if let Some(v) = src.get(*key) {
                    if !v.is_null() {
                        dst.insert((*key).to_string(), v.clone());
                    }
                }
            }
        }
        // Direct Chat default max_tokens raised to 16384; explicit max_tokens == 0 omits the field (unlimited).
        match dst.get("max_tokens").and_then(Value::as_i64) {
            Some(0) => {
                dst.remove("max_tokens");
            }
            None => {
                dst.insert("max_tokens".to_string(), json!(DEFAULT_CHAT_MAX_TOKENS));
            }
            Some(_) => {}
        }
    }
    upstream_body
}

/// Build upstream `/v1/chat/completions` JSON body with allowlisted OpenAI sampling parameters
/// (including `min_p`, `top_k`, `repetition_penalty`, `reasoning_effort`, etc.).
pub fn build_chat_upstream_body(model_name: &str, expanded: Vec<Value>, payload: &Value) -> Value {
    build_chat_upstream_body_with_defaults(model_name, expanded, payload, None, None)
}

fn drain_utf8_lines(byte_buf: &mut Vec<u8>) -> Vec<String> {
    let mut lines = Vec::new();
    while let Some(pos) = byte_buf.iter().position(|&b| b == b'\n') {
        let raw: Vec<u8> = byte_buf.drain(..=pos).collect();
        let line = String::from_utf8_lossy(&raw).trim().to_string();
        if !line.is_empty() {
            lines.push(line);
        }
    }
    lines
}

pub fn consume_chat_sse_line(
    line: &str,
    content_acc: &mut String,
    reasoning_acc: &mut String,
    usage_val: &mut Option<Value>,
) {
    let mut finish_reason = None;
    let mut saw_done = false;
    consume_chat_sse_line_full(
        line,
        content_acc,
        reasoning_acc,
        usage_val,
        &mut finish_reason,
        &mut saw_done,
    );
}

pub fn consume_chat_sse_line_full(
    line: &str,
    content_acc: &mut String,
    reasoning_acc: &mut String,
    usage_val: &mut Option<Value>,
    finish_reason: &mut Option<String>,
    saw_done: &mut bool,
) {
    let Some(data_str) = line.strip_prefix("data:").map(str::trim) else {
        return;
    };
    if data_str.is_empty() {
        return;
    }
    if data_str == "[DONE]" {
        *saw_done = true;
        return;
    }
    if let Ok(ev) = serde_json::from_str::<Value>(data_str) {
        if let Some(choice) = ev
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
        {
            if let Some(delta) = choice.get("delta") {
                if let Some(c) = delta.get("content").and_then(Value::as_str) {
                    content_acc.push_str(c);
                }
                if let Some(r) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                {
                    reasoning_acc.push_str(r);
                }
            }
            if let Some(fr) = choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                *finish_reason = Some(fr.to_string());
            }
        }
        if let Some(u) = ev.get("usage") {
            if !u.is_null() {
                *usage_val = Some(u.clone());
            }
        }
    }
}

fn extract_json_usage_full(val: &Value) -> Option<(i64, i64, i64, i64)> {
    if let Some(u) = val.get("usage") {
        if let Some(quad) = extract_usage_obj_full(u) {
            return Some(quad);
        }
    }
    if let Some(u) = val.get("message").and_then(|m| m.get("usage")) {
        if let Some(quad) = extract_usage_obj_full(u) {
            return Some(quad);
        }
    }
    if let Some(u) = val.get("response").and_then(|r| r.get("usage")) {
        if let Some(quad) = extract_usage_obj_full(u) {
            return Some(quad);
        }
    }
    None
}

fn extract_usage_obj_full(u: &Value) -> Option<(i64, i64, i64, i64)> {
    let has_prompt_tokens = u.get("prompt_tokens").and_then(Value::as_i64).is_some();
    let cache_read_input_tokens = u
        .get("cache_read_input_tokens")
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(0);
    let raw_pt = u
        .get("prompt_tokens")
        .or_else(|| u.get("input_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(0);
    // Anthropic Messages API reports `input_tokens` excluding `cache_read_input_tokens` (B7-N8 parity);
    // account total prompt tokens = input_tokens + cache_read_input_tokens without double-counting OpenAI.
    let pt = if !has_prompt_tokens && cache_read_input_tokens > 0 {
        raw_pt.saturating_add(cache_read_input_tokens)
    } else {
        raw_pt
    };
    let ct = u
        .get("completion_tokens")
        .or_else(|| u.get("output_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(0);
    let cached = u
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_i64)
        .or_else(|| {
            u.get("input_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(Value::as_i64)
        })
        .or_else(|| u.get("cached_tokens").and_then(Value::as_i64))
        .or_else(|| u.get("cache_read_input_tokens").and_then(Value::as_i64))
        .unwrap_or(0)
        .max(0);
    let reasoning = u
        .get("completion_tokens_details")
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(Value::as_i64)
        .or_else(|| {
            u.get("output_tokens_details")
                .and_then(|d| d.get("reasoning_tokens"))
                .and_then(Value::as_i64)
        })
        .or_else(|| u.get("reasoning_tokens").and_then(Value::as_i64))
        .unwrap_or(0)
        .max(0);
    if pt > 0 || ct > 0 || cached > 0 || reasoning > 0 {
        Some((pt, ct, cached, reasoning))
    } else {
        None
    }
}

#[allow(dead_code)]
fn extract_sse_usage_tokens(line: &str) -> Option<(i64, i64, i64)> {
    let data = line.strip_prefix("data:")?.trim();
    if data.is_empty() || data == "[DONE]" {
        return None;
    }
    let val: Value = serde_json::from_str(data).ok()?;
    extract_json_usage_tokens(&val)
}

#[allow(dead_code)]
fn extract_json_usage_tokens(val: &Value) -> Option<(i64, i64, i64)> {
    extract_json_usage_full(val).map(|(pt, ct, cached, _)| (pt, ct, cached))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_openai_and_anthropic_cached_tokens() {
        // OpenAI chat completions JSON & SSE (`usage.prompt_tokens_details.cached_tokens`)
        let openai_json = json!({
            "id": "chatcmpl-1",
            "usage": {
                "prompt_tokens": 1024,
                "completion_tokens": 128,
                "prompt_tokens_details": {
                    "cached_tokens": 768
                }
            }
        });
        assert_eq!(extract_json_usage_tokens(&openai_json), Some((1024, 128, 768)));

        let openai_sse = r#"data: {"choices":[],"usage":{"prompt_tokens":2048,"completion_tokens":64,"prompt_tokens_details":{"cached_tokens":1536}}}"#;
        assert_eq!(extract_sse_usage_tokens(openai_sse), Some((2048, 64, 1536)));

        // Flat `usage.cached_tokens` and Responses API `response.usage.input_tokens_details.cached_tokens`
        let flat_json = json!({
            "usage": { "prompt_tokens": 400, "completion_tokens": 50, "cached_tokens": 300 }
        });
        assert_eq!(extract_json_usage_tokens(&flat_json), Some((400, 50, 300)));

        let responses_sse = r#"data: {"type":"response.completed","response":{"usage":{"input_tokens":512,"output_tokens":96,"input_tokens_details":{"cached_tokens":256}}}}"#;
        assert_eq!(extract_sse_usage_tokens(responses_sse), Some((512, 96, 256)));

        // Anthropic Messages API (`cache_read_input_tokens`) accounts total_prompt_tokens = input_tokens + cache_read_input_tokens
        let anthropic_json = json!({
            "id": "msg_1",
            "usage": {
                "input_tokens": 320,
                "output_tokens": 80,
                "cache_read_input_tokens": 900
            }
        });
        assert_eq!(extract_json_usage_tokens(&anthropic_json), Some((1220, 80, 900)));

        let anthropic_start_sse = r#"data: {"type":"message_start","message":{"id":"msg_2","usage":{"input_tokens":120,"output_tokens":0,"cache_read_input_tokens":640}}}"#;
        assert_eq!(extract_sse_usage_tokens(anthropic_start_sse), Some((760, 0, 640)));

        let anthropic_delta_sse = r#"data: {"type":"message_delta","usage":{"output_tokens":145}}"#;
        assert_eq!(extract_sse_usage_tokens(anthropic_delta_sse), Some((0, 145, 0)));

        assert_eq!(extract_sse_usage_tokens("data: [DONE]"), None);
        assert_eq!(extract_json_usage_tokens(&json!({})), None);
    }

    #[test]
    fn test_build_chat_upstream_body_forwards_thinking_fields() {
        let body = build_chat_upstream_body(
            "Qwen3.8-27B-NVFP4",
            vec![json!({"role": "user", "content": "solve"})],
            &json!({
                "reasoning_effort": "high",
                "thinking_token_budget": 16384,
                "preserve_thinking": true,
                "chat_template_kwargs": { "enable_thinking": true },
                "temperature": 0.6,
                "unknown_secret": "drop-me"
            }),
        );
        assert_eq!(body["reasoning_effort"], "high");
        assert_eq!(body["thinking_token_budget"], 16384);
        assert_eq!(body["preserve_thinking"], true);
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(body["temperature"], 0.6);
        assert!(body.get("unknown_secret").is_none());
    }

    #[test]
    fn test_direct_chat_sampling_precedence_and_gateway_protocol_isolation() {
        let eff = DefaultSamplingConfig {
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: Some(40),
            min_p: Some(0.05),
            max_tokens: Some(4096),
            presence_penalty: Some(0.1),
            frequency_penalty: Some(0.2),
            repetition_penalty: Some(1.05),
            system_prompt: Some("Global system".to_string()),
            apply_to_gateway: true,
        };
        let conv_sampling = json!({
            "temperature": 0.5,
            "top_p": 0.85,
            "unknown_field": "ignored"
        });
        let req_payload = json!({
            "temperature": 0.2,
            "top_p": null
        });
        let body = build_chat_upstream_body_with_defaults(
            "Qwen4-35B",
            vec![json!({"role": "user", "content": "hi"})],
            &req_payload,
            Some(&conv_sampling),
            Some(&eff),
        );
        assert_eq!(body["temperature"], 0.2); // request wins
        assert_eq!(body["top_p"], 0.85); // null in request does not clobber conv
        assert_eq!(body["top_k"], 40); // inherited from effective default
        assert_eq!(body["min_p"], 0.05);
        assert_eq!(body["max_tokens"], 4096);
        assert!(body.get("unknown_field").is_none());

        // Gateway default injection: disabled when apply_to_gateway=false
        let mut off_defaults = eff.clone();
        off_defaults.apply_to_gateway = false;
        let mut req_off = json!({ "model": "m", "messages": [{ "role": "user", "content": "x" }] });
        assert!(!apply_gateway_default_sampling(
            "chat/completions",
            req_off.as_object_mut().unwrap(),
            &off_defaults
        ));
        assert!(req_off.get("temperature").is_none());

        // Gateway chat/completions: respects caller temperature, skips max_tokens when max_completion_tokens present, prepends system
        let mut chat_req = json!({
            "model": "m",
            "temperature": 0.1,
            "top_p": null,
            "max_completion_tokens": 512,
            "messages": [{ "role": "user", "content": "hello" }]
        });
        assert!(apply_gateway_default_sampling(
            "chat/completions",
            chat_req.as_object_mut().unwrap(),
            &eff
        ));
        assert_eq!(chat_req["temperature"], 0.1);
        assert_eq!(chat_req["top_p"], 0.9);
        assert!(chat_req.get("max_tokens").is_none());
        assert_eq!(chat_req["messages"][0]["role"], "system");
        assert_eq!(chat_req["messages"][0]["content"], "Global system");

        // Gateway responses: protocol-safe subset only (no top_k/min_p/repetition_penalty)
        let mut resp_req = json!({ "model": "m", "input": "hello" });
        assert!(apply_gateway_default_sampling(
            "responses",
            resp_req.as_object_mut().unwrap(),
            &eff
        ));
        assert_eq!(resp_req["temperature"], 0.7);
        assert_eq!(resp_req["top_p"], 0.9);
        assert_eq!(resp_req["max_output_tokens"], 4096);
        assert_eq!(resp_req["instructions"], "Global system");
        assert!(resp_req.get("top_k").is_none());
        assert!(resp_req.get("repetition_penalty").is_none());

        // Gateway Anthropic messages: protocol-safe subset only
        let mut anth_req = json!({ "model": "m", "messages": [{ "role": "user", "content": "hi" }] });
        assert!(apply_gateway_default_sampling(
            "messages",
            anth_req.as_object_mut().unwrap(),
            &eff
        ));
        assert_eq!(anth_req["temperature"], 0.7);
        assert_eq!(anth_req["top_p"], 0.9);
        assert_eq!(anth_req["top_k"], 40);
        assert_eq!(anth_req["max_tokens"], 4096);
        assert_eq!(anth_req["system"], "Global system");
        assert!(anth_req.get("min_p").is_none());
        assert!(anth_req.get("repetition_penalty").is_none());

        // Anthropic count_tokens parity: injects default system prompt when absent
        let mut count_req = json!({ "model": "m", "messages": [{ "role": "user", "content": "hi" }] });
        assert!(apply_gateway_default_sampling(
            "messages/count_tokens",
            count_req.as_object_mut().unwrap(),
            &eff
        ));
        assert_eq!(count_req["system"], "Global system");

        // Direct Chat default max_tokens=16384 and max_tokens=0 omission
        let def_body = build_chat_upstream_body("m", vec![], &json!({}));
        assert_eq!(def_body["max_tokens"], DEFAULT_CHAT_MAX_TOKENS);
        let unlim_body = build_chat_upstream_body("m", vec![], &json!({ "max_tokens": 0 }));
        assert!(unlim_body.get("max_tokens").is_none());

        // Anthropic JSON error envelope check
        assert!(is_anthropic_v1_route("messages"));
        assert!(is_anthropic_v1_route("messages/count_tokens"));
        assert!(!is_anthropic_v1_route("chat/completions"));
        let resp = anthropic_error_response(&AppError::Unauthorized("bad key".to_string()));
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[test]
    fn test_stream_usage_accumulator_ttft_reasoning_and_tool_calls() {
        let t0 = Instant::now();
        let mut acc = StreamUsageAccumulator::new(t0);
        // Empty role chunk should NOT trigger TTFT
        acc.consume_sse_line(r#"data: {"choices":[{"delta":{"role":"assistant"}}]}"#);
        assert!(acc.ttft_ms.is_none());

        // Reasoning deltas trigger TTFT and increment counted reasoning chunks
        acc.consume_sse_line(r#"data: {"choices":[{"delta":{"reasoning_content":"step 1"}}]}"#);
        assert!(acc.ttft_ms.is_some());
        acc.consume_sse_line(r#"data: {"choices":[{"delta":{"reasoning_content":" step 2"}}]}"#);

        // Multi-chunk streamed tool calls are deduplicated by id/index
        acc.consume_sse_line(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"read_file","arguments":"{\"p\":"}}]}}]}"#,
        );
        acc.consume_sse_line(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"a.rs\"}"}}]}}]}"#,
        );
        acc.consume_sse_line(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_2","function":{"name":"run","arguments":"{}"}}]}}]}"#,
        );

        // Final usage without explicit reasoning_tokens falls back to counted reasoning chunks (2)
        acc.consume_sse_line(
            r#"data: {"choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":50,"prompt_tokens_details":{"cached_tokens":600}}}"#,
        );
        assert_eq!(acc.prompt_tokens, 1000);
        assert_eq!(acc.completion_tokens, 50);
        assert_eq!(acc.cached_tokens, 600);
        assert_eq!(acc.reasoning_tokens(), 2);
        assert_eq!(acc.tool_calls(), 2);

        // Explicit completion_tokens_details.reasoning_tokens takes precedence
        let mut acc2 = StreamUsageAccumulator::new(Instant::now());
        acc2.consume_sse_line(
            r#"data: {"choices":[],"usage":{"prompt_tokens":500,"completion_tokens":120,"completion_tokens_details":{"reasoning_tokens":88}}}"#,
        );
        assert_eq!(acc2.reasoning_tokens(), 88);

        // Trailing tool error detection counts only tool messages after last assistant turn
        let req_body = json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "calling old tool"},
                {"role": "tool", "is_error": true, "content": "old error should be ignored"},
                {"role": "assistant", "content": "calling new tools"},
                {"role": "tool", "is_error": true, "content": "new error 1"},
                {"role": "tool", "content": "{\"isError\":true,\"msg\":\"boom\"}"}
            ]
        });
        assert_eq!(count_trailing_tool_errors(&req_body), 2);
    }

    #[test]
    fn test_validate_v1_inference_subpath_blocks_traversal_and_non_inference() {
        // Explicit allowlist passes under strict_dsh = true
        for ok in [
            "models",
            "/models",
            "chat/completions",
            "completions",
            "messages",
            "messages/count_tokens",
            "responses",
            "responses/resp_01H-abc.9",
        ] {
            assert!(
                validate_v1_inference_subpath(ok, true).is_ok(),
                "expected allowed path: {ok}"
            );
        }

        // Non-inference & traversal paths blocked under strict_dsh = true
        for bad in [
            "",
            "runtime/config",
            "metrics",
            "health",
            "monitor/spec_decode",
            "../monitor/spec_decode",
            "models/../../health",
            "%2e%2e/monitor/spec_decode",
            "%252e%252e/health",
            "chat%2fcompletions",
            "responses/a/b",
            "responses/..",
            "responses/a..b",
            "responses/id?x=1",
            "chat/completions?foo=bar",
            "chat/completions#frag",
            "chat@evil.com/completions",
            "chat\\completions",
            "models\0",
            "models\r\n",
        ] {
            let err = validate_v1_inference_subpath(bad, true).unwrap_err();
            assert!(
                matches!(err, AppError::BadRequest(_)),
                "expected BadRequest for {bad}, got {err:?}"
            );
        }

        // Traversal & delimiter smuggling blocked even when strict_dsh = false
        for bad in [
            "../runtime/config",
            "%2e%2e/runtime/config",
            "%252e%252e/metrics",
            "models\\..\\health",
            "models?a=1",
            "models#hash",
            "user@host/models",
            "models//extra",
        ] {
            assert!(
                validate_v1_inference_subpath(bad, false).is_err(),
                "expected traversal rejection for {bad}"
            );
        }

        // DSH stream_options injection handles absent, null, empty object, and preserves explicit values
        let mut absent = json!({ "stream": true });
        assert!(ensure_dsh_stream_include_usage(absent.as_object_mut().unwrap()));
        assert_eq!(absent["stream_options"]["include_usage"], true);

        let mut null_opts = json!({ "stream": true, "stream_options": null });
        assert!(ensure_dsh_stream_include_usage(null_opts.as_object_mut().unwrap()));
        assert_eq!(null_opts["stream_options"]["include_usage"], true);

        let mut empty_opts = json!({ "stream": true, "stream_options": {} });
        assert!(ensure_dsh_stream_include_usage(empty_opts.as_object_mut().unwrap()));
        assert_eq!(empty_opts["stream_options"]["include_usage"], true);

        let mut partial_opts = json!({ "stream": true, "stream_options": { "continuous_usage_stats": true } });
        assert!(ensure_dsh_stream_include_usage(partial_opts.as_object_mut().unwrap()));
        assert_eq!(partial_opts["stream_options"]["include_usage"], true);
        assert_eq!(partial_opts["stream_options"]["continuous_usage_stats"], true);

        let mut explicit_false = json!({ "stream": true, "stream_options": { "include_usage": false } });
        assert!(!ensure_dsh_stream_include_usage(explicit_false.as_object_mut().unwrap()));
        assert_eq!(explicit_false["stream_options"]["include_usage"], false);
    }
}
