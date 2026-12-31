//! OpenAI-compatible SSE streaming helpers with honest abnormal-EOF / abort termination.
//!
//! Also exposes reusable SSE JSON / named-event / error helpers for W2-H4 (`/v1/messages`).

use crate::executor::RequestExecutor;
use crate::protocol::{
    ApiErrorBody, ApiErrorResponse, ChatChunkChoice, ChatCompletionChunk, ChatDelta, ChatLogprobs,
    ChatTokenLogprob, CompletionChoice, CompletionChunk, PromptTokensDetails, UsageInfo,
};
use crate::routes::{
    build_chat_token_logprobs, is_stripped_control_token, merge_parsed_delta,
    parsed_delta_to_chat_delta, RequestTelemetryObserver,
};
use axum::http::header::{HeaderName, HeaderValue};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use sm75_core::TokenDelta;
use sm75_tokenizer::parser::ToolCallParserOptions;
use sm75_tokenizer::{ParserKind, Sm75Tokenizer, StreamOutputParser, ToolDefinition};
use std::convert::Infallible;
use std::sync::Arc;
use tokio::sync::mpsc;

/// Convert an Axum `Sse` stream into an HTTP `Response` with `x-accel-buffering: no`
/// so reverse proxies (nginx/envoy/gateway) flush SSE chunks immediately without buffering.
pub(crate) fn sse_response_with_headers<S>(sse: Sse<S>) -> Response
where
    S: futures::Stream<Item = std::result::Result<Event, Infallible>> + Send + 'static,
{
    let mut resp = sse.into_response();
    resp.headers_mut().insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    resp
}

/// Streaming proper-prefix holdback buffer for `stop` / `stop_sequences`.
///
/// Guarantees multi-token stop sequences (e.g. ```` ``` ````, `\nHuman:`, `</answer>`) NEVER
/// leak partial prefix bytes to SSE clients before matching, while flushing any buffered
/// non-matching prefix cleanly on natural end-of-stream.
#[derive(Debug, Clone)]
pub struct StopSequenceHoldback {
    stop_sequences: Vec<String>,
    max_prefix_bytes: usize,
    pending: String,
    matched: Option<String>,
}

impl StopSequenceHoldback {
    pub fn new(stop_sequences: Vec<String>) -> Self {
        let filtered: Vec<String> = stop_sequences
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        let max_prefix_bytes = filtered
            .iter()
            .map(|s| s.len().saturating_sub(1))
            .max()
            .unwrap_or(0);
        Self {
            stop_sequences: filtered,
            max_prefix_bytes,
            pending: String::new(),
            matched: None,
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        !self.stop_sequences.is_empty()
    }

    #[inline]
    pub fn matched_sequence(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    /// Feed a text chunk and return `(safe_prefix_to_emit, matched_stop_sequence)`.
    pub fn push(&mut self, chunk: &str) -> (String, Option<String>) {
        if self.matched.is_some() {
            return (String::new(), None);
        }
        if self.stop_sequences.is_empty() {
            return (chunk.to_string(), None);
        }
        if !chunk.is_empty() {
            self.pending.push_str(chunk);
        }
        if self.pending.is_empty() {
            return (String::new(), None);
        }

        let mut best: Option<(usize, &str)> = None;
        for seq in &self.stop_sequences {
            if let Some(pos) = self.pending.find(seq.as_str()) {
                match best {
                    Some((bp, _)) if pos >= bp => {}
                    _ => best = Some((pos, seq.as_str())),
                }
            }
        }
        if let Some((pos, seq)) = best {
            let matched_seq = seq.to_string();
            let safe = self.pending[..pos].to_string();
            self.pending.clear();
            self.matched = Some(matched_seq.clone());
            return (safe, Some(matched_seq));
        }

        let hold_from = self.find_holdback_offset();
        if hold_from == 0 {
            return (String::new(), None);
        }
        let safe = self.pending[..hold_from].to_string();
        self.pending.drain(..hold_from);
        (safe, None)
    }

    /// Flush all remaining held-back bytes at natural end-of-stream (returns empty if matched).
    pub fn finish(&mut self) -> String {
        if self.matched.is_some() {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }

    fn find_holdback_offset(&self) -> usize {
        if self.max_prefix_bytes == 0 || self.pending.is_empty() {
            return self.pending.len();
        }
        let len = self.pending.len();
        let mut start = len.saturating_sub(self.max_prefix_bytes);
        while start < len && !self.pending.is_char_boundary(start) {
            start += 1;
        }
        for (idx, _) in self.pending[start..].char_indices() {
            let abs = start + idx;
            let suffix = self.pending[abs..].as_bytes();
            if self.stop_sequences.iter().any(|seq| {
                let sb = seq.as_bytes();
                !suffix.is_empty() && suffix.len() < sb.len() && sb.starts_with(suffix)
            }) {
                return abs;
            }
        }
        len
    }
}

/// Bounded SSE channel capacity providing backpressure for slow HTTP clients.
pub(crate) const SSE_CHANNEL_CAPACITY: usize = 256;

/// Send a single SSE event while applying bounded backpressure and bailing out immediately
/// if the HTTP client closes the stream.
pub(crate) async fn send_sse_event(
    sse_tx: &mpsc::Sender<std::result::Result<Event, Infallible>>,
    event: Event,
) -> bool {
    tokio::select! {
        biased;
        _ = sse_tx.closed() => false,
        res = sse_tx.send(Ok(event)) => res.is_ok(),
    }
}

/// Sleep until `deadline` if configured, or pend forever when request timeout is disabled.
pub(crate) async fn wait_for_deadline(deadline: Option<tokio::time::Instant>) {
    match deadline {
        Some(dl) => tokio::time::sleep_until(dl).await,
        None => std::future::pending().await,
    }
}

/// Receive the next `TokenDelta`, returning `Err(())` if `deadline` elapses first.
pub(crate) async fn recv_delta_with_deadline(
    token_rx: &mut mpsc::UnboundedReceiver<TokenDelta>,
    deadline: Option<tokio::time::Instant>,
) -> std::result::Result<Option<TokenDelta>, ()> {
    match deadline {
        Some(dl) => tokio::time::timeout_at(dl, token_rx.recv())
            .await
            .map_err(|_| ()),
        None => Ok(token_rx.recv().await),
    }
}

/// Classified terminal outcome of a generation stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamTermination {
    /// Normal completion (`stop`, `length`, `tool_calls`, etc.) or matched stop string.
    Finished { finish_reason: String },
    /// Engine returned an explicit error or closed the token channel before `td.finished`.
    Error {
        code: &'static str,
        err_type: &'static str,
        message: String,
    },
    /// Stream was explicitly cancelled/aborted upstream.
    Cancelled { message: String },
}

fn is_abort_reason(reason: &str) -> bool {
    matches!(
        reason.trim().to_ascii_lowercase().as_str(),
        "abort" | "aborted" | "cancelled" | "canceled"
    )
}

fn is_error_reason(reason: &str) -> bool {
    let lower = reason.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "error" | "engine_error" | "server_error" | "failed" | "premature_eof"
    ) || lower.starts_with("error:")
}

/// Classify a terminal state without ever fabricating `"stop"` on abnormal EOF or abort.
pub fn classify_finish_reason(
    td_finished: bool,
    td_reason: Option<&str>,
    stopped_by_str: bool,
) -> StreamTermination {
    if stopped_by_str {
        return StreamTermination::Finished {
            finish_reason: "stop".to_string(),
        };
    }
    if !td_finished {
        return StreamTermination::Error {
            code: "stream_premature_eof",
            err_type: "server_error",
            message: "generation stream closed unexpectedly before completion".to_string(),
        };
    }
    let trimmed = td_reason.map(str::trim).filter(|s| !s.is_empty());
    match trimmed {
        None => StreamTermination::Finished {
            finish_reason: "stop".to_string(),
        },
        Some(r) if is_abort_reason(r) => StreamTermination::Cancelled {
            message: format!("generation stream aborted: {r}"),
        },
        Some(r) if is_error_reason(r) => StreamTermination::Error {
            code: "engine_error",
            err_type: "server_error",
            message: format!("generation stream terminated with error: {r}"),
        },
        Some(r) => StreamTermination::Finished {
            finish_reason: r.to_string(),
        },
    }
}

/// Stateful tracker shared by streaming SSE and non-streaming completion loops.
#[derive(Debug, Clone, Default)]
pub struct StreamOutcomeTracker {
    saw_finished: bool,
    stopped_by_str: bool,
    raw_finish_reason: Option<String>,
}

impl StreamOutcomeTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_finished(&mut self, finish_reason: Option<String>) {
        self.saw_finished = true;
        if let Some(fr) = finish_reason {
            self.raw_finish_reason = Some(fr);
        }
    }

    pub fn record_stop_string(&mut self) {
        self.stopped_by_str = true;
        self.raw_finish_reason = Some("stop".to_string());
    }

    pub fn finalize(&self) -> StreamTermination {
        classify_finish_reason(
            self.saw_finished,
            self.raw_finish_reason.as_deref(),
            self.stopped_by_str,
        )
    }
}

/// Resolve the final OpenAI chat `finish_reason` for a normally finished stream.
pub fn resolve_chat_final_reason(has_tool_calls: bool, finish_reason: String) -> String {
    if finish_reason.eq_ignore_ascii_case("length") {
        return finish_reason;
    }
    if has_tool_calls {
        "tool_calls".to_string()
    } else {
        finish_reason
    }
}

/// Serialize an OpenAI-compatible error envelope with explicit `code`.
pub fn build_sse_error_json(err_type: &str, code: &str, message: impl Into<String>) -> String {
    let payload = ApiErrorResponse {
        error: ApiErrorBody {
            message: message.into(),
            r#type: err_type.to_string(),
            code: Some(code.to_string()),
        },
    };
    serde_json::to_string(&payload).unwrap_or_else(|_| {
        "{\"error\":{\"message\":\"stream failed\",\"type\":\"server_error\",\"code\":\"stream_error\"}}"
            .to_string()
    })
}

/// Build an explicit SSE `event: error` frame.
pub fn sse_error_event(err_type: &str, code: &str, message: impl Into<String>) -> Event {
    Event::default()
        .event("error")
        .data(build_sse_error_json(err_type, code, message))
}

/// Build an unnamed SSE `data: <json>` event.
pub fn sse_json_event<T: Serialize>(value: &T) -> Option<Event> {
    serde_json::to_string(value)
        .ok()
        .map(|json| Event::default().data(json))
}

/// Build a named SSE `event: <name>\ndata: <json>` event (reusable by Anthropic `/v1/messages`).
pub fn sse_named_json_event<T: Serialize>(event_name: &str, value: &T) -> Option<Event> {
    serde_json::to_string(value)
        .ok()
        .map(|json| Event::default().event(event_name).data(json))
}

/// Build the terminal OpenAI SSE `[DONE]` event.
pub fn sse_done_event() -> Event {
    Event::default().data("[DONE]")
}

async fn emit_termination_error(
    sse_tx: &mpsc::Sender<std::result::Result<Event, Infallible>>,
    outcome: &StreamTermination,
) {
    match outcome {
        StreamTermination::Error {
            code,
            err_type,
            message,
        } => {
            let _ = send_sse_event(sse_tx, sse_error_event(err_type, code, message.clone())).await;
        }
        StreamTermination::Cancelled { message } => {
            let _ = send_sse_event(
                sse_tx,
                sse_error_event("request_cancelled", "request_cancelled", message.clone()),
            )
            .await;
        }
        StreamTermination::Finished { .. } => {}
    }
}

/// Parameters for driving an OpenAI `/v1/chat/completions` SSE response stream.
pub(crate) struct ChatSseStreamCtx {
    pub completion_id: String,
    pub call_prefix: String,
    pub model_name: String,
    pub created: u64,
    pub include_usage: bool,
    pub want_logprobs: bool,
    pub enable_thinking: bool,
    pub prompt_opened_think: bool,
    pub initial_muse_content: bool,
    pub stop_strings: Vec<String>,
    pub tools: Vec<ToolDefinition>,
    pub has_tools: bool,
    pub parser_kind: ParserKind,
    pub toolcall_options: ToolCallParserOptions,
    pub tokenizer: Arc<Sm75Tokenizer>,
    pub executor: Arc<dyn RequestExecutor>,
    pub deadline: Option<tokio::time::Instant>,
}

pub(crate) async fn drive_chat_completion_sse(
    ctx: ChatSseStreamCtx,
    mut token_rx: mpsc::UnboundedReceiver<TokenDelta>,
    sse_tx: mpsc::Sender<std::result::Result<Event, Infallible>>,
    mut telemetry: RequestTelemetryObserver,
) {
    let sp = ctx.tokenizer.special_tokens();
    let mut inc = ctx.tokenizer.streaming_decoder(false);
    let mut parser = StreamOutputParser::new_with_options(
        ctx.parser_kind,
        ctx.tools,
        ctx.toolcall_options,
    )
    .with_special_tokens(sp)
    .with_thinking_parsing(ctx.enable_thinking || ctx.prompt_opened_think)
    .with_tool_parsing(ctx.has_tools)
    .with_initial_thinking(ctx.prompt_opened_think)
    .with_call_id_prefix(ctx.call_prefix);
    if ctx.initial_muse_content {
        parser = parser.with_initial_muse_content(true);
    }
    let mut sent_role = false;
    let mut emitted_tool_calls = false;
    let mut prompt_tokens = 0u32;
    let mut completion_tokens = 0u32;
    let mut cached_tokens = 0u32;
    let mut outcome = StreamOutcomeTracker::new();
    let mut stop_holdback = StopSequenceHoldback::new(ctx.stop_strings);
    let mut stopped_by_str = false;
    let mut pending_logprobs: Vec<ChatTokenLogprob> = Vec::new();
    let mut timed_out = false;

    loop {
        let maybe_td = tokio::select! {
            biased;
            _ = sse_tx.closed() => {
                telemetry.abort();
                ctx.executor.cancel(&ctx.completion_id);
                return;
            }
            _ = wait_for_deadline(ctx.deadline) => {
                timed_out = true;
                break;
            }
            td = token_rx.recv() => td,
        };
        let Some(td) = maybe_td else {
            break;
        };
        telemetry.on_delta(&td);
        prompt_tokens = td.prompt_tokens;
        completion_tokens = td.completion_tokens;
        cached_tokens = td.cached_tokens;

        if ctx.want_logprobs && !td.token_logprobs.is_empty() {
            pending_logprobs.extend(build_chat_token_logprobs(
                &ctx.tokenizer,
                &td.token_logprobs,
            ));
        }

        let mut parsed = sm75_tokenizer::ParsedDelta::default();
        for &tid in &td.token_ids {
            if !is_stripped_control_token(sp, tid) {
                let piece = inc.push_token(tid);
                merge_parsed_delta(&mut parsed, parser.push_token(tid, &piece));
            }
        }

        if td.finished {
            outcome.record_finished(td.finish_reason.clone());
            // Do not flush parser or fabricate content if engine terminated abnormally.
            if !matches!(outcome.finalize(), StreamTermination::Finished { .. }) {
                break;
            }
            let tail_str = inc.finish();
            if !tail_str.is_empty() {
                let extra = parser.push_text(&tail_str);
                merge_parsed_delta(&mut parsed, extra);
            }
            let flushed = parser.finish();
            merge_parsed_delta(&mut parsed, flushed);
        }

        if stop_holdback.is_active() {
            if let Some(raw_content) = parsed.content.take() {
                let (safe, matched) = stop_holdback.push(&raw_content);
                if !safe.is_empty() {
                    parsed.content = Some(safe);
                }
                if matched.is_some() {
                    stopped_by_str = true;
                    outcome.record_stop_string();
                    ctx.executor.cancel(&ctx.completion_id);
                    // Suppress any candidate tool call emitted on the same frame after a stop sequence.
                    parsed.tool_calls.clear();
                }
            }
            if !stopped_by_str && (td.finished || !parsed.tool_calls.is_empty()) {
                let tail = stop_holdback.finish();
                if !tail.is_empty() {
                    parsed
                        .content
                        .get_or_insert_with(String::new)
                        .push_str(&tail);
                }
            }
        }

        if !parsed.is_empty() {
            if !parsed.tool_calls.is_empty() {
                emitted_tool_calls = true;
            }
            let role = if !sent_role {
                sent_role = true;
                Some("assistant".to_string())
            } else {
                None
            };
            let chunk_logprobs = if ctx.want_logprobs && !pending_logprobs.is_empty() {
                Some(ChatLogprobs {
                    content: std::mem::take(&mut pending_logprobs),
                })
            } else {
                None
            };
            let chunk = ChatCompletionChunk {
                id: ctx.completion_id.clone(),
                object: "chat.completion.chunk".to_string(),
                created: ctx.created,
                model: ctx.model_name.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: parsed_delta_to_chat_delta(&parsed, role),
                    logprobs: chunk_logprobs,
                    finish_reason: None,
                }],
                usage: None,
            };
            if let Some(ev) = sse_json_event(&chunk) {
                if !send_sse_event(&sse_tx, ev).await {
                    telemetry.abort();
                    ctx.executor.cancel(&ctx.completion_id);
                    return;
                }
            }
        }

        if td.finished || stopped_by_str {
            break;
        }
    }

    if timed_out {
        let timeout_err = StreamTermination::Error {
            code: "request_timeout",
            err_type: "timeout_error",
            message: "request exceeded configured SM75_REQUEST_TIMEOUT_SECS timeout".to_string(),
        };
        ctx.executor.cancel(&ctx.completion_id);
        emit_termination_error(&sse_tx, &timeout_err).await;
        telemetry.abort();
        return;
    }

    let term = outcome.finalize();
    let finish_reason = match term {
        StreamTermination::Finished { finish_reason } => finish_reason,
        abnormal => {
            ctx.executor.cancel(&ctx.completion_id);
            emit_termination_error(&sse_tx, &abnormal).await;
            telemetry.abort();
            return;
        }
    };

    let final_reason = resolve_chat_final_reason(emitted_tool_calls, finish_reason);
    let final_logprobs = if ctx.want_logprobs && !pending_logprobs.is_empty() {
        Some(ChatLogprobs {
            content: pending_logprobs,
        })
    } else {
        None
    };

    let final_chunk = ChatCompletionChunk {
        id: ctx.completion_id.clone(),
        object: "chat.completion.chunk".to_string(),
        created: ctx.created,
        model: ctx.model_name.clone(),
        choices: vec![ChatChunkChoice {
            index: 0,
            delta: ChatDelta {
                role: if !sent_role {
                    Some("assistant".to_string())
                } else {
                    None
                },
                ..Default::default()
            },
            logprobs: final_logprobs,
            finish_reason: Some(final_reason),
        }],
        usage: None,
    };
    if let Some(ev) = sse_json_event(&final_chunk) {
        if !send_sse_event(&sse_tx, ev).await {
            telemetry.abort();
            ctx.executor.cancel(&ctx.completion_id);
            return;
        }
    }

    if ctx.include_usage {
        let usage_chunk = ChatCompletionChunk {
            id: ctx.completion_id.clone(),
            object: "chat.completion.chunk".to_string(),
            created: ctx.created,
            model: ctx.model_name,
            choices: Vec::new(),
            usage: Some(UsageInfo {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
                prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
            }),
        };
        if let Some(ev) = sse_json_event(&usage_chunk) {
            if !send_sse_event(&sse_tx, ev).await {
                telemetry.abort();
                ctx.executor.cancel(&ctx.completion_id);
                return;
            }
        }
    }

    telemetry.finish();
    let _ = send_sse_event(&sse_tx, sse_done_event()).await;
}

/// Parameters for driving an OpenAI `/v1/completions` SSE response stream.
pub(crate) struct TextSseStreamCtx {
    pub completion_id: String,
    pub model_name: String,
    pub created: u64,
    pub include_usage: bool,
    pub stop_strings: Vec<String>,
    pub tokenizer: Arc<Sm75Tokenizer>,
    pub executor: Arc<dyn RequestExecutor>,
    pub deadline: Option<tokio::time::Instant>,
}

pub(crate) async fn drive_text_completion_sse(
    ctx: TextSseStreamCtx,
    mut token_rx: mpsc::UnboundedReceiver<TokenDelta>,
    sse_tx: mpsc::Sender<std::result::Result<Event, Infallible>>,
    mut telemetry: RequestTelemetryObserver,
) {
    let mut inc = ctx.tokenizer.streaming_decoder(true);
    let mut stop_holdback = StopSequenceHoldback::new(ctx.stop_strings);
    let mut prompt_tokens = 0u32;
    let mut completion_tokens = 0u32;
    let mut cached_tokens = 0u32;
    let mut outcome = StreamOutcomeTracker::new();
    let mut timed_out = false;

    loop {
        let maybe_td = tokio::select! {
            biased;
            _ = sse_tx.closed() => {
                telemetry.abort();
                ctx.executor.cancel(&ctx.completion_id);
                return;
            }
            _ = wait_for_deadline(ctx.deadline) => {
                timed_out = true;
                break;
            }
            td = token_rx.recv() => td,
        };
        let Some(td) = maybe_td else {
            break;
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

        let mut stopped = false;
        if stop_holdback.is_active() {
            let (safe, matched) = stop_holdback.push(&piece);
            piece = safe;
            if matched.is_some() {
                stopped = true;
                outcome.record_stop_string();
                ctx.executor.cancel(&ctx.completion_id);
            } else if td.finished {
                piece.push_str(&stop_holdback.finish());
            }
        }

        if !piece.is_empty() {
            let chunk = CompletionChunk {
                id: ctx.completion_id.clone(),
                object: "text_completion".to_string(),
                created: ctx.created,
                model: ctx.model_name.clone(),
                choices: vec![CompletionChoice {
                    index: 0,
                    text: piece,
                    finish_reason: None,
                }],
                usage: None,
            };
            if let Some(ev) = sse_json_event(&chunk) {
                if !send_sse_event(&sse_tx, ev).await {
                    telemetry.abort();
                    ctx.executor.cancel(&ctx.completion_id);
                    return;
                }
            }
        }

        if td.finished || stopped {
            break;
        }
    }

    if timed_out {
        let timeout_err = StreamTermination::Error {
            code: "request_timeout",
            err_type: "timeout_error",
            message: "request exceeded configured SM75_REQUEST_TIMEOUT_SECS timeout".to_string(),
        };
        ctx.executor.cancel(&ctx.completion_id);
        emit_termination_error(&sse_tx, &timeout_err).await;
        telemetry.abort();
        return;
    }

    let term = outcome.finalize();
    let finish_reason = match term {
        StreamTermination::Finished { finish_reason } => finish_reason,
        abnormal => {
            ctx.executor.cancel(&ctx.completion_id);
            emit_termination_error(&sse_tx, &abnormal).await;
            telemetry.abort();
            return;
        }
    };

    let final_chunk = CompletionChunk {
        id: ctx.completion_id.clone(),
        object: "text_completion".to_string(),
        created: ctx.created,
        model: ctx.model_name,
        choices: vec![CompletionChoice {
            index: 0,
            text: String::new(),
            finish_reason: Some(finish_reason),
        }],
        usage: ctx.include_usage.then(|| UsageInfo {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
        }),
    };
    if let Some(ev) = sse_json_event(&final_chunk) {
        if !send_sse_event(&sse_tx, ev).await {
            telemetry.abort();
            ctx.executor.cancel(&ctx.completion_id);
            return;
        }
    }
    telemetry.finish();
    let _ = send_sse_event(&sse_tx, sse_done_event()).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::EchoMockExecutor;
    use sm75_core::{EngineHandle, Sm75Config};
    use std::time::Instant;

    #[test]
    fn classify_finish_reason_never_fabricates_stop_on_eof_or_error() {
        assert_eq!(
            classify_finish_reason(false, None, false),
            StreamTermination::Error {
                code: "stream_premature_eof",
                err_type: "server_error",
                message: "generation stream closed unexpectedly before completion".to_string(),
            }
        );
        assert!(matches!(
            classify_finish_reason(true, Some("error"), false),
            StreamTermination::Error { code: "engine_error", .. }
        ));
        assert!(matches!(
            classify_finish_reason(true, Some("error: cuda OOM"), false),
            StreamTermination::Error { code: "engine_error", .. }
        ));
        assert!(matches!(
            classify_finish_reason(true, Some("aborted"), false),
            StreamTermination::Cancelled { .. }
        ));
        assert!(matches!(
            classify_finish_reason(true, Some("cancelled"), false),
            StreamTermination::Cancelled { .. }
        ));
        assert_eq!(
            classify_finish_reason(true, None, false),
            StreamTermination::Finished {
                finish_reason: "stop".to_string(),
            }
        );
        assert_eq!(
            classify_finish_reason(true, Some("length"), false),
            StreamTermination::Finished {
                finish_reason: "length".to_string(),
            }
        );
        assert_eq!(
            classify_finish_reason(false, None, true),
            StreamTermination::Finished {
                finish_reason: "stop".to_string(),
            }
        );
    }

    async fn drain_events(mut rx: mpsc::Receiver<std::result::Result<Event, Infallible>>) -> String {
        let mut out = String::new();
        while let Some(Ok(ev)) = rx.recv().await {
            out.push_str(&format!("{ev:?}\n"));
        }
        out
    }

    fn make_ctx(tok: &Arc<Sm75Tokenizer>) -> ChatSseStreamCtx {
        let cfg = Sm75Config::default();
        let exec = Arc::new(EchoMockExecutor::new(cfg, Arc::clone(tok)));
        ChatSseStreamCtx {
            completion_id: "chatcmpl-test".to_string(),
            call_prefix: "call_test".to_string(),
            model_name: "Qwen4".to_string(),
            created: 1,
            include_usage: true,
            want_logprobs: false,
            enable_thinking: true,
            prompt_opened_think: false,
            initial_muse_content: false,
            stop_strings: Vec::new(),
            tools: Vec::new(),
            has_tools: false,
            parser_kind: ParserKind::Qwen4,
            toolcall_options: ToolCallParserOptions::default(),
            tokenizer: Arc::clone(tok),
            executor: exec,
            deadline: None,
        }
    }

    #[tokio::test]
    async fn chat_sse_premature_eof_emits_error_event_without_stop_or_done() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let ctx = make_ctx(&tok);
        let metrics = ctx.executor.metrics();
        let telemetry = RequestTelemetryObserver::with_submitted_at(metrics.clone(), Instant::now(), 4);
        let (tx, rx) = mpsc::unbounded_channel();
        let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);

        // Send a partial chunk then drop sender WITHOUT finished=true.
        tx.send(TokenDelta {
            seq_id: 1,
            request_id: "chatcmpl-test".to_string(),
            token_ids: tok.encode_ordinary("partial"),
            finished: false,
            finish_reason: None,
            prompt_tokens: 4,
            completion_tokens: 7,
            cached_tokens: 0,
            token_logprobs: Vec::new(),
        })
        .unwrap();
        drop(tx);

        drive_chat_completion_sse(ctx, rx, sse_tx, telemetry).await;
        let dumped = drain_events(sse_rx).await;
        assert!(dumped.contains("partial"));
        assert!(dumped.contains("stream_premature_eof"));
        assert!(dumped.contains("error"));
        assert!(!dumped.contains("stop"));
        assert!(!dumped.contains("[DONE]"));
        let prom = metrics.render_prometheus("Qwen4");
        assert!(prom.contains("vllm:e2e_request_latency_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 0"));
    }

    #[tokio::test]
    async fn chat_sse_engine_error_and_abort_emit_error_event_without_done() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        for (reason, expected_code) in [
            ("error: device lost", "engine_error"),
            ("aborted", "request_cancelled"),
        ] {
            let ctx = make_ctx(&tok);
            let telemetry = RequestTelemetryObserver::with_submitted_at(
                ctx.executor.metrics(),
                Instant::now(),
                4,
            );
            let (tx, rx) = mpsc::unbounded_channel();
            let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
            tx.send(TokenDelta {
                seq_id: 1,
                request_id: "chatcmpl-test".to_string(),
                token_ids: Vec::new(),
                finished: true,
                finish_reason: Some(reason.to_string()),
                prompt_tokens: 4,
                completion_tokens: 0,
                cached_tokens: 0,
                token_logprobs: Vec::new(),
            })
            .unwrap();
            drop(tx);

            drive_chat_completion_sse(ctx, rx, sse_tx, telemetry).await;
            let dumped = drain_events(sse_rx).await;
            assert!(dumped.contains(expected_code), "missing {expected_code}: {dumped}");
            assert!(!dumped.contains("stop"));
            assert!(!dumped.contains("[DONE]"));
        }
    }

    #[tokio::test]
    async fn text_sse_premature_eof_emits_error_event_without_stop_or_done() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let cfg = Sm75Config::default();
        let exec = Arc::new(EchoMockExecutor::new(cfg, Arc::clone(&tok)));
        let telemetry = RequestTelemetryObserver::with_submitted_at(exec.metrics(), Instant::now(), 2);
        let ctx = TextSseStreamCtx {
            completion_id: "cmpl-test".to_string(),
            model_name: "Qwen4".to_string(),
            created: 1,
            include_usage: true,
            stop_strings: Vec::new(),
            tokenizer: Arc::clone(&tok),
            executor: exec,
            deadline: None,
        };
        let (tx, rx) = mpsc::unbounded_channel();
        let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
        tx.send(TokenDelta {
            seq_id: 1,
            request_id: "cmpl-test".to_string(),
            token_ids: tok.encode_ordinary("hi"),
            finished: false,
            finish_reason: None,
            prompt_tokens: 2,
            completion_tokens: 2,
            cached_tokens: 0,
            token_logprobs: Vec::new(),
        })
        .unwrap();
        drop(tx);

        drive_text_completion_sse(ctx, rx, sse_tx, telemetry).await;
        let dumped = drain_events(sse_rx).await;
        assert!(dumped.contains("hi"));
        assert!(dumped.contains("stream_premature_eof"));
        assert!(!dumped.contains("stop"));
        assert!(!dumped.contains("[DONE]"));
    }

    #[tokio::test]
    async fn chat_sse_empty_channel_drop_without_tokens_emits_error() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let ctx = make_ctx(&tok);
        let telemetry = RequestTelemetryObserver::with_submitted_at(
            ctx.executor.metrics(),
            Instant::now(),
            4,
        );
        let (tx, rx) = mpsc::unbounded_channel();
        let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
        drop(tx);

        drive_chat_completion_sse(ctx, rx, sse_tx, telemetry).await;
        let dumped = drain_events(sse_rx).await;
        assert!(dumped.contains("stream_premature_eof"));
        assert!(!dumped.contains("stop"));
        assert!(!dumped.contains("[DONE]"));
    }

    #[tokio::test]
    async fn chat_sse_without_tools_does_not_parse_tool_call_tags() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let ctx = make_ctx(&tok);
        assert!(ctx.tools.is_empty());
        let telemetry = RequestTelemetryObserver::with_submitted_at(
            ctx.executor.metrics(),
            Instant::now(),
            4,
        );
        let (tx, rx) = mpsc::unbounded_channel();
        let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
        let literal = "<tool_call>\n<function=fake>\n</function>\n</tool_call>";
        tx.send(TokenDelta {
            seq_id: 1,
            request_id: "chatcmpl-test".to_string(),
            token_ids: tok.encode(literal, true),
            finished: true,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: 4,
            completion_tokens: 16,
            cached_tokens: 0,
            token_logprobs: Vec::new(),
        })
        .unwrap();
        drop(tx);

        drive_chat_completion_sse(ctx, rx, sse_tx, telemetry).await;
        let dumped = drain_events(sse_rx).await;
        assert!(dumped.contains(r#"\"finish_reason\":\"stop\""#), "expected stop: {dumped}");
        assert!(!dumped.contains(r#"\"finish_reason\":\"tool_calls\""#), "unexpected tool_calls: {dumped}");
        assert!(!dumped.contains(r#"\"tool_calls\":"#), "unexpected tool_calls delta: {dumped}");
        assert!(dumped.contains("<tool_call>"), "literal tag should stay in content: {dumped}");
    }

    #[tokio::test]
    async fn chat_and_text_sse_cancel_immediately_on_mid_prefill_disconnect_and_timeout() {
        use sm75_core::{KvPoolStats, EngineMetrics};
        use std::sync::Mutex;
        use std::time::Duration;

        struct CancelSpyExecutor {
            inner: EchoMockExecutor,
            cancelled: Arc<Mutex<Vec<String>>>,
        }

        impl EngineHandle for CancelSpyExecutor {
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

        impl RequestExecutor for CancelSpyExecutor {
            fn submit(
                &self,
                req: crate::executor::ExecutionRequest,
            ) -> sm75_core::Result<mpsc::UnboundedReceiver<TokenDelta>> {
                self.inner.submit(req)
            }
            fn cancel(&self, request_id: &str) {
                self.cancelled.lock().unwrap().push(request_id.to_string());
            }
        }

        let tok = Arc::new(Sm75Tokenizer::fallback_byte());

        // 1. Chat SSE mid-prefill disconnect cancels immediately without waiting for token_tx.
        let cancelled_chat = Arc::new(Mutex::new(Vec::new()));
        let exec_chat = Arc::new(CancelSpyExecutor {
            inner: EchoMockExecutor::new(Sm75Config::default(), Arc::clone(&tok)),
            cancelled: Arc::clone(&cancelled_chat),
        });
        let telemetry_chat = RequestTelemetryObserver::with_submitted_at(
            exec_chat.metrics(),
            Instant::now(),
            1024,
        );
        let ctx_chat = ChatSseStreamCtx {
            completion_id: "chatcmpl-hangup".to_string(),
            call_prefix: "call_hangup".to_string(),
            model_name: "Qwen4".to_string(),
            created: 1,
            include_usage: true,
            want_logprobs: false,
            enable_thinking: true,
            prompt_opened_think: false,
            initial_muse_content: false,
            stop_strings: Vec::new(),
            tools: Vec::new(),
            has_tools: false,
            parser_kind: ParserKind::Qwen4,
            toolcall_options: ToolCallParserOptions::default(),
            tokenizer: Arc::clone(&tok),
            executor: exec_chat.clone(),
            deadline: None,
        };
        let (_token_tx_chat, token_rx_chat) = mpsc::unbounded_channel();
        let (sse_tx_chat, sse_rx_chat) = mpsc::channel(SSE_CHANNEL_CAPACITY);
        let handle_chat = tokio::spawn(drive_chat_completion_sse(
            ctx_chat,
            token_rx_chat,
            sse_tx_chat,
            telemetry_chat,
        ));
        tokio::task::yield_now().await;
        drop(sse_rx_chat);
        tokio::time::timeout(Duration::from_secs(2), handle_chat)
            .await
            .expect("chat SSE driver must exit immediately on disconnect")
            .unwrap();
        assert_eq!(
            *cancelled_chat.lock().unwrap(),
            vec!["chatcmpl-hangup".to_string()]
        );

        // 2. Text SSE mid-prefill disconnect cancels immediately without waiting for token_tx.
        let cancelled_text = Arc::new(Mutex::new(Vec::new()));
        let exec_text = Arc::new(CancelSpyExecutor {
            inner: EchoMockExecutor::new(Sm75Config::default(), Arc::clone(&tok)),
            cancelled: Arc::clone(&cancelled_text),
        });
        let telemetry_text = RequestTelemetryObserver::with_submitted_at(
            exec_text.metrics(),
            Instant::now(),
            1024,
        );
        let ctx_text = TextSseStreamCtx {
            completion_id: "cmpl-hangup".to_string(),
            model_name: "Qwen4".to_string(),
            created: 1,
            include_usage: true,
            stop_strings: Vec::new(),
            tokenizer: Arc::clone(&tok),
            executor: exec_text.clone(),
            deadline: None,
        };
        let (_token_tx_text, token_rx_text) = mpsc::unbounded_channel();
        let (sse_tx_text, sse_rx_text) = mpsc::channel(SSE_CHANNEL_CAPACITY);
        let handle_text = tokio::spawn(drive_text_completion_sse(
            ctx_text,
            token_rx_text,
            sse_tx_text,
            telemetry_text,
        ));
        tokio::task::yield_now().await;
        drop(sse_rx_text);
        tokio::time::timeout(Duration::from_secs(2), handle_text)
            .await
            .expect("text SSE driver must exit immediately on disconnect")
            .unwrap();
        assert_eq!(
            *cancelled_text.lock().unwrap(),
            vec!["cmpl-hangup".to_string()]
        );

        // 3. Chat SSE timeout cancels GPU compute and emits request_timeout error event.
        let cancelled_to = Arc::new(Mutex::new(Vec::new()));
        let exec_to = Arc::new(CancelSpyExecutor {
            inner: EchoMockExecutor::new(Sm75Config::default(), Arc::clone(&tok)),
            cancelled: Arc::clone(&cancelled_to),
        });
        let telemetry_to = RequestTelemetryObserver::with_submitted_at(
            exec_to.metrics(),
            Instant::now(),
            1024,
        );
        let ctx_to = ChatSseStreamCtx {
            completion_id: "chatcmpl-timeout".to_string(),
            call_prefix: "call_to".to_string(),
            model_name: "Qwen4".to_string(),
            created: 1,
            include_usage: true,
            want_logprobs: false,
            enable_thinking: true,
            prompt_opened_think: false,
            initial_muse_content: false,
            stop_strings: Vec::new(),
            tools: Vec::new(),
            has_tools: false,
            parser_kind: ParserKind::Qwen4,
            toolcall_options: ToolCallParserOptions::default(),
            tokenizer: Arc::clone(&tok),
            executor: exec_to,
            deadline: Some(tokio::time::Instant::now() + Duration::from_millis(20)),
        };
        let (_token_tx_to, token_rx_to) = mpsc::unbounded_channel();
        let (sse_tx_to, sse_rx_to) = mpsc::channel(SSE_CHANNEL_CAPACITY);
        drive_chat_completion_sse(ctx_to, token_rx_to, sse_tx_to, telemetry_to).await;
        let dumped = drain_events(sse_rx_to).await;
        assert!(dumped.contains("request_timeout"), "expected request_timeout: {dumped}");
        assert!(!dumped.contains("[DONE]"));
        assert_eq!(
            *cancelled_to.lock().unwrap(),
            vec!["chatcmpl-timeout".to_string()]
        );
    }

    #[tokio::test]
    async fn chat_sse_streams_muse_glimmer_atem_reasoning_content_and_tool_calls() {
        let tok = Arc::new(Sm75Tokenizer::fallback_muse());
        let cfg = Sm75Config {
            arch: sm75_core::ModelArch::MuseGlimmer15_30B,
            ..Default::default()
        };
        let exec = Arc::new(EchoMockExecutor::new(cfg, Arc::clone(&tok)));
        let telemetry = RequestTelemetryObserver::with_submitted_at(
            exec.metrics(),
            Instant::now(),
            8,
        );
        let ctx = ChatSseStreamCtx {
            completion_id: "chatcmpl-muse".to_string(),
            call_prefix: "call_muse".to_string(),
            model_name: "Muse-Glimmer-1.5-30B".to_string(),
            created: 1,
            include_usage: true,
            want_logprobs: false,
            enable_thinking: true,
            prompt_opened_think: false,
            initial_muse_content: false,
            stop_strings: Vec::new(),
            tools: vec![ToolDefinition::function(
                "get_weather",
                "Weather",
                serde_json::json!({
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}
                }),
            )],
            has_tools: true,
            parser_kind: ParserKind::MuseGlimmer,
            toolcall_options: ToolCallParserOptions::default(),
            tokenizer: Arc::clone(&tok),
            executor: exec,
            deadline: None,
        };
        let payload = concat!(
            " to=self<|message|>Plan weather lookup.<|eom|>",
            "<|start|>assistant to=commentary<|message|>Checking...<|eom|>",
            "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Tokyo</atem:parameter>\n",
            "<atem:parameter name=\"days\">2</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eom|>",
            "<|start|>assistant to=user<|message|>Done!<|eot|>"
        );
        let (tx, rx) = mpsc::unbounded_channel();
        let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
        let ids = tok.encode(payload, true);
        let total = ids.len();
        let mut emitted = 0usize;
        for chunk in ids.chunks(5) {
            emitted += chunk.len();
            tx.send(TokenDelta {
                seq_id: 1,
                request_id: "chatcmpl-muse".to_string(),
                token_ids: chunk.to_vec(),
                finished: emitted >= total,
                finish_reason: (emitted >= total).then(|| "stop".to_string()),
                prompt_tokens: 8,
                completion_tokens: emitted as u32,
                cached_tokens: 0,
                token_logprobs: Vec::new(),
            })
            .unwrap();
        }
        drop(tx);

        drive_chat_completion_sse(ctx, rx, sse_tx, telemetry).await;
        let stream = futures::stream::unfold(sse_rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        let resp = axum::response::IntoResponse::into_response(axum::response::Sse::new(stream));
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let sse_body = String::from_utf8(bytes.to_vec()).unwrap();

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        let mut finish_reason = None;
        let mut saw_done = false;
        for line in sse_body.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() {
                continue;
            }
            if data == "[DONE]" {
                saw_done = true;
                continue;
            }
            let chunk: ChatCompletionChunk = serde_json::from_str(data).unwrap();
            for choice in chunk.choices {
                if let Some(r) = choice.delta.reasoning_content {
                    reasoning.push_str(&r);
                }
                if let Some(c) = choice.delta.content {
                    content.push_str(&c);
                }
                if let Some(tcs) = choice.delta.tool_calls {
                    tool_calls.extend(tcs);
                }
                if choice.finish_reason.is_some() {
                    finish_reason = choice.finish_reason;
                }
            }
        }

        assert_eq!(reasoning, "Plan weather lookup.");
        assert_eq!(content, "Checking...Done!");
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name.as_deref(), Some("get_weather"));
        let args: serde_json::Value =
            serde_json::from_str(&tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["city"], "Tokyo");
        assert_eq!(args["days"], 2);
        assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
        assert!(saw_done, "missing [DONE]: {sse_body}");
        assert!(!sse_body.contains("<|eot|>"), "leaked <|eot|>: {sse_body}");
        assert!(!sse_body.contains("<|message|>"), "leaked <|message|>: {sse_body}");
    }

    #[tokio::test]
    async fn chat_sse_muse_initial_content_preserves_leading_to_equals() {
        let tok = Arc::new(Sm75Tokenizer::fallback_muse());
        let cfg = Sm75Config {
            arch: sm75_core::ModelArch::MuseGlimmer15_30B,
            ..Default::default()
        };
        let exec = Arc::new(EchoMockExecutor::new(cfg, Arc::clone(&tok)));
        let telemetry = RequestTelemetryObserver::with_submitted_at(
            exec.metrics(),
            Instant::now(),
            4,
        );
        let ctx = ChatSseStreamCtx {
            completion_id: "chatcmpl-muse-prefill".to_string(),
            call_prefix: "call_mp".to_string(),
            model_name: "Muse-Glimmer-1.5-30B".to_string(),
            created: 1,
            include_usage: false,
            want_logprobs: false,
            enable_thinking: false,
            prompt_opened_think: false,
            initial_muse_content: true,
            stop_strings: Vec::new(),
            tools: Vec::new(),
            has_tools: false,
            parser_kind: ParserKind::MuseGlimmer,
            toolcall_options: ToolCallParserOptions::default(),
            tokenizer: Arc::clone(&tok),
            executor: exec,
            deadline: None,
        };
        let (tx, rx) = mpsc::unbounded_channel();
        let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
        tx.send(TokenDelta {
            seq_id: 1,
            request_id: "chatcmpl-muse-prefill".to_string(),
            token_ids: tok.encode("to=Alice<|message|>hello<|eot|>", true),
            finished: true,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: 4,
            completion_tokens: 16,
            cached_tokens: 0,
            token_logprobs: Vec::new(),
        })
        .unwrap();
        drop(tx);

        drive_chat_completion_sse(ctx, rx, sse_tx, telemetry).await;
        let dumped = drain_events(sse_rx).await;
        assert!(dumped.contains("to=Alice<|message|>hello"), "content misparsed as header: {dumped}");
        assert!(!dumped.contains("reasoning_content"), "unexpected reasoning: {dumped}");
    }

    #[test]
    fn stop_sequence_holdback_never_leaks_multi_token_prefix_and_flushes_on_eos() {
        let mut hb = StopSequenceHoldback::new(vec![
            "\nHuman:".to_string(),
            "```".to_string(),
            "</answer>".to_string(),
        ]);
        let (s1, m1) = hb.push("Hello\n");
        assert_eq!(s1, "Hello");
        assert!(m1.is_none());
        let (s2, m2) = hb.push("Human");
        assert_eq!(s2, "");
        assert!(m2.is_none());
        let (s3, m3) = hb.push(": trailing");
        assert_eq!(s3, "");
        assert_eq!(m3.as_deref(), Some("\nHuman:"));
        assert_eq!(hb.finish(), "");

        // Natural EOS flushes partial prefix cleanly.
        let mut hb2 = StopSequenceHoldback::new(vec!["\nHuman:".to_string()]);
        let (a1, ma1) = hb2.push("Done\nHu");
        assert_eq!(a1, "Done");
        assert!(ma1.is_none());
        assert_eq!(hb2.finish(), "\nHu");
    }
}
