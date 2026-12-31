//! Anthropic `/v1/messages` SSE event streaming driver.
//!
//! Emits standard Anthropic streaming events (`message_start`, `content_block_start`,
//! `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`) via
//! `openai_stream::sse_named_json_event`, and strictly preserves honest error reporting:
//! premature EOF, engine error, or abort ALWAYS emits `event: error` and NEVER fabricates
//! `end_turn` or `message_stop`.

use crate::anthropic::sign_thinking_block;
use crate::executor::RequestExecutor;
use crate::openai_stream::{
    send_sse_event, sse_named_json_event, wait_for_deadline, StopSequenceHoldback,
    StreamOutcomeTracker, StreamTermination,
};
use crate::routes::{is_stripped_control_token, merge_parsed_delta, RequestTelemetryObserver};
use axum::response::sse::Event;
use serde::Serialize;
use serde_json::json;
use sm75_core::TokenDelta;
use sm75_tokenizer::parser::ToolCallParserOptions;
use sm75_tokenizer::{ParserKind, Sm75Tokenizer, StreamOutputParser, ToolDefinition};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;

/// Default interval between Anthropic SSE `event: ping` keepalive frames during prefill/thinking stalls.
pub const DEFAULT_ANTHROPIC_PING_INTERVAL: Duration = Duration::from_secs(15);

/// Map a normal engine completion reason to the Anthropic Messages `stop_reason` enum.
///
/// Must ONLY be called after `StreamOutcomeTracker::finalize()` returns
/// `StreamTermination::Finished`.
///
/// Priority: `"length"` / `"max_tokens"` and `"stop_sequence"` ALWAYS take precedence over
/// `has_tool_use` so truncated tool calls honestly report `"max_tokens"`, NOT `"tool_use"`.
pub fn map_anthropic_stop_reason(has_tool_use: bool, raw_reason: &str) -> &'static str {
    let lower = raw_reason.trim().to_ascii_lowercase();
    match lower.as_str() {
        "length" | "max_tokens" => return "max_tokens",
        "stop_sequence" => return "stop_sequence",
        _ => {}
    }
    if has_tool_use {
        return "tool_use";
    }
    match lower.as_str() {
        "tool_calls" | "tool_use" => "tool_use",
        _ => "end_turn",
    }
}

/// Find the earliest matching stop sequence in `accumulated`, returning `(byte_pos, matched_seq)`.
pub fn find_stop_cut_with_match(accumulated: &str, stop_sequences: &[String]) -> Option<(usize, String)> {
    let mut best: Option<(usize, &str)> = None;
    for seq in stop_sequences {
        if seq.is_empty() {
            continue;
        }
        if let Some(pos) = accumulated.find(seq.as_str()) {
            match best {
                Some((best_pos, _)) if pos >= best_pos => {}
                _ => best = Some((pos, seq.as_str())),
            }
        }
    }
    best.map(|(pos, s)| (pos, s.to_string()))
}

#[derive(Debug, Clone, Serialize)]
struct AnthropicSseErrorBody {
    r#type: String,
    message: String,
    code: String,
}

#[derive(Debug, Clone, Serialize)]
struct AnthropicSseErrorEnvelope {
    r#type: &'static str,
    error: AnthropicSseErrorBody,
}

async fn emit_event<T: Serialize>(
    sse_tx: &mpsc::Sender<std::result::Result<Event, Infallible>>,
    event_name: &str,
    payload: &T,
) -> bool {
    let Some(ev) = sse_named_json_event(event_name, payload) else {
        return true;
    };
    send_sse_event(sse_tx, ev).await
}

async fn emit_anthropic_error(
    sse_tx: &mpsc::Sender<std::result::Result<Event, Infallible>>,
    outcome: &StreamTermination,
) {
    let (err_type, code, message) = match outcome {
        StreamTermination::Error { code, message, .. } => ("api_error", *code, message.clone()),
        StreamTermination::Cancelled { message } => {
            ("request_cancelled", "request_cancelled", message.clone())
        }
        StreamTermination::Finished { .. } => return,
    };
    let env = AnthropicSseErrorEnvelope {
        r#type: "error",
        error: AnthropicSseErrorBody {
            r#type: err_type.to_string(),
            message,
            code: code.to_string(),
        },
    };
    let _ = emit_event(sse_tx, "error", &env).await;
}

async fn send_anthropic_start_if_needed(
    sse_tx: &mpsc::Sender<std::result::Result<Event, Infallible>>,
    sent: &mut bool,
    message_id: &str,
    model_name: &str,
    prompt_tokens: u32,
    cached: u32,
) -> bool {
    if *sent {
        return true;
    }
    *sent = true;
    let effective_cached = cached.min(prompt_tokens);
    let uncached_input = prompt_tokens.saturating_sub(effective_cached);
    let mut usage = json!({
        "input_tokens": uncached_input,
        "output_tokens": 0,
    });
    if effective_cached > 0 {
        if let Some(obj) = usage.as_object_mut() {
            obj.insert(
                "cache_read_input_tokens".to_string(),
                json!(effective_cached),
            );
        }
    }
    let payload = json!({
        "type": "message_start",
        "message": {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": model_name,
            "stop_reason": null,
            "stop_sequence": null,
            "usage": usage,
        }
    });
    emit_event(sse_tx, "message_start", &payload).await
}

async fn close_anthropic_open_block(
    sse_tx: &mpsc::Sender<std::result::Result<Event, Infallible>>,
    open: &mut Option<OpenBlock>,
    thinking_sig_key: &[u8; 32],
) -> bool {
    let Some(blk) = open.take() else {
        return true;
    };
    let index = match &blk {
        OpenBlock::Thinking { index, text } => {
            let signature = sign_thinking_block(thinking_sig_key, text);
            let sig_delta = json!({
                "type": "content_block_delta",
                "index": index,
                "delta": {
                    "type": "signature_delta",
                    "signature": signature,
                }
            });
            if !emit_event(sse_tx, "content_block_delta", &sig_delta).await {
                return false;
            }
            *index
        }
        OpenBlock::Text { index } => *index,
    };
    let payload = json!({
        "type": "content_block_stop",
        "index": index,
    });
    emit_event(sse_tx, "content_block_stop", &payload).await
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum OpenBlock {
    Thinking { index: usize, text: String },
    Text { index: usize },
}

/// Parameters required to drive an Anthropic `/v1/messages` SSE stream.
pub(crate) struct AnthropicSseStreamCtx {
    pub message_id: String,
    pub call_prefix: String,
    pub model_name: String,
    pub prompt_tokens_est: u32,
    pub enable_thinking: bool,
    pub prompt_opened_think: bool,
    pub initial_muse_content: bool,
    pub stop_sequences: Vec<String>,
    pub tools: Vec<ToolDefinition>,
    pub has_tools: bool,
    pub parser_kind: ParserKind,
    pub toolcall_options: ToolCallParserOptions,
    pub thinking_sig_key: [u8; 32],
    pub ping_interval: Duration,
    pub tokenizer: Arc<Sm75Tokenizer>,
    pub executor: Arc<dyn RequestExecutor>,
    pub deadline: Option<tokio::time::Instant>,
}

/// Drive token deltas into an Anthropic-spec SSE stream without fabricating `end_turn` on errors.
pub(crate) async fn drive_anthropic_messages_sse(
    ctx: AnthropicSseStreamCtx,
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

    let mut sent_message_start = false;
    let mut open_block: Option<OpenBlock> = None;
    let mut pending_thinking_ws = String::new();
    let mut next_block_index = 0usize;
    let mut emitted_tool_calls = false;
    let mut prompt_tokens = ctx.prompt_tokens_est;
    let mut completion_tokens = 0u32;
    let mut cached_tokens = 0u32;
    let mut stop_holdback = StopSequenceHoldback::new(ctx.stop_sequences);
    let mut matched_stop_seq: Option<String> = None;
    let mut outcome = StreamOutcomeTracker::new();
    let mut timed_out = false;

    let ping_interval = if ctx.ping_interval.is_zero() {
        DEFAULT_ANTHROPIC_PING_INTERVAL
    } else {
        ctx.ping_interval
    };
    let mut ping_ticker =
        tokio::time::interval_at(tokio::time::Instant::now() + ping_interval, ping_interval);
    ping_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    loop {
        let maybe_td = tokio::select! {
            biased;
            _ = sse_tx.closed() => {
                telemetry.abort();
                ctx.executor.cancel(&ctx.message_id);
                return;
            }
            _ = wait_for_deadline(ctx.deadline) => {
                timed_out = true;
                break;
            }
            td = token_rx.recv() => td,
            _ = ping_ticker.tick() => {
                if !emit_event(&sse_tx, "ping", &json!({ "type": "ping" })).await {
                    telemetry.abort();
                    ctx.executor.cancel(&ctx.message_id);
                    return;
                }
                continue;
            }
        };
        let Some(td) = maybe_td else {
            break;
        };
        telemetry.on_delta(&td);
        if td.prompt_tokens > 0 {
            prompt_tokens = td.prompt_tokens;
        }
        completion_tokens = td.completion_tokens;
        cached_tokens = td.cached_tokens;

        let mut parsed = sm75_tokenizer::ParsedDelta::default();
        for &tid in &td.token_ids {
            if !is_stripped_control_token(sp, tid) {
                let piece = inc.push_token(tid);
                merge_parsed_delta(&mut parsed, parser.push_token(tid, &piece));
            }
        }

        if td.finished {
            outcome.record_finished(td.finish_reason.clone());
            // Never flush buffered content or synthesize end_turn after an abnormal termination.
            if !matches!(outcome.finalize(), StreamTermination::Finished { .. }) {
                break;
            }
            let tail_str = inc.finish();
            if !tail_str.is_empty() {
                merge_parsed_delta(&mut parsed, parser.push_text(&tail_str));
            }
            merge_parsed_delta(&mut parsed, parser.finish());
        }

        // Emit `message_start` immediately upon receiving the first valid engine delta
        // (do NOT delay `message_start` while buffering initial tool call tokens!).
        if !send_anthropic_start_if_needed(
            &sse_tx,
            &mut sent_message_start,
            &ctx.message_id,
            &ctx.model_name,
            prompt_tokens,
            cached_tokens,
        )
        .await
        {
            telemetry.abort();
            ctx.executor.cancel(&ctx.message_id);
            return;
        }

        if stop_holdback.is_active() {
            if let Some(raw_text) = parsed.content.take() {
                let (safe, matched) = stop_holdback.push(&raw_text);
                if !safe.is_empty() {
                    parsed.content = Some(safe);
                }
                if let Some(seq) = matched {
                    matched_stop_seq = Some(seq);
                    outcome.record_stop_string();
                    ctx.executor.cancel(&ctx.message_id);
                    // Stop cleanly without emitting trailing tool_calls after a stop sequence.
                    parsed.tool_calls.clear();
                }
            }
            if matched_stop_seq.is_none() && (td.finished || !parsed.tool_calls.is_empty()) {
                let tail = stop_holdback.finish();
                if !tail.is_empty() {
                    parsed
                        .content
                        .get_or_insert_with(String::new)
                        .push_str(&tail);
                }
            }
        }

        if let Some(thinking) = parsed.reasoning_content.filter(|s| !s.is_empty()) {
            let chunk_to_emit = match &open_block {
                Some(OpenBlock::Thinking { .. }) => Some(thinking),
                _ => {
                    pending_thinking_ws.push_str(&thinking);
                    if pending_thinking_ws.trim().is_empty() {
                        None
                    } else {
                        Some(std::mem::take(&mut pending_thinking_ws))
                    }
                }
            };
            if let Some(thinking_piece) = chunk_to_emit {
                let idx = match open_block {
                    Some(OpenBlock::Thinking { index, .. }) => index,
                    _ => {
                        if !close_anthropic_open_block(
                            &sse_tx,
                            &mut open_block,
                            &ctx.thinking_sig_key,
                        )
                        .await
                        {
                            telemetry.abort();
                            ctx.executor.cancel(&ctx.message_id);
                            return;
                        }
                        let i = next_block_index;
                        next_block_index += 1;
                        let start = json!({
                            "type": "content_block_start",
                            "index": i,
                            "content_block": {
                                "type": "thinking",
                                "thinking": "",
                                "signature": "",
                            }
                        });
                        if !emit_event(&sse_tx, "content_block_start", &start).await {
                            telemetry.abort();
                            ctx.executor.cancel(&ctx.message_id);
                            return;
                        }
                        open_block = Some(OpenBlock::Thinking {
                            index: i,
                            text: String::new(),
                        });
                        i
                    }
                };
                if let Some(OpenBlock::Thinking { text, .. }) = open_block.as_mut() {
                    text.push_str(&thinking_piece);
                }
                let delta = json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {
                        "type": "thinking_delta",
                        "thinking": thinking_piece,
                    }
                });
                if !emit_event(&sse_tx, "content_block_delta", &delta).await {
                    telemetry.abort();
                    ctx.executor.cancel(&ctx.message_id);
                    return;
                }
            }
        }

        if let Some(text) = parsed.content.filter(|s| !s.is_empty()) {
            pending_thinking_ws.clear();
            let idx = match open_block {
                Some(OpenBlock::Text { index }) => index,
                _ => {
                    if !close_anthropic_open_block(
                        &sse_tx,
                        &mut open_block,
                        &ctx.thinking_sig_key,
                    )
                    .await
                    {
                        telemetry.abort();
                        ctx.executor.cancel(&ctx.message_id);
                        return;
                    }
                    let i = next_block_index;
                    next_block_index += 1;
                    let start = json!({
                        "type": "content_block_start",
                        "index": i,
                        "content_block": {
                            "type": "text",
                            "text": "",
                        }
                    });
                    if !emit_event(&sse_tx, "content_block_start", &start).await {
                        telemetry.abort();
                        ctx.executor.cancel(&ctx.message_id);
                        return;
                    }
                    open_block = Some(OpenBlock::Text { index: i });
                    i
                }
            };
            let delta = json!({
                "type": "content_block_delta",
                "index": idx,
                "delta": {
                    "type": "text_delta",
                    "text": text,
                }
            });
            if !emit_event(&sse_tx, "content_block_delta", &delta).await {
                telemetry.abort();
                ctx.executor.cancel(&ctx.message_id);
                return;
            }
        }

        for tc in parsed.tool_calls {
            pending_thinking_ws.clear();
            if !close_anthropic_open_block(&sse_tx, &mut open_block, &ctx.thinking_sig_key).await {
                telemetry.abort();
                ctx.executor.cancel(&ctx.message_id);
                return;
            }
            emitted_tool_calls = true;
            let i = next_block_index;
            next_block_index += 1;
            let tool_id = tc.id.unwrap_or_else(|| format!("toolu_{}", tc.index));
            let tool_name = tc.name.unwrap_or_default();
            let start = json!({
                "type": "content_block_start",
                "index": i,
                "content_block": {
                    "type": "tool_use",
                    "id": tool_id,
                    "name": tool_name,
                    "input": {},
                }
            });
            if !emit_event(&sse_tx, "content_block_start", &start).await {
                telemetry.abort();
                ctx.executor.cancel(&ctx.message_id);
                return;
            }
            if !tc.arguments.is_empty() {
                let delta = json!({
                    "type": "content_block_delta",
                    "index": i,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": tc.arguments,
                    }
                });
                if !emit_event(&sse_tx, "content_block_delta", &delta).await {
                    telemetry.abort();
                    ctx.executor.cancel(&ctx.message_id);
                    return;
                }
            }
            let stop = json!({
                "type": "content_block_stop",
                "index": i,
            });
            if !emit_event(&sse_tx, "content_block_stop", &stop).await {
                telemetry.abort();
                ctx.executor.cancel(&ctx.message_id);
                return;
            }
        }

        if td.finished || matched_stop_seq.is_some() {
            break;
        }
    }

    if timed_out {
        let timeout_err = StreamTermination::Error {
            code: "request_timeout",
            err_type: "timeout_error",
            message: "request exceeded configured SM75_REQUEST_TIMEOUT_SECS timeout".to_string(),
        };
        ctx.executor.cancel(&ctx.message_id);
        emit_anthropic_error(&sse_tx, &timeout_err).await;
        telemetry.abort();
        return;
    }

    let term = outcome.finalize();
    let finish_reason = match term {
        StreamTermination::Finished { finish_reason } => finish_reason,
        abnormal => {
            ctx.executor.cancel(&ctx.message_id);
            emit_anthropic_error(&sse_tx, &abnormal).await;
            telemetry.abort();
            return;
        }
    };

    if !send_anthropic_start_if_needed(
        &sse_tx,
        &mut sent_message_start,
        &ctx.message_id,
        &ctx.model_name,
        prompt_tokens,
        cached_tokens,
    )
    .await
    {
        telemetry.abort();
        ctx.executor.cancel(&ctx.message_id);
        return;
    }
    if !close_anthropic_open_block(&sse_tx, &mut open_block, &ctx.thinking_sig_key).await {
        telemetry.abort();
        ctx.executor.cancel(&ctx.message_id);
        return;
    }

    let stop_reason = if matched_stop_seq.is_some() {
        "stop_sequence"
    } else {
        map_anthropic_stop_reason(emitted_tool_calls, &finish_reason)
    };
    let effective_cached = cached_tokens.min(prompt_tokens);
    let uncached_input = prompt_tokens.saturating_sub(effective_cached);
    let mut final_usage = json!({
        "input_tokens": uncached_input,
        "output_tokens": completion_tokens,
    });
    if effective_cached > 0 {
        if let Some(obj) = final_usage.as_object_mut() {
            obj.insert(
                "cache_read_input_tokens".to_string(),
                json!(effective_cached),
            );
        }
    }
    let msg_delta = json!({
        "type": "message_delta",
        "delta": {
            "stop_reason": stop_reason,
            "stop_sequence": matched_stop_seq,
        },
        "usage": final_usage,
    });
    if !emit_event(&sse_tx, "message_delta", &msg_delta).await {
        telemetry.abort();
        ctx.executor.cancel(&ctx.message_id);
        return;
    }
    let _ = emit_event(&sse_tx, "message_stop", &json!({ "type": "message_stop" })).await;
    telemetry.finish();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::EchoMockExecutor;
    use crate::openai_stream::SSE_CHANNEL_CAPACITY;
    use sm75_core::{EngineHandle, Sm75Config};
    use std::time::Instant;

    async fn drain_events(
        mut rx: mpsc::Receiver<std::result::Result<Event, Infallible>>,
    ) -> String {
        let mut out = String::new();
        while let Some(Ok(ev)) = rx.recv().await {
            out.push_str(&format!("{ev:?}\n"));
        }
        out
    }

    fn make_ctx(tok: &Arc<Sm75Tokenizer>, prompt_opened_think: bool) -> AnthropicSseStreamCtx {
        let cfg = Sm75Config::default();
        let exec = Arc::new(EchoMockExecutor::new(cfg, Arc::clone(tok)));
        AnthropicSseStreamCtx {
            message_id: "msg_test".to_string(),
            call_prefix: "toolu_test".to_string(),
            model_name: "Qwen4".to_string(),
            prompt_tokens_est: 12,
            enable_thinking: prompt_opened_think,
            prompt_opened_think,
            initial_muse_content: false,
            stop_sequences: Vec::new(),
            tools: Vec::new(),
            has_tools: false,
            parser_kind: ParserKind::Qwen4,
            toolcall_options: ToolCallParserOptions::default(),
            thinking_sig_key: [0x42u8; 32],
            ping_interval: DEFAULT_ANTHROPIC_PING_INTERVAL,
            tokenizer: Arc::clone(tok),
            executor: exec,
            deadline: None,
        }
    }

    #[test]
    fn map_anthropic_stop_reason_maps_standard_reasons() {
        assert_eq!(map_anthropic_stop_reason(true, "stop"), "tool_use");
        assert_eq!(map_anthropic_stop_reason(true, "length"), "max_tokens");
        assert_eq!(map_anthropic_stop_reason(true, "max_tokens"), "max_tokens");
        assert_eq!(map_anthropic_stop_reason(false, "length"), "max_tokens");
        assert_eq!(map_anthropic_stop_reason(false, "stop_sequence"), "stop_sequence");
        assert_eq!(map_anthropic_stop_reason(false, "tool_calls"), "tool_use");
        assert_eq!(map_anthropic_stop_reason(false, "stop"), "end_turn");
    }

    #[tokio::test]
    async fn anthropic_sse_emits_full_thinking_text_tool_use_lifecycle() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let mut ctx = make_ctx(&tok, true);
        ctx.tools = vec![ToolDefinition::function(
            "read_file",
            "Read a file",
            json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }),
        )];
        ctx.has_tools = true;
        let telemetry =
            RequestTelemetryObserver::with_submitted_at(ctx.executor.metrics(), Instant::now(), 12);
        let (tx, rx) = mpsc::unbounded_channel();
        let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);

        let payload = concat!(
            "plan step</think>",
            "Calling tool.",
            "<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}\n</tool_call>"
        );
        tx.send(TokenDelta {
            seq_id: 1,
            request_id: "msg_test".to_string(),
            token_ids: tok.encode(payload, true),
            finished: true,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: 12,
            completion_tokens: 40,
            cached_tokens: 4,
            token_logprobs: Vec::new(),
        })
        .unwrap();
        drop(tx);

        drive_anthropic_messages_sse(ctx, rx, sse_tx, telemetry).await;
        let dumped = drain_events(sse_rx).await;
        for needle in [
            "message_start",
            "content_block_start",
            "thinking_delta",
            "signature_delta",
            "text_delta",
            "input_json_delta",
            "content_block_stop",
            "message_delta",
            "tool_use",
            "message_stop",
        ] {
            assert!(dumped.contains(needle), "missing {needle}: {dumped}");
        }
        // Verify uncached input_tokens = 12 - 4 = 8 and cache_read_input_tokens = 4 (no double count).
        assert!(dumped.contains(r#"\"input_tokens\":8"#), "expected uncached input_tokens=8: {dumped}");
        assert!(dumped.contains(r#"\"cache_read_input_tokens\":4"#), "expected cache_read=4: {dumped}");
        assert!(!dumped.contains("end_turn"));
    }

    #[tokio::test]
    async fn anthropic_sse_premature_eof_error_and_abort_never_fabricate_end_turn() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());

        // 1. Premature EOF after partial token chunk
        {
            let ctx = make_ctx(&tok, false);
            let metrics = ctx.executor.metrics();
            let telemetry =
                RequestTelemetryObserver::with_submitted_at(metrics.clone(), Instant::now(), 4);
            let (tx, rx) = mpsc::unbounded_channel();
            let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
            tx.send(TokenDelta {
                seq_id: 1,
                request_id: "msg_test".to_string(),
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

            drive_anthropic_messages_sse(ctx, rx, sse_tx, telemetry).await;
            let dumped = drain_events(sse_rx).await;
            assert!(dumped.contains("partial"));
            assert!(dumped.contains("stream_premature_eof"));
            assert!(!dumped.contains("end_turn"));
            assert!(!dumped.contains("message_stop"));
            let prom = metrics.render_prometheus("Qwen4");
            assert!(prom.contains("vllm:e2e_request_latency_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 0"));
        }

        // 2. Explicit engine error and explicit abort
        for (reason, expected_code) in [
            ("error: oom", "engine_error"),
            ("cancelled", "request_cancelled"),
        ] {
            let ctx = make_ctx(&tok, false);
            let telemetry = RequestTelemetryObserver::with_submitted_at(
                ctx.executor.metrics(),
                Instant::now(),
                4,
            );
            let (tx, rx) = mpsc::unbounded_channel();
            let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
            tx.send(TokenDelta {
                seq_id: 1,
                request_id: "msg_test".to_string(),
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

            drive_anthropic_messages_sse(ctx, rx, sse_tx, telemetry).await;
            let dumped = drain_events(sse_rx).await;
            assert!(dumped.contains(expected_code), "missing {expected_code}: {dumped}");
            assert!(!dumped.contains("end_turn"));
            assert!(!dumped.contains("message_stop"));
        }

        // 3. Empty channel drop
        {
            let ctx = make_ctx(&tok, false);
            let telemetry = RequestTelemetryObserver::with_submitted_at(
                ctx.executor.metrics(),
                Instant::now(),
                4,
            );
            let (tx, rx) = mpsc::unbounded_channel();
            let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
            drop(tx);

            drive_anthropic_messages_sse(ctx, rx, sse_tx, telemetry).await;
            let dumped = drain_events(sse_rx).await;
            assert!(dumped.contains("stream_premature_eof"));
            assert!(!dumped.contains("end_turn"));
            assert!(!dumped.contains("message_stop"));
        }
    }

    #[tokio::test]
    async fn anthropic_sse_without_tools_preserves_literal_tool_call_text() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let ctx = make_ctx(&tok, false);
        assert!(ctx.tools.is_empty());
        let telemetry =
            RequestTelemetryObserver::with_submitted_at(ctx.executor.metrics(), Instant::now(), 4);
        let (tx, rx) = mpsc::unbounded_channel();
        let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);

        let payload = "<tool_call>\n<function=read_file>\n</function>\n</tool_call>";
        tx.send(TokenDelta {
            seq_id: 1,
            request_id: "msg_test".to_string(),
            token_ids: tok.encode(payload, true),
            finished: true,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: 4,
            completion_tokens: 16,
            cached_tokens: 0,
            token_logprobs: Vec::new(),
        })
        .unwrap();
        drop(tx);

        drive_anthropic_messages_sse(ctx, rx, sse_tx, telemetry).await;
        let dumped = drain_events(sse_rx).await;
        assert!(dumped.contains("text_delta"), "expected text_delta: {dumped}");
        assert!(dumped.contains("end_turn"), "expected end_turn: {dumped}");
        assert!(!dumped.contains("input_json_delta"), "unexpected tool delta: {dumped}");
        assert!(!dumped.contains("\"tool_use\""), "unexpected tool_use: {dumped}");
    }

    #[tokio::test]
    async fn anthropic_sse_cancels_immediately_on_mid_prefill_disconnect() {
        use crate::executor::ExecutionRequest;
        use sm75_core::{EngineMetrics, KvPoolStats};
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
                req: ExecutionRequest,
            ) -> sm75_core::Result<mpsc::UnboundedReceiver<TokenDelta>> {
                self.inner.submit(req)
            }
            fn cancel(&self, request_id: &str) {
                self.cancelled.lock().unwrap().push(request_id.to_string());
            }
        }

        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let cancelled = Arc::new(Mutex::new(Vec::new()));
        let exec = Arc::new(CancelSpyExecutor {
            inner: EchoMockExecutor::new(Sm75Config::default(), Arc::clone(&tok)),
            cancelled: Arc::clone(&cancelled),
        });
        let telemetry =
            RequestTelemetryObserver::with_submitted_at(exec.metrics(), Instant::now(), 1024);
        let ctx = AnthropicSseStreamCtx {
            message_id: "msg_hangup".to_string(),
            call_prefix: "toolu_hangup".to_string(),
            model_name: "Qwen4".to_string(),
            prompt_tokens_est: 1024,
            enable_thinking: false,
            prompt_opened_think: false,
            initial_muse_content: false,
            stop_sequences: Vec::new(),
            tools: Vec::new(),
            has_tools: false,
            parser_kind: ParserKind::Qwen4,
            toolcall_options: ToolCallParserOptions::default(),
            thinking_sig_key: [0x42u8; 32],
            ping_interval: DEFAULT_ANTHROPIC_PING_INTERVAL,
            tokenizer: Arc::clone(&tok),
            executor: exec,
            deadline: None,
        };
        let (_tx, rx) = mpsc::unbounded_channel();
        let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
        let handle = tokio::spawn(drive_anthropic_messages_sse(ctx, rx, sse_tx, telemetry));
        tokio::task::yield_now().await;
        drop(sse_rx);
        tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("anthropic SSE driver must exit immediately on disconnect")
            .unwrap();
        assert_eq!(*cancelled.lock().unwrap(), vec!["msg_hangup".to_string()]);
    }

    #[tokio::test]
    async fn anthropic_sse_streams_muse_glimmer_thinking_text_and_tool_use() {
        let tok = Arc::new(Sm75Tokenizer::fallback_muse());
        let cfg = Sm75Config {
            arch: sm75_core::ModelArch::MuseGlimmer15_30B,
            ..Default::default()
        };
        let exec = Arc::new(EchoMockExecutor::new(cfg, Arc::clone(&tok)));
        let telemetry =
            RequestTelemetryObserver::with_submitted_at(exec.metrics(), Instant::now(), 10);
        let ctx = AnthropicSseStreamCtx {
            message_id: "msg_muse".to_string(),
            call_prefix: "toolu_muse".to_string(),
            model_name: "Muse-Glimmer-1.5-30B".to_string(),
            prompt_tokens_est: 10,
            enable_thinking: true,
            prompt_opened_think: false,
            initial_muse_content: false,
            stop_sequences: Vec::new(),
            tools: vec![ToolDefinition::function(
                "read_file",
                "Read a file",
                json!({
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }),
            )],
            has_tools: true,
            parser_kind: ParserKind::MuseGlimmer,
            toolcall_options: ToolCallParserOptions::default(),
            thinking_sig_key: [0x42u8; 32],
            ping_interval: DEFAULT_ANTHROPIC_PING_INTERVAL,
            tokenizer: Arc::clone(&tok),
            executor: exec,
            deadline: None,
        };
        let payload = concat!(
            " to=self<|message|>Need file contents.<|eom|>",
            "<|start|>assistant to=commentary<|message|>Reading now.<|eom|>",
            "<|start|>assistant to=read_file<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"read_file\">\n",
            "<atem:parameter name=\"path\">Cargo.toml</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|end_of_text|>"
        );
        let (tx, rx) = mpsc::unbounded_channel();
        let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
        tx.send(TokenDelta {
            seq_id: 1,
            request_id: "msg_muse".to_string(),
            token_ids: tok.encode(payload, true),
            finished: true,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: 10,
            completion_tokens: 32,
            cached_tokens: 0,
            token_logprobs: Vec::new(),
        })
        .unwrap();
        drop(tx);

        drive_anthropic_messages_sse(ctx, rx, sse_tx, telemetry).await;
        let dumped = drain_events(sse_rx).await;
        for needle in [
            "message_start",
            "thinking_delta",
            "Need file contents.",
            "text_delta",
            "Reading now.",
            "tool_use",
            "read_file",
            "input_json_delta",
            "Cargo.toml",
            "message_delta",
            "message_stop",
        ] {
            assert!(dumped.contains(needle), "missing {needle}: {dumped}");
        }
        assert!(!dumped.contains("<|end_of_text|>"), "leaked <|end_of_text|>: {dumped}");
        assert!(!dumped.contains("<|message|>"), "leaked <|message|>: {dumped}");
    }

    #[tokio::test]
    async fn anthropic_sse_emits_immediate_start_ping_verified_signature_and_stop_holdback() {
        use crate::anthropic::verify_thinking_signature;

        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let key = [0x7Bu8; 32];
        let mut ctx = make_ctx(&tok, true);
        ctx.thinking_sig_key = key;
        ctx.ping_interval = Duration::from_millis(25);
        ctx.stop_sequences = vec!["\nHuman:".to_string()];
        ctx.tools = vec![ToolDefinition::function(
            "read_file",
            "Read a file",
            json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        )];
        ctx.has_tools = true;
        let telemetry =
            RequestTelemetryObserver::with_submitted_at(ctx.executor.metrics(), Instant::now(), 20);
        let (tx, rx) = mpsc::unbounded_channel();
        let (sse_tx, mut sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);

        let driver = tokio::spawn(drive_anthropic_messages_sse(ctx, rx, sse_tx, telemetry));

        // Wait for at least one ping during prefill stall.
        let ping_ev = tokio::time::timeout(Duration::from_secs(2), sse_rx.recv())
            .await
            .expect("expected ping event during prefill stall")
            .unwrap()
            .unwrap();
        assert!(format!("{ping_ev:?}").contains("ping"));

        // Send thinking + split stop sequence + trailing tool call on stop frame.
        tx.send(TokenDelta {
            seq_id: 1,
            request_id: "msg_test".to_string(),
            token_ids: tok.encode("Think carefully.</think>Answer\n", true),
            finished: false,
            finish_reason: None,
            prompt_tokens: 20,
            completion_tokens: 15,
            cached_tokens: 6,
            token_logprobs: Vec::new(),
        })
        .unwrap();
        tx.send(TokenDelta {
            seq_id: 1,
            request_id: "msg_test".to_string(),
            token_ids: tok.encode("Human", true),
            finished: false,
            finish_reason: None,
            prompt_tokens: 20,
            completion_tokens: 20,
            cached_tokens: 6,
            token_logprobs: Vec::new(),
        })
        .unwrap();
        tx.send(TokenDelta {
            seq_id: 1,
            request_id: "msg_test".to_string(),
            token_ids: tok.encode(
                ": stop now<tool_call>\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n</function>\n</tool_call>",
                true,
            ),
            finished: true,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: 20,
            completion_tokens: 40,
            cached_tokens: 6,
            token_logprobs: Vec::new(),
        })
        .unwrap();
        drop(tx);

        driver.await.unwrap();
        let dumped = drain_events(sse_rx).await;
        assert!(dumped.contains("message_start"));
        assert!(dumped.contains(r#"\"input_tokens\":14"#), "expected 20-6=14: {dumped}");
        assert!(dumped.contains(r#"\"cache_read_input_tokens\":6"#), "expected cache=6: {dumped}");
        assert!(dumped.contains(r#"\"signature\":\"\""#), "expected empty signature on start: {dumped}");
        let expected_sig = sign_thinking_block(&key, "Think carefully.");
        assert!(verify_thinking_signature(&key, "Think carefully.", &expected_sig));
        assert!(dumped.contains(&expected_sig), "missing computed signature_delta: {dumped}");
        let text_delta_lines: Vec<&str> = dumped
            .lines()
            .filter(|line| line.contains("text_delta"))
            .collect();
        assert!(
            !text_delta_lines.is_empty(),
            "expected at least one text_delta event: {dumped}"
        );
        assert!(
            text_delta_lines.iter().all(|line| !line.contains("Human")),
            "stop sequence prefix leaked into text_delta: {dumped}"
        );
        assert!(!dumped.contains("input_json_delta"), "trailing tool_call after stop leaked: {dumped}");
        assert!(dumped.contains("stop_sequence"), "expected stop_sequence stop_reason: {dumped}");
    }
}
