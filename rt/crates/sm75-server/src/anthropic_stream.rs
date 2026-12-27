//! Anthropic `/v1/messages` SSE event streaming driver.
//!
//! Emits standard Anthropic streaming events (`message_start`, `content_block_start`,
//! `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`) via
//! `openai_stream::sse_named_json_event`, and strictly preserves honest error reporting:
//! premature EOF, engine error, or abort ALWAYS emits `event: error` and NEVER fabricates
//! `end_turn` or `message_stop`.

use crate::executor::RequestExecutor;
use crate::openai_stream::{
    send_sse_event, sse_named_json_event, wait_for_deadline, StreamOutcomeTracker,
    StreamTermination,
};
use crate::routes::{is_stripped_control_token, merge_parsed_delta, RequestTelemetryObserver};
use axum::response::sse::Event;
use serde::Serialize;
use serde_json::json;
use sm75_core::TokenDelta;
use sm75_tokenizer::{ParserKind, Sm75Tokenizer, StreamOutputParser, ToolDefinition};
use std::convert::Infallible;
use std::sync::Arc;
use tokio::sync::mpsc;

/// Map a normal engine completion reason to the Anthropic Messages `stop_reason` enum.
///
/// Must ONLY be called after `StreamOutcomeTracker::finalize()` returns
/// `StreamTermination::Finished`.
pub fn map_anthropic_stop_reason(has_tool_use: bool, raw_reason: &str) -> &'static str {
    if has_tool_use {
        return "tool_use";
    }
    match raw_reason.trim().to_ascii_lowercase().as_str() {
        "length" | "max_tokens" => "max_tokens",
        "stop_sequence" => "stop_sequence",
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
    in_tokens: u32,
    cached: u32,
) -> bool {
    if *sent {
        return true;
    }
    *sent = true;
    let mut usage = json!({
        "input_tokens": in_tokens,
        "output_tokens": 0,
    });
    if cached > 0 {
        if let Some(obj) = usage.as_object_mut() {
            obj.insert("cache_read_input_tokens".to_string(), json!(cached));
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
) -> bool {
    let Some(blk) = open.take() else {
        return true;
    };
    let payload = json!({
        "type": "content_block_stop",
        "index": blk.index(),
    });
    emit_event(sse_tx, "content_block_stop", &payload).await
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenBlock {
    Thinking(usize),
    Text(usize),
}

impl OpenBlock {
    fn index(self) -> usize {
        match self {
            Self::Thinking(i) | Self::Text(i) => i,
        }
    }
}

/// Parameters required to drive an Anthropic `/v1/messages` SSE stream.
pub(crate) struct AnthropicSseStreamCtx {
    pub message_id: String,
    pub call_prefix: String,
    pub model_name: String,
    pub prompt_tokens_est: u32,
    pub prompt_opened_think: bool,
    pub initial_muse_content: bool,
    pub stop_sequences: Vec<String>,
    pub tools: Vec<ToolDefinition>,
    pub has_tools: bool,
    pub parser_kind: ParserKind,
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
    let mut parser = StreamOutputParser::new(ctx.parser_kind, ctx.tools)
        .with_tool_parsing(ctx.has_tools)
        .with_initial_thinking(ctx.prompt_opened_think)
        .with_call_id_prefix(ctx.call_prefix);
    if ctx.initial_muse_content {
        parser = parser.with_initial_muse_content(true);
    }

    let mut sent_message_start = false;
    let mut open_block: Option<OpenBlock> = None;
    let mut next_block_index = 0usize;
    let mut prompt_tokens = ctx.prompt_tokens_est;
    let mut completion_tokens = 0u32;
    let mut cached_tokens = 0u32;
    let mut acc_text = String::new();
    let mut matched_stop_seq: Option<String> = None;
    let mut outcome = StreamOutcomeTracker::new();
    let mut timed_out = false;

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

        let mut text_chunk = String::new();
        for &tid in &td.token_ids {
            if !is_stripped_control_token(sp, tid) {
                text_chunk.push_str(&inc.push_token(tid));
            }
        }

        let mut parsed = parser.feed(&text_chunk);
        if td.finished {
            outcome.record_finished(td.finish_reason.clone());
            // Never flush buffered content or synthesize end_turn after an abnormal termination.
            if !matches!(outcome.finalize(), StreamTermination::Finished { .. }) {
                break;
            }
            let tail_str = inc.finish();
            if !tail_str.is_empty() {
                merge_parsed_delta(&mut parsed, parser.feed(&tail_str));
            }
            merge_parsed_delta(&mut parsed, parser.finish());
        }

        if !ctx.stop_sequences.is_empty() {
            if let Some(text) = parsed.content.as_mut() {
                let prev_len = acc_text.len();
                acc_text.push_str(text);
                if let Some((cut, seq)) = find_stop_cut_with_match(&acc_text, &ctx.stop_sequences) {
                    let keep = cut.saturating_sub(prev_len);
                    text.truncate(keep);
                    matched_stop_seq = Some(seq);
                    outcome.record_stop_string();
                    ctx.executor.cancel(&ctx.message_id);
                }
            }
        }

        let has_thinking = parsed
            .reasoning_content
            .as_deref()
            .is_some_and(|s| !s.is_empty());
        let has_text = parsed.content.as_deref().is_some_and(|s| !s.is_empty());
        let has_tools = !parsed.tool_calls.is_empty();

        if has_thinking || has_text || has_tools {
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
        }

        if let Some(thinking) = parsed.reasoning_content.filter(|s| !s.is_empty()) {
            let idx = match open_block {
                Some(OpenBlock::Thinking(i)) => i,
                _ => {
                    if !close_anthropic_open_block(&sse_tx, &mut open_block).await {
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
                        }
                    });
                    if !emit_event(&sse_tx, "content_block_start", &start).await {
                        telemetry.abort();
                        ctx.executor.cancel(&ctx.message_id);
                        return;
                    }
                    open_block = Some(OpenBlock::Thinking(i));
                    i
                }
            };
            let delta = json!({
                "type": "content_block_delta",
                "index": idx,
                "delta": {
                    "type": "thinking_delta",
                    "thinking": thinking,
                }
            });
            if !emit_event(&sse_tx, "content_block_delta", &delta).await {
                telemetry.abort();
                ctx.executor.cancel(&ctx.message_id);
                return;
            }
        }

        if let Some(text) = parsed.content.filter(|s| !s.is_empty()) {
            let idx = match open_block {
                Some(OpenBlock::Text(i)) => i,
                _ => {
                    if !close_anthropic_open_block(&sse_tx, &mut open_block).await {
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
                    open_block = Some(OpenBlock::Text(i));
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
            if !close_anthropic_open_block(&sse_tx, &mut open_block).await {
                telemetry.abort();
                ctx.executor.cancel(&ctx.message_id);
                return;
            }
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
    if !close_anthropic_open_block(&sse_tx, &mut open_block).await {
        telemetry.abort();
        ctx.executor.cancel(&ctx.message_id);
        return;
    }

    let stop_reason = if matched_stop_seq.is_some() {
        "stop_sequence"
    } else {
        map_anthropic_stop_reason(parser.has_tool_calls(), &finish_reason)
    };
    let msg_delta = json!({
        "type": "message_delta",
        "delta": {
            "stop_reason": stop_reason,
            "stop_sequence": matched_stop_seq,
        },
        "usage": {
            "output_tokens": completion_tokens,
        }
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
            prompt_opened_think,
            initial_muse_content: false,
            stop_sequences: Vec::new(),
            tools: Vec::new(),
            has_tools: false,
            parser_kind: ParserKind::Qwen4,
            tokenizer: Arc::clone(tok),
            executor: exec,
            deadline: None,
        }
    }

    #[test]
    fn map_anthropic_stop_reason_maps_standard_reasons() {
        assert_eq!(map_anthropic_stop_reason(true, "stop"), "tool_use");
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
            "text_delta",
            "input_json_delta",
            "content_block_stop",
            "message_delta",
            "tool_use",
            "message_stop",
        ] {
            assert!(dumped.contains(needle), "missing {needle}: {dumped}");
        }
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
            prompt_opened_think: false,
            initial_muse_content: false,
            stop_sequences: Vec::new(),
            tools: Vec::new(),
            has_tools: false,
            parser_kind: ParserKind::Qwen4,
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
}
