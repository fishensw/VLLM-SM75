//! OpenAI `/v1/responses` SSE event streaming state machine.
//!
//! Emits the full Responses API SSE lifecycle (`response.created`, `response.in_progress`,
//! `response.output_item.added`, `response.reasoning_summary_part.added`,
//! `response.reasoning_summary_text.delta`, `response.reasoning_summary_text.done`,
//! `response.reasoning_summary_part.done`, `response.content_part.added`,
//! `response.output_text.delta`, `response.output_text.done`,
//! `response.function_call_arguments.delta`, `response.function_call_arguments.done`,
//! `response.output_item.done`, `response.completed`)
//! with monotonically increasing `sequence_number`.
//!
//! Strictly follows W1-H2 honest EOF/abort semantics: premature EOF, engine errors, or
//! cancellations ALWAYS emit `event: response.failed` with an explicit `error` object and
//! NEVER fabricate `response.completed` or persist a fake completed response.

use crate::executor::RequestExecutor;
use crate::openai_stream::{
    send_sse_event, sse_named_json_event, wait_for_deadline, StreamOutcomeTracker,
    StreamTermination,
};
use crate::responses::{build_responses_usage, build_stored_assistant_message, ResponsesMetadataSnapshot};
use crate::responses_store::ResponsesStore;
use crate::routes::{is_stripped_control_token, merge_parsed_delta, RequestTelemetryObserver};
use axum::response::sse::Event;
use serde::Serialize;
use serde_json::{json, Value};
use sm75_core::TokenDelta;
use sm75_tokenizer::parser::ToolCallParserOptions;
use sm75_tokenizer::{ChatMessage, ChatToolCall, ParserKind, Sm75Tokenizer, StreamOutputParser, ToolDefinition};
use std::convert::Infallible;
use std::sync::Arc;
use tokio::sync::mpsc;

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

struct SeqEmitter {
    sse_tx: mpsc::Sender<std::result::Result<Event, Infallible>>,
    next_seq: u64,
}

impl SeqEmitter {
    fn new(sse_tx: mpsc::Sender<std::result::Result<Event, Infallible>>) -> Self {
        Self {
            sse_tx,
            next_seq: 0,
        }
    }

    async fn emit(&mut self, event_name: &str, mut body: Value) -> bool {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        if let Some(obj) = body.as_object_mut() {
            obj.insert("type".to_string(), json!(event_name));
            obj.insert("sequence_number".to_string(), json!(seq));
        }
        emit_event(&self.sse_tx, event_name, &body).await
    }
}

/// Parameters required to drive an OpenAI `/v1/responses` SSE stream.
pub(crate) struct ResponsesSseStreamCtx {
    pub response_id: String,
    pub item_prefix: String,
    pub call_prefix: String,
    pub meta: ResponsesMetadataSnapshot,
    pub store_enabled: bool,
    pub history_turns: Vec<ChatMessage>,
    pub prompt_tokens_est: u32,
    pub enable_thinking: bool,
    pub prompt_opened_think: bool,
    pub initial_muse_content: bool,
    pub tools: Vec<ToolDefinition>,
    pub parser_kind: ParserKind,
    pub toolcall_options: ToolCallParserOptions,
    pub tokenizer: Arc<Sm75Tokenizer>,
    pub executor: Arc<dyn RequestExecutor>,
    pub responses_store: Arc<ResponsesStore>,
    pub deadline: Option<tokio::time::Instant>,
}

struct OpenMessageItem {
    item_id: String,
    output_index: usize,
    text: String,
}

struct OpenReasoningItem {
    item_id: String,
    output_index: usize,
    text: String,
}

async fn close_open_message(
    emitter: &mut SeqEmitter,
    open: &mut Option<OpenMessageItem>,
    completed_output: &mut Vec<Value>,
) -> bool {
    let Some(msg) = open.take() else {
        return true;
    };
    let part = json!({
        "type": "output_text",
        "text": msg.text,
        "annotations": [],
    });
    if !emitter
        .emit(
            "response.output_text.done",
            json!({
                "item_id": msg.item_id,
                "output_index": msg.output_index,
                "content_index": 0,
                "text": msg.text,
            }),
        )
        .await
    {
        return false;
    }
    if !emitter
        .emit(
            "response.content_part.done",
            json!({
                "item_id": msg.item_id,
                "output_index": msg.output_index,
                "content_index": 0,
                "part": part.clone(),
            }),
        )
        .await
    {
        return false;
    }
    let done_item = json!({
        "id": msg.item_id,
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [part],
    });
    if !emitter
        .emit(
            "response.output_item.done",
            json!({
                "output_index": msg.output_index,
                "item": done_item.clone(),
            }),
        )
        .await
    {
        return false;
    }
    completed_output.push(done_item);
    true
}

async fn close_open_reasoning(
    emitter: &mut SeqEmitter,
    open: &mut Option<OpenReasoningItem>,
    completed_output: &mut Vec<Value>,
) -> bool {
    let Some(rs) = open.take() else {
        return true;
    };
    let summary_part = json!({
        "type": "summary_text",
        "text": rs.text,
    });
    if !emitter
        .emit(
            "response.reasoning_summary_text.done",
            json!({
                "item_id": rs.item_id,
                "output_index": rs.output_index,
                "summary_index": 0,
                "text": rs.text,
            }),
        )
        .await
    {
        return false;
    }
    if !emitter
        .emit(
            "response.reasoning_summary_part.done",
            json!({
                "item_id": rs.item_id,
                "output_index": rs.output_index,
                "summary_index": 0,
                "part": summary_part.clone(),
            }),
        )
        .await
    {
        return false;
    }
    let done_item = json!({
        "id": rs.item_id,
        "type": "reasoning",
        "summary": [summary_part],
    });
    if !emitter
        .emit(
            "response.output_item.done",
            json!({
                "output_index": rs.output_index,
                "item": done_item.clone(),
            }),
        )
        .await
    {
        return false;
    }
    completed_output.push(done_item);
    true
}

async fn emit_failed_response(
    emitter: &mut SeqEmitter,
    meta: &ResponsesMetadataSnapshot,
    completed_output: Vec<Value>,
    outcome: &StreamTermination,
) {
    let (code, message) = match outcome {
        StreamTermination::Error { code, message, .. } => (*code, message.clone()),
        StreamTermination::Cancelled { message } => ("request_cancelled", message.clone()),
        StreamTermination::Finished { .. } => return,
    };
    let error_obj = json!({
        "code": code,
        "message": message,
    });
    let failed_resp = meta.build_response_json(
        "failed",
        completed_output,
        Value::Null,
        Some(error_obj),
        Value::Null,
    );
    let _ = emitter
        .emit(
            "response.failed",
            json!({
                "response": failed_resp,
            }),
        )
        .await;
}

/// Drive token deltas into an OpenAI `/v1/responses` SSE stream without fabricating
/// `response.completed` on premature EOF, engine error, or abort.
pub(crate) async fn drive_responses_sse(
    ctx: ResponsesSseStreamCtx,
    mut token_rx: mpsc::UnboundedReceiver<TokenDelta>,
    sse_tx: mpsc::Sender<std::result::Result<Event, Infallible>>,
    mut telemetry: RequestTelemetryObserver,
) {
    let sp = ctx.tokenizer.special_tokens();
    let mut inc = ctx.tokenizer.streaming_decoder(false);
    let mut parser = StreamOutputParser::new_with_options(
        ctx.parser_kind,
        ctx.tools.clone(),
        ctx.toolcall_options,
    )
    .with_special_tokens(sp)
    .with_thinking_parsing(ctx.enable_thinking || ctx.prompt_opened_think)
    .with_tool_parsing(!ctx.tools.is_empty())
    .with_initial_thinking(ctx.prompt_opened_think)
    .with_call_id_prefix(ctx.call_prefix.clone());
    if ctx.initial_muse_content {
        parser = parser.with_initial_muse_content(true);
    }

    let mut emitter = SeqEmitter::new(sse_tx);
    let initial_resp = ctx
        .meta
        .build_response_json("in_progress", Vec::new(), Value::Null, None, Value::Null);
    if !emitter
        .emit("response.created", json!({ "response": initial_resp.clone() }))
        .await
    {
        telemetry.abort();
        ctx.executor.cancel(&ctx.response_id);
        return;
    }
    if !emitter
        .emit("response.in_progress", json!({ "response": initial_resp }))
        .await
    {
        telemetry.abort();
        ctx.executor.cancel(&ctx.response_id);
        return;
    }

    let mut open_reasoning: Option<OpenReasoningItem> = None;
    let mut open_message: Option<OpenMessageItem> = None;
    let mut completed_output: Vec<Value> = Vec::new();
    let mut next_output_index = 0usize;
    let mut next_item_seq = 0usize;
    let mut acc_reasoning = String::new();
    let mut acc_text = String::new();
    let mut recorded_tool_calls: Vec<ChatToolCall> = Vec::new();
    let mut prompt_tokens = ctx.prompt_tokens_est;
    let mut completion_tokens = 0u32;
    let mut cached_tokens = 0u32;
    let mut outcome = StreamOutcomeTracker::new();
    let mut timed_out = false;

    loop {
        let maybe_td = tokio::select! {
            biased;
            _ = emitter.sse_tx.closed() => {
                telemetry.abort();
                ctx.executor.cancel(&ctx.response_id);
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

        let mut parsed = sm75_tokenizer::ParsedDelta::default();
        for &tid in &td.token_ids {
            if !is_stripped_control_token(sp, tid) {
                let piece = inc.push_token(tid);
                merge_parsed_delta(&mut parsed, parser.push_token(tid, &piece));
            }
        }

        if td.finished {
            outcome.record_finished(td.finish_reason.clone());
            // Never flush buffered content or synthesize response.completed after abnormal termination.
            if !matches!(outcome.finalize(), StreamTermination::Finished { .. }) {
                break;
            }
            let tail_str = inc.finish();
            if !tail_str.is_empty() {
                merge_parsed_delta(&mut parsed, parser.push_text(&tail_str));
            }
            merge_parsed_delta(&mut parsed, parser.finish());
        }

        if let Some(reasoning) = parsed.reasoning_content.filter(|s| !s.is_empty()) {
            if open_reasoning.is_none() {
                if !close_open_message(&mut emitter, &mut open_message, &mut completed_output).await
                {
                    telemetry.abort();
                    ctx.executor.cancel(&ctx.response_id);
                    return;
                }
                let out_idx = next_output_index;
                next_output_index += 1;
                let item_id = format!("rs_{}_{}", ctx.item_prefix, next_item_seq);
                next_item_seq += 1;
                let start_item = json!({
                    "id": item_id,
                    "type": "reasoning",
                    "summary": [],
                });
                if !emitter
                    .emit(
                        "response.output_item.added",
                        json!({
                            "output_index": out_idx,
                            "item": start_item,
                        }),
                    )
                    .await
                {
                    telemetry.abort();
                    ctx.executor.cancel(&ctx.response_id);
                    return;
                }
                if !emitter
                    .emit(
                        "response.reasoning_summary_part.added",
                        json!({
                            "item_id": item_id,
                            "output_index": out_idx,
                            "summary_index": 0,
                            "part": {
                                "type": "summary_text",
                                "text": "",
                            },
                        }),
                    )
                    .await
                {
                    telemetry.abort();
                    ctx.executor.cancel(&ctx.response_id);
                    return;
                }
                open_reasoning = Some(OpenReasoningItem {
                    item_id,
                    output_index: out_idx,
                    text: String::new(),
                });
            }
            acc_reasoning.push_str(&reasoning);
            if let Some(rs) = open_reasoning.as_mut() {
                rs.text.push_str(&reasoning);
                if !emitter
                    .emit(
                        "response.reasoning_summary_text.delta",
                        json!({
                            "item_id": rs.item_id,
                            "output_index": rs.output_index,
                            "summary_index": 0,
                            "delta": reasoning,
                        }),
                    )
                    .await
                {
                    telemetry.abort();
                    ctx.executor.cancel(&ctx.response_id);
                    return;
                }
            }
        }

        if let Some(text) = parsed.content.filter(|s| !s.is_empty()) {
            if open_message.is_none() {
                if !close_open_reasoning(&mut emitter, &mut open_reasoning, &mut completed_output)
                    .await
                {
                    telemetry.abort();
                    ctx.executor.cancel(&ctx.response_id);
                    return;
                }
                let out_idx = next_output_index;
                next_output_index += 1;
                let item_id = format!("msg_{}_{}", ctx.item_prefix, next_item_seq);
                next_item_seq += 1;
                let start_item = json!({
                    "id": item_id,
                    "type": "message",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                });
                if !emitter
                    .emit(
                        "response.output_item.added",
                        json!({
                            "output_index": out_idx,
                            "item": start_item,
                        }),
                    )
                    .await
                {
                    telemetry.abort();
                    ctx.executor.cancel(&ctx.response_id);
                    return;
                }
                if !emitter
                    .emit(
                        "response.content_part.added",
                        json!({
                            "item_id": item_id,
                            "output_index": out_idx,
                            "content_index": 0,
                            "part": {
                                "type": "output_text",
                                "text": "",
                                "annotations": [],
                            },
                        }),
                    )
                    .await
                {
                    telemetry.abort();
                    ctx.executor.cancel(&ctx.response_id);
                    return;
                }
                open_message = Some(OpenMessageItem {
                    item_id,
                    output_index: out_idx,
                    text: String::new(),
                });
            }
            acc_text.push_str(&text);
            if let Some(msg) = open_message.as_mut() {
                msg.text.push_str(&text);
                if !emitter
                    .emit(
                        "response.output_text.delta",
                        json!({
                            "item_id": msg.item_id,
                            "output_index": msg.output_index,
                            "content_index": 0,
                            "delta": text,
                        }),
                    )
                    .await
                {
                    telemetry.abort();
                    ctx.executor.cancel(&ctx.response_id);
                    return;
                }
            }
        }

        for tc in parsed.tool_calls {
            if !close_open_reasoning(&mut emitter, &mut open_reasoning, &mut completed_output).await
            {
                telemetry.abort();
                ctx.executor.cancel(&ctx.response_id);
                return;
            }
            if !close_open_message(&mut emitter, &mut open_message, &mut completed_output).await {
                telemetry.abort();
                ctx.executor.cancel(&ctx.response_id);
                return;
            }
            let out_idx = next_output_index;
            next_output_index += 1;
            let fc_item_id = format!("fc_{}_{}", ctx.item_prefix, next_item_seq);
            next_item_seq += 1;
            let call_id = tc
                .id
                .unwrap_or_else(|| format!("{}_{}", ctx.call_prefix, tc.index));
            let tool_name = tc.name.unwrap_or_default();
            let args_str = tc.arguments;

            let start_item = json!({
                "id": fc_item_id,
                "type": "function_call",
                "status": "in_progress",
                "call_id": call_id,
                "name": tool_name,
                "arguments": "",
            });
            if !emitter
                .emit(
                    "response.output_item.added",
                    json!({
                        "output_index": out_idx,
                        "item": start_item,
                    }),
                )
                .await
            {
                telemetry.abort();
                ctx.executor.cancel(&ctx.response_id);
                return;
            }
            if !args_str.is_empty()
                && !emitter
                    .emit(
                        "response.function_call_arguments.delta",
                        json!({
                            "item_id": fc_item_id,
                            "output_index": out_idx,
                            "delta": args_str,
                        }),
                    )
                    .await
            {
                telemetry.abort();
                ctx.executor.cancel(&ctx.response_id);
                return;
            }
            if !emitter
                .emit(
                    "response.function_call_arguments.done",
                    json!({
                        "item_id": fc_item_id,
                        "output_index": out_idx,
                        "name": tool_name,
                        "arguments": args_str,
                    }),
                )
                .await
            {
                telemetry.abort();
                ctx.executor.cancel(&ctx.response_id);
                return;
            }
            let done_item = json!({
                "id": fc_item_id,
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": tool_name,
                "arguments": args_str,
            });
            if !emitter
                .emit(
                    "response.output_item.done",
                    json!({
                        "output_index": out_idx,
                        "item": done_item.clone(),
                    }),
                )
                .await
            {
                telemetry.abort();
                ctx.executor.cancel(&ctx.response_id);
                return;
            }
            completed_output.push(done_item);

            let parsed_args =
                serde_json::from_str::<Value>(&args_str).unwrap_or_else(|_| json!({}));
            recorded_tool_calls.push(ChatToolCall {
                id: Some(call_id),
                name: tool_name,
                arguments: parsed_args,
            });
        }

        if td.finished {
            break;
        }
    }

    if timed_out {
        let timeout_err = StreamTermination::Error {
            code: "request_timeout",
            err_type: "timeout_error",
            message: "request exceeded configured SM75_REQUEST_TIMEOUT_SECS timeout".to_string(),
        };
        ctx.executor.cancel(&ctx.response_id);
        emit_failed_response(&mut emitter, &ctx.meta, completed_output, &timeout_err).await;
        telemetry.abort();
        return;
    }

    let term = outcome.finalize();
    if !matches!(term, StreamTermination::Finished { .. }) {
        ctx.executor.cancel(&ctx.response_id);
        emit_failed_response(&mut emitter, &ctx.meta, completed_output, &term).await;
        telemetry.abort();
        return;
    }

    if !close_open_reasoning(&mut emitter, &mut open_reasoning, &mut completed_output).await {
        telemetry.abort();
        ctx.executor.cancel(&ctx.response_id);
        return;
    }
    if !close_open_message(&mut emitter, &mut open_message, &mut completed_output).await {
        telemetry.abort();
        ctx.executor.cancel(&ctx.response_id);
        return;
    }

    let usage = build_responses_usage(prompt_tokens, completion_tokens, cached_tokens);
    let completed_resp = ctx
        .meta
        .build_response_json("completed", completed_output, usage, None, Value::Null);

    if ctx.store_enabled {
        let mut all_turns = ctx.history_turns;
        all_turns.push(build_stored_assistant_message(
            acc_reasoning,
            acc_text,
            recorded_tool_calls,
        ));
        let _ = ctx
            .responses_store
            .insert(ctx.response_id.clone(), completed_resp.clone(), all_turns);
    }

    let _ = emitter
        .emit("response.completed", json!({ "response": completed_resp }))
        .await;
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

    fn make_ctx(
        tok: &Arc<Sm75Tokenizer>,
        store: Arc<ResponsesStore>,
        store_enabled: bool,
        prompt_opened_think: bool,
    ) -> ResponsesSseStreamCtx {
        let cfg = Sm75Config::default();
        let exec = Arc::new(EchoMockExecutor::new(cfg, Arc::clone(tok)));
        ResponsesSseStreamCtx {
            response_id: "resp_test".to_string(),
            item_prefix: "itemtest".to_string(),
            call_prefix: "call_test".to_string(),
            meta: ResponsesMetadataSnapshot {
                id: "resp_test".to_string(),
                created_at: 1_700_000_000,
                model: "Qwen4".to_string(),
                instructions: None,
                previous_response_id: None,
                max_output_tokens: Some(128),
                parallel_tool_calls: true,
                reasoning: json!({"effort": null, "summary": null}),
                store: store_enabled,
                temperature: 0.6,
                text: json!({"format": {"type": "text"}}),
                tool_choice: json!("auto"),
                tools: Vec::new(),
                top_p: 0.95,
                metadata: json!({}),
            },
            store_enabled,
            history_turns: vec![ChatMessage::user("hi")],
            prompt_tokens_est: 12,
            enable_thinking: prompt_opened_think,
            prompt_opened_think,
            initial_muse_content: false,
            tools: Vec::new(),
            parser_kind: ParserKind::Qwen4,
            toolcall_options: ToolCallParserOptions::default(),
            tokenizer: Arc::clone(tok),
            executor: exec,
            responses_store: store,
            deadline: None,
        }
    }

    #[tokio::test]
    async fn responses_sse_emits_full_lifecycle_and_persists_when_store_true() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let store = Arc::new(ResponsesStore::new());
        let mut ctx = make_ctx(&tok, Arc::clone(&store), true, true);
        ctx.tools = vec![sm75_tokenizer::ToolDefinition::function(
            "read_file",
            "Read a file",
            json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        )];
        let telemetry =
            RequestTelemetryObserver::with_submitted_at(ctx.executor.metrics(), Instant::now(), 12);
        let (tx, rx) = mpsc::unbounded_channel();
        let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);

        let payload = concat!(
            "plan step</think>",
            "Calling tool.",
            "<tool_call>\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n</function>\n</tool_call>"
        );
        tx.send(TokenDelta {
            seq_id: 1,
            request_id: "resp_test".to_string(),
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

        drive_responses_sse(ctx, rx, sse_tx, telemetry).await;
        let dumped = drain_events(sse_rx).await;
        for needle in [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.reasoning_summary_part.added",
            "response.reasoning_summary_text.delta",
            "response.reasoning_summary_text.done",
            "response.reasoning_summary_part.done",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ] {
            assert!(dumped.contains(needle), "missing {needle}: {dumped}");
        }
        assert!(!dumped.contains("response.failed"));
        assert!(store.get("resp_test").is_some());
        let hist = store.get_history("resp_test").unwrap();
        assert_eq!(hist.len(), 2);
        assert_eq!(hist[1].tool_calls.len(), 1);
    }

    #[tokio::test]
    async fn responses_sse_passes_through_tool_call_text_when_no_tools_defined() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let store = Arc::new(ResponsesStore::new());
        let ctx = make_ctx(&tok, Arc::clone(&store), true, true);
        let telemetry =
            RequestTelemetryObserver::with_submitted_at(ctx.executor.metrics(), Instant::now(), 12);
        let (tx, rx) = mpsc::unbounded_channel();
        let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);

        let payload = concat!(
            "plan</think>",
            "<tool_call>\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>"
        );
        tx.send(TokenDelta {
            seq_id: 2,
            request_id: "resp_notools".to_string(),
            token_ids: tok.encode(payload, true),
            finished: true,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: 12,
            completion_tokens: 30,
            cached_tokens: 0,
            token_logprobs: Vec::new(),
        })
        .unwrap();
        drop(tx);

        drive_responses_sse(ctx, rx, sse_tx, telemetry).await;
        let dumped = drain_events(sse_rx).await;
        assert!(dumped.contains("response.completed"), "missing completed: {dumped}");
        assert!(
            !dumped.contains("response.function_call_arguments"),
            "must not emit function_call when tools is empty: {dumped}"
        );
        let hist = store.get_history("resp_test").unwrap();
        assert!(hist[1].tool_calls.is_empty());
    }

    #[tokio::test]
    async fn responses_sse_premature_eof_error_and_abort_emit_failed_and_never_store() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());

        // 1. Premature EOF after partial token chunk
        {
            let store = Arc::new(ResponsesStore::new());
            let ctx = make_ctx(&tok, Arc::clone(&store), true, false);
            let metrics = ctx.executor.metrics();
            let telemetry =
                RequestTelemetryObserver::with_submitted_at(metrics.clone(), Instant::now(), 4);
            let (tx, rx) = mpsc::unbounded_channel();
            let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
            tx.send(TokenDelta {
                seq_id: 1,
                request_id: "resp_test".to_string(),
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

            drive_responses_sse(ctx, rx, sse_tx, telemetry).await;
            let dumped = drain_events(sse_rx).await;
            assert!(dumped.contains("partial"));
            assert!(dumped.contains("response.failed"));
            assert!(dumped.contains("stream_premature_eof"));
            assert!(!dumped.contains("response.completed"));
            assert!(store.is_empty());
            let prom = metrics.render_prometheus("Qwen4");
            assert!(prom.contains("vllm:e2e_request_latency_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 0"));
        }

        // 2. Explicit engine error and explicit cancel
        for (reason, expected_code) in [
            ("error: oom", "engine_error"),
            ("cancelled", "request_cancelled"),
        ] {
            let store = Arc::new(ResponsesStore::new());
            let ctx = make_ctx(&tok, Arc::clone(&store), true, false);
            let telemetry = RequestTelemetryObserver::with_submitted_at(
                ctx.executor.metrics(),
                Instant::now(),
                4,
            );
            let (tx, rx) = mpsc::unbounded_channel();
            let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
            tx.send(TokenDelta {
                seq_id: 1,
                request_id: "resp_test".to_string(),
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

            drive_responses_sse(ctx, rx, sse_tx, telemetry).await;
            let dumped = drain_events(sse_rx).await;
            assert!(dumped.contains("response.failed"), "missing response.failed: {dumped}");
            assert!(dumped.contains(expected_code), "missing {expected_code}: {dumped}");
            assert!(!dumped.contains("response.completed"));
            assert!(store.is_empty());
        }

        // 3. Empty channel drop
        {
            let store = Arc::new(ResponsesStore::new());
            let ctx = make_ctx(&tok, Arc::clone(&store), true, false);
            let telemetry = RequestTelemetryObserver::with_submitted_at(
                ctx.executor.metrics(),
                Instant::now(),
                4,
            );
            let (tx, rx) = mpsc::unbounded_channel();
            let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
            drop(tx);

            drive_responses_sse(ctx, rx, sse_tx, telemetry).await;
            let dumped = drain_events(sse_rx).await;
            assert!(dumped.contains("response.failed"));
            assert!(dumped.contains("stream_premature_eof"));
            assert!(!dumped.contains("response.completed"));
            assert!(store.is_empty());
        }
    }

    #[tokio::test]
    async fn responses_sse_cancels_immediately_on_mid_prefill_disconnect() {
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
        let store = Arc::new(ResponsesStore::new());
        let cancelled = Arc::new(Mutex::new(Vec::new()));
        let exec = Arc::new(CancelSpyExecutor {
            inner: EchoMockExecutor::new(Sm75Config::default(), Arc::clone(&tok)),
            cancelled: Arc::clone(&cancelled),
        });
        let telemetry =
            RequestTelemetryObserver::with_submitted_at(exec.metrics(), Instant::now(), 1024);
        let ctx = ResponsesSseStreamCtx {
            response_id: "resp_hangup".to_string(),
            item_prefix: "itemhang".to_string(),
            call_prefix: "call_hang".to_string(),
            meta: ResponsesMetadataSnapshot {
                id: "resp_hangup".to_string(),
                created_at: 1_700_000_000,
                model: "Qwen4".to_string(),
                instructions: None,
                previous_response_id: None,
                max_output_tokens: Some(128),
                parallel_tool_calls: true,
                reasoning: json!({"effort": null, "summary": null}),
                store: true,
                temperature: 0.6,
                text: json!({"format": {"type": "text"}}),
                tool_choice: json!("auto"),
                tools: Vec::new(),
                top_p: 0.95,
                metadata: json!({}),
            },
            store_enabled: true,
            history_turns: vec![ChatMessage::user("hi")],
            prompt_tokens_est: 1024,
            enable_thinking: false,
            prompt_opened_think: false,
            initial_muse_content: false,
            tools: Vec::new(),
            parser_kind: ParserKind::Qwen4,
            toolcall_options: ToolCallParserOptions::default(),
            tokenizer: Arc::clone(&tok),
            executor: exec,
            responses_store: Arc::clone(&store),
            deadline: None,
        };
        let (_tx, rx) = mpsc::unbounded_channel();
        let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
        let handle = tokio::spawn(drive_responses_sse(ctx, rx, sse_tx, telemetry));
        tokio::task::yield_now().await;
        drop(sse_rx);
        tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("responses SSE driver must exit immediately on disconnect")
            .unwrap();
        assert_eq!(*cancelled.lock().unwrap(), vec!["resp_hangup".to_string()]);
        assert!(store.is_empty());
    }

    #[tokio::test]
    async fn responses_sse_streams_muse_glimmer_reasoning_message_and_function_call() {
        let tok = Arc::new(Sm75Tokenizer::fallback_muse());
        let store = Arc::new(ResponsesStore::new());
        let cfg = Sm75Config {
            arch: sm75_core::ModelArch::MuseGlimmer15_30B,
            ..Default::default()
        };
        let exec = Arc::new(EchoMockExecutor::new(cfg, Arc::clone(&tok)));
        let telemetry =
            RequestTelemetryObserver::with_submitted_at(exec.metrics(), Instant::now(), 10);
        let ctx = ResponsesSseStreamCtx {
            response_id: "resp_muse".to_string(),
            item_prefix: "museitem".to_string(),
            call_prefix: "call_muse".to_string(),
            meta: ResponsesMetadataSnapshot {
                id: "resp_muse".to_string(),
                created_at: 1_700_000_000,
                model: "Muse-Glimmer-1.5-30B".to_string(),
                instructions: None,
                previous_response_id: None,
                max_output_tokens: Some(128),
                parallel_tool_calls: true,
                reasoning: json!({"effort": "xhigh", "summary": null}),
                store: true,
                temperature: 1.0,
                text: json!({"format": {"type": "text"}}),
                tool_choice: json!("auto"),
                tools: Vec::new(),
                top_p: 0.95,
                metadata: json!({}),
            },
            store_enabled: true,
            history_turns: vec![ChatMessage::user("check file")],
            prompt_tokens_est: 10,
            enable_thinking: true,
            prompt_opened_think: false,
            initial_muse_content: false,
            tools: vec![sm75_tokenizer::ToolDefinition::function(
                "read_file",
                "Read a file",
                json!({"type": "object", "properties": {"path": {"type": "string"}}}),
            )],
            parser_kind: ParserKind::MuseGlimmer,
            toolcall_options: ToolCallParserOptions::default(),
            tokenizer: Arc::clone(&tok),
            executor: exec,
            responses_store: Arc::clone(&store),
            deadline: None,
        };
        let payload = concat!(
            " to=self<|message|>Plan read.<|eom|>",
            "<|start|>assistant to=commentary<|message|>Opening file.<|eom|>",
            "<|start|>assistant to=read_file<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"read_file\">\n",
            "<atem:parameter name=\"path\">lib.rs</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eot|>"
        );
        let (tx, rx) = mpsc::unbounded_channel();
        let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
        tx.send(TokenDelta {
            seq_id: 1,
            request_id: "resp_muse".to_string(),
            token_ids: tok.encode(payload, true),
            finished: true,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: 10,
            completion_tokens: 30,
            cached_tokens: 0,
            token_logprobs: Vec::new(),
        })
        .unwrap();
        drop(tx);

        drive_responses_sse(ctx, rx, sse_tx, telemetry).await;
        let dumped = drain_events(sse_rx).await;
        for needle in [
            "response.created",
            "response.output_item.added",
            "Plan read.",
            "Opening file.",
            "response.output_text.delta",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "lib.rs",
            "response.completed",
        ] {
            assert!(dumped.contains(needle), "missing {needle}: {dumped}");
        }
        assert!(!dumped.contains("response.failed"));
        assert!(!dumped.contains("<|eot|>"));
        let hist = store.get_history("resp_muse").unwrap();
        assert_eq!(hist.len(), 2);
        assert_eq!(hist[1].reasoning_content.as_deref(), Some("Plan read."));
        assert_eq!(hist[1].tool_calls.len(), 1);
    }

    #[tokio::test]
    async fn responses_sse_streams_reasoning_summary_events_in_order() {
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let store = Arc::new(ResponsesStore::new());
        let ctx = make_ctx(&tok, Arc::clone(&store), true, true);
        let telemetry =
            RequestTelemetryObserver::with_submitted_at(ctx.executor.metrics(), Instant::now(), 12);
        let (tx, rx) = mpsc::unbounded_channel();
        let (sse_tx, sse_rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);

        for (chunk, finished, reason, comp) in [
            ("step one ", false, None, 9),
            ("step two</think>Final answer.", true, Some("stop".to_string()), 30),
        ] {
            tx.send(TokenDelta {
                seq_id: 7,
                request_id: "resp_test".to_string(),
                token_ids: tok.encode(chunk, true),
                finished,
                finish_reason: reason,
                prompt_tokens: 12,
                completion_tokens: comp,
                cached_tokens: 0,
                token_logprobs: Vec::new(),
            })
            .unwrap();
        }
        drop(tx);

        drive_responses_sse(ctx, rx, sse_tx, telemetry).await;
        let dumped = drain_events(sse_rx).await;

        let pos_part_added = dumped
            .find("response.reasoning_summary_part.added")
            .expect("missing response.reasoning_summary_part.added");
        let pos_delta_1 = dumped
            .find("response.reasoning_summary_text.delta")
            .expect("missing response.reasoning_summary_text.delta");
        let pos_text_done = dumped
            .find("response.reasoning_summary_text.done")
            .expect("missing response.reasoning_summary_text.done");
        let pos_part_done = dumped
            .find("response.reasoning_summary_part.done")
            .expect("missing response.reasoning_summary_part.done");
        let pos_msg_delta = dumped
            .find("response.output_text.delta")
            .expect("missing response.output_text.delta");
        assert!(pos_part_added < pos_delta_1);
        assert!(pos_delta_1 < pos_text_done);
        assert!(pos_text_done < pos_part_done);
        assert!(pos_part_done < pos_msg_delta);
        assert!(dumped.contains("step one "));
        assert!(dumped.contains("step two"));
        assert!(dumped.contains("step one step two"));
        assert!(dumped.contains("Final answer."));
    }
}
