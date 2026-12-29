//! Native OpenAI `/v1/responses` gateway compatible with OpenAI Agents SDK & Codex.
//!
//! Reuses `ServerState::grammar_compiler`, `adapt_compiled_grammar`, `submit_with_grammar`,
//! `media_pool`/`media_policy` (guarded by `cfg.vision_enabled`), and `ResponsesStore`
//! (LRU+TTL bounded ephemeral store honoring `store: false` and `previous_response_id`).

mod input;
mod types;

pub use types::{
    ResponsesInput, ResponsesReasoningConfig, ResponsesRequest, ResponsesTextConfig,
    ResponsesTextFormat, ResponsesTool, ResponsesToolChoice, ResponsesToolChoiceName,
};
pub(crate) use types::{
    build_responses_usage, build_stored_assistant_message, ResponsesMetadataSnapshot,
};
use types::default_empty_object;

use input::{convert_responses_tools, materialize_input_messages, parse_input_turns};

use crate::executor::{
    adapt_compiled_grammar, handle_submit_error, CancelOnDrop, ExecutionErrorDisposition,
    ExecutionRequest, DEFAULT_CAPACITY_RETRY_AFTER_SECS,
};
use crate::grammar::{resolve_request_constraints_for_parser, ToolChoiceSpec};
use crate::openai_stream::{
    recv_delta_with_deadline, StreamOutcomeTracker, StreamTermination, SSE_CHANNEL_CAPACITY,
};
use crate::protocol::try_resolve_effective_max_tokens;
use crate::responses_stream::{drive_responses_sse, ResponsesSseStreamCtx};
use crate::routes::{
    capacity_unavailable_response, decode_collected_media,
    encode_chat_prompt_with_response_format, error_response_with_code, is_stripped_control_token,
    merge_parsed_delta, now_unix_secs, prompt_tail_is_muse_content, prompt_tail_opened_think,
    resolved_max_model_len, resolved_request_deadline, DecodedMediaBundle,
    RequestTelemetryObserver, ServerState, AUDIO_UNSUPPORTED_MESSAGE,
    DEFAULT_IMAGE_TOKENS_FALLBACK,
};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use sm75_core::{SamplingParams, Sm75Error};
use sm75_tokenizer::{ChatEncodingOptions, ChatMessage, ChatToolCall, StreamOutputParser, MAX_IMAGES_PER_PROMPT};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use uuid::Uuid;

fn map_prepare_error(err: Sm75Error) -> Response {
    match err {
        Sm75Error::CapacityUnavailable(msg) => {
            tracing::warn!(
                error = %msg,
                retry_after_secs = DEFAULT_CAPACITY_RETRY_AFTER_SECS,
                "cache-tier capacity unavailable on /v1/responses; returning HTTP 503"
            );
            capacity_unavailable_response(msg, DEFAULT_CAPACITY_RETRY_AFTER_SECS)
        }
        Sm75Error::Internal(msg) => {
            error_response_with_code(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "server_error", msg)
        }
        other => error_response_with_code(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request_error",
            other.to_string(),
        ),
    }
}

/// `POST /v1/responses` — native non-streaming and SSE streaming OpenAI Responses endpoint.
pub async fn create_response_handler(
    State(state): State<Arc<ServerState>>,
    Json(req): Json<ResponsesRequest>,
) -> Response {
    let cfg = state.executor.config();

    let prev_id = req
        .previous_response_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let prior_turns = match &prev_id {
        Some(pid) => match state.responses_store.get_history(pid) {
            Some(turns) => turns,
            None => {
                return error_response_with_code(
                    StatusCode::NOT_FOUND,
                    "invalid_request_error",
                    "previous_response_not_found",
                    format!("previous_response_id '{pid}' not found or expired"),
                );
            }
        },
        None => Vec::new(),
    };

    if req.input.is_none() && prev_id.is_none() {
        return error_response_with_code(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_input",
            "input is required when previous_response_id is not set",
        );
    }
    if matches!(&req.input, Some(ResponsesInput::Items(items)) if items.is_empty())
        && prev_id.is_none()
    {
        return error_response_with_code(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "empty_input",
            "input must not be empty when previous_response_id is not set",
        );
    }

    let (parsed_turns, collected_media, audio_count) = match parse_input_turns(req.input.as_ref()) {
        Ok(triple) => triple,
        Err(e) => return map_prepare_error(e),
    };

    if audio_count > 0 && !state.executor.has_audio_tower() {
        return error_response_with_code(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "audio_not_supported",
            AUDIO_UNSUPPORTED_MESSAGE,
        );
    }

    let max_images = (cfg.max_images_per_prompt as usize).min(MAX_IMAGES_PER_PROMPT);
    if !collected_media.is_empty() && !cfg.vision_enabled {
        return error_response_with_code(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "vision_disabled",
            "vision input is disabled on this server (vision_enabled=false)",
        );
    }

    let decoded_media =
        match decode_collected_media(&state, collected_media, audio_count, None, None).await {
            Ok(bundle) => bundle,
            Err(e) => return map_prepare_error(e),
        };
    let DecodedMediaBundle {
        images,
        media,
        mm_block_hashes,
        image_token_counts,
        video_frame_token_counts,
    } = decoded_media;

    let current_msgs = materialize_input_messages(
        parsed_turns,
        &image_token_counts,
        &video_frame_token_counts,
        DEFAULT_IMAGE_TOKENS_FALLBACK,
    );

    let mut history_turns = Vec::with_capacity(prior_turns.len() + current_msgs.len());
    history_turns.extend(prior_turns);
    history_turns.extend(current_msgs);

    let mut prompt_messages = Vec::with_capacity(history_turns.len() + 1);
    let clean_instructions = req
        .instructions
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if let Some(sys) = &clean_instructions {
        prompt_messages.push(ChatMessage::system(sys.clone()));
    }
    prompt_messages.extend(history_turns.iter().cloned());

    let tools = match convert_responses_tools(req.tools.as_deref()) {
        Ok(t) => t,
        Err(e) => return map_prepare_error(e),
    };
    let tool_choice = match req.tool_choice.as_ref() {
        Some(tc) => match tc.to_tool_choice_spec() {
            Ok(spec) => spec,
            Err(e) => return map_prepare_error(e),
        },
        None => ToolChoiceSpec::Auto,
    };
    let response_format = match req.text.as_ref().and_then(|t| t.format.as_ref()) {
        Some(fmt) => match fmt.to_response_format() {
            Ok(rf) => Some(rf),
            Err(e) => return map_prepare_error(e),
        },
        None => None,
    };

    let (enable_thinking, reasoning_effort) = match &req.reasoning {
        Some(rc) => rc.resolve(),
        None => (true, None),
    };
    let has_tools = !tools.is_empty() && !matches!(tool_choice, ToolChoiceSpec::None);
    let first_tool_name = match &tool_choice {
        ToolChoiceSpec::Function(name) => Some(name.clone()),
        ToolChoiceSpec::None => None,
        _ => tools.first().map(|t| t.function.name.clone()),
    };

    let enc_opts = ChatEncodingOptions {
        enable_thinking,
        preserve_thinking: true,
        thinking_token_budget: None,
        reasoning_effort,
        add_generation_prompt: true,
        prefill_think_open: false,
        tools: tools.clone(),
        max_images_per_prompt: max_images,
        default_image_tokens: DEFAULT_IMAGE_TOKENS_FALLBACK,
    };
    let response_format_json = if cfg.arch == sm75_core::ModelArch::MuseGlimmer15_30B {
        response_format
            .as_ref()
            .and_then(|rf| serde_json::to_value(rf).ok())
    } else {
        None
    };
    let encoded = match encode_chat_prompt_with_response_format(
        &state,
        cfg.arch,
        prompt_messages,
        enc_opts,
        response_format_json,
    )
    .await
    {
        Ok(e) => e,
        Err(e) => return map_prepare_error(e),
    };
    let prompt_opened_think = prompt_tail_opened_think(&encoded.token_ids, &state.tokenizer);
    let initial_muse_content =
        prompt_tail_is_muse_content(cfg.arch, &encoded.token_ids, &state.tokenizer);

    let prepared_constraints = match resolve_request_constraints_for_parser(
        response_format.as_ref(),
        &tools,
        &tool_choice,
        req.parallel_tool_calls,
        prompt_opened_think,
        state.tokenizer.vocab_size(),
        state.parser_kind,
    ) {
        Ok(p) => p,
        Err(e) => return map_prepare_error(e),
    };

    let compiled_grammar = if prepared_constraints.is_active() {
        let compiled = match state.grammar_compiler.compile_prepared(&prepared_constraints) {
            Ok(c) => c,
            Err(e) => return map_prepare_error(e),
        };
        tracing::debug!(
            grammar = ?prepared_constraints.grammar_spec.as_ref().map(|g| g.kind_name()),
            single_tool_stop = prepared_constraints.single_tool_stop,
            "prepared OpenAI Responses grammar constraints"
        );
        compiled.map(|c| adapt_compiled_grammar(c, Arc::clone(&state.tokenizer)))
    } else {
        None
    };

    let prompt_tokens_est = encoded.token_ids.len() as u32;
    let temperature = req.temperature.unwrap_or(state.default_gen.temperature);
    let top_p = req.top_p.unwrap_or(state.default_gen.top_p);
    let max_tokens = match try_resolve_effective_max_tokens(
        req.max_output_tokens,
        resolved_max_model_len(&state),
        prompt_tokens_est,
    ) {
        Ok(m) => m,
        Err(msg) => {
            return error_response_with_code(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "context_length_exceeded",
                msg,
            );
        }
    };
    let sampling = SamplingParams {
        temperature,
        top_p,
        top_k: state.default_gen.top_k,
        min_p: 0.0,
        repetition_penalty: state.default_gen.repetition_penalty,
        max_tokens,
        stop_token_ids: state.tokenizer.special_tokens().default_stop_token_ids(),
        stop_strings: Vec::new(),
        seed: None,
        thinking_token_budget: None,
        logprobs: false,
        top_logprobs: 0,
    };

    let short_id = Uuid::new_v4().simple().to_string();
    let response_id = format!("resp_{}", &short_id[..24]);
    let item_prefix = short_id[..12].to_string();
    let call_prefix = format!("call_{}", &short_id[..8]);
    let model_name = req
        .model
        .clone()
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| cfg.served_model_name.clone());
    let stream_mode = req.stream.unwrap_or(false);
    let store_enabled = req.store.unwrap_or(true);

    let meta = ResponsesMetadataSnapshot {
        id: response_id.clone(),
        created_at: now_unix_secs(),
        model: model_name,
        instructions: req.instructions,
        previous_response_id: prev_id,
        max_output_tokens: req.max_output_tokens,
        parallel_tool_calls: req.parallel_tool_calls.unwrap_or(true),
        reasoning: json!({
            "effort": req.reasoning.as_ref().and_then(|r| r.effort.clone()),
            "summary": req.reasoning.as_ref().and_then(|r| r.summary.clone()),
        }),
        store: store_enabled,
        temperature,
        text: json!({
            "format": req
                .text
                .as_ref()
                .and_then(|t| t.format.as_ref())
                .map(ResponsesTextFormat::to_json_value)
                .unwrap_or_else(|| json!({ "type": "text" })),
        }),
        tool_choice: req
            .tool_choice
            .as_ref()
            .and_then(|tc| serde_json::to_value(tc).ok())
            .unwrap_or_else(|| json!("auto")),
        tools: req
            .tools
            .as_ref()
            .map(|list| {
                list.iter()
                    .filter_map(|t| serde_json::to_value(t).ok())
                    .collect()
            })
            .unwrap_or_default(),
        top_p,
        metadata: req.metadata.unwrap_or_else(default_empty_object),
    };

    let exec_req = ExecutionRequest {
        request_id: response_id.clone(),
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
        Err(e) => match handle_submit_error(&response_id, e) {
            ExecutionErrorDisposition::RetryableCapacity {
                message,
                retry_after_secs,
            } => return capacity_unavailable_response(message, retry_after_secs),
            ExecutionErrorDisposition::InvalidRequest(msg) => {
                return error_response_with_code(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_request_error",
                    msg,
                );
            }
            ExecutionErrorDisposition::Internal(msg) => {
                return error_response_with_code(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "server_error",
                    msg,
                );
            }
        },
    };
    let mut telemetry = RequestTelemetryObserver::with_submitted_at(
        state.executor.metrics(),
        submitted_at,
        prompt_tokens_est as u64,
    );

    let deadline = resolved_request_deadline();
    if stream_mode {
        let (sse_tx, sse_rx) =
            mpsc::channel::<std::result::Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);
        let ctx = ResponsesSseStreamCtx {
            response_id,
            item_prefix,
            call_prefix,
            meta,
            store_enabled,
            history_turns,
            prompt_tokens_est,
            prompt_opened_think,
            initial_muse_content,
            // `responses_stream` gates tool parsing via `!ctx.tools.is_empty()`, so clear when `!has_tools`.
            tools: if has_tools { tools } else { Vec::new() },
            parser_kind: state.parser_kind,
            tokenizer: Arc::clone(&state.tokenizer),
            executor: Arc::clone(&state.executor),
            responses_store: Arc::clone(&state.responses_store),
            deadline,
        };
        tokio::spawn(drive_responses_sse(ctx, token_rx, sse_tx, telemetry));

        let stream = futures::stream::unfold(sse_rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        return Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    // Non-streaming JSON response (RAII guard cancels GPU compute if client disconnects)
    let mut cancel_guard = CancelOnDrop::new(Arc::clone(&state.executor), response_id.clone());
    let sp = state.tokenizer.special_tokens();
    let mut inc = state.tokenizer.streaming_decoder(false);
    let mut parser = StreamOutputParser::new(state.parser_kind, tools)
        .with_tool_parsing(has_tools)
        .with_initial_thinking(prompt_opened_think)
        .with_call_id_prefix(call_prefix.clone());
    if initial_muse_content {
        parser = parser.with_initial_muse_content(true);
    }

    let mut reasoning = String::new();
    let mut text = String::new();
    let mut output_items: Vec<Value> = Vec::new();
    let mut recorded_tool_calls: Vec<ChatToolCall> = Vec::new();
    let mut next_item_seq = 0usize;
    let mut prompt_tokens = prompt_tokens_est;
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
            if !matches!(outcome.finalize(), StreamTermination::Finished { .. }) {
                break;
            }
            let tail_str = inc.finish();
            if !tail_str.is_empty() {
                merge_parsed_delta(&mut parsed, parser.feed(&tail_str));
            }
            merge_parsed_delta(&mut parsed, parser.finish());
        }

        if let Some(r) = parsed.reasoning_content {
            reasoning.push_str(&r);
        }
        if let Some(c) = parsed.content {
            text.push_str(&c);
        }
        for tc in parsed.tool_calls {
            let call_id = tc
                .id
                .unwrap_or_else(|| format!("{}_{}", call_prefix, tc.index));
            let name = tc.name.unwrap_or_default();
            let args_str = tc.arguments;
            let fc_id = format!("fc_{item_prefix}_{next_item_seq}");
            next_item_seq += 1;
            output_items.push(json!({
                "id": fc_id,
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": name,
                "arguments": args_str,
            }));
            let parsed_args =
                serde_json::from_str::<Value>(&args_str).unwrap_or_else(|_| json!({}));
            recorded_tool_calls.push(ChatToolCall {
                id: Some(call_id),
                name,
                arguments: parsed_args,
            });
        }
        if td.finished {
            break;
        }
    }

    match outcome.finalize() {
        StreamTermination::Finished { .. } => {}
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
    }
    cancel_guard.disarm();
    telemetry.finish();

    let mut final_output = Vec::with_capacity(output_items.len() + 2);
    if !reasoning.is_empty() {
        let rs_id = format!("rs_{item_prefix}_{next_item_seq}");
        next_item_seq += 1;
        final_output.push(json!({
            "id": rs_id,
            "type": "reasoning",
            "summary": [{
                "type": "summary_text",
                "text": reasoning,
            }],
        }));
    }
    if !text.is_empty() || output_items.is_empty() {
        let msg_id = format!("msg_{item_prefix}_{next_item_seq}");
        final_output.push(json!({
            "id": msg_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": [],
            }],
        }));
    }
    final_output.extend(output_items);

    let usage = build_responses_usage(prompt_tokens, completion_tokens, cached_tokens);
    let resp_json = meta.build_response_json("completed", final_output, usage, None, Value::Null);

    if store_enabled {
        history_turns.push(build_stored_assistant_message(
            reasoning,
            text,
            recorded_tool_calls,
        ));
        let _ = state
            .responses_store
            .insert(response_id, resp_json.clone(), history_turns);
    }

    (StatusCode::OK, Json(resp_json)).into_response()
}

/// `GET /v1/responses/{id}` — retrieve a stored response object.
pub async fn get_response_handler(
    State(state): State<Arc<ServerState>>,
    Path(id): Path<String>,
) -> Response {
    match state.responses_store.get(&id) {
        Some(resp) => (StatusCode::OK, Json(resp)).into_response(),
        None => error_response_with_code(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "response_not_found",
            format!("response '{id}' not found or expired"),
        ),
    }
}

/// `DELETE /v1/responses/{id}` — delete a stored response object.
pub async fn delete_response_handler(
    State(state): State<Arc<ServerState>>,
    Path(id): Path<String>,
) -> Response {
    if state.responses_store.delete(&id) {
        (
            StatusCode::OK,
            Json(json!({
                "id": id,
                "object": "response.deleted",
                "deleted": true,
            })),
        )
            .into_response()
    } else {
        error_response_with_code(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "response_not_found",
            format!("response '{id}' not found or expired"),
        )
    }
}


#[cfg(test)]
mod tests;
