use super::*;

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

pub(super) const BLOCKING_ENCODE_THRESHOLD_BYTES: usize = 4096;

pub(super) fn estimate_chat_prompt_bytes(messages: &[ChatMessage], tools: &[ToolDefinition]) -> usize {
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

pub(super) async fn chat_completions_handler(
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
            initial_muse_content,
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

pub(super) async fn completions_handler(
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
