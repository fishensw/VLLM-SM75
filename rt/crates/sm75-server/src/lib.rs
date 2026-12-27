pub mod anthropic;
pub mod anthropic_stream;
pub mod auth;
pub mod executor;
pub mod grammar;
pub mod media_policy;
pub mod openai_stream;
pub mod protocol;
pub mod responses;
pub mod responses_store;
pub mod responses_stream;
pub mod routes;

pub const DEFAULT_HTTP_PORT: u16 = 8000;

pub use anthropic::{
    anthropic_count_tokens_handler, anthropic_messages_handler, prepare_anthropic_prompt,
    AnthropicContentBlock, AnthropicContentBlockOut, AnthropicCountTokensRequest,
    AnthropicCountTokensResponse, AnthropicErrorBody, AnthropicErrorResponse, AnthropicImageSource,
    AnthropicMessage, AnthropicMessageContent, AnthropicMessagesRequest, AnthropicMessagesResponse,
    AnthropicMetadata, AnthropicPromptInput, AnthropicSystemBlock, AnthropicSystemPrompt,
    AnthropicThinkingConfig, AnthropicTool, AnthropicToolChoice, AnthropicToolResultContent,
    AnthropicUsage, AnthropicVideoSource,
};
pub use anthropic_stream::{find_stop_cut_with_match, map_anthropic_stop_reason};
pub use auth::{check_api_key_auth, check_bearer_auth, check_spec_monitor_auth, extract_x_api_key, sha256_hex};
pub use executor::{
    estimate_kv_stats, DpIslandMetric, DpTelemetrySummary, EchoMockExecutor, ExecutionRequest,
    RequestExecutor, VideoInputSource,
};
pub use grammar::{
    build_allow_list_bitmask, build_forbid_tool_calls_lark, build_tool_call_lark,
    build_tool_call_schema, compile_tool_grammar, normalize_json_schema,
    resolve_request_constraints, CompiledGrammarConstraint, ConstraintStepOutcome, GrammarCompiler,
    GrammarConstraintSpec, PreparedRequestConstraints, SingleToolStopMask, Sm75TokEnv,
    ToolChoiceSpec, ToolGrammarPlan,
};
pub use media_policy::{
    sniff_image_dimensions, sniff_image_info, validate_image_source_policy,
    validate_sniffed_dimensions, validate_video_frame_list_policy, validate_video_source_policy,
    DetectedImageFormat, MediaDecodePool, SsrfPolicy, DEFAULT_MAX_CONCURRENT_IMAGE_DECODES,
    MAX_IMAGE_HEIGHT, MAX_IMAGE_PIXELS, MAX_IMAGE_WIDTH, MAX_VIDEO_FILE_BYTES_FALLBACK,
};
pub use openai_stream::{
    build_sse_error_json, classify_finish_reason, resolve_chat_final_reason, sse_done_event,
    sse_error_event, sse_json_event, sse_named_json_event, StreamOutcomeTracker,
    StreamTermination,
};
pub use protocol::{
    ApiContentPart, ApiErrorResponse, ApiImageUrl, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatLogprobs, ChatTokenLogprob, ChatTopLogprob, CompletionChunk,
    CompletionRequest, CompletionResponse, HealthResponse, JsonSchemaConfig, MmProcessorKwargs,
    ModelCard, ModelsListResponse, OpenAiToolChoice, ResponseFormat, SpecDecodeResponse,
    SpecDecodeToggleRequest, ToolChoiceFunctionName, UsageInfo, VideoPayload, VideoUrl,
};
pub use responses::{
    create_response_handler, delete_response_handler, get_response_handler, ResponsesInput,
    ResponsesReasoningConfig, ResponsesRequest, ResponsesTextConfig, ResponsesTextFormat,
    ResponsesTool, ResponsesToolChoice,
};
pub use responses_store::{
    ResponsesStore, StoredResponse, DEFAULT_MAX_RESPONSES_BYTES, DEFAULT_MAX_RESPONSES_ENTRIES,
    DEFAULT_RESPONSES_TTL_SECS,
};
pub use routes::{build_router, serve, ServerState};

// Re-export key tokenizer types so downstream binaries (e.g. `sm75-rt`) do not need a direct dep.
pub use sm75_tokenizer::{
    MuseGlimmerChatTemplate, ParserKind, Qwen38ChatTemplate, Sm75Tokenizer,
};

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_core::{EngineHandle, Sm75Config, SpecMode};
    use std::net::SocketAddr;
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    async fn spawn_test_server(state: Arc<ServerState>) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });
        addr
    }

    async fn send_raw_http(
        addr: SocketAddr,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<&str>,
    ) -> (u16, String, String) {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let mut req = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n");
        for (k, v) in headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        if let Some(b) = body {
            req.push_str("Content-Type: application/json\r\n");
            req.push_str(&format!("Content-Length: {}\r\n", b.len()));
            req.push_str("\r\n");
            req.push_str(b);
        } else {
            req.push_str("\r\n");
        }
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.unwrap();
        let split_pos = buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .unwrap_or(buf.len());
        let head = String::from_utf8_lossy(&buf[..split_pos]).to_string();
        let raw_body = if split_pos + 4 <= buf.len() {
            &buf[split_pos + 4..]
        } else {
            &[][..]
        };
        let status: u16 = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let is_chunked = head
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked");
        let body_bytes = if is_chunked {
            decode_chunked_bytes(raw_body)
        } else {
            raw_body.to_vec()
        };
        let decoded_body = String::from_utf8_lossy(&body_bytes).to_string();
        (status, head, decoded_body)
    }

    fn decode_chunked_bytes(mut cursor: &[u8]) -> Vec<u8> {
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

    #[tokio::test]
    async fn health_models_metrics_and_spec_decode_auth() {
        let api_key = "sm75-ultra-secret-key";
        let mut cfg = Sm75Config::default();
        cfg.served_model_name = "Qwen4-35B-A3B-NVFP4".to_string();
        cfg.api_key = Some(api_key.to_string());
        cfg.spec_mode = SpecMode::DFlash2 {
            draft_model_path: "/models/dflash2".to_string(),
            num_spec_tokens: 7,
            block_size: 8,
        };
        cfg.normalize_and_validate().unwrap();

        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(EchoMockExecutor::new(cfg, Arc::clone(&tok)));
        exec.metrics().record_spec_step(7, 5);
        let state = Arc::new(ServerState::new(exec, tok));
        let addr = spawn_test_server(state).await;

        // 1. /health (local probe without auth)
        let (st, _, body) = send_raw_http(addr, "GET", "/health", &[], None).await;
        assert_eq!(st, 200);
        let health: HealthResponse = serde_json::from_str(&body).unwrap();
        assert_eq!(health.status, "ok");
        assert_eq!(health.engine_runtime, "sm75-rt");

        // 2. /v1/models requires Bearer auth -> 401 without, 200 with
        let (st_unauth, _, _) = send_raw_http(addr, "GET", "/v1/models", &[], None).await;
        assert_eq!(st_unauth, 401);

        let auth_val = format!("Bearer {api_key}");
        let (st_ok, _, body) = send_raw_http(
            addr,
            "GET",
            "/v1/models",
            &[("Authorization", &auth_val)],
            None,
        )
        .await;
        assert_eq!(st_ok, 200);
        let models: ModelsListResponse = serde_json::from_str(&body).unwrap();
        assert_eq!(models.data.len(), 1);
        assert_eq!(models.data[0].id, "Qwen4-35B-A3B-NVFP4");
        assert_eq!(models.data[0].engine_runtime, "sm75-rt");
        assert!(models.data[0].max_model_len > 0);

        // 3. /metrics returns Prometheus text/plain with exact vllm:* series
        let (st_m, head_m, body_m) = send_raw_http(addr, "GET", "/metrics", &[], None).await;
        assert_eq!(st_m, 200);
        assert!(head_m.to_ascii_lowercase().contains("text/plain; version=0.0.4"));
        assert!(body_m.contains("vllm:num_requests_running"));
        assert!(body_m.contains("vllm:kv_cache_usage_perc"));
        assert!(body_m.contains("vllm:spec_decode_num_accepted_tokens_per_pos_total"));

        // 4. /monitor/spec_decode enforces x-api-key-hash (401 without / bad hash, 200 with exact SHA-256)
        let (st_no_hdr, _, _) =
            send_raw_http(addr, "GET", "/monitor/spec_decode", &[], None).await;
        assert_eq!(st_no_hdr, 401);

        let (st_bad_hdr, _, _) = send_raw_http(
            addr,
            "GET",
            "/monitor/spec_decode",
            &[("x-api-key-hash", "deadbeef")],
            None,
        )
        .await;
        assert_eq!(st_bad_hdr, 401);

        let key_hash = sha256_hex(api_key);
        let (st_good_hdr, _, body_spec) = send_raw_http(
            addr,
            "GET",
            "/monitor/spec_decode",
            &[("x-api-key-hash", &key_hash)],
            None,
        )
        .await;
        assert_eq!(st_good_hdr, 200);
        let spec: SpecDecodeResponse = serde_json::from_str(&body_spec).unwrap();
        assert_eq!(spec.snapshot.engine_runtime, "sm75-rt");
        assert_eq!(spec.snapshot.method, "dflash2");
        assert_eq!(spec.snapshot.num_accepted_tokens, 5);
        assert!(spec.enabled);

        // Also accepts Authorization: Bearer <api_key> on /monitor/spec_decode
        let (st_bearer_spec, _, _) = send_raw_http(
            addr,
            "GET",
            "/monitor/spec_decode",
            &[("Authorization", &auth_val)],
            None,
        )
        .await;
        assert_eq!(st_bearer_spec, 200);
    }

    #[tokio::test]
    async fn streaming_sse_chat_completion_with_think_and_tool_calls() {
        let mut cfg = Sm75Config::default();
        cfg.served_model_name = "Qwen4-35B-A3B-NVFP4".to_string();
        cfg.api_key = None;
        cfg.normalize_and_validate().unwrap();

        // Qwen4 with `enable_thinking: true` pre-opens `<think>` in the prompt, so model output
        // starts inside reasoning and closes with `</think>` before normal content / tool calls.
        let scripted = concat!(
            "Checking weather parameters carefully.</think>",
            "Sure, calling weather tool.",
            "<tool_call>\n",
            "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Shanghai\", \"days\": \"2\"}}\n",
            "</tool_call>"
        );
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(
            EchoMockExecutor::new(cfg, Arc::clone(&tok)).with_scripted_output(scripted),
        );
        let state = Arc::new(ServerState::new(exec, tok));
        let addr = spawn_test_server(state).await;

        // 1x1 transparent PNG data URL to verify multimodal image parsing too.
        let png_1x1 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
        let req_body = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "stream": true,
            "stream_options": {"include_usage": true},
            "chat_template_kwargs": {"enable_thinking": true, "thinking_token_budget": 1024},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Check Shanghai weather"},
                        {"type": "image_url", "image_url": {"url": png_1x1}}
                    ]
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Fetch forecast",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "days": {"type": "integer"}
                            }
                        }
                    }
                }
            ]
        })
        .to_string();

        let (status, head, sse_body) = send_raw_http(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(&req_body),
        )
        .await;
        assert_eq!(status, 200);
        assert!(head.to_ascii_lowercase().contains("text/event-stream"));
        assert!(sse_body.contains("data: [DONE]"));

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        let mut finish_reason = None;
        let mut saw_usage = false;

        for line in sse_body.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() || data == "[DONE]" {
                continue;
            }
            let chunk: ChatCompletionChunk = serde_json::from_str(data).unwrap();
            if chunk.usage.is_some() {
                saw_usage = true;
            }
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

        assert_eq!(reasoning, "Checking weather parameters carefully.");
        assert_eq!(content, "Sure, calling weather tool.");
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name.as_deref(), Some("get_weather"));
        let args: serde_json::Value =
            serde_json::from_str(&tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["city"], "Shanghai");
        assert_eq!(args["days"], 2);
        assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
        assert!(saw_usage);

        // Also test non-streaming /v1/completions
        let cmpl_req = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "prompt": "Hello SM75",
            "max_tokens": 64,
            "stream": false
        })
        .to_string();
        let (st_c, _, body_c) =
            send_raw_http(addr, "POST", "/v1/completions", &[], Some(&cmpl_req)).await;
        assert_eq!(st_c, 200);
        let cmpl: CompletionResponse = serde_json::from_str(&body_c).unwrap();
        assert_eq!(cmpl.choices.len(), 1);
        assert!(!cmpl.choices[0].text.is_empty());
    }

    #[tokio::test]
    async fn chat_completion_logprobs_and_top_logprobs_openai_schema() {
        let mut cfg = Sm75Config::default();
        cfg.served_model_name = "Qwen4-35B-A3B-NVFP4".to_string();
        cfg.api_key = None;
        cfg.normalize_and_validate().unwrap();

        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(
            EchoMockExecutor::new(cfg, Arc::clone(&tok)).with_scripted_output("Hello!"),
        );
        let state = Arc::new(ServerState::new(exec, tok));
        let addr = spawn_test_server(state).await;

        // 1. Non-streaming with logprobs=true, top_logprobs=5
        let req_lp = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "messages": [{"role": "user", "content": "Say hi"}],
            "temperature": 0.0,
            "max_tokens": 16,
            "logprobs": true,
            "top_logprobs": 5,
            "chat_template_kwargs": {"enable_thinking": false},
            "stream": false
        })
        .to_string();

        let (status, _, body) = send_raw_http(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(&req_lp),
        )
        .await;
        assert_eq!(status, 200);

        // Verify raw OpenAI JSON schema matches `gate_quality_needle_ppl.py` expectations.
        let val: serde_json::Value = serde_json::from_str(&body).unwrap();
        let lp_content = val["choices"][0]["logprobs"]["content"]
            .as_array()
            .expect("choices[0].logprobs.content must be an array");
        assert_eq!(lp_content.len(), 6);
        for item in lp_content {
            assert!(item["token"].is_string());
            assert!(item["logprob"].is_number());
            assert!(item["bytes"].is_array());
            let top = item["top_logprobs"]
                .as_array()
                .expect("top_logprobs must be an array");
            assert_eq!(top.len(), 5);
            for cand in top {
                assert!(cand["token"].is_string());
                assert!(cand["logprob"].is_number());
                assert!(cand["bytes"].is_array());
            }
        }

        // Verify strongly-typed deserialization and exact token/logprob ordering.
        let resp: ChatCompletionResponse = serde_json::from_str(&body).unwrap();
        assert_eq!(resp.choices[0].message.content.as_deref(), Some("Hello!"));
        let lp = resp.choices[0].logprobs.as_ref().unwrap();
        let reconstructed: String = lp.content.iter().map(|e| e.token.as_str()).collect();
        assert_eq!(reconstructed, "Hello!");
        for entry in &lp.content {
            assert_eq!(entry.top_logprobs.len(), 5);
            assert_eq!(entry.top_logprobs[0].token, entry.token);
            for win in entry.top_logprobs.windows(2) {
                assert!(win[0].logprob >= win[1].logprob);
            }
        }

        // 2. Streaming with logprobs=true, top_logprobs=5
        let req_stream = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "messages": [{"role": "user", "content": "Say hi"}],
            "temperature": 0.0,
            "max_tokens": 16,
            "logprobs": true,
            "top_logprobs": 5,
            "chat_template_kwargs": {"enable_thinking": false},
            "stream": true
        })
        .to_string();
        let (st_s, _, sse_body) = send_raw_http(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(&req_stream),
        )
        .await;
        assert_eq!(st_s, 200);
        let mut streamed_lp_tokens = String::new();
        for line in sse_body.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() || data == "[DONE]" {
                continue;
            }
            let chunk: ChatCompletionChunk = serde_json::from_str(data).unwrap();
            for choice in chunk.choices {
                if let Some(lp) = choice.logprobs {
                    for entry in lp.content {
                        assert_eq!(entry.top_logprobs.len(), 5);
                        streamed_lp_tokens.push_str(&entry.token);
                    }
                }
            }
        }
        assert_eq!(streamed_lp_tokens, "Hello!");

        // 3. Non-streaming with logprobs omitted -> "logprobs" field omitted from choice JSON
        let req_no_lp = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "messages": [{"role": "user", "content": "Say hi"}],
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": false},
            "stream": false
        })
        .to_string();
        let (st_n, _, body_n) = send_raw_http(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(&req_no_lp),
        )
        .await;
        assert_eq!(st_n, 200);
        let val_n: serde_json::Value = serde_json::from_str(&body_n).unwrap();
        assert!(val_n["choices"][0].get("logprobs").is_none());
    }

    #[tokio::test]
    async fn multimodal_default_64_custom_8_max_128_and_reject_over_limit_and_remote_400() {
        let png_1x1_bytes = sm75_tokenizer::decode_base64(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
        )
        .unwrap();
        let png_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

        let tmp_png = std::env::temp_dir().join(format!(
            "sm75_server_mm_test_{}.png",
            std::process::id()
        ));
        std::fs::write(&tmp_png, &png_1x1_bytes).unwrap();
        let path_str = tmp_png.to_string_lossy().to_string();
        let file_url = if path_str.starts_with('/') {
            format!("file://{path_str}")
        } else {
            format!("file:///{}", path_str.replace('\\', "/"))
        };
        let mixed_srcs = [png_url, path_str.as_str(), file_url.as_str()];

        let make_parts = |label: &str, count: usize| -> Vec<serde_json::Value> {
            let mut parts = vec![serde_json::json!({"type": "text", "text": label})];
            for i in 0..count {
                parts.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": {"url": mixed_srcs[i % mixed_srcs.len()]}
                }));
            }
            parts
        };

        // 1. Default config (max_images_per_prompt = 64): 1 and 64 accepted, 65 rejected with 400.
        let mut cfg_default = Sm75Config::default();
        assert_eq!(cfg_default.max_images_per_prompt, 64);
        cfg_default.served_model_name = "Qwen3.8-27B-FP8".to_string();
        cfg_default.arch = sm75_core::ModelArch::Qwen38Dense27B;
        cfg_default.quant = sm75_core::QuantScheme::Fp8;
        cfg_default.api_key = None;
        cfg_default.normalize_and_validate().unwrap();
        let tok_def = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec_def = Arc::new(EchoMockExecutor::new(cfg_default, Arc::clone(&tok_def)));
        let addr_def = spawn_test_server(Arc::new(ServerState::new(exec_def, tok_def))).await;

        let req1 = serde_json::json!({
            "model": "Qwen3.8-27B-FP8",
            "stream": false,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": make_parts("Describe 1 image", 1)}]
        })
        .to_string();
        let (st1, _, body1) =
            send_raw_http(addr_def, "POST", "/v1/chat/completions", &[], Some(&req1)).await;
        assert_eq!(st1, 200);
        assert!(body1.contains("[images=1]"));

        let req64 = serde_json::json!({
            "model": "Qwen3.8-27B-FP8",
            "stream": false,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": make_parts("Compare 64 images", 64)}]
        })
        .to_string();
        let (st64, _, body64) =
            send_raw_http(addr_def, "POST", "/v1/chat/completions", &[], Some(&req64)).await;
        assert_eq!(st64, 200);
        assert!(body64.contains("[images=64]"));

        let req65 = serde_json::json!({
            "model": "Qwen3.8-27B-FP8",
            "stream": false,
            "messages": [{"role": "user", "content": make_parts("Reject 65 images", 65)}]
        })
        .to_string();
        let (st65, _, body65) =
            send_raw_http(addr_def, "POST", "/v1/chat/completions", &[], Some(&req65)).await;
        assert_eq!(st65, 400);
        assert!(body65.contains("max_images_per_prompt"));

        // 2. Remote HTTP/HTTPS URL rejected with 400 Bad Request.
        let req_remote = serde_json::json!({
            "model": "Qwen3.8-27B-FP8",
            "stream": false,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.com/test.png"}}
                ]
            }]
        })
        .to_string();
        let (st_rem, _, body_rem) =
            send_raw_http(addr_def, "POST", "/v1/chat/completions", &[], Some(&req_remote)).await;
        assert_eq!(st_rem, 400);
        assert!(body_rem.contains("unsupported remote image URL scheme"));

        // 3. Custom limit = 8: 8 accepted, 9 rejected with 400.
        let mut cfg_8 = Sm75Config::default();
        cfg_8.served_model_name = "Qwen3.8-27B-FP8".to_string();
        cfg_8.arch = sm75_core::ModelArch::Qwen38Dense27B;
        cfg_8.quant = sm75_core::QuantScheme::Fp8;
        cfg_8.max_images_per_prompt = 8;
        cfg_8.api_key = None;
        cfg_8.normalize_and_validate().unwrap();
        let tok_8 = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec_8 = Arc::new(EchoMockExecutor::new(cfg_8, Arc::clone(&tok_8)));
        let addr_8 = spawn_test_server(Arc::new(ServerState::new(exec_8, tok_8))).await;

        let req8 = serde_json::json!({
            "model": "Qwen3.8-27B-FP8",
            "stream": false,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": make_parts("Compare 8 images", 8)}]
        })
        .to_string();
        let (st8, _, body8) =
            send_raw_http(addr_8, "POST", "/v1/chat/completions", &[], Some(&req8)).await;
        assert_eq!(st8, 200);
        assert!(body8.contains("[images=8]"));

        let req9 = serde_json::json!({
            "model": "Qwen3.8-27B-FP8",
            "stream": false,
            "messages": [{"role": "user", "content": make_parts("Reject 9 images", 9)}]
        })
        .to_string();
        let (st9, _, body9) =
            send_raw_http(addr_8, "POST", "/v1/chat/completions", &[], Some(&req9)).await;
        assert_eq!(st9, 400);
        assert!(body9.contains("max_images_per_prompt"));

        // 4. Max limit = 128: 128 accepted, 129 rejected with 400.
        let mut cfg_128 = Sm75Config::default();
        cfg_128.served_model_name = "Qwen3.8-27B-FP8".to_string();
        cfg_128.arch = sm75_core::ModelArch::Qwen38Dense27B;
        cfg_128.quant = sm75_core::QuantScheme::Fp8;
        cfg_128.max_images_per_prompt = 128;
        cfg_128.api_key = None;
        cfg_128.normalize_and_validate().unwrap();
        let tok_128 = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec_128 = Arc::new(EchoMockExecutor::new(cfg_128, Arc::clone(&tok_128)));
        let addr_128 = spawn_test_server(Arc::new(ServerState::new(exec_128, tok_128))).await;

        let req128 = serde_json::json!({
            "model": "Qwen3.8-27B-FP8",
            "stream": false,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": make_parts("Compare 128 images", 128)}]
        })
        .to_string();
        let (st128, _, body128) =
            send_raw_http(addr_128, "POST", "/v1/chat/completions", &[], Some(&req128)).await;
        assert_eq!(st128, 200);
        assert!(body128.contains("[images=128]"));

        let req129 = serde_json::json!({
            "model": "Qwen3.8-27B-FP8",
            "stream": false,
            "messages": [{"role": "user", "content": make_parts("Reject 129 images", 129)}]
        })
        .to_string();
        let (st129, _, body129) =
            send_raw_http(addr_128, "POST", "/v1/chat/completions", &[], Some(&req129)).await;
        assert_eq!(st129, 400);
        assert!(body129.contains("max_images_per_prompt"));

        let _ = std::fs::remove_file(&tmp_png);
    }

    #[tokio::test]
    async fn metrics_health_models_export_real_cpu_kv_prefix_and_dp_islands() {
        use std::sync::atomic::Ordering;

        struct TelemetryTestExecutor {
            inner: EchoMockExecutor,
            kv: sm75_core::KvPoolStats,
            dp: DpTelemetrySummary,
        }

        impl EngineHandle for TelemetryTestExecutor {
            fn config(&self) -> &Sm75Config {
                self.inner.config()
            }
            fn metrics(&self) -> Arc<sm75_core::EngineMetrics> {
                self.inner.metrics()
            }
            fn kv_stats(&self) -> sm75_core::KvPoolStats {
                self.kv.clone()
            }
            fn is_ready(&self) -> bool {
                true
            }
        }

        impl RequestExecutor for TelemetryTestExecutor {
            fn submit(
                &self,
                req: ExecutionRequest,
            ) -> sm75_core::Result<tokio::sync::mpsc::UnboundedReceiver<sm75_core::TokenDelta>>
            {
                self.inner.submit(req)
            }
            fn dp_telemetry(&self) -> Option<DpTelemetrySummary> {
                Some(self.dp.clone())
            }
        }

        let mut cfg = Sm75Config::default();
        cfg.served_model_name = "Qwen4-35B-A3B-NVFP4".to_string();
        cfg.api_key = None;
        cfg.normalize_and_validate().unwrap();
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let inner = EchoMockExecutor::new(cfg, Arc::clone(&tok));
        let m = inner.metrics();
        m.prefix_cache_queries_total.store(65_536, Ordering::Relaxed);
        m.prefix_cache_hits_total.store(49_152, Ordering::Relaxed);

        let mut kv = inner.kv_stats();
        kv.gpu_to_cpu_bytes = 536_870_912;
        kv.cpu_to_gpu_bytes = 268_435_456;
        kv.prefix_hit_tokens = 49_152;
        kv.prefix_query_tokens = 65_536;

        let dp = DpTelemetrySummary {
            num_islands: 2,
            healthy_islands: 2,
            total_routed_requests: 12,
            total_prefix_hits: 9,
            total_overload_redirects: 1,
            total_unhealthy_failovers: 0,
            islands: vec![
                DpIslandMetric {
                    island_id: 0,
                    device_ids: vec![0, 1, 2, 3],
                    root_complex_ids: vec![0],
                    healthy: true,
                    is_idle: true,
                    active_requests: 0,
                    queued_tokens: 0,
                    kv_usage_ratio: 0.25,
                    kv_used_blocks: 100,
                    kv_total_blocks: 400,
                    prefix_hit_tokens: 32_768,
                    prefix_query_tokens: 40_000,
                    tracked_prefix_blocks: 2048,
                    routed_requests_total: 7,
                    prefix_hit_requests_total: 6,
                    overload_redirects_total: 1,
                    unhealthy_failovers_total: 0,
                    cuda_graph_captures: 4,
                    cuda_graph_replays: 120,
                },
                DpIslandMetric {
                    island_id: 1,
                    device_ids: vec![4, 5, 6, 7],
                    root_complex_ids: vec![1],
                    healthy: true,
                    is_idle: false,
                    active_requests: 2,
                    queued_tokens: 512,
                    kv_usage_ratio: 0.50,
                    kv_used_blocks: 200,
                    kv_total_blocks: 400,
                    prefix_hit_tokens: 16_384,
                    prefix_query_tokens: 25_536,
                    tracked_prefix_blocks: 1024,
                    routed_requests_total: 5,
                    prefix_hit_requests_total: 3,
                    overload_redirects_total: 0,
                    unhealthy_failovers_total: 0,
                    cuda_graph_captures: 4,
                    cuda_graph_replays: 80,
                },
            ],
        };

        let exec = Arc::new(TelemetryTestExecutor { inner, kv, dp });
        let state = Arc::new(ServerState::new(exec, tok));
        let addr = spawn_test_server(state).await;

        let (st_m, _, body_m) = send_raw_http(addr, "GET", "/metrics", &[], None).await;
        assert_eq!(st_m, 200);
        assert!(body_m.contains("vllm:prefix_cache_queries_total{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 65536"));
        assert!(body_m.contains("vllm:prefix_cache_hits_total{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 49152"));
        assert!(body_m.contains("sm75_kv_offload_gpu_to_cpu_bytes_total{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 536870912"));
        assert!(body_m.contains("sm75_kv_offload_cpu_to_gpu_bytes_total{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 268435456"));
        assert!(body_m.contains("sm75_dp_island_count{model_name=\"Qwen4-35B-A3B-NVFP4\"} 2"));
        assert!(body_m.contains("sm75_dp_island_healthy{model_name=\"Qwen4-35B-A3B-NVFP4\",island=\"0\"} 1"));
        assert!(body_m.contains("sm75_dp_island_active_requests{model_name=\"Qwen4-35B-A3B-NVFP4\",island=\"1\"} 2"));
        assert!(body_m.contains("sm75_dp_island_cuda_graph_replays_total{model_name=\"Qwen4-35B-A3B-NVFP4\",island=\"0\"} 120"));

        let (st_h, _, body_h) = send_raw_http(addr, "GET", "/health", &[], None).await;
        assert_eq!(st_h, 200);
        let h: HealthResponse = serde_json::from_str(&body_h).unwrap();
        assert_eq!(h.dp_islands, Some(2));
        assert_eq!(h.healthy_dp_islands, Some(2));
        assert_eq!(h.gpu_to_cpu_bytes, Some(536_870_912));
        assert_eq!(h.cpu_to_gpu_bytes, Some(268_435_456));
        assert_eq!(h.prefix_cache_hits_total, Some(49_152));
        assert_eq!(h.prefix_cache_queries_total, Some(65_536));

        let (st_mod, _, body_mod) = send_raw_http(addr, "GET", "/v1/models", &[], None).await;
        assert_eq!(st_mod, 200);
        let mods: ModelsListResponse = serde_json::from_str(&body_mod).unwrap();
        assert_eq!(mods.data[0].arch.as_deref(), Some("qwen4_moe_35b_a3b"));
        assert_eq!(mods.data[0].quant.as_deref(), Some("nvfp4_mixed"));
        assert_eq!(mods.data[0].modalities, vec!["text", "image", "video"]);
        assert_eq!(mods.data[0].max_images_per_prompt, Some(64));
        assert_eq!(mods.data[0].max_videos_per_prompt, Some(2));
        assert_eq!(mods.data[0].video_fps, Some(2.0));
        assert_eq!(mods.data[0].video_max_frames, Some(32));
        assert_eq!(mods.data[0].dp_islands, Some(2));
    }

    #[tokio::test]
    async fn anthropic_messages_count_tokens_x_api_key_and_streaming_sse() {
        let api_key = "sk-ant-sm75-test";
        let mut cfg = Sm75Config::default();
        cfg.served_model_name = "Qwen4-35B-A3B-NVFP4".to_string();
        cfg.api_key = Some(api_key.to_string());
        cfg.normalize_and_validate().unwrap();

        let scripted = concat!(
            "Checking repo state.</think>",
            "Calling read_file now.",
            "<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}\n</tool_call>"
        );
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(
            EchoMockExecutor::new(cfg, Arc::clone(&tok)).with_scripted_output(scripted),
        );
        let state = Arc::new(ServerState::new(exec, tok));
        let addr = spawn_test_server(state).await;

        let payload = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "max_tokens": 128,
            "system": [{"type": "text", "text": "You are a coding assistant."}],
            "thinking": {"type": "enabled", "budget_tokens": 256},
            "tools": [{
                "name": "read_file",
                "description": "Read a workspace file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }
            }],
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": true},
            "messages": [{"role": "user", "content": "Inspect Cargo.toml"}]
        });
        let payload_str = payload.to_string();

        // Missing auth -> 401
        let (st_unauth, _, _) =
            send_raw_http(addr, "POST", "/v1/messages", &[], Some(&payload_str)).await;
        assert_eq!(st_unauth, 401);

        let headers = [
            ("x-api-key", api_key),
            ("anthropic-version", "2023-06-01"),
        ];

        // Preflight count_tokens matches non-streaming usage.input_tokens bit-for-bit.
        let (st_cnt, _, body_cnt) = send_raw_http(
            addr,
            "POST",
            "/v1/messages/count_tokens",
            &headers,
            Some(&payload_str),
        )
        .await;
        assert_eq!(st_cnt, 200, "count_tokens body: {body_cnt}");
        let count_resp: AnthropicCountTokensResponse = serde_json::from_str(&body_cnt).unwrap();
        assert!(count_resp.input_tokens > 0);

        // Non-streaming /v1/messages via x-api-key
        let (st_msg, _, body_msg) =
            send_raw_http(addr, "POST", "/v1/messages", &headers, Some(&payload_str)).await;
        assert_eq!(st_msg, 200, "messages body: {body_msg}");
        let msg_resp: AnthropicMessagesResponse = serde_json::from_str(&body_msg).unwrap();
        assert_eq!(msg_resp.r#type, "message");
        assert_eq!(msg_resp.role, "assistant");
        assert_eq!(msg_resp.stop_reason.as_deref(), Some("tool_use"));
        assert_eq!(msg_resp.usage.input_tokens, count_resp.input_tokens);
        assert_eq!(msg_resp.content.len(), 3);

        // Streaming /v1/messages SSE lifecycle
        let mut stream_payload = payload;
        stream_payload["stream"] = serde_json::json!(true);
        let stream_str = stream_payload.to_string();
        let (st_sse, head_sse, sse_body) =
            send_raw_http(addr, "POST", "/v1/messages", &headers, Some(&stream_str)).await;
        assert_eq!(st_sse, 200);
        assert!(head_sse.to_ascii_lowercase().contains("text/event-stream"));
        for ev in [
            "event: message_start",
            "event: content_block_start",
            "event: content_block_delta",
            "event: content_block_stop",
            "event: message_delta",
            "event: message_stop",
            "\"thinking_delta\"",
            "\"text_delta\"",
            "\"input_json_delta\"",
        ] {
            assert!(sse_body.contains(ev), "missing {ev} in SSE body:\n{sse_body}");
        }

        // OpenAI /v1/chat/completions accepts x-api-key and validates tool_choice / response_format
        let bad_rf = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "missing_schema"}}
        })
        .to_string();
        let (st_bad, _, _) =
            send_raw_http(addr, "POST", "/v1/chat/completions", &headers, Some(&bad_rf)).await;
        assert_eq!(st_bad, 400);
    }

    #[tokio::test]
    async fn responses_nonstream_multiturn_store_false_get_delete_and_auth() {
        let api_key = "sk-resp-sm75-test";
        let mut cfg = Sm75Config::default();
        cfg.served_model_name = "Qwen4-35B-A3B-NVFP4".to_string();
        cfg.api_key = Some(api_key.to_string());
        cfg.vision_enabled = false;
        cfg.normalize_and_validate().unwrap();

        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(
            EchoMockExecutor::new(cfg, Arc::clone(&tok)).with_scripted_output("Hello from responses!"),
        );
        let state = Arc::new(ServerState::new(exec, tok));
        let addr = spawn_test_server(state).await;

        let base_body = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "instructions": "Be concise.",
            "input": "Hi there",
            "reasoning": {"effort": "none"},
            "metadata": {"session": "s1"},
            "store": true
        })
        .to_string();

        // Missing auth -> 401
        let (st_unauth, _, _) =
            send_raw_http(addr, "POST", "/v1/responses", &[], Some(&base_body)).await;
        assert_eq!(st_unauth, 401);

        let bearer = format!("Bearer {api_key}");
        let auth_hdr = [("Authorization", bearer.as_str())];

        // Non-streaming POST /v1/responses
        let (st1, _, body1) =
            send_raw_http(addr, "POST", "/v1/responses", &auth_hdr, Some(&base_body)).await;
        assert_eq!(st1, 200, "body1: {body1}");
        let r1: serde_json::Value = serde_json::from_str(&body1).unwrap();
        let id1 = r1["id"].as_str().unwrap().to_string();
        assert!(id1.starts_with("resp_"));
        assert_eq!(r1["object"], "response");
        assert_eq!(r1["status"], "completed");
        assert_eq!(r1["metadata"]["session"], "s1");
        assert_eq!(r1["output"][0]["type"], "message");
        assert_eq!(r1["output"][0]["content"][0]["type"], "output_text");
        assert_eq!(
            r1["output"][0]["content"][0]["text"],
            "Hello from responses!"
        );
        let in1 = r1["usage"]["input_tokens"].as_u64().unwrap();
        let out1 = r1["usage"]["output_tokens"].as_u64().unwrap();
        assert_eq!(r1["usage"]["total_tokens"].as_u64().unwrap(), in1 + out1);
        assert!(r1["usage"]["input_tokens_details"]["cached_tokens"].is_number());

        // GET /v1/responses/{id} requires auth and returns stored object
        let path1 = format!("/v1/responses/{id1}");
        let (st_get_unauth, _, _) = send_raw_http(addr, "GET", &path1, &[], None).await;
        assert_eq!(st_get_unauth, 401);
        let (st_get, _, body_get) = send_raw_http(addr, "GET", &path1, &auth_hdr, None).await;
        assert_eq!(st_get, 200, "get body: {body_get}");
        let r_get: serde_json::Value = serde_json::from_str(&body_get).unwrap();
        assert_eq!(r_get["id"], id1);

        // Multi-turn continuation via previous_response_id increases input_tokens
        let turn2_body = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "previous_response_id": id1,
            "input": "Follow up question",
            "reasoning": {"effort": "none"}
        })
        .to_string();
        let (st2, _, body2) =
            send_raw_http(addr, "POST", "/v1/responses", &auth_hdr, Some(&turn2_body)).await;
        assert_eq!(st2, 200, "body2: {body2}");
        let r2: serde_json::Value = serde_json::from_str(&body2).unwrap();
        assert_eq!(r2["previous_response_id"].as_str(), Some(id1.as_str()));
        assert!(r2["usage"]["input_tokens"].as_u64().unwrap() > in1);

        // Structured input array with function_call_output
        let fco_body = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Weather?"}]},
                {"type": "function_call", "call_id": "call_w1", "name": "get_weather", "arguments": "{\"city\":\"Shanghai\"}"},
                {"type": "function_call_output", "call_id": "call_w1", "output": "{\"temp\":22}"}
            ],
            "reasoning": {"effort": "none"}
        })
        .to_string();
        let (st_fco, _, body_fco) =
            send_raw_http(addr, "POST", "/v1/responses", &auth_hdr, Some(&fco_body)).await;
        assert_eq!(st_fco, 200, "fco body: {body_fco}");

        // store: false must NOT persist or be retrievable via GET / previous_response_id
        let no_store_body = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "input": "Ephemeral turn",
            "store": false,
            "reasoning": {"effort": "none"}
        })
        .to_string();
        let (st_ns, _, body_ns) =
            send_raw_http(addr, "POST", "/v1/responses", &auth_hdr, Some(&no_store_body)).await;
        assert_eq!(st_ns, 200, "no_store body: {body_ns}");
        let r_ns: serde_json::Value = serde_json::from_str(&body_ns).unwrap();
        let eph_id = r_ns["id"].as_str().unwrap().to_string();
        assert_eq!(r_ns["store"], false);
        let (st_ns_get, _, _) =
            send_raw_http(addr, "GET", &format!("/v1/responses/{eph_id}"), &auth_hdr, None).await;
        assert_eq!(st_ns_get, 404);
        let prev_eph = serde_json::json!({
            "previous_response_id": eph_id,
            "input": "should fail"
        })
        .to_string();
        let (st_prev_eph, _, _) =
            send_raw_http(addr, "POST", "/v1/responses", &auth_hdr, Some(&prev_eph)).await;
        assert_eq!(st_prev_eph, 404);

        // DELETE /v1/responses/{id} removes entry cleanly
        let (st_del_unauth, _, _) = send_raw_http(addr, "DELETE", &path1, &[], None).await;
        assert_eq!(st_del_unauth, 401);
        let (st_del, _, body_del) = send_raw_http(addr, "DELETE", &path1, &auth_hdr, None).await;
        assert_eq!(st_del, 200, "del body: {body_del}");
        let del_val: serde_json::Value = serde_json::from_str(&body_del).unwrap();
        assert_eq!(del_val["object"], "response.deleted");
        assert_eq!(del_val["deleted"], true);
        let (st_after_del, _, _) = send_raw_http(addr, "GET", &path1, &auth_hdr, None).await;
        assert_eq!(st_after_del, 404);
        let (st_del_again, _, _) = send_raw_http(addr, "DELETE", &path1, &auth_hdr, None).await;
        assert_eq!(st_del_again, 404);

        // vision_enabled=false rejects input_image cleanly with 400
        let img_req = serde_json::json!({
            "input": [{
                "role": "user",
                "content": [{
                    "type": "input_image",
                    "image_url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
                }]
            }]
        })
        .to_string();
        let (st_img, _, body_img) =
            send_raw_http(addr, "POST", "/v1/responses", &auth_hdr, Some(&img_req)).await;
        assert_eq!(st_img, 400, "img body: {body_img}");
        assert!(body_img.contains("vision_disabled"));
    }

    #[tokio::test]
    async fn responses_streaming_sse_tool_calls_and_json_schema_grammar() {
        struct GrammarCaptureExecutor {
            inner: EchoMockExecutor,
            saw_grammar: std::sync::Mutex<Option<bool>>,
            allows_brace: std::sync::Mutex<Option<bool>>,
            blocks_alpha: std::sync::Mutex<Option<bool>>,
        }

        impl EngineHandle for GrammarCaptureExecutor {
            fn config(&self) -> &Sm75Config {
                self.inner.config()
            }
            fn metrics(&self) -> Arc<sm75_core::EngineMetrics> {
                self.inner.metrics()
            }
            fn kv_stats(&self) -> sm75_core::KvPoolStats {
                self.inner.kv_stats()
            }
            fn is_ready(&self) -> bool {
                true
            }
        }

        impl RequestExecutor for GrammarCaptureExecutor {
            fn submit(
                &self,
                req: ExecutionRequest,
            ) -> sm75_core::Result<tokio::sync::mpsc::UnboundedReceiver<sm75_core::TokenDelta>>
            {
                self.inner.submit(req)
            }
            fn submit_with_grammar(
                &self,
                req: ExecutionRequest,
                grammar: Option<sm75_engine::BoxedTokenGrammar>,
            ) -> sm75_core::Result<tokio::sync::mpsc::UnboundedReceiver<sm75_core::TokenDelta>>
            {
                let mut saw = self.saw_grammar.lock().unwrap();
                *saw = Some(grammar.is_some());
                if let Some(mut g) = grammar {
                    if let Ok(Some(mask)) = g.next_token_mask() {
                        let mut hook = sm75_core::GrammarMaskHook::new(g.vocab_size(), 1);
                        hook.set_slot_mask(0, Some(mask));
                        *self.allows_brace.lock().unwrap() =
                            Some(hook.is_token_allowed(0, b'{' as usize));
                        *self.blocks_alpha.lock().unwrap() =
                            Some(!hook.is_token_allowed(0, b'a' as usize));
                    }
                }
                self.inner.submit(req)
            }
        }

        let api_key = "sk-resp-stream";
        let mut cfg = Sm75Config::default();
        cfg.served_model_name = "Qwen4-35B-A3B-NVFP4".to_string();
        cfg.api_key = Some(api_key.to_string());
        cfg.normalize_and_validate().unwrap();

        let scripted = concat!(
            "Checking city.</think>",
            "Calling weather tool.",
            "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Shanghai\"}}\n</tool_call>"
        );
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(GrammarCaptureExecutor {
            inner: EchoMockExecutor::new(cfg, Arc::clone(&tok)).with_scripted_output(scripted),
            saw_grammar: std::sync::Mutex::new(None),
            allows_brace: std::sync::Mutex::new(None),
            blocks_alpha: std::sync::Mutex::new(None),
        });
        let state = Arc::new(ServerState::new(exec.clone(), tok));
        let addr = spawn_test_server(state).await;

        let hdrs = [("x-api-key", api_key)];

        // 1. Streaming SSE with reasoning + text + tool call
        let sse_req = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "stream": true,
            "input": "Weather in Shanghai?",
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "description": "Lookup forecast",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }],
            "tool_choice": "auto"
        })
        .to_string();
        let (st_sse, head_sse, sse_body) =
            send_raw_http(addr, "POST", "/v1/responses", &hdrs, Some(&sse_req)).await;
        assert_eq!(st_sse, 200);
        assert!(head_sse.to_ascii_lowercase().contains("text/event-stream"));
        for ev in [
            "event: response.created",
            "event: response.in_progress",
            "event: response.output_item.added",
            "event: response.content_part.added",
            "event: response.output_text.delta",
            "event: response.output_text.done",
            "event: response.function_call_arguments.delta",
            "event: response.function_call_arguments.done",
            "event: response.output_item.done",
            "event: response.completed",
        ] {
            assert!(sse_body.contains(ev), "missing {ev} in:\n{sse_body}");
        }
        assert!(!sse_body.contains("event: response.failed"));

        // Verify strictly monotonic sequence_number and extract stored response ID
        let mut last_seq: Option<u64> = None;
        let mut completed_id: Option<String> = None;
        for line in sse_body.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let v: serde_json::Value = serde_json::from_str(data.trim()).unwrap();
            let seq = v["sequence_number"].as_u64().unwrap();
            if let Some(prev) = last_seq {
                assert_eq!(seq, prev + 1);
            } else {
                assert_eq!(seq, 0);
            }
            last_seq = Some(seq);
            if v["type"] == "response.completed" {
                completed_id = v["response"]["id"].as_str().map(str::to_string);
            }
        }
        let cid = completed_id.expect("expected response.completed id");
        let (st_get, _, _) =
            send_raw_http(addr, "GET", &format!("/v1/responses/{cid}"), &hdrs, None).await;
        assert_eq!(st_get, 200);

        // 2. json_schema constraint compiles and reaches submit_with_grammar
        let schema_req = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "stream": false,
            "input": "Return JSON",
            "reasoning": {"effort": "none"},
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "city_info",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                        "additionalProperties": false
                    }
                }
            }
        })
        .to_string();
        let (st_js, _, body_js) =
            send_raw_http(addr, "POST", "/v1/responses", &hdrs, Some(&schema_req)).await;
        assert_eq!(st_js, 200, "json_schema body: {body_js}");
        assert_eq!(*exec.saw_grammar.lock().unwrap(), Some(true));
        assert_eq!(*exec.allows_brace.lock().unwrap(), Some(true));
        assert_eq!(*exec.blocks_alpha.lock().unwrap(), Some(true));

        // 3. json_schema without schema rejected with 400
        let bad_schema = serde_json::json!({
            "input": "oops",
            "text": {"format": {"type": "json_schema", "name": "missing"}}
        })
        .to_string();
        let (st_bad, _, _) =
            send_raw_http(addr, "POST", "/v1/responses", &hdrs, Some(&bad_schema)).await;
        assert_eq!(st_bad, 400);
    }

    #[tokio::test]
    async fn responses_premature_eof_emits_response_failed_never_completed() {
        struct PrematureEofExecutor {
            inner: EchoMockExecutor,
            tok: Arc<Sm75Tokenizer>,
        }

        impl EngineHandle for PrematureEofExecutor {
            fn config(&self) -> &Sm75Config {
                self.inner.config()
            }
            fn metrics(&self) -> Arc<sm75_core::EngineMetrics> {
                self.inner.metrics()
            }
            fn kv_stats(&self) -> sm75_core::KvPoolStats {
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
            ) -> sm75_core::Result<tokio::sync::mpsc::UnboundedReceiver<sm75_core::TokenDelta>>
            {
                let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
                let ids = self.tok.encode_ordinary("partial");
                let _ = tx.send(sm75_core::TokenDelta {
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
            inner: EchoMockExecutor::new(cfg, Arc::clone(&tok)),
            tok: Arc::clone(&tok),
        });
        let state = Arc::new(ServerState::new(exec, tok));
        let addr = spawn_test_server(state).await;

        let sse_req = serde_json::json!({
            "input": "hi",
            "stream": true,
            "reasoning": {"effort": "none"}
        })
        .to_string();
        let (st, head, sse_body) =
            send_raw_http(addr, "POST", "/v1/responses", &[], Some(&sse_req)).await;
        assert_eq!(st, 200);
        assert!(head.to_ascii_lowercase().contains("text/event-stream"));
        assert!(sse_body.contains("event: response.created"));
        assert!(sse_body.contains("event: response.in_progress"));
        assert!(sse_body.contains("event: response.output_text.delta"));
        assert!(sse_body.contains("event: response.failed"));
        assert!(sse_body.contains("stream_premature_eof"));
        assert!(!sse_body.contains("event: response.completed"));

        let mut failed_id: Option<String> = None;
        for line in sse_body.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let v: serde_json::Value = serde_json::from_str(data.trim()).unwrap();
            if v["type"] == "response.failed" {
                failed_id = v["response"]["id"].as_str().map(str::to_string);
            }
        }
        let fid = failed_id.expect("expected response.failed id");
        let (st_get, _, _) =
            send_raw_http(addr, "GET", &format!("/v1/responses/{fid}"), &[], None).await;
        assert_eq!(st_get, 404);

        let ns_req = serde_json::json!({
            "input": "hi",
            "stream": false,
            "reasoning": {"effort": "none"}
        })
        .to_string();
        let (st_ns, _, body_ns) =
            send_raw_http(addr, "POST", "/v1/responses", &[], Some(&ns_req)).await;
        assert_eq!(st_ns, 500);
        assert!(body_ns.contains("stream_premature_eof"));
    }

    #[tokio::test]
    async fn muse_glimmer_openai_anthropic_and_responses_end_to_end() {
        let mut cfg = Sm75Config {
            served_model_name: "Muse-Glimmer-1.5-30B-NVFP4".to_string(),
            arch: sm75_core::ModelArch::MuseGlimmer15_30B,
            quant: sm75_core::QuantScheme::Nvfp4Mixed,
            api_key: None,
            ..Default::default()
        };
        cfg.topology = sm75_core::ParallelTopology::auto_for_gpus(4, cfg.arch, false);
        cfg.normalize_and_validate().unwrap();

        let tok = Arc::new(Sm75Tokenizer::fallback_muse());
        let exec = Arc::new(EchoMockExecutor::new(cfg, Arc::clone(&tok)));
        assert_eq!(exec.parser_kind(), ParserKind::MuseGlimmer);
        let state = Arc::new(ServerState::new(exec, tok));
        assert_eq!(state.parser_kind, ParserKind::MuseGlimmer);
        assert_eq!(state.default_gen.temperature, 1.0);
        assert_eq!(state.default_gen.top_p, 0.95);
        assert_eq!(state.default_gen.top_k, 64);
        let addr = spawn_test_server(state).await;

        // 1. /v1/models advertises muse_glimmer_1_5_30b
        let (st_m, _, body_m) = send_raw_http(addr, "GET", "/v1/models", &[], None).await;
        assert_eq!(st_m, 200);
        let mods: ModelsListResponse = serde_json::from_str(&body_m).unwrap();
        assert_eq!(mods.data[0].arch.as_deref(), Some("muse_glimmer_1_5_30b"));

        // 2. Non-streaming /v1/chat/completions with reasoning_effort, response_format, tool call
        let chat_req = serde_json::json!({
            "model": "Muse-Glimmer-1.5-30B-NVFP4",
            "stream": false,
            "reasoning_effort": "medium",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "ok_schema",
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}
                }
            },
            "tools": [{
                "type": "function",
                "function": {
                    "name": "ping",
                    "description": "Ping service",
                    "parameters": {"type": "object", "properties": {"ok": {"type": "boolean"}}}
                }
            }],
            "tool_choice": "required",
            "parallel_tool_calls": false,
            "messages": [{"role": "user", "content": "Call ping"}]
        })
        .to_string();
        let (st_c, _, body_c) =
            send_raw_http(addr, "POST", "/v1/chat/completions", &[], Some(&chat_req)).await;
        assert_eq!(st_c, 200, "chat body: {body_c}");
        let chat_resp: ChatCompletionResponse = serde_json::from_str(&body_c).unwrap();
        assert_eq!(chat_resp.choices[0].finish_reason.as_deref(), Some("tool_calls"));
        assert!(chat_resp.choices[0].message.reasoning_content.is_some());
        let tcs = chat_resp.choices[0].message.tool_calls.as_ref().unwrap();
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].function.name, "ping");

        // 3. Streaming /v1/chat/completions with 1x1 PNG multimodal image
        let png_1x1 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
        let stream_req = serde_json::json!({
            "model": "Muse-Glimmer-1.5-30B-NVFP4",
            "stream": true,
            "reasoning_effort": "low",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect"},
                    {"type": "image_url", "image_url": {"url": png_1x1}}
                ]
            }]
        })
        .to_string();
        let (st_s, _, sse_body) =
            send_raw_http(addr, "POST", "/v1/chat/completions", &[], Some(&stream_req)).await;
        assert_eq!(st_s, 200);
        let mut s_reasoning = String::new();
        let mut s_content = String::new();
        let mut s_tool_calls = Vec::new();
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
                    s_reasoning.push_str(&r);
                }
                if let Some(c) = choice.delta.content {
                    s_content.push_str(&c);
                }
                if let Some(tcs) = choice.delta.tool_calls {
                    s_tool_calls.extend(tcs);
                }
            }
        }
        assert!(s_content.contains("[images=1]"), "missing [images=1] in content: {s_content}");
        assert!(!s_reasoning.is_empty(), "expected non-empty reasoning_content: {sse_body}");
        assert!(s_tool_calls.is_empty(), "unexpected tool_calls: {s_tool_calls:?}");
        assert!(saw_done, "missing [DONE]: {sse_body}");
        assert!(!sse_body.contains("<|eot|>"), "leaked <|eot|>: {sse_body}");

        // 4. Invalid reasoning_effort rejected cleanly with 400
        let bad_eff = serde_json::json!({
            "model": "Muse-Glimmer-1.5-30B-NVFP4",
            "reasoning_effort": "ultra",
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let (st_be, _, _) =
            send_raw_http(addr, "POST", "/v1/chat/completions", &[], Some(&bad_eff)).await;
        assert_eq!(st_be, 400);

        // 5. Anthropic /v1/messages (streaming) with thinking + tool_use
        let ant_req = serde_json::json!({
            "model": "Muse-Glimmer-1.5-30B-NVFP4",
            "max_tokens": 512,
            "stream": true,
            "thinking": {"type": "enabled", "budget_tokens": 128},
            "tools": [{
                "name": "ping",
                "description": "Ping service",
                "input_schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}
            }],
            "messages": [{"role": "user", "content": "Call ping"}]
        })
        .to_string();
        let (st_a, _, ant_sse) =
            send_raw_http(addr, "POST", "/v1/messages", &[], Some(&ant_req)).await;
        assert_eq!(st_a, 200);
        for needle in ["thinking_delta", "tool_use", "input_json_delta", "message_stop"] {
            assert!(ant_sse.contains(needle), "missing {needle}: {ant_sse}");
        }
        assert!(!ant_sse.contains("<|eot|>"), "leaked <|eot|>: {ant_sse}");

        // 6. OpenAI /v1/responses (streaming) with reasoning + function_call + text.format json_schema
        let resp_req = serde_json::json!({
            "model": "Muse-Glimmer-1.5-30B-NVFP4",
            "stream": true,
            "input": "Call ping",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "ping_out",
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}
                }
            },
            "tools": [{
                "type": "function",
                "name": "ping",
                "description": "Ping service",
                "parameters": {"type": "object", "properties": {"ok": {"type": "boolean"}}}
            }]
        })
        .to_string();
        let (st_r, _, resp_sse) =
            send_raw_http(addr, "POST", "/v1/responses", &[], Some(&resp_req)).await;
        assert_eq!(st_r, 200);
        for needle in ["response.created", "response.function_call_arguments.done", "response.completed"] {
            assert!(resp_sse.contains(needle), "missing {needle}: {resp_sse}");
        }
        assert!(!resp_sse.contains("response.failed"), "unexpected failure: {resp_sse}");
    }

    #[tokio::test]
    async fn models_modalities_video_reading_order_and_honest_audio_400() {
        let png_1x1 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
        let mp4_b64 = "data:video/mp4;base64,AAAAIGZ0eXBpc29t";

        // 1. Default vision-only model with max_videos=2 -> ["text","image","video"] (no audio).
        let mut cfg = Sm75Config::default();
        cfg.served_model_name = "Qwen4-35B-A3B-NVFP4".to_string();
        cfg.api_key = None;
        cfg.normalize_and_validate().unwrap();
        let tok = Arc::new(Sm75Tokenizer::fallback_byte());
        let exec = Arc::new(EchoMockExecutor::new(cfg.clone(), Arc::clone(&tok)));
        let addr = spawn_test_server(Arc::new(ServerState::new(exec, Arc::clone(&tok)))).await;

        let (st_m, _, body_m) = send_raw_http(addr, "GET", "/v1/models", &[], None).await;
        assert_eq!(st_m, 200);
        let mods: ModelsListResponse = serde_json::from_str(&body_m).unwrap();
        assert_eq!(mods.data[0].modalities, vec!["text", "image", "video"]);
        assert_eq!(mods.data[0].max_images_per_prompt, Some(64));
        assert_eq!(mods.data[0].max_videos_per_prompt, Some(2));
        assert_eq!(mods.data[0].video_fps, Some(2.0));
        assert_eq!(mods.data[0].video_max_frames, Some(32));

        // 2. OpenAI /v1/chat/completions mixed [image, video(frames), video_url(base64), image]
        let chat_video = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "stream": false,
            "chat_template_kwargs": {"enable_thinking": false},
            "mm_processor_kwargs": {"fps": 1.5, "max_frames": 8},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": png_1x1}},
                    {"type": "video", "video": [png_1x1, png_1x1, png_1x1, png_1x1]},
                    {"type": "video_url", "video_url": {"url": mp4_b64}},
                    {"type": "image_url", "image_url": {"url": png_1x1}},
                    {"type": "text", "text": "Summarize all media in order."}
                ]
            }]
        })
        .to_string();
        let (st_v, _, body_v) =
            send_raw_http(addr, "POST", "/v1/chat/completions", &[], Some(&chat_video)).await;
        assert_eq!(st_v, 200, "video chat body: {body_v}");
        assert!(body_v.contains("[images=2, videos=2]"), "body: {body_v}");

        // 3. Exceeding max_videos_per_prompt=2 -> HTTP 400
        let chat_3v = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "stream": false,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": mp4_b64}},
                    {"type": "video_url", "video_url": {"url": mp4_b64}},
                    {"type": "video_url", "video_url": {"url": mp4_b64}}
                ]
            }]
        })
        .to_string();
        let (st_3v, _, body_3v) =
            send_raw_http(addr, "POST", "/v1/chat/completions", &[], Some(&chat_3v)).await;
        assert_eq!(st_3v, 400);
        assert!(body_3v.contains("max_videos_per_prompt"));

        // 4. SSRF video URL -> HTTP 400
        let chat_ssrf = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "stream": false,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": "http://169.254.169.254/v.mp4"}}
                ]
            }]
        })
        .to_string();
        let (st_ssrf, _, body_ssrf) =
            send_raw_http(addr, "POST", "/v1/chat/completions", &[], Some(&chat_ssrf)).await;
        assert_eq!(st_ssrf, 400);
        assert!(body_ssrf.contains("SSRF policy"));

        // 5. Honest Audio HTTP 400 on Chat, Responses, and Anthropic
        let audio_chat = serde_json::json!({
            "model": "Qwen4-35B-A3B-NVFP4",
            "stream": false,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe"},
                    {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}
                ]
            }]
        })
        .to_string();
        let (st_ac, _, body_ac) =
            send_raw_http(addr, "POST", "/v1/chat/completions", &[], Some(&audio_chat)).await;
        assert_eq!(st_ac, 400);
        assert!(body_ac.contains("vision-only; no audio_tower weights loaded"));

        let audio_resp = serde_json::json!({
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}
                ]
            }]
        })
        .to_string();
        let (st_ar, _, body_ar) =
            send_raw_http(addr, "POST", "/v1/responses", &[], Some(&audio_resp)).await;
        assert_eq!(st_ar, 400);
        assert!(body_ar.contains("vision-only; no audio_tower weights loaded"));

        // 6. /v1/responses accepts input_video
        let video_resp = serde_json::json!({
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_video", "video": [png_1x1, png_1x1]},
                    {"type": "input_text", "text": "Describe clip"}
                ]
            }],
            "reasoning": {"effort": "none"},
            "store": false
        })
        .to_string();
        let (st_vr, _, body_vr) =
            send_raw_http(addr, "POST", "/v1/responses", &[], Some(&video_resp)).await;
        assert_eq!(st_vr, 200, "responses video body: {body_vr}");
        assert!(body_vr.contains("[videos=1]"), "body: {body_vr}");

        // 7. max_videos_per_prompt=0 -> ["text","image"] and rejects video with 400
        let mut cfg_no_vid = cfg.clone();
        cfg_no_vid.max_videos_per_prompt = 0;
        let exec_no_vid = Arc::new(EchoMockExecutor::new(cfg_no_vid, Arc::clone(&tok)));
        let addr_no_vid =
            spawn_test_server(Arc::new(ServerState::new(exec_no_vid, Arc::clone(&tok)))).await;
        let (st_mnv, _, body_mnv) = send_raw_http(addr_no_vid, "GET", "/v1/models", &[], None).await;
        assert_eq!(st_mnv, 200);
        let mods_nv: ModelsListResponse = serde_json::from_str(&body_mnv).unwrap();
        assert_eq!(mods_nv.data[0].modalities, vec!["text", "image"]);
        assert_eq!(mods_nv.data[0].max_videos_per_prompt, Some(0));

        let (st_vnv, _, body_vnv) =
            send_raw_http(addr_no_vid, "POST", "/v1/chat/completions", &[], Some(&chat_video))
                .await;
        assert_eq!(st_vnv, 400);
        assert!(body_vnv.contains("max_videos_per_prompt=0"));

        // 8. Omni audio_tower=true -> includes "audio" in /v1/models modalities
        let exec_omni =
            Arc::new(EchoMockExecutor::new(cfg, Arc::clone(&tok)).with_audio_tower(true));
        let addr_omni = spawn_test_server(Arc::new(ServerState::new(exec_omni, tok))).await;
        let (st_mo, _, body_mo) = send_raw_http(addr_omni, "GET", "/v1/models", &[], None).await;
        assert_eq!(st_mo, 200);
        let mods_omni: ModelsListResponse = serde_json::from_str(&body_mo).unwrap();
        assert_eq!(
            mods_omni.data[0].modalities,
            vec!["text", "image", "video", "audio"]
        );
    }
}
