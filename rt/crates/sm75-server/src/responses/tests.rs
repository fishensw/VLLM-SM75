use super::*;
use crate::protocol::ResponseFormat;
use sm75_core::Result;

#[test]
fn parses_responses_flat_tools_tool_choice_and_text_format() {
    let req: ResponsesRequest = serde_json::from_value(json!({
        "model": "Qwen4-35B-A3B-NVFP4",
        "instructions": "Be brief.",
        "input": [
            {"role": "developer", "content": "Follow JSON schema."},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Weather?"}]},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Shanghai\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "{\"temp\":22}"}
        ],
        "tools": [{
            "type": "function",
            "name": "get_weather",
            "description": "Lookup weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            },
            "strict": true
        }],
        "tool_choice": {"type": "function", "name": "get_weather"},
        "parallel_tool_calls": false,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "weather_out",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"temp": {"type": "integer"}},
                    "required": ["temp"]
                }
            }
        },
        "reasoning": {"effort": "none"},
        "max_output_tokens": 256,
        "store": false,
        "metadata": {"trace_id": "abc"}
    }))
    .unwrap();

    let (turns, media_items, audio_count) = parse_input_turns(req.input.as_ref()).unwrap();
    assert!(media_items.is_empty());
    assert_eq!(audio_count, 0);
    let msgs = materialize_input_messages(turns, &[], &[], 64);
    assert_eq!(msgs.len(), 4);
    assert_eq!(msgs[0].role, "system");
    assert_eq!(msgs[1].role, "user");
    assert_eq!(msgs[2].role, "assistant");
    assert_eq!(msgs[2].tool_calls.len(), 1);
    assert_eq!(msgs[3].role, "tool");
    assert_eq!(msgs[3].tool_call_id.as_deref(), Some("call_1"));

    let tools = convert_responses_tools(req.tools.as_deref()).unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].function.name, "get_weather");
    assert_eq!(
        tools[0].function.extra.get("strict"),
        Some(&Value::Bool(true))
    );
    assert_eq!(
        req.tool_choice.as_ref().unwrap().to_tool_choice_spec().unwrap(),
        ToolChoiceSpec::Function("get_weather".to_string())
    );
    let rf = req.text.as_ref().unwrap().format.as_ref().unwrap().to_response_format().unwrap();
    assert!(matches!(rf, ResponseFormat::JsonSchema { .. }));
    let (enable_thinking, effort) = req.reasoning.as_ref().unwrap().resolve();
    assert!(!enable_thinking);
    assert_eq!(effort.as_deref(), Some("none"));
    assert_eq!(req.store, Some(false));
}

#[test]
fn rejects_unsupported_tool_type_and_bad_text_format() {
    let bad_tool: ResponsesTool =
        serde_json::from_value(json!({"type": "web_search_preview"})).unwrap();
    assert!(bad_tool.to_tool_definition().is_err());

    let bad_fmt: ResponsesTextFormat =
        serde_json::from_value(json!({"type": "xml"})).unwrap();
    assert!(bad_fmt.to_response_format().is_err());
}

#[test]
fn rejects_input_image_outside_user_role() {
    let img_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
    let img_part = json!({"type": "input_image", "image_url": img_url});

    for role in ["system", "developer", "assistant"] {
        let inp: ResponsesInput = serde_json::from_value(json!([
            {"type": "message", "role": role, "content": [img_part.clone()]}
        ]))
        .unwrap();
        let err = parse_input_turns(Some(&inp)).err().expect("expected role image rejection");
        assert!(
            err.to_string().contains("input_image"),
            "unexpected error for role={role}: {err}"
        );
    }

    let fco_inp: ResponsesInput = serde_json::from_value(json!([
        {"type": "function_call_output", "call_id": "call_1", "output": [img_part.clone()]}
    ]))
    .unwrap();
    let fco_err = parse_input_turns(Some(&fco_inp))
        .err()
        .expect("expected function_call_output image rejection");
    assert!(fco_err.to_string().contains("function_call_output"));

    let user_inp: ResponsesInput = serde_json::from_value(json!([
        {"type": "message", "role": "user", "content": [img_part]}
    ]))
    .unwrap();
    let (turns, media_items, audio_count) = parse_input_turns(Some(&user_inp)).unwrap();
    assert_eq!(turns.len(), 1);
    assert_eq!(media_items.len(), 1);
    assert_eq!(audio_count, 0);
}

#[tokio::test]
async fn responses_applies_defaults_unlocks_max_output_tokens_and_guards_empty_tools() {
    use crate::executor::{EchoMockExecutor, RequestExecutor};
    use crate::protocol::DefaultGenerationParams;
    use sm75_core::{EngineHandle, EngineMetrics, KvPoolStats, Sm75Config, TokenDelta};
    use sm75_tokenizer::Sm75Tokenizer;
    use std::sync::Mutex;

    struct CaptureExec {
        inner: EchoMockExecutor,
        captured: Mutex<Vec<SamplingParams>>,
    }

    impl EngineHandle for CaptureExec {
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

    impl RequestExecutor for CaptureExec {
        fn submit(
            &self,
            req: ExecutionRequest,
        ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
            self.captured.lock().unwrap().push(req.sampling.clone());
            self.inner.submit(req)
        }
    }

    let mut cfg = Sm75Config::default();
    cfg.max_model_len = 16_384;
    cfg.normalize_and_validate().unwrap();
    let tok = Arc::new(Sm75Tokenizer::fallback_byte());
    let fake_tool = "<tool_call>\n<function=fake>\n</function>\n</tool_call>";
    let exec = Arc::new(CaptureExec {
        inner: EchoMockExecutor::new(cfg, Arc::clone(&tok)).with_scripted_output(fake_tool),
        captured: Mutex::new(Vec::new()),
    });
    let custom_gen = DefaultGenerationParams {
        temperature: 0.93,
        top_p: 0.89,
        top_k: 28,
        repetition_penalty: 1.06,
    };
    let state = Arc::new(ServerState::new(exec.clone(), tok).with_default_gen(custom_gen));

    // Nested tool preserves both outer and inner `extra` fields.
    let nested_tool: ResponsesTool = serde_json::from_value(json!({
        "type": "function",
        "cache_control": {"type": "ephemeral"},
        "function": {
            "name": "lookup",
            "parameters": {"type": "object"},
            "strict": true
        }
    }))
    .unwrap();
    let td = nested_tool.to_tool_definition().unwrap();
    assert_eq!(td.function.extra.get("strict"), Some(&json!(true)));
    assert_eq!(
        td.extra.get("cache_control"),
        Some(&json!({"type": "ephemeral"}))
    );

    let req: ResponsesRequest = serde_json::from_value(json!({
        "input": "no tools",
        "reasoning": {"effort": "none"},
        "store": false
    }))
    .unwrap();
    let resp = create_response_handler(State(state), Json(req)).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    let val: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(val["temperature"], json!(0.93_f32));
    assert_eq!(val["top_p"], json!(0.89_f32));
    assert_eq!(val["output"][0]["type"], "message");
    assert_eq!(val["output"][0]["content"][0]["text"], fake_tool);

    let caps = exec.captured.lock().unwrap();
    assert_eq!(caps.len(), 1);
    assert_eq!(caps[0].temperature, 0.93);
    assert_eq!(caps[0].top_p, 0.89);
    assert_eq!(caps[0].top_k, 28);
    assert_eq!(caps[0].repetition_penalty, 1.06);
    assert!(caps[0].max_tokens > 4096);
}

#[tokio::test]
async fn responses_capacity_unavailable_returns_503_with_retry_after() {
    use crate::executor::RequestExecutor;
    use sm75_core::{EngineHandle, EngineMetrics, KvPoolStats, Sm75Config, TokenDelta};

    struct CapFailExecutor(crate::executor::EchoMockExecutor);
    impl EngineHandle for CapFailExecutor {
        fn config(&self) -> &Sm75Config {
            self.0.config()
        }
        fn metrics(&self) -> Arc<EngineMetrics> {
            self.0.metrics()
        }
        fn kv_stats(&self) -> KvPoolStats {
            self.0.kv_stats()
        }
        fn is_ready(&self) -> bool {
            true
        }
    }
    impl RequestExecutor for CapFailExecutor {
        fn submit(
            &self,
            _req: ExecutionRequest,
        ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
            Err(Sm75Error::CapacityUnavailable("SSD slots busy".to_string()))
        }
    }

    let prep = map_prepare_error(Sm75Error::CapacityUnavailable("staging full".to_string()));
    assert_eq!(prep.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(prep.headers().get(axum::http::header::RETRY_AFTER).unwrap(), "1");

    let cfg = Sm75Config::default();
    let tok = Arc::new(sm75_tokenizer::Sm75Tokenizer::fallback_byte());
    let exec = Arc::new(CapFailExecutor(crate::executor::EchoMockExecutor::new(
        cfg,
        Arc::clone(&tok),
    )));
    let state = Arc::new(ServerState::new(exec, tok));
    let req: ResponsesRequest = serde_json::from_value(json!({
        "input": "hi",
        "store": false
    }))
    .unwrap();
    let resp = create_response_handler(State(state), Json(req)).await;
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(resp.headers().get(axum::http::header::RETRY_AFTER).unwrap(), "1");
}
