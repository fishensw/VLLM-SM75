use super::completions::{estimate_chat_prompt_bytes, BLOCKING_ENCODE_THRESHOLD_BYTES};
use super::telemetry::{push_prom_u64_if_absent, read_pstate_status_from_path};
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
    for arch in [
        ModelArch::Qwen4Moe35BA3B,
        ModelArch::Qwen38Dense27B,
        ModelArch::MuseGlimmer15_30B,
    ] {
        let got = encode_chat_prompt(&state, arch, large_msgs.clone(), opts.clone())
            .await
            .unwrap();
        let exp = match arch {
            ModelArch::Qwen4Moe35BA3B => {
                Qwen4ChatEncoder::new(&tok).encode(&large_msgs, &opts).unwrap()
            }
            ModelArch::Qwen38Dense27B => state.template.encode(&tok, &large_msgs, &opts).unwrap(),
            ModelArch::MuseGlimmer15_30B => MuseGlimmerChatTemplate::new()
                .encode(&tok, &large_msgs, &opts)
                .unwrap(),
        };
        assert_eq!(got.token_ids, exp.token_ids);
        assert_eq!(got.vision_token_positions, exp.vision_token_positions);
    }

    // Verify Muse response_format JSON schema injection, <think> guard, arch label, and control stripping.
    assert_eq!(arch_label(ModelArch::MuseGlimmer15_30B), "muse_glimmer_1_5_30b");
    let muse_tok = Arc::new(Sm75Tokenizer::fallback_muse());
    let muse_sp = muse_tok.special_tokens();
    assert!(!is_stripped_control_token(muse_sp, 0));
    assert!(!is_stripped_control_token(muse_sp, sm75_tokenizer::MUSE_EOT_ID));
    assert!(!is_stripped_control_token(muse_sp, sm75_tokenizer::MUSE_ATEM_EOT_ID));
    assert!(is_stripped_control_token(muse_sp, sm75_tokenizer::MUSE_BOS_ID));
    assert!(is_stripped_control_token(muse_sp, sm75_tokenizer::MUSE_IMAGE_START_ID));
    assert!(is_stripped_control_token(muse_sp, sm75_tokenizer::MUSE_IMAGE_END_ID));
    assert!(is_stripped_control_token(muse_sp, sm75_tokenizer::MUSE_IMAGE_ID));
    assert_eq!(
        muse_sp.default_stop_token_ids(),
        vec![sm75_tokenizer::MUSE_EOT_ID, sm75_tokenizer::MUSE_ATEM_EOT_ID]
    );

    // Verify prompt_tail_is_muse_content detects trailing `<|message|>` (sp.msg_sep) only for Muse.
    let hf_msg_sep_json = r#"{
        "added_tokens": [
            {"id": 200000, "content": "<|begin_of_text|>", "special": true},
            {"id": 200001, "content": "<|eot|>", "special": true},
            {"id": 200002, "content": "<|start|>", "special": true},
            {"id": 200003, "content": "<|message|>", "special": true},
            {"id": 200008, "content": "<|end_of_text|>", "special": true},
            {"id": 200080, "content": "<|image_start|>", "special": true},
            {"id": 200081, "content": "<|image_end|>", "special": true},
            {"id": 200092, "content": "<|patch|>", "special": true}
        ],
        "model": {"vocab": {"a": 1}, "merges": []}
    }"#;
    let muse_sp_tok = Sm75Tokenizer::from_tokenizer_json_str(hf_msg_sep_json).unwrap();
    assert_eq!(muse_sp_tok.special_tokens().msg_sep, Some(200_003));
    assert!(prompt_tail_is_muse_content(
        ModelArch::MuseGlimmer15_30B,
        &[200_002, 1, 200_003],
        &muse_sp_tok
    ));
    assert!(!prompt_tail_is_muse_content(
        ModelArch::MuseGlimmer15_30B,
        &[200_002, 1],
        &muse_sp_tok
    ));
    assert!(!prompt_tail_is_muse_content(
        ModelArch::Qwen4Moe35BA3B,
        &[200_002, 1, 200_003],
        &muse_sp_tok
    ));

    let muse_cfg = sm75_core::Sm75Config {
        arch: ModelArch::MuseGlimmer15_30B,
        ..Default::default()
    };
    let muse_exec = Arc::new(crate::executor::EchoMockExecutor::new(
        muse_cfg,
        Arc::clone(&muse_tok),
    ));
    let muse_state = Arc::new(ServerState::new(muse_exec, Arc::clone(&muse_tok)));
    assert_eq!(muse_state.parser_kind, ParserKind::MuseGlimmer);

    let rf_json = serde_json::json!({
        "type": "json_schema",
        "json_schema": {
            "name": "out",
            "schema": {"type": "object", "properties": {"answer": {"type": "string"}}}
        }
    });
    let muse_opts = ChatEncodingOptions {
        reasoning_effort: Some("medium".to_string()),
        ..Default::default()
    };
    let mm_msgs = vec![ChatMessage::user_parts(vec![
        ContentPart::Text("describe".to_string()),
        ContentPart::Image {
            num_visual_tokens: 3,
        },
    ])];
    let muse_enc = encode_chat_prompt_with_response_format(
        &muse_state,
        ModelArch::MuseGlimmer15_30B,
        mm_msgs,
        muse_opts,
        Some(rf_json),
    )
    .await
    .unwrap();
    assert!(!prompt_tail_opened_think(&muse_enc.token_ids, &muse_tok));
    assert_eq!(muse_enc.image_count, 1);
    assert_eq!(muse_enc.vision_token_positions.len(), 3);
    for &pos in &muse_enc.vision_token_positions {
        assert_eq!(muse_enc.token_ids[pos as usize], sm75_tokenizer::MUSE_IMAGE_ID);
    }
    let muse_decoded = muse_tok.decode(&muse_enc.token_ids, false);
    assert!(muse_decoded.contains("Reasoning strength: 32."));
    assert!(muse_decoded.contains("adhere to the following json schema"));
    assert!(muse_decoded.ends_with("<|start|>assistant"));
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
async fn c107_health_ssd_flag_7_ssd_metrics_dedup_capacity_503_and_penalties() {
    use sm75_core::{EngineHandle, Sm75Config};
    use std::collections::HashSet;
    use std::sync::Mutex;

    struct C107SpyExecutor {
        inner: crate::executor::EchoMockExecutor,
        ssd: SsdKvTelemetrySnapshot,
        fail_capacity: bool,
        captured: Mutex<Vec<SamplingParams>>,
    }

    impl EngineHandle for C107SpyExecutor {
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

    impl RequestExecutor for C107SpyExecutor {
        fn submit(
            &self,
            req: ExecutionRequest,
        ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
            if self.fail_capacity {
                return Err(Sm75Error::CapacityUnavailable(
                    "SSD staging full".to_string(),
                ));
            }
            self.captured.lock().unwrap().push(req.sampling.clone());
            self.inner.submit(req)
        }
        fn ssd_kv_telemetry(&self) -> Option<SsdKvTelemetrySnapshot> {
            Some(self.ssd)
        }
    }

    let mut cfg = Sm75Config::default();
    cfg.served_model_name = "Qwen4-SSD-Test".to_string();
    cfg.api_key = None;
    cfg.ssd_cache.ssd_cache_dir = Some("/tmp/sm75-ssd-v5-test".to_string());
    cfg.ssd_cache.ssd_cache_max_gb = 128;
    cfg.normalize_and_validate().unwrap();

    let ssd = SsdKvTelemetrySnapshot {
        used_bytes: 1_073_741_824,
        quota_bytes: 137_438_953_472,
        restore_bytes_total: 536_870_912,
        last_restore_mib_per_s: 2134.5,
        hit_tokens_total: 131_072,
        skipped_quota_total: 2,
        d2_defer_timeouts_total: 1,
    };
    let tok = Arc::new(Sm75Tokenizer::fallback_byte());
    let exec = Arc::new(C107SpyExecutor {
        inner: crate::executor::EchoMockExecutor::new(cfg.clone(), Arc::clone(&tok))
            .with_scripted_output("ok"),
        ssd,
        fail_capacity: false,
        captured: Mutex::new(Vec::new()),
    });
    let state = Arc::new(ServerState::new(exec.clone(), Arc::clone(&tok)));
    let addr = spawn_routes_test_server(state).await;

    // 1. /health surfaces ssd_cache_enabled = true.
    let (st_h, _, body_h) = http_call(addr, "GET", "/health", &[], None).await;
    assert_eq!(st_h, 200);
    let h: HealthResponse = serde_json::from_str(&body_h).unwrap();
    assert_eq!(h.ssd_cache_enabled, Some(true));

    // 2. /metrics exports all 7 L3 V5 SSD metrics with zero duplicate # TYPE headers.
    let (st_m, _, body_m) = http_call(addr, "GET", "/metrics", &[], None).await;
    assert_eq!(st_m, 200);
    let mut seen_types = HashSet::new();
    for line in body_m.lines() {
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let name = rest.split_whitespace().next().unwrap();
            assert!(seen_types.insert(name), "duplicate # TYPE header: {name}");
        }
    }
    for (metric_name, expected_val) in [
        ("sm75_ssd_kv_used_bytes", "1073741824"),
        ("sm75_ssd_kv_quota_bytes", "137438953472"),
        ("sm75_ssd_kv_restore_bytes_total", "536870912"),
        ("sm75_ssd_kv_restore_mib_per_s", "2134.500"),
        ("sm75_ssd_kv_hit_tokens_total", "131072"),
        ("sm75_ssd_kv_skipped_quota_total", "2"),
        ("sm75_ssd_kv_d2_defer_timeouts_total", "1"),
    ] {
        let line = format!(
            "{metric_name}{{engine=\"0\",model_name=\"Qwen4-SSD-Test\"}} {expected_val}"
        );
        assert!(
            body_m.contains(&line),
            "missing expected SSD metric line {line:?}"
        );
    }

    // Verify duplicate-header guard skips re-emission when # TYPE already exists.
    let mut pre_seeded = "# TYPE sm75_ssd_kv_used_bytes gauge\n".to_string();
    push_prom_u64_if_absent(
        &mut pre_seeded,
        "sm75_ssd_kv_used_bytes",
        "gauge",
        "dup check",
        "Qwen4-SSD-Test",
        999,
    );
    assert_eq!(pre_seeded.matches("# TYPE sm75_ssd_kv_used_bytes ").count(), 1);

    // 3. Valid additive penalties return 200 and never pollute repetition_penalty; invalid -> 400.
    let valid_pen = serde_json::json!({
        "model": "Qwen4-SSD-Test",
        "stream": false,
        "frequency_penalty": 0.6,
        "presence_penalty": -0.4,
        "repetition_penalty": 1.12,
        "messages": [{"role": "user", "content": "hi"}]
    })
    .to_string();
    let (st_vp, _, _) =
        http_call(addr, "POST", "/v1/chat/completions", &[], Some(&valid_pen)).await;
    assert_eq!(st_vp, 200);
    assert_eq!(exec.captured.lock().unwrap()[0].repetition_penalty, 1.12);

    let bad_pen = serde_json::json!({
        "model": "Qwen4-SSD-Test",
        "stream": false,
        "frequency_penalty": 3.0,
        "messages": [{"role": "user", "content": "hi"}]
    })
    .to_string();
    let (st_bp, _, body_bp) =
        http_call(addr, "POST", "/v1/chat/completions", &[], Some(&bad_pen)).await;
    assert_eq!(st_bp, 400);
    assert!(body_bp.contains("frequency_penalty"));

    let bad_cmpl_pen = serde_json::json!({
        "model": "Qwen4-SSD-Test",
        "prompt": "hi",
        "presence_penalty": -2.5
    })
    .to_string();
    let (st_bcp, _, body_bcp) =
        http_call(addr, "POST", "/v1/completions", &[], Some(&bad_cmpl_pen)).await;
    assert_eq!(st_bcp, 400);
    assert!(body_bcp.contains("presence_penalty"));

    // 4. CapacityUnavailable surfaces HTTP 503 + Retry-After header (never 500).
    let cap_exec = Arc::new(C107SpyExecutor {
        inner: crate::executor::EchoMockExecutor::new(cfg, Arc::clone(&tok)),
        ssd,
        fail_capacity: true,
        captured: Mutex::new(Vec::new()),
    });
    let cap_state = Arc::new(ServerState::new(cap_exec, tok));
    let cap_addr = spawn_routes_test_server(cap_state).await;

    let ok_chat = serde_json::json!({
        "model": "Qwen4-SSD-Test",
        "stream": false,
        "messages": [{"role": "user", "content": "hi"}]
    })
    .to_string();
    let (st_c1, head_c1, body_c1) =
        http_call(cap_addr, "POST", "/v1/chat/completions", &[], Some(&ok_chat)).await;
    assert_eq!(st_c1, 503, "body: {body_c1}");
    assert!(head_c1.to_ascii_lowercase().contains("retry-after: 1"));
    assert!(body_c1.contains("capacity_unavailable"));

    let ok_cmpl = serde_json::json!({
        "model": "Qwen4-SSD-Test",
        "prompt": "hi",
        "stream": false
    })
    .to_string();
    let (st_c2, head_c2, body_c2) =
        http_call(cap_addr, "POST", "/v1/completions", &[], Some(&ok_cmpl)).await;
    assert_eq!(st_c2, 503, "body: {body_c2}");
    assert!(head_c2.to_ascii_lowercase().contains("retry-after: 1"));
    assert!(body_c2.contains("capacity_unavailable"));
}
