//! Deterministic, CPU-only Anthropic `/v1/messages` compatibility and 3-layer streaming
//! parser protection test suite for `sm75-server` (v0.2.2-beta7 / B7-N8).
//!
//! Covers:
//! 1. Thinking block HMAC-SHA256 `signature` & streaming `signature_delta` invariants.
//! 2. Multi-turn round-trip with `SM75_STRICT_THINKING_SIGNATURE` enforcement.
//! 3. `output_config.effort`, `budget_tokens` -> effort mapping, and assistant prefill.
//! 4. Uncached `input_tokens = prompt_tokens - cache_read_input_tokens` (zero double counting),
//!    `stop_reason` priority (`length` -> `"max_tokens"` over `has_tool_use`), `request-id: req_*`,
//!    `x-accel-buffering: no`, and Anthropic 401/400 JSON error envelopes.
//! 5. 3-layer premature streaming parser protection:
//!    - `with_thinking_parsing(false)` literal `<think>` pass-through
//!    - Inline backticks & fenced code blocks in both `push_text` and `push_token` modes
//!    - Nested `</function>` / `</parameter>` preservation in XML tool calls
//!    - `StopSequenceHoldback` zero-leak prefix buffering and clean EOF flush

use serde_json::{json, Value};
use sm75_core::{
    EngineHandle, EngineMetrics, KvPoolStats, Result, Sm75Config, TokenDelta,
};
use sm75_server::anthropic::{
    derive_thinking_signature_key, prepare_anthropic_prompt, sign_thinking_block,
    verify_thinking_signature, AnthropicMessagesRequest, AnthropicMessagesResponse,
    ENV_STRICT_THINKING_SIGNATURE, THINKING_SIGNATURE_HEADER,
};
use sm75_server::anthropic_stream::map_anthropic_stop_reason;
use sm75_server::executor::{estimate_kv_stats, EchoMockExecutor, ExecutionRequest, RequestExecutor};
use sm75_server::openai_stream::StopSequenceHoldback;
use sm75_server::{
    build_router, AnthropicContentBlockOut, ParserKind, ServerState, Sm75Tokenizer,
};
use sm75_tokenizer::{StreamOutputParser, ToolDefinition, ToolFunctionSpec};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, OnceLock};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;

/// Global mutex serializing tests that mutate process-wide `SM75_STRICT_THINKING_SIGNATURE`.
fn strict_env_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

struct EnvVarGuard {
    key: &'static str,
    prev: Option<String>,
}

impl EnvVarGuard {
    fn set(key: &'static str, val: &str) -> Self {
        let prev = std::env::var(key).ok();
        std::env::set_var(key, val);
        Self { key, prev }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        match &self.prev {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

/// Minimal standard Base64 decoder (zero external crate dependency) to inspect raw signature bytes.
fn decode_base64_standard(input: &str) -> Option<Vec<u8>> {
    let bytes = input.as_bytes();
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return None;
    }
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for (idx, chunk) in bytes.chunks_exact(4).enumerate() {
        let is_last = (idx + 1) * 4 == bytes.len();
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        if chunk[2] == b'=' {
            if !is_last || chunk[3] != b'=' {
                return None;
            }
            out.push((a << 2) | (b >> 4));
        } else if chunk[3] == b'=' {
            if !is_last {
                return None;
            }
            let c = val(chunk[2])?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        } else {
            let c = val(chunk[2])?;
            let d = val(chunk[3])?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
            out.push((c << 6) | d);
        }
    }
    Some(out)
}

/// Deterministic mock executor allowing explicit control over streamed chunks, `prompt_tokens`,
/// `cached_tokens`, and `finish_reason`.
struct ScriptedAnthropicExecutor {
    config: Sm75Config,
    metrics: Arc<EngineMetrics>,
    kv_stats: KvPoolStats,
    tokenizer: Arc<Sm75Tokenizer>,
    chunks: Vec<String>,
    prompt_tokens_override: Option<u32>,
    cached_tokens: u32,
    finish_reason: String,
}

impl ScriptedAnthropicExecutor {
    fn new(config: Sm75Config, tokenizer: Arc<Sm75Tokenizer>, chunks: Vec<String>) -> Self {
        let kv_stats = estimate_kv_stats(&config);
        Self {
            config,
            metrics: Arc::new(EngineMetrics::default()),
            kv_stats,
            tokenizer,
            chunks,
            prompt_tokens_override: None,
            cached_tokens: 0,
            finish_reason: "stop".to_string(),
        }
    }

    fn with_usage(mut self, prompt_tokens: u32, cached_tokens: u32) -> Self {
        self.prompt_tokens_override = Some(prompt_tokens);
        self.cached_tokens = cached_tokens;
        self
    }

    fn with_finish_reason(mut self, reason: impl Into<String>) -> Self {
        self.finish_reason = reason.into();
        self
    }
}

impl EngineHandle for ScriptedAnthropicExecutor {
    fn config(&self) -> &Sm75Config {
        &self.config
    }

    fn metrics(&self) -> Arc<EngineMetrics> {
        Arc::clone(&self.metrics)
    }

    fn kv_stats(&self) -> KvPoolStats {
        self.kv_stats.clone()
    }

    fn is_ready(&self) -> bool {
        true
    }
}

impl RequestExecutor for ScriptedAnthropicExecutor {
    fn submit(&self, req: ExecutionRequest) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
        let (tx, rx) = mpsc::unbounded_channel();
        let prompt_tokens = self
            .prompt_tokens_override
            .unwrap_or(req.prompt_token_ids.len() as u32);
        let cached_tokens = self.cached_tokens;
        let finish_reason = self.finish_reason.clone();
        let chunks = self.chunks.clone();
        let tok = Arc::clone(&self.tokenizer);
        let req_id = req.request_id;

        tokio::spawn(async move {
            let mut total_out = 0u32;
            let last_idx = chunks.len().saturating_sub(1);
            for (idx, piece) in chunks.into_iter().enumerate() {
                let ids = tok.encode(&piece, true);
                total_out += ids.len() as u32;
                let is_last = idx == last_idx;
                let _ = tx.send(TokenDelta {
                    seq_id: 1,
                    request_id: req_id.clone(),
                    token_ids: ids,
                    finished: is_last,
                    finish_reason: is_last.then(|| finish_reason.clone()),
                    prompt_tokens,
                    completion_tokens: total_out,
                    cached_tokens,
                    token_logprobs: Vec::new(),
                });
            }
        });

        Ok(rx)
    }
}

async fn spawn_test_server(state: Arc<ServerState>) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });
    addr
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
    (status, head, String::from_utf8_lossy(&body_bytes).to_string())
}

fn find_header<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    let lower_target = name.to_ascii_lowercase();
    for line in head.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().to_ascii_lowercase() == lower_target {
                return Some(v.trim());
            }
        }
    }
    None
}

fn parse_sse_events(body: &str) -> Vec<(String, Value)> {
    let mut events = Vec::new();
    let mut cur_event: Option<String> = None;
    let mut cur_data: Vec<String> = Vec::new();

    for raw_line in body.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            if !cur_data.is_empty() {
                let data_str = cur_data.join("\n");
                if let Ok(val) = serde_json::from_str::<Value>(&data_str) {
                    events.push((cur_event.clone().unwrap_or_default(), val));
                }
            }
            cur_event = None;
            cur_data.clear();
            continue;
        }
        if let Some(ev) = line.strip_prefix("event:") {
            cur_event = Some(ev.trim().to_string());
        } else if let Some(d) = line.strip_prefix("data:") {
            cur_data.push(d.trim().to_string());
        }
    }
    if !cur_data.is_empty() {
        let data_str = cur_data.join("\n");
        if let Ok(val) = serde_json::from_str::<Value>(&data_str) {
            events.push((cur_event.unwrap_or_default(), val));
        }
    }
    events
}

#[test]
fn thinking_signature_format_header_and_tamper_rejection() {
    assert_eq!(THINKING_SIGNATURE_HEADER, *b"SM75\x01\0\0\0");

    let key = derive_thinking_signature_key(Some("test-signing-api-key"));
    let other_key = derive_thinking_signature_key(Some("different-signing-api-key"));
    let thinking = "Step 1: inspect graph invariants.\nStep 2: emit concise answer.";

    let sig = sign_thinking_block(&key, thinking);
    assert_eq!(sig.len(), 56, "40 raw bytes must Base64-encode to 56 chars");
    let decoded = decode_base64_standard(&sig).expect("signature must be valid standard Base64");
    assert_eq!(decoded.len(), 40);
    assert_eq!(&decoded[..8], &THINKING_SIGNATURE_HEADER);

    assert!(verify_thinking_signature(&key, thinking, &sig));
    assert!(!verify_thinking_signature(&key, "tampered thinking", &sig));
    assert!(!verify_thinking_signature(&other_key, thinking, &sig));

    let mut tampered = sig.clone();
    let replacement = if tampered.ends_with('A') { 'B' } else { 'A' };
    tampered.pop();
    tampered.push(replacement);
    assert!(!verify_thinking_signature(&key, thinking, &tampered));
}

#[tokio::test]
async fn non_streaming_messages_emits_signed_thinking_and_omits_whitespace_only() {
    let sig_key = [0x42u8; 32];
    let mut cfg = Sm75Config::default();
    cfg.served_model_name = "Qwen4-Test".to_string();
    cfg.api_key = None;
    cfg.normalize_and_validate().unwrap();
    let tok = Arc::new(Sm75Tokenizer::fallback_byte());

    // 1. Non-empty thinking block -> emitted with valid non-empty cryptographic signature.
    let exec = Arc::new(ScriptedAnthropicExecutor::new(
        cfg.clone(),
        Arc::clone(&tok),
        vec!["Analyzing carefully.</think>Final answer.".to_string()],
    ));
    let state = Arc::new(ServerState::new(exec, Arc::clone(&tok)).with_thinking_sig_key(sig_key));
    let addr = spawn_test_server(state).await;

    let body = json!({
        "model": "Qwen4-Test",
        "max_tokens": 128,
        "thinking": {"type": "enabled", "budget_tokens": 2048},
        "messages": [{"role": "user", "content": "Solve 2+2"}]
    })
    .to_string();
    let (status, head, resp_body) =
        send_raw_http(addr, "POST", "/v1/messages", &[], Some(&body)).await;
    assert_eq!(status, 200, "body: {resp_body}");
    let req_id = find_header(&head, "request-id").expect("request-id header required");
    assert!(req_id.starts_with("req_"), "unexpected request-id: {req_id}");

    let parsed: AnthropicMessagesResponse = serde_json::from_str(&resp_body).unwrap();
    assert_eq!(parsed.content.len(), 2);
    match &parsed.content[0] {
        AnthropicContentBlockOut::Thinking {
            thinking,
            signature,
        } => {
            assert_eq!(thinking, "Analyzing carefully.");
            assert_eq!(signature.len(), 56);
            assert!(verify_thinking_signature(&sig_key, thinking, signature));
        }
        other => panic!("expected thinking block first, got {other:?}"),
    }
    match &parsed.content[1] {
        AnthropicContentBlockOut::Text { text } => assert_eq!(text, "Final answer."),
        other => panic!("expected text block second, got {other:?}"),
    }

    // 2. Whitespace-only thinking block -> omitted cleanly from `content`.
    let exec_ws = Arc::new(ScriptedAnthropicExecutor::new(
        cfg,
        Arc::clone(&tok),
        vec!["   \n\t  </think>Plain text only.".to_string()],
    ));
    let state_ws = Arc::new(ServerState::new(exec_ws, tok).with_thinking_sig_key(sig_key));
    let addr_ws = spawn_test_server(state_ws).await;
    let (st_ws, _, body_ws) =
        send_raw_http(addr_ws, "POST", "/v1/messages", &[], Some(&body)).await;
    assert_eq!(st_ws, 200, "body: {body_ws}");
    let parsed_ws: AnthropicMessagesResponse = serde_json::from_str(&body_ws).unwrap();
    assert_eq!(parsed_ws.content.len(), 1);
    assert!(
        matches!(&parsed_ws.content[0], AnthropicContentBlockOut::Text { text } if text == "Plain text only."),
        "whitespace-only thinking must be omitted, got {:?}",
        parsed_ws.content
    );
}

#[tokio::test]
async fn streaming_messages_emits_message_start_signature_delta_and_headers() {
    let sig_key = [0x7Au8; 32];
    let mut cfg = Sm75Config::default();
    cfg.served_model_name = "Qwen4-Stream".to_string();
    cfg.api_key = None;
    cfg.normalize_and_validate().unwrap();
    let tok = Arc::new(Sm75Tokenizer::fallback_byte());

    let exec = Arc::new(
        ScriptedAnthropicExecutor::new(
            cfg,
            Arc::clone(&tok),
            vec![
                "First thought ".to_string(),
                "and second thought.".to_string(),
                "</think>".to_string(),
                "Visible answer.".to_string(),
            ],
        )
        .with_usage(200, 120),
    );
    let state = Arc::new(ServerState::new(exec, tok).with_thinking_sig_key(sig_key));
    let addr = spawn_test_server(state).await;

    let body = json!({
        "model": "Qwen4-Stream",
        "max_tokens": 128,
        "stream": true,
        "thinking": {"type": "enabled", "budget_tokens": 4096},
        "messages": [{"role": "user", "content": "Explain streaming signatures"}]
    })
    .to_string();

    let (status, head, sse_body) =
        send_raw_http(addr, "POST", "/v1/messages", &[], Some(&body)).await;
    assert_eq!(status, 200, "sse_body: {sse_body}");
    assert!(
        find_header(&head, "request-id")
            .is_some_and(|v| v.starts_with("req_")),
        "missing req_* request-id header: {head}"
    );
    assert_eq!(
        find_header(&head, "x-accel-buffering"),
        Some("no"),
        "SSE response must set x-accel-buffering: no"
    );

    let events = parse_sse_events(&sse_body);
    assert!(!events.is_empty(), "expected SSE events");
    assert_eq!(
        events[0].0, "message_start",
        "message_start must be the very first SSE event"
    );
    // Verify uncached input_tokens = 200 - 120 = 80 in message_start (zero double counting).
    assert_eq!(events[0].1["message"]["usage"]["input_tokens"], json!(80));
    assert_eq!(
        events[0].1["message"]["usage"]["cache_read_input_tokens"],
        json!(120)
    );

    // Find thinking block start, thinking_delta chunks, signature_delta, and immediately following stop.
    let think_start_pos = events
        .iter()
        .position(|(ev, v)| {
            ev == "content_block_start" && v["content_block"]["type"] == json!("thinking")
        })
        .expect("missing thinking content_block_start");
    let think_idx = events[think_start_pos].1["index"].as_u64().unwrap();
    assert_eq!(
        events[think_start_pos].1["content_block"]["signature"],
        json!(""),
        "thinking content_block_start must initialize empty signature string"
    );

    let think_stop_pos = events
        .iter()
        .position(|(ev, v)| ev == "content_block_stop" && v["index"] == json!(think_idx))
        .expect("missing thinking content_block_stop");
    assert!(think_stop_pos > think_start_pos + 1);

    let sig_pos = think_stop_pos - 1;
    assert_eq!(events[sig_pos].0, "content_block_delta");
    assert_eq!(events[sig_pos].1["index"], json!(think_idx));
    assert_eq!(events[sig_pos].1["delta"]["type"], json!("signature_delta"));
    let streamed_sig = events[sig_pos].1["delta"]["signature"]
        .as_str()
        .expect("signature_delta.signature must be string");

    let mut concatenated_thinking = String::new();
    for (ev, v) in &events[think_start_pos + 1..sig_pos] {
        if ev == "content_block_delta"
            && v["index"] == json!(think_idx)
            && v["delta"]["type"] == json!("thinking_delta")
        {
            concatenated_thinking.push_str(v["delta"]["thinking"].as_str().unwrap_or(""));
        }
    }
    assert_eq!(concatenated_thinking, "First thought and second thought.");
    assert!(
        verify_thinking_signature(&sig_key, &concatenated_thinking, streamed_sig),
        "signature_delta must cryptographically verify against concatenated thinking_delta text"
    );
}

#[tokio::test]
async fn strict_thinking_signature_multiturn_roundtrip_and_rejection() {
    let _guard = strict_env_lock().lock().unwrap();
    let _env = EnvVarGuard::set(ENV_STRICT_THINKING_SIGNATURE, "1");

    let sig_key = [0x99u8; 32];
    let mut cfg = Sm75Config::default();
    cfg.served_model_name = "Qwen4-Strict".to_string();
    cfg.api_key = None;
    cfg.normalize_and_validate().unwrap();
    let tok = Arc::new(Sm75Tokenizer::fallback_byte());

    let exec = Arc::new(ScriptedAnthropicExecutor::new(
        cfg,
        Arc::clone(&tok),
        vec!["Second turn reply.".to_string()],
    ));
    let state = Arc::new(ServerState::new(exec, tok).with_thinking_sig_key(sig_key));
    let addr = spawn_test_server(state).await;

    let prior_thinking = "Prior verified reasoning.";
    let valid_sig = sign_thinking_block(&sig_key, prior_thinking);

    // 1. Valid signed multi-turn request succeeds with 200.
    let valid_req = json!({
        "model": "Qwen4-Strict",
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": "Turn 1"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": prior_thinking, "signature": valid_sig},
                    {"type": "text", "text": "Turn 1 answer"}
                ]
            },
            {"role": "user", "content": "Turn 2"}
        ]
    })
    .to_string();
    let (st_ok, _, body_ok) =
        send_raw_http(addr, "POST", "/v1/messages", &[], Some(&valid_req)).await;
    assert_eq!(st_ok, 200, "valid signature must succeed: {body_ok}");

    // 2. Tampered signature under SM75_STRICT_THINKING_SIGNATURE=1 fails with 400 invalid_request_error.
    let bad_req = json!({
        "model": "Qwen4-Strict",
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": "Turn 1"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Tampered text", "signature": valid_sig},
                    {"type": "text", "text": "Turn 1 answer"}
                ]
            },
            {"role": "user", "content": "Turn 2"}
        ]
    })
    .to_string();
    let (st_bad, head_bad, body_bad) =
        send_raw_http(addr, "POST", "/v1/messages", &[], Some(&bad_req)).await;
    assert_eq!(st_bad, 400, "tampered signature must return 400: {body_bad}");
    assert!(find_header(&head_bad, "request-id").is_some_and(|v| v.starts_with("req_")));
    let err_json: Value = serde_json::from_str(&body_bad).unwrap();
    assert_eq!(err_json["type"], json!("error"));
    assert_eq!(err_json["error"]["type"], json!("invalid_request_error"));
}

#[tokio::test]
async fn output_config_effort_budget_mapping_and_assistant_prefill() {
    let mut cfg = Sm75Config::default();
    cfg.served_model_name = "Qwen4-Effort".to_string();
    cfg.api_key = None;
    cfg.normalize_and_validate().unwrap();
    let tok = Arc::new(Sm75Tokenizer::fallback_byte());
    let exec = Arc::new(EchoMockExecutor::new(cfg, Arc::clone(&tok)));
    let state = Arc::new(ServerState::new(exec, Arc::clone(&tok)));

    // 1. output_config: { effort: "max" } -> reasoning_effort == Some("xhigh")
    let req_max: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "Qwen4-Effort",
        "max_tokens": 128,
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "output_config": {"effort": "max"},
        "messages": [{"role": "user", "content": "Deep analysis"}]
    }))
    .unwrap();
    let prep_max = prepare_anthropic_prompt(&state, &req_max).await.unwrap();
    assert_eq!(prep_max.reasoning_effort.as_deref(), Some("xhigh"));

    // 2. budget_tokens -> effort mapping when output_config is omitted
    for (budget, expected_effort) in [
        (1024u32, "low"),
        (4096u32, "medium"),
        (16_384u32, "high"),
        (32_768u32, "xhigh"),
    ] {
        let req_b: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "Qwen4-Effort",
            "max_tokens": 128,
            "thinking": {"type": "enabled", "budget_tokens": budget},
            "messages": [{"role": "user", "content": "Budget check"}]
        }))
        .unwrap();
        let prep_b = prepare_anthropic_prompt(&state, &req_b).await.unwrap();
        assert_eq!(
            prep_b.reasoning_effort.as_deref(),
            Some(expected_effort),
            "budget {budget} should map to effort {expected_effort}"
        );
    }

    // 3. Assistant prefill appends trailing assistant prefix directly onto open generation prompt
    let req_base: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "Qwen4-Effort",
        "max_tokens": 128,
        "messages": [{"role": "user", "content": "Return JSON"}]
    }))
    .unwrap();
    let req_prefill: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "Qwen4-Effort",
        "max_tokens": 128,
        "messages": [
            {"role": "user", "content": "Return JSON"},
            {"role": "assistant", "content": "{\"status\":\""}
        ]
    }))
    .unwrap();
    let prep_base = prepare_anthropic_prompt(&state, &req_base).await.unwrap();
    let prep_prefill = prepare_anthropic_prompt(&state, &req_prefill).await.unwrap();
    assert!(
        prep_prefill.prompt_token_ids.len() > prep_base.prompt_token_ids.len(),
        "assistant prefill must extend the open generation prompt"
    );
    let decoded_prefill = tok.decode(&prep_prefill.prompt_token_ids, false);
    assert!(
        decoded_prefill.ends_with("{\"status\":\""),
        "assistant prefill text must appear at the exact tail of the prompt, got tail: {:?}",
        &decoded_prefill[decoded_prefill.len().saturating_sub(48)..]
    );
}

#[tokio::test]
async fn usage_no_double_count_stop_reason_priority_and_error_envelopes() {
    // Unit check: length -> max_tokens strictly overrides has_tool_use.
    assert_eq!(map_anthropic_stop_reason(true, "length"), "max_tokens");
    assert_eq!(map_anthropic_stop_reason(true, "max_tokens"), "max_tokens");
    assert_eq!(map_anthropic_stop_reason(true, "stop"), "tool_use");
    assert_eq!(map_anthropic_stop_reason(false, "stop"), "end_turn");

    let mut cfg = Sm75Config::default();
    cfg.served_model_name = "Qwen4-Usage".to_string();
    cfg.api_key = Some("secret-anthropic-key".to_string());
    cfg.normalize_and_validate().unwrap();
    let tok = Arc::new(Sm75Tokenizer::fallback_byte());

    // Emit a tool call AND finish_reason="length" with prompt_tokens=300, cached_tokens=220.
    let tool_out = "<tool_call>\n{\"name\":\"get_time\",\"arguments\":{\"tz\":\"UTC\"}}\n</tool_call>";
    let exec = Arc::new(
        ScriptedAnthropicExecutor::new(cfg, Arc::clone(&tok), vec![tool_out.to_string()])
            .with_usage(300, 220)
            .with_finish_reason("length"),
    );
    let state = Arc::new(ServerState::new(exec, tok));
    let addr = spawn_test_server(state).await;

    // 1. Missing API key -> 401 Anthropic JSON error envelope + req_* request-id.
    let valid_body = json!({
        "model": "Qwen4-Usage",
        "max_tokens": 64,
        "tools": [{
            "name": "get_time",
            "description": "Get time",
            "input_schema": {"type": "object", "properties": {"tz": {"type": "string"}}}
        }],
        "messages": [{"role": "user", "content": "What time is it?"}]
    })
    .to_string();
    let (st_401, head_401, body_401) =
        send_raw_http(addr, "POST", "/v1/messages", &[], Some(&valid_body)).await;
    assert_eq!(st_401, 401);
    assert!(find_header(&head_401, "request-id").is_some_and(|v| v.starts_with("req_")));
    let err_401: Value = serde_json::from_str(&body_401).unwrap();
    assert_eq!(err_401["type"], json!("error"));
    assert_eq!(err_401["error"]["type"], json!("authentication_error"));

    // 2. Invalid JSON with valid x-api-key -> 400 Anthropic JSON error envelope.
    let (st_400, head_400, body_400) = send_raw_http(
        addr,
        "POST",
        "/v1/messages",
        &[("x-api-key", "secret-anthropic-key")],
        Some("{invalid-json"),
    )
    .await;
    assert_eq!(st_400, 400);
    assert!(find_header(&head_400, "request-id").is_some_and(|v| v.starts_with("req_")));
    let err_400: Value = serde_json::from_str(&body_400).unwrap();
    assert_eq!(err_400["type"], json!("error"));
    assert_eq!(err_400["error"]["type"], json!("invalid_request_error"));

    // 3. Valid request -> uncached input_tokens == 300 - 220 == 80, stop_reason == "max_tokens".
    let (st_200, head_200, body_200) = send_raw_http(
        addr,
        "POST",
        "/v1/messages",
        &[("x-api-key", "secret-anthropic-key")],
        Some(&valid_body),
    )
    .await;
    assert_eq!(st_200, 200, "body: {body_200}");
    assert!(find_header(&head_200, "request-id").is_some_and(|v| v.starts_with("req_")));
    let resp: AnthropicMessagesResponse = serde_json::from_str(&body_200).unwrap();
    assert_eq!(resp.usage.input_tokens, 80);
    assert_eq!(resp.usage.cache_read_input_tokens, Some(220));
    assert_eq!(resp.stop_reason.as_deref(), Some("max_tokens"));
}

#[test]
fn three_layer_parser_protection_thinking_off_markdown_code_and_xml_rfind() {
    // Layer 1: with_thinking_parsing(false) keeps literal <think>abc</think> as plain content.
    let mut p_off = StreamOutputParser::new(ParserKind::Qwen4, Vec::new())
        .with_thinking_parsing(false)
        .with_tool_parsing(false);
    let mut out_content = String::new();
    let mut out_reasoning = String::new();
    for chunk in ["Literal ", "<think>", "abc", "</think>", " end."] {
        let d = p_off.push_text(chunk);
        if let Some(c) = d.content {
            out_content.push_str(&c);
        }
        if let Some(r) = d.reasoning_content {
            out_reasoning.push_str(&r);
        }
    }
    let fin = p_off.finish();
    if let Some(c) = fin.content {
        out_content.push_str(&c);
    }
    if let Some(r) = fin.reasoning_content {
        out_reasoning.push_str(&r);
    }
    assert_eq!(out_content, "Literal <think>abc</think> end.");
    assert!(out_reasoning.is_empty());

    // Layer 2: Inline backticks & fenced code blocks NEVER hijack parser state in push_text OR push_token!
    let md_sample = concat!(
        "Use `<think>` and `<tool_call>` tags carefully.\n",
        "```xml\n",
        "<think>foo</think>\n",
        "<tool_call>bar</tool_call>\n",
        "```\n",
        "Done."
    );
    for use_push_token in [false, true] {
        let mut parser = StreamOutputParser::new(ParserKind::Qwen4, Vec::new())
            .with_thinking_parsing(true)
            .with_tool_parsing(true);
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tools = Vec::new();
        // Feed in tiny 3-byte chunks to stress cross-chunk holdback and fence state tracking.
        for chunk in md_sample.as_bytes().chunks(3) {
            let piece = std::str::from_utf8(chunk).unwrap();
            let d = if use_push_token {
                parser.push_token(42, piece)
            } else {
                parser.push_text(piece)
            };
            if let Some(c) = d.content {
                content.push_str(&c);
            }
            if let Some(r) = d.reasoning_content {
                reasoning.push_str(&r);
            }
            tools.extend(d.tool_calls);
        }
        let d_fin = parser.finish();
        if let Some(c) = d_fin.content {
            content.push_str(&c);
        }
        if let Some(r) = d_fin.reasoning_content {
            reasoning.push_str(&r);
        }
        tools.extend(d_fin.tool_calls);
        assert_eq!(content, md_sample, "use_push_token={use_push_token}");
        assert!(reasoning.is_empty(), "use_push_token={use_push_token}");
        assert!(tools.is_empty(), "use_push_token={use_push_token}");
    }

    // Layer 3: XML tool call with nested </function> and </parameter> inside string argument
    // preserves the entire payload via rfind / schema-aware boundary matching.
    let write_tool = ToolDefinition {
        r#type: "function".to_string(),
        function: ToolFunctionSpec {
            name: "write_file".to_string(),
            description: Some("Write file".to_string()),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"}
                }
            }),
            extra: serde_json::Map::new(),
        },
        extra: serde_json::Map::new(),
    };
    let mut xml_parser = StreamOutputParser::new(ParserKind::Qwen4, vec![write_tool])
        .with_thinking_parsing(false)
        .with_tool_parsing(true);
    let nested_body = "line1 </parameter> middle </function> line2";
    let xml_payload = format!(
        "<tool_call>\n<function=write_file>\n<parameter=path>demo.txt</parameter>\n<parameter=content>\n{nested_body}\n</parameter>\n</function>\n</tool_call>"
    );
    let mut calls = xml_parser.push_text(&xml_payload).tool_calls;
    calls.extend(xml_parser.finish().tool_calls);
    assert_eq!(calls.len(), 1, "expected 1 parsed XML tool call");
    assert_eq!(calls[0].name.as_deref(), Some("write_file"));
    let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
    assert_eq!(args["path"], json!("demo.txt"));
    assert_eq!(args["content"], json!(nested_body));
}

#[test]
fn stop_sequence_holdback_zero_partial_leak_and_clean_eof_flush() {
    // 1. Multi-token stop sequence match: never emits partial prefix before matching.
    let mut hb = StopSequenceHoldback::new(vec!["```".to_string(), "\nHuman:".to_string()]);
    assert!(hb.is_active());

    let (e1, m1) = hb.push("hello ");
    assert_eq!(e1, "hello ");
    assert_eq!(m1, None);

    let (e2, m2) = hb.push("``");
    assert_eq!(e2, "", "partial prefix `` must be held back, never leaked");
    assert_eq!(m2, None);

    let (e3, m3) = hb.push("` trailing");
    assert_eq!(e3, "");
    assert_eq!(m3.as_deref(), Some("```"));
    assert_eq!(hb.matched_sequence(), Some("```"));
    assert_eq!(hb.finish(), "");

    // 2. Partial match across chunks for `\nHuman:`: zero leak on `\nHum`, cut on `an:`.
    let mut hb2 = StopSequenceHoldback::new(vec!["```".to_string(), "\nHuman:".to_string()]);
    let (a1, ma1) = hb2.push("answer\nHum");
    assert_eq!(a1, "answer");
    assert_eq!(ma1, None);
    let (a2, ma2) = hb2.push("an: next");
    assert_eq!(a2, "");
    assert_eq!(ma2.as_deref(), Some("\nHuman:"));

    // 3. Natural EOS without match flushes held-back prefix cleanly.
    let mut hb3 = StopSequenceHoldback::new(vec!["```".to_string(), "\nHuman:".to_string()]);
    let (b1, mb1) = hb3.push("done\nHu");
    assert_eq!(b1, "done");
    assert_eq!(mb1, None);
    assert_eq!(hb3.finish(), "\nHu");
}
