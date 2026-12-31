use axum::body::Body;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use sm75_console::auth::verify_node_scrypt;
use sm75_console::config::{truncate_utf8_tail_in_place, utf8_tail_slice, validate_profile_id};
use sm75_console::dsh_pool::{
    ensure_user_workspace_dirs, extract_dsh_token, extract_ws_id_from_referer,
    redact_dsh_log_line, resolve_workspace_file, rewrite_dsh_html, rewrite_dsh_location,
    rewrite_dsh_referer, sanitize_dsh_response_headers, validate_dsh_proxy_path, DshWorkerPool,
    WorkerEndpoint, WorkerKey,
};
use sm75_console::gateway::{build_chat_upstream_body, consume_chat_sse_line};
use sm75_console::rt_schema::{
    build_rt_schema_response, is_forbidden_ar_env_key, normalize_and_validate_rt_config,
    recommended_rt_config, rt_config_to_launch_plan, RtConfig,
};
use sm75_console::supervisor::{parse_sm75_stage_line, LoadStateMachine};
use sm75_console::telemetry::parse_prometheus;
use sm75_console::{build_router, AppState, ConsoleConfig};
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::net::TcpListener;

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sm75-console-test-{tag}-{}",
        uuid::Uuid::new_v4()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn minimal_1x1_png() -> Vec<u8> {
    // Valid 1x1 PNG header + IHDR (width=1, height=1)
    let mut buf = Vec::new();
    buf.extend_from_slice(&[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
    buf.extend_from_slice(&13u32.to_be_bytes());
    buf.extend_from_slice(b"IHDR");
    buf.extend_from_slice(&1u32.to_be_bytes()); // width
    buf.extend_from_slice(&1u32.to_be_bytes()); // height
    buf.extend_from_slice(&[8, 2, 0, 0, 0]); // bit depth, color type, etc.
    buf.extend_from_slice(&[0, 0, 0, 0]); // CRC placeholder
    buf
}

async fn spawn_console(cfg: ConsoleConfig) -> (SocketAddr, Arc<AppState>) {
    let state = AppState::initialize(cfg).expect("AppState::initialize");
    let app = build_router(Arc::clone(&state));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });
    (addr, state)
}

async fn spawn_mock_engine() -> SocketAddr {
    let app = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "object": "list",
                    "data": [{ "id": "Qwen4-35B-A3B-NVFP4", "max_model_len": 262144 }]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(|Json(body): Json<Value>| async move {
                let model = body
                    .get("model")
                    .and_then(Value::as_str)
                    .unwrap_or("Qwen4-35B-A3B-NVFP4");
                Json(json!({
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": "hello from mock engine" },
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": 5,
                        "total_tokens": 17
                    }
                }))
            }),
        );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    addr
}

fn extract_cookie(resp: &reqwest::Response) -> String {
    resp.headers()
        .get_all(reqwest::header::SET_COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .filter_map(|s| s.split(';').next())
        .collect::<Vec<_>>()
        .join("; ")
}

async fn bootstrap_and_login_admin(
    client: &reqwest::Client,
    base: &str,
    root_dir: &std::path::Path,
) -> String {
    let bootstrap_key = fs::read_to_string(root_dir.join("key")).unwrap();
    let reg = client
        .post(format!("{base}/console-api/auth/register"))
        .bearer_auth(bootstrap_key.trim())
        .json(&json!({ "username": "admin", "password": "AdminPass!1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(reg.status(), 201);
    let login = client
        .post(format!("{base}/console-api/auth/login"))
        .json(&json!({ "username": "admin", "password": "AdminPass!1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(login.status(), 200);
    extract_cookie(&login)
}

#[test]
fn test_dotted_profile_id_validation() {
    for ok in [
        "qwen3.8-27b-long",
        "muse-glimmer-1.5-30b-long",
        "v0.2.2-beta.1",
        "a",
        "0-test.1",
    ] {
        assert!(validate_profile_id(ok).is_ok(), "should accept {ok}");
    }
    for bad in [
        "",
        ".leading",
        "trailing.",
        "double..dot",
        "UpperCase",
        "path/sep",
        "has space",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", // 49 chars
    ] {
        assert!(validate_profile_id(bad).is_err(), "should reject {bad}");
    }
}

#[test]
fn test_forbidden_lossy_ar_and_muse_locks() {
    for forbidden in [
        "FASTLLM_QWEN4_INT8_AR",
        "SM75_INT8_AR",
        "SM75_FP8_AR",
        "SM75_COMPRESSED_ALL_REDUCE",
        "SM75_AR_INT8",
    ] {
        assert!(
            is_forbidden_ar_env_key(forbidden),
            "must reject {forbidden}"
        );
        let mut cfg = RtConfig::default();
        cfg.extra_env
            .insert(forbidden.to_string(), "1".to_string());
        assert!(
            normalize_and_validate_rt_config(&cfg, None).is_err(),
            "RtConfig validation must reject {forbidden}"
        );
    }

    // Legitimate non-AR INT8/FP8 vars must remain allowed
    assert!(!is_forbidden_ar_env_key("SM75_INT8_SQNR_MIN_DB"));
    assert!(!is_forbidden_ar_env_key("SM75_FP8_WINDOWS"));

    // Reject lossy prefill_ar_route
    for bad in ["int8", "fp8", "compressed"] {
        let mut bad_route = RtConfig::default();
        bad_route.prefill_ar_route = bad.to_string();
        assert!(normalize_and_validate_rt_config(&bad_route, None).is_err());
    }

    // Verify C-701 sm75-core enum & bound alignments
    for (route, expected) in [
        ("auto", "auto"),
        ("nccl", "nccl"),
        ("p2p", "direct_p2p"),
        ("direct_p2p", "direct_p2p"),
        ("hier_p2p", "hier_p2p"),
        ("host", "host_pinned_async"),
        ("host_pinned_async", "host_pinned_async"),
    ] {
        let mut c = RtConfig::default();
        c.prefill_ar_route = route.to_string();
        let n = normalize_and_validate_rt_config(&c, None).unwrap();
        assert_eq!(n.prefill_ar_route, expected);
    }
    for raw_mode in ["auto", "readonly", "read_only", "off", "rebuild"] {
        let mut c = RtConfig::default();
        c.pack_cache_mode = raw_mode.to_string();
        let n = normalize_and_validate_rt_config(&c, None).unwrap();
        if raw_mode == "read_only" {
            assert_eq!(n.pack_cache_mode, "readonly");
        } else {
            assert_eq!(n.pack_cache_mode, raw_mode);
        }
    }
    for val in [
        json!("auto"),
        json!("on"),
        json!("off"),
        json!(true),
        json!(false),
        json!("1"),
        json!("0"),
    ] {
        let parsed: RtConfig = serde_json::from_value(json!({
            "dual_fp16_cache": val,
            "prefill_hc_sp": val,
            "request_timeout_secs": 0
        }))
        .unwrap();
        let n = normalize_and_validate_rt_config(&parsed, None).unwrap();
        assert_eq!(n.request_timeout_secs, 0);
        assert!(matches!(n.dual_fp16_cache.as_str(), "auto" | "on" | "off"));
        assert!(matches!(n.prefill_hc_sp.as_str(), "auto" | "on" | "off"));
    }

    // Muse defaults & SWA-2048 lock
    let muse_rec = recommended_rt_config("muse_glimmer", "long", 4, Some(16_384));
    assert_eq!(muse_rec.spec_method, "off");
    assert!(muse_rec.spec_adaptive, "spec_adaptive must default to true");
    assert_eq!(muse_rec.kv_cache_dtype, "fp8");
    assert_eq!(muse_rec.kv_cpu_offload_gb, 16.0);
    assert_eq!(muse_rec.ssd_cache_dir, "");
    assert_eq!(muse_rec.prefill_chunk_mode, "locked_2048");
    assert_eq!(muse_rec.max_num_batched_tokens, Some(2048));

    let mut muse_override = muse_rec.clone();
    muse_override.prefill_chunk_mode = "12288".to_string();
    muse_override.max_num_batched_tokens = Some(12288);
    muse_override.spec_method = "dflash2".to_string();
    muse_override.num_speculative_tokens = 0; // triggers default 7
    let normalized = normalize_and_validate_rt_config(&muse_override, None).unwrap();
    assert_eq!(normalized.prefill_chunk_mode, "locked_2048");
    assert_eq!(normalized.max_num_batched_tokens, Some(2048));
    assert_eq!(normalized.num_speculative_tokens, 7);

    // Hardware recommendations: 8-GPU multi -> DP=2 x TP=4; odd GPU counts safely floor_pow2
    let rec_8_multi = recommended_rt_config("qwen4", "multi", 8, Some(16_384));
    assert_eq!(rec_8_multi.dp, 2);
    assert_eq!(rec_8_multi.tp, 4);
    let rec_3_long = recommended_rt_config("qwen4", "long", 3, Some(16_384));
    assert_eq!(rec_3_long.tp, 2);
    let rec_6_long = recommended_rt_config("qwen4", "long", 6, Some(16_384));
    assert_eq!(rec_6_long.tp, 4);

    // Schema endpoint payload check (C-701 unified schema)
    let schema = build_rt_schema_response(Some("qwen4"), 4, Some(16_384));
    assert_eq!(
        schema["schemaVersion"],
        sm75_core::tuning::TUNING_SCHEMA_VERSION
    );
    assert_eq!(schema["schemaHash"], sm75_core::tuning::SCHEMA_HASH);
    assert!(schema["canonicalDescriptors"].as_array().unwrap().len() >= 30);
    assert!(schema["parameters"].as_array().unwrap().len() >= 40);
    for preset_key in [
        "4xT10",
        "2xT10",
        "8xT10",
        "8xT10-tp8",
        "8xT10-dp2tp4",
        "4xT10-dp2tp2",
        "24G",
        "11G",
    ] {
        assert!(
            schema["presets"][preset_key].is_object(),
            "missing preset {preset_key}"
        );
    }
}

#[test]
fn test_sm75_stage_state_machine_transitions() {
    let mut sm = LoadStateMachine::default();
    let target = sm75_console::rt_schema::builtin_scene_profiles(4, Some(16_384))
        .into_iter()
        .next()
        .unwrap();

    sm.begin_switch(Some("old-profile".to_string()), &target, 1000);
    assert_eq!(sm.phase, "stopping_old");
    sm.record_stop_old_done(850.0, 1850);
    sm.set_stage("draining_vram", 1850);
    assert_eq!(sm.phase, "draining_vram");
    sm.set_stage("spawning", 2100);
    assert_eq!(sm.phase, "spawning");

    let lines = [
        r#"2026-12-27 INFO SM75_STAGE {"event":"stage_start","stage":"ple_ram","load_source":"pack"}"#,
        r#"SM75_STAGE {"event":"stage_done","stage":"ple_ram","load_source":"pack","ms":1200.5}"#,
        r#"SM75_STAGE {"event":"stage_start","stage":"weights","load_source":"pack"}"#,
        r#"SM75_STAGE {"event":"stage_done","stage":"weights","load_source":"pack","ms":4200.0}"#,
        r#"SM75_STAGE {"event":"stage_start","stage":"kv_alloc","load_source":"pack"}"#,
        r#"SM75_STAGE {"event":"stage_done","stage":"kv_alloc","load_source":"pack","ms":950.0}"#,
        r#"SM75_STAGE {"event":"stage_start","stage":"cudagraph_warmup","load_source":"pack"}"#,
        r#"SM75_STAGE {"event":"stage_done","stage":"cudagraph_warmup","load_source":"pack","ms":2100.0}"#,
        r#"SM75_STAGE {"event":"stage_start","stage":"vision_load","load_source":"pack"}"#,
        r#"SM75_STAGE {"event":"stage_done","stage":"vision_load","load_source":"pack","ms":600.0}"#,
        r#"SM75_STAGE {"event":"ready","stage":"ready","load_source":"pack","ms":9050.5,"stages":{"h2d_quant_ms":320.0}}"#,
    ];

    let mut saw_ready = false;
    for (idx, line) in lines.iter().enumerate() {
        let ev = parse_sm75_stage_line(line).expect("must parse SM75_STAGE line");
        if sm.apply_stage_event(&ev, 2200 + (idx as i64) * 500) {
            saw_ready = true;
        }
    }
    assert!(saw_ready);
    assert_eq!(sm.phase, "waiting_http");

    let summary = sm.mark_ready(target, None, Some(262_144), 12_000);
    assert_eq!(sm.phase, "ready");
    assert_eq!(summary.load_source, "pack");
    assert_eq!(summary.stop_old_ms, 850.0);
    assert_eq!(summary.ple_ram_ms, 1200.5);
    assert_eq!(summary.pack_or_io_ms, 4200.0);
    assert_eq!(summary.h2d_quant_ms, 320.0);
    assert_eq!(summary.kv_alloc_ms, 950.0);
    assert_eq!(summary.cudagraph_warmup_ms, 2100.0);
    assert_eq!(summary.vision_load_ms, 600.0);
    assert_eq!(summary.total_load_ms, 11_000.0);
    assert_eq!(summary.ready_at_ms, 12_000);
}

#[tokio::test]
async fn test_legacy_web_admin_scrypt_migration_and_argon2_upgrade() {
    let dir = temp_test_dir("scrypt");
    let salt = "0123456789abcdef0123456789abcdef";
    let password = "LegacyAdminPassword!123";
    let params = scrypt::Params::new(14, 8, 1, 64).unwrap();
    let mut out = [0u8; 64];
    scrypt::scrypt(password.as_bytes(), salt.as_bytes(), &params, &mut out).unwrap();
    let digest = hex::encode(out);
    assert!(verify_node_scrypt(password, salt, &digest).unwrap());

    fs::write(
        dir.join("web-admin.json"),
        serde_json::to_string(&json!({
            "account": { "username": "legacyadmin", "salt": salt, "digest": digest },
            "networks": ["127.0.0.1/32"]
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("api-access.json"),
        serde_json::to_string(&json!({ "key": "global-legacy-engine-key-12345" })).unwrap(),
    )
    .unwrap();

    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        ..ConsoleConfig::default()
    };
    let (addr, state) = spawn_console(cfg).await;

    let before = state
        .db
        .get_user_by_username("legacyadmin")
        .unwrap()
        .expect("admin migrated");
    assert_eq!(before.hash_algo, "node-scrypt");
    assert_eq!(before.role, "admin");
    assert_eq!(
        state.db.list_ip_allowlist().unwrap(),
        vec!["127.0.0.1/32".to_string()]
    );
    assert_eq!(
        state.db.get_engine_api_key().unwrap(),
        "global-legacy-engine-key-12345"
    );

    let client = reqwest::Client::new();
    let login_resp = client
        .post(format!("http://{addr}/console-api/auth/login"))
        .json(&json!({ "username": "legacyadmin", "password": password }))
        .send()
        .await
        .unwrap();
    assert_eq!(login_resp.status(), 200);
    let cookie = extract_cookie(&login_resp);
    assert!(cookie.contains("sm75_session="));

    let after = state
        .db
        .get_user_by_username("legacyadmin")
        .unwrap()
        .unwrap();
    assert_eq!(after.hash_algo, "argon2id");
    assert!(after.scrypt_salt.is_none());
    assert!(after.password_hash.starts_with("$argon2"));

    let login2 = client
        .post(format!("http://{addr}/console-api/auth/login"))
        .json(&json!({ "username": "legacyadmin", "password": password }))
        .send()
        .await
        .unwrap();
    assert_eq!(login2.status(), 200);

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_rbac_attachment_acl_path_jail_and_api_key_gateway() {
    let dir = temp_test_dir("rbac-full");
    let web_dist = dir.join("web-dist");
    fs::create_dir_all(web_dist.join("console-assets")).unwrap();
    fs::write(web_dist.join("index.html"), "<html>SPA</html>").unwrap();
    fs::write(
        web_dist.join("console-assets/main.1234.js"),
        "console.log(1);",
    )
    .unwrap();

    let mock_engine = spawn_mock_engine().await;
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: web_dist,
        engine_port: mock_engine.port(),
        ..ConsoleConfig::default()
    };
    let (addr, state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    for (u, role) in [
        ("alice", "user"),
        ("bob", "user"),
        ("pending_u", "pending"),
        ("disabled_u", "disabled"),
    ] {
        let r = client
            .post(format!("{base}/console-api/admin/users"))
            .header("cookie", &admin_cookie)
            .json(&json!({ "username": u, "password": "UserPass!1", "role": role }))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 201);
    }

    for u in ["pending_u", "disabled_u"] {
        let r = client
            .post(format!("{base}/console-api/auth/login"))
            .json(&json!({ "username": u, "password": "UserPass!1" }))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 403);
    }

    let alice_login = client
        .post(format!("{base}/console-api/auth/login"))
        .json(&json!({ "username": "alice", "password": "UserPass!1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(alice_login.status(), 200);
    let alice_cookie = extract_cookie(&alice_login);
    let alice_json: Value = alice_login.json().await.unwrap();
    let alice_id = alice_json["user"]["userId"].as_str().unwrap().to_string();

    let bob_login = client
        .post(format!("{base}/console-api/auth/login"))
        .json(&json!({ "username": "bob", "password": "UserPass!1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(bob_login.status(), 200);
    let bob_cookie = extract_cookie(&bob_login);

    assert_eq!(
        client
            .get(format!("{base}/console-api/runtime"))
            .header("cookie", &alice_cookie)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        client
            .get(format!("{base}/console-api/rt-schema"))
            .header("cookie", &alice_cookie)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    for admin_only in [
        "/console-api/profiles",
        "/console-api/models",
        "/console-api/admin/users",
        "/console-api/admin/audit",
        "/console-api/admin/security",
        "/console-api/hardware",
        "/console-api/benchlocal",
        "/console-api/logs",
    ] {
        let r = client
            .get(format!("{base}{admin_only}"))
            .header("cookie", &alice_cookie)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 403, "user must be forbidden on {admin_only}");
    }

    let up = client
        .post(format!("{base}/console-api/attachments?kind=image"))
        .header("cookie", &alice_cookie)
        .header("content-type", "image/png")
        .body(minimal_1x1_png())
        .send()
        .await
        .unwrap();
    assert_eq!(up.status(), 201);
    let att: Value = up.json().await.unwrap();
    let att_id = att["id"].as_str().unwrap();

    assert_eq!(
        client
            .get(format!("{base}/console-api/attachments/{att_id}"))
            .header("cookie", &alice_cookie)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        client
            .get(format!("{base}/console-api/attachments/{att_id}"))
            .header("cookie", &bob_cookie)
            .send()
            .await
            .unwrap()
            .status(),
        403
    );

    let alice_ws = state
        .db
        .list_workspaces_for_user(&alice_id, false)
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    let (home_dir, work_dir) =
        ensure_user_workspace_dirs(state.dsh_pool.dsh_root(), &alice_id, &alice_ws.id).unwrap();
    fs::write(home_dir.join("secret.yaml"), "api_key: topsecret").unwrap();
    fs::write(work_dir.join("notes.txt"), "hello workspace").unwrap();

    assert!(
        resolve_workspace_file(state.dsh_pool.dsh_root(), &alice_id, &alice_ws.id, "notes.txt")
            .is_ok()
    );
    assert!(resolve_workspace_file(
        state.dsh_pool.dsh_root(),
        &alice_id,
        &alice_ws.id,
        "../home/secret.yaml"
    )
    .is_err());

    let ok_file = client
        .get(format!(
            "{base}/console-api/workspace-file?workspaceId={}&path=notes.txt",
            alice_ws.id
        ))
        .header("cookie", &alice_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(ok_file.status(), 200);
    assert_eq!(ok_file.text().await.unwrap(), "hello workspace");

    for bad_path in ["../home/secret.yaml", "../../etc/passwd"] {
        let r = client
            .get(format!(
                "{base}/console-api/workspace-file?workspaceId={}&path={bad_path}",
                alice_ws.id
            ))
            .header("cookie", &alice_cookie)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 403, "path jail must reject {bad_path}");
    }

    let key_resp = client
        .post(format!("{base}/console-api/me/api-keys"))
        .header("cookie", &alice_cookie)
        .json(&json!({
            "name": "alice-cli",
            "allowedModels": ["Qwen4-35B-A3B-NVFP4"],
            "rpmLimit": 2
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(key_resp.status(), 201);
    let key_body: Value = key_resp.json().await.unwrap();
    let key_id = key_body["key"]["id"].as_str().unwrap().to_string();
    let secret = key_body["secret"].as_str().unwrap().to_string();
    assert!(secret.starts_with("sk-sm75-"));

    let bad_model = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(&secret)
        .json(&json!({ "model": "Unauthorized-Model", "messages": [] }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_model.status(), 403);

    for _ in 0..2 {
        let ok = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth(&secret)
            .json(&json!({ "model": "Qwen4-35B-A3B-NVFP4", "messages": [{"role":"user","content":"hi"}] }))
            .send()
            .await
            .unwrap();
        assert_eq!(ok.status(), 200);
    }
    let limited = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(&secret)
        .json(&json!({ "model": "Qwen4-35B-A3B-NVFP4", "messages": [{"role":"user","content":"hi"}] }))
        .send()
        .await
        .unwrap();
    assert_eq!(limited.status(), 429);

    assert_eq!(
        client
            .delete(format!("{base}/console-api/me/api-keys/{key_id}"))
            .header("cookie", &alice_cookie)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    let after_revoke = client
        .get(format!("{base}/v1/models"))
        .bearer_auth(&secret)
        .send()
        .await
        .unwrap();
    assert_eq!(after_revoke.status(), 401);

    // Console static assets live under `/console-assets/*` with immutable cache
    let asset = client
        .get(format!("{base}/console-assets/main.1234.js"))
        .send()
        .await
        .unwrap();
    assert_eq!(asset.status(), 200);
    assert_eq!(
        asset.headers().get("cache-control").unwrap().to_str().unwrap(),
        "public, max-age=31536000, immutable"
    );
    // Missing `/console-assets/*` returns 404 (never SPA index.html)
    assert_eq!(
        client
            .get(format!("{base}/console-assets/missing.js"))
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
    // Unauthenticated `/assets/*` hits DSH safety-net proxy and returns 401 (never SPA index.html)
    assert_eq!(
        client
            .get(format!("{base}/assets/dsh-chunk.js"))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );

    let spa = client.get(format!("{base}/models")).send().await.unwrap();
    assert_eq!(spa.status(), 200);
    assert_eq!(
        spa.headers().get("cache-control").unwrap().to_str().unwrap(),
        "no-cache"
    );
    assert_eq!(
        client
            .get(format!("{base}/console-api/nonexistent"))
            .send()
            .await
            .unwrap()
            .status(),
        404
    );

    // Official yellow/blue lightning SVG for /brand/favicon.svg (never old fake hexagon)
    let fav = client
        .get(format!("{base}/brand/favicon.svg"))
        .send()
        .await
        .unwrap();
    assert_eq!(fav.status(), 200);
    assert!(fav
        .headers()
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap()
        .contains("image/svg+xml"));
    let fav_body = fav.text().await.unwrap();
    assert!(fav_body.contains("#ffb510") && fav_body.contains("#2999f5"));

    let schema_alias = client
        .get(format!("{base}/console-api/rt-schema?arch=qwen4&gpuCount=4&vramMiB=24576"))
        .header("cookie", &alice_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(schema_alias.status(), 200);
    let schema_json: Value = schema_alias.json().await.unwrap();
    assert_eq!(schema_json["hardware"]["vramTier"], "24g");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_dsh_ready_token_extraction_redaction_and_html_rewrite() {
    let ready_line = r#"SM75_DSH_READY {"port":34567,"token":"dsh_tok_AbCd12345678","pid":4242}"#;
    assert_eq!(
        extract_dsh_token(ready_line).as_deref(),
        Some("dsh_tok_AbCd12345678")
    );
    assert_eq!(
        extract_dsh_token("http://127.0.0.1:34567/?token=legacyToken987654\n").as_deref(),
        Some("legacyToken987654")
    );

    // SM75_DSH_READY line must be stripped completely before hitting disk logs
    assert!(redact_dsh_log_line(ready_line).is_none());
    let redacted =
        redact_dsh_log_line("visit http://127.0.0.1:34567/?token=secretTok123&x=1\n").unwrap();
    assert!(!redacted.contains("secretTok123"));
    assert!(redacted.contains("token=[REDACTED]&x=1"));

    // Clean HTML rewrite (Fix #5): replaces <base href="./">, injects bootstrap script,
    // and NEVER blindly mutates inline <script> bodies!
    let html = r#"<!doctype html><html><head><base href="./"><title>DSH</title><script>const raw = "/api/v1/untouched";</script></head><body></body></html>"#;
    let rewritten = rewrite_dsh_html(html, "/dsh/w/ws-1");
    assert!(rewritten.contains(r#"<base href="/dsh/w/ws-1/">"#));
    assert!(!rewritten.contains(r#"<base href="./">"#));
    assert!(rewritten.contains(r#"data-sm75-dsh-bootstrap="1""#));
    assert!(rewritten.contains(r#"BS="/dsh/w/ws-1/""#));
    assert!(rewritten.contains("window.__DSH_PUBLIC_BASE__=BS;"));
    assert!(
        rewritten.contains(r#"const raw = "/api/v1/untouched";"#),
        "inline script string literals must NOT be blindly regex-mutated"
    );

    // Defense-in-depth (P2-1): HTML-escape base href & escape `</` inside inline script JSON
    let malicious = rewrite_dsh_html(
        "<html><head></head><body></body></html>",
        r#"/dsh/w/x" onclick="</script><script>alert(1)"#,
    );
    assert!(!malicious.contains(r#"onclick=""#));
    assert!(malicious.contains("&quot;"));
    assert!(!malicious.contains("</script><script>alert(1)"));
    assert!(malicious.contains(r"<\/script>"));

    // Defense-in-depth (P2-3): reject `..` & `%2e%2e` segments before forwarding to loopback worker
    assert!(validate_dsh_proxy_path("/api/health").is_ok());
    for bad_path in [
        "/api/../secret",
        "/../etc/passwd",
        "/api/%2e%2e/secret",
        "/api/%2E%2E/secret",
        "/api/foo\\bar",
    ] {
        assert!(
            validate_dsh_proxy_path(bad_path).is_err(),
            "must reject traversal path {bad_path}"
        );
    }
}

#[test]
fn test_sm75_stage_ready_with_string_load_source_and_distinct_stages() {
    let mut sm = LoadStateMachine::default();
    let target = sm75_console::rt_schema::builtin_scene_profiles(4, Some(16_384))
        .into_iter()
        .next()
        .unwrap();
    sm.begin_switch(None, &target, 1000);
    sm.set_stage("spawning", 1050);

    let lines = [
        r#"SM75_STAGE {"event":"stage_done","stage":"pack_or_io","ms":1800.0}"#,
        r#"SM75_STAGE {"event":"stage_done","stage":"h2d_quant","ms":640.0}"#,
        r#"SM75_STAGE {"event":"ready","stage":"ready","ms":3900.0,"stages":{"ple_ram_ms":500.0,"load_source":"pack","kv_alloc_ms":420.0}}"#,
    ];
    let mut saw_ready = false;
    for line in lines {
        let ev = parse_sm75_stage_line(line).expect("must parse mixed-type stages map");
        if sm.apply_stage_event(&ev, 2000) {
            saw_ready = true;
        }
    }
    assert!(saw_ready);
    let summary = sm.mark_ready(target, None, Some(131_072), 4900);
    assert_eq!(summary.load_source, "pack");
    assert_eq!(summary.ple_ram_ms, 500.0);
    assert_eq!(summary.pack_or_io_ms, 1800.0);
    assert_eq!(summary.h2d_quant_ms, 640.0);
    assert_eq!(summary.kv_alloc_ms, 420.0);
}

#[test]
fn test_utf8_log_truncation_prometheus_and_pure_cli_launch_plan() {
    let mut s = "中文日志🚀测试行\n".repeat(4000);
    assert!(s.len() > 64_000);
    truncate_utf8_tail_in_place(&mut s, 64_000);
    assert!(s.len() <= 64_000);
    assert!(std::str::from_utf8(s.as_bytes()).is_ok());

    let sample = "你好世界✨".repeat(500);
    for max_b in [1, 2, 3, 4, 5, 10, 17, 64, 128] {
        let slice = utf8_tail_slice(&sample, max_b);
        assert!(slice.len() <= max_b);
    }

    let prom = "vllm:num_requests_running{model=\"千问4-测试\",node=\"节点A\"} 3\n";
    let parsed = parse_prometheus(prom);
    let entries = parsed.get("vllm:num_requests_running").expect("metric parsed");
    assert_eq!(entries.len(), 1);
    assert_eq!(
        entries[0].labels.get("model").map(String::as_str),
        Some("千问4-测试")
    );
    assert_eq!(
        entries[0].labels.get("node").map(String::as_str),
        Some("节点A")
    );
    assert_eq!(entries[0].value, 3.0);

    // Pure-CLI Launch Plan (Pillar 1): ZERO hidden SM75_* env vars; explicit CLI flags only!
    let mut cfg = RtConfig::default();
    assert_eq!(cfg.image_decode_concurrency, 8);
    assert_eq!(cfg.max_body_bytes, 256 * 1024 * 1024);
    assert_eq!(cfg.worker_spin_us, 50);
    assert!(cfg.spec_adaptive, "spec_adaptive defaults to true");
    assert_eq!(cfg.pstate_idle_secs, 30, "PSTATE_IDLE_TIMEOUT defaults to 30");
    cfg.model_path = "/data/models/test".to_string();
    cfg.worker_spin_us = 0;

    let plan_true = rt_config_to_launch_plan(
        &cfg,
        std::path::Path::new("/usr/local/bin/sm75-rt"),
        8000,
        "",
    )
    .unwrap();
    assert!(
        plan_true.env.keys().all(|k| !k.starts_with("SM75_")),
        "launch plan env must contain ZERO hidden SM75_* vars, got {:?}",
        plan_true.env
    );
    assert!(
        plan_true
            .args
            .windows(2)
            .any(|w| w[0] == "--worker-spin-us" && w[1] == "0")
            || plan_true.args.iter().any(|a| a == "--worker-spin-us=0"),
        "pure CLI must emit --worker-spin-us 0, got {:?}",
        plan_true.args
    );
    assert!(
        !plan_true.args.iter().any(|a| a.starts_with("--spec-adaptive")),
        "CliEmitMode::Minimal must omit redundant default --spec-adaptive=true when spec_method=off, got {:?}",
        plan_true.args
    );

    let mut cfg_mtp = cfg.clone();
    cfg_mtp.spec_method = "mtp".to_string();
    let plan_mtp = rt_config_to_launch_plan(
        &cfg_mtp,
        std::path::Path::new("/usr/local/bin/sm75-rt"),
        8000,
        "",
    )
    .unwrap();
    assert!(
        plan_mtp
            .args
            .iter()
            .any(|a| a == "--spec-adaptive=true")
            || plan_mtp
                .args
                .windows(2)
                .any(|w| w[0] == "--spec-adaptive" && w[1] == "true"),
        "CliEmitMode::Minimal must emit --spec-adaptive=true when spec_method is non-off (mtp), got {:?}",
        plan_mtp.args
    );

    cfg.spec_adaptive = false;
    let plan_false = rt_config_to_launch_plan(
        &cfg,
        std::path::Path::new("/usr/local/bin/sm75-rt"),
        8000,
        "",
    )
    .unwrap();
    assert!(
        plan_false
            .args
            .iter()
            .any(|a| a == "--spec-adaptive=false")
            || plan_false
                .args
                .windows(2)
                .any(|w| w[0] == "--spec-adaptive" && w[1] == "false"),
        "pure CLI must explicitly emit --spec-adaptive=false, got {:?}",
        plan_false.args
    );

    cfg.host_malloc_trim_secs = 5;
    assert!(normalize_and_validate_rt_config(&cfg, None).is_err());
    cfg.host_malloc_trim_secs = 10;
    assert!(normalize_and_validate_rt_config(&cfg, None).is_ok());
}

#[tokio::test]
async fn test_bootstrap_local_admin_400_guard() {
    let dir = temp_test_dir("bootstrap-guard");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        ..ConsoleConfig::default()
    };
    let (addr, _state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let bootstrap_key = fs::read_to_string(dir.join("key")).unwrap();
    let tok = bootstrap_key.trim();

    let ws_resp = client
        .post(format!("{base}/console-api/workspaces"))
        .bearer_auth(tok)
        .json(&json!({ "name": "test-ws" }))
        .send()
        .await
        .unwrap();
    assert_eq!(ws_resp.status(), 400);

    let key_resp = client
        .post(format!("{base}/console-api/me/api-keys"))
        .bearer_auth(tok)
        .json(&json!({ "name": "test-key" }))
        .send()
        .await
        .unwrap();
    assert_eq!(key_resp.status(), 400);

    let conv_resp = client
        .post(format!("{base}/console-api/conversations"))
        .bearer_auth(tok)
        .json(&json!({ "title": "test-conv" }))
        .send()
        .await
        .unwrap();
    assert_eq!(conv_resp.status(), 400);

    let att_resp = client
        .post(format!("{base}/console-api/attachments?kind=image"))
        .bearer_auth(tok)
        .header("content-type", "image/png")
        .body(minimal_1x1_png())
        .send()
        .await
        .unwrap();
    assert_eq!(att_resp.status(), 400);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_sm75_stage_monotonic_live_progression_on_stage_done_and_parallel_ple() {
    let mut sm = LoadStateMachine::default();
    let target = sm75_console::rt_schema::builtin_scene_profiles(4, Some(16_384))
        .into_iter()
        .next()
        .unwrap();

    sm.begin_switch(None, &target, 1000);
    assert_eq!(sm.phase, "spawning");

    let ev_ple_start = parse_sm75_stage_line(
        r#"SM75_STAGE {"event":"stage_start","stage":"ple_ram","load_source":null,"ms":null,"stages":null}"#,
    )
    .unwrap();
    sm.apply_stage_event(&ev_ple_start, 1100);
    assert_eq!(sm.phase, "ple_ram");

    let ev_weights_start = parse_sm75_stage_line(
        r#"SM75_STAGE {"event":"stage_start","stage":"weights","load_source":null,"ms":null,"stages":null}"#,
    )
    .unwrap();
    sm.apply_stage_event(&ev_weights_start, 1200);
    assert_eq!(sm.phase, "weights");

    let ev_ple_done = parse_sm75_stage_line(
        r#"SM75_STAGE {"event":"stage_done","stage":"ple_ram","load_source":"resident_ram","ms":7628.2,"stages":null}"#,
    )
    .unwrap();
    sm.apply_stage_event(&ev_ple_done, 8800);
    assert_eq!(sm.phase, "weights");

    let ev_pack_done = parse_sm75_stage_line(
        r#"SM75_STAGE {"event":"stage_done","stage":"pack_or_io","load_source":"pack_v2","ms":27805.9,"stages":null}"#,
    )
    .unwrap();
    sm.apply_stage_event(&ev_pack_done, 29000);
    assert_eq!(sm.phase, "kv_alloc");

    let ev_kv_done = parse_sm75_stage_line(
        r#"SM75_STAGE {"event":"stage_done","stage":"kv_alloc","load_source":"pack_v2","ms":169.7,"stages":null}"#,
    )
    .unwrap();
    sm.apply_stage_event(&ev_kv_done, 29200);
    assert_eq!(sm.phase, "cudagraph_warmup");

    let ev_cg_done = parse_sm75_stage_line(
        r#"SM75_STAGE {"event":"stage_done","stage":"cudagraph_warmup","load_source":null,"ms":972.7,"stages":null}"#,
    )
    .unwrap();
    sm.apply_stage_event(&ev_cg_done, 30200);
    assert_eq!(sm.phase, "vision_load");

    let ev_vis_done = parse_sm75_stage_line(
        r#"SM75_STAGE {"event":"stage_done","stage":"vision_load","load_source":"pack_v2","ms":11.2,"stages":null}"#,
    )
    .unwrap();
    sm.apply_stage_event(&ev_vis_done, 30250);
    assert_eq!(sm.phase, "waiting_http");
}

// ============================================================================
// Pillar 5: v0.2.2-beta2 Integration & Contract Tests
// ============================================================================

#[tokio::test]
async fn test_dsh_proxy_header_sanitization_origin_rewrite_and_safetynet_acl() {
    // 1. Pure header/URL sanitization unit checks (Contract C-601 Fixes #1, #2, #4, #5)
    let mut upstream_hdrs = reqwest::header::HeaderMap::new();
    upstream_hdrs.insert(
        "content-security-policy",
        reqwest::header::HeaderValue::from_static("default-src 'self'; frame-ancestors 'none'"),
    );
    upstream_hdrs.insert(
        "content-security-policy-report-only",
        reqwest::header::HeaderValue::from_static("frame-ancestors 'none'"),
    );
    upstream_hdrs.insert(
        "x-frame-options",
        reqwest::header::HeaderValue::from_static("DENY"),
    );
    upstream_hdrs.insert(
        "location",
        reqwest::header::HeaderValue::from_static("http://127.0.0.1:41234/login?next=/chat"),
    );

    let sanitized =
        sanitize_dsh_response_headers(&upstream_hdrs, 41234, "/dsh/w/ws-demo", false, false);
    assert_eq!(
        sanitized
            .get("x-frame-options")
            .and_then(|v| v.to_str().ok()),
        Some("SAMEORIGIN")
    );
    assert_eq!(
        sanitized
            .get("content-security-policy")
            .and_then(|v| v.to_str().ok()),
        Some("frame-ancestors 'self'")
    );
    assert!(sanitized.get("content-security-policy-report-only").is_none());
    assert_eq!(
        sanitized.get(header::LOCATION).and_then(|v| v.to_str().ok()),
        Some("/dsh/w/ws-demo/login?next=/chat")
    );

    let sse_sanitized =
        sanitize_dsh_response_headers(&upstream_hdrs, 41234, "/dsh/w/ws-demo", false, true);
    assert_eq!(
        sse_sanitized
            .get(header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("no-cache")
    );
    assert_eq!(
        sse_sanitized
            .get("x-accel-buffering")
            .and_then(|v| v.to_str().ok()),
        Some("no")
    );

    assert_eq!(
        rewrite_dsh_referer(
            Some("http://10.0.0.5:1616/dsh/w/ws-demo/plugins/ui?tab=1"),
            41234,
            "/dsh/w/ws-demo"
        ),
        "http://127.0.0.1:41234/plugins/ui?tab=1"
    );
    assert_eq!(
        rewrite_dsh_location("http://127.0.0.1:41234/api/auth", 41234, "/dsh/w/ws-demo"),
        "/dsh/w/ws-demo/api/auth"
    );
    assert_eq!(
        extract_ws_id_from_referer("http://10.0.0.5:1616/dsh/w/ws-demo/chat").as_deref(),
        Some("ws-demo")
    );

    // 2. Live mock DSH 0.4.0-rc.2 upstream verifying Origin/Referer rewrite & CSP stripping
    let mock_dsh = Router::new().route(
        "/api/ping",
        post(|hdrs: HeaderMap| async move {
            let host = hdrs
                .get(header::HOST)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            let origin = hdrs
                .get(header::ORIGIN)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            let referer = hdrs
                .get(header::REFERER)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            let expected_origin = format!("http://{host}");
            if origin != expected_origin || !referer.starts_with(&expected_origin) {
                return (StatusCode::FORBIDDEN, "untrusted origin").into_response();
            }
            let mut resp = Response::new(Body::from(
                json!({ "ok": true, "origin": origin, "referer": referer }).to_string(),
            ));
            *resp.status_mut() = StatusCode::OK;
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
            resp.headers_mut().insert(
                HeaderName::from_static("content-security-policy"),
                HeaderValue::from_static("frame-ancestors 'none'"),
            );
            resp.headers_mut().insert(
                HeaderName::from_static("x-frame-options"),
                HeaderValue::from_static("DENY"),
            );
            resp
        }),
    );
    let dsh_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let dsh_addr = dsh_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(dsh_listener, mock_dsh).await;
    });

    let dir = temp_test_dir("dsh-proxy");
    let pool = DshWorkerPool::new(ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        ..ConsoleConfig::default()
    });
    let ep = WorkerEndpoint {
        key: WorkerKey {
            user_id: "u1".to_string(),
            workspace_id: "ws-demo".to_string(),
        },
        port: dsh_addr.port(),
        cookie: "dsh_sid=test123".to_string(),
        control_key: "ctrl".to_string(),
        bootstrap_token: None,
    };
    let mut incoming_hdrs = HeaderMap::new();
    incoming_hdrs.insert(
        header::ORIGIN,
        HeaderValue::from_static("http://192.168.1.99:1616"),
    );
    incoming_hdrs.insert(
        header::REFERER,
        HeaderValue::from_static("http://192.168.1.99:1616/dsh/w/ws-demo/app"),
    );
    let proxied = pool
        .proxy_http(
            &ep,
            "/dsh/w/ws-demo",
            Method::POST,
            "/api/ping",
            None,
            &incoming_hdrs,
            b"{}".to_vec(),
        )
        .await
        .unwrap();
    assert_eq!(proxied.status(), StatusCode::OK);
    assert_eq!(
        proxied
            .headers()
            .get("x-frame-options")
            .and_then(|v| v.to_str().ok()),
        Some("SAMEORIGIN")
    );
    assert_eq!(
        proxied
            .headers()
            .get("content-security-policy")
            .and_then(|v| v.to_str().ok()),
        Some("frame-ancestors 'self'")
    );

    // P2-3: direct proxy_http rejects literal `..` segment before touching upstream
    let bad_proxy = pool
        .proxy_http(
            &ep,
            "/dsh/w/ws-demo",
            Method::GET,
            "/api/../secret",
            None,
            &incoming_hdrs,
            Vec::new(),
        )
        .await;
    assert!(bad_proxy.is_err(), "proxy_http must reject `..` path segments");

    // 3. Console router DSH redirect, non-HttpOnly sm75_dsh_ws cookie & root safety-net ACL
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        ..ConsoleConfig::default()
    };
    let (addr, state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap();

    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;
    for u in ["alice", "bob"] {
        let r = client
            .post(format!("{base}/console-api/admin/users"))
            .header("cookie", &admin_cookie)
            .json(&json!({ "username": u, "password": "UserPass!1", "role": "user" }))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 201);
    }

    let alice_login = client
        .post(format!("{base}/console-api/auth/login"))
        .json(&json!({ "username": "alice", "password": "UserPass!1" }))
        .send()
        .await
        .unwrap();
    let alice_cookie = extract_cookie(&alice_login);
    let alice_id = alice_login.json::<Value>().await.unwrap()["user"]["userId"]
        .as_str()
        .unwrap()
        .to_string();
    let alice_ws = state
        .db
        .list_workspaces_for_user(&alice_id, false)
        .unwrap()
        .into_iter()
        .next()
        .unwrap();

    let bob_login = client
        .post(format!("{base}/console-api/auth/login"))
        .json(&json!({ "username": "bob", "password": "UserPass!1" }))
        .send()
        .await
        .unwrap();
    let bob_cookie = extract_cookie(&bob_login);

    // `/dsh/w/{ws_id}` without trailing slash -> 308 Permanent Redirect to `/dsh/w/{ws_id}/`
    let redir308 = client
        .get(format!("{base}/dsh/w/{}", alice_ws.id))
        .send()
        .await
        .unwrap();
    assert_eq!(redir308.status(), 308);
    assert_eq!(
        redir308
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|v| v.to_str().ok()),
        Some(format!("/dsh/w/{}/", alice_ws.id).as_str())
    );

    // `/dsh/` redirects authenticated user to `/dsh/w/{ws_id}/` and sets non-HttpOnly sm75_dsh_ws cookie
    let dsh_root = client
        .get(format!("{base}/dsh/"))
        .header("cookie", &alice_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(dsh_root.status(), 307);
    assert_eq!(
        dsh_root
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|v| v.to_str().ok()),
        Some(format!("/dsh/w/{}/", alice_ws.id).as_str())
    );
    let ws_set_cookie = dsh_root
        .headers()
        .get_all(reqwest::header::SET_COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .find(|s| s.starts_with("sm75_dsh_ws="))
        .expect("must emit sm75_dsh_ws cookie");
    assert!(ws_set_cookie.contains("Path=/"));
    assert!(
        !ws_set_cookie.to_ascii_lowercase().contains("httponly"),
        "sm75_dsh_ws must NOT be HttpOnly so sm75-brand helper can read it"
    );

    // Unauthenticated root safety-net routes must return 401 (never SPA 200 HTML)
    for path in ["/api/health", "/plugins/events", "/assets/chunk.js", "/manifest.webmanifest"] {
        let r = client.get(format!("{base}{path}")).send().await.unwrap();
        assert_eq!(r.status(), 401, "unauthenticated {path} must return 401");
    }

    // Cross-workspace SSRF blocked with 403 across Referer, X-SM75-Workspace, and sm75_dsh_ws cookie
    let cross_ref = client
        .get(format!("{base}/api/health"))
        .header("cookie", &bob_cookie)
        .header("referer", format!("{base}/dsh/w/{}/", alice_ws.id))
        .send()
        .await
        .unwrap();
    assert_eq!(cross_ref.status(), 403);

    let cross_hdr = client
        .get(format!("{base}/plugins/events"))
        .header("cookie", &bob_cookie)
        .header("x-sm75-workspace", &alice_ws.id)
        .send()
        .await
        .unwrap();
    assert_eq!(cross_hdr.status(), 403);

    let cross_cookie = client
        .get(format!("{base}/assets/chunk.js"))
        .header("cookie", format!("{bob_cookie}; sm75_dsh_ws={}", alice_ws.id))
        .send()
        .await
        .unwrap();
    assert_eq!(cross_cookie.status(), 403);

    // P2-3: DSH proxy routes reject raw `..` / `%2e%2e` traversal with 400 Bad Request
    // (send raw HTTP over TcpStream so reqwest's url::Url doesn't normalize `%2e%2e` client-side)
    for raw_target in [
        format!("/dsh/w/{}/api/%2e%2e/secret", alice_ws.id),
        "/api/%2e%2e/secret".to_string(),
    ] {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req_raw = format!(
            "GET {raw_target} HTTP/1.1\r\nHost: {addr}\r\nCookie: {alice_cookie}\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(req_raw.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.unwrap();
        let head = String::from_utf8_lossy(&buf);
        let status_line = head.lines().next().unwrap_or("");
        assert!(
            status_line.contains(" 400 "),
            "expected 400 Bad Request for {raw_target}, got {status_line:?}"
        );
    }

    // P1-2: Logout clears BOTH sm75_session AND sm75_dsh_ws cookies (Max-Age=0, Path=/)
    let logout_resp = client
        .post(format!("{base}/console-api/auth/logout"))
        .header("cookie", format!("{alice_cookie}; sm75_dsh_ws={}", alice_ws.id))
        .send()
        .await
        .unwrap();
    assert_eq!(logout_resp.status(), 200);
    let set_cookies: Vec<String> = logout_resp
        .headers()
        .get_all(reqwest::header::SET_COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .map(str::to_string)
        .collect();
    assert!(
        set_cookies
            .iter()
            .any(|c| c.starts_with("sm75_session=;") && c.contains("Max-Age=0")),
        "logout must clear sm75_session, got {set_cookies:?}"
    );
    assert!(
        set_cookies
            .iter()
            .any(|c| c.starts_with("sm75_dsh_ws=;") && c.contains("Max-Age=0") && c.contains("Path=/")),
        "logout must clear sm75_dsh_ws, got {set_cookies:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_profiles_resolve_topologies_pure_cli_and_export_import() {
    let dir = temp_test_dir("resolve-cli");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        ..ConsoleConfig::default()
    };
    let (addr, _state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    // 1. TP=4 (4x T10 16G): exact v0.2.1 defaults + zero SM75_* env vars in CLI
    let r_tp4 = client
        .post(format!("{base}/console-api/profiles/resolve"))
        .header("cookie", &admin_cookie)
        .json(&json!({
            "arch": "qwen4",
            "rtConfig": {
                "model_path": "/data/models/qwen4",
                "tp": 4,
                "dp": 1,
                "ep": 4,
                "dcp": 2,
                "spec_adaptive": true
            },
            "hardwareOverride": {
                "gpuCount": 4,
                "perGpuMiB": 16384
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_tp4.status(), 200);
    let j_tp4: Value = r_tp4.json().await.unwrap();
    assert_eq!(j_tp4["ok"], true);
    assert_eq!(j_tp4["resolved"]["tp"]["effective"], 4);
    assert_eq!(j_tp4["resolved"]["dp"]["effective"], 1);
    assert_eq!(j_tp4["resolved"]["ep"]["effective"], 4);
    assert_eq!(j_tp4["resolved"]["dcp"]["effective"], 2);
    assert_eq!(j_tp4["resolved"]["prefill_chunk_tokens"]["effective"], 12288);
    assert_eq!(j_tp4["resolved"]["prefill_ws_mb"]["effective"], 800);
    assert_eq!(j_tp4["resolved"]["spec_adaptive"]["effective"], true);
    let cli_min = j_tp4["reproducibleCliMinimal"].as_str().unwrap();
    let cli_full = j_tp4["reproducibleCliFull"].as_str().unwrap();
    assert!(!cli_min.contains("SM75_"), "minimal CLI must have ZERO SM75_* env vars: {cli_min}");
    assert!(!cli_full.contains("SM75_"), "full CLI must have ZERO SM75_* env vars: {cli_full}");
    assert!(j_tp4["configFingerprint"].as_str().unwrap().len() >= 8);
    assert!(j_tp4["capacityEstimate"].is_object());

    // 2. TP=2, TP=8, DP=2xTP=4
    for (gpus, tp, dp) in [(2, 2, 1), (8, 8, 1), (8, 4, 2)] {
        let resp = client
            .post(format!("{base}/console-api/profiles/resolve"))
            .header("cookie", &admin_cookie)
            .json(&json!({
                "arch": "qwen4",
                "rtConfig": {
                    "model_path": "/data/models/qwen4",
                    "tp": tp,
                    "dp": dp,
                    "ep": tp,
                    "dcp": if tp >= 2 { 2 } else { 1 }
                },
                "hardwareOverride": {
                    "gpuCount": gpus,
                    "perGpuMiB": 16384
                }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let j: Value = resp.json().await.unwrap();
        assert_eq!(j["resolved"]["tp"]["effective"], tp);
        assert_eq!(j["resolved"]["dp"]["effective"], dp);
        assert!(!j["reproducibleCliMinimal"].as_str().unwrap().contains("SM75_"));
    }

    // 3. GET /console-api/runtime/config fallback when engine is stopped (P0-5b camelCase + snake_case)
    let rt_cfg = client
        .get(format!("{base}/console-api/runtime/config"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(rt_cfg.status(), 200);
    let rt_cfg_json: Value = rt_cfg.json().await.unwrap();
    assert_eq!(rt_cfg_json["source"], "console_fallback");
    assert_eq!(rt_cfg_json["running"], false);
    assert_eq!(rt_cfg_json["available"], true);
    assert!(rt_cfg_json["configFingerprint"].as_str().unwrap().len() >= 8);
    assert!(rt_cfg_json["reproducibleCliMinimal"].is_string());
    assert!(rt_cfg_json["reproducibleCliFull"].is_string());
    assert!(rt_cfg_json["resolved"].is_object());
    assert!(rt_cfg_json["activeDebugOverrides"].is_array());
    assert!(rt_cfg_json["tp"].is_number());
    assert!(rt_cfg_json["dp"].is_number());
    assert!(rt_cfg_json["ep"].is_number());
    assert!(rt_cfg_json["dcp"].is_number());

    // 4. Default profile persistence + export/import roundtrip
    let set_def = client
        .post(format!("{base}/console-api/profiles/qwen4-35b-a3b-long/default"))
        .header("cookie", &admin_cookie)
        .json(&json!({ "scope": "both" }))
        .send()
        .await
        .unwrap();
    assert_eq!(set_def.status(), 200);
    let def_json: Value = set_def.json().await.unwrap();
    assert_eq!(def_json["defaultProfile"], "qwen4-35b-a3b-long");
    assert_eq!(def_json["defaultChatProfile"], "qwen4-35b-a3b-long");

    let exp = client
        .get(format!("{base}/console-api/profiles/qwen4-35b-a3b-long/export"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(exp.status(), 200);
    let mut bundle: Value = exp.json().await.unwrap();
    bundle["profiles"][0]["id"] = json!("qwen4-imported-copy");
    bundle["profiles"][0]["name"] = json!("Qwen4 Imported Copy");

    let imp = client
        .post(format!("{base}/console-api/profiles/import"))
        .header("cookie", &admin_cookie)
        .json(&bundle)
        .send()
        .await
        .unwrap();
    assert_eq!(imp.status(), 200);
    let imp_json: Value = imp.json().await.unwrap();
    assert_eq!(imp_json["imported"], 1);

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_monitor_snapshot_7_latency_histograms_and_live_summary() {
    let dir = temp_test_dir("monitor-snap");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        ..ConsoleConfig::default()
    };
    let (addr, state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    let prom_sample = r#"
vllm:num_requests_running{model_name="Qwen4-35B"} 2
vllm:num_requests_waiting{model_name="Qwen4-35B"} 0
vllm:kv_cache_usage_perc{model_name="Qwen4-35B"} 0.25
vllm:prompt_tokens_total{model_name="Qwen4-35B"} 4096
vllm:generation_tokens_total{model_name="Qwen4-35B"} 512
vllm:request_success_total{model_name="Qwen4-35B",finished_reason="stop"} 10
vllm:time_to_first_token_seconds_bucket{model_name="Qwen4-35B",le="0.1"} 4
vllm:time_to_first_token_seconds_bucket{model_name="Qwen4-35B",le="0.5"} 9
vllm:time_to_first_token_seconds_bucket{model_name="Qwen4-35B",le="+Inf"} 10
vllm:time_to_first_token_seconds_count{model_name="Qwen4-35B"} 10
vllm:time_to_first_token_seconds_sum{model_name="Qwen4-35B"} 2.1
vllm:inter_token_latency_seconds_bucket{model_name="Qwen4-35B",le="0.02"} 400
vllm:inter_token_latency_seconds_bucket{model_name="Qwen4-35B",le="0.05"} 500
vllm:inter_token_latency_seconds_bucket{model_name="Qwen4-35B",le="+Inf"} 512
vllm:inter_token_latency_seconds_count{model_name="Qwen4-35B"} 512
vllm:inter_token_latency_seconds_sum{model_name="Qwen4-35B"} 7.5
vllm:request_time_per_output_token_seconds_bucket{model_name="Qwen4-35B",le="0.02"} 8
vllm:request_time_per_output_token_seconds_bucket{model_name="Qwen4-35B",le="+Inf"} 10
vllm:request_time_per_output_token_seconds_count{model_name="Qwen4-35B"} 10
vllm:request_time_per_output_token_seconds_sum{model_name="Qwen4-35B"} 0.16
vllm:e2e_request_latency_seconds_bucket{model_name="Qwen4-35B",le="1.0"} 6
vllm:e2e_request_latency_seconds_bucket{model_name="Qwen4-35B",le="5.0"} 10
vllm:e2e_request_latency_seconds_bucket{model_name="Qwen4-35B",le="+Inf"} 10
vllm:e2e_request_latency_seconds_count{model_name="Qwen4-35B"} 10
vllm:e2e_request_latency_seconds_sum{model_name="Qwen4-35B"} 12.4
vllm:request_queue_time_seconds_bucket{model_name="Qwen4-35B",le="0.01"} 9
vllm:request_queue_time_seconds_bucket{model_name="Qwen4-35B",le="+Inf"} 10
vllm:request_queue_time_seconds_count{model_name="Qwen4-35B"} 10
vllm:request_queue_time_seconds_sum{model_name="Qwen4-35B"} 0.05
vllm:request_prefill_time_seconds_bucket{model_name="Qwen4-35B",le="0.2"} 7
vllm:request_prefill_time_seconds_bucket{model_name="Qwen4-35B",le="+Inf"} 10
vllm:request_prefill_time_seconds_count{model_name="Qwen4-35B"} 10
vllm:request_prefill_time_seconds_sum{model_name="Qwen4-35B"} 1.8
vllm:request_decode_time_seconds_bucket{model_name="Qwen4-35B",le="2.0"} 8
vllm:request_decode_time_seconds_bucket{model_name="Qwen4-35B",le="+Inf"} 10
vllm:request_decode_time_seconds_count{model_name="Qwen4-35B"} 10
vllm:request_decode_time_seconds_sum{model_name="Qwen4-35B"} 10.5
vllm:request_prompt_tokens_bucket{model_name="Qwen4-35B",le="512"} 8
vllm:request_prompt_tokens_bucket{model_name="Qwen4-35B",le="+Inf"} 10
vllm:request_prompt_tokens_count{model_name="Qwen4-35B"} 10
vllm:request_prompt_tokens_sum{model_name="Qwen4-35B"} 4096
vllm:request_generation_tokens_bucket{model_name="Qwen4-35B",le="128"} 9
vllm:request_generation_tokens_bucket{model_name="Qwen4-35B",le="+Inf"} 10
vllm:request_generation_tokens_count{model_name="Qwen4-35B"} 10
vllm:request_generation_tokens_sum{model_name="Qwen4-35B"} 512
"#;
    let now = sm75_console::config::now_ms();
    state
        .telemetry
        .observe("qwen4-35b-a3b-long", prom_sample, now);

    let snap_resp = client
        .get(format!(
            "{base}/console-api/monitor/snapshot?window=300&profile=qwen4-35b-a3b-long"
        ))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(snap_resp.status(), 200);
    let snap: Value = snap_resp.json().await.unwrap();
    assert_eq!(snap["ok"], true);
    let lat = snap["latencyHistograms"].as_object().unwrap();
    assert_eq!(lat.len(), 7, "expected all 7 latency histograms, got {:?}", lat.keys().collect::<Vec<_>>());
    for (k, hist) in lat {
        assert!(
            hist["count"].as_f64().unwrap_or(0.0) > 0.0,
            "latency histogram {k} must have count > 0"
        );
    }
    assert_eq!(snap["lengthHistograms"].as_object().unwrap().len(), 2);

    for live_path in ["/console-api/live-summary", "/console-api/monitor/live"] {
        let live_resp = client
            .get(format!("{base}{live_path}"))
            .header("cookie", &admin_cookie)
            .send()
            .await
            .unwrap();
        assert_eq!(live_resp.status(), 200);
        let live: Value = live_resp.json().await.unwrap();
        assert!(live.get("phase").is_some());
        assert!(live.get("gpuCount").is_some());
        assert!(live.get("pstateLabel").is_some());
    }

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_benchmarks_speedtest_sql_and_benchlocal_route_contracts() {
    let dir = temp_test_dir("bench-routes");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        ..ConsoleConfig::default()
    };
    let (addr, _state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    // SpeedTest status on both canonical and /benchmarks alias
    for path in [
        "/console-api/benchmarks/speedtest/status",
        "/console-api/speedtest/status",
    ] {
        let r = client
            .get(format!("{base}{path}"))
            .header("cookie", &admin_cookie)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 200, "failed on {path}");
        let j: Value = r.json().await.unwrap();
        assert_eq!(j["busy"], false);
        assert_eq!(j["running"], false);
    }

    // SpeedTest import -> history -> patch note -> export CSV (BOM) -> delete
    let imp = client
        .post(format!("{base}/console-api/speedtest/import"))
        .header("cookie", &admin_cookie)
        .json(&json!({
            "runs": [{
                "id": "st-run-1",
                "model": "Qwen4-35B-A3B-NVFP4",
                "timestamp": 1_700_000_000_000i64,
                "notes": "baseline",
                "results": [{
                    "promptLength": 1024,
                    "concurrency": 1,
                    "ttftMs": 42.5,
                    "prefillTps": 4200.0,
                    "decodeTps": 78.2
                }]
            }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(imp.status(), 200);

    let hist = client
        .get(format!("{base}/console-api/speedtest/history"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(hist.status(), 200);
    let hist_j: Value = hist.json().await.unwrap();
    assert!(!hist_j["runs"].as_array().unwrap().is_empty());

    let exp_csv = client
        .get(format!("{base}/console-api/speedtest/export?format=csv"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(exp_csv.status(), 200);
    let csv_j: Value = exp_csv.json().await.unwrap();
    assert!(csv_j["content"].as_str().unwrap().starts_with('\u{FEFF}'));

    // Obsolete SQL benchmark routes were removed in v0.2.2-beta6 and must return 404 NOT_FOUND
    for path in [
        "/console-api/sql-bench/status",
        "/console-api/sql-bench/runs",
        "/console-api/sql-bench/questions",
        "/console-api/benchmarks/sql/status",
    ] {
        let r = client
            .get(format!("{base}{path}"))
            .header("cookie", &admin_cookie)
            .send()
            .await
            .unwrap();
        assert_eq!(
            r.status(),
            reqwest::StatusCode::NOT_FOUND,
            "removed SQL bench route {path} must return 404 NOT_FOUND"
        );
    }

    // Unified extension status endpoint (speedtest only; obsolete sql entry removed)
    let ext = client
        .get(format!("{base}/console-api/benchmarks/extension"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(ext.status(), 200);
    let ext_j: Value = ext.json().await.unwrap();
    assert!(ext_j["speedtest"].is_object());
    assert!(ext_j.get("sql").is_none());

    // BenchLocal catalog & job delete route contract
    let bl = client
        .get(format!("{base}/console-api/benchlocal"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(bl.status(), 200);
    let bl_j: Value = bl.json().await.unwrap();
    assert_eq!(bl_j["protocol"], "sm75-native-v1");
    assert!(bl_j["readinessSummary"].is_object());

    let bl_del = client
        .delete(format!(
            "{base}/console-api/benchlocal/jobs/00000000-0000-0000-0000-000000000001"
        ))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(bl_del.status(), 404);

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_workspace_owner_member_mgmt_preferences_and_security_peer() {
    let dir = temp_test_dir("ws-owner-rbac");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        ..ConsoleConfig::default()
    };
    let (addr, _state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    for u in ["alice", "bob", "charlie"] {
        let r = client
            .post(format!("{base}/console-api/admin/users"))
            .header("cookie", &admin_cookie)
            .json(&json!({ "username": u, "password": "UserPass!1", "role": "user" }))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 201);
    }

    let alice_login = client
        .post(format!("{base}/console-api/auth/login"))
        .json(&json!({ "username": "alice", "password": "UserPass!1" }))
        .send()
        .await
        .unwrap();
    let alice_cookie = extract_cookie(&alice_login);

    let bob_login = client
        .post(format!("{base}/console-api/auth/login"))
        .json(&json!({ "username": "bob", "password": "UserPass!1" }))
        .send()
        .await
        .unwrap();
    let bob_cookie = extract_cookie(&bob_login);
    let bob_id = bob_login.json::<Value>().await.unwrap()["user"]["userId"]
        .as_str()
        .unwrap()
        .to_string();

    // Alice (non-admin) creates a workspace she owns
    let ws_create = client
        .post(format!("{base}/console-api/workspaces"))
        .header("cookie", &alice_cookie)
        .json(&json!({ "name": "Team Alpha", "description": "shared" }))
        .send()
        .await
        .unwrap();
    assert_eq!(ws_create.status(), 201);
    let ws_id = ws_create.json::<Value>().await.unwrap()["workspace"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    // Owner Alice adds Bob using role="member" alias (normalized to "editor") -> 200 OK
    let add_bob = client
        .post(format!("{base}/console-api/workspaces/{ws_id}/members"))
        .header("cookie", &alice_cookie)
        .json(&json!({ "username": "bob", "role": "member" }))
        .send()
        .await
        .unwrap();
    assert_eq!(add_bob.status(), 200);
    let add_bob_j: Value = add_bob.json().await.unwrap();
    let bob_member = add_bob_j["members"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["userId"] == bob_id)
        .expect("bob added to workspace");
    assert_eq!(bob_member["role"], "editor");

    // Non-owner Bob tries to add Charlie -> 403 Forbidden
    let bob_add_charlie = client
        .post(format!("{base}/console-api/workspaces/{ws_id}/members"))
        .header("cookie", &bob_cookie)
        .json(&json!({ "username": "charlie", "role": "viewer" }))
        .send()
        .await
        .unwrap();
    assert_eq!(bob_add_charlie.status(), 403);

    // Non-owner Bob tries to rename workspace -> 403 Forbidden
    let bob_rename = client
        .patch(format!("{base}/console-api/workspaces/{ws_id}"))
        .header("cookie", &bob_cookie)
        .json(&json!({ "name": "Hijacked" }))
        .send()
        .await
        .unwrap();
    assert_eq!(bob_rename.status(), 403);

    // Owner Alice updates Bob to viewer and removes Bob -> 200 OK
    let patch_bob = client
        .patch(format!(
            "{base}/console-api/workspaces/{ws_id}/members/{bob_id}"
        ))
        .header("cookie", &alice_cookie)
        .json(&json!({ "role": "viewer" }))
        .send()
        .await
        .unwrap();
    assert_eq!(patch_bob.status(), 200);

    let rm_bob = client
        .delete(format!(
            "{base}/console-api/workspaces/{ws_id}/members/{bob_id}"
        ))
        .header("cookie", &alice_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(rm_bob.status(), 200);

    // Preferences partial merge semantics
    let p1 = client
        .put(format!("{base}/console-api/me/preferences"))
        .header("cookie", &alice_cookie)
        .json(&json!({ "fontPx": 16 }))
        .send()
        .await
        .unwrap();
    assert_eq!(p1.status(), 200);
    let p2 = client
        .put(format!("{base}/console-api/me/preferences"))
        .header("cookie", &alice_cookie)
        .json(&json!({ "theme": "light", "sidebarCollapsed": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(p2.status(), 200);
    let got_prefs: Value = client
        .get(format!("{base}/console-api/me/preferences"))
        .header("cookie", &alice_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(got_prefs["fontPx"], 16);
    assert_eq!(got_prefs["theme"], "light");
    assert_eq!(got_prefs["sidebarCollapsed"], true);

    // GET /console-api/security includes peer IP
    let sec = client
        .get(format!("{base}/console-api/security"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(sec.status(), 200);
    let sec_j: Value = sec.json().await.unwrap();
    assert_eq!(sec_j["peer"], "127.0.0.1");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_gateway_min_p_passthrough_and_reasoning_delta_aliases() {
    let body = build_chat_upstream_body(
        "Qwen4-35B-A3B-NVFP4",
        vec![json!({"role": "user", "content": "hi"})],
        &json!({
            "temperature": 0.6,
            "top_p": 0.95,
            "min_p": 0.05,
            "top_k": 20,
            "reasoning_effort": "medium",
            "api_key": "must_be_dropped"
        }),
    );
    assert_eq!(body["min_p"], 0.05);
    assert_eq!(body["top_k"], 20);
    assert_eq!(body["reasoning_effort"], "medium");
    assert!(body.get("api_key").is_none());

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut usage = None;

    consume_chat_sse_line(
        r#"data: {"choices":[{"delta":{"reasoning":"step1 "}}]}"#,
        &mut content,
        &mut reasoning,
        &mut usage,
    );
    consume_chat_sse_line(
        r#"data: {"choices":[{"delta":{"reasoning_content":"step2"}}]}"#,
        &mut content,
        &mut reasoning,
        &mut usage,
    );
    consume_chat_sse_line(
        r#"data: {"choices":[{"delta":{"content":"answer"}}],"usage":{"prompt_tokens":10,"completion_tokens":3}}"#,
        &mut content,
        &mut reasoning,
        &mut usage,
    );

    assert_eq!(reasoning, "step1 step2");
    assert_eq!(content, "answer");
    assert_eq!(usage.unwrap()["completion_tokens"], 3);
}

// ============================================================================
// v0.2.2-beta4 Integration Tests: FP16 Defaults, ModelScope Default & DSH Fusion
// ============================================================================

#[tokio::test]
async fn test_beta4_fp16_defaults_qwen38_guard_and_explicit_int8_roundtrip() {
    let dir = temp_test_dir("beta4-fp16-schema");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        ..ConsoleConfig::default()
    };
    let (addr, _state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    // 1. Default /console-api/rt-schema reports fp16 for dense_quant and lm_head_quant
    let schema_resp = client
        .get(format!(
            "{base}/console-api/rt-schema?arch=qwen4&gpuCount=4&vramMiB=16384"
        ))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(schema_resp.status(), 200);
    let schema: Value = schema_resp.json().await.unwrap();
    let params = schema["parameters"].as_array().unwrap();
    let dense_param = params
        .iter()
        .find(|p| p["key"] == "dense_quant")
        .expect("dense_quant schema parameter");
    let lm_head_param = params
        .iter()
        .find(|p| p["key"] == "lm_head_quant")
        .expect("lm_head_quant schema parameter");
    assert_eq!(dense_param["default"], "fp16");
    assert_eq!(lm_head_param["default"], "fp16");
    assert_eq!(schema["presets"]["4xT10"]["dense_quant"], "fp16");
    assert_eq!(schema["presets"]["4xT10"]["lm_head_quant"], "fp16");
    assert_eq!(schema["presets"]["recommendedLong"]["dense_quant"], "fp16");
    assert_eq!(schema["presets"]["recommendedLong"]["lm_head_quant"], "fp16");

    // 2. Built-in 4x16G scene profiles: ALL 6 cards (including qwen38-27b-multi FP8, which now
    //    executes native 1-byte Humming FP8 weights ~6.88 GiB/GPU at TP=4) default to native
    //    lossless fp16_quality (INT8 Turbo OFF).
    let builtins_4x16 = sm75_console::rt_schema::builtin_scene_profiles(4, Some(16_384));
    assert_eq!(builtins_4x16.len(), 6);
    for prof in &builtins_4x16 {
        assert_eq!(
            prof.rt_config.precision_mode, "fp16_quality",
            "{} must default to precision_mode=fp16_quality",
            prof.id
        );
        assert_eq!(
            prof.rt_config.dense_quant, "fp16",
            "{} must default to dense_quant=fp16",
            prof.id
        );
        assert_eq!(
            prof.rt_config.lm_head_quant, "fp16",
            "{} must default to lm_head_quant=fp16",
            prof.id
        );
    }

    // Verify GET /console-api/profiles returns all 6 seeded built-in profiles with native fp16 defaults.
    let list_resp = client
        .get(format!("{base}/console-api/profiles"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(list_resp.status(), 200);
    let list_json: Value = list_resp.json().await.unwrap();
    let profiles = list_json["profiles"].as_array().unwrap();
    for id in [
        "qwen4-35b-a3b-long",
        "qwen4-35b-a3b-multi",
        "qwen38-27b-long",
        "qwen38-27b-multi",
        "muse-glimmer-1.5-30b-long",
        "muse-glimmer-1.5-30b-multi",
    ] {
        let p = profiles
            .iter()
            .find(|item| item["id"] == id)
            .unwrap_or_else(|| panic!("missing built-in profile {id}"));
        assert_eq!(p["rtConfig"]["precision_mode"], "fp16_quality");
        assert_eq!(p["rtConfig"]["dense_quant"], "fp16");
        assert_eq!(p["rtConfig"]["lm_head_quant"], "fp16");
    }

    // 3. Explicit int8-group128 / w8a16 profile validates & saves cleanly
    let custom_payload = json!({
        "id": "custom-int8-w8a16",
        "name": "Qwen4 Explicit INT8/W8A16",
        "isPersonal": true,
        "rtConfig": {
            "model_path": "/data/models/Qwen4-35B-A3B-NVFP4",
            "served_model_name": "Qwen4-35B-A3B-NVFP4",
            "arch": "qwen4",
            "quant": "nvfp4",
            "tp": 1,
            "dp": 1,
            "ep": 1,
            "dcp": 1,
            "dense_quant": "int8-group128",
            "lm_head_quant": "w8a16"
        }
    });

    let val_resp = client
        .post(format!("{base}/console-api/profiles/validate"))
        .header("cookie", &admin_cookie)
        .json(&custom_payload)
        .send()
        .await
        .unwrap();
    assert_eq!(val_resp.status(), 200);
    let val_json: Value = val_resp.json().await.unwrap();
    assert_eq!(val_json["ok"], true);
    assert_eq!(val_json["profile"]["rtConfig"]["dense_quant"], "int8-group128");
    assert_eq!(val_json["profile"]["rtConfig"]["lm_head_quant"], "w8a16");

    let save_resp = client
        .post(format!("{base}/console-api/profiles"))
        .header("cookie", &admin_cookie)
        .json(&custom_payload)
        .send()
        .await
        .unwrap();
    assert_eq!(save_resp.status(), 200);
    let save_json: Value = save_resp.json().await.unwrap();
    assert_eq!(save_json["profile"]["id"], "custom-int8-w8a16");
    assert_eq!(
        save_json["profile"]["rtConfig"]["dense_quant"],
        "int8-group128"
    );
    assert_eq!(save_json["profile"]["rtConfig"]["lm_head_quant"], "w8a16");

    let list_after: Value = client
        .get(format!("{base}/console-api/profiles"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let saved = list_after["profiles"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["id"] == "custom-int8-w8a16")
        .expect("saved custom profile must persist");
    assert_eq!(saved["rtConfig"]["dense_quant"], "int8-group128");
    assert_eq!(saved["rtConfig"]["lm_head_quant"], "w8a16");

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_beta4_default_settings_modelscope_source() {
    let dir = temp_test_dir("beta4-modelscope-default");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        ..ConsoleConfig::default()
    };
    let (addr, state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    let settings_db = state.db.get_settings(&dir).unwrap();
    assert_eq!(settings_db.source, "modelscope");

    let resp = client
        .get(format!("{base}/console-api/settings"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["source"], "modelscope");

    // Admin can still switch to huggingface and back cleanly
    let put_hf = client
        .put(format!("{base}/console-api/settings"))
        .header("cookie", &admin_cookie)
        .json(&json!({ "source": "huggingface" }))
        .send()
        .await
        .unwrap();
    assert_eq!(put_hf.status(), 200);
    assert_eq!(put_hf.json::<Value>().await.unwrap()["source"], "huggingface");

    let put_ms = client
        .put(format!("{base}/console-api/settings"))
        .header("cookie", &admin_cookie)
        .json(&json!({ "source": "modelscope" }))
        .send()
        .await
        .unwrap();
    assert_eq!(put_ms.status(), 200);
    assert_eq!(put_ms.json::<Value>().await.unwrap()["source"], "modelscope");

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_beta4_dsh_cold_overview_skills_crud_isolation_and_plugin_toggle_rbac() {
    let dir = temp_test_dir("beta4-dsh-fusion");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        // Point worker script to a non-existent path to prove cold routes NEVER spawn Node
        dsh_worker_script: dir.join("nonexistent-launch-worker.mjs"),
        ..ConsoleConfig::default()
    };
    let (addr, state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    for u in ["alice", "bob"] {
        let r = client
            .post(format!("{base}/console-api/admin/users"))
            .header("cookie", &admin_cookie)
            .json(&json!({ "username": u, "password": "UserPass!1", "role": "user" }))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 201);
    }

    let alice_login = client
        .post(format!("{base}/console-api/auth/login"))
        .json(&json!({ "username": "alice", "password": "UserPass!1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(alice_login.status(), 200);
    let alice_cookie = extract_cookie(&alice_login);
    let alice_id = alice_login.json::<Value>().await.unwrap()["user"]["userId"]
        .as_str()
        .unwrap()
        .to_string();
    let alice_ws = state
        .db
        .list_workspaces_for_user(&alice_id, false)
        .unwrap()
        .into_iter()
        .next()
        .expect("alice personal workspace");

    let bob_login = client
        .post(format!("{base}/console-api/auth/login"))
        .json(&json!({ "username": "bob", "password": "UserPass!1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(bob_login.status(), 200);
    let bob_cookie = extract_cookie(&bob_login);

    // 1. Cold GET /console-api/dsh/overview returns human workspaceName + standby without spawning Node
    let ov_resp = client
        .get(format!("{base}/console-api/dsh/overview"))
        .header("cookie", &alice_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(ov_resp.status(), 200);
    let ov: Value = ov_resp.json().await.unwrap();
    assert_eq!(ov["ok"], true);
    assert_eq!(ov["workspaceId"], alice_ws.id);
    assert_eq!(ov["workspaceName"], alice_ws.name);
    assert_ne!(ov["workspaceName"], alice_ws.id);
    assert_eq!(ov["workerState"], "standby");
    assert_eq!(ov["busy"], false);
    assert_eq!(ov["harnessVersion"], "0.4.0-rc.2");
    assert_eq!(ov["mcpCount"], 0);
    assert_eq!(ov["enabledMcpCount"], 0);
    assert_eq!(ov["pluginCount"], 0);
    assert_eq!(ov["skillCount"], 0);
    assert_eq!(ov["sessionCount"], 0);
    assert!(
        state.dsh_pool.list_workers(None).await.is_empty(),
        "GET /console-api/dsh/overview must NOT cold-spawn Node"
    );

    // Cold GET /console-api/dsh/mcp & /console-api/plugins/dsh return clean standby payloads
    let cold_mcp: Value = client
        .get(format!("{base}/console-api/dsh/mcp"))
        .header("cookie", &alice_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cold_mcp["ok"], true);
    assert_eq!(cold_mcp["workerRunning"], false);
    assert_eq!(cold_mcp["servers"], json!([]));

    let cold_plugins_user: Value = client
        .get(format!("{base}/console-api/plugins/dsh"))
        .header("cookie", &alice_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cold_plugins_user["ok"], true);
    assert_eq!(cold_plugins_user["workerRunning"], false);
    assert_eq!(cold_plugins_user["canManage"], false);
    assert_eq!(cold_plugins_user["plugins"], json!([]));

    let cold_plugins_admin: Value = client
        .get(format!("{base}/console-api/plugins/dsh"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cold_plugins_admin["canManage"], true);

    // 2. Native workspace skill CRUD works when worker is cold
    let initial_skills: Value = client
        .get(format!("{base}/console-api/dsh/skills"))
        .header("cookie", &alice_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(initial_skills["ok"], true);
    assert_eq!(initial_skills["workspaceId"], alice_ws.id);
    assert!(initial_skills["skills"].as_array().unwrap().is_empty());

    let skill_md =
        "---\nname: SQL Helper\ndescription: Helps author DuckDB queries\n---\n# Instructions\nUse DuckDB SQL.\n";
    let put_skill = client
        .put(format!("{base}/console-api/dsh/skills/sql-helper"))
        .header("cookie", &alice_cookie)
        .json(&json!({ "content": skill_md }))
        .send()
        .await
        .unwrap();
    assert_eq!(put_skill.status(), 200);
    let put_body: Value = put_skill.json().await.unwrap();
    assert_eq!(put_body["ok"], true);
    assert_eq!(put_body["skill"]["slug"], "sql-helper");
    assert_eq!(put_body["skill"]["name"], "SQL Helper");
    assert_eq!(put_body["skill"]["description"], "Helps author DuckDB queries");
    assert_eq!(put_body["skill"]["source"], "workspace");
    assert_eq!(put_body["skill"]["editable"], true);
    assert_eq!(put_body["skill"]["content"], skill_md);

    // List reflects created skill and overview reflects skillCount == 1 (still standby!)
    let listed_skills: Value = client
        .get(format!("{base}/console-api/dsh/skills"))
        .header("cookie", &alice_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let skills_arr = listed_skills["skills"].as_array().unwrap();
    assert_eq!(skills_arr.len(), 1);
    assert_eq!(skills_arr[0]["slug"], "sql-helper");
    assert_eq!(skills_arr[0]["name"], "SQL Helper");

    let ov_after_skill: Value = client
        .get(format!("{base}/console-api/dsh/overview"))
        .header("cookie", &alice_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ov_after_skill["skillCount"], 1);
    assert_eq!(ov_after_skill["workerState"], "standby");
    assert!(state.dsh_pool.list_workers(None).await.is_empty());

    // 3. Reject path traversal slugs & cross-origin CSRF
    for bad_slug in ["..%2Fevil", "evil.dot", "a%2Fb"] {
        let bad_put = client
            .put(format!("{base}/console-api/dsh/skills/{bad_slug}"))
            .header("cookie", &alice_cookie)
            .json(&json!({ "content": "# bad" }))
            .send()
            .await
            .unwrap();
        assert_eq!(
            bad_put.status(),
            400,
            "PUT /console-api/dsh/skills/{bad_slug} must return 400"
        );
        let bad_del = client
            .delete(format!("{base}/console-api/dsh/skills/{bad_slug}"))
            .header("cookie", &alice_cookie)
            .send()
            .await
            .unwrap();
        assert_eq!(
            bad_del.status(),
            400,
            "DELETE /console-api/dsh/skills/{bad_slug} must return 400"
        );
    }

    let csrf_bad = client
        .put(format!("{base}/console-api/dsh/skills/csrf-test"))
        .header("cookie", &alice_cookie)
        .header("origin", "http://evil.example")
        .json(&json!({ "content": "# csrf" }))
        .send()
        .await
        .unwrap();
    assert_eq!(csrf_bad.status(), 403);

    // 4. Enforce strict workspace isolation between users (bob cannot read/write/delete alice's workspace)
    let bob_own_skills: Value = client
        .get(format!("{base}/console-api/dsh/skills"))
        .header("cookie", &bob_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(bob_own_skills["skills"].as_array().unwrap().is_empty());

    let bob_read_alice = client
        .get(format!(
            "{base}/console-api/dsh/skills?workspaceId={}",
            alice_ws.id
        ))
        .header("cookie", &bob_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(bob_read_alice.status(), 403);

    let bob_put_alice = client
        .put(format!(
            "{base}/console-api/dsh/skills/hijack?workspaceId={}",
            alice_ws.id
        ))
        .header("cookie", &bob_cookie)
        .json(&json!({ "content": "# hijack" }))
        .send()
        .await
        .unwrap();
    assert_eq!(bob_put_alice.status(), 403);

    let bob_del_alice = client
        .delete(format!(
            "{base}/console-api/dsh/skills/sql-helper?workspaceId={}",
            alice_ws.id
        ))
        .header("cookie", &bob_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(bob_del_alice.status(), 403);

    let bob_ov_alice = client
        .get(format!(
            "{base}/console-api/dsh/overview?workspaceId={}",
            alice_ws.id
        ))
        .header("cookie", &bob_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(bob_ov_alice.status(), 403);

    // 5. Alice deletes her own skill cleanly
    let del_ok = client
        .delete(format!("{base}/console-api/dsh/skills/sql-helper"))
        .header("cookie", &alice_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(del_ok.status(), 200);
    let del_j: Value = del_ok.json().await.unwrap();
    assert_eq!(del_j["ok"], true);
    assert_eq!(del_j["deleted"], true);

    let del_again: Value = client
        .delete(format!("{base}/console-api/dsh/skills/sql-helper"))
        .header("cookie", &alice_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(del_again["deleted"], false);

    // 6. POST /console-api/plugins/dsh/toggle rejects non-admin with 403 Forbidden
    let user_toggle = client
        .post(format!("{base}/console-api/plugins/dsh/toggle"))
        .header("cookie", &alice_cookie)
        .json(&json!({ "id": "demo-plugin", "enabled": false }))
        .send()
        .await
        .unwrap();
    assert_eq!(user_toggle.status(), 403);

    // Admin disabling protected sm75-workbench is also rejected with 403
    let admin_disable_core = client
        .post(format!("{base}/console-api/plugins/dsh/toggle"))
        .header("cookie", &admin_cookie)
        .json(&json!({ "id": "sm75-workbench", "enabled": false }))
        .send()
        .await
        .unwrap();
    assert_eq!(admin_disable_core.status(), 403);

    // Invalid MCP ID / transport rejected cleanly before worker spawn
    let bad_mcp_id = client
        .put(format!("{base}/console-api/dsh/mcp/..%2Fevil"))
        .header("cookie", &alice_cookie)
        .json(&json!({ "transport": "stdio", "command": "echo" }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_mcp_id.status(), 400);

    let bad_mcp_transport = client
        .put(format!("{base}/console-api/dsh/mcp/demo-mcp"))
        .header("cookie", &alice_cookie)
        .json(&json!({ "transport": "websocket", "url": "ws://127.0.0.1:9999" }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_mcp_transport.status(), 400);

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// v0.2.2-beta6 Integration Tests: Default Sampling, Pack Cache & SpeedTest App
// ============================================================================

struct EnvVarGuard {
    key: &'static str,
    prev: Option<String>,
}

impl EnvVarGuard {
    fn set(key: &'static str, value: &str) -> Self {
        let prev = std::env::var(key).ok();
        std::env::set_var(key, value);
        Self { key, prev }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        if let Some(ref val) = self.prev {
            std::env::set_var(self.key, val);
        } else {
            std::env::remove_var(self.key);
        }
    }
}

#[tokio::test]
async fn test_beta6_global_and_personal_sampling_settings_and_preferences() {
    let dir = temp_test_dir("beta6-sampling");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        ..ConsoleConfig::default()
    };
    let (addr, _state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    // Create a non-admin user alice
    let create_alice = client
        .post(format!("{base}/console-api/admin/users"))
        .header("cookie", &admin_cookie)
        .json(&json!({ "username": "alice", "password": "UserPass!1", "role": "user" }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_alice.status(), 201);

    let alice_login = client
        .post(format!("{base}/console-api/auth/login"))
        .json(&json!({ "username": "alice", "password": "UserPass!1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(alice_login.status(), 200);
    let alice_cookie = extract_cookie(&alice_login);

    // 1. Admin updates global defaultSampling via PUT /console-api/settings
    let put_global = client
        .put(format!("{base}/console-api/settings"))
        .header("cookie", &admin_cookie)
        .json(&json!({
            "defaultSampling": {
                "temperature": 0.65,
                "top_p": 0.9,
                "max_tokens": 4096,
                "system_prompt": "Global concise assistant.",
                "apply_to_gateway": true
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(put_global.status(), 200);
    let put_global_j: Value = put_global.json().await.unwrap();
    assert_eq!(put_global_j["defaultSampling"]["temperature"], 0.65);
    assert_eq!(put_global_j["defaultSampling"]["top_p"], 0.9);
    assert_eq!(put_global_j["defaultSampling"]["max_tokens"], 4096);
    assert_eq!(
        put_global_j["defaultSampling"]["system_prompt"],
        "Global concise assistant."
    );
    assert_eq!(put_global_j["defaultSampling"]["apply_to_gateway"], true);

    // 2. Non-admin reads defaultSampling via GET /console-api/settings & gets 403 on PUT
    let user_get_settings = client
        .get(format!("{base}/console-api/settings"))
        .header("cookie", &alice_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(user_get_settings.status(), 200);
    let user_settings_j: Value = user_get_settings.json().await.unwrap();
    assert_eq!(user_settings_j["defaultSampling"]["temperature"], 0.65);
    assert_eq!(user_settings_j["defaultSampling"]["top_p"], 0.9);
    assert_eq!(user_settings_j["defaultSampling"]["max_tokens"], 4096);
    assert_eq!(
        user_settings_j["defaultSampling"]["system_prompt"],
        "Global concise assistant."
    );
    assert_eq!(user_settings_j["defaultSampling"]["apply_to_gateway"], true);
    assert!(
        user_settings_j.get("resolvedRoots").is_none(),
        "non-admin GET /console-api/settings must not expose admin-only resolvedRoots"
    );

    let user_put_settings = client
        .put(format!("{base}/console-api/settings"))
        .header("cookie", &alice_cookie)
        .json(&json!({
            "defaultSampling": {
                "temperature": 0.1
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(user_put_settings.status(), 403);

    // 3. Non-admin updates personal defaultSampling via PUT /console-api/me/preferences
    //    `apply_to_gateway: true` must be stripped for non-admin, while global + effective merge cleanly.
    let put_prefs = client
        .put(format!("{base}/console-api/me/preferences"))
        .header("cookie", &alice_cookie)
        .json(&json!({
            "defaultSampling": {
                "temperature": 0.25,
                "max_tokens": 2048,
                "apply_to_gateway": true
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(put_prefs.status(), 200);
    let prefs_j: Value = put_prefs.json().await.unwrap();
    assert_eq!(prefs_j["defaultSampling"]["temperature"], 0.25);
    assert_eq!(prefs_j["defaultSampling"]["max_tokens"], 2048);
    assert_eq!(
        prefs_j["defaultSampling"]["apply_to_gateway"], false,
        "apply_to_gateway must be stripped for non-admin personal preferences"
    );
    assert_eq!(prefs_j["globalDefaultSampling"]["temperature"], 0.65);
    assert_eq!(prefs_j["globalDefaultSampling"]["top_p"], 0.9);
    assert_eq!(prefs_j["globalDefaultSampling"]["max_tokens"], 4096);
    assert_eq!(
        prefs_j["globalDefaultSampling"]["system_prompt"],
        "Global concise assistant."
    );
    assert_eq!(prefs_j["globalDefaultSampling"]["apply_to_gateway"], true);
    assert_eq!(prefs_j["effectiveSampling"]["temperature"], 0.25);
    assert_eq!(prefs_j["effectiveSampling"]["top_p"], 0.9);
    assert_eq!(prefs_j["effectiveSampling"]["max_tokens"], 2048);
    assert_eq!(
        prefs_j["effectiveSampling"]["system_prompt"],
        "Global concise assistant."
    );
    assert_eq!(prefs_j["effectiveSampling"]["apply_to_gateway"], true);

    // GET /console-api/me/preferences reflects the persisted merge
    let get_prefs = client
        .get(format!("{base}/console-api/me/preferences"))
        .header("cookie", &alice_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(get_prefs.status(), 200);
    let get_prefs_j: Value = get_prefs.json().await.unwrap();
    assert_eq!(get_prefs_j["defaultSampling"]["temperature"], 0.25);
    assert_eq!(get_prefs_j["defaultSampling"]["apply_to_gateway"], false);
    assert_eq!(get_prefs_j["effectiveSampling"]["top_p"], 0.9);
    assert_eq!(get_prefs_j["effectiveSampling"]["max_tokens"], 2048);

    // Creating a conversation inherits effectiveSampling (merged user + global defaults)
    let conv_resp = client
        .post(format!("{base}/console-api/conversations"))
        .header("cookie", &alice_cookie)
        .json(&json!({ "title": "Inherited Sampling Chat" }))
        .send()
        .await
        .unwrap();
    assert_eq!(conv_resp.status(), 201);
    let conv_j: Value = conv_resp.json().await.unwrap();
    assert_eq!(
        conv_j["conversation"]["systemPrompt"],
        "Global concise assistant."
    );
    assert_eq!(conv_j["conversation"]["sampling"]["temperature"], 0.25);
    assert_eq!(conv_j["conversation"]["sampling"]["top_p"], 0.9);
    assert_eq!(conv_j["conversation"]["sampling"]["max_tokens"], 2048);

    // 4. Invalid out-of-range sampling payloads return 400 on both settings and preferences
    for bad_sampling in [
        json!({ "temperature": 2.5 }),
        json!({ "temperature": -0.1 }),
        json!({ "top_p": 0.0 }),
        json!({ "top_p": 1.5 }),
        json!({ "max_tokens": 1_000_001 }),
        json!({ "system_prompt": "bad\0null" }),
    ] {
        let bad_admin = client
            .put(format!("{base}/console-api/settings"))
            .header("cookie", &admin_cookie)
            .json(&json!({ "defaultSampling": bad_sampling }))
            .send()
            .await
            .unwrap();
        assert_eq!(
            bad_admin.status(),
            400,
            "admin PUT /console-api/settings must reject invalid sampling {bad_sampling}"
        );

        let bad_user = client
            .put(format!("{base}/console-api/me/preferences"))
            .header("cookie", &alice_cookie)
            .json(&json!({ "defaultSampling": bad_sampling }))
            .send()
            .await
            .unwrap();
        assert_eq!(
            bad_user.status(),
            400,
            "user PUT /console-api/me/preferences must reject invalid sampling {bad_sampling}"
        );
    }

    // Clearing personal defaultSampling reverts effectiveSampling cleanly back to global
    let clear_prefs = client
        .put(format!("{base}/console-api/me/preferences"))
        .header("cookie", &alice_cookie)
        .json(&json!({ "defaultSampling": null }))
        .send()
        .await
        .unwrap();
    assert_eq!(clear_prefs.status(), 200);
    let clear_j: Value = clear_prefs.json().await.unwrap();
    assert!(clear_j["defaultSampling"].is_null());
    assert_eq!(clear_j["effectiveSampling"]["temperature"], 0.65);
    assert_eq!(clear_j["effectiveSampling"]["max_tokens"], 4096);

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_beta6_unified_model_roots_and_pack_cache_storage_api() {
    let dir = temp_test_dir("beta6-pack-storage");
    let pack_dir = dir.join("pack-cache");
    fs::create_dir_all(&pack_dir).unwrap();
    let pack_dir_str = pack_dir.to_string_lossy().to_string();
    let _pack_env_guard = EnvVarGuard::set("SM75_PACK_CACHE_DIR", &pack_dir_str);

    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        ..ConsoleConfig::default()
    };
    let (addr, _state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    // Create non-admin user alice for RBAC checks
    let create_alice = client
        .post(format!("{base}/console-api/admin/users"))
        .header("cookie", &admin_cookie)
        .json(&json!({ "username": "alice", "password": "UserPass!1", "role": "user" }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_alice.status(), 201);
    let alice_login = client
        .post(format!("{base}/console-api/auth/login"))
        .json(&json!({ "username": "alice", "password": "UserPass!1" }))
        .send()
        .await
        .unwrap();
    let alice_cookie = extract_cookie(&alice_login);

    // 1. Admin GET /console-api/settings returns resolvedRoots & packCacheMaxGb
    let settings_resp = client
        .get(format!("{base}/console-api/settings"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(settings_resp.status(), 200);
    let settings_j: Value = settings_resp.json().await.unwrap();
    assert_eq!(settings_j["packCacheMaxGb"], 0);
    assert!(settings_j["resolvedRoots"].is_object());
    assert!(settings_j["resolvedRoots"]["modelscopeModelsDir"].is_string());
    assert!(settings_j["resolvedRoots"]["huggingfaceModelsDir"].is_string());
    assert!(
        !settings_j["resolvedRoots"]["scannedRoots"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert_eq!(settings_j["resolvedRoots"]["packCacheDir"], pack_dir_str);

    // Admin updates packCacheMaxGb cleanly (and out-of-range returns 400)
    let bad_quota = client
        .put(format!("{base}/console-api/settings"))
        .header("cookie", &admin_cookie)
        .json(&json!({ "packCacheMaxGb": 20000 }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_quota.status(), 400);

    let put_quota = client
        .put(format!("{base}/console-api/settings"))
        .header("cookie", &admin_cookie)
        .json(&json!({ "packCacheMaxGb": 64 }))
        .send()
        .await
        .unwrap();
    assert_eq!(put_quota.status(), 200);
    assert_eq!(put_quota.json::<Value>().await.unwrap()["packCacheMaxGb"], 64);

    // 2. Create dummy .sm75pack group + .sm75pack.tmp-999999-1 in temp pack dir
    let pack_rank0 = pack_dir.join("rank0-0123456789abcdef.sm75pack");
    let pack_rank1 = pack_dir.join("rank1-0123456789abcdef.sm75pack");
    let stale_tmp = pack_dir.join("rank0-fedcba9876543210.sm75pack.tmp-999999-1");
    fs::write(&pack_rank0, vec![0u8; 2048]).unwrap();
    fs::write(&pack_rank1, vec![0u8; 2048]).unwrap();
    fs::write(&stale_tmp, vec![0u8; 512]).unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(25)).await;

    // Non-admin gets 403 on pack-cache read and prune
    assert_eq!(
        client
            .get(format!("{base}/console-api/storage/pack-cache"))
            .header("cookie", &alice_cookie)
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        client
            .post(format!("{base}/console-api/storage/pack-cache/prune"))
            .header("cookie", &alice_cookie)
            .json(&json!({ "mode": "stale_tmp" }))
            .send()
            .await
            .unwrap()
            .status(),
        403
    );

    // 3. Admin GET /console-api/storage/pack-cache lists both the pack group and stale temp
    let list_resp = client
        .get(format!("{base}/console-api/storage/pack-cache"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(list_resp.status(), 200);
    let list_j: Value = list_resp.json().await.unwrap();
    assert_eq!(list_j["cacheDir"], pack_dir_str);
    assert_eq!(list_j["maxGb"], 64);
    assert_eq!(list_j["totalPackBytes"], 4096);
    assert_eq!(list_j["staleTmpBytes"], 512);
    assert_eq!(list_j["totalBytes"], 4608);
    let groups = list_j["groups"].as_array().unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0]["fingerprintShort"], "0123456789abcdef");
    assert_eq!(groups[0]["rankCount"], 2);
    assert_eq!(groups[0]["totalBytes"], 4096);
    assert_eq!(groups[0]["inUse"], false);
    assert_eq!(
        groups[0]["files"],
        json!([
            "rank0-0123456789abcdef.sm75pack",
            "rank1-0123456789abcdef.sm75pack"
        ])
    );
    let temps = list_j["staleTemps"].as_array().unwrap();
    assert_eq!(temps.len(), 1);
    assert_eq!(
        temps[0]["name"],
        "rank0-fedcba9876543210.sm75pack.tmp-999999-1"
    );
    assert_eq!(temps[0]["sizeBytes"], 512);
    assert_eq!(temps[0]["locked"], false);

    // Invalid prune mode rejected with 400
    assert_eq!(
        client
            .post(format!("{base}/console-api/storage/pack-cache/prune"))
            .header("cookie", &admin_cookie)
            .json(&json!({ "mode": "unsupported" }))
            .send()
            .await
            .unwrap()
            .status(),
        400
    );

    // 4. Prune mode: "stale_tmp" removes only the stale temp file
    let prune_tmp = client
        .post(format!("{base}/console-api/storage/pack-cache/prune"))
        .header("cookie", &admin_cookie)
        .json(&json!({ "mode": "stale_tmp" }))
        .send()
        .await
        .unwrap();
    assert_eq!(prune_tmp.status(), 200);
    let prune_tmp_j: Value = prune_tmp.json().await.unwrap();
    assert_eq!(prune_tmp_j["ok"], true);
    assert_eq!(prune_tmp_j["removedFiles"], 1);
    assert_eq!(prune_tmp_j["removedGroups"], 0);
    assert_eq!(prune_tmp_j["freedBytes"], 512);
    assert_eq!(prune_tmp_j["remainingBytes"], 4096);
    assert!(!stale_tmp.exists(), "stale tmp file must be deleted");
    assert!(pack_rank0.exists() && pack_rank1.exists());

    // 5. Prune mode: "all_inactive" removes the inactive pack group cleanly
    let prune_all = client
        .post(format!("{base}/console-api/storage/pack-cache/prune"))
        .header("cookie", &admin_cookie)
        .json(&json!({ "mode": "all_inactive" }))
        .send()
        .await
        .unwrap();
    assert_eq!(prune_all.status(), 200);
    let prune_all_j: Value = prune_all.json().await.unwrap();
    assert_eq!(prune_all_j["ok"], true);
    assert_eq!(prune_all_j["removedGroups"], 1);
    assert_eq!(prune_all_j["removedFiles"], 2);
    assert_eq!(prune_all_j["freedBytes"], 4096);
    assert_eq!(prune_all_j["remainingBytes"], 0);
    assert_eq!(prune_all_j["skippedActive"], json!([]));
    assert!(!pack_rank0.exists() && !pack_rank1.exists());

    // Verify summary is now empty
    let after_list: Value = client
        .get(format!("{base}/console-api/storage/pack-cache"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(after_list["groups"].as_array().unwrap().is_empty());
    assert!(after_list["staleTemps"].as_array().unwrap().is_empty());
    assert_eq!(after_list["totalBytes"], 0);

    drop(_pack_env_guard);

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_beta6_original_speedtest_app_routes_and_history_bridge_compat() {
    let dir = temp_test_dir("beta6-speedtest-app");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        speedtest_app_dir: dir.join("missing-speedtest-app"),
        speedtest_server_script: dir.join("missing-speedtest-server.py"),
        ..ConsoleConfig::default()
    };
    let (addr, _state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    // Create non-admin user alice
    let create_alice = client
        .post(format!("{base}/console-api/admin/users"))
        .header("cookie", &admin_cookie)
        .json(&json!({ "username": "alice", "password": "UserPass!1", "role": "user" }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_alice.status(), 201);
    let alice_login = client
        .post(format!("{base}/console-api/auth/login"))
        .json(&json!({ "username": "alice", "password": "UserPass!1" }))
        .send()
        .await
        .unwrap();
    let alice_cookie = extract_cookie(&alice_login);

    // 1. GET /console-api/speedtest/app-status: unauth 401, non-admin 403, admin 200
    assert_eq!(
        client
            .get(format!("{base}/console-api/speedtest/app-status"))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    assert_eq!(
        client
            .get(format!("{base}/console-api/speedtest/app-status"))
            .header("cookie", &alice_cookie)
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    let app_status = client
        .get(format!("{base}/console-api/speedtest/app-status"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(app_status.status(), 200);
    let app_status_j: Value = app_status.json().await.unwrap();
    assert!(app_status_j["installed"].is_boolean());
    assert_eq!(app_status_j["running"], false);
    assert_eq!(app_status_j["url"], "/bench-app/speedtest/");
    assert_eq!(
        app_status_j["leaderboardUrl"],
        sm75_console::routes::PUBLIC_SPEEDTEST_LEADERBOARD_URL
    );
    assert!(!app_status_j["version"].as_str().unwrap_or("").is_empty());

    // 2. History bridge compat round-trip:
    //    POST /console-api/speedtest/history
    //    -> POST /console-api/speedtest/history/{id}/notes
    //    -> POST /console-api/speedtest/history/{id}/delete
    //    -> POST /console-api/speedtest/history/clear
    let save1 = client
        .post(format!("{base}/console-api/speedtest/history"))
        .header("cookie", &admin_cookie)
        .json(&json!({
            "id": 1735000100001i64,
            "timestamp": "2026-12-28 10:00:00 UTC",
            "notes": "initial bridge run",
            "config": { "modelName": "Qwen4-35B-A3B-NVFP4", "concurrency": 2 },
            "results": [{
                "promptLength": 2048,
                "concurrency": 2,
                "ttftMs": 55.0,
                "prefillSpeed": 3500.0,
                "decodeSpeed": 72.5
            }],
            "stats": { "avgDecode": 72.5 }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(save1.status(), 201);
    let save1_j: Value = save1.json().await.unwrap();
    assert_eq!(save1_j["id"], 1735000100001i64);
    assert_eq!(save1_j["notes"], "initial bridge run");

    let save2 = client
        .post(format!("{base}/console-api/speedtest/history"))
        .header("cookie", &admin_cookie)
        .json(&json!({
            "id": 1735000100002i64,
            "timestamp": "2026-12-28 10:05:00 UTC",
            "notes": "second bridge run",
            "config": { "modelName": "Qwen4-35B-A3B-NVFP4", "concurrency": 4 },
            "results": [],
            "stats": {}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(save2.status(), 201);

    // Update notes via POST /console-api/speedtest/history/{id}/notes
    let upd_notes = client
        .post(format!(
            "{base}/console-api/speedtest/history/1735000100001/notes"
        ))
        .header("cookie", &admin_cookie)
        .json(&json!({ "notes": "updated bridge note" }))
        .send()
        .await
        .unwrap();
    assert_eq!(upd_notes.status(), 200);
    let upd_notes_j: Value = upd_notes.json().await.unwrap();
    assert_eq!(upd_notes_j["ok"], true);
    assert_eq!(upd_notes_j["run"]["notes"], "updated bridge note");

    let fetched1: Value = client
        .get(format!("{base}/console-api/speedtest/history/1735000100001"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(fetched1["notes"], "updated bridge note");

    // Delete single record via POST /console-api/speedtest/history/{id}/delete
    let del1 = client
        .post(format!(
            "{base}/console-api/speedtest/history/1735000100001/delete"
        ))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(del1.status(), 200);
    let del1_j: Value = del1.json().await.unwrap();
    assert_eq!(del1_j["ok"], true);
    assert_eq!(del1_j["id"], "1735000100001");

    assert_eq!(
        client
            .get(format!("{base}/console-api/speedtest/history/1735000100001"))
            .header("cookie", &admin_cookie)
            .send()
            .await
            .unwrap()
            .status(),
        404
    );

    let after_del1: Value = client
        .get(format!("{base}/console-api/speedtest/history"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(after_del1["total"], 1);
    assert_eq!(after_del1["records"][0]["id"], 1735000100002i64);

    // Clear all remaining records via POST /console-api/speedtest/history/clear
    let cleared = client
        .post(format!("{base}/console-api/speedtest/history/clear"))
        .header("cookie", &admin_cookie)
        .json(&json!({ "ids": "all" }))
        .send()
        .await
        .unwrap();
    assert_eq!(cleared.status(), 200);
    let cleared_j: Value = cleared.json().await.unwrap();
    assert_eq!(cleared_j["ok"], true);
    assert!(cleared_j["records"].as_array().unwrap().is_empty());

    let after_clear: Value = client
        .get(format!("{base}/console-api/speedtest/history"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(after_clear["total"], 0);
    assert!(after_clear["runs"].as_array().unwrap().is_empty());

    // 3. /bench-app/speedtest/ enforces auth (401 unauth, 403 non-admin)
    for app_path in [
        "/bench-app/speedtest/",
        "/bench-app/speedtest",
        "/bench-app/speedtest/vendor/chart.umd.min.js",
    ] {
        assert_eq!(
            client
                .get(format!("{base}{app_path}"))
                .send()
                .await
                .unwrap()
                .status(),
            401,
            "unauthenticated GET {app_path} must return 401"
        );
        assert_eq!(
            client
                .get(format!("{base}{app_path}"))
                .header("cookie", &alice_cookie)
                .send()
                .await
                .unwrap()
                .status(),
            403,
            "non-admin GET {app_path} must return 403"
        );
    }

    // 4. /bench-app/speedtest/ rejects literal `..` and percent-encoded `%2e%2e` path traversal with 400
    //    (send raw HTTP over TcpStream so reqwest's url::Url does not normalize dot segments client-side)
    for raw_target in [
        "/bench-app/speedtest/../etc/passwd",
        "/bench-app/speedtest/vendor/../secret.js",
        "/bench-app/speedtest/%2e%2e/etc/passwd",
        "/bench-app/speedtest/vendor/%2E%2E/secret.js",
    ] {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req_raw = format!(
            "GET {raw_target} HTTP/1.1\r\nHost: {addr}\r\nCookie: {admin_cookie}\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(req_raw.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.unwrap();
        let head = String::from_utf8_lossy(&buf);
        let status_line = head.lines().next().unwrap_or("");
        assert!(
            status_line.contains(" 400 "),
            "expected 400 Bad Request for traversal {raw_target}, got {status_line:?}"
        );
    }

    // 5. Public online leaderboard URL rewrite & direct fallback redirect
    let rewritten = sm75_console::routes::rewrite_speedtest_html(
        r#"<html><head></head><body><a href="LLM_Speed_Test_v3_Leaderboard.html">查看测速排行榜</a><button onclick="window.open('LLM_Speed_Test_v3_Leaderboard.html', '_blank')">🏆</button><script>const PUBLIC_LEADERBOARD_URL = 'https://gengchaogit.github.io/llm_speedtest/LLM_Speed_Test_v3_Leaderboard.html';</script></body></html>"#,
        8000,
        Some("Qwen4-35B-A3B-NVFP4"),
        None,
        None,
        "",
        None,
    );
    assert!(
        rewritten.contains(
            r#"href="https://gengchaogit.github.io/llm_speedtest/LLM_Speed_Test_v3_Leaderboard.html""#
        ),
        "relative leaderboard <a> href must be rewritten to public GitHub Pages leaderboard"
    );
    assert!(
        rewritten.contains(
            "window.open('https://gengchaogit.github.io/llm_speedtest/LLM_Speed_Test_v3_Leaderboard.html', '_blank')"
        ),
        "relative leaderboard window.open must be rewritten to public GitHub Pages leaderboard"
    );
    assert!(
        rewritten.contains(
            "const PUBLIC_LEADERBOARD_URL = 'https://gengchaogit.github.io/llm_speedtest/LLM_Speed_Test_v3_Leaderboard.html';"
        ),
        "existing PUBLIC_LEADERBOARD_URL constant must not be double-prefixed"
    );

    let no_redirect = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap();
    let lb_resp = no_redirect
        .get(format!(
            "{base}/bench-app/speedtest/LLM_Speed_Test_v3_Leaderboard.html?id=ea62074e"
        ))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(lb_resp.status(), 302);
    assert_eq!(
        lb_resp
            .headers()
            .get("location")
            .and_then(|v| v.to_str().ok()),
        Some("https://gengchaogit.github.io/llm_speedtest/LLM_Speed_Test_v3_Leaderboard.html?id=ea62074e")
    );

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_beta8_rt_schema_usage_internal_dsh_and_removed_spec_route() {
    use sm75_console::db::UsageLogEntry;
    use sm75_console::dsh_pool::DshProxyIdentity;

    let dir = temp_test_dir("beta8-contracts");
    let mock_engine = spawn_mock_engine().await;
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        engine_port: mock_engine.port(),
        ..ConsoleConfig::default()
    };
    let (addr, state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    // 1. Deleted /console-api/profiles/{id}/spec must return 404
    assert_eq!(
        client
            .get(format!("{base}/console-api/profiles/qwen4-35b-a3b-long/spec"))
            .header("cookie", &admin_cookie)
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
    assert_eq!(
        client
            .post(format!("{base}/console-api/profiles/qwen4-35b-a3b-long/spec"))
            .header("cookie", &admin_cookie)
            .json(&json!({ "spec_method": "dflash2" }))
            .send()
            .await
            .unwrap()
            .status(),
        404
    );

    // 2. GET /console-api/rt-schema exposes ssd_cache_enabled, moe_top_k ([4, 8, 16]),
    //    SM75 recommendations on dense_quant/lm_head_quant, and clean vLLM terminology.
    let schema_resp = client
        .get(format!(
            "{base}/console-api/rt-schema?arch=qwen4&gpuCount=4&vramMiB=16384"
        ))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(schema_resp.status(), 200);
    let schema: Value = schema_resp.json().await.unwrap();
    let params = schema["parameters"].as_array().expect("parameters array");

    let ssd_toggle = params
        .iter()
        .find(|p| p["key"] == "ssd_cache_enabled")
        .expect("ssd_cache_enabled param must exist");
    assert_eq!(ssd_toggle["default"], json!(false));

    let moe_k = params
        .iter()
        .find(|p| p["key"] == "moe_top_k")
        .expect("moe_top_k param must exist");
    assert_eq!(moe_k["constraints"]["options"], json!([4, 8, 16]));

    let dense_q = params
        .iter()
        .find(|p| p["key"] == "dense_quant")
        .expect("dense_quant param must exist");
    assert!(
        dense_q["constraints"]["optionLabels"]["int8-group128"]
            .as_str()
            .unwrap_or("")
            .contains("SM75 推荐"),
        "dense_quant int8-group128 optionLabel must mention SM75 推荐"
    );

    let lm_head_q = params
        .iter()
        .find(|p| p["key"] == "lm_head_quant")
        .expect("lm_head_quant param must exist");
    assert!(
        lm_head_q["constraints"]["optionLabels"]["w8a16"]
            .as_str()
            .unwrap_or("")
            .contains("SM75 推荐"),
        "lm_head_quant w8a16 optionLabel must mention SM75 推荐"
    );

    let params_text = serde_json::to_string(&schema["parameters"]).unwrap();
    for forbidden in ["Pool3 GPU 检查点槽位", "Premix L2", ".sm75pack"] {
        assert!(
            !params_text.contains(forbidden),
            "rt-schema parameters must not leak legacy term: {forbidden}"
        );
    }

    // 3. GET /console-api/usage?range=7d&source=all returns SQL-aggregated analytics
    let admin = state
        .db
        .get_user_by_username("admin")
        .unwrap()
        .expect("admin user");
    state
        .db
        .record_usage(&UsageLogEntry {
            user_id: Some(admin.id.clone()),
            model: "Qwen4-35B-A3B-NVFP4".to_string(),
            source: "workbench".to_string(),
            workspace_id: "ws-beta8".to_string(),
            conversation_id: "conv-beta8-1".to_string(),
            prompt_tokens: 120,
            completion_tokens: 60,
            cached_tokens: 40,
            reasoning_tokens: 20,
            status_code: 200,
            duration_ms: 850,
            ttft_ms: 140.0,
            decode_tps: 72.5,
            tool_calls: 1,
            tool_errors: 0,
            tool_ms: 35,
            retries: 0,
            ..UsageLogEntry::default()
        })
        .unwrap();
    state
        .db
        .record_usage(&UsageLogEntry {
            user_id: Some(admin.id.clone()),
            model: "Qwen4-35B-A3B-NVFP4".to_string(),
            source: "chat".to_string(),
            workspace_id: "ws-beta8".to_string(),
            conversation_id: "conv-beta8-2".to_string(),
            prompt_tokens: 80,
            completion_tokens: 40,
            cached_tokens: 0,
            reasoning_tokens: 10,
            status_code: 200,
            duration_ms: 520,
            ttft_ms: 95.0,
            decode_tps: 80.0,
            ..UsageLogEntry::default()
        })
        .unwrap();

    let usage_resp = client
        .get(format!("{base}/console-api/usage?range=7d&source=all"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(usage_resp.status(), 200);
    let usage: Value = usage_resp.json().await.unwrap();
    assert!(usage["kpis"].is_object());
    assert_eq!(usage["kpis"]["totalRequests"], 2);
    assert!(usage["byModel"].is_array() && !usage["byModel"].as_array().unwrap().is_empty());
    assert!(usage["dailyByModel"].is_array() && !usage["dailyByModel"].as_array().unwrap().is_empty());
    assert!(usage["bySource"].is_array() && usage["bySource"].as_array().unwrap().len() == 2);
    assert!(usage["conversations"].is_array() && !usage["conversations"].as_array().unwrap().is_empty());
    assert!(usage["recent"].is_array() && usage["recent"].as_array().unwrap().len() == 2);
    assert_eq!(usage["totalRecentCount"], 2);

    // 4. /internal/dsh-v1/models rejects missing/invalid token with 401 and accepts valid loopback token
    assert_eq!(
        client
            .get(format!("{base}/internal/dsh-v1/models"))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    assert_eq!(
        client
            .get(format!("{base}/internal/dsh-v1/models"))
            .bearer_auth("invalid-proxy-token-xyz")
            .send()
            .await
            .unwrap()
            .status(),
        401
    );

    let proxy_tok = "dsh-proxy-valid-beta8-test-token";
    state.dsh_pool.register_proxy_token(
        proxy_tok,
        DshProxyIdentity {
            user_id: admin.id.clone(),
            workspace_id: "ws-beta8".to_string(),
            role: "admin".to_string(),
        },
    );
    let ok_models = client
        .get(format!("{base}/internal/dsh-v1/models"))
        .bearer_auth(proxy_tok)
        .send()
        .await
        .unwrap();
    assert_eq!(ok_models.status(), 200);
    let models_json: Value = ok_models.json().await.unwrap();
    assert_eq!(models_json["data"][0]["id"], "Qwen4-35B-A3B-NVFP4");

    state.dsh_pool.revoke_proxy_token(proxy_tok);
    assert_eq!(
        client
            .get(format!("{base}/internal/dsh-v1/models"))
            .bearer_auth(proxy_tok)
            .send()
            .await
            .unwrap()
            .status(),
        401
    );

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_beta9_rt_schema_fp8_half_ring_and_monitor_prefill_stages() {
    assert_eq!(sm75_console::config::CONSOLE_VERSION, "0.2.2");

    let dir = temp_test_dir("beta9-contracts");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        ..ConsoleConfig::default()
    };
    let (addr, state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    // 1. GET /console-api/rt-schema exposes fp8_half_ring with beta10 schemaHash and clean Chinese labels.
    let schema_resp = client
        .get(format!(
            "{base}/console-api/rt-schema?arch=qwen4&gpuCount=4&vramMiB=16384"
        ))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(schema_resp.status(), 200);
    let schema: Value = schema_resp.json().await.unwrap();
    assert_eq!(schema["schemaHash"], "c701-v022-beta11-int8v2-ssot-20261231");

    let params = schema["parameters"].as_array().expect("parameters array");
    let ring = params
        .iter()
        .find(|p| p["key"] == "fp8_half_ring")
        .expect("fp8_half_ring param must exist");
    assert_eq!(ring["tier"], json!(3));
    assert_eq!(ring["group"], json!("operators"));
    assert_eq!(ring["cli"], json!("--fp8-half-ring"));
    assert_eq!(ring["env"], json!("SM75_FP8_HALF_RING"));
    assert_eq!(ring["default"], json!("auto"));
    assert_eq!(ring["constraints"]["options"], json!(["auto", "on", "off"]));

    let ring_label = ring["label"].as_str().unwrap_or("");
    assert!(ring_label.contains("FP8") && ring_label.contains("环形缓存"));
    for opt in ["auto", "on", "off"] {
        let lbl = ring["constraints"]["optionLabels"][opt]
            .as_str()
            .unwrap_or("");
        assert!(!lbl.is_empty(), "missing Chinese label for fp8_half_ring.{opt}");
    }
    let ring_json = serde_json::to_string(ring).unwrap();
    for forbidden in [
        ".sm75pack",
        "pack_v2",
        "Spill Ratio",
        "TPOT",
        "Pool3",
        "Premix",
        "QSA BQ2",
        "HC-SP",
    ] {
        assert!(
            !ring_json.contains(forbidden),
            "fp8_half_ring schema entry must not leak raw jargon: {forbidden}"
        );
    }

    // 2. MonitorSnapshot omits `prefillStages` cleanly when no prefill stage samples exist.
    let now = sm75_console::config::now_ms();
    let prom_idle = r#"
vllm:num_requests_running{engine="0",model_name="Qwen4-35B-A3B-NVFP4"} 0
vllm:num_requests_waiting{engine="0",model_name="Qwen4-35B-A3B-NVFP4"} 0
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen4-35B-A3B-NVFP4"} 0.05
vllm:prompt_tokens_total{engine="0",model_name="Qwen4-35B-A3B-NVFP4"} 100
vllm:generation_tokens_total{engine="0",model_name="Qwen4-35B-A3B-NVFP4"} 20
"#;
    state.telemetry.observe("qwen4-beta9-idle", prom_idle, now);

    let snap_idle_resp = client
        .get(format!(
            "{base}/console-api/monitor/snapshot?window=300&profile=qwen4-beta9-idle"
        ))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(snap_idle_resp.status(), 200);
    let snap_idle: Value = snap_idle_resp.json().await.unwrap();
    assert_eq!(snap_idle["ok"], true);
    assert!(
        snap_idle.get("prefillStages").is_none(),
        "prefillStages must be omitted when no prefill samples exist"
    );

    // 3. MonitorSnapshot parses all 3 beta9 prefill stage Prometheus families into `prefillStages`.
    let stage_keys = [
        ("embed_ple", 0.05f64, 10.0f64),
        ("hc", 0.10, 20.0),
        ("gdn", 0.40, 80.0),
        ("qsa_indexer", 0.15, 30.0),
        ("qsa_attn", 0.30, 60.0),
        ("full_or_swa_attn", 0.00, 0.0),
        ("moe_or_mlp", 0.70, 140.0),
        ("comm_ar", 0.20, 40.0),
        ("lm_head", 0.10, 20.0),
    ];
    let build_prom = |mult: f64, toks: u64, vis: u64, total_ms: f64, ring_on: u8| {
        let mut s = format!(
            "vllm:num_requests_running{{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"}} 1\n\
             vllm:num_requests_waiting{{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"}} 0\n\
             vllm:kv_cache_usage_perc{{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"}} 0.25\n\
             vllm:prompt_tokens_total{{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"}} {}\n\
             vllm:generation_tokens_total{{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"}} {}\n",
            (4096.0 * mult) as u64,
            (256.0 * mult) as u64
        );
        for &(stage, win_s, last_ms) in &stage_keys {
            s.push_str(&format!(
                "sm75_prefill_stage_seconds_total{{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\",stage=\"{stage}\"}} {:.6}\n\
                 sm75_prefill_last_step_ms{{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\",stage=\"{stage}\"}} {:.3}\n",
                win_s * mult,
                last_ms
            ));
        }
        let tps = (toks as f64) * 1000.0 / total_ms;
        s.push_str(&format!(
            "sm75_prefill_last_step_info{{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\",tokens=\"{toks}\",max_vis=\"{vis}\",total_ms=\"{total_ms:.3}\",tok_per_s=\"{tps:.2}\",hc_fp16_fused=\"1\",qsa_rev32k=\"1\",split_index_qk=\"1\",moe_gdn_strided=\"1\",async_ag_i32=\"1\",fp8_half_ring=\"{ring_on}\",sp4_l0_ple=\"1\"}} 1\n"
        ));
        s
    };

    state.telemetry.observe(
        "qwen4-beta9-live",
        &build_prom(1.0, 4096, 32_768, 400.0, 0),
        now - 2_000,
    );
    state.telemetry.observe(
        "qwen4-beta9-live",
        &build_prom(3.0, 8192, 65_536, 400.0, 1),
        now,
    );

    let snap_live_resp = client
        .get(format!(
            "{base}/console-api/monitor/snapshot?window=300&profile=qwen4-beta9-live"
        ))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(snap_live_resp.status(), 200);
    let snap_live: Value = snap_live_resp.json().await.unwrap();
    let ps = snap_live
        .get("prefillStages")
        .expect("prefillStages must be present when prefill samples exist");
    assert_eq!(ps["lastStepTokens"], json!(8192));
    assert_eq!(ps["lastStepMaxVis"], json!(65_536));
    assert!((ps["lastStepTotalMs"].as_f64().unwrap() - 400.0).abs() < 1e-6);
    assert!((ps["lastStepTokPerS"].as_f64().unwrap() - 20_480.0).abs() < 1e-3);
    assert_eq!(ps["stages"].as_array().unwrap().len(), 9);
    assert_eq!(ps["stages"][0]["stage"], json!("embed_ple"));
    assert_eq!(ps["stages"][0]["label"], json!("词嵌入与 PLE"));
    assert_eq!(ps["stages"][2]["stage"], json!("gdn"));
    assert_eq!(ps["stages"][2]["label"], json!("线性注意力 GDN"));
    assert_eq!(ps["stages"][8]["stage"], json!("lm_head"));
    assert_eq!(ps["stages"][8]["label"], json!("输出层 LM Head"));
    for fp_key in [
        "hcFp16Fused",
        "qsaRev32k",
        "splitIndexQk",
        "moeGdnStrided",
        "asyncAgI32",
        "fp8HalfRing",
        "sp4L0Ple",
    ] {
        assert_eq!(
            ps["fastPaths"][fp_key],
            json!(true),
            "expected fastPaths.{fp_key} == true"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_beta10_precision_mode_hydration_resolve_muse_lock_and_qwen38_warning() {
    assert_eq!(sm75_core::metrics::PROMETHEUS_METRIC_GROUP_COUNT, 54);
    assert_eq!(sm75_console::config::CONSOLE_VERSION, "0.2.2");

    // 1. Legacy JSON / DB profile hydration without `precision_mode` infers canonical mode cleanly:
    //    pre-beta10 int8/w8a16 without prefill_ar_dtype/qsa_indexer_dtype stays lossless-AR `custom`,
    //    while explicit INT8 across all 4 Qwen4 fields infers `int8_speed`.
    for (dense, lm_head, ar, idx, expected_pm) in [
        ("fp16", "fp16", "", "", "fp16_quality"),
        ("int8-group128", "w8a16", "", "", "custom"),
        ("int8-group128", "w8a16", "int8", "int8", "int8_speed"),
        ("w8a16", "fp16", "", "", "custom"),
    ] {
        let raw_cfg: RtConfig = serde_json::from_value(json!({
            "arch": "qwen4",
            "quant": "nvfp4",
            "dense_quant": dense,
            "lm_head_quant": lm_head,
            "prefill_ar_dtype": ar,
            "qsa_indexer_dtype": idx
        }))
        .unwrap();
        assert_eq!(raw_cfg.precision_mode, "");
        let norm_cfg = normalize_and_validate_rt_config(&raw_cfg, None).unwrap();
        assert_eq!(norm_cfg.precision_mode, expected_pm);
    }

    let dir = temp_test_dir("beta10-precision");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        ..ConsoleConfig::default()
    };
    let (addr, state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    // Seed a legacy Qwen4 profile without precision_mode and verify DB hydration via resolve.
    let legacy_prof = sm75_console::rt_schema::ProfileRecord {
        id: "qwen4-legacy-b10".to_string(),
        name: "Qwen4 Legacy".to_string(),
        is_builtin: false,
        is_personal: false,
        owner_id: None,
        model_family: "qwen4_exp".to_string(),
        format: "nvfp4".to_string(),
        engine_runtime: "sm75-rt".to_string(),
        rt_config: serde_json::from_value(json!({
            "arch": "qwen4",
            "quant": "nvfp4",
            "model_path": "/models/Qwen4-35B-A3B-NVFP4",
            "served_model_name": "Qwen4-Legacy",
            "tp": 4,
            "ep": 4,
            "dcp": 2,
            "dense_quant": "fp16",
            "lm_head_quant": "fp16"
        }))
        .unwrap(),
        updated_at: sm75_console::config::now_ms(),
    };
    state.db.upsert_profile(&legacy_prof, None).unwrap();

    // 2. Partial patch `{ "precision_mode": "int8_speed" }` expands dense_quant/lm_head_quant.
    let r_int8 = client
        .post(format!("{base}/console-api/profiles/resolve"))
        .header("cookie", &admin_cookie)
        .json(&json!({
            "profileId": "qwen4-legacy-b10",
            "rtConfig": { "precision_mode": "int8_speed" },
            "hardwareOverride": { "gpuCount": 4, "perGpuVramGiB": 16 }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_int8.status(), 200);
    let j_int8: Value = r_int8.json().await.unwrap();
    assert_eq!(j_int8["effectiveConfig"]["precision_mode"], "int8_speed");
    assert_eq!(j_int8["effectiveConfig"]["dense_quant"], "int8-group128");
    assert_eq!(j_int8["effectiveConfig"]["lm_head_quant"], "w8a16");
    let min_cli = j_int8["cliArgsMinimal"]
        .as_array()
        .expect("cliArgsMinimal array");
    assert!(
        min_cli
            .windows(2)
            .any(|w| w[0] == "--precision-mode" && w[1] == "int8_speed"),
        "expected --precision-mode int8_speed in cliArgsMinimal: {min_cli:?}"
    );

    // 3. Partial patch `{ "dense_quant": "w8a16" }` switches to custom mode without clobbering lm_head_quant.
    let r_custom = client
        .post(format!("{base}/console-api/profiles/resolve"))
        .header("cookie", &admin_cookie)
        .json(&json!({
            "profileId": "qwen4-legacy-b10",
            "rtConfig": { "dense_quant": "w8a16" },
            "hardwareOverride": { "gpuCount": 4, "perGpuVramGiB": 16 }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_custom.status(), 200);
    let j_custom: Value = r_custom.json().await.unwrap();
    assert_eq!(j_custom["effectiveConfig"]["precision_mode"], "custom");
    assert_eq!(j_custom["effectiveConfig"]["dense_quant"], "w8a16");
    assert_eq!(j_custom["effectiveConfig"]["lm_head_quant"], "fp16");

    // 4. Muse-Glimmer hard lock ignores `precision_mode: "int8_speed"`.
    let r_muse = client
        .post(format!("{base}/console-api/profiles/resolve"))
        .header("cookie", &admin_cookie)
        .json(&json!({
            "arch": "muse_glimmer",
            "rtConfig": {
                "arch": "muse_glimmer",
                "quant": "nvfp4",
                "precision_mode": "int8_speed",
                "dense_quant": "int8-group128",
                "lm_head_quant": "w8a16"
            },
            "hardwareOverride": { "gpuCount": 4, "perGpuVramGiB": 16 }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_muse.status(), 200);
    let j_muse: Value = r_muse.json().await.unwrap();
    assert_eq!(j_muse["effectiveConfig"]["precision_mode"], "fp16_quality");
    assert_eq!(j_muse["effectiveConfig"]["dense_quant"], "fp16");
    assert_eq!(j_muse["effectiveConfig"]["lm_head_quant"], "fp16");
    for k in ["precision_mode", "dense_quant", "lm_head_quant"] {
        assert_eq!(
            j_muse["resolved"][k]["locked"], true,
            "Muse must lock resolved.{k}"
        );
    }

    // 5. Qwen3.8-27B FP8 on 4x16G with native fp16_quality resolves cleanly with ZERO OOM warning.
    let r_q38 = client
        .post(format!("{base}/console-api/profiles/resolve"))
        .header("cookie", &admin_cookie)
        .json(&json!({
            "arch": "qwen38",
            "rtConfig": {
                "arch": "qwen38",
                "quant": "fp8",
                "tp": 4,
                "precision_mode": "fp16_quality",
                "dense_quant": "fp16",
                "lm_head_quant": "fp16"
            },
            "hardwareOverride": { "gpuCount": 4, "perGpuVramGiB": 16 }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_q38.status(), 200);
    let j_q38: Value = r_q38.json().await.unwrap();
    assert_eq!(j_q38["effectiveConfig"]["precision_mode"], "fp16_quality");
    assert_eq!(j_q38["effectiveConfig"]["dense_quant"], "fp16");
    assert!(
        j_q38["resolved"]["precision_mode"]["warning"].is_null(),
        "native Qwen3.8-27B FP8 must NOT emit warning on resolved.precision_mode"
    );
    assert!(
        j_q38["resolved"]["dense_quant"]["warning"].is_null(),
        "native Qwen3.8-27B FP8 must NOT emit warning on resolved.dense_quant"
    );
    assert!(!j_q38["validationWarnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w.as_str().unwrap_or("").contains("Qwen3.8-27B FP8")));

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_beta10_benchlocal_sqlite_durability_lazy_case_and_resume_skip() {
    use sm75_console::benchlocal::{BenchLocalClient, BenchRunContext};
    use sm75_console::db::{
        BenchLocalCaseRecord, BenchLocalRunRecord, BenchLocalSuiteRecord, Db,
    };
    use sm75_console::sse::SseHub;

    let dir = temp_test_dir("beta10-benchlocal");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        benchlocal_runtime_dir: dir.join("missing-bl-runtime"),
        ..ConsoleConfig::default()
    };

    let run_id = uuid::Uuid::new_v4().to_string();
    let fixture_id = uuid::Uuid::new_v4().to_string();
    let now = sm75_console::config::now_ms();

    // 1. Seed SQLite run in `running` state with 2 completed cases + 1 error case out of 4 total,
    //    plus a sentinel disk `meta.json` and one trace file on disk.
    let db = Arc::new(Db::open(&dir).unwrap());
    let sse = Arc::new(SseHub::new());
    let run_dir = dir.join("benchlocal").join("jobs").join(&run_id);
    let trace_dir = run_dir.join("traces").join("toolcall-15");
    fs::create_dir_all(&trace_dir).unwrap();
    let sentinel = json!({ "sentinel": "disk_meta_must_stay_intact", "id": run_id });
    fs::write(run_dir.join("meta.json"), serde_json::to_vec(&sentinel).unwrap()).unwrap();
    fs::write(
        trace_dir.join("TC-01.json"),
        serde_json::to_vec(&json!({
            "scenarioId": "TC-01",
            "status": "pass",
            "rawLog": "lazy full trace payload",
            "requests": [{ "step": 1 }]
        }))
        .unwrap(),
    )
    .unwrap();

    db.upsert_benchlocal_run(&BenchLocalRunRecord {
        id: run_id.clone(),
        name: "Beta10 Durability Run".to_string(),
        state: "running".to_string(),
        source: "native".to_string(),
        protocol: "sm75-native-v1".to_string(),
        fixture_id: fixture_id.clone(),
        replay_of: None,
        model_json: json!({ "name": "Qwen4-35B-A3B-NVFP4" }),
        snapshot_json: json!({}),
        options_json: json!({}),
        selection_json: json!(["toolcall-15"]),
        scenario_selection_json: json!({ "toolcall-15": ["TC-01", "TC-02", "TC-03", "TC-04"] }),
        done: 2,
        total: 4,
        overall_score: None,
        error: None,
        created_at: now - 5_000,
        updated_at: now - 1_000,
        completed_at: None,
    })
    .unwrap();
    db.upsert_benchlocal_suite(&BenchLocalSuiteRecord {
        run_id: run_id.clone(),
        pack_id: "toolcall-15".to_string(),
        state: "running".to_string(),
        score: Some(85.0),
        done: 2,
        total: 4,
        summary_json: json!({}),
        protocol_fingerprint: "fp-b10".to_string(),
        updated_at: now - 1_000,
    })
    .unwrap();
    for (sid, status, score) in [
        ("TC-01", "pass", Some(100.0)),
        ("TC-02", "partial", Some(70.0)),
        ("TC-03", "error", None),
    ] {
        db.upsert_benchlocal_case(&BenchLocalCaseRecord {
            run_id: run_id.clone(),
            pack_id: "toolcall-15".to_string(),
            scenario_id: sid.to_string(),
            status: status.to_string(),
            score,
            scoring_score: score,
            duration_ms: Some(420),
            ttft_ms: Some(95),
            prompt_tokens: Some(128),
            completion_tokens: Some(64),
            attempts: 1,
            error_kind: if status == "error" {
                Some("timeout".to_string())
            } else {
                None
            },
            summary: Some(format!("summary-{sid}")),
            note: None,
            completed_at: Some(now - 1_000),
        })
        .unwrap();
    }

    // 2. Simulate abnormal interrupt & process restart via fresh BenchLocalClient::new().
    //    Verifies 0 completed cases lost and disk `meta.json` is NEVER overwritten.
    {
        let recovered = BenchLocalClient::new(&cfg, Arc::clone(&db), Arc::clone(&sse));
        let rec_run = db.get_benchlocal_run(&run_id).unwrap().unwrap();
        assert_eq!(rec_run.state, "interrupted");
        assert_eq!(db.get_benchlocal_cases(&run_id, None).unwrap().len(), 3);
        let done_ids = db
            .get_benchlocal_completed_case_ids(&run_id, "toolcall-15")
            .unwrap();
        assert!(done_ids.iter().any(|s| s == "TC-01") && done_ids.iter().any(|s| s == "TC-02"));
        let meta_after: Value =
            serde_json::from_str(&fs::read_to_string(run_dir.join("meta.json")).unwrap()).unwrap();
        assert_eq!(meta_after["sentinel"], "disk_meta_must_stay_intact");
        drop(recovered);
    }

    // 3. Verify HTTP routes: `/result` is lightweight, `/case` lazy-fetches traces and blocks traversal.
    let (addr, state) = spawn_console(cfg.clone()).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    let res_resp = client
        .get(format!("{base}/console-api/benchlocal/result?id={run_id}"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(res_resp.status(), 200);
    let res_bytes = res_resp.bytes().await.unwrap();
    assert!(
        res_bytes.len() < 100 * 1024,
        "benchlocal/result must stay lightweight (<100 KB), got {} bytes",
        res_bytes.len()
    );
    let res_json: Value = serde_json::from_slice(&res_bytes).unwrap();
    assert!(!res_json.to_string().contains("lazy full trace payload"));

    let case_ok = client
        .get(format!(
            "{base}/console-api/benchlocal/case?id={run_id}&packId=toolcall-15&scenarioId=TC-01"
        ))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(case_ok.status(), 200);
    let case_json: Value = case_ok.json().await.unwrap();
    assert_eq!(case_json["rawLog"], "lazy full trace payload");
    assert_eq!(case_json["traceAvailable"], true);

    for (bad_pack, bad_sc) in [("../etc", "TC-01"), ("toolcall-15", "../../passwd")] {
        let bad = client
            .get(format!(
                "{base}/console-api/benchlocal/case?id={run_id}&packId={bad_pack}&scenarioId={bad_sc}"
            ))
            .header("cookie", &admin_cookie)
            .send()
            .await
            .unwrap();
        assert_eq!(bad.status(), 400, "path traversal must be rejected: {bad_pack}/{bad_sc}");
    }

    // Without an active ready engine, HTTP /resume fails cleanly with 409.
    let resume_no_engine = client
        .post(format!("{base}/console-api/benchlocal/resume"))
        .header("cookie", &admin_cookie)
        .json(&json!({ "id": run_id }))
        .send()
        .await
        .unwrap();
    assert_eq!(resume_no_engine.status(), 409);

    // 4. Direct `resume_run` skips completed pass/partial cases cleanly (2 skipped, 2 remaining incl. TC-03 error).
    let ctx = BenchRunContext {
        active_model: "Qwen4-35B-A3B-NVFP4".to_string(),
        model_name: "Qwen4-35B-A3B-NVFP4".to_string(),
        profile_id: None,
        profile_name: "Test".to_string(),
        engine_api_key: "sk-test".to_string(),
        profile: None,
        max_model_len: Some(131_072),
        effective_tuning: None,
    };
    let resumed = state.benchlocal.resume_run(&run_id, ctx).await.unwrap();
    assert_eq!(resumed["ok"], true);
    assert_eq!(resumed["resumed"], true);
    assert_eq!(resumed["skippedCases"], 2);
    assert_eq!(resumed["remainingCases"], 2);
    assert_eq!(resumed["done"], 2);
    assert_eq!(resumed["total"], 4);

    // Wait briefly for the background runner (missing runtime script) to cleanly exit via ActiveJobGuard.
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let meta_final: Value =
        serde_json::from_str(&fs::read_to_string(run_dir.join("meta.json")).unwrap()).unwrap();
    assert_eq!(meta_final["sentinel"], "disk_meta_must_stay_intact");
    assert_eq!(state.db.get_benchlocal_cases(&run_id, None).unwrap().len(), 3);

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_beta10_dsh_prewarm_acl_header_caching_and_user_isolation() {
    use sm75_console::dsh_pool::{sanitize_dsh_response_headers_with_context, DshProxyIdentity};

    let dir = temp_test_dir("beta10-dsh-prewarm");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        dsh_prewarm: false, // disable background Node spawn in offline test
        ..ConsoleConfig::default()
    };
    let (addr, state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    // 1. Create a non-admin member user and verify `auth/me` exposes `dshWorkerReady` + `dshDefaultWorkspaceId`.
    let create_mem = client
        .post(format!("{base}/console-api/admin/users"))
        .header("cookie", &admin_cookie)
        .json(&json!({ "username": "member_b10", "password": "UserPass!1", "role": "user" }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_mem.status(), 201);

    let admin_me: Value = client
        .get(format!("{base}/console-api/auth/me"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(admin_me["dshWorkerReady"], false);
    let admin_ws_id = admin_me["dshDefaultWorkspaceId"]
        .as_str()
        .expect("admin must have dshDefaultWorkspaceId")
        .to_string();

    let mem_login = client
        .post(format!("{base}/console-api/auth/login"))
        .json(&json!({ "username": "member_b10", "password": "UserPass!1" }))
        .send()
        .await
        .unwrap();
    assert_eq!(mem_login.status(), 200);
    let mem_cookie = extract_cookie(&mem_login);

    let mem_me: Value = client
        .get(format!("{base}/console-api/auth/me"))
        .header("cookie", &mem_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mem_me["dshWorkerReady"], false);
    let mem_ws_id = mem_me["dshDefaultWorkspaceId"]
        .as_str()
        .expect("member must have dshDefaultWorkspaceId")
        .to_string();
    assert_ne!(admin_ws_id, mem_ws_id);

    // 2. `POST /console-api/dsh/prewarm` enforces workspace ACL.
    let prewarm_denied = client
        .post(format!("{base}/console-api/dsh/prewarm"))
        .header("cookie", &mem_cookie)
        .json(&json!({ "workspaceId": admin_ws_id }))
        .send()
        .await
        .unwrap();
    assert!(
        matches!(prewarm_denied.status().as_u16(), 403 | 404),
        "member must be denied prewarm on admin workspace, got {}",
        prewarm_denied.status()
    );

    let prewarm_ok = client
        .post(format!("{base}/console-api/dsh/prewarm"))
        .header("cookie", &mem_cookie)
        .json(&json!({ "workspaceId": mem_ws_id }))
        .send()
        .await
        .unwrap();
    assert_eq!(prewarm_ok.status(), 200);
    let prewarm_json: Value = prewarm_ok.json().await.unwrap();
    assert_eq!(prewarm_json["ok"], true);
    assert_eq!(prewarm_json["workspaceId"], mem_ws_id);

    // 3. Verify `sanitize_dsh_response_headers_with_context` caching policy matrix.
    let mut upstream = reqwest::header::HeaderMap::new();
    upstream.insert(
        reqwest::header::ETAG,
        reqwest::header::HeaderValue::from_static("\"etag-b10\""),
    );
    upstream.insert(
        reqwest::header::CACHE_CONTROL,
        reqwest::header::HeaderValue::from_static("public, max-age=999"),
    );

    let h_asset = sanitize_dsh_response_headers_with_context(
        &upstream,
        19001,
        "/dsh/w/ws1",
        "/assets/app-abc123.js",
        StatusCode::OK,
        "text/javascript",
        false,
        false,
    );
    assert_eq!(
        h_asset.get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
        Some("private, max-age=31536000, immutable")
    );

    let h_plugin = sanitize_dsh_response_headers_with_context(
        &upstream,
        19001,
        "/dsh/w/ws1",
        "/plugins/sm75-brand/client.js",
        StatusCode::OK,
        "text/javascript",
        false,
        false,
    );
    assert_eq!(
        h_plugin.get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
        Some("private, no-cache")
    );
    assert_eq!(
        h_plugin.get(header::ETAG).and_then(|v| v.to_str().ok()),
        Some("\"etag-b10\"")
    );

    let h_html = sanitize_dsh_response_headers_with_context(
        &upstream,
        19001,
        "/dsh/w/ws1",
        "/",
        StatusCode::OK,
        "text/html",
        true,
        false,
    );
    assert_eq!(
        h_html.get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
        Some("no-store")
    );

    let h_api = sanitize_dsh_response_headers_with_context(
        &upstream,
        19001,
        "/dsh/w/ws1",
        "/api/sessions",
        StatusCode::OK,
        "application/json",
        false,
        false,
    );
    assert_eq!(
        h_api.get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
        Some("no-store")
    );

    let h_sse = sanitize_dsh_response_headers_with_context(
        &upstream,
        19001,
        "/dsh/w/ws1",
        "/plugins/events",
        StatusCode::OK,
        "text/event-stream",
        false,
        true,
    );
    assert_eq!(
        h_sse.get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
        Some("no-cache")
    );
    assert_eq!(
        h_sse.get("x-accel-buffering").and_then(|v| v.to_str().ok()),
        Some("no")
    );

    // 4. Verify `stop_user_workers` isolates user teardown cleanly.
    state.dsh_pool.register_proxy_token(
        "tok-user-a",
        DshProxyIdentity {
            user_id: "user-a".to_string(),
            workspace_id: "ws-a".to_string(),
            role: "user".to_string(),
        },
    );
    state.dsh_pool.register_proxy_token(
        "tok-user-b",
        DshProxyIdentity {
            user_id: "user-b".to_string(),
            workspace_id: "ws-b".to_string(),
            role: "user".to_string(),
        },
    );
    state.dsh_pool.stop_user_workers("user-a").await;
    assert!(
        state.dsh_pool.verify_proxy_token("tok-user-b").is_some(),
        "stopping user-a must never disrupt user-b"
    );
    assert!(state.dsh_pool.list_workers(Some("user-a")).await.is_empty());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_beta11_int8_turbo_ssot_guardrails_migration_and_capacity() {
    use sm75_console::rt_schema::{hardware_profile_from_summary, resolve_profile_config};
    use std::path::Path;

    let hw4_16 = hardware_profile_from_summary(4, Some(16_384), false, Some(64.0));
    let rt_bin = Path::new("/usr/local/bin/sm75-rt");

    // 1. Qwen4-FP8 Int8Speed vs Fp16Quality: Pool-1 + Pool-2 capacityEstimate reflects >= +10% KV token gain
    //    AND resolves moe_prefill_accum=fp16_prescaled (while Qwen4-NVFP4 stays fp32!).
    let mut q4_fp8_fp16 = recommended_rt_config("qwen4", "long", 4, Some(16_384));
    q4_fp8_fp16.quant = "fp8".to_string();
    q4_fp8_fp16.precision_mode = "fp16_quality".to_string();
    let res_fp8_fp16 = resolve_profile_config(&q4_fp8_fp16, &hw4_16, None, rt_bin, 8000);
    assert_eq!(res_fp8_fp16["ok"], json!(true));
    assert_eq!(res_fp8_fp16["resolved"]["prefill_ar_dtype"]["effective"], json!("fp16"));
    assert_eq!(res_fp8_fp16["resolved"]["qsa_indexer_dtype"]["effective"], json!("fp16"));
    assert_eq!(res_fp8_fp16["resolved"]["moe_prefill_accum"]["effective"], json!("fp32"));

    let mut q4_fp8_int8 = q4_fp8_fp16.clone();
    q4_fp8_int8.moe_prefill_accum = "fp32".to_string(); // stale fp32 from prior fp16_quality save
    q4_fp8_int8.precision_mode = "int8_speed".to_string();
    let res_fp8_int8 = resolve_profile_config(&q4_fp8_int8, &hw4_16, None, rt_bin, 8000);
    assert_eq!(res_fp8_int8["ok"], json!(true));
    assert_eq!(res_fp8_int8["resolved"]["precision_mode"]["effective"], json!("int8_speed"));
    assert_eq!(res_fp8_int8["resolved"]["prefill_ar_dtype"]["effective"], json!("int8"));
    assert_eq!(res_fp8_int8["resolved"]["qsa_indexer_dtype"]["effective"], json!("int8"));
    assert_eq!(res_fp8_int8["resolved"]["moe_prefill_accum"]["effective"], json!("fp16_prescaled"));

    // Isolated Pool-2 INT8 gain (same weights budget, toggling ONLY qsa_indexer_dtype fp16 -> int8):
    let mut q4_p2_fp16 = q4_fp8_int8.clone();
    q4_p2_fp16.precision_mode = "custom".to_string();
    q4_p2_fp16.dense_quant = "int8-group128".to_string();
    q4_p2_fp16.lm_head_quant = "w8a16".to_string();
    q4_p2_fp16.prefill_ar_dtype = "int8".to_string();
    q4_p2_fp16.qsa_indexer_dtype = "fp16".to_string();
    let mut q4_p2_int8 = q4_p2_fp16.clone();
    q4_p2_int8.qsa_indexer_dtype = "int8".to_string();
    let cap_fp8_p2_fp16 = resolve_profile_config(&q4_p2_fp16, &hw4_16, None, rt_bin, 8000)["capacityEstimate"]["kvPoolTokensTotal"]
        .as_u64()
        .unwrap();
    let cap_fp8_p2_int8 = resolve_profile_config(&q4_p2_int8, &hw4_16, None, rt_bin, 8000)["capacityEstimate"]["kvPoolTokensTotal"]
        .as_u64()
        .unwrap();
    let ratio_fp8 = (cap_fp8_p2_int8 as f64) / (cap_fp8_p2_fp16.max(1) as f64);
    assert!(
        ratio_fp8 >= 1.10 && ratio_fp8 <= 1.12,
        "expected ~+10.7% FP8 KV Pool-2 gain, got ratio={ratio_fp8:.4} ({cap_fp8_p2_fp16} -> {cap_fp8_p2_int8})"
    );

    // Same isolated Pool-2 check with NVFP4 KV (~+17.5% gain) and Qwen4-NVFP4 keeps moe_prefill_accum=fp32!
    let mut q4_nv_int8 = recommended_rt_config("qwen4", "long", 4, Some(16_384));
    q4_nv_int8.quant = "nvfp4".to_string();
    q4_nv_int8.kv_cache_dtype = "nvfp4".to_string();
    q4_nv_int8.precision_mode = "int8_speed".to_string();
    let res_nv_int8 = resolve_profile_config(&q4_nv_int8, &hw4_16, None, rt_bin, 8000);
    assert_eq!(res_nv_int8["resolved"]["moe_prefill_accum"]["effective"], json!("fp32"));
    let mut q4_nv_p2_fp16 = q4_nv_int8.clone();
    q4_nv_p2_fp16.precision_mode = "custom".to_string();
    q4_nv_p2_fp16.dense_quant = "int8-group128".to_string();
    q4_nv_p2_fp16.lm_head_quant = "w8a16".to_string();
    q4_nv_p2_fp16.prefill_ar_dtype = "int8".to_string();
    q4_nv_p2_fp16.qsa_indexer_dtype = "fp16".to_string();
    let cap_nv_p2_fp16 = resolve_profile_config(&q4_nv_p2_fp16, &hw4_16, None, rt_bin, 8000)["capacityEstimate"]["kvPoolTokensTotal"]
        .as_u64()
        .unwrap();
    let cap_nv_p2_int8 = res_nv_int8["capacityEstimate"]["kvPoolTokensTotal"].as_u64().unwrap();
    let ratio_nv = (cap_nv_p2_int8 as f64) / (cap_nv_p2_fp16.max(1) as f64);
    assert!(
        ratio_nv >= 1.16 && ratio_nv <= 1.19,
        "expected ~+17.5% NVFP4 KV Pool-2 gain, got ratio={ratio_nv:.4} ({cap_nv_p2_fp16} -> {cap_nv_p2_int8})"
    );

    // 2. Qwen3.8 Int8Speed stays `int8_speed` (never misclassifies as `custom`) with qsa_indexer_dtype=fp16.
    let mut q38_rec = recommended_rt_config("qwen38", "long", 4, Some(16_384));
    q38_rec.precision_mode = "int8_speed".to_string();
    let q38_norm = normalize_and_validate_rt_config(&q38_rec, None).unwrap();
    assert_eq!(q38_norm.precision_mode, "int8_speed");
    assert_eq!(q38_norm.prefill_ar_dtype, "int8");
    assert_eq!(q38_norm.qsa_indexer_dtype, "fp16");
    assert_eq!(q38_norm.moe_prefill_accum, "fp32");

    // 3. Mode-scoped guardrails: fp16_quality rejects fp16_prescaled (both typed & extra_env),
    //    int8_speed/custom allows it, Muse hard-locks fp16_quality, raw INT8_AR extra_env stays blocked.
    let mut bad_typed = q4_fp8_fp16.clone();
    bad_typed.moe_prefill_accum = "fp16_prescaled".to_string();
    assert!(normalize_and_validate_rt_config(&bad_typed, None).is_err());

    let mut bad_env = q4_fp8_fp16.clone();
    bad_env
        .extra_env
        .insert("SM75_MOE_PREFILL_ACCUM".to_string(), "fp16_prescaled".to_string());
    assert!(normalize_and_validate_rt_config(&bad_env, None).is_err());

    // Strict lossless fp16_quality MUST reject extra_env smuggling of any INT8/non-FP16 precision env var!
    for (env_k, env_v) in [
        ("SM75_PREFILL_AR_DTYPE", "int8"),
        ("SM75_QSA_INDEXER_DTYPE", "int8"),
        ("SM75_DENSE_QUANT", "int8-group128"),
        ("SM75_LM_HEAD_QUANT", "w8a16"),
        ("SM75_PRECISION_MODE", "int8_speed"),
        ("SM75_PREFILL_AR_DTYPE", "fp8"),
        ("SM75_QSA_INDEXER_DTYPE", "fp8"),
    ] {
        let mut smuggle = q4_fp8_fp16.clone();
        smuggle.extra_env.insert(env_k.to_string(), env_v.to_string());
        assert!(
            normalize_and_validate_rt_config(&smuggle, None).is_err(),
            "fp16_quality must reject extra_env {env_k}={env_v}"
        );
    }

    // Valid lossless values under fp16_quality & valid INT8 values under int8_speed are accepted.
    let mut ok_fp16_env = q4_fp8_fp16.clone();
    ok_fp16_env
        .extra_env
        .insert("SM75_PREFILL_AR_DTYPE".to_string(), "fp16".to_string());
    ok_fp16_env
        .extra_env
        .insert("SM75_QSA_INDEXER_DTYPE".to_string(), "fp16".to_string());
    assert!(normalize_and_validate_rt_config(&ok_fp16_env, None).is_ok());

    let mut ok_env = q4_fp8_int8.clone();
    ok_env
        .extra_env
        .insert("SM75_MOE_PREFILL_ACCUM".to_string(), "fp16_prescaled".to_string());
    ok_env
        .extra_env
        .insert("SM75_PREFILL_AR_DTYPE".to_string(), "int8".to_string());
    ok_env
        .extra_env
        .insert("SM75_QSA_INDEXER_DTYPE".to_string(), "int8".to_string());
    assert!(normalize_and_validate_rt_config(&ok_env, None).is_ok());

    assert!(!is_forbidden_ar_env_key("SM75_PREFILL_AR_DTYPE"));
    assert!(!is_forbidden_ar_env_key("SM75_PREFILL_AR_FORCE_FP16"));
    assert!(!is_forbidden_ar_env_key("SM75_PREFILL_AR_ONEWAY_D2H"));
    assert!(is_forbidden_ar_env_key("FASTLLM_QWEN4_INT8_AR"));

    // 4. SQLite migration: legacy pre-beta10 JSON without precision_mode keeps fp16 AR/Indexer;
    //    beta10 JSON with explicit `precision_mode: "int8_speed"` auto-expands omitted columns.
    let pre_b10: RtConfig = serde_json::from_value(json!({
        "model_path": "/models/Qwen4-35B-A3B-FP8",
        "arch": "qwen4",
        "quant": "fp8",
        "dense_quant": "fp16",
        "lm_head_quant": "fp16"
    }))
    .unwrap();
    let norm_pre = normalize_and_validate_rt_config(&pre_b10, None).unwrap();
    assert_eq!(norm_pre.precision_mode, "fp16_quality");
    assert_eq!(norm_pre.prefill_ar_dtype, "fp16");
    assert_eq!(norm_pre.qsa_indexer_dtype, "fp16");

    let b10_q38: RtConfig = serde_json::from_value(json!({
        "model_path": "/models/Qwen3.8-27B-FP8",
        "arch": "qwen38",
        "quant": "fp8",
        "ep": 1,
        "dcp": 1,
        "precision_mode": "int8_speed",
        "dense_quant": "int8-group128",
        "lm_head_quant": "w8a16"
    }))
    .unwrap();
    let norm_b10_q38 = normalize_and_validate_rt_config(&b10_q38, None).unwrap();
    assert_eq!(norm_b10_q38.precision_mode, "int8_speed");
    assert_eq!(norm_b10_q38.prefill_ar_dtype, "int8");
    assert_eq!(norm_b10_q38.qsa_indexer_dtype, "fp16");

    // 5. Telemetry parser parses additive PrefillFastPathFlags bits 7..10 from sm75_prefill_last_step_info.
    let store = sm75_console::telemetry::TelemetryStore::new();
    let now = sm75_console::config::now_ms();
    let prom = r#"
vllm:num_requests_running{engine="0",model_name="Qwen4-35B-A3B-FP8"} 1
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen4-35B-A3B-FP8"} 0.1
sm75_prefill_stage_seconds_total{engine="0",model_name="Qwen4-35B-A3B-FP8",stage="comm_ar"} 0.025000
sm75_prefill_last_step_ms{engine="0",model_name="Qwen4-35B-A3B-FP8",stage="comm_ar"} 25.000
sm75_prefill_last_step_info{engine="0",model_name="Qwen4-35B-A3B-FP8",tokens="8192",max_vis="131072",total_ms="850.000",tok_per_s="9637.65",hc_fp16_fused="1",qsa_rev32k="1",split_index_qk="1",moe_gdn_strided="1",async_ag_i32="1",fp8_half_ring="1",sp4_l0_ple="1",hc_int8_imma="1",prefill_ar_i8="1",qsa_indexer_i8="1",moe_fp16_prescaled="1"} 1
"#;
    store.observe("q4-b11", prom, now);
    let snap = store.compute_window_snapshot_at(Some("q4-b11"), Some(300), now);
    let fp = snap.prefill_stages.expect("prefill_stages parsed").fast_paths;
    assert!(fp.hc_int8_imma);
    assert!(fp.prefill_ar_i8);
    assert!(fp.qsa_indexer_i8);
    assert!(fp.moe_fp16_prescaled);
}

#[test]
fn test_v022_beta12_3tier_kv_dp_sharing_draft_discovery_and_pack_governance() {
    // 1. Canonical `--kv-offloading-size` & `--dp-kv-p2p` CLI emission + lossless legacy migration
    let legacy_manual: RtConfig = serde_json::from_value(json!({
        "model_path": "/models/Qwen4-35B-A3B-NVFP4",
        "arch": "qwen4",
        "quant": "nvfp4",
        "kv_cpu_offload_gb": 24.0
    }))
    .unwrap();
    let norm_manual = normalize_and_validate_rt_config(&legacy_manual, None).unwrap();
    assert_eq!(norm_manual.kv_cpu_offload_gb, 24.0);
    assert_eq!(norm_manual.kv_offload_mode, None);
    let plan_manual = rt_config_to_launch_plan(&norm_manual, std::path::Path::new("/usr/local/bin/sm75-rt"), 8000, "").unwrap();
    assert!(
        plan_manual.args.windows(2).any(|w| w[0] == "--kv-offloading-size" && w[1] == "24"),
        "expected canonical --kv-offloading-size 24, got {:?}",
        plan_manual.args
    );

    let mut auto_dp2 = recommended_rt_config("qwen4", "multi", 8, Some(16_384));
    auto_dp2.kv_offload_mode = Some("auto".to_string());
    auto_dp2.dp_kv_p2p = Some("on".to_string());
    let plan_dp2 = rt_config_to_launch_plan(&auto_dp2, std::path::Path::new("/usr/local/bin/sm75-rt"), 8000, "").unwrap();
    assert!(
        plan_dp2.args.windows(2).any(|w| w[0] == "--kv-offloading-size" && w[1] == "auto"),
        "expected --kv-offloading-size auto, got {:?}",
        plan_dp2.args
    );
    assert!(
        plan_dp2.args.windows(2).any(|w| w[0] == "--dp-kv-p2p" && w[1] == "on"),
        "expected --dp-kv-p2p on for DP>1, got {:?}",
        plan_dp2.args
    );

    // 2. Schema exposes kv_offload_mode & dp_kv_p2p cleanly
    let schema = build_rt_schema_response(Some("qwen4"), 4, Some(16_384));
    let params = schema["parameters"].as_array().unwrap();
    assert!(params.iter().any(|p| p["key"] == "kv_offload_mode"));
    assert!(params.iter().any(|p| p["key"] == "dp_kv_p2p"));

    // 3. Telemetry parses DpSharingSnapshot & L1HotMirrored zero-D2H evictions honestly
    let store = sm75_console::telemetry::TelemetryStore::new();
    let now = sm75_console::config::now_ms();
    let prom = r#"
vllm:num_requests_running{engine="0",model_name="Qwen4-35B-A3B-FP8"} 2
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen4-35B-A3B-FP8"} 0.35
vllm:cache_config_info{block_size="32",cache_dtype="fp8",enable_prefix_caching="True",engine="0",kv_cache_size_tokens="2000000",kv_offloading_size="32.0",model_name="Qwen4-35B-A3B-FP8",num_gpu_blocks="62500"} 1
vllm:kv_offload_config_info{cpu_kv_cache_size_bytes="34359738368",cpu_kv_cache_size_tokens="2621440",cpu_num_chunks="81920",engine="0",model_name="Qwen4-35B-A3B-FP8"} 1
vllm:kv_offload_cpu_cache_usage_perc{engine="0",model_name="Qwen4-35B-A3B-FP8"} 0.25
sm75_l2_kv_ops_total{engine="0",model_name="Qwen4-35B-A3B-FP8",op="l1_hot_mirrored_evict"} 42
sm75_dp_island_count{model_name="Qwen4-35B-A3B-FP8"} 2
sm75_dp_island_healthy_count{model_name="Qwen4-35B-A3B-FP8"} 2
sm75_dp_router_routed_requests_total{model_name="Qwen4-35B-A3B-FP8"} 20
sm75_dp_router_prefix_hits_total{model_name="Qwen4-35B-A3B-FP8"} 15
sm75_dp_kv_sharing_total{engine="0",model_name="Qwen4-35B-A3B-FP8",metric="l2_hits"} 8192
sm75_dp_kv_sharing_total{engine="0",model_name="Qwen4-35B-A3B-FP8",metric="p2p_hits"} 4096
sm75_dp_kv_sharing_total{engine="0",model_name="Qwen4-35B-A3B-FP8",metric="p2p_bytes"} 16777216
sm75_dp_kv_sharing_total{engine="0",model_name="Qwen4-35B-A3B-FP8",metric="p2p_pacing_waits"} 3
"#;
    store.observe("q4-dp2", prom, now);
    let snap = store.compute_window_snapshot_at(Some("q4-dp2"), None, now);
    assert_eq!(snap.cpu_offload.l1_hot_mirrored_evictions, Some(42.0));
    assert!(snap.cpu_offload.used_bytes.unwrap_or(0.0) > 8_000_000_000.0);
    let dp = snap.dp_sharing.expect("dp_sharing must be parsed when DP > 1");
    assert_eq!(dp.dp_count, 2);
    assert_eq!(dp.healthy_islands, 2);
    assert_eq!(dp.affinity_hit_pct, Some(75.0));
    assert_eq!(dp.shared_l2_cross_island_tokens, 8192.0);
    assert_eq!(dp.peer_p2p_tokens, 4096.0);
    assert_eq!(dp.peer_p2p_throttled, 3.0);
    assert!(dp.peer_p2p_active);

    // 4. Draft auto-discovery finds local Qwen4 DFlash2 checkpoint under model_root
    let dir = std::env::temp_dir().join(format!("sm75-draft-disc-{}", uuid::Uuid::new_v4()));
    let draft_dir = dir.join("models").join("Qwen4-35B-A3B-DFlash2");
    fs::create_dir_all(&draft_dir).unwrap();
    fs::write(
        draft_dir.join("config.json"),
        br#"{"model_type":"qwen3_5_moe_dflash","architectures":["Qwen3_5MoeDFlashDraftModel"]}"#,
    )
    .unwrap();
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        ..ConsoleConfig::default()
    };
    let db = sm75_console::db::Db::open(&dir).unwrap();
    let mut settings = db.get_settings(&dir).unwrap();
    settings.model_root = dir.join("models").to_string_lossy().to_string();
    db.save_settings(&settings).unwrap();
    let discovered = sm75_console::models::discover_matching_draft_models(&db, &cfg);
    let q4_drafts = discovered.get("qwen4").expect("qwen4 bucket present");
    assert!(
        q4_drafts.iter().any(|d| d.name.contains("Qwen4-35B-A3B-DFlash2")),
        "expected Qwen4 DFlash2 checkpoint in {q4_drafts:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}
