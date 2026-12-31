use serde_json::{json, Value};
use sm75_console::dsh_pool::rewrite_dsh_html;
use sm75_console::routes::dsh_model_info_from_state;
use sm75_console::{build_router, AppState, ConsoleConfig};
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::net::TcpListener;

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sm75-console-int-{tag}-{}",
        uuid::Uuid::new_v4()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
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

#[tokio::test]
async fn test_rt_schema_and_default_profiles_gpu_memory_utilization_exact_0_9() {
    let dir = temp_test_dir("gpu-util-09");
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

    // 1. /console-api/rt-schema must serialize gpu_memory_utilization as exact 0.9 (never 0.899999...)
    let schema_resp = client
        .get(format!("{base}/console-api/rt-schema"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(schema_resp.status(), 200);
    let schema_text = schema_resp.text().await.unwrap();
    assert!(
        schema_text.contains("0.9"),
        "/console-api/rt-schema JSON must contain exact 0.9"
    );
    assert!(
        !schema_text.contains("0.899999"),
        "/console-api/rt-schema JSON must NEVER contain float drift 0.899999"
    );

    let schema_json: Value = serde_json::from_str(&schema_text).unwrap();
    let gpu_param = schema_json["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["key"] == "gpu_memory_utilization")
        .expect("gpu_memory_utilization parameter must exist in rt-schema");
    let gpu_param_text = serde_json::to_string(gpu_param).unwrap();
    assert!(gpu_param_text.contains("0.9"));
    assert!(!gpu_param_text.contains("0.899999"));
    assert_eq!(schema_json["presets"]["4xT10"]["gpu_memory_utilization"], json!(0.9));

    // 2. /console-api/profiles default profiles must serialize gpu_memory_utilization as exact 0.9
    let profiles_resp = client
        .get(format!("{base}/console-api/profiles"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(profiles_resp.status(), 200);
    let profiles_text = profiles_resp.text().await.unwrap();
    assert!(
        profiles_text.contains("0.9"),
        "/console-api/profiles JSON must contain exact 0.9"
    );
    assert!(
        !profiles_text.contains("0.899999"),
        "/console-api/profiles JSON must NEVER contain float drift 0.899999"
    );

    let profiles_json: Value = serde_json::from_str(&profiles_text).unwrap();
    let profiles = profiles_json["profiles"].as_array().unwrap();
    assert!(!profiles.is_empty(), "default profiles must not be empty");
    let mut saw_exact_09 = false;
    for prof in profiles {
        if let Some(util_val) = prof["rtConfig"].get("gpu_memory_utilization") {
            let serialized = serde_json::to_string(util_val).unwrap();
            assert!(
                !serialized.contains("0.899999"),
                "profile {} gpu_memory_utilization drifted: {serialized}",
                prof["id"]
            );
            if serialized == "0.9" {
                saw_exact_09 = true;
            }
        }
    }
    assert!(
        saw_exact_09,
        "at least one default profile must serialize gpu_memory_utilization as exact 0.9"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_dsh_sessions_cold_safe_auth_acl_csrf_and_id_validation() {
    let dir = temp_test_dir("dsh-sessions");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        // Non-existent worker script proves cold-safe routes NEVER spawn Node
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

    // 1. Unauthenticated requests must be rejected with 401
    assert_eq!(
        client
            .get(format!("{base}/console-api/dsh/sessions"))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    assert_eq!(
        client
            .post(format!("{base}/console-api/dsh/sessions"))
            .json(&json!({}))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    assert_eq!(
        client
            .patch(format!("{base}/console-api/dsh/sessions/sess-1"))
            .json(&json!({ "title": "x" }))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    assert_eq!(
        client
            .delete(format!("{base}/console-api/dsh/sessions/sess-1"))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );

    // 2. Cold-safe GET /console-api/dsh/sessions returns 200 { ok: true, workerRunning: false, sessions: [] }
    for query in ["", "?wake=0", "?wake=false"] {
        let resp = client
            .get(format!("{base}/console-api/dsh/sessions{query}"))
            .header("cookie", &alice_cookie)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200, "cold GET{query} must return 200");
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["ok"], true);
        assert_eq!(body["workspaceId"], alice_ws.id);
        assert_eq!(body["workerRunning"], false);
        assert_eq!(body["sessions"], json!([]));
    }
    assert!(
        state.dsh_pool.list_workers(None).await.is_empty(),
        "cold GET /console-api/dsh/sessions must NEVER spawn a DSH worker"
    );

    // 3. Invalid session IDs must be rejected with 400 on PATCH and DELETE
    let overlong_id = "a".repeat(129);
    for bad_id in [
        "..%2Fevil",
        "foo..bar",
        "a%2Fb",
        "__proto__",
        "constructor",
        "bad%20space",
        overlong_id.as_str(),
    ] {
        let patch_resp = client
            .patch(format!("{base}/console-api/dsh/sessions/{bad_id}"))
            .header("cookie", &alice_cookie)
            .json(&json!({ "title": "rename" }))
            .send()
            .await
            .unwrap();
        assert_eq!(
            patch_resp.status(),
            400,
            "PATCH /console-api/dsh/sessions/{bad_id} must return 400"
        );

        let del_resp = client
            .delete(format!("{base}/console-api/dsh/sessions/{bad_id}"))
            .header("cookie", &alice_cookie)
            .send()
            .await
            .unwrap();
        assert_eq!(
            del_resp.status(),
            400,
            "DELETE /console-api/dsh/sessions/{bad_id} must return 400"
        );
    }

    // 4. CSRF cross-origin protection must reject mutating requests with 403
    assert_eq!(
        client
            .post(format!("{base}/console-api/dsh/sessions"))
            .header("cookie", &alice_cookie)
            .header("origin", "http://evil.example")
            .json(&json!({ "title": "csrf" }))
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        client
            .patch(format!("{base}/console-api/dsh/sessions/sess-valid_1.0"))
            .header("cookie", &alice_cookie)
            .header("origin", "http://evil.example")
            .json(&json!({ "title": "csrf" }))
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        client
            .delete(format!("{base}/console-api/dsh/sessions/sess-valid_1.0"))
            .header("cookie", &alice_cookie)
            .header("origin", "http://evil.example")
            .send()
            .await
            .unwrap()
            .status(),
        403
    );

    // 5. Workspace ACL isolation: bob cannot access or mutate alice's workspace sessions (403)
    assert_eq!(
        client
            .get(format!(
                "{base}/console-api/dsh/sessions?workspaceId={}",
                alice_ws.id
            ))
            .header("cookie", &bob_cookie)
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        client
            .post(format!("{base}/console-api/dsh/sessions"))
            .header("cookie", &bob_cookie)
            .json(&json!({ "workspaceId": alice_ws.id, "title": "hijack" }))
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        client
            .patch(format!("{base}/console-api/dsh/sessions/sess-valid_1.0"))
            .header("cookie", &bob_cookie)
            .json(&json!({ "workspaceId": alice_ws.id, "title": "hijack" }))
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        client
            .delete(format!(
                "{base}/console-api/dsh/sessions/sess-valid_1.0?workspaceId={}",
                alice_ws.id
            ))
            .header("cookie", &bob_cookie)
            .send()
            .await
            .unwrap()
            .status(),
        403
    );

    // 6. Standby workspace PATCH / DELETE on valid ID returns friendly Chinese 503/409 without spawning
    let standby_patch = client
        .patch(format!("{base}/console-api/dsh/sessions/sess-valid_1.0"))
        .header("cookie", &alice_cookie)
        .json(&json!({ "title": "测试重命名" }))
        .send()
        .await
        .unwrap();
    assert!(
        matches!(standby_patch.status().as_u16(), 409 | 503),
        "standby PATCH must return 409/503, got {}",
        standby_patch.status()
    );
    let standby_patch_json: Value = standby_patch.json().await.unwrap();
    assert!(standby_patch_json["error"]
        .as_str()
        .unwrap_or("")
        .contains("待机"));

    let standby_del = client
        .delete(format!("{base}/console-api/dsh/sessions/sess-valid_1.0"))
        .header("cookie", &alice_cookie)
        .send()
        .await
        .unwrap();
    assert!(
        matches!(standby_del.status().as_u16(), 409 | 503),
        "standby DELETE must return 409/503, got {}",
        standby_del.status()
    );
    let standby_del_json: Value = standby_del.json().await.unwrap();
    assert!(standby_del_json["error"]
        .as_str()
        .unwrap_or("")
        .contains("待机"));

    assert!(state.dsh_pool.list_workers(None).await.is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_plugins_dsh_cold_safe_never_exposes_internal_cordis_plumbing() {
    let dir = temp_test_dir("dsh-plugins-cold");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        dsh_worker_script: dir.join("nonexistent-launch-worker.mjs"),
        ..ConsoleConfig::default()
    };
    let (addr, state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    let create_u = client
        .post(format!("{base}/console-api/admin/users"))
        .header("cookie", &admin_cookie)
        .json(&json!({ "username": "alice", "password": "UserPass!1", "role": "user" }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_u.status(), 201);

    let alice_login = client
        .post(format!("{base}/console-api/auth/login"))
        .json(&json!({ "username": "alice", "password": "UserPass!1" }))
        .send()
        .await
        .unwrap();
    let alice_cookie = extract_cookie(&alice_login);

    for (cookie, expected_can_manage) in [(alice_cookie.as_str(), false), (admin_cookie.as_str(), true)] {
        let resp = client
            .get(format!("{base}/console-api/plugins/dsh"))
            .header("cookie", cookie)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let text = resp.text().await.unwrap();
        for forbidden in ["llm-pi-ai", "session-log-deepseek", "auxiliary-model-"] {
            assert!(
                !text.contains(forbidden),
                "/console-api/plugins/dsh cold response must never expose internal Cordis namespace {forbidden}: {text}"
            );
        }
        let val: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(val["ok"], true);
        assert_eq!(val["workerRunning"], false);
        assert_eq!(val["canManage"], expected_can_manage);
        assert_eq!(val["plugins"], json!([]));
    }

    assert!(state.dsh_pool.list_workers(None).await.is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_dsh_ssr_zero_sidebar_embedded_only_and_zh_cn_locale() {
    let rewritten = rewrite_dsh_html(
        r#"<!doctype html><html><head><base href="./"></head><body></body></html>"#,
        "/dsh/w/ws-demo",
    );
    assert!(rewritten.contains(r#"root.lang="zh-CN";"#));
    assert!(rewritten.contains(r#"html[data-sm75-embedded="1"]"#));
    assert!(rewritten.contains("--dsh-sidebar-width: 0px;"));
    assert!(rewritten.contains("--sidebar-left-width: 0px;"));
    assert!(rewritten.contains(r#"aside:has([data-slot="sidebar.workspaces"])"#));
    assert!(rewritten.contains(r#"aside:has([data-slot="sidebar.session.action"])"#));
    assert!(rewritten.contains(r#"aside:has([data-slot="sidebar.panellist"])"#));
    assert!(rewritten.contains(r#"[data-sidebar="left"]"#));
    assert!(rewritten.contains(r#"[data-slot="sidebar.left.toggle"]"#));
    assert!(rewritten.contains(r#"+ [role="separator"]"#));
    assert!(!rewritten.contains(r#"[data-sidebar="right"]"#));
}

#[tokio::test]
async fn test_dsh_model_info_never_falls_back_to_sm75_local_when_profiles_exist() {
    let dir = temp_test_dir("dsh-model-info");
    let cfg = ConsoleConfig {
        root_dir: dir.clone(),
        dsh_root: dir.join("dsh"),
        web_dist_dir: dir.join("web-dist"),
        dsh_worker_script: dir.join("nonexistent-launch-worker.mjs"),
        ..ConsoleConfig::default()
    };
    let (addr, state) = spawn_console(cfg).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();
    let admin_cookie = bootstrap_and_login_admin(&client, &base, &dir).await;

    // 1. Even with no running engine and no default_profile configured, seeded DB profiles exist,
    //    so dsh_model_info_from_state must resolve the actual served_model_name (never "sm75-local").
    let info_first = dsh_model_info_from_state(&state);
    assert_ne!(info_first.model, "sm75-local");
    assert_eq!(info_first.model, "Qwen4-35B-A3B-NVFP4");
    assert_eq!(info_first.arch, "qwen4");

    // Cold GET /console-api/dsh/overview also exposes the resolved model name (never "sm75-local")
    let ov: Value = client
        .get(format!("{base}/console-api/dsh/overview"))
        .header("cookie", &admin_cookie)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ov["workerState"], "standby");
    assert_eq!(ov["activeModel"], "Qwen4-35B-A3B-NVFP4");

    // 2. When default_chat_profile is set (and default_profile is empty), resolve it cleanly
    let mut settings = state.db.get_settings(&dir).unwrap();
    settings.default_profile.clear();
    settings.default_chat_profile = "muse-glimmer-1.5-30b-long".to_string();
    state.db.save_settings(&settings).unwrap();

    let info_chat = dsh_model_info_from_state(&state);
    assert_ne!(info_chat.model, "sm75-local");
    assert_eq!(info_chat.model, "Muse-Glimmer-1.5-30B-NVFP4");
    assert_eq!(info_chat.arch, "muse_glimmer");

    // 3. When default_profile is set, it takes precedence and resolves its served_model_name
    settings.default_profile = "qwen38-27b-long".to_string();
    state.db.save_settings(&settings).unwrap();

    let info_default = dsh_model_info_from_state(&state);
    assert_ne!(info_default.model, "sm75-local");
    assert_eq!(info_default.model, "Qwen3.8-27B-NVFP4");
    assert_eq!(info_default.arch, "qwen38");

    // 4. Custom profile set as default_profile resolves explicit served_model_name
    let mut custom = state
        .db
        .get_profile("qwen4-35b-a3b-long")
        .unwrap()
        .expect("builtin qwen4 profile");
    custom.id = "custom-qwen4-beta6".to_string();
    custom.name = "Custom Qwen4 Beta6".to_string();
    custom.is_builtin = false;
    custom.rt_config.served_model_name = "Qwen4-35B-A3B-NVFP4".to_string();
    state.db.upsert_profile(&custom, None).unwrap();

    settings.default_profile = custom.id.clone();
    state.db.save_settings(&settings).unwrap();

    let info_custom = dsh_model_info_from_state(&state);
    assert_ne!(info_custom.model, "sm75-local");
    assert_eq!(info_custom.model, "Qwen4-35B-A3B-NVFP4");

    // 5. Only when every profile is removed from DB does fallback return "sm75-local"
    settings.default_profile.clear();
    settings.default_chat_profile.clear();
    state.db.save_settings(&settings).unwrap();
    for prof in state.db.list_profiles().unwrap() {
        state.db.delete_profile(&prof.id).unwrap();
    }
    let info_empty = dsh_model_info_from_state(&state);
    assert_eq!(info_empty.model, "sm75-local");

    let _ = fs::remove_dir_all(&dir);
}
