use crate::attachments::{AttachmentStore, MAX_VIDEO_BYTES};
use crate::auth::{
    hash_password_argon2, validate_username, verify_user_password, AuthPrincipal, AuthService,
};
use crate::benchlocal::{
    csv_escape_cell, portable_report, BenchLocalClient, BenchRunContext, MAX_IMPORT_REPORT_BYTES,
};
use crate::benchmarks::{BenchmarksService, HistoryDeleteTarget, SpeedTestConfig};
use crate::config::{
    is_loopback_ip, normalize_ip, now_ms, set_private_dir_perms, set_private_file_perms,
    validate_profile_id, validate_safe_slug, AppError, AppResult, ConsoleConfig, CONSOLE_VERSION,
};
use crate::db::{
    ConsoleSettings, Db, DefaultSamplingConfig, PublicUser, UsageQueryFilter, UserRow, WorkspaceRow,
};
use crate::dsh_pool::{
    extract_ws_id_from_referer, resolve_workspace_file, validate_dsh_proxy_path, DshModelInfo,
    DshWorkerPool, WorkerSummary,
};
use crate::gateway::{
    anthropic_error_response, conversation_chat_stream, is_anthropic_v1_route,
    proxy_internal_dsh_v1, proxy_v1_gateway,
};
use crate::hardware::{find_nvapi_lib, read_local_pstate_state, trigger_pstate_p8, HardwareMonitor};
use crate::models::{
    delete_local_model, discover_matching_draft_models, register_local_model, resolve_model_roots,
    scan_local_models, search_remote_models_paged, spawn_model_download_job_with_registry,
    DownloadJobRegistry, DEFAULT_MODEL_SOURCE, DEFAULT_SEARCH_PAGE_SIZE,
};
use crate::rt_schema::{
    arch_to_model_family, build_rt_schema_response, hardware_profile_from_summary,
    media_limits_for_rt_config, normalize_and_validate_rt_config, parse_legacy_profile,
    read_host_ram_gib, recommended_rt_config, resolve_profile_config, rt_config_to_effective,
    rt_config_to_launch_plan_with_hw, ProfileRecord, RtConfig, DEFAULT_PACK_CACHE_DIR,
};
use crate::sse::{SseHub, SseMessage};
use crate::supervisor::{thinking_config_for_model, EngineSupervisor};
use crate::telemetry::TelemetryStore;
use axum::body::{Body, Bytes};
use axum::extract::ws::{Message as AxumMsg, WebSocket};
use axum::extract::{
    ConnectInfo, DefaultBodyLimit, FromRequest, FromRequestParts, Multipart, Path as AxumPath,
    Query, Request, State, WebSocketUpgrade,
};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, delete, get, patch, post, put};
use axum::{Json, Router};
use futures::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sm75_core::config::{resolve_pack_cache_quota_bytes, PackCacheQuotaMode};
use sm75_core::tuning::{HardwareTopologyProfile, SCHEMA_HASH, TUNING_SCHEMA_VERSION};
use sm75_loader::cache::{
    cleanup_orphan_pack_locks, cleanup_stale_pack_temps, count_orphan_pack_locks,
    delete_pack_group_atomic as loader_delete_pack_group_atomic, enforce_pack_cache_quota,
    parse_pack_group_fingerprint, PackFileLock,
};
use sm75_loader::model_pack::probe_model_pack_summary;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::convert::Infallible;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, UNIX_EPOCH};
use tokio::net::TcpStream;
use tokio::process::Command;
use tokio::sync::broadcast::error::RecvError;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::{
    HeaderName as TungHeaderName, HeaderValue as TungHeaderValue,
};
use tokio_tungstenite::tungstenite::Message as TungMsg;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};
use tower_http::compression::CompressionLayer;
use tower_http::trace::TraceLayer;

pub struct AppState {
    pub cfg: ConsoleConfig,
    pub db: Arc<Db>,
    pub auth: Arc<AuthService>,
    pub sse: Arc<SseHub>,
    pub hw: Arc<HardwareMonitor>,
    pub telemetry: Arc<TelemetryStore>,
    pub supervisor: Arc<EngineSupervisor>,
    pub dsh_pool: Arc<DshWorkerPool>,
    pub benchlocal: Arc<BenchLocalClient>,
    pub benchmarks: Arc<BenchmarksService>,
    pub download_jobs: Arc<DownloadJobRegistry>,
    pub attachments: Arc<AttachmentStore>,
    pub http: reqwest::Client,
    /// Dedicated streaming HTTP client with NO total request timeout (connect + idle read timeout only)
    /// so long 60s-300s+ code generations never get truncated by a total request deadline.
    pub streaming_http: reqwest::Client,
}

impl AppState {
    pub fn initialize(cfg: ConsoleConfig) -> AppResult<Arc<Self>> {
        let db = Arc::new(Db::open(&cfg.root_dir)?);
        let _report = db.migrate_legacy_data(&cfg.root_dir)?;
        let auth = Arc::new(AuthService::new(Arc::clone(&db), &cfg)?);
        let sse = Arc::new(SseHub::new());
        let hw = Arc::new(HardwareMonitor::new(cfg.rt_bin.clone()));

        // Probe live GPU topology once at startup and refresh un-customized built-in profiles
        // so 1/2/3/4/6/8-GPU hosts never stay stuck on a hardcoded 4x16G layout.
        let (gpu_count, per_gpu_mib) = hw.live_gpu_summary_sync();
        if let Err(err) = db.refresh_builtin_profiles_for_hardware(gpu_count, per_gpu_mib) {
            tracing::warn!(%err, "refresh_builtin_profiles_for_hardware failed during init");
        }

        let telemetry = Arc::new(TelemetryStore::new());
        telemetry.set_data_dir(cfg.root_dir.clone());

        let supervisor = Arc::new(EngineSupervisor::new(
            cfg.clone(),
            Arc::clone(&db),
            Arc::clone(&sse),
            Arc::clone(&hw),
        ));
        let dsh_pool = Arc::new(DshWorkerPool::new(cfg.clone()));
        let benchlocal = Arc::new(BenchLocalClient::new(&cfg, Arc::clone(&db), Arc::clone(&sse)));
        let bench_http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_default();
        let benchmarks = Arc::new(BenchmarksService::new(
            &cfg,
            Arc::clone(&db),
            Arc::clone(&sse),
            bench_http,
        ));
        let download_jobs = Arc::new(DownloadJobRegistry::new());
        let attachments = Arc::new(AttachmentStore::new(&cfg.root_dir, Arc::clone(&db))?);
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(1800))
            .build()
            .unwrap_or_default();
        let streaming_http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .read_timeout(Duration::from_secs(600))
            .build()
            .unwrap_or_default();

        Ok(Arc::new(Self {
            cfg,
            db,
            auth,
            sse,
            hw,
            telemetry,
            supervisor,
            dsh_pool,
            benchlocal,
            benchmarks,
            download_jobs,
            attachments,
            http,
            streaming_http,
        }))
    }
}

/// Safe peer IP extractor compatible with both `ConnectInfo<SocketAddr>` and in-process tests.
#[derive(Debug, Clone, Copy)]
pub struct PeerIp(pub IpAddr);

impl<S: Send + Sync> FromRequestParts<S> for PeerIp {
    type Rejection = Infallible;

    async fn from_request_parts(
        parts: &mut axum::http::request::Parts,
        _state: &S,
    ) -> Result<Self, Self::Rejection> {
        let ip = parts
            .extensions
            .get::<ConnectInfo<SocketAddr>>()
            .map(|ci| normalize_ip(ci.0.ip()))
            .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST));
        Ok(PeerIp(ip))
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    // Streaming router has NO CompressionLayer so SSE streams and DSH chunked/SSE responses
    // flush immediately without buffering or 5s timeout interference.
    let streaming = Router::new()
        .route("/console-api/stream", get(sse_stream_handler))
        .route(
            "/console-api/speedtest/events",
            get(speedtest_events_handler),
        )
        .route(
            "/console-api/benchmarks/speedtest/events",
            get(speedtest_events_handler),
        )
        .route(
            "/console-api/conversations/{id}/chat",
            post(conversation_chat_handler),
        )
        .route("/v1/{*path}", any(v1_gateway_handler))
        .route("/internal/dsh-v1/{*path}", any(internal_dsh_v1_handler))
        // Original gengchaogit/llm_speedtest v3.5 HTTP + WebSocket reverse proxy
        .route("/bench-app/speedtest", any(speedtest_app_root_handler))
        .route(
            "/bench-app/speedtest/",
            any(speedtest_app_root_slash_handler),
        )
        .route(
            "/bench-app/speedtest/{*rest}",
            any(speedtest_app_proxy_handler),
        )
        // DSH canonical workspace mount (`/dsh/w/{ws_id}/...`) + backward-compat `/dsh*`
        .route("/dsh", any(dsh_compat_root_handler))
        .route("/dsh/", any(dsh_compat_root_handler))
        .route("/dsh/{*path}", any(dsh_dispatch_handler))
        // DSH root safety-net proxy routes (WebUI assets live under `/console-assets/*`).
        // All routes strictly enforce session auth + workspace ACL before proxying.
        .route("/plugins", any(dsh_safetynet_plugins_root_handler))
        .route("/plugins/", any(dsh_safetynet_plugins_slash_handler))
        .route("/plugins/{*rest}", any(dsh_safetynet_plugins_handler))
        .route("/api/{*rest}", any(dsh_safetynet_api_handler))
        .route("/assets/{*rest}", any(dsh_safetynet_assets_handler))
        .route("/open-in-app/{*rest}", any(dsh_safetynet_open_in_app_handler))
        .route(
            "/manifest.webmanifest",
            any(dsh_safetynet_manifest_handler),
        );

    let api_and_static = Router::new()
        // Health & Auth
        .route("/console-api/healthz", get(healthz_handler))
        .route("/console-api/auth/me", get(auth_me_handler))
        .route("/console-api/session", get(auth_me_handler))
        .route("/console-api/auth/login", post(auth_login_handler))
        .route("/console-api/login", post(auth_login_handler))
        .route("/console-api/auth/register", post(auth_register_handler))
        .route("/console-api/auth/logout", post(auth_logout_handler))
        .route("/console-api/logout", post(auth_logout_handler))
        .route("/console-api/auth/password", put(auth_password_handler))
        // Admin Users, Audit, Security
        .route(
            "/console-api/admin/users",
            get(admin_list_users_handler).post(admin_create_user_handler),
        )
        .route(
            "/console-api/admin/users/{id}",
            patch(admin_update_user_handler).delete(admin_delete_user_handler),
        )
        .route(
            "/console-api/admin/users/{id}/approve",
            post(admin_approve_user_handler),
        )
        .route(
            "/console-api/admin/users/{id}/reject",
            post(admin_reject_user_handler),
        )
        .route(
            "/console-api/admin/users/{id}/reset-password",
            post(admin_reset_user_password_handler),
        )
        .route("/console-api/admin/audit", get(admin_audit_handler))
        .route(
            "/console-api/admin/security",
            get(admin_get_security_handler)
                .put(admin_update_security_handler)
                .post(admin_update_security_handler),
        )
        .route(
            "/console-api/security",
            get(admin_get_security_handler)
                .put(admin_update_security_handler)
                .post(admin_update_security_handler),
        )
        // Workspaces & Members (self-service for workspace owners + global admin)
        .route(
            "/console-api/workspaces",
            get(list_workspaces_handler).post(create_workspace_handler),
        )
        .route(
            "/console-api/workspaces/{id}",
            patch(update_workspace_handler).delete(delete_workspace_handler),
        )
        .route(
            "/console-api/workspaces/{id}/members",
            get(list_workspace_members_handler).post(add_workspace_member_handler),
        )
        .route(
            "/console-api/workspaces/{id}/members/{user_id}",
            patch(update_workspace_member_handler).delete(remove_workspace_member_handler),
        )
        // Personal API Keys, Preferences & Usage
        .route(
            "/console-api/me/api-keys",
            get(list_my_api_keys_handler).post(create_my_api_key_handler),
        )
        .route(
            "/console-api/me/api-keys/{id}",
            delete(delete_my_api_key_handler),
        )
        .route(
            "/console-api/me/preferences",
            get(get_my_preferences_handler).put(put_my_preferences_handler),
        )
        .route("/console-api/usage", get(usage_handler))
        .route(
            "/console-api/api-access",
            get(api_access_get_handler).post(api_access_post_handler),
        )
        .route("/console-api/api-access/reveal", post(api_access_reveal_handler))
        // Conversations, Messages & Attachments
        .route(
            "/console-api/conversations",
            get(list_conversations_handler).post(create_conversation_handler),
        )
        .route(
            "/console-api/conversations/{id}",
            patch(update_conversation_handler).delete(delete_conversation_handler),
        )
        .route(
            "/console-api/conversations/{id}/messages",
            get(list_messages_handler),
        )
        .route("/console-api/attachments", post(upload_attachment_handler))
        .route(
            "/console-api/attachments/{id}",
            get(get_attachment_handler).delete(delete_attachment_handler),
        )
        // RT Schema, Tuning Resolution, Profiles & Runtime
        .route("/console-api/rt-schema", get(rt_schema_handler))
        .route("/console-api/runtime", get(runtime_handler))
        .route("/console-api/runtime/config", get(runtime_config_handler))
        .route("/console-api/logs", get(logs_handler))
        .route(
            "/console-api/profiles",
            get(list_profiles_handler).post(upsert_profile_handler),
        )
        .route(
            "/console-api/profiles/resolve",
            post(resolve_profile_handler),
        )
        .route(
            "/console-api/profiles/validate",
            post(validate_profile_handler),
        )
        .route(
            "/console-api/profiles/import",
            post(import_profiles_handler),
        )
        .route(
            "/console-api/profiles/export",
            get(export_all_profiles_handler),
        )
        .route("/console-api/profiles/{id}", delete(delete_profile_handler))
        .route(
            "/console-api/profiles/{id}/delete",
            post(delete_profile_handler),
        )
        .route(
            "/console-api/profiles/{id}/default",
            post(set_default_profile_handler),
        )
        .route(
            "/console-api/profiles/{id}/export",
            get(export_profile_handler),
        )
        .route(
            "/console-api/profiles/{id}/apply",
            post(apply_profile_handler),
        )
        .route(
            "/console-api/profiles/{id}/start",
            post(apply_profile_handler),
        )
        .route("/console-api/profiles/{id}/stop", post(stop_profile_handler))
        .route(
            "/console-api/profiles/{id}/status",
            get(profile_status_handler),
        )
        .route(
            "/console-api/profiles/{id}/preview",
            get(profile_preview_handler),
        )
        .route("/console-api/profiles/{id}/logs", get(profile_logs_handler))
        .route(
            "/console-api/profiles/{id}/history",
            get(profile_history_handler),
        )
        // Models & Jobs
        .route(
            "/console-api/models",
            get(list_models_handler).post(create_or_download_model_handler),
        )
        .route("/console-api/models/search", get(search_models_handler))
        .route("/console-api/model-search", get(search_models_handler))
        .route("/console-api/models/download", post(download_model_handler))
        .route("/console-api/download", post(download_model_handler))
        .route("/console-api/models/{id}", delete(delete_model_handler))
        .route("/console-api/jobs", get(list_jobs_handler))
        .route("/console-api/jobs/{id}/cancel", post(cancel_job_handler))
        // Monitor, Hardware, Power, Diagnostics
        .route(
            "/console-api/monitor/snapshot",
            get(monitor_snapshot_handler),
        )
        .route("/console-api/monitor/live", get(live_summary_handler))
        .route("/console-api/live-summary", get(live_summary_handler))
        .route("/console-api/hardware", get(hardware_handler))
        .route("/console-api/power", get(power_get_handler))
        .route("/console-api/power/p8", post(power_p8_handler))
        .route(
            "/console-api/diagnostics/doctor",
            get(diagnostics_doctor_handler),
        )
        .route("/console-api/diagnostics/plan", get(diagnostics_plan_handler))
        // BenchLocal
        .route(
            "/console-api/benchlocal",
            get(benchlocal_get_handler).post(benchlocal_post_handler),
        )
        .route("/console-api/benchlocal/run", post(benchlocal_run_handler))
        .route(
            "/console-api/benchlocal/cancel",
            post(benchlocal_cancel_handler),
        )
        .route(
            "/console-api/benchlocal/result",
            get(benchlocal_result_handler),
        )
        .route(
            "/console-api/benchlocal/case",
            get(benchlocal_case_handler),
        )
        .route(
            "/console-api/benchlocal/resume",
            post(benchlocal_resume_handler),
        )
        .route("/console-api/benchlocal/name", post(benchlocal_name_handler))
        .route(
            "/console-api/benchlocal/jobs/{id}",
            delete(benchlocal_delete_job_handler),
        )
        .route(
            "/console-api/benchlocal/import",
            post(benchlocal_import_handler),
        )
        .route(
            "/console-api/benchlocal/export",
            get(benchlocal_export_handler),
        )
        .route(
            "/console-api/benchlocal/pstate",
            get(benchlocal_pstate_handler),
        )
        // SpeedTest (Pure-Rust + Original gengchaogit/llm_speedtest v3.5 App Host & History Bridge)
        .route("/console-api/speedtest/status", get(speedtest_status_handler))
        .route(
            "/console-api/benchmarks/speedtest/status",
            get(speedtest_status_handler),
        )
        .route(
            "/console-api/speedtest/app-status",
            get(speedtest_app_status_handler),
        )
        .route(
            "/console-api/speedtest/app-restart",
            post(speedtest_app_restart_handler),
        )
        .route("/console-api/speedtest/start", post(speedtest_start_handler))
        .route(
            "/console-api/benchmarks/speedtest/start",
            post(speedtest_start_handler),
        )
        .route(
            "/console-api/speedtest/cancel",
            post(speedtest_cancel_handler),
        )
        .route(
            "/console-api/benchmarks/speedtest/cancel",
            post(speedtest_cancel_handler),
        )
        .route(
            "/console-api/speedtest/history",
            get(speedtest_list_history_handler)
                .post(speedtest_save_history_handler)
                .delete(speedtest_clear_history_handler),
        )
        .route(
            "/console-api/benchmarks/speedtest/history",
            get(speedtest_list_history_handler)
                .post(speedtest_save_history_handler)
                .delete(speedtest_clear_history_handler),
        )
        .route(
            "/console-api/speedtest/history/clear",
            post(speedtest_clear_history_handler),
        )
        .route(
            "/console-api/speedtest/history/import",
            post(speedtest_import_handler),
        )
        .route(
            "/console-api/speedtest/history/{id}",
            get(speedtest_get_history_handler)
                .patch(speedtest_patch_history_handler)
                .delete(speedtest_delete_history_handler),
        )
        .route(
            "/console-api/speedtest/history/{id}/delete",
            post(speedtest_delete_history_handler),
        )
        .route(
            "/console-api/speedtest/history/{id}/notes",
            post(speedtest_post_history_notes_handler),
        )
        .route(
            "/console-api/benchmarks/speedtest/history/{id}",
            get(speedtest_get_history_handler)
                .patch(speedtest_patch_history_handler)
                .delete(speedtest_delete_history_handler),
        )
        .route(
            "/console-api/speedtest/import",
            post(speedtest_import_handler),
        )
        .route(
            "/console-api/benchmarks/speedtest/import",
            post(speedtest_import_handler),
        )
        .route(
            "/console-api/speedtest/export",
            get(speedtest_export_handler),
        )
        .route(
            "/console-api/benchmarks/speedtest/export",
            get(speedtest_export_handler),
        )
        // Unified benchmark extensions endpoint
        .route(
            "/console-api/benchmarks/extension",
            get(benchmarks_extension_get_handler).post(benchmarks_extension_post_handler),
        )
        // Storage: .sm75pack Cache Governance (admin-only)
        .route(
            "/console-api/storage/pack-cache",
            get(pack_cache_summary_handler),
        )
        .route(
            "/console-api/storage/pack-cache/prune",
            post(pack_cache_prune_handler),
        )
        // DSH Management, Deep-Fusion Capabilities & Workspace File Jail
        .route("/console-api/dsh/ensure", post(dsh_ensure_handler))
        .route("/console-api/dsh/prewarm", post(dsh_prewarm_handler))
        .route("/console-api/dsh/status", get(dsh_status_handler))
        .route("/console-api/dsh/stop", post(dsh_stop_handler))
        .route("/console-api/dsh/overview", get(dsh_overview_handler))
        .route(
            "/console-api/dsh/sessions",
            get(dsh_sessions_list_handler).post(dsh_sessions_create_handler),
        )
        .route(
            "/console-api/dsh/sessions/{id}",
            patch(dsh_session_patch_handler).delete(dsh_session_delete_handler),
        )
        .route("/console-api/dsh/mcp", get(dsh_mcp_list_handler))
        .route(
            "/console-api/dsh/mcp/{name}",
            put(dsh_mcp_upsert_handler).delete(dsh_mcp_delete_handler),
        )
        .route("/console-api/plugins/dsh", get(dsh_plugins_list_handler))
        .route(
            "/console-api/plugins/dsh/toggle",
            post(dsh_plugin_toggle_handler),
        )
        .route("/console-api/dsh/skills", get(dsh_skills_list_handler))
        .route(
            "/console-api/dsh/skills/{slug}",
            put(dsh_skill_upsert_handler).delete(dsh_skill_delete_handler),
        )
        .route(
            "/console-api/workspace-file",
            get(workspace_file_download_handler),
        )
        // Settings
        .route(
            "/console-api/settings",
            get(get_settings_handler)
                .put(put_settings_handler)
                .post(put_settings_handler),
        )
        // Brand Static Assets (real yellow/blue lightning asset, never fake hexagon)
        .route("/brand/{*path}", get(brand_asset_handler))
        .route("/favicon.ico", get(favicon_handler))
        .route("/favicon.svg", get(favicon_handler))
        // Static Frontend Dist (`/console-assets/*` + SPA Fallback)
        .fallback(static_web_dist_handler)
        .layer(CompressionLayer::new());

    Router::new()
        .merge(streaming)
        .merge(api_and_static)
        .layer(DefaultBodyLimit::max(110 * 1024 * 1024))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

fn json_no_store(status: StatusCode, body: Value) -> Response {
    let mut resp = (status, Json(body)).into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

const DSH_WORKSPACE_COOKIE: &str = "sm75_dsh_ws";
const MAX_WORKSPACE_DOWNLOAD_BYTES: u64 = 64 * 1024 * 1024;
/// Official VLLM-SM75 yellow/blue lightning brand mark (mirrors `web-ui/public/brand/favicon.svg`),
/// used strictly as fallback when neither `web_dist/brand/favicon.svg` nor
/// `/opt/sm75-workbench/console/branding/favicon.svg` is present on disk.
const OFFICIAL_BRAND_FAVICON_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><title>VLLM-SM75 Accelerated</title><rect x="16" y="16" width="480" height="480" rx="108" fill="#101c30"/><polygon points="76,164 228,164 228,448" fill="#ffb510"/><polygon points="310,155 454,80 354,448 228,448" fill="#2999f5"/><polygon points="109,329 69,405 98,405 82,480 159,384 124,384 147,329" fill="#ffe05a" stroke="#101c30" stroke-width="8" stroke-linejoin="round" opacity="0.78"/></svg>"##;

fn effective_peer_ip(state: &AppState, headers: &HeaderMap, socket_ip: IpAddr) -> IpAddr {
    state.auth.resolve_client_ip(headers, socket_ip)
}

fn require_auth_and_origin(
    state: &AppState,
    headers: &HeaderMap,
    socket_ip: IpAddr,
    mutating: bool,
) -> AppResult<AuthPrincipal> {
    let client_ip = effective_peer_ip(state, headers, socket_ip);
    let principal = state.auth.authenticate_request(headers, client_ip)?;
    if mutating {
        state.auth.check_origin(headers, socket_ip, false)?;
    }
    Ok(principal)
}

fn require_persisted_user(principal: &AuthPrincipal) -> AppResult<()> {
    if principal.user_id == "local-admin" {
        return Err(AppError::BadRequest("请先创建管理员账号".to_string()));
    }
    Ok(())
}

fn extract_cookie_value(headers: &HeaderMap, name: &str) -> Option<String> {
    let prefix = format!("{name}=");
    for hdr in headers.get_all(header::COOKIE) {
        if let Ok(raw) = hdr.to_str() {
            for part in raw.split(';') {
                let trimmed = part.trim();
                if let Some(val) = trimmed.strip_prefix(&prefix) {
                    if !val.is_empty() {
                        return Some(val.to_string());
                    }
                }
            }
        }
    }
    None
}

/// Non-`HttpOnly` workspace hint cookie at `Path=/` (Contract C-601 Fix #6).
/// Contains ONLY the non-secret workspace ID so `sm75-brand` client download helpers
/// and DSH root safety-net proxy routes can resolve the active workspace seamlessly,
/// while the real `sm75_session` authentication cookie remains `HttpOnly; SameSite=Strict`.
fn make_dsh_ws_cookie(workspace_id: &str, secure: bool) -> String {
    let sec = if secure { "; Secure" } else { "" };
    format!("{DSH_WORKSPACE_COOKIE}={workspace_id}; SameSite=Lax; Path=/{sec}")
}

fn make_clear_dsh_ws_cookie(secure: bool) -> String {
    let sec = if secure { "; Secure" } else { "" };
    format!("{DSH_WORKSPACE_COOKIE}=; Max-Age=0; SameSite=Lax; Path=/{sec}")
}

fn current_hardware_profile(state: &AppState) -> HardwareTopologyProfile {
    let (detected_count, detected_mib) = state.hw.host_gpu_summary();
    let gpu_count = if detected_count > 0 { detected_count } else { 4 };
    let switch_full_mesh = state
        .hw
        .cached_p2p_matrix()
        .map(|pm| pm.switch_full_mesh)
        .unwrap_or(false);
    let (host_ram_gib, _) = read_host_ram_gib();
    hardware_profile_from_summary(gpu_count, detected_mib, switch_full_mesh, Some(host_ram_gib))
}

pub fn dsh_model_info_from_state(state: &AppState) -> DshModelInfo {
    let eff = state.supervisor.effective_profile();
    let active_id = eff.as_ref().map(|p| p.id.clone());
    let resolved_prof = eff.or_else(|| {
        let settings = state.db.get_settings(&state.cfg.root_dir).ok()?;
        if !settings.default_profile.trim().is_empty() {
            if let Ok(Some(p)) = state.db.get_profile(settings.default_profile.trim()) {
                return Some(p);
            }
        }
        if !settings.default_chat_profile.trim().is_empty() {
            if let Ok(Some(p)) = state.db.get_profile(settings.default_chat_profile.trim()) {
                return Some(p);
            }
        }
        state.db.list_profiles().ok()?.into_iter().next()
    });

    if let Some(prof) = resolved_prof {
        let limits = media_limits_for_rt_config(&prof.rt_config);
        let is_effective = active_id.as_deref() == Some(prof.id.as_str());
        let ctx = if is_effective {
            state
                .supervisor
                .runtime_snapshot()
                .get("maxModelLen")
                .and_then(Value::as_u64)
        } else {
            None
        }
        .or_else(|| {
            if prof.rt_config.max_model_len > 0 {
                Some(prof.rt_config.max_model_len as u64)
            } else {
                None
            }
        });
        let model = {
            let served = prof.rt_config.served_model_name.trim();
            if !served.is_empty() {
                served.to_string()
            } else {
                Path::new(&prof.rt_config.model_path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| prof.name.clone())
            }
        };
        let arch = {
            let rt_arch = prof.rt_config.arch.trim();
            if !rt_arch.is_empty() {
                rt_arch.to_string()
            } else if !prof.model_family.trim().is_empty() {
                prof.model_family.trim().to_string()
            } else {
                "qwen4".to_string()
            }
        };
        return DshModelInfo {
            model,
            arch,
            allow_image: limits.allow_image,
            context_window: ctx,
        };
    }
    DshModelInfo {
        model: "sm75-local".to_string(),
        arch: "qwen4".to_string(),
        allow_image: false,
        context_window: None,
    }
}

fn require_workspace_owner_or_admin(
    state: &AppState,
    principal: &AuthPrincipal,
    workspace_id: &str,
) -> AppResult<crate::db::WorkspaceRow> {
    let ws = state
        .db
        .get_workspace(workspace_id)?
        .ok_or_else(|| AppError::NotFound("工作区不存在".to_string()))?;
    let allowed = principal.is_admin()
        || state
            .db
            .is_workspace_owner_or_admin(&principal.user_id, workspace_id)?;
    if !allowed {
        return Err(AppError::forbidden(
            "workspace_owner_required",
            "仅工作区拥有者或管理员可执行此操作",
        ));
    }
    Ok(ws)
}

fn normalize_workspace_member_role(raw: Option<&str>) -> AppResult<&'static str> {
    match raw.map(str::trim).unwrap_or("editor").to_ascii_lowercase().as_str() {
        "owner" => Ok("owner"),
        "editor" | "member" | "write" | "" => Ok("editor"),
        "viewer" | "readonly" | "read" => Ok("viewer"),
        other => Err(AppError::BadRequest(format!(
            "无效的工作区成员角色: {other}（仅支持 owner / editor / viewer）"
        ))),
    }
}

// ============================================================================
// Health & Auth Handlers
// ============================================================================

async fn healthz_handler(PeerIp(peer_ip): PeerIp) -> Response {
    if !is_loopback_ip(peer_ip) {
        return AppError::forbidden("loopback_only", "仅允许本机健康检查").into_response();
    }
    json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "runtime": "sm75-console",
            "version": CONSOLE_VERSION,
        }),
    )
}

async fn auth_me_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let client_ip = effective_peer_ip(&state, &headers, peer_ip);
    if !state.auth.is_network_allowed(client_ip) {
        return Err(AppError::forbidden("ip_blocked", "当前地址不在允许网段内"));
    }
    let has_admin = state.db.has_admin_user()?;
    let settings = state.db.get_settings(&state.cfg.root_dir)?;
    let principal = state.auth.authenticate_request(&headers, client_ip).ok();
    let mut dsh_worker_ready = false;
    let mut dsh_default_ws_id: Option<String> = None;
    let workspaces = if let Some(ref p) = principal {
        if p.user_id != "local-admin" {
            let _ = state
                .db
                .ensure_personal_workspace(&p.user_id, &p.username);
            if let Some(ws_id) = resolve_default_dsh_workspace_for_prewarm(&state, p, &headers) {
                let ready = state.dsh_pool.is_worker_ready(&p.user_id, &ws_id).await;
                if !ready && state.cfg.dsh_prewarm {
                    spawn_dsh_prewarm_for_user(
                        Arc::clone(&state),
                        p.user_id.clone(),
                        ws_id.clone(),
                        p.is_admin(),
                    );
                }
                dsh_worker_ready = ready;
                dsh_default_ws_id = Some(ws_id);
            }
        }
        state
            .db
            .list_workspaces_for_user(&p.user_id, p.is_admin())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let mut resp = json_no_store(
        StatusCode::OK,
        json!({
            "authenticated": principal.is_some(),
            "user": principal,
            "accountConfigured": has_admin,
            "allowRegistration": settings.allow_registration,
            "workspaces": workspaces,
            "dshWorkerReady": dsh_worker_ready,
            "dshDefaultWorkspaceId": dsh_default_ws_id,
            "version": state.cfg.version,
        }),
    );
    // Keep browser cookie Max-Age aligned when sliding session expiry refreshed SQLite.
    if principal.as_ref().is_some_and(|p| p.session_refreshed) {
        if let Some(raw_tok) = AuthService::extract_session_token(&headers) {
            let refreshed_cookie = state
                .auth
                .make_session_cookie(&raw_tok, &headers, peer_ip, false);
            if let Ok(hv) = HeaderValue::from_str(&refreshed_cookie) {
                resp.headers_mut().append(header::SET_COOKIE, hv);
            }
        }
    }
    Ok(resp)
}

#[derive(Deserialize)]
struct LoginReq {
    username: Option<String>,
    password: Option<String>,
    token: Option<String>,
}

async fn auth_login_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<LoginReq>,
) -> AppResult<Response> {
    let client_ip = effective_peer_ip(&state, &headers, peer_ip);
    if !state.auth.is_network_allowed(client_ip) {
        return Err(AppError::forbidden("ip_blocked", "当前地址不在允许网段内"));
    }
    state.auth.check_origin(&headers, peer_ip, false)?;
    let (principal, cookie) = if let Some(username) = body.username {
        let password = body.password.unwrap_or_default();
        state
            .auth
            .login_with_password(&username, &password, &headers, peer_ip)?
    } else if let Some(token) = body.token {
        state
            .auth
            .login_with_bootstrap_token(&token, &headers, peer_ip)?
    } else {
        return Err(AppError::BadRequest("请提供用户名密码或启动令牌".to_string()));
    };

    if principal.user_id != "local-admin" && state.cfg.dsh_prewarm {
        if let Some(ws_id) = resolve_default_dsh_workspace_for_prewarm(&state, &principal, &headers)
        {
            spawn_dsh_prewarm_for_user(
                Arc::clone(&state),
                principal.user_id.clone(),
                ws_id,
                principal.is_admin(),
            );
        }
    }

    state.db.write_audit(
        Some(&principal.user_id),
        &principal.username,
        "auth.login",
        &principal.method,
        &json!({ "role": principal.role }),
        &client_ip.to_string(),
    );

    let mut resp = json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "user": principal,
            "expiresAt": principal.expires_at,
        }),
    );
    if let Ok(hv) = HeaderValue::from_str(&cookie) {
        resp.headers_mut().insert(header::SET_COOKIE, hv);
    }
    Ok(resp)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RegisterReq {
    username: String,
    password: String,
    display_name: Option<String>,
}

async fn auth_register_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<RegisterReq>,
) -> AppResult<Response> {
    let client_ip = effective_peer_ip(&state, &headers, peer_ip);
    if !state.auth.is_network_allowed(client_ip) {
        return Err(AppError::forbidden("ip_blocked", "当前地址不在允许网段内"));
    }
    state.auth.check_origin(&headers, peer_ip, false)?;

    let username = validate_username(&body.username)?;
    let display_name = body
        .display_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&username)
        .to_string();

    let has_admin = state.db.has_admin_user()?;
    let settings = state.db.get_settings(&state.cfg.root_dir)?;

    let (role, status) = if !has_admin {
        let caller = state.auth.authenticate_request(&headers, client_ip)?;
        caller.require_admin()?;
        ("admin", "active")
    } else if settings.allow_registration {
        if settings.auto_approve_registration {
            ("user", "active")
        } else {
            ("pending", "pending")
        }
    } else {
        return Err(AppError::forbidden(
            "registration_disabled",
            "管理员未开放自助注册",
        ));
    };

    let pw_hash = hash_password_argon2(&body.password)?;
    let uid = state.db.create_user_raw(
        &username,
        &display_name,
        &pw_hash,
        "argon2id",
        None,
        role,
        status,
    )?;
    let ws = state.db.ensure_personal_workspace(&uid, &username)?;

    if !has_admin {
        state.auth.clear_bootstrap_sessions();
    }

    state.db.write_audit(
        Some(&uid),
        &username,
        "auth.register",
        &uid,
        &json!({ "role": role, "status": status }),
        &client_ip.to_string(),
    );

    let user = state
        .db
        .get_user_by_id(&uid)?
        .ok_or_else(|| AppError::Internal("新建用户读取失败".to_string()))?;

    Ok(json_no_store(
        StatusCode::CREATED,
        json!({
            "ok": true,
            "user": PublicUser::from(&user),
            "workspace": ws,
            "pendingApproval": role == "pending",
        }),
    ))
}

async fn auth_logout_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    state.auth.check_origin(&headers, peer_ip, false)?;
    if let Some((uid, has_remaining)) = state.auth.logout_with_user(&headers) {
        if !has_remaining && uid != "local-admin" {
            state.dsh_pool.stop_user_workers(&uid).await;
        }
    }
    let mut resp = json_no_store(StatusCode::OK, json!({ "ok": true }));
    let cleared = state.auth.make_session_cookie("", &headers, peer_ip, true);
    if let Ok(hv) = HeaderValue::from_str(&cleared) {
        resp.headers_mut().append(header::SET_COOKIE, hv);
    }
    let secure = state.auth.is_secure_request(&headers, peer_ip);
    if let Ok(hv) = HeaderValue::from_str(&make_clear_dsh_ws_cookie(secure)) {
        resp.headers_mut().append(header::SET_COOKIE, hv);
    }
    Ok(resp)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ChangePasswordReq {
    current_password: String,
    new_password: String,
}

async fn auth_password_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<ChangePasswordReq>,
) -> AppResult<Response> {
    let principal = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    require_persisted_user(&principal)?;
    let user = state
        .db
        .get_user_by_id(&principal.user_id)?
        .ok_or_else(|| AppError::NotFound("当前账号不存在".to_string()))?;
    let (valid, _) = verify_user_password(&user, &body.current_password)?;
    if !valid {
        return Err(AppError::BadRequest("当前密码错误".to_string()));
    }
    let new_hash = hash_password_argon2(&body.new_password)?;
    state.db.update_user_password(&user.id, &new_hash)?;
    state
        .db
        .delete_user_sessions(&user.id, principal.session_hash.as_deref())?;
    state.db.write_audit(
        Some(&user.id),
        &user.username,
        "auth.password_change",
        &user.id,
        &json!({}),
        &principal.peer_ip.to_string(),
    );
    Ok(json_no_store(StatusCode::OK, json!({ "ok": true })))
}

// ============================================================================
// Admin Users, Audit & Security
// ============================================================================

async fn admin_list_users_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let users: Vec<PublicUser> = state
        .db
        .list_users()?
        .iter()
        .map(PublicUser::from)
        .collect();
    Ok(json_no_store(StatusCode::OK, json!({ "users": users })))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct AdminCreateUserReq {
    username: String,
    password: String,
    display_name: Option<String>,
    role: Option<String>,
}

async fn admin_create_user_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<AdminCreateUserReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let username = validate_username(&body.username)?;
    let display_name = body
        .display_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&username)
        .to_string();
    let role = body.role.as_deref().unwrap_or("user");
    if !matches!(role, "admin" | "user" | "pending" | "disabled") {
        return Err(AppError::BadRequest("无效用户角色".to_string()));
    }
    let status = match role {
        "pending" => "pending",
        "disabled" => "disabled",
        _ => "active",
    };
    let pw_hash = hash_password_argon2(&body.password)?;
    let uid = state
        .db
        .create_user_raw(&username, &display_name, &pw_hash, "argon2id", None, role, status)?;
    let _ = state.db.ensure_personal_workspace(&uid, &username);
    if role == "admin" {
        state.auth.clear_bootstrap_sessions();
    }
    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "admin.user.create",
        &uid,
        &json!({ "username": username, "role": role }),
        &p.peer_ip.to_string(),
    );
    let created = state
        .db
        .get_user_by_id(&uid)?
        .ok_or_else(|| AppError::Internal("创建用户后查询失败".to_string()))?;
    Ok(json_no_store(
        StatusCode::CREATED,
        json!({ "user": PublicUser::from(&created) }),
    ))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct AdminUpdateUserReq {
    display_name: Option<String>,
    role: Option<String>,
    status: Option<String>,
    password: Option<String>,
}

async fn admin_update_user_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(body): Json<AdminUpdateUserReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    if let Some(ref st) = body.status {
        if !matches!(st.as_str(), "active" | "pending" | "disabled" | "rejected") {
            return Err(AppError::BadRequest("无效用户状态".to_string()));
        }
    }
    let derived_status = body.status.clone().or_else(|| {
        body.role.as_deref().map(|r| match r {
            "pending" => "pending".to_string(),
            "disabled" => "disabled".to_string(),
            _ => "active".to_string(),
        })
    });
    let existing_user = state
        .db
        .get_user_by_id(&id)?
        .ok_or_else(|| AppError::NotFound("用户不存在".to_string()))?;
    let prev_role = existing_user.role;
    let prev_status = existing_user.status;

    let clean_name = body
        .display_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let updated = state.db.update_user_admin_fields(
        &id,
        clean_name,
        body.role.as_deref(),
        derived_status.as_deref(),
    )?;
    let password_changed = body
        .password
        .as_deref()
        .is_some_and(|s| !s.is_empty());
    if let Some(new_pw) = body.password.as_deref().filter(|s| !s.is_empty()) {
        let new_hash = hash_password_argon2(new_pw)?;
        state.db.update_user_password(&id, &new_hash)?;
        state.db.delete_user_sessions(&id, None)?;
    }
    let needs_session_revoke = matches!(updated.role.as_str(), "pending" | "disabled")
        || matches!(updated.status.as_str(), "pending" | "disabled" | "rejected");
    if needs_session_revoke {
        state.db.delete_user_sessions(&id, None)?;
    }
    if password_changed
        || updated.role != prev_role
        || (updated.status != prev_status && updated.status != "active")
        || needs_session_revoke
    {
        state.auth.clear_user_session_tracking(&id);
        state.dsh_pool.stop_user_workers(&id).await;
    }
    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "admin.user.update",
        &id,
        &json!({ "role": updated.role, "status": updated.status }),
        &p.peer_ip.to_string(),
    );
    Ok(json_no_store(
        StatusCode::OK,
        json!({ "user": PublicUser::from(&updated) }),
    ))
}

#[derive(Deserialize, Default)]
struct ApproveUserReq {
    role: Option<String>,
}

async fn admin_approve_user_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> AppResult<Response> {
    let parsed: ApproveUserReq = if body.is_empty() {
        ApproveUserReq::default()
    } else {
        serde_json::from_slice(&body)
            .map_err(|e| AppError::BadRequest(format!("请求体 JSON 无效: {e}")))?
    };
    let role = parsed
        .role
        .filter(|r| r == "admin" || r == "user")
        .unwrap_or_else(|| "user".to_string());
    admin_update_user_handler(
        State(state),
        PeerIp(peer_ip),
        headers,
        AxumPath(id),
        Json(AdminUpdateUserReq {
            display_name: None,
            role: Some(role),
            status: Some("active".to_string()),
            password: None,
        }),
    )
    .await
}

async fn admin_reject_user_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    admin_update_user_handler(
        State(state),
        PeerIp(peer_ip),
        headers,
        AxumPath(id),
        Json(AdminUpdateUserReq {
            display_name: None,
            role: Some("disabled".to_string()),
            status: Some("rejected".to_string()),
            password: None,
        }),
    )
    .await
}

#[derive(Deserialize)]
struct ResetPasswordReq {
    password: String,
}

async fn admin_reset_user_password_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(body): Json<ResetPasswordReq>,
) -> AppResult<Response> {
    if body.password.is_empty() {
        return Err(AppError::BadRequest("新密码不能为空".to_string()));
    }
    admin_update_user_handler(
        State(state),
        PeerIp(peer_ip),
        headers,
        AxumPath(id),
        Json(AdminUpdateUserReq {
            display_name: None,
            role: None,
            status: None,
            password: Some(body.password),
        }),
    )
    .await
}

async fn admin_delete_user_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    if p.user_id == id {
        return Err(AppError::BadRequest("不能删除当前登录的管理员账号".to_string()));
    }
    let deleted = state.db.delete_user(&id)?;
    if !deleted {
        return Err(AppError::NotFound("用户不存在".to_string()));
    }
    state.auth.clear_user_session_tracking(&id);
    state.dsh_pool.stop_user_workers(&id).await;
    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "admin.user.delete",
        &id,
        &json!({}),
        &p.peer_ip.to_string(),
    );
    Ok(json_no_store(StatusCode::OK, json!({ "ok": true, "id": id })))
}

#[derive(Deserialize)]
struct LimitQuery {
    limit: Option<usize>,
}

async fn admin_audit_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<LimitQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let logs = state.db.list_audit_logs(q.limit.unwrap_or(100))?;
    Ok(json_no_store(StatusCode::OK, json!({ "logs": logs })))
}

async fn admin_get_security_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let client_ip = effective_peer_ip(&state, &headers, peer_ip);
    let networks = state.db.list_ip_allowlist()?;
    let settings = state.db.get_settings(&state.cfg.root_dir)?;
    let has_admin = state.db.has_admin_user()?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "accountConfigured": has_admin,
            "username": p.username,
            "networks": networks,
            "allowRegistration": settings.allow_registration,
            "autoApproveRegistration": settings.auto_approve_registration,
            "peer": client_ip.to_string(),
        }),
    ))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SecurityUpdateReq {
    networks: Option<Vec<String>>,
    allow_registration: Option<bool>,
    auto_approve_registration: Option<bool>,
    // Legacy action support
    action: Option<String>,
    username: Option<String>,
    password: Option<String>,
}

async fn admin_update_security_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<SecurityUpdateReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let client_ip = effective_peer_ip(&state, &headers, peer_ip);

    if let Some(ref nets) = body.networks {
        state.auth.update_allowlist(nets, client_ip)?;
    }
    if body.allow_registration.is_some() || body.auto_approve_registration.is_some() {
        let mut settings = state.db.get_settings(&state.cfg.root_dir)?;
        if let Some(v) = body.allow_registration {
            settings.allow_registration = v;
        }
        if let Some(v) = body.auto_approve_registration {
            settings.auto_approve_registration = v;
        }
        state.db.save_settings(&settings)?;
    }
    if body.action.as_deref() == Some("account") {
        let uname = validate_username(body.username.as_deref().unwrap_or(""))?;
        let pw = body.password.as_deref().unwrap_or("");
        let hash = hash_password_argon2(pw)?;
        if let Some(existing) = state.db.get_user_by_username(&uname)? {
            state.db.update_user_password(&existing.id, &hash)?;
            let keep = if existing.id == p.user_id {
                p.session_hash.as_deref()
            } else {
                None
            };
            state.db.delete_user_sessions(&existing.id, keep)?;
        } else {
            let uid = state
                .db
                .create_user_raw(&uname, &uname, &hash, "argon2id", None, "admin", "active")?;
            let _ = state.db.ensure_personal_workspace(&uid, &uname);
            state.auth.clear_bootstrap_sessions();
        }
    }

    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "admin.security.update",
        "security",
        &json!({ "networksUpdated": body.networks.is_some() }),
        &client_ip.to_string(),
    );

    admin_get_security_handler(State(state), PeerIp(peer_ip), headers).await
}

// ============================================================================
// Workspaces & Members (Owner Self-Service + Admin)
// ============================================================================

async fn list_workspaces_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    if p.user_id != "local-admin" {
        let _ = state.db.ensure_personal_workspace(&p.user_id, &p.username);
    }
    let workspaces = state
        .db
        .list_workspaces_for_user(&p.user_id, p.is_admin())?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({ "workspaces": workspaces }),
    ))
}

#[derive(Deserialize)]
struct CreateWorkspaceReq {
    name: String,
    description: Option<String>,
}

async fn create_workspace_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<CreateWorkspaceReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    require_persisted_user(&p)?;
    let name = body.name.trim();
    if name.is_empty() || name.len() > 80 {
        return Err(AppError::BadRequest("工作区名称长度须为 1–80 字符".to_string()));
    }
    let desc = body.description.as_deref().unwrap_or("").trim();
    let ws = state.db.create_workspace(&p.user_id, name, desc)?;
    Ok(json_no_store(
        StatusCode::CREATED,
        json!({ "workspace": ws }),
    ))
}

#[derive(Deserialize)]
struct UpdateWorkspaceReq {
    name: Option<String>,
    description: Option<String>,
}

async fn update_workspace_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(body): Json<UpdateWorkspaceReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    let _ws = require_workspace_owner_or_admin(&state, &p, &id)?;
    let updated = state
        .db
        .update_workspace(&id, body.name.as_deref(), body.description.as_deref())?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({ "workspace": updated }),
    ))
}

async fn delete_workspace_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    let ws = require_workspace_owner_or_admin(&state, &p, &id)?;
    if ws.is_personal {
        return Err(AppError::BadRequest("个人默认工作区不可删除".to_string()));
    }
    state.db.delete_workspace(&id)?;
    state.dsh_pool.stop_workspace_workers(&id).await;
    Ok(json_no_store(StatusCode::OK, json!({ "ok": true, "id": id })))
}

async fn list_workspace_members_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    if !state
        .db
        .user_can_access_workspace(&id, &p.user_id, p.is_admin())?
    {
        return Err(AppError::forbidden("workspace_forbidden", "无权查看该工作区成员"));
    }
    let members = state.db.list_workspace_members(&id)?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({ "members": members }),
    ))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct AddMemberReq {
    user_id: Option<String>,
    username: Option<String>,
    role: Option<String>,
}

async fn add_workspace_member_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(body): Json<AddMemberReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    let _ws = require_workspace_owner_or_admin(&state, &p, &id)?;
    let target_uid = if let Some(uid) = body.user_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        uid.to_string()
    } else if let Some(uname) = body.username.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        state
            .db
            .get_user_by_username(uname)?
            .ok_or_else(|| AppError::NotFound("目标用户不存在".to_string()))?
            .id
    } else {
        return Err(AppError::BadRequest("请提供 userId 或 username".to_string()));
    };
    let role = normalize_workspace_member_role(body.role.as_deref())?;
    state.db.upsert_workspace_member(&id, &target_uid, role)?;
    let members = state.db.list_workspace_members(&id)?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({ "ok": true, "members": members }),
    ))
}

#[derive(Deserialize)]
struct UpdateMemberRoleReq {
    role: String,
}

async fn update_workspace_member_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath((id, user_id)): AxumPath<(String, String)>,
    Json(body): Json<UpdateMemberRoleReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    let ws = require_workspace_owner_or_admin(&state, &p, &id)?;
    if ws.owner_id == user_id && body.role.trim() != "owner" {
        return Err(AppError::BadRequest("不能降级工作区拥有者角色".to_string()));
    }
    let role = normalize_workspace_member_role(Some(&body.role))?;
    state.db.upsert_workspace_member(&id, &user_id, role)?;
    let members = state.db.list_workspace_members(&id)?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({ "ok": true, "members": members }),
    ))
}

async fn remove_workspace_member_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath((id, user_id)): AxumPath<(String, String)>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    let ws = require_workspace_owner_or_admin(&state, &p, &id)?;
    if ws.owner_id == user_id {
        return Err(AppError::BadRequest("不能移除工作区拥有者".to_string()));
    }
    state.db.remove_workspace_member(&id, &user_id)?;
    state
        .dsh_pool
        .stop_user_workspace_worker(&user_id, &id)
        .await;
    Ok(json_no_store(StatusCode::OK, json!({ "ok": true })))
}

// ============================================================================
// Personal API Keys, Preferences, Usage & Global Engine Key
// ============================================================================

async fn list_my_api_keys_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let keys = state.db.list_user_api_keys(&p.user_id)?;
    Ok(json_no_store(StatusCode::OK, json!({ "keys": keys })))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CreateApiKeyReq {
    name: String,
    allowed_models: Option<Vec<String>>,
    rpm_limit: Option<u32>,
}

async fn create_my_api_key_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<CreateApiKeyReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    require_persisted_user(&p)?;
    let name = body.name.trim();
    if name.is_empty() || name.len() > 80 {
        return Err(AppError::BadRequest("密钥名称长度须为 1–80 字符".to_string()));
    }
    let allowed = body.allowed_models.unwrap_or_default();
    let rpm = body.rpm_limit.unwrap_or(60).clamp(1, 6000);
    let (plaintext, prefix, hash) = state.auth.generate_personal_api_key();
    let row = state
        .db
        .create_api_key(&p.user_id, name, &prefix, &hash, &allowed, rpm)?;
    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "me.api_key.create",
        &row.id,
        &json!({ "name": name, "rpmLimit": rpm }),
        &p.peer_ip.to_string(),
    );
    Ok(json_no_store(
        StatusCode::CREATED,
        json!({
            "key": row,
            "secret": plaintext,
        }),
    ))
}

async fn delete_my_api_key_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    let revoked = state.db.revoke_api_key(&id, &p.user_id, p.is_admin())?;
    if !revoked {
        return Err(AppError::NotFound("API Key 不存在或已吊销".to_string()));
    }
    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "me.api_key.revoke",
        &id,
        &json!({}),
        &p.peer_ip.to_string(),
    );
    Ok(json_no_store(StatusCode::OK, json!({ "ok": true, "id": id })))
}

fn default_user_preferences() -> Value {
    json!({
        "theme": "dark",
        "fontPx": 14,
        "sidebarCollapsed": false,
        "samplingPresets": [],
    })
}

fn load_merged_user_preferences(db: &Db, user_id: &str) -> AppResult<Value> {
    let mut base = default_user_preferences();
    if let Some(stored) = db.get_kv(&format!("user_prefs:{user_id}"))? {
        if let (Some(base_obj), Some(stored_obj)) = (base.as_object_mut(), stored.as_object()) {
            for (k, v) in stored_obj {
                base_obj.insert(k.clone(), v.clone());
            }
        }
    }
    Ok(base)
}

fn attach_sampling_prefs_response(db: &Db, user_id: &str, mut prefs: Value) -> AppResult<Value> {
    let global = db.get_global_default_sampling()?;
    let user_ds = db.get_user_default_sampling(user_id)?;
    let effective = DefaultSamplingConfig::merge(&global, user_ds.as_ref());
    if let Some(obj) = prefs.as_object_mut() {
        obj.insert(
            "defaultSampling".to_string(),
            match user_ds {
                Some(ref ds) => serde_json::to_value(ds).unwrap_or(Value::Null),
                None => Value::Null,
            },
        );
        obj.insert(
            "globalDefaultSampling".to_string(),
            serde_json::to_value(&global).unwrap_or_else(|_| json!({})),
        );
        obj.insert(
            "effectiveSampling".to_string(),
            serde_json::to_value(&effective).unwrap_or_else(|_| json!({})),
        );
    }
    Ok(prefs)
}

async fn get_my_preferences_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let prefs = load_merged_user_preferences(&state.db, &p.user_id)?;
    let enriched = attach_sampling_prefs_response(&state.db, &p.user_id, prefs)?;
    Ok(json_no_store(StatusCode::OK, enriched))
}

async fn put_my_preferences_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    let Some(patch_obj) = body.as_object() else {
        return Err(AppError::BadRequest("用户偏好设置必须为 JSON 对象".to_string()));
    };
    let mut merged = load_merged_user_preferences(&state.db, &p.user_id)?;
    if let Some(target) = merged.as_object_mut() {
        target.remove("globalDefaultSampling");
        target.remove("effectiveSampling");
        for (k, v) in patch_obj {
            if k == "globalDefaultSampling" || k == "effectiveSampling" {
                continue;
            }
            if k == "theme" {
                if let Some(s) = v.as_str() {
                    if !matches!(s, "dark" | "light" | "system") {
                        return Err(AppError::BadRequest(
                            "theme 仅支持 dark / light / system".to_string(),
                        ));
                    }
                }
            }
            if k == "fontPx" {
                if let Some(n) = v.as_u64() {
                    target.insert(k.clone(), json!(n.clamp(11, 22)));
                    continue;
                }
            }
            if k == "defaultSampling" {
                if v.is_null() {
                    target.remove("defaultSampling");
                } else {
                    let parsed: DefaultSamplingConfig = serde_json::from_value(v.clone())
                        .map_err(|e| AppError::BadRequest(format!("defaultSampling 参数格式无效: {e}")))?;
                    let clean = parsed.stripped_for_user();
                    clean.validate()?;
                    let clean_val = serde_json::to_value(&clean)
                        .map_err(|e| AppError::Internal(format!("序列化默认采样失败: {e}")))?;
                    target.insert("defaultSampling".to_string(), clean_val);
                }
                continue;
            }
            target.insert(k.clone(), v.clone());
        }
    }
    state
        .db
        .set_kv(&format!("user_prefs:{}", p.user_id), &merged)?;
    let enriched = attach_sampling_prefs_response(&state.db, &p.user_id, merged)?;
    Ok(json_no_store(StatusCode::OK, enriched))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct UsageQuery {
    range: Option<String>,
    model: Option<String>,
    api_key_id: Option<String>,
    user_id: Option<String>,
    source: Option<String>,
    search: Option<String>,
    page: Option<usize>,
    page_size: Option<usize>,
    limit: Option<usize>,
}

async fn usage_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<UsageQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let filter_uid = if p.is_admin() {
        q.user_id
    } else {
        Some(p.user_id.clone())
    };
    let page = q.page.unwrap_or(1).max(1);
    let page_size = if let Some(ps) = q.page_size {
        ps.clamp(1, 200)
    } else if let Some(lim) = q.limit {
        lim.clamp(1, 500)
    } else {
        50
    };
    let range = q
        .range
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("7d")
        .to_string();
    let filter = UsageQueryFilter {
        range,
        model: q.model,
        api_key_id: q.api_key_id,
        user_id: filter_uid,
        source: q.source,
        search: q.search,
        page,
        page_size,
    };
    let summary = state.db.query_usage_analytics(&filter)?;
    Ok(json_no_store(StatusCode::OK, summary))
}

async fn api_access_get_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let saved = state.db.get_engine_api_key()?;
    let active = state.supervisor.active_profile();
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "configured": !saved.is_empty(),
            "running": active.is_some(),
            "port": state.cfg.engine_port,
            "model": active.map(|x| x.rt_config.served_model_name),
        }),
    ))
}

#[derive(Deserialize)]
struct SetEngineKeyReq {
    key: String,
}

async fn api_access_post_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<SetEngineKeyReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    if body.key.len() < 8
        || body.key.len() > 512
        || body.key.bytes().any(|b| b <= 0x20 || b == 0x7f)
    {
        return Err(AppError::BadRequest(
            "API Key 需要 8–512 位且不含空白".to_string(),
        ));
    }
    state.db.set_engine_api_key(&body.key)?;
    state.benchmarks.speedtest_app.sync_engine_key_file(&body.key);
    let access_path = state.cfg.root_dir.join("api-access.json");
    let _ = crate::config::atomic_write_private(
        &access_path,
        serde_json::to_vec(&json!({ "key": body.key }))
            .unwrap_or_default()
            .as_slice(),
    );
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "configured": true,
            "restartRequired": state.supervisor.active_profile().is_some(),
        }),
    ))
}

async fn api_access_reveal_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let key = state.db.get_engine_api_key()?;
    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "admin.api_access.reveal",
        "engine_api_key",
        &json!({ "configured": !key.is_empty() }),
        &p.peer_ip.to_string(),
    );
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "configured": !key.is_empty(),
            "key": key,
        }),
    ))
}

// ============================================================================
// Conversations, Messages & Attachments
// ============================================================================

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WorkspaceIdQuery {
    workspace_id: Option<String>,
}

async fn list_conversations_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<WorkspaceIdQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let ws_id = resolve_user_workspace_id(&state, &p, q.workspace_id.as_deref())?;
    let conversations = state.db.list_conversations(&ws_id)?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "workspaceId": ws_id,
            "conversations": conversations,
        }),
    ))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CreateConvReq {
    workspace_id: Option<String>,
    title: Option<String>,
    profile_id: Option<String>,
    model_name: Option<String>,
    system_prompt: Option<String>,
    sampling: Option<Value>,
}

fn validate_conversation_sampling(val: &Value) -> AppResult<()> {
    if val.is_null() {
        return Ok(());
    }
    let Some(obj) = val.as_object() else {
        return Err(AppError::BadRequest("sampling 参数必须为 JSON 对象".to_string()));
    };
    if obj.is_empty() {
        return Ok(());
    }
    let parsed: DefaultSamplingConfig = serde_json::from_value(val.clone())
        .map_err(|e| AppError::BadRequest(format!("sampling 参数格式无效: {e}")))?;
    parsed.validate()?;
    Ok(())
}

async fn create_conversation_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<CreateConvReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    require_persisted_user(&p)?;
    if let Some(ref s) = body.sampling {
        validate_conversation_sampling(s)?;
    }
    let ws_id = resolve_user_workspace_id(&state, &p, body.workspace_id.as_deref())?;
    let title = body
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("新对话");
    let active = state.supervisor.active_profile();
    let profile_id = body
        .profile_id
        .or_else(|| active.as_ref().map(|x| x.id.clone()))
        .unwrap_or_default();
    let model_name = body
        .model_name
        .or_else(|| active.as_ref().map(|x| x.rt_config.served_model_name.clone()))
        .unwrap_or_default();
    let eff_sampling = state
        .db
        .get_effective_default_sampling(&p.user_id)
        .unwrap_or_default();
    let seed_sys = body
        .system_prompt
        .as_deref()
        .unwrap_or_else(|| eff_sampling.system_prompt.as_deref().unwrap_or(""));
    let seed_sampling = body
        .sampling
        .clone()
        .unwrap_or_else(|| eff_sampling.to_sampling_value());
    let conv = state.db.create_conversation(
        &ws_id,
        &p.user_id,
        title,
        &profile_id,
        &model_name,
        seed_sys,
        &seed_sampling,
    )?;
    Ok(json_no_store(
        StatusCode::CREATED,
        json!({ "conversation": conv }),
    ))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct UpdateConvReq {
    title: Option<String>,
    system_prompt: Option<String>,
    sampling: Option<Value>,
}

async fn update_conversation_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(body): Json<UpdateConvReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    let conv = state
        .db
        .get_conversation(&id)?
        .ok_or_else(|| AppError::NotFound("对话不存在".to_string()))?;
    if !state
        .db
        .user_can_access_workspace(&conv.workspace_id, &p.user_id, p.is_admin())?
    {
        return Err(AppError::forbidden("workspace_forbidden", "无权修改该对话"));
    }
    if let Some(ref s) = body.sampling {
        validate_conversation_sampling(s)?;
    }
    let updated = state.db.update_conversation(
        &id,
        body.title.as_deref(),
        body.system_prompt.as_deref(),
        body.sampling.as_ref(),
    )?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({ "conversation": updated }),
    ))
}

async fn delete_conversation_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    let conv = state
        .db
        .get_conversation(&id)?
        .ok_or_else(|| AppError::NotFound("对话不存在".to_string()))?;
    if !state
        .db
        .user_can_access_workspace(&conv.workspace_id, &p.user_id, p.is_admin())?
    {
        return Err(AppError::forbidden("workspace_forbidden", "无权删除该对话"));
    }
    state.db.delete_conversation(&id)?;
    Ok(json_no_store(StatusCode::OK, json!({ "ok": true, "id": id })))
}

async fn list_messages_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let conv = state
        .db
        .get_conversation(&id)?
        .ok_or_else(|| AppError::NotFound("对话不存在".to_string()))?;
    if !state
        .db
        .user_can_access_workspace(&conv.workspace_id, &p.user_id, p.is_admin())?
    {
        return Err(AppError::forbidden("workspace_forbidden", "无权读取该对话消息"));
    }
    let messages = state.db.list_messages(&id)?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "conversation": conv,
            "messages": messages,
        }),
    ))
}

async fn conversation_chat_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(payload): Json<Value>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    conversation_chat_stream(
        &state.cfg,
        Arc::clone(&state.db),
        &state.attachments,
        &state.supervisor,
        &state.streaming_http,
        &p,
        &id,
        payload,
    )
    .await
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct UploadAttQuery {
    kind: Option<String>,
    workspace_id: Option<String>,
    conversation_id: Option<String>,
    filename: Option<String>,
}

async fn upload_attachment_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    Query(q): Query<UploadAttQuery>,
    req: Request,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, req.headers(), peer_ip, true)?;
    require_persisted_user(&p)?;
    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let mut kind = q.kind.clone().unwrap_or_else(|| {
        if content_type.starts_with("video/") {
            "video".to_string()
        } else {
            "image".to_string()
        }
    });
    let mut workspace_id = q.workspace_id.clone();
    let mut conversation_id = q.conversation_id.clone();
    let mut filename = q.filename.clone().unwrap_or_default();
    let data: Vec<u8>;

    if content_type.starts_with("multipart/form-data") {
        let mut mp = Multipart::from_request(req, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("解析 multipart 失败: {e}")))?;
        let mut file_bytes = Vec::new();
        while let Some(field) = mp
            .next_field()
            .await
            .map_err(|e| AppError::BadRequest(format!("读取上传字段失败: {e}")))?
        {
            let name = field.name().unwrap_or("").to_string();
            match name.as_str() {
                "file" | "attachment" => {
                    if let Some(fnm) = field.file_name() {
                        filename = fnm.to_string();
                    }
                    if let Some(ct) = field.content_type() {
                        if ct.starts_with("video/") {
                            kind = "video".to_string();
                        }
                    }
                    let b = field
                        .bytes()
                        .await
                        .map_err(|e| AppError::BadRequest(format!("读取上传文件失败: {e}")))?;
                    file_bytes = b.to_vec();
                }
                "kind" => {
                    if let Ok(t) = field.text().await {
                        if !t.trim().is_empty() {
                            kind = t.trim().to_ascii_lowercase();
                        }
                    }
                }
                "workspaceId" => {
                    if let Ok(t) = field.text().await {
                        if !t.trim().is_empty() {
                            workspace_id = Some(t.trim().to_string());
                        }
                    }
                }
                "conversationId" => {
                    if let Ok(t) = field.text().await {
                        if !t.trim().is_empty() {
                            conversation_id = Some(t.trim().to_string());
                        }
                    }
                }
                _ => {}
            }
        }
        data = file_bytes;
    } else {
        if content_type.starts_with("audio/") {
            return Err(AppError::Unprocessable("当前模型不支持音频输入".to_string()));
        }
        let bytes = axum::body::to_bytes(req.into_body(), MAX_VIDEO_BYTES + 1024)
            .await
            .map_err(|_| AppError::PayloadTooLarge("附件体积超过限制".to_string()))?;
        data = bytes.to_vec();
    }

    let row = state.attachments.save(
        &p,
        &data,
        &kind,
        &filename,
        workspace_id,
        conversation_id,
    )?;
    Ok(json_no_store(StatusCode::CREATED, json!(row)))
}

async fn get_attachment_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let (meta, data) = state.attachments.read(&p, &id)?;
    let mut resp = Response::new(Body::from(data));
    *resp.status_mut() = StatusCode::OK;
    if let Ok(ct) = HeaderValue::from_str(&meta.mime) {
        resp.headers_mut().insert(header::CONTENT_TYPE, ct);
    }
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("private, no-store"),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    Ok(resp)
}

async fn delete_attachment_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    state.attachments.delete(&p, &id)?;
    Ok(json_no_store(StatusCode::OK, json!({ "ok": true, "id": id })))
}

// ============================================================================
// RT Schema, Tuning Resolution, Profiles, Runtime, Logs & Unified SSE
// ============================================================================

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RtSchemaQuery {
    arch: Option<String>,
    gpu_count: Option<u32>,
    #[serde(alias = "vramMiB", alias = "vramMib")]
    vram_mib: Option<u64>,
}

async fn rt_schema_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<RtSchemaQuery>,
) -> AppResult<Response> {
    let _p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let (detected_count, detected_mib) = state.hw.host_gpu_summary();
    let gpu_count = q
        .gpu_count
        .unwrap_or_else(|| if detected_count > 0 { detected_count } else { 4 });
    let per_gpu_mib = q.vram_mib.or(detected_mib).or(Some(16_384));
    let mut payload = build_rt_schema_response(q.arch.as_deref(), gpu_count, per_gpu_mib);
    let drafts_by_arch = discover_matching_draft_models(&state.db, &state.cfg);
    if let Some(obj) = payload.as_object_mut() {
        obj.insert(
            "detectedDraftModelsByArch".to_string(),
            serde_json::to_value(drafts_by_arch).unwrap_or_else(|_| json!({})),
        );
    }
    Ok(json_no_store(StatusCode::OK, payload))
}

async fn runtime_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let _p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    Ok(json_no_store(
        StatusCode::OK,
        state.supervisor.runtime_snapshot(),
    ))
}

fn select_reference_profile(state: &AppState, requested_id: Option<&str>) -> Option<ProfileRecord> {
    if let Some(id) = requested_id.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(Some(p)) = state.db.get_profile(id) {
            return Some(p);
        }
    }
    if let Some(active) = state.supervisor.active_profile() {
        return Some(active);
    }
    if let Ok(settings) = state.db.get_settings(&state.cfg.root_dir) {
        if !settings.default_profile.is_empty() {
            if let Ok(Some(p)) = state.db.get_profile(&settings.default_profile) {
                return Some(p);
            }
        }
    }
    state
        .db
        .list_profiles()
        .ok()
        .and_then(|mut list| if list.is_empty() { None } else { Some(list.remove(0)) })
}

fn build_resolved_params_map(eff_obj: &Map<String, Value>) -> Option<Value> {
    let params = eff_obj.get("resolved_params").and_then(Value::as_array)?;
    let mut out = Map::new();
    for entry in params {
        let Some(key) = entry.get("key").and_then(Value::as_str) else {
            continue;
        };
        let mut norm = entry.clone();
        if let Some(m) = norm.as_object_mut() {
            if let Some(v) = m.get("cli_flag").cloned() {
                m.entry("cliFlag".to_string()).or_insert(v);
            }
            if let Some(v) = m.get("is_default").cloned() {
                m.entry("isDefault".to_string()).or_insert(v);
            }
            if let Some(v) = m.get("env_name").cloned() {
                m.entry("envName".to_string()).or_insert(v);
            }
        }
        out.insert(key.to_string(), norm);
    }
    Some(Value::Object(out))
}

/// Enrich a `/v1/runtime/config` (engine or console fallback) payload with camelCase aliases
/// (`available`, `schemaHash`, `configFingerprint`, `preset`, `servedModelName`, `arch`,
/// `tp`, `dp`, `ep`, `dcp`, `hardware`, `resolved`, `effective`, `reproducibleCliMinimal`,
/// `reproducibleCliFull`, `activeDebugOverrides`, `debugOverridesActive`, `fetchedAtMs`)
/// while preserving all raw snake_case keys verbatim (P0-5b).
fn enrich_runtime_config_aliases(payload: &mut Value, fallback_resolved: Option<&Value>) {
    let Some(obj) = payload.as_object_mut() else {
        return;
    };

    let eff_clone = obj
        .get("effective_config")
        .or_else(|| obj.get("effective"))
        .cloned()
        .unwrap_or_else(|| Value::Object(obj.clone()));

    obj.entry("available".to_string())
        .or_insert_with(|| json!(true));
    obj.entry("fetchedAtMs".to_string())
        .or_insert_with(|| json!(now_ms()));

    // Top-level snake_case -> camelCase mirrors
    for (snake, camel) in [
        ("schema_version", "schemaVersion"),
        ("schema_hash", "schemaHash"),
        ("config_fingerprint", "configFingerprint"),
        ("reproducible_cli_minimal", "reproducibleCliMinimal"),
        ("reproducible_cli_full", "reproducibleCliFull"),
        ("active_debug_overrides", "activeDebugOverrides"),
        ("hardware_topology", "hardware"),
        ("effective_config", "effective"),
    ] {
        if let Some(v) = obj.get(snake).cloned() {
            obj.entry(camel.to_string()).or_insert(v);
        } else if let Some(v) = obj.get(camel).cloned() {
            obj.entry(snake.to_string()).or_insert(v);
        }
    }

    if let Some(eff_obj) = eff_clone.as_object() {
        for (snake, camel) in [
            ("schema_hash", "schemaHash"),
            ("config_fingerprint", "configFingerprint"),
            ("served_model_name", "servedModelName"),
            ("arch", "arch"),
            ("preset", "preset"),
            ("tp", "tp"),
            ("dp", "dp"),
            ("ep", "ep"),
            ("dcp", "dcp"),
        ] {
            if let Some(v) = eff_obj.get(snake).cloned() {
                obj.entry(camel.to_string()).or_insert(v);
            }
        }
        if !obj.contains_key("resolved") {
            if let Some(map_val) = build_resolved_params_map(eff_obj) {
                obj.insert("resolved".to_string(), map_val);
            }
        }
        if !obj.contains_key("effective") {
            obj.insert("effective".to_string(), Value::Object(eff_obj.clone()));
        }
        if !obj.contains_key("effective_config") {
            obj.insert("effective_config".to_string(), Value::Object(eff_obj.clone()));
        }
    }

    if let Some(fb) = fallback_resolved {
        for (k, snake_alias) in [
            ("configFingerprint", Some("config_fingerprint")),
            ("reproducibleCliMinimal", Some("reproducible_cli_minimal")),
            ("reproducibleCliFull", Some("reproducible_cli_full")),
            ("activeDebugOverrides", Some("active_debug_overrides")),
            ("capacityEstimate", None),
            ("resolved", None),
        ] {
            if let Some(v) = fb.get(k) {
                obj.entry(k.to_string()).or_insert_with(|| v.clone());
                if let Some(sk) = snake_alias {
                    obj.entry(sk.to_string()).or_insert_with(|| v.clone());
                }
            }
        }
    }

    let debug_active = obj
        .get("activeDebugOverrides")
        .and_then(Value::as_array)
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    obj.entry("debugOverridesActive".to_string())
        .or_insert_with(|| json!(debug_active));
    obj.entry("activeDebugOverrides".to_string())
        .or_insert_with(|| json!([]));
    obj.entry("schemaVersion".to_string())
        .or_insert_with(|| json!(TUNING_SCHEMA_VERSION));
    obj.entry("schemaHash".to_string())
        .or_insert_with(|| json!(SCHEMA_HASH));
}

async fn runtime_config_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let _p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let active = state.supervisor.active_profile();
    let running = state.supervisor.phase() == "ready";

    if running {
        let key = state.db.get_engine_api_key().unwrap_or_default();
        let url = format!("{}/v1/runtime/config", state.cfg.engine_base_url());
        let mut req = state.http.get(&url).timeout(Duration::from_secs(5));
        if !key.is_empty() {
            req = req.bearer_auth(&key);
        }
        if let Ok(resp) = req.send().await {
            if resp.status().is_success() {
                if let Ok(mut payload) = resp.json::<Value>().await {
                    if let Some(obj) = payload.as_object_mut() {
                        obj.insert("source".to_string(), json!("engine"));
                        obj.insert("running".to_string(), json!(true));
                        if let Some(ref prof) = active {
                            obj.entry("profileId".to_string())
                                .or_insert_with(|| json!(prof.id));
                            obj.entry("profileName".to_string())
                                .or_insert_with(|| json!(prof.name));
                        }
                    }
                    enrich_runtime_config_aliases(&mut payload, None);
                    return Ok(json_no_store(StatusCode::OK, payload));
                }
            }
        }
    }

    // Fallback: compute canonical EffectiveRuntimeConfig in-process from active/default profile
    let hw = current_hardware_profile(&state);
    let ref_prof = select_reference_profile(&state, None);
    let rt_cfg = ref_prof
        .as_ref()
        .map(|p| p.rt_config.clone())
        .unwrap_or_else(|| {
            recommended_rt_config(
                "qwen4",
                "long",
                hw.visible_gpus as u32,
                Some(hw.per_gpu_vram_bytes / (1024 * 1024)),
            )
        });
    let resolved = resolve_profile_config(
        &rt_cfg,
        &hw,
        active.as_ref().map(|p| &p.rt_config),
        &state.cfg.rt_bin,
        state.cfg.engine_port,
    );
    let mut payload = resolved
        .get("effectiveConfig")
        .cloned()
        .unwrap_or_else(|| json!({}));
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("source".to_string(), json!("console_fallback"));
        obj.insert("running".to_string(), json!(running));
        obj.insert(
            "hardware_topology".to_string(),
            serde_json::to_value(&hw).unwrap_or(Value::Null),
        );
        if let Some(ref prof) = ref_prof {
            obj.insert("profileId".to_string(), json!(prof.id));
            obj.insert("profileName".to_string(), json!(prof.name));
        }
    }
    enrich_runtime_config_aliases(&mut payload, Some(&resolved));
    Ok(json_no_store(StatusCode::OK, payload))
}

async fn sse_stream_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let _p = require_auth_and_origin(&state, &headers, peer_ip, false)?;

    let mut initial = Vec::new();
    initial.push(SseMessage {
        event: "runtime",
        data: state.supervisor.runtime_snapshot(),
    });
    let hw_snap = state.hw.latest_cached();
    initial.push(SseMessage {
        event: "gpu_telemetry",
        data: json!({
            "available": hw_snap.available,
            "time": hw_snap.time,
            "gpus": hw_snap.gpus,
            "pcieSampling": hw_snap.pcie_sampling,
            "powerState": read_local_pstate_state(),
            "serverNowMs": now_ms(),
        }),
    });
    if let Some(tick) = state.telemetry.latest_tick() {
        initial.push(SseMessage {
            event: "metrics_tick",
            data: tick,
        });
    }

    let rx = state.sse.subscribe();
    let sup_for_lag = Arc::clone(&state.supervisor);
    let stream = futures::stream::unfold(
        (initial.into_iter(), rx, sup_for_lag),
        |(mut init, mut rx, sup)| async move {
            if let Some(msg) = init.next() {
                let ev = Event::default()
                    .event(msg.event)
                    .data(msg.data.to_string());
                return Some((Ok::<Event, Infallible>(ev), (init, rx, sup)));
            }
            loop {
                match rx.recv().await {
                    Ok(msg) => {
                        let ev = Event::default()
                            .event(msg.event)
                            .data(msg.data.to_string());
                        return Some((Ok::<Event, Infallible>(ev), (init, rx, sup)));
                    }
                    Err(RecvError::Lagged(_)) => {
                        let ev = Event::default()
                            .event("runtime")
                            .data(sup.runtime_snapshot().to_string());
                        return Some((Ok::<Event, Infallible>(ev), (init, rx, sup)));
                    }
                    Err(RecvError::Closed) => return None,
                }
            }
        },
    );

    let mut resp = Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keepalive"),
        )
        .into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp.headers_mut().insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    Ok(resp)
}

async fn list_profiles_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let profiles = state.db.list_profiles()?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({ "profiles": profiles }),
    ))
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct HardwareOverrideReq {
    gpu_count: Option<u32>,
    #[serde(alias = "vramMiB", alias = "vramMib", alias = "perGpuMib")]
    per_gpu_mib: Option<u64>,
    #[serde(alias = "perGpuVramGiB", alias = "vramGiB", alias = "vramGib")]
    per_gpu_vram_gib: Option<f64>,
    switch_full_mesh: Option<bool>,
    #[serde(alias = "hostRamGib")]
    host_ram_gib: Option<f64>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct ResolveProfileReq {
    profile_id: Option<String>,
    arch: Option<String>,
    preset: Option<String>,
    #[serde(alias = "rt_config")]
    rt_config: Option<Value>,
    hardware_override: Option<HardwareOverrideReq>,
}

async fn resolve_profile_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<ResolveProfileReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;

    let mut hw = current_hardware_profile(&state);
    if let Some(ov) = body.hardware_override {
        let gpus = ov.gpu_count.unwrap_or(hw.visible_gpus as u32).max(1);
        let per_mib = ov
            .per_gpu_mib
            .or_else(|| ov.per_gpu_vram_gib.map(|g| (g * 1024.0).round() as u64))
            .or_else(|| Some(hw.per_gpu_vram_bytes / (1024 * 1024)));
        let switch = ov.switch_full_mesh.unwrap_or(hw.switch_full_mesh);
        let ram_gib = ov.host_ram_gib.unwrap_or_else(|| hw.host_ram_gib());
        hw = hardware_profile_from_summary(gpus, per_mib, switch, Some(ram_gib));
    }

    let base_from_profile = body
        .profile_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|id| state.db.get_profile(id).ok().flatten())
        .map(|prof| prof.rt_config);

    let arch_hint = body
        .arch
        .as_deref()
        .or_else(|| {
            body.rt_config
                .as_ref()
                .and_then(|v| v.get("arch"))
                .and_then(Value::as_str)
        })
        .or_else(|| base_from_profile.as_ref().map(|r| r.arch.as_str()))
        .unwrap_or("qwen4")
        .to_string();

    let base_cfg = base_from_profile.unwrap_or_else(|| {
        recommended_rt_config(
            &arch_hint,
            "long",
            hw.visible_gpus as u32,
            Some(hw.per_gpu_vram_bytes / (1024 * 1024)),
        )
    });

    let mut rt_cfg = if let Some(patch_val) = body.rt_config {
        let mut merged = serde_json::to_value(&base_cfg)
            .map_err(|e| AppError::Internal(format!("RtConfig 序列化失败: {e}")))?;
        apply_rt_config_partial_patch(&mut merged, &patch_val);
        serde_json::from_value::<RtConfig>(merged)
            .map_err(|e| AppError::BadRequest(format!("rtConfig 参数格式无效: {e}")))?
    } else {
        base_cfg
    };

    if let Some(arch) = body.arch.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        rt_cfg.arch = arch.to_string();
    }
    if let Some(preset) = body
        .preset
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        rt_cfg.preset = Some(preset.to_string());
    }

    let active_cfg = state.supervisor.active_profile().map(|prof| prof.rt_config);
    let payload = resolve_profile_config(
        &rt_cfg,
        &hw,
        active_cfg.as_ref(),
        &state.cfg.rt_bin,
        state.cfg.engine_port,
    );
    Ok(json_no_store(StatusCode::OK, payload))
}

async fn upsert_profile_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;

    let record = parse_profile_payload(&body, Some(&p.user_id), &state)?;
    state.db.upsert_profile(&record, Some(&body))?;
    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "profile.upsert",
        &record.id,
        &json!({ "name": record.name, "arch": record.rt_config.arch }),
        &p.peer_ip.to_string(),
    );
    let profiles = state.db.list_profiles()?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({ "profile": record, "profiles": profiles }),
    ))
}

async fn validate_profile_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let record = parse_profile_payload(&body, Some(&p.user_id), &state)?;
    let hw = current_hardware_profile(&state);
    let plan = rt_config_to_launch_plan_with_hw(
        &record.rt_config,
        &hw,
        &state.cfg.rt_bin,
        state.cfg.engine_port,
        "",
    )?;
    let resolved = resolve_profile_config(
        &record.rt_config,
        &hw,
        state
            .supervisor
            .active_profile()
            .as_ref()
            .map(|x| &x.rt_config),
        &state.cfg.rt_bin,
        state.cfg.engine_port,
    );
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "profile": record,
            "displayCommand": plan.display_command,
            "configFingerprint": plan.config_fingerprint,
            "errors": resolved.get("validationErrors").cloned().unwrap_or_else(|| json!([])),
            "warnings": resolved.get("validationWarnings").cloned().unwrap_or_else(|| json!([])),
        }),
    ))
}

#[derive(Deserialize, Default)]
struct SetDefaultProfileReq {
    scope: Option<String>,
}

async fn set_default_profile_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    validate_profile_id(&id)?;
    if state.db.get_profile(&id)?.is_none() {
        return Err(AppError::NotFound("配置不存在".to_string()));
    }
    let parsed: SetDefaultProfileReq = if body.is_empty() {
        SetDefaultProfileReq::default()
    } else {
        serde_json::from_slice(&body)
            .map_err(|e| AppError::BadRequest(format!("请求体 JSON 无效: {e}")))?
    };
    let scope = parsed
        .scope
        .unwrap_or_else(|| "engine".to_string())
        .trim()
        .to_ascii_lowercase();
    if !matches!(scope.as_str(), "engine" | "chat" | "both") {
        return Err(AppError::BadRequest(
            "scope 仅支持 engine / chat / both".to_string(),
        ));
    }
    let mut cur = state.db.get_settings(&state.cfg.root_dir)?;
    if scope == "engine" || scope == "both" {
        cur.default_profile = id.clone();
    }
    if scope == "chat" || scope == "both" {
        cur.default_chat_profile = id.clone();
    }
    state.db.save_settings(&cur)?;
    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "profile.set_default",
        &id,
        &json!({ "scope": scope }),
        &p.peer_ip.to_string(),
    );
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "defaultProfile": cur.default_profile,
            "defaultChatProfile": cur.default_chat_profile,
        }),
    ))
}

async fn import_profiles_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;

    let overwrite = body
        .get("overwrite")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let items: Vec<Value> = if let Some(arr) = body.get("profiles").and_then(Value::as_array) {
        arr.clone()
    } else if let Some(single) = body.get("profile") {
        vec![single.clone()]
    } else if let Some(arr) = body.as_array() {
        arr.clone()
    } else {
        vec![body.clone()]
    };
    if items.is_empty() {
        return Err(AppError::BadRequest("导入配置列表不能为空".to_string()));
    }
    if items.len() > 64 {
        return Err(AppError::BadRequest("单次最多导入 64 个运行配置".to_string()));
    }

    let mut imported = 0usize;
    for item in &items {
        let record = parse_profile_payload(item, Some(&p.user_id), &state)?;
        if !overwrite && state.db.get_profile(&record.id)?.is_some() {
            continue;
        }
        state.db.upsert_profile(&record, Some(item))?;
        imported += 1;
    }

    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "profile.import",
        "profiles",
        &json!({ "imported": imported, "overwrite": overwrite }),
        &p.peer_ip.to_string(),
    );
    let profiles = state.db.list_profiles()?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "imported": imported,
            "profiles": profiles,
        }),
    ))
}

async fn export_profile_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    validate_profile_id(&id)?;
    let prof = state
        .db
        .get_profile(&id)?
        .ok_or_else(|| AppError::NotFound("配置不存在".to_string()))?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "schemaVersion": TUNING_SCHEMA_VERSION,
            "schemaHash": SCHEMA_HASH,
            "exportedAt": now_ms(),
            "version": state.cfg.version,
            "profiles": [prof],
        }),
    ))
}

async fn export_all_profiles_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let profiles = state.db.list_profiles()?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "schemaVersion": TUNING_SCHEMA_VERSION,
            "schemaHash": SCHEMA_HASH,
            "exportedAt": now_ms(),
            "version": state.cfg.version,
            "profiles": profiles,
        }),
    ))
}

fn parse_profile_payload(
    body: &Value,
    owner_id: Option<&str>,
    state: &AppState,
) -> AppResult<ProfileRecord> {
    let id = body
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    validate_profile_id(&id)?;

    let (gpu_count, _) = state.hw.host_gpu_summary();
    let host_gpus = if gpu_count > 0 { Some(gpu_count) } else { None };

    if let Some(rt_val) = body.get("rtConfig").or_else(|| body.get("rt_config")) {
        let rt_raw: RtConfig = serde_json::from_value(rt_val.clone())
            .map_err(|e| AppError::BadRequest(format!("rtConfig 格式无效: {e}")))?;
        let clean_rt = normalize_and_validate_rt_config(&rt_raw, host_gpus)?;
        let name = body
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&id)
            .to_string();
        let existing = state.db.get_profile(&id)?;
        return Ok(ProfileRecord {
            id,
            name,
            is_builtin: existing.as_ref().map(|e| e.is_builtin).unwrap_or(false),
            is_personal: body
                .get("isPersonal")
                .or_else(|| body.get("personal"))
                .and_then(Value::as_bool)
                .unwrap_or_else(|| existing.as_ref().map(|e| e.is_personal).unwrap_or(true)),
            owner_id: owner_id.map(str::to_string),
            model_family: arch_to_model_family(&clean_rt.arch).to_string(),
            format: clean_rt.quant.clone(),
            engine_runtime: "sm75-rt".to_string(),
            rt_config: clean_rt,
            updated_at: now_ms(),
        });
    }

    let mut rec = parse_legacy_profile(body)?;
    rec.rt_config = normalize_and_validate_rt_config(&rec.rt_config, host_gpus)?;
    Ok(rec)
}

async fn delete_profile_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    validate_profile_id(&id)?;
    if state
        .supervisor
        .active_profile()
        .as_ref()
        .map(|x| x.id == id)
        .unwrap_or(false)
    {
        return Err(AppError::Conflict("请先停止正在运行的配置再删除".to_string()));
    }
    let deleted = state.db.delete_profile(&id)?;
    if !deleted {
        return Err(AppError::NotFound("配置不存在".to_string()));
    }
    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "profile.delete",
        &id,
        &json!({}),
        &p.peer_ip.to_string(),
    );
    Ok(json_no_store(StatusCode::OK, json!({ "ok": true, "deleted": id })))
}

#[derive(Deserialize, Default)]
struct ApplyProfileQuery {
    #[serde(rename = "async")]
    is_async: Option<String>,
    sync: Option<String>,
}

async fn apply_profile_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<ApplyProfileQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    validate_profile_id(&id)?;
    if state.benchlocal.is_busy() {
        return Err(AppError::Conflict("请先停止正在运行的 BenchLocal 评测".to_string()));
    }
    if state.benchmarks.speedtest.is_busy() {
        return Err(AppError::Conflict("请先停止正在运行的吞吐压测".to_string()));
    }
    state.dsh_pool.assert_all_idle().await?;

    let profile = state
        .db
        .get_profile(&id)?
        .ok_or_else(|| AppError::NotFound("运行配置不存在".to_string()))?;

    let want_sync = matches!(
        q.sync.as_deref().map(str::trim),
        Some("1") | Some("true") | Some("yes")
    ) || matches!(
        q.is_async.as_deref().map(str::trim),
        Some("0") | Some("false") | Some("no")
    );

    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "profile.apply",
        &id,
        &json!({ "async": !want_sync }),
        &p.peer_ip.to_string(),
    );

    if want_sync {
        let result = state.supervisor.apply_profile(profile).await?;
        spawn_pack_cache_post_lifecycle_gc(Arc::clone(&state), true);
        let state_bg = Arc::clone(&state);
        tokio::spawn(async move {
            let info = dsh_model_info_from_state(&state_bg);
            let engine_key = state_bg.db.get_engine_api_key().unwrap_or_default();
            state_bg
                .dsh_pool
                .broadcast_model_update(&info, &engine_key)
                .await;
        });
        return Ok(json_no_store(StatusCode::OK, result));
    }

    state.supervisor.preflight_apply(&profile).await?;
    let state_bg = Arc::clone(&state);
    let profile_id = id.clone();
    tokio::spawn(async move {
        match state_bg.supervisor.apply_profile(profile).await {
            Ok(_) => {
                spawn_pack_cache_post_lifecycle_gc(Arc::clone(&state_bg), true);
                let info = dsh_model_info_from_state(&state_bg);
                let engine_key = state_bg.db.get_engine_api_key().unwrap_or_default();
                state_bg
                    .dsh_pool
                    .broadcast_model_update(&info, &engine_key)
                    .await;
            }
            Err(err) => {
                tracing::warn!(profile_id = %profile_id, error = %err, "async profile apply failed");
            }
        }
    });

    Ok(json_no_store(
        StatusCode::ACCEPTED,
        json!({
            "ok": true,
            "accepted": true,
            "profileId": id,
        }),
    ))
}

async fn stop_profile_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    validate_profile_id(&id)?;
    if state.benchlocal.is_busy() {
        return Err(AppError::Conflict("请先停止正在运行的 BenchLocal 评测".to_string()));
    }
    if state.benchmarks.speedtest.is_busy() {
        return Err(AppError::Conflict("请先停止正在运行的吞吐压测".to_string()));
    }
    state.supervisor.stop_current().await?;
    spawn_pack_cache_post_lifecycle_gc(Arc::clone(&state), false);
    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "profile.stop",
        &id,
        &json!({}),
        &p.peer_ip.to_string(),
    );
    Ok(json_no_store(StatusCode::OK, json!({ "ok": true })))
}

async fn profile_status_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    validate_profile_id(&id)?;
    Ok(json_no_store(
        StatusCode::OK,
        state.supervisor.profile_status(&id),
    ))
}

async fn profile_preview_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    validate_profile_id(&id)?;
    let prof = state
        .db
        .get_profile(&id)?
        .ok_or_else(|| AppError::NotFound("配置不存在".to_string()))?;
    let hw = current_hardware_profile(&state);
    let plan = rt_config_to_launch_plan_with_hw(
        &prof.rt_config,
        &hw,
        &state.cfg.rt_bin,
        state.cfg.engine_port,
        "",
    )?;
    let resolved = resolve_profile_config(
        &prof.rt_config,
        &hw,
        state
            .supervisor
            .active_profile()
            .as_ref()
            .map(|x| &x.rt_config),
        &state.cfg.rt_bin,
        state.cfg.engine_port,
    );
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "bin": plan.bin,
            "args": plan.args,
            "displayCommand": plan.display_command,
            "configFingerprint": plan.config_fingerprint,
            "configJson": resolved.get("configJson").cloned().unwrap_or(Value::Null),
            "reproducibleCliMinimal": resolved.get("reproducibleCliMinimal").cloned().unwrap_or(Value::Null),
            "reproducibleCliFull": resolved.get("reproducibleCliFull").cloned().unwrap_or(Value::Null),
            "engineRuntime": "sm75-rt",
        }),
    ))
}

#[derive(Deserialize)]
struct LogsQuery {
    profile: Option<String>,
    offset: Option<u64>,
}

async fn logs_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<LogsQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let data = state
        .supervisor
        .read_logs(q.profile.as_deref(), q.offset.unwrap_or(0))?;
    Ok(json_no_store(StatusCode::OK, data))
}

async fn profile_logs_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<LogsQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let data = state
        .supervisor
        .read_logs(Some(&id), q.offset.unwrap_or(0))?;
    Ok(json_no_store(StatusCode::OK, data))
}

async fn profile_history_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    validate_profile_id(&id)?;
    let points = state.telemetry.history(&id);
    Ok(json_no_store(StatusCode::OK, json!({ "points": points })))
}

// ============================================================================
// Models & Jobs
// ============================================================================

async fn list_models_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let models = scan_local_models(&state.db, &state.cfg)?;
    Ok(json_no_store(StatusCode::OK, json!({ "models": models })))
}

fn resolve_model_source(state: &AppState, explicit_provider: Option<&str>) -> String {
    if let Some(s) = explicit_provider.map(str::trim).filter(|s| !s.is_empty()) {
        return s.to_string();
    }
    if let Ok(settings) = state.db.get_settings(&state.cfg.root_dir) {
        let src = settings.source.trim();
        if !src.is_empty() {
            return src.to_string();
        }
    }
    DEFAULT_MODEL_SOURCE.to_string()
}

#[derive(Deserialize)]
struct ModelPostReq {
    action: Option<String>,
    path: Option<String>,
    name: Option<String>,
    repo: Option<String>,
    provider: Option<String>,
}

async fn create_or_download_model_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<ModelPostReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let action = body.action.as_deref().unwrap_or_else(|| {
        if body.repo.is_some() {
            "download"
        } else {
            "register"
        }
    });
    match action {
        "download" => {
            let repo = body.repo.as_deref().unwrap_or("");
            let provider = resolve_model_source(&state, body.provider.as_deref());
            let job = spawn_model_download_job_with_registry(
                Arc::clone(&state.db),
                Arc::clone(&state.sse),
                &state.cfg,
                repo,
                &provider,
                Some(Arc::clone(&state.download_jobs)),
            )?;
            Ok(json_no_store(StatusCode::ACCEPTED, job))
        }
        "register" => {
            let dir = body.path.as_deref().unwrap_or("");
            let model = register_local_model(&state.db, dir, body.name.as_deref())?;
            Ok(json_no_store(
                StatusCode::CREATED,
                json!({ "model": model }),
            ))
        }
        _ => Err(AppError::BadRequest("未知模型操作".to_string())),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SearchModelQuery {
    provider: Option<String>,
    q: Option<String>,
    page: Option<usize>,
    #[serde(alias = "pageSize", alias = "page_size")]
    limit: Option<usize>,
}

async fn search_models_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<SearchModelQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let provider = resolve_model_source(&state, q.provider.as_deref());
    let result = search_remote_models_paged(
        &state.http,
        &provider,
        q.q.as_deref().unwrap_or(""),
        q.page.unwrap_or(1),
        q.limit.unwrap_or(DEFAULT_SEARCH_PAGE_SIZE),
    )
    .await?;
    Ok(json_no_store(StatusCode::OK, result))
}

#[derive(Deserialize)]
struct DownloadModelReq {
    repo: String,
    provider: Option<String>,
}

async fn download_model_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<DownloadModelReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let provider = resolve_model_source(&state, body.provider.as_deref());
    let job = spawn_model_download_job_with_registry(
        Arc::clone(&state.db),
        Arc::clone(&state.sse),
        &state.cfg,
        &body.repo,
        &provider,
        Some(Arc::clone(&state.download_jobs)),
    )?;
    Ok(json_no_store(StatusCode::ACCEPTED, job))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DeleteModelQuery {
    delete_files: Option<bool>,
    confirmed_path: Option<String>,
}

async fn delete_model_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<DeleteModelQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let mut active_paths = Vec::new();
    for prof_opt in [
        state.supervisor.active_profile(),
        state.supervisor.effective_profile(),
    ] {
        if let Some(prof) = prof_opt {
            if !prof.rt_config.model_path.trim().is_empty()
                && !active_paths.contains(&prof.rt_config.model_path)
            {
                active_paths.push(prof.rt_config.model_path);
            }
            if !prof.rt_config.draft_model.trim().is_empty()
                && !active_paths.contains(&prof.rt_config.draft_model)
            {
                active_paths.push(prof.rt_config.draft_model);
            }
        }
    }
    let res = delete_local_model(
        &state.db,
        &state.cfg,
        &id,
        q.delete_files.unwrap_or(false),
        &active_paths,
        q.confirmed_path.as_deref(),
    )?;
    Ok(json_no_store(StatusCode::OK, res))
}

async fn list_jobs_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let jobs = state.db.list_jobs(100)?;
    Ok(json_no_store(StatusCode::OK, json!({ "jobs": jobs })))
}

async fn cancel_job_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;

    if state.benchlocal.active_id().as_deref() == Some(id.as_str()) {
        let row = state.benchlocal.cancel_run(&id).await?;
        return Ok(json_no_store(
            StatusCode::OK,
            json!({ "ok": true, "id": id, "kind": "benchlocal", "job": row }),
        ));
    }
    if state
        .benchmarks
        .speedtest
        .active_run()
        .as_ref()
        .map(|r| r.id.as_str())
        == Some(id.as_str())
    {
        let res = state.benchmarks.speedtest.cancel(Some(&id))?;
        return Ok(json_no_store(
            StatusCode::OK,
            json!({ "ok": true, "id": id, "kind": "speedtest", "result": res }),
        ));
    }

    if let Some(job) = state.db.get_job(&id)? {
        let is_running = matches!(job.state.as_str(), "running" | "pending" | "queued");
        if is_running {
            let next_log = format!("{}\n[cancelled by {}]", job.log_text, p.username);
            let cancelled_at = now_ms();
            state
                .db
                .update_job(&id, "cancelled", &next_log, Some(-1), Some(cancelled_at))?;
            state.download_jobs.cancel(&id);
            state.sse.emit_job_update(json!({
                "id": id,
                "kind": job.kind,
                "state": "cancelled",
                "updatedAt": cancelled_at,
            }));
        } else {
            state.download_jobs.cancel(&id);
        }
        return Ok(json_no_store(
            StatusCode::OK,
            json!({
                "ok": true,
                "id": id,
                "kind": job.kind,
                "alreadyFinished": !is_running,
            }),
        ));
    }

    Err(AppError::NotFound("未找到对应的后台任务".to_string()))
}

// ============================================================================
// Monitor, Live Summary, Hardware, Power & Diagnostics
// ============================================================================

#[derive(Deserialize, Default)]
struct MonitorSnapshotQuery {
    window: Option<String>,
    profile: Option<String>,
}

fn parse_monitor_window(raw: Option<&str>) -> Option<u64> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(300);
    };
    if s.eq_ignore_ascii_case("all") || s == "0" {
        return None;
    }
    s.parse::<u64>().ok().filter(|&v| v > 0).or(Some(300))
}

fn build_runtime_config_info_fallback(
    prof: &ProfileRecord,
    hw: &HardwareTopologyProfile,
    engine_port: u16,
    supervisor_fingerprint: Option<&str>,
) -> Value {
    let eff_opt = rt_config_to_effective(&prof.rt_config, hw, engine_port).ok();
    let config_fingerprint = supervisor_fingerprint
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| eff_opt.as_ref().map(|e| e.config_fingerprint.clone()))
        .unwrap_or_default();
    let preset = eff_opt
        .as_ref()
        .and_then(|e| e.preset.as_deref())
        .or(prof.rt_config.preset.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            if prof.id.ends_with("-multi") {
                "multi".to_string()
            } else if prof.id.ends_with("-long") {
                "long".to_string()
            } else {
                "auto".to_string()
            }
        });
    let prefill_ar_route = eff_opt
        .as_ref()
        .map(|e| e.prefill_ar_route.as_str().to_string())
        .unwrap_or_else(|| prof.rt_config.prefill_ar_route.clone());
    let p2p_dma_mode = eff_opt
        .as_ref()
        .map(|e| e.p2p_dma_mode.as_str().to_string())
        .unwrap_or_else(|| prof.rt_config.p2p_dma_mode.clone());
    let schema_hash = eff_opt
        .as_ref()
        .map(|e| e.schema_hash.clone())
        .unwrap_or_else(|| SCHEMA_HASH.to_string());
    let prefill_chunk = eff_opt
        .as_ref()
        .map(|e| e.prefill_chunk_tokens.to_string())
        .unwrap_or_else(|| prof.rt_config.prefill_chunk_mode.clone());
    let prefill_ws_mb = eff_opt
        .as_ref()
        .map(|e| e.prefill_ws_mb.to_string())
        .unwrap_or_else(|| prof.rt_config.prefill_ws_mb.clone());
    let debug_overrides = eff_opt
        .as_ref()
        .map(|e| !e.active_debug_overrides.is_empty())
        .unwrap_or(false);

    json!({
        "schemaHash": schema_hash,
        "configFingerprint": config_fingerprint,
        "config_fingerprint": config_fingerprint,
        "preset": preset,
        "arch": prof.rt_config.arch,
        "quant": prof.rt_config.quant,
        "tp": prof.rt_config.tp.to_string(),
        "dp": prof.rt_config.dp.to_string(),
        "ep": prof.rt_config.ep.to_string(),
        "dcp": prof.rt_config.dcp.to_string(),
        "kvCacheDtype": prof.rt_config.kv_cache_dtype,
        "kv_cache_dtype": prof.rt_config.kv_cache_dtype,
        "prefillArRoute": prefill_ar_route,
        "prefill_ar_route": prefill_ar_route,
        "p2pDmaMode": p2p_dma_mode,
        "p2p_dma_mode": p2p_dma_mode,
        "prefillChunk": prefill_chunk,
        "prefillWsMb": prefill_ws_mb,
        "spec_method": prof.rt_config.spec_method,
        "spec_adaptive": prof.rt_config.spec_adaptive.to_string(),
        "max_model_len": prof.rt_config.max_model_len.to_string(),
        "debugOverrides": debug_overrides,
    })
}

async fn monitor_snapshot_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<MonitorSnapshotQuery>,
) -> AppResult<Response> {
    let _p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let window_secs = parse_monitor_window(q.window.as_deref());
    let active_prof = state.supervisor.active_profile();
    let target_profile = q
        .profile
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| active_prof.as_ref().map(|p| p.id.as_str()));

    let snap = state
        .telemetry
        .compute_window_snapshot(target_profile, window_secs);
    let hw_snap = state.hw.latest_cached();
    let (host_ram_gib, host_ram_free_gib) = read_host_ram_gib();
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut payload = serde_json::to_value(&snap).unwrap_or_else(|_| json!({}));
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("ok".to_string(), json!(true));
        obj.insert("scheme".to_string(), json!("A"));
        obj.insert(
            "window".to_string(),
            window_secs.map(|v| json!(v)).unwrap_or_else(|| json!("all")),
        );
        obj.insert(
            "hardware".to_string(),
            json!({
                "available": hw_snap.available,
                "time": hw_snap.time,
                "gpus": hw_snap.gpus,
                "pcieSampling": hw_snap.pcie_sampling,
                "hostRamGiB": (host_ram_gib * 10.0).round() / 10.0,
                "hostRamFreeGiB": host_ram_free_gib.map(|v| (v * 10.0).round() / 10.0),
                "cpuCores": cpu_cores,
                "powerState": read_local_pstate_state(),
            }),
        );
        if let Some(ref prof) = active_prof {
            let hw = current_hardware_profile(&state);
            let sup_snap = state.supervisor.runtime_snapshot();
            let sup_fp = sup_snap.get("configFingerprint").and_then(Value::as_str);
            let fallback_rc =
                build_runtime_config_info_fallback(prof, &hw, state.cfg.engine_port, sup_fp);
            let cfg_empty = obj
                .get("runtimeConfigInfo")
                .and_then(Value::as_object)
                .map(|m| m.is_empty())
                .unwrap_or(true);
            if cfg_empty {
                obj.insert("runtimeConfigInfo".to_string(), fallback_rc);
            } else if let (Some(rc), Some(fb_map)) = (
                obj.get_mut("runtimeConfigInfo").and_then(Value::as_object_mut),
                fallback_rc.as_object(),
            ) {
                for (camel, aliases) in [
                    ("configFingerprint", &["config_fingerprint"][..]),
                    ("preset", &["preset"][..]),
                    ("prefillArRoute", &["prefill_ar_route"][..]),
                    ("p2pDmaMode", &["p2p_dma_mode"][..]),
                    ("schemaHash", &["schema_hash"][..]),
                    ("prefillChunk", &["prefill_chunk", "prefill_chunk_tokens"][..]),
                    ("prefillWsMb", &["prefill_ws_mb"][..]),
                    ("debugOverrides", &["debug_overrides"][..]),
                ] {
                    if !rc.contains_key(camel) {
                        if let Some(v) = aliases.iter().find_map(|k| rc.get(*k)).cloned() {
                            rc.insert(camel.to_string(), v);
                        } else if let Some(v) = fb_map.get(camel).cloned() {
                            rc.insert(camel.to_string(), v);
                        }
                    }
                }
            }
        }
    }
    Ok(json_no_store(StatusCode::OK, payload))
}

async fn live_summary_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let _p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let active_prof = state.supervisor.active_profile();
    let summary = state
        .telemetry
        .live_summary_for(active_prof.as_ref().map(|p| p.id.as_str()), now_ms());
    let hw_snap = state.hw.latest_cached();
    let power_state = read_local_pstate_state();

    let gpu_count = hw_snap.gpus.len();
    let max_temp_c = hw_snap
        .gpus
        .iter()
        .filter_map(|g| g.temp)
        .fold(None::<f64>, |acc, v| Some(acc.map_or(v, |a| a.max(v))));
    let total_power_w = if hw_snap.gpus.iter().any(|g| g.power.is_some()) {
        Some(
            (hw_snap.gpus.iter().filter_map(|g| g.power).sum::<f64>() * 10.0).round() / 10.0,
        )
    } else {
        None
    };
    let vram_used_mib = if hw_snap.gpus.iter().any(|g| g.used_mib.is_some()) {
        Some(hw_snap.gpus.iter().filter_map(|g| g.used_mib).sum::<f64>().round())
    } else {
        None
    };
    let vram_total_mib = if hw_snap.gpus.iter().any(|g| g.total_mib.is_some()) {
        Some(hw_snap.gpus.iter().filter_map(|g| g.total_mib).sum::<f64>().round())
    } else {
        None
    };
    let all_p8 = !hw_snap.gpus.is_empty()
        && hw_snap
            .gpus
            .iter()
            .all(|g| g.pstate.as_deref() == Some("P8"));
    let pstate_label = if all_p8 {
        "P8".to_string()
    } else if let Some(first) = hw_snap.gpus.first().and_then(|g| g.pstate.as_deref()) {
        first.to_string()
    } else {
        "--".to_string()
    };
    let pstate_idle_secs_left = power_state.as_ref().and_then(|ps| {
        ps.get("idleRemaining")
            .or_else(|| ps.get("idle_remaining"))
            .or_else(|| ps.get("idleSecsLeft"))
            .or_else(|| ps.get("idle_secs_left"))
            .or_else(|| ps.get("remainingSecs"))
            .and_then(Value::as_f64)
    });

    let mut payload = serde_json::to_value(&summary).unwrap_or_else(|_| json!({}));
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("phase".to_string(), json!(state.supervisor.phase()));
        obj.insert(
            "activeProfileId".to_string(),
            json!(active_prof.as_ref().map(|p| p.id.as_str())),
        );
        obj.insert(
            "activeModelName".to_string(),
            json!(active_prof.as_ref().map(|p| p.rt_config.served_model_name.as_str())),
        );
        obj.insert("gpuCount".to_string(), json!(gpu_count));
        obj.insert("maxTempC".to_string(), json!(max_temp_c));
        obj.insert("totalPowerW".to_string(), json!(total_power_w));
        obj.insert("vramUsedMiB".to_string(), json!(vram_used_mib));
        obj.insert("vramTotalMiB".to_string(), json!(vram_total_mib));
        obj.insert("allP8".to_string(), json!(all_p8));
        obj.insert("pstateLabel".to_string(), json!(pstate_label));
        obj.insert("pstateIdleSecsLeft".to_string(), json!(pstate_idle_secs_left));
        obj.insert("powerState".to_string(), json!(power_state));
    }
    Ok(json_no_store(StatusCode::OK, payload))
}

#[derive(Deserialize)]
struct HardwareQuery {
    p2p: Option<String>,
    fresh: Option<String>,
}

async fn hardware_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<HardwareQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let p2p = q.p2p.as_deref() == Some("1") || q.p2p.as_deref() == Some("true");
    let fresh = q.fresh.as_deref() == Some("1") || q.fresh.as_deref() == Some("true");
    let snap = state.hw.sample(p2p, fresh).await;
    let (host_ram_gib, host_ram_free_gib) = read_host_ram_gib();
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let mut payload = serde_json::to_value(&snap).unwrap_or_else(|_| json!({}));
    if let Some(obj) = payload.as_object_mut() {
        obj.insert(
            "hostRamGiB".to_string(),
            json!((host_ram_gib * 10.0).round() / 10.0),
        );
        obj.insert(
            "hostRamFreeGiB".to_string(),
            json!(host_ram_free_gib.map(|v| (v * 10.0).round() / 10.0)),
        );
        obj.insert("cpuCores".to_string(), json!(cpu_cores));
        obj.insert("powerState".to_string(), json!(read_local_pstate_state()));
        obj.insert("serverNowMs".to_string(), json!(now_ms()));
        if let Some(ref pm) = snap.p2p_matrix {
            obj.insert("switchFullMesh".to_string(), json!(pm.switch_full_mesh));
            if let Some(pm_obj) = obj.get_mut("p2pMatrix").and_then(Value::as_object_mut) {
                let labels: Vec<String> = pm.gpus.iter().map(|i| format!("GPU{i}")).collect();
                pm_obj.insert("available".to_string(), json!(!pm.gpus.is_empty()));
                pm_obj.insert("labels".to_string(), json!(labels));
                pm_obj.insert("matrix".to_string(), json!(pm.read_matrix));
            }
        }
    }
    Ok(json_no_store(StatusCode::OK, payload))
}

async fn power_get_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let active_power_mode = state
        .supervisor
        .active_profile()
        .map(|prof| prof.rt_config.power_mode);
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "state": read_local_pstate_state(),
            "nvapi": find_nvapi_lib().is_some(),
            "powerMode": active_power_mode.unwrap_or_else(|| "pstate".to_string()),
        }),
    ))
}

async fn power_p8_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;

    if let Some(active) = state.supervisor.active_profile() {
        if active.rt_config.power_mode != "pstate" {
            return Err(AppError::Conflict(
                "当前运行配置已关闭 P-State 电源管理（power_mode=off），未触发 P8 降频"
                    .to_string(),
            ));
        }
    }
    if let Some(ps) = read_local_pstate_state() {
        let disabled = ps.get("enabled").and_then(Value::as_bool) == Some(false)
            || ps.get("mode").and_then(Value::as_str) == Some("off");
        if disabled {
            return Err(AppError::Conflict(
                "宿主 P-State 监督器当前处于关闭状态（mode=off）".to_string(),
            ));
        }
    }
    trigger_pstate_p8()?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "triggered": true,
            "state": read_local_pstate_state(),
        }),
    ))
}

#[derive(Deserialize, Default)]
struct DoctorQuery {
    preflight: Option<String>,
}

async fn diagnostics_doctor_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<DoctorQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let mut args = vec!["doctor".to_string(), "--json".to_string()];
    if matches!(
        q.preflight.as_deref().map(str::trim),
        Some("1") | Some("true") | Some("yes")
    ) {
        args.push("--preflight".to_string());
    }
    let running = state.supervisor.active_profile().is_some();
    if running {
        args.push("--skip-p2p".to_string());
    }
    let res = run_rt_diagnostic(&state.cfg.rt_bin, "doctor", &args).await;
    Ok(json_no_store(StatusCode::OK, res))
}

#[derive(Deserialize, Default)]
struct PlanQuery {
    profile: Option<String>,
}

async fn diagnostics_plan_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<PlanQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;

    let hw = current_hardware_profile(&state);
    let ref_prof = select_reference_profile(&state, q.profile.as_deref());
    let rt_cfg = ref_prof
        .as_ref()
        .map(|prof| prof.rt_config.clone())
        .unwrap_or_else(|| {
            recommended_rt_config(
                "qwen4",
                "long",
                hw.visible_gpus as u32,
                Some(hw.per_gpu_vram_bytes / (1024 * 1024)),
            )
        });

    let mut args: Vec<String> = Vec::new();
    if !rt_cfg.model_path.trim().is_empty() {
        args.push("--model".to_string());
        args.push(rt_cfg.model_path.clone());
    }
    args.push("--tp".to_string());
    args.push(rt_cfg.tp.to_string());
    args.push("--ep".to_string());
    args.push(rt_cfg.ep.to_string());
    args.push("--dcp".to_string());
    args.push(rt_cfg.dcp.to_string());
    args.push("--dp".to_string());
    args.push(rt_cfg.dp.to_string());
    args.push("--kv-cache-dtype".to_string());
    args.push(rt_cfg.kv_cache_dtype.clone());
    args.push("--vision".to_string());
    args.push(if rt_cfg.vision_mode == "off" {
        "off".to_string()
    } else {
        "auto".to_string()
    });
    args.push("--vision-mode".to_string());
    args.push(rt_cfg.vision_mode.clone());
    args.push("plan".to_string());
    args.push("--json".to_string());
    args.push("--vram-gib".to_string());
    args.push(format!("{:.2}", hw.per_gpu_vram_gib()));

    let mut res = run_rt_diagnostic(&state.cfg.rt_bin, "plan", &args).await;
    let resolved = resolve_profile_config(
        &rt_cfg,
        &hw,
        state
            .supervisor
            .active_profile()
            .as_ref()
            .map(|x| &x.rt_config),
        &state.cfg.rt_bin,
        state.cfg.engine_port,
    );
    if let Some(obj) = res.as_object_mut() {
        obj.insert(
            "profileId".to_string(),
            json!(ref_prof.as_ref().map(|x| x.id.as_str())),
        );
        obj.insert(
            "profileName".to_string(),
            json!(ref_prof.as_ref().map(|x| x.name.as_str())),
        );
        obj.insert("effectiveArgs".to_string(), json!(args));
        obj.insert(
            "capacityEstimate".to_string(),
            resolved
                .get("capacityEstimate")
                .cloned()
                .unwrap_or(Value::Null),
        );
    }
    Ok(json_no_store(StatusCode::OK, res))
}

async fn run_rt_diagnostic(rt_bin: &Path, kind: &str, args: &[String]) -> Value {
    if !rt_bin.exists() {
        return json!({
            "ok": false,
            "available": false,
            "status": "unavailable",
            "command": kind,
            "error": format!("未找到 sm75-rt 二进制文件: {}", rt_bin.display()),
        });
    }
    let fut = Command::new(rt_bin).args(args).output();
    match tokio::time::timeout(Duration::from_secs(15), fut).await {
        Ok(Ok(out)) if out.status.success() => {
            let text = String::from_utf8_lossy(&out.stdout);
            match serde_json::from_str::<Value>(text.trim()) {
                Ok(data) => json!({
                    "ok": true,
                    "available": true,
                    "status": "ok",
                    "command": kind,
                    "data": data,
                }),
                Err(_) => json!({
                    "ok": false,
                    "available": true,
                    "status": "invalid_json",
                    "command": kind,
                    "raw": text.chars().take(4000).collect::<String>(),
                }),
            }
        }
        Ok(Ok(out)) => json!({
            "ok": false,
            "available": true,
            "status": "error",
            "command": kind,
            "exitCode": out.status.code(),
            "raw": String::from_utf8_lossy(&out.stderr).chars().take(4000).collect::<String>(),
        }),
        Ok(Err(e)) => json!({
            "ok": false,
            "available": false,
            "status": "error",
            "command": kind,
            "error": e.to_string(),
        }),
        Err(_) => json!({
            "ok": false,
            "available": true,
            "status": "timeout",
            "command": kind,
            "error": "诊断命令执行超时 (15s)",
        }),
    }
}

// ============================================================================
// BenchLocal
// ============================================================================

async fn benchlocal_get_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let active_prof = state.supervisor.active_profile();
    let phase = state.supervisor.phase();
    let max_model_len = state
        .supervisor
        .runtime_snapshot()
        .get("maxModelLen")
        .and_then(Value::as_u64);
    let payload = state
        .benchlocal
        .get_status_and_catalog(active_prof.as_ref(), &phase, max_model_len)
        .await;
    Ok(json_no_store(StatusCode::OK, payload))
}

async fn benchlocal_post_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    state.benchlocal.update_settings(&body)?;
    benchlocal_get_handler(State(state), PeerIp(peer_ip), headers).await
}

fn build_bench_run_context(state: &AppState) -> AppResult<BenchRunContext> {
    let active = state
        .supervisor
        .active_profile()
        .ok_or_else(|| AppError::Conflict("请先启动并等待模型就绪后再运行评测".to_string()))?;
    if state.supervisor.phase() != "ready" {
        return Err(AppError::Conflict("模型正在加载中，请稍后再开始评测".to_string()));
    }
    let engine_key = state.db.get_engine_api_key()?;
    let max_model_len = state
        .supervisor
        .runtime_snapshot()
        .get("maxModelLen")
        .and_then(Value::as_u64)
        .or_else(|| {
            if active.rt_config.max_model_len > 0 {
                Some(active.rt_config.max_model_len as u64)
            } else {
                None
            }
        });
    let hw = current_hardware_profile(state);
    let effective_tuning = rt_config_to_effective(&active.rt_config, &hw, state.cfg.engine_port)
        .ok()
        .and_then(|eff| serde_json::to_value(eff).ok());

    Ok(BenchRunContext {
        active_model: active.rt_config.served_model_name.clone(),
        model_name: active.rt_config.served_model_name.clone(),
        profile_id: Some(active.id.clone()),
        profile_name: active.name.clone(),
        engine_api_key: engine_key,
        profile: Some(active),
        max_model_len,
        effective_tuning,
    })
}

async fn benchlocal_run_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let ctx = build_bench_run_context(&state)?;
    let row = state.benchlocal.start_run_with_context(body, ctx).await?;
    Ok(json_no_store(StatusCode::CREATED, row))
}

#[derive(Deserialize)]
struct BenchIdReq {
    id: String,
    name: Option<String>,
}

async fn benchlocal_cancel_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<BenchIdReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let row = state.benchlocal.cancel_run(&body.id).await?;
    Ok(json_no_store(StatusCode::OK, row))
}

async fn benchlocal_resume_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<BenchIdReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let ctx = build_bench_run_context(&state)?;
    let res = state.benchlocal.resume_run(&body.id, ctx).await?;
    Ok(json_no_store(StatusCode::OK, res))
}

#[derive(Deserialize)]
struct BenchResultQuery {
    id: String,
    format: Option<String>,
    detailed: Option<String>,
}

async fn benchlocal_result_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<BenchResultQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    Ok(json_no_store(
        StatusCode::OK,
        state.benchlocal.detail_async(&q.id).await?,
    ))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BenchCaseQuery {
    id: String,
    #[serde(alias = "pack_id")]
    pack_id: String,
    #[serde(alias = "scenario_id")]
    scenario_id: String,
}

async fn benchlocal_case_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<BenchCaseQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let trace = state
        .benchlocal
        .get_case_trace(&q.id, &q.pack_id, &q.scenario_id)
        .await?;
    Ok(json_no_store(StatusCode::OK, trace))
}

async fn benchlocal_name_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<BenchIdReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let mut row = state
        .benchlocal
        .rename_job(&body.id, body.name.as_deref().unwrap_or(""))?;
    if let Some(obj) = row.as_object_mut() {
        obj.insert("ok".to_string(), json!(true));
    }
    Ok(json_no_store(StatusCode::OK, row))
}

async fn benchlocal_delete_job_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let res = state.benchlocal.delete_job(&id)?;
    Ok(json_no_store(StatusCode::OK, res))
}

async fn benchlocal_import_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    req: Request,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, req.headers(), peer_ip, true)?;
    p.require_admin()?;
    let bytes = axum::body::to_bytes(req.into_body(), MAX_IMPORT_REPORT_BYTES + 1024)
        .await
        .map_err(|_| AppError::PayloadTooLarge("导入的 BenchLocal 报告超过 24 MiB 限制".to_string()))?;
    let optional_label = serde_json::from_slice::<Value>(&bytes).ok().and_then(|v| {
        v.get("label")
            .or_else(|| v.get("name"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    });
    let mut row = state.benchlocal.import_report_bytes(&bytes)?;
    if let (Some(label), Some(id)) = (
        optional_label,
        row.get("id").and_then(Value::as_str).map(str::to_string),
    ) {
        if let Ok(renamed) = state.benchlocal.rename_job(&id, &label) {
            row = renamed;
        }
    }
    if let Some(obj) = row.as_object_mut() {
        obj.insert("ok".to_string(), json!(true));
    }
    Ok(json_no_store(StatusCode::CREATED, row))
}

fn benchlocal_report_to_markdown(portable: &Value) -> String {
    let id = portable.get("id").and_then(Value::as_str).unwrap_or("-");
    let name = portable
        .get("name")
        .or_else(|| portable.get("label"))
        .and_then(Value::as_str)
        .unwrap_or(id);
    let model = portable
        .get("model")
        .or_else(|| portable.get("modelName"))
        .and_then(Value::as_str)
        .unwrap_or("-");
    let state = portable
        .get("state")
        .and_then(Value::as_str)
        .unwrap_or("-");
    let mut md = format!(
        "# BenchLocal Evaluation Report: {name}\n\n- **ID**: `{id}`\n- **Model**: `{model}`\n- **State**: `{state}`\n\n| Pack | Status | Score | Passed / Total |\n| --- | --- | ---: | ---: |\n"
    );
    if let Some(suites) = portable.get("suites").and_then(Value::as_array) {
        for s in suites {
            let sid = s.get("id").and_then(Value::as_str).unwrap_or("-");
            let st = s.get("state").and_then(Value::as_str).unwrap_or("-");
            let score = s
                .get("score")
                .and_then(Value::as_f64)
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "-".to_string());
            let passed = s.get("passed").and_then(Value::as_u64).unwrap_or(0);
            let total = s.get("total").and_then(Value::as_u64).unwrap_or(0);
            md.push_str(&format!("| `{sid}` | {st} | {score} | {passed} / {total} |\n"));
        }
    }
    md
}

async fn benchlocal_export_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<BenchResultQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let fmt = q.format.as_deref().unwrap_or("json").trim();
    let detailed = matches!(
        q.detailed.as_deref().map(str::trim),
        Some("1") | Some("true") | Some("yes")
    );
    if fmt.eq_ignore_ascii_case("markdown") || fmt.eq_ignore_ascii_case("md") {
        let row = state.benchlocal.detail(&q.id)?;
        let portable = portable_report(&row, detailed);
        let md = benchlocal_report_to_markdown(&portable);
        return Ok(json_no_store(
            StatusCode::OK,
            json!({
                "filename": format!("BenchLocal-{}.md", q.id),
                "contentType": "text/markdown; charset=utf-8",
                "format": "markdown",
                "detailed": detailed,
                "content": md,
            }),
        ));
    }
    let data = state
        .benchlocal
        .export_report_with_options(&q.id, fmt, detailed)?;
    Ok(json_no_store(StatusCode::OK, data))
}

async fn benchlocal_pstate_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let st = state.benchlocal.pstate_status().await;
    Ok(json_no_store(StatusCode::OK, st))
}

// ============================================================================
// Pure-Rust SpeedTest Routes
// ============================================================================

async fn speedtest_status_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let mut st = state.benchmarks.speedtest.status();
    let busy = st.get("busy").and_then(Value::as_bool).unwrap_or(false);
    let active_id = st
        .get("activeRun")
        .and_then(|r| r.get("id"))
        .and_then(Value::as_str)
        .map(str::to_string);
    if let Some(obj) = st.as_object_mut() {
        obj.insert("running".to_string(), json!(busy));
        obj.insert("activeId".to_string(), json!(active_id));
        obj.insert(
            "enabled".to_string(),
            json!(state.benchmarks.speedtest.is_enabled()),
        );
    }
    Ok(json_no_store(StatusCode::OK, st))
}

fn normalize_speedtest_start_body(mut raw: Value) -> AppResult<SpeedTestConfig> {
    if let Some(obj) = raw.as_object_mut() {
        if !obj.contains_key("lengths") {
            if let Some(v) = obj.get("promptLens").cloned() {
                obj.insert("lengths".to_string(), v);
            }
        }
        if !obj.contains_key("note") {
            if let Some(v) = obj.get("name").cloned() {
                obj.insert("note".to_string(), v);
            }
        }
        if !obj.contains_key("concurrencies") {
            if let Some(arr) = obj.get("concurrency").and_then(Value::as_array).cloned() {
                obj.remove("concurrency");
                obj.insert("concurrencies".to_string(), Value::Array(arr));
            }
        }
    }
    serde_json::from_value::<SpeedTestConfig>(raw)
        .map_err(|e| AppError::BadRequest(format!("SpeedTest 参数无效: {e}")))
}

async fn speedtest_start_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let cfg = normalize_speedtest_start_body(body)?;
    let active = state.supervisor.active_profile();
    let engine_key = state.db.get_engine_api_key()?;
    let rec = state
        .benchmarks
        .speedtest
        .start(
            cfg,
            active
                .as_ref()
                .map(|x| x.rt_config.served_model_name.as_str()),
            &engine_key,
            active.as_ref().map(|x| x.id.as_str()),
            active.as_ref().map(|x| x.name.as_str()),
        )
        .await?;
    Ok(json_no_store(
        StatusCode::CREATED,
        json!({
            "ok": true,
            "id": rec.id,
            "state": rec.state,
            "run": rec,
        }),
    ))
}

#[derive(Deserialize, Default)]
struct OptionalIdReq {
    id: Option<String>,
}

async fn speedtest_cancel_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    body: Bytes,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let parsed: OptionalIdReq = if body.is_empty() {
        OptionalIdReq::default()
    } else {
        serde_json::from_slice(&body)
            .map_err(|e| AppError::BadRequest(format!("请求体 JSON 无效: {e}")))?
    };
    let mut res = state.benchmarks.speedtest.cancel(parsed.id.as_deref())?;
    if let Some(obj) = res.as_object_mut() {
        obj.entry("ok".to_string()).or_insert_with(|| json!(true));
    }
    Ok(json_no_store(StatusCode::OK, res))
}

#[derive(Deserialize, Default)]
struct RunIdQuery {
    id: Option<String>,
}

async fn speedtest_events_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<RunIdQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;

    let filter_id = q.id.filter(|s| !s.trim().is_empty());
    let mut initial_events: Vec<(String, String)> = Vec::new();
    let snapshot_run = state
        .benchmarks
        .speedtest
        .active_run()
        .or_else(|| state.benchmarks.speedtest.latest_run());
    if let Some(run) = snapshot_run {
        if filter_id
            .as_deref()
            .map_or(true, |wanted| wanted == run.id)
        {
            if let Ok(data) = serde_json::to_string(&json!({
                "kind": "snapshot",
                "runId": run.id,
                "state": run.state,
                "run": run,
                "timestampMs": now_ms(),
            })) {
                initial_events.push(("snapshot".to_string(), data));
            }
        }
    }

    let rx = state.benchmarks.speedtest.subscribe();
    let stream = futures::stream::unfold(
        (initial_events.into_iter(), rx, filter_id),
        |(mut init, mut rx, filter)| async move {
            if let Some((ev_name, data)) = init.next() {
                let ev = Event::default().event(ev_name).data(data);
                return Some((Ok::<Event, Infallible>(ev), (init, rx, filter)));
            }
            loop {
                match rx.recv().await {
                    Ok(msg) => {
                        if let Some(ref wanted) = filter {
                            if &msg.run_id != wanted {
                                continue;
                            }
                        }
                        let data = serde_json::to_string(&msg).unwrap_or_else(|_| "{}".to_string());
                        let ev = Event::default().event(msg.kind).data(data);
                        return Some((Ok::<Event, Infallible>(ev), (init, rx, filter)));
                    }
                    Err(RecvError::Lagged(_)) => continue,
                    Err(RecvError::Closed) => return None,
                }
            }
        },
    );

    let mut resp = Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keepalive"),
        )
        .into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp.headers_mut().insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    Ok(resp)
}

fn speedtest_record_sort_ts(rec: &Value) -> i64 {
    for key in ["createdAt", "savedAt", "timestamp", "id"] {
        if let Some(v) = rec.get(key) {
            if let Some(n) = v.as_i64() {
                return n;
            }
            if let Some(u) = v.as_u64() {
                return u.min(i64::MAX as u64) as i64;
            }
            if let Some(s) = v.as_str() {
                if let Ok(n) = s.trim().parse::<i64>() {
                    return n;
                }
            }
        }
    }
    0
}

fn merged_speedtest_history(state: &AppState, limit: usize) -> AppResult<(Vec<Value>, usize)> {
    let mut out: Vec<Value> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for rec in state.benchmarks.speedtest.list_history()? {
        let key = rec
            .get("id")
            .or_else(|| rec.get("runId"))
            .and_then(|v| {
                v.as_str()
                    .map(str::to_string)
                    .or_else(|| v.as_i64().map(|n| n.to_string()))
                    .or_else(|| v.as_u64().map(|n| n.to_string()))
            })
            .unwrap_or_default();
        if !key.is_empty() && seen.insert(key) {
            out.push(rec);
        }
    }
    if let Ok(db_rows) = state.db.list_speedtest_history(limit.max(500)) {
        for row in db_rows {
            if seen.insert(row.id.clone()) {
                if let Ok(v) = serde_json::to_value(row) {
                    out.push(v);
                }
            }
        }
    }
    out.sort_by(|a, b| speedtest_record_sort_ts(b).cmp(&speedtest_record_sort_ts(a)));
    let total = out.len();
    out.truncate(limit.clamp(1, 500));
    Ok((out, total))
}

async fn speedtest_list_history_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<LimitQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let (runs, total) = merged_speedtest_history(&state, q.limit.unwrap_or(200))?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "runs": &runs,
            "records": &runs,
            "total": total,
        }),
    ))
}

async fn speedtest_get_history_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    if let Ok(rec) = state.benchmarks.speedtest.get_history(&id) {
        return Ok(json_no_store(StatusCode::OK, rec));
    }
    if let Some(row) = state.db.get_speedtest_record(&id)? {
        return Ok(json_no_store(
            StatusCode::OK,
            serde_json::to_value(row).unwrap_or_else(|_| json!({})),
        ));
    }
    Err(AppError::NotFound("测速历史记录不存在".to_string()))
}

#[derive(Deserialize)]
struct PatchSpeedTestHistoryReq {
    note: Option<String>,
    notes: Option<String>,
    name: Option<String>,
}

async fn speedtest_patch_history_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(body): Json<PatchSpeedTestHistoryReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let note = body
        .note
        .or(body.notes)
        .or(body.name)
        .unwrap_or_default();

    let kv_res = state
        .benchmarks
        .speedtest
        .update_history_notes(&id, &note);
    let db_res = state.db.update_speedtest_note(&id, &note);

    let updated = match (kv_res, db_res) {
        (Ok(v), _) => v,
        (Err(_), Ok(row)) => serde_json::to_value(row).unwrap_or_else(|_| json!({})),
        (Err(e), Err(_)) => return Err(e),
    };
    Ok(json_no_store(
        StatusCode::OK,
        json!({ "ok": true, "run": updated }),
    ))
}

async fn speedtest_delete_history_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let _ = state
        .benchmarks
        .speedtest
        .delete_history(HistoryDeleteTarget::Ids(vec![id.clone()]))?;
    let _ = state.db.delete_speedtest_record(&id)?;
    Ok(json_no_store(StatusCode::OK, json!({ "ok": true, "id": id })))
}

async fn speedtest_import_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let items: Vec<Value> = if let Some(arr) = body.get("runs").and_then(Value::as_array) {
        arr.clone()
    } else if let Some(arr) = body.get("records").and_then(Value::as_array) {
        arr.clone()
    } else if let Some(single) = body.get("run") {
        vec![single.clone()]
    } else if let Some(arr) = body.as_array() {
        arr.clone()
    } else {
        vec![body]
    };
    let res = state.benchmarks.speedtest.import_history(items)?;
    let added = res.get("added").and_then(Value::as_u64).unwrap_or(0);
    let records = res.get("records").cloned().unwrap_or_else(|| json!([]));
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "imported": added,
            "added": added,
            "runs": &records,
            "records": &records,
        }),
    ))
}

#[derive(Deserialize, Default)]
struct SpeedTestExportQuery {
    id: Option<String>,
    format: Option<String>,
}

fn json_id_as_string(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(i.to_string())
            } else if let Some(u) = n.as_u64() {
                Some(u.to_string())
            } else {
                Some(n.to_string())
            }
        }
        _ => None,
    }
}

fn speedtest_record_matches_id(rec: &Value, wanted: &str) -> bool {
    rec.get("id")
        .and_then(json_id_as_string)
        .as_deref()
        == Some(wanted)
        || rec
            .get("runId")
            .and_then(json_id_as_string)
            .as_deref()
            == Some(wanted)
}

fn filter_speedtest_records_by_id(records: Vec<Value>, id: Option<&str>) -> Vec<Value> {
    if let Some(wanted) = id.map(str::trim).filter(|s| !s.is_empty()) {
        records
            .into_iter()
            .filter(|r| speedtest_record_matches_id(r, wanted))
            .collect()
    } else {
        records
    }
}

fn speedtest_records_to_csv(records: &[Value]) -> String {
    let mut csv = String::from(
        "\u{FEFF}id,createdAt,model,promptLength,concurrency,ttftMs,prefillSpeed,decodeSpeed,aggregateDecodeSpeed,itlMeanMs,itlP99Ms,totalTimeMs,cacheHitPct,okCount,totalCount,note\n",
    );
    for rec in records {
        let id = rec
            .get("id")
            .and_then(json_id_as_string)
            .or_else(|| rec.get("runId").and_then(json_id_as_string))
            .unwrap_or_default();
        let created = rec
            .get("createdAt")
            .or_else(|| rec.get("savedAt"))
            .and_then(|v| {
                v.as_i64()
                    .map(|n| n.to_string())
                    .or_else(|| v.as_u64().map(|n| n.to_string()))
                    .or_else(|| v.as_str().map(str::to_string))
            })
            .or_else(|| {
                rec.get("timestamp").and_then(|v| {
                    v.as_str()
                        .map(str::to_string)
                        .or_else(|| v.as_i64().map(|n| n.to_string()))
                        .or_else(|| v.as_u64().map(|n| n.to_string()))
                })
            })
            .unwrap_or_default();
        let model = rec
            .get("model")
            .or_else(|| rec.get("modelName"))
            .and_then(Value::as_str)
            .or_else(|| {
                rec.get("config")
                    .and_then(|c| c.get("modelName").or_else(|| c.get("model")))
                    .and_then(Value::as_str)
            })
            .unwrap_or("");
        let note = rec
            .get("notes")
            .or_else(|| rec.get("note"))
            .and_then(Value::as_str)
            .or_else(|| {
                rec.get("config")
                    .and_then(|c| c.get("notes").or_else(|| c.get("note")))
                    .and_then(Value::as_str)
            })
            .unwrap_or("");
        let cells = rec
            .get("cells")
            .or_else(|| rec.get("results"))
            .and_then(Value::as_array);
        if let Some(arr) = cells {
            if !arr.is_empty() {
                for c in arr {
                    let plen = c
                        .get("promptLength")
                        .or_else(|| c.get("length"))
                        .or_else(|| c.get("inputLength"))
                        .or_else(|| c.get("prompt_length"))
                        .and_then(Value::as_u64)
                        .map(|v| v.to_string())
                        .unwrap_or_default();
                    let conc = c
                        .get("concurrency")
                        .and_then(Value::as_u64)
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "1".to_string());
                    let num_any = |keys: &[&str]| -> String {
                        keys.iter()
                            .find_map(|k| c.get(*k).and_then(Value::as_f64))
                            .filter(|v| v.is_finite())
                            .map(|v| format!("{v:.2}"))
                            .unwrap_or_default()
                    };
                    let uint_any = |keys: &[&str]| -> String {
                        keys.iter()
                            .find_map(|k| {
                                c.get(*k).and_then(|v| {
                                    v.as_u64()
                                        .or_else(|| v.as_i64().filter(|n| *n >= 0).map(|n| n as u64))
                                })
                            })
                            .map(|v| v.to_string())
                            .unwrap_or_default()
                    };
                    let cache_hit_pct = c
                        .get("cacheHitPct")
                        .or_else(|| c.get("cache_hit_pct"))
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite())
                        .or_else(|| {
                            let pt = c
                                .get("promptTokens")
                                .or_else(|| c.get("prompt_tokens"))
                                .and_then(Value::as_f64)
                                .filter(|v| v.is_finite() && *v > 0.0)?;
                            let cached = c
                                .get("cachedTokens")
                                .or_else(|| c.get("cached_tokens"))
                                .and_then(Value::as_f64)
                                .filter(|v| v.is_finite() && *v >= 0.0)?;
                            Some((cached / pt * 100.0).clamp(0.0, 100.0))
                        })
                        .map(|v| format!("{v:.2}"))
                        .unwrap_or_default();

                    let row_cells = [
                        csv_escape_cell(&id),
                        csv_escape_cell(&created),
                        csv_escape_cell(model),
                        csv_escape_cell(&plen),
                        csv_escape_cell(&conc),
                        csv_escape_cell(&num_any(&["ttftMs", "ttftMeanMs", "ttft"])),
                        csv_escape_cell(&num_any(&["prefillSpeed", "prefillTps", "prefill_speed"])),
                        csv_escape_cell(&num_any(&[
                            "decodeSpeed",
                            "decodeTps",
                            "outputSpeed",
                            "output_speed",
                        ])),
                        csv_escape_cell(&num_any(&[
                            "aggregateDecodeSpeed",
                            "aggregate_decode_speed",
                            "totalTokPerS",
                        ])),
                        csv_escape_cell(&num_any(&["itlMeanMs", "tpotMs", "tpotMeanMs"])),
                        csv_escape_cell(&num_any(&["itlP99Ms", "tpotP99Ms"])),
                        csv_escape_cell(&num_any(&["totalTimeMs", "e2eMs", "e2eMeanMs", "totalMs"])),
                        csv_escape_cell(&cache_hit_pct),
                        csv_escape_cell(&uint_any(&["okCount", "ok_count"])),
                        csv_escape_cell(&uint_any(&["totalCount", "total_count"])),
                        csv_escape_cell(note),
                    ];
                    csv.push_str(&row_cells.join(","));
                    csv.push('\n');
                }
                continue;
            }
        }
        let row_cells = [
            csv_escape_cell(&id),
            csv_escape_cell(&created),
            csv_escape_cell(model),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            csv_escape_cell(note),
        ];
        csv.push_str(&row_cells.join(","));
        csv.push('\n');
    }
    csv
}

async fn speedtest_export_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<SpeedTestExportQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let (all, _) = merged_speedtest_history(&state, 500)?;
    let filtered = filter_speedtest_records_by_id(all, q.id.as_deref());
    let fmt = q.format.as_deref().unwrap_or("json").trim();
    if fmt.eq_ignore_ascii_case("csv") {
        let csv = speedtest_records_to_csv(&filtered);
        return Ok(json_no_store(
            StatusCode::OK,
            json!({
                "filename": format!("sm75-speedtest-{}.csv", now_ms()),
                "contentType": "text/csv; charset=utf-8",
                "format": "csv",
                "count": filtered.len(),
                "content": csv,
            }),
        ));
    }
    let exported_at = now_ms();
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "filename": format!("sm75-speedtest-{exported_at}.json"),
            "contentType": "application/json; charset=utf-8",
            "format": "json",
            "exportedAt": exported_at,
            "count": filtered.len(),
            "records": &filtered,
            "content": {
                "exportedAt": exported_at,
                "count": filtered.len(),
                "runs": &filtered,
            },
        }),
    ))
}

// ============================================================================
// Original gengchaogit/llm_speedtest v3.5 App Proxy, History Bridge & Extensions
// ============================================================================

const MAX_SPEEDTEST_HTML_BYTES: usize = 16 * 1024 * 1024;
const DEFAULT_FRAME_APPEARANCE_JS: &str = r#"(()=>{const i=()=>{try{const f=window.frameElement;if(f&&window.parent!==window)window.parent.__sm75InitializeFrameAppearance?.(f);}catch{}};i();document.addEventListener('DOMContentLoaded',i,{once:true});})();"#;

#[derive(Deserialize, Default)]
struct ExtensionActionReq {
    kind: Option<String>,
    action: Option<String>,
    enabled: Option<bool>,
}

async fn speedtest_save_history_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let saved = state.benchmarks.speedtest.save_history_record(body)?;
    Ok(json_no_store(StatusCode::CREATED, saved))
}

async fn speedtest_clear_history_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    body_bytes: Bytes,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let target = if body_bytes.iter().all(|b| b.is_ascii_whitespace()) {
        HistoryDeleteTarget::All
    } else {
        let parsed: Value = serde_json::from_slice(&body_bytes)
            .map_err(|e| AppError::BadRequest(format!("请求体 JSON 无效: {e}")))?;
        match parsed.get("ids") {
            None | Some(Value::Null) => HistoryDeleteTarget::All,
            Some(Value::String(s)) if s.trim().eq_ignore_ascii_case("all") => {
                HistoryDeleteTarget::All
            }
            Some(Value::Array(arr)) => {
                let ids: Vec<String> = arr.iter().filter_map(json_id_as_string).collect();
                HistoryDeleteTarget::Ids(ids)
            }
            _ => {
                return Err(AppError::BadRequest(
                    "ids 须为 \"all\" 或记录 ID 数组".to_string(),
                ));
            }
        }
    };
    match &target {
        HistoryDeleteTarget::All => {
            let _ = state.db.delete_speedtest_records(None)?;
        }
        HistoryDeleteTarget::Ids(ids) => {
            let _ = state.db.delete_speedtest_records(Some(ids.as_slice()))?;
        }
    }
    let res = state.benchmarks.speedtest.delete_history(target)?;
    Ok(json_no_store(StatusCode::OK, res))
}

async fn speedtest_post_history_notes_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(body): Json<PatchSpeedTestHistoryReq>,
) -> AppResult<Response> {
    speedtest_patch_history_handler(State(state), PeerIp(peer_ip), headers, AxumPath(id), Json(body))
        .await
}

fn format_hardware_hint(state: &AppState) -> Option<String> {
    let snap = state.hw.latest_cached();
    if !snap.gpus.is_empty() {
        let count = snap.gpus.len();
        let raw_name = snap
            .gpus
            .first()
            .and_then(|g| g.name.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("GPU");
        let clean_name = raw_name.strip_prefix("NVIDIA ").unwrap_or(raw_name);
        let gb_opt = snap
            .gpus
            .first()
            .and_then(|g| g.total_mib)
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|mib| (mib / 1024.0).round() as u64);
        return Some(match gb_opt {
            Some(gb) if !clean_name.to_ascii_uppercase().contains("GB") => {
                format!("{count}x {clean_name} {gb}GB")
            }
            _ => format!("{count}x {clean_name}"),
        });
    }
    let (gpu_count, min_mib) = state.hw.host_gpu_summary();
    if gpu_count > 0 {
        return Some(match min_mib {
            Some(mib) if mib > 0 => format!("{gpu_count}x GPU {}GB", (mib + 512) / 1024),
            _ => format!("{gpu_count}x GPU"),
        });
    }
    None
}

fn speedtest_metadata_for_state(state: &AppState) -> (Option<String>, Option<String>, Option<String>) {
    let eff = state.supervisor.effective_profile();
    let info = dsh_model_info_from_state(state);
    let active_model = if info.model != "sm75-local" {
        Some(info.model)
    } else {
        None
    };
    let hardware_hint = format_hardware_hint(state);
    let quant_hint = eff
        .as_ref()
        .map(|p| p.rt_config.quant.trim().to_ascii_uppercase())
        .filter(|s| !s.is_empty());
    (active_model, hardware_hint, quant_hint)
}

fn read_speedtest_app_version(state: &AppState) -> String {
    let mut candidates = Vec::new();
    if let Some(dir) = state.benchmarks.speedtest_app.resolve_app_dir() {
        candidates.push(dir.join("manifest.json"));
    }
    candidates.push(state.cfg.speedtest_app_dir.join("manifest.json"));
    for path in candidates {
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                if let Some(ver) = val
                    .get("version")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    return if ver.starts_with('v') || ver.starts_with('V') {
                        format!("v{}", &ver[1..])
                    } else {
                        format!("v{ver}")
                    };
                }
            }
        }
    }
    "v3.5".to_string()
}

pub const PUBLIC_SPEEDTEST_LEADERBOARD_URL: &str =
    "https://gengchaogit.github.io/llm_speedtest/LLM_Speed_Test_v3_Leaderboard.html";

async fn build_speedtest_app_status(state: &AppState, err_override: Option<String>) -> Value {
    let (installed, running, last_err) = state.benchmarks.speedtest_app.status().await;
    let (active_model, hardware_hint, quant_hint) = speedtest_metadata_for_state(state);
    let version = read_speedtest_app_version(state);
    json!({
        "installed": installed,
        "running": running,
        "url": "/bench-app/speedtest/",
        "leaderboardUrl": PUBLIC_SPEEDTEST_LEADERBOARD_URL,
        "activeModel": active_model,
        "hardwareHint": hardware_hint,
        "quantHint": quant_hint,
        "version": version,
        "error": err_override.or(last_err),
    })
}

async fn speedtest_app_status_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let payload = build_speedtest_app_status(&state, None).await;
    Ok(json_no_store(StatusCode::OK, payload))
}

async fn speedtest_app_restart_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let engine_key = state.db.get_engine_api_key()?;
    state
        .benchmarks
        .speedtest_app
        .restart(&engine_key)
        .await?;
    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "speedtest.app.restart",
        "speedtest-app",
        &json!({ "port": state.benchmarks.speedtest_app.port() }),
        &p.peer_ip.to_string(),
    );
    let payload = build_speedtest_app_status(&state, None).await;
    Ok(json_no_store(StatusCode::OK, payload))
}

fn read_speedtest_public_script(state: &AppState, filename: &str) -> Option<String> {
    let mut candidates = vec![PathBuf::from("/opt/sm75-workbench/console/public").join(filename)];
    if let Some(script_parent) = state.benchmarks.speedtest_app.server_script().parent() {
        candidates.push(script_parent.join("public").join(filename));
    }
    for path in candidates {
        if let Ok(text) = fs::read_to_string(&path) {
            if !text.trim().is_empty() {
                return Some(text);
            }
        }
    }
    None
}

fn escape_inline_script_tag(code: &str) -> String {
    code.replace("</script", "<\\/script")
        .replace("</SCRIPT", "<\\/SCRIPT")
        .replace("</Script", "<\\/Script")
}

fn escape_inline_json_script(s: &str) -> String {
    s.replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

/// Replace `let <var_name> = '...';` (single- or double-quoted literal) with `replacement_rhs`.
fn replace_js_string_var(html: &str, var_decl_prefix: &str, replacement_rhs: &str) -> String {
    let Some(start) = html.find(var_decl_prefix) else {
        return html.to_string();
    };
    let after_prefix = &html[start + var_decl_prefix.len()..];
    let trimmed_ws = after_prefix.len() - after_prefix.trim_start().len();
    let rest = &after_prefix[trimmed_ws..];
    let Some(quote) = rest.chars().next().filter(|&c| c == '\'' || c == '"') else {
        return html.to_string();
    };
    let mut escaped = false;
    let mut end_rel = None;
    for (idx, ch) in rest[1..].char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == quote {
            end_rel = Some(1 + idx + 1);
            break;
        }
    }
    let Some(lit_end) = end_rel else {
        return html.to_string();
    };
    let full_end = start + var_decl_prefix.len() + trimmed_ws + lit_end;
    let mut out = String::with_capacity(html.len() + replacement_rhs.len());
    out.push_str(&html[..start]);
    out.push_str(var_decl_prefix);
    out.push(' ');
    out.push_str(replacement_rhs);
    out.push_str(&html[full_end..]);
    out
}

/// Non-invasive v3.5.0 HTML rewrites for `/bench-app/speedtest/*` so the upstream
/// `gengchaogit/llm_speedtest` UI runs seamlessly behind sm75-console while preserving
/// native Supabase leaderboard upload & Blob exports 100% intact.
#[allow(clippy::too_many_arguments)]
pub fn rewrite_speedtest_html(
    html: &str,
    engine_port: u16,
    active_model: Option<&str>,
    hardware_hint: Option<&str>,
    quant_hint: Option<&str>,
    frame_appearance_js: &str,
    history_bridge_js: Option<&str>,
) -> String {
    let mut out = html
        .replace(
            "const BACKEND_BASE = '';",
            "const BACKEND_BASE = '/bench-app/speedtest';",
        )
        .replace(
            "const BACKEND_BASE = \"\";",
            "const BACKEND_BASE = '/bench-app/speedtest';",
        )
        .replace(
            "fetch('http://127.0.0.1:18000/api/port')",
            "fetch('/bench-app/speedtest/api/port')",
        )
        .replace(
            "fetch(\"http://127.0.0.1:18000/api/port\")",
            "fetch('/bench-app/speedtest/api/port')",
        )
        .replace("fetch('/api/models'", "fetch('/bench-app/speedtest/api/models'")
        .replace(
            "fetch(\"/api/models\"",
            "fetch(\"/bench-app/speedtest/api/models\"",
        )
        .replace(
            "backendUrlInput.value = `ws://${host}:${port}`;",
            "backendUrlInput.value = `${location.protocol === \"https:\" ? \"wss\" : \"ws\"}://${location.host}/bench-app/speedtest`;",
        )
        .replace(
            "https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js",
            "/bench-app/speedtest/vendor/chart.umd.min.js",
        )
        .replace(
            "https://cdn.jsdelivr.net/npm/html2canvas@1.4.1/dist/html2canvas.min.js",
            "/bench-app/speedtest/vendor/html2canvas.min.js",
        )
        .replace(
            "href=\"LLM_Speed_Test_v3_Leaderboard.html\"",
            &format!("href=\"{PUBLIC_SPEEDTEST_LEADERBOARD_URL}\""),
        )
        .replace(
            "href='LLM_Speed_Test_v3_Leaderboard.html'",
            &format!("href='{PUBLIC_SPEEDTEST_LEADERBOARD_URL}'"),
        )
        .replace(
            "window.open('LLM_Speed_Test_v3_Leaderboard.html'",
            &format!("window.open('{PUBLIC_SPEEDTEST_LEADERBOARD_URL}'"),
        )
        .replace(
            "window.open(\"LLM_Speed_Test_v3_Leaderboard.html\"",
            &format!("window.open(\"{PUBLIC_SPEEDTEST_LEADERBOARD_URL}\""),
        );

    let api_url_literal = format!("'http://127.0.0.1:{engine_port}/v1/chat/completions'");
    out = replace_js_string_var(&out, "let d_openai_apiUrl =", &api_url_literal);
    if let Some(model) = active_model.map(str::trim).filter(|s| !s.is_empty()) {
        let model_json = escape_inline_json_script(
            &serde_json::to_string(model).unwrap_or_else(|_| "\"\"".to_string()),
        );
        out = replace_js_string_var(&out, "let d_openai_modelName =", &model_json);
    }
    out = replace_js_string_var(&out, "let d_api_key =", "'sm75-managed'");

    let meta_val = json!({
        "apiUrl": format!("http://127.0.0.1:{engine_port}/v1/chat/completions"),
        "enginePort": engine_port,
        "activeModel": active_model,
        "hardwareHint": hardware_hint,
        "quantHint": quant_hint,
        "framework": format!("vLLM-SM75-RT v{CONSOLE_VERSION}"),
    });
    let meta_json = escape_inline_json_script(
        &serde_json::to_string(&meta_val).unwrap_or_else(|_| "{}".to_string()),
    );
    let head_inject = format!(
        "<script data-sm75-speedtest-meta>window.__SM75_SPEEDTEST_META__ = {meta_json};</script><script data-sm75-frame-appearance>{}</script>",
        escape_inline_script_tag(frame_appearance_js)
    );

    if !out.contains("data-sm75-frame-appearance") {
        let lower = out.to_ascii_lowercase();
        let mut inserted = false;
        for (head_start, _) in lower.match_indices("<head") {
            let after = lower.as_bytes().get(head_start + 5).copied();
            if matches!(
                after,
                Some(b'>') | Some(b' ') | Some(b'\t') | Some(b'\n') | Some(b'\r')
            ) {
                if let Some(rel_end) = lower[head_start..].find('>') {
                    let insert_at = head_start + rel_end + 1;
                    let mut next = String::with_capacity(out.len() + head_inject.len());
                    next.push_str(&out[..insert_at]);
                    next.push_str(&head_inject);
                    next.push_str(&out[insert_at..]);
                    out = next;
                    inserted = true;
                    break;
                }
            }
        }
        if !inserted {
            out = format!("{head_inject}{out}");
        }
    }

    if let Some(bridge) = history_bridge_js.filter(|s| !s.trim().is_empty()) {
        if !out.contains("data-sm75-history-bridge") {
            let bridge_tag = format!(
                "<script data-sm75-history-bridge>{}</script>",
                escape_inline_script_tag(bridge)
            );
            let lower = out.to_ascii_lowercase();
            if let Some(pos) = lower.rfind("</body>") {
                let mut next = String::with_capacity(out.len() + bridge_tag.len());
                next.push_str(&out[..pos]);
                next.push_str(&bridge_tag);
                next.push_str(&out[pos..]);
                out = next;
            } else {
                out.push_str(&bridge_tag);
            }
        }
    }

    out
}

async fn pump_speedtest_websocket(
    client_ws: WebSocket,
    upstream_ws: WebSocketStream<MaybeTlsStream<TcpStream>>,
) {
    let (mut client_tx, mut client_rx) = client_ws.split();
    let (mut up_tx, mut up_rx) = upstream_ws.split();

    let c2u = async {
        while let Some(item) = client_rx.next().await {
            match item {
                Ok(msg) => {
                    let mapped = match msg {
                        AxumMsg::Text(t) => TungMsg::Text(t.as_str().to_owned().into()),
                        AxumMsg::Binary(b) => TungMsg::Binary(b.to_vec().into()),
                        AxumMsg::Ping(b) => TungMsg::Ping(b.to_vec().into()),
                        AxumMsg::Pong(b) => TungMsg::Pong(b.to_vec().into()),
                        AxumMsg::Close(_) => {
                            let _ = up_tx.send(TungMsg::Close(None)).await;
                            break;
                        }
                    };
                    if up_tx.send(mapped).await.is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    };

    let u2c = async {
        while let Some(item) = up_rx.next().await {
            match item {
                Ok(msg) => {
                    let mapped = match msg {
                        TungMsg::Text(t) => AxumMsg::Text(t.as_str().to_owned().into()),
                        TungMsg::Binary(b) => AxumMsg::Binary(b.to_vec().into()),
                        TungMsg::Ping(b) => AxumMsg::Ping(b.to_vec().into()),
                        TungMsg::Pong(b) => AxumMsg::Pong(b.to_vec().into()),
                        TungMsg::Close(_) => {
                            let _ = client_tx.send(AxumMsg::Close(None)).await;
                            break;
                        }
                        _ => continue,
                    };
                    if client_tx.send(mapped).await.is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    };

    tokio::select! {
        _ = c2u => {}
        _ = u2c => {}
    }
}

async fn speedtest_app_root_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    req: Request,
) -> AppResult<Response> {
    let mutating = !matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS);
    let is_ws = req
        .headers()
        .get(header::UPGRADE)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.eq_ignore_ascii_case("websocket"))
        .unwrap_or(false);
    let p = require_auth_and_origin(&state, req.headers(), peer_ip, mutating)?;
    p.require_admin()?;
    if !mutating && !is_ws {
        let loc = match req.uri().query() {
            Some(q) if !q.is_empty() => format!("/bench-app/speedtest/?{q}"),
            _ => "/bench-app/speedtest/".to_string(),
        };
        let mut resp = Response::new(Body::empty());
        *resp.status_mut() = StatusCode::PERMANENT_REDIRECT;
        if let Ok(hv) = HeaderValue::from_str(&loc) {
            resp.headers_mut().insert(header::LOCATION, hv);
        }
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        return Ok(resp);
    }
    speedtest_app_proxy_common(state, peer_ip, "/".to_string(), req).await
}

async fn speedtest_app_root_slash_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    req: Request,
) -> AppResult<Response> {
    speedtest_app_proxy_common(state, peer_ip, "/".to_string(), req).await
}

async fn speedtest_app_proxy_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    AxumPath(rest): AxumPath<String>,
    req: Request,
) -> AppResult<Response> {
    speedtest_app_proxy_common(state, peer_ip, format!("/{rest}"), req).await
}

async fn speedtest_app_proxy_common(
    state: Arc<AppState>,
    peer_ip: IpAddr,
    raw_sub_path: String,
    req: Request,
) -> AppResult<Response> {
    let mutating = !matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS);
    let p = require_auth_and_origin(&state, req.headers(), peer_ip, mutating)?;
    p.require_admin()?;

    validate_dsh_proxy_path(req.uri().path())?;
    let sub_path = validate_dsh_proxy_path(&raw_sub_path)?;

    // Redirect legacy/relative local leaderboard hits to the official public online leaderboard.
    if !mutating && sub_path.eq_ignore_ascii_case("/LLM_Speed_Test_v3_Leaderboard.html") {
        let loc = match req.uri().query() {
            Some(q) if !q.is_empty() => format!("{PUBLIC_SPEEDTEST_LEADERBOARD_URL}?{q}"),
            _ => PUBLIC_SPEEDTEST_LEADERBOARD_URL.to_string(),
        };
        let mut resp = Response::new(Body::empty());
        *resp.status_mut() = StatusCode::FOUND;
        if let Ok(hv) = HeaderValue::from_str(&loc) {
            resp.headers_mut().insert(header::LOCATION, hv);
        }
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        return Ok(resp);
    }

    // Allowlisted offline vendor assets served directly from `<speedtest_app_dir>/vendor/`
    if let Some(vendor_file) = sub_path.strip_prefix("/vendor/") {
        if !matches!(vendor_file, "chart.umd.min.js" | "html2canvas.min.js") {
            return Err(AppError::NotFound("静态资源不存在".to_string()));
        }
        let app_dir = state
            .benchmarks
            .speedtest_app
            .resolve_app_dir()
            .unwrap_or_else(|| state.cfg.speedtest_app_dir.clone());
        let vendor_dir = app_dir.join("vendor");
        let Some((_canon, bytes)) = read_contained_file(&vendor_dir, Path::new(vendor_file)) else {
            return Err(AppError::NotFound("本地化前端资源未安装".to_string()));
        };
        let mut resp = Response::new(Body::from(bytes));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/javascript; charset=utf-8"),
        );
        resp.headers_mut().insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("public, max-age=86400"),
        );
        resp.headers_mut().insert(
            HeaderName::from_static("x-content-type-options"),
            HeaderValue::from_static("nosniff"),
        );
        return Ok(resp);
    }

    let query_str = req.uri().query().map(str::to_string);
    let engine_key = state.db.get_engine_api_key()?;
    let port = state
        .benchmarks
        .speedtest_app
        .ensure_started(&engine_key)
        .await?;

    let is_ws_upgrade = req
        .headers()
        .get(header::UPGRADE)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.eq_ignore_ascii_case("websocket"))
        .unwrap_or(false);

    if is_ws_upgrade {
        state.auth.check_origin(req.headers(), peer_ip, true)?;
        let client_protocols: Vec<String> = req
            .headers()
            .get_all(header::SEC_WEBSOCKET_PROTOCOL)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .flat_map(|s| s.split(','))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();

        let ws_url = match query_str.as_deref() {
            Some(q) if !q.is_empty() => format!("ws://127.0.0.1:{port}{sub_path}?{q}"),
            _ => format!("ws://127.0.0.1:{port}{sub_path}"),
        };
        let mut up_req = ws_url
            .into_client_request()
            .map_err(|e| AppError::BadGateway(format!("构造 SpeedTest WS 请求失败: {e}")))?;
        if let Ok(hv) = TungHeaderValue::from_str(&format!("http://127.0.0.1:{port}")) {
            up_req
                .headers_mut()
                .insert(TungHeaderName::from_static("origin"), hv);
        }
        if !client_protocols.is_empty() {
            if let Ok(hv) = TungHeaderValue::from_str(&client_protocols.join(", ")) {
                up_req
                    .headers_mut()
                    .insert(TungHeaderName::from_static("sec-websocket-protocol"), hv);
            }
        }
        let (upstream_ws, up_resp) = tokio_tungstenite::connect_async(up_req)
            .await
            .map_err(|e| AppError::BadGateway(format!("连接 SpeedTest WebSocket 失败: {e}")))?;
        let negotiated_proto = up_resp
            .headers()
            .get("sec-websocket-protocol")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let (mut parts, _body) = req.into_parts();
        let mut ws = WebSocketUpgrade::from_request_parts(&mut parts, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("SpeedTest WebSocket 升级失败: {e}")))?;
        if let Some(proto) = negotiated_proto {
            ws = ws.protocols([proto]);
        }
        return Ok(ws
            .on_upgrade(move |socket| pump_speedtest_websocket(socket, upstream_ws))
            .into_response());
    }

    let method = req.method().clone();
    let req_headers = req.headers().clone();
    let body_bytes = axum::body::to_bytes(req.into_body(), 64 * 1024 * 1024)
        .await
        .map_err(|_| AppError::PayloadTooLarge("请求体过大".to_string()))?;

    let target_url = match query_str.as_deref() {
        Some(q) if !q.is_empty() => format!("http://127.0.0.1:{port}{sub_path}?{q}"),
        _ => format!("http://127.0.0.1:{port}{sub_path}"),
    };
    let req_method = reqwest::Method::from_bytes(method.as_str().as_bytes())
        .unwrap_or(reqwest::Method::GET);
    let mut builder = state
        .benchmarks
        .speedtest_app
        .streaming_http()
        .request(req_method, &target_url);

    for (name, val) in req_headers.iter() {
        let lower = name.as_str().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "cookie"
                | "authorization"
                | "host"
                | "origin"
                | "referer"
                | "connection"
                | "accept-encoding"
                | "content-length"
                | "transfer-encoding"
        ) {
            continue;
        }
        if let Ok(v) = val.to_str() {
            builder = builder.header(name.as_str(), v);
        }
    }
    builder = builder
        .header("host", format!("127.0.0.1:{port}"))
        .header("origin", format!("http://127.0.0.1:{port}"))
        .header("referer", format!("http://127.0.0.1:{port}/"))
        .header("accept-encoding", "identity");
    if !body_bytes.is_empty() {
        builder = builder.body(body_bytes.to_vec());
    }

    let upstream = builder
        .send()
        .await
        .map_err(|e| AppError::BadGateway(format!("SpeedTest 后端代理连接失败: {e}")))?;

    let status =
        StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = upstream
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_html = content_type.contains("text/html");

    let mut resp_headers = HeaderMap::new();
    for (name, val) in upstream.headers().iter() {
        let lower = name.as_str().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "set-cookie"
                | "transfer-encoding"
                | "connection"
                | "content-security-policy"
                | "content-security-policy-report-only"
                | "x-frame-options"
        ) || (is_html && matches!(lower.as_str(), "content-length" | "content-encoding"))
        {
            continue;
        }
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(name.as_str().as_bytes()),
            HeaderValue::from_bytes(val.as_bytes()),
        ) {
            resp_headers.append(hn, hv);
        }
    }
    resp_headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-store"),
    );

    if is_html {
        resp_headers.insert(
            HeaderName::from_static("x-frame-options"),
            HeaderValue::from_static("SAMEORIGIN"),
        );
        let mut raw = Vec::new();
        let mut stream = upstream.bytes_stream();
        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res
                .map_err(|e| AppError::BadGateway(format!("读取 SpeedTest 页面失败: {e}")))?;
            if raw.len().saturating_add(chunk.len()) > MAX_SPEEDTEST_HTML_BYTES {
                return Err(AppError::BadGateway("SpeedTest HTML 响应体积过大".to_string()));
            }
            raw.extend_from_slice(&chunk);
        }
        let html = String::from_utf8_lossy(&raw);
        let (active_model, hardware_hint, quant_hint) = speedtest_metadata_for_state(&state);
        let frame_js = read_speedtest_public_script(&state, "frame-appearance.js")
            .unwrap_or_else(|| DEFAULT_FRAME_APPEARANCE_JS.to_string());
        let is_leaderboard = sub_path
            .to_ascii_lowercase()
            .contains("leaderboard");
        let bridge_js = if is_leaderboard {
            None
        } else {
            read_speedtest_public_script(&state, "speedtest-history-bridge.js")
        };
        let rewritten = rewrite_speedtest_html(
            &html,
            state.cfg.engine_port,
            active_model.as_deref(),
            hardware_hint.as_deref(),
            quant_hint.as_deref(),
            &frame_js,
            bridge_js.as_deref(),
        );
        let mut response = Response::new(Body::from(rewritten.into_bytes()));
        *response.status_mut() = status;
        *response.headers_mut() = resp_headers;
        return Ok(response);
    }

    let stream = upstream.bytes_stream();
    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = status;
    *response.headers_mut() = resp_headers;
    Ok(response)
}

#[derive(Deserialize, Default)]
struct ExtensionQuery {
    kind: Option<String>,
}

async fn benchmarks_extension_get_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<ExtensionQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let payload = if let Some(kind) = q.kind.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        state.benchmarks.extension_status(kind)?
    } else {
        state.benchmarks.list_extensions()?
    };
    Ok(json_no_store(StatusCode::OK, payload))
}

async fn benchmarks_extension_post_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<ExtensionActionReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    let kind = body
        .kind
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("speedtest");
    let action = if let Some(act) = body.action.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if act.eq_ignore_ascii_case("deploy") {
            "install"
        } else {
            act
        }
    } else if body.enabled == Some(false) {
        "disable"
    } else {
        "enable"
    };
    let result = state
        .benchmarks
        .extension_toggle_or_deploy(kind, action)
        .await?;
    Ok(json_no_store(StatusCode::OK, result))
}

// ============================================================================
// DSH On-Demand Worker Pool, Zero-Black-Screen Proxy & Workspace File Jail (C-601)
// ============================================================================

fn resolve_user_workspace_id(
    state: &AppState,
    principal: &AuthPrincipal,
    requested: Option<&str>,
) -> AppResult<String> {
    if let Some(ws) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        validate_safe_slug(ws, "工作区 ID")?;
        if !state
            .db
            .user_can_access_workspace(ws, &principal.user_id, principal.is_admin())?
        {
            return Err(AppError::forbidden(
                "workspace_forbidden",
                "无权访问目标工作区",
            ));
        }
        return Ok(ws.to_string());
    }
    if principal.user_id == "local-admin" {
        return Ok("default".to_string());
    }
    let personal = state
        .db
        .ensure_personal_workspace(&principal.user_id, &principal.username)?;
    Ok(personal.id)
}

/// Resolve workspace ID for DSH root safety-net proxy routes in strict priority order:
/// (a) `Referer` path `/dsh/w/{ws_id}/...`
/// (b) `X-SM75-Workspace` header
/// (c) non-`HttpOnly` `sm75_dsh_ws` cookie
/// (d) user's personal workspace
/// ALWAYS validates workspace ACL against `db.user_can_access_workspace` (zero cross-workspace SSRF).
fn resolve_dsh_safetynet_workspace_id(
    state: &AppState,
    principal: &AuthPrincipal,
    headers: &HeaderMap,
) -> AppResult<String> {
    let ws_from_referer = headers
        .get(header::REFERER)
        .and_then(|v| v.to_str().ok())
        .and_then(extract_ws_id_from_referer);
    let ws_from_header = headers
        .get("x-sm75-workspace")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    if let Some(explicit) = ws_from_referer.as_deref().or(ws_from_header.as_deref()) {
        return resolve_user_workspace_id(state, principal, Some(explicit));
    }

    if let Some(cookie_ws) = extract_cookie_value(headers, DSH_WORKSPACE_COOKIE) {
        if validate_safe_slug(&cookie_ws, "工作区 ID").is_ok() {
            if state
                .db
                .user_can_access_workspace(&cookie_ws, &principal.user_id, principal.is_admin())?
            {
                return Ok(cookie_ws);
            }
            // If the workspace exists and caller does NOT have access, deny explicitly (403)
            // instead of silently falling back; only fall back when a stale cookie points to
            // a deleted workspace.
            if state.db.get_workspace(&cookie_ws)?.is_some() {
                return Err(AppError::forbidden(
                    "workspace_forbidden",
                    "无权访问目标工作区",
                ));
            }
        }
    }

    resolve_user_workspace_id(state, principal, None)
}

fn extract_workspace_id_query(query: Option<&str>) -> Option<String> {
    query.and_then(|q| {
        q.split('&').find_map(|pair| {
            let (k, v) = pair.split_once('=')?;
            if k == "workspaceId" && !v.is_empty() {
                Some(v.to_string())
            } else {
                None
            }
        })
    })
}

/// Merge a partial `rtConfig` JSON patch onto a serialized `RtConfig` base while keeping
/// `precision_mode` <-> `(dense_quant, lm_head_quant, prefill_ar_dtype, qsa_indexer_dtype, moe_prefill_accum)`
/// SSOT expansion/inference consistent:
/// - Patch sets non-empty `precision_mode` (`fp16_quality` / `int8_speed`) without sub-keys -> strip
///   stale sub-keys (and reset `moe_prefill_accum` to `"auto"`) so `precision_mode` expands cleanly.
/// - Patch sets any precision sub-key without `precision_mode` -> clear `precision_mode` to `""` so
///   `normalize_and_validate_rt_config` re-infers canonical arch-aware `precision_mode`.
fn apply_rt_config_partial_patch(merged: &mut Value, patch_val: &Value) {
    if let (Some(dst), Some(src)) = (merged.as_object_mut(), patch_val.as_object()) {
        let patch_pm = src
            .get("precision_mode")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let patch_sets_pm = patch_pm.is_some();
        let patch_expands_pm = patch_pm.is_some_and(|pm| {
            !matches!(
                sm75_core::config::PrecisionMode::parse_str(pm),
                Ok(sm75_core::config::PrecisionMode::Custom)
            )
        });
        let patch_sets_sub = src.contains_key("dense_quant")
            || src.contains_key("lm_head_quant")
            || src.contains_key("prefill_ar_dtype")
            || src.contains_key("qsa_indexer_dtype")
            || src.contains_key("moe_prefill_accum");
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
        if patch_expands_pm && !patch_sets_sub {
            dst.remove("dense_quant");
            dst.remove("lm_head_quant");
            dst.remove("prefill_ar_dtype");
            dst.remove("qsa_indexer_dtype");
            dst.insert("moe_prefill_accum".to_string(), json!("auto"));
        } else if patch_sets_sub && !patch_sets_pm {
            dst.insert("precision_mode".to_string(), json!(""));
        }
    }
}

/// Resolve the default (or cookie-pinned, ACL-verified) workspace ID for speculative DSH pre-warm.
fn resolve_default_dsh_workspace_for_prewarm(
    state: &AppState,
    principal: &AuthPrincipal,
    headers: &HeaderMap,
) -> Option<String> {
    if principal.user_id == "local-admin" {
        return None;
    }
    if let Some(cookie_ws) = extract_cookie_value(headers, DSH_WORKSPACE_COOKIE) {
        if validate_safe_slug(&cookie_ws, "工作区 ID").is_ok()
            && state
                .db
                .user_can_access_workspace(&cookie_ws, &principal.user_id, principal.is_admin())
                .unwrap_or(false)
        {
            return Some(cookie_ws);
        }
    }
    state
        .db
        .ensure_personal_workspace(&principal.user_id, &principal.username)
        .ok()
        .map(|ws| ws.id)
}

fn spawn_dsh_prewarm_for_user(
    state: Arc<AppState>,
    user_id: String,
    ws_id: String,
    is_admin: bool,
) {
    if !state.cfg.dsh_prewarm {
        return;
    }
    tokio::spawn(async move {
        let model_info = dsh_model_info_from_state(&state);
        let engine_key = state
            .db
            .get_engine_api_key()
            .ok()
            .filter(|k| !k.trim().is_empty());
        let _ = state
            .dsh_pool
            .prewarm_worker(
                &user_id,
                &ws_id,
                is_admin,
                &model_info,
                engine_key.as_deref(),
            )
            .await;
    });
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct DshPrewarmReq {
    workspace_id: Option<String>,
}

async fn dsh_prewarm_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    body: Bytes,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    require_persisted_user(&p)?;
    let parsed: DshPrewarmReq = if body.is_empty() {
        DshPrewarmReq::default()
    } else {
        serde_json::from_slice(&body)
            .map_err(|e| AppError::BadRequest(format!("请求体 JSON 无效: {e}")))?
    };
    let ws_id = if let Some(req_ws) = parsed
        .workspace_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        resolve_user_workspace_id(&state, &p, Some(req_ws))?
    } else {
        resolve_dsh_safetynet_workspace_id(&state, &p, &headers)?
    };
    let ready = state.dsh_pool.is_worker_ready(&p.user_id, &ws_id).await;
    let started = if !ready && state.cfg.dsh_prewarm {
        spawn_dsh_prewarm_for_user(
            Arc::clone(&state),
            p.user_id.clone(),
            ws_id.clone(),
            p.is_admin(),
        );
        true
    } else {
        false
    };
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "workspaceId": ws_id,
            "ready": ready,
            "started": started,
        }),
    ))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DshEnsureReq {
    workspace_id: Option<String>,
    user_id: Option<String>,
}

async fn dsh_ensure_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<DshEnsureReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    require_persisted_user(&p)?;
    let ws_id = resolve_user_workspace_id(&state, &p, body.workspace_id.as_deref())?;
    let model_info = dsh_model_info_from_state(&state);
    let engine_key = state.db.get_engine_api_key()?;
    let ep = state
        .dsh_pool
        .ensure_worker(&p.user_id, &ws_id, p.is_admin(), &model_info, &engine_key)
        .await?;
    let mut resp = json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "workspaceId": ws_id,
            "port": ep.port,
            "url": format!("/dsh/w/{ws_id}/"),
        }),
    );
    let secure = state.auth.is_secure_request(&headers, peer_ip);
    if let Ok(hv) = HeaderValue::from_str(&make_dsh_ws_cookie(&ws_id, secure)) {
        resp.headers_mut().append(header::SET_COOKIE, hv);
    }
    Ok(resp)
}

const DSH_HARNESS_VERSION: &str = "0.4.0-rc.2";
const MAX_DSH_SKILL_BYTES: usize = 256 * 1024;

fn enrich_dsh_workers(
    workers: Vec<WorkerSummary>,
    users: &[UserRow],
    workspaces: &[WorkspaceRow],
    caller: Option<(&str, &str, &str)>,
    expose_port: bool,
) -> Vec<Value> {
    let user_map: HashMap<&str, (&str, &str)> = users
        .iter()
        .map(|u| (u.id.as_str(), (u.username.as_str(), u.display_name.as_str())))
        .collect();
    let ws_map: HashMap<&str, &WorkspaceRow> = workspaces
        .iter()
        .map(|ws| (ws.id.as_str(), ws))
        .collect();
    workers
        .into_iter()
        .map(|w| {
            let (username, display_name) = user_map
                .get(w.user_id.as_str())
                .map(|(u, d)| ((*u).to_string(), (*d).to_string()))
                .unwrap_or_else(|| {
                    if let Some((cid, cuser, cdisp)) = caller {
                        if w.user_id == cid {
                            return (cuser.to_string(), cdisp.to_string());
                        }
                    }
                    if w.user_id == "local-admin" {
                        ("local-admin".to_string(), "Local Admin".to_string())
                    } else {
                        (w.user_id.clone(), w.user_id.clone())
                    }
                });
            let (workspace_name, workspace_description, is_personal) = ws_map
                .get(w.workspace_id.as_str())
                .map(|ws| (ws.name.clone(), ws.description.clone(), ws.is_personal))
                .unwrap_or_else(|| (w.workspace_id.clone(), String::new(), false));
            let mut val = serde_json::to_value(&w).unwrap_or_else(|_| json!({}));
            if let Some(obj) = val.as_object_mut() {
                obj.insert("username".to_string(), json!(username));
                obj.insert("displayName".to_string(), json!(display_name));
                obj.insert("workspaceName".to_string(), json!(workspace_name));
                obj.insert(
                    "workspaceDescription".to_string(),
                    json!(workspace_description),
                );
                obj.insert("isPersonal".to_string(), json!(is_personal));
                if !expose_port {
                    obj.insert("port".to_string(), Value::Null);
                }
            }
            val
        })
        .collect()
}

async fn dsh_status_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let filter = if p.is_admin() {
        None
    } else {
        Some(p.user_id.as_str())
    };
    let workers = state.dsh_pool.list_workers(filter).await;
    let users = state.db.list_users().unwrap_or_default();
    let mut workspaces = state
        .db
        .list_workspaces_for_user(&p.user_id, p.is_admin())
        .unwrap_or_default();
    let known_ws: HashSet<String> = workspaces.iter().map(|ws| ws.id.clone()).collect();
    for w in &workers {
        if !known_ws.contains(&w.workspace_id) {
            if let Ok(Some(ws)) = state.db.get_workspace(&w.workspace_id) {
                workspaces.push(ws);
            }
        }
    }
    let enriched_workers = enrich_dsh_workers(
        workers,
        &users,
        &workspaces,
        Some((&p.user_id, &p.username, &p.display_name)),
        p.is_admin(),
    );
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "workers": enriched_workers,
            "maxWorkers": state.cfg.dsh_max_workers,
            "idleSecs": state.cfg.dsh_idle_secs,
        }),
    ))
}

async fn dsh_stop_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<DshEnsureReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    let (target_uid, ws_id) =
        if let Some(uid) = body.user_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if uid != p.user_id {
                p.require_admin()?;
                let ws = body
                    .workspace_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        AppError::BadRequest("管理员停止他人工作台时须提供 workspaceId".to_string())
                    })?;
                (uid.to_string(), ws.to_string())
            } else {
                let ws = resolve_user_workspace_id(&state, &p, body.workspace_id.as_deref())?;
                (p.user_id.clone(), ws)
            }
        } else {
            let ws = resolve_user_workspace_id(&state, &p, body.workspace_id.as_deref())?;
            (p.user_id.clone(), ws)
        };
    let stopped = state.dsh_pool.stop_worker(&target_uid, &ws_id).await?;
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "stopped": stopped,
            "userId": target_uid,
            "workspaceId": ws_id,
        }),
    ))
}

// ============================================================================
// Unified Native DSH Fusion REST APIs (Overview, MCP, Plugins, Skills)
// ============================================================================

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct DshWorkspaceQuery {
    workspace_id: Option<String>,
    ensure: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct DshSessionsQuery {
    workspace_id: Option<String>,
    wake: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct DshSessionCreateReq {
    workspace_id: Option<String>,
    title: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DshSessionPatchReq {
    workspace_id: Option<String>,
    title: Option<String>,
    archived: Option<bool>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DshMcpServerInput {
    transport: String,
    command: Option<String>,
    args: Option<Vec<String>>,
    env: Option<Map<String, Value>>,
    cwd: Option<String>,
    url: Option<String>,
    headers: Option<Map<String, Value>>,
    enabled: Option<bool>,
    tool_loading: Option<String>,
    remove_env_keys: Option<Vec<String>>,
    remove_header_keys: Option<Vec<String>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DshPluginToggleReq {
    workspace_id: Option<String>,
    id: String,
    enabled: bool,
}

#[derive(Deserialize)]
struct DshSkillUpsertReq {
    content: String,
}

fn want_ensure_flag(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1") | Some("true") | Some("yes")
    )
}

fn want_wake_flag(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1") | Some("true")
    )
}

fn validate_dsh_session_id(id: &str) -> AppResult<()> {
    if id.is_empty()
        || id.len() > 128
        || id == "."
        || id == ".."
        || id.contains("..")
        || id.contains('/')
        || id.contains('\\')
        || matches!(id, "__proto__" | "constructor" | "prototype")
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(AppError::BadRequest(
            "会话 ID 无效（仅允许 1–128 位字母、数字、点号、下划线、连字符且不能包含 ..）"
                .to_string(),
        ));
    }
    Ok(())
}

fn sanitize_dsh_session_title(raw: Option<String>) -> AppResult<Option<String>> {
    match raw {
        None => Ok(None),
        Some(title) => {
            if title.contains('\0') || title.contains('\r') || title.contains('\n') {
                return Err(AppError::BadRequest("会话标题包含非法控制字符".to_string()));
            }
            let trimmed = title.trim().to_string();
            if trimmed.chars().count() > 200 {
                return Err(AppError::BadRequest("会话标题不能超过 200 个字符".to_string()));
            }
            Ok(Some(trimmed))
        }
    }
}

fn is_internal_dsh_plumbing_namespace(id: &str) -> bool {
    let lower = id.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "llm-pi-ai"
            | "session-log-deepseek"
            | "agent-default-model"
            | "mcp-manager"
            | "ui-settings-general"
    ) || lower.starts_with("auxiliary-model-")
        || lower.starts_with("session-log-")
        || lower.starts_with("ui-settings-")
}

fn resolve_target_workspace(
    state: &AppState,
    principal: &AuthPrincipal,
    requested: Option<&str>,
) -> AppResult<WorkspaceRow> {
    if let Some(ws_id) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        validate_safe_slug(ws_id, "工作区 ID")?;
        if !state
            .db
            .user_can_access_workspace(ws_id, &principal.user_id, principal.is_admin())?
        {
            return Err(AppError::forbidden(
                "workspace_forbidden",
                "无权访问目标工作区",
            ));
        }
        return state
            .db
            .get_workspace(ws_id)?
            .ok_or_else(|| AppError::NotFound("工作区不存在".to_string()));
    }
    if principal.user_id == "local-admin" {
        if let Some(first) = state
            .db
            .list_workspaces_for_user(&principal.user_id, true)?
            .into_iter()
            .next()
        {
            return Ok(first);
        }
        return Ok(WorkspaceRow {
            id: "default".to_string(),
            name: "默认工作区".to_string(),
            description: String::new(),
            owner_id: "local-admin".to_string(),
            is_personal: true,
            member_role: Some("owner".to_string()),
            created_at: 0,
            updated_at: 0,
        });
    }
    state
        .db
        .ensure_personal_workspace(&principal.user_id, &principal.username)
}

fn validate_mcp_server_id(id: &str) -> AppResult<()> {
    if id.is_empty()
        || id.len() > 64
        || id == "."
        || id == ".."
        || matches!(id, "__proto__" | "constructor" | "prototype")
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(AppError::BadRequest(
            "MCP 服务器标识无效（仅允许 1–64 位字母、数字、点号、下划线、连字符）".to_string(),
        ));
    }
    Ok(())
}

fn validate_dsh_plugin_id(id: &str) -> AppResult<()> {
    if id.is_empty()
        || id.len() > 128
        || id.contains("..")
        || matches!(id, "__proto__" | "constructor" | "prototype")
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'@' | b'.' | b'_' | b'/' | b'-'))
    {
        return Err(AppError::BadRequest("无效的插件标识".to_string()));
    }
    Ok(())
}

fn chown_dsh_worker_owner(path: &Path) {
    #[cfg(unix)]
    {
        if unsafe { libc::geteuid() } == 0 {
            if let Ok(c_path) = std::ffi::CString::new(path.to_string_lossy().as_bytes()) {
                unsafe {
                    libc::lchown(c_path.as_ptr(), 1000, 1000);
                }
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

fn unquote_yaml_scalar(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        serde_json::from_str::<String>(s).unwrap_or_else(|_| s[1..s.len() - 1].to_string())
    } else if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
        s[1..s.len() - 1].replace("''", "'")
    } else {
        s.to_string()
    }
}

fn parse_skill_frontmatter(slug: &str, content: &str) -> (String, String) {
    let text = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut lines = text.lines();
    let mut name = String::new();
    let mut description = String::new();
    let mut pending_block: Option<&'static str> = None;

    if lines.next().map(str::trim) == Some("---") {
        for line in lines {
            let trimmed = line.trim();
            if trimmed == "---" || trimmed == "..." {
                break;
            }
            if let Some(target) = pending_block {
                if line.starts_with(' ') || line.starts_with('\t') {
                    if !trimmed.is_empty() {
                        if target == "description" && description.is_empty() {
                            description = trimmed.to_string();
                        } else if target == "name" && name.is_empty() {
                            name = trimmed.to_string();
                        }
                    }
                    continue;
                }
                pending_block = None;
            }
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                let key = k.trim();
                let raw_val = v.trim();
                if matches!(raw_val, "|" | ">" | "|-" | ">-" | "|+" | ">+") {
                    if key.eq_ignore_ascii_case("description") {
                        pending_block = Some("description");
                    } else if key.eq_ignore_ascii_case("name") {
                        pending_block = Some("name");
                    }
                    continue;
                }
                let val = unquote_yaml_scalar(raw_val);
                if key.eq_ignore_ascii_case("name") && name.is_empty() && !val.is_empty() {
                    name = val;
                } else if key.eq_ignore_ascii_case("description")
                    && description.is_empty()
                    && !val.is_empty()
                {
                    description = val;
                }
            }
        }
    }

    if name.is_empty() {
        name = slug.to_string();
    }
    (name, description)
}

fn ensure_safe_child_dir(parent: &Path, name: &str, jail_root: &Path) -> AppResult<PathBuf> {
    let dir = parent.join(name);
    match fs::symlink_metadata(&dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                return Err(AppError::forbidden(
                    "path_jail_violation",
                    "工作区技能目录包含非法符号链接或非目录条目",
                ));
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            fs::create_dir(&dir)
                .map_err(|e| AppError::Internal(format!("创建工作区技能目录失败: {e}")))?;
            set_private_dir_perms(&dir);
            chown_dsh_worker_owner(&dir);
        }
        Err(err) => {
            return Err(AppError::Internal(format!("检查工作区技能目录失败: {err}")));
        }
    }
    let canon = fs::canonicalize(&dir)
        .map_err(|e| AppError::Internal(format!("规范化工作区技能目录失败: {e}")))?;
    if !canon.starts_with(jail_root) {
        return Err(AppError::forbidden(
            "path_jail_violation",
            "工作区技能目录超出工作区范围",
        ));
    }
    Ok(canon)
}

fn scan_workspace_skills(work_dir: &Path) -> Vec<Value> {
    let dsh_dir = work_dir.join(".dsh");
    let Ok(dsh_meta) = fs::symlink_metadata(&dsh_dir) else {
        return Vec::new();
    };
    if dsh_meta.file_type().is_symlink() || !dsh_meta.file_type().is_dir() {
        return Vec::new();
    }
    let skills_dir = dsh_dir.join("skills");
    let Ok(skills_meta) = fs::symlink_metadata(&skills_dir) else {
        return Vec::new();
    };
    if skills_meta.file_type().is_symlink() || !skills_meta.file_type().is_dir() {
        return Vec::new();
    }
    let Ok(canon_skills) = fs::canonicalize(&skills_dir) else {
        return Vec::new();
    };
    if !canon_skills.starts_with(work_dir) {
        return Vec::new();
    }
    let Ok(entries) = fs::read_dir(&canon_skills) else {
        return Vec::new();
    };

    let mut out: Vec<(String, Value)> = Vec::new();
    for entry in entries.flatten() {
        let Some(slug) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if validate_safe_slug(&slug, "技能标识").is_err() {
            continue;
        }
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() || !ft.is_dir() {
            continue;
        }
        let skill_path = entry.path().join("SKILL.md");
        let Ok(meta) = fs::symlink_metadata(&skill_path) else {
            continue;
        };
        if meta.file_type().is_symlink()
            || !meta.file_type().is_file()
            || meta.len() > MAX_DSH_SKILL_BYTES as u64
        {
            continue;
        }
        let Ok(canon_file) = fs::canonicalize(&skill_path) else {
            continue;
        };
        if !canon_file.starts_with(&canon_skills) {
            continue;
        }
        let Ok(content) = fs::read_to_string(&canon_file) else {
            continue;
        };
        if content.len() > MAX_DSH_SKILL_BYTES {
            continue;
        }
        let (name, description) = parse_skill_frontmatter(&slug, &content);
        let rel_path = format!(".dsh/skills/{slug}/SKILL.md");
        out.push((
            slug.clone(),
            json!({
                "slug": slug,
                "name": name,
                "description": description,
                "source": "workspace",
                "editable": true,
                "content": content,
                "path": rel_path,
            }),
        ));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out.into_iter().map(|(_, v)| v).collect()
}

fn write_workspace_skill(work_dir: &Path, slug: &str, content: &str) -> AppResult<Value> {
    validate_safe_slug(slug, "技能标识")?;
    let dsh_dir = ensure_safe_child_dir(work_dir, ".dsh", work_dir)?;
    let skills_dir = ensure_safe_child_dir(&dsh_dir, "skills", work_dir)?;
    let slug_dir = ensure_safe_child_dir(&skills_dir, slug, work_dir)?;
    let skill_file = slug_dir.join("SKILL.md");

    match fs::symlink_metadata(&skill_file) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err(AppError::forbidden(
                    "path_jail_violation",
                    "禁止覆盖非普通文件或符号链接",
                ));
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(AppError::Internal(format!("检查技能文件失败: {err}")));
        }
    }

    let tmp_path = slug_dir.join(format!(".SKILL.md.tmp.{}", uuid::Uuid::new_v4()));
    let write_res = (|| -> std::io::Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp_path)?;
        file.write_all(content.as_bytes())?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(AppError::Internal(format!("写入技能文件失败: {err}")));
    }
    set_private_file_perms(&tmp_path);
    chown_dsh_worker_owner(&tmp_path);
    if let Err(err) = fs::rename(&tmp_path, &skill_file) {
        let _ = fs::remove_file(&tmp_path);
        return Err(AppError::Internal(format!("保存技能文件失败: {err}")));
    }
    set_private_file_perms(&skill_file);
    chown_dsh_worker_owner(&skill_file);

    let (name, description) = parse_skill_frontmatter(slug, content);
    Ok(json!({
        "slug": slug,
        "name": name,
        "description": description,
        "source": "workspace",
        "editable": true,
        "content": content,
        "path": format!(".dsh/skills/{slug}/SKILL.md"),
    }))
}

fn delete_workspace_skill(work_dir: &Path, slug: &str) -> AppResult<bool> {
    validate_safe_slug(slug, "技能标识")?;
    let mut cur = work_dir.to_path_buf();
    for seg in [".dsh", "skills", slug] {
        cur = cur.join(seg);
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                    return Err(AppError::forbidden(
                        "path_jail_violation",
                        "工作区技能目录包含非法符号链接或非目录条目",
                    ));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(err) => {
                return Err(AppError::Internal(format!("检查工作区技能目录失败: {err}")));
            }
        }
    }
    let canon_slug_dir = fs::canonicalize(&cur)
        .map_err(|e| AppError::Internal(format!("规范化工作区技能目录失败: {e}")))?;
    if !canon_slug_dir.starts_with(work_dir) {
        return Err(AppError::forbidden(
            "path_jail_violation",
            "工作区技能目录超出工作区范围",
        ));
    }

    let skill_file = canon_slug_dir.join("SKILL.md");
    match fs::symlink_metadata(&skill_file) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err(AppError::forbidden(
                    "path_jail_violation",
                    "技能文件为符号链接或非普通文件",
                ));
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(err) => {
            return Err(AppError::Internal(format!("检查技能文件失败: {err}")));
        }
    }

    fs::remove_file(&skill_file)
        .map_err(|e| AppError::Internal(format!("删除技能文件失败: {e}")))?;
    let _ = fs::remove_dir(&canon_slug_dir);
    Ok(true)
}

async fn dsh_overview_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<DshWorkspaceQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let ws = resolve_target_workspace(&state, &p, q.workspace_id.as_deref())?;
    let disk_skill_count = state
        .dsh_pool
        .workspace_dirs_for(&p.user_id, &ws.id)
        .map(|(_, work_dir)| scan_workspace_skills(&work_dir).len() as u64)
        .unwrap_or(0);

    let (fallback_model, fallback_effort) = {
        let info = dsh_model_info_from_state(&state);
        if state.supervisor.effective_profile().is_some() || info.model != "sm75-local" {
            let tc = thinking_config_for_model(&info.arch, &info.model);
            (Some(info.model), Some(tc.default_effort))
        } else {
            (None, None)
        }
    };

    if let Some(ep) = state.dsh_pool.get_running_worker(&p.user_id, &ws.id).await {
        match state
            .dsh_pool
            .call_worker_control_json(&ep, Method::GET, "/sm75/capabilities", None)
            .await
        {
            Ok(caps) => {
                let busy = caps.get("busy").and_then(Value::as_bool).unwrap_or(false);
                let harness_version = caps
                    .get("harnessVersion")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(DSH_HARNESS_VERSION);
                let active_model = caps
                    .get("activeModel")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .or(fallback_model);
                let default_thinking_effort = caps
                    .get("defaultThinkingEffort")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .or(fallback_effort);
                let mcp_count = caps.get("mcpCount").and_then(Value::as_u64).unwrap_or(0);
                let enabled_mcp_count = caps
                    .get("enabledMcpCount")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let plugin_count = caps.get("pluginCount").and_then(Value::as_u64).unwrap_or(0);
                let skill_count = caps
                    .get("skillCount")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
                    .max(disk_skill_count);
                let session_count = caps.get("sessionCount").and_then(Value::as_u64).unwrap_or(0);
                return Ok(json_no_store(
                    StatusCode::OK,
                    json!({
                        "ok": true,
                        "workspaceId": ws.id,
                        "workspaceName": ws.name,
                        "workerState": "running",
                        "busy": busy,
                        "harnessVersion": harness_version,
                        "activeModel": active_model,
                        "defaultThinkingEffort": default_thinking_effort,
                        "mcpCount": mcp_count,
                        "enabledMcpCount": enabled_mcp_count,
                        "pluginCount": plugin_count,
                        "skillCount": skill_count,
                        "sessionCount": session_count,
                    }),
                ));
            }
            Err(err) => {
                tracing::debug!(
                    workspace_id = %ws.id,
                    error = %err,
                    "DSH worker /sm75/capabilities query failed; returning running fallback"
                );
                return Ok(json_no_store(
                    StatusCode::OK,
                    json!({
                        "ok": true,
                        "workspaceId": ws.id,
                        "workspaceName": ws.name,
                        "workerState": "running",
                        "busy": false,
                        "harnessVersion": DSH_HARNESS_VERSION,
                        "activeModel": fallback_model,
                        "defaultThinkingEffort": fallback_effort,
                        "mcpCount": 0,
                        "enabledMcpCount": 0,
                        "pluginCount": 0,
                        "skillCount": disk_skill_count,
                        "sessionCount": 0,
                    }),
                ));
            }
        }
    }

    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "workspaceId": ws.id,
            "workspaceName": ws.name,
            "workerState": "standby",
            "busy": false,
            "harnessVersion": DSH_HARNESS_VERSION,
            "activeModel": fallback_model,
            "defaultThinkingEffort": fallback_effort,
            "mcpCount": 0,
            "enabledMcpCount": 0,
            "pluginCount": 0,
            "skillCount": disk_skill_count,
            "sessionCount": 0,
        }),
    ))
}

async fn dsh_sessions_list_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<DshSessionsQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let ws = resolve_target_workspace(&state, &p, q.workspace_id.as_deref())?;

    let ep = if let Some(running) = state.dsh_pool.get_running_worker(&p.user_id, &ws.id).await {
        Some(running)
    } else if want_wake_flag(q.wake.as_deref()) {
        require_persisted_user(&p)?;
        let model_info = dsh_model_info_from_state(&state);
        let engine_key = state.db.get_engine_api_key()?;
        Some(
            state
                .dsh_pool
                .ensure_worker(&p.user_id, &ws.id, p.is_admin(), &model_info, &engine_key)
                .await?,
        )
    } else {
        None
    };

    let Some(ep) = ep else {
        return Ok(json_no_store(
            StatusCode::OK,
            json!({
                "ok": true,
                "workspaceId": ws.id,
                "workerRunning": false,
                "sessions": [],
            }),
        ));
    };

    let res = state
        .dsh_pool
        .call_worker_control_json(&ep, Method::GET, "/sm75/sessions", None)
        .await?;
    let sessions = res.get("sessions").cloned().unwrap_or_else(|| json!([]));
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "workspaceId": ws.id,
            "workerRunning": true,
            "sessions": sessions,
        }),
    ))
}

async fn dsh_sessions_create_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<DshWorkspaceQuery>,
    body_bytes: Bytes,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    require_persisted_user(&p)?;

    let body: DshSessionCreateReq = if body_bytes.iter().all(|b| b.is_ascii_whitespace()) {
        DshSessionCreateReq::default()
    } else {
        serde_json::from_slice(&body_bytes)
            .map_err(|_| AppError::BadRequest("无效的 JSON 请求体".to_string()))?
    };

    let requested_ws = body.workspace_id.as_deref().or(q.workspace_id.as_deref());
    let ws = resolve_target_workspace(&state, &p, requested_ws)?;
    let title = sanitize_dsh_session_title(body.title)?;

    let ep = if let Some(running) = state.dsh_pool.get_running_worker(&p.user_id, &ws.id).await {
        running
    } else {
        let model_info = dsh_model_info_from_state(&state);
        let engine_key = state.db.get_engine_api_key()?;
        state
            .dsh_pool
            .ensure_worker(&p.user_id, &ws.id, p.is_admin(), &model_info, &engine_key)
            .await?
    };

    let mut payload = Map::new();
    let has_title = title.as_deref().is_some_and(|t| !t.is_empty());
    if let Some(t) = title.filter(|s| !s.is_empty()) {
        payload.insert("title".to_string(), json!(t));
    }

    let res = state
        .dsh_pool
        .call_worker_control_json(
            &ep,
            Method::POST,
            "/sm75/sessions/new",
            Some(Value::Object(payload)),
        )
        .await?;

    let mode = res
        .get("mode")
        .cloned()
        .unwrap_or_else(|| json!("client-reset"));
    let session = res.get("session").cloned().unwrap_or(Value::Null);
    let created_id_val = res
        .get("id")
        .cloned()
        .or_else(|| session.get("id").cloned())
        .unwrap_or(Value::Null);
    let created_id = created_id_val
        .as_str()
        .unwrap_or("new")
        .to_string();

    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "dsh.session.create",
        &format!("{}:{created_id}", ws.id),
        &json!({
            "workspaceId": ws.id,
            "hasTitle": has_title,
        }),
        &p.peer_ip.to_string(),
    );

    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "workspaceId": ws.id,
            "id": created_id_val,
            "mode": mode,
            "session": session,
        }),
    ))
}

async fn dsh_session_patch_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<DshWorkspaceQuery>,
    body_bytes: Bytes,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    require_persisted_user(&p)?;
    validate_dsh_session_id(&id)?;

    let body: DshSessionPatchReq = serde_json::from_slice(&body_bytes)
        .map_err(|_| AppError::BadRequest("无效的 JSON 请求体".to_string()))?;

    let requested_ws = body.workspace_id.as_deref().or(q.workspace_id.as_deref());
    let ws = resolve_target_workspace(&state, &p, requested_ws)?;
    let title = sanitize_dsh_session_title(body.title)?;

    if let Some(ref t) = title {
        if t.is_empty() {
            return Err(AppError::BadRequest(
                "会话标题长度须为 1–200 个字符".to_string(),
            ));
        }
    }

    if title.is_none() && body.archived.is_none() {
        return Err(AppError::BadRequest(
            "请至少提供 title 或 archived 字段".to_string(),
        ));
    }

    let Some(ep) = state.dsh_pool.get_running_worker(&p.user_id, &ws.id).await else {
        return Err(AppError::ServiceUnavailable(
            "当前工作区工作台处于待机状态，请先进入工作台唤醒后再修改会话".to_string(),
        ));
    };

    let mut payload = Map::new();
    let has_title = title.is_some();
    if let Some(t) = title {
        payload.insert("title".to_string(), json!(t));
    }
    if let Some(archived) = body.archived {
        payload.insert("archived".to_string(), json!(archived));
    }

    let res = state
        .dsh_pool
        .call_worker_control_json(
            &ep,
            Method::PATCH,
            &format!("/sm75/sessions/{id}"),
            Some(Value::Object(payload)),
        )
        .await?;

    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "dsh.session.patch",
        &format!("{}:{id}", ws.id),
        &json!({
            "workspaceId": ws.id,
            "sessionId": id,
            "updatedTitle": has_title,
            "archived": body.archived,
        }),
        &p.peer_ip.to_string(),
    );

    let title_val = res
        .get("title")
        .or_else(|| res.get("session").and_then(|s| s.get("title")))
        .cloned()
        .unwrap_or(Value::Null);
    let archived_val = res
        .get("archived")
        .or_else(|| res.get("session").and_then(|s| s.get("archived")))
        .cloned()
        .unwrap_or(Value::Null);
    let session = res.get("session").cloned().unwrap_or_else(|| {
        json!({
            "id": &id,
            "title": &title_val,
            "archived": &archived_val,
        })
    });
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "workspaceId": ws.id,
            "id": id,
            "title": title_val,
            "archived": archived_val,
            "session": session,
        }),
    ))
}

async fn dsh_session_delete_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<DshWorkspaceQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    require_persisted_user(&p)?;
    validate_dsh_session_id(&id)?;
    let ws = resolve_target_workspace(&state, &p, q.workspace_id.as_deref())?;

    let Some(ep) = state.dsh_pool.get_running_worker(&p.user_id, &ws.id).await else {
        return Err(AppError::ServiceUnavailable(
            "当前工作区工作台处于待机状态，请先进入工作台唤醒后再删除会话".to_string(),
        ));
    };

    let res = state
        .dsh_pool
        .call_worker_control_json(&ep, Method::DELETE, &format!("/sm75/sessions/{id}"), None)
        .await?;
    let deleted = res.get("deleted").and_then(Value::as_bool).unwrap_or(true);

    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "dsh.session.delete",
        &format!("{}:{id}", ws.id),
        &json!({
            "workspaceId": ws.id,
            "sessionId": id,
            "deleted": deleted,
        }),
        &p.peer_ip.to_string(),
    );

    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "workspaceId": ws.id,
            "id": id,
            "deleted": deleted,
        }),
    ))
}

async fn dsh_mcp_list_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<DshWorkspaceQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let ws = resolve_target_workspace(&state, &p, q.workspace_id.as_deref())?;

    let ep = if let Some(running) = state.dsh_pool.get_running_worker(&p.user_id, &ws.id).await {
        Some(running)
    } else if want_ensure_flag(q.ensure.as_deref()) {
        require_persisted_user(&p)?;
        let model_info = dsh_model_info_from_state(&state);
        let engine_key = state.db.get_engine_api_key()?;
        Some(
            state
                .dsh_pool
                .ensure_worker(&p.user_id, &ws.id, p.is_admin(), &model_info, &engine_key)
                .await?,
        )
    } else {
        None
    };

    let Some(ep) = ep else {
        return Ok(json_no_store(
            StatusCode::OK,
            json!({
                "ok": true,
                "workspaceId": ws.id,
                "workerRunning": false,
                "servers": [],
            }),
        ));
    };

    let res = state
        .dsh_pool
        .call_worker_control_json(&ep, Method::GET, "/sm75/mcp", None)
        .await?;
    let servers = res.get("servers").cloned().unwrap_or_else(|| json!([]));
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "workspaceId": ws.id,
            "workerRunning": true,
            "servers": servers,
        }),
    ))
}

async fn dsh_mcp_upsert_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
    Query(q): Query<DshWorkspaceQuery>,
    Json(body): Json<DshMcpServerInput>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    require_persisted_user(&p)?;
    let name = name.trim().to_string();
    validate_mcp_server_id(&name)?;
    let ws = resolve_target_workspace(&state, &p, q.workspace_id.as_deref())?;

    let transport = body.transport.trim();
    if transport != "stdio" && transport != "streamable-http" {
        return Err(AppError::BadRequest(
            "无效的 MCP 传输类型，仅支持 stdio 或 streamable-http".to_string(),
        ));
    }
    if transport == "stdio" {
        let cmd = body.command.as_deref().map(str::trim).unwrap_or("");
        if cmd.is_empty()
            || cmd.len() > 1024
            || cmd.contains('\0')
            || cmd.contains('\r')
            || cmd.contains('\n')
        {
            return Err(AppError::BadRequest(
                "stdio 模式必须提供有效的 command".to_string(),
            ));
        }
    } else {
        let raw_url = body.url.as_deref().map(str::trim).unwrap_or("");
        let lower = raw_url.to_ascii_lowercase();
        if raw_url.is_empty()
            || raw_url.len() > 2048
            || raw_url.contains('\0')
            || raw_url.contains('\r')
            || raw_url.contains('\n')
            || (!lower.starts_with("http://") && !lower.starts_with("https://"))
        {
            return Err(AppError::BadRequest(
                "streamable-http 模式必须提供有效的 http/https URL".to_string(),
            ));
        }
    }

    let mut payload = Map::new();
    payload.insert("id".to_string(), json!(name));
    payload.insert("transport".to_string(), json!(transport));
    if let Some(cmd) = body.command {
        payload.insert("command".to_string(), json!(cmd));
    }
    if let Some(args) = body.args {
        payload.insert("args".to_string(), json!(args));
    }
    if let Some(env) = body.env {
        payload.insert("env".to_string(), Value::Object(env));
    }
    if let Some(cwd) = body.cwd {
        payload.insert("cwd".to_string(), json!(cwd));
    }
    if let Some(url) = body.url {
        payload.insert("url".to_string(), json!(url));
    }
    if let Some(hdrs) = body.headers {
        payload.insert("headers".to_string(), Value::Object(hdrs));
    }
    if let Some(enabled) = body.enabled {
        payload.insert("enabled".to_string(), json!(enabled));
    }
    if let Some(tl) = body.tool_loading {
        payload.insert("toolLoading".to_string(), json!(tl));
    }
    if let Some(rk) = body.remove_env_keys {
        payload.insert("removeEnvKeys".to_string(), json!(rk));
    }
    if let Some(rk) = body.remove_header_keys {
        payload.insert("removeHeaderKeys".to_string(), json!(rk));
    }

    let model_info = dsh_model_info_from_state(&state);
    let engine_key = state.db.get_engine_api_key()?;
    let ep = state
        .dsh_pool
        .ensure_worker(&p.user_id, &ws.id, p.is_admin(), &model_info, &engine_key)
        .await?;
    let res = state
        .dsh_pool
        .call_worker_control_json(&ep, Method::PUT, "/sm75/mcp", Some(Value::Object(payload)))
        .await?;

    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "dsh.mcp.upsert",
        &format!("{}:{name}", ws.id),
        &json!({
            "workspaceId": ws.id,
            "serverId": name,
            "transport": transport,
            "enabled": body.enabled.unwrap_or(true),
        }),
        &p.peer_ip.to_string(),
    );

    let server = res.get("server").cloned().unwrap_or(Value::Null);
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "server": server,
        }),
    ))
}

async fn dsh_mcp_delete_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
    Query(q): Query<DshWorkspaceQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    require_persisted_user(&p)?;
    let name = name.trim().to_string();
    validate_mcp_server_id(&name)?;
    let ws = resolve_target_workspace(&state, &p, q.workspace_id.as_deref())?;

    let model_info = dsh_model_info_from_state(&state);
    let engine_key = state.db.get_engine_api_key()?;
    let ep = state
        .dsh_pool
        .ensure_worker(&p.user_id, &ws.id, p.is_admin(), &model_info, &engine_key)
        .await?;
    let res = state
        .dsh_pool
        .call_worker_control_json(
            &ep,
            Method::DELETE,
            &format!("/sm75/mcp?id={name}"),
            None,
        )
        .await?;
    let deleted = res.get("deleted").and_then(Value::as_bool).unwrap_or(false);

    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "dsh.mcp.delete",
        &format!("{}:{name}", ws.id),
        &json!({
            "workspaceId": ws.id,
            "serverId": name,
            "deleted": deleted,
        }),
        &p.peer_ip.to_string(),
    );

    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "deleted": deleted,
        }),
    ))
}

async fn dsh_plugins_list_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<DshWorkspaceQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let ws = resolve_target_workspace(&state, &p, q.workspace_id.as_deref())?;

    let ep = if let Some(running) = state.dsh_pool.get_running_worker(&p.user_id, &ws.id).await {
        Some(running)
    } else if want_ensure_flag(q.ensure.as_deref()) {
        require_persisted_user(&p)?;
        let model_info = dsh_model_info_from_state(&state);
        let engine_key = state.db.get_engine_api_key()?;
        Some(
            state
                .dsh_pool
                .ensure_worker(&p.user_id, &ws.id, p.is_admin(), &model_info, &engine_key)
                .await?,
        )
    } else {
        None
    };

    let Some(ep) = ep else {
        return Ok(json_no_store(
            StatusCode::OK,
            json!({
                "ok": true,
                "workspaceId": ws.id,
                "workerRunning": false,
                "canManage": p.is_admin(),
                "plugins": [],
            }),
        ));
    };

    let res = state
        .dsh_pool
        .call_worker_control_json(&ep, Method::GET, "/sm75/plugins", None)
        .await?;
    let plugins: Vec<Value> = res
        .get("plugins")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter(|item| {
                    let pid = item
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    !is_internal_dsh_plumbing_namespace(pid)
                })
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "workspaceId": ws.id,
            "workerRunning": true,
            "canManage": p.is_admin(),
            "plugins": plugins,
        }),
    ))
}

async fn dsh_plugin_toggle_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<DshPluginToggleReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;
    require_persisted_user(&p)?;

    let plugin_id = body.id.trim().to_string();
    validate_dsh_plugin_id(&plugin_id)?;
    if plugin_id == "sm75-workbench" && !body.enabled {
        return Err(AppError::forbidden(
            "protected_plugin",
            "禁止禁用受保护的核心工作台插件",
        ));
    }

    let ws = resolve_target_workspace(&state, &p, body.workspace_id.as_deref())?;
    let model_info = dsh_model_info_from_state(&state);
    let engine_key = state.db.get_engine_api_key()?;
    let ep = state
        .dsh_pool
        .ensure_worker(&p.user_id, &ws.id, p.is_admin(), &model_info, &engine_key)
        .await?;
    let _ = state
        .dsh_pool
        .call_worker_control_json(
            &ep,
            Method::POST,
            "/sm75/plugins/toggle",
            Some(json!({
                "id": plugin_id,
                "enabled": body.enabled,
            })),
        )
        .await?;

    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "dsh.plugin.toggle",
        &format!("{}:{plugin_id}", ws.id),
        &json!({
            "workspaceId": ws.id,
            "id": plugin_id,
            "enabled": body.enabled,
        }),
        &p.peer_ip.to_string(),
    );

    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "id": plugin_id,
            "enabled": body.enabled,
        }),
    ))
}

async fn dsh_skills_list_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<DshWorkspaceQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let ws = resolve_target_workspace(&state, &p, q.workspace_id.as_deref())?;
    let (_, work_dir) = state.dsh_pool.workspace_dirs_for(&p.user_id, &ws.id)?;
    let mut skills = scan_workspace_skills(&work_dir);
    let mut seen_slugs: HashSet<String> = skills
        .iter()
        .filter_map(|s| s.get("slug").and_then(Value::as_str).map(str::to_string))
        .collect();

    if let Some(ep) = state.dsh_pool.get_running_worker(&p.user_id, &ws.id).await {
        match state
            .dsh_pool
            .call_worker_control_json(&ep, Method::GET, "/sm75/skills", None)
            .await
        {
            Ok(val) => {
                if let Some(items) = val.get("skills").and_then(Value::as_array) {
                    for item in items {
                        let Some(slug) = item
                            .get("slug")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        else {
                            continue;
                        };
                        if !seen_slugs.insert(slug.to_string()) {
                            continue;
                        }
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .unwrap_or(slug);
                        let description = item
                            .get("description")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let source = item
                            .get("source")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty() && *s != "workspace")
                            .unwrap_or("bundled");
                        skills.push(json!({
                            "slug": slug,
                            "name": name,
                            "description": description,
                            "source": source,
                            "editable": false,
                            "content": Value::Null,
                            "path": Value::Null,
                        }));
                    }
                }
            }
            Err(err) => {
                tracing::debug!(
                    workspace_id = %ws.id,
                    error = %err,
                    "failed to query running DSH worker /sm75/skills; returning disk skills only"
                );
            }
        }
    }

    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "workspaceId": ws.id,
            "skills": skills,
        }),
    ))
}

async fn dsh_skill_upsert_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(slug): AxumPath<String>,
    Query(q): Query<DshWorkspaceQuery>,
    Json(body): Json<DshSkillUpsertReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    require_persisted_user(&p)?;
    validate_safe_slug(&slug, "技能标识")?;
    if body.content.len() > MAX_DSH_SKILL_BYTES {
        return Err(AppError::PayloadTooLarge(
            "技能文档超过 256 KiB 限制".to_string(),
        ));
    }
    if body.content.contains('\0') {
        return Err(AppError::BadRequest("技能文档不能包含空字节".to_string()));
    }
    if body.content.trim().is_empty() {
        return Err(AppError::BadRequest("技能文档内容不能为空".to_string()));
    }

    let ws = resolve_target_workspace(&state, &p, q.workspace_id.as_deref())?;
    let (_, work_dir) = state.dsh_pool.workspace_dirs_for(&p.user_id, &ws.id)?;
    let skill = write_workspace_skill(&work_dir, &slug, &body.content)?;

    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "dsh.skill.upsert",
        &format!("{}:{slug}", ws.id),
        &json!({
            "workspaceId": ws.id,
            "slug": slug,
            "bytes": body.content.len(),
        }),
        &p.peer_ip.to_string(),
    );

    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "skill": skill,
        }),
    ))
}

async fn dsh_skill_delete_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    AxumPath(slug): AxumPath<String>,
    Query(q): Query<DshWorkspaceQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    require_persisted_user(&p)?;
    validate_safe_slug(&slug, "技能标识")?;

    let ws = resolve_target_workspace(&state, &p, q.workspace_id.as_deref())?;
    let (_, work_dir) = state.dsh_pool.workspace_dirs_for(&p.user_id, &ws.id)?;
    let deleted = delete_workspace_skill(&work_dir, &slug)?;

    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "dsh.skill.delete",
        &format!("{}:{slug}", ws.id),
        &json!({
            "workspaceId": ws.id,
            "slug": slug,
            "deleted": deleted,
        }),
        &p.peer_ip.to_string(),
    );

    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "ok": true,
            "deleted": deleted,
        }),
    ))
}

/// Backward-compat `/dsh` and `/dsh/` entry point: redirects GET/HEAD requests to the canonical
/// `/dsh/w/{ws_id}/` workspace mount while preserving WS/mutating proxy compatibility.
async fn dsh_compat_root_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    req: Request,
) -> AppResult<Response> {
    let mutating = !matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS);
    let is_ws = req
        .headers()
        .get(header::UPGRADE)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.eq_ignore_ascii_case("websocket"))
        .unwrap_or(false);
    let p = require_auth_and_origin(&state, req.headers(), peer_ip, mutating)?;
    require_persisted_user(&p)?;

    let ws_from_query = extract_workspace_id_query(req.uri().query());
    let ws_id = if let Some(ref qws) = ws_from_query {
        resolve_user_workspace_id(&state, &p, Some(qws))?
    } else {
        resolve_dsh_safetynet_workspace_id(&state, &p, req.headers())?
    };

    if !mutating && !is_ws {
        let secure = state.auth.is_secure_request(req.headers(), peer_ip);
        let loc = format!("/dsh/w/{ws_id}/");
        let mut resp = Response::new(Body::empty());
        *resp.status_mut() = StatusCode::TEMPORARY_REDIRECT;
        if let Ok(hv) = HeaderValue::from_str(&loc) {
            resp.headers_mut().insert(header::LOCATION, hv);
        }
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        if let Ok(hv) = HeaderValue::from_str(&make_dsh_ws_cookie(&ws_id, secure)) {
            resp.headers_mut().append(header::SET_COOKIE, hv);
        }
        return Ok(resp);
    }

    let mount_prefix = format!("/dsh/w/{ws_id}");
    dsh_proxy_into_workspace(state, peer_ip, p, ws_id, "/".to_string(), mount_prefix, true, req)
        .await
}

/// Unified `/dsh/{*path}` dispatcher handling:
/// - `/dsh/w/{ws_id}` -> `308 Permanent Redirect` to `/dsh/w/{ws_id}/`
/// - `/dsh/w/{ws_id}/` -> proxy `/` with mount prefix `/dsh/w/{ws_id}`
/// - `/dsh/w/{ws_id}/{*rest}` -> proxy `/{rest}` with mount prefix `/dsh/w/{ws_id}`
/// - `/dsh/{legacy_subpath}` -> backward-compat proxy resolving workspace via safety-net priority
async fn dsh_dispatch_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    AxumPath(raw_path): AxumPath<String>,
    req: Request,
) -> AppResult<Response> {
    if let Some(rest) = raw_path.strip_prefix("w/") {
        if let Some((ws_id, tail)) = rest.split_once('/') {
            validate_safe_slug(ws_id, "工作区 ID")?;
            let mutating = !matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS);
            let p = require_auth_and_origin(&state, req.headers(), peer_ip, mutating)?;
            require_persisted_user(&p)?;
            let verified_ws = resolve_user_workspace_id(&state, &p, Some(ws_id))?;
            let sub_path = if tail.is_empty() {
                "/".to_string()
            } else {
                format!("/{tail}")
            };
            let mount_prefix = format!("/dsh/w/{verified_ws}");
            let pin_cookie = tail.is_empty();
            return dsh_proxy_into_workspace(
                state,
                peer_ip,
                p,
                verified_ws,
                sub_path,
                mount_prefix,
                pin_cookie,
                req,
            )
            .await;
        }
        // `/dsh/w/{ws_id}` without trailing slash -> 308 Permanent Redirect to `/dsh/w/{ws_id}/`
        validate_safe_slug(rest, "工作区 ID")?;
        let location = match req.uri().query() {
            Some(q) if !q.is_empty() => format!("/dsh/w/{rest}/?{q}"),
            _ => format!("/dsh/w/{rest}/"),
        };
        let mut resp = Response::new(Body::empty());
        *resp.status_mut() = StatusCode::PERMANENT_REDIRECT;
        if let Ok(hv) = HeaderValue::from_str(&location) {
            resp.headers_mut().insert(header::LOCATION, hv);
        }
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        return Ok(resp);
    }

    // Legacy `/dsh/{*path}` backward-compatibility proxy
    let mutating = !matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS);
    let p = require_auth_and_origin(&state, req.headers(), peer_ip, mutating)?;
    require_persisted_user(&p)?;
    let ws_from_query = extract_workspace_id_query(req.uri().query());
    let ws_id = if let Some(ref qws) = ws_from_query {
        resolve_user_workspace_id(&state, &p, Some(qws))?
    } else {
        resolve_dsh_safetynet_workspace_id(&state, &p, req.headers())?
    };
    let mount_prefix = format!("/dsh/w/{ws_id}");
    dsh_proxy_into_workspace(
        state,
        peer_ip,
        p,
        ws_id,
        format!("/{raw_path}"),
        mount_prefix,
        ws_from_query.is_some(),
        req,
    )
    .await
}

async fn dsh_safetynet_plugins_root_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    req: Request,
) -> AppResult<Response> {
    dsh_safetynet_proxy_common(state, peer_ip, "/plugins".to_string(), req).await
}

async fn dsh_safetynet_plugins_slash_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    req: Request,
) -> AppResult<Response> {
    dsh_safetynet_proxy_common(state, peer_ip, "/plugins/".to_string(), req).await
}

async fn dsh_safetynet_plugins_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    AxumPath(rest): AxumPath<String>,
    req: Request,
) -> AppResult<Response> {
    dsh_safetynet_proxy_common(state, peer_ip, format!("/plugins/{rest}"), req).await
}

async fn dsh_safetynet_api_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    AxumPath(rest): AxumPath<String>,
    req: Request,
) -> AppResult<Response> {
    dsh_safetynet_proxy_common(state, peer_ip, format!("/api/{rest}"), req).await
}

async fn dsh_safetynet_assets_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    AxumPath(rest): AxumPath<String>,
    req: Request,
) -> AppResult<Response> {
    dsh_safetynet_proxy_common(state, peer_ip, format!("/assets/{rest}"), req).await
}

async fn dsh_safetynet_open_in_app_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    AxumPath(rest): AxumPath<String>,
    req: Request,
) -> AppResult<Response> {
    dsh_safetynet_proxy_common(state, peer_ip, format!("/open-in-app/{rest}"), req).await
}

async fn dsh_safetynet_manifest_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    req: Request,
) -> AppResult<Response> {
    dsh_safetynet_proxy_common(state, peer_ip, "/manifest.webmanifest".to_string(), req).await
}

async fn dsh_safetynet_proxy_common(
    state: Arc<AppState>,
    peer_ip: IpAddr,
    sub_path: String,
    req: Request,
) -> AppResult<Response> {
    let mutating = !matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS);
    let p = require_auth_and_origin(&state, req.headers(), peer_ip, mutating)?;
    require_persisted_user(&p)?;
    let ws_id = resolve_dsh_safetynet_workspace_id(&state, &p, req.headers())?;
    let mount_prefix = format!("/dsh/w/{ws_id}");
    dsh_proxy_into_workspace(state, peer_ip, p, ws_id, sub_path, mount_prefix, false, req).await
}

#[allow(clippy::too_many_arguments)]
async fn dsh_proxy_into_workspace(
    state: Arc<AppState>,
    peer_ip: IpAddr,
    principal: AuthPrincipal,
    ws_id: String,
    sub_path: String,
    mount_prefix: String,
    should_pin_ws_cookie: bool,
    req: Request,
) -> AppResult<Response> {
    // Belt-and-suspenders workspace ACL verification + path traversal guard (P2-3)
    if !state
        .db
        .user_can_access_workspace(&ws_id, &principal.user_id, principal.is_admin())?
    {
        return Err(AppError::forbidden(
            "workspace_forbidden",
            "无权访问目标工作区",
        ));
    }
    validate_dsh_proxy_path(req.uri().path())?;
    let sub_path = validate_dsh_proxy_path(&sub_path)?;

    let query_str = req.uri().query().map(str::to_string);
    let is_ws_upgrade = req
        .headers()
        .get(header::UPGRADE)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.eq_ignore_ascii_case("websocket"))
        .unwrap_or(false);

    // Lock-free hot static asset proxy fast path: for GET `/assets/*` or `/plugins/*`,
    // try `get_warm_endpoint()` first (skipping SQLite `get_engine_api_key`, `dsh_model_info_from_state`,
    // and `ensure_worker`'s `spawn_lock`), falling back cleanly to `ensure_worker` if cold or stale.
    let is_static_asset_get = !is_ws_upgrade
        && *req.method() == Method::GET
        && (sub_path.starts_with("/assets/") || sub_path.starts_with("/plugins/"));
    if is_static_asset_get {
        if let Some(ep) = state
            .dsh_pool
            .get_warm_endpoint(&principal.user_id, &ws_id)
            .await
        {
            let req_headers = req.headers().clone();
            let secure = state.auth.is_secure_request(&req_headers, peer_ip);
            if let Ok(mut resp) = state
                .dsh_pool
                .proxy_http(
                    &ep,
                    &mount_prefix,
                    Method::GET,
                    &sub_path,
                    query_str.as_deref(),
                    &req_headers,
                    Vec::new(),
                )
                .await
            {
                if should_pin_ws_cookie {
                    if let Ok(hv) = HeaderValue::from_str(&make_dsh_ws_cookie(&ws_id, secure)) {
                        resp.headers_mut().append(header::SET_COOKIE, hv);
                    }
                }
                return Ok(resp);
            }
        }
    }

    let model_info = dsh_model_info_from_state(&state);
    let engine_key = state.db.get_engine_api_key()?;
    let ep = state
        .dsh_pool
        .ensure_worker(
            &principal.user_id,
            &ws_id,
            principal.is_admin(),
            &model_info,
            &engine_key,
        )
        .await?;

    if is_ws_upgrade {
        state.auth.check_origin(req.headers(), peer_ip, true)?;
        let req_headers = req.headers().clone();
        let (mut parts, _body) = req.into_parts();
        let ws = WebSocketUpgrade::from_request_parts(&mut parts, &state)
            .await
            .map_err(|e| AppError::BadRequest(format!("WebSocket 升级失败: {e}")))?;
        return state
            .dsh_pool
            .proxy_ws(ws, ep, sub_path, query_str, &req_headers)
            .await;
    }

    let method = req.method().clone();
    let req_headers = req.headers().clone();
    let secure = state.auth.is_secure_request(&req_headers, peer_ip);
    let body_bytes = axum::body::to_bytes(req.into_body(), 64 * 1024 * 1024)
        .await
        .map_err(|_| AppError::PayloadTooLarge("请求体过大".to_string()))?;

    let mut resp = state
        .dsh_pool
        .proxy_http(
            &ep,
            &mount_prefix,
            method,
            &sub_path,
            query_str.as_deref(),
            &req_headers,
            body_bytes.to_vec(),
        )
        .await?;
    if should_pin_ws_cookie {
        if let Ok(hv) = HeaderValue::from_str(&make_dsh_ws_cookie(&ws_id, secure)) {
            resp.headers_mut().append(header::SET_COOKIE, hv);
        }
    }
    Ok(resp)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WorkspaceFileQuery {
    workspace_id: Option<String>,
    path: String,
}

async fn workspace_file_download_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Query(q): Query<WorkspaceFileQuery>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let ws_id = resolve_user_workspace_id(&state, &p, q.workspace_id.as_deref())?;
    let safe_path =
        resolve_workspace_file(state.dsh_pool.dsh_root(), &p.user_id, &ws_id, &q.path)?;
    let meta = fs::metadata(&safe_path)
        .map_err(|_| AppError::NotFound("文件读取失败".to_string()))?;
    if meta.len() > MAX_WORKSPACE_DOWNLOAD_BYTES {
        return Err(AppError::PayloadTooLarge(
            "工作区文件下载超过 64 MiB 限制".to_string(),
        ));
    }
    let data = fs::read(&safe_path)
        .map_err(|_| AppError::NotFound("文件读取失败".to_string()))?;
    let fname = safe_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("download")
        .replace(|c: char| !c.is_ascii_graphic() || c == '"' || c == '\\', "_");

    let mut resp = Response::new(Body::from(data));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    resp.headers_mut().insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    if let Ok(cd) = HeaderValue::from_str(&format!("attachment; filename=\"{fname}\"")) {
        resp.headers_mut().insert(header::CONTENT_DISPOSITION, cd);
    }
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Ok(resp)
}

// ============================================================================
// Storage: .sm75pack Cache Governance
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PackCacheGroupSummary {
    pub fingerprint_short: String,
    pub tp_size: Option<u32>,
    pub ep_size: Option<u32>,
    pub dcp_size: Option<u32>,
    pub arch: Option<String>,
    pub quant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision_mode: Option<String>,
    #[serde(default)]
    pub has_mtp_sidecar: bool,
    pub rank_count: usize,
    pub total_bytes: u64,
    pub mtime_ms: i64,
    pub in_use: bool,
    pub files: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PackCacheTempSummary {
    pub name: String,
    pub size_bytes: u64,
    pub mtime_ms: i64,
    pub locked: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PackCacheSummary {
    pub cache_dir: String,
    pub max_gb: u32,
    pub quota_mode: String,
    pub effective_quota_bytes: u64,
    pub orphan_lock_count: usize,
    pub total_bytes: u64,
    pub total_pack_bytes: u64,
    pub stale_tmp_bytes: u64,
    pub available_disk_bytes: Option<u64>,
    pub active_fingerprint: Option<String>,
    pub engine_busy: bool,
    pub groups: Vec<PackCacheGroupSummary>,
    pub stale_temps: Vec<PackCacheTempSummary>,
}

fn parse_rank_pack_name(name: &str) -> Option<String> {
    parse_pack_group_fingerprint(name)
}

fn parse_tmp_pack_final_name(name: &str) -> Option<String> {
    const MARKER: &str = ".sm75pack.tmp-";
    let (base, suffix) = name.split_once(MARKER)?;
    if base.is_empty() || suffix.is_empty() {
        return None;
    }
    Some(format!("{base}.sm75pack"))
}

fn is_pack_file_locked_ro(final_path: &Path) -> bool {
    let lock_path = PackFileLock::lock_path_for(final_path);
    if !lock_path.exists() {
        return false;
    }
    matches!(PackFileLock::try_acquire(final_path), Ok(None))
}

fn meta_mtime_ms(meta: &fs::Metadata) -> i64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn query_available_disk_bytes(dir: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let mut probe = dir.to_path_buf();
        while !probe.exists() {
            match probe.parent() {
                Some(p) if !p.as_os_str().is_empty() => probe = p.to_path_buf(),
                _ => {
                    probe = PathBuf::from("/");
                    break;
                }
            }
        }
        let c_path = CString::new(probe.as_os_str().as_bytes()).ok()?;
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut st) };
        if rc != 0 {
            return None;
        }
        let unit = if st.f_frsize > 0 {
            st.f_frsize as u64
        } else {
            st.f_bsize as u64
        };
        Some((st.f_bavail as u64).saturating_mul(unit))
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        None
    }
}

fn resolve_pack_cache_dir_and_quota(state: &AppState) -> (PathBuf, u32, PackCacheQuotaMode) {
    let eff = state.supervisor.effective_profile();
    let settings = state
        .db
        .get_settings(&state.cfg.root_dir)
        .unwrap_or_else(|_| ConsoleSettings::default_for_root(&state.cfg.root_dir));
    let cache_dir_str = eff
        .as_ref()
        .map(|p| p.rt_config.pack_cache_dir.trim())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            std::env::var("SM75_PACK_CACHE_DIR")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| DEFAULT_PACK_CACHE_DIR.to_string());
    let profile_max_gb = eff
        .as_ref()
        .map(|p| p.rt_config.pack_cache_max_gb)
        .filter(|&v| v > 0);
    let max_gb = profile_max_gb.unwrap_or(settings.pack_cache_max_gb);
    let quota_mode = if profile_max_gb.is_some() {
        PackCacheQuotaMode::Manual
    } else {
        PackCacheQuotaMode::from_legacy_gb(max_gb, Some(&settings.normalized_quota_mode()))
    };
    (PathBuf::from(cache_dir_str), max_gb, quota_mode)
}

fn spawn_pack_cache_post_lifecycle_gc(state: Arc<AppState>, run_quota: bool) {
    let (cache_dir, max_gb, quota_mode) = resolve_pack_cache_dir_and_quota(&state);
    let active_fp = state.supervisor.active_pack_fingerprint();
    tokio::task::spawn_blocking(move || {
        if !cache_dir.is_dir() {
            return;
        }
        let max_age = if run_quota {
            Duration::from_secs(6 * 3600)
        } else {
            Duration::from_secs(0)
        };
        let tmp_rep = cleanup_stale_pack_temps(&cache_dir, max_age);
        let lock_rep = cleanup_orphan_pack_locks(&cache_dir);
        let mut quota_removed = 0usize;
        if run_quota {
            let sum = inspect_pack_cache_dir_with_mode(
                &cache_dir,
                max_gb,
                quota_mode,
                active_fp.as_deref(),
                None,
                None,
                false,
            );
            if sum.effective_quota_bytes > 0 {
                let protect: Vec<&str> = active_fp.as_deref().into_iter().collect();
                let qrep = enforce_pack_cache_quota(&cache_dir, sum.effective_quota_bytes, &protect);
                quota_removed = qrep.removed_groups;
            }
        }
        if tmp_rep.removed_files > 0 || lock_rep.removed_locks > 0 || quota_removed > 0 {
            tracing::info!(
                pack_dir = %cache_dir.display(),
                removed_temps = tmp_rep.removed_files,
                removed_locks = lock_rep.removed_locks,
                removed_quota_groups = quota_removed,
                "post-lifecycle .sm75pack governance sweep complete"
            );
        }
    });
}

pub fn inspect_pack_cache_dir(
    cache_dir: &Path,
    max_gb: u32,
    active_fingerprint: Option<&str>,
    active_arch: Option<&str>,
    active_quant: Option<&str>,
    engine_busy: bool,
) -> PackCacheSummary {
    let quota_mode = if max_gb > 0 {
        PackCacheQuotaMode::Manual
    } else {
        PackCacheQuotaMode::Auto
    };
    inspect_pack_cache_dir_with_mode(
        cache_dir,
        max_gb,
        quota_mode,
        active_fingerprint,
        active_arch,
        active_quant,
        engine_busy,
    )
}

pub fn inspect_pack_cache_dir_with_mode(
    cache_dir: &Path,
    max_gb: u32,
    quota_mode: PackCacheQuotaMode,
    active_fingerprint: Option<&str>,
    active_arch: Option<&str>,
    active_quant: Option<&str>,
    engine_busy: bool,
) -> PackCacheSummary {
    let active_fp_norm = active_fingerprint
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase());
    let available_disk_bytes = query_available_disk_bytes(cache_dir);
    let orphan_lock_count = count_orphan_pack_locks(cache_dir);

    struct GroupAccum {
        files: Vec<(String, PathBuf, u64, i64)>,
        any_locked: bool,
        has_mtp_sidecar: bool,
    }
    let mut group_map: BTreeMap<String, GroupAccum> = BTreeMap::new();
    let mut stale_temps: Vec<PackCacheTempSummary> = Vec::new();
    let mut stale_tmp_bytes = 0u64;
    let mut total_pack_bytes = 0u64;

    if let Ok(entries) = fs::read_dir(cache_dir) {
        for ent in entries.flatten() {
            let Ok(ft) = ent.file_type() else {
                continue;
            };
            if !ft.is_file() {
                continue;
            }
            let Some(name) = ent.file_name().to_str().map(str::to_string) else {
                continue;
            };
            let path = ent.path();
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };
            let size = meta.len();
            let mtime = meta_mtime_ms(&meta);

            if let Some(final_name) = parse_tmp_pack_final_name(&name) {
                let locked = is_pack_file_locked_ro(&cache_dir.join(&final_name));
                stale_tmp_bytes = stale_tmp_bytes.saturating_add(size);
                stale_temps.push(PackCacheTempSummary {
                    name,
                    size_bytes: size,
                    mtime_ms: mtime,
                    locked,
                });
                continue;
            }

            if let Some(fp) = parse_rank_pack_name(&name) {
                let locked = is_pack_file_locked_ro(&path);
                let is_mtp = name.ends_with(".mtp.sm75pack");
                total_pack_bytes = total_pack_bytes.saturating_add(size);
                let acc = group_map.entry(fp).or_insert_with(|| GroupAccum {
                    files: Vec::new(),
                    any_locked: false,
                    has_mtp_sidecar: false,
                });
                acc.any_locked |= locked;
                acc.has_mtp_sidecar |= is_mtp;
                acc.files.push((name, path, size, mtime));
            }
        }
    }

    stale_temps.sort_by(|a, b| b.mtime_ms.cmp(&a.mtime_ms).then_with(|| a.name.cmp(&b.name)));

    let mut groups: Vec<PackCacheGroupSummary> = Vec::with_capacity(group_map.len());
    for (fp, mut acc) in group_map {
        acc.files.sort_by(|a, b| a.0.cmp(&b.0));
        let base_count = acc
            .files
            .iter()
            .filter(|(n, _, _, _)| !n.ends_with(".mtp.sm75pack"))
            .count();
        let rank_count = if base_count > 0 {
            base_count
        } else {
            acc.files.len()
        };
        let total_bytes = acc.files.iter().fold(0u64, |s, f| s.saturating_add(f.2));
        let mtime_ms = acc.files.iter().map(|f| f.3).max().unwrap_or(0);
        let is_active = active_fp_norm.as_deref() == Some(fp.as_str());
        let in_use = is_active || acc.any_locked;

        let primary_path = acc
            .files
            .iter()
            .find(|(n, _, _, _)| !n.ends_with(".mtp.sm75pack"))
            .or_else(|| acc.files.first())
            .map(|(_, p, _, _)| p.as_path());
        let probed = primary_path.and_then(|p| probe_model_pack_summary(p).ok());
        let manifest_model_name = probed.as_ref().and_then(|s| s.model_name.clone());
        let manifest_arch = probed.as_ref().and_then(|s| s.arch.clone());
        let manifest_precision_mode = probed.as_ref().and_then(|s| s.precision_mode.clone());

        let tp_size = probed.as_ref().map(|s| s.tp_size);
        let ep_size = probed.as_ref().map(|s| s.ep_size);
        let dcp_size = probed.as_ref().map(|s| s.dcp_size);
        let inferred_quant = probed.as_ref().map(|s| {
            if s.nvfp4_tensor_count > 0 || s.nvfp4_vec4_tensor_count > 0 {
                "nvfp4".to_string()
            } else if s.fp8_tensor_count > 0 {
                "fp8".to_string()
            } else if s.int8_tensor_count > 0 {
                "int8".to_string()
            } else {
                "fp16".to_string()
            }
        });
        let arch = manifest_arch.or_else(|| {
            if is_active {
                active_arch.map(str::to_string)
            } else {
                None
            }
        });
        let quant = if is_active {
            active_quant.map(str::to_string).or(inferred_quant)
        } else {
            inferred_quant
        };
        let files = acc.files.into_iter().map(|(n, _, _, _)| n).collect();

        groups.push(PackCacheGroupSummary {
            fingerprint_short: fp,
            tp_size,
            ep_size,
            dcp_size,
            arch,
            quant,
            model_name: manifest_model_name,
            precision_mode: manifest_precision_mode,
            has_mtp_sidecar: acc.has_mtp_sidecar,
            rank_count,
            total_bytes,
            mtime_ms,
            in_use,
            files,
        });
    }

    groups.sort_by(|a, b| {
        b.in_use
            .cmp(&a.in_use)
            .then_with(|| b.mtime_ms.cmp(&a.mtime_ms))
            .then_with(|| a.fingerprint_short.cmp(&b.fingerprint_short))
    });

    let effective_quota_bytes = resolve_pack_cache_quota_bytes(
        quota_mode,
        max_gb,
        available_disk_bytes.unwrap_or(0),
        total_pack_bytes,
    );

    PackCacheSummary {
        cache_dir: cache_dir.to_string_lossy().to_string(),
        max_gb,
        quota_mode: quota_mode.as_str().to_string(),
        effective_quota_bytes,
        orphan_lock_count,
        total_bytes: total_pack_bytes.saturating_add(stale_tmp_bytes),
        total_pack_bytes,
        stale_tmp_bytes,
        available_disk_bytes,
        active_fingerprint: active_fp_norm,
        engine_busy,
        groups,
        stale_temps,
    }
}

async fn pack_cache_summary_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    p.require_admin()?;
    let (cache_dir, max_gb, quota_mode) = resolve_pack_cache_dir_and_quota(&state);
    let active_fp = state.supervisor.active_pack_fingerprint();
    let eff = state.supervisor.effective_profile();
    let active_arch = eff.as_ref().map(|x| x.rt_config.arch.clone());
    let active_quant = eff.as_ref().map(|x| x.rt_config.quant.clone());
    let engine_busy = state.supervisor.is_busy_transitioning();

    let summary = tokio::task::spawn_blocking(move || {
        inspect_pack_cache_dir_with_mode(
            &cache_dir,
            max_gb,
            quota_mode,
            active_fp.as_deref(),
            active_arch.as_deref(),
            active_quant.as_deref(),
            engine_busy,
        )
    })
    .await
    .map_err(|e| AppError::Internal(format!("扫描权重缓存失败: {e}")))?;

    Ok(json_no_store(
        StatusCode::OK,
        serde_json::to_value(summary).unwrap_or_else(|_| json!({})),
    ))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PackCachePruneReq {
    mode: String,
    fingerprints: Option<Vec<String>>,
    max_gb: Option<u32>,
}

fn delete_pack_group_atomic(
    cache_dir: &Path,
    group: &PackCacheGroupSummary,
) -> Option<(usize, u64, usize)> {
    loader_delete_pack_group_atomic(cache_dir, &group.fingerprint_short)
        .ok()
        .flatten()
}

async fn pack_cache_prune_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<PackCachePruneReq>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;

    let mode = body.mode.trim().to_ascii_lowercase();
    if !matches!(
        mode.as_str(),
        "stale_tmp" | "orphan_locks" | "all_inactive" | "fingerprints" | "quota"
    ) {
        return Err(AppError::BadRequest(
            "mode 仅支持 stale_tmp / orphan_locks / all_inactive / fingerprints / quota"
                .to_string(),
        ));
    }

    let engine_busy = state.supervisor.is_busy_transitioning();
    if !matches!(mode.as_str(), "stale_tmp" | "orphan_locks") && engine_busy {
        return Err(AppError::Conflict(
            "引擎正在加载或切换模型，暂不允许清理权重缓存组（仅允许清理未持锁 .tmp / .lock 残余）"
                .to_string(),
        ));
    }

    let requested_fps: Vec<String> = if mode == "fingerprints" {
        let list = body.fingerprints.unwrap_or_default();
        if list.is_empty() {
            return Err(AppError::BadRequest(
                "fingerprints 模式必须指定至少一个指纹".to_string(),
            ));
        }
        let mut clean = Vec::with_capacity(list.len());
        for raw in list {
            let fp = raw.trim().to_ascii_lowercase();
            if fp.len() != 16 || !fp.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(AppError::BadRequest(format!("无效的权重缓存指纹: {raw}")));
            }
            if !clean.contains(&fp) {
                clean.push(fp);
            }
        }
        clean
    } else {
        Vec::new()
    };

    if let Some(gb) = body.max_gb {
        if gb > 16_384 {
            return Err(AppError::BadRequest(
                "maxGb 范围须为 0..=16384".to_string(),
            ));
        }
    }

    let (cache_dir, default_max_gb, quota_mode) = resolve_pack_cache_dir_and_quota(&state);
    let active_fp = state.supervisor.active_pack_fingerprint();
    let explicit_max_gb = body.max_gb;
    let target_max_gb = explicit_max_gb.unwrap_or(default_max_gb);
    let mode_bg = mode.clone();
    let cache_dir_bg = cache_dir.clone();
    let active_fp_bg = active_fp.clone();

    let result = tokio::task::spawn_blocking(move || -> Value {
        let mut removed_files = 0usize;
        let mut removed_groups = 0usize;
        let mut removed_locks = 0usize;
        let mut freed_bytes = 0u64;
        let mut skipped_active: Vec<String> = Vec::new();

        match mode_bg.as_str() {
            "stale_tmp" => {
                let rep = cleanup_stale_pack_temps(&cache_dir_bg, Duration::from_secs(0));
                let lock_rep = cleanup_orphan_pack_locks(&cache_dir_bg);
                removed_files = rep.removed_files;
                removed_locks = lock_rep.removed_locks;
                freed_bytes = rep.freed_bytes;
            }
            "orphan_locks" => {
                let lock_rep = cleanup_orphan_pack_locks(&cache_dir_bg);
                removed_locks = lock_rep.removed_locks;
            }
            "all_inactive" => {
                let cur = inspect_pack_cache_dir_with_mode(
                    &cache_dir_bg,
                    default_max_gb,
                    quota_mode,
                    active_fp_bg.as_deref(),
                    None,
                    None,
                    false,
                );
                for g in &cur.groups {
                    if g.in_use || active_fp_bg.as_deref() == Some(g.fingerprint_short.as_str()) {
                        skipped_active.push(g.fingerprint_short.clone());
                        continue;
                    }
                    if let Some((rf, fb, rl)) = delete_pack_group_atomic(&cache_dir_bg, g) {
                        if rf > 0 {
                            removed_groups += 1;
                            removed_files += rf;
                            removed_locks += rl;
                            freed_bytes = freed_bytes.saturating_add(fb);
                        }
                    } else {
                        skipped_active.push(g.fingerprint_short.clone());
                    }
                }
            }
            "fingerprints" => {
                let cur = inspect_pack_cache_dir_with_mode(
                    &cache_dir_bg,
                    default_max_gb,
                    quota_mode,
                    active_fp_bg.as_deref(),
                    None,
                    None,
                    false,
                );
                for fp in &requested_fps {
                    let Some(g) = cur.groups.iter().find(|x| &x.fingerprint_short == fp) else {
                        continue;
                    };
                    if g.in_use || active_fp_bg.as_deref() == Some(fp.as_str()) {
                        skipped_active.push(fp.clone());
                        continue;
                    }
                    if let Some((rf, fb, rl)) = delete_pack_group_atomic(&cache_dir_bg, g) {
                        if rf > 0 {
                            removed_groups += 1;
                            removed_files += rf;
                            removed_locks += rl;
                            freed_bytes = freed_bytes.saturating_add(fb);
                        }
                    } else {
                        skipped_active.push(fp.clone());
                    }
                }
            }
            "quota" => {
                let cur = inspect_pack_cache_dir_with_mode(
                    &cache_dir_bg,
                    target_max_gb,
                    if explicit_max_gb.is_some() && target_max_gb > 0 {
                        PackCacheQuotaMode::Manual
                    } else {
                        quota_mode
                    },
                    active_fp_bg.as_deref(),
                    None,
                    None,
                    false,
                );
                if cur.effective_quota_bytes > 0 {
                    let protect: Vec<&str> = active_fp_bg.as_deref().into_iter().collect();
                    let rep = enforce_pack_cache_quota(
                        &cache_dir_bg,
                        cur.effective_quota_bytes,
                        &protect,
                    );
                    removed_groups = rep.removed_groups;
                    removed_files = rep.removed_files;
                    freed_bytes = rep.freed_bytes;
                    skipped_active = rep.skipped_protected;
                }
            }
            _ => {}
        }

        let after = inspect_pack_cache_dir_with_mode(
            &cache_dir_bg,
            default_max_gb,
            quota_mode,
            active_fp_bg.as_deref(),
            None,
            None,
            false,
        );
        json!({
            "ok": true,
            "removedFiles": removed_files,
            "removedGroups": removed_groups,
            "removedLocks": removed_locks,
            "freedBytes": freed_bytes,
            "remainingBytes": after.total_bytes,
            "skippedActive": skipped_active,
        })
    })
    .await
    .map_err(|e| AppError::Internal(format!("执行权重缓存清理失败: {e}")))?;

    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "storage.pack_cache.prune",
        &cache_dir.to_string_lossy(),
        &json!({
            "mode": mode,
            "removedFiles": result.get("removedFiles"),
            "removedGroups": result.get("removedGroups"),
            "freedBytes": result.get("freedBytes"),
        }),
        &p.peer_ip.to_string(),
    );

    Ok(json_no_store(StatusCode::OK, result))
}

// ============================================================================
// Settings
// ============================================================================

async fn get_settings_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, false)?;
    let settings = state.db.get_settings(&state.cfg.root_dir)?;
    let default_sampling = state.db.get_global_default_sampling()?;
    if !p.is_admin() {
        return Ok(json_no_store(
            StatusCode::OK,
            json!({
                "allowRegistration": settings.allow_registration,
                "defaultChatProfile": settings.default_chat_profile,
                "defaultSampling": default_sampling,
                "version": state.cfg.version,
            }),
        ));
    }
    let (gpu_count, min_mib) = state.hw.host_gpu_summary();
    let active_pack_dir = state
        .supervisor
        .effective_profile()
        .map(|prof| prof.rt_config.pack_cache_dir)
        .filter(|s| !s.trim().is_empty());
    let resolved_roots = resolve_model_roots(&settings, active_pack_dir.as_deref());
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "modelRoot": settings.model_root,
            "cacheRoot": settings.cache_root,
            "defaultProfile": settings.default_profile,
            "defaultChatProfile": settings.default_chat_profile,
            "autoStart": settings.auto_start,
            "source": settings.source,
            "allowRegistration": settings.allow_registration,
            "autoApproveRegistration": settings.auto_approve_registration,
            "packCacheMaxGb": settings.pack_cache_max_gb,
            "packCacheQuotaMode": settings.normalized_quota_mode(),
            "defaultSampling": default_sampling,
            "resolvedRoots": resolved_roots,
            "hostGpuCount": gpu_count,
            "hostGpuTotalMiB": min_mib,
            "version": state.cfg.version,
        }),
    ))
}

async fn put_settings_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> AppResult<Response> {
    let p = require_auth_and_origin(&state, &headers, peer_ip, true)?;
    p.require_admin()?;

    let mut cur: ConsoleSettings = state.db.get_settings(&state.cfg.root_dir)?;
    if let Some(s) = body.get("modelRoot").and_then(Value::as_str) {
        let trimmed = s.trim();
        if trimmed.is_empty() || trimmed.contains('\0') || trimmed == "/" {
            return Err(AppError::BadRequest("模型目录路径无效".to_string()));
        }
        cur.model_root = trimmed.to_string();
    }
    if let Some(s) = body.get("cacheRoot").and_then(Value::as_str) {
        let trimmed = s.trim();
        if trimmed.is_empty() || trimmed.contains('\0') || trimmed == "/" {
            return Err(AppError::BadRequest("缓存目录路径无效".to_string()));
        }
        cur.cache_root = trimmed.to_string();
    }
    if cur.model_root == cur.cache_root {
        return Err(AppError::BadRequest("模型目录与缓存目录必须分开设置".to_string()));
    }
    if let Some(s) = body.get("defaultProfile").and_then(Value::as_str) {
        cur.default_profile = s.trim().to_string();
    }
    if let Some(s) = body.get("defaultChatProfile").and_then(Value::as_str) {
        cur.default_chat_profile = s.trim().to_string();
    }
    if let Some(b) = body.get("autoStart").and_then(Value::as_bool) {
        cur.auto_start = b;
    }
    if let Some(s) = body.get("source").and_then(Value::as_str) {
        if s != "huggingface" && s != "modelscope" {
            return Err(AppError::BadRequest(
                "下载源仅支持 huggingface 或 modelscope".to_string(),
            ));
        }
        cur.source = s.to_string();
    }
    if let Some(b) = body.get("allowRegistration").and_then(Value::as_bool) {
        cur.allow_registration = b;
    }
    if let Some(b) = body.get("autoApproveRegistration").and_then(Value::as_bool) {
        cur.auto_approve_registration = b;
    }
    if let Some(v) = body.get("packCacheMaxGb") {
        let n = v.as_u64().ok_or_else(|| {
            AppError::BadRequest("packCacheMaxGb 须为 0..=16384 的非负整数".to_string())
        })?;
        if n > 16_384 {
            return Err(AppError::BadRequest(
                "packCacheMaxGb 上限为 16384 GiB（0 表示不限制）".to_string(),
            ));
        }
        cur.pack_cache_max_gb = n as u32;
        if body.get("packCacheQuotaMode").is_none() {
            cur.pack_cache_quota_mode = if n > 0 {
                "manual".to_string()
            } else {
                "auto".to_string()
            };
        }
    }
    if let Some(m) = body.get("packCacheQuotaMode").and_then(Value::as_str) {
        let parsed = PackCacheQuotaMode::parse_str(m).map_err(|_| {
            AppError::BadRequest(
                "packCacheQuotaMode 仅支持 auto / manual / unlimited".to_string(),
            )
        })?;
        cur.pack_cache_quota_mode = parsed.as_str().to_string();
        if parsed != PackCacheQuotaMode::Manual {
            cur.pack_cache_max_gb = 0;
        }
    }
    if cur.auto_start && cur.default_profile.is_empty() {
        return Err(AppError::BadRequest("开启自动启动前须先选择默认配置".to_string()));
    }
    if let Some(ds_val) = body.get("defaultSampling") {
        if ds_val.is_null() {
            state
                .db
                .set_global_default_sampling(&DefaultSamplingConfig::default())?;
        } else {
            let parsed: DefaultSamplingConfig = serde_json::from_value(ds_val.clone())
                .map_err(|e| AppError::BadRequest(format!("defaultSampling 参数格式无效: {e}")))?;
            state.db.set_global_default_sampling(&parsed)?;
        }
    }
    state.db.save_settings(&cur)?;
    state.db.write_audit(
        Some(&p.user_id),
        &p.username,
        "settings.update",
        "main",
        &json!({
            "autoStart": cur.auto_start,
            "allowRegistration": cur.allow_registration,
            "packCacheMaxGb": cur.pack_cache_max_gb,
            "packCacheQuotaMode": cur.normalized_quota_mode(),
            "defaultSamplingUpdated": body.get("defaultSampling").is_some(),
        }),
        &p.peer_ip.to_string(),
    );
    let default_sampling = state.db.get_global_default_sampling()?;
    let active_pack_dir = state
        .supervisor
        .effective_profile()
        .map(|prof| prof.rt_config.pack_cache_dir)
        .filter(|s| !s.trim().is_empty());
    let resolved_roots = resolve_model_roots(&cur, active_pack_dir.as_deref());
    let (gpu_count, min_mib) = state.hw.host_gpu_summary();
    Ok(json_no_store(
        StatusCode::OK,
        json!({
            "modelRoot": cur.model_root,
            "cacheRoot": cur.cache_root,
            "defaultProfile": cur.default_profile,
            "defaultChatProfile": cur.default_chat_profile,
            "autoStart": cur.auto_start,
            "source": cur.source,
            "allowRegistration": cur.allow_registration,
            "autoApproveRegistration": cur.auto_approve_registration,
            "packCacheMaxGb": cur.pack_cache_max_gb,
            "packCacheQuotaMode": cur.normalized_quota_mode(),
            "defaultSampling": default_sampling,
            "resolvedRoots": resolved_roots,
            "hostGpuCount": gpu_count,
            "hostGpuTotalMiB": min_mib,
            "version": state.cfg.version,
        }),
    ))
}

// ============================================================================
// /v1/* API Gateway
// ============================================================================

async fn v1_gateway_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    AxumPath(sub_path): AxumPath<String>,
    req: Request,
) -> AppResult<Response> {
    let is_anthropic = is_anthropic_v1_route(&sub_path);
    let client_ip = effective_peer_ip(&state, req.headers(), peer_ip);
    if !state.auth.is_network_allowed(client_ip) {
        let err = AppError::forbidden("ip_blocked", "当前地址不在允许网段内");
        return if is_anthropic {
            Ok(anthropic_error_response(&err))
        } else {
            Err(err)
        };
    }
    let method = req.method().clone();
    let query = req.uri().query().map(str::to_string);
    let headers = req.headers().clone();
    let body_bytes = match axum::body::to_bytes(req.into_body(), 64 * 1024 * 1024).await {
        Ok(b) => b,
        Err(_) => {
            let err = AppError::PayloadTooLarge("请求体超过 64 MiB 限制".to_string());
            return if is_anthropic {
                Ok(anthropic_error_response(&err))
            } else {
                Err(err)
            };
        }
    };

    proxy_v1_gateway(
        &state.cfg,
        Arc::clone(&state.db),
        &state.auth,
        &state.streaming_http,
        method,
        &sub_path,
        query.as_deref(),
        headers,
        body_bytes,
    )
    .await
}

fn has_proxy_forwarding_headers(headers: &HeaderMap) -> bool {
    headers.contains_key("x-forwarded-for")
        || headers.contains_key("x-real-ip")
        || headers.contains_key("forwarded")
}

fn is_strict_internal_loopback(state: &AppState, headers: &HeaderMap, peer_ip: IpAddr) -> bool {
    !has_proxy_forwarding_headers(headers)
        && is_loopback_ip(peer_ip)
        && is_loopback_ip(effective_peer_ip(state, headers, peer_ip))
}

/// Loopback-only internal Workbench DSH proxy (`/internal/dsh-v1/*`).
/// Strictly rejects non-loopback socket peers, forwarded/proxied requests, and invalid tokens.
async fn internal_dsh_v1_handler(
    State(state): State<Arc<AppState>>,
    PeerIp(peer_ip): PeerIp,
    AxumPath(sub_path): AxumPath<String>,
    req: Request,
) -> AppResult<Response> {
    let is_anthropic = is_anthropic_v1_route(&sub_path);
    if !is_strict_internal_loopback(&state, req.headers(), peer_ip) {
        let err = AppError::forbidden(
            "loopback_only",
            "内部工作台代理仅允许本机回环访问",
        );
        return if is_anthropic {
            Ok(anthropic_error_response(&err))
        } else {
            Err(err)
        };
    }

    let raw_token = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| {
            let trimmed = s.trim();
            if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
                Some(trimmed[7..].trim())
            } else {
                None
            }
        })
        .or_else(|| {
            req.headers()
                .get("x-api-key")
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
        })
        .unwrap_or("");

    let Some(identity) = state.dsh_pool.verify_proxy_token(raw_token) else {
        let err = AppError::Unauthorized("无效的工作台内部代理令牌".to_string());
        return if is_anthropic {
            Ok(anthropic_error_response(&err))
        } else {
            Err(err)
        };
    };

    let method = req.method().clone();
    let query = req.uri().query().map(str::to_string);
    let headers = req.headers().clone();
    let body_bytes = match axum::body::to_bytes(req.into_body(), 64 * 1024 * 1024).await {
        Ok(b) => b,
        Err(_) => {
            let err = AppError::PayloadTooLarge("请求体超过 64 MiB 限制".to_string());
            return if is_anthropic {
                Ok(anthropic_error_response(&err))
            } else {
                Err(err)
            };
        }
    };

    proxy_internal_dsh_v1(
        &state.cfg,
        Arc::clone(&state.db),
        &state.streaming_http,
        identity,
        method,
        &sub_path,
        query.as_deref(),
        headers,
        body_bytes,
    )
    .await
}

// ============================================================================
// Brand Assets & Static Web Dist Serving (`/console-assets/*` + SPA Fallback)
// ============================================================================

fn read_contained_file(root: &Path, rel: &Path) -> Option<(PathBuf, Vec<u8>)> {
    if rel
        .components()
        .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
    {
        return None;
    }
    let canon_root = fs::canonicalize(root).ok()?;
    let canon_file = fs::canonicalize(root.join(rel)).ok()?;
    if canon_file.starts_with(&canon_root) && canon_file.is_file() {
        let bytes = fs::read(&canon_file).ok()?;
        Some((canon_file, bytes))
    } else {
        None
    }
}

fn brand_response(bytes: Vec<u8>, mime: &str, cache_ctrl: &'static str) -> Response {
    let mut resp = Response::new(Body::from(bytes));
    *resp.status_mut() = StatusCode::OK;
    if let Ok(ct) = HeaderValue::from_str(mime) {
        resp.headers_mut().insert(header::CONTENT_TYPE, ct);
    }
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static(cache_ctrl));
    resp.headers_mut().insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    resp
}

fn try_read_brand_disk(state: &AppState, rel_path: &Path) -> Option<Response> {
    let search_dirs = [
        state.cfg.web_dist_dir.join("brand"),
        PathBuf::from("/opt/sm75-workbench/console/branding"),
    ];
    for dir in &search_dirs {
        if let Some((canon, bytes)) = read_contained_file(dir, rel_path) {
            let mime = mime_guess::from_path(&canon)
                .first_or_octet_stream()
                .to_string();
            return Some(brand_response(bytes, &mime, "public, max-age=3600"));
        }
    }
    None
}

fn serve_brand_file(state: &AppState, rel_str: &str) -> Response {
    let rel_clean = rel_str.trim_start_matches('/');
    if rel_clean.is_empty() {
        return (StatusCode::NOT_FOUND, "Brand Asset Not Found").into_response();
    }
    let rel_path = Path::new(rel_clean);
    if rel_path
        .components()
        .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
    {
        return (StatusCode::FORBIDDEN, "Forbidden").into_response();
    }

    if let Some(resp) = try_read_brand_disk(state, rel_path) {
        return resp;
    }

    if rel_clean == "favicon.ico" {
        if let Some(resp) = try_read_brand_disk(state, Path::new("favicon.svg")) {
            return resp;
        }
    }

    if rel_clean == "favicon.svg" || rel_clean == "favicon.ico" {
        return brand_response(
            OFFICIAL_BRAND_FAVICON_SVG.as_bytes().to_vec(),
            "image/svg+xml",
            "public, max-age=3600",
        );
    }
    (StatusCode::NOT_FOUND, "Brand Asset Not Found").into_response()
}

async fn brand_asset_handler(
    State(state): State<Arc<AppState>>,
    AxumPath(path): AxumPath<String>,
) -> Response {
    serve_brand_file(&state, &path)
}

async fn favicon_handler(State(state): State<Arc<AppState>>, uri: Uri) -> Response {
    let rel = if uri.path().ends_with(".ico") {
        "favicon.ico"
    } else {
        "favicon.svg"
    };
    serve_brand_file(&state, rel)
}

async fn static_web_dist_handler(
    State(state): State<Arc<AppState>>,
    method: Method,
    uri: Uri,
) -> Response {
    let path = uri.path();
    // Never catch API, gateway, DSH, root safety-net, or brand paths with SPA `200 text/html`
    if path == "/console-api"
        || path.starts_with("/console-api/")
        || path == "/v1"
        || path.starts_with("/v1/")
        || path == "/internal"
        || path.starts_with("/internal/")
        || path == "/dsh"
        || path.starts_with("/dsh/")
        || path == "/bench-app"
        || path.starts_with("/bench-app/")
        || path == "/api"
        || path.starts_with("/api/")
        || path == "/plugins"
        || path.starts_with("/plugins/")
        || path == "/assets"
        || path.starts_with("/assets/")
        || path == "/open-in-app"
        || path.starts_with("/open-in-app/")
        || path == "/brand"
        || path.starts_with("/brand/")
    {
        return AppError::NotFound("接口不存在".to_string()).into_response();
    }
    if method != Method::GET && method != Method::HEAD {
        return (StatusCode::METHOD_NOT_ALLOWED, "Method Not Allowed").into_response();
    }

    let dist_dir = &state.cfg.web_dist_dir;
    let rel = path.trim_start_matches('/');
    let is_console_asset = path.starts_with("/console-assets/");

    if !rel.is_empty() {
        let rel_path = Path::new(rel);
        if rel_path
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
        {
            return (StatusCode::FORBIDDEN, "Forbidden").into_response();
        }
        if let Some((canon_file, bytes)) = read_contained_file(dist_dir, rel_path) {
            let mime = mime_guess::from_path(&canon_file)
                .first_or_octet_stream()
                .to_string();
            let cache_ctrl = if is_console_asset {
                "public, max-age=31536000, immutable"
            } else if rel.ends_with(".html") {
                "no-cache"
            } else {
                "public, max-age=3600"
            };
            let mut resp = Response::new(Body::from(bytes));
            *resp.status_mut() = StatusCode::OK;
            if let Ok(ct) = HeaderValue::from_str(&mime) {
                resp.headers_mut().insert(header::CONTENT_TYPE, ct);
            }
            resp.headers_mut()
                .insert(header::CACHE_CONTROL, HeaderValue::from_static(cache_ctrl));
            return resp;
        }
        if is_console_asset {
            return (StatusCode::NOT_FOUND, "Console Asset Not Found").into_response();
        }
    }

    // SPA fallback to index.html with Cache-Control: no-cache
    let index_path = dist_dir.join("index.html");
    let html_bytes = fs::read(&index_path).unwrap_or_else(|_| {
        b"<!doctype html><html><head><meta charset=\"utf-8\"><title>SM75 Console</title></head><body><div id=\"root\">SM75 Console API Ready</div></body></html>".to_vec()
    });
    let mut resp = Response::new(Body::from(html_bytes));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/html; charset=utf-8"),
    );
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_speedtest_single_run_filter_and_csv_export_with_integer_id() {
        let records = vec![
            json!({
                "id": 1735000000000i64,
                "runId": "run-uuid-alpha",
                "createdAt": 1735000000000i64,
                "model": "Qwen4-35B-A3B-NVFP4",
                "notes": "=SUM(A1)",
                "cells": [{
                    "promptLength": 4096,
                    "concurrency": 4,
                    "okCount": 4,
                    "totalCount": 4,
                    "promptTokens": 4096.0,
                    "cachedTokens": 1024.0,
                    "ttftMs": 88.5,
                    "prefillSpeed": 3120.25,
                    "decodeSpeed": 62.4,
                    "aggregateDecodeSpeed": 249.6,
                    "itlMeanMs": 16.03,
                    "itlP99Ms": 22.8,
                    "totalTimeMs": 2150.75
                }]
            }),
            json!({
                "id": "st-legacy-2",
                "createdAt": 1735000001000i64,
                "model": "Qwen38-27B",
                "notes": "legacy",
                "results": [{
                    "promptLength": 1024,
                    "concurrency": 1,
                    "ttftMs": 45.0,
                    "prefillTps": 2800.0,
                    "decodeTps": 70.0,
                    "tpotMs": 14.28,
                    "e2eMs": 1500.0
                }]
            }),
        ];

        // Match integer `id` by decimal string
        let matched_int =
            filter_speedtest_records_by_id(records.clone(), Some("1735000000000"));
        assert_eq!(matched_int.len(), 1);
        assert_eq!(matched_int[0]["id"], 1735000000000i64);

        // Match by `runId`
        let matched_run_id =
            filter_speedtest_records_by_id(records.clone(), Some("run-uuid-alpha"));
        assert_eq!(matched_run_id.len(), 1);

        // Match string `id`
        let matched_str = filter_speedtest_records_by_id(records.clone(), Some("st-legacy-2"));
        assert_eq!(matched_str.len(), 1);

        // CSV export populates integer id, itlMeanMs, itlP99Ms, totalTimeMs, cacheHitPct, okCount, totalCount,
        // and neutralizes formula injection in `notes`.
        let csv = speedtest_records_to_csv(&matched_int);
        assert!(csv.starts_with('\u{FEFF}'));
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(
            lines[0],
            "\u{FEFF}id,createdAt,model,promptLength,concurrency,ttftMs,prefillSpeed,decodeSpeed,aggregateDecodeSpeed,itlMeanMs,itlP99Ms,totalTimeMs,cacheHitPct,okCount,totalCount,note"
        );
        assert!(lines[1].contains("\"1735000000000\""));
        assert!(lines[1].contains("\"3120.25\""));
        assert!(lines[1].contains("\"62.40\""));
        assert!(lines[1].contains("\"249.60\""));
        assert!(lines[1].contains("\"16.03\""));
        assert!(lines[1].contains("\"22.80\""));
        assert!(lines[1].contains("\"2150.75\""));
        assert!(lines[1].contains("\"25.00\""));
        assert!(lines[1].contains("\"4\",\"4\""));
        assert!(lines[1].contains("\"'=SUM(A1)\""));

        // Legacy fallback fields (`tpotMs`, `e2eMs`, `prefillTps`, `decodeTps`) still serialize
        let csv_legacy = speedtest_records_to_csv(&matched_str);
        assert!(csv_legacy.contains("\"st-legacy-2\""));
        assert!(csv_legacy.contains("\"14.28\""));
        assert!(csv_legacy.contains("\"1500.00\""));
    }

    #[test]
    fn test_runtime_config_info_fallback_populates_tuning_fields() {
        let rt_cfg = recommended_rt_config("qwen4", "long", 4, Some(16_384));
        let prof = ProfileRecord {
            id: "qwen4-35b-a3b-long".to_string(),
            name: "Qwen4 Long".to_string(),
            is_builtin: true,
            is_personal: false,
            owner_id: None,
            model_family: "qwen4_exp".to_string(),
            format: "nvfp4".to_string(),
            engine_runtime: "sm75-rt".to_string(),
            rt_config: rt_cfg,
            updated_at: 0,
        };
        let hw = hardware_profile_from_summary(4, Some(16_384), false, Some(64.0));
        let info = build_runtime_config_info_fallback(&prof, &hw, 8000, None);
        assert_eq!(info["preset"], "4xt10-peak");
        assert!(!info["configFingerprint"].as_str().unwrap_or("").is_empty());
        assert_eq!(info["prefillArRoute"], "host_pinned_pipelined");
        assert_eq!(info["p2pDmaMode"], "auto");
        assert_eq!(info["prefillChunk"], "12288");
        assert_eq!(info["prefillWsMb"], "800");
    }

    #[test]
    fn test_enrich_dsh_workers_attaches_workspace_and_masks_port_for_non_admin() {
        let workers = vec![WorkerSummary {
            user_id: "uid-alice".to_string(),
            workspace_id: "ws-1".to_string(),
            port: 31001,
            role: "admin".to_string(),
            owns_host: true,
            ready: true,
            started_at_ms: 1000,
            last_active_ms: 2000,
        }];
        let users = vec![UserRow {
            id: "uid-alice".to_string(),
            username: "alice".to_string(),
            display_name: "Alice Chen".to_string(),
            password_hash: String::new(),
            hash_algo: "argon2id".to_string(),
            scrypt_salt: None,
            role: "admin".to_string(),
            status: "active".to_string(),
            created_at: 0,
            updated_at: 0,
            last_login_at: None,
        }];
        let workspaces = vec![WorkspaceRow {
            id: "ws-1".to_string(),
            name: "Alice 个人工作区".to_string(),
            description: "主力研发环境".to_string(),
            owner_id: "uid-alice".to_string(),
            is_personal: true,
            member_role: Some("owner".to_string()),
            created_at: 0,
            updated_at: 0,
        }];

        let enriched_admin =
            enrich_dsh_workers(workers.clone(), &users, &workspaces, None, true);
        assert_eq!(enriched_admin.len(), 1);
        assert_eq!(enriched_admin[0]["userId"], "uid-alice");
        assert_eq!(enriched_admin[0]["username"], "alice");
        assert_eq!(enriched_admin[0]["displayName"], "Alice Chen");
        assert_eq!(enriched_admin[0]["workspaceName"], "Alice 个人工作区");
        assert_eq!(enriched_admin[0]["workspaceDescription"], "主力研发环境");
        assert_eq!(enriched_admin[0]["isPersonal"], true);
        assert_eq!(enriched_admin[0]["port"], 31001);

        let enriched_user = enrich_dsh_workers(workers, &users, &workspaces, None, false);
        assert_eq!(enriched_user.len(), 1);
        assert_eq!(enriched_user[0]["workspaceName"], "Alice 个人工作区");
        assert!(enriched_user[0]["port"].is_null());
    }

    #[test]
    fn test_parse_skill_frontmatter_and_mcp_id_validation() {
        let md = "---\nname: \"SQL Analyst\"\ndescription: 'Writes DuckDB queries'\n---\n# Body\n";
        let (name, desc) = parse_skill_frontmatter("sql-analyst", md);
        assert_eq!(name, "SQL Analyst");
        assert_eq!(desc, "Writes DuckDB queries");

        let (fallback_name, fallback_desc) =
            parse_skill_frontmatter("plain-skill", "# Plain markdown without frontmatter\n");
        assert_eq!(fallback_name, "plain-skill");
        assert_eq!(fallback_desc, "");

        assert!(validate_mcp_server_id("my_server-1.0").is_ok());
        for bad in ["", ".", "..", "../evil", "a/b", "has space", "__proto__"] {
            assert!(validate_mcp_server_id(bad).is_err(), "should reject {bad}");
        }
    }

    #[test]
    fn test_rewrite_speedtest_html_v350_exact_transforms() {
        let sample = r#"<!doctype html><html><head><title>SpeedTest</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/html2canvas@1.4.1/dist/html2canvas.min.js"></script>
</head><body><script>
const BACKEND_BASE = '';
fetch('http://127.0.0.1:18000/api/port');
fetch('/api/models', {});
backendUrlInput.value = `ws://${host}:${port}`;
let d_openai_apiUrl = 'http://localhost:11434/v1/chat/completions';
let d_openai_modelName = 'qwen2.5';
let d_api_key = '';
</script></body></html>"#;

        let out = rewrite_speedtest_html(
            sample,
            8000,
            Some("Qwen4-35B-A3B-NVFP4"),
            Some("4x Tesla T10 16GB"),
            Some("NVFP4"),
            "console.log('frame');",
            Some("console.log('bridge');"),
        );
        assert!(out.contains("const BACKEND_BASE = '/bench-app/speedtest';"));
        assert!(out.contains("fetch('/bench-app/speedtest/api/port')"));
        assert!(out.contains("fetch('/bench-app/speedtest/api/models'"));
        assert!(out.contains(
            "backendUrlInput.value = `${location.protocol === \"https:\" ? \"wss\" : \"ws\"}://${location.host}/bench-app/speedtest`;"
        ));
        assert!(out.contains("/bench-app/speedtest/vendor/chart.umd.min.js"));
        assert!(out.contains("/bench-app/speedtest/vendor/html2canvas.min.js"));
        assert!(out.contains("let d_openai_apiUrl = 'http://127.0.0.1:8000/v1/chat/completions';"));
        assert!(out.contains("let d_openai_modelName = \"Qwen4-35B-A3B-NVFP4\";"));
        assert!(out.contains("let d_api_key = 'sm75-managed';"));
        assert!(out.contains("window.__SM75_SPEEDTEST_META__ = "));
        assert!(out.contains("4x Tesla T10 16GB"));
        assert!(out.contains("data-sm75-frame-appearance"));
        assert!(out.contains("data-sm75-history-bridge"));
    }

    #[test]
    fn test_inspect_pack_cache_dir_groups_and_stale_temps() {
        let dir = std::env::temp_dir().join(format!("sm75-pack-api-test-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("rank0-aaaaaaaaaaaaaaaa.sm75pack"), vec![0u8; 2048]).unwrap();
        fs::write(dir.join("rank1-aaaaaaaaaaaaaaaa.sm75pack"), vec![0u8; 2048]).unwrap();
        fs::write(dir.join("rank0-aaaaaaaaaaaaaaaa.mtp.sm75pack"), vec![0u8; 256]).unwrap();
        fs::write(dir.join("rank0-bbbbbbbbbbbbbbbb.sm75pack"), vec![0u8; 1024]).unwrap();
        fs::write(
            dir.join("rank0-cccccccccccccccc.sm75pack.tmp-999999-1700000000"),
            vec![0u8; 512],
        )
        .unwrap();
        fs::write(dir.join("rank0-dddddddddddddddd.sm75pack.lock"), b"").unwrap();

        let sum = inspect_pack_cache_dir(
            &dir,
            0,
            Some("aaaaaaaaaaaaaaaa"),
            Some("qwen4"),
            Some("nvfp4"),
            false,
        );
        assert_eq!(sum.max_gb, 0);
        assert_eq!(sum.quota_mode, "auto");
        assert_eq!(sum.orphan_lock_count, 1);
        assert_eq!(sum.total_pack_bytes, 5376);
        assert_eq!(sum.stale_tmp_bytes, 512);
        assert_eq!(sum.total_bytes, 5888);
        assert_eq!(sum.groups.len(), 2);
        assert_eq!(sum.groups[0].fingerprint_short, "aaaaaaaaaaaaaaaa");
        assert!(sum.groups[0].in_use);
        assert!(sum.groups[0].has_mtp_sidecar);
        assert_eq!(sum.groups[0].rank_count, 2);
        assert_eq!(sum.groups[0].arch.as_deref(), Some("qwen4"));
        assert_eq!(sum.groups[0].quant.as_deref(), Some("nvfp4"));
        assert_eq!(sum.groups[1].fingerprint_short, "bbbbbbbbbbbbbbbb");
        assert!(!sum.groups[1].in_use);
        assert!(!sum.groups[1].has_mtp_sidecar);
        assert_eq!(sum.stale_temps.len(), 1);
        assert!(!sum.stale_temps[0].locked);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_conversation_sampling_validation_and_speedtest_sort_ts() {
        // Valid sampling object with extra allowed fields passes
        assert!(validate_conversation_sampling(&json!({
            "temperature": 0.7,
            "top_p": 0.9,
            "max_tokens": 4096,
            "seed": 42,
            "reasoning_effort": "high",
            "preserve_thinking": true,
            "stop": ["</s>"]
        }))
        .is_ok());
        assert!(validate_conversation_sampling(&json!({})).is_ok());
        assert!(validate_conversation_sampling(&Value::Null).is_ok());

        // Out-of-range or wrong-typed sampling values fail with 400
        assert!(validate_conversation_sampling(&json!({ "temperature": 2.5 })).is_err());
        assert!(validate_conversation_sampling(&json!({ "top_p": 0.0 })).is_err());
        assert!(validate_conversation_sampling(&json!({ "temperature": "hot" })).is_err());
        assert!(validate_conversation_sampling(&json!(["invalid"])).is_err());

        // String `timestamp` must not suppress numeric `id` in speedtest history sorting
        let with_str_ts = json!({
            "id": 1735000009000i64,
            "timestamp": "2026-12-28 10:00:00 UTC"
        });
        assert_eq!(speedtest_record_sort_ts(&with_str_ts), 1735000009000i64);
        let with_created = json!({
            "id": 1735000001000i64,
            "createdAt": 1735000005000i64,
            "timestamp": "2026-12-28 10:00:00 UTC"
        });
        assert_eq!(speedtest_record_sort_ts(&with_created), 1735000005000i64);
    }

    #[test]
    fn test_beta9_dsh_version_pin_and_console_version() {
        assert_eq!(DSH_HARNESS_VERSION, "0.4.0-rc.2");
        assert_eq!(CONSOLE_VERSION, "0.2.2");
    }

    #[test]
    fn test_beta10_precision_mode_partial_patch_merge() {
        // 1. Patch sets precision_mode="fp16_quality" without sub-fields -> strips stale int8/w8a16.
        let mut base_int8 = RtConfig::default();
        base_int8.model_path = "/models/Qwen4-35B-A3B-NVFP4".to_string();
        base_int8.precision_mode = "int8_speed".to_string();
        base_int8.dense_quant = "int8-group128".to_string();
        base_int8.lm_head_quant = "w8a16".to_string();

        let mut merged1 = serde_json::to_value(&base_int8).unwrap();
        apply_rt_config_partial_patch(&mut merged1, &json!({ "precision_mode": "fp16_quality" }));
        let cfg1: RtConfig = serde_json::from_value(merged1).unwrap();
        let norm1 = normalize_and_validate_rt_config(&cfg1, None).unwrap();
        assert_eq!(norm1.precision_mode, "fp16_quality");
        assert_eq!(norm1.dense_quant, "fp16");
        assert_eq!(norm1.lm_head_quant, "fp16");

        // 2. Patch sets precision_mode="int8_speed" on fp16 base -> expands cleanly.
        let mut merged2 = serde_json::to_value(&norm1).unwrap();
        apply_rt_config_partial_patch(&mut merged2, &json!({ "precision_mode": "int8_speed" }));
        let cfg2: RtConfig = serde_json::from_value(merged2).unwrap();
        let norm2 = normalize_and_validate_rt_config(&cfg2, None).unwrap();
        assert_eq!(norm2.precision_mode, "int8_speed");
        assert_eq!(norm2.dense_quant, "int8-group128");
        assert_eq!(norm2.lm_head_quant, "w8a16");

        // 3. Patch sets only dense_quant="w8a16" without precision_mode -> clears precision_mode & re-infers custom.
        let mut merged3 = serde_json::to_value(&norm1).unwrap();
        apply_rt_config_partial_patch(&mut merged3, &json!({ "dense_quant": "w8a16" }));
        let cfg3: RtConfig = serde_json::from_value(merged3).unwrap();
        let norm3 = normalize_and_validate_rt_config(&cfg3, None).unwrap();
        assert_eq!(norm3.precision_mode, "custom");
        assert_eq!(norm3.dense_quant, "w8a16");
        assert_eq!(norm3.lm_head_quant, "fp16");

        // 4. Patch sets precision_mode="custom" + unrelated field -> preserves existing dense_quant & lm_head_quant!
        let mut merged4 = serde_json::to_value(&norm3).unwrap();
        apply_rt_config_partial_patch(
            &mut merged4,
            &json!({ "precision_mode": "custom", "max_model_len": 32768 }),
        );
        let cfg4: RtConfig = serde_json::from_value(merged4).unwrap();
        let norm4 = normalize_and_validate_rt_config(&cfg4, None).unwrap();
        assert_eq!(norm4.precision_mode, "custom");
        assert_eq!(norm4.dense_quant, "w8a16");
        assert_eq!(norm4.lm_head_quant, "fp16");
        assert_eq!(norm4.max_model_len, 32768);
    }

    #[test]
    fn test_internal_dsh_v1_strict_loopback_blocks_forwarded_headers() {
        let tmp = std::env::temp_dir().join(format!("sm75-loopback-guard-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let cfg = ConsoleConfig {
            root_dir: tmp.clone(),
            trusted_proxies: vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
            ..ConsoleConfig::default()
        };
        let state = AppState::initialize(cfg).expect("init AppState");

        let loopback = IpAddr::V4(Ipv4Addr::LOCALHOST);
        let external = IpAddr::V4(Ipv4Addr::new(203, 0, 113, 10));

        // Direct loopback without forwarding headers passes
        let clean = HeaderMap::new();
        assert!(is_strict_internal_loopback(&state, &clean, loopback));
        assert!(!is_strict_internal_loopback(&state, &clean, external));

        // Any proxy forwarding header is strictly rejected even from 127.0.0.1
        for (hdr, val) in [
            ("x-forwarded-for", "203.0.113.10"),
            ("x-forwarded-for", "127.0.0.1"),
            ("x-real-ip", "127.0.0.1"),
            ("forwarded", "for=127.0.0.1"),
        ] {
            let mut h = HeaderMap::new();
            h.insert(
                HeaderName::from_bytes(hdr.as_bytes()).unwrap(),
                HeaderValue::from_str(val).unwrap(),
            );
            assert!(has_proxy_forwarding_headers(&h));
            assert!(
                !is_strict_internal_loopback(&state, &h, loopback),
                "expected loopback guard to reject {hdr}: {val}"
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
