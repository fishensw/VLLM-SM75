use crate::config::{
    now_ms, random_token_b64url, set_private_dir_perms, set_private_file_perms, sha256_hex,
    truncate_utf8_tail_in_place, validate_safe_slug, AppError, AppResult, ConsoleConfig,
};
use axum::body::Body;
use axum::extract::ws::{Message as AxumMsg, WebSocket, WebSocketUpgrade};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use futures::{SinkExt, StreamExt};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::TcpListener;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::net::TcpStream;
use tokio::process::{Child, Command};
use tokio::sync::{oneshot, Mutex as AsyncMutex, Semaphore};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::{
    HeaderName as TungHeaderName, HeaderValue as TungHeaderValue,
};
use tokio_tungstenite::tungstenite::Message as TungMsg;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};
use uuid::Uuid;

const MAX_REWRITTEN_HTML_BYTES: usize = 16 * 1024 * 1024;
const LAZY_HEALTH_CHECK_INTERVAL_MS: i64 = 2_000;

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct WorkerKey {
    pub user_id: String,
    pub workspace_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DshModelInfo {
    pub model: String,
    pub arch: String,
    pub allow_image: bool,
    pub context_window: Option<u64>,
}

/// Alias for callers referencing `DshModelSync` alongside `DshModelInfo`.
pub type DshModelSync = DshModelInfo;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerSummary {
    pub user_id: String,
    pub workspace_id: String,
    pub port: u16,
    pub role: String,
    pub owns_host: bool,
    pub ready: bool,
    pub started_at_ms: i64,
    pub last_active_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DshProxyIdentity {
    pub user_id: String,
    pub workspace_id: String,
    pub role: String,
}

#[derive(Debug, Clone)]
pub struct WorkerEndpoint {
    pub key: WorkerKey,
    pub port: u16,
    pub cookie: String,
    pub control_key: String,
    pub bootstrap_token: Option<String>,
}

struct ManagedWorker {
    key: WorkerKey,
    port: u16,
    role: String,
    control_key: String,
    proxy_token: String,
    cookie: String,
    bootstrap_token: Option<String>,
    synced_model: DshModelInfo,
    started_at_ms: i64,
    last_active_ms: Arc<AtomicI64>,
    last_health_check_ms: Arc<AtomicI64>,
    prewarmed_only: Arc<AtomicBool>,
    child: Child,
    log_path: PathBuf,
    ready: bool,
}

#[derive(Clone)]
struct WarmWorkerEntry {
    endpoint: WorkerEndpoint,
    synced_model: DshModelInfo,
    ready: bool,
    last_active_ms: Arc<AtomicI64>,
    last_health_check_ms: Arc<AtomicI64>,
    prewarmed_only: Arc<AtomicBool>,
}

pub struct DshWorkerPool {
    cfg: ConsoleConfig,
    workers: AsyncMutex<HashMap<WorkerKey, ManagedWorker>>,
    /// Lock-free-friendly synchronous cache of warm worker endpoints for sub-microsecond
    /// readiness checks and hot static `/assets/*` proxy fast-paths.
    warm_cache: parking_lot::RwLock<HashMap<WorkerKey, WarmWorkerEntry>>,
    spawn_locks: parking_lot::Mutex<HashMap<WorkerKey, Arc<AsyncMutex<()>>>>,
    /// Serializes speculative pre-warms (1 permit) so background pre-warming never causes
    /// CPU storms while real user requests bypass it and coalesce on `spawn_locks[key]`.
    prewarm_sem: Arc<Semaphore>,
    /// Monotonic invalidation epoch per `user_id` incremented on `stop_user_workers` so an
    /// in-flight pre-warm/spawn can never re-insert a worker for a disabled/logged-out user.
    user_epochs: parking_lot::Mutex<HashMap<String, u64>>,
    /// In-memory map of SHA-256(proxy_token) -> authenticated DSH worker identity for `/internal/dsh-v1/*`.
    proxy_tokens: parking_lot::RwLock<HashMap<String, DshProxyIdentity>>,
    http: reqwest::Client,
    /// Short-timeout client strictly for local health/ready/token/activity probes.
    no_redirect_http: reqwest::Client,
    /// Dedicated streaming client with NO total timeout so long-lived SSE (`/plugins/events`)
    /// and streaming agent responses are never killed at 5s (Contract C-601 Fix #4).
    streaming_http: reqwest::Client,
}

impl DshWorkerPool {
    pub fn new(cfg: ConsoleConfig) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .unwrap_or_default();
        let no_redirect_http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap_or_default();
        let streaming_http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_default();
        Self {
            cfg,
            workers: AsyncMutex::new(HashMap::new()),
            warm_cache: parking_lot::RwLock::new(HashMap::new()),
            spawn_locks: parking_lot::Mutex::new(HashMap::new()),
            prewarm_sem: Arc::new(Semaphore::new(1)),
            user_epochs: parking_lot::Mutex::new(HashMap::new()),
            proxy_tokens: parking_lot::RwLock::new(HashMap::new()),
            http,
            no_redirect_http,
            streaming_http,
        }
    }

    fn insert_worker_into_maps(
        &self,
        map: &mut HashMap<WorkerKey, ManagedWorker>,
        worker: ManagedWorker,
    ) {
        let entry = WarmWorkerEntry {
            endpoint: WorkerEndpoint {
                key: worker.key.clone(),
                port: worker.port,
                cookie: worker.cookie.clone(),
                control_key: worker.control_key.clone(),
                bootstrap_token: worker.bootstrap_token.clone(),
            },
            synced_model: worker.synced_model.clone(),
            ready: worker.ready,
            last_active_ms: Arc::clone(&worker.last_active_ms),
            last_health_check_ms: Arc::clone(&worker.last_health_check_ms),
            prewarmed_only: Arc::clone(&worker.prewarmed_only),
        };
        let key = worker.key.clone();
        self.warm_cache.write().insert(key.clone(), entry);
        map.insert(key, worker);
    }

    fn remove_worker_from_maps(
        &self,
        map: &mut HashMap<WorkerKey, ManagedWorker>,
        key: &WorkerKey,
    ) -> Option<ManagedWorker> {
        self.warm_cache.write().remove(key);
        let removed = map.remove(key);
        if let Some(ref w) = removed {
            self.revoke_proxy_token(&w.proxy_token);
        }
        removed
    }

    fn sync_warm_cookie(&self, key: &WorkerKey, fresh_cookie: &str) {
        if let Some(entry) = self.warm_cache.write().get_mut(key) {
            entry.endpoint.cookie = fresh_cookie.to_string();
        }
    }

    fn sync_warm_model(&self, key: &WorkerKey, info: &DshModelInfo) {
        if let Some(entry) = self.warm_cache.write().get_mut(key) {
            entry.synced_model = info.clone();
        }
    }

    fn current_user_epoch(&self, user_id: &str) -> u64 {
        *self.user_epochs.lock().get(user_id).unwrap_or(&0)
    }

    fn bump_user_epoch(&self, user_id: &str) -> u64 {
        let mut guard = self.user_epochs.lock();
        let entry = guard.entry(user_id.to_string()).or_insert(0);
        *entry = entry.wrapping_add(1);
        *entry
    }

    async fn evict_if_dead(&self, key: &WorkerKey) {
        let mut map = self.workers.lock().await;
        let dead = map
            .get_mut(key)
            .map(|w| !matches!(w.child.try_wait(), Ok(None)))
            .unwrap_or(false);
        if dead {
            let _ = self.remove_worker_from_maps(&mut map, key);
        }
    }

    /// Loopback internal proxy base URL through `sm75-console` so 100% of Workbench LLM calls
    /// are metered into `usage_logs` with `source = 'workbench'`, `user_id`, and `workspace_id`.
    pub fn internal_dsh_v1_base_url(&self) -> String {
        format!("http://127.0.0.1:{}/internal/dsh-v1", self.cfg.port)
    }

    pub fn register_proxy_token(&self, token: &str, identity: DshProxyIdentity) {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            return;
        }
        let hash = sha256_hex(trimmed.as_bytes());
        self.proxy_tokens.write().insert(hash, identity);
    }

    pub fn revoke_proxy_token(&self, token: &str) {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            return;
        }
        let hash = sha256_hex(trimmed.as_bytes());
        self.proxy_tokens.write().remove(&hash);
    }

    pub fn verify_proxy_token(&self, token: &str) -> Option<DshProxyIdentity> {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            return None;
        }
        let hash = sha256_hex(trimmed.as_bytes());
        self.proxy_tokens.read().get(&hash).cloned()
    }

    pub fn dsh_root(&self) -> &Path {
        &self.cfg.dsh_root
    }

    /// Return validated and jail-checked `(home_dir, work_dir)` for a user's workspace,
    /// creating the directories if cold so callers (e.g. `.dsh/skills/<slug>/SKILL.md`)
    /// can safely operate even before a DSH worker is spawned.
    pub fn workspace_dirs_for(
        &self,
        user_id: &str,
        workspace_id: &str,
    ) -> AppResult<(PathBuf, PathBuf)> {
        let (home, work) =
            ensure_user_workspace_dirs(&self.cfg.dsh_root, user_id, workspace_id)?;
        let canon_root = fs::canonicalize(&self.cfg.dsh_root)
            .map_err(|e| AppError::Internal(format!("规范化 DSH 根目录失败: {e}")))?;
        let canon_home = fs::canonicalize(&home)
            .map_err(|e| AppError::Internal(format!("规范化 DSH home 目录失败: {e}")))?;
        let canon_work = fs::canonicalize(&work)
            .map_err(|e| AppError::Internal(format!("规范化 DSH workspace 目录失败: {e}")))?;
        if !canon_home.starts_with(&canon_root) || !canon_work.starts_with(&canon_root) {
            return Err(AppError::forbidden(
                "path_jail_violation",
                "工作区目录超出 DSH 根目录范围",
            ));
        }
        Ok((canon_home, canon_work))
    }

    /// Lock-free fast readiness check (`<1 µs`, zero async lock contention or syscalls).
    pub async fn is_worker_ready(&self, user_id: &str, workspace_id: &str) -> bool {
        let key = WorkerKey {
            user_id: user_id.to_string(),
            workspace_id: workspace_id.to_string(),
        };
        self.warm_cache
            .read()
            .get(&key)
            .map(|e| e.ready)
            .unwrap_or(false)
    }

    /// Fast read path for hot static `/assets/*` proxy requests without taking `spawn_locks`,
    /// touching SQLite, or issuing a `try_wait()` syscall on every asset hit.
    pub async fn get_warm_endpoint(
        &self,
        user_id: &str,
        workspace_id: &str,
    ) -> Option<WorkerEndpoint> {
        let key = WorkerKey {
            user_id: user_id.to_string(),
            workspace_id: workspace_id.to_string(),
        };
        let guard = self.warm_cache.read();
        let entry = guard.get(&key)?;
        if !entry.ready {
            return None;
        }
        entry.prewarmed_only.store(false, Ordering::Relaxed);
        entry.last_active_ms.store(now_ms(), Ordering::Relaxed);
        Some(entry.endpoint.clone())
    }

    /// Return an already-running DSH worker endpoint without spawning a new process if cold.
    pub async fn get_running_worker(
        &self,
        user_id: &str,
        workspace_id: &str,
    ) -> Option<WorkerEndpoint> {
        let key = WorkerKey {
            user_id: user_id.to_string(),
            workspace_id: workspace_id.to_string(),
        };
        let now = now_ms();
        let warm_opt = self.warm_cache.read().get(&key).cloned();
        if let Some(entry) = warm_opt {
            if entry.ready
                && now.saturating_sub(entry.last_health_check_ms.load(Ordering::Relaxed))
                    < LAZY_HEALTH_CHECK_INTERVAL_MS
            {
                entry.prewarmed_only.store(false, Ordering::Relaxed);
                entry.last_active_ms.store(now, Ordering::Relaxed);
                return Some(entry.endpoint);
            }
        }
        let mut map = self.workers.lock().await;
        if let Some(w) = map.get_mut(&key) {
            match w.child.try_wait() {
                Ok(None) => {
                    w.last_health_check_ms.store(now, Ordering::Relaxed);
                    w.last_active_ms.store(now, Ordering::Relaxed);
                    w.prewarmed_only.store(false, Ordering::Relaxed);
                    return Some(WorkerEndpoint {
                        key: w.key.clone(),
                        port: w.port,
                        cookie: w.cookie.clone(),
                        control_key: w.control_key.clone(),
                        bootstrap_token: w.bootstrap_token.clone(),
                    });
                }
                _ => {
                    let _ = self.remove_worker_from_maps(&mut map, &key);
                }
            }
        }
        None
    }

    async fn send_worker_control_request(
        &self,
        ep: &WorkerEndpoint,
        req_method: reqwest::Method,
        url: &str,
        cookie: &str,
        body: Option<&Value>,
    ) -> AppResult<reqwest::Response> {
        let mut req = self
            .http
            .request(req_method, url)
            .bearer_auth(&ep.control_key)
            .header("origin", format!("http://127.0.0.1:{}", ep.port))
            .header("referer", format!("http://127.0.0.1:{}/", ep.port));
        if !cookie.is_empty() {
            req = req.header("cookie", cookie);
        }
        if let Some(json_body) = body {
            req = req.json(json_body);
        }
        req.send()
            .await
            .map_err(|e| AppError::BadGateway(format!("DSH 控制接口连接失败: {e}")))
    }

    /// Call a JSON control endpoint on a running DSH worker (`http://127.0.0.1:{port}{path_and_query}`),
    /// attaching `Authorization: Bearer {control_key}` and the worker session `cookie`, with
    /// automatic 401 cookie recovery and clean HTTP-to-`AppError` mapping.
    pub async fn call_worker_control_json(
        &self,
        ep: &WorkerEndpoint,
        method: Method,
        path_and_query: &str,
        body: Option<Value>,
    ) -> AppResult<Value> {
        let validated = validate_dsh_proxy_path(path_and_query)?;
        let req_method = reqwest::Method::from_bytes(method.as_str().as_bytes())
            .map_err(|_| AppError::BadRequest("无效的 HTTP 方法".to_string()))?;
        let url = format!("http://127.0.0.1:{}{validated}", ep.port);

        let active_cookie = {
            let map = self.workers.lock().await;
            map.get(&ep.key)
                .map(|w| w.cookie.clone())
                .unwrap_or_else(|| ep.cookie.clone())
        };

        let mut resp = self
            .send_worker_control_request(ep, req_method.clone(), &url, &active_cookie, body.as_ref())
            .await?;

        if resp.status().as_u16() == 401 {
            if let Some(fresh_cookie) = self.recover_worker_cookie(ep).await {
                tracing::info!(
                    port = ep.port,
                    path = %validated,
                    "recovered expired DSH worker cookie; retrying control request"
                );
                resp = self
                    .send_worker_control_request(
                        ep,
                        req_method,
                        &url,
                        &fresh_cookie,
                        body.as_ref(),
                    )
                    .await?;
            }
        }

        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| AppError::BadGateway(format!("读取 DSH 控制接口响应失败: {e}")))?;

        if !status.is_success() {
            let raw_msg = serde_json::from_str::<Value>(&text)
                .ok()
                .and_then(|v| {
                    v.get("error")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                })
                .unwrap_or_else(|| format!("DSH 控制接口返回 HTTP {}", status.as_u16()));
            let msg = if ep.control_key.is_empty() {
                raw_msg
            } else {
                raw_msg.replace(&ep.control_key, "[REDACTED]")
            };
            return Err(match status.as_u16() {
                400 => AppError::BadRequest(msg),
                401 => AppError::Unauthorized(msg),
                403 => AppError::forbidden("dsh_control_forbidden", msg),
                404 => AppError::NotFound(msg),
                409 => AppError::Conflict(msg),
                413 => AppError::PayloadTooLarge(msg),
                422 => AppError::Unprocessable(msg),
                503 => AppError::ServiceUnavailable(msg),
                _ => AppError::BadGateway(msg),
            });
        }

        if text.trim().is_empty() {
            return Ok(json!({ "ok": true }));
        }
        serde_json::from_str::<Value>(&text)
            .map_err(|e| AppError::BadGateway(format!("解析 DSH 控制接口 JSON 响应失败: {e}")))
    }

    fn spawn_lock_for(&self, key: &WorkerKey) -> Arc<AsyncMutex<()>> {
        let mut locks = self.spawn_locks.lock();
        Arc::clone(
            locks
                .entry(key.clone())
                .or_insert_with(|| Arc::new(AsyncMutex::new(()))),
        )
    }

    pub async fn list_workers(&self, filter_user_id: Option<&str>) -> Vec<WorkerSummary> {
        let mut map = self.workers.lock().await;
        let mut dead = Vec::new();
        for (k, w) in map.iter_mut() {
            if let Ok(Some(_)) = w.child.try_wait() {
                dead.push(k.clone());
            }
        }
        for k in dead {
            let _ = self.remove_worker_from_maps(&mut map, &k);
        }
        map.values()
            .filter(|w| filter_user_id.map_or(true, |u| w.key.user_id == u))
            .map(|w| WorkerSummary {
                user_id: w.key.user_id.clone(),
                workspace_id: w.key.workspace_id.clone(),
                port: w.port,
                role: w.role.clone(),
                owns_host: w.role == "admin",
                ready: w.ready,
                started_at_ms: w.started_at_ms,
                last_active_ms: w.last_active_ms.load(Ordering::Relaxed),
            })
            .collect()
    }

    /// Multi-user-safe speculative pre-warming for a specific validated `(user_id, workspace_id, is_admin)`.
    /// Never shares workers across users/workspaces, serializes via `prewarm_sem`, is a no-op if already
    /// warm or spawning, and NEVER evicts an active real user's worker.
    pub async fn prewarm_worker(
        &self,
        user_id: &str,
        workspace_id: &str,
        is_admin: bool,
        model_info: &DshModelSync,
        engine_api_key: Option<&str>,
    ) -> bool {
        if !self.cfg.dsh_prewarm {
            return false;
        }
        if validate_safe_slug(user_id, "用户 ID").is_err()
            || validate_safe_slug(workspace_id, "工作区 ID").is_err()
        {
            return false;
        }
        if self.is_worker_ready(user_id, workspace_id).await {
            return false;
        }
        let Ok(_prewarm_permit) = self.prewarm_sem.acquire().await else {
            return false;
        };
        if self.is_worker_ready(user_id, workspace_id).await {
            return false;
        }

        let key = WorkerKey {
            user_id: user_id.to_string(),
            workspace_id: workspace_id.to_string(),
        };
        let key_lock = self.spawn_lock_for(&key);
        let Ok(_spawn_guard) = key_lock.try_lock() else {
            // Already spawning for this exact (user_id, workspace_id).
            return false;
        };

        let prewarm_evict_candidates: Option<Vec<(WorkerKey, i64, u16, String, String)>> = {
            let mut map = self.workers.lock().await;
            let dead: Vec<WorkerKey> = map
                .iter_mut()
                .filter_map(|(k, w)| {
                    if !matches!(w.child.try_wait(), Ok(None)) {
                        Some(k.clone())
                    } else {
                        None
                    }
                })
                .collect();
            for k in dead {
                let _ = self.remove_worker_from_maps(&mut map, &k);
            }
            if map.contains_key(&key) {
                return false;
            }
            if map.len() >= self.cfg.dsh_max_workers {
                let mut cands: Vec<(WorkerKey, i64, u16, String, String)> = map
                    .iter()
                    .filter(|(_, w)| w.prewarmed_only.load(Ordering::Relaxed))
                    .map(|(k, w)| {
                        (
                            k.clone(),
                            w.last_active_ms.load(Ordering::Relaxed),
                            w.port,
                            w.control_key.clone(),
                            w.cookie.clone(),
                        )
                    })
                    .collect();
                cands.sort_by_key(|c| c.1);
                Some(cands)
            } else {
                None
            }
        };

        if let Some(candidates) = prewarm_evict_candidates {
            let mut freed = false;
            for (cand_key, _, cand_port, cand_ctrl, cand_cookie) in candidates {
                if self.is_worker_busy(cand_port, &cand_ctrl, &cand_cookie).await {
                    continue;
                }
                let removed = {
                    let mut map = self.workers.lock().await;
                    if map.len() < self.cfg.dsh_max_workers {
                        freed = true;
                        None
                    } else {
                        let still_prewarm_only = map
                            .get(&cand_key)
                            .map(|w| w.prewarmed_only.load(Ordering::Relaxed))
                            .unwrap_or(false);
                        if still_prewarm_only {
                            self.remove_worker_from_maps(&mut map, &cand_key)
                        } else {
                            None
                        }
                    }
                };
                if let Some(mut old) = removed {
                    terminate_dsh_child(&mut old.child).await;
                    let _ = &old.log_path;
                    freed = true;
                    break;
                }
                if freed {
                    break;
                }
            }
            if !freed {
                return false;
            }
        }

        match self
            .spawn_worker_locked(
                &key,
                user_id,
                workspace_id,
                is_admin,
                model_info,
                engine_api_key.unwrap_or(""),
                true,
            )
            .await
        {
            Ok(_) => true,
            Err(err) => {
                tracing::debug!(
                    user_id = %user_id,
                    workspace_id = %workspace_id,
                    error = %err,
                    "speculative DSH worker prewarm skipped/failed"
                );
                false
            }
        }
    }

    pub async fn ensure_worker(
        &self,
        user_id: &str,
        workspace_id: &str,
        is_admin: bool,
        model_info: &DshModelInfo,
        engine_api_key: &str,
    ) -> AppResult<WorkerEndpoint> {
        validate_safe_slug(user_id, "用户 ID")?;
        validate_safe_slug(workspace_id, "工作区 ID")?;

        let key = WorkerKey {
            user_id: user_id.to_string(),
            workspace_id: workspace_id.to_string(),
        };

        // Pillar 4 lock-free fast path: check warm cache BEFORE touching `spawn_locks[key]`!
        let now = now_ms();
        let warm_opt = self.warm_cache.read().get(&key).cloned();
        if let Some(entry) = warm_opt {
            if entry.ready && entry.synced_model == *model_info {
                if now.saturating_sub(entry.last_health_check_ms.load(Ordering::Relaxed))
                    < LAZY_HEALTH_CHECK_INTERVAL_MS
                {
                    entry.prewarmed_only.store(false, Ordering::Relaxed);
                    entry.last_active_ms.store(now, Ordering::Relaxed);
                    return Ok(entry.endpoint);
                }
                // Lazy health check (>=2s elapsed): verify child process without taking `spawn_locks`.
                let mut map = self.workers.lock().await;
                if let Some(w) = map.get_mut(&key) {
                    match w.child.try_wait() {
                        Ok(None) => {
                            w.last_health_check_ms.store(now, Ordering::Relaxed);
                            w.last_active_ms.store(now, Ordering::Relaxed);
                            w.prewarmed_only.store(false, Ordering::Relaxed);
                            if w.synced_model == *model_info {
                                return Ok(WorkerEndpoint {
                                    key: w.key.clone(),
                                    port: w.port,
                                    cookie: w.cookie.clone(),
                                    control_key: w.control_key.clone(),
                                    bootstrap_token: w.bootstrap_token.clone(),
                                });
                            }
                        }
                        _ => {
                            let _ = self.remove_worker_from_maps(&mut map, &key);
                        }
                    }
                }
            }
        }

        // Slow path: serialize cold boot / model reconciliation per `(user_id, workspace_id)`
        // (real user requests bypass `prewarm_sem` and coalesce onto in-flight prewarm here).
        let key_lock = self.spawn_lock_for(&key);
        let _spawn_guard = key_lock.lock().await;

        let existing_alive: Option<(WorkerEndpoint, bool)> = {
            let mut map = self.workers.lock().await;
            if let Some(w) = map.get_mut(&key) {
                match w.child.try_wait() {
                    Ok(None) => {
                        let ts = now_ms();
                        w.last_health_check_ms.store(ts, Ordering::Relaxed);
                        w.last_active_ms.store(ts, Ordering::Relaxed);
                        w.prewarmed_only.store(false, Ordering::Relaxed);
                        let needs_reconcile = w.synced_model != *model_info;
                        Some((
                            WorkerEndpoint {
                                key: w.key.clone(),
                                port: w.port,
                                cookie: w.cookie.clone(),
                                control_key: w.control_key.clone(),
                                bootstrap_token: w.bootstrap_token.clone(),
                            },
                            needs_reconcile,
                        ))
                    }
                    _ => {
                        let _ = self.remove_worker_from_maps(&mut map, &key);
                        None
                    }
                }
            } else {
                None
            }
        };

        if let Some((mut ep, needs_reconcile)) = existing_alive {
            if needs_reconcile
                && !self
                    .is_worker_busy(ep.port, &ep.control_key, &ep.cookie)
                    .await
            {
                let _ = self
                    .push_model_update_to_worker(&ep, model_info, engine_api_key)
                    .await;
                let map = self.workers.lock().await;
                if let Some(w) = map.get(&ep.key) {
                    ep.cookie = w.cookie.clone();
                }
            }
            return Ok(ep);
        }

        let eviction_candidates: Option<Vec<(WorkerKey, u8, i64, u16, String, String)>> = {
            let map = self.workers.lock().await;
            if map.len() >= self.cfg.dsh_max_workers {
                let mut candidates: Vec<(WorkerKey, u8, i64, u16, String, String)> = map
                    .iter()
                    .map(|(k, w)| {
                        let prio = if w.prewarmed_only.load(Ordering::Relaxed) {
                            0u8
                        } else {
                            1u8
                        };
                        (
                            k.clone(),
                            prio,
                            w.last_active_ms.load(Ordering::Relaxed),
                            w.port,
                            w.control_key.clone(),
                            w.cookie.clone(),
                        )
                    })
                    .collect();
                // Always prefer evicting speculative `prewarmed_only` workers before real user workers.
                candidates.sort_by_key(|c| (c.1, c.2));
                Some(candidates)
            } else {
                None
            }
        };

        if let Some(candidates) = eviction_candidates {
            let mut evicted = false;
            for (cand_key, _, _, cand_port, cand_ctrl, cand_cookie) in candidates {
                if self.is_worker_busy(cand_port, &cand_ctrl, &cand_cookie).await {
                    continue;
                }
                let removed = {
                    let mut map = self.workers.lock().await;
                    if map.len() < self.cfg.dsh_max_workers {
                        evicted = true;
                        None
                    } else {
                        self.remove_worker_from_maps(&mut map, &cand_key)
                    }
                };
                if let Some(mut old) = removed {
                    terminate_dsh_child(&mut old.child).await;
                    let _ = &old.log_path;
                    evicted = true;
                    break;
                }
                if evicted {
                    break;
                }
            }
            if !evicted {
                return Err(AppError::ServiceUnavailable(format!(
                    "DSH 工作台实例数已达上限 ({}) 且均在执行任务，请稍后重试",
                    self.cfg.dsh_max_workers
                )));
            }
        }

        self.spawn_worker_locked(
            &key,
            user_id,
            workspace_id,
            is_admin,
            model_info,
            engine_api_key,
            false,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn spawn_worker_locked(
        &self,
        key: &WorkerKey,
        user_id: &str,
        workspace_id: &str,
        is_admin: bool,
        model_info: &DshModelInfo,
        engine_api_key: &str,
        prewarmed_only: bool,
    ) -> AppResult<WorkerEndpoint> {
        if !self.cfg.dsh_worker_script.exists() {
            return Err(AppError::ServiceUnavailable(format!(
                "未找到 DSH Worker 启动脚本: {}",
                self.cfg.dsh_worker_script.display()
            )));
        }

        let start_epoch = self.current_user_epoch(user_id);
        let boot_start = Instant::now();
        let (home_dir, work_dir) =
            ensure_user_workspace_dirs(&self.cfg.dsh_root, user_id, workspace_id)?;
        let port = pick_ephemeral_port()?;
        let control_key = Uuid::new_v4().to_string();
        let proxy_token = format!("dsh-int-{}", random_token_b64url(32));
        let role = if is_admin { "admin" } else { "user" };
        let public_base = format!("/dsh/w/{workspace_id}");
        let internal_engine_url = self.internal_dsh_v1_base_url();
        let _ = engine_api_key;
        self.register_proxy_token(
            &proxy_token,
            DshProxyIdentity {
                user_id: user_id.to_string(),
                workspace_id: workspace_id.to_string(),
                role: role.to_string(),
            },
        );
        let log_dir = self.cfg.root_dir.join("logs").join("dsh");
        let _ = fs::create_dir_all(&log_dir);
        set_private_dir_perms(&log_dir);
        let log_path = log_dir.join(format!("{user_id}-{workspace_id}.log"));
        let _ = open_private_dsh_log(&log_path);

        let compile_cache_dir = self
            .cfg
            .dsh_compile_cache_dir
            .clone()
            .filter(|p| !p.as_os_str().is_empty())
            .or_else(|| {
                std::env::var("NODE_COMPILE_CACHE")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
            });
        let compile_cache_enabled = compile_cache_dir
            .as_ref()
            .map(|p| p.is_dir())
            .unwrap_or(false);

        let mut cmd = Command::new("node");
        cmd.arg(&self.cfg.dsh_worker_script)
            .current_dir(&work_dir)
            .env_clear()
            .env("SM75_DSH_HOME", &home_dir)
            .env("SM75_DSH_WORKSPACE", &work_dir)
            .env("SM75_DSH_PORT", port.to_string())
            .env("SM75_DSH_ROLE", role)
            .env("SM75_DSH_ENGINE_URL", &internal_engine_url)
            .env("SM75_DSH_MODEL", &model_info.model)
            .env("SM75_DSH_ARCH", &model_info.arch)
            .env(
                "SM75_DSH_ALLOW_IMAGE",
                if model_info.allow_image { "1" } else { "0" },
            )
            .env("SM75_DSH_PUBLIC_BASE", &public_base)
            .env("SM75_DSH_API_KEY", &proxy_token)
            .env("SM75_WORKBENCH_CONTROL_KEY", &control_key)
            .env("DSH_HOME", &home_dir)
            .env("HOME", &work_dir)
            .env("DSH_TELEMETRY_DISABLED", "1")
            .env("OTEL_SDK_DISABLED", "1")
            .env("NO_UPDATE_NOTIFIER", "1")
            .env("npm_config_update_notifier", "false")
            .env("npm_config_offline", "true")
            .env("DO_NOT_TRACK", "1")
            .env("NODE_COMPILE_CACHE_READONLY", "1")
            .env("CUDA_VISIBLE_DEVICES", "")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        if let Some(ref cache_dir) = compile_cache_dir {
            cmd.env("NODE_COMPILE_CACHE", cache_dir);
        }

        if let Some(ctx) = model_info.context_window.filter(|&v| v > 0) {
            cmd.env("SM75_DSH_CONTEXT_LEN", ctx.to_string());
        }

        for passthrough in [
            "PATH",
            "LANG",
            "LC_ALL",
            "TZ",
            "NODE_EXTRA_CA_CERTS",
            "SM75_DSH_BASE",
        ] {
            if let Ok(val) = std::env::var(passthrough) {
                cmd.env(passthrough, val);
            }
        }

        #[cfg(unix)]
        {
            cmd.process_group(0);
            if unsafe { libc::geteuid() } == 0 {
                cmd.uid(1000).gid(1000);
            }
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                self.revoke_proxy_token(&proxy_token);
                return Err(AppError::ServiceUnavailable(format!(
                    "启动 DSH Worker 失败: {e}"
                )));
            }
        };
        let spawn_at = Instant::now();
        let spawn_ms = spawn_at.duration_since(boot_start).as_millis() as u64;

        let log_buf = Arc::new(parking_lot::Mutex::new(String::new()));
        let (token_tx, token_rx) = oneshot::channel::<String>();
        let token_tx = Arc::new(parking_lot::Mutex::new(Some(token_tx)));
        if let Some(stdout) = child.stdout.take() {
            spawn_dsh_log_collector(
                stdout,
                log_path.clone(),
                Arc::clone(&log_buf),
                Arc::clone(&token_tx),
            );
        }
        if let Some(stderr) = child.stderr.take() {
            spawn_dsh_log_collector(
                stderr,
                log_path.clone(),
                Arc::clone(&log_buf),
                Arc::clone(&token_tx),
            );
        }
        drop(token_tx);

        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        let captured_token = match tokio::time::timeout_at(deadline, token_rx).await {
            Ok(Ok(tok)) => tok,
            Ok(Err(_)) => {
                self.revoke_proxy_token(&proxy_token);
                let exit_desc = match tokio::time::timeout(Duration::from_millis(250), child.wait())
                    .await
                {
                    Ok(Ok(status)) => format!("{status}"),
                    _ => {
                        terminate_dsh_child(&mut child).await;
                        "early EOF".to_string()
                    }
                };
                return Err(AppError::ServiceUnavailable(format!(
                    "DSH Worker 在就绪前退出 ({exit_desc})"
                )));
            }
            Err(_) => {
                self.revoke_proxy_token(&proxy_token);
                terminate_dsh_child(&mut child).await;
                return Err(AppError::ServiceUnavailable(
                    "DSH Worker 启动握手或就绪超时，请检查日志".to_string(),
                ));
            }
        };
        let token_at = Instant::now();
        let token_ms = token_at.duration_since(spawn_at).as_millis() as u64;

        // Immediately exchange bootstrap token for session cookie with fast tiered backoff if listener is still settling.
        let mut cookie = String::new();
        let mut cookie_attempt = 0usize;
        while tokio::time::Instant::now() < deadline {
            if let Some(exchanged) = self.exchange_token_for_cookie(port, &captured_token).await {
                cookie = exchanged;
                break;
            }
            if let Ok(Some(status)) = child.try_wait() {
                self.revoke_proxy_token(&proxy_token);
                return Err(AppError::ServiceUnavailable(format!(
                    "DSH Worker 在就绪前退出 ({status})"
                )));
            }
            let wait = Duration::from_millis(tiered_ready_backoff_ms(cookie_attempt));
            cookie_attempt = cookie_attempt.saturating_add(1);
            tokio::time::sleep(wait).await;
        }
        let cookie_at = Instant::now();
        let cookie_ms = cookie_at.duration_since(token_at).as_millis() as u64;

        // Poll `/sm75/ready` immediately, then tiered backoff: 25ms × 8 -> 50ms × 10 -> 100ms.
        let mut ready = false;
        let ready_url = format!("http://127.0.0.1:{port}/sm75/ready");
        let mut ready_attempt = 0usize;
        while !cookie.is_empty() && tokio::time::Instant::now() < deadline {
            if let Ok(resp) = self
                .no_redirect_http
                .get(&ready_url)
                .header("cookie", &cookie)
                .send()
                .await
            {
                if resp.status().is_success() {
                    if let Ok(val) = resp.json::<Value>().await {
                        if val.get("ready").and_then(Value::as_bool).unwrap_or(true) {
                            ready = true;
                            break;
                        }
                    } else {
                        ready = true;
                        break;
                    }
                }
            }
            if let Ok(Some(status)) = child.try_wait() {
                self.revoke_proxy_token(&proxy_token);
                return Err(AppError::ServiceUnavailable(format!(
                    "DSH Worker 在就绪前退出 ({status})"
                )));
            }
            let wait = Duration::from_millis(tiered_ready_backoff_ms(ready_attempt));
            ready_attempt = ready_attempt.saturating_add(1);
            tokio::time::sleep(wait).await;
        }

        if !ready || cookie.is_empty() {
            self.revoke_proxy_token(&proxy_token);
            terminate_dsh_child(&mut child).await;
            return Err(AppError::ServiceUnavailable(
                "DSH Worker 启动握手或就绪超时，请检查日志".to_string(),
            ));
        }
        let ready_at = Instant::now();
        let ready_ms = ready_at.duration_since(cookie_at).as_millis() as u64;
        let total_ms = ready_at.duration_since(boot_start).as_millis() as u64;

        tracing::info!(
            user_id = %user_id,
            workspace_id = %workspace_id,
            port,
            role,
            spawn_ms,
            token_ms,
            cookie_ms,
            ready_ms,
            total_ms,
            compile_cache_enabled,
            prewarmed = prewarmed_only,
            "DSH worker booted and ready"
        );

        let now = now_ms();
        let ep = WorkerEndpoint {
            key: key.clone(),
            port,
            cookie: cookie.clone(),
            control_key: control_key.clone(),
            bootstrap_token: Some(captured_token.clone()),
        };
        let worker = ManagedWorker {
            key: key.clone(),
            port,
            role: role.to_string(),
            control_key,
            proxy_token,
            cookie,
            bootstrap_token: Some(captured_token),
            synced_model: model_info.clone(),
            started_at_ms: now,
            last_active_ms: Arc::new(AtomicI64::new(now)),
            last_health_check_ms: Arc::new(AtomicI64::new(now)),
            prewarmed_only: Arc::new(AtomicBool::new(prewarmed_only)),
            child,
            log_path,
            ready: true,
        };
        let mut map = self.workers.lock().await;
        if self.current_user_epoch(user_id) != start_epoch {
            drop(map);
            self.revoke_proxy_token(&worker.proxy_token);
            let mut stale_child = worker.child;
            terminate_dsh_child(&mut stale_child).await;
            tracing::info!(
                user_id = %user_id,
                workspace_id = %workspace_id,
                "discarding newly spawned DSH worker after user epoch invalidation"
            );
            return Err(AppError::ServiceUnavailable(
                "用户会话已失效，已终止工作台启动".to_string(),
            ));
        }
        self.insert_worker_into_maps(&mut map, worker);
        Ok(ep)
    }

    async fn exchange_token_for_cookie(&self, port: u16, token: &str) -> Option<String> {
        let url = format!("http://127.0.0.1:{port}/?token={token}");
        let resp = self
            .no_redirect_http
            .get(&url)
            .header("origin", format!("http://127.0.0.1:{port}"))
            .send()
            .await
            .ok()?;
        let cookies: Vec<String> = resp
            .headers()
            .get_all(reqwest::header::SET_COOKIE)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .filter_map(|s| s.split(';').next())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        if cookies.is_empty() {
            None
        } else {
            Some(cookies.join("; "))
        }
    }

    /// Re-authenticate against an existing DSH worker on upstream 401/403 (Contract C-601 Fix #6).
    async fn recover_worker_cookie(&self, ep: &WorkerEndpoint) -> Option<String> {
        // 1. Try exchanging stored bootstrap token
        if let Some(ref tok) = ep.bootstrap_token {
            if let Some(fresh_cookie) = self.exchange_token_for_cookie(ep.port, tok).await {
                let mut map = self.workers.lock().await;
                if let Some(w) = map.get_mut(&ep.key) {
                    w.cookie = fresh_cookie.clone();
                    w.last_active_ms.store(now_ms(), Ordering::Relaxed);
                }
                self.sync_warm_cookie(&ep.key, &fresh_cookie);
                return Some(fresh_cookie);
            }
        }
        // 2. Fallback: try control_key token exchange if worker supports it
        if let Some(fresh_cookie) = self
            .exchange_token_for_cookie(ep.port, &ep.control_key)
            .await
        {
            let mut map = self.workers.lock().await;
            if let Some(w) = map.get_mut(&ep.key) {
                w.cookie = fresh_cookie.clone();
                w.last_active_ms.store(now_ms(), Ordering::Relaxed);
            }
            self.sync_warm_cookie(&ep.key, &fresh_cookie);
            return Some(fresh_cookie);
        }
        None
    }

    pub async fn stop_worker(&self, user_id: &str, workspace_id: &str) -> AppResult<bool> {
        let key = WorkerKey {
            user_id: user_id.to_string(),
            workspace_id: workspace_id.to_string(),
        };
        let removed = {
            let mut map = self.workers.lock().await;
            self.remove_worker_from_maps(&mut map, &key)
        };
        if let Some(mut w) = removed {
            terminate_dsh_child(&mut w.child).await;
            let _ = &w.log_path;
            return Ok(true);
        }
        Ok(false)
    }

    /// Immediately tear down all workers owned by `user_id` (e.g. on user disable/delete/logout)
    /// and bump `user_epochs[user_id]` atomically with pool removal so in-flight spawns cannot race back in.
    pub async fn stop_user_workers(&self, user_id: &str) {
        let removed: Vec<ManagedWorker> = {
            let mut map = self.workers.lock().await;
            self.bump_user_epoch(user_id);
            let keys: Vec<WorkerKey> = map
                .keys()
                .filter(|k| k.user_id == user_id)
                .cloned()
                .collect();
            let mut out = Vec::with_capacity(keys.len());
            for k in keys {
                if let Some(w) = self.remove_worker_from_maps(&mut map, &k) {
                    out.push(w);
                }
            }
            self.warm_cache.write().retain(|k, _| k.user_id != user_id);
            out
        };
        if !removed.is_empty() {
            tracing::info!(
                user_id = %user_id,
                stopped = removed.len(),
                "stopping all DSH workers owned by user"
            );
        }
        for mut w in removed {
            terminate_dsh_child(&mut w.child).await;
            let _ = &w.log_path;
        }
    }

    /// Immediately tear down all workers bound to `workspace_id` across all users (e.g. on workspace deletion).
    pub async fn stop_workspace_workers(&self, workspace_id: &str) {
        let removed: Vec<ManagedWorker> = {
            let mut map = self.workers.lock().await;
            let keys: Vec<WorkerKey> = map
                .keys()
                .filter(|k| k.workspace_id == workspace_id)
                .cloned()
                .collect();
            let mut out = Vec::with_capacity(keys.len());
            for k in keys {
                if let Some(w) = self.remove_worker_from_maps(&mut map, &k) {
                    out.push(w);
                }
            }
            self.warm_cache
                .write()
                .retain(|k, _| k.workspace_id != workspace_id);
            out
        };
        if !removed.is_empty() {
            tracing::info!(
                workspace_id = %workspace_id,
                stopped = removed.len(),
                "stopping all DSH workers bound to workspace"
            );
        }
        for mut w in removed {
            terminate_dsh_child(&mut w.child).await;
            let _ = &w.log_path;
        }
    }

    /// Immediately tear down the worker for a specific `(user_id, workspace_id)` pair.
    pub async fn stop_user_workspace_worker(&self, user_id: &str, workspace_id: &str) {
        let key = WorkerKey {
            user_id: user_id.to_string(),
            workspace_id: workspace_id.to_string(),
        };
        let removed = {
            let mut map = self.workers.lock().await;
            let w = self.remove_worker_from_maps(&mut map, &key);
            self.warm_cache.write().remove(&key);
            w
        };
        if let Some(mut w) = removed {
            tracing::info!(
                user_id = %user_id,
                workspace_id = %workspace_id,
                "stopping DSH worker for user workspace"
            );
            terminate_dsh_child(&mut w.child).await;
            let _ = &w.log_path;
        }
    }

    pub async fn reap_idle_workers(&self) {
        self.reap_idle_workers_with(|_| true).await;
    }

    /// Smart idle reaper respecting `dsh_min_warm_workers` and user liveness (`is_user_active`):
    /// - Exited workers and workers belonging to inactive/disabled users are ALWAYS reaped immediately.
    /// - Up to `dsh_min_warm_workers` most-recently-active healthy workers of active users stay warm.
    /// - Remaining non-busy workers idle past `dsh_idle_secs` are reaped cleanly.
    pub async fn reap_idle_workers_with<F>(&self, is_user_active: F)
    where
        F: Fn(&str) -> bool,
    {
        let idle_ms = (self.cfg.dsh_idle_secs as i64).saturating_mul(1000);
        let min_warm = self.cfg.dsh_min_warm_workers.min(self.cfg.dsh_max_workers);
        let now = now_ms();

        let (dead_or_inactive, stale_candidates) = {
            let mut map = self.workers.lock().await;
            let mut removed_now = Vec::new();
            let mut alive_active: Vec<(WorkerKey, i64, u16, String, String)> = Vec::new();

            let keys: Vec<WorkerKey> = map.keys().cloned().collect();
            for k in keys {
                let exited = map
                    .get_mut(&k)
                    .map(|w| !matches!(w.child.try_wait(), Ok(None)))
                    .unwrap_or(true);
                if exited || !is_user_active(&k.user_id) {
                    if let Some(w) = self.remove_worker_from_maps(&mut map, &k) {
                        removed_now.push(w);
                    }
                    continue;
                }
                if let Some(w) = map.get(&k) {
                    w.last_health_check_ms.store(now, Ordering::Relaxed);
                    alive_active.push((
                        k,
                        w.last_active_ms.load(Ordering::Relaxed),
                        w.port,
                        w.control_key.clone(),
                        w.cookie.clone(),
                    ));
                }
            }

            alive_active.sort_by(|a, b| b.1.cmp(&a.1));
            let protected: HashSet<WorkerKey> = alive_active
                .iter()
                .take(min_warm)
                .map(|(k, _, _, _, _)| k.clone())
                .collect();

            let stale: Vec<(WorkerKey, u16, String, String)> = alive_active
                .into_iter()
                .filter(|(k, last_active, _, _, _)| {
                    !protected.contains(k) && now - *last_active > idle_ms
                })
                .map(|(k, _, port, ctrl, cookie)| (k, port, ctrl, cookie))
                .collect();

            (removed_now, stale)
        };

        for mut w in dead_or_inactive {
            tracing::info!(
                user_id = %w.key.user_id,
                workspace_id = %w.key.workspace_id,
                "reaping exited or inactive-user DSH worker"
            );
            terminate_dsh_child(&mut w.child).await;
            let _ = &w.log_path;
        }

        for (key, port, ctrl, cookie) in stale_candidates {
            if self.is_worker_busy(port, &ctrl, &cookie).await {
                continue;
            }
            let removed = {
                let mut map = self.workers.lock().await;
                let now_recheck = now_ms();
                let mut ranked: Vec<(WorkerKey, i64)> = map
                    .iter()
                    .map(|(k, w)| (k.clone(), w.last_active_ms.load(Ordering::Relaxed)))
                    .collect();
                ranked.sort_by(|a, b| b.1.cmp(&a.1));
                let still_protected = ranked.iter().take(min_warm).any(|(k, _)| k == &key);
                let still_stale = !still_protected
                    && map
                        .get(&key)
                        .map(|w| now_recheck - w.last_active_ms.load(Ordering::Relaxed) > idle_ms)
                        .unwrap_or(false);
                if still_stale {
                    self.remove_worker_from_maps(&mut map, &key)
                } else {
                    None
                }
            };
            if let Some(mut old) = removed {
                tracing::info!(
                    user_id = %old.key.user_id,
                    workspace_id = %old.key.workspace_id,
                    "reaping idle DSH worker"
                );
                terminate_dsh_child(&mut old.child).await;
                let _ = &old.log_path;
            }
        }
    }

    pub async fn assert_all_idle(&self) -> AppResult<()> {
        let checks: Vec<(u16, String, String)> = {
            let map = self.workers.lock().await;
            map.values()
                .map(|w| (w.port, w.control_key.clone(), w.cookie.clone()))
                .collect()
        };
        for (port, ctrl, cookie) in checks {
            if self.is_worker_busy(port, &ctrl, &cookie).await {
                return Err(AppError::Conflict(
                    "工作台仍有任务运行，请等待或停止任务后再切换模型".to_string(),
                ));
            }
        }
        Ok(())
    }

    async fn push_model_update_to_worker(
        &self,
        ep: &WorkerEndpoint,
        info: &DshModelInfo,
        _engine_api_key: &str,
    ) -> bool {
        let Some(worker_token) = ({
            let map = self.workers.lock().await;
            map.get(&ep.key).map(|w| w.proxy_token.clone())
        }) else {
            tracing::warn!(
                user_id = %ep.key.user_id,
                workspace_id = %ep.key.workspace_id,
                "skipping DSH /sm75/model push: worker is no longer tracked in pool"
            );
            return false;
        };
        let (provider, default_model) =
            build_dsh_provider_and_default_model(&self.internal_dsh_v1_base_url(), info);
        let payload = json!({
            "provider": provider,
            "defaultModel": default_model,
            "engineKey": worker_token,
        });
        let url = format!("http://127.0.0.1:{}/sm75/model", ep.port);
        match self
            .send_worker_control_request(
                ep,
                reqwest::Method::POST,
                &url,
                &ep.cookie,
                Some(&payload),
            )
            .await
        {
            Ok(mut resp) => {
                if resp.status().as_u16() == 401 {
                    if let Some(fresh_cookie) = self.recover_worker_cookie(ep).await {
                        if let Ok(retried) = self
                            .send_worker_control_request(
                                ep,
                                reqwest::Method::POST,
                                &url,
                                &fresh_cookie,
                                Some(&payload),
                            )
                            .await
                        {
                            resp = retried;
                        }
                    }
                }
                if resp.status().is_success() {
                    let mut map = self.workers.lock().await;
                    if let Some(w) = map.get_mut(&ep.key) {
                        w.synced_model = info.clone();
                    }
                    self.sync_warm_model(&ep.key, info);
                    true
                } else {
                    tracing::warn!(
                        port = ep.port,
                        status = resp.status().as_u16(),
                        "DSH worker /sm75/model update returned non-2xx"
                    );
                    false
                }
            }
            Err(err) => {
                tracing::warn!(
                    port = ep.port,
                    error = %err,
                    "DSH worker /sm75/model update failed"
                );
                false
            }
        }
    }

    pub async fn broadcast_model_update(&self, info: &DshModelInfo, engine_api_key: &str) {
        let targets: Vec<WorkerEndpoint> = {
            let map = self.workers.lock().await;
            map.values()
                .map(|w| WorkerEndpoint {
                    key: w.key.clone(),
                    port: w.port,
                    cookie: w.cookie.clone(),
                    control_key: w.control_key.clone(),
                    bootstrap_token: w.bootstrap_token.clone(),
                })
                .collect()
        };
        if targets.is_empty() {
            return;
        }
        for ep in targets {
            let _ = self
                .push_model_update_to_worker(&ep, info, engine_api_key)
                .await;
        }
    }

    pub async fn shutdown_all(&self) {
        let workers: Vec<ManagedWorker> = {
            let mut map = self.workers.lock().await;
            self.warm_cache.write().clear();
            map.drain().map(|(_, w)| w).collect()
        };
        self.proxy_tokens.write().clear();
        for mut w in workers {
            terminate_dsh_child(&mut w.child).await;
        }
    }

    async fn is_worker_busy(&self, port: u16, control_key: &str, cookie: &str) -> bool {
        let url = format!("http://127.0.0.1:{port}/sm75/activity");
        let mut req = self.no_redirect_http.get(&url).bearer_auth(control_key);
        if !cookie.is_empty() {
            req = req.header("cookie", cookie);
        }
        let Ok(resp) = req.send().await else {
            return false;
        };
        resp.json::<Value>()
            .await
            .ok()
            .and_then(|v| v.get("busy").and_then(Value::as_bool))
            .unwrap_or(false)
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_upstream_http(
        &self,
        port: u16,
        cookie: &str,
        mount_prefix: &str,
        sub_path: &str,
        method: &Method,
        target_url: &str,
        req_headers: &HeaderMap,
        body_bytes: &[u8],
    ) -> AppResult<reqwest::Response> {
        let req_method = reqwest::Method::from_bytes(method.as_str().as_bytes())
            .unwrap_or(reqwest::Method::GET);
        let mut builder = self.streaming_http.request(req_method, target_url);

        // Fix #2: Strip Host, Origin, Referer and hop-by-hop headers; rewrite Origin & Referer
        // cleanly to `http://127.0.0.1:{port}` so DSH `isTrustedApiRequest` accepts 100% of `/api/*`.
        let mut has_accept_language = false;
        for (name, val) in req_headers.iter() {
            let n = name.as_str().to_ascii_lowercase();
            if matches!(
                n.as_str(),
                "host"
                    | "origin"
                    | "referer"
                    | "connection"
                    | "authorization"
                    | "cookie"
                    | "accept-encoding"
                    | "content-length"
                    | "transfer-encoding"
            ) {
                continue;
            }
            if n == "accept-language" {
                if let Ok(v) = val.to_str() {
                    if !v.trim().is_empty() {
                        has_accept_language = true;
                        builder = builder.header(name.as_str(), v);
                    }
                }
                continue;
            }
            if let Ok(v) = val.to_str() {
                builder = builder.header(name.as_str(), v);
            }
        }
        let loopback_origin = format!("http://127.0.0.1:{port}");
        let raw_referer = req_headers
            .get(header::REFERER)
            .and_then(|v| v.to_str().ok());
        let rewritten_referer = rewrite_dsh_referer(raw_referer, port, mount_prefix);
        let upstream_accept_encoding = if is_gzip_passthrough_asset_path(sub_path)
            && client_accepts_gzip(req_headers)
        {
            "gzip"
        } else {
            "identity"
        };

        builder = builder
            .header("host", format!("127.0.0.1:{port}"))
            .header("origin", &loopback_origin)
            .header("referer", &rewritten_referer)
            .header("accept-encoding", upstream_accept_encoding);

        if !has_accept_language {
            builder = builder.header("accept-language", "zh-CN,zh;q=0.9");
        }

        if !cookie.is_empty() {
            builder = builder.header("cookie", cookie);
        }
        if !body_bytes.is_empty() {
            builder = builder.body(body_bytes.to_vec());
        }

        builder
            .send()
            .await
            .map_err(|e| AppError::BadGateway(format!("DSH 代理连接失败: {e}")))
    }

    pub async fn proxy_http(
        &self,
        ep: &WorkerEndpoint,
        mount_prefix: &str,
        method: Method,
        sub_path: &str,
        query: Option<&str>,
        req_headers: &HeaderMap,
        body_bytes: Vec<u8>,
    ) -> AppResult<Response> {
        let path_part = validate_dsh_proxy_path(sub_path)?;
        let target_url = match query {
            Some(q) if !q.is_empty() => format!("http://127.0.0.1:{}{path_part}?{q}", ep.port),
            _ => format!("http://127.0.0.1:{}{path_part}", ep.port),
        };

        let mut upstream = match self
            .send_upstream_http(
                ep.port,
                &ep.cookie,
                mount_prefix,
                &path_part,
                &method,
                &target_url,
                req_headers,
                &body_bytes,
            )
            .await
        {
            Ok(resp) => resp,
            Err(err) => {
                self.evict_if_dead(&ep.key).await;
                return Err(err);
            }
        };

        // Fix #6: 401/403 DSH cookie recovery — re-authenticate once and retry transparently!
        if matches!(
            upstream.status().as_u16(),
            401 | 403
        ) {
            if let Some(fresh_cookie) = self.recover_worker_cookie(ep).await {
                tracing::info!(
                    port = ep.port,
                    path = %path_part,
                    "recovered expired DSH worker cookie; retrying proxied request"
                );
                upstream = self
                    .send_upstream_http(
                        ep.port,
                        &fresh_cookie,
                        mount_prefix,
                        &path_part,
                        &method,
                        &target_url,
                        req_headers,
                        &body_bytes,
                    )
                    .await?;
            }
        }

        let status =
            StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
        let content_type = upstream
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_html = content_type.contains("text/html");
        let is_sse = content_type.contains("text/event-stream");
        let has_content_encoding = upstream
            .headers()
            .contains_key(reqwest::header::CONTENT_ENCODING);

        let resp_headers = sanitize_dsh_response_headers_with_context(
            upstream.headers(),
            ep.port,
            mount_prefix,
            &path_part,
            status,
            &content_type,
            is_html,
            is_sse,
        );

        if is_html && !has_content_encoding {
            let mut raw = Vec::new();
            let mut stream = upstream.bytes_stream();
            while let Some(chunk_res) = stream.next().await {
                let chunk = chunk_res
                    .map_err(|e| AppError::BadGateway(format!("读取 DSH 页面失败: {e}")))?;
                if raw.len().saturating_add(chunk.len()) > MAX_REWRITTEN_HTML_BYTES {
                    return Err(AppError::BadGateway("DSH HTML 响应体积过大".to_string()));
                }
                raw.extend_from_slice(&chunk);
            }
            let text = String::from_utf8_lossy(&raw);
            let rewritten = rewrite_dsh_html(&text, mount_prefix);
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

    /// Fix #6: Pre-negotiate upstream WebSocket connection & `Sec-WebSocket-Protocol` BEFORE
    /// completing Axum's `ws.protocols(...)` upgrade, with automatic 401/403 cookie recovery!
    pub async fn proxy_ws(
        &self,
        mut ws: WebSocketUpgrade,
        ep: WorkerEndpoint,
        sub_path: String,
        query: Option<String>,
        req_headers: &HeaderMap,
    ) -> AppResult<Response> {
        let path_part = validate_dsh_proxy_path(&sub_path)?;
        let ws_url = match query {
            Some(q) if !q.is_empty() => format!("ws://127.0.0.1:{}{path_part}?{q}", ep.port),
            _ => format!("ws://127.0.0.1:{}{path_part}", ep.port),
        };

        let client_protocols: Vec<String> = req_headers
            .get_all(header::SEC_WEBSOCKET_PROTOCOL)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .flat_map(|s| s.split(','))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        let proto_header = if client_protocols.is_empty() {
            None
        } else {
            Some(client_protocols.join(", "))
        };

        let connect_result = connect_upstream_dsh_ws(
            &ws_url,
            &ep.cookie,
            ep.port,
            proto_header.as_deref(),
        )
        .await;

        let (upstream_ws, negotiated_proto) = match connect_result {
            Ok(ok) => ok,
            Err(first_err) => {
                // Retry once after cookie recovery if upstream rejected handshake (401/403)
                let err_str = first_err.to_string();
                if err_str.contains("401") || err_str.contains("403") {
                    if let Some(fresh_cookie) = self.recover_worker_cookie(&ep).await {
                        match connect_upstream_dsh_ws(
                            &ws_url,
                            &fresh_cookie,
                            ep.port,
                            proto_header.as_deref(),
                        )
                        .await
                        {
                            Ok(ok) => ok,
                            Err(retry_err) => {
                                tracing::warn!(
                                    port = ep.port,
                                    url = %ws_url,
                                    error = %retry_err,
                                    "DSH WebSocket upstream handshake failed after cookie recovery"
                                );
                                return Err(AppError::BadGateway(format!(
                                    "DSH WebSocket 连接失败: {retry_err}"
                                )));
                            }
                        }
                    } else {
                        tracing::warn!(
                            port = ep.port,
                            url = %ws_url,
                            error = %first_err,
                            "DSH WebSocket upstream handshake failed"
                        );
                        return Err(AppError::BadGateway(format!(
                            "DSH WebSocket 连接失败: {first_err}"
                        )));
                    }
                } else {
                    tracing::warn!(
                        port = ep.port,
                        url = %ws_url,
                        error = %first_err,
                        "DSH WebSocket upstream handshake failed"
                    );
                    return Err(AppError::BadGateway(format!(
                        "DSH WebSocket 连接失败: {first_err}"
                    )));
                }
            }
        };

        if let Some(proto) = negotiated_proto {
            ws = ws.protocols([proto]);
        }

        Ok(ws
            .on_upgrade(move |socket| pump_connected_dsh_websocket(socket, upstream_ws))
            .into_response())
    }
}

/// Build the DSH `0.4.0-rc.2` `llm-pi-ai` provider object and `agent-default-model` object
/// matching `launch-worker.mjs` and `sm75-workbench/lib/index.js` identically.
/// Never emits obsolete `model.reasoning` boolean or invalid `model.defaultReasoningEffort`.
pub fn build_dsh_provider_and_default_model(
    engine_base_url: &str,
    info: &DshModelInfo,
) -> (Value, Value) {
    let trimmed = engine_base_url.trim().trim_end_matches('/');
    let base_url = if trimmed.ends_with("/v1") || trimmed.ends_with("/internal/dsh-v1") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/v1")
    };

    let key = format!("{} {}", info.arch, info.model).to_ascii_lowercase();
    let (default_effort, reasoning_efforts, model_compat) =
        if key.contains("muse") || key.contains("glimmer") {
            (
                "xhigh",
                json!({
                    "off": Value::Null,
                    "low": "low",
                    "medium": "medium",
                    "high": "high",
                    "xhigh": "xhigh",
                }),
                json!({
                    "thinkingFormat": "chat-template",
                    "chatTemplateKwargs": {
                        "enable_thinking": { "$var": "thinking.enabled" },
                        "reasoning_effort": { "$var": "thinking.effort", "omitWhenOff": true },
                    },
                }),
            )
        } else if key.contains("qwen4") {
            (
                "high",
                json!({
                    "off": Value::Null,
                    "low": "low",
                    "high": "high",
                    "xhigh": "xhigh",
                }),
                json!({
                    "thinkingFormat": "chat-template",
                    "chatTemplateKwargs": {
                        "enable_thinking": { "$var": "thinking.enabled" },
                        "reasoning_effort": { "$var": "thinking.effort", "omitWhenOff": true },
                    },
                }),
            )
        } else {
            (
                "high",
                json!({
                    "off": Value::Null,
                    "low": "low",
                    "medium": "medium",
                    "high": "high",
                }),
                json!({
                    "thinkingFormat": "qwen-chat-template",
                    "thinkingTokenBudgetField": "thinking_token_budget",
                }),
            )
        };

    let input: Vec<&str> = if info.allow_image {
        vec!["text", "image"]
    } else {
        vec!["text"]
    };

    let mut model_entry = json!({
        "id": info.model,
        "name": info.model,
        "input": input,
        "reasoningEfforts": reasoning_efforts,
        "compat": model_compat,
    });
    if let Some(ctx) = info.context_window.filter(|&v| v > 0) {
        if let Some(obj) = model_entry.as_object_mut() {
            obj.insert("contextWindow".to_string(), json!(ctx));
        }
    }

    let provider = json!({
        "baseURL": base_url,
        "apiKeyEnv": "SM75_ENGINE_KEY",
        "api": "openai-completions",
        "reasoning": default_effort,
        "thinkingBudgets": {
            "low": 1024,
            "medium": 4096,
            "high": 16384,
        },
        "compat": {
            "supportsDeveloperRole": false,
            "maxTokensField": "max_tokens",
        },
        "models": [model_entry],
    });
    let default_model = json!({
        "provider": "sm75-local",
        "model": info.model,
        "reasoningEffort": default_effort,
    });
    (provider, default_model)
}

/// Normalize a DSH mount prefix (e.g. `"/dsh/w/ws-123"` -> `"/dsh/w/ws-123"`, no trailing slash).
pub fn normalize_mount_prefix(mount_prefix: &str) -> String {
    let trimmed = mount_prefix.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        "/dsh".to_string()
    } else if trimmed.starts_with('/') {
        trimmed.to_string()
    } else {
        format!("/{trimmed}")
    }
}

/// Fix #2: Rewrite browser `Referer` to loopback `http://127.0.0.1:{port}{stripped_path}` so DSH
/// `isTrustedApiRequest` never rejects proxied `/api/*` calls with 403.
pub fn rewrite_dsh_referer(raw_referer: Option<&str>, port: u16, mount_prefix: &str) -> String {
    let base = format!("http://127.0.0.1:{port}");
    let Some(raw) = raw_referer.map(str::trim).filter(|s| !s.is_empty()) else {
        return format!("{base}/");
    };
    let path_and_query = if let Some(scheme_pos) = raw.find("://") {
        let after_scheme = &raw[scheme_pos + 3..];
        match after_scheme.find('/') {
            Some(slash) => &after_scheme[slash..],
            None => "/",
        }
    } else if raw.starts_with('/') {
        raw
    } else {
        "/"
    };

    let prefix = normalize_mount_prefix(mount_prefix);
    let stripped = if let Some(rest) = path_and_query.strip_prefix(&prefix) {
        if rest.is_empty() || rest.starts_with('?') {
            format!("/{rest}")
        } else if rest.starts_with('/') {
            rest.to_string()
        } else {
            format!("/{rest}")
        }
    } else if let Some(rest) = path_and_query.strip_prefix("/dsh/") {
        format!("/{rest}")
    } else if path_and_query == "/dsh" {
        "/".to_string()
    } else {
        path_and_query.to_string()
    };

    format!("{base}{stripped}")
}

/// Rewrite upstream `Location` redirect header so `http://127.0.0.1:{port}/...` and root-relative
/// redirects never leak loopback origins or escape `/dsh/w/{ws_id}/` (Contract C-601 Fix #5).
pub fn rewrite_dsh_location(loc: &str, port: u16, mount_prefix: &str) -> String {
    let prefix = normalize_mount_prefix(mount_prefix);
    let prefix_slash = format!("{prefix}/");
    let trimmed = loc.trim();

    let loopback_http = format!("http://127.0.0.1:{port}");
    let localhost_http = format!("http://localhost:{port}");

    let rel_path = if let Some(rest) = trimmed.strip_prefix(&loopback_http) {
        if rest.is_empty() {
            "/"
        } else {
            rest
        }
    } else if let Some(rest) = trimmed.strip_prefix(&localhost_http) {
        if rest.is_empty() {
            "/"
        } else {
            rest
        }
    } else if trimmed.starts_with('/') && !trimmed.starts_with("//") {
        trimmed
    } else {
        return trimmed.to_string();
    };

    if rel_path == prefix || rel_path.starts_with(&prefix_slash) {
        return rel_path.to_string();
    }
    if rel_path == "/" {
        prefix_slash
    } else if rel_path.starts_with('/') {
        format!("{prefix}{rel_path}")
    } else {
        format!("{prefix_slash}{rel_path}")
    }
}

fn tiered_ready_backoff_ms(attempt: usize) -> u64 {
    if attempt < 8 {
        25
    } else if attempt < 18 {
        50
    } else {
        100
    }
}

fn strip_query_and_fragment(path: &str) -> &str {
    path.split(['?', '#']).next().unwrap_or(path)
}

fn client_accepts_gzip(req_headers: &HeaderMap) -> bool {
    let Some(raw) = req_headers
        .get(header::ACCEPT_ENCODING)
        .and_then(|v| v.to_str().ok())
    else {
        return false;
    };
    raw.split(',').any(|entry| {
        let mut parts = entry.split(';');
        let enc = parts.next().map(str::trim).unwrap_or("");
        if !enc.eq_ignore_ascii_case("gzip") {
            return false;
        }
        for param in parts {
            let trimmed = param.trim();
            if let Some(q_val) = trimmed
                .strip_prefix("q=")
                .or_else(|| trimmed.strip_prefix("Q="))
            {
                if q_val.trim().parse::<f32>().map(|q| q <= 0.0).unwrap_or(false) {
                    return false;
                }
            }
        }
        true
    })
}

fn is_static_hashed_asset_path(sub_path: &str, content_type: &str) -> bool {
    let p = strip_query_and_fragment(sub_path).to_ascii_lowercase();
    if !p.starts_with("/assets/") {
        return false;
    }
    p.ends_with(".js")
        || p.ends_with(".mjs")
        || p.ends_with(".css")
        || p.ends_with(".woff2")
        || p.ends_with(".woff")
        || p.ends_with(".svg")
        || p.ends_with(".wasm")
        || content_type.contains("javascript")
        || content_type.contains("text/css")
        || content_type.contains("font/woff2")
        || content_type.contains("image/svg+xml")
        || content_type.contains("application/wasm")
}

fn is_plugin_client_asset_path(sub_path: &str) -> bool {
    let p = strip_query_and_fragment(sub_path).to_ascii_lowercase();
    if !p.starts_with("/plugins/") || p.starts_with("/plugins/events") {
        return false;
    }
    p.ends_with("/client.js") || p.ends_with("/client.css")
}

fn is_gzip_passthrough_asset_path(sub_path: &str) -> bool {
    let p = strip_query_and_fragment(sub_path).to_ascii_lowercase();
    if p.starts_with("/assets/")
        || (p.starts_with("/plugins/") && !p.starts_with("/plugins/events"))
    {
        return p.ends_with(".js")
            || p.ends_with(".mjs")
            || p.ends_with(".css")
            || p.ends_with(".woff2")
            || p.ends_with(".svg")
            || p.ends_with(".wasm");
    }
    false
}

/// Fix #1, #4, #5: Sanitize upstream DSH response headers (backward-compatible 5-arg entry point).
pub fn sanitize_dsh_response_headers(
    upstream_headers: &reqwest::header::HeaderMap,
    port: u16,
    mount_prefix: &str,
    is_html: bool,
    is_sse: bool,
) -> HeaderMap {
    sanitize_dsh_response_headers_with_context(
        upstream_headers,
        port,
        mount_prefix,
        "",
        StatusCode::OK,
        "",
        is_html,
        is_sse,
    )
}

/// Context-aware header sanitization implementing Pillar 4 static caching policy:
/// - Strips upstream CSP / X-Frame-Options / Set-Cookie / Cache-Control and emits
///   `X-Frame-Options: SAMEORIGIN` + `Content-Security-Policy: frame-ancestors 'self'`.
/// - Rewrites `Location` headers cleanly under `/dsh/w/{ws_id}/`.
/// - Content-hashed static `/assets/*` (JS/CSS/woff2/svg/wasm): `Cache-Control: private, max-age=31536000, immutable`.
/// - Plugin client bundles `/plugins/*/client.{js,css}`: `Cache-Control: private, no-cache` preserving `ETag`/`Last-Modified`.
/// - SSE (`text/event-stream`): `Cache-Control: no-cache` + `X-Accel-Buffering: no`.
/// - HTML (`/`), `/api/*`, auth, and error responses: `Cache-Control: no-store`.
#[allow(clippy::too_many_arguments)]
pub fn sanitize_dsh_response_headers_with_context(
    upstream_headers: &reqwest::header::HeaderMap,
    port: u16,
    mount_prefix: &str,
    sub_path: &str,
    status: StatusCode,
    content_type: &str,
    is_html: bool,
    is_sse: bool,
) -> HeaderMap {
    let mut resp_headers = HeaderMap::new();
    for (name, val) in upstream_headers.iter() {
        let lower = name.as_str().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "set-cookie"
                | "transfer-encoding"
                | "connection"
                | "content-security-policy"
                | "content-security-policy-report-only"
                | "x-frame-options"
                | "cache-control"
                | "pragma"
                | "expires"
        ) || (is_html && lower == "content-length")
        {
            continue;
        }
        if lower == "location" {
            if let Ok(loc) = val.to_str() {
                let rewritten = rewrite_dsh_location(loc, port, mount_prefix);
                if let Ok(hv) = HeaderValue::from_str(&rewritten) {
                    resp_headers.insert(header::LOCATION, hv);
                    continue;
                }
            }
        }
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(name.as_str().as_bytes()),
            HeaderValue::from_bytes(val.as_bytes()),
        ) {
            resp_headers.append(hn, hv);
        }
    }

    // Fix #1: Allow same-origin iframe embedding inside sm75-console WorkbenchView
    resp_headers.insert(
        HeaderName::from_static("x-frame-options"),
        HeaderValue::from_static("SAMEORIGIN"),
    );
    resp_headers.insert(
        HeaderName::from_static("content-security-policy"),
        HeaderValue::from_static("frame-ancestors 'self'"),
    );

    // Fix #4 + Pillar 4: SSE streaming vs static caching vs strict no-store for HTML/API/auth
    if is_sse {
        resp_headers.insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache"),
        );
        resp_headers.insert(
            HeaderName::from_static("x-accel-buffering"),
            HeaderValue::from_static("no"),
        );
    } else if !is_html
        && matches!(status, StatusCode::OK | StatusCode::NOT_MODIFIED)
        && is_static_hashed_asset_path(sub_path, content_type)
    {
        resp_headers.insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("private, max-age=31536000, immutable"),
        );
    } else if !is_html
        && matches!(status, StatusCode::OK | StatusCode::NOT_MODIFIED)
        && is_plugin_client_asset_path(sub_path)
    {
        resp_headers.insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("private, no-cache"),
        );
    } else {
        resp_headers.insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("no-store"),
        );
    }
    resp_headers
}

fn decode_percent_segment_ascii(seg: &str) -> String {
    let bytes = seg.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let h1 = (bytes[i + 1] as char).to_digit(16);
            let h2 = (bytes[i + 2] as char).to_digit(16);
            if let (Some(a), Some(b)) = (h1, h2) {
                out.push(((a << 4) | b) as u8 as char);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

/// Validate a DSH upstream proxy path before forwarding to `127.0.0.1:{port}` (P2-3).
/// Rejects NUL/control bytes, backslashes, and any `..` path traversal segment (raw or
/// percent-encoded such as `%2e%2e`).
pub fn validate_dsh_proxy_path(sub_path: &str) -> AppResult<String> {
    if sub_path
        .bytes()
        .any(|b| b == 0 || b == b'\r' || b == b'\n' || b == b'\\')
    {
        return Err(AppError::BadRequest("无效的 DSH 代理路径".to_string()));
    }
    let normalized = if sub_path.starts_with('/') {
        sub_path.to_string()
    } else {
        format!("/{sub_path}")
    };
    let path_only = normalized.split(['?', '#']).next().unwrap_or(&normalized);
    for seg in path_only.split('/') {
        if seg == ".." {
            return Err(AppError::BadRequest(
                "DSH 代理路径不允许包含 .. 目录穿越段".to_string(),
            ));
        }
        let decoded = decode_percent_segment_ascii(seg);
        if decoded == ".."
            || decoded.contains('\0')
            || decoded.contains('\\')
            || decoded.split('/').any(|part| part == "..")
        {
            return Err(AppError::BadRequest(
                "DSH 代理路径不允许包含 .. 目录穿越段".to_string(),
            ));
        }
    }
    Ok(normalized)
}

fn escape_html_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

fn escape_inline_script_json(s: &str) -> String {
    s.replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

/// Surface & color-token bridge injected synchronously before DSH stylesheets paint.
/// Maps DSH `--dsw-*` / `--dsh-*` variables onto exact `tokens.css` dark/light palette
/// (`#0b0e14` canvas, `#10141d` sidebar, `#0f131a` surface, `#161b24` elevated) so there is
/// zero white/gray flash and zero iframe color seam.
const DSH_CHROME_STYLE: &str = r#"<style data-sm75-dsh-chrome="1">
:root,
html:root[data-theme="dark"],
html:root[data-theme="dark"][data-ds-dark-theme],
html:root[data-theme="dark"] body,
html:root[data-theme="dark"] #root,
html:root[data-theme="dark"] .dsh-surface {
  color-scheme: dark;
  --bg-app: #0b0e14;
  --bg-canvas: #0b0e14;
  --bg-sidebar: #10141d;
  --bg-surface: #0f131a;
  --bg-elevated: #161b24;
  --bg-hover: rgba(255, 255, 255, 0.055);
  --bg-active: rgba(59, 130, 246, 0.15);
  --bg-input: #0b0f16;
  --bg-code: #0a0d12;
  --border-hairline: rgba(255, 255, 255, 0.085);
  --border-strong: rgba(255, 255, 255, 0.15);
  --text-primary: #eef2f7;
  --text-secondary: #9aa4b2;
  --text-muted: #8b96a6;
  --accent: #3b82f6;
  --accent-hover: #60a5fa;
  --accent-text: #7cb3ff;
  --accent-soft: rgba(59, 130, 246, 0.14);
  --accent-border: rgba(59, 130, 246, 0.42);
  --dsw-alias-bg-base: #0b0e14;
  --dsw-alias-bg-primary: #0b0e14;
  --dsw-alias-bg-secondary: #10141d;
  --dsw-alias-bg-tertiary: #0f131a;
  --dsw-alias-bg-sidebar: #10141d;
  --dsw-alias-bg-layer-1: #10141d;
  --dsw-alias-bg-layer-2: #0f131a;
  --dsw-alias-bg-layer-3: #161b24;
  --dsw-alias-bg-elevated: #161b24;
  --dsw-alias-bg-overlay: #161b24;
  --dsw-color-bg-base: #0b0e14;
  --dsw-color-bg-primary: #0b0e14;
  --dsw-color-bg-secondary: #10141d;
  --dsw-color-bg-tertiary: #0f131a;
  --dsw-color-bg-sidebar: #10141d;
  --dsw-color-bg-elevated: #161b24;
  --dsw-alias-border-l1: rgba(255, 255, 255, 0.15);
  --dsw-alias-border-l2: rgba(255, 255, 255, 0.085);
  --dsw-alias-border-l3: rgba(255, 255, 255, 0.06);
  --dsw-alias-border-primary: rgba(255, 255, 255, 0.12);
  --dsw-alias-interactive-bg-hover: rgba(255, 255, 255, 0.055);
  --dsw-alias-interactive-bg-hover-solid: #161b24;
  --dsw-alias-interactive-bg-active: rgba(59, 130, 246, 0.15);
  --dsw-alias-label-primary: #eef2f7;
  --dsw-alias-label-secondary: #9aa4b2;
  --dsw-alias-label-tertiary: #8b96a6;
  --dsw-alias-markdown-code-block: #0a0d12;
  --dsw-alias-scrollbar-bg-l2: rgba(255, 255, 255, 0.15);
  --dsw-alias-scrollbar-hover-l2: #8b96a6;
  --dsw-specific-menu: #161b24;
  --dsw-specific-bubble: #161b24;
  --dsw-specific-input-major: #0b0f16;
  --dsw-specific-selector: #0f131a;
  --dsh-bg: #0b0e14;
  --dsh-bg-base: #0b0e14;
  --dsh-sidebar-bg: #10141d;
  --dsh-surface-bg: #0f131a;
  --dsh-elevated-bg: #161b24;
  --dsh-border: rgba(255, 255, 255, 0.085);
  --dsh-scrollbar-thumb: rgba(255, 255, 255, 0.15);
  --dsh-scrollbar-thumb-hover: #8b96a6;
  --dsw-font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif;
  --dsw-font-mono: 'JetBrains Mono', 'SF Mono', 'Cascadia Code', ui-monospace, Menlo, Consolas, monospace;
}
html:root[data-theme="light"],
html:root[data-theme="light"] body,
html:root[data-theme="light"] #root,
html:root[data-theme="light"] .dsh-surface {
  color-scheme: light;
  --bg-app: #f6f8fa;
  --bg-canvas: #f6f8fa;
  --bg-sidebar: #f1f4f8;
  --bg-surface: #ffffff;
  --bg-elevated: #f8fafc;
  --bg-hover: rgba(15, 23, 42, 0.045);
  --bg-active: rgba(37, 99, 235, 0.1);
  --bg-input: #ffffff;
  --bg-code: #f3f6fa;
  --border-hairline: rgba(15, 23, 42, 0.09);
  --border-strong: rgba(15, 23, 42, 0.16);
  --text-primary: #0f172a;
  --text-secondary: #475569;
  --text-muted: #526071;
  --accent: #2563eb;
  --accent-hover: #1d4ed8;
  --accent-text: #1d4ed8;
  --accent-soft: rgba(37, 99, 235, 0.09);
  --accent-border: rgba(37, 99, 235, 0.34);
  --dsw-alias-bg-base: #f6f8fa;
  --dsw-alias-bg-primary: #f6f8fa;
  --dsw-alias-bg-secondary: #f1f4f8;
  --dsw-alias-bg-tertiary: #ffffff;
  --dsw-alias-bg-sidebar: #f1f4f8;
  --dsw-alias-bg-layer-1: #f1f4f8;
  --dsw-alias-bg-layer-2: #ffffff;
  --dsw-alias-bg-layer-3: #f8fafc;
  --dsw-alias-bg-elevated: #f8fafc;
  --dsw-alias-bg-overlay: #ffffff;
  --dsw-color-bg-base: #f6f8fa;
  --dsw-color-bg-primary: #f6f8fa;
  --dsw-color-bg-secondary: #f1f4f8;
  --dsw-color-bg-tertiary: #ffffff;
  --dsw-color-bg-sidebar: #f1f4f8;
  --dsw-color-bg-elevated: #f8fafc;
  --dsw-alias-border-l1: rgba(15, 23, 42, 0.16);
  --dsw-alias-border-l2: rgba(15, 23, 42, 0.09);
  --dsw-alias-border-l3: rgba(15, 23, 42, 0.06);
  --dsw-alias-border-primary: rgba(15, 23, 42, 0.12);
  --dsw-alias-interactive-bg-hover: rgba(15, 23, 42, 0.045);
  --dsw-alias-interactive-bg-hover-solid: #e8edf3;
  --dsw-alias-interactive-bg-active: rgba(37, 99, 235, 0.1);
  --dsw-alias-label-primary: #0f172a;
  --dsw-alias-label-secondary: #475569;
  --dsw-alias-label-tertiary: #526071;
  --dsw-alias-markdown-code-block: #f3f6fa;
  --dsw-alias-scrollbar-bg-l2: rgba(15, 23, 42, 0.16);
  --dsw-alias-scrollbar-hover-l2: #526071;
  --dsw-specific-menu: #ffffff;
  --dsw-specific-bubble: #edf2f7;
  --dsw-specific-input-major: #ffffff;
  --dsw-specific-selector: #ffffff;
  --dsh-bg: #f6f8fa;
  --dsh-bg-base: #f6f8fa;
  --dsh-sidebar-bg: #f1f4f8;
  --dsh-surface-bg: #ffffff;
  --dsh-elevated-bg: #f8fafc;
  --dsh-border: rgba(15, 23, 42, 0.09);
  --dsh-scrollbar-thumb: rgba(15, 23, 42, 0.16);
  --dsh-scrollbar-thumb-hover: #526071;
  --dsw-font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif;
  --dsw-font-mono: 'JetBrains Mono', 'SF Mono', 'Cascadia Code', ui-monospace, Menlo, Consolas, monospace;
}
html, body, #root {
  margin: 0;
  background-color: var(--bg-app, #0b0e14);
  color: var(--text-primary, #eef2f7);
}
html[data-theme="dark"],
html[data-theme="dark"] body,
html[data-theme="dark"] #root {
  background-color: #0b0e14;
  color: #eef2f7;
}
html[data-theme="light"],
html[data-theme="light"] body,
html[data-theme="light"] #root {
  background-color: #f6f8fa;
  color: #0f172a;
}
html[data-sm75-embedded="1"],
html[data-sm75-embedded="1"] body,
html[data-sm75-embedded="1"] #root {
  --dsh-sidebar-width: 0px;
  --sidebar-left-width: 0px;
}
html[data-sm75-embedded="1"] aside:has([data-slot="sidebar.workspaces"]),
html[data-sm75-embedded="1"] aside:has([data-slot="sidebar.session.action"]),
html[data-sm75-embedded="1"] aside:has([data-slot="sidebar.panellist"]),
html[data-sm75-embedded="1"] [data-sidebar="left"],
html[data-sm75-embedded="1"] [data-slot="sidebar.left.toggle"],
html[data-sm75-embedded="1"] aside:has([data-slot="sidebar.workspaces"]) + [role="separator"],
html[data-sm75-embedded="1"] aside:has([data-slot="sidebar.session.action"]) + [role="separator"],
html[data-sm75-embedded="1"] aside:has([data-slot="sidebar.panellist"]) + [role="separator"],
html[data-sm75-embedded="1"] [data-sidebar="left"] + [role="separator"] {
  display: none !important;
  width: 0 !important;
  min-width: 0 !important;
  flex: 0 0 0 !important;
  pointer-events: none !important;
}
</style>"#;

/// Build the clean, self-contained `<script data-sm75-dsh-bootstrap="1">` shim injected right
/// after `<base href="/dsh/w/{ws_id}/">`. Never mutates inline DSH `<script>` bodies!
fn build_dsh_bootstrap_script(mount_prefix: &str) -> String {
    let prefix = normalize_mount_prefix(mount_prefix);
    let base_json = escape_inline_script_json(
        &serde_json::to_string(&prefix).unwrap_or_else(|_| "\"/dsh\"".to_string()),
    );
    let base_slash_json = escape_inline_script_json(
        &serde_json::to_string(&format!("{prefix}/")).unwrap_or_else(|_| "\"/dsh/\"".to_string()),
    );

    format!(
        r##"<script data-sm75-dsh-bootstrap="1">(function(){{var B={base_json},BS={base_slash_json};window.__DSH_PUBLIC_BASE__=BS;var emb=false;try{{emb=window.self!==window.top;}}catch(e){{emb=true;}}window.__SM75_EMBEDDED__=emb;var m="dark",fp=14;try{{var rm=localStorage.getItem("sm75.theme")||localStorage.getItem("sm75-color-mode");if(rm==="dark"||rm==="light")m=rm;var rfp=parseInt(localStorage.getItem("sm75.fontPx")||localStorage.getItem("sm75-font-size")||"14",10);if(isFinite(rfp)&&rfp>=12&&rfp<=17)fp=rfp;}}catch(e){{}}try{{var root=document.documentElement;root.lang="zh-CN";root.setAttribute("data-theme",m);root.setAttribute("data-sm75-embedded",emb?"1":"0");if(m==="dark")root.setAttribute("data-ds-dark-theme","true");else root.removeAttribute("data-ds-dark-theme");root.style.colorScheme=m;root.style.backgroundColor=m==="light"?"#f6f8fa":"#0b0e14";root.style.setProperty("--ui-font-px",fp+"px");root.style.setProperty("--ui-fs",String(fp/14));}}catch(e){{}}if(typeof crypto!=="undefined"&&typeof crypto.randomUUID!=="function"){{crypto.randomUUID=function(){{var b=new Uint8Array(16);if(typeof crypto.getRandomValues==="function")crypto.getRandomValues(b);else for(var i=0;i<16;i++)b[i]=Math.floor(Math.random()*256);b[6]=(b[6]&15)|64;b[8]=(b[8]&63)|128;var h="";for(var j=0;j<16;j++)h+=(b[j]<16?"0":"")+b[j].toString(16);return h.slice(0,8)+"-"+h.slice(8,12)+"-"+h.slice(12,16)+"-"+h.slice(16,20)+"-"+h.slice(20);}};}}var RE=/^\/(?:api|plugins|assets|open-in-app|sm75|ws)(?:\/|\?|$)|^\/manifest\.webmanifest(?:\?|$)/;function rw(u){{if(typeof u!=="string"||!u)return u;if(u===B||u.indexOf(BS)===0)return u;if(RE.test(u))return B+u;try{{var p=new URL(u,location.href);if(p.host===location.host&&(p.protocol==="http:"||p.protocol==="https:"||p.protocol==="ws:"||p.protocol==="wss:")){{if(p.pathname!==B&&p.pathname.indexOf(BS)!==0&&RE.test(p.pathname)){{p.pathname=B+p.pathname;return p.toString();}}}}}}catch(e){{}}return u;}}var ofetch=window.fetch;if(typeof ofetch==="function"){{window.fetch=function(input,init){{if(typeof input==="string")return ofetch.call(this,rw(input),init);if(input instanceof URL)return ofetch.call(this,rw(input.toString()),init);if(typeof Request!=="undefined"&&input instanceof Request){{var nu=rw(input.url);if(nu!==input.url)return ofetch.call(this,new Request(nu,input),init);}}return ofetch.call(this,input,init);}};}}var OES=window.EventSource;if(typeof OES==="function"){{window.EventSource=function(url,cfg){{var s=url instanceof URL?url.toString():String(url);return cfg!==undefined?new OES(rw(s),cfg):new OES(rw(s));}};window.EventSource.prototype=OES.prototype;window.EventSource.CONNECTING=OES.CONNECTING;window.EventSource.OPEN=OES.OPEN;window.EventSource.CLOSED=OES.CLOSED;}}var OWS=window.WebSocket;if(typeof OWS==="function"){{window.WebSocket=function(url,protos){{var s=url instanceof URL?url.toString():String(url);return protos!==undefined?new OWS(rw(s),protos):new OWS(rw(s));}};window.WebSocket.prototype=OWS.prototype;window.WebSocket.CONNECTING=OWS.CONNECTING;window.WebSocket.OPEN=OWS.OPEN;window.WebSocket.CLOSING=OWS.CLOSING;window.WebSocket.CLOSED=OWS.CLOSED;}}}})();</script>"##
    )
}

/// Fix #5: Clean HTML rewriting for DSH `0.4.0-rc.1`:
/// - Replaces any existing `<base ...>` tag (e.g. `<base href="./">`) or inserts immediately after
///   `<head>` with `<base href="/dsh/w/{ws_id}/">` followed by ONE clean bootstrap `<script>` and
///   `<style data-sm75-dsh-chrome="1">` token bridge.
/// - HTML-escapes `base_href` and escapes `</` inside inline script JSON literals (P2-1).
/// - NEVER blindly `.replace("\"/api/", ...)` across inline `<script>` bodies!
pub fn rewrite_dsh_html(html: &str, mount_prefix: &str) -> String {
    let prefix = normalize_mount_prefix(mount_prefix);
    let base_href = escape_html_attr(&format!("{prefix}/"));
    let injection = format!(
        "<base href=\"{base_href}\">{}{}",
        build_dsh_bootstrap_script(&prefix),
        DSH_CHROME_STYLE
    );

    let lower = html.to_ascii_lowercase();

    // 1. Replace existing `<base ...>` tag cleanly if present
    for (idx, _) in lower.match_indices("<base") {
        let next_b = lower.as_bytes().get(idx + 5).copied();
        if matches!(
            next_b,
            Some(b' ') | Some(b'\t') | Some(b'\n') | Some(b'\r') | Some(b'/') | Some(b'>')
        ) {
            if let Some(rel_end) = lower[idx..].find('>') {
                let tag_end = idx + rel_end + 1;
                let mut out = String::with_capacity(html.len() + injection.len());
                out.push_str(&html[..idx]);
                out.push_str(&injection);
                out.push_str(&html[tag_end..]);
                return out;
            }
        }
    }

    // 2. Otherwise insert immediately after `<head...>`
    for (head_start, _) in lower.match_indices("<head") {
        let after = lower.as_bytes().get(head_start + 5).copied();
        if matches!(
            after,
            Some(b'>') | Some(b' ') | Some(b'\t') | Some(b'\n') | Some(b'\r')
        ) {
            if let Some(rel_end) = lower[head_start..].find('>') {
                let insert_at = head_start + rel_end + 1;
                let mut out = String::with_capacity(html.len() + injection.len());
                out.push_str(&html[..insert_at]);
                out.push_str(&injection);
                out.push_str(&html[insert_at..]);
                return out;
            }
        }
    }

    // 3. Fallback if document has no `<head>`
    format!("{injection}{html}")
}

/// Extract `{ws_id}` from a `Referer` URL path containing `/dsh/w/{ws_id}/...`.
pub fn extract_ws_id_from_referer(referer: &str) -> Option<String> {
    let path = if let Some(scheme_pos) = referer.find("://") {
        let after = &referer[scheme_pos + 3..];
        let slash = after.find('/')?;
        &after[slash..]
    } else {
        referer
    };
    let rest = path.strip_prefix("/dsh/w/")?;
    let ws_id = rest
        .split(['/', '?', '#'])
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    if validate_safe_slug(ws_id, "工作区 ID").is_ok() {
        Some(ws_id.to_string())
    } else {
        None
    }
}

async fn connect_upstream_dsh_ws(
    ws_url: &str,
    cookie: &str,
    port: u16,
    client_protocol_header: Option<&str>,
) -> Result<(WebSocketStream<MaybeTlsStream<TcpStream>>, Option<String>), String> {
    let mut req = ws_url
        .into_client_request()
        .map_err(|e| format!("构造 WS 请求失败: {e}"))?;
    if !cookie.is_empty() {
        if let Ok(hv) = TungHeaderValue::from_str(cookie) {
            req.headers_mut()
                .insert(TungHeaderName::from_static("cookie"), hv);
        }
    }
    if let Ok(hv) = TungHeaderValue::from_str(&format!("http://127.0.0.1:{port}")) {
        req.headers_mut()
            .insert(TungHeaderName::from_static("origin"), hv);
    }
    if let Some(proto_hdr) = client_protocol_header.filter(|s| !s.trim().is_empty()) {
        if let Ok(hv) = TungHeaderValue::from_str(proto_hdr) {
            req.headers_mut()
                .insert(TungHeaderName::from_static("sec-websocket-protocol"), hv);
        }
    }

    let (upstream_ws, response) = tokio_tungstenite::connect_async(req)
        .await
        .map_err(|e| e.to_string())?;
    let negotiated = response
        .headers()
        .get("sec-websocket-protocol")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    Ok((upstream_ws, negotiated))
}

async fn pump_connected_dsh_websocket(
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
                    if let Err(err) = up_tx.send(mapped).await {
                        tracing::debug!(%err, "DSH WS client->upstream send closed");
                        break;
                    }
                }
                Err(err) => {
                    tracing::debug!(%err, "DSH WS client receive error");
                    break;
                }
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
                    if let Err(err) = client_tx.send(mapped).await {
                        tracing::debug!(%err, "DSH WS upstream->client send closed");
                        break;
                    }
                }
                Err(err) => {
                    tracing::debug!(%err, "DSH WS upstream receive error");
                    break;
                }
            }
        }
    };

    tokio::select! {
        _ = c2u => {}
        _ = u2c => {}
    }
}

/// Strictly canonicalize and jail workspace file downloads inside
/// `<dsh_root>/users/<user_id>/<workspace_id>/workspace/`.
/// NEVER allows reading `home/`, `..` traversal, or symlink escapes!
pub fn resolve_workspace_file(
    dsh_root: &Path,
    user_id: &str,
    workspace_id: &str,
    requested_path: &str,
) -> AppResult<PathBuf> {
    validate_safe_slug(user_id, "用户 ID")?;
    validate_safe_slug(workspace_id, "工作区 ID")?;

    let raw = requested_path.trim();
    if raw.is_empty() || raw.contains('\0') || raw.contains('\\') {
        return Err(AppError::forbidden(
            "path_jail_violation",
            "非法文件路径",
        ));
    }

    let req_path = Path::new(raw);
    for comp in req_path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(AppError::forbidden(
                "path_jail_violation",
                "禁止路径穿越访问工作区外文件",
            ));
        }
    }

    let workspace_dir = dsh_root
        .join("users")
        .join(user_id)
        .join(workspace_id)
        .join("workspace");
    let canon_workspace = fs::canonicalize(&workspace_dir)
        .map_err(|_| AppError::NotFound("工作区目录尚未初始化".to_string()))?;

    let candidate = if req_path.is_absolute() {
        req_path.to_path_buf()
    } else {
        canon_workspace.join(req_path)
    };

    if req_path.is_absolute()
        && !candidate.starts_with(&canon_workspace)
        && !candidate.starts_with(&workspace_dir)
    {
        return Err(AppError::forbidden(
            "path_jail_violation",
            "路径超出当前用户工作区范围",
        ));
    }

    let canon_target = fs::canonicalize(&candidate)
        .map_err(|_| AppError::NotFound("请求的文件不存在".to_string()))?;

    if !canon_target.starts_with(&canon_workspace) {
        return Err(AppError::forbidden(
            "path_jail_violation",
            "禁止读取工作区之外或 home 目录内的文件",
        ));
    }

    let meta = fs::metadata(&canon_target)
        .map_err(|_| AppError::NotFound("请求的文件不存在".to_string()))?;
    if !meta.is_file() {
        return Err(AppError::BadRequest("目标路径不是普通文件".to_string()));
    }
    Ok(canon_target)
}

pub fn ensure_user_workspace_dirs(
    dsh_root: &Path,
    user_id: &str,
    workspace_id: &str,
) -> AppResult<(PathBuf, PathBuf)> {
    validate_safe_slug(user_id, "用户 ID")?;
    validate_safe_slug(workspace_id, "工作区 ID")?;
    let base = dsh_root.join("users").join(user_id).join(workspace_id);
    let home = base.join("home");
    let work = base.join("workspace");
    fs::create_dir_all(&home)
        .map_err(|e| AppError::Internal(format!("创建 DSH home 目录失败: {e}")))?;
    fs::create_dir_all(&work)
        .map_err(|e| AppError::Internal(format!("创建 DSH workspace 目录失败: {e}")))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&home, fs::Permissions::from_mode(0o700));
        let _ = fs::set_permissions(&work, fs::Permissions::from_mode(0o700));
        if unsafe { libc::geteuid() } == 0 {
            for dir in [&home, &work] {
                if let Ok(c_path) = std::ffi::CString::new(dir.to_string_lossy().as_bytes()) {
                    unsafe {
                        libc::chown(c_path.as_ptr(), 1000, 1000);
                    }
                }
            }
        }
    }
    Ok((home, work))
}

fn pick_ephemeral_port() -> AppResult<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| AppError::Internal(format!("分配环回端口失败: {e}")))?;
    let port = listener
        .local_addr()
        .map_err(|e| AppError::Internal(format!("读取端口失败: {e}")))?
        .port();
    Ok(port)
}

/// Extract the DSH bootstrap token from `SM75_DSH_READY {"port":...,"token":"...","pid":...}`
/// emitted by `launch-worker.mjs`, falling back to `?token=` / `&token=` URL logs.
pub fn extract_dsh_token(log_text: &str) -> Option<String> {
    let mut found = None;
    for line in log_text.lines() {
        if let Some(idx) = line.find("SM75_DSH_READY ") {
            let json_part = line[idx + "SM75_DSH_READY ".len()..].trim();
            if let Ok(val) = serde_json::from_str::<Value>(json_part) {
                if let Some(tok) = val.get("token").and_then(Value::as_str) {
                    let clean = tok.trim();
                    if !clean.is_empty() && !clean.bytes().any(|b| b <= 0x20 || b == 0x7f) {
                        found = Some(clean.to_string());
                    }
                }
            }
        }
    }
    if found.is_some() {
        return found;
    }

    for marker in ["?token=", "&token="] {
        for (idx, _) in log_text.match_indices(marker) {
            let rest = &log_text[idx + marker.len()..];
            let tok: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
                .collect();
            if tok.len() >= 8 {
                found = Some(tok);
            }
        }
    }
    found
}

/// Strip or redact any `SM75_DSH_READY` or `token=` secret before persisting DSH logs to disk.
pub fn redact_dsh_log_line(line: &str) -> Option<String> {
    if line.contains("SM75_DSH_READY") {
        return None;
    }
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(pos) = rest.find("token=") {
        out.push_str(&rest[..pos + "token=".len()]);
        out.push_str("[REDACTED]");
        let after = &rest[pos + "token=".len()..];
        let skip = after
            .bytes()
            .take_while(|b| !matches!(b, b'&' | b' ' | b'\t' | b'\r' | b'\n' | b'"' | b'\''))
            .count();
        rest = &after[skip..];
    }
    out.push_str(rest);
    Some(out)
}

fn open_private_dsh_log(path: &Path) -> std::io::Result<fs::File> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts.open(path)?;
    set_private_file_perms(path);
    Ok(file)
}

fn spawn_dsh_log_collector<R>(
    stream: R,
    log_path: PathBuf,
    buf: Arc<parking_lot::Mutex<String>>,
    token_tx: Arc<parking_lot::Mutex<Option<oneshot::Sender<String>>>>,
) where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        while let Ok(n) = reader.read_line(&mut line).await {
            if n == 0 {
                break;
            }
            if let Some(tok) = extract_dsh_token(&line) {
                let tx_opt = token_tx.lock().take();
                if let Some(tx) = tx_opt {
                    let _ = tx.send(tok);
                }
            }
            if let Some(redacted) = redact_dsh_log_line(&line) {
                {
                    let mut guard = buf.lock();
                    guard.push_str(&redacted);
                    truncate_utf8_tail_in_place(&mut guard, 64_000);
                }
                if let Ok(mut f) = open_private_dsh_log(&log_path) {
                    let _ = f.write_all(redacted.as_bytes());
                }
            }
            line.clear();
        }
    });
}

async fn terminate_dsh_child(child: &mut Child) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        unsafe {
            libc::kill(-(pid as libc::pid_t), libc::SIGTERM);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = child.start_kill();
    }
    if tokio::time::timeout(Duration::from_secs(5), child.wait())
        .await
        .is_err()
    {
        #[cfg(unix)]
        if let Some(pid) = child.id() {
            unsafe {
                libc::kill(-(pid as libc::pid_t), libc::SIGKILL);
            }
        }
        let _ = child.kill().await;
        let _ = child.wait().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use tokio::net::TcpListener as TokioTcpListener;

    #[test]
    fn test_build_dsh_provider_and_default_model_qwen4() {
        let info = DshModelInfo {
            model: "Qwen4-35B-A3B-NVFP4".to_string(),
            arch: "qwen4".to_string(),
            allow_image: true,
            context_window: Some(262_144),
        };
        let (provider, default_model) =
            build_dsh_provider_and_default_model("http://127.0.0.1:8000", &info);

        assert_eq!(provider["baseURL"], "http://127.0.0.1:8000/v1");
        assert_eq!(provider["apiKeyEnv"], "SM75_ENGINE_KEY");
        assert_eq!(provider["api"], "openai-completions");
        assert_eq!(provider["reasoning"], "high");
        assert_eq!(
            provider["thinkingBudgets"],
            json!({ "low": 1024, "medium": 4096, "high": 16384 })
        );
        assert_eq!(
            provider["compat"],
            json!({ "supportsDeveloperRole": false, "maxTokensField": "max_tokens" })
        );

        assert_eq!(default_model["provider"], "sm75-local");
        assert_eq!(default_model["model"], "Qwen4-35B-A3B-NVFP4");
        assert_eq!(default_model["reasoningEffort"], "high");

        let model = &provider["models"][0];
        assert!(
            model.get("reasoning").is_none(),
            "must never emit obsolete model.reasoning boolean"
        );
        assert!(
            model.get("defaultReasoningEffort").is_none(),
            "must never emit invalid model.defaultReasoningEffort"
        );
        assert_eq!(model["id"], "Qwen4-35B-A3B-NVFP4");
        assert_eq!(model["input"], json!(["text", "image"]));
        assert_eq!(model["contextWindow"], 262_144);
        assert_eq!(
            model["reasoningEfforts"],
            json!({ "off": null, "low": "low", "high": "high", "xhigh": "xhigh" })
        );
        assert_eq!(model["reasoningEfforts"].get("off"), Some(&Value::Null));
        assert_eq!(model["compat"]["thinkingFormat"], "chat-template");
        assert_eq!(
            model["compat"]["chatTemplateKwargs"]["enable_thinking"]["$var"],
            "thinking.enabled"
        );
        assert_eq!(
            model["compat"]["chatTemplateKwargs"]["reasoning_effort"]["$var"],
            "thinking.effort"
        );
        assert_eq!(
            model["compat"]["chatTemplateKwargs"]["reasoning_effort"]["omitWhenOff"],
            true
        );

        // Also verify passing an already-/v1-suffixed or /internal/dsh-v1 base URL does not double-append /v1.
        let (provider_v1, _) =
            build_dsh_provider_and_default_model("http://127.0.0.1:8000/v1/", &info);
        assert_eq!(provider_v1["baseURL"], "http://127.0.0.1:8000/v1");

        let (provider_internal, _) =
            build_dsh_provider_and_default_model("http://127.0.0.1:1616/internal/dsh-v1", &info);
        assert_eq!(
            provider_internal["baseURL"],
            "http://127.0.0.1:1616/internal/dsh-v1"
        );
    }

    #[test]
    fn test_internal_proxy_token_registry_and_base_url() {
        let mut cfg = ConsoleConfig::default();
        cfg.port = 1816;
        let pool = DshWorkerPool::new(cfg);
        assert_eq!(
            pool.internal_dsh_v1_base_url(),
            "http://127.0.0.1:1816/internal/dsh-v1"
        );
        assert!(pool.verify_proxy_token("dsh-int-unknown").is_none());

        let tok = "dsh-int-unit-test-token-abc123";
        pool.register_proxy_token(
            tok,
            DshProxyIdentity {
                user_id: "u-alice".to_string(),
                workspace_id: "ws-main".to_string(),
                role: "admin".to_string(),
            },
        );
        let id = pool.verify_proxy_token(tok).expect("token must verify");
        assert_eq!(id.user_id, "u-alice");
        assert_eq!(id.workspace_id, "ws-main");
        assert_eq!(id.role, "admin");

        pool.revoke_proxy_token(tok);
        assert!(pool.verify_proxy_token(tok).is_none());
    }

    #[test]
    fn test_build_dsh_provider_and_default_model_muse_glimmer() {
        let info = DshModelInfo {
            model: "Muse-Glimmer-1.5-30B".to_string(),
            arch: "muse_glimmer".to_string(),
            allow_image: false,
            context_window: Some(131_072),
        };
        let (provider, default_model) =
            build_dsh_provider_and_default_model("http://127.0.0.1:8000", &info);

        assert_eq!(provider["reasoning"], "xhigh");
        assert_eq!(default_model["reasoningEffort"], "xhigh");
        assert_eq!(
            provider["thinkingBudgets"],
            json!({ "low": 1024, "medium": 4096, "high": 16384 })
        );

        let model = &provider["models"][0];
        assert!(model.get("reasoning").is_none());
        assert!(model.get("defaultReasoningEffort").is_none());
        assert_eq!(model["input"], json!(["text"]));
        assert_eq!(
            model["reasoningEfforts"],
            json!({ "off": null, "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh" })
        );
        assert_eq!(model["reasoningEfforts"].get("off"), Some(&Value::Null));
        assert_eq!(model["compat"]["thinkingFormat"], "chat-template");
        assert_eq!(
            model["compat"]["chatTemplateKwargs"]["reasoning_effort"]["omitWhenOff"],
            true
        );
    }

    #[test]
    fn test_build_dsh_provider_and_default_model_qwen38() {
        let info = DshModelInfo {
            model: "Qwen3.8-27B-FP8".to_string(),
            arch: "qwen38".to_string(),
            allow_image: false,
            context_window: None,
        };
        let (provider, default_model) =
            build_dsh_provider_and_default_model("http://127.0.0.1:8000", &info);

        assert_eq!(provider["reasoning"], "high");
        assert_eq!(default_model["reasoningEffort"], "high");
        assert_eq!(
            provider["thinkingBudgets"],
            json!({ "low": 1024, "medium": 4096, "high": 16384 })
        );

        let model = &provider["models"][0];
        assert!(model.get("reasoning").is_none());
        assert!(model.get("defaultReasoningEffort").is_none());
        assert!(model.get("contextWindow").is_none());
        assert_eq!(
            model["reasoningEfforts"],
            json!({ "off": null, "low": "low", "medium": "medium", "high": "high" })
        );
        assert_eq!(model["reasoningEfforts"].get("off"), Some(&Value::Null));
        assert_eq!(model["compat"]["thinkingFormat"], "qwen-chat-template");
        assert_eq!(
            model["compat"]["thinkingTokenBudgetField"],
            "thinking_token_budget"
        );
    }

    #[tokio::test]
    async fn test_workspace_dirs_for_and_cold_get_running_worker() {
        let tmp = std::env::temp_dir().join(format!("sm75-dsh-pool-test-{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let cfg = ConsoleConfig {
            root_dir: tmp.clone(),
            dsh_root: tmp.join("dsh"),
            ..ConsoleConfig::default()
        };
        let pool = DshWorkerPool::new(cfg);

        assert!(pool.get_running_worker("alice", "ws-1").await.is_none());

        let (home, work) = pool.workspace_dirs_for("alice", "ws-1").unwrap();
        assert!(home.is_dir());
        assert!(work.is_dir());
        assert!(home.ends_with("home"));
        assert!(work.ends_with("workspace"));

        assert!(pool.workspace_dirs_for("../escape", "ws-1").is_err());
        assert!(pool.workspace_dirs_for("alice", "../escape").is_err());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn test_call_worker_control_json_auth_errors_and_cookie_recovery() {
        let app = Router::new()
            .route(
                "/",
                get(|| async {
                    let mut resp = StatusCode::FOUND.into_response();
                    resp.headers_mut().insert(
                        header::SET_COOKIE,
                        HeaderValue::from_static("dsh_session=fresh_cookie; Path=/; HttpOnly"),
                    );
                    resp
                }),
            )
            .route(
                "/sm75/capabilities",
                get(|headers: HeaderMap| async move {
                    let auth = headers
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    let cookie = headers
                        .get(header::COOKIE)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    if auth != "Bearer ctrl-secret" || cookie != "dsh_session=fresh_cookie" {
                        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "Unauthorized" })))
                            .into_response();
                    }
                    (StatusCode::OK, Json(json!({ "ok": true, "role": "admin" }))).into_response()
                }),
            )
            .route(
                "/sm75/plugins/toggle",
                post(|| async {
                    (
                        StatusCode::FORBIDDEN,
                        Json(json!({ "error": "仅管理员可管理工作台插件" })),
                    )
                }),
            );

        let listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let pool = DshWorkerPool::new(ConsoleConfig::default());
        let ep = WorkerEndpoint {
            key: WorkerKey {
                user_id: "alice".to_string(),
                workspace_id: "ws-1".to_string(),
            },
            port: addr.port(),
            cookie: "dsh_session=stale_cookie".to_string(),
            control_key: "ctrl-secret".to_string(),
            bootstrap_token: Some("boot-token-12345".to_string()),
        };

        // Stale cookie triggers 401 -> exchange /?token=... -> retries with fresh_cookie -> 200 OK
        let caps = pool
            .call_worker_control_json(&ep, Method::GET, "/sm75/capabilities", None)
            .await
            .unwrap();
        assert_eq!(caps["ok"], true);
        assert_eq!(caps["role"], "admin");

        // 403 maps cleanly to AppError::Forbidden
        let err = pool
            .call_worker_control_json(
                &ep,
                Method::POST,
                "/sm75/plugins/toggle",
                Some(json!({ "id": "demo", "enabled": false })),
            )
            .await
            .unwrap_err();
        assert!(matches!(err, AppError::Forbidden { .. }));
    }

    #[test]
    fn test_dsh_ssr_zero_sidebar_css_and_zh_cn_bootstrap() {
        let rewritten = rewrite_dsh_html("<html><head></head><body></body></html>", "/dsh/w/ws-1");
        assert!(
            rewritten.contains(r#"root.lang="zh-CN";"#),
            "bootstrap must set root.lang to zh-CN before DSH boots"
        );
        assert!(rewritten.contains(r#"html[data-sm75-embedded="1"]"#));
        assert!(rewritten.contains("--dsh-sidebar-width: 0px;"));
        assert!(rewritten.contains("--sidebar-left-width: 0px;"));
        assert!(rewritten.contains(r#"aside:has([data-slot="sidebar.workspaces"])"#));
        assert!(rewritten.contains(r#"aside:has([data-slot="sidebar.session.action"])"#));
        assert!(rewritten.contains(r#"aside:has([data-slot="sidebar.panellist"])"#));
        assert!(rewritten.contains(r#"[data-sidebar="left"]"#));
        assert!(rewritten.contains(r#"[data-slot="sidebar.left.toggle"]"#));
        assert!(rewritten.contains(r#"+ [role="separator"]"#));
        assert!(
            !rewritten.contains(r#"[data-sidebar="right"]"#),
            "right sidebar must remain untouched"
        );
    }

    #[tokio::test]
    async fn test_proxy_http_accept_language_default_and_sessions_control_methods() {
        use axum::routing::patch;
        let app = Router::new()
            .route(
                "/echo-lang",
                get(|headers: HeaderMap| async move {
                    let lang = headers
                        .get(header::ACCEPT_LANGUAGE)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    Json(json!({ "acceptLanguage": lang }))
                }),
            )
            .route(
                "/sm75/sessions/sess-1",
                patch(|headers: HeaderMap, Json(body): Json<Value>| async move {
                    let auth = headers
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    if auth != "Bearer ctrl-secret" {
                        return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "Unauthorized" })))
                            .into_response();
                    }
                    (
                        StatusCode::OK,
                        Json(json!({
                            "ok": true,
                            "session": {
                                "id": "sess-1",
                                "title": body.get("title").cloned().unwrap_or(Value::Null),
                                "archived": body.get("archived").cloned().unwrap_or(json!(false))
                            }
                        })),
                    )
                        .into_response()
                })
                .delete(|| async {
                    (
                        StatusCode::CONFLICT,
                        Json(json!({ "error": "会话正在运行，请先停止任务" })),
                    )
                }),
            );

        let listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let pool = DshWorkerPool::new(ConsoleConfig::default());
        let ep = WorkerEndpoint {
            key: WorkerKey {
                user_id: "alice".to_string(),
                workspace_id: "ws-1".to_string(),
            },
            port: addr.port(),
            cookie: "dsh_session=ok".to_string(),
            control_key: "ctrl-secret".to_string(),
            bootstrap_token: None,
        };

        // Missing Accept-Language gets zh-CN,zh;q=0.9 injected
        let resp_default = pool
            .proxy_http(
                &ep,
                "/dsh/w/ws-1",
                Method::GET,
                "/echo-lang",
                None,
                &HeaderMap::new(),
                Vec::new(),
            )
            .await
            .unwrap();
        let bytes_default = axum::body::to_bytes(resp_default.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let val_default: Value = serde_json::from_slice(&bytes_default).unwrap();
        assert_eq!(val_default["acceptLanguage"], "zh-CN,zh;q=0.9");

        // Explicit client Accept-Language is preserved verbatim
        let mut custom_headers = HeaderMap::new();
        custom_headers.insert(
            header::ACCEPT_LANGUAGE,
            HeaderValue::from_static("en-US,en;q=0.8"),
        );
        let resp_custom = pool
            .proxy_http(
                &ep,
                "/dsh/w/ws-1",
                Method::GET,
                "/echo-lang",
                None,
                &custom_headers,
                Vec::new(),
            )
            .await
            .unwrap();
        let bytes_custom = axum::body::to_bytes(resp_custom.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let val_custom: Value = serde_json::from_slice(&bytes_custom).unwrap();
        assert_eq!(val_custom["acceptLanguage"], "en-US,en;q=0.8");

        // PATCH works via call_worker_control_json
        let patched = pool
            .call_worker_control_json(
                &ep,
                Method::PATCH,
                "/sm75/sessions/sess-1",
                Some(json!({ "title": "Renamed", "archived": true })),
            )
            .await
            .unwrap();
        assert_eq!(patched["session"]["title"], "Renamed");
        assert_eq!(patched["session"]["archived"], true);

        // DELETE 409 conflict error message is preserved cleanly
        let del_err = pool
            .call_worker_control_json(&ep, Method::DELETE, "/sm75/sessions/sess-1", None)
            .await
            .unwrap_err();
        match del_err {
            AppError::Conflict(msg) => assert!(msg.contains("会话正在运行")),
            other => panic!("expected Conflict, got {other:?}"),
        }
    }

    #[test]
    fn test_pillar4_static_asset_caching_and_tiered_backoff() {
        assert_eq!(tiered_ready_backoff_ms(0), 25);
        assert_eq!(tiered_ready_backoff_ms(7), 25);
        assert_eq!(tiered_ready_backoff_ms(8), 50);
        assert_eq!(tiered_ready_backoff_ms(17), 50);
        assert_eq!(tiered_ready_backoff_ms(18), 100);

        let mut upstream = reqwest::header::HeaderMap::new();
        upstream.insert(
            reqwest::header::ETAG,
            reqwest::header::HeaderValue::from_static(r#""abc123""#),
        );
        upstream.insert(
            reqwest::header::LAST_MODIFIED,
            reqwest::header::HeaderValue::from_static("Wed, 21 Oct 2026 07:28:00 GMT"),
        );

        // Content-hashed static assets -> private, max-age=31536000, immutable
        let asset_hdrs = sanitize_dsh_response_headers_with_context(
            &upstream,
            4000,
            "/dsh/w/ws-1",
            "/assets/index-B7xK9f2a.js",
            StatusCode::OK,
            "application/javascript",
            false,
            false,
        );
        assert_eq!(
            asset_hdrs.get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("private, max-age=31536000, immutable")
        );

        // Plugin client bundle -> private, no-cache preserving ETag & Last-Modified
        let plugin_hdrs = sanitize_dsh_response_headers_with_context(
            &upstream,
            4000,
            "/dsh/w/ws-1",
            "/plugins/@deepseek-ai/dsh-client-ui-conversation/client.js",
            StatusCode::OK,
            "application/javascript",
            false,
            false,
        );
        assert_eq!(
            plugin_hdrs.get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("private, no-cache")
        );
        assert_eq!(
            plugin_hdrs.get(header::ETAG).and_then(|v| v.to_str().ok()),
            Some(r#""abc123""#)
        );
        assert!(plugin_hdrs.get(header::LAST_MODIFIED).is_some());

        // HTML, API, and 401/404 responses strictly stay no-store
        let html_hdrs = sanitize_dsh_response_headers_with_context(
            &upstream,
            4000,
            "/dsh/w/ws-1",
            "/",
            StatusCode::OK,
            "text/html",
            true,
            false,
        );
        assert_eq!(
            html_hdrs.get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("no-store")
        );
        let auth_err_hdrs = sanitize_dsh_response_headers_with_context(
            &upstream,
            4000,
            "/dsh/w/ws-1",
            "/assets/index-B7xK9f2a.js",
            StatusCode::UNAUTHORIZED,
            "application/javascript",
            false,
            false,
        );
        assert_eq!(
            auth_err_hdrs.get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("no-store")
        );

        // SSE stays no-cache + X-Accel-Buffering: no
        let sse_hdrs = sanitize_dsh_response_headers_with_context(
            &upstream,
            4000,
            "/dsh/w/ws-1",
            "/plugins/events",
            StatusCode::OK,
            "text/event-stream",
            false,
            true,
        );
        assert_eq!(
            sse_hdrs.get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("no-cache")
        );
        assert_eq!(
            sse_hdrs.get("x-accel-buffering").and_then(|v| v.to_str().ok()),
            Some("no")
        );
    }

    #[tokio::test]
    async fn test_proxy_http_gzip_passthrough_only_on_static_assets() {
        let app = Router::new()
            .route(
                "/assets/app-deadbeef.js",
                get(|headers: HeaderMap| async move {
                    let ae = headers
                        .get(header::ACCEPT_ENCODING)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    (
                        [(header::CONTENT_TYPE, "application/javascript")],
                        ae,
                    )
                }),
            )
            .route(
                "/plugins/sm75-brand/client.js",
                get(|headers: HeaderMap| async move {
                    let ae = headers
                        .get(header::ACCEPT_ENCODING)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    (
                        [(header::CONTENT_TYPE, "application/javascript")],
                        ae,
                    )
                }),
            )
            .route(
                "/",
                get(|headers: HeaderMap| async move {
                    let ae = headers
                        .get(header::ACCEPT_ENCODING)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    (
                        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
                        format!("<html><head></head><body>{ae}</body></html>"),
                    )
                }),
            );

        let listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let pool = DshWorkerPool::new(ConsoleConfig::default());
        let ep = WorkerEndpoint {
            key: WorkerKey {
                user_id: "alice".to_string(),
                workspace_id: "ws-1".to_string(),
            },
            port: addr.port(),
            cookie: "dsh_session=ok".to_string(),
            control_key: "ctrl-secret".to_string(),
            bootstrap_token: None,
        };

        let mut gzip_hdrs = HeaderMap::new();
        gzip_hdrs.insert(header::ACCEPT_ENCODING, HeaderValue::from_static("gzip, deflate, br"));

        let r_asset = pool
            .proxy_http(&ep, "/dsh/w/ws-1", Method::GET, "/assets/app-deadbeef.js", None, &gzip_hdrs, Vec::new())
            .await
            .unwrap();
        assert_eq!(
            r_asset.headers().get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("private, max-age=31536000, immutable")
        );
        let b_asset = axum::body::to_bytes(r_asset.into_body(), 65536).await.unwrap();
        assert_eq!(std::str::from_utf8(&b_asset).unwrap(), "gzip");

        let r_plugin = pool
            .proxy_http(&ep, "/dsh/w/ws-1", Method::GET, "/plugins/sm75-brand/client.js", None, &gzip_hdrs, Vec::new())
            .await
            .unwrap();
        assert_eq!(
            r_plugin.headers().get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("private, no-cache")
        );
        let b_plugin = axum::body::to_bytes(r_plugin.into_body(), 65536).await.unwrap();
        assert_eq!(std::str::from_utf8(&b_plugin).unwrap(), "gzip");

        let r_html = pool
            .proxy_http(&ep, "/dsh/w/ws-1", Method::GET, "/", None, &gzip_hdrs, Vec::new())
            .await
            .unwrap();
        assert_eq!(
            r_html.headers().get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
            Some("no-store")
        );
        let b_html = axum::body::to_bytes(r_html.into_body(), 65536).await.unwrap();
        assert!(std::str::from_utf8(&b_html).unwrap().contains("<body>identity</body>"));
    }

    #[tokio::test]
    async fn test_fast_readiness_warm_endpoint_and_stop_user_workers() {
        let pool = DshWorkerPool::new(ConsoleConfig::default());
        assert!(!pool.is_worker_ready("alice", "ws-1").await);
        assert!(pool.get_warm_endpoint("alice", "ws-1").await.is_none());

        // Populate a synthetic warm entry to verify lock-free fast-path and prewarmed_only flip.
        let key = WorkerKey {
            user_id: "alice".to_string(),
            workspace_id: "ws-1".to_string(),
        };
        let prewarm_flag = Arc::new(AtomicBool::new(true));
        let last_active = Arc::new(AtomicI64::new(1000));
        let last_check = Arc::new(AtomicI64::new(now_ms()));
        pool.warm_cache.write().insert(
            key.clone(),
            WarmWorkerEntry {
                endpoint: WorkerEndpoint {
                    key: key.clone(),
                    port: 49999,
                    cookie: "dsh=ok".to_string(),
                    control_key: "ctrl".to_string(),
                    bootstrap_token: None,
                },
                synced_model: DshModelInfo {
                    model: "m".to_string(),
                    arch: "qwen4".to_string(),
                    allow_image: false,
                    context_window: None,
                },
                ready: true,
                last_active_ms: Arc::clone(&last_active),
                last_health_check_ms: last_check,
                prewarmed_only: Arc::clone(&prewarm_flag),
            },
        );

        assert!(pool.is_worker_ready("alice", "ws-1").await);
        let ep = pool
            .get_warm_endpoint("alice", "ws-1")
            .await
            .expect("warm endpoint should be returned");
        assert_eq!(ep.port, 49999);
        assert!(!prewarm_flag.load(Ordering::Relaxed), "real proxy hit must clear prewarmed_only");
        assert!(last_active.load(Ordering::Relaxed) > 1000);

        // stop_user_workers bumps user_epochs and clears all workers for that user.
        assert_eq!(pool.current_user_epoch("alice"), 0);
        pool.stop_user_workers("alice").await;
        assert_eq!(pool.current_user_epoch("alice"), 1);
        assert!(!pool.is_worker_ready("alice", "ws-1").await);
        assert!(pool.get_warm_endpoint("alice", "ws-1").await.is_none());

        // stop_workspace_workers & stop_user_workspace_worker clear targeted entries cleanly.
        let key_bob = WorkerKey {
            user_id: "bob".to_string(),
            workspace_id: "ws-shared".to_string(),
        };
        pool.warm_cache.write().insert(
            key_bob.clone(),
            WarmWorkerEntry {
                endpoint: WorkerEndpoint {
                    key: key_bob.clone(),
                    port: 49998,
                    cookie: "dsh=ok".to_string(),
                    control_key: "ctrl".to_string(),
                    bootstrap_token: None,
                },
                synced_model: DshModelInfo {
                    model: "m".to_string(),
                    arch: "qwen4".to_string(),
                    allow_image: false,
                    context_window: None,
                },
                ready: true,
                last_active_ms: Arc::new(AtomicI64::new(now_ms())),
                last_health_check_ms: Arc::new(AtomicI64::new(now_ms())),
                prewarmed_only: Arc::new(AtomicBool::new(false)),
            },
        );
        assert!(pool.is_worker_ready("bob", "ws-shared").await);
        pool.stop_workspace_workers("ws-shared").await;
        assert!(!pool.is_worker_ready("bob", "ws-shared").await);
        pool.stop_user_workspace_worker("bob", "ws-shared").await;
    }
}
