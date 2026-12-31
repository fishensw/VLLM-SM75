use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use rand::rngs::OsRng;
use rand::RngCore;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use subtle::ConstantTimeEq;

pub const CONSOLE_VERSION: &str = "0.2.2";

#[derive(Debug, Clone)]
pub struct ConsoleConfig {
    pub host: String,
    pub port: u16,
    pub root_dir: PathBuf,
    pub web_dist_dir: PathBuf,
    pub rt_bin: PathBuf,
    pub engine_host: String,
    pub engine_port: u16,
    pub dsh_root: PathBuf,
    pub dsh_worker_script: PathBuf,
    pub dsh_max_workers: usize,
    pub dsh_idle_secs: u64,
    pub dsh_prewarm: bool,
    pub dsh_min_warm_workers: usize,
    pub dsh_compile_cache_dir: Option<PathBuf>,
    pub bench_socket: PathBuf,
    pub benchlocal_runtime_dir: PathBuf,
    pub speedtest_app_dir: PathBuf,
    pub speedtest_server_script: PathBuf,
    pub speedtest_port: u16,
    pub session_ttl_secs: u64,
    pub trusted_proxies: Vec<IpAddr>,
    pub version: String,
    pub single_container: bool,
    pub tools_python: String,
}

impl Default for ConsoleConfig {
    fn default() -> Self {
        let single_container = std::env::var("SM75_SINGLE_CONTAINER").as_deref() == Ok("1");
        let default_host = if single_container {
            "0.0.0.0"
        } else {
            "127.0.0.1"
        };
        let session_ttl_secs = std::env::var("SM75_SESSION_TTL_SECONDS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(43_200)
            .clamp(60, 2_592_000);
        let trusted_proxies = std::env::var("SM75_TRUSTED_PROXIES")
            .unwrap_or_default()
            .split(',')
            .filter_map(|s| s.trim().parse::<IpAddr>().ok())
            .map(normalize_ip)
            .collect();

        let dsh_max_workers = std::env::var("SM75_DSH_MAX_WORKERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, 32);
        let dsh_prewarm = resolve_dsh_prewarm(std::env::var("SM75_DSH_PREWARM").ok().as_deref());
        let dsh_min_warm_workers = resolve_dsh_min_warm_workers(
            std::env::var("SM75_DSH_MIN_WARM_WORKERS").ok().as_deref(),
            dsh_max_workers,
        );
        let dsh_compile_cache_dir = resolve_dsh_compile_cache_dir(
            std::env::var("NODE_COMPILE_CACHE").ok().as_deref(),
            Path::new(DEFAULT_DSH_COMPILE_CACHE_DIR),
        );

        Self {
            host: std::env::var("SM75_CONSOLE_HOST").unwrap_or_else(|_| default_host.to_string()),
            port: std::env::var("SM75_CONSOLE_PORT")
                .ok()
                .and_then(|v| v.parse::<u16>().ok())
                .unwrap_or(1616),
            root_dir: PathBuf::from(
                std::env::var("SM75_CONSOLE_ROOT").unwrap_or_else(|_| "/data".to_string()),
            ),
            web_dist_dir: PathBuf::from(
                std::env::var("SM75_WEB_DIST_DIR")
                    .unwrap_or_else(|_| "/opt/sm75-workbench/web-dist".to_string()),
            ),
            rt_bin: PathBuf::from(
                std::env::var("SM75_RT_BIN")
                    .unwrap_or_else(|_| "/usr/local/bin/sm75-rt".to_string()),
            ),
            engine_host: "127.0.0.1".to_string(),
            engine_port: std::env::var("SM75_ENGINE_PORT")
                .ok()
                .and_then(|v| v.parse::<u16>().ok())
                .unwrap_or(8000),
            dsh_root: PathBuf::from(
                std::env::var("SM75_DSH_ROOT").unwrap_or_else(|_| "/dsh".to_string()),
            ),
            dsh_worker_script: PathBuf::from(
                std::env::var("SM75_DSH_WORKER_SCRIPT")
                    .unwrap_or_else(|_| "/opt/sm75-workbench/dsh-worker/launch-worker.mjs".to_string()),
            ),
            dsh_max_workers,
            dsh_idle_secs: std::env::var("SM75_DSH_IDLE_SECS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(3600)
                .clamp(60, 86_400),
            dsh_prewarm,
            dsh_min_warm_workers,
            dsh_compile_cache_dir,
            bench_socket: resolve_bench_socket(
                std::env::var("SM75_BENCH_BROKER_SOCKET").ok().as_deref(),
                std::env::var("SM75_HOST_BROKER_SOCKET").ok().as_deref(),
            ),
            benchlocal_runtime_dir: PathBuf::from(
                std::env::var("SM75_BENCHLOCAL_RUNTIME")
                    .unwrap_or_else(|_| "/opt/sm75-workbench/benchlocal-native".to_string()),
            ),
            speedtest_app_dir: PathBuf::from(
                std::env::var("SM75_SPEEDTEST_APP_DIR")
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
                    .unwrap_or_else(|| "/opt/sm75-workbench/llm-speedtest".to_string()),
            ),
            speedtest_server_script: PathBuf::from(
                std::env::var("SM75_SPEEDTEST_SERVER_SCRIPT")
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
                    .unwrap_or_else(|| {
                        "/opt/sm75-workbench/console/original-test-server.py".to_string()
                    }),
            ),
            speedtest_port: resolve_speedtest_port(
                std::env::var("SM75_SPEEDTEST_PORT").ok().as_deref(),
            ),
            session_ttl_secs,
            trusted_proxies,
            version: std::env::var("SM75_VERSION")
                .unwrap_or_else(|_| format!("v{CONSOLE_VERSION}-ultra")),
            single_container,
            tools_python: std::env::var("SM75_TOOLS_PYTHON")
                .unwrap_or_else(|_| "python3".to_string()),
        }
    }
}

impl ConsoleConfig {
    pub fn engine_base_url(&self) -> String {
        format!("http://{}:{}", self.engine_host, self.engine_port)
    }

    pub fn logs_dir(&self) -> PathBuf {
        self.root_dir.join("logs")
    }

    pub fn attachments_dir(&self) -> PathBuf {
        self.root_dir.join("attachments")
    }
}

#[derive(Debug, thiserror::Error)]
pub enum AppError {
    #[error("{0}")]
    BadRequest(String),
    #[error("{0}")]
    Unauthorized(String),
    #[error("{message}")]
    Forbidden { code: &'static str, message: String },
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    Conflict(String),
    #[error("{0}")]
    PayloadTooLarge(String),
    #[error("{0}")]
    Unprocessable(String),
    #[error("{message}")]
    TooManyRequests { message: String, retry_after: u64 },
    #[error("{0}")]
    BadGateway(String),
    #[error("{0}")]
    ServiceUnavailable(String),
    #[error("{0}")]
    Internal(String),
}

impl AppError {
    pub fn forbidden(code: &'static str, message: impl Into<String>) -> Self {
        Self::Forbidden {
            code,
            message: message.into(),
        }
    }

    pub fn too_many_requests(message: impl Into<String>, retry_after: u64) -> Self {
        Self::TooManyRequests {
            message: message.into(),
            retry_after,
        }
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let (status, code, message, retry_after) = match self {
            AppError::BadRequest(m) => (StatusCode::BAD_REQUEST, "bad_request", m, None),
            AppError::Unauthorized(m) => (StatusCode::UNAUTHORIZED, "unauthorized", m, None),
            AppError::Forbidden { code, message } => (StatusCode::FORBIDDEN, code, message, None),
            AppError::NotFound(m) => (StatusCode::NOT_FOUND, "not_found", m, None),
            AppError::Conflict(m) => (StatusCode::CONFLICT, "conflict", m, None),
            AppError::PayloadTooLarge(m) => {
                (StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large", m, None)
            }
            AppError::Unprocessable(m) => {
                (StatusCode::UNPROCESSABLE_ENTITY, "unprocessable_entity", m, None)
            }
            AppError::TooManyRequests {
                message,
                retry_after,
            } => (
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limited",
                message,
                Some(retry_after),
            ),
            AppError::BadGateway(m) => (StatusCode::BAD_GATEWAY, "bad_gateway", m, None),
            AppError::ServiceUnavailable(m) => (
                StatusCode::SERVICE_UNAVAILABLE,
                "service_unavailable",
                m,
                None,
            ),
            AppError::Internal(m) => (StatusCode::INTERNAL_SERVER_ERROR, "internal_error", m, None),
        };

        let mut resp = (
            status,
            Json(json!({
                "error": message,
                "code": code,
            })),
        )
            .into_response();
        resp.headers_mut().insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("no-store"),
        );
        if let Some(secs) = retry_after {
            if let Ok(v) = HeaderValue::from_str(&secs.max(1).to_string()) {
                resp.headers_mut().insert(header::RETRY_AFTER, v);
            }
        }
        resp
    }
}

pub type AppResult<T> = Result<T, AppError>;

pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

pub fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub fn sha256_hex(input: &[u8]) -> String {
    let digest = Sha256::digest(input);
    hex::encode(digest)
}

pub fn ct_eq_secret(a: &str, b: &str) -> bool {
    let da = Sha256::digest(a.as_bytes());
    let db = Sha256::digest(b.as_bytes());
    bool::from(da[..].ct_eq(&db[..]))
}

pub fn random_token_b64url(num_bytes: usize) -> String {
    let mut buf = vec![0u8; num_bytes];
    OsRng.fill_bytes(&mut buf);
    URL_SAFE_NO_PAD.encode(buf)
}

pub fn random_hex(num_bytes: usize) -> String {
    let mut buf = vec![0u8; num_bytes];
    OsRng.fill_bytes(&mut buf);
    hex::encode(buf)
}

pub fn ipv6_to_ipv4_mapped(v6: std::net::Ipv6Addr) -> Option<std::net::Ipv4Addr> {
    match v6.segments() {
        [0, 0, 0, 0, 0, 0xffff, hi, lo] => Some(std::net::Ipv4Addr::new(
            (hi >> 8) as u8,
            (hi & 0xff) as u8,
            (lo >> 8) as u8,
            (lo & 0xff) as u8,
        )),
        _ => None,
    }
}

pub fn normalize_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => ipv6_to_ipv4_mapped(v6)
            .map(IpAddr::V4)
            .unwrap_or(IpAddr::V6(v6)),
        IpAddr::V4(v4) => IpAddr::V4(v4),
    }
}

pub fn is_loopback_ip(ip: IpAddr) -> bool {
    normalize_ip(ip).is_loopback()
}

pub fn validate_profile_id(id: &str) -> AppResult<()> {
    let bytes = id.as_bytes();
    if bytes.is_empty() || bytes.len() > 48 {
        return Err(AppError::BadRequest(
            "配置 ID 长度须为 1–48 个字符".to_string(),
        ));
    }
    let first = bytes[0];
    if !matches!(first, b'a'..=b'z' | b'0'..=b'9') {
        return Err(AppError::BadRequest(
            "配置 ID 必须以小写字母或数字开头".to_string(),
        ));
    }
    if !bytes
        .iter()
        .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'.' | b'-'))
    {
        return Err(AppError::BadRequest(
            "配置 ID 仅允许小写字母、数字、点号和连字符".to_string(),
        ));
    }
    if id.contains("..") || id.ends_with('.') {
        return Err(AppError::BadRequest(
            "配置 ID 不能包含连续点号或以点号结尾".to_string(),
        ));
    }
    Ok(())
}

pub fn validate_safe_slug(value: &str, label: &str) -> AppResult<()> {
    if value.is_empty()
        || value.len() > 64
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(AppError::BadRequest(format!("{label} 格式无效")));
    }
    Ok(())
}

pub fn set_private_file_perms(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

pub fn set_private_dir_perms(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

pub fn ensure_secret_file(path: &Path) -> AppResult<String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| AppError::Internal(format!("无法创建凭据目录: {e}")))?;
        set_private_dir_perms(parent);
    }
    if !path.exists() {
        let token = random_token_b64url(32);
        let tmp = path.with_extension(format!("tmp.{}", uuid::Uuid::new_v4()));
        fs::write(&tmp, &token)
            .map_err(|e| AppError::Internal(format!("写入临时凭据失败: {e}")))?;
        set_private_file_perms(&tmp);
        if fs::hard_link(&tmp, path).is_err() && !path.exists() {
            fs::rename(&tmp, path)
                .map_err(|e| AppError::Internal(format!("保存凭据文件失败: {e}")))?;
        } else {
            let _ = fs::remove_file(&tmp);
        }
    }
    let raw = fs::read_to_string(path)
        .map_err(|e| AppError::Internal(format!("读取凭据文件失败: {e}")))?;
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 4096
        || trimmed
            .bytes()
            .any(|b| b <= 0x20 || b == 0x7f)
    {
        return Err(AppError::Internal(
            "登录凭据文件无效，请使用本地恢复工具".to_string(),
        ));
    }
    set_private_file_perms(path);
    Ok(trimmed.to_string())
}

pub fn atomic_write_private(path: &Path, content: &[u8]) -> AppResult<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| AppError::Internal(format!("创建目录失败: {e}")))?;
    }
    let tmp = path.with_extension(format!("tmp.{}", uuid::Uuid::new_v4()));
    fs::write(&tmp, content)
        .map_err(|e| AppError::Internal(format!("写入临时文件失败: {e}")))?;
    set_private_file_perms(&tmp);
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        AppError::Internal(format!("原子替换文件失败: {e}"))
    })?;
    set_private_file_perms(path);
    Ok(())
}

/// Truncate a `String` in place to at most `max_bytes` from its tail,
/// advancing to a valid UTF-8 char boundary so slicing/draining never panics.
pub fn truncate_utf8_tail_in_place(s: &mut String, max_bytes: usize) {
    if s.len() > max_bytes {
        let mut cut = s.len() - max_bytes;
        while cut < s.len() && !s.is_char_boundary(cut) {
            cut += 1;
        }
        s.drain(..cut);
    }
}

/// Default container path for pre-warmed Node.js V8 compile cache (`NODE_COMPILE_CACHE`).
pub const DEFAULT_DSH_COMPILE_CACHE_DIR: &str = "/opt/sm75-workbench/node-compile-cache";

/// Resolve `SM75_DSH_PREWARM` boolean switch (defaults to `true`).
pub fn resolve_dsh_prewarm(env_val: Option<&str>) -> bool {
    match env_val
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("0" | "false" | "off" | "no" | "disabled") => false,
        _ => true,
    }
}

/// Resolve `SM75_DSH_MIN_WARM_WORKERS` (defaults to `1`, clamped to `0..=max_workers`).
pub fn resolve_dsh_min_warm_workers(env_val: Option<&str>, max_workers: usize) -> usize {
    env_val
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(1)
        .min(max_workers)
}

/// Resolve `NODE_COMPILE_CACHE`, falling back to `default_dir` when it exists as a directory.
pub fn resolve_dsh_compile_cache_dir(
    env_val: Option<&str>,
    default_dir: &Path,
) -> Option<PathBuf> {
    if let Some(raw) = env_val.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(raw));
    }
    if default_dir.is_dir() {
        return Some(default_dir.to_path_buf());
    }
    None
}

/// Resolve the BenchLocal host-broker Unix socket path, preferring `SM75_BENCH_BROKER_SOCKET`,
/// falling back to `SM75_HOST_BROKER_SOCKET`, and defaulting to `/run/sm75-benchlocal/control.sock`.
pub fn resolve_bench_socket(bench_env: Option<&str>, host_env: Option<&str>) -> PathBuf {
    let pick = bench_env
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| host_env.map(str::trim).filter(|s| !s.is_empty()))
        .unwrap_or("/run/sm75-benchlocal/control.sock");
    PathBuf::from(pick)
}

/// Resolve the embedded LLM speedtest server port (`SM75_SPEEDTEST_PORT`, default `18001`, clamped `1024..=65535`).
pub fn resolve_speedtest_port(port_env: Option<&str>) -> u16 {
    port_env
        .and_then(|v| v.trim().parse::<u16>().ok())
        .unwrap_or(18001)
        .clamp(1024, 65535)
}

/// Return a valid UTF-8 tail slice of at most `max_bytes` bytes.
pub fn utf8_tail_slice(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len() - max_bytes;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_console_version_and_bench_socket_fallback() {
        assert_eq!(CONSOLE_VERSION, "0.2.2");
        assert_eq!(
            resolve_bench_socket(Some("/tmp/a.sock"), Some("/tmp/b.sock")),
            PathBuf::from("/tmp/a.sock")
        );
        assert_eq!(
            resolve_bench_socket(Some("  "), Some("/tmp/b.sock")),
            PathBuf::from("/tmp/b.sock")
        );
        assert_eq!(
            resolve_bench_socket(None, Some("/tmp/b.sock")),
            PathBuf::from("/tmp/b.sock")
        );
        assert_eq!(
            resolve_bench_socket(None, None),
            PathBuf::from("/run/sm75-benchlocal/control.sock")
        );
        assert_eq!(resolve_speedtest_port(None), 18001);
        assert_eq!(resolve_speedtest_port(Some("19000")), 19000);
        assert_eq!(resolve_speedtest_port(Some("80")), 1024);
        assert_eq!(resolve_speedtest_port(Some("invalid")), 18001);

        // DSH prewarm defaults & helpers
        assert!(resolve_dsh_prewarm(None));
        assert!(resolve_dsh_prewarm(Some("1")));
        assert!(resolve_dsh_prewarm(Some("true")));
        assert!(!resolve_dsh_prewarm(Some("0")));
        assert!(!resolve_dsh_prewarm(Some("false")));
        assert!(!resolve_dsh_prewarm(Some("off")));

        assert_eq!(resolve_dsh_min_warm_workers(None, 4), 1);
        assert_eq!(resolve_dsh_min_warm_workers(Some("0"), 4), 0);
        assert_eq!(resolve_dsh_min_warm_workers(Some("2"), 4), 2);
        assert_eq!(resolve_dsh_min_warm_workers(Some("99"), 4), 4);
        assert_eq!(resolve_dsh_min_warm_workers(None, 0), 0);

        let missing = PathBuf::from("/nonexistent-sm75-node-compile-cache-dir");
        assert_eq!(resolve_dsh_compile_cache_dir(None, &missing), None);
        assert_eq!(
            resolve_dsh_compile_cache_dir(Some("/custom/cache"), &missing),
            Some(PathBuf::from("/custom/cache"))
        );
        let existing = std::env::temp_dir();
        assert_eq!(
            resolve_dsh_compile_cache_dir(None, &existing),
            Some(existing)
        );
    }
}
