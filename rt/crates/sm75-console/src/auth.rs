use crate::config::{
    ct_eq_secret, ensure_secret_file, ipv6_to_ipv4_mapped, normalize_ip, now_ms,
    random_token_b64url, sha256_hex, AppError, AppResult, ConsoleConfig,
};
use crate::db::{ApiKeyRow, Db, UserRow};
use argon2::password_hash::SaltString;
use argon2::{Argon2, PasswordHash, PasswordHasher, PasswordVerifier};
use axum::http::{header, HeaderMap};
use ipnet::{IpNet, Ipv4Net};
use parking_lot::{Mutex, RwLock};
use rand::rngs::OsRng;
use rand::RngCore;
use serde::Serialize;
use std::collections::{HashMap, HashSet, VecDeque};
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const SESSION_COOKIE_NAME: &str = "sm75_session";
pub const API_KEY_PREFIX: &str = "sk-sm75-";
/// Rate-limit sliding session DB writes to at most once per hour per session
/// (avoiding write amplification on static assets while keeping multi-hour BenchLocal
/// browser sessions smoothly alive).
const SESSION_SLIDING_REFRESH_MIN_INTERVAL_MS: i64 = 3_600_000;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AuthPrincipal {
    pub user_id: String,
    pub username: String,
    pub display_name: String,
    pub role: String,
    pub status: String,
    pub owns_host: bool,
    pub method: String,
    pub expires_at: Option<i64>,
    #[serde(skip_serializing)]
    pub session_hash: Option<String>,
    #[serde(skip_serializing)]
    pub peer_ip: IpAddr,
    #[serde(skip_serializing)]
    pub session_refreshed: bool,
}

impl AuthPrincipal {
    pub fn is_admin(&self) -> bool {
        self.role == "admin"
    }

    pub fn require_admin(&self) -> AppResult<()> {
        if self.is_admin() {
            Ok(())
        } else {
            Err(AppError::forbidden(
                "admin_required",
                "仅管理员可执行此操作",
            ))
        }
    }
}

#[derive(Debug, Clone)]
pub enum ApiKeyAuthResult {
    PersonalKey { key: ApiKeyRow, user: UserRow },
    GlobalAdminKey,
}

struct LoginAttempt {
    count: u32,
    window_end: Instant,
}

pub struct AuthService {
    db: Arc<Db>,
    key_path: PathBuf,
    bootstrap_key: RwLock<String>,
    bootstrap_sessions: Mutex<HashMap<String, i64>>,
    allowlist: RwLock<Vec<IpNet>>,
    trusted_proxies: HashSet<IpAddr>,
    session_ttl_secs: u64,
    login_attempts: Mutex<HashMap<IpAddr, LoginAttempt>>,
    key_rpm_windows: Mutex<HashMap<String, VecDeque<Instant>>>,
    session_rw: RwLock<()>,
    session_refresh_at: Mutex<HashMap<String, i64>>,
    active_user_sessions: Mutex<HashMap<String, HashMap<String, i64>>>,
}

impl AuthService {
    pub fn new(db: Arc<Db>, cfg: &ConsoleConfig) -> AppResult<Self> {
        let key_path = cfg.root_dir.join("key");
        let bootstrap_key = ensure_secret_file(&key_path)?;
        let saved_cidrs = db.list_ip_allowlist()?;
        let parsed = saved_cidrs
            .iter()
            .filter_map(|s| parse_cidr_or_ip(s).ok())
            .collect();
        Ok(Self {
            db,
            key_path,
            bootstrap_key: RwLock::new(bootstrap_key),
            bootstrap_sessions: Mutex::new(HashMap::new()),
            allowlist: RwLock::new(parsed),
            trusted_proxies: cfg.trusted_proxies.iter().copied().collect(),
            session_ttl_secs: cfg.session_ttl_secs,
            login_attempts: Mutex::new(HashMap::new()),
            key_rpm_windows: Mutex::new(HashMap::new()),
            session_rw: RwLock::new(()),
            session_refresh_at: Mutex::new(HashMap::new()),
            active_user_sessions: Mutex::new(HashMap::new()),
        })
    }

    fn track_user_session(&self, user_id: &str, id_hash: &str, expires_at: i64, now: i64) {
        let mut by_user = self.active_user_sessions.lock();
        if by_user.len() > 2048 {
            by_user.retain(|_, m| {
                m.retain(|_, exp| *exp > now);
                !m.is_empty()
            });
        }
        let entry = by_user.entry(user_id.to_string()).or_default();
        entry.retain(|_, exp| *exp > now);
        entry.insert(id_hash.to_string(), expires_at);
    }

    /// Clear in-memory session tracking for a user whose sessions were revoked by an admin.
    pub fn clear_user_session_tracking(&self, user_id: &str) {
        if let Some(removed) = self.active_user_sessions.lock().remove(user_id) {
            let mut ref_map = self.session_refresh_at.lock();
            for h in removed.keys() {
                ref_map.remove(h);
            }
        }
    }

    pub fn reload_allowlist(&self) -> AppResult<Vec<String>> {
        let saved = self.db.list_ip_allowlist()?;
        let parsed: Vec<IpNet> = saved
            .iter()
            .filter_map(|s| parse_cidr_or_ip(s).ok())
            .collect();
        *self.allowlist.write() = parsed;
        Ok(saved)
    }

    pub fn update_allowlist(&self, raw_networks: &[String], caller_ip: IpAddr) -> AppResult<Vec<String>> {
        if raw_networks.len() > 64 {
            return Err(AppError::BadRequest("最多配置 64 个白名单网段".to_string()));
        }
        let mut unique = Vec::new();
        let mut seen = HashSet::new();
        let mut parsed = Vec::new();
        for entry in raw_networks {
            let net = parse_cidr_or_ip(entry)?;
            let trimmed = entry.trim().to_string();
            if seen.insert(trimmed.clone()) {
                unique.push(trimmed);
                parsed.push(net);
            }
        }
        let norm_caller = normalize_ip(caller_ip);
        if !parsed.is_empty() && !parsed.iter().any(|n| n.contains(&norm_caller)) {
            return Err(AppError::BadRequest(
                "白名单必须包含当前连接地址，避免锁定登录".to_string(),
            ));
        }
        self.db.replace_ip_allowlist(&unique)?;
        *self.allowlist.write() = parsed;
        Ok(unique)
    }

    pub fn is_network_allowed(&self, peer_ip: IpAddr) -> bool {
        let list = self.allowlist.read();
        if list.is_empty() {
            return true;
        }
        let norm = normalize_ip(peer_ip);
        list.iter().any(|net| net.contains(&norm))
    }

    pub fn is_secure_request(&self, headers: &HeaderMap, peer_ip: IpAddr) -> bool {
        let norm = normalize_ip(peer_ip);
        self.trusted_proxies.contains(&norm)
            && headers
                .get("x-forwarded-proto")
                .and_then(|v| v.to_str().ok())
                .map(|s| s.eq_ignore_ascii_case("https"))
                .unwrap_or(false)
    }

    /// Resolve effective client IP, honoring `X-Forwarded-For` / `X-Real-IP` ONLY when
    /// the direct socket peer is listed in `SM75_TRUSTED_PROXIES`.
    pub fn resolve_client_ip(&self, headers: &HeaderMap, socket_ip: IpAddr) -> IpAddr {
        let norm = normalize_ip(socket_ip);
        if !self.trusted_proxies.contains(&norm) {
            return norm;
        }
        if let Some(xff) = headers.get("x-forwarded-for").and_then(|v| v.to_str().ok()) {
            for part in xff.split(',') {
                if let Ok(ip) = part.trim().parse::<IpAddr>() {
                    return normalize_ip(ip);
                }
            }
        }
        if let Some(xri) = headers.get("x-real-ip").and_then(|v| v.to_str().ok()) {
            if let Ok(ip) = xri.trim().parse::<IpAddr>() {
                return normalize_ip(ip);
            }
        }
        norm
    }

    pub fn check_origin(&self, headers: &HeaderMap, peer_ip: IpAddr, required: bool) -> AppResult<()> {
        let Some(origin) = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) else {
            if required {
                return Err(AppError::forbidden("origin_required", "缺少 Origin 请求头"));
            }
            return Ok(());
        };
        let host = headers
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let scheme = if self.is_secure_request(headers, peer_ip) {
            "https"
        } else {
            "http"
        };
        let expected = format!("{scheme}://{host}");
        if origin != expected {
            return Err(AppError::forbidden("origin_mismatch", "请求来源不匹配"));
        }
        Ok(())
    }

    pub fn make_session_cookie(&self, raw_token: &str, headers: &HeaderMap, peer_ip: IpAddr, clear: bool) -> String {
        let max_age = if clear { 0 } else { self.session_ttl_secs };
        let secure = if self.is_secure_request(headers, peer_ip) {
            "; Secure"
        } else {
            ""
        };
        format!(
            "{SESSION_COOKIE_NAME}={raw_token}; HttpOnly; SameSite=Strict; Path=/; Max-Age={max_age}{secure}"
        )
    }

    pub fn extract_session_token(headers: &HeaderMap) -> Option<String> {
        for cookie_hdr in headers.get_all(header::COOKIE) {
            if let Ok(raw) = cookie_hdr.to_str() {
                for part in raw.split(';') {
                    let trimmed = part.trim();
                    if let Some(val) = trimmed.strip_prefix(&format!("{SESSION_COOKIE_NAME}=")) {
                        if !val.is_empty() {
                            return Some(val.to_string());
                        }
                    }
                }
            }
        }
        None
    }

    fn refresh_bootstrap_key(&self) {
        if let Ok(raw) = std::fs::read_to_string(&self.key_path) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() && trimmed.len() <= 4096 {
                let changed = *self.bootstrap_key.read() != trimmed;
                if changed {
                    *self.bootstrap_key.write() = trimmed.to_string();
                    self.bootstrap_sessions.lock().clear();
                }
            }
        }
    }

    fn check_rate_limit(&self, peer_ip: IpAddr) -> AppResult<()> {
        let norm = normalize_ip(peer_ip);
        let now = Instant::now();
        let mut map = self.login_attempts.lock();
        map.retain(|_, v| v.window_end > now);
        if let Some(entry) = map.get(&norm) {
            if entry.count >= 10 {
                return Err(AppError::too_many_requests(
                    "登录尝试过于频繁，请稍后再试",
                    60,
                ));
            }
        }
        Ok(())
    }

    fn record_failed_attempt(&self, peer_ip: IpAddr) {
        let norm = normalize_ip(peer_ip);
        let now = Instant::now();
        let mut map = self.login_attempts.lock();
        if map.len() >= 4096 && !map.contains_key(&norm) {
            return;
        }
        let entry = map.entry(norm).or_insert(LoginAttempt {
            count: 0,
            window_end: now + Duration::from_secs(60),
        });
        entry.count = entry.count.saturating_add(1);
    }

    fn clear_failed_attempts(&self, peer_ip: IpAddr) {
        self.login_attempts.lock().remove(&normalize_ip(peer_ip));
    }

    pub fn login_with_password(
        &self,
        username: &str,
        password: &str,
        headers: &HeaderMap,
        peer_ip: IpAddr,
    ) -> AppResult<(AuthPrincipal, String)> {
        if !self.is_network_allowed(peer_ip) {
            return Err(AppError::forbidden(
                "ip_blocked",
                "当前地址不在允许网段内",
            ));
        }
        self.check_rate_limit(peer_ip)?;

        let clean_user = username.trim();
        if clean_user.is_empty() || password.is_empty() || password.len() > 256 {
            self.record_failed_attempt(peer_ip);
            return Err(AppError::Unauthorized("用户名或密码错误".to_string()));
        }

        let Some(user) = self.db.get_user_by_username(clean_user)? else {
            self.record_failed_attempt(peer_ip);
            return Err(AppError::Unauthorized("用户名或密码错误".to_string()));
        };

        let (valid, needs_rehash) = verify_user_password(&user, password)?;
        if !valid {
            self.record_failed_attempt(peer_ip);
            return Err(AppError::Unauthorized("用户名或密码错误".to_string()));
        }

        // Check account status before issuing session
        check_user_active(&user)?;

        self.clear_failed_attempts(peer_ip);

        // Transparently re-hash legacy Node scrypt passwords to Argon2id on login!
        if needs_rehash {
            if let Ok(new_hash) = hash_password_argon2(password) {
                let _ = self.db.update_user_password(&user.id, &new_hash);
            }
        }
        let _ = self.db.update_user_login(&user.id);
        let _ = self.db.ensure_personal_workspace(&user.id, &user.username);

        let raw_token = random_token_b64url(32);
        let id_hash = sha256_hex(raw_token.as_bytes());
        let now = now_ms();
        let expires_at = now + (self.session_ttl_secs as i64) * 1000;
        let ua = headers
            .get(header::USER_AGENT)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .chars()
            .take(200)
            .collect::<String>();
        self.db
            .create_session(&id_hash, &user.id, expires_at, &peer_ip.to_string(), &ua)?;
        self.track_user_session(&user.id, &id_hash, expires_at, now);

        let cookie = self.make_session_cookie(&raw_token, headers, peer_ip, false);
        let principal = AuthPrincipal {
            user_id: user.id,
            username: user.username,
            display_name: user.display_name,
            role: user.role.clone(),
            status: user.status,
            owns_host: user.role == "admin",
            method: "session".to_string(),
            expires_at: Some(expires_at),
            session_hash: Some(id_hash),
            peer_ip: normalize_ip(peer_ip),
            session_refreshed: false,
        };
        Ok((principal, cookie))
    }

    pub fn login_with_bootstrap_token(
        &self,
        token: &str,
        headers: &HeaderMap,
        peer_ip: IpAddr,
    ) -> AppResult<(AuthPrincipal, String)> {
        if !self.is_network_allowed(peer_ip) {
            return Err(AppError::forbidden(
                "ip_blocked",
                "当前地址不在允许网段内",
            ));
        }
        self.check_rate_limit(peer_ip)?;
        self.refresh_bootstrap_key();

        if self.db.has_admin_user()? {
            return Err(AppError::Forbidden {
                code: "bootstrap_disabled",
                message: "管理员账号已配置，请使用账号密码登录".to_string(),
            });
        }

        let expected = self.bootstrap_key.read().clone();
        if !ct_eq_secret(token.trim(), &expected) {
            self.record_failed_attempt(peer_ip);
            return Err(AppError::Unauthorized("启动令牌错误".to_string()));
        }

        self.clear_failed_attempts(peer_ip);
        let raw_token = random_token_b64url(32);
        let id_hash = sha256_hex(raw_token.as_bytes());
        let expires_at = now_ms() + (self.session_ttl_secs as i64) * 1000;
        {
            let mut map = self.bootstrap_sessions.lock();
            let now = now_ms();
            map.retain(|_, exp| *exp > now);
            map.insert(id_hash.clone(), expires_at);
        }
        let cookie = self.make_session_cookie(&raw_token, headers, peer_ip, false);
        let principal = AuthPrincipal {
            user_id: "local-admin".to_string(),
            username: "local-admin".to_string(),
            display_name: "Bootstrap Admin".to_string(),
            role: "admin".to_string(),
            status: "active".to_string(),
            owns_host: true,
            method: "bootstrap-session".to_string(),
            expires_at: Some(expires_at),
            session_hash: Some(id_hash),
            peer_ip: normalize_ip(peer_ip),
            session_refreshed: false,
        };
        Ok((principal, cookie))
    }

    pub fn authenticate_request(
        &self,
        headers: &HeaderMap,
        peer_ip: IpAddr,
    ) -> AppResult<AuthPrincipal> {
        if !self.is_network_allowed(peer_ip) {
            return Err(AppError::forbidden(
                "ip_blocked",
                "当前地址不在允许网段内",
            ));
        }

        let has_admin = self.db.has_admin_user()?;

        // 1. Bootstrap Bearer token when no admin account is configured yet
        if !has_admin {
            self.refresh_bootstrap_key();
            if let Some(auth_hdr) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
                if let Some(token) = auth_hdr.strip_prefix("Bearer ") {
                    let expected = self.bootstrap_key.read().clone();
                    if ct_eq_secret(token.trim(), &expected) {
                        return Ok(AuthPrincipal {
                            user_id: "local-admin".to_string(),
                            username: "local-admin".to_string(),
                            display_name: "Bootstrap Admin".to_string(),
                            role: "admin".to_string(),
                            status: "active".to_string(),
                            owns_host: true,
                            method: "token".to_string(),
                            expires_at: None,
                            session_hash: None,
                            peer_ip: normalize_ip(peer_ip),
                            session_refreshed: false,
                        });
                    }
                }
            }
        }

        // 2. Session Cookie
        let Some(raw_token) = Self::extract_session_token(headers) else {
            return Err(AppError::Unauthorized("请先登录".to_string()));
        };
        let id_hash = sha256_hex(raw_token.as_bytes());
        let now = now_ms();

        // Check bootstrap sessions when no admin account exists yet
        if !has_admin {
            let mut bmap = self.bootstrap_sessions.lock();
            if let Some(&exp) = bmap.get(&id_hash) {
                if exp > now {
                    return Ok(AuthPrincipal {
                        user_id: "local-admin".to_string(),
                        username: "local-admin".to_string(),
                        display_name: "Bootstrap Admin".to_string(),
                        role: "admin".to_string(),
                        status: "active".to_string(),
                        owns_host: true,
                        method: "bootstrap-session".to_string(),
                        expires_at: Some(exp),
                        session_hash: Some(id_hash),
                        peer_ip: normalize_ip(peer_ip),
                        session_refreshed: false,
                    });
                } else {
                    bmap.remove(&id_hash);
                }
            }
        }

        let sess = {
            let _read_guard = self.session_rw.read();
            let Some(sess) = self.db.get_session(&id_hash)? else {
                return Err(AppError::Unauthorized(
                    "会话无效或已过期，请重新登录".to_string(),
                ));
            };
            sess
        };
        if sess.expires_at <= now {
            let _write_guard = self.session_rw.write();
            let _ = self.db.delete_session(&id_hash);
            self.session_refresh_at.lock().remove(&id_hash);
            if let Some(m) = self.active_user_sessions.lock().get_mut(&sess.user_id) {
                m.remove(&id_hash);
            }
            return Err(AppError::Unauthorized("会话已过期，请重新登录".to_string()));
        }

        let Some(user) = self.db.get_user_by_id(&sess.user_id)? else {
            let _write_guard = self.session_rw.write();
            let _ = self.db.delete_session(&id_hash);
            return Err(AppError::Unauthorized("账号不存在".to_string()));
        };

        check_user_active(&user)?;

        // Sliding session expiry (P2-12): when remaining TTL drops below half of `session_ttl_secs`,
        // smoothly extend `expires_at` in SQLite at most once per hour per session to avoid write
        // amplification on static assets while preventing multi-hour BenchLocal runs from expiring.
        let mut effective_expires_at = sess.expires_at;
        let mut session_refreshed = false;
        let ttl_ms = (self.session_ttl_secs as i64).saturating_mul(1000);
        let remaining_ms = sess.expires_at.saturating_sub(now);
        if ttl_ms > 0 && remaining_ms < ttl_ms / 2 {
            let min_interval_ms = SESSION_SLIDING_REFRESH_MIN_INTERVAL_MS
                .min((ttl_ms / 4).max(1));
            let refresh_due = {
                let ref_map = self.session_refresh_at.lock();
                ref_map
                    .get(&id_hash)
                    .map(|&last| now.saturating_sub(last) >= min_interval_ms)
                    .unwrap_or(true)
            };
            if refresh_due {
                let _write_guard = self.session_rw.write();
                if let Ok(Some(cur)) = self.db.get_session(&id_hash) {
                    let still_due = {
                        let ref_map = self.session_refresh_at.lock();
                        ref_map
                            .get(&id_hash)
                            .map(|&last| now.saturating_sub(last) >= min_interval_ms)
                            .unwrap_or(true)
                    };
                    if cur.expires_at > now
                        && cur.expires_at.saturating_sub(now) < ttl_ms / 2
                        && still_due
                    {
                        let new_exp = now.saturating_add(ttl_ms);
                        if self.db.delete_session(&id_hash).is_ok()
                            && self
                                .db
                                .create_session(
                                    &id_hash,
                                    &cur.user_id,
                                    new_exp,
                                    &cur.peer_ip,
                                    &cur.user_agent,
                                )
                                .is_ok()
                        {
                            effective_expires_at = new_exp;
                            session_refreshed = true;
                            let mut ref_map = self.session_refresh_at.lock();
                            if ref_map.len() > 4096 {
                                ref_map.retain(|_, ts| now.saturating_sub(*ts) < ttl_ms);
                            }
                            ref_map.insert(id_hash.clone(), now);
                        }
                    } else if cur.expires_at > effective_expires_at {
                        effective_expires_at = cur.expires_at;
                    }
                }
            }
        }

        self.track_user_session(&user.id, &id_hash, effective_expires_at, now);

        Ok(AuthPrincipal {
            user_id: user.id,
            username: user.username,
            display_name: user.display_name,
            role: user.role.clone(),
            status: user.status,
            owns_host: user.role == "admin",
            method: "session".to_string(),
            expires_at: Some(effective_expires_at),
            session_hash: Some(id_hash),
            peer_ip: normalize_ip(peer_ip),
            session_refreshed,
        })
    }

    /// Revoke the request's session cookie and, for persisted users, return
    /// `Some((user_id, has_remaining_active_sessions))` so callers can stop idle
    /// DSH workers when the user's last active session ends.
    pub fn logout_with_user(&self, headers: &HeaderMap) -> Option<(String, bool)> {
        let raw_token = Self::extract_session_token(headers)?;
        let id_hash = sha256_hex(raw_token.as_bytes());
        let now = now_ms();
        let _write_guard = self.session_rw.write();
        self.bootstrap_sessions.lock().remove(&id_hash);
        self.session_refresh_at.lock().remove(&id_hash);
        let sess_opt = self.db.get_session(&id_hash).ok().flatten();
        let _ = self.db.delete_session(&id_hash);

        let sess = sess_opt?;
        let mut by_user = self.active_user_sessions.lock();
        let mut remaining_live = false;
        if let Some(map) = by_user.get_mut(&sess.user_id) {
            map.remove(&id_hash);
            map.retain(|other_hash, exp| {
                if *exp <= now {
                    return false;
                }
                self.db
                    .get_session(other_hash)
                    .ok()
                    .flatten()
                    .is_some_and(|s| s.expires_at > now)
            });
            remaining_live = !map.is_empty();
            if !remaining_live {
                by_user.remove(&sess.user_id);
            }
        }
        Some((sess.user_id, remaining_live))
    }

    pub fn logout(&self, headers: &HeaderMap) {
        let _ = self.logout_with_user(headers);
    }

    pub fn clear_bootstrap_sessions(&self) {
        self.bootstrap_sessions.lock().clear();
    }

    /// Authenticate `/v1/*` API gateway request using personal `sk-sm75-...` key or global engine key.
    /// Supports both `Authorization: Bearer <key>` (case-insensitive scheme) and Anthropic `x-api-key`
    /// fallback identically so Anthropic SDK clients authenticate seamlessly.
    pub fn authenticate_api_key(
        &self,
        headers: &HeaderMap,
        requested_model: Option<&str>,
        require_model_when_restricted: bool,
    ) -> AppResult<ApiKeyAuthResult> {
        let candidates = extract_api_key_candidates(headers);
        if candidates.is_empty() {
            return Err(AppError::Unauthorized("缺少 API Key".to_string()));
        }

        let mut last_err: Option<AppError> = None;
        for token in candidates {
            // 1. Personal key `sk-sm75-...`
            if token.starts_with(API_KEY_PREFIX) {
                let key_hash = sha256_hex(token.as_bytes());
                let Some(key_row) = self.db.find_api_key_by_hash(&key_hash)? else {
                    last_err = Some(AppError::Unauthorized("无效的个人 API Key".to_string()));
                    continue;
                };
                if key_row.revoked_at.is_some() {
                    return Err(AppError::Unauthorized("该个人 API Key 已被吊销".to_string()));
                }
                let Some(user) = self.db.get_user_by_id(&key_row.user_id)? else {
                    return Err(AppError::Unauthorized("API Key 所属用户不存在".to_string()));
                };
                check_user_active(&user)?;

                let is_restricted = !key_row.allowed_models.is_empty()
                    && !key_row.allowed_models.iter().any(|m| m == "*");
                if is_restricted {
                    match requested_model.map(str::trim).filter(|s| !s.is_empty()) {
                        Some(model) => {
                            if !key_row
                                .allowed_models
                                .iter()
                                .any(|m| m.eq_ignore_ascii_case(model))
                            {
                                return Err(AppError::forbidden(
                                    "model_not_allowed",
                                    format!("该 API Key 未授权访问模型: {model}"),
                                ));
                            }
                        }
                        None if require_model_when_restricted => {
                            return Err(AppError::forbidden(
                                "model_not_allowed",
                                "受限 API Key 必须在请求中显式指定授权模型",
                            ));
                        }
                        None => {}
                    }
                }

                // Sliding-window 60s RPM rate limit
                self.check_and_record_key_rpm(&key_row.id, key_row.rpm_limit)?;

                return Ok(ApiKeyAuthResult::PersonalKey { key: key_row, user });
            }

            // 2. Global admin engine key
            let global_key = self.db.get_engine_api_key()?;
            if !global_key.is_empty() && ct_eq_secret(&token, &global_key) {
                return Ok(ApiKeyAuthResult::GlobalAdminKey);
            }
            last_err = Some(AppError::Unauthorized("API Key 无效".to_string()));
        }

        Err(last_err.unwrap_or_else(|| AppError::Unauthorized("API Key 无效".to_string())))
    }

    pub fn check_and_record_key_rpm(&self, key_id: &str, rpm_limit: u32) -> AppResult<()> {
        let now = Instant::now();
        let cutoff = now - Duration::from_secs(60);
        let mut map = self.key_rpm_windows.lock();
        let q = map.entry(key_id.to_string()).or_default();
        while let Some(&front) = q.front() {
            if front <= cutoff {
                q.pop_front();
            } else {
                break;
            }
        }
        if q.len() >= rpm_limit.max(1) as usize {
            return Err(AppError::too_many_requests(
                format!("API Key 请求速率超过限制 ({rpm_limit} RPM)"),
                60,
            ));
        }
        q.push_back(now);
        Ok(())
    }

    pub fn generate_personal_api_key(&self) -> (String, String, String) {
        let secret = random_token_b64url(32);
        let full = format!("{API_KEY_PREFIX}{secret}");
        let prefix = full.chars().take(16).collect::<String>();
        let hash = sha256_hex(full.as_bytes());
        (full, prefix, hash)
    }
}

pub fn check_user_active(user: &UserRow) -> AppResult<()> {
    if user.role == "pending" || user.status == "pending" {
        return Err(AppError::forbidden(
            "account_pending",
            "账号正在等待管理员审核激活",
        ));
    }
    if user.role == "disabled" || user.status == "disabled" || user.status == "rejected" {
        return Err(AppError::forbidden(
            "account_disabled",
            "账号已被管理员禁用或拒绝",
        ));
    }
    Ok(())
}

pub fn hash_password_argon2(password: &str) -> AppResult<String> {
    if password.is_empty() || password.len() > 256 {
        return Err(AppError::BadRequest("密码长度须为 1–256 位".to_string()));
    }
    let mut salt_bytes = [0u8; 16];
    OsRng.fill_bytes(&mut salt_bytes);
    let salt = SaltString::encode_b64(&salt_bytes)
        .map_err(|e| AppError::Internal(format!("生成密码盐失败: {e}")))?;
    let hash = Argon2::default()
        .hash_password(password.as_bytes(), &salt)
        .map_err(|e| AppError::Internal(format!("密码哈希计算失败: {e}")))?
        .to_string();
    Ok(hash)
}

/// Verify password against Argon2id or legacy Node `crypto.scrypt(password, hex_salt, 64)`.
/// Returns `(is_valid, needs_rehash_to_argon2)`.
pub fn verify_user_password(user: &UserRow, password: &str) -> AppResult<(bool, bool)> {
    if password.len() > 256 {
        return Ok((false, false));
    }
    if user.hash_algo == "node-scrypt" {
        let Some(salt) = user.scrypt_salt.as_deref() else {
            return Ok((false, false));
        };
        let ok = verify_node_scrypt(password, salt, &user.password_hash)?;
        return Ok((ok, ok));
    }
    let Ok(parsed) = PasswordHash::new(&user.password_hash) else {
        return Ok((false, false));
    };
    let ok = Argon2::default()
        .verify_password(password.as_bytes(), &parsed)
        .is_ok();
    Ok((ok, false))
}

/// Verify Node.js `crypto.scrypt(password, salt, 64)` (default N=16384, r=8, p=1, UTF-8 salt string).
pub fn verify_node_scrypt(password: &str, salt: &str, expected_hex: &str) -> AppResult<bool> {
    let params = scrypt::Params::new(14, 8, 1, 64)
        .map_err(|e| AppError::Internal(format!("scrypt 参数错误: {e}")))?;
    let mut derived = [0u8; 64];
    scrypt::scrypt(password.as_bytes(), salt.as_bytes(), &params, &mut derived)
        .map_err(|e| AppError::Internal(format!("scrypt 校验失败: {e}")))?;
    let computed_hex = hex::encode(derived);
    Ok(ct_eq_secret(&computed_hex, expected_hex.trim()))
}

pub fn validate_username(raw: &str) -> AppResult<String> {
    let clean = raw.trim();
    if clean.is_empty()
        || clean.len() > 64
        || clean.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return Err(AppError::BadRequest(
            "请输入有效的用户名（1–64 位，不含控制字符）".to_string(),
        ));
    }
    Ok(clean.to_string())
}

/// Extract ordered unique API key candidates from `Authorization: Bearer <token>`
/// (case-insensitive scheme) and Anthropic `x-api-key` fallback header.
pub fn extract_api_key_candidates(headers: &HeaderMap) -> Vec<String> {
    let mut out = Vec::new();
    for auth_val in headers.get_all(header::AUTHORIZATION) {
        if let Ok(auth) = auth_val.to_str() {
            let trimmed = auth.trim();
            if trimmed.len() >= 7 && trimmed[..6].eq_ignore_ascii_case("bearer") {
                let rest = &trimmed[6..];
                if rest.starts_with(char::is_whitespace) {
                    let t = rest.trim();
                    if !t.is_empty() && !out.iter().any(|existing| existing == t) {
                        out.push(t.to_string());
                    }
                }
            }
        }
    }
    for xkey_val in headers.get_all("x-api-key") {
        if let Ok(xkey) = xkey_val.to_str() {
            let t = xkey.trim();
            if !t.is_empty() && !out.iter().any(|existing| existing == t) {
                out.push(t.to_string());
            }
        }
    }
    out
}

pub fn extract_api_key_header(headers: &HeaderMap) -> Option<String> {
    extract_api_key_candidates(headers).into_iter().next()
}

pub fn parse_cidr_or_ip(raw: &str) -> AppResult<IpNet> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return Err(AppError::BadRequest("网段格式无效".to_string()));
    }
    if let Ok(net) = trimmed.parse::<IpNet>() {
        return Ok(normalize_ipnet(net));
    }
    if let Ok(ip) = trimmed.parse::<IpAddr>() {
        return Ok(IpNet::from(normalize_ip(ip)));
    }
    Err(AppError::BadRequest(format!("网段格式无效: {trimmed}")))
}

fn normalize_ipnet(net: IpNet) -> IpNet {
    match net {
        IpNet::V6(v6net) if v6net.prefix_len() >= 96 => {
            if let Some(v4) = ipv6_to_ipv4_mapped(v6net.addr()) {
                if let Ok(v4net) = Ipv4Net::new(v4, v6net.prefix_len() - 96) {
                    return IpNet::V4(v4net);
                }
            }
            IpNet::V6(v6net)
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;
    use std::net::Ipv4Addr;

    #[test]
    fn test_beta10_sliding_session_expiry_and_logout_remaining_check() {
        let tmp = std::env::temp_dir().join(format!("sm75-auth-slide-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let cfg = ConsoleConfig {
            root_dir: tmp.clone(),
            session_ttl_secs: 43_200,
            ..ConsoleConfig::default()
        };
        let db = Arc::new(Db::open(&tmp).unwrap());
        let auth = AuthService::new(Arc::clone(&db), &cfg).unwrap();
        let pw = hash_password_argon2("secret123").unwrap();
        let uid = db
            .create_user_raw("alice", "Alice", &pw, "argon2id", None, "admin", "active")
            .unwrap();
        let peer = IpAddr::V4(Ipv4Addr::LOCALHOST);

        // 1. Session with < half TTL remaining (2h left of 12h) smoothly extends on auth.
        let tok1 = random_token_b64url(32);
        let hash1 = sha256_hex(tok1.as_bytes());
        let initial_exp = now_ms() + 2 * 3_600_000;
        db.create_session(&hash1, &uid, initial_exp, "127.0.0.1", "test")
            .unwrap();

        let mut h1 = HeaderMap::new();
        h1.insert(
            header::COOKIE,
            HeaderValue::from_str(&format!("{SESSION_COOKIE_NAME}={tok1}")).unwrap(),
        );
        let p1 = auth.authenticate_request(&h1, peer).unwrap();
        assert!(p1.session_refreshed);
        let extended_exp = p1.expires_at.unwrap();
        assert!(extended_exp > initial_exp + 9 * 3_600_000);
        assert_eq!(db.get_session(&hash1).unwrap().unwrap().expires_at, extended_exp);

        // 2. Immediate follow-up request does NOT rewrite SQLite (rate-limited).
        let p1_again = auth.authenticate_request(&h1, peer).unwrap();
        assert!(!p1_again.session_refreshed);

        // 3. Multi-session logout preserves remaining check until the final session logs out.
        let (_, cookie2) = auth
            .login_with_password("alice", "secret123", &HeaderMap::new(), peer)
            .unwrap();
        let tok2 = cookie2
            .split(';')
            .next()
            .unwrap()
            .strip_prefix(&format!("{SESSION_COOKIE_NAME}="))
            .unwrap()
            .to_string();
        let mut h2 = HeaderMap::new();
        h2.insert(
            header::COOKIE,
            HeaderValue::from_str(&format!("{SESSION_COOKIE_NAME}={tok2}")).unwrap(),
        );

        assert_eq!(auth.logout_with_user(&h1), Some((uid.clone(), true)));
        assert_eq!(auth.logout_with_user(&h2), Some((uid, false)));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
