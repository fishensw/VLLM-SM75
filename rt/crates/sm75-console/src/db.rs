use crate::config::{
    ensure_secret_file, now_ms, random_token_b64url, set_private_dir_perms, set_private_file_perms,
    sha256_hex, validate_profile_id, AppError, AppResult,
};
use crate::rt_schema::{
    builtin_profile_order_index, builtin_scene_profiles, normalize_and_validate_rt_config,
    parse_legacy_profile, recommended_max_images_per_prompt, recommended_video_config,
    round_clean_f64, vram_tier_from_mib, ProfileRecord, RtConfig,
};
use parking_lot::Mutex;
use rusqlite::types::Value as SqlValue;
use rusqlite::{params, params_from_iter, Connection, OpenFlags, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use uuid::Uuid;

const MAX_SPEEDTEST_HISTORY: usize = 200;
const LEGACY_SPEEDTEST_PREFIX: &str = "legacy:speedtest-history:";
const GLOBAL_DEFAULT_SAMPLING_KEY: &str = "settings:default_sampling";

#[derive(Debug, Clone)]
pub struct UserRow {
    pub id: String,
    pub username: String,
    pub display_name: String,
    pub password_hash: String,
    pub hash_algo: String,
    pub scrypt_salt: Option<String>,
    pub role: String,
    pub status: String,
    pub created_at: i64,
    pub updated_at: i64,
    pub last_login_at: Option<i64>,
}

/// Alias for `UserRow` used by DSH pre-warming callers.
pub type UserRecord = UserRow;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PublicUser {
    pub id: String,
    pub username: String,
    pub display_name: String,
    pub role: String,
    pub status: String,
    pub owns_host: bool,
    pub created_at: i64,
    pub updated_at: i64,
    pub last_login_at: Option<i64>,
}

impl From<&UserRow> for PublicUser {
    fn from(u: &UserRow) -> Self {
        Self {
            id: u.id.clone(),
            username: u.username.clone(),
            display_name: u.display_name.clone(),
            role: u.role.clone(),
            status: u.status.clone(),
            owns_host: u.role == "admin",
            created_at: u.created_at,
            updated_at: u.updated_at,
            last_login_at: u.last_login_at,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SessionRow {
    pub id_hash: String,
    pub user_id: String,
    pub created_at: i64,
    pub expires_at: i64,
    pub peer_ip: String,
    pub user_agent: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ApiKeyRow {
    pub id: String,
    pub user_id: String,
    pub name: String,
    pub key_prefix: String,
    #[serde(skip_serializing)]
    pub key_hash: String,
    pub allowed_models: Vec<String>,
    pub rpm_limit: u32,
    pub revoked_at: Option<i64>,
    pub last_used_at: Option<i64>,
    pub total_requests: i64,
    pub total_prompt_tokens: i64,
    pub total_completion_tokens: i64,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkspaceRow {
    pub id: String,
    pub name: String,
    pub description: String,
    pub owner_id: String,
    pub is_personal: bool,
    pub member_role: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkspaceMemberRow {
    pub workspace_id: String,
    pub user_id: String,
    pub username: String,
    pub display_name: String,
    pub role: String,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConversationRow {
    pub id: String,
    pub workspace_id: String,
    pub user_id: String,
    pub title: String,
    pub profile_id: String,
    pub model_name: String,
    pub system_prompt: String,
    pub sampling: Value,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MessageRow {
    pub id: String,
    pub conversation_id: String,
    pub role: String,
    pub content: Value,
    pub reasoning_content: Option<String>,
    pub usage: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub interrupted: bool,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AttachmentRow {
    pub id: String,
    pub user_id: String,
    pub workspace_id: Option<String>,
    pub conversation_id: Option<String>,
    pub kind: String,
    pub mime: String,
    pub filename: String,
    pub size_bytes: i64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub format: Option<String>,
    #[serde(skip_serializing)]
    pub file_path: String,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AuditLogRow {
    pub id: i64,
    pub user_id: Option<String>,
    pub username: String,
    pub action: String,
    pub target: String,
    pub detail: Value,
    pub peer_ip: String,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UsageRow {
    pub id: i64,
    pub user_id: Option<String>,
    pub api_key_id: Option<String>,
    pub model: String,
    pub source: String,
    pub workspace_id: String,
    pub conversation_id: String,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub cached_tokens: i64,
    pub reasoning_tokens: i64,
    pub status_code: i64,
    pub duration_ms: i64,
    pub ttft_ms: f64,
    pub decode_tps: f64,
    pub tool_calls: i64,
    pub tool_errors: i64,
    pub tool_ms: i64,
    pub retries: i64,
    pub created_at: i64,
}

#[derive(Debug, Clone, Default)]
pub struct UsageLogEntry {
    pub user_id: Option<String>,
    pub api_key_id: Option<String>,
    pub model: String,
    pub source: String,
    pub workspace_id: String,
    pub conversation_id: String,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub cached_tokens: i64,
    pub reasoning_tokens: i64,
    pub status_code: u16,
    pub duration_ms: i64,
    pub ttft_ms: f64,
    pub decode_tps: f64,
    pub tool_calls: i64,
    pub tool_errors: i64,
    pub tool_ms: i64,
    pub retries: i64,
}

#[derive(Debug, Clone)]
pub struct UsageQueryFilter {
    pub range: String,
    pub model: Option<String>,
    pub api_key_id: Option<String>,
    pub user_id: Option<String>,
    pub source: Option<String>,
    pub search: Option<String>,
    pub page: usize,
    pub page_size: usize,
}

impl Default for UsageQueryFilter {
    fn default() -> Self {
        Self {
            range: "7d".to_string(),
            model: None,
            api_key_id: None,
            user_id: None,
            source: None,
            search: None,
            page: 1,
            page_size: 50,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UsageSummary {
    pub total_requests: i64,
    pub total_prompt_tokens: i64,
    pub total_completion_tokens: i64,
    pub total_cached_tokens: i64,
    pub recent: Vec<UsageRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JobRow {
    pub id: String,
    pub kind: String,
    pub state: String,
    pub payload: Value,
    pub log_text: String,
    pub exit_code: Option<i32>,
    pub created_at: i64,
    pub finished_at: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpeedtestRecord {
    pub id: String,
    pub timestamp: String,
    pub notes: String,
    pub model_name: String,
    pub profile_id: String,
    pub config: Value,
    pub results: Value,
    pub stats: Value,
    pub saved_at: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct BenchLocalRunRecord {
    pub id: String,
    pub name: String,
    pub state: String,
    pub source: String,
    pub protocol: String,
    pub fixture_id: String,
    pub replay_of: Option<String>,
    pub model_json: Value,
    pub snapshot_json: Value,
    pub options_json: Value,
    pub selection_json: Value,
    pub scenario_selection_json: Value,
    pub done: i64,
    pub total: i64,
    pub overall_score: Option<f64>,
    pub error: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
    pub completed_at: Option<i64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct BenchLocalSuiteRecord {
    pub run_id: String,
    pub pack_id: String,
    pub state: String,
    pub score: Option<f64>,
    pub done: i64,
    pub total: i64,
    pub summary_json: Value,
    pub protocol_fingerprint: String,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct BenchLocalCaseRecord {
    pub run_id: String,
    pub pack_id: String,
    pub scenario_id: String,
    pub status: String,
    pub score: Option<f64>,
    pub scoring_score: Option<f64>,
    pub duration_ms: Option<i64>,
    pub ttft_ms: Option<i64>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub attempts: i64,
    pub error_kind: Option<String>,
    pub summary: Option<String>,
    pub note: Option<String>,
    pub completed_at: Option<i64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct DefaultSamplingConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "topP")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "topK")]
    pub top_k: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "minP")]
    pub min_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "maxTokens")]
    pub max_tokens: Option<u32>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "presencePenalty"
    )]
    pub presence_penalty: Option<f64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "frequencyPenalty"
    )]
    pub frequency_penalty: Option<f64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "repetitionPenalty"
    )]
    pub repetition_penalty: Option<f64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "systemPrompt"
    )]
    pub system_prompt: Option<String>,
    #[serde(default, alias = "applyToGateway")]
    pub apply_to_gateway: bool,
}

impl DefaultSamplingConfig {
    pub fn validate(&self) -> AppResult<()> {
        if let Some(t) = self.temperature {
            if !t.is_finite() || !(0.0..=2.0).contains(&t) {
                return Err(AppError::BadRequest(
                    "temperature 范围须为 0.0..=2.0".to_string(),
                ));
            }
        }
        if let Some(tp) = self.top_p {
            if !tp.is_finite() || tp <= 0.0 || tp > 1.0 {
                return Err(AppError::BadRequest(
                    "top_p 范围须为 (0.0, 1.0]".to_string(),
                ));
            }
        }
        if let Some(tk) = self.top_k {
            if !(-1..=1_000_000).contains(&tk) {
                return Err(AppError::BadRequest(
                    "top_k 范围须为 -1..=1000000".to_string(),
                ));
            }
        }
        if let Some(mp) = self.min_p {
            if !mp.is_finite() || !(0.0..=1.0).contains(&mp) {
                return Err(AppError::BadRequest(
                    "min_p 范围须为 0.0..=1.0".to_string(),
                ));
            }
        }
        if let Some(mt) = self.max_tokens {
            if mt > 1_000_000 {
                return Err(AppError::BadRequest(
                    "max_tokens 范围须为 0..=1000000（0 表示不限）".to_string(),
                ));
            }
        }
        if let Some(pp) = self.presence_penalty {
            if !pp.is_finite() || !(-2.0..=2.0).contains(&pp) {
                return Err(AppError::BadRequest(
                    "presence_penalty 范围须为 -2.0..=2.0".to_string(),
                ));
            }
        }
        if let Some(fp) = self.frequency_penalty {
            if !fp.is_finite() || !(-2.0..=2.0).contains(&fp) {
                return Err(AppError::BadRequest(
                    "frequency_penalty 范围须为 -2.0..=2.0".to_string(),
                ));
            }
        }
        if let Some(rp) = self.repetition_penalty {
            if !rp.is_finite() || !(0.01..=100.0).contains(&rp) {
                return Err(AppError::BadRequest(
                    "repetition_penalty 范围须为 0.01..=100.0".to_string(),
                ));
            }
        }
        if let Some(ref sp) = self.system_prompt {
            if sp.len() > 32_768 || sp.contains('\0') {
                return Err(AppError::BadRequest(
                    "system_prompt 长度须不超过 32768 字节且不能包含空字节".to_string(),
                ));
            }
        }
        Ok(())
    }

    pub fn merge(global: &Self, user: Option<&Self>) -> Self {
        let Some(u) = user else {
            return global.clone();
        };
        Self {
            temperature: u.temperature.or(global.temperature),
            top_p: u.top_p.or(global.top_p),
            top_k: u.top_k.or(global.top_k),
            min_p: u.min_p.or(global.min_p),
            max_tokens: u.max_tokens.or(global.max_tokens),
            presence_penalty: u.presence_penalty.or(global.presence_penalty),
            frequency_penalty: u.frequency_penalty.or(global.frequency_penalty),
            repetition_penalty: u.repetition_penalty.or(global.repetition_penalty),
            system_prompt: u
                .system_prompt
                .clone()
                .or_else(|| global.system_prompt.clone()),
            apply_to_gateway: global.apply_to_gateway,
        }
    }

    /// Return a copy stripped of admin-only `apply_to_gateway` for per-user preference storage.
    pub fn stripped_for_user(&self) -> Self {
        let mut out = self.clone();
        out.apply_to_gateway = false;
        out
    }

    /// Export non-null numeric sampling parameters as a JSON object for seeding conversations.
    pub fn to_sampling_value(&self) -> Value {
        let mut obj = serde_json::Map::new();
        if let Some(v) = self.temperature {
            obj.insert("temperature".to_string(), json!(v));
        }
        if let Some(v) = self.top_p {
            obj.insert("top_p".to_string(), json!(v));
        }
        if let Some(v) = self.top_k {
            obj.insert("top_k".to_string(), json!(v));
        }
        if let Some(v) = self.min_p {
            obj.insert("min_p".to_string(), json!(v));
        }
        if let Some(v) = self.max_tokens {
            obj.insert("max_tokens".to_string(), json!(v));
        }
        if let Some(v) = self.presence_penalty {
            obj.insert("presence_penalty".to_string(), json!(v));
        }
        if let Some(v) = self.frequency_penalty {
            obj.insert("frequency_penalty".to_string(), json!(v));
        }
        if let Some(v) = self.repetition_penalty {
            obj.insert("repetition_penalty".to_string(), json!(v));
        }
        Value::Object(obj)
    }
}

fn default_pack_cache_quota_mode() -> String {
    "auto".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConsoleSettings {
    pub model_root: String,
    pub cache_root: String,
    pub default_profile: String,
    pub default_chat_profile: String,
    pub auto_start: bool,
    pub source: String,
    pub allow_registration: bool,
    pub auto_approve_registration: bool,
    #[serde(default)]
    pub pack_cache_max_gb: u32,
    #[serde(default = "default_pack_cache_quota_mode")]
    pub pack_cache_quota_mode: String,
}

impl ConsoleSettings {
    pub fn default_for_root(root: &Path) -> Self {
        let model_root = std::env::var("SM75_MODEL_ROOT")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| root.join("models").to_string_lossy().to_string());
        Self {
            model_root,
            cache_root: root.join("cache").to_string_lossy().to_string(),
            default_profile: String::new(),
            default_chat_profile: String::new(),
            auto_start: false,
            source: crate::models::DEFAULT_MODEL_SOURCE.to_string(),
            allow_registration: false,
            auto_approve_registration: false,
            pack_cache_max_gb: 0,
            pack_cache_quota_mode: default_pack_cache_quota_mode(),
        }
    }

    /// Normalize legacy SQLite settings rows lacking `pack_cache_quota_mode`:
    /// explicit `pack_cache_max_gb > 0` becomes `"manual"`, otherwise `"auto"`.
    pub fn normalized_quota_mode(&self) -> String {
        match self.pack_cache_quota_mode.trim().to_ascii_lowercase().as_str() {
            "auto" => "auto".to_string(),
            "manual" => "manual".to_string(),
            "unlimited" => "unlimited".to_string(),
            _ => {
                if self.pack_cache_max_gb > 0 {
                    "manual".to_string()
                } else {
                    "auto".to_string()
                }
            }
        }
    }
}

pub struct Db {
    conn: Mutex<Connection>,
}

impl Db {
    pub fn open(root_dir: &Path) -> AppResult<Self> {
        fs::create_dir_all(root_dir)
            .map_err(|e| AppError::Internal(format!("无法创建数据目录: {e}")))?;
        set_private_dir_perms(root_dir);
        let db_path = root_dir.join("console.sqlite");
        let conn = Connection::open(&db_path)
            .map_err(|e| AppError::Internal(format!("打开 SQLite 数据库失败: {e}")))?;
        set_private_file_perms(&db_path);
        let db = Self {
            conn: Mutex::new(conn),
        };
        db.init_schema()?;
        Ok(db)
    }

    fn init_schema(&self) -> AppResult<()> {
        let conn = self.conn.lock();
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;

             CREATE TABLE IF NOT EXISTS users (
                 id TEXT PRIMARY KEY,
                 username TEXT UNIQUE NOT NULL,
                 display_name TEXT NOT NULL,
                 password_hash TEXT NOT NULL,
                 hash_algo TEXT NOT NULL DEFAULT 'argon2id',
                 scrypt_salt TEXT,
                 role TEXT NOT NULL CHECK(role IN ('admin','user','pending','disabled')),
                 status TEXT NOT NULL DEFAULT 'active',
                 created_at INTEGER NOT NULL,
                 updated_at INTEGER NOT NULL,
                 last_login_at INTEGER
             );

             CREATE TABLE IF NOT EXISTS sessions (
                 id_hash TEXT PRIMARY KEY,
                 user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                 created_at INTEGER NOT NULL,
                 expires_at INTEGER NOT NULL,
                 peer_ip TEXT NOT NULL DEFAULT '',
                 user_agent TEXT NOT NULL DEFAULT ''
             );
             CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
             CREATE INDEX IF NOT EXISTS idx_sessions_exp ON sessions(expires_at);

             CREATE TABLE IF NOT EXISTS api_keys (
                 id TEXT PRIMARY KEY,
                 user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                 name TEXT NOT NULL,
                 key_prefix TEXT NOT NULL,
                 key_hash TEXT UNIQUE NOT NULL,
                 allowed_models TEXT NOT NULL DEFAULT '[]',
                 rpm_limit INTEGER NOT NULL DEFAULT 60,
                 revoked_at INTEGER,
                 last_used_at INTEGER,
                 total_requests INTEGER NOT NULL DEFAULT 0,
                 total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                 total_completion_tokens INTEGER NOT NULL DEFAULT 0,
                 created_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_api_keys_user ON api_keys(user_id);

             CREATE TABLE IF NOT EXISTS workspaces (
                 id TEXT PRIMARY KEY,
                 name TEXT NOT NULL,
                 description TEXT NOT NULL DEFAULT '',
                 owner_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                 is_personal INTEGER NOT NULL DEFAULT 0,
                 created_at INTEGER NOT NULL,
                 updated_at INTEGER NOT NULL
             );

             CREATE TABLE IF NOT EXISTS workspace_members (
                 workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                 user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                 role TEXT NOT NULL CHECK(role IN ('owner','editor','viewer')),
                 created_at INTEGER NOT NULL,
                 PRIMARY KEY (workspace_id, user_id)
             );
             CREATE INDEX IF NOT EXISTS idx_ws_members_user ON workspace_members(user_id);

             CREATE TABLE IF NOT EXISTS conversations (
                 id TEXT PRIMARY KEY,
                 workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                 user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                 title TEXT NOT NULL,
                 profile_id TEXT NOT NULL DEFAULT '',
                 model_name TEXT NOT NULL DEFAULT '',
                 system_prompt TEXT NOT NULL DEFAULT '',
                 sampling_json TEXT NOT NULL DEFAULT '{}',
                 created_at INTEGER NOT NULL,
                 updated_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_conv_ws ON conversations(workspace_id, updated_at DESC);

             CREATE TABLE IF NOT EXISTS messages (
                 id TEXT PRIMARY KEY,
                 conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                 role TEXT NOT NULL CHECK(role IN ('system','user','assistant','tool')),
                 content_json TEXT NOT NULL,
                 reasoning_content TEXT,
                 usage_json TEXT,
                 finish_reason TEXT,
                 interrupted INTEGER NOT NULL DEFAULT 0,
                 created_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id, created_at ASC);

             CREATE TABLE IF NOT EXISTS attachments (
                 id TEXT PRIMARY KEY,
                 user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                 workspace_id TEXT,
                 conversation_id TEXT,
                 kind TEXT NOT NULL CHECK(kind IN ('image','video')),
                 mime TEXT NOT NULL,
                 filename TEXT NOT NULL DEFAULT '',
                 size_bytes INTEGER NOT NULL,
                 width INTEGER,
                 height INTEGER,
                 format TEXT,
                 file_path TEXT NOT NULL,
                 created_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_att_user ON attachments(user_id);

             CREATE TABLE IF NOT EXISTS profiles (
                 id TEXT PRIMARY KEY,
                 name TEXT NOT NULL,
                 is_builtin INTEGER NOT NULL DEFAULT 0,
                 is_personal INTEGER NOT NULL DEFAULT 0,
                 owner_id TEXT,
                 model_family TEXT NOT NULL DEFAULT 'qwen4_exp',
                 format TEXT NOT NULL DEFAULT 'nvfp4',
                 rt_config_json TEXT NOT NULL,
                 raw_profile_json TEXT NOT NULL DEFAULT '{}',
                 created_at INTEGER NOT NULL,
                 updated_at INTEGER NOT NULL
             );

             CREATE TABLE IF NOT EXISTS audit_logs (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 user_id TEXT,
                 username TEXT NOT NULL DEFAULT '',
                 action TEXT NOT NULL,
                 target TEXT NOT NULL DEFAULT '',
                 detail_json TEXT NOT NULL DEFAULT '{}',
                 peer_ip TEXT NOT NULL DEFAULT '',
                 created_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_logs(created_at DESC);

             CREATE TABLE IF NOT EXISTS ip_allowlist (
                 cidr TEXT PRIMARY KEY,
                 comment TEXT NOT NULL DEFAULT '',
                 created_at INTEGER NOT NULL
             );

             CREATE TABLE IF NOT EXISTS kv_settings (
                 key TEXT PRIMARY KEY,
                 value_json TEXT NOT NULL,
                 updated_at INTEGER NOT NULL
             );

             CREATE TABLE IF NOT EXISTS usage_logs (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 user_id TEXT,
                 api_key_id TEXT,
                 model TEXT NOT NULL,
                 prompt_tokens INTEGER NOT NULL DEFAULT 0,
                 completion_tokens INTEGER NOT NULL DEFAULT 0,
                 cached_tokens INTEGER NOT NULL DEFAULT 0,
                 status_code INTEGER NOT NULL,
                 duration_ms INTEGER NOT NULL,
                 created_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_usage_user ON usage_logs(user_id, created_at DESC);

             CREATE TABLE IF NOT EXISTS jobs (
                 id TEXT PRIMARY KEY,
                 kind TEXT NOT NULL,
                 state TEXT NOT NULL,
                 payload_json TEXT NOT NULL DEFAULT '{}',
                 log_text TEXT NOT NULL DEFAULT '',
                 exit_code INTEGER,
                 created_at INTEGER NOT NULL,
                 finished_at INTEGER
             );

             CREATE TABLE IF NOT EXISTS speedtest_history (
                 id TEXT PRIMARY KEY,
                 timestamp TEXT NOT NULL DEFAULT '',
                 notes TEXT NOT NULL DEFAULT '',
                 model_name TEXT NOT NULL DEFAULT '',
                 profile_id TEXT NOT NULL DEFAULT '',
                 config_json TEXT NOT NULL DEFAULT '{}',
                 results_json TEXT NOT NULL DEFAULT '[]',
                 stats_json TEXT NOT NULL DEFAULT '{}',
                 saved_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_speedtest_saved ON speedtest_history(saved_at DESC);

             CREATE TABLE IF NOT EXISTS sql_benchmark_history (
                 id TEXT PRIMARY KEY,
                 name TEXT NOT NULL DEFAULT '',
                 model_name TEXT NOT NULL DEFAULT '',
                 profile_id TEXT NOT NULL DEFAULT '',
                 state TEXT NOT NULL DEFAULT 'completed',
                 thinking INTEGER NOT NULL DEFAULT 0,
                 total_questions INTEGER NOT NULL DEFAULT 0,
                 passed_questions INTEGER NOT NULL DEFAULT 0,
                 pass_rate REAL NOT NULL DEFAULT 0.0,
                 elapsed_ms INTEGER NOT NULL DEFAULT 0,
                 config_json TEXT NOT NULL DEFAULT '{}',
                 results_json TEXT NOT NULL DEFAULT '[]',
                 summary_json TEXT NOT NULL DEFAULT '{}',
                 created_at INTEGER NOT NULL,
                 finished_at INTEGER
             );
             CREATE INDEX IF NOT EXISTS idx_sql_bench_created ON sql_benchmark_history(created_at DESC);

             CREATE TABLE IF NOT EXISTS benchlocal_runs (
                 id TEXT PRIMARY KEY,
                 name TEXT,
                 state TEXT,
                 source TEXT,
                 protocol TEXT,
                 fixture_id TEXT,
                 replay_of TEXT,
                 model_json TEXT,
                 snapshot_json TEXT,
                 options_json TEXT,
                 selection_json TEXT,
                 scenario_selection_json TEXT,
                 done INTEGER,
                 total INTEGER,
                 overall_score REAL,
                 error TEXT,
                 created_at INTEGER,
                 updated_at INTEGER,
                 completed_at INTEGER
             );
             CREATE INDEX IF NOT EXISTS idx_benchlocal_runs_created ON benchlocal_runs(created_at DESC);

             CREATE TABLE IF NOT EXISTS benchlocal_suites (
                 run_id TEXT NOT NULL,
                 pack_id TEXT NOT NULL,
                 state TEXT,
                 score REAL,
                 done INTEGER,
                 total INTEGER,
                 summary_json TEXT,
                 protocol_fingerprint TEXT,
                 updated_at INTEGER,
                 PRIMARY KEY (run_id, pack_id)
             );

             CREATE TABLE IF NOT EXISTS benchlocal_cases (
                 run_id TEXT NOT NULL,
                 pack_id TEXT NOT NULL,
                 scenario_id TEXT NOT NULL,
                 status TEXT,
                 score REAL,
                 scoring_score REAL,
                 duration_ms INTEGER,
                 ttft_ms INTEGER,
                 prompt_tokens INTEGER,
                 completion_tokens INTEGER,
                 attempts INTEGER,
                 error_kind TEXT,
                 summary TEXT,
                 note TEXT,
                 completed_at INTEGER,
                 PRIMARY KEY (run_id, pack_id, scenario_id)
             );
             CREATE INDEX IF NOT EXISTS idx_benchlocal_cases_run_pack ON benchlocal_cases(run_id, pack_id);",
        )
        .map_err(|e| AppError::Internal(format!("初始化数据库表结构失败: {e}")))?;

        Self::run_user_version_migrations(&conn)?;
        Ok(())
    }

    fn table_has_column(conn: &Connection, table: &str, column: &str) -> AppResult<bool> {
        let sql = format!("PRAGMA table_info({table})");
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|e| AppError::Internal(format!("读取表结构 {table} 失败: {e}")))?;
        let cols = stmt
            .query_map([], |r| r.get::<_, String>(1))
            .map_err(|e| AppError::Internal(format!("遍历表列 {table} 失败: {e}")))?;
        for col in cols.flatten() {
            if col.eq_ignore_ascii_case(column) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Idempotent, transactional SQLite `PRAGMA user_version` schema migrations
    /// (100% backward-compatible with pre-v0.2.2-beta7 / beta6 databases).
    fn run_user_version_migrations(conn: &Connection) -> AppResult<()> {
        let current_ver: i64 = conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .map_err(|e| AppError::Internal(format!("读取 PRAGMA user_version 失败: {e}")))?;

        if current_ver < 1 {
            conn.execute_batch("BEGIN IMMEDIATE;")
                .map_err(|e| AppError::Internal(format!("开启迁移事务 v1 失败: {e}")))?;
            let step = (|| -> AppResult<()> {
                if !Self::table_has_column(conn, "usage_logs", "cached_tokens")? {
                    conn.execute(
                        "ALTER TABLE usage_logs ADD COLUMN cached_tokens INTEGER NOT NULL DEFAULT 0",
                        [],
                    )
                    .map_err(|e| {
                        AppError::Internal(format!("迁移 usage_logs.cached_tokens 列失败: {e}"))
                    })?;
                }
                conn.execute_batch("PRAGMA user_version = 1;")
                    .map_err(|e| AppError::Internal(format!("更新 user_version=1 失败: {e}")))?;
                Ok(())
            })();
            match step {
                Ok(()) => conn
                    .execute_batch("COMMIT;")
                    .map_err(|e| AppError::Internal(format!("提交迁移事务 v1 失败: {e}")))?,
                Err(err) => {
                    let _ = conn.execute_batch("ROLLBACK;");
                    return Err(err);
                }
            }
        }

        if current_ver < 2 {
            conn.execute_batch("BEGIN IMMEDIATE;")
                .map_err(|e| AppError::Internal(format!("开启迁移事务 v2 失败: {e}")))?;
            let step = (|| -> AppResult<()> {
                if !Self::table_has_column(conn, "messages", "finish_reason")? {
                    conn.execute("ALTER TABLE messages ADD COLUMN finish_reason TEXT", [])
                        .map_err(|e| {
                            AppError::Internal(format!(
                                "迁移 messages.finish_reason 列失败: {e}"
                            ))
                        })?;
                }
                if !Self::table_has_column(conn, "messages", "interrupted")? {
                    conn.execute(
                        "ALTER TABLE messages ADD COLUMN interrupted INTEGER NOT NULL DEFAULT 0",
                        [],
                    )
                    .map_err(|e| {
                        AppError::Internal(format!("迁移 messages.interrupted 列失败: {e}"))
                    })?;
                }
                conn.execute_batch("PRAGMA user_version = 2;")
                    .map_err(|e| AppError::Internal(format!("更新 user_version=2 失败: {e}")))?;
                Ok(())
            })();
            match step {
                Ok(()) => conn
                    .execute_batch("COMMIT;")
                    .map_err(|e| AppError::Internal(format!("提交迁移事务 v2 失败: {e}")))?,
                Err(err) => {
                    let _ = conn.execute_batch("ROLLBACK;");
                    return Err(err);
                }
            }
        }

        if current_ver < 3 {
            conn.execute_batch("BEGIN IMMEDIATE;")
                .map_err(|e| AppError::Internal(format!("开启迁移事务 v3 失败: {e}")))?;
            let step = (|| -> AppResult<()> {
                let v3_cols: &[(&str, &str)] = &[
                    ("source", "TEXT NOT NULL DEFAULT 'api'"),
                    ("workspace_id", "TEXT NOT NULL DEFAULT ''"),
                    ("conversation_id", "TEXT NOT NULL DEFAULT ''"),
                    ("ttft_ms", "REAL NOT NULL DEFAULT 0"),
                    ("reasoning_tokens", "INTEGER NOT NULL DEFAULT 0"),
                    ("decode_tps", "REAL NOT NULL DEFAULT 0"),
                    ("tool_calls", "INTEGER NOT NULL DEFAULT 0"),
                    ("tool_errors", "INTEGER NOT NULL DEFAULT 0"),
                    ("tool_ms", "INTEGER NOT NULL DEFAULT 0"),
                    ("retries", "INTEGER NOT NULL DEFAULT 0"),
                ];
                for (col, spec) in v3_cols {
                    if !Self::table_has_column(conn, "usage_logs", col)? {
                        let sql = format!("ALTER TABLE usage_logs ADD COLUMN {col} {spec}");
                        conn.execute(&sql, []).map_err(|e| {
                            AppError::Internal(format!("迁移 usage_logs.{col} 列失败: {e}"))
                        })?;
                    }
                }
                conn.execute_batch(
                    "CREATE INDEX IF NOT EXISTS idx_usage_created_source_model
                     ON usage_logs(created_at DESC, source, model);
                     PRAGMA user_version = 3;",
                )
                .map_err(|e| {
                    AppError::Internal(format!("创建 usage_logs 索引或更新 user_version=3 失败: {e}"))
                })?;
                Ok(())
            })();
            match step {
                Ok(()) => conn
                    .execute_batch("COMMIT;")
                    .map_err(|e| AppError::Internal(format!("提交迁移事务 v3 失败: {e}")))?,
                Err(err) => {
                    let _ = conn.execute_batch("ROLLBACK;");
                    return Err(err);
                }
            }
        }

        Ok(())
    }

    // --- Legacy Migration (Idempotent, Lossless) ---

    pub fn migrate_legacy_data(&self, root_dir: &Path) -> AppResult<LegacyMigrationReport> {
        let mut report = LegacyMigrationReport::default();

        // 1. Ensure bootstrap key file `<root>/key`
        let key_path = root_dir.join("key");
        let existing_install = key_path.exists();
        let bootstrap_key = ensure_secret_file(&key_path)?;

        // 2. Migrate `<root>/web-admin.json` if `users` is empty
        let admin_path = root_dir.join("web-admin.json");
        if self.count_users()? == 0 && admin_path.exists() {
            if let Ok(raw) = fs::read_to_string(&admin_path) {
                if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                    if let Some(acc) = val.get("account").and_then(Value::as_object) {
                        let username = acc
                            .get("username")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim();
                        let salt = acc.get("salt").and_then(Value::as_str).unwrap_or("");
                        let digest = acc.get("digest").and_then(Value::as_str).unwrap_or("");
                        if !username.is_empty() && !salt.is_empty() && !digest.is_empty() {
                            let uid = self.create_user_raw(
                                username,
                                username,
                                digest,
                                "node-scrypt",
                                Some(salt),
                                "admin",
                                "active",
                            )?;
                            self.ensure_personal_workspace(&uid, username)?;
                            report.migrated_admin = true;
                        }
                    }
                    if let Some(nets) = val.get("networks").and_then(Value::as_array) {
                        let cidrs: Vec<String> = nets
                            .iter()
                            .filter_map(Value::as_str)
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect();
                        if !cidrs.is_empty() {
                            self.replace_ip_allowlist(&cidrs)?;
                            report.migrated_networks = cidrs.len();
                        }
                    }
                }
            }
        }

        // 3. Migrate `<root>/api-access.json` or `VLLM_API_KEY` env
        let access_path = root_dir.join("api-access.json");
        if let Ok(env_key) = std::env::var("VLLM_API_KEY") {
            let trimmed = env_key.trim();
            if trimmed.len() >= 8
                && trimmed.len() <= 512
                && !trimmed.bytes().any(|b| b <= 0x20 || b == 0x7f)
            {
                self.set_kv("engine_api_key", &json!({ "key": trimmed }))?;
                let _ = crate::config::atomic_write_private(
                    &access_path,
                    serde_json::to_vec(&json!({ "key": trimmed }))
                        .unwrap_or_default()
                        .as_slice(),
                );
            }
        } else if self.get_kv("engine_api_key")?.is_none() {
            let loaded_key = if access_path.exists() {
                fs::read_to_string(&access_path)
                    .ok()
                    .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                    .and_then(|v| v.get("key").and_then(Value::as_str).map(str::to_string))
                    .filter(|s| !s.is_empty())
            } else {
                None
            };
            let final_key = loaded_key.unwrap_or_else(|| {
                if existing_install {
                    bootstrap_key.clone()
                } else {
                    random_token_b64url(32)
                }
            });
            self.set_kv("engine_api_key", &json!({ "key": final_key }))?;
            if !access_path.exists() {
                let _ = crate::config::atomic_write_private(
                    &access_path,
                    serde_json::to_vec(&json!({ "key": final_key }))
                        .unwrap_or_default()
                        .as_slice(),
                );
            }
            report.migrated_api_access = true;
        }

        // 4. Migrate `<root>/profiles.json` if `profiles` table is empty
        let profiles_path = root_dir.join("profiles.json");
        if self.list_profiles()?.is_empty() {
            let mut imported = 0usize;
            if profiles_path.exists() {
                if let Ok(raw) = fs::read_to_string(&profiles_path) {
                    if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&raw) {
                        for item in items {
                            if let Ok(prof) = parse_legacy_profile(&item) {
                                if self.upsert_profile(&prof, Some(&item)).is_ok() {
                                    imported += 1;
                                }
                            }
                        }
                    }
                }
            }
            if imported == 0 {
                let (probed_gpus, probed_mib) = crate::hardware::probe_gpu_summary_once();
                self.seed_builtin_profiles_for_hardware(probed_gpus, probed_mib)?;
            } else {
                report.migrated_profiles = imported;
            }
        }

        // 5. Migrate `<root>/workbench.sqlite` (read-only) once
        let legacy_sqlite = root_dir.join("workbench.sqlite");
        if legacy_sqlite.exists() && self.get_kv("legacy_workbench_migrated")?.is_none() {
            if let Ok(old_conn) =
                Connection::open_with_flags(&legacy_sqlite, OpenFlags::SQLITE_OPEN_READ_ONLY)
            {
                if let Ok(mut stmt) =
                    old_conn.prepare("SELECT kind, id, value FROM records")
                {
                    if let Ok(rows) = stmt.query_map([], |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, String>(2)?,
                        ))
                    }) {
                        let mut count = 0usize;
                        for row in rows.flatten() {
                            let (kind, id, val_str) = row;
                            if let Ok(val) = serde_json::from_str::<Value>(&val_str) {
                                match kind.as_str() {
                                    "settings" if id == "main" => {
                                        let mut cur = self.get_settings(root_dir)?;
                                        if let Some(s) = val.get("modelRoot").and_then(Value::as_str) {
                                            cur.model_root = s.to_string();
                                        }
                                        if let Some(s) = val.get("cacheRoot").and_then(Value::as_str) {
                                            cur.cache_root = s.to_string();
                                        }
                                        if let Some(s) = val.get("defaultProfile").and_then(Value::as_str) {
                                            cur.default_profile = s.to_string();
                                        }
                                        if let Some(s) = val.get("defaultChatProfile").and_then(Value::as_str) {
                                            cur.default_chat_profile = s.to_string();
                                        }
                                        if let Some(b) = val.get("autoStart").and_then(Value::as_bool) {
                                            cur.auto_start = b;
                                        }
                                        if let Some(s) = val.get("source").and_then(Value::as_str) {
                                            cur.source = s.to_string();
                                        }
                                        let _ = self.save_settings(&cur);
                                        count += 1;
                                    }
                                    "template" => {
                                        if let Some(prof_val) = val.get("profile") {
                                            if let Ok(mut prof) = parse_legacy_profile(prof_val) {
                                                prof.is_personal = true;
                                                let _ = self.upsert_profile(&prof, Some(prof_val));
                                                count += 1;
                                            }
                                        }
                                    }
                                    "model" | "sampling" | "extension" | "speedtest-history" => {
                                        let _ = self.set_kv(&format!("legacy:{kind}:{id}"), &val);
                                        count += 1;
                                    }
                                    _ => {}
                                }
                            }
                        }
                        report.migrated_workbench_records = count;
                    }
                }
            }
            self.set_kv("legacy_workbench_migrated", &json!({ "at": now_ms() }))?;
        }

        // Ensure default settings exist
        if self.get_kv("settings:main")?.is_none() {
            let defaults = ConsoleSettings::default_for_root(root_dir);
            self.save_settings(&defaults)?;
        }

        Ok(report)
    }

    // --- KV Settings ---

    pub fn get_kv(&self, key: &str) -> AppResult<Option<Value>> {
        let conn = self.conn.lock();
        let raw: Option<String> = conn
            .query_row(
                "SELECT value_json FROM kv_settings WHERE key = ?1",
                params![key],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| AppError::Internal(format!("读取设置失败: {e}")))?;
        match raw {
            Some(s) => serde_json::from_str(&s)
                .map(Some)
                .map_err(|e| AppError::Internal(format!("解析设置失败: {e}"))),
            None => Ok(None),
        }
    }

    pub fn set_kv(&self, key: &str, value: &Value) -> AppResult<()> {
        let conn = self.conn.lock();
        let raw = serde_json::to_string(value)
            .map_err(|e| AppError::Internal(format!("序列化设置失败: {e}")))?;
        conn.execute(
            "INSERT INTO kv_settings (key, value_json, updated_at) VALUES (?1, ?2, ?3)
             ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at",
            params![key, raw, now_ms()],
        )
        .map_err(|e| AppError::Internal(format!("写入设置失败: {e}")))?;
        Ok(())
    }

    pub fn list_kv_prefix(&self, prefix: &str) -> AppResult<Vec<(String, Value)>> {
        let conn = self.conn.lock();
        let pattern = format!("{prefix}%");
        let mut stmt = conn
            .prepare("SELECT key, value_json FROM kv_settings WHERE key LIKE ?1 ORDER BY key")
            .map_err(|e| AppError::Internal(format!("查询设置失败: {e}")))?;
        let rows = stmt
            .query_map(params![pattern], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })
            .map_err(|e| AppError::Internal(format!("遍历设置失败: {e}")))?;
        let mut out = Vec::new();
        for row in rows.flatten() {
            if let Ok(v) = serde_json::from_str::<Value>(&row.1) {
                out.push((row.0, v));
            }
        }
        Ok(out)
    }

    pub fn delete_kv(&self, key: &str) -> AppResult<bool> {
        let conn = self.conn.lock();
        let n = conn
            .execute("DELETE FROM kv_settings WHERE key = ?1", params![key])
            .map_err(|e| AppError::Internal(format!("删除设置失败: {e}")))?;
        Ok(n > 0)
    }

    pub fn get_settings(&self, root_dir: &Path) -> AppResult<ConsoleSettings> {
        if let Some(v) = self.get_kv("settings:main")? {
            let had_mode = v.get("packCacheQuotaMode").is_some();
            if let Ok(mut s) = serde_json::from_value::<ConsoleSettings>(v) {
                if !had_mode {
                    s.pack_cache_quota_mode = if s.pack_cache_max_gb > 0 {
                        "manual".to_string()
                    } else {
                        "auto".to_string()
                    };
                }
                return Ok(s);
            }
        }
        Ok(ConsoleSettings::default_for_root(root_dir))
    }

    pub fn save_settings(&self, settings: &ConsoleSettings) -> AppResult<()> {
        let val = serde_json::to_value(settings)
            .map_err(|e| AppError::Internal(format!("序列化配置失败: {e}")))?;
        self.set_kv("settings:main", &val)
    }

    pub fn get_global_default_sampling(&self) -> AppResult<DefaultSamplingConfig> {
        if let Some(v) = self.get_kv(GLOBAL_DEFAULT_SAMPLING_KEY)? {
            if let Ok(cfg) = serde_json::from_value::<DefaultSamplingConfig>(v) {
                return Ok(cfg);
            }
        }
        Ok(DefaultSamplingConfig::default())
    }

    pub fn set_global_default_sampling(&self, cfg: &DefaultSamplingConfig) -> AppResult<()> {
        cfg.validate()?;
        let val = serde_json::to_value(cfg)
            .map_err(|e| AppError::Internal(format!("序列化全局默认采样失败: {e}")))?;
        self.set_kv(GLOBAL_DEFAULT_SAMPLING_KEY, &val)
    }

    pub fn get_user_default_sampling(&self, user_id: &str) -> AppResult<Option<DefaultSamplingConfig>> {
        if let Some(prefs) = self.get_kv(&format!("user_prefs:{user_id}"))? {
            if let Some(ds_val) = prefs.get("defaultSampling") {
                if !ds_val.is_null() {
                    if let Ok(ds) = serde_json::from_value::<DefaultSamplingConfig>(ds_val.clone()) {
                        return Ok(Some(ds.stripped_for_user()));
                    }
                }
            }
        }
        Ok(None)
    }

    pub fn get_effective_default_sampling(&self, user_id: &str) -> AppResult<DefaultSamplingConfig> {
        let global = self.get_global_default_sampling()?;
        let user = self.get_user_default_sampling(user_id)?;
        Ok(DefaultSamplingConfig::merge(&global, user.as_ref()))
    }

    pub fn get_engine_api_key(&self) -> AppResult<String> {
        Ok(self
            .get_kv("engine_api_key")?
            .and_then(|v| v.get("key").and_then(Value::as_str).map(str::to_string))
            .unwrap_or_default())
    }

    pub fn set_engine_api_key(&self, key: &str) -> AppResult<()> {
        self.set_kv("engine_api_key", &json!({ "key": key }))
    }

    // --- Users ---

    pub fn count_users(&self) -> AppResult<i64> {
        let conn = self.conn.lock();
        conn.query_row("SELECT COUNT(*) FROM users", [], |r| r.get(0))
            .map_err(|e| AppError::Internal(format!("统计用户失败: {e}")))
    }

    pub fn has_admin_user(&self) -> AppResult<bool> {
        let conn = self.conn.lock();
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM users WHERE role = 'admin' AND status = 'active'",
                [],
                |r| r.get(0),
            )
            .map_err(|e| AppError::Internal(format!("查询管理员失败: {e}")))?;
        Ok(count > 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_user_raw(
        &self,
        username: &str,
        display_name: &str,
        password_hash: &str,
        hash_algo: &str,
        scrypt_salt: Option<&str>,
        role: &str,
        status: &str,
    ) -> AppResult<String> {
        let id = Uuid::new_v4().to_string();
        let now = now_ms();
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO users (id, username, display_name, password_hash, hash_algo, scrypt_salt, role, status, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?9)",
            params![id, username, display_name, password_hash, hash_algo, scrypt_salt, role, status, now],
        )
        .map_err(|e| {
            if e.to_string().contains("UNIQUE") {
                AppError::Conflict("用户名已存在".to_string())
            } else {
                AppError::Internal(format!("创建用户失败: {e}"))
            }
        })?;
        Ok(id)
    }

    fn map_user(row: &rusqlite::Row<'_>) -> rusqlite::Result<UserRow> {
        Ok(UserRow {
            id: row.get(0)?,
            username: row.get(1)?,
            display_name: row.get(2)?,
            password_hash: row.get(3)?,
            hash_algo: row.get(4)?,
            scrypt_salt: row.get(5)?,
            role: row.get(6)?,
            status: row.get(7)?,
            created_at: row.get(8)?,
            updated_at: row.get(9)?,
            last_login_at: row.get(10)?,
        })
    }

    pub fn get_user_by_username(&self, username: &str) -> AppResult<Option<UserRow>> {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT id, username, display_name, password_hash, hash_algo, scrypt_salt, role, status, created_at, updated_at, last_login_at
             FROM users WHERE username = ?1",
            params![username],
            Self::map_user,
        )
        .optional()
        .map_err(|e| AppError::Internal(format!("查询用户失败: {e}")))
    }

    pub fn get_user_by_id(&self, id: &str) -> AppResult<Option<UserRow>> {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT id, username, display_name, password_hash, hash_algo, scrypt_salt, role, status, created_at, updated_at, last_login_at
             FROM users WHERE id = ?1",
            params![id],
            Self::map_user,
        )
        .optional()
        .map_err(|e| AppError::Internal(format!("查询用户失败: {e}")))
    }

    pub fn list_users(&self) -> AppResult<Vec<UserRow>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT id, username, display_name, password_hash, hash_algo, scrypt_salt, role, status, created_at, updated_at, last_login_at
                 FROM users ORDER BY created_at ASC",
            )
            .map_err(|e| AppError::Internal(format!("查询用户列表失败: {e}")))?;
        let rows = stmt
            .query_map([], Self::map_user)
            .map_err(|e| AppError::Internal(format!("读取用户列表失败: {e}")))?;
        Ok(rows.filter_map(Result::ok).collect())
    }

    pub fn update_user_password(&self, user_id: &str, new_argon2_hash: &str) -> AppResult<()> {
        let conn = self.conn.lock();
        conn.execute(
            "UPDATE users SET password_hash = ?1, hash_algo = 'argon2id', scrypt_salt = NULL, updated_at = ?2 WHERE id = ?3",
            params![new_argon2_hash, now_ms(), user_id],
        )
        .map_err(|e| AppError::Internal(format!("更新密码失败: {e}")))?;
        Ok(())
    }

    pub fn update_user_login(&self, user_id: &str) -> AppResult<()> {
        let conn = self.conn.lock();
        conn.execute(
            "UPDATE users SET last_login_at = ?1 WHERE id = ?2",
            params![now_ms(), user_id],
        )
        .map_err(|e| AppError::Internal(format!("更新登录时间失败: {e}")))?;
        Ok(())
    }

    pub fn update_user_admin_fields(
        &self,
        user_id: &str,
        display_name: Option<&str>,
        role: Option<&str>,
        status: Option<&str>,
    ) -> AppResult<UserRow> {
        let existing = self
            .get_user_by_id(user_id)?
            .ok_or_else(|| AppError::NotFound("用户不存在".to_string()))?;
        let next_name = display_name.unwrap_or(&existing.display_name);
        let next_role = role.unwrap_or(&existing.role);
        let next_status = status.unwrap_or(&existing.status);
        if !matches!(next_role, "admin" | "user" | "pending" | "disabled") {
            return Err(AppError::BadRequest("无效用户角色".to_string()));
        }
        let conn = self.conn.lock();
        conn.execute(
            "UPDATE users SET display_name = ?1, role = ?2, status = ?3, updated_at = ?4 WHERE id = ?5",
            params![next_name, next_role, next_status, now_ms(), user_id],
        )
        .map_err(|e| AppError::Internal(format!("更新用户失败: {e}")))?;
        drop(conn);
        self.get_user_by_id(user_id)?
            .ok_or_else(|| AppError::NotFound("用户不存在".to_string()))
    }

    pub fn delete_user(&self, user_id: &str) -> AppResult<bool> {
        let conn = self.conn.lock();
        let n = conn
            .execute("DELETE FROM users WHERE id = ?1", params![user_id])
            .map_err(|e| AppError::Internal(format!("删除用户失败: {e}")))?;
        Ok(n > 0)
    }

    /// Find the highest-priority active user for speculative DSH worker pre-warming:
    /// prefers most recent `last_login_at`, then `admin` role, then earliest `created_at`.
    pub fn find_prewarm_candidate_user(&self) -> AppResult<Option<UserRecord>> {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT id, username, display_name, password_hash, hash_algo, scrypt_salt, role, status, created_at, updated_at, last_login_at
             FROM users
             WHERE status = 'active' AND role IN ('admin', 'user')
             ORDER BY COALESCE(last_login_at, 0) DESC, (role = 'admin') DESC, created_at ASC
             LIMIT 1",
            [],
            Self::map_user,
        )
        .optional()
        .map_err(|e| AppError::Internal(format!("查询 DSH 预热候选用户失败: {e}")))
    }

    /// Fast user liveness check compatible with `DshWorkerPool::reap_idle_workers_with`.
    pub fn is_user_active(&self, user_id: &str) -> bool {
        let clean = user_id.trim();
        if clean.is_empty() {
            return false;
        }
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT 1 FROM users WHERE id = ?1 AND status = 'active' AND role IN ('admin', 'user') LIMIT 1",
            params![clean],
            |_| Ok(()),
        )
        .optional()
        .ok()
        .flatten()
        .is_some()
    }

    // --- Sessions ---

    pub fn create_session(
        &self,
        id_hash: &str,
        user_id: &str,
        expires_at: i64,
        peer_ip: &str,
        user_agent: &str,
    ) -> AppResult<()> {
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO sessions (id_hash, user_id, created_at, expires_at, peer_ip, user_agent)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![id_hash, user_id, now_ms(), expires_at, peer_ip, user_agent],
        )
        .map_err(|e| AppError::Internal(format!("创建会话失败: {e}")))?;
        Ok(())
    }

    pub fn get_session(&self, id_hash: &str) -> AppResult<Option<SessionRow>> {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT id_hash, user_id, created_at, expires_at, peer_ip, user_agent
             FROM sessions WHERE id_hash = ?1",
            params![id_hash],
            |r| {
                Ok(SessionRow {
                    id_hash: r.get(0)?,
                    user_id: r.get(1)?,
                    created_at: r.get(2)?,
                    expires_at: r.get(3)?,
                    peer_ip: r.get(4)?,
                    user_agent: r.get(5)?,
                })
            },
        )
        .optional()
        .map_err(|e| AppError::Internal(format!("查询会话失败: {e}")))
    }

    pub fn delete_session(&self, id_hash: &str) -> AppResult<()> {
        let conn = self.conn.lock();
        conn.execute("DELETE FROM sessions WHERE id_hash = ?1", params![id_hash])
            .map_err(|e| AppError::Internal(format!("撤销会话失败: {e}")))?;
        Ok(())
    }

    pub fn delete_user_sessions(&self, user_id: &str, keep_hash: Option<&str>) -> AppResult<()> {
        let conn = self.conn.lock();
        if let Some(keep) = keep_hash {
            conn.execute(
                "DELETE FROM sessions WHERE user_id = ?1 AND id_hash != ?2",
                params![user_id, keep],
            )
            .map_err(|e| AppError::Internal(format!("清理会话失败: {e}")))?;
        } else {
            conn.execute("DELETE FROM sessions WHERE user_id = ?1", params![user_id])
                .map_err(|e| AppError::Internal(format!("清理会话失败: {e}")))?;
        }
        Ok(())
    }

    pub fn purge_expired_sessions(&self) -> AppResult<usize> {
        let conn = self.conn.lock();
        let n = conn
            .execute("DELETE FROM sessions WHERE expires_at <= ?1", params![now_ms()])
            .map_err(|e| AppError::Internal(format!("清理过期会话失败: {e}")))?;
        Ok(n)
    }

    // --- IP Allowlist ---

    pub fn list_ip_allowlist(&self) -> AppResult<Vec<String>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare("SELECT cidr FROM ip_allowlist ORDER BY cidr ASC")
            .map_err(|e| AppError::Internal(format!("读取白名单失败: {e}")))?;
        let rows = stmt
            .query_map([], |r| r.get::<_, String>(0))
            .map_err(|e| AppError::Internal(format!("遍历白名单失败: {e}")))?;
        Ok(rows.filter_map(Result::ok).collect())
    }

    pub fn replace_ip_allowlist(&self, cidrs: &[String]) -> AppResult<()> {
        let mut conn = self.conn.lock();
        let tx = conn
            .transaction()
            .map_err(|e| AppError::Internal(format!("开启白名单事务失败: {e}")))?;
        tx.execute("DELETE FROM ip_allowlist", [])
            .map_err(|e| AppError::Internal(format!("清空白名单失败: {e}")))?;
        let now = now_ms();
        for cidr in cidrs {
            tx.execute(
                "INSERT OR IGNORE INTO ip_allowlist (cidr, comment, created_at) VALUES (?1, '', ?2)",
                params![cidr, now],
            )
            .map_err(|e| AppError::Internal(format!("写入白名单失败: {e}")))?;
        }
        tx.commit()
            .map_err(|e| AppError::Internal(format!("提交白名单失败: {e}")))?;
        Ok(())
    }

    // --- Personal API Keys ---

    pub fn create_api_key(
        &self,
        user_id: &str,
        name: &str,
        key_prefix: &str,
        key_hash: &str,
        allowed_models: &[String],
        rpm_limit: u32,
    ) -> AppResult<ApiKeyRow> {
        let id = Uuid::new_v4().to_string();
        let now = now_ms();
        let models_json = serde_json::to_string(allowed_models)
            .map_err(|e| AppError::Internal(format!("序列化模型白名单失败: {e}")))?;
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO api_keys (id, user_id, name, key_prefix, key_hash, allowed_models, rpm_limit, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![id, user_id, name, key_prefix, key_hash, models_json, rpm_limit as i64, now],
        )
        .map_err(|e| AppError::Internal(format!("创建 API Key 失败: {e}")))?;
        Ok(ApiKeyRow {
            id,
            user_id: user_id.to_string(),
            name: name.to_string(),
            key_prefix: key_prefix.to_string(),
            key_hash: key_hash.to_string(),
            allowed_models: allowed_models.to_vec(),
            rpm_limit,
            revoked_at: None,
            last_used_at: None,
            total_requests: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            created_at: now,
        })
    }

    fn map_api_key(row: &rusqlite::Row<'_>) -> rusqlite::Result<ApiKeyRow> {
        let models_raw: String = row.get(5)?;
        let allowed_models = serde_json::from_str(&models_raw).unwrap_or_default();
        Ok(ApiKeyRow {
            id: row.get(0)?,
            user_id: row.get(1)?,
            name: row.get(2)?,
            key_prefix: row.get(3)?,
            key_hash: row.get(4)?,
            allowed_models,
            rpm_limit: row.get::<_, i64>(6)?.max(1) as u32,
            revoked_at: row.get(7)?,
            last_used_at: row.get(8)?,
            total_requests: row.get(9)?,
            total_prompt_tokens: row.get(10)?,
            total_completion_tokens: row.get(11)?,
            created_at: row.get(12)?,
        })
    }

    pub fn list_user_api_keys(&self, user_id: &str) -> AppResult<Vec<ApiKeyRow>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT id, user_id, name, key_prefix, key_hash, allowed_models, rpm_limit, revoked_at, last_used_at, total_requests, total_prompt_tokens, total_completion_tokens, created_at
                 FROM api_keys WHERE user_id = ?1 ORDER BY created_at DESC",
            )
            .map_err(|e| AppError::Internal(format!("查询 API Key 失败: {e}")))?;
        let rows = stmt
            .query_map(params![user_id], Self::map_api_key)
            .map_err(|e| AppError::Internal(format!("读取 API Key 失败: {e}")))?;
        Ok(rows.filter_map(Result::ok).collect())
    }

    pub fn find_api_key_by_hash(&self, key_hash: &str) -> AppResult<Option<ApiKeyRow>> {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT id, user_id, name, key_prefix, key_hash, allowed_models, rpm_limit, revoked_at, last_used_at, total_requests, total_prompt_tokens, total_completion_tokens, created_at
             FROM api_keys WHERE key_hash = ?1",
            params![key_hash],
            Self::map_api_key,
        )
        .optional()
        .map_err(|e| AppError::Internal(format!("查询 API Key 失败: {e}")))
    }

    pub fn revoke_api_key(&self, key_id: &str, user_id: &str, is_admin: bool) -> AppResult<bool> {
        let conn = self.conn.lock();
        let n = if is_admin {
            conn.execute(
                "UPDATE api_keys SET revoked_at = ?1 WHERE id = ?2 AND revoked_at IS NULL",
                params![now_ms(), key_id],
            )
        } else {
            conn.execute(
                "UPDATE api_keys SET revoked_at = ?1 WHERE id = ?2 AND user_id = ?3 AND revoked_at IS NULL",
                params![now_ms(), key_id, user_id],
            )
        }
        .map_err(|e| AppError::Internal(format!("吊销 API Key 失败: {e}")))?;
        Ok(n > 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_usage(&self, entry: &UsageLogEntry) -> AppResult<()> {
        let now = now_ms();
        let pt = entry.prompt_tokens.max(0);
        let ct = entry.completion_tokens.max(0);
        let cached = entry.cached_tokens.max(0);
        let reasoning = entry.reasoning_tokens.max(0);
        let duration_ms = entry.duration_ms.max(0);
        let ttft_ms = if entry.ttft_ms.is_finite() && entry.ttft_ms > 0.0 {
            round_clean_f64(entry.ttft_ms, 2)
        } else {
            0.0
        };
        let decode_tps = if entry.decode_tps.is_finite() && entry.decode_tps > 0.0 {
            round_clean_f64(entry.decode_tps, 2)
        } else {
            0.0
        };
        let source = match entry.source.trim().to_ascii_lowercase().as_str() {
            "workbench" => "workbench",
            "chat" => "chat",
            _ => "api",
        };
        let tool_calls = entry.tool_calls.max(0);
        let tool_errors = entry.tool_errors.max(0);
        let tool_ms = entry.tool_ms.max(0);
        let retries = entry.retries.max(0);
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO usage_logs (
                user_id, api_key_id, model, source, workspace_id, conversation_id,
                prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens,
                status_code, duration_ms, ttft_ms, decode_tps,
                tool_calls, tool_errors, tool_ms, retries, created_at
             )
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19)",
            params![
                entry.user_id.as_deref(),
                entry.api_key_id.as_deref(),
                &entry.model,
                source,
                &entry.workspace_id,
                &entry.conversation_id,
                pt,
                ct,
                cached,
                reasoning,
                entry.status_code as i64,
                duration_ms,
                ttft_ms,
                decode_tps,
                tool_calls,
                tool_errors,
                tool_ms,
                retries,
                now
            ],
        )
        .map_err(|e| AppError::Internal(format!("记录用量日志失败: {e}")))?;

        if let Some(ref kid) = entry.api_key_id {
            conn.execute(
                "UPDATE api_keys SET last_used_at = ?1, total_requests = total_requests + 1,
                 total_prompt_tokens = total_prompt_tokens + ?2,
                 total_completion_tokens = total_completion_tokens + ?3
                 WHERE id = ?4",
                params![now, pt, ct, kid],
            )
            .map_err(|e| AppError::Internal(format!("更新 API Key 用量失败: {e}")))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_api_usage(
        &self,
        user_id: Option<&str>,
        api_key_id: Option<&str>,
        model: &str,
        prompt_tokens: i64,
        completion_tokens: i64,
        cached_tokens: i64,
        status_code: u16,
        duration_ms: i64,
    ) -> AppResult<()> {
        self.record_usage(&UsageLogEntry {
            user_id: user_id.map(str::to_string),
            api_key_id: api_key_id.map(str::to_string),
            model: model.to_string(),
            source: "api".to_string(),
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            status_code,
            duration_ms,
            ..UsageLogEntry::default()
        })
    }

    fn map_usage_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<UsageRow> {
        Ok(UsageRow {
            id: r.get(0)?,
            user_id: r.get(1)?,
            api_key_id: r.get(2)?,
            model: r.get(3)?,
            source: r.get(4)?,
            workspace_id: r.get(5)?,
            conversation_id: r.get(6)?,
            prompt_tokens: r.get(7)?,
            completion_tokens: r.get(8)?,
            cached_tokens: r.get(9)?,
            reasoning_tokens: r.get(10)?,
            status_code: r.get(11)?,
            duration_ms: r.get(12)?,
            ttft_ms: r.get(13)?,
            decode_tps: r.get(14)?,
            tool_calls: r.get(15)?,
            tool_errors: r.get(16)?,
            tool_ms: r.get(17)?,
            retries: r.get(18)?,
            created_at: r.get(19)?,
        })
    }

    pub fn get_usage_summary(&self, user_id: Option<&str>, limit: usize) -> AppResult<UsageSummary> {
        let conn = self.conn.lock();
        let (total_req, total_prompt, total_comp, total_cached): (i64, i64, i64, i64) =
            if let Some(uid) = user_id {
                conn.query_row(
                    "SELECT COUNT(*), COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0), COALESCE(SUM(cached_tokens), 0)
                     FROM usage_logs WHERE user_id = ?1",
                    params![uid],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
                )
                .map_err(|e| AppError::Internal(format!("查询用量汇总失败: {e}")))?
            } else {
                conn.query_row(
                    "SELECT COUNT(*), COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0), COALESCE(SUM(cached_tokens), 0)
                     FROM usage_logs",
                    [],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
                )
                .map_err(|e| AppError::Internal(format!("查询用量汇总失败: {e}")))?
            };

        let mut recent = Vec::new();
        if let Some(uid) = user_id {
            let mut stmt = conn
                .prepare(
                    "SELECT id, user_id, api_key_id, model, source, workspace_id, conversation_id,
                            prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens,
                            status_code, duration_ms, ttft_ms, decode_tps,
                            tool_calls, tool_errors, tool_ms, retries, created_at
                     FROM usage_logs WHERE user_id = ?1 ORDER BY created_at DESC, id DESC LIMIT ?2",
                )
                .map_err(|e| AppError::Internal(format!("查询用量明细失败: {e}")))?;
            let rows = stmt
                .query_map(params![uid, limit as i64], Self::map_usage_row)
                .map_err(|e| AppError::Internal(format!("读取用量明细失败: {e}")))?;
            recent.extend(rows.filter_map(Result::ok));
        } else {
            let mut stmt = conn
                .prepare(
                    "SELECT id, user_id, api_key_id, model, source, workspace_id, conversation_id,
                            prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens,
                            status_code, duration_ms, ttft_ms, decode_tps,
                            tool_calls, tool_errors, tool_ms, retries, created_at
                     FROM usage_logs ORDER BY created_at DESC, id DESC LIMIT ?1",
                )
                .map_err(|e| AppError::Internal(format!("查询用量明细失败: {e}")))?;
            let rows = stmt
                .query_map(params![limit as i64], Self::map_usage_row)
                .map_err(|e| AppError::Internal(format!("读取用量明细失败: {e}")))?;
            recent.extend(rows.filter_map(Result::ok));
        }

        Ok(UsageSummary {
            total_requests: total_req,
            total_prompt_tokens: total_prompt,
            total_completion_tokens: total_comp,
            total_cached_tokens: total_cached,
            recent,
        })
    }

    pub fn query_usage_summary(&self, user_id: Option<&str>, limit: usize) -> AppResult<Value> {
        self.query_usage_analytics(&UsageQueryFilter {
            range: "all".to_string(),
            user_id: user_id.map(str::to_string),
            page: 1,
            page_size: limit.clamp(1, 500),
            ..UsageQueryFilter::default()
        })
    }

    pub fn query_usage_analytics(&self, filter: &UsageQueryFilter) -> AppResult<Value> {
        let conn = self.conn.lock();
        let norm_range = match filter.range.trim().to_ascii_lowercase().as_str() {
            "today" => "today",
            "30d" => "30d",
            "all" => "all",
            _ => "7d",
        };
        let page = filter.page.max(1);
        let page_size = filter.page_size.clamp(1, 500);
        let offset = (page - 1).saturating_mul(page_size);

        let mut clauses: Vec<String> = Vec::new();
        let mut bound: Vec<SqlValue> = Vec::new();

        match norm_range {
            "today" => {
                let start_ms: i64 = conn
                    .query_row(
                        "SELECT CAST(strftime('%s', 'now', 'localtime', 'start of day', 'utc') AS INTEGER) * 1000",
                        [],
                        |r| r.get(0),
                    )
                    .unwrap_or_else(|_| {
                        let now = now_ms();
                        now - now.rem_euclid(86_400_000)
                    });
                clauses.push("u.created_at >= ?".to_string());
                bound.push(SqlValue::Integer(start_ms));
            }
            "7d" => {
                let since = now_ms().saturating_sub(7 * 86_400_000);
                clauses.push("u.created_at >= ?".to_string());
                bound.push(SqlValue::Integer(since));
            }
            "30d" => {
                let since = now_ms().saturating_sub(30 * 86_400_000);
                clauses.push("u.created_at >= ?".to_string());
                bound.push(SqlValue::Integer(since));
            }
            _ => {}
        }

        if let Some(uid) = filter
            .user_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all"))
        {
            clauses.push("u.user_id = ?".to_string());
            bound.push(SqlValue::Text(uid.to_string()));
        }
        if let Some(kid) = filter
            .api_key_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all"))
        {
            clauses.push("u.api_key_id = ?".to_string());
            bound.push(SqlValue::Text(kid.to_string()));
        }
        if let Some(model) = filter
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all"))
        {
            clauses.push("u.model = ?".to_string());
            bound.push(SqlValue::Text(model.to_string()));
        }
        if let Some(src) = filter.source.as_deref().map(str::trim) {
            let low = src.to_ascii_lowercase();
            if matches!(low.as_str(), "workbench" | "chat" | "api") {
                clauses.push("u.source = ?".to_string());
                bound.push(SqlValue::Text(low));
            }
        }
        if let Some(q) = filter.search.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let mut pat = String::with_capacity(q.len() + 2);
            pat.push('%');
            for ch in q.chars() {
                match ch {
                    '\\' | '%' | '_' => {
                        pat.push('\\');
                        pat.push(ch);
                    }
                    c => pat.push(c),
                }
            }
            pat.push('%');
            clauses.push(
                "(LOWER(u.model) LIKE LOWER(?) ESCAPE '\\' \
                  OR LOWER(u.source) LIKE LOWER(?) ESCAPE '\\' \
                  OR LOWER(u.conversation_id) LIKE LOWER(?) ESCAPE '\\' \
                  OR LOWER(u.workspace_id) LIKE LOWER(?) ESCAPE '\\' \
                  OR LOWER(COALESCE(c.title, '')) LIKE LOWER(?) ESCAPE '\\' \
                  OR LOWER(COALESCE(w.name, '')) LIKE LOWER(?) ESCAPE '\\' \
                  OR LOWER(COALESCE(usr.username, '')) LIKE LOWER(?) ESCAPE '\\' \
                  OR LOWER(COALESCE(usr.display_name, '')) LIKE LOWER(?) ESCAPE '\\' \
                  OR LOWER(COALESCE(k.name, '')) LIKE LOWER(?) ESCAPE '\\')"
                    .to_string(),
            );
            for _ in 0..9 {
                bound.push(SqlValue::Text(pat.clone()));
            }
        }

        let from_join = "FROM usage_logs u
                         LEFT JOIN conversations c ON u.conversation_id != '' AND c.id = u.conversation_id
                         LEFT JOIN workspaces w ON u.workspace_id != '' AND w.id = u.workspace_id
                         LEFT JOIN users usr ON u.user_id IS NOT NULL AND usr.id = u.user_id
                         LEFT JOIN api_keys k ON u.api_key_id IS NOT NULL AND k.id = u.api_key_id";
        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", clauses.join(" AND "))
        };

        // 1. KPIs (true SQL aggregation over ALL matching rows)
        let kpi_sql = format!(
            "SELECT
                COUNT(*),
                COALESCE(SUM(CASE WHEN u.status_code >= 400 OR u.status_code = 0 THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(u.prompt_tokens), 0),
                COALESCE(SUM(u.completion_tokens), 0),
                COALESCE(SUM(u.cached_tokens), 0),
                COALESCE(SUM(u.reasoning_tokens), 0),
                COALESCE(AVG(CASE WHEN u.ttft_ms > 0 THEN u.ttft_ms END), 0.0),
                COALESCE(AVG(CASE WHEN u.duration_ms > 0 THEN CAST(u.duration_ms AS REAL) END), 0.0),
                COALESCE(AVG(CASE WHEN u.decode_tps > 0 THEN u.decode_tps END), 0.0),
                COALESCE(SUM(u.tool_calls), 0),
                COALESCE(SUM(u.tool_errors), 0),
                COALESCE(SUM(u.tool_ms), 0),
                COALESCE(SUM(u.retries), 0),
                COUNT(DISTINCT CASE
                    WHEN u.conversation_id != '' THEN u.source || ':' || u.conversation_id
                    WHEN u.workspace_id != '' THEN u.source || ':' || u.workspace_id
                    ELSE NULL
                END),
                COUNT(DISTINCT CAST(u.created_at / 3600000 AS INTEGER)),
                COALESCE(SUM(u.duration_ms), 0)
             {from_join} {where_sql}"
        );
        let (
            total_requests,
            error_requests,
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            reasoning_tokens,
            avg_ttft_ms,
            avg_latency_ms,
            avg_decode_tps,
            tool_calls,
            tool_errors,
            total_tool_ms,
            retries,
            tracked_conversations,
            active_hour_buckets,
            total_duration_ms,
        ): (
            i64,
            i64,
            i64,
            i64,
            i64,
            i64,
            f64,
            f64,
            f64,
            i64,
            i64,
            i64,
            i64,
            i64,
            i64,
            i64,
        ) = conn
            .query_row(&kpi_sql, params_from_iter(bound.iter()), |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                    r.get(7)?,
                    r.get(8)?,
                    r.get(9)?,
                    r.get(10)?,
                    r.get(11)?,
                    r.get(12)?,
                    r.get(13)?,
                    r.get(14)?,
                    r.get(15)?,
                ))
            })
            .map_err(|e| AppError::Internal(format!("聚合用量 KPI 失败: {e}")))?;

        let total_tokens = prompt_tokens.saturating_add(completion_tokens);
        let cache_hit_rate = if prompt_tokens > 0 {
            round_clean_f64(
                ((cached_tokens as f64) / (prompt_tokens as f64) * 100.0).clamp(0.0, 100.0),
                2,
            )
        } else {
            0.0
        };
        let cache_health_grade = if prompt_tokens <= 0 {
            "N/A"
        } else if cache_hit_rate >= 70.0 {
            "A"
        } else if cache_hit_rate >= 45.0 {
            "B"
        } else if cache_hit_rate >= 20.0 {
            "C"
        } else {
            "D"
        };
        let active_hours = if total_requests <= 0 {
            0.0
        } else {
            round_clean_f64(
                (active_hour_buckets as f64).max((total_duration_ms as f64) / 3_600_000.0),
                2,
            )
        };

        // 2. Per-model breakdown (`byModel`)
        let by_model_sql = format!(
            "SELECT
                u.model,
                COUNT(*),
                COALESCE(SUM(CASE WHEN u.status_code >= 400 OR u.status_code = 0 THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(u.prompt_tokens), 0),
                COALESCE(SUM(u.completion_tokens), 0),
                COALESCE(SUM(u.cached_tokens), 0),
                COALESCE(SUM(u.reasoning_tokens), 0),
                COALESCE(AVG(CASE WHEN u.ttft_ms > 0 THEN u.ttft_ms END), 0.0),
                COALESCE(AVG(CASE WHEN u.duration_ms > 0 THEN CAST(u.duration_ms AS REAL) END), 0.0),
                COALESCE(AVG(CASE WHEN u.decode_tps > 0 THEN u.decode_tps END), 0.0),
                COALESCE(SUM(u.tool_calls), 0),
                COALESCE(SUM(u.tool_errors), 0),
                COALESCE(SUM(u.retries), 0)
             {from_join} {where_sql}
             GROUP BY u.model
             ORDER BY (COALESCE(SUM(u.prompt_tokens), 0) + COALESCE(SUM(u.completion_tokens), 0)) DESC, COUNT(*) DESC"
        );
        let mut by_model = Vec::new();
        {
            let mut stmt = conn
                .prepare(&by_model_sql)
                .map_err(|e| AppError::Internal(format!("查询模型维度聚合失败: {e}")))?;
            let rows = stmt
                .query_map(params_from_iter(bound.iter()), |r| {
                    let model: String = r.get(0)?;
                    let reqs: i64 = r.get(1)?;
                    let errs: i64 = r.get(2)?;
                    let pt: i64 = r.get(3)?;
                    let ct: i64 = r.get(4)?;
                    let cached: i64 = r.get(5)?;
                    let reasoning: i64 = r.get(6)?;
                    let ttft: f64 = r.get(7)?;
                    let lat: f64 = r.get(8)?;
                    let tps: f64 = r.get(9)?;
                    let tc: i64 = r.get(10)?;
                    let te: i64 = r.get(11)?;
                    let ret: i64 = r.get(12)?;
                    let tot = pt.saturating_add(ct);
                    let share = if total_tokens > 0 {
                        round_clean_f64(((tot as f64) / (total_tokens as f64) * 100.0).clamp(0.0, 100.0), 2)
                    } else if total_requests > 0 {
                        round_clean_f64(((reqs as f64) / (total_requests as f64) * 100.0).clamp(0.0, 100.0), 2)
                    } else {
                        0.0
                    };
                    let hit = if pt > 0 {
                        round_clean_f64(((cached as f64) / (pt as f64) * 100.0).clamp(0.0, 100.0), 2)
                    } else {
                        0.0
                    };
                    let r_ratio = if ct > 0 {
                        round_clean_f64(((reasoning as f64) / (ct as f64) * 100.0).clamp(0.0, 100.0), 2)
                    } else {
                        0.0
                    };
                    Ok(json!({
                        "model": model,
                        "requests": reqs,
                        "errorRequests": errs,
                        "promptTokens": pt,
                        "completionTokens": ct,
                        "cachedTokens": cached,
                        "reasoningTokens": reasoning,
                        "totalTokens": tot,
                        "sharePct": share,
                        "avgTtftMs": round_clean_f64(ttft, 2),
                        "avgLatencyMs": round_clean_f64(lat, 2),
                        "avgDecodeTps": round_clean_f64(tps, 2),
                        "cacheHitRate": hit,
                        "reasoningRatio": r_ratio,
                        "toolCalls": tc,
                        "toolErrors": te,
                        "retries": ret,
                    }))
                })
                .map_err(|e| AppError::Internal(format!("读取模型维度聚合失败: {e}")))?;
            by_model.extend(rows.filter_map(Result::ok));
        }

        // 3. Daily stacked by model (`dailyByModel`)
        let daily_sql = format!(
            "SELECT
                COALESCE(date(u.created_at / 1000, 'unixepoch', 'localtime'), '1970-01-01') AS day,
                u.model,
                COUNT(*),
                COALESCE(SUM(u.prompt_tokens), 0),
                COALESCE(SUM(u.completion_tokens), 0),
                COALESCE(SUM(u.cached_tokens), 0)
             {from_join} {where_sql}
             GROUP BY day, u.model
             ORDER BY day ASC"
        );
        #[derive(Default)]
        struct DailyAcc {
            prompt: i64,
            completion: i64,
            cached: i64,
            requests: i64,
            models: BTreeMap<String, i64>,
        }
        let mut daily_map: BTreeMap<String, DailyAcc> = BTreeMap::new();
        {
            let mut stmt = conn
                .prepare(&daily_sql)
                .map_err(|e| AppError::Internal(format!("查询按日模型聚合失败: {e}")))?;
            let rows = stmt
                .query_map(params_from_iter(bound.iter()), |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, i64>(2)?,
                        r.get::<_, i64>(3)?,
                        r.get::<_, i64>(4)?,
                        r.get::<_, i64>(5)?,
                    ))
                })
                .map_err(|e| AppError::Internal(format!("读取按日模型聚合失败: {e}")))?;
            for (day, model, reqs, pt, ct, cached) in rows.flatten() {
                let acc = daily_map.entry(day).or_default();
                acc.prompt = acc.prompt.saturating_add(pt);
                acc.completion = acc.completion.saturating_add(ct);
                acc.cached = acc.cached.saturating_add(cached);
                acc.requests = acc.requests.saturating_add(reqs);
                let tot = pt.saturating_add(ct);
                *acc.models.entry(model).or_insert(0) += tot;
            }
        }
        let daily_by_model: Vec<Value> = daily_map
            .into_iter()
            .map(|(date, acc)| {
                json!({
                    "date": date,
                    "totalTokens": acc.prompt.saturating_add(acc.completion),
                    "promptTokens": acc.prompt,
                    "completionTokens": acc.completion,
                    "cachedTokens": acc.cached,
                    "requests": acc.requests,
                    "models": acc.models,
                })
            })
            .collect();

        // 4. By source (`bySource`)
        let by_source_sql = format!(
            "SELECT
                u.source,
                COUNT(*),
                COALESCE(SUM(u.prompt_tokens), 0),
                COALESCE(SUM(u.completion_tokens), 0),
                COALESCE(SUM(u.cached_tokens), 0),
                COALESCE(AVG(CASE WHEN u.ttft_ms > 0 THEN u.ttft_ms END), 0.0)
             {from_join} {where_sql}
             GROUP BY u.source
             ORDER BY (COALESCE(SUM(u.prompt_tokens), 0) + COALESCE(SUM(u.completion_tokens), 0)) DESC, COUNT(*) DESC"
        );
        let mut by_source = Vec::new();
        {
            let mut stmt = conn
                .prepare(&by_source_sql)
                .map_err(|e| AppError::Internal(format!("查询来源维度聚合失败: {e}")))?;
            let rows = stmt
                .query_map(params_from_iter(bound.iter()), |r| {
                    let source: String = r.get(0)?;
                    let reqs: i64 = r.get(1)?;
                    let pt: i64 = r.get(2)?;
                    let ct: i64 = r.get(3)?;
                    let cached: i64 = r.get(4)?;
                    let ttft: f64 = r.get(5)?;
                    Ok(json!({
                        "source": source,
                        "requests": reqs,
                        "totalTokens": pt.saturating_add(ct),
                        "promptTokens": pt,
                        "completionTokens": ct,
                        "cachedTokens": cached,
                        "avgTtftMs": round_clean_f64(ttft, 2),
                    }))
                })
                .map_err(|e| AppError::Internal(format!("读取来源维度聚合失败: {e}")))?;
            by_source.extend(rows.filter_map(Result::ok));
        }

        // 5. By API key (`byKey`)
        let by_key_sql = format!(
            "SELECT
                COALESCE(u.api_key_id, ''),
                COALESCE(k.name, CASE WHEN u.api_key_id IS NULL THEN '控制台/内部' ELSE u.api_key_id END),
                COALESCE(k.key_prefix, ''),
                COUNT(*),
                COALESCE(SUM(u.prompt_tokens), 0),
                COALESCE(SUM(u.completion_tokens), 0),
                COALESCE(SUM(u.cached_tokens), 0),
                COALESCE(AVG(CASE WHEN u.ttft_ms > 0 THEN u.ttft_ms END), 0.0)
             {from_join} {where_sql}
             GROUP BY COALESCE(u.api_key_id, '')
             ORDER BY (COALESCE(SUM(u.prompt_tokens), 0) + COALESCE(SUM(u.completion_tokens), 0)) DESC, COUNT(*) DESC"
        );
        let mut by_key = Vec::new();
        {
            let mut stmt = conn
                .prepare(&by_key_sql)
                .map_err(|e| AppError::Internal(format!("查询密钥维度聚合失败: {e}")))?;
            let rows = stmt
                .query_map(params_from_iter(bound.iter()), |r| {
                    let kid: String = r.get(0)?;
                    let name: String = r.get(1)?;
                    let prefix: String = r.get(2)?;
                    let reqs: i64 = r.get(3)?;
                    let pt: i64 = r.get(4)?;
                    let ct: i64 = r.get(5)?;
                    let cached: i64 = r.get(6)?;
                    let ttft: f64 = r.get(7)?;
                    Ok(json!({
                        "apiKeyId": kid,
                        "name": name,
                        "keyPrefix": prefix,
                        "requests": reqs,
                        "promptTokens": pt,
                        "completionTokens": ct,
                        "cachedTokens": cached,
                        "totalTokens": pt.saturating_add(ct),
                        "avgTtftMs": round_clean_f64(ttft, 2),
                    }))
                })
                .map_err(|e| AppError::Internal(format!("读取密钥维度聚合失败: {e}")))?;
            by_key.extend(rows.filter_map(Result::ok));
        }

        // 6. By user (`byUser`)
        let by_user_sql = format!(
            "SELECT
                COALESCE(u.user_id, ''),
                COALESCE(usr.username, CASE WHEN u.user_id IS NULL THEN 'system' ELSE u.user_id END),
                COALESCE(NULLIF(usr.display_name, ''), usr.username, CASE WHEN u.user_id IS NULL THEN '系统/全局密钥' ELSE u.user_id END),
                COUNT(*),
                COALESCE(SUM(u.prompt_tokens), 0),
                COALESCE(SUM(u.completion_tokens), 0),
                COALESCE(SUM(u.cached_tokens), 0),
                COALESCE(AVG(CASE WHEN u.ttft_ms > 0 THEN u.ttft_ms END), 0.0)
             {from_join} {where_sql}
             GROUP BY COALESCE(u.user_id, '')
             ORDER BY (COALESCE(SUM(u.prompt_tokens), 0) + COALESCE(SUM(u.completion_tokens), 0)) DESC, COUNT(*) DESC"
        );
        let mut by_user = Vec::new();
        {
            let mut stmt = conn
                .prepare(&by_user_sql)
                .map_err(|e| AppError::Internal(format!("查询用户维度聚合失败: {e}")))?;
            let rows = stmt
                .query_map(params_from_iter(bound.iter()), |r| {
                    let uid: String = r.get(0)?;
                    let username: String = r.get(1)?;
                    let display_name: String = r.get(2)?;
                    let reqs: i64 = r.get(3)?;
                    let pt: i64 = r.get(4)?;
                    let ct: i64 = r.get(5)?;
                    let cached: i64 = r.get(6)?;
                    let ttft: f64 = r.get(7)?;
                    Ok(json!({
                        "userId": uid,
                        "username": username,
                        "displayName": display_name,
                        "requests": reqs,
                        "promptTokens": pt,
                        "completionTokens": ct,
                        "cachedTokens": cached,
                        "totalTokens": pt.saturating_add(ct),
                        "avgTtftMs": round_clean_f64(ttft, 2),
                    }))
                })
                .map_err(|e| AppError::Internal(format!("读取用户维度聚合失败: {e}")))?;
            by_user.extend(rows.filter_map(Result::ok));
        }

        // 7. Top 25 sessions/conversations (`conversations`)
        let conv_sql = format!(
            "SELECT
                CASE
                    WHEN u.conversation_id != '' THEN u.conversation_id
                    WHEN u.workspace_id != '' THEN u.workspace_id
                    ELSE 'api:' || COALESCE(u.api_key_id, 'global')
                END AS session_key,
                COALESCE(
                    NULLIF(c.title, ''),
                    CASE
                        WHEN u.workspace_id != '' AND COALESCE(w.name, '') != '' AND u.conversation_id != ''
                            THEN w.name || ' · ' || substr(u.conversation_id, 1, 12)
                        ELSE NULL
                    END,
                    NULLIF(w.name, ''),
                    NULLIF(u.conversation_id, ''),
                    NULLIF(u.workspace_id, ''),
                    NULLIF(k.name, ''),
                    CASE u.source
                        WHEN 'workbench' THEN '工作台会话'
                        WHEN 'chat' THEN '对话会话'
                        ELSE '外部 API 调用'
                    END
                ) AS title,
                u.source,
                MAX(u.workspace_id),
                u.model,
                COUNT(*),
                COALESCE(SUM(u.prompt_tokens), 0),
                COALESCE(SUM(u.completion_tokens), 0),
                COALESCE(SUM(u.cached_tokens), 0),
                COALESCE(SUM(u.reasoning_tokens), 0),
                COALESCE(SUM(u.duration_ms), 0),
                COALESCE(SUM(u.tool_ms), 0),
                COALESCE(AVG(CASE WHEN u.ttft_ms > 0 THEN u.ttft_ms END), 0.0),
                COALESCE(SUM(u.tool_calls), 0),
                COALESCE(SUM(u.tool_errors), 0),
                COALESCE(SUM(u.retries), 0),
                MAX(u.created_at)
             {from_join} {where_sql}
             GROUP BY session_key, u.source, u.model
             ORDER BY (COALESCE(SUM(u.prompt_tokens), 0) + COALESCE(SUM(u.completion_tokens), 0)) DESC, MAX(u.created_at) DESC
             LIMIT 25"
        );
        let mut conversations = Vec::new();
        {
            let mut stmt = conn
                .prepare(&conv_sql)
                .map_err(|e| AppError::Internal(format!("查询会话维度聚合失败: {e}")))?;
            let rows = stmt
                .query_map(params_from_iter(bound.iter()), |r| {
                    let id: String = r.get(0)?;
                    let title: String = r.get(1)?;
                    let source: String = r.get(2)?;
                    let workspace_id: String = r.get(3)?;
                    let model: String = r.get(4)?;
                    let reqs: i64 = r.get(5)?;
                    let pt: i64 = r.get(6)?;
                    let ct: i64 = r.get(7)?;
                    let cached: i64 = r.get(8)?;
                    let reasoning: i64 = r.get(9)?;
                    let model_ms: i64 = r.get(10)?;
                    let tool_ms: i64 = r.get(11)?;
                    let ttft: f64 = r.get(12)?;
                    let tc: i64 = r.get(13)?;
                    let te: i64 = r.get(14)?;
                    let ret: i64 = r.get(15)?;
                    let last_at: i64 = r.get(16)?;
                    Ok(json!({
                        "id": id,
                        "title": title,
                        "source": source,
                        "workspaceId": workspace_id,
                        "model": model,
                        "requests": reqs,
                        "totalTokens": pt.saturating_add(ct),
                        "promptTokens": pt,
                        "completionTokens": ct,
                        "cachedTokens": cached,
                        "reasoningTokens": reasoning,
                        "totalDurationMs": model_ms.saturating_add(tool_ms),
                        "modelMs": model_ms,
                        "toolMs": tool_ms,
                        "avgTtftMs": round_clean_f64(ttft, 2),
                        "toolCalls": tc,
                        "toolErrors": te,
                        "retries": ret,
                        "lastAt": last_at,
                    }))
                })
                .map_err(|e| AppError::Internal(format!("读取会话维度聚合失败: {e}")))?;
            conversations.extend(rows.filter_map(Result::ok));
        }

        // 8. Paginated recent rows (`recent`)
        let recent_sql = format!(
            "SELECT u.id, u.user_id, u.api_key_id, u.model, u.source, u.workspace_id, u.conversation_id,
                    u.prompt_tokens, u.completion_tokens, u.cached_tokens, u.reasoning_tokens,
                    u.status_code, u.duration_ms, u.ttft_ms, u.decode_tps,
                    u.tool_calls, u.tool_errors, u.tool_ms, u.retries, u.created_at
             {from_join} {where_sql}
             ORDER BY u.created_at DESC, u.id DESC
             LIMIT ? OFFSET ?"
        );
        let mut recent_params = bound;
        recent_params.push(SqlValue::Integer(page_size as i64));
        recent_params.push(SqlValue::Integer(offset.min(i64::MAX as usize) as i64));
        let mut recent = Vec::new();
        {
            let mut stmt = conn
                .prepare(&recent_sql)
                .map_err(|e| AppError::Internal(format!("查询用量明细分页失败: {e}")))?;
            let rows = stmt
                .query_map(params_from_iter(recent_params.iter()), Self::map_usage_row)
                .map_err(|e| AppError::Internal(format!("读取用量明细分页失败: {e}")))?;
            recent.extend(rows.filter_map(Result::ok));
        }

        Ok(json!({
            "range": norm_range,
            "totalRequests": total_requests,
            "totalPromptTokens": prompt_tokens,
            "totalCompletionTokens": completion_tokens,
            "totalCachedTokens": cached_tokens,
            "summary": {
                "totalRequests": total_requests,
                "totalPromptTokens": prompt_tokens,
                "totalCompletionTokens": completion_tokens,
                "totalCachedTokens": cached_tokens,
                "totalTokens": total_tokens,
                "totalReasoningTokens": reasoning_tokens,
            },
            "kpis": {
                "totalRequests": total_requests,
                "errorRequests": error_requests,
                "totalTokens": total_tokens,
                "promptTokens": prompt_tokens,
                "completionTokens": completion_tokens,
                "cachedTokens": cached_tokens,
                "reasoningTokens": reasoning_tokens,
                "cacheHitRate": cache_hit_rate,
                "cacheHealthGrade": cache_health_grade,
                "activeHours": active_hours,
                "avgTtftMs": round_clean_f64(avg_ttft_ms, 2),
                "avgLatencyMs": round_clean_f64(avg_latency_ms, 2),
                "avgDecodeTps": round_clean_f64(avg_decode_tps, 2),
                "toolCalls": tool_calls,
                "toolErrors": tool_errors,
                "totalToolMs": total_tool_ms,
                "retries": retries,
                "trackedConversations": tracked_conversations,
            },
            "byModel": by_model,
            "dailyByModel": daily_by_model,
            "bySource": by_source,
            "byKey": by_key,
            "byUser": by_user,
            "conversations": conversations,
            "recent": recent,
            "totalRecentCount": total_requests,
            "page": page,
            "pageSize": page_size,
        }))
    }

    // --- Workspaces & Members ---

    pub fn ensure_personal_workspace(
        &self,
        user_id: &str,
        username: &str,
    ) -> AppResult<WorkspaceRow> {
        let conn = self.conn.lock();
        let existing: Option<WorkspaceRow> = conn
            .query_row(
                "SELECT id, name, description, owner_id, is_personal, created_at, updated_at
                 FROM workspaces WHERE owner_id = ?1 AND is_personal = 1 LIMIT 1",
                params![user_id],
                |r| {
                    Ok(WorkspaceRow {
                        id: r.get(0)?,
                        name: r.get(1)?,
                        description: r.get(2)?,
                        owner_id: r.get(3)?,
                        is_personal: r.get::<_, i64>(4)? != 0,
                        member_role: Some("owner".to_string()),
                        created_at: r.get(5)?,
                        updated_at: r.get(6)?,
                    })
                },
            )
            .optional()
            .map_err(|e| AppError::Internal(format!("查询个人工作区失败: {e}")))?;
        if let Some(ws) = existing {
            return Ok(ws);
        }
        let ws_id = format!("ws-{}", &Uuid::new_v4().simple().to_string()[..12]);
        let now = now_ms();
        let name = format!("{username} 个人工作区");
        conn.execute(
            "INSERT INTO workspaces (id, name, description, owner_id, is_personal, created_at, updated_at)
             VALUES (?1, ?2, '', ?3, 1, ?4, ?4)",
            params![ws_id, name, user_id, now],
        )
        .map_err(|e| AppError::Internal(format!("创建个人工作区失败: {e}")))?;
        conn.execute(
            "INSERT OR IGNORE INTO workspace_members (workspace_id, user_id, role, created_at)
             VALUES (?1, ?2, 'owner', ?3)",
            params![ws_id, user_id, now],
        )
        .map_err(|e| AppError::Internal(format!("添加工作区成员失败: {e}")))?;
        Ok(WorkspaceRow {
            id: ws_id,
            name,
            description: String::new(),
            owner_id: user_id.to_string(),
            is_personal: true,
            member_role: Some("owner".to_string()),
            created_at: now,
            updated_at: now,
        })
    }

    pub fn create_workspace(
        &self,
        owner_id: &str,
        name: &str,
        description: &str,
    ) -> AppResult<WorkspaceRow> {
        let ws_id = format!("ws-{}", &Uuid::new_v4().simple().to_string()[..12]);
        let now = now_ms();
        let mut conn = self.conn.lock();
        let tx = conn
            .transaction()
            .map_err(|e| AppError::Internal(format!("开启工作区事务失败: {e}")))?;
        tx.execute(
            "INSERT INTO workspaces (id, name, description, owner_id, is_personal, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, 0, ?5, ?5)",
            params![ws_id, name, description, owner_id, now],
        )
        .map_err(|e| AppError::Internal(format!("创建工作区失败: {e}")))?;
        tx.execute(
            "INSERT INTO workspace_members (workspace_id, user_id, role, created_at)
             VALUES (?1, ?2, 'owner', ?3)",
            params![ws_id, owner_id, now],
        )
        .map_err(|e| AppError::Internal(format!("添加工作区拥有者失败: {e}")))?;
        tx.commit()
            .map_err(|e| AppError::Internal(format!("提交工作区事务失败: {e}")))?;
        Ok(WorkspaceRow {
            id: ws_id,
            name: name.to_string(),
            description: description.to_string(),
            owner_id: owner_id.to_string(),
            is_personal: false,
            member_role: Some("owner".to_string()),
            created_at: now,
            updated_at: now,
        })
    }

    pub fn list_workspaces_for_user(
        &self,
        user_id: &str,
        is_admin: bool,
    ) -> AppResult<Vec<WorkspaceRow>> {
        let conn = self.conn.lock();
        if is_admin {
            let mut stmt = conn
                .prepare(
                    "SELECT w.id, w.name, w.description, w.owner_id, w.is_personal,
                            COALESCE(m.role, 'admin'), w.created_at, w.updated_at
                     FROM workspaces w
                     LEFT JOIN workspace_members m ON m.workspace_id = w.id AND m.user_id = ?1
                     ORDER BY w.is_personal DESC, w.created_at ASC",
                )
                .map_err(|e| AppError::Internal(format!("查询工作区失败: {e}")))?;
            let rows = stmt
                .query_map(params![user_id], |r| {
                    Ok(WorkspaceRow {
                        id: r.get(0)?,
                        name: r.get(1)?,
                        description: r.get(2)?,
                        owner_id: r.get(3)?,
                        is_personal: r.get::<_, i64>(4)? != 0,
                        member_role: r.get(5)?,
                        created_at: r.get(6)?,
                        updated_at: r.get(7)?,
                    })
                })
                .map_err(|e| AppError::Internal(format!("读取工作区失败: {e}")))?;
            Ok(rows.filter_map(Result::ok).collect())
        } else {
            let mut stmt = conn
                .prepare(
                    "SELECT w.id, w.name, w.description, w.owner_id, w.is_personal, m.role, w.created_at, w.updated_at
                     FROM workspaces w
                     INNER JOIN workspace_members m ON m.workspace_id = w.id
                     WHERE m.user_id = ?1
                     ORDER BY w.is_personal DESC, w.created_at ASC",
                )
                .map_err(|e| AppError::Internal(format!("查询工作区失败: {e}")))?;
            let rows = stmt
                .query_map(params![user_id], |r| {
                    Ok(WorkspaceRow {
                        id: r.get(0)?,
                        name: r.get(1)?,
                        description: r.get(2)?,
                        owner_id: r.get(3)?,
                        is_personal: r.get::<_, i64>(4)? != 0,
                        member_role: r.get(5)?,
                        created_at: r.get(6)?,
                        updated_at: r.get(7)?,
                    })
                })
                .map_err(|e| AppError::Internal(format!("读取工作区失败: {e}")))?;
            Ok(rows.filter_map(Result::ok).collect())
        }
    }

    pub fn get_workspace(&self, workspace_id: &str) -> AppResult<Option<WorkspaceRow>> {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT id, name, description, owner_id, is_personal, created_at, updated_at
             FROM workspaces WHERE id = ?1",
            params![workspace_id],
            |r| {
                Ok(WorkspaceRow {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    description: r.get(2)?,
                    owner_id: r.get(3)?,
                    is_personal: r.get::<_, i64>(4)? != 0,
                    member_role: None,
                    created_at: r.get(5)?,
                    updated_at: r.get(6)?,
                })
            },
        )
        .optional()
        .map_err(|e| AppError::Internal(format!("查询工作区失败: {e}")))
    }

    pub fn get_workspace_member_role(
        &self,
        workspace_id: &str,
        user_id: &str,
    ) -> AppResult<Option<String>> {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT role FROM workspace_members WHERE workspace_id = ?1 AND user_id = ?2",
            params![workspace_id, user_id],
            |r| r.get(0),
        )
        .optional()
        .map_err(|e| AppError::Internal(format!("查询工作区权限失败: {e}")))
    }

    pub fn user_can_access_workspace(
        &self,
        workspace_id: &str,
        user_id: &str,
        is_admin: bool,
    ) -> AppResult<bool> {
        if is_admin {
            return Ok(self.get_workspace(workspace_id)?.is_some());
        }
        Ok(self.get_workspace_member_role(workspace_id, user_id)?.is_some())
    }

    /// Return `true` when `user_id` is allowed to manage workspace settings and members
    /// (global active admin, workspace owner, or workspace member with `owner` role).
    pub fn is_workspace_owner_or_admin(&self, user_id: &str, ws_id: &str) -> AppResult<bool> {
        let Some(ws) = self.get_workspace(ws_id)? else {
            return Ok(false);
        };
        if user_id == "local-admin" || ws.owner_id == user_id {
            return Ok(true);
        }
        if let Some(user) = self.get_user_by_id(user_id)? {
            if user.role == "admin" && user.status == "active" {
                return Ok(true);
            }
        }
        Ok(self.get_workspace_member_role(ws_id, user_id)?.as_deref() == Some("owner"))
    }

    pub fn update_workspace(
        &self,
        workspace_id: &str,
        name: Option<&str>,
        description: Option<&str>,
    ) -> AppResult<WorkspaceRow> {
        let existing = self
            .get_workspace(workspace_id)?
            .ok_or_else(|| AppError::NotFound("工作区不存在".to_string()))?;
        let next_name = name.unwrap_or(&existing.name);
        let next_desc = description.unwrap_or(&existing.description);
        let now = now_ms();
        let conn = self.conn.lock();
        conn.execute(
            "UPDATE workspaces SET name = ?1, description = ?2, updated_at = ?3 WHERE id = ?4",
            params![next_name, next_desc, now, workspace_id],
        )
        .map_err(|e| AppError::Internal(format!("更新工作区失败: {e}")))?;
        Ok(WorkspaceRow {
            name: next_name.to_string(),
            description: next_desc.to_string(),
            updated_at: now,
            ..existing
        })
    }

    pub fn delete_workspace(&self, workspace_id: &str) -> AppResult<bool> {
        let conn = self.conn.lock();
        let n = conn
            .execute(
                "DELETE FROM workspaces WHERE id = ?1 AND is_personal = 0",
                params![workspace_id],
            )
            .map_err(|e| AppError::Internal(format!("删除工作区失败: {e}")))?;
        Ok(n > 0)
    }

    pub fn list_workspace_members(&self, workspace_id: &str) -> AppResult<Vec<WorkspaceMemberRow>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT m.workspace_id, m.user_id, u.username, u.display_name, m.role, m.created_at
                 FROM workspace_members m
                 INNER JOIN users u ON u.id = m.user_id
                 WHERE m.workspace_id = ?1
                 ORDER BY m.created_at ASC",
            )
            .map_err(|e| AppError::Internal(format!("查询工作区成员失败: {e}")))?;
        let rows = stmt
            .query_map(params![workspace_id], |r| {
                Ok(WorkspaceMemberRow {
                    workspace_id: r.get(0)?,
                    user_id: r.get(1)?,
                    username: r.get(2)?,
                    display_name: r.get(3)?,
                    role: r.get(4)?,
                    created_at: r.get(5)?,
                })
            })
            .map_err(|e| AppError::Internal(format!("读取工作区成员失败: {e}")))?;
        Ok(rows.filter_map(Result::ok).collect())
    }

    pub fn upsert_workspace_member(
        &self,
        workspace_id: &str,
        user_id: &str,
        role: &str,
    ) -> AppResult<()> {
        if !matches!(role, "owner" | "editor" | "viewer") {
            return Err(AppError::BadRequest("成员角色须为 owner/editor/viewer".to_string()));
        }
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO workspace_members (workspace_id, user_id, role, created_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(workspace_id, user_id) DO UPDATE SET role = excluded.role",
            params![workspace_id, user_id, role, now_ms()],
        )
        .map_err(|e| AppError::Internal(format!("添加工作区成员失败: {e}")))?;
        Ok(())
    }

    pub fn remove_workspace_member(&self, workspace_id: &str, user_id: &str) -> AppResult<bool> {
        let conn = self.conn.lock();
        let n = conn
            .execute(
                "DELETE FROM workspace_members WHERE workspace_id = ?1 AND user_id = ?2",
                params![workspace_id, user_id],
            )
            .map_err(|e| AppError::Internal(format!("移除工作区成员失败: {e}")))?;
        Ok(n > 0)
    }

    // --- Conversations & Messages ---

    #[allow(clippy::too_many_arguments)]
    pub fn create_conversation(
        &self,
        workspace_id: &str,
        user_id: &str,
        title: &str,
        profile_id: &str,
        model_name: &str,
        system_prompt: &str,
        sampling: &Value,
    ) -> AppResult<ConversationRow> {
        let id = Uuid::new_v4().to_string();
        let now = now_ms();
        let sampling_json = serde_json::to_string(sampling).unwrap_or_else(|_| "{}".to_string());
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO conversations (id, workspace_id, user_id, title, profile_id, model_name, system_prompt, sampling_json, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?9)",
            params![id, workspace_id, user_id, title, profile_id, model_name, system_prompt, sampling_json, now],
        )
        .map_err(|e| AppError::Internal(format!("创建对话失败: {e}")))?;
        Ok(ConversationRow {
            id,
            workspace_id: workspace_id.to_string(),
            user_id: user_id.to_string(),
            title: title.to_string(),
            profile_id: profile_id.to_string(),
            model_name: model_name.to_string(),
            system_prompt: system_prompt.to_string(),
            sampling: sampling.clone(),
            created_at: now,
            updated_at: now,
        })
    }

    fn map_conversation(r: &rusqlite::Row<'_>) -> rusqlite::Result<ConversationRow> {
        let sampling_raw: String = r.get(7)?;
        Ok(ConversationRow {
            id: r.get(0)?,
            workspace_id: r.get(1)?,
            user_id: r.get(2)?,
            title: r.get(3)?,
            profile_id: r.get(4)?,
            model_name: r.get(5)?,
            system_prompt: r.get(6)?,
            sampling: serde_json::from_str(&sampling_raw).unwrap_or_else(|_| json!({})),
            created_at: r.get(8)?,
            updated_at: r.get(9)?,
        })
    }

    pub fn list_conversations(
        &self,
        workspace_id: &str,
    ) -> AppResult<Vec<ConversationRow>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT id, workspace_id, user_id, title, profile_id, model_name, system_prompt, sampling_json, created_at, updated_at
                 FROM conversations WHERE workspace_id = ?1 ORDER BY updated_at DESC",
            )
            .map_err(|e| AppError::Internal(format!("查询对话列表失败: {e}")))?;
        let rows = stmt
            .query_map(params![workspace_id], Self::map_conversation)
            .map_err(|e| AppError::Internal(format!("读取对话列表失败: {e}")))?;
        Ok(rows.filter_map(Result::ok).collect())
    }

    pub fn get_conversation(&self, id: &str) -> AppResult<Option<ConversationRow>> {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT id, workspace_id, user_id, title, profile_id, model_name, system_prompt, sampling_json, created_at, updated_at
             FROM conversations WHERE id = ?1",
            params![id],
            Self::map_conversation,
        )
        .optional()
        .map_err(|e| AppError::Internal(format!("查询对话失败: {e}")))
    }

    pub fn update_conversation(
        &self,
        id: &str,
        title: Option<&str>,
        system_prompt: Option<&str>,
        sampling: Option<&Value>,
    ) -> AppResult<ConversationRow> {
        let existing = self
            .get_conversation(id)?
            .ok_or_else(|| AppError::NotFound("对话不存在".to_string()))?;
        let next_title = title.unwrap_or(&existing.title);
        let next_sys = system_prompt.unwrap_or(&existing.system_prompt);
        let next_sampling = sampling.cloned().unwrap_or(existing.sampling.clone());
        let sampling_json =
            serde_json::to_string(&next_sampling).unwrap_or_else(|_| "{}".to_string());
        let now = now_ms();
        let conn = self.conn.lock();
        conn.execute(
            "UPDATE conversations SET title = ?1, system_prompt = ?2, sampling_json = ?3, updated_at = ?4 WHERE id = ?5",
            params![next_title, next_sys, sampling_json, now, id],
        )
        .map_err(|e| AppError::Internal(format!("更新对话失败: {e}")))?;
        Ok(ConversationRow {
            title: next_title.to_string(),
            system_prompt: next_sys.to_string(),
            sampling: next_sampling,
            updated_at: now,
            ..existing
        })
    }

    pub fn delete_conversation(&self, id: &str) -> AppResult<bool> {
        let conn = self.conn.lock();
        let n = conn
            .execute("DELETE FROM conversations WHERE id = ?1", params![id])
            .map_err(|e| AppError::Internal(format!("删除对话失败: {e}")))?;
        Ok(n > 0)
    }

    pub fn append_message(
        &self,
        conversation_id: &str,
        role: &str,
        content: &Value,
        reasoning_content: Option<&str>,
        usage: Option<&Value>,
    ) -> AppResult<MessageRow> {
        self.append_message_with_status(
            conversation_id,
            role,
            content,
            reasoning_content,
            usage,
            None,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn append_message_with_status(
        &self,
        conversation_id: &str,
        role: &str,
        content: &Value,
        reasoning_content: Option<&str>,
        usage: Option<&Value>,
        finish_reason: Option<&str>,
        interrupted: bool,
    ) -> AppResult<MessageRow> {
        let id = Uuid::new_v4().to_string();
        let now = now_ms();
        let content_json = serde_json::to_string(content).unwrap_or_else(|_| "\"\"".to_string());
        let usage_json = usage.and_then(|u| serde_json::to_string(u).ok());
        let interrupted_int: i64 = if interrupted { 1 } else { 0 };
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO messages (id, conversation_id, role, content_json, reasoning_content, usage_json, finish_reason, interrupted, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                id,
                conversation_id,
                role,
                content_json,
                reasoning_content,
                usage_json,
                finish_reason,
                interrupted_int,
                now
            ],
        )
        .map_err(|e| AppError::Internal(format!("写入消息失败: {e}")))?;
        let _ = conn.execute(
            "UPDATE conversations SET updated_at = ?1 WHERE id = ?2",
            params![now, conversation_id],
        );
        Ok(MessageRow {
            id,
            conversation_id: conversation_id.to_string(),
            role: role.to_string(),
            content: content.clone(),
            reasoning_content: reasoning_content.map(str::to_string),
            usage: usage.cloned(),
            finish_reason: finish_reason.map(str::to_string),
            interrupted,
            created_at: now,
        })
    }

    pub fn list_messages(&self, conversation_id: &str) -> AppResult<Vec<MessageRow>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT id, conversation_id, role, content_json, reasoning_content, usage_json, finish_reason, interrupted, created_at
                 FROM messages WHERE conversation_id = ?1 ORDER BY created_at ASC",
            )
            .map_err(|e| AppError::Internal(format!("查询消息列表失败: {e}")))?;
        let rows = stmt
            .query_map(params![conversation_id], |r| {
                let c_raw: String = r.get(3)?;
                let u_raw: Option<String> = r.get(5)?;
                let interrupted_i: i64 = r.get::<_, Option<i64>>(7)?.unwrap_or(0);
                Ok(MessageRow {
                    id: r.get(0)?,
                    conversation_id: r.get(1)?,
                    role: r.get(2)?,
                    content: serde_json::from_str(&c_raw).unwrap_or(Value::String(c_raw)),
                    reasoning_content: r.get(4)?,
                    usage: u_raw.and_then(|s| serde_json::from_str(&s).ok()),
                    finish_reason: r.get(6)?,
                    interrupted: interrupted_i != 0,
                    created_at: r.get(8)?,
                })
            })
            .map_err(|e| AppError::Internal(format!("读取消息失败: {e}")))?;
        Ok(rows.filter_map(Result::ok).collect())
    }

    // --- Attachments ---

    pub fn insert_attachment(&self, att: &AttachmentRow) -> AppResult<()> {
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO attachments (id, user_id, workspace_id, conversation_id, kind, mime, filename, size_bytes, width, height, format, file_path, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                att.id,
                att.user_id,
                att.workspace_id,
                att.conversation_id,
                att.kind,
                att.mime,
                att.filename,
                att.size_bytes,
                att.width.map(i64::from),
                att.height.map(i64::from),
                att.format,
                att.file_path,
                att.created_at
            ],
        )
        .map_err(|e| AppError::Internal(format!("保存附件元数据失败: {e}")))?;
        Ok(())
    }

    pub fn get_attachment(&self, id: &str) -> AppResult<Option<AttachmentRow>> {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT id, user_id, workspace_id, conversation_id, kind, mime, filename, size_bytes, width, height, format, file_path, created_at
             FROM attachments WHERE id = ?1",
            params![id],
            |r| {
                Ok(AttachmentRow {
                    id: r.get(0)?,
                    user_id: r.get(1)?,
                    workspace_id: r.get(2)?,
                    conversation_id: r.get(3)?,
                    kind: r.get(4)?,
                    mime: r.get(5)?,
                    filename: r.get(6)?,
                    size_bytes: r.get(7)?,
                    width: r.get::<_, Option<i64>>(8)?.map(|n| n as u32),
                    height: r.get::<_, Option<i64>>(9)?.map(|n| n as u32),
                    format: r.get(10)?,
                    file_path: r.get(11)?,
                    created_at: r.get(12)?,
                })
            },
        )
        .optional()
        .map_err(|e| AppError::Internal(format!("查询附件失败: {e}")))
    }

    pub fn delete_attachment(&self, id: &str) -> AppResult<bool> {
        let conn = self.conn.lock();
        let n = conn
            .execute("DELETE FROM attachments WHERE id = ?1", params![id])
            .map_err(|e| AppError::Internal(format!("删除附件失败: {e}")))?;
        Ok(n > 0)
    }

    // --- Profiles ---

    pub fn upsert_profile(
        &self,
        profile: &ProfileRecord,
        raw_profile: Option<&Value>,
    ) -> AppResult<()> {
        validate_profile_id(&profile.id)?;
        let clean_rt = normalize_and_validate_rt_config(&profile.rt_config, None)?;
        let rt_json = serde_json::to_string(&clean_rt)
            .map_err(|e| AppError::Internal(format!("序列化配置失败: {e}")))?;
        let raw_json = raw_profile
            .and_then(|v| serde_json::to_string(v).ok())
            .unwrap_or_else(|| "{}".to_string());
        let now = now_ms();
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO profiles (id, name, is_builtin, is_personal, owner_id, model_family, format, rt_config_json, raw_profile_json, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?10)
             ON CONFLICT(id) DO UPDATE SET
               name = excluded.name,
               is_builtin = excluded.is_builtin,
               is_personal = excluded.is_personal,
               owner_id = excluded.owner_id,
               model_family = excluded.model_family,
               format = excluded.format,
               rt_config_json = excluded.rt_config_json,
               raw_profile_json = excluded.raw_profile_json,
               updated_at = excluded.updated_at",
            params![
                profile.id,
                profile.name,
                if profile.is_builtin { 1i64 } else { 0i64 },
                if profile.is_personal { 1i64 } else { 0i64 },
                profile.owner_id,
                profile.model_family,
                clean_rt.quant,
                rt_json,
                raw_json,
                now
            ],
        )
        .map_err(|e| AppError::Internal(format!("保存运行配置失败: {e}")))?;
        Ok(())
    }

    fn map_profile(r: &rusqlite::Row<'_>) -> rusqlite::Result<ProfileRecord> {
        let rt_raw: String = r.get(7)?;
        let mut rt_config: RtConfig = serde_json::from_str(&rt_raw).unwrap_or_default();
        // Self-heal legacy rows persisted with IEEE-754 f32->f64 widening artifacts (e.g. 0.8999999761581421).
        rt_config.gpu_memory_utilization = round_clean_f64(rt_config.gpu_memory_utilization, 4);
        rt_config.kv_cpu_offload_gb = round_clean_f64(rt_config.kv_cpu_offload_gb, 2);
        rt_config.video_fps = round_clean_f64(rt_config.video_fps, 2);
        rt_config.int8_sqnr_min_db = round_clean_f64(rt_config.int8_sqnr_min_db, 2);
        // Self-heal legacy pre-beta10 rows missing `precision_mode` (or Muse lock).
        if rt_config.arch == "muse_glimmer" {
            rt_config.precision_mode = "fp16_quality".to_string();
            rt_config.dense_quant = "fp16".to_string();
            rt_config.lm_head_quant = "fp16".to_string();
        } else if rt_config.precision_mode.trim().is_empty() {
            let d = match rt_config
                .dense_quant
                .trim()
                .to_ascii_lowercase()
                .replace('_', "-")
                .as_str()
            {
                "int8" | "int8-group128" => sm75_core::config::DenseQuantMode::Int8Group128,
                "w8a16" => sm75_core::config::DenseQuantMode::W8A16,
                _ => sm75_core::config::DenseQuantMode::Fp16,
            };
            let l = match rt_config
                .lm_head_quant
                .trim()
                .to_ascii_lowercase()
                .replace('_', "-")
                .as_str()
            {
                "w8a16" => sm75_core::config::LmHeadQuantMode::W8A16,
                "int8" | "int8-group128" => sm75_core::config::LmHeadQuantMode::Int8Group128,
                _ => sm75_core::config::LmHeadQuantMode::Fp16,
            };
            rt_config.precision_mode = sm75_core::tuning::infer_precision_mode(d, l)
                .as_str()
                .to_string();
        }
        Ok(ProfileRecord {
            id: r.get(0)?,
            name: r.get(1)?,
            is_builtin: r.get::<_, i64>(2)? != 0,
            is_personal: r.get::<_, i64>(3)? != 0,
            owner_id: r.get(4)?,
            model_family: r.get(5)?,
            format: r.get(6)?,
            engine_runtime: "sm75-rt".to_string(),
            rt_config,
            updated_at: r.get(8)?,
        })
    }

    fn get_profile_with_raw(&self, id: &str) -> AppResult<Option<(ProfileRecord, String)>> {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT id, name, is_builtin, is_personal, owner_id, model_family, format, rt_config_json, updated_at
             FROM profiles WHERE id = ?1",
            params![id],
            |r| {
                let raw: String = r.get(7)?;
                let rec = Self::map_profile(r)?;
                Ok((rec, raw))
            },
        )
        .optional()
        .map_err(|e| AppError::Internal(format!("查询运行配置失败: {e}")))
    }

    pub fn list_profiles(&self) -> AppResult<Vec<ProfileRecord>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT id, name, is_builtin, is_personal, owner_id, model_family, format, rt_config_json, updated_at
                 FROM profiles ORDER BY is_builtin DESC, updated_at DESC",
            )
            .map_err(|e| AppError::Internal(format!("查询运行配置失败: {e}")))?;
        let rows = stmt
            .query_map([], Self::map_profile)
            .map_err(|e| AppError::Internal(format!("读取运行配置失败: {e}")))?;
        let mut profiles: Vec<ProfileRecord> = rows.filter_map(Result::ok).collect();
        profiles.sort_by(|a, b| {
            let rank = |p: &ProfileRecord| {
                if p.is_builtin {
                    builtin_profile_order_index(&p.id).unwrap_or(usize::MAX - 1)
                } else {
                    usize::MAX
                }
            };
            rank(a)
                .cmp(&rank(b))
                .then_with(|| b.is_builtin.cmp(&a.is_builtin))
                .then_with(|| b.updated_at.cmp(&a.updated_at))
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(profiles)
    }

    pub fn get_profile(&self, id: &str) -> AppResult<Option<ProfileRecord>> {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT id, name, is_builtin, is_personal, owner_id, model_family, format, rt_config_json, updated_at
             FROM profiles WHERE id = ?1",
            params![id],
            Self::map_profile,
        )
        .optional()
        .map_err(|e| AppError::Internal(format!("查询运行配置失败: {e}")))
    }

    pub fn delete_profile(&self, id: &str) -> AppResult<bool> {
        let conn = self.conn.lock();
        let n = conn
            .execute("DELETE FROM profiles WHERE id = ?1", params![id])
            .map_err(|e| AppError::Internal(format!("删除运行配置失败: {e}")))?;
        Ok(n > 0)
    }

    /// Seed or refresh un-customized built-in scene profiles for the live host GPU topology.
    ///
    /// Preserves any personal profiles and any built-in profiles that an operator has manually
    /// edited, while ensuring fresh or previously unprobed hosts never stay stuck on a
    /// hardcoded `4 x 16 GiB` / `cuda_visible_devices: "0,1,2,3"` layout.
    pub fn seed_builtin_profiles_for_hardware(
        &self,
        gpu_count: usize,
        per_gpu_mib: Option<u64>,
    ) -> AppResult<()> {
        let _ = self.refresh_builtin_profiles_for_hardware(gpu_count, per_gpu_mib)?;
        Ok(())
    }

    /// Refresh un-customized built-in scene profiles for `(gpu_count, per_gpu_mib)` and return
    /// how many built-in profiles were inserted or updated.
    pub fn refresh_builtin_profiles_for_hardware(
        &self,
        gpu_count: usize,
        per_gpu_mib: Option<u64>,
    ) -> AppResult<usize> {
        let probed = gpu_count > 0;
        let eff_gpus: u32 = match gpu_count {
            0 => 4,
            1 => 1,
            2 | 3 => 2,
            4..=7 => 4,
            _ => 8,
        };
        let eff_mib = per_gpu_mib.or(Some(16_384));
        let tier = vram_tier_from_mib(eff_mib);

        let mut target_profiles = builtin_scene_profiles(eff_gpus, eff_mib);
        for prof in &mut target_profiles {
            // On 8-GPU hosts, multi-concurrency scenes default to DP=2 x TP=4 across all 8 GPUs
            // instead of underutilizing concurrency with TP=8 x DP=1.
            if eff_gpus >= 8 && prof.id.ends_with("-multi") {
                prof.rt_config.tp = 4;
                prof.rt_config.dp = 2;
                prof.rt_config.ep = if prof.rt_config.arch == "qwen4" { 4 } else { 1 };
                prof.rt_config.dcp = if prof.rt_config.arch == "qwen4" { 2 } else { 1 };
                prof.rt_config.max_images_per_prompt = recommended_max_images_per_prompt(
                    &prof.rt_config.arch,
                    4,
                    tier,
                    prof.rt_config.max_num_seqs,
                );
                let (max_videos, video_fps, video_max_frames) = recommended_video_config(
                    &prof.rt_config.arch,
                    4,
                    tier,
                    prof.rt_config.max_num_seqs,
                );
                prof.rt_config.max_videos_per_prompt = max_videos;
                prof.rt_config.video_fps = video_fps;
                prof.rt_config.video_max_frames = video_max_frames;
            }
            let world_size = (prof.rt_config.tp * prof.rt_config.dp).max(1);
            prof.rt_config.cuda_visible_devices = (0..world_size)
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(",");
        }

        let mut seed_hashes: BTreeMap<String, String> = self
            .get_kv("builtin_profiles_seed_hashes")?
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();

        // Fallback comparison baseline for databases upgraded from v0.2.2-beta1..beta4 before
        // hash tracking or clean-float rounding. Include clean (`0.9`) and legacy pre-rounded
        // (`f64::from(0.90_f32)`) variants for both `fp16/fp16` and `int8-group128/w8a16` so
        // unmodified built-ins upgrade cleanly while 100% preserving any user-edited profiles.
        let legacy_4x16: HashMap<String, Vec<String>> = if seed_hashes.is_empty() {
            builtin_scene_profiles(4, Some(16_384))
                .into_iter()
                .map(|p| {
                    let mut hashes = Vec::with_capacity(6);
                    let mut push_hash = |rt: &RtConfig| {
                        if let Ok(clean) = normalize_and_validate_rt_config(rt, None) {
                            for candidate in [&clean, &legacy_pre_rounded_rt_config(&clean)] {
                                let h = rt_config_fingerprint(candidate);
                                if !hashes.contains(&h) {
                                    hashes.push(h);
                                }
                            }
                        }
                    };
                    push_hash(&p.rt_config);

                    let mut fp16_rt = p.rt_config.clone();
                    fp16_rt.precision_mode = "fp16_quality".to_string();
                    fp16_rt.dense_quant = "fp16".to_string();
                    fp16_rt.lm_head_quant = "fp16".to_string();
                    push_hash(&fp16_rt);

                    let mut pre_upgrade_rt = p.rt_config.clone();
                    pre_upgrade_rt.precision_mode = "int8_speed".to_string();
                    pre_upgrade_rt.dense_quant = "int8-group128".to_string();
                    pre_upgrade_rt.lm_head_quant = "w8a16".to_string();
                    push_hash(&pre_upgrade_rt);

                    // Pre-beta10 (beta1..beta9) unmodified built-in profiles had no
                    // `precision_mode` / `prefill_ar_dtype` / `qsa_indexer_dtype` columns,
                    // keeping lossless fp16 AR/Indexer (canonical `custom` for `int8-group128/w8a16`).
                    let mut pre_beta10_rt = p.rt_config.clone();
                    pre_beta10_rt.precision_mode.clear();
                    pre_beta10_rt.dense_quant = "int8-group128".to_string();
                    pre_beta10_rt.lm_head_quant = "w8a16".to_string();
                    pre_beta10_rt.prefill_ar_dtype = "fp16".to_string();
                    pre_beta10_rt.qsa_indexer_dtype = "fp16".to_string();
                    push_hash(&pre_beta10_rt);

                    (p.id, hashes)
                })
                .collect()
        } else {
            HashMap::new()
        };

        let mut updated = 0usize;
        for prof in &target_profiles {
            let clean_next = normalize_and_validate_rt_config(&prof.rt_config, None)?;
            let next_hash = rt_config_fingerprint(&clean_next);

            match self.get_profile_with_raw(&prof.id)? {
                None => {
                    self.upsert_profile(prof, None)?;
                    seed_hashes.insert(prof.id.clone(), next_hash);
                    updated += 1;
                }
                Some((existing, raw_rt_json)) => {
                    if !existing.is_builtin || existing.is_personal {
                        continue;
                    }
                    let cur_hash = rt_config_fingerprint(&existing.rt_config);
                    let cur_legacy_hash =
                        rt_config_fingerprint(&legacy_pre_rounded_rt_config(&existing.rt_config));
                    let raw_hash = sha256_hex(raw_rt_json.as_bytes());
                    let unmodified = seed_hashes
                        .get(&prof.id)
                        .map(|h| h == &cur_hash || h == &cur_legacy_hash || h == &raw_hash)
                        .unwrap_or_else(|| {
                            legacy_4x16
                                .get(&prof.id)
                                .map(|hashes| {
                                    hashes
                                        .iter()
                                        .any(|h| h == &cur_hash || h == &cur_legacy_hash || h == &raw_hash)
                                })
                                .unwrap_or(false)
                        });
                    if unmodified && (cur_hash != next_hash || raw_hash != next_hash) {
                        self.upsert_profile(prof, None)?;
                        seed_hashes.insert(prof.id.clone(), next_hash);
                        updated += 1;
                    } else if unmodified {
                        seed_hashes.insert(prof.id.clone(), next_hash);
                    }
                }
            }
        }

        if let Ok(val) = serde_json::to_value(&seed_hashes) {
            let _ = self.set_kv("builtin_profiles_seed_hashes", &val);
        }
        let _ = self.set_kv(
            "builtin_profiles_hw_seed",
            &json!({
                "gpuCount": gpu_count,
                "effectiveGpuCount": eff_gpus,
                "perGpuMiB": eff_mib,
                "probed": probed,
                "updatedAt": now_ms(),
            }),
        );
        Ok(updated)
    }

    // --- SpeedTest History (native table + seamless legacy kv_settings merge) ---

    fn map_speedtest_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<SpeedtestRecord> {
        let cfg_raw: String = r.get(5)?;
        let res_raw: String = r.get(6)?;
        let stats_raw: String = r.get(7)?;
        Ok(SpeedtestRecord {
            id: r.get(0)?,
            timestamp: r.get(1)?,
            notes: r.get(2)?,
            model_name: r.get(3)?,
            profile_id: r.get(4)?,
            config: serde_json::from_str(&cfg_raw).unwrap_or_else(|_| json!({})),
            results: serde_json::from_str(&res_raw).unwrap_or_else(|_| json!([])),
            stats: serde_json::from_str(&stats_raw).unwrap_or_else(|_| json!({})),
            saved_at: r.get(8)?,
        })
    }

    fn insert_speedtest_record_row(&self, rec: &SpeedtestRecord) -> AppResult<()> {
        let cfg_json = serde_json::to_string(&rec.config).unwrap_or_else(|_| "{}".to_string());
        let res_json = serde_json::to_string(&rec.results).unwrap_or_else(|_| "[]".to_string());
        let stats_json = serde_json::to_string(&rec.stats).unwrap_or_else(|_| "{}".to_string());
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO speedtest_history (id, timestamp, notes, model_name, profile_id, config_json, results_json, stats_json, saved_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(id) DO UPDATE SET
               timestamp = excluded.timestamp,
               notes = excluded.notes,
               model_name = excluded.model_name,
               profile_id = excluded.profile_id,
               config_json = excluded.config_json,
               results_json = excluded.results_json,
               stats_json = excluded.stats_json,
               saved_at = excluded.saved_at",
            params![
                rec.id,
                rec.timestamp,
                rec.notes,
                rec.model_name,
                rec.profile_id,
                cfg_json,
                res_json,
                stats_json,
                rec.saved_at
            ],
        )
        .map_err(|e| AppError::Internal(format!("保存测速历史失败: {e}")))?;
        Ok(())
    }

    fn prune_speedtest_history(&self) -> AppResult<()> {
        let conn = self.conn.lock();
        conn.execute(
            "DELETE FROM speedtest_history WHERE id NOT IN (
                 SELECT id FROM speedtest_history ORDER BY saved_at DESC, id DESC LIMIT ?1
             )",
            params![MAX_SPEEDTEST_HISTORY as i64],
        )
        .map_err(|e| AppError::Internal(format!("清理测速历史失败: {e}")))?;
        Ok(())
    }

    /// List SpeedTest history (up to `limit`, max 200), seamlessly merging any migrated
    /// `legacy:speedtest-history:*` rows stored in `kv_settings`.
    pub fn list_speedtest_history(&self, limit: usize) -> AppResult<Vec<SpeedtestRecord>> {
        let cap = if limit == 0 {
            MAX_SPEEDTEST_HISTORY
        } else {
            limit.min(MAX_SPEEDTEST_HISTORY)
        };
        let mut by_id: HashMap<String, SpeedtestRecord> = HashMap::new();

        {
            let conn = self.conn.lock();
            let mut stmt = conn
                .prepare(
                    "SELECT id, timestamp, notes, model_name, profile_id, config_json, results_json, stats_json, saved_at
                     FROM speedtest_history ORDER BY saved_at DESC",
                )
                .map_err(|e| AppError::Internal(format!("查询测速历史失败: {e}")))?;
            let rows = stmt
                .query_map([], Self::map_speedtest_row)
                .map_err(|e| AppError::Internal(format!("读取测速历史失败: {e}")))?;
            for rec in rows.flatten() {
                by_id.insert(rec.id.clone(), rec);
            }
        }

        // Seamlessly merge any migrated `legacy:speedtest-history:*` entries from `kv_settings`.
        if let Ok(legacy_rows) = self.list_kv_prefix(LEGACY_SPEEDTEST_PREFIX) {
            for (key, val) in legacy_rows {
                let fallback_id = key.strip_prefix(LEGACY_SPEEDTEST_PREFIX).unwrap_or("");
                if let Ok(rec) = normalize_speedtest_record(&val, Some(fallback_id)) {
                    by_id.entry(rec.id.clone()).or_insert(rec);
                }
            }
        }

        let mut list: Vec<SpeedtestRecord> = by_id.into_values().collect();
        list.sort_by(|a, b| {
            b.saved_at
                .cmp(&a.saved_at)
                .then_with(|| {
                    let na = a.id.parse::<i64>().unwrap_or(0);
                    let nb = b.id.parse::<i64>().unwrap_or(0);
                    nb.cmp(&na)
                })
                .then_with(|| b.id.cmp(&a.id))
        });
        list.truncate(cap);
        Ok(list)
    }

    pub fn get_speedtest_record(&self, id: &str) -> AppResult<Option<SpeedtestRecord>> {
        let clean = id.trim();
        if clean.is_empty() {
            return Ok(None);
        }
        {
            let conn = self.conn.lock();
            let found = conn
                .query_row(
                    "SELECT id, timestamp, notes, model_name, profile_id, config_json, results_json, stats_json, saved_at
                     FROM speedtest_history WHERE id = ?1",
                    params![clean],
                    Self::map_speedtest_row,
                )
                .optional()
                .map_err(|e| AppError::Internal(format!("查询测速记录失败: {e}")))?;
            if found.is_some() {
                return Ok(found);
            }
        }
        if let Some(val) = self.get_kv(&format!("{LEGACY_SPEEDTEST_PREFIX}{clean}"))? {
            if let Ok(rec) = normalize_speedtest_record(&val, Some(clean)) {
                return Ok(Some(rec));
            }
        }
        Ok(None)
    }

    pub fn save_speedtest_record(&self, raw: &Value) -> AppResult<SpeedtestRecord> {
        let rec = normalize_speedtest_record(raw, None)?;
        self.insert_speedtest_record_row(&rec)?;
        self.prune_speedtest_history()?;
        Ok(rec)
    }

    pub fn update_speedtest_note(&self, id: &str, note: &str) -> AppResult<SpeedtestRecord> {
        let clean_id = id.trim();
        if clean_id.is_empty() {
            return Err(AppError::BadRequest("测速记录 ID 不能为空".to_string()));
        }
        let mut rec = self
            .get_speedtest_record(clean_id)?
            .ok_or_else(|| AppError::NotFound("测速记录不存在".to_string()))?;
        let trimmed_note: String = note.chars().take(2000).collect();
        rec.notes = trimmed_note.clone();
        if let Some(obj) = rec.config.as_object_mut() {
            obj.insert("notes".to_string(), json!(trimmed_note));
        }
        self.insert_speedtest_record_row(&rec)?;
        // Remove any shadowed legacy key so subsequent reads see the updated row cleanly.
        let _ = self.delete_kv(&format!("{LEGACY_SPEEDTEST_PREFIX}{clean_id}"));
        Ok(rec)
    }

    pub fn delete_speedtest_record(&self, id: &str) -> AppResult<bool> {
        let clean_id = id.trim();
        if clean_id.is_empty() {
            return Ok(false);
        }
        let removed_native = {
            let conn = self.conn.lock();
            conn.execute(
                "DELETE FROM speedtest_history WHERE id = ?1",
                params![clean_id],
            )
            .map_err(|e| AppError::Internal(format!("删除测速记录失败: {e}")))?
                > 0
        };
        let removed_legacy = self
            .delete_kv(&format!("{LEGACY_SPEEDTEST_PREFIX}{clean_id}"))
            .unwrap_or(false);
        Ok(removed_native || removed_legacy)
    }

    /// Delete specific SpeedTest record IDs, or clear all records when `ids` is `None`.
    pub fn delete_speedtest_records(&self, ids: Option<&[String]>) -> AppResult<usize> {
        match ids {
            None => {
                let conn = self.conn.lock();
                let n1 = conn
                    .execute("DELETE FROM speedtest_history", [])
                    .map_err(|e| AppError::Internal(format!("清空测速历史失败: {e}")))?;
                let pattern = format!("{LEGACY_SPEEDTEST_PREFIX}%");
                let n2 = conn
                    .execute("DELETE FROM kv_settings WHERE key LIKE ?1", params![pattern])
                    .map_err(|e| AppError::Internal(format!("清空旧版测速历史失败: {e}")))?;
                Ok(n1 + n2)
            }
            Some(list) => {
                let mut count = 0usize;
                for id in list {
                    if self.delete_speedtest_record(id)? {
                        count += 1;
                    }
                }
                Ok(count)
            }
        }
    }

    /// Import SpeedTest records skipping already-existing IDs; returns `(added_count, merged_list)`.
    pub fn import_speedtest_records(
        &self,
        items: &[Value],
    ) -> AppResult<(usize, Vec<SpeedtestRecord>)> {
        let existing: HashMap<String, ()> = self
            .list_speedtest_history(MAX_SPEEDTEST_HISTORY)?
            .into_iter()
            .map(|r| (r.id, ()))
            .collect();
        let mut added = 0usize;
        let mut seen = existing;
        for item in items {
            let Ok(rec) = normalize_speedtest_record(item, None) else {
                continue;
            };
            if seen.contains_key(&rec.id) {
                continue;
            }
            self.insert_speedtest_record_row(&rec)?;
            seen.insert(rec.id, ());
            added += 1;
        }
        self.prune_speedtest_history()?;
        let all = self.list_speedtest_history(MAX_SPEEDTEST_HISTORY)?;
        Ok((added, all))
    }

    pub fn export_speedtest_records(&self) -> AppResult<Vec<SpeedtestRecord>> {
        self.list_speedtest_history(MAX_SPEEDTEST_HISTORY)
    }

    // --- BenchLocal Report Metadata Helpers (kv_settings compatible) ---

    pub fn list_benchlocal_meta(&self) -> AppResult<Vec<(String, Value)>> {
        self.list_kv_prefix("benchlocal:meta:")
    }

    pub fn upsert_benchlocal_meta(&self, id: &str, meta: &Value) -> AppResult<()> {
        let clean = id.trim();
        if clean.is_empty() {
            return Err(AppError::BadRequest("BenchLocal 报告 ID 不能为空".to_string()));
        }
        self.set_kv(&format!("benchlocal:meta:{clean}"), meta)
    }

    pub fn delete_benchlocal_meta(&self, id: &str) -> AppResult<bool> {
        self.delete_kv(&format!("benchlocal:meta:{}", id.trim()))
    }

    // --- BenchLocal Durable SQLite Persistence (runs / suites / cases) ---

    fn map_benchlocal_run_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<BenchLocalRunRecord> {
        let parse_val = |raw: Option<String>, fallback: Value| -> Value {
            raw.and_then(|s| serde_json::from_str::<Value>(&s).ok())
                .unwrap_or(fallback)
        };
        Ok(BenchLocalRunRecord {
            id: r.get(0)?,
            name: r.get::<_, Option<String>>(1)?.unwrap_or_default(),
            state: r.get::<_, Option<String>>(2)?.unwrap_or_default(),
            source: r.get::<_, Option<String>>(3)?.unwrap_or_default(),
            protocol: r.get::<_, Option<String>>(4)?.unwrap_or_default(),
            fixture_id: r.get::<_, Option<String>>(5)?.unwrap_or_default(),
            replay_of: r.get(6)?,
            model_json: parse_val(r.get(7)?, json!({})),
            snapshot_json: parse_val(r.get(8)?, json!({})),
            options_json: parse_val(r.get(9)?, json!({})),
            selection_json: parse_val(r.get(10)?, json!([])),
            scenario_selection_json: parse_val(r.get(11)?, json!({})),
            done: r.get::<_, Option<i64>>(12)?.unwrap_or(0),
            total: r.get::<_, Option<i64>>(13)?.unwrap_or(0),
            overall_score: r.get(14)?,
            error: r.get(15)?,
            created_at: r.get::<_, Option<i64>>(16)?.unwrap_or(0),
            updated_at: r.get::<_, Option<i64>>(17)?.unwrap_or(0),
            completed_at: r.get(18)?,
        })
    }

    fn map_benchlocal_suite_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<BenchLocalSuiteRecord> {
        let summary_raw: Option<String> = r.get(6)?;
        Ok(BenchLocalSuiteRecord {
            run_id: r.get(0)?,
            pack_id: r.get(1)?,
            state: r.get::<_, Option<String>>(2)?.unwrap_or_default(),
            score: r.get(3)?,
            done: r.get::<_, Option<i64>>(4)?.unwrap_or(0),
            total: r.get::<_, Option<i64>>(5)?.unwrap_or(0),
            summary_json: summary_raw
                .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                .unwrap_or_else(|| json!({})),
            protocol_fingerprint: r.get::<_, Option<String>>(7)?.unwrap_or_default(),
            updated_at: r.get::<_, Option<i64>>(8)?.unwrap_or(0),
        })
    }

    fn map_benchlocal_case_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<BenchLocalCaseRecord> {
        Ok(BenchLocalCaseRecord {
            run_id: r.get(0)?,
            pack_id: r.get(1)?,
            scenario_id: r.get(2)?,
            status: r.get::<_, Option<String>>(3)?.unwrap_or_default(),
            score: r.get(4)?,
            scoring_score: r.get(5)?,
            duration_ms: r.get(6)?,
            ttft_ms: r.get(7)?,
            prompt_tokens: r.get(8)?,
            completion_tokens: r.get(9)?,
            attempts: r.get::<_, Option<i64>>(10)?.unwrap_or(0),
            error_kind: r.get(11)?,
            summary: r.get(12)?,
            note: r.get(13)?,
            completed_at: r.get(14)?,
        })
    }

    pub fn upsert_benchlocal_run(&self, run: &BenchLocalRunRecord) -> AppResult<()> {
        let id = run.id.trim();
        if id.is_empty() {
            return Err(AppError::BadRequest("BenchLocal 任务 ID 不能为空".to_string()));
        }
        let model_json = serde_json::to_string(&run.model_json).unwrap_or_else(|_| "{}".to_string());
        let snapshot_json =
            serde_json::to_string(&run.snapshot_json).unwrap_or_else(|_| "{}".to_string());
        let options_json =
            serde_json::to_string(&run.options_json).unwrap_or_else(|_| "{}".to_string());
        let selection_json =
            serde_json::to_string(&run.selection_json).unwrap_or_else(|_| "[]".to_string());
        let scenario_selection_json = serde_json::to_string(&run.scenario_selection_json)
            .unwrap_or_else(|_| "{}".to_string());
        let updated_at = if run.updated_at > 0 {
            run.updated_at
        } else {
            now_ms()
        };
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO benchlocal_runs (
                 id, name, state, source, protocol, fixture_id, replay_of,
                 model_json, snapshot_json, options_json, selection_json, scenario_selection_json,
                 done, total, overall_score, error, created_at, updated_at, completed_at
             ) VALUES (
                 ?1, ?2, ?3, ?4, ?5, ?6, ?7,
                 ?8, ?9, ?10, ?11, ?12,
                 ?13, ?14, ?15, ?16, ?17, ?18, ?19
             )
             ON CONFLICT(id) DO UPDATE SET
                 name = excluded.name,
                 state = excluded.state,
                 source = excluded.source,
                 protocol = excluded.protocol,
                 fixture_id = excluded.fixture_id,
                 replay_of = excluded.replay_of,
                 model_json = excluded.model_json,
                 snapshot_json = excluded.snapshot_json,
                 options_json = excluded.options_json,
                 selection_json = excluded.selection_json,
                 scenario_selection_json = excluded.scenario_selection_json,
                 done = excluded.done,
                 total = excluded.total,
                 overall_score = excluded.overall_score,
                 error = excluded.error,
                 created_at = excluded.created_at,
                 updated_at = excluded.updated_at,
                 completed_at = excluded.completed_at",
            params![
                id,
                run.name,
                run.state,
                run.source,
                run.protocol,
                run.fixture_id,
                run.replay_of,
                model_json,
                snapshot_json,
                options_json,
                selection_json,
                scenario_selection_json,
                run.done,
                run.total,
                run.overall_score,
                run.error,
                run.created_at,
                updated_at,
                run.completed_at,
            ],
        )
        .map_err(|e| AppError::Internal(format!("保存 BenchLocal 任务记录失败: {e}")))?;
        Ok(())
    }

    pub fn upsert_benchlocal_suite(&self, suite: &BenchLocalSuiteRecord) -> AppResult<()> {
        let run_id = suite.run_id.trim();
        let pack_id = suite.pack_id.trim();
        if run_id.is_empty() || pack_id.is_empty() {
            return Err(AppError::BadRequest(
                "BenchLocal 题包记录的 run_id 与 pack_id 不能为空".to_string(),
            ));
        }
        let summary_json =
            serde_json::to_string(&suite.summary_json).unwrap_or_else(|_| "{}".to_string());
        let updated_at = if suite.updated_at > 0 {
            suite.updated_at
        } else {
            now_ms()
        };
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO benchlocal_suites (
                 run_id, pack_id, state, score, done, total, summary_json, protocol_fingerprint, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(run_id, pack_id) DO UPDATE SET
                 state = excluded.state,
                 score = excluded.score,
                 done = excluded.done,
                 total = excluded.total,
                 summary_json = excluded.summary_json,
                 protocol_fingerprint = excluded.protocol_fingerprint,
                 updated_at = excluded.updated_at",
            params![
                run_id,
                pack_id,
                suite.state,
                suite.score,
                suite.done,
                suite.total,
                summary_json,
                suite.protocol_fingerprint,
                updated_at,
            ],
        )
        .map_err(|e| AppError::Internal(format!("保存 BenchLocal 题包进度失败: {e}")))?;
        Ok(())
    }

    pub fn upsert_benchlocal_case(&self, case: &BenchLocalCaseRecord) -> AppResult<()> {
        let run_id = case.run_id.trim();
        let pack_id = case.pack_id.trim();
        let scenario_id = case.scenario_id.trim();
        if run_id.is_empty() || pack_id.is_empty() || scenario_id.is_empty() {
            return Err(AppError::BadRequest(
                "BenchLocal 用例记录的 run_id、pack_id 与 scenario_id 不能为空".to_string(),
            ));
        }
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO benchlocal_cases (
                 run_id, pack_id, scenario_id, status, score, scoring_score,
                 duration_ms, ttft_ms, prompt_tokens, completion_tokens,
                 attempts, error_kind, summary, note, completed_at
             ) VALUES (
                 ?1, ?2, ?3, ?4, ?5, ?6,
                 ?7, ?8, ?9, ?10,
                 ?11, ?12, ?13, ?14, ?15
             )
             ON CONFLICT(run_id, pack_id, scenario_id) DO UPDATE SET
                 status = excluded.status,
                 score = excluded.score,
                 scoring_score = excluded.scoring_score,
                 duration_ms = excluded.duration_ms,
                 ttft_ms = excluded.ttft_ms,
                 prompt_tokens = excluded.prompt_tokens,
                 completion_tokens = excluded.completion_tokens,
                 attempts = excluded.attempts,
                 error_kind = excluded.error_kind,
                 summary = excluded.summary,
                 note = excluded.note,
                 completed_at = excluded.completed_at",
            params![
                run_id,
                pack_id,
                scenario_id,
                case.status,
                case.score,
                case.scoring_score,
                case.duration_ms,
                case.ttft_ms,
                case.prompt_tokens,
                case.completion_tokens,
                case.attempts,
                case.error_kind,
                case.summary,
                case.note,
                case.completed_at,
            ],
        )
        .map_err(|e| AppError::Internal(format!("保存 BenchLocal 用例结果失败: {e}")))?;
        Ok(())
    }

    pub fn list_benchlocal_runs(&self, limit: usize) -> AppResult<Vec<BenchLocalRunRecord>> {
        let cap = if limit == 0 { 200 } else { limit.min(500) } as i64;
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT id, name, state, source, protocol, fixture_id, replay_of,
                        model_json, snapshot_json, options_json, selection_json, scenario_selection_json,
                        done, total, overall_score, error, created_at, updated_at, completed_at
                 FROM benchlocal_runs
                 ORDER BY created_at DESC, id DESC
                 LIMIT ?1",
            )
            .map_err(|e| AppError::Internal(format!("查询 BenchLocal 任务列表失败: {e}")))?;
        let rows = stmt
            .query_map(params![cap], Self::map_benchlocal_run_row)
            .map_err(|e| AppError::Internal(format!("读取 BenchLocal 任务列表失败: {e}")))?;
        Ok(rows.filter_map(Result::ok).collect())
    }

    pub fn get_benchlocal_run(&self, id: &str) -> AppResult<Option<BenchLocalRunRecord>> {
        let clean = id.trim();
        if clean.is_empty() {
            return Ok(None);
        }
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT id, name, state, source, protocol, fixture_id, replay_of,
                    model_json, snapshot_json, options_json, selection_json, scenario_selection_json,
                    done, total, overall_score, error, created_at, updated_at, completed_at
             FROM benchlocal_runs WHERE id = ?1",
            params![clean],
            Self::map_benchlocal_run_row,
        )
        .optional()
        .map_err(|e| AppError::Internal(format!("查询 BenchLocal 任务详情失败: {e}")))
    }

    pub fn get_benchlocal_suites(&self, run_id: &str) -> AppResult<Vec<BenchLocalSuiteRecord>> {
        let clean = run_id.trim();
        if clean.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT run_id, pack_id, state, score, done, total, summary_json, protocol_fingerprint, updated_at
                 FROM benchlocal_suites
                 WHERE run_id = ?1
                 ORDER BY pack_id ASC",
            )
            .map_err(|e| AppError::Internal(format!("查询 BenchLocal 题包进度失败: {e}")))?;
        let rows = stmt
            .query_map(params![clean], Self::map_benchlocal_suite_row)
            .map_err(|e| AppError::Internal(format!("读取 BenchLocal 题包进度失败: {e}")))?;
        Ok(rows.filter_map(Result::ok).collect())
    }

    pub fn get_benchlocal_cases(
        &self,
        run_id: &str,
        pack_id: Option<&str>,
    ) -> AppResult<Vec<BenchLocalCaseRecord>> {
        let clean_run = run_id.trim();
        if clean_run.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock();
        if let Some(pid) = pack_id.map(str::trim).filter(|s| !s.is_empty()) {
            let mut stmt = conn
                .prepare(
                    "SELECT run_id, pack_id, scenario_id, status, score, scoring_score,
                            duration_ms, ttft_ms, prompt_tokens, completion_tokens,
                            attempts, error_kind, summary, note, completed_at
                     FROM benchlocal_cases
                     WHERE run_id = ?1 AND pack_id = ?2
                     ORDER BY scenario_id ASC",
                )
                .map_err(|e| AppError::Internal(format!("查询 BenchLocal 用例结果失败: {e}")))?;
            let rows = stmt
                .query_map(params![clean_run, pid], Self::map_benchlocal_case_row)
                .map_err(|e| AppError::Internal(format!("读取 BenchLocal 用例结果失败: {e}")))?;
            Ok(rows.filter_map(Result::ok).collect())
        } else {
            let mut stmt = conn
                .prepare(
                    "SELECT run_id, pack_id, scenario_id, status, score, scoring_score,
                            duration_ms, ttft_ms, prompt_tokens, completion_tokens,
                            attempts, error_kind, summary, note, completed_at
                     FROM benchlocal_cases
                     WHERE run_id = ?1
                     ORDER BY pack_id ASC, scenario_id ASC",
                )
                .map_err(|e| AppError::Internal(format!("查询 BenchLocal 用例结果失败: {e}")))?;
            let rows = stmt
                .query_map(params![clean_run], Self::map_benchlocal_case_row)
                .map_err(|e| AppError::Internal(format!("读取 BenchLocal 用例结果失败: {e}")))?;
            Ok(rows.filter_map(Result::ok).collect())
        }
    }

    pub fn get_benchlocal_completed_case_ids(
        &self,
        run_id: &str,
        pack_id: &str,
    ) -> AppResult<Vec<String>> {
        let clean_run = run_id.trim();
        let clean_pack = pack_id.trim();
        if clean_run.is_empty() || clean_pack.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT scenario_id
                 FROM benchlocal_cases
                 WHERE run_id = ?1
                   AND pack_id = ?2
                   AND status IN ('pass', 'partial', 'fail')
                 ORDER BY scenario_id ASC",
            )
            .map_err(|e| AppError::Internal(format!("查询 BenchLocal 已完成用例失败: {e}")))?;
        let rows = stmt
            .query_map(params![clean_run, clean_pack], |r| r.get::<_, String>(0))
            .map_err(|e| AppError::Internal(format!("读取 BenchLocal 已完成用例失败: {e}")))?;
        Ok(rows.filter_map(Result::ok).collect())
    }

    pub fn transition_incomplete_benchlocal_suites(
        &self,
        run_id: &str,
        to_state: &str,
        now_ms: i64,
    ) -> AppResult<usize> {
        let clean_run = run_id.trim();
        let clean_state = to_state.trim();
        if clean_run.is_empty() || clean_state.is_empty() {
            return Ok(0);
        }
        let conn = self.conn.lock();
        let n = conn
            .execute(
                "UPDATE benchlocal_suites
                 SET state = ?2, updated_at = ?3
                 WHERE run_id = ?1 AND state IN ('running', 'pending')",
                params![clean_run, clean_state, now_ms],
            )
            .map_err(|e| AppError::Internal(format!("更新未完成 BenchLocal 题包状态失败: {e}")))?;
        Ok(n)
    }

    pub fn delete_benchlocal_run(&self, id: &str) -> AppResult<bool> {
        let clean = id.trim();
        if clean.is_empty() {
            return Ok(false);
        }
        let conn = self.conn.lock();
        let _ = conn.execute(
            "DELETE FROM benchlocal_cases WHERE run_id = ?1",
            params![clean],
        );
        let _ = conn.execute(
            "DELETE FROM benchlocal_suites WHERE run_id = ?1",
            params![clean],
        );
        let n = conn
            .execute("DELETE FROM benchlocal_runs WHERE id = ?1", params![clean])
            .map_err(|e| AppError::Internal(format!("删除 BenchLocal 任务记录失败: {e}")))?;
        Ok(n > 0)
    }

    // --- Audit Logs ---

    pub fn write_audit(
        &self,
        user_id: Option<&str>,
        username: &str,
        action: &str,
        target: &str,
        detail: &Value,
        peer_ip: &str,
    ) {
        let detail_json = serde_json::to_string(detail).unwrap_or_else(|_| "{}".to_string());
        let conn = self.conn.lock();
        let _ = conn.execute(
            "INSERT INTO audit_logs (user_id, username, action, target, detail_json, peer_ip, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![user_id, username, action, target, detail_json, peer_ip, now_ms()],
        );
    }

    pub fn list_audit_logs(&self, limit: usize) -> AppResult<Vec<AuditLogRow>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT id, user_id, username, action, target, detail_json, peer_ip, created_at
                 FROM audit_logs ORDER BY id DESC LIMIT ?1",
            )
            .map_err(|e| AppError::Internal(format!("查询审计日志失败: {e}")))?;
        let rows = stmt
            .query_map(params![limit.min(500) as i64], |r| {
                let d_raw: String = r.get(5)?;
                Ok(AuditLogRow {
                    id: r.get(0)?,
                    user_id: r.get(1)?,
                    username: r.get(2)?,
                    action: r.get(3)?,
                    target: r.get(4)?,
                    detail: serde_json::from_str(&d_raw).unwrap_or_else(|_| json!({})),
                    peer_ip: r.get(6)?,
                    created_at: r.get(7)?,
                })
            })
            .map_err(|e| AppError::Internal(format!("读取审计日志失败: {e}")))?;
        Ok(rows.filter_map(Result::ok).collect())
    }

    // --- Jobs ---

    pub fn create_job(&self, kind: &str, payload: &Value) -> AppResult<JobRow> {
        let id = Uuid::new_v4().to_string();
        let now = now_ms();
        let payload_json = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string());
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO jobs (id, kind, state, payload_json, log_text, created_at)
             VALUES (?1, ?2, 'running', ?3, '', ?4)",
            params![id, kind, payload_json, now],
        )
        .map_err(|e| AppError::Internal(format!("创建后台任务失败: {e}")))?;
        Ok(JobRow {
            id,
            kind: kind.to_string(),
            state: "running".to_string(),
            payload: payload.clone(),
            log_text: String::new(),
            exit_code: None,
            created_at: now,
            finished_at: None,
        })
    }

    pub fn update_job(
        &self,
        id: &str,
        state: &str,
        log_text: &str,
        exit_code: Option<i32>,
        finished_at: Option<i64>,
    ) -> AppResult<()> {
        let trimmed = crate::config::utf8_tail_slice(log_text, 64_000);
        let conn = self.conn.lock();
        conn.execute(
            "UPDATE jobs SET state = ?1, log_text = ?2, exit_code = ?3, finished_at = ?4 WHERE id = ?5",
            params![state, trimmed, exit_code, finished_at, id],
        )
        .map_err(|e| AppError::Internal(format!("更新后台任务失败: {e}")))?;
        Ok(())
    }

    pub fn get_job(&self, id: &str) -> AppResult<Option<JobRow>> {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT id, kind, state, payload_json, log_text, exit_code, created_at, finished_at
             FROM jobs WHERE id = ?1",
            params![id],
            |r| {
                let p_raw: String = r.get(3)?;
                Ok(JobRow {
                    id: r.get(0)?,
                    kind: r.get(1)?,
                    state: r.get(2)?,
                    payload: serde_json::from_str(&p_raw).unwrap_or_else(|_| json!({})),
                    log_text: r.get(4)?,
                    exit_code: r.get(5)?,
                    created_at: r.get(6)?,
                    finished_at: r.get(7)?,
                })
            },
        )
        .optional()
        .map_err(|e| AppError::Internal(format!("查询后台任务失败: {e}")))
    }

    pub fn is_job_cancelled(&self, id: &str) -> bool {
        self.get_job(id)
            .ok()
            .flatten()
            .map(|j| j.state == "cancelled")
            .unwrap_or(false)
    }

    pub fn list_active_jobs_by_kind(&self, kind: &str) -> AppResult<Vec<JobRow>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT id, kind, state, payload_json, log_text, exit_code, created_at, finished_at
                 FROM jobs
                 WHERE kind = ?1 AND state IN ('running', 'pending', 'queued')
                 ORDER BY created_at DESC",
            )
            .map_err(|e| AppError::Internal(format!("查询活跃任务列表失败: {e}")))?;
        let rows = stmt
            .query_map(params![kind], |r| {
                let p_raw: String = r.get(3)?;
                Ok(JobRow {
                    id: r.get(0)?,
                    kind: r.get(1)?,
                    state: r.get(2)?,
                    payload: serde_json::from_str(&p_raw).unwrap_or_else(|_| json!({})),
                    log_text: r.get(4)?,
                    exit_code: r.get(5)?,
                    created_at: r.get(6)?,
                    finished_at: r.get(7)?,
                })
            })
            .map_err(|e| AppError::Internal(format!("读取活跃任务列表失败: {e}")))?;
        Ok(rows.filter_map(Result::ok).collect())
    }

    pub fn list_jobs(&self, limit: usize) -> AppResult<Vec<JobRow>> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare(
                "SELECT id, kind, state, payload_json, log_text, exit_code, created_at, finished_at
                 FROM jobs ORDER BY created_at DESC LIMIT ?1",
            )
            .map_err(|e| AppError::Internal(format!("查询任务列表失败: {e}")))?;
        let rows = stmt
            .query_map(params![limit.min(200) as i64], |r| {
                let p_raw: String = r.get(3)?;
                Ok(JobRow {
                    id: r.get(0)?,
                    kind: r.get(1)?,
                    state: r.get(2)?,
                    payload: serde_json::from_str(&p_raw).unwrap_or_else(|_| json!({})),
                    log_text: r.get(4)?,
                    exit_code: r.get(5)?,
                    created_at: r.get(6)?,
                    finished_at: r.get(7)?,
                })
            })
            .map_err(|e| AppError::Internal(format!("读取任务列表失败: {e}")))?;
        Ok(rows.filter_map(Result::ok).collect())
    }
}

#[derive(Debug, Default, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LegacyMigrationReport {
    pub migrated_admin: bool,
    pub migrated_networks: usize,
    pub migrated_api_access: bool,
    pub migrated_profiles: usize,
    pub migrated_workbench_records: usize,
}

fn rt_config_fingerprint(cfg: &RtConfig) -> String {
    let bytes = serde_json::to_vec(cfg).unwrap_or_default();
    sha256_hex(&bytes)
}

/// Reconstruct the legacy pre-rounded `RtConfig` representation (where `f32 -> f64` widening
/// produced e.g. `0.8999999761581421`) so built-in hash checks still recognize unmodified
/// rows persisted prior to `v0.2.2-beta5`.
fn legacy_pre_rounded_rt_config(cfg: &RtConfig) -> RtConfig {
    let mut legacy = cfg.clone();
    legacy.gpu_memory_utilization = f64::from(cfg.gpu_memory_utilization as f32);
    legacy.kv_cpu_offload_gb = f64::from(cfg.kv_cpu_offload_gb as f32);
    legacy.video_fps = f64::from(cfg.video_fps as f32);
    legacy.int8_sqnr_min_db = f64::from(cfg.int8_sqnr_min_db as f32);
    legacy
}

fn trim_chars(s: &str, limit: usize) -> String {
    let mut chars = s.chars();
    let head: String = chars.by_ref().take(limit).collect();
    if chars.next().is_some() {
        format!("{head}…[已截断]")
    } else {
        head
    }
}

fn sanitize_speedtest_results(raw: Option<&Value>, keep_detail: bool) -> Value {
    let Some(Value::Array(items)) = raw else {
        return json!([]);
    };
    let cleaned: Vec<Value> = items
        .iter()
        .map(|item| {
            let Some(obj) = item.as_object() else {
                return item.clone();
            };
            let mut next = obj.clone();
            let prompt_text = next.remove("promptText");
            let output_text = next.remove("outputText");
            let reasoning_text = next
                .remove("reasoningText")
                .or_else(|| next.remove("reasoningContent"));
            let details = next.remove("concurrentDetails");

            if let Some(Value::Array(det_arr)) = details {
                let clean_det: Vec<Value> = det_arr
                    .into_iter()
                    .map(|d| {
                        let Some(mut d_obj) = d.as_object().cloned() else {
                            return d;
                        };
                        let pt = d_obj.remove("prompt_text");
                        let oc = d_obj.remove("output_content");
                        let rc = d_obj.remove("reasoning_content");
                        if keep_detail {
                            if let Some(s) = pt.as_ref().and_then(Value::as_str).filter(|s| !s.is_empty()) {
                                d_obj.insert("prompt_text".to_string(), json!(trim_chars(s, 2048)));
                            }
                            if let Some(s) = oc.as_ref().and_then(Value::as_str).filter(|s| !s.is_empty()) {
                                d_obj.insert("output_content".to_string(), json!(trim_chars(s, 4096)));
                            }
                            if let Some(s) = rc.as_ref().and_then(Value::as_str).filter(|s| !s.is_empty()) {
                                d_obj.insert("reasoning_content".to_string(), json!(trim_chars(s, 4096)));
                            }
                        }
                        Value::Object(d_obj)
                    })
                    .collect();
                next.insert("concurrentDetails".to_string(), Value::Array(clean_det));
            }

            if keep_detail {
                if let Some(s) = prompt_text.as_ref().and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    next.insert("promptText".to_string(), json!(trim_chars(s, 2048)));
                }
                if let Some(s) = output_text.as_ref().and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    next.insert("outputText".to_string(), json!(trim_chars(s, 4096)));
                }
                if let Some(s) = reasoning_text.as_ref().and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    next.insert("reasoningText".to_string(), json!(trim_chars(s, 4096)));
                }
            }
            Value::Object(next)
        })
        .collect();
    Value::Array(cleaned)
}

fn normalize_speedtest_record(raw: &Value, key_fallback_id: Option<&str>) -> AppResult<SpeedtestRecord> {
    let Some(obj) = raw.as_object() else {
        return Err(AppError::BadRequest("测速记录格式无效".to_string()));
    };
    let now = now_ms();
    let id = match obj.get("id") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.trim().to_string(),
        Some(Value::Number(n)) => n.to_string(),
        _ => key_fallback_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| now.to_string()),
    };
    let keep_detail = obj
        .get("saveDetailContent")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let config = obj
        .get("config")
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}));
    let stats = obj
        .get("stats")
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}));
    let results = sanitize_speedtest_results(obj.get("results"), keep_detail);

    let notes_raw = obj
        .get("notes")
        .and_then(Value::as_str)
        .or_else(|| config.get("notes").and_then(Value::as_str))
        .unwrap_or("");
    let notes: String = notes_raw.chars().take(2000).collect();

    let model_name = obj
        .get("modelName")
        .or_else(|| obj.get("model_name"))
        .and_then(Value::as_str)
        .or_else(|| config.get("model").and_then(Value::as_str))
        .unwrap_or("")
        .to_string();
    let profile_id = obj
        .get("profileId")
        .or_else(|| obj.get("profile_id"))
        .and_then(Value::as_str)
        .or_else(|| config.get("profileId").and_then(Value::as_str))
        .unwrap_or("")
        .to_string();
    let saved_at = obj
        .get("savedAt")
        .or_else(|| obj.get("saved_at"))
        .and_then(Value::as_i64)
        .filter(|v| *v > 0)
        .or_else(|| id.parse::<i64>().ok().filter(|v| *v > 1_000_000_000))
        .unwrap_or(now);
    let timestamp = obj
        .get("timestamp")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| saved_at.to_string());

    Ok(SpeedtestRecord {
        id,
        timestamp,
        notes,
        model_name,
        profile_id,
        config,
        results,
        stats,
        saved_at,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_db(tag: &str) -> (std::path::PathBuf, Db) {
        let dir = std::env::temp_dir().join(format!("sm75-db-test-{tag}-{}", Uuid::new_v4()));
        let db = Db::open(&dir).expect("open db");
        (dir, db)
    }

    #[test]
    fn test_speedtest_history_crud_and_legacy_kv_merge() {
        let (dir, db) = temp_db("speedtest");

        // Inject a migrated legacy record directly into kv_settings (as migrate_legacy_data does)
        db.set_kv(
            "legacy:speedtest-history:1700000001000",
            &json!({
                "id": 1700000001000i64,
                "timestamp": "2026-12-01 10:00:00",
                "notes": "legacy run",
                "config": { "model": "Qwen4-Legacy", "concurrency": 1 },
                "results": [{ "prompt_length": 1024, "prefill_speed": 2100.0, "output_speed": 85.0 }],
                "stats": { "avgOutput": 85.0 },
                "savedAt": 1700000001000i64
            }),
        )
        .unwrap();

        // Save a native record
        let saved = db
            .save_speedtest_record(&json!({
                "id": "1700000002000",
                "timestamp": "2026-12-27 12:00:00",
                "notes": "native run",
                "config": { "model": "Qwen4-35B-A3B-NVFP4", "concurrency": 4 },
                "results": [{ "prompt_length": 4096, "prefill_speed": 2800.0, "output_speed": 110.0, "promptText": "secret" }],
                "stats": { "avgOutput": 110.0 },
                "savedAt": 1700000002000i64
            }))
            .unwrap();
        assert_eq!(saved.id, "1700000002000");
        assert_eq!(saved.model_name, "Qwen4-35B-A3B-NVFP4");
        // Detail text stripped by default unless saveDetailContent=true
        assert!(saved.results[0].get("promptText").is_none());

        // List seamlessly merges both native + legacy sorted newest-first
        let listed = db.list_speedtest_history(200).unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].id, "1700000002000");
        assert_eq!(listed[1].id, "1700000001000");
        assert_eq!(listed[1].model_name, "Qwen4-Legacy");

        // Updating note on a legacy record promotes it and updates cleanly
        let updated = db
            .update_speedtest_note("1700000001000", "updated legacy note")
            .unwrap();
        assert_eq!(updated.notes, "updated legacy note");
        assert!(db
            .get_kv("legacy:speedtest-history:1700000001000")
            .unwrap()
            .is_none());

        // Import skips duplicates and adds new entries
        let (added, after_import) = db
            .import_speedtest_records(&[
                json!({ "id": "1700000002000", "notes": "dup" }),
                json!({ "id": "1700000003000", "notes": "imported", "savedAt": 1700000003000i64 }),
            ])
            .unwrap();
        assert_eq!(added, 1);
        assert_eq!(after_import.len(), 3);
        assert_eq!(after_import[0].id, "1700000003000");

        // Export matches list
        assert_eq!(db.export_speedtest_records().unwrap().len(), 3);

        // Delete works across records
        assert!(db.delete_speedtest_record("1700000001000").unwrap());
        assert_eq!(db.list_speedtest_history(200).unwrap().len(), 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_default_sampling_validation_merge_and_persistence() {
        let (dir, db) = temp_db("default-sampling");

        let settings = db.get_settings(&dir).unwrap();
        assert_eq!(settings.pack_cache_max_gb, 0);

        // Invalid bounds rejected cleanly
        let mut bad = DefaultSamplingConfig::default();
        bad.temperature = Some(2.5);
        assert!(bad.validate().is_err());
        let mut bad_p = DefaultSamplingConfig::default();
        bad_p.top_p = Some(0.0);
        assert!(bad_p.validate().is_err());
        let mut bad_sp = DefaultSamplingConfig::default();
        bad_sp.system_prompt = Some("abc\0def".to_string());
        assert!(bad_sp.validate().is_err());

        // Persist global default
        let global = DefaultSamplingConfig {
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: Some(40),
            min_p: Some(0.05),
            max_tokens: Some(4096),
            presence_penalty: Some(0.0),
            frequency_penalty: Some(0.0),
            repetition_penalty: Some(1.0),
            system_prompt: Some("Global prompt".to_string()),
            apply_to_gateway: true,
        };
        db.set_global_default_sampling(&global).unwrap();
        assert_eq!(db.get_global_default_sampling().unwrap(), global);

        // User override merges cleanly without mutating apply_to_gateway
        let user_override = DefaultSamplingConfig {
            temperature: Some(0.2),
            max_tokens: Some(8192),
            apply_to_gateway: false,
            ..DefaultSamplingConfig::default()
        };
        let merged = DefaultSamplingConfig::merge(&global, Some(&user_override));
        assert_eq!(merged.temperature, Some(0.2));
        assert_eq!(merged.top_p, Some(0.9));
        assert_eq!(merged.max_tokens, Some(8192));
        assert_eq!(merged.system_prompt.as_deref(), Some("Global prompt"));
        assert!(merged.apply_to_gateway);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_dynamic_hardware_seeding_2gpu_and_8gpu_preserves_custom_edits() {
        // 2-GPU host seeding
        let (dir2, db2) = temp_db("seed-2gpu");
        db2.seed_builtin_profiles_for_hardware(2, Some(16_384))
            .unwrap();
        let q4_2 = db2
            .get_profile("qwen4-35b-a3b-long")
            .unwrap()
            .expect("qwen4 seeded");
        assert_eq!(q4_2.rt_config.tp, 2);
        assert_eq!(q4_2.rt_config.dp, 1);
        assert_eq!(q4_2.rt_config.cuda_visible_devices, "0,1");

        // User customizes qwen4-35b-a3b-long -> refresh to 8 GPUs must preserve user edit
        // while updating untouched builtin profiles (like qwen4-35b-a3b-multi) to 8-GPU DP=2xTP=4!
        let mut custom = q4_2.clone();
        custom.rt_config.max_model_len = 65_536;
        db2.upsert_profile(&custom, None).unwrap();

        let refreshed = db2
            .refresh_builtin_profiles_for_hardware(8, Some(16_384))
            .unwrap();
        assert!(refreshed >= 5);

        let q4_after = db2.get_profile("qwen4-35b-a3b-long").unwrap().unwrap();
        assert_eq!(q4_after.rt_config.max_model_len, 65_536);
        assert_eq!(q4_after.rt_config.tp, 2);

        let q4_multi = db2.get_profile("qwen4-35b-a3b-multi").unwrap().unwrap();
        assert_eq!(q4_multi.rt_config.tp, 4);
        assert_eq!(q4_multi.rt_config.dp, 2);
        assert_eq!(q4_multi.rt_config.cuda_visible_devices, "0,1,2,3,4,5,6,7");

        let q38_long = db2.get_profile("qwen38-27b-long").unwrap().unwrap();
        assert_eq!(q38_long.rt_config.tp, 8);
        assert_eq!(q38_long.rt_config.dp, 1);
        assert_eq!(q38_long.rt_config.cuda_visible_devices, "0,1,2,3,4,5,6,7");

        let _ = fs::remove_dir_all(&dir2);

        // Fresh 8-GPU host seeding
        let (dir8, db8) = temp_db("seed-8gpu");
        db8.seed_builtin_profiles_for_hardware(8, Some(24_576))
            .unwrap();
        let q4_8_long = db8.get_profile("qwen4-35b-a3b-long").unwrap().unwrap();
        assert_eq!(q4_8_long.rt_config.tp, 8);
        assert_eq!(q4_8_long.rt_config.dp, 1);
        assert_eq!(q4_8_long.rt_config.cuda_visible_devices, "0,1,2,3,4,5,6,7");
        let q4_8_multi = db8.get_profile("qwen4-35b-a3b-multi").unwrap().unwrap();
        assert_eq!(q4_8_multi.rt_config.tp, 4);
        assert_eq!(q4_8_multi.rt_config.dp, 2);
        assert_eq!(q4_8_multi.rt_config.cuda_visible_devices, "0,1,2,3,4,5,6,7");

        let _ = fs::remove_dir_all(&dir8);
    }

    #[test]
    fn test_workspace_owner_or_admin_helper() {
        let (dir, db) = temp_db("ws-owner");
        let admin_id = db
            .create_user_raw("adm", "Admin", "h", "argon2id", None, "admin", "active")
            .unwrap();
        let owner_id = db
            .create_user_raw("alice", "Alice", "h", "argon2id", None, "user", "active")
            .unwrap();
        let member_id = db
            .create_user_raw("bob", "Bob", "h", "argon2id", None, "user", "active")
            .unwrap();

        let ws = db.create_workspace(&owner_id, "Team Alpha", "").unwrap();
        db.upsert_workspace_member(&ws.id, &member_id, "editor")
            .unwrap();

        assert!(db.is_workspace_owner_or_admin(&admin_id, &ws.id).unwrap());
        assert!(db.is_workspace_owner_or_admin(&owner_id, &ws.id).unwrap());
        assert!(!db.is_workspace_owner_or_admin(&member_id, &ws.id).unwrap());

        // Promoting bob to workspace owner grants management rights
        db.upsert_workspace_member(&ws.id, &member_id, "owner")
            .unwrap();
        assert!(db.is_workspace_owner_or_admin(&member_id, &ws.id).unwrap());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_usage_logs_cached_tokens_migration_and_summary() {
        let dir = std::env::temp_dir().join(format!("sm75-db-usage-mig-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("console.sqlite");

        // Simulate a pre-v0.2.2-beta3 database where `usage_logs` lacks `cached_tokens`.
        {
            let raw_conn = Connection::open(&db_path).unwrap();
            raw_conn
                .execute_batch(
                    "CREATE TABLE usage_logs (
                         id INTEGER PRIMARY KEY AUTOINCREMENT,
                         user_id TEXT,
                         api_key_id TEXT,
                         model TEXT NOT NULL,
                         prompt_tokens INTEGER NOT NULL DEFAULT 0,
                         completion_tokens INTEGER NOT NULL DEFAULT 0,
                         status_code INTEGER NOT NULL,
                         duration_ms INTEGER NOT NULL,
                         created_at INTEGER NOT NULL
                     );
                     INSERT INTO usage_logs (user_id, api_key_id, model, prompt_tokens, completion_tokens, status_code, duration_ms, created_at)
                     VALUES ('u1', NULL, 'Qwen4-35B', 1000, 200, 200, 450, 1700000000000);",
                )
                .unwrap();
        }

        // Opening twice verifies the `ALTER TABLE usage_logs ADD COLUMN cached_tokens` migration is idempotent.
        let db_first = Db::open(&dir).expect("first open migrates cached_tokens");
        drop(db_first);
        let db = Db::open(&dir).expect("second open is idempotent");

        db.record_api_usage(Some("u1"), None, "Qwen4-35B", 2000, 300, 1500, 200, 620)
            .unwrap();
        db.record_api_usage(Some("u2"), None, "Qwen38-27B", 500, 100, 250, 200, 310)
            .unwrap();

        let all = db.get_usage_summary(None, 50).unwrap();
        assert_eq!(all.total_requests, 3);
        assert_eq!(all.total_prompt_tokens, 3500);
        assert_eq!(all.total_completion_tokens, 600);
        assert_eq!(all.total_cached_tokens, 1750);
        assert_eq!(all.recent.len(), 3);

        let u1_val = db.query_usage_summary(Some("u1"), 50).unwrap();
        assert_eq!(u1_val["totalRequests"], 2);
        assert_eq!(u1_val["totalCachedTokens"], 1500);
        assert_eq!(u1_val["recent"][0]["cachedTokens"], 1500);
        assert_eq!(u1_val["recent"][1]["cachedTokens"], 0);

        // Verify PRAGMA user_version == 3 and v3 columns exist cleanly.
        {
            let conn = db.conn.lock();
            let ver: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
            assert_eq!(ver, 3);
        }

        // Insert rich full-source rows (workbench + chat + error api) and validate SQL analytics.
        db.record_usage(&UsageLogEntry {
            user_id: Some("u1".to_string()),
            model: "Qwen4-35B".to_string(),
            source: "workbench".to_string(),
            workspace_id: "ws-alpha".to_string(),
            conversation_id: "dsh-sess-1".to_string(),
            prompt_tokens: 4000,
            completion_tokens: 800,
            cached_tokens: 3000,
            reasoning_tokens: 320,
            status_code: 200,
            duration_ms: 1200,
            ttft_ms: 110.5,
            decode_tps: 92.4,
            tool_calls: 3,
            tool_errors: 1,
            tool_ms: 250,
            retries: 0,
            ..UsageLogEntry::default()
        })
        .unwrap();
        db.record_usage(&UsageLogEntry {
            user_id: Some("u1".to_string()),
            model: "Qwen4-35B".to_string(),
            source: "chat".to_string(),
            workspace_id: "ws-alpha".to_string(),
            conversation_id: "conv-1".to_string(),
            prompt_tokens: 1000,
            completion_tokens: 400,
            cached_tokens: 500,
            reasoning_tokens: 100,
            status_code: 200,
            duration_ms: 900,
            ttft_ms: 85.0,
            decode_tps: 80.0,
            ..UsageLogEntry::default()
        })
        .unwrap();
        db.record_usage(&UsageLogEntry {
            user_id: Some("u2".to_string()),
            model: "Qwen38-27B".to_string(),
            source: "api".to_string(),
            prompt_tokens: 0,
            completion_tokens: 0,
            status_code: 502,
            duration_ms: 50,
            retries: 1,
            ..UsageLogEntry::default()
        })
        .unwrap();

        let analytics = db
            .query_usage_analytics(&UsageQueryFilter {
                range: "all".to_string(),
                page: 1,
                page_size: 2,
                ..UsageQueryFilter::default()
            })
            .unwrap();
        assert_eq!(analytics["totalRequests"], 6);
        assert_eq!(analytics["totalRecentCount"], 6);
        assert_eq!(analytics["recent"].as_array().unwrap().len(), 2);
        assert_eq!(analytics["page"], 1);
        assert_eq!(analytics["pageSize"], 2);
        assert_eq!(analytics["kpis"]["errorRequests"], 1);
        assert_eq!(analytics["kpis"]["reasoningTokens"], 420);
        assert_eq!(analytics["kpis"]["toolCalls"], 3);
        assert_eq!(analytics["kpis"]["toolErrors"], 1);
        assert_eq!(analytics["kpis"]["totalToolMs"], 250);
        assert_eq!(analytics["kpis"]["retries"], 1);
        assert_eq!(analytics["kpis"]["trackedConversations"], 2);
        assert!(analytics["byModel"].as_array().unwrap().len() == 2);
        assert!(analytics["bySource"].as_array().unwrap().len() == 3);
        assert!(!analytics["dailyByModel"].as_array().unwrap().is_empty());
        assert!(!analytics["conversations"].as_array().unwrap().is_empty());

        // Source filter isolates workbench accurately
        let wb_only = db
            .query_usage_analytics(&UsageQueryFilter {
                range: "today".to_string(),
                source: Some("workbench".to_string()),
                ..UsageQueryFilter::default()
            })
            .unwrap();
        assert_eq!(wb_only["kpis"]["totalRequests"], 1);
        assert_eq!(wb_only["kpis"]["toolCalls"], 3);
        assert_eq!(wb_only["kpis"]["cacheHealthGrade"], "A");
        assert_eq!(wb_only["recent"][0]["source"], "workbench");
        assert_eq!(wb_only["recent"][0]["workspaceId"], "ws-alpha");
        assert_eq!(wb_only["recent"][0]["conversationId"], "dsh-sess-1");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_list_profiles_deterministic_builtin_order() {
        let (dir, db) = temp_db("profile-order");
        db.seed_builtin_profiles_for_hardware(4, Some(16_384))
            .unwrap();

        // Mutate the last built-in so it has the newest updated_at, and insert 2 custom profiles.
        let mut muse_multi = db
            .get_profile("muse-glimmer-1.5-30b-multi")
            .unwrap()
            .unwrap();
        muse_multi.name = "Muse Edited".to_string();
        db.upsert_profile(&muse_multi, None).unwrap();

        let mut custom_old = muse_multi.clone();
        custom_old.id = "custom-alpha".to_string();
        custom_old.name = "Custom Alpha".to_string();
        custom_old.is_builtin = false;
        custom_old.is_personal = true;
        db.upsert_profile(&custom_old, None).unwrap();

        std::thread::sleep(std::time::Duration::from_millis(2));
        let mut custom_new = custom_old.clone();
        custom_new.id = "custom-beta".to_string();
        custom_new.name = "Custom Beta".to_string();
        db.upsert_profile(&custom_new, None).unwrap();

        let ids: Vec<String> = db
            .list_profiles()
            .unwrap()
            .into_iter()
            .map(|p| p.id)
            .collect();
        assert_eq!(
            ids,
            vec![
                "qwen4-35b-a3b-long",
                "qwen4-35b-a3b-multi",
                "qwen38-27b-long",
                "qwen38-27b-multi",
                "muse-glimmer-1.5-30b-long",
                "muse-glimmer-1.5-30b-multi",
                "custom-beta",
                "custom-alpha",
            ]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_default_model_source_is_modelscope_and_beta1_legacy_builtin_upgrade() {
        let (dir, db) = temp_db("beta1-upgrade");

        // 1. Default settings source must use ModelScope.
        let settings = ConsoleSettings::default_for_root(&dir);
        assert_eq!(settings.source, crate::models::DEFAULT_MODEL_SOURCE);
        assert_eq!(settings.source, "modelscope");

        // 2. Simulate a beta1 database (no `builtin_profiles_seed_hashes` KV) with:
        //    - qwen4-35b-a3b-long: unmodified pre-upgrade int8-group128 / w8a16 built-in
        //    - qwen4-35b-a3b-multi: unmodified fp16 / fp16 built-in
        //    - qwen38-27b-long: user-edited built-in (must be preserved!)
        //    - personal custom profile (must be preserved!)
        let legacy_builtins = builtin_scene_profiles(4, Some(16_384));
        for mut p in legacy_builtins {
            p.rt_config.precision_mode.clear();
            match p.id.as_str() {
                "qwen4-35b-a3b-long" => {
                    p.rt_config.dense_quant = "int8-group128".to_string();
                    p.rt_config.lm_head_quant = "w8a16".to_string();
                }
                "qwen4-35b-a3b-multi" => {
                    p.rt_config.dense_quant = "fp16".to_string();
                    p.rt_config.lm_head_quant = "fp16".to_string();
                }
                "qwen38-27b-long" => {
                    p.rt_config.dense_quant = "int8-group128".to_string();
                    p.rt_config.lm_head_quant = "w8a16".to_string();
                    p.rt_config.max_model_len = 65_536;
                }
                _ => {
                    p.rt_config.dense_quant = "int8-group128".to_string();
                    p.rt_config.lm_head_quant = "w8a16".to_string();
                }
            }
            db.upsert_profile(&p, None).unwrap();
        }
        let mut personal = db.get_profile("qwen4-35b-a3b-long").unwrap().unwrap();
        personal.id = "my-personal-qwen4".to_string();
        personal.is_builtin = false;
        personal.is_personal = true;
        personal.rt_config.max_model_len = 32_768;
        db.upsert_profile(&personal, None).unwrap();

        // Ensure seed_hashes is empty (beta1 state).
        assert!(db.get_kv("builtin_profiles_seed_hashes").unwrap().is_none());

        // Refresh for 2-GPU host: both unmodified int8/w8a16 and unmodified fp16/fp16 built-ins
        // must upgrade to the 2-GPU target defaults, while user-edited built-in and personal stay intact.
        let updated = db
            .refresh_builtin_profiles_for_hardware(2, Some(16_384))
            .unwrap();
        assert_eq!(updated, 5);

        let expected_2gpu: HashMap<String, ProfileRecord> = builtin_scene_profiles(2, Some(16_384))
            .into_iter()
            .map(|p| (p.id.clone(), p))
            .collect();

        let upgraded_long = db.get_profile("qwen4-35b-a3b-long").unwrap().unwrap();
        assert_eq!(upgraded_long.rt_config.tp, 2);
        assert_eq!(
            upgraded_long.rt_config.dense_quant,
            expected_2gpu["qwen4-35b-a3b-long"].rt_config.dense_quant
        );
        assert_eq!(
            upgraded_long.rt_config.lm_head_quant,
            expected_2gpu["qwen4-35b-a3b-long"].rt_config.lm_head_quant
        );

        let upgraded_multi = db.get_profile("qwen4-35b-a3b-multi").unwrap().unwrap();
        assert_eq!(upgraded_multi.rt_config.tp, 2);
        assert_eq!(
            upgraded_multi.rt_config.dense_quant,
            expected_2gpu["qwen4-35b-a3b-multi"].rt_config.dense_quant
        );

        let preserved_edited = db.get_profile("qwen38-27b-long").unwrap().unwrap();
        assert_eq!(preserved_edited.rt_config.tp, 4);
        assert_eq!(preserved_edited.rt_config.max_model_len, 65_536);
        assert_eq!(preserved_edited.rt_config.dense_quant, "int8-group128");
        assert_eq!(preserved_edited.rt_config.lm_head_quant, "w8a16");

        let preserved_personal = db.get_profile("my-personal-qwen4").unwrap().unwrap();
        assert_eq!(preserved_personal.rt_config.max_model_len, 32_768);
        assert_eq!(preserved_personal.rt_config.dense_quant, "int8-group128");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_map_profile_self_heals_legacy_floats_and_builtin_refresh_upgrades() {
        let (dir, db) = temp_db("legacy-float-heal");

        // Simulate a beta4 database where built-in rows and seed_hashes were persisted with
        // raw f32->f64 widened `0.8999999761581421` in SQLite.
        let mut legacy_seed_hashes: BTreeMap<String, String> = BTreeMap::new();
        let now = now_ms();
        for mut prof in builtin_scene_profiles(4, Some(16_384)) {
            let mut legacy_rt = legacy_pre_rounded_rt_config(&prof.rt_config);
            if prof.id == "qwen38-27b-long" {
                // Simulate a user-customized built-in row that also has the legacy float artifact.
                legacy_rt.max_model_len = 65_536;
                // Record the ORIGINAL unmodified legacy hash in seed_hashes so refresh knows it was edited.
                let orig_legacy = legacy_pre_rounded_rt_config(&prof.rt_config);
                legacy_seed_hashes.insert(prof.id.clone(), rt_config_fingerprint(&orig_legacy));
            } else {
                legacy_seed_hashes.insert(prof.id.clone(), rt_config_fingerprint(&legacy_rt));
            }
            prof.rt_config = legacy_rt;
            let raw_json = serde_json::to_string(&prof.rt_config).unwrap();
            assert!(
                raw_json.contains("0.8999999761581421"),
                "test setup must persist legacy widened float: {raw_json}"
            );
            let conn = db.conn.lock();
            conn.execute(
                "INSERT INTO profiles (id, name, is_builtin, is_personal, owner_id, model_family, format, rt_config_json, raw_profile_json, created_at, updated_at)
                 VALUES (?1, ?2, 1, 0, NULL, ?3, ?4, ?5, '{}', ?6, ?6)",
                params![prof.id, prof.name, prof.model_family, prof.format, raw_json, now],
            )
            .unwrap();
        }
        db.set_kv(
            "builtin_profiles_seed_hashes",
            &serde_json::to_value(&legacy_seed_hashes).unwrap(),
        )
        .unwrap();

        // 1. Reading immediately self-heals `0.8999999761581421` -> `0.9` on all rows (even edited ones).
        let read_long = db.get_profile("qwen4-35b-a3b-long").unwrap().unwrap();
        assert_eq!(read_long.rt_config.gpu_memory_utilization, 0.9);
        assert!(!serde_json::to_string(&read_long).unwrap().contains("0.899999"));

        let read_edited = db.get_profile("qwen38-27b-long").unwrap().unwrap();
        assert_eq!(read_edited.rt_config.gpu_memory_utilization, 0.9);
        assert_eq!(read_edited.rt_config.max_model_len, 65_536);

        // 2. Refresh on 2-GPU host recognizes the 5 untouched beta4 pre-rounded built-ins and
        //    upgrades them to TP=2 with clean floats, while preserving the user-edited row!
        let updated = db
            .refresh_builtin_profiles_for_hardware(2, Some(16_384))
            .unwrap();
        assert_eq!(updated, 5);

        let upgraded = db.get_profile("qwen4-35b-a3b-long").unwrap().unwrap();
        assert_eq!(upgraded.rt_config.tp, 2);
        assert_eq!(upgraded.rt_config.gpu_memory_utilization, 0.9);
        let (_, raw_after) = db
            .get_profile_with_raw("qwen4-35b-a3b-long")
            .unwrap()
            .unwrap();
        assert!(!raw_after.contains("0.899999"));

        let edited_after = db.get_profile("qwen38-27b-long").unwrap().unwrap();
        assert_eq!(edited_after.rt_config.tp, 4);
        assert_eq!(edited_after.rt_config.max_model_len, 65_536);
        assert_eq!(edited_after.rt_config.gpu_memory_utilization, 0.9);

        // 3. Subsequent refresh on the same 2-GPU hardware is a no-op (idempotent).
        let updated_again = db
            .refresh_builtin_profiles_for_hardware(2, Some(16_384))
            .unwrap();
        assert_eq!(updated_again, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_beta10_benchlocal_sqlite_crud_dsh_prewarm_and_beta9_profile_upgrade() {
        let (dir, db) = temp_db("beta10-bench-dsh");

        // 1. BenchLocal runs / suites / cases CRUD & resume completed case IDs
        let run = BenchLocalRunRecord {
            id: "run-001".to_string(),
            name: "Beta10 Baseline".to_string(),
            state: "running".to_string(),
            source: "native".to_string(),
            protocol: "sm75-native-v1".to_string(),
            fixture_id: "fix-001".to_string(),
            replay_of: None,
            model_json: json!({"model": "Qwen4-35B-A3B-NVFP4"}),
            snapshot_json: json!({"tp": 4}),
            options_json: json!({"thinking": "on"}),
            selection_json: json!(["bugfind-15"]),
            scenario_selection_json: json!({}),
            done: 1,
            total: 3,
            overall_score: Some(0.85),
            error: None,
            created_at: 1_700_000_001_000,
            updated_at: 1_700_000_002_000,
            completed_at: None,
        };
        db.upsert_benchlocal_run(&run).unwrap();
        assert_eq!(db.get_benchlocal_run("run-001").unwrap(), Some(run.clone()));
        assert_eq!(db.list_benchlocal_runs(50).unwrap().len(), 1);

        let suite = BenchLocalSuiteRecord {
            run_id: "run-001".to_string(),
            pack_id: "bugfind-15".to_string(),
            state: "running".to_string(),
            score: Some(0.85),
            done: 1,
            total: 3,
            summary_json: json!({"passed": 1}),
            protocol_fingerprint: "fp-abc".to_string(),
            updated_at: 1_700_000_002_000,
        };
        db.upsert_benchlocal_suite(&suite).unwrap();
        assert_eq!(db.get_benchlocal_suites("run-001").unwrap(), vec![suite]);

        for (sid, st, score) in [
            ("case-a", "pass", Some(1.0)),
            ("case-b", "fail", Some(0.0)),
            ("case-c", "cancelled", None),
            ("case-d", "error", None),
        ] {
            db.upsert_benchlocal_case(&BenchLocalCaseRecord {
                run_id: "run-001".to_string(),
                pack_id: "bugfind-15".to_string(),
                scenario_id: sid.to_string(),
                status: st.to_string(),
                score,
                scoring_score: score,
                duration_ms: Some(1200),
                ttft_ms: Some(150),
                prompt_tokens: Some(500),
                completion_tokens: Some(200),
                attempts: 1,
                error_kind: None,
                summary: Some("ok".to_string()),
                note: None,
                completed_at: Some(1_700_000_002_500),
            })
            .unwrap();
        }
        assert_eq!(
            db.get_benchlocal_cases("run-001", Some("bugfind-15")).unwrap().len(),
            4
        );
        assert_eq!(db.get_benchlocal_cases("run-001", None).unwrap().len(), 4);
        let completed_ids = db
            .get_benchlocal_completed_case_ids("run-001", "bugfind-15")
            .unwrap();
        assert_eq!(
            completed_ids,
            vec!["case-a".to_string(), "case-b".to_string()]
        );
        assert!(!completed_ids.iter().any(|id| id == "case-d"));
        assert_eq!(
            db.transition_incomplete_benchlocal_suites("run-001", "cancelled", 1_700_000_003_000)
                .unwrap(),
            1
        );
        assert_eq!(db.get_benchlocal_suites("run-001").unwrap()[0].state, "cancelled");

        assert!(db.delete_benchlocal_run("run-001").unwrap());
        assert!(db.get_benchlocal_run("run-001").unwrap().is_none());
        assert!(db.get_benchlocal_suites("run-001").unwrap().is_empty());
        assert!(db.get_benchlocal_cases("run-001", None).unwrap().is_empty());

        // 2. DSH pre-warm candidate user selection & `is_user_active`
        assert!(db.find_prewarm_candidate_user().unwrap().is_none());
        let pending_id = db
            .create_user_raw("pend", "Pending", "h", "argon2id", None, "pending", "pending")
            .unwrap();
        let disabled_id = db
            .create_user_raw("dis", "Disabled", "h", "argon2id", None, "disabled", "disabled")
            .unwrap();
        let user_id = db
            .create_user_raw("alice", "Alice", "h", "argon2id", None, "user", "active")
            .unwrap();
        let admin_id = db
            .create_user_raw("rootadm", "Admin", "h", "argon2id", None, "admin", "active")
            .unwrap();

        assert!(!db.is_user_active(&pending_id));
        assert!(!db.is_user_active(&disabled_id));
        assert!(!db.is_user_active("nonexistent"));
        assert!(db.is_user_active(&user_id));
        assert!(db.is_user_active(&admin_id));

        // Tie on NULL last_login_at prefers admin over regular user.
        assert_eq!(
            db.find_prewarm_candidate_user().unwrap().map(|u| u.id),
            Some(admin_id.clone())
        );
        // Once regular user logs in more recently, candidate switches to most recent active user.
        db.update_user_login(&user_id).unwrap();
        assert_eq!(
            db.find_prewarm_candidate_user().unwrap().map(|u| u.id),
            Some(user_id.clone())
        );

        // 3. Pre-beta10 raw SQLite profile (no `precision_mode` key) + beta9 seed_hashes upgrades cleanly.
        let mut beta9_hashes: BTreeMap<String, String> = BTreeMap::new();
        let now = now_ms();
        for prof in builtin_scene_profiles(4, Some(16_384)) {
            let mut val = serde_json::to_value(&prof.rt_config).unwrap();
            val.as_object_mut().unwrap().remove("precision_mode");
            let beta9_json = serde_json::to_string(&val).unwrap();
            beta9_hashes.insert(prof.id.clone(), sha256_hex(beta9_json.as_bytes()));
            let raw_to_insert = if prof.id == "qwen4-35b-a3b-long" {
                // User-edited beta9 row must be preserved!
                val.as_object_mut()
                    .unwrap()
                    .insert("max_model_len".to_string(), json!(65_536));
                serde_json::to_string(&val).unwrap()
            } else {
                beta9_json
            };
            let conn = db.conn.lock();
            conn.execute(
                "INSERT INTO profiles (id, name, is_builtin, is_personal, owner_id, model_family, format, rt_config_json, raw_profile_json, created_at, updated_at)
                 VALUES (?1, ?2, 1, 0, NULL, ?3, ?4, ?5, '{}', ?6, ?6)",
                params![prof.id, prof.name, prof.model_family, prof.format, raw_to_insert, now],
            )
            .unwrap();
        }
        db.set_kv(
            "builtin_profiles_seed_hashes",
            &serde_json::to_value(&beta9_hashes).unwrap(),
        )
        .unwrap();

        // Reading self-heals `precision_mode` immediately even before refresh.
        // All 6 built-ins (including native 1-byte Humming FP8 `qwen38-27b-multi`) default to `fp16_quality`.
        let q38_before = db.get_profile("qwen38-27b-multi").unwrap().unwrap();
        assert_eq!(q38_before.rt_config.precision_mode, "fp16_quality");

        let upgraded = db
            .refresh_builtin_profiles_for_hardware(4, Some(16_384))
            .unwrap();
        assert_eq!(upgraded, 5);
        let edited_after = db.get_profile("qwen4-35b-a3b-long").unwrap().unwrap();
        assert_eq!(edited_after.rt_config.max_model_len, 65_536);
        assert_eq!(edited_after.rt_config.precision_mode, "fp16_quality");
        let (_, raw_upgraded) = db
            .get_profile_with_raw("qwen38-27b-multi")
            .unwrap()
            .unwrap();
        assert!(raw_upgraded.contains("\"precision_mode\":\"fp16_quality\""));

        let _ = fs::remove_dir_all(&dir);
    }
}
