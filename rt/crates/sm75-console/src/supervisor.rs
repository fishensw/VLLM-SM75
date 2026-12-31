use crate::config::{
    now_ms, set_private_dir_perms, set_private_file_perms, AppError, AppResult, ConsoleConfig,
};
use crate::db::Db;
use crate::hardware::{find_nvapi_lib, HardwareMonitor};
use crate::rt_schema::{
    hardware_profile_from_summary, media_limits_for_rt_config, rt_config_to_launch_plan,
    rt_config_to_launch_plan_with_hw, MediaLimits, ProfileRecord, DEFAULT_PACK_CACHE_DIR,
    DEFAULT_PSTATE_IDLE_SECS,
};
use crate::sse::SseHub;
use parking_lot::{Mutex as SyncMutex, RwLock};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sm75_core::hw::HostTopology;
use sm75_core::tuning::HardwareTopologyProfile;
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex as AsyncMutex, Notify};

const STARTUP_IDLE_HANG_SECS: i64 = 180;
const STARTUP_MAX_TOTAL_SECS: u64 = 1200;
const STDERR_RING_CAPACITY: usize = 64;
const EARLY_EXIT_LOG_DRAIN_MS: u64 = 500;

/// Parsed structured `SM75_STAGE {...}` line from `sm75-rt` stderr/stdout (Contract C-501).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Sm75StageEvent {
    pub event: String,
    pub stage: String,
    #[serde(default)]
    pub load_source: Option<String>,
    #[serde(default)]
    pub ms: Option<f64>,
    #[serde(default)]
    pub stages: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct TransitionState {
    pub from_profile_id: Option<String>,
    pub to_profile_id: String,
    pub to_profile_name: String,
    pub started_at_ms: i64,
    pub stage_started_at_ms: i64,
    pub current_stage: String,
    pub load_source: Option<String>,
    pub completed_stages: BTreeMap<String, f64>,
    pub stop_old_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LoadSummary {
    pub profile_id: String,
    pub profile_name: String,
    pub stop_old_ms: f64,
    pub ple_ram_ms: f64,
    pub pack_or_io_ms: f64,
    pub h2d_quant_ms: f64,
    pub kv_alloc_ms: f64,
    pub cudagraph_warmup_ms: f64,
    pub vision_load_ms: f64,
    pub total_load_ms: f64,
    pub load_source: String,
    pub ready_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LaunchInfo {
    pub started_at_ms: i64,
    pub pid: Option<u32>,
    pub engine_runtime: String,
    pub command: Vec<String>,
}

/// Model-specific thinking / reasoning effort capabilities exposed on `/console-api/runtime`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeThinkingConfig {
    pub supported: bool,
    pub default_effort: String,
    pub efforts: Vec<String>,
    pub supports_budget: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_budgets: Option<BTreeMap<String, u32>>,
}

/// Resolve canonical thinking effort & token-budget capabilities for a given `(arch, model)` pair.
pub fn thinking_config_for_model(arch: &str, model: &str) -> RuntimeThinkingConfig {
    let a = arch.trim().to_ascii_lowercase();
    let m = model.trim().to_ascii_lowercase();

    if a.contains("qwen4") || m.contains("qwen4") {
        return RuntimeThinkingConfig {
            supported: true,
            default_effort: "high".to_string(),
            efforts: vec![
                "off".to_string(),
                "low".to_string(),
                "high".to_string(),
                "xhigh".to_string(),
            ],
            supports_budget: false,
            thinking_budgets: None,
        };
    }

    if a.contains("muse") || a.contains("glimmer") || m.contains("muse") || m.contains("glimmer") {
        return RuntimeThinkingConfig {
            supported: true,
            default_effort: "xhigh".to_string(),
            efforts: vec![
                "off".to_string(),
                "low".to_string(),
                "medium".to_string(),
                "high".to_string(),
                "xhigh".to_string(),
            ],
            supports_budget: false,
            thinking_budgets: None,
        };
    }

    let mut budgets = BTreeMap::new();
    budgets.insert("low".to_string(), 1024);
    budgets.insert("medium".to_string(), 4096);
    budgets.insert("high".to_string(), 16384);

    RuntimeThinkingConfig {
        supported: true,
        default_effort: "high".to_string(),
        efforts: vec![
            "off".to_string(),
            "low".to_string(),
            "medium".to_string(),
            "high".to_string(),
        ],
        supports_budget: true,
        thinking_budgets: Some(budgets),
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeSnapshot {
    pub phase: String,
    pub profile: Option<String>,
    pub running_profile: Option<ProfileRecord>,
    pub served_model_name: Option<String>,
    pub engine_runtime: String,
    pub requested_runtime: String,
    pub fallback_used: bool,
    pub transition: Option<TransitionState>,
    pub last_load_summary: Option<LoadSummary>,
    pub launch: Option<LaunchInfo>,
    pub max_model_len: Option<u64>,
    pub kv_pool_tokens: Option<u64>,
    pub modalities: Option<Value>,
    pub media_limits: Option<MediaLimits>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_config: Option<RuntimeThinkingConfig>,
    pub config_fingerprint: Option<String>,
    pub debug_overrides_active: bool,
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_tail: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failed_profile_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failed_profile_name: Option<String>,
    pub server_now_ms: i64,
}

/// Pure, unit-testable state machine tracking model load/switch stages and timing summaries.
#[derive(Debug, Clone)]
pub struct LoadStateMachine {
    pub phase: String,
    pub running_profile: Option<ProfileRecord>,
    pub pending_profile: Option<ProfileRecord>,
    pub transition: Option<TransitionState>,
    pub last_load_summary: Option<LoadSummary>,
    pub launch: Option<LaunchInfo>,
    pub max_model_len: Option<u64>,
    pub kv_pool_tokens: Option<u64>,
    pub config_fingerprint: Option<String>,
    pub active_pack_fingerprint: Option<String>,
    pub last_error: Option<String>,
    pub last_error_tail: Option<Vec<String>>,
    pub failed_profile_id: Option<String>,
    pub failed_profile_name: Option<String>,
}

impl Default for LoadStateMachine {
    fn default() -> Self {
        Self {
            phase: "stopped".to_string(),
            running_profile: None,
            pending_profile: None,
            transition: None,
            last_load_summary: None,
            launch: None,
            max_model_len: None,
            kv_pool_tokens: None,
            config_fingerprint: None,
            active_pack_fingerprint: None,
            last_error: None,
            last_error_tail: None,
            failed_profile_id: None,
            failed_profile_name: None,
        }
    }
}

impl LoadStateMachine {
    pub fn begin_switch(&mut self, from_id: Option<String>, target: &ProfileRecord, now: i64) {
        self.last_error = None;
        self.last_error_tail = None;
        self.failed_profile_id = None;
        self.failed_profile_name = None;
        self.max_model_len = None;
        self.kv_pool_tokens = None;
        self.pending_profile = Some(target.clone());
        self.active_pack_fingerprint = None;
        let first_stage = if from_id.is_some() {
            "stopping_old"
        } else {
            "spawning"
        };
        self.phase = first_stage.to_string();
        self.transition = Some(TransitionState {
            from_profile_id: from_id,
            to_profile_id: target.id.clone(),
            to_profile_name: target.name.clone(),
            started_at_ms: now,
            stage_started_at_ms: now,
            current_stage: first_stage.to_string(),
            load_source: None,
            completed_stages: BTreeMap::new(),
            stop_old_ms: None,
        });
    }

    pub fn set_stage(&mut self, stage: &str, now: i64) {
        self.phase = stage.to_string();
        if let Some(ref mut tr) = self.transition {
            tr.current_stage = stage.to_string();
            tr.stage_started_at_ms = now;
        }
    }

    pub fn record_stop_old_done(&mut self, elapsed_ms: f64, now: i64) {
        if let Some(ref mut tr) = self.transition {
            tr.stop_old_ms = Some(elapsed_ms);
            tr.completed_stages
                .insert("stopping_old".to_string(), elapsed_ms);
            tr.stage_started_at_ms = now;
        }
    }

    /// Apply a parsed `SM75_STAGE` event. Returns `true` if event signals engine `ready`.
    pub fn apply_stage_event(&mut self, ev: &Sm75StageEvent, now: i64) -> bool {
        let stage = normalize_stage_name(&ev.stage);
        if let Some(ref mut tr) = self.transition {
            if let Some(ref src) = ev.load_source {
                if !src.is_empty() {
                    tr.load_source = Some(src.clone());
                }
            }
            if let Some(ref stages_map) = ev.stages {
                for (k, v) in stages_map {
                    if let Some(ms) = v.as_f64().filter(|f| f.is_finite()) {
                        tr.completed_stages.insert(k.clone(), ms);
                    } else if k == "load_source" {
                        if let Some(src) = v.as_str().filter(|s| !s.is_empty()) {
                            if tr.load_source.is_none() {
                                tr.load_source = Some(src.to_string());
                            }
                        }
                    }
                }
            }
            match ev.event.as_str() {
                "stage_start" => {
                    let ui_stage = canonical_ui_stage(&stage);
                    if stage_rank(ui_stage) >= stage_rank(&tr.current_stage) {
                        tr.current_stage = ui_stage.to_string();
                        tr.stage_started_at_ms = now;
                        self.phase = ui_stage.to_string();
                    }
                }
                "stage_done" => {
                    if let Some(ms) = ev.ms {
                        tr.completed_stages.insert(stage.clone(), ms);
                    }
                    if let Some(next_stage) = next_stage_after_done(&stage) {
                        if stage_rank(next_stage) > stage_rank(&tr.current_stage) {
                            tr.current_stage = next_stage.to_string();
                            tr.stage_started_at_ms = now;
                            self.phase = next_stage.to_string();
                        }
                    }
                }
                "startup_complete" => {
                    if let Some(ms) = ev.ms {
                        tr.completed_stages.insert("total_load_ms".to_string(), ms);
                    }
                    if stage_rank("vision_load") > stage_rank(&tr.current_stage) {
                        tr.current_stage = "vision_load".to_string();
                        tr.stage_started_at_ms = now;
                        self.phase = "vision_load".to_string();
                    }
                }
                "ready" => {
                    if let Some(ms) = ev.ms {
                        tr.completed_stages.insert("total_load_ms".to_string(), ms);
                    }
                    tr.current_stage = "waiting_http".to_string();
                    self.phase = "waiting_http".to_string();
                    return true;
                }
                _ => {}
            }
        }
        ev.event == "ready" || ev.stage == "ready"
    }

    pub fn mark_ready(
        &mut self,
        target: ProfileRecord,
        health_startup_timings: Option<&Value>,
        max_model_len: Option<u64>,
        now: i64,
    ) -> LoadSummary {
        let mut stop_old_ms = 0.0;
        let mut ple_ram_ms = 0.0;
        let mut pack_or_io_ms = 0.0;
        let mut h2d_quant_ms = 0.0;
        let mut kv_alloc_ms = 0.0;
        let mut cudagraph_warmup_ms = 0.0;
        let mut vision_load_ms = 0.0;
        let mut load_source = "unknown".to_string();
        let mut total_load_ms = 0.0;

        if let Some(ref tr) = self.transition {
            stop_old_ms = tr.stop_old_ms.unwrap_or(0.0);
            total_load_ms = ((now - tr.started_at_ms).max(0)) as f64;
            if let Some(ref src) = tr.load_source {
                load_source = src.clone();
            }
            let get = |k: &str| tr.completed_stages.get(k).copied().unwrap_or(0.0);
            ple_ram_ms = get("ple_ram").max(get("ple_ram_ms"));
            pack_or_io_ms = get("pack_or_io").max(get("pack_or_io_ms")).max(get("weights"));
            h2d_quant_ms = get("h2d_quant").max(get("h2d_quant_ms"));
            kv_alloc_ms = get("kv_alloc").max(get("kv_alloc_ms"));
            cudagraph_warmup_ms = get("cudagraph_warmup").max(get("cudagraph_warmup_ms"));
            vision_load_ms = get("vision_load").max(get("vision_load_ms"));
        }

        if let Some(st) = health_startup_timings.and_then(Value::as_object) {
            let pick = |k: &str, cur: f64| {
                st.get(k)
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(cur)
            };
            ple_ram_ms = pick("ple_ram_ms", ple_ram_ms);
            pack_or_io_ms = pick("pack_or_io_ms", pack_or_io_ms);
            h2d_quant_ms = pick("h2d_quant_ms", h2d_quant_ms);
            kv_alloc_ms = pick("kv_alloc_ms", kv_alloc_ms);
            cudagraph_warmup_ms = pick("cudagraph_warmup_ms", cudagraph_warmup_ms);
            vision_load_ms = pick("vision_load_ms", vision_load_ms);
            if let Some(src) = st.get("load_source").and_then(Value::as_str) {
                if !src.is_empty() {
                    load_source = src.to_string();
                }
            }
        }

        let summary = LoadSummary {
            profile_id: target.id.clone(),
            profile_name: target.name.clone(),
            stop_old_ms,
            ple_ram_ms,
            pack_or_io_ms,
            h2d_quant_ms,
            kv_alloc_ms,
            cudagraph_warmup_ms,
            vision_load_ms,
            total_load_ms,
            load_source,
            ready_at_ms: now,
        };

        self.phase = "ready".to_string();
        self.running_profile = Some(target);
        self.pending_profile = None;
        self.transition = None;
        self.max_model_len = max_model_len;
        self.last_load_summary = Some(summary.clone());
        self.last_error = None;
        self.last_error_tail = None;
        self.failed_profile_id = None;
        self.failed_profile_name = None;
        summary
    }

    pub fn mark_failed(&mut self, err: String) {
        let failed_id = self
            .pending_profile
            .as_ref()
            .map(|p| p.id.clone())
            .or_else(|| self.transition.as_ref().map(|t| t.to_profile_id.clone()));
        let failed_name = self
            .pending_profile
            .as_ref()
            .map(|p| p.name.clone())
            .or_else(|| self.transition.as_ref().map(|t| t.to_profile_name.clone()));
        self.mark_failed_with_tail(err, None, failed_id, failed_name);
    }

    pub fn mark_failed_with_tail(
        &mut self,
        err: String,
        tail: Option<Vec<String>>,
        failed_profile_id: Option<String>,
        failed_profile_name: Option<String>,
    ) {
        self.phase = "failed".to_string();
        self.running_profile = None;
        self.pending_profile = None;
        self.transition = None;
        self.launch = None;
        self.active_pack_fingerprint = None;
        self.last_error = Some(err);
        self.last_error_tail = tail.filter(|v| !v.is_empty());
        self.failed_profile_id = failed_profile_id;
        self.failed_profile_name = failed_profile_name;
    }

    pub fn mark_stopped(&mut self) {
        self.phase = "stopped".to_string();
        self.running_profile = None;
        self.pending_profile = None;
        self.transition = None;
        self.launch = None;
        self.max_model_len = None;
        self.kv_pool_tokens = None;
        self.config_fingerprint = None;
        self.active_pack_fingerprint = None;
        self.last_error_tail = None;
        self.failed_profile_id = None;
        self.failed_profile_name = None;
    }

    pub fn to_runtime_snapshot(&self) -> RuntimeSnapshot {
        let media: Option<MediaLimits> = self
            .running_profile
            .as_ref()
            .map(|p| media_limits_for_rt_config(&p.rt_config));
        let modalities = media.as_ref().map(|m| {
            json!({
                "text": true,
                "image": m.allow_image,
                "video": m.allow_video,
                "audio": false,
            })
        });
        let thinking_config = self.running_profile.as_ref().map(|p| {
            let model_hint = if !p.rt_config.served_model_name.trim().is_empty() {
                p.rt_config.served_model_name.as_str()
            } else if !p.rt_config.model_path.trim().is_empty() {
                p.rt_config.model_path.as_str()
            } else {
                p.name.as_str()
            };
            thinking_config_for_model(&p.rt_config.arch, model_hint)
        });
        let debug_overrides_active = !sm75_core::tuning::scan_debug_env_overrides().is_empty();
        RuntimeSnapshot {
            phase: self.phase.clone(),
            profile: self.running_profile.as_ref().map(|p| p.id.clone()),
            running_profile: self.running_profile.clone(),
            served_model_name: self
                .running_profile
                .as_ref()
                .map(|p| p.rt_config.served_model_name.clone()),
            engine_runtime: "sm75-rt".to_string(),
            requested_runtime: "sm75-rt".to_string(),
            fallback_used: false,
            transition: self.transition.clone(),
            last_load_summary: self.last_load_summary.clone(),
            launch: self.launch.clone(),
            max_model_len: self.max_model_len,
            kv_pool_tokens: self.kv_pool_tokens,
            modalities,
            media_limits: media,
            thinking_config,
            config_fingerprint: self.config_fingerprint.clone(),
            debug_overrides_active,
            error: self.last_error.clone(),
            error_tail: self.last_error_tail.clone(),
            failed_profile_id: self.failed_profile_id.clone(),
            failed_profile_name: self.failed_profile_name.clone(),
            server_now_ms: now_ms(),
        }
    }

    pub fn to_runtime_json(&self) -> Value {
        serde_json::to_value(self.to_runtime_snapshot()).unwrap_or_else(|_| json!({}))
    }
}

fn normalize_stage_name(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ple_ram" | "ple" => "ple_ram".to_string(),
        "pack_or_io" | "pack_io" => "pack_or_io".to_string(),
        "h2d_quant" | "h2d" => "h2d_quant".to_string(),
        "weights" | "pack" | "safetensors" => "weights".to_string(),
        "kv_alloc" | "kv" | "cpu_kv" => "kv_alloc".to_string(),
        "cudagraph_warmup" | "cudagraph" | "warmup" => "cudagraph_warmup".to_string(),
        "vision_load" | "vision" | "vit" => "vision_load".to_string(),
        "waiting_http" => "waiting_http".to_string(),
        "ready" => "ready".to_string(),
        other => other.to_string(),
    }
}

fn canonical_ui_stage(stage: &str) -> &str {
    match stage {
        "pack_or_io" | "h2d_quant" => "weights",
        "cpu_offload_init" => "kv_alloc",
        "engine_ready" | "island_ready" => "vision_load",
        other => other,
    }
}

fn stage_rank(stage: &str) -> u8 {
    match canonical_ui_stage(stage) {
        "stopping_old" => 0,
        "draining_vram" => 1,
        "spawning" => 2,
        "ple_ram" => 3,
        "weights" => 4,
        "kv_alloc" => 5,
        "cudagraph_warmup" => 6,
        "vision_load" => 7,
        "waiting_http" => 8,
        "ready" => 9,
        _ => 2,
    }
}

fn next_stage_after_done(done_stage: &str) -> Option<&'static str> {
    match done_stage {
        "ple_ram" => Some("weights"),
        "pack_or_io" | "h2d_quant" | "weights" => Some("kv_alloc"),
        "kv_alloc" => Some("cudagraph_warmup"),
        "cudagraph_warmup" | "island_ready" | "engine_ready" => Some("vision_load"),
        "vision_load" => Some("waiting_http"),
        _ => None,
    }
}

/// Parse a stderr/stdout line containing `SM75_STAGE {...}` (Contract C-501).
pub fn parse_sm75_stage_line(line: &str) -> Option<Sm75StageEvent> {
    let idx = line.find("SM75_STAGE ")?;
    let json_part = line[idx + "SM75_STAGE ".len()..].trim();
    serde_json::from_str::<Sm75StageEvent>(json_part).ok()
}

pub fn parse_kv_pool_tokens_line(line: &str) -> Option<u64> {
    let marker = "GPU KV cache size: ";
    let start = line.find(marker)? + marker.len();
    let rest = &line[start..];
    let end = rest.find(" tokens")?;
    let digits: String = rest[..end].chars().filter(|c| c.is_ascii_digit()).collect();
    digits.parse::<u64>().ok()
}

/// Extract a 16-hex-char `.sm75pack` fingerprint from engine startup/commit logs
/// (matches `rank<N>-<16hex>.sm75pack`, `fingerprint=<16hex>`, or `fp=<16hex>`).
pub fn parse_pack_fingerprint_line(line: &str) -> Option<String> {
    for (pos, _) in line.match_indices(".sm75pack") {
        let bytes = line[..pos].as_bytes();
        if bytes.len() >= 16 {
            let cand = &bytes[bytes.len() - 16..];
            if cand.iter().all(|b| b.is_ascii_hexdigit()) {
                if let Ok(s) = std::str::from_utf8(cand) {
                    return Some(s.to_ascii_lowercase());
                }
            }
        }
    }
    for marker in ["fingerprint=", "fp="] {
        for (idx, _) in line.match_indices(marker) {
            let rest = &line[idx + marker.len()..];
            let token: String = rest
                .chars()
                .take_while(|c| c.is_ascii_hexdigit())
                .collect();
            if token.len() == 16 {
                return Some(token.to_ascii_lowercase());
            }
        }
    }
    None
}

struct ActiveProcesses {
    engine_child: Option<Child>,
    pstate_child: Option<Child>,
    engine_id: Option<String>,
}

pub struct EngineSupervisor {
    cfg: ConsoleConfig,
    db: Arc<Db>,
    sse: Arc<SseHub>,
    hw: Arc<HardwareMonitor>,
    http: reqwest::Client,
    state: Arc<RwLock<LoadStateMachine>>,
    procs: AsyncMutex<ActiveProcesses>,
    switch_lock: AsyncMutex<()>,
    ready_notify: Arc<Notify>,
}

impl EngineSupervisor {
    pub fn new(
        cfg: ConsoleConfig,
        db: Arc<Db>,
        sse: Arc<SseHub>,
        hw: Arc<HardwareMonitor>,
    ) -> Self {
        let mut sm = LoadStateMachine::default();
        if let Ok(Some(saved)) = db.get_kv("last_load_summary") {
            if let Ok(summary) = serde_json::from_value::<LoadSummary>(saved) {
                sm.last_load_summary = Some(summary);
            }
        }
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap_or_default();
        Self {
            cfg,
            db,
            sse,
            hw,
            http,
            state: Arc::new(RwLock::new(sm)),
            procs: AsyncMutex::new(ActiveProcesses {
                engine_child: None,
                pstate_child: None,
                engine_id: None,
            }),
            switch_lock: AsyncMutex::new(()),
            ready_notify: Arc::new(Notify::new()),
        }
    }

    pub fn runtime_snapshot(&self) -> Value {
        self.state.read().to_runtime_json()
    }

    pub fn active_profile(&self) -> Option<ProfileRecord> {
        self.state.read().running_profile.clone()
    }

    pub fn effective_profile(&self) -> Option<ProfileRecord> {
        let st = self.state.read();
        st.running_profile
            .clone()
            .or_else(|| st.pending_profile.clone())
    }

    pub fn is_busy_transitioning(&self) -> bool {
        let st = self.state.read();
        st.transition.is_some() || !matches!(st.phase.as_str(), "ready" | "stopped" | "failed")
    }

    pub fn active_pack_fingerprint(&self) -> Option<String> {
        self.state.read().active_pack_fingerprint.clone()
    }

    pub fn phase(&self) -> String {
        self.state.read().phase.clone()
    }

    pub fn profile_status(&self, profile_id: &str) -> Value {
        let st = self.state.read();
        let active = st
            .running_profile
            .as_ref()
            .map(|p| p.id == profile_id)
            .unwrap_or(false)
            || st
                .transition
                .as_ref()
                .map(|t| t.to_profile_id == profile_id)
                .unwrap_or(false);
        json!({
            "running": active && st.phase != "stopped" && st.phase != "failed",
            "name": profile_id,
            "phase": if active { st.phase.as_str() } else { "stopped" },
            "backend": "in-container",
            "engineRuntime": if active { Some("sm75-rt") } else { None },
            "fallbackUsed": false,
            "fallbackReason": Value::Null,
        })
    }

    fn emit_runtime(&self) {
        let snap = self.state.read().to_runtime_json();
        self.sse.emit_runtime(snap);
    }

    pub async fn stop_current(&self) -> AppResult<()> {
        let _guard = self.switch_lock.lock().await;
        self.stop_inner().await;
        self.state.write().mark_stopped();
        self.emit_runtime();
        Ok(())
    }

    async fn stop_inner(&self) -> f64 {
        let t0 = Instant::now();
        let mut procs = self.procs.lock().await;
        let mut ps_opt = procs.pstate_child.take();
        let mut engine_opt = procs.engine_child.take();
        // Send SIGTERM to BOTH pstate_child and engine_child in parallel before waiting on either.
        let ps_alive = ps_opt.as_mut().map(signal_child_term).unwrap_or(false);
        let engine_alive = engine_opt.as_mut().map(signal_child_term).unwrap_or(false);
        tokio::join!(
            async {
                if ps_alive {
                    if let Some(mut ps) = ps_opt {
                        wait_or_kill_child(&mut ps, Duration::from_secs(5)).await;
                    }
                }
            },
            async {
                if engine_alive {
                    if let Some(mut child) = engine_opt {
                        wait_or_kill_child(&mut child, Duration::from_secs(15)).await;
                    }
                }
            }
        );
        let _ = fs::remove_file("/tmp/pstate-state.json");
        procs.engine_id = None;
        t0.elapsed().as_secs_f64() * 1000.0
    }

    /// Non-destructive pre-flight gate executed BEFORE `202 Accepted` and BEFORE tearing down
    /// any currently healthy running engine. Validates binary, config syntax, model/draft paths,
    /// writable SSD dir, and live visible GPU count + requested `CUDA_VISIBLE_DEVICES` indices.
    pub async fn preflight_apply(&self, profile: &ProfileRecord) -> AppResult<HardwareTopologyProfile> {
        if self.switch_lock.try_lock().is_err() {
            return Err(AppError::Conflict(
                "已有模型正在切换或加载中，请等待当前操作完成".to_string(),
            ));
        }
        self.preflight_validate_inner(profile).await
    }

    async fn preflight_validate_inner(
        &self,
        profile: &ProfileRecord,
    ) -> AppResult<HardwareTopologyProfile> {
        let rt_bin = &self.cfg.rt_bin;
        if !rt_bin.exists() {
            return Err(AppError::ServiceUnavailable(format!(
                "未找到 sm75-rt 二进制文件: {}",
                rt_bin.display()
            )));
        }
        let _ = rt_config_to_launch_plan(&profile.rt_config, rt_bin, self.cfg.engine_port, "")?;
        validate_profile_preflight_paths(&profile.rt_config)?;

        let required_gpus = (profile.rt_config.tp * profile.rt_config.dp).max(1);
        let snap = self.hw.sample(false, true).await;
        if snap.available {
            let live_indices: Vec<u32> = snap.gpus.iter().map(|g| g.index).collect();
            validate_live_gpu_topology(
                &live_indices,
                required_gpus,
                &profile.rt_config.cuda_visible_devices,
            )?;
        }

        let live_hw = self
            .probe_live_hardware_profile(&profile.rt_config.cuda_visible_devices)
            .await;
        if snap.available && live_hw.visible_gpus > 0 && live_hw.visible_gpus < required_gpus {
            return Err(AppError::ServiceUnavailable(format!(
                "GPU 拓扑校验失败：配置需要 {required_gpus} 张 GPU (tp={} × dp={})，但当前运行时仅可见 {} 张健康 GPU — 请检查 dmesg / nvidia-smi 是否发生 Xid 掉卡",
                profile.rt_config.tp, profile.rt_config.dp, live_hw.visible_gpus
            )));
        }
        Ok(live_hw)
    }

    /// Probe live hardware profile via `sm75-rt doctor --json --skip-p2p` (falling back to live
    /// `HardwareMonitor` + `HostTopology::detect_host_only`) without ever fabricating or
    /// upward-clamping `visible_gpus`.
    async fn probe_live_hardware_profile(
        &self,
        cuda_visible_devices: &str,
    ) -> HardwareTopologyProfile {
        let cvd = cuda_visible_devices.trim();
        let mut cmd = Command::new(&self.cfg.rt_bin);
        cmd.args(["doctor", "--json", "--skip-p2p"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        scrub_control_plane_env(&mut cmd);
        if !cvd.is_empty() {
            cmd.env("CUDA_VISIBLE_DEVICES", cvd);
        }
        if let Ok(Ok(out)) = tokio::time::timeout(Duration::from_secs(6), cmd.output()).await {
            if let Ok(val) = serde_json::from_slice::<Value>(&out.stdout) {
                if let Some(hw_val) = val.get("hardware_topology_profile") {
                    if let Ok(prof) =
                        serde_json::from_value::<HardwareTopologyProfile>(hw_val.clone())
                    {
                        if prof.visible_gpus > 0 && prof.per_gpu_vram_bytes > 0 {
                            return prof;
                        }
                    }
                }
            }
        }
        let snap = self.hw.sample(false, false).await;
        if snap.available && !snap.gpus.is_empty() {
            let min_mib = snap
                .gpus
                .iter()
                .filter_map(|g| g.total_mib)
                .map(|m| m.round() as u64)
                .filter(|&m| m > 0)
                .min();
            let switch_mesh = snap
                .p2p_matrix
                .as_ref()
                .map(|m| m.switch_full_mesh)
                .unwrap_or(false);
            let visible_count = match parse_visible_gpu_set(cvd) {
                Some(ref set) => snap
                    .gpus
                    .iter()
                    .filter(|g| set.contains(&g.index))
                    .count() as u32,
                None => snap.gpus.len() as u32,
            };
            let mut hw =
                hardware_profile_from_summary(visible_count, min_mib, switch_mesh, None);
            let topo = HostTopology::detect_host_only((!cvd.is_empty()).then_some(cvd));
            hw.num_sms = topo.min_sm_count();
            hw.host_ram_bytes = topo.cgroup_mem.effective_ram_bytes;
            hw.dual_root_complex = topo.dual_root_complex;
            return hw;
        }
        let topo = HostTopology::detect_host_only((!cvd.is_empty()).then_some(cvd));
        HardwareTopologyProfile::from_host_topology(&topo)
    }

    /// Full real-time model load/switch state machine (C-501 & C-506).
    pub async fn apply_profile(&self, profile: ProfileRecord) -> AppResult<Value> {
        let _guard = self.switch_lock.lock().await;

        // Run non-destructive preflight BEFORE touching any currently healthy running engine!
        let live_hw = self.preflight_validate_inner(&profile).await?;

        let rt_bin = &self.cfg.rt_bin;
        let api_key = self.db.get_engine_api_key()?;
        let mut effective_rt_cfg = profile.rt_config.clone();
        // Propagate global pack_cache_max_gb / Auto quota cleanly via CLI flag
        // (0 = unlimited only; Auto computes concrete GiB so `sm75-rt` enforces pre-write quota too).
        if effective_rt_cfg.pack_cache_max_gb == 0 {
            if let Ok(settings) = self.db.get_settings(&self.cfg.root_dir) {
                let quota_mode_str = settings.normalized_quota_mode();
                let mode = sm75_core::config::PackCacheQuotaMode::from_legacy_gb(
                    settings.pack_cache_max_gb,
                    Some(&quota_mode_str),
                );
                let (free_bytes, existing_pack_bytes) =
                    if mode == sm75_core::config::PackCacheQuotaMode::Auto {
                        let cache_dir = {
                            let trimmed = effective_rt_cfg.pack_cache_dir.trim();
                            if !trimmed.is_empty() {
                                PathBuf::from(trimmed)
                            } else if let Some(env_dir) = std::env::var("SM75_PACK_CACHE_DIR")
                                .ok()
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty())
                            {
                                PathBuf::from(env_dir)
                            } else {
                                PathBuf::from(DEFAULT_PACK_CACHE_DIR)
                            }
                        };
                        let existing =
                            sm75_loader::inspect_pack_cache_directory(&cache_dir).total_pack_bytes;
                        (mount_free_bytes_for_dir(&cache_dir), existing)
                    } else {
                        (None, 0)
                    };
                effective_rt_cfg.pack_cache_max_gb = resolve_supervisor_pack_cache_max_gb(
                    &quota_mode_str,
                    settings.pack_cache_max_gb,
                    free_bytes,
                    existing_pack_bytes,
                );
            }
        }
        let plan = rt_config_to_launch_plan_with_hw(
            &effective_rt_cfg,
            &live_hw,
            rt_bin,
            self.cfg.engine_port,
            &api_key,
        )?;

        let prev_id = self.procs.lock().await.engine_id.clone();
        self.state
            .write()
            .begin_switch(prev_id.clone(), &profile, now_ms());
        self.emit_runtime();

        // 1. Stop previous engine if running
        if prev_id.is_some() {
            let stop_ms = self.stop_inner().await;
            self.state.write().record_stop_old_done(stop_ms, now_ms());

            // 2. Drain VRAM ONLY on GPUs assigned to this profile (`cuda_visible_devices`),
            //    so unrelated GPUs on multi-tenant hosts never block startup!
            self.state.write().set_stage("draining_vram", now_ms());
            self.emit_runtime();
            let target_gpu_indices = parse_visible_gpu_set(&effective_rt_cfg.cuda_visible_devices);
            let drain_deadline = Instant::now() + Duration::from_secs(10);
            while Instant::now() < drain_deadline {
                let hw = self.hw.sample(false, true).await;
                if !hw.available || hw.gpus.is_empty() {
                    break;
                }
                let max_used = hw
                    .gpus
                    .iter()
                    .filter(|g| match target_gpu_indices {
                        Some(ref set) => set.contains(&g.index),
                        None => true,
                    })
                    .filter_map(|g| g.used_mib)
                    .fold(0.0f64, f64::max);
                if max_used < 1000.0 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
        }

        // 3. Spawning phase
        self.state.write().set_stage("spawning", now_ms());
        self.emit_runtime();

        // Optional P-State supervisor
        let mut pstate_child = None;
        if profile.rt_config.power_mode == "pstate"
            && find_nvapi_lib().is_some()
            && Path::new("/opt/vllm-sm75/pstate-supervisor.sh").exists()
        {
            let target_gpus = if !profile.rt_config.cuda_visible_devices.is_empty() {
                profile.rt_config.cuda_visible_devices.clone()
            } else {
                let ws = profile.rt_config.tp * profile.rt_config.dp;
                (0..ws)
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            };
            let idle_secs = if profile.rt_config.pstate_idle_secs == 0 {
                DEFAULT_PSTATE_IDLE_SECS
            } else {
                profile.rt_config.pstate_idle_secs
            };
            let mut pcmd = Command::new("bash");
            pcmd.arg("/opt/vllm-sm75/pstate-supervisor.sh")
                .env("PSTATE_GPUS", target_gpus)
                .env("PSTATE_IDLE_TIMEOUT", idle_secs.to_string())
                .env("PSTATE_UTIL", "5")
                .env("PSTATE_CONFIRM", "0")
                .env("PSTATE_LOW", "8")
                .env("PSTATE_HIGH", "16")
                .env("PSTATE_POLL", "5")
                .env(
                    "PSTATE_METRICS_URL",
                    format!("{}/metrics", self.cfg.engine_base_url()),
                )
                .env_remove("VLLM_API_KEY")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            #[cfg(unix)]
            pcmd.process_group(0);
            if let Ok(ch) = pcmd.spawn() {
                pstate_child = Some(ch);
            }
        }

        // Prepare log file `<root>/logs/<profile_id>.log` with private permissions (0700/0600)
        let logs_dir = self.cfg.logs_dir();
        let _ = fs::create_dir_all(&logs_dir);
        set_private_dir_perms(&logs_dir);
        let log_path = logs_dir.join(format!("{}.log", profile.id));
        let _ = open_private_append(&log_path);

        let mut cmd = Command::new(&plan.bin);
        scrub_control_plane_env(&mut cmd);
        cmd.args(&plan.args)
            .envs(&plan.env)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        cmd.process_group(0);

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                if let Some(mut ps) = pstate_child {
                    terminate_child(&mut ps, Duration::from_secs(3)).await;
                }
                let msg = format!("启动 sm75-rt 失败: {e}");
                self.state.write().mark_failed_with_tail(
                    msg.clone(),
                    None,
                    Some(profile.id.clone()),
                    Some(profile.name.clone()),
                );
                self.emit_runtime();
                return Err(AppError::Internal(msg));
            }
        };

        let pid = child.id();
        {
            let mut st = self.state.write();
            st.config_fingerprint = Some(plan.config_fingerprint.clone());
            st.launch = Some(LaunchInfo {
                started_at_ms: now_ms(),
                pid,
                engine_runtime: "sm75-rt".to_string(),
                command: plan.display_command.clone(),
            });
        }

        // Spawn log stream readers parsing `SM75_STAGE` in real time, updating the startup
        // heartbeat, and capturing a bounded 64-line stderr/stdout ring for early-exit diagnostics.
        let last_progress_ms = Arc::new(AtomicI64::new(now_ms()));
        let captured_log_ring = Arc::new(SyncMutex::new(VecDeque::<String>::with_capacity(
            STDERR_RING_CAPACITY,
        )));
        let mut stdout_reader_handle = child.stdout.take().map(|stdout| {
            spawn_log_reader(
                stdout,
                log_path.clone(),
                Arc::clone(&self.state),
                Arc::clone(&self.sse),
                Arc::clone(&self.ready_notify),
                Arc::clone(&last_progress_ms),
                Arc::clone(&captured_log_ring),
            )
        });
        let mut stderr_reader_handle = child.stderr.take().map(|stderr| {
            spawn_log_reader(
                stderr,
                log_path.clone(),
                Arc::clone(&self.state),
                Arc::clone(&self.sse),
                Arc::clone(&self.ready_notify),
                Arc::clone(&last_progress_ms),
                Arc::clone(&captured_log_ring),
            )
        });

        {
            let mut procs = self.procs.lock().await;
            procs.engine_child = Some(child);
            procs.pstate_child = pstate_child;
            procs.engine_id = Some(profile.id.clone());
        }

        // Keep `spawning` active until the first `SM75_STAGE` event arrives from `sm75-rt`
        // (`ple_ram` -> `weights` -> `kv_alloc` -> `cudagraph_warmup` -> `vision_load` -> `waiting_http`).
        self.emit_runtime();

        // 4. Phase-aware startup heartbeat + 250ms `/health` probe with instant wake on `SM75_STAGE ready`.
        //    Extends timeout while `.sm75pack` build/load/CUDA-graph log output is actively progressing,
        //    while failing fast on hung (180s zero progress) or crashed processes (hard ceiling 1200s).
        let health_url = format!("{}/health", self.cfg.engine_base_url());
        let models_url = format!("{}/v1/models", self.cfg.engine_base_url());
        let boot_start = Instant::now();
        let hard_deadline = boot_start + Duration::from_secs(STARTUP_MAX_TOTAL_SECS);
        let mut timeout_reason: Option<String> = None;

        while Instant::now() < hard_deadline {
            // Check if process crashed prematurely
            let early_exit = {
                let mut procs = self.procs.lock().await;
                let exited = if let Some(ref mut ch) = procs.engine_child {
                    ch.try_wait().ok().flatten()
                } else {
                    None
                };
                if let Some(exit_status) = exited {
                    procs.engine_child = None;
                    procs.engine_id = None;
                    if let Some(mut ps) = procs.pstate_child.take() {
                        terminate_child(&mut ps, Duration::from_secs(3)).await;
                    }
                    Some(exit_status)
                } else {
                    None
                }
            };
            if let Some(exit_status) = early_exit {
                // Wait up to 500 ms for stdout/stderr readers to drain buffered error lines
                // before synthesizing the diagnostic message.
                let drain_timeout = Duration::from_millis(EARLY_EXIT_LOG_DRAIN_MS);
                if let Some(h) = stderr_reader_handle.take() {
                    let _ = tokio::time::timeout(drain_timeout, h).await;
                }
                if let Some(h) = stdout_reader_handle.take() {
                    let _ = tokio::time::timeout(drain_timeout, h).await;
                }
                let mut tail_lines: Vec<String> = captured_log_ring.lock().iter().cloned().collect();
                if tail_lines.is_empty() {
                    tail_lines = read_log_file_tail(&log_path, STDERR_RING_CAPACITY);
                }
                let msg = format_early_exit_error(&exit_status.to_string(), &tail_lines);
                self.state.write().mark_failed_with_tail(
                    msg.clone(),
                    Some(tail_lines),
                    Some(profile.id.clone()),
                    Some(profile.name.clone()),
                );
                self.emit_runtime();
                return Err(AppError::ServiceUnavailable(msg));
            }

            let idle_ms = now_ms().saturating_sub(last_progress_ms.load(Ordering::Relaxed));
            if idle_ms > STARTUP_IDLE_HANG_SECS * 1000 {
                let stage = self
                    .state
                    .read()
                    .transition
                    .as_ref()
                    .map(|t| t.current_stage.clone())
                    .unwrap_or_else(|| "spawning".to_string());
                timeout_reason = Some(format!(
                    "sm75-rt 在阶段 '{stage}' 持续 {}s 无日志进展，判定为启动卡死",
                    idle_ms / 1000
                ));
                break;
            }

            let mut req = self.http.get(&health_url);
            if !api_key.is_empty() {
                req = req.bearer_auth(&api_key);
            }
            if let Ok(resp) = req.send().await {
                if resp.status().is_success() {
                    if let Ok(hjson) = resp.json::<Value>().await {
                        let ready = hjson
                            .get("ready")
                            .and_then(Value::as_bool)
                            .unwrap_or(true);
                        if ready {
                            let startup_timings = hjson.get("startup_timings");
                            let max_len = self
                                .fetch_max_model_len(&models_url, &api_key)
                                .await;
                            let summary = self.state.write().mark_ready(
                                profile.clone(),
                                startup_timings,
                                max_len,
                                now_ms(),
                            );
                            if let Ok(val) = serde_json::to_value(&summary) {
                                let _ = self.db.set_kv("last_load_summary", &val);
                            }
                            self.emit_runtime();
                            return Ok(self.runtime_snapshot());
                        }
                    }
                }
            }

            tokio::select! {
                _ = tokio::time::sleep(Duration::from_millis(250)) => {}
                _ = self.ready_notify.notified() => {}
            }
        }

        // Timed out (idle hang or hard ceiling reached)
        self.stop_inner().await;
        let tail_lines: Vec<String> = captured_log_ring.lock().iter().cloned().collect();
        let msg = timeout_reason.unwrap_or_else(|| {
            format!("sm75-rt 启动就绪探针超过最大上限 ({STARTUP_MAX_TOTAL_SECS}s)")
        });
        self.state.write().mark_failed_with_tail(
            msg.clone(),
            Some(tail_lines),
            Some(profile.id.clone()),
            Some(profile.name.clone()),
        );
        self.emit_runtime();
        Err(AppError::ServiceUnavailable(msg))
    }

    async fn fetch_max_model_len(&self, models_url: &str, api_key: &str) -> Option<u64> {
        let mut req = self.http.get(models_url);
        if !api_key.is_empty() {
            req = req.bearer_auth(api_key);
        }
        let resp = req.send().await.ok()?;
        let val = resp.json::<Value>().await.ok()?;
        val.get("data")?
            .as_array()?
            .first()?
            .get("max_model_len")?
            .as_u64()
    }

    pub fn read_logs(&self, profile_id: Option<&str>, offset: u64) -> AppResult<Value> {
        let target_id = profile_id
            .map(str::to_string)
            .or_else(|| self.state.read().running_profile.as_ref().map(|p| p.id.clone()))
            .or_else(|| {
                self.state
                    .read()
                    .transition
                    .as_ref()
                    .map(|t| t.to_profile_id.clone())
            })
            .or_else(|| self.state.read().failed_profile_id.clone())
            .unwrap_or_default();
        if target_id.is_empty() {
            return Ok(json!({ "text": "", "offset": 0, "size": 0, "reset": true }));
        }
        crate::config::validate_profile_id(&target_id)?;

        let primary = self.cfg.logs_dir().join(format!("{target_id}.log"));
        let legacy = self.cfg.root_dir.join(format!("{target_id}.log"));
        let path = if primary.exists() { primary } else { legacy };
        if !path.exists() {
            return Ok(json!({ "text": "", "offset": 0, "size": 0, "reset": true }));
        }
        let mut file = fs::File::open(&path)
            .map_err(|e| AppError::Internal(format!("打开日志文件失败: {e}")))?;
        let size = file
            .metadata()
            .map(|m| m.len())
            .unwrap_or(0);
        let cap: u64 = 8 * 1024 * 1024;
        let reset = offset == 0 || offset > size;
        let start = if reset {
            size.saturating_sub(cap)
        } else {
            offset.max(size.saturating_sub(cap))
        };
        let len = (size.saturating_sub(start)) as usize;
        if len == 0 {
            return Ok(json!({ "text": "", "offset": size, "size": size, "reset": false }));
        }
        let _ = file.seek(SeekFrom::Start(start));
        let mut buf = vec![0u8; len];
        let n = file.read(&mut buf).unwrap_or(0);
        buf.truncate(n);
        let text = String::from_utf8_lossy(&buf).to_string();
        Ok(json!({
            "profileId": target_id,
            "text": text,
            "offset": start + (n as u64),
            "size": size,
            "reset": reset,
        }))
    }
}

fn open_private_append(path: &Path) -> std::io::Result<fs::File> {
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

fn parse_visible_gpu_set(cuda_visible_devices: &str) -> Option<HashSet<u32>> {
    let trimmed = cuda_visible_devices.trim();
    if trimmed.is_empty() {
        return None;
    }
    let set: HashSet<u32> = trimmed
        .split(',')
        .filter_map(|s| s.trim().parse::<u32>().ok())
        .collect();
    if set.is_empty() {
        None
    } else {
        Some(set)
    }
}

/// Returns `true` for control-plane / console / DSH environment variables that MUST be
/// scrubbed when spawning `sm75-rt` so the engine runs in a sterile child environment.
pub fn is_scrubbed_control_plane_env(key: &str) -> bool {
    key.starts_with("SM75_CONSOLE_")
        || key.starts_with("SM75_DSH_")
        || key.starts_with("SM75_SESSION_")
        || matches!(
            key,
            "SM75_TRUSTED_PROXIES"
                | "SM75_CONTAINER_IP"
                | "SM75_ENGINE_PORT"
                | "SM75_ENGINE_KEY"
                | "SM75_WORKBENCH_CONTROL_KEY"
        )
}

fn scrub_control_plane_env(cmd: &mut Command) {
    for (k, _) in std::env::vars() {
        if is_scrubbed_control_plane_env(&k) {
            cmd.env_remove(&k);
        }
    }
}

/// Validate model path, required draft model path (`dflash2`/`dspark`), and optional SSD cache
/// directory BEFORE tearing down any currently running healthy engine.
pub fn validate_profile_preflight_paths(cfg: &crate::rt_schema::RtConfig) -> AppResult<()> {
    let model_dir = cfg.model_path.trim();
    if model_dir.is_empty() {
        return Err(AppError::BadRequest("缺少模型路径 model_path".to_string()));
    }
    let mp = Path::new(model_dir);
    if !mp.is_dir() || !mp.join("config.json").is_file() {
        return Err(AppError::BadRequest(format!(
            "主模型目录不存在或缺少 config.json: {model_dir}"
        )));
    }

    let spec = cfg.spec_method.trim().to_ascii_lowercase();
    if matches!(spec.as_str(), "dflash" | "dflash2" | "dspark") {
        let draft = cfg.draft_model.trim();
        let label = if spec == "dspark" { "DSpark" } else { "DFlash2" };
        if draft.is_empty() {
            return Err(AppError::BadRequest(format!(
                "已选择 {label} 投机解码但未配置草稿模型目录，请指定草稿模型路径或改用 MTP"
            )));
        }
        let dp = Path::new(draft);
        if !dp.is_dir() || !dp.join("config.json").is_file() {
            return Err(AppError::BadRequest(format!(
                "{label} 草稿模型目录不存在或缺少 config.json: {draft}"
            )));
        }
    }

    if cfg.is_ssd_cache_enabled() {
        let ssd_dir = cfg.ssd_cache_dir.trim();
        if !ssd_dir.is_empty() {
            let sp = Path::new(ssd_dir);
            let mut probe = sp.to_path_buf();
            while !probe.exists() {
                match probe.parent() {
                    Some(parent) if !parent.as_os_str().is_empty() => probe = parent.to_path_buf(),
                    _ => break,
                }
            }
            if !probe.is_dir() {
                return Err(AppError::BadRequest(format!(
                    "SSD 缓存目录不可用或父目录不存在: {ssd_dir}"
                )));
            }
        }
    }
    Ok(())
}

/// Validate live visible NVIDIA GPU indices against required `tp * dp` and explicit
/// `CUDA_VISIBLE_DEVICES`. Fails with actionable missing-GPU diagnostics (e.g. Xid drop).
pub fn validate_live_gpu_topology(
    live_gpu_indices: &[u32],
    required_gpus: u32,
    cuda_visible_devices: &str,
) -> AppResult<()> {
    let live_set: HashSet<u32> = live_gpu_indices.iter().copied().collect();
    if let Some(requested_set) = parse_visible_gpu_set(cuda_visible_devices) {
        let mut requested: Vec<u32> = requested_set.into_iter().collect();
        requested.sort_unstable();
        let missing: Vec<u32> = requested
            .iter()
            .copied()
            .filter(|idx| !live_set.contains(idx))
            .collect();
        if !missing.is_empty() {
            let missing_str = missing
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let req_str = requested
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(",");
            return Err(AppError::ServiceUnavailable(format!(
                "GPU 拓扑校验失败：配置需要 {} 张卡 (CUDA_VISIBLE_DEVICES={req_str})，当前仅检测到 {} 张健康 GPU，缺失 GPU [{missing_str}] — 疑似发生 Xid 掉卡，请检查 dmesg / nvidia-smi",
                required_gpus.max(requested.len() as u32),
                live_gpu_indices.len()
            )));
        }
        if (requested.len() as u32) < required_gpus {
            return Err(AppError::BadRequest(format!(
                "CUDA_VISIBLE_DEVICES 仅指定了 {} 张卡，少于配置所需的 {required_gpus} 张卡",
                requested.len()
            )));
        }
    } else if (live_gpu_indices.len() as u32) < required_gpus {
        return Err(AppError::ServiceUnavailable(format!(
            "GPU 拓扑校验失败：配置需要 {required_gpus} 张 GPU，当前仅检测到 {} 张健康 GPU — 疑似发生 Xid 掉卡，请检查 dmesg / nvidia-smi",
            live_gpu_indices.len()
        )));
    }
    Ok(())
}

fn is_high_priority_error_line(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    line.contains("ERROR")
        || lower.contains("configuration error")
        || lower.contains("error:")
        || lower.contains("cuda error")
        || lower.contains("fatal cuda")
        || lower.contains("nccl")
        || lower.contains("xid")
        || lower.contains("out of memory")
        || lower.contains("oom")
        || (lower.contains("requires ") && lower.contains(" gpu"))
        || lower.contains("--draft-model is required")
        || lower.contains("failed")
        || lower.contains("panic")
}

/// Extract the most actionable root-cause error line from captured `sm75-rt` stderr/stdout.
pub fn extract_root_cause_error(lines: &[String]) -> Option<String> {
    if let Some(hit) = lines
        .iter()
        .rev()
        .find(|l| !l.trim().is_empty() && is_high_priority_error_line(l))
    {
        return Some(hit.trim().chars().take(360).collect());
    }
    lines
        .iter()
        .rev()
        .find(|l| !l.trim().is_empty())
        .map(|l| l.trim().chars().take(360).collect())
}

pub fn format_early_exit_error(exit_status: &str, tail_lines: &[String]) -> String {
    match extract_root_cause_error(tail_lines) {
        Some(cause) => format!("sm75-rt 启动失败 ({exit_status}): {cause}"),
        None => format!("sm75-rt 在就绪前退出 (status={exit_status})"),
    }
}

fn read_log_file_tail(path: &Path, max_lines: usize) -> Vec<String> {
    let Ok(mut file) = fs::File::open(path) else {
        return Vec::new();
    };
    let size = file.metadata().map(|m| m.len()).unwrap_or(0);
    let cap: u64 = 64 * 1024;
    let start = size.saturating_sub(cap);
    if file.seek(SeekFrom::Start(start)).is_err() {
        return Vec::new();
    }
    let mut buf = Vec::new();
    if file.read_to_end(&mut buf).is_err() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&buf);
    let all: Vec<String> = text
        .lines()
        .map(|l| l.trim_end().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    if all.len() > max_lines {
        all[all.len() - max_lines..].to_vec()
    } else {
        all
    }
}

fn spawn_log_reader<R>(
    stream: R,
    log_path: PathBuf,
    state: Arc<RwLock<LoadStateMachine>>,
    sse: Arc<SseHub>,
    ready_notify: Arc<Notify>,
    last_progress_ms: Arc<AtomicI64>,
    captured_ring: Arc<SyncMutex<VecDeque<String>>>,
) -> tokio::task::JoinHandle<()>
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        while let Ok(n) = reader.read_line(&mut line).await {
            if n == 0 {
                break;
            }
            last_progress_ms.store(now_ms(), Ordering::Relaxed);
            if let Ok(mut file) = open_private_append(&log_path) {
                let _ = file.write_all(line.as_bytes());
            }
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.contains("SM75_STAGE ") {
                let mut ring = captured_ring.lock();
                if ring.len() >= STDERR_RING_CAPACITY {
                    ring.pop_front();
                }
                ring.push_back(trimmed.chars().take(512).collect());
            }
            if let Some(ev) = parse_sm75_stage_line(&line) {
                let is_ready = {
                    let mut st = state.write();
                    st.apply_stage_event(&ev, now_ms())
                };
                let snap = state.read().to_runtime_json();
                sse.emit_runtime(snap);
                if is_ready {
                    ready_notify.notify_waiters();
                }
            }
            if let Some(kv_tokens) = parse_kv_pool_tokens_line(&line) {
                state.write().kv_pool_tokens = Some(kv_tokens);
            }
            if let Some(fp) = parse_pack_fingerprint_line(&line) {
                state.write().active_pack_fingerprint = Some(fp);
            }
            line.clear();
        }
    })
}

fn mount_free_bytes_for_dir(dir: &Path) -> Option<u64> {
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

fn resolve_supervisor_pack_cache_max_gb(
    quota_mode: &str,
    settings_max_gb: u32,
    mount_free_bytes: Option<u64>,
    existing_pack_bytes: u64,
) -> u32 {
    const GIB: u64 = 1024 * 1024 * 1024;
    let mode = sm75_core::config::PackCacheQuotaMode::from_legacy_gb(
        settings_max_gb,
        Some(quota_mode),
    );
    match mode {
        sm75_core::config::PackCacheQuotaMode::Manual => settings_max_gb,
        sm75_core::config::PackCacheQuotaMode::Unlimited => 0,
        sm75_core::config::PackCacheQuotaMode::Auto => {
            let bytes = match mount_free_bytes {
                Some(free) => sm75_core::config::resolve_pack_cache_quota_bytes(
                    sm75_core::config::PackCacheQuotaMode::Auto,
                    0,
                    free,
                    existing_pack_bytes,
                ),
                None if existing_pack_bytes > 0 => {
                    sm75_core::config::resolve_pack_cache_quota_bytes(
                        sm75_core::config::PackCacheQuotaMode::Auto,
                        0,
                        0,
                        existing_pack_bytes,
                    )
                }
                None => sm75_core::config::DEFAULT_AUTO_PACK_CACHE_MAX_BYTES,
            };
            if bytes == 0 {
                1
            } else {
                ((bytes / GIB).max(1)).min(u32::MAX as u64) as u32
            }
        }
    }
}

fn signal_child_term(child: &mut Child) -> bool {
    if let Ok(Some(_)) = child.try_wait() {
        return false;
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
    true
}

async fn wait_or_kill_child(child: &mut Child, grace: Duration) {
    if tokio::time::timeout(grace, child.wait()).await.is_err() {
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

async fn terminate_child(child: &mut Child, grace: Duration) {
    if signal_child_term(child) {
        wait_or_kill_child(child, grace).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt_schema::RtConfig;

    fn sample_profile(id: &str, arch: &str, served_model_name: &str) -> ProfileRecord {
        let mut rt_config = RtConfig::default();
        rt_config.arch = arch.to_string();
        rt_config.served_model_name = served_model_name.to_string();
        ProfileRecord {
            id: id.to_string(),
            name: served_model_name.to_string(),
            is_builtin: true,
            is_personal: false,
            owner_id: None,
            model_family: arch.to_string(),
            format: "nvfp4".to_string(),
            engine_runtime: "sm75-rt".to_string(),
            rt_config,
            updated_at: 0,
        }
    }

    #[test]
    fn test_thinking_config_for_model_specs() {
        let q4 = thinking_config_for_model("qwen4", "Qwen4-35B-A3B-NVFP4");
        assert!(q4.supported);
        assert_eq!(q4.default_effort, "high");
        assert_eq!(q4.efforts, vec!["off", "low", "high", "xhigh"]);
        assert!(!q4.supports_budget);
        assert!(q4.thinking_budgets.is_none());

        // Matches by model name even if arch is generic
        let q4_by_name = thinking_config_for_model("", "My-Qwen4-Custom");
        assert_eq!(q4_by_name, q4);

        let muse = thinking_config_for_model("muse_glimmer", "Muse-Glimmer-1.5-30B-NVFP4");
        assert!(muse.supported);
        assert_eq!(muse.default_effort, "xhigh");
        assert_eq!(muse.efforts, vec!["off", "low", "medium", "high", "xhigh"]);
        assert!(!muse.supports_budget);
        assert!(muse.thinking_budgets.is_none());

        let glimmer_by_name = thinking_config_for_model("", "Glimmer-30B");
        assert_eq!(glimmer_by_name, muse);

        let q38 = thinking_config_for_model("qwen38", "Qwen3.8-27B-NVFP4");
        assert!(q38.supported);
        assert_eq!(q38.default_effort, "high");
        assert_eq!(q38.efforts, vec!["off", "low", "medium", "high"]);
        assert!(q38.supports_budget);
        let budgets = q38.thinking_budgets.as_ref().expect("qwen38 budgets");
        assert_eq!(budgets.get("low"), Some(&1024));
        assert_eq!(budgets.get("medium"), Some(&4096));
        assert_eq!(budgets.get("high"), Some(&16384));
        assert_eq!(budgets.len(), 3);

        // Unknown model falls back to standard budget-capable profile
        let other = thinking_config_for_model("other", "Custom-Model");
        assert_eq!(other, q38);
    }

    #[test]
    fn test_runtime_snapshot_exposes_thinking_config_only_when_active() {
        let mut sm = LoadStateMachine::default();
        let stopped_json = sm.to_runtime_json();
        assert!(stopped_json.get("thinkingConfig").is_none());

        let q38_prof = sample_profile("qwen38-27b-long", "qwen38", "Qwen3.8-27B-NVFP4");
        sm.mark_ready(q38_prof, None, Some(131_072), 1_700_000_000_000);
        let q38_json = sm.to_runtime_json();
        let tc = q38_json
            .get("thinkingConfig")
            .expect("thinkingConfig present when active");
        assert_eq!(tc["supported"], true);
        assert_eq!(tc["defaultEffort"], "high");
        assert_eq!(tc["supportsBudget"], true);
        assert_eq!(tc["thinkingBudgets"]["low"], 1024);
        assert_eq!(tc["thinkingBudgets"]["medium"], 4096);
        assert_eq!(tc["thinkingBudgets"]["high"], 16384);

        let q4_prof = sample_profile("qwen4-35b-a3b-long", "qwen4", "Qwen4-35B-A3B-NVFP4");
        sm.mark_ready(q4_prof, None, Some(262_144), 1_700_000_010_000);
        let q4_json = sm.to_runtime_json();
        let tc4 = q4_json.get("thinkingConfig").expect("qwen4 thinkingConfig");
        assert_eq!(tc4["defaultEffort"], "high");
        assert_eq!(tc4["supportsBudget"], false);
        assert!(tc4.get("thinkingBudgets").is_none());
    }

    #[test]
    fn test_pending_profile_lifecycle_and_pack_fingerprint_parser() {
        let mut sm = LoadStateMachine::default();
        let target = sample_profile("qwen4-35b-a3b-long", "qwen4", "Qwen4-35B-A3B-NVFP4");
        assert!(sm.running_profile.is_none());
        assert!(sm.pending_profile.is_none());

        sm.begin_switch(None, &target, 1_700_000_000_000);
        assert!(sm.running_profile.is_none());
        assert_eq!(
            sm.pending_profile.as_ref().map(|p| p.id.as_str()),
            Some("qwen4-35b-a3b-long")
        );

        sm.mark_ready(target.clone(), None, Some(262_144), 1_700_000_010_000);
        assert_eq!(
            sm.running_profile.as_ref().map(|p| p.id.as_str()),
            Some("qwen4-35b-a3b-long")
        );
        assert!(sm.pending_profile.is_none());

        sm.begin_switch(Some("qwen4-35b-a3b-long".to_string()), &target, 1_700_000_020_000);
        assert!(sm.pending_profile.is_some());
        sm.mark_failed("boom".to_string());
        assert!(sm.pending_profile.is_none());
        assert!(sm.running_profile.is_none());

        assert_eq!(
            parse_pack_fingerprint_line("INFO hydrated from rank0-a1b2c3d4e5f60708.sm75pack").as_deref(),
            Some("a1b2c3d4e5f60708")
        );
        assert_eq!(
            parse_pack_fingerprint_line("INFO rank=0 fp=0123456789ABCDEF hydrated").as_deref(),
            Some("0123456789abcdef")
        );
        assert_eq!(
            parse_pack_fingerprint_line("INFO rank=0 fingerprint=deadbeef00112233 tensors=42").as_deref(),
            Some("deadbeef00112233")
        );
        assert_eq!(
            parse_pack_fingerprint_line(
                "INFO sm75_loader::model_pack: committed .sm75pack v2 cache rank=0 entries=42 pack_mib=18000 elapsed_ms=1234.5 path=/var/cache/sm75-pack/rank0-a1b2c3d4e5f60708.sm75pack"
            )
            .as_deref(),
            Some("a1b2c3d4e5f60708")
        );
        assert_eq!(parse_pack_fingerprint_line("INFO ordinary log line"), None);
        assert_eq!(parse_pack_fingerprint_line("中文前缀-abc.sm75pack"), None);
    }

    #[test]
    fn test_startup_preflight_validation_and_error_extraction() {
        // 1. Sterile child env scrubbing catches SM75_CONSOLE_PUBLIC_HOST & DSH vars
        assert!(is_scrubbed_control_plane_env("SM75_CONSOLE_PUBLIC_HOST"));
        assert!(is_scrubbed_control_plane_env("SM75_CONSOLE_ROOT"));
        assert!(is_scrubbed_control_plane_env("SM75_DSH_PREWARM"));
        assert!(is_scrubbed_control_plane_env("SM75_TRUSTED_PROXIES"));
        assert!(!is_scrubbed_control_plane_env("SM75_KV_CACHE_DTYPE"));
        assert!(!is_scrubbed_control_plane_env("CUDA_VISIBLE_DEVICES"));

        // 2. Live GPU topology validator catches missing GPU 0 after Xid drop
        let err = validate_live_gpu_topology(&[1, 2, 3], 4, "0,1,2,3").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("缺失 GPU [0]"), "unexpected msg: {msg}");
        assert!(validate_live_gpu_topology(&[0, 1, 2, 3], 4, "0,1,2,3").is_ok());

        // 3. DFlash2 missing draft_model fails closed BEFORE stopping running engine
        let tmp = std::env::temp_dir().join(format!("sm75-preflight-{}", now_ms()));
        let _ = fs::create_dir_all(&tmp);
        fs::write(tmp.join("config.json"), b"{}").unwrap();
        let mut cfg = RtConfig::default();
        cfg.model_path = tmp.to_string_lossy().to_string();
        cfg.spec_method = "dflash2".to_string();
        cfg.draft_model = String::new();
        let d_err = validate_profile_preflight_paths(&cfg).unwrap_err();
        assert!(
            d_err.to_string().contains("未配置草稿模型目录"),
            "unexpected draft err: {d_err}"
        );
        cfg.draft_model = tmp.to_string_lossy().to_string();
        assert!(validate_profile_preflight_paths(&cfg).is_ok());
        let _ = fs::remove_dir_all(&tmp);

        // 4. Root-cause stderr extraction prioritizes real configuration/CUDA errors
        let lines = vec![
            "INFO sm75-rt starting...".to_string(),
            "sm75-rt configuration error: --draft-model is required when --spec-method dflash2 is selected".to_string(),
            "exiting".to_string(),
        ];
        let formatted = format_early_exit_error("exit status: 2", &lines);
        assert!(formatted.contains("exit status: 2"));
        assert!(formatted.contains("--draft-model is required"));
    }

    #[test]
    fn test_supervisor_auto_pack_cache_quota_resolution() {
        const GIB: u64 = 1024 * 1024 * 1024;
        // Auto mode with 200 GiB free resolves to capped 80 GiB (never 0 / unlimited)
        assert_eq!(
            resolve_supervisor_pack_cache_max_gb("auto", 0, Some(200 * GIB), 0),
            80
        );
        // Auto mode with 40 GiB free + 10 GiB existing -> floor(50 * 0.55) = 27 GiB
        assert_eq!(
            resolve_supervisor_pack_cache_max_gb("auto", 0, Some(40 * GIB), 10 * GIB),
            27
        );
        // Unlimited mode stays 0
        assert_eq!(
            resolve_supervisor_pack_cache_max_gb("unlimited", 0, Some(200 * GIB), 0),
            0
        );
        // Manual mode preserves explicit GiB
        assert_eq!(
            resolve_supervisor_pack_cache_max_gb("manual", 48, Some(200 * GIB), 0),
            48
        );
    }
}
