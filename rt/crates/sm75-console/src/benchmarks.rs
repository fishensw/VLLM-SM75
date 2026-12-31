use crate::config::{
    atomic_write_private, now_ms, set_private_dir_perms, set_private_file_perms, AppError,
    AppResult, ConsoleConfig,
};
use crate::db::Db;
use crate::sse::SseHub;
use futures::StreamExt;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{broadcast, watch, Mutex as AsyncMutex};
use uuid::Uuid;

pub const MAX_SPEEDTEST_HISTORY: usize = 200;
pub const SPEEDTEST_MIN_LEN: usize = 32;
pub const SPEEDTEST_MAX_LEN: usize = 131_072;
pub const SPEEDTEST_MAX_CONCURRENCY: usize = 16;
pub const SPEEDTEST_MAX_REPEATS: usize = 5;
pub const SPEEDTEST_MAX_REQUESTS: usize = 256;

const SPEEDTEST_HISTORY_PREFIX: &str = "speedtest:history:";
const LEGACY_SPEEDTEST_HISTORY_PREFIX: &str = "legacy:speedtest-history:";

/// 128 diverse single-token technical words for deterministic non-repeating prompt generation.
const PROMPT_VOCAB: &[&str] = &[
    "system", "memory", "kernel", "cache", "tensor", "matrix", "stream", "buffer",
    "token", "router", "graph", "layer", "block", "queue", "batch", "clock",
    "power", "state", "delta", "scale", "index", "frame", "slice", "chunk",
    "alpha", "sigma", "omega", "prime", "value", "entry", "table", "model",
    "vector", "scalar", "weight", "offset", "stride", "sector", "signal", "packet",
    "socket", "bridge", "worker", "thread", "device", "driver", "module", "engine",
    "fabric", "switch", "metric", "sample", "window", "bucket", "median", "target",
    "policy", "budget", "margin", "credit", "cursor", "handle", "record", "schema",
    "client", "server", "broker", "runner", "parser", "loader", "writer", "reader",
    "filter", "mapper", "merger", "sorter", "finder", "scorer", "tester", "keeper",
    "source", "output", "result", "report", "status", "health", "uptime", "config",
    "option", "preset", "recipe", "bundle", "digest", "cipher", "verify", "commit",
    "branch", "ledger", "deploy", "launch", "resume", "cancel", "finish", "normal",
    "active", "static", "global", "shared", "direct", "pinned", "packed", "sparse",
    "linear", "planar", "radial", "smooth", "stable", "robust", "atomic", "native",
    "modern", "simple", "secure", "strict", "unique", "sorted", "merged", "parsed",
];

// ============================================================================
// Shared Cancel Handle & Helpers
// ============================================================================

struct BenchCancelHandle {
    tx: watch::Sender<bool>,
    _rx: watch::Receiver<bool>,
}

impl BenchCancelHandle {
    fn new() -> Arc<Self> {
        let (tx, rx) = watch::channel(false);
        Arc::new(Self { tx, _rx: rx })
    }

    fn trigger(&self) {
        self.tx.send_replace(true);
    }

    fn is_cancelled(&self) -> bool {
        *self.tx.borrow()
    }

    async fn cancelled(&self) {
        let mut rx = self.tx.subscribe();
        if *rx.borrow() {
            return;
        }
        let _ = rx.wait_for(|v| *v).await;
    }
}

fn round2(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 100.0).round() / 100.0
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let rank = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = rank - lo as f64;
        sorted[lo] + (sorted[hi] - sorted[lo]) * frac
    }
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

fn trim_utf8_chars(s: &str, max_chars: usize) -> String {
    let mut iter = s.chars();
    let collected: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        format!("{collected}…[已截断]")
    } else {
        collected
    }
}

async fn resolve_engine_model(
    http: &reqwest::Client,
    engine_base_url: &str,
    engine_api_key: &str,
) -> AppResult<String> {
    let url = format!("{}/v1/models", engine_base_url.trim_end_matches('/'));
    let mut req = http.get(&url).timeout(Duration::from_secs(8));
    if !engine_api_key.is_empty() {
        req = req.bearer_auth(engine_api_key);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| AppError::ServiceUnavailable(format!("无法连接推理引擎 /v1/models: {e}")))?;
    if !resp.status().is_success() {
        return Err(AppError::ServiceUnavailable(format!(
            "推理引擎未就绪 (/v1/models HTTP {})",
            resp.status()
        )));
    }
    let val: Value = resp
        .json()
        .await
        .map_err(|e| AppError::BadGateway(format!("解析 /v1/models 响应失败: {e}")))?;
    val.get("data")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|m| m.get("id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .ok_or_else(|| AppError::ServiceUnavailable("推理引擎尚未加载就绪模型".to_string()))
}

async fn terminate_child_process(child: &mut Child) {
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

// ============================================================================
// Part A: Pure Rust Concurrent Streaming Multi-Length SpeedTest Engine
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SpeedTestConfig {
    #[serde(alias = "prompt_lengths")]
    pub lengths: Vec<usize>,
    #[serde(alias = "concurrency_levels")]
    pub concurrencies: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<usize>,
    #[serde(alias = "output", alias = "output_length", alias = "max_tokens")]
    pub max_tokens: usize,
    pub repeats: usize,
    pub warmup: bool,
    #[serde(default, alias = "thinking", alias = "enable_thinking")]
    pub enable_thinking: Option<bool>,
    pub temperature: f64,
    #[serde(default, alias = "top_p")]
    pub top_p: Option<f64>,
    #[serde(default, alias = "presence_penalty")]
    pub presence_penalty: Option<f64>,
    #[serde(default, alias = "frequency_penalty")]
    pub frequency_penalty: Option<f64>,
    #[serde(alias = "timeout", alias = "timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default, alias = "notes")]
    pub note: Option<String>,
    #[serde(default, alias = "modelName")]
    pub model: Option<String>,
    #[serde(alias = "apiType", alias = "api_mode")]
    pub api_mode: String,
    #[serde(alias = "avoid_prefix_cache")]
    pub avoid_prefix_cache: bool,
    #[serde(alias = "save_detail_content")]
    pub save_detail_content: bool,
}

impl Default for SpeedTestConfig {
    fn default() -> Self {
        Self {
            lengths: vec![512, 1024, 2048, 4096, 8192, 16384],
            concurrencies: vec![1],
            concurrency: None,
            max_tokens: 128,
            repeats: 1,
            warmup: true,
            enable_thinking: None,
            temperature: 0.0,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            timeout_secs: 300,
            note: None,
            model: None,
            api_mode: "openai".to_string(),
            avoid_prefix_cache: true,
            save_detail_content: false,
        }
    }
}

impl SpeedTestConfig {
    pub fn normalized(&self) -> AppResult<Self> {
        let mut out = self.clone();

        // Deduplicate & validate lengths
        let mut seen_len = HashSet::new();
        let mut clean_lengths = Vec::new();
        for &len in &out.lengths {
            if !(SPEEDTEST_MIN_LEN..=SPEEDTEST_MAX_LEN).contains(&len) {
                return Err(AppError::BadRequest(format!(
                    "输入长度须在 {SPEEDTEST_MIN_LEN}–{SPEEDTEST_MAX_LEN} 之间（收到 {len}）"
                )));
            }
            if seen_len.insert(len) {
                clean_lengths.push(len);
            }
        }
        if clean_lengths.is_empty() || clean_lengths.len() > 16 {
            return Err(AppError::BadRequest(
                "请选择 1–16 组输入长度（32–131072）".to_string(),
            ));
        }
        out.lengths = clean_lengths;

        // Resolve concurrencies (allow single `concurrency` convenience field)
        let raw_conc = if out.concurrencies.is_empty() {
            match out.concurrency {
                Some(c) => vec![c],
                None => vec![1],
            }
        } else if out.concurrencies == [1] && out.concurrency.is_some() {
            vec![out.concurrency.unwrap_or(1)]
        } else {
            out.concurrencies.clone()
        };
        let mut seen_conc = HashSet::new();
        let mut clean_conc = Vec::new();
        for c in raw_conc {
            if !(1..=SPEEDTEST_MAX_CONCURRENCY).contains(&c) {
                return Err(AppError::BadRequest(format!(
                    "并发数须在 1–{SPEEDTEST_MAX_CONCURRENCY} 之间（收到 {c}）"
                )));
            }
            if seen_conc.insert(c) {
                clean_conc.push(c);
            }
        }
        if clean_conc.is_empty() || clean_conc.len() > 8 {
            return Err(AppError::BadRequest("并发档位数量须在 1–8 组之间".to_string()));
        }
        out.concurrencies = clean_conc;
        out.concurrency = out.concurrencies.first().copied();

        if !(16..=8192).contains(&out.max_tokens) {
            return Err(AppError::BadRequest("输出长度 maxTokens 须在 16–8192 之间".to_string()));
        }
        if !(1..=SPEEDTEST_MAX_REPEATS).contains(&out.repeats) {
            return Err(AppError::BadRequest(format!(
                "重复次数 repeats 须在 1–{SPEEDTEST_MAX_REPEATS} 之间"
            )));
        }
        let total_reqs: usize = out
            .lengths
            .len()
            .saturating_mul(out.concurrencies.iter().sum::<usize>())
            .saturating_mul(out.repeats);
        if total_reqs == 0 || total_reqs > SPEEDTEST_MAX_REQUESTS {
            return Err(AppError::BadRequest(format!(
                "单次压测总请求数须在 1–{SPEEDTEST_MAX_REQUESTS} 之间（当前 {total_reqs}）"
            )));
        }
        if !out.temperature.is_finite() || !(0.0..=2.0).contains(&out.temperature) {
            return Err(AppError::BadRequest("temperature 须在 0.0–2.0 之间".to_string()));
        }
        if let Some(tp) = out.top_p {
            if !tp.is_finite() || tp <= 0.0 || tp > 1.0 {
                return Err(AppError::BadRequest("topP 须在 (0, 1] 之间".to_string()));
            }
        }
        if let Some(pp) = out.presence_penalty {
            if !pp.is_finite() || !(-2.0..=2.0).contains(&pp) {
                return Err(AppError::BadRequest("presencePenalty 须在 -2.0–2.0 之间".to_string()));
            }
        }
        if let Some(fp) = out.frequency_penalty {
            if !fp.is_finite() || !(-2.0..=2.0).contains(&fp) {
                return Err(AppError::BadRequest(
                    "frequencyPenalty 须在 -2.0–2.0 之间".to_string(),
                ));
            }
        }
        if !(10..=1800).contains(&out.timeout_secs) {
            return Err(AppError::BadRequest("timeoutSecs 须在 10–1800 秒之间".to_string()));
        }

        let mode = out.api_mode.trim().to_ascii_lowercase();
        if mode != "openai" && mode != "anthropic" {
            return Err(AppError::BadRequest(
                "apiMode 仅支持 openai 或 anthropic".to_string(),
            ));
        }
        out.api_mode = mode;

        if let Some(ref n) = out.note {
            let trimmed: String = n.trim().chars().take(2000).collect();
            out.note = if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            };
        }
        if let Some(ref m) = out.model {
            let trimmed = m.trim();
            out.model = if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            };
        }

        Ok(out)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpeedTestStreamMetrics {
    pub stream_index: usize,
    pub repeat: usize,
    pub success: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    pub target_prompt_tokens: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub ttft_ms: f64,
    pub total_time_ms: f64,
    pub decode_time_ms: f64,
    pub itl_mean_ms: f64,
    pub itl_p50_ms: f64,
    pub itl_p99_ms: f64,
    pub prefill_speed: f64,
    pub decode_speed: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpeedTestCellResult {
    pub prompt_length: usize,
    pub concurrency: usize,
    pub repeats: usize,
    pub ok_count: usize,
    pub total_count: usize,
    pub errors: Vec<String>,
    pub prompt_tokens: f64,
    pub completion_tokens: f64,
    pub cached_tokens: f64,
    pub ttft_ms: f64,
    pub ttft_p50_ms: f64,
    pub ttft_p99_ms: f64,
    pub itl_mean_ms: f64,
    pub itl_p50_ms: f64,
    pub itl_p99_ms: f64,
    pub prefill_speed: f64,
    pub decode_speed: f64,
    pub output_speed: f64,
    pub aggregate_prefill_speed: f64,
    pub aggregate_decode_speed: f64,
    pub total_time_ms: f64,
    pub streams: Vec<SpeedTestStreamMetrics>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct SpeedTestSummary {
    pub total_cells: usize,
    pub completed_cells: usize,
    pub total_requests: usize,
    pub ok_requests: usize,
    pub failed_requests: usize,
    pub avg_ttft_ms: f64,
    pub avg_itl_ms: f64,
    pub avg_prefill_speed: f64,
    pub avg_decode_speed: f64,
    pub peak_prefill_speed: f64,
    pub peak_decode_speed: f64,
    pub peak_aggregate_decode_speed: f64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub total_cached_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpeedTestRunRecord {
    pub id: String,
    pub history_id: i64,
    pub state: String,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile_name: Option<String>,
    pub notes: String,
    pub config: SpeedTestConfig,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warmup: Option<SpeedTestStreamMetrics>,
    pub cells: Vec<SpeedTestCellResult>,
    pub summary: SpeedTestSummary,
    pub completed_requests: usize,
    pub total_requests: usize,
    pub created_at: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl SpeedTestRunRecord {
    /// Convert into a persisted JSON object compatible with BOTH `v0.2.1` speedtest history
    /// schema (`id`, `timestamp`, `notes`, `config`, `results`, `stats`, `savedAt`) and
    /// `v0.2.2-beta2` structured fields (`runId`, `cells`, `summary`, `model`, `state`).
    pub fn to_history_json(&self) -> Value {
        let legacy_results: Vec<Value> = self
            .cells
            .iter()
            .map(|c| {
                json!({
                    "promptLength": c.prompt_length,
                    "inputLength": c.prompt_length,
                    "concurrency": c.concurrency,
                    "repeats": c.repeats,
                    "okCount": c.ok_count,
                    "totalCount": c.total_count,
                    "errors": c.errors,
                    "promptTokens": c.prompt_tokens,
                    "completionTokens": c.completion_tokens,
                    "cachedTokens": c.cached_tokens,
                    "ttft": c.ttft_ms,
                    "ttftMs": c.ttft_ms,
                    "ttftP50Ms": c.ttft_p50_ms,
                    "ttftP99Ms": c.ttft_p99_ms,
                    "itlMeanMs": c.itl_mean_ms,
                    "itlP50Ms": c.itl_p50_ms,
                    "itlP99Ms": c.itl_p99_ms,
                    "prefillSpeed": c.prefill_speed,
                    "decodeSpeed": c.decode_speed,
                    "outputSpeed": c.output_speed,
                    "aggregatePrefillSpeed": c.aggregate_prefill_speed,
                    "aggregateDecodeSpeed": c.aggregate_decode_speed,
                    "totalTimeMs": c.total_time_ms,
                    "concurrentDetails": c.streams,
                })
            })
            .collect();

        let min_len = self.config.lengths.iter().copied().min().unwrap_or(512);
        let max_len = self.config.lengths.iter().copied().max().unwrap_or(16384);
        let max_conc = self.config.concurrencies.iter().copied().max().unwrap_or(1);

        let mut cfg_val = serde_json::to_value(&self.config).unwrap_or_else(|_| json!({}));
        if let Some(obj) = cfg_val.as_object_mut() {
            obj.insert("modelName".to_string(), json!(self.model));
            obj.insert("apiType".to_string(), json!(self.config.api_mode));
            obj.insert("minLength".to_string(), json!(min_len));
            obj.insert("maxLength".to_string(), json!(max_len));
            obj.insert("outputLength".to_string(), json!(self.config.max_tokens));
            obj.insert("concurrency".to_string(), json!(max_conc));
            obj.insert("notes".to_string(), json!(self.notes));
        }

        let stats_val = serde_json::to_value(&self.summary).unwrap_or_else(|_| json!({}));
        let saved_at = self.finished_at.unwrap_or_else(now_ms);

        json!({
            "id": self.history_id,
            "runId": self.id,
            "timestamp": format_epoch_ms_iso(self.created_at),
            "createdAt": self.created_at,
            "finishedAt": self.finished_at,
            "savedAt": saved_at,
            "state": self.state,
            "model": self.model,
            "profileId": self.profile_id,
            "profileName": self.profile_name,
            "notes": self.notes,
            "config": cfg_val,
            "warmup": self.warmup,
            "cells": self.cells,
            "results": legacy_results,
            "stats": stats_val,
            "summary": stats_val,
            "error": self.error,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpeedTestEvent {
    pub kind: String,
    pub run_id: String,
    pub state: String,
    pub completed_requests: usize,
    pub total_requests: usize,
    pub completed_cells: usize,
    pub total_cells: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current_length: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current_concurrency: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cell: Option<SpeedTestCellResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<SpeedTestSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    pub timestamp_ms: i64,
}

#[derive(Debug, Clone)]
pub enum HistoryDeleteTarget {
    All,
    Ids(Vec<String>),
}

struct SpeedTestActiveGuard {
    run_id: String,
    active_run: Arc<RwLock<Option<SpeedTestRunRecord>>>,
    latest_run: Arc<RwLock<Option<SpeedTestRunRecord>>>,
    active_cancel: Arc<RwLock<Option<Arc<BenchCancelHandle>>>>,
    cancel: Arc<BenchCancelHandle>,
    events_tx: broadcast::Sender<SpeedTestEvent>,
    sse: Arc<SseHub>,
}

impl Drop for SpeedTestActiveGuard {
    fn drop(&mut self) {
        let leftover = {
            let mut active = self.active_run.write();
            if active.as_ref().map(|r| r.id.as_str()) == Some(self.run_id.as_str()) {
                *self.active_cancel.write() = None;
                active.take()
            } else {
                None
            }
        };
        if let Some(mut rec) = leftover {
            if rec.state == "running" {
                rec.state = if self.cancel.is_cancelled() {
                    "cancelled".to_string()
                } else {
                    "failed".to_string()
                };
                rec.finished_at = Some(now_ms());
                if rec.state == "failed" && rec.error.is_none() {
                    rec.error = Some("吞吐压测任务异常中止".to_string());
                }
                let _ = self.events_tx.send(SpeedTestEvent {
                    kind: rec.state.clone(),
                    run_id: rec.id.clone(),
                    state: rec.state.clone(),
                    completed_requests: rec.completed_requests,
                    total_requests: rec.total_requests,
                    completed_cells: rec.cells.len(),
                    total_cells: rec.summary.total_cells,
                    current_length: None,
                    current_concurrency: None,
                    cell: None,
                    summary: Some(rec.summary.clone()),
                    message: rec.error.clone(),
                    timestamp_ms: now_ms(),
                });
                self.sse.emit_job_update(json!({
                    "id": rec.id,
                    "kind": "speedtest",
                    "state": rec.state,
                    "updatedAt": now_ms(),
                }));
            }
            *self.latest_run.write() = Some(rec);
        }
    }
}

pub struct SpeedTestManager {
    engine_base_url: String,
    db: Arc<Db>,
    sse: Arc<SseHub>,
    http: reqwest::Client,
    active_run: Arc<RwLock<Option<SpeedTestRunRecord>>>,
    latest_run: Arc<RwLock<Option<SpeedTestRunRecord>>>,
    active_cancel: Arc<RwLock<Option<Arc<BenchCancelHandle>>>>,
    events_tx: broadcast::Sender<SpeedTestEvent>,
}

impl SpeedTestManager {
    pub fn new(
        cfg: &ConsoleConfig,
        db: Arc<Db>,
        sse: Arc<SseHub>,
        http: reqwest::Client,
    ) -> Self {
        let (events_tx, _) = broadcast::channel(256);
        Self {
            engine_base_url: cfg.engine_base_url(),
            db,
            sse,
            http,
            active_run: Arc::new(RwLock::new(None)),
            latest_run: Arc::new(RwLock::new(None)),
            active_cancel: Arc::new(RwLock::new(None)),
            events_tx,
        }
    }

    pub fn is_busy(&self) -> bool {
        self.active_run.read().is_some()
    }

    pub fn active_run(&self) -> Option<SpeedTestRunRecord> {
        self.active_run.read().clone()
    }

    pub fn latest_run(&self) -> Option<SpeedTestRunRecord> {
        self.latest_run.read().clone()
    }

    pub fn status(&self) -> Value {
        let active = self.active_run();
        let latest = self.latest_run();
        json!({
            "busy": active.is_some(),
            "activeRun": active,
            "latestRun": latest,
        })
    }

    pub fn subscribe(&self) -> broadcast::Receiver<SpeedTestEvent> {
        self.events_tx.subscribe()
    }

    /// Start a real concurrent streaming multi-length SpeedTest against the local `sm75-rt` engine.
    pub async fn start(
        &self,
        raw_cfg: SpeedTestConfig,
        active_model: Option<&str>,
        engine_api_key: &str,
        profile_id: Option<&str>,
        profile_name: Option<&str>,
    ) -> AppResult<SpeedTestRunRecord> {
        if !self.is_enabled() {
            return Err(AppError::Conflict("请先启用吞吐压测扩展".to_string()));
        }
        let cfg = raw_cfg.normalized()?;

        let resolved_model = match cfg
            .model
            .as_deref()
            .or(active_model)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(m) => m.to_string(),
            None => resolve_engine_model(&self.http, &self.engine_base_url, engine_api_key).await?,
        };

        let run_id = Uuid::new_v4().to_string();
        let created_at = now_ms();
        let total_cells = cfg.lengths.len() * cfg.concurrencies.len();
        let total_requests: usize = cfg
            .lengths
            .len()
            .saturating_mul(cfg.concurrencies.iter().sum::<usize>())
            .saturating_mul(cfg.repeats);

        let record = SpeedTestRunRecord {
            id: run_id.clone(),
            history_id: created_at,
            state: "running".to_string(),
            model: resolved_model.clone(),
            profile_id: profile_id.map(str::to_string),
            profile_name: profile_name.map(str::to_string),
            notes: cfg.note.clone().unwrap_or_default(),
            config: cfg.clone(),
            warmup: None,
            cells: Vec::with_capacity(total_cells),
            summary: SpeedTestSummary {
                total_cells,
                total_requests,
                ..SpeedTestSummary::default()
            },
            completed_requests: 0,
            total_requests,
            created_at,
            finished_at: None,
            error: None,
        };

        let cancel_handle = BenchCancelHandle::new();

        // Atomically claim the single active run slot.
        {
            let mut slot = self.active_run.write();
            if slot.is_some() {
                return Err(AppError::Conflict("已有吞吐压测任务正在运行".to_string()));
            }
            *slot = Some(record.clone());
            *self.active_cancel.write() = Some(Arc::clone(&cancel_handle));
        }

        let _ = self.events_tx.send(SpeedTestEvent {
            kind: "started".to_string(),
            run_id: run_id.clone(),
            state: "running".to_string(),
            completed_requests: 0,
            total_requests,
            completed_cells: 0,
            total_cells,
            current_length: cfg.lengths.first().copied(),
            current_concurrency: cfg.concurrencies.first().copied(),
            cell: None,
            summary: Some(record.summary.clone()),
            message: Some(format!(
                "启动并发吞吐压测：{} 组长度 × {} 组并发",
                cfg.lengths.len(),
                cfg.concurrencies.len()
            )),
            timestamp_ms: created_at,
        });
        self.sse.emit_job_update(json!({
            "id": run_id,
            "kind": "speedtest",
            "state": "running",
            "done": 0,
            "total": total_requests,
            "updatedAt": created_at,
        }));

        let guard = SpeedTestActiveGuard {
            run_id: run_id.clone(),
            active_run: Arc::clone(&self.active_run),
            latest_run: Arc::clone(&self.latest_run),
            active_cancel: Arc::clone(&self.active_cancel),
            cancel: Arc::clone(&cancel_handle),
            events_tx: self.events_tx.clone(),
            sse: Arc::clone(&self.sse),
        };

        let http = self.http.clone();
        let engine_base_url = self.engine_base_url.clone();
        let api_key_owned = engine_api_key.to_string();
        let db = Arc::clone(&self.db);
        let sse = Arc::clone(&self.sse);
        let active_run = Arc::clone(&self.active_run);
        let latest_run = Arc::clone(&self.latest_run);
        let events_tx = self.events_tx.clone();
        let mut work_record = record.clone();

        tokio::spawn(async move {
            let _guard = guard;
            let run_nonce_prefix = work_record.id[..8].to_string();

            // 1. Optional warmup request
            if cfg.warmup && !cancel_handle.is_cancelled() {
                let _ = events_tx.send(SpeedTestEvent {
                    kind: "warmup_start".to_string(),
                    run_id: work_record.id.clone(),
                    state: "running".to_string(),
                    completed_requests: 0,
                    total_requests,
                    completed_cells: 0,
                    total_cells,
                    current_length: Some(32),
                    current_concurrency: Some(1),
                    cell: None,
                    summary: None,
                    message: Some("正在执行预热请求…".to_string()),
                    timestamp_ms: now_ms(),
                });
                let warmup_nonce = format!("{run_nonce_prefix}-warmup");
                let warmup_res = run_single_speedtest_stream(
                    &http,
                    &engine_base_url,
                    &api_key_owned,
                    &resolved_model,
                    &cfg,
                    32,
                    16,
                    0,
                    0,
                    1001,
                    &warmup_nonce,
                    Arc::clone(&cancel_handle),
                )
                .await;
                let warmup_ok = warmup_res.success;
                let warmup_err = warmup_res.error.clone();
                work_record.warmup = Some(warmup_res);
                if let Some(ref mut slot) = *active_run.write() {
                    slot.warmup = work_record.warmup.clone();
                }
                let _ = events_tx.send(SpeedTestEvent {
                    kind: "warmup_done".to_string(),
                    run_id: work_record.id.clone(),
                    state: "running".to_string(),
                    completed_requests: 0,
                    total_requests,
                    completed_cells: 0,
                    total_cells,
                    current_length: Some(32),
                    current_concurrency: Some(1),
                    cell: None,
                    summary: None,
                    message: if warmup_ok {
                        Some("预热完成".to_string())
                    } else {
                        Some(format!("预热失败: {}", warmup_err.as_deref().unwrap_or("未知错误")))
                    },
                    timestamp_ms: now_ms(),
                });
                if !warmup_ok && !cancel_handle.is_cancelled() {
                    work_record.state = "failed".to_string();
                    work_record.error = Some(format!(
                        "预热失败: {}",
                        warmup_err.unwrap_or_else(|| "引擎未返回有效流".to_string())
                    ));
                    work_record.finished_at = Some(now_ms());
                    if let Some(ref mut slot) = *active_run.write() {
                        *slot = work_record.clone();
                    }
                    *latest_run.write() = Some(work_record.clone());
                    let _ = events_tx.send(SpeedTestEvent {
                        kind: "failed".to_string(),
                        run_id: work_record.id.clone(),
                        state: "failed".to_string(),
                        completed_requests: 0,
                        total_requests,
                        completed_cells: 0,
                        total_cells,
                        current_length: None,
                        current_concurrency: None,
                        cell: None,
                        summary: Some(work_record.summary.clone()),
                        message: work_record.error.clone(),
                        timestamp_ms: now_ms(),
                    });
                    sse.emit_job_update(json!({
                        "id": work_record.id,
                        "kind": "speedtest",
                        "state": "failed",
                        "error": work_record.error,
                        "updatedAt": now_ms(),
                    }));
                    return;
                }
            }

            // 2. Sweep (length x concurrency x repeats)
            let mut seed_counter: u64 = (created_at as u64) ^ 0x9E37_79B9_7F4A_7C15;
            'sweep: for &length in &cfg.lengths {
                for &conc in &cfg.concurrencies {
                    if cancel_handle.is_cancelled() {
                        break 'sweep;
                    }
                    let _ = events_tx.send(SpeedTestEvent {
                        kind: "cell_start".to_string(),
                        run_id: work_record.id.clone(),
                        state: "running".to_string(),
                        completed_requests: work_record.completed_requests,
                        total_requests,
                        completed_cells: work_record.cells.len(),
                        total_cells,
                        current_length: Some(length),
                        current_concurrency: Some(conc),
                        cell: None,
                        summary: Some(work_record.summary.clone()),
                        message: Some(format!("测试输入 {length} tok · 并发 C={conc}")),
                        timestamp_ms: now_ms(),
                    });

                    let mut cell_streams = Vec::with_capacity(conc * cfg.repeats);
                    let mut batch_agg_decode_samples = Vec::with_capacity(cfg.repeats);
                    let mut batch_agg_prefill_samples = Vec::with_capacity(cfg.repeats);

                    for repeat in 1..=cfg.repeats {
                        if cancel_handle.is_cancelled() {
                            break 'sweep;
                        }
                        let batch_start = Instant::now();
                        let mut futs = Vec::with_capacity(conc);
                        for stream_idx in 0..conc {
                            seed_counter = seed_counter.wrapping_add(1_009);
                            let nonce = format!("{run_nonce_prefix}-L{length}-C{conc}-R{repeat}-S{stream_idx}");
                            let http_c = http.clone();
                            let url_c = engine_base_url.clone();
                            let key_c = api_key_owned.clone();
                            let model_c = resolved_model.clone();
                            let cfg_c = cfg.clone();
                            let cancel_c = Arc::clone(&cancel_handle);
                            let seed_c = seed_counter;
                            futs.push(async move {
                                run_single_speedtest_stream(
                                    &http_c,
                                    &url_c,
                                    &key_c,
                                    &model_c,
                                    &cfg_c,
                                    length,
                                    cfg_c.max_tokens,
                                    stream_idx,
                                    repeat,
                                    seed_c,
                                    &nonce,
                                    cancel_c,
                                )
                                .await
                            });
                        }

                        let batch_results = futures::future::join_all(futs).await;
                        let batch_wall_ms = batch_start.elapsed().as_secs_f64() * 1000.0;

                        let ok_in_batch: Vec<&SpeedTestStreamMetrics> =
                            batch_results.iter().filter(|r| r.success).collect();
                        if !ok_in_batch.is_empty() {
                            let min_ttft_ms = ok_in_batch
                                .iter()
                                .map(|r| r.ttft_ms)
                                .fold(f64::INFINITY, f64::min);
                            let max_ttft_ms = ok_in_batch
                                .iter()
                                .map(|r| r.ttft_ms)
                                .fold(0.0f64, f64::max);
                            let max_end_ms = ok_in_batch
                                .iter()
                                .map(|r| r.total_time_ms)
                                .fold(batch_wall_ms, f64::max);
                            let decode_span_secs = ((max_end_ms - min_ttft_ms).max(1.0)) / 1000.0;
                            let total_decode_toks: u64 = ok_in_batch
                                .iter()
                                .map(|r| {
                                    if r.completion_tokens > 1 {
                                        r.completion_tokens - 1
                                    } else {
                                        r.completion_tokens
                                    }
                                })
                                .sum();
                            if total_decode_toks > 0 {
                                batch_agg_decode_samples
                                    .push(total_decode_toks as f64 / decode_span_secs);
                            }
                            let total_prompt_toks: u64 =
                                ok_in_batch.iter().map(|r| r.prompt_tokens).sum();
                            if max_ttft_ms > 0.0 && total_prompt_toks > 0 {
                                batch_agg_prefill_samples
                                    .push(total_prompt_toks as f64 / (max_ttft_ms / 1000.0));
                            }
                        }

                        work_record.completed_requests += batch_results.len();
                        cell_streams.extend(batch_results);

                        let _ = events_tx.send(SpeedTestEvent {
                            kind: "stream_done".to_string(),
                            run_id: work_record.id.clone(),
                            state: "running".to_string(),
                            completed_requests: work_record.completed_requests,
                            total_requests,
                            completed_cells: work_record.cells.len(),
                            total_cells,
                            current_length: Some(length),
                            current_concurrency: Some(conc),
                            cell: None,
                            summary: None,
                            message: None,
                            timestamp_ms: now_ms(),
                        });
                    }

                    if !cell_streams.is_empty() {
                        let cell = aggregate_cell_results(
                            length,
                            conc,
                            cfg.repeats,
                            cell_streams,
                            &batch_agg_prefill_samples,
                            &batch_agg_decode_samples,
                        );
                        work_record.cells.push(cell.clone());
                        work_record.summary = compute_speedtest_summary(
                            &work_record.cells,
                            total_cells,
                            total_requests,
                        );
                        if let Some(ref mut slot) = *active_run.write() {
                            *slot = work_record.clone();
                        }
                        let _ = events_tx.send(SpeedTestEvent {
                            kind: "cell_done".to_string(),
                            run_id: work_record.id.clone(),
                            state: "running".to_string(),
                            completed_requests: work_record.completed_requests,
                            total_requests,
                            completed_cells: work_record.cells.len(),
                            total_cells,
                            current_length: Some(length),
                            current_concurrency: Some(conc),
                            cell: Some(cell),
                            summary: Some(work_record.summary.clone()),
                            message: None,
                            timestamp_ms: now_ms(),
                        });
                        sse.emit_job_update(json!({
                            "id": work_record.id,
                            "kind": "speedtest",
                            "state": "running",
                            "done": work_record.completed_requests,
                            "total": total_requests,
                            "updatedAt": now_ms(),
                        }));
                    }
                }
            }

            // 3. Finalize & auto-persist to DB history
            work_record.summary =
                compute_speedtest_summary(&work_record.cells, total_cells, total_requests);
            let final_state = if cancel_handle.is_cancelled() {
                "cancelled"
            } else if work_record.summary.ok_requests == 0 && work_record.summary.failed_requests > 0 {
                "failed"
            } else {
                "completed"
            };
            work_record.state = final_state.to_string();
            work_record.finished_at = Some(now_ms());
            if final_state == "failed" && work_record.error.is_none() {
                work_record.error = work_record
                    .cells
                    .iter()
                    .flat_map(|c| c.errors.iter())
                    .next()
                    .cloned()
                    .or_else(|| Some("所有吞吐压测请求均失败".to_string()));
            }

            // Persist if at least one cell completed (including partial results on cancellation).
            if !work_record.cells.is_empty() {
                let history_val = work_record.to_history_json();
                let key = format!("{SPEEDTEST_HISTORY_PREFIX}{}", work_record.history_id);
                let _ = db.set_kv(&key, &history_val);
                let _ = prune_speedtest_history(&db);
            }

            if let Some(ref mut slot) = *active_run.write() {
                *slot = work_record.clone();
            }
            *latest_run.write() = Some(work_record.clone());

            let _ = events_tx.send(SpeedTestEvent {
                kind: final_state.to_string(),
                run_id: work_record.id.clone(),
                state: final_state.to_string(),
                completed_requests: work_record.completed_requests,
                total_requests,
                completed_cells: work_record.cells.len(),
                total_cells,
                current_length: None,
                current_concurrency: None,
                cell: None,
                summary: Some(work_record.summary.clone()),
                message: work_record.error.clone(),
                timestamp_ms: now_ms(),
            });
            sse.emit_job_update(json!({
                "id": work_record.id,
                "kind": "speedtest",
                "state": final_state,
                "done": work_record.completed_requests,
                "total": total_requests,
                "updatedAt": now_ms(),
            }));
        });

        Ok(record)
    }

    /// Gracefully cancel the currently running SpeedTest.
    pub fn cancel(&self, run_id: Option<&str>) -> AppResult<Value> {
        let active_id = self.active_run.read().as_ref().map(|r| r.id.clone());
        let Some(cur_id) = active_id else {
            return Err(AppError::NotFound("当前没有正在运行的吞吐压测任务".to_string()));
        };
        if let Some(expected) = run_id.filter(|s| !s.trim().is_empty()) {
            if expected != cur_id {
                return Err(AppError::NotFound("指定的吞吐压测任务未在运行".to_string()));
            }
        }
        if let Some(handle) = self.active_cancel.read().clone() {
            handle.trigger();
        }
        Ok(json!({
            "ok": true,
            "id": cur_id,
            "state": "cancelling",
        }))
    }

    pub fn is_enabled(&self) -> bool {
        self.db
            .get_kv("extension:speedtest")
            .ok()
            .flatten()
            .and_then(|v| v.get("enabled").and_then(Value::as_bool))
            .unwrap_or(true)
    }

    pub fn set_enabled(&self, enabled: bool) -> AppResult<Value> {
        if !enabled && self.is_busy() {
            return Err(AppError::Conflict("请先停止正在运行的吞吐压测".to_string()));
        }
        let val = json!({ "enabled": enabled, "updatedAt": now_ms() });
        self.db.set_kv("extension:speedtest", &val)?;
        Ok(val)
    }

    /// List up to 200 history records merged across `speedtest:history:*` and `legacy:speedtest-history:*`.
    pub fn list_history(&self) -> AppResult<Vec<Value>> {
        list_merged_speedtest_history(&self.db)
    }

    pub fn get_history(&self, id: &str) -> AppResult<Value> {
        let clean = id.trim();
        if clean.is_empty() {
            return Err(AppError::BadRequest("记录 ID 不能为空".to_string()));
        }
        if let Some(v) = self.db.get_kv(&format!("{SPEEDTEST_HISTORY_PREFIX}{clean}"))? {
            return Ok(v);
        }
        if let Some(v) = self
            .db
            .get_kv(&format!("{LEGACY_SPEEDTEST_HISTORY_PREFIX}{clean}"))?
        {
            return Ok(v);
        }
        // Fallback match by `runId`
        for rec in self.list_history()? {
            if rec.get("runId").and_then(Value::as_str) == Some(clean)
                || rec.get("id").and_then(Value::as_str) == Some(clean)
            {
                return Ok(rec);
            }
        }
        Err(AppError::NotFound("测速历史记录不存在".to_string()))
    }

    pub fn save_history_record(&self, raw: Value) -> AppResult<Value> {
        let rec = sanitize_speedtest_history_record(&raw)?;
        let key_id = history_record_key_id(&rec);
        self.db
            .set_kv(&format!("{SPEEDTEST_HISTORY_PREFIX}{key_id}"), &rec)?;
        prune_speedtest_history(&self.db)?;
        Ok(rec)
    }

    pub fn import_history(&self, items: Vec<Value>) -> AppResult<Value> {
        let mut existing_ids: HashSet<String> = self
            .list_history()?
            .iter()
            .map(history_record_key_id)
            .collect();
        let mut added = 0usize;
        for item in items {
            if let Ok(rec) = sanitize_speedtest_history_record(&item) {
                let key_id = history_record_key_id(&rec);
                if existing_ids.insert(key_id.clone()) {
                    self.db
                        .set_kv(&format!("{SPEEDTEST_HISTORY_PREFIX}{key_id}"), &rec)?;
                    added += 1;
                }
            }
        }
        prune_speedtest_history(&self.db)?;
        let records = self.list_history()?;
        Ok(json!({ "added": added, "records": records }))
    }

    pub fn update_history_notes(&self, id: &str, notes: &str) -> AppResult<Value> {
        let clean_id = id.trim();
        let clean_notes: String = notes.chars().take(2000).collect();
        let new_key = format!("{SPEEDTEST_HISTORY_PREFIX}{clean_id}");
        let legacy_key = format!("{LEGACY_SPEEDTEST_HISTORY_PREFIX}{clean_id}");
        let (target_key, mut rec) = if let Some(v) = self.db.get_kv(&new_key)? {
            (new_key, v)
        } else if let Some(v) = self.db.get_kv(&legacy_key)? {
            (legacy_key, v)
        } else {
            return Err(AppError::NotFound("测速历史记录不存在".to_string()));
        };
        if let Some(obj) = rec.as_object_mut() {
            obj.insert("notes".to_string(), json!(clean_notes));
            if let Some(cfg_obj) = obj.get_mut("config").and_then(Value::as_object_mut) {
                cfg_obj.insert("notes".to_string(), json!(clean_notes));
            }
        }
        self.db.set_kv(&target_key, &rec)?;
        Ok(rec)
    }

    pub fn delete_history(&self, target: HistoryDeleteTarget) -> AppResult<Value> {
        match target {
            HistoryDeleteTarget::All => {
                for (k, _) in self.db.list_kv_prefix(SPEEDTEST_HISTORY_PREFIX)? {
                    let _ = self.db.delete_kv(&k);
                }
                for (k, _) in self.db.list_kv_prefix(LEGACY_SPEEDTEST_HISTORY_PREFIX)? {
                    let _ = self.db.delete_kv(&k);
                }
            }
            HistoryDeleteTarget::Ids(ids) => {
                for id in ids {
                    let clean = id.trim();
                    if clean.is_empty() {
                        continue;
                    }
                    let _ = self.db.delete_kv(&format!("{SPEEDTEST_HISTORY_PREFIX}{clean}"));
                    let _ = self
                        .db
                        .delete_kv(&format!("{LEGACY_SPEEDTEST_HISTORY_PREFIX}{clean}"));
                }
            }
        }
        let records = self.list_history()?;
        Ok(json!({ "ok": true, "records": records }))
    }

    pub fn export_history_json(&self, ids: Option<&[String]>) -> AppResult<Value> {
        let all = self.list_history()?;
        let filtered: Vec<Value> = match ids {
            Some(wanted) if !wanted.is_empty() => {
                let set: HashSet<&str> = wanted.iter().map(String::as_str).collect();
                all.into_iter()
                    .filter(|r| {
                        let k = history_record_key_id(r);
                        let rid = r.get("runId").and_then(Value::as_str).unwrap_or("");
                        set.contains(k.as_str()) || (!rid.is_empty() && set.contains(rid))
                    })
                    .collect()
            }
            _ => all,
        };
        Ok(json!({
            "filename": format!("sm75-speedtest-history-{}.json", now_ms()),
            "exportedAt": now_ms(),
            "count": filtered.len(),
            "records": filtered,
        }))
    }
}

/// Deterministic non-repeating prompt generator calibrated to `target_tokens` tokens.
/// When `avoid_prefix_cache` is true, prepends a unique per-stream nonce at the start
/// so neither sibling concurrent streams nor sequential lengths collide in prefix cache.
pub fn generate_speedtest_prompt(
    target_tokens: usize,
    seed: u64,
    nonce: &str,
    avoid_prefix_cache: bool,
) -> String {
    let header = if avoid_prefix_cache && !nonce.is_empty() {
        format!("[Run:{nonce}] Analyze the following telemetry sequence and continue numbering concisely from 1:\n")
    } else {
        "[Benchmark] Analyze the following telemetry sequence and continue numbering concisely from 1:\n".to_string()
    };
    let header_est_tokens = header.split_whitespace().count() + 4;
    let body_words = target_tokens.saturating_sub(header_est_tokens).max(8);

    let mut out = String::with_capacity(header.len() + body_words * 8);
    out.push_str(&header);

    // SplitMix64 state seeded from `seed` and `nonce`
    let mut state = seed ^ 0xA076_1D64_78BD_642F;
    if avoid_prefix_cache {
        for b in nonce.bytes() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(b as u64 + 1);
        }
    }

    let vocab_len = PROMPT_VOCAB.len();
    let mut prev_idx = usize::MAX;
    for i in 0..body_words {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let mut idx = (z as usize) % vocab_len;
        if idx == prev_idx {
            idx = (idx + 1) % vocab_len;
        }
        prev_idx = idx;
        if i > 0 {
            if i % 24 == 0 {
                out.push('\n');
            } else {
                out.push(' ');
            }
        }
        out.push_str(PROMPT_VOCAB[idx]);
    }
    out
}

#[allow(clippy::too_many_arguments)]
async fn run_single_speedtest_stream(
    http: &reqwest::Client,
    engine_base_url: &str,
    engine_api_key: &str,
    model: &str,
    cfg: &SpeedTestConfig,
    target_prompt_tokens: usize,
    max_tokens: usize,
    stream_index: usize,
    repeat: usize,
    seed: u64,
    nonce: &str,
    cancel: Arc<BenchCancelHandle>,
) -> SpeedTestStreamMetrics {
    let prompt =
        generate_speedtest_prompt(target_prompt_tokens, seed, nonce, cfg.avoid_prefix_cache);
    let keep_detail = cfg.save_detail_content;
    let prompt_preview = if keep_detail {
        Some(trim_utf8_chars(&prompt, 2048))
    } else {
        None
    };

    let make_err = |msg: String| SpeedTestStreamMetrics {
        stream_index,
        repeat,
        success: false,
        error: Some(msg),
        finish_reason: None,
        target_prompt_tokens,
        prompt_tokens: 0,
        completion_tokens: 0,
        cached_tokens: 0,
        ttft_ms: 0.0,
        total_time_ms: 0.0,
        decode_time_ms: 0.0,
        itl_mean_ms: 0.0,
        itl_p50_ms: 0.0,
        itl_p99_ms: 0.0,
        prefill_speed: 0.0,
        decode_speed: 0.0,
        prompt_text: prompt_preview.clone(),
        output_content: None,
        reasoning_content: None,
    };

    if cancel.is_cancelled() {
        return make_err("已取消".to_string());
    }

    let is_anthropic = cfg.api_mode == "anthropic";
    let base = engine_base_url.trim_end_matches('/');
    let url = if is_anthropic {
        format!("{base}/v1/messages")
    } else {
        format!("{base}/v1/chat/completions")
    };

    let body = if is_anthropic {
        let mut obj = Map::new();
        obj.insert("model".to_string(), json!(model));
        obj.insert("max_tokens".to_string(), json!(max_tokens));
        obj.insert("temperature".to_string(), json!(cfg.temperature));
        obj.insert("stream".to_string(), json!(true));
        obj.insert(
            "messages".to_string(),
            json!([{ "role": "user", "content": prompt }]),
        );
        if let Some(tp) = cfg.top_p {
            obj.insert("top_p".to_string(), json!(tp));
        }
        if let Some(think) = cfg.enable_thinking {
            if think && max_tokens >= 32 {
                let budget = (max_tokens / 2).clamp(16, max_tokens.saturating_sub(1).max(16));
                obj.insert(
                    "thinking".to_string(),
                    json!({ "type": "enabled", "budget_tokens": budget }),
                );
            } else if !think {
                obj.insert("thinking".to_string(), json!({ "type": "disabled" }));
            }
        }
        Value::Object(obj)
    } else {
        let mut obj = Map::new();
        obj.insert("model".to_string(), json!(model));
        obj.insert(
            "messages".to_string(),
            json!([{ "role": "user", "content": prompt }]),
        );
        obj.insert("max_tokens".to_string(), json!(max_tokens));
        obj.insert("temperature".to_string(), json!(cfg.temperature));
        obj.insert("stream".to_string(), json!(true));
        obj.insert("stream_options".to_string(), json!({ "include_usage": true }));
        if let Some(tp) = cfg.top_p {
            obj.insert("top_p".to_string(), json!(tp));
        }
        if let Some(pp) = cfg.presence_penalty {
            obj.insert("presence_penalty".to_string(), json!(pp));
        }
        if let Some(fp) = cfg.frequency_penalty {
            obj.insert("frequency_penalty".to_string(), json!(fp));
        }
        if let Some(think) = cfg.enable_thinking {
            obj.insert(
                "chat_template_kwargs".to_string(),
                json!({ "enable_thinking": think }),
            );
        }
        Value::Object(obj)
    };

    let mut req = http
        .post(&url)
        .header("content-type", "application/json")
        .json(&body);
    if !engine_api_key.is_empty() {
        req = req.bearer_auth(engine_api_key);
        if is_anthropic {
            req = req.header("x-api-key", engine_api_key);
        }
    }
    if is_anthropic {
        req = req.header("anthropic-version", "2023-06-01");
    }

    let started = Instant::now();
    let deadline = started + Duration::from_secs(cfg.timeout_secs);

    let send_fut = req.send();
    let resp = tokio::select! {
        biased;
        _ = cancel.cancelled() => return make_err("已取消".to_string()),
        res = tokio::time::timeout_at(tokio::time::Instant::from_std(deadline), send_fut) => {
            match res {
                Ok(Ok(r)) => r,
                Ok(Err(e)) => return make_err(format!("请求发送失败: {e}")),
                Err(_) => return make_err(format!("请求超时 ({}s)", cfg.timeout_secs)),
            }
        }
    };

    if !resp.status().is_success() {
        let code = resp.status();
        let err_body = tokio::time::timeout(Duration::from_secs(5), resp.text())
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default();
        return make_err(format!(
            "HTTP {code}: {}",
            trim_utf8_chars(err_body.trim(), 300)
        ));
    }

    let mut byte_stream = resp.bytes_stream();
    let mut line_buf: Vec<u8> = Vec::with_capacity(4096);
    let mut first_token_ms: Option<f64> = None;
    let mut last_token_at: Option<Instant> = None;
    let mut itl_samples_ms: Vec<f64> = Vec::with_capacity(max_tokens);
    let mut prompt_tokens: Option<u64> = None;
    let mut completion_tokens: Option<u64> = None;
    let mut cached_tokens: u64 = 0;
    let mut streamed_chars: usize = 0;
    let mut token_events: u64 = 0;
    let mut finish_reason: Option<String> = None;
    let mut out_text = String::new();
    let mut reason_text = String::new();

    loop {
        if cancel.is_cancelled() {
            return make_err("已取消".to_string());
        }
        let next_chunk = tokio::select! {
            biased;
            _ = cancel.cancelled() => return make_err("已取消".to_string()),
            res = tokio::time::timeout_at(tokio::time::Instant::from_std(deadline), byte_stream.next()) => {
                match res {
                    Ok(Some(Ok(bytes))) => bytes,
                    Ok(Some(Err(e))) => return make_err(format!("读取流式响应中断: {e}")),
                    Ok(None) => break,
                    Err(_) => return make_err(format!("流式读取超时 ({}s)", cfg.timeout_secs)),
                }
            }
        };

        for &b in next_chunk.iter() {
            if b == b'\n' {
                if line_buf.last() == Some(&b'\r') {
                    line_buf.pop();
                }
                let line = String::from_utf8_lossy(&line_buf);
                let trimmed = line.trim();
                if let Some(payload) = trimmed.strip_prefix("data:") {
                    let data_str = payload.trim();
                    if !data_str.is_empty() && data_str != "[DONE]" {
                        if let Ok(ev) = serde_json::from_str::<Value>(data_str) {
                            let now_inst = Instant::now();
                            process_sse_event(
                                &ev,
                                is_anthropic,
                                started,
                                now_inst,
                                keep_detail,
                                &mut first_token_ms,
                                &mut last_token_at,
                                &mut itl_samples_ms,
                                &mut prompt_tokens,
                                &mut completion_tokens,
                                &mut cached_tokens,
                                &mut streamed_chars,
                                &mut token_events,
                                &mut finish_reason,
                                &mut out_text,
                                &mut reason_text,
                            );
                        }
                    }
                }
                line_buf.clear();
            } else {
                line_buf.push(b);
            }
        }
    }

    // Flush trailing line if stream ended without final newline
    if !line_buf.is_empty() {
        let line = String::from_utf8_lossy(&line_buf);
        let trimmed = line.trim();
        if let Some(payload) = trimmed.strip_prefix("data:") {
            let data_str = payload.trim();
            if !data_str.is_empty() && data_str != "[DONE]" {
                if let Ok(ev) = serde_json::from_str::<Value>(data_str) {
                    process_sse_event(
                        &ev,
                        is_anthropic,
                        started,
                        Instant::now(),
                        keep_detail,
                        &mut first_token_ms,
                        &mut last_token_at,
                        &mut itl_samples_ms,
                        &mut prompt_tokens,
                        &mut completion_tokens,
                        &mut cached_tokens,
                        &mut streamed_chars,
                        &mut token_events,
                        &mut finish_reason,
                        &mut out_text,
                        &mut reason_text,
                    );
                }
            }
        }
    }

    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = first_token_ms.unwrap_or(total_ms);
    let decode_ms = (total_ms - ttft_ms).max(0.001);

    let final_prompt_tokens = prompt_tokens.unwrap_or(target_prompt_tokens as u64);
    let final_completion_tokens = completion_tokens
        .filter(|&c| c > 0)
        .unwrap_or_else(|| {
            if token_events > 0 {
                token_events
            } else if streamed_chars > 0 {
                ((streamed_chars as f64) / 4.0).round().max(1.0) as u64
            } else {
                0
            }
        });

    if final_completion_tokens == 0 && first_token_ms.is_none() {
        return make_err("引擎未返回任何生成 Token".to_string());
    }

    let prefill_speed = if ttft_ms > 0.0 {
        (final_prompt_tokens as f64) / (ttft_ms / 1000.0)
    } else {
        0.0
    };
    let decode_speed = if final_completion_tokens > 1 {
        ((final_completion_tokens - 1) as f64) / (decode_ms / 1000.0)
    } else {
        (final_completion_tokens as f64) / (total_ms.max(0.001) / 1000.0)
    };

    itl_samples_ms.sort_by(|a, b| a.total_cmp(b));
    let (itl_mean_ms, itl_p50_ms, itl_p99_ms) = if !itl_samples_ms.is_empty() {
        (
            mean(&itl_samples_ms),
            percentile(&itl_samples_ms, 0.50),
            percentile(&itl_samples_ms, 0.99),
        )
    } else if final_completion_tokens > 1 {
        let fallback = decode_ms / ((final_completion_tokens - 1) as f64);
        (fallback, fallback, fallback)
    } else {
        (0.0, 0.0, 0.0)
    };

    SpeedTestStreamMetrics {
        stream_index,
        repeat,
        success: true,
        error: None,
        finish_reason: finish_reason.or_else(|| Some("stop".to_string())),
        target_prompt_tokens,
        prompt_tokens: final_prompt_tokens,
        completion_tokens: final_completion_tokens,
        cached_tokens,
        ttft_ms: round2(ttft_ms),
        total_time_ms: round2(total_ms),
        decode_time_ms: round2(decode_ms),
        itl_mean_ms: round2(itl_mean_ms),
        itl_p50_ms: round2(itl_p50_ms),
        itl_p99_ms: round2(itl_p99_ms),
        prefill_speed: round2(prefill_speed),
        decode_speed: round2(decode_speed),
        prompt_text: prompt_preview,
        output_content: if keep_detail && !out_text.is_empty() {
            Some(trim_utf8_chars(&out_text, 4096))
        } else {
            None
        },
        reasoning_content: if keep_detail && !reason_text.is_empty() {
            Some(trim_utf8_chars(&reason_text, 4096))
        } else {
            None
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn process_sse_event(
    ev: &Value,
    is_anthropic: bool,
    started: Instant,
    now_inst: Instant,
    keep_detail: bool,
    first_token_ms: &mut Option<f64>,
    last_token_at: &mut Option<Instant>,
    itl_samples_ms: &mut Vec<f64>,
    prompt_tokens: &mut Option<u64>,
    completion_tokens: &mut Option<u64>,
    cached_tokens: &mut u64,
    streamed_chars: &mut usize,
    token_events: &mut u64,
    finish_reason: &mut Option<String>,
    out_text: &mut String,
    reason_text: &mut String,
) {
    if is_anthropic {
        let ev_type = ev.get("type").and_then(Value::as_str).unwrap_or("");
        match ev_type {
            "message_start" => {
                if let Some(usage) = ev.get("message").and_then(|m| m.get("usage")) {
                    if let Some(inp) = usage.get("input_tokens").and_then(Value::as_u64) {
                        *prompt_tokens = Some(inp);
                    }
                    if let Some(cached) = usage
                        .get("cache_read_input_tokens")
                        .and_then(Value::as_u64)
                    {
                        *cached_tokens = cached;
                    }
                }
            }
            "content_block_delta" => {
                if let Some(delta) = ev.get("delta") {
                    let text_piece = delta.get("text").and_then(Value::as_str).unwrap_or("");
                    let think_piece = delta.get("thinking").and_then(Value::as_str).unwrap_or("");
                    let piece_len = text_piece.len() + think_piece.len();
                    if piece_len > 0 {
                        record_token_arrival(
                            started,
                            now_inst,
                            first_token_ms,
                            last_token_at,
                            itl_samples_ms,
                        );
                        *streamed_chars += piece_len;
                        *token_events += 1;
                        if keep_detail {
                            if !text_piece.is_empty() && out_text.len() < 8192 {
                                out_text.push_str(text_piece);
                            }
                            if !think_piece.is_empty() && reason_text.len() < 8192 {
                                reason_text.push_str(think_piece);
                            }
                        }
                    }
                }
            }
            "message_delta" => {
                if let Some(sr) = ev
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(Value::as_str)
                {
                    *finish_reason = Some(sr.to_string());
                }
                if let Some(out_toks) = ev
                    .get("usage")
                    .and_then(|u| u.get("output_tokens"))
                    .and_then(Value::as_u64)
                {
                    *completion_tokens = Some(out_toks);
                }
            }
            _ => {}
        }
        return;
    }

    // OpenAI-compatible SSE chunk
    if let Some(choice) = ev
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
    {
        if let Some(delta) = choice.get("delta") {
            let content = delta.get("content").and_then(Value::as_str).unwrap_or("");
            let reasoning = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let piece_len = content.len() + reasoning.len();
            if piece_len > 0 {
                record_token_arrival(
                    started,
                    now_inst,
                    first_token_ms,
                    last_token_at,
                    itl_samples_ms,
                );
                *streamed_chars += piece_len;
                *token_events += 1;
                if keep_detail {
                    if !content.is_empty() && out_text.len() < 8192 {
                        out_text.push_str(content);
                    }
                    if !reasoning.is_empty() && reason_text.len() < 8192 {
                        reason_text.push_str(reasoning);
                    }
                }
            }
        }
        if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
            *finish_reason = Some(fr.to_string());
        }
    }

    if let Some(usage) = ev.get("usage") {
        if let Some(pt) = usage.get("prompt_tokens").and_then(Value::as_u64) {
            *prompt_tokens = Some(pt);
        }
        if let Some(ct) = usage.get("completion_tokens").and_then(Value::as_u64) {
            *completion_tokens = Some(ct);
        }
        let cached = usage
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Value::as_u64)
            .or_else(|| usage.get("cached_tokens").and_then(Value::as_u64))
            .or_else(|| usage.get("cache_read_input_tokens").and_then(Value::as_u64));
        if let Some(c) = cached {
            *cached_tokens = c;
        }
    }
}

fn record_token_arrival(
    started: Instant,
    now_inst: Instant,
    first_token_ms: &mut Option<f64>,
    last_token_at: &mut Option<Instant>,
    itl_samples_ms: &mut Vec<f64>,
) {
    if first_token_ms.is_none() {
        *first_token_ms = Some(now_inst.duration_since(started).as_secs_f64() * 1000.0);
        *last_token_at = Some(now_inst);
    } else if let Some(prev) = *last_token_at {
        let gap_ms = now_inst.duration_since(prev).as_secs_f64() * 1000.0;
        itl_samples_ms.push(gap_ms);
        *last_token_at = Some(now_inst);
    }
}

pub fn aggregate_cell_results(
    prompt_length: usize,
    concurrency: usize,
    repeats: usize,
    streams: Vec<SpeedTestStreamMetrics>,
    batch_agg_prefill: &[f64],
    batch_agg_decode: &[f64],
) -> SpeedTestCellResult {
    let total_count = streams.len();
    let ok: Vec<&SpeedTestStreamMetrics> = streams.iter().filter(|s| s.success).collect();
    let ok_count = ok.len();
    let mut errors = Vec::new();
    for s in &streams {
        if let Some(ref e) = s.error {
            if !errors.contains(e) && errors.len() < 10 {
                errors.push(e.clone());
            }
        }
    }

    let mut ttfts: Vec<f64> = ok.iter().map(|s| s.ttft_ms).collect();
    ttfts.sort_by(|a, b| a.total_cmp(b));
    let mut itl_p50s: Vec<f64> = ok.iter().map(|s| s.itl_p50_ms).collect();
    itl_p50s.sort_by(|a, b| a.total_cmp(b));
    let mut itl_p99s: Vec<f64> = ok.iter().map(|s| s.itl_p99_ms).collect();
    itl_p99s.sort_by(|a, b| a.total_cmp(b));

    let prompt_tokens = mean(&ok.iter().map(|s| s.prompt_tokens as f64).collect::<Vec<_>>());
    let completion_tokens = mean(
        &ok.iter()
            .map(|s| s.completion_tokens as f64)
            .collect::<Vec<_>>(),
    );
    let cached_tokens = mean(&ok.iter().map(|s| s.cached_tokens as f64).collect::<Vec<_>>());
    let prefill_speed = mean(&ok.iter().map(|s| s.prefill_speed).collect::<Vec<_>>());
    let decode_speed = mean(&ok.iter().map(|s| s.decode_speed).collect::<Vec<_>>());
    let total_time_ms = mean(&ok.iter().map(|s| s.total_time_ms).collect::<Vec<_>>());
    let itl_mean = mean(&ok.iter().map(|s| s.itl_mean_ms).collect::<Vec<_>>());

    let agg_prefill = if !batch_agg_prefill.is_empty() {
        mean(batch_agg_prefill)
    } else {
        prefill_speed * (concurrency as f64)
    };
    let agg_decode = if !batch_agg_decode.is_empty() {
        mean(batch_agg_decode)
    } else {
        decode_speed * (concurrency as f64)
    };

    SpeedTestCellResult {
        prompt_length,
        concurrency,
        repeats,
        ok_count,
        total_count,
        errors,
        prompt_tokens: round2(prompt_tokens),
        completion_tokens: round2(completion_tokens),
        cached_tokens: round2(cached_tokens),
        ttft_ms: round2(mean(&ttfts)),
        ttft_p50_ms: round2(percentile(&ttfts, 0.50)),
        ttft_p99_ms: round2(percentile(&ttfts, 0.99)),
        itl_mean_ms: round2(itl_mean),
        itl_p50_ms: round2(percentile(&itl_p50s, 0.50)),
        itl_p99_ms: round2(percentile(&itl_p99s, 0.99)),
        prefill_speed: round2(prefill_speed),
        decode_speed: round2(decode_speed),
        output_speed: round2(decode_speed),
        aggregate_prefill_speed: round2(agg_prefill),
        aggregate_decode_speed: round2(agg_decode),
        total_time_ms: round2(total_time_ms),
        streams,
    }
}

pub fn compute_speedtest_summary(
    cells: &[SpeedTestCellResult],
    total_cells: usize,
    total_requests: usize,
) -> SpeedTestSummary {
    let ok_cells: Vec<&SpeedTestCellResult> = cells.iter().filter(|c| c.ok_count > 0).collect();
    let ok_requests: usize = cells.iter().map(|c| c.ok_count).sum();
    let executed: usize = cells.iter().map(|c| c.total_count).sum();
    let failed_requests = executed.saturating_sub(ok_requests);

    let total_prompt_tokens: u64 = cells
        .iter()
        .flat_map(|c| c.streams.iter())
        .filter(|s| s.success)
        .map(|s| s.prompt_tokens)
        .sum();
    let total_completion_tokens: u64 = cells
        .iter()
        .flat_map(|c| c.streams.iter())
        .filter(|s| s.success)
        .map(|s| s.completion_tokens)
        .sum();
    let total_cached_tokens: u64 = cells
        .iter()
        .flat_map(|c| c.streams.iter())
        .filter(|s| s.success)
        .map(|s| s.cached_tokens)
        .sum();

    let avg_ttft_ms = mean(&ok_cells.iter().map(|c| c.ttft_ms).collect::<Vec<_>>());
    let avg_itl_ms = mean(&ok_cells.iter().map(|c| c.itl_mean_ms).collect::<Vec<_>>());
    let avg_prefill_speed = mean(&ok_cells.iter().map(|c| c.prefill_speed).collect::<Vec<_>>());
    let avg_decode_speed = mean(&ok_cells.iter().map(|c| c.decode_speed).collect::<Vec<_>>());
    let peak_prefill_speed = ok_cells
        .iter()
        .map(|c| c.prefill_speed)
        .fold(0.0f64, f64::max);
    let peak_decode_speed = ok_cells
        .iter()
        .map(|c| c.decode_speed)
        .fold(0.0f64, f64::max);
    let peak_aggregate_decode_speed = ok_cells
        .iter()
        .map(|c| c.aggregate_decode_speed)
        .fold(0.0f64, f64::max);

    SpeedTestSummary {
        total_cells,
        completed_cells: cells.len(),
        total_requests,
        ok_requests,
        failed_requests,
        avg_ttft_ms: round2(avg_ttft_ms),
        avg_itl_ms: round2(avg_itl_ms),
        avg_prefill_speed: round2(avg_prefill_speed),
        avg_decode_speed: round2(avg_decode_speed),
        peak_prefill_speed: round2(peak_prefill_speed),
        peak_decode_speed: round2(peak_decode_speed),
        peak_aggregate_decode_speed: round2(peak_aggregate_decode_speed),
        total_prompt_tokens,
        total_completion_tokens,
        total_cached_tokens,
    }
}

fn history_record_key_id(rec: &Value) -> String {
    if let Some(n) = rec.get("id").and_then(Value::as_i64) {
        return n.to_string();
    }
    if let Some(s) = rec.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        return s.to_string();
    }
    now_ms().to_string()
}

fn history_record_sort_ts(rec: &Value) -> i64 {
    rec.get("id")
        .and_then(Value::as_i64)
        .or_else(|| {
            rec.get("id")
                .and_then(Value::as_str)
                .and_then(|s| s.parse::<i64>().ok())
        })
        .or_else(|| rec.get("createdAt").and_then(Value::as_i64))
        .or_else(|| rec.get("savedAt").and_then(Value::as_i64))
        .unwrap_or(0)
}

pub fn sanitize_speedtest_history_record(raw: &Value) -> AppResult<Value> {
    let Some(obj) = raw.as_object() else {
        return Err(AppError::BadRequest("测速历史记录必须为 JSON 对象".to_string()));
    };
    let numeric_id = obj
        .get("id")
        .and_then(Value::as_i64)
        .or_else(|| {
            obj.get("id")
                .and_then(Value::as_str)
                .and_then(|s| s.trim().parse::<i64>().ok())
        })
        .unwrap_or_else(now_ms);
    let keep_detail = obj
        .get("saveDetailContent")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let notes: String = obj
        .get("notes")
        .and_then(Value::as_str)
        .unwrap_or("")
        .chars()
        .take(2000)
        .collect();
    let timestamp = obj
        .get("timestamp")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format_epoch_ms_iso(numeric_id));

    let results: Vec<Value> = obj
        .get("results")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .map(|item| sanitize_speedtest_result_item(item, keep_detail))
                .collect()
        })
        .unwrap_or_default();

    let mut out = obj.clone();
    out.insert("id".to_string(), json!(numeric_id));
    out.insert("timestamp".to_string(), json!(timestamp));
    out.insert("notes".to_string(), json!(notes));
    out.insert("results".to_string(), Value::Array(results));
    out.entry("config".to_string())
        .or_insert_with(|| json!({}));
    out.entry("stats".to_string()).or_insert_with(|| json!({}));
    out.insert(
        "savedAt".to_string(),
        json!(obj.get("savedAt").and_then(Value::as_i64).unwrap_or_else(now_ms)),
    );
    Ok(Value::Object(out))
}

fn sanitize_speedtest_result_item(item: &Value, keep_detail: bool) -> Value {
    let Some(obj) = item.as_object() else {
        return item.clone();
    };
    let mut out = Map::new();
    for (k, v) in obj {
        match k.as_str() {
            "promptText" => {
                if keep_detail {
                    if let Some(s) = v.as_str() {
                        out.insert(k.clone(), json!(trim_utf8_chars(s, 2048)));
                    }
                }
            }
            "outputText" => {
                if keep_detail {
                    if let Some(s) = v.as_str() {
                        out.insert(k.clone(), json!(trim_utf8_chars(s, 4096)));
                    }
                }
            }
            "reasoningText" | "reasoningContent" => {
                if keep_detail {
                    if let Some(s) = v.as_str() {
                        out.insert("reasoningText".to_string(), json!(trim_utf8_chars(s, 4096)));
                    }
                }
            }
            "concurrentDetails" => {
                if let Some(details) = v.as_array() {
                    let clean_details: Vec<Value> = details
                        .iter()
                        .map(|d| {
                            let Some(dobj) = d.as_object() else {
                                return d.clone();
                            };
                            let mut dm = Map::new();
                            for (dk, dv) in dobj {
                                match dk.as_str() {
                                    "prompt_text" | "promptText" => {
                                        if keep_detail {
                                            if let Some(s) = dv.as_str() {
                                                dm.insert(dk.clone(), json!(trim_utf8_chars(s, 2048)));
                                            }
                                        }
                                    }
                                    "output_content"
                                    | "outputContent"
                                    | "reasoning_content"
                                    | "reasoningContent" => {
                                        if keep_detail {
                                            if let Some(s) = dv.as_str() {
                                                dm.insert(dk.clone(), json!(trim_utf8_chars(s, 4096)));
                                            }
                                        }
                                    }
                                    _ => {
                                        dm.insert(dk.clone(), dv.clone());
                                    }
                                }
                            }
                            Value::Object(dm)
                        })
                        .collect();
                    out.insert(k.clone(), Value::Array(clean_details));
                }
            }
            _ => {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    Value::Object(out)
}

fn list_merged_speedtest_history(db: &Db) -> AppResult<Vec<Value>> {
    let mut by_id: HashMap<String, Value> = HashMap::new();
    // Load legacy first so newer `speedtest:history:*` entries take precedence on same ID.
    for (_, val) in db.list_kv_prefix(LEGACY_SPEEDTEST_HISTORY_PREFIX)? {
        let id = history_record_key_id(&val);
        by_id.insert(id, val);
    }
    for (_, val) in db.list_kv_prefix(SPEEDTEST_HISTORY_PREFIX)? {
        let id = history_record_key_id(&val);
        by_id.insert(id, val);
    }
    let mut all: Vec<Value> = by_id.into_values().collect();
    all.sort_by(|a, b| history_record_sort_ts(b).cmp(&history_record_sort_ts(a)));
    all.truncate(MAX_SPEEDTEST_HISTORY);
    Ok(all)
}

fn prune_speedtest_history(db: &Db) -> AppResult<()> {
    let mut all_keys: Vec<(i64, String)> = Vec::new();
    for (k, v) in db.list_kv_prefix(SPEEDTEST_HISTORY_PREFIX)? {
        all_keys.push((history_record_sort_ts(&v), k));
    }
    for (k, v) in db.list_kv_prefix(LEGACY_SPEEDTEST_HISTORY_PREFIX)? {
        all_keys.push((history_record_sort_ts(&v), k));
    }
    if all_keys.len() <= MAX_SPEEDTEST_HISTORY {
        return Ok(());
    }
    all_keys.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, old_key) in all_keys.into_iter().skip(MAX_SPEEDTEST_HISTORY) {
        let _ = db.delete_kv(&old_key);
    }
    Ok(())
}

fn format_epoch_ms_iso(epoch_ms: i64) -> String {
    // Simple UTC timestamp without external `chrono` crate (civil_from_days algorithm).
    let secs = epoch_ms.div_euclid(1000);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02} {hour:02}:{minute:02}:{second:02} UTC")
}

// ============================================================================
// Part B: Original gengchaogit/llm_speedtest v3.5 Process Manager
// ============================================================================

fn open_private_speedtest_log(path: &Path) -> std::io::Result<fs::File> {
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

fn spawn_speedtest_log_drain<R>(stream: R, log_path: PathBuf)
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
            if let Ok(mut f) = open_private_speedtest_log(&log_path) {
                let _ = f.write_all(line.as_bytes());
            }
            line.clear();
        }
    });
}

pub struct OriginalSpeedTestManager {
    tools_python: String,
    app_dir: PathBuf,
    fallback_app_dir: PathBuf,
    server_script: PathBuf,
    port: u16,
    engine_port: u16,
    root_dir: PathBuf,
    probe_http: reqwest::Client,
    streaming_http: reqwest::Client,
    child: AsyncMutex<Option<Child>>,
    start_lock: AsyncMutex<()>,
    last_error: RwLock<Option<String>>,
}

impl OriginalSpeedTestManager {
    pub fn new(cfg: &ConsoleConfig) -> Self {
        let probe_http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_millis(800))
            .build()
            .unwrap_or_default();
        let streaming_http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_default();
        Self {
            tools_python: cfg.tools_python.clone(),
            app_dir: cfg.speedtest_app_dir.clone(),
            fallback_app_dir: cfg.root_dir.join("extensions").join("speedtest"),
            server_script: cfg.speedtest_server_script.clone(),
            port: cfg.speedtest_port,
            engine_port: cfg.engine_port,
            root_dir: cfg.root_dir.clone(),
            probe_http,
            streaming_http,
            child: AsyncMutex::new(None),
            start_lock: AsyncMutex::new(()),
            last_error: RwLock::new(None),
        }
    }

    pub fn resolve_app_dir(&self) -> Option<PathBuf> {
        let candidates = [
            self.app_dir.as_path(),
            self.fallback_app_dir.as_path(),
            Path::new("/data/extensions/speedtest"),
        ];
        for cand in candidates {
            if cand.join("llm_test_backend.py").is_file() {
                return Some(cand.to_path_buf());
            }
        }
        None
    }

    pub fn is_installed(&self) -> bool {
        self.resolve_app_dir().is_some()
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn server_script(&self) -> &Path {
        &self.server_script
    }

    pub fn last_error(&self) -> Option<String> {
        self.last_error.read().clone()
    }

    pub fn streaming_http(&self) -> &reqwest::Client {
        &self.streaming_http
    }

    pub async fn is_running(&self) -> bool {
        let mut guard = self.child.lock().await;
        if let Some(ref mut ch) = *guard {
            match ch.try_wait() {
                Ok(None) => return true,
                _ => {
                    *guard = None;
                }
            }
        }
        false
    }

    pub async fn status(&self) -> (bool, bool, Option<String>) {
        let installed = self.is_installed();
        let running = self.is_running().await;
        let err = if running { None } else { self.last_error() };
        (installed, running, err)
    }

    /// Persist the active engine API key to `<root_dir>/engine-key.current` (mode 0600) so
    /// `original-test-server.py` can inject real loopback auth without exposing the secret to DOM.
    pub fn sync_engine_key_file(&self, engine_api_key: &str) {
        let key_path = self.root_dir.join("engine-key.current");
        let _ = atomic_write_private(&key_path, engine_api_key.as_bytes());
    }

    pub async fn ensure_started(&self, engine_api_key: &str) -> AppResult<u16> {
        self.sync_engine_key_file(engine_api_key);
        if self.is_running().await {
            return Ok(self.port);
        }

        let _guard = self.start_lock.lock().await;
        if self.is_running().await {
            return Ok(self.port);
        }

        let app_dir = self.resolve_app_dir().ok_or_else(|| {
            let msg = format!(
                "未检测到原版 LLM SpeedTest v3.5 组件 (期望 {}/llm_test_backend.py)",
                self.app_dir.display()
            );
            *self.last_error.write() = Some(msg.clone());
            AppError::ServiceUnavailable(msg)
        })?;
        if !self.server_script.is_file() {
            let msg = format!(
                "未找到 SpeedTest 启动桥接脚本: {}",
                self.server_script.display()
            );
            *self.last_error.write() = Some(msg.clone());
            return Err(AppError::ServiceUnavailable(msg));
        }

        let logs_dir = self.root_dir.join("logs");
        let _ = fs::create_dir_all(&logs_dir);
        set_private_dir_perms(&logs_dir);
        let log_path = logs_dir.join("speedtest-app.log");
        let _ = open_private_speedtest_log(&log_path);
        let key_file = self.root_dir.join("engine-key.current");
        let local_engine_hosts = collect_local_engine_hosts();

        let mut cmd = Command::new(&self.tools_python);
        cmd.arg(&self.server_script)
            .arg("speedtest")
            .arg(&app_dir)
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("SM75_SPEEDTEST_PORT", self.port.to_string())
            .env("SM75_ENGINE_PORT", self.engine_port.to_string())
            .env("SM75_ENGINE_KEY_FILE", &key_file)
            .env("SM75_LOCAL_ENGINE_HOSTS", &local_engine_hosts)
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        cmd.process_group(0);

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let msg = format!("启动原版 LLM SpeedTest 后端失败 ({}): {e}", self.tools_python);
                *self.last_error.write() = Some(msg.clone());
                return Err(AppError::ServiceUnavailable(msg));
            }
        };

        if let Some(stdout) = child.stdout.take() {
            spawn_speedtest_log_drain(stdout, log_path.clone());
        }
        if let Some(stderr) = child.stderr.take() {
            spawn_speedtest_log_drain(stderr, log_path);
        }

        let port_url = format!("http://127.0.0.1:{}/api/port", self.port);
        let root_url = format!("http://127.0.0.1:{}/", self.port);
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut ready = false;

        while Instant::now() < deadline {
            if let Ok(Some(st)) = child.try_wait() {
                let msg = format!("原版 LLM SpeedTest 后端在就绪前退出 ({st})");
                *self.last_error.write() = Some(msg.clone());
                return Err(AppError::ServiceUnavailable(msg));
            }
            if let Ok(resp) = self.probe_http.get(&port_url).send().await {
                if resp.status().is_success() {
                    ready = true;
                    break;
                }
            }
            if let Ok(resp) = self.probe_http.get(&root_url).send().await {
                if resp.status().is_success() {
                    ready = true;
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(150)).await;
        }

        if !ready {
            terminate_child_process(&mut child).await;
            let msg = format!(
                "原版 LLM SpeedTest 后端启动超时 (10s, port={})",
                self.port
            );
            *self.last_error.write() = Some(msg.clone());
            return Err(AppError::ServiceUnavailable(msg));
        }

        *self.child.lock().await = Some(child);
        *self.last_error.write() = None;
        Ok(self.port)
    }

    pub async fn restart(&self, engine_api_key: &str) -> AppResult<u16> {
        self.shutdown().await;
        self.ensure_started(engine_api_key).await
    }

    pub async fn shutdown(&self) {
        let mut guard = self.child.lock().await;
        if let Some(mut ch) = guard.take() {
            terminate_child_process(&mut ch).await;
        }
    }
}

/// Parse local host IPv4 addresses (`.../32 host LOCAL`) from Linux `/proc/net/fib_trie`.
pub fn parse_proc_fib_trie_local_ipv4s(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut prev_ip: Option<String> = None;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.contains("/32 host LOCAL") {
            if let Some(ip) = prev_ip.take() {
                if seen.insert(ip.clone()) {
                    out.push(ip);
                }
            }
            continue;
        }
        // Lines look like: `|-- <local-ipv4>` or `+-- 127.0.0.1`
        if let Some(candidate) = trimmed.split_whitespace().last() {
            if candidate.parse::<std::net::Ipv4Addr>().is_ok() {
                prev_ip = Some(candidate.to_string());
                continue;
            }
        }
        if !trimmed.starts_with('/') {
            prev_ip = None;
        }
    }
    out
}

/// Parse local IPv6 interface addresses from Linux `/proc/net/if_inet6`.
pub fn parse_proc_if_inet6_addrs(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for line in raw.lines() {
        let Some(hex_addr) = line.split_whitespace().next() else {
            continue;
        };
        if hex_addr.len() != 32 || !hex_addr.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let mut octets = [0u8; 16];
        let mut ok = true;
        for (i, slot) in octets.iter_mut().enumerate() {
            match u8::from_str_radix(&hex_addr[i * 2..i * 2 + 2], 16) {
                Ok(b) => *slot = b,
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            let ip = std::net::Ipv6Addr::from(octets);
            if !ip.is_unspecified() && !ip.is_multicast() {
                let s = ip.to_string();
                if seen.insert(s.clone()) {
                    out.push(s);
                }
            }
        }
    }
    out
}

/// Enumerate ALL local container interface IPv4/IPv6 addresses (zero extra crates) plus
/// loopback aliases and `SM75_CONSOLE_PUBLIC_HOST` / `SM75_CONTAINER_IP`, returned as
/// a comma-separated list for `SM75_LOCAL_ENGINE_HOSTS`.
pub fn collect_local_engine_hosts() -> String {
    let mut hosts: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push_host = |raw: &str| {
        let trimmed = raw.trim().trim_matches(|c| c == '[' || c == ']');
        if trimmed.is_empty() || trimmed.contains(char::is_whitespace) {
            return;
        }
        let lower = trimmed.to_ascii_lowercase();
        if seen.insert(lower.clone()) {
            hosts.push(lower);
        }
    };

    push_host("127.0.0.1");
    push_host("localhost");
    push_host("::1");

    for env_key in [
        "SM75_LOCAL_ENGINE_HOSTS",
        "SM75_CONSOLE_PUBLIC_HOST",
        "SM75_CONTAINER_IP",
    ] {
        if let Ok(val) = std::env::var(env_key) {
            for part in val.split(',') {
                push_host(part);
            }
        }
    }

    if let Ok(raw) = fs::read_to_string("/proc/net/fib_trie") {
        for ip in parse_proc_fib_trie_local_ipv4s(&raw) {
            push_host(&ip);
        }
    }
    if let Ok(raw) = fs::read_to_string("/proc/net/if_inet6") {
        for ip in parse_proc_if_inet6_addrs(&raw) {
            push_host(&ip);
        }
    }
    // Non-Linux / container fallback: UDP route probe + `hostname -I`
    if let Ok(sock) = std::net::UdpSocket::bind("0.0.0.0:0") {
        if sock.connect("8.8.8.8:80").is_ok() {
            if let Ok(local) = sock.local_addr() {
                push_host(&local.ip().to_string());
            }
        }
    }
    if let Ok(out) = std::process::Command::new("hostname").arg("-I").output() {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            for tok in stdout.split_whitespace() {
                if tok.parse::<std::net::IpAddr>().is_ok() {
                    push_host(tok);
                }
            }
        }
    }

    hosts.join(",")
}

// ============================================================================
// Unified Facade for AppState Integration
// ============================================================================

pub struct BenchmarksService {
    pub speedtest: SpeedTestManager,
    pub speedtest_app: OriginalSpeedTestManager,
}

impl BenchmarksService {
    pub fn new(
        cfg: &ConsoleConfig,
        db: Arc<Db>,
        sse: Arc<SseHub>,
        http: reqwest::Client,
    ) -> Self {
        let speedtest = SpeedTestManager::new(cfg, Arc::clone(&db), Arc::clone(&sse), http);
        let speedtest_app = OriginalSpeedTestManager::new(cfg);
        Self {
            speedtest,
            speedtest_app,
        }
    }

    pub fn extension_status(&self, kind: &str) -> AppResult<Value> {
        match kind.trim().to_ascii_lowercase().as_str() {
            "speedtest" | "throughput" => {
                let enabled = self.speedtest.is_enabled();
                let app_installed = self.speedtest_app.is_installed();
                Ok(json!({
                    "kind": "speedtest",
                    "name": "gengchaogit/llm_speedtest v3.5 + SM75 SpeedTest",
                    "engine": if app_installed { "llm_speedtest_v3.5" } else { "rust-native" },
                    "builtIn": true,
                    "enabled": enabled,
                    "installed": true,
                    "appInstalled": app_installed,
                    "ready": true,
                    "installing": false,
                    "manifest": {
                        "engine": "sm75-console",
                        "lengths": [32, 131072],
                        "maxConcurrency": SPEEDTEST_MAX_CONCURRENCY,
                        "historyLimit": MAX_SPEEDTEST_HISTORY,
                    }
                }))
            }
            other => Err(AppError::BadRequest(format!(
                "不支持的评测扩展类型: {other}（仅支持 speedtest）"
            ))),
        }
    }

    pub async fn extension_toggle_or_deploy(&self, kind: &str, action: &str) -> AppResult<Value> {
        let norm_kind = kind.trim().to_ascii_lowercase();
        if norm_kind != "speedtest" && norm_kind != "throughput" {
            return Err(AppError::BadRequest(format!(
                "不支持的评测扩展类型: {kind}（仅支持 speedtest）"
            )));
        }
        let norm_action = action.trim().to_ascii_lowercase();
        if !matches!(norm_action.as_str(), "install" | "enable" | "disable") {
            return Err(AppError::BadRequest(
                "扩展操作仅支持 install、enable 或 disable".to_string(),
            ));
        }
        let enabled = norm_action != "disable";
        self.speedtest.set_enabled(enabled)?;
        self.extension_status("speedtest")
    }

    pub fn list_extensions(&self) -> AppResult<Value> {
        Ok(json!({
            "speedtest": self.extension_status("speedtest")?,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::header;
    use axum::response::Response;
    use axum::routing::post;
    use axum::Router;
    use tokio::net::TcpListener;

    #[test]
    fn test_speedtest_config_validation() {
        let def = SpeedTestConfig::default().normalized().unwrap();
        assert_eq!(def.lengths, vec![512, 1024, 2048, 4096, 8192, 16384]);
        assert_eq!(def.concurrencies, vec![1]);
        assert_eq!(def.api_mode, "openai");

        let mut bad_len = SpeedTestConfig::default();
        bad_len.lengths = vec![16];
        assert!(bad_len.normalized().is_err());

        let mut bad_conc = SpeedTestConfig::default();
        bad_conc.concurrencies = vec![17];
        assert!(bad_conc.normalized().is_err());

        let mut bad_mode = SpeedTestConfig::default();
        bad_mode.api_mode = "grpc".to_string();
        assert!(bad_mode.normalized().is_err());
    }

    #[test]
    fn test_deterministic_non_repeating_prompt_and_nonce_isolation() {
        let p1 = generate_speedtest_prompt(512, 42, "runA-S0", true);
        let p2 = generate_speedtest_prompt(512, 42, "runA-S1", true);
        let p1_repeat = generate_speedtest_prompt(512, 42, "runA-S0", true);
        assert_eq!(p1, p1_repeat);
        assert_ne!(p1, p2);
        assert!(p1.starts_with("[Run:runA-S0]"));
        assert!(p2.starts_with("[Run:runA-S1]"));
        // Verify no immediate adjacent duplicate words in body
        let body = p1.split_once('\n').unwrap().1;
        let words: Vec<&str> = body.split_whitespace().collect();
        assert!(words.len() > 480);
        for win in words.windows(2) {
            assert_ne!(win[0], win[1]);
        }
    }

    #[tokio::test]
    async fn test_speedtest_manager_concurrent_sse_and_history_persistence() {
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                let sse_payload = concat!(
                    "data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"}}]}\n\n",
                    "data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\" world\"}}]}\n\n",
                    "data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"!\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":16,\"prompt_tokens_details\":{\"cached_tokens\":8}}}\n\n",
                    "data: [DONE]\n\n"
                );
                Response::builder()
                    .status(200)
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(Body::from(sse_payload))
                    .unwrap()
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let tmp = std::env::temp_dir().join(format!("sm75-st-test-{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let cfg = ConsoleConfig {
            root_dir: tmp.clone(),
            engine_port: addr.port(),
            ..ConsoleConfig::default()
        };
        let db = Arc::new(Db::open(&tmp).unwrap());
        let sse = Arc::new(SseHub::new());
        let http = reqwest::Client::new();
        let mgr = SpeedTestManager::new(&cfg, Arc::clone(&db), sse, http);

        // Seed a legacy v0.2.1 history record to confirm seamless merge
        db.set_kv(
            "legacy:speedtest-history:1700000000000",
            &json!({
                "id": 1700000000000i64,
                "timestamp": "2023-11-14 22:13:20 UTC",
                "notes": "v0.2.1 baseline",
                "config": { "modelName": "legacy-model" },
                "results": [],
                "stats": {}
            }),
        )
        .unwrap();

        let mut rx = mgr.subscribe();
        let run_cfg = SpeedTestConfig {
            lengths: vec![64],
            concurrencies: vec![2],
            max_tokens: 16,
            repeats: 1,
            warmup: false,
            note: Some("rust-engine-test".to_string()),
            ..SpeedTestConfig::default()
        };
        let started = mgr
            .start(run_cfg, Some("test-model"), "", Some("p1"), Some("Test Profile"))
            .await
            .unwrap();
        assert_eq!(started.state, "running");

        let mut completed_ev = None;
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if let Ok(Ok(ev)) = tokio::time::timeout(Duration::from_secs(2), rx.recv()).await {
                if ev.kind == "completed" || ev.kind == "failed" {
                    completed_ev = Some(ev);
                    break;
                }
            }
        }
        let ev = completed_ev.expect("received terminal SpeedTest event");
        assert_eq!(ev.kind, "completed");
        assert_eq!(ev.completed_requests, 2);

        // Wait briefly for guard cleanup & DB persistence
        tokio::time::sleep(Duration::from_millis(50)).await;
        let history = mgr.list_history().unwrap();
        assert_eq!(history.len(), 2);
        assert_eq!(history[0]["notes"], "rust-engine-test");
        assert_eq!(history[0]["cells"][0]["okCount"], 2);
        assert_eq!(history[0]["cells"][0]["cachedTokens"], 8.0);
        assert_eq!(history[1]["notes"], "v0.2.1 baseline");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn test_bench_cancel_handle_pre_triggered_and_concurrent_no_lost_wakeup() {
        // Triggering before `.cancelled().await` (lost-wakeup scenario with Notify) must resolve immediately.
        let pre = BenchCancelHandle::new();
        pre.trigger();
        assert!(pre.is_cancelled());
        tokio::time::timeout(Duration::from_millis(100), pre.cancelled())
            .await
            .expect("pre-triggered BenchCancelHandle must resolve immediately");

        // Triggering concurrently wakes multiple concurrent subscribers reliably.
        let shared = BenchCancelHandle::new();
        let w1 = Arc::clone(&shared);
        let w2 = Arc::clone(&shared);
        let t1 = tokio::spawn(async move { w1.cancelled().await });
        let t2 = tokio::spawn(async move { w2.cancelled().await });
        tokio::time::sleep(Duration::from_millis(15)).await;
        shared.trigger();
        tokio::time::timeout(Duration::from_secs(1), async {
            t1.await.unwrap();
            t2.await.unwrap();
        })
        .await
        .expect("all concurrent subscribers must wake on cancel");
        assert!(shared.is_cancelled());
    }

    #[test]
    fn test_local_engine_host_parsers_extract_ipv4_and_ipv6() {
        let fib = "\
Local:\n\
  +-- 127.0.0.0/8 2 0 2\n\
     |-- 127.0.0.1\n\
        /32 host LOCAL\n\
  +-- 198.51.100.0/24 2 0 2\n\
     |-- 198.51.100.4\n\
        /32 host LOCAL\n\
     |-- 198.51.100.255\n\
        /32 link BROADCAST\n";
        let v4 = parse_proc_fib_trie_local_ipv4s(fib);
        assert_eq!(v4, vec!["127.0.0.1".to_string(), "198.51.100.4".to_string()]);

        let inet6 = "\
00000000000000000000000000000001 01 80 10 80       lo\n\
fe800000000000000242ac1200040000 02 40 20 80     eth0\n";
        let v6 = parse_proc_if_inet6_addrs(inet6);
        assert!(v6.contains(&"::1".to_string()));
        assert_eq!(v6.len(), 2);

        let hosts = collect_local_engine_hosts();
        assert!(hosts.contains("127.0.0.1"));
        assert!(hosts.contains("localhost"));
        assert!(hosts.contains("::1"));
    }
}
