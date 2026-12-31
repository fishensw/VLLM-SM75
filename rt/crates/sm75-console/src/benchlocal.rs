use crate::config::{
    atomic_write_private, now_ms, set_private_dir_perms, sha256_hex, AppError, AppResult,
    ConsoleConfig,
};
use crate::db::{BenchLocalCaseRecord, BenchLocalRunRecord, BenchLocalSuiteRecord, Db};
use crate::hardware::read_local_pstate_state;
use crate::rt_schema::ProfileRecord;
use crate::sse::SseHub;
use parking_lot::RwLock;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::watch;
use uuid::Uuid;

pub const EXECUTION_ROLES: &[&str] = &["bugfind-15", "cli-40", "hermesagent-20"];
pub const BENCHLOCAL_REPORT_KIND: &str = "sm75.benchlocal.report";
pub const BENCHLOCAL_PROTOCOL: &str = "sm75-native-v1";
pub const MAX_IMPORT_REPORT_BYTES: usize = 24 * 1024 * 1024;
const MAX_IMPORT_STRING_BYTES: usize = 2 * 1024 * 1024;
const MAX_IMPORT_DEPTH: usize = 30;
const BENCH_TERMINAL_STATES: &[&str] = &["completed", "failed", "cancelled", "interrupted"];
const RESUMABLE_STATES: &[&str] = &["interrupted", "failed", "cancelled"];
const VALID_RESULT_STATUSES: &[&str] = &["pass", "partial", "fail", "error", "cancelled"];
const DEFAULT_REQUEST_TIMEOUT_SECS: u64 = 300;
const MAX_REQUEST_TIMEOUT_SECS: u64 = 3600;
const BENCH_HARD_CAP_SECS: u64 = 24 * 3600;
const BENCH_ZERO_PROGRESS_WATCHDOG_SECS: u64 = 45 * 60;
const BENCH_SSE_HEARTBEAT_SECS: u64 = 15;
const READINESS_CACHE_TTL: Duration = Duration::from_secs(15);

/// Full context for launching a BenchLocal evaluation run against the live `sm75-rt` engine.
#[derive(Debug, Clone)]
pub struct BenchRunContext {
    pub active_model: String,
    pub model_name: String,
    pub profile_id: Option<String>,
    pub profile_name: String,
    pub engine_api_key: String,
    pub profile: Option<ProfileRecord>,
    pub max_model_len: Option<u64>,
    pub effective_tuning: Option<Value>,
}

/// Inline ESM driver that runs `benchlocal-native.mjs` in a managed Node subprocess
/// while reading config (including `engineKey`) strictly from stdin (never CLI argv).
///
/// Key contract guarantees (Beta10 event-driven architecture):
/// 1. Calls `tuneHttpServer(server)` from `benchlocal-proxy.mjs` (`requestTimeout=0, headersTimeout=0, keepAliveTimeout=65000`).
/// 2. Streams discrete `SM75_BENCH_EVENT <json>` lines via `onEvent` — ZERO 1s `SM75_BENCH_STATE` polling and ZERO multi-100 MB `SM75_BENCH_FINAL` dumps.
/// 3. For in-place resume (`spec.payload?.resume?.runId`), preserves `<jobs>/<runId>` intact and never monkey-patches `crypto.randomUUID`; `bench.start()` natively honors `payload.resume`.
/// 4. For fresh runs, binds `bench.start()`'s initial `runId` (call #1) and `fixtureId` (call #2) to `spec.runId` / `spec.fixtureId` so Rust SQLite and Node disk share a single UUID.
const BENCHLOCAL_NODE_DRIVER: &str = r#"
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const chunks = [];
for await (const c of process.stdin) chunks.push(c);
const spec = JSON.parse(Buffer.concat(chunks).toString('utf8'));
const scriptUrl = pathToFileURL(spec.scriptPath);
const { BenchLocal } = await import(scriptUrl.href);
const { tuneHttpServer } = await import(new URL('./benchlocal-proxy.mjs', scriptUrl).href);

const rawUrl = String(spec.url || spec.engineUrl || '').trim().replace(/\/+$/, '');
const engineBaseUrl = rawUrl.endsWith('/v1') ? rawUrl.slice(0, -3) : rawUrl;
if (!engineBaseUrl) {
  throw new Error('BenchLocal 缺少引擎访问地址 context.url');
}

let bench = null;
const server = http.createServer((req, res) => {
  if (!bench) { res.writeHead(503); res.end('not ready'); return; }
  bench.proxy.handle(req, res);
});
tuneHttpServer(server);
await new Promise((resolve, reject) => {
  server.once('error', reject);
  server.listen(0, '127.0.0.1', resolve);
});
const port = server.address().port;
const proxyBase = `http://127.0.0.1:${port}/benchlocal-inference/v1`;
bench = new BenchLocal(spec.rootDir, {
  runtime: spec.runtimeDir,
  proxyLocal: proxyBase,
  proxyDocker: proxyBase,
  onEvent: (ev) => {
    try {
      process.stdout.write(`SM75_BENCH_EVENT ${JSON.stringify(ev)}\n`);
    } catch {}
  },
});

const isResume = Boolean(spec.payload?.resume?.runId);

// Only clear a stale directory on fresh runs; NEVER delete existing job artifacts on resume.
if (spec.runId && !isResume) {
  const preDir = path.join(spec.rootDir, 'benchlocal', 'jobs', spec.runId);
  if (fs.existsSync(preDir)) {
    fs.rmSync(preDir, { recursive: true, force: true });
    bench.records.delete(spec.runId);
  }
}

let activeRowId = null;
const cancelAll = async (reason) => {
  try {
    if (activeRowId && bench.busy) await bench.cancel(activeRowId, reason);
  } catch {}
};
process.on('SIGTERM', () => { void cancelAll('评测已取消'); });
process.on('SIGINT', () => { void cancelAll('评测已取消'); });

// On fresh runs ONLY, bind bench.start()'s initial runId (call #1) and fixtureId (call #2)
// so Rust SQLite and Node disk share a single UUID directory.
// On resume, bench.start() natively honors payload.resume.{runId, fixtureId, skipCases, priorResults}.
const origRandomUUID = crypto.randomUUID.bind(crypto);
let uuidCallCount = 0;
let restored = false;
const restoreUuid = () => {
  if (!restored) {
    crypto.randomUUID = origRandomUUID;
    restored = true;
  }
};
if (spec.runId && !isResume) {
  crypto.randomUUID = () => {
    uuidCallCount += 1;
    if (uuidCallCount === 1) {
      return spec.runId;
    }
    if (uuidCallCount === 2) {
      restoreUuid();
      return spec.fixtureId || origRandomUUID();
    }
    restoreUuid();
    return origRandomUUID();
  };
}

try {
  let row;
  try {
    row = await bench.start(spec.payload, {
      url: engineBaseUrl,
      model: spec.model,
      modelName: spec.modelName || spec.model,
      profileName: spec.profileName,
      profile: spec.profileId || null,
      engineKey: spec.engineKey,
      capabilities: spec.capabilities || { toggle: false, budget: false, effort: [], parser: null, reason: '' },
      snapshot: spec.snapshot || {},
      identity: spec.identity || { engine: 'sm75-rt', version: spec.version || 'v0.2.2' },
    });
  } finally {
    restoreUuid();
  }
  activeRowId = row.id;
  while (bench.busy) {
    await new Promise(r => setTimeout(r, 250));
  }
} finally {
  restoreUuid();
  await bench.close().catch(() => {});
  if (!isResume && activeRowId && spec.runId && activeRowId !== spec.runId) {
    const strayDir = path.join(spec.rootDir, 'benchlocal', 'jobs', activeRowId);
    try { fs.rmSync(strayDir, { recursive: true, force: true }); } catch {}
  }
  server.closeAllConnections?.();
  await new Promise(r => server.close(r));
}
"#;

struct CancelHandle {
    tx: watch::Sender<bool>,
    _rx: watch::Receiver<bool>,
}

impl CancelHandle {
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

/// Unconditional drop guard guaranteeing `active_job_id` is ALWAYS cleared AFTER the
/// subprocess exits, terminal status is persisted ONLY into SQLite `benchlocal_runs` and
/// incomplete `benchlocal_suites` (NEVER overwriting disk `meta.json`), `done_tx` wakes
/// any awaiting `cancel_run`, and `benchlocal_event` + `job_update` SSE are broadcast.
struct ActiveJobGuard {
    run_id: String,
    db: Arc<Db>,
    records: Arc<RwLock<HashMap<String, Value>>>,
    active_job_id: Arc<RwLock<Option<String>>>,
    active_cancel: Arc<RwLock<Option<Arc<CancelHandle>>>>,
    active_done: Arc<RwLock<Option<watch::Receiver<bool>>>>,
    done_tx: watch::Sender<bool>,
    sse: Arc<SseHub>,
    cancel: Arc<CancelHandle>,
}

impl Drop for ActiveJobGuard {
    fn drop(&mut self) {
        let now = now_ms();
        let mut final_meta: Option<(String, i64, i64, Option<String>)> = None;
        let fallback_suite_state = if self.cancel.is_cancelled() {
            "cancelled"
        } else {
            "interrupted"
        };

        if let Ok(Some(mut run)) = self.db.get_benchlocal_run(&self.run_id) {
            if !BENCH_TERMINAL_STATES.contains(&run.state.as_str()) {
                let next_state = fallback_suite_state;
                run.state = next_state.to_string();
                run.updated_at = now;
                run.completed_at = Some(now);
                if next_state != "cancelled" && run.error.as_deref().unwrap_or("").is_empty() {
                    run.error = Some("BenchLocal 评测任务异常中止".to_string());
                }
                let _ = self.db.upsert_benchlocal_run(&run);
                final_meta = Some((
                    run.state.clone(),
                    run.done,
                    run.total,
                    run.error.clone(),
                ));
            }
            let suite_target = if run.state == "cancelled" {
                "cancelled"
            } else {
                "interrupted"
            };
            let _ = self
                .db
                .transition_incomplete_benchlocal_suites(&self.run_id, suite_target, now);
        }

        {
            let mut map = self.records.write();
            if let Some(row) = map.get_mut(&self.run_id) {
                let state = row
                    .get("state")
                    .and_then(Value::as_str)
                    .unwrap_or("running")
                    .to_string();
                let suite_target = if state == "cancelled" || self.cancel.is_cancelled() {
                    "cancelled"
                } else {
                    "interrupted"
                };
                transition_incomplete_row_suites(row, suite_target);
                if !BENCH_TERMINAL_STATES.contains(&state.as_str()) {
                    let next_state = final_meta
                        .as_ref()
                        .map(|(s, _, _, _)| s.as_str())
                        .unwrap_or(fallback_suite_state);
                    let done = row.get("done").and_then(Value::as_i64).unwrap_or(0);
                    let total = row.get("total").and_then(Value::as_i64).unwrap_or(0);
                    let err_msg = final_meta
                        .as_ref()
                        .and_then(|(_, _, _, e)| e.clone())
                        .or_else(|| {
                            row.get("error")
                                .and_then(Value::as_str)
                                .map(str::to_string)
                        })
                        .or_else(|| {
                            if next_state != "cancelled" {
                                Some("BenchLocal 评测任务异常中止".to_string())
                            } else {
                                None
                            }
                        });
                    if let Some(obj) = row.as_object_mut() {
                        obj.insert("state".to_string(), json!(next_state));
                        obj.insert("completed".to_string(), json!(now));
                        obj.insert("updatedAt".to_string(), json!(now));
                        obj.remove("current");
                        if let Some(ref e) = err_msg {
                            obj.insert("error".to_string(), json!(e));
                        }
                    }
                    if final_meta.is_none() {
                        final_meta = Some((next_state.to_string(), done, total, err_msg));
                    }
                }
            }
        }

        // Release the single active-job slot ONLY if still held by this exact run_id,
        // then wake any `cancel_run` awaiting runner exit.
        {
            let mut active = self.active_job_id.write();
            if active.as_deref() == Some(self.run_id.as_str()) {
                *active = None;
                *self.active_cancel.write() = None;
                *self.active_done.write() = None;
            }
        }
        let _ = self.done_tx.send(true);

        if let Some((final_state, done, total, err_msg)) = final_meta {
            self.sse.emit(
                "benchlocal_event",
                json!({
                    "event": "run_done",
                    "runId": self.run_id,
                    "state": final_state,
                    "done": done,
                    "total": total,
                    "error": err_msg,
                    "updatedAt": now,
                }),
            );
            self.sse.emit_job_update(json!({
                "id": self.run_id,
                "kind": "benchlocal",
                "state": final_state,
                "done": done,
                "total": total,
                "updatedAt": now,
            }));
        }
    }
}

pub struct BenchLocalClient {
    root_dir: PathBuf,
    engine_base_url: String,
    socket_path: PathBuf,
    runtime_dir: PathBuf,
    jobs_dir: PathBuf,
    version: String,
    db: Arc<Db>,
    sse: Arc<SseHub>,
    records: Arc<RwLock<HashMap<String, Value>>>,
    active_job_id: Arc<RwLock<Option<String>>>,
    active_cancel: Arc<RwLock<Option<Arc<CancelHandle>>>>,
    active_done: Arc<RwLock<Option<watch::Receiver<bool>>>>,
    readiness_cache: Arc<RwLock<Option<(Instant, Value)>>>,
    broker_probe_lock: Arc<tokio::sync::Mutex<()>>,
}

impl BenchLocalClient {
    pub fn new(cfg: &ConsoleConfig, db: Arc<Db>, sse: Arc<SseHub>) -> Self {
        let jobs_dir = cfg.root_dir.join("benchlocal").join("jobs");
        let _ = fs::create_dir_all(&jobs_dir);
        set_private_dir_perms(&jobs_dir);

        let catalog = fs::read_to_string(cfg.benchlocal_runtime_dir.join("catalog.json"))
            .ok()
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
            .unwrap_or_else(|| {
                json!({
                    "schema": 2,
                    "protocol": BENCHLOCAL_PROTOCOL,
                    "packs": []
                })
            });

        let mut known_ids: HashSet<String> = HashSet::new();
        let mut records: HashMap<String, Value> = HashMap::new();

        // 1. Recover durable SQLite runs first; mark any previously running run as `interrupted`
        //    without ever touching or overwriting disk `traces/` or `events.jsonl`.
        if let Ok(db_runs) = db.list_benchlocal_runs(500) {
            for mut run in db_runs {
                known_ids.insert(run.id.clone());
                if !BENCH_TERMINAL_STATES.contains(&run.state.as_str()) {
                    let now = now_ms();
                    run.state = "interrupted".to_string();
                    if run.error.as_deref().unwrap_or("").is_empty() {
                        run.error = Some("服务重启，评测中断".to_string());
                    }
                    run.updated_at = now;
                    run.completed_at = Some(now);
                    let _ = db.upsert_benchlocal_run(&run);
                    let _ = db.transition_incomplete_benchlocal_suites(&run.id, "interrupted", now);
                }
                let suites = db.get_benchlocal_suites(&run.id).unwrap_or_default();
                let cases = db.get_benchlocal_cases(&run.id, None).unwrap_or_default();
                let light = assemble_run_from_db(&run, &suites, &cases, &catalog);
                records.insert(run.id.clone(), light);
            }
        }

        // 2. Reconcile any legacy / pre-beta10 disk job directories missing from SQLite.
        //    Backfill SQLite from `meta.json` or `manifest.json` + `events.jsonl`, keeping
        //    only lightweight summaries (<50 KB) in memory and NEVER clobbering disk traces.
        if let Ok(entries) = fs::read_dir(&jobs_dir) {
            for entry in entries.flatten() {
                let id = entry.file_name().to_string_lossy().to_string();
                if Uuid::parse_str(&id).is_err() || known_ids.contains(&id) {
                    continue;
                }
                if let Some(mut val) = reconstruct_disk_run(&jobs_dir, &id) {
                    let state = val
                        .get("state")
                        .and_then(Value::as_str)
                        .unwrap_or("interrupted");
                    if !BENCH_TERMINAL_STATES.contains(&state) {
                        if let Some(obj) = val.as_object_mut() {
                            obj.insert("state".to_string(), json!("interrupted"));
                            obj.insert("error".to_string(), json!("服务重启，评测中断"));
                            obj.insert("completed".to_string(), json!(now_ms()));
                        }
                    }
                    let _ = persist_row_to_sqlite(&db, &val);
                    records.insert(id, strip_heavy_row_fields(&val));
                }
            }
        }

        Self {
            root_dir: cfg.root_dir.clone(),
            engine_base_url: strip_v1_suffix(&cfg.engine_base_url()),
            socket_path: cfg.bench_socket.clone(),
            runtime_dir: cfg.benchlocal_runtime_dir.clone(),
            jobs_dir,
            version: cfg.version.clone(),
            db,
            sse,
            records: Arc::new(RwLock::new(records)),
            active_job_id: Arc::new(RwLock::new(None)),
            active_cancel: Arc::new(RwLock::new(None)),
            active_done: Arc::new(RwLock::new(None)),
            readiness_cache: Arc::new(RwLock::new(None)),
            broker_probe_lock: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    pub fn is_busy(&self) -> bool {
        self.active_job_id.read().is_some()
    }

    pub fn active_id(&self) -> Option<String> {
        self.active_job_id.read().clone()
    }

    pub fn catalog(&self) -> Value {
        let path = self.runtime_dir.join("catalog.json");
        fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_else(|| {
                json!({
                    "schema": 2,
                    "protocol": BENCHLOCAL_PROTOCOL,
                    "packs": []
                })
            })
    }

    /// Lightweight job list backed by SQLite `benchlocal_runs` + `benchlocal_suites` + `benchlocal_cases`,
    /// omitting multi-MB raw transcripts (`<50 KB` per run).
    pub fn list_jobs(&self) -> Vec<Value> {
        let catalog = self.catalog();
        let active_id = self.active_job_id.read().clone();
        let live_cache = self.records.read();
        let mut by_id: HashMap<String, Value> = HashMap::new();

        if let Ok(runs) = self.db.list_benchlocal_runs(100) {
            for run in runs {
                let suites = self.db.get_benchlocal_suites(&run.id).unwrap_or_default();
                let cases = self.db.get_benchlocal_cases(&run.id, None).unwrap_or_default();
                let mut assembled = assemble_run_from_db(&run, &suites, &cases, &catalog);
                if active_id.as_deref() == Some(run.id.as_str()) {
                    if let Some(live) = live_cache.get(&run.id) {
                        merge_live_ephemeral_fields(&mut assembled, live);
                    }
                }
                by_id.insert(run.id, assembled);
            }
        }

        // Merge any in-memory cache rows not yet reflected in SQLite.
        for (id, row) in live_cache.iter() {
            by_id.entry(id.clone()).or_insert_with(|| row.clone());
        }

        let mut rows: Vec<(i64, Value)> = by_id
            .into_values()
            .map(|row| {
                let created = row.get("created").and_then(Value::as_i64).unwrap_or(0);
                (created, summarize_job_record(&row))
            })
            .collect();
        rows.sort_by(|a, b| b.0.cmp(&a.0));
        rows.truncate(100);
        rows.into_iter().map(|(_, v)| v).collect()
    }

    /// Lightweight summary (<50 KB, zero `rawLog`/`requests`) read from SQLite first,
    /// falling back to legacy pre-beta10 disk `meta.json` if absent from SQLite.
    pub fn detail(&self, id: &str) -> AppResult<Value> {
        if Uuid::parse_str(id).is_err() {
            return Err(AppError::BadRequest("评测记录 ID 格式无效".to_string()));
        }
        if let Ok(Some(run)) = self.db.get_benchlocal_run(id) {
            let suites = self.db.get_benchlocal_suites(id).unwrap_or_default();
            let cases = self.db.get_benchlocal_cases(id, None).unwrap_or_default();
            let catalog = self.catalog();
            let mut assembled = assemble_run_from_db(&run, &suites, &cases, &catalog);
            if let Some(live) = self.records.read().get(id) {
                merge_live_ephemeral_fields(&mut assembled, live);
            }
            return Ok(assembled);
        }
        if let Some(cached) = self.records.read().get(id).cloned() {
            return Ok(strip_heavy_row_fields(&cached));
        }
        if let Some(disk) = reconstruct_disk_run(&self.jobs_dir, id) {
            let _ = persist_row_to_sqlite(&self.db, &disk);
            let light = strip_heavy_row_fields(&disk);
            self.records.write().insert(id.to_string(), light.clone());
            return Ok(light);
        }
        Err(AppError::NotFound("评测记录不存在".to_string()))
    }

    /// Non-blocking async `detail` for HTTP handlers: serves fast SQLite summaries (<1 ms, <50 KB)
    /// directly and offloads any legacy pre-beta10 disk `meta.json` fallback to `spawn_blocking`.
    pub async fn detail_async(&self, id: &str) -> AppResult<Value> {
        if Uuid::parse_str(id).is_err() {
            return Err(AppError::BadRequest("评测记录 ID 格式无效".to_string()));
        }
        if let Ok(Some(run)) = self.db.get_benchlocal_run(id) {
            let suites = self.db.get_benchlocal_suites(id).unwrap_or_default();
            let cases = self.db.get_benchlocal_cases(id, None).unwrap_or_default();
            let catalog = self.catalog();
            let mut assembled = assemble_run_from_db(&run, &suites, &cases, &catalog);
            if let Some(live) = self.records.read().get(id) {
                merge_live_ephemeral_fields(&mut assembled, live);
            }
            return Ok(assembled);
        }
        if let Some(cached) = self.records.read().get(id).cloned() {
            return Ok(strip_heavy_row_fields(&cached));
        }
        let jobs_dir = self.jobs_dir.clone();
        let id_owned = id.to_string();
        let disk_opt = tokio::task::spawn_blocking(move || reconstruct_disk_run(&jobs_dir, &id_owned))
            .await
            .map_err(|e| AppError::Internal(format!("读取历史评测记录失败: {e}")))?;
        if let Some(disk) = disk_opt {
            let _ = persist_row_to_sqlite(&self.db, &disk);
            let light = strip_heavy_row_fields(&disk);
            self.records.write().insert(id.to_string(), light.clone());
            return Ok(light);
        }
        Err(AppError::NotFound("评测记录不存在".to_string()))
    }

    /// Lazily read a single case trace from `<jobs_dir>/<runId>/traces/<packId>/<scenarioId>.json`
    /// with strict path-traversal sanitization and legacy `meta.json` / SQLite fallback.
    pub async fn get_case_trace(
        &self,
        run_id: &str,
        pack_id: &str,
        scenario_id: &str,
    ) -> AppResult<Value> {
        if Uuid::parse_str(run_id).is_err() {
            return Err(AppError::BadRequest("评测记录 ID 格式无效".to_string()));
        }
        let safe_pack = validate_trace_segment(pack_id, "packId")?;
        let safe_scenario = validate_trace_segment(scenario_id, "scenarioId")?;

        let trace_path = self
            .jobs_dir
            .join(run_id)
            .join("traces")
            .join(safe_pack)
            .join(format!("{safe_scenario}.json"));
        if let Ok(raw) = tokio::fs::read_to_string(&trace_path).await {
            if let Ok(mut parsed) = serde_json::from_str::<Value>(&raw) {
                if let Some(obj) = parsed.as_object_mut() {
                    obj.entry("runId".to_string()).or_insert_with(|| json!(run_id));
                    obj.entry("packId".to_string()).or_insert_with(|| json!(safe_pack));
                    obj.entry("scenarioId".to_string())
                        .or_insert_with(|| json!(safe_scenario));
                    obj.insert("traceAvailable".to_string(), json!(true));
                }
                return Ok(parsed);
            }
        }

        // Fallback 1: Legacy pre-beta10 monolithic `meta.json` lookup offloaded to `spawn_blocking`.
        let meta_path = self.jobs_dir.join(run_id).join("meta.json");
        let pack_owned = safe_pack.to_string();
        let scenario_owned = safe_scenario.to_string();
        let run_owned = run_id.to_string();
        let legacy_case = tokio::task::spawn_blocking(move || {
            let raw = fs::read_to_string(&meta_path).ok()?;
            let val = serde_json::from_str::<Value>(&raw).ok()?;
            let suites = val.get("suites")?.as_array()?;
            let suite = suites
                .iter()
                .find(|s| s.get("id").and_then(Value::as_str) == Some(pack_owned.as_str()))?;
            let results = suite.get("results")?.as_array()?;
            let mut found = results
                .iter()
                .find(|r| {
                    r.get("scenarioId").and_then(Value::as_str) == Some(scenario_owned.as_str())
                })?
                .clone();
            if let Some(obj) = found.as_object_mut() {
                let has_heavy = obj.contains_key("rawLog")
                    || obj.contains_key("requests")
                    || obj.contains_key("output")
                    || obj.contains_key("trace");
                obj.entry("runId".to_string())
                    .or_insert_with(|| json!(run_owned));
                obj.entry("packId".to_string())
                    .or_insert_with(|| json!(pack_owned));
                obj.entry("traceAvailable".to_string())
                    .or_insert_with(|| json!(has_heavy));
            }
            Some(found)
        })
        .await
        .map_err(|e| AppError::Internal(format!("读取历史题目轨迹失败: {e}")))?;

        if let Some(found) = legacy_case {
            return Ok(found);
        }

        // Fallback 2: SQLite case summary when trace file was pruned or not generated.
        if let Ok(cases) = self.db.get_benchlocal_cases(run_id, Some(safe_pack)) {
            if let Some(c) = cases.into_iter().find(|c| c.scenario_id == safe_scenario) {
                let mut val = case_record_to_value(&c);
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("runId".to_string(), json!(run_id));
                    obj.insert("packId".to_string(), json!(safe_pack));
                    obj.insert("traceAvailable".to_string(), json!(false));
                }
                return Ok(val);
            }
        }

        Err(AppError::NotFound("未找到题目执行轨迹".to_string()))
    }

    /// Rename a stored BenchLocal job record (`rename_job` canonical method).
    pub fn rename_job(&self, id: &str, label: &str) -> AppResult<Value> {
        let clean = normalize_run_name(label, true)?;
        let mut row = self.detail(id)?;
        let now = now_ms();
        row = strip_key_preserving_order(&row, "integrity");
        if let Some(obj) = row.as_object_mut() {
            obj.insert("name".to_string(), json!(clean));
            obj.insert("label".to_string(), json!(clean));
            obj.insert("nameUpdated".to_string(), json!(now));
        }
        if let Ok(Some(mut run)) = self.db.get_benchlocal_run(id) {
            run.name = clean.clone();
            run.updated_at = now;
            self.db.upsert_benchlocal_run(&run)?;
        } else {
            let _ = persist_row_to_sqlite(&self.db, &row);
        }
        // Update lightweight disk `meta.json` if present, without clobbering existing fields.
        let meta_path = self.jobs_dir.join(id).join("meta.json");
        if meta_path.is_file() {
            if let Ok(raw) = fs::read_to_string(&meta_path) {
                if let Ok(mut disk) = serde_json::from_str::<Value>(&raw) {
                    disk = strip_key_preserving_order(&disk, "integrity");
                    if let Some(obj) = disk.as_object_mut() {
                        obj.insert("name".to_string(), json!(clean));
                        obj.insert("label".to_string(), json!(clean));
                        obj.insert("nameUpdated".to_string(), json!(now));
                    }
                    let _ = persist_record_to_disk(&self.jobs_dir, id, &disk);
                }
            }
        }
        self.records.write().insert(id.to_string(), row.clone());
        Ok(row)
    }

    /// Backward-compatible alias for `rename_job`.
    pub fn rename(&self, id: &str, name: &str) -> AppResult<Value> {
        self.rename_job(id, name)
    }

    /// Delete a finished BenchLocal job record from SQLite, memory, and disk.
    pub fn delete_job(&self, id: &str) -> AppResult<Value> {
        if Uuid::parse_str(id).is_err() {
            return Err(AppError::BadRequest("评测记录 ID 格式无效".to_string()));
        }
        if self.active_job_id.read().as_deref() == Some(id) {
            return Err(AppError::Conflict("无法删除正在运行的评测任务".to_string()));
        }
        let existed_db = self.db.delete_benchlocal_run(id).unwrap_or(false);
        let existed_mem = self.records.write().remove(id).is_some();
        let dir = self.jobs_dir.join(id);
        let existed_disk = dir.exists();
        if existed_disk {
            let _ = fs::remove_dir_all(&dir);
        }
        if !existed_db && !existed_mem && !existed_disk {
            return Err(AppError::NotFound("评测记录不存在".to_string()));
        }
        Ok(json!({ "ok": true, "id": id }))
    }

    /// Validate and import a raw JSON report byte payload (<= 24 MiB).
    pub fn import_report_bytes(&self, raw_bytes: &[u8]) -> AppResult<Value> {
        if raw_bytes.len() > MAX_IMPORT_REPORT_BYTES {
            return Err(AppError::PayloadTooLarge(
                "导入的 BenchLocal 报告超过 24 MiB 限制".to_string(),
            ));
        }
        let parsed: Value = serde_json::from_slice(raw_bytes)
            .map_err(|e| AppError::BadRequest(format!("导入报告不是有效 JSON: {e}")))?;
        let report = parsed.get("report").cloned().unwrap_or(parsed);
        self.import_report(report)
    }

    /// Validate and import a parsed JSON BenchLocal report.
    pub fn import_report(&self, report: Value) -> AppResult<Value> {
        let encoded_len = serde_json::to_vec(&report)
            .map_err(|e| AppError::BadRequest(format!("报告序列化失败: {e}")))?
            .len();
        if encoded_len > MAX_IMPORT_REPORT_BYTES {
            return Err(AppError::PayloadTooLarge(
                "导入的 BenchLocal 报告超过 24 MiB 限制".to_string(),
            ));
        }
        let catalog = self.catalog();
        let mut validated = validate_imported_report(&report, &catalog)?;
        restore_pack_scores(&mut validated);

        let new_id = Uuid::new_v4().to_string();
        let source_id = validated
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| Uuid::parse_str(s).is_ok())
            .map(str::to_string);

        validated = strip_key_preserving_order(&validated, "integrity");
        if let Some(obj) = validated.as_object_mut() {
            if let Some(sid) = source_id {
                obj.insert("sourceId".to_string(), json!(sid));
            }
            obj.insert("id".to_string(), json!(new_id));
            obj.insert("kind".to_string(), json!(BENCHLOCAL_REPORT_KIND));
            obj.insert("source".to_string(), json!("imported"));
            obj.insert("importedAt".to_string(), json!(now_ms()));
            let cur_state = obj
                .get("state")
                .and_then(Value::as_str)
                .map(normalize_terminal_state)
                .unwrap_or("interrupted");
            obj.insert("state".to_string(), json!(cur_state));
        }

        // Persist per-case traces onto disk so detailed export & lazy `/case` lookup work cleanly.
        write_imported_traces_to_disk(&self.jobs_dir, &new_id, &validated);
        let light = strip_heavy_row_fields(&validated);
        persist_row_to_sqlite(&self.db, &light)?;
        self.persist_record(&new_id, &light)?;
        Ok(light)
    }

    /// 3-tier export:
    /// - `format = "json", detailed = false`: portable summary JSON with SHA-256 `integrity`
    /// - `format = "json", detailed = true`: full trajectories/diagnostics JSON hydrated from `traces/` with SHA-256 `integrity`
    /// - `format = "csv"`: 11-column UTF-8 BOM CSV with formula-injection neutralization
    pub fn export_report_with_options(
        &self,
        id: &str,
        format: &str,
        detailed: bool,
    ) -> AppResult<Value> {
        let mut row = self.detail(id)?;
        if detailed {
            hydrate_traces_from_disk(&self.jobs_dir, id, &mut row);
        }
        let portable = portable_report(&row, detailed);
        if format.eq_ignore_ascii_case("csv") {
            let csv = report_to_csv(&portable);
            Ok(json!({
                "filename": format!("BenchLocal-{id}.csv"),
                "contentType": "text/csv; charset=utf-8",
                "format": "csv",
                "detailed": false,
                "content": csv,
            }))
        } else if format.eq_ignore_ascii_case("json") {
            let suffix = if detailed { "-detailed" } else { "" };
            Ok(json!({
                "filename": format!("BenchLocal-{id}{suffix}.json"),
                "contentType": "application/json; charset=utf-8",
                "format": "json",
                "detailed": detailed,
                "content": portable,
            }))
        } else {
            Err(AppError::BadRequest(
                "导出格式仅支持 json 或 csv".to_string(),
            ))
        }
    }

    /// Backward-compatible 2-argument export (defaults to summary `detailed = false`).
    pub fn export_report(&self, id: &str, format: &str) -> AppResult<Value> {
        self.export_report_with_options(id, format, false)
    }

    fn persist_record(&self, id: &str, row: &Value) -> AppResult<()> {
        let light = strip_heavy_row_fields(row);
        persist_record_to_disk(&self.jobs_dir, id, &light)?;
        self.records.write().insert(id.to_string(), light);
        Ok(())
    }

    pub fn settings(&self) -> Value {
        self.db
            .get_kv("extension:benchlocal")
            .ok()
            .flatten()
            .unwrap_or_else(|| json!({ "enabled": true, "presets": [] }))
    }

    pub fn update_settings(&self, payload: &Value) -> AppResult<Value> {
        let mut cur = self.settings();
        let Some(obj) = cur.as_object_mut() else {
            return Err(AppError::Internal("BenchLocal 设置损坏".to_string()));
        };
        if let Some(enabled) = payload.get("enabled").and_then(Value::as_bool) {
            if !enabled && self.is_busy() {
                return Err(AppError::Conflict(
                    "请先停止正在运行的 BenchLocal 评测".to_string(),
                ));
            }
            obj.insert("enabled".to_string(), json!(enabled));
        }
        if let Some(delete_name) = payload.get("deletePreset").and_then(Value::as_str) {
            let target = delete_name.trim();
            let presets: Vec<Value> = obj
                .get("presets")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .filter(|x| x.get("name").and_then(Value::as_str) != Some(target))
                .collect();
            obj.insert("presets".to_string(), Value::Array(presets));
        }
        if let Some(preset) = payload.get("preset").and_then(Value::as_object) {
            let name = preset
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let clean_name = normalize_run_name(name, true)?;
            let mut presets: Vec<Value> = obj
                .get("presets")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .filter(|x| x.get("name").and_then(Value::as_str) != Some(clean_name.as_str()))
                .collect();
            if presets.len() >= 30 {
                return Err(AppError::BadRequest("参数方案最多保存 30 项".to_string()));
            }
            let mut cleaned = preset.clone();
            cleaned.insert("name".to_string(), json!(clean_name));
            presets.push(Value::Object(cleaned));
            obj.insert("presets".to_string(), Value::Array(presets));
        }
        self.db.set_kv("extension:benchlocal", &cur)?;
        Ok(cur)
    }

    pub async fn broker_request(
        &self,
        msg_type: &str,
        mut extra: Value,
        timeout_ms: u64,
    ) -> AppResult<Value> {
        let req_id = format!("r:{}", Uuid::new_v4());
        if let Some(obj) = extra.as_object_mut() {
            obj.insert("type".to_string(), json!(msg_type));
            obj.insert("id".to_string(), json!(req_id));
        } else {
            extra = json!({ "type": msg_type, "id": req_id });
        }
        broker_rpc(
            &self.socket_path,
            &extra,
            &req_id,
            Duration::from_millis(timeout_ms),
        )
        .await
    }

    fn busy_readiness_snapshot(&self) -> Value {
        if let Some((_, cached)) = self.readiness_cache.read().as_ref() {
            return mark_readiness_busy(cached);
        }
        build_readiness_states(
            false,
            "按需执行任务进行中，待当前评测完成后自动复检",
            true,
        )
    }

    pub async fn readiness(&self) -> Value {
        if !self.socket_path.exists() {
            *self.readiness_cache.write() = None;
            let reason = if !cfg!(unix) {
                "按需执行需要 Linux 宿主启动器"
            } else {
                "按需执行启动器尚未安装或启动"
            };
            return build_readiness_states(false, reason, false);
        }

        // Bug 5A: host-broker enforces a single control connection. While a BenchLocal
        // subprocess is active (`is_busy()`), never open a competing socket from polls.
        if self.is_busy() {
            return self.busy_readiness_snapshot();
        }

        if !cfg!(unix) {
            *self.readiness_cache.write() = None;
            return build_readiness_states(false, "按需执行需要 Linux 宿主启动器", false);
        }

        // Fast-path: reuse fresh idle probe result within 15s TTL without blocking on probe lock.
        if let Some((at, cached)) = self.readiness_cache.read().as_ref() {
            if at.elapsed() < READINESS_CACHE_TTL {
                return cached.clone();
            }
        }

        // Serialize control-plane "hello" probes with `start_run_with_context()` so a poll
        // and a new run launch never race on host-broker's single-connection gate.
        let _probe_guard = self.broker_probe_lock.lock().await;

        if !self.socket_path.exists() {
            *self.readiness_cache.write() = None;
            return build_readiness_states(false, "按需执行启动器尚未安装或启动", false);
        }
        if self.is_busy() {
            return self.busy_readiness_snapshot();
        }
        if let Some((at, cached)) = self.readiness_cache.read().as_ref() {
            if at.elapsed() < READINESS_CACHE_TTL {
                return cached.clone();
            }
        }

        match self.broker_request("hello", json!({}), 5000).await {
            Ok(_) => {
                let states = build_readiness_states(true, "", false);
                *self.readiness_cache.write() = Some((Instant::now(), states.clone()));
                states
            }
            Err(e) => {
                *self.readiness_cache.write() = None;
                let reason = format!("按需执行启动器未就绪: {e}");
                build_readiness_states(false, &reason, false)
            }
        }
    }

    /// Comprehensive status, catalog (all 9 packs & case counts), readiness, presets,
    /// detected model thinking capabilities, and lightweight job history.
    pub async fn get_status_and_catalog(
        &self,
        active_profile: Option<&ProfileRecord>,
        phase: &str,
        max_model_len: Option<u64>,
    ) -> Value {
        let setting = self.settings();
        let enabled = setting
            .get("enabled")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let saved_presets = setting
            .get("presets")
            .cloned()
            .unwrap_or_else(|| json!([]));
        let catalog = self.catalog();
        let packs = catalog
            .get("packs")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let total_cases: u64 = packs
            .iter()
            .filter_map(|p| p.get("scenarioCount").and_then(Value::as_u64))
            .sum();
        let readiness = self.readiness().await;
        let broker_ready = readiness
            .as_object()
            .map(|m| {
                m.values()
                    .all(|v| v.get("ready").and_then(Value::as_bool).unwrap_or(false))
            })
            .unwrap_or(false);
        let script_ready = resolve_benchlocal_script(&self.runtime_dir).is_some();
        let catalog_ready = self.runtime_dir.join("catalog.json").is_file() && !packs.is_empty();
        let packs_dir_ready = self.runtime_dir.join("packs").is_dir();
        let opt_bench_exists = Path::new("/opt/sm75-bench").exists();

        let capabilities = detect_thinking_capabilities(active_profile, None);
        let running = phase == "ready";
        let loading = phase != "ready" && phase != "stopped" && phase != "failed";

        json!({
            "enabled": enabled,
            "protocol": BENCHLOCAL_PROTOCOL,
            "reportKind": BENCHLOCAL_REPORT_KIND,
            "catalog": catalog,
            "packs": packs,
            "packCount": packs.len(),
            "totalCases": total_cases,
            "presets": saved_presets,
            "defaultPresets": default_bench_presets(),
            "thinkingBudgets": {
                "standard": { "low": 1024, "medium": 4096, "high": 16384 },
                "muse_glimmer": { "low": 8, "medium": 32, "high": 256, "xhigh": 512 },
            },
            "capabilities": capabilities,
            "currentModel": {
                "running": running,
                "loading": loading,
                "modelName": active_profile.map(|x| x.rt_config.served_model_name.as_str()),
                "profileId": active_profile.map(|x| x.id.as_str()),
                "profileName": active_profile.map(|x| x.name.as_str()),
                "arch": active_profile.map(|x| x.rt_config.arch.as_str()),
                "quant": active_profile.map(|x| x.rt_config.quant.as_str()),
                "maxModelLen": max_model_len.or_else(|| {
                    active_profile
                        .filter(|p| p.rt_config.max_model_len > 0)
                        .map(|p| p.rt_config.max_model_len as u64)
                }),
                "capabilities": capabilities,
            },
            "readiness": readiness,
            "readinessSummary": {
                "runtimeReady": script_ready && catalog_ready && packs_dir_ready,
                "scriptReady": script_ready,
                "catalogReady": catalog_ready,
                "packsDirReady": packs_dir_ready,
                "brokerReady": broker_ready,
                "optBenchExists": opt_bench_exists,
                "runtimeDir": self.runtime_dir.to_string_lossy(),
                "socketPath": self.socket_path.to_string_lossy(),
            },
            "jobs": self.list_jobs(),
            "activeId": self.active_id(),
        })
    }

    pub async fn pstate_status(&self) -> Value {
        if !self.is_busy() && self.socket_path.exists() {
            if let Ok(_probe_guard) = self.broker_probe_lock.try_lock() {
                if !self.is_busy() {
                    if let Ok(val) = self.broker_request("pstate-status", json!({}), 3000).await {
                        return val;
                    }
                }
            }
        }
        read_local_pstate_state()
            .unwrap_or_else(|| json!({ "available": false, "mode": "unknown" }))
    }

    /// Backward-compatible 4-arg `start_run` that automatically enriches context from DB profiles.
    pub async fn start_run(
        &self,
        payload: Value,
        active_model: &str,
        profile_name: &str,
        engine_api_key: &str,
    ) -> AppResult<Value> {
        let matched_profile = self.db.list_profiles().ok().and_then(|list| {
            list.into_iter().find(|p| {
                p.name == profile_name
                    || p.id == profile_name
                    || p.rt_config.served_model_name == active_model
            })
        });
        let max_model_len = matched_profile
            .as_ref()
            .filter(|p| p.rt_config.max_model_len > 0)
            .map(|p| p.rt_config.max_model_len as u64);
        let ctx = BenchRunContext {
            active_model: active_model.to_string(),
            model_name: active_model.to_string(),
            profile_id: matched_profile.as_ref().map(|p| p.id.clone()),
            profile_name: profile_name.to_string(),
            engine_api_key: engine_api_key.to_string(),
            profile: matched_profile,
            max_model_len,
            effective_tuning: None,
        };
        self.start_run_with_context(payload, ctx).await
    }

    /// Full-context BenchLocal run launcher supporting `replayId`, `scenarioSelection`,
    /// real `thinkingCapabilities`, `snapshot`, `identity`, and single-UUID disk layout.
    pub async fn start_run_with_context(
        &self,
        mut payload: Value,
        ctx: BenchRunContext,
    ) -> AppResult<Value> {
        if !self
            .settings()
            .get("enabled")
            .and_then(Value::as_bool)
            .unwrap_or(true)
        {
            return Err(AppError::Conflict("请先开启 BenchLocal 评测模块".to_string()));
        }
        if payload.get("packId").is_some() {
            return Err(AppError::BadRequest(
                "评测界面已更新，请使用 packIds 参数后重试".to_string(),
            ));
        }

        let name = match payload.get("name").and_then(Value::as_str) {
            Some(raw) => normalize_run_name(raw, false)?,
            None => String::new(),
        };
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("name".to_string(), json!(name));
        }
        normalize_bench_run_payload_options(&mut payload);

        let catalog = self.catalog();
        let catalog_packs = catalog
            .get("packs")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        // 1. Resolve `replayId` (without requiring `packIds`) or `packIds` selection.
        let mut fixture_id = Uuid::new_v4().to_string();
        let mut replay_of: Option<String> = None;
        let selection: Vec<String>;

        if let Some(replay_id) = payload
            .get("replayId")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
        {
            let prev = self.detail(&replay_id)?;
            let prev_proto = prev.get("protocol").and_then(Value::as_str).unwrap_or("");
            let prev_fixture = prev.get("fixtureId").and_then(Value::as_str).unwrap_or("");
            if prev_proto != BENCHLOCAL_PROTOCOL || Uuid::parse_str(prev_fixture).is_err() {
                return Err(AppError::BadRequest(
                    "旧版或未知协议报告不能直接复用测试方案".to_string(),
                ));
            }
            if !catalog_packs.is_empty() {
                if let Some(prev_suites) = prev.get("suites").and_then(Value::as_array) {
                    for suite in prev_suites {
                        let sid = suite.get("id").and_then(Value::as_str).unwrap_or("");
                        let sdigest = suite
                            .get("sourceDigest")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let matches_catalog = catalog_packs.iter().any(|p| {
                            p.get("id").and_then(Value::as_str) == Some(sid)
                                && p.get("sourceDigest").and_then(Value::as_str) == Some(sdigest)
                        });
                        if !matches_catalog {
                            return Err(AppError::BadRequest(
                                "报告题库版本与本机不一致，无法直接复测".to_string(),
                            ));
                        }
                    }
                }
            }
            let prev_sel: Vec<String> = prev
                .get("selection")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            if prev_sel.is_empty() {
                return Err(AppError::BadRequest(
                    "被复测报告缺少有效的测试类目 selection".to_string(),
                ));
            }
            selection = prev_sel;
            fixture_id = prev_fixture.to_string();
            replay_of = Some(replay_id);
        } else {
            let requested: Vec<String> = match payload.get("packIds") {
                Some(Value::Array(arr)) => arr
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect(),
                Some(_) => {
                    return Err(AppError::BadRequest("packIds 必须为字符串数组".to_string()));
                }
                None => catalog_packs
                    .iter()
                    .filter(|p| {
                        p.get("defaultSelected")
                            .and_then(Value::as_bool)
                            .unwrap_or(false)
                    })
                    .filter_map(|p| p.get("id").and_then(Value::as_str).map(str::to_string))
                    .collect(),
            };
            let unique_count = requested.iter().collect::<HashSet<_>>().len();
            if requested.is_empty() || requested.len() > 9 || unique_count != requested.len() {
                return Err(AppError::BadRequest(
                    "请选择 1–9 个不重复的有效测试类目 packIds".to_string(),
                ));
            }
            if !catalog_packs.is_empty() {
                for id in &requested {
                    if !catalog_packs
                        .iter()
                        .any(|p| p.get("id").and_then(Value::as_str) == Some(id.as_str()))
                    {
                        return Err(AppError::BadRequest(format!("无效测试类目: {id}")));
                    }
                }
                // Preserve canonical catalog pack order.
                selection = catalog_packs
                    .iter()
                    .filter_map(|p| p.get("id").and_then(Value::as_str))
                    .filter(|id| requested.iter().any(|r| r == id))
                    .map(str::to_string)
                    .collect();
            } else {
                selection = requested;
            }
        }

        // 2. Validate optional `scenarioSelection` (selective rerun / repair of specific cases).
        let mut scenario_selection_map: Option<Map<String, Value>> = None;
        if let Some(raw_sc) = payload.get("scenarioSelection") {
            if !raw_sc.is_null() {
                let Some(sc_obj) = raw_sc.as_object() else {
                    return Err(AppError::BadRequest("复测题目 scenarioSelection 格式无效".to_string()));
                };
                if sc_obj.is_empty() {
                    return Err(AppError::BadRequest("复测题目 scenarioSelection 不能为空".to_string()));
                }
                let mut clean_sc = Map::new();
                for (pack_id, sc_ids_val) in sc_obj {
                    if !selection.iter().any(|s| s == pack_id) {
                        return Err(AppError::BadRequest(format!(
                            "复测题包 {pack_id} 不在所选类目中"
                        )));
                    }
                    let Some(sc_arr) = sc_ids_val.as_array() else {
                        return Err(AppError::BadRequest("复测题目列表必须为数组".to_string()));
                    };
                    let sc_ids: Vec<String> = sc_arr
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect();
                    let unique_sc = sc_ids.iter().collect::<HashSet<_>>().len();
                    if sc_ids.is_empty() || sc_ids.len() != sc_arr.len() || unique_sc != sc_ids.len() {
                        return Err(AppError::BadRequest("复测题目 ID 须为非空不重复字符串".to_string()));
                    }
                    if let Some(pack) = catalog_packs
                        .iter()
                        .find(|p| p.get("id").and_then(Value::as_str) == Some(pack_id.as_str()))
                    {
                        if let Some(pack_scenarios) = pack.get("scenarios").and_then(Value::as_array) {
                            for sid in &sc_ids {
                                if !pack_scenarios
                                    .iter()
                                    .any(|x| x.get("id").and_then(Value::as_str) == Some(sid.as_str()))
                                {
                                    return Err(AppError::BadRequest(format!(
                                        "复测题目 {sid} 不在题库 {pack_id} 中"
                                    )));
                                }
                            }
                        }
                    }
                    clean_sc.insert(pack_id.clone(), json!(sc_ids));
                }
                scenario_selection_map = Some(clean_sc);
            }
        }

        // 3. Verify broker connectivity when execution roles are requested.
        let exec_roles: Vec<&String> = selection
            .iter()
            .filter(|p| EXECUTION_ROLES.contains(&p.as_str()))
            .collect();
        if !exec_roles.is_empty() {
            let _probe_guard = self.broker_probe_lock.lock().await;
            if self.is_busy() {
                return Err(AppError::Conflict("已有 BenchLocal 评测正在运行".to_string()));
            }
            if let Err(e) = self.broker_request("hello", json!({}), 5000).await {
                *self.readiness_cache.write() = None;
                return Err(e);
            }
            *self.readiness_cache.write() =
                Some((Instant::now(), build_readiness_states(true, "", false)));
        }

        // 4. Build real thinkingCapabilities, snapshot, and identity.
        let capabilities = detect_thinking_capabilities(
            ctx.profile.as_ref(),
            Some(ctx.active_model.as_str()),
        );
        let snapshot = build_bench_snapshot(
            ctx.profile.as_ref(),
            &ctx.model_name,
            ctx.max_model_len,
            &self.version,
            ctx.effective_tuning.as_ref(),
        );
        let identity = build_bench_identity(
            ctx.profile.as_ref(),
            &ctx.model_name,
            &self.version,
            &snapshot,
        );

        let total_cases: usize = selection
            .iter()
            .map(|pid| {
                if let Some(ref sc_map) = scenario_selection_map {
                    if let Some(arr) = sc_map.get(pid).and_then(Value::as_array) {
                        return arr.len();
                    }
                }
                catalog_packs
                    .iter()
                    .find(|p| p.get("id").and_then(Value::as_str) == Some(pid.as_str()))
                    .and_then(|p| p.get("scenarioCount").and_then(Value::as_u64))
                    .unwrap_or(1) as usize
            })
            .sum();

        let run_id = Uuid::new_v4().to_string();
        let cancel_handle = CancelHandle::new();
        let (done_tx, done_rx) = watch::channel(false);

        // Atomically claim the single active-job slot.
        {
            let mut active = self.active_job_id.write();
            if active.is_some() {
                return Err(AppError::Conflict("已有 BenchLocal 评测正在运行".to_string()));
            }
            *active = Some(run_id.clone());
            *self.active_cancel.write() = Some(Arc::clone(&cancel_handle));
            *self.active_done.write() = Some(done_rx);
        }

        let initial_suites: Vec<Value> = selection
            .iter()
            .map(|pid| {
                let pack = catalog_packs
                    .iter()
                    .find(|p| p.get("id").and_then(Value::as_str) == Some(pid.as_str()));
                json!({
                    "id": pid,
                    "name": pack.and_then(|p| p.get("name")).cloned().unwrap_or_else(|| json!(pid)),
                    "label": pack.and_then(|p| p.get("label")).cloned().unwrap_or_else(|| json!(pid)),
                    "version": pack.and_then(|p| p.get("version")).cloned().unwrap_or_else(|| json!("unknown")),
                    "sourceDigest": pack.and_then(|p| p.get("sourceDigest")).cloned().unwrap_or_else(|| json!("unknown")),
                    "scorerVersion": pack.and_then(|p| p.get("scorerVersion")).cloned().unwrap_or_else(|| json!("unknown")),
                    "total": pack.and_then(|p| p.get("scenarioCount")).and_then(Value::as_u64).unwrap_or(0),
                    "state": "pending",
                    "score": Value::Null,
                    "results": [],
                })
            })
            .collect();

        let created_ms = now_ms();
        let row = json!({
            "kind": BENCHLOCAL_REPORT_KIND,
            "schemaVersion": 2,
            "id": run_id,
            "name": name,
            "source": "native",
            "protocol": BENCHLOCAL_PROTOCOL,
            "fixtureId": fixture_id,
            "replayOf": replay_of,
            "model": {
                "id": ctx.active_model,
                "name": ctx.model_name,
                "profileName": ctx.profile_name,
                "identity": identity,
            },
            "snapshot": snapshot,
            "capabilities": capabilities,
            "options": payload.get("options").cloned().unwrap_or_else(|| json!({})),
            "selection": selection,
            "scenarioSelection": scenario_selection_map.as_ref().map(|m| Value::Object(m.clone())),
            "partialTest": scenario_selection_map.is_some(),
            "created": created_ms,
            "state": "running",
            "done": 0,
            "total": total_cases,
            "suites": initial_suites,
        });

        // Persist initial run + pending suites to durable SQLite (WITHOUT pre-creating `<jobs_dir>/<run_id>`
        // before Node starts, so `BenchLocal` creates that exact single UUID directory once).
        let _ = persist_row_to_sqlite(&self.db, &row);
        self.records.write().insert(run_id.clone(), row.clone());

        self.sse.emit(
            "benchlocal_event",
            json!({
                "event": "run_started",
                "runId": run_id,
                "state": "running",
                "done": 0,
                "total": total_cases,
                "updatedAt": created_ms,
            }),
        );
        self.sse.emit_job_update(json!({
            "id": run_id,
            "kind": "benchlocal",
            "state": "running",
            "done": 0,
            "total": total_cases,
            "updatedAt": created_ms,
        }));

        self.spawn_benchlocal_runner(
            run_id,
            fixture_id,
            payload,
            ctx,
            capabilities,
            snapshot,
            identity,
            cancel_handle,
            done_tx,
        );

        Ok(row)
    }

    /// Resume an `interrupted` / `failed` / `cancelled` BenchLocal run **in-place** under the
    /// exact same `runId` & `fixtureId`, skipping cases with status in `pass | partial | fail`
    /// and re-running uncompleted / `error` / `cancelled` cases.
    pub async fn resume_run(&self, run_id: &str, ctx: BenchRunContext) -> AppResult<Value> {
        if Uuid::parse_str(run_id).is_err() {
            return Err(AppError::BadRequest("续跑任务 ID 格式无效".to_string()));
        }
        if !self
            .settings()
            .get("enabled")
            .and_then(Value::as_bool)
            .unwrap_or(true)
        {
            return Err(AppError::Conflict("请先开启 BenchLocal 评测模块".to_string()));
        }
        if self.is_busy() {
            return Err(AppError::Conflict("已有 BenchLocal 评测正在运行".to_string()));
        }

        let catalog = self.catalog();
        let catalog_packs = catalog
            .get("packs")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        // Load durable run from SQLite (falling back to disk reconstruction for pre-beta10 runs).
        let mut run_rec = match self.db.get_benchlocal_run(run_id)? {
            Some(r) => r,
            None => {
                let Some(disk) = reconstruct_disk_run(&self.jobs_dir, run_id) else {
                    return Err(AppError::NotFound("评测记录不存在".to_string()));
                };
                persist_row_to_sqlite(&self.db, &disk)?;
                self.db
                    .get_benchlocal_run(run_id)?
                    .ok_or_else(|| AppError::NotFound("评测记录不存在".to_string()))?
            }
        };

        if !RESUMABLE_STATES.contains(&run_rec.state.as_str()) {
            return Err(AppError::Conflict(format!(
                "当前状态 '{}' 不支持断点续跑（仅支持 interrupted / failed / cancelled）",
                run_rec.state
            )));
        }

        let selection: Vec<String> = run_rec
            .selection_json
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        if selection.is_empty() {
            return Err(AppError::BadRequest(
                "历史任务缺少有效的测试类目 selection，无法续跑".to_string(),
            ));
        }

        let fixture_id = if Uuid::parse_str(&run_rec.fixture_id).is_ok() {
            run_rec.fixture_id.clone()
        } else {
            let fresh = Uuid::new_v4().to_string();
            run_rec.fixture_id = fresh.clone();
            fresh
        };

        // Gather completed cases (`status IN ('pass', 'partial', 'fail')`) from SQLite;
        // `error` and `cancelled` cases are intentionally NOT skipped so resume retries them!
        let mut db_cases = self.db.get_benchlocal_cases(run_id, None)?;
        if db_cases.is_empty() {
            // Backfill cases from disk journal/meta if pre-beta10 run had none in SQLite yet.
            if let Some(disk) = reconstruct_disk_run(&self.jobs_dir, run_id) {
                let _ = persist_row_to_sqlite(&self.db, &disk);
                db_cases = self.db.get_benchlocal_cases(run_id, None)?;
            }
        }

        let mut skip_cases_map = Map::new();
        let mut prior_results_map = Map::new();
        let mut skipped_cases: usize = 0;

        for pack_id in &selection {
            let mut pack_skip_ids: Vec<String> = Vec::new();
            let mut pack_prior: Vec<Value> = Vec::new();
            let mut seen_ids: HashSet<String> = HashSet::new();

            // Cross-check durable case rows + `get_benchlocal_completed_case_ids` index.
            let _indexed_done = self
                .db
                .get_benchlocal_completed_case_ids(run_id, pack_id)
                .unwrap_or_default();
            for c in db_cases.iter().filter(|c| c.pack_id == *pack_id) {
                if matches!(c.status.as_str(), "pass" | "partial" | "fail")
                    && seen_ids.insert(c.scenario_id.clone())
                {
                    pack_skip_ids.push(c.scenario_id.clone());
                    pack_prior.push(case_record_to_value(c));
                }
            }
            skipped_cases = skipped_cases.saturating_add(pack_skip_ids.len());
            if !pack_skip_ids.is_empty() {
                skip_cases_map.insert(pack_id.clone(), json!(pack_skip_ids));
                prior_results_map.insert(pack_id.clone(), Value::Array(pack_prior));
            }
        }

        let total_cases: usize = if run_rec.total > 0 {
            run_rec.total as usize
        } else {
            selection
                .iter()
                .map(|pid| {
                    run_rec
                        .scenario_selection_json
                        .get(pid)
                        .and_then(Value::as_array)
                        .map(|a| a.len())
                        .unwrap_or_else(|| {
                            catalog_packs
                                .iter()
                                .find(|p| p.get("id").and_then(Value::as_str) == Some(pid.as_str()))
                                .and_then(|p| p.get("scenarioCount").and_then(Value::as_u64))
                                .unwrap_or(1) as usize
                        })
                })
                .sum()
        };
        let remaining_cases = total_cases.saturating_sub(skipped_cases);

        // Verify host-broker connectivity if any remaining execution-role pack still has work.
        let needs_broker = selection.iter().any(|pid| {
            if !EXECUTION_ROLES.contains(&pid.as_str()) {
                return false;
            }
            let pack_total = run_rec
                .scenario_selection_json
                .get(pid)
                .and_then(Value::as_array)
                .map(|a| a.len())
                .unwrap_or_else(|| {
                    catalog_packs
                        .iter()
                        .find(|p| p.get("id").and_then(Value::as_str) == Some(pid.as_str()))
                        .and_then(|p| p.get("scenarioCount").and_then(Value::as_u64))
                        .unwrap_or(1) as usize
                });
            let pack_skipped = skip_cases_map
                .get(pid)
                .and_then(Value::as_array)
                .map(|a| a.len())
                .unwrap_or(0);
            pack_skipped < pack_total
        });
        if needs_broker {
            let _probe_guard = self.broker_probe_lock.lock().await;
            if self.is_busy() {
                return Err(AppError::Conflict("已有 BenchLocal 评测正在运行".to_string()));
            }
            if let Err(e) = self.broker_request("hello", json!({}), 5000).await {
                *self.readiness_cache.write() = None;
                return Err(e);
            }
            *self.readiness_cache.write() =
                Some((Instant::now(), build_readiness_states(true, "", false)));
        }

        let capabilities = detect_thinking_capabilities(
            ctx.profile.as_ref(),
            Some(ctx.active_model.as_str()),
        );
        let snapshot = if run_rec
            .snapshot_json
            .as_object()
            .is_some_and(|m| !m.is_empty())
        {
            run_rec.snapshot_json.clone()
        } else {
            build_bench_snapshot(
                ctx.profile.as_ref(),
                &ctx.model_name,
                ctx.max_model_len,
                &self.version,
                ctx.effective_tuning.as_ref(),
            )
        };
        let identity = build_bench_identity(
            ctx.profile.as_ref(),
            &ctx.model_name,
            &self.version,
            &snapshot,
        );

        let flattened_opts = flatten_stored_options_for_node(&run_rec.options_json);
        let mut payload = json!({
            "name": run_rec.name,
            "packIds": selection,
            "options": flattened_opts,
            "resume": {
                "runId": run_id,
                "fixtureId": fixture_id,
                "skipCases": Value::Object(skip_cases_map),
                "priorResults": Value::Object(prior_results_map),
            },
        });
        if let Some(sc_obj) = run_rec.scenario_selection_json.as_object() {
            if !sc_obj.is_empty() {
                if let Some(root) = payload.as_object_mut() {
                    root.insert(
                        "scenarioSelection".to_string(),
                        Value::Object(sc_obj.clone()),
                    );
                }
            }
        }
        normalize_bench_run_payload_options(&mut payload);

        let cancel_handle = CancelHandle::new();
        let (done_tx, done_rx) = watch::channel(false);
        {
            let mut active = self.active_job_id.write();
            if active.is_some() {
                return Err(AppError::Conflict("已有 BenchLocal 评测正在运行".to_string()));
            }
            *active = Some(run_id.to_string());
            *self.active_cancel.write() = Some(Arc::clone(&cancel_handle));
            *self.active_done.write() = Some(done_rx);
        }

        let now = now_ms();
        run_rec.state = "running".to_string();
        run_rec.done = skipped_cases as i64;
        run_rec.total = total_cases as i64;
        run_rec.error = None;
        run_rec.updated_at = now;
        run_rec.completed_at = None;
        let _ = self.db.upsert_benchlocal_run(&run_rec);

        let suites = self.db.get_benchlocal_suites(run_id).unwrap_or_default();
        let light_row = assemble_run_from_db(&run_rec, &suites, &db_cases, &catalog);
        self.records.write().insert(run_id.to_string(), light_row);

        self.sse.emit(
            "benchlocal_event",
            json!({
                "event": "run_started",
                "runId": run_id,
                "state": "running",
                "done": skipped_cases,
                "total": total_cases,
                "updatedAt": now,
            }),
        );
        self.sse.emit_job_update(json!({
            "id": run_id,
            "kind": "benchlocal",
            "state": "running",
            "done": skipped_cases,
            "total": total_cases,
            "updatedAt": now,
        }));

        self.spawn_benchlocal_runner(
            run_id.to_string(),
            fixture_id,
            payload,
            ctx,
            capabilities,
            snapshot,
            identity,
            cancel_handle,
            done_tx,
        );

        Ok(json!({
            "ok": true,
            "id": run_id,
            "resumed": true,
            "skippedCases": skipped_cases,
            "remainingCases": remaining_cases,
            "done": skipped_cases,
            "total": total_cases,
            "state": "running",
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_benchlocal_runner(
        &self,
        run_id: String,
        fixture_id: String,
        payload: Value,
        ctx: BenchRunContext,
        capabilities: Value,
        snapshot: Value,
        identity: Value,
        cancel_handle: Arc<CancelHandle>,
        done_tx: watch::Sender<bool>,
    ) {
        let guard = ActiveJobGuard {
            run_id: run_id.clone(),
            db: Arc::clone(&self.db),
            records: Arc::clone(&self.records),
            active_job_id: Arc::clone(&self.active_job_id),
            active_cancel: Arc::clone(&self.active_cancel),
            active_done: Arc::clone(&self.active_done),
            done_tx,
            sse: Arc::clone(&self.sse),
            cancel: Arc::clone(&cancel_handle),
        };
        let script_path = resolve_benchlocal_script(&self.runtime_dir);
        let root_dir = self.root_dir.clone();
        let runtime_dir = self.runtime_dir.clone();
        let socket_path = self.socket_path.clone();
        let engine_url = strip_v1_suffix(&self.engine_base_url);
        let version_owned = self.version.clone();
        let db = Arc::clone(&self.db);
        let records = Arc::clone(&self.records);
        let sse = Arc::clone(&self.sse);
        let run_id_bg = run_id;

        tokio::spawn(async move {
            let _guard = guard;
            let outcome = execute_benchlocal_subprocess(
                script_path.as_deref(),
                &root_dir,
                &runtime_dir,
                &socket_path,
                &run_id_bg,
                &fixture_id,
                payload,
                &ctx,
                &engine_url,
                &version_owned,
                &capabilities,
                &snapshot,
                &identity,
                Arc::clone(&db),
                Arc::clone(&records),
                Arc::clone(&sse),
                Arc::clone(&cancel_handle),
            )
            .await;

            let now = now_ms();
            let (final_state, error_msg, overall_score, done, total, already_emitted) =
                match outcome {
                    Ok(res) => (
                        normalize_terminal_state(&res.terminal_state).to_string(),
                        res.error,
                        res.overall_score,
                        res.done,
                        res.total,
                        res.run_done_emitted,
                    ),
                    Err(msg) => {
                        let st = if cancel_handle.is_cancelled() {
                            "cancelled"
                        } else if msg.contains("无任何进展") || msg.contains("硬上限") {
                            "interrupted"
                        } else {
                            "failed"
                        };
                        let (cur_done, cur_total) = db
                            .get_benchlocal_run(&run_id_bg)
                            .ok()
                            .flatten()
                            .map(|r| (r.done, r.total))
                            .unwrap_or((0, 0));
                        (
                            st.to_string(),
                            Some(msg),
                            None,
                            cur_done,
                            cur_total,
                            false,
                        )
                    }
                };

            // NEVER overwrite disk `meta.json` here — Node owns disk artifacts (`manifest.json`,
            // `events.jsonl`, `traces/`, `<50 KB` `meta.json`). Update ONLY `benchlocal_runs`
            // terminal fields & incomplete suite states in SQLite so 100% of completed cases remain intact!
            if let Ok(Some(mut run)) = db.get_benchlocal_run(&run_id_bg) {
                run.state = final_state.clone();
                run.done = done.max(run.done);
                if total > 0 {
                    run.total = total;
                }
                if overall_score.is_some() {
                    run.overall_score = overall_score;
                }
                if error_msg.is_some() {
                    run.error = error_msg.clone();
                }
                run.updated_at = now;
                run.completed_at = Some(run.completed_at.unwrap_or(now));
                let _ = db.upsert_benchlocal_run(&run);
            }
            if final_state != "completed" {
                let suite_target = if final_state == "cancelled" {
                    "cancelled"
                } else {
                    "interrupted"
                };
                let _ = db.transition_incomplete_benchlocal_suites(&run_id_bg, suite_target, now);
            }

            {
                let mut map = records.write();
                if let Some(row) = map.get_mut(&run_id_bg) {
                    if final_state != "completed" {
                        let suite_target = if final_state == "cancelled" {
                            "cancelled"
                        } else {
                            "interrupted"
                        };
                        transition_incomplete_row_suites(row, suite_target);
                    }
                    if let Some(obj) = row.as_object_mut() {
                        obj.insert("state".to_string(), json!(final_state));
                        obj.insert("done".to_string(), json!(done));
                        if total > 0 {
                            obj.insert("total".to_string(), json!(total));
                        }
                        if let Some(sc) = overall_score {
                            obj.insert("overallScore".to_string(), json!(sc));
                        }
                        obj.insert("completed".to_string(), json!(now));
                        obj.insert("updatedAt".to_string(), json!(now));
                        obj.remove("current");
                        if let Some(ref e) = error_msg {
                            obj.insert("error".to_string(), json!(e));
                        }
                    }
                }
            }

            if !already_emitted {
                sse.emit(
                    "benchlocal_event",
                    json!({
                        "event": "run_done",
                        "runId": run_id_bg,
                        "state": final_state,
                        "done": done,
                        "total": total,
                        "overallScore": overall_score,
                        "error": error_msg,
                        "updatedAt": now,
                    }),
                );
                sse.emit_job_update(json!({
                    "id": run_id_bg,
                    "kind": "benchlocal",
                    "state": final_state,
                    "done": done,
                    "total": total,
                    "updatedAt": now,
                }));
            }
        });
    }

    pub async fn cancel_run(&self, id: &str) -> AppResult<Value> {
        let _ = self.detail(id)?;
        let (is_active, cancel_opt, done_rx_opt) = {
            let active = self.active_job_id.read();
            if active.as_deref() == Some(id) {
                (
                    true,
                    self.active_cancel.read().clone(),
                    self.active_done.read().clone(),
                )
            } else {
                (false, None, None)
            }
        };
        if is_active {
            if let Some(handle) = cancel_opt {
                handle.trigger();
            }
            if self.socket_path.exists() {
                // Host-broker protocol v2 out-of-band `cancel-run` succeeds even while Node
                // still holds the primary control socket.
                let _ = self
                    .broker_request("cancel-run", json!({ "runId": id }), 10_000)
                    .await;
            }
            // Wait up to 6s for the background runner & `ActiveJobGuard::drop` to terminate the
            // Node child and release `active_job_id` cleanly before falling back.
            if let Some(mut rx) = done_rx_opt {
                let _ = tokio::time::timeout(
                    Duration::from_secs(6),
                    rx.wait_for(|done| *done),
                )
                .await;
            }
            // Guarded fallback clear: ONLY release if still occupied by the exact same `id`
            // so we never clobber a newly launched run's active slot.
            let mut active = self.active_job_id.write();
            if active.as_deref() == Some(id) {
                *active = None;
                *self.active_cancel.write() = None;
                *self.active_done.write() = None;
            }
        }
        let now = now_ms();
        if let Ok(Some(mut run)) = self.db.get_benchlocal_run(id) {
            run.state = "cancelled".to_string();
            run.updated_at = now;
            run.completed_at = Some(run.completed_at.unwrap_or(now));
            let _ = self.db.upsert_benchlocal_run(&run);
        }
        let _ = self
            .db
            .transition_incomplete_benchlocal_suites(id, "cancelled", now);

        let mut row = self.detail(id)?;
        transition_incomplete_row_suites(&mut row, "cancelled");
        if let Some(obj) = row.as_object_mut() {
            obj.insert("state".to_string(), json!("cancelled"));
            obj.insert("completed".to_string(), json!(now));
            obj.insert("updatedAt".to_string(), json!(now));
            obj.remove("current");
        }
        // Update lightweight in-memory cache ONLY; NEVER overwrite disk `meta.json`!
        self.records.write().insert(id.to_string(), row.clone());
        let done = row.get("done").and_then(Value::as_i64).unwrap_or(0);
        let total = row.get("total").and_then(Value::as_i64).unwrap_or(0);
        self.sse.emit(
            "benchlocal_event",
            json!({
                "event": "run_done",
                "runId": id,
                "state": "cancelled",
                "done": done,
                "total": total,
                "updatedAt": now,
            }),
        );
        self.sse.emit_job_update(json!({
            "id": id,
            "kind": "benchlocal",
            "state": "cancelled",
            "done": done,
            "total": total,
            "updatedAt": now,
        }));
        Ok(row)
    }
}

/// Effort-aware default per-request inference timeout:
/// - `off` / `low` / `medium` / unspecified -> `300s`
/// - `high` -> `600s`
/// - `xhigh` -> `900s`
pub fn default_request_timeout_for_effort(thinking: Option<&str>, effort: Option<&str>) -> u64 {
    if thinking
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
        == Some("off")
    {
        return DEFAULT_REQUEST_TIMEOUT_SECS;
    }
    match effort
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("xhigh") => 900,
        Some("high") => 600,
        _ => DEFAULT_REQUEST_TIMEOUT_SECS,
    }
}

/// Defense-in-depth compatibility normalizer for BenchLocal run payloads.
/// Transparently merges top-level `sampling` (object), `thinking`, `effort`,
/// `thinking_token_budget`, `thinkingBudget` (mapped to `thinking_token_budget`),
/// and `request_timeout_seconds` / `requestTimeoutSeconds` into `payload["options"]`
/// without clobbering keys already set inside `options`, applying effort-aware default
/// timeouts (`300s`/`600s`/`900s`) and clamping explicit values up to `3600s`.
pub fn normalize_bench_run_payload_options(payload: &mut Value) {
    let Some(root) = payload.as_object() else {
        return;
    };

    let mut options_map = root
        .get("options")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();

    // Canonicalize `thinkingBudget` -> `thinking_token_budget` inside existing `options`.
    if let Some(tb) = options_map.get("thinkingBudget").cloned() {
        if !tb.is_null() && !options_map.contains_key("thinking_token_budget") {
            options_map.insert("thinking_token_budget".to_string(), tb);
        }
        options_map = strip_key_preserving_order(&Value::Object(options_map), "thinkingBudget")
            .as_object()
            .cloned()
            .unwrap_or_default();
    }

    // Canonicalize `requestTimeoutSeconds` -> `request_timeout_seconds` inside existing `options`.
    if let Some(rt) = options_map.get("requestTimeoutSeconds").cloned() {
        if !rt.is_null() && !options_map.contains_key("request_timeout_seconds") {
            options_map.insert("request_timeout_seconds".to_string(), rt);
        }
        options_map =
            strip_key_preserving_order(&Value::Object(options_map), "requestTimeoutSeconds")
                .as_object()
                .cloned()
                .unwrap_or_default();
    }

    // Merge top-level `thinking`, `effort`, `thinking_token_budget`, `thinkingBudget`,
    // `request_timeout_seconds`, `requestTimeoutSeconds` without clobbering existing keys in `options`.
    for (src_key, dst_key) in [
        ("thinking", "thinking"),
        ("effort", "effort"),
        ("thinking_token_budget", "thinking_token_budget"),
        ("thinkingBudget", "thinking_token_budget"),
        ("request_timeout_seconds", "request_timeout_seconds"),
        ("requestTimeoutSeconds", "request_timeout_seconds"),
    ] {
        if let Some(val) = root.get(src_key) {
            if !val.is_null() && !options_map.contains_key(dst_key) {
                options_map.insert(dst_key.to_string(), val.clone());
            }
        }
    }

    // Merge nested top-level `sampling` object entries without clobbering existing keys.
    if let Some(sampling_map) = root.get("sampling").and_then(Value::as_object) {
        for (k, v) in sampling_map {
            if v.is_null() {
                continue;
            }
            let target_key = match k.as_str() {
                "thinkingBudget" => "thinking_token_budget",
                "requestTimeoutSeconds" => "request_timeout_seconds",
                other => other,
            };
            if !options_map.contains_key(target_key) {
                options_map.insert(target_key.to_string(), v.clone());
            }
        }
    }

    // Apply effort-aware default `request_timeout_seconds` (300/600/900s) and clamp explicit up to 3600s.
    let thinking_str = options_map.get("thinking").and_then(Value::as_str);
    let effort_str = options_map.get("effort").and_then(Value::as_str);
    let explicit_timeout = options_map
        .get("request_timeout_seconds")
        .and_then(|v| {
            v.as_u64()
                .or_else(|| v.as_f64().filter(|f| f.is_finite() && *f > 0.0).map(|f| f.round() as u64))
                .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
        });
    let resolved_timeout = match explicit_timeout {
        Some(secs) => secs.clamp(5, MAX_REQUEST_TIMEOUT_SECS),
        None => default_request_timeout_for_effort(thinking_str, effort_str),
    };
    options_map.insert("request_timeout_seconds".to_string(), json!(resolved_timeout));

    if let Some(root_mut) = payload.as_object_mut() {
        root_mut.insert("options".to_string(), Value::Object(options_map));
    }
}

/// Strip trailing `/` and trailing `/v1` from an engine URL so `benchlocal-proxy.mjs`
/// can safely append `/v1/chat/completions`.
pub fn strip_v1_suffix(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/');
    if let Some(base) = trimmed.strip_suffix("/v1") {
        base.trim_end_matches('/').to_string()
    } else {
        trimmed.to_string()
    }
}

fn normalize_terminal_state(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "completed" | "complete" => "completed",
        "cancelled" | "canceled" => "cancelled",
        "failed" => "failed",
        _ => "interrupted",
    }
}

fn normalize_run_name(value: &str, require_non_empty: bool) -> AppResult<String> {
    let char_count = value.chars().count();
    if char_count > 100 || value.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(AppError::BadRequest(
            "评测名称须为 100 字以内的单行文字".to_string(),
        ));
    }
    let clean = value.trim().to_string();
    if require_non_empty && clean.is_empty() {
        return Err(AppError::BadRequest(
            "评测名称长度须为 1–100 字符".to_string(),
        ));
    }
    Ok(clean)
}

fn default_bench_presets() -> Value {
    json!([
        {
            "id": "default",
            "name": "默认（跟随题包/模型卡）",
            "options": {
                "samplingSource": "auto",
                "thinking": "default",
                "effort": "default",
                "request_timeout_seconds": DEFAULT_REQUEST_TIMEOUT_SECS,
            }
        },
        {
            "id": "thinking-low",
            "name": "思考模式 · 低预算",
            "options": {
                "samplingSource": "auto",
                "thinking": "on",
                "effort": "low",
                "request_timeout_seconds": DEFAULT_REQUEST_TIMEOUT_SECS,
            }
        },
        {
            "id": "thinking-high",
            "name": "思考模式 · 高预算",
            "options": {
                "samplingSource": "auto",
                "thinking": "on",
                "effort": "high",
                "request_timeout_seconds": 600,
            }
        },
        {
            "id": "non-thinking",
            "name": "关闭思考 · 极速模式",
            "options": {
                "samplingSource": "auto",
                "thinking": "off",
                "effort": "default",
                "request_timeout_seconds": DEFAULT_REQUEST_TIMEOUT_SECS,
            }
        }
    ])
}

/// Detect real model thinking & sampling capabilities from the active profile/model directory,
/// matching `benchlocal-contract.mjs`'s `thinkingCapabilities()`.
pub fn detect_thinking_capabilities(
    profile: Option<&ProfileRecord>,
    model_hint: Option<&str>,
) -> Value {
    let arch = profile
        .map(|p| p.rt_config.arch.to_ascii_lowercase())
        .unwrap_or_default();
    let family = profile
        .map(|p| p.model_family.to_ascii_lowercase())
        .unwrap_or_default();
    let model_path = profile
        .map(|p| p.rt_config.model_path.as_str())
        .unwrap_or("");
    let served = profile
        .map(|p| p.rt_config.served_model_name.as_str())
        .or(model_hint)
        .unwrap_or("");
    let lower_all = format!("{arch} {family} {} {}", model_path.to_ascii_lowercase(), served.to_ascii_lowercase());

    // Try reading chat_template from tokenizer_config.json or chat_template.jinja if present.
    let template = read_model_chat_template(model_path);

    // 1. Muse Glimmer
    if arch.contains("muse")
        || family.contains("muse")
        || lower_all.contains("muse_glimmer")
        || lower_all.contains("glimmer")
    {
        let verification = if template.contains("reasoning_effort") {
            "template-and-pinned-engine"
        } else {
            "native-atem-and-pinned-engine"
        };
        return json!({
            "toggle": true,
            "budget": false,
            "budgets": { "low": 8, "medium": 32, "high": 256, "xhigh": 512 },
            "effort": ["low", "medium", "high", "xhigh"],
            "defaultEffort": "xhigh",
            "maxEffort": "xhigh",
            "modelCard": {
                "revision": "muse-glimmer-1.5-30b-nvfp4-v1",
                "defaultEffort": "xhigh",
                "maxEffort": "xhigh",
                "efforts": ["low", "medium", "high", "xhigh"],
                "thinking": { "temperature": 1.0, "top_p": 0.95, "top_k": 64 },
                "nonThinking": { "temperature": 1.0, "top_p": 0.95, "top_k": 64 }
            },
            "parser": "muse_glimmer",
            "reason": "",
            "verification": verification,
        });
    }

    // 2. Qwen4
    if arch == "qwen4" || family == "qwen4_exp" || lower_all.contains("qwen4") {
        let base_name = Path::new(model_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let has_qwen4_card = base_name == "qwen4-35b-a3b-fp8"
            || base_name.contains("qwen4-35b-a3b");
        let mut cap = json!({
            "toggle": true,
            "budget": false,
            "budgets": { "low": 1024, "medium": 4096, "high": 16384 },
            "effort": ["low", "high", "xhigh"],
            "defaultEffort": "high",
            "maxEffort": "xhigh",
            "parser": "qwen4",
            "reason": "",
            "verification": "template-and-pinned-engine",
        });
        if has_qwen4_card {
            if let Some(obj) = cap.as_object_mut() {
                obj.insert(
                    "modelCard".to_string(),
                    json!({
                        "revision": "4b9b611fcf2de6533970ecb8f950b719648b5053",
                        "defaultEffort": "high",
                        "maxEffort": "xhigh",
                        "efforts": ["low", "high", "xhigh"],
                        "thinking": {
                            "temperature": 1,
                            "top_p": 0.95,
                            "top_k": 20,
                            "min_p": 0,
                            "presence_penalty": 0,
                            "repetition_penalty": 1
                        },
                        "nonThinking": {
                            "temperature": 0.7,
                            "top_p": 0.8,
                            "top_k": 20,
                            "min_p": 0,
                            "presence_penalty": 1.5,
                            "repetition_penalty": 1
                        }
                    }),
                );
            }
        }
        return cap;
    }

    // 3. Qwen3.8 / Qwen3.5 / Qwen3
    if arch.starts_with("qwen3") || family.starts_with("qwen3") || lower_all.contains("qwen3") {
        let toggle = template.is_empty() || template.contains("enable_thinking");
        let effort: Vec<&str> = if template.contains("reasoning_effort") {
            vec!["low", "medium", "high"]
        } else {
            vec![]
        };
        return json!({
            "toggle": toggle,
            "budget": toggle,
            "budgets": { "low": 1024, "medium": 4096, "high": 16384 },
            "effort": effort,
            "defaultEffort": "high",
            "maxEffort": "high",
            "parser": "qwen3",
            "reason": if toggle { "" } else { "当前模型模板未确认支持思考开关" },
            "verification": "template-and-pinned-engine",
        });
    }

    // 4. DeepSeek / Nemotron
    let inferred_parser = if lower_all.contains("deepseek") && lower_all.contains("r1") {
        Some("deepseek_r1")
    } else if lower_all.contains("deepseek") {
        Some("deepseek_v3")
    } else if lower_all.contains("nemotron") {
        Some("nemotron_v3")
    } else {
        None
    };
    if let Some(parser) = inferred_parser {
        let toggle = template.is_empty() || template.contains("enable_thinking");
        let effort: Vec<&str> = if template.contains("reasoning_effort") {
            vec!["low", "medium", "high"]
        } else {
            vec![]
        };
        return json!({
            "toggle": toggle,
            "budget": toggle,
            "budgets": { "low": 1024, "medium": 4096, "high": 16384 },
            "effort": effort,
            "defaultEffort": "high",
            "maxEffort": "high",
            "parser": parser,
            "reason": if toggle { "" } else { "当前模型模板未确认支持思考开关" },
            "verification": "template-and-pinned-engine",
        });
    }

    // 5. Fallback inspection from template alone
    let toggle = template.contains("enable_thinking");
    let effort: Vec<&str> = if template.contains("reasoning_effort") {
        vec!["low", "medium", "high"]
    } else {
        vec![]
    };
    json!({
        "toggle": toggle,
        "budget": false,
        "budgets": { "low": 1024, "medium": 4096, "high": 16384 },
        "effort": effort,
        "maxEffort": "high",
        "parser": Value::Null,
        "reason": if toggle { "" } else { "当前模型模板未确认支持思考开关" },
        "verification": "template-and-pinned-engine",
    })
}

fn read_model_chat_template(model_path: &str) -> String {
    if model_path.trim().is_empty() {
        return String::new();
    }
    let dir = Path::new(model_path);
    if !dir.is_dir() {
        return String::new();
    }
    if let Ok(raw) = fs::read_to_string(dir.join("tokenizer_config.json")) {
        if let Ok(val) = serde_json::from_str::<Value>(&raw) {
            if let Some(tmpl) = val.get("chat_template").and_then(Value::as_str) {
                if !tmpl.is_empty() {
                    return tmpl.to_string();
                }
            }
        }
    }
    fs::read_to_string(dir.join("chat_template.jinja")).unwrap_or_default()
}

/// Build the runtime snapshot recorded inside each BenchLocal report.
pub fn build_bench_snapshot(
    profile: Option<&ProfileRecord>,
    model_name: &str,
    max_model_len: Option<u64>,
    version: &str,
    effective_tuning: Option<&Value>,
) -> Value {
    let mut map = Map::new();
    map.insert("engine".to_string(), json!(format!("sm75-rt / {version}")));
    map.insert("version".to_string(), json!(version));
    map.insert("activeRuntime".to_string(), json!("sm75-rt"));
    map.insert("requestedRuntime".to_string(), json!("sm75-rt"));
    map.insert("fallbackUsed".to_string(), json!(false));
    map.insert("model".to_string(), json!(model_name));

    if let Some(prof) = profile {
        let rt = &prof.rt_config;
        let ctx_len = max_model_len.or_else(|| {
            if rt.max_model_len > 0 {
                Some(rt.max_model_len as u64)
            } else {
                None
            }
        });
        let draft_name = if rt.draft_model.trim().is_empty() {
            Value::Null
        } else {
            Path::new(&rt.draft_model)
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| json!(s))
                .unwrap_or(Value::Null)
        };
        map.insert("profileId".to_string(), json!(prof.id));
        map.insert("profileName".to_string(), json!(prof.name));
        map.insert("arch".to_string(), json!(rt.arch));
        map.insert("modelFamily".to_string(), json!(prof.model_family));
        map.insert("quant".to_string(), json!(rt.quant));
        map.insert("quantization".to_string(), json!(rt.quant));
        map.insert("tp".to_string(), json!(rt.tp));
        map.insert("dp".to_string(), json!(rt.dp));
        map.insert("ep".to_string(), json!(rt.ep));
        map.insert("dcp".to_string(), json!(rt.dcp));
        map.insert("kv".to_string(), json!(rt.kv_cache_dtype));
        map.insert("kvCacheDtype".to_string(), json!(rt.kv_cache_dtype));
        map.insert("maxSeqs".to_string(), json!(rt.max_num_seqs));
        map.insert("denseQuant".to_string(), json!(rt.dense_quant));
        map.insert("lmHeadQuant".to_string(), json!(rt.lm_head_quant));
        if let Some(c) = ctx_len {
            map.insert("context".to_string(), json!(c));
        }
        map.insert(
            "speculation".to_string(),
            json!({
                "method": if rt.spec_method == "off" { "none" } else { rt.spec_method.as_str() },
                "tokens": if rt.spec_method == "off" { 0 } else { rt.num_speculative_tokens },
                "draft": draft_name,
            }),
        );
    } else if let Some(c) = max_model_len {
        map.insert("context".to_string(), json!(c));
    }

    if let Some(tuning) = effective_tuning {
        map.insert("effectiveTuning".to_string(), redact_benchlocal_value(tuning));
    }

    Value::Object(map)
}

/// Build the structured identity object for the model & runtime under test.
pub fn build_bench_identity(
    profile: Option<&ProfileRecord>,
    model_name: &str,
    version: &str,
    snapshot: &Value,
) -> Value {
    let model_cfg = profile
        .map(|p| Path::new(&p.rt_config.model_path).join("config.json"))
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .unwrap_or_else(|| json!({}));

    let fingerprint_input = json!({
        "config": model_cfg,
        "modelName": model_name,
        "snapshot": snapshot,
    });
    let fingerprint = compute_report_digest(&fingerprint_input);

    json!({
        "engine": "sm75-rt",
        "version": version,
        "profileId": profile.map(|p| p.id.as_str()),
        "model": profile.map(|p| p.rt_config.served_model_name.as_str()).unwrap_or(model_name),
        "modelName": model_name,
        "arch": profile.map(|p| p.rt_config.arch.as_str()),
        "quant": profile.map(|p| p.rt_config.quant.as_str()),
        "tp": profile.map(|p| p.rt_config.tp),
        "dp": profile.map(|p| p.rt_config.dp),
        "fingerprint": fingerprint,
    })
}

/// Extract a suite's numeric score (0..=100), preferring `suite.score` then `suite.summary.totalScore`.
pub fn pack_suite_score(suite: &Value) -> Option<f64> {
    suite
        .get("score")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .or_else(|| {
            suite
                .get("summary")
                .and_then(|s| s.get("totalScore"))
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite())
        })
}

/// Extract a single scenario result's numeric score (0..=100), skipping cancelled items.
pub fn pack_result_score(result: &Value) -> Option<f64> {
    if result.get("status").and_then(Value::as_str) == Some("cancelled") {
        return None;
    }
    result
        .get("score")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .or_else(|| {
            result
                .get("scoringScore")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite())
        })
}

/// Restore missing `score` fields on suites and results in place.
pub fn restore_pack_scores(row: &mut Value) {
    if let Some(suites) = row.get_mut("suites").and_then(Value::as_array_mut) {
        for suite in suites {
            let s_score = pack_suite_score(suite);
            if let Some(sobj) = suite.as_object_mut() {
                match s_score {
                    Some(v) => {
                        sobj.insert("score".to_string(), json!(v));
                    }
                    None => {
                        sobj.entry("score".to_string()).or_insert(Value::Null);
                    }
                }
            }
            if let Some(results) = suite.get_mut("results").and_then(Value::as_array_mut) {
                for res in results {
                    let r_score = pack_result_score(res);
                    if let Some(robj) = res.as_object_mut() {
                        match r_score {
                            Some(v) => {
                                robj.insert("score".to_string(), json!(v));
                            }
                            None => {
                                robj.entry("score".to_string()).or_insert(Value::Null);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Build a lightweight summary object for `list_jobs()`, omitting raw transcripts/results/events.
pub fn summarize_job_record(row: &Value) -> Value {
    let id = row.get("id").and_then(Value::as_str).unwrap_or("");
    let name = row.get("name").and_then(Value::as_str).unwrap_or("");
    let label = row
        .get("label")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(name);
    let raw_state = row.get("state").and_then(Value::as_str).unwrap_or("unknown");
    let state = if raw_state == "complete" {
        "completed"
    } else {
        raw_state
    };
    let created = row.get("created").and_then(Value::as_i64);
    let completed = row.get("completed").and_then(Value::as_i64);

    let mut pack_scores = Map::new();
    let mut score_sum = 0.0f64;
    let mut score_count = 0usize;
    let mut total_cases = 0u64;
    let mut passed_cases = 0u64;
    let mut light_suites = Vec::new();

    if let Some(suites) = row.get("suites").and_then(Value::as_array) {
        for suite in suites {
            let sid = suite.get("id").and_then(Value::as_str).unwrap_or("");
            let score = pack_suite_score(suite);
            if !sid.is_empty() {
                pack_scores.insert(
                    sid.to_string(),
                    score.map(|v| json!(v)).unwrap_or(Value::Null),
                );
            }
            if let Some(s) = score {
                score_sum += s;
                score_count += 1;
            }
            let stotal = suite.get("total").and_then(Value::as_u64).unwrap_or(0);
            total_cases = total_cases.saturating_add(stotal);
            let mut sdone = 0u64;
            let mut spassed = 0u64;
            if let Some(results) = suite.get("results").and_then(Value::as_array) {
                sdone = results.len() as u64;
                for r in results {
                    if r.get("status").and_then(Value::as_str) == Some("pass") {
                        spassed += 1;
                    }
                }
            } else if let Some(d) = suite.get("done").and_then(Value::as_u64) {
                sdone = d;
            }
            passed_cases = passed_cases.saturating_add(spassed);

            let mut light = Map::new();
            for key in [
                "id",
                "name",
                "label",
                "version",
                "sourceDigest",
                "scorerVersion",
                "state",
                "total",
                "current",
                "protocolFingerprint",
            ] {
                if let Some(v) = suite.get(key) {
                    light.insert(key.to_string(), v.clone());
                }
            }
            light.insert(
                "score".to_string(),
                score.map(|v| json!(v)).unwrap_or(Value::Null),
            );
            light.insert("done".to_string(), json!(sdone));
            light.insert("passed".to_string(), json!(spassed));
            light_suites.push(Value::Object(light));
        }
    }

    if total_cases == 0 {
        total_cases = row.get("total").and_then(Value::as_u64).unwrap_or(0);
    }
    let overall_score = if score_count > 0 {
        Some(((score_sum / score_count as f64) * 100.0).round() / 100.0)
    } else {
        None
    };

    json!({
        "kind": row.get("kind").and_then(Value::as_str).unwrap_or(BENCHLOCAL_REPORT_KIND),
        "schemaVersion": row.get("schemaVersion").and_then(Value::as_u64).unwrap_or(2),
        "id": id,
        "name": name,
        "label": label,
        "state": state,
        "source": row.get("source").and_then(Value::as_str).unwrap_or("native"),
        "protocol": row.get("protocol").and_then(Value::as_str).unwrap_or(BENCHLOCAL_PROTOCOL),
        "created": created,
        "createdAt": created,
        "completed": completed,
        "finishedAt": completed,
        "model": row.get("model").cloned().unwrap_or_else(|| json!({})),
        "options": row.get("options").cloned().unwrap_or_else(|| json!({})),
        "selection": row.get("selection").cloned().unwrap_or_else(|| json!([])),
        "partialTest": row.get("partialTest").and_then(Value::as_bool).unwrap_or(false),
        "replayOf": row.get("replayOf").cloned().unwrap_or(Value::Null),
        "done": row.get("done").and_then(Value::as_u64).unwrap_or(0),
        "total": row.get("total").and_then(Value::as_u64).unwrap_or(total_cases),
        "overallScore": overall_score,
        "packScores": Value::Object(pack_scores),
        "totalCases": total_cases,
        "passedCases": passed_cases,
        "error": row.get("error").cloned().unwrap_or(Value::Null),
        "current": row.get("current").cloned().unwrap_or(Value::Null),
        "suites": light_suites,
    })
}

/// Remove a top-level key from a JSON object while preserving exact insertion order of all other keys.
fn strip_key_preserving_order(value: &Value, key_to_remove: &str) -> Value {
    let Some(obj) = value.as_object() else {
        return value.clone();
    };
    let mut out = Map::new();
    for (k, v) in obj {
        if k != key_to_remove {
            out.insert(k.clone(), v.clone());
        }
    }
    Value::Object(out)
}

/// Serialize a JSON `Value` matching JavaScript `JSON.stringify` formatting for numbers
/// (e.g., integral `f64` like `100.0` renders as `100`), preserving key insertion order.
fn to_js_canonical_json(value: &Value) -> String {
    let normalized = normalize_js_numbers(value);
    serde_json::to_string(&normalized).unwrap_or_default()
}

fn normalize_js_numbers(value: &Value) -> Value {
    match value {
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if n.is_f64()
                    && f.is_finite()
                    && f.fract() == 0.0
                    && f.abs() <= 9_007_199_254_740_991.0
                {
                    if f >= 0.0 {
                        return Value::Number(serde_json::Number::from(f as u64));
                    } else {
                        return Value::Number(serde_json::Number::from(f as i64));
                    }
                }
            }
            Value::Number(n.clone())
        }
        Value::Array(arr) => Value::Array(arr.iter().map(normalize_js_numbers).collect()),
        Value::Object(obj) => {
            let mut out = Map::new();
            for (k, v) in obj {
                out.insert(k.clone(), normalize_js_numbers(v));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// Compute the SHA-256 hex digest matching `benchlocal-contract.mjs`'s `digest(value)`.
pub fn compute_report_digest(value: &Value) -> String {
    let serialized = to_js_canonical_json(value);
    sha256_hex(serialized.as_bytes())
}

/// Redact secret fields, bearer tokens, and internal service URLs from a report JSON value.
pub fn redact_benchlocal_value(value: &Value) -> Value {
    match value {
        Value::String(s) => Value::String(redact_benchlocal_string(s)),
        Value::Array(arr) => Value::Array(arr.iter().map(redact_benchlocal_value).collect()),
        Value::Object(obj) => {
            let mut out = Map::new();
            for (k, v) in obj {
                if is_sensitive_key(k) {
                    continue;
                }
                out.insert(k.clone(), redact_benchlocal_value(v));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn is_sensitive_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    for suffix in [
        "apikey",
        "api_key",
        "authorization",
        "password",
        "secret",
        "access_token",
        "auth_token",
        "base_url",
        "baseurl",
        "verifierurl",
        "verifier_url",
        "enginekey",
        "engine_key",
    ] {
        if lower == suffix || lower.ends_with(&format!("_{suffix}")) {
            return true;
        }
    }
    false
}

fn redact_benchlocal_string(input: &str) -> String {
    // 1. Redact Bearer tokens >= 16 chars
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = find_ascii_case_insensitive(rest, "bearer ") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + 7..];
        let ws_len = after.len() - after.trim_start_matches([' ', '\t']).len();
        let tok_start = &after[ws_len..];
        let tok_len = tok_start
            .bytes()
            .take_while(|b| {
                b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'/' | b'+' | b'-' | b'=')
            })
            .count();
        if tok_len >= 16 {
            out.push_str("Bearer [redacted]");
            rest = &tok_start[tok_len..];
        } else {
            out.push_str(&rest[pos..pos + 7]);
            rest = after;
        }
    }
    out.push_str(rest);

    // 2. Redact internal service URLs (127.0.0.1, localhost, 10.x.x.x, sm75-bench-*)
    let mut url_out = String::with_capacity(out.len());
    let mut cursor = out.as_str();
    while let Some(pos) = match (cursor.find("http://"), cursor.find("https://")) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    } {
        url_out.push_str(&cursor[..pos]);
        let slice = &cursor[pos..];
        let end = slice
            .bytes()
            .take_while(|b| !b.is_ascii_whitespace() && !matches!(b, b'"' | b'\'' | b'<' | b'>'))
            .count();
        let candidate = &slice[..end];
        let after_scheme = candidate
            .strip_prefix("https://")
            .or_else(|| candidate.strip_prefix("http://"))
            .unwrap_or("");
        let is_local = after_scheme.starts_with("127.0.0.1")
            || after_scheme.starts_with("localhost")
            || after_scheme.starts_with("10.")
            || after_scheme.starts_with("sm75-bench-");
        if is_local {
            url_out.push_str("[local service]");
        } else {
            url_out.push_str(candidate);
        }
        cursor = &slice[end..];
    }
    url_out.push_str(cursor);
    url_out
}

fn find_ascii_case_insensitive(haystack: &str, needle_lower: &str) -> Option<usize> {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return None;
    }
    for i in 0..=(h.len() - n.len()) {
        if h[i..i + n.len()]
            .iter()
            .zip(n.iter())
            .all(|(a, b)| a.to_ascii_lowercase() == *b)
        {
            return Some(i);
        }
    }
    None
}

/// Produce a portable summary or detailed report with a fresh SHA-256 `integrity` block.
pub fn portable_report(row: &Value, detailed: bool) -> Value {
    let mut cloned = row.clone();
    restore_pack_scores(&mut cloned);
    cloned = strip_key_preserving_order(&cloned, "events");
    cloned = strip_key_preserving_order(&cloned, "integrity");

    if let Some(obj) = cloned.as_object_mut() {
        obj.insert("kind".to_string(), json!(BENCHLOCAL_REPORT_KIND));
        if obj.get("state").and_then(Value::as_str) == Some("complete") {
            obj.insert("state".to_string(), json!("completed"));
        }
    }

    if !detailed {
        if let Some(suites) = cloned.get_mut("suites").and_then(Value::as_array_mut) {
            for suite in suites {
                if let Some(results) = suite.get_mut("results").and_then(Value::as_array_mut) {
                    for res in results {
                        if let Some(robj) = res.as_object() {
                            let mut slim = Map::new();
                            for (k, v) in robj {
                                if !matches!(k.as_str(), "rawLog" | "output" | "requests" | "trace")
                                {
                                    slim.insert(k.clone(), v.clone());
                                }
                            }
                            *res = Value::Object(slim);
                        }
                    }
                }
            }
        }
    }

    let mut cleaned = redact_benchlocal_value(&cloned);
    let digest = compute_report_digest(&cleaned);
    if let Some(obj) = cleaned.as_object_mut() {
        obj.insert(
            "integrity".to_string(),
            json!({
                "algorithm": "sha256",
                "digest": digest,
            }),
        );
    }
    cleaned
}

/// Strict validation for imported BenchLocal reports (matches `benchlocal-contract.mjs` Contract C-603).
pub fn validate_imported_report(value: &Value, catalog: &Value) -> AppResult<Value> {
    let Some(obj) = value.as_object() else {
        return Err(AppError::BadRequest("导入报告必须为 JSON 对象".to_string()));
    };
    if obj.get("kind").and_then(Value::as_str) != Some(BENCHLOCAL_REPORT_KIND) {
        return Err(AppError::BadRequest(format!(
            "不支持的评测报告格式（kind 必须为 {BENCHLOCAL_REPORT_KIND}）"
        )));
    }
    if obj.get("schemaVersion").and_then(Value::as_u64) != Some(2) {
        return Err(AppError::BadRequest("不支持的报告 schemaVersion（仅支持版本 2）".to_string()));
    }
    let Some(suites) = obj.get("suites").and_then(Value::as_array) else {
        return Err(AppError::BadRequest("报告缺少有效的 suites 数组".to_string()));
    };
    if suites.len() > 9 {
        return Err(AppError::BadRequest("报告测试项目数量不能超过 9 项".to_string()));
    }
    if let Some(name_val) = obj.get("name") {
        let Some(name_str) = name_val.as_str() else {
            return Err(AppError::BadRequest("报告名称必须为字符串".to_string()));
        };
        normalize_run_name(name_str, false)?;
    }

    let model_name = obj
        .get("model")
        .and_then(|m| m.get("name"))
        .and_then(Value::as_str);
    match model_name {
        Some(n) if n.len() <= 512 => {}
        _ => return Err(AppError::BadRequest("报告缺少有效的模型信息 model.name".to_string())),
    }

    let created_ok = obj
        .get("created")
        .and_then(Value::as_f64)
        .map(|n| n.is_finite() && n >= 0.0)
        .unwrap_or(false);
    if !created_ok {
        return Err(AppError::BadRequest("报告缺少有效时间戳 created".to_string()));
    }

    let Some(options_obj) = obj.get("options").and_then(Value::as_object) else {
        return Err(AppError::BadRequest("报告缺少有效元数据 options".to_string()));
    };
    if let Some(gen_val) = options_obj.get("generation") {
        let Some(gen_obj) = gen_val.as_object() else {
            return Err(AppError::BadRequest("报告参数 options.generation 格式无效".to_string()));
        };
        for key in [
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
            "max_tokens",
            "seed",
            "request_timeout_seconds",
            "thinking_token_budget",
        ] {
            if let Some(v) = gen_obj.get(key) {
                if !v.is_null() && !v.as_f64().map(f64::is_finite).unwrap_or(false) {
                    return Err(AppError::BadRequest(format!("报告参数 {key} 值无效")));
                }
            }
        }
    }

    let protocol = obj.get("protocol").and_then(Value::as_str).unwrap_or("");
    let fixture_val = obj.get("fixtureId");
    let is_legacy_fixture = protocol == "legacy-unknown"
        && matches!(fixture_val, None | Some(Value::Null));
    if !is_legacy_fixture {
        let valid_fixture = fixture_val
            .and_then(Value::as_str)
            .map(|s| Uuid::parse_str(s).is_ok())
            .unwrap_or(false);
        if !valid_fixture {
            return Err(AppError::BadRequest("报告测试变量标识 fixtureId 无效".to_string()));
        }
    }

    let catalog_packs = catalog
        .get("packs")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let mut suite_ids = HashSet::new();
    for suite in suites {
        let Some(sobj) = suite.as_object() else {
            return Err(AppError::BadRequest("报告测试项目必须为对象".to_string()));
        };
        let Some(sid) = sobj.get("id").and_then(Value::as_str) else {
            return Err(AppError::BadRequest("报告测试项目缺少 id".to_string()));
        };
        if !suite_ids.insert(sid.to_string()) {
            return Err(AppError::BadRequest(format!("报告测试项目重复: {sid}")));
        }
        let Some(results) = sobj.get("results").and_then(Value::as_array) else {
            return Err(AppError::BadRequest(format!("报告测试项目 {sid} 缺少 results 数组")));
        };
        if let Some(score_val) = sobj.get("score") {
            if !score_val.is_null() {
                let ok = score_val
                    .as_f64()
                    .map(|s| s.is_finite() && (0.0..=100.0).contains(&s))
                    .unwrap_or(false);
                if !ok {
                    return Err(AppError::BadRequest("报告分数超出 0–100 范围".to_string()));
                }
            }
        }
        if sobj.get("version").and_then(Value::as_str).is_none()
            || sobj.get("sourceDigest").and_then(Value::as_str).is_none()
        {
            return Err(AppError::BadRequest("报告题库版本或摘要信息无效".to_string()));
        }

        let catalog_pack = catalog_packs
            .iter()
            .find(|p| p.get("id").and_then(Value::as_str) == Some(sid));
        if !catalog_packs.is_empty() {
            let Some(pack) = catalog_pack else {
                return Err(AppError::BadRequest(format!("报告测试项目 {sid} 不在本机题库中")));
            };
            let max_count = pack
                .get("scenarioCount")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            if results.len() > max_count {
                return Err(AppError::BadRequest("报告题目结果数量超过题库上限".to_string()));
            }
            if sobj.get("total").and_then(Value::as_u64) != Some(max_count as u64) {
                return Err(AppError::BadRequest("报告题库题数与本机题库不符".to_string()));
            }
            if let Some(sc_val) = sobj.get("scenarios") {
                let Some(sc_arr) = sc_val.as_array() else {
                    return Err(AppError::BadRequest("报告题目目录无效".to_string()));
                };
                if sc_arr.len() > max_count {
                    return Err(AppError::BadRequest("报告题目目录超出上限".to_string()));
                }
                let mut meta_ids = HashSet::new();
                for meta in sc_arr {
                    let mid = meta.get("id").and_then(Value::as_str).unwrap_or("");
                    let mtitle = meta.get("title").and_then(Value::as_str);
                    if mid.is_empty() || mid.len() > 128 || !meta_ids.insert(mid.to_string()) || mtitle.is_none() {
                        return Err(AppError::BadRequest("报告题目描述无效".to_string()));
                    }
                }
            }
        }

        let same_digest = catalog_pack
            .and_then(|p| p.get("sourceDigest").and_then(Value::as_str))
            .map(|d| sobj.get("sourceDigest").and_then(Value::as_str) == Some(d))
            .unwrap_or(false);
        let mut seen_scenarios = HashSet::new();
        for res in results {
            let Some(robj) = res.as_object() else {
                return Err(AppError::BadRequest("报告题目结果必须为对象".to_string()));
            };
            let sc_id = robj.get("scenarioId").and_then(Value::as_str).unwrap_or("");
            if sc_id.is_empty() || sc_id.len() > 128 || !seen_scenarios.insert(sc_id.to_string()) {
                return Err(AppError::BadRequest("报告题目 ID 重复或无效".to_string()));
            }
            if same_digest {
                if let Some(pack_sc) = catalog_pack
                    .and_then(|p| p.get("scenarios"))
                    .and_then(Value::as_array)
                {
                    if !pack_sc
                        .iter()
                        .any(|x| x.get("id").and_then(Value::as_str) == Some(sc_id))
                    {
                        return Err(AppError::BadRequest(format!(
                            "报告题目 {sc_id} 与题库不符"
                        )));
                    }
                }
            }
            let st = robj.get("status").and_then(Value::as_str).unwrap_or("");
            if !VALID_RESULT_STATUSES.contains(&st) {
                return Err(AppError::BadRequest(format!("报告题目状态无效: {st}")));
            }
            if let Some(sc) = robj.get("score") {
                if !sc.is_null() {
                    let ok = sc
                        .as_f64()
                        .map(|n| n.is_finite() && (0.0..=100.0).contains(&n))
                        .unwrap_or(false);
                    if !ok {
                        return Err(AppError::BadRequest("题目分数无效".to_string()));
                    }
                }
            }
            if let Some(dur) = robj.get("durationMs") {
                if !dur.is_null() {
                    let ok = dur
                        .as_f64()
                        .map(|n| n.is_finite() && n >= 0.0)
                        .unwrap_or(false);
                    if !ok {
                        return Err(AppError::BadRequest("题目耗时无效".to_string()));
                    }
                }
            }
            if let Some(reqs) = robj.get("requests") {
                let Some(req_arr) = reqs.as_array() else {
                    return Err(AppError::BadRequest("题目请求轨迹必须为数组".to_string()));
                };
                if req_arr.len() > 1000 {
                    return Err(AppError::BadRequest("题目请求轨迹超出 1000 条上限".to_string()));
                }
            }
        }
    }

    let Some(selection) = obj.get("selection").and_then(Value::as_array) else {
        return Err(AppError::BadRequest("报告缺少有效的 selection 列表".to_string()));
    };
    let mut sel_set = HashSet::new();
    if selection.is_empty() || selection.len() > 9 {
        return Err(AppError::BadRequest("报告选择项目数量无效".to_string()));
    }
    for item in selection {
        let Some(sid) = item.as_str() else {
            return Err(AppError::BadRequest("报告选择项目必须为字符串".to_string()));
        };
        if !sel_set.insert(sid.to_string()) || !suite_ids.contains(sid) {
            return Err(AppError::BadRequest("报告选择项目无效或重复".to_string()));
        }
    }

    // Verify SHA-256 `integrity` digest if present.
    if let Some(integrity) = obj.get("integrity") {
        if !integrity.is_null() {
            let Some(iobj) = integrity.as_object() else {
                return Err(AppError::BadRequest("报告完整性字段格式无效".to_string()));
            };
            if let Some(algo) = iobj.get("algorithm").and_then(Value::as_str) {
                if !algo.eq_ignore_ascii_case("sha256") {
                    return Err(AppError::BadRequest("不支持的报告完整性算法".to_string()));
                }
            }
            let Some(expected_digest) = iobj.get("digest").and_then(Value::as_str) else {
                return Err(AppError::BadRequest("报告完整性摘要缺失".to_string()));
            };
            let without_integrity = strip_key_preserving_order(value, "integrity");
            let js_digest = compute_report_digest(&without_integrity);
            let raw_digest = serde_json::to_string(&without_integrity)
                .map(|s| sha256_hex(s.as_bytes()))
                .unwrap_or_default();
            if expected_digest != js_digest && expected_digest != raw_digest {
                return Err(AppError::BadRequest("报告完整性校验失败".to_string()));
            }
        }
    }

    // Enforce nesting depth, string length, and prototype-pollution key checks.
    validate_json_tree(value, 0)?;

    Ok(redact_benchlocal_value(value))
}

fn validate_json_tree(item: &Value, depth: usize) -> AppResult<()> {
    if depth > MAX_IMPORT_DEPTH {
        return Err(AppError::BadRequest("报告嵌套过深".to_string()));
    }
    match item {
        Value::String(s) => {
            if s.len() > MAX_IMPORT_STRING_BYTES {
                return Err(AppError::BadRequest("报告字段过大".to_string()));
            }
        }
        Value::Array(arr) => {
            for elem in arr {
                validate_json_tree(elem, depth + 1)?;
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                if matches!(k.as_str(), "__proto__" | "constructor" | "prototype") {
                    return Err(AppError::BadRequest(format!("报告字段名不允许: {k}")));
                }
                validate_json_tree(v, depth + 1)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Escape a single CSV cell per RFC 4180 and neutralize spreadsheet formula injection
/// by prefixing leading `=`, `+`, `-`, `@`, `\t`, `\r` (or leading whitespace + formula char) with `'`.
pub fn csv_escape_cell(raw: &str) -> String {
    let needs_neutralize = raw
        .chars()
        .next()
        .map(|c| matches!(c, '=' | '+' | '-' | '@' | '\t' | '\r'))
        .unwrap_or(false)
        || raw
            .trim_start()
            .chars()
            .next()
            .map(|c| matches!(c, '=' | '+' | '-' | '@'))
            .unwrap_or(false);
    let escaped = raw.replace('"', "\"\"");
    if needs_neutralize {
        format!("\"'{escaped}\"")
    } else {
        format!("\"{escaped}\"")
    }
}

fn format_csv_opt_num(val: Option<&Value>) -> String {
    match val {
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else if let Some(f) = n.as_f64().filter(|f| f.is_finite()) {
                if f.fract() == 0.0 && f.abs() <= 9_007_199_254_740_991.0 {
                    format!("{}", f as i64)
                } else {
                    format!("{f}")
                }
            } else {
                String::new()
            }
        }
        Some(Value::String(s)) => s.clone(),
        _ => String::new(),
    }
}

/// Render a BenchLocal report as an 11-column UTF-8 BOM CSV with formula-injection neutralization.
pub fn report_to_csv(row: &Value) -> String {
    let header = [
        "test_name",
        "model",
        "preset",
        "suite",
        "suite_score",
        "scenario",
        "status",
        "score",
        "duration_ms",
        "prompt_tokens",
        "completion_tokens",
    ];
    let mut lines = Vec::new();
    lines.push(
        header
            .iter()
            .map(|h| csv_escape_cell(h))
            .collect::<Vec<_>>()
            .join(","),
    );

    let test_name = row.get("name").and_then(Value::as_str).unwrap_or("");
    let model_name = row
        .get("model")
        .and_then(|m| m.get("name"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let preset = row
        .get("options")
        .and_then(|o| o.get("presetName"))
        .and_then(Value::as_str)
        .unwrap_or("");

    if let Some(suites) = row.get("suites").and_then(Value::as_array) {
        for suite in suites {
            let suite_id = suite.get("id").and_then(Value::as_str).unwrap_or("");
            let suite_score = pack_suite_score(suite)
                .map(|v| format_csv_opt_num(Some(&json!(v))))
                .unwrap_or_default();
            if let Some(results) = suite.get("results").and_then(Value::as_array) {
                for r in results {
                    let scenario = r.get("scenarioId").and_then(Value::as_str).unwrap_or("");
                    let status = r.get("status").and_then(Value::as_str).unwrap_or("");
                    let score = pack_result_score(r)
                        .map(|v| format_csv_opt_num(Some(&json!(v))))
                        .unwrap_or_default();
                    let duration_ms = format_csv_opt_num(r.get("durationMs"));
                    let prompt_tokens = format_csv_opt_num(
                        r.get("tokenUsage").and_then(|t| t.get("prompt_tokens")),
                    );
                    let completion_tokens = format_csv_opt_num(
                        r.get("tokenUsage").and_then(|t| t.get("completion_tokens")),
                    );

                    let cells = [
                        test_name,
                        model_name,
                        preset,
                        suite_id,
                        suite_score.as_str(),
                        scenario,
                        status,
                        score.as_str(),
                        duration_ms.as_str(),
                        prompt_tokens.as_str(),
                        completion_tokens.as_str(),
                    ];
                    lines.push(
                        cells
                            .iter()
                            .map(|c| csv_escape_cell(c))
                            .collect::<Vec<_>>()
                            .join(","),
                    );
                }
            }
        }
    }

    format!("\u{FEFF}{}", lines.join("\r\n"))
}

fn validate_trace_segment<'a>(raw: &'a str, label: &str) -> AppResult<&'a str> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 128
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(AppError::BadRequest(format!("{label} 参数格式无效")));
    }
    Ok(trimmed)
}

fn strip_heavy_case_fields(case: &Value) -> Value {
    let Some(obj) = case.as_object() else {
        return case.clone();
    };
    let mut out = Map::new();
    for (k, v) in obj {
        if matches!(
            k.as_str(),
            "rawLog" | "requests" | "output" | "trace" | "evaluation"
        ) {
            continue;
        }
        out.insert(k.clone(), v.clone());
    }
    Value::Object(out)
}

fn strip_heavy_row_fields(row: &Value) -> Value {
    let Some(obj) = row.as_object() else {
        return row.clone();
    };
    let mut out = Map::new();
    for (k, v) in obj {
        if k == "events" {
            continue;
        }
        if k == "suites" {
            if let Some(arr) = v.as_array() {
                let light_suites: Vec<Value> = arr
                    .iter()
                    .map(|suite| {
                        let Some(sobj) = suite.as_object() else {
                            return suite.clone();
                        };
                        let mut sout = Map::new();
                        for (sk, sv) in sobj {
                            if sk == "scenarios" {
                                continue;
                            }
                            if sk == "results" {
                                if let Some(rarr) = sv.as_array() {
                                    sout.insert(
                                        sk.clone(),
                                        Value::Array(
                                            rarr.iter().map(strip_heavy_case_fields).collect(),
                                        ),
                                    );
                                    continue;
                                }
                            }
                            sout.insert(sk.clone(), sv.clone());
                        }
                        Value::Object(sout)
                    })
                    .collect();
                out.insert(k.clone(), Value::Array(light_suites));
                continue;
            }
        }
        out.insert(k.clone(), v.clone());
    }
    Value::Object(out)
}

fn transition_incomplete_row_suites(row: &mut Value, to_state: &str) {
    if let Some(suites) = row.get_mut("suites").and_then(Value::as_array_mut) {
        for s in suites {
            if let Some(sobj) = s.as_object_mut() {
                let st = sobj.get("state").and_then(Value::as_str).unwrap_or("");
                if matches!(st, "running" | "pending") {
                    sobj.insert("state".to_string(), json!(to_state));
                }
            }
        }
    }
}

fn merge_live_ephemeral_fields(target: &mut Value, live: &Value) {
    let Some(dst) = target.as_object_mut() else {
        return;
    };
    if let Some(cur) = live.get("current") {
        if !cur.is_null() {
            dst.insert("current".to_string(), cur.clone());
        }
    }
    if let Some(hb) = live.get("liveHeartbeat") {
        if !hb.is_null() {
            dst.insert("liveHeartbeat".to_string(), hb.clone());
        }
    }
}

fn case_record_to_value(c: &BenchLocalCaseRecord) -> Value {
    let mut obj = Map::new();
    obj.insert("scenarioId".to_string(), json!(c.scenario_id));
    obj.insert("status".to_string(), json!(c.status));
    obj.insert("score".to_string(), json!(c.score));
    if let Some(sc) = c.scoring_score {
        obj.insert("scoringScore".to_string(), json!(sc));
    }
    obj.insert("durationMs".to_string(), json!(c.duration_ms));
    if let Some(ttft) = c.ttft_ms {
        obj.insert("ttftMs".to_string(), json!(ttft));
    }
    obj.insert("attempts".to_string(), json!(c.attempts));
    if let Some(ref ek) = c.error_kind {
        obj.insert("errorKind".to_string(), json!(ek));
    }
    if let Some(ref s) = c.summary {
        obj.insert("summary".to_string(), json!(s));
    }
    if let Some(ref n) = c.note {
        obj.insert("note".to_string(), json!(n));
    }
    if let Some(ts) = c.completed_at {
        obj.insert("completedAt".to_string(), json!(ts));
    }
    obj.insert(
        "tokenUsage".to_string(),
        json!({
            "prompt_tokens": c.prompt_tokens,
            "completion_tokens": c.completion_tokens,
        }),
    );
    Value::Object(obj)
}

fn assemble_run_from_db(
    run: &BenchLocalRunRecord,
    suites: &[BenchLocalSuiteRecord],
    cases: &[BenchLocalCaseRecord],
    catalog: &Value,
) -> Value {
    let catalog_packs = catalog
        .get("packs")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let selection: Vec<String> = run
        .selection_json
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    let mut ordered_pack_ids = selection.clone();
    for s in suites {
        if !ordered_pack_ids.iter().any(|p| p == &s.pack_id) {
            ordered_pack_ids.push(s.pack_id.clone());
        }
    }
    for c in cases {
        if !ordered_pack_ids.iter().any(|p| p == &c.pack_id) {
            ordered_pack_ids.push(c.pack_id.clone());
        }
    }

    let mut assembled_suites: Vec<Value> = Vec::with_capacity(ordered_pack_ids.len());
    for pid in &ordered_pack_ids {
        let suite_row = suites.iter().find(|s| s.pack_id == *pid);
        let pack_meta = catalog_packs
            .iter()
            .find(|p| p.get("id").and_then(Value::as_str) == Some(pid.as_str()));
        let pack_cases: Vec<Value> = cases
            .iter()
            .filter(|c| c.pack_id == *pid)
            .map(case_record_to_value)
            .collect();

        let total = suite_row
            .map(|s| s.total)
            .filter(|&t| t > 0)
            .or_else(|| {
                run.scenario_selection_json
                    .get(pid)
                    .and_then(Value::as_array)
                    .map(|a| a.len() as i64)
            })
            .or_else(|| {
                pack_meta
                    .and_then(|p| p.get("scenarioCount"))
                    .and_then(Value::as_i64)
            })
            .unwrap_or(pack_cases.len() as i64);
        let done = suite_row
            .map(|s| s.done.max(pack_cases.len() as i64))
            .unwrap_or(pack_cases.len() as i64);

        let mut s_obj = Map::new();
        s_obj.insert("id".to_string(), json!(pid));
        s_obj.insert(
            "name".to_string(),
            pack_meta
                .and_then(|p| p.get("name"))
                .cloned()
                .unwrap_or_else(|| json!(pid)),
        );
        s_obj.insert(
            "label".to_string(),
            pack_meta
                .and_then(|p| p.get("label"))
                .cloned()
                .unwrap_or_else(|| json!(pid)),
        );
        s_obj.insert(
            "version".to_string(),
            pack_meta
                .and_then(|p| p.get("version"))
                .cloned()
                .unwrap_or_else(|| json!("unknown")),
        );
        s_obj.insert(
            "sourceDigest".to_string(),
            pack_meta
                .and_then(|p| p.get("sourceDigest"))
                .cloned()
                .unwrap_or_else(|| json!("unknown")),
        );
        s_obj.insert(
            "scorerVersion".to_string(),
            pack_meta
                .and_then(|p| p.get("scorerVersion"))
                .cloned()
                .unwrap_or_else(|| json!("unknown")),
        );
        s_obj.insert(
            "state".to_string(),
            json!(suite_row
                .map(|s| s.state.as_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("pending")),
        );
        s_obj.insert("score".to_string(), json!(suite_row.and_then(|s| s.score)));
        s_obj.insert("done".to_string(), json!(done));
        s_obj.insert("total".to_string(), json!(total));
        if let Some(sr) = suite_row {
            if !sr.protocol_fingerprint.is_empty() {
                s_obj.insert(
                    "protocolFingerprint".to_string(),
                    json!(sr.protocol_fingerprint),
                );
            }
            if sr
                .summary_json
                .as_object()
                .is_some_and(|m| !m.is_empty())
            {
                s_obj.insert("summary".to_string(), sr.summary_json.clone());
            }
        }
        s_obj.insert("results".to_string(), Value::Array(pack_cases));
        assembled_suites.push(Value::Object(s_obj));
    }

    let has_partial = run
        .scenario_selection_json
        .as_object()
        .is_some_and(|m| !m.is_empty());

    let mut row = json!({
        "kind": BENCHLOCAL_REPORT_KIND,
        "schemaVersion": 2,
        "id": run.id,
        "name": run.name,
        "label": run.name,
        "state": run.state,
        "source": if run.source.is_empty() { "native" } else { run.source.as_str() },
        "protocol": if run.protocol.is_empty() { BENCHLOCAL_PROTOCOL } else { run.protocol.as_str() },
        "fixtureId": run.fixture_id,
        "replayOf": run.replay_of,
        "model": run.model_json,
        "snapshot": run.snapshot_json,
        "options": run.options_json,
        "selection": run.selection_json,
        "scenarioSelection": if has_partial { run.scenario_selection_json.clone() } else { Value::Null },
        "partialTest": has_partial,
        "created": run.created_at,
        "createdAt": run.created_at,
        "updatedAt": run.updated_at,
        "completed": run.completed_at,
        "finishedAt": run.completed_at,
        "done": run.done,
        "total": run.total,
        "overallScore": run.overall_score,
        "error": run.error,
        "suites": assembled_suites,
    });
    restore_pack_scores(&mut row);
    row
}

fn persist_row_to_sqlite(db: &Db, row: &Value) -> AppResult<()> {
    let id = row
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if id.is_empty() {
        return Ok(());
    }
    let now = now_ms();
    let created_at = row
        .get("created")
        .or_else(|| row.get("createdAt"))
        .and_then(Value::as_i64)
        .unwrap_or(now);
    let updated_at = row
        .get("updatedAt")
        .or_else(|| row.get("nameUpdated"))
        .and_then(Value::as_i64)
        .unwrap_or(now);
    let completed_at = row
        .get("completed")
        .or_else(|| row.get("finishedAt"))
        .and_then(Value::as_i64);
    let raw_state = row
        .get("state")
        .and_then(Value::as_str)
        .unwrap_or("interrupted");
    let state = if raw_state == "complete" {
        "completed"
    } else {
        raw_state
    };
    let overall_score = row
        .get("overallScore")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite());

    let run_rec = BenchLocalRunRecord {
        id: id.to_string(),
        name: row
            .get("name")
            .or_else(|| row.get("label"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        state: state.to_string(),
        source: row
            .get("source")
            .and_then(Value::as_str)
            .unwrap_or("native")
            .to_string(),
        protocol: row
            .get("protocol")
            .and_then(Value::as_str)
            .unwrap_or(BENCHLOCAL_PROTOCOL)
            .to_string(),
        fixture_id: row
            .get("fixtureId")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        replay_of: row
            .get("replayOf")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        model_json: row.get("model").cloned().unwrap_or_else(|| json!({})),
        snapshot_json: row.get("snapshot").cloned().unwrap_or_else(|| json!({})),
        options_json: row.get("options").cloned().unwrap_or_else(|| json!({})),
        selection_json: row.get("selection").cloned().unwrap_or_else(|| json!([])),
        scenario_selection_json: row
            .get("scenarioSelection")
            .cloned()
            .filter(|v| !v.is_null())
            .unwrap_or_else(|| json!({})),
        done: row.get("done").and_then(Value::as_i64).unwrap_or(0),
        total: row.get("total").and_then(Value::as_i64).unwrap_or(0),
        overall_score,
        error: row
            .get("error")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        created_at,
        updated_at,
        completed_at,
    };
    db.upsert_benchlocal_run(&run_rec)?;

    if let Some(suites) = row.get("suites").and_then(Value::as_array) {
        for suite in suites {
            let Some(pack_id) = suite
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let results = suite
                .get("results")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let done = suite
                .get("done")
                .and_then(Value::as_i64)
                .unwrap_or(results.len() as i64)
                .max(results.len() as i64);
            let total = suite
                .get("total")
                .and_then(Value::as_i64)
                .unwrap_or(results.len() as i64);
            let suite_rec = BenchLocalSuiteRecord {
                run_id: id.to_string(),
                pack_id: pack_id.to_string(),
                state: suite
                    .get("state")
                    .and_then(Value::as_str)
                    .unwrap_or("pending")
                    .to_string(),
                score: pack_suite_score(suite),
                done,
                total,
                summary_json: suite.get("summary").cloned().unwrap_or_else(|| json!({})),
                protocol_fingerprint: suite
                    .get("protocolFingerprint")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                updated_at,
            };
            db.upsert_benchlocal_suite(&suite_rec)?;

            for r in &results {
                let Some(scenario_id) = r
                    .get("scenarioId")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let token_usage = r.get("tokenUsage");
                let prompt_tokens = r
                    .get("promptTokens")
                    .or_else(|| token_usage.and_then(|u| u.get("prompt_tokens")))
                    .and_then(Value::as_i64);
                let completion_tokens = r
                    .get("completionTokens")
                    .or_else(|| token_usage.and_then(|u| u.get("completion_tokens")))
                    .and_then(Value::as_i64);
                let case_rec = BenchLocalCaseRecord {
                    run_id: id.to_string(),
                    pack_id: pack_id.to_string(),
                    scenario_id: scenario_id.to_string(),
                    status: r
                        .get("status")
                        .and_then(Value::as_str)
                        .unwrap_or("error")
                        .to_string(),
                    score: r
                        .get("score")
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite()),
                    scoring_score: r
                        .get("scoringScore")
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite()),
                    duration_ms: r.get("durationMs").and_then(Value::as_i64),
                    ttft_ms: r.get("ttftMs").and_then(Value::as_i64),
                    prompt_tokens,
                    completion_tokens,
                    attempts: r.get("attempts").and_then(Value::as_i64).unwrap_or(1),
                    error_kind: r
                        .get("errorKind")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                    summary: r
                        .get("summary")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    note: r.get("note").and_then(Value::as_str).map(str::to_string),
                    completed_at: r
                        .get("completedAt")
                        .and_then(Value::as_i64)
                        .or(completed_at),
                };
                db.upsert_benchlocal_case(&case_rec)?;
            }
        }
    }
    Ok(())
}

fn reconstruct_disk_run(jobs_dir: &Path, id: &str) -> Option<Value> {
    let dir = jobs_dir.join(id);
    if !dir.is_dir() {
        return None;
    }
    let meta_path = dir.join("meta.json");
    if let Ok(raw) = fs::read_to_string(&meta_path) {
        if let Ok(mut val) = serde_json::from_str::<Value>(&raw) {
            if val.get("kind").and_then(Value::as_str) == Some("sm75-benchlocal-report") {
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("kind".to_string(), json!(BENCHLOCAL_REPORT_KIND));
                }
            }
            if val.get("state").and_then(Value::as_str) == Some("complete") {
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("state".to_string(), json!("completed"));
                }
            }
            restore_pack_scores(&mut val);
            return Some(val);
        }
    }

    // Reconstruct from `manifest.json` + `events.jsonl` when `meta.json` is absent.
    let manifest_path = dir.join("manifest.json");
    let raw_manifest = fs::read_to_string(&manifest_path).ok()?;
    let mut row = serde_json::from_str::<Value>(&raw_manifest).ok()?;
    if let Some(obj) = row.as_object_mut() {
        obj.entry("state".to_string())
            .or_insert_with(|| json!("interrupted"));
        obj.entry("done".to_string()).or_insert_with(|| json!(0));
        if let Some(suites) = obj.get_mut("suites").and_then(Value::as_array_mut) {
            for s in suites {
                if let Some(sobj) = s.as_object_mut() {
                    sobj.entry("state".to_string())
                        .or_insert_with(|| json!("pending"));
                    sobj.entry("results".to_string())
                        .or_insert_with(|| json!([]));
                }
            }
        }
    }

    let journal_path = dir.join("events.jsonl");
    if let Ok(journal) = fs::read_to_string(&journal_path) {
        for line in journal.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(ev) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            let ev_type = ev.get("type").and_then(Value::as_str).unwrap_or("");
            match ev_type {
                "suite_started" => {
                    if let Some(sid) = ev.get("suiteId").and_then(Value::as_str) {
                        if let Some(suites) = row.get_mut("suites").and_then(Value::as_array_mut) {
                            if let Some(s) = suites
                                .iter_mut()
                                .find(|s| s.get("id").and_then(Value::as_str) == Some(sid))
                                .and_then(Value::as_object_mut)
                            {
                                s.insert("state".to_string(), json!("running"));
                            }
                        }
                    }
                }
                "case_done" => {
                    if let (Some(sid), Some(scid)) = (
                        ev.get("suiteId").and_then(Value::as_str),
                        ev.get("scenarioId").and_then(Value::as_str),
                    ) {
                        let entry = json!({
                            "scenarioId": scid,
                            "status": ev.get("status").cloned().unwrap_or_else(|| json!("error")),
                            "score": ev.get("score").cloned().unwrap_or(Value::Null),
                            "scoringScore": ev.get("scoringScore").cloned().unwrap_or(Value::Null),
                            "durationMs": ev.get("durationMs").cloned().unwrap_or(Value::Null),
                            "ttftMs": ev.get("ttftMs").cloned().unwrap_or(Value::Null),
                            "attempts": ev.get("attempts").cloned().unwrap_or_else(|| json!(1)),
                            "errorKind": ev.get("errorKind").cloned().unwrap_or(Value::Null),
                            "summary": ev.get("summary").cloned().unwrap_or_else(|| json!("")),
                            "note": ev.get("note").cloned().unwrap_or_else(|| json!("")),
                            "tokenUsage": {
                                "prompt_tokens": ev.get("promptTokens").cloned().unwrap_or(Value::Null),
                                "completion_tokens": ev.get("completionTokens").cloned().unwrap_or(Value::Null),
                            }
                        });
                        if let Some(suites) = row.get_mut("suites").and_then(Value::as_array_mut) {
                            if let Some(s) = suites
                                .iter_mut()
                                .find(|s| s.get("id").and_then(Value::as_str) == Some(sid))
                                .and_then(Value::as_object_mut)
                            {
                                let results = s
                                    .entry("results".to_string())
                                    .or_insert_with(|| json!([]));
                                if let Some(arr) = results.as_array_mut() {
                                    if let Some(pos) = arr.iter().position(|r| {
                                        r.get("scenarioId").and_then(Value::as_str) == Some(scid)
                                    }) {
                                        arr[pos] = entry;
                                    } else {
                                        arr.push(entry);
                                    }
                                }
                            }
                        }
                        if let Some(d) = ev.get("done").and_then(Value::as_i64) {
                            if let Some(obj) = row.as_object_mut() {
                                obj.insert("done".to_string(), json!(d));
                            }
                        }
                    }
                }
                "suite_done" => {
                    if let Some(sid) = ev.get("suiteId").and_then(Value::as_str) {
                        if let Some(suites) = row.get_mut("suites").and_then(Value::as_array_mut) {
                            if let Some(s) = suites
                                .iter_mut()
                                .find(|s| s.get("id").and_then(Value::as_str) == Some(sid))
                                .and_then(Value::as_object_mut)
                            {
                                if let Some(st) = ev.get("state") {
                                    s.insert("state".to_string(), st.clone());
                                }
                                if let Some(sc) = ev.get("score") {
                                    s.insert("score".to_string(), sc.clone());
                                }
                                if let Some(sum) = ev.get("summary") {
                                    if !sum.is_null() {
                                        s.insert("summary".to_string(), sum.clone());
                                    }
                                }
                            }
                        }
                    }
                }
                "run_done" => {
                    if let Some(obj) = row.as_object_mut() {
                        if let Some(st) = ev.get("state") {
                            obj.insert("state".to_string(), st.clone());
                        }
                        if let Some(ts) = ev.get("completedAt").or_else(|| ev.get("time")) {
                            obj.insert("completed".to_string(), ts.clone());
                        }
                        if let Some(sc) = ev.get("overallScore") {
                            obj.insert("overallScore".to_string(), sc.clone());
                        }
                        if let Some(err) = ev.get("error") {
                            if !err.is_null() {
                                obj.insert("error".to_string(), err.clone());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    restore_pack_scores(&mut row);
    Some(row)
}

fn write_imported_traces_to_disk(jobs_dir: &Path, run_id: &str, row: &Value) {
    let Some(suites) = row.get("suites").and_then(Value::as_array) else {
        return;
    };
    for suite in suites {
        let Some(pack_id) = suite
            .get("id")
            .and_then(Value::as_str)
            .and_then(|s| validate_trace_segment(s, "packId").ok())
        else {
            continue;
        };
        let Some(results) = suite.get("results").and_then(Value::as_array) else {
            continue;
        };
        for r in results {
            let has_heavy = r.get("rawLog").is_some()
                || r.get("requests").is_some()
                || r.get("output").is_some()
                || r.get("trace").is_some()
                || r.get("evaluation").is_some();
            if !has_heavy {
                continue;
            }
            let Some(sc_id) = r
                .get("scenarioId")
                .and_then(Value::as_str)
                .and_then(|s| validate_trace_segment(s, "scenarioId").ok())
            else {
                continue;
            };
            let dir = jobs_dir.join(run_id).join("traces").join(pack_id);
            if fs::create_dir_all(&dir).is_ok() {
                set_private_dir_perms(&dir);
                if let Ok(bytes) = serde_json::to_vec(r) {
                    let _ = atomic_write_private(&dir.join(format!("{sc_id}.json")), &bytes);
                }
            }
        }
    }
}

fn hydrate_traces_from_disk(jobs_dir: &Path, run_id: &str, row: &mut Value) {
    let legacy_meta: Option<Value> = {
        let meta_path = jobs_dir.join(run_id).join("meta.json");
        fs::read_to_string(&meta_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
    };
    let Some(suites) = row.get_mut("suites").and_then(Value::as_array_mut) else {
        return;
    };
    for suite in suites {
        let Some(pack_id) = suite
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
        else {
            continue;
        };
        let Ok(safe_pack) = validate_trace_segment(&pack_id, "packId") else {
            continue;
        };
        let Some(results) = suite.get_mut("results").and_then(Value::as_array_mut) else {
            continue;
        };
        for r in results {
            let Some(sc_id) = r
                .get("scenarioId")
                .and_then(Value::as_str)
                .map(str::to_string)
            else {
                continue;
            };
            let Ok(safe_sc) = validate_trace_segment(&sc_id, "scenarioId") else {
                continue;
            };
            let trace_path = jobs_dir
                .join(run_id)
                .join("traces")
                .join(safe_pack)
                .join(format!("{safe_sc}.json"));
            let trace_val = fs::read_to_string(&trace_path)
                .ok()
                .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                .or_else(|| {
                    legacy_meta.as_ref().and_then(|m| {
                        m.get("suites")?
                            .as_array()?
                            .iter()
                            .find(|s| s.get("id").and_then(Value::as_str) == Some(pack_id.as_str()))?
                            .get("results")?
                            .as_array()?
                            .iter()
                            .find(|c| c.get("scenarioId").and_then(Value::as_str) == Some(sc_id.as_str()))
                            .cloned()
                    })
                });
            if let (Some(dst), Some(src)) = (
                r.as_object_mut(),
                trace_val.as_ref().and_then(Value::as_object),
            ) {
                for key in ["rawLog", "requests", "output", "trace", "evaluation"] {
                    if let Some(v) = src.get(key) {
                        if !v.is_null() {
                            dst.insert(key.to_string(), v.clone());
                        }
                    }
                }
            }
        }
    }
}

fn flatten_stored_options_for_node(stored: &Value) -> Value {
    let mut out = Map::new();
    let Some(obj) = stored.as_object() else {
        return Value::Object(out);
    };
    if let Some(gen_obj) = obj.get("generation").and_then(Value::as_object) {
        for (k, v) in gen_obj {
            if !v.is_null() {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    for (k, v) in obj {
        if k == "generation" || v.is_null() {
            continue;
        }
        out.insert(k.clone(), v.clone());
    }
    Value::Object(out)
}

fn persist_record_to_disk(jobs_dir: &Path, id: &str, row: &Value) -> AppResult<()> {
    let dir = jobs_dir.join(id);
    fs::create_dir_all(&dir)
        .map_err(|e| AppError::Internal(format!("创建评测目录失败: {e}")))?;
    set_private_dir_perms(&dir);
    let bytes = serde_json::to_vec(row)
        .map_err(|e| AppError::Internal(format!("序列化评测记录失败: {e}")))?;
    atomic_write_private(&dir.join("meta.json"), &bytes)?;
    Ok(())
}

fn resolve_benchlocal_script(runtime_dir: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("SM75_BENCHLOCAL_SCRIPT") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    let candidates = [
        PathBuf::from("/opt/sm75-workbench/console/benchlocal-native.mjs"),
        runtime_dir
            .parent()
            .map(|p| p.join("console").join("benchlocal-native.mjs"))
            .unwrap_or_default(),
    ];
    candidates
        .into_iter()
        .find(|p| !p.as_os_str().is_empty() && p.is_file())
}

fn build_readiness_states(ready: bool, reason: &str, busy: bool) -> Value {
    let mut states = Map::new();
    for role in EXECUTION_ROLES {
        let mut entry = Map::new();
        entry.insert("ready".to_string(), json!(ready));
        entry.insert("available".to_string(), json!(ready));
        entry.insert("reason".to_string(), json!(reason));
        entry.insert("mode".to_string(), json!("ondemand"));
        if busy {
            entry.insert("busy".to_string(), json!(true));
        }
        states.insert((*role).to_string(), Value::Object(entry));
    }
    Value::Object(states)
}

fn mark_readiness_busy(cached: &Value) -> Value {
    let mut cloned = cached.clone();
    if let Some(map) = cloned.as_object_mut() {
        for entry in map.values_mut() {
            if let Some(obj) = entry.as_object_mut() {
                let ready = obj.get("ready").and_then(Value::as_bool).unwrap_or(false);
                obj.entry("available".to_string())
                    .or_insert_with(|| json!(ready));
                obj.entry("mode".to_string())
                    .or_insert_with(|| json!("ondemand"));
                obj.entry("reason".to_string()).or_insert_with(|| json!(""));
                obj.insert("busy".to_string(), json!(true));
            }
        }
    }
    cloned
}

struct BenchSubprocessOutcome {
    terminal_state: String,
    overall_score: Option<f64>,
    done: i64,
    total: i64,
    error: Option<String>,
    run_done_emitted: bool,
}

/// Persist a discrete `SM75_BENCH_EVENT` directly into SQLite (`benchlocal_runs`,
/// `benchlocal_suites`, `benchlocal_cases`), update lightweight in-memory state, and
/// broadcast SSE `benchlocal_event` (emitting `job_update` ONLY on run start/end).
fn apply_bench_event_to_db_and_cache(
    run_id: &str,
    ev: &Value,
    db: &Db,
    records: &RwLock<HashMap<String, Value>>,
    sse: &SseHub,
    outcome: &mut BenchSubprocessOutcome,
) {
    let ev_type = ev.get("type").and_then(Value::as_str).unwrap_or("");
    let now = now_ms();
    let pack_id = ev
        .get("suiteId")
        .or_else(|| ev.get("packId"))
        .and_then(Value::as_str);

    // Build canonical WebUI `benchlocal_event` payload.
    let mut sse_payload = Map::new();
    sse_payload.insert("event".to_string(), json!(ev_type));
    sse_payload.insert("runId".to_string(), json!(run_id));
    if let Some(pid) = pack_id {
        sse_payload.insert("packId".to_string(), json!(pid));
    }
    for key in [
        "state",
        "scenarioId",
        "status",
        "score",
        "scoringScore",
        "durationMs",
        "ttftMs",
        "promptTokens",
        "completionTokens",
        "attempts",
        "errorKind",
        "summary",
        "note",
        "done",
        "total",
        "liveTokens",
        "elapsedMs",
        "overallScore",
        "error",
    ] {
        if let Some(v) = ev.get(key) {
            if !v.is_null() {
                sse_payload.insert(key.to_string(), v.clone());
            }
        }
    }
    sse_payload.insert("updatedAt".to_string(), json!(now));

    match ev_type {
        "run_started" => {
            let total = ev.get("total").and_then(Value::as_i64).unwrap_or(outcome.total);
            let done = ev.get("skippedCount").and_then(Value::as_i64).unwrap_or(outcome.done);
            outcome.done = done;
            outcome.total = total;
            if let Ok(Some(mut run)) = db.get_benchlocal_run(run_id) {
                run.state = "running".to_string();
                run.done = done;
                if total > 0 {
                    run.total = total;
                }
                if let Some(fid) = ev.get("fixtureId").and_then(Value::as_str) {
                    if !fid.is_empty() {
                        run.fixture_id = fid.to_string();
                    }
                }
                run.error = None;
                run.completed_at = None;
                run.updated_at = now;
                let _ = db.upsert_benchlocal_run(&run);
            }
            sse_payload.entry("state".to_string()).or_insert_with(|| json!("running"));
            sse_payload.entry("done".to_string()).or_insert_with(|| json!(done));
            sse_payload.entry("total".to_string()).or_insert_with(|| json!(total));
            sse.emit("benchlocal_event", Value::Object(sse_payload));
            sse.emit_job_update(json!({
                "id": run_id,
                "kind": "benchlocal",
                "state": "running",
                "done": done,
                "total": total,
                "updatedAt": now,
            }));
        }
        "suite_started" => {
            if let Some(pid) = pack_id {
                let total = ev.get("total").and_then(Value::as_i64).unwrap_or(0);
                let done = ev.get("skippedCount").and_then(Value::as_i64).unwrap_or(0);
                let _ = db.upsert_benchlocal_suite(&BenchLocalSuiteRecord {
                    run_id: run_id.to_string(),
                    pack_id: pid.to_string(),
                    state: "running".to_string(),
                    score: None,
                    done,
                    total,
                    summary_json: json!({}),
                    protocol_fingerprint: String::new(),
                    updated_at: now,
                });
                let mut map = records.write();
                if let Some(suites) = map
                    .get_mut(run_id)
                    .and_then(|r| r.get_mut("suites"))
                    .and_then(Value::as_array_mut)
                {
                    if let Some(s) = suites
                        .iter_mut()
                        .find(|s| s.get("id").and_then(Value::as_str) == Some(pid))
                        .and_then(Value::as_object_mut)
                    {
                        s.insert("state".to_string(), json!("running"));
                    }
                }
            }
            sse_payload.entry("state".to_string()).or_insert_with(|| json!("running"));
            sse.emit("benchlocal_event", Value::Object(sse_payload));
        }
        "case_started" => {
            if let (Some(pid), Some(scid)) = (
                pack_id,
                ev.get("scenarioId").and_then(Value::as_str),
            ) {
                let mut map = records.write();
                if let Some(obj) = map.get_mut(run_id).and_then(Value::as_object_mut) {
                    obj.insert(
                        "current".to_string(),
                        json!({ "suiteId": pid, "packId": pid, "scenarioId": scid }),
                    );
                }
            }
            sse.emit("benchlocal_event", Value::Object(sse_payload));
        }
        "case_heartbeat" => {
            if let (Some(pid), Some(scid)) = (
                pack_id,
                ev.get("scenarioId").and_then(Value::as_str),
            ) {
                let mut map = records.write();
                if let Some(obj) = map.get_mut(run_id).and_then(Value::as_object_mut) {
                    obj.insert(
                        "liveHeartbeat".to_string(),
                        json!({
                            "packId": pid,
                            "scenarioId": scid,
                            "liveTokens": ev.get("liveTokens").and_then(Value::as_u64).unwrap_or(0),
                            "elapsedMs": ev.get("elapsedMs").and_then(Value::as_u64).unwrap_or(0),
                            "ttftMs": ev.get("ttftMs").cloned().unwrap_or(Value::Null),
                            "updatedAt": now,
                        }),
                    );
                }
            }
            sse.emit("benchlocal_event", Value::Object(sse_payload));
        }
        "case_done" => {
            if let (Some(pid), Some(scid)) = (
                pack_id,
                ev.get("scenarioId").and_then(Value::as_str),
            ) {
                let case_rec = BenchLocalCaseRecord {
                    run_id: run_id.to_string(),
                    pack_id: pid.to_string(),
                    scenario_id: scid.to_string(),
                    status: ev
                        .get("status")
                        .and_then(Value::as_str)
                        .unwrap_or("error")
                        .to_string(),
                    score: ev
                        .get("score")
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite()),
                    scoring_score: ev
                        .get("scoringScore")
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite()),
                    duration_ms: ev.get("durationMs").and_then(Value::as_i64),
                    ttft_ms: ev.get("ttftMs").and_then(Value::as_i64),
                    prompt_tokens: ev.get("promptTokens").and_then(Value::as_i64),
                    completion_tokens: ev.get("completionTokens").and_then(Value::as_i64),
                    attempts: ev.get("attempts").and_then(Value::as_i64).unwrap_or(1),
                    error_kind: ev
                        .get("errorKind")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                    summary: ev
                        .get("summary")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    note: ev
                        .get("note")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                    completed_at: Some(now),
                };
                let _ = db.upsert_benchlocal_case(&case_rec);

                let done = ev
                    .get("done")
                    .and_then(Value::as_i64)
                    .unwrap_or_else(|| outcome.done.saturating_add(1));
                let total = ev
                    .get("total")
                    .and_then(Value::as_i64)
                    .filter(|&t| t > 0)
                    .unwrap_or(outcome.total);
                outcome.done = done;
                if total > 0 {
                    outcome.total = total;
                }
                if let Ok(Some(mut run)) = db.get_benchlocal_run(run_id) {
                    run.done = done;
                    if total > 0 {
                        run.total = total;
                    }
                    run.updated_at = now;
                    let _ = db.upsert_benchlocal_run(&run);
                }
                let light_case = case_record_to_value(&case_rec);
                let mut map = records.write();
                if let Some(obj) = map.get_mut(run_id).and_then(Value::as_object_mut) {
                    obj.insert("done".to_string(), json!(done));
                    if total > 0 {
                        obj.insert("total".to_string(), json!(total));
                    }
                    obj.insert("updatedAt".to_string(), json!(now));
                    obj.remove("liveHeartbeat");
                    if let Some(suites) = obj.get_mut("suites").and_then(Value::as_array_mut) {
                        if let Some(s) = suites
                            .iter_mut()
                            .find(|s| s.get("id").and_then(Value::as_str) == Some(pid))
                            .and_then(Value::as_object_mut)
                        {
                            let new_done = {
                                let results = s
                                    .entry("results".to_string())
                                    .or_insert_with(|| json!([]));
                                if let Some(arr) = results.as_array_mut() {
                                    if let Some(pos) = arr.iter().position(|r| {
                                        r.get("scenarioId").and_then(Value::as_str) == Some(scid)
                                    }) {
                                        arr[pos] = light_case;
                                    } else {
                                        arr.push(light_case);
                                    }
                                    Some(arr.len())
                                } else {
                                    None
                                }
                            };
                            if let Some(done_count) = new_done {
                                s.insert("done".to_string(), json!(done_count));
                            }
                        }
                    }
                }
            }
            sse.emit("benchlocal_event", Value::Object(sse_payload));
        }
        "suite_done" => {
            if let Some(pid) = pack_id {
                let state = ev
                    .get("state")
                    .and_then(Value::as_str)
                    .unwrap_or("completed")
                    .to_string();
                let score = ev
                    .get("score")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite());
                let done = ev.get("done").and_then(Value::as_i64).unwrap_or(0);
                let total = ev.get("total").and_then(Value::as_i64).unwrap_or(0);
                let summary_json = ev.get("summary").cloned().unwrap_or_else(|| json!({}));
                let _ = db.upsert_benchlocal_suite(&BenchLocalSuiteRecord {
                    run_id: run_id.to_string(),
                    pack_id: pid.to_string(),
                    state: state.clone(),
                    score,
                    done,
                    total,
                    summary_json: summary_json.clone(),
                    protocol_fingerprint: ev
                        .get("protocolFingerprint")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    updated_at: now,
                });
                let mut map = records.write();
                if let Some(suites) = map
                    .get_mut(run_id)
                    .and_then(|r| r.get_mut("suites"))
                    .and_then(Value::as_array_mut)
                {
                    if let Some(s) = suites
                        .iter_mut()
                        .find(|s| s.get("id").and_then(Value::as_str) == Some(pid))
                        .and_then(Value::as_object_mut)
                    {
                        s.insert("state".to_string(), json!(state));
                        s.insert("score".to_string(), json!(score));
                        s.insert("done".to_string(), json!(done));
                        if total > 0 {
                            s.insert("total".to_string(), json!(total));
                        }
                        if !summary_json.is_null() {
                            s.insert("summary".to_string(), summary_json);
                        }
                    }
                }
            }
            sse.emit("benchlocal_event", Value::Object(sse_payload));
        }
        "run_done" => {
            let raw_state = ev
                .get("state")
                .and_then(Value::as_str)
                .unwrap_or("completed");
            let state = normalize_terminal_state(raw_state).to_string();
            let done = ev.get("done").and_then(Value::as_i64).unwrap_or(outcome.done);
            let total = ev
                .get("total")
                .and_then(Value::as_i64)
                .filter(|&t| t > 0)
                .unwrap_or(outcome.total);
            let overall_score = ev
                .get("overallScore")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite());
            let err_msg = ev
                .get("error")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let completed_at = ev.get("completedAt").and_then(Value::as_i64).unwrap_or(now);

            outcome.terminal_state = state.clone();
            outcome.overall_score = overall_score;
            outcome.done = done;
            if total > 0 {
                outcome.total = total;
            }
            outcome.error = err_msg.clone();
            outcome.run_done_emitted = true;

            if let Ok(Some(mut run)) = db.get_benchlocal_run(run_id) {
                run.state = state.clone();
                run.done = done;
                if total > 0 {
                    run.total = total;
                }
                run.overall_score = overall_score;
                run.error = err_msg.clone();
                run.updated_at = now;
                run.completed_at = Some(completed_at);
                let _ = db.upsert_benchlocal_run(&run);
            }
            {
                let mut map = records.write();
                if let Some(obj) = map.get_mut(run_id).and_then(Value::as_object_mut) {
                    obj.insert("state".to_string(), json!(state));
                    obj.insert("done".to_string(), json!(done));
                    if total > 0 {
                        obj.insert("total".to_string(), json!(total));
                    }
                    if let Some(sc) = overall_score {
                        obj.insert("overallScore".to_string(), json!(sc));
                    }
                    obj.insert("completed".to_string(), json!(completed_at));
                    obj.insert("updatedAt".to_string(), json!(now));
                    obj.remove("current");
                    obj.remove("liveHeartbeat");
                    if let Some(ref e) = err_msg {
                        obj.insert("error".to_string(), json!(e));
                    }
                }
            }
            sse_payload.insert("state".to_string(), json!(state));
            sse_payload.insert("done".to_string(), json!(done));
            sse_payload.insert("total".to_string(), json!(total));
            sse.emit("benchlocal_event", Value::Object(sse_payload));
            sse.emit_job_update(json!({
                "id": run_id,
                "kind": "benchlocal",
                "state": state,
                "done": done,
                "total": total,
                "updatedAt": now,
            }));
        }
        _ => {
            if !ev_type.is_empty() {
                sse.emit("benchlocal_event", Value::Object(sse_payload));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_benchlocal_subprocess(
    script_path: Option<&Path>,
    root_dir: &Path,
    runtime_dir: &Path,
    socket_path: &Path,
    run_id: &str,
    fixture_id: &str,
    payload: Value,
    ctx: &BenchRunContext,
    engine_base_url: &str,
    version: &str,
    capabilities: &Value,
    snapshot: &Value,
    identity: &Value,
    db: Arc<Db>,
    records: Arc<RwLock<HashMap<String, Value>>>,
    sse: Arc<SseHub>,
    cancel: Arc<CancelHandle>,
) -> Result<BenchSubprocessOutcome, String> {
    let Some(script) = script_path else {
        return Err(
            "未找到 BenchLocal 原生执行模块 (/opt/sm75-workbench/console/benchlocal-native.mjs)"
                .to_string(),
        );
    };
    let node_bin = if Path::new("/usr/local/bin/node").exists() {
        "/usr/local/bin/node"
    } else {
        "node"
    };

    let clean_url = strip_v1_suffix(engine_base_url);
    let spec = json!({
        "scriptPath": script.to_string_lossy(),
        "rootDir": root_dir.to_string_lossy(),
        "runtimeDir": runtime_dir.to_string_lossy(),
        "runId": run_id,
        "fixtureId": fixture_id,
        "payload": payload,
        "model": ctx.active_model,
        "modelName": ctx.model_name,
        "profileId": ctx.profile_id,
        "profileName": ctx.profile_name,
        "url": clean_url,
        "engineKey": ctx.engine_api_key,
        "version": version,
        "capabilities": capabilities,
        "snapshot": snapshot,
        "identity": identity,
    });
    let spec_bytes =
        serde_json::to_vec(&spec).map_err(|e| format!("序列化任务配置失败: {e}"))?;

    let mut cmd = Command::new(node_bin);
    cmd.args(["--input-type=module", "-e", BENCHLOCAL_NODE_DRIVER])
        .env("SM75_BENCHLOCAL_RUNTIME", runtime_dir)
        .env("SM75_BENCH_BROKER_SOCKET", socket_path)
        .env("CUDA_VISIBLE_DEVICES", "")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("启动 BenchLocal 执行进程失败: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&spec_bytes).await;
        let _ = stdin.shutdown().await;
    }

    let stderr_tail = Arc::new(parking_lot::Mutex::new(String::new()));
    if let Some(stderr) = child.stderr.take() {
        let err_buf = Arc::clone(&stderr_tail);
        tokio::spawn(async move {
            let mut reader = BufReader::new(stderr);
            let mut line = String::new();
            while let Ok(n) = reader.read_line(&mut line).await {
                if n == 0 {
                    break;
                }
                {
                    let mut g = err_buf.lock();
                    g.push_str(&line);
                    crate::config::truncate_utf8_tail_in_place(&mut g, 8192);
                }
                line.clear();
            }
        });
    }

    if cancel.is_cancelled() {
        terminate_bench_child(&mut child).await;
        return Err("测试已取消".to_string());
    }

    let mut outcome = BenchSubprocessOutcome {
        terminal_state: "completed".to_string(),
        overall_score: None,
        done: db
            .get_benchlocal_run(run_id)
            .ok()
            .flatten()
            .map(|r| r.done)
            .unwrap_or(0),
        total: db
            .get_benchlocal_run(run_id)
            .ok()
            .flatten()
            .map(|r| r.total)
            .unwrap_or(0),
        error: None,
        run_done_emitted: false,
    };

    if let Some(out) = child.stdout.take() {
        let mut lines = BufReader::new(out).lines();
        let hard_cap = tokio::time::sleep(Duration::from_secs(BENCH_HARD_CAP_SECS));
        let watchdog = tokio::time::sleep(Duration::from_secs(BENCH_ZERO_PROGRESS_WATCHDOG_SECS));
        tokio::pin!(hard_cap);
        tokio::pin!(watchdog);

        let mut heartbeat = tokio::time::interval(Duration::from_secs(BENCH_SSE_HEARTBEAT_SECS));
        heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut last_sse_emit = Instant::now();

        loop {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    terminate_bench_child(&mut child).await;
                    return Err("测试已取消".to_string());
                }
                _ = &mut hard_cap => {
                    terminate_bench_child(&mut child).await;
                    return Err("测试达到 24 小时硬上限".to_string());
                }
                _ = &mut watchdog => {
                    terminate_bench_child(&mut child).await;
                    return Err("评测超过 45 分钟无任何进展，已自动中止".to_string());
                }
                _ = heartbeat.tick() => {
                    if last_sse_emit.elapsed() >= Duration::from_secs(BENCH_SSE_HEARTBEAT_SECS) {
                        last_sse_emit = Instant::now();
                        sse.emit(
                            "benchlocal_event",
                            json!({
                                "event": "heartbeat",
                                "runId": run_id,
                                "state": "running",
                                "done": outcome.done,
                                "total": outcome.total,
                                "updatedAt": now_ms(),
                            }),
                        );
                    }
                }
                next_line = lines.next_line() => {
                    match next_line {
                        Ok(Some(line)) => {
                            let trimmed = line.trim();
                            if let Some(rest) = trimmed.strip_prefix("SM75_BENCH_EVENT ") {
                                if let Ok(ev) = serde_json::from_str::<Value>(rest) {
                                    watchdog.as_mut().reset(
                                        tokio::time::Instant::now()
                                            + Duration::from_secs(BENCH_ZERO_PROGRESS_WATCHDOG_SECS),
                                    );
                                    last_sse_emit = Instant::now();
                                    apply_bench_event_to_db_and_cache(
                                        run_id,
                                        &ev,
                                        &db,
                                        &records,
                                        &sse,
                                        &mut outcome,
                                    );
                                }
                            }
                        }
                        Ok(None) | Err(_) => break,
                    }
                }
            }
        }
    }

    let status = child
        .wait()
        .await
        .map_err(|e| format!("等待 BenchLocal 进程失败: {e}"))?;

    if cancel.is_cancelled() {
        return Err("测试已取消".to_string());
    }
    if outcome.run_done_emitted {
        return Ok(outcome);
    }
    if !status.success() {
        let mut err_text = stderr_tail.lock().trim().to_string();
        if !ctx.engine_api_key.is_empty() {
            err_text = err_text.replace(&ctx.engine_api_key, "[REDACTED]");
        }
        let detail = if err_text.is_empty() {
            format!("BenchLocal 执行进程退出 ({status})")
        } else {
            format!("BenchLocal 执行失败 ({status}): {err_text}")
        };
        return Err(detail);
    }
    Ok(outcome)
}

async fn terminate_bench_child(child: &mut Child) {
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

#[cfg(unix)]
fn format_broker_io_error(stage: &str, err: std::io::Error) -> AppError {
    use std::io::ErrorKind;
    match err.kind() {
        ErrorKind::ConnectionReset | ErrorKind::BrokenPipe | ErrorKind::UnexpectedEof => {
            AppError::ServiceUnavailable(format!(
                "宿主机 host-broker 拒绝或重置了连接（容器名或镜像升级后需重新绑定当前容器的 host-broker 实例；原始错误: {err}）"
            ))
        }
        _ => AppError::BadGateway(format!("{stage}: {err}")),
    }
}

#[cfg(unix)]
async fn broker_rpc(
    socket_path: &Path,
    frame: &Value,
    req_id: &str,
    timeout: Duration,
) -> AppResult<Value> {
    use tokio::net::UnixStream;

    let fut = async {
        let stream = UnixStream::connect(socket_path)
            .await
            .map_err(|e| AppError::ServiceUnavailable(format!("无法连接 host-broker: {e}")))?;
        let (read_half, mut write_half) = stream.into_split();
        let mut line = serde_json::to_string(frame)
            .map_err(|e| AppError::Internal(format!("序列化 broker 请求失败: {e}")))?;
        line.push('\n');
        write_half
            .write_all(line.as_bytes())
            .await
            .map_err(|e| format_broker_io_error("发送 broker 请求失败", e))?;
        write_half
            .flush()
            .await
            .map_err(|e| format_broker_io_error("刷新 broker 请求失败", e))?;

        let mut reader = BufReader::new(read_half);
        let mut resp_line = String::new();
        loop {
            resp_line.clear();
            let n = reader
                .read_line(&mut resp_line)
                .await
                .map_err(|e| format_broker_io_error("读取 broker 响应失败", e))?;
            if n == 0 {
                return Err(AppError::ServiceUnavailable(
                    "宿主机 host-broker 连接提前关闭（容器名或镜像升级后需重新绑定当前容器的 host-broker 实例）"
                        .to_string(),
                ));
            }
            let parsed: Value = serde_json::from_str(resp_line.trim())
                .map_err(|e| AppError::BadGateway(format!("broker 响应格式无效: {e}")))?;
            if parsed.get("type").and_then(Value::as_str) == Some("fatal") {
                let raw_err = parsed
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("宿主机 host-broker 拒绝连接");
                let lower = raw_err.to_ascii_lowercase();
                let msg = if lower.contains("does not match") || lower.contains("re-bind") {
                    format!("宿主机 host-broker 容器/镜像不匹配，请重新绑定当前容器实例（{raw_err}）")
                } else {
                    raw_err.to_string()
                };
                return Err(AppError::ServiceUnavailable(msg));
            }
            if parsed.get("type").and_then(Value::as_str) == Some("reply")
                && parsed.get("id").and_then(Value::as_str) == Some(req_id)
            {
                if let Some(err) = parsed.get("error").and_then(Value::as_str) {
                    return Err(AppError::ServiceUnavailable(err.to_string()));
                }
                return Ok(parsed.get("value").cloned().unwrap_or_else(|| json!({})));
            }
        }
    };

    tokio::time::timeout(timeout, fut)
        .await
        .map_err(|_| AppError::ServiceUnavailable("host-broker 请求超时".to_string()))?
}

#[cfg(not(unix))]
async fn broker_rpc(
    _socket_path: &Path,
    _frame: &Value,
    _req_id: &str,
    _timeout: Duration,
) -> AppResult<Value> {
    Err(AppError::ServiceUnavailable(
        "BenchLocal host-broker 仅支持 Linux Unix Socket".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt_schema::RtConfig;

    fn sample_report() -> Value {
        json!({
            "kind": BENCHLOCAL_REPORT_KIND,
            "schemaVersion": 2,
            "id": Uuid::new_v4().to_string(),
            "name": "=SUM(A1:A2)",
            "source": "native",
            "protocol": BENCHLOCAL_PROTOCOL,
            "fixtureId": Uuid::new_v4().to_string(),
            "model": {
                "id": "Qwen4-35B-A3B-NVFP4",
                "name": "Qwen4-35B-A3B-NVFP4",
                "profileName": "qwen4-long",
            },
            "options": {
                "presetName": "+malicious",
                "thinking": "on",
                "effort": "high",
                "generation": { "temperature": 1.0, "max_tokens": 4096 },
            },
            "selection": ["toolcall-15"],
            "created": 1735000000000i64,
            "completed": 1735000060000i64,
            "state": "completed",
            "done": 2,
            "total": 2,
            "events": [{ "message": "should be stripped in list_jobs and export" }],
            "suites": [
                {
                    "id": "toolcall-15",
                    "name": "ToolCall-15",
                    "label": "工具调用",
                    "version": "1.0.1",
                    "sourceDigest": "abc123",
                    "scorerVersion": "1.0.0",
                    "state": "completed",
                    "total": 2,
                    "score": 85.0,
                    "results": [
                        {
                            "scenarioId": "TC-01",
                            "status": "pass",
                            "score": 100.0,
                            "durationMs": 1234,
                            "rawLog": "huge raw transcript...",
                            "requests": [{ "status": 200 }],
                            "tokenUsage": { "prompt_tokens": 200, "completion_tokens": 50 }
                        },
                        {
                            "scenarioId": "TC-02",
                            "status": "partial",
                            "score": 70.0,
                            "durationMs": 2345,
                            "tokenUsage": { "prompt_tokens": 300, "completion_tokens": 80 }
                        }
                    ]
                }
            ]
        })
    }

    #[test]
    fn test_strip_v1_suffix_for_context_url() {
        assert_eq!(strip_v1_suffix("http://127.0.0.1:8000/v1"), "http://127.0.0.1:8000");
        assert_eq!(strip_v1_suffix("http://127.0.0.1:8000/v1/"), "http://127.0.0.1:8000");
        assert_eq!(strip_v1_suffix("http://127.0.0.1:8000/"), "http://127.0.0.1:8000");
        assert_eq!(strip_v1_suffix("http://127.0.0.1:8000"), "http://127.0.0.1:8000");
    }

    #[test]
    fn test_csv_formula_injection_neutralization_and_11_columns() {
        assert_eq!(csv_escape_cell("=SUM(A1)"), "\"'=SUM(A1)\"");
        assert_eq!(csv_escape_cell("+1+1"), "\"'+1+1\"");
        assert_eq!(csv_escape_cell("-cmd|calc"), "\"'-cmd|calc\"");
        assert_eq!(csv_escape_cell("@HYPERLINK"), "\"'@HYPERLINK\"");
        assert_eq!(csv_escape_cell("\t=1"), "\"'\t=1\"");
        assert_eq!(csv_escape_cell("\r=1"), "\"'\r=1\"");
        assert_eq!(csv_escape_cell("  =1"), "\"'  =1\"");
        assert_eq!(csv_escape_cell("plain \"quoted\""), "\"plain \"\"quoted\"\"\"");

        let rep = sample_report();
        let csv = report_to_csv(&rep);
        assert!(csv.starts_with('\u{FEFF}'));
        let lines: Vec<&str> = csv.trim_start_matches('\u{FEFF}').split("\r\n").collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0].split(',').count(), 11);
        assert!(lines[1].starts_with("\"'=SUM(A1:A2)\""));
        assert!(lines[1].contains("\"'+malicious\""));
    }

    #[test]
    fn test_portable_export_and_import_integrity_roundtrip() {
        let rep = sample_report();
        let summary_export = portable_report(&rep, false);
        assert!(summary_export.get("events").is_none());
        assert!(summary_export["suites"][0]["results"][0].get("rawLog").is_none());
        assert!(summary_export["suites"][0]["results"][0].get("requests").is_none());
        assert_eq!(summary_export["integrity"]["algorithm"], "sha256");

        let detailed_export = portable_report(&rep, true);
        assert!(detailed_export["suites"][0]["results"][0].get("rawLog").is_some());
        assert!(detailed_export["suites"][0]["results"][0].get("requests").is_some());

        // Valid integrity passes import validation.
        let empty_catalog = json!({ "packs": [] });
        assert!(validate_imported_report(&summary_export, &empty_catalog).is_ok());
        assert!(validate_imported_report(&detailed_export, &empty_catalog).is_ok());

        // Tampering with a score invalidates SHA-256 integrity.
        let mut tampered = summary_export.clone();
        tampered["suites"][0]["score"] = json!(99.0);
        assert!(validate_imported_report(&tampered, &empty_catalog).is_err());

        // Wrong report kind rejected.
        let mut bad_kind = summary_export.clone();
        bad_kind["kind"] = json!("sm75-benchlocal-report");
        assert!(validate_imported_report(&bad_kind, &empty_catalog).is_err());
    }

    #[test]
    fn test_lightweight_job_summary_omits_transcripts() {
        let rep = sample_report();
        let summary = summarize_job_record(&rep);
        assert_eq!(summary["state"], "completed");
        assert_eq!(summary["overallScore"], 85.0);
        assert_eq!(summary["packScores"]["toolcall-15"], 85.0);
        assert_eq!(summary["totalCases"], 2);
        assert_eq!(summary["passedCases"], 1);
        assert!(summary.get("events").is_none());
        assert!(summary["suites"][0].get("results").is_none());
        assert_eq!(summary["suites"][0]["done"], 2);
        assert_eq!(summary["suites"][0]["passed"], 1);
    }

    #[test]
    fn test_thinking_capabilities_detection() {
        let mut qwen4_rt = RtConfig::default();
        qwen4_rt.arch = "qwen4".to_string();
        qwen4_rt.served_model_name = "Qwen4-35B-A3B".to_string();
        let qwen4_prof = ProfileRecord {
            id: "qwen4-long".to_string(),
            name: "Qwen4 Long".to_string(),
            is_builtin: true,
            is_personal: false,
            owner_id: None,
            model_family: "qwen4_exp".to_string(),
            format: "nvfp4".to_string(),
            engine_runtime: "sm75-rt".to_string(),
            rt_config: qwen4_rt,
            updated_at: 0,
        };
        let cap4 = detect_thinking_capabilities(Some(&qwen4_prof), None);
        assert_eq!(cap4["toggle"], true);
        assert_eq!(cap4["budget"], false);
        assert_eq!(cap4["parser"], "qwen4");
        assert_eq!(cap4["defaultEffort"], "high");
        assert_eq!(cap4["maxEffort"], "xhigh");

        let mut muse_rt = RtConfig::default();
        muse_rt.arch = "muse_glimmer".to_string();
        let muse_prof = ProfileRecord {
            id: "muse-long".to_string(),
            name: "Muse Long".to_string(),
            is_builtin: true,
            is_personal: false,
            owner_id: None,
            model_family: "muse_glimmer".to_string(),
            format: "nvfp4".to_string(),
            engine_runtime: "sm75-rt".to_string(),
            rt_config: muse_rt,
            updated_at: 0,
        };
        let cap_muse = detect_thinking_capabilities(Some(&muse_prof), None);
        assert_eq!(cap_muse["toggle"], true);
        assert_eq!(cap_muse["parser"], "muse_glimmer");
        assert_eq!(cap_muse["defaultEffort"], "xhigh");
        assert_eq!(cap_muse["maxEffort"], "xhigh");

        let mut qwen38_rt = RtConfig::default();
        qwen38_rt.arch = "qwen38".to_string();
        qwen38_rt.served_model_name = "Qwen3.8-27B-NVFP4".to_string();
        let qwen38_prof = ProfileRecord {
            id: "qwen38-long".to_string(),
            name: "Qwen3.8 Long".to_string(),
            is_builtin: true,
            is_personal: false,
            owner_id: None,
            model_family: "qwen3_5".to_string(),
            format: "nvfp4".to_string(),
            engine_runtime: "sm75-rt".to_string(),
            rt_config: qwen38_rt,
            updated_at: 0,
        };
        let cap38 = detect_thinking_capabilities(Some(&qwen38_prof), None);
        assert_eq!(cap38["toggle"], true);
        assert_eq!(cap38["budget"], true);
        assert_eq!(cap38["parser"], "qwen3");
        assert_eq!(cap38["defaultEffort"], "high");
        assert_eq!(cap38["maxEffort"], "high");
    }

    #[test]
    fn test_benchlocal_client_import_size_limit_and_rename() {
        let tmp = std::env::temp_dir().join(format!("sm75-bl-test-{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let cfg = ConsoleConfig {
            root_dir: tmp.clone(),
            benchlocal_runtime_dir: tmp.join("runtime"),
            ..ConsoleConfig::default()
        };
        let db = Arc::new(Db::open(&tmp).unwrap());
        let sse = Arc::new(SseHub::new());
        let client = BenchLocalClient::new(&cfg, db, sse);

        // Enforce 24 MiB limit
        let huge = vec![b' '; MAX_IMPORT_REPORT_BYTES + 1];
        assert!(matches!(
            client.import_report_bytes(&huge),
            Err(AppError::PayloadTooLarge(_))
        ));

        // Import valid report -> rename_job -> list_jobs -> 3-tier export
        let rep = portable_report(&sample_report(), true);
        let bytes = serde_json::to_vec(&rep).unwrap();
        let imported = client.import_report_bytes(&bytes).unwrap();
        let new_id = imported["id"].as_str().unwrap().to_string();
        assert_eq!(imported["kind"], BENCHLOCAL_REPORT_KIND);
        assert_eq!(imported["state"], "completed");

        let renamed = client.rename_job(&new_id, "Benchmark Baseline v2").unwrap();
        assert_eq!(renamed["name"], "Benchmark Baseline v2");
        assert!(renamed.get("integrity").is_none());

        let jobs = client.list_jobs();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0]["label"], "Benchmark Baseline v2");
        assert_eq!(jobs[0]["overallScore"], 85.0);

        let csv_export = client
            .export_report_with_options(&new_id, "csv", false)
            .unwrap();
        assert!(csv_export["content"].as_str().unwrap().starts_with('\u{FEFF}'));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_normalize_bench_run_payload_options_compat() {
        // Nested sampling + top-level thinking/effort/thinkingBudget merged without clobbering existing options.
        let mut payload = json!({
            "packIds": ["toolcall-15"],
            "options": {
                "temperature": 0.2,
                "thinking": "off"
            },
            "thinking": "on",
            "effort": "high",
            "thinkingBudget": 4096,
            "sampling": {
                "temperature": 0.9,
                "top_p": 0.95,
                "max_tokens": 8192,
                "thinkingBudget": 1024
            }
        });
        normalize_bench_run_payload_options(&mut payload);
        let opts = payload["options"].as_object().unwrap();
        // Existing options keys are NEVER clobbered
        assert_eq!(opts["temperature"], 0.2);
        assert_eq!(opts["thinking"], "off");
        // Missing keys are merged from top-level and sampling
        assert_eq!(opts["effort"], "high");
        assert_eq!(opts["thinking_token_budget"], 4096);
        assert!(opts.get("thinkingBudget").is_none());
        assert_eq!(opts["top_p"], 0.95);
        assert_eq!(opts["max_tokens"], 8192);

        // Flat top-level payload with no prior `options` creates `options` seamlessly
        let mut flat = json!({
            "packIds": ["reasonmath-15"],
            "thinking": "on",
            "effort": "custom",
            "thinkingBudget": 2048,
            "sampling": { "temperature": 0.6, "top_k": 20 }
        });
        normalize_bench_run_payload_options(&mut flat);
        assert_eq!(flat["options"]["thinking"], "on");
        assert_eq!(flat["options"]["effort"], "custom");
        assert_eq!(flat["options"]["thinking_token_budget"], 2048);
        assert_eq!(flat["options"]["temperature"], 0.6);
        assert_eq!(flat["options"]["top_k"], 20);
    }

    #[tokio::test]
    async fn test_cancel_handle_pre_triggered_and_concurrent_no_lost_wakeup() {
        // Pre-triggered before `.cancelled().await` must return immediately without hanging.
        let pre = CancelHandle::new();
        pre.trigger();
        assert!(pre.is_cancelled());
        tokio::time::timeout(Duration::from_millis(100), pre.cancelled())
            .await
            .expect("pre-triggered cancel must resolve immediately");

        // Concurrent trigger from another task must wake active waiter promptly.
        let live = CancelHandle::new();
        let live_bg = Arc::clone(&live);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            live_bg.trigger();
        });
        tokio::time::timeout(Duration::from_secs(1), live.cancelled())
            .await
            .expect("concurrent cancel must wake waiter");
        assert!(live.is_cancelled());
    }

    #[tokio::test]
    async fn test_readiness_busy_mode_does_not_fail_or_contend_on_socket() {
        let tmp = std::env::temp_dir().join(format!("sm75-bl-ready-{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let sock_path = tmp.join("control.sock");
        // Create a dummy file representing an existing broker socket path (NOT listening, so any
        // real connect attempt would fail with ECONNREFUSED / ECONNRESET).
        fs::write(&sock_path, b"").unwrap();

        let cfg = ConsoleConfig {
            root_dir: tmp.clone(),
            bench_socket: sock_path.clone(),
            benchlocal_runtime_dir: tmp.join("runtime"),
            ..ConsoleConfig::default()
        };
        let db = Arc::new(Db::open(&tmp).unwrap());
        let sse = Arc::new(SseHub::new());
        let client = BenchLocalClient::new(&cfg, db, sse);

        // Simulate an active BenchLocal run holding the single host-broker connection.
        *client.active_job_id.write() = Some(Uuid::new_v4().to_string());
        assert!(client.is_busy());

        // 1. Busy-mode readiness with cold cache (never probed yet) does NOT dial the socket
        //    and does NOT falsely claim ready=true on an unverified/stale socket file.
        let busy_cold_cache = client.readiness().await;
        for role in EXECUTION_ROLES {
            assert_eq!(busy_cold_cache[role]["ready"], json!(false));
            assert_eq!(busy_cold_cache[role]["available"], json!(false));
            assert_eq!(busy_cold_cache[role]["mode"], json!("ondemand"));
            assert_eq!(busy_cold_cache[role]["busy"], json!(true));
            assert_eq!(
                busy_cold_cache[role]["reason"],
                json!("按需执行任务进行中，待当前评测完成后自动复检")
            );
        }

        // 2. Busy-mode readiness with a previously warmed cache (even past the 15s idle TTL)
        //    reuses cached ready=true with busy=true without opening a competing socket.
        *client.readiness_cache.write() = Some((
            Instant::now()
                .checked_sub(Duration::from_secs(60))
                .unwrap_or_else(Instant::now),
            build_readiness_states(true, "", false),
        ));
        let busy_with_cache = client.readiness().await;
        for role in EXECUTION_ROLES {
            assert_eq!(busy_with_cache[role]["ready"], json!(true));
            assert_eq!(busy_with_cache[role]["available"], json!(true));
            assert_eq!(busy_with_cache[role]["mode"], json!("ondemand"));
            assert_eq!(busy_with_cache[role]["busy"], json!(true));
            assert_eq!(busy_with_cache[role]["reason"], json!(""));
        }

        // 3. Removing the socket invalidates cache and reports not-ready even if busy.
        let _ = fs::remove_file(&sock_path);
        let missing = client.readiness().await;
        for role in EXECUTION_ROLES {
            assert_eq!(missing[role]["ready"], json!(false));
        }
        assert!(client.readiness_cache.read().is_none());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn test_beta10_effort_timeout_trace_sanitization_and_event_sqlite_persistence() {
        // 1. Effort-aware default timeouts & explicit clamping up to 3600s.
        assert_eq!(default_request_timeout_for_effort(Some("off"), Some("xhigh")), 300);
        assert_eq!(default_request_timeout_for_effort(Some("on"), Some("low")), 300);
        assert_eq!(default_request_timeout_for_effort(Some("on"), Some("medium")), 300);
        assert_eq!(default_request_timeout_for_effort(Some("on"), Some("high")), 600);
        assert_eq!(default_request_timeout_for_effort(Some("on"), Some("xhigh")), 900);

        let mut p_high = json!({ "packIds": ["toolcall-15"], "thinking": "on", "effort": "high" });
        normalize_bench_run_payload_options(&mut p_high);
        assert_eq!(p_high["options"]["request_timeout_seconds"], json!(600));

        let mut p_xhigh = json!({ "packIds": ["toolcall-15"], "thinking": "on", "effort": "xhigh" });
        normalize_bench_run_payload_options(&mut p_xhigh);
        assert_eq!(p_xhigh["options"]["request_timeout_seconds"], json!(900));

        let mut p_clamp = json!({
            "packIds": ["toolcall-15"],
            "options": { "requestTimeoutSeconds": 9999 }
        });
        normalize_bench_run_payload_options(&mut p_clamp);
        assert_eq!(p_clamp["options"]["request_timeout_seconds"], json!(3600));

        // 2. Event-driven SQLite persistence + ActiveJobGuard drop NEVER overwrites meta.json.
        let tmp = std::env::temp_dir().join(format!("sm75-bl-beta10-{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let cfg = ConsoleConfig {
            root_dir: tmp.clone(),
            benchlocal_runtime_dir: tmp.join("runtime"),
            ..ConsoleConfig::default()
        };
        let db = Arc::new(Db::open(&tmp).unwrap());
        let sse = Arc::new(SseHub::new());
        let client = BenchLocalClient::new(&cfg, Arc::clone(&db), Arc::clone(&sse));

        let run_id = Uuid::new_v4().to_string();
        let fixture_id = Uuid::new_v4().to_string();
        let sentinel_meta = json!({ "sentinel": "must_never_be_overwritten", "id": run_id });
        persist_record_to_disk(&client.jobs_dir, &run_id, &sentinel_meta).unwrap();
        db.upsert_benchlocal_run(&BenchLocalRunRecord {
            id: run_id.clone(),
            name: "Beta10 Event Test".to_string(),
            state: "running".to_string(),
            source: "native".to_string(),
            protocol: BENCHLOCAL_PROTOCOL.to_string(),
            fixture_id,
            replay_of: None,
            model_json: json!({ "id": "Qwen4" }),
            snapshot_json: json!({}),
            options_json: json!({}),
            selection_json: json!(["toolcall-15"]),
            scenario_selection_json: json!({}),
            done: 0,
            total: 2,
            overall_score: None,
            error: None,
            created_at: now_ms(),
            updated_at: now_ms(),
            completed_at: None,
        })
        .unwrap();

        let mut outcome = BenchSubprocessOutcome {
            terminal_state: "running".to_string(),
            overall_score: None,
            done: 0,
            total: 2,
            error: None,
            run_done_emitted: false,
        };
        apply_bench_event_to_db_and_cache(
            &run_id,
            &json!({
                "type": "case_done",
                "runId": run_id,
                "suiteId": "toolcall-15",
                "scenarioId": "TC-01",
                "status": "pass",
                "score": 100.0,
                "durationMs": 500,
                "ttftMs": 120,
                "promptTokens": 100,
                "completionTokens": 50,
                "attempts": 1,
                "done": 1,
                "total": 2,
            }),
            &db,
            &client.records,
            &sse,
            &mut outcome,
        );
        assert_eq!(db.get_benchlocal_cases(&run_id, Some("toolcall-15")).unwrap().len(), 1);

        // Seed a running suite to verify ActiveJobGuard transitions incomplete suites cleanly.
        db.upsert_benchlocal_suite(&BenchLocalSuiteRecord {
            run_id: run_id.clone(),
            pack_id: "toolcall-15".to_string(),
            state: "running".to_string(),
            score: None,
            done: 1,
            total: 2,
            summary_json: json!({}),
            protocol_fingerprint: String::new(),
            updated_at: now_ms(),
        })
        .unwrap();

        // Simulate abrupt drop of ActiveJobGuard -> marks SQLite interrupted, transitions incomplete
        // suites out of "running", signals done_tx, preserves case & meta.json!
        let (done_tx, done_rx) = watch::channel(false);
        {
            let _guard = ActiveJobGuard {
                run_id: run_id.clone(),
                db: Arc::clone(&db),
                records: Arc::clone(&client.records),
                active_job_id: Arc::clone(&client.active_job_id),
                active_cancel: Arc::clone(&client.active_cancel),
                active_done: Arc::clone(&client.active_done),
                done_tx,
                sse: Arc::clone(&sse),
                cancel: CancelHandle::new(),
            };
        }
        assert!(*done_rx.borrow());
        let after_drop = db.get_benchlocal_run(&run_id).unwrap().unwrap();
        assert_eq!(after_drop.state, "interrupted");
        assert_eq!(after_drop.done, 1);
        assert_eq!(db.get_benchlocal_suites(&run_id).unwrap()[0].state, "interrupted");
        assert_eq!(db.get_benchlocal_cases(&run_id, None).unwrap().len(), 1);
        let disk_after: Value = serde_json::from_str(
            &fs::read_to_string(client.jobs_dir.join(&run_id).join("meta.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(disk_after["sentinel"], "must_never_be_overwritten");

        // 3. Lazy case trace read + strict path traversal guard.
        let trace_dir = client
            .jobs_dir
            .join(&run_id)
            .join("traces")
            .join("toolcall-15");
        fs::create_dir_all(&trace_dir).unwrap();
        fs::write(
            trace_dir.join("TC-01.json"),
            serde_json::to_vec(&json!({ "scenarioId": "TC-01", "rawLog": "full trace" })).unwrap(),
        )
        .unwrap();
        let trace = client
            .get_case_trace(&run_id, "toolcall-15", "TC-01")
            .await
            .unwrap();
        assert_eq!(trace["rawLog"], "full trace");
        assert_eq!(trace["traceAvailable"], true);

        assert!(client
            .get_case_trace(&run_id, "../etc", "TC-01")
            .await
            .is_err());
        assert!(client
            .get_case_trace(&run_id, "toolcall-15", "../../passwd")
            .await
            .is_err());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_broker_rpc_handles_fatal_frame_and_eof_diagnostics() {
        use tokio::io::AsyncReadExt;
        use tokio::net::UnixListener;

        let tmp = std::env::temp_dir().join(format!("sm75-broker-rpc-{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let sock = tmp.join("broker.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        // 1. Server returns a structured `fatal` frame (e.g. container/image mismatch)
        let srv = tokio::spawn(async move {
            let (mut conn, _) = listener.accept().await.unwrap();
            let payload = serde_json::json!({
                "type": "fatal",
                "error": "controller container or image does not match (host launcher expects demo; re-bind host-broker after container/image upgrade)"
            });
            let mut raw = serde_json::to_vec(&payload).unwrap();
            raw.push(b'\n');
            conn.write_all(&raw).await.unwrap();
            let _ = conn.shutdown().await;
            let mut drain = [0u8; 256];
            let _ = conn.read(&mut drain).await;
            drop(conn);

            // 2. Second connection: abrupt EOF without response
            let (conn2, _) = listener.accept().await.unwrap();
            drop(conn2);
        });

        let err1 = broker_rpc(
            &sock,
            &json!({ "type": "hello", "id": "p1" }),
            "p1",
            Duration::from_secs(2),
        )
        .await
        .expect_err("fatal frame must fail");
        let msg1 = err1.to_string();
        assert!(
            msg1.contains("容器/镜像不匹配") && msg1.contains("does not match"),
            "unexpected fatal error message: {msg1}"
        );

        let err2 = broker_rpc(
            &sock,
            &json!({ "type": "hello", "id": "p2" }),
            "p2",
            Duration::from_secs(2),
        )
        .await
        .expect_err("abrupt EOF must fail");
        let msg2 = err2.to_string();
        assert!(
            msg2.contains("重新绑定"),
            "unexpected EOF/reset error message: {msg2}"
        );

        srv.await.unwrap();
        let _ = fs::remove_dir_all(&tmp);
    }
}
