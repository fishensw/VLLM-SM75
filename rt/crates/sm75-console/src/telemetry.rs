use crate::config::{atomic_write_private, now_ms, validate_profile_id};
use parking_lot::RwLock;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

const HISTORY_WINDOW_MS: i64 = 900_000; // 15 minutes
const MAX_HISTORY_POINTS: usize = 450; // 15m at 2s tick
const BUCKET_ANCHOR_MS: i64 = 15_000; // 15s bucket anchors
const PERSIST_INTERVAL_MS: i64 = 30_000; // 30s atomic disk persistence
const MAX_PERSIST_BYTES: usize = 2_000_000; // 2 MB cap per profile JSON
const RECENT_HOLD_MS: i64 = 60_000; // Scheme A 60s hold
const COUNTER_RESET_NOTICE_TTL_MS: i64 = 60_000;
const FRESH_MAX_AGE_MS: i64 = 15_000;
const CONTIGUOUS_MAX_GAP_MS: i64 = 15_000;
const MIN_RATE_SAMPLE_DT_SECS: f64 = 0.25; // Ignore sub-250ms scrape jitter bursts
const MIN_PHASE_RATE_DURATION_SECS: f64 = 0.05; // Ignore sub-50ms completed-phase bursts

/// Canonical 7 latency histograms emitted by `sm75-rt` (Contract C-602).
pub const LATENCY_HISTOGRAM_NAMES: &[&str] = &[
    "time_to_first_token_seconds",
    "inter_token_latency_seconds",
    "request_time_per_output_token_seconds",
    "e2e_request_latency_seconds",
    "request_queue_time_seconds",
    "request_prefill_time_seconds",
    "request_decode_time_seconds",
];

/// Canonical 2 token-length histograms emitted by `sm75-rt` (Contract C-602).
pub const LENGTH_HISTOGRAM_NAMES: &[&str] = &[
    "request_prompt_tokens",
    "request_generation_tokens",
];

const SSD_KV_METRIC_NAMES: &[&str] = &[
    "sm75_ssd_kv_used_bytes",
    "sm75_ssd_kv_quota_bytes",
    "sm75_ssd_kv_restore_bytes_total",
    "sm75_ssd_kv_restore_mib_per_s",
    "sm75_ssd_kv_hit_tokens_total",
    "sm75_ssd_kv_skipped_quota_total",
    "sm75_ssd_kv_d2_defer_timeouts_total",
];

const SSD_CACHE_ALIAS_NAMES: &[&str] = &[
    "sm75_ssd_cache_used_bytes",
    "sm75_ssd_cache_quota_bytes",
    "sm75_ssd_cache_restore_bytes_total",
    "sm75_ssd_cache_restore_mib_per_s",
    "sm75_ssd_cache_hit_tokens_total",
    "sm75_ssd_cache_skipped_quota_total",
    "sm75_ssd_cache_d2_defer_timeouts_total",
];

mod prom_f64_serde {
    use super::*;

    pub fn serialize<S>(v: &f64, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        if v.is_finite() {
            serializer.serialize_f64(*v)
        } else if v.is_nan() {
            serializer.serialize_str("NaN")
        } else if v.is_sign_positive() {
            serializer.serialize_str("+Inf")
        } else {
            serializer.serialize_str("-Inf")
        }
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<f64, D::Error>
    where
        D: Deserializer<'de>,
    {
        let val = Value::deserialize(deserializer)?;
        match val {
            Value::Number(n) => n
                .as_f64()
                .ok_or_else(|| serde::de::Error::custom("invalid float number")),
            Value::String(s) => parse_prom_float(&s)
                .ok_or_else(|| serde::de::Error::custom(format!("invalid prom float: {s}"))),
            Value::Null => Ok(f64::NAN),
            other => Err(serde::de::Error::custom(format!(
                "unexpected prom float token: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromSample {
    pub labels: BTreeMap<String, String>,
    #[serde(with = "prom_f64_serde")]
    pub value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MetricsPoint {
    pub t: i64,
    pub fresh: bool,
    pub gap: bool,
    pub prefill: Option<f64>,
    pub decode: Option<f64>,
    pub kv: Option<f64>,
    pub running: Option<f64>,
    pub waiting: Option<f64>,
    pub cache_hit: Option<f64>,
    pub prompt_tokens_total: Option<f64>,
    pub generation_tokens_total: Option<f64>,
    pub l2_state: Option<Value>,
    pub pack_cache: Option<Value>,
    pub spec_accounting: Option<Value>,
    pub ssd_kv: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredRow {
    t: i64,
    gap: bool,
    prefill: Option<f64>,
    decode: Option<f64>,
    kv: Option<f64>,
    running: Option<f64>,
    waiting: Option<f64>,
    cache_hit: Option<f64>,
    #[serde(default)]
    ttft_p50_ms: Option<f64>,
    #[serde(default)]
    itl_p50_ms: Option<f64>,
    #[serde(default)]
    tpot_p50_ms: Option<f64>,
    m: HashMap<String, Vec<PromSample>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HistogramBucket {
    pub le: String,
    pub lower: f64,
    pub upper: Option<f64>,
    pub count: f64,
    pub cumulative: f64,
    pub pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HistogramSnapshot {
    pub name: String,
    pub unit: String,
    pub count: f64,
    pub sum: Option<f64>,
    pub mean: Option<f64>,
    pub p50: Option<f64>,
    pub p90: Option<f64>,
    pub p99: Option<f64>,
    pub p50_overflow: bool,
    pub p90_overflow: bool,
    pub p99_overflow: bool,
    pub buckets: Vec<HistogramBucket>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpecPositionBar {
    pub position: usize,
    pub count: f64,
    pub rate_pct: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpecDecodeSnapshot {
    pub available: bool,
    pub drafts: Option<f64>,
    pub draft_tokens: Option<f64>,
    pub accepted_tokens: Option<f64>,
    pub accept_rate_pct: Option<f64>,
    pub mean_accept_length: Option<f64>,
    pub positions: Vec<SpecPositionBar>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SwaRingSnapshot {
    pub capacity: Option<f64>,
    pub used: Option<f64>,
    pub swa_bytes_per_rank: Option<f64>,
    pub global_bytes_per_rank: Option<f64>,
    pub rollbacks: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KvCapacitySnapshot {
    pub usage_pct: Option<f64>,
    pub used_blocks: Option<f64>,
    pub total_blocks: Option<f64>,
    pub block_size: Option<f64>,
    pub total_tokens: Option<f64>,
    pub cache_dtype: Option<String>,
    pub prefix_caching: Option<bool>,
    pub kv_offloading_size_label: Option<String>,
    pub device_cached_tokens: Option<f64>,
    pub host_cached_tokens: Option<f64>,
    pub prefix_queries: Option<f64>,
    pub prefix_hits: Option<f64>,
    pub ext_prefix_queries: Option<f64>,
    pub ext_prefix_hits: Option<f64>,
    pub pool3_saves: f64,
    pub pool3_restores: f64,
    pub pool3_evictions: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swa_ring: Option<SwaRingSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DpSharingSnapshot {
    pub dp_count: u64,
    pub healthy_islands: u64,
    pub routed_requests: f64,
    pub prefix_affinity_hits: f64,
    pub overload_redirects: f64,
    pub unhealthy_failovers: f64,
    pub affinity_hit_pct: Option<f64>,
    pub shared_l2_cross_island_tokens: f64,
    pub peer_p2p_tokens: f64,
    pub peer_p2p_bytes_tx: f64,
    pub peer_p2p_bytes_rx: f64,
    pub peer_p2p_throttled: f64,
    pub peer_p2p_active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CpuOffloadSnapshot {
    pub enabled: bool,
    pub cpu_bytes: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_bytes: Option<f64>,
    pub cpu_tokens: Option<f64>,
    pub cpu_chunks: Option<f64>,
    pub gpu_tokens: Option<f64>,
    pub gpu_usage_pct: Option<f64>,
    pub cpu_usage_pct: Option<f64>,
    pub cpu_write_usage_pct: Option<f64>,
    pub cpu_read_usage_pct: Option<f64>,
    pub load_bytes: Option<f64>,
    pub store_bytes: Option<f64>,
    pub load_time_s: Option<f64>,
    pub store_time_s: Option<f64>,
    pub load_bps: Option<f64>,
    pub store_bps: Option<f64>,
    pub device_hits: Option<f64>,
    pub host_hits: Option<f64>,
    pub alloc_failures: Option<f64>,
    pub evictions: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l1_hot_mirrored_evictions: Option<f64>,
    pub spill_ratio: Option<f64>,
    pub inverted_capacity: bool,
    pub diag_tone: String,
    pub diag_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MonitorKpis {
    pub prefill_tps: Option<f64>,
    pub prefill_mode: String,
    pub prefill_at: Option<i64>,
    pub prefill_avg: Option<f64>,
    pub prefill_peak: Option<f64>,
    pub decode_tps: Option<f64>,
    pub decode_mode: String,
    pub decode_at: Option<i64>,
    pub decode_avg: Option<f64>,
    pub decode_peak: Option<f64>,
    pub single_decode_tps: Option<f64>,
    pub running: f64,
    pub waiting: f64,
    pub completed_requests: Option<f64>,
    pub preemptions: Option<f64>,
    pub kv_usage_pct: Option<f64>,
    pub prefix_hit_pct: Option<f64>,
    pub cached_prompt_tokens: Option<f64>,
    pub prompt_mean_tokens: Option<f64>,
    pub gen_mean_tokens: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CumulativeTotals {
    pub prompt_tokens: Option<f64>,
    pub generation_tokens: Option<f64>,
    pub total_tokens: Option<f64>,
    pub cached_prompt_tokens: Option<f64>,
    #[serde(default)]
    pub prefix_hit_pct: Option<f64>,
    #[serde(default)]
    pub device_cached_tokens: Option<f64>,
    #[serde(default)]
    pub host_cached_tokens: Option<f64>,
    pub request_success: Option<f64>,
    pub request_success_stop: Option<f64>,
    pub request_success_length: Option<f64>,
    pub request_success_abort: Option<f64>,
    pub preemptions: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MonitorSeriesPoint {
    pub ts: i64,
    pub prefill_tps: Option<f64>,
    pub decode_tps: Option<f64>,
    pub kv_pct: Option<f64>,
    pub prefix_hit_pct: Option<f64>,
    pub running: Option<f64>,
    pub waiting: Option<f64>,
    pub spec_accept_pct: Option<f64>,
    pub spec_accept_len: Option<f64>,
    #[serde(default)]
    pub ttft_p50_ms: Option<f64>,
    #[serde(default)]
    pub itl_p50_ms: Option<f64>,
    #[serde(default)]
    pub tpot_p50_ms: Option<f64>,
    pub gap: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PrefillStageItem {
    pub stage: String,
    pub label: String,
    pub window_secs: f64,
    pub window_pct: f64,
    pub last_step_ms: f64,
    pub last_step_pct: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct PrefillFastPathStatus {
    pub hc_fp16_fused: bool,
    pub qsa_rev32k: bool,
    pub split_index_qk: bool,
    pub moe_gdn_strided: bool,
    pub async_ag_i32: bool,
    pub fp8_half_ring: bool,
    pub sp4_l0_ple: bool,
    #[serde(default)]
    pub hc_int8_imma: bool,
    #[serde(default)]
    pub prefill_ar_i8: bool,
    #[serde(default)]
    pub qsa_indexer_i8: bool,
    #[serde(default)]
    pub moe_fp16_prescaled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PrefillStageTelemetry {
    pub last_step_tokens: u64,
    pub last_step_max_vis: u64,
    pub last_step_total_ms: f64,
    pub last_step_tok_per_s: f64,
    pub window_total_secs: f64,
    pub fast_paths: PrefillFastPathStatus,
    pub stages: Vec<PrefillStageItem>,
}

const PREFILL_STAGE_LABELS: &[(&str, &str)] = &[
    ("embed_ple", "词嵌入与 PLE"),
    ("hc", "超连接 HC"),
    ("gdn", "线性注意力 GDN"),
    ("qsa_indexer", "QSA 稀疏索引"),
    ("qsa_attn", "QSA 稀疏注意力"),
    ("full_or_swa_attn", "全量/滑窗注意力"),
    ("moe_or_mlp", "MoE / MLP"),
    ("comm_ar", "跨卡通信"),
    ("lm_head", "输出层 LM Head"),
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MonitorSnapshot {
    pub available: bool,
    pub fresh: bool,
    pub profile_id: Option<String>,
    pub model_name: Option<String>,
    pub sampled_at: Option<i64>,
    pub server_now_ms: i64,
    pub window_secs: Option<u64>,
    pub window_label: String,
    pub coverage_secs: f64,
    pub point_count: usize,
    pub counter_reset_at: Option<i64>,
    pub engine_sleep_state: String,
    pub pstate_mode: String,
    pub kpis: MonitorKpis,
    pub totals: CumulativeTotals,
    pub series: Vec<MonitorSeriesPoint>,
    pub kv_capacity: KvCapacitySnapshot,
    pub cpu_offload: CpuOffloadSnapshot,
    pub l2_state: Option<Value>,
    pub pack_cache: Option<Value>,
    pub spec_accounting: Option<Value>,
    pub ssd_kv: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dp_sharing: Option<DpSharingSnapshot>,
    pub spec_decode: SpecDecodeSnapshot,
    pub latency_histograms: BTreeMap<String, HistogramSnapshot>,
    pub length_histograms: BTreeMap<String, HistogramSnapshot>,
    pub runtime_info: BTreeMap<String, String>,
    pub runtime_config_info: BTreeMap<String, String>,
    pub startup_stages_secs: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_stages: Option<PrefillStageTelemetry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveSummary {
    pub fresh: bool,
    pub profile_id: Option<String>,
    pub model_name: Option<String>,
    pub sampled_at: Option<i64>,
    pub server_now_ms: i64,
    pub prefill: Option<f64>,
    pub decode: Option<f64>,
    pub prefill_mode: String,
    pub decode_mode: String,
    pub prefill_at: Option<i64>,
    pub decode_at: Option<i64>,
    pub window_prefill: Option<f64>,
    pub window_decode: Option<f64>,
    pub kv: Option<f64>,
    pub cache_hit: Option<f64>,
    pub cache_device: Option<f64>,
    pub cache_host: Option<f64>,
    pub running: Option<f64>,
    pub waiting: Option<f64>,
    pub gap: bool,
    pub rate_version: u32,
    pub prompt_tokens_total: Option<f64>,
    pub generation_tokens_total: Option<f64>,
    pub request_success_total: Option<f64>,
    pub spec_accept_pct: Option<f64>,
    pub l2_state: Option<Value>,
    pub pack_cache: Option<Value>,
    pub spec_accounting: Option<Value>,
    pub ssd_kv: Option<Value>,
}

struct ProfileSeries {
    points: VecDeque<MetricsPoint>,
    rows: Vec<StoredRow>,
    last_prompt_total: Option<f64>,
    last_gen_total: Option<f64>,
    last_ts_ms: Option<i64>,
    last_saved_ms: i64,
    counter_reset_at: Option<i64>,
    missed: bool,
}

impl Default for ProfileSeries {
    fn default() -> Self {
        Self {
            points: VecDeque::with_capacity(480),
            rows: Vec::with_capacity(480),
            last_prompt_total: None,
            last_gen_total: None,
            last_ts_ms: None,
            last_saved_ms: 0,
            counter_reset_at: None,
            missed: false,
        }
    }
}

pub struct TelemetryStore {
    series: RwLock<HashMap<String, ProfileSeries>>,
    latest_tick: RwLock<Option<Value>>,
    last_profile_id: RwLock<Option<String>>,
    data_dir: RwLock<Option<PathBuf>>,
}

impl Default for TelemetryStore {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetryStore {
    pub fn new() -> Self {
        Self {
            series: RwLock::new(HashMap::new()),
            latest_tick: RwLock::new(None),
            last_profile_id: RwLock::new(None),
            data_dir: RwLock::new(None),
        }
    }

    /// Create a telemetry store backed by `<data_dir>/telemetry/<profile_id>.json`
    /// and immediately reload any recent persisted series from disk.
    pub fn with_data_dir(data_dir: impl Into<PathBuf>) -> Self {
        let store = Self::new();
        store.set_data_dir(data_dir.into());
        store
    }

    /// Configure persistence directory (`<data_dir>/telemetry/`) and reload any persisted profiles.
    pub fn set_data_dir(&self, data_dir: PathBuf) {
        let telemetry_dir = data_dir.join("telemetry");
        let _ = fs::create_dir_all(&telemetry_dir);
        *self.data_dir.write() = Some(telemetry_dir.clone());
        self.reload_from_dir(&telemetry_dir);
    }

    fn reload_from_dir(&self, telemetry_dir: &Path) {
        let Ok(entries) = fs::read_dir(telemetry_dir) else {
            return;
        };
        let cutoff = now_ms() - HISTORY_WINDOW_MS;
        let mut loaded_any: Option<(String, i64)> = None;
        let mut map = self.series.write();
        for ent in entries.flatten() {
            let path = ent.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if validate_profile_id(stem).is_err() {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&path) else {
                continue;
            };
            let Ok(mut rows) = serde_json::from_str::<Vec<StoredRow>>(&raw) else {
                continue;
            };
            rows.retain(|r| r.t >= cutoff);
            if rows.is_empty() {
                continue;
            }
            rows.sort_by_key(|r| r.t);
            let last_t = rows.last().map(|r| r.t).unwrap_or_else(now_ms);
            prune_stored_rows(&mut rows, last_t);

            let entry = map.entry(stem.to_string()).or_default();
            if !entry.rows.is_empty() {
                continue;
            }
            for r in &rows {
                entry.points.push_back(stored_row_to_point(r));
            }
            if let Some(last) = rows.last() {
                entry.last_prompt_total = sum_vllm(&last.m, "prompt_tokens_total");
                entry.last_gen_total = sum_vllm(&last.m, "generation_tokens_total");
                entry.last_ts_ms = Some(last.t);
                entry.last_saved_ms = last.t;
                if loaded_any.as_ref().map(|(_, t)| last.t > *t).unwrap_or(true) {
                    loaded_any = Some((stem.to_string(), last.t));
                }
            }
            entry.rows = rows;
        }
        drop(map);
        if let Some((pid, _)) = loaded_any {
            let mut lp = self.last_profile_id.write();
            if lp.is_none() {
                *lp = Some(pid);
            }
        }
    }

    fn ensure_loaded(&self, profile_id: &str) {
        if self.series.read().contains_key(profile_id) {
            return;
        }
        if validate_profile_id(profile_id).is_err() {
            return;
        }
        let dir = match self.data_dir.read().clone() {
            Some(d) => d,
            None => return,
        };
        let path = dir.join(format!("{profile_id}.json"));
        let Ok(raw) = fs::read_to_string(&path) else {
            return;
        };
        let Ok(mut rows) = serde_json::from_str::<Vec<StoredRow>>(&raw) else {
            return;
        };
        let cutoff = now_ms() - HISTORY_WINDOW_MS;
        rows.retain(|r| r.t >= cutoff);
        if rows.is_empty() {
            return;
        }
        rows.sort_by_key(|r| r.t);
        let last_t = rows.last().map(|r| r.t).unwrap_or_else(now_ms);
        prune_stored_rows(&mut rows, last_t);

        let mut map = self.series.write();
        let entry = map.entry(profile_id.to_string()).or_default();
        if entry.rows.is_empty() {
            for r in &rows {
                entry.points.push_back(stored_row_to_point(r));
            }
            if let Some(last) = rows.last() {
                entry.last_prompt_total = sum_vllm(&last.m, "prompt_tokens_total");
                entry.last_gen_total = sum_vllm(&last.m, "generation_tokens_total");
                entry.last_ts_ms = Some(last.t);
                entry.last_saved_ms = last.t;
            }
            entry.rows = rows;
        }
    }

    pub fn latest_tick(&self) -> Option<Value> {
        self.latest_tick.read().clone()
    }

    pub fn history(&self, profile_id: &str) -> Vec<MetricsPoint> {
        self.ensure_loaded(profile_id);
        let map = self.series.read();
        let cutoff = now_ms() - HISTORY_WINDOW_MS;
        map.get(profile_id)
            .map(|s| {
                s.points
                    .iter()
                    .filter(|p| p.t >= cutoff)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn mark_miss(&self, profile_id: &str) {
        let mut map = self.series.write();
        map.entry(profile_id.to_string()).or_default().missed = true;
    }

    /// Force atomic disk flush for a specific profile (no-op if no `data_dir` configured).
    pub fn flush_profile(&self, profile_id: &str) {
        if validate_profile_id(profile_id).is_err() {
            return;
        }
        let Some(dir) = self.data_dir.read().clone() else {
            return;
        };
        let snapshot_rows = {
            let mut map = self.series.write();
            let Some(entry) = map.get_mut(profile_id) else {
                return;
            };
            entry.last_saved_ms = now_ms();
            entry.rows.clone()
        };
        write_persisted_rows(&dir, profile_id, snapshot_rows);
    }

    /// Force atomic disk flush for all active profiles.
    pub fn flush_all(&self) {
        let ids: Vec<String> = self.series.read().keys().cloned().collect();
        for id in ids {
            self.flush_profile(&id);
        }
    }

    pub fn observe(&self, profile_id: &str, prom_text: &str, ts_ms: i64) -> Option<Value> {
        self.ensure_loaded(profile_id);
        let parsed = parse_prometheus(prom_text);
        let running = sum_vllm(&parsed, "num_requests_running")?;
        let waiting = sum_vllm(&parsed, "num_requests_waiting").unwrap_or(0.0);

        let kv_pct = kv_usage_ratio(&parsed).map(|v| (v * 100.0).clamp(0.0, 100.0));
        let prompt_total = sum_vllm(&parsed, "prompt_tokens_total");
        let gen_total = sum_vllm(&parsed, "generation_tokens_total");
        let req_success_total = sum_vllm(&parsed, "request_success_total");

        let cache_hit = prompt_reuse(&parsed).map(|r| r.percent);

        let gauge_prefill_live = gauge_rate_with_mode(&parsed, "sm75_prefill_tok_per_s")
            .filter(|(v, mode)| *v > 0.0 && mode == "live")
            .map(|(v, _)| v);
        let gauge_decode_live = gauge_rate_with_mode(&parsed, "sm75_decode_tok_per_s")
            .filter(|(v, mode)| *v > 0.0 && mode == "live")
            .map(|(v, _)| v);

        let l2_state = summarize_l2_state(&parsed);
        let pack_cache = summarize_pack_cache(&parsed);
        let spec_accounting = summarize_spec_accounting(&parsed);
        let ssd_kv = summarize_ssd_kv(&parsed);

        let compacted = compact_metrics(&parsed);

        let mut rows_to_persist: Option<Vec<StoredRow>> = None;
        let data_dir = self.data_dir.read().clone();

        let (gap, prefill, decode, scheme_a) = {
            let mut map = self.series.write();
            let entry = map.entry(profile_id.to_string()).or_default();
            let gap = entry.missed;
            entry.missed = false;

            let reset = entry
                .rows
                .last()
                .map(|prev| detect_counter_reset(&compacted, &prev.m))
                .unwrap_or(false)
                || match (
                    entry.last_prompt_total,
                    prompt_total,
                    entry.last_gen_total,
                    gen_total,
                ) {
                    (Some(lp), Some(cp), _, _) if cp < lp => true,
                    (_, _, Some(lg), Some(cg)) if cg < lg => true,
                    _ => false,
                };
            if reset {
                entry.points.clear();
                entry.rows.clear();
                entry.last_prompt_total = None;
                entry.last_gen_total = None;
                entry.last_ts_ms = None;
                entry.counter_reset_at = Some(ts_ms);
            } else if let Some(reset_ts) = entry.counter_reset_at {
                if ts_ms.saturating_sub(reset_ts) > COUNTER_RESET_NOTICE_TTL_MS {
                    entry.counter_reset_at = None;
                }
            }

            let dt_secs = entry
                .last_ts_ms
                .map(|prev| ((ts_ms - prev) as f64) / 1000.0)
                .filter(|&dt| dt >= MIN_RATE_SAMPLE_DT_SECS);

            let (delta_prefill, delta_decode) = if !gap {
                if let (Some(prev_row), Some(dt)) = (entry.rows.last(), dt_secs) {
                    let (p, d) = sample_rates(&compacted, &prev_row.m, dt);
                    (p, d)
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };

            let (ttft_p50_ms, itl_p50_ms, tpot_p50_ms) = if !gap && !reset {
                if let Some(prev_row) = entry.rows.last() {
                    let dt_ms = ts_ms.saturating_sub(prev_row.t);
                    if dt_ms > 0 && dt_ms <= CONTIGUOUS_MAX_GAP_MS {
                        let ttft = tick_histogram_p50_ms(
                            &compacted,
                            &prev_row.m,
                            "time_to_first_token_seconds",
                        );
                        let itl = tick_histogram_p50_ms(
                            &compacted,
                            &prev_row.m,
                            "inter_token_latency_seconds",
                        );
                        let tpot = tick_histogram_p50_ms(
                            &compacted,
                            &prev_row.m,
                            "request_time_per_output_token_seconds",
                        )
                        .or_else(|| {
                            tick_histogram_p50_ms(
                                &compacted,
                                &prev_row.m,
                                "time_per_output_token_seconds",
                            )
                        });
                        (ttft, itl, tpot)
                    } else {
                        (None, None, None)
                    }
                } else {
                    (None, None, None)
                }
            } else {
                (None, None, None)
            };

            let prefill = delta_prefill.or(gauge_prefill_live);
            let decode = delta_decode.or(gauge_decode_live);

            entry.last_prompt_total = prompt_total;
            entry.last_gen_total = gen_total;
            entry.last_ts_ms = Some(ts_ms);

            let row = StoredRow {
                t: ts_ms,
                gap,
                prefill,
                decode,
                kv: kv_pct,
                running: Some(running),
                waiting: Some(waiting),
                cache_hit,
                ttft_p50_ms,
                itl_p50_ms,
                tpot_p50_ms,
                m: compacted,
            };
            entry.rows.push(row);
            prune_stored_rows(&mut entry.rows, ts_ms);

            let point = MetricsPoint {
                t: ts_ms,
                fresh: true,
                gap,
                prefill,
                decode,
                kv: kv_pct,
                running: Some(running),
                waiting: Some(waiting),
                cache_hit,
                prompt_tokens_total: prompt_total,
                generation_tokens_total: gen_total,
                l2_state: l2_state.clone(),
                pack_cache: pack_cache.clone(),
                spec_accounting: spec_accounting.clone(),
                ssd_kv: ssd_kv.clone(),
            };
            entry.points.push_back(point);
            let cutoff = ts_ms - HISTORY_WINDOW_MS;
            while let Some(front) = entry.points.front() {
                if front.t < cutoff || entry.points.len() > MAX_HISTORY_POINTS {
                    entry.points.pop_front();
                } else {
                    break;
                }
            }

            let scheme_a = compute_scheme_a(&entry.rows, ts_ms, false);

            if data_dir.is_some()
                && validate_profile_id(profile_id).is_ok()
                && ts_ms - entry.last_saved_ms >= PERSIST_INTERVAL_MS
            {
                entry.last_saved_ms = ts_ms;
                rows_to_persist = Some(entry.rows.clone());
            }

            (gap, prefill, decode, scheme_a)
        };

        *self.last_profile_id.write() = Some(profile_id.to_string());

        if let (Some(dir), Some(rows)) = (data_dir, rows_to_persist) {
            write_persisted_rows(&dir, profile_id, rows);
        }

        let spec_stat = compute_spec_stats(&parsed);
        let dp_sharing = summarize_dp_sharing(&parsed, &parsed);

        let tick = json!({
            "profileId": profile_id,
            "sampledAt": ts_ms,
            "fresh": true,
            "gap": gap,
            "prefill": scheme_a.prefill.or(prefill),
            "decode": scheme_a.decode.or(decode),
            "prefillMode": scheme_a.prefill_mode,
            "decodeMode": scheme_a.decode_mode,
            "windowPrefill": prefill,
            "windowDecode": decode,
            "kv": kv_pct,
            "running": running,
            "waiting": waiting,
            "cacheHit": scheme_a.cache_hit.or(cache_hit),
            "promptTokensTotal": prompt_total,
            "generationTokensTotal": gen_total,
            "requestSuccessTotal": req_success_total,
            "specAcceptPct": spec_stat.accept_rate_pct,
            "l2_state": l2_state,
            "pack_cache": pack_cache,
            "spec_accounting": spec_accounting,
            "ssd_kv": ssd_kv,
            "dp_sharing": dp_sharing,
            "serverNowMs": ts_ms,
        });
        *self.latest_tick.write() = Some(tick.clone());
        Some(tick)
    }

    /// Compute full monitor snapshot (KPIs, Scheme A, dual-axis trend, KV/CPU/L2/SSD/Pack cache,
    /// spec decode per-pos acceptance bars, 7 latency + 2 length histograms, runtime config info).
    ///
    /// Pass `window_secs = None` (or `Some(0)`) for cumulative (`all`) metrics, or
    /// `Some(60)` / `Some(300)` / `Some(900)` for windowed delta calculations.
    pub fn compute_window_snapshot(
        &self,
        profile_id: Option<&str>,
        window_secs: Option<u64>,
    ) -> MonitorSnapshot {
        self.compute_window_snapshot_at(profile_id, window_secs, now_ms())
    }

    /// Deterministic timestamp variant of [`Self::compute_window_snapshot`] (ideal for unit tests).
    pub fn compute_window_snapshot_at(
        &self,
        profile_id: Option<&str>,
        window_secs: Option<u64>,
        now: i64,
    ) -> MonitorSnapshot {
        let resolved_pid = profile_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| self.last_profile_id.read().clone());

        if let Some(ref pid) = resolved_pid {
            self.ensure_loaded(pid);
        }

        let norm_window = window_secs.filter(|s| *s > 0);
        let window_label = match norm_window {
            Some(s) => format!("{s}s"),
            None => "all".to_string(),
        };

        let (rows, failed, reset_at) = {
            let map = self.series.read();
            if let Some(ref pid) = resolved_pid {
                if let Some(entry) = map.get(pid) {
                    (entry.rows.clone(), entry.missed, entry.counter_reset_at)
                } else {
                    (Vec::new(), false, None)
                }
            } else {
                (Vec::new(), false, None)
            }
        };

        if rows.is_empty() {
            return empty_monitor_snapshot(resolved_pid, norm_window, window_label, now);
        }

        let end = rows.last().unwrap();
        let visible_reset_at = reset_at.filter(|&r| {
            let within_ttl = (0..=COUNTER_RESET_NOTICE_TTL_MS).contains(&now.saturating_sub(r));
            let within_window = match norm_window {
                Some(secs) => r >= end.t - (secs as i64) * 1000,
                None => true,
            };
            within_ttl && within_window
        });
        let scheme_a = compute_scheme_a(&rows, now, failed);

        let (scope_metrics, scope_rows, coverage_secs): (
            HashMap<String, Vec<PromSample>>,
            &[StoredRow],
            f64,
        ) = match norm_window {
            None => {
                let first_t = rows.first().map(|r| r.t).unwrap_or(end.t);
                (
                    end.m.clone(),
                    &rows[..],
                    ((end.t - first_t).max(0) as f64) / 1000.0,
                )
            }
            Some(secs) => {
                if rows.len() == 1 {
                    (end.m.clone(), &rows[..], 0.0)
                } else {
                    let since = end.t - (secs as i64) * 1000;
                    let start_idx = rows
                        .iter()
                        .position(|r| r.t >= since)
                        .unwrap_or(rows.len() - 1);
                    let start = &rows[start_idx];
                    let mut scoped = if start_idx + 1 >= rows.len() {
                        end.m.clone()
                    } else {
                        delta_metrics(&end.m, &start.m)
                    };
                    if !has_buckets(&start.m) && start_idx + 1 < rows.len() {
                        let b_base = rows[..=start_idx]
                            .iter()
                            .rev()
                            .find(|r| has_buckets(&r.m))
                            .or_else(|| {
                                rows[start_idx..rows.len() - 1]
                                    .iter()
                                    .find(|r| has_buckets(&r.m))
                            });
                        if let Some(base_row) = b_base {
                            let bm = delta_metrics(&end.m, &base_row.m);
                            let prefixes: Vec<String> = bm
                                .keys()
                                .filter_map(|k| k.strip_suffix("_bucket").map(str::to_string))
                                .collect();
                            for (k, v) in bm {
                                let align_hist = k.ends_with("_bucket")
                                    || k.strip_suffix("_sum")
                                        .or_else(|| k.strip_suffix("_count"))
                                        .map(|p| prefixes.iter().any(|hp| hp == p))
                                        .unwrap_or(false);
                                if align_hist {
                                    scoped.insert(k, v);
                                }
                            }
                        }
                    }
                    (
                        scoped,
                        &rows[start_idx..],
                        ((end.t - start.t).max(0) as f64) / 1000.0,
                    )
                }
            }
        };

        let series = build_monitor_series(scope_rows);
        let (trend_prefill_avg, trend_prefill_peak, trend_decode_avg, trend_decode_peak) =
            summarize_series_rates(&series);
        let phase = compute_phase_rates(&scope_metrics);

        let running = sum_vllm(&end.m, "num_requests_running").unwrap_or(0.0);
        let waiting = sum_vllm(&end.m, "num_requests_waiting").unwrap_or(0.0);
        let completed = sum_vllm(&scope_metrics, "request_success_total");
        let scope_preemptions = sum_vllm(&scope_metrics, "num_preemptions_total");

        let kv_usage_pct = kv_usage_ratio(&end.m).map(|v| (v * 100.0).clamp(0.0, 100.0));
        let reuse = prompt_reuse(&scope_metrics);
        let prompt_mean = divide_opt(
            sum_vllm(&scope_metrics, "request_prompt_tokens_sum"),
            sum_vllm(&scope_metrics, "request_prompt_tokens_count"),
        );
        let gen_mean = divide_opt(
            sum_vllm(&scope_metrics, "request_generation_tokens_sum"),
            sum_vllm(&scope_metrics, "request_generation_tokens_count"),
        );

        let kpis = MonitorKpis {
            prefill_tps: scheme_a.prefill,
            prefill_mode: scheme_a.prefill_mode,
            prefill_at: scheme_a.prefill_at,
            prefill_avg: phase.prefill.or(trend_prefill_avg),
            prefill_peak: trend_prefill_peak,
            decode_tps: scheme_a.decode,
            decode_mode: scheme_a.decode_mode,
            decode_at: scheme_a.decode_at,
            decode_avg: phase.decode.or(trend_decode_avg),
            decode_peak: trend_decode_peak,
            single_decode_tps: phase.single_decode,
            running,
            waiting,
            completed_requests: completed,
            preemptions: scope_preemptions,
            kv_usage_pct,
            prefix_hit_pct: reuse.as_ref().map(|r| r.percent),
            cached_prompt_tokens: sum_vllm(&scope_metrics, "prompt_tokens_cached_total")
                .or_else(|| reuse.as_ref().map(|r| r.cached)),
            prompt_mean_tokens: prompt_mean,
            gen_mean_tokens: gen_mean,
        };

        let tot_prompt = sum_vllm(&end.m, "prompt_tokens_total");
        let tot_gen = sum_vllm(&end.m, "generation_tokens_total");
        let totals = CumulativeTotals {
            prompt_tokens: tot_prompt,
            generation_tokens: tot_gen,
            total_tokens: match (tot_prompt, tot_gen) {
                (Some(p), Some(g)) => Some(p + g),
                _ => None,
            },
            cached_prompt_tokens: sum_vllm(&end.m, "prompt_tokens_cached_total"),
            prefix_hit_pct: prompt_reuse(&end.m).map(|r| r.percent),
            device_cached_tokens: sum_vllm_label(
                &end.m,
                "prompt_tokens_cached_by_source_total",
                "source",
                "device",
            ),
            host_cached_tokens: sum_vllm_label(
                &end.m,
                "prompt_tokens_cached_by_source_total",
                "source",
                "host",
            ),
            request_success: sum_vllm(&end.m, "request_success_total"),
            request_success_stop: sum_vllm_label(
                &end.m,
                "request_success_total",
                "finished_reason",
                "stop",
            ),
            request_success_length: sum_vllm_label(
                &end.m,
                "request_success_total",
                "finished_reason",
                "length",
            ),
            request_success_abort: sum_vllm_label(
                &end.m,
                "request_success_total",
                "finished_reason",
                "abort",
            ),
            preemptions: sum_vllm(&end.m, "num_preemptions_total"),
        };

        let kv_capacity = build_kv_capacity(&end.m, &scope_metrics);
        let cpu_offload = compute_cpu_offload(&end.m, &scope_metrics);
        let spec_decode = compute_spec_stats(&scope_metrics);

        let mut latency_histograms = BTreeMap::new();
        for &name in LATENCY_HISTOGRAM_NAMES {
            let hist = if name == "request_time_per_output_token_seconds" {
                let primary = build_histogram(&scope_metrics, name, "s");
                if primary.buckets.is_empty() && primary.count == 0.0 {
                    let mut fallback =
                        build_histogram(&scope_metrics, "time_per_output_token_seconds", "s");
                    fallback.name = name.to_string();
                    fallback
                } else {
                    primary
                }
            } else {
                build_histogram(&scope_metrics, name, "s")
            };
            latency_histograms.insert(name.to_string(), hist);
        }
        // Optional 8th latency histogram if emitted by engine
        if has_histogram_family(&scope_metrics, "request_inference_time_seconds") {
            latency_histograms.insert(
                "request_inference_time_seconds".to_string(),
                build_histogram(&scope_metrics, "request_inference_time_seconds", "s"),
            );
        }

        let mut length_histograms = BTreeMap::new();
        for &name in LENGTH_HISTOGRAM_NAMES {
            length_histograms.insert(name.to_string(), build_histogram(&scope_metrics, name, "tokens"));
        }
        if has_histogram_family(&scope_metrics, "request_prefill_kv_computed_tokens") {
            length_histograms.insert(
                "request_prefill_kv_computed_tokens".to_string(),
                build_histogram(&scope_metrics, "request_prefill_kv_computed_tokens", "tokens"),
            );
        }

        let model_name = extract_model_name(&end.m);
        let engine_sleep_state = extract_sleep_state(&end.m);
        let pstate_mode = extract_pstate_mode(&end.m);
        let runtime_info = first_sample_labels(&end.m, "sm75_rt_info");
        let runtime_config_info = first_sample_labels(&end.m, "sm75_runtime_config_info");
        let startup_stages_secs = extract_startup_stages(&end.m);
        let prefill_stages = extract_prefill_stages(&end.m, &scope_metrics);

        MonitorSnapshot {
            available: true,
            fresh: scheme_a.fresh,
            profile_id: resolved_pid,
            model_name,
            sampled_at: Some(end.t),
            server_now_ms: now,
            window_secs: norm_window,
            window_label,
            coverage_secs,
            point_count: series.len(),
            counter_reset_at: visible_reset_at,
            engine_sleep_state,
            pstate_mode,
            kpis,
            totals,
            series,
            kv_capacity,
            cpu_offload,
            l2_state: summarize_l2_state(&end.m),
            pack_cache: summarize_pack_cache(&end.m),
            spec_accounting: summarize_spec_accounting(&end.m),
            ssd_kv: summarize_ssd_kv(&end.m),
            dp_sharing: summarize_dp_sharing(&end.m, &scope_metrics),
            spec_decode,
            latency_histograms,
            length_histograms,
            runtime_info,
            runtime_config_info,
            startup_stages_secs,
            prefill_stages,
        }
    }

    /// Lightweight live summary for `/console-api/live-summary` (Scheme A + topbar KPIs).
    pub fn live_summary(&self) -> LiveSummary {
        self.live_summary_for(None, now_ms())
    }

    /// Lightweight live summary for a specific profile and timestamp.
    pub fn live_summary_for(&self, profile_id: Option<&str>, now: i64) -> LiveSummary {
        let resolved_pid = profile_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| self.last_profile_id.read().clone());

        if let Some(ref pid) = resolved_pid {
            self.ensure_loaded(pid);
        }

        let (rows, failed) = {
            let map = self.series.read();
            if let Some(ref pid) = resolved_pid {
                map.get(pid)
                    .map(|e| (e.rows.clone(), e.missed))
                    .unwrap_or_default()
            } else {
                (Vec::new(), false)
            }
        };

        let Some(last) = rows.last() else {
            return LiveSummary {
                fresh: false,
                profile_id: resolved_pid,
                model_name: None,
                sampled_at: None,
                server_now_ms: now,
                prefill: None,
                decode: None,
                prefill_mode: "idle".to_string(),
                decode_mode: "idle".to_string(),
                prefill_at: None,
                decode_at: None,
                window_prefill: None,
                window_decode: None,
                kv: None,
                cache_hit: None,
                cache_device: None,
                cache_host: None,
                running: None,
                waiting: None,
                gap: false,
                rate_version: 3,
                prompt_tokens_total: None,
                generation_tokens_total: None,
                request_success_total: None,
                spec_accept_pct: None,
                l2_state: None,
                pack_cache: None,
                spec_accounting: None,
                ssd_kv: None,
            };
        };

        let scheme_a = compute_scheme_a(&rows, now, failed);
        let fresh = scheme_a.fresh;
        let spec = compute_spec_stats(&last.m);

        LiveSummary {
            fresh,
            profile_id: resolved_pid,
            model_name: extract_model_name(&last.m),
            sampled_at: Some(last.t),
            server_now_ms: now,
            prefill: scheme_a.prefill,
            decode: scheme_a.decode,
            prefill_mode: scheme_a.prefill_mode,
            decode_mode: scheme_a.decode_mode,
            prefill_at: scheme_a.prefill_at,
            decode_at: scheme_a.decode_at,
            window_prefill: if fresh { last.prefill } else { None },
            window_decode: if fresh { last.decode } else { None },
            kv: if fresh { last.kv } else { None },
            cache_hit: scheme_a.cache_hit.or(if fresh { last.cache_hit } else { None }),
            cache_device: scheme_a.cache_device,
            cache_host: scheme_a.cache_host,
            running: if fresh { last.running } else { None },
            waiting: if fresh { last.waiting } else { None },
            gap: last.gap,
            rate_version: 3,
            prompt_tokens_total: sum_vllm(&last.m, "prompt_tokens_total"),
            generation_tokens_total: sum_vllm(&last.m, "generation_tokens_total"),
            request_success_total: sum_vllm(&last.m, "request_success_total"),
            spec_accept_pct: if fresh { spec.accept_rate_pct } else { None },
            l2_state: if fresh && !last.gap {
                summarize_l2_state(&last.m)
            } else {
                None
            },
            pack_cache: if fresh && !last.gap {
                summarize_pack_cache(&last.m)
            } else {
                None
            },
            spec_accounting: if fresh && !last.gap {
                summarize_spec_accounting(&last.m)
            } else {
                None
            },
            ssd_kv: if fresh && !last.gap {
                summarize_ssd_kv(&last.m)
            } else {
                None
            },
        }
    }
}

/// Parse a Prometheus text-format float token, including `+Inf`, `-Inf`, `Inf`, and `NaN`.
pub fn parse_prom_float(token: &str) -> Option<f64> {
    let t = token.trim();
    if t.is_empty() {
        return None;
    }
    if t.eq_ignore_ascii_case("+inf")
        || t.eq_ignore_ascii_case("inf")
        || t.eq_ignore_ascii_case("+infinity")
        || t.eq_ignore_ascii_case("infinity")
    {
        return Some(f64::INFINITY);
    }
    if t.eq_ignore_ascii_case("-inf") || t.eq_ignore_ascii_case("-infinity") {
        return Some(f64::NEG_INFINITY);
    }
    if t.eq_ignore_ascii_case("nan")
        || t.eq_ignore_ascii_case("+nan")
        || t.eq_ignore_ascii_case("-nan")
    {
        return Some(f64::NAN);
    }
    t.parse::<f64>().ok()
}

pub fn parse_prometheus(text: &str) -> HashMap<String, Vec<PromSample>> {
    let mut out: HashMap<String, Vec<PromSample>> = HashMap::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (metric_part, rest) = if let Some(brace_start) = line.find('{') {
            let mut in_quotes = false;
            let mut escape = false;
            let mut brace_end = None;
            for (idx, ch) in line[brace_start + 1..].char_indices() {
                if escape {
                    escape = false;
                    continue;
                }
                match ch {
                    '\\' if in_quotes => escape = true,
                    '"' => in_quotes = !in_quotes,
                    '}' if !in_quotes => {
                        brace_end = Some(brace_start + 1 + idx);
                        break;
                    }
                    _ => {}
                }
            }
            let Some(end) = brace_end else {
                continue;
            };
            (&line[..=end], line[end + 1..].trim())
        } else {
            let Some(space_pos) = line.find(char::is_whitespace) else {
                continue;
            };
            (&line[..space_pos], line[space_pos..].trim())
        };

        let val_token = rest.split_whitespace().next().unwrap_or("");
        let Some(value) = parse_prom_float(val_token) else {
            continue;
        };

        let (name, labels) = if let Some(brace_start) = metric_part.find('{') {
            let name = metric_part[..brace_start].trim().to_string();
            let inner = &metric_part[brace_start + 1..metric_part.len() - 1];
            (name, parse_prom_labels(inner))
        } else {
            (metric_part.trim().to_string(), BTreeMap::new())
        };
        if name.is_empty() {
            continue;
        }
        out.entry(name).or_default().push(PromSample { labels, value });
    }
    out
}

fn parse_prom_labels(inner: &str) -> BTreeMap<String, String> {
    let mut labels = BTreeMap::new();
    let mut chars = inner.char_indices().peekable();

    while let Some(&(pos, ch)) = chars.peek() {
        if ch == ' ' || ch == ',' || ch == '\t' {
            chars.next();
            continue;
        }
        let key_start = pos;
        let mut key_end = inner.len();
        let mut found_eq = false;
        for (idx, c) in chars.by_ref() {
            if c == '=' {
                key_end = idx;
                found_eq = true;
                break;
            }
        }
        if !found_eq {
            break;
        }
        let key = inner[key_start..key_end].trim().to_string();

        while let Some(&(_, c)) = chars.peek() {
            if c == ' ' || c == '\t' {
                chars.next();
            } else {
                break;
            }
        }
        match chars.next() {
            Some((_, '"')) => {}
            _ => break,
        }

        let mut val = String::new();
        while let Some((_, c)) = chars.next() {
            if c == '\\' {
                if let Some((_, esc)) = chars.next() {
                    match esc {
                        'n' => val.push('\n'),
                        't' => val.push('\t'),
                        'r' => val.push('\r'),
                        other => val.push(other),
                    }
                } else {
                    break;
                }
            } else if c == '"' {
                break;
            } else {
                val.push(c);
            }
        }
        if !key.is_empty() {
            labels.insert(key, val);
        }
    }
    labels
}

fn write_persisted_rows(dir: &Path, profile_id: &str, mut rows: Vec<StoredRow>) {
    prune_bucket_anchors(&mut rows, BUCKET_ANCHOR_MS);
    let mut bytes = match serde_json::to_vec(&rows) {
        Ok(b) => b,
        Err(_) => return,
    };
    while bytes.len() > MAX_PERSIST_BYTES && rows.len() > 2 {
        rows.remove(0);
        bytes = match serde_json::to_vec(&rows) {
            Ok(b) => b,
            Err(_) => return,
        };
    }
    let path = dir.join(format!("{profile_id}.json"));
    let _ = atomic_write_private(&path, &bytes);
}

fn stored_row_to_point(r: &StoredRow) -> MetricsPoint {
    MetricsPoint {
        t: r.t,
        fresh: true,
        gap: r.gap,
        prefill: r.prefill,
        decode: r.decode,
        kv: r.kv,
        running: r.running,
        waiting: r.waiting,
        cache_hit: r.cache_hit,
        prompt_tokens_total: sum_vllm(&r.m, "prompt_tokens_total"),
        generation_tokens_total: sum_vllm(&r.m, "generation_tokens_total"),
        l2_state: summarize_l2_state(&r.m),
        pack_cache: summarize_pack_cache(&r.m),
        spec_accounting: summarize_spec_accounting(&r.m),
        ssd_kv: summarize_ssd_kv(&r.m),
    }
}

fn is_kept_metric(name: &str) -> bool {
    if name.ends_with("_created") && name != "vllm:prompt_tokens_created" {
        return false;
    }
    if name.starts_with("vllm:spec_decode_")
        || name.starts_with("sm75_kv_offload_")
        || name.starts_with("sm75_cpu_kv_")
        || name.starts_with("sm75_l2_state_")
        || name.starts_with("sm75_l2_kv_ops_")
        || name.starts_with("sm75_dp_")
        || name.starts_with("sm75_ssd_kv_")
        || name.starts_with("sm75_ssd_cache_")
        || name.starts_with("sm75_pack_cache_")
        || name.starts_with("sm75_spec_accounting_")
        || name.starts_with("sm75_swa_ring_")
        || name.starts_with("sm75_hybrid_kv_")
        || name.starts_with("sm75_pool3_")
        || name.starts_with("sm75_startup_stage_")
        || name.starts_with("sm75_prefill_stage_")
        || name.starts_with("sm75_prefill_last_step_")
    {
        return true;
    }
    matches!(
        name,
        "sm75_rt_info"
            | "sm75_runtime_config_info"
            | "sm75_prefill_tok_per_s"
            | "sm75_decode_tok_per_s"
            | "sm75_pstate_mode"
            | "vllm:num_requests_running"
            | "num_requests_running"
            | "vllm:num_requests_waiting"
            | "num_requests_waiting"
            | "vllm:kv_cache_usage_perc"
            | "vllm:gpu_cache_usage_perc"
            | "gpu_cache_usage_perc"
            | "vllm:cache_config_info"
            | "vllm:engine_sleep_state"
            | "vllm:num_preemptions_total"
            | "vllm:prompt_tokens_total"
            | "vllm:prompt_tokens_created"
            | "vllm:prompt_tokens_cached_total"
            | "vllm:prompt_tokens_by_source_total"
            | "vllm:prompt_tokens_cached_by_source_total"
            | "prompt_tokens_cached_by_source_total"
            | "vllm:generation_tokens_total"
            | "vllm:request_success_total"
            | "vllm:prefix_cache_hits_total"
            | "vllm:prefix_cache_queries_total"
            | "vllm:external_prefix_cache_hits_total"
            | "vllm:external_prefix_cache_queries_total"
            | "vllm:kv_offload_config_info"
            | "vllm:kv_offload_total_bytes_total"
            | "vllm:kv_offload_total_time_total"
            | "vllm:kv_offload_load_bytes_total"
            | "vllm:kv_offload_load_time_total"
            | "vllm:kv_offload_store_bytes_total"
            | "vllm:kv_offload_store_time_total"
            | "vllm:kv_offload_cpu_cache_usage_perc"
            | "vllm:kv_offload_cpu_cache_write_usage_perc"
            | "vllm:kv_offload_cpu_cache_read_usage_perc"
            | "vllm:kv_offload_cpu_allocation_size_sum"
            | "vllm:kv_offload_cpu_allocation_size_count"
            | "vllm:kv_offload_cpu_chunk_evictions_total"
            | "vllm:kv_offload_allocation_failure_total"
            | "vllm:cpu_kv_offload_saved_bytes_total"
            | "vllm:cpu_kv_offload_restored_bytes_total"
            | "vllm:request_prompt_tokens_sum"
            | "vllm:request_prompt_tokens_count"
            | "vllm:request_prompt_tokens_bucket"
            | "vllm:request_generation_tokens_sum"
            | "vllm:request_generation_tokens_count"
            | "vllm:request_generation_tokens_bucket"
            | "vllm:request_prefill_kv_computed_tokens_sum"
            | "vllm:request_prefill_kv_computed_tokens_count"
            | "vllm:request_prefill_kv_computed_tokens_bucket"
            | "vllm:request_prefill_time_seconds_sum"
            | "vllm:request_prefill_time_seconds_count"
            | "vllm:request_prefill_time_seconds_bucket"
            | "vllm:request_decode_time_seconds_sum"
            | "vllm:request_decode_time_seconds_count"
            | "vllm:request_decode_time_seconds_bucket"
            | "vllm:request_time_per_output_token_seconds_sum"
            | "vllm:request_time_per_output_token_seconds_count"
            | "vllm:request_time_per_output_token_seconds_bucket"
            | "vllm:time_per_output_token_seconds_sum"
            | "vllm:time_per_output_token_seconds_count"
            | "vllm:time_per_output_token_seconds_bucket"
            | "vllm:time_to_first_token_seconds_sum"
            | "vllm:time_to_first_token_seconds_count"
            | "vllm:time_to_first_token_seconds_bucket"
            | "vllm:inter_token_latency_seconds_sum"
            | "vllm:inter_token_latency_seconds_count"
            | "vllm:inter_token_latency_seconds_bucket"
            | "vllm:e2e_request_latency_seconds_sum"
            | "vllm:e2e_request_latency_seconds_count"
            | "vllm:e2e_request_latency_seconds_bucket"
            | "vllm:request_queue_time_seconds_sum"
            | "vllm:request_queue_time_seconds_count"
            | "vllm:request_queue_time_seconds_bucket"
            | "vllm:request_inference_time_seconds_sum"
            | "vllm:request_inference_time_seconds_count"
            | "vllm:request_inference_time_seconds_bucket"
    )
}

fn compact_metrics(raw: &HashMap<String, Vec<PromSample>>) -> HashMap<String, Vec<PromSample>> {
    let mut out = HashMap::new();
    for (k, v) in raw {
        if is_kept_metric(k) {
            let finite: Vec<PromSample> = v
                .iter()
                .filter(|s| s.value.is_finite())
                .cloned()
                .collect();
            if !finite.is_empty() {
                out.insert(k.clone(), finite);
            }
        }
    }
    out
}

fn has_buckets(m: &HashMap<String, Vec<PromSample>>) -> bool {
    m.keys().any(|k| k.ends_with("_bucket"))
}

fn strip_buckets_and_info(m: &mut HashMap<String, Vec<PromSample>>) {
    m.retain(|k, _| {
        !k.ends_with("_bucket")
            && k != "vllm:cache_config_info"
            && k != "vllm:kv_offload_config_info"
            && k != "sm75_rt_info"
            && k != "sm75_runtime_config_info"
            && k != "sm75_prefill_last_step_info"
    });
}

fn prune_bucket_anchors(rows: &mut [StoredRow], anchor_ms: i64) {
    if rows.len() <= 2 {
        return;
    }
    let last_idx = rows.len() - 1;
    let mut last_anchor_t = i64::MIN;
    for (i, r) in rows.iter_mut().enumerate() {
        if i == last_idx {
            break;
        }
        let hb = has_buckets(&r.m);
        let keep = i == 0 || (hb && (last_anchor_t == i64::MIN || r.t - last_anchor_t >= anchor_ms));
        if keep {
            if hb {
                last_anchor_t = r.t;
            }
        } else if hb {
            strip_buckets_and_info(&mut r.m);
        }
    }
}

fn prune_stored_rows(rows: &mut Vec<StoredRow>, now_t: i64) {
    let cutoff = now_t - HISTORY_WINDOW_MS;
    rows.retain(|r| r.t >= cutoff);
    if rows.len() > 240 {
        let mut kept = Vec::with_capacity(MAX_HISTORY_POINTS);
        let mut last_old = i64::MIN;
        for r in rows.drain(..) {
            let is_recent = now_t - r.t <= 90_000;
            let is_active = r.prefill.map(|v| v > 0.0).unwrap_or(false)
                || r.decode.map(|v| v > 0.0).unwrap_or(false)
                || r.ttft_p50_ms.is_some()
                || r.itl_p50_ms.is_some()
                || r.tpot_p50_ms.is_some();
            if is_recent
                || r.gap
                || is_active
                || last_old == i64::MIN
                || r.t - last_old >= 5_000
            {
                if !is_recent {
                    last_old = r.t;
                }
                kept.push(r);
            }
        }
        if kept.len() > MAX_HISTORY_POINTS {
            let drop_n = kept.len() - MAX_HISTORY_POINTS;
            kept.drain(..drop_n);
        }
        *rows = kept;
    }
    prune_bucket_anchors(rows, BUCKET_ANCHOR_MS);
}

fn vllm_entries<'a>(
    map: &'a HashMap<String, Vec<PromSample>>,
    short_name: &str,
) -> Option<&'a Vec<PromSample>> {
    let prefixed = format!("vllm:{short_name}");
    map.get(&prefixed).or_else(|| map.get(short_name))
}

fn sum_samples(list: &[PromSample]) -> Option<f64> {
    if list.is_empty() {
        return None;
    }
    let mut sum = 0.0;
    let mut any = false;
    for s in list {
        if !s.value.is_finite() {
            return None;
        }
        sum += s.value;
        any = true;
    }
    any.then_some(sum)
}

fn sum_metric(map: &HashMap<String, Vec<PromSample>>, name: &str) -> Option<f64> {
    sum_samples(map.get(name)?)
}

fn sum_vllm(map: &HashMap<String, Vec<PromSample>>, short_name: &str) -> Option<f64> {
    sum_samples(vllm_entries(map, short_name)?)
}

fn sum_metric_label(
    map: &HashMap<String, Vec<PromSample>>,
    name: &str,
    label_key: &str,
    label_val: &str,
) -> Option<f64> {
    let list = map.get(name)?;
    let mut sum = 0.0;
    let mut matched = false;
    for s in list {
        if s.labels.get(label_key).map(String::as_str) == Some(label_val) {
            if !s.value.is_finite() {
                return None;
            }
            sum += s.value;
            matched = true;
        }
    }
    matched.then_some(sum)
}

fn sum_vllm_label(
    map: &HashMap<String, Vec<PromSample>>,
    short_name: &str,
    label_key: &str,
    label_val: &str,
) -> Option<f64> {
    let list = vllm_entries(map, short_name)?;
    let mut sum = 0.0;
    let mut matched = false;
    for s in list {
        if s.labels.get(label_key).map(String::as_str) == Some(label_val) {
            if !s.value.is_finite() {
                return None;
            }
            sum += s.value;
            matched = true;
        }
    }
    matched.then_some(sum)
}

fn avg_samples(list: &[PromSample]) -> Option<f64> {
    let mut sum = 0.0;
    let mut count = 0usize;
    for s in list {
        if s.value.is_finite() {
            sum += s.value;
            count += 1;
        }
    }
    (count > 0).then(|| sum / (count as f64))
}

fn max_metric(map: &HashMap<String, Vec<PromSample>>, name: &str) -> Option<f64> {
    let list = map.get(name)?;
    list.iter()
        .filter(|s| s.value.is_finite())
        .map(|s| s.value)
        .fold(None, |acc, v| Some(acc.map_or(v, |m: f64| m.max(v))))
}

fn kv_usage_ratio(map: &HashMap<String, Vec<PromSample>>) -> Option<f64> {
    for key in [
        "vllm:kv_cache_usage_perc",
        "vllm:gpu_cache_usage_perc",
        "kv_cache_usage_perc",
        "gpu_cache_usage_perc",
    ] {
        if let Some(list) = map.get(key) {
            if let Some(v) = avg_samples(list) {
                return Some(v);
            }
        }
    }
    None
}

fn series_key(labels: &BTreeMap<String, String>) -> String {
    let mut out = String::new();
    for (k, v) in labels {
        out.push_str(k);
        out.push('=');
        out.push_str(v);
        out.push('\x1f');
    }
    out
}

fn is_counter_or_histogram(name: &str) -> bool {
    name.ends_with("_total")
        || name.ends_with("_bucket")
        || name.ends_with("_sum")
        || name.ends_with("_count")
}

fn detect_counter_reset(
    now: &HashMap<String, Vec<PromSample>>,
    old: &HashMap<String, Vec<PromSample>>,
) -> bool {
    const CHECK_COUNTERS: &[&str] = &[
        "prompt_tokens_total",
        "generation_tokens_total",
        "request_success_total",
        "spec_decode_num_drafts_total",
        "spec_decode_num_draft_tokens_total",
        "spec_decode_num_accepted_tokens_total",
        "sm75_prefill_stage_seconds_total",
    ];
    for &short in CHECK_COUNTERS {
        let (Some(cur_es), Some(old_es)) = (vllm_entries(now, short), vllm_entries(old, short)) else {
            continue;
        };
        let prev_map: HashMap<String, f64> = old_es
            .iter()
            .filter(|s| s.value.is_finite())
            .map(|s| (series_key(&s.labels), s.value))
            .collect();
        for s in cur_es {
            if !s.value.is_finite() {
                continue;
            }
            if let Some(&p) = prev_map.get(&series_key(&s.labels)) {
                if s.value < p {
                    return true;
                }
            }
        }
    }
    match (
        sum_vllm(now, "prompt_tokens_created"),
        sum_vllm(old, "prompt_tokens_created"),
    ) {
        (Some(a), Some(b)) if (a - b).abs() > 1e-6 => true,
        _ => false,
    }
}

fn delta_metrics(
    now: &HashMap<String, Vec<PromSample>>,
    old: &HashMap<String, Vec<PromSample>>,
) -> HashMap<String, Vec<PromSample>> {
    let mut out = HashMap::with_capacity(now.len());
    for (name, cur_es) in now {
        if !is_counter_or_histogram(name) {
            out.insert(name.clone(), cur_es.clone());
            continue;
        }
        let prev_map: HashMap<String, f64> = old
            .get(name)
            .map(|es| {
                es.iter()
                    .filter(|s| s.value.is_finite())
                    .map(|s| (series_key(&s.labels), s.value))
                    .collect()
            })
            .unwrap_or_default();
        let mut next = Vec::with_capacity(cur_es.len());
        for s in cur_es {
            if !s.value.is_finite() {
                continue;
            }
            let key = series_key(&s.labels);
            if let Some(&p) = prev_map.get(&key) {
                if s.value >= p {
                    next.push(PromSample {
                        labels: s.labels.clone(),
                        value: s.value - p,
                    });
                }
            } else {
                // Series emerged inside window (started from 0)
                next.push(PromSample {
                    labels: s.labels.clone(),
                    value: s.value,
                });
            }
        }
        out.insert(name.clone(), next);
    }
    out
}

fn divide_opt(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) {
        (Some(x), Some(y)) if x.is_finite() && y.is_finite() && y > 0.0 => Some(x / y),
        _ => None,
    }
}

fn local_prompt_tokens(m: &HashMap<String, Vec<PromSample>>) -> Option<f64> {
    if let Some(lc) = sum_vllm_label(m, "prompt_tokens_by_source_total", "source", "local_compute") {
        return Some(lc);
    }
    let total = sum_vllm(m, "prompt_tokens_total")?;
    let cached = sum_vllm(m, "prompt_tokens_cached_total");
    Some(match cached {
        Some(c) => (total - c).max(0.0),
        None => total,
    })
}

fn sample_rates(
    now: &HashMap<String, Vec<PromSample>>,
    old: &HashMap<String, Vec<PromSample>>,
    seconds: f64,
) -> (Option<f64>, Option<f64>) {
    if !seconds.is_finite() || seconds < MIN_RATE_SAMPLE_DT_SECS || detect_counter_reset(now, old) {
        return (None, None);
    }
    let d = delta_metrics(now, old);
    let prefill = divide_opt(local_prompt_tokens(&d), Some(seconds));
    let decode = divide_opt(sum_vllm(&d, "generation_tokens_total"), Some(seconds));
    (prefill, decode)
}

fn completed_phase_rate(
    cur: &StoredRow,
    prev: &StoredRow,
    tokens_short: &str,
    time_short: &str,
) -> Option<f64> {
    let num = sum_vllm(&cur.m, tokens_short)?;
    let base = sum_vllm(&prev.m, tokens_short)?;
    let end = sum_vllm(&cur.m, time_short)?;
    let start = sum_vllm(&prev.m, time_short)?;
    let dur = end - start;
    if num <= base || !dur.is_finite() || dur < MIN_PHASE_RATE_DURATION_SECS {
        return None;
    }
    let rate = (num - base) / dur;
    rate.is_finite().then_some(rate)
}

struct PhaseRates {
    prefill: Option<f64>,
    decode: Option<f64>,
    single_decode: Option<f64>,
}

fn compute_phase_rates(m: &HashMap<String, Vec<PromSample>>) -> PhaseRates {
    let prefill = divide_opt(
        sum_vllm(m, "request_prefill_kv_computed_tokens_sum"),
        sum_vllm(m, "request_prefill_time_seconds_sum"),
    );
    let decode = divide_opt(
        sum_vllm(m, "request_generation_tokens_sum"),
        sum_vllm(m, "request_decode_time_seconds_sum"),
    );
    let tpot_avg = divide_opt(
        sum_vllm(m, "request_time_per_output_token_seconds_sum"),
        sum_vllm(m, "request_time_per_output_token_seconds_count"),
    )
    .or_else(|| {
        divide_opt(
            sum_vllm(m, "time_per_output_token_seconds_sum"),
            sum_vllm(m, "time_per_output_token_seconds_count"),
        )
    });
    let single_decode = tpot_avg.filter(|v| *v > 0.0).map(|v| 1.0 / v);
    PhaseRates {
        prefill,
        decode,
        single_decode,
    }
}

struct PromptReuse {
    cached: f64,
    percent: f64,
    device: Option<f64>,
    host: Option<f64>,
}

fn prompt_reuse(m: &HashMap<String, Vec<PromSample>>) -> Option<PromptReuse> {
    let input = sum_vllm(m, "prompt_tokens_total");
    let mut cached = sum_vllm(m, "prompt_tokens_cached_total");
    let mut total = input;

    if cached.is_none() || input.is_none() {
        if let Some(by_src) = vllm_entries(m, "prompt_tokens_by_source_total") {
            let has_lc = by_src
                .iter()
                .any(|x| x.labels.get("source").map(String::as_str) == Some("local_compute"));
            let reused: Vec<&PromSample> = by_src
                .iter()
                .filter(|x| {
                    matches!(
                        x.labels.get("source").map(String::as_str),
                        Some("local_cache_hit" | "external_kv_transfer")
                    )
                })
                .collect();
            if input.is_some()
                && has_lc
                && !reused.is_empty()
                && by_src.iter().all(|x| x.value.is_finite())
            {
                cached = Some(reused.iter().map(|x| x.value).sum());
            } else {
                cached = sum_vllm(m, "prefix_cache_hits_total");
                total = sum_vllm(m, "prefix_cache_queries_total");
            }
        } else {
            cached = sum_vllm(m, "prefix_cache_hits_total");
            total = sum_vllm(m, "prefix_cache_queries_total");
        }
    }

    let (t, c) = (total?, cached?);
    if !(t > 0.0) || !c.is_finite() || c < 0.0 || c > t * 1.000_001 {
        return None;
    }
    let c_clamped = c.min(t);
    let device = sum_vllm_label(m, "prompt_tokens_cached_by_source_total", "source", "device");
    let host = sum_vllm_label(m, "prompt_tokens_cached_by_source_total", "source", "host");
    Some(PromptReuse {
        cached: c_clamped,
        percent: ((100.0 * c_clamped) / t).clamp(0.0, 100.0),
        device,
        host,
    })
}

struct SchemeAState {
    fresh: bool,
    prefill: Option<f64>,
    decode: Option<f64>,
    prefill_mode: String,
    decode_mode: String,
    prefill_at: Option<i64>,
    decode_at: Option<i64>,
    cache_hit: Option<f64>,
    cache_device: Option<f64>,
    cache_host: Option<f64>,
}

fn gauge_rate_with_mode(
    m: &HashMap<String, Vec<PromSample>>,
    metric_name: &str,
) -> Option<(f64, String)> {
    let list = m.get(metric_name)?;
    let s = list.first()?;
    if !s.value.is_finite() {
        return None;
    }
    let mode = s
        .labels
        .get("mode")
        .map(String::as_str)
        .unwrap_or("idle")
        .to_string();
    Some((s.value, mode))
}

fn compute_scheme_a(rows: &[StoredRow], now: i64, failed: bool) -> SchemeAState {
    let Some(last) = rows.last() else {
        return SchemeAState {
            fresh: false,
            prefill: None,
            decode: None,
            prefill_mode: "idle".to_string(),
            decode_mode: "idle".to_string(),
            prefill_at: None,
            decode_at: None,
            cache_hit: None,
            cache_device: None,
            cache_host: None,
        };
    };

    let fresh = !failed && now >= last.t && now - last.t <= FRESH_MAX_AGE_MS;
    let mut out = SchemeAState {
        fresh,
        prefill: None,
        decode: None,
        prefill_mode: "idle".to_string(),
        decode_mode: "idle".to_string(),
        prefill_at: None,
        decode_at: None,
        cache_hit: None,
        cache_device: None,
        cache_host: None,
    };
    if !fresh || last.gap {
        return out;
    }

    let mut first_idx = rows.len() - 1;

    // 1. Check latest contiguous interval for live activity.
    if rows.len() >= 2 {
        let prev_last = &rows[rows.len() - 2];
        let contiguous = !prev_last.gap
            && last.t > prev_last.t
            && last.t - prev_last.t <= CONTIGUOUS_MAX_GAP_MS
            && !detect_counter_reset(&last.m, &prev_last.m);
        if contiguous {
            let p_phase = completed_phase_rate(
                last,
                prev_last,
                "request_prefill_kv_computed_tokens_sum",
                "request_prefill_time_seconds_sum",
            );
            let p_live = last.prefill.filter(|v| v.is_finite() && *v > 0.0);
            if let Some(v) = p_phase.or(p_live) {
                out.prefill = Some(v);
                out.prefill_mode = "live".to_string();
                out.prefill_at = Some(last.t);
            }

            let d_live = last.decode.filter(|v| v.is_finite() && *v > 0.0);
            let d_phase = completed_phase_rate(
                last,
                prev_last,
                "request_generation_tokens_sum",
                "request_decode_time_seconds_sum",
            );
            if let Some(v) = d_live.or(d_phase) {
                out.decode = Some(v);
                out.decode_mode = "live".to_string();
                out.decode_at = Some(last.t);
            }
        }
    }

    // 2. Walk backward up to RECENT_HOLD_MS (60s) over contiguous intervals.
    let mut recent_p_phase: Option<(f64, i64)> = None;
    let mut recent_p_live: Option<(f64, i64)> = None;
    let mut recent_d_phase: Option<(f64, i64)> = None;
    let mut recent_d_live: Option<(f64, i64)> = None;

    for i in (1..rows.len()).rev() {
        let cur = &rows[i];
        let prev = &rows[i - 1];
        if cur.gap
            || cur.t <= prev.t
            || cur.t - prev.t > CONTIGUOUS_MAX_GAP_MS
            || prev.t < last.t - RECENT_HOLD_MS
            || detect_counter_reset(&cur.m, &prev.m)
        {
            break;
        }
        first_idx = i - 1;
        if out.prefill.is_none() {
            if recent_p_phase.is_none() {
                if let Some(p) = completed_phase_rate(
                    cur,
                    prev,
                    "request_prefill_kv_computed_tokens_sum",
                    "request_prefill_time_seconds_sum",
                ) {
                    if p > 0.0 {
                        recent_p_phase = Some((p, cur.t));
                    }
                }
            }
            if recent_p_live.is_none() {
                if let Some(p) = cur.prefill.filter(|v| v.is_finite() && *v > 0.0) {
                    recent_p_live = Some((p, cur.t));
                }
            }
        }
        if out.decode.is_none() {
            if recent_d_phase.is_none() {
                if let Some(d) = completed_phase_rate(
                    cur,
                    prev,
                    "request_generation_tokens_sum",
                    "request_decode_time_seconds_sum",
                ) {
                    if d > 0.0 {
                        recent_d_phase = Some((d, cur.t));
                    }
                }
            }
            if recent_d_live.is_none() {
                if let Some(d) = cur.decode.filter(|v| v.is_finite() && *v > 0.0) {
                    recent_d_live = Some((d, cur.t));
                }
            }
        }
    }

    if out.prefill.is_none() {
        if let Some((v, at)) = recent_p_phase.or(recent_p_live) {
            out.prefill = Some(v);
            out.prefill_mode = "recent".to_string();
            out.prefill_at = Some(at);
        } else if let Some((gv, gmode)) = gauge_rate_with_mode(&last.m, "sm75_prefill_tok_per_s") {
            if gv > 0.0 && (gmode == "live" || gmode == "recent") {
                out.prefill = Some(gv);
                out.prefill_mode = gmode;
                out.prefill_at = Some(last.t);
            } else if first_idx < rows.len() - 1 && last.prefill == Some(0.0) {
                out.prefill = Some(0.0);
                out.prefill_mode = "idle".to_string();
            }
        } else if first_idx < rows.len() - 1 && last.prefill == Some(0.0) {
            out.prefill = Some(0.0);
            out.prefill_mode = "idle".to_string();
        }
    }

    if out.decode.is_none() {
        if let Some((v, at)) = recent_d_live.or(recent_d_phase) {
            out.decode = Some(v);
            out.decode_mode = "recent".to_string();
            out.decode_at = Some(at);
        } else if let Some((gv, gmode)) = gauge_rate_with_mode(&last.m, "sm75_decode_tok_per_s") {
            if gv > 0.0 && (gmode == "live" || gmode == "recent") {
                out.decode = Some(gv);
                out.decode_mode = gmode;
                out.decode_at = Some(last.t);
            } else if first_idx < rows.len() - 1 && last.decode == Some(0.0) {
                out.decode = Some(0.0);
                out.decode_mode = "idle".to_string();
            }
        } else if first_idx < rows.len() - 1 && last.decode == Some(0.0) {
            out.decode = Some(0.0);
            out.decode_mode = "idle".to_string();
        }
    }

    if first_idx < rows.len() - 1 {
        let d = delta_metrics(&last.m, &rows[first_idx].m);
        if let Some(reuse) = prompt_reuse(&d) {
            out.cache_hit = Some(reuse.percent);
            out.cache_device = reuse.device;
            out.cache_host = reuse.host;
        }
    } else if let Some(reuse) = prompt_reuse(&last.m) {
        out.cache_hit = Some(reuse.percent);
        out.cache_device = reuse.device;
        out.cache_host = reuse.host;
    }

    out
}

fn tick_histogram_mean_fallback_ms(
    cur: &HashMap<String, Vec<PromSample>>,
    prev: &HashMap<String, Vec<PromSample>>,
    short_base: &str,
) -> Option<f64> {
    let count_key = format!("{short_base}_count");
    let sum_key = format!("{short_base}_sum");
    let c_cur = sum_vllm(cur, &count_key)?;
    let (c_prev, s_prev) = match sum_vllm(prev, &count_key) {
        Some(cp) => (cp, sum_vllm(prev, &sum_key)?),
        None => (0.0, 0.0),
    };
    let d_count = c_cur - c_prev;
    if !(d_count > 0.0) || !d_count.is_finite() {
        return None;
    }
    let s_cur = sum_vllm(cur, &sum_key)?;
    let d_sum = s_cur - s_prev;
    if !(d_sum > 0.0) || !d_sum.is_finite() {
        return None;
    }
    Some((d_sum / d_count) * 1000.0)
}

fn build_monitor_series(rows: &[StoredRow]) -> Vec<MonitorSeriesPoint> {
    let mut out = Vec::with_capacity(rows.len());
    for (i, p) in rows.iter().enumerate() {
        if p.gap {
            out.push(MonitorSeriesPoint {
                ts: p.t,
                prefill_tps: None,
                decode_tps: None,
                kv_pct: p.kv,
                prefix_hit_pct: p.cache_hit,
                running: p.running,
                waiting: p.waiting,
                spec_accept_pct: None,
                spec_accept_len: None,
                ttft_p50_ms: None,
                itl_p50_ms: None,
                tpot_p50_ms: None,
                gap: true,
            });
            continue;
        }
        let prev = if i > 0 { Some(&rows[i - 1]) } else { None };
        let contiguous = prev
            .map(|pr| {
                !pr.gap
                    && p.t > pr.t
                    && p.t - pr.t <= CONTIGUOUS_MAX_GAP_MS
                    && !detect_counter_reset(&p.m, &pr.m)
            })
            .unwrap_or(false);

        let p_phase = if contiguous {
            completed_phase_rate(
                p,
                prev.unwrap(),
                "request_prefill_kv_computed_tokens_sum",
                "request_prefill_time_seconds_sum",
            )
        } else {
            None
        };
        let d_phase = if contiguous {
            completed_phase_rate(
                p,
                prev.unwrap(),
                "request_generation_tokens_sum",
                "request_decode_time_seconds_sum",
            )
        } else {
            None
        };
        let p_live = p.prefill.filter(|v| v.is_finite() && *v > 0.0);
        let d_live = p.decode.filter(|v| v.is_finite() && *v > 0.0);

        let (spec_accept_pct, spec_accept_len) = if contiguous {
            let dm = delta_metrics(&p.m, &prev.unwrap().m);
            let ss = compute_spec_stats(&dm);
            (ss.accept_rate_pct, ss.mean_accept_length)
        } else {
            (None, None)
        };

        let ttft_p50_ms = p.ttft_p50_ms.or_else(|| {
            if contiguous {
                tick_histogram_mean_fallback_ms(
                    &p.m,
                    &prev.unwrap().m,
                    "time_to_first_token_seconds",
                )
            } else {
                None
            }
        });
        let itl_p50_ms = p.itl_p50_ms.or_else(|| {
            if contiguous {
                tick_histogram_mean_fallback_ms(
                    &p.m,
                    &prev.unwrap().m,
                    "inter_token_latency_seconds",
                )
            } else {
                None
            }
        });
        let tpot_p50_ms = p.tpot_p50_ms.or_else(|| {
            if contiguous {
                tick_histogram_mean_fallback_ms(
                    &p.m,
                    &prev.unwrap().m,
                    "request_time_per_output_token_seconds",
                )
                .or_else(|| {
                    tick_histogram_mean_fallback_ms(
                        &p.m,
                        &prev.unwrap().m,
                        "time_per_output_token_seconds",
                    )
                })
            } else {
                None
            }
        });

        out.push(MonitorSeriesPoint {
            ts: p.t,
            prefill_tps: p_phase.or(p_live),
            decode_tps: d_live.or(d_phase),
            kv_pct: p.kv,
            prefix_hit_pct: p.cache_hit,
            running: p.running,
            waiting: p.waiting,
            spec_accept_pct,
            spec_accept_len,
            ttft_p50_ms,
            itl_p50_ms,
            tpot_p50_ms,
            gap: false,
        });
    }
    out
}

fn summarize_series_rates(
    series: &[MonitorSeriesPoint],
) -> (Option<f64>, Option<f64>, Option<f64>, Option<f64>) {
    let mut p_sum = 0.0;
    let mut p_cnt = 0usize;
    let mut p_peak: Option<f64> = None;
    let mut d_sum = 0.0;
    let mut d_cnt = 0usize;
    let mut d_peak: Option<f64> = None;

    for s in series {
        if let Some(v) = s.prefill_tps.filter(|v| v.is_finite()) {
            p_sum += v;
            p_cnt += 1;
            p_peak = Some(p_peak.map_or(v, |m| m.max(v)));
        }
        if let Some(v) = s.decode_tps.filter(|v| v.is_finite()) {
            d_sum += v;
            d_cnt += 1;
            d_peak = Some(d_peak.map_or(v, |m| m.max(v)));
        }
    }
    (
        (p_cnt > 0).then(|| p_sum / (p_cnt as f64)),
        p_peak,
        (d_cnt > 0).then(|| d_sum / (d_cnt as f64)),
        d_peak,
    )
}

fn compute_spec_stats(m: &HashMap<String, Vec<PromSample>>) -> SpecDecodeSnapshot {
    let accepted = sum_vllm(m, "spec_decode_num_accepted_tokens_total");
    let proposed = sum_vllm(m, "spec_decode_num_draft_tokens_total");
    let drafts = sum_vllm(m, "spec_decode_num_drafts_total");
    let available = accepted.is_some() && proposed.is_some() && drafts.is_some();
    let valid = match (accepted, proposed, drafts) {
        (Some(a), Some(p), Some(r)) => a >= 0.0 && p >= a && r >= 0.0,
        _ => false,
    };
    let accept_rate_pct = if valid {
        match (accepted, proposed) {
            (Some(a), Some(p)) if p > 0.0 => Some((a / p * 100.0).clamp(0.0, 100.0)),
            _ => None,
        }
    } else {
        None
    };
    let mean_accept_length = if valid {
        match (accepted, drafts) {
            (Some(a), Some(r)) if r > 0.0 => Some(1.0 + a / r),
            _ => None,
        }
    } else {
        None
    };

    let mut pos_map: BTreeMap<usize, f64> = BTreeMap::new();
    if let Some(list) = vllm_entries(m, "spec_decode_num_accepted_tokens_per_pos_total") {
        for s in list {
            if !s.value.is_finite() {
                continue;
            }
            let pos_str = s
                .labels
                .get("position")
                .or_else(|| s.labels.get("pos"))
                .map(String::as_str);
            if let Some(Ok(idx)) = pos_str.map(|p| p.parse::<usize>()) {
                *pos_map.entry(idx).or_insert(0.0) += s.value;
            }
        }
    }

    let positions = pos_map
        .into_iter()
        .map(|(position, count)| {
            let rate_pct = if valid {
                drafts.and_then(|r| {
                    if r > 0.0 && count <= r * 1.000_001 {
                        Some(((count / r) * 100.0).clamp(0.0, 100.0))
                    } else {
                        None
                    }
                })
            } else {
                None
            };
            SpecPositionBar {
                position,
                count,
                rate_pct,
            }
        })
        .collect();

    SpecDecodeSnapshot {
        available,
        drafts,
        draft_tokens: proposed,
        accepted_tokens: accepted,
        accept_rate_pct,
        mean_accept_length,
        positions,
    }
}

fn has_histogram_family(m: &HashMap<String, Vec<PromSample>>, short_base: &str) -> bool {
    vllm_entries(m, &format!("{short_base}_bucket")).is_some()
        || vllm_entries(m, &format!("{short_base}_count")).is_some()
}

/// Interpolated quantile on cumulative `(bound, count)` buckets (exact Prometheus & Ultra parity).
pub fn histogram_quantile(cum_buckets: &[(f64, f64)], q: f64) -> Option<(f64, bool)> {
    let total = cum_buckets.last()?.1;
    if !(total > 0.0) || !q.is_finite() || !(0.0..=1.0).contains(&q) {
        return None;
    }
    let rank = total * q;
    let mut lower = 0.0f64;
    let mut previous = 0.0f64;
    for &(bound, count) in cum_buckets {
        if count >= rank {
            if bound.is_infinite() {
                return Some((lower, true));
            }
            let denom = count - previous;
            let value = if denom > 0.0 {
                lower + (bound - lower) * ((rank - previous) / denom)
            } else {
                lower
            };
            return Some((value, false));
        }
        lower = bound;
        previous = count;
    }
    None
}

fn aggregate_histogram_buckets(
    m: &HashMap<String, Vec<PromSample>>,
    bucket_key: &str,
) -> Option<(BTreeMap<u64, (f64, f64)>, Option<f64>)> {
    let es = vllm_entries(m, bucket_key)?;
    let mut finite_map: BTreeMap<u64, (f64, f64)> = BTreeMap::new();
    let mut inf_count: Option<f64> = None;

    for e in es {
        if !e.value.is_finite() {
            continue;
        }
        let Some(le_str) = e.labels.get("le") else {
            continue;
        };
        let Some(bound) = parse_prom_float(le_str) else {
            continue;
        };
        if bound.is_nan() {
            continue;
        }
        if bound.is_infinite() && bound.is_sign_positive() {
            *inf_count.get_or_insert(0.0) += e.value;
        } else if bound.is_finite() {
            let norm = if bound == 0.0 { 0.0 } else { bound };
            let bits = norm.to_bits();
            finite_map
                .entry(bits)
                .and_modify(|(_, c)| *c += e.value)
                .or_insert((norm, e.value));
        }
    }

    if finite_map.is_empty() && inf_count.is_none() {
        None
    } else {
        Some((finite_map, inf_count))
    }
}

/// Compute per-tick interpolated P50 latency in milliseconds from consecutive histogram scrapes.
pub fn tick_histogram_p50_ms(
    cur: &HashMap<String, Vec<PromSample>>,
    prev: &HashMap<String, Vec<PromSample>>,
    short_base: &str,
) -> Option<f64> {
    let count_key = format!("{short_base}_count");
    let sum_key = format!("{short_base}_sum");

    let c_cur = sum_vllm(cur, &count_key)?;
    let c_prev = sum_vllm(prev, &count_key).unwrap_or(0.0);
    let d_count = c_cur - c_prev;
    if !(d_count > 0.0) || !d_count.is_finite() {
        return None;
    }

    let d_sum = match (sum_vllm(cur, &sum_key), sum_vllm(prev, &sum_key)) {
        (Some(sc), Some(sp)) => sc - sp,
        (Some(sc), None) if c_prev <= 0.0 => sc,
        _ => 0.0,
    };
    let mean_ms = if d_sum.is_finite() && d_sum > 0.0 {
        Some((d_sum / d_count) * 1000.0)
    } else {
        None
    };

    // Exact single-sample median when a single observation occurred in this tick.
    if d_count <= 1.0 + 1e-6 {
        if let Some(ms) = mean_ms {
            return Some(ms);
        }
    }

    let bucket_key = format!("{short_base}_bucket");
    if let Some((cur_finite, cur_inf)) = aggregate_histogram_buckets(cur, &bucket_key) {
        let prev_buckets = aggregate_histogram_buckets(prev, &bucket_key);
        if prev_buckets.is_some() || c_prev <= 0.0 {
            let (prev_finite, prev_inf) = prev_buckets.unwrap_or_default();
            let mut cum_deltas: Vec<(f64, f64)> = cur_finite
                .into_iter()
                .map(|(bits, (bound, cur_val))| {
                    let prev_val = prev_finite.get(&bits).map(|(_, v)| *v).unwrap_or(0.0);
                    (bound, (cur_val - prev_val).max(0.0))
                })
                .collect();
            cum_deltas.sort_by(|a, b| a.0.total_cmp(&b.0));
            if let Some(ci) = cur_inf {
                let pi = prev_inf.unwrap_or(0.0);
                cum_deltas.push((f64::INFINITY, (ci - pi).max(0.0)));
            }

            let mut running_max = 0.0f64;
            for (_, c) in &mut cum_deltas {
                if *c < running_max {
                    *c = running_max;
                } else {
                    running_max = *c;
                }
            }

            if let Some((secs, false)) = histogram_quantile(&cum_deltas, 0.50) {
                if secs.is_finite() {
                    return Some(secs * 1000.0);
                }
            }
        }
    }

    mean_ms
}

/// Build a full histogram snapshot (`p50`/`p90`/`p99`/`mean`/`count` + per-bucket intervals).
pub fn build_histogram(
    m: &HashMap<String, Vec<PromSample>>,
    short_base: &str,
    unit: &str,
) -> HistogramSnapshot {
    let bucket_key = format!("{short_base}_bucket");
    let sum_key = format!("{short_base}_sum");
    let count_key = format!("{short_base}_count");

    let mut by_bound: Vec<(f64, f64)> = Vec::new();
    if let Some(es) = vllm_entries(m, &bucket_key) {
        let mut finite_map: BTreeMap<u64, (f64, f64)> = BTreeMap::new();
        let mut inf_count: Option<f64> = None;

        for e in es {
            if !e.value.is_finite() {
                continue;
            }
            let Some(le_str) = e.labels.get("le") else {
                continue;
            };
            let Some(bound) = parse_prom_float(le_str) else {
                continue;
            };
            if bound.is_nan() {
                continue;
            }
            if bound.is_infinite() && bound.is_sign_positive() {
                *inf_count.get_or_insert(0.0) += e.value;
            } else if bound.is_finite() {
                let norm = if bound == 0.0 { 0.0 } else { bound };
                let bits = norm.to_bits();
                finite_map
                    .entry(bits)
                    .and_modify(|(_, c)| *c += e.value)
                    .or_insert((norm, e.value));
            }
        }

        let mut finite_vec: Vec<(f64, f64)> = finite_map.into_values().collect();
        finite_vec.sort_by(|a, b| a.0.total_cmp(&b.0));
        by_bound.extend(finite_vec);
        if let Some(ic) = inf_count {
            by_bound.push((f64::INFINITY, ic));
        }
    }

    // Enforce monotonic cumulative counts
    let mut running_max = 0.0f64;
    for (_, c) in &mut by_bound {
        if *c < running_max {
            *c = running_max;
        } else {
            running_max = *c;
        }
    }

    let bucket_total = by_bound.last().map(|(_, c)| *c).unwrap_or(0.0);
    let count_metric = sum_vllm(m, &count_key);
    let total_count = if bucket_total > 0.0 {
        bucket_total
    } else {
        count_metric.unwrap_or(0.0)
    };
    let sum_val = sum_vllm(m, &sum_key);
    let mean = if total_count > 0.0 {
        sum_val.map(|s| s / total_count)
    } else {
        None
    };

    let mut buckets = Vec::with_capacity(by_bound.len());
    let mut prev_cum = 0.0f64;
    let mut lower = 0.0f64;
    for &(bound, cum) in &by_bound {
        let count = (cum - prev_cum).max(0.0);
        let pct = if total_count > 0.0 {
            (count / total_count) * 100.0
        } else {
            0.0
        };
        let (le, upper) = if bound.is_infinite() {
            ("+Inf".to_string(), None)
        } else {
            (format_bound(bound), Some(bound))
        };
        buckets.push(HistogramBucket {
            le,
            lower,
            upper,
            count,
            cumulative: cum,
            pct,
        });
        if bound.is_finite() {
            lower = bound;
        }
        prev_cum = cum;
    }

    let q50 = histogram_quantile(&by_bound, 0.50);
    let q90 = histogram_quantile(&by_bound, 0.90);
    let q99 = histogram_quantile(&by_bound, 0.99);

    HistogramSnapshot {
        name: short_base.to_string(),
        unit: unit.to_string(),
        count: total_count,
        sum: sum_val,
        mean,
        p50: q50.map(|(v, _)| v),
        p90: q90.map(|(v, _)| v),
        p99: q99.map(|(v, _)| v),
        p50_overflow: q50.map(|(_, o)| o).unwrap_or(false),
        p90_overflow: q90.map(|(_, o)| o).unwrap_or(false),
        p99_overflow: q99.map(|(_, o)| o).unwrap_or(false),
        buckets,
    }
}

fn format_bound(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 && v.abs() < 1e12 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn build_kv_capacity(
    current: &HashMap<String, Vec<PromSample>>,
    scope: &HashMap<String, Vec<PromSample>>,
) -> KvCapacitySnapshot {
    let usage_ratio = kv_usage_ratio(current);
    let usage_pct = usage_ratio.map(|v| (v * 100.0).clamp(0.0, 100.0));
    let cache_cfg = first_sample_labels(current, "vllm:cache_config_info");

    let parse_lbl = |k: &str| {
        cache_cfg
            .get(k)
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
    };
    let total_blocks = parse_lbl("num_gpu_blocks");
    let block_size = parse_lbl("block_size");
    let total_tokens = parse_lbl("kv_cache_size_tokens");
    let used_blocks = match (usage_ratio, total_blocks) {
        (Some(r), Some(b)) if b > 0.0 => Some((r * b).round()),
        _ => None,
    };
    let cache_dtype = cache_cfg.get("cache_dtype").cloned();
    let prefix_caching = cache_cfg
        .get("enable_prefix_caching")
        .map(|s| s.eq_ignore_ascii_case("true") || s == "1");
    let kv_offloading_size_label = cache_cfg
        .get("kv_offloading_size")
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"))
        .cloned();

    let device_cached_tokens =
        sum_vllm_label(scope, "prompt_tokens_cached_by_source_total", "source", "device");
    let host_cached_tokens =
        sum_vllm_label(scope, "prompt_tokens_cached_by_source_total", "source", "host");
    let prefix_queries = sum_vllm(scope, "prefix_cache_queries_total");
    let prefix_hits = sum_vllm(scope, "prefix_cache_hits_total");
    let ext_prefix_queries = sum_vllm(scope, "external_prefix_cache_queries_total");
    let ext_prefix_hits = sum_vllm(scope, "external_prefix_cache_hits_total");

    let pool3_saves = sum_metric_label(scope, "sm75_pool3_checkpoints_total", "op", "save")
        .unwrap_or(0.0);
    let pool3_restores = sum_metric_label(scope, "sm75_pool3_checkpoints_total", "op", "restore")
        .unwrap_or(0.0);
    let pool3_evictions = sum_metric_label(scope, "sm75_pool3_checkpoints_total", "op", "evict")
        .unwrap_or(0.0);

    let swa_ring = if current.contains_key("sm75_swa_ring_slots")
        || current.contains_key("sm75_hybrid_kv_bytes_per_rank")
    {
        Some(SwaRingSnapshot {
            capacity: sum_metric_label(current, "sm75_swa_ring_slots", "kind", "capacity"),
            used: sum_metric_label(current, "sm75_swa_ring_slots", "kind", "used"),
            swa_bytes_per_rank: sum_metric_label(
                current,
                "sm75_hybrid_kv_bytes_per_rank",
                "pool",
                "swa_ring",
            ),
            global_bytes_per_rank: sum_metric_label(
                current,
                "sm75_hybrid_kv_bytes_per_rank",
                "pool",
                "global_paged",
            ),
            rollbacks: sum_metric(scope, "sm75_swa_ring_rollbacks_total").unwrap_or(0.0),
        })
    } else {
        None
    };

    KvCapacitySnapshot {
        usage_pct,
        used_blocks,
        total_blocks,
        block_size,
        total_tokens,
        cache_dtype,
        prefix_caching,
        kv_offloading_size_label,
        device_cached_tokens,
        host_cached_tokens,
        prefix_queries,
        prefix_hits,
        ext_prefix_queries,
        ext_prefix_hits,
        pool3_saves,
        pool3_restores,
        pool3_evictions,
        swa_ring,
    }
}

fn compute_cpu_offload(
    current: &HashMap<String, Vec<PromSample>>,
    scope: &HashMap<String, Vec<PromSample>>,
) -> CpuOffloadSnapshot {
    let offload_cfg = first_sample_labels(current, "vllm:kv_offload_config_info");
    let cache_cfg = first_sample_labels(current, "vllm:cache_config_info");

    let offload_gib_from_cache = cache_cfg
        .get("kv_offloading_size")
        .filter(|s| !s.eq_ignore_ascii_case("none"))
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0);

    let has_any_offload_counter = sum_vllm(current, "cpu_kv_offload_restored_bytes_total").is_some()
        || sum_vllm(current, "cpu_kv_offload_saved_bytes_total").is_some()
        || sum_metric(current, "sm75_cpu_kv_cpu_to_gpu_bytes_total").is_some()
        || sum_metric(current, "sm75_cpu_kv_gpu_to_cpu_bytes_total").is_some()
        || sum_vllm(current, "kv_offload_load_bytes_total").is_some()
        || sum_vllm(current, "kv_offload_store_bytes_total").is_some();

    let cpu_bytes = offload_cfg
        .get("cpu_kv_cache_size_bytes")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .or_else(|| offload_gib_from_cache.map(|g| g * 1024.0 * 1024.0 * 1024.0));
    let cpu_tokens = offload_cfg
        .get("cpu_kv_cache_size_tokens")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0);
    let cpu_chunks = offload_cfg
        .get("cpu_num_chunks")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0);
    let gpu_tokens = cache_cfg
        .get("kv_cache_size_tokens")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0);
    let gpu_usage_ratio = kv_usage_ratio(current);
    let gpu_usage_pct = gpu_usage_ratio.map(|v| (v * 100.0).clamp(0.0, 100.0));

    let enabled = !offload_cfg.is_empty()
        || offload_gib_from_cache.is_some()
        || (has_any_offload_counter
            && (sum_vllm(current, "kv_offload_store_bytes_total").unwrap_or(0.0) > 0.0
                || sum_vllm(current, "kv_offload_load_bytes_total").unwrap_or(0.0) > 0.0
                || sum_metric(current, "sm75_cpu_kv_gpu_to_cpu_bytes_total").unwrap_or(0.0) > 0.0
                || sum_metric(current, "sm75_cpu_kv_cpu_to_gpu_bytes_total").unwrap_or(0.0) > 0.0));

    let transfer_val = |flat: &str, legacy: &str, xfer_type: &str, alts: &[&str]| -> Option<f64> {
        if let Some(v) = sum_vllm(scope, flat) {
            return Some(v);
        }
        if let Some(v) = sum_vllm_label(scope, legacy, "transfer_type", xfer_type) {
            return Some(v);
        }
        for &alt in alts {
            let v = if alt.starts_with("sm75_") {
                sum_metric(scope, alt)
            } else {
                sum_vllm(scope, alt)
            };
            if v.is_some() {
                return v;
            }
        }
        enabled.then_some(0.0)
    };

    let load_bytes = transfer_val(
        "kv_offload_load_bytes_total",
        "kv_offload_total_bytes_total",
        "CPU_to_GPU",
        &[
            "cpu_kv_offload_restored_bytes_total",
            "sm75_cpu_kv_cpu_to_gpu_bytes_total",
        ],
    );
    let store_bytes = transfer_val(
        "kv_offload_store_bytes_total",
        "kv_offload_total_bytes_total",
        "GPU_to_CPU",
        &[
            "cpu_kv_offload_saved_bytes_total",
            "sm75_cpu_kv_gpu_to_cpu_bytes_total",
        ],
    );
    let load_time_s = transfer_val(
        "kv_offload_load_time_total",
        "kv_offload_total_time_total",
        "CPU_to_GPU",
        &[],
    );
    let store_time_s = transfer_val(
        "kv_offload_store_time_total",
        "kv_offload_total_time_total",
        "GPU_to_CPU",
        &[],
    );
    let load_bps = match (load_bytes, load_time_s) {
        (Some(b), Some(t)) if b > 0.0 && t > 0.0 => Some(b / t),
        _ => None,
    };
    let store_bps = match (store_bytes, store_time_s) {
        (Some(b), Some(t)) if b > 0.0 && t > 0.0 => Some(b / t),
        _ => None,
    };

    let cpu_usage_pct =
        sum_vllm(current, "kv_offload_cpu_cache_usage_perc").map(|v| (v * 100.0).clamp(0.0, 100.0));
    let cpu_write_usage_pct = sum_vllm(current, "kv_offload_cpu_cache_write_usage_perc")
        .map(|v| (v * 100.0).clamp(0.0, 100.0));
    let cpu_read_usage_pct = sum_vllm(current, "kv_offload_cpu_cache_read_usage_perc")
        .map(|v| (v * 100.0).clamp(0.0, 100.0));

    let device_hits =
        sum_vllm_label(scope, "prompt_tokens_cached_by_source_total", "source", "device");
    let host_hits =
        sum_vllm_label(scope, "prompt_tokens_cached_by_source_total", "source", "host");
    let alloc_failures =
        sum_vllm(scope, "kv_offload_allocation_failure_total").or_else(|| enabled.then_some(0.0));
    let evictions =
        sum_vllm(scope, "kv_offload_cpu_chunk_evictions_total").or_else(|| enabled.then_some(0.0));

    let spill_ratio = match (store_bytes, cpu_bytes) {
        (Some(sb), Some(cb)) if cb > 0.0 => Some(sb / cb),
        _ => cpu_write_usage_pct.map(|p| p / 100.0),
    };

    let inverted_capacity =
        enabled && matches!((cpu_tokens, gpu_tokens), (Some(c), Some(g)) if c <= g);

    let (diag_tone, diag_text) = if !enabled {
        ("info".to_string(), "未启用原生 CPU KV 卸载".to_string())
    } else if let Some(hh) = host_hits.filter(|v| *v > 0.0) {
        (
            "ok".to_string(),
            format!(
                "已从 CPU 缓存恢复 {} tokens，直接跳过重复 Prefill",
                hh.round() as u64
            ),
        )
    } else if inverted_capacity {
        let ct_k = (cpu_tokens.unwrap_or(0.0) / 1000.0).round() as u64;
        let gt_k = (gpu_tokens.unwrap_or(0.0) / 1000.0).round() as u64;
        (
            "warn".to_string(),
            format!(
                "CPU 池容量（{ct_k}K tok）≤ GPU 池（{gt_k}K tok）：GPU 淘汰前 CPU 会先淘汰旧块；建议关闭或扩容至 GPU 2 倍以上"
            ),
        )
    } else if alloc_failures.unwrap_or(0.0) > 0.0 {
        (
            "warn".to_string(),
            format!(
                "检测到 {} 次 CPU KV 分配失败，建议检查主机可用内存或调低卸载配额",
                alloc_failures.unwrap_or(0.0).round() as u64
            ),
        )
    } else if spill_ratio.map(|r| r >= 0.90).unwrap_or(false) && host_hits.unwrap_or(0.0) == 0.0 {
        (
            "warn".to_string(),
            format!(
                "CPU KV 写入溢出比达 {:.0}% 且尚无回读命中，建议评估工作集与 CPU 卸载容量",
                spill_ratio.unwrap_or(0.0) * 100.0
            ),
        )
    } else if load_bytes.unwrap_or(0.0) == 0.0 && gpu_usage_ratio.map(|u| u < 0.85).unwrap_or(false)
    {
        let hit_note = match device_hits.filter(|v| *v > 0.0) {
            Some(dh) => format!("，已零拷贝直命 GPU {} tokens", dh.round() as u64),
            None => String::new(),
        };
        (
            "info".to_string(),
            format!(
                "GPU KV 占用仅 {:.1}%{hit_note}；仅当 GPU 满载淘汰旧块并再次命中时才会触发 CPU → GPU 恢复",
                gpu_usage_ratio.unwrap_or(0.0) * 100.0
            ),
        )
    } else {
        (
            "info".to_string(),
            "CPU KV 二级缓存就绪，等待淘汰前缀再次命中触发 CPU → GPU 恢复".to_string(),
        )
    };

    let l1_hot_mirrored_evictions = sum_metric_label(
        scope,
        "sm75_l2_kv_ops_total",
        "op",
        "l1_hot_mirrored_evict",
    );
    let used_bytes = match (cpu_bytes, cpu_usage_pct) {
        (Some(cb), Some(pct)) if cb > 0.0 => Some(((cb * pct) / 100.0).clamp(0.0, cb)),
        _ => None,
    };

    CpuOffloadSnapshot {
        enabled,
        cpu_bytes,
        used_bytes,
        cpu_tokens,
        cpu_chunks,
        gpu_tokens,
        gpu_usage_pct,
        cpu_usage_pct,
        cpu_write_usage_pct,
        cpu_read_usage_pct,
        load_bytes,
        store_bytes,
        load_time_s,
        store_time_s,
        load_bps,
        store_bps,
        device_hits,
        host_hits,
        alloc_failures,
        evictions,
        l1_hot_mirrored_evictions,
        spill_ratio,
        inverted_capacity,
        diag_tone,
        diag_text,
    }
}

fn summarize_dp_sharing(
    current: &HashMap<String, Vec<PromSample>>,
    scope: &HashMap<String, Vec<PromSample>>,
) -> Option<DpSharingSnapshot> {
    let dp_count_from_metric = max_metric(current, "sm75_dp_island_count")
        .map(|v| v.round() as u64)
        .unwrap_or(0);
    let dp_count_from_info = first_sample_labels(current, "sm75_rt_info")
        .get("dp")
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| {
            first_sample_labels(current, "sm75_runtime_config_info")
                .get("dp")
                .and_then(|s| s.parse::<u64>().ok())
        })
        .unwrap_or(0);
    let dp_count = dp_count_from_metric.max(dp_count_from_info);
    let has_sharing_metric = current.contains_key("sm75_dp_kv_sharing_total")
        || current.contains_key("sm75_dp_router_routed_requests_total");
    if dp_count <= 1 && !has_sharing_metric {
        return None;
    }
    let healthy_islands = max_metric(current, "sm75_dp_island_healthy_count")
        .map(|v| v.round() as u64)
        .unwrap_or(dp_count);
    let routed_requests = sum_metric(scope, "sm75_dp_router_routed_requests_total")
        .unwrap_or(0.0)
        .max(0.0);
    let prefix_affinity_hits = sum_metric(scope, "sm75_dp_router_prefix_hits_total")
        .unwrap_or(0.0)
        .max(0.0);
    let overload_redirects = sum_metric(scope, "sm75_dp_router_overload_redirects_total")
        .unwrap_or(0.0)
        .max(0.0);
    let unhealthy_failovers = sum_metric(scope, "sm75_dp_router_unhealthy_failovers_total")
        .unwrap_or(0.0)
        .max(0.0);
    let affinity_hit_pct = if routed_requests > 0.0 {
        Some(((100.0 * prefix_affinity_hits) / routed_requests).clamp(0.0, 100.0))
    } else {
        None
    };
    let shared_l2_cross_island_tokens =
        sum_metric_label(scope, "sm75_dp_kv_sharing_total", "metric", "l2_hits")
            .unwrap_or(0.0)
            .max(0.0);
    let peer_p2p_tokens = sum_metric_label(scope, "sm75_dp_kv_sharing_total", "metric", "p2p_hits")
        .unwrap_or(0.0)
        .max(0.0);
    let peer_p2p_bytes =
        sum_metric_label(scope, "sm75_dp_kv_sharing_total", "metric", "p2p_bytes")
            .unwrap_or(0.0)
            .max(0.0);
    let peer_p2p_throttled = sum_metric_label(
        scope,
        "sm75_dp_kv_sharing_total",
        "metric",
        "p2p_pacing_waits",
    )
    .unwrap_or(0.0)
    .max(0.0);
    let peer_p2p_active = peer_p2p_tokens > 0.0 || peer_p2p_bytes > 0.0 || peer_p2p_throttled > 0.0;

    Some(DpSharingSnapshot {
        dp_count: dp_count.max(2),
        healthy_islands,
        routed_requests,
        prefix_affinity_hits,
        overload_redirects,
        unhealthy_failovers,
        affinity_hit_pct,
        shared_l2_cross_island_tokens,
        peer_p2p_tokens,
        peer_p2p_bytes_tx: peer_p2p_bytes,
        peer_p2p_bytes_rx: peer_p2p_bytes,
        peer_p2p_throttled,
        peer_p2p_active,
    })
}

fn first_sample_labels(
    map: &HashMap<String, Vec<PromSample>>,
    metric_name: &str,
) -> BTreeMap<String, String> {
    map.get(metric_name)
        .and_then(|v| v.first())
        .map(|s| s.labels.clone())
        .unwrap_or_default()
}

fn extract_model_name(map: &HashMap<String, Vec<PromSample>>) -> Option<String> {
    for name in [
        "vllm:num_requests_running",
        "sm75_rt_info",
        "vllm:cache_config_info",
    ] {
        if let Some(lbl) = map
            .get(name)
            .and_then(|v| v.first())
            .and_then(|s| s.labels.get("model_name"))
            .filter(|s| !s.is_empty())
        {
            return Some(lbl.clone());
        }
    }
    None
}

fn extract_sleep_state(map: &HashMap<String, Vec<PromSample>>) -> String {
    let Some(list) = vllm_entries(map, "engine_sleep_state") else {
        return "unknown".to_string();
    };
    let active: Vec<&str> = list
        .iter()
        .filter(|s| s.value >= 0.5)
        .filter_map(|s| s.labels.get("sleep_state").map(String::as_str))
        .collect();
    if active.contains(&"awake") {
        "awake".to_string()
    } else if !active.is_empty() {
        "sleeping".to_string()
    } else {
        "unknown".to_string()
    }
}

fn extract_pstate_mode(map: &HashMap<String, Vec<PromSample>>) -> String {
    let Some(list) = map.get("sm75_pstate_mode") else {
        return "unknown".to_string();
    };
    for s in list {
        if s.value >= 0.5 {
            if let Some(m) = s.labels.get("mode") {
                return m.clone();
            }
        }
    }
    "unknown".to_string()
}

fn extract_startup_stages(map: &HashMap<String, Vec<PromSample>>) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    if let Some(list) = map.get("sm75_startup_stage_seconds") {
        for s in list {
            if s.value.is_finite() {
                if let Some(stage) = s.labels.get("stage") {
                    out.insert(stage.clone(), s.value);
                }
            }
        }
    }
    out
}

fn parse_label_bool(labels: &BTreeMap<String, String>, key: &str) -> bool {
    labels
        .get(key)
        .map(|v| {
            let t = v.trim();
            t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on")
        })
        .unwrap_or(false)
}

fn extract_prefill_stages(
    current: &HashMap<String, Vec<PromSample>>,
    scope: &HashMap<String, Vec<PromSample>>,
) -> Option<PrefillStageTelemetry> {
    let has_any = current.contains_key("sm75_prefill_stage_seconds_total")
        || current.contains_key("sm75_prefill_last_step_ms")
        || current.contains_key("sm75_prefill_last_step_info")
        || scope.contains_key("sm75_prefill_stage_seconds_total");
    if !has_any {
        return None;
    }

    let mut raw_rows: Vec<(&'static str, &'static str, f64, f64)> =
        Vec::with_capacity(PREFILL_STAGE_LABELS.len());
    let mut window_total_secs = 0.0f64;
    let mut last_stage_sum_ms = 0.0f64;

    for &(stage_key, label) in PREFILL_STAGE_LABELS {
        let win_s = sum_metric_label(scope, "sm75_prefill_stage_seconds_total", "stage", stage_key)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0);
        let last_ms = sum_metric_label(current, "sm75_prefill_last_step_ms", "stage", stage_key)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0);
        window_total_secs += win_s;
        last_stage_sum_ms += last_ms;
        raw_rows.push((stage_key, label, win_s, last_ms));
    }

    let info = first_sample_labels(current, "sm75_prefill_last_step_info");
    let last_step_tokens = info
        .get("tokens")
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let last_step_max_vis = info
        .get("max_vis")
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let last_step_total_ms = info
        .get("total_ms")
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(last_stage_sum_ms);
    let last_step_tok_per_s = info
        .get("tok_per_s")
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or_else(|| {
            if last_step_total_ms > 0.0 && last_step_tokens > 0 {
                (last_step_tokens as f64) * 1000.0 / last_step_total_ms
            } else {
                0.0
            }
        });

    let fast_paths = PrefillFastPathStatus {
        hc_fp16_fused: parse_label_bool(&info, "hc_fp16_fused"),
        qsa_rev32k: parse_label_bool(&info, "qsa_rev32k"),
        split_index_qk: parse_label_bool(&info, "split_index_qk"),
        moe_gdn_strided: parse_label_bool(&info, "moe_gdn_strided"),
        async_ag_i32: parse_label_bool(&info, "async_ag_i32"),
        fp8_half_ring: parse_label_bool(&info, "fp8_half_ring"),
        sp4_l0_ple: parse_label_bool(&info, "sp4_l0_ple"),
        hc_int8_imma: parse_label_bool(&info, "hc_int8_imma"),
        prefill_ar_i8: parse_label_bool(&info, "prefill_ar_i8"),
        qsa_indexer_i8: parse_label_bool(&info, "qsa_indexer_i8"),
        moe_fp16_prescaled: parse_label_bool(&info, "moe_fp16_prescaled"),
    };

    let last_denom = if last_step_total_ms > 0.0 {
        last_step_total_ms
    } else {
        last_stage_sum_ms
    };
    let stages = raw_rows
        .into_iter()
        .map(|(stage_key, label, win_s, last_ms)| {
            let window_pct = if window_total_secs > 0.0 {
                ((win_s / window_total_secs) * 100.0).clamp(0.0, 100.0)
            } else {
                0.0
            };
            let last_step_pct = if last_denom > 0.0 {
                ((last_ms / last_denom) * 100.0).clamp(0.0, 100.0)
            } else {
                0.0
            };
            PrefillStageItem {
                stage: stage_key.to_string(),
                label: label.to_string(),
                window_secs: win_s,
                window_pct,
                last_step_ms: last_ms,
                last_step_pct,
            }
        })
        .collect();

    Some(PrefillStageTelemetry {
        last_step_tokens,
        last_step_max_vis,
        last_step_total_ms,
        last_step_tok_per_s,
        window_total_secs,
        fast_paths,
        stages,
    })
}

fn empty_monitor_snapshot(
    profile_id: Option<String>,
    window_secs: Option<u64>,
    window_label: String,
    now: i64,
) -> MonitorSnapshot {
    let mut latency_histograms = BTreeMap::new();
    for &name in LATENCY_HISTOGRAM_NAMES {
        latency_histograms.insert(
            name.to_string(),
            HistogramSnapshot {
                name: name.to_string(),
                unit: "s".to_string(),
                count: 0.0,
                sum: None,
                mean: None,
                p50: None,
                p90: None,
                p99: None,
                p50_overflow: false,
                p90_overflow: false,
                p99_overflow: false,
                buckets: Vec::new(),
            },
        );
    }
    let mut length_histograms = BTreeMap::new();
    for &name in LENGTH_HISTOGRAM_NAMES {
        length_histograms.insert(
            name.to_string(),
            HistogramSnapshot {
                name: name.to_string(),
                unit: "tokens".to_string(),
                count: 0.0,
                sum: None,
                mean: None,
                p50: None,
                p90: None,
                p99: None,
                p50_overflow: false,
                p90_overflow: false,
                p99_overflow: false,
                buckets: Vec::new(),
            },
        );
    }
    MonitorSnapshot {
        available: false,
        fresh: false,
        profile_id,
        model_name: None,
        sampled_at: None,
        server_now_ms: now,
        window_secs,
        window_label,
        coverage_secs: 0.0,
        point_count: 0,
        counter_reset_at: None,
        engine_sleep_state: "unknown".to_string(),
        pstate_mode: "unknown".to_string(),
        kpis: MonitorKpis {
            prefill_tps: None,
            prefill_mode: "idle".to_string(),
            prefill_at: None,
            prefill_avg: None,
            prefill_peak: None,
            decode_tps: None,
            decode_mode: "idle".to_string(),
            decode_at: None,
            decode_avg: None,
            decode_peak: None,
            single_decode_tps: None,
            running: 0.0,
            waiting: 0.0,
            completed_requests: None,
            preemptions: None,
            kv_usage_pct: None,
            prefix_hit_pct: None,
            cached_prompt_tokens: None,
            prompt_mean_tokens: None,
            gen_mean_tokens: None,
        },
        totals: CumulativeTotals {
            prompt_tokens: None,
            generation_tokens: None,
            total_tokens: None,
            cached_prompt_tokens: None,
            prefix_hit_pct: None,
            device_cached_tokens: None,
            host_cached_tokens: None,
            request_success: None,
            request_success_stop: None,
            request_success_length: None,
            request_success_abort: None,
            preemptions: None,
        },
        series: Vec::new(),
        kv_capacity: KvCapacitySnapshot {
            usage_pct: None,
            used_blocks: None,
            total_blocks: None,
            block_size: None,
            total_tokens: None,
            cache_dtype: None,
            prefix_caching: None,
            kv_offloading_size_label: None,
            device_cached_tokens: None,
            host_cached_tokens: None,
            prefix_queries: None,
            prefix_hits: None,
            ext_prefix_queries: None,
            ext_prefix_hits: None,
            pool3_saves: 0.0,
            pool3_restores: 0.0,
            pool3_evictions: 0.0,
            swa_ring: None,
        },
        cpu_offload: CpuOffloadSnapshot {
            enabled: false,
            cpu_bytes: None,
            used_bytes: None,
            cpu_tokens: None,
            cpu_chunks: None,
            gpu_tokens: None,
            gpu_usage_pct: None,
            cpu_usage_pct: None,
            cpu_write_usage_pct: None,
            cpu_read_usage_pct: None,
            load_bytes: None,
            store_bytes: None,
            load_time_s: None,
            store_time_s: None,
            load_bps: None,
            store_bps: None,
            device_hits: None,
            host_hits: None,
            alloc_failures: None,
            evictions: None,
            l1_hot_mirrored_evictions: None,
            spill_ratio: None,
            inverted_capacity: false,
            diag_tone: "info".to_string(),
            diag_text: "等待引擎指标".to_string(),
        },
        l2_state: None,
        pack_cache: None,
        spec_accounting: None,
        ssd_kv: None,
        dp_sharing: None,
        spec_decode: SpecDecodeSnapshot {
            available: false,
            drafts: None,
            draft_tokens: None,
            accepted_tokens: None,
            accept_rate_pct: None,
            mean_accept_length: None,
            positions: Vec::new(),
        },
        latency_histograms,
        length_histograms,
        runtime_info: BTreeMap::new(),
        runtime_config_info: BTreeMap::new(),
        startup_stages_secs: BTreeMap::new(),
        prefill_stages: None,
    }
}

fn summarize_l2_state(map: &HashMap<String, Vec<PromSample>>) -> Option<Value> {
    if !map.contains_key("sm75_l2_state_slots") && !map.contains_key("sm75_l2_state_ops_total") {
        return None;
    }
    Some(json!({
        "capacity": sum_metric_label(map, "sm75_l2_state_slots", "kind", "capacity"),
        "used": sum_metric_label(map, "sm75_l2_state_slots", "kind", "used"),
        "demote": sum_metric_label(map, "sm75_l2_state_ops_total", "op", "demote").unwrap_or(0.0),
        "zero_copy_demote": sum_metric_label(map, "sm75_l2_state_ops_total", "op", "zero_copy_demote").unwrap_or(0.0),
        "promote": sum_metric_label(map, "sm75_l2_state_ops_total", "op", "promote").unwrap_or(0.0),
        "hit": sum_metric_label(map, "sm75_l2_state_ops_total", "op", "hit").unwrap_or(0.0),
        "evict": sum_metric_label(map, "sm75_l2_state_ops_total", "op", "evict").unwrap_or(0.0),
    }))
}

fn summarize_pack_cache(map: &HashMap<String, Vec<PromSample>>) -> Option<Value> {
    let hit = sum_metric(map, "sm75_pack_cache_hit");
    let load_s = sum_metric(map, "sm75_pack_cache_load_seconds");
    let bytes = sum_metric(map, "sm75_pack_cache_bytes");
    if hit.is_none() && load_s.is_none() && bytes.is_none() {
        return None;
    }
    Some(json!({
        "hit": hit.unwrap_or(0.0) >= 1.0,
        "load_seconds": load_s.filter(|v| *v >= 0.0),
        "bytes": bytes.filter(|v| *v >= 0.0),
    }))
}

fn summarize_spec_accounting(map: &HashMap<String, Vec<PromSample>>) -> Option<Value> {
    if !map.contains_key("sm75_spec_accounting_tokens_total") {
        return None;
    }
    let proposed = sum_metric_label(map, "sm75_spec_accounting_tokens_total", "stage", "proposed")
        .unwrap_or(0.0);
    let accepted = sum_metric_label(map, "sm75_spec_accounting_tokens_total", "stage", "accepted")
        .unwrap_or(0.0);
    let delivered =
        sum_metric_label(map, "sm75_spec_accounting_tokens_total", "stage", "delivered")
            .unwrap_or(0.0);
    let verified = sum_metric_label(map, "sm75_spec_accounting_tokens_total", "stage", "verified")
        .unwrap_or(0.0);
    let accept_rate = if proposed > 0.0 {
        Some(((100.0 * accepted) / proposed).min(100.0))
    } else {
        None
    };
    Some(json!({
        "proposed": proposed,
        "accepted": accepted,
        "delivered": delivered,
        "verified": verified,
        "accept_rate": accept_rate,
    }))
}

fn summarize_ssd_kv(map: &HashMap<String, Vec<PromSample>>) -> Option<Value> {
    let has_any = SSD_KV_METRIC_NAMES.iter().any(|k| map.contains_key(*k))
        || SSD_CACHE_ALIAS_NAMES.iter().any(|k| map.contains_key(*k));
    if !has_any {
        return None;
    }
    let pick_sum = |primary: &str, alias: &str| {
        sum_metric(map, primary)
            .or_else(|| sum_metric(map, alias))
            .unwrap_or(0.0)
            .max(0.0)
    };
    let used = pick_sum("sm75_ssd_kv_used_bytes", "sm75_ssd_cache_used_bytes");
    let quota = pick_sum("sm75_ssd_kv_quota_bytes", "sm75_ssd_cache_quota_bytes");
    let restore_bytes = pick_sum(
        "sm75_ssd_kv_restore_bytes_total",
        "sm75_ssd_cache_restore_bytes_total",
    );
    let restore_mib = max_metric(map, "sm75_ssd_kv_restore_mib_per_s")
        .or_else(|| max_metric(map, "sm75_ssd_cache_restore_mib_per_s"))
        .unwrap_or(0.0)
        .max(0.0);
    let hit_tokens = pick_sum(
        "sm75_ssd_kv_hit_tokens_total",
        "sm75_ssd_cache_hit_tokens_total",
    );
    let skipped = pick_sum(
        "sm75_ssd_kv_skipped_quota_total",
        "sm75_ssd_cache_skipped_quota_total",
    );
    let defer_to = pick_sum(
        "sm75_ssd_kv_d2_defer_timeouts_total",
        "sm75_ssd_cache_d2_defer_timeouts_total",
    );
    let active = quota > 0.0
        || used > 0.0
        || restore_bytes > 0.0
        || restore_mib > 0.0
        || hit_tokens > 0.0
        || skipped > 0.0
        || defer_to > 0.0;
    let usage_pct = if quota > 0.0 {
        Some(((100.0 * used) / quota).min(100.0))
    } else {
        None
    };
    Some(json!({
        "active": active,
        "used_bytes": used,
        "quota_bytes": quota,
        "restore_bytes_total": restore_bytes,
        "restore_mib_per_s": restore_mib,
        "hit_tokens_total": hit_tokens,
        "skipped_quota_total": skipped,
        "d2_defer_timeouts_total": defer_to,
        "usage_pct": usage_pct,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_prom_with_all_histograms(mult: u64, prompt_toks: u64, gen_toks: u64) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "vllm:num_requests_running{{engine=\"0\",model_name=\"Qwen4-35B\"}} 1\n\
             vllm:num_requests_waiting{{engine=\"0\",model_name=\"Qwen4-35B\"}} 0\n\
             vllm:kv_cache_usage_perc{{engine=\"0\",model_name=\"Qwen4-35B\"}} 0.42\n\
             vllm:cache_config_info{{block_size=\"16\",cache_dtype=\"fp8\",enable_prefix_caching=\"True\",kv_cache_size_tokens=\"262144\",kv_offloading_size=\"16.0\",model_name=\"Qwen4-35B\",num_gpu_blocks=\"16384\"}} 1\n\
             vllm:kv_offload_config_info{{cpu_kv_cache_size_bytes=\"17179869184\",cpu_kv_cache_size_tokens=\"131072\",cpu_num_chunks=\"256\",engine=\"0\",model_name=\"Qwen4-35B\"}} 1\n\
             vllm:engine_sleep_state{{engine=\"0\",model_name=\"Qwen4-35B\",sleep_state=\"awake\"}} 1\n\
             vllm:prompt_tokens_total{{engine=\"0\",model_name=\"Qwen4-35B\"}} {prompt_toks}\n\
             vllm:prompt_tokens_cached_total{{engine=\"0\",model_name=\"Qwen4-35B\"}} {}\n\
             vllm:prompt_tokens_by_source_total{{engine=\"0\",model_name=\"Qwen4-35B\",source=\"local_compute\"}} {}\n\
             vllm:prompt_tokens_by_source_total{{engine=\"0\",model_name=\"Qwen4-35B\",source=\"local_cache_hit\"}} {}\n\
             vllm:prompt_tokens_cached_by_source_total{{engine=\"0\",model_name=\"Qwen4-35B\",source=\"device\"}} {}\n\
             vllm:prompt_tokens_cached_by_source_total{{engine=\"0\",model_name=\"Qwen4-35B\",source=\"host\"}} 0\n\
             vllm:generation_tokens_total{{engine=\"0\",model_name=\"Qwen4-35B\"}} {gen_toks}\n\
             vllm:request_success_total{{engine=\"0\",finished_reason=\"stop\",model_name=\"Qwen4-35B\"}} {}\n\
             vllm:spec_decode_num_drafts_total{{engine=\"0\",model_name=\"Qwen4-35B\"}} {}\n\
             vllm:spec_decode_num_draft_tokens_total{{engine=\"0\",model_name=\"Qwen4-35B\"}} {}\n\
             vllm:spec_decode_num_accepted_tokens_total{{engine=\"0\",model_name=\"Qwen4-35B\"}} {}\n\
             vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine=\"0\",model_name=\"Qwen4-35B\",position=\"0\"}} {}\n\
             vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine=\"0\",model_name=\"Qwen4-35B\",position=\"1\"}} {}\n\
             vllm:request_prefill_kv_computed_tokens_sum{{engine=\"0\",model_name=\"Qwen4-35B\"}} {}\n\
             sm75_runtime_config_info{{arch=\"qwen4\",tp=\"4\",dp=\"1\",debug_overrides=\"0\"}} 1\n",
            prompt_toks / 2,
            prompt_toks / 2,
            prompt_toks / 2,
            prompt_toks / 2,
            10 * mult,
            100 * mult,
            700 * mult,
            420 * mult,
            90 * mult,
            70 * mult,
            prompt_toks / 2,
        ));

        for &lat in LATENCY_HISTOGRAM_NAMES {
            s.push_str(&format!(
                "vllm:{lat}_bucket{{engine=\"0\",le=\"0.1\",model_name=\"Qwen4-35B\"}} {}\n\
                 vllm:{lat}_bucket{{engine=\"0\",le=\"0.25\",model_name=\"Qwen4-35B\"}} {}\n\
                 vllm:{lat}_bucket{{engine=\"0\",le=\"0.5\",model_name=\"Qwen4-35B\"}} {}\n\
                 vllm:{lat}_bucket{{engine=\"0\",le=\"1.0\",model_name=\"Qwen4-35B\"}} {}\n\
                 vllm:{lat}_bucket{{engine=\"0\",le=\"+Inf\",model_name=\"Qwen4-35B\"}} {}\n\
                 vllm:{lat}_sum{{engine=\"0\",model_name=\"Qwen4-35B\"}} {:.3}\n\
                 vllm:{lat}_count{{engine=\"0\",model_name=\"Qwen4-35B\"}} {}\n",
                10 * mult,
                30 * mult,
                80 * mult,
                95 * mult,
                100 * mult,
                36.5 * (mult as f64),
                100 * mult,
            ));
        }

        for &len_h in LENGTH_HISTOGRAM_NAMES {
            s.push_str(&format!(
                "vllm:{len_h}_bucket{{engine=\"0\",le=\"64.0\",model_name=\"Qwen4-35B\"}} {}\n\
                 vllm:{len_h}_bucket{{engine=\"0\",le=\"256.0\",model_name=\"Qwen4-35B\"}} {}\n\
                 vllm:{len_h}_bucket{{engine=\"0\",le=\"1024.0\",model_name=\"Qwen4-35B\"}} {}\n\
                 vllm:{len_h}_bucket{{engine=\"0\",le=\"+Inf\",model_name=\"Qwen4-35B\"}} {}\n\
                 vllm:{len_h}_sum{{engine=\"0\",model_name=\"Qwen4-35B\"}} {:.1}\n\
                 vllm:{len_h}_count{{engine=\"0\",model_name=\"Qwen4-35B\"}} {}\n",
                20 * mult,
                60 * mult,
                95 * mult,
                100 * mult,
                32000.0 * (mult as f64),
                100 * mult,
            ));
        }

        s
    }

    #[test]
    fn test_parse_prom_special_floats_and_inf_buckets() {
        let text = "\
            test_inf +Inf\n\
            test_neg_inf -Inf\n\
            test_nan NaN\n\
            vllm:time_to_first_token_seconds_bucket{le=\"0.1\"} 10\n\
            vllm:time_to_first_token_seconds_bucket{le=\"+Inf\"} 25\n";
        let parsed = parse_prometheus(text);
        assert_eq!(parsed["test_inf"][0].value, f64::INFINITY);
        assert_eq!(parsed["test_neg_inf"][0].value, f64::NEG_INFINITY);
        assert!(parsed["test_nan"][0].value.is_nan());

        let hist = build_histogram(&parsed, "time_to_first_token_seconds", "s");
        assert_eq!(hist.count, 25.0);
        assert_eq!(hist.buckets.len(), 2);
        assert_eq!(hist.buckets[1].le, "+Inf");
        assert_eq!(hist.buckets[1].upper, None);
        assert_eq!(hist.buckets[1].count, 15.0);
        assert_eq!(hist.buckets[1].cumulative, 25.0);
    }

    #[test]
    fn test_all_7_latency_and_2_length_histograms_quantiles_and_windowed_delta() {
        let store = TelemetryStore::new();
        let base_ts = 1_700_000_000_000i64;

        let prom1 = sample_prom_with_all_histograms(1, 4000, 500);
        let prom2 = sample_prom_with_all_histograms(3, 12000, 1500);

        store.observe("qwen4-test", &prom1, base_ts).expect("obs1");
        store
            .observe("qwen4-test", &prom2, base_ts + 2_000)
            .expect("obs2");

        // Cumulative snapshot ("all")
        let cum = store.compute_window_snapshot_at(Some("qwen4-test"), None, base_ts + 3_000);
        assert!(cum.available);
        assert!(cum.fresh);
        assert_eq!(cum.window_label, "all");
        assert_eq!(cum.latency_histograms.len(), 7);
        assert_eq!(cum.length_histograms.len(), 2);

        for &lat in LATENCY_HISTOGRAM_NAMES {
            let h = cum
                .latency_histograms
                .get(lat)
                .unwrap_or_else(|| panic!("missing latency histogram {lat}"));
            assert_eq!(h.count, 300.0);
            assert!((h.mean.unwrap() - 0.365).abs() < 1e-6);
            assert!((h.p50.unwrap() - 0.35).abs() < 1e-6);
            assert!((h.p90.unwrap() - (0.5 + 0.5 * (10.0 / 15.0))).abs() < 1e-6);
            assert!((h.p99.unwrap() - 1.0).abs() < 1e-6);
            assert!(!h.p50_overflow);
            assert!(!h.p90_overflow);
            assert!(h.p99_overflow);
        }

        for &lh in LENGTH_HISTOGRAM_NAMES {
            let h = cum
                .length_histograms
                .get(lh)
                .unwrap_or_else(|| panic!("missing length histogram {lh}"));
            assert_eq!(h.count, 300.0);
            assert!((h.mean.unwrap() - 320.0).abs() < 1e-6);
            // rank 150 in (64, 256] spanning [60..180]: 64 + 192 * (90/120) = 208
            assert!((h.p50.unwrap() - 208.0).abs() < 1e-6);
            // rank 270 in (256, 1024] spanning [180..285]: 256 + 768 * (90/105)
            assert!((h.p90.unwrap() - (256.0 + 768.0 * (90.0 / 105.0))).abs() < 1e-6);
            assert!(h.p99_overflow);
            assert!((h.p99.unwrap() - 1024.0).abs() < 1e-6);
        }

        // Windowed delta snapshot (60s -> delta between mult=1 and mult=3 => mult=2)
        let win = store.compute_window_snapshot_at(Some("qwen4-test"), Some(60), base_ts + 3_000);
        assert_eq!(win.window_label, "60s");
        let ttft_win = &win.latency_histograms["time_to_first_token_seconds"];
        assert_eq!(ttft_win.count, 200.0);
        assert!((ttft_win.p50.unwrap() - 0.35).abs() < 1e-6);
        assert!(ttft_win.p99_overflow);

        // Spec decode stats & CPU offload inversion diagnostic
        assert!(win.spec_decode.available);
        assert!((win.spec_decode.accept_rate_pct.unwrap() - 60.0).abs() < 1e-6);
        assert!((win.spec_decode.mean_accept_length.unwrap() - 5.2).abs() < 1e-6);
        assert_eq!(win.spec_decode.positions.len(), 2);
        assert!((win.spec_decode.positions[0].rate_pct.unwrap() - 90.0).abs() < 1e-6);
        assert!((win.spec_decode.positions[1].rate_pct.unwrap() - 70.0).abs() < 1e-6);

        assert!(win.cpu_offload.enabled);
        assert!(win.cpu_offload.inverted_capacity);
        assert_eq!(win.cpu_offload.diag_tone, "warn");
        assert_eq!(
            win.runtime_config_info.get("debug_overrides").map(String::as_str),
            Some("0")
        );

        // Scheme A live summary
        let live = store.live_summary_for(Some("qwen4-test"), base_ts + 3_000);
        assert!(live.fresh);
        assert_eq!(live.prefill_mode, "live");
        assert_eq!(live.decode_mode, "live");
        assert!(live.prefill.unwrap() > 0.0);
        assert!(live.decode.unwrap() > 0.0);
    }

    #[test]
    fn test_disk_persistence_and_reload() {
        let dir = std::env::temp_dir().join(format!(
            "sm75-telemetry-persist-{}",
            uuid::Uuid::new_v4()
        ));
        let now = now_ms();
        {
            let store = TelemetryStore::with_data_dir(dir.clone());
            let prom1 = sample_prom_with_all_histograms(1, 1000, 100);
            let prom2 = sample_prom_with_all_histograms(2, 3000, 300);
            store.observe("persist-p1", &prom1, now - 4_000).unwrap();
            store.observe("persist-p1", &prom2, now - 2_000).unwrap();
            store.flush_profile("persist-p1");
        }
        {
            let reloaded = TelemetryStore::with_data_dir(dir.clone());
            let snap = reloaded.compute_window_snapshot_at(Some("persist-p1"), None, now);
            assert!(snap.available);
            assert_eq!(snap.point_count, 2);
            assert_eq!(
                snap.latency_histograms["time_to_first_token_seconds"].count,
                200.0
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_counter_reset_notice_expires_after_ttl() {
        let store = TelemetryStore::new();
        let base_ts = 1_700_000_000_000i64;
        let pid = "reset-ttl";

        store
            .observe(pid, &sample_prom_with_all_histograms(5, 10_000, 1_000), base_ts)
            .unwrap();
        // Counter drops -> triggers reset at base_ts + 2_000.
        let reset_ts = base_ts + 2_000;
        store
            .observe(pid, &sample_prom_with_all_histograms(1, 2_000, 200), reset_ts)
            .unwrap();

        // Advance 48s without resetting (still <= 60s TTL).
        let mid_ts = reset_ts + 48_000;
        store
            .observe(pid, &sample_prom_with_all_histograms(2, 4_000, 400), mid_ts)
            .unwrap();

        // Visible for 60s and cumulative ("all") snapshots within TTL.
        let snap_60 = store.compute_window_snapshot_at(Some(pid), Some(60), mid_ts);
        assert_eq!(snap_60.counter_reset_at, Some(reset_ts));
        let snap_all = store.compute_window_snapshot_at(Some(pid), None, mid_ts);
        assert_eq!(snap_all.counter_reset_at, Some(reset_ts));

        // Hidden for narrower 30s window since reset_ts < end.t - 30_000.
        let snap_30 = store.compute_window_snapshot_at(Some(pid), Some(30), mid_ts);
        assert_eq!(snap_30.counter_reset_at, None);

        // Still visible at exact TTL boundary (+60_000ms), hidden at +60_001ms.
        let snap_boundary = store.compute_window_snapshot_at(
            Some(pid),
            Some(60),
            reset_ts + COUNTER_RESET_NOTICE_TTL_MS,
        );
        assert_eq!(snap_boundary.counter_reset_at, Some(reset_ts));
        let snap_expired = store.compute_window_snapshot_at(
            Some(pid),
            Some(60),
            reset_ts + COUNTER_RESET_NOTICE_TTL_MS + 1,
        );
        assert_eq!(snap_expired.counter_reset_at, None);
        let snap_expired_all = store.compute_window_snapshot_at(
            Some(pid),
            None,
            reset_ts + COUNTER_RESET_NOTICE_TTL_MS + 1,
        );
        assert_eq!(snap_expired_all.counter_reset_at, None);

        // Next observe past TTL clears stored counter_reset_at directly.
        let after_ttl_ts = reset_ts + COUNTER_RESET_NOTICE_TTL_MS + 2_000;
        store
            .observe(pid, &sample_prom_with_all_histograms(3, 6_000, 600), after_ttl_ts)
            .unwrap();
        let snap_cleared = store.compute_window_snapshot_at(Some(pid), None, after_ttl_ts);
        assert_eq!(snap_cleared.counter_reset_at, None);
    }

    #[test]
    fn test_backward_bucket_anchor_never_zeroes_buckets() {
        let store = TelemetryStore::new();
        let base_ts = 1_700_000_000_000i64;
        let pid = "bucket-anchor";

        // 36 ticks at 2s cadence (0s..=70s). 15s anchors sit at 0s, 16s, 32s, 48s, 64s plus end (70s).
        // Ticks at 66s and 68s have their _bucket metrics stripped by prune_bucket_anchors.
        for i in 0..36i64 {
            let mult = (i + 1) as u64;
            let prom = sample_prom_with_all_histograms(mult, 4_000 * mult, 500 * mult);
            store.observe(pid, &prom, base_ts + i * 2_000).unwrap();
        }

        // Request a 4s window -> start_idx is at 66s (after the last 15s anchor at 64s!).
        // Backward-first anchor search must pick 64s rather than falling forward onto end (70s),
        // and align _bucket/_sum/_count to the same [64s..70s] span so mean is never skewed.
        let now = base_ts + 70_000;
        let snap = store.compute_window_snapshot_at(Some(pid), Some(4), now);
        let ttft = &snap.latency_histograms["time_to_first_token_seconds"];
        assert!(ttft.count > 0.0, "buckets must not be zeroed by picking end as base");
        assert_eq!(ttft.count, 300.0);
        assert!((ttft.mean.expect("mean present") - 0.365).abs() < 1e-6);
        assert!((ttft.p50.expect("p50 present") - 0.35).abs() < 1e-6);
        assert!(ttft.buckets.iter().any(|b| b.count > 0.0));
    }

    #[test]
    fn test_per_tick_latency_suppressed_across_long_unmarked_gap() {
        let store = TelemetryStore::new();
        let base_ts = 1_700_000_000_000i64;
        let pid = "latency-long-gap";

        // Tick 0: baseline
        store
            .observe(pid, &sample_prom_with_all_histograms(1, 4_000, 500), base_ts)
            .unwrap();

        // Tick 1: >15s pause without mark_miss -> must NOT compute per-tick latency P50
        let after_pause_ts = base_ts + CONTIGUOUS_MAX_GAP_MS + 1;
        store
            .observe(
                pid,
                &sample_prom_with_all_histograms(2, 8_000, 1_000),
                after_pause_ts,
            )
            .unwrap();

        // Tick 2: normal 2s contiguous tick after pause -> computes 350ms P50 cleanly
        let next_ts = after_pause_ts + 2_000;
        store
            .observe(
                pid,
                &sample_prom_with_all_histograms(3, 12_000, 1_500),
                next_ts,
            )
            .unwrap();

        let snap = store.compute_window_snapshot_at(Some(pid), None, next_ts);
        assert_eq!(snap.series.len(), 3);

        assert!(!snap.series[1].gap);
        assert_eq!(snap.series[1].ttft_p50_ms, None);
        assert_eq!(snap.series[1].itl_p50_ms, None);
        assert_eq!(snap.series[1].tpot_p50_ms, None);

        assert!((snap.series[2].ttft_p50_ms.unwrap() - 350.0).abs() < 1e-6);
        assert!((snap.series[2].itl_p50_ms.unwrap() - 350.0).abs() < 1e-6);
        assert!((snap.series[2].tpot_p50_ms.unwrap() - 350.0).abs() < 1e-6);
    }

    #[test]
    fn test_per_tick_latency_p50_curves_and_prune_survival() {
        let store = TelemetryStore::new();
        let base_ts = 1_700_000_000_000i64;
        let pid = "latency-curves";

        let make_prom = |ttft_cnt: u64,
                         ttft_sum: f64,
                         itl_b01: u64,
                         itl_b02: u64,
                         itl_b05: u64,
                         itl_sum: f64,
                         tpot_cnt: u64,
                         tpot_sum: f64,
                         use_legacy_tpot: bool| {
            let tpot_name = if use_legacy_tpot {
                "time_per_output_token_seconds"
            } else {
                "request_time_per_output_token_seconds"
            };
            format!(
                "vllm:num_requests_running{{model_name=\"Qwen4-35B\"}} 1\n\
                 vllm:num_requests_waiting{{model_name=\"Qwen4-35B\"}} 0\n\
                 vllm:prompt_tokens_total{{model_name=\"Qwen4-35B\"}} 100\n\
                 vllm:generation_tokens_total{{model_name=\"Qwen4-35B\"}} 10\n\
                 vllm:time_to_first_token_seconds_bucket{{le=\"0.1\"}} 0\n\
                 vllm:time_to_first_token_seconds_bucket{{le=\"0.25\"}} {ttft_cnt}\n\
                 vllm:time_to_first_token_seconds_bucket{{le=\"+Inf\"}} {ttft_cnt}\n\
                 vllm:time_to_first_token_seconds_count {ttft_cnt}\n\
                 vllm:time_to_first_token_seconds_sum {ttft_sum:.6}\n\
                 vllm:inter_token_latency_seconds_bucket{{le=\"0.01\"}} {itl_b01}\n\
                 vllm:inter_token_latency_seconds_bucket{{le=\"0.02\"}} {itl_b02}\n\
                 vllm:inter_token_latency_seconds_bucket{{le=\"0.05\"}} {itl_b05}\n\
                 vllm:inter_token_latency_seconds_bucket{{le=\"+Inf\"}} {itl_b05}\n\
                 vllm:inter_token_latency_seconds_count {itl_b05}\n\
                 vllm:inter_token_latency_seconds_sum {itl_sum:.6}\n\
                 vllm:{tpot_name}_bucket{{le=\"0.05\"}} {tpot_cnt}\n\
                 vllm:{tpot_name}_bucket{{le=\"+Inf\"}} {tpot_cnt}\n\
                 vllm:{tpot_name}_count {tpot_cnt}\n\
                 vllm:{tpot_name}_sum {tpot_sum:.6}\n"
            )
        };

        // Tick 0: baseline (all zeros -> None on first row)
        let p0 = make_prom(0, 0.0, 0, 0, 0, 0.0, 0, 0.0, false);
        store.observe(pid, &p0, base_ts).unwrap();

        // Tick 1 (+2s): exact single-sample TTFT (145ms) & TPOT (18ms via legacy alias),
        // multi-sample ITL (10 samples: rank 5 in (0.01, 0.02] spanning [2..6] => 17.5ms).
        // Token totals are unchanged so prefill/decode rates stay 0.0.
        let p1 = make_prom(1, 0.145, 2, 6, 10, 0.20, 1, 0.018, true);
        store.observe(pid, &p1, base_ts + 2_000).unwrap();

        // Tick 2 (+4s): idle tick -> None
        store.observe(pid, &p1, base_ts + 4_000).unwrap();

        // Tick 3 (+6s): gap tick -> must emit None even though counters increase
        store.mark_miss(pid);
        let p3 = make_prom(2, 0.400, 4, 12, 20, 0.40, 2, 0.040, false);
        store.observe(pid, &p3, base_ts + 6_000).unwrap();

        // Push 250 idle ticks (500s) to trigger prune_stored_rows (>240 rows, >90s old).
        let mut last_ts = base_ts + 6_000;
        for _ in 0..250 {
            last_ts += 2_000;
            store.observe(pid, &p3, last_ts).unwrap();
        }

        let snap = store.compute_window_snapshot_at(Some(pid), None, last_ts);
        let first_pt = &snap.series[0];
        assert_eq!(first_pt.ttft_p50_ms, None);
        assert_eq!(first_pt.itl_p50_ms, None);
        assert_eq!(first_pt.tpot_p50_ms, None);

        // Sparse latency point at base_ts + 2_000 MUST survive prune_stored_rows past 90s!
        let active_pt = snap
            .series
            .iter()
            .find(|pt| pt.ts == base_ts + 2_000)
            .expect("sparse latency marker must survive prune_stored_rows");
        assert!((active_pt.ttft_p50_ms.unwrap() - 145.0).abs() < 1e-6);
        assert!((active_pt.itl_p50_ms.unwrap() - 17.5).abs() < 1e-6);
        assert!((active_pt.tpot_p50_ms.unwrap() - 18.0).abs() < 1e-6);

        // Gap row emits None for all three latency curves.
        let gap_pt = snap
            .series
            .iter()
            .find(|pt| pt.ts == base_ts + 6_000)
            .expect("gap row preserved");
        assert!(gap_pt.gap);
        assert_eq!(gap_pt.ttft_p50_ms, None);
        assert_eq!(gap_pt.itl_p50_ms, None);
        assert_eq!(gap_pt.tpot_p50_ms, None);

        // Pre-upgrade StoredRow read-time fallback: None stored fields fall back to (d_sum/d_count)*1000.
        let legacy_rows = vec![
            StoredRow {
                t: base_ts,
                gap: false,
                prefill: None,
                decode: None,
                kv: None,
                running: Some(1.0),
                waiting: Some(0.0),
                cache_hit: None,
                ttft_p50_ms: None,
                itl_p50_ms: None,
                tpot_p50_ms: None,
                m: compact_metrics(&parse_prometheus(&p0)),
            },
            StoredRow {
                t: base_ts + 2_000,
                gap: false,
                prefill: None,
                decode: None,
                kv: None,
                running: Some(1.0),
                waiting: Some(0.0),
                cache_hit: None,
                ttft_p50_ms: None,
                itl_p50_ms: None,
                tpot_p50_ms: None,
                m: compact_metrics(&parse_prometheus(&p1)),
            },
        ];
        let legacy_series = build_monitor_series(&legacy_rows);
        assert!((legacy_series[1].ttft_p50_ms.unwrap() - 145.0).abs() < 1e-6);
        assert!((legacy_series[1].itl_p50_ms.unwrap() - 20.0).abs() < 1e-6);
        assert!((legacy_series[1].tpot_p50_ms.unwrap() - 18.0).abs() < 1e-6);
    }

    #[test]
    fn test_prefix_hit_window_consistency_and_cumulative_totals() {
        let store = TelemetryStore::new();
        let base_ts = 1_700_000_000_000i64;
        let pid = "prefix-window";

        let make_prefix_prom = |prompt: u64, cached: u64, device: u64, host: u64| {
            format!(
                "vllm:num_requests_running{{model_name=\"Qwen4-35B\"}} 1\n\
                 vllm:num_requests_waiting{{model_name=\"Qwen4-35B\"}} 0\n\
                 vllm:prompt_tokens_total{{model_name=\"Qwen4-35B\"}} {prompt}\n\
                 vllm:prompt_tokens_cached_total{{model_name=\"Qwen4-35B\"}} {cached}\n\
                 vllm:prompt_tokens_cached_by_source_total{{model_name=\"Qwen4-35B\",source=\"device\"}} {device}\n\
                 vllm:prompt_tokens_cached_by_source_total{{model_name=\"Qwen4-35B\",source=\"host\"}} {host}\n\
                 vllm:generation_tokens_total{{model_name=\"Qwen4-35B\"}} 100\n"
            )
        };

        // Historical high-hit traffic (90% cumulative: 900/1000, device=700, host=200)
        let p0 = make_prefix_prom(1_000, 900, 700, 200);
        store.observe(pid, &p0, base_ts).unwrap();
        store.observe(pid, &p0, base_ts + 100_000).unwrap();

        // Recent traffic inside 60s window: +1000 prompt, +200 cached (20% window hit), +150 device, +50 host
        // Cumulative is now 1100/2000 = 55%, device=850, host=250.
        let p1 = make_prefix_prom(2_000, 1_100, 850, 250);
        store.observe(pid, &p1, base_ts + 120_000).unwrap();

        let snap_all = store.compute_window_snapshot_at(Some(pid), None, base_ts + 120_000);
        assert!((snap_all.kpis.prefix_hit_pct.unwrap() - 55.0).abs() < 1e-6);
        assert!((snap_all.totals.prefix_hit_pct.unwrap() - 55.0).abs() < 1e-6);
        assert_eq!(snap_all.totals.device_cached_tokens, Some(850.0));
        assert_eq!(snap_all.totals.host_cached_tokens, Some(250.0));

        let snap_60 = store.compute_window_snapshot_at(Some(pid), Some(60), base_ts + 120_000);
        assert!((snap_60.kpis.prefix_hit_pct.unwrap() - 20.0).abs() < 1e-6);
        assert_eq!(snap_60.kv_capacity.device_cached_tokens, Some(150.0));
        assert_eq!(snap_60.kv_capacity.host_cached_tokens, Some(50.0));
        // Totals remain strictly cumulative all-time even on windowed snapshots.
        assert!((snap_60.totals.prefix_hit_pct.unwrap() - 55.0).abs() < 1e-6);
        assert_eq!(snap_60.totals.device_cached_tokens, Some(850.0));
        assert_eq!(snap_60.totals.host_cached_tokens, Some(250.0));

        // Zero-delta 300s window after >15s gap: Scheme A falls back to cumulative 90%,
        // but windowed kpis.prefix_hit_pct MUST remain None (never leak Scheme A into window!).
        let store2 = TelemetryStore::new();
        let pid2 = "prefix-no-leak";
        store2.observe(pid2, &p0, base_ts).unwrap();
        store2.observe(pid2, &p0, base_ts + 60_000).unwrap();
        let snap_300 = store2.compute_window_snapshot_at(Some(pid2), Some(300), base_ts + 60_000);
        assert_eq!(snap_300.kpis.prefix_hit_pct, None);
        assert!((snap_300.totals.prefix_hit_pct.unwrap() - 90.0).abs() < 1e-6);
        assert_eq!(snap_300.totals.device_cached_tokens, Some(700.0));
        assert_eq!(snap_300.totals.host_cached_tokens, Some(200.0));
    }

    #[test]
    fn test_prefill_stage_telemetry_window_delta_and_camel_case_json() {
        let store = TelemetryStore::new();
        let base_ts = 1_700_000_000_000i64;
        let pid = "prefill-stages";

        // 1. Without prefill stage metrics, prefill_stages is None and omitted from JSON.
        let prom_none = sample_prom_with_all_histograms(1, 1000, 100);
        store.observe(pid, &prom_none, base_ts).unwrap();
        let snap_none = store.compute_window_snapshot_at(Some(pid), None, base_ts);
        assert!(snap_none.prefill_stages.is_none());
        let json_none = serde_json::to_value(&snap_none).unwrap();
        assert!(json_none.get("prefillStages").is_none());

        // 2. Scrape 1 + Scrape 2 with beta9 prefill stage metrics -> verify cumulative and 60s window deltas.
        let build_prom = |mult: f64, last_toks: u64, last_vis: u64, last_total_ms: f64, ring: u8| {
            let mut s = sample_prom_with_all_histograms(mult as u64, (4000.0 * mult) as u64, (500.0 * mult) as u64);
            let vals = [0.05, 0.10, 0.40, 0.15, 0.30, 0.00, 0.70, 0.20, 0.10]; // sum = 2.00s per mult
            let last_vals = [10.0, 20.0, 80.0, 30.0, 60.0, 0.0, 140.0, 40.0, 20.0]; // sum = 400.0ms
            for (idx, &(stage, _)) in PREFILL_STAGE_LABELS.iter().enumerate() {
                s.push_str(&format!(
                    "sm75_prefill_stage_seconds_total{{engine=\"0\",model_name=\"Qwen4-35B\",stage=\"{stage}\"}} {:.6}\n\
                     sm75_prefill_last_step_ms{{engine=\"0\",model_name=\"Qwen4-35B\",stage=\"{stage}\"}} {:.3}\n",
                    vals[idx] * mult,
                    last_vals[idx],
                ));
            }
            let tps = (last_toks as f64) * 1000.0 / last_total_ms;
            s.push_str(&format!(
                "sm75_prefill_last_step_info{{engine=\"0\",model_name=\"Qwen4-35B\",tokens=\"{last_toks}\",max_vis=\"{last_vis}\",total_ms=\"{last_total_ms:.3}\",tok_per_s=\"{tps:.2}\",hc_fp16_fused=\"1\",qsa_rev32k=\"1\",split_index_qk=\"1\",moe_gdn_strided=\"1\",async_ag_i32=\"1\",fp8_half_ring=\"{ring}\",sp4_l0_ple=\"1\"}} 1\n"
            ));
            s
        };

        let store2 = TelemetryStore::new();
        store2
            .observe(pid, &build_prom(1.0, 4096, 32768, 400.0, 0), base_ts)
            .unwrap();
        store2
            .observe(pid, &build_prom(3.0, 8192, 65536, 400.0, 1), base_ts + 4_000)
            .unwrap();

        let snap_all = store2.compute_window_snapshot_at(Some(pid), None, base_ts + 5_000);
        let ps_all = snap_all
            .prefill_stages
            .as_ref()
            .expect("prefill_stages must be populated");
        assert_eq!(ps_all.last_step_tokens, 8192);
        assert_eq!(ps_all.last_step_max_vis, 65536);
        assert!((ps_all.last_step_total_ms - 400.0).abs() < 1e-6);
        assert!((ps_all.last_step_tok_per_s - 20480.0).abs() < 1e-3);
        assert!((ps_all.window_total_secs - 6.0).abs() < 1e-6);
        assert!(ps_all.fast_paths.hc_fp16_fused);
        assert!(ps_all.fast_paths.fp8_half_ring);
        assert!(ps_all.fast_paths.sp4_l0_ple);
        assert_eq!(ps_all.stages.len(), 9);
        assert_eq!(ps_all.stages[0].stage, "embed_ple");
        assert_eq!(ps_all.stages[0].label, "词嵌入与 PLE");
        assert_eq!(ps_all.stages[2].stage, "gdn");
        assert_eq!(ps_all.stages[2].label, "线性注意力 GDN");
        assert!((ps_all.stages[2].window_secs - 1.2).abs() < 1e-6);
        assert!((ps_all.stages[2].window_pct - 20.0).abs() < 1e-6);
        assert!((ps_all.stages[2].last_step_ms - 80.0).abs() < 1e-6);
        assert!((ps_all.stages[2].last_step_pct - 20.0).abs() < 1e-6);
        assert_eq!(ps_all.stages[8].stage, "lm_head");
        assert_eq!(ps_all.stages[8].label, "输出层 LM Head");

        // 60s window delta: mult 1.0 -> 3.0 => delta 2.0 => window_total_secs = 4.0s (gdn = 0.8s)
        let snap_60 = store2.compute_window_snapshot_at(Some(pid), Some(60), base_ts + 5_000);
        let ps_60 = snap_60.prefill_stages.as_ref().unwrap();
        assert!((ps_60.window_total_secs - 4.0).abs() < 1e-6);
        assert!((ps_60.stages[2].window_secs - 0.8).abs() < 1e-6);
        assert!((ps_60.stages[2].window_pct - 20.0).abs() < 1e-6);

        // Verify exact camelCase JSON contract for frontend consumers.
        let j = serde_json::to_value(&snap_60).unwrap();
        let pj = &j["prefillStages"];
        assert_eq!(pj["lastStepTokens"], json!(8192));
        assert_eq!(pj["lastStepMaxVis"], json!(65536));
        assert_eq!(pj["fastPaths"]["hcFp16Fused"], json!(true));
        assert_eq!(pj["fastPaths"]["qsaRev32k"], json!(true));
        assert_eq!(pj["fastPaths"]["splitIndexQk"], json!(true));
        assert_eq!(pj["fastPaths"]["moeGdnStrided"], json!(true));
        assert_eq!(pj["fastPaths"]["asyncAgI32"], json!(true));
        assert_eq!(pj["fastPaths"]["fp8HalfRing"], json!(true));
        assert_eq!(pj["fastPaths"]["sp4L0Ple"], json!(true));
        assert_eq!(pj["stages"][0]["stage"], json!("embed_ple"));
        assert_eq!(pj["stages"][0]["label"], json!("词嵌入与 PLE"));

        // Counter reset detection covers sm75_prefill_stage_seconds_total drops.
        let prev_map = compact_metrics(&parse_prometheus(&build_prom(3.0, 8192, 65536, 400.0, 1)));
        assert!(!detect_counter_reset(&prev_map, &prev_map));
        let reset_prom = format!(
            "{}sm75_prefill_stage_seconds_total{{engine=\"0\",model_name=\"Qwen4-35B\",stage=\"gdn\"}} 0.100000\n",
            sample_prom_with_all_histograms(3, 12000, 1500)
        );
        let cur_reset_map = compact_metrics(&parse_prometheus(&reset_prom));
        assert!(detect_counter_reset(&cur_reset_map, &prev_map));
    }

    #[test]
    fn test_beta12_1_anti_spike_dt_floor_phase_floor_and_recent_priority() {
        let store = TelemetryStore::new();
        let pid = "qwen4-beta12-1-antispike";
        let base_ts = 1_700_200_000_000i64;

        let make_prom = |prompt_toks: u64,
                         gen_toks: u64,
                         prefill_comp_sum: f64,
                         prefill_time_sum: f64,
                         gen_sum: f64,
                         decode_time_sum: f64,
                         gauge_dec: f64,
                         gauge_mode: &str| {
            format!(
                "vllm:num_requests_running{{engine=\"0\",model_name=\"Qwen4-35B\"}} 1\n\
                 vllm:num_requests_waiting{{engine=\"0\",model_name=\"Qwen4-35B\"}} 0\n\
                 vllm:kv_cache_usage_perc{{engine=\"0\",model_name=\"Qwen4-35B\"}} 0.15\n\
                 vllm:prompt_tokens_total{{engine=\"0\",model_name=\"Qwen4-35B\"}} {prompt_toks}\n\
                 vllm:prompt_tokens_by_source_total{{engine=\"0\",model_name=\"Qwen4-35B\",source=\"local_compute\"}} {prompt_toks}\n\
                 vllm:generation_tokens_total{{engine=\"0\",model_name=\"Qwen4-35B\"}} {gen_toks}\n\
                 vllm:request_prefill_kv_computed_tokens_sum{{engine=\"0\",model_name=\"Qwen4-35B\"}} {prefill_comp_sum:.3}\n\
                 vllm:request_prefill_time_seconds_sum{{engine=\"0\",model_name=\"Qwen4-35B\"}} {prefill_time_sum:.6}\n\
                 vllm:request_generation_tokens_sum{{engine=\"0\",model_name=\"Qwen4-35B\"}} {gen_sum:.3}\n\
                 vllm:request_decode_time_seconds_sum{{engine=\"0\",model_name=\"Qwen4-35B\"}} {decode_time_sum:.6}\n\
                 sm75_decode_tok_per_s{{engine=\"0\",mode=\"{gauge_mode}\",model_name=\"Qwen4-35B\"}} {gauge_dec:.3}\n"
            )
        };

        // 1. Sub-250ms burst catch-up scrape (dt = 10ms) + sub-50ms completed_phase_rate (0.5ms)
        //    must NEVER produce bogus 4557/20748 tok/s spikes, and stale mode="recent" gauge must not inject into StoredRow.decode.
        store
            .observe(
                pid,
                &make_prom(1000, 100, 1000.0, 0.200, 100.0, 1.000, 4557.4, "recent"),
                base_ts,
            )
            .unwrap();
        let burst_tick = store
            .observe(
                pid,
                &make_prom(3043, 150, 3043.0, 0.205, 102.0, 1.0005, 4557.4, "recent"),
                base_ts + 10, // 10 ms < MIN_RATE_SAMPLE_DT_SECS (250 ms)
            )
            .unwrap();
        assert!(
            burst_tick["windowDecode"].is_null(),
            "sub-250ms burst tick must skip delta_decode and not inject recent gauge: {burst_tick}"
        );
        assert!(
            burst_tick["windowPrefill"].is_null(),
            "sub-250ms burst tick must skip delta_prefill: {burst_tick}"
        );

        // 2. Normal 1s interval with valid live decode (105 tok/s) AND valid phase rates:
        //    Prefill prefers actual p_phase (2043 / 0.2822 ≈ 7239.5 tok/s) over wall-clock delta;
        //    Decode recent hold prefers live rate (105 tok/s) over a higher phase rate (300 tok/s).
        store
            .observe(
                pid,
                &make_prom(5086, 255, 5086.0, 0.4872, 132.0, 1.1005, 105.0, "live"),
                base_ts + 1_010,
            )
            .unwrap();
        // Idle 1s later -> Scheme A enters "recent" hold
        let idle_tick = store
            .observe(
                pid,
                &make_prom(5086, 255, 5086.0, 0.4872, 132.0, 1.1005, 105.0, "recent"),
                base_ts + 2_010,
            )
            .unwrap();
        assert_eq!(idle_tick["decodeMode"], json!("recent"));
        let held_dec = idle_tick["decode"].as_f64().unwrap();
        assert!(
            (held_dec - 105.0).abs() < 1.0,
            "recent decode hold must prefer recent_d_live (~105) over recent_d_phase (300), got {held_dec}"
        );
        let held_pref = idle_tick["prefill"].as_f64().unwrap();
        assert!(
            (held_pref - (2043.0 / 0.2822)).abs() < 5.0,
            "recent prefill hold must prefer actual p_phase (~7239.5), got {held_pref}"
        );
        // Idle row itself has windowDecode == 0.0 (not overwritten by recent gauge)
        assert_eq!(idle_tick["windowDecode"], json!(0.0));
    }
}
