use crate::config::{KvCacheDType, ModelArch, QuantScheme, Sm75Config, SpecMode};
use crate::kv::KvPoolStats;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Native Prometheus `/metrics` schema version consumed by Ultra Console (`sm75-native-metrics-v3`).
pub const PROMETHEUS_METRICS_VERSION: u32 = 3;

/// Exact count of core Prometheus metric groups exported by `EngineMetrics::render_prometheus_v3`.
pub const PROMETHEUS_METRIC_GROUP_COUNT: usize = 54;

/// Canonical 54-group Prometheus `/metrics` v3 family manifest.
///
/// Every group listed here is emitted with valid `# HELP` and `# TYPE` declarations and
/// zero duplicate family headers across the entire `/metrics` exposition.
pub const PROMETHEUS_METRIC_GROUPS_V3: [&str; PROMETHEUS_METRIC_GROUP_COUNT] = [
    // Groups 1-6: Scheduler, engine lifecycle & KV configuration
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:cache_config_info",
    "vllm:engine_sleep_state",
    "vllm:num_preemptions_total",
    // Groups 7-15: Token counters & tiered prefix cache
    "vllm:prompt_tokens_total",
    "vllm:prompt_tokens_created",
    "vllm:prompt_tokens_cached_total",
    "vllm:prompt_tokens_by_source_total",
    "vllm:prompt_tokens_cached_by_source_total",
    "vllm:generation_tokens_total",
    "vllm:request_success_total",
    "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
    // Groups 16-32: External prefix cache & Tier-2 CPU KV offload
    "vllm:external_prefix_cache_queries_total",
    "vllm:external_prefix_cache_hits_total",
    "vllm:kv_offload_config_info",
    "vllm:kv_offload_total_bytes_total",
    "vllm:kv_offload_total_time_total",
    "vllm:kv_offload_load_bytes_total",
    "vllm:kv_offload_load_time_total",
    "vllm:kv_offload_store_bytes_total",
    "vllm:kv_offload_store_time_total",
    "vllm:kv_offload_cpu_cache_usage_perc",
    "vllm:kv_offload_cpu_cache_write_usage_perc",
    "vllm:kv_offload_cpu_cache_read_usage_perc",
    "vllm:kv_offload_cpu_allocation_size",
    "vllm:kv_offload_cpu_chunk_evictions_total",
    "vllm:kv_offload_allocation_failure_total",
    "vllm:cpu_kv_offload_saved_bytes_total",
    "vllm:cpu_kv_offload_restored_bytes_total",
    // Groups 33-36: Speculative decoding (MTP / DFlash2 / DSpark)
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_per_pos_total",
    // Groups 37-47: Latency & token-length histograms
    "vllm:time_to_first_token_seconds",
    "vllm:inter_token_latency_seconds",
    "vllm:request_time_per_output_token_seconds",
    "vllm:time_per_output_token_seconds",
    "vllm:e2e_request_latency_seconds",
    "vllm:request_queue_time_seconds",
    "vllm:request_prefill_time_seconds",
    "vllm:request_decode_time_seconds",
    "vllm:request_prompt_tokens",
    "vllm:request_generation_tokens",
    "vllm:request_prefill_kv_computed_tokens",
    // Groups 48-54: Native sm75-rt runtime, throughput, CPU KV, Pool3 & P8 telemetry
    "sm75_rt_info",
    "sm75_prefill_tok_per_s",
    "sm75_decode_tok_per_s",
    "sm75_cpu_kv_gpu_to_cpu_bytes_total",
    "sm75_cpu_kv_cpu_to_gpu_bytes_total",
    "sm75_pool3_checkpoints_total",
    "sm75_pstate_mode",
];

/// Exact count of v0.2.2.0 L3 V5 SSD prefix cache Prometheus extension metric families.
pub const PROMETHEUS_SSD_KV_METRIC_GROUP_COUNT: usize = 7;

/// Canonical 7-group v0.2.2.0 L3 V5 SSD prefix cache Prometheus extension families.
///
/// Emitted alongside the canonical 54 core v3 families so existing
/// `PROMETHEUS_METRIC_GROUP_COUNT == 54` schema contracts remain backward-compatible.
pub const PROMETHEUS_SSD_KV_METRIC_GROUPS: [&str; PROMETHEUS_SSD_KV_METRIC_GROUP_COUNT] = [
    "sm75_ssd_kv_used_bytes",
    "sm75_ssd_kv_quota_bytes",
    "sm75_ssd_kv_restore_bytes_total",
    "sm75_ssd_kv_restore_mib_per_s",
    "sm75_ssd_kv_hit_tokens_total",
    "sm75_ssd_kv_skipped_quota_total",
    "sm75_ssd_kv_d2_defer_timeouts_total",
];

/// Standard vLLM TTFT histogram bounds in microseconds (22 finite buckets + `+Inf`).
pub const TTFT_BUCKETS_US: [u64; 22] = [
    1_000,
    5_000,
    10_000,
    20_000,
    40_000,
    60_000,
    80_000,
    100_000,
    250_000,
    500_000,
    750_000,
    1_000_000,
    2_500_000,
    5_000_000,
    7_500_000,
    10_000_000,
    20_000_000,
    40_000_000,
    80_000_000,
    160_000_000,
    640_000_000,
    2_560_000_000,
];

const TTFT_BUCKET_LABELS: [&str; 22] = [
    "0.001", "0.005", "0.01", "0.02", "0.04", "0.06", "0.08", "0.1", "0.25", "0.5", "0.75", "1.0",
    "2.5", "5.0", "7.5", "10.0", "20.0", "40.0", "80.0", "160.0", "640.0", "2560.0",
];

/// Standard vLLM ITL / TPOT histogram bounds in microseconds (20 finite buckets + `+Inf`).
pub const ITL_BUCKETS_US: [u64; 20] = [
    5_000, 10_000, 15_000, 20_000, 25_000, 30_000, 40_000, 50_000, 75_000, 100_000, 150_000,
    200_000, 300_000, 400_000, 500_000, 750_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000,
];

const ITL_BUCKET_LABELS: [&str; 20] = [
    "0.005", "0.01", "0.015", "0.02", "0.025", "0.03", "0.04", "0.05", "0.075", "0.1", "0.15",
    "0.2", "0.3", "0.4", "0.5", "0.75", "1.0", "2.5", "5.0", "10.0",
];

/// Standard vLLM E2E / Queue / Prefill / Decode request duration bounds in microseconds (17 finite + `+Inf`).
pub const REQUEST_TIME_BUCKETS_US: [u64; 17] = [
    50_000,
    100_000,
    250_000,
    500_000,
    1_000_000,
    2_500_000,
    5_000_000,
    10_000_000,
    15_000_000,
    20_000_000,
    30_000_000,
    40_000_000,
    50_000_000,
    60_000_000,
    120_000_000,
    240_000_000,
    480_000_000,
];

const REQUEST_TIME_BUCKET_LABELS: [&str; 17] = [
    "0.05", "0.1", "0.25", "0.5", "1.0", "2.5", "5.0", "10.0", "15.0", "20.0", "30.0", "40.0",
    "50.0", "60.0", "120.0", "240.0", "480.0",
];

/// Standard vLLM request token-length histogram bounds (13 finite buckets + `+Inf`).
pub const TOKEN_COUNT_BUCKETS: [u64; 13] = [
    1, 4, 16, 64, 256, 1_024, 4_096, 16_384, 65_536, 131_072, 262_144, 524_288, 1_048_576,
];

const TOKEN_COUNT_BUCKET_LABELS: [&str; 13] = [
    "1.0", "4.0", "16.0", "64.0", "256.0", "1024.0", "4096.0", "16384.0", "65536.0", "131072.0",
    "262144.0", "524288.0", "1048576.0",
];

const ROLLING_WINDOW_SLOTS: usize = 60;
const LIVE_WINDOW_SECS: u64 = 5;
const PACKED_VAL_MASK: u64 = 0x00FF_FFFF_FFFF;
const PACKED_TAG_MOD: u64 = 0x00FF_FFFE;

/// Lock-free fixed-bucket Prometheus histogram (O(log N) lookup + single atomic increment on hot path).
pub struct AtomicHistogram<const N: usize> {
    buckets: [AtomicU64; N],
    overflow: AtomicU64,
    count: AtomicU64,
    sum: AtomicU64,
}

impl<const N: usize> std::fmt::Debug for AtomicHistogram<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AtomicHistogram")
            .field("count", &self.count.load(Ordering::Relaxed))
            .field("sum", &self.sum.load(Ordering::Relaxed))
            .finish()
    }
}

impl<const N: usize> Default for AtomicHistogram<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> AtomicHistogram<N> {
    pub fn new() -> Self {
        Self {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            overflow: AtomicU64::new(0),
            count: AtomicU64::new(0),
            sum: AtomicU64::new(0),
        }
    }

    /// Observe one sample into its exact upper-bound bucket (`value <= bound`).
    #[inline]
    pub fn observe(&self, bounds: &[u64; N], value: u64) {
        self.observe_many(bounds, value, 1, value);
    }

    /// Observe `weight` samples whose per-sample value falls in `bucket_value` with exact total `sum_delta`.
    #[inline]
    pub fn observe_many(&self, bounds: &[u64; N], bucket_value: u64, weight: u64, sum_delta: u64) {
        if weight == 0 {
            return;
        }
        let idx = bounds.partition_point(|&b| b < bucket_value);
        if idx < N {
            self.buckets[idx].fetch_add(weight, Ordering::Relaxed);
        } else {
            self.overflow.fetch_add(weight, Ordering::Relaxed);
        }
        self.count.fetch_add(weight, Ordering::Relaxed);
        self.sum.fetch_add(sum_delta, Ordering::Relaxed);
    }

    #[inline]
    pub fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn sum(&self) -> u64 {
        self.sum.load(Ordering::Relaxed)
    }

    /// Snapshot cumulative bucket counts, exact bucket-coherent total count, and sum.
    ///
    /// Guarantees `cumulative[i] <= cumulative[i+1] <= total` and `total == le="+Inf"`
    /// even under concurrent lock-free observations.
    pub fn snapshot(&self) -> ([u64; N], u64, u64) {
        let mut cumulative = [0u64; N];
        let mut running = 0u64;
        for (i, slot) in self.buckets.iter().enumerate() {
            running = running.saturating_add(slot.load(Ordering::Relaxed));
            cumulative[i] = running;
        }
        let total = running.saturating_add(self.overflow.load(Ordering::Relaxed));
        let sum = self.sum.load(Ordering::Relaxed);
        (cumulative, total, sum)
    }

    /// Interpolated quantile matching Prometheus `histogram_quantile` and Ultra `dashboard.html`.
    pub fn quantile(&self, bounds: &[u64; N], q: f64) -> Option<f64> {
        let (cum, total, _) = self.snapshot();
        quantile_from_cumulative(&cum, total, bounds, q)
    }
}

fn quantile_from_cumulative<const N: usize>(
    cum: &[u64; N],
    total: u64,
    bounds: &[u64; N],
    q: f64,
) -> Option<f64> {
    if total == 0 || !q.is_finite() || !(0.0..=1.0).contains(&q) {
        return None;
    }
    let rank = (total as f64) * q;
    let mut lower = 0.0f64;
    let mut prev = 0.0f64;
    for i in 0..N {
        let count = cum[i] as f64;
        let upper = bounds[i] as f64;
        if count >= rank {
            let bucket_span = (count - prev).max(1.0);
            return Some(lower + (upper - lower) * ((rank - prev) / bucket_span));
        }
        lower = upper;
        prev = count;
    }
    Some(lower)
}

#[derive(Debug, Default)]
struct RollingSlot {
    tok_packed: AtomicU64,
    dur_packed: AtomicU64,
}

#[inline]
fn slot_tag(sec: u64) -> u64 {
    (sec % PACKED_TAG_MOD) + 1
}

#[inline]
fn add_slot_packed(atom: &AtomicU64, sec: u64, delta: u64) {
    let tag = slot_tag(sec);
    let mut cur = atom.load(Ordering::Relaxed);
    loop {
        let cur_tag = cur >> 40;
        let cur_val = cur & PACKED_VAL_MASK;
        let next_val = if cur_tag == tag {
            cur_val.saturating_add(delta).min(PACKED_VAL_MASK)
        } else {
            delta.min(PACKED_VAL_MASK)
        };
        let next = (tag << 40) | next_val;
        match atom.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}

#[inline]
fn read_slot_packed(atom: &AtomicU64, sec: u64) -> u64 {
    let raw = atom.load(Ordering::Relaxed);
    if (raw >> 40) == slot_tag(sec) {
        raw & PACKED_VAL_MASK
    } else {
        0
    }
}

/// Lock-free 60-second rolling throughput ring implementing Ultra Scheme A
/// (`live` within 5s, `recent` hold up to 60s, `idle` thereafter).
struct RollingRateWindow {
    slots: [RollingSlot; ROLLING_WINDOW_SLOTS],
    last_active_sec_plus1: AtomicU64,
}

impl std::fmt::Debug for RollingRateWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RollingRateWindow")
            .field(
                "last_active_sec",
                &self
                    .last_active_sec_plus1
                    .load(Ordering::Relaxed)
                    .checked_sub(1),
            )
            .finish()
    }
}

impl Default for RollingRateWindow {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| RollingSlot::default()),
            last_active_sec_plus1: AtomicU64::new(0),
        }
    }
}

impl RollingRateWindow {
    #[inline]
    fn record_at(&self, sec: u64, tokens: u64, duration_us: u64) {
        if tokens == 0 {
            return;
        }
        let slot = &self.slots[(sec as usize) % ROLLING_WINDOW_SLOTS];
        add_slot_packed(&slot.tok_packed, sec, tokens);
        if duration_us > 0 {
            add_slot_packed(&slot.dur_packed, sec, duration_us);
        }
        self.last_active_sec_plus1
            .fetch_max(sec.saturating_add(1), Ordering::Relaxed);
    }

    #[inline]
    fn has_recorded(&self) -> bool {
        self.last_active_sec_plus1.load(Ordering::Relaxed) > 0
    }

    fn sum_range(&self, start_sec: u64, end_sec: u64) -> (u64, u64, u64) {
        let mut total_tok = 0u64;
        let mut total_dur_us = 0u64;
        let mut active_secs = 0u64;
        for s in start_sec..=end_sec {
            let slot = &self.slots[(s as usize) % ROLLING_WINDOW_SLOTS];
            let tok = read_slot_packed(&slot.tok_packed, s);
            if tok > 0 {
                total_tok = total_tok.saturating_add(tok);
                total_dur_us = total_dur_us.saturating_add(read_slot_packed(&slot.dur_packed, s));
                active_secs += 1;
            }
        }
        (total_tok, total_dur_us, active_secs)
    }

    fn rate_at(&self, now_sec: u64) -> (f64, ThroughputMode) {
        // 1. Live window: last LIVE_WINDOW_SECS (5s) inclusive.
        let live_start = now_sec.saturating_sub(LIVE_WINDOW_SECS - 1);
        let (live_tok, live_dur_us, live_secs) = self.sum_range(live_start, now_sec);
        if live_tok > 0 {
            let rate = if live_dur_us > 0 {
                (live_tok as f64) * 1e6 / (live_dur_us as f64)
            } else {
                (live_tok as f64) / (live_secs.max(1) as f64)
            };
            return (sanitize_non_negative(rate), ThroughputMode::Live);
        }

        // 2. Recent hold window (Scheme A): walk backward up to 60s for the latest active burst.
        let hold_start = now_sec.saturating_sub((ROLLING_WINDOW_SLOTS as u64) - 1);
        if live_start > hold_start {
            let mut latest_active: Option<u64> = None;
            let mut cursor = live_start - 1;
            loop {
                let slot = &self.slots[(cursor as usize) % ROLLING_WINDOW_SLOTS];
                if read_slot_packed(&slot.tok_packed, cursor) > 0 {
                    latest_active = Some(cursor);
                    break;
                }
                if cursor == hold_start {
                    break;
                }
                cursor -= 1;
            }
            if let Some(end_s) = latest_active {
                let burst_start = end_s
                    .saturating_sub(LIVE_WINDOW_SECS - 1)
                    .max(hold_start);
                let (tok, dur_us, secs) = self.sum_range(burst_start, end_s);
                if tok > 0 {
                    let rate = if dur_us > 0 {
                        (tok as f64) * 1e6 / (dur_us as f64)
                    } else {
                        (tok as f64) / (secs.max(1) as f64)
                    };
                    return (sanitize_non_negative(rate), ThroughputMode::Recent);
                }
            }
        }

        (0.0, ThroughputMode::Idle)
    }
}

/// Activity mode for top-bar throughput gauges (matches Ultra Console `live-summary.mjs` Scheme A).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThroughputMode {
    Live,
    Recent,
    Idle,
}

impl ThroughputMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::Recent => "recent",
            Self::Idle => "idle",
        }
    }
}

/// Maximum number of DP islands tracked individually in lock-free gauge arrays.
pub const MAX_DP_ISLANDS: usize = 16;

#[derive(Debug)]
struct IslandGaugeSlot {
    active: AtomicU64,
    running: AtomicU64,
    waiting: AtomicU64,
    kv_used_blocks: AtomicU64,
    kv_total_blocks: AtomicU64,
}

impl Default for IslandGaugeSlot {
    fn default() -> Self {
        Self {
            active: AtomicU64::new(0),
            running: AtomicU64::new(0),
            waiting: AtomicU64::new(0),
            kv_used_blocks: AtomicU64::new(0),
            kv_total_blocks: AtomicU64::new(0),
        }
    }
}

#[derive(Debug)]
struct IslandL2GaugeSlot {
    active: AtomicU64,
    capacity: AtomicU64,
    used: AtomicU64,
    demotes: AtomicU64,
    zero_copy_demotes: AtomicU64,
    promotes: AtomicU64,
    hits: AtomicU64,
    evictions: AtomicU64,
}

impl Default for IslandL2GaugeSlot {
    fn default() -> Self {
        Self {
            active: AtomicU64::new(0),
            capacity: AtomicU64::new(0),
            used: AtomicU64::new(0),
            demotes: AtomicU64::new(0),
            zero_copy_demotes: AtomicU64::new(0),
            promotes: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }
}

#[derive(Debug)]
struct IslandSwaGaugeSlot {
    active: AtomicU64,
    capacity: AtomicU64,
    used: AtomicU64,
    swa_bytes_per_rank: AtomicU64,
    global_bytes_per_rank: AtomicU64,
    rollbacks: AtomicU64,
}

impl Default for IslandSwaGaugeSlot {
    fn default() -> Self {
        Self {
            active: AtomicU64::new(0),
            capacity: AtomicU64::new(0),
            used: AtomicU64::new(0),
            swa_bytes_per_rank: AtomicU64::new(0),
            global_bytes_per_rank: AtomicU64::new(0),
            rollbacks: AtomicU64::new(0),
        }
    }
}

/// Lock-free telemetry sink backing Ultra's 54-group Prometheus `/metrics` v3 surface,
/// `/monitor/summary`, and `/monitor/spec_decode`.
#[derive(Debug)]
pub struct EngineMetrics {
    pub num_requests_running: AtomicU64,
    pub num_requests_waiting: AtomicU64,
    pub kv_cache_usage_permille: AtomicU64,
    island_gauges: [IslandGaugeSlot; MAX_DP_ISLANDS],
    island_l2_gauges: [IslandL2GaugeSlot; MAX_DP_ISLANDS],
    island_swa_gauges: [IslandSwaGaugeSlot; MAX_DP_ISLANDS],
    pub prompt_tokens_total: AtomicU64,
    pub generation_tokens_total: AtomicU64,
    pub prefix_cache_queries_total: AtomicU64,
    pub prefix_cache_hits_total: AtomicU64,
    pub num_preemptions_total: AtomicU64,
    pub request_success_stop_total: AtomicU64,
    pub request_success_length_total: AtomicU64,
    pub request_success_abort_total: AtomicU64,
    pub spec_num_drafts_total: AtomicU64,
    pub spec_num_draft_tokens_total: AtomicU64,
    pub spec_num_accepted_tokens_total: AtomicU64,
    pub spec_accepted_by_pos: [AtomicU64; 16],
    pub cpu_kv_saved_bytes_total: AtomicU64,
    pub cpu_kv_restored_bytes_total: AtomicU64,
    pub ttft_sum_us: AtomicU64,
    pub ttft_count: AtomicU64,
    pub tpot_sum_us: AtomicU64,
    pub tpot_count: AtomicU64,
    pub e2e_sum_us: AtomicU64,
    pub e2e_count: AtomicU64,
    pub queue_sum_us: AtomicU64,
    pub queue_count: AtomicU64,
    pub prefill_sum_us: AtomicU64,
    pub prefill_count: AtomicU64,
    pub decode_sum_us: AtomicU64,
    pub decode_count: AtomicU64,
    pub active_spec_k: AtomicU64,
    // Extended native v3 atomic telemetry (lock-free, zero heap allocation on hot paths)
    pub prompt_tokens_cached_total: AtomicU64,
    pub prompt_tokens_cached_device_total: AtomicU64,
    pub prompt_tokens_cached_host_total: AtomicU64,
    pub external_prefix_cache_queries_total: AtomicU64,
    pub external_prefix_cache_hits_total: AtomicU64,
    pub cpu_kv_saved_time_us_total: AtomicU64,
    pub cpu_kv_restored_time_us_total: AtomicU64,
    pub cpu_kv_alloc_size_sum_bytes: AtomicU64,
    pub cpu_kv_alloc_size_count: AtomicU64,
    pub cpu_kv_chunk_evictions_total: AtomicU64,
    pub cpu_kv_alloc_failures_total: AtomicU64,
    pub cpu_kv_used_bytes: AtomicU64,
    pub pool3_checkpoint_saves_total: AtomicU64,
    pub pool3_checkpoint_restores_total: AtomicU64,
    pub pool3_checkpoint_evictions_total: AtomicU64,
    // v0.3.0 cross-track L2 state, pack cache, and speculative accounting telemetry
    pub l2_state_capacity: AtomicU64,
    pub l2_state_used: AtomicU64,
    pub l2_state_demotes_total: AtomicU64,
    pub l2_state_zero_copy_demotes_total: AtomicU64,
    pub l2_state_promotes_total: AtomicU64,
    pub l2_state_hits_total: AtomicU64,
    pub l2_state_evictions_total: AtomicU64,
    pub pack_cache_hit: AtomicU64,
    pub pack_cache_load_us: AtomicU64,
    pub pack_cache_bytes: AtomicU64,
    pack_cache_fingerprint_short: Mutex<String>,
    pub spec_accounting_proposed_total: AtomicU64,
    pub spec_accounting_accepted_total: AtomicU64,
    pub spec_accounting_delivered_total: AtomicU64,
    pub spec_accounting_verified_total: AtomicU64,
    // Muse-Glimmer hybrid Pool 1A (SWA-2048 ring) & Pool 1B (Global paged) telemetry
    pub swa_ring_slots_capacity: AtomicU64,
    pub swa_ring_slots_used: AtomicU64,
    pub swa_ring_bytes_per_rank: AtomicU64,
    pub global_kv_bytes_per_rank: AtomicU64,
    pub swa_ring_rollbacks_total: AtomicU64,
    // v0.2.2.0 L3 V5 O_DIRECT SSD prefix cache telemetry (Contract C-107)
    pub ssd_kv_used_bytes: AtomicU64,
    pub ssd_kv_quota_bytes: AtomicU64,
    pub ssd_kv_restore_bytes_total: AtomicU64,
    pub ssd_kv_restore_mib_per_s_bits: AtomicU64,
    pub ssd_kv_hit_tokens_total: AtomicU64,
    pub ssd_kv_skipped_quota_total: AtomicU64,
    pub ssd_kv_d2_defer_timeouts_total: AtomicU64,
    ttft_hist: AtomicHistogram<22>,
    itl_hist: AtomicHistogram<20>,
    tpot_hist: AtomicHistogram<20>,
    e2e_hist: AtomicHistogram<17>,
    queue_hist: AtomicHistogram<17>,
    prefill_time_hist: AtomicHistogram<17>,
    decode_time_hist: AtomicHistogram<17>,
    prompt_tokens_hist: AtomicHistogram<13>,
    gen_tokens_hist: AtomicHistogram<13>,
    prefill_computed_tokens_hist: AtomicHistogram<13>,
    prefill_window: RollingRateWindow,
    decode_window: RollingRateWindow,
    created_unix_secs: u64,
    created_instant: Instant,
}

/// Backward-compatible alias for callers referring to the telemetry sink as `MetricsRegistry`.
pub type MetricsRegistry = EngineMetrics;

impl Default for EngineMetrics {
    fn default() -> Self {
        Self {
            num_requests_running: AtomicU64::new(0),
            num_requests_waiting: AtomicU64::new(0),
            kv_cache_usage_permille: AtomicU64::new(0),
            island_gauges: std::array::from_fn(|_| IslandGaugeSlot::default()),
            island_l2_gauges: std::array::from_fn(|_| IslandL2GaugeSlot::default()),
            island_swa_gauges: std::array::from_fn(|_| IslandSwaGaugeSlot::default()),
            prompt_tokens_total: AtomicU64::new(0),
            generation_tokens_total: AtomicU64::new(0),
            prefix_cache_queries_total: AtomicU64::new(0),
            prefix_cache_hits_total: AtomicU64::new(0),
            num_preemptions_total: AtomicU64::new(0),
            request_success_stop_total: AtomicU64::new(0),
            request_success_length_total: AtomicU64::new(0),
            request_success_abort_total: AtomicU64::new(0),
            spec_num_drafts_total: AtomicU64::new(0),
            spec_num_draft_tokens_total: AtomicU64::new(0),
            spec_num_accepted_tokens_total: AtomicU64::new(0),
            spec_accepted_by_pos: std::array::from_fn(|_| AtomicU64::new(0)),
            cpu_kv_saved_bytes_total: AtomicU64::new(0),
            cpu_kv_restored_bytes_total: AtomicU64::new(0),
            ttft_sum_us: AtomicU64::new(0),
            ttft_count: AtomicU64::new(0),
            tpot_sum_us: AtomicU64::new(0),
            tpot_count: AtomicU64::new(0),
            e2e_sum_us: AtomicU64::new(0),
            e2e_count: AtomicU64::new(0),
            queue_sum_us: AtomicU64::new(0),
            queue_count: AtomicU64::new(0),
            prefill_sum_us: AtomicU64::new(0),
            prefill_count: AtomicU64::new(0),
            decode_sum_us: AtomicU64::new(0),
            decode_count: AtomicU64::new(0),
            active_spec_k: AtomicU64::new(0),
            prompt_tokens_cached_total: AtomicU64::new(0),
            prompt_tokens_cached_device_total: AtomicU64::new(0),
            prompt_tokens_cached_host_total: AtomicU64::new(0),
            external_prefix_cache_queries_total: AtomicU64::new(0),
            external_prefix_cache_hits_total: AtomicU64::new(0),
            cpu_kv_saved_time_us_total: AtomicU64::new(0),
            cpu_kv_restored_time_us_total: AtomicU64::new(0),
            cpu_kv_alloc_size_sum_bytes: AtomicU64::new(0),
            cpu_kv_alloc_size_count: AtomicU64::new(0),
            cpu_kv_chunk_evictions_total: AtomicU64::new(0),
            cpu_kv_alloc_failures_total: AtomicU64::new(0),
            cpu_kv_used_bytes: AtomicU64::new(0),
            pool3_checkpoint_saves_total: AtomicU64::new(0),
            pool3_checkpoint_restores_total: AtomicU64::new(0),
            pool3_checkpoint_evictions_total: AtomicU64::new(0),
            l2_state_capacity: AtomicU64::new(0),
            l2_state_used: AtomicU64::new(0),
            l2_state_demotes_total: AtomicU64::new(0),
            l2_state_zero_copy_demotes_total: AtomicU64::new(0),
            l2_state_promotes_total: AtomicU64::new(0),
            l2_state_hits_total: AtomicU64::new(0),
            l2_state_evictions_total: AtomicU64::new(0),
            pack_cache_hit: AtomicU64::new(0),
            pack_cache_load_us: AtomicU64::new(0),
            pack_cache_bytes: AtomicU64::new(0),
            pack_cache_fingerprint_short: Mutex::new(String::new()),
            spec_accounting_proposed_total: AtomicU64::new(0),
            spec_accounting_accepted_total: AtomicU64::new(0),
            spec_accounting_delivered_total: AtomicU64::new(0),
            spec_accounting_verified_total: AtomicU64::new(0),
            swa_ring_slots_capacity: AtomicU64::new(0),
            swa_ring_slots_used: AtomicU64::new(0),
            swa_ring_bytes_per_rank: AtomicU64::new(0),
            global_kv_bytes_per_rank: AtomicU64::new(0),
            swa_ring_rollbacks_total: AtomicU64::new(0),
            ssd_kv_used_bytes: AtomicU64::new(0),
            ssd_kv_quota_bytes: AtomicU64::new(0),
            ssd_kv_restore_bytes_total: AtomicU64::new(0),
            ssd_kv_restore_mib_per_s_bits: AtomicU64::new(0),
            ssd_kv_hit_tokens_total: AtomicU64::new(0),
            ssd_kv_skipped_quota_total: AtomicU64::new(0),
            ssd_kv_d2_defer_timeouts_total: AtomicU64::new(0),
            ttft_hist: AtomicHistogram::new(),
            itl_hist: AtomicHistogram::new(),
            tpot_hist: AtomicHistogram::new(),
            e2e_hist: AtomicHistogram::new(),
            queue_hist: AtomicHistogram::new(),
            prefill_time_hist: AtomicHistogram::new(),
            decode_time_hist: AtomicHistogram::new(),
            prompt_tokens_hist: AtomicHistogram::new(),
            gen_tokens_hist: AtomicHistogram::new(),
            prefill_computed_tokens_hist: AtomicHistogram::new(),
            prefill_window: RollingRateWindow::default(),
            decode_window: RollingRateWindow::default(),
            created_unix_secs: current_unix_secs(),
            created_instant: Instant::now(),
        }
    }
}

/// L2 pinned-host recurrent state tier telemetry snapshot (Contract C-V030-W1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct L2StateMetrics {
    pub capacity: u64,
    pub used: u64,
    pub demotes: u64,
    pub zero_copy_demotes: u64,
    pub promotes: u64,
    pub hits: u64,
    pub evictions: u64,
}

/// L3 V5 `O_DIRECT` SSD prefix cache telemetry snapshot (Contract C-107).
///
/// Mirrors `sm75_kvcache::SsdKvMetricsSnapshot` without introducing a crate cycle so
/// `sm75-engine` updates `MetricsRegistry` and `sm75-server/src/routes.rs` reads it directly.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SsdKvMetricsSnapshot {
    pub used_bytes: u64,
    pub quota_bytes: u64,
    pub restore_bytes_total: u64,
    pub last_restore_mib_per_s: f64,
    pub hit_tokens_total: u64,
    pub skipped_quota_total: u64,
    pub d2_defer_timeouts_total: u64,
}

/// Model pack-cache startup status snapshot (Contract C-V030-W1).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PackCacheStatus {
    pub hit: bool,
    pub fingerprint_short: String,
    pub load_ms: f64,
    pub pack_bytes: u64,
}

/// End-to-end speculative decoding token accounting counters (Contract C-V030-W1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecAccounting {
    pub proposed: u64,
    pub accepted: u64,
    pub delivered: u64,
    pub verified: u64,
}

impl SpecAccounting {
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed > 0 {
            sanitize_non_negative(self.accepted as f64 / self.proposed as f64)
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpecDecodeSnapshot {
    pub engine_runtime: String,
    pub method: String,
    pub num_drafts: u64,
    pub num_draft_tokens: u64,
    pub num_accepted_tokens: u64,
    pub draft_acceptance_rate: f64,
    pub mean_acceptance_length: f64,
    pub accepted_per_position: Vec<u64>,
}

/// Live `nvidia-pstated` / `pstate-supervisor.sh` telemetry view surfaced in `/metrics` and `/monitor/summary`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PstateMetricsView {
    pub available: bool,
    /// `"active"`, `"idle"` (P8 engaged), or `"unknown"`.
    pub mode: String,
    pub idle_timeout: u64,
    pub idle_remaining: u64,
    pub util_pct: u64,
    pub updated_unix_secs: u64,
}

impl Default for PstateMetricsView {
    fn default() -> Self {
        Self::unknown()
    }
}

impl PstateMetricsView {
    pub fn unknown() -> Self {
        Self {
            available: false,
            mode: "unknown".to_string(),
            idle_timeout: 0,
            idle_remaining: 0,
            util_pct: 0,
            updated_unix_secs: 0,
        }
    }

    /// Parse `/tmp/pstate-state.json` emitted by `pstate-supervisor.sh`.
    pub fn from_supervisor_json(raw: &str) -> Self {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) else {
            return Self::unknown();
        };
        let raw_mode = val
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .trim()
            .to_ascii_lowercase();
        let mode = match raw_mode.as_str() {
            "active" | "idle" => raw_mode,
            _ => "unknown".to_string(),
        };
        let available = mode == "active" || mode == "idle";
        Self {
            available,
            mode,
            idle_timeout: val.get("idle_timeout").and_then(|v| v.as_u64()).unwrap_or(0),
            idle_remaining: val
                .get("idle_remaining")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            util_pct: val.get("util").and_then(|v| v.as_u64()).unwrap_or(0),
            updated_unix_secs: val.get("updated").and_then(|v| v.as_u64()).unwrap_or(0),
        }
    }
}

/// Summary of DP router & islands passed from `sm75-server` into `metrics.rs`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DpMetricsSummaryView {
    pub num_islands: usize,
    pub healthy_islands: usize,
    pub total_routed_requests: u64,
    pub total_prefix_hits: u64,
    pub total_overload_redirects: u64,
    pub total_unhealthy_failovers: u64,
}

/// Live runtime context supplied during `/metrics` v3 and `/monitor/summary` rendering.
#[derive(Debug, Clone)]
pub struct MetricsRenderContext {
    pub kv: KvPoolStats,
    pub arch: String,
    pub quant: String,
    pub kv_dtype: String,
    pub spec_method: String,
    pub spec_configured: bool,
    pub spec_enabled: bool,
    pub num_spec_tokens: u32,
    pub tp: u32,
    pub ep: u32,
    pub dcp: u32,
    pub dp: u32,
    pub ready: bool,
    pub sleeping: bool,
    pub version: String,
    pub dp_summary: Option<DpMetricsSummaryView>,
    pub pstate: PstateMetricsView,
}

impl Default for MetricsRenderContext {
    fn default() -> Self {
        Self {
            kv: KvPoolStats::default(),
            arch: "qwen4_moe_35b_a3b".to_string(),
            quant: "nvfp4_mixed".to_string(),
            kv_dtype: "fp8".to_string(),
            spec_method: "off".to_string(),
            spec_configured: false,
            spec_enabled: false,
            num_spec_tokens: 0,
            tp: 1,
            ep: 1,
            dcp: 1,
            dp: 1,
            ready: true,
            sleeping: false,
            version: SM75_RT_RELEASE_VERSION.to_string(),
            dp_summary: None,
            pstate: PstateMetricsView::unknown(),
        }
    }
}

impl MetricsRenderContext {
    pub fn from_config_and_kv(
        cfg: &Sm75Config,
        kv: &KvPoolStats,
        ready: bool,
        spec_enabled: bool,
    ) -> Self {
        let arch = match cfg.arch {
            ModelArch::Qwen4Moe35BA3B => "qwen4_moe_35b_a3b",
            ModelArch::Qwen38Dense27B => "qwen38_dense_27b",
            ModelArch::MuseGlimmer15_30B => "muse_glimmer_1_5_30b",
        };
        let quant = match cfg.quant {
            QuantScheme::Fp8 => "fp8",
            QuantScheme::Nvfp4Mixed => "nvfp4_mixed",
        };
        let kv_dtype = match cfg.kv_dtype {
            KvCacheDType::Fp16 => "fp16",
            KvCacheDType::Fp8 => "fp8",
            KvCacheDType::Nvfp4 => "nvfp4",
        };
        Self {
            kv: kv.clone(),
            arch: arch.to_string(),
            quant: quant.to_string(),
            kv_dtype: kv_dtype.to_string(),
            spec_method: cfg.spec_mode.method_name().to_string(),
            spec_configured: !matches!(cfg.spec_mode, SpecMode::Off),
            spec_enabled,
            num_spec_tokens: cfg.spec_mode.num_draft_tokens(),
            tp: cfg.topology.tp.max(1),
            ep: cfg.topology.ep.max(1),
            dcp: cfg.topology.dcp.max(1),
            dp: cfg.topology.dp.max(1),
            ready,
            sleeping: false,
            version: SM75_RT_RELEASE_VERSION.to_string(),
            dp_summary: None,
            pstate: PstateMetricsView::unknown(),
        }
    }
}

pub const SM75_RT_RELEASE_VERSION: &str = match option_env!("SM75_RT_RELEASE_VERSION") {
    Some(v) => v,
    None => "0.2.1",
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuKvMonitorSummary {
    pub enabled: bool,
    pub capacity_bytes: u64,
    pub capacity_tokens: u64,
    pub num_chunks: u64,
    pub gpu_to_cpu_bytes_total: u64,
    pub cpu_to_gpu_bytes_total: u64,
    pub gpu_to_cpu_bps: Option<f64>,
    pub cpu_to_gpu_bps: Option<f64>,
    pub device_hit_tokens: u64,
    pub host_hit_tokens: u64,
    pub evictions_total: u64,
    pub allocation_failures_total: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatencySummaryMs {
    pub ttft_p50: Option<f64>,
    pub ttft_p90: Option<f64>,
    pub ttft_p99: Option<f64>,
    pub ttft_mean: Option<f64>,
    pub tpot_p50: Option<f64>,
    pub tpot_p90: Option<f64>,
    pub tpot_p99: Option<f64>,
    pub tpot_mean: Option<f64>,
    pub itl_p50: Option<f64>,
    pub itl_mean: Option<f64>,
    pub e2e_p50: Option<f64>,
    pub e2e_p90: Option<f64>,
    pub e2e_p99: Option<f64>,
    pub e2e_mean: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpecDecodeSummaryView {
    #[serde(flatten)]
    pub snapshot: SpecDecodeSnapshot,
    pub spec_configured: bool,
    pub enabled: bool,
    pub num_speculative_tokens: u32,
}

/// JSON summary served by `GET /monitor/summary` with 1:1 parity against Prometheus `/metrics` v3.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonitorSummary {
    pub engine_runtime: String,
    pub model_name: String,
    pub ready: bool,
    pub rate_version: u32,
    pub prometheus_metric_groups: usize,
    pub sampled_at_ms: u64,
    pub running: u64,
    pub waiting: u64,
    pub prefill_tok_per_s: f64,
    pub decode_tok_per_s: f64,
    pub prefill_mode: ThroughputMode,
    pub decode_mode: ThroughputMode,
    pub kv_cache_usage_ratio: f64,
    pub kv_cache_usage_perc: f64,
    pub kv_used_blocks: u64,
    pub kv_total_blocks: u64,
    pub kv_cache_size_tokens: u64,
    pub kv_dtype: String,
    pub prompt_tokens_total: u64,
    pub prompt_tokens_cached_total: u64,
    pub generation_tokens_total: u64,
    pub request_success_total: u64,
    pub num_preemptions_total: u64,
    pub prefix_cache_hits_total: u64,
    pub prefix_cache_queries_total: u64,
    pub prefix_cache_hit_perc: Option<f64>,
    pub cpu_kv: CpuKvMonitorSummary,
    pub latency_ms: LatencySummaryMs,
    pub spec_decode: SpecDecodeSummaryView,
    pub pool3_saves_total: u64,
    pub pool3_restores_total: u64,
    pub pool3_evictions_total: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dp: Option<DpMetricsSummaryView>,
    pub pstate: PstateMetricsView,
}

#[inline]
fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[inline]
fn current_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[inline]
fn sanitize_non_negative(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        0.0
    }
}

/// Convert a `Duration` to integer microseconds, rounding sub-microsecond non-zero durations up to 1 us.
#[inline]
pub fn duration_to_ceil_us(d: Duration) -> u64 {
    let ns = d.as_nanos();
    if ns == 0 {
        0
    } else {
        ((ns.saturating_add(999)) / 1_000).min(u64::MAX as u128) as u64
    }
}

/// Escape Prometheus label values per Prometheus 0.0.4 exposition grammar.
pub fn escape_prom_label(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}

struct DerivedTelemetry {
    running: u64,
    waiting: u64,
    kv_usage_ratio: f64,
    prompt_toks: u64,
    cached_prompt_toks: u64,
    device_cached_toks: u64,
    host_cached_toks: u64,
    local_compute_toks: u64,
    gen_toks: u64,
    prefix_q: u64,
    prefix_h: u64,
    ext_prefix_q: u64,
    ext_prefix_h: u64,
    preempt: u64,
    stop_n: u64,
    len_n: u64,
    abort_n: u64,
    drafts: u64,
    draft_toks: u64,
    acc_toks: u64,
    gpu_to_cpu_bytes: u64,
    cpu_to_gpu_bytes: u64,
    store_time_s: f64,
    load_time_s: f64,
    cpu_kv_bytes: u64,
    cpu_kv_tokens: u64,
    cpu_num_chunks: u64,
    cpu_usage_ratio: f64,
    cpu_write_usage_ratio: f64,
    cpu_read_usage_ratio: f64,
    cpu_alloc_sum: u64,
    cpu_alloc_count: u64,
    cpu_evictions: u64,
    cpu_alloc_failures: u64,
    prefill_tok_per_s: f64,
    prefill_mode: ThroughputMode,
    decode_tok_per_s: f64,
    decode_mode: ThroughputMode,
    pool3_saves: u64,
    pool3_restores: u64,
    pool3_evictions: u64,
}

impl EngineMetrics {
    /// Record one speculative decoding verification round (lock-free).
    pub fn record_spec_step(&self, draft_count: u64, accepted_count: u64) {
        self.spec_num_drafts_total.fetch_add(1, Ordering::Relaxed);
        self.spec_num_draft_tokens_total
            .fetch_add(draft_count, Ordering::Relaxed);
        self.spec_num_accepted_tokens_total
            .fetch_add(accepted_count, Ordering::Relaxed);
        let lim = accepted_count.min(self.spec_accepted_by_pos.len() as u64) as usize;
        for slot in &self.spec_accepted_by_pos[..lim] {
            slot.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record first-token arrival (TTFT + prompt cache accounting + rolling Prefill rate).
    ///
    /// Lock-free and safe to invoke on hot request paths without interfering with engine-owned
    /// `ttft_sum_us` / `prompt_tokens_total` counters.
    pub fn observe_request_first_token(&self, ttft_us: u64, prompt_tokens: u64, cached_tokens: u64) {
        let now_sec = self.elapsed_secs();
        self.observe_request_first_token_at(now_sec, ttft_us, prompt_tokens, cached_tokens);
    }

    /// Deterministic time-indexed variant of [`Self::observe_request_first_token`].
    pub fn observe_request_first_token_at(
        &self,
        now_sec: u64,
        ttft_us: u64,
        prompt_tokens: u64,
        cached_tokens: u64,
    ) {
        let clamped_cached = cached_tokens.min(prompt_tokens);
        let computed = prompt_tokens.saturating_sub(clamped_cached);
        if ttft_us > 0 {
            self.ttft_hist.observe(&TTFT_BUCKETS_US, ttft_us);
        }
        if clamped_cached > 0 {
            self.prompt_tokens_cached_total
                .fetch_add(clamped_cached, Ordering::Relaxed);
        }
        if computed > 0 && ttft_us > 0 {
            self.prefill_window.record_at(now_sec, computed, ttft_us);
        }
    }

    /// Record a streaming decode delta (ITL histogram + rolling Decode throughput).
    pub fn observe_request_decode_delta(&self, new_tokens: u64, delta_us: u64) {
        let now_sec = self.elapsed_secs();
        self.observe_request_decode_delta_at(now_sec, new_tokens, delta_us);
    }

    /// Deterministic time-indexed variant of [`Self::observe_request_decode_delta`].
    pub fn observe_request_decode_delta_at(&self, now_sec: u64, new_tokens: u64, delta_us: u64) {
        if new_tokens == 0 {
            return;
        }
        if delta_us > 0 {
            let per_tok_us = (delta_us / new_tokens).max(1);
            self.itl_hist
                .observe_many(&ITL_BUCKETS_US, per_tok_us, new_tokens, delta_us);
        }
        self.decode_window.record_at(now_sec, new_tokens, delta_us);
    }

    /// Record completed request phase durations and token-length distributions.
    ///
    /// Populates all per-request Prometheus v3 histograms (`request_prompt_tokens`,
    /// `request_generation_tokens`, `request_prefill_kv_computed_tokens`,
    /// `request_prefill_time_seconds`, `request_decode_time_seconds`,
    /// `request_time_per_output_token_seconds`, `e2e_request_latency_seconds`,
    /// `request_queue_time_seconds`) without double-counting engine-owned counters.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_request_completed(
        &self,
        prompt_tokens: u64,
        cached_tokens: u64,
        completion_tokens: u64,
        ttft_us: u64,
        decode_us: u64,
        e2e_us: u64,
        queue_us: u64,
    ) {
        let now_sec = self.elapsed_secs();
        self.observe_request_completed_at(
            now_sec,
            prompt_tokens,
            cached_tokens,
            completion_tokens,
            ttft_us,
            decode_us,
            e2e_us,
            queue_us,
        );
    }

    /// Deterministic time-indexed variant of [`Self::observe_request_completed`].
    #[allow(clippy::too_many_arguments)]
    pub fn observe_request_completed_at(
        &self,
        now_sec: u64,
        prompt_tokens: u64,
        cached_tokens: u64,
        completion_tokens: u64,
        ttft_us: u64,
        decode_us: u64,
        e2e_us: u64,
        queue_us: u64,
    ) {
        let clamped_cached = cached_tokens.min(prompt_tokens);
        let computed = prompt_tokens.saturating_sub(clamped_cached);

        if prompt_tokens > 0 {
            self.prompt_tokens_hist
                .observe(&TOKEN_COUNT_BUCKETS, prompt_tokens);
        }
        if completion_tokens > 0 {
            self.gen_tokens_hist
                .observe(&TOKEN_COUNT_BUCKETS, completion_tokens);
        }
        if computed > 0 {
            self.prefill_computed_tokens_hist
                .observe(&TOKEN_COUNT_BUCKETS, computed);
        }
        if ttft_us > 0 {
            self.prefill_time_hist
                .observe(&REQUEST_TIME_BUCKETS_US, ttft_us);
        }
        if decode_us > 0 && completion_tokens > 1 {
            self.decode_time_hist
                .observe(&REQUEST_TIME_BUCKETS_US, decode_us);
            let req_tpot_us = (decode_us / (completion_tokens - 1)).max(1);
            self.tpot_hist.observe(&ITL_BUCKETS_US, req_tpot_us);
            if !self.decode_window.has_recorded() {
                self.decode_window
                    .record_at(now_sec, completion_tokens - 1, decode_us);
            }
        }
        if e2e_us > 0 {
            self.e2e_hist.observe(&REQUEST_TIME_BUCKETS_US, e2e_us);
        }
        self.queue_hist.observe(&REQUEST_TIME_BUCKETS_US, queue_us);
    }

    /// Record a GPU -> Tier-2 CPU KV offload transfer with exact byte count and duration.
    pub fn record_cpu_kv_store(&self, bytes: u64, duration_us: u64) {
        if bytes > 0 {
            self.cpu_kv_saved_bytes_total
                .fetch_add(bytes, Ordering::Relaxed);
            self.cpu_kv_alloc_size_sum_bytes
                .fetch_add(bytes, Ordering::Relaxed);
            self.cpu_kv_alloc_size_count.fetch_add(1, Ordering::Relaxed);
            self.cpu_kv_used_bytes.fetch_add(bytes, Ordering::Relaxed);
        }
        if duration_us > 0 {
            self.cpu_kv_saved_time_us_total
                .fetch_add(duration_us, Ordering::Relaxed);
        }
    }

    /// Record a Tier-2 CPU -> GPU KV restore transfer with exact bytes, duration, and restored tokens.
    pub fn record_cpu_kv_load(&self, bytes: u64, duration_us: u64, restored_tokens: u64) {
        if bytes > 0 {
            self.cpu_kv_restored_bytes_total
                .fetch_add(bytes, Ordering::Relaxed);
        }
        if duration_us > 0 {
            self.cpu_kv_restored_time_us_total
                .fetch_add(duration_us, Ordering::Relaxed);
        }
        if restored_tokens > 0 {
            self.prompt_tokens_cached_host_total
                .fetch_add(restored_tokens, Ordering::Relaxed);
            self.external_prefix_cache_hits_total
                .fetch_add(restored_tokens, Ordering::Relaxed);
            self.external_prefix_cache_queries_total
                .fetch_add(restored_tokens, Ordering::Relaxed);
        }
    }

    /// Record Pool 3 GDN/PLE recurrent checkpoint lifecycle operations.
    pub fn record_pool3_ops(&self, saves: u64, restores: u64, evictions: u64) {
        if saves > 0 {
            self.pool3_checkpoint_saves_total
                .fetch_add(saves, Ordering::Relaxed);
        }
        if restores > 0 {
            self.pool3_checkpoint_restores_total
                .fetch_add(restores, Ordering::Relaxed);
        }
        if evictions > 0 {
            self.pool3_checkpoint_evictions_total
                .fetch_add(evictions, Ordering::Relaxed);
        }
    }

    /// Update dedicated per-island gauge slot (`DP > 1` safe, zero atomic flapping).
    /// Also mirrors the exact aggregated totals across all active islands into the legacy
    /// `num_requests_running`, `num_requests_waiting`, and `kv_cache_usage_permille` atomics.
    pub fn set_island_gauges(
        &self,
        island_idx: usize,
        running: u64,
        waiting: u64,
        kv_used_blocks: u64,
        kv_total_blocks: u64,
    ) {
        if island_idx >= MAX_DP_ISLANDS {
            return;
        }
        let slot = &self.island_gauges[island_idx];
        slot.running.store(running, Ordering::Relaxed);
        slot.waiting.store(waiting, Ordering::Relaxed);
        slot.kv_used_blocks.store(kv_used_blocks, Ordering::Relaxed);
        slot.kv_total_blocks
            .store(kv_total_blocks, Ordering::Relaxed);
        slot.active.store(1, Ordering::Release);

        if let Some((sum_run, sum_wait, sum_used, sum_total)) = self.aggregated_island_gauges() {
            self.num_requests_running.store(sum_run, Ordering::Relaxed);
            self.num_requests_waiting.store(sum_wait, Ordering::Relaxed);
            let permille = sum_used
                .saturating_mul(1000)
                .checked_div(sum_total)
                .map_or(0, |p| p.min(1000));
            self.kv_cache_usage_permille
                .store(permille, Ordering::Relaxed);
        }
    }

    /// Return `(sum_running, sum_waiting, sum_kv_used_blocks, sum_kv_total_blocks)` across all
    /// active DP island slots, or `None` when no island slot has been registered.
    pub fn aggregated_island_gauges(&self) -> Option<(u64, u64, u64, u64)> {
        let mut any = false;
        let mut sum_run = 0u64;
        let mut sum_wait = 0u64;
        let mut sum_used = 0u64;
        let mut sum_total = 0u64;
        for slot in &self.island_gauges {
            if slot.active.load(Ordering::Acquire) != 0 {
                any = true;
                sum_run = sum_run.saturating_add(slot.running.load(Ordering::Relaxed));
                sum_wait = sum_wait.saturating_add(slot.waiting.load(Ordering::Relaxed));
                sum_used = sum_used.saturating_add(slot.kv_used_blocks.load(Ordering::Relaxed));
                sum_total = sum_total.saturating_add(slot.kv_total_blocks.load(Ordering::Relaxed));
            }
        }
        any.then_some((sum_run, sum_wait, sum_used, sum_total))
    }

    /// Update dedicated per-island Premix L2 gauge slot (`DP > 1` safe, zero atomic flapping).
    pub fn set_island_l2_gauges(&self, island_idx: usize, m: &L2StateMetrics) {
        if island_idx >= MAX_DP_ISLANDS {
            return;
        }
        let slot = &self.island_l2_gauges[island_idx];
        slot.capacity.store(m.capacity, Ordering::Relaxed);
        slot.used.store(m.used, Ordering::Relaxed);
        slot.demotes.store(m.demotes, Ordering::Relaxed);
        slot.zero_copy_demotes
            .store(m.zero_copy_demotes, Ordering::Relaxed);
        slot.promotes.store(m.promotes, Ordering::Relaxed);
        slot.hits.store(m.hits, Ordering::Relaxed);
        slot.evictions.store(m.evictions, Ordering::Relaxed);
        slot.active.store(1, Ordering::Release);

        if let Some(agg) = self.aggregated_island_l2_metrics() {
            self.store_l2_legacy_atomics(&agg);
        }
    }

    fn aggregated_island_l2_metrics(&self) -> Option<L2StateMetrics> {
        let mut any = false;
        let mut agg = L2StateMetrics::default();
        for slot in &self.island_l2_gauges {
            if slot.active.load(Ordering::Acquire) != 0 {
                any = true;
                agg.capacity = agg.capacity.saturating_add(slot.capacity.load(Ordering::Relaxed));
                agg.used = agg.used.saturating_add(slot.used.load(Ordering::Relaxed));
                agg.demotes = agg.demotes.saturating_add(slot.demotes.load(Ordering::Relaxed));
                agg.zero_copy_demotes = agg
                    .zero_copy_demotes
                    .saturating_add(slot.zero_copy_demotes.load(Ordering::Relaxed));
                agg.promotes = agg.promotes.saturating_add(slot.promotes.load(Ordering::Relaxed));
                agg.hits = agg.hits.saturating_add(slot.hits.load(Ordering::Relaxed));
                agg.evictions = agg
                    .evictions
                    .saturating_add(slot.evictions.load(Ordering::Relaxed));
            }
        }
        any.then_some(agg)
    }

    fn store_l2_legacy_atomics(&self, m: &L2StateMetrics) {
        self.l2_state_capacity.store(m.capacity, Ordering::Relaxed);
        self.l2_state_used.store(m.used, Ordering::Relaxed);
        self.l2_state_demotes_total
            .store(m.demotes, Ordering::Relaxed);
        self.l2_state_zero_copy_demotes_total
            .store(m.zero_copy_demotes, Ordering::Relaxed);
        self.l2_state_promotes_total
            .store(m.promotes, Ordering::Relaxed);
        self.l2_state_hits_total.store(m.hits, Ordering::Relaxed);
        self.l2_state_evictions_total
            .store(m.evictions, Ordering::Relaxed);
    }

    /// Update Pool 1A SWA ring and Pool 1B Global paged KV metrics for a single DP island.
    pub fn set_island_swa_gauges(
        &self,
        island_idx: usize,
        capacity: u64,
        used: u64,
        swa_bytes_per_rank: u64,
        global_bytes_per_rank: u64,
    ) {
        if island_idx >= MAX_DP_ISLANDS {
            return;
        }
        let slot = &self.island_swa_gauges[island_idx];
        slot.capacity.store(capacity, Ordering::Relaxed);
        slot.used.store(used, Ordering::Relaxed);
        slot.swa_bytes_per_rank
            .store(swa_bytes_per_rank, Ordering::Relaxed);
        slot.global_bytes_per_rank
            .store(global_bytes_per_rank, Ordering::Relaxed);
        slot.active.store(1, Ordering::Release);

        let (agg_cap, agg_used, max_swa_b, max_glob_b, _) = self.swa_ring_metrics();
        self.swa_ring_slots_capacity
            .store(agg_cap, Ordering::Relaxed);
        self.swa_ring_slots_used.store(agg_used, Ordering::Relaxed);
        self.swa_ring_bytes_per_rank
            .store(max_swa_b, Ordering::Relaxed);
        self.global_kv_bytes_per_rank
            .store(max_glob_b, Ordering::Relaxed);
    }

    /// Accumulate rejected draft tokens rolled back in Pool 1A SWA rings on an island.
    pub fn record_island_swa_ring_rollback(&self, island_idx: usize, rolled_back_tokens: u64) {
        if rolled_back_tokens == 0 {
            return;
        }
        if island_idx < MAX_DP_ISLANDS {
            let slot = &self.island_swa_gauges[island_idx];
            slot.rollbacks
                .fetch_add(rolled_back_tokens, Ordering::Relaxed);
            slot.active.store(1, Ordering::Release);
        }
        self.swa_ring_rollbacks_total
            .fetch_add(rolled_back_tokens, Ordering::Relaxed);
    }

    /// Snapshot `(capacity, used, swa_bytes_per_rank, global_bytes_per_rank, rollbacks_total)`
    /// aggregated cleanly across active DP islands.
    pub fn swa_ring_metrics(&self) -> (u64, u64, u64, u64, u64) {
        let mut any = false;
        let mut cap = 0u64;
        let mut used = 0u64;
        let mut swa_b = 0u64;
        let mut glob_b = 0u64;
        let mut rollbacks = 0u64;
        for slot in &self.island_swa_gauges {
            if slot.active.load(Ordering::Acquire) != 0 {
                any = true;
                cap = cap.saturating_add(slot.capacity.load(Ordering::Relaxed));
                used = used.saturating_add(slot.used.load(Ordering::Relaxed));
                swa_b = swa_b.max(slot.swa_bytes_per_rank.load(Ordering::Relaxed));
                glob_b = glob_b.max(slot.global_bytes_per_rank.load(Ordering::Relaxed));
                rollbacks = rollbacks.saturating_add(slot.rollbacks.load(Ordering::Relaxed));
            }
        }
        if any {
            (cap, used, swa_b, glob_b, rollbacks)
        } else {
            (
                self.swa_ring_slots_capacity.load(Ordering::Relaxed),
                self.swa_ring_slots_used.load(Ordering::Relaxed),
                self.swa_ring_bytes_per_rank.load(Ordering::Relaxed),
                self.global_kv_bytes_per_rank.load(Ordering::Relaxed),
                self.swa_ring_rollbacks_total.load(Ordering::Relaxed),
            )
        }
    }

    /// Update L2 pinned-host recurrent state telemetry snapshot.
    /// When per-island L2 slots are active (`DP > 1`), avoids overwriting aggregated counters
    /// with a single island's local snapshot.
    pub fn record_l2_state_metrics(&self, m: &L2StateMetrics) {
        if self.aggregated_island_l2_metrics().is_some() {
            return;
        }
        self.store_l2_legacy_atomics(m);
    }

    /// Snapshot current L2 state telemetry counters (aggregated across active DP islands if set).
    pub fn l2_state_metrics(&self) -> L2StateMetrics {
        if let Some(agg) = self.aggregated_island_l2_metrics() {
            return agg;
        }
        L2StateMetrics {
            capacity: self.l2_state_capacity.load(Ordering::Relaxed),
            used: self.l2_state_used.load(Ordering::Relaxed),
            demotes: self.l2_state_demotes_total.load(Ordering::Relaxed),
            zero_copy_demotes: self
                .l2_state_zero_copy_demotes_total
                .load(Ordering::Relaxed),
            promotes: self.l2_state_promotes_total.load(Ordering::Relaxed),
            hits: self.l2_state_hits_total.load(Ordering::Relaxed),
            evictions: self.l2_state_evictions_total.load(Ordering::Relaxed),
        }
    }

    /// Record startup pack-cache hit/miss status and load timing (sanitizing non-finite durations).
    pub fn record_pack_cache_status(&self, status: &PackCacheStatus) {
        let load_ms = sanitize_non_negative(status.load_ms);
        let load_us = (load_ms * 1000.0).round().min(u64::MAX as f64) as u64;
        self.pack_cache_hit
            .store(u64::from(status.hit), Ordering::Relaxed);
        self.pack_cache_load_us.store(load_us, Ordering::Relaxed);
        self.pack_cache_bytes
            .store(status.pack_bytes, Ordering::Relaxed);
        if let Ok(mut fp) = self.pack_cache_fingerprint_short.lock() {
            *fp = status.fingerprint_short.clone();
        }
    }

    /// Snapshot current pack-cache status.
    pub fn pack_cache_status(&self) -> PackCacheStatus {
        let fingerprint_short = self
            .pack_cache_fingerprint_short
            .lock()
            .map(|fp| fp.clone())
            .unwrap_or_default();
        PackCacheStatus {
            hit: self.pack_cache_hit.load(Ordering::Relaxed) != 0,
            fingerprint_short,
            load_ms: sanitize_non_negative(self.pack_cache_load_us.load(Ordering::Relaxed) as f64 / 1000.0),
            pack_bytes: self.pack_cache_bytes.load(Ordering::Relaxed),
        }
    }

    /// Accumulate speculative decoding token accounting deltas (lock-free).
    pub fn record_spec_accounting(
        &self,
        proposed: u64,
        accepted: u64,
        delivered: u64,
        verified: u64,
    ) {
        if proposed > 0 {
            self.spec_accounting_proposed_total
                .fetch_add(proposed, Ordering::Relaxed);
        }
        if accepted > 0 {
            self.spec_accounting_accepted_total
                .fetch_add(accepted, Ordering::Relaxed);
        }
        if delivered > 0 {
            self.spec_accounting_delivered_total
                .fetch_add(delivered, Ordering::Relaxed);
        }
        if verified > 0 {
            self.spec_accounting_verified_total
                .fetch_add(verified, Ordering::Relaxed);
        }
    }

    /// Snapshot cumulative speculative decoding token accounting counters.
    pub fn spec_accounting(&self) -> SpecAccounting {
        SpecAccounting {
            proposed: self.spec_accounting_proposed_total.load(Ordering::Relaxed),
            accepted: self.spec_accounting_accepted_total.load(Ordering::Relaxed),
            delivered: self.spec_accounting_delivered_total.load(Ordering::Relaxed),
            verified: self.spec_accounting_verified_total.load(Ordering::Relaxed),
        }
    }

    /// Store the latest L3 V5 SSD prefix cache telemetry snapshot (lock-free; sanitizes rate).
    pub fn record_ssd_kv_metrics(&self, m: &SsdKvMetricsSnapshot) {
        let rate = sanitize_non_negative(m.last_restore_mib_per_s);
        self.ssd_kv_used_bytes.store(m.used_bytes, Ordering::Relaxed);
        self.ssd_kv_quota_bytes
            .store(m.quota_bytes, Ordering::Relaxed);
        self.ssd_kv_restore_bytes_total
            .store(m.restore_bytes_total, Ordering::Relaxed);
        self.ssd_kv_restore_mib_per_s_bits
            .store(rate.to_bits(), Ordering::Relaxed);
        self.ssd_kv_hit_tokens_total
            .store(m.hit_tokens_total, Ordering::Relaxed);
        self.ssd_kv_skipped_quota_total
            .store(m.skipped_quota_total, Ordering::Relaxed);
        self.ssd_kv_d2_defer_timeouts_total
            .store(m.d2_defer_timeouts_total, Ordering::Relaxed);
    }

    /// Read the latest L3 V5 SSD prefix cache telemetry snapshot (lock-free).
    pub fn ssd_kv_metrics(&self) -> SsdKvMetricsSnapshot {
        let raw_rate = f64::from_bits(self.ssd_kv_restore_mib_per_s_bits.load(Ordering::Relaxed));
        SsdKvMetricsSnapshot {
            used_bytes: self.ssd_kv_used_bytes.load(Ordering::Relaxed),
            quota_bytes: self.ssd_kv_quota_bytes.load(Ordering::Relaxed),
            restore_bytes_total: self.ssd_kv_restore_bytes_total.load(Ordering::Relaxed),
            last_restore_mib_per_s: sanitize_non_negative(raw_rate),
            hit_tokens_total: self.ssd_kv_hit_tokens_total.load(Ordering::Relaxed),
            skipped_quota_total: self.ssd_kv_skipped_quota_total.load(Ordering::Relaxed),
            d2_defer_timeouts_total: self.ssd_kv_d2_defer_timeouts_total.load(Ordering::Relaxed),
        }
    }

    /// Render the 7 v0.2.2.0 L3 V5 SSD prefix cache Prometheus metric families.
    pub fn render_ssd_kv_prometheus_lines(&self, model_name: &str) -> String {
        let m = escape_prom_label(model_name);
        let ssd = self.ssd_kv_metrics();
        let mut out = String::with_capacity(1024);
        let _ = write!(
            out,
            "# HELP sm75_ssd_kv_used_bytes Current L3 V5 SSD prefix cache disk usage in bytes.\n\
             # TYPE sm75_ssd_kv_used_bytes gauge\n\
             sm75_ssd_kv_used_bytes{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP sm75_ssd_kv_quota_bytes Configured L3 V5 SSD prefix cache disk quota in bytes.\n\
             # TYPE sm75_ssd_kv_quota_bytes gauge\n\
             sm75_ssd_kv_quota_bytes{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP sm75_ssd_kv_restore_bytes_total Cumulative bytes restored from L3 V5 SSD prefix cache.\n\
             # TYPE sm75_ssd_kv_restore_bytes_total counter\n\
             sm75_ssd_kv_restore_bytes_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP sm75_ssd_kv_restore_mib_per_s Last measured L3 V5 SSD prefix cache restore throughput in MiB/s.\n\
             # TYPE sm75_ssd_kv_restore_mib_per_s gauge\n\
             sm75_ssd_kv_restore_mib_per_s{{engine=\"0\",model_name=\"{m}\"}} {:.3}\n\
             # HELP sm75_ssd_kv_hit_tokens_total Cumulative prompt tokens restored from L3 V5 SSD prefix cache.\n\
             # TYPE sm75_ssd_kv_hit_tokens_total counter\n\
             sm75_ssd_kv_hit_tokens_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP sm75_ssd_kv_skipped_quota_total Cumulative L3 V5 SSD prefix cache writes skipped due to disk quota.\n\
             # TYPE sm75_ssd_kv_skipped_quota_total counter\n\
             sm75_ssd_kv_skipped_quota_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP sm75_ssd_kv_d2_defer_timeouts_total Cumulative D2 staging defer timeouts in the L3 V5 SSD write coordinator.\n\
             # TYPE sm75_ssd_kv_d2_defer_timeouts_total counter\n\
             sm75_ssd_kv_d2_defer_timeouts_total{{engine=\"0\",model_name=\"{m}\"}} {}\n",
            ssd.used_bytes,
            ssd.quota_bytes,
            ssd.restore_bytes_total,
            ssd.last_restore_mib_per_s,
            ssd.hit_tokens_total,
            ssd.skipped_quota_total,
            ssd.d2_defer_timeouts_total,
        );
        out
    }

    #[inline]
    pub fn elapsed_secs(&self) -> u64 {
        self.created_instant.elapsed().as_secs()
    }

    /// Live/recent Prefill throughput (tok/s) and mode (Ultra Scheme A).
    pub fn prefill_throughput(&self) -> (f64, ThroughputMode) {
        self.prefill_throughput_at(self.elapsed_secs())
    }

    /// Deterministic time-indexed Prefill throughput (tok/s) and mode.
    pub fn prefill_throughput_at(&self, now_sec: u64) -> (f64, ThroughputMode) {
        if self.prefill_window.has_recorded() {
            return self.prefill_window.rate_at(now_sec);
        }
        let prefill_us = self.prefill_sum_us.load(Ordering::Relaxed);
        let prompt_toks = self.prompt_tokens_total.load(Ordering::Relaxed);
        let cached = self
            .prompt_tokens_cached_total
            .load(Ordering::Relaxed)
            .max(self.prefix_cache_hits_total.load(Ordering::Relaxed))
            .min(prompt_toks);
        let computed = prompt_toks.saturating_sub(cached);
        if prefill_us > 0 && computed > 0 {
            let rate = (computed as f64) * 1e6 / (prefill_us as f64);
            (sanitize_non_negative(rate), ThroughputMode::Recent)
        } else {
            (0.0, ThroughputMode::Idle)
        }
    }

    /// Live/recent Decode throughput (tok/s) and mode (Ultra Scheme A).
    pub fn decode_throughput(&self) -> (f64, ThroughputMode) {
        self.decode_throughput_at(self.elapsed_secs())
    }

    /// Deterministic time-indexed Decode throughput (tok/s) and mode.
    pub fn decode_throughput_at(&self, now_sec: u64) -> (f64, ThroughputMode) {
        if self.decode_window.has_recorded() {
            return self.decode_window.rate_at(now_sec);
        }
        let decode_us = self.decode_sum_us.load(Ordering::Relaxed);
        let gen_toks = self.generation_tokens_total.load(Ordering::Relaxed);
        if decode_us > 0 && gen_toks > 0 {
            let rate = (gen_toks as f64) * 1e6 / (decode_us as f64);
            (sanitize_non_negative(rate), ThroughputMode::Recent)
        } else {
            (0.0, ThroughputMode::Idle)
        }
    }

    pub fn spec_snapshot(&self, method: &str) -> SpecDecodeSnapshot {
        let drafts = self.spec_num_drafts_total.load(Ordering::Relaxed);
        let draft_toks = self.spec_num_draft_tokens_total.load(Ordering::Relaxed);
        let accepted = self.spec_num_accepted_tokens_total.load(Ordering::Relaxed);
        let k = self.active_spec_k.load(Ordering::Relaxed).min(16) as usize;
        let per_pos = self.spec_accepted_by_pos[..k]
            .iter()
            .map(|a| a.load(Ordering::Relaxed))
            .collect();
        SpecDecodeSnapshot {
            engine_runtime: "sm75-rt".to_string(),
            method: method.to_string(),
            num_drafts: drafts,
            num_draft_tokens: draft_toks,
            num_accepted_tokens: accepted,
            draft_acceptance_rate: if draft_toks > 0 {
                accepted as f64 / draft_toks as f64
            } else {
                0.0
            },
            mean_acceptance_length: if drafts > 0 {
                1.0 + (accepted as f64 / drafts as f64)
            } else {
                1.0
            },
            accepted_per_position: per_pos,
        }
    }

    fn derive_telemetry(&self, ctx: &MetricsRenderContext, now_sec: u64) -> DerivedTelemetry {
        let (running, waiting, kv_usage_ratio) =
            if let Some((sum_run, sum_wait, sum_used, sum_total)) = self.aggregated_island_gauges()
            {
                let ratio = if sum_total > 0 {
                    (sum_used as f64 / sum_total as f64).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (sum_run, sum_wait, ratio)
            } else {
                let running = self.num_requests_running.load(Ordering::Relaxed);
                let waiting = self.num_requests_waiting.load(Ordering::Relaxed);
                let permille_ratio =
                    self.kv_cache_usage_permille.load(Ordering::Relaxed) as f64 / 1000.0;
                let block_ratio = if ctx.kv.total_blocks > 0 {
                    (ctx.kv.used_blocks as f64 / ctx.kv.total_blocks as f64).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let kv_usage_ratio = if permille_ratio > 0.0 {
                    permille_ratio.clamp(0.0, 1.0)
                } else {
                    block_ratio
                };
                (running, waiting, kv_usage_ratio)
            };

        let prompt_toks = self.prompt_tokens_total.load(Ordering::Relaxed);
        let gen_toks = self.generation_tokens_total.load(Ordering::Relaxed);
        let prefix_q = self
            .prefix_cache_queries_total
            .load(Ordering::Relaxed)
            .max(ctx.kv.prefix_query_tokens);
        let prefix_h = self
            .prefix_cache_hits_total
            .load(Ordering::Relaxed)
            .max(ctx.kv.prefix_hit_tokens);
        let preempt = self
            .num_preemptions_total
            .load(Ordering::Relaxed)
            .max(ctx.kv.preemptions);
        let stop_n = self.request_success_stop_total.load(Ordering::Relaxed);
        let len_n = self.request_success_length_total.load(Ordering::Relaxed);
        let abort_n = self.request_success_abort_total.load(Ordering::Relaxed);
        let drafts = self.spec_num_drafts_total.load(Ordering::Relaxed);
        let draft_toks = self.spec_num_draft_tokens_total.load(Ordering::Relaxed);
        let acc_toks = self.spec_num_accepted_tokens_total.load(Ordering::Relaxed);

        let gpu_to_cpu_bytes = self
            .cpu_kv_saved_bytes_total
            .load(Ordering::Relaxed)
            .max(ctx.kv.gpu_to_cpu_bytes);
        let cpu_to_gpu_bytes = self
            .cpu_kv_restored_bytes_total
            .load(Ordering::Relaxed)
            .max(ctx.kv.cpu_to_gpu_bytes);
        let store_time_s = self.cpu_kv_saved_time_us_total.load(Ordering::Relaxed) as f64 / 1e6;
        let load_time_s = self.cpu_kv_restored_time_us_total.load(Ordering::Relaxed) as f64 / 1e6;

        let cpu_kv_bytes = ctx.kv.cpu_kv_bytes;
        let tp = ctx.tp.max(1) as u64;
        let page_size = ctx.kv.page_size.max(16) as u64;
        let gpu_total_bytes = ctx.kv.gpu_kv_bytes_per_rank.saturating_mul(tp);
        let bytes_per_tok = if ctx.kv.total_gpu_kv_tokens > 0 && gpu_total_bytes > 0 {
            gpu_total_bytes as f64 / ctx.kv.total_gpu_kv_tokens as f64
        } else {
            0.0
        };
        let cpu_kv_tokens = if cpu_kv_bytes > 0 && bytes_per_tok > 0.0 {
            ((cpu_kv_bytes as f64 / bytes_per_tok).round() as u64 / page_size) * page_size
        } else {
            0
        };
        let cpu_num_chunks = if cpu_kv_tokens > 0 {
            cpu_kv_tokens / page_size
        } else {
            0
        };

        let raw_cached = self
            .prompt_tokens_cached_total
            .load(Ordering::Relaxed)
            .max(prefix_h);
        let cached_prompt_toks = raw_cached.min(prompt_toks);

        let inferred_host_toks = if cpu_to_gpu_bytes > 0 && bytes_per_tok > 0.0 {
            (cpu_to_gpu_bytes as f64 / bytes_per_tok).round() as u64
        } else {
            0
        };
        let host_cached_toks = self
            .prompt_tokens_cached_host_total
            .load(Ordering::Relaxed)
            .max(inferred_host_toks)
            .min(cached_prompt_toks);
        let explicit_device = self
            .prompt_tokens_cached_device_total
            .load(Ordering::Relaxed);
        let device_cached_toks = if explicit_device > 0 {
            explicit_device.min(cached_prompt_toks.saturating_sub(host_cached_toks))
        } else {
            cached_prompt_toks.saturating_sub(host_cached_toks)
        };
        let local_compute_toks = prompt_toks.saturating_sub(device_cached_toks + host_cached_toks);

        let ext_prefix_h = self
            .external_prefix_cache_hits_total
            .load(Ordering::Relaxed)
            .max(host_cached_toks);
        let ext_prefix_q = self
            .external_prefix_cache_queries_total
            .load(Ordering::Relaxed)
            .max(if cpu_kv_bytes > 0 { prefix_q } else { 0 })
            .max(ext_prefix_h);

        let cpu_used_bytes = self
            .cpu_kv_used_bytes
            .load(Ordering::Relaxed)
            .max(gpu_to_cpu_bytes.min(cpu_kv_bytes));
        let cpu_usage_ratio = if cpu_kv_bytes > 0 {
            (cpu_used_bytes as f64 / cpu_kv_bytes as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let cpu_write_usage_ratio = if cpu_kv_bytes > 0 && gpu_to_cpu_bytes > 0 {
            (gpu_to_cpu_bytes.min(cpu_kv_bytes) as f64 / cpu_kv_bytes as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let cpu_read_usage_ratio = if cpu_kv_bytes > 0 && cpu_to_gpu_bytes > 0 {
            (cpu_to_gpu_bytes.min(cpu_kv_bytes) as f64 / cpu_kv_bytes as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let cpu_alloc_sum = self
            .cpu_kv_alloc_size_sum_bytes
            .load(Ordering::Relaxed)
            .max(gpu_to_cpu_bytes);
        let cpu_alloc_count = self.cpu_kv_alloc_size_count.load(Ordering::Relaxed).max(
            if gpu_to_cpu_bytes > 0 && bytes_per_tok > 0.0 {
                let blk_bytes = (bytes_per_tok * page_size as f64).max(1.0);
                ((gpu_to_cpu_bytes as f64) / blk_bytes).ceil() as u64
            } else {
                0
            },
        );
        let cpu_evictions = self.cpu_kv_chunk_evictions_total.load(Ordering::Relaxed);
        let cpu_alloc_failures = self.cpu_kv_alloc_failures_total.load(Ordering::Relaxed);

        let (prefill_tok_per_s, prefill_mode) = self.prefill_throughput_at(now_sec);
        let (decode_tok_per_s, decode_mode) = self.decode_throughput_at(now_sec);

        DerivedTelemetry {
            running,
            waiting,
            kv_usage_ratio,
            prompt_toks,
            cached_prompt_toks,
            device_cached_toks,
            host_cached_toks,
            local_compute_toks,
            gen_toks,
            prefix_q,
            prefix_h,
            ext_prefix_q,
            ext_prefix_h,
            preempt,
            stop_n,
            len_n,
            abort_n,
            drafts,
            draft_toks,
            acc_toks,
            gpu_to_cpu_bytes,
            cpu_to_gpu_bytes,
            store_time_s,
            load_time_s,
            cpu_kv_bytes,
            cpu_kv_tokens,
            cpu_num_chunks,
            cpu_usage_ratio,
            cpu_write_usage_ratio,
            cpu_read_usage_ratio,
            cpu_alloc_sum,
            cpu_alloc_count,
            cpu_evictions,
            cpu_alloc_failures,
            prefill_tok_per_s,
            prefill_mode,
            decode_tok_per_s,
            decode_mode,
            pool3_saves: self.pool3_checkpoint_saves_total.load(Ordering::Relaxed),
            pool3_restores: self.pool3_checkpoint_restores_total.load(Ordering::Relaxed),
            pool3_evictions: self.pool3_checkpoint_evictions_total.load(Ordering::Relaxed),
        }
    }

    fn resolve_time_histogram<const N: usize>(
        hist: &AtomicHistogram<N>,
        bounds: &[u64; N],
        legacy_sum_us: u64,
        legacy_count: u64,
    ) -> ([u64; N], u64, f64) {
        let (cum, total, sum_us) = hist.snapshot();
        if total > 0 {
            return (cum, total, sum_us as f64 / 1e6);
        }
        if let Some(mean_us) = legacy_sum_us.checked_div(legacy_count) {
            let idx = bounds.partition_point(|&b| b < mean_us);
            let mut synth = [0u64; N];
            for slot in synth.iter_mut().skip(idx) {
                *slot = legacy_count;
            }
            return (synth, legacy_count, legacy_sum_us as f64 / 1e6);
        }
        ([0u64; N], 0, 0.0)
    }

    fn resolve_token_histogram<const N: usize>(
        hist: &AtomicHistogram<N>,
        bounds: &[u64; N],
        fallback_total_tokens: u64,
        fallback_completed_reqs: u64,
    ) -> ([u64; N], u64, f64) {
        let (cum, total, sum_toks) = hist.snapshot();
        if total > 0 {
            return (cum, total, sum_toks as f64);
        }
        if fallback_completed_reqs > 0 && fallback_total_tokens > 0 {
            let mean_toks = fallback_total_tokens / fallback_completed_reqs;
            let idx = bounds.partition_point(|&b| b < mean_toks);
            let mut synth = [0u64; N];
            for slot in synth.iter_mut().skip(idx) {
                *slot = fallback_completed_reqs;
            }
            return (synth, fallback_completed_reqs, fallback_total_tokens as f64);
        }
        ([0u64; N], 0, 0.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn push_histogram<const N: usize>(
        out: &mut String,
        name: &str,
        help: &str,
        model_escaped: &str,
        labels: &[&str; N],
        cum: &[u64; N],
        total: u64,
        sum: f64,
    ) {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} histogram");
        for i in 0..N {
            let le = labels[i];
            let v = cum[i];
            let _ = writeln!(
                out,
                "{name}_bucket{{engine=\"0\",le=\"{le}\",model_name=\"{model_escaped}\"}} {v}"
            );
        }
        let _ = writeln!(
            out,
            "{name}_bucket{{engine=\"0\",le=\"+Inf\",model_name=\"{model_escaped}\"}} {total}"
        );
        let _ = writeln!(
            out,
            "{name}_sum{{engine=\"0\",model_name=\"{model_escaped}\"}} {:.6}",
            sanitize_non_negative(sum)
        );
        let _ = writeln!(
            out,
            "{name}_count{{engine=\"0\",model_name=\"{model_escaped}\"}} {total}"
        );
    }

    /// Render the backward-compatible 54-group Prometheus `/metrics` v3 exposition
    /// using default runtime context.
    pub fn render_prometheus(&self, model_name: &str) -> String {
        let ctx = MetricsRenderContext::default();
        self.render_prometheus_v3(model_name, &ctx)
    }

    /// Render the complete 54-group Prometheus `/metrics` v3 exposition backed by live
    /// `EngineMetrics`, `KvPoolStats`, `Sm75Config`, DP topology, Pool3, and `pstated` state.
    pub fn render_prometheus_v3(&self, model_name: &str, ctx: &MetricsRenderContext) -> String {
        self.render_prometheus_v3_at(model_name, ctx, self.elapsed_secs())
    }

    /// Deterministic time-indexed variant of [`Self::render_prometheus_v3`].
    pub fn render_prometheus_v3_at(
        &self,
        model_name: &str,
        ctx: &MetricsRenderContext,
        now_sec: u64,
    ) -> String {
        let m = escape_prom_label(model_name);
        let d = self.derive_telemetry(ctx, now_sec);
        let completed_reqs = d.stop_n.saturating_add(d.len_n).saturating_add(d.abort_n);

        let arch = escape_prom_label(&ctx.arch);
        let quant = escape_prom_label(&ctx.quant);
        let kv_dtype = escape_prom_label(&ctx.kv_dtype);
        let spec_method = escape_prom_label(&ctx.spec_method);
        let version = escape_prom_label(&ctx.version);
        let offload_gib_label = if d.cpu_kv_bytes > 0 {
            format!("{:.1}", d.cpu_kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
        } else {
            "None".to_string()
        };
        let block_size = ctx.kv.page_size.max(16);
        let awake_val = u8::from(!ctx.sleeping);
        let sleep_offload_val = u8::from(ctx.sleeping);

        let mut out = String::with_capacity(24 * 1024);

        // Groups 1-6: Scheduler, engine lifecycle & KV configuration
        let _ = write!(
            out,
            "# HELP vllm:num_requests_running Number of requests in model execution batches.\n\
             # TYPE vllm:num_requests_running gauge\n\
             vllm:num_requests_running{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:num_requests_waiting Number of requests waiting in the scheduler queue.\n\
             # TYPE vllm:num_requests_waiting gauge\n\
             vllm:num_requests_waiting{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:kv_cache_usage_perc GPU KV cache usage ratio in [0.0, 1.0].\n\
             # TYPE vllm:kv_cache_usage_perc gauge\n\
             vllm:kv_cache_usage_perc{{engine=\"0\",model_name=\"{m}\"}} {:.6}\n\
             # HELP vllm:cache_config_info GPU KV cache pool geometry and configuration.\n\
             # TYPE vllm:cache_config_info gauge\n\
             vllm:cache_config_info{{block_size=\"{block_size}\",cache_dtype=\"{kv_dtype}\",enable_prefix_caching=\"True\",engine=\"0\",kv_cache_size_tokens=\"{}\",kv_offloading_size=\"{offload_gib_label}\",model_name=\"{m}\",num_gpu_blocks=\"{}\"}} 1\n\
             # HELP vllm:engine_sleep_state Current engine sleep state.\n\
             # TYPE vllm:engine_sleep_state gauge\n\
             vllm:engine_sleep_state{{engine=\"0\",model_name=\"{m}\",sleep_state=\"awake\"}} {awake_val}\n\
             vllm:engine_sleep_state{{engine=\"0\",model_name=\"{m}\",sleep_state=\"weights_offloaded\"}} {sleep_offload_val}\n\
             vllm:engine_sleep_state{{engine=\"0\",model_name=\"{m}\",sleep_state=\"discard_all\"}} 0\n\
             # HELP vllm:num_preemptions_total Cumulative number of scheduler request preemptions.\n\
             # TYPE vllm:num_preemptions_total counter\n\
             vllm:num_preemptions_total{{engine=\"0\",model_name=\"{m}\"}} {}\n",
            d.running,
            d.waiting,
            d.kv_usage_ratio,
            ctx.kv.total_gpu_kv_tokens,
            ctx.kv.total_blocks,
            d.preempt,
        );

        // Groups 7-15: Token counters & tiered prefix cache
        let _ = write!(
            out,
            "# HELP vllm:prompt_tokens_total Number of prefill prompt tokens processed.\n\
             # TYPE vllm:prompt_tokens_total counter\n\
             vllm:prompt_tokens_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:prompt_tokens_created Creation Unix timestamp of the prompt token counter.\n\
             # TYPE vllm:prompt_tokens_created gauge\n\
             vllm:prompt_tokens_created{{engine=\"0\",model_name=\"{m}\"}} {}.0\n\
             # HELP vllm:prompt_tokens_cached_total Number of prompt tokens reused from prefix caches.\n\
             # TYPE vllm:prompt_tokens_cached_total counter\n\
             vllm:prompt_tokens_cached_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:prompt_tokens_by_source_total Prompt tokens partitioned by compute/cache source.\n\
             # TYPE vllm:prompt_tokens_by_source_total counter\n\
             vllm:prompt_tokens_by_source_total{{engine=\"0\",model_name=\"{m}\",source=\"local_compute\"}} {}\n\
             vllm:prompt_tokens_by_source_total{{engine=\"0\",model_name=\"{m}\",source=\"local_cache_hit\"}} {}\n\
             vllm:prompt_tokens_by_source_total{{engine=\"0\",model_name=\"{m}\",source=\"external_kv_transfer\"}} {}\n\
             # HELP vllm:prompt_tokens_cached_by_source_total Cached prompt tokens by storage tier.\n\
             # TYPE vllm:prompt_tokens_cached_by_source_total counter\n\
             vllm:prompt_tokens_cached_by_source_total{{engine=\"0\",model_name=\"{m}\",source=\"device\"}} {}\n\
             vllm:prompt_tokens_cached_by_source_total{{engine=\"0\",model_name=\"{m}\",source=\"host\"}} {}\n\
             # HELP vllm:generation_tokens_total Number of generation output tokens emitted.\n\
             # TYPE vllm:generation_tokens_total counter\n\
             vllm:generation_tokens_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:request_success_total Count of completed requests by finish reason.\n\
             # TYPE vllm:request_success_total counter\n\
             vllm:request_success_total{{engine=\"0\",finished_reason=\"stop\",model_name=\"{m}\"}} {}\n\
             vllm:request_success_total{{engine=\"0\",finished_reason=\"length\",model_name=\"{m}\"}} {}\n\
             vllm:request_success_total{{engine=\"0\",finished_reason=\"abort\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:prefix_cache_queries_total Total tokens queried against the GPU prefix cache.\n\
             # TYPE vllm:prefix_cache_queries_total counter\n\
             vllm:prefix_cache_queries_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:prefix_cache_hits_total Total tokens hitting the GPU prefix cache.\n\
             # TYPE vllm:prefix_cache_hits_total counter\n\
             vllm:prefix_cache_hits_total{{engine=\"0\",model_name=\"{m}\"}} {}\n",
            d.prompt_toks,
            self.created_unix_secs,
            d.cached_prompt_toks,
            d.local_compute_toks,
            d.device_cached_toks,
            d.host_cached_toks,
            d.device_cached_toks,
            d.host_cached_toks,
            d.gen_toks,
            d.stop_n,
            d.len_n,
            d.abort_n,
            d.prefix_q,
            d.prefix_h,
        );

        // Groups 16-32: External prefix cache & Tier-2 CPU KV offload
        let _ = write!(
            out,
            "# HELP vllm:external_prefix_cache_queries_total Total tokens queried against Tier-2 CPU prefix cache.\n\
             # TYPE vllm:external_prefix_cache_queries_total counter\n\
             vllm:external_prefix_cache_queries_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:external_prefix_cache_hits_total Total tokens restored from Tier-2 CPU prefix cache.\n\
             # TYPE vllm:external_prefix_cache_hits_total counter\n\
             vllm:external_prefix_cache_hits_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:kv_offload_config_info Native Tier-2 pinned CPU KV offload capacity metadata.\n\
             # TYPE vllm:kv_offload_config_info gauge\n",
            d.ext_prefix_q,
            d.ext_prefix_h,
        );
        if d.cpu_kv_bytes > 0 {
            let _ = writeln!(
                out,
                "vllm:kv_offload_config_info{{cpu_kv_cache_size_bytes=\"{}\",cpu_kv_cache_size_tokens=\"{}\",cpu_num_chunks=\"{}\",engine=\"0\",model_name=\"{m}\"}} 1",
                d.cpu_kv_bytes, d.cpu_kv_tokens, d.cpu_num_chunks
            );
        }
        let _ = write!(
            out,
            "# HELP vllm:kv_offload_total_bytes_total Total KV offload transfer bytes by direction.\n\
             # TYPE vllm:kv_offload_total_bytes_total counter\n\
             vllm:kv_offload_total_bytes_total{{engine=\"0\",model_name=\"{m}\",transfer_type=\"GPU_to_CPU\"}} {}\n\
             vllm:kv_offload_total_bytes_total{{engine=\"0\",model_name=\"{m}\",transfer_type=\"CPU_to_GPU\"}} {}\n\
             # HELP vllm:kv_offload_total_time_total Total KV offload transfer time in seconds by direction.\n\
             # TYPE vllm:kv_offload_total_time_total counter\n\
             vllm:kv_offload_total_time_total{{engine=\"0\",model_name=\"{m}\",transfer_type=\"GPU_to_CPU\"}} {:.6}\n\
             vllm:kv_offload_total_time_total{{engine=\"0\",model_name=\"{m}\",transfer_type=\"CPU_to_GPU\"}} {:.6}\n\
             # HELP vllm:kv_offload_load_bytes_total Total KV bytes restored from CPU RAM to GPU.\n\
             # TYPE vllm:kv_offload_load_bytes_total counter\n\
             vllm:kv_offload_load_bytes_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:kv_offload_load_time_total Total CPU to GPU KV restore duration in seconds.\n\
             # TYPE vllm:kv_offload_load_time_total counter\n\
             vllm:kv_offload_load_time_total{{engine=\"0\",model_name=\"{m}\"}} {:.6}\n\
             # HELP vllm:kv_offload_store_bytes_total Total KV bytes offloaded from GPU to CPU RAM.\n\
             # TYPE vllm:kv_offload_store_bytes_total counter\n\
             vllm:kv_offload_store_bytes_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:kv_offload_store_time_total Total GPU to CPU KV offload duration in seconds.\n\
             # TYPE vllm:kv_offload_store_time_total counter\n\
             vllm:kv_offload_store_time_total{{engine=\"0\",model_name=\"{m}\"}} {:.6}\n\
             # HELP vllm:kv_offload_cpu_cache_usage_perc Tier-2 CPU KV cache pool occupancy ratio in [0.0, 1.0].\n\
             # TYPE vllm:kv_offload_cpu_cache_usage_perc gauge\n\
             vllm:kv_offload_cpu_cache_usage_perc{{engine=\"0\",model_name=\"{m}\"}} {:.6}\n\
             # HELP vllm:kv_offload_cpu_cache_write_usage_perc Tier-2 CPU KV write/spill ratio in [0.0, 1.0].\n\
             # TYPE vllm:kv_offload_cpu_cache_write_usage_perc gauge\n\
             vllm:kv_offload_cpu_cache_write_usage_perc{{engine=\"0\",model_name=\"{m}\"}} {:.6}\n\
             # HELP vllm:kv_offload_cpu_cache_read_usage_perc Tier-2 CPU KV read/restore ratio in [0.0, 1.0].\n\
             # TYPE vllm:kv_offload_cpu_cache_read_usage_perc gauge\n\
             vllm:kv_offload_cpu_cache_read_usage_perc{{engine=\"0\",model_name=\"{m}\"}} {:.6}\n\
             # HELP vllm:kv_offload_cpu_allocation_size Summary of CPU KV offload block allocations in bytes.\n\
             # TYPE vllm:kv_offload_cpu_allocation_size summary\n\
             vllm:kv_offload_cpu_allocation_size_sum{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             vllm:kv_offload_cpu_allocation_size_count{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:kv_offload_cpu_chunk_evictions_total Total LRU chunks evicted from Tier-2 CPU KV cache.\n\
             # TYPE vllm:kv_offload_cpu_chunk_evictions_total counter\n\
             vllm:kv_offload_cpu_chunk_evictions_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:kv_offload_allocation_failure_total Total Tier-2 CPU KV offload allocation failures.\n\
             # TYPE vllm:kv_offload_allocation_failure_total counter\n\
             vllm:kv_offload_allocation_failure_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:cpu_kv_offload_saved_bytes_total Total GPU to CPU KV offload bytes (sm75-rt compat).\n\
             # TYPE vllm:cpu_kv_offload_saved_bytes_total counter\n\
             vllm:cpu_kv_offload_saved_bytes_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:cpu_kv_offload_restored_bytes_total Total CPU to GPU KV restore bytes (sm75-rt compat).\n\
             # TYPE vllm:cpu_kv_offload_restored_bytes_total counter\n\
             vllm:cpu_kv_offload_restored_bytes_total{{engine=\"0\",model_name=\"{m}\"}} {}\n",
            d.gpu_to_cpu_bytes,
            d.cpu_to_gpu_bytes,
            d.store_time_s,
            d.load_time_s,
            d.cpu_to_gpu_bytes,
            d.load_time_s,
            d.gpu_to_cpu_bytes,
            d.store_time_s,
            d.cpu_usage_ratio,
            d.cpu_write_usage_ratio,
            d.cpu_read_usage_ratio,
            d.cpu_alloc_sum,
            d.cpu_alloc_count,
            d.cpu_evictions,
            d.cpu_alloc_failures,
            d.gpu_to_cpu_bytes,
            d.cpu_to_gpu_bytes,
        );

        // Groups 33-36: Speculative decoding telemetry
        let _ = write!(
            out,
            "# HELP vllm:spec_decode_num_drafts_total Number of speculative decoding verification rounds.\n\
             # TYPE vllm:spec_decode_num_drafts_total counter\n\
             vllm:spec_decode_num_drafts_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:spec_decode_num_draft_tokens_total Total draft tokens proposed.\n\
             # TYPE vllm:spec_decode_num_draft_tokens_total counter\n\
             vllm:spec_decode_num_draft_tokens_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:spec_decode_num_accepted_tokens_total Total draft tokens accepted.\n\
             # TYPE vllm:spec_decode_num_accepted_tokens_total counter\n\
             vllm:spec_decode_num_accepted_tokens_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP vllm:spec_decode_num_accepted_tokens_per_pos_total Accepted speculative tokens by draft position.\n\
             # TYPE vllm:spec_decode_num_accepted_tokens_per_pos_total counter\n",
            d.drafts, d.draft_toks, d.acc_toks,
        );
        let k = self
            .active_spec_k
            .load(Ordering::Relaxed)
            .max(ctx.num_spec_tokens as u64)
            .min(16) as usize;
        for (pos, counter) in self.spec_accepted_by_pos.iter().enumerate().take(k) {
            let v = counter.load(Ordering::Relaxed);
            let _ = writeln!(
                out,
                "vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine=\"0\",model_name=\"{m}\",position=\"{pos}\"}} {v}"
            );
        }

        // Groups 37-47: Latency & token-length histograms
        let (ttft_cum, ttft_n, ttft_sum) = Self::resolve_time_histogram(
            &self.ttft_hist,
            &TTFT_BUCKETS_US,
            self.ttft_sum_us.load(Ordering::Relaxed),
            self.ttft_count.load(Ordering::Relaxed),
        );
        Self::push_histogram(
            &mut out,
            "vllm:time_to_first_token_seconds",
            "Histogram of time to first token in seconds.",
            &m,
            &TTFT_BUCKET_LABELS,
            &ttft_cum,
            ttft_n,
            ttft_sum,
        );

        let (itl_cum, itl_n, itl_sum) = Self::resolve_time_histogram(
            &self.itl_hist,
            &ITL_BUCKETS_US,
            self.tpot_sum_us.load(Ordering::Relaxed),
            self.tpot_count.load(Ordering::Relaxed),
        );
        Self::push_histogram(
            &mut out,
            "vllm:inter_token_latency_seconds",
            "Histogram of inter-token latency in seconds.",
            &m,
            &ITL_BUCKET_LABELS,
            &itl_cum,
            itl_n,
            itl_sum,
        );

        let (tpot_cum, tpot_n, tpot_sum) = Self::resolve_time_histogram(
            &self.tpot_hist,
            &ITL_BUCKETS_US,
            self.tpot_sum_us.load(Ordering::Relaxed),
            self.tpot_count.load(Ordering::Relaxed),
        );
        Self::push_histogram(
            &mut out,
            "vllm:request_time_per_output_token_seconds",
            "Histogram of per-request mean time per output token in seconds.",
            &m,
            &ITL_BUCKET_LABELS,
            &tpot_cum,
            tpot_n,
            tpot_sum,
        );
        Self::push_histogram(
            &mut out,
            "vllm:time_per_output_token_seconds",
            "Histogram of time per output token (TPOT) in seconds.",
            &m,
            &ITL_BUCKET_LABELS,
            &tpot_cum,
            tpot_n,
            tpot_sum,
        );

        let (e2e_cum, e2e_n, e2e_sum) = Self::resolve_time_histogram(
            &self.e2e_hist,
            &REQUEST_TIME_BUCKETS_US,
            self.e2e_sum_us.load(Ordering::Relaxed),
            self.e2e_count.load(Ordering::Relaxed),
        );
        Self::push_histogram(
            &mut out,
            "vllm:e2e_request_latency_seconds",
            "Histogram of end-to-end request latency in seconds.",
            &m,
            &REQUEST_TIME_BUCKET_LABELS,
            &e2e_cum,
            e2e_n,
            e2e_sum,
        );

        let (queue_cum, queue_n, queue_sum) = Self::resolve_time_histogram(
            &self.queue_hist,
            &REQUEST_TIME_BUCKETS_US,
            self.queue_sum_us.load(Ordering::Relaxed),
            self.queue_count.load(Ordering::Relaxed),
        );
        Self::push_histogram(
            &mut out,
            "vllm:request_queue_time_seconds",
            "Histogram of time spent waiting in request queue in seconds.",
            &m,
            &REQUEST_TIME_BUCKET_LABELS,
            &queue_cum,
            queue_n,
            queue_sum,
        );

        let (prefill_cum, prefill_n, prefill_sum) = Self::resolve_time_histogram(
            &self.prefill_time_hist,
            &REQUEST_TIME_BUCKETS_US,
            self.prefill_sum_us.load(Ordering::Relaxed),
            self.prefill_count.load(Ordering::Relaxed),
        );
        Self::push_histogram(
            &mut out,
            "vllm:request_prefill_time_seconds",
            "Histogram of request prefill phase duration in seconds.",
            &m,
            &REQUEST_TIME_BUCKET_LABELS,
            &prefill_cum,
            prefill_n,
            prefill_sum,
        );

        let (decode_cum, decode_n, decode_sum) = Self::resolve_time_histogram(
            &self.decode_time_hist,
            &REQUEST_TIME_BUCKETS_US,
            self.decode_sum_us.load(Ordering::Relaxed),
            self.decode_count.load(Ordering::Relaxed),
        );
        Self::push_histogram(
            &mut out,
            "vllm:request_decode_time_seconds",
            "Histogram of request decode phase duration in seconds.",
            &m,
            &REQUEST_TIME_BUCKET_LABELS,
            &decode_cum,
            decode_n,
            decode_sum,
        );

        let (prompt_len_cum, prompt_len_n, prompt_len_sum) = Self::resolve_token_histogram(
            &self.prompt_tokens_hist,
            &TOKEN_COUNT_BUCKETS,
            d.prompt_toks,
            completed_reqs,
        );
        Self::push_histogram(
            &mut out,
            "vllm:request_prompt_tokens",
            "Histogram of prompt token counts for completed requests.",
            &m,
            &TOKEN_COUNT_BUCKET_LABELS,
            &prompt_len_cum,
            prompt_len_n,
            prompt_len_sum,
        );

        let (gen_len_cum, gen_len_n, gen_len_sum) = Self::resolve_token_histogram(
            &self.gen_tokens_hist,
            &TOKEN_COUNT_BUCKETS,
            d.gen_toks,
            completed_reqs,
        );
        Self::push_histogram(
            &mut out,
            "vllm:request_generation_tokens",
            "Histogram of generated token counts for completed requests.",
            &m,
            &TOKEN_COUNT_BUCKET_LABELS,
            &gen_len_cum,
            gen_len_n,
            gen_len_sum,
        );

        let (comp_len_cum, comp_len_n, comp_len_sum) = Self::resolve_token_histogram(
            &self.prefill_computed_tokens_hist,
            &TOKEN_COUNT_BUCKETS,
            d.local_compute_toks,
            completed_reqs,
        );
        Self::push_histogram(
            &mut out,
            "vllm:request_prefill_kv_computed_tokens",
            "Histogram of newly computed (uncached) prompt tokens per prefill phase.",
            &m,
            &TOKEN_COUNT_BUCKET_LABELS,
            &comp_len_cum,
            comp_len_n,
            comp_len_sum,
        );

        // Groups 48-54: Native sm75-rt runtime, throughput, CPU KV, Pool3 & P8 telemetry
        let metrics_version = PROMETHEUS_METRICS_VERSION;
        let pstate_active = u8::from(ctx.pstate.mode == "active");
        let pstate_idle = u8::from(ctx.pstate.mode == "idle");
        let pstate_unknown = u8::from(!ctx.pstate.available);
        let _ = write!(
            out,
            "# HELP sm75_rt_info Build and topology metadata for the native sm75-rt Rust runtime.\n\
             # TYPE sm75_rt_info gauge\n\
             sm75_rt_info{{arch=\"{arch}\",dcp=\"{}\",dp=\"{}\",engine=\"0\",ep=\"{}\",kv_dtype=\"{kv_dtype}\",metrics_version=\"{metrics_version}\",model_name=\"{m}\",quant=\"{quant}\",runtime=\"sm75-rt\",spec_method=\"{spec_method}\",tp=\"{}\",version=\"{version}\"}} 1\n\
             # HELP sm75_prefill_tok_per_s Native rolling/recent Prefill throughput in tokens per second.\n\
             # TYPE sm75_prefill_tok_per_s gauge\n\
             sm75_prefill_tok_per_s{{engine=\"0\",mode=\"{}\",model_name=\"{m}\"}} {:.3}\n\
             # HELP sm75_decode_tok_per_s Native rolling/recent Decode throughput in tokens per second.\n\
             # TYPE sm75_decode_tok_per_s gauge\n\
             sm75_decode_tok_per_s{{engine=\"0\",mode=\"{}\",model_name=\"{m}\"}} {:.3}\n\
             # HELP sm75_cpu_kv_gpu_to_cpu_bytes_total Total KV bytes offloaded from GPU to Tier-2 pinned CPU RAM.\n\
             # TYPE sm75_cpu_kv_gpu_to_cpu_bytes_total counter\n\
             sm75_cpu_kv_gpu_to_cpu_bytes_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP sm75_cpu_kv_cpu_to_gpu_bytes_total Total KV bytes restored from Tier-2 pinned CPU RAM to GPU.\n\
             # TYPE sm75_cpu_kv_cpu_to_gpu_bytes_total counter\n\
             sm75_cpu_kv_cpu_to_gpu_bytes_total{{engine=\"0\",model_name=\"{m}\"}} {}\n\
             # HELP sm75_pool3_checkpoints_total Total Pool 3 GDN/PLE recurrent checkpoint operations.\n\
             # TYPE sm75_pool3_checkpoints_total counter\n\
             sm75_pool3_checkpoints_total{{engine=\"0\",model_name=\"{m}\",op=\"save\"}} {}\n\
             sm75_pool3_checkpoints_total{{engine=\"0\",model_name=\"{m}\",op=\"restore\"}} {}\n\
             sm75_pool3_checkpoints_total{{engine=\"0\",model_name=\"{m}\",op=\"evict\"}} {}\n\
             # HELP sm75_pstate_mode Current nvidia-pstated P8 power-management state (1 = active mode).\n\
             # TYPE sm75_pstate_mode gauge\n\
             sm75_pstate_mode{{engine=\"0\",mode=\"active\",model_name=\"{m}\"}} {pstate_active}\n\
             sm75_pstate_mode{{engine=\"0\",mode=\"idle\",model_name=\"{m}\"}} {pstate_idle}\n\
             sm75_pstate_mode{{engine=\"0\",mode=\"unknown\",model_name=\"{m}\"}} {pstate_unknown}\n",
            ctx.dcp,
            ctx.dp,
            ctx.ep,
            ctx.tp,
            d.prefill_mode.as_str(),
            d.prefill_tok_per_s,
            d.decode_mode.as_str(),
            d.decode_tok_per_s,
            d.gpu_to_cpu_bytes,
            d.cpu_to_gpu_bytes,
            d.pool3_saves,
            d.pool3_restores,
            d.pool3_evictions,
        );

        // v0.3.0 extension families (emitted after the canonical 54 core groups; zero-valued by default).
        let l2 = self.l2_state_metrics();
        let pack_hit = u8::from(self.pack_cache_hit.load(Ordering::Relaxed) != 0);
        let pack_load_s = sanitize_non_negative(
            self.pack_cache_load_us.load(Ordering::Relaxed) as f64 / 1_000_000.0,
        );
        let pack_bytes = self.pack_cache_bytes.load(Ordering::Relaxed);
        let spec_acc = self.spec_accounting();
        let _ = write!(
            out,
            "# HELP sm75_l2_state_slots L2 pinned-host recurrent state slot capacity and usage.\n\
             # TYPE sm75_l2_state_slots gauge\n\
             sm75_l2_state_slots{{engine=\"0\",kind=\"capacity\",model_name=\"{m}\"}} {}\n\
             sm75_l2_state_slots{{engine=\"0\",kind=\"used\",model_name=\"{m}\"}} {}\n\
             # HELP sm75_l2_state_ops_total Cumulative L2 pinned-host recurrent state operations.\n\
             # TYPE sm75_l2_state_ops_total counter\n\
             sm75_l2_state_ops_total{{engine=\"0\",model_name=\"{m}\",op=\"demote\"}} {}\n\
             sm75_l2_state_ops_total{{engine=\"0\",model_name=\"{m}\",op=\"zero_copy_demote\"}} {}\n\
             sm75_l2_state_ops_total{{engine=\"0\",model_name=\"{m}\",op=\"promote\"}} {}\n\
             sm75_l2_state_ops_total{{engine=\"0\",model_name=\"{m}\",op=\"hit\"}} {}\n\
             sm75_l2_state_ops_total{{engine=\"0\",model_name=\"{m}\",op=\"evict\"}} {}\n\
             # HELP sm75_pack_cache_hit Whether startup loaded model weights from the pack cache (1 = hit).\n\
             # TYPE sm75_pack_cache_hit gauge\n\
             sm75_pack_cache_hit{{engine=\"0\",model_name=\"{m}\"}} {pack_hit}\n\
             # HELP sm75_pack_cache_load_seconds Startup pack-cache load duration in seconds.\n\
             # TYPE sm75_pack_cache_load_seconds gauge\n\
             sm75_pack_cache_load_seconds{{engine=\"0\",model_name=\"{m}\"}} {pack_load_s:.6}\n\
             # HELP sm75_pack_cache_bytes Size of the startup pack-cache payload in bytes.\n\
             # TYPE sm75_pack_cache_bytes gauge\n\
             sm75_pack_cache_bytes{{engine=\"0\",model_name=\"{m}\"}} {pack_bytes}\n\
             # HELP sm75_spec_accounting_tokens_total End-to-end speculative token accounting counters.\n\
             # TYPE sm75_spec_accounting_tokens_total counter\n\
             sm75_spec_accounting_tokens_total{{engine=\"0\",model_name=\"{m}\",stage=\"proposed\"}} {}\n\
             sm75_spec_accounting_tokens_total{{engine=\"0\",model_name=\"{m}\",stage=\"accepted\"}} {}\n\
             sm75_spec_accounting_tokens_total{{engine=\"0\",model_name=\"{m}\",stage=\"delivered\"}} {}\n\
             sm75_spec_accounting_tokens_total{{engine=\"0\",model_name=\"{m}\",stage=\"verified\"}} {}\n",
            l2.capacity,
            l2.used,
            l2.demotes,
            l2.zero_copy_demotes,
            l2.promotes,
            l2.hits,
            l2.evictions,
            spec_acc.proposed,
            spec_acc.accepted,
            spec_acc.delivered,
            spec_acc.verified,
        );

        let (swa_cap, swa_used, swa_bytes, global_bytes, swa_rollbacks) = self.swa_ring_metrics();
        if ctx.arch == "muse_glimmer_1_5_30b" || swa_cap > 0 || swa_bytes > 0 || global_bytes > 0 {
            let _ = write!(
                out,
                "# HELP sm75_swa_ring_slots Pool 1A fixed FP16 sliding-window attention ring slot capacity and usage.\n\
                 # TYPE sm75_swa_ring_slots gauge\n\
                 sm75_swa_ring_slots{{engine=\"0\",kind=\"capacity\",model_name=\"{m}\"}} {swa_cap}\n\
                 sm75_swa_ring_slots{{engine=\"0\",kind=\"used\",model_name=\"{m}\"}} {swa_used}\n\
                 # HELP sm75_hybrid_kv_bytes_per_rank Per-rank GPU memory allocated to SWA ring and global paged KV pools.\n\
                 # TYPE sm75_hybrid_kv_bytes_per_rank gauge\n\
                 sm75_hybrid_kv_bytes_per_rank{{engine=\"0\",model_name=\"{m}\",pool=\"swa_ring\"}} {swa_bytes}\n\
                 sm75_hybrid_kv_bytes_per_rank{{engine=\"0\",model_name=\"{m}\",pool=\"global_paged\"}} {global_bytes}\n\
                 # HELP sm75_swa_ring_rollbacks_total Cumulative tokens rolled back in Pool 1A SWA rings on draft rejection.\n\
                 # TYPE sm75_swa_ring_rollbacks_total counter\n\
                 sm75_swa_ring_rollbacks_total{{engine=\"0\",model_name=\"{m}\"}} {swa_rollbacks}\n"
            );
        }

        // v0.2.2.0 L3 V5 O_DIRECT SSD prefix cache extension families (Contract C-107).
        out.push_str(&self.render_ssd_kv_prometheus_lines(model_name));

        out
    }

    /// Build a structured `/monitor/summary` snapshot with exact parity against `/metrics` v3.
    pub fn monitor_summary(&self, model_name: &str, ctx: &MetricsRenderContext) -> MonitorSummary {
        self.monitor_summary_at(model_name, ctx, self.elapsed_secs())
    }

    /// Deterministic time-indexed variant of [`Self::monitor_summary`].
    pub fn monitor_summary_at(
        &self,
        model_name: &str,
        ctx: &MetricsRenderContext,
        now_sec: u64,
    ) -> MonitorSummary {
        let d = self.derive_telemetry(ctx, now_sec);
        let request_success_total = d.stop_n.saturating_add(d.len_n).saturating_add(d.abort_n);
        let prefix_cache_hit_perc = if d.prefix_q > 0 {
            Some(((d.prefix_h.min(d.prefix_q) as f64) * 100.0) / (d.prefix_q as f64))
        } else if d.prompt_toks > 0 && d.cached_prompt_toks > 0 {
            Some(((d.cached_prompt_toks as f64) * 100.0) / (d.prompt_toks as f64))
        } else {
            None
        };

        let (ttft_cum, ttft_n, ttft_sum_s) = Self::resolve_time_histogram(
            &self.ttft_hist,
            &TTFT_BUCKETS_US,
            self.ttft_sum_us.load(Ordering::Relaxed),
            self.ttft_count.load(Ordering::Relaxed),
        );
        let (tpot_cum, tpot_n, tpot_sum_s) = Self::resolve_time_histogram(
            &self.tpot_hist,
            &ITL_BUCKETS_US,
            self.tpot_sum_us.load(Ordering::Relaxed),
            self.tpot_count.load(Ordering::Relaxed),
        );
        let (itl_cum, itl_n, itl_sum_s) = Self::resolve_time_histogram(
            &self.itl_hist,
            &ITL_BUCKETS_US,
            self.tpot_sum_us.load(Ordering::Relaxed),
            self.tpot_count.load(Ordering::Relaxed),
        );
        let (e2e_cum, e2e_n, e2e_sum_s) = Self::resolve_time_histogram(
            &self.e2e_hist,
            &REQUEST_TIME_BUCKETS_US,
            self.e2e_sum_us.load(Ordering::Relaxed),
            self.e2e_count.load(Ordering::Relaxed),
        );

        let us_to_ms = |opt: Option<f64>| opt.map(|v| v / 1000.0);
        let mean_ms = |sum_s: f64, n: u64| {
            if n > 0 {
                Some((sum_s * 1000.0) / (n as f64))
            } else {
                None
            }
        };

        let gpu_to_cpu_bps = if d.gpu_to_cpu_bytes > 0 && d.store_time_s > 0.0 {
            Some(d.gpu_to_cpu_bytes as f64 / d.store_time_s)
        } else {
            None
        };
        let cpu_to_gpu_bps = if d.cpu_to_gpu_bytes > 0 && d.load_time_s > 0.0 {
            Some(d.cpu_to_gpu_bytes as f64 / d.load_time_s)
        } else {
            None
        };

        MonitorSummary {
            engine_runtime: "sm75-rt".to_string(),
            model_name: model_name.to_string(),
            ready: ctx.ready,
            rate_version: PROMETHEUS_METRICS_VERSION,
            prometheus_metric_groups: PROMETHEUS_METRIC_GROUP_COUNT,
            sampled_at_ms: current_unix_ms(),
            running: d.running,
            waiting: d.waiting,
            prefill_tok_per_s: d.prefill_tok_per_s,
            decode_tok_per_s: d.decode_tok_per_s,
            prefill_mode: d.prefill_mode,
            decode_mode: d.decode_mode,
            kv_cache_usage_ratio: d.kv_usage_ratio,
            kv_cache_usage_perc: d.kv_usage_ratio * 100.0,
            kv_used_blocks: ctx.kv.used_blocks,
            kv_total_blocks: ctx.kv.total_blocks,
            kv_cache_size_tokens: ctx.kv.total_gpu_kv_tokens,
            kv_dtype: ctx.kv_dtype.clone(),
            prompt_tokens_total: d.prompt_toks,
            prompt_tokens_cached_total: d.cached_prompt_toks,
            generation_tokens_total: d.gen_toks,
            request_success_total,
            num_preemptions_total: d.preempt,
            prefix_cache_hits_total: d.prefix_h,
            prefix_cache_queries_total: d.prefix_q,
            prefix_cache_hit_perc,
            cpu_kv: CpuKvMonitorSummary {
                enabled: d.cpu_kv_bytes > 0 || d.cpu_to_gpu_bytes > 0 || d.gpu_to_cpu_bytes > 0,
                capacity_bytes: d.cpu_kv_bytes,
                capacity_tokens: d.cpu_kv_tokens,
                num_chunks: d.cpu_num_chunks,
                gpu_to_cpu_bytes_total: d.gpu_to_cpu_bytes,
                cpu_to_gpu_bytes_total: d.cpu_to_gpu_bytes,
                gpu_to_cpu_bps,
                cpu_to_gpu_bps,
                device_hit_tokens: d.device_cached_toks,
                host_hit_tokens: d.host_cached_toks,
                evictions_total: d.cpu_evictions,
                allocation_failures_total: d.cpu_alloc_failures,
            },
            latency_ms: LatencySummaryMs {
                ttft_p50: us_to_ms(quantile_from_cumulative(
                    &ttft_cum,
                    ttft_n,
                    &TTFT_BUCKETS_US,
                    0.50,
                )),
                ttft_p90: us_to_ms(quantile_from_cumulative(
                    &ttft_cum,
                    ttft_n,
                    &TTFT_BUCKETS_US,
                    0.90,
                )),
                ttft_p99: us_to_ms(quantile_from_cumulative(
                    &ttft_cum,
                    ttft_n,
                    &TTFT_BUCKETS_US,
                    0.99,
                )),
                ttft_mean: mean_ms(ttft_sum_s, ttft_n),
                tpot_p50: us_to_ms(quantile_from_cumulative(
                    &tpot_cum,
                    tpot_n,
                    &ITL_BUCKETS_US,
                    0.50,
                )),
                tpot_p90: us_to_ms(quantile_from_cumulative(
                    &tpot_cum,
                    tpot_n,
                    &ITL_BUCKETS_US,
                    0.90,
                )),
                tpot_p99: us_to_ms(quantile_from_cumulative(
                    &tpot_cum,
                    tpot_n,
                    &ITL_BUCKETS_US,
                    0.99,
                )),
                tpot_mean: mean_ms(tpot_sum_s, tpot_n),
                itl_p50: us_to_ms(quantile_from_cumulative(
                    &itl_cum,
                    itl_n,
                    &ITL_BUCKETS_US,
                    0.50,
                )),
                itl_mean: mean_ms(itl_sum_s, itl_n),
                e2e_p50: us_to_ms(quantile_from_cumulative(
                    &e2e_cum,
                    e2e_n,
                    &REQUEST_TIME_BUCKETS_US,
                    0.50,
                )),
                e2e_p90: us_to_ms(quantile_from_cumulative(
                    &e2e_cum,
                    e2e_n,
                    &REQUEST_TIME_BUCKETS_US,
                    0.90,
                )),
                e2e_p99: us_to_ms(quantile_from_cumulative(
                    &e2e_cum,
                    e2e_n,
                    &REQUEST_TIME_BUCKETS_US,
                    0.99,
                )),
                e2e_mean: mean_ms(e2e_sum_s, e2e_n),
            },
            spec_decode: SpecDecodeSummaryView {
                snapshot: self.spec_snapshot(&ctx.spec_method),
                spec_configured: ctx.spec_configured,
                enabled: ctx.spec_enabled,
                num_speculative_tokens: ctx.num_spec_tokens,
            },
            pool3_saves_total: d.pool3_saves,
            pool3_restores_total: d.pool3_restores,
            pool3_evictions_total: d.pool3_evictions,
            dp: ctx.dp_summary.clone(),
            pstate: ctx.pstate.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn extract_type_families(prom: &str) -> Vec<String> {
        prom.lines()
            .filter_map(|line| line.strip_prefix("# TYPE "))
            .filter_map(|rest| rest.split_whitespace().next())
            .map(String::from)
            .collect()
    }

    fn all_sample_values_finite(prom: &str) -> bool {
        prom.lines()
            .filter(|line| !line.trim().is_empty() && !line.starts_with('#'))
            .all(|line| {
                line.split_whitespace()
                    .last()
                    .and_then(|v| v.parse::<f64>().ok())
                    .is_some_and(f64::is_finite)
            })
    }

    #[test]
    fn all_54_prometheus_v3_metric_groups_present_unique_and_well_formed() {
        let m = MetricsRegistry::default();
        m.active_spec_k.store(7, Ordering::Relaxed);
        m.record_spec_step(7, 4);
        m.prompt_tokens_total.store(4_096, Ordering::Relaxed);
        m.generation_tokens_total.store(512, Ordering::Relaxed);
        m.prefix_cache_queries_total.store(4_096, Ordering::Relaxed);
        m.prefix_cache_hits_total.store(2_048, Ordering::Relaxed);
        m.record_cpu_kv_store(1_048_576, 50_000);
        m.record_cpu_kv_load(524_288, 25_000, 1_024);
        m.record_pool3_ops(12, 8, 2);

        let mut cfg = Sm75Config::default();
        cfg.spec_mode = SpecMode::DFlash2 {
            draft_model_path: "/models/dflash2".to_string(),
            num_spec_tokens: 7,
            block_size: 8,
        };
        let kv = KvPoolStats {
            total_blocks: 4096,
            used_blocks: 512,
            page_size: 16,
            gpu_kv_bytes_per_rank: 8 * 1024 * 1024 * 1024,
            cpu_kv_bytes: 16 * 1024 * 1024 * 1024,
            effective_max_model_len: 131_072,
            total_gpu_kv_tokens: 65_536,
            max_concurrency_ratio: 1.0,
            padding_reclaimed_bytes_per_rank: 0,
            prefix_hit_tokens: 2_048,
            prefix_query_tokens: 4_096,
            cpu_to_gpu_bytes: 524_288,
            gpu_to_cpu_bytes: 1_048_576,
            preemptions: 1,
        };
        let mut ctx = MetricsRenderContext::from_config_and_kv(&cfg, &kv, true, true);
        ctx.pstate = PstateMetricsView::from_supervisor_json(
            r#"{"mode":"idle","idle_timeout":60,"idle_remaining":0,"util":0,"updated":1734795000}"#,
        );

        let text = m.render_prometheus_v3_at("Qwen4-35B-A3B-NVFP4", &ctx, 10);
        let families = extract_type_families(&text);
        assert_eq!(PROMETHEUS_METRIC_GROUP_COUNT, 54);
        assert!(families.len() >= PROMETHEUS_METRIC_GROUP_COUNT);

        let unique: HashSet<&str> = families.iter().map(String::as_str).collect();
        assert_eq!(
            families.len(),
            unique.len(),
            "duplicate # TYPE declarations found in /metrics v3"
        );
        assert!(all_sample_values_finite(&text));

        for group in PROMETHEUS_METRIC_GROUPS_V3 {
            assert!(
                unique.contains(group),
                "missing metric group in # TYPE: {group}"
            );
            assert!(
                text.contains(&format!("# HELP {group} ")),
                "missing # HELP for group: {group}"
            );
            assert!(
                text.contains(&format!("{group}{{")) || text.contains(&format!("{group}_bucket{{"))
                    || text.contains(&format!("{group}_sum{{")),
                "missing sample line for group: {group}"
            );
        }

        // Verify strict single-series gauges required by Ultra telemetry.mjs / dashboard.html.
        let kv_lines: Vec<&str> = text
            .lines()
            .filter(|l| l.starts_with("vllm:kv_cache_usage_perc{"))
            .collect();
        assert_eq!(kv_lines.len(), 1);
        assert!(kv_lines[0].ends_with("0.125000"));

        let cache_cfg_lines: Vec<&str> = text
            .lines()
            .filter(|l| l.starts_with("vllm:cache_config_info{"))
            .collect();
        assert_eq!(cache_cfg_lines.len(), 1);
        assert!(cache_cfg_lines[0].contains("num_gpu_blocks=\"4096\""));
        assert!(cache_cfg_lines[0].contains("kv_cache_size_tokens=\"65536\""));

        // Verify bounded-cardinality P8 idle visibility (no volatile numeric labels).
        assert!(text.contains("sm75_pstate_mode{engine=\"0\",mode=\"idle\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 1"));
        assert!(!text.contains("idle_remaining_seconds="));
        assert!(!text.contains("util_pct="));
    }

    #[test]
    fn rolling_prefill_and_decode_rates_follow_scheme_a_windows() {
        let m = EngineMetrics::default();

        // Prefill 4,000 computed tokens (5,000 total - 1,000 cached) in 1.0s at t=10s -> 4000 tok/s
        m.observe_request_first_token_at(10, 1_000_000, 5_000, 1_000);
        // Decode 100 tokens over 1.0s across 4 steps at t=11s -> 100 tok/s
        for _ in 0..4 {
            m.observe_request_decode_delta_at(11, 25, 250_000);
        }
        m.observe_request_completed_at(12, 5_000, 1_000, 100, 1_000_000, 1_000_000, 2_000_000, 5_000);

        // Live window (t=12s, within 5s)
        let (p_live, p_mode) = m.prefill_throughput_at(12);
        let (d_live, d_mode) = m.decode_throughput_at(12);
        assert_eq!(p_mode, ThroughputMode::Live);
        assert_eq!(d_mode, ThroughputMode::Live);
        assert!((p_live - 4000.0).abs() < 1e-3, "got {p_live}");
        assert!((d_live - 100.0).abs() < 1e-3, "got {d_live}");

        // Recent hold window (t=35s: 25s after activity, inside 60s Scheme A hold)
        let (p_rec, p_rmode) = m.prefill_throughput_at(35);
        let (d_rec, d_rmode) = m.decode_throughput_at(35);
        assert_eq!(p_rmode, ThroughputMode::Recent);
        assert_eq!(d_rmode, ThroughputMode::Recent);
        assert!((p_rec - 4000.0).abs() < 1e-3);
        assert!((d_rec - 100.0).abs() < 1e-3);

        // Idle expiry (t=75s: >60s since last activity)
        let (p_idle, p_imode) = m.prefill_throughput_at(75);
        let (d_idle, d_imode) = m.decode_throughput_at(75);
        assert_eq!(p_imode, ThroughputMode::Idle);
        assert_eq!(d_imode, ThroughputMode::Idle);
        assert_eq!(p_idle, 0.0);
        assert_eq!(d_idle, 0.0);
    }

    #[test]
    fn histograms_enforce_monotonic_buckets_inf_count_parity_and_quantiles() {
        let m = EngineMetrics::default();
        // Record 4 requests with known TTFTs: 10ms, 50ms, 200ms, 1000ms
        m.observe_request_first_token_at(0, 10_000, 128, 0);
        m.observe_request_first_token_at(0, 50_000, 256, 64);
        m.observe_request_first_token_at(0, 200_000, 512, 128);
        m.observe_request_first_token_at(0, 1_000_000, 1_024, 512);

        // Record streaming ITL deltas and completed phase histograms for all 4 requests
        m.observe_request_decode_delta_at(0, 16, 160_000);
        m.observe_request_decode_delta_at(0, 32, 320_000);
        m.observe_request_completed_at(0, 128, 0, 16, 10_000, 100_000, 110_000, 1_000);
        m.observe_request_completed_at(0, 256, 64, 32, 50_000, 200_000, 250_000, 2_000);
        m.observe_request_completed_at(0, 512, 128, 64, 200_000, 400_000, 600_000, 3_000);
        m.observe_request_completed_at(0, 1_024, 512, 128, 1_000_000, 800_000, 1_800_000, 4_000);

        let text = m.render_prometheus("Qwen4");
        let mut prev_bucket = 0u64;
        let mut inf_val = 0u64;
        for line in text.lines() {
            if line.starts_with("vllm:time_to_first_token_seconds_bucket{") {
                let val: u64 = line.split_whitespace().last().unwrap().parse().unwrap();
                assert!(val >= prev_bucket, "non-monotonic bucket: {line}");
                prev_bucket = val;
                if line.contains("le=\"+Inf\"") {
                    inf_val = val;
                }
            }
        }
        assert_eq!(inf_val, 4);
        assert!(text.contains("vllm:time_to_first_token_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 4"));
        assert!(text.contains("vllm:time_to_first_token_seconds_sum{engine=\"0\",model_name=\"Qwen4\"} 1.260000"));
        assert!(text.contains("vllm:inter_token_latency_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 48"));
        assert!(text.contains("vllm:request_time_per_output_token_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 4"));
        assert!(text.contains("vllm:time_per_output_token_seconds_count{engine=\"0\",model_name=\"Qwen4\"} 4"));
        assert!(text.contains("vllm:request_prompt_tokens_count{engine=\"0\",model_name=\"Qwen4\"} 4"));
        assert!(text.contains("vllm:request_prompt_tokens_sum{engine=\"0\",model_name=\"Qwen4\"} 1920.000000"));
        assert!(text.contains("vllm:request_generation_tokens_sum{engine=\"0\",model_name=\"Qwen4\"} 240.000000"));
        assert!(text.contains("vllm:request_prefill_kv_computed_tokens_sum{engine=\"0\",model_name=\"Qwen4\"} 1216.000000"));

        let summary = m.monitor_summary_at("Qwen4", &MetricsRenderContext::default(), 0);
        let ttft_mean = summary.latency_ms.ttft_mean.unwrap();
        assert!((ttft_mean - 315.0).abs() < 1e-3, "got {ttft_mean}");
        assert!(summary.latency_ms.ttft_p50.unwrap() > 0.0);
        assert!(summary.latency_ms.ttft_p99.unwrap() >= summary.latency_ms.ttft_p50.unwrap());
        assert!(summary.latency_ms.tpot_p50.unwrap() > 0.0);
        assert!(summary.latency_ms.itl_mean.unwrap() > 0.0);
        assert!(m.ttft_hist.quantile(&TTFT_BUCKETS_US, 0.5).unwrap() > 0.0);
    }

    #[test]
    fn prompt_token_source_conservation_holds_even_when_prefix_hits_lead_prompt_total() {
        let m = EngineMetrics::default();
        // Simulate prefix cache hit incremented before final prompt_tokens_total update.
        m.prompt_tokens_total.store(500, Ordering::Relaxed);
        m.prefix_cache_hits_total.store(800, Ordering::Relaxed);
        let text = m.render_prometheus("Qwen4");
        assert!(text.contains("vllm:prompt_tokens_cached_total{engine=\"0\",model_name=\"Qwen4\"} 500"));
        assert!(text.contains("vllm:prompt_tokens_by_source_total{engine=\"0\",model_name=\"Qwen4\",source=\"local_compute\"} 0"));
        assert!(text.contains("vllm:prompt_tokens_by_source_total{engine=\"0\",model_name=\"Qwen4\",source=\"local_cache_hit\"} 500"));
    }

    #[test]
    fn slot_tag_at_second_zero_does_not_collide_with_uninitialized_slots() {
        let m = EngineMetrics::default();
        assert_eq!(m.prefill_throughput_at(0), (0.0, ThroughputMode::Idle));
        m.observe_request_first_token_at(0, 500_000, 1_000, 0);
        let (rate, mode) = m.prefill_throughput_at(0);
        assert_eq!(mode, ThroughputMode::Live);
        assert!((rate - 2000.0).abs() < 1e-3);
    }

    #[test]
    fn v030_l2_pack_cache_and_spec_accounting_render_without_nan_or_dup_types() {
        let m = EngineMetrics::default();
        let default_prom = m.render_prometheus("Qwen4");
        assert!(default_prom.contains("sm75_l2_state_slots{engine=\"0\",kind=\"capacity\",model_name=\"Qwen4\"} 0"));
        assert!(default_prom.contains("sm75_pack_cache_hit{engine=\"0\",model_name=\"Qwen4\"} 0"));
        assert!(default_prom.contains("sm75_spec_accounting_tokens_total{engine=\"0\",model_name=\"Qwen4\",stage=\"verified\"} 0"));
        assert!(all_sample_values_finite(&default_prom));

        m.record_l2_state_metrics(&L2StateMetrics {
            capacity: 64,
            used: 12,
            demotes: 10,
            zero_copy_demotes: 7,
            promotes: 5,
            hits: 4,
            evictions: 2,
        });
        m.record_pack_cache_status(&PackCacheStatus {
            hit: true,
            fingerprint_short: "a1b2c3d4".to_string(),
            load_ms: f64::NAN,
            pack_bytes: 1_048_576,
        });
        m.record_spec_accounting(16, 12, 12, 12);

        assert_eq!(m.l2_state_metrics().zero_copy_demotes, 7);
        let pack = m.pack_cache_status();
        assert!(pack.hit);
        assert_eq!(pack.fingerprint_short, "a1b2c3d4");
        assert_eq!(pack.load_ms, 0.0);
        assert_eq!(pack.pack_bytes, 1_048_576);
        assert_eq!(m.spec_accounting().acceptance_rate(), 0.75);

        let text = m.render_prometheus("Qwen4");
        let families = extract_type_families(&text);
        let unique: HashSet<&str> = families.iter().map(String::as_str).collect();
        assert_eq!(families.len(), unique.len());
        assert!(all_sample_values_finite(&text));
        assert!(text.contains("sm75_l2_state_ops_total{engine=\"0\",model_name=\"Qwen4\",op=\"zero_copy_demote\"} 7"));
        assert!(text.contains("sm75_pack_cache_hit{engine=\"0\",model_name=\"Qwen4\"} 1"));
        assert!(text.contains("sm75_pack_cache_bytes{engine=\"0\",model_name=\"Qwen4\"} 1048576"));
        assert!(text.contains("sm75_spec_accounting_tokens_total{engine=\"0\",model_name=\"Qwen4\",stage=\"accepted\"} 12"));
    }

    #[test]
    fn dp2_and_dp4_island_gauges_and_l2_metrics_aggregate_without_flapping() {
        let m = EngineMetrics::default();
        // DP=2: Island 0 busy (2 running, 1 waiting, 300/1000 blocks), Island 1 idle (0/1000).
        m.set_island_gauges(0, 2, 1, 300, 1000);
        m.set_island_gauges(1, 0, 0, 0, 1000);
        let summary2 = m.monitor_summary_at("Qwen4", &MetricsRenderContext::default(), 0);
        assert_eq!(summary2.running, 2);
        assert_eq!(summary2.waiting, 1);
        assert!((summary2.kv_cache_usage_ratio - 0.15).abs() < 1e-6);
        assert_eq!(m.num_requests_running.load(Ordering::Relaxed), 2);
        assert_eq!(m.num_requests_waiting.load(Ordering::Relaxed), 1);
        assert_eq!(m.kv_cache_usage_permille.load(Ordering::Relaxed), 150);

        // DP=4: add Islands 2 & 3 with varying loads; updating Island 1 to zero never clobbers others.
        m.set_island_gauges(2, 3, 2, 500, 1000);
        m.set_island_gauges(3, 1, 0, 200, 1000);
        m.set_island_gauges(1, 0, 0, 0, 1000);
        let prom4 = m.render_prometheus("Qwen4");
        assert!(prom4.contains("vllm:num_requests_running{engine=\"0\",model_name=\"Qwen4\"} 6"));
        assert!(prom4.contains("vllm:num_requests_waiting{engine=\"0\",model_name=\"Qwen4\"} 3"));
        assert!(prom4.contains("vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"Qwen4\"} 0.250000"));

        // Per-island L2 metrics sum cleanly and resist single-island `record_l2_state_metrics` overwrites.
        m.set_island_l2_gauges(
            0,
            &L2StateMetrics {
                capacity: 32,
                used: 8,
                demotes: 5,
                zero_copy_demotes: 2,
                promotes: 3,
                hits: 4,
                evictions: 1,
            },
        );
        m.set_island_l2_gauges(
            1,
            &L2StateMetrics {
                capacity: 32,
                used: 4,
                demotes: 3,
                zero_copy_demotes: 1,
                promotes: 2,
                hits: 2,
                evictions: 0,
            },
        );
        m.record_l2_state_metrics(&L2StateMetrics::default());
        let l2 = m.l2_state_metrics();
        assert_eq!(l2.capacity, 64);
        assert_eq!(l2.used, 12);
        assert_eq!(l2.demotes, 8);
        assert_eq!(l2.zero_copy_demotes, 3);
        assert_eq!(l2.promotes, 5);
        assert_eq!(l2.hits, 6);
        assert_eq!(l2.evictions, 1);
    }

    #[test]
    fn muse_glimmer_arch_label_and_hybrid_kv_metrics_render_cleanly() {
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            topology: crate::ParallelTopology {
                tp: 2,
                ep: 1,
                dcp: 1,
                dp: 1,
            },
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let ctx = MetricsRenderContext::from_config_and_kv(&cfg, &KvPoolStats::default(), true, false);
        assert_eq!(ctx.arch, "muse_glimmer_1_5_30b");

        let m = EngineMetrics::default();
        m.set_island_swa_gauges(0, 4, 2, 163_577_856, 6_000_000_000);
        m.set_island_swa_gauges(1, 4, 1, 163_577_856, 6_000_000_000);
        m.record_island_swa_ring_rollback(0, 5);
        m.record_island_swa_ring_rollback(1, 3);
        assert_eq!(
            m.swa_ring_metrics(),
            (8, 3, 163_577_856, 6_000_000_000, 8)
        );

        let text = m.render_prometheus_v3_at("Muse-Glimmer-1.5-30B-NVFP4", &ctx, 1);
        let families = extract_type_families(&text);
        let unique: HashSet<&str> = families.iter().map(String::as_str).collect();
        assert_eq!(families.len(), unique.len());
        assert!(all_sample_values_finite(&text));
        assert!(text.contains("arch=\"muse_glimmer_1_5_30b\""));
        assert!(text.contains("sm75_swa_ring_slots{engine=\"0\",kind=\"capacity\",model_name=\"Muse-Glimmer-1.5-30B-NVFP4\"} 8"));
        assert!(text.contains("sm75_swa_ring_slots{engine=\"0\",kind=\"used\",model_name=\"Muse-Glimmer-1.5-30B-NVFP4\"} 3"));
        assert!(text.contains("sm75_hybrid_kv_bytes_per_rank{engine=\"0\",model_name=\"Muse-Glimmer-1.5-30B-NVFP4\",pool=\"swa_ring\"} 163577856"));
        assert!(text.contains("sm75_hybrid_kv_bytes_per_rank{engine=\"0\",model_name=\"Muse-Glimmer-1.5-30B-NVFP4\",pool=\"global_paged\"} 6000000000"));
        assert!(text.contains("sm75_swa_ring_rollbacks_total{engine=\"0\",model_name=\"Muse-Glimmer-1.5-30B-NVFP4\"} 8"));

        // Ensure Qwen4 default output does not emit Muse SWA ring families when unused.
        let qwen_text = EngineMetrics::default().render_prometheus("Qwen4");
        assert!(!qwen_text.contains("sm75_swa_ring_slots"));
    }

    #[test]
    fn ssd_kv_v0220_metrics_render_finite_and_unique_without_breaking_v3_54() {
        let m = MetricsRegistry::default();
        assert_eq!(PROMETHEUS_METRIC_GROUP_COUNT, 54);
        assert_eq!(PROMETHEUS_SSD_KV_METRIC_GROUP_COUNT, 7);

        let snap = SsdKvMetricsSnapshot {
            used_bytes: 12 * 1024 * 1024,
            quota_bytes: 256 * 1024 * 1024 * 1024,
            restore_bytes_total: 4 * 1024 * 1024,
            last_restore_mib_per_s: 3421.75,
            hit_tokens_total: 98_304,
            skipped_quota_total: 2,
            d2_defer_timeouts_total: 1,
        };
        m.record_ssd_kv_metrics(&snap);
        assert_eq!(m.ssd_kv_metrics(), snap);

        let prom = m.render_prometheus("Qwen4-35B-A3B-NVFP4");
        let families = extract_type_families(&prom);
        let unique: HashSet<&str> = families.iter().map(String::as_str).collect();
        assert_eq!(families.len(), unique.len(), "duplicate # TYPE declarations");
        assert!(all_sample_values_finite(&prom));
        for group in PROMETHEUS_SSD_KV_METRIC_GROUPS {
            assert!(unique.contains(group), "missing SSD metric group: {group}");
            assert!(prom.contains(&format!("# HELP {group} ")));
        }
        assert!(prom.contains("sm75_ssd_kv_used_bytes{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 12582912"));
        assert!(prom.contains("sm75_ssd_kv_quota_bytes{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 274877906944"));
        assert!(prom.contains("sm75_ssd_kv_restore_bytes_total{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 4194304"));
        assert!(prom.contains("sm75_ssd_kv_restore_mib_per_s{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 3421.750"));
        assert!(prom.contains("sm75_ssd_kv_hit_tokens_total{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 98304"));
        assert!(prom.contains("sm75_ssd_kv_skipped_quota_total{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 2"));
        assert!(prom.contains("sm75_ssd_kv_d2_defer_timeouts_total{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\"} 1"));

        // Non-finite restore throughput must sanitize to 0.0 instead of emitting NaN/Inf.
        m.record_ssd_kv_metrics(&SsdKvMetricsSnapshot {
            last_restore_mib_per_s: f64::NAN,
            ..snap
        });
        assert_eq!(m.ssd_kv_metrics().last_restore_mib_per_s, 0.0);
        assert!(all_sample_values_finite(&m.render_prometheus("Qwen4")));
    }
}
