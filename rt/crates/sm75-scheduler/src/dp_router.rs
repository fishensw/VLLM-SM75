//! Prefix-hash-aware Data-Parallel Island Router (`DpIslandRouter`) for
//! 8×T10 `DP=2 × (TP4+EP4+DCP2)` deployments.
//!
//! Policy:
//! - Pure single-island (`dp=1`) zero-overhead bypass (skips block hashing and prefix map writes).
//! - Shared-prefix affinity first: routes to the healthy island with the longest contiguous
//!   Radix prefix match as long as active load gap, optional queued-token gap, and KV watermark
//!   remain below overload thresholds.
//! - Load-gap / KV-watermark circuit breaker & unhealthy failover: automatically overflows to
//!   a healthier lower-load island when the affinity island saturates or becomes unhealthy.

use sm75_core::config::DpKvP2pMode;
use sm75_kvcache::radix::compute_block_hashes_with_mm_salts;
use sm75_kvcache::{compute_block_hashes, BlockHash, DEFAULT_PAGE_SIZE};
use std::collections::{BTreeSet, HashMap};

/// Default queued-token imbalance circuit-breaker threshold across DP islands.
/// Prevents 131K long-context requests from stacking onto a single DP island
/// while preserving smaller prefix-affinity bursts.
pub const DEFAULT_MAX_QUEUED_TOKEN_IMBALANCE: u64 = 32_768;

/// Parse `SM75_DP_MAX_QUEUED_TOKEN_IMBALANCE`:
/// - unset / blank / invalid -> `Some(DEFAULT_MAX_QUEUED_TOKEN_IMBALANCE)`
/// - `0` / `off` / `none` / `false` / `disabled` -> `None` (disable hard trip)
/// - positive integer `n` -> `Some(n)`
pub fn parse_max_queued_token_imbalance_env_value(raw: Option<&str>) -> Option<u64> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(DEFAULT_MAX_QUEUED_TOKEN_IMBALANCE);
    };
    let lower = s.to_ascii_lowercase();
    if matches!(lower.as_str(), "0" | "off" | "none" | "false" | "disabled") {
        return None;
    }
    match lower.parse::<u64>() {
        Ok(0) => None,
        Ok(v) => Some(v),
        Err(_) => Some(DEFAULT_MAX_QUEUED_TOKEN_IMBALANCE),
    }
}

/// Read `SM75_DP_MAX_QUEUED_TOKEN_IMBALANCE` from the process environment.
pub fn parse_max_queued_token_imbalance_env() -> Option<u64> {
    parse_max_queued_token_imbalance_env_value(
        std::env::var("SM75_DP_MAX_QUEUED_TOKEN_IMBALANCE")
            .ok()
            .as_deref(),
    )
}

/// Interconnect link class between GPUs / DP islands used to parameterize
/// cross-island transfer bandwidth and block thresholds in the TTFT cost model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum P2pLinkClass {
    /// Same PCIe switch (`PIX`) or host bridge (`PHB`) — high P2P bandwidth.
    PixPhb,
    /// Cross-socket (`SYS` / `QPI` / `UPI`) or non-direct host-staged link.
    #[default]
    SysQpi,
}

impl P2pLinkClass {
    /// Default cross-island transfer bandwidth (GB/s, TP-sum) for this link class.
    pub fn default_bandwidth_gbps(self) -> f64 {
        match self {
            Self::PixPhb => 24.0,
            Self::SysQpi => 8.0,
        }
    }

    /// Default minimum matched prefix blocks where cross-island KV transfer beats full recompute.
    pub fn default_hot_migrate_min_blocks(self) -> usize {
        match self {
            Self::PixPhb => 1024,
            Self::SysQpi => 2048,
        }
    }

    /// Default maximum prefix blocks considered for single-request cross-island KV transfer.
    pub fn default_hot_migrate_max_blocks(self) -> usize {
        match self {
            Self::PixPhb => 4096,
            Self::SysQpi => 2048,
        }
    }
}

/// SM75 Tesla T10-calibrated parameters for the smooth TTFT cost model used by `DpIslandRouter`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostModelParams {
    /// Estimated prefill throughput per island (tokens / ms).
    /// Calibrated for SM75 Tesla T10 (`8.0` tok/ms = 8K tok/s).
    pub prefill_tokens_per_ms: f64,
    /// Estimated queue-wait penalty per excess active request (ms) in the smooth TTFT model.
    /// Calibrated for SM75 Tesla T10 decode step contention (`10.5` ms).
    pub active_req_queue_penalty_ms: f64,
    /// Quadratic KV-pressure latency penalty at 100% KV occupancy (ms).
    pub kv_pressure_penalty_ms: f64,
    /// Model-aware TP-sum KV bytes per cached token (override from `KvPoolLayout`).
    pub bytes_per_token: f64,
    /// Interconnect transfer bandwidth for `P2pLinkClass::PixPhb` (GB/s).
    pub pix_bandwidth_gbps: f64,
    /// Interconnect transfer bandwidth for `P2pLinkClass::SysQpi` (GB/s).
    pub sys_bandwidth_gbps: f64,
    /// Shared-L2 unified pinned host pool H2D bandwidth (GB/s; ~20 GB/s quad-channel DDR4 -> 41-86 ms @ 131K).
    pub l2_bandwidth_gbps: f64,
}

impl Default for CostModelParams {
    fn default() -> Self {
        Self {
            prefill_tokens_per_ms: 8.0,
            active_req_queue_penalty_ms: 10.5,
            kv_pressure_penalty_ms: 40.0,
            bytes_per_token: 16_384.0,
            pix_bandwidth_gbps: P2pLinkClass::PixPhb.default_bandwidth_gbps(),
            sys_bandwidth_gbps: P2pLinkClass::SysQpi.default_bandwidth_gbps(),
            l2_bandwidth_gbps: 20.0,
        }
    }
}

impl CostModelParams {
    /// Construct T10-calibrated cost-model parameters using the exact model-aware
    /// TP-sum KV `bytes_per_token` (e.g. derived from `KvPoolLayout`).
    pub fn for_bytes_per_token(bytes_per_token: f64) -> Self {
        let mut p = Self::default();
        if bytes_per_token.is_finite() && bytes_per_token > 0.0 {
            p.bytes_per_token = bytes_per_token;
        }
        p
    }

    /// Estimate transfer bandwidth (GB/s) for `link_class`.
    #[inline]
    pub fn bandwidth_gbps_for(self, link_class: P2pLinkClass) -> f64 {
        match link_class {
            P2pLinkClass::PixPhb => self.pix_bandwidth_gbps.max(0.1),
            P2pLinkClass::SysQpi => self.sys_bandwidth_gbps.max(0.1),
        }
    }
}

/// Classification explaining why `DpIslandRouter` picked a particular island.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteReason {
    /// Pure single-island (`dp=1`) fast-path bypass.
    SingleIslandDirect,
    /// Selected the island with the longest contiguous Radix prefix hit within load/KV bounds.
    PrefixAffinity,
    /// Balanced across healthy islands with no overriding prefix affinity.
    LoadBalanced,
    /// Redirected away from the best prefix-matching island due to active request imbalance.
    ActiveLoadOverflow,
    /// Redirected away from the best prefix-matching island due to KV watermark saturation.
    KvWatermarkOverflow,
    /// Redirected away from the best prefix-matching island due to queued-token imbalance.
    QueuedTokensOverflow,
    /// Failed over away from an unhealthy best prefix-matching island.
    UnhealthyFailover,
    /// All healthy islands exceeded overload thresholds; picked best fallback score.
    AllOverloadedFallback,
    /// All islands were marked unhealthy; picked least-loaded fallback candidate.
    AllUnhealthyFallback,
}

#[derive(Debug, Clone)]
pub struct IslandState {
    pub island_id: usize,
    pub active_requests: u32,
    pub queued_tokens: u64,
    pub kv_usage_ratio: f64,
    pub healthy: bool,
    pub routed_requests_total: u64,
    pub prefix_hit_requests_total: u64,
    /// Count of requests absorbed by this island via overload/load-balance override
    /// away from a hotter prefix-matching island (or fallback when all healthy islands overloaded).
    pub overload_redirects_total: u64,
    /// Count of requests absorbed by this island via failover away from an unhealthy island.
    pub unhealthy_failovers_total: u64,
    pub evicted_prefix_blocks_total: u64,
    pub last_telemetry_tick: u64,
    tracked_prefixes: HashMap<BlockHash, u64>,
    prefix_lru: BTreeSet<(u64, BlockHash)>,
    /// PR #51 active in-flight prefill/decode prefix snapshots keyed by `seq_id`.
    active_prefix_snapshots: HashMap<u64, Vec<BlockHash>>,
    /// O(1) ref-counted lookup index across `active_prefix_snapshots`.
    active_prefix_block_refs: HashMap<BlockHash, u32>,
}

impl IslandState {
    fn new(island_id: usize) -> Self {
        Self {
            island_id,
            active_requests: 0,
            queued_tokens: 0,
            kv_usage_ratio: 0.0,
            healthy: true,
            routed_requests_total: 0,
            prefix_hit_requests_total: 0,
            overload_redirects_total: 0,
            unhealthy_failovers_total: 0,
            evicted_prefix_blocks_total: 0,
            last_telemetry_tick: 0,
            tracked_prefixes: HashMap::new(),
            prefix_lru: BTreeSet::new(),
            active_prefix_snapshots: HashMap::new(),
            active_prefix_block_refs: HashMap::new(),
        }
    }

    pub fn tracked_prefix_count(&self) -> usize {
        self.tracked_prefixes.len()
    }

    pub fn is_available(&self) -> bool {
        self.healthy
    }

    pub fn telemetry_snapshot(&self) -> IslandTelemetrySnapshot {
        IslandTelemetrySnapshot {
            island_id: self.island_id,
            healthy: self.healthy,
            active_requests: self.active_requests,
            queued_tokens: self.queued_tokens,
            kv_usage_ratio: self.kv_usage_ratio,
            tracked_prefix_blocks: self.tracked_prefixes.len(),
            routed_requests_total: self.routed_requests_total,
            prefix_hit_requests_total: self.prefix_hit_requests_total,
            overload_redirects_total: self.overload_redirects_total,
            unhealthy_failovers_total: self.unhealthy_failovers_total,
            evicted_prefix_blocks_total: self.evicted_prefix_blocks_total,
            last_telemetry_tick: self.last_telemetry_tick,
        }
    }
}

/// Lock-free copyable per-island routing snapshot for monitoring (`R2-06`).
#[derive(Debug, Clone, PartialEq)]
pub struct IslandTelemetrySnapshot {
    pub island_id: usize,
    pub healthy: bool,
    pub active_requests: u32,
    pub queued_tokens: u64,
    pub kv_usage_ratio: f64,
    pub tracked_prefix_blocks: usize,
    pub routed_requests_total: u64,
    pub prefix_hit_requests_total: u64,
    pub overload_redirects_total: u64,
    pub unhealthy_failovers_total: u64,
    pub evicted_prefix_blocks_total: u64,
    pub last_telemetry_tick: u64,
}

/// Aggregate router telemetry & policy snapshot for monitoring (`R2-06`).
#[derive(Debug, Clone, PartialEq)]
pub struct DpRouterSnapshot {
    pub num_islands: usize,
    pub healthy_islands: usize,
    pub page_size: u32,
    pub single_island_bypass: bool,
    pub max_active_imbalance: u32,
    pub max_queued_token_imbalance: Option<u64>,
    pub kv_saturation_threshold: f64,
    pub total_routed_requests: u64,
    pub total_prefix_hits: u64,
    pub total_overload_redirects: u64,
    pub total_unhealthy_failovers: u64,
    pub islands: Vec<IslandTelemetrySnapshot>,
}

/// Cross-DP transfer hint emitted by [`DpIslandRouter`] when a request can pull cached prefix
/// blocks from the unified Shared-L2 host pool (`41-86 ms` @ 131K) or opt-in PIX `L1.5` P2P
/// (`22-62 ms` @ 131K) instead of recomputing from scratch on a cooler target island.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeerHint {
    pub source_island: usize,
    pub matched_blocks: usize,
    pub prefer_shared_l2: bool,
    pub allow_pix_p2p: bool,
    pub estimated_transfer_ms: f64,
}

/// Type alias matching the v0.2.2-beta12 architecture spec (`DpRouteDecision`).
pub type DpRouteDecision = RouteDecision;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouteDecision {
    pub island_id: usize,
    pub matched_prefix_blocks: usize,
    pub score: f64,
    pub estimated_ttft_ms: f64,
    pub load_balanced_override: bool,
    pub reason: RouteReason,
    pub prefix_affinity_hit: bool,
    pub kv_overload_override: bool,
    pub healthy_candidates: usize,
    pub best_prefix_island_id: Option<usize>,
    pub best_prefix_blocks: usize,
    pub selected_active_requests: u32,
    pub selected_kv_usage_ratio: f64,
    /// Optional Shared-L2 or opt-in PIX `L1.5` P2P transfer hint for the selected island.
    pub peer_hint: Option<PeerHint>,
    /// Contiguous matched prefix blocks currently resident in the unified Shared-L2 host pool.
    pub l2_shared_matched_blocks: usize,
}

#[derive(Debug, Clone)]
struct CandidateEval {
    island_id: usize,
    matched: usize,
    healthy: bool,
    active_requests: u32,
    kv_usage_ratio: f64,
    active_overloaded: bool,
    kv_overloaded: bool,
    queued_overloaded: bool,
    load_pen: f64,
    estimated_ttft_ms: f64,
    score: f64,
    peer_hint: Option<PeerHint>,
}

impl CandidateEval {
    /// Safety priority tier: `0` = healthy & non-KV-saturated, `1` = healthy & KV-saturated
    /// (OOM guardrail), `2` = unhealthy. Active/queued load trade-offs are resolved smoothly
    /// by the T10-calibrated TTFT cost model inside tier `0` rather than a hard cliff.
    #[inline]
    fn tier(&self) -> u8 {
        if !self.healthy {
            2
        } else if self.kv_overloaded {
            1
        } else {
            0
        }
    }
}

#[derive(Debug, Clone)]
pub struct DpIslandRouter {
    islands: Vec<IslandState>,
    page_size: u32,
    prefix_weight: f64,
    load_weight: f64,
    kv_weight: f64,
    max_active_imbalance: u32,
    max_queued_token_imbalance: Option<u64>,
    kv_saturation_threshold: f64,
    max_tracked_blocks_per_island: usize,
    link_class: P2pLinkClass,
    dp_kv_p2p_enabled: bool,
    cost_model: CostModelParams,
    l2_shared_prefixes: HashMap<BlockHash, u64>,
    l2_shared_lru: BTreeSet<(u64, BlockHash)>,
    max_l2_shared_blocks: usize,
    tick: u64,
    total_routed_requests: u64,
    total_prefix_hits: u64,
    total_overload_redirects: u64,
    total_unhealthy_failovers: u64,
}

impl DpIslandRouter {
    /// Create a `DpIslandRouter` with an explicit typed `max_queued_token_imbalance` (zero env reads).
    pub fn new_with_imbalance(
        num_islands: usize,
        page_size: u32,
        max_queued_token_imbalance: Option<u64>,
    ) -> Self {
        let count = num_islands.max(1);
        let islands = (0..count).map(IslandState::new).collect();
        Self {
            islands,
            page_size: page_size.max(1),
            prefix_weight: 2.0,
            load_weight: 3.0,
            kv_weight: 8.0,
            max_active_imbalance: 2,
            max_queued_token_imbalance: max_queued_token_imbalance.filter(|&v| v > 0),
            kv_saturation_threshold: 0.92,
            max_tracked_blocks_per_island: 65_536,
            link_class: P2pLinkClass::default(),
            dp_kv_p2p_enabled: false,
            cost_model: CostModelParams::default(),
            l2_shared_prefixes: HashMap::new(),
            l2_shared_lru: BTreeSet::new(),
            max_l2_shared_blocks: 131_072,
            tick: 0,
            total_routed_requests: 0,
            total_prefix_hits: 0,
            total_overload_redirects: 0,
            total_unhealthy_failovers: 0,
        }
    }

    /// Create a `DpIslandRouter` configured directly from `EffectiveRuntimeConfig` (zero env reads).
    pub fn from_effective_tuning(
        num_islands: usize,
        page_size: u32,
        eff: &sm75_core::tuning::EffectiveRuntimeConfig,
    ) -> Self {
        Self::new_with_imbalance(num_islands, page_size, eff.dp_max_queued_token_imbalance)
    }

    /// Create a `DpIslandRouter` for `num_islands` (e.g. `2` for 8×T10 `DP=2 × (TP4+EP4+DCP2)`).
    pub fn new(num_islands: usize, page_size: u32) -> Self {
        Self::new_with_imbalance(num_islands, page_size, parse_max_queued_token_imbalance_env())
    }

    /// Preset for 8×T10 `DP=2 × (TP4+EP4+DCP2)` (logical page size = `16 * 2 = 32` tokens/block).
    pub fn dp2_default() -> Self {
        Self::dp2_for_dcp(2)
    }

    /// Preset for `DP=2` islands using `logical_page_size = DEFAULT_PAGE_SIZE * dcp`.
    pub fn dp2_for_dcp(dcp: u32) -> Self {
        Self::new(2, DEFAULT_PAGE_SIZE.saturating_mul(dcp.max(1)))
    }

    /// Configured logical page size (tokens per prefix hash block).
    pub fn page_size(&self) -> u32 {
        self.page_size
    }

    /// Configure active-request imbalance gap and KV watermark circuit-breaker threshold.
    pub fn with_thresholds(mut self, max_active_imbalance: u32, kv_saturation_threshold: f64) -> Self {
        self.set_thresholds(max_active_imbalance, kv_saturation_threshold);
        self
    }

    /// Mutably update active-request imbalance gap and KV watermark circuit-breaker threshold.
    pub fn set_thresholds(&mut self, max_active_imbalance: u32, kv_saturation_threshold: f64) {
        self.max_active_imbalance = max_active_imbalance.max(1);
        self.kv_saturation_threshold = if kv_saturation_threshold.is_finite() {
            kv_saturation_threshold.clamp(0.05, 1.0)
        } else {
            0.92
        };
    }

    /// Configure optional queued-token imbalance circuit breaker (`None` disables hard trip).
    pub fn with_max_queued_token_imbalance(mut self, max_queued_tokens: Option<u64>) -> Self {
        self.set_max_queued_token_imbalance(max_queued_tokens);
        self
    }

    /// Mutably update optional queued-token imbalance circuit breaker (`None` disables hard trip).
    pub fn set_max_queued_token_imbalance(&mut self, max_queued_tokens: Option<u64>) {
        self.max_queued_token_imbalance = max_queued_tokens.filter(|&v| v > 0);
    }

    /// Return the active queued-token imbalance circuit breaker threshold, if enabled.
    pub fn max_queued_token_imbalance(&self) -> Option<u64> {
        self.max_queued_token_imbalance
    }

    /// Configure scoring weights `(prefix_weight, load_weight, kv_weight)`.
    pub fn with_weights(mut self, prefix_weight: f64, load_weight: f64, kv_weight: f64) -> Self {
        if prefix_weight.is_finite() && prefix_weight >= 0.0 {
            self.prefix_weight = prefix_weight;
        }
        if load_weight.is_finite() && load_weight >= 0.0 {
            self.load_weight = load_weight;
        }
        if kv_weight.is_finite() && kv_weight >= 0.0 {
            self.kv_weight = kv_weight;
        }
        self
    }

    /// Configure per-island LRU prefix hash index capacity.
    pub fn with_max_tracked_blocks_per_island(mut self, cap: usize) -> Self {
        self.max_tracked_blocks_per_island = cap.max(1);
        self
    }

    /// Configure the interconnect link class used by the smooth TTFT cost model.
    pub fn with_link_class(mut self, link_class: P2pLinkClass) -> Self {
        self.link_class = link_class;
        self
    }

    /// Mutably update the interconnect link class.
    pub fn set_link_class(&mut self, link_class: P2pLinkClass) {
        self.link_class = link_class;
    }

    /// Return the configured interconnect link class.
    pub fn link_class(&self) -> P2pLinkClass {
        self.link_class
    }

    /// Enable/disable opt-in PIX `L1.5` cross-DP P2P KV transfer in the smooth TTFT cost model.
    /// Defaults to `false` so X299 (`SysQpi`) always routes via Shared-L2 without GPU-GPU P2P.
    pub fn with_dp_kv_p2p_enabled(mut self, enabled: bool) -> Self {
        self.dp_kv_p2p_enabled = enabled;
        self
    }

    pub fn set_dp_kv_p2p_enabled(&mut self, enabled: bool) {
        self.dp_kv_p2p_enabled = enabled;
    }

    pub fn dp_kv_p2p_enabled(&self) -> bool {
        self.dp_kv_p2p_enabled
    }

    /// Configure opt-in PIX `L1.5` P2P directly from [`DpKvP2pMode`] and probed topology.
    pub fn with_dp_kv_p2p_mode(
        mut self,
        mode: DpKvP2pMode,
        is_single_switch_pix: bool,
    ) -> Self {
        self.link_class = if is_single_switch_pix {
            P2pLinkClass::PixPhb
        } else {
            P2pLinkClass::SysQpi
        };
        self.dp_kv_p2p_enabled = mode.is_active(self.islands.len() as u32, is_single_switch_pix);
        self
    }

    /// Record block hashes now resident in the unified Shared-L2 host pool (`L2HostSlabPool`),
    /// making them visible to ALL DP islands in the smooth `E[TTFT(i)]` cost model.
    pub fn record_l2_shared_prefixes(&mut self, prefix_hashes: &[BlockHash]) {
        if self.islands.len() == 1 || prefix_hashes.is_empty() {
            return;
        }
        self.tick = self.tick.saturating_add(1);
        let now = self.tick;
        for &h in prefix_hashes {
            if let Some(old_tick) = self.l2_shared_prefixes.insert(h, now) {
                if old_tick != now {
                    self.l2_shared_lru.remove(&(old_tick, h));
                    self.l2_shared_lru.insert((now, h));
                }
            } else {
                self.l2_shared_lru.insert((now, h));
            }
        }
        while self.l2_shared_prefixes.len() > self.max_l2_shared_blocks {
            let Some((oldest_tick, oldest_hash)) = self.l2_shared_lru.pop_first() else {
                break;
            };
            if self.l2_shared_prefixes.get(&oldest_hash) == Some(&oldest_tick) {
                self.l2_shared_prefixes.remove(&oldest_hash);
            }
        }
    }

    /// Remove an evicted block hash from the unified Shared-L2 host index.
    pub fn evict_l2_shared_prefix(&mut self, hash: BlockHash) {
        if let Some(old_tick) = self.l2_shared_prefixes.remove(&hash) {
            self.l2_shared_lru.remove(&(old_tick, hash));
        }
    }

    pub fn l2_shared_prefix_count(&self) -> usize {
        self.l2_shared_prefixes.len()
    }

    pub fn probe_l2_shared_prefix_hit(
        &self,
        token_ids: &[u32],
        mm_block_hashes: &[[u8; 32]],
    ) -> usize {
        if self.islands.len() == 1 || self.l2_shared_prefixes.is_empty() {
            return 0;
        }
        let hashes = compute_block_hashes(token_ids, self.page_size, mm_block_hashes);
        count_contiguous_l2_blocks(&self.l2_shared_prefixes, &hashes)
    }

    /// PR #51 active-prefix snapshot hook: expose an in-flight sequence's prefix hashes on
    /// `island_id` so concurrent arrivals sharing that system prompt see affinity immediately
    /// without waiting for chunk commit (strictly WITHOUT mid-prefill SSD chunk clamping).
    pub fn record_active_prefix_snapshot(
        &mut self,
        island_id: usize,
        seq_id: u64,
        prefix_hashes: &[BlockHash],
    ) {
        if self.islands.len() == 1 {
            return;
        }
        let Some(isl) = self.islands.get_mut(island_id) else {
            return;
        };
        if let Some(prev) = isl.active_prefix_snapshots.remove(&seq_id) {
            for h in prev {
                if let Some(cnt) = isl.active_prefix_block_refs.get_mut(&h) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        isl.active_prefix_block_refs.remove(&h);
                    }
                }
            }
        }
        if prefix_hashes.is_empty() {
            return;
        }
        for &h in prefix_hashes {
            *isl.active_prefix_block_refs.entry(h).or_insert(0) += 1;
        }
        isl.active_prefix_snapshots
            .insert(seq_id, prefix_hashes.to_vec());
    }

    /// Clear a finished or aborted sequence's active-prefix snapshot on `island_id`.
    pub fn clear_active_prefix_snapshot(&mut self, island_id: usize, seq_id: u64) {
        let Some(isl) = self.islands.get_mut(island_id) else {
            return;
        };
        if let Some(prev) = isl.active_prefix_snapshots.remove(&seq_id) {
            for h in prev {
                if let Some(cnt) = isl.active_prefix_block_refs.get_mut(&h) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        isl.active_prefix_block_refs.remove(&h);
                    }
                }
            }
        }
    }

    /// Configure the smooth TTFT cost model parameters.
    pub fn with_cost_model(mut self, params: CostModelParams) -> Self {
        self.cost_model = params;
        self
    }

    /// Mutably update the smooth TTFT cost model parameters (e.g. model-aware `bytes_per_token`).
    pub fn set_cost_model(&mut self, params: CostModelParams) {
        self.cost_model = params;
    }

    /// Return the active smooth TTFT cost model parameters.
    pub fn cost_model(&self) -> CostModelParams {
        self.cost_model
    }

    /// Explicitly record committed prefix hashes on an island after KV blocks land on GPU.
    pub fn record_committed_prefixes(&mut self, island_id: usize, prefix_hashes: &[BlockHash]) {
        if self.islands.len() == 1 || prefix_hashes.is_empty() {
            return;
        }
        self.tick = self.tick.saturating_add(1);
        let now = self.tick;
        let cap = self.max_tracked_blocks_per_island;
        if let Some(isl) = self.islands.get_mut(island_id) {
            insert_island_prefixes(isl, prefix_hashes, now, cap);
        }
    }

    pub fn num_islands(&self) -> usize {
        self.islands.len()
    }

    pub fn island(&self, island_id: usize) -> Option<&IslandState> {
        self.islands.get(island_id)
    }

    pub fn is_island_healthy(&self, island_id: usize) -> bool {
        self.islands.get(island_id).is_some_and(|isl| isl.healthy)
    }

    pub fn healthy_island_count(&self) -> usize {
        self.islands.iter().filter(|isl| isl.healthy).count()
    }

    pub fn set_island_healthy(&mut self, island_id: usize, healthy: bool) -> bool {
        if let Some(isl) = self.islands.get_mut(island_id) {
            isl.healthy = healthy;
            true
        } else {
            false
        }
    }

    /// Probe contiguous matched Radix prefix blocks on every DP island (read-only).
    pub fn probe_prefix_hits(
        &self,
        token_ids: &[u32],
        mm_block_hashes: &[[u8; 32]],
    ) -> Vec<usize> {
        if self.islands.len() == 1 {
            return vec![0];
        }
        let hashes = compute_block_hashes(token_ids, self.page_size, mm_block_hashes);
        self.islands
            .iter()
            .map(|isl| count_contiguous_prefix_blocks(isl, &hashes))
            .collect()
    }

    /// Position-aware variant of `probe_prefix_hits` matching `dispatch_request_with_mm_salts`.
    pub fn probe_prefix_hits_with_mm_salts(
        &self,
        token_ids: &[u32],
        mm_block_salts: &[(usize, [u8; 32])],
    ) -> Vec<usize> {
        if self.islands.len() == 1 {
            return vec![0];
        }
        let hashes = compute_block_hashes_with_mm_salts(token_ids, self.page_size, mm_block_salts);
        self.islands
            .iter()
            .map(|isl| count_contiguous_prefix_blocks(isl, &hashes))
            .collect()
    }

    /// Probe contiguous matched Radix prefix blocks on a single DP island (read-only).
    pub fn probe_island_prefix_hit(
        &self,
        island_id: usize,
        token_ids: &[u32],
        mm_block_hashes: &[[u8; 32]],
    ) -> usize {
        if self.islands.len() == 1 {
            return 0;
        }
        let Some(isl) = self.islands.get(island_id) else {
            return 0;
        };
        let hashes = compute_block_hashes(token_ids, self.page_size, mm_block_hashes);
        count_contiguous_prefix_blocks(isl, &hashes)
    }

    /// Clear tracked prefix hashes and stale load metrics for an island
    /// (e.g. after a restart or KV cache flush).
    pub fn reset_island_prefixes(&mut self, island_id: usize) {
        if let Some(isl) = self.islands.get_mut(island_id) {
            let cleared = isl.tracked_prefixes.len() as u64;
            isl.tracked_prefixes.clear();
            isl.prefix_lru.clear();
            isl.active_prefix_snapshots.clear();
            isl.active_prefix_block_refs.clear();
            isl.evicted_prefix_blocks_total =
                isl.evicted_prefix_blocks_total.saturating_add(cleared);
            isl.active_requests = 0;
            isl.queued_tokens = 0;
            isl.kv_usage_ratio = 0.0;
            isl.last_telemetry_tick = 0;
        }
    }

    /// Capture an immutable telemetry & policy snapshot for monitoring (`R2-06`).
    pub fn snapshot(&self) -> DpRouterSnapshot {
        DpRouterSnapshot {
            num_islands: self.islands.len(),
            healthy_islands: self.healthy_island_count(),
            page_size: self.page_size,
            single_island_bypass: self.islands.len() == 1,
            max_active_imbalance: self.max_active_imbalance,
            max_queued_token_imbalance: self.max_queued_token_imbalance,
            kv_saturation_threshold: self.kv_saturation_threshold,
            total_routed_requests: self.total_routed_requests,
            total_prefix_hits: self.total_prefix_hits,
            total_overload_redirects: self.total_overload_redirects,
            total_unhealthy_failovers: self.total_unhealthy_failovers,
            islands: self
                .islands
                .iter()
                .map(IslandState::telemetry_snapshot)
                .collect(),
        }
    }

    /// Evaluate the best DP island for `(token_ids, mm_block_hashes)` without mutating state.
    pub fn route_request(
        &self,
        token_ids: &[u32],
        mm_block_hashes: &[[u8; 32]],
    ) -> RouteDecision {
        if self.islands.len() == 1 {
            return self.single_island_decision();
        }
        let hashes = compute_block_hashes(token_ids, self.page_size, mm_block_hashes);
        self.route_with_hashes(&hashes, token_ids.len())
    }

    fn single_island_decision(&self) -> RouteDecision {
        let isl = &self.islands[0];
        RouteDecision {
            island_id: 0,
            matched_prefix_blocks: 0,
            score: 0.0,
            estimated_ttft_ms: 0.0,
            load_balanced_override: false,
            reason: RouteReason::SingleIslandDirect,
            prefix_affinity_hit: false,
            kv_overload_override: false,
            healthy_candidates: usize::from(isl.healthy),
            best_prefix_island_id: None,
            best_prefix_blocks: 0,
            selected_active_requests: isl.active_requests,
            selected_kv_usage_ratio: isl.kv_usage_ratio,
            peer_hint: None,
            l2_shared_matched_blocks: 0,
        }
    }

    fn route_with_hashes(&self, hashes: &[BlockHash], token_count: usize) -> RouteDecision {
        if self.islands.len() == 1 {
            return self.single_island_decision();
        }

        let healthy_candidates = self.healthy_island_count();
        let (min_active_base, min_queued_base) = if healthy_candidates > 0 {
            let min_a = self
                .islands
                .iter()
                .filter(|isl| isl.healthy)
                .map(|isl| isl.active_requests)
                .min()
                .unwrap_or(0);
            let min_q = self
                .islands
                .iter()
                .filter(|isl| isl.healthy)
                .map(|isl| isl.queued_tokens)
                .min()
                .unwrap_or(0);
            (min_a, min_q)
        } else {
            let min_a = self
                .islands
                .iter()
                .map(|isl| isl.active_requests)
                .min()
                .unwrap_or(0);
            let min_q = self
                .islands
                .iter()
                .map(|isl| isl.queued_tokens)
                .min()
                .unwrap_or(0);
            (min_a, min_q)
        };

        let active_gap = self.max_active_imbalance.max(1);
        let tie_seed = hashes.first().copied().unwrap_or(token_count as u64);
        let preferred = (tie_seed as usize) % self.islands.len();

        let gpu_hits: Vec<usize> = self
            .islands
            .iter()
            .map(|isl| count_contiguous_prefix_blocks(isl, hashes))
            .collect();
        let l2_shared_hits = count_contiguous_l2_blocks(&self.l2_shared_prefixes, hashes);

        let prefill_rate = self.cost_model.prefill_tokens_per_ms.max(0.1);
        let page_sz = self.page_size as u64;
        let pix_p2p_active =
            self.dp_kv_p2p_enabled && self.link_class == P2pLinkClass::PixPhb;
        let l2_bw_bytes_per_ms = self.cost_model.l2_bandwidth_gbps.max(0.1) * 1e6;
        let pix_bw_bytes_per_ms = self.cost_model.pix_bandwidth_gbps.max(0.1) * 1e6;

        let mut evals = Vec::with_capacity(self.islands.len());
        let mut best_prefix_idx: Option<usize> = None;
        let mut all_healthy_kv_overloaded = healthy_candidates > 0;

        for (i, isl) in self.islands.iter().enumerate() {
            let matched = gpu_hits[i];
            let active_overloaded =
                isl.active_requests >= min_active_base.saturating_add(active_gap);
            let kv_overloaded = isl.kv_usage_ratio >= self.kv_saturation_threshold;
            let queued_overloaded = self
                .max_queued_token_imbalance
                .is_some_and(|limit| isl.queued_tokens >= min_queued_base.saturating_add(limit));
            if isl.healthy && !kv_overloaded {
                all_healthy_kv_overloaded = false;
            }

            // Smooth TTFT cost model calibrated for SM75 Tesla T10 (zero step cliffs):
            //   E[TTFT(i)] = queue_wait(i) + min(
            //       pure_prefill(prompt - gpu_hit(i)),
            //       l2_h2d(l2_extra) + pure_prefill(prompt - max(gpu_hit(i), l2_shared)),
            //       pix_p2p(peer_extra) + pure_prefill(prompt - max(gpu_hit(i), peer_hit))  // opt-in PIX only
            //   )
            let queued_wait_tokens = if self.max_queued_token_imbalance.is_some() {
                isl.queued_tokens.saturating_sub(min_queued_base)
            } else {
                0
            };
            let queued_wait_ms = match self.max_queued_token_imbalance {
                Some(limit) if queued_wait_tokens > 0 => {
                    // C^inf continuous-batching queue wait: small excess absorbed within a single
                    // prefill chunk stays near 0, converging smoothly to `queued_wait_tokens / prefill_rate`.
                    let q = queued_wait_tokens as f64;
                    let half = (limit as f64).max(1.0) * 0.25;
                    (q / prefill_rate) * (q / (q + half))
                }
                _ => 0.0,
            };
            let active_excess = isl.active_requests.saturating_sub(min_active_base);
            let queue_wait_ms = queued_wait_ms
                + (active_excess as f64) * self.cost_model.active_req_queue_penalty_ms
                + (isl.kv_usage_ratio * isl.kv_usage_ratio)
                    * self.cost_model.kv_pressure_penalty_ms;
            let gpu_hit_tokens = (matched as u64).saturating_mul(page_sz).min(token_count as u64);
            let recompute_tokens = (token_count as u64).saturating_sub(gpu_hit_tokens);
            let pure_prefill_ms = (recompute_tokens as f64) / prefill_rate;

            // Find best healthy peer island holding a strictly deeper GPU-hot prefix than `i`.
            let best_healthy_peer = self
                .islands
                .iter()
                .enumerate()
                .filter(|&(j, peer_isl)| j != i && peer_isl.healthy && gpu_hits[j] > matched)
                .max_by_key(|&(j, _)| gpu_hits[j])
                .map(|(j, _)| (j, gpu_hits[j]));

            let mut best_compute_ms = pure_prefill_ms;
            let mut cand_peer_hint: Option<PeerHint> = None;

            // Option 1: Unified Shared-L2 host pool restore (available across ALL DP islands).
            if l2_shared_hits > matched {
                let l2_hit_tokens = (l2_shared_hits as u64)
                    .saturating_mul(page_sz)
                    .min(token_count as u64);
                let l2_extra_tokens = l2_hit_tokens.saturating_sub(gpu_hit_tokens);
                let l2_transfer_ms =
                    ((l2_extra_tokens as f64) * self.cost_model.bytes_per_token) / l2_bw_bytes_per_ms;
                let l2_rem_tokens = (token_count as u64).saturating_sub(l2_hit_tokens);
                let l2_total_ms = l2_transfer_ms + (l2_rem_tokens as f64) / prefill_rate;
                if l2_total_ms < best_compute_ms {
                    best_compute_ms = l2_total_ms;
                    let src_isl = best_healthy_peer.map_or(isl.island_id, |(j, _)| j);
                    cand_peer_hint = Some(PeerHint {
                        source_island: src_isl,
                        matched_blocks: l2_shared_hits,
                        prefer_shared_l2: true,
                        allow_pix_p2p: false,
                        estimated_transfer_ms: l2_transfer_ms,
                    });
                }
            }

            // Option 2: Opt-in single-switch PIX L1.5 direct peer P2P KV transfer.
            if pix_p2p_active {
                if let Some((src_isl, peer_blks)) = best_healthy_peer {
                    let peer_hit_tokens = (peer_blks as u64)
                        .saturating_mul(page_sz)
                        .min(token_count as u64);
                    let peer_extra_tokens = peer_hit_tokens.saturating_sub(gpu_hit_tokens);
                    let p2p_transfer_ms = ((peer_extra_tokens as f64)
                        * self.cost_model.bytes_per_token)
                        / pix_bw_bytes_per_ms;
                    let peer_rem_tokens = (token_count as u64).saturating_sub(peer_hit_tokens);
                    let p2p_total_ms = p2p_transfer_ms + (peer_rem_tokens as f64) / prefill_rate;
                    if p2p_total_ms < best_compute_ms {
                        best_compute_ms = p2p_total_ms;
                        cand_peer_hint = Some(PeerHint {
                            source_island: src_isl,
                            matched_blocks: peer_blks,
                            prefer_shared_l2: false,
                            allow_pix_p2p: true,
                            estimated_transfer_ms: p2p_transfer_ms,
                        });
                    }
                }
            }

            let estimated_ttft_ms = queue_wait_ms + best_compute_ms;

            let affinity = (matched as f64) * self.prefix_weight;
            let load_pen = (isl.active_requests as f64) * self.load_weight
                + (isl.queued_tokens as f64) / 4096.0
                + isl.kv_usage_ratio * self.kv_weight;

            evals.push(CandidateEval {
                island_id: isl.island_id,
                matched,
                healthy: isl.healthy,
                active_requests: isl.active_requests,
                kv_usage_ratio: isl.kv_usage_ratio,
                active_overloaded,
                kv_overloaded,
                queued_overloaded,
                load_pen,
                estimated_ttft_ms,
                score: affinity - load_pen,
                peer_hint: cand_peer_hint,
            });
        }

        let mut best_idx = 0usize;
        for (idx, cand) in evals.iter().enumerate() {
            if cand.matched > 0 {
                let better_prefix = match best_prefix_idx {
                    None => true,
                    Some(cur_idx) => {
                        let cur_p = &evals[cur_idx];
                        cand.matched > cur_p.matched
                            || (cand.matched == cur_p.matched && cand.tier() < cur_p.tier())
                            || (cand.matched == cur_p.matched
                                && cand.tier() == cur_p.tier()
                                && cand.estimated_ttft_ms < cur_p.estimated_ttft_ms)
                    }
                };
                if better_prefix {
                    best_prefix_idx = Some(idx);
                }
            }

            if idx > 0 {
                let cur = &evals[best_idx];
                // Tiered selection:
                //   1) (healthy, !kv_overloaded) tier strictly dominates (hard OOM/health guardrails)
                //   2) Within KV-saturated / unhealthy fallback tiers, pick lightest load first
                //   3) Within tier 0, pick lowest smooth E[TTFT(i)]
                //   4) Deterministic prefix-hash tie-break
                let replace = if cand.tier() != cur.tier() {
                    cand.tier() < cur.tier()
                } else if cand.tier() >= 1 && (cand.load_pen - cur.load_pen).abs() > 1e-9 {
                    cand.load_pen < cur.load_pen
                } else if (cand.estimated_ttft_ms - cur.estimated_ttft_ms).abs() > 1e-6 {
                    cand.estimated_ttft_ms < cur.estimated_ttft_ms
                } else {
                    cand.island_id == preferred
                };
                if replace {
                    best_idx = idx;
                }
            }
        }

        let chosen = &evals[best_idx];
        let best_prefix = best_prefix_idx.map(|i| &evals[i]);
        let best_prefix_island_id = best_prefix.map(|p| p.island_id);
        let best_prefix_blocks = best_prefix.map_or(0, |p| p.matched);

        let (reason, load_balanced_override, kv_overload_override, prefix_affinity_hit) =
            if healthy_candidates == 0 {
                (
                    RouteReason::AllUnhealthyFallback,
                    true,
                    chosen.kv_overloaded,
                    false,
                )
            } else if all_healthy_kv_overloaded {
                (
                    RouteReason::AllOverloadedFallback,
                    true,
                    chosen.kv_overloaded,
                    chosen.matched > 0 && Some(chosen.island_id) == best_prefix_island_id,
                )
            } else if let Some(prefix_isl) = best_prefix {
                if chosen.island_id != prefix_isl.island_id {
                    if !prefix_isl.healthy {
                        (RouteReason::UnhealthyFailover, true, false, false)
                    } else if prefix_isl.kv_overloaded {
                        (RouteReason::KvWatermarkOverflow, true, true, false)
                    } else if chosen.estimated_ttft_ms < prefix_isl.estimated_ttft_ms {
                        if prefix_isl.active_overloaded {
                            (RouteReason::ActiveLoadOverflow, true, false, false)
                        } else if prefix_isl.queued_overloaded {
                            (RouteReason::QueuedTokensOverflow, true, false, false)
                        } else {
                            (RouteReason::LoadBalanced, true, false, false)
                        }
                    } else {
                        (
                            RouteReason::LoadBalanced,
                            false,
                            false,
                            chosen.matched > 0 && Some(chosen.island_id) == best_prefix_island_id,
                        )
                    }
                } else {
                    let skipped_unhealthy_prefix = evals.iter().any(|c| {
                        !c.healthy
                            && c.island_id != chosen.island_id
                            && c.matched > 0
                            && c.matched >= chosen.matched
                    });
                    if skipped_unhealthy_prefix {
                        (RouteReason::UnhealthyFailover, true, false, false)
                    } else {
                        (RouteReason::PrefixAffinity, false, false, true)
                    }
                }
            } else {
                (RouteReason::LoadBalanced, false, false, false)
            };

        RouteDecision {
            island_id: chosen.island_id,
            matched_prefix_blocks: chosen.matched,
            score: chosen.score,
            estimated_ttft_ms: chosen.estimated_ttft_ms,
            load_balanced_override,
            reason,
            prefix_affinity_hit,
            kv_overload_override,
            healthy_candidates,
            best_prefix_island_id,
            best_prefix_blocks,
            selected_active_requests: chosen.active_requests,
            selected_kv_usage_ratio: chosen.kv_usage_ratio,
            peer_hint: chosen.peer_hint,
            l2_shared_matched_blocks: l2_shared_hits,
        }
    }

    /// Route a request AND immediately record its load & prefix blocks on the selected island.
    /// When `num_islands == 1`, takes a zero-hash, zero-allocation fast path.
    pub fn dispatch_request(
        &mut self,
        token_ids: &[u32],
        mm_block_hashes: &[[u8; 32]],
    ) -> RouteDecision {
        if self.islands.len() == 1 {
            let decision = self.single_island_decision();
            self.on_request_dispatched(0, token_ids.len() as u64, &[]);
            return decision;
        }
        let hashes = compute_block_hashes(token_ids, self.page_size, mm_block_hashes);
        self.dispatch_with_hashes(token_ids.len(), &hashes)
    }

    /// Position-aware variant of `dispatch_request` that injects each multimodal
    /// image digest at its exact logical block index.
    pub fn dispatch_request_with_mm_salts(
        &mut self,
        token_ids: &[u32],
        mm_block_salts: &[(usize, [u8; 32])],
    ) -> RouteDecision {
        if self.islands.len() == 1 {
            let decision = self.single_island_decision();
            self.on_request_dispatched(0, token_ids.len() as u64, &[]);
            return decision;
        }
        let hashes = compute_block_hashes_with_mm_salts(token_ids, self.page_size, mm_block_salts);
        self.dispatch_with_hashes(token_ids.len(), &hashes)
    }

    /// Route and dispatch using precomputed block hashes (avoids hashing under router mutexes).
    pub fn dispatch_request_with_hashes(
        &mut self,
        token_len: usize,
        hashes: &[BlockHash],
    ) -> RouteDecision {
        if self.islands.len() == 1 {
            let decision = self.single_island_decision();
            self.on_request_dispatched(0, token_len as u64, &[]);
            return decision;
        }
        self.dispatch_with_hashes(token_len, hashes)
    }

    fn dispatch_with_hashes(&mut self, token_len: usize, hashes: &[BlockHash]) -> RouteDecision {
        let decision = self.route_with_hashes(hashes, token_len);
        // Do NOT optimistically pollute `dst`'s GPU-hot `tracked_prefixes` when an overload
        // override occurred; prefixes are tracked only when affinity holds or explicitly committed.
        let hashes_to_track = if decision.load_balanced_override {
            &[]
        } else {
            hashes
        };
        let matched_tokens = (decision.matched_prefix_blocks as u64)
            .saturating_mul(self.page_size as u64)
            .min(token_len as u64);
        let net_unmatched = (token_len as u64).saturating_sub(matched_tokens);
        self.record_dispatch_net(decision.island_id, net_unmatched, hashes_to_track);
        if decision.prefix_affinity_hit {
            self.total_prefix_hits = self.total_prefix_hits.saturating_add(1);
            if let Some(isl) = self.islands.get_mut(decision.island_id) {
                isl.prefix_hit_requests_total = isl.prefix_hit_requests_total.saturating_add(1);
            }
        }
        if decision.reason == RouteReason::UnhealthyFailover {
            self.total_unhealthy_failovers = self.total_unhealthy_failovers.saturating_add(1);
            if let Some(isl) = self.islands.get_mut(decision.island_id) {
                isl.unhealthy_failovers_total = isl.unhealthy_failovers_total.saturating_add(1);
            }
        } else if decision.load_balanced_override {
            self.total_overload_redirects = self.total_overload_redirects.saturating_add(1);
            if let Some(isl) = self.islands.get_mut(decision.island_id) {
                isl.overload_redirects_total = isl.overload_redirects_total.saturating_add(1);
            }
        }
        decision
    }

    pub fn on_request_dispatched(
        &mut self,
        island_id: usize,
        prompt_tokens: u64,
        prefix_hashes: &[BlockHash],
    ) {
        let single_island = self.islands.len() == 1;
        let page_sz = self.page_size as u64;
        let matched_prefix_tokens = if !single_island && !prefix_hashes.is_empty() {
            self.islands.get(island_id).map_or(0, |isl| {
                (count_contiguous_prefix_blocks(isl, prefix_hashes) as u64)
                    .saturating_mul(page_sz)
            })
        } else {
            0
        };
        let net_unmatched = prompt_tokens.saturating_sub(matched_prefix_tokens);
        self.record_dispatch_net(island_id, net_unmatched, prefix_hashes);
    }

    fn record_dispatch_net(
        &mut self,
        island_id: usize,
        net_unmatched_tokens: u64,
        prefix_hashes: &[BlockHash],
    ) {
        self.tick = self.tick.saturating_add(1);
        let now = self.tick;
        let single_island = self.islands.len() == 1;
        let cap = self.max_tracked_blocks_per_island;
        if let Some(isl) = self.islands.get_mut(island_id) {
            isl.active_requests = isl.active_requests.saturating_add(1);
            isl.queued_tokens = isl.queued_tokens.saturating_add(net_unmatched_tokens);
            isl.routed_requests_total = isl.routed_requests_total.saturating_add(1);
            self.total_routed_requests = self.total_routed_requests.saturating_add(1);

            if !single_island && !prefix_hashes.is_empty() {
                insert_island_prefixes(isl, prefix_hashes, now, cap);
            }
        }
    }

    pub fn on_request_finished(&mut self, island_id: usize, prompt_tokens: u64) {
        if let Some(isl) = self.islands.get_mut(island_id) {
            isl.active_requests = isl.active_requests.saturating_sub(1);
            isl.queued_tokens = isl.queued_tokens.saturating_sub(prompt_tokens);
        }
    }

    pub fn update_island_telemetry(
        &mut self,
        island_id: usize,
        active_requests: u32,
        queued_tokens: u64,
        kv_usage_ratio: f64,
    ) {
        self.tick = self.tick.saturating_add(1);
        let now = self.tick;
        if let Some(isl) = self.islands.get_mut(island_id) {
            isl.active_requests = active_requests;
            isl.queued_tokens = queued_tokens;
            isl.kv_usage_ratio = if kv_usage_ratio.is_finite() {
                kv_usage_ratio.clamp(0.0, 1.0)
            } else {
                0.0
            };
            isl.last_telemetry_tick = now;
        }
    }

    pub fn evict_island_prefix(&mut self, island_id: usize, hash: BlockHash) {
        if let Some(isl) = self.islands.get_mut(island_id) {
            if let Some(old_tick) = isl.tracked_prefixes.remove(&hash) {
                isl.prefix_lru.remove(&(old_tick, hash));
                isl.evicted_prefix_blocks_total =
                    isl.evicted_prefix_blocks_total.saturating_add(1);
            }
        }
    }
}

#[inline]
fn count_contiguous_prefix_blocks(isl: &IslandState, hashes: &[BlockHash]) -> usize {
    let mut matched = 0usize;
    for &h in hashes {
        if isl.tracked_prefixes.contains_key(&h)
            || isl.active_prefix_block_refs.contains_key(&h)
        {
            matched += 1;
        } else {
            break;
        }
    }
    matched
}

#[inline]
fn count_contiguous_l2_blocks(l2: &HashMap<BlockHash, u64>, hashes: &[BlockHash]) -> usize {
    if l2.is_empty() {
        return 0;
    }
    let mut matched = 0usize;
    for &h in hashes {
        if l2.contains_key(&h) {
            matched += 1;
        } else {
            break;
        }
    }
    matched
}

fn insert_island_prefixes(
    isl: &mut IslandState,
    prefix_hashes: &[BlockHash],
    now: u64,
    cap: usize,
) {
    for &h in prefix_hashes {
        if let Some(old_tick) = isl.tracked_prefixes.insert(h, now) {
            if old_tick != now {
                isl.prefix_lru.remove(&(old_tick, h));
                isl.prefix_lru.insert((now, h));
            }
        } else {
            isl.prefix_lru.insert((now, h));
        }
    }
    while isl.tracked_prefixes.len() > cap {
        let Some((oldest_tick, oldest_hash)) = isl.prefix_lru.pop_first() else {
            break;
        };
        if isl.tracked_prefixes.get(&oldest_hash) == Some(&oldest_tick) {
            isl.tracked_prefixes.remove(&oldest_hash);
            isl.evicted_prefix_blocks_total = isl.evicted_prefix_blocks_total.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_island_bypass_skips_hashing_and_tracks_load() {
        let mut router = DpIslandRouter::new(1, DEFAULT_PAGE_SIZE);
        let prompt: Vec<u32> = (1..=256).collect();
        let d = router.dispatch_request(&prompt, &[]);
        assert_eq!(d.island_id, 0);
        assert_eq!(d.reason, RouteReason::SingleIslandDirect);
        assert_eq!(d.matched_prefix_blocks, 0);
        assert!(!d.load_balanced_override);
        assert!(!d.prefix_affinity_hit);
        assert!(!d.kv_overload_override);
        assert_eq!(d.healthy_candidates, 1);
        assert_eq!(router.island(0).unwrap().tracked_prefix_count(), 0);
        assert_eq!(router.island(0).unwrap().active_requests, 1);
        assert_eq!(router.island(0).unwrap().queued_tokens, 256);
        assert_eq!(router.probe_prefix_hits(&prompt, &[]), vec![0]);

        router.on_request_finished(0, 256);
        let snap = router.snapshot();
        assert!(snap.single_island_bypass);
        assert_eq!(snap.total_routed_requests, 1);
        assert_eq!(snap.islands[0].active_requests, 0);
    }

    #[test]
    fn prefix_affinity_and_kv_watermark_active_queued_and_health_breakers() {
        let mut router = DpIslandRouter::dp2_default();
        assert_eq!(router.page_size(), DEFAULT_PAGE_SIZE * 2);
        assert_eq!(DpIslandRouter::dp2_for_dcp(1).page_size(), 16);
        assert_eq!(DpIslandRouter::dp2_for_dcp(2).page_size(), 32);
        assert_eq!(DpIslandRouter::dp2_for_dcp(4).page_size(), 64);
        let sys: Vec<u32> = (1..=128).collect();
        let mut req_a = sys.clone();
        req_a.extend(1000..1032);
        let mut req_b = sys.clone();
        req_b.extend(2000..2032);

        let d1 = router.dispatch_request(&req_a, &[]);
        let home = d1.island_id;
        let peer = 1 - home;
        assert_eq!(d1.reason, RouteReason::LoadBalanced);

        // Prefix probe reports exact 4 shared full 32-token logical blocks on home, 0 on peer.
        let hits = router.probe_prefix_hits(&req_b, &[]);
        assert_eq!(hits[home], 4);
        assert_eq!(hits[peer], 0);
        assert_eq!(router.probe_island_prefix_hit(home, &req_b, &[]), 4);

        // Under low load & low KV, request B sticks to home via PrefixAffinity.
        let d2 = router.dispatch_request(&req_b, &[]);
        assert_eq!(d2.island_id, home);
        assert_eq!(d2.reason, RouteReason::PrefixAffinity);
        assert!(d2.prefix_affinity_hit);
        assert!(!d2.load_balanced_override);
        assert!(!d2.kv_overload_override);

        // Active load imbalance breaker (2 vs 0 >= max_active_imbalance=2).
        let d3 = router.route_request(&req_b, &[]);
        assert_eq!(d3.island_id, peer);
        assert_eq!(d3.reason, RouteReason::ActiveLoadOverflow);
        assert!(d3.load_balanced_override);
        assert!(!d3.kv_overload_override);
        assert_eq!(d3.best_prefix_island_id, Some(home));
        assert_eq!(d3.best_prefix_blocks, 5);

        // KV watermark circuit breaker overrides even when active load is equal (1 vs 1).
        router.update_island_telemetry(home, 1, 160, 0.95);
        router.update_island_telemetry(peer, 1, 160, 0.25);
        let d4 = router.dispatch_request(&req_b, &[]);
        assert_eq!(d4.island_id, peer);
        assert_eq!(d4.reason, RouteReason::KvWatermarkOverflow);
        assert!(d4.load_balanced_override);
        assert!(d4.kv_overload_override);

        // NaN KV telemetry is sanitized to 0.0 instead of poisoning comparisons.
        router.update_island_telemetry(home, 0, 0, f64::NAN);
        assert_eq!(router.island(home).unwrap().kv_usage_ratio, 0.0);

        // Unhealthy island failover skips home even with longer prefix match and 0 load.
        assert!(router.set_island_healthy(home, false));
        router.update_island_telemetry(peer, 1, 100, 0.30);
        let d5 = router.dispatch_request(&req_b, &[]);
        assert_eq!(d5.island_id, peer);
        assert_eq!(d5.reason, RouteReason::UnhealthyFailover);
        assert!(d5.load_balanced_override);
        assert_eq!(d5.healthy_candidates, 1);

        // Optional queued-token imbalance breaker.
        let mut q_router = DpIslandRouter::dp2_default()
            .with_max_queued_token_imbalance(Some(2048));
        let dq1 = q_router.dispatch_request(&req_a, &[]);
        let q_home = dq1.island_id;
        q_router.update_island_telemetry(q_home, 1, 4096, 0.20);
        q_router.update_island_telemetry(1 - q_home, 1, 128, 0.20);
        let dq2 = q_router.route_request(&req_b, &[]);
        assert_eq!(dq2.island_id, 1 - q_home);
        assert_eq!(dq2.reason, RouteReason::QueuedTokensOverflow);
        assert!(dq2.load_balanced_override);
    }

    #[test]
    fn all_overloaded_and_all_unhealthy_fallbacks_remain_deterministic() {
        let mut router = DpIslandRouter::dp2_default();
        let sys: Vec<u32> = (1..=128).collect();
        let d1 = router.dispatch_request(&sys, &[]);
        let home = d1.island_id;

        router.update_island_telemetry(home, 0, 0, 0.96);
        router.update_island_telemetry(1 - home, 0, 0, 0.96);
        let d_ov = router.route_request(&sys, &[]);
        assert_eq!(d_ov.island_id, home);
        assert_eq!(d_ov.reason, RouteReason::AllOverloadedFallback);
        assert!(d_ov.load_balanced_override);
        assert!(d_ov.kv_overload_override);

        router.set_island_healthy(0, false);
        router.set_island_healthy(1, false);
        let d_dead = router.route_request(&sys, &[]);
        assert_eq!(d_dead.healthy_candidates, 0);
        assert_eq!(d_dead.reason, RouteReason::AllUnhealthyFallback);
        assert!(d_dead.load_balanced_override);
    }

    #[test]
    fn lru_eviction_and_prefix_reset_update_counters() {
        let mut router = DpIslandRouter::dp2_default().with_max_tracked_blocks_per_island(4);
        let p1: Vec<u32> = (1..=192).collect(); // 6 full 32-token logical blocks > cap 4
        let d1 = router.dispatch_request(&p1, &[]);
        let isl = router.island(d1.island_id).unwrap();
        assert_eq!(isl.tracked_prefix_count(), 4);
        assert_eq!(isl.evicted_prefix_blocks_total, 2);

        router.reset_island_prefixes(d1.island_id);
        let isl_after = router.island(d1.island_id).unwrap();
        assert_eq!(isl_after.tracked_prefix_count(), 0);
        assert_eq!(isl_after.evicted_prefix_blocks_total, 6);
    }

    #[test]
    fn long_64k_shared_prefix_still_triggers_kv_and_load_circuit_breakers() {
        let mut router = DpIslandRouter::dp2_default();
        // 64K tokens = 2048 full 32-token logical blocks (@ DCP=2).
        let prompt_64k: Vec<u32> = (1..=65_536).collect();
        let d1 = router.dispatch_request(&prompt_64k, &[]);
        let home = d1.island_id;
        let peer = 1 - home;
        assert_eq!(router.probe_island_prefix_hit(home, &prompt_64k, &[]), 2048);
        assert_eq!(router.probe_island_prefix_hit(peer, &prompt_64k, &[]), 0);

        // 1. KV watermark >= 0.92 MUST strictly overflow away from home despite 2048-block affinity.
        router.update_island_telemetry(home, 1, 65_536, 0.95);
        router.update_island_telemetry(peer, 1, 65_536, 0.20);
        let d_kv = router.route_request(&prompt_64k, &[]);
        assert_eq!(d_kv.island_id, peer);
        assert_eq!(d_kv.reason, RouteReason::KvWatermarkOverflow);
        assert!(d_kv.load_balanced_override);
        assert!(d_kv.kv_overload_override);
        assert!(!d_kv.prefix_affinity_hit);
        assert_eq!(d_kv.best_prefix_island_id, Some(home));
        assert_eq!(d_kv.best_prefix_blocks, 2048);

        // 2. Under the T10-calibrated smooth TTFT cost model (no cross-island P2P migration),
        //    even 40 active requests on `home` (~411 ms) is far cheaper than recomputing a 64K
        //    hot prefix from scratch on cold `peer` (8,192 ms) -> MUST stay on `home`!
        router.update_island_telemetry(home, 3, 65_536, 0.20);
        router.update_island_telemetry(peer, 1, 65_536, 0.20);
        let d_stay = router.route_request(&prompt_64k, &[]);
        assert_eq!(d_stay.island_id, home);
        assert_eq!(d_stay.reason, RouteReason::PrefixAffinity);
        assert!(!d_stay.load_balanced_override);

        router.update_island_telemetry(home, 40, 65_536, 0.20);
        router.update_island_telemetry(peer, 1, 65_536, 0.20);
        let d_stay_40 = router.route_request(&prompt_64k, &[]);
        assert_eq!(d_stay_40.island_id, home);
        assert_eq!(d_stay_40.reason, RouteReason::PrefixAffinity);
        assert!(!d_stay_40.load_balanced_override);

        //    Overflow to cold `peer` triggers only when `home` queue wait genuinely exceeds
        //    the 8,192 ms full-recompute cost on `peer`.
        router.update_island_telemetry(home, 800, 65_536, 0.20);
        router.update_island_telemetry(peer, 1, 65_536, 0.20);
        let d_load = router.route_request(&prompt_64k, &[]);
        assert_eq!(d_load.island_id, peer);
        assert_eq!(d_load.reason, RouteReason::ActiveLoadOverflow);
        assert!(d_load.load_balanced_override);
        assert!(!d_load.kv_overload_override);

        // 3. When ALL healthy islands are KV-saturated, fallback picks lightest load (peer), not 2048-block home.
        router.update_island_telemetry(home, 2, 131_072, 0.95);
        router.update_island_telemetry(peer, 0, 0, 0.93);
        let d_all_ov = router.route_request(&prompt_64k, &[]);
        assert_eq!(d_all_ov.island_id, peer);
        assert_eq!(d_all_ov.reason, RouteReason::AllOverloadedFallback);
        assert!(d_all_ov.load_balanced_override);
        assert!(d_all_ov.kv_overload_override);
    }

    #[test]
    fn default_queued_token_imbalance_prevents_131k_island_stacking() {
        let mut router = DpIslandRouter::dp2_default();
        assert_eq!(
            router.max_queued_token_imbalance(),
            Some(DEFAULT_MAX_QUEUED_TOKEN_IMBALANCE)
        );
        let prompt_131k: Vec<u32> = (1..=131_072).collect();
        let d1 = router.dispatch_request(&prompt_131k, &[]);
        let home = d1.island_id;
        let peer = 1 - home;

        // A second 131K prompt sharing only the first 64K prefix (64K new tokens) MUST overflow
        // onto `peer` because `home` wait (~15.4s) + 64K prefill (8.2s) > cold `peer` (16.4s).
        let mut prompt_131k_ext: Vec<u32> = (1..=65_536).collect();
        prompt_131k_ext.extend(500_000..565_536);
        let d2 = router.route_request(&prompt_131k_ext, &[]);
        assert_eq!(d2.island_id, peer);
        assert_eq!(d2.reason, RouteReason::QueuedTokensOverflow);
        assert!(d2.load_balanced_override);

        // Explicitly disabling queued-token wait restores pure prefix affinity.
        let mut disabled = router.clone().with_max_queued_token_imbalance(None);
        assert_eq!(disabled.max_queued_token_imbalance(), None);
        let d3 = disabled.route_request(&prompt_131k_ext, &[]);
        assert_eq!(d3.island_id, home);
        assert_eq!(d3.reason, RouteReason::PrefixAffinity);
        disabled.set_max_queued_token_imbalance(Some(65_536));
        assert_eq!(disabled.max_queued_token_imbalance(), Some(65_536));
        assert_eq!(
            disabled.route_request(&prompt_131k_ext, &[]).reason,
            RouteReason::QueuedTokensOverflow
        );
    }

    #[test]
    fn smooth_queued_and_active_wait_has_no_step_cliff() {
        let mut router = DpIslandRouter::dp2_default();
        let prompt: Vec<u32> = (1..=128).collect();
        let d1 = router.dispatch_request(&prompt, &[]);
        let home = d1.island_id;
        let peer = 1 - home;
        router.update_island_telemetry(peer, 0, 0, 0.0);

        // Keep `home` selected (with a long 64K prefix) so `estimated_ttft_ms` reports `home`'s curve.
        let long_prompt: Vec<u32> = (1..=65_536).collect();
        let h_long = compute_block_hashes(&long_prompt, router.page_size(), &[]);
        router.record_committed_prefixes(home, &h_long);

        let mut prev_ms = -1.0_f64;
        let mut ttft_at_32767 = 0.0_f64;
        let mut ttft_at_32768 = 0.0_f64;
        for q in [0u64, 1024, 16_384, 32_767, 32_768, 32_769, 49_152] {
            router.update_island_telemetry(home, 1, q, 0.0);
            let d = router.route_request(&long_prompt, &[]);
            assert_eq!(d.island_id, home);
            assert!(
                d.estimated_ttft_ms > prev_ms,
                "TTFT must increase strictly monotonically at q={q}: {} <= {}",
                d.estimated_ttft_ms,
                prev_ms
            );
            if q == 32_767 {
                ttft_at_32767 = d.estimated_ttft_ms;
            } else if q == 32_768 {
                ttft_at_32768 = d.estimated_ttft_ms;
            }
            prev_ms = d.estimated_ttft_ms;
        }
        // Step across `DEFAULT_MAX_QUEUED_TOKEN_IMBALANCE` (32767 -> 32768) must be < 1 ms (no cliff!).
        assert!(
            (ttft_at_32768 - ttft_at_32767) < 1.0,
            "unexpected cliff across 32767->32768: {} -> {}",
            ttft_at_32767,
            ttft_at_32768
        );
    }

    #[test]
    fn parse_max_queued_token_imbalance_env_value_handles_overrides() {
        assert_eq!(
            parse_max_queued_token_imbalance_env_value(None),
            Some(DEFAULT_MAX_QUEUED_TOKEN_IMBALANCE)
        );
        assert_eq!(
            parse_max_queued_token_imbalance_env_value(Some("  ")),
            Some(DEFAULT_MAX_QUEUED_TOKEN_IMBALANCE)
        );
        assert_eq!(parse_max_queued_token_imbalance_env_value(Some("0")), None);
        assert_eq!(parse_max_queued_token_imbalance_env_value(Some("off")), None);
        assert_eq!(
            parse_max_queued_token_imbalance_env_value(Some("NONE")),
            None
        );
        assert_eq!(
            parse_max_queued_token_imbalance_env_value(Some("false")),
            None
        );
        assert_eq!(
            parse_max_queued_token_imbalance_env_value(Some("disabled")),
            None
        );
        assert_eq!(
            parse_max_queued_token_imbalance_env_value(Some("16384")),
            Some(16_384)
        );
        assert_eq!(
            parse_max_queued_token_imbalance_env_value(Some("not-a-number")),
            Some(DEFAULT_MAX_QUEUED_TOKEN_IMBALANCE)
        );
    }

    #[test]
    fn btreeset_lru_eviction_handles_over_65k_blocks_in_order() {
        let mut router = DpIslandRouter::dp2_default();
        let cap = 65_536usize;
        let overflow = 256usize;
        let total = cap + overflow;
        let batch_hashes: Vec<BlockHash> = (1..=total as u64).collect();
        // Insert first batch of 65,536 hashes, refresh hash #1, then insert 256 new hashes.
        router.on_request_dispatched(0, 0, &batch_hashes[..cap]);
        router.on_request_dispatched(0, 0, &[1u64]);
        router.on_request_dispatched(0, 0, &batch_hashes[cap..]);

        let isl = router.island(0).unwrap();
        assert_eq!(isl.tracked_prefix_count(), cap);
        assert_eq!(isl.prefix_lru.len(), cap);
        assert_eq!(isl.evicted_prefix_blocks_total, overflow as u64);
        // Hash #1 was refreshed so it stays; oldest unrefreshed hashes #2..=257 are evicted.
        assert!(isl.tracked_prefixes.contains_key(&1u64));
        assert!(!isl.tracked_prefixes.contains_key(&2u64));
        assert!(!isl.tracked_prefixes.contains_key(&(overflow as u64 + 1)));
        assert!(isl.tracked_prefixes.contains_key(&(overflow as u64 + 2)));
        assert!(isl.tracked_prefixes.contains_key(&(total as u64)));

        // Direct eviction keeps `tracked_prefixes` and `prefix_lru` in lockstep.
        router.evict_island_prefix(0, total as u64);
        let isl_after = router.island(0).unwrap();
        assert_eq!(isl_after.tracked_prefix_count(), cap - 1);
        assert_eq!(isl_after.prefix_lru.len(), cap - 1);
        assert_eq!(isl_after.evicted_prefix_blocks_total, overflow as u64 + 1);
    }

    #[test]
    fn overflow_reason_not_misclassified_as_unhealthy_failover() {
        let mut router = DpIslandRouter::new(3, 32);
        let shared = vec![101u64, 102, 103, 104];
        // Island 0: healthy, 4-block prefix match.
        router.on_request_dispatched(0, 128, &shared);
        // Island 2: unhealthy, tied 4-block prefix match.
        router.on_request_dispatched(2, 128, &shared);
        router.set_island_healthy(2, false);

        // 1. Healthy prefix home is KV-saturated -> MUST report KvWatermarkOverflow, NOT UnhealthyFailover.
        router.update_island_telemetry(0, 1, 128, 0.95);
        router.update_island_telemetry(1, 1, 128, 0.20);
        let d_kv = router.route_with_hashes(&shared, 128);
        assert_eq!(d_kv.island_id, 1);
        assert_eq!(d_kv.reason, RouteReason::KvWatermarkOverflow);

        // 2. Healthy prefix home is active-load overloaded -> MUST report ActiveLoadOverflow, NOT UnhealthyFailover.
        router.update_island_telemetry(0, 3, 128, 0.20);
        router.update_island_telemetry(1, 1, 128, 0.20);
        let d_load = router.route_with_hashes(&shared, 128);
        assert_eq!(d_load.island_id, 1);
        assert_eq!(d_load.reason, RouteReason::ActiveLoadOverflow);

        // 3. When the unhealthy island genuinely owns the strictly longest prefix, UnhealthyFailover still fires.
        let longer = vec![101u64, 102, 103, 104, 105, 106];
        router.on_request_dispatched(2, 192, &longer);
        router.update_island_telemetry(0, 1, 128, 0.20);
        let d_fail = router.route_with_hashes(&longer, 192);
        assert_eq!(d_fail.reason, RouteReason::UnhealthyFailover);
    }

    #[test]
    fn t10_cost_model_net_unmatched_no_dst_pollution_and_reset_fixes() {
        let mut router = DpIslandRouter::dp2_default().with_link_class(P2pLinkClass::PixPhb);
        assert_eq!(router.cost_model().prefill_tokens_per_ms, 8.0);
        router.set_cost_model(CostModelParams::for_bytes_per_token(9_216.0));
        assert_eq!(router.cost_model().bytes_per_token, 9_216.0);

        // Net unmatched token accounting: 160 tok -> 160; second req shares 4 blocks (128 tok) -> +32 = 192.
        let p1: Vec<u32> = (1..=160).collect();
        let d1 = router.dispatch_request(&p1, &[]);
        let home = d1.island_id;
        let peer = 1 - home;
        assert_eq!(router.island(home).unwrap().queued_tokens, 160);

        let mut p2: Vec<u32> = (1..=128).collect();
        p2.extend(9000..9032);
        let d2 = router.dispatch_request(&p2, &[]);
        assert_eq!(d2.island_id, home);
        assert_eq!(d2.matched_prefix_blocks, 4);
        assert_eq!(router.island(home).unwrap().queued_tokens, 192);

        // Precomputed hashes + load_balanced_override MUST NOT pollute `dst` tracked_prefixes.
        router.update_island_telemetry(home, 0, 0, 0.95);
        router.update_island_telemetry(peer, 0, 0, 0.10);
        let pre_hashes = compute_block_hashes(&p1, router.page_size(), &[]);
        let d_ov = router.dispatch_request_with_hashes(p1.len(), &pre_hashes);
        assert_eq!(d_ov.island_id, peer);
        assert!(d_ov.load_balanced_override);
        assert_eq!(router.island(peer).unwrap().tracked_prefix_count(), 0);
        router.record_committed_prefixes(peer, &pre_hashes);
        assert_eq!(
            router.island(peer).unwrap().tracked_prefix_count(),
            pre_hashes.len()
        );

        // `reset_island_prefixes` clears prefixes AND stale active/queued/kv/telemetry fields.
        router.update_island_telemetry(home, 5, 4096, 0.88);
        router.reset_island_prefixes(home);
        let isl = router.island(home).unwrap();
        assert_eq!(isl.tracked_prefix_count(), 0);
        assert_eq!(isl.active_requests, 0);
        assert_eq!(isl.queued_tokens, 0);
        assert_eq!(isl.kv_usage_ratio, 0.0);
        assert_eq!(isl.last_telemetry_tick, 0);

        // Position-aware MM block salts preserve Block 0 prefix match across differing Block 1 images.
        let mut mm_router = DpIslandRouter::dp2_default();
        let tokens: Vec<u32> = (1..=128).collect();
        let salt_a = (1usize, [0xAA; 32]);
        let salt_b = (1usize, [0xBB; 32]);
        let dm = mm_router.dispatch_request_with_mm_salts(&tokens, &[salt_a]);
        let m_home = dm.island_id;
        let hits_same = mm_router.probe_prefix_hits_with_mm_salts(&tokens, &[salt_a]);
        let hits_diff = mm_router.probe_prefix_hits_with_mm_salts(&tokens, &[salt_b]);
        assert_eq!(hits_same[m_home], 4);
        assert_eq!(hits_same[1 - m_home], 0);
        assert_eq!(hits_diff[m_home], 1);

        // Typed construction from EffectiveRuntimeConfig bypasses env cleanly.
        let mut tuning = sm75_core::tuning::RtTuningConfig::default();
        tuning.dp_max_queued_token_imbalance = Some(16_384);
        let eff = sm75_core::tuning::EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &tuning,
            &sm75_core::tuning::HardwareTopologyProfile::reference_4xt10(),
            sm75_core::ModelArch::Qwen4Moe35BA3B,
            sm75_core::QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        let typed_router = DpIslandRouter::from_effective_tuning(2, 32, &eff);
        assert_eq!(typed_router.max_queued_token_imbalance(), Some(16_384));
        let disabled_router = DpIslandRouter::new_with_imbalance(2, 32, None);
        assert_eq!(disabled_router.max_queued_token_imbalance(), None);
    }

    #[test]
    fn shared_l2_and_opt_in_pix_p2p_and_active_prefix_snapshot_routing() {
        // 1. X299 SysQpi: Shared-L2 redirect works with `allow_pix_p2p = false`!
        let mut x299 = DpIslandRouter::dp2_default()
            .with_dp_kv_p2p_mode(DpKvP2pMode::Auto, false)
            .with_cost_model(CostModelParams::for_bytes_per_token(13_312.0));
        assert!(!x299.dp_kv_p2p_enabled());
        assert_eq!(x299.link_class(), P2pLinkClass::SysQpi);

        let prompt_64k: Vec<u32> = (1..=65_536).collect();
        let hashes_64k = compute_block_hashes(&prompt_64k, x299.page_size(), &[]);
        x299.record_committed_prefixes(0, &hashes_64k);
        x299.record_l2_shared_prefixes(&hashes_64k);
        // Island 0 has 12 active requests (~126 ms queue wait); Island 1 is idle and can pull
        // 64K KV from Shared-L2 in ~43.6 ms (< 126 ms) -> routes to Island 1 with Shared-L2 hint!
        x299.update_island_telemetry(0, 12, 0, 0.25);
        x299.update_island_telemetry(1, 0, 0, 0.10);
        let d_l2: DpRouteDecision = x299.route_request(&prompt_64k, &[]);
        assert_eq!(d_l2.island_id, 1);
        assert_eq!(d_l2.l2_shared_matched_blocks, hashes_64k.len());
        let hint_l2 = d_l2.peer_hint.expect("Shared-L2 PeerHint must be populated");
        assert!(hint_l2.prefer_shared_l2);
        assert!(!hint_l2.allow_pix_p2p);
        assert_eq!(hint_l2.source_island, 0);
        assert_eq!(hint_l2.matched_blocks, hashes_64k.len());
        assert!(hint_l2.estimated_transfer_ms > 20.0 && hint_l2.estimated_transfer_ms < 80.0);

        // 2. Single-switch PIX: `DpKvP2pMode::Auto` activates L1.5 P2P (`allow_pix_p2p = true`)!
        let mut pix = DpIslandRouter::dp2_default()
            .with_dp_kv_p2p_mode(DpKvP2pMode::Auto, true)
            .with_cost_model(CostModelParams::for_bytes_per_token(13_312.0));
        assert!(pix.dp_kv_p2p_enabled());
        assert_eq!(pix.link_class(), P2pLinkClass::PixPhb);
        pix.record_committed_prefixes(0, &hashes_64k);
        pix.update_island_telemetry(0, 10, 0, 0.25);
        pix.update_island_telemetry(1, 0, 0, 0.10);
        let d_pix = pix.route_request(&prompt_64k, &[]);
        assert_eq!(d_pix.island_id, 1);
        let hint_pix = d_pix.peer_hint.expect("PIX L1.5 PeerHint must be populated");
        assert!(!hint_pix.prefer_shared_l2);
        assert!(hint_pix.allow_pix_p2p);
        assert_eq!(hint_pix.source_island, 0);
        assert_eq!(hint_pix.matched_blocks, hashes_64k.len());
        assert!(hint_pix.estimated_transfer_ms > 15.0 && hint_pix.estimated_transfer_ms < 60.0);

        // 3. PR #51 active-prefix snapshot exposes in-flight prefixes before commit and cleans up.
        let mut snap_router = DpIslandRouter::dp2_default();
        let sys: Vec<u32> = (1..=256).collect();
        let sys_hashes = compute_block_hashes(&sys, snap_router.page_size(), &[]);
        snap_router.record_active_prefix_snapshot(1, 42, &sys_hashes);
        assert_eq!(snap_router.probe_island_prefix_hit(1, &sys, &[]), 8);
        let d_snap = snap_router.route_request(&sys, &[]);
        assert_eq!(d_snap.island_id, 1);
        assert_eq!(d_snap.reason, RouteReason::PrefixAffinity);
        snap_router.clear_active_prefix_snapshot(1, 42);
        assert_eq!(snap_router.probe_island_prefix_hit(1, &sys, &[]), 0);
    }
}
