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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouteDecision {
    pub island_id: usize,
    pub matched_prefix_blocks: usize,
    pub score: f64,
    pub load_balanced_override: bool,
    pub reason: RouteReason,
    pub prefix_affinity_hit: bool,
    pub kv_overload_override: bool,
    pub healthy_candidates: usize,
    pub best_prefix_island_id: Option<usize>,
    pub best_prefix_blocks: usize,
    pub selected_active_requests: u32,
    pub selected_kv_usage_ratio: f64,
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
    overloaded: bool,
    load_pen: f64,
    score: f64,
}

impl CandidateEval {
    /// Strict priority tier: `0` = healthy & non-overloaded, `1` = healthy & overloaded,
    /// `2` = unhealthy. Guarantees prefix affinity can NEVER override health or overload breakers.
    #[inline]
    fn tier(&self) -> u8 {
        if !self.healthy {
            2
        } else if self.overloaded {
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
    tick: u64,
    total_routed_requests: u64,
    total_prefix_hits: u64,
    total_overload_redirects: u64,
    total_unhealthy_failovers: u64,
}

impl DpIslandRouter {
    /// Create a `DpIslandRouter` for `num_islands` (e.g. `2` for 8×T10 `DP=2 × (TP4+EP4+DCP2)`).
    pub fn new(num_islands: usize, page_size: u32) -> Self {
        let count = num_islands.max(1);
        let islands = (0..count).map(IslandState::new).collect();
        Self {
            islands,
            page_size: page_size.max(1),
            prefix_weight: 2.0,
            load_weight: 3.0,
            kv_weight: 8.0,
            max_active_imbalance: 2,
            max_queued_token_imbalance: parse_max_queued_token_imbalance_env(),
            kv_saturation_threshold: 0.92,
            max_tracked_blocks_per_island: 65_536,
            tick: 0,
            total_routed_requests: 0,
            total_prefix_hits: 0,
            total_overload_redirects: 0,
            total_unhealthy_failovers: 0,
        }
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

    /// Clear tracked prefix hashes for an island (e.g. after a restart or KV cache flush).
    pub fn reset_island_prefixes(&mut self, island_id: usize) {
        if let Some(isl) = self.islands.get_mut(island_id) {
            let cleared = isl.tracked_prefixes.len() as u64;
            isl.tracked_prefixes.clear();
            isl.prefix_lru.clear();
            isl.evicted_prefix_blocks_total =
                isl.evicted_prefix_blocks_total.saturating_add(cleared);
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
        self.route_with_hashes(&hashes, token_ids.len(), false)
    }

    fn single_island_decision(&self) -> RouteDecision {
        let isl = &self.islands[0];
        RouteDecision {
            island_id: 0,
            matched_prefix_blocks: 0,
            score: 0.0,
            load_balanced_override: false,
            reason: RouteReason::SingleIslandDirect,
            prefix_affinity_hit: false,
            kv_overload_override: false,
            healthy_candidates: usize::from(isl.healthy),
            best_prefix_island_id: None,
            best_prefix_blocks: 0,
            selected_active_requests: isl.active_requests,
            selected_kv_usage_ratio: isl.kv_usage_ratio,
        }
    }

    fn route_with_hashes(
        &self,
        hashes: &[BlockHash],
        token_count: usize,
        portable: bool,
    ) -> RouteDecision {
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

        // A transferable checkpoint can be consumed on an idle island without
        // interrupting the island already decoding its source request.
        let active_gap = if portable {
            1
        } else {
            self.max_active_imbalance.max(1)
        };
        let tie_seed = hashes.first().copied().unwrap_or(token_count as u64);
        let preferred = (tie_seed as usize) % self.islands.len();

        let mut evals = Vec::with_capacity(self.islands.len());
        let mut best_prefix: Option<&CandidateEval> = None;
        let mut all_healthy_overloaded = healthy_candidates > 0;

        for isl in &self.islands {
            let matched = count_contiguous_prefix_blocks(isl, hashes);
            let active_overloaded =
                isl.active_requests >= min_active_base.saturating_add(active_gap);
            let kv_overloaded = isl.kv_usage_ratio >= self.kv_saturation_threshold;
            let queued_overloaded = self
                .max_queued_token_imbalance
                .is_some_and(|limit| isl.queued_tokens >= min_queued_base.saturating_add(limit));
            let overloaded = active_overloaded || kv_overloaded || queued_overloaded;
            if isl.healthy && !overloaded {
                all_healthy_overloaded = false;
            }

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
                overloaded,
                load_pen,
                score: affinity - load_pen,
            });
        }

        let mut best_idx = 0usize;
        for (idx, cand) in evals.iter().enumerate() {
            if cand.matched > 0 {
                let better_prefix = match best_prefix {
                    None => true,
                    Some(cur_p) => {
                        cand.matched > cur_p.matched
                            || (cand.matched == cur_p.matched && cand.tier() < cur_p.tier())
                            || (cand.matched == cur_p.matched
                                && cand.tier() == cur_p.tier()
                                && cand.score > cur_p.score)
                    }
                };
                if better_prefix {
                    best_prefix = Some(cand);
                }
            }

            if idx > 0 {
                let cur = &evals[best_idx];
                // Strict tiered selection:
                //   1) (healthy, !overloaded) tier strictly dominates regardless of prefix length
                //   2) Within overloaded / unhealthy fallback tiers, pick lightest load first
                //   3) Within same tier (and equal load on fallback), compare prefix-affinity score
                //   4) Deterministic prefix-hash tie-break
                let replace = if cand.tier() != cur.tier() {
                    cand.tier() < cur.tier()
                } else if cand.tier() >= 1 && (cand.load_pen - cur.load_pen).abs() > 1e-9 {
                    cand.load_pen < cur.load_pen
                } else if (cand.score - cur.score).abs() > 1e-9 {
                    cand.score > cur.score
                } else {
                    cand.island_id == preferred
                };
                if replace {
                    best_idx = idx;
                }
            }
        }

        let chosen = &evals[best_idx];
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
            } else if all_healthy_overloaded {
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
                    } else if prefix_isl.active_overloaded {
                        (RouteReason::ActiveLoadOverflow, true, false, false)
                    } else if prefix_isl.queued_overloaded {
                        (RouteReason::QueuedTokensOverflow, true, false, false)
                    } else {
                        (RouteReason::LoadBalanced, true, false, false)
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
            load_balanced_override,
            reason,
            prefix_affinity_hit,
            kv_overload_override,
            healthy_candidates,
            best_prefix_island_id,
            best_prefix_blocks,
            selected_active_requests: chosen.active_requests,
            selected_kv_usage_ratio: chosen.kv_usage_ratio,
        }
    }

    /// Route a request AND immediately record its load & prefix blocks on the selected island.
    /// When `num_islands == 1`, takes a zero-hash, zero-allocation fast path.
    pub fn dispatch_request(
        &mut self,
        token_ids: &[u32],
        mm_block_hashes: &[[u8; 32]],
    ) -> RouteDecision {
        self.dispatch_with_snapshot(token_ids, mm_block_hashes, false)
    }

    pub fn dispatch_with_snapshot(
        &mut self,
        token_ids: &[u32],
        mm_block_hashes: &[[u8; 32]],
        portable: bool,
    ) -> RouteDecision {
        if self.islands.len() == 1 {
            let decision = self.single_island_decision();
            self.on_request_dispatched(0, token_ids.len() as u64, &[]);
            return decision;
        }

        let hashes = compute_block_hashes(token_ids, self.page_size, mm_block_hashes);
        let decision = self.route_with_hashes(&hashes, token_ids.len(), portable);
        self.on_request_dispatched(decision.island_id, token_ids.len() as u64, &hashes);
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
        self.tick = self.tick.saturating_add(1);
        let now = self.tick;
        let single_island = self.islands.len() == 1;
        let cap = self.max_tracked_blocks_per_island;
        if let Some(isl) = self.islands.get_mut(island_id) {
            isl.active_requests = isl.active_requests.saturating_add(1);
            isl.queued_tokens = isl.queued_tokens.saturating_add(prompt_tokens);
            isl.routed_requests_total = isl.routed_requests_total.saturating_add(1);
            self.total_routed_requests = self.total_routed_requests.saturating_add(1);

            if !single_island && !prefix_hashes.is_empty() {
                // Only contiguous hits count. Retain the root and its nearest descendants
                // instead of evicting arbitrary pages with the same LRU timestamp.
                let keep = cap.min(prefix_hashes.len());
                isl.evicted_prefix_blocks_total = isl
                    .evicted_prefix_blocks_total
                    .saturating_add((prefix_hashes.len() - keep) as u64);
                for &h in &prefix_hashes[..keep] {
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
                        isl.evicted_prefix_blocks_total =
                            isl.evicted_prefix_blocks_total.saturating_add(1);
                    }
                }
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
        if isl.tracked_prefixes.contains_key(&h) {
            matched += 1;
        } else {
            break;
        }
    }
    matched
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_prefix_uses_idle_healthy_peer_only() {
        let mut router = DpIslandRouter::dp2_default();
        let input = vec![7; 4096];
        let source = router.dispatch_request(&input, &[]).island_id;
        router.update_island_telemetry(source, 1, 0, 0.1);
        assert_eq!(router.route_request(&input, &[]).island_id, source);
        let dest = router.dispatch_with_snapshot(&input, &[], true).island_id;
        assert_ne!(dest, source);
        router.set_island_healthy(dest, false);
        assert_eq!(
            router.dispatch_with_snapshot(&input, &[], true).island_id,
            source
        );
    }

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

        assert_eq!(router.probe_island_prefix_hit(d1.island_id, &p1, &[]), 4);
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

        // 2. Active-load imbalance MUST strictly overflow away from home despite 2048-block affinity.
        router.update_island_telemetry(home, 3, 65_536, 0.20);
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

        // Active gap is only 1 (< max_active_imbalance = 2), so queued-token circuit breaker
        // MUST overflow the second 131K request onto `peer`.
        let d2 = router.route_request(&prompt_131k, &[]);
        assert_eq!(d2.island_id, peer);
        assert_eq!(d2.reason, RouteReason::QueuedTokensOverflow);
        assert!(d2.load_balanced_override);

        // Explicitly disabling the breaker restores pure prefix affinity.
        let mut disabled = router.clone().with_max_queued_token_imbalance(None);
        assert_eq!(disabled.max_queued_token_imbalance(), None);
        let d3 = disabled.route_request(&prompt_131k, &[]);
        assert_eq!(d3.island_id, home);
        assert_eq!(d3.reason, RouteReason::PrefixAffinity);
        disabled.set_max_queued_token_imbalance(Some(65_536));
        assert_eq!(disabled.max_queued_token_imbalance(), Some(65_536));
        assert_eq!(
            disabled.route_request(&prompt_131k, &[]).reason,
            RouteReason::QueuedTokensOverflow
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
        let d_kv = router.route_with_hashes(&shared, 128, false);
        assert_eq!(d_kv.island_id, 1);
        assert_eq!(d_kv.reason, RouteReason::KvWatermarkOverflow);

        // 2. Healthy prefix home is active-load overloaded -> MUST report ActiveLoadOverflow, NOT UnhealthyFailover.
        router.update_island_telemetry(0, 3, 128, 0.20);
        router.update_island_telemetry(1, 1, 128, 0.20);
        let d_load = router.route_with_hashes(&shared, 128, false);
        assert_eq!(d_load.island_id, 1);
        assert_eq!(d_load.reason, RouteReason::ActiveLoadOverflow);

        // 3. When the unhealthy island genuinely owns the strictly longest prefix, UnhealthyFailover still fires.
        let longer = vec![101u64, 102, 103, 104, 105, 106];
        router.on_request_dispatched(2, 192, &longer);
        router.update_island_telemetry(0, 1, 128, 0.20);
        let d_fail = router.route_with_hashes(&longer, 192, false);
        assert_eq!(d_fail.reason, RouteReason::UnhealthyFailover);
    }
}
