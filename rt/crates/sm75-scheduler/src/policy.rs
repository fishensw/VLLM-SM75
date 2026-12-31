//! Pure-phase scheduling policy (`PureSpecDecode` / `PurePrefill` / `MixedFallback`),
//! calibrated stall-time prefill budget, decode-protecting `AdmissionWatermark`, and
//! LPM + SJF fast-lane + Aging-SRPT waiting queue ordering (`W2-H2`).

use sm75_core::tuning::{EffectiveRuntimeConfig, RtTuningConfig};
use sm75_core::Sm75Config;
use std::cmp::{Ordering, Reverse};

/// Prefill chunk tile alignment required by SM75 kernel launch efficiency.
pub const PREFILL_TILE_TOKENS: usize = 256;

/// Initial cold-start prefill cost estimate (seconds per token; 10K tok/s -> 1280 tok @ 150ms).
pub const DEFAULT_PREFILL_SECONDS_PER_TOKEN: f64 = 1.0 / 10_000.0;

/// Default EMA smoothing weight for online prefill step timing calibration.
pub const DEFAULT_PREFILL_EMA_ALPHA: f64 = 0.25;

/// Default remaining-token cutoff for the SJF fast lane.
pub const SJF_FAST_LANE_TOKENS: usize = 256;

/// Default number of waited scheduler steps before aging promotes a waiting request
/// ahead of younger work to eliminate long-context starvation.
pub const DEFAULT_AGING_STEP_INTERVAL: u64 = 16;

/// Default remaining-token credit per waited scheduler step for Aging-SRPT.
pub const DEFAULT_AGING_TOKENS_PER_STEP: usize = 128;

/// Default hold-off window (ms) for `pr/08` packed multi-request prefill coalescing (`0` disables).
pub const DEFAULT_PACKED_PREFILL_WAIT_MS: u64 = 120;

/// Default minimum active decode count required before prefill coalescing hold-off activates.
pub const DEFAULT_PACKED_PREFILL_MIN_DECODE: usize = 4;

/// Default maximum number of fresh prompts packed into one coalesced prefill batch.
pub const DEFAULT_PACKED_PREFILL_MAX_BATCH: usize = 4;

/// Default token budget ceiling for one coalesced packed prefill batch.
pub const DEFAULT_PACKED_PREFILL_MAX_TOKENS: usize = 8192;

/// Default minimum prompt token length eligible for packed prefill coalescing.
pub const DEFAULT_PACKED_PREFILL_MIN_LEN: usize = 128;

/// Configuration for FastLLM `pr/08`-style packed multi-request prefill coalescing hold-off.
///
/// When `active_decode >= min_active_decode` and free batch slots `>= 2`, staggered fresh
/// prompts (`cached == 0 && len >= min_prompt_len`) are held briefly (up to `wait_ms`) while
/// continuing to run `PureSpecDecode` steps so arrivals coalesce into 1 packed `PurePrefill`
/// batch (1x MoE weight read). When `active_decode < min_active_decode` (including C=1 / idle
/// benchmarks), hold-off is strictly **0 ms**.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillCoalesceConfig {
    /// Maximum hold-off window in milliseconds (`SM75_PACKED_PREFILL_WAIT_MS`, default `120`; `0` disables).
    pub wait_ms: u64,
    /// Minimum active decode sequences before coalescing activates (`SM75_PACKED_PREFILL_MIN_DECODE`, default `4`).
    pub min_active_decode: usize,
    /// Maximum fresh prompts packed in one coalesced batch (`SM75_PACKED_PREFILL_MAX_BATCH`, default `4`).
    pub max_batch: usize,
    /// Maximum combined prompt tokens in one coalesced batch (`SM75_PACKED_PREFILL_MAX_TOKENS`, default `8192`).
    pub max_tokens: usize,
    /// Minimum prompt length eligible for coalescing (`SM75_PACKED_PREFILL_MIN_LEN`, default `128`).
    pub min_prompt_len: usize,
}

impl Default for PrefillCoalesceConfig {
    fn default() -> Self {
        Self {
            wait_ms: DEFAULT_PACKED_PREFILL_WAIT_MS,
            min_active_decode: DEFAULT_PACKED_PREFILL_MIN_DECODE,
            max_batch: DEFAULT_PACKED_PREFILL_MAX_BATCH,
            max_tokens: DEFAULT_PACKED_PREFILL_MAX_TOKENS,
            min_prompt_len: DEFAULT_PACKED_PREFILL_MIN_LEN,
        }
    }
}

impl PrefillCoalesceConfig {
    /// Construct a typed `PrefillCoalesceConfig` directly without reading environment variables.
    pub fn new(
        wait_ms: u64,
        min_active_decode: usize,
        max_batch: usize,
        max_tokens: usize,
        min_prompt_len: usize,
    ) -> Self {
        Self {
            wait_ms,
            min_active_decode,
            max_batch,
            max_tokens,
            min_prompt_len,
        }
    }

    /// Construct from `sm75_core::tuning::RtTuningConfig` (zero env reads).
    pub fn from_tuning(tuning: &RtTuningConfig) -> Self {
        Self {
            wait_ms: tuning.packed_prefill_wait_ms,
            min_active_decode: tuning.packed_prefill_min_decode,
            max_batch: tuning.packed_prefill_max_batch,
            max_tokens: tuning.packed_prefill_max_tokens,
            min_prompt_len: tuning.packed_prefill_min_len,
        }
    }

    /// Construct from resolved `sm75_core::tuning::EffectiveRuntimeConfig` (zero env reads).
    pub fn from_effective(eff: &EffectiveRuntimeConfig) -> Self {
        Self {
            wait_ms: eff.packed_prefill_wait_ms,
            min_active_decode: eff.packed_prefill_min_decode,
            max_batch: eff.packed_prefill_max_batch,
            max_tokens: eff.packed_prefill_max_tokens,
            min_prompt_len: eff.packed_prefill_min_len,
        }
    }

    /// Pure testable parser accepting optional raw env strings for all five knobs.
    pub fn parse_env_values(
        wait_ms: Option<&str>,
        min_active_decode: Option<&str>,
        max_batch: Option<&str>,
        max_tokens: Option<&str>,
        min_prompt_len: Option<&str>,
    ) -> Self {
        fn parse_u64(raw: Option<&str>, default: u64) -> u64 {
            raw.and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(default)
        }
        fn parse_usize(raw: Option<&str>, default: usize) -> usize {
            raw.and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(default)
        }
        Self {
            wait_ms: parse_u64(wait_ms, DEFAULT_PACKED_PREFILL_WAIT_MS),
            min_active_decode: parse_usize(min_active_decode, DEFAULT_PACKED_PREFILL_MIN_DECODE),
            max_batch: parse_usize(max_batch, DEFAULT_PACKED_PREFILL_MAX_BATCH),
            max_tokens: parse_usize(max_tokens, DEFAULT_PACKED_PREFILL_MAX_TOKENS),
            min_prompt_len: parse_usize(min_prompt_len, DEFAULT_PACKED_PREFILL_MIN_LEN),
        }
    }

    /// Read `SM75_PACKED_PREFILL_*` configuration from process environment with clean defaults.
    pub fn from_env() -> Self {
        let wait_ms = std::env::var("SM75_PACKED_PREFILL_WAIT_MS").ok();
        let min_active_decode = std::env::var("SM75_PACKED_PREFILL_MIN_DECODE").ok();
        let max_batch = std::env::var("SM75_PACKED_PREFILL_MAX_BATCH").ok();
        let max_tokens = std::env::var("SM75_PACKED_PREFILL_MAX_TOKENS").ok();
        let min_prompt_len = std::env::var("SM75_PACKED_PREFILL_MIN_LEN").ok();
        Self::parse_env_values(
            wait_ms.as_deref(),
            min_active_decode.as_deref(),
            max_batch.as_deref(),
            max_tokens.as_deref(),
            min_prompt_len.as_deref(),
        )
    }

    /// Returns `true` when hold-off coalescing is active (`wait_ms > 0 && max_batch > 1 && max_tokens > 0`).
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.wait_ms > 0 && self.max_batch > 1 && self.max_tokens > 0
    }
}

/// Decision returned by [`PhaseSchedulerPolicy::evaluate_prefill_coalesce`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillCoalesceDecision {
    /// Hold-off inactive or conditions unmet; run ordinary scheduler admission & phase policy.
    Inactive,
    /// Defer fresh prefill admission and keep issuing `PureSpecDecode` steps while coalescing.
    DeferPrefill,
    /// Coalesced threshold (`count >= target_batch`, `tokens >= max_tokens`, or `elapsed >= wait_ms`)
    /// reached; admit up to `target_batch` prompts and fire `PurePrefill` with lifted `budget_cap`.
    FirePacked {
        target_batch: usize,
        budget_cap: usize,
    },
}

/// Minimum/maximum clamped EMA `seconds_per_token` bounds preventing degenerate budgets.
const MIN_SECONDS_PER_TOKEN: f64 = 1e-8;
const MAX_SECONDS_PER_TOKEN: f64 = 1.0;

/// Execution phase emitted by `ContinuousBatchScheduler::schedule`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StepPhase {
    /// Decode-only batch preserving `spec_k > 0` and `FULL_DECODE_ONLY` CUDA Graph capture.
    #[default]
    PureSpecDecode,
    /// Prefill-only batch sized by calibrated stall budget (or full budget when idle of decode).
    PurePrefill,
    /// Legacy mixed prefill+decode batch when `pure_phase_interleave == false`.
    MixedFallback,
}

/// Prefix-cache locality tier for Longest Prefix Match ordering (`L1 > L2 > Cold`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum PrefixTier {
    /// No contiguous prefix match (cold prefill).
    #[default]
    Cold = 0,
    /// Contiguous prefix match backed by CPU offload / L2 store.
    L2 = 1,
    /// Contiguous prefix match resident hot on GPU / L1 Radix pool.
    L1 = 2,
}

/// Read-only snapshot describing one waiting request for `QueueSorter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaitingCandidate {
    pub queue_index: usize,
    pub seq_id: u64,
    /// Total prompt token count.
    pub prompt_tokens: usize,
    /// Contiguous matched prefix blocks resident in GPU L1 (Radix).
    pub l1_prefix_blocks: usize,
    /// Additional contiguous matched prefix blocks resident in CPU L2 offload.
    pub l2_prefix_blocks: usize,
    /// Estimated uncached prompt tokens still requiring prefill compute.
    pub remaining_tokens: usize,
    /// Scheduler steps elapsed since the request entered the waiting queue.
    pub waited_steps: u64,
}

impl WaitingCandidate {
    #[inline]
    pub fn prefix_tier(&self) -> PrefixTier {
        if self.l1_prefix_blocks > 0 {
            PrefixTier::L1
        } else if self.l2_prefix_blocks > 0 {
            PrefixTier::L2
        } else {
            PrefixTier::Cold
        }
    }

    #[inline]
    pub fn total_prefix_blocks(&self) -> usize {
        self.l1_prefix_blocks.saturating_add(self.l2_prefix_blocks)
    }

    #[inline]
    pub fn is_sjf_fast_lane(&self, fast_lane_tokens: usize) -> bool {
        self.remaining_tokens <= fast_lane_tokens
    }
}

/// Waiting-queue prioritizer combining:
/// - Starvation guard (aged promotion once `waited_steps >= aging_promote_steps`)
/// - SJF fast lane (`remaining_tokens <= sjf_fast_lane_tokens`)
/// - LPM locality (`L1 > L2 > Cold`, then longest prefix match)
/// - Aging-SRPT (shortest effective remaining tokens after wait credit)
/// - Deterministic FIFO tie-break (`waited_steps` desc, `seq_id` asc)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueSorter {
    pub sjf_fast_lane_tokens: usize,
    pub aging_promote_steps: u64,
    pub aging_tokens_per_step: usize,
}

impl Default for QueueSorter {
    fn default() -> Self {
        Self {
            sjf_fast_lane_tokens: SJF_FAST_LANE_TOKENS,
            aging_promote_steps: DEFAULT_AGING_STEP_INTERVAL,
            aging_tokens_per_step: DEFAULT_AGING_TOKENS_PER_STEP,
        }
    }
}

impl QueueSorter {
    pub fn new(
        sjf_fast_lane_tokens: usize,
        aging_promote_steps: u64,
        aging_tokens_per_step: usize,
    ) -> Self {
        Self {
            sjf_fast_lane_tokens,
            aging_promote_steps: aging_promote_steps.max(1),
            aging_tokens_per_step,
        }
    }

    #[inline]
    pub fn is_aged_promoted(&self, cand: &WaitingCandidate) -> bool {
        cand.waited_steps >= self.aging_promote_steps
    }

    #[inline]
    pub fn effective_remaining_tokens(&self, cand: &WaitingCandidate) -> usize {
        let steps = cand.waited_steps.min(usize::MAX as u64) as usize;
        cand.remaining_tokens
            .saturating_sub(steps.saturating_mul(self.aging_tokens_per_step))
    }

    /// Strict total ordering key (guaranteed transitive for `slice::sort_by`).
    #[inline]
    fn sort_key(&self, c: &WaitingCandidate) -> (u8, Reverse<u64>, u8, Reverse<PrefixTier>, Reverse<usize>, Reverse<usize>, usize, Reverse<u64>, u64) {
        let aged_rank = if self.is_aged_promoted(c) { 0u8 } else { 1u8 };
        let aged_wait = if aged_rank == 0 { c.waited_steps } else { 0 };
        let fast_rank = if c.is_sjf_fast_lane(self.sjf_fast_lane_tokens) {
            0u8
        } else {
            1u8
        };
        (
            aged_rank,
            Reverse(aged_wait),
            fast_rank,
            Reverse(c.prefix_tier()),
            Reverse(c.l1_prefix_blocks),
            Reverse(c.total_prefix_blocks()),
            self.effective_remaining_tokens(c),
            Reverse(c.waited_steps),
            c.seq_id,
        )
    }

    #[inline]
    pub fn compare(&self, a: &WaitingCandidate, b: &WaitingCandidate) -> Ordering {
        self.sort_key(a).cmp(&self.sort_key(b))
    }

    pub fn sort_candidates(&self, candidates: &mut [WaitingCandidate]) {
        candidates.sort_by(|a, b| self.compare(a, b));
    }

    pub fn select_best_index(&self, candidates: &[WaitingCandidate]) -> Option<usize> {
        candidates
            .iter()
            .min_by(|a, b| self.compare(a, b))
            .map(|c| c.queue_index)
    }
}

/// Admission safety watermark preventing 32K-131K arrival storms from triggering
/// LIFO preemption against active decode sequences.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdmissionWatermark {
    pub conservativeness: f64,
}

impl Default for AdmissionWatermark {
    fn default() -> Self {
        Self {
            conservativeness: 1.0,
        }
    }
}

impl AdmissionWatermark {
    pub fn new(conservativeness: f64) -> Self {
        let c = if conservativeness.is_finite() && conservativeness >= 0.0 {
            conservativeness
        } else {
            1.0
        };
        Self { conservativeness: c }
    }

    /// Blocks reserved for active decoders:
    /// `ceil(active_decoders * conservativeness * 2.0).min(total_blocks / 8)`.
    #[inline]
    pub fn decoder_reserve_blocks(&self, active_decoders: usize, total_blocks: usize) -> usize {
        if active_decoders == 0 || total_blocks < 8 {
            return 0;
        }
        let raw_f = (active_decoders as f64) * self.conservativeness * 2.0;
        let raw = if raw_f.is_finite() && raw_f > 0.0 {
            raw_f.ceil().min(total_blocks as f64) as usize
        } else {
            0
        };
        raw.min(total_blocks / 8)
    }

    /// Remaining KV blocks available for admitting new work after reserving active decoder
    /// headroom and deducting `pending_running_prefill_blocks`.
    #[inline]
    pub fn admission_headroom_blocks(
        &self,
        available_blocks: usize,
        total_blocks: usize,
        active_decoders: usize,
        pending_running_prefill_blocks: usize,
    ) -> usize {
        let reserve = self.decoder_reserve_blocks(active_decoders, total_blocks);
        available_blocks
            .saturating_sub(reserve)
            .saturating_sub(pending_running_prefill_blocks)
    }

    /// Return `true` if a candidate requiring `candidate_blocks` (clamped to `>= 1`)
    /// fits within the protected admission headroom.
    #[inline]
    pub fn can_admit(
        &self,
        available_blocks: usize,
        total_blocks: usize,
        active_decoders: usize,
        pending_running_prefill_blocks: usize,
        candidate_blocks: usize,
    ) -> bool {
        let need = candidate_blocks.max(1);
        self.admission_headroom_blocks(
            available_blocks,
            total_blocks,
            active_decoders,
            pending_running_prefill_blocks,
        ) >= need
    }
}

/// Stateful pure-phase scheduler policy owning interleaving state, EMA prefill
/// timing calibration, admission watermark, and queue sorter.
#[derive(Debug, Clone)]
pub struct PhaseSchedulerPolicy {
    pure_phase_interleave: bool,
    prefill_stall_budget_ms: u32,
    ema_seconds_per_token: f64,
    ema_alpha: f64,
    calibrated: bool,
    calibration_samples: u64,
    last_phase: StepPhase,
    has_prior_step: bool,
    watermark: AdmissionWatermark,
    queue_sorter: QueueSorter,
    prefill_coalesce: PrefillCoalesceConfig,
    first_waiting_fresh_prefill_ms: Option<u64>,
}

impl PhaseSchedulerPolicy {
    pub fn from_config(config: &Sm75Config) -> Self {
        let coalesce = if let Some(ref eff) = config.effective_tuning {
            PrefillCoalesceConfig::from_effective(eff)
        } else {
            PrefillCoalesceConfig::from_env()
        };
        Self::new(config.pure_phase_interleave, config.prefill_stall_budget_ms)
            .with_prefill_coalesce(coalesce)
    }

    /// Construct `PhaseSchedulerPolicy` strictly from typed `EffectiveRuntimeConfig` (zero env reads).
    pub fn from_effective_tuning(config: &Sm75Config, eff: &EffectiveRuntimeConfig) -> Self {
        Self::new(config.pure_phase_interleave, config.prefill_stall_budget_ms)
            .with_prefill_coalesce(PrefillCoalesceConfig::from_effective(eff))
    }

    pub fn new(pure_phase_interleave: bool, prefill_stall_budget_ms: u32) -> Self {
        Self {
            pure_phase_interleave,
            prefill_stall_budget_ms,
            ema_seconds_per_token: DEFAULT_PREFILL_SECONDS_PER_TOKEN,
            ema_alpha: DEFAULT_PREFILL_EMA_ALPHA,
            calibrated: false,
            calibration_samples: 0,
            last_phase: StepPhase::PureSpecDecode,
            has_prior_step: false,
            watermark: AdmissionWatermark::default(),
            queue_sorter: QueueSorter::default(),
            prefill_coalesce: PrefillCoalesceConfig::default(),
            first_waiting_fresh_prefill_ms: None,
        }
    }

    pub fn with_prefill_coalesce(mut self, cfg: PrefillCoalesceConfig) -> Self {
        self.prefill_coalesce = cfg;
        if !cfg.is_enabled() {
            self.first_waiting_fresh_prefill_ms = None;
        }
        self
    }

    pub fn set_prefill_coalesce(&mut self, cfg: PrefillCoalesceConfig) {
        self.prefill_coalesce = cfg;
        if !cfg.is_enabled() {
            self.first_waiting_fresh_prefill_ms = None;
        }
    }

    #[inline]
    pub fn prefill_coalesce(&self) -> &PrefillCoalesceConfig {
        &self.prefill_coalesce
    }

    #[inline]
    pub fn prefill_coalesce_mut(&mut self) -> &mut PrefillCoalesceConfig {
        &mut self.prefill_coalesce
    }

    #[inline]
    pub fn first_waiting_fresh_prefill_ms(&self) -> Option<u64> {
        self.first_waiting_fresh_prefill_ms
    }

    #[inline]
    pub fn reset_prefill_coalesce_timer(&mut self) {
        self.first_waiting_fresh_prefill_ms = None;
    }

    /// Evaluate the `pr/08` packed multi-request prefill coalescing hold-off window at monotonic
    /// timestamp `now_ms`.
    pub fn evaluate_prefill_coalesce(
        &mut self,
        active_decode: usize,
        free_batch_slots: usize,
        waiting_fresh_count: usize,
        waiting_fresh_tokens: usize,
        any_ineligible_or_running_prefill: bool,
        now_ms: u64,
    ) -> PrefillCoalesceDecision {
        let cfg = self.prefill_coalesce;
        if !cfg.is_enabled()
            || any_ineligible_or_running_prefill
            || active_decode < cfg.min_active_decode
            || free_batch_slots < 2
            || waiting_fresh_count == 0
        {
            self.first_waiting_fresh_prefill_ms = None;
            return PrefillCoalesceDecision::Inactive;
        }

        let first_ms = *self.first_waiting_fresh_prefill_ms.get_or_insert(now_ms);
        let elapsed_ms = now_ms.saturating_sub(first_ms);
        let target_batch = cfg.max_batch.min(free_batch_slots);

        if waiting_fresh_count < target_batch
            && waiting_fresh_tokens < cfg.max_tokens
            && elapsed_ms < cfg.wait_ms
        {
            PrefillCoalesceDecision::DeferPrefill
        } else {
            // Keep `first_waiting_fresh_prefill_ms` armed until the scheduler actually admits
            // waiting prompts (`reset_prefill_coalesce_timer()`), so watermark-blocked steps
            // retry immediately instead of stalling another `wait_ms`.
            PrefillCoalesceDecision::FirePacked {
                target_batch,
                budget_cap: cfg.max_tokens,
            }
        }
    }

    pub fn with_conservativeness(mut self, conservativeness: f64) -> Self {
        self.watermark = AdmissionWatermark::new(conservativeness);
        self
    }

    pub fn with_ema_alpha(mut self, alpha: f64) -> Self {
        if alpha.is_finite() && alpha > 0.0 && alpha <= 1.0 {
            self.ema_alpha = alpha;
        }
        self
    }

    pub fn with_queue_sorter(mut self, sorter: QueueSorter) -> Self {
        self.queue_sorter = sorter;
        self
    }

    #[inline]
    pub fn pure_phase_interleave(&self) -> bool {
        self.pure_phase_interleave
    }

    pub fn set_pure_phase_interleave(&mut self, enabled: bool) {
        self.pure_phase_interleave = enabled;
    }

    #[inline]
    pub fn prefill_stall_budget_ms(&self) -> u32 {
        self.prefill_stall_budget_ms
    }

    pub fn set_prefill_stall_budget_ms(&mut self, budget_ms: u32) {
        self.prefill_stall_budget_ms = budget_ms;
    }

    #[inline]
    pub fn ema_seconds_per_token(&self) -> f64 {
        self.ema_seconds_per_token
    }

    #[inline]
    pub fn is_calibrated(&self) -> bool {
        self.calibrated
    }

    #[inline]
    pub fn calibration_samples(&self) -> u64 {
        self.calibration_samples
    }

    #[inline]
    pub fn last_phase(&self) -> StepPhase {
        self.last_phase
    }

    #[inline]
    pub fn has_prior_step(&self) -> bool {
        self.has_prior_step
    }

    #[inline]
    pub fn watermark(&self) -> &AdmissionWatermark {
        &self.watermark
    }

    #[inline]
    pub fn watermark_mut(&mut self) -> &mut AdmissionWatermark {
        &mut self.watermark
    }

    #[inline]
    pub fn queue_sorter(&self) -> &QueueSorter {
        &self.queue_sorter
    }

    #[inline]
    pub fn queue_sorter_mut(&mut self) -> &mut QueueSorter {
        &mut self.queue_sorter
    }

    /// Feed an observed prefill step timing sample to update EMA `seconds_per_token`.
    pub fn record_prefill_step_timing(&mut self, tokens: usize, elapsed_secs: f64) {
        if tokens == 0 || !elapsed_secs.is_finite() || elapsed_secs <= 0.0 {
            return;
        }
        let sample = (elapsed_secs / (tokens as f64)).clamp(MIN_SECONDS_PER_TOKEN, MAX_SECONDS_PER_TOKEN);
        if !self.calibrated {
            self.ema_seconds_per_token = sample;
            self.calibrated = true;
            self.calibration_samples = 1;
        } else {
            self.ema_seconds_per_token =
                self.ema_alpha * sample + (1.0 - self.ema_alpha) * self.ema_seconds_per_token;
            self.calibration_samples = self.calibration_samples.saturating_add(1);
        }
    }

    /// Compute calibrated prefill token budget constrained by `prefill_stall_budget_ms`
    /// and aligned to 256-token tiles (`[256, max_num_batched_tokens]`, or
    /// `max_num_batched_tokens` when `max_num_batched_tokens < 256`).
    pub fn calibrated_prefill_budget(&self, max_num_batched_tokens: usize) -> usize {
        let max_budget = max_num_batched_tokens.max(1);
        if max_budget < PREFILL_TILE_TOKENS {
            return max_budget;
        }
        let budget_secs = (self.prefill_stall_budget_ms.max(1) as f64) * 1e-3;
        let spt = self.ema_seconds_per_token.clamp(MIN_SECONDS_PER_TOKEN, MAX_SECONDS_PER_TOKEN);
        let raw_f = (budget_secs / spt).floor();
        let raw = if raw_f.is_finite() && raw_f > 0.0 {
            raw_f.min(max_budget as f64) as usize
        } else {
            PREFILL_TILE_TOKENS
        };
        let tile_aligned = (raw / PREFILL_TILE_TOKENS) * PREFILL_TILE_TOKENS;
        let max_aligned = (max_budget / PREFILL_TILE_TOKENS) * PREFILL_TILE_TOKENS;
        tile_aligned.clamp(PREFILL_TILE_TOKENS, max_aligned.max(PREFILL_TILE_TOKENS))
    }

    /// Decide the next scheduling phase given runnable decode and prefill presence.
    pub fn select_phase(&self, has_decode: bool, has_prefill: bool) -> StepPhase {
        match (has_decode, has_prefill) {
            (false, false) => StepPhase::PureSpecDecode,
            (true, false) => StepPhase::PureSpecDecode,
            (false, true) => StepPhase::PurePrefill,
            (true, true) => {
                if !self.pure_phase_interleave {
                    StepPhase::MixedFallback
                } else if self.has_prior_step && self.last_phase == StepPhase::PureSpecDecode {
                    StepPhase::PurePrefill
                } else {
                    StepPhase::PureSpecDecode
                }
            }
        }
    }

    /// Record the phase actually executed on the completed scheduling step.
    pub fn record_phase(&mut self, phase: StepPhase) {
        self.last_phase = phase;
        self.has_prior_step = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_phase_alternates_decode_and_prefill_strictly() {
        let mut policy = PhaseSchedulerPolicy::new(true, 150);
        assert_eq!(policy.select_phase(true, false), StepPhase::PureSpecDecode);
        assert_eq!(policy.select_phase(false, true), StepPhase::PurePrefill);

        // Prior step was PurePrefill -> next mixed opportunity runs PureSpecDecode.
        policy.record_phase(StepPhase::PurePrefill);
        assert_eq!(policy.select_phase(true, true), StepPhase::PureSpecDecode);

        // Record PureSpecDecode -> next step strictly alternates to PurePrefill.
        policy.record_phase(StepPhase::PureSpecDecode);
        assert_eq!(policy.select_phase(true, true), StepPhase::PurePrefill);

        // Disabled interleave restores MixedFallback.
        policy.set_pure_phase_interleave(false);
        assert_eq!(policy.select_phase(true, true), StepPhase::MixedFallback);
    }

    #[test]
    fn calibrated_prefill_budget_tracks_ema_and_aligns_to_256_tiles() {
        let mut policy = PhaseSchedulerPolicy::new(true, 150).with_ema_alpha(0.5);
        // Cold start: 0.150 / 1e-4 = 1500 -> floor to 256 tile = 1280.
        assert_eq!(policy.calibrated_prefill_budget(5120), 1280);
        assert!(!policy.is_calibrated());

        // Invalid samples are ignored.
        policy.record_prefill_step_timing(0, 0.1);
        policy.record_prefill_step_timing(512, 0.0);
        policy.record_prefill_step_timing(512, f64::NAN);
        policy.record_prefill_step_timing(512, -1.0);
        assert!(!policy.is_calibrated());

        // Very slow step (1024 tok in 0.256s -> 2.5e-4 s/tok) -> 150ms allows 600 -> tile 512.
        policy.record_prefill_step_timing(1024, 0.256);
        assert!(policy.is_calibrated());
        assert_eq!(policy.calibration_samples(), 1);
        assert_eq!(policy.calibrated_prefill_budget(5120), 512);

        // Extremely slow step clamps at minimum 256 tokens.
        policy.record_prefill_step_timing(256, 2.0);
        assert_eq!(policy.calibrated_prefill_budget(5120), 256);

        // Fast GPU step clamps to max_aligned (5376 = 21 * 256).
        let mut fast = PhaseSchedulerPolicy::new(true, 150);
        fast.record_prefill_step_timing(4096, 0.04);
        let b = fast.calibrated_prefill_budget(5376);
        assert_eq!(b % PREFILL_TILE_TOKENS, 0);
        assert_eq!(b, 5376);

        // Tiny max_batched_tokens < 256 clamps safely without exceeding cap.
        assert_eq!(fast.calibrated_prefill_budget(128), 128);
    }

    #[test]
    fn admission_watermark_reserves_decoder_headroom_and_pending_prefills() {
        let wm = AdmissionWatermark::new(1.0);
        assert_eq!(wm.decoder_reserve_blocks(0, 1024), 0);
        assert_eq!(wm.decoder_reserve_blocks(4, 4), 0);
        assert_eq!(wm.decoder_reserve_blocks(3, 1024), 6);
        // Cap at total_blocks / 8.
        assert_eq!(wm.decoder_reserve_blocks(64, 160), 20);

        let wm_cons = AdmissionWatermark::new(1.5);
        assert_eq!(wm_cons.decoder_reserve_blocks(3, 1024), 9);

        // available=100, reserve=4, pending=80 -> headroom=16.
        assert_eq!(wm.admission_headroom_blocks(100, 1024, 2, 80), 16);
        assert!(wm.can_admit(100, 1024, 2, 80, 16));
        assert!(!wm.can_admit(100, 1024, 2, 80, 17));
        assert!(!wm.can_admit(84, 1024, 2, 80, 1));
    }

    #[test]
    fn queue_sorter_enforces_lpm_sjf_fast_lane_and_aging_srpt() {
        let sorter = QueueSorter::default();
        let mut cands = vec![
            WaitingCandidate {
                queue_index: 0,
                seq_id: 1,
                prompt_tokens: 32_768,
                l1_prefix_blocks: 0,
                l2_prefix_blocks: 0,
                remaining_tokens: 32_768,
                waited_steps: 0,
            },
            WaitingCandidate {
                queue_index: 1,
                seq_id: 2,
                prompt_tokens: 4096,
                l1_prefix_blocks: 0,
                l2_prefix_blocks: 64,
                remaining_tokens: 3072,
                waited_steps: 0,
            },
            WaitingCandidate {
                queue_index: 2,
                seq_id: 3,
                prompt_tokens: 4096,
                l1_prefix_blocks: 32,
                l2_prefix_blocks: 0,
                remaining_tokens: 3584,
                waited_steps: 0,
            },
            WaitingCandidate {
                queue_index: 3,
                seq_id: 4,
                prompt_tokens: 4096,
                l1_prefix_blocks: 64,
                l2_prefix_blocks: 0,
                remaining_tokens: 3072,
                waited_steps: 0,
            },
            WaitingCandidate {
                queue_index: 4,
                seq_id: 5,
                prompt_tokens: 200,
                l1_prefix_blocks: 0,
                l2_prefix_blocks: 0,
                remaining_tokens: 200,
                waited_steps: 0,
            },
            WaitingCandidate {
                queue_index: 5,
                seq_id: 6,
                prompt_tokens: 65_536,
                l1_prefix_blocks: 0,
                l2_prefix_blocks: 0,
                remaining_tokens: 65_536,
                waited_steps: 20, // aged-promoted (> 16)
            },
        ];

        sorter.sort_candidates(&mut cands);
        let order: Vec<u64> = cands.iter().map(|c| c.seq_id).collect();
        // 6 (aged-promoted) -> 5 (SJF fast lane <= 256) -> 4 (L1, 64 blk) -> 3 (L1, 32 blk) -> 2 (L2) -> 1 (Cold).
        assert_eq!(order, vec![6, 5, 4, 3, 2, 1]);
    }

    #[test]
    fn prefill_coalesce_config_and_policy_window() {
        let def = PrefillCoalesceConfig::parse_env_values(None, None, None, None, None);
        assert_eq!(def.wait_ms, 120);
        assert_eq!(def.min_active_decode, 4);
        assert_eq!(def.max_batch, 4);
        assert_eq!(def.max_tokens, 8192);
        assert_eq!(def.min_prompt_len, 128);
        assert!(def.is_enabled());

        let off = PrefillCoalesceConfig::parse_env_values(Some("0"), Some("4"), Some("4"), Some("8192"), Some("128"));
        assert!(!off.is_enabled());

        let mut policy = PhaseSchedulerPolicy::new(true, 150);
        // C=1 -> strictly Inactive (0 ms hold-off).
        assert_eq!(
            policy.evaluate_prefill_coalesce(1, 7, 1, 512, false, 0),
            PrefillCoalesceDecision::Inactive
        );
        assert_eq!(policy.first_waiting_fresh_prefill_ms(), None);

        // C=4, staggered arrivals coalesce until count == max_batch.
        assert_eq!(
            policy.evaluate_prefill_coalesce(4, 4, 1, 512, false, 100),
            PrefillCoalesceDecision::DeferPrefill
        );
        assert_eq!(policy.first_waiting_fresh_prefill_ms(), Some(100));
        assert_eq!(
            policy.evaluate_prefill_coalesce(4, 4, 3, 1536, false, 180),
            PrefillCoalesceDecision::DeferPrefill
        );
        assert_eq!(
            policy.evaluate_prefill_coalesce(4, 4, 4, 2048, false, 200),
            PrefillCoalesceDecision::FirePacked {
                target_batch: 4,
                budget_cap: 8192,
            }
        );
        // Timer stays armed until scheduler explicitly calls `reset_prefill_coalesce_timer()`.
        assert_eq!(policy.first_waiting_fresh_prefill_ms(), Some(100));
        policy.reset_prefill_coalesce_timer();
        assert_eq!(policy.first_waiting_fresh_prefill_ms(), None);

        // Hard deadline fires at elapsed >= 120ms.
        assert_eq!(
            policy.evaluate_prefill_coalesce(4, 4, 1, 512, false, 1000),
            PrefillCoalesceDecision::DeferPrefill
        );
        assert_eq!(
            policy.evaluate_prefill_coalesce(4, 4, 1, 512, false, 1119),
            PrefillCoalesceDecision::DeferPrefill
        );
        assert_eq!(
            policy.evaluate_prefill_coalesce(4, 4, 1, 512, false, 1120),
            PrefillCoalesceDecision::FirePacked {
                target_batch: 4,
                budget_cap: 8192,
            }
        );
        policy.reset_prefill_coalesce_timer();

        // Token cap fires immediately at t=0.
        assert_eq!(
            policy.evaluate_prefill_coalesce(4, 4, 2, 8192, false, 5000),
            PrefillCoalesceDecision::FirePacked {
                target_batch: 4,
                budget_cap: 8192,
            }
        );

        // `free_batch_slots == 2` caps target_batch to 2.
        assert_eq!(
            policy.evaluate_prefill_coalesce(4, 2, 2, 1024, false, 6000),
            PrefillCoalesceDecision::FirePacked {
                target_batch: 2,
                budget_cap: 8192,
            }
        );

        // Typed construction from EffectiveRuntimeConfig bypasses env cleanly.
        let mut tuning = RtTuningConfig::default();
        tuning.packed_prefill_wait_ms = 45;
        tuning.packed_prefill_min_decode = 2;
        tuning.packed_prefill_max_batch = 6;
        tuning.packed_prefill_max_tokens = 12_288;
        tuning.packed_prefill_min_len = 64;
        let hw = sm75_core::tuning::HardwareTopologyProfile::reference_4xt10();
        let eff = EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &tuning,
            &hw,
            sm75_core::ModelArch::Qwen4Moe35BA3B,
            sm75_core::QuantScheme::Nvfp4Mixed,
            Vec::new(),
        );
        let mut cfg = Sm75Config::default();
        cfg.effective_tuning = Some(eff.clone());
        let pol = PhaseSchedulerPolicy::from_config(&cfg);
        assert_eq!(pol.prefill_coalesce().wait_ms, 45);
        assert_eq!(pol.prefill_coalesce().min_active_decode, 2);
        assert_eq!(pol.prefill_coalesce().max_batch, 6);
        assert_eq!(pol.prefill_coalesce().max_tokens, 12_288);
        assert_eq!(pol.prefill_coalesce().min_prompt_len, 64);
    }
}
