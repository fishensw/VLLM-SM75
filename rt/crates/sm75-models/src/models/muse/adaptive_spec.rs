//! Muse-Glimmer adaptive DFlash-2 draft width controller (`MuseAdaptiveDraftController`).
//!
//! Moved cleanly out of generic `spec::dflash2` into Muse-owned `models::muse::adaptive_spec`:
//! - Fixed legal CUDA Graph draft width buckets (`DraftWidths`: `[15, 7, 4, 2, 1]` for `B <= 8`,
//!   `[7, 3, 2, 1]` for `B > 8`) eliminating arbitrary tail graphs.
//! - Per-request geometric acceptance EMA (`DraftHistory`).
//! - Per-`(batch_size, is_greedy)` timing tracker (`MuseBatchTimingState`) immune to initial
//!   2-step warmup + CUDA Graph capture spikes (`100+ ms`) and transient outliers.
//! - Automatic KV-headroom step-down & Plain-decode fallback (`MuseDecodeMode`) with periodic
//!   recovery probing while maintaining hot 5-layer DFlash-2 SWA KV history.

use crate::spec::env_dflash_adaptive;
use std::collections::{BTreeMap, HashMap};

/// Allowed legal CUDA Graph draft-width buckets (`k` proposed tokens -> `k + 1` verify rows)
/// for a batch size, matching `fastllm_muse_glimmer.cpp::AllowedDrafts`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftWidths {
    max_limit: usize,
    widths: Vec<usize>,
}

impl DraftWidths {
    /// Build legal descending unique draft widths:
    /// - `adaptive == true`: `B <= 8` -> `[15, 7, 4, 2, 1]`, `B > 8` -> `[7, 3, 2, 1]`,
    ///   each truncated to `user_max_spec_tokens` (clamped by `max_block_size - 1`) and deduped.
    /// - `adaptive == false`: fixed upper bound `[batch_cap]` (`B <= 8`: `limit`, `B > 8`: `limit.min(7)`).
    pub fn for_batch(
        batch_size: usize,
        user_max_spec_tokens: usize,
        max_block_size: usize,
        adaptive: bool,
    ) -> Self {
        let max_draft = max_block_size.saturating_sub(1).max(1);
        let user_cap = user_max_spec_tokens.clamp(1, max_draft);
        let batch_cap = if batch_size <= 8 {
            user_cap
        } else {
            user_cap.min(7)
        };
        if !adaptive {
            return Self {
                max_limit: batch_cap,
                widths: vec![batch_cap],
            };
        }
        let template: &[usize] = if batch_size <= 8 {
            &[15, 7, 4, 2, 1]
        } else {
            &[7, 3, 2, 1]
        };
        let mut widths = Vec::with_capacity(template.len());
        for &w in template {
            let clamped = w.min(batch_cap);
            if clamped >= 1 && widths.last().copied() != Some(clamped) {
                widths.push(clamped);
            }
        }
        if widths.is_empty() {
            widths.push(1);
        }
        Self {
            max_limit: widths[0],
            widths,
        }
    }

    #[inline(always)]
    pub fn widths(&self) -> &[usize] {
        &self.widths
    }

    #[inline(always)]
    pub fn max_width(&self) -> usize {
        self.max_limit
    }

    /// Return the largest legal CUDA Graph bucket `k <= cap` for which `fits_draft_k(k)` returns
    /// `true`, or `0` (plain decode) if no legal bucket fits (never creates an arbitrary tail graph).
    #[inline]
    pub fn fitting<F>(&self, cap: usize, mut fits_draft_k: F) -> usize
    where
        F: FnMut(usize) -> bool,
    {
        for &k in &self.widths {
            if k <= cap && fits_draft_k(k) {
                return k;
            }
        }
        0
    }
}

/// Per-request speculative acceptance EMA (`DraftHistory`) tracking continuation probability.
#[derive(Debug, Clone)]
pub struct DraftHistory {
    pub accept_rate_ema: f64,
    pub accepted_len_ema: f64,
    pub ema_alpha: f64,
    pub rounds: u64,
    pub total_proposed: u64,
    pub total_accepted: u64,
    pub consecutive_low_rounds: u32,
    pub plain_rounds: u64,
}

impl Default for DraftHistory {
    fn default() -> Self {
        Self {
            // Optimistic prior avoids initial detour through plain decode on high-acceptance prompts.
            accept_rate_ema: 0.75,
            accepted_len_ema: 3.0,
            ema_alpha: 0.25,
            rounds: 0,
            total_proposed: 0,
            total_accepted: 0,
            consecutive_low_rounds: 0,
            plain_rounds: 0,
        }
    }
}

impl DraftHistory {
    /// Observe one speculative verification round (`proposed` draft tokens, `accepted <= proposed`).
    pub fn observe(&mut self, proposed: usize, accepted: usize) {
        let accepted = accepted.min(proposed);
        self.rounds = self.rounds.saturating_add(1);
        self.total_proposed = self.total_proposed.saturating_add(proposed as u64);
        self.total_accepted = self.total_accepted.saturating_add(accepted as u64);
        if proposed == 0 {
            return;
        }
        // Geometric continuation MLE: `accepted` successes + 1 stopping failure (or Laplace-smoothed
        // full acceptance when all `proposed` draft tokens match target).
        let obs_p = if accepted == proposed {
            (accepted as f64) / (proposed as f64 + 0.25)
        } else {
            (accepted as f64) / ((accepted + 1) as f64)
        };
        let alpha = if self.rounds == 1 {
            self.ema_alpha.max(0.50)
        } else {
            self.ema_alpha
        };
        self.accept_rate_ema =
            ((1.0 - alpha) * self.accept_rate_ema + alpha * obs_p).clamp(0.0, 0.995);
        self.accepted_len_ema = (1.0 - alpha) * self.accepted_len_ema + alpha * (accepted as f64);
        if accepted == 0 {
            self.consecutive_low_rounds = self.consecutive_low_rounds.saturating_add(1);
        } else {
            self.consecutive_low_rounds = 0;
        }
    }

    /// Expected committed tokens (`1` bonus/anchor + geometric prefix matches) for draft width `k`.
    #[inline(always)]
    pub fn expected_committed(&self, k: usize) -> f64 {
        if k == 0 {
            return 1.0;
        }
        let p = self.accept_rate_ema.clamp(0.0, 0.995);
        let mut expected = 1.0f64;
        let mut pow_p = p;
        for _ in 0..k {
            expected += pow_p;
            pow_p *= p;
        }
        expected
    }
}

/// Execution mode chosen by [`MuseAdaptiveDraftController::select_decision`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuseDecodeMode {
    /// Run DFlash-2 draft (`draft_width` tokens) + target verify (`verify_width = draft_width + 1`).
    Speculative,
    /// Acceptance collapsed so even `k=1` is slower than plain decode; run plain 1-token target
    /// decode while continuing to capture target features & maintain draft SWA KV history.
    PlainPerformanceFallback,
    /// KV headroom or remaining context/output budget cannot fit any legal bucket; run plain decode
    /// while maintaining draft SWA KV history (never creates an arbitrary tail CUDA Graph).
    PlainKvConstrained,
}

/// Per-step decision emitted by [`MuseAdaptiveDraftController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseDraftDecision {
    pub draft_width: usize,
    pub verify_width: usize,
    pub mode: MuseDecodeMode,
    /// Always `true` for active decode batches: even in Plain fallback, target captures tap-layer
    /// residuals and updates the drafter's 5-layer SWA KV ring for instant automatic recovery.
    pub maintain_draft_context: bool,
    /// `true` when this speculative `k=1` step is a periodic recovery probe out of Plain mode.
    pub is_probe: bool,
    /// Optimal draft width prior to KV-headroom step-down / plain fallback.
    pub chosen_unconstrained: usize,
}

/// Per-`(batch_size, is_greedy)` timing state tracking steady-state latencies per draft width
/// bucket while filtering out initial warmup and CUDA Graph capture latency spikes.
#[derive(Debug, Clone)]
pub struct MuseBatchTimingState {
    pub(crate) measured_ms: BTreeMap<usize, f64>,
    pub(crate) width_obs_count: BTreeMap<usize, u32>,
    pub(crate) spec_ms_per_token: Option<f64>,
    pub(crate) plain_ms_per_token: Option<f64>,
    pub(crate) in_plain_mode: bool,
    pub(crate) plain_steps_since_probe: u32,
    pub(crate) plain_probe_interval: u32,
    pub(crate) plain_fallback_events: u64,
    pub(crate) plain_recovery_events: u64,
}

impl MuseBatchTimingState {
    pub fn new(probe_interval: u32) -> Self {
        Self {
            measured_ms: BTreeMap::new(),
            width_obs_count: BTreeMap::new(),
            spec_ms_per_token: None,
            plain_ms_per_token: None,
            in_plain_mode: false,
            plain_steps_since_probe: 0,
            plain_probe_interval: probe_interval.max(1),
            plain_fallback_events: 0,
            plain_recovery_events: 0,
        }
    }

    pub fn est_ms(&self, k: usize, batch_size: usize) -> f64 {
        if let Some(&ms) = self.measured_ms.get(&k) {
            return ms.max(1e-3);
        }
        // Dense target verify is weight-bandwidth-bound (~0.5% per verify row per batch item,
        // capped at 15%, matching `fastllm_muse_glimmer.cpp:265`), plus ~20% drafter prior.
        let slope = (0.005 * (batch_size.max(1) as f64)).min(0.15);
        let draft_overhead = 0.20;
        let base_ms = if let Some((&ref_k, &ref_ms)) = self.measured_ms.iter().next() {
            ref_ms / (1.0 + draft_overhead + slope * (ref_k as f64))
        } else if let Some(plain_cpt) = self.plain_ms_per_token {
            plain_cpt * (batch_size.max(1) as f64)
        } else {
            10.0
        };
        (base_ms * (1.0 + draft_overhead + slope * (k as f64))).max(1e-3)
    }

    /// Record per-width wall-clock latency while discarding the first 2 steps per `(batch_size, k)`
    /// CUDA Graph bucket (step 1 eager warmup + step 2 CUDA Graph capture) so `100+ ms` capture
    /// spikes never poison `measured_ms` or permanently ban wide buckets (`k=15` / `k=7`).
    /// Returns `true` once steady-state timing (`obs_count >= 3`) is active for width `k`.
    pub fn observe_width_ms(&mut self, k: usize, elapsed_ms: f64) -> bool {
        if !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return false;
        }
        let cnt = self.width_obs_count.entry(k).or_insert(0);
        *cnt = cnt.saturating_add(1);
        if *cnt <= 2 {
            return false;
        }
        let alpha = 0.30;
        if *cnt == 3 {
            self.measured_ms.insert(k, elapsed_ms);
        } else {
            self.measured_ms
                .entry(k)
                .and_modify(|v| {
                    let prev = *v;
                    let clamped = elapsed_ms.min(prev * 2.0);
                    *v = (1.0 - alpha) * prev + alpha * clamped;
                })
                .or_insert(elapsed_ms);
        }
        true
    }
}

/// Adaptive DFlash-2 draft width controller (`SM75_DFLASH_ADAPTIVE=1` default, `0` fixed max)
/// coordinating batch-optimal width selection, fixed legal CUDA Graph width buckets, KV-headroom
/// step-down, and automatic Plain-decode fallback & recovery while keeping draft KV history hot.
#[derive(Debug, Clone)]
pub struct MuseAdaptiveDraftController {
    enabled: bool,
    user_max_spec_tokens: usize,
    max_block_size: usize,
    plain_probe_interval: u32,
    plain_hysteresis: f64,
    histories: HashMap<u64, DraftHistory>,
    batch_states: HashMap<(usize, bool), MuseBatchTimingState>,
}

impl MuseAdaptiveDraftController {
    /// Construct a controller using `SM75_DFLASH_ADAPTIVE` from the environment (default `true`).
    pub fn from_env(user_max_spec_tokens: usize, max_block_size: usize) -> Self {
        Self::new(env_dflash_adaptive(), user_max_spec_tokens, max_block_size)
    }

    /// Construct a controller with explicit `enabled` toggle (`true` adaptive, `false` fixed max).
    pub fn new(enabled: bool, user_max_spec_tokens: usize, max_block_size: usize) -> Self {
        let max_blk = max_block_size.max(2);
        let max_spec = user_max_spec_tokens.clamp(1, max_blk - 1);
        Self {
            enabled,
            user_max_spec_tokens: max_spec,
            max_block_size: max_blk,
            plain_probe_interval: 8,
            plain_hysteresis: 0.02,
            histories: HashMap::new(),
            batch_states: HashMap::new(),
        }
    }

    #[inline(always)]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn with_plain_probe_interval(mut self, interval: u32) -> Self {
        self.plain_probe_interval = interval.max(1);
        self
    }

    #[inline]
    pub fn allowed_drafts(&self, batch_size: usize) -> DraftWidths {
        DraftWidths::for_batch(
            batch_size,
            self.user_max_spec_tokens,
            self.max_block_size,
            self.enabled,
        )
    }

    pub fn history(&self, seq_id: u64) -> Option<&DraftHistory> {
        self.histories.get(&seq_id)
    }

    pub fn history_mut(&mut self, seq_id: u64) -> &mut DraftHistory {
        self.histories.entry(seq_id).or_default()
    }

    pub fn remove_seq(&mut self, seq_id: u64) {
        self.histories.remove(&seq_id);
    }

    pub fn reset_seq(&mut self, seq_id: u64) {
        self.histories.insert(seq_id, DraftHistory::default());
    }

    pub fn is_in_plain_mode(&self, batch_size: usize, is_greedy: bool) -> bool {
        self.batch_states
            .get(&(batch_size, is_greedy))
            .is_some_and(|s| s.in_plain_mode)
    }

    pub fn plain_fallback_count(&self, batch_size: usize, is_greedy: bool) -> u64 {
        self.batch_states
            .get(&(batch_size, is_greedy))
            .map_or(0, |s| s.plain_fallback_events)
    }

    pub fn plain_recovery_count(&self, batch_size: usize, is_greedy: bool) -> u64 {
        self.batch_states
            .get(&(batch_size, is_greedy))
            .map_or(0, |s| s.plain_recovery_events)
    }

    /// Select the batch-optimal legal CUDA Graph draft width (`0` for Plain decode, or one of
    /// `allowed_drafts(batch).widths()`), automatically stepping down if KV headroom is insufficient
    /// and switching to Plain decode when `k=1` is slower than plain decode.
    pub fn select_decision<F>(
        &mut self,
        seq_ids: &[u64],
        is_greedy: bool,
        max_remaining_draft_cap: usize,
        mut kv_fits_verify_width: F,
    ) -> MuseDraftDecision
    where
        F: FnMut(usize) -> bool,
    {
        let batch_size = seq_ids.len();
        if batch_size == 0 {
            return MuseDraftDecision {
                draft_width: 0,
                verify_width: 1,
                mode: MuseDecodeMode::PlainKvConstrained,
                maintain_draft_context: false,
                is_probe: false,
                chosen_unconstrained: 0,
            };
        }

        let allowed = self.allowed_drafts(batch_size);
        if !self.enabled {
            let fixed_k = allowed.max_width();
            let fits = fixed_k <= max_remaining_draft_cap && kv_fits_verify_width(fixed_k + 1);
            return if fits {
                MuseDraftDecision {
                    draft_width: fixed_k,
                    verify_width: fixed_k + 1,
                    mode: MuseDecodeMode::Speculative,
                    maintain_draft_context: true,
                    is_probe: false,
                    chosen_unconstrained: fixed_k,
                }
            } else {
                MuseDraftDecision {
                    draft_width: 0,
                    verify_width: 1,
                    mode: MuseDecodeMode::PlainKvConstrained,
                    maintain_draft_context: true,
                    is_probe: false,
                    chosen_unconstrained: fixed_k,
                }
            };
        }

        for &id in seq_ids {
            self.histories.entry(id).or_default();
        }
        let probe_interval = self.plain_probe_interval;
        let state = self
            .batch_states
            .entry((batch_size, is_greedy))
            .or_insert_with(|| MuseBatchTimingState::new(probe_interval));

        // Evaluate legal buckets ascending so a wider bucket only wins when throughput improves
        // by > 0.5% (prevents wasting compute on tiny tail probabilities).
        let mut chosen_k = *allowed.widths().last().unwrap_or(&1);
        let mut best_tps = -1.0f64;
        for &k in allowed.widths().iter().rev() {
            let expected_tokens: f64 = seq_ids
                .iter()
                .map(|id| self.histories[id].expected_committed(k))
                .sum();
            let est_ms = state.est_ms(k, batch_size);
            let tps = expected_tokens / est_ms;
            if best_tps < 0.0 || tps > best_tps * 1.005 {
                best_tps = tps;
                chosen_k = k;
            }
        }

        // Fit into a legal CUDA Graph bucket <= `min(chosen_k, max_remaining_draft_cap)`.
        let cap = chosen_k.min(max_remaining_draft_cap);
        let fit_k = allowed.fitting(cap, |k| kv_fits_verify_width(k + 1));
        if fit_k == 0 {
            return MuseDraftDecision {
                draft_width: 0,
                verify_width: 1,
                mode: MuseDecodeMode::PlainKvConstrained,
                maintain_draft_context: true,
                is_probe: false,
                chosen_unconstrained: chosen_k,
            };
        }

        if chosen_k >= 2 {
            if state.in_plain_mode {
                state.in_plain_mode = false;
                state.plain_steps_since_probe = 0;
                state.plain_probe_interval = self.plain_probe_interval;
                state.plain_recovery_events = state.plain_recovery_events.saturating_add(1);
            }
            return MuseDraftDecision {
                draft_width: fit_k,
                verify_width: fit_k + 1,
                mode: MuseDecodeMode::Speculative,
                maintain_draft_context: true,
                is_probe: false,
                chosen_unconstrained: chosen_k,
            };
        }

        // Acceptance collapsed to `chosen_k == 1`: evaluate Plain fallback & periodic recovery probe.
        if state.in_plain_mode {
            if state.plain_steps_since_probe >= state.plain_probe_interval {
                state.plain_steps_since_probe = 0;
                return MuseDraftDecision {
                    draft_width: fit_k,
                    verify_width: fit_k + 1,
                    mode: MuseDecodeMode::Speculative,
                    maintain_draft_context: true,
                    is_probe: true,
                    chosen_unconstrained: chosen_k,
                };
            }
            return MuseDraftDecision {
                draft_width: 0,
                verify_width: 1,
                mode: MuseDecodeMode::PlainPerformanceFallback,
                maintain_draft_context: true,
                is_probe: false,
                chosen_unconstrained: chosen_k,
            };
        }

        if let Some(spec_cpt) = state.spec_ms_per_token {
            match state.plain_ms_per_token {
                None => {
                    // Price ordinary decode once when acceptance collapses to `k == 1`.
                    return MuseDraftDecision {
                        draft_width: 0,
                        verify_width: 1,
                        mode: MuseDecodeMode::PlainPerformanceFallback,
                        maintain_draft_context: true,
                        is_probe: false,
                        chosen_unconstrained: chosen_k,
                    };
                }
                Some(plain_cpt) if spec_cpt > plain_cpt * (1.0 + self.plain_hysteresis) => {
                    state.in_plain_mode = true;
                    state.plain_steps_since_probe = 0;
                    state.plain_fallback_events = state.plain_fallback_events.saturating_add(1);
                    return MuseDraftDecision {
                        draft_width: 0,
                        verify_width: 1,
                        mode: MuseDecodeMode::PlainPerformanceFallback,
                        maintain_draft_context: true,
                        is_probe: false,
                        chosen_unconstrained: chosen_k,
                    };
                }
                _ => {}
            }
        }

        MuseDraftDecision {
            draft_width: fit_k,
            verify_width: fit_k + 1,
            mode: MuseDecodeMode::Speculative,
            maintain_draft_context: true,
            is_probe: false,
            chosen_unconstrained: chosen_k,
        }
    }

    /// Record observed verification outcomes & wall-clock latency for a speculative step.
    pub fn observe_spec_step(
        &mut self,
        seq_ids: &[u64],
        is_greedy: bool,
        draft_width: usize,
        proposed_per_seq: &[usize],
        accepted_per_seq: &[usize],
        elapsed_ms: f64,
    ) {
        let batch_size = seq_ids.len();
        if batch_size == 0 || draft_width == 0 {
            return;
        }
        let mut total_committed = 0usize;
        let mut ema_sum = 0.0f64;
        for (idx, &seq_id) in seq_ids.iter().enumerate() {
            let prop = proposed_per_seq.get(idx).copied().unwrap_or(draft_width);
            let acc = accepted_per_seq.get(idx).copied().unwrap_or(0).min(prop);
            let hist = self.histories.entry(seq_id).or_default();
            hist.observe(prop, acc);
            total_committed += 1 + acc;
            ema_sum += hist.accept_rate_ema;
        }
        let probe_interval = self.plain_probe_interval;
        let state = self
            .batch_states
            .entry((batch_size, is_greedy))
            .or_insert_with(|| MuseBatchTimingState::new(probe_interval));
        let steady_state = state.observe_width_ms(draft_width, elapsed_ms);
        if (steady_state || state.in_plain_mode)
            && elapsed_ms.is_finite()
            && elapsed_ms > 0.0
            && total_committed > 0
        {
            let obs_cpt = elapsed_ms / (total_committed as f64);
            let alpha = if state.in_plain_mode { 0.60 } else { 0.30 };
            state.spec_ms_per_token = Some(match state.spec_ms_per_token {
                Some(prev) => (1.0 - alpha) * prev + alpha * obs_cpt,
                None => obs_cpt,
            });
            if state.in_plain_mode {
                let mean_ema = ema_sum / (batch_size as f64);
                let faster_than_plain = state
                    .plain_ms_per_token
                    .is_some_and(|plain_cpt| obs_cpt <= plain_cpt * (1.0 - self.plain_hysteresis));
                if faster_than_plain || mean_ema >= 0.35 {
                    state.in_plain_mode = false;
                    state.plain_steps_since_probe = 0;
                    state.plain_probe_interval = self.plain_probe_interval;
                    state.plain_recovery_events = state.plain_recovery_events.saturating_add(1);
                } else {
                    state.plain_probe_interval =
                        (state.plain_probe_interval.saturating_mul(2)).min(32);
                }
            }
        }
    }

    /// Record observed wall-clock latency for a Plain 1-token decode step (while draft KV history
    /// continues updating via target residual capture).
    pub fn observe_plain_step(&mut self, seq_ids: &[u64], is_greedy: bool, elapsed_ms: f64) {
        let batch_size = seq_ids.len();
        if batch_size == 0 {
            return;
        }
        for &seq_id in seq_ids {
            let hist = self.histories.entry(seq_id).or_default();
            hist.plain_rounds = hist.plain_rounds.saturating_add(1);
        }
        let probe_interval = self.plain_probe_interval;
        let state = self
            .batch_states
            .entry((batch_size, is_greedy))
            .or_insert_with(|| MuseBatchTimingState::new(probe_interval));
        if elapsed_ms.is_finite() && elapsed_ms > 0.0 {
            let obs_cpt = elapsed_ms / (batch_size as f64);
            let alpha = 0.30;
            state.plain_ms_per_token = Some(match state.plain_ms_per_token {
                Some(prev) => (1.0 - alpha) * prev + alpha * obs_cpt,
                None => obs_cpt,
            });
        }
        if state.in_plain_mode {
            state.plain_steps_since_probe = state.plain_steps_since_probe.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::parse_dflash_adaptive_env_value;

    #[test]
    fn muse_adaptive_draft_controller_buckets_plain_fallback_recovery_and_kv_stepdown() {
        // 1. Env parsing (`SM75_DFLASH_ADAPTIVE`: default true, "0"/"false"/"off" -> false).
        assert!(parse_dflash_adaptive_env_value(None));
        assert!(parse_dflash_adaptive_env_value(Some("1")));
        assert!(!parse_dflash_adaptive_env_value(Some("0")));
        assert!(!parse_dflash_adaptive_env_value(Some("false")));
        assert!(!parse_dflash_adaptive_env_value(Some("off")));

        // 2. Allowed width buckets (`B <= 8` vs `B > 8`) with user `num_speculative_tokens` truncation & dedup.
        assert_eq!(
            DraftWidths::for_batch(1, 15, 16, true).widths(),
            &[15, 7, 4, 2, 1]
        );
        assert_eq!(
            DraftWidths::for_batch(8, 15, 16, true).widths(),
            &[15, 7, 4, 2, 1]
        );
        assert_eq!(
            DraftWidths::for_batch(9, 15, 16, true).widths(),
            &[7, 3, 2, 1]
        );
        assert_eq!(
            DraftWidths::for_batch(4, 10, 16, true).widths(),
            &[10, 7, 4, 2, 1]
        );
        assert_eq!(
            DraftWidths::for_batch(4, 6, 16, true).widths(),
            &[6, 4, 2, 1]
        );
        assert_eq!(
            DraftWidths::for_batch(12, 5, 16, true).widths(),
            &[5, 3, 2, 1]
        );
        assert_eq!(DraftWidths::for_batch(4, 1, 16, true).widths(), &[1]);
        // Fixed mode (`SM75_DFLASH_ADAPTIVE=0`): locks to upper bound.
        assert_eq!(DraftWidths::for_batch(1, 15, 16, false).widths(), &[15]);
        assert_eq!(DraftWidths::for_batch(12, 15, 16, false).widths(), &[7]);

        // 3. Adaptive selection: high acceptance -> k=15; KV cap -> legal step-down (never non-bucket).
        let mut ctrl = MuseAdaptiveDraftController::new(true, 15, 16).with_plain_probe_interval(3);
        for _ in 0..6 {
            ctrl.observe_spec_step(&[1], true, 15, &[15], &[14], 15.0);
        }
        let d_hi = ctrl.select_decision(&[1], true, 15, |_| true);
        assert_eq!(d_hi.mode, MuseDecodeMode::Speculative);
        assert_eq!(d_hi.draft_width, 15);
        assert_eq!(d_hi.verify_width, 16);
        assert!(d_hi.maintain_draft_context);

        // KV only fits verify_width <= 6 -> MUST step down to legal bucket k=4 (verify_width=5), NOT k=5!
        let d_kv = ctrl.select_decision(&[1], true, 15, |vw| vw <= 6);
        assert_eq!(d_kv.mode, MuseDecodeMode::Speculative);
        assert_eq!(d_kv.draft_width, 4);
        assert_eq!(d_kv.verify_width, 5);

        // KV fits only verify_width == 1 -> clean PlainKvConstrained fallback maintaining draft context.
        let d_kv_plain = ctrl.select_decision(&[1], true, 15, |vw| vw <= 1);
        assert_eq!(d_kv_plain.mode, MuseDecodeMode::PlainKvConstrained);
        assert_eq!(d_kv_plain.draft_width, 0);
        assert_eq!(d_kv_plain.verify_width, 1);
        assert!(d_kv_plain.maintain_draft_context);

        // 4. Acceptance collapse -> downshift to k=1 -> slower than plain -> PlainPerformanceFallback
        //    -> keep maintaining draft KV -> periodic probe -> rebound -> auto-recover!
        let mut collapse_ctrl =
            MuseAdaptiveDraftController::new(true, 15, 16).with_plain_probe_interval(2);
        for _ in 0..10 {
            collapse_ctrl.observe_spec_step(&[7], true, 1, &[1], &[0], 14.0);
        }
        let d_price = collapse_ctrl.select_decision(&[7], true, 15, |_| true);
        assert_eq!(d_price.mode, MuseDecodeMode::PlainPerformanceFallback);
        assert_eq!(d_price.draft_width, 0);
        assert!(d_price.maintain_draft_context);
        collapse_ctrl.observe_plain_step(&[7], true, 10.0);

        let d_plain1 = collapse_ctrl.select_decision(&[7], true, 15, |_| true);
        assert_eq!(d_plain1.mode, MuseDecodeMode::PlainPerformanceFallback);
        assert!(collapse_ctrl.is_in_plain_mode(1, true));
        assert_eq!(collapse_ctrl.plain_fallback_count(1, true), 1);
        collapse_ctrl.observe_plain_step(&[7], true, 10.0);

        let d_plain2 = collapse_ctrl.select_decision(&[7], true, 15, |_| true);
        assert_eq!(d_plain2.mode, MuseDecodeMode::PlainPerformanceFallback);
        collapse_ctrl.observe_plain_step(&[7], true, 10.0);

        let d_probe = collapse_ctrl.select_decision(&[7], true, 15, |_| true);
        assert_eq!(d_probe.mode, MuseDecodeMode::Speculative);
        assert!(d_probe.is_probe);
        assert_eq!(d_probe.draft_width, 1);

        collapse_ctrl.observe_spec_step(&[7], true, 1, &[1], &[1], 12.0);
        assert!(!collapse_ctrl.is_in_plain_mode(1, true));
        assert_eq!(collapse_ctrl.plain_recovery_count(1, true), 1);

        for _ in 0..8 {
            collapse_ctrl.observe_spec_step(&[7], true, 4, &[4], &[4], 13.0);
        }
        let d_recovered = collapse_ctrl.select_decision(&[7], true, 15, |_| true);
        assert_eq!(d_recovered.mode, MuseDecodeMode::Speculative);
        assert!(d_recovered.draft_width >= 4);

        // 5. Fixed mode (`SM75_DFLASH_ADAPTIVE=0`) stays locked at max width regardless of low EMA.
        let mut fixed_ctrl = MuseAdaptiveDraftController::new(false, 15, 16);
        for _ in 0..5 {
            fixed_ctrl.observe_spec_step(&[9], true, 15, &[15], &[0], 20.0);
        }
        let d_fixed = fixed_ctrl.select_decision(&[9], true, 15, |_| true);
        assert_eq!(d_fixed.draft_width, 15);
        assert_eq!(d_fixed.verify_width, 16);
    }

    #[test]
    fn muse_adaptive_controller_ignores_graph_capture_spike_for_wide_buckets() {
        let mut ctrl = MuseAdaptiveDraftController::new(true, 15, 16);

        let d0 = ctrl.select_decision(&[1], true, 15, |_| true);
        assert_eq!(d0.mode, MuseDecodeMode::Speculative);
        assert_eq!(d0.draft_width, 15);

        // Non-finite / <= 0 durations are ignored and do not consume warmup slots.
        ctrl.observe_spec_step(&[1], true, 15, &[15], &[6], 0.0);
        ctrl.observe_spec_step(&[1], true, 15, &[15], &[6], -10.0);
        ctrl.observe_spec_step(&[1], true, 15, &[15], &[6], f64::NAN);
        ctrl.observe_spec_step(&[1], true, 15, &[15], &[6], f64::INFINITY);
        {
            let st = &ctrl.batch_states[&(1, true)];
            assert_eq!(st.width_obs_count.get(&15).copied().unwrap_or(0), 0);
            assert!(!st.measured_ms.contains_key(&15));
            assert!(st.spec_ms_per_token.is_none());
        }

        // Step 1 (eager warmup = 150 ms) & Step 2 (CUDA Graph capture = 150 ms) on k=15
        // MUST NOT poison `measured_ms[15]` or `spec_ms_per_token` or demote k=15!
        ctrl.observe_spec_step(&[1], true, 15, &[15], &[5], 150.0);
        assert!(!ctrl.batch_states[&(1, true)].measured_ms.contains_key(&15));
        assert!(ctrl.batch_states[&(1, true)].spec_ms_per_token.is_none());
        let d1 = ctrl.select_decision(&[1], true, 15, |_| true);
        assert_eq!(d1.draft_width, 15);

        ctrl.observe_spec_step(&[1], true, 15, &[15], &[6], 150.0);
        assert!(!ctrl.batch_states[&(1, true)].measured_ms.contains_key(&15));
        assert!(ctrl.batch_states[&(1, true)].spec_ms_per_token.is_none());
        let d2 = ctrl.select_decision(&[1], true, 15, |_| true);
        assert_eq!(d2.draft_width, 15);

        // Same immunity for k=7: two 150 ms warmup/capture spikes leave `measured_ms[7]` empty.
        ctrl.observe_spec_step(&[1], true, 7, &[7], &[5], 150.0);
        ctrl.observe_spec_step(&[1], true, 7, &[7], &[5], 150.0);
        assert!(!ctrl.batch_states[&(1, true)].measured_ms.contains_key(&7));
        assert!(ctrl.batch_states[&(1, true)].spec_ms_per_token.is_none());
        let d_after_k7_spikes = ctrl.select_decision(&[1], true, 15, |_| true);
        assert_eq!(d_after_k7_spikes.draft_width, 15);

        // Step 3 steady-state graph replay (`22 ms` on k=15, `21 ms` on k=7) establishes clean baselines.
        ctrl.observe_spec_step(&[1], true, 15, &[15], &[6], 22.0);
        ctrl.observe_spec_step(&[1], true, 7, &[7], &[5], 21.0);
        {
            let st = &ctrl.batch_states[&(1, true)];
            assert!((st.measured_ms[&15] - 22.0).abs() < 1e-9);
            assert!((st.measured_ms[&7] - 21.0).abs() < 1e-9);
            assert!(st.spec_ms_per_token.is_some());
        }
        let d3 = ctrl.select_decision(&[1], true, 15, |_| true);
        assert_eq!(d3.mode, MuseDecodeMode::Speculative);
        assert_eq!(d3.draft_width, 15);
        assert_eq!(d3.verify_width, 16);

        // Step 4 transient outlier (`150 ms` on k=15) is clamped at `2.0 * prev` (`44 ms`),
        // yielding `0.7 * 22.0 + 0.3 * 44.0 = 28.6 ms` instead of unclamped `60.4 ms`.
        ctrl.observe_spec_step(&[1], true, 15, &[15], &[6], 150.0);
        let after_outlier = ctrl.batch_states[&(1, true)].measured_ms[&15];
        assert!(
            (after_outlier - 28.6).abs() < 1e-9,
            "expected clamped EMA 28.6 ms, got {after_outlier}"
        );
        for _ in 0..3 {
            ctrl.observe_spec_step(&[1], true, 15, &[15], &[7], 22.0);
        }
        let d_steady = ctrl.select_decision(&[1], true, 15, |_| true);
        assert_eq!(d_steady.mode, MuseDecodeMode::Speculative);
        assert_eq!(d_steady.draft_width, 15);
        assert!(!ctrl.is_in_plain_mode(1, true));
    }
}
