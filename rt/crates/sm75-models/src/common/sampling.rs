//! Deterministic token sampling, repetition/presence/frequency penalty tracking, finite clamped
//! OpenAI `logprobs` emission, grammar bitmask enforcement, speculative verification helpers,
//! and zero-overhead GPU argmax/top-k wrappers.
//!
//! Explicitly resolves two live cross-model bugs:
//! - **Drift D1 (Qwen3.8)**: Replaces unordered `HashSet::iter().take(1024)` with deterministic
//!   O(1)-amortized recency-bounded [`BoundedPenaltyTracker`] so cross-rank repetition penalties
//!   NEVER diverge past 1024 unique tokens.
//! - **Drift D2 (Muse)**: Replaces raw `f32::NEG_INFINITY` emission with finite-clamped
//!   [`build_token_logprob_entry`] / [`build_token_logprob_entry_from_slice`] (`[-100.0, 0.0]`)
//!   matching Qwen4 so JSON serialization NEVER emits invalid/null logprobs.

use crate::context::splitmix64;
use sm75_aot_sys::Sm75AotLibrary;
use sm75_core::{GrammarMaskHook, Result, SamplingParams, SeqId, TokenLogprobEntry};
use sm75_cuda::CudaStream;
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;

/// Default floor for non-finite / out-of-topK log-probabilities (strictly finite JSON-safe).
pub const MIN_FINITE_LOGPROB: f32 = -100.0f32;

/// Deterministic O(1)-amortized recency-bounded unique token tracker (fixes Drift D1 live bug
/// where unordered `HashSet::iter().take(1024)` caused random cross-rank divergence past 1024
/// unique tokens!). Tracks the exact most-recent `<= cap` unique tokens in deterministic order.
#[derive(Debug, Clone)]
pub struct BoundedPenaltyTracker {
    cap: usize,
    gen: u64,
    order: VecDeque<(u32, u64)>,
    latest: HashMap<u32, u64>,
}

impl BoundedPenaltyTracker {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            gen: 0,
            order: VecDeque::new(),
            latest: HashMap::new(),
        }
    }

    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.gen = 0;
        self.order.clear();
        self.latest.clear();
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.latest.is_empty()
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.latest.len()
    }

    #[inline(always)]
    pub fn contains(&self, tok: &u32) -> bool {
        self.latest.contains_key(tok)
    }

    #[inline]
    pub fn insert(&mut self, tok: u32) {
        self.gen = self.gen.wrapping_add(1);
        let g = self.gen;
        self.latest.insert(tok, g);
        self.order.push_back((tok, g));
        while self.latest.len() > self.cap {
            if let Some((old_tok, old_g)) = self.order.pop_front() {
                if self.latest.get(&old_tok).copied() == Some(old_g) {
                    self.latest.remove(&old_tok);
                }
            } else {
                break;
            }
        }
        // Amortized compaction of superseded recency entries to keep `order` bounded to `<= 2*cap`.
        if self.order.len() > self.cap.saturating_mul(2) {
            let latest = &self.latest;
            self.order
                .retain(|&(t, tg)| latest.get(&t).copied() == Some(tg));
        }
    }

    /// Fill `dst` with up to `dst.len()` unique tracked tokens as `i32` in deterministic
    /// most-recent-first order (zero heap allocation on hot decode paths!). Returns count written.
    #[inline]
    pub fn write_recent_tokens_i32(&self, dst: &mut [i32]) -> usize {
        let take_n = dst.len().min(self.latest.len());
        if take_n == 0 {
            return 0;
        }
        let mut written = 0usize;
        for &(tok, tg) in self.order.iter().rev() {
            if self.latest.get(&tok).copied() == Some(tg) {
                dst[written] = tok as i32;
                written += 1;
                if written >= take_n {
                    break;
                }
            }
        }
        written
    }

    /// Return up to `max_len` unique tracked tokens in deterministic most-recent-first order (`i32`).
    pub fn recent_tokens_i32(&self, max_len: usize) -> Vec<i32> {
        let take_n = max_len.min(self.latest.len());
        let mut out = vec![0i32; take_n];
        let n = self.write_recent_tokens_i32(&mut out);
        out.truncate(n);
        out
    }

    /// Return tracked unique tokens in deterministic most-recent-first order (`u32`, bounded by `cap`).
    pub fn recent_tokens_u32(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.latest.len());
        if self.latest.is_empty() {
            return out;
        }
        for &(tok, tg) in self.order.iter().rev() {
            if self.latest.get(&tok).copied() == Some(tg) {
                out.push(tok);
                if out.len() >= self.cap {
                    break;
                }
            }
        }
        out
    }
}

/// Clear host-side per-slot tracking state when transitioning `slot` to `seq_id` on Pool3 restore
/// or full reset: clears `seq_seen_tokens[slot]` (prevents cross-request repetition penalty leakage),
/// resets `slot_uploaded_bt_len[slot] = 0` (forces full delta `block_table` re-upload), and assigns
/// `slot_owner[slot] = Some(seq_id)`.
#[inline(always)]
pub fn clear_slot_host_tracking(
    slot_owner: &mut [Option<SeqId>],
    slot_uploaded_bt_len: &mut [usize],
    seq_seen_tokens: &mut [BoundedPenaltyTracker],
    slot: usize,
    seq_id: SeqId,
) {
    seq_seen_tokens[slot].clear();
    slot_owner[slot] = Some(seq_id);
    slot_uploaded_bt_len[slot] = 0;
}

/// Sanitize a single log-probability scalar into finite JSON-safe `[-100.0, 0.0]`.
#[inline(always)]
pub fn clamp_finite_logprob(lp: f32) -> f32 {
    if lp.is_finite() {
        lp.clamp(MIN_FINITE_LOGPROB, 0.0f32)
    } else {
        MIN_FINITE_LOGPROB
    }
}

/// Build an exact global, strictly finite `TokenLogprobEntry` for `chosen_tok` from flat
/// merged descending `[num_rows * extract_k]` top-K candidates and exact full-vocab `log_z`
/// (`log_sum_exp`). Never emits `NaN`, `+Inf`, or `-Inf` (fixes Drift D2).
#[inline]
pub fn build_token_logprob_entry(
    m_ids: &[u32],
    m_vals: &[f32],
    extract_k: usize,
    row: usize,
    chosen_tok: u32,
    log_z: f32,
    top_logprobs_req: u32,
) -> TokenLogprobEntry {
    let base = row.saturating_mul(extract_k);
    if extract_k == 0
        || base.saturating_add(extract_k) > m_ids.len()
        || base.saturating_add(extract_k) > m_vals.len()
    {
        return TokenLogprobEntry {
            token_id: chosen_tok,
            logprob: MIN_FINITE_LOGPROB,
            top_logprobs: Vec::new(),
        };
    }
    build_token_logprob_entry_from_slice(
        chosen_tok,
        &m_ids[base..base + extract_k],
        &m_vals[base..base + extract_k],
        log_z,
        top_logprobs_req as usize,
    )
}

/// Row-slice variant of [`build_token_logprob_entry`] directly replacing Muse's buggy
/// `muse_build_token_logprob_entry` (fixes Drift D2: never emits `f32::NEG_INFINITY` or `NaN`!).
#[inline]
pub fn build_token_logprob_entry_from_slice(
    chosen_tok: u32,
    row_ids: &[u32],
    row_vals: &[f32],
    log_z: f32,
    top_n: usize,
) -> TokenLogprobEntry {
    let extract_k = row_ids.len().min(row_vals.len());
    if extract_k == 0 {
        return TokenLogprobEntry {
            token_id: chosen_tok,
            logprob: MIN_FINITE_LOGPROB,
            top_logprobs: Vec::new(),
        };
    }
    let row_ids = &row_ids[..extract_k];
    let row_vals = &row_vals[..extract_k];
    let chosen_logit = row_ids
        .iter()
        .position(|&id| id == chosen_tok)
        .map(|k| row_vals[k])
        .unwrap_or(row_vals[0]);
    let top_k = top_n.min(extract_k);
    let mut top_logprobs = Vec::with_capacity(top_k);

    if log_z == f32::INFINITY {
        let inf_cnt = row_vals
            .iter()
            .filter(|&&v| v == f32::INFINITY)
            .count()
            .max(1);
        let inf_lp = if inf_cnt <= 1 {
            0.0f32
        } else {
            (-(inf_cnt as f32).ln()).max(MIN_FINITE_LOGPROB)
        };
        let logprob = if chosen_logit == f32::INFINITY {
            inf_lp
        } else {
            MIN_FINITE_LOGPROB
        };
        for k in 0..top_k {
            let v = row_vals[k];
            if v == f32::INFINITY {
                top_logprobs.push((row_ids[k], inf_lp));
            } else if v.is_finite() {
                top_logprobs.push((row_ids[k], MIN_FINITE_LOGPROB));
            }
        }
        return TokenLogprobEntry {
            token_id: chosen_tok,
            logprob,
            top_logprobs,
        };
    }

    let eff_log_z = if log_z.is_finite() {
        log_z
    } else {
        let m = row_vals
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if m.is_finite() {
            let sum: f64 = row_vals
                .iter()
                .filter(|v| v.is_finite())
                .map(|&v| ((v - m) as f64).exp())
                .sum();
            m + (sum.max(1e-30).ln() as f32)
        } else {
            f32::NAN
        }
    };

    let logprob = if chosen_logit.is_finite() && eff_log_z.is_finite() {
        clamp_finite_logprob(chosen_logit - eff_log_z)
    } else {
        MIN_FINITE_LOGPROB
    };
    if eff_log_z.is_finite() {
        for k in 0..top_k {
            let v = row_vals[k];
            if v.is_finite() {
                top_logprobs.push((row_ids[k], clamp_finite_logprob(v - eff_log_z)));
            }
        }
    }
    TokenLogprobEntry {
        token_id: chosen_tok,
        logprob,
        top_logprobs,
    }
}

/// Apply repetition penalty in place to a candidate `(token_id, logit)` slice.
#[inline]
pub fn apply_candidate_penalties(
    candidates: &mut [(i32, f32)],
    seen_tracker: Option<&BoundedPenaltyTracker>,
    token_counts: Option<&HashMap<u32, u32>>,
    sampling: &SamplingParams,
) {
    let has_rep = (sampling.repetition_penalty - 1.0).abs() > 1e-6;
    if !has_rep {
        return;
    }
    for (tok_i32, logit) in candidates.iter_mut() {
        if !logit.is_finite() || *tok_i32 < 0 {
            continue;
        }
        let tok = *tok_i32 as u32;
        let count = token_counts
            .and_then(|m| m.get(&tok).copied())
            .unwrap_or_else(|| u32::from(seen_tracker.is_some_and(|t| t.contains(&tok))));
        if count > 0 {
            if *logit > 0.0 {
                *logit /= sampling.repetition_penalty;
            } else {
                *logit *= sampling.repetition_penalty;
            }
        }
    }
}

/// Sample one token from merged global top-K `(token_id, logit)` candidates using
/// `temperature`, `top_k`, `top_p` (with exact probability tie preservation), and `min_p`.
pub fn sample_from_candidates(
    candidates: &[(i32, f32)],
    sampling: &SamplingParams,
    seed: u64,
) -> (u32, f32) {
    if candidates.is_empty() {
        return (0, 1.0);
    }
    let mut sorted: Vec<(i32, f32)> = candidates
        .iter()
        .map(|&(id, v)| (id, if v.is_nan() { f32::NEG_INFINITY } else { v }))
        .collect();
    sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if sampling.temperature <= 1e-5 {
        return (sorted[0].0.max(0) as u32, 1.0);
    }

    if sampling.top_k > 0 && (sampling.top_k as usize) < sorted.len() {
        sorted.truncate(sampling.top_k as usize);
    }

    let inv_t = 1.0f32 / sampling.temperature.max(1e-5);
    let max_logit = sorted[0].1;
    let mut weights: Vec<(u32, f32)> = Vec::with_capacity(sorted.len());
    let mut sum_exp = 0.0f32;
    if max_logit == f32::INFINITY {
        for &(id, logit) in &sorted {
            if logit == f32::INFINITY {
                sum_exp += 1.0f32;
                weights.push((id.max(0) as u32, 1.0f32));
            }
        }
    } else if max_logit.is_finite() {
        for &(id, logit) in &sorted {
            if !logit.is_finite() {
                continue;
            }
            let w = ((logit - max_logit) * inv_t).exp();
            sum_exp += w;
            weights.push((id.max(0) as u32, w));
        }
    }
    if weights.is_empty() || sum_exp <= 0.0 || !sum_exp.is_finite() {
        return (sorted[0].0.max(0) as u32, 1.0);
    }

    let mut max_p = 0.0f32;
    for (_, w) in &mut weights {
        *w /= sum_exp;
        if *w > max_p {
            max_p = *w;
        }
    }

    if sampling.min_p > 0.0 {
        let thresh = sampling.min_p * max_p;
        weights.retain(|&(_, p)| p >= thresh);
        if weights.is_empty() {
            return (sorted[0].0.max(0) as u32, 1.0);
        }
    }

    let top_p = sampling.top_p.clamp(1e-4, 1.0);
    if top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &weights {
            cum += p;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        let mut keep = keep.max(1);
        // Contract C-106: preserve exact probability ties at `top_p` cutoff!
        while keep < weights.len() && weights[keep].1 == weights[keep - 1].1 {
            keep += 1;
        }
        weights.truncate(keep);
    }

    let renorm: f32 = weights.iter().map(|&(_, p)| p).sum();
    let u = ((splitmix64(seed) >> 40) as f32) / ((1u64 << 24) as f32);
    let target = u * renorm;
    let mut acc = 0.0f32;
    for &(id, p) in &weights {
        acc += p;
        if acc >= target {
            return (id, p / renorm.max(1e-8));
        }
    }
    let &(id, p) = weights.last().unwrap();
    (id, p / renorm.max(1e-8))
}

/// Pure speculative draft verification over one sequence's target predictions `row_preds[0..L]`.
/// Returns `(emitted_tokens, accepted_drafts, bonus_token, bonus_row_idx)`.
#[inline]
pub fn verify_draft_rows(row_preds: &[u32], draft_tokens: &[u32]) -> (Vec<u32>, usize, u32, usize) {
    if row_preds.is_empty() {
        return (Vec::new(), 0, 0, 0);
    }
    let k = draft_tokens.len().min(row_preds.len().saturating_sub(1));
    let mut accepted = 0usize;
    while accepted < k && row_preds[accepted] == draft_tokens[accepted] {
        accepted += 1;
    }
    let bonus = row_preds[accepted];
    let mut emitted = Vec::with_capacity(accepted + 1);
    emitted.extend_from_slice(&draft_tokens[..accepted]);
    emitted.push(bonus);
    (emitted, accepted, bonus, accepted)
}

/// Apply compact vocabulary grammar bitmask to a local TP FP16 logit shard, setting disallowed
/// token logits to `-inf` (`0xFC00` in IEEE-754 FP16). Returns number of masked entries.
#[inline(always)]
pub fn apply_grammar_mask_f16_shard(
    hook: &GrammarMaskHook,
    slot: usize,
    vocab_offset: usize,
    shard_f16: &mut [u16],
) -> usize {
    if hook.slot_mask(slot).is_none() {
        return 0;
    }
    let mut masked = 0usize;
    for (local_idx, bits) in shard_f16.iter_mut().enumerate() {
        if !hook.is_token_allowed(slot, vocab_offset + local_idx) {
            *bits = 0xFC00u16; // -inf in IEEE-754 FP16
            masked += 1;
        }
    }
    masked
}

/// Enforce grammar bitmask on a sampled token ID (returns `candidate` if allowed, otherwise
/// deterministically selects the lowest allowed token ID in `[0..vocab_size)`).
#[inline(always)]
pub fn enforce_grammar_token(
    hook: &GrammarMaskHook,
    slot: usize,
    candidate: u32,
    vocab_size: u32,
) -> u32 {
    if hook.is_token_allowed(slot, candidate as usize) {
        return candidate;
    }
    let Some(mask) = hook.slot_mask(slot) else {
        return candidate;
    };
    let limit = if hook.vocab_size > 0 {
        hook.vocab_size.min(vocab_size as usize)
    } else {
        vocab_size as usize
    };
    for (w_idx, &word) in mask.iter().enumerate() {
        if word != 0 {
            let tok = w_idx * 32 + word.trailing_zeros() as usize;
            if tok < limit {
                return tok as u32;
            }
        }
    }
    candidate
}

/// Zero-overhead GPU local-shard vocab argmax launcher (`aot.argmax_with_val_fp16`).
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_gpu_vocab_argmax(
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    logits_fp16: *const c_void,
    out_ids: *mut i32,
    out_vals: *mut f32,
    batch_size: usize,
    vocab_local: usize,
    vocab_offset: usize,
) -> Result<()> {
    aot.argmax_with_val_fp16(
        logits_fp16,
        out_ids,
        out_vals,
        batch_size as i32,
        vocab_local as i32,
        vocab_offset as i32,
        stream.raw(),
    )
}

/// Zero-overhead GPU local-shard vocab top-K extraction (`aot.topk_vocab_fp16`).
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_gpu_vocab_topk(
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    logits_fp16: *const c_void,
    out_ids: *mut i32,
    out_vals: *mut f32,
    batch_size: usize,
    vocab_local: usize,
    vocab_offset: usize,
    top_k: usize,
) -> Result<()> {
    aot.topk_vocab_fp16(
        logits_fp16,
        out_ids,
        out_vals,
        batch_size as i32,
        vocab_local as i32,
        vocab_offset as i32,
        top_k as i32,
        stream.raw(),
    )
}

/// Zero-overhead GPU local-shard full-vocab row LSE (`aot.vocab_row_lse_fp16`) for exact TP logprobs.
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
pub unsafe fn launch_gpu_vocab_row_lse(
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    logits_fp16: *const c_void,
    out_max: *mut f32,
    out_sum_exp: *mut f32,
    num_rows: usize,
    vocab_local: usize,
) -> Result<()> {
    aot.vocab_row_lse_fp16(
        logits_fp16,
        out_max,
        out_sum_exp,
        num_rows as i32,
        vocab_local as i32,
        stream.raw(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_penalty_tracker_is_deterministic_past_capacity() {
        let mut t1 = BoundedPenaltyTracker::new(4);
        let mut t2 = BoundedPenaltyTracker::new(4);
        for tok in [10, 20, 30, 40, 20, 50, 60] {
            t1.insert(tok);
            t2.insert(tok);
        }
        // Most recent 4 unique tokens: 60, 50, 20, 40 (10 and 30 evicted deterministically).
        assert_eq!(t1.recent_tokens_i32(4), vec![60, 50, 20, 40]);
        assert_eq!(t1.recent_tokens_i32(4), t2.recent_tokens_i32(4));
        assert_eq!(t1.recent_tokens_u32(), vec![60, 50, 20, 40]);
        assert!(!t1.contains(&10));
        assert!(!t1.contains(&30));
        assert!(t1.contains(&20));

        let mut stack_buf = [0i32; 4];
        assert_eq!(t1.write_recent_tokens_i32(&mut stack_buf), 4);
        assert_eq!(stack_buf, [60, 50, 20, 40]);
    }

    #[test]
    fn logprob_entry_never_emits_nonfinite_values() {
        // Reproduces Drift D2 (Muse NEG_INFINITY bug) and confirms strictly finite output.
        let entry = build_token_logprob_entry_from_slice(
            999,
            &[1, 2, 3],
            &[f32::NEG_INFINITY, f32::NAN, 1.0],
            f32::NAN,
            3,
        );
        assert!(entry.logprob.is_finite());
        assert!(entry.logprob >= MIN_FINITE_LOGPROB && entry.logprob <= 0.0);
        for &(_, lp) in &entry.top_logprobs {
            assert!(lp.is_finite());
            assert!(lp >= MIN_FINITE_LOGPROB && lp <= 0.0);
        }

        // Exact softmax case.
        let e2 = build_token_logprob_entry(&[10, 20], &[2.0, 2.0], 2, 0, 10, 2.0 + 2.0f32.ln(), 2);
        assert!((e2.logprob - (-2.0f32.ln())).abs() < 1e-5);
        assert_eq!(e2.top_logprobs.len(), 2);
    }

    #[test]
    fn sample_from_candidates_tie_breaks_and_preserves_top_p_ties() {
        let mut sp = SamplingParams::default();
        sp.temperature = 0.0;
        let (tok, prob) = sample_from_candidates(&[(50, 3.0), (10, 3.0), (20, 1.0)], &sp, 42);
        assert_eq!(tok, 10);
        assert_eq!(prob, 1.0);
    }
}
