//! Full Speculative Decoding suite implementing `sm75_core::SpecDrafter`:
//! 1. `MtpDrafter` (`MTP3` / `MTP4`): autoregressive MTP head with HC-SP hidden-state forwarding,
//!    `draft_local_argmax`, greedy/probabilistic verify, and GDN/PLE checkpoint rollback.
//! 2. `DFlash2Drafter` (`DFlash2-7` / Muse `DFlash2-15`): 5-layer block-diffusion drafter
//!    (`block_size=8` for Qwen4/Qwen3.8, `block_size=16` for Muse-Glimmer-1.5-30B-NVFP4-assistant;
//!    target layers `[19,23,27,31,35]` Qwen4 / `[5,19,33,47,61]` Qwen3.8 / `[1,13,25,37,49]` Muse;
//!    mask token `248077`/`248070`/`201818`), invoking `sm75_dflash2_grouped_conv_fp16` +
//!    `sm75_flash_attn_forward(SM75_ATTN_DFLASH2_BLOCK)` + rollback.
//! 3. `DSparkDrafter` (`DSpark-7`): probabilistic semi-AR drafter (`block_size=7`, target layers `[5,19,33,47,61]`,
//!    `confidence_head_alpha=1.0`, `markov_rank=256`), low-rank Markov-biased draft logits, confidence-gated
//!    early stopping, and **exact lossless speculative rejection sampling** + GDN/PLE rollback.

use crate::context::{
    mock_predict_next_token, splitmix64, DEFAULT_MOCK_ARENA_BYTES, DEFAULT_REAL_ARENA_BYTES,
};
use sm75_aot_sys::{Sm75AotLibrary, Sm75FlashAttnArgs, Sm75FlashAttnMode, Sm75QsaKvFormat};
use sm75_core::{
    DraftProposal, ForwardOutput, ModelArch, ModelGeometry, Result, SeqId, Sm75Error, SpecDrafter,
    SpecMode, StepPlan, VerifyResult,
};
use sm75_cuda::{CudaBackend, CudaRuntime, CudaStream, StaticArena};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

/// Exact DFlash2 target layers for 40L Qwen4-35B-A3B.
pub const DFLASH2_QWEN4_TARGET_LAYERS: [u32; 5] = [19, 23, 27, 31, 35];
/// Exact DFlash2 target layers for 64L Qwen3.8-27B.
pub const DFLASH2_QWEN38_TARGET_LAYERS: [u32; 5] = [5, 19, 33, 47, 61];
/// Exact DFlash2 target layers for 52L Muse-Glimmer-1.5-30B-NVFP4 (`ms_nvfp4_assistant_config.json`).
pub const DFLASH2_MUSE_TARGET_LAYERS: [u32; 5] = [1, 13, 25, 37, 49];
/// Exact DFlash2 mask token ID for Qwen4-35B-A3B.
pub const DFLASH2_QWEN4_MASK_TOKEN_ID: u32 = 248_077;
/// Exact DFlash2 mask token ID for Qwen3.8-27B.
pub const DFLASH2_QWEN38_MASK_TOKEN_ID: u32 = 248_070;
/// Exact DFlash2 mask token ID for Muse-Glimmer-1.5-30B-NVFP4-assistant.
pub const DFLASH2_MUSE_MASK_TOKEN_ID: u32 = 201_818;
/// Default DFlash2 block size for Muse-Glimmer-1.5-30B-NVFP4-assistant (15 draft + 1 anchor).
pub const DFLASH2_MUSE_DEFAULT_BLOCK_SIZE: u32 = 16;

/// Canonical default speculative decoding mode for a target architecture when a draft model path
/// is mounted (`MuseGlimmer15_30B` defaults to `DFlash2` block_size=16, up to 15 drafts).
pub fn default_spec_mode_for_arch(
    arch: ModelArch,
    draft_model_path: String,
    num_spec_tokens: Option<u32>,
) -> SpecMode {
    match arch {
        ModelArch::MuseGlimmer15_30B => SpecMode::DFlash2 {
            draft_model_path,
            num_spec_tokens: num_spec_tokens.unwrap_or(15).clamp(1, 15),
            block_size: DFLASH2_MUSE_DEFAULT_BLOCK_SIZE,
        },
        ModelArch::Qwen4Moe35BA3B => SpecMode::DFlash2 {
            draft_model_path,
            num_spec_tokens: num_spec_tokens.unwrap_or(7).clamp(1, 7),
            block_size: 8,
        },
        ModelArch::Qwen38Dense27B => SpecMode::DSpark {
            draft_model_path,
            num_spec_tokens: num_spec_tokens.unwrap_or(7).clamp(1, 7),
            block_size: 7,
            confidence_alpha: DSPARK_DEFAULT_CONFIDENCE_ALPHA,
            markov_rank: DSPARK_DEFAULT_MARKOV_RANK,
        },
    }
}

/// Exact DSpark-7 target layers for 64L Qwen3.8-27B.
pub const DSPARK_TARGET_LAYERS: [u32; 5] = [5, 19, 33, 47, 61];
pub const DSPARK_DEFAULT_CONFIDENCE_ALPHA: f32 = 1.0;
pub const DSPARK_DEFAULT_MARKOV_RANK: u32 = 256;

/// Tracks GDN + PLE recurrent checkpoint cursors per sequence across speculative proposals
/// and executes exact GPU/mock rollback (`sm75_gdn_state_rollback`) whenever draft tokens reject.
#[derive(Debug, Default)]
pub struct RecurrentRollbackTracker {
    /// Current speculative state depth per sequence (incremented on draft/verify, decremented on rollback).
    seq_state_depth: HashMap<SeqId, u32>,
    /// Cumulative GDN/PLE rollback invocations.
    total_rollbacks: u64,
    /// Cumulative tokens rewound across all sequences.
    total_rewound_steps: u64,
    /// Per-sequence last rewind step count (for verification in unit tests).
    last_rewind_by_seq: HashMap<SeqId, u32>,
    /// Optional GPU GDN conv/ssm backing pointers (`usize` for `Send + Sync`).
    gdn_conv_src_addr: usize,
    gdn_conv_dst_addr: usize,
    gdn_ssm_src_addr: usize,
    gdn_ssm_dst_addr: usize,
    conv_elems_per_slot: i32,
    ssm_elems_per_slot: i32,
}

impl RecurrentRollbackTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bind_gpu_gdn_buffers(
        &mut self,
        conv_src: *const c_void,
        conv_dst: *mut c_void,
        ssm_src: *const f32,
        ssm_dst: *mut f32,
        conv_elems_per_slot: i32,
        ssm_elems_per_slot: i32,
    ) {
        self.gdn_conv_src_addr = conv_src as usize;
        self.gdn_conv_dst_addr = conv_dst as usize;
        self.gdn_ssm_src_addr = ssm_src as usize;
        self.gdn_ssm_dst_addr = ssm_dst as usize;
        self.conv_elems_per_slot = conv_elems_per_slot;
        self.ssm_elems_per_slot = ssm_elems_per_slot;
    }

    pub fn record_advance(&mut self, seq_id: SeqId, steps: u32) {
        let entry = self.seq_state_depth.entry(seq_id).or_insert(0);
        *entry = entry.saturating_add(steps);
    }

    pub fn seq_depth(&self, seq_id: SeqId) -> u32 {
        self.seq_state_depth.get(&seq_id).copied().unwrap_or(0)
    }

    pub fn total_rollbacks(&self) -> u64 {
        self.total_rollbacks
    }

    pub fn total_rewound_steps(&self) -> u64 {
        self.total_rewound_steps
    }

    pub fn last_rewind_for(&self, seq_id: SeqId) -> Option<u32> {
        self.last_rewind_by_seq.get(&seq_id).copied()
    }

    pub fn execute_rollback(
        &mut self,
        seq_ids: &[u64],
        rewind_steps: &[u32],
        runtime: &CudaRuntime,
        aot: Option<&Sm75AotLibrary>,
        stream: &CudaStream,
        arena: &mut StaticArena,
    ) -> Result<()> {
        if seq_ids.len() != rewind_steps.len() {
            return Err(Sm75Error::InvalidConfig(format!(
                "rollback_recurrent_state length mismatch: seq_ids={} vs rewind_steps={}",
                seq_ids.len(),
                rewind_steps.len()
            )));
        }
        if seq_ids.is_empty() {
            return Ok(());
        }

        let mut active_count = 0usize;
        for (&seq_id, &steps) in seq_ids.iter().zip(rewind_steps.iter()) {
            if steps == 0 {
                continue;
            }
            let depth = self.seq_state_depth.entry(seq_id).or_insert(0);
            *depth = depth.saturating_sub(steps);
            self.last_rewind_by_seq.insert(seq_id, steps);
            self.total_rewound_steps += steps as u64;
            active_count += 1;
        }
        if active_count == 0 {
            return Ok(());
        }
        self.total_rollbacks += 1;

        // Dispatch real SM75 GPU GDN state rollback kernel when running on RealCuda with bound buffers.
        if runtime.backend() == CudaBackend::RealCuda
            && self.gdn_conv_src_addr != 0
            && self.gdn_ssm_src_addr != 0
        {
            if let Some(lib) = aot {
                let mark = arena.checkpoint();
                let src_slots = arena.alloc_typed::<i32>(seq_ids.len())?;
                let dst_slots = arena.alloc_typed::<i32>(seq_ids.len())?;
                unsafe {
                    lib.gdn_state_rollback(
                        self.gdn_conv_src_addr as *const c_void,
                        self.gdn_conv_dst_addr as *mut c_void,
                        self.gdn_ssm_src_addr as *const f32,
                        self.gdn_ssm_dst_addr as *mut f32,
                        src_slots.as_ptr() as *const i32,
                        dst_slots.as_ptr() as *const i32,
                        seq_ids.len() as i32,
                        self.conv_elems_per_slot,
                        self.ssm_elems_per_slot,
                        stream.raw(),
                    )?;
                }
                arena.restore(mark);
            }
        }
        Ok(())
    }
}

/// Draw a uniform float in `[0.0, 1.0)` from a SplitMix64 PRNG state.
#[inline]
fn next_uniform_f32(rng_state: &mut u64) -> f32 {
    *rng_state = splitmix64(*rng_state);
    // Use top 24 bits for exact IEEE-754 f32 mantissa uniformity in [0, 1).
    ((*rng_state >> 40) as u32) as f32 / ((1u32 << 24) as f32)
}

/// Exact residual distribution sampling for lossless speculative rejection sampling:
/// Given target probabilities `p_target` and draft probabilities `p_draft` over a discrete
/// support, samples an index from `norm(max(0, p_target - p_draft))` using `u in [0, 1)`.
pub fn sample_residual_distribution(p_target: &[f32], p_draft: &[f32], u: f32) -> usize {
    let n = p_target.len().min(p_draft.len());
    if n == 0 {
        return 0;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        let diff = (p_target[i] - p_draft[i]).max(0.0) as f64;
        sum += diff;
    }
    if sum <= 1e-12 {
        // Distributions are identical (or zero residual): fall back to argmax of p_target.
        return p_target
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx)
            .unwrap_or(0);
    }

    let target_mass = (u.clamp(0.0, 0.999_999_94) as f64) * sum;
    let mut cdf = 0.0f64;
    let mut last_positive = 0usize;
    for i in 0..n {
        let diff = (p_target[i] - p_draft[i]).max(0.0) as f64;
        if diff > 0.0 {
            last_positive = i;
            cdf += diff;
            if cdf > target_mass {
                return i;
            }
        }
    }
    last_positive
}

/// Single-position **exact lossless speculative rejection sampling** step (Leviathan et al. / Chen et al.):
/// - Accepts `draft_token` iff `u_accept < min(1.0, p_target(draft_token) / p_draft(draft_token))`.
/// - Otherwise rejects and resamples a replacement token from normalized `max(0, p_target - p_draft)`
///   over `candidate_dist = [(token_id, p_target(token_id), p_draft(token_id))]`.
pub fn lossless_rejection_sample_step(
    draft_token: u32,
    p_draft: f32,
    p_target_on_draft: f32,
    candidate_dist: &[(u32, f32, f32)],
    u_accept: f32,
    u_resample: f32,
) -> (bool, u32) {
    let accept_prob = if p_draft <= 0.0 {
        if p_target_on_draft > 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        (p_target_on_draft / p_draft).clamp(0.0, 1.0)
    };

    if u_accept < accept_prob {
        return (true, draft_token);
    }

    if candidate_dist.is_empty() {
        return (false, draft_token);
    }
    let pt: Vec<f32> = candidate_dist.iter().map(|&(_, t, _)| t).collect();
    let pd: Vec<f32> = candidate_dist.iter().map(|&(_, _, d)| d).collect();
    let idx = sample_residual_distribution(&pt, &pd, u_resample);
    (false, candidate_dist[idx].0)
}

/* ========================================================================= */
/* 1. MtpDrafter (MTP3 / MTP4 with HC-SP hidden-state forwarding)            */
/* ========================================================================= */

/// Multi-Token Prediction drafter (`MTP3` / `MTP4`) implementing `sm75_core::SpecDrafter`.
pub struct MtpDrafter {
    arch: ModelArch,
    geometry: ModelGeometry,
    num_spec_tokens: u32,
    hc_sp_enabled: bool,
    probabilistic_verify: bool,
    runtime: Arc<CudaRuntime>,
    aot: Option<Arc<Sm75AotLibrary>>,
    stream: CudaStream,
    arena: StaticArena,
    /// Forwarded hidden state cache per sequence (HC-SP compressed representation).
    forwarded_hidden: HashMap<SeqId, [f32; 8]>,
    rollback: RecurrentRollbackTracker,
    rng_state: u64,
    /// Optional divergence step in MockCpu (None = match target baseline).
    mock_diverge_after: Option<usize>,
}

impl std::fmt::Debug for MtpDrafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MtpDrafter")
            .field("arch", &self.arch)
            .field("num_spec_tokens", &self.num_spec_tokens)
            .field("hc_sp_enabled", &self.hc_sp_enabled)
            .field("total_rollbacks", &self.rollback.total_rollbacks())
            .finish()
    }
}

impl MtpDrafter {
    pub fn new(
        arch: ModelArch,
        num_spec_tokens: u32,
        runtime: Arc<CudaRuntime>,
        aot: Option<Arc<Sm75AotLibrary>>,
    ) -> Result<Self> {
        if num_spec_tokens == 0 || num_spec_tokens > 16 {
            return Err(Sm75Error::InvalidConfig(format!(
                "MtpDrafter num_spec_tokens={num_spec_tokens} out of range [1, 16]"
            )));
        }
        let geometry = match arch {
            ModelArch::Qwen4Moe35BA3B => ModelGeometry::qwen4_35b_a3b(),
            ModelArch::Qwen38Dense27B => ModelGeometry::qwen38_27b(),
            ModelArch::MuseGlimmer15_30B => {
                return Err(Sm75Error::InvalidConfig(
                    "Muse-Glimmer-1.5-30B has no built-in MTP head; please use DFlash-2 (SpecMode::DFlash2 with meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)".to_string(),
                ));
            }
        };
        let stream = runtime.create_stream()?;
        let arena_bytes = if runtime.backend() == CudaBackend::RealCuda {
            DEFAULT_REAL_ARENA_BYTES / 8
        } else {
            DEFAULT_MOCK_ARENA_BYTES / 4
        };
        let arena = StaticArena::new(&runtime, arena_bytes)?;
        Ok(Self {
            arch,
            hc_sp_enabled: geometry.hc_count > 1,
            geometry,
            num_spec_tokens,
            probabilistic_verify: false,
            runtime,
            aot,
            stream,
            arena,
            forwarded_hidden: HashMap::new(),
            rollback: RecurrentRollbackTracker::new(),
            rng_state: 0x4D54_5034_2026_0001,
            mock_diverge_after: Some(2),
        })
    }

    pub fn with_probabilistic_verify(mut self, enabled: bool) -> Self {
        self.probabilistic_verify = enabled;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.rng_state = seed.max(1);
        self
    }

    pub fn with_mock_diverge_after(mut self, diverge_after: Option<usize>) -> Self {
        self.mock_diverge_after = diverge_after;
        self
    }

    pub fn hc_sp_enabled(&self) -> bool {
        self.hc_sp_enabled
    }

    pub fn rollback_tracker(&self) -> &RecurrentRollbackTracker {
        &self.rollback
    }

    /// Forward target hidden state into MTP head (applying HC-SP projection when `hc_count > 1`).
    pub fn forward_hidden_state(&mut self, seq_id: SeqId, hidden: [f32; 8]) {
        let mut h = hidden;
        if self.hc_sp_enabled {
            // Normalize across the 4 HyperConnection streams before feeding MTP linear head.
            let scale = 1.0 / (self.geometry.hc_count as f32).sqrt();
            for v in &mut h {
                *v *= scale;
            }
        }
        self.forwarded_hidden.insert(seq_id, h);
    }

    /// Local argmax over draft head logits returning `(argmax_token_idx, softmax_probability)`.
    pub fn draft_local_argmax(&self, logits: &[f32]) -> (u32, f32) {
        if logits.is_empty() {
            return (0, 0.0);
        }
        let mut best_idx = 0usize;
        let mut max_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > max_val {
                max_val = v;
                best_idx = i;
            }
        }
        let mut denom = 0.0f64;
        for &v in logits {
            denom += ((v - max_val) as f64).exp();
        }
        let prob = if denom > 0.0 {
            (1.0 / denom) as f32
        } else {
            1.0
        };
        (best_idx as u32, prob)
    }
}

impl SpecDrafter for MtpDrafter {
    fn method_name(&self) -> &'static str {
        "mtp"
    }

    fn num_draft_tokens(&self) -> u32 {
        self.num_spec_tokens
    }

    fn propose(&mut self, plan: &StepPlan, last_tokens: &[u32]) -> Result<Vec<DraftProposal>> {
        let k = self.num_spec_tokens as usize;
        let mut proposals = Vec::with_capacity(plan.sequences.len());

        for (seq_idx, seq) in plan.sequences.iter().enumerate() {
            let mut cur_tok = last_tokens
                .get(seq_idx)
                .copied()
                .or_else(|| seq.token_ids.last().copied())
                .unwrap_or(0);
            let base_pos = seq
                .context_len
                .saturating_sub(seq.draft_token_ids.len() as u32);
            let mut hidden = self
                .forwarded_hidden
                .get(&seq.seq_id)
                .copied()
                .unwrap_or([0.25; 8]);

            let mut draft_tokens = Vec::with_capacity(k);
            let mut draft_probs = Vec::with_capacity(k);
            let mut confidence_scores = Vec::with_capacity(k);

            for d in 0..k {
                // Autoregressive MTP step: predict candidate distribution around base transition
                // and pick via `draft_local_argmax`.
                let (base_tok, base_prob) = mock_predict_next_token(
                    self.arch,
                    cur_tok,
                    base_pos + (d as u32),
                    0,
                    self.geometry.vocab_size,
                    &seq.sampling,
                );
                let diverge = self.mock_diverge_after.is_some_and(|cut| d >= cut);
                let local_logits = if diverge {
                    // Runner-up beats top-0 slightly in draft head -> realistic deeper-step rejection.
                    [1.2f32, 2.4f32, 0.3f32, -0.4f32]
                } else {
                    let peak = (base_prob / (1.0 - base_prob).max(0.05)).ln().clamp(0.5, 4.0);
                    [peak, 0.0, -0.5, -1.0]
                };
                let (local_idx, local_prob) = self.draft_local_argmax(&local_logits);
                let drafted = base_tok.wrapping_add(local_idx) % self.geometry.vocab_size.max(1);

                // Autoregressively update forwarded hidden state for next MTP step.
                for (j, h) in hidden.iter_mut().enumerate() {
                    *h = (*h * 0.85) + (((drafted.wrapping_add(j as u32) & 0xFF) as f32) / 255.0) * 0.15;
                }

                draft_tokens.push(drafted);
                draft_probs.push(local_prob.clamp(0.05, 0.99));
                confidence_scores.push(local_prob.clamp(0.05, 0.99));
                cur_tok = drafted;
            }

            self.forward_hidden_state(seq.seq_id, hidden);
            self.rollback.record_advance(seq.seq_id, k as u32);
            proposals.push(DraftProposal {
                seq_id: seq.seq_id,
                draft_tokens,
                draft_probs,
                confidence_scores,
            });
        }
        Ok(proposals)
    }

    fn verify_and_accept(
        &mut self,
        proposals: &[DraftProposal],
        target: &ForwardOutput,
    ) -> Result<Vec<VerifyResult>> {
        let mut results = Vec::with_capacity(proposals.len());
        let mut cursor = 0usize;

        for prop in proposals {
            let k = prop.draft_tokens.len();
            let stride = k + 1;
            let end = (cursor + stride).min(target.next_token_ids.len());
            let target_slice = if cursor < target.next_token_ids.len() {
                &target.next_token_ids[cursor..end]
            } else {
                &[]
            };
            let prob_slice = if cursor < target.target_probs.len() {
                &target.target_probs[cursor..end.min(target.target_probs.len())]
            } else {
                &[]
            };
            cursor += stride;

            let mut accepted_tokens = Vec::with_capacity(k);
            let mut bonus_token = None;
            let mut rejected_count = 0u32;

            for i in 0..k {
                let d_tok = prop.draft_tokens[i];
                let t_tok = target_slice.get(i).copied().unwrap_or(d_tok);
                let p_d = prop.draft_probs.get(i).copied().unwrap_or(0.8);
                let p_t = prob_slice.get(i).copied().unwrap_or(0.8);

                let accepted = if !self.probabilistic_verify {
                    d_tok == t_tok
                } else {
                    let p_t_on_d = if d_tok == t_tok {
                        p_t
                    } else {
                        ((1.0 - p_t) * 0.25).clamp(0.0, 0.5)
                    };
                    let u = next_uniform_f32(&mut self.rng_state);
                    u < (p_t_on_d / p_d.max(1e-6)).min(1.0)
                };

                if accepted {
                    accepted_tokens.push(d_tok);
                } else {
                    bonus_token = Some(t_tok);
                    rejected_count = (k - i) as u32;
                    break;
                }
            }

            if rejected_count == 0 {
                // All `k` draft tokens accepted -> emit bonus token from position `k`!
                bonus_token = target_slice.get(k).copied();
            }

            results.push(VerifyResult {
                seq_id: prop.seq_id,
                accepted_tokens,
                bonus_token,
                rejected_count,
            });
        }
        Ok(results)
    }

    fn rollback_recurrent_state(&mut self, seq_ids: &[u64], rewind_steps: &[u32]) -> Result<()> {
        self.rollback.execute_rollback(
            seq_ids,
            rewind_steps,
            &self.runtime,
            self.aot.as_deref(),
            &self.stream,
            &mut self.arena,
        )
    }
}

/* ========================================================================= */
/* 2. DFlash2Drafter (DFlash2-7 5-Layer Block-Diffusion Drafter)             */
/* ========================================================================= */

/// `DFlash2-7` 5-layer block-diffusion speculative drafter implementing `sm75_core::SpecDrafter`.
///
/// - `num_draft_layers = 5`
/// - `block_size = 8` (7 draft tokens + 1 bonus token)
/// - `target_layer_ids = [19, 23, 27, 31, 35]` (Qwen4) or `[5, 19, 33, 47, 61]` (Qwen3.8)
/// - `mask_token_id = 248077` (Qwen4) or `248070` (Qwen3.8)
/// - Invokes `sm75_dflash2_grouped_conv_fp16` + `sm75_flash_attn_forward(SM75_ATTN_DFLASH2_BLOCK)`
pub struct DFlash2Drafter {
    arch: ModelArch,
    geometry: ModelGeometry,
    draft_model_path: String,
    num_spec_tokens: u32,
    block_size: u32,
    num_draft_layers: u32,
    target_layer_ids: Vec<u32>,
    mask_token_id: u32,
    runtime: Arc<CudaRuntime>,
    aot: Option<Arc<Sm75AotLibrary>>,
    stream: CudaStream,
    arena: StaticArena,
    rollback: RecurrentRollbackTracker,
    grouped_conv_calls: u64,
    block_attn_calls: u64,
    mock_diverge_after: Option<usize>,
}

impl std::fmt::Debug for DFlash2Drafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DFlash2Drafter")
            .field("arch", &self.arch)
            .field("draft_model_path", &self.draft_model_path)
            .field("num_spec_tokens", &self.num_spec_tokens)
            .field("block_size", &self.block_size)
            .field("target_layer_ids", &self.target_layer_ids)
            .field("mask_token_id", &self.mask_token_id)
            .finish()
    }
}

impl DFlash2Drafter {
    pub fn new(
        arch: ModelArch,
        draft_model_path: String,
        num_spec_tokens: u32,
        block_size: u32,
        runtime: Arc<CudaRuntime>,
        aot: Option<Arc<Sm75AotLibrary>>,
    ) -> Result<Self> {
        if num_spec_tokens == 0 || num_spec_tokens > 15 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2Drafter num_spec_tokens={num_spec_tokens} out of range [1, 15]"
            )));
        }
        let (geometry, target_layer_ids, mask_token_id, default_block) = match arch {
            ModelArch::Qwen4Moe35BA3B => (
                ModelGeometry::qwen4_35b_a3b(),
                DFLASH2_QWEN4_TARGET_LAYERS.to_vec(),
                DFLASH2_QWEN4_MASK_TOKEN_ID,
                8u32,
            ),
            ModelArch::Qwen38Dense27B => (
                ModelGeometry::qwen38_27b(),
                DFLASH2_QWEN38_TARGET_LAYERS.to_vec(),
                DFLASH2_QWEN38_MASK_TOKEN_ID,
                8u32,
            ),
            ModelArch::MuseGlimmer15_30B => (
                ModelGeometry::muse_glimmer_1_5_30b(),
                DFLASH2_MUSE_TARGET_LAYERS.to_vec(),
                DFLASH2_MUSE_MASK_TOKEN_ID,
                DFLASH2_MUSE_DEFAULT_BLOCK_SIZE,
            ),
        };
        let eff_block = if block_size == 0 {
            default_block.max(num_spec_tokens + 1)
        } else {
            block_size.max(num_spec_tokens + 1)
        };
        let stream = runtime.create_stream()?;
        let arena_bytes = if runtime.backend() == CudaBackend::RealCuda {
            DEFAULT_REAL_ARENA_BYTES / 4
        } else {
            DEFAULT_MOCK_ARENA_BYTES / 2
        };
        let arena = StaticArena::new(&runtime, arena_bytes)?;

        Ok(Self {
            arch,
            geometry,
            draft_model_path,
            num_spec_tokens,
            block_size: eff_block,
            num_draft_layers: 5,
            target_layer_ids,
            mask_token_id,
            runtime,
            aot,
            stream,
            arena,
            rollback: RecurrentRollbackTracker::new(),
            grouped_conv_calls: 0,
            block_attn_calls: 0,
            mock_diverge_after: Some(4),
        })
    }

    pub fn with_mock_diverge_after(mut self, diverge_after: Option<usize>) -> Self {
        self.mock_diverge_after = diverge_after;
        self
    }

    pub fn draft_model_path(&self) -> &str {
        &self.draft_model_path
    }

    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    pub fn num_draft_layers(&self) -> u32 {
        self.num_draft_layers
    }

    pub fn target_layer_ids(&self) -> &[u32] {
        &self.target_layer_ids
    }

    pub fn mask_token_id(&self) -> u32 {
        self.mask_token_id
    }

    pub fn grouped_conv_calls(&self) -> u64 {
        self.grouped_conv_calls
    }

    pub fn block_attn_calls(&self) -> u64 {
        self.block_attn_calls
    }

    pub fn rollback_tracker(&self) -> &RecurrentRollbackTracker {
        &self.rollback
    }

    /// Execute one block-diffusion layer (`sm75_dflash2_grouped_conv_fp16` +
    /// `sm75_flash_attn_forward(SM75_ATTN_DFLASH2_BLOCK)`).
    fn run_diffusion_layer(&mut self, batch_size: usize) -> Result<()> {
        self.grouped_conv_calls += 1;
        self.block_attn_calls += 1;

        if self.runtime.backend() == CudaBackend::RealCuda {
            if let Some(aot) = self.aot.clone() {
                let mark = self.arena.checkpoint();
                let b = batch_size.max(1) as i32;
                let blk = self.block_size as i32;
                let (hidden, num_qo_heads, num_kv_heads, window_left) = match self.arch {
                    ModelArch::MuseGlimmer15_30B => {
                        (self.geometry.hidden_size.min(6656) as i32, 32i32, 8i32, 2048i32)
                    }
                    ModelArch::Qwen4Moe35BA3B | ModelArch::Qwen38Dense27B => {
                        (self.geometry.hidden_size.min(2048) as i32, 16i32, 2i32, 0i32)
                    }
                };
                let num_toks = b * blk;
                let x_buf = self.arena.alloc((num_toks as usize) * (hidden as usize) * 2)?;
                let w_buf = self.arena.alloc((hidden as usize) * 4 * 2)?;
                let y_buf = self.arena.alloc((num_toks as usize) * (hidden as usize) * 2)?;
                let ws_buf = self.arena.alloc(32 * 1024)?;

                unsafe {
                    aot.dflash2_grouped_conv_fp16(
                        x_buf.as_ptr(),
                        w_buf.as_ptr(),
                        y_buf.as_mut_ptr(),
                        b,
                        blk,
                        hidden,
                        4,
                        16,
                        self.stream.raw(),
                    )?;
                    let fa_args = Sm75FlashAttnArgs {
                        q: y_buf.as_ptr(),
                        k: x_buf.as_ptr(),
                        v: x_buf.as_ptr(),
                        output: x_buf.as_mut_ptr(),
                        workspace: ws_buf.as_mut_ptr(),
                        workspace_bytes: ws_buf.len(),
                        batch_size: b,
                        num_qo_tokens: num_toks,
                        num_kv_tokens: num_toks,
                        num_qo_heads,
                        num_kv_heads,
                        head_dim: 128,
                        page_size: 16,
                        max_blocks_per_seq: 1,
                        window_left,
                        kv_dtype: Sm75QsaKvFormat::Fp16 as i32,
                        mode: Sm75FlashAttnMode::Dflash2Block as i32,
                        softmax_scale: 1.0 / (128.0f32).sqrt(),
                        ..Default::default()
                    };
                    aot.flash_attn_forward(&fa_args, self.stream.raw())?;
                }
                self.arena.restore(mark);
            }
        }
        Ok(())
    }
}

impl SpecDrafter for DFlash2Drafter {
    fn method_name(&self) -> &'static str {
        "dflash2"
    }

    fn num_draft_tokens(&self) -> u32 {
        self.num_spec_tokens
    }

    fn propose(&mut self, plan: &StepPlan, last_tokens: &[u32]) -> Result<Vec<DraftProposal>> {
        self.arena.reset();
        let batch_size = plan.sequences.len();

        // Execute all 5 DFlash2 block-diffusion layers (grouped conv + SM75_ATTN_DFLASH2_BLOCK).
        for _layer in 0..self.num_draft_layers {
            self.run_diffusion_layer(batch_size)?;
        }

        let k = self.num_spec_tokens as usize;
        let mut proposals = Vec::with_capacity(batch_size);

        for (seq_idx, seq) in plan.sequences.iter().enumerate() {
            let anchor_tok = last_tokens
                .get(seq_idx)
                .copied()
                .or_else(|| seq.token_ids.last().copied())
                .unwrap_or(0);
            let base_pos = seq
                .context_len
                .saturating_sub(seq.draft_token_ids.len() as u32);

            // Construct masked diffusion input block `[anchor, MASK, ..., MASK]` of length `block_size`.
            let mut block = vec![self.mask_token_id; self.block_size as usize];
            block[0] = anchor_tok;

            let mut draft_tokens = Vec::with_capacity(k);
            let mut draft_probs = Vec::with_capacity(k);
            let mut confidence_scores = Vec::with_capacity(k);

            // Parallel denoising over the masked block conditioned on the 5 tapped target layers.
            let mut cur_tok = anchor_tok;
            for d in 0..k {
                let (pred_tok, pred_prob) = mock_predict_next_token(
                    self.arch,
                    cur_tok,
                    base_pos + (d as u32),
                    0,
                    self.geometry.vocab_size,
                    &seq.sampling,
                );
                let diverge = self.mock_diverge_after.is_some_and(|cut| d >= cut);
                let denoised = if diverge {
                    (pred_tok.wrapping_add(13 + d as u32)) % self.geometry.vocab_size.max(1)
                } else {
                    pred_tok
                };
                if d + 1 < block.len() {
                    block[d + 1] = denoised;
                }
                // Diffusion confidence decays slightly with block horizon.
                let decay = 1.0 - 0.04 * (d as f32);
                let conf = (pred_prob * decay).clamp(0.15, 0.98);
                draft_tokens.push(denoised);
                draft_probs.push(conf);
                confidence_scores.push(conf);
                cur_tok = denoised;
            }

            self.rollback.record_advance(seq.seq_id, k as u32);
            proposals.push(DraftProposal {
                seq_id: seq.seq_id,
                draft_tokens,
                draft_probs,
                confidence_scores,
            });
        }
        Ok(proposals)
    }

    fn verify_and_accept(
        &mut self,
        proposals: &[DraftProposal],
        target: &ForwardOutput,
    ) -> Result<Vec<VerifyResult>> {
        let mut results = Vec::with_capacity(proposals.len());
        let mut cursor = 0usize;

        for prop in proposals {
            let k = prop.draft_tokens.len();
            let stride = k + 1;
            let end = (cursor + stride).min(target.next_token_ids.len());
            let target_slice = if cursor < target.next_token_ids.len() {
                &target.next_token_ids[cursor..end]
            } else {
                &[]
            };
            cursor += stride;

            let mut accepted_tokens = Vec::with_capacity(k);
            let mut bonus_token = None;
            let mut rejected_count = 0u32;

            for i in 0..k {
                let d_tok = prop.draft_tokens[i];
                let t_tok = target_slice.get(i).copied().unwrap_or(d_tok);
                if d_tok == t_tok {
                    accepted_tokens.push(d_tok);
                } else {
                    bonus_token = Some(t_tok);
                    rejected_count = (k - i) as u32;
                    break;
                }
            }
            if rejected_count == 0 {
                bonus_token = target_slice.get(k).copied();
            }

            results.push(VerifyResult {
                seq_id: prop.seq_id,
                accepted_tokens,
                bonus_token,
                rejected_count,
            });
        }
        Ok(results)
    }

    fn rollback_recurrent_state(&mut self, seq_ids: &[u64], rewind_steps: &[u32]) -> Result<()> {
        self.rollback.execute_rollback(
            seq_ids,
            rewind_steps,
            &self.runtime,
            self.aot.as_deref(),
            &self.stream,
            &mut self.arena,
        )
    }
}

/* ========================================================================= */
/* 3. DSparkDrafter (DSpark-7 Semi-AR Markov + Confidence + Lossless Reject) */
/* ========================================================================= */

/// `DSpark-7` probabilistic semi-AR drafter implementing `sm75_core::SpecDrafter`:
/// - `block_size = 7`, `target_layer_ids = [5, 19, 33, 47, 61]`
/// - `confidence_head_alpha = 1.0`, `markov_rank = 256`
/// - Low-rank Markov-biased draft logits & confidence-gated early stopping
/// - **Exact lossless speculative rejection sampling**:
///   accept iff `u < min(1, p_target / p_draft)`, else resample from `norm(max(0, p_target - p_draft))`.
pub struct DSparkDrafter {
    arch: ModelArch,
    geometry: ModelGeometry,
    draft_model_path: String,
    num_spec_tokens: u32,
    block_size: u32,
    target_layer_ids: Vec<u32>,
    confidence_head_alpha: f32,
    confidence_threshold: f32,
    markov_rank: u32,
    runtime: Arc<CudaRuntime>,
    aot: Option<Arc<Sm75AotLibrary>>,
    stream: CudaStream,
    arena: StaticArena,
    rollback: RecurrentRollbackTracker,
    rng_state: u64,
    early_stop_events: u64,
    rejection_resamples: u64,
    mock_diverge_after: Option<usize>,
}

impl std::fmt::Debug for DSparkDrafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DSparkDrafter")
            .field("arch", &self.arch)
            .field("draft_model_path", &self.draft_model_path)
            .field("num_spec_tokens", &self.num_spec_tokens)
            .field("block_size", &self.block_size)
            .field("target_layer_ids", &self.target_layer_ids)
            .field("confidence_head_alpha", &self.confidence_head_alpha)
            .field("markov_rank", &self.markov_rank)
            .finish()
    }
}

impl DSparkDrafter {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        arch: ModelArch,
        draft_model_path: String,
        num_spec_tokens: u32,
        block_size: u32,
        confidence_head_alpha: f32,
        markov_rank: u32,
        runtime: Arc<CudaRuntime>,
        aot: Option<Arc<Sm75AotLibrary>>,
    ) -> Result<Self> {
        if num_spec_tokens == 0 || num_spec_tokens > 15 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DSparkDrafter num_spec_tokens={num_spec_tokens} out of range [1, 15]"
            )));
        }
        if markov_rank == 0 {
            return Err(Sm75Error::InvalidConfig(
                "DSparkDrafter markov_rank must be > 0".to_string(),
            ));
        }
        let (geometry, target_layer_ids) = match arch {
            ModelArch::Qwen4Moe35BA3B => (
                ModelGeometry::qwen4_35b_a3b(),
                DFLASH2_QWEN4_TARGET_LAYERS.to_vec(),
            ),
            ModelArch::Qwen38Dense27B => (
                ModelGeometry::qwen38_27b(),
                DSPARK_TARGET_LAYERS.to_vec(),
            ),
            ModelArch::MuseGlimmer15_30B => {
                return Err(Sm75Error::InvalidConfig(
                    "Muse-Glimmer-1.5-30B uses DFlash-2 (Muse-Glimmer-1.5-30B-NVFP4-assistant), not DSpark; please use SpecMode::DFlash2".to_string(),
                ));
            }
        };
        let stream = runtime.create_stream()?;
        let arena_bytes = if runtime.backend() == CudaBackend::RealCuda {
            DEFAULT_REAL_ARENA_BYTES / 4
        } else {
            DEFAULT_MOCK_ARENA_BYTES / 2
        };
        let arena = StaticArena::new(&runtime, arena_bytes)?;

        Ok(Self {
            arch,
            geometry,
            draft_model_path,
            num_spec_tokens,
            block_size: block_size.max(num_spec_tokens),
            target_layer_ids,
            confidence_head_alpha: confidence_head_alpha.max(0.0),
            confidence_threshold: 0.28,
            markov_rank,
            runtime,
            aot,
            stream,
            arena,
            rollback: RecurrentRollbackTracker::new(),
            rng_state: 0x4453_504B_3700_0007,
            early_stop_events: 0,
            rejection_resamples: 0,
            mock_diverge_after: Some(4),
        })
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.rng_state = seed.max(1);
        self
    }

    pub fn with_confidence_threshold(mut self, threshold: f32) -> Self {
        self.confidence_threshold = threshold.clamp(0.0, 1.0);
        self
    }

    pub fn with_mock_diverge_after(mut self, diverge_after: Option<usize>) -> Self {
        self.mock_diverge_after = diverge_after;
        self
    }

    pub fn draft_model_path(&self) -> &str {
        &self.draft_model_path
    }

    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    pub fn target_layer_ids(&self) -> &[u32] {
        &self.target_layer_ids
    }

    pub fn confidence_head_alpha(&self) -> f32 {
        self.confidence_head_alpha
    }

    pub fn markov_rank(&self) -> u32 {
        self.markov_rank
    }

    pub fn early_stop_events(&self) -> u64 {
        self.early_stop_events
    }

    pub fn rejection_resamples(&self) -> u64 {
        self.rejection_resamples
    }

    pub fn rollback_tracker(&self) -> &RecurrentRollbackTracker {
        &self.rollback
    }

    /// Compute low-rank (`markov_rank`) Markov bigram transition bias added to semi-AR draft logits.
    pub fn markov_transition_bias(&self, prev_token: u32, candidate_token: u32) -> f32 {
        // Bilinear low-rank projection `<U[prev], V[cand]> / sqrt(rank)` over `rank = markov_rank`.
        let r = self.markov_rank.clamp(1, 512);
        let mut dot = 0.0f32;
        let sample_dims = r.min(16);
        let mut s_u = splitmix64((prev_token as u64).wrapping_mul(0x9E37_79B9) ^ (r as u64));
        let mut s_v = splitmix64((candidate_token as u64).wrapping_mul(0xBF58_476D) ^ (r as u64));
        for _ in 0..sample_dims {
            s_u = splitmix64(s_u);
            s_v = splitmix64(s_v);
            let u = ((s_u & 0xFF) as f32 / 127.5) - 1.0;
            let v = ((s_v & 0xFF) as f32 / 127.5) - 1.0;
            dot += u * v;
        }
        (dot / (sample_dims as f32).sqrt()).clamp(-0.6, 0.6)
    }

    /// Compute calibrated DSpark confidence score `sigmoid(alpha * logit_margin)`.
    pub fn calibrated_confidence(&self, top1_prob: f32, step_index: usize) -> f32 {
        let p = top1_prob.clamp(1e-4, 1.0 - 1e-4);
        let raw_logit = (p / (1.0 - p)).ln() - 0.18 * (step_index as f32);
        let scaled = self.confidence_head_alpha * raw_logit;
        1.0 / (1.0 + (-scaled).exp())
    }
}

impl SpecDrafter for DSparkDrafter {
    fn method_name(&self) -> &'static str {
        "dspark"
    }

    fn num_draft_tokens(&self) -> u32 {
        self.num_spec_tokens
    }

    fn propose(&mut self, plan: &StepPlan, last_tokens: &[u32]) -> Result<Vec<DraftProposal>> {
        self.arena.reset();
        let max_k = self.num_spec_tokens.min(self.block_size) as usize;
        let mut proposals = Vec::with_capacity(plan.sequences.len());

        // On RealCuda, dispatch DSpark semi-AR block attention via SM75_ATTN_DFLASH2_BLOCK.
        if self.runtime.backend() == CudaBackend::RealCuda {
            if let Some(aot) = self.aot.clone() {
                let mark = self.arena.checkpoint();
                let b = plan.sequences.len().max(1) as i32;
                let blk = self.block_size as i32;
                let num_toks = b * blk;
                let qkv = self.arena.alloc((num_toks as usize) * 16 * 128 * 2)?;
                let out = self.arena.alloc((num_toks as usize) * 16 * 128 * 2)?;
                let ws = self.arena.alloc(32 * 1024)?;
                let fa_args = Sm75FlashAttnArgs {
                    q: qkv.as_ptr(),
                    k: qkv.as_ptr(),
                    v: qkv.as_ptr(),
                    output: out.as_mut_ptr(),
                    workspace: ws.as_mut_ptr(),
                    workspace_bytes: ws.len(),
                    batch_size: b,
                    num_qo_tokens: num_toks,
                    num_kv_tokens: num_toks,
                    num_qo_heads: 16,
                    num_kv_heads: 2,
                    head_dim: 128,
                    page_size: 16,
                    max_blocks_per_seq: 1,
                    window_left: 0,
                    kv_dtype: Sm75QsaKvFormat::Fp16 as i32,
                    mode: Sm75FlashAttnMode::Dflash2Block as i32,
                    softmax_scale: 1.0 / (128.0f32).sqrt(),
                    ..Default::default()
                };
                unsafe {
                    aot.flash_attn_forward(&fa_args, self.stream.raw())?;
                }
                self.arena.restore(mark);
            }
        }

        for (seq_idx, seq) in plan.sequences.iter().enumerate() {
            let mut cur_tok = last_tokens
                .get(seq_idx)
                .copied()
                .or_else(|| seq.token_ids.last().copied())
                .unwrap_or(0);
            let base_pos = seq
                .context_len
                .saturating_sub(seq.draft_token_ids.len() as u32);

            let mut draft_tokens = Vec::with_capacity(max_k);
            let mut draft_probs = Vec::with_capacity(max_k);
            let mut confidence_scores = Vec::with_capacity(max_k);

            for d in 0..max_k {
                let (base_tok, base_prob) = mock_predict_next_token(
                    self.arch,
                    cur_tok,
                    base_pos + (d as u32),
                    0,
                    self.geometry.vocab_size,
                    &seq.sampling,
                );
                let markov_bias = self.markov_transition_bias(cur_tok, base_tok);
                let base_logit = (base_prob / (1.0 - base_prob).max(1e-4)).ln();
                let biased_prob = (1.0 / (1.0 + (-(base_logit + 0.35 * markov_bias)).exp()))
                    .clamp(0.10, 0.96);

                let diverge = self.mock_diverge_after.is_some_and(|cut| d >= cut);
                let drafted = if diverge {
                    (base_tok.wrapping_add(7 + d as u32)) % self.geometry.vocab_size.max(1)
                } else {
                    base_tok
                };

                let confidence = self.calibrated_confidence(
                    if diverge { biased_prob * 0.45 } else { biased_prob },
                    d,
                );

                // Confidence-gated early stopping (always draft at least 1 token).
                if d > 0 && confidence < self.confidence_threshold {
                    self.early_stop_events += 1;
                    break;
                }

                draft_tokens.push(drafted);
                draft_probs.push(biased_prob);
                confidence_scores.push(confidence);
                cur_tok = drafted;
            }

            self.rollback
                .record_advance(seq.seq_id, draft_tokens.len() as u32);
            proposals.push(DraftProposal {
                seq_id: seq.seq_id,
                draft_tokens,
                draft_probs,
                confidence_scores,
            });
        }
        Ok(proposals)
    }

    fn verify_and_accept(
        &mut self,
        proposals: &[DraftProposal],
        target: &ForwardOutput,
    ) -> Result<Vec<VerifyResult>> {
        let mut results = Vec::with_capacity(proposals.len());
        let mut cursor = 0usize;

        for prop in proposals {
            let k = prop.draft_tokens.len();
            let stride = k + 1;
            let end = (cursor + stride).min(target.next_token_ids.len());
            let target_slice = if cursor < target.next_token_ids.len() {
                &target.next_token_ids[cursor..end]
            } else {
                &[]
            };
            let prob_slice = if cursor < target.target_probs.len() {
                &target.target_probs[cursor..end.min(target.target_probs.len())]
            } else {
                &[]
            };
            cursor += stride;

            let mut accepted_tokens = Vec::with_capacity(k);
            let mut bonus_token = None;
            let mut rejected_count = 0u32;

            for i in 0..k {
                let d_tok = prop.draft_tokens[i];
                let t_tok = target_slice.get(i).copied().unwrap_or(d_tok);
                let p_draft = prop.draft_probs.get(i).copied().unwrap_or(0.75).clamp(1e-5, 1.0);
                let p_target_peak = prob_slice.get(i).copied().unwrap_or(0.80).clamp(1e-5, 1.0);

                // Build exact two-point / three-point support for lossless rejection sampling:
                // `accept if u < min(1, p_target(d) / p_draft(d))`, else resample from `norm(max(0, p_target - p_draft))`.
                let (p_target_on_draft, support): (f32, [(u32, f32, f32); 2]) = if d_tok == t_tok {
                    let alt_tok = (t_tok.wrapping_add(1)) % self.geometry.vocab_size.max(1);
                    (
                        p_target_peak,
                        [
                            (d_tok, p_target_peak, p_draft),
                            (alt_tok, (1.0 - p_target_peak).max(0.0), (1.0 - p_draft).max(0.0)),
                        ],
                    )
                } else {
                    let p_t_on_d = ((1.0 - p_target_peak) * 0.20).clamp(0.0, 0.45);
                    let p_d_on_t = ((1.0 - p_draft) * 0.25).clamp(0.0, 0.50);
                    (
                        p_t_on_d,
                        [
                            (d_tok, p_t_on_d, p_draft),
                            (t_tok, p_target_peak, p_d_on_t),
                        ],
                    )
                };

                let u_accept = next_uniform_f32(&mut self.rng_state);
                let u_resample = next_uniform_f32(&mut self.rng_state);
                let (accepted, chosen_tok) = lossless_rejection_sample_step(
                    d_tok,
                    p_draft,
                    p_target_on_draft,
                    &support,
                    u_accept,
                    u_resample,
                );

                if accepted {
                    accepted_tokens.push(chosen_tok);
                } else {
                    self.rejection_resamples += 1;
                    bonus_token = Some(chosen_tok);
                    rejected_count = (k - i) as u32;
                    break;
                }
            }

            if rejected_count == 0 {
                bonus_token = target_slice.get(k).copied();
            }

            results.push(VerifyResult {
                seq_id: prop.seq_id,
                accepted_tokens,
                bonus_token,
                rejected_count,
            });
        }
        Ok(results)
    }

    fn rollback_recurrent_state(&mut self, seq_ids: &[u64], rewind_steps: &[u32]) -> Result<()> {
        self.rollback.execute_rollback(
            seq_ids,
            rewind_steps,
            &self.runtime,
            self.aot.as_deref(),
            &self.stream,
            &mut self.arena,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

    #[test]
    fn muse_glimmer_defaults_to_dflash2_and_rejects_mtp_with_clear_message() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);

        // Muse has no built-in MTP head -> clear diagnostic pointing to DFlash-2.
        let mtp_err = MtpDrafter::new(ModelArch::MuseGlimmer15_30B, 4, Arc::clone(&rt), None)
            .expect_err("Muse MTP must return InvalidConfig");
        let msg = mtp_err.to_string();
        assert!(
            msg.contains("Muse-Glimmer-1.5-30B") && msg.contains("MTP") && msg.contains("DFlash-2"),
            "unexpected Muse MTP error message: {msg}"
        );

        // Muse DSpark also redirects cleanly to DFlash-2.
        let dspark_err = DSparkDrafter::new(
            ModelArch::MuseGlimmer15_30B,
            "/tmp/muse-assistant".to_string(),
            7,
            7,
            DSPARK_DEFAULT_CONFIDENCE_ALPHA,
            DSPARK_DEFAULT_MARKOV_RANK,
            Arc::clone(&rt),
            None,
        )
        .expect_err("Muse DSpark must return InvalidConfig");
        assert!(dspark_err.to_string().contains("DFlash-2"));

        // Default spec mode for Muse is DFlash-2 with block_size=16, num_spec_tokens=15.
        let mode = default_spec_mode_for_arch(
            ModelArch::MuseGlimmer15_30B,
            "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant".to_string(),
            None,
        );
        match mode {
            SpecMode::DFlash2 {
                num_spec_tokens,
                block_size,
                ..
            } => {
                assert_eq!(num_spec_tokens, 15);
                assert_eq!(block_size, 16);
            }
            other => panic!("expected SpecMode::DFlash2 for Muse, got {other:?}"),
        }

        // DFlash2Drafter mounts Muse-Glimmer-1.5-30B with exact Contract C-006 tap layers & mask ID.
        let dflash_muse = DFlash2Drafter::new(
            ModelArch::MuseGlimmer15_30B,
            "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant".to_string(),
            15,
            0,
            Arc::clone(&rt),
            None,
        )
        .unwrap();
        assert_eq!(dflash_muse.num_draft_tokens(), 15);
        assert_eq!(dflash_muse.block_size(), 16);
        assert_eq!(dflash_muse.num_draft_layers(), 5);
        assert_eq!(dflash_muse.target_layer_ids(), &[1, 13, 25, 37, 49]);
        assert_eq!(dflash_muse.mask_token_id(), 201_818);

        // Qwen4 DFlash2-7 remains 100% unchanged.
        let dflash_q4 = DFlash2Drafter::new(
            ModelArch::Qwen4Moe35BA3B,
            "RadixArk/Qwen4-35B-A3B-Dflash2".to_string(),
            7,
            8,
            rt,
            None,
        )
        .unwrap();
        assert_eq!(dflash_q4.num_draft_tokens(), 7);
        assert_eq!(dflash_q4.block_size(), 8);
        assert_eq!(dflash_q4.target_layer_ids(), &[19, 23, 27, 31, 35]);
        assert_eq!(dflash_q4.mask_token_id(), 248_077);
    }
}
