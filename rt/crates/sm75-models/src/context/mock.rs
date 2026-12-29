//! Deterministic CPU/mock math utilities and sequence recurrent history helpers.

use sm75_core::{ModelArch, Result, SamplingParams, SeqId, SequenceStep, Sm75Error, StepPlan};
use std::collections::HashMap;

/// Deterministic SplitMix64 hash for reproducible CPU/mock hidden state evolution and sampling.
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic transition mapping `(arch, token, context_pos, aux_sig)` to a realistic
/// next token ID (within safe printable/normal vocab range `[128, vocab_size - 512)`) and
/// normalized top-1 probability in `[0.55, 0.92]`.
///
/// Both the target models (`Qwen4ExpModel`, `Qwen35Model`) and the speculative drafters
/// share this baseline transition in `MockCpu` mode so end-to-end speculative verification
/// achieves realistic multi-token acceptance rates while still exercising rejections/rollbacks.
pub fn mock_predict_next_token(
    arch: ModelArch,
    prev_token: u32,
    context_pos: u32,
    state_salt: u64,
    vocab_size: u32,
    sampling: &SamplingParams,
) -> (u32, f32) {
    let arch_tag: u64 = match arch {
        ModelArch::Qwen4Moe35BA3B => 0x5157_454E_3400_0001,
        ModelArch::Qwen38Dense27B => 0x5157_454E_3338_0002,
        ModelArch::MuseGlimmer15_30B => 0x4D55_5345_3135_0003,
    };
    let seed_mix = sampling.seed.unwrap_or(0);
    let h = splitmix64(
        arch_tag
            ^ ((prev_token as u64) << 17)
            ^ ((context_pos as u64).wrapping_mul(0x517C_C1B7_2722_0A95))
            ^ state_salt
            ^ seed_mix,
    );

    // Keep synthetic tokens in a clean non-special region [256, min(vocab_size - 512, 65536)).
    let span = vocab_size.saturating_sub(1024).clamp(256, 65_000) as u64;
    let mut next_tok = 256 + (h % span) as u32;

    // Avoid accidentally colliding with caller stop tokens unless explicitly targeted.
    if sampling.stop_token_ids.contains(&next_tok) {
        next_tok = 256 + ((h.wrapping_add(1)) % span) as u32;
    }

    // Probability reflects temperature sharpness: greedy/low-temp -> higher peak prob.
    let temp = sampling.temperature.clamp(0.0, 2.0);
    let frac = ((h >> 32) & 0xFFFF) as f32 / 65535.0;
    let base_prob = if temp <= 0.05 {
        0.88 + 0.10 * frac
    } else {
        (0.62 + 0.28 * frac - 0.08 * temp).clamp(0.35, 0.96)
    };
    (next_tok, base_prob)
}

/// Extract a compact 8-element FP32 auxiliary hidden vector representing a tapped layer.
pub fn mock_layer_aux_hidden(layer_idx: u32, token_id: u32, state_sig: u64) -> [f32; 8] {
    let mut out = [0.0f32; 8];
    let mut s = splitmix64(((layer_idx as u64) << 32) ^ (token_id as u64) ^ state_sig);
    for slot in &mut out {
        s = splitmix64(s);
        let centered = ((s & 0xFFFF) as f32 / 32768.0) - 1.0;
        *slot = centered;
    }
    out
}

/// Per-sequence recurrent GDN/PLE state history used in MockCpu simulation to verify
/// speculative checkpointing and exact rollback semantics.
#[derive(Debug, Clone, Default)]
pub struct SeqRecurrentHistory {
    pub gdn_state_ring: Vec<u64>,
    pub ple_conv_ring: Vec<u64>,
    pub checkpoints: HashMap<i32, (u64, u64)>,
}

impl SeqRecurrentHistory {
    pub fn push_step(&mut self, gdn_sig: u64, ple_sig: u64) {
        const MAX_HISTORY: usize = 32;
        if self.gdn_state_ring.len() >= MAX_HISTORY {
            self.gdn_state_ring.remove(0);
        }
        if self.ple_conv_ring.len() >= MAX_HISTORY {
            self.ple_conv_ring.remove(0);
        }
        self.gdn_state_ring.push(gdn_sig);
        self.ple_conv_ring.push(ple_sig);
    }

    pub fn current_gdn(&self) -> u64 {
        self.gdn_state_ring.last().copied().unwrap_or(0)
    }

    pub fn current_ple(&self) -> u64 {
        self.ple_conv_ring.last().copied().unwrap_or(0)
    }

    pub fn export_checkpoint(&mut self, ckpt_slot: i32) {
        if ckpt_slot >= 0 {
            self.checkpoints
                .insert(ckpt_slot, (self.current_gdn(), self.current_ple()));
        }
    }

    pub fn rewind(&mut self, steps: u32) -> u32 {
        let avail = self.gdn_state_ring.len().saturating_sub(1);
        let drop_n = (steps as usize).min(avail);
        let new_gdn_len = self.gdn_state_ring.len().saturating_sub(drop_n);
        let new_ple_len = self.ple_conv_ring.len().saturating_sub(drop_n);
        self.gdn_state_ring.truncate(new_gdn_len);
        self.ple_conv_ring.truncate(new_ple_len);
        drop_n as u32
    }
}

/// Compute per-sequence active token count on a `StepPlan` for verification.
pub fn validate_step_plan(plan: &StepPlan) -> Result<()> {
    if plan.sequences.is_empty() {
        return Err(Sm75Error::InvalidConfig(
            "StepPlan contains zero sequences".to_string(),
        ));
    }
    for seq in &plan.sequences {
        if seq.token_ids.is_empty() {
            return Err(Sm75Error::InvalidConfig(format!(
                "SequenceStep seq_id={} has empty token_ids",
                seq.seq_id
            )));
        }
    }
    Ok(())
}

/// Helper to fold vision patch embeddings and DeepStack residual layers for a sequence.
pub fn fold_vision_signature(plan: &StepPlan, seq: &SequenceStep, layer_idx: u32) -> (bool, u64) {
    let Some(ref vision) = plan.vision else {
        return (false, 0);
    };
    let mut injected = false;
    let mut sig = 0u64;

    if layer_idx == 0 && !vision.patch_embeds_f16.is_empty() {
        let mut acc = 0u64;
        for (i, &bits) in vision.patch_embeds_f16.iter().take(64).enumerate() {
            acc = acc.wrapping_add((bits as u64).wrapping_mul((i as u64) + 1));
        }
        for &pos in &seq.vision_token_positions {
            acc ^= splitmix64(pos as u64);
        }
        sig ^= splitmix64(acc);
    }

    for (ds_layer, embeds) in &vision.deepstack_embeds {
        if *ds_layer == layer_idx {
            injected = true;
            let mut acc = (*ds_layer as u64).wrapping_mul(0x9E37_79B9);
            for &bits in embeds.iter().take(64) {
                acc = acc.wrapping_mul(31).wrapping_add(bits as u64);
            }
            sig ^= splitmix64(acc);
        }
    }

    (injected, sig)
}

/// Update sequence recurrent history map helper.
pub fn ensure_seq_history(
    map: &mut HashMap<SeqId, SeqRecurrentHistory>,
    seq_id: SeqId,
) -> &mut SeqRecurrentHistory {
    map.entry(seq_id).or_default()
}
