use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub type RequestId = String;
pub type SeqId = u64;

/// Per-token log-probability metadata returned when OpenAI `logprobs` is requested.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenLogprobEntry {
    pub token_id: u32,
    pub logprob: f32,
    /// Top-K `(token_id, logprob)` pairs sorted descending by logprob.
    pub top_logprobs: Vec<(u32, f32)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub max_tokens: u32,
    pub stop_token_ids: Vec<u32>,
    pub stop_strings: Vec<String>,
    pub seed: Option<u64>,
    pub thinking_token_budget: Option<u32>,
    #[serde(default)]
    pub logprobs: bool,
    #[serde(default)]
    pub top_logprobs: u32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            repetition_penalty: 1.0,
            max_tokens: 4096,
            stop_token_ids: Vec::new(),
            stop_strings: Vec::new(),
            seed: None,
            thinking_token_budget: None,
            logprobs: false,
            top_logprobs: 0,
        }
    }
}

/// Decoded RGB8 image input (configurable multi-image limit per request).
#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    /// Row-major RGB8 bytes (`width * height * 3`).
    pub rgb_bytes: Vec<u8>,
    /// BLAKE/SHA-256 content digest for multimodal Radix prefix caching.
    pub content_hash: [u8; 32],
}

/// Decoded multi-frame RGB8 video input sampled at `fps` with per-frame timestamps.
#[derive(Debug, Clone)]
pub struct DecodedVideo {
    pub frames: Vec<DecodedImage>,
    pub timestamps_sec: Vec<f32>,
    pub fps: f32,
    pub content_hash: [u8; 32],
}

/// Ordered multimodal media item (still image or decoded multi-frame video).
#[derive(Debug, Clone)]
pub enum MediaInput {
    Image(DecodedImage),
    Video(DecodedVideo),
}

/// Output of `VisionEncoder::encode_images` / `encode_media` consumed by `ModelForward`.
#[derive(Debug, Clone, Default)]
pub struct VisionBatch {
    pub num_images: u32,
    /// Number of merged visual tokens per image or video temporal slice.
    pub tokens_per_image: Vec<u32>,
    /// Grid `(T, H, W)` before spatial merge for each image or video temporal slice.
    pub grid_thw: Vec<[u32; 3]>,
    /// Merged visual embeddings in FP16 bits (`[total_visual_tokens * hidden_size]`) or GPU ptr handle.
    pub patch_embeds_f16: Vec<u16>,
    /// Optional DeepStack residual tensors keyed by `(layer_idx, f16_data)`.
    pub deepstack_embeds: Vec<(u32, Vec<u16>)>,
    /// 3D Interleaved-MRoPE position IDs `[3][total_seq_tokens]` (T, H, W).
    pub mrope_pos_ids: [Vec<i32>; 3],
    /// Autoregressive decode 3D MRoPE offset (`max(pos_ids) + 1 - seq_len`, default `0`).
    pub mrope_position_delta: i32,
    /// Per-image / per-video-slice content hashes injected into Radix prefix cache keys.
    pub mm_block_hashes: Vec<[u8; 32]>,
}

/// Default Qwen4 EOS (`<|im_end|>`) padding token used for `ple_prev2_tokens` when `pos < 2`.
pub const DEFAULT_PLE_PAD_TOKEN_ID: u32 = 248_046;
/// Maximum cached prompt prefix tokens forwarded on first cached suffix chunk for `repetition_penalty`.
pub const PENALTY_PREFIX_CAP: usize = 1024;
/// Backward-compatible alias for Qwen4 penalty history cap.
pub const QWEN4_PENALTY_CAP: usize = PENALTY_PREFIX_CAP;

#[derive(Debug, Clone)]
pub struct SequenceStep {
    pub seq_id: SeqId,
    pub token_ids: Vec<u32>,
    pub context_len: u32,
    pub is_prefill: bool,
    /// True for decode steps OR the final prefill chunk; false for intermediate prefill chunks
    /// so `ModelForward` can skip `lm_head` + host sync until the final chunk.
    pub is_final_prefill_chunk: bool,
    pub block_table: Vec<i32>,
    pub slot_mapping: Vec<i64>,
    pub gdn_state_slot: i32,
    /// Pool 1A fixed FP16 sliding-window attention ring slot (`-1` when unused).
    pub swa_ring_slot: i32,
    pub ckpt_offset: i32,
    pub ckpt_slot: i32,
    /// Committed speculative state slot index (`0` after prefill; `0..=K` during spec decode).
    pub prev_accepted_slot_idx: u8,
    /// Exact committed `[tok[pos-2], tok[pos-1]]` padded with `248046` when `pos < 2`.
    pub ple_prev2_tokens: [u32; 2],
    pub draft_token_ids: Vec<u32>,
    /// Proposed draft tokens for worker-colocated speculative verification (empty for non-spec).
    pub draft_tokens: Vec<u32>,
    pub sampling: SamplingParams,
    pub vision_token_positions: Vec<u32>,
    /// Autoregressive decode 3D MRoPE offset (`max(pos_ids) + 1 - seq_len`, default `0`).
    pub mrope_position_delta: i32,
    /// Cached prompt prefix tokens (up to `PENALTY_PREFIX_CAP`) forwarded on the first cached
    /// suffix prefill chunk when `repetition_penalty != 1.0` so prefix hits preserve penalty history.
    pub penalty_prefix: Vec<u32>,
}

impl Default for SequenceStep {
    fn default() -> Self {
        Self {
            seq_id: 0,
            token_ids: Vec::new(),
            context_len: 0,
            is_prefill: false,
            is_final_prefill_chunk: true,
            block_table: Vec::new(),
            slot_mapping: Vec::new(),
            gdn_state_slot: -1,
            swa_ring_slot: -1,
            ckpt_offset: -1,
            ckpt_slot: -1,
            prev_accepted_slot_idx: 0,
            ple_prev2_tokens: [DEFAULT_PLE_PAD_TOKEN_ID; 2],
            draft_token_ids: Vec::new(),
            draft_tokens: Vec::new(),
            sampling: SamplingParams::default(),
            vision_token_positions: Vec::new(),
            mrope_position_delta: 0,
            penalty_prefix: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StepPlan {
    pub step_id: u64,
    pub sequences: Vec<SequenceStep>,
    pub total_tokens: u32,
    pub is_pure_decode: bool,
    pub spec_k: u32,
    pub vision: Option<VisionBatch>,
}

#[derive(Debug, Clone, Default)]
pub struct DraftProposal {
    pub seq_id: SeqId,
    pub draft_tokens: Vec<u32>,
    pub draft_probs: Vec<f32>,
    pub confidence_scores: Vec<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct VerifyResult {
    pub seq_id: SeqId,
    pub accepted_tokens: Vec<u32>,
    pub bonus_token: Option<u32>,
    pub rejected_count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenDelta {
    pub seq_id: SeqId,
    pub request_id: RequestId,
    pub token_ids: Vec<u32>,
    pub finished: bool,
    pub finish_reason: Option<String>,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cached_tokens: u32,
    #[serde(default)]
    pub token_logprobs: Vec<TokenLogprobEntry>,
}

/// Cross-crate Pool3 recurrent checkpoint operation forwarded from `EngineIsland` -> `WorkerPool` -> `ModelForward`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pool3OpKind {
    Save {
        seq_id: SeqId,
        gdn_state_slot: i32,
        ple_state_slot: i32,
        ckpt_slot: i32,
        token_offset: u32,
        block_hash: u64,
    },
    Restore {
        seq_id: SeqId,
        gdn_state_slot: i32,
        ple_state_slot: i32,
        ckpt_slot: i32,
        token_offset: u32,
        block_hash: u64,
        from_host_payload: bool,
    },
    Evict {
        ckpt_slot: i32,
        block_hash: u64,
    },
}

/// Direction of a physical GPU <-> pinned CPU KV block DMA transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDmaDirection {
    GpuToCpu,
    CpuToGpu,
}

/// Cross-crate physical KV block DMA transfer descriptor broadcast across all TP worker ranks.
///
/// Each rank `r` reads/writes its disjoint slice `[r * payload_per_rank .. (r + 1) * payload_per_rank]`
/// inside `host_ptr_addr` (`byte_len >= world_size * payload_per_rank`), ensuring zero cross-rank overwrite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvBlockDmaOp {
    pub direction: KvDmaDirection,
    pub gpu_block_id: i32,
    pub cpu_slot_idx: usize,
    pub host_ptr_addr: usize,
    pub byte_len: usize,
    pub block_hash: u64,
}

/// Per-sequence speculative decoding readiness metadata (Contract C-V030-W1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeqSpecMeta {
    pub mtp_ready: bool,
    pub mtp_prefix_next: Option<u32>,
}

/// Compact per-slot vocabulary bitmask hook applied prior to token sampling (Contract C-V030-W1).
///
/// Bit `token_id % 32` of word `token_id / 32` is `1` when `token_id` is allowed and `0` when
/// masked out to `f32::NEG_INFINITY`.
#[derive(Debug, Clone, Default)]
pub struct GrammarMaskHook {
    /// Per-batch-slot optional packed bitmask (`ceil(vocab_size / 32)` `u32` words).
    pub slot_bitmasks: Vec<Option<Arc<[u32]>>>,
    /// Vocabulary bound enforced during bitmask checks (`0` disables upper-bound clipping).
    pub vocab_size: usize,
}

impl GrammarMaskHook {
    pub fn new(vocab_size: usize, num_slots: usize) -> Self {
        Self {
            slot_bitmasks: vec![None; num_slots],
            vocab_size,
        }
    }

    pub fn from_slot_bitmasks(vocab_size: usize, slot_bitmasks: Vec<Option<Arc<[u32]>>>) -> Self {
        Self {
            slot_bitmasks,
            vocab_size,
        }
    }

    /// Required `u32` word count to cover `vocab_size` tokens.
    #[inline]
    pub fn words_for_vocab(vocab_size: usize) -> usize {
        vocab_size.div_ceil(32)
    }

    /// Install or clear the packed bitmask for `slot`, growing the slot table as needed.
    pub fn set_slot_mask(&mut self, slot: usize, mask: Option<Arc<[u32]>>) {
        if slot >= self.slot_bitmasks.len() {
            self.slot_bitmasks.resize(slot + 1, None);
        }
        self.slot_bitmasks[slot] = mask;
    }

    /// Return the packed bitmask for `slot`, if present.
    #[inline]
    pub fn slot_mask(&self, slot: usize) -> Option<&[u32]> {
        self.slot_bitmasks.get(slot).and_then(|m| m.as_deref())
    }

    /// True if at least one slot carries an active bitmask.
    #[inline]
    pub fn has_any_mask(&self) -> bool {
        self.slot_bitmasks.iter().any(Option::is_some)
    }

    /// Check whether `token_id` is permitted for `slot`.
    #[inline]
    pub fn is_token_allowed(&self, slot: usize, token_id: usize) -> bool {
        if self.vocab_size > 0 && token_id >= self.vocab_size {
            return false;
        }
        let Some(mask) = self.slot_mask(slot) else {
            return true;
        };
        // Fail-closed on truncated bitmasks: out-of-range words disallow tokens.
        match mask.get(token_id / 32) {
            Some(&word) => ((word >> (token_id % 32)) & 1) != 0,
            None => false,
        }
    }

    /// Apply `slot`'s bitmask in place, writing `f32::NEG_INFINITY` for disallowed tokens
    /// (fail-closed when the bitmask is shorter than `logits` / `vocab_size`).
    /// Returns the count of masked tokens.
    pub fn apply_to_logits(&self, slot: usize, logits: &mut [f32]) -> usize {
        let Some(mask) = self.slot_mask(slot) else {
            return 0;
        };
        let limit = if self.vocab_size > 0 {
            logits.len().min(self.vocab_size)
        } else {
            logits.len()
        };
        let mut masked = 0usize;
        for (tok_id, logit) in logits.iter_mut().take(limit).enumerate() {
            let allowed = mask
                .get(tok_id / 32)
                .is_some_and(|&word| ((word >> (tok_id % 32)) & 1) != 0);
            if !allowed {
                *logit = f32::NEG_INFINITY;
                masked += 1;
            }
        }
        masked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grammar_mask_hook_and_seq_spec_meta_behave_as_specified() {
        let meta = SeqSpecMeta::default();
        assert!(!meta.mtp_ready);
        assert_eq!(meta.mtp_prefix_next, None);

        let mut hook = GrammarMaskHook::new(64, 2);
        assert!(!hook.has_any_mask());
        assert_eq!(GrammarMaskHook::words_for_vocab(64), 2);
        assert_eq!(GrammarMaskHook::words_for_vocab(65), 3);

        // Allow only tokens 0, 2, 33 in slot 0.
        let mask: Arc<[u32]> = Arc::from(vec![(1u32 << 0) | (1u32 << 2), 1u32 << 1]);
        hook.set_slot_mask(0, Some(mask));
        assert!(hook.has_any_mask());
        assert!(hook.is_token_allowed(0, 0));
        assert!(!hook.is_token_allowed(0, 1));
        assert!(hook.is_token_allowed(0, 2));
        assert!(hook.is_token_allowed(0, 33));
        assert!(!hook.is_token_allowed(0, 64));
        assert!(hook.is_token_allowed(1, 1));

        let mut logits = vec![1.0f32; 64];
        let masked = hook.apply_to_logits(0, &mut logits);
        assert_eq!(masked, 61);
        assert_eq!(logits[0], 1.0);
        assert_eq!(logits[1], f32::NEG_INFINITY);
        assert_eq!(logits[2], 1.0);
        assert_eq!(logits[33], 1.0);
        assert_eq!(hook.apply_to_logits(1, &mut logits), 0);

        // Truncated bitmask must fail-closed on missing words.
        hook.set_slot_mask(1, Some(Arc::from(vec![1u32 << 0])));
        assert!(hook.is_token_allowed(1, 0));
        assert!(!hook.is_token_allowed(1, 32));
        let mut trunc_logits = vec![1.0f32; 64];
        assert_eq!(hook.apply_to_logits(1, &mut trunc_logits), 63);
        assert_eq!(trunc_logits[0], 1.0);
        assert_eq!(trunc_logits[32], f32::NEG_INFINITY);
    }

    #[test]
    fn media_input_and_mrope_position_delta_defaults() {
        let vb = VisionBatch::default();
        assert_eq!(vb.mrope_position_delta, 0);
        let step = SequenceStep::default();
        assert_eq!(step.mrope_position_delta, 0);

        let img = DecodedImage {
            width: 2,
            height: 2,
            rgb_bytes: vec![0u8; 12],
            content_hash: [1u8; 32],
        };
        let vid = DecodedVideo {
            frames: vec![img.clone()],
            timestamps_sec: vec![0.0],
            fps: 2.0,
            content_hash: [2u8; 32],
        };
        let items = [MediaInput::Image(img), MediaInput::Video(vid)];
        assert!(matches!(items[0], MediaInput::Image(_)));
        assert!(matches!(items[1], MediaInput::Video(_)));
    }
}
