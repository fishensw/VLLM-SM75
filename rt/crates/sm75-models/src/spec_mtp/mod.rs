//! Real GPU `Qwen4MtpGpuDrafter` (Native MTP4 `mtp.*` 31 BF16 -> FP16 tensors from
//! `RadixArk/Qwen4-35B-A3B-NVFP4`):
//!
//! - Loads all 31 BF16 -> FP16 tensors: `pre_fc_norm_embedding`, `fc_embedding` (replicated),
//!   `pre_fc_norm_hidden`, `fc_hidden` (replicated), `layers.0.{attn_hyper_connection,
//!   mlp_hyper_connection, self_attn, mlp.{gate, shared_expert, shared_expert_gate, experts}}`,
//!   and `hyper_connection_mixer` (`use_combine = false`, drops `block_inject_weight`).
//! - Shards `mlp.experts.{gate_up_proj, down_proj}` across EP4 (64 BF16 -> FP16 experts/rank =
//!   384 MiB/rank) and executes active local experts directly via cuBLAS FP16 GEMM (exact BF16 ->
//!   FP16 precision, zero Humming repack).
//! - Maintains a compact 1-layer paged FP16 QSA KV ring (`<= 2048` tokens/seq, `< 64 MiB/rank`)
//!   executed via SM75 WMMA `sm75_qsa_paged_wmma` with fused `sigmoid(output_gate)`.

mod exec;
mod supergraph;
mod weights;

use self::supergraph::Mtp4SuperGraphState;
use self::weights::{MtpHcBlockWeights, MtpMoeWeights, MtpQsaWeights};
use crate::spec_gpu::{DeviceChainVerifyState, HotVocabNvfp4Head};
use sm75_core::LmHeadQuantMode;
use sm75_cuda::DeviceBuffer;

const MTP_HIDDEN_SIZE: usize = 2048;
const MTP_HC_COUNT: usize = 4;
const MTP_HC_HIDDEN: usize = MTP_HIDDEN_SIZE * MTP_HC_COUNT; // 8192
const MTP_HC_LOWRANK: usize = 256;
const MTP_QSA_HEAD_DIM: usize = 256;
const MTP_QSA_PAGE_SIZE: usize = 16;
const MTP_QSA_ROTARY_DIM: i32 = 64;
const MTP_ROPE_THETA: f32 = 10_000_000.0;
const MTP_RMS_EPS: f32 = 1e-6;
const MTP_MAX_KV_BYTES_PER_RANK: usize = 64 * 1024 * 1024;
const MTP_DEFAULT_PAGES_PER_SEQ: usize = 128; // 128 * 16 = 2048 tokens/seq
const MTP_PREFILL_CHUNK: usize = 512;
const MTP_SUPERGRAPH_MAX_BATCH: usize = 8;

#[inline]
fn env_mtp_graph_disabled() -> bool {
    std::env::var("SM75_MTP_DISABLE_GRAPH")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

/// Deterministic `lm_head` dispatch routing selector for `Qwen4MtpGpuDrafter`
/// (prevents ever feeding INT8 `qweight_flat` into FP16 cuBLAS).
#[inline]
pub(crate) fn select_mtp4_lm_head_dispatch_kind(
    int8_mode: Option<LmHeadQuantMode>,
    batch_size: usize,
) -> &'static str {
    match int8_mode {
        Some(LmHeadQuantMode::W8A16 | LmHeadQuantMode::Fp16) => "w8a16",
        Some(LmHeadQuantMode::Int8Group128) => {
            if batch_size <= 8 {
                "w8a16"
            } else {
                "w8a8"
            }
        }
        None => "fp16",
    }
}


/// Real GPU worker-colocated `Qwen4-35B-A3B` Native MTP4 speculative drafter.
pub struct Qwen4MtpGpuDrafter {
    num_spec_tokens: usize,
    hidden_size: usize,
    hc_count: usize,
    hc_hidden: usize,
    hc_lowrank: usize,
    qsa_q_heads: usize,
    qsa_kv_heads: usize,
    max_seq_slots: usize,
    pages_per_seq: usize,
    window_tokens: usize,
    total_kv_blocks: usize,
    // GPU weights (31 BF16 -> FP16 tensors)
    pre_fc_norm_embedding: DeviceBuffer, // FP16 [H]
    fc_embedding: DeviceBuffer,          // FP16 [H, H] (replicated)
    pre_fc_norm_hidden: DeviceBuffer,    // FP16 [hc_H]
    fc_hidden: DeviceBuffer,             // FP16 [H, H] (replicated)
    attn_hc: MtpHcBlockWeights,
    self_attn: MtpQsaWeights,
    mlp_hc: MtpHcBlockWeights,
    moe: MtpMoeWeights,
    final_hc_mixer: MtpHcBlockWeights,
    // Compact 1-layer paged FP16 QSA KV pool (< 64 MiB/rank)
    k_cache: DeviceBuffer, // FP16 [total_kv_blocks, 16, kv_h, 256]
    v_cache: DeviceBuffer, // FP16 [total_kv_blocks, 16, kv_h, 256]
    // Scratch locks for optional W8A8 lm_head_int8 (`batch_size > 8`)
    num_sms: u32,
    humming_locks: DeviceBuffer,
    // Per-slot KV ring & `#1994` offset-successor prefill seam state
    mtp_kv_lens: Vec<u32>,
    mtp_ring_pos: Vec<u32>,
    mtp_last_base_len: Vec<u32>,
    mtp_last_base_ring: Vec<u32>,
    mtp_has_pending_drafts: Vec<bool>,
    mtp_last_pos: Vec<u32>,
    mtp_prefilled_up_to_pos: Vec<u32>,
    mtp_pending_seam_hidden: DeviceBuffer, // FP16 [max_seq_slots, hc_hidden]
    mtp_has_pending_seam: Vec<bool>,
    mtp_pending_seam_pos: Vec<u32>,
    supergraph: Mtp4SuperGraphState,
    hot_vocab_head: Option<HotVocabNvfp4Head>,
    weights_vram_bytes: u64,
}

impl std::fmt::Debug for Qwen4MtpGpuDrafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4MtpGpuDrafter")
            .field("num_spec_tokens", &self.num_spec_tokens)
            .field("hidden_size", &self.hidden_size)
            .field("qsa_q_heads", &self.qsa_q_heads)
            .field("qsa_kv_heads", &self.qsa_kv_heads)
            .field("moe_expert_start", &self.moe.expert_start)
            .field("moe_num_local_experts", &self.moe.num_local_experts)
            .field("moe_local_inter", &self.moe.local_inter)
            .field("window_tokens", &self.window_tokens)
            .field("max_seq_slots", &self.max_seq_slots)
            .field("has_indexer_in_ckpt", &self.self_attn.has_indexer_in_ckpt)
            .field("weights_vram_mib", &(self.weights_vram_bytes / (1024 * 1024)))
            .finish()
    }
}

impl Qwen4MtpGpuDrafter {
    #[inline]
    pub fn num_spec_tokens(&self) -> usize {
        self.num_spec_tokens
    }

    #[inline]
    pub fn weights_vram_bytes(&self) -> u64 {
        self.weights_vram_bytes
    }

    #[inline]
    pub fn supergraph_enabled(&self) -> bool {
        self.supergraph.enabled
    }

    #[inline]
    pub fn device_chain_state(&self) -> &DeviceChainVerifyState {
        &self.supergraph.device_chain
    }

    #[inline]
    pub fn shared_workspace_bytes(&self) -> u64 {
        self.supergraph.vram_bytes()
    }

    #[inline]
    pub fn last_device_draft_tokens_ptr(&self) -> (*const i32, usize, usize) {
        self.supergraph.device_chain.last_device_draft_tokens_ptr()
    }

    pub fn set_hot_vocab_head(&mut self, head: Option<HotVocabNvfp4Head>) {
        self.hot_vocab_head = head;
    }

    pub fn reset_seq_slot(&mut self, seq_slot: u32) {
        let idx = seq_slot as usize;
        if idx < self.mtp_kv_lens.len() {
            self.mtp_kv_lens[idx] = 0;
            self.mtp_ring_pos[idx] = 0;
            self.mtp_last_base_len[idx] = 0;
            self.mtp_last_base_ring[idx] = 0;
            self.mtp_has_pending_drafts[idx] = false;
            self.mtp_last_pos[idx] = 0;
            self.mtp_prefilled_up_to_pos[idx] = 0;
            self.mtp_has_pending_seam[idx] = false;
            self.mtp_pending_seam_pos[idx] = 0;
        }
        self.supergraph.device_chain.reset();
    }
}

#[cfg(test)]
mod tests;
