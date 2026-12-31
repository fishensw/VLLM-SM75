//! Configuration, architecture constants, TP/DCP sharding layout, and pure zero-overhead
//! helpers for 64-layer `Qwen3.8-27B` (48 GDN + 16 Full Causal Paged Attention + Dense MLP).

use crate::common::gemm::int8_scratch_chunk_rows;
use crate::common::graph_io::compute_block_table_upload_span;
use crate::common::sampling::{
    apply_grammar_mask_f16_shard, build_token_logprob_entry_from_slice, enforce_grammar_token,
    verify_draft_rows,
};
use crate::common::vision_mrope::{
    build_step_mrope_3d_positions, collect_vision_scatter_ops, vision_stage_chunk_rows,
    VISION_STAGE_MAX_BYTES,
};
use sm75_core::{
    GrammarMaskHook, Result, SeqId, Sm75Config, Sm75Error, StepPlan, TokenLogprobEntry,
};

/// Exact auxiliary hidden-state tap layers for 64-layer `Qwen3.8-27B`
/// consumed by both `DFlash2-7` and `DSpark-7`.
pub const QWEN38_AUX_TARGET_LAYERS: [u32; 5] = [5, 19, 33, 47, 61];

pub const QWEN38_NUM_LAYERS: usize = 64;
pub const QWEN38_HIDDEN_SIZE: usize = 5120;
pub const QWEN38_INTERMEDIATE_SIZE: usize = 17_408;
pub const QWEN38_NUM_Q_HEADS: usize = 24;
pub const QWEN38_NUM_KV_HEADS: usize = 4;
pub const QWEN38_HEAD_DIM: usize = 256;
pub const QWEN38_GDN_Q_HEADS: usize = 16;
pub const QWEN38_GDN_V_HEADS: usize = 48;
pub const QWEN38_GDN_HEAD_DIM: usize = 128;
pub const QWEN38_VOCAB_SIZE: usize = 248_320;
pub const QWEN38_MAX_POS: usize = 262_144;
pub const QWEN38_PAGE_SIZE: usize = 16;
pub const QWEN38_DEFAULT_ROTARY_DIM: i32 = 64;
pub const QWEN38_DEFAULT_ROPE_THETA: f32 = 10_000_000.0;
pub const QWEN38_DEFAULT_RMS_EPS: f32 = 1e-6;

/// Contract C-203: Hard cap on per-slice device staging allocation for multi-image vision H2D
/// scatter and DeepStack injection (`<= 32 MiB`).
pub const Q38_VISION_STAGE_MAX_BYTES: usize = VISION_STAGE_MAX_BYTES;

/// Default bounded Pool3 GDN checkpoint slot cap on Qwen3.8 (`8` slots ~= `294 MiB` on TP4,
/// pre-deducted from `kv_budget` before KV allocation to eliminate runtime OOM).
pub const DEFAULT_QWEN38_POOL3_MAX_SLOTS: usize = 8;

/// Default bounded Host-RAM spill cap per GPU rank for evicted Pool3 GDN checkpoints
/// (`32` snapshots; backed by lazy-pinned `sm75_kvcache::HostStateSlab`, override via
/// `SM75_POOL3_MAX_HOST_SPILL_SLOTS`).
pub const DEFAULT_QWEN38_POOL3_MAX_HOST_SPILL_SLOTS: usize = 32;

/// Blocks packed per V5 SSD super-blob in layer-major order (64x fewer blobs/syscalls at long ctx).
pub const QWEN38_V5_BLOCKS_PER_BLOB: usize = 64;

pub(crate) const Q38_MAX_DECODE_GRAPH_TOKENS: usize = 64;
pub(crate) const Q38_MAX_DECODE_GRAPH_SEQS: usize = 64;
pub(crate) const Q38_TILED_KV_CHUNK: usize = 4096; // 64 splits * 4096 = 262,144 exact!
pub(crate) const Q38_TILED_Q_CHUNK: usize = 32;
pub(crate) const Q38_MAX_GPU_PENALTY_LEN: usize = 1024;
pub(crate) const Q38_STOCHASTIC_EXTRACT_K: usize = 64;
/// Static INT8 activation quantization scratch cap (`<= 25 MiB/GPU`, fitting full `M=5120 x K=5120`
/// prefill batches in a single pass, F06).
pub(crate) const Q38_INT8_ACT_SCRATCH_MAX_ELEMS: usize = 25 * 1024 * 1024;
/// Maximum `StaticArena` index-buffer budget reserved for single-shot WMMA inside Decode CUDA Graphs.
pub(crate) const Q38_MAX_DECODE_GRAPH_IDX_BYTES: usize = 64 * 1024 * 1024;
/// Sentinel bias for encoding a GPU Pool 3 checkpoint slot (`state_slot = -2 - ckpt_slot`).
pub(crate) const Q38_POOL3_CKPT_STATE_SLOT_BIAS: i32 = -2;

/// Parsed runtime hyperparameters for `Qwen3.8-27B` (`config.json`).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen38Config {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub gdn_q_heads: usize,
    pub gdn_v_heads: usize,
    pub gdn_head_dim: usize,
    pub rotary_dim: i32,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    /// `false` (default for Qwen3.5/Qwen3.8): SiLU GDN output gate (`GATE_SILU = true`).
    /// `true`: Sigmoid GDN output gate (`GATE_SILU = false`).
    pub gdn_gate_sigmoid: bool,
    pub full_attn_interval: usize,
}

/// Backward-compatible alias for [`Qwen38Config`].
pub type Qwen35Config = Qwen38Config;
pub(crate) type Qwen38RuntimeMeta = Qwen38Config;

impl Default for Qwen38Config {
    fn default() -> Self {
        Self {
            num_layers: QWEN38_NUM_LAYERS,
            hidden_size: QWEN38_HIDDEN_SIZE,
            intermediate_size: QWEN38_INTERMEDIATE_SIZE,
            num_q_heads: QWEN38_NUM_Q_HEADS,
            num_kv_heads: QWEN38_NUM_KV_HEADS,
            head_dim: QWEN38_HEAD_DIM,
            gdn_q_heads: QWEN38_GDN_Q_HEADS,
            gdn_v_heads: QWEN38_GDN_V_HEADS,
            gdn_head_dim: QWEN38_GDN_HEAD_DIM,
            rotary_dim: QWEN38_DEFAULT_ROTARY_DIM,
            rope_theta: QWEN38_DEFAULT_ROPE_THETA,
            rms_norm_eps: QWEN38_DEFAULT_RMS_EPS,
            gdn_gate_sigmoid: false, // Qwen3.5/Qwen3.8 default GDN output gate is SiLU
            full_attn_interval: 4,
        }
    }
}

impl Qwen38Config {
    pub fn from_config_json(raw: Option<&str>) -> Self {
        let mut meta = Self::default();
        let Some(text) = raw else {
            return meta;
        };
        let Ok(root) = serde_json::from_str::<serde_json::Value>(text) else {
            return meta;
        };
        let tc = root.get("text_config").unwrap_or(&root);
        let u_get = |k: &str| -> Option<usize> { tc.get(k)?.as_u64().map(|v| v as usize) };
        let f_get = |k: &str| -> Option<f32> { tc.get(k)?.as_f64().map(|v| v as f32) };

        if let Some(v) = u_get("num_hidden_layers") {
            if v > 0 {
                meta.num_layers = v;
            }
        }
        if let Some(v) = u_get("hidden_size") {
            if v > 0 {
                meta.hidden_size = v;
            }
        }
        if let Some(v) = u_get("intermediate_size") {
            if v > 0 {
                meta.intermediate_size = v;
            }
        }
        if let Some(v) = u_get("num_attention_heads") {
            if v > 0 {
                meta.num_q_heads = v;
            }
        }
        if let Some(v) = u_get("num_key_value_heads") {
            if v > 0 {
                meta.num_kv_heads = v;
            }
        }
        if let Some(v) = u_get("head_dim") {
            if v > 0 {
                meta.head_dim = v;
            }
        }
        if let Some(v) = u_get("linear_num_key_heads") {
            if v > 0 {
                meta.gdn_q_heads = v;
            }
        }
        if let Some(v) = u_get("linear_num_value_heads") {
            if v > 0 {
                meta.gdn_v_heads = v;
            }
        }
        if let Some(v) = u_get("linear_value_head_dim").or_else(|| u_get("linear_key_head_dim")) {
            if v > 0 {
                meta.gdn_head_dim = v;
            }
        }
        let rp_f_get = |k: &str| -> Option<f32> {
            tc.get("rope_parameters")
                .and_then(|rp| rp.get(k))
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
        };
        if let Some(v) = f_get("rope_theta").or_else(|| rp_f_get("rope_theta")) {
            if v > 0.0 {
                meta.rope_theta = v;
            }
        }
        if let Some(v) = f_get("rms_norm_eps") {
            if v > 0.0 {
                meta.rms_norm_eps = v;
            }
        }
        if let Some(pf) =
            f_get("partial_rotary_factor").or_else(|| rp_f_get("partial_rotary_factor"))
        {
            if pf > 0.0 && pf <= 1.0 {
                let rd = ((meta.head_dim as f32) * pf).round() as i32;
                if rd > 0 && rd % 2 == 0 {
                    meta.rotary_dim = rd;
                }
            }
        }
        if let Some(v) = u_get("full_attention_interval") {
            if v > 0 {
                meta.full_attn_interval = v;
            }
        }
        if let Some(gt) = tc
            .get("output_gate_type")
            .or_else(|| tc.get("linear_output_gate_type"))
            .and_then(|v| v.as_str())
        {
            meta.gdn_gate_sigmoid = gt.eq_ignore_ascii_case("sigmoid");
        }
        meta
    }

    #[inline(always)]
    pub fn is_full_attn(&self, layer_idx: usize) -> bool {
        (layer_idx + 1) % self.full_attn_interval == 0
    }
}

/// Pure sharding calculator for `Qwen3.8-27B` across `TP in {1, 2, 4, 8}` and `DCP in {1, 2, 4}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen38TpShardLayout {
    pub dcp: usize,
    pub dcp_rank: usize,
    pub head_tp: usize,
    pub q_local: usize,
    pub kv_local: usize,
    pub kv_rank: usize,
    pub gdn_q_local: usize,
    pub gdn_v_local: usize,
    pub gdn_conv_ch: usize,
    pub inter_start: usize,
    pub inter_local: usize,
    pub vocab_offset: usize,
    pub vocab_end: usize,
    pub vocab_local: usize,
}

pub fn compute_qwen38_tp_shard_layout(
    rank: usize,
    tp: usize,
    dcp: usize,
    vocab_size: usize,
) -> Result<Qwen38TpShardLayout> {
    if tp == 0 || !matches!(tp, 1 | 2 | 4 | 8) {
        return Err(Sm75Error::InvalidConfig(format!(
            "Qwen38FullGpuRunner supports TP in {{1,2,4,8}}, got TP={tp}"
        )));
    }
    let dcp = dcp.max(1);
    if !matches!(dcp, 1 | 2 | 4) || dcp > tp || (tp % dcp) != 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "Qwen38FullGpuRunner supports DCP in {{1,2,4}} dividing TP={tp}, got DCP={dcp}"
        )));
    }
    let head_tp = (tp / dcp).max(1);
    let q_local = QWEN38_NUM_Q_HEADS / tp;
    let kv_local = (QWEN38_NUM_KV_HEADS / head_tp).max(1);
    let dcp_group = rank / dcp;
    let kv_rank = if head_tp <= QWEN38_NUM_KV_HEADS {
        dcp_group % head_tp
    } else {
        (dcp_group * QWEN38_NUM_KV_HEADS) / head_tp
    };
    let dcp_rank = rank % dcp;
    let gdn_q_local = QWEN38_GDN_Q_HEADS / tp;
    let gdn_v_local = QWEN38_GDN_V_HEADS / tp;
    let gdn_conv_ch = (2 * gdn_q_local + gdn_v_local) * QWEN38_GDN_HEAD_DIM;
    let inter_local = QWEN38_INTERMEDIATE_SIZE / tp;
    let inter_start = rank * inter_local;
    let vocab_offset = (vocab_size * rank) / tp;
    let vocab_end = (vocab_size * (rank + 1)) / tp;
    let vocab_local = vocab_end - vocab_offset;
    Ok(Qwen38TpShardLayout {
        dcp,
        dcp_rank,
        head_tp,
        q_local,
        kv_local,
        kv_rank,
        gdn_q_local,
        gdn_v_local,
        gdn_conv_ch,
        inter_start,
        inter_local,
        vocab_offset,
        vocab_end,
        vocab_local,
    })
}

/// PR #22 fast path: FA2 addresses rows by batch index. A contiguous non-negative slice is
/// already dense, including a single sequence occupying a nonzero persistent state slot.
/// Uses `usize::try_from` + `checked_add` to reject negative or overflowing entries.
#[inline(always)]
pub(crate) fn q38_dense_table_start(slots: &[i32]) -> Option<usize> {
    let first = usize::try_from(*slots.first()?).ok()?;
    slots
        .iter()
        .enumerate()
        .all(|(i, &s)| usize::try_from(s).ok() == first.checked_add(i))
        .then_some(first)
}

/// Logical KV page size across a DCP group (`16 * dcp`: 16 for DCP1, 32 for DCP2, 64 for DCP4).
/// Matches `KvCacheManager::logical_page_size()` with strict 1:1 `seq.block_table` indexing.
#[inline(always)]
pub(crate) fn q38_logical_page_size(dcp: usize) -> usize {
    QWEN38_PAGE_SIZE * dcp.max(1)
}

/// Compute DCP-interleaved KV physical slot (`cp_interleave = 1`): logical token `pos` stores on
/// rank `pos % dcp == dcp_rank` at `local_pos = pos / dcp` (`block_table[local_blk] * 16 + off`),
/// where `local_blk == pos / (16 * dcp)`, else returns `-1` so `sm75_qsa_kv_quant_store` skips write.
#[inline(always)]
pub(crate) fn compute_q38_dcp_slot(
    dcp: usize,
    dcp_rank: usize,
    block_table: &[i32],
    pos: i32,
    global_slot: i64,
) -> i64 {
    if pos < 0 {
        return -1;
    }
    if dcp <= 1 {
        return global_slot;
    }
    let u_pos = pos as usize;
    if u_pos % dcp != dcp_rank {
        return -1;
    }
    let local_pos = u_pos / dcp;
    let local_blk = local_pos / QWEN38_PAGE_SIZE;
    let local_off = local_pos % QWEN38_PAGE_SIZE;
    match block_table.get(local_blk).copied() {
        Some(phys) if phys >= 0 => {
            (phys as i64) * (QWEN38_PAGE_SIZE as i64) + (local_off as i64)
        }
        _ => -1,
    }
}

/// Number of causal tokens in `0..=pos` residing on this DCP rank (`p % dcp == dcp_rank`),
/// stored contiguously at local KV indices `0..local_vis_len`.
#[inline(always)]
pub(crate) fn compute_q38_dcp_local_vis_len(pos: i32, dcp: usize, dcp_rank: usize) -> i32 {
    if pos < 0 {
        return 0;
    }
    if dcp <= 1 {
        return pos + 1;
    }
    let u_pos = pos as usize;
    if u_pos < dcp_rank {
        0
    } else {
        ((u_pos - dcp_rank) / dcp + 1) as i32
    }
}

/// Decide whether `forward_step` should restore a committed Pool3 checkpoint into `slot`
/// (fallback path when `execute_pool3_ops(Restore)` has not already switched `slot_owner`).
#[inline(always)]
pub(crate) fn q38_should_restore_pool3_in_forward_step(
    slot_owner: Option<SeqId>,
    seq_id: SeqId,
    start_pos: u32,
    ckpt_slot: i32,
    ckpt_offset: i32,
    has_committed_at_start: bool,
) -> bool {
    start_pos > 0
        && ckpt_slot >= 0
        && slot_owner != Some(seq_id)
        && (ckpt_offset <= 0 || ckpt_offset == start_pos as i32)
        && has_committed_at_start
}

/// Contract C-401: Decode `T1A-H3`'s negative Pool 3 checkpoint sentinel (`state_slot <= -2` ->
/// `ckpt_slot = (-2 - state_slot) as usize`); returns `None` for live slots (`>= 0`) and `-1`.
#[inline(always)]
pub(crate) fn decode_pool3_ckpt_state_slot(state_slot: i32) -> Option<usize> {
    if state_slot <= Q38_POOL3_CKPT_STATE_SLOT_BIAS {
        let cs = (Q38_POOL3_CKPT_STATE_SLOT_BIAS as i64) - (state_slot as i64);
        usize::try_from(cs).ok()
    } else {
        None
    }
}

/// Resolve the maximum per-rank local KV context served inside Decode CUDA Graphs (closes Drift D8:
/// lifts Qwen3.8's legacy `4096` DCP1 ceiling up to `262,144` / `1,048,576`, clamped to KV pool
/// capacity and `effective_tuning.max_auto_decode_graph_ctx`).
#[inline]
pub(crate) fn resolve_q38_max_decode_graph_ctx(
    config: &Sm75Config,
    num_kv_blocks: usize,
    dcp: usize,
) -> usize {
    let pool_local_tokens = num_kv_blocks
        .saturating_mul(QWEN38_PAGE_SIZE)
        .max(256);
    let model_cap_local = if config.max_model_len > 0 {
        (config.max_model_len as usize)
            .div_ceil(dcp.max(1))
            .clamp(256, 1_048_576)
    } else {
        QWEN38_MAX_POS.div_ceil(dcp.max(1))
    };
    let tuning_cap_global = config
        .effective_tuning
        .as_ref()
        .map(|e| e.max_auto_decode_graph_ctx as usize)
        .filter(|&v| v > 0)
        .unwrap_or(1_048_576);
    let tuning_cap_local = tuning_cap_global.div_ceil(dcp.max(1)).max(256);
    pool_local_tokens
        .min(model_cap_local)
        .min(tuning_cap_local)
        .clamp(256, 1_048_576)
}

/// Resolve bounded Pool3 Host-RAM spill cap (`SM75_POOL3_MAX_HOST_SPILL_SLOTS`, default `32`).
#[inline]
pub(crate) fn resolve_q38_pool3_max_host_spill_slots() -> usize {
    match std::env::var("SM75_POOL3_MAX_HOST_SPILL_SLOTS") {
        Ok(v) => v
            .trim()
            .parse::<usize>()
            .unwrap_or(DEFAULT_QWEN38_POOL3_MAX_HOST_SPILL_SLOTS),
        Err(_) => DEFAULT_QWEN38_POOL3_MAX_HOST_SPILL_SLOTS,
    }
}

/// Compute 64-row-aligned INT8 scratch chunk size `chunk_m` delegating to `common::gemm`.
#[inline(always)]
pub(crate) fn q38_int8_chunk_rows(cap_elems: usize, k: usize) -> usize {
    int8_scratch_chunk_rows(cap_elems, k)
}

/// Apply `GrammarMaskHook` to one local FP16 vocab shard via `common::sampling`.
#[inline(always)]
pub(crate) fn q38_apply_grammar_mask_f16_shard(
    hook: &GrammarMaskHook,
    slot: usize,
    vocab_offset: usize,
    logits_f16: &mut [u16],
) -> usize {
    apply_grammar_mask_f16_shard(hook, slot, vocab_offset, logits_f16)
}

/// Enforce `GrammarMaskHook` on a sampled/greedy token via `common::sampling`.
#[inline(always)]
pub(crate) fn q38_enforce_grammar_token(
    hook: &GrammarMaskHook,
    slot: usize,
    pred: u32,
    vocab_size: u32,
) -> u32 {
    enforce_grammar_token(hook, slot, pred, vocab_size)
}

/// Compute minimal delta `[start_blk, end_blk)` block-table upload span via `common::graph_io`.
#[inline(always)]
pub(crate) fn q38_compute_block_table_upload_span(
    block_table: &[i32],
    cached_row: &[i32],
    uploaded_len: usize,
    max_blocks_per_seq: usize,
) -> Option<(usize, usize)> {
    let fill_n = block_table.len().min(max_blocks_per_seq);
    if fill_n == 0 {
        return None;
    }
    let (s, e) = compute_block_table_upload_span(block_table, cached_row, fill_n, uploaded_len);
    if e > s {
        Some((s, e))
    } else {
        None
    }
}

/// Compute bounded visual-token rows per H2D staging slice (`<= 32 MiB`) via `common::vision_mrope`.
#[inline(always)]
pub(crate) fn q38_vision_stage_chunk_rows(
    row_bytes: usize,
    extra_bytes_per_row: usize,
    avail_bytes: usize,
) -> usize {
    vision_stage_chunk_rows(row_bytes, extra_bytes_per_row, avail_bytes)
}

/// Collect chunk-relative `(vis_row, global_tok_pos)` pairs via `common::vision_mrope`.
#[inline(always)]
pub(crate) fn q38_collect_vision_scatter_ops(
    plan: &StepPlan,
    h_cu_seqlens: &[i32],
    total_tokens: usize,
) -> Vec<(usize, i32)> {
    collect_vision_scatter_ops(plan, h_cu_seqlens, total_tokens)
}

/// Assemble step-level `[3 * total_tokens]` flattened 3D MRoPE coordinates via `common::vision_mrope`.
#[inline(always)]
pub(crate) fn q38_build_step_mrope_3d_positions(
    plan: &StepPlan,
    h_pos: &[i32],
    row_offsets: &[usize],
) -> Result<Option<Vec<i32>>> {
    build_step_mrope_3d_positions(plan, h_pos, row_offsets)
}

/// Pure speculative draft verification delegating to `common::sampling::verify_draft_rows`.
#[inline(always)]
pub(crate) fn q38_verify_draft_rows(
    row_preds: &[u32],
    draft_tokens: &[u32],
) -> (Vec<u32>, usize, u32, usize) {
    verify_draft_rows(row_preds, draft_tokens)
}

/// Build strictly finite JSON-safe `TokenLogprobEntry` delegating to `common::sampling`.
#[inline(always)]
pub(crate) fn q38_build_token_logprob_entry(
    chosen_token: u32,
    merged_ids: &[u32],
    merged_vals: &[f32],
    global_log_z: f32,
    top_n: usize,
) -> TokenLogprobEntry {
    build_token_logprob_entry_from_slice(chosen_token, merged_ids, merged_vals, global_log_z, top_n)
}
