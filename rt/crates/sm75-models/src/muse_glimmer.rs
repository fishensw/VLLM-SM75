//! Native SM75 52-layer `MuseGlimmerGpuRunner` and mock reference `MuseGlimmerModel`
//! for `Muse-Glimmer-1.5-30B-NVFP4` (Contract C-006).
//!
//! Strictly reproduces all 7 hidden mathematical invariants:
//! 1. ModelOpt NVFP4 `embed_tokens` (`model.language_model.embed_tokens.{weight,weight_scale,weight_scale_2}`)
//!    with fused unit `embed_norm(gamma=1.0, eps=1e-5)` on pure text (or post-vision scatter before `embed_norm`).
//! 2. DFlash-2 residual stream capture **before** `input_layernorm` at layers `{1, 13, 25, 37, 49}`
//!    into contiguous `[T, 5, 6656]` FP16 layout.
//! 3. All 4 intra-layer RMSNorms carry Gemma `+1.0` offset (`input_layernorm` & `pre_feedforward_layernorm`
//!    with `eps=1e-5`; `post_attention_layernorm` & `post_feedforward_layernorm` with `post_norm_eps=1e-8`).
//! 4. Fused `[Q, K, V, Gate]` ModelOpt NVFP4 1x16 projection (`TP1=8704, TP2=4352, TP4=2304, TP8=1280`)
//!    with deterministic KV-head replication (`kv_head_idx = rank / (tp / 2).max(1)`).
//! 5. Parameterless QK-Norm (`qk_scale_factor=3.87`, `eps=1e-5`) + selective RoPE/NoPE + hybrid KV cache:
//!    39 SWA layers (`l % 4 != 3`, RoPE `theta=500000.0`, Pool 1A fixed FP16 SWA-2048 ring, `window_left=2047`)
//!    and 13 Global layers (`l % 4 == 3`, strict NoPE, Pool 1B paged `FP16`/`FP8`/`NVFP4_UNIT_1X16`, `window_left=-1`).
//! 6. Strided sigmoid attention gate + Row-Parallel `o_proj` / SwiGLU MLP (`TP8 down_proj K=2496` exact `bk=64`)
//!    + 100% lossless FP16 inter-GPU collectives (4-in-1 fused `p2p_ar_postnorm_res_prenorm_fp16` on TP>1 decode
//!    `T <= 16`; `p2p_tp4_direct_rs_push4_fp16` / `p2p_hier_pix_node_ar_fp16` / NCCL FP16 on prefill; ZERO FP8/INT8 AR).
//! 7. Final `model.language_model.norm.weight` is **plain RMSNorm (`NO +1.0`!)** (`eps=1e-5`) -> 64-aligned
//!    vocab-sharded NVFP4 `lm_head` -> `softcap_logits_fp32(0.19611613513818404, 20.0)` -> TP sampling.

use crate::context::{
    mock_layer_aux_hidden, mock_predict_next_token, splitmix64, LayerExecRecord,
    ModelExecutionContext, P2pScratchBuffers, StepExecTrace, TpSyncState,
};
use crate::qwen4_full::sample_from_candidates;
use crate::spec_dflash2::{
    MuseRollbackPlan, MuseSeqRollbackSpec, Qwen4DFlash2GpuDrafter, SharedTargetNvfp4Embed,
};
use crate::spec_gpu::{SharedTargetLmHead, SpecRuntimeRefs};
use rayon::prelude::*;
use sm75_aot_sys::types::{
    sm75_fa2_d128_decode_scratch_bytes_56sm, SM75_FA2_D128_MAX_SPLITS_56SM,
    SM75_FA2_D128_NVFP4_ROW_BYTES,
};
use sm75_aot_sys::{
    Sm75AotLibrary, Sm75HummingGemmArgs, Sm75HummingGemmKind, Sm75HummingRepackArgs,
    Sm75HummingWeightDType, SM75_AOT_ABI_VERSION, SM75_ERR_UNSUPPORTED,
};
use sm75_core::{
    DecodedImage, DenseQuantMode, ForwardOutput, GrammarMaskHook, KvBlockDmaOp, KvCacheDType,
    KvDmaDirection, KvPoolKind, LmHeadQuantMode, ModelArch, ModelForward, ModelGeometry,
    PackCacheStatus, ParallelTopology, Result, SequenceStep, Sm75Config, Sm75Error, SpecMode,
    StepPlan, TokenLogprobEntry, VisionBatch, VisionEncoder, DEFAULT_INT8_SQNR_MIN_DB,
    MAX_MUSE_SWA_RING_SLOTS, MUSE_SWA_RING_CAP,
};
use sm75_cuda::p2p::{
    has_pcie_switch_full_mesh, select_prefill_fp16_ar_route_v2, HostPinnedAllReduceState,
    P2pDmaMode, PrefillCollectiveRoute,
};
use sm75_cuda::{
    is_thread_local_capture_active, CublasHandle, CudaBackend, CudaEvent, CudaRuntime, CudaStream,
    DeviceBuffer, NcclComm, PinnedBuffer, StaticArena,
};
use sm75_kvcache::{
    sha256_hex, AdmitOutcome, AlignedBuf, BlobRef, DedupRegistry, DiskCheckpointManifest,
    KvCacheManager, KvReplicaGroup, ModelPayloadManifest, MuseGlimmerPayloadManifest,
    OwnedBlobRead, StreamBatchTelemetry, Terminal, TicketId, TicketState, V5DiskPrefixStore,
    V5WriteCoordinator,
};
use sm75_loader::{
    bf16_bits_to_f32, compute_model_pack_key, f16_bits_to_f32, f32_to_f16_bits_clamped,
    fp8_e4m3fn_to_f32, pack_cache_miss_status,
    transform_humming_nvfp4_weight_scale, CheckpointKind, ModelPackSpec, RealCheckpointInspector,
    SafeDType,
};
use sm75_vision::{
    parse_muse_vision_mode_env, MuseDenseWeight, MuseMxfp8Weight, MuseNvfp4Weight,
    MuseVisionConfig, MuseVisionHostWeights, MuseVisionLayerWeights, MuseVisionMode,
    MuseVisionTransformer, MuseVisionWeightKeys, MAX_VISION_IMAGES,
};
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/* ========================================================================= */
/* 1. Contract C-006 Canonical Constants & Mathematical Invariants           */
/* ========================================================================= */

pub const MUSE_NUM_LAYERS: usize = 52;
pub const MUSE_NUM_SWA_LAYERS: usize = 39;
pub const MUSE_NUM_GLOBAL_LAYERS: usize = 13;
pub const MUSE_HIDDEN_SIZE: usize = 6656;
pub const MUSE_INTERMEDIATE_SIZE: usize = 19968;
pub const MUSE_NUM_Q_HEADS: usize = 32;
pub const MUSE_NUM_KV_HEADS: usize = 2;
pub const MUSE_HEAD_DIM: usize = 128;
pub const MUSE_VOCAB_SIZE: usize = 202_048;
pub const MUSE_MAX_POSITION_EMBEDDINGS: usize = 1_048_576;
pub const MUSE_SWA_WINDOW: usize = 2048;
pub const MUSE_SWA_WINDOW_LEFT: i32 = 2047;
pub const MUSE_PAGE_SIZE: usize = 16;
pub const MUSE_RMS_NORM_EPS: f32 = 1e-5;
pub const MUSE_POST_NORM_EPS: f32 = 1e-8;
pub const MUSE_QK_SCALE_FACTOR: f32 = 3.87;
pub const MUSE_ROPE_THETA: f32 = 500_000.0;
pub const MUSE_OUTPUT_MULTIPLIER: f32 = 0.196_116_135_138_184_04;
pub const MUSE_FINAL_LOGIT_SOFTCAPPING: f32 = 20.0;
/// DFlash-2 residual capture tap layers (captured **before** `input_layernorm`).
pub const MUSE_DFLASH2_TARGET_LAYERS: [u32; 5] = [1, 13, 25, 37, 49];
/// Supported decode CUDA Graph batch buckets (full `B=1..4` coverage + 8/16, verify width up to 64 tokens).
pub const MUSE_DECODE_GRAPH_BUCKETS: [usize; 6] = [1, 2, 3, 4, 8, 16];
pub const MUSE_MAX_DECODE_GRAPH_SEQS: usize = 16;
pub const MUSE_MAX_DECODE_GRAPH_TOKENS: usize = 64;
/// Maximum rows eligible for single-kernel inline-barrier 4-in-1 P2P PostNorm+Res+PreNorm.
pub const MUSE_P2P_FUSED_MAX_ROWS: usize = 16;
/// Fixed `(tokens * splits)` scratch budget for 56-SM wave-snapped Split-KV `sm75_fa2_d128_decode_fp16`
/// (`64 * 28 = 1792` -> `7.05 MiB` on TP4 / `14.11 MiB` on TP2, unlocking exact 1-wave `56` splits
/// for low-latency/SWA and 2-wave `112` splits for long-context Global NoPE up to `T = 16`, `56`
/// for `T = 17..=32`, and `28` for `T = 33..=64` with zero wave-2 tail on 56-SM T10!).
pub const MUSE_FA2_DECODE_SCRATCH_TOKEN_SPLITS: usize = MUSE_MAX_DECODE_GRAPH_TOKENS * 28;
/// Context length threshold above which Global NoPE layers step up from 1-wave (`num_sms`)
/// to 2-wave (`min(128, 2 * num_sms)`) Split-KV decode (`112` splits on 56-SM T10).
pub const MUSE_LONG_CTX_SPLIT_THRESHOLD: usize = 8192;
const MUSE_STOCHASTIC_EXTRACT_K: usize = 256;
const MUSE_PACK_META_ENTRY: &str = "muse.pack.meta.json";
const MUSE_MIN_KV_RESERVE_BYTES: usize = 256 * 1024 * 1024;
/// Default single prefill chunk ceiling (`<= MUSE_SWA_WINDOW = 2048 <= MUSE_SWA_RING_CAP = 2064`).
pub const MUSE_DEFAULT_PREFILL_CHUNK_TOKENS: usize = MUSE_SWA_WINDOW;
const MUSE_ARENA_MIN_BYTES: usize = 128 * 1024 * 1024;
const MUSE_ARENA_AUTO_MIN_BYTES: usize = 256 * 1024 * 1024;
const MUSE_ARENA_AUTO_MAX_BYTES: usize = 384 * 1024 * 1024;
const MUSE_ARENA_HARD_MAX_BYTES: usize = 1024 * 1024 * 1024;
const MUSE_ARENA_HEADROOM_BYTES: usize = 64 * 1024 * 1024;
const MUSE_EXACT_LM_HEAD_MAX_CHUNK_ROWS: usize = 64;
/// Contract C-203: Hard cap on per-slice device staging buffer for multi-image vision H2D
/// scatter (`<= 32 MiB`), eliminating the `1.63 GiB` out-of-arena OOM hazard on 64..=128 images.
pub const MUSE_VISION_STAGE_MAX_BYTES: usize = 32 * 1024 * 1024;

/// Compute bounded visual-token rows per H2D scatter slice so aligned `StaticArena` staging
/// bytes remain strictly `<= MUSE_VISION_STAGE_MAX_BYTES` (`32 MiB`) and fit inside `avail_bytes`.
#[inline]
pub(crate) fn muse_vision_stage_chunk_rows(row_bytes: usize, avail_bytes: usize) -> usize {
    if row_bytes == 0 {
        return 1;
    }
    let cap = if avail_bytes > 0 {
        MUSE_VISION_STAGE_MAX_BYTES.min(avail_bytes)
    } else {
        MUSE_VISION_STAGE_MAX_BYTES
    };
    let usable = cap.saturating_sub(256);
    (usable / row_bytes).max(1)
}

/// Collect chunk-relative `(vis_row, dst_tok)` scatter pairs across sequences in `plan`.
///
/// Advances `vis_row` strictly once per entry in `seq.vision_token_positions` so any filtered
/// out-of-range position cannot shift subsequent visual embedding rows. Returns empty on
/// text-only tail chunks (`vision_token_positions.is_empty()` or `total_vis_rows == 0`).
pub(crate) fn muse_collect_vision_scatter_ops(
    plan: &StepPlan,
    row_offsets: &[usize],
    total_tokens: usize,
    total_vis_rows: usize,
) -> Vec<(usize, usize)> {
    if total_vis_rows == 0 || total_tokens == 0 {
        return Vec::new();
    }
    let mut ops = Vec::new();
    let mut vis_cursor = 0usize;
    for (s_idx, seq) in plan.sequences.iter().enumerate() {
        let base_tok = row_offsets.get(s_idx).copied().unwrap_or(0);
        let seq_len = seq.token_ids.len();
        for &rel_p in &seq.vision_token_positions {
            let vis_row = vis_cursor;
            vis_cursor += 1;
            let rel_u = rel_p as usize;
            if vis_row < total_vis_rows && rel_u < seq_len {
                if let Some(dst_tok) = base_tok.checked_add(rel_u) {
                    if dst_tok < total_tokens {
                        ops.push((vis_row, dst_tok));
                    }
                }
            }
        }
    }
    ops
}

/// Scatter `patch_embeds_f16` rows into `d_residual` (`[total_tokens, h]` FP16) using a bounded
/// `<= 32 MiB` `StaticArena` staging slice and coalesced D2D copies on `stream`.
///
/// Replaces the legacy unbounded `alloc_device(vis_bytes)` OOM path with zero `cudaMalloc` and
/// zero `stream.synchronize()` stalls (all H2D and D2D ops execute strictly FIFO on `stream`).
unsafe fn muse_scatter_vision_embeds_bounded(
    runtime: &CudaRuntime,
    stream: &CudaStream,
    arena: &mut StaticArena,
    d_residual: *mut c_void,
    patch_embeds_f16: &[u16],
    scatter_ops: &[(usize, usize)],
    h: usize,
) -> Result<()> {
    if h == 0 || patch_embeds_f16.is_empty() || scatter_ops.is_empty() {
        return Ok(());
    }
    let total_vis_rows = patch_embeds_f16.len() / h;
    if total_vis_rows == 0 {
        return Ok(());
    }
    let valid_end = scatter_ops.partition_point(|&(vr, _)| vr < total_vis_rows);
    if valid_end == 0 {
        return Ok(());
    }
    let ops = &scatter_ops[..valid_end];
    let row_bytes = h * 2;
    let max_chunk_rows = muse_vision_stage_chunk_rows(row_bytes, arena.remaining_bytes());
    let span_rows = ops
        .last()
        .map(|&(vr, _)| vr + 1)
        .unwrap_or(0)
        .saturating_sub(ops[0].0)
        .max(1);
    let stage_rows = span_rows.min(max_chunk_rows).max(1);

    let vmark = arena.checkpoint();
    let d_vis = arena.alloc(stage_rows * row_bytes)?;

    let mut op_idx = 0usize;
    while op_idx < ops.len() {
        let slice_vis_start = ops[op_idx].0;
        let slice_vis_limit = slice_vis_start
            .saturating_add(stage_rows)
            .min(total_vis_rows);

        let mut op_end = op_idx;
        let mut last_vis_row = slice_vis_start;
        while op_end < ops.len() && ops[op_end].0 < slice_vis_limit {
            last_vis_row = ops[op_end].0;
            op_end += 1;
        }
        let copy_rows = (last_vis_row - slice_vis_start) + 1;
        let src_start = slice_vis_start * h;
        let src_end = (slice_vis_start + copy_rows) * h;

        runtime.memcpy_h2d_async(
            d_vis.as_mut_ptr(),
            bytemuck::cast_slice(&patch_embeds_f16[src_start..src_end]),
            stream,
        )?;

        let mut k = op_idx;
        while k < op_end {
            let (vr0, dst0) = ops[k];
            let mut run = 1usize;
            while k + run < op_end
                && ops[k + run].0 == vr0 + run
                && ops[k + run].1 == dst0 + run
            {
                run += 1;
            }
            let dst = (d_residual as *mut u8).add(dst0 * row_bytes) as *mut c_void;
            let src = (d_vis.as_ptr() as *const u8).add((vr0 - slice_vis_start) * row_bytes)
                as *const c_void;
            runtime.memcpy_d2d_async(dst, src, run * row_bytes, stream)?;
            k += run;
        }
        op_idx = op_end;
    }

    arena.restore(vmark);
    Ok(())
}

/// Peak non-overlapping layer + residual `StaticArena` bytes required for `tokens` tokens
/// after slab reuse (`d_residual`, `d_normed`, shared `d_slab_a`, shared `d_slab_b`, transient `d_q_contig`).
#[inline]
pub fn compute_muse_layer_workspace_bytes(
    tokens: usize,
    shard: &MuseTpShardLayout,
    hidden_size: usize,
) -> usize {
    let slab_a_cols = shard
        .qkv_gate_dim_local
        .max(shard.gate_up_dim_local)
        .max(hidden_size);
    let slab_b_cols = shard.q_dim_local.max(shard.inter_local);
    let q_contig_cols = if tokens > 1 { shard.q_dim_local } else { 0 };
    let total_cols = hidden_size
        .saturating_mul(2)
        .saturating_add(slab_a_cols)
        .saturating_add(slab_b_cols)
        .saturating_add(q_contig_cols);
    tokens.saturating_mul(total_cols).saturating_mul(2)
}

/// Resolve Muse Prefill `StaticArena` capacity dynamically from `SM75_PREFILL_WS_MB` and free VRAM
/// (matching `qwen4_full.rs::resolve_prefill_arena_bytes`): defaults to `[256 MiB, 384 MiB]` covering
/// a full `<= 2048`-token chunk while strictly preserving `min_kv_floor_bytes` for Pool 1B KV cache.
pub fn resolve_muse_prefill_arena_bytes(
    max_chunk_tokens: usize,
    shard: &MuseTpShardLayout,
    free_vram_bytes: usize,
    min_kv_floor_bytes: usize,
    env_raw: Option<&str>,
) -> usize {
    let mib = 1024 * 1024usize;
    let safe_max = free_vram_bytes
        .saturating_sub(min_kv_floor_bytes)
        .clamp(MUSE_ARENA_MIN_BYTES, MUSE_ARENA_HARD_MAX_BYTES);

    if let Some(raw) = env_raw.map(str::trim).filter(|s| !s.is_empty()) {
        if !raw.eq_ignore_ascii_case("auto") {
            if let Ok(mb) = raw.parse::<usize>() {
                if mb > 0 {
                    return mb.saturating_mul(mib).clamp(MUSE_ARENA_MIN_BYTES, safe_max);
                }
            }
        }
    }

    let needed = compute_muse_layer_workspace_bytes(max_chunk_tokens, shard, MUSE_HIDDEN_SIZE)
        .saturating_add(MUSE_ARENA_HEADROOM_BYTES);
    let auto_target = needed.clamp(MUSE_ARENA_AUTO_MIN_BYTES, MUSE_ARENA_AUTO_MAX_BYTES);
    auto_target.min(safe_max).max(MUSE_ARENA_MIN_BYTES)
}

/// Derive the guaranteed OOM-free per-chunk prefill token ceiling for a given `StaticArena` size.
pub fn compute_muse_max_prefill_chunk_tokens(
    arena_bytes: usize,
    shard: &MuseTpShardLayout,
    hidden_size: usize,
) -> usize {
    let per_tok = compute_muse_layer_workspace_bytes(2, shard, hidden_size) / 2;
    if per_tok == 0 {
        return MUSE_DEFAULT_PREFILL_CHUNK_TOKENS;
    }
    let reserve = (arena_bytes / 5).clamp(16 * 1024 * 1024, 48 * 1024 * 1024);
    let usable = arena_bytes.saturating_sub(reserve).max(per_tok);
    (usable / per_tok).clamp(1, MUSE_DEFAULT_PREFILL_CHUNK_TOKENS)
}

/// Optional opt-in `SM75_MUSE_HUMMING_SK=1` override to force Humming Stream-K on large-N
/// decode GEMMs for A/B benchmarking (defaults to `false` so all Muse backbone & `lm_head`
/// shapes with `N > 512` run 100% bit-deterministic `sk=0, bm=16`).
#[inline]
fn env_muse_humming_force_stream_k() -> bool {
    static FORCE_SK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCE_SK.get_or_init(|| {
        std::env::var("SM75_MUSE_HUMMING_SK")
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
            .unwrap_or(false)
    })
}

/// Canonical Humming SM75 NVFP4 launch policy for `MuseGlimmerGpuRunner` and
/// `Muse-Glimmer-1.5-30B-NVFP4-assistant`:
/// - `m > 16` (Prefill & `C=3..4` DFlash-2 verify, e.g. `m = 24, 32, 64`): 100% bit-deterministic
///   `use_stream_k = 0, preferred_block_m = 64` (compiled Humming NVFP4 dense tiers are `bm=16`
///   and `bm=64`; selecting `bm=64` at `m = 17..=32` eliminates the 2x weight re-read of
///   `ceil(32 / 16) = 2` while keeping `bm=0` fallback on `SM75_ERR_UNSUPPORTED`).
/// - `m <= 16` (Decode & `C=1..2` DFlash-2 verify): 100% bit-deterministic `use_stream_k = 0,
///   preferred_block_m = 16` by default so Humming atomic spinlock reduction order can NEVER cause
///   1-ULP tie-break flips on greedy decoding (`parity/cn_reason` 3/3 deterministic!).
/// - Explicit opt-in `force_sk` (`SM75_MUSE_HUMMING_SK=1`) with `has_locks` at `m <= 16`: enables
///   Stream-K (`use_stream_k = 1, preferred_block_m = 0`) for A/B throughput benchmarking.
#[inline]
pub(crate) fn muse_humming_nvfp4_launch_policy(
    m: usize,
    _n: usize,
    _num_sms: u32,
    has_locks: bool,
    force_sk: bool,
) -> (i32, u32) {
    if m > 16 {
        (0, 64)
    } else if has_locks && force_sk {
        (1, 0)
    } else {
        (0, 16)
    }
}

/// Compute the `add_one_offset` bitfield for `sm75_p2p_ar_postnorm_res_prenorm_fp16`:
/// - bit 0 (`0x1`): Gemma `+1.0f` norm weight offset.
/// - bit 1 (`0x2`): Gate 3 `uint4` Posted Push + Single-Barrier Double-Buffered fast path
///   (requires `tp > 1`, `rows <= MUSE_P2P_FUSED_MAX_ROWS (16)`, and each peer staging buffer
///   holding `>= 2 * tp * MUSE_P2P_FUSED_MAX_ROWS * hidden_size` FP16 elements).
#[inline]
pub(crate) fn muse_p2p_postnorm_flags(
    use_gemma_add_one: bool,
    tp: usize,
    rows: usize,
    hidden_size: usize,
    local_staging_bytes: usize,
) -> i32 {
    let base = i32::from(use_gemma_add_one);
    let needed_fp16 = 2usize
        .saturating_mul(tp)
        .saturating_mul(MUSE_P2P_FUSED_MAX_ROWS)
        .saturating_mul(hidden_size);
    let dbuf_ok = tp > 1
        && rows <= MUSE_P2P_FUSED_MAX_ROWS
        && (local_staging_bytes / 2) >= needed_fp16;
    if dbuf_ok {
        base | 0x2
    } else {
        base
    }
}

/// Compute batch-scaled wave-snapped Split-KV split count for SM75 Tensor-Core
/// `sm75_fa2_d128_decode_fp16` across `total_tokens` rows (`total_tokens <= 64`) within the fixed
/// `1792` token-split scratch budget (`SM75_FA2_D128_MAX_SPLITS_56SM = 128`):
/// - Targets exact 1-wave (`num_sms`) CTAs for short/SWA layers and 2-wave (`min(128, 2 * num_sms)`)
///   CTAs for long-context Global NoPE layers, divided across `t = total_tokens.max(1)` so `C=4`
///   never over-splits into 4 waves!
/// - On 56-SM T10 (`num_sms = 56`):
///   - `t = 1`: `56` (short/SWA) / `112` (`long_ctx` Global)
///   - `t = 2`: `28` / `56`
///   - `t = 4`: `14` (`4 * 14 = 56` = exact 1 wave!) / `28` (`4 * 28 = 112` = exact 2 waves!)
///   - `t = 8`: `7` / `14`, `t = 16`: `4` / `7`, `t = 32`: `2` / `4`, `t = 64`: `2` / `2`.
#[inline]
pub(crate) fn muse_fa2_verify_decode_splits(
    total_tokens: usize,
    num_sms: u32,
    long_ctx: bool,
) -> i32 {
    let max_s = SM75_FA2_D128_MAX_SPLITS_56SM as usize;
    let t = total_tokens.max(1);
    let budget = (MUSE_FA2_DECODE_SCRATCH_TOKEN_SPLITS / t).clamp(2, max_s);
    let sms = (num_sms.max(1) as usize).min(max_s);
    let one_wave_ctas = sms.clamp(2, max_s);
    let two_wave_ctas = sms.saturating_mul(2).clamp(one_wave_ctas, max_s);
    let target_ctas = if long_ctx {
        two_wave_ctas
    } else {
        one_wave_ctas
    };
    target_ctas.div_ceil(t).clamp(2, budget) as i32
}

/// Bit-pack `(eff_splits, verify_m)` into `sm75_fa2_d128_decode_fp16`'s `max_splits` argument:
/// - `verify_m in 2..=16`: `(eff_splits & 0xFF) | ((verify_m as i32) << 8)` -> SM75 Tensor-Core
///   shared-KV multi-token causal verify kernel (reads KV 1x across all `verify_m` tokens & GQA heads).
/// - `verify_m <= 1` (or out of range): `eff_splits & 0xFF` -> standard single-token Decode.
#[inline]
pub(crate) fn muse_pack_fa2_decode_splits(eff_splits: i32, verify_m: usize) -> i32 {
    let s = eff_splits.clamp(1, SM75_FA2_D128_MAX_SPLITS_56SM) & 0xFF;
    if (2..=16).contains(&verify_m) {
        s | ((verify_m as i32) << 8)
    } else {
        s
    }
}

/// Return `m in 2..=16` when every sequence has identical query length `m` (uniform multi-token
/// verify eligible for Tensor-Core shared-KV verify), or `0` otherwise.
#[allow(dead_code)]
#[inline]
pub(crate) fn muse_uniform_verify_m_from_lens(lens: &[usize]) -> usize {
    let Some(&first) = lens.first() else {
        return 0;
    };
    if !(2..=16).contains(&first) {
        return 0;
    }
    if lens.iter().all(|&len| len == first) {
        first
    } else {
        0
    }
}

#[inline]
fn muse_compute_uniform_verify_m(plan: &StepPlan) -> usize {
    let Some(first) = plan.sequences.first() else {
        return 0;
    };
    let m = first.token_ids.len();
    if !(2..=16).contains(&m) {
        return 0;
    }
    if plan
        .sequences
        .iter()
        .all(|s| s.token_ids.len() == m && (s.context_len as usize) >= m)
    {
        m
    } else {
        0
    }
}

/// Exact causal visible KV length `pos + 1` for a token at logical position `pos`.
#[inline]
pub(crate) fn muse_verify_token_seq_len(pos: i32) -> i32 {
    pos.saturating_add(1).max(1)
}

/// Env toggle `SM75_PREFILL_PINGPONG` (default `true`; `"0"`/`"false"`/`"off"` disable).
#[inline]
fn env_prefill_pingpong() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SM75_PREFILL_PINGPONG")
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "off" | "no"
                )
            })
            .unwrap_or(true)
    })
}

/// Optional env toggle `SM75_PROFILE_LAYERS=true|1` (cached via `OnceLock<bool>`) enabling
/// Rank-0 total + AR-wait timing diagnostics in `run_transformer_pingpong_layers` (0 overhead when off).
#[inline]
fn env_profile_layers() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SM75_PROFILE_LAYERS")
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
            .unwrap_or(false)
    })
}

/// Compute the 64-aligned 2-microbatch Ping-Pong Prefill split `(t_a, t_b)` when eligible,
/// or `None` if `total_tokens < 512`, either half `< 128`, or a microbatch exceeds `hp_ar_cap_elems`.
#[inline]
pub(crate) fn compute_muse_prefill_pingpong_split(
    total_tokens: usize,
    hidden_size: usize,
    hp_ar_cap_elems: usize,
) -> Option<(usize, usize)> {
    if total_tokens < 512 || hidden_size == 0 {
        return None;
    }
    let t_a = ((total_tokens / 2) & !63usize).max(64);
    if t_a >= total_tokens {
        return None;
    }
    let t_b = total_tokens - t_a;
    if t_a < 128 || t_b < 128 {
        return None;
    }
    if t_a.max(t_b).saturating_mul(hidden_size) > hp_ar_cap_elems {
        return None;
    }
    Some((t_a, t_b))
}

/// Compute a clean sequence-boundary 2-microbatch Ping-Pong Prefill partition
/// `(s_split, t_a, t_b, max_q_a, max_q_b)` for `num_seqs >= 2` (e.g., `C=4` equal prompts ->
/// `s_split = 2`, 2 seqs A + 2 seqs B). Picks `s_split in 1..num_seqs` minimizing `|t_a - t_b|`
/// where both halves have `>= 128` tokens and fit within `hp_ar_cap_elems`.
#[inline]
pub(crate) fn compute_muse_multiseq_pingpong_split(
    seq_lens: &[usize],
    hidden_size: usize,
    hp_ar_cap_elems: usize,
) -> Option<(usize, usize, usize, usize, usize)> {
    let num_seqs = seq_lens.len();
    if num_seqs < 2 || hidden_size == 0 {
        return None;
    }
    let total_tokens: usize = seq_lens.iter().sum();
    if total_tokens < 512 {
        return None;
    }
    let mut best: Option<(usize, usize, usize, usize)> = None;
    let mut acc = 0usize;
    for s in 1..num_seqs {
        acc += seq_lens[s - 1];
        let t_a = acc;
        let t_b = total_tokens - acc;
        if t_a < 128 || t_b < 128 {
            continue;
        }
        if t_a.max(t_b).saturating_mul(hidden_size) > hp_ar_cap_elems {
            continue;
        }
        let diff = t_a.abs_diff(t_b);
        if best.map_or(true, |b| diff < b.0) {
            best = Some((diff, s, t_a, t_b));
        }
    }
    let (_, s_split, t_a, t_b) = best?;
    let max_q_a = seq_lens[..s_split].iter().copied().max().unwrap_or(1);
    let max_q_b = seq_lens[s_split..].iter().copied().max().unwrap_or(1);
    Some((s_split, t_a, t_b, max_q_a, max_q_b))
}

/* ========================================================================= */
/* 2. Pure Sharding, Scale Fusion, Soft-Cap & Metadata Helpers               */
/* ========================================================================= */

/// Exact TP1 / TP2 / TP4 / TP8 sharding layout for `Muse-Glimmer-1.5-30B-NVFP4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseTpShardLayout {
    pub rank: usize,
    pub tp: usize,
    pub q_local: usize,
    pub kv_local: usize,
    pub kv_replica_group: usize,
    pub kv_head_idx: usize,
    pub q_dim_local: usize,
    pub kv_dim_local: usize,
    pub qkv_gate_dim_local: usize,
    pub gate_offset: usize,
    pub inter_start: usize,
    pub inter_local: usize,
    pub gate_up_dim_local: usize,
    pub vocab_offset: usize,
    pub vocab_end: usize,
    pub vocab_local: usize,
}

/// Compute exact TP sharding dimensions for `Muse-Glimmer-1.5-30B-NVFP4` across `TP in {1,2,4,8}`.
///
/// - Q/Gate heads split evenly (`32 / tp`).
/// - KV heads (`Hkv = 2`) replicate deterministically when `tp > 2`:
///   `kv_replica_group = (tp / 2).max(1)`, `kv_head_idx = rank / kv_replica_group`.
///   - TP4: Rank 0/1 -> KV0, Rank 2/3 -> KV1.
///   - TP8: Rank 0..3 -> KV0, Rank 4..7 -> KV1.
/// - `lm_head` shards 64-aligned blocks (`202048 = 3157 * 64`):
///   - TP1: `202048`
///   - TP2: `101056 / 100992`
///   - TP4: `50560 / 50496`
///   - TP8: `25280 / 25216`
pub fn compute_muse_tp_shard_layout(
    rank: usize,
    tp: usize,
    vocab_size: usize,
) -> Result<MuseTpShardLayout> {
    if !matches!(tp, 1 | 2 | 4 | 8) {
        return Err(Sm75Error::InvalidConfig(format!(
            "MuseGlimmerGpuRunner supports TP in {{1,2,4,8}}, got TP={tp}"
        )));
    }
    if rank >= tp {
        return Err(Sm75Error::InvalidConfig(format!(
            "MuseGlimmerGpuRunner rank={rank} out of bounds for TP={tp}"
        )));
    }
    if vocab_size == 0 || vocab_size % 64 != 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "MuseGlimmerGpuRunner requires vocab_size > 0 multiple of 64, got {vocab_size}"
        )));
    }
    let topo = ParallelTopology {
        tp: tp as u32,
        ep: 1,
        dcp: 1,
        dp: 1,
    };
    let q_local = MUSE_NUM_Q_HEADS / tp;
    let kv_local = topo.local_kv_heads(MUSE_NUM_KV_HEADS as u32) as usize;
    let kv_replica_group = topo.kv_head_replica_group(MUSE_NUM_KV_HEADS as u32) as usize;
    let kv_head_idx = (rank / kv_replica_group) * kv_local;
    let q_dim_local = q_local * MUSE_HEAD_DIM;
    let kv_dim_local = kv_local * MUSE_HEAD_DIM;
    let qkv_gate_dim_local = q_dim_local + 2 * kv_dim_local + q_dim_local;
    let gate_offset = q_dim_local + 2 * kv_dim_local;
    let inter_local = MUSE_INTERMEDIATE_SIZE / tp;
    let inter_start = rank * inter_local;
    let gate_up_dim_local = 2 * inter_local;

    let total_v_blocks = vocab_size / 64;
    let base_blocks = total_v_blocks / tp;
    let rem_blocks = total_v_blocks % tp;
    let vocab_offset = (rank * base_blocks + rank.min(rem_blocks)) * 64;
    let vocab_local = (base_blocks + usize::from(rank < rem_blocks)) * 64;
    let vocab_end = vocab_offset + vocab_local;

    Ok(MuseTpShardLayout {
        rank,
        tp,
        q_local,
        kv_local,
        kv_replica_group,
        kv_head_idx,
        q_dim_local,
        kv_dim_local,
        qkv_gate_dim_local,
        gate_offset,
        inter_start,
        inter_local,
        gate_up_dim_local,
        vocab_offset,
        vocab_end,
        vocab_local,
    })
}

/// Parsed runtime hyperparameters & mathematical invariants for `Muse-Glimmer-1.5-30B-NVFP4`.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseRuntimeMeta {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub sliding_window: usize,
    /// Physical SWA ring buffer capacity (`MUSE_SWA_RING_CAP = 2064` >= `sliding_window = 2048`)
    /// so max 16-token DFlash-2 verify rollback at `context_len >= 2048` never overwrites live slots.
    pub swa_ring_cap: usize,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub qk_scale_factor: f32,
    pub rope_theta: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub use_gemma_layer_norm_offset: bool,
    pub has_embed_norm: bool,
    pub has_attn_gate: bool,
    pub layer_is_global: Vec<bool>,
}

impl Default for MuseRuntimeMeta {
    fn default() -> Self {
        let layer_is_global = (0..MUSE_NUM_LAYERS).map(|l| l % 4 == 3).collect();
        Self {
            num_layers: MUSE_NUM_LAYERS,
            hidden_size: MUSE_HIDDEN_SIZE,
            intermediate_size: MUSE_INTERMEDIATE_SIZE,
            num_q_heads: MUSE_NUM_Q_HEADS,
            num_kv_heads: MUSE_NUM_KV_HEADS,
            head_dim: MUSE_HEAD_DIM,
            vocab_size: MUSE_VOCAB_SIZE,
            sliding_window: MUSE_SWA_WINDOW,
            swa_ring_cap: MUSE_SWA_RING_CAP as usize,
            rms_norm_eps: MUSE_RMS_NORM_EPS,
            post_norm_eps: MUSE_POST_NORM_EPS,
            qk_scale_factor: MUSE_QK_SCALE_FACTOR,
            rope_theta: MUSE_ROPE_THETA,
            output_multiplier: MUSE_OUTPUT_MULTIPLIER,
            final_logit_softcapping: MUSE_FINAL_LOGIT_SOFTCAPPING,
            use_gemma_layer_norm_offset: true,
            has_embed_norm: true,
            has_attn_gate: true,
            layer_is_global,
        }
    }
}

impl MuseRuntimeMeta {
    pub fn from_config_json(cfg_json: Option<&str>) -> Self {
        let mut meta = Self::default();
        let Some(raw) = cfg_json else {
            return meta;
        };
        let Ok(root) = serde_json::from_str::<serde_json::Value>(raw) else {
            return meta;
        };
        let tc = root.get("text_config").unwrap_or(&root);
        let get_u = |k: &str| {
            tc.get(k)
                .or_else(|| root.get(k))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        };
        let get_f = |k: &str| {
            tc.get(k)
                .or_else(|| root.get(k))
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
        };
        if let Some(v) = get_u("num_hidden_layers") {
            meta.num_layers = v.max(1);
        }
        if let Some(v) = get_u("hidden_size") {
            meta.hidden_size = v.max(16);
        }
        if let Some(v) = get_u("intermediate_size") {
            meta.intermediate_size = v.max(64);
        }
        if let Some(v) = get_u("num_attention_heads") {
            meta.num_q_heads = v.max(1);
        }
        if let Some(v) = get_u("num_key_value_heads") {
            meta.num_kv_heads = v.max(1);
        }
        if let Some(v) = get_u("head_dim") {
            meta.head_dim = v.max(16);
        }
        if let Some(v) = get_u("vocab_size") {
            meta.vocab_size = v.max(64);
        }
        if let Some(v) = get_u("sliding_window") {
            meta.sliding_window = v.max(16);
            meta.swa_ring_cap = (MUSE_SWA_RING_CAP as usize).max(meta.sliding_window);
        }
        if let Some(v) = get_f("rms_norm_eps") {
            meta.rms_norm_eps = v;
        }
        if let Some(v) = get_f("post_norm_eps") {
            meta.post_norm_eps = v;
        }
        if let Some(v) = get_f("qk_scale_factor") {
            meta.qk_scale_factor = v;
        }
        if let Some(v) = get_f("rope_theta").or_else(|| {
            tc.get("rope_parameters")
                .and_then(|rp| rp.get("rope_theta"))
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
        }) {
            meta.rope_theta = v;
        }
        if let Some(v) = get_f("output_multiplier").or_else(|| get_f("logit_scale")) {
            meta.output_multiplier = v;
        }
        if let Some(v) = get_f("final_logit_softcapping") {
            meta.final_logit_softcapping = v;
        }

        if let Some(arr) = tc
            .get("layer_types")
            .or_else(|| root.get("layer_types"))
            .and_then(|v| v.as_array())
        {
            if arr.len() == meta.num_layers {
                meta.layer_is_global = arr
                    .iter()
                    .enumerate()
                    .map(|(idx, v)| match v.as_str() {
                        Some("full_attention" | "global_attention" | "global" | "nope") => true,
                        Some("sliding_attention" | "sliding_window" | "swa" | "local") => false,
                        _ => idx % 4 == 3,
                    })
                    .collect();
            } else {
                meta.layer_is_global = (0..meta.num_layers).map(|l| l % 4 == 3).collect();
            }
        } else {
            meta.layer_is_global = (0..meta.num_layers).map(|l| l % 4 == 3).collect();
        }
        meta
    }

    #[inline]
    pub fn is_global_layer(&self, layer_idx: usize) -> bool {
        self.layer_is_global
            .get(layer_idx)
            .copied()
            .unwrap_or(layer_idx % 4 == 3)
    }

    #[inline]
    pub fn is_swa_layer(&self, layer_idx: usize) -> bool {
        !self.is_global_layer(layer_idx)
    }

    /// Selective RoPE/NoPE invariant: SWA layers apply RoPE (`true`); Global layers are strict NoPE (`false`).
    #[inline]
    pub fn layer_apply_rope(&self, layer_idx: usize) -> bool {
        self.is_swa_layer(layer_idx)
    }

    /// Sliding window left bound: `sliding_window - 1` (`2047`) for SWA layers, `-1` for Global layers.
    #[inline]
    pub fn layer_window_left(&self, layer_idx: usize) -> i32 {
        if self.is_swa_layer(layer_idx) {
            (self.sliding_window.saturating_sub(1)) as i32
        } else {
            -1
        }
    }

    /// True when storing `chunk_len` tokens starting at `start_pos` directly into the physical
    /// `swa_ring_cap` (`2064`) ring cannot overwrite any live SWA KV position needed by `start_pos`.
    #[inline]
    pub fn is_swa_ring_write_wrap_safe(&self, start_pos: usize, chunk_len: usize) -> bool {
        let window_left = self.sliding_window.saturating_sub(1);
        let kv_min = start_pos.saturating_sub(window_left);
        let end_pos = start_pos.saturating_add(chunk_len);
        end_pos.saturating_sub(kv_min) <= self.swa_ring_cap
    }

    pub fn swa_layer_count(&self) -> usize {
        (0..self.num_layers)
            .filter(|&l| self.is_swa_layer(l))
            .count()
    }

    pub fn global_layer_count(&self) -> usize {
        (0..self.num_layers)
            .filter(|&l| self.is_global_layer(l))
            .count()
    }
}

/// Exact FP32 Muse-Glimmer logit multiplier + tanh soft-cap (Invariant 7).
#[inline]
pub fn muse_softcap_f32(raw_logit: f32, output_multiplier: f32, softcap: f32) -> f32 {
    if !raw_logit.is_finite() {
        return raw_logit;
    }
    let scaled = raw_logit * output_multiplier;
    if softcap > 0.0 {
        softcap * (scaled / softcap).tanh()
    } else {
        scaled
    }
}

/// Exact IEEE/OCP FP32 -> FP8 E4M3FN conversion (max finite `448.0`, RNE).
#[inline]
pub fn muse_f32_to_fp8_e4m3fn(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7F;
    }
    let sign = u8::from(val.is_sign_negative()) << 7;
    let abs = val.abs();
    if abs == 0.0 {
        return sign;
    }
    if abs >= 448.0 {
        return sign | 0x7E;
    }
    if abs < 2.0f32.powi(-6) {
        // Subnormal range: mantissa * 2^-9, mantissa in 0..=7.
        let m = (abs * 512.0f32).round_ties_even() as i32;
        if m <= 0 {
            return sign;
        }
        if m >= 8 {
            return sign | 0x08; // smallest normal 2^-6
        }
        return sign | (m as u8);
    }
    let bits = abs.to_bits();
    let exp_f32 = ((bits >> 23) & 0xFF) as i32 - 127; // in [-6, 8]
    let mant_f32 = bits & 0x007F_FFFF;
    let mant_q = mant_f32 >> 20; // 3 bits
    let rem = mant_f32 & 0x000F_FFFF;
    let mut e4 = exp_f32 + 7; // in [1, 15]
    let mut m3 = mant_q;
    if rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) != 0) {
        m3 += 1;
        if m3 == 8 {
            m3 = 0;
            e4 += 1;
        }
    }
    if e4 > 15 || (e4 == 15 && m3 >= 7) {
        return sign | 0x7E; // clamp to max finite 448.0
    }
    sign | ((e4 as u8) << 3) | (m3 as u8)
}

/// Rescale N ModelOpt NVFP4 FP8 E4M3FN group-16 scale tensors into ONE fused tensor sharing
/// `s2_fused = max_i(|s2_i|)` with zero FP8 overflow (generalizes `fuse_nvfp4_w13_scales`
/// for fused 4-way `[Q, K, V, Gate]` and 2-way `[Gate, Up]`).
pub fn fuse_nvfp4_multi_scales(parts: &[(&[u8], f32)]) -> (Vec<u8>, f32) {
    let s2_fused = parts
        .iter()
        .map(|&(_, s2)| s2.abs())
        .fold(0.0f32, f32::max)
        .max(1e-30);
    let total_bytes: usize = parts.iter().map(|&(s, _)| s.len()).sum();
    let mut fused = Vec::with_capacity(total_bytes);
    for &(scale_bytes, s2) in parts {
        let ratio = s2 / s2_fused;
        if (ratio - 1.0).abs() < 1e-7 {
            fused.extend_from_slice(scale_bytes);
        } else {
            for &b in scale_bytes {
                fused.push(muse_f32_to_fp8_e4m3fn(fp8_e4m3fn_to_f32(b) * ratio));
            }
        }
    }
    (fused, s2_fused)
}

#[inline]
fn f32_add_unit_offset_to_f16(vals: &[f32]) -> Vec<u16> {
    vals.iter()
        .map(|&v| f32_to_f16_bits_clamped(v + 1.0f32))
        .collect()
}

#[inline]
fn f32_plain_to_f16(vals: &[f32]) -> Vec<u16> {
    vals.iter()
        .map(|&v| f32_to_f16_bits_clamped(v))
        .collect()
}

#[inline]
fn muse_global_kv_row_bytes(kv_dtype: KvCacheDType, head_dim: usize) -> usize {
    match kv_dtype {
        KvCacheDType::Fp16 => head_dim * 2,
        KvCacheDType::Fp8 => head_dim,
        KvCacheDType::Nvfp4 => {
            if head_dim == MUSE_HEAD_DIM {
                SM75_FA2_D128_NVFP4_ROW_BYTES
            } else {
                head_dim / 2 + head_dim / 16
            }
        }
    }
}

#[inline]
fn muse_compute_rank_kv_dma_offset(
    rank: usize,
    world_size: usize,
    payload_per_rank: usize,
    total_buf_len: usize,
) -> Result<usize> {
    let needed = world_size
        .checked_mul(payload_per_rank)
        .ok_or_else(|| Sm75Error::InvalidConfig("KV DMA total byte overflow".to_string()))?;
    if total_buf_len < needed {
        return Err(Sm75Error::InvalidConfig(format!(
            "KV DMA host buffer too small: len={total_buf_len} < needed={needed} (ws={world_size}, per_rank={payload_per_rank})"
        )));
    }
    rank.checked_mul(payload_per_rank)
        .ok_or_else(|| Sm75Error::InvalidConfig("KV DMA rank offset overflow".to_string()))
}

#[inline]
fn muse_apply_grammar_mask_f16_shard(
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

#[inline]
fn muse_enforce_grammar_token(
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

fn muse_verify_draft_rows(seq_preds: &[u32], draft_tokens: &[u32]) -> (Vec<u32>, usize, u32, usize) {
    let mut emitted = Vec::with_capacity(draft_tokens.len() + 1);
    let mut acc = 0usize;
    for (j, &draft) in draft_tokens.iter().enumerate() {
        let pred = seq_preds.get(j).copied().unwrap_or(0);
        if pred == draft {
            emitted.push(pred);
            acc += 1;
        } else {
            emitted.push(pred);
            return (emitted, acc, pred, acc);
        }
    }
    let bonus = seq_preds
        .get(draft_tokens.len())
        .or_else(|| seq_preds.last())
        .copied()
        .unwrap_or(0);
    emitted.push(bonus);
    (emitted, acc, bonus, acc)
}

fn muse_build_token_logprob_entry(
    chosen_tok: u32,
    topk_ids: &[u32],
    topk_vals: &[f32],
    log_z: f32,
    top_n: usize,
) -> TokenLogprobEntry {
    let fallback_z = if log_z.is_finite() {
        log_z
    } else if !topk_vals.is_empty() {
        let m = topk_vals
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if m.is_finite() {
            let sum: f64 = topk_vals
                .iter()
                .filter(|v| v.is_finite())
                .map(|&v| ((v - m) as f64).exp())
                .sum();
            m + (sum.max(1e-30).ln() as f32)
        } else {
            0.0f32
        }
    } else {
        0.0f32
    };
    let mut chosen_lp = f32::NEG_INFINITY;
    let mut top_entries = Vec::with_capacity(top_n.min(topk_ids.len()));
    for (idx, (&id, &val)) in topk_ids.iter().zip(topk_vals.iter()).enumerate() {
        let lp = if val.is_finite() && fallback_z.is_finite() {
            val - fallback_z
        } else {
            f32::NEG_INFINITY
        };
        if id == chosen_tok {
            chosen_lp = lp;
        }
        if idx < top_n {
            top_entries.push((id, lp));
        }
    }
    TokenLogprobEntry {
        token_id: chosen_tok,
        logprob: chosen_lp,
        top_logprobs: top_entries,
    }
}

/* ========================================================================= */
/* 3. `.sm75pack` v2 Metadata & Serialization (`muse.pack.meta.json`)        */
/* ========================================================================= */

/// Rank-level structural metadata persisted inside `.sm75pack` v2 (`muse.pack.meta.json`)
/// so warm restarts hydrate pre-repacked NVFP4 weights in seconds with zero Safetensors parsing.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct MuseGlimmerPackMeta {
    pub num_layers: usize,
    pub swa_layer_count: usize,
    pub global_layer_count: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub tp_size: usize,
    pub rank: usize,
    pub q_local: usize,
    pub kv_local: usize,
    pub kv_head_idx: usize,
    pub qkv_gate_dim_local: usize,
    pub inter_local: usize,
    pub vocab_offset: usize,
    pub vocab_local: usize,
    pub embed_is_nvfp4: bool,
    pub embed_scale2: f32,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub qk_scale_factor: f32,
    pub rope_theta: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub layer_is_global: Vec<bool>,
}

impl MuseGlimmerPackMeta {
    pub fn from_runtime(
        meta: &MuseRuntimeMeta,
        shard: &MuseTpShardLayout,
        embed_is_nvfp4: bool,
        embed_scale2: f32,
    ) -> Self {
        Self {
            num_layers: meta.num_layers,
            swa_layer_count: meta.swa_layer_count(),
            global_layer_count: meta.global_layer_count(),
            hidden_size: meta.hidden_size,
            intermediate_size: meta.intermediate_size,
            vocab_size: meta.vocab_size,
            tp_size: shard.tp,
            rank: shard.rank,
            q_local: shard.q_local,
            kv_local: shard.kv_local,
            kv_head_idx: shard.kv_head_idx,
            qkv_gate_dim_local: shard.qkv_gate_dim_local,
            inter_local: shard.inter_local,
            vocab_offset: shard.vocab_offset,
            vocab_local: shard.vocab_local,
            embed_is_nvfp4,
            embed_scale2,
            rms_norm_eps: meta.rms_norm_eps,
            post_norm_eps: meta.post_norm_eps,
            qk_scale_factor: meta.qk_scale_factor,
            rope_theta: meta.rope_theta,
            output_multiplier: meta.output_multiplier,
            final_logit_softcapping: meta.final_logit_softcapping,
            layer_is_global: meta.layer_is_global.clone(),
        }
    }
}

/* ========================================================================= */
/* 4. GPU Weight & Hybrid KV Pool Structures                                 */
/* ========================================================================= */

enum MuseEmbedTable {
    /// Production ModelOpt NVFP4 embedding table (`[V, H/2]` packed + `[V, H/16]` FP8 E4M3 scales + scalar `s2`).
    Nvfp4 {
        w_packed: DeviceBuffer,
        w_scale_fp8: DeviceBuffer,
        w_scale2: f32,
    },
    /// Fallback FP16 embedding table for unquantized synthetic checkpoints.
    Fp16(DeviceBuffer),
}

impl MuseEmbedTable {
    fn vram_bytes(&self) -> u64 {
        match self {
            Self::Nvfp4 {
                w_packed,
                w_scale_fp8,
                ..
            } => (w_packed.len() + w_scale_fp8.len()) as u64,
            Self::Fp16(buf) => buf.len() as u64,
        }
    }

    fn is_nvfp4(&self) -> bool {
        matches!(self, Self::Nvfp4 { .. })
    }

    fn scale2(&self) -> f32 {
        match self {
            Self::Nvfp4 { w_scale2, .. } => *w_scale2,
            Self::Fp16(_) => 1.0,
        }
    }
}

/// GPU-resident ModelOpt NVFP4 1x16 W4A16 linear projection (Humming-repacked) with FP16 fallback.
enum MuseLinearWeight {
    Nvfp4 {
        repacked: DeviceBuffer,
        scale: DeviceBuffer,
        scale2: DeviceBuffer, // FP32 [1] on device
        scale2_host: f32,
        shape_n: usize,
        shape_k: usize,
    },
    Fp16 {
        weight: DeviceBuffer,
        shape_n: usize,
        shape_k: usize,
    },
}

impl MuseLinearWeight {
    fn vram_bytes(&self) -> u64 {
        match self {
            Self::Nvfp4 {
                repacked,
                scale,
                scale2,
                ..
            } => (repacked.len() + scale.len() + scale2.len()) as u64,
            Self::Fp16 { weight, .. } => weight.len() as u64,
        }
    }
}

struct MuseLayerWeights {
    layer_idx: usize,
    is_global: bool,
    /// Pool index (`0..39` for SWA layers, `0..13` for Global layers).
    pool_idx: usize,
    /// Raw FP32 weights (Gemma `+1.0` applied inside `muse_postnorm_res_prenorm_fp16` / `p2p_ar_postnorm_res_prenorm_fp16`).
    input_layernorm_f32: DeviceBuffer,
    post_attention_layernorm_f32: DeviceBuffer,
    pre_feedforward_layernorm_f32: DeviceBuffer,
    post_feedforward_layernorm_f32: DeviceBuffer,
    /// Fused `[Q, K, V, Gate]` projection (`[qkv_gate_dim_local, 6656]`).
    qkv_gate_proj: MuseLinearWeight,
    /// Row-parallel `o_proj` (`[6656, q_dim_local]`).
    o_proj: MuseLinearWeight,
    /// Fused `[gate_proj, up_proj]` (`[2 * inter_local, 6656]`).
    gate_up_proj: MuseLinearWeight,
    /// Row-parallel `down_proj` (`[6656, inter_local]`, TP8 `K=2496` exact `bk=64`).
    down_proj: MuseLinearWeight,
}

impl MuseLayerWeights {
    fn vram_bytes(&self) -> u64 {
        (self.input_layernorm_f32.len()
            + self.post_attention_layernorm_f32.len()
            + self.pre_feedforward_layernorm_f32.len()
            + self.post_feedforward_layernorm_f32.len()) as u64
            + self.qkv_gate_proj.vram_bytes()
            + self.o_proj.vram_bytes()
            + self.gate_up_proj.vram_bytes()
            + self.down_proj.vram_bytes()
    }
}

/// Pool 1A: 39-layer fixed FP16 SWA-2048 ring buffer (`[max_swa_slots, 2048, local_kv_heads, 128]`).
/// Either owned per-rank `DeviceBuffer`s or sliced directly from an externally injected single-GPU
/// `KvPoolKind::SwaRing` base address.
enum MuseSwaRingPool {
    Owned {
        k_rings: Vec<DeviceBuffer>,
        v_rings: Vec<DeviceBuffer>,
    },
    External {
        base_addr: usize,
        one_ring_bytes: usize,
        num_swa_layers: usize,
    },
}

impl MuseSwaRingPool {
    #[inline]
    fn num_layers(&self) -> usize {
        match self {
            Self::Owned { k_rings, .. } => k_rings.len(),
            Self::External { num_swa_layers, .. } => *num_swa_layers,
        }
    }

    #[inline]
    fn layer_ptrs(&self, swa_idx: usize) -> (*mut c_void, *mut c_void) {
        match self {
            Self::Owned { k_rings, v_rings } => (
                k_rings[swa_idx].raw_mut_ptr(),
                v_rings[swa_idx].raw_mut_ptr(),
            ),
            Self::External {
                base_addr,
                one_ring_bytes,
                ..
            } => {
                let k_addr = base_addr + (2 * swa_idx) * one_ring_bytes;
                let v_addr = base_addr + (2 * swa_idx + 1) * one_ring_bytes;
                (k_addr as *mut c_void, v_addr as *mut c_void)
            }
        }
    }

    fn owned_vram_bytes(&self) -> u64 {
        match self {
            Self::Owned { k_rings, v_rings } => k_rings
                .iter()
                .chain(v_rings.iter())
                .map(|b| b.len() as u64)
                .sum(),
            Self::External {
                one_ring_bytes,
                num_swa_layers,
                ..
            } => (2 * num_swa_layers * one_ring_bytes) as u64,
        }
    }
}

/// Pool 1B: 13-layer Global NoPE paged KV pool (`[num_blocks, 16, local_kv_heads, row_bytes]`).
struct MuseGlobalKvLayer {
    k_cache: DeviceBuffer,
    v_cache: DeviceBuffer,
}

/* ========================================================================= */
/* 4b. Dual-Pool Muse V5 SSD Prefix Cache Helpers (`KvReplicaGroup` + SWA)   */
/* ========================================================================= */

/// Compute Muse-Glimmer's `KvReplicaGroup` (`dcp = 1`, `total_kv_heads = 2` by default):
/// - TP4: 2 groups (`{0, 1}` leader `0`, `{2, 3}` leader `2`) -> **2x less SSD space & IO**.
/// - TP8: 2 groups (`{0..3}` leader `0`, `{4..7}` leader `4`) -> **4x less SSD space & IO**.
/// - TP1/TP2: independent per-rank storage (`dedup_active = false`, `is_leader = true`).
#[inline]
pub fn muse_v5_replica_group(rank: u32, tp: u32, total_kv_heads: u32) -> KvReplicaGroup {
    KvReplicaGroup::compute(rank, tp.max(1), 1, total_kv_heads.max(1))
}

/// Derive a V5-compliant 64-hex SHA-256 identity scoped to a `KvReplicaGroup` so sibling ranks
/// inside the same replica group share identical keys/identities while distinct KV-head groups
/// (e.g. TP4 group 0 vs group 1) never collide.
pub fn muse_v5_group_identity(base_identity: &str, group: KvReplicaGroup) -> String {
    sha256_hex(
        format!(
            "muse_glimmer:v5:id:{base_identity}:g={}/{}",
            group.group_id,
            group.num_groups()
        )
        .as_bytes(),
    )
}

/// Maximum unique recent tokens tracked per sequence for deterministic repetition penalty
/// (matches `qwen4_full.rs::MAX_GPU_PENALTY_LEN` / `BoundedPenaltyTracker`).
const MUSE_MAX_PENALTY_TOKENS: usize = 1024;

/// Deterministic bounded-recency token tracker for per-sequence repetition penalty (replaces
/// non-deterministic `HashSet<u32>` truncation on long generations, QA-H P2-3).
#[derive(Debug, Clone)]
struct MuseBoundedPenaltyTracker {
    cap: usize,
    gen: u64,
    order: VecDeque<(u32, u64)>,
    latest: HashMap<u32, u64>,
}

impl MuseBoundedPenaltyTracker {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            gen: 0,
            order: VecDeque::new(),
            latest: HashMap::new(),
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.gen = 0;
        self.order.clear();
        self.latest.clear();
    }

    #[allow(dead_code)]
    #[inline]
    fn is_empty(&self) -> bool {
        self.latest.is_empty()
    }

    #[allow(dead_code)]
    #[inline]
    fn len(&self) -> usize {
        self.latest.len()
    }

    #[allow(dead_code)]
    #[inline]
    fn contains(&self, tok: &u32) -> bool {
        self.latest.contains_key(tok)
    }

    #[inline]
    fn insert(&mut self, tok: u32) {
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
        if self.order.len() > self.cap.saturating_mul(2) {
            let latest = &self.latest;
            self.order
                .retain(|&(t, tg)| latest.get(&t).copied() == Some(tg));
        }
    }

    /// Return tracked unique tokens in deterministic most-recent-first order (bounded by `cap`).
    fn recent_tokens_u32(&self) -> Vec<u32> {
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


/* ========================================================================= */
/* 5. Decode CUDA Graph IO & Eager Pinned Staging Buffers                    */
/* ========================================================================= */

struct MuseEagerPins {
    meta_buf: PinnedBuffer,
    ready_event: CudaEvent,
    in_flight: bool,
}

impl MuseEagerPins {
    fn new(runtime: &Arc<CudaRuntime>) -> Result<Self> {
        let meta_buf = PinnedBuffer::new(Arc::clone(runtime), 256 * 1024)?;
        let ready_event = runtime.create_event()?;
        Ok(Self {
            meta_buf,
            ready_event,
            in_flight: false,
        })
    }

    fn wait_ready(&mut self) -> Result<()> {
        if self.in_flight {
            self.ready_event.synchronize()?;
            self.in_flight = false;
        }
        Ok(())
    }

    fn ensure_cap(&mut self, runtime: &Arc<CudaRuntime>, needed: usize) -> Result<()> {
        if needed > self.meta_buf.len() {
            self.wait_ready()?;
            let new_cap = needed.next_power_of_two().max(256 * 1024);
            self.meta_buf = PinnedBuffer::new(Arc::clone(runtime), new_cap)?;
        }
        Ok(())
    }
}

/// Persistent GPU + pinned host IO slots for single-graph Decode CUDA Graph capture & replay
/// (`batch in {1,2,4,8,16}` and DFlash-2 verify width up to `64` tokens).
struct MuseDecodeGraphIO {
    max_seqs: usize,
    max_tokens: usize,
    max_blocks_per_seq: usize,
    max_extract_k: usize,
    q_extract_chunk_width: usize,
    // Persistent device inputs
    d_token_ids: DeviceBuffer,          // I32 [max_tokens]
    d_positions: DeviceBuffer,          // I32 [max_tokens]
    d_verify_seq_lens: DeviceBuffer,    // I32 [max_tokens] (`pos[t] + 1` for Split-KV verify decode)
    d_swa_tok_slots: DeviceBuffer,      // I32 [max_tokens]
    d_global_slots_i32: DeviceBuffer,   // I32 [max_tokens]
    d_cu_seqlens: DeviceBuffer,         // I32 [max_seqs + 1]
    d_seq_lens: DeviceBuffer,           // I32 [max_seqs]
    d_seq_swa_slots: DeviceBuffer,      // I32 [max_seqs]
    d_block_table: DeviceBuffer,        // I32 [max_seqs * max_blocks_per_seq]
    d_tok_block_table: DeviceBuffer,    // I32 [max_tokens * max_blocks_per_seq] (Global Split-KV verify)
    d_q_extract_indices: DeviceBuffer,  // I32 [max_tokens * (q_dim_local / chunk)]
    d_q_extract_count: DeviceBuffer,    // U32 [1]
    d_fa2_split_scratch: DeviceBuffer,  // FP32 Split-KV decode scratch (sized for `max_tokens`)
    // Persistent device outputs
    d_dflash_aux: DeviceBuffer,         // FP16 [max_tokens, 5 * 6656]
    d_out_ids: DeviceBuffer,            // I32 [max_tokens]
    d_out_vals: DeviceBuffer,           // FP32 [max_tokens]
    d_out_topk_ids: DeviceBuffer,       // I32 [max_tokens * max_extract_k]
    d_out_topk_vals: DeviceBuffer,      // FP32 [max_tokens * max_extract_k]
    // Pinned host staging
    h_meta: PinnedBuffer,
    h_out_ids: PinnedBuffer,
    h_out_vals: PinnedBuffer,
    h_out_topk_ids: PinnedBuffer,
    h_out_topk_vals: PinnedBuffer,
    // Prepared metadata for `run_decode_graph_body` -> `finish_decode_graph_outputs`
    prepared_total_tokens: usize,
    prepared_num_seqs: usize,
    prepared_max_q_len: usize,
    prepared_uniform_verify_m: usize,
    prepared_is_all_single_token: bool,
    prepared_is_long_ctx: bool,
    prepared_use_topk: bool,
    prepared_extract_k: usize,
    prepared_swa_slots: Vec<usize>,
    prepared_row_offsets: Vec<usize>,
    prepared_start_positions: Vec<u32>,
    prepared_seq_lens: Vec<usize>,
    prepared_step_start: Instant,
}

impl MuseDecodeGraphIO {
    fn allocate(
        runtime: &Arc<CudaRuntime>,
        shard: &MuseTpShardLayout,
        hidden_size: usize,
        max_blocks_per_seq: usize,
        num_sms: u32,
    ) -> Result<Self> {
        let max_seqs = MUSE_MAX_DECODE_GRAPH_SEQS;
        let max_tokens = MUSE_MAX_DECODE_GRAPH_TOKENS;
        let max_blocks = max_blocks_per_seq.max(64);
        let max_extract_k = MUSE_STOCHASTIC_EXTRACT_K.min(shard.vocab_local).max(1);
        let chunk_w = if shard.q_dim_local % 256 == 0 && shard.qkv_gate_dim_local % 256 == 0 {
            256usize
        } else {
            MUSE_HEAD_DIM
        };
        let q_chunks_per_tok = shard.q_dim_local / chunk_w;
        let stride_chunks_per_tok = shard.qkv_gate_dim_local / chunk_w;
        let mut q_idx_host = Vec::with_capacity(max_tokens * q_chunks_per_tok);
        for t in 0..max_tokens {
            for c in 0..q_chunks_per_tok {
                q_idx_host.push((t * stride_chunks_per_tok + c) as i32);
            }
        }
        let mut d_q_extract_indices =
            runtime.alloc_device(q_idx_host.len().max(1) * std::mem::size_of::<i32>())?;
        d_q_extract_indices.copy_from_host(bytemuck::cast_slice(&q_idx_host))?;
        let mut d_q_extract_count = runtime.alloc_device(std::mem::size_of::<u32>())?;
        d_q_extract_count.copy_from_host(&0u32.to_le_bytes())?;

        // Sized for 1792 token-splits (`64 * 28`: `7.05 MiB` on TP4 / `14.11 MiB` on TP2),
        // covering 1-wave `56` and 2-wave `112` splits on 56-SM T10 across `t = 1..=64` with zero OOM risk!
        let split_bytes =
            sm75_fa2_d128_decode_scratch_bytes_56sm(max_tokens, shard.q_local, 28).max(256);
        debug_assert!((1..=max_tokens).all(|t| {
            [false, true].into_iter().all(|long_ctx| {
                sm75_fa2_d128_decode_scratch_bytes_56sm(
                    t,
                    shard.q_local,
                    muse_fa2_verify_decode_splits(t, num_sms, long_ctx) as usize,
                ) <= split_bytes
            })
        }));

        let meta_bytes = (max_tokens * 4
            + max_tokens * 4
            + max_tokens * 4
            + max_tokens * 4
            + max_tokens * 4
            + (max_seqs + 1) * 4
            + max_seqs * 4
            + max_seqs * 4
            + max_seqs * max_blocks * 4
            + 512)
            .next_power_of_two();

        Ok(Self {
            max_seqs,
            max_tokens,
            max_blocks_per_seq: max_blocks,
            max_extract_k,
            q_extract_chunk_width: chunk_w,
            d_token_ids: runtime.alloc_device(max_tokens * 4)?,
            d_positions: runtime.alloc_device(max_tokens * 4)?,
            d_verify_seq_lens: runtime.alloc_device(max_tokens * 4)?,
            d_swa_tok_slots: runtime.alloc_device(max_tokens * 4)?,
            d_global_slots_i32: runtime.alloc_device(max_tokens * 4)?,
            d_cu_seqlens: runtime.alloc_device((max_seqs + 1) * 4)?,
            d_seq_lens: runtime.alloc_device(max_seqs * 4)?,
            d_seq_swa_slots: runtime.alloc_device(max_seqs * 4)?,
            d_block_table: runtime.alloc_device(max_seqs * max_blocks * 4)?,
            d_tok_block_table: runtime.alloc_device(max_tokens * max_blocks * 4)?,
            d_q_extract_indices,
            d_q_extract_count,
            d_fa2_split_scratch: runtime.alloc_device(split_bytes)?,
            d_dflash_aux: runtime.alloc_device(
                max_tokens * MUSE_DFLASH2_TARGET_LAYERS.len() * hidden_size * 2,
            )?,
            d_out_ids: runtime.alloc_device(max_tokens * 4)?,
            d_out_vals: runtime.alloc_device(max_tokens * 4)?,
            d_out_topk_ids: runtime.alloc_device(max_tokens * max_extract_k * 4)?,
            d_out_topk_vals: runtime.alloc_device(max_tokens * max_extract_k * 4)?,
            h_meta: PinnedBuffer::new(Arc::clone(runtime), meta_bytes)?,
            h_out_ids: PinnedBuffer::new(Arc::clone(runtime), max_tokens * 4)?,
            h_out_vals: PinnedBuffer::new(Arc::clone(runtime), max_tokens * 4)?,
            h_out_topk_ids: PinnedBuffer::new(Arc::clone(runtime), max_tokens * max_extract_k * 4)?,
            h_out_topk_vals: PinnedBuffer::new(Arc::clone(runtime), max_tokens * max_extract_k * 4)?,
            prepared_total_tokens: 0,
            prepared_num_seqs: 0,
            prepared_max_q_len: 1,
            prepared_uniform_verify_m: 0,
            prepared_is_all_single_token: true,
            prepared_is_long_ctx: false,
            prepared_use_topk: false,
            prepared_extract_k: 1,
            prepared_swa_slots: Vec::new(),
            prepared_row_offsets: Vec::new(),
            prepared_start_positions: Vec::new(),
            prepared_seq_lens: Vec::new(),
            prepared_step_start: Instant::now(),
        })
    }
}

const PACK_LOG_TARGET: &str = module_path!();
mod weight_pack;

/* ========================================================================= */
/* 7. Native 52-Layer `MuseGlimmerGpuRunner`                                 */
/* ========================================================================= */

struct MuseStepView {
    total_tokens: usize,
    num_seqs: usize,
    max_q_len: usize,
    uniform_verify_m: usize,
    table_width: usize,
    is_all_single_token: bool,
    is_long_ctx: bool,
    in_cuda_graph: bool,
    compute_lm_head: bool,
    lm_head_all_rows: bool,
    use_topk_extract: bool,
    compute_lse_host_softcap: bool,
    extract_k: usize,
    d_token_ids: *const i32,
    d_positions: *const i32,
    d_verify_seq_lens: *const i32,
    d_swa_tok_slots: *const i32,
    d_global_slots_i32: *const i32,
    d_cu_seqlens: *const i32,
    d_seq_lens: *const i32,
    d_seq_swa_slots: *const i32,
    d_block_table: *const i32,
    d_tok_block_table: *const i32,
    d_tok_seq_idx: *const i32,
    swa_expanded_ring_cap: usize,
    d_q_extract_indices: *const i32,
    d_q_extract_count: *const u32,
    d_fa2_split_scratch: *mut c_void,
    d_dflash_aux: *mut c_void,
    d_out_ids: *mut i32,
    d_out_vals: *mut f32,
    d_out_topk_ids: *mut i32,
    d_out_topk_vals: *mut f32,
}

struct MuseEagerMeta<'a> {
    plan: &'a StepPlan,
    h_cu_seqlens: &'a [i32],
    row_offsets: &'a [usize],
    swa_slots: &'a [usize],
    seq_start_positions: &'a [usize],
    seq_end_positions: &'a [usize],
}

struct MusePingPongPlan {
    hp_ar: Arc<HostPinnedAllReduceState>,
    /// `None` for single-sequence token split (`num_seqs == 1`);
    /// `Some(s_split)` for multi-sequence boundary split (`0..s_split` vs `s_split..num_seqs`).
    seq_split: Option<usize>,
    t_a: usize,
    t_b: usize,
    max_q_a: usize,
    max_q_b: usize,
}

/// Native SM75 52-layer `Muse-Glimmer-1.5-30B-NVFP4` GPU engine runner.
pub struct MuseGlimmerGpuRunner {
    config: Sm75Config,
    geom: ModelGeometry,
    meta: MuseRuntimeMeta,
    shard: MuseTpShardLayout,
    rank: usize,
    tp: usize,
    device_id: i32,
    num_sms: u32,
    pix_group_size: u32,
    kv_dtype: KvCacheDType,
    runtime: Arc<CudaRuntime>,
    aot: Arc<Sm75AotLibrary>,
    cublas: Arc<Mutex<CublasHandle>>,
    stream: CudaStream,
    active_copy: Option<crate::peer_kv::ActiveCopy>,
    peer_copy: Option<crate::peer_kv::RankCopy>,
    arena: StaticArena,
    nccl_comm: Option<Mutex<NcclComm>>,
    p2p_buffers: Option<P2pScratchBuffers>,
    tp_sync: Arc<TpSyncState>,
    has_pcie_switch_full_mesh: bool,
    prefill_ar_route: PrefillCollectiveRoute,
    host_pinned_ar: Option<Arc<HostPinnedAllReduceState>>,
    humming_locks: DeviceBuffer,          // I32 [65536] zeroed for Stream-K NVFP4 GEMM
    // Weights
    embed_tokens: MuseEmbedTable,
    unit_ones_fp16: DeviceBuffer,         // [6656] FP16 all 1.0 (for multimodal post-scatter embed_norm)
    layer0_input_norm_f16: DeviceBuffer,  // [6656] FP16 pre-offset (1.0 + w)
    final_norm_f16: DeviceBuffer,         // [6656] FP16 plain (NEVER +1.0!)
    lm_head_tp: MuseLinearWeight,
    layers: Vec<MuseLayerWeights>,
    // Hybrid KV caches (Pool 1A SWA ring + Pool 1B Global paged)
    swa_pool: MuseSwaRingPool,
    global_kv: Vec<MuseGlobalKvLayer>,
    swa_ring_cap: usize,
    max_swa_slots: usize,
    max_prefill_chunk_tokens: usize,
    swa_ring_slots: Vec<i32>,
    allocated_kv_blocks: u64,
    weights_vram_bytes: u64,
    kv_vram_bytes: u64,
    // Persistent Decode CUDA Graph IO & eager staging
    graph_io: MuseDecodeGraphIO,
    eager_pins: MuseEagerPins,
    eager_dflash_aux: Option<DeviceBuffer>,
    eager_dflash_aux_cap_tokens: usize,
    last_dflash_aux_tokens: usize,
    dflash2_capture_enabled: bool,
    // Worker-colocated GPU DFlash-2 speculative drafter (`Muse-Glimmer-1.5-30B-NVFP4-assistant`)
    dflash2: Option<Box<Qwen4DFlash2GpuDrafter>>,
    // Per-sequence deterministic bounded-recency token history for repetition penalty (max 1024).
    seq_seen_tokens: Vec<MuseBoundedPenaltyTracker>,
    slot_owner: Vec<Option<u64>>,
    grammar_mask_hook: Option<GrammarMaskHook>,
    pack_cache_status: PackCacheStatus,
    // Ephemeral ViT-G/14 (Rank 0 on-demand; 0 GiB VRAM idle)
    vision_holder: Option<Mutex<MuseVisionHolder>>,
    // Optional L3 V5 SSD Prefix Cache handle (leader-only Pool 1B Global + Pool 1A SwaRing(2064))
    ssd_v5: Option<MuseV5SsdHandle>,
}

impl std::fmt::Debug for MuseGlimmerGpuRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MuseGlimmerGpuRunner")
            .field("rank", &self.rank)
            .field("tp", &self.tp)
            .field("device_id", &self.device_id)
            .field("layers", &self.layers.len())
            .field("kv_dtype", &self.kv_dtype)
            .field("allocated_kv_blocks", &self.allocated_kv_blocks)
            .field("weights_vram_bytes", &self.weights_vram_bytes)
            .field("kv_vram_bytes", &self.kv_vram_bytes)
            .field("prefill_ar_route", &self.prefill_ar_route)
            .field("host_pinned_ar", &self.host_pinned_ar.is_some())
            .field("dflash2_capture_enabled", &self.dflash2_capture_enabled)
            .field("dflash2_active", &self.dflash2.is_some())
            .field("ssd_v5_enabled", &self.ssd_v5.is_some())
            .finish()
    }
}


mod forward;
mod model_forward;
mod ssd_v5;
mod weights;
use ssd_v5::*;
use weights::*;

impl MuseGlimmerGpuRunner {
    pub fn allocated_kv_blocks(&self) -> u64 {
        self.allocated_kv_blocks
    }

    pub fn weights_vram_bytes(&self) -> u64 {
        self.weights_vram_bytes
    }

    pub fn kv_vram_bytes(&self) -> u64 {
        self.kv_vram_bytes
    }

    pub fn shard_layout(&self) -> MuseTpShardLayout {
        self.shard
    }

    pub fn runtime_meta(&self) -> &MuseRuntimeMeta {
        &self.meta
    }

    // Physical ring order, identical to the V5 [layer][K,V][row] payload.
    // The caller keeps the slot and host bytes alive through stream completion.
    fn visit_swa_slot(
        &self,
        slot: usize,
        bytes: usize,
        mut visit: impl FnMut(*mut c_void, std::ops::Range<usize>) -> Result<()>,
    ) -> Result<()> {
        let planes = self.swa_pool.num_layers() * 2;
        let row = self.shard.kv_local * self.meta.head_dim * 2;
        let stride = self.swa_ring_cap * row;
        if slot >= self.max_swa_slots || planes == 0 || row == 0 || bytes == 0
            || bytes % (planes * row) != 0 || bytes / planes > stride
        {
            return Err(Sm75Error::Internal("invalid Muse SWA boundary geometry".into()));
        }
        let span = bytes / planes;
        let mut offset = 0;
        for layer in 0..self.swa_pool.num_layers() {
            let (k, v) = self.swa_pool.layer_ptrs(layer);
            for ptr in [k, v] {
                let base = (ptr as *mut u8).wrapping_add(slot * stride).cast();
                visit(base, offset..offset + span)?;
                offset += span;
            }
        }
        Ok(())
    }

    pub fn set_swa_ring_slots(&mut self, slots: Vec<i32>) {
        self.swa_ring_slots = slots;
    }

    pub fn set_dflash2_capture_enabled(&mut self, enabled: bool) {
        self.dflash2_capture_enabled = enabled;
    }

    #[inline]
    pub fn dflash2_capture_enabled(&self) -> bool {
        self.dflash2_capture_enabled
    }

    #[inline]
    pub fn dflash2_target_layers(&self) -> &'static [u32] {
        &MUSE_DFLASH2_TARGET_LAYERS
    }

    #[inline]
    pub fn dflash2_active(&self) -> bool {
        self.dflash2.is_some()
    }

    #[inline]
    pub fn prefill_ar_route(&self) -> PrefillCollectiveRoute {
        self.prefill_ar_route
    }

    /// Reset per-sequence slot ownership, repetition history, and DFlash-2 drafter KV state
    /// (called on slot reuse or request cancellation/completion so finished requests never leak state).
    pub fn reset_seq_slot(&mut self, swa_slot: usize) {
        if swa_slot < self.max_swa_slots {
            let prev_owner = self.slot_owner[swa_slot].take();
            self.seq_seen_tokens[swa_slot].clear();
            if let Some(ref mut drafter) = self.dflash2 {
                drafter.reset_seq_slot(swa_slot as u32);
                if let Some(old_id) = prev_owner {
                    if old_id != 0 {
                        drafter.adaptive_controller_mut().remove_seq(old_id);
                    }
                }
            }
        }
    }

    /// Return the device pointer and captured token count for the most recent `[T, 5, 6656]` FP16
    /// DFlash-2 pre-`input_layernorm` residual tap buffer.
    pub fn last_dflash_aux_device_ptr(&self) -> (*const c_void, usize) {
        if !self.dflash2_capture_enabled || self.last_dflash_aux_tokens == 0 {
            return (std::ptr::null(), 0);
        }
        if let Some(ref b) = self.eager_dflash_aux {
            if self.last_dflash_aux_tokens <= self.eager_dflash_aux_cap_tokens {
                return (b.as_ptr(), self.last_dflash_aux_tokens);
            }
        }
        (
            self.graph_io.d_dflash_aux.as_ptr(),
            self.last_dflash_aux_tokens.min(self.graph_io.max_tokens),
        )
    }

    /// Encode images lazily via Rank-0 Ephemeral ViT-G/14 (`SM75_VISION=ephemeral` -> 0 GiB VRAM idle).
    pub fn encode_images(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        let holder_lock = self.vision_holder.as_ref().ok_or_else(|| {
            Sm75Error::Vision(format!(
                "MuseGlimmerGpuRunner vision encoder unavailable on rank={} (enabled on rank 0 when SM75_VISION!=0)",
                self.rank
            ))
        })?;
        let mut holder = holder_lock
            .lock()
            .map_err(|_| Sm75Error::Internal("MuseVisionHolder mutex poisoned".to_string()))?;
        let vit = holder.ensure_loaded()?;
        vit.encode_images(images)
    }

    fn ensure_eager_dflash_aux(&mut self, total_tokens: usize) -> Result<*mut c_void> {
        if !self.dflash2_capture_enabled {
            return Ok(std::ptr::null_mut());
        }
        if total_tokens > self.eager_dflash_aux_cap_tokens {
            let cap = total_tokens.next_power_of_two().max(64);
            let bytes = cap * MUSE_DFLASH2_TARGET_LAYERS.len() * self.meta.hidden_size * 2;
            self.eager_dflash_aux = Some(self.runtime.alloc_device(bytes)?);
            self.eager_dflash_aux_cap_tokens = cap;
        }
        Ok(self
            .eager_dflash_aux
            .as_ref()
            .map(|b| b.raw_mut_ptr())
            .unwrap_or(std::ptr::null_mut()))
    }

    #[inline]
    fn resolve_seq_swa_slot(&self, s_idx: usize, seq: &SequenceStep) -> Result<usize> {
        let raw_slot = if seq.swa_ring_slot >= 0 {
            seq.swa_ring_slot as usize
        } else if let Some(&mapped) = self.swa_ring_slots.get(s_idx).filter(|&&s| s >= 0) {
            mapped as usize
        } else if seq.gdn_state_slot >= 0 {
            seq.gdn_state_slot as usize
        } else {
            s_idx
        };
        if raw_slot >= self.max_swa_slots {
            return Err(Sm75Error::InvalidConfig(format!(
                "Muse SWA ring slot {raw_slot} out of bounds for max_swa_slots={} (seq_id={}, s_idx={s_idx})",
                self.max_swa_slots, seq.seq_id
            )));
        }
        Ok(raw_slot)
    }

}

#[inline]
fn muse_encode_graph_bucket_key(
    total_tokens: usize,
    num_seqs: usize,
    max_q_len: usize,
    extract_k: usize,
    is_spec_verify: bool,
    use_topk: bool,
    is_long_ctx: bool,
) -> usize {
    (total_tokens << 29)
        | ((num_seqs & 0xFF) << 21)
        | ((max_q_len & 0xFF) << 13)
        | ((extract_k & 0x3FF) << 3)
        | (usize::from(is_long_ctx) << 2)
        | (usize::from(is_spec_verify) << 1)
        | usize::from(use_topk)
}

/// Partition an arbitrary Prefill `StepPlan` into sequential sub-chunks where EVERY sub-chunk
/// strictly satisfies `seq.token_ids.len() <= max_q_per_seq` (`<= 2048`) and
/// `sum(token_ids.len()) <= max_total_tokens` (P0-1 & P0-2).
pub fn build_muse_prefill_subchunks(
    plan: &StepPlan,
    max_q_per_seq: usize,
    max_total_tokens: usize,
) -> Vec<(StepPlan, Vec<usize>)> {
    let q_cap = max_q_per_seq.max(1);
    let tot_cap = max_total_tokens.max(1);
    let num_seqs = plan.sequences.len();
    let mut cursors = vec![0usize; num_seqs];
    let mut vis_per_seq_offset = Vec::with_capacity(num_seqs);
    let mut vis_acc = 0usize;
    for seq in &plan.sequences {
        vis_per_seq_offset.push(vis_acc);
        vis_acc += seq.vision_token_positions.len();
    }

    let mut chunks = Vec::new();
    let hidden_dim = plan
        .vision
        .as_ref()
        .and_then(|vb| {
            if vis_acc > 0 && vb.patch_embeds_f16.len() % vis_acc == 0 {
                Some(vb.patch_embeds_f16.len() / vis_acc)
            } else {
                None
            }
        })
        .unwrap_or(MUSE_HIDDEN_SIZE);

    loop {
        let mut sub_seqs = Vec::new();
        let mut orig_indices = Vec::new();
        let mut sub_vis_embeds = Vec::new();
        let mut budget = tot_cap;

        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let c0 = cursors[s_idx];
            if c0 >= seq.token_ids.len() || budget == 0 {
                continue;
            }
            let take = (seq.token_ids.len() - c0).min(q_cap).min(budget);
            let c1 = c0 + take;
            let orig_start = seq.context_len.saturating_sub(seq.token_ids.len() as u32);
            let sub_ctx_len = orig_start.saturating_add(c1 as u32);

            let sub_slots = if seq.slot_mapping.len() >= c1 {
                seq.slot_mapping[c0..c1].to_vec()
            } else if !seq.slot_mapping.is_empty() && c0 < seq.slot_mapping.len() {
                seq.slot_mapping[c0..seq.slot_mapping.len()].to_vec()
            } else {
                Vec::new()
            };

            let mut sub_vis_pos = Vec::new();
            if let Some(ref vb) = plan.vision {
                let seq_vis_base = vis_per_seq_offset[s_idx];
                for (vi, &vp) in seq.vision_token_positions.iter().enumerate() {
                    let vp_u = vp as usize;
                    if vp_u >= c0 && vp_u < c1 {
                        let emb_idx = seq_vis_base + vi;
                        let e0 = emb_idx.saturating_mul(hidden_dim);
                        let e1 = e0.saturating_add(hidden_dim);
                        if e1 <= vb.patch_embeds_f16.len() {
                            sub_vis_pos.push((vp_u - c0) as u32);
                            sub_vis_embeds.extend_from_slice(&vb.patch_embeds_f16[e0..e1]);
                        }
                    }
                }
            }

            let mut sub = seq.clone();
            sub.token_ids = seq.token_ids[c0..c1].to_vec();
            sub.context_len = sub_ctx_len;
            sub.slot_mapping = sub_slots;
            sub.vision_token_positions = sub_vis_pos;
            sub.is_final_prefill_chunk = seq.is_final_prefill_chunk && c1 == seq.token_ids.len();

            cursors[s_idx] = c1;
            budget -= take;
            sub_seqs.push(sub);
            orig_indices.push(s_idx);
        }

        if sub_seqs.is_empty() {
            break;
        }
        let sub_total: u32 = sub_seqs.iter().map(|s| s.token_ids.len() as u32).sum();
        let sub_vision = if !sub_vis_embeds.is_empty() {
            let src_vb = plan.vision.as_ref();
            Some(VisionBatch {
                num_images: src_vb.map_or(0, |v| v.num_images),
                tokens_per_image: src_vb.map_or_else(Vec::new, |v| v.tokens_per_image.clone()),
                grid_thw: src_vb.map_or_else(Vec::new, |v| v.grid_thw.clone()),
                patch_embeds_f16: sub_vis_embeds,
                deepstack_embeds: Vec::new(),
                mrope_pos_ids: [Vec::new(), Vec::new(), Vec::new()],
                mrope_position_delta: src_vb.map_or(0, |v| v.mrope_position_delta),
                mm_block_hashes: src_vb.map_or_else(Vec::new, |v| v.mm_block_hashes.clone()),
            })
        } else {
            None
        };
        let sub_plan = StepPlan {
            step_id: plan.step_id,
            sequences: sub_seqs,
            total_tokens: sub_total,
            is_pure_decode: plan.is_pure_decode && chunks.is_empty(),
            spec_k: plan.spec_k,
            vision: sub_vision,
        };
        chunks.push((sub_plan, orig_indices));
    }

    chunks
}

/* ========================================================================= */
/* 8. Deterministic MockCpu Reference Model (`MuseGlimmerModel`)             */
/* ========================================================================= */

/// Deterministic 52-layer mock/CPU reference `ModelForward` for `Muse-Glimmer-1.5-30B-NVFP4`
/// (used by `build_model` for scheduler, Pool 1A SWA ring, DFlash-2 tap, and zero-NCCL decode tests).
pub struct MuseGlimmerModel {
    ctx: ModelExecutionContext,
    geom: ModelGeometry,
    meta: MuseRuntimeMeta,
    last_trace: StepExecTrace,
    last_aux_hidden: HashMap<u32, [f32; 8]>,
    swa_ring_pos: HashMap<usize, u32>,
}

impl std::fmt::Debug for MuseGlimmerModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MuseGlimmerModel")
            .field("rank", &self.ctx.rank)
            .field("layers", &self.meta.num_layers)
            .field("swa_layers", &self.meta.swa_layer_count())
            .field("global_layers", &self.meta.global_layer_count())
            .finish()
    }
}

impl MuseGlimmerModel {
    pub fn new(ctx: ModelExecutionContext) -> Result<Self> {
        if ctx.config.arch != ModelArch::MuseGlimmer15_30B {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseGlimmerModel requires ModelArch::MuseGlimmer15_30B, got {:?}",
                ctx.config.arch
            )));
        }
        let geom = ModelGeometry::muse_glimmer_1_5_30b();
        let meta = MuseRuntimeMeta::default();
        Ok(Self {
            ctx,
            geom,
            meta,
            last_trace: StepExecTrace::default(),
            last_aux_hidden: HashMap::new(),
            swa_ring_pos: HashMap::new(),
        })
    }

    pub fn last_trace(&self) -> &StepExecTrace {
        &self.last_trace
    }

    pub fn last_aux_hidden_states(&self) -> &HashMap<u32, [f32; 8]> {
        &self.last_aux_hidden
    }
}

impl ModelForward for MuseGlimmerModel {
    fn geometry(&self) -> &ModelGeometry {
        &self.geom
    }

    fn forward_step(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        if plan.sequences.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "MuseGlimmerModel::forward_step called with empty StepPlan".to_string(),
            ));
        }
        self.ctx.arena.reset();
        let total_tokens = plan
            .sequences
            .iter()
            .map(|s| s.token_ids.len())
            .sum::<usize>()
            .max(1);
        let swa_pool_ptr = self.ctx.kv_pools.ptr_for(KvPoolKind::SwaRing);
        let global_pool_ptr = self.ctx.kv_pools.ptr_for(KvPoolKind::MainAttention);
        let _ = (swa_pool_ptr, global_pool_ptr);

        let mut trace = StepExecTrace {
            step_id: plan.step_id,
            total_tokens: total_tokens as u32,
            is_pure_decode: plan.is_pure_decode,
            used_real_aot_kernels: self.ctx.can_dispatch_real_aot(),
            used_mrope_3d: false,
            ..Default::default()
        };
        let mut aux_hidden = HashMap::new();
        let mut state_salt = 0x4D55_5345_0052_0001u64;

        let max_slots = (self.ctx.config.max_num_seqs as usize)
            .clamp(1, MAX_MUSE_SWA_RING_SLOTS as usize);
        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let swa_slot = if seq.swa_ring_slot >= 0 {
                seq.swa_ring_slot as usize
            } else if let Some(&m) = self.ctx.swa_ring_slots.get(s_idx).filter(|&&v| v >= 0) {
                m as usize
            } else {
                s_idx
            };
            if swa_slot >= max_slots {
                return Err(Sm75Error::InvalidConfig(format!(
                    "MuseGlimmerModel SWA ring slot {swa_slot} out of bounds for max_slots={max_slots} (seq_id={})",
                    seq.seq_id
                )));
            }
            self.swa_ring_pos
                .insert(swa_slot, seq.context_len % MUSE_SWA_RING_CAP);
            state_salt = splitmix64(state_salt ^ seq.seq_id ^ ((swa_slot as u64) << 8));
        }

        for l in 0..self.meta.num_layers {
            let l_u32 = l as u32;
            let is_global = self.meta.is_global_layer(l);
            let tapped = MUSE_DFLASH2_TARGET_LAYERS.contains(&l_u32);
            if tapped {
                let first_tok = plan.sequences[0]
                    .token_ids
                    .last()
                    .copied()
                    .unwrap_or(0);
                aux_hidden.insert(l_u32, mock_layer_aux_hidden(l_u32, first_tok, state_salt));
                trace.aux_tapped_layers.push(l_u32);
            }

            // SAFETY: Rank-local buffers cover the scheduled rows and outlive stream execution.
            let (used_p2p, used_nccl) = unsafe {
                self.ctx.collective_allreduce_residual_norm(
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    total_tokens as i64,
                    self.meta.hidden_size as i32,
                    self.meta.post_norm_eps,
                    plan.is_pure_decode,
                )
            }?;
            if used_p2p {
                trace.p2p_allreduce_calls += 1;
            }
            if used_nccl {
                trace.nccl_allreduce_calls += 1;
            }
            trace.attn_layers_executed += 1;
            trace.layer_records.push(LayerExecRecord {
                layer_idx: l_u32,
                is_attention: true,
                ran_hc_sp_prefill: false,
                ran_ple_engram: false,
                ran_deepstack_inject: false,
                ran_gdn_chunked: false,
                ran_gdn_recurrent: false,
                ran_qsa_pipeline: false,
                ran_flash_attn_causal: is_global,
                ran_dcp_lse_reduce: false,
                ran_moe_watch_your_norms: false,
                ran_dense_mlp: true,
                used_p2p_allreduce: used_p2p,
                used_nccl_allreduce: used_nccl,
                tapped_aux_hidden: tapped,
            });
        }

        let mut next_token_ids = Vec::with_capacity(plan.sequences.len());
        let mut target_probs = Vec::with_capacity(plan.sequences.len());
        let mut emitted_tokens = Vec::with_capacity(plan.sequences.len());
        for seq in &plan.sequences {
            let last_tok = seq.token_ids.last().copied().unwrap_or(0);
            let (tok, prob) = mock_predict_next_token(
                ModelArch::MuseGlimmer15_30B,
                last_tok,
                seq.context_len,
                state_salt,
                self.meta.vocab_size as u32,
                &seq.sampling,
            );
            next_token_ids.push(tok);
            target_probs.push(prob);
            emitted_tokens.push(vec![tok]);
        }

        self.last_trace = trace;
        self.last_aux_hidden = aux_hidden;

        Ok(ForwardOutput {
            next_token_ids,
            target_probs,
            aux_hidden_layer_ids: MUSE_DFLASH2_TARGET_LAYERS.to_vec(),
            emitted_tokens,
            accepted_drafts: vec![0; plan.sequences.len()],
            committed_slot_idx: vec![0; plan.sequences.len()],
            next_drafts: vec![Vec::new(); plan.sequences.len()],
            emitted_logprobs: vec![Vec::new(); plan.sequences.len()],
        })
    }
}

/* ========================================================================= */
/* 9. Unit Tests (TP1/2/4/8 Sharding, PackMeta Serde, 7 Math Invariants)     */
/* ========================================================================= */


#[cfg(test)]
mod tests;
