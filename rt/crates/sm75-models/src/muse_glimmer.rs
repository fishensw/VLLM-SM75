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
    DeviceBuffer, NcclComm, PinnedBuffer, PinnedRing, StaticArena,
};
use sm75_kvcache::{
    sha256_hex, AdmitOutcome, AlignedBuf, BlobRef, DedupRegistry, DiskCheckpointManifest,
    KvCacheManager, KvReplicaGroup, ModelPayloadManifest, MuseGlimmerPayloadManifest,
    OwnedBlobRead, StreamBatchTelemetry, Terminal, TicketId, TicketState, V5DiskPrefixStore,
    V5WriteCoordinator,
};
use sm75_loader::{
    bf16_bits_to_f32, compute_model_pack_key, f16_bits_to_f32, f32_to_f16_bits_clamped,
    fp8_e4m3fn_to_f32, pack_cache_disabled_from_env, pack_cache_miss_status,
    transform_humming_nvfp4_weight_scale, CheckpointKind, LayerPrecision, LoadedGpuTensor,
    ModelPackBuilder, ModelPackHydrator, ModelPackKey, ModelPackSpec, Nvfp4PackedRecord,
    PackTensorInput, RealCheckpointInspector, SafeDType,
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

/// Derive a V5-compliant 64-hex SHA-256 checkpoint key from an engine-supplied
/// `(identity_key, checkpoint_key)` scoped to a `KvReplicaGroup` (independent of `is_on_grid`,
/// so `export_ssd_v5_checkpoint` and `restore_ssd_v5_checkpoint` always address the exact same key).
pub fn muse_v5_engine_checkpoint_key(
    group_identity: &str,
    checkpoint_key: &str,
    context_len: u32,
    kv_dtype: KvCacheDType,
) -> String {
    sha256_hex(
        format!(
            "muse_glimmer:v5:engine_ckpt:{group_identity}:{checkpoint_key}:len={context_len}:kv={kv_dtype:?}"
        )
        .as_bytes(),
    )
}

/// Derive a V5-compliant 64-hex SHA-256 checkpoint key for `(group_identity, context_len, kv_dtype, prompt_end)`.
pub fn muse_v5_checkpoint_key(
    group_identity: &str,
    context_len: u32,
    kv_dtype: KvCacheDType,
    prompt_end: bool,
) -> String {
    sha256_hex(
        format!(
            "muse_glimmer:v5:ckpt:{group_identity}:len={context_len}:kv={kv_dtype:?}:pe={}",
            u8::from(prompt_end)
        )
        .as_bytes(),
    )
}

/// Maximum Pool 1B Global NoPE KV blocks packed per V5 SSD super-blob in layer-major order
/// `[layer][K_nblks][V_nblks]` (`64` blocks = 1,024 tokens -> only `128` blobs at 131K context
/// instead of `8,192` per-block blobs!).
pub const MUSE_V5_BLOCKS_PER_BLOB: usize = 64;

/// Coalesce a slice of non-negative GPU block IDs into maximal contiguous runs
/// `(start_idx, first_block_id, run_len)` where `block_ids[start_idx + j] == first_block_id + j`,
/// turning contiguous KV pages into a single pinned DMA transfer per layer K/V half.
pub(crate) fn muse_v5_contiguous_block_runs(block_ids: &[i32]) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < block_ids.len() {
        let first = block_ids[i] as usize;
        let mut run = 1usize;
        while i + run < block_ids.len()
            && block_ids[i + run] == block_ids[i + run - 1].saturating_add(1)
        {
            run += 1;
        }
        runs.push((i, first, run));
        i += run;
    }
    runs
}

/// Exact byte geometry of a Pool 1A 39-layer `SwaRing(2064)` FP16 snapshot per sequence slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseV5SwaRingSnapshotMeta {
    pub num_swa_layers: usize,
    pub swa_ring_cap: usize,
    pub kv_heads_local: usize,
    pub head_dim: usize,
}

impl MuseV5SwaRingSnapshotMeta {
    #[inline]
    pub fn new(
        num_swa_layers: usize,
        swa_ring_cap: usize,
        kv_heads_local: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            num_swa_layers,
            swa_ring_cap,
            kv_heads_local,
            head_dim,
        }
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.kv_heads_local
            .saturating_mul(self.head_dim)
            .saturating_mul(2)
    }

    #[inline]
    pub fn active_rows_for_context(&self, context_len: usize) -> usize {
        context_len.min(self.swa_ring_cap)
    }

    #[inline]
    pub fn per_layer_half_bytes_for_context(&self, context_len: usize) -> usize {
        self.active_rows_for_context(context_len)
            .saturating_mul(self.row_bytes())
    }

    #[inline]
    pub fn snapshot_bytes_for_context(&self, context_len: usize) -> usize {
        self.num_swa_layers
            .saturating_mul(2)
            .saturating_mul(self.per_layer_half_bytes_for_context(context_len))
    }

    #[inline]
    pub fn full_ring_snapshot_bytes(&self) -> usize {
        self.snapshot_bytes_for_context(self.swa_ring_cap)
    }
}

/// Derive a rank-disjoint V5 `TicketId::request_id` from `(rank, identity_key, checkpoint_key, token_len)`
/// so sibling replica-group leaders sharing a process-wide `V5WriteCoordinator` (e.g. TP4 rank 0 & rank 2)
/// NEVER collide on the same `TicketId`.
#[inline]
pub(crate) fn muse_v5_export_request_id(
    rank: usize,
    identity_key: &str,
    checkpoint_key: &str,
    token_len: u32,
) -> u64 {
    let mut req_hash = (token_len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ ((rank as u64)
            .wrapping_add(1)
            .wrapping_mul(0xBF58_476D_1CE4_E5B9));
    for &b in identity_key.as_bytes().iter().chain(checkpoint_key.as_bytes()) {
        req_hash = splitmix64(req_hash ^ (b as u64));
    }
    req_hash.max(1)
}

/// Resolve `(identity, checkpoint_key)` for Muse V5 SSD store/lookup:
/// - Engine hook (`engine_checkpoint_key = Some(ck)`) with `group.group_id == 0`: uses
///   `(base_identity, ck)` directly so `island.rs::try_restore_ssd_v5_for_request`'s
///   `list_checkpoints(Some(identity_key), ...)` matches Group 0 with 100% key parity.
/// - Engine hook with `group.group_id > 0`: uses `(group_identity, muse_v5_engine_checkpoint_key(...))`
///   with zero collision against Group 0.
/// - Standalone API (`engine_checkpoint_key = None`): uses `(group_identity, muse_v5_checkpoint_key(...))`.
#[inline]
pub fn resolve_muse_v5_identity_and_key(
    base_identity: &str,
    engine_checkpoint_key: Option<&str>,
    group: KvReplicaGroup,
    context_len: u32,
    kv_dtype: KvCacheDType,
    prompt_end: bool,
) -> (String, String) {
    match engine_checkpoint_key {
        Some(ck) if group.group_id == 0 => (base_identity.to_string(), ck.to_string()),
        Some(ck) => {
            let group_identity = muse_v5_group_identity(base_identity, group);
            let key = muse_v5_engine_checkpoint_key(&group_identity, ck, context_len, kv_dtype);
            (group_identity, key)
        }
        None => {
            let group_identity = muse_v5_group_identity(base_identity, group);
            let key = muse_v5_checkpoint_key(&group_identity, context_len, kv_dtype, prompt_end);
            (group_identity, key)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_muse_v5_checkpoint_manifest_with_key(
    base_identity: &str,
    group: KvReplicaGroup,
    identity: String,
    key: String,
    context_len: u32,
    kv_dtype: KvCacheDType,
    prompt_end: bool,
    pool1b_global_nope_kv: Vec<BlobRef>,
    pool1a_swa_ring_snapshot: Option<BlobRef>,
) -> DiskCheckpointManifest {
    let kv_bundles: Vec<serde_json::Value> = pool1b_global_nope_kv
        .iter()
        .map(BlobRef::to_json_value)
        .collect();
    let muse_payload = MuseGlimmerPayloadManifest::from_replica_group(
        group,
        pool1b_global_nope_kv,
        pool1a_swa_ring_snapshot,
        context_len as u64,
    );
    DiskCheckpointManifest {
        key,
        identity: identity.clone(),
        family: identity,
        kind: "prefix".to_string(),
        length: context_len,
        prefix: base_identity.to_string(),
        provenance: format!(
            "muse_glimmer:tp={}:g={}:leader={}",
            group.tp, group.group_id, group.leader_rank
        ),
        kv_dtype: format!("{kv_dtype:?}"),
        layout: format!("muse_dual_pool:sb64:13L_global+39L_swa{}", MUSE_SWA_RING_CAP),
        page_identity: Vec::new(),
        kv_bundles,
        prompt_end,
        payload: Some(ModelPayloadManifest::MuseGlimmer(muse_payload)),
        created_ns: 0,
    }
}

/// Construct a dual-pool Muse-Glimmer `DiskCheckpointManifest` honoring `KvReplicaGroup`:
/// - Pool 1B (`pool1b_global_nope_kv`): indexed into both `kv_bundles` (branch-shared append log)
///   and `MuseGlimmerPayloadManifest` — written ONLY on `group.is_leader == true`.
/// - Pool 1A (`pool1a_swa_ring_snapshot`): trailing `SwaRing(2064)` FP16 snapshot persisted in
///   the checkpoint / ping-pong slot so SSD restore avoids recomputing the trailing 2048 tokens.
#[allow(clippy::too_many_arguments)]
pub fn build_muse_v5_checkpoint_manifest(
    base_identity: &str,
    group: KvReplicaGroup,
    context_len: u32,
    kv_dtype: KvCacheDType,
    prompt_end: bool,
    pool1b_global_nope_kv: Vec<BlobRef>,
    pool1a_swa_ring_snapshot: Option<BlobRef>,
) -> DiskCheckpointManifest {
    let (group_identity, key) = resolve_muse_v5_identity_and_key(
        base_identity,
        None,
        group,
        context_len,
        kv_dtype,
        prompt_end,
    );
    build_muse_v5_checkpoint_manifest_with_key(
        base_identity,
        group,
        group_identity,
        key,
        context_len,
        kv_dtype,
        prompt_end,
        pool1b_global_nope_kv,
        pool1a_swa_ring_snapshot,
    )
}

/// Non-blocking outcome of [`MuseGlimmerGpuRunner::export_prefix_to_ssd_v5`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuseV5ExportOutcome {
    Disabled,
    SkippedNonLeader {
        replica_group_id: u32,
        leader_rank: u32,
    },
    AdmittedAsync {
        ticket: TicketId,
        global_pages: usize,
        swa_ring_bytes: usize,
    },
    Joined {
        owner_ticket: TicketId,
    },
    AlreadyDurable,
    CapacityUnavailable,
    Stopping,
    Conflict,
}

/// Outcome of [`MuseGlimmerGpuRunner::restore_prefix_from_ssd_v5`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuseV5RestoreOutcome {
    pub restored_global_pages: usize,
    pub restored_swa_bytes: usize,
    pub swa_ring_pos: u64,
    pub used_replica_broadcast: bool,
    pub telemetry: StreamBatchTelemetry,
}

struct MuseV5RestoredPayload {
    pool1b_blobs: Vec<Vec<u8>>,
    pool1a_swa_blob: Option<Vec<u8>>,
    swa_ring_pos: u64,
    telemetry: StreamBatchTelemetry,
}

const MUSE_V5_BROADCAST_CACHE_MAX_ENTRIES: usize = 16;

fn muse_v5_broadcast_cache() -> &'static Mutex<HashMap<(usize, String), Arc<MuseV5RestoredPayload>>>
{
    static CACHE: OnceLock<Mutex<HashMap<(usize, String), Arc<MuseV5RestoredPayload>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn muse_v5_broadcast_cache_get(
    store_addr: usize,
    ckpt_key: &str,
) -> Option<Arc<MuseV5RestoredPayload>> {
    let guard = muse_v5_broadcast_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.get(&(store_addr, ckpt_key.to_string())).cloned()
}

fn muse_v5_broadcast_cache_put(
    store_addr: usize,
    ckpt_key: String,
    payload: Arc<MuseV5RestoredPayload>,
) {
    let mut guard = muse_v5_broadcast_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if guard.len() >= MUSE_V5_BROADCAST_CACHE_MAX_ENTRIES {
        if let Some(evict_k) = guard.keys().next().cloned() {
            guard.remove(&evict_k);
        }
    }
    guard.insert((store_addr, ckpt_key), payload);
}

/// Optional L3 V5 SSD prefix cache handle attached to [`MuseGlimmerGpuRunner`].
struct MuseV5SsdHandle {
    store: Arc<V5DiskPrefixStore>,
    coord: Arc<V5WriteCoordinator>,
    replica_group: KvReplicaGroup,
    writer_id: u64,
    next_seq: AtomicU64,
}

impl MuseV5SsdHandle {
    fn new(
        store: Arc<V5DiskPrefixStore>,
        coord: Arc<V5WriteCoordinator>,
        replica_group: KvReplicaGroup,
    ) -> Self {
        let writer_id = if replica_group.is_leader {
            store.begin_writer()
        } else {
            0
        };
        Self {
            store,
            coord,
            replica_group,
            writer_id,
            next_seq: AtomicU64::new(1),
        }
    }
}

impl Drop for MuseV5SsdHandle {
    fn drop(&mut self) {
        if self.writer_id != 0 {
            self.store.release_writer(self.writer_id);
        }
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

/// Ephemeral ViT-G/14 holder on Rank 0 (`SM75_VISION=ephemeral` default -> **0 GiB VRAM idle**).
struct MuseVisionHolder {
    model_dir: PathBuf,
    mode: MuseVisionMode,
    max_images_per_prompt: u32,
    runtime: Arc<CudaRuntime>,
    aot: Arc<Sm75AotLibrary>,
    device_id: i32,
    encoder: Option<MuseVisionTransformer>,
}

impl MuseVisionHolder {
    fn new(
        model_dir: PathBuf,
        mode: MuseVisionMode,
        max_images_per_prompt: u32,
        runtime: Arc<CudaRuntime>,
        aot: Arc<Sm75AotLibrary>,
        device_id: i32,
    ) -> Self {
        Self {
            model_dir,
            mode,
            max_images_per_prompt: max_images_per_prompt.clamp(1, MAX_VISION_IMAGES),
            runtime,
            aot,
            device_id,
            encoder: None,
        }
    }

    fn ensure_loaded(&mut self) -> Result<&MuseVisionTransformer> {
        if !self.mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "Muse-Glimmer vision encoder is disabled (SM75_VISION=0)".to_string(),
            ));
        }
        if self.encoder.is_none() {
            let inspector = RealCheckpointInspector::open(&self.model_dir)?;
            let cfg_text = inspector.read_config_json()?;
            let vcfg = match cfg_text.as_deref() {
                Some(txt) => MuseVisionConfig::from_config_json(txt)
                    .unwrap_or_else(|_| MuseVisionConfig::muse_glimmer_1_5_default()),
                None => MuseVisionConfig::muse_glimmer_1_5_default(),
            };
            let mut vit = MuseVisionTransformer::new(vcfg.clone(), self.mode)?
                .with_max_images(self.max_images_per_prompt)?;
            if inspector.has_tensor(MuseVisionWeightKeys::PATCH_EMBED_WEIGHT) {
                let host_weights = load_muse_vision_host_weights(&inspector, &vcfg)?;
                vit = vit.with_host_weights(Arc::new(host_weights))?;
            }
            vit = vit.with_gpu_runtime(
                Arc::clone(&self.runtime),
                Some(Arc::clone(&self.aot)),
                self.device_id,
            )?;
            self.encoder = Some(vit);
        }
        self.encoder
            .as_ref()
            .ok_or_else(|| Sm75Error::Vision("failed to initialize MuseVisionTransformer".into()))
    }
}

fn load_muse_vision_dense(
    inspector: &RealCheckpointInspector,
    name: &str,
    exp_n: usize,
    exp_k: usize,
) -> Result<MuseDenseWeight> {
    let (raw, meta) = inspector.read_tensor_bytes(name)?;
    let n = meta.shape.first().copied().unwrap_or(exp_n);
    let k: usize = if meta.shape.len() > 1 {
        meta.shape[1..].iter().product()
    } else {
        exp_k
    };
    match meta.dtype {
        SafeDType::BF16 => {
            let data: Vec<u16> = raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            Ok(MuseDenseWeight::Bf16 { data, n, k })
        }
        SafeDType::F32 => {
            let data: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(MuseDenseWeight::F32 { data, n, k })
        }
        SafeDType::F16 => {
            let data: Vec<f32> = raw
                .chunks_exact(2)
                .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            Ok(MuseDenseWeight::F32 { data, n, k })
        }
        other => Err(Sm75Error::Vision(format!(
            "unsupported dense vision tensor '{name}' dtype {other:?}"
        ))),
    }
}

fn load_muse_vision_mxfp8(
    inspector: &RealCheckpointInspector,
    stem: &str,
    exp_n: usize,
    exp_k: usize,
) -> Result<MuseMxfp8Weight> {
    let w_name = format!("{stem}.weight");
    let s_name = format!("{stem}.weight_scale_inv");
    let b_name = format!("{stem}.bias");
    let (w_bytes, w_meta) = inspector.read_tensor_bytes(&w_name)?;
    let (s_bytes, _) = inspector.read_tensor_bytes(&s_name)?;
    let n = w_meta.shape.first().copied().unwrap_or(exp_n);
    let k = w_meta.shape.get(1).copied().unwrap_or(exp_k);
    let bias = if inspector.has_tensor(&b_name) {
        Some(inspector.read_tensor_as_f32(&b_name)?.0)
    } else {
        None
    };
    Ok(MuseMxfp8Weight {
        weight_e4m3: w_bytes.to_vec(),
        scales_e8m0: s_bytes.to_vec(),
        bias,
        n,
        k,
    })
}

fn load_muse_vision_nvfp4(
    inspector: &RealCheckpointInspector,
    stem: &str,
    exp_n: usize,
    exp_k: usize,
) -> Result<MuseNvfp4Weight> {
    let w_name = format!("{stem}.weight");
    let s_name = format!("{stem}.weight_scale");
    let s2_name = format!("{stem}.weight_scale_2");
    let b_name = format!("{stem}.bias");
    let (w_bytes, w_meta) = inspector.read_tensor_bytes(&w_name)?;
    let (s_bytes, _) = inspector.read_tensor_bytes(&s_name)?;
    let (s2_vals, _) = inspector.read_tensor_as_f32_any(&s2_name)?;
    let n = w_meta.shape.first().copied().unwrap_or(exp_n);
    let k = w_meta.shape.get(1).map(|c| c * 2).unwrap_or(exp_k);
    let bias = if inspector.has_tensor(&b_name) {
        Some(inspector.read_tensor_as_f32(&b_name)?.0)
    } else {
        None
    };
    Ok(MuseNvfp4Weight {
        packed: w_bytes.to_vec(),
        scales_e4m3: s_bytes.to_vec(),
        weight_scale_2: s2_vals.first().copied().unwrap_or(1.0),
        bias,
        n,
        k,
    })
}

fn load_muse_vision_host_weights(
    inspector: &RealCheckpointInspector,
    cfg: &MuseVisionConfig,
) -> Result<MuseVisionHostWeights> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let pw = cfg.patch_width();
    let merged = cfg.merged_dim();
    let ah = cfg.adapter_hidden_size;
    let out_h = cfg.out_hidden_size;

    let patch_embed_weight =
        load_muse_vision_dense(inspector, MuseVisionWeightKeys::PATCH_EMBED_WEIGHT, h, pw)?;
    let (pos_table, _) = inspector.read_tensor_as_f32(MuseVisionWeightKeys::POS_EMBED_TABLE)?;
    let (ln_pre_weight, _) = inspector.read_tensor_as_f32(MuseVisionWeightKeys::LN_PRE_WEIGHT)?;
    let (ln_pre_bias, _) = inspector.read_tensor_as_f32(MuseVisionWeightKeys::LN_PRE_BIAS)?;
    let (ln_post_weight, _) = inspector.read_tensor_as_f32(MuseVisionWeightKeys::LN_POST_WEIGHT)?;
    let (ln_post_bias, _) = inspector.read_tensor_as_f32(MuseVisionWeightKeys::LN_POST_BIAS)?;

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for l in 0..cfg.num_layers {
        let p = MuseVisionWeightKeys::layer_prefix(l);
        layers.push(MuseVisionLayerWeights {
            norm1_weight: inspector.read_tensor_as_f32(&format!("{p}.norm1.weight"))?.0,
            norm1_bias: inspector.read_tensor_as_f32(&format!("{p}.norm1.bias"))?.0,
            q_proj: load_muse_vision_mxfp8(inspector, &format!("{p}.attn.q_proj"), h, h)?,
            k_proj: load_muse_vision_mxfp8(inspector, &format!("{p}.attn.k_proj"), h, h)?,
            v_proj: load_muse_vision_mxfp8(inspector, &format!("{p}.attn.v_proj"), h, h)?,
            o_proj: load_muse_vision_mxfp8(inspector, &format!("{p}.attn.proj"), h, h)?,
            norm2_weight: inspector.read_tensor_as_f32(&format!("{p}.norm2.weight"))?.0,
            norm2_bias: inspector.read_tensor_as_f32(&format!("{p}.norm2.bias"))?.0,
            mlp_fc1: load_muse_vision_nvfp4(inspector, &format!("{p}.mlp.fc1"), inter, h)?,
            mlp_fc2: load_muse_vision_mxfp8(inspector, &format!("{p}.mlp.fc2"), h, inter)?,
        });
    }

    let adapter_fc1 =
        load_muse_vision_dense(inspector, MuseVisionWeightKeys::ADAPTER_FC1_WEIGHT, ah, merged)?;
    let adapter_fc2 =
        load_muse_vision_dense(inspector, MuseVisionWeightKeys::ADAPTER_FC2_WEIGHT, ah, ah)?;
    let vision_projection =
        load_muse_vision_dense(inspector, MuseVisionWeightKeys::PROJECTION_WEIGHT, out_h, ah)?;

    let weights = MuseVisionHostWeights {
        patch_embed_weight,
        pos_table,
        ln_pre_weight,
        ln_pre_bias,
        ln_post_weight,
        ln_post_bias,
        layers,
        adapter_fc1,
        adapter_fc2,
        vision_projection,
    };
    weights.validate(cfg)?;
    Ok(weights)
}

/* ========================================================================= */
/* 6. Weight Loaders (Safetensors -> Humming NVFP4 1x16 + `.sm75pack` v2)    */
/* ========================================================================= */

fn upload_bytes(runtime: &Arc<CudaRuntime>, data: &[u8]) -> Result<DeviceBuffer> {
    let mut buf = runtime.alloc_device(data.len().max(16))?;
    if !data.is_empty() {
        buf.copy_from_host(data)?;
    }
    Ok(buf)
}

fn upload_f16(runtime: &Arc<CudaRuntime>, vals: &[u16]) -> Result<DeviceBuffer> {
    upload_bytes(runtime, bytemuck::cast_slice(vals))
}

fn upload_f32(runtime: &Arc<CudaRuntime>, vals: &[f32]) -> Result<DeviceBuffer> {
    upload_bytes(runtime, bytemuck::cast_slice(vals))
}

fn has_nvfp4_stem(inspector: &RealCheckpointInspector, stem: &str) -> bool {
    inspector.has_tensor(&format!("{stem}.weight"))
        && inspector.has_tensor(&format!("{stem}.weight_scale"))
        && inspector.has_tensor(&format!("{stem}.weight_scale_2"))
}

fn repack_nvfp4_to_device(
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    packed_bytes: &[u8],
    scale_humming: &[u8],
    scale2_val: f32,
    shape_n: usize,
    shape_k: usize,
) -> Result<MuseLinearWeight> {
    let expected_packed = (shape_n * shape_k) / 2;
    if packed_bytes.len() != expected_packed {
        return Err(Sm75Error::InvalidConfig(format!(
            "NVFP4 packed weight mismatch for [{shape_n}, {shape_k}]: got {} B, expected {expected_packed} B",
            packed_bytes.len()
        )));
    }
    let src_dev = upload_bytes(runtime, packed_bytes)?;
    let dst_repacked = runtime.alloc_device(expected_packed)?;
    let repack_args = Sm75HummingRepackArgs {
        src_weight: src_dev.as_ptr(),
        dst_repacked: dst_repacked.raw_mut_ptr(),
        num_experts: 1,
        shape_n: shape_n as i32,
        shape_k: shape_k as i32,
        weight_bits: 4,
    };
    unsafe {
        aot.humming_repack_weight(&repack_args, stream.raw())?;
    }
    stream.synchronize()?;
    let scale = upload_bytes(runtime, scale_humming)?;
    let scale2 = upload_f32(runtime, &[scale2_val])?;
    Ok(MuseLinearWeight::Nvfp4 {
        repacked: dst_repacked,
        scale,
        scale2,
        scale2_host: scale2_val,
        shape_n,
        shape_k,
    })
}

/// Slice `[row_start..row_end)` from a 2D ModelOpt NVFP4 projection (`weight`, `weight_scale`, `weight_scale_2`).
fn slice_nvfp4_rows(
    inspector: &RealCheckpointInspector,
    stem: &str,
    row_start: usize,
    row_end: usize,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize)> {
    let w_name = format!("{stem}.weight");
    let s_name = format!("{stem}.weight_scale");
    let s2_name = format!("{stem}.weight_scale_2");
    let (w_bytes, w_meta) = inspector.read_tensor_bytes(&w_name)?;
    let (s_bytes, _) = inspector.read_tensor_bytes(&s_name)?;
    let (s2_vals, _) = inspector.read_tensor_as_f32_any(&s2_name)?;
    if w_meta.shape.len() != 2 || w_meta.dtype != SafeDType::U8 {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: expected 2D U8 NVFP4 packed tensor, got {:?} {:?}",
            w_meta.dtype, w_meta.shape
        )));
    }
    let total_rows = w_meta.shape[0];
    let packed_k = w_meta.shape[1];
    let shape_k = packed_k * 2;
    let groups_k = shape_k / 16;
    if row_start > row_end || row_end > total_rows {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: row slice [{row_start}..{row_end}) out of bounds for rows={total_rows}"
        )));
    }
    let w_end_b = row_end * packed_k;
    let s_end_b = row_end * groups_k;
    if w_end_b > w_bytes.len() || s_end_b > s_bytes.len() {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: NVFP4 byte slice overflow (w {} > {}, s {} > {})",
            w_end_b,
            w_bytes.len(),
            s_end_b,
            s_bytes.len()
        )));
    }
    let w_slice = w_bytes[row_start * packed_k..w_end_b].to_vec();
    let s_slice = s_bytes[row_start * groups_k..s_end_b].to_vec();
    let s2 = s2_vals.first().copied().unwrap_or(1.0);
    Ok((w_slice, s_slice, s2, shape_k))
}

/// Slice `[col_start..col_end)` (both multiples of 16) from a 2D ModelOpt NVFP4 projection.
fn slice_nvfp4_cols(
    inspector: &RealCheckpointInspector,
    stem: &str,
    col_start: usize,
    col_end: usize,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize)> {
    let w_name = format!("{stem}.weight");
    let s_name = format!("{stem}.weight_scale");
    let s2_name = format!("{stem}.weight_scale_2");
    let (w_bytes, w_meta) = inspector.read_tensor_bytes(&w_name)?;
    let (s_bytes, _) = inspector.read_tensor_bytes(&s_name)?;
    let (s2_vals, _) = inspector.read_tensor_as_f32_any(&s2_name)?;
    if w_meta.shape.len() != 2 || w_meta.dtype != SafeDType::U8 {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: expected 2D U8 NVFP4 packed tensor, got {:?} {:?}",
            w_meta.dtype, w_meta.shape
        )));
    }
    if col_start % 16 != 0 || col_end % 16 != 0 || col_start > col_end {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: NVFP4 col slice [{col_start}..{col_end}) must be 16-aligned"
        )));
    }
    let shape_n = w_meta.shape[0];
    let packed_k_full = w_meta.shape[1];
    let full_k = packed_k_full * 2;
    let groups_k_full = full_k / 16;
    if col_end > full_k {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: col slice [{col_start}..{col_end}) exceeds K={full_k}"
        )));
    }
    if shape_n * packed_k_full > w_bytes.len() || shape_n * groups_k_full > s_bytes.len() {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: NVFP4 buffer shorter than expected for [{shape_n}, {full_k}]"
        )));
    }
    let p_s = col_start / 2;
    let p_e = col_end / 2;
    let g_s = col_start / 16;
    let g_e = col_end / 16;
    let p_w = p_e - p_s;
    let g_w = g_e - g_s;
    let mut w_out = Vec::with_capacity(shape_n * p_w);
    let mut s_out = Vec::with_capacity(shape_n * g_w);
    for r in 0..shape_n {
        let wr = r * packed_k_full;
        w_out.extend_from_slice(&w_bytes[wr + p_s..wr + p_e]);
        let sr = r * groups_k_full;
        s_out.extend_from_slice(&s_bytes[sr + g_s..sr + g_e]);
    }
    let s2 = s2_vals.first().copied().unwrap_or(1.0);
    Ok((w_out, s_out, s2, shape_n))
}

/// Load & fuse `[Q, K, V, Gate]` NVFP4 1x16 projections with deterministic KV-head replication.
fn load_muse_fused_qkv_gate(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    layer_prefix: &str,
    shard: &MuseTpShardLayout,
) -> Result<MuseLinearWeight> {
    let q_stem = format!("{layer_prefix}.self_attn.q_proj");
    let k_stem = format!("{layer_prefix}.self_attn.k_proj");
    let v_stem = format!("{layer_prefix}.self_attn.v_proj");
    let g_stem = format!("{layer_prefix}.self_attn.gate_proj");

    let q_start = shard.rank * shard.q_dim_local;
    let q_end = q_start + shard.q_dim_local;
    let kv_start = shard.kv_head_idx * MUSE_HEAD_DIM;
    let kv_end = kv_start + shard.kv_dim_local;

    let (qw, qs, qs2, k_dim) = slice_nvfp4_rows(inspector, &q_stem, q_start, q_end)?;
    let (kw, ks, ks2, _) = slice_nvfp4_rows(inspector, &k_stem, kv_start, kv_end)?;
    let (vw, vs, vs2, _) = slice_nvfp4_rows(inspector, &v_stem, kv_start, kv_end)?;
    let (gw, gs, gs2, _) = slice_nvfp4_rows(inspector, &g_stem, q_start, q_end)?;

    let mut packed = Vec::with_capacity(qw.len() + kw.len() + vw.len() + gw.len());
    packed.extend_from_slice(&qw);
    packed.extend_from_slice(&kw);
    packed.extend_from_slice(&vw);
    packed.extend_from_slice(&gw);

    let (fused_scales, s2_fused) =
        fuse_nvfp4_multi_scales(&[(&qs, qs2), (&ks, ks2), (&vs, vs2), (&gs, gs2)]);
    let scale_humming = transform_humming_nvfp4_weight_scale(
        &fused_scales,
        shard.qkv_gate_dim_local,
        k_dim / 16,
    )?;
    repack_nvfp4_to_device(
        runtime,
        aot,
        stream,
        &packed,
        &scale_humming,
        s2_fused,
        shard.qkv_gate_dim_local,
        k_dim,
    )
}

/// Load & fuse MLP `[gate_proj, up_proj]` NVFP4 1x16 projections (`[2 * inter_local, 6656]`).
fn load_muse_fused_gate_up(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    layer_prefix: &str,
    shard: &MuseTpShardLayout,
) -> Result<MuseLinearWeight> {
    let g_stem = format!("{layer_prefix}.mlp.gate_proj");
    let u_stem = format!("{layer_prefix}.mlp.up_proj");
    let r_start = shard.inter_start;
    let r_end = r_start + shard.inter_local;

    let (gw, gs, gs2, k_dim) = slice_nvfp4_rows(inspector, &g_stem, r_start, r_end)?;
    let (uw, us, us2, _) = slice_nvfp4_rows(inspector, &u_stem, r_start, r_end)?;

    let mut packed = Vec::with_capacity(gw.len() + uw.len());
    packed.extend_from_slice(&gw);
    packed.extend_from_slice(&uw);

    let (fused_scales, s2_fused) = fuse_nvfp4_multi_scales(&[(&gs, gs2), (&us, us2)]);
    let scale_humming = transform_humming_nvfp4_weight_scale(
        &fused_scales,
        shard.gate_up_dim_local,
        k_dim / 16,
    )?;
    repack_nvfp4_to_device(
        runtime,
        aot,
        stream,
        &packed,
        &scale_humming,
        s2_fused,
        shard.gate_up_dim_local,
        k_dim,
    )
}

/// Load a column-sharded NVFP4 Row-Parallel projection (`o_proj` or `down_proj`).
fn load_muse_col_sharded_nvfp4(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    stem: &str,
    col_start: usize,
    col_end: usize,
) -> Result<MuseLinearWeight> {
    let (packed, scales, s2, shape_n) = slice_nvfp4_cols(inspector, stem, col_start, col_end)?;
    let shape_k = col_end - col_start;
    let scale_humming = transform_humming_nvfp4_weight_scale(&scales, shape_n, shape_k / 16)?;
    repack_nvfp4_to_device(
        runtime,
        aot,
        stream,
        &packed,
        &scale_humming,
        s2,
        shape_n,
        shape_k,
    )
}

/// Load a row-sharded NVFP4 projection (vocab-sharded 64-aligned `lm_head`).
fn load_muse_row_sharded_nvfp4(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    stem: &str,
    row_start: usize,
    row_end: usize,
) -> Result<MuseLinearWeight> {
    let (packed, scales, s2, shape_k) = slice_nvfp4_rows(inspector, stem, row_start, row_end)?;
    let shape_n = row_end - row_start;
    let scale_humming = transform_humming_nvfp4_weight_scale(&scales, shape_n, shape_k / 16)?;
    repack_nvfp4_to_device(
        runtime,
        aot,
        stream,
        &packed,
        &scale_humming,
        s2,
        shape_n,
        shape_k,
    )
}

/// Load `lm_head` (ModelOpt NVFP4 primary, BF16/FP16 row-sharded fallback).
fn load_muse_lm_head(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    lm_prefix: &str,
    shard: &MuseTpShardLayout,
) -> Result<MuseLinearWeight> {
    let candidates = [
        "lm_head".to_string(),
        format!("{lm_prefix}lm_head"),
        "model.language_model.lm_head".to_string(),
    ];
    let stem = candidates
        .iter()
        .find(|s| inspector.has_tensor(&format!("{s}.weight")))
        .cloned()
        .ok_or_else(|| {
            Sm75Error::Loader(format!(
                "Muse-Glimmer missing lm_head.weight (tried: {})",
                candidates.join(", ")
            ))
        })?;
    if has_nvfp4_stem(inspector, &stem) {
        return load_muse_row_sharded_nvfp4(
            inspector,
            runtime,
            aot,
            stream,
            &stem,
            shard.vocab_offset,
            shard.vocab_end,
        );
    }
    let w_name = format!("{stem}.weight");
    let (raw, meta) = inspector.read_tensor_bytes(&w_name)?;
    let shape_k = meta.shape.get(1).copied().unwrap_or(MUSE_HIDDEN_SIZE);
    let shape_n = shard.vocab_local;
    let row_bytes = shape_k * meta.dtype.element_bytes();
    let slice = &raw[shard.vocab_offset * row_bytes..shard.vocab_end * row_bytes];
    let f16_vals: Vec<u16> = match meta.dtype {
        SafeDType::BF16 => slice
            .chunks_exact(2)
            .map(|c| f32_to_f16_bits_clamped(bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]))))
            .collect(),
        SafeDType::F16 => slice
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect(),
        SafeDType::F32 => slice
            .chunks_exact(4)
            .map(|c| f32_to_f16_bits_clamped(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect(),
        other => {
            return Err(Sm75Error::Loader(format!(
                "unsupported lm_head dtype {other:?} for '{w_name}'"
            )));
        }
    };
    Ok(MuseLinearWeight::Fp16 {
        weight: upload_f16(runtime, &f16_vals)?,
        shape_n,
        shape_k,
    })
}

/// Load `embed_tokens` as ModelOpt NVFP4 (Invariant 1) or FP16 fallback.
fn load_muse_embed_tokens(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    lm_prefix: &str,
) -> Result<MuseEmbedTable> {
    let candidates = [
        format!("{lm_prefix}embed_tokens"),
        "model.language_model.embed_tokens".to_string(),
        "model.embed_tokens".to_string(),
    ];
    let stem = candidates
        .iter()
        .find(|s| inspector.has_tensor(&format!("{s}.weight")))
        .cloned()
        .ok_or_else(|| {
            Sm75Error::Loader(format!(
                "Muse-Glimmer missing embed_tokens.weight (tried: {})",
                candidates.join(", ")
            ))
        })?;
    if has_nvfp4_stem(inspector, &stem) {
        let (w_bytes, w_meta) = inspector.read_tensor_bytes(&format!("{stem}.weight"))?;
        let (s_bytes, _) = inspector.read_tensor_bytes(&format!("{stem}.weight_scale"))?;
        let (s2_vals, _) = inspector.read_tensor_as_f32_any(&format!("{stem}.weight_scale_2"))?;
        if w_meta.dtype != SafeDType::U8 || w_meta.shape.len() != 2 {
            return Err(Sm75Error::InvalidConfig(format!(
                "{stem}.weight: expected 2D U8 NVFP4 embed_tokens, got {:?} {:?}",
                w_meta.dtype, w_meta.shape
            )));
        }
        let w_scale2 = s2_vals.first().copied().unwrap_or(1.0);
        if !w_scale2.is_finite() {
            return Err(Sm75Error::InvalidConfig(format!(
                "{stem}.weight_scale_2 is non-finite ({w_scale2})"
            )));
        }
        return Ok(MuseEmbedTable::Nvfp4 {
            w_packed: upload_bytes(runtime, w_bytes)?,
            w_scale_fp8: upload_bytes(runtime, s_bytes)?,
            w_scale2,
        });
    }
    let (f16_vals, _) = inspector.read_tensor_as_f16(&format!("{stem}.weight"))?;
    Ok(MuseEmbedTable::Fp16(upload_f16(runtime, &f16_vals)?))
}

/* --- `.sm75pack` v2 helpers --- */

fn muse_pack_write_buf_f16(
    builder: &mut ModelPackBuilder,
    name: &str,
    buf: &DeviceBuffer,
    scratch: &mut Vec<u8>,
) -> Result<()> {
    let nbytes = buf.len();
    scratch.resize(nbytes, 0);
    buf.copy_to_host(&mut scratch[..nbytes])?;
    builder.write_fp16_bytes(name, vec![nbytes / 2], &scratch[..nbytes])
}

fn muse_pack_write_buf_f32(
    builder: &mut ModelPackBuilder,
    name: &str,
    buf: &DeviceBuffer,
    scratch: &mut Vec<u8>,
) -> Result<()> {
    let nbytes = buf.len();
    scratch.resize(nbytes, 0);
    buf.copy_to_host(&mut scratch[..nbytes])?;
    builder.write_raw_tensor(&PackTensorInput {
        name: name.to_string(),
        dtype: SafeDType::F32,
        shape: vec![nbytes / 4],
        precision: LayerPrecision::Fp32,
        repacked_for_sm75: false,
        bs_is_humming_layout: false,
        scale2: None,
        sqnr_fallback_flags: 0,
        failed_experts: Vec::new(),
        quant_kind: "fp32".to_string(),
        data: &scratch[..nbytes],
    })
}

fn muse_pack_write_linear(
    builder: &mut ModelPackBuilder,
    name: &str,
    w: &MuseLinearWeight,
    scratch_a: &mut Vec<u8>,
    scratch_b: &mut Vec<u8>,
) -> Result<()> {
    match w {
        MuseLinearWeight::Nvfp4 {
            repacked,
            scale,
            scale2_host,
            shape_n,
            shape_k,
            ..
        } => {
            let wb = repacked.len();
            scratch_a.resize(wb, 0);
            repacked.copy_to_host(&mut scratch_a[..wb])?;
            let sb = scale.len();
            scratch_b.resize(sb, 0);
            scale.copy_to_host(&mut scratch_b[..sb])?;
            let s2_slice = [*scale2_host];
            builder.write_nvfp4_bundle(
                name,
                &Nvfp4PackedRecord {
                    weight_repacked: &scratch_a[..wb],
                    weight_shape: vec![*shape_n, *shape_k],
                    scale_humming: &scratch_b[..sb],
                    scale_shape: vec![*shape_n, *shape_k / 16],
                    scale2: *scale2_host,
                    scale2_vec: Some(&s2_slice),
                    weight_vec4: None,
                    vec4_shape: None,
                },
            )
        }
        MuseLinearWeight::Fp16 {
            weight,
            shape_n,
            shape_k,
        } => {
            let wb = weight.len();
            scratch_a.resize(wb, 0);
            weight.copy_to_host(&mut scratch_a[..wb])?;
            builder.write_fp16_bytes(name, vec![*shape_n, *shape_k], &scratch_a[..wb])
        }
    }
}

fn muse_pack_take_buf(
    tensors: &mut HashMap<String, LoadedGpuTensor>,
    name: &str,
) -> Result<DeviceBuffer> {
    tensors
        .remove(name)
        .map(|t| t.buffer)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing required tensor '{name}'")))
}

fn muse_pack_hydrate_linear(
    hydrator: &ModelPackHydrator,
    tensors: &mut HashMap<String, LoadedGpuTensor>,
    runtime: &Arc<CudaRuntime>,
    name: &str,
) -> Result<MuseLinearWeight> {
    let nv_w = format!("{name}.weight");
    let nv_s = format!("{name}.weight_scale");
    if hydrator.has_tensor(&nv_w) && hydrator.has_tensor(&nv_s) {
        let entry = hydrator
            .entry(&nv_w)
            .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing entry '{nv_w}'")))?;
        let shape_n = entry.shape.first().copied().unwrap_or(0);
        let shape_k = entry.shape.get(1).copied().unwrap_or(0);
        let s2_val = entry.scale2.unwrap_or(1.0);
        let repacked = muse_pack_take_buf(tensors, &nv_w)?;
        let scale = muse_pack_take_buf(tensors, &nv_s)?;
        let scale2 = if let Some(t2) = tensors.remove(&format!("{name}.weight_scale_2")) {
            t2.buffer
        } else {
            upload_f32(runtime, &[s2_val])?
        };
        return Ok(MuseLinearWeight::Nvfp4 {
            repacked,
            scale,
            scale2,
            scale2_host: s2_val,
            shape_n,
            shape_k,
        });
    }
    let entry = hydrator
        .entry(name)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing entry '{name}'")))?;
    let shape_n = entry.shape.first().copied().unwrap_or(0);
    let shape_k = entry.shape.get(1).copied().unwrap_or(0);
    let weight = muse_pack_take_buf(tensors, name)?;
    Ok(MuseLinearWeight::Fp16 {
        weight,
        shape_n,
        shape_k,
    })
}

struct MuseHydratedWeights {
    embed_tokens: MuseEmbedTable,
    layer0_input_norm_f16: DeviceBuffer,
    final_norm_f16: DeviceBuffer,
    lm_head_tp: MuseLinearWeight,
    layers: Vec<MuseLayerWeights>,
    status: PackCacheStatus,
}

fn try_hydrate_muse_from_pack(
    spec: &ModelPackSpec,
    key: &ModelPackKey,
    rank: u32,
    meta: &MuseRuntimeMeta,
    shard: &MuseTpShardLayout,
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
) -> Option<MuseHydratedWeights> {
    let hydrator = match ModelPackHydrator::try_open_for_spec(spec, key, rank) {
        Ok(Some(h)) => h,
        Ok(None) => return None,
        Err(err) => {
            tracing::warn!(rank, error = %err, "failed to probe Muse-Glimmer .sm75pack; falling back to safetensors");
            return None;
        }
    };

    let meta_bytes = match hydrator.read_tensor_to_vec(MUSE_PACK_META_ENTRY) {
        Ok(b) => b,
        Err(err) => {
            tracing::warn!(rank, error = %err, "Muse-Glimmer .sm75pack missing muse.pack.meta.json; rebuilding");
            return None;
        }
    };
    let pack_meta: MuseGlimmerPackMeta = match serde_json::from_slice(&meta_bytes) {
        Ok(m) => m,
        Err(err) => {
            tracing::warn!(rank, error = %err, "Muse-Glimmer .sm75pack corrupt muse.pack.meta.json; rebuilding");
            return None;
        }
    };
    if pack_meta.num_layers != meta.num_layers
        || pack_meta.tp_size != shard.tp
        || pack_meta.rank != shard.rank
        || pack_meta.vocab_local != shard.vocab_local
        || pack_meta.qkv_gate_dim_local != shard.qkv_gate_dim_local
        || pack_meta.inter_local != shard.inter_local
    {
        tracing::warn!(
            rank,
            "Muse-Glimmer .sm75pack geometry mismatch against active rank/TP; rebuilding"
        );
        return None;
    }

    let mut pinned_ring = match PinnedRing::double_buffered(runtime, 16 * 1024 * 1024) {
        Ok(r) => r,
        Err(err) => {
            tracing::warn!(rank, error = %err, "failed to allocate PinnedRing for Muse .sm75pack; rebuilding");
            return None;
        }
    };
    let (mut tensors, stats, status) =
        match hydrator.stream_all_to_gpu(runtime, &mut pinned_ring, stream) {
            Ok(res) => res,
            Err(err) => {
                tracing::warn!(rank, error = %err, "failed to stream Muse .sm75pack to GPU; falling back");
                return None;
            }
        };
    let _ = tensors.remove(MUSE_PACK_META_ENTRY);

    let build_res = (|| -> Result<MuseHydratedWeights> {
        let embed_tokens = if pack_meta.embed_is_nvfp4 {
            let w_packed = muse_pack_take_buf(&mut tensors, "embed_tokens.weight")?;
            let w_scale_fp8 = muse_pack_take_buf(&mut tensors, "embed_tokens.weight_scale")?;
            MuseEmbedTable::Nvfp4 {
                w_packed,
                w_scale_fp8,
                w_scale2: pack_meta.embed_scale2,
            }
        } else {
            MuseEmbedTable::Fp16(muse_pack_take_buf(&mut tensors, "embed_tokens")?)
        };
        let layer0_input_norm_f16 = muse_pack_take_buf(&mut tensors, "layer0_input_norm_f16")?;
        let final_norm_f16 = muse_pack_take_buf(&mut tensors, "final_norm_f16")?;
        let lm_head_tp = muse_pack_hydrate_linear(&hydrator, &mut tensors, runtime, "lm_head_tp")?;

        let mut layers = Vec::with_capacity(meta.num_layers);
        let mut swa_idx = 0usize;
        let mut global_idx = 0usize;
        for l in 0..meta.num_layers {
            let is_global = meta.is_global_layer(l);
            let pool_idx = if is_global {
                let id = global_idx;
                global_idx += 1;
                id
            } else {
                let id = swa_idx;
                swa_idx += 1;
                id
            };
            layers.push(MuseLayerWeights {
                layer_idx: l,
                is_global,
                pool_idx,
                input_layernorm_f32: muse_pack_take_buf(
                    &mut tensors,
                    &format!("l{l}.input_layernorm_f32"),
                )?,
                post_attention_layernorm_f32: muse_pack_take_buf(
                    &mut tensors,
                    &format!("l{l}.post_attention_layernorm_f32"),
                )?,
                pre_feedforward_layernorm_f32: muse_pack_take_buf(
                    &mut tensors,
                    &format!("l{l}.pre_feedforward_layernorm_f32"),
                )?,
                post_feedforward_layernorm_f32: muse_pack_take_buf(
                    &mut tensors,
                    &format!("l{l}.post_feedforward_layernorm_f32"),
                )?,
                qkv_gate_proj: muse_pack_hydrate_linear(
                    &hydrator,
                    &mut tensors,
                    runtime,
                    &format!("l{l}.attn.qkv_gate_proj"),
                )?,
                o_proj: muse_pack_hydrate_linear(
                    &hydrator,
                    &mut tensors,
                    runtime,
                    &format!("l{l}.attn.o_proj"),
                )?,
                gate_up_proj: muse_pack_hydrate_linear(
                    &hydrator,
                    &mut tensors,
                    runtime,
                    &format!("l{l}.mlp.gate_up_proj"),
                )?,
                down_proj: muse_pack_hydrate_linear(
                    &hydrator,
                    &mut tensors,
                    runtime,
                    &format!("l{l}.mlp.down_proj"),
                )?,
            });
        }
        Ok(MuseHydratedWeights {
            embed_tokens,
            layer0_input_norm_f16,
            final_norm_f16,
            lm_head_tp,
            layers,
            status,
        })
    })();

    match build_res {
        Ok(h) => {
            tracing::info!(
                rank,
                fingerprint = %h.status.fingerprint_short,
                tensors = stats.tensors_loaded,
                mib = stats.bytes_transferred / (1024 * 1024),
                load_ms = format_args!("{:.1}", h.status.load_ms),
                "hydrated Muse-Glimmer-1.5-30B-NVFP4 from warm .sm75pack v2 cache"
            );
            Some(h)
        }
        Err(err) => {
            tracing::warn!(rank, error = %err, "Muse-Glimmer .sm75pack incomplete; falling back to safetensors");
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_write_muse_pack(
    spec: &ModelPackSpec,
    key: &ModelPackKey,
    rank: u32,
    pack_meta: &MuseGlimmerPackMeta,
    embed_tokens: &MuseEmbedTable,
    layer0_input_norm_f16: &DeviceBuffer,
    final_norm_f16: &DeviceBuffer,
    lm_head_tp: &MuseLinearWeight,
    layers: &[MuseLayerWeights],
    weights_vram_bytes: u64,
) -> Option<u64> {
    if pack_cache_disabled_from_env() {
        return None;
    }
    let estimated = weights_vram_bytes.saturating_add(64 * 1024 * 1024);
    let mut builder = match ModelPackBuilder::try_begin_for_spec(spec, key, rank, estimated) {
        Ok(Some(b)) => b,
        Ok(None) => {
            tracing::info!(
                rank,
                "Muse-Glimmer .sm75pack lock held by peer process; skipping duplicate write"
            );
            return None;
        }
        Err(err) => {
            tracing::warn!(rank, error = %err, "cannot start Muse-Glimmer .sm75pack write; continuing");
            return None;
        }
    };

    let write_res = (|| -> Result<u64> {
        let meta_json = serde_json::to_vec(pack_meta)?;
        builder.write_raw_tensor(&PackTensorInput {
            name: MUSE_PACK_META_ENTRY.to_string(),
            dtype: SafeDType::U8,
            shape: vec![meta_json.len()],
            precision: LayerPrecision::Fp32,
            repacked_for_sm75: false,
            bs_is_humming_layout: false,
            scale2: None,
            sqnr_fallback_flags: 0,
            failed_experts: Vec::new(),
            quant_kind: "muse_meta_json".to_string(),
            data: &meta_json,
        })?;

        let mut scratch_a = Vec::new();
        let mut scratch_b = Vec::new();

        match embed_tokens {
            MuseEmbedTable::Nvfp4 {
                w_packed,
                w_scale_fp8,
                w_scale2,
            } => {
                let wb = w_packed.len();
                scratch_a.resize(wb, 0);
                w_packed.copy_to_host(&mut scratch_a[..wb])?;
                builder.write_raw_tensor(&PackTensorInput {
                    name: "embed_tokens.weight".to_string(),
                    dtype: SafeDType::U8,
                    shape: vec![pack_meta.vocab_size, pack_meta.hidden_size / 2],
                    precision: LayerPrecision::Nvfp4,
                    repacked_for_sm75: false,
                    bs_is_humming_layout: false,
                    scale2: Some(*w_scale2),
                    sqnr_fallback_flags: 0,
                    failed_experts: Vec::new(),
                    quant_kind: "nvfp4_embed_packed".to_string(),
                    data: &scratch_a[..wb],
                })?;
                let sb = w_scale_fp8.len();
                scratch_b.resize(sb, 0);
                w_scale_fp8.copy_to_host(&mut scratch_b[..sb])?;
                builder.write_raw_tensor(&PackTensorInput {
                    name: "embed_tokens.weight_scale".to_string(),
                    dtype: SafeDType::F8E4M3,
                    shape: vec![pack_meta.vocab_size, pack_meta.hidden_size / 16],
                    precision: LayerPrecision::Nvfp4,
                    repacked_for_sm75: false,
                    bs_is_humming_layout: false,
                    scale2: Some(*w_scale2),
                    sqnr_fallback_flags: 0,
                    failed_experts: Vec::new(),
                    quant_kind: "nvfp4_embed_scale".to_string(),
                    data: &scratch_b[..sb],
                })?;
            }
            MuseEmbedTable::Fp16(buf) => {
                muse_pack_write_buf_f16(&mut builder, "embed_tokens", buf, &mut scratch_a)?;
            }
        }

        muse_pack_write_buf_f16(
            &mut builder,
            "layer0_input_norm_f16",
            layer0_input_norm_f16,
            &mut scratch_a,
        )?;
        muse_pack_write_buf_f16(&mut builder, "final_norm_f16", final_norm_f16, &mut scratch_a)?;
        muse_pack_write_linear(
            &mut builder,
            "lm_head_tp",
            lm_head_tp,
            &mut scratch_a,
            &mut scratch_b,
        )?;

        for lw in layers {
            let l = lw.layer_idx;
            muse_pack_write_buf_f32(
                &mut builder,
                &format!("l{l}.input_layernorm_f32"),
                &lw.input_layernorm_f32,
                &mut scratch_a,
            )?;
            muse_pack_write_buf_f32(
                &mut builder,
                &format!("l{l}.post_attention_layernorm_f32"),
                &lw.post_attention_layernorm_f32,
                &mut scratch_a,
            )?;
            muse_pack_write_buf_f32(
                &mut builder,
                &format!("l{l}.pre_feedforward_layernorm_f32"),
                &lw.pre_feedforward_layernorm_f32,
                &mut scratch_a,
            )?;
            muse_pack_write_buf_f32(
                &mut builder,
                &format!("l{l}.post_feedforward_layernorm_f32"),
                &lw.post_feedforward_layernorm_f32,
                &mut scratch_a,
            )?;
            muse_pack_write_linear(
                &mut builder,
                &format!("l{l}.attn.qkv_gate_proj"),
                &lw.qkv_gate_proj,
                &mut scratch_a,
                &mut scratch_b,
            )?;
            muse_pack_write_linear(
                &mut builder,
                &format!("l{l}.attn.o_proj"),
                &lw.o_proj,
                &mut scratch_a,
                &mut scratch_b,
            )?;
            muse_pack_write_linear(
                &mut builder,
                &format!("l{l}.mlp.gate_up_proj"),
                &lw.gate_up_proj,
                &mut scratch_a,
                &mut scratch_b,
            )?;
            muse_pack_write_linear(
                &mut builder,
                &format!("l{l}.mlp.down_proj"),
                &lw.down_proj,
                &mut scratch_a,
                &mut scratch_b,
            )?;
        }

        let info = builder.commit()?;
        tracing::info!(
            rank,
            path = %info.path.display(),
            entries = info.entries_written,
            mib = info.file_bytes / (1024 * 1024),
            elapsed_ms = format_args!("{:.1}", info.elapsed_ms),
            "persisted Muse-Glimmer-1.5-30B-NVFP4 .sm75pack v2 warm cache"
        );
        Ok(info.file_bytes)
    })();

    match write_res {
        Ok(bytes) => Some(bytes),
        Err(err) => {
            tracing::warn!(rank, error = %err, "failed to write Muse-Glimmer .sm75pack v2; continuing");
            None
        }
    }
}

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

impl MuseGlimmerGpuRunner {
    /// Load `Muse-Glimmer-1.5-30B-NVFP4` weights (warm `.sm75pack` v2 or lazy mmap Safetensors),
    /// allocate Pool 1A SWA-2048 ring + Pool 1B Global paged KV, and initialize Decode CUDA Graph IO.
    pub fn load_from_checkpoint(ctx: ModelExecutionContext) -> Result<Self> {
        let load_start = Instant::now();
        let config = ctx.config;
        let rank = ctx.rank as usize;
        let tp = config.topology.tp.max(1) as usize;
        let device_id = ctx.device_id;
        let runtime = ctx.runtime;
        let aot = ctx.aot.ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "MuseGlimmerGpuRunner requires loaded Sm75AotLibrary (`libvllm_sm75_aot.so`)"
                    .to_string(),
            )
        })?;
        if runtime.backend() == CudaBackend::RealCuda && !aot.has_muse_ops() {
            return Err(Sm75Error::AotKernel {
                status: sm75_aot_sys::SM75_ERR_UNSUPPORTED,
                op: "sm75_muse_ops_suite",
            });
        }
        runtime.set_device(device_id)?;
        let num_sms = runtime
            .device_info(device_id)
            .map(|d| d.multi_processor_count.max(1) as u32)
            .unwrap_or(56);
        let stream = ctx.stream;
        let cublas = runtime.create_cublas()?;
        cublas.set_stream(&stream)?;

        let model_dir = PathBuf::from(&config.model_path);
        let inspector = RealCheckpointInspector::open(&model_dir)?;
        let det = inspector.detect_model_arch();
        if det.kind != CheckpointKind::MuseGlimmerNvfp4 && det.kind != CheckpointKind::Unknown {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseGlimmerGpuRunner expected MuseGlimmerNvfp4 checkpoint, got {:?}",
                det.kind
            )));
        }
        let cfg_text = inspector.read_config_json()?;
        let meta = MuseRuntimeMeta::from_config_json(cfg_text.as_deref());
        let shard = compute_muse_tp_shard_layout(rank, tp, meta.vocab_size)?;

        let geom = ModelGeometry::muse_glimmer_1_5_30b();
        let kv_dtype = config.kv_dtype;

        let pack_spec = ModelPackSpec::from_config(
            &config,
            SM75_AOT_ABI_VERSION as u32,
            false,
            false,
        );
        let pack_key = compute_model_pack_key(&pack_spec).ok();

        let (
            embed_tokens,
            layer0_input_norm_f16,
            final_norm_f16,
            lm_head_tp,
            layers,
            mut pack_cache_status,
            hydrated_from_pack,
        ) = if let Some(ref key) = pack_key {
            if let Some(h) = try_hydrate_muse_from_pack(
                &pack_spec,
                key,
                rank as u32,
                &meta,
                &shard,
                &runtime,
                &stream,
            ) {
                (
                    h.embed_tokens,
                    h.layer0_input_norm_f16,
                    h.final_norm_f16,
                    h.lm_head_tp,
                    h.layers,
                    h.status,
                    true,
                )
            } else {
                let (e, l0, fn_, lm, ls) = load_muse_weights_from_safetensors(
                    &inspector,
                    &det.lm_prefix,
                    &meta,
                    &shard,
                    &runtime,
                    &aot,
                    &stream,
                )?;
                (
                    e,
                    l0,
                    fn_,
                    lm,
                    ls,
                    pack_cache_miss_status(key.short_hex(), 0.0, 0),
                    false,
                )
            }
        } else {
            let (e, l0, fn_, lm, ls) = load_muse_weights_from_safetensors(
                &inspector,
                &det.lm_prefix,
                &meta,
                &shard,
                &runtime,
                &aot,
                &stream,
            )?;
            (e, l0, fn_, lm, ls, pack_cache_miss_status("none", 0.0, 0), false)
        };

        let unit_ones = vec![0x3C00u16; meta.hidden_size]; // IEEE-754 FP16 1.0
        let unit_ones_fp16 = upload_f16(&runtime, &unit_ones)?;

        // Reusable zero-initialized Stream-K lock buffer (256 KiB; Humming self-resets locks
        // before every kernel exit so it is 100% CUDA Graph capture/replay safe).
        let mut humming_locks = runtime.alloc_device(65_536 * std::mem::size_of::<i32>())?;
        humming_locks.zero_async(&stream)?;
        stream.synchronize()?;

        let target_weights_vram_bytes = embed_tokens.vram_bytes()
            + (unit_ones_fp16.len() + layer0_input_norm_f16.len() + final_norm_f16.len()) as u64
            + lm_head_tp.vram_bytes()
            + layers.iter().map(MuseLayerWeights::vram_bytes).sum::<u64>();

        if !hydrated_from_pack {
            let pack_meta = MuseGlimmerPackMeta::from_runtime(
                &meta,
                &shard,
                embed_tokens.is_nvfp4(),
                embed_tokens.scale2(),
            );
            let written_bytes = if let Some(ref key) = pack_key {
                try_write_muse_pack(
                    &pack_spec,
                    key,
                    rank as u32,
                    &pack_meta,
                    &embed_tokens,
                    &layer0_input_norm_f16,
                    &final_norm_f16,
                    &lm_head_tp,
                    &layers,
                    target_weights_vram_bytes,
                )
                .unwrap_or(0)
            } else {
                0
            };
            pack_cache_status.load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
            pack_cache_status.pack_bytes = written_bytes;
            inspector.advise_dontneed_loaded_shards();
        }

        // Pool 1A (39-layer fixed FP16 SWA ring, physical cap = MUSE_SWA_RING_CAP = 2064,
        // max slots = MAX_MUSE_SWA_RING_SLOTS = 64) + Pool 1B (13-layer Global paged KV).
        let swa_layer_count = meta.swa_layer_count();
        let global_layer_count = meta.global_layer_count();
        let swa_ring_cap = meta.swa_ring_cap.max(MUSE_SWA_RING_CAP as usize);
        let max_swa_slots = (config.max_num_seqs as usize).clamp(1, MAX_MUSE_SWA_RING_SLOTS as usize);

        // Load worker-colocated GPU DFlash-2 drafter BEFORE Pool 1B KV cache sizing so KV pool
        // headroom accurately reflects draft weights + 5-layer draft SWA rings.
        let dflash2: Option<Box<Qwen4DFlash2GpuDrafter>> = match &config.spec_mode {
            SpecMode::DFlash2 {
                draft_model_path,
                num_spec_tokens,
                block_size,
            } if !draft_model_path.trim().is_empty() => {
                let mut drafter = Qwen4DFlash2GpuDrafter::load_with_quant_and_aot(
                    draft_model_path,
                    *num_spec_tokens,
                    *block_size,
                    rank as u32,
                    tp as u32,
                    device_id,
                    &runtime,
                    Some(&aot),
                    max_swa_slots,
                    DenseQuantMode::Fp16,
                    LmHeadQuantMode::Fp16,
                    DEFAULT_INT8_SQNR_MIN_DB,
                    false,
                    num_sms,
                )?;
                match &embed_tokens {
                    MuseEmbedTable::Nvfp4 {
                        w_packed,
                        w_scale_fp8,
                        w_scale2,
                    } => {
                        drafter.set_shared_nvfp4_embed(Some(SharedTargetNvfp4Embed {
                            w_packed_addr: w_packed.as_ptr() as usize,
                            w_scale_fp8_addr: w_scale_fp8.as_ptr() as usize,
                            w_scale2: *w_scale2,
                            apply_unit_rmsnorm: meta.has_embed_norm,
                            rms_eps: meta.rms_norm_eps,
                        }));
                    }
                    MuseEmbedTable::Fp16(_) => {
                        drafter.set_shared_nvfp4_embed(None);
                    }
                }
                match &lm_head_tp {
                    MuseLinearWeight::Nvfp4 {
                        repacked,
                        scale,
                        scale2,
                        ..
                    } => {
                        drafter.set_shared_target_lm_head(SharedTargetLmHead::Nvfp4 {
                            repacked_addr: repacked.as_ptr() as usize,
                            scale_addr: scale.as_ptr() as usize,
                            scale2_addr: scale2.as_ptr() as usize,
                            locks_addr: humming_locks.raw_mut_ptr() as usize,
                            num_sms,
                        });
                    }
                    MuseLinearWeight::Fp16 { .. } => {
                        drafter.set_shared_target_lm_head(SharedTargetLmHead::Fp16);
                    }
                }
                tracing::info!(
                    rank,
                    device_id,
                    tp,
                    draft_model_path = %draft_model_path,
                    num_spec_tokens = drafter.num_spec_tokens(),
                    block_size = drafter.config().block_size,
                    draft_weights_mib = drafter.weights_vram_bytes() / (1024 * 1024),
                    nvfp4_active = drafter.is_nvfp4_active(),
                    adaptive = drafter.adaptive_controller().is_enabled(),
                    target_layers = ?drafter.target_layer_ids(),
                    "loaded Muse-Glimmer GPU DFlash-2 drafter with shared target NVFP4 embed & lm_head"
                );
                Some(Box::new(drafter))
            }
            _ => None,
        };
        let weights_vram_bytes =
            target_weights_vram_bytes + dflash2.as_ref().map_or(0, |d| d.weights_vram_bytes());

        let one_swa_ring_bytes =
            max_swa_slots * swa_ring_cap * shard.kv_local * meta.head_dim * 2;
        let injected_swa_addr = ctx.kv_pools.swa_ring;

        // P1-6: Reuse externally allocated Pool 1A `swa_ring` on ALL TP ranks (TP==1 and TP>1)
        // for zero duplicate VRAM; self-allocate ONLY when `ctx.kv_pools.swa_ring == 0` (unit/standalone).
        let swa_pool = if injected_swa_addr != 0 {
            MuseSwaRingPool::External {
                base_addr: injected_swa_addr,
                one_ring_bytes: one_swa_ring_bytes,
                num_swa_layers: swa_layer_count,
            }
        } else {
            let mut k_rings = Vec::with_capacity(swa_layer_count);
            let mut v_rings = Vec::with_capacity(swa_layer_count);
            for _ in 0..swa_layer_count {
                let mut k = runtime.alloc_device(one_swa_ring_bytes)?;
                let mut v = runtime.alloc_device(one_swa_ring_bytes)?;
                k.zero_async(&stream)?;
                v.zero_async(&stream)?;
                k_rings.push(k);
                v_rings.push(v);
            }
            stream.synchronize()?;
            MuseSwaRingPool::Owned { k_rings, v_rings }
        };

        let row_bytes = muse_global_kv_row_bytes(kv_dtype, meta.head_dim);
        let one_layer_block_bytes = MUSE_PAGE_SIZE * shard.kv_local * row_bytes;
        let all_global_layers_block_bytes = global_layer_count * 2 * one_layer_block_bytes;

        // P0-1: Dynamically size Prefill `StaticArena` from `SM75_PREFILL_WS_MB` and free VRAM
        // (256-384 MiB auto covering `chunk_tokens <= 2048` while strictly preserving a KV floor).
        let (free_before_arena, _total_vram_pre) = runtime.mem_get_info(device_id)?;
        let min_kv_floor_bytes = MUSE_MIN_KV_RESERVE_BYTES
            .saturating_add(all_global_layers_block_bytes.saturating_mul(64))
            .min(free_before_arena / 2);
        let prefill_ws_env = std::env::var("SM75_PREFILL_WS_MB").ok();
        let arena_bytes = if runtime.backend() == CudaBackend::RealCuda {
            resolve_muse_prefill_arena_bytes(
                MUSE_DEFAULT_PREFILL_CHUNK_TOKENS,
                &shard,
                free_before_arena,
                min_kv_floor_bytes,
                prefill_ws_env.as_deref(),
            )
        } else {
            crate::context::DEFAULT_MOCK_ARENA_BYTES
        };
        let arena = StaticArena::new(&runtime, arena_bytes)?;
        let max_prefill_chunk_tokens = if runtime.backend() == CudaBackend::RealCuda {
            compute_muse_max_prefill_chunk_tokens(arena_bytes, &shard, meta.hidden_size)
                .min(meta.sliding_window)
                .min(swa_ring_cap)
                .max(1)
        } else {
            meta.sliding_window.min(swa_ring_cap).max(1)
        };

        // Contract C-001b: Select topology-aware lossless FP16 Prefill AllReduce route (`HostPinnedPipe`
        // on Xeon PHB/NODE cross-RC hosts without a PCIe Switch; `Tp4DirectRsPush4` on true PCIe
        // Switch full-mesh fabrics). Decode CUDA Graph (`rows <= 16`) always keeps 4-in-1 UVA P2P.
        let base_dev = (device_id - rank as i32).max(0);
        let device_ids: Vec<i32> = (0..tp).map(|r| base_dev + r as i32).collect();
        let all_pairs_ok = ctx
            .p2p_buffers
            .as_ref()
            .is_some_and(|p| p.peers_initialized);
        let intra_pix_ok = ctx
            .p2p_buffers
            .as_ref()
            .is_some_and(|p| p.peers_initialized || p.dcp_peers_initialized);
        let pix_group_size = ctx.pix_group_size.max(1);
        let has_switch = if tp > 1 {
            has_pcie_switch_full_mesh(&runtime, &device_ids)
        } else {
            false
        };
        let prefill_ar_route = if tp > 1 {
            select_prefill_fp16_ar_route_v2(
                P2pDmaMode::from_env(),
                tp,
                4096,
                has_switch,
                all_pairs_ok,
                intra_pix_ok,
                pix_group_size,
                aot.has_p2p_tp4_direct_rs_push4(),
                aot.has_p2p_hier_pix_node_ar(),
                true,
                false,
            )
        } else {
            PrefillCollectiveRoute::NcclFp16
        };
        let host_pinned_ar =
            if tp > 1 && prefill_ar_route == PrefillCollectiveRoute::HostPinnedPipe {
                let max_bt = (config.max_num_batched_tokens as usize).max(max_prefill_chunk_tokens);
                let hp_cap = max_bt.clamp(4096, 8192) * MUSE_HIDDEN_SIZE;
                match HostPinnedAllReduceState::get_or_init_for_group(&runtime, &device_ids, hp_cap)
                {
                    Ok(state) => Some(state),
                    Err(err) => {
                        tracing::warn!(
                            rank,
                            tp,
                            error = %err,
                            "HostPinnedAllReduceState init failed; falling back to lossless FP16 P2P/NCCL prefill AR"
                        );
                        None
                    }
                }
            } else {
                None
            };

        // Pre-allocate chunk-sized `eager_dflash_aux` BEFORE Pool 1B KV allocation when GPU
        // DFlash-2 is active so long-context prefill chunks never incur lazy VRAM OOM.
        let (eager_dflash_aux, eager_dflash_aux_cap_tokens) =
            if dflash2.is_some() && runtime.backend() == CudaBackend::RealCuda {
                let aux_cap = max_prefill_chunk_tokens.clamp(64, MUSE_DEFAULT_PREFILL_CHUNK_TOKENS);
                let aux_bytes = aux_cap * MUSE_DFLASH2_TARGET_LAYERS.len() * meta.hidden_size * 2;
                (Some(runtime.alloc_device(aux_bytes)?), aux_cap)
            } else {
                (None, 0usize)
            };

        // Size Pool 1B Global paged blocks from remaining free VRAM while respecting gpu_memory_utilization.
        let (free_after_swa, total_vram) = runtime.mem_get_info(device_id)?;
        let util = (config.gpu_memory_utilization as f64).clamp(0.10, 0.96);
        let target_used = (total_vram as f64 * util) as usize;
        let currently_used = total_vram.saturating_sub(free_after_swa);
        let headroom = target_used
            .saturating_sub(currently_used)
            .min(free_after_swa.saturating_sub(MUSE_MIN_KV_RESERVE_BYTES));
        let eff_max_model_len = if config.max_model_len > 0 {
            (config.max_model_len as usize).min(MUSE_MAX_POSITION_EMBEDDINGS)
        } else {
            MUSE_MAX_POSITION_EMBEDDINGS
        };
        let min_blocks = eff_max_model_len
            .div_ceil(MUSE_PAGE_SIZE)
            .clamp(16, 4096);
        let desired_blocks = if all_global_layers_block_bytes > 0 {
            (headroom / all_global_layers_block_bytes).max(16)
        } else {
            min_blocks
        };
        let allocated_kv_blocks = desired_blocks as u64;
        let per_layer_kv_bytes = (allocated_kv_blocks as usize) * one_layer_block_bytes;
        let mut global_kv = Vec::with_capacity(global_layer_count);
        for _ in 0..global_layer_count {
            let mut k_cache = runtime.alloc_device(per_layer_kv_bytes)?;
            let mut v_cache = runtime.alloc_device(per_layer_kv_bytes)?;
            k_cache.zero_async(&stream)?;
            v_cache.zero_async(&stream)?;
            global_kv.push(MuseGlobalKvLayer { k_cache, v_cache });
        }
        stream.synchronize()?;

        let kv_vram_bytes =
            swa_pool.owned_vram_bytes() + (global_layer_count * 2 * per_layer_kv_bytes) as u64;

        let max_blocks_per_seq = eff_max_model_len
            .div_ceil(MUSE_PAGE_SIZE)
            .clamp(64, allocated_kv_blocks.max(64) as usize);
        let graph_io = MuseDecodeGraphIO::allocate(
            &runtime,
            &shard,
            meta.hidden_size,
            max_blocks_per_seq,
            num_sms,
        )?;
        let eager_pins = MuseEagerPins::new(&runtime)?;

        let tp_sync = ctx
            .tp_sync
            .unwrap_or_else(|| TpSyncState::new(tp));
        let dflash2_capture_enabled = dflash2.is_some()
            || matches!(
                config.spec_mode,
                SpecMode::DFlash2 { .. } | SpecMode::DSpark { .. }
            );

        // L3 V5 SSD Prefix Cache is attached via `ModelForward::attach_shared_ssd_v5` (or
        // `attach_ssd_v5_from_kv_manager`) so all TP ranks share Sm75Engine's single
        // `(V5DiskPrefixStore, V5WriteCoordinator)` and unified `/metrics` (zero duplicate writers!).
        let ssd_v5: Option<MuseV5SsdHandle> = None;

        // Ephemeral ViT-G/14 on Rank 0 ONLY (default `SM75_VISION=ephemeral`: 0 GiB VRAM idle!).
        let vision_mode = if !config.vision_enabled {
            MuseVisionMode::Disabled
        } else {
            parse_muse_vision_mode_env()
        };
        let vision_max_images = config.max_images_per_prompt.clamp(1, MAX_VISION_IMAGES);
        let vision_holder = if rank == 0 && vision_mode.is_enabled() {
            Some(Mutex::new(MuseVisionHolder::new(
                model_dir.clone(),
                vision_mode,
                vision_max_images,
                Arc::clone(&runtime),
                Arc::clone(&aot),
                device_id,
            )))
        } else {
            None
        };

        tracing::info!(
            rank,
            device_id,
            tp,
            layers = meta.num_layers,
            swa_layers = swa_layer_count,
            global_layers = global_layer_count,
            q_local = shard.q_local,
            kv_local = shard.kv_local,
            kv_head_idx = shard.kv_head_idx,
            qkv_gate_n = shard.qkv_gate_dim_local,
            inter_local = shard.inter_local,
            vocab_local = shard.vocab_local,
            kv_dtype = ?kv_dtype,
            allocated_kv_blocks,
            weights_mib = weights_vram_bytes / (1024 * 1024),
            kv_mib = kv_vram_bytes / (1024 * 1024),
            has_pcie_switch = has_switch,
            prefill_ar_route = ?prefill_ar_route,
            host_pinned_ar_cap_elems = host_pinned_ar.as_ref().map_or(0, |s| s.cap_elems()),
            dflash2_active = dflash2.is_some(),
            dflash2_nvfp4 = dflash2.as_ref().is_some_and(|d| d.is_nvfp4_active()),
            vision_mode = vision_mode.as_str(),
            vision_max_images,
            pack_hit = pack_cache_status.hit,
            "loaded 52-layer Muse-Glimmer-1.5-30B-NVFP4 native SM75 GPU runner"
        );

        Ok(Self {
            config,
            geom,
            meta,
            shard,
            rank,
            tp,
            device_id,
            num_sms,
            pix_group_size,
            kv_dtype,
            runtime,
            aot,
            cublas: Arc::new(Mutex::new(cublas)),
            stream,
            arena,
            nccl_comm: ctx.nccl_comm,
            p2p_buffers: ctx.p2p_buffers,
            tp_sync,
            has_pcie_switch_full_mesh: has_switch,
            prefill_ar_route,
            host_pinned_ar,
            humming_locks,
            embed_tokens,
            unit_ones_fp16,
            layer0_input_norm_f16,
            final_norm_f16,
            lm_head_tp,
            layers,
            swa_pool,
            global_kv,
            swa_ring_cap,
            max_swa_slots,
            max_prefill_chunk_tokens,
            swa_ring_slots: ctx.swa_ring_slots,
            allocated_kv_blocks,
            weights_vram_bytes,
            kv_vram_bytes,
            graph_io,
            eager_pins,
            eager_dflash_aux,
            eager_dflash_aux_cap_tokens,
            last_dflash_aux_tokens: 0,
            dflash2_capture_enabled,
            dflash2,
            seq_seen_tokens: (0..max_swa_slots)
                .map(|_| MuseBoundedPenaltyTracker::new(MUSE_MAX_PENALTY_TOKENS))
                .collect(),
            slot_owner: vec![None; max_swa_slots],
            grammar_mask_hook: None,
            pack_cache_status,
            vision_holder,
            ssd_v5,
        })
    }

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
        if slot >= self.max_swa_slots
            || planes == 0
            || row == 0
            || bytes == 0
            || bytes % (planes * row) != 0
            || bytes / planes > stride
        {
            return Err(Sm75Error::Internal(
                "invalid Muse SWA boundary geometry".into(),
            ));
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

    /// Attach a shared L3 V5 `O_DIRECT` SSD prefix store and write coordinator to this runner.
    pub fn attach_ssd_v5(
        &mut self,
        store: Arc<V5DiskPrefixStore>,
        coord: Arc<V5WriteCoordinator>,
    ) {
        let group = self.ssd_v5_replica_group();
        self.ssd_v5 = Some(MuseV5SsdHandle::new(store, coord, group));
    }

    /// Attach V5 SSD store + coordinator directly from a `KvCacheManager` when enabled.
    pub fn attach_ssd_v5_from_kv_manager(&mut self, kv_mgr: &KvCacheManager) -> bool {
        if let (Some(store), Some(coord)) = (kv_mgr.ssd_store(), kv_mgr.ssd_coord()) {
            self.attach_ssd_v5(Arc::clone(store), Arc::clone(coord));
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn ssd_v5_enabled(&self) -> bool {
        self.ssd_v5.is_some()
    }

    #[inline]
    pub fn ssd_v5_replica_group(&self) -> KvReplicaGroup {
        muse_v5_replica_group(
            self.rank as u32,
            self.tp as u32,
            self.meta.num_kv_heads as u32,
        )
    }

    /// Non-blocking dual-pool Muse prefix export to L3 V5 SSD:
    /// - Non-leader ranks in a `KvReplicaGroup` immediately return `SkippedNonLeader`
    ///   (2x less SSD space/IO on TP4, 4x on TP8!).
    /// - Leader rank calls non-blocking `V5WriteCoordinator::try_admit(...)`, stages Pool 1B
    ///   (13L Global NoPE K/V pages) + Pool 1A (39L `SwaRing(2064)` FP16 trailing window),
    ///   hashes via 4-worker `HashPackPool`, and enqueues async durable commit without blocking.
    #[allow(clippy::too_many_arguments)]
    pub fn export_prefix_to_ssd_v5(
        &mut self,
        request_id: u64,
        base_identity: &str,
        block_ids: &[i32],
        swa_slot: usize,
        context_len: u32,
        prompt_end: bool,
    ) -> Result<MuseV5ExportOutcome> {
        self.export_prefix_to_ssd_v5_inner(
            request_id,
            base_identity,
            None,
            block_ids,
            swa_slot,
            context_len,
            prompt_end,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn export_prefix_to_ssd_v5_inner(
        &mut self,
        request_id: u64,
        base_identity: &str,
        checkpoint_key_override: Option<&str>,
        block_ids: &[i32],
        swa_slot: usize,
        context_len: u32,
        prompt_end: bool,
    ) -> Result<MuseV5ExportOutcome> {
        let Some(ref handle) = self.ssd_v5 else {
            return Ok(MuseV5ExportOutcome::Disabled);
        };
        let group = handle.replica_group;
        if !group.is_leader {
            return Ok(MuseV5ExportOutcome::SkippedNonLeader {
                replica_group_id: group.group_id,
                leader_rank: group.leader_rank,
            });
        }
        if swa_slot >= self.max_swa_slots {
            return Err(Sm75Error::InvalidConfig(format!(
                "Muse V5 SSD export swa_slot={swa_slot} out of bounds (max={})",
                self.max_swa_slots
            )));
        }
        for &bid in block_ids {
            if bid < 0 || (bid as u64) >= self.allocated_kv_blocks {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Muse V5 SSD export block_id={bid} out of bounds (allocated={})",
                    self.allocated_kv_blocks
                )));
            }
        }
        let swa_meta = MuseV5SwaRingSnapshotMeta::new(
            self.swa_pool.num_layers(),
            self.swa_ring_cap,
            self.shard.kv_local,
            self.meta.head_dim,
        );
        let active_swa_rows = swa_meta.active_rows_for_context(context_len as usize);
        let swa_snapshot_bytes = swa_meta.snapshot_bytes_for_context(context_len as usize);
        let row_bytes = muse_global_kv_row_bytes(self.kv_dtype, self.meta.head_dim);
        let one_block = MUSE_PAGE_SIZE * self.shard.kv_local * row_bytes;
        let block_payload_bytes = self.global_kv.len() * 2 * one_block;
        let global_total_bytes = block_ids.len().saturating_mul(block_payload_bytes);
        let est_bytes = global_total_bytes.saturating_add(swa_snapshot_bytes);
        if context_len == 0 || est_bytes == 0 || (block_ids.is_empty() && swa_snapshot_bytes == 0) {
            return Err(Sm75Error::InvalidConfig(format!(
                "Muse V5 SSD export requires non-empty payload (context_len={context_len}, blocks={}, swa_bytes={swa_snapshot_bytes})",
                block_ids.len()
            )));
        }

        let coord = Arc::clone(&handle.coord);
        let writer_id = handle.writer_id;
        let seq_num = handle.next_seq.fetch_add(1, Ordering::Relaxed);
        let ticket = TicketId {
            request_id,
            sequence: seq_num,
        };

        let (group_identity, ckpt_key) = resolve_muse_v5_identity_and_key(
            base_identity,
            checkpoint_key_override,
            group,
            context_len,
            self.kv_dtype,
            prompt_end,
        );
        let layout_tag = format!(
            "muse_dual_pool:sb64:13L_global+39L_swa{}:{:?}",
            self.swa_ring_cap, self.kv_dtype
        );
        let dedup_key =
            DedupRegistry::make_key(&group_identity, &ckpt_key, "muse_glimmer", &layout_tag);
        let descriptor = format!(
            "len={context_len}:blocks={}:swa_rows={active_swa_rows}",
            block_ids.len()
        );

        let (outcome, owner_ticket) =
            coord.try_admit(ticket, &dedup_key, est_bytes as u64, &descriptor);
        match outcome {
            AdmitOutcome::Joined => return Ok(MuseV5ExportOutcome::Joined { owner_ticket }),
            AdmitOutcome::AlreadyDurable => return Ok(MuseV5ExportOutcome::AlreadyDurable),
            AdmitOutcome::CapacityUnavailable => {
                return Ok(MuseV5ExportOutcome::CapacityUnavailable)
            }
            AdmitOutcome::Stopping => return Ok(MuseV5ExportOutcome::Stopping),
            AdmitOutcome::Conflict => return Ok(MuseV5ExportOutcome::Conflict),
            AdmitOutcome::Accepted => {}
        }

        let stage_res: Result<(usize, usize)> = (|| -> Result<(usize, usize)> {
            self.runtime.set_device(self.device_id)?;
            coord.transition_state(ticket, TicketState::Copying)?;

            let num_global_blobs = block_ids.len().div_ceil(MUSE_V5_BLOCKS_PER_BLOB);
            let expected_chunks = num_global_blobs + usize::from(swa_snapshot_bytes > 0);
            let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(expected_chunks);

            // Temporary page-locked bounce buffer for full-bandwidth PCIe D2H DMA across
            // 64-block Global KV super-blobs (`[layer][K_nblks][V_nblks]`) & SWA ring snapshot.
            let max_chunk_blocks = block_ids.len().min(MUSE_V5_BLOCKS_PER_BLOB);
            let max_super_blob_bytes = max_chunk_blocks.saturating_mul(block_payload_bytes);
            let bounce_bytes = max_super_blob_bytes.max(swa_snapshot_bytes).max(16);
            let mut pinned_bounce = PinnedBuffer::new(Arc::clone(&self.runtime), bounce_bytes)?;

            let dma_res: Result<()> = (|| -> Result<()> {
                // 1. Copy Pool 1B (13L Global NoPE K/V pages) in super-blobs of up to
                //    `MUSE_V5_BLOCKS_PER_BLOB` (64) blocks in layer-major order `[layer][K_nblks][V_nblks]`
                //    using contiguous block-run coalescing + pinned bounce DMA!
                for chunk in block_ids.chunks(MUSE_V5_BLOCKS_PER_BLOB) {
                    let n_blks = chunk.len();
                    let chunk_bytes = n_blks * block_payload_bytes;
                    let half_bytes = n_blks * one_block;
                    let runs = muse_v5_contiguous_block_runs(chunk);
                    {
                        let bounce = &mut pinned_bounce.as_mut_slice()[..chunk_bytes];
                        let mut layer_cursor = 0usize;
                        for pool in &self.global_kv {
                            for dev_buf in [&pool.k_cache, &pool.v_cache] {
                                for &(start_idx, first_bid, run_len) in &runs {
                                    let dst_off = layer_cursor + start_idx * one_block;
                                    let copy_len = run_len * one_block;
                                    let dev_off = first_bid * one_block;
                                    unsafe {
                                        let dev_ptr = (dev_buf.as_ptr() as *const u8).add(dev_off)
                                            as *const c_void;
                                        self.runtime.memcpy_d2h_async(
                                            &mut bounce[dst_off..dst_off + copy_len],
                                            dev_ptr,
                                            &self.stream,
                                        )?;
                                    }
                                }
                                layer_cursor += half_bytes;
                            }
                        }
                        debug_assert_eq!(layer_cursor, chunk_bytes);
                    }
                    self.stream.synchronize()?;
                    payloads.push(pinned_bounce.as_slice()[..chunk_bytes].to_vec());
                }

                // 2. Copy Pool 1A (39L SwaRing(2064) FP16 trailing window snapshot) via pinned bounce D2H.
                if swa_snapshot_bytes > 0 {
                    let bounce = &mut pinned_bounce.as_mut_slice()[..swa_snapshot_bytes];
                    self.visit_swa_slot(swa_slot, swa_snapshot_bytes, |src, range| unsafe {
                        self.runtime
                            .memcpy_d2h_async(&mut bounce[range], src, &self.stream)
                    })?;
                    self.stream.synchronize()?;
                    payloads.push(pinned_bounce.as_slice()[..swa_snapshot_bytes].to_vec());
                }
                Ok(())
            })();
            if dma_res.is_err() {
                let _ = self.stream.synchronize();
            }
            drop(pinned_bounce);
            dma_res?;

            coord.transition_state(ticket, TicketState::HostReady)?;
            coord.transition_state(ticket, TicketState::Hashing)?;

            // Use T1A-H1 serialized `coord.hash_pack_ordered(...)` so multi-rank calls on the
            // shared coordinator never collide or cross-wire tickets.
            let chunks = coord.hash_pack_ordered(ticket, payloads)?;
            if chunks.len() != expected_chunks {
                return Err(Sm75Error::Internal(format!(
                    "V5 hash_pack_ordered chunk count mismatch: got {} (want {expected_chunks})",
                    chunks.len()
                )));
            }

            let pool1b_refs: Vec<BlobRef> = chunks[..num_global_blobs]
                .iter()
                .map(|c| BlobRef::new(c.digest().to_string(), c.bytes() as u64))
                .collect();
            let pool1a_ref = if swa_snapshot_bytes > 0 {
                chunks
                    .get(num_global_blobs)
                    .map(|c| BlobRef::new(c.digest().to_string(), c.bytes() as u64))
            } else {
                None
            };

            let manifest = build_muse_v5_checkpoint_manifest_with_key(
                base_identity,
                group,
                group_identity.clone(),
                ckpt_key,
                context_len,
                self.kv_dtype,
                prompt_end,
                pool1b_refs,
                pool1a_ref,
            );
            coord.enqueue_prepared(ticket, writer_id, manifest, chunks, None)?;
            Ok((block_ids.len(), swa_snapshot_bytes))
        })();

        match stage_res {
            Ok((global_pages, swa_ring_bytes)) => Ok(MuseV5ExportOutcome::AdmittedAsync {
                ticket,
                global_pages,
                swa_ring_bytes,
            }),
            Err(err) => {
                let _ = self.stream.synchronize();
                coord.complete_ticket(ticket, Terminal::Failed);
                Err(err)
            }
        }
    }

    /// Restore Pool 1B (13L Global NoPE K/V pages) + Pool 1A (39L `SwaRing(2064)` FP16 snapshot)
    /// from L3 V5 SSD via 8-thread LBA-sorted `O_DIRECT` + SSE4.2 CRC32C verification, sharing the
    /// restored payload across sibling ranks in the same `KvReplicaGroup` via process-local broadcast.
    pub fn restore_prefix_from_ssd_v5(
        &mut self,
        base_identity: &str,
        dst_block_ids: &[i32],
        swa_slot: usize,
        context_len: u32,
        prompt_end: bool,
    ) -> Result<Option<MuseV5RestoreOutcome>> {
        self.restore_prefix_from_ssd_v5_inner(
            base_identity,
            None,
            dst_block_ids,
            swa_slot,
            context_len,
            prompt_end,
        )
    }

    fn restore_prefix_from_ssd_v5_inner(
        &mut self,
        base_identity: &str,
        checkpoint_key_override: Option<&str>,
        dst_block_ids: &[i32],
        swa_slot: usize,
        context_len: u32,
        prompt_end: bool,
    ) -> Result<Option<MuseV5RestoreOutcome>> {
        let Some(ref handle) = self.ssd_v5 else {
            return Ok(None);
        };
        if swa_slot >= self.max_swa_slots {
            return Err(Sm75Error::InvalidConfig(format!(
                "Muse V5 SSD restore swa_slot={swa_slot} out of bounds (max={})",
                self.max_swa_slots
            )));
        }
        let store = Arc::clone(&handle.store);
        let coord = Arc::clone(&handle.coord);
        let group = handle.replica_group;
        let store_addr = Arc::as_ptr(&store) as usize;
        let (group_identity, ckpt_key) = resolve_muse_v5_identity_and_key(
            base_identity,
            checkpoint_key_override,
            group,
            context_len,
            self.kv_dtype,
            prompt_end,
        );

        let (payload, used_replica_broadcast) = if group.dedup_active {
            if let Some(cached) = muse_v5_broadcast_cache_get(store_addr, &ckpt_key) {
                (cached, true)
            } else {
                let Some(loaded) = Self::read_muse_v5_payload_direct(
                    &store,
                    &coord,
                    &ckpt_key,
                    &group_identity,
                )?
                else {
                    return Ok(None);
                };
                muse_v5_broadcast_cache_put(store_addr, ckpt_key.clone(), Arc::clone(&loaded));
                (loaded, false)
            }
        } else {
            let Some(loaded) = Self::read_muse_v5_payload_direct(
                &store,
                &coord,
                &ckpt_key,
                &group_identity,
            )?
            else {
                return Ok(None);
            };
            (loaded, false)
        };

        let row_bytes = muse_global_kv_row_bytes(self.kv_dtype, self.meta.head_dim);
        let one_block = MUSE_PAGE_SIZE * self.shard.kv_local * row_bytes;
        let expected_block_bytes = self.global_kv.len() * 2 * one_block;
        if expected_block_bytes == 0 {
            return Err(Sm75Error::InvalidConfig(
                "Muse V5 SSD restore invalid Pool 1B geometry (expected_block_bytes=0)".to_string(),
            ));
        }
        let mut blob_block_counts = Vec::with_capacity(payload.pool1b_blobs.len());
        let mut total_blocks = 0usize;
        let mut max_blob_bytes = 0usize;
        for (bi, blob) in payload.pool1b_blobs.iter().enumerate() {
            if blob.is_empty() || (blob.len() % expected_block_bytes) != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Muse V5 SSD restore Pool 1B super-blob[{bi}] size={} is not a positive multiple of block_bytes={expected_block_bytes}",
                    blob.len()
                )));
            }
            let n_blks = blob.len() / expected_block_bytes;
            blob_block_counts.push(n_blks);
            total_blocks = total_blocks.saturating_add(n_blks);
            max_blob_bytes = max_blob_bytes.max(blob.len());
        }
        if dst_block_ids.len() < total_blocks {
            return Err(Sm75Error::InvalidConfig(format!(
                "Muse V5 SSD restore needs {total_blocks} dst_block_ids, got {}",
                dst_block_ids.len()
            )));
        }
        for (i, &bid) in dst_block_ids.iter().take(total_blocks).enumerate() {
            if bid < 0 || (bid as u64) >= self.allocated_kv_blocks {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Muse V5 SSD restore dst_block_ids[{i}]={bid} out of bounds (allocated={})",
                    self.allocated_kv_blocks
                )));
            }
        }

        let swa_meta = MuseV5SwaRingSnapshotMeta::new(
            self.swa_pool.num_layers(),
            self.swa_ring_cap,
            self.shard.kv_local,
            self.meta.head_dim,
        );
        let max_swa_bytes = swa_meta.full_ring_snapshot_bytes();
        let mut restored_swa_bytes = 0usize;
        if let Some(ref swa_blob) = payload.pool1a_swa_blob {
            let denom = swa_meta.num_swa_layers.saturating_mul(2);
            if denom == 0 || swa_blob.len() % denom != 0 || swa_blob.len() > max_swa_bytes {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Muse V5 SSD restore Pool 1A SWA blob size={} incompatible with 39L SwaRing({})",
                    swa_blob.len(),
                    self.swa_ring_cap
                )));
            }
            restored_swa_bytes = swa_blob.len();
        }

        self.runtime.set_device(self.device_id)?;
        let bounce_bytes = max_blob_bytes.max(restored_swa_bytes).max(16);
        let mut pinned_bounce = PinnedBuffer::new(Arc::clone(&self.runtime), bounce_bytes)?;

        let dma_res: Result<()> = (|| -> Result<()> {
            // 1. Upload Pool 1B (13L Global NoPE K/V super-blobs in layer-major order
            //    `[layer][K_nblks][V_nblks]`) via pinned bounce + contiguous block-run async H2D!
            let mut block_cursor = 0usize;
            for (blob, &n_blks) in payload.pool1b_blobs.iter().zip(blob_block_counts.iter()) {
                let chunk_ids = &dst_block_ids[block_cursor..block_cursor + n_blks];
                block_cursor += n_blks;
                let chunk_bytes = blob.len();
                let half_bytes = n_blks * one_block;
                let runs = muse_v5_contiguous_block_runs(chunk_ids);
                pinned_bounce.as_mut_slice()[..chunk_bytes].copy_from_slice(blob);
                {
                    let bounce = &pinned_bounce.as_slice()[..chunk_bytes];
                    let mut layer_cursor = 0usize;
                    for pool in &self.global_kv {
                        for dev_buf in [&pool.k_cache, &pool.v_cache] {
                            for &(start_idx, first_bid, run_len) in &runs {
                                let src_off = layer_cursor + start_idx * one_block;
                                let copy_len = run_len * one_block;
                                let dev_off = first_bid * one_block;
                                unsafe {
                                    let dst_ptr = (dev_buf.raw_mut_ptr() as *mut u8).add(dev_off)
                                        as *mut c_void;
                                    self.runtime.memcpy_h2d_async(
                                        dst_ptr,
                                        &bounce[src_off..src_off + copy_len],
                                        &self.stream,
                                    )?;
                                }
                            }
                            layer_cursor += half_bytes;
                        }
                    }
                    debug_assert_eq!(layer_cursor, chunk_bytes);
                }
                self.stream.synchronize()?;
            }

            // 2. Upload Pool 1A (39L SwaRing(2064) FP16 trailing window snapshot) via pinned bounce H2D.
            if let Some(ref swa_blob) = payload.pool1a_swa_blob {
                let bounce = &mut pinned_bounce.as_mut_slice()[..swa_blob.len()];
                bounce.copy_from_slice(swa_blob);
                self.visit_swa_slot(swa_slot, swa_blob.len(), |dst, range| unsafe {
                    self.runtime
                        .memcpy_h2d_async(dst, &bounce[range], &self.stream)
                })?;
                self.stream.synchronize()?;
            }
            Ok(())
        })();
        if dma_res.is_err() {
            let _ = self.stream.synchronize();
        }
        drop(pinned_bounce);
        dma_res?;

        Ok(Some(MuseV5RestoreOutcome {
            restored_global_pages: total_blocks,
            restored_swa_bytes,
            swa_ring_pos: payload.swa_ring_pos,
            used_replica_broadcast,
            telemetry: payload.telemetry,
        }))
    }

    fn read_muse_v5_payload_direct(
        store: &Arc<V5DiskPrefixStore>,
        coord: &Arc<V5WriteCoordinator>,
        ckpt_key: &str,
        group_identity: &str,
    ) -> Result<Option<Arc<MuseV5RestoredPayload>>> {
        let (manifest, mut session) = match store.open_stream(ckpt_key, group_identity) {
            Ok(pair) => pair,
            Err(Sm75Error::Internal(ref msg)) if msg.contains("v5_root_missing") => {
                return Ok(None);
            }
            Err(err) => return Err(err),
        };
        let Some(ModelPayloadManifest::MuseGlimmer(muse_payload)) = manifest.payload else {
            session.finish();
            return Err(Sm75Error::InvalidConfig(format!(
                "V5 SSD checkpoint {ckpt_key} does not carry MuseGlimmerPayloadManifest"
            )));
        };

        let n_global = muse_payload.pool1b_global_nope_kv.len();
        let has_swa = muse_payload.pool1a_swa_ring_snapshot.is_some();
        let mut reqs: Vec<OwnedBlobRead> = Vec::with_capacity(n_global + usize::from(has_swa));
        for r in &muse_payload.pool1b_global_nope_kv {
            reqs.push(OwnedBlobRead {
                digest: r.sha256.clone(),
                expected_bytes: r.bytes,
                buf: AlignedBuf::new(r.bytes as usize)?,
            });
        }
        if let Some(ref swa_ref) = muse_payload.pool1a_swa_ring_snapshot {
            reqs.push(OwnedBlobRead {
                digest: swa_ref.sha256.clone(),
                expected_bytes: swa_ref.bytes,
                buf: AlignedBuf::new(swa_ref.bytes as usize)?,
            });
        }

        let telemetry = if reqs.is_empty() {
            StreamBatchTelemetry::default()
        } else {
            session.read_batch_into_aligned_bufs(&mut reqs)?
        };
        session.finish();

        // Record restore throughput telemetry here; `island.rs` records `hit_tokens_total`
        // once after all-rank consensus so multi-rank restores never double-count!
        coord
            .metrics()
            .record_restore(telemetry.bytes_read, telemetry.mib_per_s);

        let mut pool1b_blobs = Vec::with_capacity(n_global);
        for req in reqs.iter().take(n_global) {
            pool1b_blobs.push(req.buf.as_slice().to_vec());
        }
        let pool1a_swa_blob = if has_swa {
            reqs.get(n_global).map(|r| r.buf.as_slice().to_vec())
        } else {
            None
        };

        Ok(Some(Arc::new(MuseV5RestoredPayload {
            pool1b_blobs,
            pool1a_swa_blob,
            swa_ring_pos: muse_payload.swa_ring_pos,
            telemetry,
        })))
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

    /// Return `peer_ptrs[self.rank]` when eager Prefill can write `o_proj`/`down_proj` directly into
    /// local UVA staging (skipping Stage 0 publish + Stage 3 unpack = 2x fewer D2D copies per AR, P1-7).
    /// Returns `None` when `HostPinnedPipe` is active so projections write directly to local `d_slab_a`.
    #[inline]
    fn prefill_direct_p2p_proj_buf(
        &self,
        rows: usize,
        in_cuda_graph: bool,
    ) -> Option<*mut c_void> {
        if self.tp <= 1 || in_cuda_graph || rows <= MUSE_P2P_FUSED_MAX_ROWS {
            return None;
        }
        if self.prefill_ar_route == PrefillCollectiveRoute::HostPinnedPipe
            && self.host_pinned_ar.is_some()
        {
            return None;
        }
        let total_elems = rows * self.meta.hidden_size;
        let p2p = self.p2p_buffers.as_ref()?;
        let half_elems = (p2p.local_staging.len() / 4) & !7usize;
        if total_elems > half_elems
            || p2p.peer_buf_ptrs_host.len() != self.tp
            || !p2p.peer_buf_ptrs_host.iter().all(|&a| a != 0)
        {
            return None;
        }
        let has_copy_engine_dma = p2p.prefill_peers_initialized
            && p2p.prefill_slot_elems > 0
            && self.aot.has_p2p_dma_collectives();
        let route = select_prefill_fp16_ar_route_v2(
            P2pDmaMode::from_env(),
            self.tp,
            total_elems,
            self.has_pcie_switch_full_mesh,
            p2p.peers_initialized,
            p2p.peers_initialized || p2p.dcp_peers_initialized,
            self.pix_group_size,
            self.aot.has_p2p_tp4_direct_rs_push4(),
            self.aot.has_p2p_hier_pix_node_ar(),
            self.host_pinned_ar.is_some(),
            has_copy_engine_dma,
        );
        match route {
            PrefillCollectiveRoute::Tp4DirectRsPush4
            | PrefillCollectiveRoute::HierPixNodeAr { .. } => {
                Some(p2p.peer_buf_ptrs_host[self.rank] as *mut c_void)
            }
            PrefillCollectiveRoute::HostPinnedPipe
            | PrefillCollectiveRoute::CopyEngineDma
            | PrefillCollectiveRoute::NcclFp16 => None,
        }
    }

    /// Copy `[pos_start .. pos_end)` between two circular SWA ring buffers of capacities
    /// `src_cap` and `dst_cap` using at most 3 contiguous async D2D transfers.
    #[allow(clippy::too_many_arguments)]
    unsafe fn copy_ring_range_d2d(
        &self,
        src_ring: *const c_void,
        src_cap: usize,
        dst_ring: *mut c_void,
        dst_cap: usize,
        pos_start: usize,
        pos_end: usize,
        row_bytes: usize,
    ) -> Result<()> {
        let mut p = pos_start;
        while p < pos_end {
            let src_off = p % src_cap;
            let dst_off = p % dst_cap;
            let run = (pos_end - p)
                .min(src_cap - src_off)
                .min(dst_cap - dst_off);
            self.runtime.memcpy_d2d_async(
                (dst_ring as *mut u8).add(dst_off * row_bytes) as *mut c_void,
                (src_ring as *const u8).add(src_off * row_bytes) as *const c_void,
                run * row_bytes,
                &self.stream,
            )?;
            p += run;
        }
        Ok(())
    }

    #[inline]
    fn p2p_v0210_ready(&self, num_elems: usize) -> bool {
        self.tp > 1
            && self.p2p_buffers.as_ref().is_some_and(|p| {
                p.peers_initialized
                    && p.peer_buf_ptrs_host.len() == self.tp
                    && p.peer_buf_ptrs_host.iter().all(|&a| a != 0)
                    && (p.local_staging.len() / 2) >= num_elems
            })
    }

    #[inline]
    fn can_use_fused_p2p_postnorm(&self, rows: usize) -> bool {
        self.tp > 1
            && rows <= MUSE_P2P_FUSED_MAX_ROWS
            && self.aot.has_p2p_ar_postnorm_res_prenorm()
            && self.p2p_v0210_ready(rows * self.meta.hidden_size)
    }

    unsafe fn dispatch_linear(
        &self,
        cublas: &CublasHandle,
        m: usize,
        a_ptr: *const c_void,
        w: &MuseLinearWeight,
        c_ptr: *mut c_void,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        match w {
            MuseLinearWeight::Nvfp4 {
                repacked,
                scale,
                scale2,
                shape_n,
                shape_k,
                ..
            } => {
                let locks_ptr = self.humming_locks.raw_mut_ptr() as *mut i32;
                let (use_sk, preferred_bm) = muse_humming_nvfp4_launch_policy(
                    m,
                    *shape_n,
                    self.num_sms,
                    !locks_ptr.is_null(),
                    env_muse_humming_force_stream_k(),
                );
                let mut args = Sm75HummingGemmArgs {
                    a: a_ptr,
                    b: repacked.as_ptr(),
                    c: c_ptr,
                    bs: scale.as_ptr(),
                    bs2: scale2.as_ptr(),
                    sorted_ids: std::ptr::null(),
                    expert_ids: std::ptr::null(),
                    num_tokens_padded: std::ptr::null(),
                    expert_layout: std::ptr::null(),
                    routed_scale: std::ptr::null(),
                    locks: if use_sk != 0 {
                        locks_ptr
                    } else {
                        std::ptr::null_mut()
                    },
                    shape_m: m as u32,
                    shape_n: *shape_n as u32,
                    shape_k: *shape_k as u32,
                    num_experts: 0,
                    top_k: 1,
                    num_sms: self.num_sms,
                    gemm_kind: Sm75HummingGemmKind::Dense as i32,
                    weight_dtype: Sm75HummingWeightDType::Nvfp4E2M1 as i32,
                    use_routed_scale: 0,
                    use_stream_k: use_sk,
                };
                match self
                    .aot
                    .humming_gemm_bm(&args, preferred_bm, self.stream.raw())
                {
                    Ok(()) => Ok(()),
                    Err(Sm75Error::AotKernel {
                        status: SM75_ERR_UNSUPPORTED,
                        ..
                    }) if use_sk != 0 || preferred_bm != 0 => {
                        args.locks = std::ptr::null_mut();
                        args.use_stream_k = 0;
                        self.aot.humming_gemm_bm(&args, 0, self.stream.raw())
                    }
                    Err(err) => Err(err),
                }
            }
            MuseLinearWeight::Fp16 {
                weight,
                shape_n,
                shape_k,
            } => cublas.gemm_f16_row_major_nt(
                m as i32,
                *shape_n as i32,
                *shape_k as i32,
                1.0,
                a_ptr,
                weight.as_ptr(),
                0.0,
                c_ptr,
            ),
        }
    }

    /// 100% lossless FP16 AllReduce + PostNorm(`post_eps=1e-8`) + ResidualAdd + optional PreNorm(`pre_eps=1e-5`).
    ///
    /// - TP == 1: single-GPU `muse_postnorm_res_prenorm_fp16`.
    /// - TP > 1 Decode (`rows <= 16`, Direct UVA P2P ready): single-kernel 4-in-1 `p2p_ar_postnorm_res_prenorm_fp16`.
    /// - TP > 1 Prefill / non-P2P / `rows > 16`: lossless FP16 `p2p_tp4_direct_rs_push4_fp16` /
    ///   `p2p_hier_pix_node_ar_fp16` / NCCL FP16 (`ZERO FP8/INT8 AR`) + `muse_postnorm_res_prenorm_fp16`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn allreduce_postnorm_res_prenorm(
        &mut self,
        partial_inout: *mut c_void,
        residual_inout: *mut c_void,
        post_w_f32: *const c_void,
        pre_w_f32_or_null: *const c_void,
        pre_out_or_null: *mut c_void,
        rows: usize,
        in_cuda_graph: bool,
    ) -> Result<()> {
        let h = self.meta.hidden_size;
        let add_one = i32::from(self.meta.use_gemma_layer_norm_offset);

        if self.tp <= 1 {
            return self.aot.muse_postnorm_res_prenorm_fp16(
                partial_inout as *const c_void,
                residual_inout,
                post_w_f32,
                pre_w_f32_or_null,
                pre_out_or_null,
                rows as i32,
                h as i32,
                self.meta.post_norm_eps,
                self.meta.rms_norm_eps,
                add_one,
                self.stream.raw(),
            );
        }

        // Fast 4-in-1 fused P2P AR + PostNorm + ResAdd + PreNorm for Decode (T <= 16) & CUDA Graph.
        // Gate 3 Fast Path: set bit 1 (`0x2`) for 16B `uint4` Posted Push + Single-Barrier
        // Double-Buffered kernel whenever `rows <= 16` and staging capacity >= `2 * tp * 16 * H`.
        let total_elems = rows * h;
        if (rows <= MUSE_P2P_FUSED_MAX_ROWS || in_cuda_graph || is_thread_local_capture_active())
            && self.p2p_v0210_ready(total_elems)
            && self.aot.has_p2p_ar_postnorm_res_prenorm()
        {
            let mut peer_ptrs = [std::ptr::null_mut::<c_void>(); 8];
            let mut local_staging_bytes = 0usize;
            if let Some(ref p2p) = self.p2p_buffers {
                local_staging_bytes = p2p.local_staging.len();
                for (i, &addr) in p2p.peer_buf_ptrs_host.iter().enumerate().take(self.tp) {
                    peer_ptrs[i] = addr as *mut c_void;
                }
            }
            let fused_flags = muse_p2p_postnorm_flags(
                self.meta.use_gemma_layer_norm_offset,
                self.tp,
                rows,
                h,
                local_staging_bytes,
            );
            return self.aot.p2p_ar_postnorm_res_prenorm_fp16(
                peer_ptrs.as_ptr(),
                partial_inout as *const c_void,
                residual_inout,
                post_w_f32,
                pre_w_f32_or_null,
                pre_out_or_null,
                self.rank as i32,
                self.tp as i32,
                rows as i32,
                h as i32,
                self.meta.post_norm_eps,
                self.meta.rms_norm_eps,
                fused_flags,
                self.stream.raw(),
            );
        }

        if in_cuda_graph || is_thread_local_capture_active() {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: format!(
                    "MuseGlimmerGpuRunner TP={} CUDA Graph requires initialized Direct UVA P2P peers (ZERO NCCL inside graph!)",
                    self.tp
                ),
            });
        }

        // Eager Prefill / large batch (`rows > 16`): 100% lossless FP16 AllReduce (NEVER FP8/INT8!).
        // Contract C-001b: On Xeon PHB/NODE cross-RC hosts (no PCIe Switch), `HostPinnedPipe` runs
        // 16-chunk AVX-512F/AVX2 balanced FP32 sum with 0% SM occupancy (~6.5 GB/s vs 1.2 GB/s UVA).
        let mut used_p2p_ar = false;
        if self.prefill_ar_route == PrefillCollectiveRoute::HostPinnedPipe {
            if let Some(ref hp_ar) = self.host_pinned_ar {
                let cap_elems = hp_ar.cap_elems().max(h);
                let mut off = 0usize;
                while off < total_elems {
                    let n = (total_elems - off).min(cap_elems);
                    let buf_ptr = (partial_inout as *mut u8).add(off * 2) as *mut c_void;
                    hp_ar.allreduce_fp16(
                        self.rank,
                        buf_ptr as *const c_void,
                        buf_ptr,
                        n,
                        &self.stream,
                    )?;
                    off += n;
                }
                used_p2p_ar = true;
            }
        }

        if !used_p2p_ar {
            // P1-8: Honor real `P2pDmaMode::from_env()` & actual `has_copy_engine_dma` capability.
            let dma_mode = P2pDmaMode::from_env();
            let all_pairs_ok = self.p2p_buffers.as_ref().is_some_and(|p| p.peers_initialized);
            let intra_pix_ok = self
                .p2p_buffers
                .as_ref()
                .is_some_and(|p| p.peers_initialized || p.dcp_peers_initialized);
            let has_copy_engine_dma = self.p2p_buffers.as_ref().is_some_and(|p| {
                p.prefill_peers_initialized && p.prefill_slot_elems > 0
            }) && self.aot.has_p2p_dma_collectives();
            let route = select_prefill_fp16_ar_route_v2(
                dma_mode,
                self.tp,
                total_elems,
                self.has_pcie_switch_full_mesh,
                all_pairs_ok,
                intra_pix_ok,
                self.pix_group_size,
                self.aot.has_p2p_tp4_direct_rs_push4(),
                self.aot.has_p2p_hier_pix_node_ar(),
                self.host_pinned_ar.is_some(),
                has_copy_engine_dma,
            );

            if let Some(ref p2p) = self.p2p_buffers {
            // P1-7: Split `local_staging` into disjoint Half 0 (`peer_ptrs[rank]`) and Half 1
            // (local `scratch`/`stage_buf`) so eager Prefill AR consumes ZERO Arena bytes!
            // If Half 1 is smaller than 1 row, bound fallback Arena scratch strictly by
            // `min(cap_elems, arena.remaining_bytes() / 2)` so Arena can NEVER OOM.
            let full_cap_elems = (p2p.local_staging.len() / 2) & !7usize;
            let half_elems = (p2p.local_staging.len() / 4) & !7usize;
            let peers_valid = p2p.peer_buf_ptrs_host.len() == self.tp
                && p2p.peer_buf_ptrs_host.iter().all(|&a| a != 0);

            match route {
                PrefillCollectiveRoute::Tp4DirectRsPush4 if peers_valid && full_cap_elems >= h => {
                    let mut peer_ptrs = [std::ptr::null_mut::<c_void>(); 8];
                    for (i, &addr) in p2p.peer_buf_ptrs_host.iter().enumerate().take(self.tp) {
                        peer_ptrs[i] = addr as *mut c_void;
                    }
                    if half_elems >= h {
                        // Zero-Arena path: Half 0 holds peer staging, Half 1 holds disjoint RS scratch.
                        let stage_half1 =
                            (p2p.local_staging.raw_mut_ptr() as *mut u8).add(half_elems * 2)
                                as *mut c_void;
                        let chunk_elems = half_elems.min(total_elems);
                        let mut off = 0usize;
                        while off < total_elems {
                            let n = (total_elems - off).min(chunk_elems);
                            let buf_ptr = (partial_inout as *mut u8).add(off * 2) as *mut c_void;
                            self.aot.p2p_tp4_direct_rs_push4_fp16(
                                peer_ptrs.as_ptr(),
                                buf_ptr,
                                stage_half1,
                                self.rank as i32,
                                self.tp as i32,
                                n as i64,
                                self.stream.raw(),
                            )?;
                            off += n;
                        }
                        used_p2p_ar = true;
                    } else {
                        let avail_fp16 = ((self.arena.remaining_bytes() / 2) & !7usize)
                            .saturating_mul(self.tp);
                        let chunk_elems = full_cap_elems.min(avail_fp16).min(total_elems) & !7usize;
                        if chunk_elems >= h {
                            let ar_mark = self.arena.checkpoint();
                            let scratch_elems = (chunk_elems.div_ceil(self.tp) + 7) & !7usize;
                            let d_scratch = self.arena.alloc(scratch_elems * 2)?;
                            let mut off = 0usize;
                            while off < total_elems {
                                let n = (total_elems - off).min(chunk_elems);
                                let buf_ptr =
                                    (partial_inout as *mut u8).add(off * 2) as *mut c_void;
                                self.aot.p2p_tp4_direct_rs_push4_fp16(
                                    peer_ptrs.as_ptr(),
                                    buf_ptr,
                                    d_scratch.as_mut_ptr(),
                                    self.rank as i32,
                                    self.tp as i32,
                                    n as i64,
                                    self.stream.raw(),
                                )?;
                                off += n;
                            }
                            self.arena.restore(ar_mark);
                            used_p2p_ar = true;
                        }
                    }
                }
                PrefillCollectiveRoute::HierPixNodeAr { intra_group_size }
                    if peers_valid && full_cap_elems >= h =>
                {
                    let mut peer_ptrs = [std::ptr::null_mut::<c_void>(); 8];
                    for (i, &addr) in p2p.peer_buf_ptrs_host.iter().enumerate().take(self.tp) {
                        peer_ptrs[i] = addr as *mut c_void;
                    }
                    if half_elems >= h {
                        // Zero-Arena path: Half 0 = peer_ptrs[rank], Half 1 = disjoint `stage_buf`.
                        let stage_half1 =
                            (p2p.local_staging.raw_mut_ptr() as *mut u8).add(half_elems * 2)
                                as *mut c_void;
                        let chunk_elems = half_elems.min(total_elems);
                        let mut off = 0usize;
                        while off < total_elems {
                            let n = (total_elems - off).min(chunk_elems);
                            let buf_ptr = (partial_inout as *mut u8).add(off * 2) as *mut c_void;
                            self.aot.p2p_hier_pix_node_ar_fp16(
                                peer_ptrs.as_ptr(),
                                buf_ptr,
                                stage_half1,
                                self.rank as i32,
                                self.tp as i32,
                                intra_group_size as i32,
                                n as i64,
                                self.stream.raw(),
                            )?;
                            off += n;
                        }
                        used_p2p_ar = true;
                    } else {
                        let avail_fp16 = (self.arena.remaining_bytes() / 2) & !7usize;
                        let chunk_elems = full_cap_elems.min(avail_fp16).min(total_elems) & !7usize;
                        if chunk_elems >= h {
                            let ar_mark = self.arena.checkpoint();
                            let d_stage = self.arena.alloc(chunk_elems * 2)?;
                            let mut off = 0usize;
                            while off < total_elems {
                                let n = (total_elems - off).min(chunk_elems);
                                let buf_ptr =
                                    (partial_inout as *mut u8).add(off * 2) as *mut c_void;
                                self.aot.p2p_hier_pix_node_ar_fp16(
                                    peer_ptrs.as_ptr(),
                                    buf_ptr,
                                    d_stage.as_mut_ptr(),
                                    self.rank as i32,
                                    self.tp as i32,
                                    intra_group_size as i32,
                                    n as i64,
                                    self.stream.raw(),
                                )?;
                                off += n;
                            }
                            self.arena.restore(ar_mark);
                            used_p2p_ar = true;
                        }
                    }
                }
                PrefillCollectiveRoute::CopyEngineDma
                    if has_copy_engine_dma && (total_elems % self.tp) == 0 =>
                {
                    let total_shards = total_elems / self.tp;
                    let avail_fp16 = (self.arena.remaining_bytes() / 2) & !7usize;
                    let max_shard = p2p
                        .prefill_slot_elems
                        .min(avail_fp16)
                        .min(total_shards)
                        & !7usize;
                    if max_shard >= 8 {
                        let ar_mark = self.arena.checkpoint();
                        let d_rs_shard = self.arena.alloc(max_shard * 2)?;
                        let mut shard_off = 0usize;
                        while shard_off < total_shards {
                            let cur_shard = (total_shards - shard_off).min(max_shard);
                            let full_off = shard_off * self.tp;
                            let buf_ptr =
                                (partial_inout as *mut u8).add(full_off * 2) as *mut c_void;
                            let rs_epoch = p2p.next_prefill_epoch();
                            self.aot.p2p_dma_reducescatter_fp16(
                                buf_ptr as *const c_void,
                                d_rs_shard.as_mut_ptr(),
                                p2p.prefill_peer_buf_ptrs_host.as_ptr(),
                                p2p.prefill_peer_flag_ptrs.as_ptr() as *const u64,
                                p2p.prefill_staging.raw_mut_ptr(),
                                p2p.prefill_flags.raw_mut_ptr() as *mut u32,
                                rs_epoch,
                                cur_shard as i64,
                                p2p.prefill_slot_elems as i64,
                                self.tp as i32,
                                self.rank as i32,
                                self.pix_group_size as i32,
                                self.stream.raw(),
                            )?;
                            let ag_epoch = p2p.next_prefill_epoch();
                            self.aot.p2p_dma_allgather_fp16(
                                d_rs_shard.as_ptr(),
                                buf_ptr,
                                p2p.prefill_peer_buf_ptrs_host.as_ptr(),
                                p2p.prefill_peer_flag_ptrs.as_ptr() as *const u64,
                                p2p.prefill_staging.raw_mut_ptr(),
                                p2p.prefill_flags.raw_mut_ptr() as *mut u32,
                                ag_epoch,
                                cur_shard as i64,
                                p2p.prefill_slot_elems as i64,
                                self.tp as i32,
                                self.rank as i32,
                                self.pix_group_size as i32,
                                self.stream.raw(),
                            )?;
                            shard_off += cur_shard;
                        }
                        self.arena.restore(ar_mark);
                        used_p2p_ar = true;
                    }
                }
                _ => {}
            }
            }
        }

        if !used_p2p_ar {
            let comm_lock = self.nccl_comm.as_ref().ok_or_else(|| {
                Sm75Error::Cuda {
                    code: -1,
                    msg: format!(
                        "MuseGlimmerGpuRunner TP={} has neither P2P peers nor NcclComm for lossless FP16 AllReduce",
                        self.tp
                    ),
                }
            })?;
            let comm = comm_lock
                .lock()
                .map_err(|_| Sm75Error::Internal("NcclComm mutex poisoned".to_string()))?;
            comm.all_reduce_f16(
                partial_inout as *const c_void,
                partial_inout,
                total_elems,
                &self.stream,
            )?;
        }

        self.aot.muse_postnorm_res_prenorm_fp16(
            partial_inout as *const c_void,
            residual_inout,
            post_w_f32,
            pre_w_f32_or_null,
            pre_out_or_null,
            rows as i32,
            h as i32,
            self.meta.post_norm_eps,
            self.meta.rms_norm_eps,
            add_one,
            self.stream.raw(),
        )
    }

    /// Gate 3 2-Microbatch Ping-Pong Prefill Overlap (`total_tokens >= 512`, `tp > 1`,
    /// `HostPinnedPipe` active): overlaps `HostPinnedAllReduceState` async D2H + CPU SIMD
    /// balanced FP32 sum + async H2D of Microbatch A with NVFP4 `bm=64` GEMMs & FA2 D=128
    /// Attention of Microbatch B (and vice-versa). Supports both `num_seqs == 1` token split
    /// (including expanded transient SWA ring) and `num_seqs >= 2` sequence-boundary split
    /// (e.g., `C=4` -> 2 seqs A + 2 seqs B), plus bit-exact DFlash-2 tap capture and zero-overhead
    /// `SM75_PROFILE_LAYERS=true` Rank-0 timing diagnostics.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_transformer_pingpong_layers(
        &mut self,
        cublas: &CublasHandle,
        view: &MuseStepView,
        em: &MuseEagerMeta<'_>,
        pp: &MusePingPongPlan,
        d_residual_ptr: *mut c_void,
        d_normed_ptr: *mut c_void,
    ) -> Result<()> {
        let hp_ar = &pp.hp_ar;
        let t_a = pp.t_a;
        let t_b = pp.t_b;
        let (num_seqs_a, num_seqs_b) = match pp.seq_split {
            Some(s_split) => (s_split, view.num_seqs - s_split),
            None => (1usize, 1usize),
        };
        let h = self.meta.hidden_size;
        let num_layers = self.layers.len();
        let softmax_scale = 1.0f32 / (self.meta.head_dim as f32).sqrt();
        let add_one = i32::from(self.meta.use_gemma_layer_norm_offset);
        let qkv_stride = self.shard.qkv_gate_dim_local;
        let q_dim = self.shard.q_dim_local;
        let gate_offset = self.shard.gate_offset;
        let inter_local = self.shard.inter_local;
        let gate_up_dim = self.shard.gate_up_dim_local;
        let q_chunk_w = self.graph_io.q_extract_chunk_width;
        let q_chunks_per_tok = q_dim / q_chunk_w;
        let q_extract_cap_a = t_a * q_chunks_per_tok;
        let q_extract_cap_b = t_b * q_chunks_per_tok;
        let swa_row_bytes = self.shard.kv_local * self.meta.head_dim * 2;
        let swa_ring_cap_i32 = self.swa_ring_cap as i32;
        let window_left_u = self.meta.sliding_window.saturating_sub(1);
        let p0 = em.seq_start_positions[0];
        let p1 = em.seq_end_positions[0];
        let swa_slot0 = em.swa_slots[0];

        // Dedicated disjoint projection buffers (`d_proj_a`, `d_proj_b`) so `stream_d2h` / `stream_h2d`
        // can overlap with the opposite microbatch's `d_slab_a`/`d_slab_b` GEMMs with zero hazard!
        let t_max = t_a.max(t_b);
        let slab_a_cols = qkv_stride.max(gate_up_dim).max(h);
        let slab_b_cols = q_dim.max(inter_local);
        let d_proj_a = self.arena.alloc(t_a * h * 2)?;
        let d_proj_b = self.arena.alloc(t_b * h * 2)?;
        let d_slab_a = self.arena.alloc(t_max * slab_a_cols * 2)?;
        let d_slab_b = self.arena.alloc(t_max * slab_b_cols * 2)?;
        let d_q_contig = self.arena.alloc(t_max * q_dim * 2)?;

        let mut pp_meta_host: Vec<i32> = Vec::with_capacity(num_seqs_a + num_seqs_b + 6);
        let cu_a_off = pp_meta_host.len();
        if let Some(s_split) = pp.seq_split {
            pp_meta_host.extend_from_slice(&em.h_cu_seqlens[0..=s_split]);
        } else {
            pp_meta_host.push(0);
            pp_meta_host.push(t_a as i32);
        }
        let cu_b_off = pp_meta_host.len();
        if let Some(s_split) = pp.seq_split {
            let base_a = t_a as i32;
            for &c in &em.h_cu_seqlens[s_split..=view.num_seqs] {
                pp_meta_host.push(c - base_a);
            }
        } else {
            pp_meta_host.push(0);
            pp_meta_host.push(t_b as i32);
        }
        let sl_a_off = pp_meta_host.len();
        if pp.seq_split.is_none() {
            pp_meta_host.push((p0 + t_a) as i32);
            pp_meta_host.push((p0 + t_a + t_b) as i32);
        }
        let q_cnt_a_off = pp_meta_host.len();
        pp_meta_host.push(q_extract_cap_a as i32);
        let q_cnt_b_off = pp_meta_host.len();
        pp_meta_host.push(q_extract_cap_b as i32);

        let d_pp_meta = self.arena.alloc_typed::<i32>(pp_meta_host.len())?;
        self.runtime.memcpy_h2d_async(
            d_pp_meta.as_mut_ptr(),
            bytemuck::cast_slice(&pp_meta_host),
            &self.stream,
        )?;
        self.stream.synchronize()?;

        let meta_i32 = d_pp_meta.as_ptr() as *const i32;
        let d_cu_a = meta_i32.add(cu_a_off);
        let d_cu_b = meta_i32.add(cu_b_off);
        let (d_sl_a, d_sl_b) = if let Some(s_split) = pp.seq_split {
            (view.d_seq_lens, view.d_seq_lens.add(s_split))
        } else {
            (meta_i32.add(sl_a_off), meta_i32.add(sl_a_off + 1))
        };
        let d_q_cnt_a = (d_pp_meta.as_ptr() as *const u32).add(q_cnt_a_off);
        let d_q_cnt_b = (d_pp_meta.as_ptr() as *const u32).add(q_cnt_b_off);

        let res_a = d_residual_ptr;
        let res_b = (d_residual_ptr as *mut u8).add(t_a * h * 2) as *mut c_void;
        let norm_a = d_normed_ptr;
        let norm_b = (d_normed_ptr as *mut u8).add(t_a * h * 2) as *mut c_void;
        let pos_a = view.d_positions;
        let pos_b = view.d_positions.add(t_a);
        let swa_tok_a = view.d_swa_tok_slots;
        let swa_tok_b = view.d_swa_tok_slots.add(t_a);
        let glob_slot_a = view.d_global_slots_i32;
        let glob_slot_b = view.d_global_slots_i32.add(t_a);
        let tok_seq_a = view.d_tok_seq_idx;
        let tok_seq_b = view.d_tok_seq_idx.add(t_a);
        let aux_a = view.d_dflash_aux;
        let aux_b = if view.d_dflash_aux.is_null() {
            std::ptr::null_mut()
        } else {
            (view.d_dflash_aux as *mut u8)
                .add(t_a * MUSE_DFLASH2_TARGET_LAYERS.len() * h * 2) as *mut c_void
        };

        let elems_a = t_a * h;
        let elems_b = t_b * h;
        let mut pend_ffn_a: Option<u64> = None;
        let mut pend_ffn_b: Option<u64> = None;
        let mut dflash_tap_idx = 0usize;

        let profile = self.rank == 0 && env_profile_layers();
        let profile_t0 = if profile {
            let _ = self.stream.synchronize();
            Some(Instant::now())
        } else {
            None
        };
        let mut ar_wait_ms = 0.0f64;

        for l in 0..num_layers {
            let is_tap_layer = !view.d_dflash_aux.is_null()
                && dflash_tap_idx < MUSE_DFLASH2_TARGET_LAYERS.len()
                && l == MUSE_DFLASH2_TARGET_LAYERS[dflash_tap_idx] as usize;
            let is_global = self.layers[l].is_global;
            let pool_idx = self.layers[l].pool_idx;
            let apply_rope = i32::from(self.meta.layer_apply_rope(l));
            let window_left = self.meta.layer_window_left(l);
            let use_expanded_swa =
                !is_global && view.swa_expanded_ring_cap > 0 && pp.seq_split.is_none();

            let swa_tmp_mark = self.arena.checkpoint();
            let (
                k_cache_ptr,
                v_cache_ptr,
                kv_dtype_code,
                is_swa_ring,
                slot_a_ptr,
                slot_b_ptr,
                attn_bt_a,
                attn_bt_b,
                attn_max_blocks,
                eff_swa_ring_cap,
            ) = if is_global {
                let g = &self.global_kv[pool_idx];
                let bt_b = match pp.seq_split {
                    Some(s_split) => view.d_block_table.add(s_split * view.table_width),
                    None => view.d_block_table,
                };
                (
                    g.k_cache.raw_mut_ptr(),
                    g.v_cache.raw_mut_ptr(),
                    self.kv_dtype.aot_format_id(),
                    0i32,
                    glob_slot_a,
                    glob_slot_b,
                    view.d_block_table,
                    bt_b,
                    view.table_width as i32,
                    swa_ring_cap_i32,
                )
            } else if use_expanded_swa {
                let temp_cap = view.swa_expanded_ring_cap;
                let seq_temp_bytes = temp_cap * swa_row_bytes;
                let d_temp_k = self.arena.alloc(seq_temp_bytes)?;
                let d_temp_v = self.arena.alloc(seq_temp_bytes)?;
                let (pool_k, pool_v) = self.swa_pool.layer_ptrs(pool_idx);
                let seq_pool_bytes = self.swa_ring_cap * swa_row_bytes;
                let hist_start = p0.saturating_sub(window_left_u);
                if hist_start < p0 {
                    let src_k =
                        (pool_k as *const u8).add(swa_slot0 * seq_pool_bytes) as *const c_void;
                    let src_v =
                        (pool_v as *const u8).add(swa_slot0 * seq_pool_bytes) as *const c_void;
                    self.copy_ring_range_d2d(
                        src_k,
                        self.swa_ring_cap,
                        d_temp_k.as_mut_ptr(),
                        temp_cap,
                        hist_start,
                        p0,
                        swa_row_bytes,
                    )?;
                    self.copy_ring_range_d2d(
                        src_v,
                        self.swa_ring_cap,
                        d_temp_v.as_mut_ptr(),
                        temp_cap,
                        hist_start,
                        p0,
                        swa_row_bytes,
                    )?;
                }
                (
                    d_temp_k.as_mut_ptr(),
                    d_temp_v.as_mut_ptr(),
                    0i32,
                    1i32,
                    tok_seq_a,
                    tok_seq_b,
                    std::ptr::null(),
                    std::ptr::null(),
                    0i32,
                    temp_cap as i32,
                )
            } else {
                let (kp, vp) = self.swa_pool.layer_ptrs(pool_idx);
                let bt_b = match pp.seq_split {
                    Some(s_split) => view.d_seq_swa_slots.add(s_split),
                    None => view.d_seq_swa_slots,
                };
                (
                    kp,
                    vp,
                    0i32,
                    1i32,
                    swa_tok_a,
                    swa_tok_b,
                    view.d_seq_swa_slots,
                    bt_b,
                    1i32,
                    swa_ring_cap_i32,
                )
            };

            // ---- Phase 1: Drain prev FFN(A) AR + Attn(A) + Begin o_proj(A) AR ----
            if let Some(ep) = pend_ffn_a.take() {
                if profile {
                    let t_ar = Instant::now();
                    hp_ar.finish_reduce_and_h2d(
                        self.rank,
                        d_proj_a.as_mut_ptr(),
                        elems_a,
                        ep,
                        &self.stream,
                    )?;
                    ar_wait_ms += t_ar.elapsed().as_secs_f64() * 1000.0;
                } else {
                    hp_ar.finish_reduce_and_h2d(
                        self.rank,
                        d_proj_a.as_mut_ptr(),
                        elems_a,
                        ep,
                        &self.stream,
                    )?;
                }
                let prev_post_ffn_w = self.layers[l - 1].post_feedforward_layernorm_f32.as_ptr();
                let cur_in_w = self.layers[l].input_layernorm_f32.as_ptr();
                self.aot.muse_postnorm_res_prenorm_fp16(
                    d_proj_a.as_ptr(),
                    res_a,
                    prev_post_ffn_w,
                    cur_in_w,
                    norm_a,
                    t_a as i32,
                    h as i32,
                    self.meta.post_norm_eps,
                    self.meta.rms_norm_eps,
                    add_one,
                    self.stream.raw(),
                )?;
            }
            if is_tap_layer {
                self.aot.copy_strided_rows_fp16(
                    res_a as *const c_void,
                    aux_a,
                    t_a as i64,
                    h as i32,
                    (MUSE_DFLASH2_TARGET_LAYERS.len() * h) as i32,
                    (dflash_tap_idx * h) as i32,
                    self.stream.raw(),
                )?;
            }
            self.dispatch_linear(
                cublas,
                t_a,
                norm_a as *const c_void,
                &self.layers[l].qkv_gate_proj,
                d_slab_a.as_mut_ptr(),
            )?;
            self.aot.muse_qknorm_rope_kv_store_fp16(
                d_slab_a.as_mut_ptr(),
                qkv_stride as i32,
                pos_a,
                slot_a_ptr,
                k_cache_ptr,
                v_cache_ptr,
                t_a as i32,
                self.shard.q_local as i32,
                self.shard.kv_local as i32,
                self.meta.head_dim as i32,
                self.meta.qk_scale_factor,
                self.meta.rope_theta,
                apply_rope,
                self.meta.rms_norm_eps,
                kv_dtype_code,
                is_swa_ring,
                eff_swa_ring_cap,
                self.stream.raw(),
            )?;
            self.aot.moe_gather_compact_fp16(
                d_slab_a.as_ptr(),
                view.d_q_extract_indices,
                d_q_cnt_a,
                d_q_contig.as_mut_ptr(),
                q_extract_cap_a as i32,
                q_chunk_w as i32,
                self.stream.raw(),
            )?;
            self.aot.fa2_d128_paged_prefill_fp16(
                d_q_contig.as_ptr(),
                k_cache_ptr as *const c_void,
                v_cache_ptr as *const c_void,
                attn_bt_a,
                d_sl_a,
                d_cu_a,
                d_slab_b.as_mut_ptr(),
                std::ptr::null_mut(),
                num_seqs_a as i32,
                pp.max_q_a as i32,
                self.shard.q_local as i32,
                self.shard.kv_local as i32,
                MUSE_PAGE_SIZE as i32,
                attn_max_blocks,
                window_left,
                kv_dtype_code,
                is_swa_ring,
                eff_swa_ring_cap,
                softmax_scale,
                self.stream.raw(),
            )?;
            if self.meta.has_attn_gate {
                self.aot.muse_sigmoid_gate_mul_strided_fp16(
                    d_slab_b.as_mut_ptr(),
                    d_slab_a.as_ptr(),
                    t_a as i32,
                    q_dim as i32,
                    qkv_stride as i32,
                    gate_offset as i32,
                    self.stream.raw(),
                )?;
            }
            self.dispatch_linear(
                cublas,
                t_a,
                d_slab_b.as_ptr(),
                &self.layers[l].o_proj,
                d_proj_a.as_mut_ptr(),
            )?;
            let ep_aa = hp_ar.begin_d2h(self.rank, d_proj_a.as_ptr(), elems_a, &self.stream)?;

            // ---- Phase 2: Drain prev FFN(B) AR + Attn(B) (overlaps o_proj(A) AR!) + Begin o_proj(B) AR ----
            if let Some(ep) = pend_ffn_b.take() {
                if profile {
                    let t_ar = Instant::now();
                    hp_ar.finish_reduce_and_h2d(
                        self.rank,
                        d_proj_b.as_mut_ptr(),
                        elems_b,
                        ep,
                        &self.stream,
                    )?;
                    ar_wait_ms += t_ar.elapsed().as_secs_f64() * 1000.0;
                } else {
                    hp_ar.finish_reduce_and_h2d(
                        self.rank,
                        d_proj_b.as_mut_ptr(),
                        elems_b,
                        ep,
                        &self.stream,
                    )?;
                }
                let prev_post_ffn_w = self.layers[l - 1].post_feedforward_layernorm_f32.as_ptr();
                let cur_in_w = self.layers[l].input_layernorm_f32.as_ptr();
                self.aot.muse_postnorm_res_prenorm_fp16(
                    d_proj_b.as_ptr(),
                    res_b,
                    prev_post_ffn_w,
                    cur_in_w,
                    norm_b,
                    t_b as i32,
                    h as i32,
                    self.meta.post_norm_eps,
                    self.meta.rms_norm_eps,
                    add_one,
                    self.stream.raw(),
                )?;
            }
            if is_tap_layer {
                self.aot.copy_strided_rows_fp16(
                    res_b as *const c_void,
                    aux_b,
                    t_b as i64,
                    h as i32,
                    (MUSE_DFLASH2_TARGET_LAYERS.len() * h) as i32,
                    (dflash_tap_idx * h) as i32,
                    self.stream.raw(),
                )?;
                dflash_tap_idx += 1;
            }
            self.dispatch_linear(
                cublas,
                t_b,
                norm_b as *const c_void,
                &self.layers[l].qkv_gate_proj,
                d_slab_a.as_mut_ptr(),
            )?;
            self.aot.muse_qknorm_rope_kv_store_fp16(
                d_slab_a.as_mut_ptr(),
                qkv_stride as i32,
                pos_b,
                slot_b_ptr,
                k_cache_ptr,
                v_cache_ptr,
                t_b as i32,
                self.shard.q_local as i32,
                self.shard.kv_local as i32,
                self.meta.head_dim as i32,
                self.meta.qk_scale_factor,
                self.meta.rope_theta,
                apply_rope,
                self.meta.rms_norm_eps,
                kv_dtype_code,
                is_swa_ring,
                eff_swa_ring_cap,
                self.stream.raw(),
            )?;
            self.aot.moe_gather_compact_fp16(
                d_slab_a.as_ptr(),
                view.d_q_extract_indices,
                d_q_cnt_b,
                d_q_contig.as_mut_ptr(),
                q_extract_cap_b as i32,
                q_chunk_w as i32,
                self.stream.raw(),
            )?;
            self.aot.fa2_d128_paged_prefill_fp16(
                d_q_contig.as_ptr(),
                k_cache_ptr as *const c_void,
                v_cache_ptr as *const c_void,
                attn_bt_b,
                d_sl_b,
                d_cu_b,
                d_slab_b.as_mut_ptr(),
                std::ptr::null_mut(),
                num_seqs_b as i32,
                pp.max_q_b as i32,
                self.shard.q_local as i32,
                self.shard.kv_local as i32,
                MUSE_PAGE_SIZE as i32,
                attn_max_blocks,
                window_left,
                kv_dtype_code,
                is_swa_ring,
                eff_swa_ring_cap,
                softmax_scale,
                self.stream.raw(),
            )?;
            if use_expanded_swa {
                let temp_cap = view.swa_expanded_ring_cap;
                let (pool_k, pool_v) = self.swa_pool.layer_ptrs(pool_idx);
                let seq_pool_bytes = self.swa_ring_cap * swa_row_bytes;
                let tail_start = p0.max(p1.saturating_sub(self.swa_ring_cap));
                if tail_start < p1 {
                    let dst_k =
                        (pool_k as *mut u8).add(swa_slot0 * seq_pool_bytes) as *mut c_void;
                    let dst_v =
                        (pool_v as *mut u8).add(swa_slot0 * seq_pool_bytes) as *mut c_void;
                    self.copy_ring_range_d2d(
                        k_cache_ptr as *const c_void,
                        temp_cap,
                        dst_k,
                        self.swa_ring_cap,
                        tail_start,
                        p1,
                        swa_row_bytes,
                    )?;
                    self.copy_ring_range_d2d(
                        v_cache_ptr as *const c_void,
                        temp_cap,
                        dst_v,
                        self.swa_ring_cap,
                        tail_start,
                        p1,
                        swa_row_bytes,
                    )?;
                }
            }
            self.arena.restore(swa_tmp_mark);

            if self.meta.has_attn_gate {
                self.aot.muse_sigmoid_gate_mul_strided_fp16(
                    d_slab_b.as_mut_ptr(),
                    d_slab_a.as_ptr(),
                    t_b as i32,
                    q_dim as i32,
                    qkv_stride as i32,
                    gate_offset as i32,
                    self.stream.raw(),
                )?;
            }
            self.dispatch_linear(
                cublas,
                t_b,
                d_slab_b.as_ptr(),
                &self.layers[l].o_proj,
                d_proj_b.as_mut_ptr(),
            )?;
            let ep_ab = hp_ar.begin_d2h(self.rank, d_proj_b.as_ptr(), elems_b, &self.stream)?;

            // ---- Phase 3: Finish o_proj(A) AR + MLP(A) (overlaps o_proj(B) AR!) + Begin down_proj(A) AR ----
            let post_attn_w = self.layers[l].post_attention_layernorm_f32.as_ptr();
            let pre_ffn_w = self.layers[l].pre_feedforward_layernorm_f32.as_ptr();
            if profile {
                let t_ar = Instant::now();
                hp_ar.finish_reduce_and_h2d(
                    self.rank,
                    d_proj_a.as_mut_ptr(),
                    elems_a,
                    ep_aa,
                    &self.stream,
                )?;
                ar_wait_ms += t_ar.elapsed().as_secs_f64() * 1000.0;
            } else {
                hp_ar.finish_reduce_and_h2d(
                    self.rank,
                    d_proj_a.as_mut_ptr(),
                    elems_a,
                    ep_aa,
                    &self.stream,
                )?;
            }
            self.aot.muse_postnorm_res_prenorm_fp16(
                d_proj_a.as_ptr(),
                res_a,
                post_attn_w,
                pre_ffn_w,
                norm_a,
                t_a as i32,
                h as i32,
                self.meta.post_norm_eps,
                self.meta.rms_norm_eps,
                add_one,
                self.stream.raw(),
            )?;
            self.dispatch_linear(
                cublas,
                t_a,
                norm_a as *const c_void,
                &self.layers[l].gate_up_proj,
                d_slab_a.as_mut_ptr(),
            )?;
            self.aot.silu_and_mul_fp16(
                d_slab_a.as_ptr(),
                d_slab_b.as_mut_ptr(),
                t_a as i64,
                inter_local as i32,
                self.stream.raw(),
            )?;
            self.dispatch_linear(
                cublas,
                t_a,
                d_slab_b.as_ptr(),
                &self.layers[l].down_proj,
                d_proj_a.as_mut_ptr(),
            )?;
            pend_ffn_a = Some(hp_ar.begin_d2h(
                self.rank,
                d_proj_a.as_ptr(),
                elems_a,
                &self.stream,
            )?);

            // ---- Phase 4: Finish o_proj(B) AR + MLP(B) (overlaps down_proj(A) AR!) + Begin down_proj(B) AR ----
            if profile {
                let t_ar = Instant::now();
                hp_ar.finish_reduce_and_h2d(
                    self.rank,
                    d_proj_b.as_mut_ptr(),
                    elems_b,
                    ep_ab,
                    &self.stream,
                )?;
                ar_wait_ms += t_ar.elapsed().as_secs_f64() * 1000.0;
            } else {
                hp_ar.finish_reduce_and_h2d(
                    self.rank,
                    d_proj_b.as_mut_ptr(),
                    elems_b,
                    ep_ab,
                    &self.stream,
                )?;
            }
            self.aot.muse_postnorm_res_prenorm_fp16(
                d_proj_b.as_ptr(),
                res_b,
                post_attn_w,
                pre_ffn_w,
                norm_b,
                t_b as i32,
                h as i32,
                self.meta.post_norm_eps,
                self.meta.rms_norm_eps,
                add_one,
                self.stream.raw(),
            )?;
            self.dispatch_linear(
                cublas,
                t_b,
                norm_b as *const c_void,
                &self.layers[l].gate_up_proj,
                d_slab_a.as_mut_ptr(),
            )?;
            self.aot.silu_and_mul_fp16(
                d_slab_a.as_ptr(),
                d_slab_b.as_mut_ptr(),
                t_b as i64,
                inter_local as i32,
                self.stream.raw(),
            )?;
            self.dispatch_linear(
                cublas,
                t_b,
                d_slab_b.as_ptr(),
                &self.layers[l].down_proj,
                d_proj_b.as_mut_ptr(),
            )?;
            pend_ffn_b = Some(hp_ar.begin_d2h(
                self.rank,
                d_proj_b.as_ptr(),
                elems_b,
                &self.stream,
            )?);
        }

        // Final drain after Layer 51 (no next input_layernorm -> pre_w=null, pre_out=null).
        let last_post_ffn_w = self.layers[num_layers - 1]
            .post_feedforward_layernorm_f32
            .as_ptr();
        if let Some(ep) = pend_ffn_a.take() {
            if profile {
                let t_ar = Instant::now();
                hp_ar.finish_reduce_and_h2d(
                    self.rank,
                    d_proj_a.as_mut_ptr(),
                    elems_a,
                    ep,
                    &self.stream,
                )?;
                ar_wait_ms += t_ar.elapsed().as_secs_f64() * 1000.0;
            } else {
                hp_ar.finish_reduce_and_h2d(
                    self.rank,
                    d_proj_a.as_mut_ptr(),
                    elems_a,
                    ep,
                    &self.stream,
                )?;
            }
            self.aot.muse_postnorm_res_prenorm_fp16(
                d_proj_a.as_ptr(),
                res_a,
                last_post_ffn_w,
                std::ptr::null(),
                std::ptr::null_mut(),
                t_a as i32,
                h as i32,
                self.meta.post_norm_eps,
                self.meta.rms_norm_eps,
                add_one,
                self.stream.raw(),
            )?;
        }
        if let Some(ep) = pend_ffn_b.take() {
            if profile {
                let t_ar = Instant::now();
                hp_ar.finish_reduce_and_h2d(
                    self.rank,
                    d_proj_b.as_mut_ptr(),
                    elems_b,
                    ep,
                    &self.stream,
                )?;
                ar_wait_ms += t_ar.elapsed().as_secs_f64() * 1000.0;
            } else {
                hp_ar.finish_reduce_and_h2d(
                    self.rank,
                    d_proj_b.as_mut_ptr(),
                    elems_b,
                    ep,
                    &self.stream,
                )?;
            }
            self.aot.muse_postnorm_res_prenorm_fp16(
                d_proj_b.as_ptr(),
                res_b,
                last_post_ffn_w,
                std::ptr::null(),
                std::ptr::null_mut(),
                t_b as i32,
                h as i32,
                self.meta.post_norm_eps,
                self.meta.rms_norm_eps,
                add_one,
                self.stream.raw(),
            )?;
        }
        if let Some(t0) = profile_t0 {
            let _ = self.stream.synchronize();
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let total_tok = t_a + t_b;
            let tok_per_s = if total_ms > 0.0 {
                (total_tok as f64) * 1000.0 / total_ms
            } else {
                0.0
            };
            tracing::info!(
                rank = self.rank,
                num_seqs = view.num_seqs,
                total_tokens = total_tok,
                t_a,
                t_b,
                num_seqs_a,
                num_seqs_b,
                layers = num_layers,
                total_ms = format_args!("{total_ms:.2}"),
                ar_wait_ms = format_args!("{ar_wait_ms:.2}"),
                tok_per_s = format_args!("{tok_per_s:.1}"),
                "SM75_PROFILE_LAYERS Muse ping-pong prefill timing"
            );
        }
        Ok(())
    }

    /// Execute full 52-layer Muse-Glimmer-1.5-30B-NVFP4 forward pass + final norm + optional `lm_head` + softcap.
    /// Returns the device pointer to post-final-norm hidden states (`[total_tokens, hidden_size]` FP16).
    unsafe fn run_transformer_gpu(
        &mut self,
        cublas: &CublasHandle,
        view: &MuseStepView,
        eager: Option<&MuseEagerMeta<'_>>,
    ) -> Result<*const c_void> {
        let total_tokens = view.total_tokens;
        let num_seqs = view.num_seqs;
        let h = self.meta.hidden_size;
        let num_layers = self.layers.len();
        let softmax_scale = 1.0f32 / (self.meta.head_dim as f32).sqrt();

        let d_residual = self.arena.alloc(total_tokens * h * 2)?;
        let d_normed = self.arena.alloc(total_tokens * h * 2)?;

        // Invariant 1: NVFP4 embed_tokens + optional vision scatter + unit embed_norm(gamma=1.0, eps=1e-5).
        // Decode CUDA Graphs (`view.in_cuda_graph`) and text-only tail chunks (`vision_token_positions.is_empty()`)
        // skip scatter completely and keep single-pass fused `embed_norm`.
        let vision_scatter_ops: Vec<(usize, usize)> = if view.in_cuda_graph {
            Vec::new()
        } else if let Some(em) = eager {
            if let Some(ref vb) = em.plan.vision {
                muse_collect_vision_scatter_ops(
                    em.plan,
                    em.row_offsets,
                    total_tokens,
                    vb.patch_embeds_f16.len() / h,
                )
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let has_vision_scatter = !vision_scatter_ops.is_empty();

        match &self.embed_tokens {
            MuseEmbedTable::Nvfp4 {
                w_packed,
                w_scale_fp8,
                w_scale2,
            } => {
                // Pure text fuses unit RMSNorm in 1 pass; multimodal scatters vision features first!
                let apply_unit_rms = i32::from(self.meta.has_embed_norm && !has_vision_scatter);
                self.aot.nvfp4_embedding_lookup_fp16(
                    view.d_token_ids,
                    w_packed.as_ptr(),
                    w_scale_fp8.as_ptr(),
                    *w_scale2,
                    d_residual.as_mut_ptr(),
                    total_tokens as i32,
                    h as i32,
                    apply_unit_rms,
                    self.meta.rms_norm_eps,
                    self.stream.raw(),
                )?;
            }
            MuseEmbedTable::Fp16(table) => {
                self.aot.embedding_lookup_hc_fp16(
                    table.as_ptr(),
                    view.d_token_ids,
                    d_residual.as_mut_ptr(),
                    total_tokens as i64,
                    h as i32,
                    1,
                    self.stream.raw(),
                )?;
                if self.meta.has_embed_norm && !has_vision_scatter {
                    self.aot.rmsnorm_fp16(
                        d_residual.as_ptr(),
                        self.unit_ones_fp16.as_ptr(),
                        d_normed.as_mut_ptr(),
                        total_tokens as i64,
                        h as i32,
                        self.meta.rms_norm_eps,
                        0,
                        self.stream.raw(),
                    )?;
                    self.runtime.memcpy_d2d_async(
                        d_residual.as_mut_ptr(),
                        d_normed.as_ptr(),
                        total_tokens * h * 2,
                        &self.stream,
                    )?;
                }
            }
        }

        // Multimodal vision scatter at `<image>` token positions BEFORE unit `embed_norm(gamma=1.0, eps=1e-5)`,
        // using a bounded `<= 32 MiB` `StaticArena` staging buffer (zero `cudaMalloc` OOM!).
        if has_vision_scatter {
            if let Some(em) = eager {
                if let Some(ref vb) = em.plan.vision {
                    muse_scatter_vision_embeds_bounded(
                        &self.runtime,
                        &self.stream,
                        &mut self.arena,
                        d_residual.as_mut_ptr(),
                        &vb.patch_embeds_f16,
                        &vision_scatter_ops,
                        h,
                    )?;
                }
            }
            if self.meta.has_embed_norm {
                self.aot.rmsnorm_fp16(
                    d_residual.as_ptr(),
                    self.unit_ones_fp16.as_ptr(),
                    d_normed.as_mut_ptr(),
                    total_tokens as i64,
                    h as i32,
                    self.meta.rms_norm_eps,
                    0,
                    self.stream.raw(),
                )?;
                self.runtime.memcpy_d2d_async(
                    d_residual.as_mut_ptr(),
                    d_normed.as_ptr(),
                    total_tokens * h * 2,
                    &self.stream,
                )?;
            }
        }

        // Layer 0 input_layernorm (Gemma +1.0 pre-applied in FP16, eps=1e-5).
        self.aot.rmsnorm_fp16(
            d_residual.as_ptr(),
            self.layer0_input_norm_f16.as_ptr(),
            d_normed.as_mut_ptr(),
            total_tokens as i64,
            h as i32,
            self.meta.rms_norm_eps,
            0,
            self.stream.raw(),
        )?;

        let qkv_stride = self.shard.qkv_gate_dim_local;
        let q_dim = self.shard.q_dim_local;
        let gate_offset = self.shard.gate_offset;
        let inter_local = self.shard.inter_local;
        let gate_up_dim = self.shard.gate_up_dim_local;
        let q_chunk_w = self.graph_io.q_extract_chunk_width;
        let q_extract_cap = total_tokens * (q_dim / q_chunk_w);
        let swa_row_bytes = self.shard.kv_local * self.meta.head_dim * 2;
        let swa_ring_cap_i32 = self.swa_ring_cap as i32;

        // P0-1: Reuse non-overlapping scratch slabs across Attention and MLP phases:
        // - `d_slab_a`: `d_qkv_gate` -> `d_proj_out` (o_proj) -> `d_gate_up` -> `d_proj_out` (down_proj)
        // - `d_slab_b`: `d_attn_out` -> `d_mlp_act`
        // - `d_q_contig`: transient inside Attention checkpoint (freed before o_proj/AR/MLP)
        let layers_mark = self.arena.checkpoint();
        let slab_a_cols = qkv_stride.max(gate_up_dim).max(h);
        let slab_b_cols = q_dim.max(inter_local);

        // Gate 3 Upgrade #3: 2-Microbatch Ping-Pong Prefill Overlap with `HostPinnedPipe` AR
        // (both `num_seqs == 1` token split AND `num_seqs >= 2` clean sequence-boundary split!).
        let pingpong_plan = if !view.in_cuda_graph
            && self.tp > 1
            && self.prefill_ar_route == PrefillCollectiveRoute::HostPinnedPipe
            && !has_vision_scatter
            && env_prefill_pingpong()
            && eager.is_some()
        {
            self.host_pinned_ar.as_ref().and_then(|hp| {
                let (seq_split, t_a, t_b, max_q_a, max_q_b) = if num_seqs == 1 {
                    let (ta, tb) =
                        compute_muse_prefill_pingpong_split(total_tokens, h, hp.cap_elems())?;
                    (None, ta, tb, ta, tb)
                } else if view.swa_expanded_ring_cap == 0 {
                    let em_ref = eager?;
                    let seq_lens: Vec<usize> = em_ref
                        .plan
                        .sequences
                        .iter()
                        .map(|s| s.token_ids.len())
                        .collect();
                    let (s_split, ta, tb, qa, qb) =
                        compute_muse_multiseq_pingpong_split(&seq_lens, h, hp.cap_elems())?;
                    (Some(s_split), ta, tb, qa, qb)
                } else {
                    return None;
                };
                let t_max = t_a.max(t_b);
                let needed_bytes = (total_tokens * h
                    + t_max * (slab_a_cols + slab_b_cols + q_dim))
                    * 2
                    + if seq_split.is_none() && view.swa_expanded_ring_cap > 0 {
                        2 * view.swa_expanded_ring_cap * swa_row_bytes
                    } else {
                        0
                    }
                    + 8192;
                if self.arena.remaining_bytes() >= needed_bytes {
                    Some(MusePingPongPlan {
                        hp_ar: Arc::clone(hp),
                        seq_split,
                        t_a,
                        t_b,
                        max_q_a,
                        max_q_b,
                    })
                } else {
                    None
                }
            })
        } else {
            None
        };

        if let Some(pp) = pingpong_plan {
            let em = eager.expect("ping-pong prefill requires eager meta");
            self.run_transformer_pingpong_layers(
                cublas,
                view,
                em,
                &pp,
                d_residual.as_mut_ptr(),
                d_normed.as_mut_ptr(),
            )?;
        } else {
        let d_slab_a = self.arena.alloc(total_tokens * slab_a_cols * 2)?;
        let d_slab_b = self.arena.alloc(total_tokens * slab_b_cols * 2)?;
        let direct_proj_opt = self.prefill_direct_p2p_proj_buf(total_tokens, view.in_cuda_graph);
        let proj_out_ptr = direct_proj_opt.unwrap_or_else(|| d_slab_a.as_mut_ptr());

        let mut dflash_tap_idx = 0usize;
        for l in 0..num_layers {
            // Invariant 2: DFlash-2 residual stream capture BEFORE layer `l`'s `input_layernorm`!
            // `d_residual` always holds the exact pre-`input_layernorm` residual entering layer `l`
            // (layer `l-1`'s fused post-FFN kernel updates `d_residual` and writes `input_layernorm_l(h)` into `d_normed`).
            if !view.d_dflash_aux.is_null()
                && dflash_tap_idx < MUSE_DFLASH2_TARGET_LAYERS.len()
                && l == MUSE_DFLASH2_TARGET_LAYERS[dflash_tap_idx] as usize
            {
                self.aot.copy_strided_rows_fp16(
                    d_residual.as_ptr(),
                    view.d_dflash_aux,
                    total_tokens as i64,
                    h as i32,
                    (MUSE_DFLASH2_TARGET_LAYERS.len() * h) as i32,
                    (dflash_tap_idx * h) as i32,
                    self.stream.raw(),
                )?;
                dflash_tap_idx += 1;
            }

            let is_global = self.layers[l].is_global;
            let pool_idx = self.layers[l].pool_idx;
            let apply_rope = i32::from(self.meta.layer_apply_rope(l));
            let window_left = self.meta.layer_window_left(l);
            let use_expanded_swa = !is_global && view.swa_expanded_ring_cap > 0;

            // 1. Fused [Q, K, V, Gate] ModelOpt NVFP4 1x16 GEMM -> `d_slab_a`.
            self.dispatch_linear(
                cublas,
                total_tokens,
                d_normed.as_ptr(),
                &self.layers[l].qkv_gate_proj,
                d_slab_a.as_mut_ptr(),
            )?;

            // 2-4. QK-Norm + RoPE/NoPE + KV Store + Contiguous Q Extract + FA2 D=128 Attention -> `d_slab_b`.
            let attn_tmp_mark = self.arena.checkpoint();
            let (
                k_cache_ptr,
                v_cache_ptr,
                kv_dtype_code,
                is_swa_ring,
                slot_indices_ptr,
                attn_bt_ptr,
                attn_max_blocks,
                eff_swa_ring_cap,
            ) = if is_global {
                let g = &self.global_kv[pool_idx];
                (
                    g.k_cache.raw_mut_ptr(),
                    g.v_cache.raw_mut_ptr(),
                    self.kv_dtype.aot_format_id(),
                    0i32,
                    view.d_global_slots_i32,
                    view.d_block_table,
                    view.table_width as i32,
                    swa_ring_cap_i32,
                )
            } else if use_expanded_swa {
                // P0-2: Multi-chunk continuation where `[kv_min .. p0+L)` exceeds `swa_ring_cap = 2064`:
                // materialize a transient expanded SWA ring (`temp_cap >= window_left + max_q_len`)
                // in Arena so storing all `L` new tokens NEVER clobbers live history `[kv_min .. p0)`.
                let temp_cap = view.swa_expanded_ring_cap;
                let seq_temp_bytes = temp_cap * swa_row_bytes;
                let d_temp_k = self.arena.alloc(num_seqs * seq_temp_bytes)?;
                let d_temp_v = self.arena.alloc(num_seqs * seq_temp_bytes)?;
                let (pool_k, pool_v) = self.swa_pool.layer_ptrs(pool_idx);
                let seq_pool_bytes = self.swa_ring_cap * swa_row_bytes;
                let window_left_u = self.meta.sliding_window.saturating_sub(1);
                if let Some(em) = eager {
                    for s in 0..num_seqs {
                        let p0 = em.seq_start_positions[s];
                        let hist_start = p0.saturating_sub(window_left_u);
                        if hist_start < p0 {
                            let src_k = (pool_k as *const u8)
                                .add(em.swa_slots[s] * seq_pool_bytes)
                                as *const c_void;
                            let src_v = (pool_v as *const u8)
                                .add(em.swa_slots[s] * seq_pool_bytes)
                                as *const c_void;
                            let dst_k = (d_temp_k.as_mut_ptr() as *mut u8)
                                .add(s * seq_temp_bytes)
                                as *mut c_void;
                            let dst_v = (d_temp_v.as_mut_ptr() as *mut u8)
                                .add(s * seq_temp_bytes)
                                as *mut c_void;
                            self.copy_ring_range_d2d(
                                src_k,
                                self.swa_ring_cap,
                                dst_k,
                                temp_cap,
                                hist_start,
                                p0,
                                swa_row_bytes,
                            )?;
                            self.copy_ring_range_d2d(
                                src_v,
                                self.swa_ring_cap,
                                dst_v,
                                temp_cap,
                                hist_start,
                                p0,
                                swa_row_bytes,
                            )?;
                        }
                    }
                }
                (
                    d_temp_k.as_mut_ptr(),
                    d_temp_v.as_mut_ptr(),
                    0i32,
                    1i32,
                    view.d_tok_seq_idx,
                    std::ptr::null(),
                    0i32,
                    temp_cap as i32,
                )
            } else {
                let (kp, vp) = self.swa_pool.layer_ptrs(pool_idx);
                (
                    kp,
                    vp,
                    0i32,
                    1i32,
                    view.d_swa_tok_slots,
                    view.d_seq_swa_slots,
                    1i32,
                    swa_ring_cap_i32,
                )
            };

            self.aot.muse_qknorm_rope_kv_store_fp16(
                d_slab_a.as_mut_ptr(),
                qkv_stride as i32,
                view.d_positions,
                slot_indices_ptr,
                k_cache_ptr,
                v_cache_ptr,
                total_tokens as i32,
                self.shard.q_local as i32,
                self.shard.kv_local as i32,
                self.meta.head_dim as i32,
                self.meta.qk_scale_factor,
                self.meta.rope_theta,
                apply_rope,
                self.meta.rms_norm_eps,
                kv_dtype_code,
                is_swa_ring,
                eff_swa_ring_cap,
                self.stream.raw(),
            )?;

            // Extract contiguous Q [T, local_q_heads, 128] (0-cost alias when T == 1; 1 GPU launch when T > 1).
            let q_ptr = if total_tokens > 1 {
                let d_q = self.arena.alloc(total_tokens * q_dim * 2)?;
                self.aot.moe_gather_compact_fp16(
                    d_slab_a.as_ptr(),
                    view.d_q_extract_indices,
                    view.d_q_extract_count,
                    d_q.as_mut_ptr(),
                    q_extract_cap as i32,
                    q_chunk_w as i32,
                    self.stream.raw(),
                )?;
                d_q.as_ptr()
            } else {
                d_slab_a.as_ptr()
            };

            // Gate 3 Speed Closure: SM75 Tensor-Core `mma.sync.aligned.m16n8k8` Split-KV
            // `fa2_d128_decode_fp16` across 3 fast paths (both CUDA Graph and Eager!):
            // 1. Uniform Multi-Token Verify (`uniform_verify_m in 2..=16`): passes `batch_size = num_seqs`,
            //    `d_seq_swa_slots` / `d_block_table`, `d_seq_lens`, and `eff_splits | (verify_m << 8)`
            //    so KV is read 1x across all `verify_m` tokens & all GQA heads!
            // 2. Single-Token Decode (`is_all_single_token && T == num_seqs`): `batch_size = num_seqs`,
            //    `eff_splits` snapped to `num_sms` (1-wave 56 on T10) or `2 * num_sms` (2-wave 112 long-ctx Global!).
            // 3. Non-Uniform Verify (`T <= 64`): per-token fallback with `d_verify_seq_lens`.
            let use_uniform_verify = view.uniform_verify_m >= 2
                && view.uniform_verify_m <= 16
                && total_tokens == num_seqs * view.uniform_verify_m
                && (is_swa_ring == 0 || view.uniform_verify_m <= eff_swa_ring_cap as usize);
            let use_single_tok_decode = view.is_all_single_token && total_tokens == num_seqs;
            let use_per_tok_verify = !use_uniform_verify
                && !use_single_tok_decode
                && !view.d_verify_seq_lens.is_null()
                && (is_swa_ring != 0 || !view.d_tok_block_table.is_null());
            let use_split_kv_decode = view.swa_expanded_ring_cap == 0
                && total_tokens <= MUSE_MAX_DECODE_GRAPH_TOKENS
                && !view.d_fa2_split_scratch.is_null()
                && (use_uniform_verify || use_single_tok_decode || use_per_tok_verify);
            if use_split_kv_decode {
                let layer_long_ctx = is_swa_ring == 0 && view.is_long_ctx;
                let eff_splits =
                    muse_fa2_verify_decode_splits(total_tokens, self.num_sms, layer_long_ctx);
                let (dec_batch_size, dec_bt_ptr, dec_max_blocks, dec_seq_lens, packed_splits) =
                    if use_uniform_verify {
                        let (bt, mb) = if is_swa_ring != 0 {
                            (view.d_seq_swa_slots, 1i32)
                        } else {
                            (view.d_block_table, view.table_width as i32)
                        };
                        (
                            num_seqs as i32,
                            bt,
                            mb,
                            view.d_seq_lens,
                            muse_pack_fa2_decode_splits(eff_splits, view.uniform_verify_m),
                        )
                    } else if use_single_tok_decode {
                        let (bt, mb) = if is_swa_ring != 0 {
                            (view.d_seq_swa_slots, 1i32)
                        } else {
                            (view.d_block_table, view.table_width as i32)
                        };
                        (num_seqs as i32, bt, mb, view.d_seq_lens, eff_splits)
                    } else {
                        let (bt, mb) = if is_swa_ring != 0 {
                            (view.d_swa_tok_slots, 1i32)
                        } else {
                            (view.d_tok_block_table, view.table_width as i32)
                        };
                        (
                            total_tokens as i32,
                            bt,
                            mb,
                            view.d_verify_seq_lens,
                            eff_splits,
                        )
                    };
                self.aot.fa2_d128_decode_fp16(
                    q_ptr,
                    k_cache_ptr as *const c_void,
                    v_cache_ptr as *const c_void,
                    dec_bt_ptr,
                    dec_seq_lens,
                    d_slab_b.as_mut_ptr(),
                    std::ptr::null_mut(),
                    view.d_fa2_split_scratch,
                    dec_batch_size,
                    self.shard.q_local as i32,
                    self.shard.kv_local as i32,
                    MUSE_PAGE_SIZE as i32,
                    dec_max_blocks,
                    window_left,
                    kv_dtype_code,
                    is_swa_ring,
                    eff_swa_ring_cap,
                    softmax_scale,
                    packed_splits,
                    self.stream.raw(),
                )?;
            } else {
                self.aot.fa2_d128_paged_prefill_fp16(
                    q_ptr,
                    k_cache_ptr as *const c_void,
                    v_cache_ptr as *const c_void,
                    attn_bt_ptr,
                    view.d_seq_lens,
                    view.d_cu_seqlens,
                    d_slab_b.as_mut_ptr(),
                    std::ptr::null_mut(),
                    num_seqs as i32,
                    view.max_q_len as i32,
                    self.shard.q_local as i32,
                    self.shard.kv_local as i32,
                    MUSE_PAGE_SIZE as i32,
                    attn_max_blocks,
                    window_left,
                    kv_dtype_code,
                    is_swa_ring,
                    eff_swa_ring_cap,
                    softmax_scale,
                    self.stream.raw(),
                )?;
            }

            // Write back the newest live SWA tail `[max(p0, p1 - swa_ring_cap) .. p1)` from temp ring -> Pool 1A.
            if use_expanded_swa {
                let temp_cap = view.swa_expanded_ring_cap;
                let seq_temp_bytes = temp_cap * swa_row_bytes;
                let (pool_k, pool_v) = self.swa_pool.layer_ptrs(pool_idx);
                let seq_pool_bytes = self.swa_ring_cap * swa_row_bytes;
                if let Some(em) = eager {
                    for s in 0..num_seqs {
                        let p0 = em.seq_start_positions[s];
                        let p1 = em.seq_end_positions[s];
                        let tail_start = p0.max(p1.saturating_sub(self.swa_ring_cap));
                        if tail_start < p1 {
                            let src_k = (k_cache_ptr as *const u8)
                                .add(s * seq_temp_bytes)
                                as *const c_void;
                            let src_v = (v_cache_ptr as *const u8)
                                .add(s * seq_temp_bytes)
                                as *const c_void;
                            let dst_k = (pool_k as *mut u8)
                                .add(em.swa_slots[s] * seq_pool_bytes)
                                as *mut c_void;
                            let dst_v = (pool_v as *mut u8)
                                .add(em.swa_slots[s] * seq_pool_bytes)
                                as *mut c_void;
                            self.copy_ring_range_d2d(
                                src_k,
                                temp_cap,
                                dst_k,
                                self.swa_ring_cap,
                                tail_start,
                                p1,
                                swa_row_bytes,
                            )?;
                            self.copy_ring_range_d2d(
                                src_v,
                                temp_cap,
                                dst_v,
                                self.swa_ring_cap,
                                tail_start,
                                p1,
                                swa_row_bytes,
                            )?;
                        }
                    }
                }
            }
            self.arena.restore(attn_tmp_mark);

            // 5. Strided sigmoid attention gate (`d_slab_b *= sigmoid(gate in d_slab_a)`) + Row-Parallel `o_proj`.
            if self.meta.has_attn_gate {
                self.aot.muse_sigmoid_gate_mul_strided_fp16(
                    d_slab_b.as_mut_ptr(),
                    d_slab_a.as_ptr(),
                    total_tokens as i32,
                    q_dim as i32,
                    qkv_stride as i32,
                    gate_offset as i32,
                    self.stream.raw(),
                )?;
            }
            // `d_qkv_gate` in `d_slab_a` is now dead -> `o_proj` reuses `d_slab_a` (or direct `peer_ptrs[rank]`).
            self.dispatch_linear(
                cublas,
                total_tokens,
                d_slab_b.as_ptr(),
                &self.layers[l].o_proj,
                proj_out_ptr,
            )?;

            // 6. Lossless FP16 AR + post_attention_layernorm(1e-8, +1.0) + h += o + pre_feedforward_layernorm(1e-5, +1.0).
            let post_attn_w = self.layers[l].post_attention_layernorm_f32.as_ptr();
            let pre_ffn_w = self.layers[l].pre_feedforward_layernorm_f32.as_ptr();
            self.allreduce_postnorm_res_prenorm(
                proj_out_ptr,
                d_residual.as_mut_ptr(),
                post_attn_w,
                pre_ffn_w,
                d_normed.as_mut_ptr(),
                total_tokens,
                view.in_cuda_graph,
            )?;

            // 7. SwiGLU MLP (`gate_up_proj -> d_slab_a` + `silu_and_mul_fp16 -> d_slab_b` + `down_proj -> proj_out_ptr`).
            self.dispatch_linear(
                cublas,
                total_tokens,
                d_normed.as_ptr(),
                &self.layers[l].gate_up_proj,
                d_slab_a.as_mut_ptr(),
            )?;
            self.aot.silu_and_mul_fp16(
                d_slab_a.as_ptr(),
                d_slab_b.as_mut_ptr(),
                total_tokens as i64,
                inter_local as i32,
                self.stream.raw(),
            )?;
            self.dispatch_linear(
                cublas,
                total_tokens,
                d_slab_b.as_ptr(),
                &self.layers[l].down_proj,
                proj_out_ptr,
            )?;

            // 8. Lossless FP16 AR + post_feedforward_layernorm(1e-8, +1.0) + h += ffn + next input_layernorm(1e-5, +1.0).
            let post_ffn_w = self.layers[l].post_feedforward_layernorm_f32.as_ptr();
            let (next_in_w, next_in_out) = if l + 1 < num_layers {
                (
                    self.layers[l + 1].input_layernorm_f32.as_ptr(),
                    d_normed.as_mut_ptr(),
                )
            } else {
                (std::ptr::null(), std::ptr::null_mut())
            };
            self.allreduce_postnorm_res_prenorm(
                proj_out_ptr,
                d_residual.as_mut_ptr(),
                post_ffn_w,
                next_in_w,
                next_in_out,
                total_tokens,
                view.in_cuda_graph,
            )?;
        }
        }
        // Release shared layer slabs before `lm_head` so Arena headroom is maximized.
        self.arena.restore(layers_mark);

        // Invariant 7a: Final norm is PLAIN RMSNorm (`add_unit_offset = 0`, NEVER +1.0!), `eps = 1e-5`.
        self.aot.rmsnorm_fp16(
            d_residual.as_ptr(),
            self.final_norm_f16.as_ptr(),
            d_normed.as_mut_ptr(),
            total_tokens as i64,
            h as i32,
            self.meta.rms_norm_eps,
            0,
            self.stream.raw(),
        )?;

        if !view.compute_lm_head {
            return Ok(d_normed.as_ptr());
        }

        let lm_mark = self.arena.checkpoint();
        let (lm_in_ptr, lm_rows) = if view.lm_head_all_rows {
            (d_normed.as_ptr(), total_tokens)
        } else {
            let em = eager.expect("eager meta required for last-token lm_head gather");
            let d_last = self.arena.alloc(num_seqs * h * 2)?;
            for s in 0..num_seqs {
                let last_row = (em.h_cu_seqlens[s + 1] - 1).max(0) as usize;
                self.runtime.memcpy_d2d_async(
                    (d_last.as_mut_ptr() as *mut u8).add(s * h * 2) as *mut c_void,
                    (d_normed.as_ptr() as *const u8).add(last_row * h * 2) as *const c_void,
                    h * 2,
                    &self.stream,
                )?;
            }
            (d_last.as_ptr(), num_seqs)
        };

        // Invariant 7b-7c: Vocab-sharded 64-aligned NVFP4 `lm_head` + GPU `softcap_logits_fp32`,
        // chunked automatically along `lm_rows` if needed so `d_logits` can NEVER OOM Arena.
        let logit_row_bytes = self.shard.vocab_local * 2;
        let max_chunk_rows = if view.in_cuda_graph {
            lm_rows.max(1)
        } else {
            (self.arena.remaining_bytes() / logit_row_bytes.max(1))
                .clamp(1, lm_rows.max(1))
        };
        let d_logits = self.arena.alloc(max_chunk_rows * logit_row_bytes)?;
        let mut r_start = 0usize;
        while r_start < lm_rows {
            let cur_rows = (lm_rows - r_start).min(max_chunk_rows);
            let cur_in_ptr =
                (lm_in_ptr as *const u8).add(r_start * h * 2) as *const c_void;
            self.dispatch_linear(
                cublas,
                cur_rows,
                cur_in_ptr,
                &self.lm_head_tp,
                d_logits.as_mut_ptr(),
            )?;

            // Optional per-step GrammarMaskHook bitmask (eager path).
            if !view.in_cuda_graph {
                if let Some(ref hook) = self.grammar_mask_hook {
                    if hook.has_any_mask() {
                        let mut h_row = vec![0u16; self.shard.vocab_local];
                        self.stream.synchronize()?;
                        for lr in 0..cur_rows {
                            let r = r_start + lr;
                            let s_idx = if view.lm_head_all_rows {
                                eager
                                    .map(|em| {
                                        (0..num_seqs)
                                            .rev()
                                            .find(|&s| (em.h_cu_seqlens[s] as usize) <= r)
                                            .unwrap_or(0)
                                    })
                                    .unwrap_or_else(|| r.min(num_seqs.saturating_sub(1)))
                            } else {
                                r.min(num_seqs.saturating_sub(1))
                            };
                            if hook.slot_mask(s_idx).is_some() {
                                let row_dev =
                                    (d_logits.as_mut_ptr() as *mut u8).add(lr * logit_row_bytes);
                                self.runtime.memcpy_d2h_async(
                                    bytemuck::cast_slice_mut(&mut h_row),
                                    row_dev as *const c_void,
                                    &self.stream,
                                )?;
                                self.stream.synchronize()?;
                                muse_apply_grammar_mask_f16_shard(
                                    hook,
                                    s_idx,
                                    self.shard.vocab_offset,
                                    &mut h_row,
                                );
                                self.runtime.memcpy_h2d_async(
                                    row_dev as *mut c_void,
                                    bytemuck::cast_slice(&h_row),
                                    &self.stream,
                                )?;
                            }
                        }
                    }
                }
            }

            // Monotonicity of `softcap * tanh((x * mult) / softcap)` preserves exact argmax & top-K.
            if !view.compute_lse_host_softcap {
                if view.use_topk_extract {
                    let out_ids_ptr = view.d_out_topk_ids.add(r_start * view.extract_k);
                    let out_vals_ptr = view.d_out_topk_vals.add(r_start * view.extract_k);
                    self.aot.topk_vocab_fp16(
                        d_logits.as_ptr(),
                        out_ids_ptr,
                        out_vals_ptr,
                        cur_rows as i32,
                        self.shard.vocab_local as i32,
                        self.shard.vocab_offset as i32,
                        view.extract_k as i32,
                        self.stream.raw(),
                    )?;
                    self.aot.softcap_logits_fp32(
                        out_vals_ptr,
                        (cur_rows * view.extract_k) as i64,
                        self.meta.output_multiplier,
                        self.meta.final_logit_softcapping,
                        self.stream.raw(),
                    )?;
                } else {
                    let out_ids_ptr = view.d_out_ids.add(r_start);
                    let out_vals_ptr = view.d_out_vals.add(r_start);
                    self.aot.argmax_with_val_fp16(
                        d_logits.as_ptr(),
                        out_ids_ptr,
                        out_vals_ptr,
                        cur_rows as i32,
                        self.shard.vocab_local as i32,
                        self.shard.vocab_offset as i32,
                        self.stream.raw(),
                    )?;
                    self.aot.softcap_logits_fp32(
                        out_vals_ptr,
                        cur_rows as i64,
                        self.meta.output_multiplier,
                        self.meta.final_logit_softcapping,
                        self.stream.raw(),
                    )?;
                }
            }
            r_start += cur_rows;
        }

        self.arena.restore(lm_mark);
        Ok(d_normed.as_ptr())
    }

    /// Chunked exact full-vocab `lm_head` + GPU `softcap_logits_fp32` + repetition penalty + LSE + top-K
    /// (used strictly on eager steps requesting OpenAI `logprobs` or `repetition_penalty != 1.0`,
    /// bounded to `<= 64` rows per chunk so Arena can NEVER OOM, P0-1).
    #[allow(clippy::too_many_arguments)]
    fn run_exact_softcap_host_reduction_chunked(
        &mut self,
        plan: &StepPlan,
        lm_in_ptr: *const c_void,
        lm_rows: usize,
        lm_head_all_rows: bool,
        extract_k: usize,
        row_offsets: &[usize],
        swa_slots: &[usize],
    ) -> Result<(Vec<i32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let vl = self.shard.vocab_local;
        let vo = self.shard.vocab_offset;
        let h = self.meta.hidden_size;
        let num_seqs = plan.sequences.len();

        let mut h_tk_ids = vec![0i32; lm_rows * extract_k];
        let mut h_tk_vals = vec![f32::NEG_INFINITY; lm_rows * extract_k];
        let mut h_lse_max = vec![f32::NEG_INFINITY; lm_rows];
        let mut h_lse_sum = vec![0.0f32; lm_rows];

        // Reserve space for both FP16 logits (2 B/elem) and FP32 softcap buffer (4 B/elem) per chunk.
        let bytes_per_row_pair = vl.saturating_mul(6).max(1);
        let chunk_cap = (self.arena.remaining_bytes() / bytes_per_row_pair)
            .clamp(1, MUSE_EXACT_LM_HEAD_MAX_CHUNK_ROWS)
            .min(lm_rows.max(1));
        let sc_mark = self.arena.checkpoint();
        let d_logits_f16 = self.arena.alloc(chunk_cap * vl * 2)?;
        let d_logits_f32 = self.arena.alloc_typed::<f32>(chunk_cap * vl).ok();

        let mut raw_f16 = vec![0u16; chunk_cap * vl];
        let mut logits_f32 = vec![0.0f32; chunk_cap * vl];

        let mut r_start = 0usize;
        while r_start < lm_rows {
            let cur_rows = (lm_rows - r_start).min(chunk_cap);
            let cur_elems = cur_rows * vl;
            let cur_in_ptr =
                unsafe { (lm_in_ptr as *const u8).add(r_start * h * 2) as *const c_void };
            {
                let cublas_arc = Arc::clone(&self.cublas);
                let cublas = cublas_arc
                    .lock()
                    .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
                unsafe {
                    self.dispatch_linear(
                        &cublas,
                        cur_rows,
                        cur_in_ptr,
                        &self.lm_head_tp,
                        d_logits_f16.as_mut_ptr(),
                    )?;
                }
            }
            unsafe {
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut raw_f16[..cur_elems]),
                    d_logits_f16.as_ptr(),
                    &self.stream,
                )?;
            }
            self.stream.synchronize()?;

            for (dst, &bits) in logits_f32[..cur_elems].iter_mut().zip(&raw_f16[..cur_elems]) {
                *dst = f16_bits_to_f32(bits);
            }

            if let Some(d_f32) = d_logits_f32 {
                unsafe {
                    self.runtime.memcpy_h2d_async(
                        d_f32.as_mut_ptr(),
                        bytemuck::cast_slice(&logits_f32[..cur_elems]),
                        &self.stream,
                    )?;
                    self.aot.softcap_logits_fp32(
                        d_f32.as_mut_ptr() as *mut f32,
                        cur_elems as i64,
                        self.meta.output_multiplier,
                        self.meta.final_logit_softcapping,
                        self.stream.raw(),
                    )?;
                    self.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut logits_f32[..cur_elems]),
                        d_f32.as_ptr(),
                        &self.stream,
                    )?;
                }
                self.stream.synchronize()?;
            } else {
                for v in &mut logits_f32[..cur_elems] {
                    *v = muse_softcap_f32(
                        *v,
                        self.meta.output_multiplier,
                        self.meta.final_logit_softcapping,
                    );
                }
            }

            for lr in 0..cur_rows {
                let r = r_start + lr;
                let s_idx = if lm_head_all_rows {
                    row_offsets
                        .iter()
                        .rposition(|&off| off <= r)
                        .unwrap_or(0)
                } else {
                    r.min(num_seqs - 1)
                };
                let slot = swa_slots[s_idx];
                let rp = plan.sequences[s_idx].sampling.repetition_penalty;
                let row = &mut logits_f32[lr * vl..(lr + 1) * vl];

                if (rp - 1.0).abs() > 1e-5 {
                    for seen_tok in self.seq_seen_tokens[slot].recent_tokens_u32() {
                        let t = seen_tok as usize;
                        if t >= vo && t < vo + vl {
                            let v = &mut row[t - vo];
                            if v.is_finite() {
                                *v = if *v > 0.0 { *v / rp } else { *v * rp };
                            }
                        }
                    }
                }
                if let Some(ref hook) = self.grammar_mask_hook {
                    if hook.slot_mask(s_idx).is_some() {
                        for (local_i, v) in row.iter_mut().enumerate() {
                            if !hook.is_token_allowed(s_idx, vo + local_i) {
                                *v = f32::NEG_INFINITY;
                            }
                        }
                    }
                }

                let mut row_max = f32::NEG_INFINITY;
                for &v in row.iter() {
                    if !v.is_nan() && v > row_max {
                        row_max = v;
                    }
                }
                h_lse_max[r] = row_max;
                if row_max.is_finite() {
                    let mut sum = 0.0f64;
                    for &v in row.iter() {
                        if v.is_finite() {
                            sum += ((v - row_max) as f64).exp();
                        }
                    }
                    h_lse_sum[r] = sum as f32;
                }

                let mut pairs: Vec<(i32, f32)> = row
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        (
                            (vo + i) as i32,
                            if v.is_nan() { f32::NEG_INFINITY } else { v },
                        )
                    })
                    .collect();
                let k = extract_k.min(pairs.len());
                if k < pairs.len() {
                    pairs.select_nth_unstable_by(k, |a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    pairs.truncate(k);
                }
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let dst = r * extract_k;
                for (j, &(id, v)) in pairs.iter().take(extract_k).enumerate() {
                    h_tk_ids[dst + j] = id;
                    h_tk_vals[dst + j] = v;
                }
            }
            r_start += cur_rows;
        }
        self.arena.restore(sc_mark);

        Ok((h_tk_ids, h_tk_vals, h_lse_max, h_lse_sum))
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_outputs(
        &mut self,
        plan: &StepPlan,
        swa_slots: &[usize],
        row_offsets: &[usize],
        start_positions: &[u32],
        lm_rows: usize,
        lm_head_all_rows: bool,
        use_topk_extract: bool,
        extract_k: usize,
        h_out_ids: &[i32],
        h_out_vals: &[f32],
        h_topk_ids: &[i32],
        h_topk_vals: &[f32],
        h_lse_max: &[f32],
        h_lse_sum: &[f32],
        d_dflash_aux: *const c_void,
        step_elapsed_ms: f64,
    ) -> Result<ForwardOutput> {
        let num_seqs = plan.sequences.len();
        let any_logprobs = plan.sequences.iter().any(|s| s.sampling.logprobs);
        let global_log_z = if any_logprobs && !h_lse_max.is_empty() {
            self.tp_sync
                .reduce_vocab_lse_batch(self.rank as u32, h_lse_max, h_lse_sum)
        } else {
            Vec::new()
        };

        let (row_tokens, merged_topk_ids, merged_topk_vals) = if use_topk_extract {
            let local_u32: Vec<u32> = h_topk_ids.iter().map(|&id| id.max(0) as u32).collect();
            let (m_ids, m_vals) = self.tp_sync.merge_vocab_topk_batch(
                self.rank as u32,
                &local_u32,
                h_topk_vals,
                lm_rows,
                extract_k,
            );
            let mut toks = Vec::with_capacity(lm_rows);
            for r in 0..lm_rows {
                let s_idx = if lm_head_all_rows {
                    row_offsets
                        .iter()
                        .rposition(|&off| off <= r)
                        .unwrap_or(0)
                } else {
                    r.min(num_seqs - 1)
                };
                let sp = &plan.sequences[s_idx].sampling;
                let max_len = m_ids.len().min(m_vals.len());
                let base = r.saturating_mul(extract_k).min(max_len);
                let end = base.saturating_add(extract_k).min(max_len);
                let is_seq_greedy =
                    sp.temperature <= 1e-5 && (sp.repetition_penalty - 1.0).abs() <= 1e-5;
                if is_seq_greedy {
                    let tok = if let Some(ref hook) = self.grammar_mask_hook {
                        m_ids[base..end]
                            .iter()
                            .zip(&m_vals[base..end])
                            .find(|(&id, &v)| {
                                v > f32::NEG_INFINITY
                                    && hook.is_token_allowed(s_idx, id as usize)
                            })
                            .map(|(&id, _)| id)
                            .unwrap_or_else(|| {
                                let fb = m_ids.get(base).copied().unwrap_or(0);
                                muse_enforce_grammar_token(hook, s_idx, fb, self.meta.vocab_size as u32)
                            })
                    } else {
                        m_ids.get(base).copied().unwrap_or(0)
                    };
                    toks.push(tok);
                } else {
                    let seed = sp.seed.unwrap_or(
                        plan.step_id ^ (plan.sequences[s_idx].seq_id << 16) ^ (r as u64),
                    );
                    let cands: Vec<(i32, f32)> = m_ids[base..end]
                        .iter()
                        .zip(&m_vals[base..end])
                        .map(|(&id, &v)| {
                            let eff_v = match self.grammar_mask_hook.as_ref() {
                                Some(hook) if !hook.is_token_allowed(s_idx, id as usize) => {
                                    f32::NEG_INFINITY
                                }
                                _ => v,
                            };
                            (id as i32, eff_v)
                        })
                        .collect();
                    let (tok, _) = sample_from_candidates(&cands, sp, seed);
                    toks.push(tok);
                }
            }
            (toks, m_ids, m_vals)
        } else {
            let local_u32: Vec<u32> = h_out_ids.iter().map(|&id| id.max(0) as u32).collect();
            let winners =
                self.tp_sync
                    .reduce_vocab_argmax_batch(self.rank as u32, &local_u32, h_out_vals);
            (winners, Vec::new(), Vec::new())
        };

        let mut next_token_ids = Vec::with_capacity(num_seqs);
        let mut emitted_tokens = Vec::with_capacity(num_seqs);
        let mut accepted_drafts = Vec::with_capacity(num_seqs);
        let mut committed_slot_idx = Vec::with_capacity(num_seqs);
        let mut emitted_logprobs = Vec::with_capacity(num_seqs);
        let mut bonus_tokens = Vec::with_capacity(num_seqs);
        let mut next_positions = Vec::with_capacity(num_seqs);
        let mut committed_counts = Vec::with_capacity(num_seqs);

        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let slot = swa_slots[s_idx];
            if seq.is_prefill && !seq.is_final_prefill_chunk {
                emitted_tokens.push(Vec::new());
                accepted_drafts.push(0);
                committed_slot_idx.push(0);
                emitted_logprobs.push(Vec::new());
                bonus_tokens.push(0);
                next_positions.push(seq.context_len);
                committed_counts.push(seq.token_ids.len());
                continue;
            }
            if !seq.is_prefill && !seq.draft_tokens.is_empty() && lm_head_all_rows {
                let r0 = row_offsets[s_idx];
                let r1 = (r0 + seq.token_ids.len()).min(row_tokens.len());
                let mut seq_preds = row_tokens[r0..r1].to_vec();
                if let (Some(ref hook), Some(first)) =
                    (&self.grammar_mask_hook, seq_preds.first_mut())
                {
                    *first = muse_enforce_grammar_token(
                        hook,
                        s_idx,
                        *first,
                        self.meta.vocab_size as u32,
                    );
                }
                let (emitted, acc, bonus, commit_idx) =
                    muse_verify_draft_rows(&seq_preds, &seq.draft_tokens);
                let rb = MuseRollbackPlan::compute(
                    MuseSeqRollbackSpec {
                        seq_slot: slot as u32,
                        pre_verify_len: start_positions[s_idx],
                        verify_width: seq.token_ids.len() as u32,
                        accepted_drafts: acc as u32,
                        remaining_output_budget: None,
                        verify_row_offset: r0,
                    },
                    MUSE_PAGE_SIZE as u32,
                    self.meta.sliding_window as u32,
                    self.swa_ring_cap as u32,
                )?;
                if !rb.swa_ring.wrap_safe {
                    tracing::warn!(
                        rank = self.rank,
                        seq_id = seq.seq_id,
                        slot,
                        pre_verify_len = start_positions[s_idx],
                        verify_width = seq.token_ids.len(),
                        swa_ring_cap = self.swa_ring_cap,
                        "Muse SWA ring verify rollback exceeded wrap-safe capacity"
                    );
                }
                for &t in &emitted {
                    self.seq_seen_tokens[slot].insert(t);
                }
                if seq.sampling.logprobs && use_topk_extract {
                    let mut lps = Vec::with_capacity(emitted.len());
                    for (j, &tok) in emitted.iter().enumerate() {
                        let r = r0 + j;
                        let base = r.saturating_mul(extract_k);
                        let end = (base + extract_k)
                            .min(merged_topk_ids.len())
                            .min(merged_topk_vals.len());
                        let (ids_s, vals_s) = if base < end {
                            (&merged_topk_ids[base..end], &merged_topk_vals[base..end])
                        } else {
                            (&[][..], &[][..])
                        };
                        let lz = global_log_z.get(r).copied().unwrap_or(f32::NAN);
                        lps.push(muse_build_token_logprob_entry(
                            tok,
                            ids_s,
                            vals_s,
                            lz,
                            seq.sampling.top_logprobs as usize,
                        ));
                    }
                    emitted_logprobs.push(lps);
                } else {
                    emitted_logprobs.push(Vec::new());
                }
                next_token_ids.push(bonus);
                emitted_tokens.push(emitted);
                accepted_drafts.push(acc as u8);
                committed_slot_idx.push(commit_idx as u8);
                bonus_tokens.push(bonus);
                next_positions.push(rb.committed_len);
                committed_counts.push(rb.keep as usize);
            } else {
                let row = if lm_head_all_rows {
                    (row_offsets[s_idx] + seq.token_ids.len().saturating_sub(1))
                        .min(row_tokens.len().saturating_sub(1))
                } else {
                    s_idx.min(row_tokens.len().saturating_sub(1))
                };
                let mut tok = row_tokens[row];
                if let Some(ref hook) = self.grammar_mask_hook {
                    tok = muse_enforce_grammar_token(
                        hook,
                        s_idx,
                        tok,
                        self.meta.vocab_size as u32,
                    );
                }
                self.seq_seen_tokens[slot].insert(tok);
                if seq.sampling.logprobs && use_topk_extract {
                    let base = row.saturating_mul(extract_k);
                    let end = (base + extract_k)
                        .min(merged_topk_ids.len())
                        .min(merged_topk_vals.len());
                    let (ids_s, vals_s) = if base < end {
                        (&merged_topk_ids[base..end], &merged_topk_vals[base..end])
                    } else {
                        (&[][..], &[][..])
                    };
                    let lz = global_log_z.get(row).copied().unwrap_or(f32::NAN);
                    emitted_logprobs.push(vec![muse_build_token_logprob_entry(
                        tok,
                        ids_s,
                        vals_s,
                        lz,
                        seq.sampling.top_logprobs as usize,
                    )]);
                } else {
                    emitted_logprobs.push(Vec::new());
                }
                next_token_ids.push(tok);
                emitted_tokens.push(vec![tok]);
                accepted_drafts.push(0);
                committed_slot_idx.push(0);
                bonus_tokens.push(tok);
                if seq.is_prefill {
                    next_positions.push(seq.context_len);
                    committed_counts.push(seq.token_ids.len());
                } else {
                    next_positions.push(start_positions[s_idx].saturating_add(1));
                    committed_counts.push(1);
                }
            }
        }

        // Worker-colocated GPU DFlash-2 context ingestion, adaptive width selection (TP-synced!),
        // and next-step draft block proposal. Target forward & D2H readback are already synchronized
        // and `d_dflash_aux` lives in persistent device memory outside `self.arena`, so resetting
        // `self.arena` gives the drafter full workspace headroom.
        let mut next_drafts = vec![Vec::new(); num_seqs];
        if self.dflash2.is_some() {
            self.arena.reset();
            let swa_ring_cap = self.swa_ring_cap;
            let sliding_window = self.meta.sliding_window;
            let enable_cuda_graph = self.config.enable_cuda_graph;
            let graph_max_seqs = self.graph_io.max_seqs;
            let graph_max_tokens = self.graph_io.max_tokens;
            let rank = self.rank;
            let tp = self.tp;
            let hidden_size = self.meta.hidden_size;
            let embed_tokens_tp_ptr = match &self.embed_tokens {
                MuseEmbedTable::Nvfp4 { w_packed, .. } => w_packed.as_ptr(),
                MuseEmbedTable::Fp16(table) => unsafe {
                    (table.as_ptr() as *const u8)
                        .add(self.shard.vocab_offset * hidden_size * 2)
                        as *const c_void
                },
            };
            let lm_head_tp_ptr = match &self.lm_head_tp {
                MuseLinearWeight::Nvfp4 { repacked, .. } => repacked.as_ptr(),
                MuseLinearWeight::Fp16 { weight, .. } => weight.as_ptr(),
            };
            let cublas_arc = Arc::clone(&self.cublas);
            let cublas = cublas_arc.lock().map_err(|_| {
                Sm75Error::Internal(
                    "CublasHandle mutex poisoned during Muse DFlash-2 propose".to_string(),
                )
            })?;

            if let Some(ref mut drafter) = self.dflash2 {
                let mut refs = SpecRuntimeRefs {
                    config: &self.config,
                    rank: rank as u32,
                    world_size: tp as u32,
                    device_id: self.device_id,
                    runtime: &self.runtime,
                    aot: &self.aot,
                    cublas: &cublas,
                    stream: &self.stream,
                    p2p_buffers: self.p2p_buffers.as_ref(),
                    nccl_comm: self.nccl_comm.as_ref(),
                    tp_sync: &self.tp_sync,
                    embed_tokens_tp: embed_tokens_tp_ptr,
                    vocab_start: self.shard.vocab_offset as u32,
                    vocab_end: self.shard.vocab_end as u32,
                    lm_head_tp: lm_head_tp_ptr,
                    lm_head_int8: None,
                    vocab_size: self.meta.vocab_size as u32,
                    arena: &mut self.arena,
                };

                let select_synced_draft_width =
                    |drafter: &mut Qwen4DFlash2GpuDrafter,
                     tp_sync: &TpSyncState,
                     group_indices: &[usize]|
                     -> usize {
                        if group_indices.is_empty() {
                            return 0;
                        }
                        let g_seq_ids: Vec<u64> = group_indices
                            .iter()
                            .map(|&i| plan.sequences[i].seq_id)
                            .collect();
                        let g_greedy = group_indices
                            .iter()
                            .all(|&i| plan.sequences[i].sampling.temperature <= 1e-5);
                        let g_sentinel = g_seq_ids.iter().any(|&id| id == 0);
                        let max_spec = drafter.num_spec_tokens();
                        let g_len = g_seq_ids.len();
                        let fits = |verify_width: usize| -> bool {
                            let swa_safe = swa_ring_cap
                                >= sliding_window.saturating_add(verify_width.saturating_sub(1));
                            let graph_safe = !enable_cuda_graph
                                || g_len > graph_max_seqs
                                || g_len.saturating_mul(verify_width) <= graph_max_tokens;
                            swa_safe && graph_safe
                        };
                        let local_width = if g_sentinel {
                            drafter
                                .adaptive_controller()
                                .allowed_drafts(g_len)
                                .fitting(max_spec, |k| fits(k + 1))
                        } else {
                            drafter
                                .adaptive_controller_mut()
                                .select_decision(&g_seq_ids, g_greedy, max_spec, fits)
                                .draft_width
                        };
                        if tp > 1 {
                            let lid = if rank == 0 { local_width as u32 } else { 0u32 };
                            let lval = if rank == 0 {
                                1.0f32
                            } else {
                                f32::NEG_INFINITY
                            };
                            tp_sync
                                .reduce_vocab_argmax_batch(rank as u32, &[lid], &[lval])
                                .first()
                                .copied()
                                .unwrap_or(local_width as u32)
                                as usize
                        } else {
                            local_width
                        }
                    };

                let any_prefill = plan.sequences.iter().any(|s| s.is_prefill);
                let all_prefill = plan.sequences.iter().all(|s| s.is_prefill);

                // 1. Feed prompt context residuals into all 5 DFlash-2 SWA KV rings.
                if any_prefill && !d_dflash_aux.is_null() {
                    if all_prefill {
                        let p_slots: Vec<u32> = swa_slots.iter().map(|&s| s as u32).collect();
                        let p_counts: Vec<u32> = plan
                            .sequences
                            .iter()
                            .map(|s| s.token_ids.len() as u32)
                            .collect();
                        drafter.on_prefill_context(
                            &mut refs,
                            &p_slots,
                            start_positions,
                            &p_counts,
                            d_dflash_aux,
                        )?;
                    } else {
                        let aux_row_bytes =
                            MUSE_DFLASH2_TARGET_LAYERS.len() * hidden_size * 2;
                        for (s_idx, seq) in plan.sequences.iter().enumerate() {
                            if seq.is_prefill {
                                let sub_aux = unsafe {
                                    (d_dflash_aux as *const u8)
                                        .add(row_offsets[s_idx] * aux_row_bytes)
                                        as *const c_void
                                };
                                drafter.on_prefill_context(
                                    &mut refs,
                                    &[swa_slots[s_idx] as u32],
                                    &[start_positions[s_idx]],
                                    &[seq.token_ids.len() as u32],
                                    sub_aux,
                                )?;
                            }
                        }
                    }
                }

                // 2. Observe decode timing/acceptance & propose next step's adaptive draft tokens.
                if !any_prefill {
                    let is_sentinel = plan.sequences.iter().any(|s| s.seq_id == 0);
                    if !is_sentinel {
                        let shared_elapsed_ms = if tp > 1 {
                            let local_ms = if rank == 0 {
                                step_elapsed_ms as f32
                            } else {
                                0.0f32
                            };
                            refs.tp_sync
                                .sum_f32_slice(rank as u32, &[local_ms])
                                .first()
                                .copied()
                                .unwrap_or(step_elapsed_ms as f32)
                                as f64
                        } else {
                            step_elapsed_ms
                        };
                        let seq_ids: Vec<u64> =
                            plan.sequences.iter().map(|s| s.seq_id).collect();
                        let decode_greedy = plan
                            .sequences
                            .iter()
                            .all(|s| s.sampling.temperature <= 1e-5);
                        let max_proposed = plan
                            .sequences
                            .iter()
                            .map(|s| s.draft_tokens.len())
                            .max()
                            .unwrap_or(0);
                        if max_proposed > 0 {
                            let proposed_per_seq: Vec<usize> =
                                plan.sequences.iter().map(|s| s.draft_tokens.len()).collect();
                            let accepted_per_seq: Vec<usize> =
                                accepted_drafts.iter().map(|&a| a as usize).collect();
                            drafter.adaptive_controller_mut().observe_spec_step(
                                &seq_ids,
                                decode_greedy,
                                max_proposed,
                                &proposed_per_seq,
                                &accepted_per_seq,
                                shared_elapsed_ms,
                            );
                        } else {
                            drafter.adaptive_controller_mut().observe_plain_step(
                                &seq_ids,
                                decode_greedy,
                                shared_elapsed_ms,
                            );
                        }
                    }
                    let all_indices: Vec<usize> = (0..num_seqs).collect();
                    let draft_width =
                        select_synced_draft_width(drafter.as_mut(), refs.tp_sync, &all_indices);
                    let d_slots: Vec<u32> = swa_slots.iter().map(|&s| s as u32).collect();
                    let proposed = drafter.propose_after_step_with_width(
                        &mut refs,
                        &d_slots,
                        &bonus_tokens,
                        &next_positions,
                        row_offsets,
                        &committed_counts,
                        d_dflash_aux,
                        draft_width,
                    )?;
                    for (i, d) in proposed.into_iter().enumerate().take(num_seqs) {
                        next_drafts[i] = d;
                    }
                } else {
                    // Separate final-prefill seqs (`d_dflash_aux = null`, already ingested by
                    // `on_prefill_context`) from co-batched decode seqs (live `d_dflash_aux`).
                    let mut pf_idx = Vec::new();
                    let mut pf_slots = Vec::new();
                    let mut pf_bonus = Vec::new();
                    let mut pf_pos = Vec::new();
                    let mut pf_offs = Vec::new();
                    let mut pf_cnts = Vec::new();

                    let mut dc_idx = Vec::new();
                    let mut dc_slots = Vec::new();
                    let mut dc_bonus = Vec::new();
                    let mut dc_pos = Vec::new();
                    let mut dc_offs = Vec::new();
                    let mut dc_cnts = Vec::new();

                    for (s_idx, seq) in plan.sequences.iter().enumerate() {
                        if seq.is_prefill {
                            if seq.is_final_prefill_chunk {
                                pf_idx.push(s_idx);
                                pf_slots.push(swa_slots[s_idx] as u32);
                                pf_bonus.push(bonus_tokens[s_idx]);
                                pf_pos.push(next_positions[s_idx]);
                                pf_offs.push(row_offsets[s_idx]);
                                pf_cnts.push(committed_counts[s_idx]);
                            }
                        } else {
                            dc_idx.push(s_idx);
                            dc_slots.push(swa_slots[s_idx] as u32);
                            dc_bonus.push(bonus_tokens[s_idx]);
                            dc_pos.push(next_positions[s_idx]);
                            dc_offs.push(row_offsets[s_idx]);
                            dc_cnts.push(committed_counts[s_idx]);
                        }
                    }

                    if !pf_idx.is_empty() {
                        let pf_width =
                            select_synced_draft_width(drafter.as_mut(), refs.tp_sync, &pf_idx);
                        let proposed = drafter.propose_after_step_with_width(
                            &mut refs,
                            &pf_slots,
                            &pf_bonus,
                            &pf_pos,
                            &pf_offs,
                            &pf_cnts,
                            std::ptr::null(),
                            pf_width,
                        )?;
                        for (&s_idx, d) in pf_idx.iter().zip(proposed.into_iter()) {
                            next_drafts[s_idx] = d;
                        }
                    }
                    if !dc_idx.is_empty() {
                        let dc_width =
                            select_synced_draft_width(drafter.as_mut(), refs.tp_sync, &dc_idx);
                        let proposed = drafter.propose_after_step_with_width(
                            &mut refs,
                            &dc_slots,
                            &dc_bonus,
                            &dc_pos,
                            &dc_offs,
                            &dc_cnts,
                            d_dflash_aux,
                            dc_width,
                        )?;
                        for (&s_idx, d) in dc_idx.iter().zip(proposed.into_iter()) {
                            next_drafts[s_idx] = d;
                        }
                    }
                }
            }
        }

        Ok(ForwardOutput {
            next_token_ids,
            target_probs: Vec::new(),
            aux_hidden_layer_ids: if self.dflash2_capture_enabled {
                MUSE_DFLASH2_TARGET_LAYERS.to_vec()
            } else {
                Vec::new()
            },
            emitted_tokens,
            accepted_drafts,
            committed_slot_idx,
            next_drafts,
            emitted_logprobs,
        })
    }
}

fn load_muse_weights_from_safetensors(
    inspector: &RealCheckpointInspector,
    lm_prefix: &str,
    meta: &MuseRuntimeMeta,
    shard: &MuseTpShardLayout,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
) -> Result<(
    MuseEmbedTable,
    DeviceBuffer,
    DeviceBuffer,
    MuseLinearWeight,
    Vec<MuseLayerWeights>,
)> {
    // Prefetch all language-model shards in parallel.
    let mut prefetch_names = Vec::with_capacity(meta.num_layers * 16 + 8);
    prefetch_names.push(format!("{lm_prefix}embed_tokens.weight"));
    prefetch_names.push(format!("{lm_prefix}norm.weight"));
    prefetch_names.push("lm_head.weight".to_string());
    for l in 0..meta.num_layers {
        let p = format!("{lm_prefix}layers.{l}");
        for suffix in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.gate_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ] {
            prefetch_names.push(format!("{p}.{suffix}"));
        }
    }
    let _ = inspector.prefetch_shards_for_tensors(&prefetch_names);

    let embed_tokens = load_muse_embed_tokens(inspector, runtime, lm_prefix)?;

    // Invariant 7: Final norm is PLAIN RMSNorm (NEVER +1.0!).
    let final_norm_candidates = [
        format!("{lm_prefix}norm.weight"),
        "model.language_model.norm.weight".to_string(),
        "model.norm.weight".to_string(),
    ];
    let final_norm_name = final_norm_candidates
        .iter()
        .find(|n| inspector.has_tensor(n))
        .cloned()
        .ok_or_else(|| {
            Sm75Error::Loader(format!(
                "Muse-Glimmer missing final norm.weight (tried: {})",
                final_norm_candidates.join(", ")
            ))
        })?;
    let (final_norm_raw_f32, _) = inspector.read_tensor_as_f32(&final_norm_name)?;
    let final_norm_f16 = upload_f16(runtime, &f32_plain_to_f16(&final_norm_raw_f32))?;

    let lm_head_tp = load_muse_lm_head(inspector, runtime, aot, stream, lm_prefix, shard)?;

    // Layer 0 input_layernorm FP16 pre-offset `(1.0 + w)` for initial `rmsnorm_fp16(..., add_unit_offset=0)`.
    let (l0_in_f32, _) =
        inspector.read_tensor_as_f32(&format!("{lm_prefix}layers.0.input_layernorm.weight"))?;
    let layer0_input_norm_f16 = upload_f16(
        runtime,
        &if meta.use_gemma_layer_norm_offset {
            f32_add_unit_offset_to_f16(&l0_in_f32)
        } else {
            f32_plain_to_f16(&l0_in_f32)
        },
    )?;

    // Parallel CPU decode of all 52 layers' FP32 norm tensors.
    let norm_vecs: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = (0..meta.num_layers)
        .into_par_iter()
        .map(|l| -> Result<_> {
            let p = format!("{lm_prefix}layers.{l}");
            let n_in = inspector
                .read_tensor_as_f32(&format!("{p}.input_layernorm.weight"))?
                .0;
            let n_post_attn = inspector
                .read_tensor_as_f32(&format!("{p}.post_attention_layernorm.weight"))?
                .0;
            let n_pre_ffn = inspector
                .read_tensor_as_f32(&format!("{p}.pre_feedforward_layernorm.weight"))?
                .0;
            let n_post_ffn = inspector
                .read_tensor_as_f32(&format!("{p}.post_feedforward_layernorm.weight"))?
                .0;
            Ok((n_in, n_post_attn, n_pre_ffn, n_post_ffn))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut layers = Vec::with_capacity(meta.num_layers);
    let mut swa_idx = 0usize;
    let mut global_idx = 0usize;
    let o_col_start = shard.rank * shard.q_dim_local;
    let o_col_end = o_col_start + shard.q_dim_local;
    let down_col_start = shard.inter_start;
    let down_col_end = down_col_start + shard.inter_local;

    for (l, (n_in, n_post_attn, n_pre_ffn, n_post_ffn)) in norm_vecs.into_iter().enumerate() {
        let p = format!("{lm_prefix}layers.{l}");
        let is_global = meta.is_global_layer(l);
        let pool_idx = if is_global {
            let id = global_idx;
            global_idx += 1;
            id
        } else {
            let id = swa_idx;
            swa_idx += 1;
            id
        };

        let qkv_gate_proj =
            load_muse_fused_qkv_gate(inspector, runtime, aot, stream, &p, shard)?;
        let o_proj = load_muse_col_sharded_nvfp4(
            inspector,
            runtime,
            aot,
            stream,
            &format!("{p}.self_attn.o_proj"),
            o_col_start,
            o_col_end,
        )?;
        let gate_up_proj = load_muse_fused_gate_up(inspector, runtime, aot, stream, &p, shard)?;
        let down_proj = load_muse_col_sharded_nvfp4(
            inspector,
            runtime,
            aot,
            stream,
            &format!("{p}.mlp.down_proj"),
            down_col_start,
            down_col_end,
        )?;

        layers.push(MuseLayerWeights {
            layer_idx: l,
            is_global,
            pool_idx,
            input_layernorm_f32: upload_f32(runtime, &n_in)?,
            post_attention_layernorm_f32: upload_f32(runtime, &n_post_attn)?,
            pre_feedforward_layernorm_f32: upload_f32(runtime, &n_pre_ffn)?,
            post_feedforward_layernorm_f32: upload_f32(runtime, &n_post_ffn)?,
            qkv_gate_proj,
            o_proj,
            gate_up_proj,
            down_proj,
        });
    }

    Ok((
        embed_tokens,
        layer0_input_norm_f16,
        final_norm_f16,
        lm_head_tp,
        layers,
    ))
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

impl MuseGlimmerGpuRunner {
    fn forward_step_single_chunk(
        &mut self,
        plan: &StepPlan,
        aux_tok_offset: usize,
        aux_total_cap: usize,
    ) -> Result<ForwardOutput> {
        let step_start = Instant::now();
        self.runtime.set_device(self.device_id)?;
        self.eager_pins.wait_ready()?;
        self.arena.reset();

        let num_seqs = plan.sequences.len();
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        if total_tokens == 0 {
            return Err(Sm75Error::InvalidConfig(
                "StepPlan chunk has zero total tokens".to_string(),
            ));
        }

        let is_all_single_token = plan.sequences.iter().all(|s| s.token_ids.len() == 1);
        let is_spec_verify = plan
            .sequences
            .iter()
            .any(|s| !s.is_prefill && (!s.draft_tokens.is_empty() || s.token_ids.len() > 1));
        let any_final = plan
            .sequences
            .iter()
            .any(|s| !s.is_prefill || s.is_final_prefill_chunk);
        let lm_head_all_rows = is_spec_verify || is_all_single_token;

        let table_width = plan
            .sequences
            .iter()
            .map(|s| {
                (s.context_len as usize)
                    .div_ceil(MUSE_PAGE_SIZE)
                    .max(s.block_table.len())
            })
            .max()
            .unwrap_or(1)
            .max(1);

        let mut h_tok = Vec::with_capacity(total_tokens);
        let mut h_pos = Vec::with_capacity(total_tokens);
        let mut h_verify_seq_lens = Vec::with_capacity(total_tokens);
        let mut h_swa_tok = Vec::with_capacity(total_tokens);
        let mut h_tok_seq_idx = Vec::with_capacity(total_tokens);
        let mut h_glob_slot = Vec::with_capacity(total_tokens);
        let mut h_cu = Vec::with_capacity(num_seqs + 1);
        let mut h_seq_lens = Vec::with_capacity(num_seqs);
        let mut h_seq_swa = Vec::with_capacity(num_seqs);
        let mut h_bt = vec![-1i32; num_seqs * table_width];
        let mut swa_slots = Vec::with_capacity(num_seqs);
        let mut row_offsets = Vec::with_capacity(num_seqs);
        let mut seq_start_positions = Vec::with_capacity(num_seqs);
        let mut seq_start_positions_u32 = Vec::with_capacity(num_seqs);
        let mut seq_end_positions = Vec::with_capacity(num_seqs);

        h_cu.push(0i32);
        let mut max_q_len = 1usize;
        let mut needs_expanded_swa = false;
        let mut max_live_swa_span = 0usize;
        let window_left_u = self.meta.sliding_window.saturating_sub(1);

        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let swa_slot = self.resolve_seq_swa_slot(s_idx, seq)?;
            let slen = seq.token_ids.len();
            let start_pos = seq.context_len.saturating_sub(slen as u32);
            let start_u = start_pos as usize;
            let end_u = seq.context_len as usize;
            if self.slot_owner[swa_slot] != Some(seq.seq_id) || start_pos == 0 {
                let prev_owner = self.slot_owner[swa_slot];
                self.slot_owner[swa_slot] = Some(seq.seq_id);
                self.seq_seen_tokens[swa_slot].clear();
                if let Some(ref mut drafter) = self.dflash2 {
                    drafter.reset_seq_slot(swa_slot as u32);
                    if let Some(old_id) = prev_owner {
                        if old_id != seq.seq_id && old_id != 0 {
                            drafter.adaptive_controller_mut().remove_seq(old_id);
                        }
                    }
                    if seq.seq_id != 0 {
                        drafter.adaptive_controller_mut().reset_seq(seq.seq_id);
                    }
                }
            }
            if !self.meta.is_swa_ring_write_wrap_safe(start_u, slen) {
                needs_expanded_swa = true;
                let live_span = end_u.saturating_sub(start_u.saturating_sub(window_left_u));
                max_live_swa_span = max_live_swa_span.max(live_span);
            }
            swa_slots.push(swa_slot);
            row_offsets.push(h_tok.len());
            seq_start_positions.push(start_u);
            seq_start_positions_u32.push(start_pos);
            seq_end_positions.push(end_u);
            h_seq_lens.push(seq.context_len as i32);
            h_seq_swa.push(swa_slot as i32);
            max_q_len = max_q_len.max(slen);

            for (j, &tok) in seq.token_ids.iter().enumerate() {
                let pos = (start_pos + j as u32) as i32;
                let g_slot = seq
                    .slot_mapping
                    .get(j)
                    .copied()
                    .unwrap_or_else(|| {
                        let u_pos = pos.max(0) as usize;
                        let blk = u_pos / MUSE_PAGE_SIZE;
                        let off = u_pos % MUSE_PAGE_SIZE;
                        match seq.block_table.get(blk).copied() {
                            Some(phys) if phys >= 0 => {
                                (phys as i64) * (MUSE_PAGE_SIZE as i64) + (off as i64)
                            }
                            _ => pos as i64,
                        }
                    }) as i32;
                h_tok.push(tok as i32);
                h_pos.push(pos);
                h_verify_seq_lens.push(muse_verify_token_seq_len(pos));
                h_swa_tok.push(swa_slot as i32);
                h_tok_seq_idx.push(s_idx as i32);
                h_glob_slot.push(g_slot);
                if seq.is_prefill || j == 0 {
                    self.seq_seen_tokens[swa_slot].insert(tok);
                }
            }
            let row_off = s_idx * table_width;
            for (bi, &bid) in seq.block_table.iter().enumerate().take(table_width) {
                h_bt[row_off + bi] = bid;
            }
            h_cu.push(h_tok.len() as i32);
        }

        let swa_expanded_ring_cap = if needs_expanded_swa {
            max_live_swa_span
                .max(max_q_len)
                .next_power_of_two()
                .max(self.swa_ring_cap)
        } else {
            0usize
        };

        let all_greedy = plan.sequences.iter().all(|s| {
            s.sampling.temperature <= 1e-5 && (s.sampling.repetition_penalty - 1.0).abs() <= 1e-5
        });
        let any_logprobs = plan.sequences.iter().any(|s| s.sampling.logprobs);
        let has_rep_penalty = plan
            .sequences
            .iter()
            .any(|s| (s.sampling.repetition_penalty - 1.0).abs() > 1e-5);
        let compute_lse_host_softcap = (any_logprobs || has_rep_penalty) && any_final;
        let use_topk_extract = !all_greedy || any_logprobs || has_rep_penalty;
        let lm_rows = if lm_head_all_rows {
            total_tokens
        } else {
            num_seqs
        };
        let extract_k = if !use_topk_extract {
            1usize
        } else {
            let mut k = if !all_greedy {
                plan.sequences
                    .iter()
                    .map(|s| {
                        if s.sampling.top_k > 0 {
                            (s.sampling.top_k as usize).clamp(32, MUSE_STOCHASTIC_EXTRACT_K)
                        } else {
                            MUSE_STOCHASTIC_EXTRACT_K
                        }
                    })
                    .max()
                    .unwrap_or(MUSE_STOCHASTIC_EXTRACT_K)
            } else {
                0usize
            };
            if any_logprobs {
                let max_top = plan
                    .sequences
                    .iter()
                    .filter(|s| s.sampling.logprobs)
                    .map(|s| s.sampling.top_logprobs as usize)
                    .max()
                    .unwrap_or(0);
                k = k.max(max_top.max(20));
            }
            k.clamp(1, MUSE_STOCHASTIC_EXTRACT_K)
                .min(self.shard.vocab_local)
        };

        // Contiguous Q extraction index table for T > 1.
        let q_chunk_w = self.graph_io.q_extract_chunk_width;
        let q_chunks_per_tok = self.shard.q_dim_local / q_chunk_w;
        let stride_chunks_per_tok = self.shard.qkv_gate_dim_local / q_chunk_w;
        let q_total_chunks = total_tokens * q_chunks_per_tok;
        let mut h_q_idx = Vec::with_capacity(if total_tokens > 1 { q_total_chunks } else { 1 });
        if total_tokens > 1 {
            for t in 0..total_tokens {
                for c in 0..q_chunks_per_tok {
                    h_q_idx.push((t * stride_chunks_per_tok + c) as i32);
                }
            }
        } else {
            h_q_idx.push(0i32);
        }
        let h_q_cnt = [q_total_chunks as u32];

        let uniform_verify_m = muse_compute_uniform_verify_m(plan);
        let use_split_kv_decode =
            !needs_expanded_swa && total_tokens <= MUSE_MAX_DECODE_GRAPH_TOKENS;
        let need_tok_bt = use_split_kv_decode
            && uniform_verify_m == 0
            && !(is_all_single_token && total_tokens == num_seqs);
        let mut h_tok_bt = if need_tok_bt {
            vec![-1i32; total_tokens * table_width]
        } else {
            Vec::new()
        };
        if need_tok_bt {
            for (s_idx, seq) in plan.sequences.iter().enumerate() {
                let r0 = row_offsets[s_idx];
                let slen = seq.token_ids.len();
                let src = &h_bt[s_idx * table_width..(s_idx + 1) * table_width];
                for j in 0..slen {
                    let dst_off = (r0 + j) * table_width;
                    h_tok_bt[dst_off..dst_off + table_width].copy_from_slice(src);
                }
            }
        }

        let d_tok = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_pos = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_verify_sl = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_swa_tok = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_tok_seq = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_glob_slot = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_cu = self.arena.alloc_typed::<i32>(num_seqs + 1)?;
        let d_seq_lens = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_seq_swa = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_bt = self.arena.alloc_typed::<i32>(num_seqs * table_width)?;
        let d_tok_bt = if need_tok_bt {
            Some(self.arena.alloc_typed::<i32>(total_tokens * table_width)?)
        } else {
            None
        };
        let d_q_idx = self.arena.alloc_typed::<i32>(h_q_idx.len())?;
        let d_q_cnt = self.arena.alloc_typed::<u32>(1)?;

        let is_long_ctx = plan
            .sequences
            .iter()
            .any(|s| s.context_len as usize >= MUSE_LONG_CTX_SPLIT_THRESHOLD);
        let split_bytes = if use_split_kv_decode {
            let max_eff = muse_fa2_verify_decode_splits(total_tokens, self.num_sms, false)
                .max(muse_fa2_verify_decode_splits(
                    total_tokens,
                    self.num_sms,
                    is_long_ctx,
                )) as usize;
            sm75_fa2_d128_decode_scratch_bytes_56sm(total_tokens, self.shard.q_local, max_eff)
                .max(256)
        } else {
            256
        };
        let d_split_scratch = self.arena.alloc(split_bytes)?;

        let d_out_ids = self.arena.alloc_typed::<i32>(lm_rows.max(1))?;
        let d_out_vals = self.arena.alloc_typed::<f32>(lm_rows.max(1))?;
        let d_out_tk_ids = if use_topk_extract && any_final && !compute_lse_host_softcap {
            Some(self.arena.alloc_typed::<i32>(lm_rows * extract_k)?)
        } else {
            None
        };
        let d_out_tk_vals = if use_topk_extract && any_final && !compute_lse_host_softcap {
            Some(self.arena.alloc_typed::<f32>(lm_rows * extract_k)?)
        } else {
            None
        };
        let d_dflash_base = self.ensure_eager_dflash_aux(aux_total_cap.max(total_tokens))?;
        let d_dflash_aux_ptr = if d_dflash_base.is_null() {
            std::ptr::null_mut()
        } else {
            let row_bytes = MUSE_DFLASH2_TARGET_LAYERS.len() * self.meta.hidden_size * 2;
            unsafe { (d_dflash_base as *mut u8).add(aux_tok_offset * row_bytes) as *mut c_void }
        };

        // Pack & upload step metadata via pinned buffer.
        let b_tok = total_tokens * 4;
        let b_pos = total_tokens * 4;
        let b_vsl = total_tokens * 4;
        let b_swa_tok = total_tokens * 4;
        let b_tseq = total_tokens * 4;
        let b_glob = total_tokens * 4;
        let b_cu = (num_seqs + 1) * 4;
        let b_sl = num_seqs * 4;
        let b_ss = num_seqs * 4;
        let b_bt = num_seqs * table_width * 4;
        let b_tok_bt = h_tok_bt.len() * 4;
        let b_qidx = h_q_idx.len() * 4;
        let b_qcnt = 4usize;

        let align8 = |x: usize| (x + 7) & !7;
        let mut off = 0usize;
        let o_tok = off; off = align8(off + b_tok);
        let o_pos = off; off = align8(off + b_pos);
        let o_vsl = off; off = align8(off + b_vsl);
        let o_swa_tok = off; off = align8(off + b_swa_tok);
        let o_tseq = off; off = align8(off + b_tseq);
        let o_glob = off; off = align8(off + b_glob);
        let o_cu = off; off = align8(off + b_cu);
        let o_sl = off; off = align8(off + b_sl);
        let o_ss = off; off = align8(off + b_ss);
        let o_bt = off; off = align8(off + b_bt);
        let o_tok_bt = off; off = align8(off + b_tok_bt);
        let o_qidx = off; off = align8(off + b_qidx);
        let o_qcnt = off; off = align8(off + b_qcnt);

        self.eager_pins.ensure_cap(&self.runtime, off)?;
        {
            let m = self.eager_pins.meta_buf.as_mut_slice();
            m[o_tok..o_tok + b_tok].copy_from_slice(bytemuck::cast_slice(&h_tok));
            m[o_pos..o_pos + b_pos].copy_from_slice(bytemuck::cast_slice(&h_pos));
            m[o_vsl..o_vsl + b_vsl].copy_from_slice(bytemuck::cast_slice(&h_verify_seq_lens));
            m[o_swa_tok..o_swa_tok + b_swa_tok].copy_from_slice(bytemuck::cast_slice(&h_swa_tok));
            m[o_tseq..o_tseq + b_tseq].copy_from_slice(bytemuck::cast_slice(&h_tok_seq_idx));
            m[o_glob..o_glob + b_glob].copy_from_slice(bytemuck::cast_slice(&h_glob_slot));
            m[o_cu..o_cu + b_cu].copy_from_slice(bytemuck::cast_slice(&h_cu));
            m[o_sl..o_sl + b_sl].copy_from_slice(bytemuck::cast_slice(&h_seq_lens));
            m[o_ss..o_ss + b_ss].copy_from_slice(bytemuck::cast_slice(&h_seq_swa));
            m[o_bt..o_bt + b_bt].copy_from_slice(bytemuck::cast_slice(&h_bt));
            if b_tok_bt > 0 {
                m[o_tok_bt..o_tok_bt + b_tok_bt].copy_from_slice(bytemuck::cast_slice(&h_tok_bt));
            }
            m[o_qidx..o_qidx + b_qidx].copy_from_slice(bytemuck::cast_slice(&h_q_idx));
            m[o_qcnt..o_qcnt + b_qcnt].copy_from_slice(bytemuck::cast_slice(&h_q_cnt));
        }
        unsafe {
            let m = self.eager_pins.meta_buf.as_slice();
            self.runtime
                .memcpy_h2d_async(d_tok.as_mut_ptr(), &m[o_tok..o_tok + b_tok], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_pos.as_mut_ptr(), &m[o_pos..o_pos + b_pos], &self.stream)?;
            self.runtime.memcpy_h2d_async(
                d_verify_sl.as_mut_ptr(),
                &m[o_vsl..o_vsl + b_vsl],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                d_swa_tok.as_mut_ptr(),
                &m[o_swa_tok..o_swa_tok + b_swa_tok],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                d_tok_seq.as_mut_ptr(),
                &m[o_tseq..o_tseq + b_tseq],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                d_glob_slot.as_mut_ptr(),
                &m[o_glob..o_glob + b_glob],
                &self.stream,
            )?;
            self.runtime
                .memcpy_h2d_async(d_cu.as_mut_ptr(), &m[o_cu..o_cu + b_cu], &self.stream)?;
            self.runtime.memcpy_h2d_async(
                d_seq_lens.as_mut_ptr(),
                &m[o_sl..o_sl + b_sl],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                d_seq_swa.as_mut_ptr(),
                &m[o_ss..o_ss + b_ss],
                &self.stream,
            )?;
            self.runtime
                .memcpy_h2d_async(d_bt.as_mut_ptr(), &m[o_bt..o_bt + b_bt], &self.stream)?;
            if let Some(ref d_tbt) = d_tok_bt {
                self.runtime.memcpy_h2d_async(
                    d_tbt.as_mut_ptr(),
                    &m[o_tok_bt..o_tok_bt + b_tok_bt],
                    &self.stream,
                )?;
            }
            self.runtime.memcpy_h2d_async(
                d_q_idx.as_mut_ptr(),
                &m[o_qidx..o_qidx + b_qidx],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                d_q_cnt.as_mut_ptr(),
                &m[o_qcnt..o_qcnt + b_qcnt],
                &self.stream,
            )?;
        }
        self.eager_pins.ready_event.record(&self.stream)?;
        self.eager_pins.in_flight = true;

        let d_tok_bt_ptr = if let Some(ref d_tbt) = d_tok_bt {
            d_tbt.as_ptr() as *const i32
        } else if is_all_single_token && total_tokens == num_seqs {
            d_bt.as_ptr() as *const i32
        } else {
            std::ptr::null()
        };

        let view = MuseStepView {
            total_tokens,
            num_seqs,
            max_q_len,
            uniform_verify_m,
            table_width,
            is_all_single_token,
            is_long_ctx,
            in_cuda_graph: false,
            compute_lm_head: any_final && !compute_lse_host_softcap,
            lm_head_all_rows,
            use_topk_extract,
            compute_lse_host_softcap,
            extract_k,
            d_token_ids: d_tok.as_ptr() as *const i32,
            d_positions: d_pos.as_ptr() as *const i32,
            d_verify_seq_lens: d_verify_sl.as_ptr() as *const i32,
            d_swa_tok_slots: d_swa_tok.as_ptr() as *const i32,
            d_global_slots_i32: d_glob_slot.as_ptr() as *const i32,
            d_cu_seqlens: d_cu.as_ptr() as *const i32,
            d_seq_lens: d_seq_lens.as_ptr() as *const i32,
            d_seq_swa_slots: d_seq_swa.as_ptr() as *const i32,
            d_block_table: d_bt.as_ptr() as *const i32,
            d_tok_block_table: d_tok_bt_ptr,
            d_tok_seq_idx: d_tok_seq.as_ptr() as *const i32,
            swa_expanded_ring_cap,
            d_q_extract_indices: d_q_idx.as_ptr() as *const i32,
            d_q_extract_count: d_q_cnt.as_ptr() as *const u32,
            d_fa2_split_scratch: d_split_scratch.as_mut_ptr(),
            d_dflash_aux: d_dflash_aux_ptr,
            d_out_ids: d_out_ids.as_mut_ptr() as *mut i32,
            d_out_vals: d_out_vals.as_mut_ptr() as *mut f32,
            d_out_topk_ids: d_out_tk_ids
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut i32)
                .unwrap_or(std::ptr::null_mut()),
            d_out_topk_vals: d_out_tk_vals
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut f32)
                .unwrap_or(std::ptr::null_mut()),
        };
        let eager_meta = MuseEagerMeta {
            plan,
            h_cu_seqlens: &h_cu,
            row_offsets: &row_offsets,
            swa_slots: &swa_slots,
            seq_start_positions: &seq_start_positions,
            seq_end_positions: &seq_end_positions,
        };

        let d_normed_ptr = {
            let cublas_arc = Arc::clone(&self.cublas);
            let cublas = cublas_arc
                .lock()
                .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
            unsafe { self.run_transformer_gpu(&cublas, &view, Some(&eager_meta))? }
        };

        self.last_dflash_aux_tokens = if self.dflash2_capture_enabled {
            aux_tok_offset + total_tokens
        } else {
            0
        };

        if !any_final {
            self.stream.synchronize()?;
            if self.dflash2.is_some() && !d_dflash_aux_ptr.is_null() {
                self.arena.reset();
                let hidden_size = self.meta.hidden_size;
                let embed_tokens_tp_ptr = match &self.embed_tokens {
                    MuseEmbedTable::Nvfp4 { w_packed, .. } => w_packed.as_ptr(),
                    MuseEmbedTable::Fp16(table) => unsafe {
                        (table.as_ptr() as *const u8)
                            .add(self.shard.vocab_offset * hidden_size * 2)
                            as *const c_void
                    },
                };
                let lm_head_tp_ptr = match &self.lm_head_tp {
                    MuseLinearWeight::Nvfp4 { repacked, .. } => repacked.as_ptr(),
                    MuseLinearWeight::Fp16 { weight, .. } => weight.as_ptr(),
                };
                let cublas_arc = Arc::clone(&self.cublas);
                let cublas = cublas_arc.lock().map_err(|_| {
                    Sm75Error::Internal(
                        "CublasHandle mutex poisoned during DFlash-2 prefill context".to_string(),
                    )
                })?;
                if let Some(ref mut drafter) = self.dflash2 {
                    let mut refs = SpecRuntimeRefs {
                        config: &self.config,
                        rank: self.rank as u32,
                        world_size: self.tp as u32,
                        device_id: self.device_id,
                        runtime: &self.runtime,
                        aot: &self.aot,
                        cublas: &cublas,
                        stream: &self.stream,
                        p2p_buffers: self.p2p_buffers.as_ref(),
                        nccl_comm: self.nccl_comm.as_ref(),
                        tp_sync: &self.tp_sync,
                        embed_tokens_tp: embed_tokens_tp_ptr,
                        vocab_start: self.shard.vocab_offset as u32,
                        vocab_end: self.shard.vocab_end as u32,
                        lm_head_tp: lm_head_tp_ptr,
                        lm_head_int8: None,
                        vocab_size: self.meta.vocab_size as u32,
                        arena: &mut self.arena,
                    };
                    let p_slots: Vec<u32> = swa_slots.iter().map(|&s| s as u32).collect();
                    let p_counts: Vec<u32> = plan
                        .sequences
                        .iter()
                        .map(|s| s.token_ids.len() as u32)
                        .collect();
                    drafter.on_prefill_context(
                        &mut refs,
                        &p_slots,
                        &seq_start_positions_u32,
                        &p_counts,
                        d_dflash_aux_ptr as *const c_void,
                    )?;
                }
            }
            return Ok(ForwardOutput {
                next_token_ids: Vec::new(),
                target_probs: Vec::new(),
                aux_hidden_layer_ids: if self.dflash2_capture_enabled {
                    MUSE_DFLASH2_TARGET_LAYERS.to_vec()
                } else {
                    Vec::new()
                },
                emitted_tokens: vec![Vec::new(); num_seqs],
                accepted_drafts: vec![0; num_seqs],
                committed_slot_idx: vec![0; num_seqs],
                next_drafts: vec![Vec::new(); num_seqs],
                emitted_logprobs: vec![Vec::new(); num_seqs],
            });
        }

        if compute_lse_host_softcap {
            // P0-1: Gather last-token rows if needed, then execute `lm_head` + `softcap_logits_fp32`
            // in bounded `<= 64`-row chunks so Arena can NEVER OOM even on TP1 full-vocab LSE!
            let h = self.meta.hidden_size;
            let lm_gather_mark = self.arena.checkpoint();
            let lm_in_ptr = if lm_head_all_rows {
                d_normed_ptr
            } else {
                let d_last = self.arena.alloc(num_seqs * h * 2)?;
                for s in 0..num_seqs {
                    let last_row = (h_cu[s + 1] - 1).max(0) as usize;
                    unsafe {
                        self.runtime.memcpy_d2d_async(
                            (d_last.as_mut_ptr() as *mut u8).add(s * h * 2) as *mut c_void,
                            (d_normed_ptr as *const u8).add(last_row * h * 2) as *const c_void,
                            h * 2,
                            &self.stream,
                        )?;
                    }
                }
                d_last.as_ptr()
            };
            let (h_tk_ids, h_tk_vals, h_lse_max, h_lse_sum) = self
                .run_exact_softcap_host_reduction_chunked(
                    plan,
                    lm_in_ptr,
                    lm_rows,
                    lm_head_all_rows,
                    extract_k,
                    &row_offsets,
                    &swa_slots,
                )?;
            self.arena.restore(lm_gather_mark);
            return self.finalize_outputs(
                plan,
                &swa_slots,
                &row_offsets,
                &seq_start_positions_u32,
                lm_rows,
                lm_head_all_rows,
                true,
                extract_k,
                &[],
                &[],
                &h_tk_ids,
                &h_tk_vals,
                &h_lse_max,
                &h_lse_sum,
                d_dflash_aux_ptr as *const c_void,
                step_start.elapsed().as_secs_f64() * 1000.0,
            );
        }

        let mut h_ids = vec![0i32; lm_rows];
        let mut h_vals = vec![0.0f32; lm_rows];
        let mut h_tk_ids = Vec::new();
        let mut h_tk_vals = Vec::new();
        unsafe {
            if use_topk_extract {
                h_tk_ids.resize(lm_rows * extract_k, 0);
                h_tk_vals.resize(lm_rows * extract_k, f32::NEG_INFINITY);
                if let (Some(ref ids_b), Some(ref vals_b)) = (&d_out_tk_ids, &d_out_tk_vals) {
                    self.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut h_tk_ids),
                        ids_b.as_ptr(),
                        &self.stream,
                    )?;
                    self.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut h_tk_vals),
                        vals_b.as_ptr(),
                        &self.stream,
                    )?;
                }
            } else {
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_ids),
                    d_out_ids.as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_vals),
                    d_out_vals.as_ptr(),
                    &self.stream,
                )?;
            }
        }
        self.stream.synchronize()?;

        self.finalize_outputs(
            plan,
            &swa_slots,
            &row_offsets,
            &seq_start_positions_u32,
            lm_rows,
            lm_head_all_rows,
            use_topk_extract,
            extract_k,
            &h_ids,
            &h_vals,
            &h_tk_ids,
            &h_tk_vals,
            &[],
            &[],
            d_dflash_aux_ptr as *const c_void,
            step_start.elapsed().as_secs_f64() * 1000.0,
        )
    }
}

impl ModelForward for MuseGlimmerGpuRunner {
    fn geometry(&self) -> &ModelGeometry {
        &self.geom
    }

    fn execution_stream_raw(&self) -> Option<*mut c_void> {
        Some(self.stream.raw())
    }

    fn supports_decode_cuda_graph(&self) -> bool {
        self.config.enable_cuda_graph
    }

    fn warmup_for_cuda_graph(&mut self) -> Result<()> {
        self.runtime.set_device(self.device_id)?;
        let cublas_arc = Arc::clone(&self.cublas);
        let cublas = cublas_arc
            .lock()
            .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
        cublas.set_stream(&self.stream)?;
        self.stream.synchronize()?;
        Ok(())
    }

    fn decode_graph_bucket_key(&self, plan: &StepPlan) -> Option<usize> {
        if !self.config.enable_cuda_graph || !plan.is_pure_decode || plan.sequences.is_empty() {
            return None;
        }
        if plan.vision.is_some()
            || plan.sequences.iter().any(|s| {
                s.sampling.logprobs || (s.sampling.repetition_penalty - 1.0).abs() > 1e-5
            })
        {
            return None;
        }
        if self
            .grammar_mask_hook
            .as_ref()
            .is_some_and(GrammarMaskHook::has_any_mask)
        {
            return None;
        }
        let num_seqs = plan.sequences.len();
        if num_seqs > self.graph_io.max_seqs || num_seqs > self.max_swa_slots {
            return None;
        }
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        if total_tokens == 0 || total_tokens > self.graph_io.max_tokens {
            return None;
        }
        let is_single_tok = plan.sequences.iter().all(|s| s.token_ids.len() == 1);
        if is_single_tok && !MUSE_DECODE_GRAPH_BUCKETS.contains(&num_seqs) {
            return None;
        }
        if self.tp > 1 && !self.can_use_fused_p2p_postnorm(total_tokens) {
            // For TP>1 DFlash-2 verify with total_tokens > 16, still require P2P readiness (zero NCCL inside graph).
            if !self.p2p_v0210_ready(total_tokens * self.meta.hidden_size)
                || !self.aot.has_p2p_ar_postnorm_res_prenorm()
            {
                return None;
            }
        }
        let mut is_spec = false;
        let mut max_q_len = 1usize;
        for seq in &plan.sequences {
            let slen = seq.token_ids.len();
            max_q_len = max_q_len.max(slen);
            if slen > 1 || !seq.draft_tokens.is_empty() {
                is_spec = true;
            }
            let start_pos = seq.context_len.saturating_sub(slen as u32) as usize;
            if !self.meta.is_swa_ring_write_wrap_safe(start_pos, slen) {
                return None;
            }
            let needed_blocks = (seq.context_len as usize).div_ceil(MUSE_PAGE_SIZE);
            if needed_blocks > self.graph_io.max_blocks_per_seq {
                return None;
            }
        }
        let use_topk = !plan.sequences.iter().all(|s| s.sampling.temperature <= 1e-5);
        let extract_k = if use_topk {
            plan.sequences
                .iter()
                .map(|s| {
                    if s.sampling.top_k > 0 {
                        (s.sampling.top_k as usize).clamp(32, MUSE_STOCHASTIC_EXTRACT_K)
                    } else {
                        MUSE_STOCHASTIC_EXTRACT_K
                    }
                })
                .max()
                .unwrap_or(MUSE_STOCHASTIC_EXTRACT_K)
                .min(self.graph_io.max_extract_k)
        } else {
            1usize
        };
        let is_long_ctx = plan
            .sequences
            .iter()
            .any(|s| s.context_len as usize >= MUSE_LONG_CTX_SPLIT_THRESHOLD);
        Some(muse_encode_graph_bucket_key(
            total_tokens,
            num_seqs,
            max_q_len,
            extract_k,
            is_spec,
            use_topk,
            is_long_ctx,
        ))
    }

    fn prepare_decode_graph_inputs(&mut self, plan: &StepPlan) -> Result<()> {
        self.graph_io.prepared_step_start = Instant::now();
        self.runtime.set_device(self.device_id)?;
        let num_seqs = plan.sequences.len();
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        let max_bt = self.graph_io.max_blocks_per_seq;
        let is_all_single_token = plan.sequences.iter().all(|s| s.token_ids.len() == 1);
        let uniform_verify_m = muse_compute_uniform_verify_m(plan);
        let use_topk = !plan.sequences.iter().all(|s| s.sampling.temperature <= 1e-5);
        let extract_k = if use_topk {
            plan.sequences
                .iter()
                .map(|s| {
                    if s.sampling.top_k > 0 {
                        (s.sampling.top_k as usize).clamp(32, MUSE_STOCHASTIC_EXTRACT_K)
                    } else {
                        MUSE_STOCHASTIC_EXTRACT_K
                    }
                })
                .max()
                .unwrap_or(MUSE_STOCHASTIC_EXTRACT_K)
                .min(self.graph_io.max_extract_k)
        } else {
            1usize
        };

        let mut h_tok = Vec::with_capacity(total_tokens);
        let mut h_pos = Vec::with_capacity(total_tokens);
        let mut h_verify_seq_lens = Vec::with_capacity(total_tokens);
        let mut h_swa_tok = Vec::with_capacity(total_tokens);
        let mut h_glob_slot = Vec::with_capacity(total_tokens);
        let mut h_cu = Vec::with_capacity(num_seqs + 1);
        let mut h_seq_lens = Vec::with_capacity(num_seqs);
        let mut h_seq_swa = Vec::with_capacity(num_seqs);
        let mut h_bt_compact: Vec<i32> = Vec::new();
        let mut seq_bt_offsets = Vec::with_capacity(num_seqs);
        let mut seq_bt_active = Vec::with_capacity(num_seqs);
        let mut swa_slots = Vec::with_capacity(num_seqs);
        let mut row_offsets = Vec::with_capacity(num_seqs);
        let mut start_positions = Vec::with_capacity(num_seqs);
        let mut seq_lens_vec = Vec::with_capacity(num_seqs);
        let is_long_ctx = plan
            .sequences
            .iter()
            .any(|s| s.context_len as usize >= MUSE_LONG_CTX_SPLIT_THRESHOLD);

        h_cu.push(0i32);
        let mut max_q_len = 1usize;
        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let swa_slot = self.resolve_seq_swa_slot(s_idx, seq)?;
            let slen = seq.token_ids.len();
            let start_pos = seq.context_len.saturating_sub(slen as u32);
            if self.slot_owner[swa_slot] != Some(seq.seq_id) || start_pos == 0 {
                let prev_owner = self.slot_owner[swa_slot];
                self.slot_owner[swa_slot] = Some(seq.seq_id);
                self.seq_seen_tokens[swa_slot].clear();
                if let Some(ref mut drafter) = self.dflash2 {
                    drafter.reset_seq_slot(swa_slot as u32);
                    if let Some(old_id) = prev_owner {
                        if old_id != seq.seq_id && old_id != 0 {
                            drafter.adaptive_controller_mut().remove_seq(old_id);
                        }
                    }
                    if seq.seq_id != 0 {
                        drafter.adaptive_controller_mut().reset_seq(seq.seq_id);
                    }
                }
            }
            swa_slots.push(swa_slot);
            row_offsets.push(h_tok.len());
            start_positions.push(start_pos);
            seq_lens_vec.push(slen);
            h_seq_lens.push(seq.context_len as i32);
            h_seq_swa.push(swa_slot as i32);
            max_q_len = max_q_len.max(slen);

            for (j, &tok) in seq.token_ids.iter().enumerate() {
                let pos = (start_pos + j as u32) as i32;
                let g_slot = seq
                    .slot_mapping
                    .get(j)
                    .copied()
                    .unwrap_or_else(|| {
                        let u_pos = pos.max(0) as usize;
                        let blk = u_pos / MUSE_PAGE_SIZE;
                        let off = u_pos % MUSE_PAGE_SIZE;
                        match seq.block_table.get(blk).copied() {
                            Some(phys) if phys >= 0 => {
                                (phys as i64) * (MUSE_PAGE_SIZE as i64) + (off as i64)
                            }
                            _ => pos as i64,
                        }
                    }) as i32;
                h_tok.push(tok as i32);
                h_pos.push(pos);
                h_verify_seq_lens.push(muse_verify_token_seq_len(pos));
                h_swa_tok.push(swa_slot as i32);
                h_glob_slot.push(g_slot);
                if j == 0 {
                    self.seq_seen_tokens[swa_slot].insert(tok);
                }
            }
            // Upload ONLY `active_blocks` entries per sequence (~2 KiB at 8K ctx instead of 16 MiB!).
            let active = (seq.context_len as usize)
                .div_ceil(MUSE_PAGE_SIZE)
                .max(seq.block_table.len())
                .min(max_bt)
                .max(1);
            seq_bt_offsets.push(h_bt_compact.len());
            seq_bt_active.push(active);
            for bi in 0..active {
                h_bt_compact.push(seq.block_table.get(bi).copied().unwrap_or(-1));
            }
            h_cu.push(h_tok.len() as i32);
        }

        let q_chunks_cnt =
            (total_tokens * (self.shard.q_dim_local / self.graph_io.q_extract_chunk_width)) as u32;
        let b_tok = total_tokens * 4;
        let b_pos = total_tokens * 4;
        let b_vsl = total_tokens * 4;
        let b_swa_tok = total_tokens * 4;
        let b_glob = total_tokens * 4;
        let b_cu = (num_seqs + 1) * 4;
        let b_sl = num_seqs * 4;
        let b_ss = num_seqs * 4;
        let b_bt = h_bt_compact.len() * 4;
        let b_qcnt = 4usize;

        let align8 = |x: usize| (x + 7) & !7;
        let mut off = 0usize;
        let o_tok = off; off = align8(off + b_tok);
        let o_pos = off; off = align8(off + b_pos);
        let o_vsl = off; off = align8(off + b_vsl);
        let o_swa_tok = off; off = align8(off + b_swa_tok);
        let o_glob = off; off = align8(off + b_glob);
        let o_cu = off; off = align8(off + b_cu);
        let o_sl = off; off = align8(off + b_sl);
        let o_ss = off; off = align8(off + b_ss);
        let o_bt = off; off = align8(off + b_bt);
        let o_qcnt = off;

        {
            let m = self.graph_io.h_meta.as_mut_slice();
            m[o_tok..o_tok + b_tok].copy_from_slice(bytemuck::cast_slice(&h_tok));
            m[o_pos..o_pos + b_pos].copy_from_slice(bytemuck::cast_slice(&h_pos));
            m[o_vsl..o_vsl + b_vsl].copy_from_slice(bytemuck::cast_slice(&h_verify_seq_lens));
            m[o_swa_tok..o_swa_tok + b_swa_tok].copy_from_slice(bytemuck::cast_slice(&h_swa_tok));
            m[o_glob..o_glob + b_glob].copy_from_slice(bytemuck::cast_slice(&h_glob_slot));
            m[o_cu..o_cu + b_cu].copy_from_slice(bytemuck::cast_slice(&h_cu));
            m[o_sl..o_sl + b_sl].copy_from_slice(bytemuck::cast_slice(&h_seq_lens));
            m[o_ss..o_ss + b_ss].copy_from_slice(bytemuck::cast_slice(&h_seq_swa));
            m[o_bt..o_bt + b_bt].copy_from_slice(bytemuck::cast_slice(&h_bt_compact));
            m[o_qcnt..o_qcnt + b_qcnt].copy_from_slice(&q_chunks_cnt.to_le_bytes());
        }
        unsafe {
            let m = self.graph_io.h_meta.as_slice();
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_token_ids.raw_mut_ptr(),
                &m[o_tok..o_tok + b_tok],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_positions.raw_mut_ptr(),
                &m[o_pos..o_pos + b_pos],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_verify_seq_lens.raw_mut_ptr(),
                &m[o_vsl..o_vsl + b_vsl],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_swa_tok_slots.raw_mut_ptr(),
                &m[o_swa_tok..o_swa_tok + b_swa_tok],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_global_slots_i32.raw_mut_ptr(),
                &m[o_glob..o_glob + b_glob],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_cu_seqlens.raw_mut_ptr(),
                &m[o_cu..o_cu + b_cu],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_seq_lens.raw_mut_ptr(),
                &m[o_sl..o_sl + b_sl],
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_seq_swa_slots.raw_mut_ptr(),
                &m[o_ss..o_ss + b_ss],
                &self.stream,
            )?;
            // 1 compact H2D per sequence -> `d_block_table[s_idx]`, then on-device GDDR6 D2D fanout
            // to `d_tok_block_table[r0..r0+slen]` for DFlash-2 Verify (zero redundant PCIe traffic!).
            let d_bt_base = self.graph_io.d_block_table.raw_mut_ptr() as *mut u8;
            let d_tok_bt_base = self.graph_io.d_tok_block_table.raw_mut_ptr() as *mut u8;
            let row_stride_bytes = max_bt * 4;
            for (s_idx, seq) in plan.sequences.iter().enumerate() {
                let active_bytes = seq_bt_active[s_idx] * 4;
                let src_off = o_bt + seq_bt_offsets[s_idx] * 4;
                let seq_bt_dst = d_bt_base.add(s_idx * row_stride_bytes) as *mut c_void;
                self.runtime.memcpy_h2d_async(
                    seq_bt_dst,
                    &m[src_off..src_off + active_bytes],
                    &self.stream,
                )?;
                if !is_all_single_token && uniform_verify_m == 0 {
                    let r0 = row_offsets[s_idx];
                    for j in 0..seq.token_ids.len() {
                        let tok_dst = d_tok_bt_base.add((r0 + j) * row_stride_bytes) as *mut c_void;
                        self.runtime.memcpy_d2d_async(
                            tok_dst,
                            seq_bt_dst as *const c_void,
                            active_bytes,
                            &self.stream,
                        )?;
                    }
                }
            }
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_q_extract_count.raw_mut_ptr(),
                &m[o_qcnt..o_qcnt + b_qcnt],
                &self.stream,
            )?;
        }

        self.graph_io.prepared_total_tokens = total_tokens;
        self.graph_io.prepared_num_seqs = num_seqs;
        self.graph_io.prepared_max_q_len = max_q_len;
        self.graph_io.prepared_uniform_verify_m = uniform_verify_m;
        self.graph_io.prepared_is_all_single_token = is_all_single_token;
        self.graph_io.prepared_is_long_ctx = is_long_ctx;
        self.graph_io.prepared_use_topk = use_topk;
        self.graph_io.prepared_extract_k = extract_k;
        self.graph_io.prepared_swa_slots = swa_slots;
        self.graph_io.prepared_row_offsets = row_offsets;
        self.graph_io.prepared_start_positions = start_positions;
        self.graph_io.prepared_seq_lens = seq_lens_vec;
        Ok(())
    }

    fn run_decode_graph_body(&mut self, _plan: &StepPlan) -> Result<()> {
        self.arena.reset();
        let view = MuseStepView {
            total_tokens: self.graph_io.prepared_total_tokens,
            num_seqs: self.graph_io.prepared_num_seqs,
            max_q_len: self.graph_io.prepared_max_q_len,
            uniform_verify_m: self.graph_io.prepared_uniform_verify_m,
            table_width: self.graph_io.max_blocks_per_seq,
            is_all_single_token: self.graph_io.prepared_is_all_single_token,
            is_long_ctx: self.graph_io.prepared_is_long_ctx,
            in_cuda_graph: true,
            compute_lm_head: true,
            lm_head_all_rows: true,
            use_topk_extract: self.graph_io.prepared_use_topk,
            compute_lse_host_softcap: false,
            extract_k: self.graph_io.prepared_extract_k,
            d_token_ids: self.graph_io.d_token_ids.as_ptr() as *const i32,
            d_positions: self.graph_io.d_positions.as_ptr() as *const i32,
            d_verify_seq_lens: self.graph_io.d_verify_seq_lens.as_ptr() as *const i32,
            d_swa_tok_slots: self.graph_io.d_swa_tok_slots.as_ptr() as *const i32,
            d_global_slots_i32: self.graph_io.d_global_slots_i32.as_ptr() as *const i32,
            d_cu_seqlens: self.graph_io.d_cu_seqlens.as_ptr() as *const i32,
            d_seq_lens: self.graph_io.d_seq_lens.as_ptr() as *const i32,
            d_seq_swa_slots: self.graph_io.d_seq_swa_slots.as_ptr() as *const i32,
            d_block_table: self.graph_io.d_block_table.as_ptr() as *const i32,
            d_tok_block_table: if self.graph_io.prepared_is_all_single_token
                && self.graph_io.prepared_total_tokens == self.graph_io.prepared_num_seqs
            {
                self.graph_io.d_block_table.as_ptr() as *const i32
            } else {
                self.graph_io.d_tok_block_table.as_ptr() as *const i32
            },
            d_tok_seq_idx: std::ptr::null(),
            swa_expanded_ring_cap: 0,
            d_q_extract_indices: self.graph_io.d_q_extract_indices.as_ptr() as *const i32,
            d_q_extract_count: self.graph_io.d_q_extract_count.as_ptr() as *const u32,
            d_fa2_split_scratch: self.graph_io.d_fa2_split_scratch.raw_mut_ptr(),
            d_dflash_aux: if self.dflash2_capture_enabled {
                self.graph_io.d_dflash_aux.raw_mut_ptr()
            } else {
                std::ptr::null_mut()
            },
            d_out_ids: self.graph_io.d_out_ids.raw_mut_ptr() as *mut i32,
            d_out_vals: self.graph_io.d_out_vals.raw_mut_ptr() as *mut f32,
            d_out_topk_ids: self.graph_io.d_out_topk_ids.raw_mut_ptr() as *mut i32,
            d_out_topk_vals: self.graph_io.d_out_topk_vals.raw_mut_ptr() as *mut f32,
        };
        let cublas_arc = Arc::clone(&self.cublas);
        let cublas = cublas_arc
            .lock()
            .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
        let _ = unsafe { self.run_transformer_gpu(&cublas, &view, None)? };
        Ok(())
    }

    fn finish_decode_graph_outputs(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        let lm_rows = self.graph_io.prepared_total_tokens;
        let use_topk = self.graph_io.prepared_use_topk;
        let extract_k = self.graph_io.prepared_extract_k;
        self.last_dflash_aux_tokens = if self.dflash2_capture_enabled {
            lm_rows
        } else {
            0
        };

        let swa_slots = self.graph_io.prepared_swa_slots.clone();
        let row_offsets = self.graph_io.prepared_row_offsets.clone();
        let start_positions = self.graph_io.prepared_start_positions.clone();
        let seq_lens = self.graph_io.prepared_seq_lens.clone();
        let d_dflash_aux = if self.dflash2_capture_enabled {
            self.graph_io.d_dflash_aux.as_ptr()
        } else {
            std::ptr::null()
        };

        let mut h_ids = vec![0i32; lm_rows];
        let mut h_vals = vec![0.0f32; lm_rows];
        let mut h_tk_ids = Vec::new();
        let mut h_tk_vals = Vec::new();

        unsafe {
            if use_topk {
                let n = lm_rows * extract_k;
                self.runtime.memcpy_d2h_async(
                    &mut self.graph_io.h_out_topk_ids.as_mut_slice()[..n * 4],
                    self.graph_io.d_out_topk_ids.as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    &mut self.graph_io.h_out_topk_vals.as_mut_slice()[..n * 4],
                    self.graph_io.d_out_topk_vals.as_ptr(),
                    &self.stream,
                )?;
            } else {
                self.runtime.memcpy_d2h_async(
                    &mut self.graph_io.h_out_ids.as_mut_slice()[..lm_rows * 4],
                    self.graph_io.d_out_ids.as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    &mut self.graph_io.h_out_vals.as_mut_slice()[..lm_rows * 4],
                    self.graph_io.d_out_vals.as_ptr(),
                    &self.stream,
                )?;
            }
        }

        // B=1..4 zero-bubble async `ctx_kv_graph` overlap: record D2H completion event first,
        // kick off DFlash-2 context-KV graph on GPU immediately, then wait ONLY on the D2H event
        // so GPU projects context KV in parallel with CPU TP argmax/verify!
        let kicked_async_ctx = if self.dflash2.is_some()
            && self.dflash2_capture_enabled
            && plan.is_pure_decode
            && !d_dflash_aux.is_null()
            && self.runtime.backend() == CudaBackend::RealCuda
        {
            self.eager_pins.ready_event.record(&self.stream)?;
            let hidden_size = self.meta.hidden_size;
            let embed_tokens_tp_ptr = match &self.embed_tokens {
                MuseEmbedTable::Nvfp4 { w_packed, .. } => w_packed.as_ptr(),
                MuseEmbedTable::Fp16(table) => unsafe {
                    (table.as_ptr() as *const u8)
                        .add(self.shard.vocab_offset * hidden_size * 2)
                        as *const c_void
                },
            };
            let lm_head_tp_ptr = match &self.lm_head_tp {
                MuseLinearWeight::Nvfp4 { repacked, .. } => repacked.as_ptr(),
                MuseLinearWeight::Fp16 { weight, .. } => weight.as_ptr(),
            };
            let cublas_arc = Arc::clone(&self.cublas);
            let cublas = cublas_arc
                .lock()
                .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
            let d_slots: Vec<u32> = swa_slots.iter().map(|&s| s as u32).collect();
            if let Some(ref mut drafter) = self.dflash2 {
                let refs = SpecRuntimeRefs {
                    config: &self.config,
                    rank: self.rank as u32,
                    world_size: self.tp as u32,
                    device_id: self.device_id,
                    runtime: &self.runtime,
                    aot: &self.aot,
                    cublas: &cublas,
                    stream: &self.stream,
                    p2p_buffers: self.p2p_buffers.as_ref(),
                    nccl_comm: self.nccl_comm.as_ref(),
                    tp_sync: &self.tp_sync,
                    embed_tokens_tp: embed_tokens_tp_ptr,
                    vocab_start: self.shard.vocab_offset as u32,
                    vocab_end: self.shard.vocab_end as u32,
                    lm_head_tp: lm_head_tp_ptr,
                    lm_head_int8: None,
                    vocab_size: self.meta.vocab_size as u32,
                    arena: &mut self.arena,
                };
                drafter
                    .launch_ctx_kv_async(
                        &refs,
                        &d_slots,
                        &start_positions,
                        &row_offsets,
                        &seq_lens,
                        d_dflash_aux,
                    )
                    .unwrap_or(false)
            } else {
                false
            }
        } else {
            false
        };

        if kicked_async_ctx {
            self.eager_pins.ready_event.synchronize()?;
        } else {
            self.stream.synchronize()?;
        }

        if use_topk {
            let n = lm_rows * extract_k;
            h_tk_ids = bytemuck::cast_slice::<u8, i32>(
                &self.graph_io.h_out_topk_ids.as_slice()[..n * 4],
            )
            .to_vec();
            h_tk_vals = bytemuck::cast_slice::<u8, f32>(
                &self.graph_io.h_out_topk_vals.as_slice()[..n * 4],
            )
            .to_vec();
        } else {
            h_ids.copy_from_slice(bytemuck::cast_slice::<u8, i32>(
                &self.graph_io.h_out_ids.as_slice()[..lm_rows * 4],
            ));
            h_vals.copy_from_slice(bytemuck::cast_slice::<u8, f32>(
                &self.graph_io.h_out_vals.as_slice()[..lm_rows * 4],
            ));
        }

        let step_elapsed_ms = self.graph_io.prepared_step_start.elapsed().as_secs_f64() * 1000.0;
        self.finalize_outputs(
            plan,
            &swa_slots,
            &row_offsets,
            &start_positions,
            lm_rows,
            true,
            use_topk,
            extract_k,
            &h_ids,
            &h_vals,
            &h_tk_ids,
            &h_tk_vals,
            &[],
            &[],
            d_dflash_aux,
            step_elapsed_ms,
        )
    }

    fn forward_step(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        if plan.sequences.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "MuseGlimmerGpuRunner::forward_step called with zero sequences".to_string(),
            ));
        }
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        if total_tokens == 0 {
            return Err(Sm75Error::InvalidConfig(
                "StepPlan has zero total tokens".to_string(),
            ));
        }

        // P0-2 & P0-1: Enforce `max_q_len <= sliding_window (2048)` AND `total_tokens <= max_prefill_chunk_tokens`
        // so SWA ring slots are never overwritten unread and Prefill StaticArena never OOMs.
        let max_q_per_seq = self
            .meta
            .sliding_window
            .min(self.swa_ring_cap)
            .min(self.max_prefill_chunk_tokens)
            .max(1);
        let max_chunk_total = self.max_prefill_chunk_tokens.max(1);
        let max_seq_len = plan
            .sequences
            .iter()
            .map(|s| s.token_ids.len())
            .max()
            .unwrap_or(0);

        if max_seq_len <= max_q_per_seq && total_tokens <= max_chunk_total {
            return self.forward_step_single_chunk(plan, 0, total_tokens);
        }

        let num_seqs = plan.sequences.len();
        let chunks = build_muse_prefill_subchunks(plan, max_q_per_seq, max_chunk_total);
        let mut out_next_tokens = vec![None::<u32>; num_seqs];
        let mut out_emitted = vec![Vec::<u32>::new(); num_seqs];
        let mut out_accepted = vec![0u8; num_seqs];
        let mut out_committed = vec![0u8; num_seqs];
        let mut out_next_drafts = vec![Vec::<u32>::new(); num_seqs];
        let mut out_logprobs = vec![Vec::<TokenLogprobEntry>::new(); num_seqs];
        let mut aux_ids = Vec::new();
        let mut aux_offset = 0usize;

        for (sub_plan, orig_seq_indices) in chunks {
            let sub_tokens: usize = sub_plan.sequences.iter().map(|s| s.token_ids.len()).sum();
            let (chunk_aux_off, chunk_aux_cap) = if self.dflash2.is_some() {
                // Each sub-chunk immediately consumes its residuals into DFlash-2's SWA KV rings,
                // reusing the fixed chunk-sized `eager_dflash_aux` buffer with O(chunk) VRAM!
                (0usize, sub_tokens)
            } else {
                (aux_offset, total_tokens)
            };
            let sub_out =
                self.forward_step_single_chunk(&sub_plan, chunk_aux_off, chunk_aux_cap)?;
            aux_offset = aux_offset.saturating_add(sub_tokens);
            if !sub_out.aux_hidden_layer_ids.is_empty() {
                aux_ids = sub_out.aux_hidden_layer_ids;
            }
            let mut next_tok_cursor = 0usize;
            for (local_i, &orig_i) in orig_seq_indices.iter().enumerate() {
                let sub_seq = &sub_plan.sequences[local_i];
                let seq_emitted = sub_out
                    .emitted_tokens
                    .get(local_i)
                    .cloned()
                    .unwrap_or_default();
                let seq_final = !sub_seq.is_prefill || sub_seq.is_final_prefill_chunk;
                if seq_final {
                    if let Some(&tok) = sub_out.next_token_ids.get(next_tok_cursor) {
                        out_next_tokens[orig_i] = Some(tok);
                        next_tok_cursor += 1;
                    }
                    out_emitted[orig_i] = seq_emitted;
                    out_accepted[orig_i] = sub_out.accepted_drafts.get(local_i).copied().unwrap_or(0);
                    out_committed[orig_i] =
                        sub_out.committed_slot_idx.get(local_i).copied().unwrap_or(0);
                    out_next_drafts[orig_i] = sub_out
                        .next_drafts
                        .get(local_i)
                        .cloned()
                        .unwrap_or_default();
                    out_logprobs[orig_i] = sub_out
                        .emitted_logprobs
                        .get(local_i)
                        .cloned()
                        .unwrap_or_default();
                }
            }
        }
        self.last_dflash_aux_tokens = if self.dflash2_capture_enabled {
            total_tokens
        } else {
            0
        };

        let next_token_ids: Vec<u32> = out_next_tokens.into_iter().flatten().collect();
        Ok(ForwardOutput {
            next_token_ids,
            target_probs: Vec::new(),
            aux_hidden_layer_ids: aux_ids,
            emitted_tokens: out_emitted,
            accepted_drafts: out_accepted,
            committed_slot_idx: out_committed,
            next_drafts: out_next_drafts,
            emitted_logprobs: out_logprobs,
        })
    }

    fn kv_block_payload_bytes_per_rank(&self) -> usize {
        let row_bytes = muse_global_kv_row_bytes(self.kv_dtype, self.meta.head_dim);
        let one_block = MUSE_PAGE_SIZE * self.shard.kv_local * row_bytes;
        self.global_kv.len() * 2 * one_block
    }

    fn execute_kv_block_dma(&mut self, ops: &[KvBlockDmaOp]) -> Result<Vec<usize>> {
        if ops.is_empty() {
            return Ok(Vec::new());
        }
        self.runtime.set_device(self.device_id)?;
        let row_bytes = muse_global_kv_row_bytes(self.kv_dtype, self.meta.head_dim);
        let one_block = MUSE_PAGE_SIZE * self.shard.kv_local * row_bytes;
        let payload_per_rank = self.global_kv.len() * 2 * one_block;
        let mut results = Vec::with_capacity(ops.len());

        for op in ops {
            if op.gpu_block_id < 0 || (op.gpu_block_id as u64) >= self.allocated_kv_blocks {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Muse KV DMA gpu_block_id={} out of bounds (allocated={})",
                    op.gpu_block_id, self.allocated_kv_blocks
                )));
            }
            let rank_off = muse_compute_rank_kv_dma_offset(
                self.rank,
                self.tp,
                payload_per_rank,
                op.byte_len,
            )?;
            let block_off = (op.gpu_block_id as usize) * one_block;
            let host_base = (op.host_ptr_addr as *mut u8).wrapping_add(rank_off);
            let mut cursor = 0usize;

            for pool in &self.global_kv {
                for dev_buf in [&pool.k_cache, &pool.v_cache] {
                    unsafe {
                        let dev_ptr = (dev_buf.raw_mut_ptr() as *mut u8).add(block_off);
                        let h_ptr = host_base.add(cursor);
                        match op.direction {
                            KvDmaDirection::GpuToCpu => {
                                let dst = std::slice::from_raw_parts_mut(h_ptr, one_block);
                                self.runtime.memcpy_d2h_async(
                                    dst,
                                    dev_ptr as *const c_void,
                                    &self.stream,
                                )?;
                            }
                            KvDmaDirection::CpuToGpu => {
                                let src = std::slice::from_raw_parts(h_ptr as *const u8, one_block);
                                self.runtime.memcpy_h2d_async(
                                    dev_ptr as *mut c_void,
                                    src,
                                    &self.stream,
                                )?;
                            }
                        }
                    }
                    cursor += one_block;
                }
            }
            results.push(payload_per_rank);
        }
        self.stream.synchronize()?;
        Ok(results)
    }

    fn set_grammar_mask_hook(&mut self, hook: Option<&GrammarMaskHook>) -> Result<()> {
        self.grammar_mask_hook = hook.cloned();
        Ok(())
    }

    fn transfer_swa_boundary(
        &mut self,
        seq_id: u64,
        slot: i32,
        tokens: usize,
        payload: &std::sync::OnceLock<Vec<u8>>,
        save: bool,
    ) -> Result<bool> {
        let target_bytes = MuseV5SwaRingSnapshotMeta::new(
            self.swa_pool.num_layers(),
            self.swa_ring_cap,
            self.shard.kv_local,
            self.meta.head_dim,
        )
        .snapshot_bytes_for_context(tokens);
        if target_bytes == 0 || slot < 0 || slot as usize >= self.max_swa_slots {
            return Ok(false);
        }
        let slot = slot as usize;
        if save && self.slot_owner[slot] != Some(seq_id) {
            return Ok(false);
        }
        let draft_bytes = match self.dflash2.as_ref() {
            Some(d) => {
                let Some(n) = d.muse_boundary_bytes(slot, tokens, save) else {
                    return Ok(false);
                };
                n
            }
            None if self.dflash2_capture_enabled => return Ok(false),
            None => 0,
        };
        let Some(bytes) = target_bytes.checked_add(draft_bytes) else {
            return Ok(false);
        };
        self.runtime.set_device(self.device_id)?;
        if !save {
            self.reset_seq_slot(slot);
        }
        let visit =
            |mut copy: &mut dyn FnMut(*mut c_void, std::ops::Range<usize>) -> Result<()>| {
                self.visit_swa_slot(slot, target_bytes, &mut copy)?;
                if let Some(d) = &self.dflash2 {
                    d.visit_muse_boundary(slot, draft_bytes, |ptr, range| {
                        copy(ptr, target_bytes + range.start..target_bytes + range.end)
                    })?;
                }
                Ok::<(), Sm75Error>(())
            };
        let mut host = Vec::new();
        let queued = if save {
            if payload.get().is_some() || host.try_reserve_exact(bytes).is_err() {
                return Ok(false);
            }
            host.resize(bytes, 0u8);
            visit(&mut |src, range| unsafe {
                self.runtime
                    .memcpy_d2h_async(&mut host[range], src, &self.stream)
            })
        } else {
            let Some(data) = payload.get().filter(|data| data.len() == bytes) else {
                return Ok(false);
            };
            visit(&mut |dst, range| unsafe {
                self.runtime
                    .memcpy_h2d_async(dst, &data[range], &self.stream)
            })
        };
        // Drain any successfully enqueued copies even on a later submission failure.
        self.stream.synchronize()?;
        queued?;
        if save {
            return Ok(payload.set(host).is_ok());
        }
        // Bind the new owner only after both planes are complete. The first
        // suffix chunk must not reset the restored assistant context.
        if let Some(d) = &mut self.dflash2 {
            d.commit_muse_boundary(slot, tokens, seq_id);
        }
        self.slot_owner[slot] = Some(seq_id);
        Ok(true)
    }

    fn pack_cache_status(&self) -> Option<PackCacheStatus> {
        Some(self.pack_cache_status.clone())
    }

    fn attach_shared_ssd_v5(
        &mut self,
        shared: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<()> {
        let pair = shared
            .downcast_ref::<(Arc<V5DiskPrefixStore>, Arc<V5WriteCoordinator>)>()
            .ok_or_else(|| {
                Sm75Error::InvalidConfig(
                    "MuseGlimmerGpuRunner::attach_shared_ssd_v5 expected (Arc<V5DiskPrefixStore>, Arc<V5WriteCoordinator>)"
                        .to_string(),
                )
            })?;
        self.attach_ssd_v5(Arc::clone(&pair.0), Arc::clone(&pair.1));
        Ok(())
    }

    fn export_ssd_v5_checkpoint(
        &mut self,
        identity_key: &str,
        checkpoint_key: &str,
        token_len: u32,
        is_on_grid: bool,
        block_ids: &[i32],
        _state_slot: i32,
        swa_ring_slot: i32,
    ) -> Result<bool> {
        if self.ssd_v5.is_none() || swa_ring_slot < 0 {
            return Ok(false);
        }
        let request_id =
            muse_v5_export_request_id(self.rank, identity_key, checkpoint_key, token_len);
        match self.export_prefix_to_ssd_v5_inner(
            request_id,
            identity_key,
            Some(checkpoint_key),
            block_ids,
            swa_ring_slot as usize,
            token_len,
            !is_on_grid,
        )? {
            MuseV5ExportOutcome::AdmittedAsync { .. } => Ok(true),
            MuseV5ExportOutcome::Disabled
            | MuseV5ExportOutcome::SkippedNonLeader { .. }
            | MuseV5ExportOutcome::Joined { .. }
            | MuseV5ExportOutcome::AlreadyDurable
            | MuseV5ExportOutcome::CapacityUnavailable
            | MuseV5ExportOutcome::Stopping
            | MuseV5ExportOutcome::Conflict => Ok(false),
        }
    }

    fn restore_ssd_v5_checkpoint(
        &mut self,
        identity_key: &str,
        checkpoint_key: &str,
        token_len: u32,
        block_ids: &[i32],
        _state_slot: i32,
        swa_ring_slot: i32,
    ) -> Result<u32> {
        if self.ssd_v5.is_none() || swa_ring_slot < 0 {
            return Ok(0);
        }
        match self.restore_prefix_from_ssd_v5_inner(
            identity_key,
            Some(checkpoint_key),
            block_ids,
            swa_ring_slot as usize,
            token_len,
            false,
        )? {
            Some(out) => {
                let restored = out.swa_ring_pos.min(u32::MAX as u64) as u32;
                Ok(if restored > 0 { restored } else { token_len })
            }
            None => Ok(0),
        }
    }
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

            let (used_p2p, used_nccl) = self.ctx.collective_allreduce_residual_norm(
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null_mut(),
                total_tokens as i64,
                self.meta.hidden_size as i32,
                self.meta.post_norm_eps,
                plan.is_pure_decode,
            )?;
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
mod tests {
    use super::*;
    use crate::context::KvPoolAddrs;
    use sm75_core::{QuantScheme, SamplingParams};
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

    fn assert_send_sync_model<T: ModelForward + Send + Sync>() {}

    #[test]
    fn muse_glimmer_runners_satisfy_model_forward_send_sync() {
        assert_send_sync_model::<MuseGlimmerGpuRunner>();
        assert_send_sync_model::<MuseGlimmerModel>();
    }

    #[test]
    fn muse_tp1_2_4_8_sharding_kv_replica_group_and_lm_head_64_align_exact() {
        // TP1
        let s1 = compute_muse_tp_shard_layout(0, 1, MUSE_VOCAB_SIZE).unwrap();
        assert_eq!(s1.q_local, 32);
        assert_eq!(s1.kv_local, 2);
        assert_eq!(s1.kv_replica_group, 1);
        assert_eq!(s1.kv_head_idx, 0);
        assert_eq!(s1.qkv_gate_dim_local, 8704);
        assert_eq!(s1.gate_offset, 4608);
        assert_eq!(s1.inter_local, 19968);
        assert_eq!(s1.gate_up_dim_local, 39936);
        assert_eq!((s1.vocab_offset, s1.vocab_local, s1.vocab_end), (0, 202_048, 202_048));

        // TP2
        let tp2_vocabs: Vec<usize> = (0..2)
            .map(|r| {
                let s = compute_muse_tp_shard_layout(r, 2, MUSE_VOCAB_SIZE).unwrap();
                assert_eq!((s.q_local, s.kv_local, s.kv_replica_group, s.kv_head_idx), (16, 1, 1, r));
                assert_eq!((s.qkv_gate_dim_local, s.gate_offset, s.inter_local, s.gate_up_dim_local), (4352, 2304, 9984, 19968));
                assert_eq!(s.vocab_local % 64, 0);
                s.vocab_local
            })
            .collect();
        assert_eq!(tp2_vocabs, vec![101_056, 100_992]);
        assert_eq!(tp2_vocabs.iter().sum::<usize>(), MUSE_VOCAB_SIZE);

        // TP4: Rank 0/1 -> KV0, Rank 2/3 -> KV1 (`kv_replica_group = 2`)
        let tp4_vocabs: Vec<usize> = (0..4)
            .map(|r| {
                let s = compute_muse_tp_shard_layout(r, 4, MUSE_VOCAB_SIZE).unwrap();
                let topo = ParallelTopology { tp: 4, ep: 1, dcp: 1, dp: 1 };
                assert_eq!(s.kv_replica_group, topo.kv_head_replica_group(2) as usize);
                assert_eq!(s.kv_local, topo.local_kv_heads(2) as usize);
                assert_eq!(s.kv_head_idx, r / 2);
                assert_eq!((s.q_local, s.kv_local, s.qkv_gate_dim_local, s.gate_offset), (8, 1, 2304, 1280));
                assert_eq!((s.inter_local, s.gate_up_dim_local), (4992, 9984));
                assert_eq!(s.vocab_local % 64, 0);
                s.vocab_local
            })
            .collect();
        assert_eq!(tp4_vocabs, vec![50_560, 50_496, 50_496, 50_496]);
        assert_eq!(tp4_vocabs.iter().sum::<usize>(), MUSE_VOCAB_SIZE);

        // TP8: Rank 0..3 -> KV0, Rank 4..7 -> KV1 (`kv_replica_group = 4`), `down_proj K=2496` exact `bk=64`!
        let tp8_vocabs: Vec<usize> = (0..8)
            .map(|r| {
                let s = compute_muse_tp_shard_layout(r, 8, MUSE_VOCAB_SIZE).unwrap();
                let topo = ParallelTopology { tp: 8, ep: 1, dcp: 1, dp: 1 };
                assert_eq!(s.kv_replica_group, topo.kv_head_replica_group(2) as usize);
                assert_eq!(s.kv_local, topo.local_kv_heads(2) as usize);
                assert_eq!(s.kv_head_idx, r / 4);
                assert_eq!((s.q_local, s.kv_local, s.qkv_gate_dim_local, s.gate_offset), (4, 1, 1280, 768));
                assert_eq!((s.inter_local, s.gate_up_dim_local), (2496, 4992));
                assert_eq!(s.inter_local % 64, 0);
                assert_eq!(s.inter_local % 128, 64); // Humming forced bk=64, zero K padding!
                assert_eq!(s.vocab_local % 64, 0);
                s.vocab_local
            })
            .collect();
        assert_eq!(
            tp8_vocabs,
            vec![25_280, 25_280, 25_280, 25_280, 25_280, 25_216, 25_216, 25_216]
        );
        assert_eq!(tp8_vocabs.iter().sum::<usize>(), MUSE_VOCAB_SIZE);

        // Invalid TP rejected.
        assert!(compute_muse_tp_shard_layout(0, 3, MUSE_VOCAB_SIZE).is_err());
        assert!(compute_muse_tp_shard_layout(4, 4, MUSE_VOCAB_SIZE).is_err());
    }

    #[test]
    fn muse_pack_meta_serde_roundtrip() {
        let meta = MuseRuntimeMeta::default();
        let shard = compute_muse_tp_shard_layout(1, 4, MUSE_VOCAB_SIZE).unwrap();
        let pack_meta = MuseGlimmerPackMeta::from_runtime(&meta, &shard, true, 0.015_625);
        let json = serde_json::to_vec(&pack_meta).unwrap();
        let decoded: MuseGlimmerPackMeta = serde_json::from_slice(&json).unwrap();
        assert_eq!(decoded, pack_meta);
        assert_eq!(decoded.num_layers, 52);
        assert_eq!(decoded.swa_layer_count, 39);
        assert_eq!(decoded.global_layer_count, 13);
        assert_eq!(decoded.qkv_gate_dim_local, 2304);
        assert_eq!(decoded.vocab_local, 50_496);
        assert!(decoded.embed_is_nvfp4);
        assert!((decoded.post_norm_eps - 1e-8).abs() < 1e-12);
    }

    #[test]
    fn muse_seven_hidden_mathematical_invariants_verified() {
        let meta = MuseRuntimeMeta::default();
        let geom = ModelGeometry::muse_glimmer_1_5_30b();

        // Invariant 1: Unit embed_norm (gamma=1.0, eps=1e-5)
        assert!(meta.has_embed_norm);
        assert!(geom.has_embed_norm);
        assert!((meta.rms_norm_eps - 1e-5).abs() < 1e-12);

        // Invariant 2: DFlash-2 residual tap layers [1, 13, 25, 37, 49]
        assert_eq!(MUSE_DFLASH2_TARGET_LAYERS, [1, 13, 25, 37, 49]);

        // Invariant 3: Gemma +1.0 intra-layer norm offset & post_norm_eps = 1e-8 vs pre_norm = 1e-5
        assert!(meta.use_gemma_layer_norm_offset);
        assert!(geom.use_gemma_layer_norm_offset);
        assert!((meta.post_norm_eps - 1e-8).abs() < 1e-12);
        assert!((geom.post_norm_eps - 1e-8).abs() < 1e-12);
        let raw_w = [-0.5f32, 0.0, 0.25];
        let gemma_f16: Vec<f32> = f32_add_unit_offset_to_f16(&raw_w)
            .into_iter()
            .map(f16_bits_to_f32)
            .collect();
        let plain_f16: Vec<f32> = f32_plain_to_f16(&raw_w)
            .into_iter()
            .map(f16_bits_to_f32)
            .collect();
        assert_eq!(gemma_f16, vec![0.5, 1.0, 1.25]);
        assert_eq!(plain_f16, vec![-0.5, 0.0, 0.25]); // Final norm MUST stay plain!

        // Invariant 4: 4-way [Q, K, V, Gate] multi-tensor NVFP4 scale fusion (zero overflow)
        let s_q = [muse_f32_to_fp8_e4m3fn(4.0)];
        let s_k = [muse_f32_to_fp8_e4m3fn(8.0)];
        let s_v = [muse_f32_to_fp8_e4m3fn(2.0)];
        let s_g = [muse_f32_to_fp8_e4m3fn(16.0)];
        let (fused, s2_f) =
            fuse_nvfp4_multi_scales(&[(&s_q, 0.25), (&s_k, 0.5), (&s_v, 1.0), (&s_g, 0.125)]);
        assert!((s2_f - 1.0).abs() < 1e-7);
        assert!((fp8_e4m3fn_to_f32(fused[0]) * s2_f - 1.0).abs() < 1e-4);
        assert!((fp8_e4m3fn_to_f32(fused[1]) * s2_f - 4.0).abs() < 1e-4);
        assert!((fp8_e4m3fn_to_f32(fused[2]) * s2_f - 2.0).abs() < 1e-4);
        assert!((fp8_e4m3fn_to_f32(fused[3]) * s2_f - 2.0).abs() < 1e-4);

        // Invariant 5: 39 SWA (RoPE 500K, window_left=2047) + 13 Global (strict NoPE, window_left=-1)
        assert_eq!(meta.num_layers, 52);
        assert_eq!(meta.swa_layer_count(), 39);
        assert_eq!(meta.global_layer_count(), 13);
        assert!((meta.qk_scale_factor - 3.87).abs() < 1e-6);
        assert!((meta.rope_theta - 500_000.0).abs() < 1e-3);
        for l in 0..52 {
            if l % 4 == 3 {
                assert!(meta.is_global_layer(l));
                assert!(!meta.layer_apply_rope(l), "Global layer {l} must be strict NoPE");
                assert_eq!(meta.layer_window_left(l), -1);
            } else {
                assert!(meta.is_swa_layer(l));
                assert!(meta.layer_apply_rope(l), "SWA layer {l} must apply RoPE");
                assert_eq!(meta.layer_window_left(l), 2047);
            }
        }

        // Invariant 6: Attention gate enabled & NVFP4 global KV row bytes = 72
        assert!(meta.has_attn_gate);
        assert_eq!(muse_global_kv_row_bytes(KvCacheDType::Fp16, 128), 256);
        assert_eq!(muse_global_kv_row_bytes(KvCacheDType::Fp8, 128), 128);
        assert_eq!(muse_global_kv_row_bytes(KvCacheDType::Nvfp4, 128), 72);

        // Invariant 7: Final logit multiplier + tanh soft-cap (monotonic + bounded by +/-20.0)
        assert!((meta.output_multiplier - 0.196_116_135_138_184_04).abs() < 1e-7);
        assert!((meta.final_logit_softcapping - 20.0).abs() < 1e-6);
        let y0 = muse_softcap_f32(0.0, meta.output_multiplier, meta.final_logit_softcapping);
        let y_small = muse_softcap_f32(10.0, meta.output_multiplier, meta.final_logit_softcapping);
        let y_big = muse_softcap_f32(1000.0, meta.output_multiplier, meta.final_logit_softcapping);
        let y_neg = muse_softcap_f32(-1000.0, meta.output_multiplier, meta.final_logit_softcapping);
        assert!(y0.abs() < 1e-7);
        assert!(y_small > y0 && y_big > y_small);
        assert!((y_big - 20.0).abs() < 1e-3);
        assert!((y_neg + 20.0).abs() < 1e-3);
    }

    #[test]
    fn muse_mock_model_runs_52_layers_with_swa_ring_and_dflash2_taps() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            topology: ParallelTopology {
                tp: 4,
                ep: 1,
                dcp: 1,
                dp: 1,
            },
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let mut comms = rt.init_nccl_comms(&[0, 1, 2, 3]).unwrap();
        let pools = KvPoolAddrs {
            main_attention: 0x1000,
            swa_ring: 0x2000,
            ..Default::default()
        };
        assert_eq!(pools.ptr_for(KvPoolKind::SwaRing) as usize, 0x2000);

        let ctx = ModelExecutionContext::new(cfg, 0, 0, Arc::clone(&rt), None)
            .unwrap()
            .with_kv_pools(pools)
            .with_swa_ring_slots(vec![0, 1])
            .with_nccl_comm(comms.remove(0));
        let mut model = MuseGlimmerModel::new(ctx).unwrap();

        let decode_plan = StepPlan {
            step_id: 7,
            sequences: vec![SequenceStep {
                seq_id: 42,
                token_ids: vec![1234],
                context_len: 128,
                is_prefill: false,
                block_table: vec![0, 1, 2, 3, 4, 5, 6, 7],
                slot_mapping: vec![127],
                swa_ring_slot: 0,
                sampling: SamplingParams {
                    temperature: 0.0,
                    max_tokens: 16,
                    ..Default::default()
                },
                ..Default::default()
            }],
            total_tokens: 1,
            is_pure_decode: true,
            spec_k: 0,
            vision: None,
        };
        let out = model.forward_step(&decode_plan).unwrap();
        assert_eq!(out.next_token_ids.len(), 1);
        assert_eq!(out.aux_hidden_layer_ids, MUSE_DFLASH2_TARGET_LAYERS);

        let tr = model.last_trace();
        assert_eq!(tr.layer_records.len(), 52);
        assert_eq!(tr.attn_layers_executed, 52);
        assert_eq!(tr.aux_tapped_layers, MUSE_DFLASH2_TARGET_LAYERS);
        assert_eq!(tr.p2p_allreduce_calls, 52);
        assert_eq!(tr.nccl_allreduce_calls, 0);
        let global_cnt = tr
            .layer_records
            .iter()
            .filter(|r| r.ran_flash_attn_causal)
            .count();
        assert_eq!(global_cnt, 13);

        // P1-6: Out-of-bounds `swa_ring_slot` MUST return Err instead of silent modulo wrap.
        let mut oob_plan = decode_plan.clone();
        oob_plan.sequences[0].swa_ring_slot = MAX_MUSE_SWA_RING_SLOTS as i32;
        assert!(model.forward_step(&oob_plan).is_err());
    }

    #[test]
    fn muse_prefill_arena_dynamic_sizing_and_slab_reuse_prevent_oom() {
        let mib = 1024 * 1024usize;
        let min_kv_floor = 512 * mib;
        for tp in [1usize, 2, 4, 8] {
            let shard = compute_muse_tp_shard_layout(0, tp, MUSE_VOCAB_SIZE).unwrap();
            let auto_bytes = resolve_muse_prefill_arena_bytes(
                MUSE_DEFAULT_PREFILL_CHUNK_TOKENS,
                &shard,
                8 * 1024 * mib,
                min_kv_floor,
                Some("auto"),
            );
            assert!(
                auto_bytes >= MUSE_ARENA_AUTO_MIN_BYTES && auto_bytes <= MUSE_ARENA_AUTO_MAX_BYTES,
                "TP={tp} auto arena {auto_bytes} must lie in [256 MiB, 384 MiB]"
            );
            // Must cover full 2048-token non-overlapping slab workspace with headroom.
            let peak_2048 = compute_muse_layer_workspace_bytes(2048, &shard, MUSE_HIDDEN_SIZE);
            assert!(
                auto_bytes > peak_2048,
                "TP={tp} auto arena ({auto_bytes}) must exceed T=2048 peak slab workspace ({peak_2048})"
            );
            let max_chunk =
                compute_muse_max_prefill_chunk_tokens(auto_bytes, &shard, MUSE_HIDDEN_SIZE);
            assert_eq!(
                max_chunk, 2048,
                "TP={tp} auto arena ({auto_bytes}) must cover a full 2048-token prefill chunk"
            );
            // Explicit `SM75_PREFILL_WS_MB` override respected and clamped to KV floor.
            let explicit = resolve_muse_prefill_arena_bytes(
                2048,
                &shard,
                8 * 1024 * mib,
                min_kv_floor,
                Some("320"),
            );
            assert_eq!(explicit, 320 * mib);
            let tight = resolve_muse_prefill_arena_bytes(
                2048,
                &shard,
                700 * mib,
                min_kv_floor,
                Some("512"),
            );
            assert_eq!(tight, 188 * mib);
        }
    }

    #[test]
    fn muse_swa_ring_cap_2064_wrap_safety_and_prefill_subchunking() {
        let meta = MuseRuntimeMeta::default();
        assert_eq!(MUSE_SWA_RING_CAP, 2064);
        assert_eq!(MAX_MUSE_SWA_RING_SLOTS, 64);
        assert_eq!(meta.swa_ring_cap, 2064);
        assert_eq!(meta.layer_window_left(0), 2047);

        // Pool 1A per-slot bytes must match `sm75-kvcache/src/capacity.rs` bit-exact (`41_213_952 B`).
        let tp4 = compute_muse_tp_shard_layout(0, 4, MUSE_VOCAB_SIZE).unwrap();
        let slot_bytes =
            MUSE_NUM_SWA_LAYERS * 2 * meta.swa_ring_cap * tp4.kv_local * MUSE_HEAD_DIM * 2;
        assert_eq!(slot_bytes, 41_213_952);

        // P0-3: Max 16-token DFlash-2 verify at `context_len >= 2048` MUST be 100% wrap-safe!
        assert!(meta.is_swa_ring_write_wrap_safe(0, 2048));
        assert!(meta.is_swa_ring_write_wrap_safe(2048, 1));
        assert!(meta.is_swa_ring_write_wrap_safe(2048, 16));
        assert!(meta.is_swa_ring_write_wrap_safe(65_536, 16));
        // Continuation chunk of 2048 tokens at pos=2048 requires expanded temporary SWA ring.
        assert!(!meta.is_swa_ring_write_wrap_safe(2048, 2048));

        // P0-2: 5000-token prefill splits into <= 2048 sub-chunks with exact progressive context_len!
        let big_plan = StepPlan {
            step_id: 99,
            sequences: vec![SequenceStep {
                seq_id: 1,
                token_ids: (0..5000u32).collect(),
                context_len: 5000,
                is_prefill: true,
                is_final_prefill_chunk: true,
                swa_ring_slot: 0,
                ..Default::default()
            }],
            total_tokens: 5000,
            is_pure_decode: false,
            spec_k: 0,
            vision: None,
        };
        let chunks = build_muse_prefill_subchunks(&big_plan, 2048, 2048);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].0.sequences[0].token_ids.len(), 2048);
        assert_eq!(chunks[0].0.sequences[0].context_len, 2048);
        assert!(!chunks[0].0.sequences[0].is_final_prefill_chunk);
        assert_eq!(chunks[1].0.sequences[0].token_ids.len(), 2048);
        assert_eq!(chunks[1].0.sequences[0].context_len, 4096);
        assert!(!chunks[1].0.sequences[0].is_final_prefill_chunk);
        assert_eq!(chunks[2].0.sequences[0].token_ids.len(), 904);
        assert_eq!(chunks[2].0.sequences[0].context_len, 5000);
        assert!(chunks[2].0.sequences[0].is_final_prefill_chunk);
    }

    #[test]
    fn muse_p2p_dma_mode_alignment_and_copy_engine_route() {
        assert_eq!(
            crate::context::env_enable_p2p_dma(),
            P2pDmaMode::from_env().is_enabled_or_auto()
        );
        // Contract C-001b: Xeon PHB/NODE cross-RC (no PCIe Switch) selects HostPinnedPipe even
        // when `all_pairs_connected == true`; genuine PCIe Switch full-mesh selects Tp4DirectRsPush4.
        let non_switch = select_prefill_fp16_ar_route_v2(
            P2pDmaMode::Auto,
            4,
            6656 * 32,
            false,
            true,
            true,
            2,
            true,
            true,
            true,
            false,
        );
        assert_eq!(non_switch, PrefillCollectiveRoute::HostPinnedPipe);

        let switch_mesh = select_prefill_fp16_ar_route_v2(
            P2pDmaMode::Auto,
            4,
            6656 * 32,
            true,
            true,
            true,
            2,
            true,
            true,
            true,
            false,
        );
        assert_eq!(switch_mesh, PrefillCollectiveRoute::Tp4DirectRsPush4);

        // When Push4, HierPix, and HostPinnedPipe are unavailable but Copy-Engine DMA is ready,
        // router selects CopyEngineDma; Disabled always stays lossless NcclFp16.
        let copy_dma = select_prefill_fp16_ar_route_v2(
            P2pDmaMode::Auto,
            4,
            6656 * 32,
            false,
            false,
            false,
            2,
            false,
            false,
            false,
            true,
        );
        assert_eq!(copy_dma, PrefillCollectiveRoute::CopyEngineDma);

        let disabled = select_prefill_fp16_ar_route_v2(
            P2pDmaMode::Disabled,
            4,
            6656 * 32,
            true,
            true,
            true,
            2,
            true,
            true,
            true,
            true,
        );
        assert_eq!(disabled, PrefillCollectiveRoute::NcclFp16);
    }

    #[test]
    fn muse_humming_nvfp4_stream_k_decode_and_bm64_prefill_policy() {
        // `m <= 16`: default (`force_sk = false`) is 100% bit-deterministic `(sk = 0, bm = 16)`
        // for ALL shapes (including `qkv_gate` `N = 2304` on 56-SM T10) so Humming spinlock
        // atomic reduction order never causes 1-ULP greedy tie-break drift!
        for m in [1usize, 2, 4, 8, 16] {
            for n in [1280usize, 2048, 2304, 2560, 3072, 3584, 4352, 6656, 9984, 50560] {
                assert_eq!(muse_humming_nvfp4_launch_policy(m, n, 56, true, false), (0, 16));
                assert_eq!(muse_humming_nvfp4_launch_policy(m, n, 56, false, false), (0, 16));
                assert_eq!(muse_humming_nvfp4_launch_policy(m, n, 40, true, false), (0, 16));
            }
            // Explicit opt-in `force_sk = true` (`SM75_MUSE_HUMMING_SK=1`) enables Stream-K
            // when locks exist, and falls back to `(0, 16)` when locks are absent.
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 2304, 56, true, true), (1, 0));
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 6656, 56, true, true), (1, 0));
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 6656, 56, false, true), (0, 16));
        }
        // `m > 16` (`C=3..4` DFlash-2 verify `m = 17..=32`, plus Prefill `m >= 33`) ALWAYS selects
        // deterministic `(sk = 0, bm = 64)` so 30B dense weights are read ONCE instead of twice!
        for m in [17usize, 24, 32, 33, 64, 128, 512, 2048] {
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 2304, 56, true, false), (0, 64));
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 6656, 56, true, false), (0, 64));
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 6656, 56, true, true), (0, 64));
        }
    }

    #[test]
    fn muse_gate3_p2p_bit2_flags_verify_split_kv_and_pingpong_split_invariants() {
        // 1. Bit-2 `uint4` Posted Push + Single-Barrier Double-Buffer flag calculation (`3` vs `1`).
        let tp4_needed_bytes = 2 * 4 * MUSE_P2P_FUSED_MAX_ROWS * MUSE_HIDDEN_SIZE * 2; // 1.625 MiB
        assert_eq!(
            muse_p2p_postnorm_flags(true, 4, 1, MUSE_HIDDEN_SIZE, tp4_needed_bytes),
            3
        );
        assert_eq!(
            muse_p2p_postnorm_flags(true, 4, 16, MUSE_HIDDEN_SIZE, tp4_needed_bytes),
            3
        );
        // Insufficient staging or `rows > 16` or `tp == 1` falls back cleanly to `1` (no bit 1).
        assert_eq!(
            muse_p2p_postnorm_flags(true, 4, 1, MUSE_HIDDEN_SIZE, tp4_needed_bytes - 2),
            1
        );
        assert_eq!(
            muse_p2p_postnorm_flags(true, 4, 17, MUSE_HIDDEN_SIZE, tp4_needed_bytes * 4),
            1
        );
        assert_eq!(
            muse_p2p_postnorm_flags(true, 1, 1, MUSE_HIDDEN_SIZE, tp4_needed_bytes * 4),
            1
        );
        // Without Gemma +1.0 offset: bit 1 yields `2` when ready, `0` otherwise.
        assert_eq!(
            muse_p2p_postnorm_flags(false, 4, 1, MUSE_HIDDEN_SIZE, tp4_needed_bytes),
            2
        );
        assert_eq!(
            muse_p2p_postnorm_flags(false, 4, 17, MUSE_HIDDEN_SIZE, tp4_needed_bytes),
            0
        );

        // 2. 56-SM Batch-Scaled Wave-Snapped Split-KV `fa2_d128_decode_fp16` splits (`<= 128`)
        //    and fixed 1792 token-split scratch bound across ALL `t in 1..=64` and SM counts!
        assert_eq!(MUSE_FA2_DECODE_SCRATCH_TOKEN_SPLITS, 1792);
        assert_eq!(MUSE_DECODE_GRAPH_BUCKETS, [1, 2, 3, 4, 8, 16]);
        // 56-SM T10: exact 1-wave (`56 / t`) for short/SWA and 2-wave (`112 / t`) for long-ctx Global!
        assert_eq!(muse_fa2_verify_decode_splits(1, 56, false), 56);
        assert_eq!(muse_fa2_verify_decode_splits(1, 56, true), 112);
        assert_eq!(muse_fa2_verify_decode_splits(2, 56, false), 28);
        assert_eq!(muse_fa2_verify_decode_splits(2, 56, true), 56);
        assert_eq!(muse_fa2_verify_decode_splits(4, 56, false), 14);
        assert_eq!(muse_fa2_verify_decode_splits(4, 56, true), 28);
        assert_eq!(muse_fa2_verify_decode_splits(8, 56, false), 7);
        assert_eq!(muse_fa2_verify_decode_splits(8, 56, true), 14);
        assert_eq!(muse_fa2_verify_decode_splits(16, 56, false), 4);
        assert_eq!(muse_fa2_verify_decode_splits(16, 56, true), 7);
        assert_eq!(muse_fa2_verify_decode_splits(32, 56, false), 2);
        assert_eq!(muse_fa2_verify_decode_splits(32, 56, true), 4);
        assert_eq!(muse_fa2_verify_decode_splits(64, 56, false), 2);
        assert_eq!(muse_fa2_verify_decode_splits(64, 56, true), 2);
        // 40-SM T4 & 68-SM 2080 Ti wave-snapping.
        assert_eq!(muse_fa2_verify_decode_splits(1, 40, false), 40);
        assert_eq!(muse_fa2_verify_decode_splits(1, 40, true), 80);
        assert_eq!(muse_fa2_verify_decode_splits(4, 40, false), 10);
        assert_eq!(muse_fa2_verify_decode_splits(1, 68, false), 68);
        assert_eq!(muse_fa2_verify_decode_splits(1, 68, true), 128);
        assert_eq!(muse_fa2_verify_decode_splits(4, 68, false), 17);

        for num_sms in [40u32, 56, 68] {
            for q_local in [4usize, 8, 16, 32] {
                let graph_scratch_cap = sm75_fa2_d128_decode_scratch_bytes_56sm(
                    MUSE_MAX_DECODE_GRAPH_TOKENS,
                    q_local,
                    28,
                );
                for long_ctx in [false, true] {
                    for t in 1..=MUSE_MAX_DECODE_GRAPH_TOKENS {
                        let s = muse_fa2_verify_decode_splits(t, num_sms, long_ctx) as usize;
                        assert!(
                            t * s >= num_sms as usize,
                            "t={t} s={s} must launch >= {num_sms} CTAs to saturate all {num_sms} SMs"
                        );
                        assert!(
                            t * s <= MUSE_FA2_DECODE_SCRATCH_TOKEN_SPLITS,
                            "t={t} s={s} exceeds 1792 token-split scratch budget"
                        );
                        assert!(
                            sm75_fa2_d128_decode_scratch_bytes_56sm(t, q_local, s)
                                <= graph_scratch_cap,
                            "t={t} q={q_local} s={s} exceeds fixed graph scratch allocation"
                        );
                    }
                }
            }
        }
        // Bit-packing contract: `eff_splits | (verify_m << 8)` up to `SM75_FA2_D128_MAX_SPLITS_56SM=128`.
        assert_eq!(muse_pack_fa2_decode_splits(56, 0), 56);
        assert_eq!(muse_pack_fa2_decode_splits(112, 1), 112);
        assert_eq!(muse_pack_fa2_decode_splits(112, 2), 112 | (2 << 8));
        assert_eq!(muse_pack_fa2_decode_splits(112, 16), 112 | (16 << 8));
        assert_eq!(muse_pack_fa2_decode_splits(128, 16), 128 | (16 << 8));
        assert_eq!(muse_pack_fa2_decode_splits(200, 16), 128 | (16 << 8));
        assert_eq!(muse_pack_fa2_decode_splits(28, 17), 28);
        assert_eq!(muse_uniform_verify_m_from_lens(&[]), 0);
        assert_eq!(muse_uniform_verify_m_from_lens(&[1, 1, 1, 1]), 0);
        assert_eq!(muse_uniform_verify_m_from_lens(&[16]), 16);
        assert_eq!(muse_uniform_verify_m_from_lens(&[16, 16, 16, 16]), 16);
        assert_eq!(muse_uniform_verify_m_from_lens(&[8, 8, 4, 8]), 0);
        assert_eq!(muse_uniform_verify_m_from_lens(&[17, 17]), 0);
        assert_eq!(muse_verify_token_seq_len(0), 1);
        assert_eq!(muse_verify_token_seq_len(8191), 8192);
        assert_eq!(muse_verify_token_seq_len(131_071), 131_072);

        // 3. 2-Microbatch Ping-Pong Prefill split invariants (`C=1` token split + `C>=2` seq split).
        let hp_cap = 4096 * MUSE_HIDDEN_SIZE;
        assert_eq!(
            compute_muse_prefill_pingpong_split(511, MUSE_HIDDEN_SIZE, hp_cap),
            None
        );
        assert_eq!(
            compute_muse_prefill_pingpong_split(512, MUSE_HIDDEN_SIZE, hp_cap),
            Some((256, 256))
        );
        assert_eq!(
            compute_muse_prefill_pingpong_split(1024, MUSE_HIDDEN_SIZE, hp_cap),
            Some((512, 512))
        );
        assert_eq!(
            compute_muse_prefill_pingpong_split(2048, MUSE_HIDDEN_SIZE, hp_cap),
            Some((1024, 1024))
        );
        let (ta, tb) =
            compute_muse_prefill_pingpong_split(1500, MUSE_HIDDEN_SIZE, hp_cap).unwrap();
        assert_eq!(ta + tb, 1500);
        assert_eq!(ta % 64, 0);
        assert!(ta >= 128 && tb >= 128);
        // Exceeding `HostPinnedAllReduceState` capacity cleanly disables ping-pong.
        assert_eq!(
            compute_muse_prefill_pingpong_split(2048, MUSE_HIDDEN_SIZE, 1023 * MUSE_HIDDEN_SIZE),
            None
        );
        // `C >= 2` clean sequence-boundary ping-pong split (e.g., `C=4` equal prompts -> 2 + 2).
        assert_eq!(
            compute_muse_multiseq_pingpong_split(&[512, 512, 512, 512], MUSE_HIDDEN_SIZE, hp_cap),
            Some((2, 1024, 1024, 512, 512))
        );
        assert_eq!(
            compute_muse_multiseq_pingpong_split(&[256, 256], MUSE_HIDDEN_SIZE, hp_cap),
            Some((1, 256, 256, 256, 256))
        );
        assert_eq!(
            compute_muse_multiseq_pingpong_split(&[128, 384, 512], MUSE_HIDDEN_SIZE, hp_cap),
            Some((2, 512, 512, 384, 512))
        );
        assert_eq!(
            compute_muse_multiseq_pingpong_split(&[64, 64, 64, 64], MUSE_HIDDEN_SIZE, hp_cap),
            None
        );
        assert_eq!(
            compute_muse_multiseq_pingpong_split(&[512], MUSE_HIDDEN_SIZE, hp_cap),
            None
        );
        assert_eq!(
            compute_muse_multiseq_pingpong_split(
                &[1024, 1024, 1024, 1024],
                MUSE_HIDDEN_SIZE,
                2047 * MUSE_HIDDEN_SIZE
            ),
            None
        );
    }

    #[test]
    fn muse_dflash2_rollback_plan_adaptive_buckets_and_graph_key_disambiguation() {
        use crate::spec_dflash2::MuseAdaptiveDraftController;

        // 1. SWA-2048 ring with physical capacity 2064 is 100% wrap-safe for max 16-token verify
        //    rollback even past `context_len >= 2048`.
        let rb = MuseRollbackPlan::compute(
            MuseSeqRollbackSpec {
                seq_slot: 3,
                pre_verify_len: 4096,
                verify_width: 16,
                accepted_drafts: 5,
                remaining_output_budget: None,
                verify_row_offset: 0,
            },
            MUSE_PAGE_SIZE as u32,
            MUSE_SWA_WINDOW as u32,
            MUSE_SWA_RING_CAP,
        )
        .unwrap();
        assert_eq!(rb.keep, 6);
        assert_eq!(rb.discard, 10);
        assert_eq!(rb.committed_len, 4102);
        assert!(rb.swa_ring.wrap_safe);
        assert_eq!(rb.swa_ring.new_ring_cursor, 4102 % MUSE_SWA_RING_CAP);

        // 2. Adaptive controller selects legal CUDA Graph widths fitting `B * (k + 1) <= 64`:
        //    B=1..4 -> k=15 (v=16), B=8 -> k=7 (v=8), B=16 -> k=3 (v=4).
        let mut ctrl = MuseAdaptiveDraftController::new(true, 15, 16);
        let d1 = ctrl.select_decision(&[1], true, 15, |vw| vw <= 64);
        assert_eq!(d1.draft_width, 15);
        let d8 = ctrl.select_decision(&[1, 2, 3, 4, 5, 6, 7, 8], true, 15, |vw| 8 * vw <= 64);
        assert_eq!(d8.draft_width, 7);
        let d16 = ctrl.select_decision(
            &(1..=16u64).collect::<Vec<_>>(),
            true,
            15,
            |vw| 16 * vw <= 64,
        );
        assert_eq!(d16.draft_width, 3);

        // 3. CUDA Graph bucket key MUST disambiguate `max_q_len`, `extract_k`, AND `is_long_ctx`!
        let k_a = muse_encode_graph_bucket_key(6, 2, 3, 1, true, false, false);
        let k_b = muse_encode_graph_bucket_key(6, 2, 5, 1, true, false, false);
        let k_c = muse_encode_graph_bucket_key(6, 2, 3, 32, true, true, false);
        let k_d = muse_encode_graph_bucket_key(6, 2, 3, 64, true, true, false);
        let k_e = muse_encode_graph_bucket_key(6, 2, 3, 1, true, false, true);
        assert_ne!(k_a, k_b);
        assert_ne!(k_c, k_d);
        assert_ne!(k_a, k_c);
        assert_ne!(k_a, k_e);
    }

    #[test]
    fn muse_v5_ssd_leader_only_tp4_manifest_and_dual_pool_swa_ring_roundtrip() {
        use sm75_core::config::SsdPrefixCacheConfig;

        // 1. TP4 Muse replica groups: ranks {0, 1} -> group 0 leader 0; ranks {2, 3} -> group 1 leader 2.
        let g0_r0 = muse_v5_replica_group(0, 4, MUSE_NUM_KV_HEADS as u32);
        let g0_r1 = muse_v5_replica_group(1, 4, MUSE_NUM_KV_HEADS as u32);
        let g1_r2 = muse_v5_replica_group(2, 4, MUSE_NUM_KV_HEADS as u32);
        let g1_r3 = muse_v5_replica_group(3, 4, MUSE_NUM_KV_HEADS as u32);
        assert!(g0_r0.is_leader && g0_r0.dedup_active && g0_r0.group_id == 0);
        assert!(!g0_r1.is_leader && g0_r1.leader_rank == 0 && g0_r1.group_id == 0);
        assert!(g1_r2.is_leader && g1_r2.dedup_active && g1_r2.group_id == 1);
        assert!(!g1_r3.is_leader && g1_r3.leader_rank == 2 && g1_r3.group_id == 1);

        // Sibling ranks compute IDENTICAL group identity & key; distinct groups NEVER collide.
        let id_g0_r0 = muse_v5_group_identity("prompt_abc", g0_r0);
        let id_g0_r1 = muse_v5_group_identity("prompt_abc", g0_r1);
        let id_g1_r2 = muse_v5_group_identity("prompt_abc", g1_r2);
        assert_eq!(id_g0_r0, id_g0_r1);
        assert_ne!(id_g0_r0, id_g1_r2);
        assert_eq!(id_g0_r0.len(), 64);

        // 2. Pool 1A 39-layer SwaRing(2064) FP16 snapshot geometry on TP4 (`kv_local = 1`).
        let swa_meta = MuseV5SwaRingSnapshotMeta::new(
            MUSE_NUM_SWA_LAYERS,
            MUSE_SWA_RING_CAP as usize,
            1,
            MUSE_HEAD_DIM,
        );
        assert_eq!(swa_meta.row_bytes(), 256);
        assert_eq!(swa_meta.active_rows_for_context(512), 512);
        assert_eq!(swa_meta.active_rows_for_context(8192), 2064);
        assert_eq!(swa_meta.full_ring_snapshot_bytes(), 39 * 2 * 2064 * 256);

        // 2b. Contiguous block-run coalescing + 64-block super-blob partitioning.
        assert!(muse_v5_contiguous_block_runs(&[]).is_empty());
        let contig_64: Vec<i32> = (10..74).collect();
        assert_eq!(muse_v5_contiguous_block_runs(&contig_64), vec![(0, 10, 64)]);
        assert_eq!(
            muse_v5_contiguous_block_runs(&[5, 6, 7, 20, 21, 9, 10]),
            vec![(0, 5, 3), (3, 20, 2), (5, 9, 2)]
        );

        // 3. Real V5DiskPrefixStore + V5WriteCoordinator dual-pool super-blob (`67 = 64 + 3` blocks
        //    in `[layer][K_nblks][V_nblks]` order -> 2 blobs instead of 67!) + SWA ring roundtrip.
        let dir = std::env::temp_dir().join(format!(
            "sm75_muse_v5_ssd_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let ssd_cfg = SsdPrefixCacheConfig {
            ssd_cache_dir: Some(dir.to_string_lossy().to_string()),
            ssd_cache_max_gb: 1,
            ssd_cache_direct_io: false,
            ..Default::default()
        };
        let store = V5DiskPrefixStore::open_shared(&dir, &ssd_cfg).unwrap();
        let coord = Arc::new(
            V5WriteCoordinator::new(Some(Arc::clone(&store)), &ssd_cfg, 64 << 20).unwrap(),
        );

        // Synthetic 67-block layer-major super-blobs (`2` global layers x K/V x `64 B/block`):
        // blob 0 holds `MUSE_V5_BLOCKS_PER_BLOB` (64) blocks, blob 1 holds the trailing `3` blocks!
        let syn_layers = 2usize;
        let syn_one_block = 64usize;
        let syn_block_bytes = syn_layers * 2 * syn_one_block;
        let pack_super_blob = |n_blks: usize, seed: u8| -> Vec<u8> {
            let mut out = vec![0u8; n_blks * syn_block_bytes];
            let half = n_blks * syn_one_block;
            let mut cur = 0usize;
            for l in 0..syn_layers {
                for kv in 0..2usize {
                    for b in 0..n_blks {
                        let off = cur + b * syn_one_block;
                        let val = seed
                            .wrapping_add((l as u8).wrapping_mul(31))
                            .wrapping_add((kv as u8).wrapping_mul(7))
                            .wrapping_add(b as u8);
                        out[off..off + syn_one_block].fill(val);
                    }
                    cur += half;
                }
            }
            out
        };
        let sb0 = pack_super_blob(MUSE_V5_BLOCKS_PER_BLOB, 0x11);
        let sb1 = pack_super_blob(3, 0x80);
        let swa_snap = vec![0x55u8; 8192];
        let r0 = BlobRef::from_payload(&sb0);
        let r1 = BlobRef::from_payload(&sb1);
        let r_swa = BlobRef::from_payload(&swa_snap);
        assert_eq!(sb0.len() / syn_block_bytes, 64);
        assert_eq!(sb1.len() / syn_block_bytes, 3);

        // Non-leader rank 1 manifest MUST mark `should_skip_non_leader() == true`.
        let m_non_leader = build_muse_v5_checkpoint_manifest(
            "prompt_abc",
            g0_r1,
            67 * MUSE_PAGE_SIZE as u32,
            KvCacheDType::Fp8,
            true,
            vec![r0.clone(), r1.clone()],
            Some(r_swa.clone()),
        );
        assert!(m_non_leader.should_skip_non_leader());
        let skip_out = store.commit_sync(0, m_non_leader, &[]).unwrap();
        assert!(skip_out.skipped_non_leader);
        assert_eq!(store.live_checkpoints(), 0);

        // Leader rank 0 commits Pool 1B super-blobs (append log) + Pool 1A SwaRing snapshot.
        let ctx_len_67 = 67 * MUSE_PAGE_SIZE as u32;
        let m_leader = build_muse_v5_checkpoint_manifest(
            "prompt_abc",
            g0_r0,
            ctx_len_67,
            KvCacheDType::Fp8,
            true,
            vec![r0.clone(), r1.clone()],
            Some(r_swa.clone()),
        );
        assert!(!m_leader.should_skip_non_leader());
        let ckpt_key = m_leader.key.clone();
        let ckpt_id = m_leader.identity.clone();
        let wid = store.begin_writer();
        let staged = vec![
            (r0.sha256.clone(), sb0.clone()),
            (r1.sha256.clone(), sb1.clone()),
            (r_swa.sha256.clone(), swa_snap.clone()),
        ];
        let commit_out = store.commit_sync(wid, m_leader, &staged).unwrap();
        assert!(!commit_out.skipped_non_leader);
        assert!(commit_out.used_slot.is_some());
        assert_eq!(store.live_checkpoints(), 1);
        store.release_writer(wid);

        // Restore via `read_muse_v5_payload_direct` works for BOTH leader (r0) and follower (r1)
        // using the shared replica-group `(ckpt_key, id_g0_r1)` and restores exact super-blob bytes!
        let restored = MuseGlimmerGpuRunner::read_muse_v5_payload_direct(
            &store,
            &coord,
            &ckpt_key,
            &id_g0_r1,
        )
        .unwrap()
        .expect("leader-written super-blob checkpoint must be restorable by sibling replica rank");
        assert_eq!(restored.pool1b_blobs.len(), 2);
        assert_eq!(restored.pool1b_blobs[0], sb0);
        assert_eq!(restored.pool1b_blobs[1], sb1);
        let restored_total_blocks: usize = restored
            .pool1b_blobs
            .iter()
            .map(|b| b.len() / syn_block_bytes)
            .sum();
        assert_eq!(restored_total_blocks, 67);
        assert_eq!(restored.pool1a_swa_blob.as_deref(), Some(swa_snap.as_slice()));
        assert_eq!(restored.swa_ring_pos, ctx_len_67 as u64);
        // `muse_glimmer.rs` MUST NOT increment `hit_tokens_total` (`island.rs` records it once
        // after all-rank consensus to guarantee zero double-counting!).
        assert_eq!(coord.metrics().snapshot().hit_tokens_total, 0);
        assert!(coord.metrics().snapshot().restore_bytes_total > 0);

        // Non-blocking capacity-unavailable check on a tiny budget ledger returns immediately.
        let tiny_coord = V5WriteCoordinator::new(None, &ssd_cfg, 1024).unwrap();
        let (admit, _) = tiny_coord.try_admit(
            TicketId {
                request_id: 9,
                sequence: 1,
            },
            &ckpt_id,
            4096,
            "oversized",
        );
        assert_eq!(admit, AdmitOutcome::CapacityUnavailable);

        // 4. Verify `resolve_muse_v5_identity_and_key` Group 0 (`island.rs` direct key parity)
        //    vs Group > 0 isolated key, rank-disjoint `TicketId::request_id` across leaders
        //    (rank 0 vs rank 2!), and `coord.hash_pack_ordered` serialized hashing.
        let raw_id = sha256_hex(b"island_identity_0");
        let raw_ck = sha256_hex(b"island_ckpt_42");
        let req_r0 = muse_v5_export_request_id(0, &raw_id, &raw_ck, 32_768);
        let req_r2 = muse_v5_export_request_id(2, &raw_id, &raw_ck, 32_768);
        assert_ne!(req_r0, req_r2);
        assert!(req_r0 >= 1 && req_r2 >= 1);
        assert_eq!(req_r0, muse_v5_export_request_id(0, &raw_id, &raw_ck, 32_768));
        assert_ne!(req_r0, muse_v5_export_request_id(0, &raw_id, &raw_ck, 65_536));
        assert_eq!(
            resolve_muse_v5_identity_and_key(&raw_id, Some(&raw_ck), g0_r0, 4096, KvCacheDType::Fp8, false),
            (raw_id.clone(), raw_ck.clone())
        );
        assert_eq!(
            resolve_muse_v5_identity_and_key(&raw_id, Some(&raw_ck), g0_r1, 4096, KvCacheDType::Fp8, true),
            (raw_id.clone(), raw_ck.clone())
        );
        let (g1_id_r2, g1_ck_r2) = resolve_muse_v5_identity_and_key(
            &raw_id,
            Some(&raw_ck),
            g1_r2,
            4096,
            KvCacheDType::Fp8,
            false,
        );
        let (g1_id_r3, g1_ck_r3) = resolve_muse_v5_identity_and_key(
            &raw_id,
            Some(&raw_ck),
            g1_r3,
            4096,
            KvCacheDType::Fp8,
            true,
        );
        assert_eq!((g1_id_r2.as_str(), g1_ck_r2.as_str()), (g1_id_r3.as_str(), g1_ck_r3.as_str()));
        assert_ne!(g1_id_r2, raw_id);
        assert_ne!(g1_ck_r2, raw_ck);
        assert_eq!(g1_ck_r2.len(), 64);

        let hashed = coord
            .hash_pack_ordered(
                TicketId {
                    request_id: 77,
                    sequence: 1,
                },
                vec![sb0.clone(), sb1.clone(), swa_snap.clone()],
            )
            .unwrap();
        assert_eq!(hashed.len(), 3);
        assert_eq!(hashed[0].digest(), r0.sha256);
        assert_eq!(hashed[1].digest(), r1.sha256);
        assert_eq!(hashed[2].digest(), r_swa.sha256);

        drop(coord);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn muse_bounded_penalty_tracker_is_deterministic_past_1024_unique_tokens() {
        let mut tracker = MuseBoundedPenaltyTracker::new(MUSE_MAX_PENALTY_TOKENS);
        for tok in 0u32..1500u32 {
            tracker.insert(tok);
        }
        assert_eq!(tracker.len(), MUSE_MAX_PENALTY_TOKENS);
        assert!(!tracker.contains(&0));
        assert!(!tracker.contains(&475));
        assert!(tracker.contains(&476));
        // Re-inserting older token 42 promotes it to most-recent and evicts oldest (476).
        tracker.insert(42);
        assert_eq!(tracker.len(), MUSE_MAX_PENALTY_TOKENS);
        assert!(tracker.contains(&42));
        assert!(!tracker.contains(&476));
        let rec_a = tracker.recent_tokens_u32();
        let rec_b = tracker.recent_tokens_u32();
        assert_eq!(rec_a, rec_b);
        assert_eq!(rec_a.len(), MUSE_MAX_PENALTY_TOKENS);
        assert_eq!(rec_a[0], 42);
        assert_eq!(rec_a[1], 1499);
        tracker.clear();
        assert!(tracker.is_empty());
    }

    #[test]
    fn muse_c203_bounded_32mib_vision_scatter_max_images_and_chunked_prefill() {
        // 1. Bounded `<= 32 MiB` staging chunk math for `MUSE_HIDDEN_SIZE = 6656` (`13_312 B/row`):
        //    even 128_000 visual tokens (`1.63 GiB`) stream in 51 bounded `<= 32 MiB` slices!
        let h = MUSE_HIDDEN_SIZE;
        let row_bytes = h * 2;
        assert_eq!(row_bytes, 13_312);
        let chunk_rows = muse_vision_stage_chunk_rows(row_bytes, 256 * 1024 * 1024);
        assert_eq!(chunk_rows, 2520);
        let stage_bytes = chunk_rows * row_bytes;
        assert!(stage_bytes <= MUSE_VISION_STAGE_MAX_BYTES);
        assert!(((stage_bytes + 255) & !255) <= MUSE_VISION_STAGE_MAX_BYTES);
        let slices_for_128k = 128_000usize.div_ceil(chunk_rows);
        assert_eq!(slices_for_128k, 51);

        // Tight arena remaining budget (`4 MiB`) automatically shrinks staging slice to fit.
        let tight_avail = 4 * 1024 * 1024;
        let tight_rows = muse_vision_stage_chunk_rows(row_bytes, tight_avail);
        assert!(((tight_rows * row_bytes + 255) & !255) <= tight_avail);

        // 2. `max_images_per_prompt` clamp supports 1..=MAX_VISION_IMAGES (128), zero legacy 8 cap!
        let vit_64 = MuseVisionTransformer::new(
            MuseVisionConfig::muse_glimmer_1_5_default(),
            MuseVisionMode::Ephemeral,
        )
        .unwrap()
        .with_max_images(64u32.clamp(1, MAX_VISION_IMAGES))
        .unwrap();
        assert_eq!(vit_64.max_images_per_prompt(), 64);
        let vit_128 = MuseVisionTransformer::new(
            MuseVisionConfig::muse_glimmer_1_5_default(),
            MuseVisionMode::Ephemeral,
        )
        .unwrap()
        .with_max_images(256u32.clamp(1, MAX_VISION_IMAGES))
        .unwrap();
        assert_eq!(vit_128.max_images_per_prompt(), MAX_VISION_IMAGES);
        assert_eq!(0u32.clamp(1, MAX_VISION_IMAGES), 1);

        // 3. Multi-chunk prefill via `build_muse_prefill_subchunks`: image straddling chunk 0->1
        //    boundary keeps exact chunk-relative positions, and text-only tail chunk 2 skips scatter!
        let total_toks = 5000usize;
        let vis_pos: Vec<u32> = (10..110).chain(2040..2060).collect(); // 120 visual tokens
        let mut vis_embeds = vec![0u16; vis_pos.len() * h];
        for r in 0..vis_pos.len() {
            vis_embeds[r * h] = (r + 1) as u16;
        }
        let multi_chunk_plan = StepPlan {
            step_id: 101,
            sequences: vec![SequenceStep {
                seq_id: 3,
                token_ids: (0..total_toks as u32).collect(),
                context_len: total_toks as u32,
                is_prefill: true,
                is_final_prefill_chunk: true,
                swa_ring_slot: 0,
                vision_token_positions: vis_pos.clone(),
                ..Default::default()
            }],
            total_tokens: total_toks as u32,
            is_pure_decode: false,
            spec_k: 0,
            vision: Some(VisionBatch {
                num_images: 2,
                tokens_per_image: vec![100, 20],
                grid_thw: vec![[1, 10, 10], [1, 4, 5]],
                patch_embeds_f16: vis_embeds,
                deepstack_embeds: Vec::new(),
                mrope_pos_ids: [Vec::new(), Vec::new(), Vec::new()],
                mrope_position_delta: 0,
                mm_block_hashes: Vec::new(),
            }),
        };
        let chunks = build_muse_prefill_subchunks(&multi_chunk_plan, 2048, 2048);
        assert_eq!(chunks.len(), 3);
        // Chunk 0 (`0..2048`): 100 tokens `[10..110)` + 8 straddling tokens `[2040..2048)`.
        assert_eq!(chunks[0].0.sequences[0].vision_token_positions.len(), 108);
        assert_eq!(chunks[0].0.sequences[0].vision_token_positions[0], 10);
        assert_eq!(chunks[0].0.sequences[0].vision_token_positions[107], 2047);
        assert_eq!(
            chunks[0].0.vision.as_ref().unwrap().patch_embeds_f16.len(),
            108 * h
        );
        // Chunk 1 (`2048..4096`): remaining 12 straddling tokens -> chunk-relative `[0..12)`.
        assert_eq!(chunks[1].0.sequences[0].vision_token_positions.len(), 12);
        assert_eq!(chunks[1].0.sequences[0].vision_token_positions[0], 0);
        assert_eq!(chunks[1].0.sequences[0].vision_token_positions[11], 11);
        assert_eq!(
            chunks[1].0.vision.as_ref().unwrap().patch_embeds_f16[0],
            109u16
        );
        // Chunk 2 (`4096..5000`): text-only tail -> empty positions, `vision: None`, skips scatter!
        assert!(chunks[2].0.sequences[0].vision_token_positions.is_empty());
        assert!(chunks[2].0.vision.is_none());
        assert!(muse_collect_vision_scatter_ops(&chunks[2].0, &[0], 904, 0).is_empty());

        // 4. End-to-end MockCpu StaticArena bounded scatter: 3000 visual tokens (`38.09 MiB` > `32 MiB`)
        //    scattered inside a `96 MiB` StaticArena with zero `alloc_device`, peak staging `<= 32 MiB`,
        //    and bit-exact scattered rows!
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let scatter_toks = 3100usize;
        let mut arena = StaticArena::new(&rt, 96 * 1024 * 1024).unwrap();
        let d_residual = arena.alloc(scatter_toks * row_bytes).unwrap(); // 39.35 MiB
        unsafe {
            rt.memset_zero_async(d_residual.as_mut_ptr(), scatter_toks * row_bytes, &stream)
                .unwrap();
        }
        let n_vis = 3000usize; // 38.09 MiB > 32 MiB -> 2 bounded H2D slices (2520 + 480)!
        let mut positions = Vec::with_capacity(n_vis);
        for i in 0..n_vis {
            let p = if i < 1500 { 8 + i } else { 32 + i };
            positions.push(p as u32);
        }
        let mut patch_embeds_f16 = vec![0u16; n_vis * h];
        for r in 0..n_vis {
            let tag = ((r + 17) & 0xFFFF) as u16;
            patch_embeds_f16[r * h] = tag;
            patch_embeds_f16[r * h + h - 1] = tag ^ 0xA5A5;
        }
        let scatter_plan = StepPlan {
            step_id: 102,
            sequences: vec![SequenceStep {
                seq_id: 5,
                token_ids: vec![1; scatter_toks],
                context_len: scatter_toks as u32,
                is_prefill: true,
                is_final_prefill_chunk: false,
                swa_ring_slot: 0,
                vision_token_positions: positions.clone(),
                ..Default::default()
            }],
            total_tokens: scatter_toks as u32,
            is_pure_decode: false,
            spec_k: 0,
            vision: None,
        };
        let ops = muse_collect_vision_scatter_ops(&scatter_plan, &[0], scatter_toks, n_vis);
        assert_eq!(ops.len(), n_vis);
        let used_before = arena.used_bytes();
        unsafe {
            muse_scatter_vision_embeds_bounded(
                &rt,
                &stream,
                &mut arena,
                d_residual.as_mut_ptr(),
                &patch_embeds_f16,
                &ops,
                h,
            )
            .unwrap();
        }
        assert_eq!(arena.used_bytes(), used_before);
        assert!(arena.peak_used_bytes() - used_before <= MUSE_VISION_STAGE_MAX_BYTES);

        let mut host_res = vec![0u16; scatter_toks * h];
        unsafe {
            rt.memcpy_d2h_async(
                bytemuck::cast_slice_mut(&mut host_res),
                d_residual.as_ptr(),
                &stream,
            )
            .unwrap();
        }
        assert_eq!(host_res[0], 0);
        assert_eq!(host_res[1515 * h], 0);
        for check_r in [0usize, 1499, 1500, 2519, 2520, 2999] {
            let dst = positions[check_r] as usize;
            let tag = ((check_r + 17) & 0xFFFF) as u16;
            assert_eq!(host_res[dst * h], tag);
            assert_eq!(host_res[dst * h + h - 1], tag ^ 0xA5A5);
        }
    }
}
