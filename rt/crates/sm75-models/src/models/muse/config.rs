//! Configuration, canonical constants, TP sharding layout, workspace sizing,
//! Split-KV / ping-pong prefill planning, and PR #23 Radix SWA slot resolution
//! for `Muse-Glimmer-1.5-30B-NVFP4` (Contract C-006).

use crate::common::cache_state::compute_rank_kv_dma_offset;
use crate::common::vision_mrope::VISION_STAGE_MAX_BYTES;
use crate::common::weights::f32_to_fp8_e4m3fn;
use sm75_aot_sys::types::{SM75_FA2_D128_MAX_SPLITS_56SM, SM75_FA2_D128_NVFP4_ROW_BYTES};
use sm75_core::{
    KvCacheDType, ParallelTopology, Result, Sm75Config, Sm75Error, StepPlan, VisionBatch,
    MAX_MUSE_RADIX_SLOTS, MUSE_SWA_RING_CAP,
};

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
/// for `T = 17..=32`, and `28` for `T = 33..=64` with zero wave-2 tail on 56-SM T10).
pub const MUSE_FA2_DECODE_SCRATCH_TOKEN_SPLITS: usize = MUSE_MAX_DECODE_GRAPH_TOKENS * 28;
/// Context length threshold above which Global NoPE layers step up from 1-wave (`num_sms`)
/// to 2-wave (`min(128, 2 * num_sms)`) Split-KV decode (`112` splits on 56-SM T10).
pub const MUSE_LONG_CTX_SPLIT_THRESHOLD: usize = 8192;
pub(crate) const MUSE_STOCHASTIC_EXTRACT_K: usize = 256;
pub(crate) const MUSE_PACK_META_ENTRY: &str = "muse.pack.meta.json";
pub(crate) const MUSE_MIN_KV_RESERVE_BYTES: usize = 256 * 1024 * 1024;
/// Default single prefill chunk ceiling (`<= MUSE_SWA_WINDOW = 2048 <= MUSE_SWA_RING_CAP = 2064`).
pub const MUSE_DEFAULT_PREFILL_CHUNK_TOKENS: usize = MUSE_SWA_WINDOW;
pub(crate) const MUSE_ARENA_MIN_BYTES: usize = 128 * 1024 * 1024;
pub(crate) const MUSE_ARENA_AUTO_MIN_BYTES: usize = 256 * 1024 * 1024;
pub(crate) const MUSE_ARENA_AUTO_MAX_BYTES: usize = 384 * 1024 * 1024;
pub(crate) const MUSE_ARENA_HARD_MAX_BYTES: usize = 1024 * 1024 * 1024;
pub(crate) const MUSE_ARENA_HEADROOM_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const MUSE_EXACT_LM_HEAD_MAX_CHUNK_ROWS: usize = 64;
/// Maximum unique recent tokens tracked per sequence for deterministic repetition penalty.
pub(crate) const MUSE_MAX_PENALTY_TOKENS: usize = 1024;
/// Contract C-203: Hard cap on per-slice device staging buffer for multi-image vision H2D
/// scatter (`<= 32 MiB`), eliminating the `1.63 GiB` out-of-arena OOM hazard on 64..=128 images.
pub const MUSE_VISION_STAGE_MAX_BYTES: usize = VISION_STAGE_MAX_BYTES;

/// Standardized type alias for Muse-Glimmer configuration metadata.
pub type MuseGlimmerConfig = MuseRuntimeMeta;

/* ========================================================================= */
/* 2. PR #23 Opt-In Muse Radix SWA Slot Resolution                           */
/* ========================================================================= */

/// Resolve the active Muse Radix SWA snapshot slot count (`0..=16`, PR #23), strictly
/// preferring typed `config.muse_radix_slots` / `effective_tuning.muse_radix_slots` /
/// `tuning.muse_radix_slots` and falling back to `SM75_MUSE_RADIX_SLOTS` ONLY when `0`.
#[inline]
pub fn resolve_muse_radix_slots_with_env(config: &Sm75Config, env_raw: Option<&str>) -> usize {
    let typed = if config.muse_radix_slots > 0 {
        config.muse_radix_slots
    } else if let Some(eff) = config
        .effective_tuning
        .as_ref()
        .filter(|e| e.muse_radix_slots > 0)
    {
        eff.muse_radix_slots
    } else if config.tuning.muse_radix_slots > 0 {
        config.tuning.muse_radix_slots
    } else {
        0
    };
    let cap = MAX_MUSE_RADIX_SLOTS as usize;
    if typed > 0 {
        (typed as usize).min(cap)
    } else {
        env_raw
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0)
            .min(cap)
    }
}

/// Resolve the active Muse Radix SWA snapshot slot count from `config` with `SM75_MUSE_RADIX_SLOTS`
/// fallback only when `config.muse_radix_slots == 0`.
#[inline]
pub fn resolve_muse_radix_slots(config: &Sm75Config) -> usize {
    let env_val = std::env::var("SM75_MUSE_RADIX_SLOTS").ok();
    resolve_muse_radix_slots_with_env(config, env_val.as_deref())
}

/* ========================================================================= */
/* 3. Workspace Sizing, Split-KV & Ping-Pong Prefill Helpers                 */
/* ========================================================================= */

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

/// Resolve Muse Prefill `StaticArena` capacity dynamically from `SM75_PREFILL_WS_MB` and free VRAM:
/// defaults to `[256 MiB, 384 MiB]` covering a full `<= 2048`-token chunk while strictly
/// preserving `min_kv_floor_bytes` for Pool 1B KV cache.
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
/// shapes run 100% bit-deterministic `sk=0, bm=16`).
#[inline(always)]
pub(crate) fn env_muse_humming_force_stream_k() -> bool {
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

/// Compute the `add_one_offset` bitfield for `sm75_p2p_ar_postnorm_res_prenorm_fp16`:
/// - bit 0 (`0x1`): Gemma `+1.0f` norm weight offset.
/// - bit 1 (`0x2`): Gate 3 `uint4` Posted Push + Single-Barrier Double-Buffered fast path
///   (requires `tp > 1`, `rows <= MUSE_P2P_FUSED_MAX_ROWS (16)`, and each peer staging buffer
///   holding `>= 2 * tp * MUSE_P2P_FUSED_MAX_ROWS * hidden_size` FP16 elements).
#[inline(always)]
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

/// Dynamic SM-scaled Split-KV token-split scratch budget (`64 * split_kv_waves`):
/// - 56-SM Tesla T10 (`split_kv_waves = 28`) -> exact `1792` (matches `MUSE_FA2_DECODE_SCRATCH_TOKEN_SPLITS`)
/// - 40-SM Tesla T4 (`split_kv_waves = 20`) -> `1280`
/// - 68-SM RTX 2080 Ti (`split_kv_waves = 34`) -> `2176`
/// - 72-SM Quadro RTX 6000 (`split_kv_waves = 36`) -> `2304`
#[inline(always)]
pub(crate) fn muse_fa2_decode_scratch_token_splits(split_kv_waves: usize) -> usize {
    MUSE_MAX_DECODE_GRAPH_TOKENS.saturating_mul(split_kv_waves.clamp(2, 64))
}

/// Compute batch-scaled wave-snapped Split-KV split count for SM75 Tensor-Core
/// `sm75_fa2_d128_decode_fp16` across `total_tokens` rows (`total_tokens <= 64`) within the
/// SM-scaled `64 * split_kv_waves` token-split scratch budget (`SM75_FA2_D128_MAX_SPLITS_56SM = 128`).
#[inline(always)]
pub(crate) fn muse_fa2_verify_decode_splits_with_waves(
    total_tokens: usize,
    num_sms: u32,
    long_ctx: bool,
    split_kv_waves: usize,
) -> i32 {
    let max_s = SM75_FA2_D128_MAX_SPLITS_56SM as usize;
    let t = total_tokens.max(1);
    let scratch_budget = muse_fa2_decode_scratch_token_splits(split_kv_waves);
    let budget = (scratch_budget / t).clamp(2, max_s);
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

/// Backward-compatible T10 (`split_kv_waves = 28`, `1792` token-splits) wrapper.
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn muse_fa2_verify_decode_splits(
    total_tokens: usize,
    num_sms: u32,
    long_ctx: bool,
) -> i32 {
    muse_fa2_verify_decode_splits_with_waves(total_tokens, num_sms, long_ctx, 28)
}

/// Bit-pack `(eff_splits, verify_m)` into `sm75_fa2_d128_decode_fp16`'s `max_splits` argument:
/// - `verify_m in 2..=16`: `(eff_splits & 0xFF) | ((verify_m as i32) << 8)` -> SM75 Tensor-Core
///   shared-KV multi-token causal verify kernel (reads KV 1x across all `verify_m` tokens & GQA heads).
/// - `verify_m <= 1` (or out of range): `eff_splits & 0xFF` -> standard single-token Decode.
#[inline(always)]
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
#[inline(always)]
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

#[inline(always)]
pub(crate) fn muse_compute_uniform_verify_m(plan: &StepPlan) -> usize {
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
#[inline(always)]
pub(crate) fn muse_verify_token_seq_len(pos: i32) -> i32 {
    pos.saturating_add(1).max(1)
}

/// Env toggle `SM75_PREFILL_PINGPONG` (default `true`; `"0"`/`"false"`/`"off"` disable).
#[inline]
pub(crate) fn env_prefill_pingpong() -> bool {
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
pub(crate) fn env_profile_layers() -> bool {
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
/// or `None` if `total_tokens < 512`, either half `< 128`, or a microbatch exceeds `ar_cap_elems`.
#[inline]
pub(crate) fn compute_muse_prefill_pingpong_split(
    total_tokens: usize,
    hidden_size: usize,
    ar_cap_elems: usize,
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
    if t_a.max(t_b).saturating_mul(hidden_size) > ar_cap_elems {
        return None;
    }
    Some((t_a, t_b))
}

/// Compute a clean sequence-boundary 2-microbatch Ping-Pong Prefill partition
/// `(s_split, t_a, t_b, max_q_a, max_q_b)` for `num_seqs >= 2` (e.g., `C=4` equal prompts ->
/// `s_split = 2`, 2 seqs A + 2 seqs B). Picks `s_split in 1..num_seqs` minimizing `|t_a - t_b|`
/// where both halves have `>= 128` tokens and fit within `ar_cap_elems`.
#[inline]
pub(crate) fn compute_muse_multiseq_pingpong_split(
    seq_lens: &[usize],
    hidden_size: usize,
    ar_cap_elems: usize,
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
        if t_a.max(t_b).saturating_mul(hidden_size) > ar_cap_elems {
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
/* 4. TP Sharding Layout, Runtime Hyperparams & Pure Math Helpers            */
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
/// - `lm_head` shards 64-aligned blocks (`202048 = 3157 * 64`).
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

    #[inline(always)]
    pub fn is_global_layer(&self, layer_idx: usize) -> bool {
        self.layer_is_global
            .get(layer_idx)
            .copied()
            .unwrap_or(layer_idx % 4 == 3)
    }

    #[inline(always)]
    pub fn is_swa_layer(&self, layer_idx: usize) -> bool {
        !self.is_global_layer(layer_idx)
    }

    /// Selective RoPE/NoPE invariant: SWA layers apply RoPE (`true`); Global layers are strict NoPE (`false`).
    #[inline(always)]
    pub fn layer_apply_rope(&self, layer_idx: usize) -> bool {
        self.is_swa_layer(layer_idx)
    }

    /// Sliding window left bound: `sliding_window - 1` (`2047`) for SWA layers, `-1` for Global layers.
    #[inline(always)]
    pub fn layer_window_left(&self, layer_idx: usize) -> i32 {
        if self.is_swa_layer(layer_idx) {
            (self.sliding_window.saturating_sub(1)) as i32
        } else {
            -1
        }
    }

    /// True when storing `chunk_len` tokens starting at `start_pos` directly into the physical
    /// `swa_ring_cap` (`2064`) ring cannot overwrite any live SWA KV position needed by `start_pos`.
    #[inline(always)]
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
#[inline(always)]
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

/// Exact IEEE/OCP FP32 -> FP8 E4M3FN conversion (max finite `448.0`, RNE),
/// delegating directly to `common::weights::f32_to_fp8_e4m3fn`.
#[inline(always)]
pub fn muse_f32_to_fp8_e4m3fn(val: f32) -> u8 {
    f32_to_fp8_e4m3fn(val)
}

#[inline(always)]
pub(crate) fn muse_global_kv_row_bytes(kv_dtype: KvCacheDType, head_dim: usize) -> usize {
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

#[inline(always)]
pub(crate) fn muse_compute_rank_kv_dma_offset(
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
    compute_rank_kv_dma_offset(rank, payload_per_rank, total_buf_len)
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
