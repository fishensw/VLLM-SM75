//! CPU-only environment policy parsing and Qwen4 prefill/MoE/QSA/GDN dispatch decisions.
//! No CUDA runtime or device memory access lives in this module.

use super::{DEFAULT_QSA_BQ2_MIN_VIS, QWEN4_POOL3_CKPT_STATE_SLOT_BIAS};
use sm75_aot_sys::{SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED, SM75_MOE_PREFILL_ACCUM_FP32_EXACT};
use sm75_core::KvCacheDType;
use sm75_cuda::p2p::{P2pDmaMode, PrefillArRoute};
use sm75_kvcache::sha256_hex;
use std::sync::OnceLock;

/// Policy parsed from `SM75_PREFILL_PINGPONG=auto|1|0` (default `auto`: enabled on
/// `HostPinnedPipe` Prefill with `total_tokens >= 1024`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PrefillPingPongMode {
    Auto,
    Enabled,
    Disabled,
}

pub(super) fn env_prefill_pingpong_mode() -> PrefillPingPongMode {
    match std::env::var("SM75_PREFILL_PINGPONG")
        .ok()
        .as_deref()
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("0" | "false" | "no" | "off" | "disabled") => PrefillPingPongMode::Disabled,
        Some("1" | "true" | "yes" | "on" | "enabled") => PrefillPingPongMode::Enabled,
        _ => PrefillPingPongMode::Auto,
    }
}

/// Opt-in toggle for Host-Pinned Copy-Engine DCP (`SM75_HOST_PINNED_DCP=1`, default `false`
/// because `dcp_direct_a2a` beats 419 MB FP32 D2H+H2D on 10K+ QSA prefill).
#[inline]
pub(super) fn env_host_pinned_dcp_enabled() -> bool {
    matches!(
        std::env::var("SM75_HOST_PINNED_DCP")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

/// Contract C-106 v0.2.2.0 QSA 128K-1M Sparse Prefill + Causal Indexer + FP16 DCP2 toggle
/// (`SM75_QSA_PREFILL_V0220=1`, default ON).
#[inline]
pub(super) fn env_qsa_prefill_v0220_enabled() -> bool {
    !matches!(
        std::env::var("SM75_QSA_PREFILL_V0220")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("0" | "false" | "no" | "off" | "disabled")
    )
}

/// Contract C-106 v0.2.2.0 HC Prefill INT8 IMMA 2-stage kernel toggle
/// (`SM75_PREFILL_HC_IMMA=1`, default ON for `M > 8 && !in_cuda_graph`).
#[inline]
pub(super) fn env_prefill_hc_imma_enabled() -> bool {
    !matches!(
        std::env::var("SM75_PREFILL_HC_IMMA")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("0" | "false" | "no" | "off" | "disabled")
    )
}

/// Contract C-106 v0.2.2.0 Coarse Lossless SP4-HC policy (`SM75_PREFILL_HC_SP=auto|1|0`,
/// default `auto`: enabled for `T >= 1536` with non-blocking `submit_reduce_scatter_coarse` /
/// `submit_allgather_coarse` or BAR1-canary `p2p_push_*4_fp16`; `0` cleanly falls back to
/// proven 2-MB Full AR Ping-Pong for Gate 3 A/B comparison).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PrefillHcSpMode {
    Auto,
    Enabled,
    Disabled,
}

#[inline]
pub(super) fn env_prefill_hc_sp_mode() -> PrefillHcSpMode {
    match std::env::var("SM75_PREFILL_HC_SP")
        .ok()
        .as_deref()
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("0" | "false" | "no" | "off" | "disabled") => PrefillHcSpMode::Disabled,
        Some("1" | "true" | "yes" | "on" | "enabled") => PrefillHcSpMode::Enabled,
        _ => PrefillHcSpMode::Auto,
    }
}

/// Separate gate for the experimental posted-write SP4 collectives. The
/// default preserves existing routing; sites with a problematic PCIe fabric
/// can disable only this transport and keep the lossless C-202 path.
pub(super) fn prefill_push_sp4_enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off" | "disabled"))
}

#[cfg(test)]
#[test]
fn sp4_transport_gate_selects_only_ready_routes() {
    assert!(prefill_push_sp4_enabled(None));
    assert!(!prefill_push_sp4_enabled(Some("0")));
    assert!(!prefill_push_sp4_enabled(Some(" off ")));
    assert!(prefill_push_sp4_enabled(Some("1")));
    assert!(!can_plan_hc_sp4(true, false, false));
    assert!(can_plan_hc_sp4(true, false, true));
    assert!(can_plan_hc_sp4(true, true, false));
    assert!(!can_plan_hc_sp4(false, true, true));
}

// Experimental diagnostic: keep W8A8 quantization but make the skinny HC
// projections use the non-Stream-K reduction order. This targets the first
// observed row divergence before layer-0 sequence mixing. Graph/decode unchanged.
pub(super) fn hc_prefill_stream_k_allowed(no_stream_k: bool, in_cuda_graph: bool, tokens: usize) -> bool {
    !no_stream_k || in_cuda_graph || tokens <= 8
}

// Experimental localization of the remaining layer-0 MoE drift: only
// disable Stream-K on shared expert dense projections for eager prefill.
pub(super) fn shared_prefill_stream_k_allowed(disable: bool, in_cuda_graph: bool, has_prefill: bool, tokens: usize) -> bool {
    !disable || in_cuda_graph || !has_prefill || tokens <= 8
}

pub(super) fn env_qwen4_shared_no_stream_k() -> bool {
    std::env::var("SM75_QWEN4_SHARED_NO_STREAM_K").ok().is_some_and(|v|
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

#[cfg(test)]
#[test]
fn shared_no_stream_k_only_eager_prefill() {
    assert!(shared_prefill_stream_k_allowed(false, false, true, 65));
    assert!(!shared_prefill_stream_k_allowed(true, false, true, 65));
    assert!(shared_prefill_stream_k_allowed(true, true, true, 65));
    assert!(shared_prefill_stream_k_allowed(true, false, false, 65));
    assert!(shared_prefill_stream_k_allowed(true, false, true, 8));
}

pub(super) fn env_qwen4_hc_no_stream_k() -> bool {
    std::env::var("SM75_QWEN4_HC_NO_STREAM_K").ok().is_some_and(|v|
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

#[cfg(test)]
#[test]
fn hc_no_stream_k_is_only_eager_prefill() {
    assert!(hc_prefill_stream_k_allowed(false, false, 65));
    assert!(!hc_prefill_stream_k_allowed(true, false, 54));
    assert!(!hc_prefill_stream_k_allowed(true, false, 65));
    assert!(hc_prefill_stream_k_allowed(true, true, 65));
    assert!(hc_prefill_stream_k_allowed(true, false, 8));
}

pub(super) fn env_prefill_push_sp4_enabled() -> bool {
    prefill_push_sp4_enabled(std::env::var("SM75_PREFILL_PUSH_SP4").ok().as_deref())
}

pub(super) fn env_sp4_trace_enabled() -> bool {
    std::env::var("SM75_SP4_TRACE").ok().is_some_and(|v|
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

pub(super) fn can_plan_hc_sp4(requested: bool, coarse_host_ready: bool, push_ready: bool) -> bool {
    requested && (coarse_host_ready || push_ready)
}

/// Resolve `SM75_PREFILL_HC_SP` topology policy:
/// - Explicit `"1"|"true"|"on"` -> `true` (3-MB SP4-HC)
/// - Explicit `"0"|"false"|"off"` -> `false` (2-MB Full AR Ping-Pong)
/// - Default `"auto"` -> `switch_full_mesh` (`false` on non-switch Xeon PHB/NODE where 2-MB
///   Full AR wins by +8.9% across 8K-131K; `true` on PCIe-switch full-mesh via `p2p_push_*4_fp16`!).
#[inline]
pub(super) fn resolve_prefill_hc_sp_enabled_with_mode(
    mode: PrefillHcSpMode,
    switch_full_mesh: bool,
) -> bool {
    match mode {
        PrefillHcSpMode::Enabled => true,
        PrefillHcSpMode::Disabled => false,
        PrefillHcSpMode::Auto => switch_full_mesh,
    }
}

#[inline]
pub(super) fn resolve_prefill_hc_sp_enabled(switch_full_mesh: bool) -> bool {
    resolve_prefill_hc_sp_enabled_with_mode(env_prefill_hc_sp_mode(), switch_full_mesh)
}

/// Contract C-106 Chunk-12288 & Compact SP4 Arena policy (`SM75_PREFILL_CHUNK_12K=auto|1|0`,
/// default `auto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PrefillChunk12kMode {
    Auto,
    Enabled,
    Disabled,
}

#[inline]
pub(super) fn parse_prefill_chunk_12k_mode_str(raw: &str) -> PrefillChunk12kMode {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "no" | "off" | "disabled" => PrefillChunk12kMode::Disabled,
        "1" | "true" | "yes" | "on" | "enabled" => PrefillChunk12kMode::Enabled,
        _ => PrefillChunk12kMode::Auto,
    }
}

#[inline]
pub(super) fn env_prefill_chunk_12k_mode() -> PrefillChunk12kMode {
    std::env::var("SM75_PREFILL_CHUNK_12K")
        .ok()
        .as_deref()
        .map(parse_prefill_chunk_12k_mode_str)
        .unwrap_or(PrefillChunk12kMode::Auto)
}

/// Resolve Chunk-12288 & Compact SP4 policy honoring CLI/config `prefill_chunk_12k_mode` FIRST
/// (`"0"` -> off, `"1"` -> on, `"auto"` -> check `SM75_PREFILL_CHUNK_12K` env, then auto-enable
/// on `tp >= 4`).
#[inline]
pub(super) fn resolve_prefill_chunk_12k_enabled_with_env(
    config_mode: &str,
    env_mode: PrefillChunk12kMode,
    tp: usize,
) -> bool {
    match parse_prefill_chunk_12k_mode_str(config_mode) {
        PrefillChunk12kMode::Disabled => false,
        PrefillChunk12kMode::Enabled => true,
        PrefillChunk12kMode::Auto => match env_mode {
            PrefillChunk12kMode::Disabled => false,
            PrefillChunk12kMode::Enabled => true,
            PrefillChunk12kMode::Auto => tp >= 4,
        },
    }
}

#[inline]
pub(super) fn resolve_prefill_chunk_12k_enabled(config_mode: &str, tp: usize) -> bool {
    resolve_prefill_chunk_12k_enabled_with_env(config_mode, env_prefill_chunk_12k_mode(), tp)
}

/// Derive `(identity, checkpoint_key)` for a Qwen4 rank's TP/DCP shard and KV dtype
/// (independent of `is_on_grid`, so `export_ssd_v5_checkpoint` and `restore_ssd_v5_checkpoint`
/// address the exact same per-rank shard without TP collisions).
/// - `rank == 0`: uses `(identity_key, checkpoint_key)` directly so `island.rs::try_restore_ssd_v5_for_request`
///   matches `store.list_checkpoints(Some(identity_key), None, max_len, "prefix")` 100% verbatim.
/// - `rank > 0`: uses deterministic 64-hex SHA-256 rank-scoped `(rank_identity, rank_key)`.
pub(super) fn qwen4_v5_rank_scoped_keys(
    identity_key: &str,
    checkpoint_key: &str,
    rank: usize,
    tp: usize,
    dcp: usize,
    kv_dtype: KvCacheDType,
) -> (String, String) {
    if rank == 0 {
        return (identity_key.to_string(), checkpoint_key.to_string());
    }
    let rank_identity = sha256_hex(
        format!("qwen4_full:v5:id:{identity_key}:r{rank}:tp{tp}:dcp{dcp}:kv={kv_dtype:?}")
            .as_bytes(),
    );
    let rank_key = sha256_hex(
        format!(
            "qwen4_full:v5:ckpt:{identity_key}:{checkpoint_key}:r{rank}:tp{tp}:dcp{dcp}:kv={kv_dtype:?}"
        )
        .as_bytes(),
    );
    (rank_identity, rank_key)
}

/// Group contiguous physical block IDs inside a super-blob chunk into
/// `(chunk_rel_idx, phys_start_bid, run_len)` runs so GPU DMA transfers entire contiguous runs
/// in 1 pinned `cudaMemcpyAsync` per layer (20 DMAs per 64-block super-blob instead of 1,280!).
pub(super) fn qwen4_v5_contiguous_block_runs(blocks: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < blocks.len() {
        let start = blocks[i];
        let mut len = 1usize;
        while i + len < blocks.len() && blocks[i + len] == start + len {
            len += 1;
        }
        runs.push((i, start, len));
        i += len;
    }
    runs
}

/// Group valid (`0 <= bid < num_kv_blocks`) contiguous physical block IDs into
/// `(chunk_rel_idx, phys_start_bid, run_len)` runs, skipping any negative/out-of-range block IDs
/// without shifting subsequent blocks' `chunk_rel_idx` offsets inside the super-blob.
pub(super) fn qwen4_v5_contiguous_valid_block_runs(
    block_ids: &[i32],
    num_kv_blocks: u64,
) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < block_ids.len() {
        let bid_i32 = block_ids[i];
        if bid_i32 < 0 || (bid_i32 as u64) >= num_kv_blocks {
            i += 1;
            continue;
        }
        let start = bid_i32 as usize;
        let mut len = 1usize;
        while i + len < block_ids.len() {
            let next_i32 = block_ids[i + len];
            if next_i32 >= 0
                && (next_i32 as u64) < num_kv_blocks
                && (next_i32 as usize) == start + len
            {
                len += 1;
            } else {
                break;
            }
        }
        runs.push((i, start, len));
        i += len;
    }
    runs
}

/// Opt-in diagnostic mode selects ordered token/top-k FP32 MoE reduction and
/// disables alternate fused/skinny/Stream-K routed expert paths. It does not
/// promise bitwise determinism for unrelated attention, dense GEMMs or TP collectives.
#[inline]
pub(super) fn parse_deterministic_moe_enabled(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "true" | "on" | "yes")
    )
}

#[inline]
pub(super) fn env_deterministic_moe_enabled() -> bool {
    parse_deterministic_moe_enabled(std::env::var("SM75_DETERMINISTIC_MOE").ok().as_deref())
}

/// The diagnostic path admits every possible local route, so an atomic
/// expert cursor can permute compact rows but cannot change route admission.
#[inline]
pub(super) fn moe_compact_capacity(routes: usize, ep: usize, allowance: usize, deterministic: bool) -> usize {
    if deterministic || routes <= 4096 {
        routes
    } else {
        ((routes / ep) * 2 + allowance).min(routes)
    }
}

/// Contract C-106 3-Stage Fused MoE Prefill toggle (`SM75_MOE_PREFILL_FUSED=1`, default ON).
#[inline]
pub(super) fn env_moe_prefill_fused_enabled() -> bool {
    !matches!(
        std::env::var("SM75_MOE_PREFILL_FUSED")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("0" | "false" | "no" | "off" | "disabled")
    )
}

/// Contract C-106 Fused MoE Prefill accumulator mode (`SM75_MOE_PREFILL_ACCUM=fp32|fp16_prescaled`,
/// default `fp32` = `SM75_MOE_PREFILL_ACCUM_FP32_EXACT` per lossless precision invariant!).
#[inline]
pub(super) fn parse_moe_prefill_accum_mode(raw: Option<&str>) -> i32 {
    match raw
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("fp16_prescaled" | "fp16" | "1") => SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED,
        _ => SM75_MOE_PREFILL_ACCUM_FP32_EXACT,
    }
}

#[inline]
pub(super) fn env_moe_prefill_accum_mode() -> i32 {
    let raw = std::env::var("SM75_MOE_PREFILL_ACCUM").ok();
    parse_moe_prefill_accum_mode(raw.as_deref())
}

/// Contract C-401: Decode `T1A-H3`'s negative Pool 3 checkpoint sentinel (`state_slot <= -2` ->
/// `ckpt_slot = (-2 - state_slot) as usize`); returns `None` for live slots (`>= 0`) and `-1`.
#[inline]
pub(super) fn decode_pool3_ckpt_state_slot(state_slot: i32) -> Option<usize> {
    if state_slot <= QWEN4_POOL3_CKPT_STATE_SLOT_BIAS {
        let cs = (QWEN4_POOL3_CKPT_STATE_SLOT_BIAS as i64) - (state_slot as i64);
        usize::try_from(cs).ok()
    } else {
        None
    }
}

/// Pure parser for `SM75_LOCAL_INDEX_QK` (Contract C-402: default ON; `0|false|no|off|disabled`
/// opts back into legacy TP4-split + AllGather for Wave 3 A/B comparison).
#[inline]
pub(super) fn parse_local_index_qk_env(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("0" | "false" | "no" | "off" | "disabled")
    )
}

#[inline]
pub(super) fn env_local_index_qk_enabled() -> bool {
    parse_local_index_qk_env(std::env::var("SM75_LOCAL_INDEX_QK").ok().as_deref())
}

/// Pure parser for `SM75_QSA_BQ2_MIN_VIS` (Contract C-403: default `0` = opt-in disabled so
/// 16K..131K stay on faster `Bq=4` on 56-SM Turing; set an explicit positive integer such as
/// `SM75_QSA_BQ2_MIN_VIS=12288` to enable adaptive `Bq=2`).
#[inline]
pub(super) fn parse_qsa_bq2_min_vis(raw: Option<&str>) -> Option<i32> {
    let default_opt = if DEFAULT_QSA_BQ2_MIN_VIS > 0 {
        Some(DEFAULT_QSA_BQ2_MIN_VIS)
    } else {
        None
    };
    match raw.map(str::trim) {
        None | Some("") => default_opt,
        Some(s) => {
            let lower = s.to_ascii_lowercase();
            if matches!(lower.as_str(), "0" | "false" | "no" | "off" | "disabled") {
                return None;
            }
            match lower.parse::<i32>() {
                Ok(v) if v <= 0 => None,
                Ok(v) => Some(v),
                Err(_) => default_opt,
            }
        }
    }
}

#[inline]
pub(super) fn env_qsa_bq2_min_vis() -> Option<i32> {
    parse_qsa_bq2_min_vis(std::env::var("SM75_QSA_BQ2_MIN_VIS").ok().as_deref())
}

/// Contract C-403: 2-CTA/SM lossless `FP32_EXACT` NVFP4 MoE Prefill policy
/// (`SM75_MOE_NVFP4_2CTA_FP32=auto|1|0`, default `auto`: enable when `num_tokens >= 64` and
/// `avg_tok_per_expert <= 160`, i.e. `num_tokens <= 5120` for 256 experts / top-8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MoeNvfp42CtaMode {
    Auto,
    Enabled,
    Disabled,
}

#[inline]
pub(super) fn parse_moe_nvfp4_2cta_mode(raw: Option<&str>) -> MoeNvfp42CtaMode {
    match raw
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("0" | "false" | "no" | "off" | "disabled") => MoeNvfp42CtaMode::Disabled,
        Some("1" | "true" | "yes" | "on" | "enabled" | "force") => MoeNvfp42CtaMode::Enabled,
        _ => MoeNvfp42CtaMode::Auto,
    }
}

#[inline]
pub(super) fn env_moe_nvfp4_2cta_mode() -> MoeNvfp42CtaMode {
    parse_moe_nvfp4_2cta_mode(std::env::var("SM75_MOE_NVFP4_2CTA_FP32").ok().as_deref())
}

#[inline]
pub(super) fn should_use_moe_nvfp4_2cta_fp32(
    mode: MoeNvfp42CtaMode,
    has_kernel: bool,
    accum_mode: i32,
    num_tokens: usize,
    top_k: usize,
    total_experts: usize,
) -> bool {
    if !has_kernel || accum_mode != SM75_MOE_PREFILL_ACCUM_FP32_EXACT || num_tokens == 0 {
        return false;
    }
    match mode {
        MoeNvfp42CtaMode::Disabled => false,
        MoeNvfp42CtaMode::Enabled => true,
        MoeNvfp42CtaMode::Auto => {
            num_tokens >= 64
                && num_tokens.saturating_mul(top_k.max(1))
                    <= 160usize.saturating_mul(total_experts.max(1))
        }
    }
}

/// Contract C-106 Dual-FP16 Persistent Weight Cache policy (`SM75_DUAL_FP16_CACHE=auto|1|0`).
/// Under `auto`, enabled ONLY when GPU free VRAM >= 7680 MiB (boosts NVFP4 dense projections
/// while automatically skipping tight-VRAM FP8 to protect >= 1M KV capacity!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DualFp16CacheMode {
    Auto,
    Enabled,
    Disabled,
}

pub(super) const DUAL_FP16_CACHE_AUTO_MIN_FREE_BYTES: usize = 7680 * 1024 * 1024;

#[inline]
pub(super) fn env_dual_fp16_cache_mode() -> DualFp16CacheMode {
    match std::env::var("SM75_DUAL_FP16_CACHE")
        .ok()
        .as_deref()
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("0" | "false" | "no" | "off" | "disabled") => DualFp16CacheMode::Disabled,
        Some("1" | "true" | "yes" | "on" | "enabled") => DualFp16CacheMode::Enabled,
        _ => DualFp16CacheMode::Auto,
    }
}

#[inline]
pub(super) fn should_enable_dual_fp16_cache(mode: DualFp16CacheMode, free_vram_bytes: usize) -> bool {
    match mode {
        DualFp16CacheMode::Enabled => true,
        DualFp16CacheMode::Disabled => false,
        DualFp16CacheMode::Auto => free_vram_bytes >= DUAL_FP16_CACHE_AUTO_MIN_FREE_BYTES,
    }
}

/// Contract C-106 Fused GDN Conv1D + Split + L2Norm Prefill toggle (`SM75_GDN_FUSED_CONV_L2=1`, default ON).
#[inline]
pub(super) fn env_gdn_fused_conv_l2_enabled() -> bool {
    !matches!(
        std::env::var("SM75_GDN_FUSED_CONV_L2")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("0" | "false" | "no" | "off" | "disabled")
    )
}

/// Contract C-201.2 GDN 2-CTA/SM Fused WY Prefill toggle (`SM75_GDN_WY_2CTA=1`, default ON).
#[inline]
pub(super) fn env_gdn_wy_2cta_enabled() -> bool {
    !matches!(
        std::env::var("SM75_GDN_WY_2CTA")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("0" | "false" | "no" | "off" | "disabled")
    )
}

/// Pure parser for `SM75_DENSE_INT8_FUSED_PREFILL` (default OFF; opt-in via `1|true|yes|on|enabled`).
/// Empirically on 4xT10, FP16 WMMA dequant (65 TFLOPS) trails cublasLt INT8 TC (130 TOPS) by
/// ~89 ms / 12K tokens across GDN/QSA dense projections, so default remains cublasLt INT8 TC.
#[inline]
pub(super) fn parse_dense_int8_fused_prefill_env(val: Option<&str>) -> bool {
    matches!(
        val.map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("1" | "true" | "yes" | "on" | "enabled")
    )
}

/// Contract C-201.3 Fused Dense Prefill INT8-g128 -> FP16 GEMM toggle
/// (`SM75_DENSE_INT8_FUSED_PREFILL=1`, default OFF / opt-in; strictly gated on
/// `!in_cuda_graph && has_prefill`).
#[inline]
pub(super) fn env_dense_int8_fused_prefill_enabled() -> bool {
    parse_dense_int8_fused_prefill_env(std::env::var("SM75_DENSE_INT8_FUSED_PREFILL").ok().as_deref())
}

// Prefer device-only traffic on verified TP4 meshes, including dual-root hosts.
pub(super) fn prefer_direct_prefill(
    requested: PrefillArRoute,
    tp: usize,
    all_pairs: bool,
    ce_ready: bool,
) -> PrefillArRoute {
    if requested == PrefillArRoute::Auto && tp == 4 && all_pairs && ce_ready {
        PrefillArRoute::DirectP2pButterfly
    } else {
        requested
    }
}

/// Contract C-202 empirical topology gate for 2-MB C-202 Prefill AllReduce backends:
/// - Explicit `SM75_PREFILL_AR_ROUTE=direct_p2p|hier_p2p|host_pinned_async` activates C-202
///   whenever `tp in {2, 4, 8}` and `p2p_dma_mode != Disabled`.
/// - `PrefillArRoute::Auto` activates C-202 probing ONLY on PCIe Switch full-mesh hosts
///   (`switch_full_mesh == true`). On non-Switch hosts (`!switch_full_mesh`), returns `false`
///   so 2-MB Ping-Pong retains the proven 16-chunk pipelined `HostPinnedAllReduceState`
///   (`D2H<->AVX2<->H2D` streaming overlap).
#[inline]
pub(super) fn should_enable_c202_prefill_ar(
    tp: usize,
    p2p_dma_mode: P2pDmaMode,
    requested_route: PrefillArRoute,
    switch_full_mesh: bool,
) -> bool {
    tp > 1
        && matches!(tp, 2 | 4 | 8)
        && !matches!(p2p_dma_mode, P2pDmaMode::Disabled)
        && (switch_full_mesh || requested_route != PrefillArRoute::Auto)
}

/// Compute causal-area-balanced TP row split bounds (`len == tp + 1`, 16-row aligned):
/// `cut(r) = round(sqrt(p^2 + (r+1)/tp * total_work) - p)` where `total_work = (p + rows)^2 - p^2`.
/// Equalizes causal trapezoid attention/indexer FLOPs across all `tp` GPUs (e.g. 4x balanced at 4K-1M).
pub(super) fn compute_causal_area_tp_row_bounds(
    score_rows: usize,
    prefix_len: usize,
    tp: usize,
) -> Vec<usize> {
    let tp_n = tp.max(1);
    let mut bounds = vec![0usize; tp_n + 1];
    bounds[tp_n] = score_rows;
    if score_rows == 0 || tp_n == 1 {
        return bounds;
    }
    let p_f = prefix_len as f64;
    let rows_f = score_rows as f64;
    let total_work = (p_f + rows_f) * (p_f + rows_f) - p_f * p_f;
    let mut prev = 0usize;
    for r in 0..(tp_n - 1) {
        let frac = ((r + 1) as f64) / (tp_n as f64);
        let raw_cut = (p_f * p_f + frac * total_work).sqrt() - p_f;
        let rounded = raw_cut.round().max(0.0) as usize;
        // Align to 16 rows (matching QSA indexer TQ=16 tile) while preserving monotonic bounds.
        let aligned = ((rounded + 8) / 16) * 16;
        let clamped = aligned.clamp(prev, score_rows);
        bounds[r + 1] = clamped;
        prev = clamped;
    }
    bounds
}

/// Opt-in fused Prefill `hc_up_gate_mix_gemv_w8a16(..., split_k = -1)` toggle
/// (`SM75_PREFILL_HC_UP_FUSED=1` enables for A/B; default `false` because Humming INT8 2x IMMA
/// `w_up` + `hc_gate_mix_fp16` is ~20 ms faster per 5120-tok chunk than W8A16 FP16 `m16n8k8`).
#[inline]
pub(super) fn env_prefill_hc_up_fused() -> bool {
    matches!(
        std::env::var("SM75_PREFILL_HC_UP_FUSED")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

/// Optional A/B override for QSA Prefill union group size when `max_vis > 6144`
/// (`SM75_QSA_PREFILL_UNION_LONG_G=1|2|4`, default `1` = `qsa_paged_wmma` packing all 8 DCP Q
/// heads into 1 CTA with zero union explosion!).
#[inline]
pub(super) fn env_qsa_prefill_union_long_g() -> i32 {
    std::env::var("SM75_QSA_PREFILL_UNION_LONG_G")
        .ok()
        .and_then(|v| v.trim().parse::<i32>().ok())
        .filter(|&g| (1..=8).contains(&g))
        .unwrap_or(1)
}

/// Maximum visible context length for 8-query QSA union-page Prefill attention (`group = 8`).
/// Above `6144`, scattered top-512 pages across queries explode union size (2-head CTA union is
/// 4x slower than 8-head `qsa_paged_wmma` on 10K-15K); defaulting to `group = 1` keeps 10K+ fast!
pub(super) const QSA_PREFILL_UNION_M8_MAX_VIS: i32 = 6144;

#[inline]
pub(super) fn select_qsa_prefill_union_group(max_vis: i32, rows: i32, long_g_override: i32) -> i32 {
    if rows < 2 {
        return 1;
    }
    if max_vis <= QSA_PREFILL_UNION_M8_MAX_VIS {
        rows.min(8)
    } else if (2..=8).contains(&long_g_override) {
        rows.min(long_g_override)
    } else {
        1
    }
}
