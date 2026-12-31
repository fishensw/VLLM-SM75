//! Qwen4 weight representations, Safetensors sharding/quantization loaders (TP/EP/NVFP4/FP8/INT8),
//! ViT weight loader, and `Qwen4FullGpuRunner::load_from_checkpoint`.
//!
//! Shared codecs, row/col decoders, and online INT8 quantizers delegate directly to
//! `crate::common::weights::*` and `crate::common::pack_io::*`.

use super::config::{
    allocate_qwen4_int8_act_scratch, compute_kv_pool_blocks, env_dense_int8_fused_prefill_enabled,
    env_dual_fp16_cache_mode, env_host_pinned_dcp_enabled, env_local_index_qk_enabled,
    env_moe_nvfp4_2cta_mode, env_moe_prefill_fused_enabled, env_native_fp8_dense_enabled,
    env_prefill_hc_sp_mode, env_prefill_pingpong_mode, env_qsa_bq2_min_vis,
    env_qsa_prefill_v0220_enabled, env_qwen4_int8_cublaslt_enabled,
    env_split_verify_graph_enabled, f16_bits_to_f32, resolve_pool3_max_slots,
    resolve_prefill_arena_bytes_with_chunk12k, resolve_prefill_chunk_12k_enabled,
    resolve_prefill_hc_sp_enabled_with_mode, resolve_qwen4_pool3_max_host_spill_slots,
    resolve_skinny_moe_nvfp4_enabled, should_enable_dual_fp16_cache_with_min, DualFp16CacheMode,
    EagerPinnedStaging, LayerProfiler, MoeNvfp42CtaMode, NativeFp8DenseKey,
    Pool3GpuCheckpointBank, PrefillHcSpMode, PrefillPingPongMode,
    CUBLASLT_INT8_PREFILL_SCRATCH_CAP_BYTES, DEFAULT_QWEN4_POOL3_MAX_SLOTS, FP8_DENSE_GDN_OUT,
    FP8_DENSE_GDN_QKV, FP8_DENSE_GDN_QKVZ, FP8_DENSE_GDN_Z, FP8_DENSE_QSA_K, FP8_DENSE_QSA_O,
    FP8_DENSE_QSA_Q, FP8_DENSE_QSA_V, FP8_DENSE_SH_W13, FP8_DENSE_SH_W2,
    MAX_AUTO_DECODE_GRAPH_CTX, MAX_DECODE_GRAPH_TOKENS, MAX_GPU_PENALTY_LEN,
    QWEN4_DCP_DIRECT_MAX_TOKENS, QWEN4_HC_COUNT, QWEN4_HC_HIDDEN, QWEN4_HC_LOWRANK,
    QWEN4_HIDDEN_SIZE, QWEN4_NUM_LAYERS, QWEN4_PLE_LAYER_IDX, QWEN4_PLE_STATE_LEN,
    QWEN4_QSA_COMPRESS_RATIO, QWEN4_QSA_PAGE_SIZE, QWEN4_QSA_RING_CAP, QWEN4_ROUTER_SG_PADDED_N,
};
use super::decode_graph::DecodeGraphIO;
use super::forward::Qwen4FullGpuRunner;
use super::pack::{
    prepare_qwen4_mtp_sidecar_commit_plan, prepare_qwen4_pack_commit_plan,
    try_hydrate_qwen4_from_pack, try_hydrate_qwen4_mtp_sidecar,
};
use crate::common::comm::{
    init_c202_aot_symbols, should_enable_unified_prefill_ar, Dcp2Fp16Stage, PrefillAr2MbBackend,
    PrefillP2pState, UnifiedDcpStage,
};
use crate::common::gdn::{env_gdn_wy_2cta_enabled, GdnRecurrentPool};
use crate::common::gemm::{
    env_int8_decode_w8a8, Fp8HalfRing, FusedSplit2Table, FusedSplit3Table,
};
use crate::common::pack_io::{build_unified_pack_layout_flags, compute_model_pack_abi_u32};
use crate::common::profiler::PrefillStageProfiler;
use crate::common::sampling::BoundedPenaltyTracker;
use crate::common::weights::{
    build_fp8_e4m3_to_f16_lut, decode_cols_f16, decode_cols_host, decode_rows_f16,
    decode_rows_host, fuse_nvfp4_w13_scales, is_qwen4_cublaslt_dense_proj, load_full_f16,
    quantize_and_upload_dense_weight, quantize_and_upload_dense_weight_with_cublaslt_filter,
    quantize_and_upload_lm_head_weight, read_fp8_scale_info, read_scalar_f32,
    read_scalar_f32_with_prefetch, upload_bytes, upload_f16, upload_f32, DeferredSyncDrop,
    DenseLinearWeight, Int8QuantSummary, SlicedWeightHost,
};
use crate::context::{DcpDirectWorkspace, ModelExecutionContext, TpSyncState};
use crate::spec::{Qwen4DFlash2GpuDrafter, Qwen4SpecDrafterGpu};
use crate::ModelLoadTiming;
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;
use sm75_aot_sys::{
    Sm75AotLibrary, Sm75HummingGemmKind, Sm75HummingRepackArgs, Sm75HummingWeightDType,
    SM75_P2P_UVA_CANARY_DEFAULT_PATTERN,
};
use sm75_core::config::{MoePrefillAccumMode, PrefillArDType, QsaIndexerDType, QuantScheme};
use sm75_core::tuning::{resolve_moe_prefill_accum, DebugOverrides};
use sm75_core::{DenseQuantMode, LmHeadQuantMode, Result, Sm75Error, SpecMode};
use sm75_cuda::p2p::{
    has_intra_pair_p2p, has_pcie_switch_full_mesh, has_pcie_switch_pairs,
    probe_best_prefill_ar_route_policy, select_prefill_fp16_ar_route_with_policy,
    Dcp2PeerCeStage, HostPinnedAllReduceState, HostPinnedDcpState, P2pDmaMode,
    PrefillArRoutePolicy, PrefillCollectiveRoute, PREFILL_FP16_P2P_MIN_ELEMS,
};
use sm75_cuda::{CudaBackend, CudaRuntime, CudaStream, DeviceBuffer, StaticArena};
use sm75_loader::cache::{is_pure_fp16_quant, PACK_WEIGHT_LAYOUT_VERSION};
use sm75_loader::model_pack::{
    compute_model_pack_key, pack_async_commit_from_env, pack_cache_miss_status, ModelPackHydrator,
    ModelPackSpec, PackCacheMode,
};
use sm75_loader::{
    bf16_bits_to_f32, concat_int8_expert_banks_along_n, dequant_fp8_block_to_f16_bits,
    f32_to_f16_bits_clamped, host_malloc_trim, prefetch_budget_gb_to_bytes,
    quantize_fp8_expert_bank_to_int8_g128_flat, resolve_fp8_scale_block_dims,
    should_never_quantize_tensor, transform_humming_nvfp4_weight_scale, BoundedLayerRawPrefetch,
    CheckpointKind, Fp8ExpertSource, PrefetchedLayerRaw, RealCheckpointInspector, SafeDType,
    StreamingLoadBudget, INT8_GROUP_SIZE,
};
use sm75_vision::{
    Qwen3VisionTransformer, VisionEmbedCache, VisionHostWeights, VisionLayerHostWeights,
    VisionMergerHostWeights, VisionResidencyMode, VisionWeightKeys, DEFAULT_VIT_ARENA_BYTES,
};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicU64};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Canonical alias for Qwen4 per-layer GPU weights.
#[allow(dead_code)]
pub(super) type Qwen4LayerWeights = LayerWeights;

pub(super) enum HcWeightRepr {
    /// `--dense-quant fp16` exact fused layout: contiguous `[w_down (256, 8192); optional w_inj (4, 8192)]`
    /// keeping the 2-kernel fused `hc_down_inj_silu_gemv_fp16` + `hc_up_gate_mix_gemv_fp16` path on `M <= 8`.
    FusedFp16 {
        w_down_inj: DeviceBuffer,
        w_up: DeviceBuffer,
    },
    /// Wave R1-B INT8 Group128 layout: `w_down` `[256, 8192]` and `w_up` `[8192, 256]` quantized
    /// (`-313.9 MiB/GPU` across 81 HC blocks), while `w_inj` `[4, 8192]` (`N = 4 < 64`) stays FP16.
    Split {
        w_down: DenseLinearWeight,
        w_inj: Option<DeviceBuffer>,
        w_up: DenseLinearWeight,
    },
}

pub(super) struct HcBlockWeights {
    pub(super) hc_norm: DeviceBuffer, // FP16 [8192]
    pub(super) weights: HcWeightRepr,
    pub(super) has_inject: bool,
}

pub(super) struct PleLayerWeights {
    /// Contiguous fused `[key_proj (8192, 2048); value_proj (2048, 2048)]` -> 1 GEMV on `T == 1`!
    /// Kept FP16 unconditionally per `should_never_quantize_tensor` (`.ple.` Category 4 hard lock).
    pub(super) key_val_proj: DeviceBuffer,
    pub(super) norm_key: DeviceBuffer,   // FP16 [8192]
    pub(super) norm_query: DeviceBuffer, // FP16 [8192]
    pub(super) norm_conv: DeviceBuffer,  // FP16 [8192]
    pub(super) conv1d: DeviceBuffer,     // FP16 [8192, 4]
}

pub(super) enum GdnInProjWeights {
    /// `--dense-quant fp16` exact fused `[in_proj_qkv; in_proj_z; in_proj_a; in_proj_b]` -> 1 GEMV on `T == 1`.
    FusedFp16 { in_proj_all: DeviceBuffer },
    /// Wave R1-B.2 fused single-copy INT8 `in_proj_qkvz [conv_ch + v_span, 2048]` (`[3072, 2048]` on TP4,
    /// hitting Humming `m8n8k16` prefill & 1-launch W8A16 decode) + FP16 `in_proj_ab [2 * v_h, 2048]`.
    FusedInt8 {
        in_proj_qkvz: DenseLinearWeight,
        in_proj_ab_fp16: DeviceBuffer,
    },
    /// Split fallback layout for unaligned shapes.
    #[allow(dead_code)]
    Split {
        in_proj_qkv: DenseLinearWeight,
        in_proj_z: DenseLinearWeight,
        in_proj_ab_fp16: DeviceBuffer,
    },
}

pub(super) struct GdnLayerWeights {
    pub(super) in_proj: GdnInProjWeights,
    pub(super) conv1d: DeviceBuffer,        // FP16 [conv_ch, 4]
    pub(super) a_log: DeviceBuffer,         // FP32 [v_h]
    pub(super) dt_bias: DeviceBuffer,       // FP32 [v_h]
    pub(super) norm_w: DeviceBuffer,        // FP16 [128]
    pub(super) out_proj: DenseLinearWeight, // FP16 or INT8 Group128 [2048, v_h * 128]
}

pub(super) struct QsaIndexerWeights {
    /// Note: `index_qk_proj` (`[(idx_heads + 1) * idx_dim, 2048]`) is permanently FP16 (Category 2
    /// hard lock): fused onto `qkv_proj` in `--dense-quant fp16`, or stored in `index_qk_proj_fp16`
    /// in `QsaQkvWeights::Split`.
    pub(super) q_layernorm: Option<DeviceBuffer>,
    pub(super) k_layernorm: Option<DeviceBuffer>,
    pub(super) idx_heads: usize,
    pub(super) idx_dim: usize,
}

pub(super) enum QsaQkvWeights {
    /// `--dense-quant fp16` exact fused `[q_proj; k_proj; v_proj; optional index_qk_proj]` -> 1 GEMV on `T == 1`.
    FusedFp16 { qkv_proj: DeviceBuffer },
    /// Wave R1-B.2 fused single-copy INT8 `qkv_proj [q_out_cols + 2 * kv_out_cols, 2048]` (`[2560, 2048]`
    /// on TP4, hitting Humming `m8n8k16` prefill & 1-launch W8A16 decode) + hard-locked FP16 `index_qk_proj`.
    FusedInt8 {
        qkv_proj: DenseLinearWeight,
        index_qk_proj_fp16: Option<DeviceBuffer>,
    },
    /// Split fallback layout for unaligned shapes.
    #[allow(dead_code)]
    Split {
        q_proj: DenseLinearWeight,
        k_proj: DenseLinearWeight,
        v_proj: DenseLinearWeight,
        index_qk_proj_fp16: Option<DeviceBuffer>,
    },
}

pub(super) struct QsaLayerWeights {
    pub(super) qkv: QsaQkvWeights,
    pub(super) q_norm: DeviceBuffer,      // FP16 [256]
    pub(super) k_norm: DeviceBuffer,      // FP16 [256]
    pub(super) o_proj: DenseLinearWeight, // FP16 or INT8 Group128 [2048, q_h * 256]
    pub(super) indexer: Option<QsaIndexerWeights>,
    /// Optional checkpoint static FP8 KV cache scales (default `1.0` when absent).
    pub(super) k_scale: f32,
    pub(super) v_scale: f32,
}

pub(super) enum AttentionBlockWeights {
    Gdn { gdn_idx: usize, w: GdnLayerWeights },
    Qsa { qsa_idx: usize, w: QsaLayerWeights },
}

/// Routed MoE expert weight representation supporting both `Qwen4-35B-A3B-NVFP4`
/// (Wave R1-B.2 Turbo exact Humming NVFP4) and `Qwen4-35B-A3B-FP8` (Humming `m8n8k16`
/// MoE Indexed `W8A8` `gemm_kind=1` with automatic per-expert SQNR FP16 fallback).
pub(super) enum MoeRoutedExperts {
    Nvfp4 {
        w13_repacked: DeviceBuffer, // NVFP4 repacked [E_local, K/16, 2*local_inter*2] u32
        w13_scale: DeviceBuffer,    // FP8 transformed [E_local, K/16, 2*local_inter]
        w13_scale2: DeviceBuffer,   // FP32 [E_local]
        w2_repacked: DeviceBuffer,  // NVFP4 repacked [E_local, local_inter/16, H*2] u32
        w2_scale: DeviceBuffer,     // FP8 transformed [E_local, local_inter/16, H]
        w2_scale2: DeviceBuffer,    // FP32 [E_local]
        /// W2 `§11r` Skinny NVFP4 MoE (`M <= 8`) VEC4 repacked weights & scales (`0 B` when disabled).
        w13_vec4: Option<DeviceBuffer>,
        w13_scale_vec4: Option<DeviceBuffer>,
        w2_vec4: Option<DeviceBuffer>,
        w2_scale_vec4: Option<DeviceBuffer>,
    },
    Int8Group128 {
        w13_qweight: DeviceBuffer, // INT8 flat [E_local, K/16, 2*local_inter, 16]
        w13_scale: DeviceBuffer,   // FP32 [E_local, K/128, 2*local_inter]
        w13_bs_humming: bool,
        w2_qweight: Option<DeviceBuffer>, // INT8 flat [E_local, local_inter/16, H, 16]
        w2_scale: Option<DeviceBuffer>,   // FP32 [E_local, local_inter/128, H]
        w2_bs_humming: bool,
        /// Per-local-expert FP16 fallback `[2*local_inter, 2048]` for experts below SQNR gate.
        fallback_w13_fp16: Vec<(usize, DeviceBuffer)>,
        /// Per-local-expert FP16 fallback `[2048, local_inter]` for experts below SQNR gate.
        fallback_w2_fp16: Vec<(usize, DeviceBuffer)>,
        /// Full FP16 `w2` bank `[E_local, 2048, local_inter]` when `local_inter < 128` (TP8+EP1).
        w2_fp16_only: Option<DeviceBuffer>,
    },
}

impl MoeRoutedExperts {
    pub(super) fn has_fp16_fallback(&self) -> bool {
        match self {
            Self::Nvfp4 { .. } => false,
            Self::Int8Group128 {
                fallback_w13_fp16,
                fallback_w2_fp16,
                w2_fp16_only,
                ..
            } => {
                !fallback_w13_fp16.is_empty()
                    || !fallback_w2_fp16.is_empty()
                    || w2_fp16_only.is_some()
            }
        }
    }
}

pub(super) struct MoeLayerWeights {
    /// Contiguous fused `[router_gate (256, 2048); shared_gate (1, 2048)]`
    /// -> permanently FP16 (Category 1 hard lock) & 1 GEMV on `T == 1` (`-40 launches/step`)!
    pub(super) router_and_shared_gate: DeviceBuffer,
    pub(super) routed: MoeRoutedExperts,
    pub(super) shared_w13: DenseLinearWeight, // FP16 or INT8 Group128 [2 * shared_inter_local, 2048]
    pub(super) shared_w2: DenseLinearWeight,  // FP16 or INT8 Group128 [2048, shared_inter_local] (FP16 on TP8 K=64)
    pub(super) shared_inter_local: usize,
}

pub(super) struct LayerWeights {
    pub(super) attn_hc: HcBlockWeights,
    pub(super) attn: AttentionBlockWeights,
    pub(super) mlp_hc: HcBlockWeights,
    pub(super) moe: MoeLayerWeights,
}


/// Optional INT4-QPN4 (symmetric group-128) shadow weight for Stage-1 coarse scoring in
/// `sm75_lm_head_int4_qpn4_certify_fp16` (`None` unless `config.lm_head_certify_qpn4 == true`).
pub(super) struct LmHeadQpn4Shadow {
    pub(super) qweight_qpn4: DeviceBuffer,      // U8 [vocab_local, K/2]
    pub(super) w_scale_qpn4_fp16: DeviceBuffer, // FP16 [vocab_local, K/128]
    pub(super) n: usize,
    pub(super) k: usize,
}

/// Default bounded Host-RAM spill cap per GPU rank for evicted Pool3 GDN + PLE checkpoints

/// Type-safe read-only handle for QSA Pool-2 `compressed_k_cache` so FP16 kernels can never
/// accept a Page-Local INT8-SoA (`132 B/block`) pointer at compile time.
#[derive(Debug, Clone, Copy)]
pub enum CompKCachePtr {
    Fp16(*const c_void),
    Int8Soa(*const c_void),
}

/// Type-safe mutable handle for QSA Pool-2 `compressed_k_cache` producers.
#[derive(Debug, Clone, Copy)]
pub enum CompKCacheMutPtr {
    Fp16(*mut c_void),
    Int8Soa(*mut c_void),
}

pub(super) struct QsaPagedKvPool {
    pub(super) k_cache: DeviceBuffer,                    // [num_blocks, 16, kv_h, row_bytes]
    pub(super) v_cache: DeviceBuffer,                    // [num_blocks, 16, kv_h, row_bytes]
    /// QSA Pool-2 compressed-4 K cache sharing `d_block_table`:
    /// - `QsaIndexerDType::Fp16`: `[num_blocks, comp_page_size, idx_d]` FP16 (`comp_page_size * idx_d * 2 B`)
    /// - `QsaIndexerDType::Int8`: Page-Local SoA `[k_q[comp_page_size][128] | k_scale[comp_page_size]]`
    ///   (`comp_page_size * 132 B`), where `comp_page_size = (16 * dcp) / 4`.
    pub(super) compressed_k_cache: Option<DeviceBuffer>,
    /// Persistent per-slot open-group raw K ring: FP16 `[max_seq_slots, QWEN4_QSA_RING_CAP, idx_d]`.
    pub(super) raw_k_ring: Option<DeviceBuffer>,
    /// Contract C-402: Pre-uploaded static FP8 V-scale vector (`FP32 [kv_h]`, `None` when `v_scale == 1.0`)
    /// eliminating per-layer synchronous pageable H2D copies in Direct BQ=4 / BQ=2 QSA Prefill.
    pub(super) d_v_scales_fp8: Option<DeviceBuffer>,
    pub(super) idx_dim: usize,
}

impl QsaPagedKvPool {
    #[inline]
    pub(super) fn comp_k_ptr(&self, dtype: QsaIndexerDType) -> Option<CompKCachePtr> {
        self.compressed_k_cache.as_ref().map(|b| match dtype {
            QsaIndexerDType::Fp16 => CompKCachePtr::Fp16(b.as_ptr()),
            QsaIndexerDType::Int8 => CompKCachePtr::Int8Soa(b.as_ptr()),
        })
    }

    #[inline]
    pub(super) fn comp_k_mut_ptr(&self, dtype: QsaIndexerDType) -> Option<CompKCacheMutPtr> {
        self.compressed_k_cache.as_ref().map(|b| match dtype {
            QsaIndexerDType::Fp16 => CompKCacheMutPtr::Fp16(b.raw_mut_ptr()),
            QsaIndexerDType::Int8 => CompKCacheMutPtr::Int8Soa(b.raw_mut_ptr()),
        })
    }
}


/// FP8->FP16 Prefill (`T >= 256`) + `cublasGemmEx(FP16, CUBLAS_COMPUTE_32F)` fast path
/// (Contract C-002 P0-3: reuses Prefill `StaticArena` temporary buffer, zero extra resident VRAM).
pub(super) struct NativeFp8DenseWeight {
    pub(super) weight_fp8: DeviceBuffer, // [N, K] E4M3FN u8
    pub(super) scale_inv: DeviceBuffer,  // [ceil(N/block_r), ceil(K/block_c)] f32 or bf16
    pub(super) scale_is_bf16: bool,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) block_r: usize,
    pub(super) block_c: usize,
}

/// Key identifying a native FP8 dense projection inside `Qwen4FullGpuRunner::native_fp8_dense`.
/// `proj_tag`: 0=gdn_qkv, 1=gdn_z, 2=gdn_out, 3=qsa_q, 4=qsa_k, 5=qsa_v, 6=qsa_o, 7=sh_w13, 8=sh_w2.


/// Quantize and upload a Qwen4 dense linear weight (`DenseLinearWeight`), attaching a per-channel
/// row-major INT8 shadow (`cublaslt_per_ch`, SQNR >= 38 dB) on eligible QKV/O/Shared/GDN layers.
#[allow(clippy::too_many_arguments)]
pub(super) fn quantize_and_upload_qwen4_dense_weight(
    runtime: &Arc<CudaRuntime>,
    tensor_name: &str,
    host: SlicedWeightHost,
    n: usize,
    k: usize,
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
) -> Result<DenseLinearWeight> {
    quantize_and_upload_dense_weight_with_cublaslt_filter(
        runtime,
        tensor_name,
        host,
        n,
        k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        env_qwen4_int8_cublaslt_enabled(),
        is_qwen4_cublaslt_dense_proj,
        rank,
        quant_summary,
    )
}


/// Quantize `lm_head_tp` into symmetric group-128 INT4-QPN4 (`q in [-8, +7]` stored offset by `+8`
/// as low/high nibble in `[N, K/2]` u8 + per-group FP16 scale `[N, K/128]`), matching
/// `sm75_lm_head_int4_qpn4_certify_fp16` bit-for-bit. Only invoked when `config.lm_head_certify_qpn4 == true`.
pub(super) fn quantize_lm_head_int4_qpn4_g128(
    host: &SlicedWeightHost,
    n: usize,
    k: usize,
) -> (Vec<u8>, Vec<u16>) {
    let groups = k / INT8_GROUP_SIZE;
    let k_half = k / 2;
    let mut qweight = vec![0u8; n * k_half];
    let mut w_scale = vec![0u16; n * groups];

    match host {
        SlicedWeightHost::Bf16(src) => {
            qweight
                .par_chunks_mut(k_half)
                .zip(w_scale.par_chunks_mut(groups))
                .enumerate()
                .for_each(|(r, (q_row, s_row))| {
                    let row = &src[r * k..(r + 1) * k];
                    for g in 0..groups {
                        let base = g * INT8_GROUP_SIZE;
                        let mut amax = 0.0f32;
                        for j in 0..INT8_GROUP_SIZE {
                            amax = amax.max(bf16_bits_to_f32(row[base + j]).abs());
                        }
                        let scale = (amax / 7.0f32).max(1e-30f32);
                        let inv = 1.0f32 / scale;
                        s_row[g] = f32_to_f16_bits_clamped(scale);
                        let q_base = g * (INT8_GROUP_SIZE / 2);
                        for j in 0..(INT8_GROUP_SIZE / 2) {
                            let v0 = bf16_bits_to_f32(row[base + j * 2]);
                            let v1 = bf16_bits_to_f32(row[base + j * 2 + 1]);
                            let q0 = ((v0 * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                            let q1 = ((v1 * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                            q_row[q_base + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                        }
                    }
                });
        }
        SlicedWeightHost::Fp16(src) => {
            qweight
                .par_chunks_mut(k_half)
                .zip(w_scale.par_chunks_mut(groups))
                .enumerate()
                .for_each(|(r, (q_row, s_row))| {
                    let row = &src[r * k..(r + 1) * k];
                    for g in 0..groups {
                        let base = g * INT8_GROUP_SIZE;
                        let mut amax = 0.0f32;
                        for j in 0..INT8_GROUP_SIZE {
                            amax = amax.max(f16_bits_to_f32(row[base + j]).abs());
                        }
                        let scale = (amax / 7.0f32).max(1e-30f32);
                        let inv = 1.0f32 / scale;
                        s_row[g] = f32_to_f16_bits_clamped(scale);
                        let q_base = g * (INT8_GROUP_SIZE / 2);
                        for j in 0..(INT8_GROUP_SIZE / 2) {
                            let v0 = f16_bits_to_f32(row[base + j * 2]);
                            let v1 = f16_bits_to_f32(row[base + j * 2 + 1]);
                            let q0 = ((v0 * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                            let q1 = ((v1 * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                            q_row[q_base + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                        }
                    }
                });
        }
        SlicedWeightHost::Fp32(src) => {
            qweight
                .par_chunks_mut(k_half)
                .zip(w_scale.par_chunks_mut(groups))
                .enumerate()
                .for_each(|(r, (q_row, s_row))| {
                    let row = &src[r * k..(r + 1) * k];
                    for g in 0..groups {
                        let base = g * INT8_GROUP_SIZE;
                        let mut amax = 0.0f32;
                        for j in 0..INT8_GROUP_SIZE {
                            amax = amax.max(row[base + j].abs());
                        }
                        let scale = (amax / 7.0f32).max(1e-30f32);
                        let inv = 1.0f32 / scale;
                        s_row[g] = f32_to_f16_bits_clamped(scale);
                        let q_base = g * (INT8_GROUP_SIZE / 2);
                        for j in 0..(INT8_GROUP_SIZE / 2) {
                            let v0 = row[base + j * 2];
                            let v1 = row[base + j * 2 + 1];
                            let q0 = ((v0 * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                            let q1 = ((v1 * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                            q_row[q_base + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                        }
                    }
                });
        }
    }
    (qweight, w_scale)
}

pub(super) fn load_ple_norm_f16(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    ple_prefix: &str,
    candidates: &[&str],
    label: &str,
) -> Result<DeviceBuffer> {
    for &cand in candidates {
        let full = format!("{ple_prefix}{cand}");
        if inspector.has_tensor(&full) {
            let (vals, _) = inspector.read_tensor_as_f16(&full)?;
            if vals.len() == QWEN4_HC_HIDDEN {
                return upload_f16(runtime, &vals);
            }
            if vals.len() == QWEN4_HIDDEN_SIZE {
                let mut rep = Vec::with_capacity(QWEN4_HC_HIDDEN);
                for _ in 0..QWEN4_HC_COUNT {
                    rep.extend_from_slice(&vals);
                }
                return upload_f16(runtime, &rep);
            }
        }
    }
    for &cand in candidates {
        let base = cand.strip_suffix(".weight").unwrap_or(cand);
        let parts: Vec<String> = (0..QWEN4_HC_COUNT)
            .map(|i| format!("{ple_prefix}{base}.{i}.weight"))
            .collect();
        if parts.iter().all(|p| inspector.has_tensor(p)) {
            let mut cat = Vec::with_capacity(QWEN4_HC_HIDDEN);
            for p in &parts {
                let (vals, _) = inspector.read_tensor_as_f16(p)?;
                cat.extend_from_slice(&vals);
            }
            if cat.len() == QWEN4_HC_HIDDEN {
                return upload_f16(runtime, &cat);
            }
        }
    }
    Err(Sm75Error::Loader(format!(
        "missing PLE {label} weight under {ple_prefix}"
    )))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_hc_block(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    has_inject: bool,
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
) -> Result<HcBlockWeights> {
    let (hc_norm_vals, _) = inspector.read_tensor_as_f16(&format!("{prefix}.hc_norm.weight"))?;
    let hc_norm = if hc_norm_vals.len() == QWEN4_HC_HIDDEN {
        upload_f16(runtime, &hc_norm_vals)?
    } else if hc_norm_vals.len() == QWEN4_HIDDEN_SIZE {
        let mut rep = Vec::with_capacity(QWEN4_HC_HIDDEN);
        for _ in 0..QWEN4_HC_COUNT {
            rep.extend_from_slice(&hc_norm_vals);
        }
        upload_f16(runtime, &rep)?
    } else {
        return Err(Sm75Error::Loader(format!(
            "unexpected hc_norm length {} for '{prefix}.hc_norm.weight'",
            hc_norm_vals.len()
        )));
    };
    let w_down_name = format!("{prefix}.input_mix_weight_down.weight");
    let w_up_name = format!("{prefix}.input_mix_weight_up.weight");
    let weights = if dense_quant == DenseQuantMode::Fp16 {
        let (mut w_down, _, _) =
            decode_rows_f16(inspector, &w_down_name, &[(0, QWEN4_HC_LOWRANK)])?;
        if has_inject {
            let (w_inj, _, _) = decode_rows_f16(
                inspector,
                &format!("{prefix}.block_inject_weight.weight"),
                &[(0, QWEN4_HC_COUNT)],
            )?;
            w_down.extend_from_slice(&w_inj);
        }
        let w_down_inj = upload_f16(runtime, &w_down)?;
        let (w_up, _) = load_full_f16(inspector, runtime, &w_up_name)?;
        HcWeightRepr::FusedFp16 { w_down_inj, w_up }
    } else {
        let (w_down_host, dn_n, dn_k) =
            decode_rows_host(inspector, &w_down_name, &[(0, QWEN4_HC_LOWRANK)])?;
        let w_down = quantize_and_upload_dense_weight(
            runtime,
            &w_down_name,
            w_down_host,
            dn_n,
            dn_k,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            quant_summary,
        )?;
        let w_inj = if has_inject {
            let (w_inj_f16, _, _) = decode_rows_f16(
                inspector,
                &format!("{prefix}.block_inject_weight.weight"),
                &[(0, QWEN4_HC_COUNT)],
            )?;
            Some(upload_f16(runtime, &w_inj_f16)?)
        } else {
            None
        };
        let (w_up_host, up_n, up_k) =
            decode_rows_host(inspector, &w_up_name, &[(0, QWEN4_HC_HIDDEN)])?;
        let w_up = quantize_and_upload_dense_weight(
            runtime,
            &w_up_name,
            w_up_host,
            up_n,
            up_k,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            quant_summary,
        )?;
        HcWeightRepr::Split {
            w_down,
            w_inj,
            w_up,
        }
    };
    Ok(HcBlockWeights {
        hc_norm,
        weights,
        has_inject,
    })
}

/// Try loading row-sliced native block-scaled FP8 E4M3FN dense weight directly to GPU
/// (`SM75_NATIVE_FP8_DENSE=1`, zero host dequant, zero extra resident VRAM).
pub(super) fn try_load_native_fp8_row_ranges(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    weight_name: &str,
    row_ranges: &[(usize, usize)],
    fp8_block_size: (usize, usize),
) -> Result<Option<NativeFp8DenseWeight>> {
    let Some(sn) = inspector.resolve_fp8_scale_name(weight_name) else {
        return Ok(None);
    };
    let (wb, wm) = inspector.read_tensor_bytes(weight_name)?;
    let (sb, sm) = inspector.read_tensor_bytes(&sn)?;
    if wm.dtype != SafeDType::F8E4M3 || wm.shape.len() != 2 || sm.shape.len() != 2 {
        return Ok(None);
    }
    let scale_is_bf16 = match sm.dtype {
        SafeDType::F32 => false,
        SafeDType::BF16 => true,
        _ => return Ok(None),
    };
    let rows = wm.shape[0];
    let cols = wm.shape[1];
    let scale_len: usize = sm.shape.iter().product();
    let (br, bc) =
        resolve_fp8_scale_block_dims(rows, cols, &sm.shape, scale_len, fp8_block_size, weight_name)?;
    if br == 0 || bc == 0 || (cols % 128) != 0 || (br % 32) != 0 || (bc % 128) != 0 {
        return Ok(None);
    }
    let sc_cols = sm.shape[1];
    let esz = sm.dtype.element_bytes();
    let mut out_w: Vec<u8> = Vec::new();
    let mut out_s: Vec<u8> = Vec::new();
    let mut total_n = 0usize;
    for &(r0, r1) in row_ranges {
        if r0 > r1 || r1 > rows || (r0 % br) != 0 || (r1 % br) != 0 {
            return Ok(None);
        }
        out_w.extend_from_slice(&wb[r0 * cols..r1 * cols]);
        let sr0 = r0 / br;
        let sr1 = r1 / br;
        out_s.extend_from_slice(&sb[sr0 * sc_cols * esz..sr1 * sc_cols * esz]);
        total_n += r1 - r0;
    }
    if total_n == 0 {
        return Ok(None);
    }
    Ok(Some(NativeFp8DenseWeight {
        weight_fp8: upload_bytes(runtime, &out_w)?,
        scale_inv: upload_bytes(runtime, &out_s)?,
        scale_is_bf16,
        n: total_n,
        k: cols,
        block_r: br,
        block_c: bc,
    }))
}

/// Try loading concatenated pair `[A; B]` of row-sliced native FP8 dense weights with possibly
/// distinct source row counts / range lists (e.g. `shared_w13` or GDN `in_proj_qkv + in_proj_z`),
/// requiring identical `(cols, br, bc, scale_dtype)` across both tensors.
pub(super) fn try_load_native_fp8_concat_two_row_ranges(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    w_a: &str,
    ranges_a: &[(usize, usize)],
    w_b: &str,
    ranges_b: &[(usize, usize)],
    fp8_block_size: (usize, usize),
) -> Result<Option<NativeFp8DenseWeight>> {
    let (Some(sn_a), Some(sn_b)) = (
        inspector.resolve_fp8_scale_name(w_a),
        inspector.resolve_fp8_scale_name(w_b),
    ) else {
        return Ok(None);
    };
    let (wba, wma) = inspector.read_tensor_bytes(w_a)?;
    let (sba, sma) = inspector.read_tensor_bytes(&sn_a)?;
    let (wbb, wmb) = inspector.read_tensor_bytes(w_b)?;
    let (sbb, smb) = inspector.read_tensor_bytes(&sn_b)?;
    if wma.dtype != SafeDType::F8E4M3
        || wmb.dtype != SafeDType::F8E4M3
        || wma.shape.len() != 2
        || wmb.shape.len() != 2
        || sma.shape.len() != 2
        || smb.shape.len() != 2
        || wma.shape[1] != wmb.shape[1]
        || sma.shape[1] != smb.shape[1]
        || sma.dtype != smb.dtype
    {
        return Ok(None);
    }
    let scale_is_bf16 = match sma.dtype {
        SafeDType::F32 => false,
        SafeDType::BF16 => true,
        _ => return Ok(None),
    };
    let rows_a = wma.shape[0];
    let rows_b = wmb.shape[0];
    let cols = wma.shape[1];
    let scale_len_a: usize = sma.shape.iter().product();
    let scale_len_b: usize = smb.shape.iter().product();
    let (br_a, bc_a) =
        resolve_fp8_scale_block_dims(rows_a, cols, &sma.shape, scale_len_a, fp8_block_size, w_a)?;
    let (br_b, bc_b) =
        resolve_fp8_scale_block_dims(rows_b, cols, &smb.shape, scale_len_b, fp8_block_size, w_b)?;
    if br_a != br_b
        || bc_a != bc_b
        || br_a == 0
        || bc_a == 0
        || (cols % 128) != 0
        || (br_a % 32) != 0
        || (bc_a % 128) != 0
    {
        return Ok(None);
    }
    let br = br_a;
    let bc = bc_a;
    let sc_cols = sma.shape[1];
    let esz = sma.dtype.element_bytes();
    let mut out_w: Vec<u8> = Vec::new();
    let mut out_s: Vec<u8> = Vec::new();
    let mut total_n = 0usize;
    for (wb, sb, rows, ranges) in [
        (wba, sba, rows_a, ranges_a),
        (wbb, sbb, rows_b, ranges_b),
    ] {
        for &(r0, r1) in ranges {
            if r0 > r1 || r1 > rows || (r0 % br) != 0 || (r1 % br) != 0 {
                return Ok(None);
            }
            out_w.extend_from_slice(&wb[r0 * cols..r1 * cols]);
            let sr0 = r0 / br;
            let sr1 = r1 / br;
            out_s.extend_from_slice(&sb[sr0 * sc_cols * esz..sr1 * sc_cols * esz]);
            total_n += r1 - r0;
        }
    }
    if total_n == 0 {
        return Ok(None);
    }
    Ok(Some(NativeFp8DenseWeight {
        weight_fp8: upload_bytes(runtime, &out_w)?,
        scale_inv: upload_bytes(runtime, &out_s)?,
        scale_is_bf16,
        n: total_n,
        k: cols,
        block_r: br,
        block_c: bc,
    }))
}

/// Try loading concatenated pair `[A; B]` of row-sliced native FP8 dense weights (e.g. `shared_w13`).
pub(super) fn try_load_native_fp8_concat_row_ranges(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    w_a: &str,
    w_b: &str,
    row_ranges: &[(usize, usize)],
    fp8_block_size: (usize, usize),
) -> Result<Option<NativeFp8DenseWeight>> {
    try_load_native_fp8_concat_two_row_ranges(
        inspector,
        runtime,
        w_a,
        row_ranges,
        w_b,
        row_ranges,
        fp8_block_size,
    )
}

/// Try loading column-sliced native block-scaled FP8 E4M3FN dense weight (`out_proj`, `o_proj`, `shared_w2`).
pub(super) fn try_load_native_fp8_col_range(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    weight_name: &str,
    c_start: usize,
    c_end: usize,
    fp8_block_size: (usize, usize),
) -> Result<Option<NativeFp8DenseWeight>> {
    let Some(sn) = inspector.resolve_fp8_scale_name(weight_name) else {
        return Ok(None);
    };
    let (wb, wm) = inspector.read_tensor_bytes(weight_name)?;
    let (sb, sm) = inspector.read_tensor_bytes(&sn)?;
    if wm.dtype != SafeDType::F8E4M3 || wm.shape.len() != 2 || sm.shape.len() != 2 {
        return Ok(None);
    }
    let scale_is_bf16 = match sm.dtype {
        SafeDType::F32 => false,
        SafeDType::BF16 => true,
        _ => return Ok(None),
    };
    let rows = wm.shape[0];
    let cols = wm.shape[1];
    let slice_k = c_end.saturating_sub(c_start);
    let scale_len: usize = sm.shape.iter().product();
    let (br, bc) =
        resolve_fp8_scale_block_dims(rows, cols, &sm.shape, scale_len, fp8_block_size, weight_name)?;
    if slice_k == 0
        || c_end > cols
        || br == 0
        || bc == 0
        || (c_start % bc) != 0
        || (c_end % bc) != 0
        || (slice_k % 128) != 0
        || (br % 32) != 0
        || (bc % 128) != 0
    {
        return Ok(None);
    }
    let mut out_w = Vec::with_capacity(rows * slice_k);
    for r in 0..rows {
        out_w.extend_from_slice(&wb[r * cols + c_start..r * cols + c_end]);
    }
    let sr = sm.shape[0];
    let sc = sm.shape[1];
    let esz = sm.dtype.element_bytes();
    let sc0 = c_start / bc;
    let sc1 = c_end / bc;
    let new_sc = sc1.saturating_sub(sc0);
    let mut out_s = Vec::with_capacity(sr * new_sc * esz);
    for r in 0..sr {
        out_s.extend_from_slice(&sb[(r * sc + sc0) * esz..(r * sc + sc1) * esz]);
    }
    Ok(Some(NativeFp8DenseWeight {
        weight_fp8: upload_bytes(runtime, &out_w)?,
        scale_inv: upload_bytes(runtime, &out_s)?,
        scale_is_bf16,
        n: rows,
        k: slice_k,
        block_r: br,
        block_c: bc,
    }))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_gdn_layer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    layer_idx: usize,
    rank: usize,
    q_h: usize,
    v_h: usize,
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    use_native_fp8_dense: bool,
    fp8_block_size: (usize, usize),
    native_fp8_dense: &mut HashMap<NativeFp8DenseKey, NativeFp8DenseWeight>,
    quant_summary: &mut Int8QuantSummary,
) -> Result<GdnLayerWeights> {
    // Exact Q/K/V sharding of checkpoint `in_proj_qkv [8192, 2048]` and `conv1d [8192, 1, 4]`:
    //   Q = [0..2048], K = [2048..4096], V = [4096..8192]!
    let q_span = q_h * 128;
    let v_span = v_h * 128;
    let qkv_ranges = [
        (rank * q_span, (rank + 1) * q_span),
        (2048 + rank * q_span, 2048 + (rank + 1) * q_span),
        (4096 + rank * v_span, 4096 + (rank + 1) * v_span),
    ];
    let qkv_name = format!("{prefix}in_proj_qkv.weight");
    let z_name = format!("{prefix}in_proj_z.weight");
    let a_range = [(rank * v_h, (rank + 1) * v_h)];
    let (mut a_f16, _, _) =
        decode_rows_f16(inspector, &format!("{prefix}in_proj_a.weight"), &a_range)?;
    let (b_f16, _, _) =
        decode_rows_f16(inspector, &format!("{prefix}in_proj_b.weight"), &a_range)?;

    let z_ranges = [(rank * v_span, (rank + 1) * v_span)];
    let native_qkvz = if use_native_fp8_dense {
        if let Some(w_qkvz) = try_load_native_fp8_concat_two_row_ranges(
            inspector,
            runtime,
            &qkv_name,
            &qkv_ranges,
            &z_name,
            &z_ranges,
            fp8_block_size,
        )? {
            native_fp8_dense.insert((layer_idx, FP8_DENSE_GDN_QKVZ), w_qkvz);
            true
        } else {
            let qkv_fp8 = try_load_native_fp8_row_ranges(
                inspector,
                runtime,
                &qkv_name,
                &qkv_ranges,
                fp8_block_size,
            )?;
            let z_fp8 = try_load_native_fp8_row_ranges(
                inspector,
                runtime,
                &z_name,
                &z_ranges,
                fp8_block_size,
            )?;
            match (qkv_fp8, z_fp8) {
                (Some(wq), Some(wz)) => {
                    native_fp8_dense.insert((layer_idx, FP8_DENSE_GDN_QKV), wq);
                    native_fp8_dense.insert((layer_idx, FP8_DENSE_GDN_Z), wz);
                    true
                }
                _ => false,
            }
        }
    } else {
        false
    };

    let in_proj = if native_qkvz {
        a_f16.extend_from_slice(&b_f16);
        let in_proj_ab_fp16 = upload_f16(runtime, &a_f16)?;
        GdnInProjWeights::FusedInt8 {
            in_proj_qkvz: DenseLinearWeight::Fp16(runtime.alloc_device(16)?),
            in_proj_ab_fp16,
        }
    } else if dense_quant == DenseQuantMode::Fp16 {
        let (mut all_proj, _, _) =
            decode_rows_f16(inspector, &qkv_name, &qkv_ranges)?;
        let (z_f16, _, _) = decode_rows_f16(
            inspector,
            &z_name,
            &[(rank * v_span, (rank + 1) * v_span)],
        )?;
        all_proj.extend_from_slice(&z_f16);
        all_proj.extend_from_slice(&a_f16);
        all_proj.extend_from_slice(&b_f16);
        GdnInProjWeights::FusedFp16 {
            in_proj_all: upload_f16(runtime, &all_proj)?,
        }
    } else {
        let (qkv_host, qkv_n, qkv_k) =
            decode_rows_host(inspector, &qkv_name, &qkv_ranges)?;
        let (z_host, z_n, z_k) = decode_rows_host(
            inspector,
            &z_name,
            &[(rank * v_span, (rank + 1) * v_span)],
        )?;
        a_f16.extend_from_slice(&b_f16);
        let in_proj_ab_fp16 = upload_f16(runtime, &a_f16)?;
        let qkvz_name = format!("{prefix}in_proj_qkvz.weight");
        let qkvz_n = qkv_n + z_n;
        if qkv_k == z_k && !should_never_quantize_tensor(&qkvz_name, qkvz_n, qkv_k) {
            let qkvz_host = SlicedWeightHost::concat(qkv_host, z_host);
            let in_proj_qkvz = quantize_and_upload_qwen4_dense_weight(
                runtime,
                &qkvz_name,
                qkvz_host,
                qkvz_n,
                qkv_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank as u32,
                quant_summary,
            )?;
            GdnInProjWeights::FusedInt8 {
                in_proj_qkvz,
                in_proj_ab_fp16,
            }
        } else {
            let in_proj_qkv = quantize_and_upload_qwen4_dense_weight(
                runtime,
                &qkv_name,
                qkv_host,
                qkv_n,
                qkv_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank as u32,
                quant_summary,
            )?;
            let in_proj_z = quantize_and_upload_qwen4_dense_weight(
                runtime,
                &z_name,
                z_host,
                z_n,
                z_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank as u32,
                quant_summary,
            )?;
            GdnInProjWeights::Split {
                in_proj_qkv,
                in_proj_z,
                in_proj_ab_fp16,
            }
        }
    };

    let (conv_f16, _, _) =
        decode_rows_f16(inspector, &format!("{prefix}conv1d.weight"), &qkv_ranges)?;
    let conv1d = upload_f16(runtime, &conv_f16)?;

    let (a_log_all, _) = inspector.read_tensor_as_f32(&format!("{prefix}A_log"))?;
    let a_log = upload_f32(runtime, &a_log_all[rank * v_h..(rank + 1) * v_h])?;

    let (dt_all, _) = inspector.read_tensor_as_f32(&format!("{prefix}dt_bias"))?;
    let dt_bias = upload_f32(runtime, &dt_all[rank * v_h..(rank + 1) * v_h])?;

    let (norm_w, _) = load_full_f16(inspector, runtime, &format!("{prefix}norm.weight"))?;

    let out_name = format!("{prefix}out_proj.weight");
    let out_proj = if use_native_fp8_dense {
        if let Some(w_fp8) = try_load_native_fp8_col_range(
            inspector,
            runtime,
            &out_name,
            rank * v_span,
            (rank + 1) * v_span,
            fp8_block_size,
        )? {
            native_fp8_dense.insert((layer_idx, FP8_DENSE_GDN_OUT), w_fp8);
            DenseLinearWeight::Fp16(runtime.alloc_device(16)?)
        } else {
            let (out_host, out_n, out_k) =
                decode_cols_host(inspector, &out_name, rank * v_span, (rank + 1) * v_span)?;
            quantize_and_upload_qwen4_dense_weight(
                runtime,
                &out_name,
                out_host,
                out_n,
                out_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank as u32,
                quant_summary,
            )?
        }
    } else {
        let (out_host, out_n, out_k) =
            decode_cols_host(inspector, &out_name, rank * v_span, (rank + 1) * v_span)?;
        quantize_and_upload_qwen4_dense_weight(
            runtime,
            &out_name,
            out_host,
            out_n,
            out_k,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank as u32,
            quant_summary,
        )?
    };

    Ok(GdnLayerWeights {
        in_proj,
        conv1d,
        a_log,
        dt_bias,
        norm_w,
        out_proj,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_qsa_layer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    layer_idx: usize,
    rank: usize,
    q_h: usize,
    kv_rank: usize,
    kv_h: usize,
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    use_native_fp8_dense: bool,
    fp8_block_size: (usize, usize),
    native_fp8_dense: &mut HashMap<NativeFp8DenseKey, NativeFp8DenseWeight>,
    quant_summary: &mut Int8QuantSummary,
) -> Result<QsaLayerWeights> {
    let q_rows = q_h * 512;
    let q_name = format!("{prefix}q_proj.weight");
    let k_name = format!("{prefix}k_proj.weight");
    let v_name = format!("{prefix}v_proj.weight");
    let kv_rows = kv_h * 256;
    let kv_range = [(kv_rank * kv_rows, (kv_rank + 1) * kv_rows)];

    let (q_norm, _) = load_full_f16(inspector, runtime, &format!("{prefix}q_norm.weight"))?;
    let (k_norm, _) = load_full_f16(inspector, runtime, &format!("{prefix}k_norm.weight"))?;

    let o_cols = q_h * 256;
    let o_name = format!("{prefix}o_proj.weight");
    let o_proj = if use_native_fp8_dense {
        if let Some(w_fp8) = try_load_native_fp8_col_range(
            inspector,
            runtime,
            &o_name,
            rank * o_cols,
            (rank + 1) * o_cols,
            fp8_block_size,
        )? {
            native_fp8_dense.insert((layer_idx, FP8_DENSE_QSA_O), w_fp8);
            DenseLinearWeight::Fp16(runtime.alloc_device(16)?)
        } else {
            let (o_host, o_n, o_k) =
                decode_cols_host(inspector, &o_name, rank * o_cols, (rank + 1) * o_cols)?;
            quantize_and_upload_qwen4_dense_weight(
                runtime,
                &o_name,
                o_host,
                o_n,
                o_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank as u32,
                quant_summary,
            )?
        }
    } else {
        let (o_host, o_n, o_k) =
            decode_cols_host(inspector, &o_name, rank * o_cols, (rank + 1) * o_cols)?;
        quantize_and_upload_qwen4_dense_weight(
            runtime,
            &o_name,
            o_host,
            o_n,
            o_k,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank as u32,
            quant_summary,
        )?
    };

    // Category 2 hard lock: QSA `index_qk_proj` + `q_layernorm` + `k_layernorm` are permanently FP16.
    let idx_qk_name = inspector.resolve_first_present(&[
        &format!("{prefix}index_qk_proj.weight"),
        &format!("{prefix}indexer.index_qk_proj.weight"),
    ]);
    let (indexer, idx_qk_f16) = if let Some(ref qk_name) = idx_qk_name {
        let q_ln_name = inspector.resolve_first_present(&[
            &format!("{prefix}q_layernorm.weight"),
            &format!("{prefix}indexer.q_layernorm.weight"),
        ]);
        let k_ln_name = inspector.resolve_first_present(&[
            &format!("{prefix}k_layernorm.weight"),
            &format!("{prefix}indexer.k_layernorm.weight"),
        ]);
        let meta = inspector
            .tensor_meta(qk_name)
            .ok_or_else(|| Sm75Error::Loader(format!("missing meta for '{qk_name}'")))?;
        let out_dim = meta.shape[0];
        let ln_dim = q_ln_name
            .as_deref()
            .and_then(|n| inspector.tensor_meta(n))
            .and_then(|m| m.shape.first().copied())
            .unwrap_or(128);
        let (idx_heads, idx_dim) =
            if ln_dim > 0 && out_dim % ln_dim == 0 && out_dim >= 2 * ln_dim {
                ((out_dim / ln_dim) - 1, ln_dim)
            } else {
                (4usize, out_dim / 5)
            };

        let total_idx_rows = (idx_heads + 1) * idx_dim;
        let (iqk_f16, _, _) =
            decode_rows_f16(inspector, qk_name, &[(0, total_idx_rows)])?;

        let q_layernorm = match q_ln_name {
            Some(ref n) => Some(load_full_f16(inspector, runtime, n)?.0),
            None => None,
        };
        let k_layernorm = match k_ln_name {
            Some(ref n) => Some(load_full_f16(inspector, runtime, n)?.0),
            None => None,
        };
        (
            Some(QsaIndexerWeights {
                q_layernorm,
                k_layernorm,
                idx_heads,
                idx_dim,
            }),
            Some(iqk_f16),
        )
    } else {
        (None, None)
    };

    let native_qkv = if use_native_fp8_dense {
        let q_fp8 = try_load_native_fp8_row_ranges(
            inspector,
            runtime,
            &q_name,
            &[(rank * q_rows, (rank + 1) * q_rows)],
            fp8_block_size,
        )?;
        let k_fp8 = try_load_native_fp8_row_ranges(
            inspector,
            runtime,
            &k_name,
            &kv_range,
            fp8_block_size,
        )?;
        let v_fp8 = try_load_native_fp8_row_ranges(
            inspector,
            runtime,
            &v_name,
            &kv_range,
            fp8_block_size,
        )?;
        match (q_fp8, k_fp8, v_fp8) {
            (Some(wq), Some(wk), Some(wv)) => {
                native_fp8_dense.insert((layer_idx, FP8_DENSE_QSA_Q), wq);
                native_fp8_dense.insert((layer_idx, FP8_DENSE_QSA_K), wk);
                native_fp8_dense.insert((layer_idx, FP8_DENSE_QSA_V), wv);
                true
            }
            _ => false,
        }
    } else {
        false
    };

    let qkv = if native_qkv {
        let index_qk_proj_fp16 = idx_qk_f16
            .as_deref()
            .map(|vals| upload_f16(runtime, vals))
            .transpose()?;
        QsaQkvWeights::FusedInt8 {
            qkv_proj: DenseLinearWeight::Fp16(runtime.alloc_device(16)?),
            index_qk_proj_fp16,
        }
    } else if dense_quant == DenseQuantMode::Fp16 {
        let (mut qkv_cat, _, _) = decode_rows_f16(
            inspector,
            &q_name,
            &[(rank * q_rows, (rank + 1) * q_rows)],
        )?;
        let (k_f16, _, _) = decode_rows_f16(inspector, &k_name, &kv_range)?;
        let (v_f16, _, _) = decode_rows_f16(inspector, &v_name, &kv_range)?;
        qkv_cat.extend_from_slice(&k_f16);
        qkv_cat.extend_from_slice(&v_f16);
        if let Some(ref iqk_f16) = idx_qk_f16 {
            qkv_cat.extend_from_slice(iqk_f16);
        }
        QsaQkvWeights::FusedFp16 {
            qkv_proj: upload_f16(runtime, &qkv_cat)?,
        }
    } else {
        let (q_host, q_n, q_k) = decode_rows_host(
            inspector,
            &q_name,
            &[(rank * q_rows, (rank + 1) * q_rows)],
        )?;
        let (k_host, k_n, k_k) = decode_rows_host(inspector, &k_name, &kv_range)?;
        let (v_host, v_n, v_k) = decode_rows_host(inspector, &v_name, &kv_range)?;
        let index_qk_proj_fp16 = idx_qk_f16
            .as_deref()
            .map(|vals| upload_f16(runtime, vals))
            .transpose()?;
        let qkv_name = format!("{prefix}qkv_proj.weight");
        let qkv_n = q_n + k_n + v_n;
        if q_k == k_k && k_k == v_k && !should_never_quantize_tensor(&qkv_name, qkv_n, q_k) {
            let qkv_host =
                SlicedWeightHost::concat(SlicedWeightHost::concat(q_host, k_host), v_host);
            let qkv_proj = quantize_and_upload_qwen4_dense_weight(
                runtime,
                &qkv_name,
                qkv_host,
                qkv_n,
                q_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank as u32,
                quant_summary,
            )?;
            QsaQkvWeights::FusedInt8 {
                qkv_proj,
                index_qk_proj_fp16,
            }
        } else {
            let q_proj = quantize_and_upload_qwen4_dense_weight(
                runtime,
                &q_name,
                q_host,
                q_n,
                q_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank as u32,
                quant_summary,
            )?;
            let k_proj = quantize_and_upload_qwen4_dense_weight(
                runtime,
                &k_name,
                k_host,
                k_n,
                k_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank as u32,
                quant_summary,
            )?;
            let v_proj = quantize_and_upload_qwen4_dense_weight(
                runtime,
                &v_name,
                v_host,
                v_n,
                v_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank as u32,
                quant_summary,
            )?;
            QsaQkvWeights::Split {
                q_proj,
                k_proj,
                v_proj,
                index_qk_proj_fp16,
            }
        }
    };

    // Optional checkpoint static FP8 KV cache scales (`1.0` when absent): supports all 12
    // `beta11` QSA scale suffixes (`model.py:123-136`) plus `kv_scale` fallback.
    let k_scale_name = inspector.resolve_first_present(&[
        &format!("{prefix}k_proj.k_scale"),
        &format!("{prefix}k_proj.output_scale"),
        &format!("{prefix}attn.k_scale"),
        &format!("{prefix}attn._k_scale"),
        &format!("{prefix}k_scale"),
        &format!("{prefix}_k_scale"),
        &format!("{prefix}kv_scale"),
    ]);
    let v_scale_name = inspector.resolve_first_present(&[
        &format!("{prefix}v_proj.v_scale"),
        &format!("{prefix}v_proj.output_scale"),
        &format!("{prefix}attn.v_scale"),
        &format!("{prefix}attn._v_scale"),
        &format!("{prefix}v_scale"),
        &format!("{prefix}_v_scale"),
        &format!("{prefix}kv_scale"),
    ]);
    let k_scale = match k_scale_name {
        Some(ref n) => {
            let s = read_scalar_f32(inspector, n)?;
            if s.is_finite() && s > 0.0 {
                s
            } else {
                1.0f32
            }
        }
        None => 1.0f32,
    };
    let v_scale = match v_scale_name {
        Some(ref n) => {
            let s = read_scalar_f32(inspector, n)?;
            if s.is_finite() && s > 0.0 {
                s
            } else {
                1.0f32
            }
        }
        None => 1.0f32,
    };

    Ok(QsaLayerWeights {
        qkv,
        q_norm,
        k_norm,
        o_proj,
        indexer,
        k_scale,
        v_scale,
    })
}

pub(super) fn qwen4_moe_nvfp4_prefetch_names(
    lp: &str,
    layer_idx: usize,
    expert_start: usize,
    num_local_experts: usize,
) -> Vec<String> {
    let mut names = Vec::with_capacity(num_local_experts * 9);
    let prefix = format!("{lp}layers.{layer_idx}.mlp.");
    for local_e in 0..num_local_experts {
        let global_e = expert_start + local_e;
        let ep = format!("{prefix}experts.{global_e}.");
        names.push(format!("{ep}gate_proj.weight"));
        names.push(format!("{ep}gate_proj.weight_scale"));
        names.push(format!("{ep}gate_proj.weight_scale_2"));
        names.push(format!("{ep}up_proj.weight"));
        names.push(format!("{ep}up_proj.weight_scale"));
        names.push(format!("{ep}up_proj.weight_scale_2"));
        names.push(format!("{ep}down_proj.weight"));
        names.push(format!("{ep}down_proj.weight_scale"));
        names.push(format!("{ep}down_proj.weight_scale_2"));
    }
    names
}

pub(super) fn qwen4_moe_fp8_prefetch_names(
    inspector: &RealCheckpointInspector,
    lp: &str,
    layer_idx: usize,
    expert_start: usize,
    num_local_experts: usize,
) -> Vec<String> {
    let mut names = Vec::with_capacity(num_local_experts * 6);
    let prefix = format!("{lp}layers.{layer_idx}.mlp.");
    for local_e in 0..num_local_experts {
        let global_e = expert_start + local_e;
        let ep = format!("{prefix}experts.{global_e}.");
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let wn = format!("{ep}{proj}.weight");
            if let Some(sn) = inspector.resolve_fp8_scale_name(&wn) {
                names.push(sn);
            }
            names.push(wn);
        }
    }
    names
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_moe_nvfp4_layer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    prefix: &str,
    expert_start: usize,
    num_local_experts: usize,
    inter_start: usize,
    local_inter: usize,
    shared_inter_start: usize,
    shared_inter_local: usize,
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    build_vec4: bool,
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
    prefetched: Option<&PrefetchedLayerRaw>,
) -> Result<MoeLayerWeights> {
    // Fuse `router_gate [256, 2048]` + `shared_expert_gate [1, 2048]` into `[257, 2048]`,
    // zero-padded in GPU memory to `[QWEN4_ROUTER_SG_PADDED_N (264), 2048]` for 8-row HMMA
    // Tensor Core alignment (on-disk `.sm75pack` v2 stays strictly `[257, 2048]`).
    let (mut router_cat, _, _) = decode_rows_f16(
        inspector,
        &format!("{prefix}gate.weight"),
        &[(0, 256)],
    )?;
    let (sg_f16, _, _) = decode_rows_f16(
        inspector,
        &format!("{prefix}shared_expert_gate.weight"),
        &[(0, 1)],
    )?;
    router_cat.extend_from_slice(&sg_f16);
    if router_cat.len() == 257 * QWEN4_HIDDEN_SIZE {
        router_cat.resize(QWEN4_ROUTER_SG_PADDED_N * QWEN4_HIDDEN_SIZE, 0u16);
    }
    let router_and_shared_gate = upload_f16(runtime, &router_cat)?;

    let k_h = QWEN4_HIDDEN_SIZE;
    let w13_n = 2 * local_inter;
    let w13_k_bytes = k_h / 2;
    let w13_g_k = k_h / 16;

    let w2_n = k_h;
    let w2_k_bytes = local_inter / 2;
    let w2_g_k = local_inter / 16;

    // Contract C-502: Rayon-parallel per-expert NVFP4 slicing, scale fusion, and Humming
    // 8x8 scale transform across all local experts (100% deterministic index order).
    let expert_chunks: Vec<(Vec<u8>, Vec<u8>, Vec<u8>, f32, Vec<u8>, Vec<u8>, Vec<u8>, f32)> =
        (0..num_local_experts)
            .into_par_iter()
            .map(|local_e| -> Result<_> {
                let global_e = expert_start + local_e;
                let ep = format!("{prefix}experts.{global_e}.");

                let (gw, _, _) = inspector
                    .read_tensor_bytes_with_prefetch(&format!("{ep}gate_proj.weight"), prefetched)?;
                let (gs, _, _) = inspector.read_tensor_bytes_with_prefetch(
                    &format!("{ep}gate_proj.weight_scale"),
                    prefetched,
                )?;
                let gs2 = read_scalar_f32_with_prefetch(
                    inspector,
                    &format!("{ep}gate_proj.weight_scale_2"),
                    prefetched,
                )?;

                let (uw, _, _) = inspector
                    .read_tensor_bytes_with_prefetch(&format!("{ep}up_proj.weight"), prefetched)?;
                let (us, _, _) = inspector.read_tensor_bytes_with_prefetch(
                    &format!("{ep}up_proj.weight_scale"),
                    prefetched,
                )?;
                let us2 = read_scalar_f32_with_prefetch(
                    inspector,
                    &format!("{ep}up_proj.weight_scale_2"),
                    prefetched,
                )?;

                let gw_sl = &gw[inter_start * w13_k_bytes..(inter_start + local_inter) * w13_k_bytes];
                let uw_sl = &uw[inter_start * w13_k_bytes..(inter_start + local_inter) * w13_k_bytes];
                let mut e_w13_raw = Vec::with_capacity(w13_n * w13_k_bytes);
                e_w13_raw.extend_from_slice(gw_sl);
                e_w13_raw.extend_from_slice(uw_sl);

                let gs_sl = &gs[inter_start * w13_g_k..(inter_start + local_inter) * w13_g_k];
                let us_sl = &us[inter_start * w13_g_k..(inter_start + local_inter) * w13_g_k];
                let (cat_s, s2_fused) = fuse_nvfp4_w13_scales(gs_sl, gs2, us_sl, us2);
                let transformed_w13_s =
                    transform_humming_nvfp4_weight_scale(&cat_s, w13_n, w13_g_k)?;
                let e_w13_s_raw = if build_vec4 { cat_s } else { Vec::new() };

                let (dw, _, dshape) = inspector
                    .read_tensor_bytes_with_prefetch(&format!("{ep}down_proj.weight"), prefetched)?;
                let (ds, _, _) = inspector.read_tensor_bytes_with_prefetch(
                    &format!("{ep}down_proj.weight_scale"),
                    prefetched,
                )?;
                let ds2 = read_scalar_f32_with_prefetch(
                    inspector,
                    &format!("{ep}down_proj.weight_scale_2"),
                    prefetched,
                )?;

                let full_w2_k_bytes = dshape.get(1).copied().unwrap_or(w2_k_bytes);
                let full_w2_g_k = (full_w2_k_bytes * 2) / 16;
                let (e_w2_raw, e_w2_s_raw, transformed_w2_s) =
                    if inter_start == 0 && w2_k_bytes == full_w2_k_bytes {
                        let ts = transform_humming_nvfp4_weight_scale(ds, w2_n, w2_g_k)?;
                        (
                            dw.to_vec(),
                            if build_vec4 { ds.to_vec() } else { Vec::new() },
                            ts,
                        )
                    } else {
                        let mut e_w2 = Vec::with_capacity(w2_n * w2_k_bytes);
                        let mut ds_sliced = Vec::with_capacity(w2_n * w2_g_k);
                        let col_b0 = inter_start / 2;
                        let col_b1 = col_b0 + w2_k_bytes;
                        let g0 = inter_start / 16;
                        let g1 = g0 + w2_g_k;
                        for r in 0..w2_n {
                            e_w2.extend_from_slice(
                                &dw[r * full_w2_k_bytes + col_b0..r * full_w2_k_bytes + col_b1],
                            );
                            ds_sliced
                                .extend_from_slice(&ds[r * full_w2_g_k + g0..r * full_w2_g_k + g1]);
                        }
                        let ts = transform_humming_nvfp4_weight_scale(&ds_sliced, w2_n, w2_g_k)?;
                        (
                            e_w2,
                            if build_vec4 { ds_sliced } else { Vec::new() },
                            ts,
                        )
                    };

                Ok((
                    e_w13_raw,
                    transformed_w13_s,
                    e_w13_s_raw,
                    s2_fused,
                    e_w2_raw,
                    transformed_w2_s,
                    e_w2_s_raw,
                    ds2,
                ))
            })
            .collect::<Result<Vec<_>>>()?;

    let mut w13_raw = Vec::with_capacity(num_local_experts * w13_n * w13_k_bytes);
    let mut w13_scale_all = Vec::with_capacity(num_local_experts * w13_n * w13_g_k);
    let mut w13_scale_raw_all = if build_vec4 {
        Vec::with_capacity(num_local_experts * w13_n * w13_g_k)
    } else {
        Vec::new()
    };
    let mut w13_scale2_all = Vec::with_capacity(num_local_experts);

    let mut w2_raw = Vec::with_capacity(num_local_experts * w2_n * w2_k_bytes);
    let mut w2_scale_all = Vec::with_capacity(num_local_experts * w2_n * w2_g_k);
    let mut w2_scale_raw_all = if build_vec4 {
        Vec::with_capacity(num_local_experts * w2_n * w2_g_k)
    } else {
        Vec::new()
    };
    let mut w2_scale2_all = Vec::with_capacity(num_local_experts);

    for (ew13, es13, es13_raw, s2_13, ew2, es2, es2_raw, s2_2) in expert_chunks {
        w13_raw.extend_from_slice(&ew13);
        w13_scale_all.extend_from_slice(&es13);
        if build_vec4 {
            w13_scale_raw_all.extend_from_slice(&es13_raw);
        }
        w13_scale2_all.push(s2_13);

        w2_raw.extend_from_slice(&ew2);
        w2_scale_all.extend_from_slice(&es2);
        if build_vec4 {
            w2_scale_raw_all.extend_from_slice(&es2_raw);
        }
        w2_scale2_all.push(s2_2);
    }

    // Batch BOTH w13 and w2 NVFP4 Humming + vec4 repacks into ONE `stream.synchronize()` per layer
    // via RAII `DeferredSyncDrop` (zero premature free of `d_src`/`d_s_raw`, 2x fewer GPU syncs).
    let mut repack_guard = DeferredSyncDrop::new(stream);

    let (w13_repacked, w13_vec4, w13_scale_vec4) = {
        let d_src = upload_bytes(runtime, &w13_raw)?;
        let d_dst = runtime.alloc_device(w13_raw.len())?;
        let rargs = Sm75HummingRepackArgs {
            src_weight: d_src.as_ptr(),
            dst_repacked: d_dst.raw_mut_ptr(),
            num_experts: num_local_experts as i32,
            shape_n: w13_n as i32,
            shape_k: k_h as i32,
            weight_bits: 4,
        };
        unsafe {
            aot.humming_repack_weight(&rargs, stream.raw())?;
        }
        let (v4, sv4) = if build_vec4 {
            let d_s_raw = upload_bytes(runtime, &w13_scale_raw_all)?;
            let d_v4 = runtime.alloc_device(w13_raw.len())?;
            let d_sv4 = runtime.alloc_device(w13_scale_raw_all.len())?;
            unsafe {
                aot.nvfp4_repack_vec4(
                    d_src.as_ptr() as *const u8,
                    d_s_raw.as_ptr() as *const u8,
                    d_v4.raw_mut_ptr(),
                    d_sv4.raw_mut_ptr(),
                    num_local_experts as i32,
                    w13_n as i32,
                    k_h as i32,
                    1,
                    stream.raw(),
                )?;
            }
            repack_guard.keep(d_s_raw);
            (Some(d_v4), Some(d_sv4))
        } else {
            (None, None)
        };
        repack_guard.keep(d_src);
        (d_dst, v4, sv4)
    };

    let (w2_repacked, w2_vec4, w2_scale_vec4) = {
        let d_src = upload_bytes(runtime, &w2_raw)?;
        let d_dst = runtime.alloc_device(w2_raw.len())?;
        let rargs = Sm75HummingRepackArgs {
            src_weight: d_src.as_ptr(),
            dst_repacked: d_dst.raw_mut_ptr(),
            num_experts: num_local_experts as i32,
            shape_n: w2_n as i32,
            shape_k: local_inter as i32,
            weight_bits: 4,
        };
        unsafe {
            aot.humming_repack_weight(&rargs, stream.raw())?;
        }
        let (v4, sv4) = if build_vec4 {
            let d_s_raw = upload_bytes(runtime, &w2_scale_raw_all)?;
            let d_v4 = runtime.alloc_device(w2_raw.len())?;
            let d_sv4 = runtime.alloc_device(w2_scale_raw_all.len())?;
            unsafe {
                aot.nvfp4_repack_vec4(
                    d_src.as_ptr() as *const u8,
                    d_s_raw.as_ptr() as *const u8,
                    d_v4.raw_mut_ptr(),
                    d_sv4.raw_mut_ptr(),
                    num_local_experts as i32,
                    w2_n as i32,
                    local_inter as i32,
                    0,
                    stream.raw(),
                )?;
            }
            repack_guard.keep(d_s_raw);
            (Some(d_v4), Some(d_sv4))
        } else {
            (None, None)
        };
        repack_guard.keep(d_src);
        (d_dst, v4, sv4)
    };

    let w13_scale = upload_bytes(runtime, &w13_scale_all)?;
    let w13_scale2 = upload_f32(runtime, &w13_scale2_all)?;
    let w2_scale = upload_bytes(runtime, &w2_scale_all)?;
    let w2_scale2 = upload_f32(runtime, &w2_scale2_all)?;
    repack_guard.sync_and_release()?;

    let sh_range = [(shared_inter_start, shared_inter_start + shared_inter_local)];
    let (sh_g_host, _, _) = decode_rows_host(
        inspector,
        &format!("{prefix}shared_expert.gate_proj.weight"),
        &sh_range,
    )?;
    let (sh_u_host, _, _) = decode_rows_host(
        inspector,
        &format!("{prefix}shared_expert.up_proj.weight"),
        &sh_range,
    )?;
    let sh_w13_host = SlicedWeightHost::concat(sh_g_host, sh_u_host);
    let shared_w13 = quantize_and_upload_qwen4_dense_weight(
        runtime,
        &format!("{prefix}shared_expert.gate_up_proj.weight"),
        sh_w13_host,
        2 * shared_inter_local,
        QWEN4_HIDDEN_SIZE,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?;

    let sh_down_name = format!("{prefix}shared_expert.down_proj.weight");
    let (sh_d_host, sh_d_n, sh_d_k) = decode_cols_host(
        inspector,
        &sh_down_name,
        shared_inter_start,
        shared_inter_start + shared_inter_local,
    )?;
    let shared_w2 = quantize_and_upload_qwen4_dense_weight(
        runtime,
        &sh_down_name,
        sh_d_host,
        sh_d_n,
        sh_d_k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?;

    Ok(MoeLayerWeights {
        router_and_shared_gate,
        routed: MoeRoutedExperts::Nvfp4 {
            w13_repacked,
            w13_scale,
            w13_scale2,
            w2_repacked,
            w2_scale,
            w2_scale2,
            w13_vec4,
            w13_scale_vec4,
            w2_vec4,
            w2_scale_vec4,
        },
        shared_w13,
        shared_w2,
        shared_inter_local,
    })
}

/// Load a `Qwen4-35B-A3B-FP8` MoE layer's local routed experts (`128x128` block-scaled FP8)
/// into Humming `m8n8k16` MoE Indexed `W8A8` (`[E_local, K/16, N, 16]` + `bs_perm`), with
/// automatic per-expert SQNR FP16 fallback for any expert below `int8_sqnr_min_db` and full
/// FP16 `w2` fallback when `local_inter < 128` (TP8+EP1).
#[allow(clippy::too_many_arguments)]
pub(super) fn load_moe_fp8_layer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    layer_idx: usize,
    expert_start: usize,
    num_local_experts: usize,
    inter_start: usize,
    local_inter: usize,
    shared_inter_start: usize,
    shared_inter_local: usize,
    fp8_block_size: (usize, usize),
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    use_native_fp8_dense: bool,
    rank: u32,
    native_fp8_dense: &mut HashMap<NativeFp8DenseKey, NativeFp8DenseWeight>,
    quant_summary: &mut Int8QuantSummary,
    prefetched: Option<&PrefetchedLayerRaw>,
) -> Result<MoeLayerWeights> {
    // Router gate & shared expert gate are permanently FP16 (Category 1 never-quantize lock),
    // zero-padded in GPU memory to `[QWEN4_ROUTER_SG_PADDED_N (264), 2048]` for 8-row HMMA alignment.
    let (mut router_cat, _, _) = decode_rows_f16(
        inspector,
        &format!("{prefix}gate.weight"),
        &[(0, 256)],
    )?;
    let (sg_f16, _, _) = decode_rows_f16(
        inspector,
        &format!("{prefix}shared_expert_gate.weight"),
        &[(0, 1)],
    )?;
    router_cat.extend_from_slice(&sg_f16);
    if router_cat.len() == 257 * QWEN4_HIDDEN_SIZE {
        router_cat.resize(QWEN4_ROUTER_SG_PADDED_N * QWEN4_HIDDEN_SIZE, 0u16);
    }
    let router_and_shared_gate = upload_f16(runtime, &router_cat)?;

    let experts_prefix = format!("{prefix}experts");
    let expert_ids: Vec<usize> = (expert_start..expert_start + num_local_experts).collect();
    let sample_gate_name = format!("{experts_prefix}.{expert_start}.gate_proj.weight");
    let full_inter = inspector
        .tensor_meta(&sample_gate_name)
        .ok_or_else(|| Sm75Error::Loader(format!("missing FP8 expert '{sample_gate_name}'")))?
        .shape[0];
    let is_full_inter = inter_start == 0 && local_inter == full_inter;

    // 1. Load & quantize `w13 = [gate_proj; up_proj]` (`[E_local, 2*local_inter, 2048]`).
    let w13_bank = if is_full_inter {
        let gate_bank = inspector.load_fp8_expert_bank_int8_g128_with_prefetch(
            &experts_prefix,
            "gate_proj",
            &expert_ids,
            fp8_block_size,
            has_humming_int8,
            int8_sqnr_min_db,
            prefetched,
        )?;
        let up_bank = inspector.load_fp8_expert_bank_int8_g128_with_prefetch(
            &experts_prefix,
            "up_proj",
            &expert_ids,
            fp8_block_size,
            has_humming_int8,
            int8_sqnr_min_db,
            prefetched,
        )?;
        concat_int8_expert_banks_along_n(&gate_bank, &up_bank)?
    } else {
        // TP-within-EP slicing along `N` (`inter_start..inter_start+local_inter`).
        let mut gate_slices: Vec<(Vec<u8>, Vec<u8>, SafeDType, Vec<usize>, String)> =
            Vec::with_capacity(num_local_experts);
        let mut up_slices: Vec<(Vec<u8>, Vec<u8>, SafeDType, Vec<usize>, String)> =
            Vec::with_capacity(num_local_experts);
        for &gid in &expert_ids {
            for (proj, dst) in [("gate_proj", &mut gate_slices), ("up_proj", &mut up_slices)] {
                let wn = format!("{experts_prefix}.{gid}.{proj}.weight");
                let sn = inspector.resolve_fp8_scale_name(&wn).ok_or_else(|| {
                    Sm75Error::Loader(format!("FP8 expert '{wn}' missing scale tensor"))
                })?;
                let (wb, _wdt, wshape) =
                    inspector.read_tensor_bytes_with_prefetch(&wn, prefetched)?;
                let (sb, sdt, sshape) =
                    inspector.read_tensor_bytes_with_prefetch(&sn, prefetched)?;
                let cols = wshape[1];
                let w_sl = wb[inter_start * cols..(inter_start + local_inter) * cols].to_vec();
                let (s_sl, s_shape) = if sshape.len() == 2 {
                    let sr = sshape[0].max(1);
                    let sc = sshape[1].max(1);
                    let br = wshape[0].div_ceil(sr).max(1);
                    let r0 = inter_start / br;
                    let r1 = (inter_start + local_inter).div_ceil(br).min(sr);
                    let esz = sdt.element_bytes();
                    (
                        sb[r0 * sc * esz..r1 * sc * esz].to_vec(),
                        vec![r1.saturating_sub(r0).max(1), sc],
                    )
                } else {
                    (sb.to_vec(), sshape)
                };
                dst.push((w_sl, s_sl, sdt, s_shape, wn));
            }
        }
        let g_srcs: Vec<Fp8ExpertSource<'_>> = gate_slices
            .iter()
            .enumerate()
            .map(|(i, (w, s, dt, sh, nm))| Fp8ExpertSource {
                expert_id: expert_ids[i],
                name: nm.as_str(),
                weight_fp8: w.as_slice(),
                scale_inv_bytes: s.as_slice(),
                scale_dtype: *dt,
                scale_shape: sh.as_slice(),
            })
            .collect();
        let u_srcs: Vec<Fp8ExpertSource<'_>> = up_slices
            .iter()
            .enumerate()
            .map(|(i, (w, s, dt, sh, nm))| Fp8ExpertSource {
                expert_id: expert_ids[i],
                name: nm.as_str(),
                weight_fp8: w.as_slice(),
                scale_inv_bytes: s.as_slice(),
                scale_dtype: *dt,
                scale_shape: sh.as_slice(),
            })
            .collect();
        let gb = quantize_fp8_expert_bank_to_int8_g128_flat(
            &g_srcs,
            local_inter,
            QWEN4_HIDDEN_SIZE,
            fp8_block_size,
            has_humming_int8,
            int8_sqnr_min_db,
        )?;
        let ub = quantize_fp8_expert_bank_to_int8_g128_flat(
            &u_srcs,
            local_inter,
            QWEN4_HIDDEN_SIZE,
            fp8_block_size,
            has_humming_int8,
            int8_sqnr_min_db,
        )?;
        concat_int8_expert_banks_along_n(&gb, &ub)?
    };

    let mut fallback_w13_fp16 = Vec::new();
    for &failed_gid in &w13_bank.failed_experts {
        if let Some(local_e) = expert_ids.iter().position(|&id| id == failed_gid) {
            let ep = format!("{experts_prefix}.{failed_gid}.");
            let range = [(inter_start, inter_start + local_inter)];
            let (mut g_f16, _, _) =
                decode_rows_f16(inspector, &format!("{ep}gate_proj.weight"), &range)?;
            let (u_f16, _, _) =
                decode_rows_f16(inspector, &format!("{ep}up_proj.weight"), &range)?;
            g_f16.extend_from_slice(&u_f16);
            fallback_w13_fp16.push((local_e, upload_f16(runtime, &g_f16)?));
            quant_summary.fp16_fallback_tensors += 1;
        }
    }
    quant_summary.quantized_tensors += num_local_experts;
    if w13_bank.min_sqnr_db.is_finite() {
        quant_summary.min_sqnr_db = quant_summary.min_sqnr_db.min(w13_bank.min_sqnr_db);
    }

    let w13_qweight = upload_bytes(runtime, bytemuck::cast_slice(&w13_bank.qweight_flat))?;
    let w13_scale = upload_f32(runtime, &w13_bank.w_scale)?;
    let w13_bs_humming = w13_bank.bs_is_humming_layout;

    // 2. Load & quantize `w2 = down_proj` (`[E_local, 2048, local_inter]`).
    let mut fallback_w2_fp16 = Vec::new();
    let (w2_qweight, w2_scale, w2_bs_humming, w2_fp16_only) =
        if local_inter < INT8_GROUP_SIZE || (local_inter % INT8_GROUP_SIZE) != 0 {
            static WARNED_FP8_W2_FP16: AtomicBool = AtomicBool::new(false);
            if rank == 0
                && !WARNED_FP8_W2_FP16.swap(true, std::sync::atomic::Ordering::Relaxed)
            {
                tracing::warn!(
                    prefix,
                    local_inter,
                    int8_group_size = INT8_GROUP_SIZE,
                    num_local_experts,
                    "Qwen4-FP8 MoE w2 falling back to w2_fp16_only (FP8 TP8+EP1 local_inter < 128): adds ~1.28 GiB/GPU VRAM and ~40 host syncs/tok; pass --expert-parallel-size 4 or 8 to restore full INT8 Group128 MoE throughput"
                );
            }
            let mut all_f16 =
                Vec::with_capacity(num_local_experts * QWEN4_HIDDEN_SIZE * local_inter);
            for &gid in &expert_ids {
                let dn = format!("{experts_prefix}.{gid}.down_proj.weight");
                let (d_f16, _, _) =
                    decode_cols_f16(inspector, &dn, inter_start, inter_start + local_inter)?;
                all_f16.extend_from_slice(&d_f16);
            }
            quant_summary.fp16_fallback_tensors += num_local_experts;
            (None, None, false, Some(upload_f16(runtime, &all_f16)?))
        } else {
            let w2_bank = if is_full_inter {
                inspector.load_fp8_expert_bank_int8_g128_with_prefetch(
                    &experts_prefix,
                    "down_proj",
                    &expert_ids,
                    fp8_block_size,
                    has_humming_int8,
                    int8_sqnr_min_db,
                    prefetched,
                )?
            } else {
                let mut down_slices: Vec<(Vec<u8>, Vec<u8>, SafeDType, Vec<usize>, String)> =
                    Vec::with_capacity(num_local_experts);
                for &gid in &expert_ids {
                    let wn = format!("{experts_prefix}.{gid}.down_proj.weight");
                    let sn = inspector.resolve_fp8_scale_name(&wn).ok_or_else(|| {
                        Sm75Error::Loader(format!("FP8 expert '{wn}' missing scale tensor"))
                    })?;
                    let (wb, _wdt, wshape) =
                        inspector.read_tensor_bytes_with_prefetch(&wn, prefetched)?;
                    let (sb, sdt, sshape) =
                        inspector.read_tensor_bytes_with_prefetch(&sn, prefetched)?;
                    let rows = wshape[0];
                    let cols = wshape[1];
                    let mut w_sl = Vec::with_capacity(rows * local_inter);
                    for r in 0..rows {
                        w_sl.extend_from_slice(
                            &wb[r * cols + inter_start..r * cols + inter_start + local_inter],
                        );
                    }
                    let (s_sl, s_shape) = if sshape.len() == 2 {
                        let sr = sshape[0].max(1);
                        let sc = sshape[1].max(1);
                        let bc = cols.div_ceil(sc).max(1);
                        let c0 = inter_start / bc;
                        let c1 = (inter_start + local_inter).div_ceil(bc).min(sc);
                        let esz = sdt.element_bytes();
                        let new_sc = c1.saturating_sub(c0).max(1);
                        let mut out_s = Vec::with_capacity(sr * new_sc * esz);
                        for r in 0..sr {
                            out_s.extend_from_slice(
                                &sb[(r * sc + c0) * esz..(r * sc + c1) * esz],
                            );
                        }
                        (out_s, vec![sr, new_sc])
                    } else {
                        (sb.to_vec(), sshape)
                    };
                    down_slices.push((w_sl, s_sl, sdt, s_shape, wn));
                }
                let d_srcs: Vec<Fp8ExpertSource<'_>> = down_slices
                    .iter()
                    .enumerate()
                    .map(|(i, (w, s, dt, sh, nm))| Fp8ExpertSource {
                        expert_id: expert_ids[i],
                        name: nm.as_str(),
                        weight_fp8: w.as_slice(),
                        scale_inv_bytes: s.as_slice(),
                        scale_dtype: *dt,
                        scale_shape: sh.as_slice(),
                    })
                    .collect();
                quantize_fp8_expert_bank_to_int8_g128_flat(
                    &d_srcs,
                    QWEN4_HIDDEN_SIZE,
                    local_inter,
                    fp8_block_size,
                    has_humming_int8,
                    int8_sqnr_min_db,
                )?
            };

            for &failed_gid in &w2_bank.failed_experts {
                if let Some(local_e) = expert_ids.iter().position(|&id| id == failed_gid) {
                    let dn = format!("{experts_prefix}.{failed_gid}.down_proj.weight");
                    let (d_f16, _, _) = if is_full_inter {
                        let (wb, wm) = inspector.read_tensor_bytes(&dn)?;
                        let (svals, sc, br, bc) =
                            read_fp8_scale_info(inspector, &dn, wm.shape[0], wm.shape[1])?;
                        let _ = sc;
                        (
                            dequant_fp8_block_to_f16_bits(
                                wb,
                                &svals,
                                wm.shape[0],
                                wm.shape[1],
                                br,
                                bc,
                            )?,
                            wm.shape[0],
                            wm.shape[1],
                        )
                    } else {
                        decode_cols_f16(
                            inspector,
                            &dn,
                            inter_start,
                            inter_start + local_inter,
                        )?
                    };
                    fallback_w2_fp16.push((local_e, upload_f16(runtime, &d_f16)?));
                    quant_summary.fp16_fallback_tensors += 1;
                }
            }
            quant_summary.quantized_tensors += num_local_experts;
            if w2_bank.min_sqnr_db.is_finite() {
                quant_summary.min_sqnr_db = quant_summary.min_sqnr_db.min(w2_bank.min_sqnr_db);
            }

            let q = upload_bytes(runtime, bytemuck::cast_slice(&w2_bank.qweight_flat))?;
            let s = upload_f32(runtime, &w2_bank.w_scale)?;
            (Some(q), Some(s), w2_bank.bs_is_humming_layout, None)
        };

    if rank == 0 && (!fallback_w13_fp16.is_empty() || !fallback_w2_fp16.is_empty()) {
        tracing::warn!(
            prefix,
            w13_fallbacks = fallback_w13_fp16.len(),
            w2_fallbacks = fallback_w2_fp16.len(),
            "Qwen4-FP8 MoE layer promoted SQNR-failing experts to exact FP16 fallback"
        );
    }

    // 3. Shared Expert (native FP8 Prefill fast path or Wave R1-B.2 INT8 Group128 + cuBLASLt).
    let sh_range = [(shared_inter_start, shared_inter_start + shared_inter_local)];
    let sh_gate_name = format!("{prefix}shared_expert.gate_proj.weight");
    let sh_up_name = format!("{prefix}shared_expert.up_proj.weight");
    let shared_w13 = if use_native_fp8_dense {
        if let Some(w_fp8) = try_load_native_fp8_concat_row_ranges(
            inspector,
            runtime,
            &sh_gate_name,
            &sh_up_name,
            &sh_range,
            fp8_block_size,
        )? {
            native_fp8_dense.insert((layer_idx, FP8_DENSE_SH_W13), w_fp8);
            DenseLinearWeight::Fp16(runtime.alloc_device(16)?)
        } else {
            let (sh_g_host, _, _) =
                decode_rows_host(inspector, &sh_gate_name, &sh_range)?;
            let (sh_u_host, _, _) =
                decode_rows_host(inspector, &sh_up_name, &sh_range)?;
            let sh_w13_host = SlicedWeightHost::concat(sh_g_host, sh_u_host);
            quantize_and_upload_qwen4_dense_weight(
                runtime,
                &format!("{prefix}shared_expert.gate_up_proj.weight"),
                sh_w13_host,
                2 * shared_inter_local,
                QWEN4_HIDDEN_SIZE,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                quant_summary,
            )?
        }
    } else {
        let (sh_g_host, _, _) =
            decode_rows_host(inspector, &sh_gate_name, &sh_range)?;
        let (sh_u_host, _, _) =
            decode_rows_host(inspector, &sh_up_name, &sh_range)?;
        let sh_w13_host = SlicedWeightHost::concat(sh_g_host, sh_u_host);
        quantize_and_upload_qwen4_dense_weight(
            runtime,
            &format!("{prefix}shared_expert.gate_up_proj.weight"),
            sh_w13_host,
            2 * shared_inter_local,
            QWEN4_HIDDEN_SIZE,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            quant_summary,
        )?
    };

    let sh_down_name = format!("{prefix}shared_expert.down_proj.weight");
    let shared_w2 = if use_native_fp8_dense {
        if let Some(w_fp8) = try_load_native_fp8_col_range(
            inspector,
            runtime,
            &sh_down_name,
            shared_inter_start,
            shared_inter_start + shared_inter_local,
            fp8_block_size,
        )? {
            native_fp8_dense.insert((layer_idx, FP8_DENSE_SH_W2), w_fp8);
            DenseLinearWeight::Fp16(runtime.alloc_device(16)?)
        } else {
            let (sh_d_host, sh_d_n, sh_d_k) = decode_cols_host(
                inspector,
                &sh_down_name,
                shared_inter_start,
                shared_inter_start + shared_inter_local,
            )?;
            quantize_and_upload_qwen4_dense_weight(
                runtime,
                &sh_down_name,
                sh_d_host,
                sh_d_n,
                sh_d_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                quant_summary,
            )?
        }
    } else {
        let (sh_d_host, sh_d_n, sh_d_k) = decode_cols_host(
            inspector,
            &sh_down_name,
            shared_inter_start,
            shared_inter_start + shared_inter_local,
        )?;
        quantize_and_upload_qwen4_dense_weight(
            runtime,
            &sh_down_name,
            sh_d_host,
            sh_d_n,
            sh_d_k,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            quant_summary,
        )?
    };

    Ok(MoeLayerWeights {
        router_and_shared_gate,
        routed: MoeRoutedExperts::Int8Group128 {
            w13_qweight,
            w13_scale,
            w13_bs_humming,
            w2_qweight,
            w2_scale,
            w2_bs_humming,
            fallback_w13_fp16,
            fallback_w2_fp16,
            w2_fp16_only,
        },
        shared_w13,
        shared_w2,
        shared_inter_local,
    })
}

/// Read an entire checkpoint tensor (1D/2D/5D BF16/FP16/F32/FP8) as flattened FP16 bits.
pub(super) fn read_tensor_flat_f16(
    inspector: &RealCheckpointInspector,
    name: &str,
) -> Result<(Vec<u16>, Vec<usize>)> {
    let (raw, meta) = inspector.read_tensor_bytes(name)?;
    let numel: usize = meta.shape.iter().product();
    let vals = match meta.dtype {
        SafeDType::F16 => raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect(),
        SafeDType::BF16 => raw
            .chunks_exact(2)
            .map(|c| f32_to_f16_bits_clamped(bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]))))
            .collect(),
        SafeDType::F32 => raw
            .chunks_exact(4)
            .map(|c| f32_to_f16_bits_clamped(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect(),
        SafeDType::F8E4M3 => {
            let rows = meta.shape.first().copied().unwrap_or(1).max(1);
            let cols = (numel / rows).max(1);
            let (svals, _sc, br, bc) = read_fp8_scale_info(inspector, name, rows, cols)?;
            dequant_fp8_block_to_f16_bits(raw, &svals, rows, cols, br, bc)?
        }
        other => {
            return Err(Sm75Error::Loader(format!(
                "unsupported ViT tensor dtype {other:?} for '{name}'"
            )));
        }
    };
    Ok((vals, meta.shape.clone()))
}

pub(super) fn read_opt_tensor_flat_f16(
    inspector: &RealCheckpointInspector,
    name: &str,
) -> Result<Option<Vec<u16>>> {
    if !inspector.has_tensor(name) {
        return Ok(None);
    }
    let (v, _) = read_tensor_flat_f16(inspector, name)?;
    Ok(Some(v))
}

/// Shared real-weight SM75 GPU `Qwen3VisionTransformer` loader used by both `Qwen4FullGpuRunner`
/// (`out_hidden_size = 2048`) and `Qwen38FullGpuRunner` (`out_hidden_size = 5120`), supporting
/// 1..=8 images and optional DeepStack mergers via `VisionWeightKeys::qwen_default()` on `device_id` (G06).
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_qwen_vision_transformer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Arc<Sm75AotLibrary>,
    device_id: i32,
    visual_prefix: Option<&str>,
    default_out_hidden: usize,
    max_images_per_prompt: u32,
    mode: VisionResidencyMode,
) -> Result<Option<Qwen3VisionTransformer>> {
    if !mode.is_enabled() {
        return Ok(None);
    }
    let keys = match visual_prefix {
        Some(p) if !p.is_empty() => VisionWeightKeys::new(p),
        _ => VisionWeightKeys::qwen_default(),
    };
    if !inspector.has_tensor(&keys.patch_embed_proj_weight()) {
        return Ok(None);
    }

    let vit = if let Some(cfg_str) = inspector.read_config_json()? {
        match Qwen3VisionTransformer::from_config_json(&cfg_str) {
            Ok(v) => v,
            Err(_) => {
                if default_out_hidden >= 5120 {
                    Qwen3VisionTransformer::qwen38_default()?
                } else {
                    Qwen3VisionTransformer::qwen4_default()?
                }
            }
        }
    } else if default_out_hidden >= 5120 {
        Qwen3VisionTransformer::qwen38_default()?
    } else {
        Qwen3VisionTransformer::qwen4_default()?
    };
    let vit = vit.with_max_images(max_images_per_prompt.clamp(1, sm75_vision::MAX_VISION_IMAGES))?;
    let geom = vit.geometry().clone();

    let (patch_embed_weight, _) = read_tensor_flat_f16(inspector, &keys.patch_embed_proj_weight())?;
    let patch_embed_bias = read_opt_tensor_flat_f16(inspector, &keys.patch_embed_proj_bias())?;
    let (pos_table, pos_shape) = read_tensor_flat_f16(inspector, &keys.pos_embed_weight())?;
    let num_pos_entries = pos_shape.first().copied().unwrap_or(2304);
    let side = (num_pos_entries as f64).sqrt().round() as u32;
    let (table_grid_h, table_grid_w) = if (side as usize) * (side as usize) == num_pos_entries && side > 0 {
        (side, side)
    } else {
        (48u32, (num_pos_entries / 48).max(1) as u32)
    };

    let mut layers = Vec::with_capacity(geom.depth as usize);
    for l in 0..geom.depth {
        layers.push(VisionLayerHostWeights {
            norm1_weight: read_tensor_flat_f16(inspector, &keys.block_norm1_weight(l))?.0,
            norm1_bias: read_opt_tensor_flat_f16(inspector, &keys.block_norm1_bias(l))?,
            qkv_weight: read_tensor_flat_f16(inspector, &keys.block_attn_qkv_weight(l))?.0,
            qkv_bias: read_opt_tensor_flat_f16(inspector, &keys.block_attn_qkv_bias(l))?,
            proj_weight: read_tensor_flat_f16(inspector, &keys.block_attn_proj_weight(l))?.0,
            proj_bias: read_opt_tensor_flat_f16(inspector, &keys.block_attn_proj_bias(l))?,
            norm2_weight: read_tensor_flat_f16(inspector, &keys.block_norm2_weight(l))?.0,
            norm2_bias: read_opt_tensor_flat_f16(inspector, &keys.block_norm2_bias(l))?,
            mlp_fc1_weight: read_tensor_flat_f16(inspector, &keys.block_mlp_fc1_weight(l))?.0,
            mlp_fc1_bias: read_opt_tensor_flat_f16(inspector, &keys.block_mlp_fc1_bias(l))?,
            mlp_fc2_weight: read_tensor_flat_f16(inspector, &keys.block_mlp_fc2_weight(l))?.0,
            mlp_fc2_bias: read_opt_tensor_flat_f16(inspector, &keys.block_mlp_fc2_bias(l))?,
        });
    }

    let merger = VisionMergerHostWeights {
        use_postshuffle_norm: false,
        norm_weight: read_tensor_flat_f16(inspector, &keys.merger_norm_weight())?.0,
        norm_bias: read_opt_tensor_flat_f16(inspector, &keys.merger_norm_bias())?,
        fc1_weight: read_tensor_flat_f16(inspector, &keys.merger_fc1_weight())?.0,
        fc1_bias: read_opt_tensor_flat_f16(inspector, &keys.merger_fc1_bias())?,
        fc2_weight: read_tensor_flat_f16(inspector, &keys.merger_fc2_weight())?.0,
        fc2_bias: read_opt_tensor_flat_f16(inspector, &keys.merger_fc2_bias())?,
    };

    let mut deepstack_mergers = Vec::new();
    for (tap_idx, &layer_idx) in geom.deepstack_visual_indexes.iter().enumerate() {
        if inspector.has_tensor(&keys.deepstack_merger_norm_weight(tap_idx)) {
            deepstack_mergers.push((
                layer_idx,
                VisionMergerHostWeights {
                    use_postshuffle_norm: true,
                    norm_weight: read_tensor_flat_f16(
                        inspector,
                        &keys.deepstack_merger_norm_weight(tap_idx),
                    )?
                    .0,
                    norm_bias: read_opt_tensor_flat_f16(
                        inspector,
                        &keys.deepstack_merger_norm_bias(tap_idx),
                    )?,
                    fc1_weight: read_tensor_flat_f16(
                        inspector,
                        &keys.deepstack_merger_fc1_weight(tap_idx),
                    )?
                    .0,
                    fc1_bias: read_opt_tensor_flat_f16(
                        inspector,
                        &keys.deepstack_merger_fc1_bias(tap_idx),
                    )?,
                    fc2_weight: read_tensor_flat_f16(
                        inspector,
                        &keys.deepstack_merger_fc2_weight(tap_idx),
                    )?
                    .0,
                    fc2_bias: read_opt_tensor_flat_f16(
                        inspector,
                        &keys.deepstack_merger_fc2_bias(tap_idx),
                    )?,
                },
            ));
        }
    }

    let host_weights = VisionHostWeights {
        patch_embed_weight,
        patch_embed_bias,
        pos_table,
        table_grid_h,
        table_grid_w,
        layers,
        merger,
        deepstack_mergers,
    };

    let vit = vit.with_gpu_backend_for_mode(
        mode,
        Arc::clone(runtime),
        Arc::clone(aot),
        Arc::new(host_weights),
        DEFAULT_VIT_ARENA_BYTES,
        device_id,
    )?;
    Ok(Some(vit))
}



impl Qwen4FullGpuRunner {
    /// Load all 40 real layers for `ctx.rank` onto `ctx.device_id`, initialize Direct UVA DCP2/4
    /// and optional speculative GPU drafter (`DFlash2-7` / `MTP4`), then allocate per-rank QSA KV
    /// pools + GDN/PLE recurrent pools from remaining `cudaMemGetInfo` free VRAM.
    pub fn load_from_checkpoint(ctx: ModelExecutionContext) -> Result<Self> {
        let t0 = Instant::now();
        let config = ctx.config.clone();
        let geom = config.geometry();
        let rank = ctx.rank as usize;
        let device_id = ctx.device_id;
        let runtime = Arc::clone(&ctx.runtime);
        let aot = ctx.aot.clone().ok_or_else(|| {
            Sm75Error::Loader(
                "Qwen4FullGpuRunner requires libvllm_sm75_aot.so (Sm75AotLibrary)".to_string(),
            )
        })?;

        runtime.set_device(device_id)?;
        aot.sm75_aot_verify_device(device_id)?;

        let tp = config.topology.tp.max(1) as usize;
        let ep = config.topology.ep.max(1) as usize;
        let req_dcp = config.topology.dcp.max(1) as usize;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "rank={rank} >= tp={tp}"
            )));
        }
        if 16 % tp != 0 || 32 % tp != 0 || 256 % ep != 0 || 512 % tp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "unsupported Qwen4 sharding tp={tp}, ep={ep}"
            )));
        }
        if ep > tp || tp % ep != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "ep={ep} must divide tp={tp}"
            )));
        }

        let gdn_q_heads = 16 / tp;
        let gdn_v_heads = 32 / tp;
        let gdn_conv_ch = (2 * gdn_q_heads + gdn_v_heads) * 128;
        let qsa_q_heads = 16 / tp;
        let qsa_kv_heads = (2 / tp).max(1);
        let qsa_kv_rank = if tp >= 2 { (rank * 2) / tp } else { 0 };

        // Validate Direct UVA DCP2 (TP4) / DCP4 (TP8): DCP group must share a single KV head
        // and pack `dcp * qsa_q_heads <= 8` into SM75 WMMA `QSA_BLOCK_M = 8`!
        // G03: NEVER silently downgrade `dcp -> 1` (would desync EngineIsland page_size*dcp);
        // accept decoupled intra-PIX DCP (`ctx.dcp_peers_ready()`) or return explicit InvalidConfig!
        let dcp_peers_ok = ctx.dcp_peers_ready();
        let dcp = if req_dcp > 1 {
            if tp < req_dcp || tp % req_dcp != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Qwen4FullGpuRunner requires DCP={req_dcp} to divide TP={tp} (rank={rank})"
                )));
            }
            if (req_dcp * qsa_q_heads) > 8 || qsa_kv_heads != 1 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Qwen4FullGpuRunner requires (dcp * qsa_q_heads) <= 8 and qsa_kv_heads == 1 for DCP={req_dcp}, got qsa_q_heads={qsa_q_heads}, qsa_kv_heads={qsa_kv_heads} (tp={tp})"
                )));
            }
            if !dcp_peers_ok {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Qwen4FullGpuRunner requires initialized Direct UVA intra-PIX DCP peers for DCP={req_dcp} (rank={rank}, tp={tp}); refusing silent downgrade to dcp=1"
                )));
            }
            req_dcp
        } else {
            1
        };
        let dcp_rank = rank % dcp;

        let moe_num_local_experts = 256 / ep;
        let ep_rank = rank % ep;
        let moe_expert_start = ep_rank * moe_num_local_experts;
        let tp_within_ep = tp / ep;
        let tp_sub_rank = rank / ep;
        let moe_local_inter = 512 / tp_within_ep;
        let moe_inter_start = tp_sub_rank * moe_local_inter;

        let shared_inter_local = 512 / tp;
        let shared_inter_start = rank * shared_inter_local;

        let num_sms = runtime
            .device_info(device_id)
            .map(|d| d.multi_processor_count.max(1) as u32)
            .unwrap_or(56);

        let stream = ctx.stream;
        let cublas = runtime.create_cublas()?;
        cublas.set_stream(&stream)?;
        let tp_sync = ctx.tp_sync.unwrap_or_else(|| TpSyncState::new(tp));

        // Probe whether Humming SM75 AOT supports M-bucketed `block_m=64` for prefill MoE.
        let w13_bm = aot
            .humming_select_block_m(
                Sm75HummingGemmKind::MoeIndexed as i32,
                Sm75HummingWeightDType::Nvfp4E2M1 as i32,
                moe_num_local_experts as u32,
                2048,
                (2 * moe_local_inter) as u32,
                QWEN4_HIDDEN_SIZE as u32,
                0,
                0,
            )
            .unwrap_or(16);
        let w2_bm = aot
            .humming_select_block_m(
                Sm75HummingGemmKind::MoeIndexed as i32,
                Sm75HummingWeightDType::Nvfp4E2M1 as i32,
                moe_num_local_experts as u32,
                2048,
                QWEN4_HIDDEN_SIZE as u32,
                moe_local_inter as u32,
                1,
                0,
            )
            .unwrap_or(16);
        let has_humming_int8 =
            aot.has_humming_int8_gemm() && aot.humming_int8_registered_kernel_count() > 0;
        let dense_quant = config.dense_quant;
        let int8_sqnr_min_db = config.int8_sqnr_min_db;
        let effective_lm_head_quant = config.lm_head_quant;
        let decode_w8a8 = env_int8_decode_w8a8();
        let mut quant_summary = Int8QuantSummary::default();

        let inspector = RealCheckpointInspector::open(&config.model_path)?;
        let det = inspector.detect_model_arch();
        let (_recipe, fp8_block_size) = inspector
            .load_recipe()
            .unwrap_or_else(|_| (sm75_loader::ModeloptMixedRecipe::default_for_checkpoint(det.kind), (128, 128)));
        let is_qwen4_fp8 =
            det.kind == CheckpointKind::Qwen4Fp8 || det.moe_weight_dtype == Some(SafeDType::F8E4M3);
        let checkpoint_kind = if is_qwen4_fp8 {
            CheckpointKind::Qwen4Fp8
        } else {
            CheckpointKind::Qwen4Nvfp4
        };
        let humming_prefill_bm64_ok = if is_qwen4_fp8 {
            has_humming_int8
        } else {
            w13_bm == 64 && w2_bm == 64
        };
        let lp = det.lm_prefix.clone();
        let vision_prefix = if det.has_vision_encoder {
            det.visual_prefix.clone()
        } else {
            None
        };
        let num_layers = det.num_layers.max(QWEN4_NUM_LAYERS);
        let ple_layer_idx = det.ple_layer_index.unwrap_or(QWEN4_PLE_LAYER_IDX);

        let (free_before_weights, total_vram) = runtime.mem_get_info(device_id)?;
        let est_vec4_bytes = num_layers
            * moe_num_local_experts
            * ((2 * moe_local_inter) * (QWEN4_HIDDEN_SIZE / 2 + QWEN4_HIDDEN_SIZE / 16)
                + QWEN4_HIDDEN_SIZE * (moe_local_inter / 2 + moe_local_inter / 16));
        let use_skinny_vec4 = !is_qwen4_fp8
            && aot.has_skinny_moe_nvfp4()
            && (2 * moe_local_inter) % 32 == 0
            && QWEN4_HIDDEN_SIZE % 32 == 0
            && moe_local_inter % 32 == 0
            && resolve_skinny_moe_nvfp4_enabled(
                &config,
                total_vram,
                free_before_weights,
                est_vec4_bytes,
                tp,
            );

        let use_native_fp8_dense = is_qwen4_fp8 && env_native_fp8_dense_enabled();

        // Probe V3 `.sm75pack` warm-restart cache gated strictly on `PACK_WEIGHT_LAYOUT_VERSION`:
        // - Canonicalizes dense-only INT8 flags when dense/lm_head are FP16, while PRESERVING
        //   `int8_sqnr_min_db` & `has_humming_int8` on Qwen4-FP8 (whose routed MoE uses INT8);
        // - Omits bit 12 (`include_spec_drafter = false`) so `Off <-> DFlash2 <-> MTP` achieve
        //   100% base `.sm75pack` cache hit while MTP4 loads/commits from `rank<N>-<fp>.mtp.sm75pack`.
        let pure_fp16 =
            is_pure_fp16_quant(dense_quant.as_str(), effective_lm_head_quant.as_str());
        let zero_moe_int8_knobs = pure_fp16 && !is_qwen4_fp8;
        let pack_layout_flags = build_unified_pack_layout_flags(
            PACK_WEIGHT_LAYOUT_VERSION,
            use_skinny_vec4,
            config.lm_head_certify_qpn4,
            !pure_fp16 && env_qwen4_int8_cublaslt_enabled(),
            false,
            false,
            0,
        );
        let pack_abi_version: u32 = compute_model_pack_abi_u32(pack_layout_flags);
        let mut pack_spec = ModelPackSpec::from_config(
            &config,
            pack_abi_version,
            if zero_moe_int8_knobs { false } else { has_humming_int8 },
            if pure_fp16 { false } else { decode_w8a8 },
        )
        .with_layout_flags(pack_layout_flags);
        if pure_fp16 {
            pack_spec.dense_quant = "fp16".into();
            pack_spec.lm_head_quant = "fp16".into();
            if zero_moe_int8_knobs {
                pack_spec.int8_sqnr_min_db = 0.0;
            }
        }
        let pack_key_opt = if use_native_fp8_dense {
            None
        } else {
            match compute_model_pack_key(&pack_spec) {
                Ok(k) => Some(k),
                Err(err) => {
                    if rank == 0 {
                        tracing::warn!(error = %err, "unable to compute .sm75pack cache key; proceeding with cold load");
                    }
                    None
                }
            }
        };
        let pack_allows_read = PackCacheMode::parse(Some(&config.pack_cache_mode)).allows_read();
        let hydrated_opt = if pack_allows_read {
            if let Some(ref pk) = pack_key_opt {
                match ModelPackHydrator::try_open_for_spec(&pack_spec, pk, rank as u32)? {
                    Some(hydrator) => {
                        match try_hydrate_qwen4_from_pack(
                            &hydrator,
                            &runtime,
                            &stream,
                            is_qwen4_fp8,
                            num_layers,
                            use_skinny_vec4,
                            config.lm_head_certify_qpn4,
                            has_humming_int8,
                            rank,
                            tp,
                        ) {
                            Ok(Some(h)) => {
                                if rank == 0 {
                                    tracing::info!(
                                        rank,
                                        fp = %h.pack_status.fingerprint_short,
                                        load_ms = format_args!("{:.1}", h.pack_status.load_ms),
                                        pack_mib = h.pack_status.pack_bytes / (1024 * 1024),
                                        use_skinny_vec4,
                                        cached_dual_fp16 = h.hydrated_dual_fp16.len(),
                                        has_cached_mtp4 = h.hydrated_spec_mtp4_meta.is_some(),
                                        "hydrated 40-layer Qwen4 weights directly from .sm75pack v2 cache"
                                    );
                                }
                                Some(h)
                            }
                            Ok(None) => None,
                            Err(err) => {
                                tracing::warn!(
                                    rank,
                                    error = %err,
                                    ".sm75pack hydration failed; falling back to cold Safetensors load"
                                );
                                None
                            }
                        }
                    }
                    None => None,
                }
            } else {
                None
            }
        } else {
            None
        };

        let t_weights_phase = Instant::now();
        let (
            vocab_size,
            vocab_offset,
            vocab_end,
            vocab_local,
            embed_tokens,
            lm_head_tp,
            lm_head_qpn4,
            final_hc_mixer,
            ple_weights,
            layers,
            native_fp8_dense,
            gdn_count,
            qsa_count,
            mut pack_cache_status,
            mut hydrated_dual_fp16,
            mut hydrated_spec_mtp4_meta,
            mut hydrated_spec_tensors,
            hydrated_from_pack,
        ) = if let Some(h) = hydrated_opt {
            quant_summary = h.quant_summary;
            drop(inspector);
            (
                h.vocab_size,
                h.vocab_offset,
                h.vocab_end,
                h.vocab_local,
                h.embed_tokens,
                h.lm_head_tp,
                h.lm_head_qpn4,
                h.final_hc_mixer,
                h.ple_weights,
                h.layers,
                HashMap::new(),
                h.gdn_count,
                h.qsa_count,
                Some(h.pack_status),
                h.hydrated_dual_fp16,
                h.hydrated_spec_mtp4_meta,
                h.hydrated_spec_tensors,
                true,
            )
        } else {
            tracing::info!(
                rank,
                device_id,
                tp,
                ep,
                dcp,
                checkpoint_kind = checkpoint_kind.as_str(),
                moe_local_experts = moe_num_local_experts,
                moe_expert_start,
                moe_local_inter,
                humming_prefill_bm64_ok,
                use_skinny_vec4,
                has_humming_int8,
                dense_quant = dense_quant.as_str(),
                lm_head_quant = effective_lm_head_quant.as_str(),
                lm_head_certify_qpn4 = config.lm_head_certify_qpn4,
                int8_sqnr_min_db = format_args!("{:.1}", int8_sqnr_min_db),
                has_vision_encoder = vision_prefix.is_some(),
                free_mib = free_before_weights / (1024 * 1024),
                total_mib = total_vram / (1024 * 1024),
                model_path = %config.model_path,
                "loading 40-layer Qwen4-35B-A3B real weights (cold Safetensors load)"
            );

            // 1. Vocab-Parallel `embed_tokens` (permanently FP16, Category 3) & vocab-sharded `lm_head`
            //    (online quantized directly to single-copy W8A16 by default -> ~125 MiB vs 242.5 MiB FP16!).
            let embed_name = format!("{lp}embed_tokens.weight");
            let embed_meta = inspector
                .tensor_meta(&embed_name)
                .ok_or_else(|| Sm75Error::Loader(format!("missing tensor '{embed_name}'")))?;
            let vocab_size = embed_meta.shape[0];
            let vocab_offset = (vocab_size * rank) / tp;
            let vocab_end = (vocab_size * (rank + 1)) / tp;
            let vocab_local = vocab_end - vocab_offset;

            let (embed_f16, _, _) =
                decode_rows_f16(&inspector, &embed_name, &[(vocab_offset, vocab_end)])?;
            let embed_tokens = upload_f16(&runtime, &embed_f16)?;

            let lm_head_name = inspector
                .resolve_first_present(&["lm_head.weight", &format!("{lp}lm_head.weight")])
                .unwrap_or_else(|| embed_name.clone());
            let (lm_head_host, lm_n, lm_k) =
                decode_rows_host(&inspector, &lm_head_name, &[(vocab_offset, vocab_end)])?;
            let lm_head_qpn4 = if config.lm_head_certify_qpn4 && (lm_k % INT8_GROUP_SIZE) == 0 {
                let (q_bytes, s_f16) = quantize_lm_head_int4_qpn4_g128(&lm_head_host, lm_n, lm_k);
                Some(LmHeadQpn4Shadow {
                    qweight_qpn4: upload_bytes(&runtime, &q_bytes)?,
                    w_scale_qpn4_fp16: upload_f16(&runtime, &s_f16)?,
                    n: lm_n,
                    k: lm_k,
                })
            } else {
                None
            };
            let lm_head_tp = quantize_and_upload_lm_head_weight(
                &runtime,
                &lm_head_name,
                lm_head_host,
                lm_n,
                lm_k,
                effective_lm_head_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank as u32,
                &mut quant_summary,
            )?;

            // 2. Final hyper_connection_mixer (use_combine=False: no block_inject_weight).
            let final_hc_mixer = load_hc_block(
                &inspector,
                &runtime,
                &format!("{lp}hyper_connection_mixer"),
                false,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank as u32,
                &mut quant_summary,
            )?;

            // 3. Layer-1 PLE GPU weights (replicated, fused key+val projection) if present.
            let ple_prefix = format!("{lp}layers.{ple_layer_idx}.ple.");
            let ple_weights = if inspector.has_tensor(&format!("{ple_prefix}key_proj.weight")) {
                let (mut kv_cat, _, _) = decode_rows_f16(
                    &inspector,
                    &format!("{ple_prefix}key_proj.weight"),
                    &[(0, QWEN4_HC_HIDDEN)],
                )?;
                let (val_f16, _, _) = decode_rows_f16(
                    &inspector,
                    &format!("{ple_prefix}value_proj.weight"),
                    &[(0, QWEN4_HIDDEN_SIZE)],
                )?;
                kv_cat.extend_from_slice(&val_f16);
                let key_val_proj = upload_f16(&runtime, &kv_cat)?;

                let norm_key = load_ple_norm_f16(
                    &inspector,
                    &runtime,
                    &ple_prefix,
                    &[
                        "norm_key.weight",
                        "key_norm.weight",
                        "k_norm.weight",
                        "norm_k.weight",
                    ],
                    "norm_key",
                )?;
                let norm_query = load_ple_norm_f16(
                    &inspector,
                    &runtime,
                    &ple_prefix,
                    &[
                        "norm_query.weight",
                        "query_norm.weight",
                        "q_norm.weight",
                        "norm_q.weight",
                    ],
                    "norm_query",
                )?;
                let norm_conv = load_ple_norm_f16(
                    &inspector,
                    &runtime,
                    &ple_prefix,
                    &[
                        "norm_conv.weight",
                        "conv_norm.weight",
                        "short_conv_norm.weight",
                    ],
                    "norm_conv",
                )?;
                let conv_name = inspector
                    .resolve_first_present(&[
                        &format!("{ple_prefix}conv1d.weight"),
                        &format!("{ple_prefix}short_conv.conv.weight"),
                        &format!("{ple_prefix}short_conv.weight"),
                    ])
                    .ok_or_else(|| {
                        Sm75Error::Loader(format!("missing PLE conv1d under {ple_prefix}"))
                    })?;
                let (conv1d, _) = load_full_f16(&inspector, &runtime, &conv_name)?;
                Some(PleLayerWeights {
                    key_val_proj,
                    norm_key,
                    norm_query,
                    norm_conv,
                    conv1d,
                })
            } else {
                None
            };

            // 4. Load all 40 layers (GDN / QSA + HC + NVFP4 MoE + Shared Expert),
            //    overlapping layer `l+1` raw MoE NVFP4 reads under `StreamingLoadBudget`.
            let mut layers = Vec::with_capacity(num_layers);
            let mut native_fp8_dense: HashMap<NativeFp8DenseKey, NativeFp8DenseWeight> =
                HashMap::new();
            let mut gdn_count = 0usize;
            let mut qsa_count = 0usize;

            let prefetch_budget = StreamingLoadBudget::shared_for_process(
                prefetch_budget_gb_to_bytes(config.load_prefetch_budget_gb),
            );
            // Enable BoundedLayerRawPrefetch for BOTH NVFP4 and FP8 checkpoints (respecting
            // shared StreamingLoadBudget so layer L+1 disk reads overlap layer L quant + H2D!).
            let raw_prefetch = if prefetch_budget.limit_bytes() > 0 {
                Some(BoundedLayerRawPrefetch::new(prefetch_budget, 2))
            } else {
                None
            };
            let submit_layer_pf = |layer_idx: usize| {
                raw_prefetch.as_ref().map(|pf| {
                    let names = if is_qwen4_fp8 {
                        qwen4_moe_fp8_prefetch_names(
                            &inspector,
                            &lp,
                            layer_idx,
                            moe_expert_start,
                            moe_num_local_experts,
                        )
                    } else {
                        qwen4_moe_nvfp4_prefetch_names(
                            &lp,
                            layer_idx,
                            moe_expert_start,
                            moe_num_local_experts,
                        )
                    };
                    let reqs = inspector.resolve_prefetch_requests_present(&names);
                    pf.submit_layer(reqs)
                })
            };
            let mut next_pf = if num_layers > 0 {
                submit_layer_pf(0)
            } else {
                None
            };

            for l in 0..num_layers {
                let cur_pf: Option<PrefetchedLayerRaw> =
                    next_pf.take().and_then(|h| h.take()).and_then(|r| r.ok());
                if l + 1 < num_layers {
                    next_pf = submit_layer_pf(l + 1);
                }

                let lprefix = format!("{lp}layers.{l}.");
                let attn_hc = load_hc_block(
                    &inspector,
                    &runtime,
                    &format!("{lprefix}attn_hyper_connection"),
                    true,
                    dense_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    rank as u32,
                    &mut quant_summary,
                )?;

                let attn = if l % 4 != 3 {
                    let gdn_idx = gdn_count;
                    gdn_count += 1;
                    let w = load_gdn_layer(
                        &inspector,
                        &runtime,
                        &format!("{lprefix}linear_attn."),
                        l,
                        rank,
                        gdn_q_heads,
                        gdn_v_heads,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
                        use_native_fp8_dense,
                        fp8_block_size,
                        &mut native_fp8_dense,
                        &mut quant_summary,
                    )?;
                    AttentionBlockWeights::Gdn { gdn_idx, w }
                } else {
                    let qsa_idx = qsa_count;
                    qsa_count += 1;
                    let w = load_qsa_layer(
                        &inspector,
                        &runtime,
                        &format!("{lprefix}self_attn."),
                        l,
                        rank,
                        qsa_q_heads,
                        qsa_kv_rank,
                        qsa_kv_heads,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
                        use_native_fp8_dense,
                        fp8_block_size,
                        &mut native_fp8_dense,
                        &mut quant_summary,
                    )?;
                    AttentionBlockWeights::Qsa { qsa_idx, w }
                };

                let mlp_hc = load_hc_block(
                    &inspector,
                    &runtime,
                    &format!("{lprefix}mlp_hyper_connection"),
                    true,
                    dense_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    rank as u32,
                    &mut quant_summary,
                )?;

                let moe = if is_qwen4_fp8 {
                    load_moe_fp8_layer(
                        &inspector,
                        &runtime,
                        &format!("{lprefix}mlp."),
                        l,
                        moe_expert_start,
                        moe_num_local_experts,
                        moe_inter_start,
                        moe_local_inter,
                        shared_inter_start,
                        shared_inter_local,
                        fp8_block_size,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
                        use_native_fp8_dense,
                        rank as u32,
                        &mut native_fp8_dense,
                        &mut quant_summary,
                        cur_pf.as_ref(),
                    )?
                } else {
                    load_moe_nvfp4_layer(
                        &inspector,
                        &runtime,
                        &aot,
                        &stream,
                        &format!("{lprefix}mlp."),
                        moe_expert_start,
                        moe_num_local_experts,
                        moe_inter_start,
                        moe_local_inter,
                        shared_inter_start,
                        shared_inter_local,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
                        use_skinny_vec4,
                        rank as u32,
                        &mut quant_summary,
                        cur_pf.as_ref(),
                    )?
                };
                drop(cur_pf);

                layers.push(LayerWeights {
                    attn_hc,
                    attn,
                    mlp_hc,
                    moe,
                });
            }
            drop(next_pf);
            drop(raw_prefetch);

            stream.synchronize()?;
            // RAM-pressure-gated page-cache release: keep OS page cache warm on 64-256 GiB hosts
            // (`MemAvailable >= 16 GiB`) and drop only under tight RAM pressure or explicit override.
            if sm75_loader::plan::is_pagecache_drop_recommended(
                1,
                sm75_loader::plan::should_keep_pagecache_from_env(),
            ) {
                inspector.advise_dontneed_loaded_shards();
            }
            drop(inspector);

            (
                vocab_size,
                vocab_offset,
                vocab_end,
                vocab_local,
                embed_tokens,
                lm_head_tp,
                lm_head_qpn4,
                final_hc_mixer,
                ple_weights,
                layers,
                native_fp8_dense,
                gdn_count,
                qsa_count,
                None,
                HashMap::new(),
                None,
                HashMap::new(),
                false,
            )
        };
        let weights_phase_ms = t_weights_phase.elapsed().as_secs_f64() * 1000.0;
        let actual_lm_head_quant = match &lm_head_tp {
            DenseLinearWeight::Int8W8A16(_) => LmHeadQuantMode::W8A16,
            DenseLinearWeight::Int8W8A8(_) => LmHeadQuantMode::Int8Group128,
            DenseLinearWeight::Fp16(_) => LmHeadQuantMode::Fp16,
        };
        let has_moe_fp16_fallback = layers.iter().any(|l| l.moe.routed.has_fp16_fallback());
        let fp8_lut_host = build_fp8_e4m3_to_f16_lut();
        let fp8_lut = upload_f16(&runtime, &fp8_lut_host)?;
        let mut humming_locks = runtime.alloc_device(65_536 * std::mem::size_of::<i32>())?;
        humming_locks.zero_async(&stream)?;
        let d_neg_one_i32 = upload_bytes(&runtime, bytemuck::cast_slice(&[-1i32; 128]))?;
        stream.synchronize()?;

        // 6. Allocate StaticArena (P0-2 + v0.2.2-beta2: honor `effective_tuning.prefill_ws_mb`
        //    and typed `VisionResidencyMode::resolve_from_config`, preserving 4xT10 800 MiB auto
        //    for chunk=12288 and 0 B idle VRAM for Ephemeral Vision!).
        drop(ctx.arena);
        let max_bt = (config.max_num_batched_tokens as usize).max(128);
        let (free_before_arena, _) = runtime.mem_get_info(device_id)?;
        let mut vision_residency_mode = VisionResidencyMode::resolve_from_config(&config);
        let legacy_eager_vision = std::env::var("SM75_EAGER_LOAD_VISION")
            .ok()
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
            .unwrap_or(false);
        if legacy_eager_vision && rank == 0 {
            tracing::warn!(
                "SM75_EAGER_LOAD_VISION is deprecated; prefer --vision-mode resident (or SM75_VISION=resident)"
            );
        }
        if legacy_eager_vision && vision_residency_mode.is_enabled() {
            vision_residency_mode = VisionResidencyMode::Resident;
        }
        let vision_is_resident = vision_residency_mode == VisionResidencyMode::Resident;
        let est_vision_floor = if config.vision_enabled
            && rank == 0
            && vision_prefix.is_some()
            && vision_is_resident
        {
            960 * 1024 * 1024usize
        } else {
            0usize
        };
        let min_kv_floor_bytes = (1024 * 1024 * 1024usize).saturating_add(est_vision_floor);
        let prefill_ws_override: Option<String> = match config.tuning.prefill_ws_mb {
            sm75_core::AutoUsize::Explicit(mb) if mb > 0 => Some(mb.to_string()),
            _ => {
                let cfg_ws_trimmed = config.prefill_ws_mb.trim();
                if !cfg_ws_trimmed.is_empty() && !cfg_ws_trimmed.eq_ignore_ascii_case("auto") {
                    Some(cfg_ws_trimmed.to_string())
                } else if let Ok(raw) = std::env::var("SM75_PREFILL_WS_MB") {
                    let trimmed = raw.trim();
                    if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
                        Some(trimmed.to_string())
                    } else {
                        config
                            .effective_tuning
                            .as_ref()
                            .filter(|e| e.prefill_ws_mb > 0)
                            .map(|e| e.prefill_ws_mb.to_string())
                    }
                } else {
                    config
                        .effective_tuning
                        .as_ref()
                        .filter(|e| e.prefill_ws_mb > 0)
                        .map(|e| e.prefill_ws_mb.to_string())
                }
            }
        };
        let chunk12k_enabled =
            resolve_prefill_chunk_12k_enabled(&config.prefill_chunk_12k_mode, tp);
        let needed_arena = resolve_prefill_arena_bytes_with_chunk12k(
            max_bt,
            free_before_arena,
            min_kv_floor_bytes,
            prefill_ws_override.as_deref(),
            chunk12k_enabled,
        );
        let mut arena = StaticArena::new(&runtime, needed_arena)?;

        // Multi-GPU CUDA 12 `libcublasLt.so` cubin pre-warmup (prevents lazy `cuLibraryLoadData()`
        // from ever executing mid-inference while a peer GPU holds a spin-wait collective!).
        {
            let qsa_q_out = (qsa_q_heads * 512) as i32;
            let qsa_kv_out = (qsa_kv_heads * 256) as i32;
            let qsa_o_k = (qsa_q_heads * 256) as i32;
            let gdn_v_out = (gdn_v_heads * 128) as i32;
            let gdn_conv_i = gdn_conv_ch as i32;
            let sh_inter_i = shared_inter_local as i32;
            let h_i = QWEN4_HIDDEN_SIZE as i32;
            let hc_h_i = QWEN4_HC_HIDDEN as i32;
            let fp16_nk = [
                (qsa_q_out, h_i),
                (qsa_kv_out, h_i),
                (qsa_q_out + 2 * qsa_kv_out, h_i),
                (h_i, qsa_o_k),
                (gdn_conv_i, h_i),
                (gdn_v_out, h_i),
                (gdn_conv_i + gdn_v_out, h_i),
                (h_i, gdn_v_out),
                (2 * sh_inter_i, h_i),
                (h_i, sh_inter_i),
                (260, hc_h_i),
                (hc_h_i, 256),
                (hc_h_i, h_i),
                (h_i, h_i),
                (640, h_i),
                (512, h_i),
                (128, h_i),
                (257, h_i),
            ];
            let i8_nk_buf = [
                (qsa_q_out, h_i),
                (qsa_kv_out, h_i),
                (qsa_q_out + 2 * qsa_kv_out, h_i),
                (h_i, qsa_o_k),
                (gdn_conv_i, h_i),
                (gdn_v_out, h_i),
                (gdn_conv_i + gdn_v_out, h_i),
                (h_i, gdn_v_out),
                (2 * sh_inter_i, h_i),
                (h_i, sh_inter_i),
            ];
            let i8_nk: &[(i32, i32)] = if dense_quant == DenseQuantMode::Int8Group128 {
                &i8_nk_buf
            } else {
                &[]
            };
            let warmed_cnt =
                cublas.warmup_cublaslt_prefill_algos(&stream, &mut arena, &fp16_nk, i8_nk, tp > 1)?;
            let _ = tp_sync.barrier_all_ok(rank as u32, true);
            if rank == 0 && warmed_cnt > 0 {
                tracing::info!(
                    warmed_cublaslt_algos = warmed_cnt,
                    int8_strict_multi_gpu = tp > 1 && !i8_nk.is_empty(),
                    "eagerly pre-warmed SM75 cuBLASLt FP16/INT8 cubins at startup"
                );
            }
        }
        let cublaslt_int8_scratch_cap_bytes = config
            .effective_tuning
            .as_ref()
            .map(|e| e.cublaslt_int8_scratch_mb.clamp(16, 512) * 1024 * 1024)
            .unwrap_or(CUBLASLT_INT8_PREFILL_SCRATCH_CAP_BYTES);
        let qsa_bq2_min_vis: Option<i32> = if let Some(eff) = config.effective_tuning.as_ref() {
            if eff.qsa_bq2_min_vis > 0 {
                Some(eff.qsa_bq2_min_vis.min(i32::MAX as u32) as i32)
            } else {
                None
            }
        } else if let sm75_core::AutoU32::Explicit(v) = config.tuning.qsa_bq2_min_vis {
            if v > 0 {
                Some(v.min(i32::MAX as u32) as i32)
            } else {
                None
            }
        } else {
            env_qsa_bq2_min_vis()
        };
        let moe_nvfp4_2cta_mode: MoeNvfp42CtaMode = if let Some(eff) = config.effective_tuning.as_ref()
        {
            match eff.moe_nvfp4_2cta {
                sm75_core::AutoBool::On => MoeNvfp42CtaMode::Enabled,
                sm75_core::AutoBool::Off => MoeNvfp42CtaMode::Disabled,
                sm75_core::AutoBool::Auto => MoeNvfp42CtaMode::Auto,
            }
        } else {
            match config.tuning.moe_nvfp4_2cta {
                sm75_core::AutoBool::On => MoeNvfp42CtaMode::Enabled,
                sm75_core::AutoBool::Off => MoeNvfp42CtaMode::Disabled,
                sm75_core::AutoBool::Auto => env_moe_nvfp4_2cta_mode(),
            }
        };
        let prefill_hc_sp_mode: PrefillHcSpMode = match config.tuning.prefill_hc_sp {
            sm75_core::AutoBool::On => PrefillHcSpMode::Enabled,
            sm75_core::AutoBool::Off => PrefillHcSpMode::Disabled,
            sm75_core::AutoBool::Auto => {
                if let Some(eff) = config.effective_tuning.as_ref() {
                    let hc_sp_explicit = eff.resolved_params.iter().any(|p| {
                        p.key == "prefill_hc_sp"
                            && !matches!(
                                p.source,
                                sm75_core::ParamSource::Default | sm75_core::ParamSource::HwAuto
                            )
                    });
                    if hc_sp_explicit {
                        if eff.prefill_hc_sp {
                            PrefillHcSpMode::Enabled
                        } else {
                            PrefillHcSpMode::Disabled
                        }
                    } else {
                        PrefillHcSpMode::Auto
                    }
                } else {
                    env_prefill_hc_sp_mode()
                }
            }
        };

        // 6b. P0-1 / Gate 3 Contract C-001b & Contract C-202 + v0.2.2-beta2 policy routing:
        //     Honor `PrefillArRoutePolicy` (`nccl` -> true lossless NCCL bypass, `tp == 1` ->
        //     zero-alloc `None`, `host_pinned_pipelined` -> exact 4xT10 non-switch peak, PCIe
        //     Switch `auto` -> 10 ms empirical micro-probe via `probe_best_prefill_ar_route_policy`).
        let _c202_aot_symbols_ok = init_c202_aot_symbols(&aot);
        let tp_device_ids: Vec<i32> = if tp > 1 {
            let (dev_u64s, _) = tp_sync.register_and_exchange_p2p(rank, device_id as u64, 0);
            dev_u64s.into_iter().map(|d| d as i32).collect()
        } else {
            vec![device_id]
        };
        let switch_full_mesh = tp > 1 && has_pcie_switch_full_mesh(&runtime, &tp_device_ids);
        let p2p_dma_mode = crate::context::resolve_p2p_dma_mode_for_config(&config);
        let prefill_pingpong_mode = if tp <= 1 {
            PrefillPingPongMode::Disabled
        } else {
            match config.tuning.prefill_pingpong {
                sm75_core::AutoBool::On => PrefillPingPongMode::Enabled,
                sm75_core::AutoBool::Off => PrefillPingPongMode::Disabled,
                sm75_core::AutoBool::Auto => {
                    if let Some(eff) = config.effective_tuning.as_ref() {
                        if eff.prefill_pingpong {
                            PrefillPingPongMode::Auto
                        } else {
                            PrefillPingPongMode::Disabled
                        }
                    } else {
                        env_prefill_pingpong_mode()
                    }
                }
            }
        };
        let requested_ar_policy = if tp <= 1 {
            PrefillArRoutePolicy::None
        } else if config.tuning.prefill_ar_route != sm75_core::PrefillArRouteMode::Auto {
            PrefillArRoutePolicy::from_tuning_str(config.tuning.prefill_ar_route.as_str())
        } else if let Some(eff) = config.effective_tuning.as_ref() {
            let ar_is_explicit = eff.resolved_params.iter().any(|p| {
                p.key == "prefill_ar_route"
                    && !matches!(
                        p.source,
                        sm75_core::ParamSource::Default | sm75_core::ParamSource::HwAuto
                    )
            });
            if ar_is_explicit {
                PrefillArRoutePolicy::from_tuning_str(eff.prefill_ar_route.as_str())
            } else {
                PrefillArRoutePolicy::Auto
            }
        } else {
            PrefillArRoutePolicy::from_env()
        }
        .for_world_size(tp);
        let all_pairs_p2p = ctx
            .p2p_buffers
            .as_ref()
            .is_some_and(|p| p.peers_initialized);
        let intra_pix_p2p = all_pairs_p2p
            || ctx.dcp_peers_initialized
            || (tp > 1 && has_intra_pair_p2p(&runtime, &tp_device_ids, None));
        let has_dma_staging = p2p_dma_mode.is_enabled_or_auto()
            && ctx
                .p2p_buffers
                .as_ref()
                .is_some_and(|p| p.prefill_peers_initialized && p.prefill_slot_elems > 0)
            && aot.has_p2p_dma_collectives();
        let has_host_pinned_pipe = matches!(tp, 2 | 4 | 8);
        let prefill_ar_route = select_prefill_fp16_ar_route_with_policy(
            p2p_dma_mode,
            requested_ar_policy,
            tp,
            PREFILL_FP16_P2P_MIN_ELEMS,
            switch_full_mesh,
            all_pairs_p2p,
            intra_pix_p2p,
            ctx.pix_group_size,
            aot.has_p2p_tp4_direct_rs_push4(),
            aot.has_p2p_hier_pix_node_ar(),
            has_host_pinned_pipe,
            has_dma_staging,
        );
        if tp > 1 && !has_dma_staging && rank == 0 {
            tracing::info!(
                p2p_dma_mode = p2p_dma_mode.as_str(),
                requested_policy = requested_ar_policy.as_str(),
                selected_route = ?prefill_ar_route,
                switch_full_mesh,
                all_pairs_p2p,
                intra_pix_p2p,
                has_p2p_dma_collectives = aot.has_p2p_dma_collectives(),
                "CopyEngineDma prefill staging not enabled/initialized; safely routing lossless FP16 Prefill AR via selected route (HostPinnedPipe / Tp4DirectRsPush4 / HierPixNodeAr / NcclFp16)"
            );
        }
        // v0.2.2-beta10 (P0-4): Enable `PrefillAr2MbBackend::init_unified_for_group` unconditionally
        // across Switch AND non-Switch (X299 PCIe 3.0x8) TP2/TP4/TP8 hosts so non-Switch hosts
        // automatically receive L3-resident `HostPinnedAsyncArEngine` (~1 MiB/chunk async AVX2 +
        // high-priority D2H/H2D streams) instead of bypassing to synchronous `HostPinnedAllReduceState`.
        let has_switch_pairs =
            switch_full_mesh || has_pcie_switch_pairs(&runtime, &tp_device_ids);
        let want_c202_prefill_ar =
            should_enable_unified_prefill_ar(tp, p2p_dma_mode, requested_ar_policy);
        let c202_prefill_ar = if tp_sync.barrier_all_ok(rank as u32, want_c202_prefill_ar) {
            // On Switch hosts under Auto, run the 10 ms empirical micro-probe strictly on rank 0
            // (zero cross-thread GPU contention!) and broadcast the winning policy in lockstep;
            // on non-Switch hosts (`!has_switch_pairs`), route directly to `HostPinnedAsyncArEngine`.
            let resolved_ar_policy = if requested_ar_policy == PrefillArRoutePolicy::Auto
                && has_switch_pairs
                && !runtime.is_mock()
            {
                let local_route_code = if rank == 0 {
                    let probed = probe_best_prefill_ar_route_policy(
                        &runtime,
                        &tp_device_ids,
                        None,
                        requested_ar_policy,
                    );
                    let _ = runtime.set_device(device_id);
                    match probed {
                        PrefillArRoutePolicy::DirectP2pButterfly => 1u64,
                        PrefillArRoutePolicy::HierP2pHostPinned => 2u64,
                        _ => 3u64,
                    }
                } else {
                    0u64
                };
                let (route_codes, _) = tp_sync.register_and_exchange_p2p(rank, local_route_code, 0);
                match route_codes.first().copied().unwrap_or(3) {
                    1 => PrefillArRoutePolicy::DirectP2pButterfly,
                    2 => PrefillArRoutePolicy::HierP2pHostPinned,
                    _ => PrefillArRoutePolicy::HostPinnedAsyncCoarse,
                }
            } else if !all_pairs_p2p
                && matches!(requested_ar_policy, PrefillArRoutePolicy::DirectP2pButterfly)
            {
                if intra_pix_p2p && tp >= 4 {
                    PrefillArRoutePolicy::HierP2pHostPinned
                } else {
                    PrefillArRoutePolicy::HostPinnedAsyncCoarse
                }
            } else {
                requested_ar_policy
            };

            let c202_cap_toks = (max_bt.div_ceil(2) + 64).clamp(4096, 6208);
            let c202_cap_elems = (c202_cap_toks * QWEN4_HIDDEN_SIZE + 255) & !255usize;
            let init_res = PrefillAr2MbBackend::init_unified_for_group(
                &runtime,
                &aot,
                &tp_device_ids,
                c202_cap_elems,
                p2p_dma_mode,
                resolved_ar_policy,
                None,
                has_switch_pairs,
            );
            let _ = runtime.set_device(device_id);
            let local_ok = matches!(&init_res, Ok(Some(_)));
            if tp_sync.barrier_all_ok(rank as u32, local_ok) {
                let backend = init_res?.expect("verified Some above");
                if rank == 0 {
                    tracing::info!(
                        prefill_ar_route = backend.route().as_str(),
                        requested = requested_ar_policy.as_str(),
                        has_switch_pairs,
                        cap_toks = backend.cap_elems() / QWEN4_HIDDEN_SIZE,
                        world_size = backend.world_size(),
                        device_ids = ?tp_device_ids,
                        "initialized unified lossless FP16+FP32 PrefillAr2MbBackend (HostPinnedAsyncArEngine / Switch CE-DMA)"
                    );
                }
                Some(backend)
            } else {
                if let Err(err) = init_res {
                    tracing::warn!(
                        rank,
                        policy = resolved_ar_policy.as_str(),
                        error = %err,
                        "PrefillAr2MbBackend::init_unified_for_group failed; falling back cleanly to legacy HostPinnedAllReduceState/NCCL"
                    );
                }
                None
            }
        } else {
            None
        };
        let want_host_pinned_ar = tp > 1
            && matches!(prefill_ar_route, PrefillCollectiveRoute::HostPinnedPipe)
            && (c202_prefill_ar.is_none() || prefill_hc_sp_mode == PrefillHcSpMode::Enabled);
        let host_pinned_ar = if tp_sync.barrier_all_ok(rank as u32, want_host_pinned_ar) {
            let cap_toks = (max_bt + tp).clamp(4096, 12_288 + tp);
            let cap_elems = (cap_toks * QWEN4_HIDDEN_SIZE + 255) & !255usize;
            let init_res = HostPinnedAllReduceState::get_or_init_for_group(
                &runtime,
                &tp_device_ids,
                cap_elems,
            );
            let local_ok = init_res.is_ok();
            if tp_sync.barrier_all_ok(rank as u32, local_ok) {
                let st = init_res?;
                if rank == 0 {
                    tracing::info!(
                        route = ?prefill_ar_route,
                        p2p_dma_mode = p2p_dma_mode.as_str(),
                        pingpong_mode = ?prefill_pingpong_mode,
                        switch_full_mesh,
                        device_ids = ?tp_device_ids,
                        cap_toks,
                        pinned_mib = (st.cap_elems() * 2 * (tp + 1) * 2) / (1024 * 1024),
                        "initialized lossless FP16 HostPinnedAllReduceState (Contract C-001b)"
                    );
                }
                Some(st)
            } else {
                if let Err(err) = init_res {
                    tracing::warn!(
                        rank,
                        error = %err,
                        "HostPinnedAllReduceState init failed; falling back cleanly to lossless FP16 NCCL"
                    );
                }
                None
            }
        } else {
            None
        };
        let want_host_pinned_dcp = env_host_pinned_dcp_enabled()
            && dcp > 1
            && matches!(dcp, 2 | 4)
            && !switch_full_mesh
            && !matches!(p2p_dma_mode, P2pDmaMode::Disabled | P2pDmaMode::Direct);
        let host_pinned_dcp = if tp_sync.barrier_all_ok(rank as u32, want_host_pinned_dcp) {
            let dcp_group_start = (rank / dcp) * dcp;
            let dcp_device_ids: Vec<i32> =
                tp_device_ids[dcp_group_start..dcp_group_start + dcp].to_vec();
            let init_res = HostPinnedDcpState::get_or_init_for_group(
                &runtime,
                &dcp_device_ids,
                1024,
                qsa_q_heads,
                256,
            );
            let local_ok = init_res.is_ok();
            if tp_sync.barrier_all_ok(rank as u32, local_ok) {
                let st = init_res?;
                if rank == 0 {
                    tracing::info!(
                        dcp,
                        dcp_device_ids = ?dcp_device_ids,
                        switch_full_mesh,
                        "initialized lossless Prefill HostPinnedDcpState (avoids cross-RC SM UVA DCP on Prefill)"
                    );
                }
                Some(st)
            } else {
                if let Err(err) = init_res {
                    tracing::warn!(
                        rank,
                        error = %err,
                        "HostPinnedDcpState init failed; falling back to Direct UVA DCP"
                    );
                }
                None
            }
        } else {
            None
        };
        let want_prefill_p2p = tp > 1
            && !requested_ar_policy.uses_nccl()
            && !requested_ar_policy.is_noop()
            && matches!(
                prefill_ar_route,
                PrefillCollectiveRoute::Tp4DirectRsPush4
                    | PrefillCollectiveRoute::HierPixNodeAr { .. }
            )
            && (c202_prefill_ar.is_none() || prefill_hc_sp_mode == PrefillHcSpMode::Enabled);
        let prefill_p2p = if tp_sync.barrier_all_ok(rank as u32, want_prefill_p2p) {
            let cap_toks = max_bt.clamp(4096, 12_288);
            let cap_elems = (cap_toks * QWEN4_HIDDEN_SIZE + 7) & !7usize;
            let buf_bytes = cap_elems * 2;
            let alloc_res = (|| -> Result<(DeviceBuffer, DeviceBuffer)> {
                let mut ar_buf = runtime.alloc_device(buf_bytes)?;
                let mut ar_scratch = runtime.alloc_device(buf_bytes)?;
                ar_buf.zero_async(&stream)?;
                ar_scratch.zero_async(&stream)?;
                stream.synchronize()?;
                Ok((ar_buf, ar_scratch))
            })();
            let local_ok = alloc_res.is_ok();
            if tp_sync.barrier_all_ok(rank as u32, local_ok) {
                let (ar_buf, mut ar_scratch) = alloc_res?;
                let (peer_buf_addrs, _peer_scratch_addrs) = tp_sync.register_and_exchange_p2p(
                    rank,
                    ar_buf.device_addr(),
                    ar_scratch.device_addr(),
                );
                let valid = peer_buf_addrs.len() == tp && peer_buf_addrs.iter().all(|&a| a != 0);
                if tp_sync.barrier_all_ok(rank as u32, valid) {
                    let peer_ptrs_host: Vec<*mut c_void> = peer_buf_addrs
                        .into_iter()
                        .map(|a| a as usize as *mut c_void)
                        .collect();

                    // Contract C-106 + PR #58: Honor `SM75_PREFILL_PUSH_SP4=0` BAR1 safety breaker
                    // before running startup UVA canary to unlock lossless `p2p_push_*4_fp16` SP4-HC.
                    let push_sp4_env_allowed = !matches!(
                        std::env::var("SM75_PREFILL_PUSH_SP4")
                            .ok()
                            .as_deref()
                            .map(str::trim)
                            .map(str::to_ascii_lowercase)
                            .as_deref(),
                        Some("0" | "false" | "off" | "no")
                    );
                    let want_push_sp4 = push_sp4_env_allowed
                        && switch_full_mesh
                        && all_pairs_p2p
                        && tp == 4
                        && aot.has_p2p_push_sp4()
                        && aot.has_p2p_sm_uva_canary();
                    let (push_sp4_ok, push_sig, push_peer_sigs_host) =
                        if tp_sync.barrier_all_ok(rank as u32, want_push_sp4) {
                            let sig_res = (|| -> Result<DeviceBuffer> {
                                let mut sb = runtime.alloc_device(tp * std::mem::size_of::<u32>())?;
                                sb.zero_async(&stream)?;
                                stream.synchronize()?;
                                Ok(sb)
                            })();
                            let sig_ok = sig_res.is_ok();
                            if tp_sync.barrier_all_ok(rank as u32, sig_ok) {
                                let sig_buf = sig_res?;
                                let (peer_sig_addrs, peer_canary_addrs) = tp_sync
                                    .register_and_exchange_p2p(
                                        rank,
                                        sig_buf.device_addr(),
                                        ar_scratch.device_addr(),
                                    );
                                let next_peer = (rank + 1) % tp;
                                let canary_val = SM75_P2P_UVA_CANARY_DEFAULT_PATTERN
                                    ^ ((rank as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                                let write_ok = if peer_canary_addrs.len() == tp
                                    && peer_canary_addrs[next_peer] != 0
                                {
                                    unsafe {
                                        aot.p2p_sm_uva_canary(
                                            peer_canary_addrs[next_peer] as usize as *mut u64,
                                            canary_val,
                                            stream.raw(),
                                        )
                                        .and_then(|()| stream.synchronize())
                                        .is_ok()
                                    }
                                } else {
                                    false
                                };
                                let all_wrote = tp_sync.barrier_all_ok(rank as u32, write_ok);
                                let verify_ok = if all_wrote {
                                    let prev_peer = (rank + tp - 1) % tp;
                                    let expected = SM75_P2P_UVA_CANARY_DEFAULT_PATTERN
                                        ^ ((prev_peer as u64 + 1)
                                            .wrapping_mul(0x9E37_79B9_7F4A_7C15));
                                    let mut got = [0u64; 1];
                                    let read_ok = unsafe {
                                        runtime
                                            .memcpy_d2h_async(
                                                bytemuck::cast_slice_mut(&mut got),
                                                ar_scratch.as_ptr(),
                                                &stream,
                                            )
                                            .and_then(|()| stream.synchronize())
                                            .is_ok()
                                    };
                                    let _ = ar_scratch.zero_async(&stream);
                                    let _ = stream.synchronize();
                                    read_ok && got[0] == expected
                                } else {
                                    false
                                };
                                let passed = tp_sync.barrier_all_ok(rank as u32, verify_ok);
                                if passed {
                                    let sig_ptrs: Vec<*mut u32> = peer_sig_addrs
                                        .into_iter()
                                        .map(|a| a as usize as *mut u32)
                                        .collect();
                                    if rank == 0 {
                                        tracing::info!(
                                            tp,
                                            "BAR1 SM UVA canary PASSED: enabled lossless p2p_push_reducescatter4_fp16 / allgather4_fp16 for SP4-HC"
                                        );
                                    }
                                    (true, Some(sig_buf), sig_ptrs)
                                } else {
                                    if rank == 0 {
                                        tracing::warn!(
                                            "BAR1 SM UVA canary failed; disabling p2p_push_*4_fp16 and falling back cleanly"
                                        );
                                    }
                                    (false, None, Vec::new())
                                }
                            } else {
                                (false, None, Vec::new())
                            }
                        } else {
                            (false, None, Vec::new())
                        };

                    if rank == 0 {
                        tracing::info!(
                            route = ?prefill_ar_route,
                            p2p_dma_mode = p2p_dma_mode.as_str(),
                            cap_toks,
                            push_sp4_ok,
                            vram_mib = (buf_bytes * 2) / (1024 * 1024),
                            "initialized lossless FP16 Prefill P2P AllReduce state (Contract C-002 P0-1)"
                        );
                    }
                    Some(PrefillP2pState {
                        ar_buf,
                        ar_scratch,
                        peer_ptrs_host,
                        cap_elems,
                        route: prefill_ar_route,
                        push_sp4_ok,
                        push_sig,
                        push_peer_sigs_host,
                        push_step_seq: AtomicU32::new(0),
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let need_w8a8_scratch = lm_head_tp.is_w8a8()
            || matches!(
                &final_hc_mixer.weights,
                HcWeightRepr::Split { w_down, w_up, .. } if w_down.is_w8a8() || w_up.is_w8a8()
            )
            || layers.iter().any(|l| {
                matches!(
                    &l.attn_hc.weights,
                    HcWeightRepr::Split { w_down, w_up, .. } if w_down.is_w8a8() || w_up.is_w8a8()
                ) || matches!(
                    &l.mlp_hc.weights,
                    HcWeightRepr::Split { w_down, w_up, .. } if w_down.is_w8a8() || w_up.is_w8a8()
                ) || match &l.attn {
                    AttentionBlockWeights::Gdn { w, .. } => {
                        w.out_proj.is_w8a8()
                            || match &w.in_proj {
                                GdnInProjWeights::FusedInt8 { in_proj_qkvz, .. } => {
                                    in_proj_qkvz.is_w8a8()
                                }
                                GdnInProjWeights::Split {
                                    in_proj_qkv,
                                    in_proj_z,
                                    ..
                                } => in_proj_qkv.is_w8a8() || in_proj_z.is_w8a8(),
                                GdnInProjWeights::FusedFp16 { .. } => false,
                            }
                    }
                    AttentionBlockWeights::Qsa { w, .. } => {
                        w.o_proj.is_w8a8()
                            || match &w.qkv {
                                QsaQkvWeights::FusedInt8 { qkv_proj, .. } => qkv_proj.is_w8a8(),
                                QsaQkvWeights::Split {
                                    q_proj,
                                    k_proj,
                                    v_proj,
                                    ..
                                } => q_proj.is_w8a8() || k_proj.is_w8a8() || v_proj.is_w8a8(),
                                QsaQkvWeights::FusedFp16 { .. } => false,
                            }
                    }
                } || l.moe.shared_w13.is_w8a8()
                    || l.moe.shared_w2.is_w8a8()
            });
        let need_hc_partial = matches!(
            &final_hc_mixer.weights,
            HcWeightRepr::Split { w_down, w_up, .. } if w_down.is_int8() && w_up.is_int8()
        ) || layers.iter().any(|l| {
            matches!(
                &l.attn_hc.weights,
                HcWeightRepr::Split { w_down, w_up, .. } if w_down.is_int8() && w_up.is_int8()
            ) || matches!(
                &l.mlp_hc.weights,
                HcWeightRepr::Split { w_down, w_up, .. } if w_down.is_int8() && w_up.is_int8()
            )
        });
        let int8_act_scratch = allocate_qwen4_int8_act_scratch(
            &runtime,
            need_w8a8_scratch,
            need_hc_partial,
            max_bt,
        )?;

        let need_gdn_split_tbl = layers.iter().any(|l| {
            matches!(
                &l.attn,
                AttentionBlockWeights::Gdn { w, .. }
                    if matches!(w.in_proj, GdnInProjWeights::FusedInt8 { .. })
            )
        });
        let need_qsa_split_tbl = layers.iter().any(|l| {
            matches!(
                &l.attn,
                AttentionBlockWeights::Qsa { w, .. }
                    if matches!(
                        w.qkv,
                        QsaQkvWeights::FusedInt8 { .. } | QsaQkvWeights::FusedFp16 { .. }
                    )
            )
        });
        let gdn_qkvz_split_tbl = FusedSplit2Table::allocate(
            &runtime,
            if need_gdn_split_tbl { max_bt } else { 1 },
            gdn_conv_ch,
            gdn_v_heads * 128,
        )?;
        let qsa_qkv_split_tbl = FusedSplit3Table::allocate(
            &runtime,
            if need_qsa_split_tbl { max_bt } else { 1 },
            qsa_q_heads * 512,
            qsa_kv_heads * 256,
            qsa_kv_heads * 256,
        )?;
        let qsa_idx_qk_split_tbl = layers
            .iter()
            .find_map(|l| match &l.attn {
                AttentionBlockWeights::Qsa { w, .. } => w.indexer.as_ref().and_then(|i| {
                    if i.idx_heads > 0 && i.idx_dim > 0 {
                        Some((i.idx_heads * i.idx_dim, i.idx_dim))
                    } else {
                        None
                    }
                }),
                _ => None,
            })
            .map(|(n0, n1)| FusedSplit2Table::allocate(&runtime, max_bt, n0, n1))
            .transpose()?;
        let qsa_lin_bt_cap = max_bt.div_ceil(QWEN4_QSA_PAGE_SIZE).max(1024);
        let h_qsa_lin_bt: Vec<i32> = (0..qsa_lin_bt_cap as i32).collect();
        let d_qsa_lin_bt_i32 = upload_bytes(&runtime, bytemuck::cast_slice(&h_qsa_lin_bt))?;
        let qsa_zero_req_cap = max_bt.max(6144);
        let h_qsa_zero = vec![0i32; qsa_zero_req_cap];
        let d_qsa_zero_i32 = upload_bytes(&runtime, bytemuck::cast_slice(&h_qsa_zero))?;
        let has_hc_fused_int8 = aot.has_hc_fused_int8_kernels();

        // 7. Allocate Direct UVA DCP2/4 workspace (`2048` tokens -> ~48 MiB/card on TP4+DCP2)
        //    and exchange peer addresses within the DCP group.
        let dcp_ws = if dcp > 1 {
            let mut ws = DcpDirectWorkspace::allocate(
                &runtime,
                dcp,
                dcp_rank,
                QWEN4_DCP_DIRECT_MAX_TOKENS,
                qsa_q_heads,
                256,
            )?;
            ws.exchange_peers(rank as u32, &tp_sync)?;
            Some(ws)
        } else {
            None
        };

        // 7b. Contract C-402 / C-202 / C-106: Prefer pair-local CE-DMA `Dcp2PeerCeStage`
        //     (`CHUNK_TOKENS = 6144`, 0 DDR4, 0 CPU sync) for intra-pair `dcp = 2` (`rank ^ 1`)
        //     QSA prefill via `Dcp2PeerCeStage::should_enable(...)` (checks `cudaMemcpyPeerAsync`,
        //     `cudaMemcpy2DAsync`, and C-202 AOT symbols at init time). Only allocate legacy
        //     `Dcp2Fp16Stage` (`CHUNK_TOKENS = 6144`) when falling back so GPU VRAM is never
        //     double-allocated!
        let want_dcp2_peer_ce = env_qsa_prefill_v0220_enabled()
            && aot.has_qsa_sparse_prefill_v0220()
            && Dcp2PeerCeStage::should_enable(
                dcp,
                intra_pix_p2p,
                all_pairs_p2p,
                runtime.is_mock(),
            );
        let dcp2_peer_ce_stage = if tp_sync.barrier_all_ok(rank as u32, want_dcp2_peer_ce) {
            let dcp_group_start = (rank / dcp) * dcp;
            let dcp_device_ids: Vec<i32> =
                tp_device_ids[dcp_group_start..dcp_group_start + dcp].to_vec();
            let init_res = Dcp2PeerCeStage::get_or_init_for_group(
                &runtime,
                &dcp_device_ids,
                dcp * qsa_q_heads,
                256,
            );
            let _ = runtime.set_device(device_id);
            if tp_sync.barrier_all_ok(rank as u32, init_res.is_ok()) {
                let stage = init_res?;
                if rank == 0 {
                    tracing::info!(
                        dcp_device_ids = ?dcp_device_ids,
                        chunk_tokens = Dcp2PeerCeStage::CHUNK_TOKENS,
                        total_dcp_heads = dcp * qsa_q_heads,
                        "initialized lossless pair-local CE-DMA Dcp2PeerCeStage (Contract C-202: 0 DDR4, 0 CPU sync)"
                    );
                }
                Some(stage)
            } else {
                if let Err(err) = init_res {
                    tracing::warn!(
                        rank,
                        error = %err,
                        "Dcp2PeerCeStage init failed; falling back cleanly to Dcp2Fp16Stage (CHUNK_TOKENS=6144)"
                    );
                }
                None
            }
        } else {
            None
        };

        let dcp2_fp16_use_host_pinned = !switch_full_mesh || !intra_pix_p2p;
        let want_dcp2_fp16_stage = dcp2_peer_ce_stage.is_none()
            && dcp == 2
            && env_qsa_prefill_v0220_enabled()
            && aot.has_qsa_sparse_prefill_v0220();
        let dcp2_fp16_stage = if tp_sync.barrier_all_ok(rank as u32, want_dcp2_fp16_stage) {
            let dcp_group_start = (rank / dcp) * dcp;
            let dcp_device_ids: Vec<i32> =
                tp_device_ids[dcp_group_start..dcp_group_start + dcp].to_vec();
            match Dcp2Fp16Stage::allocate_and_register(
                &runtime,
                dcp_rank,
                &dcp_device_ids,
                dcp * qsa_q_heads,
                256,
                dcp2_fp16_use_host_pinned,
                &tp_sync,
                rank,
            ) {
                Ok(stage) => {
                    if rank == 0 && stage.is_some() {
                        tracing::info!(
                            use_host_pinned = dcp2_fp16_use_host_pinned,
                            chunk_tokens = Dcp2Fp16Stage::CHUNK_TOKENS,
                            switch_full_mesh,
                            intra_pix_p2p,
                            "initialized lossless FP16 Dcp2Fp16Stage fallback (HostPinnedDMA on PHB/NODE, BAR1 UVA on switch mesh)"
                        );
                    }
                    stage
                }
                Err(err) => {
                    tracing::warn!(
                        rank,
                        error = %err,
                        "Dcp2Fp16Stage init failed; falling back cleanly to existing DCP2 path"
                    );
                    None
                }
            }
        } else {
            None
        };

        // 8. Size `max_seq_slots` safely for speculative widened GDN SSM rings on 16 GiB T10,
        //    then load worker-colocated `Qwen4SpecDrafterGpu` (Off / MTP4 / DFlash2-7 / DSpark-7).
        let (free_before_spec, _) = runtime.mem_get_info(device_id)?;
        let req_seq_slots = (config.max_num_seqs as usize).clamp(1, 64);
        let est_spec_slots = (config.spec_mode.num_draft_tokens() as usize) + 1;
        let max_seq_slots = if est_spec_slots > 1 {
            let per_seq_rec_bytes = gdn_count
                * (est_spec_slots * gdn_v_heads * 128 * 128 * 4
                    + (3 + est_spec_slots - 1) * gdn_conv_ch * 2)
                + (QWEN4_PLE_STATE_LEN + est_spec_slots - 1) * QWEN4_HC_HIDDEN * 2;
            // G05: TP-scaled spec drafter VRAM estimator (`256 MiB + 2048 MiB / tp`: 768 MiB @ TP4,
            // 1280 MiB @ TP2, 2304 MiB @ TP1, 512 MiB @ TP8) + reserve >= 60% for Paged QSA KV cache!
            let est_spec_drafter_bytes = (256 * 1024 * 1024usize)
                .saturating_add((2048 * 1024 * 1024usize) / tp.max(1));
            let rec_cap_bytes = free_before_spec.saturating_sub(est_spec_drafter_bytes) * 35 / 100;
            let fit = if per_seq_rec_bytes > 0 {
                (rec_cap_bytes / per_seq_rec_bytes).max(1)
            } else {
                req_seq_slots
            };
            req_seq_slots.min(fit)
        } else {
            req_seq_slots
        };

        let t_spec_and_dual = Instant::now();
        // Probe decoupled `rank<N>-<fp>.mtp.sm75pack` sidecar when `SpecMode::Mtp` is active so
        // toggling `Off <-> DFlash2 <-> MTP` reuses the base pack 100% AND hydrates MTP4 warm!
        if matches!(config.spec_mode, SpecMode::Mtp { .. })
            && pack_allows_read
            && hydrated_spec_mtp4_meta.is_none()
        {
            if let Some(ref pk) = pack_key_opt {
                if let Ok(Some((meta_b, spec_t))) =
                    try_hydrate_qwen4_mtp_sidecar(&pack_spec, pk, rank, &runtime, &stream)
                {
                    hydrated_spec_mtp4_meta = Some(meta_b);
                    hydrated_spec_tensors = spec_t;
                }
            }
        }
        let mut mtp_sidecar_hydrated = false;
        let spec_drafter = match &config.spec_mode {
            SpecMode::DFlash2 {
                draft_model_path,
                num_spec_tokens,
                block_size,
            } => {
                let mut drafter = Qwen4DFlash2GpuDrafter::load_with_quant(
                    draft_model_path,
                    *num_spec_tokens,
                    *block_size,
                    rank as u32,
                    tp as u32,
                    device_id,
                    &runtime,
                    max_seq_slots,
                    dense_quant,
                    actual_lm_head_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    num_sms,
                )?;
                drafter.set_shared_lm_head_int8(lm_head_tp.as_shared_lm_head());
                quant_summary.merge(drafter.quant_summary());
                Qwen4SpecDrafterGpu::DFlash2(Box::new(drafter))
            }
            SpecMode::Mtp { num_spec_tokens } => {
                let hydrated = if let Some(ref meta_bytes) = hydrated_spec_mtp4_meta {
                    Qwen4SpecDrafterGpu::try_hydrate_mtp4_from_pack(
                        meta_bytes,
                        &mut hydrated_spec_tensors,
                        &config,
                        *num_spec_tokens,
                        rank as u32,
                        tp as u32,
                        device_id,
                        &runtime,
                        max_seq_slots,
                    )?
                } else {
                    None
                };
                if let Some(d) = hydrated {
                    mtp_sidecar_hydrated = true;
                    d
                } else {
                    Qwen4SpecDrafterGpu::load_for_config(
                        &config,
                        rank as u32,
                        tp as u32,
                        device_id,
                        &runtime,
                        &aot,
                        max_seq_slots,
                    )?
                }
            }
            _ => Qwen4SpecDrafterGpu::load_for_config(
                &config,
                rank as u32,
                tp as u32,
                device_id,
                &runtime,
                &aot,
                max_seq_slots,
            )?,
        };
        hydrated_spec_mtp4_meta.take();
        hydrated_spec_tensors.clear();
        let max_spec_slots = if spec_drafter.is_active() {
            spec_drafter.num_spec_tokens() + 1
        } else {
            1
        };
        let gdn_conv_state_len = 3 + max_spec_slots - 1;
        let ple_state_buf_len = QWEN4_PLE_STATE_LEN + max_spec_slots - 1;

        let (free_after_weights, _) = runtime.mem_get_info(device_id)?;
        let weights_vram_bytes = free_before_weights
            .saturating_sub(free_after_weights)
            .saturating_sub(arena.capacity_bytes())
            .saturating_sub(int8_act_scratch.vram_bytes())
            .max(spec_drafter.weights_vram_bytes() as usize) as u64;

        // 8b. Contract C-106 / C-502 + v0.2.2-beta10 SSOT Dual-FP16 Persistent Weight Cache:
        //     Honor resolved `effective_tuning.dual_fp16_cache` (`Off` / `SharedOnly` / `Full`)
        //     deterministically across all TP ranks (preventing cross-rank `full` vs `shared_only`
        //     asymmetry and guaranteeing `Off` under both `fp16_quality` and `int8_speed`!).
        let (dual_fp16_mode, dual_fp16_full, dual_fp16_auto_shared) =
            if let Some(eff) = config.effective_tuning.as_ref() {
                match eff.dual_fp16_cache {
                    sm75_core::DualFp16ResolvedMode::Off => {
                        (DualFp16CacheMode::Disabled, false, false)
                    }
                    sm75_core::DualFp16ResolvedMode::SharedOnly => {
                        (DualFp16CacheMode::Auto, false, !is_qwen4_fp8)
                    }
                    sm75_core::DualFp16ResolvedMode::Full => {
                        let mode = if eff.dual_fp16_cache_policy == sm75_core::AutoBool::On {
                            DualFp16CacheMode::Enabled
                        } else {
                            DualFp16CacheMode::Auto
                        };
                        (mode, true, false)
                    }
                }
            } else {
                let mode = match config.tuning.dual_fp16_cache {
                    sm75_core::AutoBool::On => DualFp16CacheMode::Enabled,
                    sm75_core::AutoBool::Off => DualFp16CacheMode::Disabled,
                    sm75_core::AutoBool::Auto => {
                        if matches!(
                            dense_quant,
                            DenseQuantMode::Fp16 | DenseQuantMode::Int8Group128
                        ) {
                            DualFp16CacheMode::Disabled
                        } else {
                            env_dual_fp16_cache_mode()
                        }
                    }
                };
                let total_mib = total_vram / (1024 * 1024);
                let full_min = (total_mib.saturating_mul(7680) / 16_384)
                    .clamp(3072, 16_384)
                    .saturating_mul(1024 * 1024);
                let shared_min = (total_mib.saturating_mul(4096) / 16_384)
                    .clamp(1536, 8192)
                    .saturating_mul(1024 * 1024);
                // Synchronize minimum free VRAM across TP ranks so ranks never diverge.
                let min_free_after_weights = if tp > 1 {
                    let (free_vals, _) =
                        tp_sync.register_and_exchange_p2p(rank, free_after_weights as u64, 0);
                    free_vals
                        .into_iter()
                        .map(|v| v as usize)
                        .min()
                        .unwrap_or(free_after_weights)
                } else {
                    free_after_weights
                };
                let full = should_enable_dual_fp16_cache_with_min(
                    mode,
                    min_free_after_weights,
                    full_min,
                );
                let shared = mode == DualFp16CacheMode::Auto
                    && !is_qwen4_fp8
                    && !full
                    && min_free_after_weights >= shared_min;
                (mode, full, shared)
            };
        const DUAL_FP16_AUTO_SHARED_BUDGET_BYTES: usize = 128 * 1024 * 1024;
        let live_dual_fp16_label = if dual_fp16_full {
            "full"
        } else if dual_fp16_auto_shared {
            "shared_only"
        } else {
            "off"
        };
        let mut dual_fp16_dense: HashMap<NativeFp8DenseKey, DeviceBuffer> = if dual_fp16_full {
            std::mem::take(&mut hydrated_dual_fp16)
        } else if dual_fp16_auto_shared {
            hydrated_dual_fp16
                .drain()
                .filter(|((_, tag), _)| matches!(*tag, FP8_DENSE_SH_W13 | FP8_DENSE_SH_W2))
                .collect()
        } else {
            hydrated_dual_fp16.clear();
            HashMap::new()
        };
        let dual_fp16_hydrated_count = dual_fp16_dense.len();
        if dual_fp16_full || dual_fp16_auto_shared {
            let mut cached_bytes: usize = dual_fp16_dense.values().map(DeviceBuffer::len).sum();
            const DUAL_FP16_SAFETY_FLOOR_BYTES: usize = 2048 * 1024 * 1024;
            // Priority 1: Dequantize any native FP8 dense projections directly on GPU once!
            if dual_fp16_full {
                for (&key, w_fp8) in &native_fp8_dense {
                    let bytes = w_fp8.n * w_fp8.k * 2;
                    let (free_now, _) = runtime.mem_get_info(device_id)?;
                    if free_now < bytes.saturating_add(DUAL_FP16_SAFETY_FLOOR_BYTES) {
                        break;
                    }
                    let d_w = runtime.alloc_device(bytes)?;
                    unsafe {
                        aot.fp8_dequant_f16(
                            w_fp8.weight_fp8.as_ptr() as *const u8,
                            w_fp8.scale_inv.as_ptr(),
                            i32::from(w_fp8.scale_is_bf16),
                            d_w.raw_mut_ptr(),
                            w_fp8.n as i32,
                            w_fp8.k as i32,
                            w_fp8.block_r as i32,
                            w_fp8.block_c as i32,
                            stream.raw(),
                        )?;
                    }
                    cached_bytes += bytes;
                    dual_fp16_dense.insert(key, d_w);
                }
            }
            // Priority 2: On explicit `SM75_DUAL_FP16_CACHE=1` (covering both `Split` AND
            // `FusedInt8` `in_proj_qkvz`/`qkv_proj` for A/B testing!), or `Auto` NVFP4 shared
            // expert (`<= 128 MiB` budget), or INT8 projections missing `cublaslt_per_ch`,
            // materialize persistent FP16 copies from INT8 scales.
            let dequant_int8_row_range_to_fp16_buf =
                |w: &DenseLinearWeight,
                 row_start: usize,
                 row_len: usize,
                 allow_per_ch: bool,
                 budget_remaining: Option<usize>|
                 -> Result<Option<DeviceBuffer>> {
                    let DenseLinearWeight::Int8W8A8(flat) = w else {
                        return Ok(None);
                    };
                    if row_len == 0 || row_start.saturating_add(row_len) > flat.n {
                        return Ok(None);
                    }
                    if !allow_per_ch && flat.cublaslt_per_ch.is_some() {
                        return Ok(None);
                    }
                    let bytes = row_len * flat.k * 2;
                    if let Some(rem) = budget_remaining {
                        if bytes > rem {
                            return Ok(None);
                        }
                    }
                    let (free_now, _) = runtime.mem_get_info(device_id)?;
                    if free_now < bytes.saturating_add(DUAL_FP16_SAFETY_FLOOR_BYTES) {
                        return Ok(None);
                    }
                    if let Some(ref pc) = flat.cublaslt_per_ch {
                        let mut h_q = vec![0u8; flat.n * flat.k];
                        let mut h_s = vec![0f32; flat.n];
                        pc.qweight_rowmajor.copy_to_host(&mut h_q)?;
                        pc.w_scale_ch.copy_to_host(bytemuck::cast_slice_mut(&mut h_s))?;
                        let mut h_f16 = vec![0u16; row_len * flat.k];
                        let k = flat.k;
                        h_f16
                            .par_chunks_mut(k)
                            .enumerate()
                            .for_each(|(dr, dst_row)| {
                                let r = row_start + dr;
                                let s = h_s[r];
                                let src_row = &h_q[r * k..(r + 1) * k];
                                for c in 0..k {
                                    dst_row[c] =
                                        f32_to_f16_bits_clamped((src_row[c] as i8) as f32 * s);
                                }
                            });
                        return Ok(Some(upload_f16(&runtime, &h_f16)?));
                    }
                    if !flat.bs_is_humming_layout && (flat.k % 16) == 0 {
                        let n = flat.n;
                        let k = flat.k;
                        let groups = k / INT8_GROUP_SIZE;
                        let mut h_q = vec![0u8; n * k];
                        let mut h_s = vec![0f32; groups * n];
                        flat.qweight_flat.copy_to_host(&mut h_q)?;
                        flat.w_scale.copy_to_host(bytemuck::cast_slice_mut(&mut h_s))?;
                        let mut h_f16 = vec![0u16; row_len * k];
                        // `Int8FlatWeight` layout: `qweight_flat` is `[K/16, N, 16]` i8,
                        // `w_scale` is `[K/128, N]` f32!
                        h_f16
                            .par_chunks_mut(k)
                            .enumerate()
                            .for_each(|(dr, dst_row)| {
                                let r = row_start + dr;
                                for kg16 in 0..(k / 16) {
                                    let g = kg16 / 8;
                                    let s = h_s[g * n + r];
                                    let src_base = (kg16 * n + r) * 16;
                                    let dst_base = kg16 * 16;
                                    for j in 0..16 {
                                        dst_row[dst_base + j] = f32_to_f16_bits_clamped(
                                            (h_q[src_base + j] as i8) as f32 * s,
                                        );
                                    }
                                }
                            });
                        return Ok(Some(upload_f16(&runtime, &h_f16)?));
                    }
                    Ok(None)
                };
            let full_allow_per_ch = dual_fp16_mode == DualFp16CacheMode::Enabled;
            let dequant_int8_to_fp16_buf =
                |w: &DenseLinearWeight,
                 allow_per_ch: bool,
                 budget_remaining: Option<usize>|
                 -> Result<Option<DeviceBuffer>> {
                    let DenseLinearWeight::Int8W8A8(flat) = w else {
                        return Ok(None);
                    };
                    dequant_int8_row_range_to_fp16_buf(w, 0, flat.n, allow_per_ch, budget_remaining)
                };
            let qsa_q_cols = qsa_q_heads * 512;
            let qsa_kv_cols = qsa_kv_heads * 256;
            let gdn_v_span = gdn_v_heads * 128;
            let mut auto_shared_bytes = 0usize;
            for (layer_idx, layer) in layers.iter().enumerate() {
                if dual_fp16_full {
                    match &layer.attn {
                        AttentionBlockWeights::Gdn { w, .. } => {
                            match &w.in_proj {
                                GdnInProjWeights::Split {
                                    in_proj_qkv,
                                    in_proj_z,
                                    ..
                                } => {
                                    if !dual_fp16_dense
                                        .contains_key(&(layer_idx, FP8_DENSE_GDN_QKV))
                                    {
                                        if let Some(buf) = dequant_int8_to_fp16_buf(
                                            in_proj_qkv,
                                            full_allow_per_ch,
                                            None,
                                        )? {
                                            cached_bytes += buf.len();
                                            dual_fp16_dense
                                                .insert((layer_idx, FP8_DENSE_GDN_QKV), buf);
                                        }
                                    }
                                    if !dual_fp16_dense.contains_key(&(layer_idx, FP8_DENSE_GDN_Z))
                                    {
                                        if let Some(buf) = dequant_int8_to_fp16_buf(
                                            in_proj_z,
                                            full_allow_per_ch,
                                            None,
                                        )? {
                                            cached_bytes += buf.len();
                                            dual_fp16_dense
                                                .insert((layer_idx, FP8_DENSE_GDN_Z), buf);
                                        }
                                    }
                                }
                                GdnInProjWeights::FusedInt8 { in_proj_qkvz, .. }
                                    if dual_fp16_mode == DualFp16CacheMode::Enabled =>
                                {
                                    if !dual_fp16_dense
                                        .contains_key(&(layer_idx, FP8_DENSE_GDN_QKV))
                                    {
                                        if let Some(buf) = dequant_int8_row_range_to_fp16_buf(
                                            in_proj_qkvz,
                                            0,
                                            gdn_conv_ch,
                                            true,
                                            None,
                                        )? {
                                            cached_bytes += buf.len();
                                            dual_fp16_dense
                                                .insert((layer_idx, FP8_DENSE_GDN_QKV), buf);
                                        }
                                    }
                                    if !dual_fp16_dense.contains_key(&(layer_idx, FP8_DENSE_GDN_Z))
                                    {
                                        if let Some(buf) = dequant_int8_row_range_to_fp16_buf(
                                            in_proj_qkvz,
                                            gdn_conv_ch,
                                            gdn_v_span,
                                            true,
                                            None,
                                        )? {
                                            cached_bytes += buf.len();
                                            dual_fp16_dense
                                                .insert((layer_idx, FP8_DENSE_GDN_Z), buf);
                                        }
                                    }
                                }
                                _ => {}
                            }
                            if !dual_fp16_dense.contains_key(&(layer_idx, FP8_DENSE_GDN_OUT)) {
                                if let Some(buf) = dequant_int8_to_fp16_buf(
                                    &w.out_proj,
                                    full_allow_per_ch,
                                    None,
                                )? {
                                    cached_bytes += buf.len();
                                    dual_fp16_dense.insert((layer_idx, FP8_DENSE_GDN_OUT), buf);
                                }
                            }
                        }
                        AttentionBlockWeights::Qsa { w, .. } => {
                            match &w.qkv {
                                QsaQkvWeights::Split {
                                    q_proj,
                                    k_proj,
                                    v_proj,
                                    ..
                                } => {
                                    for (tag, dw) in [
                                        (FP8_DENSE_QSA_Q, q_proj),
                                        (FP8_DENSE_QSA_K, k_proj),
                                        (FP8_DENSE_QSA_V, v_proj),
                                    ] {
                                        if !dual_fp16_dense.contains_key(&(layer_idx, tag)) {
                                            if let Some(buf) = dequant_int8_to_fp16_buf(
                                                dw,
                                                full_allow_per_ch,
                                                None,
                                            )? {
                                                cached_bytes += buf.len();
                                                dual_fp16_dense.insert((layer_idx, tag), buf);
                                            }
                                        }
                                    }
                                }
                                QsaQkvWeights::FusedInt8 { qkv_proj, .. }
                                    if dual_fp16_mode == DualFp16CacheMode::Enabled =>
                                {
                                    for (tag, r0, rlen) in [
                                        (FP8_DENSE_QSA_Q, 0, qsa_q_cols),
                                        (FP8_DENSE_QSA_K, qsa_q_cols, qsa_kv_cols),
                                        (FP8_DENSE_QSA_V, qsa_q_cols + qsa_kv_cols, qsa_kv_cols),
                                    ] {
                                        if !dual_fp16_dense.contains_key(&(layer_idx, tag)) {
                                            if let Some(buf) = dequant_int8_row_range_to_fp16_buf(
                                                qkv_proj, r0, rlen, true, None,
                                            )? {
                                                cached_bytes += buf.len();
                                                dual_fp16_dense.insert((layer_idx, tag), buf);
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                            if !dual_fp16_dense.contains_key(&(layer_idx, FP8_DENSE_QSA_O)) {
                                if let Some(buf) = dequant_int8_to_fp16_buf(
                                    &w.o_proj,
                                    full_allow_per_ch,
                                    None,
                                )? {
                                    cached_bytes += buf.len();
                                    dual_fp16_dense.insert((layer_idx, FP8_DENSE_QSA_O), buf);
                                }
                            }
                        }
                    }
                }
                for (tag, dw) in [
                    (FP8_DENSE_SH_W13, &layer.moe.shared_w13),
                    (FP8_DENSE_SH_W2, &layer.moe.shared_w2),
                ] {
                    if !dual_fp16_dense.contains_key(&(layer_idx, tag)) {
                        let (sh_allow_per_ch, sh_budget) = if full_allow_per_ch {
                            (true, None)
                        } else if dual_fp16_auto_shared {
                            (
                                true,
                                Some(
                                    DUAL_FP16_AUTO_SHARED_BUDGET_BYTES
                                        .saturating_sub(auto_shared_bytes),
                                ),
                            )
                        } else {
                            (false, None)
                        };
                        if let Some(buf) =
                            dequant_int8_to_fp16_buf(dw, sh_allow_per_ch, sh_budget)?
                        {
                            let sz = buf.len();
                            cached_bytes += sz;
                            if dual_fp16_auto_shared && !full_allow_per_ch {
                                auto_shared_bytes += sz;
                            }
                            dual_fp16_dense.insert((layer_idx, tag), buf);
                        }
                    }
                }
            }
            stream.synchronize()?;
            if rank == 0 && !dual_fp16_dense.is_empty() {
                tracing::info!(
                    mode = ?dual_fp16_mode,
                    tensors = dual_fp16_dense.len(),
                    hydrated_from_pack = dual_fp16_hydrated_count,
                    vram_mib = cached_bytes / (1024 * 1024),
                    free_after_weights_mib = free_after_weights / (1024 * 1024),
                    "populated persistent Dual-FP16 dense cache for Prefill (Contract C-106)"
                );
            }
        }
        // Beta9 #4C: D2D-concat Dual-FP16 GDN `(QKV=0, Z=1)` into contiguous `[qkv_rows + z_rows, 2048]`
        // `(FP8_DENSE_GDN_QKVZ=9)` on BOTH cold load and legacy `.sm75pack` v2 hydration (net +0 B VRAM).
        for (layer_idx, layer) in layers.iter().enumerate() {
            if matches!(layer.attn, AttentionBlockWeights::Gdn { .. })
                && !dual_fp16_dense.contains_key(&(layer_idx, FP8_DENSE_GDN_QKVZ))
                && dual_fp16_dense.contains_key(&(layer_idx, FP8_DENSE_GDN_QKV))
                && dual_fp16_dense.contains_key(&(layer_idx, FP8_DENSE_GDN_Z))
            {
                let qkv_len = dual_fp16_dense[&(layer_idx, FP8_DENSE_GDN_QKV)].len();
                let z_len = dual_fp16_dense[&(layer_idx, FP8_DENSE_GDN_Z)].len();
                let fused_buf = runtime.alloc_device(qkv_len.saturating_add(z_len))?;
                unsafe {
                    let qkv_ptr = dual_fp16_dense[&(layer_idx, FP8_DENSE_GDN_QKV)].as_ptr();
                    let z_ptr = dual_fp16_dense[&(layer_idx, FP8_DENSE_GDN_Z)].as_ptr();
                    runtime.memcpy_d2d_async(fused_buf.raw_mut_ptr(), qkv_ptr, qkv_len, &stream)?;
                    runtime.memcpy_d2d_async(
                        (fused_buf.raw_mut_ptr() as *mut u8).add(qkv_len) as *mut c_void,
                        z_ptr,
                        z_len,
                        &stream,
                    )?;
                }
                stream.synchronize()?;
                let _ = dual_fp16_dense.remove(&(layer_idx, FP8_DENSE_GDN_QKV));
                let _ = dual_fp16_dense.remove(&(layer_idx, FP8_DENSE_GDN_Z));
                dual_fp16_dense.insert((layer_idx, FP8_DENSE_GDN_QKVZ), fused_buf);
            }
        }
        let dual_fp16_gdn_qkvz_fused = gdn_count > 0
            && layers.iter().enumerate().all(|(layer_idx, layer)| {
                !matches!(layer.attn, AttentionBlockWeights::Gdn { .. })
                    || dual_fp16_dense.contains_key(&(layer_idx, FP8_DENSE_GDN_QKVZ))
            });
        let router_sg_row_stride = if !layers.is_empty()
            && layers.iter().all(|l| {
                l.moe.router_and_shared_gate.len()
                    >= QWEN4_ROUTER_SG_PADDED_N * QWEN4_HIDDEN_SIZE * 2
            }) {
            QWEN4_ROUTER_SG_PADDED_N
        } else {
            257
        };

        // Beta9 #6: Lazy `Fp8HalfRing` init — allocated ONLY when `effective_fp8_half_ring()` is
        // active and at least one `native_fp8_dense` tensor is not covered by `dual_fp16_dense`
        // (strictly 0 B VRAM on NVFP4 / default FP8 / full Dual-FP16!).
        let has_uncovered_native_fp8 = native_fp8_dense
            .keys()
            .any(|k| !dual_fp16_dense.contains_key(k));
        let fp8_half_ring = if config.effective_fp8_half_ring() && has_uncovered_native_fp8 {
            let max_slot_bytes = native_fp8_dense
                .iter()
                .filter(|(k, _)| !dual_fp16_dense.contains_key(*k))
                .map(|(_, e)| e.n.saturating_mul(e.k).saturating_mul(2))
                .max()
                .unwrap_or(0);
            if max_slot_bytes > 0 {
                let ring = Fp8HalfRing::create(&runtime, tp, max_slot_bytes)?;
                if rank == 0 {
                    tracing::info!(
                        slots = ring.num_slots(),
                        slot_mib = format_args!("{:.2}", (ring.slot_bytes() as f64) / (1024.0 * 1024.0)),
                        total_mib = format_args!("{:.2}", (ring.vram_bytes() as f64) / (1024.0 * 1024.0)),
                        "initialized lazy Fp8HalfRing for native FP8 dense prefill (v0.2.2-beta9)"
                    );
                }
                Some(ring)
            } else {
                None
            }
        } else {
            None
        };

        let spec_and_dual_ms = t_spec_and_dual.elapsed().as_secs_f64() * 1000.0;

        // 8c. Contract C-502: Prepare true post-ready non-blocking `.sm75pack` v2 commit plan
        //     (lightweight immutable GPU weight descriptors only -> ~0 ms startup stall; actual
        //     D2H + NVMe write runs post-ready 1 rank at a time after KV alloc & CUDA Graph warmup!).
        let mut pack_commit_enqueue_ms = 0.0f64;
        let mut pending_post_ready_pack = None;
        if !hydrated_from_pack {
            if let Some(ref pk) = pack_key_opt {
                let t_pack_c = Instant::now();
                let async_commit = config.pack_async_commit && pack_async_commit_from_env();
                let committed_bytes = match prepare_qwen4_pack_commit_plan(
                    &pack_spec,
                    pk,
                    rank,
                    device_id,
                    &runtime,
                    tp,
                    ep,
                    &config.pack_cache_mode,
                    is_qwen4_fp8,
                    vocab_size,
                    vocab_offset,
                    vocab_end,
                    ple_layer_idx,
                    use_skinny_vec4,
                    &embed_tokens,
                    &lm_head_tp,
                    lm_head_qpn4.as_ref(),
                    &final_hc_mixer,
                    ple_weights.as_ref(),
                    &layers,
                    &dual_fp16_dense,
                    &spec_drafter,
                    &quant_summary,
                ) {
                    Ok(Some(plan)) => {
                        if async_commit {
                            let bytes = plan.total_payload_bytes();
                            pending_post_ready_pack = Some(plan);
                            bytes
                        } else {
                            match plan.execute_sync() {
                                Ok(b) => b,
                                Err(err) => {
                                    tracing::warn!(rank, error = %err, "synchronous .sm75pack commit skipped");
                                    0
                                }
                            }
                        }
                    }
                    Ok(None) => 0,
                    Err(err) => {
                        tracing::warn!(rank, error = %err, "best-effort .sm75pack commit plan skipped");
                        0
                    }
                };
                pack_commit_enqueue_ms = t_pack_c.elapsed().as_secs_f64() * 1000.0;
                pack_cache_status = Some(pack_cache_miss_status(
                    pk.short_hex(),
                    t0.elapsed().as_secs_f64() * 1000.0,
                    committed_bytes,
                ));
            }
        } else if spec_drafter.needs_mtp_multi_hidden() && !mtp_sidecar_hydrated {
            // Base `.sm75pack` hit cache, but decoupled `.mtp.sm75pack` sidecar was cold ->
            // schedule sidecar-only post-ready commit so future MTP restarts hydrate 100% warm!
            if let Some(ref pk) = pack_key_opt {
                let async_commit = config.pack_async_commit && pack_async_commit_from_env();
                match prepare_qwen4_mtp_sidecar_commit_plan(
                    &pack_spec,
                    pk,
                    rank,
                    device_id,
                    &runtime,
                    tp,
                    ep,
                    &config.pack_cache_mode,
                    &spec_drafter,
                ) {
                    Ok(Some(plan)) => {
                        if async_commit {
                            pending_post_ready_pack = Some(plan);
                        } else if let Err(err) = plan.execute_sync() {
                            tracing::warn!(rank, error = %err, "synchronous Qwen4 .mtp.sm75pack commit skipped");
                        }
                    }
                    Ok(None) => {}
                    Err(err) => {
                        tracing::warn!(rank, error = %err, "best-effort Qwen4 .mtp.sm75pack plan skipped");
                    }
                }
            }
        }
        let _ = host_malloc_trim();

        // 9. Allocate fixed recurrent state pools (widened by `max_spec_slots` when spec active!).
        if rank == 0 {
            let src = if hydrated_from_pack { "pack_v2" } else { "safetensors" };
            sm75_core::metrics::emit_startup_stage("stage_start", "kv_alloc", Some(src), None, None);
        }
        let t_kv_alloc = Instant::now();
        let ple_conv_state = if ple_weights.is_some() {
            let bytes = max_seq_slots * ple_state_buf_len * QWEN4_HC_HIDDEN * 2;
            let mut buf = runtime.alloc_device(bytes)?;
            buf.zero_async(&stream)?;
            Some(buf)
        } else {
            None
        };

        let mut gdn_pools = Vec::with_capacity(gdn_count);
        for _ in 0..gdn_count {
            let conv_bytes = max_seq_slots * gdn_conv_state_len * gdn_conv_ch * 2;
            let ssm_bytes = max_seq_slots * max_spec_slots * gdn_v_heads * 128 * 128 * 4;
            let mut conv_state = runtime.alloc_device(conv_bytes)?;
            let mut ssm_state = runtime.alloc_device(ssm_bytes)?;
            conv_state.zero_async(&stream)?;
            ssm_state.zero_async(&stream)?;
            gdn_pools.push(GdnRecurrentPool {
                conv_state,
                ssm_state,
            });
        }
        stream.synchronize()?;

        // 10. Reserve bounded Pool3 GPU checkpoint VRAM BEFORE sizing the unlocked QSA KV pool
        //     (prevents runtime OOM under full KV load while preserving >= 3.5M NVFP4 KV tokens).
        //     Honor `config.enable_prefix_caching` directly; keep `SM75_DISABLE_PREFIX_CACHE`
        //     only as a logged deprecated fallback when explicitly set.
        let legacy_disable_prefix = std::env::var("SM75_DISABLE_PREFIX_CACHE")
            .ok()
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
            .unwrap_or(false);
        if legacy_disable_prefix && rank == 0 {
            tracing::warn!(
                "SM75_DISABLE_PREFIX_CACHE is deprecated; prefer --enable-prefix-caching=false (or SM75_ENABLE_PREFIX_CACHING=0)"
            );
        }
        let prefix_caching_enabled = config
            .effective_tuning
            .as_ref()
            .map_or(config.enable_prefix_caching, |e| e.enable_prefix_caching)
            && !legacy_disable_prefix;
        let max_pool3_slots = if !prefix_caching_enabled {
            0usize
        } else if let Some(eff) = config.effective_tuning.as_ref() {
            (eff.pool3_max_slots as usize).min(256)
        } else if let Some(s) = config.tuning.pool3_max_slots {
            (s as usize).min(256)
        } else {
            resolve_pool3_max_slots(DEFAULT_QWEN4_POOL3_MAX_SLOTS)
        };
        let max_pool3_host_spill_slots = if !prefix_caching_enabled {
            0usize
        } else if let Some(eff) = config.effective_tuning.as_ref() {
            eff.pool3_host_spill_slots
        } else if let Some(s) = config.tuning.pool3_host_spill_slots {
            s
        } else {
            resolve_qwen4_pool3_max_host_spill_slots(tp)
        };
        let pool3_reserved_bytes = Pool3GpuCheckpointBank::bytes_for_slots(
            gdn_pools.len(),
            gdn_v_heads,
            gdn_conv_ch,
            ple_conv_state.is_some(),
            max_pool3_slots,
        );
        let comp_page_size = (QWEN4_QSA_PAGE_SIZE * dcp) / QWEN4_QSA_COMPRESS_RATIO;
        // v0.2.2-beta11: Resolve Prefill INT8 AR, QSA Pool-2 INT8-SoA, and Qwen4-FP8 MoE
        // FP16-prescaled accumulator policies once at startup (zero env lookups on hot paths;
        // `PrecisionMode::Fp16Quality` keeps all three strictly lossless FP16 / FP32).
        let startup_debug_overrides = config
            .effective_tuning
            .as_ref()
            .map(|eff| DebugOverrides::from_entries(eff.active_debug_overrides.clone()))
            .unwrap_or_else(DebugOverrides::from_env);
        let prefill_ar_force_fp16 = startup_debug_overrides.prefill_ar_force_fp16;
        let prefill_ar_dtype = if prefill_ar_force_fp16 {
            PrefillArDType::Fp16
        } else {
            config.effective_prefill_ar_dtype()
        };
        let prefill_ar_oneway_d2h = prefill_ar_dtype == PrefillArDType::Int8
            && (config
                .effective_tuning
                .as_ref()
                .map_or(config.prefill_ar_oneway_d2h, |eff| eff.prefill_ar_oneway_d2h)
                || startup_debug_overrides.prefill_ar_oneway_d2h);
        let dbg_qsa_force_fp16 = startup_debug_overrides.qsa_indexer_force_fp16;
        let requested_qsa_indexer_dtype = config.effective_qsa_indexer_dtype();
        let qsa_indexer_dtype = if requested_qsa_indexer_dtype == QsaIndexerDType::Int8
            && !dbg_qsa_force_fp16
            && aot.has_qsa_int8_indexer_all()
            && (comp_page_size & 3) == 0
        {
            QsaIndexerDType::Int8
        } else {
            if requested_qsa_indexer_dtype == QsaIndexerDType::Int8 && rank == 0 {
                tracing::warn!(
                    dbg_qsa_force_fp16,
                    has_qsa_int8_indexer_all = aot.has_qsa_int8_indexer_all(),
                    comp_page_size,
                    "falling back QSA Pool-2 indexer to lossless FP16"
                );
            }
            QsaIndexerDType::Fp16
        };
        let actual_quant = if is_qwen4_fp8 {
            QuantScheme::Fp8
        } else {
            QuantScheme::Nvfp4Mixed
        };
        let eff_precision_mode = config
            .effective_tuning
            .as_ref()
            .map_or(config.precision_mode, |eff| eff.precision_mode);
        let moe_accum_policy = config
            .effective_tuning
            .as_ref()
            .map_or(config.moe_prefill_accum, |eff| eff.moe_prefill_accum_policy);
        let env_moe_accum_override = std::env::var("SM75_MOE_PREFILL_ACCUM")
            .ok()
            .and_then(|raw| MoePrefillAccumMode::parse_str(&raw).ok())
            .filter(|&m| m != MoePrefillAccumMode::Auto);
        let resolved_moe_accum = if config.effective_tuning.is_some()
            || config.moe_prefill_accum != MoePrefillAccumMode::Auto
        {
            if config.quant == actual_quant {
                config.effective_moe_prefill_accum()
            } else {
                resolve_moe_prefill_accum(
                    config.arch,
                    actual_quant,
                    eff_precision_mode,
                    moe_accum_policy,
                )
            }
        } else {
            resolve_moe_prefill_accum(
                config.arch,
                actual_quant,
                eff_precision_mode,
                env_moe_accum_override.unwrap_or(moe_accum_policy),
            )
        };
        let moe_prefill_accum_mode = resolved_moe_accum.to_aot_abi_mode();
        let (free_for_kv, total_mem) = runtime.mem_get_info(device_id)?;
        let used_now = total_mem.saturating_sub(free_for_kv);
        let target_total = ((total_mem as f64) * (config.gpu_memory_utilization as f64)) as usize;
        let safety_headroom = 384 * 1024 * 1024usize;
        // Contract C-106: Reserve 960 MiB on rank 0 BEFORE KV pool sizing ONLY when Vision ViT
        // residency is explicitly `Resident` (`vision_is_resident`). Under default `Ephemeral`
        // (`0 GiB` idle VRAM), reserve `0 B` to reclaim `+0.96 GiB/GPU` for KV cache!
        let vision_reserved_bytes = if config.vision_enabled
            && rank == 0
            && vision_prefix.is_some()
            && vision_is_resident
        {
            960 * 1024 * 1024usize
        } else {
            0usize
        };
        let kv_budget_bytes = target_total
            .saturating_sub(used_now)
            .min(free_for_kv.saturating_sub(safety_headroom))
            .saturating_sub(pool3_reserved_bytes)
            .saturating_sub(vision_reserved_bytes);

        let kv_dtype = config.kv_dtype;
        let kv_row_bytes = kv_dtype.bytes_per_kv_head_token(256);
        let main_block_bytes_per_layer =
            2 * QWEN4_QSA_PAGE_SIZE * qsa_kv_heads * kv_row_bytes;

        let mut idx_block_bytes_total = 0usize;
        let mut qsa_pool_specs: Vec<(Option<usize>, f32)> = Vec::with_capacity(qsa_count);
        for layer in &layers {
            if let AttentionBlockWeights::Qsa { ref w, .. } = layer.attn {
                if let Some(ref idxw) = w.indexer {
                    // QSA Pool-2 compressed-4 K cache (`Fp16`: `256 B/blk`, `Int8`: `132 B/blk`)
                    let b = qsa_indexer_dtype
                        .bytes_per_compressed_page(comp_page_size as u64, idxw.idx_dim as u64)
                        as usize;
                    idx_block_bytes_total += b;
                    qsa_pool_specs.push((Some(idxw.idx_dim), w.v_scale));
                } else {
                    qsa_pool_specs.push((None, w.v_scale));
                }
            }
        }
        let per_block_all_layers = qsa_count * main_block_bytes_per_layer + idx_block_bytes_total;
        if per_block_all_layers == 0 {
            return Err(Sm75Error::Internal(
                "QSA KV per_block_all_layers computed as 0".to_string(),
            ));
        }

        // Wave R1-B.2 Turbo Upgrade 4: unlock full VRAM-budgeted KV pool (`num_kv_blocks = max_fit_blocks`),
        // removing artificial `wanted` truncation while computing DCP-aware `per_seq_blocks` for validation/logging.
        let (num_kv_blocks, per_seq_blocks) =
            compute_kv_pool_blocks(kv_budget_bytes, per_block_all_layers, config.max_model_len, dcp);
        if per_seq_blocks > 0 && num_kv_blocks < per_seq_blocks && rank == 0 {
            tracing::warn!(
                num_kv_blocks,
                per_seq_blocks,
                max_model_len = config.max_model_len,
                kv_tokens = num_kv_blocks * QWEN4_QSA_PAGE_SIZE * dcp,
                dcp,
                "GPU KV pool fits fewer blocks than one full max_model_len sequence; effective max context capped by kv_tokens"
            );
        }

        let mut qsa_pools = Vec::with_capacity(qsa_count);
        let mut kv_vram_bytes = 0u64;
        let one_kv_block_bytes = QWEN4_QSA_PAGE_SIZE * qsa_kv_heads * kv_row_bytes;
        for (idx_dim_opt, v_scale) in qsa_pool_specs {
            let kv_bytes = num_kv_blocks * one_kv_block_bytes;
            let k_cache = runtime.alloc_device(kv_bytes)?;
            let v_cache = runtime.alloc_device(kv_bytes)?;
            // Zero block 0 so startup decode CUDA Graph pre-capture reads finite zeros.
            unsafe {
                runtime.memset_zero_async(k_cache.raw_mut_ptr(), one_kv_block_bytes, &stream)?;
                runtime.memset_zero_async(v_cache.raw_mut_ptr(), one_kv_block_bytes, &stream)?;
            }
            kv_vram_bytes += (kv_bytes * 2) as u64;
            let (compressed_k_cache, raw_k_ring, idx_dim) = if let Some(id) = idx_dim_opt {
                let one_comp_block_bytes = qsa_indexer_dtype
                    .bytes_per_compressed_page(comp_page_size as u64, id as u64)
                    as usize;
                let ib = num_kv_blocks * one_comp_block_bytes;
                let comp_buf = runtime.alloc_device(ib)?;
                unsafe {
                    runtime.memset_zero_async(
                        comp_buf.raw_mut_ptr(),
                        one_comp_block_bytes,
                        &stream,
                    )?;
                }
                let ring_bytes = max_seq_slots * QWEN4_QSA_RING_CAP * id * 2;
                let mut ring_buf = runtime.alloc_device(ring_bytes)?;
                ring_buf.zero_async(&stream)?;
                kv_vram_bytes += (ib + ring_bytes) as u64;
                (Some(comp_buf), Some(ring_buf), id)
            } else {
                (None, None, 0)
            };
            let d_v_scales_fp8 = if (v_scale - 1.0f32).abs() > 1e-7 {
                let h_vs = vec![v_scale; qsa_kv_heads];
                Some(upload_f32(&runtime, &h_vs)?)
            } else {
                None
            };
            qsa_pools.push(QsaPagedKvPool {
                k_cache,
                v_cache,
                compressed_k_cache,
                raw_k_ring,
                d_v_scales_fp8,
                idx_dim,
            });
        }
        stream.synchronize()?;
        let kv_alloc_ms = t_kv_alloc.elapsed().as_secs_f64() * 1000.0;
        let load_source = if hydrated_from_pack {
            "pack_v2".to_string()
        } else {
            "safetensors".to_string()
        };
        let (pack_or_io_ms, h2d_quant_ms) = if hydrated_from_pack {
            let p_ms = pack_cache_status
                .as_ref()
                .map(|s| s.load_ms)
                .unwrap_or(weights_phase_ms);
            (p_ms, spec_and_dual_ms)
        } else {
            (pack_commit_enqueue_ms, weights_phase_ms + spec_and_dual_ms)
        };
        let load_timing = ModelLoadTiming {
            load_source: load_source.clone(),
            pack_or_io_ms,
            h2d_quant_ms,
            kv_alloc_ms,
        };
        if rank == 0 {
            sm75_core::metrics::emit_startup_stage(
                "stage_done",
                "pack_or_io",
                Some(&load_source),
                Some(pack_or_io_ms),
                None,
            );
            sm75_core::metrics::emit_startup_stage(
                "stage_done",
                "h2d_quant",
                Some(&load_source),
                Some(h2d_quant_ms),
                None,
            );
            sm75_core::metrics::emit_startup_stage(
                "stage_done",
                "kv_alloc",
                Some(&load_source),
                Some(kv_alloc_ms),
                None,
            );
            crate::record_rank0_model_load_timing(&load_timing);
        }

        // 11. Allocate persistent unbounded DecodeGraphIO + EagerPinnedStaging outside StaticArena.
        //     Honors `effective_tuning.max_auto_decode_graph_ctx` (up to `1_048_576`, clamped to
        //     pool/max_model_len) — lifting the old arbitrary `524_288` cliff!
        let pool_max_tokens = num_kv_blocks * QWEN4_QSA_PAGE_SIZE * dcp;
        let auto_graph_ctx_cap = config
            .effective_tuning
            .as_ref()
            .map(|e| e.max_auto_decode_graph_ctx as usize)
            .filter(|&v| v > 0)
            .unwrap_or(MAX_AUTO_DECODE_GRAPH_CTX)
            .clamp(QWEN4_QSA_PAGE_SIZE * dcp, MAX_AUTO_DECODE_GRAPH_CTX);
        let max_graph_ctx = if config.max_model_len > 0 {
            (config.max_model_len as usize)
                .min(pool_max_tokens)
                .min(auto_graph_ctx_cap)
        } else {
            pool_max_tokens.min(auto_graph_ctx_cap)
        };
        let max_graph_blocks_per_seq = max_graph_ctx
            .div_ceil(QWEN4_QSA_PAGE_SIZE * dcp)
            .max(128);
        let graph_io = DecodeGraphIO::allocate(
            &runtime,
            &stream,
            max_seq_slots,
            max_graph_blocks_per_seq,
            spec_drafter.needs_dflash_aux(),
            spec_drafter.needs_mtp_multi_hidden(),
        )?;
        let eager_pins = EagerPinnedStaging::new(&runtime, max_bt, max_seq_slots)?;
        // `#2032` Pre-allocate persistent eager speculative aux buffers once at init (ZERO per-step
        // `alloc_device` + drop in eager prefill/decode!).
        let (eager_dflash_aux, eager_dflash_aux_cap_tokens) = if spec_drafter.needs_dflash_aux() {
            let cap = max_bt.max(MAX_DECODE_GRAPH_TOKENS);
            (
                Some(runtime.alloc_device(cap * 5 * QWEN4_HIDDEN_SIZE * 2)?),
                cap,
            )
        } else {
            (None, 0)
        };
        let (eager_mtp_hidden, eager_mtp_hidden_cap_tokens) =
            if spec_drafter.needs_mtp_multi_hidden() {
                let cap = max_bt.max(MAX_DECODE_GRAPH_TOKENS);
                (Some(runtime.alloc_device(cap * QWEN4_HC_HIDDEN * 2)?), cap)
            } else {
                (None, 0)
            };
        let copy_stream = runtime.create_stream()?;
        let stream_comm = runtime.create_stream()?;
        let hc_stream = runtime.create_stream()?;
        let hc_sync_ev = runtime.create_event()?;
        let comm_start_ev = runtime.create_event()?;
        let comm_half0_ev = runtime.create_event()?;
        let comm_done_ev = runtime.create_event()?;
        let ple_ready_ev = runtime.create_event()?;
        let verify_done_ev = runtime.create_event()?;
        let split_verify_enabled = env_split_verify_graph_enabled()
            && crate::context::cuda_graph_enabled_for_config(&config)
            && runtime.backend() == CudaBackend::RealCuda
            && ple_weights.is_some()
            && ctx.real_ple_table.is_some();

        let profile_enabled = config
            .effective_tuning
            .as_ref()
            .map_or(config.profile_layers, |e| e.profile_layers)
            || config.profile_layers
            || std::env::var("SM75_PROFILE_LAYERS").as_deref() == Ok("1");
        let profile_disable_graph =
            std::env::var("SM75_PROFILE_DISABLE_GRAPH").as_deref() == Ok("1");
        let dump_layer_stats =
            std::env::var("SM75_DUMP_LAYER_STATS").ok().as_deref() == Some("1");
        let profiler = if profile_enabled {
            Some(LayerProfiler::new(&runtime, profile_disable_graph)?)
        } else {
            None
        };

        if rank == 0 {
            tracing::info!(
                dense_quant = dense_quant.as_str(),
                lm_head_quant = actual_lm_head_quant.as_str(),
                decode_w8a8,
                has_hc_fused_int8,
                int8_sqnr_min_db = format_args!("{:.1}", int8_sqnr_min_db),
                has_humming_int8,
                quantized_tensors = quant_summary.quantized_tensors,
                w8a16_tensors = quant_summary.w8a16_tensors,
                fp16_fallback_tensors = quant_summary.fp16_fallback_tensors,
                min_sqnr_db = format_args!("{:.2}", quant_summary.min_sqnr_db_reported()),
                mean_sqnr_db = format_args!("{:.2}", quant_summary.mean_sqnr_db_reported()),
                saved_vram_mib = format_args!("{:.1}", quant_summary.saved_vram_mib()),
                int8_scratch_mib = format_args!(
                    "{:.2}",
                    (int8_act_scratch.vram_bytes() as f64) / (1024.0 * 1024.0)
                ),
                "Wave R1-B.2 Turbo SM75 INT8 Group128 quantization summary"
            );
        }

        let active_prefill_ar_route_str = if tp <= 1 || requested_ar_policy.is_noop() {
            "none"
        } else if requested_ar_policy.uses_nccl() {
            "nccl"
        } else {
            c202_prefill_ar
                .as_ref()
                .map(|ar| ar.route().as_str())
                .unwrap_or(match prefill_ar_route {
                    PrefillCollectiveRoute::HostPinnedPipe if host_pinned_ar.is_some() => {
                        "host_pinned_pipelined"
                    }
                    PrefillCollectiveRoute::HostPinnedPipe => "nccl",
                    PrefillCollectiveRoute::Tp4DirectRsPush4 => "tp4_direct_rs_push4",
                    PrefillCollectiveRoute::HierPixNodeAr { .. } => "hier_pix_node_ar",
                    PrefillCollectiveRoute::CopyEngineDma => "copy_engine_dma",
                    PrefillCollectiveRoute::NcclFp16 => "nccl",
                })
        };
        let active_ar_cap_toks = c202_prefill_ar
            .as_ref()
            .map(|ar| ar.cap_elems() / QWEN4_HIDDEN_SIZE)
            .or_else(|| {
                host_pinned_ar
                    .as_ref()
                    .map(|hp| hp.cap_elems() / QWEN4_HIDDEN_SIZE)
            })
            .unwrap_or(0);
        let dcp2_stage: Option<UnifiedDcpStage> = if let Some(peer_ce) = dcp2_peer_ce_stage {
            Some(UnifiedDcpStage::PeerCe(peer_ce))
        } else {
            dcp2_fp16_stage.map(UnifiedDcpStage::LegacyPair)
        };
        let active_dcp2_peer_ce = matches!(dcp2_stage, Some(UnifiedDcpStage::PeerCe(_)));
        let active_fused_int8_moe = env_moe_prefill_fused_enabled()
            && aot.has_moe_prefill_fused_int8_g128_sm75()
            && (QWEN4_HIDDEN_SIZE % 128) == 0
            && (moe_local_inter % 128) == 0
            && moe_num_local_experts <= 256
            && layers.iter().any(|l| {
                !l.moe.routed.has_fp16_fallback()
                    && matches!(
                        &l.moe.routed,
                        MoeRoutedExperts::Int8Group128 {
                            w13_bs_humming,
                            w2_qweight: Some(_),
                            w2_scale: Some(_),
                            w2_bs_humming,
                            ..
                        } if *w13_bs_humming == *w2_bs_humming
                    )
            });
        let active_gdn_wy_2cta = env_gdn_wy_2cta_enabled() && aot.has_gdn_wy_2cta_prefill();
        let active_dense_int8_fused = env_dense_int8_fused_prefill_enabled()
            && aot.has_dense_prefill_int8_g128_fp16out_sm75()
            && dense_quant == DenseQuantMode::Int8Group128;
        let active_qsa_bq2_min_vis = if aot.has_qsa_sparse_bq2_prefill() {
            qsa_bq2_min_vis.unwrap_or(0)
        } else {
            0
        };
        let active_moe_nvfp4_2cta_mode = if aot.has_moe_nvfp4_prefill_2cta_fp32_sm75() {
            match moe_nvfp4_2cta_mode {
                MoeNvfp42CtaMode::Auto => "auto",
                MoeNvfp42CtaMode::Enabled => "on",
                MoeNvfp42CtaMode::Disabled => "off",
            }
        } else {
            "unavailable"
        };
        let active_local_index_qk = env_local_index_qk_enabled();
        let active_prefill_hc_sp =
            resolve_prefill_hc_sp_enabled_with_mode(prefill_hc_sp_mode, switch_full_mesh);

        let (free_final, _) = runtime.mem_get_info(device_id)?;
        if rank == 0 {
            crate::context::update_live_runtime_facts(|facts| {
                facts.arch = Some(crate::context::model_arch_label(config.arch).to_string());
                facts.tp = Some(tp as u32);
                facts.prefill_ar_route = Some(active_prefill_ar_route_str.to_string());
                facts.switch_full_mesh = Some(switch_full_mesh);
                facts.arena_mib = Some(arena.capacity_bytes() / (1024 * 1024));
                facts.dual_fp16_cache = Some(live_dual_fp16_label.to_string());
                facts.skinny_moe_nvfp4 = Some(use_skinny_vec4);
                facts.kv_blocks = Some(num_kv_blocks as u64);
                facts.pix_group_size = Some(ctx.pix_group_size);
                facts.device_ids = tp_device_ids.clone();
                facts.per_gpu_vram_bytes = Some(total_vram as u64);
                facts.num_sms = Some(num_sms);
                facts.all_pairs_p2p = Some(all_pairs_p2p);
                facts.intra_pair_p2p = Some(intra_pix_p2p);
                facts.has_nccl = Some(runtime.has_nccl());
                facts.prefill_hc_sp = Some(active_prefill_hc_sp);
                facts.max_auto_decode_graph_ctx = Some(max_graph_ctx);
            });
        }
        tracing::info!(
            rank,
            device_id,
            elapsed_s = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
            weights_mib = weights_vram_bytes / (1024 * 1024),
            arena_mib = arena.capacity_bytes() / (1024 * 1024),
            kv_mib = kv_vram_bytes / (1024 * 1024),
            kv_blocks = num_kv_blocks,
            kv_tokens = num_kv_blocks * QWEN4_QSA_PAGE_SIZE * dcp,
            comp_page_size,
            max_graph_blocks_per_seq,
            dcp,
            max_seq_slots,
            max_spec_slots,
            spec_active = spec_drafter.is_active(),
            spec_k = spec_drafter.num_spec_tokens(),
            humming_prefill_bm64_ok,
            has_humming_int8,
            dense_quant = dense_quant.as_str(),
            lm_head_quant = actual_lm_head_quant.as_str(),
            prefill_ar_dtype = prefill_ar_dtype.as_str(),
            prefill_ar_oneway_d2h,
            qsa_indexer_dtype = qsa_indexer_dtype.as_str(),
            moe_prefill_accum_mode,
            prefill_ar_route = active_prefill_ar_route_str,
            dual_fp16_cache = live_dual_fp16_label,
            skinny_moe_nvfp4 = use_skinny_vec4,
            cublaslt_scratch_mib = cublaslt_int8_scratch_cap_bytes / (1024 * 1024),
            dcp2_peer_ce = active_dcp2_peer_ce,
            fused_int8_moe = active_fused_int8_moe,
            gdn_wy_2cta = active_gdn_wy_2cta,
            dense_int8_fused = active_dense_int8_fused,
            qsa_bq2_min_vis = active_qsa_bq2_min_vis,
            moe_nvfp4_2cta = active_moe_nvfp4_2cta_mode,
            prefill_hc_sp = active_prefill_hc_sp,
            local_index_qk = active_local_index_qk,
            cap_toks = active_ar_cap_toks,
            profile_layers = profile_enabled,
            free_vram_mib = free_final / (1024 * 1024),
            p2p_peers_ready = ctx.p2p_buffers.as_ref().is_some_and(|p| p.peers_initialized),
            "Qwen4FullGpuRunner (R1B SM75 INT8 + R1A compress4 + C-401/C-402/C-403 + unbounded graph) ready on GPU"
        );

        let pool3_bank = Pool3GpuCheckpointBank::with_host_spill_cap(
            gdn_pools.len(),
            gdn_v_heads,
            gdn_conv_ch,
            ple_conv_state.is_some(),
            max_pool3_slots,
            max_pool3_host_spill_slots,
        );
        let vision_embed_cache = Arc::new(VisionEmbedCache::from_config_with_ssd_dir(
            &config,
            config.ssd_cache.ssd_cache_dir.as_deref().map(Path::new),
            None,
        ));
        // G06 + Contract C-106 + v0.2.2-beta2: Gate eager Vision load strictly on `Resident`
        // (`vision_is_resident`) & `config.vision_enabled && rank == 0`, attaching `vision_embed_cache`!
        let vision_encoder = if vision_is_resident
            && config.vision_enabled
            && vision_residency_mode.is_enabled()
            && rank == 0
            && vision_prefix.is_some()
            && config.max_images_per_prompt > 0
        {
            let v_insp = RealCheckpointInspector::open(&config.model_path)?;
            load_qwen_vision_transformer(
                &v_insp,
                &runtime,
                &aot,
                device_id,
                vision_prefix.as_deref(),
                QWEN4_HIDDEN_SIZE,
                config.max_images_per_prompt,
                vision_residency_mode,
            )?
            .map(|vit| vit.with_embed_cache(Arc::clone(&vision_embed_cache)))
        } else {
            None
        };

        // Spawn post-ready background `.sm75pack` committer ONLY after every fallible step in
        // `load_from_checkpoint` has succeeded so no background thread can outlive an early `Err`.
        // Attach the owned `Qwen4PackCommitHandle` directly onto `Qwen4FullGpuRunner` so
        // `Drop for Qwen4FullGpuRunner` ALWAYS cancels and joins it before any `DeviceBuffer`
        // calls `cudaFree()`.
        let pack_commit_handle = if let Some(plan) = pending_post_ready_pack.take() {
            match plan.spawn_post_ready_commit() {
                Ok(handle) => Some(handle),
                Err(err) => {
                    tracing::warn!(rank, error = %err, "failed to schedule post-ready .sm75pack commit");
                    None
                }
            }
        } else {
            None
        };

        let stage_profiler = PrefillStageProfiler::with_cuda_events(rank == 0, Arc::clone(&runtime));
        let b9_fp = config.prefill_fast_path_flags();
        let beta9_hc_fp16_fused = b9_fp.hc_fp16_fused;
        let beta9_qsa_rev32k = b9_fp.qsa_rev32k;
        let beta9_split_index_qk = b9_fp.split_index_qk;
        let beta9_moe_gdn_strided = b9_fp.moe_gdn_strided;
        let beta9_async_ag_i32 = b9_fp.async_ag_i32;
        let beta9_sp4_l0_ple = b9_fp.sp4_l0_ple;

        Ok(Self {
            config,
            geom,
            checkpoint_kind,
            rank,
            device_id,
            tp,
            ep,
            dcp,
            dcp_rank,
            gdn_q_heads,
            gdn_v_heads,
            gdn_conv_ch,
            qsa_q_heads,
            qsa_kv_heads,
            moe_expert_start,
            moe_num_local_experts,
            moe_local_inter,
            vocab_size,
            vocab_offset,
            vocab_end,
            vocab_local,
            num_sms,
            humming_prefill_bm64_ok,
            has_moe_fp16_fallback,
            decode_w8a8,
            has_hc_fused_int8,
            switch_full_mesh,
            pack_commit_handle,
            runtime,
            aot,
            stream,
            copy_stream,
            stream_comm,
            hc_stream,
            hc_sync_ev,
            comm_start_ev,
            comm_half0_ev,
            comm_done_ev,
            ple_ready_ev,
            verify_done_ev,
            cublas: Arc::new(Mutex::new(cublas)),
            arena,
            nccl_comm: ctx.nccl_comm,
            p2p_buffers: ctx.p2p_buffers,
            prefill_p2p,
            c202_prefill_ar,
            host_pinned_ar,
            host_pinned_dcp,
            prefill_pingpong_mode,
            cublaslt_int8_scratch_cap_bytes,
            qsa_bq2_min_vis,
            moe_nvfp4_2cta_mode,
            prefill_hc_sp_mode,
            dcp_ws,
            dcp2_stage,
            tp_sync,
            ple_table: ctx.real_ple_table,
            embed_tokens,
            lm_head_tp,
            lm_head_qpn4,
            final_hc_mixer,
            ple_weights,
            layers,
            native_fp8_dense,
            dual_fp16_dense,
            fp8_half_ring,
            router_sg_row_stride,
            dual_fp16_gdn_qkvz_fused,
            fp8_lut,
            humming_locks,
            d_neg_one_i32,
            d_qsa_lin_bt_i32,
            qsa_lin_bt_cap,
            d_qsa_zero_i32,
            qsa_zero_req_cap,
            int8_act_scratch,
            gdn_qkvz_split_tbl,
            qsa_qkv_split_tbl,
            qsa_idx_qk_split_tbl,
            quant_summary,
            spec_drafter,
            max_seq_slots,
            max_spec_slots,
            gdn_conv_state_len,
            ple_state_buf_len,
            num_kv_blocks: num_kv_blocks as u64,
            kv_dtype,
            ple_conv_state,
            gdn_pools,
            qsa_pools,
            pool3_bank,
            vision_prefix,
            vision_residency_mode,
            vision_embed_cache,
            vision_encoder: Mutex::new(vision_encoder),
            ssd_store: None,
            ssd_coord: None,
            ssd_ticket_seq: AtomicU64::new(1),
            ssd_export_bounce: Mutex::new(None),
            mrope_cos_sin_cache: None,
            mrope_cache_max_pos: 0,
            split_verify_enabled,
            verify_l0_graphs: Mutex::new(HashMap::new()),
            verify_l1_graphs: Mutex::new(HashMap::new()),
            verify_split_warmed: HashSet::new(),
            verify_split_failed: HashSet::new(),
            graph_io,
            eager_pins,
            eager_dflash_aux,
            eager_dflash_aux_cap_tokens,
            eager_mtp_hidden,
            eager_mtp_hidden_cap_tokens,
            grammar_mask_hook: None,
            pack_cache_status,
            load_timing,
            profiler,
            stage_profiler,
            beta9_hc_fp16_fused,
            beta9_qsa_rev32k,
            beta9_split_index_qk,
            beta9_moe_gdn_strided,
            beta9_async_ag_i32,
            beta9_sp4_l0_ple,
            prefill_ar_dtype,
            prefill_ar_oneway_d2h,
            prefill_ar_force_fp16,
            qsa_indexer_dtype,
            moe_prefill_accum_mode,
            p2p_dma_mode,
            dump_layer_stats,
            slot_owner: vec![None; max_seq_slots],
            slot_uploaded_bt_len: vec![0; max_seq_slots],
            ssd_restored_slots: vec![false; max_seq_slots],
            seq_seen_tokens: (0..max_seq_slots)
                .map(|_| BoundedPenaltyTracker::new(MAX_GPU_PENALTY_LEN))
                .collect(),
            ple_gather_buf: Vec::new(),
            host_ple_f16: Vec::new(),
            weights_vram_bytes,
            kv_vram_bytes,
        })
    }


}
