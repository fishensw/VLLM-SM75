//! Real 40-layer `Qwen4-35B-A3B-NVFP4` Multi-GPU (`TP1/2/4/8` + `EP1/4` + `DCP1/2/4`)
//! inference & speculative decode engine built purely on Rust + cuBLAS + SM75 AOT CUDA kernels
//! (ZERO Python / PyTorch).
//!
//! Precision invariant:
//! - Wave R1-B.2 Turbo (`Contract C-R1B.2`): single-copy SM75 native INT8 `Group128` dense weights
//!   (81x HC, 30x GDN fused `qkvz`, 10x QSA fused `qkv`, 40x Shared Expert) with:
//!   - Decode (`M <= 8`): zero-activation-quantization `W8A16` GEMV default (`SM75_RT_INT8_DECODE_W8A8=1`
//!     opt-in A/B) + 2-kernel fused W8A16 HC (`hc_down_inj_gemv_w8a16` + `hc_up_gate_mix_gemv_w8a16`);
//!   - Prefill (`M > 8`): Humming `m8n8k16` 2x IMMA (`use_stream_k = 1` for skinny `N <= 512 && K >= 2048`)
//!     + fused `hc_combine_norm_to_int8_g128` & `hc_silu_div_to_int8_g128`;
//!   - `W8A16` default `lm_head_tp` (shared zero-copy with DFlash2), automatic per-tensor `SQNR >= 35 dB`
//!     FP16 fallback, `--dense-quant fp16 --lm-head-quant fp16` exact BF16->FP16 regression path,
//!     and 5 hard-locked never-quantize categories (router/shared_gate, QSA indexer, embed/norms,
//!     GDN/QSA FP32 states & PLE, NVFP4 routed experts).
//!
//! Waves 1-3 integrated features:
//! - Wave 1 Prefill: GDN Chunked WY Tensor-Core prefill (`gdn_chunk.cu`), 1-head MQA QSA indexer
//!   with TP-sharded cuBLAS scoring, compact local-only EP MoE with M-bucketed `block_m=64` Humming
//!   AOT, prefill-only HyperConnection Sequence Parallelism (HC-SP on layers 2..40 + final mixer),
//!   zero-alloc `resolve_shard_view` PLE with Rank-0 broadcast, vocab-parallel `embed_tokens`,
//!   and intermediate prefill chunk `lm_head` + sync skip.
//! - Wave 2 Decode: Full `FULL_DECODE_ONLY` bucketed CUDA Graphs (`DecodeGraphIO` + `PinnedBuffer`),
//!   single-CTA fused P2P AllReduce + HC Combine Norm, `sm75_fp16_gemv_nt` for `M <= 8`, contiguous
//!   fused dense projections (`T == 1`), adaptive QSA Split-K WMMA, GPU radix Top-K + repetition
//!   penalty sampling, and Direct UVA DCP2/4 (Q-head P2P AllGather + FP32 LSE All-to-All Reduce).
//! - Wave 3 Speculative Decoding: Widened GDN SSM/conv + PLE conv speculative state rings,
//!   zero-copy `gdn_spec_verify_fp16` / `gdn_causal_conv1d_spec_fp16` / `ple_dilated_conv_spec_fp16`,
//!   DFlash2 5-layer auxiliary hidden capture (`{20, 24, 28, 32, 36}`), MTP4 multi-stream hidden
//!   capture, generalized multi-row `lm_head_tp` + verification, and `Qwen4SpecDrafterGpu` wiring.

use crate::context::{
    splitmix64, DcpDirectWorkspace, ModelExecutionContext, P2pScratchBuffers, TpSyncState,
    P2P_PER_TOK_MAX_TOKENS,
};
use crate::spec_dflash2::{
    can_use_transposed_tc_int8_m2_8_for_mode, dispatch_w8a8_int8_weight, env_int8_decode_w8a8,
    quantize_and_upload_dense_weight, quantize_and_upload_lm_head_weight, CublasLtInt8PerChannel,
    DenseLinearWeight, FusedSplit2Table, FusedSplit3Table, Int8FlatWeight, Int8QuantSummary,
    Qwen4DFlash2GpuDrafter, SlicedWeightHost, CUBLASLT_INT8_PER_CH_SQNR_MIN_DB,
};
use crate::spec_gpu::{Qwen4SpecDrafterGpu, SpecRuntimeRefs};
use sm75_aot_sys::loader::SM75_QSA_TOPK_FAST_WS_PER_TOKEN;
use sm75_aot_sys::types::Sm75HummingInt8GemmArgs;
use sm75_aot_sys::{
    sm75_moe_nvfp4_prefill_2cta_workspace_bytes, sm75_moe_prefill_fused_int8_g128_workspace_bytes,
    sm75_moe_prefill_fused_workspace_bytes, Sm75AotLibrary, Sm75DType, Sm75GdnForwardArgs,
    Sm75GdnPackQkArgs, Sm75HummingGemmArgs, Sm75HummingGemmKind, Sm75HummingRepackArgs,
    Sm75HummingWeightDType, Sm75QsaKvFormat, Sm75QsaMergeSplitkArgs, Sm75QsaPagedArgs,
    Sm75TopkSoftmaxArgs, SM75_ERR_UNSUPPORTED, SM75_INT8_SCALE_RAW_LAYOUT_BIT,
    SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED, SM75_MOE_PREFILL_ACCUM_FP32_EXACT,
    SM75_MOE_PREFILL_DEFAULT_DOWN_BAND_NTILES, SM75_MOE_PREFILL_QUANT_NVFP4,
    SM75_P2P_UVA_CANARY_DEFAULT_PATTERN, SM75_QSA_BQ2_MAX_UNION_BLOCKS,
    SM75_SKINNY_MOE_MAX_M_V0220,
};
use sm75_core::{
    DecodedImage, DenseQuantMode, ForwardOutput, GrammarMaskHook, KvBlockDmaOp, KvCacheDType,
    KvDmaDirection, LmHeadQuantMode, ModelForward, ModelGeometry, PackCacheStatus, Pool3OpKind,
    Result, SamplingParams, SeqId, SequenceStep, Sm75Config, Sm75Error, SpecMode, StepPlan,
    TokenLogprobEntry, VisionBatch, DEFAULT_PLE_PAD_TOKEN_ID,
};
use sm75_cuda::p2p::{
    fast_event_sync_event, has_c202_aot_symbols, has_cuda_memcpy_peer_async, has_intra_pair_p2p,
    has_pcie_switch_full_mesh, init_c202_aot_symbols_from_path, probe_best_prefill_ar_route,
    select_prefill_fp16_ar_route_v2, should_enable_hier_pair_p2p, AsyncCoarseAr2MbTicket,
    AsyncCoarseAr2MbWorker, CoarseSp4CommTicket, Dcp2PeerCeStage, DirectP2pButterflyArState,
    DirectP2pButterflyTicket, HierPairP2pHostPinnedState, HierPairP2pTicket,
    HostPinnedAllReduceState, HostPinnedDcpState, P2pDmaMode, PrefillArRoute,
    PrefillCollectiveRoute, HOST_PINNED_AR_SLOTS, PREFILL_FP16_P2P_MIN_ELEMS,
};
use sm75_cuda::{
    CublasHandle, CudaBackend, CudaEvent, CudaRuntime, CudaStream, DeviceBuffer, NcclComm,
    PinnedBuffer, PinnedRing, StaticArena, ThreadLocalCudaGraph,
};
use sm75_kvcache::{
    sha256_hex, AdmitOutcome, AlignedBuf, BlobRef, CpuKvOffloadStore, DiskCheckpointManifest,
    HostStateSlab, KvBlockTransferOp, KvCacheManager, KvTransferDirection, ModelPayloadManifest,
    OwnedBlobRead, Pool3CheckpointOp, Qwen4PayloadManifest, StreamBatchTelemetry, Terminal,
    TicketId, V5DiskPrefixStore, V5WriteCoordinator,
};
use sm75_loader::cache::{check_disk_space_for_tp, scaled_pack_required_bytes};
use sm75_loader::model_pack::{
    compute_model_pack_key, pack_cache_disabled_from_env, pack_cache_miss_status, ModelPackBuilder,
    ModelPackHydrator, ModelPackSpec, Nvfp4PackedRecord,
};
use sm75_loader::{
    bf16_bits_to_f32, concat_int8_expert_banks_along_n, decode_scale_bytes_to_f32,
    dequant_fp8_block_to_f16_bits, f32_to_f16_bits_clamped,
    quantize_fp8_expert_bank_to_int8_g128_flat, resolve_fp8_scale_block_dims,
    should_never_quantize_tensor, transform_humming_nvfp4_weight_scale, CheckpointKind,
    Fp8ExpertSource, LayerPrecision, PackTensorInput, RealCheckpointInspector, SafeDType,
    INT8_GROUP_SIZE,
};
use sm75_vision::{
    build_mrope_cos_sin_cache, flatten_mrope_3d_positions, parse_vision_residency_mode_env,
    Qwen3VisionTransformer, QwenVisionHolder, VisionEmbedCache, VisionHostWeights,
    VisionLayerHostWeights, VisionMergerHostWeights, VisionResidencyMode, VisionWeightKeys,
    DEFAULT_IMAGE_PAD_TOKEN_ID, DEFAULT_QWEN4_MROPE_SECTION, DEFAULT_VISION_START_TOKEN_ID,
    DEFAULT_VIT_ARENA_BYTES,
};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// Default Qwen4 PLE EOS / padding token ID (`248_046` = `<|im_end|>`, matching
/// `Qwen4-35B-A3B-NVFP4/config.json` and `DEFAULT_PLE_PAD_TOKEN_ID`).
pub const QWEN4_EOS_TOKEN_ID: i64 = DEFAULT_PLE_PAD_TOKEN_ID as i64;
pub const QWEN4_NUM_LAYERS: usize = 40;
pub const QWEN4_HIDDEN_SIZE: usize = 2048;
pub const QWEN4_HC_COUNT: usize = 4;
pub const QWEN4_HC_HIDDEN: usize = QWEN4_HIDDEN_SIZE * QWEN4_HC_COUNT; // 8192
pub const QWEN4_HC_LOWRANK: usize = 256;
const QWEN4_HC_DECODE_SPLIT_K: usize = 4;
const QWEN4_HC_DECODE_PARTIAL_MAX_M: usize = 16;
pub const QWEN4_VOCAB_SIZE: usize = 248_320;
pub const QWEN4_QSA_PAGE_SIZE: usize = 16;
/// Blocks packed per V5 SSD super-blob in layer-major order (64x fewer blobs/syscalls at 1M ctx!).
pub const QWEN4_V5_BLOCKS_PER_BLOB: usize = 64;
pub const QWEN4_QSA_TOPK: usize = 2048;
/// Real Qwen4 QSA Indexer compression ratio (`indexer_compress_ratio = 4`, mean-pool 4 raw K).
pub const QWEN4_QSA_COMPRESS_RATIO: usize = 4;
/// Compressed-block top-K selected by QSA Indexer (`2048 / 4 = 512`).
pub const QWEN4_QSA_BLOCK_TOPK: usize = QWEN4_QSA_TOPK / QWEN4_QSA_COMPRESS_RATIO;
/// Expanded QSA selection width (`512 * 4 + 3 = 2051` tokens: top-512 blocks + up to 3 open-tail tokens).
pub const QWEN4_QSA_OUTPUT_WIDTH: usize = QWEN4_QSA_TOPK + (QWEN4_QSA_COMPRESS_RATIO - 1);
/// Row stride of packed QSA index buffer (`2051` token indices + `1` valid count at column `2051`).
pub const QWEN4_QSA_IDX_STRIDE: usize = QWEN4_QSA_OUTPUT_WIDTH + 1;
/// Per-request raw K ring capacity (`>= 3 + (K+1)` for rollback-free DFlash2-7 / MTP4 speculative verify).
pub const QWEN4_QSA_RING_CAP: usize = 16;
pub const QWEN4_QSA_ROTARY_DIM: i32 = 64;
pub const QWEN4_ROPE_THETA: f32 = 10_000_000.0;
pub const QWEN4_RMS_EPS: f32 = 1e-6;
pub const QWEN4_PLE_LAYER_IDX: usize = 1; // 1-based ple_layer_ids = [2]
pub const QWEN4_PLE_CONV_KERNEL: usize = 4;
pub const QWEN4_PLE_CONV_DILATION: usize = 3;
pub const QWEN4_PLE_STATE_LEN: usize = (QWEN4_PLE_CONV_KERNEL - 1) * QWEN4_PLE_CONV_DILATION; // 9

/// 0-indexed target transformer layers captured for DFlash2-7 auxiliary conditioning (`[T, 5, 2048]`).
const DFLASH2_TAP_LAYERS: [usize; 5] = [20, 24, 28, 32, 36];
/// Maximum total decode tokens captured in `FULL_DECODE_ONLY` CUDA Graphs (e.g. B=8 x (K+1)=8).
const MAX_DECODE_GRAPH_TOKENS: usize = 64;

/// Prefill fast-path token threshold (`total_tokens > MAX_DECODE_GRAPH_TOKENS`, i.e. `>= 65`).
/// Strictly disjoint from Direct UVA P2P (`can_use_p2p`: `T <= P2P_PER_TOK_MAX_TOKENS == 64`),
/// preventing `32 <= T <= 64` split-brain mixing of Direct UVA P2P `wait_for_epoch` with
/// Prefill-only collectives (`Dcp2Fp16Stage`, `HostPinnedAllReduceState`) and `cudaFuncSetAttribute`.
#[inline]
const fn is_prefill_fast_token_count(total_tokens: usize) -> bool {
    total_tokens > MAX_DECODE_GRAPH_TOKENS
}

#[inline]
fn expand_sorted_qsa_indices(has_sorted_blocks: bool, direct_flash_done: bool) -> bool {
    has_sorted_blocks && !direct_flash_done
}

/// Maximum concurrent sequences in a decode CUDA Graph batch.
const MAX_DECODE_GRAPH_SEQS: usize = 64;
/// Maximum tracked unique penalty tokens uploaded per row for GPU repetition penalty.
const MAX_GPU_PENALTY_LEN: usize = sm75_core::step::QWEN4_PENALTY_CAP;
/// Per-rank Top-K extracted on GPU for stochastic / rep-penalty TP sampling.
const GPU_STOCHASTIC_EXTRACT_K: usize = 64;
/// Prefill QSA Indexer outer compressed-K tile (`4096` compressed blocks = `16,384` logical tokens).
const INDEXER_PREFILL_KV_TILE: usize = 4096;
/// Prefill QSA Indexer inner query row tile for cuBLAS TC MQA GEMM.
const INDEXER_PREFILL_ROW_TILE: usize = 256;
/// Direct UVA DCP chunk size (`2048` tokens -> ~48 MiB/card on TP4+DCP2, 4x fewer prefill P2P barriers).
const QWEN4_DCP_DIRECT_MAX_TOKENS: usize = 2048;
/// Contract C-203: Bounded `<= 32 MiB` H2D staging cap for multi-image vision & DeepStack scatter
/// (`4096` visual tokens * `2048 * 2 B` = `16 MiB` <= `32 MiB`, never allocating O(N) `256+ MiB`).
const VISION_SCATTER_MAX_TOKENS_PER_CHUNK: usize = 4096;
/// Contract C-403: Temporary `cublasLt` INT8 Prefill GEMM output cap (`96 MiB`, safely clamped
/// to available arena headroom) so `MB = 6144` runs in 1 single pass instead of `4912 + 1232`.
const CUBLASLT_INT8_PREFILL_SCRATCH_CAP_BYTES: usize = 96 * 1024 * 1024;
/// Contract C-401: Matches `sm75_engine::worker::POOL3_CKPT_STATE_SLOT_BIAS` (`-2`),
/// decoding negative Pool 3 checkpoint sentinels (`0 -> -2`, `1 -> -3`, ...).
const QWEN4_POOL3_CKPT_STATE_SLOT_BIAS: i32 = -2;
/// Contract C-403: Default visible-token threshold for switching QSA sparse prefill from
/// `Bq=4` to `Bq=2` (`SM75_QSA_BQ2_MIN_VIS`, default `0` = opt-in disabled so 16K..131K stay on
/// faster `Bq=4` on 56-SM Turing; set a positive integer e.g. `12288` to opt in).
const DEFAULT_QSA_BQ2_MIN_VIS: i32 = 0;

/// Collect `(vis_row, global_pos)` scatter pairs across packed batch sequences (Contract C-203).
///
/// Advances `vis_cursor` strictly once per entry in `seq.vision_token_positions` so any filtered
/// out-of-range position cannot shift subsequent `patch_embeds_f16` or `deepstack_embeds` rows,
/// and enforces `(rel_p as usize) < seq.token_ids.len()` + checked `usize` arithmetic so a
/// malformed position in one sequence can never overwrite another sequence's embeddings.
pub(crate) fn qwen4_collect_vision_scatter_ops(
    plan: &StepPlan,
    h_cu_seqlens: &[i32],
    total_tokens: usize,
) -> Vec<(usize, i32)> {
    let mut ops = Vec::new();
    let mut vis_cursor = 0usize;
    for (s_idx, seq) in plan.sequences.iter().enumerate() {
        let base_i32 = h_cu_seqlens.get(s_idx).copied().unwrap_or(0);
        let seq_len = seq.token_ids.len();
        for &rel_p in &seq.vision_token_positions {
            let vis_row = vis_cursor;
            vis_cursor += 1;
            let rel_u = rel_p as usize;
            if base_i32 >= 0 && rel_u < seq_len {
                if let Some(g_u) = (base_i32 as usize).checked_add(rel_u) {
                    if g_u < total_tokens && g_u <= i32::MAX as usize {
                        ops.push((vis_row, g_u as i32));
                    }
                }
            }
        }
    }
    ops
}
/// Upper cap on auto-sized decode CUDA Graph context span (`512K` tokens -> zero 64K cliff).
const MAX_AUTO_DECODE_GRAPH_CTX: usize = 524_288;

/// E2M1 4-bit NVFP4 nibble lookup table (`[0..16]`).
const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Return `true` when `path` points to a real HuggingFace Safetensors directory (or `.safetensors` file).
pub fn is_real_safetensors_dir(path: &str) -> bool {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return false;
    }
    let p = Path::new(trimmed);
    if !p.exists() {
        return false;
    }
    if p.is_file() {
        return p.extension().and_then(|e| e.to_str()) == Some("safetensors");
    }
    p.join("model.safetensors.index.json").is_file() || p.join("model.safetensors").is_file()
}

/// Exact software IEEE-754 FP8 E4M3FN -> FP32 decode (maps NaN `0x7F`/`0xFF` to `0.0`).
#[inline]
pub fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let man = (b & 0x07) as i32;
    if exp == 0 {
        sign * (man as f32) * (1.0f32 / 512.0f32)
    } else if exp == 15 && man == 7 {
        0.0f32
    } else {
        let f32_sign = ((b as u32) & 0x80) << 24;
        let f32_exp = ((exp + 120) as u32) << 23;
        let f32_man = (man as u32) << 20;
        f32::from_bits(f32_sign | f32_exp | f32_man)
    }
}

/// Exact software IEEE-754 RNE FP32 -> FP8 E4M3FN encode matching `qsa_pipeline.cu` bit-for-bit.
#[inline]
pub fn f32_to_fp8_e4m3fn(x: f32) -> u8 {
    let bits = x.to_bits();
    let abits = bits & 0x7FFF_FFFF;
    if abits > 0x7F80_0000 {
        return 0x7F;
    }
    let sign = ((bits >> 24) & 0x80) as u8;
    let ax = f32::from_bits(abits);
    if ax >= 448.0 {
        return sign | 0x7E;
    }
    if ax < 0.015625 {
        let q = (ax * 512.0).round_ties_even() as u32;
        return sign | ((q & 0x7F) as u8);
    }
    let mut exp_f32 = ((abits >> 23) & 0xFF) as i32;
    let man_f32 = abits & 0x007F_FFFF;
    let mut man3 = man_f32 >> 20;
    let rem = man_f32 & 0x000F_FFFF;
    if rem > 0x0008_0000 || (rem == 0x0008_0000 && (man3 & 1) != 0) {
        man3 += 1;
        if man3 == 8 {
            man3 = 0;
            exp_f32 += 1;
        }
    }
    let exp_fp8 = exp_f32 - 120;
    if exp_fp8 >= 15 && man3 >= 7 {
        return sign | 0x7E;
    }
    sign | (((exp_fp8 as u32) << 3) as u8) | (man3 as u8)
}

/// Build the 256-entry FP16 LUT for `sm75_qsa_paged_wmma` (FP8 E4M3FN & NVFP4 144B scales),
/// matching `qsa_sm75_paged.cu` and `test_wave3_real_weight_parity.py::build_fp8_lut`.
pub fn build_fp8_e4m3_to_f16_lut() -> [u16; 256] {
    let mut lut = [0u16; 256];
    for b in 0..256usize {
        let byte = b as u8;
        let exp = (byte >> 3) & 0x0F;
        let man = byte & 0x07;
        let val = if exp == 15 && man == 7 {
            if (byte & 0x80) != 0 {
                -480.0f32
            } else {
                480.0f32
            }
        } else {
            fp8_e4m3fn_to_f32(byte)
        };
        lut[b] = f32_to_f16_bits_clamped(val);
    }
    lut
}


mod ple_table;
pub use ple_table::RealPleDiskTable;
use ple_table::*;


/// Rescale FP8 E4M3FN group-16 scales for fused `w13 = [gate_proj, up_proj]` so both halves
/// share ONE tensor-level FP32 `s2_fused = max(gate_s2, up_s2)` with zero FP8 overflow!
pub fn fuse_nvfp4_w13_scales(
    gate_scale: &[u8],
    gate_s2: f32,
    up_scale: &[u8],
    up_s2: f32,
) -> (Vec<u8>, f32) {
    let s2_fused = gate_s2.abs().max(up_s2.abs()).max(1e-30);
    let ratio_g = gate_s2 / s2_fused;
    let ratio_u = up_s2 / s2_fused;
    let mut fused = Vec::with_capacity(gate_scale.len() + up_scale.len());
    if (ratio_g - 1.0).abs() < 1e-7 {
        fused.extend_from_slice(gate_scale);
    } else {
        for &b in gate_scale {
            fused.push(f32_to_fp8_e4m3fn(fp8_e4m3fn_to_f32(b) * ratio_g));
        }
    }
    if (ratio_u - 1.0).abs() < 1e-7 {
        fused.extend_from_slice(up_scale);
    } else {
        for &b in up_scale {
            fused.push(f32_to_fp8_e4m3fn(fp8_e4m3fn_to_f32(b) * ratio_u));
        }
    }
    (fused, s2_fused)
}

/* ========================================================================= */
/* 3. Per-Layer GPU Weight, KV Cache & Persistent Decode Graph IO Structures */
/* ========================================================================= */

enum HcWeightRepr {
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

struct HcBlockWeights {
    hc_norm: DeviceBuffer, // FP16 [8192]
    weights: HcWeightRepr,
    has_inject: bool,
}

struct PleLayerWeights {
    /// Contiguous fused `[key_proj (8192, 2048); value_proj (2048, 2048)]` -> 1 GEMV on `T == 1`!
    /// Kept FP16 unconditionally per `should_never_quantize_tensor` (`.ple.` Category 4 hard lock).
    key_val_proj: DeviceBuffer,
    norm_key: DeviceBuffer,   // FP16 [8192]
    norm_query: DeviceBuffer, // FP16 [8192]
    norm_conv: DeviceBuffer,  // FP16 [8192]
    conv1d: DeviceBuffer,     // FP16 [8192, 4]
}

enum GdnInProjWeights {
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

struct GdnLayerWeights {
    in_proj: GdnInProjWeights,
    conv1d: DeviceBuffer,        // FP16 [conv_ch, 4]
    a_log: DeviceBuffer,         // FP32 [v_h]
    dt_bias: DeviceBuffer,       // FP32 [v_h]
    norm_w: DeviceBuffer,        // FP16 [128]
    out_proj: DenseLinearWeight, // FP16 or INT8 Group128 [2048, v_h * 128]
}

struct QsaIndexerWeights {
    /// Note: `index_qk_proj` (`[(idx_heads + 1) * idx_dim, 2048]`) is permanently FP16 (Category 2
    /// hard lock): fused onto `qkv_proj` in `--dense-quant fp16`, or stored in `index_qk_proj_fp16`
    /// in `QsaQkvWeights::Split`.
    q_layernorm: Option<DeviceBuffer>,
    k_layernorm: Option<DeviceBuffer>,
    idx_heads: usize,
    idx_dim: usize,
}

enum QsaQkvWeights {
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

struct QsaLayerWeights {
    qkv: QsaQkvWeights,
    q_norm: DeviceBuffer,      // FP16 [256]
    k_norm: DeviceBuffer,      // FP16 [256]
    o_proj: DenseLinearWeight, // FP16 or INT8 Group128 [2048, q_h * 256]
    indexer: Option<QsaIndexerWeights>,
    /// Optional checkpoint static FP8 KV cache scales (default `1.0` when absent).
    k_scale: f32,
    v_scale: f32,
}

enum AttentionBlockWeights {
    Gdn { gdn_idx: usize, w: GdnLayerWeights },
    Qsa { qsa_idx: usize, w: QsaLayerWeights },
}

/// Routed MoE expert weight representation supporting both `Qwen4-35B-A3B-NVFP4`
/// (Wave R1-B.2 Turbo exact Humming NVFP4) and `Qwen4-35B-A3B-FP8` (Humming `m8n8k16`
/// MoE Indexed `W8A8` `gemm_kind=1` with automatic per-expert SQNR FP16 fallback).
enum MoeRoutedExperts {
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
    fn has_fp16_fallback(&self) -> bool {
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

struct MoeLayerWeights {
    /// Contiguous fused `[router_gate (256, 2048); shared_gate (1, 2048)]`
    /// -> permanently FP16 (Category 1 hard lock) & 1 GEMV on `T == 1` (`-40 launches/step`)!
    router_and_shared_gate: DeviceBuffer,
    routed: MoeRoutedExperts,
    shared_w13: DenseLinearWeight, // FP16 or INT8 Group128 [2 * shared_inter_local, 2048]
    shared_w2: DenseLinearWeight,  // FP16 or INT8 Group128 [2048, shared_inter_local] (FP16 on TP8 K=64)
    shared_inter_local: usize,
}

struct LayerWeights {
    attn_hc: HcBlockWeights,
    attn: AttentionBlockWeights,
    mlp_hc: HcBlockWeights,
    moe: MoeLayerWeights,
}

struct GdnRecurrentPool {
    /// FP16 `[max_seq_slots, gdn_conv_state_len, conv_ch]` where `gdn_conv_state_len = 3 + max_spec_slots - 1`.
    conv_state: DeviceBuffer,
    /// FP32 `[max_seq_slots, max_spec_slots, v_h, 128, 128]`.
    ssm_state: DeviceBuffer,
}

/// Default bounded Pool3 GPU checkpoint slot cap on Qwen4 (`16` slots ~= `248 MiB` on TP4,
/// pre-deducted from `kv_budget_bytes` while retaining `>= 3.5M` NVFP4 KV tokens).
pub const DEFAULT_QWEN4_POOL3_MAX_SLOTS: usize = 16;

/// Resolve Pool3 max GPU checkpoint slots honoring `SM75_POOL3_MAX_SLOTS` and
/// `SM75_DISABLE_PREFIX_CACHE=1`.
pub(crate) fn resolve_pool3_max_slots(default_slots: usize) -> usize {
    if let Ok(val) = std::env::var("SM75_POOL3_MAX_SLOTS") {
        if let Ok(parsed) = val.trim().parse::<usize>() {
            return parsed.min(256);
        }
    }
    if std::env::var("SM75_DISABLE_PREFIX_CACHE")
        .ok()
        .as_deref()
        == Some("1")
    {
        return 0;
    }
    default_slots
}

/// Compute this TP rank's disjoint byte offset inside a shared pinned host KV DMA buffer
/// (`[rank * payload_per_rank .. (rank + 1) * payload_per_rank]`), preventing multi-GPU overwrite.
#[inline]
pub(crate) fn compute_rank_kv_dma_offset(
    rank: usize,
    world_size: usize,
    payload_per_rank: usize,
    op_byte_len: usize,
) -> Result<usize> {
    let rank_base = if world_size <= 1 {
        0usize
    } else {
        rank.checked_mul(payload_per_rank)
            .ok_or_else(|| Sm75Error::InvalidConfig("KV DMA rank_base overflow".to_string()))?
    };
    let rank_end = rank_base
        .checked_add(payload_per_rank)
        .ok_or_else(|| Sm75Error::InvalidConfig("KV DMA rank_end overflow".to_string()))?;
    if op_byte_len < rank_end {
        return Err(Sm75Error::InvalidConfig(format!(
            "KvBlockDmaOp byte_len={op_byte_len} < required rank slice end {rank_end} (rank={rank}, world_size={world_size}, payload_per_rank={payload_per_rank})"
        )));
    }
    Ok(rank_base)
}

/// Optional INT4-QPN4 (symmetric group-128) shadow weight for Stage-1 coarse scoring in
/// `sm75_lm_head_int4_qpn4_certify_fp16` (`None` unless `config.lm_head_certify_qpn4 == true`).
struct LmHeadQpn4Shadow {
    qweight_qpn4: DeviceBuffer,      // U8 [vocab_local, K/2]
    w_scale_qpn4_fp16: DeviceBuffer, // FP16 [vocab_local, K/128]
    n: usize,
    k: usize,
}

/// Default bounded Host-RAM spill cap per GPU rank for evicted Pool3 GDN + PLE checkpoints
/// (`64` lazy-pinned slots on TP4 ~= `3.75 GiB` aggregate across 4 GPUs via `HostStateSlab`,
/// `0 B` pinned at startup; scales down inversely for TP8 to stay `<= 3.75 GiB` host-wide).
pub const DEFAULT_QWEN4_POOL3_MAX_HOST_SPILL_SLOTS: usize = 64;

fn resolve_qwen4_pool3_max_host_spill_slots(tp: usize) -> usize {
    match std::env::var("SM75_POOL3_MAX_HOST_SPILL_SLOTS") {
        Ok(v) => v
            .trim()
            .parse::<usize>()
            .unwrap_or(DEFAULT_QWEN4_POOL3_MAX_HOST_SPILL_SLOTS),
        Err(_) => (DEFAULT_QWEN4_POOL3_MAX_HOST_SPILL_SLOTS / (tp / 4).max(1)).max(16),
    }
}

/// Lazy-pinned `HostStateSlab` metadata handle for one evicted Qwen4 GPU Pool3 checkpoint slot.
/// Zero heap `Vec<u8>` allocations; async DMA completion is tracked per slot via `CudaEvent`.
struct HostPool3Snapshot {
    lease: Arc<()>,
    token_offset: i32,
    slab_slot: usize,
    dma_done_ev: Option<CudaEvent>,
}

/// Engine-scoped, per-TP-rank pinned checkpoint storage.
#[derive(Default)]
pub struct Pool3HostCache {
    /// Lazily initialized pinned Host L2 slab (`None` / `0 B` pinned until first spill!).
    host_slab: Option<HostStateSlab>,
    /// Bounded Host-RAM spill index mapping `block_hash` -> `HostStateSlab` slot + DMA event.
    host_spill: HashMap<u64, HostPool3Snapshot>,
    host_spill_lru: VecDeque<u64>,
}

impl Drop for Pool3HostCache {
    fn drop(&mut self) {
        for entry in self.host_spill.values() {
            if let Some(ev) = &entry.dma_done_ev {
                let _ = ev.synchronize();
            }
        }
    }
}

impl Pool3HostCache {
    pub fn pin(&self, hash: u64, offset: u32) -> Option<Arc<()>> {
        let entry = self.host_spill.get(&hash)?;
        (entry.token_offset == i32::try_from(offset).ok()?).then(|| entry.lease.clone())
    }

    fn touch_host_lru(&mut self, key: u64) {
        if let Some(pos) = self.host_spill_lru.iter().position(|&k| k == key) {
            self.host_spill_lru.remove(pos);
        }
        self.host_spill_lru.push_back(key);
    }

    fn ensure_host_slab(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        slot_bytes: usize,
        cap: usize,
    ) -> Result<Option<()>> {
        if cap == 0 {
            return Ok(None);
        }

        if slot_bytes == 0 {
            return Ok(None);
        }
        if self
            .host_slab
            .as_ref()
            .is_some_and(|s| s.slot_bytes() != slot_bytes)
        {
            return Err(Sm75Error::InvalidConfig("Pool3 slot size mismatch".into()));
        }
        if self.host_slab.is_none() {
            let slab = HostStateSlab::new(runtime, slot_bytes, cap)?;
            self.host_slab = Some(slab);
        }
        Ok(Some(()))
    }

    fn acquire_slab_slot_for_key(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        key: u64,
        slot_bytes: usize,
        cap: usize,
    ) -> Result<Option<usize>> {
        if self.ensure_host_slab(runtime, slot_bytes, cap)?.is_none() {
            return Ok(None);
        }
        if self
            .host_spill
            .get(&key)
            .is_some_and(|e| Arc::strong_count(&e.lease) > 1)
        {
            return Ok(None);
        }
        if let Some(existing) = self.host_spill.remove(&key) {
            if let Some(ev) = existing.dma_done_ev {
                ev.synchronize()?;
            }
            return Ok(Some(existing.slab_slot));
        }
        while self.host_spill.len() >= cap {
            let Some(index) = self.host_spill_lru.iter().position(|k| {
                self.host_spill
                    .get(k)
                    .is_none_or(|e| Arc::strong_count(&e.lease) == 1)
            }) else {
                return Ok(None);
            };
            if let Some(old_key) = self.host_spill_lru.remove(index) {
                if let Some(old_entry) = self.host_spill.remove(&old_key) {
                    if let Some(ev) = old_entry.dma_done_ev {
                        ev.synchronize()?;
                    }
                    if let Some(ref mut slab) = self.host_slab {
                        slab.free_slot(old_entry.slab_slot);
                    }
                }
            } else {
                break;
            }
        }
        if let Some(ref mut slab) = self.host_slab {
            return slab.alloc_slot();
        }
        Ok(None)
    }
}

/// Bounded single-allocation GPU Pool3 checkpoint bank + lazy-pinned `HostStateSlab` L2 spill cache
/// (`0 B` pinned at startup, 512–1024 lazy pinned slots, async Event DMA with ZERO per-slot
/// `stream.synchronize()`).
///
/// Exact worst-case VRAM (`bytes_for_slots(max_slots)`) is pre-deducted from `kv_budget_bytes`
/// BEFORE KV pool allocation, and `ensure_slot` allocates the fixed `max_slots` bank ONCE with
/// strict `ckpt_slot < max_slots` enforcement (ZERO runtime reallocation / double-buffering OOM).
struct Pool3GpuCheckpointBank {
    num_gdn_layers: usize,
    gdn_v_heads: usize,
    gdn_conv_ch: usize,
    has_ple: bool,
    max_slots: usize,
    capacity_slots: usize,
    /// Per GDN layer: FP32 `[capacity_slots, gdn_v_heads, 128, 128]`.
    gdn_ssm: Vec<DeviceBuffer>,
    /// Per GDN layer: FP16 `[capacity_slots, 3, gdn_conv_ch]`.
    gdn_conv: Vec<DeviceBuffer>,
    /// Optional PLE Conv: FP16 `[capacity_slots, QWEN4_PLE_STATE_LEN, QWEN4_HC_HIDDEN]`.
    ple_conv: Option<DeviceBuffer>,
    /// Committed `token_offset` for each GPU `ckpt_slot` (`None` = empty / evicted).
    committed_offset: Vec<Option<i32>>,
    /// Block hash (or synthetic slot key) resident in each GPU `ckpt_slot`.
    gpu_slot_hashes: Vec<Option<u64>>,
    local_host: Arc<Mutex<Pool3HostCache>>,
    shared_host: Option<Arc<Mutex<Pool3HostCache>>>,
    max_host_spill_slots: usize,
}

impl Pool3GpuCheckpointBank {
    fn new(
        num_gdn_layers: usize,
        gdn_v_heads: usize,
        gdn_conv_ch: usize,
        has_ple: bool,
        max_slots: usize,
        tp: usize,
    ) -> Self {
        Self::with_host_spill_cap(
            num_gdn_layers,
            gdn_v_heads,
            gdn_conv_ch,
            has_ple,
            max_slots,
            resolve_qwen4_pool3_max_host_spill_slots(tp),
        )
    }

    fn with_host_spill_cap(
        num_gdn_layers: usize,
        gdn_v_heads: usize,
        gdn_conv_ch: usize,
        has_ple: bool,
        max_slots: usize,
        max_host_spill_slots: usize,
    ) -> Self {
        Self {
            num_gdn_layers,
            gdn_v_heads,
            gdn_conv_ch,
            has_ple,
            max_slots,
            capacity_slots: 0,
            gdn_ssm: Vec::new(),
            gdn_conv: Vec::new(),
            ple_conv: None,
            committed_offset: Vec::new(),
            gpu_slot_hashes: vec![None; max_slots],
            local_host: Arc::default(),
            shared_host: None,
            max_host_spill_slots,
        }
    }

    #[inline]
    fn fallback_slot_key(ckpt_slot: usize) -> u64 {
        0x8000_0000_0000_0000u64 | (ckpt_slot as u64)
    }

    #[inline]
    fn bytes_for_slots(
        num_gdn_layers: usize,
        gdn_v_heads: usize,
        gdn_conv_ch: usize,
        has_ple: bool,
        slots: usize,
    ) -> usize {
        if slots == 0 {
            return 0;
        }
        let ssm = num_gdn_layers * gdn_v_heads * 128 * 128 * std::mem::size_of::<f32>();
        let conv = num_gdn_layers * 3 * gdn_conv_ch * std::mem::size_of::<u16>();
        let ple = if has_ple {
            QWEN4_PLE_STATE_LEN * QWEN4_HC_HIDDEN * std::mem::size_of::<u16>()
        } else {
            0
        };
        slots.saturating_mul(ssm + conv + ple)
    }

    #[inline]
    fn gdn_ssm_slot_bytes(&self) -> usize {
        self.gdn_v_heads * 128 * 128 * std::mem::size_of::<f32>()
    }

    #[inline]
    fn gdn_conv_slot_bytes(&self) -> usize {
        3 * self.gdn_conv_ch * std::mem::size_of::<u16>()
    }

    #[inline]
    fn ple_conv_slot_bytes(&self) -> usize {
        QWEN4_PLE_STATE_LEN * QWEN4_HC_HIDDEN * std::mem::size_of::<u16>()
    }

    #[inline]
    fn host_slab_slot_bytes(&self) -> usize {
        let gdn_b = self
            .num_gdn_layers
            .saturating_mul(self.gdn_ssm_slot_bytes() + self.gdn_conv_slot_bytes());
        let ple_b = if self.has_ple {
            self.ple_conv_slot_bytes()
        } else {
            0
        };
        gdn_b.saturating_add(ple_b)
    }

    #[inline]
    fn has_committed(&self, ckpt_slot: usize, expected_offset: i32) -> bool {
        self.committed_offset
            .get(ckpt_slot)
            .copied()
            .flatten()
            .is_some_and(|off| expected_offset < 0 || off == expected_offset)
    }

    #[inline]
    fn gpu_slot_matches_hash(&self, ckpt_slot: usize, block_hash: u64) -> bool {
        self.has_committed(ckpt_slot, -1)
            && self.gpu_slot_hashes.get(ckpt_slot).copied().flatten() == Some(block_hash)
    }

    fn host_cache(&self, hash: Option<u64>) -> Arc<Mutex<Pool3HostCache>> {
        if hash.is_some_and(|h| h != 0) {
            if let Some(shared) = &self.shared_host {
                return shared.clone();
            }
        }
        self.local_host.clone()
    }

    fn ensure_slot(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        ckpt_slot: usize,
    ) -> Result<()> {
        if self.max_slots == 0 || ckpt_slot >= self.max_slots {
            return Err(Sm75Error::InvalidConfig(format!(
                "Pool3GpuCheckpointBank ckpt_slot={ckpt_slot} exceeds max_pool3_slots={} (override via SM75_POOL3_MAX_SLOTS)",
                self.max_slots
            )));
        }
        if ckpt_slot < self.capacity_slots {
            return Ok(());
        }
        // Single-shot fixed allocation for all `max_slots` (budget pre-deducted before KV pool,
        // NEVER holds old + new buffers simultaneously!).
        let cap = self.max_slots;
        let ssm_slot_bytes = self.gdn_ssm_slot_bytes();
        let conv_slot_bytes = self.gdn_conv_slot_bytes();

        let mut new_ssm = Vec::with_capacity(self.num_gdn_layers);
        let mut new_conv = Vec::with_capacity(self.num_gdn_layers);
        for _ in 0..self.num_gdn_layers {
            let mut s_buf = runtime.alloc_device(cap * ssm_slot_bytes)?;
            let mut c_buf = runtime.alloc_device(cap * conv_slot_bytes)?;
            s_buf.zero_async(stream)?;
            c_buf.zero_async(stream)?;
            new_ssm.push(s_buf);
            new_conv.push(c_buf);
        }

        let new_ple = if self.has_ple {
            let ple_slot_bytes = self.ple_conv_slot_bytes();
            let mut p_buf = runtime.alloc_device(cap * ple_slot_bytes)?;
            p_buf.zero_async(stream)?;
            Some(p_buf)
        } else {
            None
        };

        self.gdn_ssm = new_ssm;
        self.gdn_conv = new_conv;
        self.ple_conv = new_ple;
        self.committed_offset = vec![None; cap];
        if self.gpu_slot_hashes.len() < cap {
            self.gpu_slot_hashes.resize(cap, None);
        }
        self.capacity_slots = cap;
        Ok(())
    }

    /// Pre-register the `block_hash` that `forward_step` is about to capture into `ckpt_slot`
    /// without marking the slot committed yet (prevents spilling uninitialized data if cancelled).
    fn register_slot_hash(&mut self, ckpt_slot: usize, block_hash: u64) {
        if block_hash != 0 && ckpt_slot < self.gpu_slot_hashes.len() {
            // A reservation must not expose a recycled slot under its new hash.
            if let Some(offset) = self.committed_offset.get_mut(ckpt_slot) {
                *offset = None;
            }
            self.gpu_slot_hashes[ckpt_slot] = Some(block_hash);
        }
    }

    fn mark_committed_with_hash(
        &mut self,
        ckpt_slot: usize,
        token_offset: i32,
        block_hash: Option<u64>,
    ) {
        if ckpt_slot < self.committed_offset.len() {
            self.committed_offset[ckpt_slot] = Some(token_offset);
        }
        if ckpt_slot < self.gpu_slot_hashes.len() {
            if let Some(h) = block_hash.filter(|&h| h != 0) {
                self.gpu_slot_hashes[ckpt_slot] = Some(h);
            } else if self.gpu_slot_hashes[ckpt_slot].is_none() {
                self.gpu_slot_hashes[ckpt_slot] = Some(Self::fallback_slot_key(ckpt_slot));
            }
        }
    }

    fn mark_committed(&mut self, ckpt_slot: usize, token_offset: i32) {
        self.mark_committed_with_hash(ckpt_slot, token_offset, None);
    }

    fn evict(&mut self, ckpt_slot: usize) {
        if ckpt_slot < self.committed_offset.len() {
            self.committed_offset[ckpt_slot] = None;
        }
        if ckpt_slot < self.gpu_slot_hashes.len() {
            self.gpu_slot_hashes[ckpt_slot] = None;
        }
    }

    /// Spill an occupied GPU `ckpt_slot` (GDN SSM/Conv + optional PLE Conv) into a lazy-pinned
    /// `HostStateSlab` slot via async pinned D2H DMA + `CudaEvent` (ZERO per-slot `stream.synchronize()`!).
    /// Returns `Ok(true)` if the slot was occupied (never spills uninitialized garbage).
    fn spill_slot_to_host(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: Option<u64>,
        ckpt_slot: usize,
    ) -> Result<bool> {
        let Some(token_offset) = self.committed_offset.get(ckpt_slot).copied().flatten() else {
            self.evict(ckpt_slot);
            return Ok(false);
        };
        if ckpt_slot >= self.capacity_slots {
            self.evict(ckpt_slot);
            return Ok(false);
        }
        let spill_key = block_hash
            .filter(|&h| h != 0)
            .or_else(|| self.gpu_slot_hashes.get(ckpt_slot).copied().flatten())
            .unwrap_or_else(|| Self::fallback_slot_key(ckpt_slot));

        if self.max_host_spill_slots > 0 && (self.num_gdn_layers > 0 || self.ple_conv.is_some()) {
            let cache = self.host_cache(block_hash);
            let mut host = cache
                .lock()
                .map_err(|_| Sm75Error::Internal("Pool3 lock poisoned".into()))?;
            if block_hash.is_some_and(|h| h != 0)
                && host
                    .host_spill
                    .get(&spill_key)
                    .is_some_and(|e| e.token_offset == token_offset)
            {
                host.touch_host_lru(spill_key);
                self.evict(ckpt_slot);
                return Ok(true);
            }
            if let Some(slab_slot) = host.acquire_slab_slot_for_key(
                runtime,
                spill_key,
                self.host_slab_slot_bytes(),
                self.max_host_spill_slots,
            )? {
                let base_addr = host
                    .host_slab
                    .as_ref()
                    .and_then(|s| s.slot_host_ptr_addr(slab_slot))
                    .ok_or_else(|| {
                        Sm75Error::Internal(format!(
                            "HostStateSlab missing pinned pointer for slot {slab_slot}"
                        ))
                    })?;
                let ssm_b = self.gdn_ssm_slot_bytes();
                let conv_b = self.gdn_conv_slot_bytes();
                let mut off = 0usize;
                let dma_res: Result<()> = (|| unsafe {
                    for l in 0..self.num_gdn_layers {
                        let s_src = (self.gdn_ssm[l].as_ptr() as *const u8).add(ckpt_slot * ssm_b)
                            as *const c_void;
                        let h_ssm =
                            std::slice::from_raw_parts_mut((base_addr + off) as *mut u8, ssm_b);
                        runtime.memcpy_d2h_async(h_ssm, s_src, stream)?;
                        off += ssm_b;

                        let c_src = (self.gdn_conv[l].as_ptr() as *const u8)
                            .add(ckpt_slot * conv_b)
                            as *const c_void;
                        let h_conv =
                            std::slice::from_raw_parts_mut((base_addr + off) as *mut u8, conv_b);
                        runtime.memcpy_d2h_async(h_conv, c_src, stream)?;
                        off += conv_b;
                    }
                    if let Some(ref ple_buf) = self.ple_conv {
                        let ple_b = self.ple_conv_slot_bytes();
                        let p_src =
                            (ple_buf.as_ptr() as *const u8).add(ckpt_slot * ple_b) as *const c_void;
                        let h_ple =
                            std::slice::from_raw_parts_mut((base_addr + off) as *mut u8, ple_b);
                        runtime.memcpy_d2h_async(h_ple, p_src, stream)?;
                    }
                    Ok(())
                })();
                if let Err(err) = dma_res {
                    stream.synchronize()?;
                    if let Some(ref mut slab) = host.host_slab {
                        slab.free_slot(slab_slot);
                    }
                    return Err(err);
                }
                let ev = runtime.create_event()?;
                ev.record(stream)?;
                host.host_spill.insert(
                    spill_key,
                    HostPool3Snapshot {
                        lease: Arc::new(()),
                        token_offset,
                        slab_slot,
                        dma_done_ev: Some(ev),
                    },
                );
                host.touch_host_lru(spill_key);
            }
        }
        self.evict(ckpt_slot);
        Ok(true)
    }

    /// Restore a lazy-pinned `HostStateSlab` checkpoint (`block_hash` or slot fallback key) into
    /// GPU `ckpt_slot` via async pinned H2D DMA + `CudaEvent` ordering (ZERO per-slot `stream.synchronize()`!).
    fn restore_host_to_gpu_slot(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: Option<u64>,
        ckpt_slot: usize,
    ) -> Result<bool> {
        let key = block_hash
            .filter(|&h| h != 0)
            .unwrap_or_else(|| Self::fallback_slot_key(ckpt_slot));
        let cache = self.host_cache(block_hash);
        let mut host = cache
            .lock()
            .map_err(|_| Sm75Error::Internal("Pool3 lock poisoned".into()))?;
        if host
            .host_slab
            .as_ref()
            .is_some_and(|s| s.slot_bytes() != self.host_slab_slot_bytes())
        {
            return Err(Sm75Error::InvalidConfig(
                "Pool3 restore layout mismatch".into(),
            ));
        }
        let Some((token_offset, slab_slot)) = host
            .host_spill
            .get(&key)
            .map(|s| (s.token_offset, s.slab_slot))
        else {
            return Ok(false);
        };
        self.ensure_slot(runtime, stream, ckpt_slot)?;
        if let Some(entry) = host.host_spill.get(&key) {
            if let Some(ref ev) = entry.dma_done_ev {
                stream.wait_event(ev)?;
            }
        }
        let base_addr = host
            .host_slab
            .as_ref()
            .and_then(|s| s.slot_host_ptr_addr(slab_slot))
            .ok_or_else(|| {
                Sm75Error::Internal(format!(
                    "HostStateSlab missing pinned pointer for restore slot {slab_slot}"
                ))
            })?;
        let ssm_b = self.gdn_ssm_slot_bytes();
        let conv_b = self.gdn_conv_slot_bytes();
        let mut off = 0usize;
        unsafe {
            for l in 0..self.num_gdn_layers {
                let s_dst = (self.gdn_ssm[l].raw_mut_ptr() as *mut u8).add(ckpt_slot * ssm_b)
                    as *mut c_void;
                let h_ssm = std::slice::from_raw_parts((base_addr + off) as *const u8, ssm_b);
                runtime.memcpy_h2d_async(s_dst, h_ssm, stream)?;
                off += ssm_b;

                let c_dst = (self.gdn_conv[l].raw_mut_ptr() as *mut u8).add(ckpt_slot * conv_b)
                    as *mut c_void;
                let h_conv = std::slice::from_raw_parts((base_addr + off) as *const u8, conv_b);
                runtime.memcpy_h2d_async(c_dst, h_conv, stream)?;
                off += conv_b;
            }
            if let Some(ref ple_dst_buf) = self.ple_conv {
                let ple_b = self.ple_conv_slot_bytes();
                let p_dst = (ple_dst_buf.raw_mut_ptr() as *mut u8).add(ckpt_slot * ple_b)
                    as *mut c_void;
                let h_ple = std::slice::from_raw_parts((base_addr + off) as *const u8, ple_b);
                runtime.memcpy_h2d_async(p_dst, h_ple, stream)?;
            }
        }
        let ev = runtime.create_event()?;
        ev.record(stream)?;
        if let Some(entry) = host.host_spill.get_mut(&key) {
            entry.dma_done_ev = Some(ev);
        }
        self.mark_committed_with_hash(ckpt_slot, token_offset, Some(key));
        host.touch_host_lru(key);
        Ok(true)
    }
}

struct QsaPagedKvPool {
    k_cache: DeviceBuffer,                    // [num_blocks, 16, kv_h, row_bytes]
    v_cache: DeviceBuffer,                    // [num_blocks, 16, kv_h, row_bytes]
    /// Lossless FP16 compressed-4 K cache: `[num_blocks, comp_page_size, idx_d]` where
    /// `comp_page_size = (16 * dcp) / 4` (`4` for DCP1, `8` for DCP2, `16` for DCP4), sharing `d_block_table`!
    compressed_k_cache: Option<DeviceBuffer>,
    /// Persistent per-slot open-group raw K ring: FP16 `[max_seq_slots, QWEN4_QSA_RING_CAP, idx_d]`.
    raw_k_ring: Option<DeviceBuffer>,
    /// Contract C-402: Pre-uploaded static FP8 V-scale vector (`FP32 [kv_h]`, `None` when `v_scale == 1.0`)
    /// eliminating per-layer synchronous pageable H2D copies in Direct BQ=4 / BQ=2 QSA Prefill.
    d_v_scales_fp8: Option<DeviceBuffer>,
    idx_dim: usize,
}

/// Contract C-401: Lazily-initialized persistent 2-slot pinned bounce ring for V5 SSD checkpoint
/// exports (allocated once on first export, reused across all exports with ZERO per-request
/// `cudaHostAlloc` / `cudaFreeHost` and ZERO idle host RAM when SSD V5 is disabled).
struct SsdExportBounceRing {
    bufs: [PinnedBuffer; 2],
    events: [CudaEvent; 2],
    cap_bytes: usize,
}

mod layout;
use layout::*;

/// Persistent fixed-address GPU & host-pinned IO workspace backing `FULL_DECODE_ONLY` and
/// Split-Verify L0/L1 CUDA Graphs (allocated ONCE outside `StaticArena` so every graph capture/replay
/// sees constant pointers and uploads all decode metadata in 1 single `h_ver_meta_slab` H2D!).
struct DecodeGraphIO {
    max_seq_slots: usize,
    max_blocks_per_seq: usize,
    meta_layout: VerMetaSlabOffsets,
    // Single contiguous metadata slab (replaces 13 scattered metadata DeviceBuffers & H2Ds!)
    d_ver_meta_slab: DeviceBuffer,
    h_ver_meta_slab: PinnedBuffer,
    // Separate delta-only block table + PLE + rep penalty token list
    d_block_table: DeviceBuffer,         // I32 [max_seq_slots * max_blocks_per_seq]
    d_ple_emb: DeviceBuffer,             // FP16 [MAX_DECODE_GRAPH_TOKENS * 2048]
    d_penalty_token_ids: DeviceBuffer,   // I32 [MAX_DECODE_GRAPH_TOKENS * MAX_GPU_PENALTY_LEN]
    // Fixed-address GPU outputs + speculative auxiliary hidden states
    d_out_ids: DeviceBuffer,          // I32 [MAX_DECODE_GRAPH_TOKENS]
    d_out_vals: DeviceBuffer,         // F32 [MAX_DECODE_GRAPH_TOKENS]
    d_out_topk_ids: DeviceBuffer,     // I32 [MAX_DECODE_GRAPH_TOKENS * GPU_STOCHASTIC_EXTRACT_K]
    d_out_topk_vals: DeviceBuffer,    // F32 [MAX_DECODE_GRAPH_TOKENS * GPU_STOCHASTIC_EXTRACT_K]
    d_dflash_aux: DeviceBuffer,       // FP16 [MAX_DECODE_GRAPH_TOKENS * 5 * 2048] (or 16B)
    d_mtp_multi_hidden: DeviceBuffer, // FP16 [MAX_DECODE_GRAPH_TOKENS * 8192] (or 16B)
    // Fixed-address Split-Verify L0 -> L1..39 handoff buffers (100% CUDA Graph safe!)
    d_split_hc_streams: DeviceBuffer,    // FP16 [MAX_DECODE_GRAPH_TOKENS * 8192]
    d_split_inj_logits: DeviceBuffer,    // FP16 [MAX_DECODE_GRAPH_TOKENS * 4]
    d_split_local_mlp_out: DeviceBuffer, // FP16 [MAX_DECODE_GRAPH_TOKENS * 2048]
    // Page-locked host staging buffers for zero-stall async H2D & D2H
    h_block_table: PinnedBuffer,
    h_ple_emb: PinnedBuffer,
    h_penalty_token_ids: PinnedBuffer,
    h_out_ids: PinnedBuffer,
    h_out_vals: PinnedBuffer,
    h_out_topk_ids: PinnedBuffer,
    h_out_topk_vals: PinnedBuffer,
    // Prepared metadata cached between `prepare_decode_graph_inputs` and `finish_decode_graph_outputs`
    prepared_total_tokens: usize,
    prepared_num_seqs: usize,
    prepared_max_seq_tokens: usize,
    prepared_max_vis: i32,
    prepared_uniform_seq_len: bool,
    prepared_is_spec_verify: bool,
    prepared_all_greedy: bool,
    prepared_state_indices: Vec<usize>,
    prepared_row_offsets: Vec<usize>,
    prepared_start_positions: Vec<u32>,
    prepared_seq_lens: Vec<usize>,
}

impl DecodeGraphIO {
    fn allocate(
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        max_seq_slots: usize,
        max_blocks_per_seq: usize,
        need_dflash_aux: bool,
        need_mtp_hidden: bool,
    ) -> Result<Self> {
        let slots = max_seq_slots.max(1);
        let mb = max_blocks_per_seq.max(128);
        let meta_layout = VerMetaSlabOffsets::compute();
        let t_i32 = MAX_DECODE_GRAPH_TOKENS * 4;
        let bt_bytes = slots * mb * 4;
        let ple_bytes = MAX_DECODE_GRAPH_TOKENS * QWEN4_HIDDEN_SIZE * 2;
        let pen_ids_bytes = MAX_DECODE_GRAPH_TOKENS * MAX_GPU_PENALTY_LEN * 4;
        let topk_i32 = MAX_DECODE_GRAPH_TOKENS * GPU_STOCHASTIC_EXTRACT_K * 4;
        let dflash_bytes = if need_dflash_aux {
            MAX_DECODE_GRAPH_TOKENS * 5 * QWEN4_HIDDEN_SIZE * 2
        } else {
            16
        };
        let mtp_bytes = if need_mtp_hidden {
            MAX_DECODE_GRAPH_TOKENS * QWEN4_HC_HIDDEN * 2
        } else {
            16
        };
        let split_hc_bytes = MAX_DECODE_GRAPH_TOKENS * QWEN4_HC_HIDDEN * 2;
        let split_inj_bytes = MAX_DECODE_GRAPH_TOKENS * QWEN4_HC_COUNT * 2;
        let split_mlp_bytes = MAX_DECODE_GRAPH_TOKENS * QWEN4_HIDDEN_SIZE * 2;

        let d_block_table = runtime.alloc_device(bt_bytes)?;
        let mut h_block_table = PinnedBuffer::new(Arc::clone(runtime), bt_bytes)?;
        // Pre-fill block table with `-1` (`0xFF` bytes) so unused trailing entries are invalid.
        h_block_table.as_mut_slice().fill(0xFF);
        unsafe {
            runtime.memcpy_h2d_async(
                d_block_table.raw_mut_ptr(),
                h_block_table.as_slice(),
                stream,
            )?;
        }
        stream.synchronize()?;

        Ok(Self {
            max_seq_slots: slots,
            max_blocks_per_seq: mb,
            meta_layout,
            d_ver_meta_slab: runtime.alloc_device(meta_layout.total_bytes)?,
            h_ver_meta_slab: PinnedBuffer::new(Arc::clone(runtime), meta_layout.total_bytes)?,
            d_block_table,
            d_ple_emb: runtime.alloc_device(ple_bytes)?,
            d_penalty_token_ids: runtime.alloc_device(pen_ids_bytes)?,
            d_out_ids: runtime.alloc_device(t_i32)?,
            d_out_vals: runtime.alloc_device(t_i32)?,
            d_out_topk_ids: runtime.alloc_device(topk_i32)?,
            d_out_topk_vals: runtime.alloc_device(topk_i32)?,
            d_dflash_aux: runtime.alloc_device(dflash_bytes)?,
            d_mtp_multi_hidden: runtime.alloc_device(mtp_bytes)?,
            d_split_hc_streams: runtime.alloc_device(split_hc_bytes)?,
            d_split_inj_logits: runtime.alloc_device(split_inj_bytes)?,
            d_split_local_mlp_out: runtime.alloc_device(split_mlp_bytes)?,
            h_block_table,
            h_ple_emb: PinnedBuffer::new(Arc::clone(runtime), ple_bytes)?,
            h_penalty_token_ids: PinnedBuffer::new(Arc::clone(runtime), pen_ids_bytes)?,
            h_out_ids: PinnedBuffer::new(Arc::clone(runtime), t_i32)?,
            h_out_vals: PinnedBuffer::new(Arc::clone(runtime), t_i32)?,
            h_out_topk_ids: PinnedBuffer::new(Arc::clone(runtime), topk_i32)?,
            h_out_topk_vals: PinnedBuffer::new(Arc::clone(runtime), topk_i32)?,
            prepared_total_tokens: 0,
            prepared_num_seqs: 0,
            prepared_max_seq_tokens: 0,
            prepared_max_vis: 1,
            prepared_uniform_seq_len: true,
            prepared_is_spec_verify: false,
            prepared_all_greedy: true,
            prepared_state_indices: Vec::with_capacity(MAX_DECODE_GRAPH_SEQS),
            prepared_row_offsets: Vec::with_capacity(MAX_DECODE_GRAPH_SEQS),
            prepared_start_positions: Vec::with_capacity(MAX_DECODE_GRAPH_SEQS),
            prepared_seq_lens: Vec::with_capacity(MAX_DECODE_GRAPH_SEQS),
        })
    }

    #[inline]
    unsafe fn d_slab_ptr<T>(&self, byte_off: usize) -> *const T {
        (self.d_ver_meta_slab.as_ptr() as *const u8).add(byte_off) as *const T
    }
}

mod profiler;
use profiler::*;

/// Exact IEEE-754 binary16 -> binary32 conversion (handles normals, subnormals, ±0, ±inf, NaN).
#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal: mant * 2^-24 (`0x3380_0000` == 2^-24 in IEEE-754 f32).
            let v = (mant as f32) * f32::from_bits(0x3380_0000);
            if sign != 0 { -v } else { v }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

/// Pre-sized pinned host staging for eager prefill/decode (`#2032` eliminates hot-path
/// `cudaHostAlloc` reallocation jitter by pre-allocating upfront for `max_bt`).
/// Double-buffered `ple_bufs[2]` + per-slot completion events enable zero-stall P0-5 async
/// Layer-1 PLE H2D overlap on `copy_stream`.
struct EagerPinnedStaging {
    meta_buf: PinnedBuffer,
    ple_bufs: [PinnedBuffer; 2],
    ple_events: [CudaEvent; 2],
    ple_in_flight: [bool; 2],
    ple_next_slot: usize,
    done_event: CudaEvent,
    in_flight: bool,
}

impl EagerPinnedStaging {
    fn new(runtime: &Arc<CudaRuntime>, max_bt: usize, max_seq_slots: usize) -> Result<Self> {
        // Pre-size pinned metadata buffer to cover up to 1M context (`32_768` pages/seq * 4 B +
        // 512 KiB overhead) upfront so 256K/512K/1M steps NEVER trigger mid-step `cudaHostAlloc` /
        // `cudaFreeHost` while peer ranks may hold Direct UVA P2P streams!
        let min_1m_meta = max_seq_slots
            .saturating_mul(32_768 * 4)
            .saturating_add(512 * 1024);
        let init_meta = (max_bt.saturating_mul(128))
            .max(min_1m_meta)
            .max(1024 * 1024)
            .next_power_of_two();
        let init_ple = (max_bt.saturating_mul(QWEN4_HIDDEN_SIZE * 2))
            .max(16 * 1024 * 1024)
            .next_power_of_two();
        Ok(Self {
            meta_buf: PinnedBuffer::new(Arc::clone(runtime), init_meta)?,
            ple_bufs: [
                PinnedBuffer::new(Arc::clone(runtime), init_ple)?,
                PinnedBuffer::new(Arc::clone(runtime), init_ple)?,
            ],
            ple_events: [runtime.create_event()?, runtime.create_event()?],
            ple_in_flight: [false, false],
            ple_next_slot: 0,
            done_event: runtime.create_event()?,
            in_flight: false,
        })
    }

    fn wait_ready(&mut self) -> Result<()> {
        if self.in_flight {
            self.done_event.synchronize()?;
            self.in_flight = false;
        }
        Ok(())
    }

    fn ensure_meta_cap(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        tp_sync: &TpSyncState,
        rank: usize,
        tp: usize,
        bytes: usize,
    ) -> Result<()> {
        if self.meta_buf.len() < bytes {
            if tp > 1 {
                let _ = tp_sync.barrier_all_ok(rank as u32, true);
            }
            let res = (|| -> Result<()> {
                self.wait_ready()?;
                let new_len = bytes.next_power_of_two().max(1024 * 1024);
                self.meta_buf = PinnedBuffer::new(Arc::clone(runtime), new_len)?;
                Ok(())
            })();
            if tp > 1 {
                let all_ok = tp_sync.barrier_all_ok(rank as u32, res.is_ok());
                res?;
                if !all_ok {
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: "EagerPinnedStaging::ensure_meta_cap reallocation failed on >=1 TP rank"
                            .to_string(),
                    });
                }
                return Ok(());
            }
            return res;
        }
        Ok(())
    }

    /// Acquire the next double-buffered PLE pinned slot, synchronizing ONLY that slot's prior
    /// async H2D event (never stalling the compute stream or the sibling ping-pong slot).
    fn acquire_ple_slot(&mut self, runtime: &Arc<CudaRuntime>, bytes: usize) -> Result<usize> {
        let slot = self.ple_next_slot;
        self.ple_next_slot ^= 1;
        if self.ple_in_flight[slot] {
            self.ple_events[slot].synchronize()?;
            self.ple_in_flight[slot] = false;
        }
        if self.ple_bufs[slot].len() < bytes {
            let new_len = bytes.next_power_of_two().max(16 * 1024 * 1024);
            self.ple_bufs[slot] = PinnedBuffer::new(Arc::clone(runtime), new_len)?;
        }
        Ok(slot)
    }

    fn mark_ple_slot_in_flight(&mut self, slot: usize, stream: &CudaStream) -> Result<()> {
        self.ple_events[slot].record(stream)?;
        self.ple_in_flight[slot] = true;
        Ok(())
    }

    fn record_in_flight(&mut self, stream: &CudaStream) -> Result<()> {
        self.done_event.record(stream)?;
        self.in_flight = true;
        Ok(())
    }
}


mod comm_p2p;
use comm_p2p::*;

/// Deterministic O(1)-amortized recency-bounded unique token tracker (Latent Bug #1 fix).
/// Replaces unordered `HashSet::iter().take(MAX_GPU_PENALTY_LEN)` so repetition penalty is
/// 100% deterministic and always tracks the most-recent `<= capacity` unique tokens!
#[derive(Debug, Clone)]
struct BoundedPenaltyTracker {
    cap: usize,
    gen: u64,
    order: VecDeque<(u32, u64)>,
    latest: HashMap<u32, u64>,
}

impl BoundedPenaltyTracker {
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

    #[inline]
    fn is_empty(&self) -> bool {
        self.latest.is_empty()
    }

    #[inline]
    fn len(&self) -> usize {
        self.latest.len()
    }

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
        // Amortized compaction of superseded recency entries to keep `order` bounded to `<= 2*cap`.
        if self.order.len() > self.cap.saturating_mul(2) {
            let latest = &self.latest;
            self.order
                .retain(|&(t, tg)| latest.get(&t).copied() == Some(tg));
        }
    }

    /// Return up to `max_len` unique tracked tokens in deterministic most-recent-first order.
    fn recent_tokens_i32(&self, max_len: usize) -> Vec<i32> {
        let take_n = max_len.min(self.latest.len());
        let mut out = Vec::with_capacity(take_n);
        if take_n == 0 {
            return out;
        }
        for &(tok, tg) in self.order.iter().rev() {
            if self.latest.get(&tok).copied() == Some(tg) {
                out.push(tok as i32);
                if out.len() >= take_n {
                    break;
                }
            }
        }
        out
    }
}

/// Lightweight read-only device pointer wrapper allowing `run_layer_seq_mixer` / `run_layer_moe`
/// to operate identically on full-step `ArenaSlice` buffers and ping-pong microbatch sub-slices.
#[derive(Clone, Copy)]
struct RawConstPtr(*const c_void);

impl RawConstPtr {
    #[inline]
    fn as_ptr(self) -> *const c_void {
        self.0
    }
}

/// Lightweight mutable device pointer wrapper for ping-pong microbatch sub-slices.
#[derive(Clone, Copy)]
struct RawMutPtr(*mut c_void);

impl RawMutPtr {
    #[inline]
    fn as_mut_ptr(self) -> *mut c_void {
        self.0
    }

    #[inline]
    fn as_ptr(self) -> *const c_void {
        self.0 as *const c_void
    }
}

/// Shared contiguous local FP16 `(K, V)` buffer across Microbatch A and Microbatch B on
/// single-sequence `start_pos == 0` Prefill (`T <= 16384`) so BOTH microbatches execute
/// zero-DCP local `fa2_d256` + `qsa_union_page_verify_m2_8`.
#[derive(Clone, Copy)]
struct QsaLocalKvShare {
    k_full: *mut c_void,
    v_full: *mut c_void,
    tok_offset: usize,
    total_kv_tokens: usize,
}

mod env_policy;
use env_policy::*;

mod prefill_plan;
use prefill_plan::plan_prefill_pingpong_split;

/// Native block-scaled FP8 E4M3FN dense weight (`128x128` block scales) for SM75 SMEM-Swizzle
/// FP8->FP16 Prefill (`T >= 256`) + `cublasGemmEx(FP16, CUBLAS_COMPUTE_32F)` fast path
/// (Contract C-002 P0-3: reuses Prefill `StaticArena` temporary buffer, zero extra resident VRAM).
struct NativeFp8DenseWeight {
    weight_fp8: DeviceBuffer, // [N, K] E4M3FN u8
    scale_inv: DeviceBuffer,  // [ceil(N/block_r), ceil(K/block_c)] f32 or bf16
    scale_is_bf16: bool,
    n: usize,
    k: usize,
    block_r: usize,
    block_c: usize,
}

/// Key identifying a native FP8 dense projection inside `Qwen4FullGpuRunner::native_fp8_dense`.
/// `proj_tag`: 0=gdn_qkv, 1=gdn_z, 2=gdn_out, 3=qsa_q, 4=qsa_k, 5=qsa_v, 6=qsa_o, 7=sh_w13, 8=sh_w2.
type NativeFp8DenseKey = (usize, u8);
const FP8_DENSE_GDN_QKV: u8 = 0;
const FP8_DENSE_GDN_Z: u8 = 1;
const FP8_DENSE_GDN_OUT: u8 = 2;
const FP8_DENSE_QSA_Q: u8 = 3;
const FP8_DENSE_QSA_K: u8 = 4;
const FP8_DENSE_QSA_V: u8 = 5;
const FP8_DENSE_QSA_O: u8 = 6;
const FP8_DENSE_SH_W13: u8 = 7;
const FP8_DENSE_SH_W2: u8 = 8;

/// Execution slice selector for `run_transformer_gpu` enabling Zero-Bubble Split-Verify L0 / L1..39
/// with zero duplication of the 40-layer transformer loop.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TransformerStage {
    Full,
    EmbedAndLayer0,
    Layers1ToEnd,
}

#[derive(Clone, Copy)]
struct StepView {
    total_tokens: usize,
    num_seqs: usize,
    max_seq_tokens: usize,
    table_width: usize,
    max_vis: i32,
    sel_width: i32,
    uniform_seq_len: bool,
    is_all_single_token: bool,
    is_spec_verify: bool,
    has_prefill: bool,
    in_cuda_graph: bool,
    use_hc_sp: bool,
    compute_lm_head: bool,
    lm_head_all_rows: bool,
    use_topk_extract: bool,
    compute_lse: bool,
    extract_k: usize,
    d_token_ids: *const i32,
    d_positions: *const i32,
    d_positions_i64: *const i64,
    /// RoPE-only I32 positions (`(pos + mrope_position_delta).max(0)`); aliases `d_positions` on pure-text eager steps.
    d_rope_positions: *const i32,
    /// Optional RoPE-only I64 positions for `sm75_qsa_compress_store_fp16` arg 3 (3D MRoPE T-axis on
    /// multimodal prefill, `(pos + delta).max(0)` on multimodal decode / Decode CUDA Graphs, `NULL` on pure-text eager).
    d_rope_positions_i64: *const i64,
    d_slot_mapping: *const i64,
    d_dcp_slot_mapping: *const i64,
    d_cu_seqlens: *const i32,
    d_state_indices: *const i32,
    d_prev_accepted_slots: *const i32,
    d_token_to_req: *const i32,
    d_token_vis_lens: *const i32,
    d_visible_blocks: *const i32,
    d_block_table: *const i32,
    d_ple_emb: *const c_void,
    d_dflash_aux: *mut c_void,
    d_mtp_multi_hidden: *mut c_void,
    d_out_ids: *mut i32,
    d_out_vals: *mut f32,
    d_out_topk_ids: *mut i32,
    d_out_topk_vals: *mut f32,
    d_lse_max: *mut f32,
    d_lse_sum_exp: *mut f32,
    d_penalty_token_ids: *const i32,
    d_penalty_lens: *const i32,
    d_rep_penalties: *const f32,
    max_penalty_len: i32,
    /// Optional 3D Interleaved-MRoPE positions `[3, total_tokens]` I32 (null on pure-text steps).
    d_mrope_pos_3d: *const i32,
    /// Optional 3D Interleaved-MRoPE cos/sin table `[max_pos, rotary_dim]` FP32 (null on pure-text steps).
    d_mrope_cos_sin: *const f32,
}

struct EagerHostMeta<'a> {
    plan: &'a StepPlan,
    /// Base sequence index into `plan.sequences` (`0` on full batch, `s_mid` on multi-seq microbatch B).
    seq_offset: usize,
    h_cu_seqlens: &'a [i32],
    h_state_indices: &'a [i32],
    h_prev_accepted_slots: &'a [i32],
    h_seq_max_vis: &'a [i32],
    h_token_vis_lens: &'a [i32],
    /// Relative mid-chunk Pool3 checkpoint offsets (`1..seq_len`, or `-1` if no mid-chunk export).
    h_mid_ckpt_rel_offsets: &'a [i32],
    /// Destination GPU Pool3 `ckpt_slot` per sequence (`-1` if no mid-chunk export).
    h_mid_ckpt_slots: &'a [i32],
}

/* ========================================================================= */
/* 4. Qwen4FullGpuRunner (Full 40L Real-Weight Multi-GPU ModelForward)       */
/* ========================================================================= */

/// Real 40-layer `Qwen4-35B-A3B` (`NVFP4` & `FP8`) GPU model runner for one TP/EP/DCP rank.
pub struct Qwen4FullGpuRunner {
    config: Sm75Config,
    geom: ModelGeometry,
    checkpoint_kind: CheckpointKind,
    rank: usize,
    device_id: i32,
    tp: usize,
    ep: usize,
    dcp: usize,
    dcp_rank: usize,
    // Sharding geometry
    gdn_q_heads: usize,
    gdn_v_heads: usize,
    gdn_conv_ch: usize,
    qsa_q_heads: usize,
    qsa_kv_heads: usize,
    moe_expert_start: usize,
    moe_num_local_experts: usize,
    moe_local_inter: usize,
    vocab_size: usize,
    vocab_offset: usize,
    vocab_end: usize,
    vocab_local: usize,
    num_sms: u32,
    humming_prefill_bm64_ok: bool,
    has_moe_fp16_fallback: bool,
    decode_w8a8: bool,
    has_hc_fused_int8: bool,
    switch_full_mesh: bool,
    // Runtime handles
    runtime: Arc<CudaRuntime>,
    aot: Arc<Sm75AotLibrary>,
    stream: CudaStream,
    active_copy: Option<crate::peer_kv::ActiveCopy>,
    peer_copy: Option<crate::peer_kv::RankCopy>,
    /// Dedicated DMA overlap stream for PLE H2D during L0 & Verify D2H during async `ctx_kv_graph`.
    copy_stream: CudaStream,
    /// Dedicated lossless FP16 Prefill AllReduce stream for 2-stream compute/comm overlap (P0-1).
    /// Physically isolated from Decode CUDA Graph hot paths.
    stream_comm: CudaStream,
    /// Zero-kernel event relay stream + event for 3-Microbatch Single-Stream HC-SP: lets
    /// `finish_allgather_h2d(next)` enqueue H2D early without injecting `wait_event` in front of
    /// `HC/4(prev1)` on `self.stream` (0 MB extra VRAM, physically isolated from Decode!).
    hc_stream: CudaStream,
    hc_sync_ev: CudaEvent,
    comm_start_ev: CudaEvent,
    comm_half0_ev: CudaEvent,
    comm_done_ev: CudaEvent,
    ple_ready_ev: CudaEvent,
    verify_done_ev: CudaEvent,
    cublas: Arc<Mutex<CublasHandle>>,
    arena: StaticArena,
    nccl_comm: Option<Mutex<NcclComm>>,
    p2p_buffers: Option<P2pScratchBuffers>,
    prefill_p2p: Option<Qwen4PrefillP2pState>,
    /// Contract C-202: Active 100% lossless FP16+FP32 2-MB Prefill Full AR backend
    /// (`DirectP2pButterfly` / `HierP2pHostPinned` / `HostPinnedAsyncCoarse`), strictly Prefill-only.
    c202_prefill_ar: Option<PrefillAr2MbBackend>,
    host_pinned_ar: Option<Arc<HostPinnedAllReduceState>>,
    host_pinned_dcp: Option<Arc<HostPinnedDcpState>>,
    prefill_pingpong_mode: PrefillPingPongMode,
    dcp_ws: Option<DcpDirectWorkspace>,
    /// Contract C-202 pair-local CE-DMA DCP2 A2A + FP32 LSE merge (`CHUNK_TOKENS = 6144`,
    /// 0 DDR4, 0 CPU sync; Prefill only, Decode CUDA Graph untouched).
    dcp2_peer_ce_stage: Option<Arc<Dcp2PeerCeStage>>,
    /// Contract C-106 lossless FP16 `local_o` + `float2` LSE DCP2 A2A stage (Prefill fallback).
    dcp2_fp16_stage: Option<Dcp2Fp16Stage>,
    tp_sync: Arc<TpSyncState>,
    ple_table: Option<Arc<RealPleDiskTable>>,
    // GPU weights (SM75 native INT8 Group128 or FP16 for dense, W8A16 default for lm_head, NVFP4 for MoE)
    embed_tokens: DeviceBuffer,    // Vocab-parallel FP16 [vocab_local, 2048] (Category 3 hard lock)
    lm_head_tp: DenseLinearWeight, // Vocab-parallel W8A16 (default) / W8A8 / FP16 [vocab_local, 2048]
    lm_head_qpn4: Option<LmHeadQpn4Shadow>,
    final_hc_mixer: HcBlockWeights,
    ple_weights: Option<PleLayerWeights>,
    layers: Vec<LayerWeights>,
    /// Optional native FP8 dense weights (`SM75_NATIVE_FP8_DENSE=1` on FP8 checkpoints) for
    /// SM75 SMEM-Swizzle FP8->FP16 + `cublasGemmEx(FP16, CUBLAS_COMPUTE_32F)` Prefill (`T >= 256`).
    native_fp8_dense: HashMap<NativeFp8DenseKey, NativeFp8DenseWeight>,
    /// Contract C-106 persistent Dual-FP16 dense cache (`SM75_DUAL_FP16_CACHE=auto|1|0`,
    /// auto-enabled ONLY when free VRAM >= 7680 MiB so tight-VRAM FP8 preserves >= 1M KV!).
    dual_fp16_dense: HashMap<NativeFp8DenseKey, DeviceBuffer>,
    // Constant GPU helpers + compact static INT8 activation quantization scratch (<= 16.5 MiB/GPU)
    fp8_lut: DeviceBuffer,       // FP16 [256]
    humming_locks: DeviceBuffer, // I32 [65536] zeroed
    d_neg_one_i32: DeviceBuffer, // I32 [128] constant -1 for Skinny MoE INT8 unused tail rows (graph-safe)
    /// Contract C-402: Pre-uploaded constant `[0, 1, ..., qsa_lin_bt_cap - 1]` and `[0; qsa_zero_req_cap]`
    /// buffers eliminating per-layer synchronous pageable H2D copies inside QSA Prefill.
    d_qsa_lin_bt_i32: DeviceBuffer,
    qsa_lin_bt_cap: usize,
    d_qsa_zero_i32: DeviceBuffer,
    qsa_zero_req_cap: usize,
    int8_act_scratch: Int8ActScratch,
    gdn_qkvz_split_tbl: FusedSplit2Table,
    qsa_qkv_split_tbl: FusedSplit3Table,
    /// Contract C-402: Vectorized 2-way split table for single-GEMM local `[M, 2048] @ [2048, 640]^T`
    /// QSA `index_qk_proj` (`512` q_idx + `128` k_idx -> zero AllGather round-trips on Prefill!).
    qsa_idx_qk_split_tbl: Option<FusedSplit2Table>,
    quant_summary: Int8QuantSummary,
    // Speculative decoding GPU drafter + widened recurrent ring geometry
    spec_drafter: Qwen4SpecDrafterGpu,
    max_seq_slots: usize,
    max_spec_slots: usize,
    gdn_conv_state_len: usize,
    ple_state_buf_len: usize,
    // Per-rank KV & recurrent state pools
    num_kv_blocks: u64,
    kv_dtype: KvCacheDType,
    ple_conv_state: Option<DeviceBuffer>, // FP16 [max_seq_slots, ple_state_buf_len, 8192]
    gdn_pools: Vec<GdnRecurrentPool>,
    qsa_pools: Vec<QsaPagedKvPool>,
    /// Lazy GPU Pool3 GDN/PLE prefix checkpoint bank + lazy-pinned `HostStateSlab` L2 spill cache.
    pool3_bank: Pool3GpuCheckpointBank,
    /// Optional multimodal 8-image ViT (`model.visual.*`) loaded lazily on first image encode.
    /// Contract C-106: defaults to `VisionResidencyMode::Ephemeral` (0 GiB idle VRAM -> +0.96 GiB/GPU).
    vision_prefix: Option<String>,
    vision_residency_mode: VisionResidencyMode,
    vision_embed_cache: Arc<VisionEmbedCache>,
    vision_encoder: Mutex<Option<Qwen3VisionTransformer>>,
    /// Optional L3 V5 `O_DIRECT` SSD prefix persistence store & non-blocking write coordinator.
    ssd_store: Option<Arc<V5DiskPrefixStore>>,
    ssd_coord: Option<Arc<V5WriteCoordinator>>,
    ssd_ticket_seq: AtomicU64,
    /// Contract C-401: Lazily-initialized persistent 2-slot pinned bounce ring reused across all
    /// V5 SSD exports (ZERO per-export `cudaHostAlloc` / `cudaFreeHost`).
    ssd_export_bounce: Mutex<Option<SsdExportBounceRing>>,
    /// Lazily built GPU 3D Interleaved-MRoPE cos/sin table (`[max_pos, 64]` FP32).
    mrope_cos_sin_cache: Option<DeviceBuffer>,
    mrope_cache_max_pos: usize,
    // Persistent Split-Verify L0 / L1..39 CUDA Graphs (declared BEFORE `graph_io`/weights so graph
    // exec handles are destroyed before any referenced `DeviceBuffer` is freed!)
    split_verify_enabled: bool,
    verify_l0_graphs: Mutex<HashMap<usize, ThreadLocalCudaGraph>>,
    verify_l1_graphs: Mutex<HashMap<usize, ThreadLocalCudaGraph>>,
    verify_split_warmed: HashSet<usize>,
    verify_split_failed: HashSet<usize>,
    // Persistent Decode Graph IO, pre-sized Eager pinned staging, & `#2032` persistent eager aux buffers
    graph_io: DecodeGraphIO,
    eager_pins: EagerPinnedStaging,
    eager_dflash_aux: Option<DeviceBuffer>,
    eager_dflash_aux_cap_tokens: usize,
    eager_mtp_hidden: Option<DeviceBuffer>,
    eager_mtp_hidden_cap_tokens: usize,
    /// Optional constrained-decoding grammar mask hook (`None` on unconstrained steps -> zero overhead).
    grammar_mask_hook: Option<GrammarMaskHook>,
    /// `.sm75pack` v2 warm hydration / cold cache-miss telemetry (`pack_cache_status()`).
    pack_cache_status: Option<PackCacheStatus>,
    /// Optional per-category CUDA Event layer profiler (`None` = zero overhead).
    profiler: Option<LayerProfiler>,
    /// Parsed `SM75_ENABLE_P2P_DMA` policy (v0.2.1.0 Contract C-002: default `"auto"`,
    /// keeping explicit `"0"` / `"1"` overrides; strictly lossless FP16 collectives).
    p2p_dma_mode: P2pDmaMode,
    /// Cached diagnostic flag (`SM75_DUMP_LAYER_STATS=1`, default `false` -> zero overhead).
    dump_layer_stats: bool,
    // Host-side per-slot tracking (zero alloc on steady-state decode; deterministic recency-bounded penalty)
    slot_owner: Vec<Option<SeqId>>,
    slot_uploaded_bt_len: Vec<usize>,
    /// Per-slot flag set after V5 SSD restore (`Pool 3 GDN SSM+Conv + Pool 4 PLE`) so the
    /// immediately following tail `forward_step` / decode step preserves restored recurrent states
    /// via `clear_non_ckpt_slot_state` instead of zeroing them in `reset_slot_state`!
    ssd_restored_slots: Vec<bool>,
    seq_seen_tokens: Vec<BoundedPenaltyTracker>,
    ple_gather_buf: Vec<u16>,
    host_ple_f16: Vec<u16>,
    // Telemetry
    weights_vram_bytes: u64,
    kv_vram_bytes: u64,
}

impl Drop for Qwen4FullGpuRunner {
    fn drop(&mut self) {
        if let Ok(mut map) = self.verify_l0_graphs.lock() {
            for g in map.values_mut() {
                g.clear();
            }
        }
        if let Ok(mut map) = self.verify_l1_graphs.lock() {
            for g in map.values_mut() {
                g.clear();
            }
        }
    }
}

impl std::fmt::Debug for Qwen4FullGpuRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4FullGpuRunner")
            .field("rank", &self.rank)
            .field("device_id", &self.device_id)
            .field("tp", &self.tp)
            .field("ep", &self.ep)
            .field("dcp", &self.dcp)
            .field("num_layers", &self.layers.len())
            .field("max_seq_slots", &self.max_seq_slots)
            .field("max_spec_slots", &self.max_spec_slots)
            .field("num_kv_blocks", &self.num_kv_blocks)
            .field("weights_vram_mib", &(self.weights_vram_bytes / (1024 * 1024)))
            .field("kv_vram_mib", &(self.kv_vram_bytes / (1024 * 1024)))
            .field("dense_quant", &self.config.dense_quant)
            .field("lm_head_quant", &self.config.lm_head_quant)
            .field("decode_w8a8", &self.decode_w8a8)
            .field("has_hc_fused_int8", &self.has_hc_fused_int8)
            .field("int8_quantized_tensors", &self.quant_summary.quantized_tensors)
            .finish()
    }
}

/// Encode unbounded decode CUDA Graph bucket key cleanly with zero collisions across
/// `(total_tokens, num_seqs, is_spec_verify, sampling_mode)` — 1 bucket serves 1..max_model_len!
#[inline]
fn encode_decode_graph_bucket_key(
    total_tokens: usize,
    num_seqs: usize,
    is_spec_verify: bool,
    stochastic: bool,
) -> usize {
    (total_tokens & 0xFF)
        | ((num_seqs & 0xFF) << 8)
        | ((usize::from(is_spec_verify)) << 16)
        | ((usize::from(stochastic)) << 17)
}

/// Pure speculative draft verification over one sequence's target predictions `row_preds[0..L]`.
/// Returns `(emitted_tokens, accepted_drafts, bonus_token, bonus_row_idx)`.
fn verify_draft_rows(row_preds: &[u32], draft_tokens: &[u32]) -> (Vec<u32>, usize, u32, usize) {
    if row_preds.is_empty() {
        return (Vec::new(), 0, 0, 0);
    }
    let k = draft_tokens.len().min(row_preds.len().saturating_sub(1));
    let mut accepted = 0usize;
    while accepted < k && row_preds[accepted] == draft_tokens[accepted] {
        accepted += 1;
    }
    let bonus = row_preds[accepted];
    let mut emitted = Vec::with_capacity(accepted + 1);
    emitted.extend_from_slice(&draft_tokens[..accepted]);
    emitted.push(bonus);
    (emitted, accepted, bonus, accepted)
}

/// Compute `[copy_start..copy_end)` range to upload for a sequence's decode graph block table row.
/// Compares the full cached host prefix `&cached_row[..prev_len]` against `&block_table[..prev_len]`
/// (exact L1/L2 RAM slice equality, zero allocation) so mid-table physical block swaps after
/// preemption/swap-in always trigger a full re-upload.
/// Returns `(0, 0)` when `fill_n == 0`, `(fill_n, fill_n)` when unchanged (0 B H2D),
/// `(prev_len, fill_n)` for incremental tail append, or `(0, fill_n)` on reset/rollback/replacement.
#[inline]
fn compute_block_table_upload_span(
    block_table: &[i32],
    cached_row: &[i32],
    fill_n: usize,
    prev_len: usize,
) -> (usize, usize) {
    if fill_n == 0 {
        return (0, 0);
    }
    if prev_len == 0
        || fill_n < prev_len
        || prev_len > cached_row.len()
        || block_table[..prev_len] != cached_row[..prev_len]
    {
        (0, fill_n)
    } else if fill_n > prev_len {
        (prev_len, fill_n)
    } else {
        (fill_n, fill_n)
    }
}

/// Logical KV page size across a DCP group (`16 * dcp`: 16 for DCP1, 32 for DCP2, 64 for DCP4).
/// Matches `KvCacheManager::logical_page_size()` and `QsaPagedKvPool::compressed_k_cache`
/// (`comp_page_size = logical_page_size / 4`) with strict 1:1 `seq.block_table` indexing.
#[inline]
fn q4_logical_page_size(dcp: usize) -> usize {
    QWEN4_QSA_PAGE_SIZE * dcp.max(1)
}

/// Compute DCP-interleaved KV physical slot (`cp_interleave = 1`):
/// - `pos < 0` -> `-1` (skip KV store, never OOB).
/// - `dcp <= 1` -> `global_slot`.
/// - `dcp > 1` -> token at logical `pos` stores on rank `pos % dcp == dcp_rank` at
///   `local_pos = pos / dcp`, indexing `block_table[local_pos / 16]` == `block_table[pos / (16 * dcp)]`,
///   with intra-page offset `local_pos % 16`; returns `-1` for other ranks or missing/negative blocks.
#[inline]
fn compute_q4_dcp_slot(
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
    let local_blk = local_pos / QWEN4_QSA_PAGE_SIZE;
    let local_off = local_pos % QWEN4_QSA_PAGE_SIZE;
    match block_table.get(local_blk).copied() {
        Some(phys) if phys >= 0 => {
            (phys as i64) * (QWEN4_QSA_PAGE_SIZE as i64) + (local_off as i64)
        }
        _ => -1,
    }
}

/// Decide whether `forward_step` should restore a committed Pool3 checkpoint into `slot`
/// (fallback path when `execute_pool3_ops(Restore)` has not already switched `slot_owner`).
/// Guards against wiping state during multi-chunk prefill continuation (`slot_owner == Some(seq_id)`)
/// or misinterpreting a forward-export `ckpt_slot` (`ckpt_offset > start_pos`) as a restore source.
#[inline]
fn should_restore_pool3_in_forward_step(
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

/// Clear host-side per-slot tracking state when transitioning `slot` to `seq_id` on Pool3 restore
/// or full reset: clears `seq_seen_tokens[slot]` (prevents cross-request repetition penalty leakage),
/// resets `slot_uploaded_bt_len[slot] = 0` (forces full delta `block_table` re-upload), and assigns
/// `slot_owner[slot] = Some(seq_id)`.
#[inline]
fn clear_slot_host_tracking(
    slot_owner: &mut [Option<SeqId>],
    slot_uploaded_bt_len: &mut [usize],
    seq_seen_tokens: &mut [BoundedPenaltyTracker],
    slot: usize,
    seq_id: SeqId,
) {
    seq_seen_tokens[slot].clear();
    slot_owner[slot] = Some(seq_id);
    slot_uploaded_bt_len[slot] = 0;
}

/// Zero the `slot` slice of every QSA layer's persistent open-group `raw_k_ring`
/// (`[max_seq_slots, QWEN4_QSA_RING_CAP, idx_dim]` FP16) so no tail raw K vectors from a
/// previous request can leak across a Pool3 restore boundary.
unsafe fn zero_qsa_raw_k_rings_for_slot(
    runtime: &CudaRuntime,
    stream: &CudaStream,
    qsa_pools: &[QsaPagedKvPool],
    slot: usize,
) -> Result<()> {
    for qp in qsa_pools {
        if let Some(ref ring) = qp.raw_k_ring {
            let ring_bytes = QWEN4_QSA_RING_CAP * qp.idx_dim * 2;
            let rptr = (ring.raw_mut_ptr() as *mut u8).add(slot * ring_bytes) as *mut c_void;
            runtime.memset_zero_async(rptr, ring_bytes, stream)?;
        }
    }
    Ok(())
}

/// Build an exact global `TokenLogprobEntry` for `chosen_tok` from merged descending top-K
/// candidates and exact full-vocab `log_z` (`log_sum_exp`).
#[inline]
fn build_token_logprob_entry(
    m_ids: &[u32],
    m_vals: &[f32],
    extract_k: usize,
    row: usize,
    chosen_tok: u32,
    log_z: f32,
    top_logprobs_req: u32,
) -> TokenLogprobEntry {
    let base = row.saturating_mul(extract_k);
    if extract_k == 0
        || base.saturating_add(extract_k) > m_ids.len()
        || base.saturating_add(extract_k) > m_vals.len()
    {
        return TokenLogprobEntry {
            token_id: chosen_tok,
            logprob: -100.0f32,
            top_logprobs: Vec::new(),
        };
    }
    let row_ids = &m_ids[base..base + extract_k];
    let row_vals = &m_vals[base..base + extract_k];
    let chosen_logit = row_ids
        .iter()
        .position(|&id| id == chosen_tok)
        .map(|k| row_vals[k])
        .unwrap_or_else(|| {
            if extract_k > 0 {
                row_vals[0]
            } else {
                f32::NEG_INFINITY
            }
        });
    let top_k = (top_logprobs_req as usize).min(extract_k);
    let mut top_logprobs = Vec::with_capacity(top_k);

    if log_z == f32::INFINITY {
        let inf_cnt = row_vals
            .iter()
            .filter(|&&v| v == f32::INFINITY)
            .count()
            .max(1);
        let inf_lp = if inf_cnt <= 1 {
            0.0f32
        } else {
            -(inf_cnt as f32).ln()
        };
        let logprob = if chosen_logit == f32::INFINITY {
            inf_lp
        } else {
            -100.0f32
        };
        for k in 0..top_k {
            let v = row_vals[k];
            if v == f32::INFINITY {
                top_logprobs.push((row_ids[k], inf_lp));
            } else if v.is_finite() {
                top_logprobs.push((row_ids[k], -100.0f32));
            }
        }
        return TokenLogprobEntry {
            token_id: chosen_tok,
            logprob,
            top_logprobs,
        };
    }

    let logprob = if chosen_logit.is_finite() && log_z.is_finite() {
        (chosen_logit - log_z).min(0.0f32)
    } else {
        -100.0f32
    };
    if log_z.is_finite() {
        for k in 0..top_k {
            let v = row_vals[k];
            if v.is_finite() {
                top_logprobs.push((row_ids[k], (v - log_z).min(0.0f32)));
            }
        }
    }
    TokenLogprobEntry {
        token_id: chosen_tok,
        logprob,
        top_logprobs,
    }
}


mod dense_dispatch;
use dense_dispatch::*;
pub(crate) use dense_dispatch::sk_locks_for_m;

mod weight_pack;
use weight_pack::*;

mod weights_load;
pub(crate) use weights_load::load_qwen_vision_transformer;
use weights_load::*;
mod kv_cache;
#[derive(Clone, Copy)]
enum HcTarget {
    Attn(usize),
    Mlp(usize),
    Final,
}

mod hc_comm;
mod decode_graph;
mod ple_stage;
mod seq_mixer;
mod moe;
mod transformer;
mod model_forward;

/// Compute exact TP-scaled base weight footprint (`0.42 GiB + 19.67 GiB / tp`) and require
/// `>= 4.0 GiB` remaining KV headroom before auto-enabling Skinny NVFP4 VEC4 (G05: prevents
/// 22GB 2080Ti TP=2 OOM while staying enabled on 16GB T10 TP=4).
#[inline]
pub(crate) fn should_enable_skinny_vec4(
    free_before_weights: usize,
    est_vec4_bytes: usize,
    tp: usize,
) -> bool {
    const SHARED_BASE_BYTES: usize = 450_971_566; // 0.42 GiB
    const SHARDED_BASE_BYTES: usize = 21_120_501_350; // 19.67 GiB
    const MIN_KV_HEADROOM_BYTES: usize = 4 * 1024 * 1024 * 1024; // 4.0 GiB
    let est_base = SHARED_BASE_BYTES.saturating_add(SHARDED_BASE_BYTES / tp.max(1));
    free_before_weights
        >= est_base
            .saturating_add(est_vec4_bytes)
            .saturating_add(MIN_KV_HEADROOM_BYTES)
}

/// Sample one token from merged global top-K `(token_id, logit)` candidates using
/// `temperature`, `top_k`, `top_p`, and `min_p`.
pub fn sample_from_candidates(
    candidates: &[(i32, f32)],
    sampling: &SamplingParams,
    seed: u64,
) -> (u32, f32) {
    if candidates.is_empty() {
        return (0, 1.0);
    }
    let mut sorted: Vec<(i32, f32)> = candidates
        .iter()
        .map(|&(id, v)| (id, if v.is_nan() { f32::NEG_INFINITY } else { v }))
        .collect();
    sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if sampling.temperature <= 1e-5 {
        return (sorted[0].0.max(0) as u32, 1.0);
    }

    if sampling.top_k > 0 && (sampling.top_k as usize) < sorted.len() {
        sorted.truncate(sampling.top_k as usize);
    }

    let inv_t = 1.0f32 / sampling.temperature.max(1e-5);
    let max_logit = sorted[0].1;
    let mut weights: Vec<(u32, f32)> = Vec::with_capacity(sorted.len());
    let mut sum_exp = 0.0f32;
    if max_logit == f32::INFINITY {
        for &(id, logit) in &sorted {
            if logit == f32::INFINITY {
                sum_exp += 1.0f32;
                weights.push((id.max(0) as u32, 1.0f32));
            }
        }
    } else if max_logit.is_finite() {
        for &(id, logit) in &sorted {
            if !logit.is_finite() {
                continue;
            }
            let w = ((logit - max_logit) * inv_t).exp();
            sum_exp += w;
            weights.push((id.max(0) as u32, w));
        }
    }
    if weights.is_empty() || sum_exp <= 0.0 || !sum_exp.is_finite() {
        return (sorted[0].0.max(0) as u32, 1.0);
    }

    let mut max_p = 0.0f32;
    for (_, w) in &mut weights {
        *w /= sum_exp;
        if *w > max_p {
            max_p = *w;
        }
    }

    if sampling.min_p > 0.0 {
        let thresh = sampling.min_p * max_p;
        weights.retain(|&(_, p)| p >= thresh);
        if weights.is_empty() {
            return (sorted[0].0.max(0) as u32, 1.0);
        }
    }

    let top_p = sampling.top_p.clamp(1e-4, 1.0);
    if top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &weights {
            cum += p;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        let mut keep = keep.max(1);
        // Contract C-106 Latent Bug #2 fix: preserve exact probability ties at `top_p` cutoff!
        while keep < weights.len() && weights[keep].1 == weights[keep - 1].1 {
            keep += 1;
        }
        weights.truncate(keep);
    }

    let renorm: f32 = weights.iter().map(|&(_, p)| p).sum();
    let u = ((splitmix64(seed) >> 40) as f32) / ((1u64 << 24) as f32);
    let target = u * renorm;
    let mut acc = 0.0f32;
    for &(id, p) in &weights {
        acc += p;
        if acc >= target {
            return (id, p / renorm.max(1e-8));
        }
    }
    let &(id, p) = weights.last().unwrap();
    (id, p / renorm.max(1e-8))
}

#[cfg(test)]
mod tests;
