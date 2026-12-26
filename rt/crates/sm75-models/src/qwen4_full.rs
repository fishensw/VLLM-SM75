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
    quantize_and_upload_dense_weight, quantize_and_upload_lm_head_weight, DenseLinearWeight,
    FusedSplit2Table, FusedSplit3Table, Int8FlatWeight, Int8QuantSummary, Qwen4DFlash2GpuDrafter,
    SlicedWeightHost,
};
use crate::spec_gpu::{Qwen4SpecDrafterGpu, SpecRuntimeRefs};
use sm75_aot_sys::loader::SM75_QSA_TOPK_FAST_WS_PER_TOKEN;
use sm75_aot_sys::types::Sm75HummingInt8GemmArgs;
use sm75_aot_sys::{
    Sm75AotLibrary, Sm75DType, Sm75GdnForwardArgs, Sm75GdnPackQkArgs, Sm75HummingGemmArgs,
    Sm75HummingGemmKind, Sm75HummingRepackArgs, Sm75HummingWeightDType, Sm75QsaKvFormat,
    Sm75QsaMergeSplitkArgs, Sm75QsaPagedArgs, Sm75TopkSoftmaxArgs, SM75_ERR_UNSUPPORTED,
};
use sm75_core::{
    DecodedImage, DenseQuantMode, ForwardOutput, GrammarMaskHook, KvBlockDmaOp, KvCacheDType,
    KvDmaDirection, LmHeadQuantMode, ModelForward, ModelGeometry, PackCacheStatus, Pool3OpKind,
    Result, SamplingParams, SeqId, SequenceStep, Sm75Config, Sm75Error, SpecMode, StepPlan,
    TokenLogprobEntry, VisionBatch, VisionEncoder, DEFAULT_PLE_PAD_TOKEN_ID,
};
use sm75_cuda::{
    CublasHandle, CudaBackend, CudaEvent, CudaRuntime, CudaStream, DeviceBuffer, NcclComm,
    PinnedBuffer, PinnedRing, StaticArena, ThreadLocalCudaGraph,
};
use sm75_kvcache::{
    CpuKvOffloadStore, HostStateSlab, KvBlockTransferOp, KvTransferDirection, Pool3CheckpointOp,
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
    build_mrope_cos_sin_cache, flatten_mrope_3d_positions, Qwen3VisionTransformer,
    VisionGpuWeights, VisionHostWeights, VisionLayerHostWeights, VisionMergerHostWeights,
    VisionWeightKeys, DEFAULT_IMAGE_PAD_TOKEN_ID, DEFAULT_QWEN4_MROPE_SECTION,
    DEFAULT_VISION_START_TOKEN_ID, DEFAULT_VIT_ARENA_BYTES,
};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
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
/// Maximum concurrent sequences in a decode CUDA Graph batch.
const MAX_DECODE_GRAPH_SEQS: usize = 64;
/// Maximum tracked unique penalty tokens uploaded per row for GPU repetition penalty.
const MAX_GPU_PENALTY_LEN: usize = 1024;
/// Per-rank Top-K extracted on GPU for stochastic / rep-penalty TP sampling.
const GPU_STOCHASTIC_EXTRACT_K: usize = 64;
/// Prefill QSA Indexer outer compressed-K tile (`4096` compressed blocks = `16,384` logical tokens).
const INDEXER_PREFILL_KV_TILE: usize = 4096;
/// Prefill QSA Indexer inner query row tile for cuBLAS TC MQA GEMM.
const INDEXER_PREFILL_ROW_TILE: usize = 256;
/// Direct UVA DCP chunk size (`2048` tokens -> ~48 MiB/card on TP4+DCP2, 4x fewer prefill P2P barriers).
const QWEN4_DCP_DIRECT_MAX_TOKENS: usize = 2048;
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

/* ========================================================================= */
/* 1. Shared Single-Copy Host PLE N-gram Disk Table (Zero-Alloc memmap2)     */
/* ========================================================================= */

/// Backing store for Layer-1 Qwen4 PLE/Engram N-gram shards:
/// - `ResidentRam`: 1× single-process contiguous per-shard `Vec<u8>` (~19.1 GiB total across all TP ranks),
///   eliminating 16 random NVMe page faults per decode token (~3 us vs ~5.5 ms!).
/// - `MmapFallback`: zero-extra-RAM lazy `memmap2` (`MADV_RANDOM`) for low-RAM hosts (< 24 GiB available).
enum PleShardBacking {
    ResidentRam {
        shards: Vec<Vec<u8>>,
        dtypes: Vec<SafeDType>,
    },
    MmapFallback {
        inspector: RealCheckpointInspector,
        views: Vec<(usize, usize, usize, SafeDType)>,
    },
}

/// Shared single-copy host table for Layer-1 Qwen4 PLE/Engram N-gram embeddings
/// (`layers.1.ple.ple_embedding.ngram_embedding.shard_0..127`, shared across all GPU ranks via `Arc`).
pub struct RealPleDiskTable {
    backing: PleShardBacking,
    shard_names: Vec<String>,
    shard_row_starts: Vec<u64>,
    shard_luts: Vec<[u16; 256]>,
    total_rows: u64,
    total_bytes: u64,
    head_dim: usize,
    num_heads: usize,
    layer_multipliers: [i64; 3],
    ngram_heads_offsets: Vec<i64>,
    ngram_heads_vocab_sizes: Vec<i64>,
    eos_token_id: i64,
}

impl std::fmt::Debug for RealPleDiskTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RealPleDiskTable")
            .field("resident_ram", &matches!(self.backing, PleShardBacking::ResidentRam { .. }))
            .field("shard_count", &self.shard_names.len())
            .field("total_rows", &self.total_rows)
            .field("total_mib", &(self.total_bytes / (1024 * 1024)))
            .field("num_heads", &self.num_heads)
            .field("head_dim", &self.head_dim)
            .field("eos_token_id", &self.eos_token_id)
            .finish()
    }
}

fn host_available_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mut avail_kb: Option<u64> = None;
        let mut free_kb: u64 = 0;
        let mut cached_kb: u64 = 0;
        for line in txt.lines() {
            let mut parts = line.split_whitespace();
            let Some(key) = parts.next() else { continue };
            let Some(val) = parts.next().and_then(|v| v.parse::<u64>().ok()) else { continue };
            match key {
                "MemAvailable:" => avail_kb = Some(val),
                "MemFree:" => free_kb = val,
                "Cached:" => cached_kb = val,
                _ => {}
            }
        }
        return Some(avail_kb.unwrap_or(free_kb + cached_kb) * 1024);
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn read_i64_vec(inspector: &RealCheckpointInspector, name: &str) -> Result<Vec<i64>> {
    let (raw, meta) = inspector.read_tensor_bytes(name)?;
    match meta.dtype {
        SafeDType::I64 => Ok(raw
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect()),
        SafeDType::I32 => Ok(raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
            .collect()),
        SafeDType::U32 => Ok(raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
            .collect()),
        other => Err(Sm75Error::Loader(format!(
            "PLE metadata tensor '{name}' has dtype {:?}, expected I64/I32/U32",
            other
        ))),
    }
}

fn read_scalar_f32(inspector: &RealCheckpointInspector, name: &str) -> Result<f32> {
    let (vals, _) = inspector.read_tensor_as_f32(name)?;
    vals.first()
        .copied()
        .ok_or_else(|| Sm75Error::Loader(format!("scalar tensor '{name}' is empty")))
}

fn build_scaled_fp8_f16_lut(scale: f32) -> [u16; 256] {
    let mut lut = [0u16; 256];
    for b in 0..256usize {
        let v = fp8_e4m3fn_to_f32(b as u8) * scale;
        lut[b] = f32_to_f16_bits_clamped(v);
    }
    lut
}

fn parse_ple_shard_index(name: &str) -> Option<usize> {
    let after = name.split("ngram_embedding.shard_").nth(1)?;
    let num_str = after.strip_suffix(".weight")?;
    num_str.parse::<usize>().ok()
}

fn parse_eos_token_id_value(v: &serde_json::Value) -> Option<i64> {
    if let Some(id) = v.as_i64() {
        return Some(id);
    }
    if let Some(arr) = v.as_array() {
        for item in arr {
            if let Some(id) = item.as_i64() {
                return Some(id);
            }
        }
    }
    None
}

/// Read `eos_token_id` from checkpoint `config.json` (checking `text_config.eos_token_id` first
/// for multimodal checkpoints, then top-level `eos_token_id`; supports both integer and array
/// `[248046, ...]`), falling back to `DEFAULT_PLE_PAD_TOKEN_ID` (`248_046` = `<|im_end|>`).
fn read_ple_eos_token_id(model_dir: &Path) -> i64 {
    let fallback = DEFAULT_PLE_PAD_TOKEN_ID as i64;
    let dir = if model_dir.is_file() {
        model_dir.parent().unwrap_or(model_dir)
    } else {
        model_dir
    };
    let cfg_path = dir.join("config.json");
    let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
        return fallback;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return fallback;
    };
    if let Some(tc) = val.get("text_config") {
        if let Some(id) = tc.get("eos_token_id").and_then(parse_eos_token_id_value) {
            return id;
        }
    }
    if let Some(id) = val.get("eos_token_id").and_then(parse_eos_token_id_value) {
        return id;
    }
    fallback
}

impl RealPleDiskTable {
    /// Open the Layer-1 PLE/Engram N-gram table lazily from a Qwen4 Safetensors directory.
    /// Pre-resolves direct O(1) shard byte offsets for zero-allocation steady-state lookups.
    pub fn open(model_dir: impl AsRef<Path>) -> Result<Arc<Self>> {
        let inspector = RealCheckpointInspector::open(model_dir)?;
        let eos_token_id = read_ple_eos_token_id(inspector.model_dir());
        let det = inspector.detect_model_arch();
        let ple_layer = det.ple_layer_index.unwrap_or(QWEN4_PLE_LAYER_IDX);
        let lp = det.lm_prefix;
        let ple_prefix = format!("{lp}layers.{ple_layer}.ple.");

        // Collect and NUMERICALLY sort `ngram_embedding.shard_0..N.weight` (never lexicographic!).
        let mut indexed_shards: Vec<(usize, String)> = inspector
            .tensor_names()
            .filter(|n| {
                n.starts_with(&ple_prefix)
                    && n.contains("ngram_embedding.shard_")
                    && n.ends_with(".weight")
            })
            .filter_map(|n| parse_ple_shard_index(n).map(|idx| (idx, n.to_string())))
            .collect();
        if indexed_shards.is_empty() {
            return Err(Sm75Error::Loader(format!(
                "no PLE ngram_embedding shards found under prefix '{ple_prefix}'"
            )));
        }
        indexed_shards.sort_by_key(|(idx, _)| *idx);

        // Resolve metadata tensors (supporting both `ple_embedding.*` and `ple_embedding.ngram_embedding.*`).
        let mult_name = inspector
            .resolve_first_present(&[
                &format!("{ple_prefix}ple_embedding.layer_multipliers"),
                &format!("{ple_prefix}ple_embedding.ngram_embedding.layer_multipliers"),
                &format!("{ple_prefix}layer_multipliers"),
            ])
            .ok_or_else(|| {
                Sm75Error::Loader(format!("missing PLE layer_multipliers under '{ple_prefix}'"))
            })?;
        let off_name = inspector
            .resolve_first_present(&[
                &format!("{ple_prefix}ple_embedding.ngram_heads_offsets"),
                &format!("{ple_prefix}ple_embedding.ngram_embedding.ngram_heads_offsets"),
                &format!("{ple_prefix}ngram_heads_offsets"),
            ])
            .ok_or_else(|| {
                Sm75Error::Loader(format!(
                    "missing PLE ngram_heads_offsets under '{ple_prefix}'"
                ))
            })?;
        let size_name = inspector
            .resolve_first_present(&[
                &format!("{ple_prefix}ple_embedding.ngram_heads_vocab_sizes"),
                &format!("{ple_prefix}ple_embedding.ngram_embedding.ngram_heads_vocab_sizes"),
                &format!("{ple_prefix}ngram_heads_vocab_sizes"),
            ])
            .ok_or_else(|| {
                Sm75Error::Loader(format!(
                    "missing PLE ngram_heads_vocab_sizes under '{ple_prefix}'"
                ))
            })?;

        let mult_vec = read_i64_vec(&inspector, &mult_name)?;
        if mult_vec.len() < 3 {
            return Err(Sm75Error::Loader(format!(
                "PLE '{mult_name}' expected >= 3 multipliers, got {}",
                mult_vec.len()
            )));
        }
        let layer_multipliers = [mult_vec[0], mult_vec[1], mult_vec[2]];
        let ngram_heads_offsets = read_i64_vec(&inspector, &off_name)?;
        let ngram_heads_vocab_sizes = read_i64_vec(&inspector, &size_name)?;
        if ngram_heads_offsets.is_empty()
            || ngram_heads_offsets.len() != ngram_heads_vocab_sizes.len()
        {
            return Err(Sm75Error::Loader(format!(
                "PLE offsets ({}) and vocab_sizes ({}) mismatch",
                ngram_heads_offsets.len(),
                ngram_heads_vocab_sizes.len()
            )));
        }
        let num_heads = ngram_heads_offsets.len();

        let global_scale_name = inspector.resolve_first_present(&[
            &format!("{ple_prefix}ple_embedding.ngram_embedding.weight_scale"),
            &format!("{ple_prefix}ple_embedding.weight_scale"),
            &format!("{ple_prefix}ple_embedding.ngram_embedding.weight_scale_inv"),
        ]);
        let global_scale = match global_scale_name {
            Some(ref sname) => Some(read_scalar_f32(&inspector, sname)?),
            None => None,
        };

        let t_open = Instant::now();
        let mut shard_names = Vec::with_capacity(indexed_shards.len());
        let mut shard_views = Vec::with_capacity(indexed_shards.len());
        let mut shard_row_starts = Vec::with_capacity(indexed_shards.len());
        let mut shard_luts = Vec::with_capacity(indexed_shards.len());
        let mut total_rows = 0u64;
        let mut total_bytes = 0u64;
        let mut head_dim = 0usize;

        for (_sidx, name) in indexed_shards {
            let meta = inspector.tensor_meta(&name).ok_or_else(|| {
                Sm75Error::Loader(format!("missing metadata for PLE shard '{name}'"))
            })?;
            if meta.shape.len() != 2 || meta.shape[0] == 0 || meta.shape[1] == 0 {
                return Err(Sm75Error::Loader(format!(
                    "unexpected PLE shard '{name}' shape {:?}",
                    meta.shape
                )));
            }
            if head_dim == 0 {
                head_dim = meta.shape[1];
            } else if meta.shape[1] != head_dim {
                return Err(Sm75Error::Loader(format!(
                    "PLE shard '{name}' dim {} != expected {head_dim}",
                    meta.shape[1]
                )));
            }
            let per_shard_scale_name = name.replace(".weight", ".weight_scale");
            let scale = if inspector.has_tensor(&per_shard_scale_name) {
                read_scalar_f32(&inspector, &per_shard_scale_name)?
            } else {
                global_scale.unwrap_or(1.0f32)
            };

            let view = inspector.resolve_shard_view(&name)?;
            total_bytes = total_bytes.saturating_add(view.2 as u64);
            shard_row_starts.push(total_rows);
            total_rows = total_rows.saturating_add(meta.shape[0] as u64);
            shard_names.push(name);
            shard_views.push(view);
            shard_luts.push(build_scaled_fp8_f16_lut(scale));
        }

        // Choose ResidentRam vs MmapFallback via `SM75_PLE_RAM_MODE=auto|ram|mmap` (default `auto`).
        // Loading 1× copy (~19.1 GiB) into resident RAM eliminates 16 random NVMe page faults/token
        // (dropping C=1 decode gap from +5.5ms, C=4 from +17ms, and DFlash2 from +40ms down to ~3us!).
        let ram_mode = std::env::var("SM75_PLE_RAM_MODE")
            .unwrap_or_else(|_| "auto".to_string())
            .to_ascii_lowercase();
        let avail_ram = host_available_ram_bytes();
        let ram_headroom: u64 = 4 * 1024 * 1024 * 1024;
        let load_into_ram = match ram_mode.as_str() {
            "ram" | "1" | "true" | "on" => true,
            "mmap" | "0" | "false" | "off" => false,
            _ => {
                total_bytes <= 128 * 1024 * 1024
                    || avail_ram.is_some_and(|avail| avail >= total_bytes.saturating_add(ram_headroom))
            }
        };

        let backing = if load_into_ram {
            let unique_files: HashSet<usize> = shard_views.iter().map(|v| v.0).collect();
            for fidx in unique_files {
                inspector.advise_sequential_shard(fidx);
            }
            let dtypes: Vec<SafeDType> = shard_views.iter().map(|v| v.3).collect();
            let shards: Result<Vec<Vec<u8>>> = shard_views
                .par_iter()
                .enumerate()
                .map(|(idx, &(file_idx, base_off, byte_len, _))| {
                    let src = inspector.shard_bytes_at(file_idx, base_off, byte_len);
                    if src.len() < byte_len {
                        return Err(Sm75Error::Loader(format!(
                            "PLE shard '{}' short mmap slice {} < {byte_len} B during RAM load",
                            shard_names[idx],
                            src.len()
                        )));
                    }
                    Ok(src.to_vec())
                })
                .collect();
            let shards = shards?;
            // Release kernel page cache for the raw PLE safetensors files now that 1× RAM copy is resident.
            inspector.advise_dontneed_loaded_shards();
            drop(inspector);
            tracing::info!(
                ple_layer,
                mode = "resident_ram",
                shards = shard_names.len(),
                total_rows,
                total_mib = total_bytes / (1024 * 1024),
                avail_ram_mib = avail_ram.map(|b| b / (1024 * 1024)).unwrap_or(0),
                num_heads,
                head_dim,
                eos_token_id,
                elapsed_s = format_args!("{:.2}", t_open.elapsed().as_secs_f64()),
                global_scale = ?global_scale,
                "loaded single-copy resident-RAM RealPleDiskTable (zero page faults!)"
            );
            PleShardBacking::ResidentRam { shards, dtypes }
        } else {
            let unique_files: HashSet<usize> = shard_views.iter().map(|v| v.0).collect();
            for fidx in unique_files {
                inspector.advise_random_shard(fidx);
            }
            tracing::info!(
                ple_layer,
                mode = "mmap_fallback",
                shards = shard_names.len(),
                total_rows,
                total_mib = total_bytes / (1024 * 1024),
                avail_ram_mib = avail_ram.map(|b| b / (1024 * 1024)).unwrap_or(0),
                num_heads,
                head_dim,
                eos_token_id,
                global_scale = ?global_scale,
                "opened zero-alloc shared RealPleDiskTable via mmap (set SM75_PLE_RAM_MODE=ram to force RAM)"
            );
            PleShardBacking::MmapFallback {
                inspector,
                views: shard_views,
            }
        };

        Ok(Arc::new(Self {
            backing,
            shard_names,
            shard_row_starts,
            shard_luts,
            total_rows,
            total_bytes,
            head_dim,
            num_heads,
            layer_multipliers,
            ngram_heads_offsets,
            ngram_heads_vocab_sizes,
            eos_token_id,
        }))
    }

    pub fn eos_token_id(&self) -> i64 {
        self.eos_token_id
    }

    pub fn is_resident_ram(&self) -> bool {
        matches!(self.backing, PleShardBacking::ResidentRam { .. })
    }

    pub fn embed_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    pub fn shard_count(&self) -> usize {
        self.shard_names.len()
    }

    pub fn total_rows(&self) -> u64 {
        self.total_rows
    }

    #[inline]
    fn gather_one_token_into_slice(&self, cands: &[i64; 3], dst_row: &mut [u16]) -> Result<()> {
        let hd = self.head_dim;
        for g in 0..self.num_heads {
            let order = (g / 8) + 2; // 2 for g=0..7, 3 for g=8..15
            let mut mixed = cands[0].wrapping_mul(self.layer_multipliers[0]);
            for shift in 1..order {
                mixed ^= cands[shift].wrapping_mul(self.layer_multipliers[shift]);
            }
            let vocab_sz = self.ngram_heads_vocab_sizes[g];
            let rem = if vocab_sz > 0 {
                mixed.rem_euclid(vocab_sz)
            } else {
                0
            };
            let row_id = (self.ngram_heads_offsets[g] + rem) as u64;
            if row_id >= self.total_rows {
                return Err(Sm75Error::Loader(format!(
                    "PLE row_id={row_id} out of bounds (total_rows={})",
                    self.total_rows
                )));
            }
            let shard_idx = self
                .shard_row_starts
                .partition_point(|&start| start <= row_id)
                .saturating_sub(1);
            let local_row = (row_id - self.shard_row_starts[shard_idx]) as usize;
            let (bytes, dtype): (&[u8], SafeDType) = match &self.backing {
                PleShardBacking::ResidentRam { shards, dtypes } => {
                    let dtype = dtypes[shard_idx];
                    let row_bytes = hd * dtype.element_bytes();
                    let off = local_row * row_bytes;
                    let end = off + row_bytes;
                    let buf = &shards[shard_idx];
                    if end > buf.len() {
                        return Err(Sm75Error::Loader(format!(
                            "PLE RAM shard '{}' slice [{off}..{end}] exceeds {} B",
                            self.shard_names[shard_idx],
                            buf.len()
                        )));
                    }
                    (&buf[off..end], dtype)
                }
                PleShardBacking::MmapFallback { inspector, views } => {
                    let (file_idx, base_off, byte_len, dtype) = views[shard_idx];
                    let row_bytes = hd * dtype.element_bytes();
                    let off = local_row * row_bytes;
                    let end = off + row_bytes;
                    if end > byte_len {
                        return Err(Sm75Error::Loader(format!(
                            "PLE shard '{}' slice [{off}..{end}] exceeds {byte_len} B",
                            self.shard_names[shard_idx],
                        )));
                    }
                    let slice = inspector.shard_bytes_at(file_idx, base_off + off, row_bytes);
                    if slice.len() < row_bytes {
                        return Err(Sm75Error::Loader(format!(
                            "PLE shard '{}' short mmap slice {} < {row_bytes} B",
                            self.shard_names[shard_idx],
                            slice.len()
                        )));
                    }
                    (slice, dtype)
                }
            };
            let dst_head = &mut dst_row[g * hd..(g + 1) * hd];
            match dtype {
                SafeDType::F8E4M3 | SafeDType::U8 => {
                    let lut = &self.shard_luts[shard_idx];
                    for (dst, &b) in dst_head.iter_mut().zip(bytes.iter()) {
                        *dst = lut[b as usize];
                    }
                }
                SafeDType::BF16 => {
                    for (dst, chunk) in dst_head.iter_mut().zip(bytes.chunks_exact(2)) {
                        let v = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                        *dst = f32_to_f16_bits_clamped(v);
                    }
                }
                SafeDType::F16 => {
                    for (dst, chunk) in dst_head.iter_mut().zip(bytes.chunks_exact(2)) {
                        *dst = u16::from_le_bytes([chunk[0], chunk[1]]);
                    }
                }
                other => {
                    return Err(Sm75Error::Loader(format!(
                        "unsupported PLE shard dtype {:?}",
                        other
                    )));
                }
            }
        }
        Ok(())
    }

    /// Compute exact Qwen4 N-gram hash indices and gather `[tokens.len(), num_heads * head_dim]`
    /// FP16 embeddings into `out_f16`, updating `history = [prev1, prev2]` in place.
    /// Zero HashMap lookups; uses `rayon` parallelism automatically for prefill (`>= 256` tokens).
    pub fn gather_tokens_into(
        &self,
        tokens: &[u32],
        history: &mut [i64; 2],
        out_f16: &mut Vec<u16>,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let eos = self.eos_token_id;
        let embed_dim = self.num_heads * self.head_dim;
        let base_len = out_f16.len();
        out_f16.resize(base_len + tokens.len() * embed_dim, 0u16);
        let dst_all = &mut out_f16[base_len..];

        if tokens.len() < 256 {
            for (t_idx, &tok) in tokens.iter().enumerate() {
                let c0 = tok as i64;
                let mut crossed_eos = false;
                let mut cands = [eos; 3];
                cands[0] = c0;
                for shift in 1..=2 {
                    if crossed_eos {
                        cands[shift] = eos;
                    } else {
                        let h = history[shift - 1];
                        if h == eos {
                            crossed_eos = true;
                            cands[shift] = eos;
                        } else {
                            cands[shift] = h;
                        }
                    }
                }
                self.gather_one_token_into_slice(
                    &cands,
                    &mut dst_all[t_idx * embed_dim..(t_idx + 1) * embed_dim],
                )?;
                history[1] = history[0];
                history[0] = c0;
            }
            return Ok(());
        }

        // Prefill fast path (>= 256 tokens): precompute shift triples in O(T) (~0.01ms),
        // then gather all rows in parallel across CPU cores via rayon!
        let mut all_cands: Vec<[i64; 3]> = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let c0 = tok as i64;
            let mut crossed_eos = false;
            let mut cands = [eos; 3];
            cands[0] = c0;
            for shift in 1..=2 {
                if crossed_eos {
                    cands[shift] = eos;
                } else {
                    let h = history[shift - 1];
                    if h == eos {
                        crossed_eos = true;
                        cands[shift] = eos;
                    } else {
                        cands[shift] = h;
                    }
                }
            }
            all_cands.push(cands);
            history[1] = history[0];
            history[0] = c0;
        }
        dst_all
            .par_chunks_exact_mut(embed_dim)
            .zip(all_cands.par_iter())
            .try_for_each(|(row_out, cands)| self.gather_one_token_into_slice(cands, row_out))
    }

    /// Stateless rollback-safe PLE gather seeded directly from `SequenceStep::ple_prev2_tokens`
    /// (`[tok[pos-2], tok[pos-1]]` padded with `self.eos_token_id` when `pos < 2`).
    pub fn gather_tokens_from_prev2(
        &self,
        tokens: &[u32],
        start_pos: u32,
        prev2: [u32; 2],
        out_f16: &mut Vec<u16>,
    ) -> Result<()> {
        let eos = self.eos_token_id;
        let mut history = match start_pos {
            0 => [eos, eos],
            1 => [prev2[1] as i64, eos],
            _ => [prev2[1] as i64, prev2[0] as i64],
        };
        self.gather_tokens_into(tokens, &mut history, out_f16)
    }
}

/* ========================================================================= */
/* 2. Universal Weight Slicing & Quantization Helpers                        */
/* ========================================================================= */

fn read_fp8_scale_info(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
    rows: usize,
    cols: usize,
) -> Result<(Vec<f32>, usize, usize, usize)> {
    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    let scale_name = inspector.resolve_first_present(&[
        &format!("{stem}.weight_scale_inv"),
        &format!("{stem}.weight_scale"),
    ]);
    let Some(sname) = scale_name else {
        return Ok((vec![1.0f32], 1, rows.max(1), cols.max(1)));
    };
    let (vals, shape) = inspector.read_tensor_as_f32(&sname)?;
    if vals.len() <= 1 {
        let s = vals.first().copied().unwrap_or(1.0);
        return Ok((vec![s], 1, rows.max(1), cols.max(1)));
    }
    if shape.len() == 2 {
        let sr = shape[0].max(1);
        let sc = shape[1].max(1);
        let br = rows.div_ceil(sr).max(1);
        let bc = cols.div_ceil(sc).max(1);
        return Ok((vals, sc, br, bc));
    }
    if shape.len() == 1 && shape[0] == rows {
        return Ok((vals, 1, 1, cols.max(1)));
    }
    Ok((vec![vals[0]], 1, rows.max(1), cols.max(1)))
}

fn decode_linear_row_ranges_f16(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
    row_ranges: &[(usize, usize)],
) -> Result<(Vec<u16>, usize, usize)> {
    let (raw, meta) = inspector.read_tensor_bytes(weight_name)?;
    if meta.shape.len() < 2 {
        return Err(Sm75Error::Loader(format!(
            "tensor '{weight_name}' expected >=2D, got {:?}",
            meta.shape
        )));
    }
    let total_rows = meta.shape[0];
    let packed_cols: usize = meta.shape[1..].iter().product();
    let logical_cols = if meta.dtype == SafeDType::U8 {
        packed_cols * 2
    } else {
        packed_cols
    };
    let out_rows: usize = row_ranges.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
    for &(s, e) in row_ranges {
        if s > e || e > total_rows {
            return Err(Sm75Error::Loader(format!(
                "row slice [{s}..{e}] out of bounds for '{weight_name}' rows={total_rows}"
            )));
        }
    }

    let mut out = Vec::with_capacity(out_rows * logical_cols);
    match meta.dtype {
        SafeDType::BF16 => {
            for &(s, e) in row_ranges {
                let bytes = &raw[s * packed_cols * 2..e * packed_cols * 2];
                for chunk in bytes.chunks_exact(2) {
                    let v = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                    out.push(f32_to_f16_bits_clamped(v));
                }
            }
        }
        SafeDType::F16 => {
            for &(s, e) in row_ranges {
                let bytes = &raw[s * packed_cols * 2..e * packed_cols * 2];
                for chunk in bytes.chunks_exact(2) {
                    out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
        }
        SafeDType::F32 => {
            for &(s, e) in row_ranges {
                let bytes = &raw[s * packed_cols * 4..e * packed_cols * 4];
                for chunk in bytes.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    out.push(f32_to_f16_bits_clamped(v));
                }
            }
        }
        SafeDType::F8E4M3 => {
            let (scales, scale_cols, br, bc) =
                read_fp8_scale_info(inspector, weight_name, total_rows, logical_cols)?;
            for &(s, e) in row_ranges {
                for r in s..e {
                    let sr = r / br;
                    let row_bytes = &raw[r * logical_cols..(r + 1) * logical_cols];
                    for (c, &b) in row_bytes.iter().enumerate() {
                        let sc = c / bc;
                        let scale = scales[sr * scale_cols + sc];
                        out.push(f32_to_f16_bits_clamped(fp8_e4m3fn_to_f32(b) * scale));
                    }
                }
            }
        }
        SafeDType::U8 => {
            let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
            let (sc_bytes, _) = inspector.read_tensor_bytes(&format!("{stem}.weight_scale"))?;
            let s2 = read_scalar_f32(inspector, &format!("{stem}.weight_scale_2"))?;
            let g_k = logical_cols / 16;
            for &(s, e) in row_ranges {
                for r in s..e {
                    let w_row = &raw[r * packed_cols..(r + 1) * packed_cols];
                    let sc_row = &sc_bytes[r * g_k..(r + 1) * g_k];
                    for (byte_idx, &packed) in w_row.iter().enumerate() {
                        let scale = fp8_e4m3fn_to_f32(sc_row[(byte_idx * 2) / 16]) * s2;
                        let lo = E2M1_LUT[(packed & 0x0F) as usize] * scale;
                        let hi = E2M1_LUT[(packed >> 4) as usize] * scale;
                        out.push(f32_to_f16_bits_clamped(lo));
                        out.push(f32_to_f16_bits_clamped(hi));
                    }
                }
            }
        }
        other => {
            return Err(Sm75Error::Loader(format!(
                "unsupported weight dtype {:?} for '{weight_name}'",
                other
            )));
        }
    }
    Ok((out, out_rows, logical_cols))
}

fn decode_linear_cols_f16(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
    col_start: usize,
    col_end: usize,
) -> Result<(Vec<u16>, usize, usize)> {
    let (raw, meta) = inspector.read_tensor_bytes(weight_name)?;
    if meta.shape.len() != 2 {
        return Err(Sm75Error::Loader(format!(
            "tensor '{weight_name}' expected 2D, got {:?}",
            meta.shape
        )));
    }
    let rows = meta.shape[0];
    let packed_cols = meta.shape[1];
    let logical_cols = if meta.dtype == SafeDType::U8 {
        packed_cols * 2
    } else {
        packed_cols
    };
    if col_start > col_end || col_end > logical_cols {
        return Err(Sm75Error::Loader(format!(
            "col slice [{col_start}..{col_end}] out of bounds for '{weight_name}' cols={logical_cols}"
        )));
    }
    let out_cols = col_end - col_start;
    let mut out = Vec::with_capacity(rows * out_cols);

    match meta.dtype {
        SafeDType::BF16 => {
            for r in 0..rows {
                let row_off = r * logical_cols * 2;
                let sl = &raw[row_off + col_start * 2..row_off + col_end * 2];
                for chunk in sl.chunks_exact(2) {
                    let v = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                    out.push(f32_to_f16_bits_clamped(v));
                }
            }
        }
        SafeDType::F16 => {
            for r in 0..rows {
                let row_off = r * logical_cols * 2;
                let sl = &raw[row_off + col_start * 2..row_off + col_end * 2];
                for chunk in sl.chunks_exact(2) {
                    out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
        }
        SafeDType::F32 => {
            for r in 0..rows {
                let row_off = r * logical_cols * 4;
                let sl = &raw[row_off + col_start * 4..row_off + col_end * 4];
                for chunk in sl.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    out.push(f32_to_f16_bits_clamped(v));
                }
            }
        }
        SafeDType::F8E4M3 => {
            let (scales, scale_cols, br, bc) =
                read_fp8_scale_info(inspector, weight_name, rows, logical_cols)?;
            for r in 0..rows {
                let sr = r / br;
                let row_off = r * logical_cols;
                for c in col_start..col_end {
                    let sc = c / bc;
                    let scale = scales[sr * scale_cols + sc];
                    out.push(f32_to_f16_bits_clamped(
                        fp8_e4m3fn_to_f32(raw[row_off + c]) * scale,
                    ));
                }
            }
        }
        SafeDType::U8 => {
            if col_start % 2 != 0 || col_end % 2 != 0 {
                return Err(Sm75Error::Loader(format!(
                    "NVFP4 col slice [{col_start}..{col_end}] must be even for '{weight_name}'"
                )));
            }
            let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
            let (sc_bytes, _) = inspector.read_tensor_bytes(&format!("{stem}.weight_scale"))?;
            let s2 = read_scalar_f32(inspector, &format!("{stem}.weight_scale_2"))?;
            let g_k = logical_cols / 16;
            for r in 0..rows {
                let w_row = &raw[r * packed_cols..(r + 1) * packed_cols];
                let sc_row = &sc_bytes[r * g_k..(r + 1) * g_k];
                for byte_idx in (col_start / 2)..(col_end / 2) {
                    let packed = w_row[byte_idx];
                    let scale = fp8_e4m3fn_to_f32(sc_row[(byte_idx * 2) / 16]) * s2;
                    let lo = E2M1_LUT[(packed & 0x0F) as usize] * scale;
                    let hi = E2M1_LUT[(packed >> 4) as usize] * scale;
                    out.push(f32_to_f16_bits_clamped(lo));
                    out.push(f32_to_f16_bits_clamped(hi));
                }
            }
        }
        other => {
            return Err(Sm75Error::Loader(format!(
                "unsupported weight dtype {:?} for '{weight_name}'",
                other
            )));
        }
    }
    Ok((out, rows, out_cols))
}

/// Slice row ranges preserving raw checkpoint BF16/FP16 bits for direct online INT8 quantization
/// (delegates F32/FP8/NVFP4 dense checkpoints to `decode_linear_row_ranges_f16`).
fn decode_linear_row_ranges_host(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
    row_ranges: &[(usize, usize)],
) -> Result<(SlicedWeightHost, usize, usize)> {
    let (raw, meta) = inspector.read_tensor_bytes(weight_name)?;
    if meta.shape.len() < 2 {
        return Err(Sm75Error::Loader(format!(
            "tensor '{weight_name}' expected >=2D, got {:?}",
            meta.shape
        )));
    }
    match meta.dtype {
        SafeDType::BF16 | SafeDType::F16 => {
            let total_rows = meta.shape[0];
            let packed_cols: usize = meta.shape[1..].iter().product();
            let out_rows: usize = row_ranges.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
            for &(s, e) in row_ranges {
                if s > e || e > total_rows {
                    return Err(Sm75Error::Loader(format!(
                        "row slice [{s}..{e}] out of bounds for '{weight_name}' rows={total_rows}"
                    )));
                }
            }
            let mut out = Vec::with_capacity(out_rows * packed_cols);
            for &(s, e) in row_ranges {
                let bytes = &raw[s * packed_cols * 2..e * packed_cols * 2];
                for chunk in bytes.chunks_exact(2) {
                    out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
            let host = if meta.dtype == SafeDType::BF16 {
                SlicedWeightHost::Bf16(out)
            } else {
                SlicedWeightHost::Fp16(out)
            };
            Ok((host, out_rows, packed_cols))
        }
        SafeDType::F32 => {
            let total_rows = meta.shape[0];
            let packed_cols: usize = meta.shape[1..].iter().product();
            let out_rows: usize = row_ranges.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
            for &(s, e) in row_ranges {
                if s > e || e > total_rows {
                    return Err(Sm75Error::Loader(format!(
                        "row slice [{s}..{e}] out of bounds for '{weight_name}' rows={total_rows}"
                    )));
                }
            }
            let mut out = Vec::with_capacity(out_rows * packed_cols);
            for &(s, e) in row_ranges {
                let bytes = &raw[s * packed_cols * 4..e * packed_cols * 4];
                for chunk in bytes.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            Ok((SlicedWeightHost::Fp32(out), out_rows, packed_cols))
        }
        SafeDType::F8E4M3 => {
            // F01: Direct FP8 -> FP32 sliced decode avoiding intermediate FP16 clamping.
            let total_rows = meta.shape[0];
            let packed_cols: usize = meta.shape[1..].iter().product();
            let out_rows: usize = row_ranges.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
            for &(s, e) in row_ranges {
                if s > e || e > total_rows {
                    return Err(Sm75Error::Loader(format!(
                        "row slice [{s}..{e}] out of bounds for '{weight_name}' rows={total_rows}"
                    )));
                }
            }
            let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
            let scale_name = [
                format!("{stem}.weight_scale_inv"),
                format!("{stem}.weight_scale"),
                format!("{stem}.scale_inv"),
            ]
            .into_iter()
            .find(|c| inspector.has_tensor(c));
            let (scales, block_n, block_k) = if let Some(ref sn) = scale_name {
                let (s_raw, s_meta) = inspector.read_tensor_bytes(sn)?;
                let scales = decode_scale_bytes_to_f32(&s_raw, s_meta.dtype, weight_name)?;
                let (bn, bk) = resolve_fp8_scale_block_dims(
                    total_rows,
                    packed_cols,
                    &s_meta.shape,
                    scales.len(),
                    (128, 128),
                    weight_name,
                )?;
                (scales, bn, bk)
            } else {
                (vec![1.0f32], total_rows.max(1), packed_cols.max(1))
            };
            let scale_k = packed_cols.div_ceil(block_k);
            let mut out = Vec::with_capacity(out_rows * packed_cols);
            for &(s, e) in row_ranges {
                for r in s..e {
                    let row_off = r * packed_cols;
                    let s_row = (r / block_n) * scale_k;
                    for c in 0..packed_cols {
                        let sv = scales[s_row + (c / block_k)];
                        out.push(fp8_e4m3fn_to_f32(raw[row_off + c]) * sv);
                    }
                }
            }
            Ok((SlicedWeightHost::Fp32(out), out_rows, packed_cols))
        }
        _ => {
            let (vals, r, c) = decode_linear_row_ranges_f16(inspector, weight_name, row_ranges)?;
            Ok((SlicedWeightHost::Fp16(vals), r, c))
        }
    }
}

/// Slice columns `[col_start..col_end)` preserving raw checkpoint BF16/FP16 bits or exact FP32
/// (direct FP8 -> FP32 without intermediate FP16 clamping, F01).
fn decode_linear_cols_host(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
    col_start: usize,
    col_end: usize,
) -> Result<(SlicedWeightHost, usize, usize)> {
    let (raw, meta) = inspector.read_tensor_bytes(weight_name)?;
    if meta.shape.len() != 2 {
        return Err(Sm75Error::Loader(format!(
            "tensor '{weight_name}' expected 2D, got {:?}",
            meta.shape
        )));
    }
    match meta.dtype {
        SafeDType::BF16 | SafeDType::F16 => {
            let rows = meta.shape[0];
            let packed_cols = meta.shape[1];
            if col_start > col_end || col_end > packed_cols {
                return Err(Sm75Error::Loader(format!(
                    "col slice [{col_start}..{col_end}] out of bounds for '{weight_name}' cols={packed_cols}"
                )));
            }
            let out_cols = col_end - col_start;
            let mut out = Vec::with_capacity(rows * out_cols);
            for r in 0..rows {
                let row_off = r * packed_cols * 2;
                let sl = &raw[row_off + col_start * 2..row_off + col_end * 2];
                for chunk in sl.chunks_exact(2) {
                    out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
            let host = if meta.dtype == SafeDType::BF16 {
                SlicedWeightHost::Bf16(out)
            } else {
                SlicedWeightHost::Fp16(out)
            };
            Ok((host, rows, out_cols))
        }
        SafeDType::F32 => {
            let rows = meta.shape[0];
            let packed_cols = meta.shape[1];
            if col_start > col_end || col_end > packed_cols {
                return Err(Sm75Error::Loader(format!(
                    "col slice [{col_start}..{col_end}] out of bounds for '{weight_name}' cols={packed_cols}"
                )));
            }
            let out_cols = col_end - col_start;
            let mut out = Vec::with_capacity(rows * out_cols);
            for r in 0..rows {
                let row_off = r * packed_cols * 4;
                let sl = &raw[row_off + col_start * 4..row_off + col_end * 4];
                for chunk in sl.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            Ok((SlicedWeightHost::Fp32(out), rows, out_cols))
        }
        SafeDType::F8E4M3 => {
            // F01: Direct FP8 -> FP32 column slice avoiding intermediate FP16 clamping.
            let rows = meta.shape[0];
            let packed_cols = meta.shape[1];
            if col_start > col_end || col_end > packed_cols {
                return Err(Sm75Error::Loader(format!(
                    "col slice [{col_start}..{col_end}] out of bounds for '{weight_name}' cols={packed_cols}"
                )));
            }
            let out_cols = col_end - col_start;
            let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
            let scale_name = [
                format!("{stem}.weight_scale_inv"),
                format!("{stem}.weight_scale"),
                format!("{stem}.scale_inv"),
            ]
            .into_iter()
            .find(|c| inspector.has_tensor(c));
            let (scales, block_n, block_k) = if let Some(ref sn) = scale_name {
                let (s_raw, s_meta) = inspector.read_tensor_bytes(sn)?;
                let scales = decode_scale_bytes_to_f32(&s_raw, s_meta.dtype, weight_name)?;
                let (bn, bk) = resolve_fp8_scale_block_dims(
                    rows,
                    packed_cols,
                    &s_meta.shape,
                    scales.len(),
                    (128, 128),
                    weight_name,
                )?;
                (scales, bn, bk)
            } else {
                (vec![1.0f32], rows.max(1), packed_cols.max(1))
            };
            let scale_k = packed_cols.div_ceil(block_k);
            let mut out = Vec::with_capacity(rows * out_cols);
            for r in 0..rows {
                let row_off = r * packed_cols;
                let s_row = (r / block_n) * scale_k;
                for c in col_start..col_end {
                    let sv = scales[s_row + (c / block_k)];
                    out.push(fp8_e4m3fn_to_f32(raw[row_off + c]) * sv);
                }
            }
            Ok((SlicedWeightHost::Fp32(out), rows, out_cols))
        }
        _ => {
            let (vals, r, c) = decode_linear_cols_f16(inspector, weight_name, col_start, col_end)?;
            Ok((SlicedWeightHost::Fp16(vals), r, c))
        }
    }
}

fn upload_bytes(runtime: &Arc<CudaRuntime>, bytes: &[u8]) -> Result<DeviceBuffer> {
    let mut buf = runtime.alloc_device(bytes.len().max(16))?;
    buf.copy_from_host(bytes)?;
    Ok(buf)
}

fn upload_f16(runtime: &Arc<CudaRuntime>, vals: &[u16]) -> Result<DeviceBuffer> {
    upload_bytes(runtime, bytemuck::cast_slice(vals))
}

fn upload_f32(runtime: &Arc<CudaRuntime>, vals: &[f32]) -> Result<DeviceBuffer> {
    upload_bytes(runtime, bytemuck::cast_slice(vals))
}

fn load_full_f16(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    name: &str,
) -> Result<(DeviceBuffer, Vec<usize>)> {
    let meta = inspector
        .tensor_meta(name)
        .ok_or_else(|| Sm75Error::Loader(format!("missing tensor '{name}' in checkpoint")))?;
    if meta.shape.len() == 1 {
        let (vals, shape) = inspector.read_tensor_as_f16(name)?;
        return Ok((upload_f16(runtime, &vals)?, shape));
    }
    let rows = meta.shape[0];
    let (vals, out_r, out_c) = decode_linear_row_ranges_f16(inspector, name, &[(0, rows)])?;
    Ok((upload_f16(runtime, &vals)?, vec![out_r, out_c]))
}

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
    token_offset: i32,
    slab_slot: usize,
    dma_done_ev: Option<CudaEvent>,
}

/// Bounded single-allocation GPU Pool3 checkpoint bank + lazy-pinned `HostStateSlab` L2 spill cache
/// (`0 B` pinned at startup, 512–1024 lazy pinned slots, async Event DMA with ZERO per-slot
/// `stream.synchronize()`).
///
/// Exact worst-case VRAM (`bytes_for_slots(max_slots)`) is pre-deducted from `kv_budget_bytes`
/// BEFORE KV pool allocation, and `ensure_slot` allocates the fixed `max_slots` bank ONCE with
/// strict `ckpt_slot < max_slots` enforcement (ZERO runtime reallocation / double-buffering OOM).
/// Message sent to the background Pool 3 checkpoint disk writer thread.
enum Pool3DiskMsg {
    Save {
        key: u64,
        token_offset: i32,
        payload: Arc<[u8]>,
    },
    /// Drain all queued writes and reply with the number of disk write errors since the last flush.
    Flush(std::sync::mpsc::Sender<u64>),
}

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
    /// Lazily initialized pinned Host L2 slab (`None` / `0 B` pinned until first spill!).
    host_slab: Option<HostStateSlab>,
    /// Bounded Host-RAM spill index mapping `block_hash` -> `HostStateSlab` slot + DMA event.
    host_spill: HashMap<u64, HostPool3Snapshot>,
    host_spill_lru: VecDeque<u64>,
    max_host_spill_slots: usize,
    /// Optional Tier-3 persistent directory for per-rank Pool 3 GDN/PLE checkpoints.
    disk_dir: Option<std::path::PathBuf>,
    disk_writer_tx: Option<std::sync::mpsc::SyncSender<Pool3DiskMsg>>,
    disk_writer_handle: Option<std::thread::JoinHandle<()>>,
    shared_cache_key: Option<(u64, usize)>,
    shared_cache_max_bytes: u64,
}

struct SharedPool3RankCache {
    entries: HashMap<u64, (u64, i32, Arc<[u8]>)>,
    lru: std::collections::BTreeSet<(u64, u64)>,
    next_gen: u64,
    max_bytes: u64,
    used_bytes: u64,
    ref_count: usize,
}

impl SharedPool3RankCache {
    fn new(max_bytes: u64) -> Self {
        Self {
            entries: HashMap::new(),
            lru: std::collections::BTreeSet::new(),
            next_gen: 1,
            max_bytes,
            used_bytes: 0,
            ref_count: 0,
        }
    }

    fn bump_gen(&mut self) -> u64 {
        let g = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1);
        g
    }

    fn put(&mut self, key: u64, token_offset: i32, payload: Arc<[u8]>) {
        if self.max_bytes == 0 || payload.len() as u64 > self.max_bytes {
            return;
        }
        let len = payload.len() as u64;
        if let Some((old_gen, _, prev)) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(prev.len() as u64);
            self.lru.remove(&(old_gen, key));
        }
        while self.used_bytes.saturating_add(len) > self.max_bytes {
            let Some((_, oldest)) = self.lru.pop_first() else {
                break;
            };
            if let Some((_, _, old_val)) = self.entries.remove(&oldest) {
                self.used_bytes = self.used_bytes.saturating_sub(old_val.len() as u64);
            }
        }
        let gen = self.bump_gen();
        self.used_bytes = self.used_bytes.saturating_add(len);
        self.entries.insert(key, (gen, token_offset, payload));
        self.lru.insert((gen, key));
    }

    fn get(&mut self, key: u64, expected_len: usize) -> Option<(i32, Arc<[u8]>)> {
        let (old_gen, tok_off, payload) = {
            let (old_gen, tok_off, payload) = self.entries.get(&key)?;
            if payload.len() != expected_len {
                return None;
            }
            (*old_gen, *tok_off, Arc::clone(payload))
        };
        self.lru.remove(&(old_gen, key));
        let new_gen = self.bump_gen();
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.0 = new_gen;
        }
        self.lru.insert((new_gen, key));
        Some((tok_off, payload))
    }

    #[cfg(test)]
    fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.used_bytes = 0;
    }
}

fn shared_pool3_registry() -> &'static std::sync::Mutex<HashMap<(u64, usize), SharedPool3RankCache>>
{
    static REG: std::sync::OnceLock<
        std::sync::Mutex<HashMap<(u64, usize), SharedPool3RankCache>>,
    > = std::sync::OnceLock::new();
    REG.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

fn retain_shared_pool3_cache_ref(key: (u64, usize), max_bytes: u64) {
    if let Ok(mut reg) = shared_pool3_registry().lock() {
        let cache = reg
            .entry(key)
            .or_insert_with(|| SharedPool3RankCache::new(max_bytes));
        cache.max_bytes = max_bytes;
        cache.ref_count = cache.ref_count.saturating_add(1);
    }
}

fn release_shared_pool3_cache_ref(key: (u64, usize)) {
    if let Ok(mut reg) = shared_pool3_registry().lock() {
        if let Some(cache) = reg.get_mut(&key) {
            cache.ref_count = cache.ref_count.saturating_sub(1);
            if cache.ref_count == 0 {
                reg.remove(&key);
            }
        }
    }
}

#[allow(dead_code)]
fn clear_shared_pool3_cache_for_key(key: (u64, usize)) {
    if let Ok(mut reg) = shared_pool3_registry().lock() {
        reg.remove(&key);
    }
}

fn shared_pool3_budget_bytes_per_rank(tp: usize) -> u64 {
    let total_gib = std::env::var("SM75_POOL3_SHARED_RAM_GIB")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(4.0);
    let total_bytes = (total_gib * 1024.0 * 1024.0 * 1024.0) as u64;
    total_bytes / (tp.max(1) as u64)
}

const POOL3_DISK_MAGIC: &[u8; 8] = b"SM75P3V2";
const POOL3_DISK_HEADER_BYTES: usize = 24;
const POOL3_WRITER_QUEUE_CAP: usize = 16;

#[inline]
fn pool3_crc32(bytes: &[u8]) -> u32 {
    sm75_kvcache::disk_offload::crc32_ieee(bytes)
}

fn pool3_namespace_hash(
    model_path: &str,
    arch: sm75_core::ModelArch,
    kv_dtype: KvCacheDType,
    tp: usize,
    dcp: usize,
    num_gdn_layers: usize,
    device_id: i32,
) -> u64 {
    let key = format!(
        "model={model_path}|arch={arch:?}|kv={kv_dtype:?}|tp={tp}|dcp={dcp}|gdn={num_gdn_layers}|dev={device_id}"
    );
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in key.as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn prune_pool3_disk_dir(dir: &std::path::Path, max_bytes: u64) {
    if max_bytes == 0 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(std::time::SystemTime, u64, std::path::PathBuf)> = Vec::new();
    let mut total: u64 = 0;
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("p3") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let len = meta.len();
        let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
        total = total.saturating_add(len);
        files.push((mtime, len, path));
    }
    if total <= max_bytes {
        return;
    }
    files.sort_by_key(|(mtime, _, _)| *mtime);
    for (_, len, path) in files {
        if total <= max_bytes {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(len);
        }
    }
}

fn save_pool3_snapshot_file(
    dir: &std::path::Path,
    key: u64,
    token_offset: i32,
    bytes: &[u8],
    max_dir_bytes: u64,
) -> std::io::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);
    std::fs::create_dir_all(dir)?;
    let path = dir.join(format!("{key:016x}.p3"));
    let expected_total_len = (POOL3_DISK_HEADER_BYTES + bytes.len()) as u64;
    // Content-addressed checkpoints are immutable; skip rewriting & fsyncing if already present.
    if let Ok(meta) = std::fs::metadata(&path) {
        if meta.len() == expected_total_len {
            return Ok(());
        }
    }
    let tmp_id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(
        "{key:016x}.p3.tmp.{}.{tmp_id}",
        std::process::id()
    ));
    let crc = pool3_crc32(bytes);
    let mut header = [0u8; POOL3_DISK_HEADER_BYTES];
    header[0..8].copy_from_slice(POOL3_DISK_MAGIC);
    header[8..12].copy_from_slice(&token_offset.to_le_bytes());
    header[12..16].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
    header[16..20].copy_from_slice(&crc.to_le_bytes());
    let write_res: std::io::Result<()> = (|| {
        {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(&header)?;
            f.write_all(bytes)?;
            f.sync_data()?;
        }
        std::fs::rename(&tmp, &path)?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    prune_pool3_disk_dir(dir, max_dir_bytes);
    Ok(())
}

fn load_pool3_snapshot_file(
    dir: &std::path::Path,
    key: u64,
    expected_bytes: usize,
) -> Option<(i32, Vec<u8>)> {
    let path = dir.join(format!("{key:016x}.p3"));
    let raw = std::fs::read(&path).ok()?;
    if raw.len() < POOL3_DISK_HEADER_BYTES || &raw[0..8] != POOL3_DISK_MAGIC {
        return None;
    }
    let token_offset = i32::from_le_bytes(raw[8..12].try_into().ok()?);
    let len = u32::from_le_bytes(raw[12..16].try_into().ok()?) as usize;
    let stored_crc = u32::from_le_bytes(raw[16..20].try_into().ok()?);
    if len != expected_bytes || raw.len() != POOL3_DISK_HEADER_BYTES + len {
        return None;
    }
    let payload = &raw[POOL3_DISK_HEADER_BYTES..];
    if pool3_crc32(payload) != stored_crc {
        tracing::warn!(key, path = %path.display(), "Pool3 checkpoint CRC32 mismatch; dropping corrupt file");
        let _ = std::fs::remove_file(&path);
        return None;
    }
    Some((token_offset, payload.to_vec()))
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
            host_slab: None,
            host_spill: HashMap::new(),
            host_spill_lru: VecDeque::new(),
            max_host_spill_slots,
            disk_dir: None,
            disk_writer_tx: None,
            disk_writer_handle: None,
            shared_cache_key: None,
            shared_cache_max_bytes: 0,
        }
    }

    fn set_shared_cache_key(&mut self, ns: u64, rank: usize, max_bytes: u64) {
        let new_key = (ns, rank);
        if let Some(old_key) = self.shared_cache_key.replace(new_key) {
            if old_key != new_key {
                release_shared_pool3_cache_ref(old_key);
                retain_shared_pool3_cache_ref(new_key, max_bytes);
            } else if let Ok(mut reg) = shared_pool3_registry().lock() {
                if let Some(cache) = reg.get_mut(&new_key) {
                    cache.max_bytes = max_bytes;
                }
            }
        } else {
            retain_shared_pool3_cache_ref(new_key, max_bytes);
        }
        self.shared_cache_max_bytes = max_bytes;
    }

    fn set_disk_dir(&mut self, dir: Option<std::path::PathBuf>) {
        // Stop any previous writer thread cleanly before switching directories.
        drop(self.disk_writer_tx.take());
        if let Some(handle) = self.disk_writer_handle.take() {
            let _ = handle.join();
        }
        self.disk_dir = dir.clone();
        if let Some(target_dir) = dir {
            let max_p3_bytes = std::env::var("SM75_POOL3_DISK_GIB")
                .ok()
                .and_then(|s| s.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .map(|g| (g * 1024.0 * 1024.0 * 1024.0) as u64)
                .unwrap_or(2 * 1024 * 1024 * 1024);
            let (tx, rx) =
                std::sync::mpsc::sync_channel::<Pool3DiskMsg>(POOL3_WRITER_QUEUE_CAP);
            match std::thread::Builder::new()
                .name("sm75-p3-writer".to_string())
                .spawn(move || {
                    let mut write_errors_since_flush: u64 = 0;
                    while let Ok(msg) = rx.recv() {
                        match msg {
                            Pool3DiskMsg::Save {
                                key,
                                token_offset: tok_off,
                                payload,
                            } => {
                                if let Err(err) = save_pool3_snapshot_file(
                                    &target_dir,
                                    key,
                                    tok_off,
                                    &payload,
                                    max_p3_bytes,
                                ) {
                                    write_errors_since_flush =
                                        write_errors_since_flush.saturating_add(1);
                                    tracing::error!(
                                        key,
                                        dir = %target_dir.display(),
                                        error = %err,
                                        "Pool3 async disk checkpoint save failed"
                                    );
                                }
                            }
                            Pool3DiskMsg::Flush(ack) => {
                                let _ = ack.send(write_errors_since_flush);
                                write_errors_since_flush = 0;
                            }
                        }
                    }
                }) {
                Ok(handle) => {
                    self.disk_writer_tx = Some(tx);
                    self.disk_writer_handle = Some(handle);
                }
                Err(err) => {
                    tracing::warn!(error = %err, "failed to spawn Pool3 writer thread");
                }
            }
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

    fn touch_host_lru(&mut self, key: u64) {
        if let Some(pos) = self.host_spill_lru.iter().position(|&k| k == key) {
            self.host_spill_lru.remove(pos);
        }
        self.host_spill_lru.push_back(key);
    }

    fn ensure_host_slab(&mut self, runtime: &Arc<CudaRuntime>) -> Result<Option<()>> {
        if self.max_host_spill_slots == 0 {
            return Ok(None);
        }
        let slot_bytes = self.host_slab_slot_bytes();
        if slot_bytes == 0 {
            return Ok(None);
        }
        if self.host_slab.is_none() {
            let slab = HostStateSlab::new(runtime, slot_bytes, self.max_host_spill_slots)?;
            self.host_slab = Some(slab);
        }
        Ok(Some(()))
    }

    fn acquire_slab_slot_for_key(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        key: u64,
    ) -> Result<Option<usize>> {
        if self.ensure_host_slab(runtime)?.is_none() {
            return Ok(None);
        }
        if let Some(existing) = self.host_spill.remove(&key) {
            if let Some(ev) = existing.dma_done_ev {
                ev.synchronize()?;
            }
            return Ok(Some(existing.slab_slot));
        }
        while self.host_spill.len() >= self.max_host_spill_slots {
            if let Some(old_key) = self.host_spill_lru.pop_front() {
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
        self.spill_slot_to_host_inner(runtime, stream, block_hash, ckpt_slot, false)
    }

    fn spill_slot_to_host_inner(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: Option<u64>,
        ckpt_slot: usize,
        blocking_disk: bool,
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
            if let Some(slab_slot) = self.acquire_slab_slot_for_key(runtime, spill_key)? {
                let base_addr = self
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
                    if let Some(ref mut slab) = self.host_slab {
                        slab.free_slot(slab_slot);
                    }
                    return Err(err);
                }
                let ev = runtime.create_event()?;
                ev.record(stream)?;
                let total_b = self.host_slab_slot_bytes();
                let publish_shared = self.shared_cache_key.is_some()
                    && self.shared_cache_max_bytes > 0
                    && (total_b as u64) <= self.shared_cache_max_bytes;
                let publish_disk = self.disk_writer_tx.is_some();
                if publish_shared || publish_disk {
                    if let Err(err) = ev.synchronize() {
                        if let Some(ref mut slab) = self.host_slab {
                            slab.free_slot(slab_slot);
                        }
                        return Err(err);
                    }
                    let payload: Arc<[u8]> = Arc::from(unsafe {
                        std::slice::from_raw_parts(base_addr as *const u8, total_b)
                    });
                    if publish_shared {
                        if let Some(cache_key) = self.shared_cache_key {
                            if let Ok(mut reg) = shared_pool3_registry().lock() {
                                let cache = reg.entry(cache_key).or_insert_with(|| {
                                    SharedPool3RankCache::new(self.shared_cache_max_bytes)
                                });
                                cache.put(spill_key, token_offset, Arc::clone(&payload));
                            }
                        }
                    }
                    if let Some(ref tx) = self.disk_writer_tx {
                        let msg = Pool3DiskMsg::Save {
                            key: spill_key,
                            token_offset,
                            payload,
                        };
                        if blocking_disk {
                            if tx.send(msg).is_err() {
                                tracing::error!(key = spill_key, "Pool3 disk writer channel closed during drain");
                                if let Some(ref mut slab) = self.host_slab {
                                    slab.free_slot(slab_slot);
                                }
                                return Err(Sm75Error::Internal(format!(
                                    "Pool3 disk writer channel closed during drain for key {spill_key}"
                                )));
                            }
                        } else if tx.try_send(msg).is_err() {
                            tracing::debug!(key = spill_key, "Pool3 disk writer queue full; dropping checkpoint spill");
                        }
                    }
                }
                self.host_spill.insert(
                    spill_key,
                    HostPool3Snapshot {
                        token_offset,
                        slab_slot,
                        dma_done_ev: Some(ev),
                    },
                );
                self.touch_host_lru(spill_key);
            }
        }
        self.evict(ckpt_slot);
        Ok(true)
    }

    /// Spill all active GPU-resident checkpoint slots that carry a real (non-zero,
    /// non-fallback) `block_hash` to host RAM, shared cache, and async disk writer,
    /// then flush the Pool 3 disk writer thread and propagate any errors.
    fn drain_all_active_slots(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
    ) -> Result<usize> {
        let mut spilled = 0usize;
        let mut failed_slots = 0usize;
        let mut first_error: Option<String> = None;
        let active: Vec<(usize, u64)> = self
            .committed_offset
            .iter()
            .enumerate()
            .filter_map(|(slot, off)| {
                (*off)?;
                let hash = self.gpu_slot_hashes.get(slot).copied().flatten()?;
                if hash == 0 || hash == Self::fallback_slot_key(slot) {
                    return None;
                }
                Some((slot, hash))
            })
            .collect();
        for (slot, hash) in active {
            match self.spill_slot_to_host_inner(runtime, stream, Some(hash), slot, true) {
                Ok(true) => spilled += 1,
                Ok(false) => {}
                Err(err) => {
                    failed_slots += 1;
                    if first_error.is_none() {
                        first_error = Some(format!("slot {slot} (hash {hash}): {err}"));
                    }
                    tracing::error!(
                        slot,
                        block_hash = hash,
                        error = %err,
                        "Pool3 checkpoint drain failed for GPU slot"
                    );
                }
            }
        }
        let mut disk_flush_error: Option<String> = None;
        if let Some(ref tx) = self.disk_writer_tx {
            let (ack_tx, ack_rx) = std::sync::mpsc::channel();
            if tx.send(Pool3DiskMsg::Flush(ack_tx)).is_err() {
                disk_flush_error = Some("Pool3 disk writer channel closed during flush".to_string());
            } else {
                match ack_rx.recv_timeout(std::time::Duration::from_secs(10)) {
                    Ok(0) => {}
                    Ok(errs) => {
                        disk_flush_error = Some(format!(
                            "Pool3 disk writer reported {errs} write error(s) during drain"
                        ));
                    }
                    Err(err) => {
                        disk_flush_error = Some(format!("Pool3 disk flush timed out: {err}"));
                    }
                }
            }
        }
        if failed_slots > 0 || disk_flush_error.is_some() {
            let mut parts = Vec::new();
            if failed_slots > 0 {
                parts.push(format!(
                    "{failed_slots} slot(s) failed (first: {})",
                    first_error.as_deref().unwrap_or("unknown")
                ));
            }
            if let Some(derr) = disk_flush_error {
                parts.push(derr);
            }
            return Err(Sm75Error::Internal(format!(
                "Pool3 drain incomplete: {}",
                parts.join("; ")
            )));
        }
        Ok(spilled)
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
        let (token_offset, slab_slot) = match self
            .host_spill
            .get(&key)
            .map(|s| (s.token_offset, s.slab_slot))
        {
            Some(hit) => hit,
            None => {
                let expected = self.host_slab_slot_bytes();
                enum RestoredPool3Bytes {
                    Shared(Arc<[u8]>),
                    Disk(Vec<u8>),
                }
                impl RestoredPool3Bytes {
                    fn as_slice(&self) -> &[u8] {
                        match self {
                            Self::Shared(arc) => arc.as_ref(),
                            Self::Disk(vec) => vec.as_slice(),
                        }
                    }
                }
                let found = self
                    .shared_cache_key
                    .and_then(|cache_key| {
                        shared_pool3_registry()
                            .lock()
                            .ok()?
                            .get_mut(&cache_key)
                            .and_then(|c| c.get(key, expected))
                    })
                    .map(|(off, arc)| (off, RestoredPool3Bytes::Shared(arc)))
                    .or_else(|| {
                        let disk_dir = self.disk_dir.as_ref()?;
                        load_pool3_snapshot_file(disk_dir, key, expected)
                            .map(|(off, bytes)| (off, RestoredPool3Bytes::Disk(bytes)))
                    });
                let Some((disk_tok_off, disk_bytes)) = found else {
                    return Ok(false);
                };
                let Some(slab_slot) = self.acquire_slab_slot_for_key(runtime, key)? else {
                    return Ok(false);
                };
                let base_addr = self
                    .host_slab
                    .as_ref()
                    .and_then(|s| s.slot_host_ptr_addr(slab_slot))
                    .ok_or_else(|| {
                        Sm75Error::Internal(format!(
                            "HostStateSlab missing pinned pointer for disk restore slot {slab_slot}"
                        ))
                    })?;
                unsafe {
                    let dst = std::slice::from_raw_parts_mut(base_addr as *mut u8, expected);
                    dst.copy_from_slice(disk_bytes.as_slice());
                }
                self.host_spill.insert(
                    key,
                    HostPool3Snapshot {
                        token_offset: disk_tok_off,
                        slab_slot,
                        dma_done_ev: None,
                    },
                );
                self.touch_host_lru(key);
                (disk_tok_off, slab_slot)
            }
        };
        self.ensure_slot(runtime, stream, ckpt_slot)?;
        if let Some(entry) = self.host_spill.get(&key) {
            if let Some(ref ev) = entry.dma_done_ev {
                stream.wait_event(ev)?;
            }
        }
        let base_addr = self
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
        if let Some(entry) = self.host_spill.get_mut(&key) {
            entry.dma_done_ev = Some(ev);
        }
        self.mark_committed_with_hash(ckpt_slot, token_offset, Some(key));
        self.touch_host_lru(key);
        Ok(true)
    }
}

impl Drop for Pool3GpuCheckpointBank {
    fn drop(&mut self) {
        drop(self.disk_writer_tx.take());
        if let Some(handle) = self.disk_writer_handle.take() {
            let _ = handle.join();
        }
        if let Some(cache_key) = self.shared_cache_key.take() {
            release_shared_pool3_cache_ref(cache_key);
        }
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
    idx_dim: usize,
}

/// Fixed 16-byte-aligned byte offsets inside the single contiguous pinned `h_ver_meta_slab` /
/// `d_ver_meta_slab` (consolidates 13 scattered decode/verify H2D transfers into 1 `memcpy_h2d_async`!).
#[derive(Clone, Copy)]
struct VerMetaSlabOffsets {
    off_token_ids: usize,
    off_positions: usize,
    off_positions_i64: usize,
    off_slot_mapping: usize,
    off_dcp_slot_mapping: usize,
    off_cu_seqlens: usize,
    off_state_indices: usize,
    off_prev_accepted_slots: usize,
    off_token_to_req: usize,
    off_token_vis_lens: usize,
    off_visible_blocks: usize,
    off_penalty_lens: usize,
    off_rep_penalties: usize,
    greedy_upload_bytes: usize,
    total_bytes: usize,
}

impl VerMetaSlabOffsets {
    const fn compute() -> Self {
        const fn align16(x: usize) -> usize {
            (x + 15) & !15
        }
        let t_i32 = MAX_DECODE_GRAPH_TOKENS * 4;
        let t_i64 = MAX_DECODE_GRAPH_TOKENS * 8;
        let s_i32 = MAX_DECODE_GRAPH_SEQS * 4;
        let cu_i32 = (MAX_DECODE_GRAPH_SEQS + 1) * 4;
        let mut off = 0usize;
        let off_token_ids = off;
        off = align16(off + t_i32);
        let off_positions = off;
        off = align16(off + t_i32);
        let off_positions_i64 = off;
        off = align16(off + t_i64);
        let off_slot_mapping = off;
        off = align16(off + t_i64);
        let off_dcp_slot_mapping = off;
        off = align16(off + t_i64);
        let off_cu_seqlens = off;
        off = align16(off + cu_i32);
        let off_state_indices = off;
        off = align16(off + s_i32);
        let off_prev_accepted_slots = off;
        off = align16(off + s_i32);
        let off_token_to_req = off;
        off = align16(off + t_i32);
        let off_token_vis_lens = off;
        off = align16(off + t_i32);
        let off_visible_blocks = off;
        off = align16(off + t_i32);
        let greedy_upload_bytes = off;
        let off_penalty_lens = off;
        off = align16(off + t_i32);
        let off_rep_penalties = off;
        off = align16(off + t_i32);
        Self {
            off_token_ids,
            off_positions,
            off_positions_i64,
            off_slot_mapping,
            off_dcp_slot_mapping,
            off_cu_seqlens,
            off_state_indices,
            off_prev_accepted_slots,
            off_token_to_req,
            off_token_vis_lens,
            off_visible_blocks,
            off_penalty_lens,
            off_rep_penalties,
            greedy_upload_bytes,
            total_bytes: off,
        }
    }
}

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

const PROF_CATS: usize = 9;
const PROF_EMBED_PLE: usize = 0;
const PROF_HC: usize = 1;
const PROF_GDN: usize = 2;
const PROF_QSA_PROJ_IDX: usize = 3;
const PROF_QSA_ATTN_DCP: usize = 4;
const PROF_MOE_ROUTED: usize = 5;
const PROF_MOE_SHARED: usize = 6;
const PROF_COMM_AR: usize = 7;
const PROF_LM_HEAD: usize = 8;

/// Zero-overhead-when-disabled CUDA Event layer profiler (`--profile-layers` / `SM75_PROFILE_LAYERS=1`).
struct LayerProfiler {
    disable_graph: bool,
    eager_decode_done: bool,
    decode_step_counter: u64,
    prefill_step_counter: u64,
    events: Vec<CudaEvent>,
    spans: Vec<(usize, usize, usize)>, // (start_ev_idx, end_ev_idx, category)
    cursor: usize,
    step_start_ev: CudaEvent,
    step_end_ev: CudaEvent,
    graph_start_ev: CudaEvent,
    graph_end_ev: CudaEvent,
    last_ple_ms: f64,
    last_h2d_ms: f64,
}

impl LayerProfiler {
    fn new(runtime: &Arc<CudaRuntime>, disable_graph: bool) -> Result<Self> {
        let initial_cap = 900usize;
        let mut events = Vec::with_capacity(initial_cap);
        for _ in 0..initial_cap {
            events.push(runtime.create_timing_event()?);
        }
        Ok(Self {
            disable_graph,
            eager_decode_done: false,
            decode_step_counter: 0,
            prefill_step_counter: 0,
            events,
            spans: Vec::with_capacity(initial_cap / 2),
            cursor: 0,
            step_start_ev: runtime.create_timing_event()?,
            step_end_ev: runtime.create_timing_event()?,
            graph_start_ev: runtime.create_timing_event()?,
            graph_end_ev: runtime.create_timing_event()?,
            last_ple_ms: 0.0,
            last_h2d_ms: 0.0,
        })
    }

    #[inline]
    fn reset_step(&mut self) {
        self.spans.clear();
        self.cursor = 0;
    }

    #[inline]
    fn alloc_and_record(&mut self, runtime: &Arc<CudaRuntime>, stream: &CudaStream) -> Result<usize> {
        let idx = self.cursor;
        if idx >= self.events.len() {
            self.events.push(runtime.create_timing_event()?);
        }
        self.events[idx].record(stream)?;
        self.cursor = idx + 1;
        Ok(idx)
    }

    #[inline]
    fn begin(&mut self, runtime: &Arc<CudaRuntime>, stream: &CudaStream) -> Result<usize> {
        self.alloc_and_record(runtime, stream)
    }

    #[inline]
    fn end(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        start_idx: usize,
        cat: usize,
    ) -> Result<()> {
        let end_idx = self.alloc_and_record(runtime, stream)?;
        self.spans.push((start_idx, end_idx, cat));
        Ok(())
    }

    fn summarize_and_log(
        &mut self,
        rank: usize,
        mode: &str,
        num_seqs: usize,
        total_tokens: usize,
        max_vis: i32,
        is_prefill: bool,
    ) -> Result<()> {
        let step_num = if is_prefill {
            self.prefill_step_counter += 1;
            self.prefill_step_counter
        } else {
            self.decode_step_counter += 1;
            self.decode_step_counter
        };
        if rank != 0 {
            return Ok(());
        }
        if !is_prefill && step_num > 1 && (step_num % 32) != 0 {
            return Ok(());
        }
        let total_ms = self
            .step_end_ev
            .elapsed_ms_since(&self.step_start_ev)
            .unwrap_or(0.0)
            .max(1e-6);
        let mut cat_ms = [0.0f64; PROF_CATS];
        for &(s_idx, e_idx, cat) in &self.spans {
            if cat < PROF_CATS {
                if let Ok(dt) = self.events[e_idx].elapsed_ms_since(&self.events[s_idx]) {
                    cat_ms[cat] += dt.max(0.0) as f64;
                }
            }
        }
        let tot = total_ms as f64;
        let pct = |v: f64| 100.0 * v / tot;
        tracing::info!(
            "[profile-layers] mode={} step={} seqs={} toks={} max_vis={} total={:.3}ms | \
             embed_ple={:.3}ms({:.1}%) hc={:.3}ms({:.1}%) gdn_proj_and_core={:.3}ms({:.1}%) \
             qsa_proj_and_indexer={:.3}ms({:.1}%) qsa_attn_and_dcp={:.3}ms({:.1}%) \
             moe_routed={:.3}ms({:.1}%) moe_shared={:.3}ms({:.1}%) comm_ar={:.3}ms({:.1}%) \
             lm_head_and_sample={:.3}ms({:.1}%)",
            mode,
            step_num,
            num_seqs,
            total_tokens,
            max_vis,
            tot,
            cat_ms[PROF_EMBED_PLE],
            pct(cat_ms[PROF_EMBED_PLE]),
            cat_ms[PROF_HC],
            pct(cat_ms[PROF_HC]),
            cat_ms[PROF_GDN],
            pct(cat_ms[PROF_GDN]),
            cat_ms[PROF_QSA_PROJ_IDX],
            pct(cat_ms[PROF_QSA_PROJ_IDX]),
            cat_ms[PROF_QSA_ATTN_DCP],
            pct(cat_ms[PROF_QSA_ATTN_DCP]),
            cat_ms[PROF_MOE_ROUTED],
            pct(cat_ms[PROF_MOE_ROUTED]),
            cat_ms[PROF_MOE_SHARED],
            pct(cat_ms[PROF_MOE_SHARED]),
            cat_ms[PROF_COMM_AR],
            pct(cat_ms[PROF_COMM_AR]),
            cat_ms[PROF_LM_HEAD],
            pct(cat_ms[PROF_LM_HEAD]),
        );
        Ok(())
    }

    fn log_graph_replay(
        &mut self,
        rank: usize,
        num_seqs: usize,
        total_tokens: usize,
        max_vis: i32,
        finalize_ms: f64,
    ) {
        self.decode_step_counter += 1;
        let step_num = self.decode_step_counter;
        if rank != 0 || (step_num % 32) != 0 {
            return;
        }
        let graph_gpu_ms = self
            .graph_end_ev
            .elapsed_ms_since(&self.graph_start_ev)
            .unwrap_or(0.0) as f64;
        let host_ms = self.last_ple_ms + self.last_h2d_ms + finalize_ms;
        tracing::info!(
            "[profile-layers] mode=decode_graph step={} seqs={} toks={} max_vis={} total={:.3}ms | \
             ple_ms={:.3} h2d_ms={:.3} graph_gpu_ms={:.3} finalize_ms={:.3} host_ms={:.3} \
             (set SM75_PROFILE_DISABLE_GRAPH=1 for per-step eager category breakdown)",
            step_num,
            num_seqs,
            total_tokens,
            max_vis,
            graph_gpu_ms + host_ms,
            self.last_ple_ms,
            self.last_h2d_ms,
            graph_gpu_ms,
            finalize_ms,
            host_ms,
        );
    }
}

#[inline]
fn prof_begin_opt(
    profiler: &mut Option<LayerProfiler>,
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    active: bool,
) -> Result<usize> {
    if !active {
        return Ok(usize::MAX);
    }
    if let Some(ref mut p) = profiler {
        return p.begin(runtime, stream);
    }
    Ok(usize::MAX)
}

#[inline]
fn prof_end_opt(
    profiler: &mut Option<LayerProfiler>,
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    active: bool,
    start_idx: usize,
    cat: usize,
) -> Result<()> {
    if !active || start_idx == usize::MAX {
        return Ok(());
    }
    if let Some(ref mut p) = profiler {
        return p.end(runtime, stream, start_idx, cat);
    }
    Ok(())
}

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
struct EagerPinnedStaging {
    meta_buf: PinnedBuffer,
    ple_buf: PinnedBuffer,
    done_event: CudaEvent,
    in_flight: bool,
}

impl EagerPinnedStaging {
    fn new(runtime: &Arc<CudaRuntime>, max_bt: usize) -> Result<Self> {
        let init_meta = (max_bt.saturating_mul(128))
            .max(1024 * 1024)
            .next_power_of_two();
        let init_ple = (max_bt.saturating_mul(QWEN4_HIDDEN_SIZE * 2))
            .max(16 * 1024 * 1024)
            .next_power_of_two();
        Ok(Self {
            meta_buf: PinnedBuffer::new(Arc::clone(runtime), init_meta)?,
            ple_buf: PinnedBuffer::new(Arc::clone(runtime), init_ple)?,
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

    fn ensure_meta_cap(&mut self, runtime: &Arc<CudaRuntime>, bytes: usize) -> Result<()> {
        if self.meta_buf.len() < bytes {
            self.wait_ready()?;
            let new_len = bytes.next_power_of_two().max(1024 * 1024);
            self.meta_buf = PinnedBuffer::new(Arc::clone(runtime), new_len)?;
        }
        Ok(())
    }

    fn ensure_ple_cap(&mut self, runtime: &Arc<CudaRuntime>, bytes: usize) -> Result<()> {
        if self.ple_buf.len() < bytes {
            self.wait_ready()?;
            let new_len = bytes.next_power_of_two().max(16 * 1024 * 1024);
            self.ple_buf = PinnedBuffer::new(Arc::clone(runtime), new_len)?;
        }
        Ok(())
    }

    fn record_in_flight(&mut self, stream: &CudaStream) -> Result<()> {
        self.done_event.record(stream)?;
        self.in_flight = true;
        Ok(())
    }
}

/// Execution slice selector for `run_transformer_gpu` enabling Zero-Bubble Split-Verify L0 / L1..39
/// with zero duplication of the 40-layer transformer loop.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TransformerStage {
    Full,
    EmbedAndLayer0,
    Layers1ToEnd,
}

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
    // Runtime handles
    runtime: Arc<CudaRuntime>,
    aot: Arc<Sm75AotLibrary>,
    stream: CudaStream,
    /// Dedicated DMA overlap stream for PLE H2D during L0 & Verify D2H during async `ctx_kv_graph`.
    copy_stream: CudaStream,
    ple_ready_ev: CudaEvent,
    verify_done_ev: CudaEvent,
    cublas: Arc<Mutex<CublasHandle>>,
    arena: StaticArena,
    nccl_comm: Option<Mutex<NcclComm>>,
    p2p_buffers: Option<P2pScratchBuffers>,
    dcp_ws: Option<DcpDirectWorkspace>,
    tp_sync: Arc<TpSyncState>,
    ple_table: Option<Arc<RealPleDiskTable>>,
    // GPU weights (SM75 native INT8 Group128 or FP16 for dense, W8A16 default for lm_head, NVFP4 for MoE)
    embed_tokens: DeviceBuffer,    // Vocab-parallel FP16 [vocab_local, 2048] (Category 3 hard lock)
    lm_head_tp: DenseLinearWeight, // Vocab-parallel W8A16 (default) / W8A8 / FP16 [vocab_local, 2048]
    lm_head_qpn4: Option<LmHeadQpn4Shadow>,
    final_hc_mixer: HcBlockWeights,
    ple_weights: Option<PleLayerWeights>,
    layers: Vec<LayerWeights>,
    // Constant GPU helpers + compact static INT8 activation quantization scratch (<= 16.5 MiB/GPU)
    fp8_lut: DeviceBuffer,       // FP16 [256]
    humming_locks: DeviceBuffer, // I32 [65536] zeroed
    d_neg_one_i32: DeviceBuffer, // I32 [128] constant -1 for Skinny MoE INT8 unused tail rows (graph-safe)
    int8_act_scratch: Int8ActScratch,
    gdn_qkvz_split_tbl: FusedSplit2Table,
    qsa_qkv_split_tbl: FusedSplit3Table,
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
    vision_prefix: Option<String>,
    vision_encoder: Mutex<Option<Qwen3VisionTransformer>>,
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
    /// Cached opt-in flag (`SM75_ENABLE_P2P_DMA=1`, default `false` -> auto-NCCL HC-SP).
    enable_p2p_dma: bool,
    /// Cached diagnostic flag (`SM75_DUMP_LAYER_STATS=1`, default `false` -> zero overhead).
    dump_layer_stats: bool,
    // Host-side per-slot tracking (zero alloc on steady-state decode)
    slot_owner: Vec<Option<SeqId>>,
    slot_uploaded_bt_len: Vec<usize>,
    seq_seen_tokens: Vec<HashSet<u32>>,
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
    seq_seen_tokens: &mut [HashSet<u32>],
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

/// Linear FP16 NT dispatch on SM75 (Tesla T10):
/// - `M in 2..=8` with `N > 32`: W2 `§11r` Transposed TC HMMA (`sm75_transposed_tc_gemm_fp16_m2_8`)
///   when available (eliminates cuBLAS small-M tile padding);
/// - `M == 1` (or fallback `M <= 4`, or tiny `N <= 32` with `M <= 8`): custom coop GEMV (`sm75_fp16_gemv_nt`);
/// - `M > 8` (or fallback): cuBLAS Tensor Core GEMM (`cublasGemmEx`, `CUBLAS_COMPUTE_32F` + `TENSOR_OP`).
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn linear_f16_nt(
    cublas: &CublasHandle,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    m: usize,
    n: usize,
    k: usize,
    a: *const c_void,
    b: *const c_void,
    c: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    if (2..=8).contains(&m) && n > 32 && aot.has_transposed_tc_gemm() {
        match aot.transposed_tc_gemm_fp16_m2_8(
            a,
            b,
            c,
            m as i32,
            n as i32,
            k as i32,
            stream.raw(),
        ) {
            Ok(()) => return Ok(()),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {}
            Err(err) => return Err(err),
        }
    }
    if (k % 8) == 0 && (m <= 4 || (m <= 8 && n <= 32)) {
        match aot.fp16_gemv_nt(a, b, c, m as i32, n as i32, k as i32, stream.raw()) {
            Ok(()) => return Ok(()),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {}
            Err(err) => return Err(err),
        }
    }
    cublas.gemm_f16_row_major_nt(m as i32, n as i32, k as i32, 1.0, a, b, 0.0, c)
}

/// Compact static INT8 activation quantization scratch (`q_buf` int8 + `s_buf` fp32) +
/// static FP32 Split-K reduction buffer (`hc_down_partial`, 64 KiB) for 2-kernel fused W8A16 HC decode.
/// Allocated once before KV pool `mem_get_info` (`<= 16.6 MiB/GPU`; `48 B` when FP16 only)
/// so Decode CUDA Graphs (`M <= 64`) and standard Prefill chunks use fixed device addresses.
struct Int8ActScratch {
    q_buf: DeviceBuffer,
    s_buf: DeviceBuffer,
    /// FP32 `[QWEN4_HC_DECODE_SPLIT_K (4), QWEN4_HC_DECODE_PARTIAL_MAX_M (16), QWEN4_HC_LOWRANK (256)]`
    /// = 64 KiB (`16 B` dummy when no HC block is INT8). 100% CUDA Graph safe.
    hc_down_partial: DeviceBuffer,
    cap_elems: usize,
}

impl Int8ActScratch {
    fn allocate(
        runtime: &Arc<CudaRuntime>,
        need_w8a8: bool,
        need_hc_partial: bool,
        max_bt: usize,
    ) -> Result<Self> {
        let hc_partial_bytes = if need_hc_partial {
            QWEN4_HC_DECODE_SPLIT_K * QWEN4_HC_DECODE_PARTIAL_MAX_M * QWEN4_HC_LOWRANK * 4
        } else {
            16
        };
        let hc_down_partial = runtime.alloc_device(hc_partial_bytes)?;
        if !need_w8a8 {
            return Ok(Self {
                q_buf: runtime.alloc_device(16)?,
                s_buf: runtime.alloc_device(16)?,
                hc_down_partial,
                cap_elems: 0,
            });
        }
        let cap_elems = max_bt
            .saturating_mul(QWEN4_HIDDEN_SIZE)
            .max(MAX_DECODE_GRAPH_TOKENS * QWEN4_HC_HIDDEN)
            .clamp(1024 * 1024, 16 * 1024 * 1024);
        let cap_groups = cap_elems.div_ceil(INT8_GROUP_SIZE);
        Ok(Self {
            q_buf: runtime.alloc_device(cap_elems)?,
            s_buf: runtime.alloc_device((cap_groups * 4).max(16))?,
            hc_down_partial,
            cap_elems,
        })
    }

    #[inline]
    fn vram_bytes(&self) -> usize {
        self.q_buf.len() + self.s_buf.len() + self.hc_down_partial.len()
    }
}

/// Compute unlocked GPU KV pool block count (`num_kv_blocks = max_fit_blocks`, Wave R1-B.2 Upgrade 4)
/// and DCP-aware `per_seq_blocks` for validation/logging.
/// Preserves `.max(16)` safety floor and leaves `--max-model-len -1` auto-adaptation intact.
#[inline]
fn compute_kv_pool_blocks(
    kv_budget_bytes: usize,
    per_block_all_layers: usize,
    max_model_len: i64,
    dcp: usize,
) -> (usize, usize) {
    let max_fit_blocks = (kv_budget_bytes / per_block_all_layers).max(16);
    let tokens_per_block = QWEN4_QSA_PAGE_SIZE * dcp.max(1);
    let per_seq_blocks = if max_model_len > 0 {
        (max_model_len as usize).div_ceil(tokens_per_block)
    } else {
        0
    };
    (max_fit_blocks, per_seq_blocks)
}

/// Compute M-dimension chunk rows fitting inside static `Int8ActScratch` (`cap_elems`),
/// aligned down to 64 when `>= 64` for Humming SM75 `block_m=64` Tensor Core efficiency.
/// Returns `0` only if static scratch is unallocated (`cap_elems < k`).
#[inline]
const fn int8_scratch_chunk_rows(cap_elems: usize, k: usize) -> usize {
    if k == 0 || cap_elems < k {
        return 0;
    }
    let raw = cap_elems / k;
    if raw >= 64 {
        (raw / 64) * 64
    } else {
        raw
    }
}

/// Acquire `(d_act_q, d_act_s, optional_arena_checkpoint)` for quantizing `[m, k]` FP16 -> INT8.
/// Prefers fixed-address `Int8ActScratch` (100% CUDA Graph safe), spilling to `StaticArena` only
/// when static scratch cannot hold even 1 row (`cap_elems < k`).
///
/// Caller MUST allocate output buffers BEFORE calling this helper and restore `arena` when `Some`.
#[inline]
fn acquire_int8_act_ptrs(
    scratch: &Int8ActScratch,
    arena: &mut StaticArena,
    m: usize,
    k: usize,
) -> Result<(*mut i8, *mut f32, Option<usize>)> {
    let elems = m * k;
    if elems <= scratch.cap_elems && scratch.cap_elems > 0 {
        return Ok((
            scratch.q_buf.raw_mut_ptr() as *mut i8,
            scratch.s_buf.raw_mut_ptr() as *mut f32,
            None,
        ));
    }
    let mark = arena.checkpoint();
    let q = arena.alloc(elems.max(16))?;
    let s = arena.alloc_typed::<f32>((m * (k / INT8_GROUP_SIZE)).max(1))?;
    Ok((
        q.as_mut_ptr() as *mut i8,
        s.as_mut_ptr() as *mut f32,
        Some(mark),
    ))
}

/// Gate Humming INT8 Stream-K (`sk=1`) strictly to `M <= 256` so large prefill chunks (`M > 256`)
/// dispatch deterministic `sk=0` without Stream-K reduction lock overhead.
#[inline]
pub(crate) fn sk_locks_for_m(locks: *mut i32, m: usize) -> *mut i32 {
    if m <= 256 {
        locks
    } else {
        std::ptr::null_mut()
    }
}

/// Dispatch a `DenseLinearWeight` using zero-act-quant `W8A16` on `M <= 8 && !decode_w8a8`,
/// pre-quantized `(a_int8, a_scale)` (with Humming `m8n8k16` + Stream-K on `M > 8`) when W8A8,
/// zero-act-quant `int8_gemv_w8a16_group128` when W8A16, or FP16 `linear_f16_nt` when FP16.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_dense_prequant(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    num_sms: u32,
    decode_w8a8: bool,
    locks: *mut i32,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    a_int8: *const i8,
    a_scale: *const f32,
    w: &DenseLinearWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    match w {
        DenseLinearWeight::Fp16(buf) => {
            linear_f16_nt(cublas, aot, stream, m, n, k, a_fp16, buf.as_ptr(), c_fp16)
        }
        DenseLinearWeight::Int8W8A8(flat) => {
            let use_tc_i8 = !a_int8.is_null()
                && !a_scale.is_null()
                && can_use_transposed_tc_int8_m2_8_for_mode(
                    aot,
                    m,
                    n,
                    k,
                    flat.bs_is_humming_layout,
                    decode_w8a8,
                );
            if m <= 8 && !decode_w8a8 && !use_tc_i8 {
                aot.int8_gemv_w8a16_group128(
                    a_fp16,
                    flat.qweight_flat.as_ptr() as *const i8,
                    flat.w_scale.as_ptr() as *const f32,
                    c_fp16,
                    m as i32,
                    n as i32,
                    k as i32,
                    i32::from(flat.bs_is_humming_layout),
                    stream.raw(),
                )
            } else {
                dispatch_w8a8_int8_weight(
                    aot,
                    stream,
                    num_sms,
                    sk_locks_for_m(locks, m),
                    m,
                    n,
                    k,
                    a_int8,
                    a_scale,
                    flat,
                    c_fp16,
                )
            }
        }
        DenseLinearWeight::Int8W8A16(flat) => aot.int8_gemv_w8a16_group128(
            a_fp16,
            flat.qweight_flat.as_ptr() as *const i8,
            flat.w_scale.as_ptr() as *const f32,
            c_fp16,
            m as i32,
            n as i32,
            k as i32,
            i32::from(flat.bs_is_humming_layout),
            stream.raw(),
        ),
    }
}

/// Dispatch a `DenseLinearWeight` from FP16 activations `a_fp16`:
/// - `Int8W8A8`:
///   - `M <= 8 && !decode_w8a8`: zero-act-quant `int8_gemv_w8a16_group128` (0 `quantize_dynamic`);
///   - `M > 8 || decode_w8a8`: DynamicGroup128 quantize into static `Int8ActScratch` with automatic
///     M-chunking when `m * k > scratch.cap_elems` (**ZERO `StaticArena` INT8 spill**), calling
///     Humming `m8n8k16` (`use_stream_k = 1` strictly for `M <= 256` skinny shapes, `sk=0` for `M > 256`) / `__dp4a`.
/// - `Int8W8A16`: zero-act-quant `int8_gemv_w8a16_group128` for all `M` (default for `lm_head_tp`).
/// - `Fp16`: `linear_f16_nt`.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_dense_linear(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    scratch: &Int8ActScratch,
    num_sms: u32,
    decode_w8a8: bool,
    locks: *mut i32,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    w: &DenseLinearWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    match w {
        DenseLinearWeight::Fp16(buf) => {
            linear_f16_nt(cublas, aot, stream, m, n, k, a_fp16, buf.as_ptr(), c_fp16)
        }
        DenseLinearWeight::Int8W8A8(flat) => {
            let use_tc_i8 = can_use_transposed_tc_int8_m2_8_for_mode(
                aot,
                m,
                n,
                k,
                flat.bs_is_humming_layout,
                decode_w8a8,
            );
            if m <= 8 && !decode_w8a8 && !use_tc_i8 {
                return aot.int8_gemv_w8a16_group128(
                    a_fp16,
                    flat.qweight_flat.as_ptr() as *const i8,
                    flat.w_scale.as_ptr() as *const f32,
                    c_fp16,
                    m as i32,
                    n as i32,
                    k as i32,
                    i32::from(flat.bs_is_humming_layout),
                    stream.raw(),
                );
            }
            let chunk_m = int8_scratch_chunk_rows(scratch.cap_elems, k);
            if chunk_m > 0 {
                let q_ptr = scratch.q_buf.raw_mut_ptr() as *mut i8;
                let s_ptr = scratch.s_buf.raw_mut_ptr() as *mut f32;
                let mut m_off = 0usize;
                while m_off < m {
                    let cm = (m - m_off).min(chunk_m);
                    let a_chunk = (a_fp16 as *const u8).add(m_off * k * 2) as *const c_void;
                    let c_chunk = (c_fp16 as *mut u8).add(m_off * n * 2) as *mut c_void;
                    let cm_tc_i8 = can_use_transposed_tc_int8_m2_8_for_mode(
                        aot,
                        cm,
                        n,
                        k,
                        flat.bs_is_humming_layout,
                        decode_w8a8,
                    );
                    if cm <= 8 && !decode_w8a8 && !cm_tc_i8 {
                        aot.int8_gemv_w8a16_group128(
                            a_chunk,
                            flat.qweight_flat.as_ptr() as *const i8,
                            flat.w_scale.as_ptr() as *const f32,
                            c_chunk,
                            cm as i32,
                            n as i32,
                            k as i32,
                            i32::from(flat.bs_is_humming_layout),
                            stream.raw(),
                        )?;
                    } else {
                        aot.quantize_dynamic_group128_fp16_to_int8(
                            a_chunk,
                            q_ptr,
                            s_ptr,
                            cm as i32,
                            k as i32,
                            stream.raw(),
                        )?;
                        dispatch_w8a8_int8_weight(
                            aot,
                            stream,
                            num_sms,
                            sk_locks_for_m(locks, cm),
                            cm,
                            n,
                            k,
                            q_ptr as *const i8,
                            s_ptr as *const f32,
                            flat,
                            c_chunk,
                        )?;
                    }
                    m_off += cm;
                }
                Ok(())
            } else {
                let (q_ptr, s_ptr, mark) = acquire_int8_act_ptrs(scratch, arena, m, k)?;
                let res = (|| -> Result<()> {
                    aot.quantize_dynamic_group128_fp16_to_int8(
                        a_fp16,
                        q_ptr,
                        s_ptr,
                        m as i32,
                        k as i32,
                        stream.raw(),
                    )?;
                    dispatch_w8a8_int8_weight(
                        aot,
                        stream,
                        num_sms,
                        sk_locks_for_m(locks, m),
                        m,
                        n,
                        k,
                        q_ptr as *const i8,
                        s_ptr as *const f32,
                        flat,
                        c_fp16,
                    )
                })();
                if let Some(m_ck) = mark {
                    arena.restore(m_ck);
                }
                res
            }
        }
        DenseLinearWeight::Int8W8A16(flat) => aot.int8_gemv_w8a16_group128(
            a_fp16,
            flat.qweight_flat.as_ptr() as *const i8,
            flat.w_scale.as_ptr() as *const f32,
            c_fp16,
            m as i32,
            n as i32,
            k as i32,
            i32::from(flat.bs_is_humming_layout),
            stream.raw(),
        ),
    }
}

/// Check whether Skinny NVFP4 MoE (`M <= 8`, W2 `§11r`) duplicate VEC4 weight layout is enabled.
/// Because VEC4 keeps a second `~3.7 GiB/GPU` copy alongside Humming prefill weights, it defaults
/// to OFF on `<= 18 GiB` GPUs (e.g. 16 GiB Tesla T10, preserving `~5.7 GiB` KV cache = `2.8M+`
/// NVFP4 KV tokens) and auto-enables on `>= 20 GiB` GPUs. Override explicitly with
/// `SM75_SKINNY_MOE_NVFP4=1` (force on) or `0` (force off).
#[inline]
fn env_skinny_moe_nvfp4_enabled(total_vram_bytes: usize) -> bool {
    match std::env::var("SM75_SKINNY_MOE_NVFP4")
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("1" | "true" | "on" | "yes") => true,
        Some("0" | "false" | "off" | "no") => false,
        _ => total_vram_bytes >= 20 * 1024 * 1024 * 1024,
    }
}

/// Check whether experimental `§11r` `sm75_qsa_union_page_verify_m2_8` is enabled.
/// Real Tesla T10 silicon benchmarks show 8-Q-head `sm75_qsa_paged_wmma` is ~3.0x faster than
/// 2-head-pair union bitmap re-scan (`242 us` vs `737 us`), so default OFF (opt-in via
/// `SM75_QSA_UNION_VERIFY=1`), while 3.39x-faster `sm75_qsa_scorer_hmma_m16n8k8` stays ON.
#[inline]
fn env_qsa_union_verify_enabled() -> bool {
    matches!(
        std::env::var("SM75_QSA_UNION_VERIFY")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "true" | "on" | "yes")
    )
}

/// Check whether Zero-Bubble Split-Verify L0/L1 dual CUDA Graphs (overlapping PLE CPU lookup + H2D
/// on `copy_stream` with L0 GPU execution) are enabled (default `true`; opt-out via `SM75_SPLIT_VERIFY_GRAPH=0`).
#[inline]
fn env_split_verify_graph_enabled() -> bool {
    !matches!(
        std::env::var("SM75_SPLIT_VERIFY_GRAPH")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("0" | "false" | "off" | "no")
    )
}

/// Quantize `lm_head_tp` into symmetric group-128 INT4-QPN4 (`q in [-8, +7]` stored offset by `+8`
/// as low/high nibble in `[N, K/2]` u8 + per-group FP16 scale `[N, K/128]`), matching
/// `sm75_lm_head_int4_qpn4_certify_fp16` bit-for-bit. Only invoked when `config.lm_head_certify_qpn4 == true`.
fn quantize_lm_head_int4_qpn4_g128(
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

const QWEN4_PACK_META_ENTRY: &str = "__qwen4_pack_meta__.json";
const QWEN4_PACK_SCHEMA_VERSION: u32 = 1;

#[derive(serde::Serialize, serde::Deserialize)]
enum Qwen4DensePackKind {
    Fp16,
    W8A8 {
        n: usize,
        k: usize,
        bs_is_humming: bool,
    },
    W8A16 {
        n: usize,
        k: usize,
        bs_is_humming: bool,
    },
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Qwen4PackQsaMeta {
    qkv_kind: String, // "fused_fp16" | "fused_int8" | "split"
    has_idx_qk_fp16: bool,
    has_indexer: bool,
    has_q_ln: bool,
    has_k_ln: bool,
    idx_heads: usize,
    idx_dim: usize,
    k_scale: f32,
    v_scale: f32,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Qwen4PackMoeMeta {
    is_nvfp4: bool,
    has_vec4: bool,
    shared_inter_local: usize,
    w13_bs_humming: bool,
    w2_bs_humming: bool,
    has_w2_i8: bool,
    has_w2_fp16_only: bool,
    fallback_w13_ids: Vec<usize>,
    fallback_w2_ids: Vec<usize>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Qwen4PackQuantSummary {
    quantized_tensors: usize,
    w8a16_tensors: usize,
    fp16_fallback_tensors: usize,
    sqnr_count: usize,
    sqnr_sum_db: f64,
    min_sqnr_db: f32,
    saved_vram_bytes: u64,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Qwen4PackManifestMeta {
    schema_version: u32,
    is_qwen4_fp8: bool,
    vocab_size: usize,
    vocab_offset: usize,
    vocab_end: usize,
    num_layers: usize,
    ple_layer_idx: usize,
    has_ple: bool,
    has_lm_head_qpn4: bool,
    has_skinny_vec4: bool,
    final_hc_is_split: bool,
    layer_hc_split: Vec<(bool, bool)>,
    layer_is_gdn: Vec<bool>,
    gdn_in_proj_kind: Vec<String>,
    qsa_meta: Vec<Qwen4PackQsaMeta>,
    moe_meta: Vec<Qwen4PackMoeMeta>,
    dense_kinds: HashMap<String, Qwen4DensePackKind>,
    quant_summary: Qwen4PackQuantSummary,
}

struct HydratedQwen4Weights {
    vocab_size: usize,
    vocab_offset: usize,
    vocab_end: usize,
    vocab_local: usize,
    embed_tokens: DeviceBuffer,
    lm_head_tp: DenseLinearWeight,
    lm_head_qpn4: Option<LmHeadQpn4Shadow>,
    final_hc_mixer: HcBlockWeights,
    ple_weights: Option<PleLayerWeights>,
    layers: Vec<LayerWeights>,
    gdn_count: usize,
    qsa_count: usize,
    quant_summary: Int8QuantSummary,
    pack_status: PackCacheStatus,
}

fn pack_write_dev_buf(
    builder: &mut ModelPackBuilder,
    stage: &mut Vec<u8>,
    name: &str,
    buf: &DeviceBuffer,
    dtype: SafeDType,
    precision: LayerPrecision,
    repacked_for_sm75: bool,
    quant_kind: &str,
) -> Result<()> {
    let nbytes = buf.len();
    if stage.len() < nbytes {
        stage.resize(nbytes, 0);
    }
    buf.copy_to_host(&mut stage[..nbytes])?;
    let elem_b = dtype.element_bytes().max(1);
    builder.write_raw_tensor(&PackTensorInput {
        name: name.to_string(),
        dtype,
        shape: vec![nbytes / elem_b],
        precision,
        repacked_for_sm75,
        bs_is_humming_layout: false,
        scale2: None,
        sqnr_fallback_flags: 0,
        failed_experts: Vec::new(),
        quant_kind: quant_kind.to_string(),
        data: &stage[..nbytes],
    })
}

fn pack_write_dense_weight(
    builder: &mut ModelPackBuilder,
    stage: &mut Vec<u8>,
    dense_kinds: &mut HashMap<String, Qwen4DensePackKind>,
    key: &str,
    w: &DenseLinearWeight,
) -> Result<()> {
    match w {
        DenseLinearWeight::Fp16(buf) => {
            dense_kinds.insert(key.to_string(), Qwen4DensePackKind::Fp16);
            pack_write_dev_buf(
                builder,
                stage,
                key,
                buf,
                SafeDType::F16,
                LayerPrecision::Fp16,
                false,
                "fp16",
            )
        }
        DenseLinearWeight::Int8W8A8(flat) => {
            dense_kinds.insert(
                key.to_string(),
                Qwen4DensePackKind::W8A8 {
                    n: flat.n,
                    k: flat.k,
                    bs_is_humming: flat.bs_is_humming_layout,
                },
            );
            let qlen = flat.qweight_flat.len();
            let slen = flat.w_scale.len();
            let mut qbuf = vec![0u8; qlen];
            let mut sbuf = vec![0u8; slen];
            flat.qweight_flat.copy_to_host(&mut qbuf)?;
            flat.w_scale.copy_to_host(&mut sbuf)?;
            builder.write_int8_raw(
                key,
                bytemuck::cast_slice(&qbuf),
                bytemuck::cast_slice(&sbuf),
                flat.n,
                flat.k,
                None,
                flat.bs_is_humming_layout,
                0,
                Vec::new(),
            )
        }
        DenseLinearWeight::Int8W8A16(flat) => {
            dense_kinds.insert(
                key.to_string(),
                Qwen4DensePackKind::W8A16 {
                    n: flat.n,
                    k: flat.k,
                    bs_is_humming: flat.bs_is_humming_layout,
                },
            );
            let qlen = flat.qweight_flat.len();
            let slen = flat.w_scale.len();
            let mut qbuf = vec![0u8; qlen];
            let mut sbuf = vec![0u8; slen];
            flat.qweight_flat.copy_to_host(&mut qbuf)?;
            flat.w_scale.copy_to_host(&mut sbuf)?;
            builder.write_int8_raw(
                key,
                bytemuck::cast_slice(&qbuf),
                bytemuck::cast_slice(&sbuf),
                flat.n,
                flat.k,
                None,
                flat.bs_is_humming_layout,
                0,
                Vec::new(),
            )
        }
    }
}

fn pack_take_buf(
    map: &mut HashMap<String, sm75_loader::LoadedGpuTensor>,
    key: &str,
) -> Result<DeviceBuffer> {
    map.remove(key)
        .map(|t| t.buffer)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing required GPU tensor '{key}'")))
}

fn pack_take_dense_weight(
    map: &mut HashMap<String, sm75_loader::LoadedGpuTensor>,
    dense_kinds: &HashMap<String, Qwen4DensePackKind>,
    key: &str,
    has_humming_int8: bool,
) -> Result<DenseLinearWeight> {
    let kind = dense_kinds
        .get(key)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing dense_kind for '{key}'")))?;
    match kind {
        Qwen4DensePackKind::Fp16 => Ok(DenseLinearWeight::Fp16(pack_take_buf(map, key)?)),
        Qwen4DensePackKind::W8A8 {
            n,
            k,
            bs_is_humming,
        } => {
            let qweight_flat = pack_take_buf(map, &format!("{key}.qweight_flat"))?;
            let w_scale = pack_take_buf(map, &format!("{key}.w_scale"))?;
            Ok(DenseLinearWeight::Int8W8A8(Arc::new(Int8FlatWeight {
                qweight_flat,
                w_scale,
                n: *n,
                k: *k,
                bs_is_humming_layout: *bs_is_humming,
                humming_supported: AtomicBool::new(has_humming_int8 && *bs_is_humming),
                humming_sk_supported: AtomicBool::new(
                    has_humming_int8 && *bs_is_humming && *n <= 512 && *k >= 2048,
                ),
                cublaslt_per_ch: None,
            })))
        }
        Qwen4DensePackKind::W8A16 {
            n,
            k,
            bs_is_humming,
        } => {
            let qweight_flat = pack_take_buf(map, &format!("{key}.qweight_flat"))?;
            let w_scale = pack_take_buf(map, &format!("{key}.w_scale"))?;
            Ok(DenseLinearWeight::Int8W8A16(Arc::new(Int8FlatWeight {
                qweight_flat,
                w_scale,
                n: *n,
                k: *k,
                bs_is_humming_layout: *bs_is_humming,
                humming_supported: AtomicBool::new(has_humming_int8 && *bs_is_humming),
                humming_sk_supported: AtomicBool::new(
                    has_humming_int8 && *bs_is_humming && *n <= 512 && *k >= 2048,
                ),
                cublaslt_per_ch: None,
            })))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_hydrate_qwen4_from_pack(
    hydrator: &ModelPackHydrator,
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    expected_is_fp8: bool,
    expected_num_layers: usize,
    expected_has_vec4: bool,
    expected_has_qpn4: bool,
    has_humming_int8: bool,
    rank: usize,
    tp: usize,
) -> Result<Option<HydratedQwen4Weights>> {
    if !hydrator.has_tensor(QWEN4_PACK_META_ENTRY) {
        return Ok(None);
    }
    let meta_bytes = hydrator.read_tensor_to_vec(QWEN4_PACK_META_ENTRY)?;
    let meta: Qwen4PackManifestMeta = match serde_json::from_slice(&meta_bytes) {
        Ok(m) => m,
        Err(err) => {
            tracing::warn!(rank, error = %err, "ignoring .sm75pack with unreadable Qwen4 meta");
            return Ok(None);
        }
    };
    if meta.schema_version != QWEN4_PACK_SCHEMA_VERSION
        || meta.is_qwen4_fp8 != expected_is_fp8
        || meta.num_layers != expected_num_layers
        || meta.has_skinny_vec4 != expected_has_vec4
        || meta.has_lm_head_qpn4 != expected_has_qpn4
        || meta.vocab_offset != (meta.vocab_size * rank) / tp
        || meta.vocab_end != (meta.vocab_size * (rank + 1)) / tp
    {
        tracing::warn!(
            rank,
            pack_schema = meta.schema_version,
            pack_fp8 = meta.is_qwen4_fp8,
            pack_vec4 = meta.has_skinny_vec4,
            pack_qpn4 = meta.has_lm_head_qpn4,
            "ignoring .sm75pack with mismatched Qwen4 layout metadata"
        );
        return Ok(None);
    }

    let mut ring = PinnedRing::double_buffered(runtime, 16 * 1024 * 1024)?;
    let (mut gpu_map, _stats, pack_status) = hydrator.stream_all_to_gpu(runtime, &mut ring, stream)?;
    let _ = gpu_map.remove(QWEN4_PACK_META_ENTRY);

    let vocab_size = meta.vocab_size;
    let vocab_offset = meta.vocab_offset;
    let vocab_end = meta.vocab_end;
    let vocab_local = vocab_end.saturating_sub(vocab_offset);

    let embed_tokens = pack_take_buf(&mut gpu_map, "embed_tokens")?;
    let lm_head_tp = pack_take_dense_weight(&mut gpu_map, &meta.dense_kinds, "lm_head_tp", has_humming_int8)?;
    let lm_head_qpn4 = if meta.has_lm_head_qpn4 {
        Some(LmHeadQpn4Shadow {
            qweight_qpn4: pack_take_buf(&mut gpu_map, "lm_head_qpn4.qweight")?,
            w_scale_qpn4_fp16: pack_take_buf(&mut gpu_map, "lm_head_qpn4.w_scale")?,
            n: vocab_local,
            k: QWEN4_HIDDEN_SIZE,
        })
    } else {
        None
    };

    let hydrate_hc = |map: &mut HashMap<String, sm75_loader::LoadedGpuTensor>,
                      pfx: &str,
                      is_split: bool,
                      has_inject: bool|
     -> Result<HcBlockWeights> {
        let hc_norm = pack_take_buf(map, &format!("{pfx}.hc_norm"))?;
        let weights = if is_split {
            let w_down = pack_take_dense_weight(
                map,
                &meta.dense_kinds,
                &format!("{pfx}.w_down"),
                has_humming_int8,
            )?;
            let w_inj = if has_inject {
                Some(pack_take_buf(map, &format!("{pfx}.w_inj"))?)
            } else {
                None
            };
            let w_up = pack_take_dense_weight(
                map,
                &meta.dense_kinds,
                &format!("{pfx}.w_up"),
                has_humming_int8,
            )?;
            HcWeightRepr::Split {
                w_down,
                w_inj,
                w_up,
            }
        } else {
            HcWeightRepr::FusedFp16 {
                w_down_inj: pack_take_buf(map, &format!("{pfx}.w_down_inj"))?,
                w_up: pack_take_buf(map, &format!("{pfx}.w_up"))?,
            }
        };
        Ok(HcBlockWeights {
            hc_norm,
            weights,
            has_inject,
        })
    };

    let final_hc_mixer = hydrate_hc(&mut gpu_map, "final_hc", meta.final_hc_is_split, false)?;
    let ple_weights = if meta.has_ple {
        Some(PleLayerWeights {
            key_val_proj: pack_take_buf(&mut gpu_map, "ple.key_val_proj")?,
            norm_key: pack_take_buf(&mut gpu_map, "ple.norm_key")?,
            norm_query: pack_take_buf(&mut gpu_map, "ple.norm_query")?,
            norm_conv: pack_take_buf(&mut gpu_map, "ple.norm_conv")?,
            conv1d: pack_take_buf(&mut gpu_map, "ple.conv1d")?,
        })
    } else {
        None
    };

    let mut layers = Vec::with_capacity(meta.num_layers);
    let mut gdn_count = 0usize;
    let mut qsa_count = 0usize;

    for l in 0..meta.num_layers {
        let (attn_split, mlp_split) = meta.layer_hc_split[l];
        let attn_hc = hydrate_hc(&mut gpu_map, &format!("l{l}.attn_hc"), attn_split, true)?;
        let mlp_hc = hydrate_hc(&mut gpu_map, &format!("l{l}.mlp_hc"), mlp_split, true)?;

        let attn = if meta.layer_is_gdn[l] {
            let gdn_idx = gdn_count;
            gdn_count += 1;
            let pfx = format!("l{l}.gdn");
            let in_proj = match meta.gdn_in_proj_kind[gdn_idx].as_str() {
                "fused_fp16" => GdnInProjWeights::FusedFp16 {
                    in_proj_all: pack_take_buf(&mut gpu_map, &format!("{pfx}.in_proj_all"))?,
                },
                "fused_int8" => GdnInProjWeights::FusedInt8 {
                    in_proj_qkvz: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.in_proj_qkvz"),
                        has_humming_int8,
                    )?,
                    in_proj_ab_fp16: pack_take_buf(&mut gpu_map, &format!("{pfx}.in_proj_ab"))?,
                },
                _ => GdnInProjWeights::Split {
                    in_proj_qkv: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.in_proj_qkv"),
                        has_humming_int8,
                    )?,
                    in_proj_z: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.in_proj_z"),
                        has_humming_int8,
                    )?,
                    in_proj_ab_fp16: pack_take_buf(&mut gpu_map, &format!("{pfx}.in_proj_ab"))?,
                },
            };
            AttentionBlockWeights::Gdn {
                gdn_idx,
                w: GdnLayerWeights {
                    in_proj,
                    conv1d: pack_take_buf(&mut gpu_map, &format!("{pfx}.conv1d"))?,
                    a_log: pack_take_buf(&mut gpu_map, &format!("{pfx}.a_log"))?,
                    dt_bias: pack_take_buf(&mut gpu_map, &format!("{pfx}.dt_bias"))?,
                    norm_w: pack_take_buf(&mut gpu_map, &format!("{pfx}.norm_w"))?,
                    out_proj: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.out_proj"),
                        has_humming_int8,
                    )?,
                },
            }
        } else {
            let qsa_idx = qsa_count;
            qsa_count += 1;
            let qm = &meta.qsa_meta[qsa_idx];
            let pfx = format!("l{l}.qsa");
            let idx_qk = if qm.has_idx_qk_fp16 {
                Some(pack_take_buf(&mut gpu_map, &format!("{pfx}.index_qk_fp16"))?)
            } else {
                None
            };
            let qkv = match qm.qkv_kind.as_str() {
                "fused_fp16" => QsaQkvWeights::FusedFp16 {
                    qkv_proj: pack_take_buf(&mut gpu_map, &format!("{pfx}.qkv_proj"))?,
                },
                "fused_int8" => QsaQkvWeights::FusedInt8 {
                    qkv_proj: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.qkv_proj"),
                        has_humming_int8,
                    )?,
                    index_qk_proj_fp16: idx_qk,
                },
                _ => QsaQkvWeights::Split {
                    q_proj: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.q_proj"),
                        has_humming_int8,
                    )?,
                    k_proj: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.k_proj"),
                        has_humming_int8,
                    )?,
                    v_proj: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.v_proj"),
                        has_humming_int8,
                    )?,
                    index_qk_proj_fp16: idx_qk,
                },
            };
            let indexer = if qm.has_indexer {
                Some(QsaIndexerWeights {
                    q_layernorm: if qm.has_q_ln {
                        Some(pack_take_buf(&mut gpu_map, &format!("{pfx}.q_ln"))?)
                    } else {
                        None
                    },
                    k_layernorm: if qm.has_k_ln {
                        Some(pack_take_buf(&mut gpu_map, &format!("{pfx}.k_ln"))?)
                    } else {
                        None
                    },
                    idx_heads: qm.idx_heads,
                    idx_dim: qm.idx_dim,
                })
            } else {
                None
            };
            AttentionBlockWeights::Qsa {
                qsa_idx,
                w: QsaLayerWeights {
                    qkv,
                    q_norm: pack_take_buf(&mut gpu_map, &format!("{pfx}.q_norm"))?,
                    k_norm: pack_take_buf(&mut gpu_map, &format!("{pfx}.k_norm"))?,
                    o_proj: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.o_proj"),
                        has_humming_int8,
                    )?,
                    indexer,
                    k_scale: qm.k_scale,
                    v_scale: qm.v_scale,
                },
            }
        };

        let mm = &meta.moe_meta[l];
        let mpfx = format!("l{l}.moe");
        let router_and_shared_gate = pack_take_buf(&mut gpu_map, &format!("{mpfx}.router_sg"))?;
        let routed = if mm.is_nvfp4 {
            let w13_base = format!("layers.{l}.moe.w13");
            let w2_base = format!("layers.{l}.moe.w2");
            MoeRoutedExperts::Nvfp4 {
                w13_repacked: pack_take_buf(&mut gpu_map, &format!("{w13_base}.weight"))?,
                w13_scale: pack_take_buf(&mut gpu_map, &format!("{w13_base}.weight_scale"))?,
                w13_scale2: pack_take_buf(&mut gpu_map, &format!("{w13_base}.weight_scale_2"))?,
                w2_repacked: pack_take_buf(&mut gpu_map, &format!("{w2_base}.weight"))?,
                w2_scale: pack_take_buf(&mut gpu_map, &format!("{w2_base}.weight_scale"))?,
                w2_scale2: pack_take_buf(&mut gpu_map, &format!("{w2_base}.weight_scale_2"))?,
                w13_vec4: if mm.has_vec4 {
                    Some(pack_take_buf(&mut gpu_map, &format!("{w13_base}.weight_vec4"))?)
                } else {
                    None
                },
                w13_scale_vec4: if mm.has_vec4 {
                    Some(pack_take_buf(&mut gpu_map, &format!("{w13_base}.weight_scale_vec4"))?)
                } else {
                    None
                },
                w2_vec4: if mm.has_vec4 {
                    Some(pack_take_buf(&mut gpu_map, &format!("{w2_base}.weight_vec4"))?)
                } else {
                    None
                },
                w2_scale_vec4: if mm.has_vec4 {
                    Some(pack_take_buf(&mut gpu_map, &format!("{w2_base}.weight_scale_vec4"))?)
                } else {
                    None
                },
            }
        } else {
            let mut fallback_w13_fp16 = Vec::with_capacity(mm.fallback_w13_ids.len());
            for &eid in &mm.fallback_w13_ids {
                fallback_w13_fp16.push((
                    eid,
                    pack_take_buf(&mut gpu_map, &format!("{mpfx}.fb_w13.{eid}"))?,
                ));
            }
            let mut fallback_w2_fp16 = Vec::with_capacity(mm.fallback_w2_ids.len());
            for &eid in &mm.fallback_w2_ids {
                fallback_w2_fp16.push((
                    eid,
                    pack_take_buf(&mut gpu_map, &format!("{mpfx}.fb_w2.{eid}"))?,
                ));
            }
            MoeRoutedExperts::Int8Group128 {
                w13_qweight: pack_take_buf(&mut gpu_map, &format!("{mpfx}.w13_q"))?,
                w13_scale: pack_take_buf(&mut gpu_map, &format!("{mpfx}.w13_s"))?,
                w13_bs_humming: mm.w13_bs_humming,
                w2_qweight: if mm.has_w2_i8 {
                    Some(pack_take_buf(&mut gpu_map, &format!("{mpfx}.w2_q"))?)
                } else {
                    None
                },
                w2_scale: if mm.has_w2_i8 {
                    Some(pack_take_buf(&mut gpu_map, &format!("{mpfx}.w2_s"))?)
                } else {
                    None
                },
                w2_bs_humming: mm.w2_bs_humming,
                fallback_w13_fp16,
                fallback_w2_fp16,
                w2_fp16_only: if mm.has_w2_fp16_only {
                    Some(pack_take_buf(&mut gpu_map, &format!("{mpfx}.w2_fp16"))?)
                } else {
                    None
                },
            }
        };
        let shared_w13 = pack_take_dense_weight(
            &mut gpu_map,
            &meta.dense_kinds,
            &format!("{mpfx}.shared_w13"),
            has_humming_int8,
        )?;
        let shared_w2 = pack_take_dense_weight(
            &mut gpu_map,
            &meta.dense_kinds,
            &format!("{mpfx}.shared_w2"),
            has_humming_int8,
        )?;

        layers.push(LayerWeights {
            attn_hc,
            attn,
            mlp_hc,
            moe: MoeLayerWeights {
                router_and_shared_gate,
                routed,
                shared_w13,
                shared_w2,
                shared_inter_local: mm.shared_inter_local,
            },
        });
    }

    let quant_summary = Int8QuantSummary {
        quantized_tensors: meta.quant_summary.quantized_tensors,
        w8a16_tensors: meta.quant_summary.w8a16_tensors,
        fp16_fallback_tensors: meta.quant_summary.fp16_fallback_tensors,
        sqnr_count: meta.quant_summary.sqnr_count,
        sqnr_sum_db: meta.quant_summary.sqnr_sum_db,
        min_sqnr_db: meta.quant_summary.min_sqnr_db,
        saved_vram_bytes: meta.quant_summary.saved_vram_bytes,
    };

    Ok(Some(HydratedQwen4Weights {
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
        gdn_count,
        qsa_count,
        quant_summary,
        pack_status,
    }))
}

#[allow(clippy::too_many_arguments)]
fn try_commit_qwen4_to_pack(
    spec: &ModelPackSpec,
    key: &sm75_loader::ModelPackKey,
    rank: usize,
    is_qwen4_fp8: bool,
    vocab_size: usize,
    vocab_offset: usize,
    vocab_end: usize,
    ple_layer_idx: usize,
    has_skinny_vec4: bool,
    embed_tokens: &DeviceBuffer,
    lm_head_tp: &DenseLinearWeight,
    lm_head_qpn4: Option<&LmHeadQpn4Shadow>,
    final_hc_mixer: &HcBlockWeights,
    ple_weights: Option<&PleLayerWeights>,
    layers: &[LayerWeights],
    quant_summary: &Int8QuantSummary,
    est_bytes: u64,
) -> Result<Option<u64>> {
    if pack_cache_disabled_from_env() {
        return Ok(None);
    }
    if rank == 0 {
        check_disk_space_for_tp(&spec.cache_dir, est_bytes, spec.topology.tp)?;
    }
    let preflight_bytes = if rank == 0 {
        scaled_pack_required_bytes(est_bytes, spec.topology.tp)
    } else {
        est_bytes
    };
    let Some(mut builder) =
        ModelPackBuilder::try_begin_for_spec(spec, key, rank as u32, preflight_bytes)?
    else {
        return Ok(None);
    };

    let mut stage = Vec::<u8>::new();
    let mut dense_kinds = HashMap::<String, Qwen4DensePackKind>::new();

    pack_write_dev_buf(
        &mut builder,
        &mut stage,
        "embed_tokens",
        embed_tokens,
        SafeDType::F16,
        LayerPrecision::Fp16,
        false,
        "fp16",
    )?;
    pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, "lm_head_tp", lm_head_tp)?;
    if let Some(qpn) = lm_head_qpn4 {
        pack_write_dev_buf(
            &mut builder,
            &mut stage,
            "lm_head_qpn4.qweight",
            &qpn.qweight_qpn4,
            SafeDType::U8,
            LayerPrecision::Nvfp4,
            true,
            "int4_qpn4_g128",
        )?;
        pack_write_dev_buf(
            &mut builder,
            &mut stage,
            "lm_head_qpn4.w_scale",
            &qpn.w_scale_qpn4_fp16,
            SafeDType::F16,
            LayerPrecision::Fp16,
            true,
            "int4_qpn4_scale",
        )?;
    }

    let write_hc = |builder: &mut ModelPackBuilder,
                    stage: &mut Vec<u8>,
                    dense_kinds: &mut HashMap<String, Qwen4DensePackKind>,
                    pfx: &str,
                    hc: &HcBlockWeights|
     -> Result<bool> {
        pack_write_dev_buf(
            builder,
            stage,
            &format!("{pfx}.hc_norm"),
            &hc.hc_norm,
            SafeDType::F16,
            LayerPrecision::Fp16,
            false,
            "fp16",
        )?;
        match &hc.weights {
            HcWeightRepr::FusedFp16 { w_down_inj, w_up } => {
                pack_write_dev_buf(
                    builder,
                    stage,
                    &format!("{pfx}.w_down_inj"),
                    w_down_inj,
                    SafeDType::F16,
                    LayerPrecision::Fp16,
                    false,
                    "fp16",
                )?;
                pack_write_dev_buf(
                    builder,
                    stage,
                    &format!("{pfx}.w_up"),
                    w_up,
                    SafeDType::F16,
                    LayerPrecision::Fp16,
                    false,
                    "fp16",
                )?;
                Ok(false)
            }
            HcWeightRepr::Split {
                w_down,
                w_inj,
                w_up,
            } => {
                pack_write_dense_weight(
                    builder,
                    stage,
                    dense_kinds,
                    &format!("{pfx}.w_down"),
                    w_down,
                )?;
                if let Some(ref inj) = w_inj {
                    pack_write_dev_buf(
                        builder,
                        stage,
                        &format!("{pfx}.w_inj"),
                        inj,
                        SafeDType::F16,
                        LayerPrecision::Fp16,
                        false,
                        "fp16",
                    )?;
                }
                pack_write_dense_weight(
                    builder,
                    stage,
                    dense_kinds,
                    &format!("{pfx}.w_up"),
                    w_up,
                )?;
                Ok(true)
            }
        }
    };

    let final_hc_is_split = write_hc(&mut builder, &mut stage, &mut dense_kinds, "final_hc", final_hc_mixer)?;
    if let Some(ple) = ple_weights {
        pack_write_dev_buf(&mut builder, &mut stage, "ple.key_val_proj", &ple.key_val_proj, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
        pack_write_dev_buf(&mut builder, &mut stage, "ple.norm_key", &ple.norm_key, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
        pack_write_dev_buf(&mut builder, &mut stage, "ple.norm_query", &ple.norm_query, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
        pack_write_dev_buf(&mut builder, &mut stage, "ple.norm_conv", &ple.norm_conv, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
        pack_write_dev_buf(&mut builder, &mut stage, "ple.conv1d", &ple.conv1d, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
    }

    let mut layer_hc_split = Vec::with_capacity(layers.len());
    let mut layer_is_gdn = Vec::with_capacity(layers.len());
    let mut gdn_in_proj_kind = Vec::new();
    let mut qsa_meta = Vec::new();
    let mut moe_meta = Vec::with_capacity(layers.len());

    for (l, layer) in layers.iter().enumerate() {
        let a_sp = write_hc(&mut builder, &mut stage, &mut dense_kinds, &format!("l{l}.attn_hc"), &layer.attn_hc)?;
        let m_sp = write_hc(&mut builder, &mut stage, &mut dense_kinds, &format!("l{l}.mlp_hc"), &layer.mlp_hc)?;
        layer_hc_split.push((a_sp, m_sp));

        match &layer.attn {
            AttentionBlockWeights::Gdn { w, .. } => {
                layer_is_gdn.push(true);
                let pfx = format!("l{l}.gdn");
                match &w.in_proj {
                    GdnInProjWeights::FusedFp16 { in_proj_all } => {
                        gdn_in_proj_kind.push("fused_fp16".to_string());
                        pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.in_proj_all"), in_proj_all, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                    }
                    GdnInProjWeights::FusedInt8 { in_proj_qkvz, in_proj_ab_fp16 } => {
                        gdn_in_proj_kind.push("fused_int8".to_string());
                        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.in_proj_qkvz"), in_proj_qkvz)?;
                        pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.in_proj_ab"), in_proj_ab_fp16, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                    }
                    GdnInProjWeights::Split { in_proj_qkv, in_proj_z, in_proj_ab_fp16 } => {
                        gdn_in_proj_kind.push("split".to_string());
                        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.in_proj_qkv"), in_proj_qkv)?;
                        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.in_proj_z"), in_proj_z)?;
                        pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.in_proj_ab"), in_proj_ab_fp16, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                    }
                }
                pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.conv1d"), &w.conv1d, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.a_log"), &w.a_log, SafeDType::F32, LayerPrecision::Fp32, false, "fp32")?;
                pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.dt_bias"), &w.dt_bias, SafeDType::F32, LayerPrecision::Fp32, false, "fp32")?;
                pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.norm_w"), &w.norm_w, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.out_proj"), &w.out_proj)?;
            }
            AttentionBlockWeights::Qsa { w, .. } => {
                layer_is_gdn.push(false);
                let pfx = format!("l{l}.qsa");
                let (qkv_kind, has_idx_qk_fp16) = match &w.qkv {
                    QsaQkvWeights::FusedFp16 { qkv_proj } => {
                        pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.qkv_proj"), qkv_proj, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                        ("fused_fp16".to_string(), false)
                    }
                    QsaQkvWeights::FusedInt8 { qkv_proj, index_qk_proj_fp16 } => {
                        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.qkv_proj"), qkv_proj)?;
                        if let Some(ref iqk) = index_qk_proj_fp16 {
                            pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.index_qk_fp16"), iqk, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                        }
                        ("fused_int8".to_string(), index_qk_proj_fp16.is_some())
                    }
                    QsaQkvWeights::Split { q_proj, k_proj, v_proj, index_qk_proj_fp16 } => {
                        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.q_proj"), q_proj)?;
                        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.k_proj"), k_proj)?;
                        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.v_proj"), v_proj)?;
                        if let Some(ref iqk) = index_qk_proj_fp16 {
                            pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.index_qk_fp16"), iqk, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                        }
                        ("split".to_string(), index_qk_proj_fp16.is_some())
                    }
                };
                pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.q_norm"), &w.q_norm, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.k_norm"), &w.k_norm, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.o_proj"), &w.o_proj)?;
                let (has_indexer, has_q_ln, has_k_ln, idx_heads, idx_dim) = if let Some(ref idxw) = w.indexer {
                    if let Some(ref qln) = idxw.q_layernorm {
                        pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.q_ln"), qln, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                    }
                    if let Some(ref kln) = idxw.k_layernorm {
                        pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.k_ln"), kln, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                    }
                    (true, idxw.q_layernorm.is_some(), idxw.k_layernorm.is_some(), idxw.idx_heads, idxw.idx_dim)
                } else {
                    (false, false, false, 0, 0)
                };
                qsa_meta.push(Qwen4PackQsaMeta {
                    qkv_kind,
                    has_idx_qk_fp16,
                    has_indexer,
                    has_q_ln,
                    has_k_ln,
                    idx_heads,
                    idx_dim,
                    k_scale: w.k_scale,
                    v_scale: w.v_scale,
                });
            }
        }

        let mpfx = format!("l{l}.moe");
        pack_write_dev_buf(&mut builder, &mut stage, &format!("{mpfx}.router_sg"), &layer.moe.router_and_shared_gate, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
        match &layer.moe.routed {
            MoeRoutedExperts::Nvfp4 {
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
            } => {
                let mut b_w13 = vec![0u8; w13_repacked.len()];
                let mut b_s13 = vec![0u8; w13_scale.len()];
                let mut b_s13_2 = vec![0u8; w13_scale2.len()];
                w13_repacked.copy_to_host(&mut b_w13)?;
                w13_scale.copy_to_host(&mut b_s13)?;
                w13_scale2.copy_to_host(&mut b_s13_2)?;
                let b_v4_13 = match w13_vec4 {
                    Some(v) => {
                        let mut buf = vec![0u8; v.len()];
                        v.copy_to_host(&mut buf)?;
                        Some(buf)
                    }
                    None => None,
                };
                builder.write_nvfp4_moe_w13(
                    l,
                    &Nvfp4PackedRecord {
                        weight_repacked: &b_w13,
                        weight_shape: vec![b_w13.len()],
                        scale_humming: &b_s13,
                        scale_shape: vec![b_s13.len()],
                        scale2: 1.0,
                        scale2_vec: Some(bytemuck::cast_slice(&b_s13_2)),
                        weight_vec4: b_v4_13.as_deref(),
                        vec4_shape: b_v4_13.as_ref().map(|v| vec![v.len()]),
                    },
                )?;
                if let Some(sv4) = w13_scale_vec4 {
                    pack_write_dev_buf(&mut builder, &mut stage, &format!("layers.{l}.moe.w13.weight_scale_vec4"), sv4, SafeDType::U8, LayerPrecision::Nvfp4, true, "nvfp4_scale_vec4")?;
                }

                let mut b_w2 = vec![0u8; w2_repacked.len()];
                let mut b_s2 = vec![0u8; w2_scale.len()];
                let mut b_s2_2 = vec![0u8; w2_scale2.len()];
                w2_repacked.copy_to_host(&mut b_w2)?;
                w2_scale.copy_to_host(&mut b_s2)?;
                w2_scale2.copy_to_host(&mut b_s2_2)?;
                let b_v4_2 = match w2_vec4 {
                    Some(v) => {
                        let mut buf = vec![0u8; v.len()];
                        v.copy_to_host(&mut buf)?;
                        Some(buf)
                    }
                    None => None,
                };
                builder.write_nvfp4_moe_w2(
                    l,
                    &Nvfp4PackedRecord {
                        weight_repacked: &b_w2,
                        weight_shape: vec![b_w2.len()],
                        scale_humming: &b_s2,
                        scale_shape: vec![b_s2.len()],
                        scale2: 1.0,
                        scale2_vec: Some(bytemuck::cast_slice(&b_s2_2)),
                        weight_vec4: b_v4_2.as_deref(),
                        vec4_shape: b_v4_2.as_ref().map(|v| vec![v.len()]),
                    },
                )?;
                if let Some(sv4) = w2_scale_vec4 {
                    pack_write_dev_buf(&mut builder, &mut stage, &format!("layers.{l}.moe.w2.weight_scale_vec4"), sv4, SafeDType::U8, LayerPrecision::Nvfp4, true, "nvfp4_scale_vec4")?;
                }
                moe_meta.push(Qwen4PackMoeMeta {
                    is_nvfp4: true,
                    has_vec4: w13_vec4.is_some()
                        && w13_scale_vec4.is_some()
                        && w2_vec4.is_some()
                        && w2_scale_vec4.is_some(),
                    shared_inter_local: layer.moe.shared_inter_local,
                    w13_bs_humming: false,
                    w2_bs_humming: false,
                    has_w2_i8: false,
                    has_w2_fp16_only: false,
                    fallback_w13_ids: Vec::new(),
                    fallback_w2_ids: Vec::new(),
                });
            }
            MoeRoutedExperts::Int8Group128 {
                w13_qweight,
                w13_scale,
                w13_bs_humming,
                w2_qweight,
                w2_scale,
                w2_bs_humming,
                fallback_w13_fp16,
                fallback_w2_fp16,
                w2_fp16_only,
            } => {
                pack_write_dev_buf(&mut builder, &mut stage, &format!("{mpfx}.w13_q"), w13_qweight, SafeDType::I8, LayerPrecision::Fp8, true, "int8_g128_expert_flat")?;
                pack_write_dev_buf(&mut builder, &mut stage, &format!("{mpfx}.w13_s"), w13_scale, SafeDType::F32, LayerPrecision::Fp32, true, "int8_g128_expert_scale")?;
                if let (Some(w2q), Some(w2s)) = (w2_qweight, w2_scale) {
                    pack_write_dev_buf(&mut builder, &mut stage, &format!("{mpfx}.w2_q"), w2q, SafeDType::I8, LayerPrecision::Fp8, true, "int8_g128_expert_flat")?;
                    pack_write_dev_buf(&mut builder, &mut stage, &format!("{mpfx}.w2_s"), w2s, SafeDType::F32, LayerPrecision::Fp32, true, "int8_g128_expert_scale")?;
                }
                if let Some(w2f) = w2_fp16_only {
                    pack_write_dev_buf(&mut builder, &mut stage, &format!("{mpfx}.w2_fp16"), w2f, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                }
                let mut fb13_ids = Vec::with_capacity(fallback_w13_fp16.len());
                for &(eid, ref buf) in fallback_w13_fp16 {
                    fb13_ids.push(eid);
                    pack_write_dev_buf(&mut builder, &mut stage, &format!("{mpfx}.fb_w13.{eid}"), buf, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                }
                let mut fb2_ids = Vec::with_capacity(fallback_w2_fp16.len());
                for &(eid, ref buf) in fallback_w2_fp16 {
                    fb2_ids.push(eid);
                    pack_write_dev_buf(&mut builder, &mut stage, &format!("{mpfx}.fb_w2.{eid}"), buf, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                }
                moe_meta.push(Qwen4PackMoeMeta {
                    is_nvfp4: false,
                    has_vec4: false,
                    shared_inter_local: layer.moe.shared_inter_local,
                    w13_bs_humming: *w13_bs_humming,
                    w2_bs_humming: *w2_bs_humming,
                    has_w2_i8: w2_qweight.is_some() && w2_scale.is_some(),
                    has_w2_fp16_only: w2_fp16_only.is_some(),
                    fallback_w13_ids: fb13_ids,
                    fallback_w2_ids: fb2_ids,
                });
            }
        }
        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{mpfx}.shared_w13"), &layer.moe.shared_w13)?;
        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{mpfx}.shared_w2"), &layer.moe.shared_w2)?;
    }

    let manifest_meta = Qwen4PackManifestMeta {
        schema_version: QWEN4_PACK_SCHEMA_VERSION,
        is_qwen4_fp8,
        vocab_size,
        vocab_offset,
        vocab_end,
        num_layers: layers.len(),
        ple_layer_idx,
        has_ple: ple_weights.is_some(),
        has_lm_head_qpn4: lm_head_qpn4.is_some(),
        has_skinny_vec4,
        final_hc_is_split,
        layer_hc_split,
        layer_is_gdn,
        gdn_in_proj_kind,
        qsa_meta,
        moe_meta,
        dense_kinds,
        quant_summary: Qwen4PackQuantSummary {
            quantized_tensors: quant_summary.quantized_tensors,
            w8a16_tensors: quant_summary.w8a16_tensors,
            fp16_fallback_tensors: quant_summary.fp16_fallback_tensors,
            sqnr_count: quant_summary.sqnr_count,
            sqnr_sum_db: quant_summary.sqnr_sum_db,
            min_sqnr_db: quant_summary.min_sqnr_db,
            saved_vram_bytes: quant_summary.saved_vram_bytes,
        },
    };
    let meta_json = serde_json::to_vec(&manifest_meta)
        .map_err(|e| Sm75Error::Loader(format!("serialize Qwen4 .sm75pack meta failed: {e}")))?;
    builder.write_raw_tensor(&PackTensorInput {
        name: QWEN4_PACK_META_ENTRY.to_string(),
        dtype: SafeDType::U8,
        shape: vec![meta_json.len()],
        precision: LayerPrecision::Fp16,
        repacked_for_sm75: true,
        bs_is_humming_layout: false,
        scale2: None,
        sqnr_fallback_flags: 0,
        failed_experts: Vec::new(),
        quant_kind: "qwen4_pack_meta_v1".to_string(),
        data: &meta_json,
    })?;

    let info = builder.commit()?;
    tracing::info!(
        rank,
        entries = info.entries_written,
        pack_mib = info.file_bytes / (1024 * 1024),
        elapsed_ms = format_args!("{:.1}", info.elapsed_ms),
        path = %info.path.display(),
        "committed Qwen4 .sm75pack v2 warm-restart cache"
    );
    Ok(Some(info.file_bytes))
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
            && env_skinny_moe_nvfp4_enabled(total_vram)
            && aot.has_skinny_moe_nvfp4()
            && (2 * moe_local_inter) % 32 == 0
            && QWEN4_HIDDEN_SIZE % 32 == 0
            && moe_local_inter % 32 == 0
            && should_enable_skinny_vec4(free_before_weights, est_vec4_bytes, tp);

        // Probe `.sm75pack` v2 warm-restart cache (P1-04: use `aot.abi_version()` as base ABI version!).
        let pack_abi_version: u32 = (aot.abi_version().max(0) as u32)
            | (u32::from(use_skinny_vec4) << 8)
            | (u32::from(config.lm_head_certify_qpn4) << 9);
        let pack_spec = ModelPackSpec::from_config(
            &config,
            pack_abi_version,
            has_humming_int8,
            decode_w8a8,
        );
        let pack_key_opt = match compute_model_pack_key(&pack_spec) {
            Ok(k) => Some(k),
            Err(err) => {
                if rank == 0 {
                    tracing::warn!(error = %err, "unable to compute .sm75pack cache key; proceeding with cold load");
                }
                None
            }
        };
        let hydrated_opt = if let Some(ref pk) = pack_key_opt {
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
        };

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
            gdn_count,
            qsa_count,
            pack_cache_status,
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
                h.gdn_count,
                h.qsa_count,
                Some(h.pack_status),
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
                decode_linear_row_ranges_f16(&inspector, &embed_name, &[(vocab_offset, vocab_end)])?;
            let embed_tokens = upload_f16(&runtime, &embed_f16)?;

            let lm_head_name = inspector
                .resolve_first_present(&["lm_head.weight", &format!("{lp}lm_head.weight")])
                .unwrap_or_else(|| embed_name.clone());
            let (lm_head_host, lm_n, lm_k) =
                decode_linear_row_ranges_host(&inspector, &lm_head_name, &[(vocab_offset, vocab_end)])?;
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
                let (mut kv_cat, _, _) = decode_linear_row_ranges_f16(
                    &inspector,
                    &format!("{ple_prefix}key_proj.weight"),
                    &[(0, QWEN4_HC_HIDDEN)],
                )?;
                let (val_f16, _, _) = decode_linear_row_ranges_f16(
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

            // 4. Load all 40 layers (GDN / QSA + HC + NVFP4 MoE + Shared Expert).
            let mut layers = Vec::with_capacity(num_layers);
            let mut gdn_count = 0usize;
            let mut qsa_count = 0usize;

            for l in 0..num_layers {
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
                        rank,
                        gdn_q_heads,
                        gdn_v_heads,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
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
                        rank,
                        qsa_q_heads,
                        qsa_kv_rank,
                        qsa_kv_heads,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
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
                        rank as u32,
                        &mut quant_summary,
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
                    )?
                };

                layers.push(LayerWeights {
                    attn_hc,
                    attn,
                    mlp_hc,
                    moe,
                });
            }

            stream.synchronize()?;
            // Release kernel page cache for GPU-weight safetensors files (keeps host RAM clean for resident PLE!).
            inspector.advise_dontneed_loaded_shards();
            drop(inspector);

            // Best-effort atomic `.sm75pack` v2 commit for `< 10s` warm restarts (never fails cold load!).
            let pack_cache_status = if let Some(ref pk) = pack_key_opt {
                let (free_now, _) = runtime.mem_get_info(device_id).unwrap_or((0, 0));
                let est_pack_bytes = free_before_weights.saturating_sub(free_now).max(64 * 1024 * 1024) as u64;
                let committed_bytes = match try_commit_qwen4_to_pack(
                    &pack_spec,
                    pk,
                    rank,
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
                    &quant_summary,
                    est_pack_bytes,
                ) {
                    Ok(Some(b)) => b,
                    Ok(None) => 0,
                    Err(err) => {
                        tracing::warn!(rank, error = %err, "best-effort .sm75pack commit skipped");
                        0
                    }
                };
                Some(pack_cache_miss_status(
                    pk.short_hex(),
                    t0.elapsed().as_secs_f64() * 1000.0,
                    committed_bytes,
                ))
            } else {
                None
            };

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
                gdn_count,
                qsa_count,
                pack_cache_status,
            )
        };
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

        // 6. Allocate StaticArena + compact static Int8ActScratch (<= 16.5 MiB/GPU) BEFORE KV sizing.
        drop(ctx.arena);
        let max_bt = (config.max_num_batched_tokens as usize).max(128);
        let needed_arena =
            (max_bt * 36_864 * 2 + 256 * 1024 * 1024).clamp(128 * 1024 * 1024, 512 * 1024 * 1024);
        let arena = StaticArena::new(&runtime, needed_arena)?;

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
        let int8_act_scratch =
            Int8ActScratch::allocate(&runtime, need_w8a8_scratch, need_hc_partial, max_bt)?;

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
                    if matches!(w.qkv, QsaQkvWeights::FusedInt8 { .. })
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

        // 9. Allocate fixed recurrent state pools (widened by `max_spec_slots` when spec active!).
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
        let max_pool3_slots = resolve_pool3_max_slots(DEFAULT_QWEN4_POOL3_MAX_SLOTS);
        let pool3_reserved_bytes = Pool3GpuCheckpointBank::bytes_for_slots(
            gdn_pools.len(),
            gdn_v_heads,
            gdn_conv_ch,
            ple_conv_state.is_some(),
            max_pool3_slots,
        );
        let comp_page_size = (QWEN4_QSA_PAGE_SIZE * dcp) / QWEN4_QSA_COMPRESS_RATIO;
        let (free_for_kv, total_mem) = runtime.mem_get_info(device_id)?;
        let used_now = total_mem.saturating_sub(free_for_kv);
        let target_total = ((total_mem as f64) * (config.gpu_memory_utilization as f64)) as usize;
        let safety_headroom = 384 * 1024 * 1024usize;
        // G06: Reserve 960 MiB on rank 0 BEFORE KV pool sizing when Vision ViT is enabled so lazy/eager
        // ViT weights + 64 MiB ViT StaticArena never OOM after the unlocked KV pool claims VRAM!
        let vision_reserved_bytes = if config.vision_enabled && rank == 0 && vision_prefix.is_some() {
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
        let mut qsa_idx_dims: Vec<Option<usize>> = Vec::with_capacity(qsa_count);
        for layer in &layers {
            if let AttentionBlockWeights::Qsa { ref w, .. } = layer.attn {
                if let Some(ref idxw) = w.indexer {
                    // Lossless FP16 1-head MQA compressed-4 K cache (`comp_page_size` rows/block)
                    let b = comp_page_size * idxw.idx_dim * 2;
                    idx_block_bytes_total += b;
                    qsa_idx_dims.push(Some(idxw.idx_dim));
                } else {
                    qsa_idx_dims.push(None);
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
        for idx_dim_opt in qsa_idx_dims {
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
                let one_comp_block_bytes = comp_page_size * id * 2;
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
            qsa_pools.push(QsaPagedKvPool {
                k_cache,
                v_cache,
                compressed_k_cache,
                raw_k_ring,
                idx_dim,
            });
        }
        stream.synchronize()?;

        // 11. Allocate persistent unbounded DecodeGraphIO + EagerPinnedStaging outside StaticArena.
        //     Covers `1..max_graph_ctx` (up to `max_model_len` or 512K auto) with ZERO 64K cliff!
        let pool_max_tokens = num_kv_blocks * QWEN4_QSA_PAGE_SIZE * dcp;
        let max_graph_ctx = if config.max_model_len > 0 {
            (config.max_model_len as usize).min(pool_max_tokens)
        } else {
            pool_max_tokens.min(MAX_AUTO_DECODE_GRAPH_CTX)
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
        let eager_pins = EagerPinnedStaging::new(&runtime, max_bt)?;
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
        let ple_ready_ev = runtime.create_event()?;
        let verify_done_ev = runtime.create_event()?;
        let split_verify_enabled = env_split_verify_graph_enabled()
            && config.enable_cuda_graph
            && runtime.backend() == CudaBackend::RealCuda
            && ple_weights.is_some()
            && ctx.real_ple_table.is_some();

        let profile_enabled = config.profile_layers
            || std::env::var("SM75_PROFILE_LAYERS").as_deref() == Ok("1");
        let profile_disable_graph =
            std::env::var("SM75_PROFILE_DISABLE_GRAPH").as_deref() == Ok("1");
        let enable_p2p_dma =
            std::env::var("SM75_ENABLE_P2P_DMA").ok().as_deref() == Some("1");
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

        let (free_final, _) = runtime.mem_get_info(device_id)?;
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
            profile_layers = profile_enabled,
            free_vram_mib = free_final / (1024 * 1024),
            p2p_peers_ready = ctx.p2p_buffers.as_ref().is_some_and(|p| p.peers_initialized),
            "Qwen4FullGpuRunner (R1B SM75 INT8 + R1A compress4 + unbounded graph) ready on GPU"
        );

        let mut pool3_bank = Pool3GpuCheckpointBank::new(
            gdn_pools.len(),
            gdn_v_heads,
            gdn_conv_ch,
            ple_conv_state.is_some(),
            max_pool3_slots,
            tp,
        );
        let shared_ns = pool3_namespace_hash(
            &config.model_path,
            config.arch,
            config.kv_dtype,
            tp,
            dcp,
            gdn_pools.len(),
            0, // Cross-island shared Pool 3 cache intentionally ignores physical device_id.
        );
        pool3_bank.set_shared_cache_key(
            shared_ns,
            rank,
            shared_pool3_budget_bytes_per_rank(tp),
        );
        if let Some(ref base) = config.disk_kv_offload_dir {
            let trimmed = base.trim();
            if !trimmed.is_empty() && config.disk_kv_offload_gib > 0.0 {
                let ns = pool3_namespace_hash(
                    &config.model_path,
                    config.arch,
                    config.kv_dtype,
                    tp,
                    dcp,
                    gdn_pools.len(),
                    device_id,
                );
                let p3_dir = std::path::PathBuf::from(trimmed)
                    .join(format!("pool3-ns-{ns:016x}-dev{device_id}-rank-{rank}"));
                pool3_bank.set_disk_dir(Some(p3_dir));
            }
        }
        let eager_vision = std::env::var("SM75_EAGER_LOAD_VISION")
            .ok()
            .as_deref()
            == Some("1");
        // G06: Gate eager Vision load strictly on `config.vision_enabled && rank == 0` with `device_id`.
        let vision_encoder = if eager_vision
            && config.vision_enabled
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
            )?
        } else {
            None
        };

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
            runtime,
            aot,
            stream,
            copy_stream,
            ple_ready_ev,
            verify_done_ev,
            cublas: Arc::new(Mutex::new(cublas)),
            arena,
            nccl_comm: ctx.nccl_comm,
            p2p_buffers: ctx.p2p_buffers,
            dcp_ws,
            tp_sync,
            ple_table: ctx.real_ple_table,
            embed_tokens,
            lm_head_tp,
            lm_head_qpn4,
            final_hc_mixer,
            ple_weights,
            layers,
            fp8_lut,
            humming_locks,
            d_neg_one_i32,
            int8_act_scratch,
            gdn_qkvz_split_tbl,
            qsa_qkv_split_tbl,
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
            vision_encoder: Mutex::new(vision_encoder),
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
            profiler,
            enable_p2p_dma,
            dump_layer_stats,
            slot_owner: vec![None; max_seq_slots],
            slot_uploaded_bt_len: vec![0; max_seq_slots],
            seq_seen_tokens: (0..max_seq_slots).map(|_| HashSet::new()).collect(),
            ple_gather_buf: Vec::new(),
            host_ple_f16: Vec::new(),
            weights_vram_bytes,
            kv_vram_bytes,
        })
    }

    pub fn pack_cache_status(&self) -> Option<&PackCacheStatus> {
        self.pack_cache_status.as_ref()
    }

    pub fn checkpoint_kind(&self) -> CheckpointKind {
        self.checkpoint_kind
    }

    pub fn allocated_kv_blocks(&self) -> u64 {
        self.num_kv_blocks
    }

    pub fn weights_vram_bytes(&self) -> u64 {
        self.weights_vram_bytes
    }

    pub fn kv_vram_bytes(&self) -> u64 {
        self.kv_vram_bytes
    }

    /// Save live GDN SSM/Conv + PLE Conv recurrent state into GPU Pool3 `ckpt_slot`, recording
    /// optional `block_hash` for Host-RAM spill tracking.
    pub fn save_pool3_checkpoint_with_hash(
        &mut self,
        live_slot: usize,
        ple_live_slot: usize,
        ckpt_slot: usize,
        token_offset: i32,
        block_hash: Option<u64>,
    ) -> Result<()> {
        self.runtime.set_device(self.device_id)?;
        let slot = live_slot % self.max_seq_slots;
        let ple_slot = ple_live_slot % self.max_seq_slots;
        self.pool3_bank
            .ensure_slot(&self.runtime, &self.stream, ckpt_slot)?;
        let ssm_bytes = self.pool3_bank.gdn_ssm_slot_bytes();
        let live_ssm_stride = self.max_spec_slots * ssm_bytes;
        let conv_bytes = self.pool3_bank.gdn_conv_slot_bytes();
        let live_conv_stride = self.gdn_conv_state_len * self.gdn_conv_ch * 2;

        unsafe {
            for (gdn_idx, pool) in self.gdn_pools.iter().enumerate() {
                let s_src =
                    (pool.ssm_state.as_ptr() as *const u8).add(slot * live_ssm_stride) as *const c_void;
                let s_dst = (self.pool3_bank.gdn_ssm[gdn_idx].raw_mut_ptr() as *mut u8)
                    .add(ckpt_slot * ssm_bytes) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(s_dst, s_src, ssm_bytes, &self.stream)?;

                let c_src =
                    (pool.conv_state.as_ptr() as *const u8).add(slot * live_conv_stride) as *const c_void;
                let c_dst = (self.pool3_bank.gdn_conv[gdn_idx].raw_mut_ptr() as *mut u8)
                    .add(ckpt_slot * conv_bytes) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(c_dst, c_src, conv_bytes, &self.stream)?;
            }
            if let (Some(ref ple_live), Some(ref ple_ckpt)) =
                (&self.ple_conv_state, &self.pool3_bank.ple_conv)
            {
                let ple_bytes = self.pool3_bank.ple_conv_slot_bytes();
                let live_ple_stride = self.ple_state_buf_len * QWEN4_HC_HIDDEN * 2;
                let p_src =
                    (ple_live.as_ptr() as *const u8).add(ple_slot * live_ple_stride) as *const c_void;
                let p_dst = (ple_ckpt.raw_mut_ptr() as *mut u8).add(ckpt_slot * ple_bytes)
                    as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(p_dst, p_src, ple_bytes, &self.stream)?;
            }
        }
        self.pool3_bank
            .mark_committed_with_hash(ckpt_slot, token_offset, block_hash);
        Ok(())
    }

    /// Save live GDN SSM/Conv + PLE Conv recurrent state from `live_slot` into GPU Pool3 `ckpt_slot`.
    pub fn save_pool3_checkpoint(
        &mut self,
        live_slot: usize,
        ckpt_slot: usize,
        token_offset: i32,
    ) -> Result<()> {
        self.save_pool3_checkpoint_with_hash(live_slot, live_slot, ckpt_slot, token_offset, None)
    }

    /// Restore a Pool3 GDN + PLE checkpoint: if `from_host_payload` or GPU `ckpt_slot` does not
    /// hold `block_hash`, uploads from `host_spill` via real `memcpy_h2d_async`; then when
    /// `gdn_state_slot >= 0`, copies GPU `ckpt_slot` -> live `(gdn_state_slot, ple_state_slot)`.
    pub fn restore_pool3_checkpoint_with_hash(
        &mut self,
        block_hash: Option<u64>,
        ckpt_slot: usize,
        gdn_state_slot: i32,
        ple_state_slot: i32,
        from_host_payload: bool,
    ) -> Result<bool> {
        self.runtime.set_device(self.device_id)?;
        let req_hash = block_hash.filter(|&h| h != 0);
        let gpu_matches = match req_hash {
            Some(h) => self.pool3_bank.gpu_slot_matches_hash(ckpt_slot, h),
            None => self.pool3_bank.has_committed(ckpt_slot, -1),
        };
        let need_host = !gpu_matches || (from_host_payload && req_hash.is_none());
        if need_host {
            let ok = self.pool3_bank.restore_host_to_gpu_slot(
                &self.runtime,
                &self.stream,
                block_hash,
                ckpt_slot,
            )?;
            if !ok {
                return Ok(false);
            }
        }
        if let Some(h) = req_hash {
            if !self.pool3_bank.gpu_slot_matches_hash(ckpt_slot, h) {
                return Ok(false);
            }
        } else if !self.pool3_bank.has_committed(ckpt_slot, -1) {
            return Ok(false);
        }
        if gdn_state_slot < 0 {
            return Ok(true);
        }
        let slot = (gdn_state_slot as usize) % self.max_seq_slots;
        let ple_slot = if ple_state_slot >= 0 {
            (ple_state_slot as usize) % self.max_seq_slots
        } else {
            slot
        };
        let ssm_bytes = self.pool3_bank.gdn_ssm_slot_bytes();
        let live_ssm_stride = self.max_spec_slots * ssm_bytes;
        let conv_bytes = self.pool3_bank.gdn_conv_slot_bytes();
        let live_conv_stride = self.gdn_conv_state_len * self.gdn_conv_ch * 2;

        unsafe {
            for (gdn_idx, pool) in self.gdn_pools.iter().enumerate() {
                let s_src = (self.pool3_bank.gdn_ssm[gdn_idx].as_ptr() as *const u8)
                    .add(ckpt_slot * ssm_bytes) as *const c_void;
                let s_dst = (pool.ssm_state.raw_mut_ptr() as *mut u8).add(slot * live_ssm_stride)
                    as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(s_dst, s_src, ssm_bytes, &self.stream)?;

                let c_src = (self.pool3_bank.gdn_conv[gdn_idx].as_ptr() as *const u8)
                    .add(ckpt_slot * conv_bytes) as *const c_void;
                let c_dst = (pool.conv_state.raw_mut_ptr() as *mut u8)
                    .add(slot * live_conv_stride) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(c_dst, c_src, conv_bytes, &self.stream)?;
            }
            if let (Some(ref ple_live), Some(ref ple_ckpt)) =
                (&self.ple_conv_state, &self.pool3_bank.ple_conv)
            {
                let ple_bytes = self.pool3_bank.ple_conv_slot_bytes();
                let live_ple_stride = self.ple_state_buf_len * QWEN4_HC_HIDDEN * 2;
                let p_src =
                    (ple_ckpt.as_ptr() as *const u8).add(ckpt_slot * ple_bytes) as *const c_void;
                let p_dst = (ple_live.raw_mut_ptr() as *mut u8).add(ple_slot * live_ple_stride)
                    as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(p_dst, p_src, ple_bytes, &self.stream)?;
            }
        }
        Ok(true)
    }

    /// Restore committed GPU Pool3 `ckpt_slot` GDN SSM/Conv + PLE Conv into live `live_slot`.
    /// Returns `Ok(true)` if the slot was committed and restored, `Ok(false)` otherwise.
    pub fn restore_pool3_checkpoint(
        &mut self,
        live_slot: usize,
        ckpt_slot: usize,
    ) -> Result<bool> {
        self.restore_pool3_checkpoint_with_hash(
            None,
            ckpt_slot,
            live_slot as i32,
            live_slot as i32,
            false,
        )
    }

    /// Spill an occupied GPU Pool3 `ckpt_slot` to Host RAM via D2H before releasing `ckpt_slot`.
    pub fn evict_pool3_checkpoint_with_hash(
        &mut self,
        block_hash: Option<u64>,
        ckpt_slot: usize,
    ) -> Result<bool> {
        self.runtime.set_device(self.device_id)?;
        self.pool3_bank
            .spill_slot_to_host(&self.runtime, &self.stream, block_hash, ckpt_slot)
    }

    /// Evict a Pool3 GPU checkpoint slot (spilling to Host RAM first if occupied) so it can be
    /// reused for a new prefix hash.
    pub fn evict_pool3_checkpoint(&mut self, ckpt_slot: usize) {
        let _ = self.evict_pool3_checkpoint_with_hash(None, ckpt_slot);
    }

    /// Execute scheduler-planned `Pool3CheckpointOp` operations (`Save`, `Restore`, `Evict`)
    /// directly on this rank's live GDN + PLE recurrent pools with real Host-RAM D2H/H2D spill.
    pub fn execute_pool3_ops(&mut self, ops: &[Pool3CheckpointOp]) -> Result<usize> {
        let mut executed = 0usize;
        for op in ops {
            match op {
                Pool3CheckpointOp::Save {
                    block_hash,
                    gdn_state_slot,
                    ple_state_slot,
                    ckpt_slot,
                    token_offset,
                    ..
                } => {
                    if *gdn_state_slot >= 0 && *ckpt_slot >= 0 {
                        let ple_live = if *ple_state_slot >= 0 {
                            *ple_state_slot as usize
                        } else {
                            *gdn_state_slot as usize
                        };
                        self.save_pool3_checkpoint_with_hash(
                            *gdn_state_slot as usize,
                            ple_live,
                            *ckpt_slot as usize,
                            *token_offset as i32,
                            Some(*block_hash),
                        )?;
                        executed += 1;
                    }
                }
                Pool3CheckpointOp::Restore {
                    seq_id,
                    block_hash,
                    gdn_state_slot,
                    ple_state_slot,
                    ckpt_slot,
                    from_host_payload,
                    ..
                } => {
                    if *ckpt_slot >= 0 {
                        if self.restore_pool3_checkpoint_with_hash(
                            Some(*block_hash),
                            *ckpt_slot as usize,
                            *gdn_state_slot,
                            *ple_state_slot,
                            *from_host_payload,
                        )? {
                            if *gdn_state_slot >= 0 {
                                let slot = (*gdn_state_slot as usize) % self.max_seq_slots;
                                self.clear_non_ckpt_slot_state(slot, *seq_id)?;
                            }
                            executed += 1;
                        }
                    }
                }
                Pool3CheckpointOp::Evict {
                    block_hash,
                    ckpt_slot,
                } => {
                    if *ckpt_slot >= 0 {
                        if self.evict_pool3_checkpoint_with_hash(
                            Some(*block_hash),
                            *ckpt_slot as usize,
                        )? {
                            executed += 1;
                        }
                    }
                }
            }
        }
        Ok(executed)
    }

    /// Exact serialized byte payload of one physical KV block across all QSA layers on this rank
    /// (Pool1 K + Pool1 V + optional Pool2 `compressed_k_cache` block).
    pub fn kv_block_payload_bytes_per_rank(&self) -> usize {
        let kv_row_bytes: usize = match self.kv_dtype {
            KvCacheDType::Fp16 => 256 * 2,
            KvCacheDType::Fp8 => 256,
            KvCacheDType::Nvfp4 => 144,
        };
        let kv_one_block = QWEN4_QSA_PAGE_SIZE * self.qsa_kv_heads * kv_row_bytes;
        let comp_page_size = (QWEN4_QSA_PAGE_SIZE * self.dcp) / QWEN4_QSA_COMPRESS_RATIO;
        self.qsa_pools
            .iter()
            .map(|p| {
                let comp = if p.compressed_k_cache.is_some() {
                    comp_page_size * p.idx_dim * 2
                } else {
                    0
                };
                kv_one_block * 2 + comp
            })
            .sum()
    }

    /// Execute real async pinned-DMA KV block transfers (`GpuToCpu` / `CpuToGpu`) against the
    /// 16 GiB `CpuKvOffloadStore`, copying every QSA layer's K/V/compressed-K pages and committing
    /// exact transferred bytes via `commit_saved_slot` / `commit_restored_slot`.
    pub fn execute_kv_block_transfers(
        &mut self,
        ops: &[KvBlockTransferOp],
        cpu_offload: Option<&CpuKvOffloadStore>,
    ) -> Result<usize> {
        if ops.is_empty() {
            return Ok(0);
        }
        self.runtime.set_device(self.device_id)?;
        let kv_row_bytes: usize = match self.kv_dtype {
            KvCacheDType::Fp16 => 256 * 2,
            KvCacheDType::Fp8 => 256,
            KvCacheDType::Nvfp4 => 144,
        };
        let kv_one_block = QWEN4_QSA_PAGE_SIZE * self.qsa_kv_heads * kv_row_bytes;
        let comp_page_size = (QWEN4_QSA_PAGE_SIZE * self.dcp) / QWEN4_QSA_COMPRESS_RATIO;
        let payload_per_rank = self.kv_block_payload_bytes_per_rank();
        let mut completed = Vec::with_capacity(ops.len());

        for op in ops {
            if op.data_copied || op.gpu_block_id < 0 || op.host_ptr_addr == 0 {
                continue;
            }
            let bid = op.gpu_block_id as usize;
            if (bid as u64) >= self.num_kv_blocks {
                return Err(Sm75Error::InvalidConfig(format!(
                    "KvBlockTransferOp gpu_block_id={bid} >= num_kv_blocks={}",
                    self.num_kv_blocks
                )));
            }
            let rank_base =
                compute_rank_kv_dma_offset(self.rank, self.tp, payload_per_rank, op.byte_len)?;

            let mut host_off = 0usize;
            unsafe {
                for pool in &self.qsa_pools {
                    let k_dev = (pool.k_cache.as_ptr() as *const u8).add(bid * kv_one_block);
                    let v_dev = (pool.v_cache.as_ptr() as *const u8).add(bid * kv_one_block);
                    match op.direction {
                        KvTransferDirection::GpuToCpu => {
                            let h_k = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                kv_one_block,
                            );
                            self.runtime.memcpy_d2h_async(
                                h_k,
                                k_dev as *const c_void,
                                &self.stream,
                            )?;
                            host_off += kv_one_block;

                            let h_v = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                kv_one_block,
                            );
                            self.runtime.memcpy_d2h_async(
                                h_v,
                                v_dev as *const c_void,
                                &self.stream,
                            )?;
                            host_off += kv_one_block;

                            if let Some(ref comp_k) = pool.compressed_k_cache {
                                let comp_bytes = comp_page_size * pool.idx_dim * 2;
                                let c_dev =
                                    (comp_k.as_ptr() as *const u8).add(bid * comp_bytes);
                                let h_c = std::slice::from_raw_parts_mut(
                                    (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                    comp_bytes,
                                );
                                self.runtime.memcpy_d2h_async(
                                    h_c,
                                    c_dev as *const c_void,
                                    &self.stream,
                                )?;
                                host_off += comp_bytes;
                            }
                        }
                        KvTransferDirection::CpuToGpu => {
                            let h_k = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                kv_one_block,
                            );
                            self.runtime.memcpy_h2d_async(
                                k_dev as *mut c_void,
                                h_k,
                                &self.stream,
                            )?;
                            host_off += kv_one_block;

                            let h_v = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                kv_one_block,
                            );
                            self.runtime.memcpy_h2d_async(
                                v_dev as *mut c_void,
                                h_v,
                                &self.stream,
                            )?;
                            host_off += kv_one_block;

                            if let Some(ref comp_k) = pool.compressed_k_cache {
                                let comp_bytes = comp_page_size * pool.idx_dim * 2;
                                let c_dev =
                                    (comp_k.as_ptr() as *const u8).add(bid * comp_bytes);
                                let h_c = std::slice::from_raw_parts(
                                    (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                    comp_bytes,
                                );
                                self.runtime.memcpy_h2d_async(
                                    c_dev as *mut c_void,
                                    h_c,
                                    &self.stream,
                                )?;
                                host_off += comp_bytes;
                            }
                        }
                    }
                }
            }
            completed.push((op.direction, op.block_hash, host_off));
        }

        if !completed.is_empty() {
            self.stream.synchronize()?;
            if let Some(store) = cpu_offload {
                for &(dir, hash, copied) in &completed {
                    match dir {
                        KvTransferDirection::GpuToCpu => {
                            store.commit_saved_slot(hash, copied)?;
                        }
                        KvTransferDirection::CpuToGpu => {
                            let _ = store.commit_restored_slot(hash, copied)?;
                        }
                    }
                }
            }
        }
        Ok(completed.len())
    }

    /// True when the checkpoint contains a vision encoder (`model.visual.*`).
    pub fn has_vision_encoder(&self) -> bool {
        self.vision_prefix.is_some()
    }

    fn ensure_vision_encoder_loaded(&self) -> Result<()> {
        if !self.config.vision_enabled {
            return Err(Sm75Error::Vision(
                "vision encoder is disabled by config.vision_enabled=false".to_string(),
            ));
        }
        let mut guard = self
            .vision_encoder
            .lock()
            .map_err(|_| Sm75Error::Internal("vision_encoder mutex poisoned".to_string()))?;
        if guard.is_some() {
            return Ok(());
        }
        if self.vision_prefix.is_none() {
            return Err(Sm75Error::Vision(
                "Qwen4 checkpoint has no vision encoder tensors".to_string(),
            ));
        }
        let inspector = RealCheckpointInspector::open(&self.config.model_path)?;
        let loaded = load_qwen_vision_transformer(
            &inspector,
            &self.runtime,
            &self.aot,
            self.device_id,
            self.vision_prefix.as_deref(),
            QWEN4_HIDDEN_SIZE,
            self.config.max_images_per_prompt.max(1),
        )?;
        *guard = loaded;
        Ok(())
    }

    /// Encode 1..=8 decoded images using the real SM75 GPU `Qwen3VisionTransformer`.
    pub fn encode_images(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        self.ensure_vision_encoder_loaded()?;
        let guard = self
            .vision_encoder
            .lock()
            .map_err(|_| Sm75Error::Internal("vision_encoder mutex poisoned".to_string()))?;
        let vit = guard
            .as_ref()
            .ok_or_else(|| Sm75Error::Vision("vision encoder unavailable".to_string()))?;
        vit.encode_images(images)
    }

    /// Encode 1..=8 decoded images and build 3D Interleaved-MRoPE positions + decode delta.
    pub fn encode_images_with_prompt_and_delta(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
    ) -> Result<(VisionBatch, i32)> {
        self.ensure_vision_encoder_loaded()?;
        let guard = self
            .vision_encoder
            .lock()
            .map_err(|_| Sm75Error::Internal("vision_encoder mutex poisoned".to_string()))?;
        let vit = guard
            .as_ref()
            .ok_or_else(|| Sm75Error::Vision("vision encoder unavailable".to_string()))?;
        vit.encode_images_with_prompt_and_delta(
            images,
            token_ids,
            DEFAULT_IMAGE_PAD_TOKEN_ID,
            DEFAULT_VISION_START_TOKEN_ID,
        )
    }

    fn ensure_mrope_cos_sin_cache(&mut self, needed_max_pos: usize) -> Result<*const f32> {
        let req_len = needed_max_pos.max(4096).next_power_of_two().min(524_288);
        if self.mrope_cos_sin_cache.is_none() || self.mrope_cache_max_pos < req_len {
            let host_cache = build_mrope_cos_sin_cache(
                req_len,
                QWEN4_QSA_ROTARY_DIM as u32,
                QWEN4_ROPE_THETA as f64,
            )?;
            let buf = upload_f32(&self.runtime, &host_cache)?;
            self.mrope_cos_sin_cache = Some(buf);
            self.mrope_cache_max_pos = req_len;
        }
        Ok(self
            .mrope_cos_sin_cache
            .as_ref()
            .map(|b| b.as_ptr() as *const f32)
            .unwrap_or(std::ptr::null()))
    }

    /// True if Direct UVA P2P (`1 <= num_tokens <= MAX_DECODE_GRAPH_TOKENS` (64),
    /// `hidden_size == 2048`) can service this decode / C=4 speculative verify step inside
    /// CUDA Graphs (P1-03: per-token arena handles `<= 64` = `P2P_PER_TOK_MAX_TOKENS`,
    /// covering `C=4` MTP4=20 tok & DFlash2-7=32 tok directly!).
    #[inline]
    fn can_use_p2p(&self, num_tokens: usize, hidden_size: usize) -> bool {
        if self.tp <= 1
            || num_tokens == 0
            || num_tokens > MAX_DECODE_GRAPH_TOKENS
            || hidden_size != QWEN4_HIDDEN_SIZE
        {
            return false;
        }
        if let Some(ref p2p) = self.p2p_buffers {
            p2p.peers_initialized && (num_tokens * hidden_size) <= p2p.max_elems
        } else {
            false
        }
    }

    /// Zero-cost optional diagnostic helper (`SM75_DUMP_LAYER_STATS=1`): syncs stream and dumps
    /// `l2_norm` + `first_4` values of the last token's `2048`-dim FP16 hidden state on rank 0.
    unsafe fn dump_hidden_stats(
        &self,
        tag: &str,
        dev_ptr: *const c_void,
        tok_idx: usize,
        row_stride_elems: usize,
        total_tokens: usize,
    ) -> Result<()> {
        let mut host_f16 = [0u16; QWEN4_HIDDEN_SIZE];
        let src = (dev_ptr as *const u8).add(tok_idx * row_stride_elems * 2) as *const c_void;
        self.runtime.memcpy_d2h_async(
            bytemuck::cast_slice_mut(&mut host_f16),
            src,
            &self.stream,
        )?;
        self.stream.synchronize()?;
        let mut sq = 0.0f64;
        for &bits in &host_f16 {
            let v = f16_bits_to_f32(bits) as f64;
            sq += v * v;
        }
        let l2_norm = sq.sqrt();
        let f0 = f16_bits_to_f32(host_f16[0]);
        let f1 = f16_bits_to_f32(host_f16[1]);
        let f2 = f16_bits_to_f32(host_f16[2]);
        let f3 = f16_bits_to_f32(host_f16[3]);
        tracing::info!(
            tag,
            tokens = total_tokens,
            tok_idx,
            l2_norm = format_args!("{:.6}", l2_norm),
            first_4 = format_args!("[{:.6}, {:.6}, {:.6}, {:.6}]", f0, f1, f2, f3),
            "[layer-stats]"
        );
        Ok(())
    }

    /// Clean all non-checkpoint per-slot state when restoring a Pool3 prefix checkpoint into `slot`
    /// (preserves the just-restored GDN SSM/Conv + PLE Conv states while eliminating stale
    /// `raw_k_ring`, `seq_seen_tokens`, `slot_uploaded_bt_len`, and speculative drafter KV ring).
    fn clear_non_ckpt_slot_state(&mut self, slot: usize, seq_id: SeqId) -> Result<()> {
        unsafe {
            zero_qsa_raw_k_rings_for_slot(&self.runtime, &self.stream, &self.qsa_pools, slot)?;
        }
        self.spec_drafter.reset_seq_slot(slot as u32);
        clear_slot_host_tracking(
            &mut self.slot_owner,
            &mut self.slot_uploaded_bt_len,
            &mut self.seq_seen_tokens,
            slot,
            seq_id,
        );
        Ok(())
    }

    /// Reset GDN + PLE recurrent states and speculative drafter KV ring for `slot`.
    fn reset_slot_state(&mut self, slot: usize, seq_id: SeqId) -> Result<()> {
        unsafe {
            if let Some(ref ple_st) = self.ple_conv_state {
                let bytes = self.ple_state_buf_len * QWEN4_HC_HIDDEN * 2;
                let ptr = (ple_st.raw_mut_ptr() as *mut u8).add(slot * bytes) as *mut c_void;
                self.runtime.memset_zero_async(ptr, bytes, &self.stream)?;
            }
            let conv_bytes = self.gdn_conv_state_len * self.gdn_conv_ch * 2;
            let ssm_bytes = self.max_spec_slots * self.gdn_v_heads * 128 * 128 * 4;
            for gp in &self.gdn_pools {
                let cptr =
                    (gp.conv_state.raw_mut_ptr() as *mut u8).add(slot * conv_bytes) as *mut c_void;
                let sptr =
                    (gp.ssm_state.raw_mut_ptr() as *mut u8).add(slot * ssm_bytes) as *mut c_void;
                self.runtime.memset_zero_async(cptr, conv_bytes, &self.stream)?;
                self.runtime.memset_zero_async(sptr, ssm_bytes, &self.stream)?;
            }
        }
        self.clear_non_ckpt_slot_state(slot, seq_id)
    }

    /// Compute DCP-interleaved KV slot mapping (`cp_interleave = 1`): token at logical `pos`
    /// stores to rank `pos % dcp == dcp_rank` at `local_pos = pos / dcp`, else `-1`.
    #[inline]
    fn compute_dcp_slot(&self, block_table: &[i32], pos: i32, global_slot: i64) -> i64 {
        compute_q4_dcp_slot(self.dcp, self.dcp_rank, block_table, pos, global_slot)
    }

    /// Rank 0 gathers PLE embeddings via zero-alloc `RealPleDiskTable::gather_tokens_from_prev2`
    /// and broadcasts across all TP ranks via `TpSyncState::broadcast_ple_buffer` (1 barrier pair).
    fn gather_and_broadcast_ple(&mut self, plan: &StepPlan) -> Result<()> {
        let Some(ref ple_tbl) = self.ple_table else {
            self.host_ple_f16.clear();
            return Ok(());
        };
        if self.rank == 0 {
            self.ple_gather_buf.clear();
            for seq in &plan.sequences {
                let start_pos = seq.context_len.saturating_sub(seq.token_ids.len() as u32);
                ple_tbl.gather_tokens_from_prev2(
                    &seq.token_ids,
                    start_pos,
                    seq.ple_prev2_tokens,
                    &mut self.ple_gather_buf,
                )?;
            }
            self.tp_sync.broadcast_ple_buffer(
                0,
                Some(&self.ple_gather_buf),
                &mut self.host_ple_f16,
            );
        } else {
            self.tp_sync
                .broadcast_ple_buffer(self.rank as u32, None, &mut self.host_ple_f16);
        }
        Ok(())
    }

    /// Execute TP AllReduce Sum (`FP16 [num_tokens, hidden_size]`):
    /// - `tp <= 1`: zero-overhead D2D copy if `in_ptr != out_ptr`.
    /// - `elems <= p2p.max_elems` with initialized P2P peers: Direct UVA P2P (`1-CTA` for `<= 32768`,
    ///   2-Stage Hierarchical PIX+NODE for `32769..p2p.max_elems` — covers all decode graphs & `T <= 1024`).
    /// - `elems > p2p.max_elems` outside CUDA Graph with NCCL: ONE single-shot `NcclComm::all_reduce_f16`
    ///   instead of multi-tile P2P chunks.
    /// - Fallback (in CUDA Graph or without NCCL): balanced multi-tile Hierarchical PIX+NODE P2P.
    unsafe fn tp_allreduce_fp16(
        &self,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_tokens: usize,
        hidden_size: usize,
        in_cuda_graph: bool,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        let elems = num_tokens * hidden_size;
        if self.tp <= 1 {
            if in_ptr != out_ptr as *const c_void {
                self.runtime
                    .memcpy_d2d_async(out_ptr, in_ptr, elems * 2, &self.stream)?;
            }
            return Ok(());
        }

        // R1A-6A: Keep Direct UVA P2P strictly for per-token multi-CTA decode (`T <= 16, H == 2048`);
        // route `T > 16` outside CUDA Graph directly to ONE single-shot `NcclComm::all_reduce_f16`!
        let p2p_per_tok_ok = self.can_use_p2p(num_tokens, hidden_size);
        if !p2p_per_tok_ok && !in_cuda_graph && self.runtime.has_nccl() {
            if let Some(ref comm_lock) = self.nccl_comm {
                let comm = comm_lock.lock().map_err(|_| {
                    Sm75Error::Internal(
                        "NcclComm mutex poisoned during prefill AllReduce".to_string(),
                    )
                })?;
                return comm.all_reduce_f16(in_ptr, out_ptr, elems, &self.stream);
            }
        }

        if let Some(ref p2p) = self.p2p_buffers {
            if p2p.peers_initialized && p2p.max_elems >= hidden_size {
                if elems <= p2p.max_elems {
                    let args = p2p.build_args(
                        in_ptr,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        out_ptr,
                        num_tokens as i64,
                        hidden_size as i32,
                        QWEN4_RMS_EPS,
                    );
                    if elems <= 32_768 && (elems % 8) == 0 {
                        match self.aot.p2p_allreduce_hc_combine_norm_fp16(
                            &args,
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            0,
                            self.stream.raw(),
                        ) {
                            Ok(()) => return Ok(()),
                            Err(Sm75Error::AotKernel {
                                status: SM75_ERR_UNSUPPORTED,
                                ..
                            }) => {}
                            Err(err) => return Err(err),
                        }
                    }
                    return self
                        .aot
                        .p2p_allreduce_fp16_residual_rmsnorm(&args, self.stream.raw());
                }

                // Balanced chunking fallback when NCCL is unavailable or inside a CUDA Graph.
                let max_chunk_toks = (p2p.max_elems / hidden_size).max(1);
                let num_chunks = num_tokens.div_ceil(max_chunk_toks);
                let base_toks = num_tokens / num_chunks;
                let rem_toks = num_tokens % num_chunks;
                let mut offset = 0usize;
                for c in 0..num_chunks {
                    let ct = base_toks + usize::from(c < rem_toks);
                    let byte_off = offset * hidden_size * 2;
                    let args = p2p.build_args(
                        (in_ptr as *const u8).add(byte_off) as *const c_void,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        (out_ptr as *mut u8).add(byte_off) as *mut c_void,
                        ct as i64,
                        hidden_size as i32,
                        QWEN4_RMS_EPS,
                    );
                    self.aot
                        .p2p_allreduce_fp16_residual_rmsnorm(&args, self.stream.raw())?;
                    offset += ct;
                }
                return Ok(());
            }
        }

        Err(Sm75Error::Cuda {
            code: -1,
            msg: format!(
                "TP={} AllReduce requires initialized P2P peers or NcclComm",
                self.tp
            ),
        })
    }

    /// Prefill HC-SP ReduceScatter Sum (`FP16 [tp * shard_elems] -> [shard_elems]`):
    /// routes directly to fast auto-NCCL `NcclComm::reduce_scatter_f16` by default;
    /// opt-in `SM75_ENABLE_P2P_DMA=1` enables Copy-Engine DMA Hierarchical PIX+NODE RS.
    unsafe fn hc_sp_reduce_scatter_f16(
        &self,
        send_ptr: *const c_void,
        recv_ptr: *mut c_void,
        shard_elems: usize,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        if self.enable_p2p_dma {
            if let Some(ref p2p) = self.p2p_buffers {
                if p2p.prefill_peers_initialized
                    && shard_elems <= p2p.prefill_slot_elems
                    && self.aot.has_p2p_dma_collectives()
                {
                    let epoch = p2p.next_prefill_epoch();
                    return self.aot.p2p_dma_reducescatter_fp16(
                        send_ptr,
                        recv_ptr,
                        p2p.prefill_peer_buf_ptrs_host.as_ptr(),
                        p2p.prefill_peer_flag_ptrs.as_ptr() as *const u64,
                        p2p.prefill_staging.raw_mut_ptr(),
                        p2p.prefill_flags.raw_mut_ptr() as *mut u32,
                        epoch,
                        shard_elems as i64,
                        p2p.prefill_slot_elems as i64,
                        p2p.world_size as i32,
                        p2p.rank as i32,
                        p2p.pix_group_size as i32,
                        self.stream.raw(),
                    );
                }
            }
        }
        let comm = self
            .nccl_comm
            .as_ref()
            .ok_or_else(|| Sm75Error::Internal("NcclComm unavailable for HC-SP ReduceScatter".into()))?
            .lock()
            .map_err(|_| Sm75Error::Internal("NcclComm poisoned".into()))?;
        comm.reduce_scatter_f16(send_ptr, recv_ptr, shard_elems, &self.stream)
    }

    /// Prefill HC-SP AllGather (`FP16 [shard_elems] -> [tp * shard_elems]`):
    /// routes directly to fast auto-NCCL `NcclComm::all_gather_f16` by default;
    /// opt-in `SM75_ENABLE_P2P_DMA=1` enables Copy-Engine DMA Hierarchical PIX+NODE AG.
    unsafe fn hc_sp_all_gather_f16(
        &self,
        send_ptr: *const c_void,
        recv_ptr: *mut c_void,
        shard_elems: usize,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        if self.enable_p2p_dma {
            if let Some(ref p2p) = self.p2p_buffers {
                if p2p.prefill_peers_initialized
                    && shard_elems <= p2p.prefill_slot_elems
                    && self.aot.has_p2p_dma_collectives()
                {
                    let epoch = p2p.next_prefill_epoch();
                    return self.aot.p2p_dma_allgather_fp16(
                        send_ptr,
                        recv_ptr,
                        p2p.prefill_peer_buf_ptrs_host.as_ptr(),
                        p2p.prefill_peer_flag_ptrs.as_ptr() as *const u64,
                        p2p.prefill_staging.raw_mut_ptr(),
                        p2p.prefill_flags.raw_mut_ptr() as *mut u32,
                        epoch,
                        shard_elems as i64,
                        p2p.prefill_slot_elems as i64,
                        p2p.world_size as i32,
                        p2p.rank as i32,
                        p2p.pix_group_size as i32,
                        self.stream.raw(),
                    );
                }
            }
        }
        let comm = self
            .nccl_comm
            .as_ref()
            .ok_or_else(|| Sm75Error::Internal("NcclComm unavailable for HC-SP AllGather".into()))?
            .lock()
            .map_err(|_| Sm75Error::Internal("NcclComm poisoned".into()))?;
        comm.all_gather_f16(send_ptr, recv_ptr, shard_elems, &self.stream)
    }

    /// Execute one HyperConnection block with optional fused single-CTA P2P AllReduce + HC Combine Norm.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_hc_block_fused(
        &mut self,
        cublas: &CublasHandle,
        hc_idx: HcTarget,
        hc_streams: *mut c_void,
        pending_unreduced: Option<*const c_void>,
        pending_reduced: Option<*const c_void>,
        inj_logits: *mut c_void,
        out_block_in: *mut c_void,
        d_block_out_scratch: *mut c_void,
        num_tokens: usize,
        in_cuda_graph: bool,
    ) -> Result<()> {
        let (hc_norm_ptr, has_inject, hc_is_split_int8, hc_is_split_w8a8) = match hc_idx {
            HcTarget::Attn(l) => {
                let hc = &self.layers[l].attn_hc;
                let (is_i8, is_w8a8) = match &hc.weights {
                    HcWeightRepr::Split { w_down, w_up, .. } => (
                        w_down.is_int8() && w_up.is_int8(),
                        w_down.is_w8a8() && w_up.is_w8a8(),
                    ),
                    HcWeightRepr::FusedFp16 { .. } => (false, false),
                };
                (hc.hc_norm.as_ptr(), hc.has_inject, is_i8, is_w8a8)
            }
            HcTarget::Mlp(l) => {
                let hc = &self.layers[l].mlp_hc;
                let (is_i8, is_w8a8) = match &hc.weights {
                    HcWeightRepr::Split { w_down, w_up, .. } => (
                        w_down.is_int8() && w_up.is_int8(),
                        w_down.is_w8a8() && w_up.is_w8a8(),
                    ),
                    HcWeightRepr::FusedFp16 { .. } => (false, false),
                };
                (hc.hc_norm.as_ptr(), hc.has_inject, is_i8, is_w8a8)
            }
            HcTarget::Final => {
                let hc = &self.final_hc_mixer;
                let (is_i8, is_w8a8) = match &hc.weights {
                    HcWeightRepr::Split { w_down, w_up, .. } => (
                        w_down.is_int8() && w_up.is_int8(),
                        w_down.is_w8a8() && w_up.is_w8a8(),
                    ),
                    HcWeightRepr::FusedFp16 { .. } => (false, false),
                };
                (hc.hc_norm.as_ptr(), hc.has_inject, is_i8, is_w8a8)
            }
        };
        let out_next_inj = if has_inject { Some(inj_logits) } else { None };
        let use_fused_decode_w8a16 = num_tokens <= 8
            && !self.decode_w8a8
            && hc_is_split_int8
            && self.has_hc_fused_int8
            && num_tokens <= QWEN4_HC_DECODE_PARTIAL_MAX_M;
        let use_fused_stage1_int8 = num_tokens > 8
            && hc_is_split_w8a8
            && self.has_hc_fused_int8
            && self.int8_act_scratch.cap_elems >= num_tokens * QWEN4_HC_HIDDEN;

        let prof_on = !in_cuda_graph && self.profiler.is_some();
        let mark = self.arena.checkpoint();
        let d_xn = self.arena.alloc(num_tokens * QWEN4_HC_HIDDEN * 2)?;

        // Stage 1: Fused P2P AllReduce + HC Combine + (1+w) RMSNorm (1 single-CTA kernel for T<=16!),
        // or Prefill fused `hc_combine_norm_to_int8_g128` (emits FP16 `d_xn` + INT8 `(q,s)` in 1 pass),
        // or fallback AllReduce + `hc_combine_norm_fp16`.
        let mut did_fused = false;
        let mut stage1_emitted_int8 = false;
        if let Some(local_ptr) = pending_unreduced {
            if num_tokens <= P2P_PER_TOK_MAX_TOKENS
                && self.can_use_p2p(num_tokens, QWEN4_HIDDEN_SIZE)
            {
                if let Some(ref p2p) = self.p2p_buffers {
                    let p2p_args = p2p.build_args(
                        local_ptr,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        num_tokens as i64,
                        QWEN4_HIDDEN_SIZE as i32,
                        QWEN4_RMS_EPS,
                    );
                    let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    match self.aot.p2p_allreduce_hc_combine_norm_fp16(
                        &p2p_args,
                        hc_streams as *const c_void,
                        inj_logits as *const c_void,
                        hc_norm_ptr,
                        hc_streams,
                        d_xn.as_mut_ptr(),
                        QWEN4_HC_COUNT as i32,
                        self.stream.raw(),
                    ) {
                        Ok(()) => {
                            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
                            did_fused = true;
                        }
                        Err(Sm75Error::AotKernel {
                            status: SM75_ERR_UNSUPPORTED,
                            ..
                        }) => {}
                        Err(err) => return Err(err),
                    }
                }
            }
            if !did_fused {
                let reduced_ptr = if self.tp > 1 {
                    let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    self.tp_allreduce_fp16(
                        local_ptr,
                        d_block_out_scratch,
                        num_tokens,
                        QWEN4_HIDDEN_SIZE,
                        in_cuda_graph,
                    )?;
                    prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
                    d_block_out_scratch as *const c_void
                } else {
                    local_ptr
                };
                let t_hc = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                if use_fused_stage1_int8 {
                    self.aot.hc_combine_norm_to_int8_g128(
                        hc_streams as *const c_void,
                        reduced_ptr,
                        inj_logits as *const c_void,
                        hc_norm_ptr,
                        hc_streams,
                        d_xn.as_mut_ptr(),
                        self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8,
                        self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32,
                        num_tokens as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        QWEN4_HC_COUNT as i32,
                        QWEN4_RMS_EPS,
                        self.stream.raw(),
                    )?;
                    stage1_emitted_int8 = true;
                } else {
                    self.aot.hc_combine_norm_fp16(
                        hc_streams as *const c_void,
                        reduced_ptr,
                        inj_logits as *const c_void,
                        hc_norm_ptr,
                        hc_streams,
                        d_xn.as_mut_ptr(),
                        num_tokens as i64,
                        QWEN4_HIDDEN_SIZE as i32,
                        QWEN4_HC_COUNT as i32,
                        QWEN4_RMS_EPS,
                        self.stream.raw(),
                    )?;
                }
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_hc, PROF_HC)?;
                did_fused = true;
            }
        }

        if !did_fused {
            let out_res_ptr = if pending_reduced.is_some() {
                hc_streams
            } else {
                std::ptr::null_mut()
            };
            let t_hc = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            if use_fused_stage1_int8 {
                self.aot.hc_combine_norm_to_int8_g128(
                    hc_streams as *const c_void,
                    pending_reduced.unwrap_or(std::ptr::null()),
                    if pending_reduced.is_some() {
                        inj_logits as *const c_void
                    } else {
                        std::ptr::null()
                    },
                    hc_norm_ptr,
                    out_res_ptr,
                    d_xn.as_mut_ptr(),
                    self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8,
                    self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32,
                    num_tokens as i32,
                    QWEN4_HIDDEN_SIZE as i32,
                    QWEN4_HC_COUNT as i32,
                    QWEN4_RMS_EPS,
                    self.stream.raw(),
                )?;
                stage1_emitted_int8 = true;
            } else {
                self.aot.hc_combine_norm_fp16(
                    hc_streams as *const c_void,
                    pending_reduced.unwrap_or(std::ptr::null()),
                    if pending_reduced.is_some() {
                        inj_logits as *const c_void
                    } else {
                        std::ptr::null()
                    },
                    hc_norm_ptr,
                    out_res_ptr,
                    d_xn.as_mut_ptr(),
                    num_tokens as i64,
                    QWEN4_HIDDEN_SIZE as i32,
                    QWEN4_HC_COUNT as i32,
                    QWEN4_RMS_EPS,
                    self.stream.raw(),
                )?;
            }
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_hc, PROF_HC)?;
        }

        // Stage 2: Down-projection + injection logits + SiLU/4 + Up-projection + Gate-mix.
        // - `FusedFp16` (`--dense-quant fp16`): exact 2-kernel fused FP16 GEMV on `M <= 8`.
        // - `Split` (Wave R1-B.2 Turbo INT8):
        //   * Decode (`M <= 8`, `!decode_w8a8`, `has_hc_fused_int8`): 2-kernel zero-act-quant W8A16
        //     (`hc_down_inj_gemv_w8a16` + `hc_up_gate_mix_gemv_w8a16`, `split_k = 4`, 0 DRAM round-trips!);
        //   * Prefill (`M > 8`, `has_hc_fused_int8`): fused Stage-1 `(q,s)` -> Humming `w_down` (`sk=1`)
        //     + FP16 `w_inj` + fused `hc_silu_div_to_int8_g128` -> Humming `w_up` -> `hc_gate_mix_fp16`!
        let humming_locks = self.humming_locks.raw_mut_ptr() as *mut i32;
        let t_hc2 = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
        {
            let hc = match hc_idx {
                HcTarget::Attn(l) => &self.layers[l].attn_hc,
                HcTarget::Mlp(l) => &self.layers[l].mlp_hc,
                HcTarget::Final => &self.final_hc_mixer,
            };
            match &hc.weights {
                HcWeightRepr::FusedFp16 { w_down_inj, w_up } => {
                    let d_down_act = self.arena.alloc(num_tokens * QWEN4_HC_LOWRANK * 2)?;
                    let w_down_inj_ptr = w_down_inj.as_ptr();
                    let w_up_ptr = w_up.as_ptr();
                    if num_tokens <= 8 {
                        let inj_dst = out_next_inj.unwrap_or(std::ptr::null_mut());
                        self.aot.hc_down_inj_silu_gemv_fp16(
                            d_xn.as_ptr(),
                            w_down_inj_ptr,
                            d_down_act.as_mut_ptr(),
                            inj_dst,
                            num_tokens as i32,
                            QWEN4_HC_LOWRANK as i32,
                            QWEN4_HC_COUNT as i32,
                            QWEN4_HC_HIDDEN as i32,
                            self.stream.raw(),
                        )?;
                        self.aot.hc_up_gate_mix_gemv_fp16(
                            d_down_act.as_ptr(),
                            w_up_ptr,
                            d_xn.as_ptr(),
                            out_block_in,
                            num_tokens as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            QWEN4_HC_COUNT as i32,
                            QWEN4_HC_LOWRANK as i32,
                            self.stream.raw(),
                        )?;
                    } else {
                        let d_gate = self.arena.alloc(num_tokens * QWEN4_HC_HIDDEN * 2)?;
                        let d_down = self.arena.alloc(num_tokens * QWEN4_HC_LOWRANK * 2)?;
                        linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            num_tokens,
                            QWEN4_HC_LOWRANK,
                            QWEN4_HC_HIDDEN,
                            d_xn.as_ptr(),
                            w_down_inj_ptr,
                            d_down.as_mut_ptr(),
                        )?;
                        if has_inject {
                            if let Some(inj_dst) = out_next_inj {
                                let w_inj_ptr = (w_down_inj_ptr as *const u8)
                                    .add(QWEN4_HC_LOWRANK * QWEN4_HC_HIDDEN * 2)
                                    as *const c_void;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    num_tokens,
                                    QWEN4_HC_COUNT,
                                    QWEN4_HC_HIDDEN,
                                    d_xn.as_ptr(),
                                    w_inj_ptr,
                                    inj_dst,
                                )?;
                            }
                        }
                        self.aot.hc_silu_div_fp16(
                            d_down.as_ptr(),
                            d_down_act.as_mut_ptr(),
                            num_tokens as i64,
                            QWEN4_HC_LOWRANK as i32,
                            QWEN4_HC_COUNT as i32,
                            self.stream.raw(),
                        )?;
                        linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            num_tokens,
                            QWEN4_HC_HIDDEN,
                            QWEN4_HC_LOWRANK,
                            d_down_act.as_ptr(),
                            w_up_ptr,
                            d_gate.as_mut_ptr(),
                        )?;
                        self.aot.hc_gate_mix_fp16(
                            d_xn.as_ptr(),
                            d_gate.as_ptr(),
                            out_block_in,
                            num_tokens as i64,
                            QWEN4_HIDDEN_SIZE as i32,
                            QWEN4_HC_COUNT as i32,
                            self.stream.raw(),
                        )?;
                    }
                }
                HcWeightRepr::Split {
                    w_down,
                    w_inj,
                    w_up,
                } => {
                    if use_fused_decode_w8a16 {
                        let wd = w_down.as_int8_flat().unwrap();
                        let wu = w_up.as_int8_flat().unwrap();
                        let (w_inj_ptr, inj_dst_ptr) = match (w_inj.as_ref(), out_next_inj) {
                            (Some(b), Some(dst)) => (b.as_ptr(), dst),
                            _ => (std::ptr::null(), std::ptr::null_mut()),
                        };
                        let split_k = QWEN4_HC_DECODE_SPLIT_K as i32;
                        self.aot.hc_down_inj_gemv_w8a16(
                            d_xn.as_ptr(),
                            wd.qweight_flat.as_ptr() as *const i8,
                            wd.w_scale.as_ptr() as *const f32,
                            w_inj_ptr,
                            self.int8_act_scratch.hc_down_partial.raw_mut_ptr() as *mut f32,
                            inj_dst_ptr,
                            num_tokens as i32,
                            QWEN4_HC_HIDDEN as i32,
                            QWEN4_HC_LOWRANK as i32,
                            QWEN4_HC_COUNT as i32,
                            i32::from(wd.bs_is_humming_layout),
                            split_k,
                            self.stream.raw(),
                        )?;
                        self.aot.hc_up_gate_mix_gemv_w8a16(
                            self.int8_act_scratch.hc_down_partial.as_ptr() as *const f32,
                            wu.qweight_flat.as_ptr() as *const i8,
                            wu.w_scale.as_ptr() as *const f32,
                            d_xn.as_ptr(),
                            out_block_in,
                            num_tokens as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            QWEN4_HC_LOWRANK as i32,
                            QWEN4_HC_COUNT as i32,
                            i32::from(wu.bs_is_humming_layout),
                            split_k,
                            self.stream.raw(),
                        )?;
                    } else {
                        let d_gate = self.arena.alloc(num_tokens * QWEN4_HC_HIDDEN * 2)?;
                        let d_down = self.arena.alloc(num_tokens * QWEN4_HC_LOWRANK * 2)?;
                        if stage1_emitted_int8 {
                            let wd = w_down.as_int8_flat().unwrap();
                            dispatch_w8a8_int8_weight(
                                &self.aot,
                                &self.stream,
                                self.num_sms,
                                sk_locks_for_m(humming_locks, num_tokens),
                                num_tokens,
                                QWEN4_HC_LOWRANK,
                                QWEN4_HC_HIDDEN,
                                self.int8_act_scratch.q_buf.as_ptr() as *const i8,
                                self.int8_act_scratch.s_buf.as_ptr() as *const f32,
                                wd,
                                d_down.as_mut_ptr(),
                            )?;
                        } else {
                            dispatch_dense_linear(
                                &self.aot,
                                cublas,
                                &self.stream,
                                &mut self.arena,
                                &self.int8_act_scratch,
                                self.num_sms,
                                self.decode_w8a8,
                                humming_locks,
                                num_tokens,
                                QWEN4_HC_LOWRANK,
                                QWEN4_HC_HIDDEN,
                                d_xn.as_ptr(),
                                w_down,
                                d_down.as_mut_ptr(),
                            )?;
                        }
                        if let (Some(w_inj_buf), Some(inj_dst)) = (w_inj.as_ref(), out_next_inj) {
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                num_tokens,
                                QWEN4_HC_COUNT,
                                QWEN4_HC_HIDDEN,
                                d_xn.as_ptr(),
                                w_inj_buf.as_ptr(),
                                inj_dst,
                            )?;
                        }
                        if let (true, DenseLinearWeight::Int8W8A8(wu)) = (
                            (num_tokens > 8 || self.decode_w8a8) && self.has_hc_fused_int8,
                            w_up,
                        ) {
                            let chunk_m = int8_scratch_chunk_rows(
                                self.int8_act_scratch.cap_elems,
                                QWEN4_HC_LOWRANK,
                            );
                            if chunk_m > 0 {
                                let q_ptr = self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8;
                                let s_ptr = self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32;
                                let mut m_off = 0usize;
                                while m_off < num_tokens {
                                    let cm = (num_tokens - m_off).min(chunk_m);
                                    let down_chunk = (d_down.as_ptr() as *const u8)
                                        .add(m_off * QWEN4_HC_LOWRANK * 2)
                                        as *const c_void;
                                    let gate_chunk = (d_gate.as_mut_ptr() as *mut u8)
                                        .add(m_off * QWEN4_HC_HIDDEN * 2)
                                        as *mut c_void;
                                    self.aot.hc_silu_div_to_int8_g128(
                                        down_chunk,
                                        q_ptr,
                                        s_ptr,
                                        cm as i32,
                                        QWEN4_HC_LOWRANK as i32,
                                        QWEN4_HC_COUNT as i32,
                                        self.stream.raw(),
                                    )?;
                                    dispatch_w8a8_int8_weight(
                                        &self.aot,
                                        &self.stream,
                                        self.num_sms,
                                        sk_locks_for_m(humming_locks, cm),
                                        cm,
                                        QWEN4_HC_HIDDEN,
                                        QWEN4_HC_LOWRANK,
                                        q_ptr as *const i8,
                                        s_ptr as *const f32,
                                        wu,
                                        gate_chunk,
                                    )?;
                                    m_off += cm;
                                }
                            } else {
                                let (q_ptr, s_ptr, act_mark) = acquire_int8_act_ptrs(
                                    &self.int8_act_scratch,
                                    &mut self.arena,
                                    num_tokens,
                                    QWEN4_HC_LOWRANK,
                                )?;
                                let up_res = (|| -> Result<()> {
                                    self.aot.hc_silu_div_to_int8_g128(
                                        d_down.as_ptr(),
                                        q_ptr,
                                        s_ptr,
                                        num_tokens as i32,
                                        QWEN4_HC_LOWRANK as i32,
                                        QWEN4_HC_COUNT as i32,
                                        self.stream.raw(),
                                    )?;
                                    dispatch_w8a8_int8_weight(
                                        &self.aot,
                                        &self.stream,
                                        self.num_sms,
                                        sk_locks_for_m(humming_locks, num_tokens),
                                        num_tokens,
                                        QWEN4_HC_HIDDEN,
                                        QWEN4_HC_LOWRANK,
                                        q_ptr as *const i8,
                                        s_ptr as *const f32,
                                        wu,
                                        d_gate.as_mut_ptr(),
                                    )
                                })();
                                if let Some(m_ck) = act_mark {
                                    self.arena.restore(m_ck);
                                }
                                up_res?;
                            }
                        } else {
                            let d_down_act = self.arena.alloc(num_tokens * QWEN4_HC_LOWRANK * 2)?;
                            self.aot.hc_silu_div_fp16(
                                d_down.as_ptr(),
                                d_down_act.as_mut_ptr(),
                                num_tokens as i64,
                                QWEN4_HC_LOWRANK as i32,
                                QWEN4_HC_COUNT as i32,
                                self.stream.raw(),
                            )?;
                            dispatch_dense_linear(
                                &self.aot,
                                cublas,
                                &self.stream,
                                &mut self.arena,
                                &self.int8_act_scratch,
                                self.num_sms,
                                self.decode_w8a8,
                                humming_locks,
                                num_tokens,
                                QWEN4_HC_HIDDEN,
                                QWEN4_HC_LOWRANK,
                                d_down_act.as_ptr(),
                                w_up,
                                d_gate.as_mut_ptr(),
                            )?;
                        }
                        self.aot.hc_gate_mix_fp16(
                            d_xn.as_ptr(),
                            d_gate.as_ptr(),
                            out_block_in,
                            num_tokens as i64,
                            QWEN4_HIDDEN_SIZE as i32,
                            QWEN4_HC_COUNT as i32,
                            self.stream.raw(),
                        )?;
                    }
                }
            }
        }
        prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_hc2, PROF_HC)?;

        self.arena.restore(mark);
        Ok(())
    }

    /// `#2032` zero-alloc persistent eager DFlash2 auxiliary hidden buffer (`[T, 5, 2048]` FP16).
    fn ensure_eager_dflash_aux(&mut self, total_tokens: usize) -> Result<*mut c_void> {
        if !self.spec_drafter.needs_dflash_aux() || total_tokens == 0 {
            return Ok(std::ptr::null_mut());
        }
        if self.eager_dflash_aux.is_none() || total_tokens > self.eager_dflash_aux_cap_tokens {
            let cap = total_tokens.max(self.eager_dflash_aux_cap_tokens.saturating_mul(2)).max(16);
            self.eager_dflash_aux = Some(
                self.runtime
                    .alloc_device(cap * 5 * QWEN4_HIDDEN_SIZE * 2)?,
            );
            self.eager_dflash_aux_cap_tokens = cap;
        }
        Ok(self
            .eager_dflash_aux
            .as_ref()
            .map_or(std::ptr::null_mut(), DeviceBuffer::raw_mut_ptr))
    }

    /// `#2032` zero-alloc persistent eager MTP4 multi-stream hidden buffer (`[T, 8192]` FP16).
    fn ensure_eager_mtp_hidden(&mut self, total_tokens: usize) -> Result<*mut c_void> {
        if !self.spec_drafter.needs_mtp_multi_hidden() || total_tokens == 0 {
            return Ok(std::ptr::null_mut());
        }
        if self.eager_mtp_hidden.is_none() || total_tokens > self.eager_mtp_hidden_cap_tokens {
            let cap = total_tokens.max(self.eager_mtp_hidden_cap_tokens.saturating_mul(2)).max(16);
            self.eager_mtp_hidden = Some(self.runtime.alloc_device(cap * QWEN4_HC_HIDDEN * 2)?);
            self.eager_mtp_hidden_cap_tokens = cap;
        }
        Ok(self
            .eager_mtp_hidden
            .as_ref()
            .map_or(std::ptr::null_mut(), DeviceBuffer::raw_mut_ptr))
    }

    /// Dispatch W2 `§11r` Union-Page QSA Verify (`M = 2..=8`, opt-in via `SM75_QSA_UNION_VERIFY=1`)
    /// or default 8-Q-head `sm75_qsa_paged_wmma` (3.0x faster on Tesla T10 silicon).
    #[inline]
    unsafe fn launch_qsa_paged_or_union(
        aot: &Sm75AotLibrary,
        args: &Sm75QsaPagedArgs,
        group_query_len: i32,
        stream: *mut c_void,
    ) -> Result<()> {
        if env_qsa_union_verify_enabled()
            && (2..=8).contains(&group_query_len)
            && args.rows >= 2
            && (args.rows % group_query_len) == 0
            && aot.has_qsa_union_scorer()
        {
            match aot.qsa_union_page_verify_m2_8(args, group_query_len, stream) {
                Ok(()) => return Ok(()),
                Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    ..
                }) => {}
                Err(err) => return Err(err),
            }
        }
        aot.qsa_paged_wmma(args, stream)
    }

    /// True when `§11s` `sm75_p2p_top1_reduce_fp16` handles global greedy argmax in-graph across
    /// all TP ranks (deterministic predicate shared across eager, graph capture, and graph replay).
    #[inline]
    fn can_use_p2p_top1_reduce(&self, lm_rows: usize) -> bool {
        let need_fp16 = ((lm_rows + 1) & !1) * 4;
        self.tp > 1
            && lm_rows > 0
            && lm_rows <= 64
            && self.runtime.backend() == CudaBackend::RealCuda
            && self.aot.has_p2p_top1_reduce_fp16()
            && self
                .p2p_buffers
                .as_ref()
                .is_some_and(|p| p.peers_initialized && p.max_elems >= need_fp16)
    }

    /// W3-B active `§11s` `sm75_p2p_top1_reduce_fp16` (4/8-GPU in-graph global argmax reduction,
    /// eliminating CPU `TpSyncState::reduce_vocab_argmax_batch` barrier after Verify/Decode).
    #[inline]
    unsafe fn try_p2p_top1_reduce_in_graph_w3b(
        &self,
        d_local_ids: *const i32,
        d_local_vals: *const f32,
        d_global_ids: *mut i32,
        d_global_vals: *mut f32,
        lm_rows: usize,
    ) -> Result<bool> {
        if !self.can_use_p2p_top1_reduce(lm_rows) {
            return Ok(false);
        }
        let Some(ref p2p) = self.p2p_buffers else {
            return Ok(false);
        };
        match self.aot.p2p_top1_reduce_fp16(
            d_local_ids,
            d_local_vals,
            d_global_ids,
            d_global_vals,
            p2p.peer_buf_ptrs.as_ptr() as *const u64,
            p2p.peer_flag_ptrs.as_ptr() as *const u64,
            p2p.local_staging.raw_mut_ptr(),
            p2p.local_flags.raw_mut_ptr() as *mut u32,
            p2p.epoch.raw_mut_ptr() as *mut u64,
            lm_rows as i32,
            self.tp as i32,
            self.rank as i32,
            self.stream.raw(),
        ) {
            Ok(()) => Ok(true),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => Ok(false),
            Err(err) => Err(err),
        }
    }

    /// W3-B active `§11s` `sm75_lm_head_int4_qpn4_certify_fp16` (strictly opt-in via
    /// `config.lm_head_certify_qpn4 == true`; default `false` stays on `W8A16` untouched).
    #[inline]
    unsafe fn try_lm_head_int4_qpn4_certify_w3b(
        &mut self,
        h_lm_ptr: *const c_void,
        view: &StepView,
        lm_rows: usize,
    ) -> Result<bool> {
        if !self.config.lm_head_certify_qpn4
            || !self.aot.has_lm_head_int4_qpn4_certify_fp16()
            || self.runtime.backend() != CudaBackend::RealCuda
            || view.compute_lse
            || view.use_topk_extract
            || lm_rows == 0
            || lm_rows > 8
            || (QWEN4_HIDDEN_SIZE % 128) != 0
            || h_lm_ptr.is_null()
        {
            return Ok(false);
        }
        let Some(ref qpn4) = self.lm_head_qpn4 else {
            return Ok(false);
        };
        if qpn4.n != self.vocab_local || qpn4.k != QWEN4_HIDDEN_SIZE {
            return Ok(false);
        }
        let (certify_weight, certify_scale_opt, certify_weight_kind, certify_bs_is_humming) =
            match &self.lm_head_tp {
                DenseLinearWeight::Fp16(buf) => (buf.as_ptr(), std::ptr::null(), 0i32, 0i32),
                DenseLinearWeight::Int8W8A16(flat) | DenseLinearWeight::Int8W8A8(flat) => {
                    if flat.bs_is_humming_layout && (self.vocab_local & 63) != 0 {
                        return Ok(false);
                    }
                    (
                        flat.qweight_flat.as_ptr(),
                        flat.w_scale.as_ptr() as *const f32,
                        1i32,
                        i32::from(flat.bs_is_humming_layout),
                    )
                }
            };
        let num_tiles_n = self.vocab_local.div_ceil(256).clamp(1, 32);
        let ws_bytes = lm_rows * num_tiles_n * 64 * 8 + lm_rows * 64 * 4;
        let ws_mark = self.arena.checkpoint();
        let ws = self.arena.alloc(ws_bytes)?;
        let res = self.aot.lm_head_int4_qpn4_certify_fp16(
            h_lm_ptr,
            qpn4.qweight_qpn4.as_ptr() as *const u8,
            qpn4.w_scale_qpn4_fp16.as_ptr(),
            certify_weight,
            certify_scale_opt,
            view.d_out_ids,
            view.d_out_vals,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            ws.as_mut_ptr(),
            ws_bytes as i32,
            lm_rows as i32,
            self.vocab_local as i32,
            QWEN4_HIDDEN_SIZE as i32,
            self.vocab_offset as i32,
            certify_weight_kind,
            certify_bs_is_humming,
            self.stream.raw(),
        );
        self.arena.restore(ws_mark);
        match res {
            Ok(()) => Ok(true),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => Ok(false),
            Err(err) => Err(err),
        }
    }

    /// Apply active `GrammarMaskHook` to local FP16 vocab shard rows on eager steps (ZERO overhead
    /// when `self.grammar_mask_hook` is `None` or has no active slot masks).
    unsafe fn apply_grammar_mask_to_gpu_logits(
        &self,
        d_local_logits: *mut c_void,
        lm_rows: usize,
        view: &StepView,
        eager: Option<&EagerHostMeta<'_>>,
    ) -> Result<()> {
        if view.in_cuda_graph || self.runtime.backend() != CudaBackend::RealCuda {
            return Ok(());
        }
        let Some(ref hook) = self.grammar_mask_hook else {
            return Ok(());
        };
        if !hook.has_any_mask() {
            return Ok(());
        }
        const F16_NEG_INF: u16 = 0xFC00u16;
        let row_bytes = self.vocab_local * 2;
        let mut host_row = vec![0u16; self.vocab_local];
        for s_idx in 0..view.num_seqs {
            if hook.slot_mask(s_idx).is_none() {
                continue;
            }
            let row = if !view.lm_head_all_rows {
                s_idx
            } else if let Some(em) = eager {
                if em.plan.sequences[s_idx].is_prefill {
                    (em.h_cu_seqlens[s_idx + 1] as usize).saturating_sub(1)
                } else {
                    em.h_cu_seqlens[s_idx] as usize
                }
            } else {
                s_idx
            };
            if row >= lm_rows {
                continue;
            }
            let row_ptr = (d_local_logits as *mut u8).add(row * row_bytes) as *mut c_void;
            self.runtime.memcpy_d2h_async(
                bytemuck::cast_slice_mut(&mut host_row),
                row_ptr as *const c_void,
                &self.stream,
            )?;
            self.stream.synchronize()?;
            for (local_id, bits) in host_row.iter_mut().enumerate() {
                if !hook.is_token_allowed(s_idx, self.vocab_offset + local_id) {
                    *bits = F16_NEG_INF;
                }
            }
            self.runtime.memcpy_h2d_async(
                row_ptr,
                bytemuck::cast_slice(&host_row),
                &self.stream,
            )?;
        }
        Ok(())
    }

    /// Deterministic fail-closed grammar fallback (guards `MockCpu` and all-`-inf` tie-breaks;
    /// zero overhead when `grammar_mask_hook` is `None`).
    #[inline]
    fn enforce_grammar_token(&self, slot: usize, pred: u32) -> u32 {
        let Some(ref hook) = self.grammar_mask_hook else {
            return pred;
        };
        if hook.is_token_allowed(slot, pred as usize) {
            return pred;
        }
        if let Some(words) = hook.slot_mask(slot) {
            let limit = if hook.vocab_size > 0 {
                hook.vocab_size.min(self.vocab_size)
            } else {
                self.vocab_size
            };
            for (wi, &w) in words.iter().enumerate() {
                if w != 0 {
                    let cand = wi * 32 + (w.trailing_zeros() as usize);
                    if cand < limit {
                        return cand as u32;
                    }
                }
            }
        }
        pred
    }

    /// Build fixed-address `StepView` referencing `DecodeGraphIO::d_ver_meta_slab` offsets.
    fn build_decode_graph_step_view(&self) -> StepView {
        let layout = self.graph_io.meta_layout;
        let dcp_sm_ptr = unsafe {
            if self.dcp > 1 {
                self.graph_io.d_slab_ptr::<i64>(layout.off_dcp_slot_mapping)
            } else {
                self.graph_io.d_slab_ptr::<i64>(layout.off_slot_mapping)
            }
        };
        let d_ple_ptr = if self.ple_weights.is_some() && self.ple_table.is_some() {
            self.graph_io.d_ple_emb.as_ptr()
        } else {
            std::ptr::null()
        };
        let d_dflash_aux = if self.spec_drafter.needs_dflash_aux() {
            self.graph_io.d_dflash_aux.raw_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        let d_mtp_multi = if self.spec_drafter.needs_mtp_multi_hidden() {
            self.graph_io.d_mtp_multi_hidden.raw_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        unsafe {
            StepView {
                total_tokens: self.graph_io.prepared_total_tokens,
                num_seqs: self.graph_io.prepared_num_seqs,
                max_seq_tokens: self.graph_io.prepared_max_seq_tokens,
                table_width: self.graph_io.max_blocks_per_seq,
                max_vis: self.graph_io.prepared_max_vis,
                sel_width: QWEN4_QSA_OUTPUT_WIDTH as i32,
                uniform_seq_len: self.graph_io.prepared_uniform_seq_len,
                is_all_single_token: self.graph_io.prepared_max_seq_tokens == 1,
                is_spec_verify: self.graph_io.prepared_is_spec_verify,
                has_prefill: false,
                in_cuda_graph: true,
                use_hc_sp: false,
                compute_lm_head: true,
                lm_head_all_rows: true,
                use_topk_extract: !self.graph_io.prepared_all_greedy,
                compute_lse: false,
                extract_k: GPU_STOCHASTIC_EXTRACT_K,
                d_token_ids: self.graph_io.d_slab_ptr::<i32>(layout.off_token_ids),
                d_positions: self.graph_io.d_slab_ptr::<i32>(layout.off_positions),
                d_positions_i64: self.graph_io.d_slab_ptr::<i64>(layout.off_positions_i64),
                d_slot_mapping: self.graph_io.d_slab_ptr::<i64>(layout.off_slot_mapping),
                d_dcp_slot_mapping: dcp_sm_ptr,
                d_cu_seqlens: self.graph_io.d_slab_ptr::<i32>(layout.off_cu_seqlens),
                d_state_indices: self.graph_io.d_slab_ptr::<i32>(layout.off_state_indices),
                d_prev_accepted_slots: self
                    .graph_io
                    .d_slab_ptr::<i32>(layout.off_prev_accepted_slots),
                d_token_to_req: self.graph_io.d_slab_ptr::<i32>(layout.off_token_to_req),
                d_token_vis_lens: self.graph_io.d_slab_ptr::<i32>(layout.off_token_vis_lens),
                d_visible_blocks: self.graph_io.d_slab_ptr::<i32>(layout.off_visible_blocks),
                d_block_table: self.graph_io.d_block_table.as_ptr() as *const i32,
                d_ple_emb: d_ple_ptr,
                d_dflash_aux,
                d_mtp_multi_hidden: d_mtp_multi,
                d_out_ids: self.graph_io.d_out_ids.raw_mut_ptr() as *mut i32,
                d_out_vals: self.graph_io.d_out_vals.raw_mut_ptr() as *mut f32,
                d_out_topk_ids: self.graph_io.d_out_topk_ids.raw_mut_ptr() as *mut i32,
                d_out_topk_vals: self.graph_io.d_out_topk_vals.raw_mut_ptr() as *mut f32,
                d_lse_max: std::ptr::null_mut(),
                d_lse_sum_exp: std::ptr::null_mut(),
                d_penalty_token_ids: self.graph_io.d_penalty_token_ids.as_ptr() as *const i32,
                d_penalty_lens: self.graph_io.d_slab_ptr::<i32>(layout.off_penalty_lens),
                d_rep_penalties: self.graph_io.d_slab_ptr::<f32>(layout.off_rep_penalties),
                max_penalty_len: MAX_GPU_PENALTY_LEN as i32,
                d_mrope_pos_3d: std::ptr::null(),
                d_mrope_cos_sin: std::ptr::null(),
            }
        }
    }

    /// Execute one decode-graph stage (`Full`, `EmbedAndLayer0`, or `Layers1ToEnd`) on `self.stream`.
    fn run_decode_graph_body_stage(&mut self, stage: TransformerStage) -> Result<()> {
        self.arena.reset();
        let cublas_arc = Arc::clone(&self.cublas);
        let cublas = cublas_arc.lock().map_err(|_| {
            Sm75Error::Internal("CublasHandle mutex poisoned inside decode graph".to_string())
        })?;
        let view = self.build_decode_graph_step_view();
        unsafe { self.run_transformer_gpu_stage(&cublas, &view, None, stage) }
    }

    /// Evaluate base decode-graph eligibility (`Some(bucket_key)` when 100% pure-GPU graph-safe).
    fn compute_base_decode_graph_bucket_key(&self, plan: &StepPlan) -> Option<usize> {
        if !plan.is_pure_decode || plan.sequences.is_empty() {
            return None;
        }
        // Force Eager path whenever multimodal vision inputs, Pool3 checkpoint export/restore,
        // per-expert FP16 MoE fallback, grammar bitmasks, or OpenAI `logprobs` are active.
        if plan.vision.is_some()
            || self.has_moe_fp16_fallback
            || plan.sequences.iter().any(|s| s.ckpt_slot >= 0)
            || self
                .grammar_mask_hook
                .as_ref()
                .is_some_and(GrammarMaskHook::has_any_mask)
        {
            return None;
        }
        if plan.sequences.iter().any(|s| s.sampling.logprobs) {
            return None;
        }
        let is_real_req = plan.sequences.iter().any(|s| s.seq_id != 0);
        if is_real_req {
            if let Some(ref prof) = self.profiler {
                if prof.disable_graph || !prof.eager_decode_done {
                    return None;
                }
            }
        }
        let num_seqs = plan.sequences.len();
        if num_seqs > MAX_DECODE_GRAPH_SEQS || num_seqs > self.max_seq_slots {
            return None;
        }
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        if total_tokens == 0 || total_tokens > MAX_DECODE_GRAPH_TOKENS {
            return None;
        }
        if self.tp > 1 && !self.can_use_p2p(total_tokens, QWEN4_HIDDEN_SIZE) {
            return None;
        }
        if self.dcp > 1 && !self.dcp_ws.as_ref().is_some_and(|w| w.peers_initialized) {
            return None;
        }

        let mut max_vis = 1i32;
        let mut max_needed_dcp_blocks = 0usize;
        let mut is_spec_verify = false;
        let first_len = plan.sequences[0].token_ids.len();
        let mut uniform_len = true;

        for seq in &plan.sequences {
            let slen = seq.token_ids.len();
            if slen != first_len {
                uniform_len = false;
            }
            if slen > 1 || !seq.draft_tokens.is_empty() {
                is_spec_verify = true;
            }
            if slen > self.max_spec_slots {
                return None;
            }
            let needed_dcp_blocks =
                (seq.context_len as usize).div_ceil(QWEN4_QSA_PAGE_SIZE * self.dcp);
            max_needed_dcp_blocks = max_needed_dcp_blocks.max(needed_dcp_blocks);
            max_vis = max_vis.max(seq.context_len as i32);
        }

        if max_needed_dcp_blocks > self.graph_io.max_blocks_per_seq {
            return None;
        }
        if num_seqs > 1 && !uniform_len {
            return None;
        }
        if max_vis > QWEN4_QSA_OUTPUT_WIDTH as i32
            && self.layers.iter().any(|l| {
                matches!(
                    l.attn,
                    AttentionBlockWeights::Qsa { ref w, .. } if w.indexer.is_none()
                )
            })
        {
            return None;
        }

        let all_greedy = plan.sequences.iter().all(|s| {
            s.sampling.temperature <= 1e-5 && (s.sampling.repetition_penalty - 1.0).abs() <= 1e-5
        });

        Some(encode_decode_graph_bucket_key(
            total_tokens,
            num_seqs,
            is_spec_verify,
            !all_greedy,
        ))
    }

    /// True when Split-Verify L0 / L1..39 dual CUDA Graph with PLE overlap should handle `plan`.
    fn should_use_split_verify_graph(&self, plan: &StepPlan) -> Option<usize> {
        if !self.split_verify_enabled
            || !self.config.enable_cuda_graph
            || self.runtime.backend() != CudaBackend::RealCuda
            || self.ple_weights.is_none()
            || self.ple_table.is_none()
        {
            return None;
        }
        let key = self.compute_base_decode_graph_bucket_key(plan)?;
        if self.verify_split_failed.contains(&key) {
            return None;
        }
        Some(key)
    }

    /// Pack all 11/13 decode metadata arrays into single pinned `h_ver_meta_slab` -> **1 async H2D**,
    /// plus delta-only `d_block_table` H2D. When `defer_ple == true` (Split-Verify), PLE lookup and
    /// `copy_stream` H2D are overlapped behind GPU Graph L0 instead of running serially before L0!
    fn prepare_decode_graph_inputs_inner(&mut self, plan: &StepPlan, defer_ple: bool) -> Result<()> {
        self.runtime.set_device(self.device_id)?;
        self.eager_pins.wait_ready()?;

        let num_seqs = plan.sequences.len();
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        let max_blocks = self.graph_io.max_blocks_per_seq;
        let first_len = plan.sequences[0].token_ids.len();
        let mut uniform_seq_len = true;

        let mut max_vis = 1i32;
        let mut max_seq_tokens = 1usize;
        let mut is_spec_verify = false;
        let all_greedy = plan.sequences.iter().all(|s| {
            s.sampling.temperature <= 1e-5 && (s.sampling.repetition_penalty - 1.0).abs() <= 1e-5
        });
        let has_rep_penalty = plan
            .sequences
            .iter()
            .any(|s| (s.sampling.repetition_penalty - 1.0).abs() > 1e-5);

        self.graph_io.prepared_state_indices.clear();
        self.graph_io.prepared_row_offsets.clear();
        self.graph_io.prepared_start_positions.clear();
        self.graph_io.prepared_seq_lens.clear();

        // First handle any fresh sequence slot resets cleanly OUTSIDE CUDA Graph capture.
        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let slot = if seq.gdn_state_slot >= 0 {
                (seq.gdn_state_slot as usize) % self.max_seq_slots
            } else {
                s_idx % self.max_seq_slots
            };
            let seq_len = seq.token_ids.len();
            if seq_len != first_len {
                uniform_seq_len = false;
            }
            let start_pos = seq.context_len.saturating_sub(seq_len as u32);
            if self.slot_owner[slot] != Some(seq.seq_id) || start_pos == 0 {
                self.reset_slot_state(slot, seq.seq_id)?;
            }
            self.graph_io.prepared_state_indices.push(slot);
            self.graph_io.prepared_start_positions.push(start_pos);
            self.graph_io.prepared_seq_lens.push(seq_len);
            max_seq_tokens = max_seq_tokens.max(seq_len);
            if seq_len > 1 || !seq.draft_tokens.is_empty() {
                is_spec_verify = true;
            }
            max_vis = max_vis.max(seq.context_len as i32);
        }

        let is_prof = self.profiler.is_some();
        let t_ple_start = if is_prof && !defer_ple {
            Some(Instant::now())
        } else {
            None
        };
        if !defer_ple && self.ple_weights.is_some() && self.ple_table.is_some() {
            self.gather_and_broadcast_ple(plan)?;
        }
        let ple_ms = t_ple_start
            .map(|t| t.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);

        let t_h2d_start = if is_prof {
            Some(Instant::now())
        } else {
            None
        };

        // Pack all 11 (greedy) or 13 (stochastic) metadata arrays into ONE contiguous pinned slab!
        let layout = self.graph_io.meta_layout;
        let dcp = self.dcp;
        let dcp_rank = self.dcp_rank;
        let logical_page_size = q4_logical_page_size(dcp);
        let mut bt_copy_spans: [(usize, usize, usize); MAX_DECODE_GRAPH_SEQS] =
            [(0, 0, 0); MAX_DECODE_GRAPH_SEQS];
        {
            let slab = self.graph_io.h_ver_meta_slab.as_mut_slice();
            let bt_slice: &mut [i32] = bytemuck::cast_slice_mut(
                &mut self.graph_io.h_block_table.as_mut_slice()
                    [..self.graph_io.max_seq_slots * max_blocks * 4],
            );

            let mut cursor = 0usize;
            bytemuck::cast_slice_mut::<u8, i32>(
                &mut slab[layout.off_cu_seqlens..layout.off_cu_seqlens + 4],
            )[0] = 0;

            for (s_idx, seq) in plan.sequences.iter().enumerate() {
                let slot = self.graph_io.prepared_state_indices[s_idx];
                let start_pos = self.graph_io.prepared_start_positions[s_idx];
                self.graph_io.prepared_row_offsets.push(cursor);

                bytemuck::cast_slice_mut::<u8, i32>(
                    &mut slab[layout.off_state_indices + s_idx * 4
                        ..layout.off_state_indices + (s_idx + 1) * 4],
                )[0] = slot as i32;
                bytemuck::cast_slice_mut::<u8, i32>(
                    &mut slab[layout.off_prev_accepted_slots + s_idx * 4
                        ..layout.off_prev_accepted_slots + (s_idx + 1) * 4],
                )[0] = seq.prev_accepted_slot_idx as i32;

                for (j, &tok) in seq.token_ids.iter().enumerate() {
                    let pos = (start_pos + j as u32) as i32;
                    let g_slot = seq.slot_mapping.get(j).copied().unwrap_or_else(|| {
                        let u_pos = pos.max(0) as usize;
                        let blk = u_pos / QWEN4_QSA_PAGE_SIZE;
                        let off = u_pos % QWEN4_QSA_PAGE_SIZE;
                        match seq.block_table.get(blk).copied() {
                            Some(phys) if phys >= 0 => {
                                (phys as i64) * (QWEN4_QSA_PAGE_SIZE as i64) + (off as i64)
                            }
                            _ => pos as i64,
                        }
                    });
                    let dcp_slot =
                        compute_q4_dcp_slot(dcp, dcp_rank, &seq.block_table, pos, g_slot);
                    let o4 = cursor * 4;
                    let o8 = cursor * 8;
                    bytemuck::cast_slice_mut::<u8, i32>(
                        &mut slab[layout.off_token_ids + o4..layout.off_token_ids + o4 + 4],
                    )[0] = tok as i32;
                    bytemuck::cast_slice_mut::<u8, i32>(
                        &mut slab[layout.off_positions + o4..layout.off_positions + o4 + 4],
                    )[0] = pos;
                    bytemuck::cast_slice_mut::<u8, i64>(
                        &mut slab
                            [layout.off_positions_i64 + o8..layout.off_positions_i64 + o8 + 8],
                    )[0] = pos as i64;
                    bytemuck::cast_slice_mut::<u8, i64>(
                        &mut slab[layout.off_slot_mapping + o8..layout.off_slot_mapping + o8 + 8],
                    )[0] = g_slot;
                    bytemuck::cast_slice_mut::<u8, i64>(
                        &mut slab[layout.off_dcp_slot_mapping + o8
                            ..layout.off_dcp_slot_mapping + o8 + 8],
                    )[0] = dcp_slot;
                    bytemuck::cast_slice_mut::<u8, i32>(
                        &mut slab[layout.off_token_to_req + o4..layout.off_token_to_req + o4 + 4],
                    )[0] = slot as i32;
                    bytemuck::cast_slice_mut::<u8, i32>(
                        &mut slab
                            [layout.off_token_vis_lens + o4..layout.off_token_vis_lens + o4 + 4],
                    )[0] = pos + 1;
                    bytemuck::cast_slice_mut::<u8, i32>(
                        &mut slab
                            [layout.off_visible_blocks + o4..layout.off_visible_blocks + o4 + 4],
                    )[0] = (pos + 1) / (QWEN4_QSA_COMPRESS_RATIO as i32);
                    cursor += 1;
                }
                bytemuck::cast_slice_mut::<u8, i32>(
                    &mut slab[layout.off_cu_seqlens + (s_idx + 1) * 4
                        ..layout.off_cu_seqlens + (s_idx + 2) * 4],
                )[0] = cursor as i32;

                let needed_blocks = (seq.context_len as usize)
                    .div_ceil(logical_page_size)
                    .min(max_blocks);
                let fill_n = seq.block_table.len().min(needed_blocks);
                let row_off = slot * max_blocks;
                let (copy_start, copy_end) = compute_block_table_upload_span(
                    &seq.block_table,
                    &bt_slice[row_off..row_off + max_blocks],
                    fill_n,
                    self.slot_uploaded_bt_len[slot],
                );
                if copy_end > copy_start {
                    if copy_start == 0 {
                        self.slot_uploaded_bt_len[slot] = 0;
                    }
                    bt_slice[row_off + copy_start..row_off + copy_end]
                        .copy_from_slice(&seq.block_table[copy_start..copy_end]);
                }
                bt_copy_spans[s_idx] = (slot, copy_start, copy_end);
            }

            if !all_greedy {
                let pids_slice: &mut [i32] = bytemuck::cast_slice_mut(
                    &mut self.graph_io.h_penalty_token_ids.as_mut_slice()
                        [..total_tokens * MAX_GPU_PENALTY_LEN * 4],
                );
                let mut r = 0usize;
                for (s_idx, seq) in plan.sequences.iter().enumerate() {
                    let slot = self.graph_io.prepared_state_indices[s_idx];
                    let rp = seq.sampling.repetition_penalty;
                    let apply = (rp - 1.0).abs() > 1e-5;
                    let mut seen_list: Vec<i32> = if apply {
                        self.seq_seen_tokens[slot]
                            .iter()
                            .take(MAX_GPU_PENALTY_LEN)
                            .map(|&t| t as i32)
                            .collect()
                    } else {
                        Vec::new()
                    };
                    for j in 0..seq.token_ids.len() {
                        bytemuck::cast_slice_mut::<u8, f32>(
                            &mut slab[layout.off_rep_penalties + r * 4
                                ..layout.off_rep_penalties + (r + 1) * 4],
                        )[0] = rp;
                        let plen = if apply {
                            if j == 0 && seen_list.len() < MAX_GPU_PENALTY_LEN {
                                let tok0 = seq.token_ids[0] as i32;
                                if !seen_list.contains(&tok0) {
                                    seen_list.push(tok0);
                                }
                            }
                            let p = seen_list.len().min(MAX_GPU_PENALTY_LEN);
                            let dst_off = r * MAX_GPU_PENALTY_LEN;
                            pids_slice[dst_off..dst_off + p].copy_from_slice(&seen_list[..p]);
                            p as i32
                        } else {
                            0
                        };
                        bytemuck::cast_slice_mut::<u8, i32>(
                            &mut slab[layout.off_penalty_lens + r * 4
                                ..layout.off_penalty_lens + (r + 1) * 4],
                        )[0] = plen;
                        r += 1;
                    }
                }
            }
        }

        // Copy PLE into pinned staging only when NOT deferred to Split-Verify L0 overlap.
        let ple_bytes = total_tokens * QWEN4_HIDDEN_SIZE * 2;
        let upload_ple_now = !defer_ple
            && self.ple_weights.is_some()
            && self.ple_table.is_some()
            && self.host_ple_f16.len() >= total_tokens * QWEN4_HIDDEN_SIZE;
        if upload_ple_now {
            let src: &[u8] =
                bytemuck::cast_slice(&self.host_ple_f16[..total_tokens * QWEN4_HIDDEN_SIZE]);
            self.graph_io.h_ple_emb.as_mut_slice()[..ple_bytes].copy_from_slice(src);
        }

        // Issue ONE single async H2D for the entire metadata slab + delta-only block table!
        let slab_upload_bytes = if all_greedy {
            layout.greedy_upload_bytes
        } else {
            layout.total_bytes
        };
        unsafe {
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_ver_meta_slab.raw_mut_ptr(),
                &self.graph_io.h_ver_meta_slab.as_slice()[..slab_upload_bytes],
                &self.stream,
            )?;
            let h_bt_bytes = self.graph_io.h_block_table.as_slice();
            let d_bt_base = self.graph_io.d_block_table.raw_mut_ptr() as *mut u8;
            for &(slot, copy_start, copy_end) in &bt_copy_spans[..num_seqs] {
                if copy_end > copy_start {
                    let byte_off = (slot * max_blocks + copy_start) * 4;
                    let copy_b = (copy_end - copy_start) * 4;
                    self.runtime.memcpy_h2d_async(
                        d_bt_base.add(byte_off) as *mut c_void,
                        &h_bt_bytes[byte_off..byte_off + copy_b],
                        &self.stream,
                    )?;
                }
                self.slot_uploaded_bt_len[slot] = copy_end;
            }
            if upload_ple_now {
                self.runtime.memcpy_h2d_async(
                    self.graph_io.d_ple_emb.raw_mut_ptr(),
                    &self.graph_io.h_ple_emb.as_slice()[..ple_bytes],
                    &self.copy_stream,
                )?;
                self.ple_ready_ev.record(&self.copy_stream)?;
                self.stream.wait_event(&self.ple_ready_ev)?;
            }
            if !all_greedy && has_rep_penalty {
                self.runtime.memcpy_h2d_async(
                    self.graph_io.d_penalty_token_ids.raw_mut_ptr(),
                    &self.graph_io.h_penalty_token_ids.as_slice()
                        [..total_tokens * MAX_GPU_PENALTY_LEN * 4],
                    &self.stream,
                )?;
            }
        }

        let h2d_ms = t_h2d_start
            .map(|t| t.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        if let Some(ref mut prof) = self.profiler {
            if plan.sequences.iter().any(|s| s.seq_id != 0) {
                prof.last_ple_ms = ple_ms;
                prof.last_h2d_ms = h2d_ms;
                prof.graph_start_ev.record(&self.stream)?;
            }
        }

        self.graph_io.prepared_total_tokens = total_tokens;
        self.graph_io.prepared_num_seqs = num_seqs;
        self.graph_io.prepared_max_seq_tokens = max_seq_tokens;
        self.graph_io.prepared_max_vis = max_vis;
        self.graph_io.prepared_uniform_seq_len = uniform_seq_len;
        self.graph_io.prepared_is_spec_verify = is_spec_verify;
        self.graph_io.prepared_all_greedy = all_greedy;
        Ok(())
    }

    /// Launch DFlash2 `ctx_kv_graph` asynchronously on `self.stream` right after Verify finishes,
    /// overlapping context-KV projection with Verify D2H on `self.copy_stream` + CPU TP reduce!
    fn launch_async_dflash2_ctx_kv(&mut self, plan: &StepPlan) -> Result<()> {
        if !plan.is_pure_decode || plan.sequences.is_empty() {
            return Ok(());
        }
        let Qwen4SpecDrafterGpu::DFlash2(ref mut drafter) = self.spec_drafter else {
            return Ok(());
        };
        let d_aux = self.graph_io.d_dflash_aux.as_ptr();
        if d_aux.is_null() {
            return Ok(());
        }
        let seq_slots: Vec<u32> = self
            .graph_io
            .prepared_state_indices
            .iter()
            .map(|&s| s as u32)
            .collect();
        let cublas_arc = Arc::clone(&self.cublas);
        let cublas = cublas_arc.lock().map_err(|_| {
            Sm75Error::Internal("CublasHandle mutex poisoned during async ctx_kv".to_string())
        })?;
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
            embed_tokens_tp: self.embed_tokens.as_ptr(),
            vocab_start: self.vocab_offset as u32,
            vocab_end: self.vocab_end as u32,
            lm_head_tp: self.lm_head_tp.raw_weight_ptr(),
            lm_head_int8: self.lm_head_tp.shared_int8_view(),
            vocab_size: self.vocab_size as u32,
            arena: &mut self.arena,
        };
        let _ = drafter.launch_ctx_kv_async(
            &refs,
            &seq_slots,
            &self.graph_io.prepared_start_positions,
            &self.graph_io.prepared_row_offsets,
            &self.graph_io.prepared_seq_lens,
            d_aux,
        )?;
        Ok(())
    }

    /// Overlap Verify output D2H on `self.copy_stream` with asynchronous DFlash2 `ctx_kv_graph`
    /// on `self.stream`, synchronizing ONLY `self.copy_stream` before CPU TP reduce & verification!
    fn finish_decode_graph_outputs_inner(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        let lm_rows = self.graph_io.prepared_total_tokens;
        let num_seqs = self.graph_io.prepared_num_seqs;
        let max_vis = self.graph_io.prepared_max_vis;
        let all_greedy = self.graph_io.prepared_all_greedy;
        let extract_k = GPU_STOCHASTIC_EXTRACT_K;
        let is_real_req = plan.sequences.iter().any(|s| s.seq_id != 0);

        if let Some(ref prof) = self.profiler {
            if is_real_req {
                prof.graph_end_ev.record(&self.stream)?;
            }
        }

        // Fence `copy_stream` on Verify completion, enqueue compact D2H on `copy_stream`, and
        // immediately kick off DFlash2 `ctx_kv_graph` on `self.stream` BEFORE host wait!
        self.verify_done_ev.record(&self.stream)?;
        self.copy_stream.wait_event(&self.verify_done_ev)?;

        let p2p_top1_done = all_greedy && self.can_use_p2p_top1_reduce(lm_rows);
        if all_greedy {
            let bytes = lm_rows * 4;
            unsafe {
                self.runtime.memcpy_d2h_async(
                    &mut self.graph_io.h_out_ids.as_mut_slice()[..bytes],
                    self.graph_io.d_out_ids.as_ptr(),
                    &self.copy_stream,
                )?;
                if !p2p_top1_done {
                    self.runtime.memcpy_d2h_async(
                        &mut self.graph_io.h_out_vals.as_mut_slice()[..bytes],
                        self.graph_io.d_out_vals.as_ptr(),
                        &self.copy_stream,
                    )?;
                }
            }
        } else {
            let bytes = lm_rows * extract_k * 4;
            unsafe {
                self.runtime.memcpy_d2h_async(
                    &mut self.graph_io.h_out_topk_ids.as_mut_slice()[..bytes],
                    self.graph_io.d_out_topk_ids.as_ptr(),
                    &self.copy_stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    &mut self.graph_io.h_out_topk_vals.as_mut_slice()[..bytes],
                    self.graph_io.d_out_topk_vals.as_ptr(),
                    &self.copy_stream,
                )?;
            }
        }

        // Kick off DFlash2 `ctx_kv_graph` on `self.stream` while `copy_stream` transfers Verify outputs!
        self.launch_async_dflash2_ctx_kv(plan)?;

        // Synchronize ONLY `copy_stream` so `self.stream` stays busy running `ctx_kv_graph`!
        self.copy_stream.synchronize()?;

        let t_fin = if self.profiler.is_some() && is_real_req {
            Some(Instant::now())
        } else {
            None
        };

        let (raw_ids, raw_vals): (Vec<i32>, Vec<f32>) = if all_greedy {
            let ids: &[i32] =
                bytemuck::cast_slice(&self.graph_io.h_out_ids.as_slice()[..lm_rows * 4]);
            let vals = if p2p_top1_done {
                Vec::new()
            } else {
                bytemuck::cast_slice::<u8, f32>(&self.graph_io.h_out_vals.as_slice()[..lm_rows * 4])
                    .to_vec()
            };
            (ids.to_vec(), vals)
        } else {
            let bytes = lm_rows * extract_k * 4;
            let ids: &[i32] =
                bytemuck::cast_slice(&self.graph_io.h_out_topk_ids.as_slice()[..bytes]);
            let vals: &[f32] =
                bytemuck::cast_slice(&self.graph_io.h_out_topk_vals.as_slice()[..bytes]);
            (ids.to_vec(), vals.to_vec())
        };

        let state_indices = self.graph_io.prepared_state_indices.clone();
        let row_offsets = self.graph_io.prepared_row_offsets.clone();
        let start_positions = self.graph_io.prepared_start_positions.clone();
        let d_dflash_aux = if self.spec_drafter.needs_dflash_aux() {
            self.graph_io.d_dflash_aux.as_ptr()
        } else {
            std::ptr::null()
        };
        let d_mtp_multi = if self.spec_drafter.needs_mtp_multi_hidden() {
            self.graph_io.d_mtp_multi_hidden.as_ptr()
        } else {
            std::ptr::null()
        };

        let out = self.finalize_and_propose(
            plan,
            !all_greedy,
            lm_rows,
            true,
            extract_k,
            &raw_ids,
            &raw_vals,
            None,
            &state_indices,
            &row_offsets,
            &start_positions,
            d_dflash_aux,
            d_mtp_multi,
        )?;

        if let Some(t0) = t_fin {
            let finalize_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if let Some(ref mut prof) = self.profiler {
                prof.log_graph_replay(self.rank, num_seqs, lm_rows, max_vis, finalize_ms);
            }
        }

        Ok(out)
    }

    /// Zero-Bubble Split-Verify L0 / L1..39 dual CUDA Graph step:
    /// 1. Upload single `h_ver_meta_slab` (1 async H2D) + delta block table on `self.stream`.
    /// 2. Launch **Graph L0** (Embed + Layer 0) on `self.stream`.
    /// 3. In parallel on CPU + `self.copy_stream`: lookup/broadcast PLE + async H2D -> `ple_ready_ev`.
    /// 4. Fence `self.stream.wait_event(&ple_ready_ev)` -> launch **Graph L1..39** (Layers 1..39 + lm_head).
    /// 5. Overlap `copy_stream` D2H with async DFlash2 `ctx_kv_graph` on `self.stream`!
    fn run_split_verify_l0_l1_step(
        &mut self,
        plan: &StepPlan,
        bucket_key: usize,
    ) -> Result<ForwardOutput> {
        self.prepare_decode_graph_inputs_inner(plan, true)?;
        let warmed = self.verify_split_warmed.contains(&bucket_key);
        let stream_raw = self.stream.raw();

        // Stage A: Launch (or warm/capture+replay) Graph L0 (Embed + Layer 0).
        if !warmed {
            self.run_decode_graph_body_stage(TransformerStage::EmbedAndLayer0)?;
        } else {
            let replayed_l0 = {
                let mut map = self.verify_l0_graphs.lock().map_err(|_| {
                    Sm75Error::Internal("verify_l0_graphs mutex poisoned".to_string())
                })?;
                if let Some(g_l0) = map.get_mut(&bucket_key) {
                    unsafe {
                        g_l0.replay_key_on_raw_stream(bucket_key, stream_raw)?;
                    }
                    true
                } else {
                    false
                }
            };
            if !replayed_l0 {
                // G07 / #2032 dual `tp_sync` barrier bracketing L0 CUDA Graph capture.
                let pre_res = self.stream.synchronize();
                let all_pre_ok = self.tp_sync.barrier_all_ok(self.rank as u32, pre_res.is_ok());
                if !all_pre_ok {
                    pre_res?;
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: format!(
                            "Qwen4 Split-Verify L0 pre-capture sync failed on >=1 TP rank (bucket={bucket_key})"
                        ),
                    });
                }
                let mut g_l0 = ThreadLocalCudaGraph::new(Arc::clone(&self.runtime), vec![]);
                let cap_res = unsafe {
                    g_l0.capture_key_on_raw_stream(bucket_key, stream_raw, || {
                        self.run_decode_graph_body_stage(TransformerStage::EmbedAndLayer0)
                    })
                };
                let all_cap_ok = self.tp_sync.barrier_all_ok(self.rank as u32, cap_res.is_ok());
                if all_cap_ok {
                    unsafe {
                        g_l0.replay_key_on_raw_stream(bucket_key, stream_raw)?;
                    }
                    self.verify_l0_graphs
                        .lock()
                        .map_err(|_| {
                            Sm75Error::Internal("verify_l0_graphs mutex poisoned".to_string())
                        })?
                        .insert(bucket_key, g_l0);
                } else {
                    cap_res?;
                    self.run_decode_graph_body_stage(TransformerStage::EmbedAndLayer0)?;
                }
            }
        }

        // Stage B: Overlap CPU PLE lookup + TP broadcast + `copy_stream` H2D behind GPU Graph L0!
        let total_tokens = self.graph_io.prepared_total_tokens;
        let ple_bytes = total_tokens * QWEN4_HIDDEN_SIZE * 2;
        let t_ple = if self.profiler.is_some() {
            Some(Instant::now())
        } else {
            None
        };
        self.gather_and_broadcast_ple(plan)?;
        if self.host_ple_f16.len() >= total_tokens * QWEN4_HIDDEN_SIZE {
            let src: &[u8] =
                bytemuck::cast_slice(&self.host_ple_f16[..total_tokens * QWEN4_HIDDEN_SIZE]);
            self.graph_io.h_ple_emb.as_mut_slice()[..ple_bytes].copy_from_slice(src);
            unsafe {
                self.runtime.memcpy_h2d_async(
                    self.graph_io.d_ple_emb.raw_mut_ptr(),
                    &self.graph_io.h_ple_emb.as_slice()[..ple_bytes],
                    &self.copy_stream,
                )?;
            }
            self.ple_ready_ev.record(&self.copy_stream)?;
            self.stream.wait_event(&self.ple_ready_ev)?;
        }
        if let Some(t0) = t_ple {
            let ple_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if let Some(ref mut prof) = self.profiler {
                if plan.sequences.iter().any(|s| s.seq_id != 0) {
                    prof.last_ple_ms = ple_ms;
                }
            }
        }

        // Stage C: Launch (or warm/capture+replay) Graph L1..39 (Layers 1..39 + Final HC + lm_head).
        if !warmed {
            self.run_decode_graph_body_stage(TransformerStage::Layers1ToEnd)?;
            self.verify_split_warmed.insert(bucket_key);
        } else {
            let replayed_l1 = {
                let mut map = self.verify_l1_graphs.lock().map_err(|_| {
                    Sm75Error::Internal("verify_l1_graphs mutex poisoned".to_string())
                })?;
                if let Some(g_l1) = map.get_mut(&bucket_key) {
                    unsafe {
                        g_l1.replay_key_on_raw_stream(bucket_key, stream_raw)?;
                    }
                    true
                } else {
                    false
                }
            };
            if !replayed_l1 {
                // G07 / #2032 dual `tp_sync` barrier bracketing L1 CUDA Graph capture.
                let pre_res = self.stream.synchronize();
                let all_pre_ok = self.tp_sync.barrier_all_ok(self.rank as u32, pre_res.is_ok());
                if !all_pre_ok {
                    pre_res?;
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: format!(
                            "Qwen4 Split-Verify L1 pre-capture sync failed on >=1 TP rank (bucket={bucket_key})"
                        ),
                    });
                }
                let mut g_l1 = ThreadLocalCudaGraph::new(Arc::clone(&self.runtime), vec![]);
                let cap_res = unsafe {
                    g_l1.capture_key_on_raw_stream(bucket_key, stream_raw, || {
                        self.run_decode_graph_body_stage(TransformerStage::Layers1ToEnd)
                    })
                };
                let all_cap_ok = self.tp_sync.barrier_all_ok(self.rank as u32, cap_res.is_ok());
                if all_cap_ok {
                    unsafe {
                        g_l1.replay_key_on_raw_stream(bucket_key, stream_raw)?;
                    }
                    self.verify_l1_graphs
                        .lock()
                        .map_err(|_| {
                            Sm75Error::Internal("verify_l1_graphs mutex poisoned".to_string())
                        })?
                        .insert(bucket_key, g_l1);
                } else {
                    cap_res?;
                    self.run_decode_graph_body_stage(TransformerStage::Layers1ToEnd)?;
                }
            }
        }

        // Stage D: Overlap `copy_stream` Verify D2H with async DFlash2 `ctx_kv_graph`!
        self.finish_decode_graph_outputs_inner(plan)
    }

    /// Execute the 40-layer Qwen4 forward pass + optional `final_hc_mixer`, `lm_head_tp`, and
    /// GPU argmax / top-K sampling.
    ///
    /// When `view.in_cuda_graph == true`: strictly 100% pure GPU kernels, ZERO `stream.synchronize()`,
    /// ZERO NCCL calls, ZERO pageable H2D/D2H, and ZERO dynamic host loops over slot permutations!
    unsafe fn run_transformer_gpu(
        &mut self,
        cublas: &CublasHandle,
        view: &StepView,
        eager: Option<&EagerHostMeta<'_>>,
    ) -> Result<()> {
        self.run_transformer_gpu_stage(cublas, view, eager, TransformerStage::Full)
    }

    unsafe fn run_transformer_gpu_stage(
        &mut self,
        cublas: &CublasHandle,
        view: &StepView,
        eager: Option<&EagerHostMeta<'_>>,
        stage: TransformerStage,
    ) -> Result<()> {
        let total_tokens = view.total_tokens;
        let num_seqs = view.num_seqs;
        let humming_locks = self.humming_locks.raw_mut_ptr() as *mut i32;
        let prof_on = !view.in_cuda_graph && self.profiler.is_some();
        let use_hc_sp = view.use_hc_sp && !view.in_cuda_graph && self.tp > 1;
        let t_pad = if use_hc_sp {
            total_tokens.div_ceil(self.tp) * self.tp
        } else {
            total_tokens
        };
        let t_local = if use_hc_sp { t_pad / self.tp } else { total_tokens };

        let d_hc_streams = self.arena.alloc(t_pad * QWEN4_HC_HIDDEN * 2)?;
        let d_block_in = self.arena.alloc(t_pad * QWEN4_HIDDEN_SIZE * 2)?;
        let d_block_out = self.arena.alloc(t_pad * QWEN4_HIDDEN_SIZE * 2)?;
        let d_inj_logits = self.arena.alloc(t_pad * QWEN4_HC_COUNT * 2)?;
        let d_local_attn_out = self.arena.alloc(t_pad * QWEN4_HIDDEN_SIZE * 2)?;
        let d_local_mlp_out = self.arena.alloc(t_pad * QWEN4_HIDDEN_SIZE * 2)?;
        let d_hc_rs_buf = if use_hc_sp {
            Some(self.arena.alloc(t_local * QWEN4_HIDDEN_SIZE * 2)?)
        } else {
            None
        };
        let d_hc_block_in_local = if use_hc_sp {
            Some(self.arena.alloc(t_local * QWEN4_HIDDEN_SIZE * 2)?)
        } else {
            None
        };

        if t_pad > total_tokens {
            let tail = t_pad - total_tokens;
            self.runtime.memset_zero_async(
                (d_hc_streams.as_mut_ptr() as *mut u8)
                    .add(total_tokens * QWEN4_HC_HIDDEN * 2) as *mut c_void,
                tail * QWEN4_HC_HIDDEN * 2,
                &self.stream,
            )?;
            self.runtime.memset_zero_async(
                (d_inj_logits.as_mut_ptr() as *mut u8)
                    .add(total_tokens * QWEN4_HC_COUNT * 2) as *mut c_void,
                tail * QWEN4_HC_COUNT * 2,
                &self.stream,
            )?;
            self.runtime.memset_zero_async(
                (d_local_attn_out.as_mut_ptr() as *mut u8)
                    .add(total_tokens * QWEN4_HIDDEN_SIZE * 2) as *mut c_void,
                tail * QWEN4_HIDDEN_SIZE * 2,
                &self.stream,
            )?;
            self.runtime.memset_zero_async(
                (d_local_mlp_out.as_mut_ptr() as *mut u8)
                    .add(total_tokens * QWEN4_HIDDEN_SIZE * 2) as *mut c_void,
                tail * QWEN4_HIDDEN_SIZE * 2,
                &self.stream,
            )?;
        }

        // 1. Vocab-Parallel Embedding Lookup + 1x hidden AllReduce + optional 1..=8-image ViT
        //    embedding replacement + HC 4-stream expand.
        let vision_batch_opt = if view.in_cuda_graph {
            None
        } else {
            eager.and_then(|em| em.plan.vision.as_ref())
        };
        let has_vision_embeds = vision_batch_opt.is_some_and(|vb| !vb.patch_embeds_f16.is_empty());
        let vision_global_positions: Vec<i32> = if has_vision_embeds {
            let em = eager.expect("eager host meta required for vision injection");
            let mut pos = Vec::new();
            for (s_idx, seq) in em.plan.sequences.iter().enumerate() {
                let base = em.h_cu_seqlens[s_idx];
                for &rel_p in &seq.vision_token_positions {
                    let g = base + rel_p as i32;
                    if (g as usize) < total_tokens {
                        pos.push(g);
                    }
                }
            }
            pos
        } else {
            Vec::new()
        };

        let mut pending_unreduced: Option<*const c_void> = None;
        if stage == TransformerStage::Layers1ToEnd {
            // Split-Verify L1..39 entry: restore Layer 0 handoff state from fixed `DecodeGraphIO` buffers!
            self.runtime.memcpy_d2d_async(
                d_hc_streams.as_mut_ptr(),
                self.graph_io.d_split_hc_streams.as_ptr(),
                total_tokens * QWEN4_HC_HIDDEN * 2,
                &self.stream,
            )?;
            self.runtime.memcpy_d2d_async(
                d_inj_logits.as_mut_ptr(),
                self.graph_io.d_split_inj_logits.as_ptr(),
                total_tokens * QWEN4_HC_COUNT * 2,
                &self.stream,
            )?;
            self.runtime.memcpy_d2d_async(
                d_local_mlp_out.as_mut_ptr(),
                self.graph_io.d_split_local_mlp_out.as_ptr(),
                total_tokens * QWEN4_HIDDEN_SIZE * 2,
                &self.stream,
            )?;
            pending_unreduced = Some(d_local_mlp_out.as_ptr());
        } else if self.tp <= 1 && !has_vision_embeds {
            let t_ep = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            self.aot.vocab_parallel_embed_hc_fp16(
                self.embed_tokens.as_ptr(),
                view.d_token_ids,
                d_hc_streams.as_mut_ptr(),
                total_tokens as i64,
                QWEN4_HIDDEN_SIZE as i32,
                QWEN4_HC_COUNT as i32,
                0,
                self.vocab_size as i32,
                self.stream.raw(),
            )?;
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ep, PROF_EMBED_PLE)?;
        } else {
            let t_ep1 = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            let embed_dst = if self.tp <= 1 {
                d_block_out.as_mut_ptr()
            } else {
                d_block_in.as_mut_ptr()
            };
            self.aot.vocab_parallel_embed_hc_fp16(
                self.embed_tokens.as_ptr(),
                view.d_token_ids,
                embed_dst,
                total_tokens as i64,
                QWEN4_HIDDEN_SIZE as i32,
                1,
                self.vocab_offset as i32,
                self.vocab_end as i32,
                self.stream.raw(),
            )?;
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ep1, PROF_EMBED_PLE)?;
            if self.tp > 1 {
                let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                self.tp_allreduce_fp16(
                    d_block_in.as_ptr(),
                    d_block_out.as_mut_ptr(),
                    total_tokens,
                    QWEN4_HIDDEN_SIZE,
                    view.in_cuda_graph,
                )?;
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
            }
            if has_vision_embeds {
                let vb = vision_batch_opt.unwrap();
                let n_vis_emb = vb.patch_embeds_f16.len() / QWEN4_HIDDEN_SIZE;
                let n_copy = n_vis_emb.min(vision_global_positions.len());
                if n_copy > 0 {
                    let vis_mark = self.arena.checkpoint();
                    let row_bytes = QWEN4_HIDDEN_SIZE * 2;
                    let d_vis_emb = self.arena.alloc(n_copy * row_bytes)?;
                    self.runtime.memcpy_h2d_async(
                        d_vis_emb.as_mut_ptr(),
                        bytemuck::cast_slice(&vb.patch_embeds_f16[..n_copy * QWEN4_HIDDEN_SIZE]),
                        &self.stream,
                    )?;
                    // Coalesce contiguous visual token spans (at most 8 spans for 1..=8 images).
                    let mut idx = 0usize;
                    while idx < n_copy {
                        let start_dst = vision_global_positions[idx] as usize;
                        let mut span = 1usize;
                        while idx + span < n_copy
                            && vision_global_positions[idx + span] as usize == start_dst + span
                        {
                            span += 1;
                        }
                        let src_ptr =
                            (d_vis_emb.as_ptr() as *const u8).add(idx * row_bytes) as *const c_void;
                        let dst_ptr = (d_block_out.as_mut_ptr() as *mut u8)
                            .add(start_dst * row_bytes)
                            as *mut c_void;
                        self.runtime.memcpy_d2d_async(
                            dst_ptr,
                            src_ptr,
                            span * row_bytes,
                            &self.stream,
                        )?;
                        idx += span;
                    }
                    self.arena.restore(vis_mark);
                }
            }
            let t_ep2 = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            self.aot.hc_expand_streams_fp16(
                d_block_out.as_ptr(),
                d_hc_streams.as_mut_ptr(),
                total_tokens as i64,
                QWEN4_HIDDEN_SIZE as i32,
                QWEN4_HC_COUNT as i32,
                self.stream.raw(),
            )?;
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ep2, PROF_EMBED_PLE)?;
        }

        let top_k = self.config.effective_moe_top_k() as usize;
        let alpha_max = if self.config.moe_norm_calibration {
            self.config.moe_alpha_max
        } else {
            0.0f32
        };
        let kv_fmt = self.kv_dtype.aot_format_id();
        let kv_row_elems: i64 = match self.kv_dtype {
            KvCacheDType::Fp16 => 256,
            KvCacheDType::Fp8 => 256,
            KvCacheDType::Nvfp4 => 144,
        };
        let conv_is_prefill = if view.is_all_single_token { 0i32 } else { 1i32 };
        let conv_cu_ptr = if view.is_all_single_token {
            std::ptr::null()
        } else {
            view.d_cu_seqlens
        };
        // Only use multi-slot speculative ring kernels on pure decode/verify steps (`!has_prefill`),
        // so short prompts (`2..=max_spec_slots` tokens) always commit post-prompt recurrent state to slot 0!
        let use_spec_state_kernels = self.max_spec_slots > 1
            && !view.has_prefill
            && view.max_seq_tokens <= self.max_spec_slots;

        let d_hc_local_ptr = (d_hc_streams.as_mut_ptr() as *mut u8)
            .add(self.rank * t_local * QWEN4_HC_HIDDEN * 2) as *mut c_void;
        let d_inj_local_ptr = (d_inj_logits.as_mut_ptr() as *mut u8)
            .add(self.rank * t_local * QWEN4_HC_COUNT * 2) as *mut c_void;

        let num_layers = self.layers.len();
        let has_ple = self.ple_weights.is_some() && self.ple_conv_state.is_some();
        let dump_on = self.dump_layer_stats
            && !view.in_cuda_graph
            && self.rank == 0
            && total_tokens > 0
            && total_tokens <= 128;
        let dump_last_tok = total_tokens.saturating_sub(1);
        let layer_range = match stage {
            TransformerStage::Full => 0..num_layers,
            TransformerStage::EmbedAndLayer0 => 0..num_layers.min(1),
            TransformerStage::Layers1ToEnd => num_layers.min(1)..num_layers,
        };

        for layer_idx in layer_range {
            // Optional DeepStack multimodal visual injection on matching transformer layers.
            if let Some(vb) = vision_batch_opt {
                if !vision_global_positions.is_empty() {
                    if let Some((_, ds_f16)) = vb
                        .deepstack_embeds
                        .iter()
                        .find(|(l, data)| *l as usize == layer_idx && !data.is_empty())
                    {
                        let n_ds = (ds_f16.len() / QWEN4_HIDDEN_SIZE).min(vision_global_positions.len());
                        if n_ds > 0 {
                            let ds_mark = self.arena.checkpoint();
                            let d_ds_emb = self.arena.alloc(n_ds * QWEN4_HIDDEN_SIZE * 2)?;
                            let d_ds_idx = self.arena.alloc_typed::<i32>(n_ds)?;
                            self.runtime.memcpy_h2d_async(
                                d_ds_emb.as_mut_ptr(),
                                bytemuck::cast_slice(&ds_f16[..n_ds * QWEN4_HIDDEN_SIZE]),
                                &self.stream,
                            )?;
                            self.runtime.memcpy_h2d_async(
                                d_ds_idx.as_mut_ptr(),
                                bytemuck::cast_slice(&vision_global_positions[..n_ds]),
                                &self.stream,
                            )?;
                            // Inject into each of the 4 HC streams (`[T, 4, H]` strided via stream-0..3 views).
                            for c in 0..QWEN4_HC_COUNT {
                                let d_stream_indices: Vec<i32> = vision_global_positions[..n_ds]
                                    .iter()
                                    .map(|&p| p * (QWEN4_HC_COUNT as i32) + (c as i32))
                                    .collect();
                                self.runtime.memcpy_h2d_async(
                                    d_ds_idx.as_mut_ptr(),
                                    bytemuck::cast_slice(&d_stream_indices),
                                    &self.stream,
                                )?;
                                self.aot.vit_deepstack_inject_fp16(
                                    d_hc_streams.as_mut_ptr(),
                                    d_ds_emb.as_ptr(),
                                    d_ds_idx.as_ptr() as *const i32,
                                    n_ds as i32,
                                    QWEN4_HIDDEN_SIZE as i32,
                                    self.stream.raw(),
                                )?;
                            }
                            self.arena.restore(ds_mark);
                        }
                    }
                }
            }

            // Prefill HC-SP activates immediately after Layer 1 PLE (or Layer 0 if no PLE),
            // covering 79 of 81 HC blocks (97.5%) with 4x less HC compute and ZERO 80 MiB
            // pre-PLE multi-stream AllGather!
            let layer_hc_sp = use_hc_sp && (!has_ple || layer_idx >= QWEN4_PLE_LAYER_IDX);

            // --- Layer 1 PLE/Engram BEFORE attn_hyper_connection ---
            if layer_idx == QWEN4_PLE_LAYER_IDX && self.ple_weights.is_some() && self.ple_conv_state.is_some() {
                // First materialize Layer 0 MoE pending combine into `d_hc_streams` without norm.
                if let Some(local_ptr) = pending_unreduced.take() {
                    let mut fused_done = false;
                    if total_tokens <= P2P_PER_TOK_MAX_TOKENS
                        && self.can_use_p2p(total_tokens, QWEN4_HIDDEN_SIZE)
                    {
                        if let Some(ref p2p) = self.p2p_buffers {
                            let p2p_args = p2p.build_args(
                                local_ptr,
                                std::ptr::null_mut(),
                                std::ptr::null(),
                                std::ptr::null_mut(),
                                total_tokens as i64,
                                QWEN4_HIDDEN_SIZE as i32,
                                QWEN4_RMS_EPS,
                            );
                            let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                            match self.aot.p2p_allreduce_hc_combine_norm_fp16(
                                &p2p_args,
                                d_hc_streams.as_ptr(),
                                d_inj_logits.as_ptr(),
                                std::ptr::null(),
                                d_hc_streams.as_mut_ptr(),
                                std::ptr::null_mut(),
                                QWEN4_HC_COUNT as i32,
                                self.stream.raw(),
                            ) {
                                Ok(()) => {
                                    prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
                                    fused_done = true;
                                }
                                Err(Sm75Error::AotKernel {
                                    status: SM75_ERR_UNSUPPORTED,
                                    ..
                                }) => {}
                                Err(err) => return Err(err),
                            }
                        }
                    }
                    if !fused_done {
                        let red_ptr = if self.tp > 1 {
                            let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                            self.tp_allreduce_fp16(
                                local_ptr,
                                d_block_out.as_mut_ptr(),
                                total_tokens,
                                QWEN4_HIDDEN_SIZE,
                                view.in_cuda_graph,
                            )?;
                            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
                            d_block_out.as_ptr()
                        } else {
                            local_ptr
                        };
                        let t_hc = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        self.aot.hc_combine_norm_fp16(
                            d_hc_streams.as_ptr(),
                            red_ptr,
                            d_inj_logits.as_ptr(),
                            std::ptr::null(),
                            d_hc_streams.as_mut_ptr(),
                            std::ptr::null_mut(),
                            total_tokens as i64,
                            QWEN4_HIDDEN_SIZE as i32,
                            QWEN4_HC_COUNT as i32,
                            QWEN4_RMS_EPS,
                            self.stream.raw(),
                        )?;
                        prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_hc, PROF_HC)?;
                    }
                }
                if dump_on {
                    self.dump_hidden_stats(
                        "layer1_pre_ple",
                        d_hc_streams.as_ptr(),
                        dump_last_tok,
                        QWEN4_HC_HIDDEN,
                        total_tokens,
                    )?;
                }

                // Gather PLE on CPU (overlapped with Layer 0 GPU work!) if eager; graph path pre-uploaded!
                let ple_mark = self.arena.checkpoint();
                let d_ple_emb_ptr: *const c_void = if !view.d_ple_emb.is_null() {
                    view.d_ple_emb
                } else if let Some(em) = eager {
                    self.gather_and_broadcast_ple(em.plan)?;
                    if self.host_ple_f16.len() < total_tokens * QWEN4_HIDDEN_SIZE {
                        std::ptr::null()
                    } else {
                        let bytes = total_tokens * QWEN4_HIDDEN_SIZE * 2;
                        self.eager_pins.ensure_ple_cap(&self.runtime, bytes)?;
                        let src_bytes: &[u8] =
                            bytemuck::cast_slice(&self.host_ple_f16[..total_tokens * QWEN4_HIDDEN_SIZE]);
                        self.eager_pins.ple_buf.as_mut_slice()[..bytes].copy_from_slice(src_bytes);
                        let d_ple_tmp = self.arena.alloc(bytes)?;
                        self.runtime.memcpy_h2d_async(
                            d_ple_tmp.as_mut_ptr(),
                            &self.eager_pins.ple_buf.as_slice()[..bytes],
                            &self.stream,
                        )?;
                        d_ple_tmp.as_ptr()
                    }
                } else {
                    std::ptr::null()
                };

                if !d_ple_emb_ptr.is_null() {
                    let t_ple = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    let ple_w = self.ple_weights.as_ref().unwrap();
                    let ple_st = self.ple_conv_state.as_ref().unwrap();
                    let kv_proj_ptr = ple_w.key_val_proj.as_ptr();
                    let norm_key_ptr = ple_w.norm_key.as_ptr();
                    let norm_query_ptr = ple_w.norm_query.as_ptr();
                    let norm_conv_ptr = ple_w.norm_conv.as_ptr();
                    let conv1d_ptr = ple_w.conv1d.as_ptr();
                    let ple_st_ptr = ple_st.raw_mut_ptr();

                    let (d_ple_key_ptr, d_ple_val_ptr) = if total_tokens == 1 {
                        let d_kv = self
                            .arena
                            .alloc((QWEN4_HC_HIDDEN + QWEN4_HIDDEN_SIZE) * 2)?;
                        linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            1,
                            QWEN4_HC_HIDDEN + QWEN4_HIDDEN_SIZE,
                            QWEN4_HIDDEN_SIZE,
                            d_ple_emb_ptr,
                            kv_proj_ptr,
                            d_kv.as_mut_ptr(),
                        )?;
                        let kp = d_kv.as_ptr();
                        let vp = (kp as *const u8).add(QWEN4_HC_HIDDEN * 2) as *const c_void;
                        (kp, vp)
                    } else {
                        let d_ple_key = self.arena.alloc(total_tokens * QWEN4_HC_HIDDEN * 2)?;
                        let d_ple_val = self.arena.alloc(total_tokens * QWEN4_HIDDEN_SIZE * 2)?;
                        linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            total_tokens,
                            QWEN4_HC_HIDDEN,
                            QWEN4_HIDDEN_SIZE,
                            d_ple_emb_ptr,
                            kv_proj_ptr,
                            d_ple_key.as_mut_ptr(),
                        )?;
                        let val_w_ptr = (kv_proj_ptr as *const u8)
                            .add(QWEN4_HC_HIDDEN * QWEN4_HIDDEN_SIZE * 2)
                            as *const c_void;
                        linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            total_tokens,
                            QWEN4_HIDDEN_SIZE,
                            QWEN4_HIDDEN_SIZE,
                            d_ple_emb_ptr,
                            val_w_ptr,
                            d_ple_val.as_mut_ptr(),
                        )?;
                        (d_ple_key.as_ptr(), d_ple_val.as_ptr())
                    };

                    let d_ple_gated = self.arena.alloc(total_tokens * QWEN4_HC_HIDDEN * 2)?;
                    let d_ple_conv_in = self.arena.alloc(total_tokens * QWEN4_HC_HIDDEN * 2)?;

                    self.aot.ple_gate_fp16(
                        d_ple_key_ptr,
                        d_ple_val_ptr,
                        d_hc_streams.as_ptr(),
                        norm_key_ptr,
                        norm_query_ptr,
                        norm_conv_ptr,
                        d_ple_gated.as_mut_ptr(),
                        d_ple_conv_in.as_mut_ptr(),
                        total_tokens as i64,
                        QWEN4_HIDDEN_SIZE as i32,
                        QWEN4_HC_COUNT as i32,
                        QWEN4_RMS_EPS,
                        self.stream.raw(),
                    )?;

                    // Pool3 mid-chunk PLE Conv checkpoint capture BEFORE conv overwrites `ple_st`.
                    if let (Some(em), Some(ref ple_ckpt)) = (eager, &self.pool3_bank.ple_conv) {
                        let row_bytes = QWEN4_HC_HIDDEN * 2;
                        let st9_bytes = QWEN4_PLE_STATE_LEN * row_bytes;
                        let wide_bytes = self.ple_state_buf_len * row_bytes;
                        for s in 0..num_seqs {
                            let rel = em.h_mid_ckpt_rel_offsets.get(s).copied().unwrap_or(-1);
                            let cslot = em.h_mid_ckpt_slots.get(s).copied().unwrap_or(-1);
                            if rel > 0 && cslot >= 0 && (cslot as usize) < self.pool3_bank.capacity_slots {
                                let rel_u = rel as usize;
                                let seq_base = em.h_cu_seqlens[s] as usize;
                                let live_slot = em.h_state_indices[s] as usize;
                                let prev = em.h_prev_accepted_slots[s] as usize;
                                let dst_base = (ple_ckpt.raw_mut_ptr() as *mut u8)
                                    .add((cslot as usize) * st9_bytes);
                                if rel_u >= QWEN4_PLE_STATE_LEN {
                                    let src = (d_ple_conv_in.as_ptr() as *const u8)
                                        .add((seq_base + rel_u - QWEN4_PLE_STATE_LEN) * row_bytes)
                                        as *const c_void;
                                    self.runtime.memcpy_d2d_async(
                                        dst_base as *mut c_void,
                                        src,
                                        st9_bytes,
                                        &self.stream,
                                    )?;
                                } else {
                                    let keep_old = QWEN4_PLE_STATE_LEN - rel_u;
                                    let old_src = (ple_st_ptr as *const u8)
                                        .add(live_slot * wide_bytes + (prev + rel_u) * row_bytes)
                                        as *const c_void;
                                    self.runtime.memcpy_d2d_async(
                                        dst_base as *mut c_void,
                                        old_src,
                                        keep_old * row_bytes,
                                        &self.stream,
                                    )?;
                                    let new_src = (d_ple_conv_in.as_ptr() as *const u8)
                                        .add(seq_base * row_bytes)
                                        as *const c_void;
                                    self.runtime.memcpy_d2d_async(
                                        dst_base.add(keep_old * row_bytes) as *mut c_void,
                                        new_src,
                                        rel_u * row_bytes,
                                        &self.stream,
                                    )?;
                                }
                            }
                        }
                    }

                    if use_spec_state_kernels {
                        // Zero-copy speculative PLE dilated conv (handles both seq_len=1 and K+1!).
                        self.aot.ple_dilated_conv_spec_fp16(
                            d_ple_conv_in.as_ptr(),
                            conv1d_ptr,
                            ple_st_ptr,
                            d_ple_gated.as_ptr(),
                            d_hc_streams.as_mut_ptr(),
                            view.d_state_indices,
                            view.d_prev_accepted_slots,
                            view.d_cu_seqlens,
                            num_seqs as i32,
                            0,
                            QWEN4_HC_HIDDEN as i32,
                            QWEN4_PLE_CONV_KERNEL as i32,
                            QWEN4_PLE_CONV_DILATION as i32,
                            self.ple_state_buf_len as i32,
                            self.stream.raw(),
                        )?;
                    } else if self.max_spec_slots > 1 {
                        // Prefill while spec mode is active: stage [num_seqs, 9, 8192] so stride=9 matches!
                        let row_bytes = QWEN4_HC_HIDDEN * 2;
                        let st9_bytes = QWEN4_PLE_STATE_LEN * row_bytes;
                        let wide_bytes = self.ple_state_buf_len * row_bytes;
                        let d_tmp_st = self.arena.alloc(num_seqs * st9_bytes)?;
                        let em = eager.expect("eager host meta required for long prefill PLE");
                        for s in 0..num_seqs {
                            let slot = em.h_state_indices[s] as usize;
                            let prev = em.h_prev_accepted_slots[s] as usize;
                            let src = (ple_st_ptr as *const u8)
                                .add(slot * wide_bytes + prev * row_bytes)
                                as *const c_void;
                            let dst = (d_tmp_st.as_mut_ptr() as *mut u8).add(s * st9_bytes)
                                as *mut c_void;
                            self.runtime.memcpy_d2d_async(dst, src, st9_bytes, &self.stream)?;
                        }
                        self.aot.ple_dilated_conv_add_fp16(
                            d_ple_conv_in.as_ptr(),
                            conv1d_ptr,
                            d_tmp_st.as_mut_ptr(),
                            d_ple_gated.as_ptr(),
                            d_hc_streams.as_mut_ptr(),
                            std::ptr::null(),
                            view.d_cu_seqlens,
                            total_tokens as i32,
                            num_seqs as i32,
                            QWEN4_HC_HIDDEN as i32,
                            QWEN4_PLE_CONV_KERNEL as i32,
                            QWEN4_PLE_CONV_DILATION as i32,
                            1,
                            self.stream.raw(),
                        )?;
                        for s in 0..num_seqs {
                            let slot = em.h_state_indices[s] as usize;
                            let src = (d_tmp_st.as_ptr() as *const u8).add(s * st9_bytes)
                                as *const c_void;
                            let dst = (ple_st_ptr as *mut u8).add(slot * wide_bytes) as *mut c_void;
                            self.runtime.memcpy_d2d_async(dst, src, st9_bytes, &self.stream)?;
                        }
                    } else {
                        self.aot.ple_dilated_conv_add_fp16(
                            d_ple_conv_in.as_ptr(),
                            conv1d_ptr,
                            ple_st_ptr,
                            d_ple_gated.as_ptr(),
                            d_hc_streams.as_mut_ptr(),
                            view.d_state_indices,
                            conv_cu_ptr,
                            total_tokens as i32,
                            num_seqs as i32,
                            QWEN4_HC_HIDDEN as i32,
                            QWEN4_PLE_CONV_KERNEL as i32,
                            QWEN4_PLE_CONV_DILATION as i32,
                            conv_is_prefill,
                            self.stream.raw(),
                        )?;
                    }
                    prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ple, PROF_EMBED_PLE)?;
                }
                if dump_on {
                    self.dump_hidden_stats(
                        "layer1_post_ple",
                        d_hc_streams.as_ptr(),
                        dump_last_tok,
                        QWEN4_HC_HIDDEN,
                        total_tokens,
                    )?;
                }
                self.arena.restore(ple_mark);
            }

            // --- Attention / GDN HyperConnection ---
            if layer_hc_sp {
                let rs_buf = d_hc_rs_buf.as_ref().unwrap().as_mut_ptr();
                let bin_loc = d_hc_block_in_local.as_ref().unwrap().as_mut_ptr();
                let pending_reduced = if let Some(pend_ptr) = pending_unreduced.take() {
                    let t_rs =
                        prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    self.hc_sp_reduce_scatter_f16(
                        pend_ptr,
                        rs_buf,
                        t_local * QWEN4_HIDDEN_SIZE,
                    )?;
                    prof_end_opt(
                        &mut self.profiler,
                        &self.runtime,
                        &self.stream,
                        prof_on,
                        t_rs,
                        PROF_COMM_AR,
                    )?;
                    Some(rs_buf as *const c_void)
                } else {
                    None
                };
                self.run_hc_block_fused(
                    cublas,
                    HcTarget::Attn(layer_idx),
                    d_hc_local_ptr,
                    None,
                    pending_reduced,
                    d_inj_local_ptr,
                    bin_loc,
                    d_block_out.as_mut_ptr(),
                    t_local,
                    false,
                )?;
                let t_ag = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                self.hc_sp_all_gather_f16(
                    bin_loc as *const c_void,
                    d_block_in.as_mut_ptr(),
                    t_local * QWEN4_HIDDEN_SIZE,
                )?;
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ag, PROF_COMM_AR)?;
            } else {
                let pend = pending_unreduced.take();
                self.run_hc_block_fused(
                    cublas,
                    HcTarget::Attn(layer_idx),
                    d_hc_streams.as_mut_ptr(),
                    pend,
                    None,
                    d_inj_logits.as_mut_ptr(),
                    d_block_in.as_mut_ptr(),
                    d_block_out.as_mut_ptr(),
                    total_tokens,
                    view.in_cuda_graph,
                )?;
            }

            // --- Wave 3: DFlash2 5-Layer Target Auxiliary Hidden Capture (`[T, 5, 2048]`) ---
            if !view.d_dflash_aux.is_null() {
                if let Some(feat_idx) = DFLASH2_TAP_LAYERS.iter().position(|&l| l == layer_idx) {
                    self.aot.copy_strided_rows_fp16(
                        d_block_in.as_ptr(),
                        view.d_dflash_aux,
                        total_tokens as i64,
                        QWEN4_HIDDEN_SIZE as i32,
                        (5 * QWEN4_HIDDEN_SIZE) as i32,
                        (feat_idx * QWEN4_HIDDEN_SIZE) as i32,
                        self.stream.raw(),
                    )?;
                }
            }

            // --- GDN or QSA Sequence Mixer (writes un-reduced `d_local_attn_out`) ---
            let seq_mark = self.arena.checkpoint();
            match self.layers[layer_idx].attn {
                AttentionBlockWeights::Gdn { gdn_idx, ref w } => {
                    let t_gdn = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    let q_h = self.gdn_q_heads;
                    let v_h = self.gdn_v_heads;
                    let conv_ch = self.gdn_conv_ch;
                    let v_span = v_h * 128;

                    let (d_qkv_ptr, d_z_ptr, d_a_ptr, d_b_ptr) = match &w.in_proj {
                        GdnInProjWeights::FusedFp16 { in_proj_all } => {
                            if total_tokens == 1 {
                                let total_out = conv_ch + v_span + 2 * v_h;
                                let d_all = self.arena.alloc(total_out * 2)?;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    1,
                                    total_out,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    in_proj_all.as_ptr(),
                                    d_all.as_mut_ptr(),
                                )?;
                                let base = d_all.as_ptr() as *const u8;
                                (
                                    base as *const c_void,
                                    base.add(conv_ch * 2) as *const c_void,
                                    base.add((conv_ch + v_span) * 2) as *const c_void,
                                    base.add((conv_ch + v_span + v_h) * 2) as *const c_void,
                                )
                            } else {
                                let d_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                                let d_z = self.arena.alloc(total_tokens * v_span * 2)?;
                                let d_a = self.arena.alloc(total_tokens * v_h * 2)?;
                                let d_b = self.arena.alloc(total_tokens * v_h * 2)?;
                                let w_base = in_proj_all.as_ptr() as *const u8;
                                let w_qkv = w_base as *const c_void;
                                let w_z =
                                    w_base.add(conv_ch * QWEN4_HIDDEN_SIZE * 2) as *const c_void;
                                let w_a = w_base.add((conv_ch + v_span) * QWEN4_HIDDEN_SIZE * 2)
                                    as *const c_void;
                                let w_b =
                                    w_base.add((conv_ch + v_span + v_h) * QWEN4_HIDDEN_SIZE * 2)
                                        as *const c_void;

                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    total_tokens,
                                    conv_ch,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    w_qkv,
                                    d_qkv.as_mut_ptr(),
                                )?;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    total_tokens,
                                    v_span,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    w_z,
                                    d_z.as_mut_ptr(),
                                )?;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    total_tokens,
                                    v_h,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    w_a,
                                    d_a.as_mut_ptr(),
                                )?;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    total_tokens,
                                    v_h,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    w_b,
                                    d_b.as_mut_ptr(),
                                )?;
                                (d_qkv.as_ptr(), d_z.as_ptr(), d_a.as_ptr(), d_b.as_ptr())
                            }
                        }
                        GdnInProjWeights::FusedInt8 {
                            in_proj_qkvz,
                            in_proj_ab_fp16,
                        } => {
                            let (d_a_ptr, d_b_ptr) = if total_tokens == 1 {
                                let d_ab = self.arena.alloc(2 * v_h * 2)?;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    1,
                                    2 * v_h,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    in_proj_ab_fp16.as_ptr(),
                                    d_ab.as_mut_ptr(),
                                )?;
                                let base = d_ab.as_ptr() as *const u8;
                                (base as *const c_void, base.add(v_h * 2) as *const c_void)
                            } else {
                                let d_a = self.arena.alloc(total_tokens * v_h * 2)?;
                                let d_b = self.arena.alloc(total_tokens * v_h * 2)?;
                                let w_ab = in_proj_ab_fp16.as_ptr() as *const u8;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    total_tokens,
                                    v_h,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    w_ab as *const c_void,
                                    d_a.as_mut_ptr(),
                                )?;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    total_tokens,
                                    v_h,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    w_ab.add(v_h * QWEN4_HIDDEN_SIZE * 2) as *const c_void,
                                    d_b.as_mut_ptr(),
                                )?;
                                (d_a.as_ptr(), d_b.as_ptr())
                            };
                            if total_tokens == 1 {
                                let d_qkvz = self.arena.alloc((conv_ch + v_span) * 2)?;
                                dispatch_dense_linear(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    &self.int8_act_scratch,
                                    self.num_sms,
                                    self.decode_w8a8,
                                    humming_locks,
                                    1,
                                    conv_ch + v_span,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    in_proj_qkvz,
                                    d_qkvz.as_mut_ptr(),
                                )?;
                                let base = d_qkvz.as_ptr() as *const u8;
                                (
                                    base as *const c_void,
                                    base.add(conv_ch * 2) as *const c_void,
                                    d_a_ptr,
                                    d_b_ptr,
                                )
                            } else {
                                let d_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                                let d_z = self.arena.alloc(total_tokens * v_span * 2)?;
                                let qkvz_mark = self.arena.checkpoint();
                                let d_qkvz =
                                    self.arena.alloc(total_tokens * (conv_ch + v_span) * 2)?;
                                let fused_res = (|| -> Result<()> {
                                    dispatch_dense_linear(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        &self.int8_act_scratch,
                                        self.num_sms,
                                        self.decode_w8a8,
                                        humming_locks,
                                        total_tokens,
                                        conv_ch + v_span,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        in_proj_qkvz,
                                        d_qkvz.as_mut_ptr(),
                                    )?;
                                    self.gdn_qkvz_split_tbl.split_fp16(
                                        &self.aot,
                                        &self.runtime,
                                        &self.stream,
                                        d_qkvz.as_ptr(),
                                        d_qkv.as_mut_ptr(),
                                        d_z.as_mut_ptr(),
                                        total_tokens,
                                    )
                                })();
                                self.arena.restore(qkvz_mark);
                                fused_res?;
                                (d_qkv.as_ptr(), d_z.as_ptr(), d_a_ptr, d_b_ptr)
                            }
                        }
                        GdnInProjWeights::Split {
                            in_proj_qkv,
                            in_proj_z,
                            in_proj_ab_fp16,
                        } => {
                            let d_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                            let d_z = self.arena.alloc(total_tokens * v_span * 2)?;
                            let (d_a_ptr, d_b_ptr) = if total_tokens == 1 {
                                let d_ab = self.arena.alloc(2 * v_h * 2)?;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    1,
                                    2 * v_h,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    in_proj_ab_fp16.as_ptr(),
                                    d_ab.as_mut_ptr(),
                                )?;
                                let base = d_ab.as_ptr() as *const u8;
                                (base as *const c_void, base.add(v_h * 2) as *const c_void)
                            } else {
                                let d_a = self.arena.alloc(total_tokens * v_h * 2)?;
                                let d_b = self.arena.alloc(total_tokens * v_h * 2)?;
                                let w_ab = in_proj_ab_fp16.as_ptr() as *const u8;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    total_tokens,
                                    v_h,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    w_ab as *const c_void,
                                    d_a.as_mut_ptr(),
                                )?;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    total_tokens,
                                    v_h,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    w_ab.add(v_h * QWEN4_HIDDEN_SIZE * 2) as *const c_void,
                                    d_b.as_mut_ptr(),
                                )?;
                                (d_a.as_ptr(), d_b.as_ptr())
                            };
                            // Quantize `d_block_in` ONCE per M-chunk when `M > 8 || decode_w8a8` or
                            // `M in 2..=8` with W2 `§11r` Transposed TC IMMA INT8 Group128!
                            let gdn_use_prequant = total_tokens > 8
                                || self.decode_w8a8
                                || ((2..=8).contains(&total_tokens)
                                    && self.aot.has_transposed_tc_gemm());
                            if gdn_use_prequant
                                && (in_proj_qkv.is_w8a8() || in_proj_z.is_w8a8())
                            {
                                let chunk_m = int8_scratch_chunk_rows(
                                    self.int8_act_scratch.cap_elems,
                                    QWEN4_HIDDEN_SIZE,
                                );
                                if chunk_m > 0 {
                                    let q_ptr = self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8;
                                    let s_ptr = self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32;
                                    let mut m_off = 0usize;
                                    while m_off < total_tokens {
                                        let cm = (total_tokens - m_off).min(chunk_m);
                                        let a_chunk = (d_block_in.as_ptr() as *const u8)
                                            .add(m_off * QWEN4_HIDDEN_SIZE * 2)
                                            as *const c_void;
                                        let qkv_chunk = (d_qkv.as_mut_ptr() as *mut u8)
                                            .add(m_off * conv_ch * 2)
                                            as *mut c_void;
                                        let z_chunk = (d_z.as_mut_ptr() as *mut u8)
                                            .add(m_off * v_span * 2)
                                            as *mut c_void;
                                        if cm > 8
                                            || self.decode_w8a8
                                            || ((2..=8).contains(&cm)
                                                && self.aot.has_transposed_tc_gemm())
                                        {
                                            self.aot.quantize_dynamic_group128_fp16_to_int8(
                                                a_chunk,
                                                q_ptr,
                                                s_ptr,
                                                cm as i32,
                                                QWEN4_HIDDEN_SIZE as i32,
                                                self.stream.raw(),
                                            )?;
                                        }
                                        dispatch_dense_prequant(
                                            &self.aot,
                                            cublas,
                                            &self.stream,
                                            self.num_sms,
                                            self.decode_w8a8,
                                            humming_locks,
                                            cm,
                                            conv_ch,
                                            QWEN4_HIDDEN_SIZE,
                                            a_chunk,
                                            q_ptr as *const i8,
                                            s_ptr as *const f32,
                                            in_proj_qkv,
                                            qkv_chunk,
                                        )?;
                                        dispatch_dense_prequant(
                                            &self.aot,
                                            cublas,
                                            &self.stream,
                                            self.num_sms,
                                            self.decode_w8a8,
                                            humming_locks,
                                            cm,
                                            v_span,
                                            QWEN4_HIDDEN_SIZE,
                                            a_chunk,
                                            q_ptr as *const i8,
                                            s_ptr as *const f32,
                                            in_proj_z,
                                            z_chunk,
                                        )?;
                                        m_off += cm;
                                    }
                                } else {
                                    let (q_ptr, s_ptr, act_mark) = acquire_int8_act_ptrs(
                                        &self.int8_act_scratch,
                                        &mut self.arena,
                                        total_tokens,
                                        QWEN4_HIDDEN_SIZE,
                                    )?;
                                    let proj_res = (|| -> Result<()> {
                                        self.aot.quantize_dynamic_group128_fp16_to_int8(
                                            d_block_in.as_ptr(),
                                            q_ptr,
                                            s_ptr,
                                            total_tokens as i32,
                                            QWEN4_HIDDEN_SIZE as i32,
                                            self.stream.raw(),
                                        )?;
                                        dispatch_dense_prequant(
                                            &self.aot,
                                            cublas,
                                            &self.stream,
                                            self.num_sms,
                                            self.decode_w8a8,
                                            humming_locks,
                                            total_tokens,
                                            conv_ch,
                                            QWEN4_HIDDEN_SIZE,
                                            d_block_in.as_ptr(),
                                            q_ptr as *const i8,
                                            s_ptr as *const f32,
                                            in_proj_qkv,
                                            d_qkv.as_mut_ptr(),
                                        )?;
                                        dispatch_dense_prequant(
                                            &self.aot,
                                            cublas,
                                            &self.stream,
                                            self.num_sms,
                                            self.decode_w8a8,
                                            humming_locks,
                                            total_tokens,
                                            v_span,
                                            QWEN4_HIDDEN_SIZE,
                                            d_block_in.as_ptr(),
                                            q_ptr as *const i8,
                                            s_ptr as *const f32,
                                            in_proj_z,
                                            d_z.as_mut_ptr(),
                                        )
                                    })();
                                    if let Some(m_ck) = act_mark {
                                        self.arena.restore(m_ck);
                                    }
                                    proj_res?;
                                }
                            } else {
                                dispatch_dense_prequant(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    self.num_sms,
                                    self.decode_w8a8,
                                    humming_locks,
                                    total_tokens,
                                    conv_ch,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    in_proj_qkv,
                                    d_qkv.as_mut_ptr(),
                                )?;
                                dispatch_dense_prequant(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    self.num_sms,
                                    self.decode_w8a8,
                                    humming_locks,
                                    total_tokens,
                                    v_span,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    in_proj_z,
                                    d_z.as_mut_ptr(),
                                )?;
                            }
                            (d_qkv.as_ptr(), d_z.as_ptr(), d_a_ptr, d_b_ptr)
                        }
                    };

                    let d_conv_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                    let d_q = self.arena.alloc(total_tokens * q_h * 128 * 2)?;
                    let d_k = self.arena.alloc(total_tokens * q_h * 128 * 2)?;
                    let d_v = self.arena.alloc(total_tokens * v_span * 2)?;
                    let d_g = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                    let d_beta = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                    let d_o_raw = self.arena.alloc(total_tokens * v_span * 2)?;
                    let d_o_gated = self.arena.alloc(total_tokens * v_span * 2)?;

                    let gdn_pool = &self.gdn_pools[gdn_idx];

                    // Pool3 mid-chunk GDN Conv checkpoint capture BEFORE causal conv overwrites `conv_state`.
                    if let Some(em) = eager {
                        if gdn_idx < self.pool3_bank.gdn_conv.len() {
                            let row_bytes = conv_ch * 2;
                            let st3_bytes = 3 * row_bytes;
                            let wide_bytes = self.gdn_conv_state_len * row_bytes;
                            let conv_ckpt_ptr = self.pool3_bank.gdn_conv[gdn_idx].raw_mut_ptr() as *mut u8;
                            for s in 0..num_seqs {
                                let rel = em.h_mid_ckpt_rel_offsets.get(s).copied().unwrap_or(-1);
                                let cslot = em.h_mid_ckpt_slots.get(s).copied().unwrap_or(-1);
                                if rel > 0 && cslot >= 0 && (cslot as usize) < self.pool3_bank.capacity_slots {
                                    let rel_u = rel as usize;
                                    let seq_base = em.h_cu_seqlens[s] as usize;
                                    let live_slot = em.h_state_indices[s] as usize;
                                    let prev = em.h_prev_accepted_slots[s] as usize;
                                    let dst_base = conv_ckpt_ptr.add((cslot as usize) * st3_bytes);
                                    if rel_u >= 3 {
                                        let src = (d_qkv_ptr as *const u8)
                                            .add((seq_base + rel_u - 3) * row_bytes)
                                            as *const c_void;
                                        self.runtime.memcpy_d2d_async(
                                            dst_base as *mut c_void,
                                            src,
                                            st3_bytes,
                                            &self.stream,
                                        )?;
                                    } else {
                                        let keep_old = 3 - rel_u;
                                        let old_src = (gdn_pool.conv_state.as_ptr() as *const u8)
                                            .add(live_slot * wide_bytes + (prev + rel_u) * row_bytes)
                                            as *const c_void;
                                        self.runtime.memcpy_d2d_async(
                                            dst_base as *mut c_void,
                                            old_src,
                                            keep_old * row_bytes,
                                            &self.stream,
                                        )?;
                                        let new_src = (d_qkv_ptr as *const u8)
                                            .add(seq_base * row_bytes)
                                            as *const c_void;
                                        self.runtime.memcpy_d2d_async(
                                            dst_base.add(keep_old * row_bytes) as *mut c_void,
                                            new_src,
                                            rel_u * row_bytes,
                                            &self.stream,
                                        )?;
                                    }
                                }
                            }
                        }
                    }

                    // Causal Conv1D (spec ring vs prefill staging vs standard).
                    if use_spec_state_kernels {
                        self.aot.gdn_causal_conv1d_spec_fp16(
                            d_qkv_ptr,
                            w.conv1d.as_ptr(),
                            std::ptr::null(),
                            gdn_pool.conv_state.raw_mut_ptr(),
                            view.d_state_indices,
                            view.d_prev_accepted_slots,
                            view.d_cu_seqlens,
                            d_conv_qkv.as_mut_ptr(),
                            num_seqs as i32,
                            0,
                            conv_ch as i32,
                            4,
                            self.gdn_conv_state_len as i32,
                            1,
                            self.stream.raw(),
                        )?;
                    } else if self.max_spec_slots > 1 {
                        let row_bytes = conv_ch * 2;
                        let st3_bytes = 3 * row_bytes;
                        let wide_bytes = self.gdn_conv_state_len * row_bytes;
                        let d_tmp_c = self.arena.alloc(num_seqs * st3_bytes)?;
                        let em = eager.expect("eager host meta required for long prefill conv");
                        for s in 0..num_seqs {
                            let slot = em.h_state_indices[s] as usize;
                            let prev = em.h_prev_accepted_slots[s] as usize;
                            let src = (gdn_pool.conv_state.as_ptr() as *const u8)
                                .add(slot * wide_bytes + prev * row_bytes)
                                as *const c_void;
                            let dst = (d_tmp_c.as_mut_ptr() as *mut u8).add(s * st3_bytes)
                                as *mut c_void;
                            self.runtime.memcpy_d2d_async(dst, src, st3_bytes, &self.stream)?;
                        }
                        self.aot.gdn_causal_conv1d_fp16(
                            d_qkv_ptr,
                            w.conv1d.as_ptr(),
                            std::ptr::null(),
                            d_tmp_c.as_mut_ptr(),
                            std::ptr::null(),
                            d_conv_qkv.as_mut_ptr(),
                            total_tokens as i32,
                            conv_ch as i32,
                            4,
                            1,
                            1,
                            view.d_cu_seqlens,
                            self.stream.raw(),
                        )?;
                        for s in 0..num_seqs {
                            let slot = em.h_state_indices[s] as usize;
                            let src = (d_tmp_c.as_ptr() as *const u8).add(s * st3_bytes)
                                as *const c_void;
                            let dst = (gdn_pool.conv_state.raw_mut_ptr() as *mut u8)
                                .add(slot * wide_bytes)
                                as *mut c_void;
                            self.runtime.memcpy_d2d_async(dst, src, st3_bytes, &self.stream)?;
                        }
                    } else {
                        self.aot.gdn_causal_conv1d_fp16(
                            d_qkv_ptr,
                            w.conv1d.as_ptr(),
                            std::ptr::null(),
                            gdn_pool.conv_state.raw_mut_ptr(),
                            view.d_state_indices,
                            d_conv_qkv.as_mut_ptr(),
                            total_tokens as i32,
                            conv_ch as i32,
                            4,
                            1,
                            conv_is_prefill,
                            conv_cu_ptr,
                            self.stream.raw(),
                        )?;
                    }

                    self.aot.gdn_split_l2norm_fp16(
                        d_conv_qkv.as_ptr(),
                        d_q.as_mut_ptr(),
                        d_k.as_mut_ptr(),
                        d_v.as_mut_ptr(),
                        total_tokens as i64,
                        q_h as i32,
                        v_h as i32,
                        128,
                        QWEN4_RMS_EPS,
                        self.stream.raw(),
                    )?;

                    self.aot.gdn_fused_sigmoid_gating(
                        d_a_ptr,
                        d_b_ptr,
                        w.a_log.as_ptr() as *const f32,
                        w.dt_bias.as_ptr() as *const f32,
                        d_g.as_mut_ptr() as *mut f32,
                        d_beta.as_mut_ptr() as *mut f32,
                        total_tokens as i64,
                        v_h as i32,
                        self.stream.raw(),
                    )?;

                    let scale = 1.0f32 / (128.0f32).sqrt();
                    let ssm_per_slot_elems = self.max_spec_slots * v_h * 128 * 128;
                    let has_mid_ckpt = eager.is_some_and(|em| {
                        em.h_mid_ckpt_rel_offsets
                            .iter()
                            .zip(em.h_mid_ckpt_slots.iter())
                            .any(|(&o, &s)| o > 0 && s >= 0)
                    });
                    let mid_ckpt_all_chunk64 = !has_mid_ckpt
                        || eager.is_some_and(|em| {
                            em.h_mid_ckpt_rel_offsets
                                .iter()
                                .zip(em.h_mid_ckpt_slots.iter())
                                .all(|(&o, &s)| o <= 0 || s < 0 || (o % 64) == 0)
                        });

                    if !view.in_cuda_graph
                        && !view.is_spec_verify
                        && view.max_seq_tokens >= 64
                        && total_tokens >= 64
                        && mid_ckpt_all_chunk64
                    {
                        // F04: 4-Kernel WY Fused GDN Prefill (`has_gdn_wy_prefill()`) or legacy
                        // Wave-1 `gdn_chunk.cu` prefill + Pool3 export!
                        let em = eager.expect("eager host meta required for chunked GDN");
                        let nt_total: usize = (0..num_seqs)
                            .map(|s| {
                                let sl = (em.h_cu_seqlens[s + 1] - em.h_cu_seqlens[s]).max(0)
                                    as usize;
                                sl.div_ceil(64)
                            })
                            .sum();
                        let gdn_cmark = self.arena.checkpoint();
                        let one_ssm_bytes = v_h * 128 * 128 * 4;
                        let slot_ssm_bytes = self.max_spec_slots * one_ssm_bytes;

                        if self.aot.has_gdn_wy_prefill() {
                            let d_g_cumsum = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                            let d_a_bar = self.arena.alloc(total_tokens * v_h * 64 * 2)?;
                            let d_p_mat = self.arena.alloc(total_tokens * v_h * 64 * 2)?;

                            self.aot.gdn_wy_prep_ap_fp16(
                                d_q.as_ptr(),
                                d_k.as_ptr(),
                                d_beta.as_ptr() as *const f32,
                                d_g.as_ptr() as *const f32,
                                d_g_cumsum.as_mut_ptr() as *mut f32,
                                d_a_bar.as_mut_ptr(),
                                d_p_mat.as_mut_ptr(),
                                view.d_cu_seqlens,
                                std::ptr::null(),
                                total_tokens as i32,
                                num_seqs as i32,
                                nt_total as i32,
                                v_h as i32,
                                q_h as i32,
                                self.stream.raw(),
                            )?;

                            let all_prev_zero = em.h_prev_accepted_slots[..num_seqs]
                                .iter()
                                .all(|&p| p == 0);
                            let (h0_ptr, ht_ptr, st_idx_ptr, st_stride_elems, need_scatter) =
                                if all_prev_zero {
                                    (
                                        gdn_pool.ssm_state.as_ptr() as *const f32,
                                        gdn_pool.ssm_state.raw_mut_ptr() as *mut f32,
                                        view.d_state_indices,
                                        (slot_ssm_bytes / 4) as i64,
                                        false,
                                    )
                                } else if num_seqs == 1 {
                                    let slot0 = em.h_state_indices[0] as usize;
                                    let prev0 = em.h_prev_accepted_slots[0] as usize;
                                    (
                                        (gdn_pool.ssm_state.as_ptr() as *const u8)
                                            .add(slot0 * slot_ssm_bytes + prev0 * one_ssm_bytes)
                                            as *const f32,
                                        (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                            .add(slot0 * slot_ssm_bytes)
                                            as *mut f32,
                                        std::ptr::null(),
                                        (one_ssm_bytes / 4) as i64,
                                        false,
                                    )
                                } else {
                                    let d_h_pack = self.arena.alloc(num_seqs * one_ssm_bytes)?;
                                    for s in 0..num_seqs {
                                        let slot = em.h_state_indices[s] as usize;
                                        let prev = em.h_prev_accepted_slots[s] as usize;
                                        self.runtime.memcpy_d2d_async(
                                            (d_h_pack.as_mut_ptr() as *mut u8)
                                                .add(s * one_ssm_bytes)
                                                as *mut c_void,
                                            (gdn_pool.ssm_state.as_ptr() as *const u8)
                                                .add(slot * slot_ssm_bytes + prev * one_ssm_bytes)
                                                as *const c_void,
                                            one_ssm_bytes,
                                            &self.stream,
                                        )?;
                                    }
                                    (
                                        d_h_pack.as_ptr() as *const f32,
                                        d_h_pack.as_mut_ptr() as *mut f32,
                                        std::ptr::null(),
                                        (one_ssm_bytes / 4) as i64,
                                        true,
                                    )
                                };

                            let (chunk_ckpt_ptr, chunk_ckpt_offs_ptr) = if has_mid_ckpt {
                                let d_ck_tmp = self.arena.alloc(num_seqs * one_ssm_bytes)?;
                                let d_ck_offs = self.arena.alloc_typed::<i32>(num_seqs)?;
                                self.runtime.memcpy_h2d_async(
                                    d_ck_offs.as_mut_ptr(),
                                    bytemuck::cast_slice(&em.h_mid_ckpt_rel_offsets[..num_seqs]),
                                    &self.stream,
                                )?;
                                (
                                    d_ck_tmp.as_mut_ptr() as *mut f32,
                                    d_ck_offs.as_ptr() as *const i32,
                                )
                            } else {
                                (std::ptr::null_mut(), std::ptr::null())
                            };

                            self.aot.gdn_wy_recurrent_o_fp16(
                                d_q.as_ptr(),
                                d_k.as_ptr(),
                                d_v.as_ptr(),
                                d_a_bar.as_ptr(),
                                d_p_mat.as_ptr(),
                                d_g_cumsum.as_ptr() as *const f32,
                                h0_ptr,
                                d_o_raw.as_mut_ptr(),
                                ht_ptr,
                                view.d_cu_seqlens,
                                st_idx_ptr,
                                chunk_ckpt_ptr,
                                chunk_ckpt_offs_ptr,
                                st_stride_elems,
                                scale,
                                total_tokens as i32,
                                num_seqs as i32,
                                v_h as i32,
                                q_h as i32,
                                128,
                                0,
                                self.stream.raw(),
                            )?;

                            if has_mid_ckpt && gdn_idx < self.pool3_bank.gdn_ssm.len() {
                                for s in 0..num_seqs {
                                    let rel = em.h_mid_ckpt_rel_offsets[s];
                                    let cslot = em.h_mid_ckpt_slots[s];
                                    if rel > 0
                                        && cslot >= 0
                                        && (cslot as usize) < self.pool3_bank.capacity_slots
                                    {
                                        self.runtime.memcpy_d2d_async(
                                            (self.pool3_bank.gdn_ssm[gdn_idx].raw_mut_ptr()
                                                as *mut u8)
                                                .add((cslot as usize) * one_ssm_bytes)
                                                as *mut c_void,
                                            (chunk_ckpt_ptr as *const u8).add(s * one_ssm_bytes)
                                                as *const c_void,
                                            one_ssm_bytes,
                                            &self.stream,
                                        )?;
                                    }
                                }
                            }

                            if need_scatter {
                                for s in 0..num_seqs {
                                    let slot = em.h_state_indices[s] as usize;
                                    self.runtime.memcpy_d2d_async(
                                        (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                            .add(slot * slot_ssm_bytes)
                                            as *mut c_void,
                                        (ht_ptr as *const u8).add(s * one_ssm_bytes)
                                            as *const c_void,
                                        one_ssm_bytes,
                                        &self.stream,
                                    )?;
                                }
                            }
                        } else {
                            let d_g_cumsum = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                            let d_chunk_indices =
                                self.arena.alloc_typed::<i32>(2 * nt_total.max(1))?;
                            let d_chunk_offsets = self.arena.alloc_typed::<i32>(num_seqs + 1)?;
                            let d_w = self.arena.alloc(total_tokens * v_span * 2)?;
                            let d_u = self.arena.alloc(total_tokens * v_span * 2)?;
                            let d_v_new = self.arena.alloc(total_tokens * v_span * 2)?;
                            let d_h_chunks =
                                self.arena.alloc(nt_total.max(1) * v_h * 128 * 128 * 2)?;

                            self.aot.gdn_chunk_local_cumsum_fp32(
                                d_g.as_ptr() as *const f32,
                                d_g_cumsum.as_mut_ptr() as *mut f32,
                                view.d_cu_seqlens,
                                d_chunk_indices.as_mut_ptr() as *mut i32,
                                d_chunk_offsets.as_mut_ptr() as *mut i32,
                                total_tokens as i32,
                                num_seqs as i32,
                                v_h as i32,
                                nt_total as i32,
                                self.stream.raw(),
                            )?;

                            self.aot.gdn_wu_fp16(
                                d_k.as_ptr(),
                                d_v.as_ptr(),
                                d_beta.as_ptr(),
                                d_g_cumsum.as_ptr(),
                                d_w.as_mut_ptr(),
                                d_u.as_mut_ptr(),
                                view.d_cu_seqlens as *const c_void,
                                d_chunk_indices.as_ptr(),
                                nt_total as i32,
                                total_tokens as i32,
                                v_h as i32,
                                q_h as i32,
                                self.stream.raw(),
                            )?;

                            let (h0_ptr, ht_ptr, need_scatter) = if num_seqs == 1 {
                                let slot0 = em.h_state_indices[0] as usize;
                                let prev0 = em.h_prev_accepted_slots[0] as usize;
                                let src = (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                    .add(slot0 * slot_ssm_bytes + prev0 * one_ssm_bytes)
                                    as *mut c_void;
                                let dst = (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                    .add(slot0 * slot_ssm_bytes)
                                    as *mut c_void;
                                (src as *const c_void, dst, false)
                            } else {
                                let d_h_pack = self.arena.alloc(num_seqs * one_ssm_bytes)?;
                                for s in 0..num_seqs {
                                    let slot = em.h_state_indices[s] as usize;
                                    let prev = em.h_prev_accepted_slots[s] as usize;
                                    let src = (gdn_pool.ssm_state.as_ptr() as *const u8)
                                        .add(slot * slot_ssm_bytes + prev * one_ssm_bytes)
                                        as *const c_void;
                                    let dst = (d_h_pack.as_mut_ptr() as *mut u8)
                                        .add(s * one_ssm_bytes)
                                        as *mut c_void;
                                    self.runtime.memcpy_d2d_async(
                                        dst,
                                        src,
                                        one_ssm_bytes,
                                        &self.stream,
                                    )?;
                                }
                                (d_h_pack.as_ptr(), d_h_pack.as_mut_ptr(), true)
                            };

                            let (chunk_ckpt_ptr, chunk_ckpt_offs_ptr) = if has_mid_ckpt {
                                let d_ck_tmp = self.arena.alloc(num_seqs * one_ssm_bytes)?;
                                let d_ck_offs = self.arena.alloc_typed::<i32>(num_seqs)?;
                                self.runtime.memcpy_h2d_async(
                                    d_ck_offs.as_mut_ptr(),
                                    bytemuck::cast_slice(&em.h_mid_ckpt_rel_offsets[..num_seqs]),
                                    &self.stream,
                                )?;
                                (d_ck_tmp.as_mut_ptr(), d_ck_offs.as_ptr() as *const c_void)
                            } else {
                                (std::ptr::null_mut(), std::ptr::null())
                            };

                            self.aot.gdn_h_fp16(
                                d_k.as_ptr(),
                                d_w.as_ptr(),
                                d_u.as_ptr(),
                                d_g_cumsum.as_ptr(),
                                h0_ptr,
                                d_h_chunks.as_mut_ptr(),
                                d_v_new.as_mut_ptr(),
                                ht_ptr,
                                view.d_cu_seqlens as *const c_void,
                                d_chunk_offsets.as_ptr(),
                                chunk_ckpt_ptr,
                                chunk_ckpt_offs_ptr,
                                0,
                                num_seqs as i32,
                                total_tokens as i32,
                                v_h as i32,
                                q_h as i32,
                                128,
                                self.stream.raw(),
                            )?;

                            if has_mid_ckpt && gdn_idx < self.pool3_bank.gdn_ssm.len() {
                                for s in 0..num_seqs {
                                    let rel = em.h_mid_ckpt_rel_offsets[s];
                                    let cslot = em.h_mid_ckpt_slots[s];
                                    if rel > 0
                                        && cslot >= 0
                                        && (cslot as usize) < self.pool3_bank.capacity_slots
                                    {
                                        let src = (chunk_ckpt_ptr as *const u8)
                                            .add(s * one_ssm_bytes)
                                            as *const c_void;
                                        let dst = (self.pool3_bank.gdn_ssm[gdn_idx].raw_mut_ptr()
                                            as *mut u8)
                                            .add((cslot as usize) * one_ssm_bytes)
                                            as *mut c_void;
                                        self.runtime.memcpy_d2d_async(
                                            dst,
                                            src,
                                            one_ssm_bytes,
                                            &self.stream,
                                        )?;
                                    }
                                }
                            }

                            if need_scatter {
                                for s in 0..num_seqs {
                                    let slot = em.h_state_indices[s] as usize;
                                    let src = (ht_ptr as *const u8).add(s * one_ssm_bytes)
                                        as *const c_void;
                                    let dst = (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                        .add(slot * slot_ssm_bytes)
                                        as *mut c_void;
                                    self.runtime.memcpy_d2d_async(
                                        dst,
                                        src,
                                        one_ssm_bytes,
                                        &self.stream,
                                    )?;
                                }
                            }

                            self.aot.gdn_o_fp16(
                                d_q.as_ptr(),
                                d_k.as_ptr(),
                                d_v_new.as_ptr(),
                                d_h_chunks.as_ptr(),
                                d_g_cumsum.as_ptr(),
                                d_o_raw.as_mut_ptr(),
                                view.d_cu_seqlens as *const c_void,
                                d_chunk_indices.as_ptr(),
                                scale,
                                nt_total as i32,
                                total_tokens as i32,
                                v_h as i32,
                                q_h as i32,
                                128,
                                self.stream.raw(),
                            )?;
                        }
                        self.arena.restore(gdn_cmark);
                    } else if use_spec_state_kernels {
                        // Wave 3: Zero-copy multi-slot speculative verify GDN (handles seq_len=1 and K+1!).
                        self.aot.gdn_spec_verify_fp16(
                            d_q.as_ptr(),
                            d_k.as_ptr(),
                            d_v.as_ptr(),
                            d_g.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            gdn_pool.ssm_state.raw_mut_ptr() as *mut f32,
                            d_o_raw.as_mut_ptr(),
                            view.d_state_indices,
                            view.d_prev_accepted_slots,
                            view.d_cu_seqlens,
                            num_seqs as i32,
                            0,
                            self.max_spec_slots as i32,
                            q_h as i32,
                            v_h as i32,
                            scale,
                            self.stream.raw(),
                        )?;
                    } else {
                        // Wave 2: Single static `gdn_forward_indexed_fp16` launch (ZERO host slot loops!).
                        let (q_arg, k_arg, packed_flag, max_seq_arg) = if view.is_all_single_token {
                            // Fast 8-warp float4 decode1 path — skips `gdn_pack_qk_fp16` completely!
                            (d_q.as_ptr(), d_k.as_ptr(), 0i32, 1i32)
                        } else {
                            let d_q_pack = self.arena.alloc(total_tokens * q_h * 128 * 2)?;
                            let d_k_pack = self.arena.alloc(total_tokens * q_h * 128 * 2)?;
                            let pack_args = Sm75GdnPackQkArgs {
                                q_in: d_q.as_ptr(),
                                k_in: d_k.as_ptr(),
                                q_packed: d_q_pack.as_mut_ptr(),
                                k_packed: d_k_pack.as_mut_ptr(),
                                total_rows: total_tokens as i64,
                                q_heads: q_h as i32,
                            };
                            self.aot.gdn_pack_qk_fp16(&pack_args, self.stream.raw())?;
                            (d_q_pack.as_ptr(), d_k_pack.as_ptr(), 1i32, 0i32)
                        };

                        let gdn_fmark = self.arena.checkpoint();
                        let one_ssm_elems = v_h * 128 * 128;
                        let one_ssm_bytes = one_ssm_elems * 4;
                        let slot_ssm_bytes = self.max_spec_slots * one_ssm_bytes;
                        let stage_spec_ssm = self.max_spec_slots > 1
                            && eager.is_some_and(|em| {
                                num_seqs > 1 || em.h_prev_accepted_slots[0] != 0
                            });
                        let (init_st_ptr, fin_st_ptr, st_idx_ptr, st_stride_b) =
                            if stage_spec_ssm {
                                let em = eager.expect("eager host meta required for spec SSM stage");
                                let d_h_pack = self.arena.alloc(num_seqs * one_ssm_bytes)?;
                                for s in 0..num_seqs {
                                    let slot = em.h_state_indices[s] as usize;
                                    let prev = em.h_prev_accepted_slots[s] as usize;
                                    let src = (gdn_pool.ssm_state.as_ptr() as *const u8)
                                        .add(slot * slot_ssm_bytes + prev * one_ssm_bytes)
                                        as *const c_void;
                                    let dst = (d_h_pack.as_mut_ptr() as *mut u8)
                                        .add(s * one_ssm_bytes)
                                        as *mut c_void;
                                    self.runtime.memcpy_d2d_async(
                                        dst,
                                        src,
                                        one_ssm_bytes,
                                        &self.stream,
                                    )?;
                                }
                                (
                                    d_h_pack.as_ptr() as *const f32,
                                    d_h_pack.as_mut_ptr() as *mut f32,
                                    std::ptr::null(),
                                    one_ssm_elems as i64,
                                )
                            } else {
                                (
                                    gdn_pool.ssm_state.as_ptr() as *const f32,
                                    gdn_pool.ssm_state.raw_mut_ptr() as *mut f32,
                                    view.d_state_indices,
                                    ssm_per_slot_elems as i64,
                                )
                            };

                        let (fwd_ckpt_offs_ptr, fwd_ckpt_rows_ptr, fwd_ckpt_state_ptr, fwd_ckpt_cap, fwd_ckpt_sb, fwd_ckpt_sh) =
                            if has_mid_ckpt && gdn_idx < self.pool3_bank.gdn_ssm.len() {
                                let em = eager.expect("eager host meta required for GDN ckpt export");
                                let d_ck_offs = self.arena.alloc_typed::<i32>(num_seqs)?;
                                let d_ck_rows = self.arena.alloc_typed::<i32>(num_seqs)?;
                                self.runtime.memcpy_h2d_async(
                                    d_ck_offs.as_mut_ptr(),
                                    bytemuck::cast_slice(&em.h_mid_ckpt_rel_offsets[..num_seqs]),
                                    &self.stream,
                                )?;
                                self.runtime.memcpy_h2d_async(
                                    d_ck_rows.as_mut_ptr(),
                                    bytemuck::cast_slice(&em.h_mid_ckpt_slots[..num_seqs]),
                                    &self.stream,
                                )?;
                                (
                                    d_ck_offs.as_ptr() as *const i32,
                                    d_ck_rows.as_ptr() as *const i32,
                                    self.pool3_bank.gdn_ssm[gdn_idx].raw_mut_ptr() as *mut f32,
                                    self.pool3_bank.capacity_slots as i32,
                                    (v_h * 128 * 128) as i64,
                                    (128 * 128) as i64,
                                )
                            } else {
                                (
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    std::ptr::null_mut(),
                                    0i32,
                                    0i64,
                                    0i64,
                                )
                            };

                        let fargs = Sm75GdnForwardArgs {
                            q: q_arg,
                            k: k_arg,
                            v: d_v.as_ptr(),
                            gate: d_g.as_ptr() as *const f32,
                            beta: d_beta.as_ptr() as *const f32,
                            initial_state: init_st_ptr,
                            output: d_o_raw.as_mut_ptr(),
                            final_state: fin_st_ptr,
                            cu_seqlens: view.d_cu_seqlens,
                            ckpt_offsets: fwd_ckpt_offs_ptr,
                            ckpt_rows: fwd_ckpt_rows_ptr,
                            ckpt_state: fwd_ckpt_state_ptr,
                            ckpt_capacity: fwd_ckpt_cap,
                            input_batch: 1,
                            batch: num_seqs as i32,
                            tokens: total_tokens as i32,
                            q_heads: q_h as i32,
                            v_heads: v_h as i32,
                            warps_per_block: 2,
                            packed_qk: packed_flag,
                            scale,
                            q_stride_b: (total_tokens * q_h * 128) as i64,
                            q_stride_t: (q_h * 128) as i64,
                            q_stride_h: 128,
                            q_stride_d: 1,
                            k_stride_b: (total_tokens * q_h * 128) as i64,
                            k_stride_t: (q_h * 128) as i64,
                            k_stride_h: 128,
                            k_stride_d: 1,
                            v_stride_b: (total_tokens * v_span) as i64,
                            v_stride_t: v_span as i64,
                            v_stride_h: 128,
                            v_stride_d: 1,
                            gate_stride_b: (total_tokens * v_h) as i64,
                            gate_stride_t: v_h as i64,
                            gate_stride_h: 1,
                            beta_stride_b: (total_tokens * v_h) as i64,
                            beta_stride_t: v_h as i64,
                            beta_stride_h: 1,
                            state_stride_b: st_stride_b,
                            state_stride_h: 128 * 128,
                            state_stride_row: 128,
                            state_stride_col: 1,
                            ckpt_stride_b: fwd_ckpt_sb,
                            ckpt_stride_h: fwd_ckpt_sh,
                            ckpt_stride_row: 128,
                            ckpt_stride_col: 1,
                        };
                        self.aot.gdn_forward_indexed_fp16(
                            &fargs,
                            st_idx_ptr,
                            max_seq_arg,
                            self.stream.raw(),
                        )?;
                        if stage_spec_ssm {
                            let em = eager.expect("eager host meta required for spec SSM scatter");
                            for s in 0..num_seqs {
                                let slot = em.h_state_indices[s] as usize;
                                let src = (fin_st_ptr as *const u8).add(s * one_ssm_bytes)
                                    as *const c_void;
                                let dst = (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                    .add(slot * slot_ssm_bytes)
                                    as *mut c_void;
                                self.runtime.memcpy_d2d_async(
                                    dst,
                                    src,
                                    one_ssm_bytes,
                                    &self.stream,
                                )?;
                            }
                        }
                        self.arena.restore(gdn_fmark);
                    }

                    // Qwen4-35B-A3B uses `output_gate_type = "sigmoid"`.
                    self.aot.gdn_rmsnorm_sigmoid_gate_fp16(
                        d_o_raw.as_ptr(),
                        d_z_ptr,
                        w.norm_w.as_ptr(),
                        d_o_gated.as_mut_ptr(),
                        total_tokens as i64,
                        v_h as i32,
                        128,
                        QWEN4_RMS_EPS,
                        self.stream.raw(),
                    )?;

                    dispatch_dense_linear(
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        humming_locks,
                        total_tokens,
                        QWEN4_HIDDEN_SIZE,
                        v_span,
                        d_o_gated.as_ptr(),
                        &w.out_proj,
                        d_local_attn_out.as_mut_ptr(),
                    )?;
                    prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_gdn, PROF_GDN)?;
                }
                AttentionBlockWeights::Qsa { qsa_idx, ref w } => {
                    let t_qsa_proj =
                        prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    let q_h = self.qsa_q_heads;
                    let kv_h = self.qsa_kv_heads;
                    let qsa_pool = &self.qsa_pools[qsa_idx];

                    let q_out_cols = q_h * 512;
                    let kv_out_cols = kv_h * 256;
                    let (idx_q_cols, idx_k_cols) = w
                        .indexer
                        .as_ref()
                        .map(|i| (i.idx_heads * i.idx_dim, i.idx_dim))
                        .unwrap_or((0, 0));

                    let (d_q_gate_ptr, d_k_ptr, d_v_ptr, d_q_idx_ptr, d_k_idx_ptr) = match &w.qkv {
                        QsaQkvWeights::FusedFp16 { qkv_proj } => {
                            if total_tokens == 1 {
                                let fused_cols =
                                    q_out_cols + 2 * kv_out_cols + idx_q_cols + idx_k_cols;
                                let d_qkv = self.arena.alloc(fused_cols * 2)?;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    1,
                                    fused_cols,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    qkv_proj.as_ptr(),
                                    d_qkv.as_mut_ptr(),
                                )?;
                                let base = d_qkv.as_mut_ptr() as *mut u8;
                                let idx_off = (q_out_cols + 2 * kv_out_cols) * 2;
                                let qi_ptr = if idx_q_cols > 0 {
                                    base.add(idx_off) as *mut c_void
                                } else {
                                    std::ptr::null_mut()
                                };
                                let ki_ptr = if idx_k_cols > 0 {
                                    base.add(idx_off + idx_q_cols * 2) as *mut c_void
                                } else {
                                    std::ptr::null_mut()
                                };
                                (
                                    base as *const c_void,
                                    base.add(q_out_cols * 2) as *mut c_void,
                                    base.add((q_out_cols + kv_out_cols) * 2) as *mut c_void,
                                    qi_ptr,
                                    ki_ptr,
                                )
                            } else {
                                let d_q_gate = self.arena.alloc(total_tokens * q_out_cols * 2)?;
                                let d_k = self.arena.alloc(total_tokens * kv_out_cols * 2)?;
                                let d_v = self.arena.alloc(total_tokens * kv_out_cols * 2)?;
                                let w_base = qkv_proj.as_ptr() as *const u8;
                                let w_q = w_base as *const c_void;
                                let w_k = w_base.add(q_out_cols * QWEN4_HIDDEN_SIZE * 2)
                                    as *const c_void;
                                let w_v = w_base
                                    .add((q_out_cols + kv_out_cols) * QWEN4_HIDDEN_SIZE * 2)
                                    as *const c_void;

                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    total_tokens,
                                    q_out_cols,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    w_q,
                                    d_q_gate.as_mut_ptr(),
                                )?;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    total_tokens,
                                    kv_out_cols,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    w_k,
                                    d_k.as_mut_ptr(),
                                )?;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    total_tokens,
                                    kv_out_cols,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    w_v,
                                    d_v.as_mut_ptr(),
                                )?;
                                let (qi_ptr, ki_ptr) = if idx_q_cols > 0 {
                                    let d_qi = self.arena.alloc(total_tokens * idx_q_cols * 2)?;
                                    let d_ki = self.arena.alloc(total_tokens * idx_k_cols * 2)?;
                                    let idx_w_off =
                                        (q_out_cols + 2 * kv_out_cols) * QWEN4_HIDDEN_SIZE * 2;
                                    linear_f16_nt(
                                        cublas,
                                        &self.aot,
                                        &self.stream,
                                        total_tokens,
                                        idx_q_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        w_base.add(idx_w_off) as *const c_void,
                                        d_qi.as_mut_ptr(),
                                    )?;
                                    linear_f16_nt(
                                        cublas,
                                        &self.aot,
                                        &self.stream,
                                        total_tokens,
                                        idx_k_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        w_base.add(idx_w_off + idx_q_cols * QWEN4_HIDDEN_SIZE * 2)
                                            as *const c_void,
                                        d_ki.as_mut_ptr(),
                                    )?;
                                    (d_qi.as_mut_ptr(), d_ki.as_mut_ptr())
                                } else {
                                    (std::ptr::null_mut(), std::ptr::null_mut())
                                };
                                (
                                    d_q_gate.as_ptr(),
                                    d_k.as_mut_ptr(),
                                    d_v.as_mut_ptr(),
                                    qi_ptr,
                                    ki_ptr,
                                )
                            }
                        }
                        QsaQkvWeights::FusedInt8 {
                            qkv_proj,
                            index_qk_proj_fp16,
                        } => {
                            let (qi_ptr, ki_ptr) = if let (true, Some(idx_w)) =
                                (idx_q_cols > 0, index_qk_proj_fp16.as_ref())
                            {
                                if total_tokens == 1 {
                                    let d_iqk =
                                        self.arena.alloc((idx_q_cols + idx_k_cols) * 2)?;
                                    linear_f16_nt(
                                        cublas,
                                        &self.aot,
                                        &self.stream,
                                        1,
                                        idx_q_cols + idx_k_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        idx_w.as_ptr(),
                                        d_iqk.as_mut_ptr(),
                                    )?;
                                    let base = d_iqk.as_mut_ptr() as *mut u8;
                                    (base as *mut c_void, base.add(idx_q_cols * 2) as *mut c_void)
                                } else {
                                    let d_qi = self.arena.alloc(total_tokens * idx_q_cols * 2)?;
                                    let d_ki = self.arena.alloc(total_tokens * idx_k_cols * 2)?;
                                    let w_idx = idx_w.as_ptr() as *const u8;
                                    linear_f16_nt(
                                        cublas,
                                        &self.aot,
                                        &self.stream,
                                        total_tokens,
                                        idx_q_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        w_idx as *const c_void,
                                        d_qi.as_mut_ptr(),
                                    )?;
                                    linear_f16_nt(
                                        cublas,
                                        &self.aot,
                                        &self.stream,
                                        total_tokens,
                                        idx_k_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        w_idx.add(idx_q_cols * QWEN4_HIDDEN_SIZE * 2)
                                            as *const c_void,
                                        d_ki.as_mut_ptr(),
                                    )?;
                                    (d_qi.as_mut_ptr(), d_ki.as_mut_ptr())
                                }
                            } else {
                                (std::ptr::null_mut(), std::ptr::null_mut())
                            };
                            let fused_qkv_cols = q_out_cols + 2 * kv_out_cols;
                            if total_tokens == 1 {
                                let d_qkv = self.arena.alloc(fused_qkv_cols * 2)?;
                                dispatch_dense_linear(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    &self.int8_act_scratch,
                                    self.num_sms,
                                    self.decode_w8a8,
                                    humming_locks,
                                    1,
                                    fused_qkv_cols,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    qkv_proj,
                                    d_qkv.as_mut_ptr(),
                                )?;
                                let base = d_qkv.as_mut_ptr() as *mut u8;
                                (
                                    base as *const c_void,
                                    base.add(q_out_cols * 2) as *mut c_void,
                                    base.add((q_out_cols + kv_out_cols) * 2) as *mut c_void,
                                    qi_ptr,
                                    ki_ptr,
                                )
                            } else {
                                let d_q_gate = self.arena.alloc(total_tokens * q_out_cols * 2)?;
                                let d_k = self.arena.alloc(total_tokens * kv_out_cols * 2)?;
                                let d_v = self.arena.alloc(total_tokens * kv_out_cols * 2)?;
                                let qkv_mark = self.arena.checkpoint();
                                let d_qkv = self.arena.alloc(total_tokens * fused_qkv_cols * 2)?;
                                let fused_res = (|| -> Result<()> {
                                    dispatch_dense_linear(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        &self.int8_act_scratch,
                                        self.num_sms,
                                        self.decode_w8a8,
                                        humming_locks,
                                        total_tokens,
                                        fused_qkv_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        qkv_proj,
                                        d_qkv.as_mut_ptr(),
                                    )?;
                                    self.qsa_qkv_split_tbl.split_fp16(
                                        &self.aot,
                                        &self.runtime,
                                        &self.stream,
                                        d_qkv.as_ptr(),
                                        d_q_gate.as_mut_ptr(),
                                        d_k.as_mut_ptr(),
                                        d_v.as_mut_ptr(),
                                        total_tokens,
                                    )
                                })();
                                self.arena.restore(qkv_mark);
                                fused_res?;
                                (
                                    d_q_gate.as_ptr(),
                                    d_k.as_mut_ptr(),
                                    d_v.as_mut_ptr(),
                                    qi_ptr,
                                    ki_ptr,
                                )
                            }
                        }
                        QsaQkvWeights::Split {
                            q_proj,
                            k_proj,
                            v_proj,
                            index_qk_proj_fp16,
                        } => {
                            let d_q_gate = self.arena.alloc(total_tokens * q_out_cols * 2)?;
                            let d_k = self.arena.alloc(total_tokens * kv_out_cols * 2)?;
                            let d_v = self.arena.alloc(total_tokens * kv_out_cols * 2)?;
                            let (qi_ptr, ki_ptr) = if let (true, Some(idx_w)) =
                                (idx_q_cols > 0, index_qk_proj_fp16.as_ref())
                            {
                                if total_tokens == 1 {
                                    let d_iqk =
                                        self.arena.alloc((idx_q_cols + idx_k_cols) * 2)?;
                                    linear_f16_nt(
                                        cublas,
                                        &self.aot,
                                        &self.stream,
                                        1,
                                        idx_q_cols + idx_k_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        idx_w.as_ptr(),
                                        d_iqk.as_mut_ptr(),
                                    )?;
                                    let base = d_iqk.as_mut_ptr() as *mut u8;
                                    (base as *mut c_void, base.add(idx_q_cols * 2) as *mut c_void)
                                } else {
                                    let d_qi = self.arena.alloc(total_tokens * idx_q_cols * 2)?;
                                    let d_ki = self.arena.alloc(total_tokens * idx_k_cols * 2)?;
                                    let w_idx = idx_w.as_ptr() as *const u8;
                                    linear_f16_nt(
                                        cublas,
                                        &self.aot,
                                        &self.stream,
                                        total_tokens,
                                        idx_q_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        w_idx as *const c_void,
                                        d_qi.as_mut_ptr(),
                                    )?;
                                    linear_f16_nt(
                                        cublas,
                                        &self.aot,
                                        &self.stream,
                                        total_tokens,
                                        idx_k_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        w_idx.add(idx_q_cols * QWEN4_HIDDEN_SIZE * 2)
                                            as *const c_void,
                                        d_ki.as_mut_ptr(),
                                    )?;
                                    (d_qi.as_mut_ptr(), d_ki.as_mut_ptr())
                                }
                            } else {
                                (std::ptr::null_mut(), std::ptr::null_mut())
                            };
                            // Quantize `d_block_in` ONCE per M-chunk when `M > 8 || decode_w8a8` or
                            // `M in 2..=8` with W2 `§11r` Transposed TC IMMA INT8 Group128!
                            let qsa_use_prequant = total_tokens > 8
                                || self.decode_w8a8
                                || ((2..=8).contains(&total_tokens)
                                    && self.aot.has_transposed_tc_gemm());
                            if qsa_use_prequant
                                && (q_proj.is_w8a8() || k_proj.is_w8a8() || v_proj.is_w8a8())
                            {
                                let chunk_m = int8_scratch_chunk_rows(
                                    self.int8_act_scratch.cap_elems,
                                    QWEN4_HIDDEN_SIZE,
                                );
                                if chunk_m > 0 {
                                    let q_ptr = self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8;
                                    let s_ptr = self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32;
                                    let mut m_off = 0usize;
                                    while m_off < total_tokens {
                                        let cm = (total_tokens - m_off).min(chunk_m);
                                        let a_chunk = (d_block_in.as_ptr() as *const u8)
                                            .add(m_off * QWEN4_HIDDEN_SIZE * 2)
                                            as *const c_void;
                                        let q_chunk = (d_q_gate.as_mut_ptr() as *mut u8)
                                            .add(m_off * q_out_cols * 2)
                                            as *mut c_void;
                                        let k_chunk = (d_k.as_mut_ptr() as *mut u8)
                                            .add(m_off * kv_out_cols * 2)
                                            as *mut c_void;
                                        let v_chunk = (d_v.as_mut_ptr() as *mut u8)
                                            .add(m_off * kv_out_cols * 2)
                                            as *mut c_void;
                                        if cm > 8
                                            || self.decode_w8a8
                                            || ((2..=8).contains(&cm)
                                                && self.aot.has_transposed_tc_gemm())
                                        {
                                            self.aot.quantize_dynamic_group128_fp16_to_int8(
                                                a_chunk,
                                                q_ptr,
                                                s_ptr,
                                                cm as i32,
                                                QWEN4_HIDDEN_SIZE as i32,
                                                self.stream.raw(),
                                            )?;
                                        }
                                        dispatch_dense_prequant(
                                            &self.aot,
                                            cublas,
                                            &self.stream,
                                            self.num_sms,
                                            self.decode_w8a8,
                                            humming_locks,
                                            cm,
                                            q_out_cols,
                                            QWEN4_HIDDEN_SIZE,
                                            a_chunk,
                                            q_ptr as *const i8,
                                            s_ptr as *const f32,
                                            q_proj,
                                            q_chunk,
                                        )?;
                                        dispatch_dense_prequant(
                                            &self.aot,
                                            cublas,
                                            &self.stream,
                                            self.num_sms,
                                            self.decode_w8a8,
                                            humming_locks,
                                            cm,
                                            kv_out_cols,
                                            QWEN4_HIDDEN_SIZE,
                                            a_chunk,
                                            q_ptr as *const i8,
                                            s_ptr as *const f32,
                                            k_proj,
                                            k_chunk,
                                        )?;
                                        dispatch_dense_prequant(
                                            &self.aot,
                                            cublas,
                                            &self.stream,
                                            self.num_sms,
                                            self.decode_w8a8,
                                            humming_locks,
                                            cm,
                                            kv_out_cols,
                                            QWEN4_HIDDEN_SIZE,
                                            a_chunk,
                                            q_ptr as *const i8,
                                            s_ptr as *const f32,
                                            v_proj,
                                            v_chunk,
                                        )?;
                                        m_off += cm;
                                    }
                                } else {
                                    let (q_ptr, s_ptr, act_mark) = acquire_int8_act_ptrs(
                                        &self.int8_act_scratch,
                                        &mut self.arena,
                                        total_tokens,
                                        QWEN4_HIDDEN_SIZE,
                                    )?;
                                    let proj_res = (|| -> Result<()> {
                                        self.aot.quantize_dynamic_group128_fp16_to_int8(
                                            d_block_in.as_ptr(),
                                            q_ptr,
                                            s_ptr,
                                            total_tokens as i32,
                                            QWEN4_HIDDEN_SIZE as i32,
                                            self.stream.raw(),
                                        )?;
                                        dispatch_dense_prequant(
                                            &self.aot,
                                            cublas,
                                            &self.stream,
                                            self.num_sms,
                                            self.decode_w8a8,
                                            humming_locks,
                                            total_tokens,
                                            q_out_cols,
                                            QWEN4_HIDDEN_SIZE,
                                            d_block_in.as_ptr(),
                                            q_ptr as *const i8,
                                            s_ptr as *const f32,
                                            q_proj,
                                            d_q_gate.as_mut_ptr(),
                                        )?;
                                        dispatch_dense_prequant(
                                            &self.aot,
                                            cublas,
                                            &self.stream,
                                            self.num_sms,
                                            self.decode_w8a8,
                                            humming_locks,
                                            total_tokens,
                                            kv_out_cols,
                                            QWEN4_HIDDEN_SIZE,
                                            d_block_in.as_ptr(),
                                            q_ptr as *const i8,
                                            s_ptr as *const f32,
                                            k_proj,
                                            d_k.as_mut_ptr(),
                                        )?;
                                        dispatch_dense_prequant(
                                            &self.aot,
                                            cublas,
                                            &self.stream,
                                            self.num_sms,
                                            self.decode_w8a8,
                                            humming_locks,
                                            total_tokens,
                                            kv_out_cols,
                                            QWEN4_HIDDEN_SIZE,
                                            d_block_in.as_ptr(),
                                            q_ptr as *const i8,
                                            s_ptr as *const f32,
                                            v_proj,
                                            d_v.as_mut_ptr(),
                                        )
                                    })();
                                    if let Some(m_ck) = act_mark {
                                        self.arena.restore(m_ck);
                                    }
                                    proj_res?;
                                }
                            } else {
                                dispatch_dense_prequant(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    self.num_sms,
                                    self.decode_w8a8,
                                    humming_locks,
                                    total_tokens,
                                    q_out_cols,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    q_proj,
                                    d_q_gate.as_mut_ptr(),
                                )?;
                                dispatch_dense_prequant(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    self.num_sms,
                                    self.decode_w8a8,
                                    humming_locks,
                                    total_tokens,
                                    kv_out_cols,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    k_proj,
                                    d_k.as_mut_ptr(),
                                )?;
                                dispatch_dense_prequant(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    self.num_sms,
                                    self.decode_w8a8,
                                    humming_locks,
                                    total_tokens,
                                    kv_out_cols,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    v_proj,
                                    d_v.as_mut_ptr(),
                                )?;
                            }
                            (
                                d_q_gate.as_ptr(),
                                d_k.as_mut_ptr(),
                                d_v.as_mut_ptr(),
                                qi_ptr,
                                ki_ptr,
                            )
                        }
                    };

                    let d_q = self.arena.alloc(total_tokens * q_h * 256 * 2)?;
                    let d_gate = self.arena.alloc(total_tokens * q_h * 256 * 2)?;
                    let d_attn_out = self.arena.alloc(total_tokens * q_h * 256 * 2)?;

                    let sel_width = view.sel_width;
                    let idx_stride = (sel_width + 1) as usize;
                    let d_indices = self.arena.alloc_typed::<i32>(total_tokens * idx_stride)?;

                    self.aot.qsa_split_qgate_fp16(
                        d_q_gate_ptr,
                        d_q.as_mut_ptr(),
                        d_gate.as_mut_ptr(),
                        total_tokens as i64,
                        q_h as i32,
                        256,
                        self.stream.raw(),
                    )?;

                    // Apply checkpoint static `k_scale`/`v_scale` when FP8 KV cache is active (1.0 if absent).
                    let (kv_k_scale, kv_v_scale) = if kv_fmt == Sm75QsaKvFormat::Fp8 as i32 {
                        (w.k_scale, w.v_scale)
                    } else {
                        (1.0f32, 1.0f32)
                    };

                    // W2 `§11r`: Single-launch fused QK-RMSNorm + partial NeoX RoPE + KV quant store
                    // for pure-text QSA (replaces 4 launches/layer with 1!), falling back seamlessly
                    // on multimodal 3D MRoPE or unsupported runtime libraries.
                    let mut fused_qknorm_rope_kv_done = false;
                    if view.d_mrope_pos_3d.is_null() && self.aot.has_fused_qknorm_rope_kv_store() {
                        match self.aot.fused_qknorm_rope_kv_store(
                            d_q.as_mut_ptr(),
                            d_k_ptr as *const c_void,
                            d_v_ptr as *const c_void,
                            w.q_norm.as_ptr(),
                            w.k_norm.as_ptr(),
                            view.d_positions,
                            view.d_dcp_slot_mapping,
                            qsa_pool.k_cache.raw_mut_ptr(),
                            qsa_pool.v_cache.raw_mut_ptr(),
                            total_tokens as i32,
                            q_h as i32,
                            kv_h as i32,
                            256,
                            QWEN4_QSA_ROTARY_DIM,
                            QWEN4_QSA_PAGE_SIZE as i32,
                            kv_fmt,
                            1,
                            QWEN4_RMS_EPS,
                            QWEN4_ROPE_THETA,
                            kv_k_scale,
                            kv_v_scale,
                            self.stream.raw(),
                        ) {
                            Ok(()) => fused_qknorm_rope_kv_done = true,
                            Err(Sm75Error::AotKernel {
                                status: SM75_ERR_UNSUPPORTED,
                                ..
                            }) => {}
                            Err(err) => return Err(err),
                        }
                    }
                    if !fused_qknorm_rope_kv_done {
                        self.aot.qk_rmsnorm_fp16(
                            d_q.as_mut_ptr(),
                            w.q_norm.as_ptr(),
                            total_tokens as i64,
                            q_h as i32,
                            256,
                            QWEN4_RMS_EPS,
                            1,
                            self.stream.raw(),
                        )?;
                        self.aot.qk_rmsnorm_fp16(
                            d_k_ptr,
                            w.k_norm.as_ptr(),
                            total_tokens as i64,
                            kv_h as i32,
                            256,
                            QWEN4_RMS_EPS,
                            1,
                            self.stream.raw(),
                        )?;

                        if !view.d_mrope_pos_3d.is_null() && !view.d_mrope_cos_sin.is_null() {
                            let [sec_t, sec_h, sec_w] = DEFAULT_QWEN4_MROPE_SECTION;
                            self.aot.interleaved_mrope_3d_fp16(
                                d_q.as_mut_ptr(),
                                d_k_ptr,
                                view.d_mrope_pos_3d,
                                view.d_mrope_cos_sin,
                                total_tokens as i64,
                                q_h as i32,
                                kv_h as i32,
                                256,
                                QWEN4_QSA_ROTARY_DIM,
                                sec_t as i32,
                                sec_h as i32,
                                sec_w as i32,
                                self.stream.raw(),
                            )?;
                        } else {
                            self.aot.qsa_neox_partial_rope_fp16(
                                d_q.as_mut_ptr(),
                                d_k_ptr,
                                view.d_positions,
                                total_tokens as i64,
                                q_h as i32,
                                kv_h as i32,
                                256,
                                QWEN4_QSA_ROTARY_DIM,
                                QWEN4_ROPE_THETA,
                                self.stream.raw(),
                            )?;
                        }

                        // Store main KV cache (DCP-interleaved when `dcp > 1`, full when `dcp == 1`).
                        self.aot.qsa_kv_quant_store(
                            d_k_ptr as *const c_void,
                            d_v_ptr as *const c_void,
                            view.d_dcp_slot_mapping,
                            qsa_pool.k_cache.raw_mut_ptr(),
                            qsa_pool.v_cache.raw_mut_ptr(),
                            total_tokens as i32,
                            kv_h as i32,
                            256,
                            QWEN4_QSA_PAGE_SIZE as i32,
                            kv_fmt,
                            kv_k_scale,
                            kv_v_scale,
                            self.stream.raw(),
                        )?;
                    }

                    // --- R1A-02/03: Real Qwen4 `compress_ratio = 4` Lossless FP16 QSA Indexer ---
                    // Shared `view.d_block_table` (`comp_page_size = (16 * dcp) / 4`), persistent
                    // slot-indexed `raw_k_ring`, single-kernel unbounded decode graph, and inverted
                    // outer-KV / inner-row prefill loop matching `vllm-sm75`!
                    let comp_page_size =
                        (QWEN4_QSA_PAGE_SIZE * self.dcp) / QWEN4_QSA_COMPRESS_RATIO;
                    let block_topk = QWEN4_QSA_BLOCK_TOPK as i32; // 512
                    let block_idx_stride = QWEN4_QSA_BLOCK_TOPK + 1; // 513
                    let idx_mark = self.arena.checkpoint();
                    if let (Some(ref idxw), Some(ref comp_k_cache), Some(ref raw_k_ring)) = (
                        &w.indexer,
                        &qsa_pool.compressed_k_cache,
                        &qsa_pool.raw_k_ring,
                    ) {
                        let idx_rot = QWEN4_QSA_ROTARY_DIM.min(idxw.idx_dim as i32);
                        // Norm + partial RoPE on `q_idx` ONLY (`qsa_compress_store_fp16` pools raw K
                        // first, then applies Gemma RMSNorm + RoPE at `first_pos`!).
                        if let Some(ref qln) = idxw.q_layernorm {
                            self.aot.qk_rmsnorm_fp16(
                                d_q_idx_ptr,
                                qln.as_ptr(),
                                total_tokens as i64,
                                idxw.idx_heads as i32,
                                idxw.idx_dim as i32,
                                QWEN4_RMS_EPS,
                                1,
                                self.stream.raw(),
                            )?;
                        }
                        if !view.d_mrope_pos_3d.is_null() && !view.d_mrope_cos_sin.is_null() {
                            let [sec_t, sec_h, sec_w] = DEFAULT_QWEN4_MROPE_SECTION;
                            self.aot.interleaved_mrope_3d_fp16(
                                d_q_idx_ptr,
                                std::ptr::null_mut(),
                                view.d_mrope_pos_3d,
                                view.d_mrope_cos_sin,
                                total_tokens as i64,
                                idxw.idx_heads as i32,
                                0,
                                idxw.idx_dim as i32,
                                idx_rot,
                                sec_t as i32,
                                sec_h as i32,
                                sec_w as i32,
                                self.stream.raw(),
                            )?;
                        } else {
                            self.aot.qsa_neox_partial_rope_fp16(
                                d_q_idx_ptr,
                                std::ptr::null_mut(),
                                view.d_positions,
                                total_tokens as i64,
                                idxw.idx_heads as i32,
                                0,
                                idxw.idx_dim as i32,
                                idx_rot,
                                QWEN4_ROPE_THETA,
                                self.stream.raw(),
                            )?;
                        }

                        let k_ln_ptr = idxw
                            .k_layernorm
                            .as_ref()
                            .map(|b| b.as_ptr())
                            .unwrap_or(std::ptr::null());
                        self.aot.qsa_compress_store_fp16(
                            d_k_idx_ptr as *const c_void,
                            view.d_positions_i64,
                            std::ptr::null(),
                            view.d_token_to_req,
                            raw_k_ring.raw_mut_ptr(),
                            k_ln_ptr,
                            view.d_block_table,
                            comp_k_cache.raw_mut_ptr(),
                            total_tokens as i32,
                            idxw.idx_dim as i32,
                            QWEN4_QSA_COMPRESS_RATIO as i32,
                            QWEN4_QSA_RING_CAP as i32,
                            comp_page_size as i32,
                            view.table_width as i32,
                            idx_rot,
                            QWEN4_ROPE_THETA,
                            QWEN4_RMS_EPS,
                            1,
                            self.stream.raw(),
                        )?;

                        let d_block_indices =
                            self.arena.alloc_typed::<i32>(total_tokens * block_idx_stride)?;

                        if view.in_cuda_graph {
                            // Unbounded single-kernel decode graph (`1..max_graph_ctx`, ZERO 64K cliff!):
                            // 1) `qsa_mqa_paged_decode_fp16` (GPU-driven `visible_blocks` early-exit)
                            // 2) `qsa_topk_fast(512)` (32-CTA 11-bit MSB hist; 0-score-read fast path when `vis_blk <= 512`)
                            // 3) `qsa_expand_block_indices(512, 513, 4)` -> `d_indices [T, 2052]`
                            let max_comp_blocks = (view.table_width * comp_page_size) as i32;
                            let decode_query_len = if view.uniform_seq_len && num_seqs > 0 {
                                (total_tokens / num_seqs) as i32
                            } else {
                                1i32
                            };
                            let d_scores_f32 = self
                                .arena
                                .alloc_typed::<f32>(total_tokens * (max_comp_blocks as usize))?;

                            // W2 `§11r`: SM75 HMMA `m16n8k8` QSA Indexer Scorer (2-4x faster) with
                            // transparent fallback to `qsa_mqa_paged_decode_fp16`.
                            let mut hmma_scored = false;
                            if self.aot.has_qsa_union_scorer() {
                                match self.aot.qsa_scorer_hmma_m16n8k8(
                                    d_q_idx_ptr as *const c_void,
                                    comp_k_cache.as_ptr(),
                                    view.d_block_table,
                                    view.d_token_to_req,
                                    view.d_visible_blocks,
                                    std::ptr::null(),
                                    d_scores_f32.as_mut_ptr() as *mut f32,
                                    total_tokens as i32,
                                    num_seqs as i32,
                                    decode_query_len,
                                    idxw.idx_heads as i32,
                                    idxw.idx_dim as i32,
                                    comp_page_size as i32,
                                    view.table_width as i32,
                                    max_comp_blocks,
                                    1.0f32,
                                    self.stream.raw(),
                                ) {
                                    Ok(()) => hmma_scored = true,
                                    Err(Sm75Error::AotKernel {
                                        status: SM75_ERR_UNSUPPORTED,
                                        ..
                                    }) => {}
                                    Err(err) => return Err(err),
                                }
                            }
                            if !hmma_scored {
                                self.aot.qsa_mqa_paged_decode_fp16(
                                    d_q_idx_ptr as *const c_void,
                                    comp_k_cache.as_ptr(),
                                    view.d_block_table,
                                    view.d_token_to_req,
                                    view.d_visible_blocks,
                                    d_scores_f32.as_mut_ptr() as *mut f32,
                                    total_tokens as i32,
                                    num_seqs as i32,
                                    decode_query_len,
                                    idxw.idx_heads as i32,
                                    idxw.idx_dim as i32,
                                    comp_page_size as i32,
                                    view.table_width as i32,
                                    max_comp_blocks,
                                    1.0f32,
                                    self.stream.raw(),
                                )?;
                            }
                            let topk_ws_bytes = total_tokens * SM75_QSA_TOPK_FAST_WS_PER_TOKEN;
                            let d_topk_ws = self.arena.alloc(topk_ws_bytes)?;
                            self.aot.qsa_topk_fast(
                                d_scores_f32.as_ptr() as *const f32,
                                view.d_visible_blocks,
                                d_block_indices.as_mut_ptr() as *mut i32,
                                d_topk_ws.as_mut_ptr(),
                                topk_ws_bytes as i32,
                                total_tokens as i32,
                                max_comp_blocks,
                                block_topk,
                                self.stream.raw(),
                            )?;
                            self.aot.qsa_expand_block_indices(
                                d_block_indices.as_ptr() as *const i32,
                                view.d_positions_i64,
                                view.d_visible_blocks,
                                d_indices.as_mut_ptr() as *mut i32,
                                total_tokens as i32,
                                block_topk,
                                block_idx_stride as i32,
                                QWEN4_QSA_COMPRESS_RATIO as i32,
                                self.stream.raw(),
                            )?;
                        } else {
                            // Eager Prefill & Decode:
                            // - `seq_vis_blocks <= 512`: fast path (0 score compute)
                            // - `seq_len <= 8`: single-kernel `qsa_mqa_paged_decode_fp16`
                            // - `seq_len > 8`: inverted outer-KV (4096) / inner-row (256) cuBLAS TC loop
                            //   with TP-sharded `all_gather_i32` on compact `[rows, 513]` BEFORE expand!
                            let em = eager.expect("eager host meta required for eager indexer");
                            for s_idx in 0..num_seqs {
                                let slot = em.h_state_indices[s_idx] as usize;
                                let seq_tok_start = em.h_cu_seqlens[s_idx] as usize;
                                let seq_tok_end = em.h_cu_seqlens[s_idx + 1] as usize;
                                let seq_len = seq_tok_end - seq_tok_start;
                                if seq_len == 0 {
                                    continue;
                                }
                                let seq_vis = em.h_seq_max_vis[s_idx];
                                let seq_vis_blocks =
                                    seq_vis / (QWEN4_QSA_COMPRESS_RATIO as i32);
                                let blk_idx_seq = (d_block_indices.as_mut_ptr() as *mut i32)
                                    .add(seq_tok_start * block_idx_stride);
                                let vis_blk_seq = view.d_visible_blocks.add(seq_tok_start);

                                if seq_vis_blocks <= block_topk {
                                    self.aot.qsa_persistent_topk(
                                        d_q_idx_ptr as *const f32,
                                        vis_blk_seq,
                                        blk_idx_seq,
                                        seq_len as i32,
                                        seq_vis_blocks.max(1),
                                        block_topk,
                                        self.stream.raw(),
                                    )?;
                                    continue;
                                }

                                let seq_vis_blk_u = seq_vis_blocks as usize;
                                if seq_len <= 8 {
                                    let smark = self.arena.checkpoint();
                                    let d_scores_f32 =
                                        self.arena.alloc_typed::<f32>(seq_len * seq_vis_blk_u)?;
                                    let q_seq = (d_q_idx_ptr as *const u8)
                                        .add(seq_tok_start * idx_q_cols * 2)
                                        as *const c_void;
                                    let t2r_seq = view.d_token_to_req.add(seq_tok_start);
                                    let mut hmma_scored = false;
                                    if self.aot.has_qsa_union_scorer() {
                                        match self.aot.qsa_scorer_hmma_m16n8k8(
                                            q_seq,
                                            comp_k_cache.as_ptr(),
                                            view.d_block_table,
                                            t2r_seq,
                                            vis_blk_seq,
                                            std::ptr::null(),
                                            d_scores_f32.as_mut_ptr() as *mut f32,
                                            seq_len as i32,
                                            1,
                                            seq_len as i32,
                                            idxw.idx_heads as i32,
                                            idxw.idx_dim as i32,
                                            comp_page_size as i32,
                                            view.table_width as i32,
                                            seq_vis_blocks,
                                            1.0f32,
                                            self.stream.raw(),
                                        ) {
                                            Ok(()) => hmma_scored = true,
                                            Err(Sm75Error::AotKernel {
                                                status: SM75_ERR_UNSUPPORTED,
                                                ..
                                            }) => {}
                                            Err(err) => return Err(err),
                                        }
                                    }
                                    if !hmma_scored {
                                        self.aot.qsa_mqa_paged_decode_fp16(
                                            q_seq,
                                            comp_k_cache.as_ptr(),
                                            view.d_block_table,
                                            t2r_seq,
                                            vis_blk_seq,
                                            d_scores_f32.as_mut_ptr() as *mut f32,
                                            seq_len as i32,
                                            1,
                                            seq_len as i32,
                                            idxw.idx_heads as i32,
                                            idxw.idx_dim as i32,
                                            comp_page_size as i32,
                                            view.table_width as i32,
                                            seq_vis_blocks,
                                            1.0f32,
                                            self.stream.raw(),
                                        )?;
                                    }
                                    let topk_ws_bytes = seq_len * SM75_QSA_TOPK_FAST_WS_PER_TOKEN;
                                    let d_topk_ws = self.arena.alloc(topk_ws_bytes)?;
                                    self.aot.qsa_topk_fast(
                                        d_scores_f32.as_ptr() as *const f32,
                                        vis_blk_seq,
                                        blk_idx_seq,
                                        d_topk_ws.as_mut_ptr(),
                                        topk_ws_bytes as i32,
                                        seq_len as i32,
                                        seq_vis_blocks,
                                        block_topk,
                                        self.stream.raw(),
                                    )?;
                                    self.arena.restore(smark);
                                    continue;
                                }

                                let bt_row = view.d_block_table.add(slot * view.table_width);
                                let use_tp_shard = seq_len >= self.tp * 4
                                    && self.tp > 1
                                    && self.runtime.has_nccl()
                                    && self.nccl_comm.is_some();

                                let smark = self.arena.checkpoint();
                                let (rows_local, my_start, my_count, dst_local_ptr, all_gather_buf) =
                                    if use_tp_shard {
                                        let rl = seq_len.div_ceil(self.tp);
                                        let ms = (self.rank * rl).min(seq_len);
                                        let me = ((self.rank + 1) * rl).min(seq_len);
                                        let d_loc = self
                                            .arena
                                            .alloc_typed::<i32>(rl * block_idx_stride)?;
                                        let d_all = self.arena.alloc_typed::<i32>(
                                            rl * self.tp * block_idx_stride,
                                        )?;
                                        (
                                            rl,
                                            ms,
                                            me - ms,
                                            d_loc.as_mut_ptr() as *mut i32,
                                            Some(d_all.as_mut_ptr() as *mut i32),
                                        )
                                    } else {
                                        (seq_len, 0, seq_len, blk_idx_seq, None)
                                    };

                                if my_count > 0 {
                                    // Inverted loop matching `vllm-sm75` `_prefill_logits_cublas`:
                                    // Cap `d_scores_f32` at 64 MiB so `row_chunk` is maximal, gather
                                    // `d_k_tile [4096, 128]` ONCE in outer loop, score `row_tile=256`
                                    // sub-chunks in inner loop!
                                    let cap_rows = (64 * 1024 * 1024usize
                                        / (seq_vis_blk_u.max(1) * 4))
                                        .max(1);
                                    let row_chunk = my_count.min(cap_rows);
                                    let kv_tile = INDEXER_PREFILL_KV_TILE.min(seq_vis_blk_u);
                                    let row_tile = INDEXER_PREFILL_ROW_TILE.min(row_chunk);
                                    let d_k_tile =
                                        self.arena.alloc(kv_tile * idxw.idx_dim * 2)?;
                                    let d_raw_scores = self.arena.alloc(
                                        row_tile * idxw.idx_heads * kv_tile * 2,
                                    )?;
                                    let d_scores_f32 = self
                                        .arena
                                        .alloc_typed::<f32>(row_chunk * seq_vis_blk_u)?;

                                    let mut r_off = 0usize;
                                    while r_off < my_count {
                                        let rc = (my_count - r_off).min(row_chunk);
                                        let g_row_base = seq_tok_start + my_start + r_off;

                                        let mut kv_off = 0usize;
                                        while kv_off < seq_vis_blk_u {
                                            let ct_kv = (seq_vis_blk_u - kv_off).min(kv_tile);
                                            self.aot.qsa_dequant_kv_range_fp16(
                                                comp_k_cache.as_ptr(),
                                                std::ptr::null(),
                                                bt_row,
                                                std::ptr::null(),
                                                std::ptr::null(),
                                                d_k_tile.as_mut_ptr(),
                                                std::ptr::null_mut(),
                                                kv_off as i32,
                                                ct_kv as i32,
                                                self.num_kv_blocks as i32,
                                                comp_page_size as i32,
                                                view.table_width as i32,
                                                1,
                                                0,
                                                idxw.idx_dim as i32,
                                                Sm75QsaKvFormat::Fp16 as i32,
                                                self.stream.raw(),
                                            )?;

                                            let mut r_sub = 0usize;
                                            while r_sub < rc {
                                                let r_ct = (rc - r_sub).min(row_tile);
                                                let q_sub = (d_q_idx_ptr as *const u8)
                                                    .add((g_row_base + r_sub) * idx_q_cols * 2)
                                                    as *const c_void;
                                                let vis_sub =
                                                    view.d_visible_blocks.add(g_row_base + r_sub);
                                                let scores_sub =
                                                    (d_scores_f32.as_mut_ptr() as *mut f32)
                                                        .add(r_sub * seq_vis_blk_u);
                                                linear_f16_nt(
                                                    cublas,
                                                    &self.aot,
                                                    &self.stream,
                                                    r_ct * idxw.idx_heads,
                                                    ct_kv,
                                                    idxw.idx_dim,
                                                    q_sub,
                                                    d_k_tile.as_ptr(),
                                                    d_raw_scores.as_mut_ptr(),
                                                )?;
                                                self.aot.qsa_relu_sum_4heads_fp16(
                                                    d_raw_scores.as_ptr(),
                                                    vis_sub,
                                                    scores_sub,
                                                    r_ct as i32,
                                                    ct_kv as i32,
                                                    kv_off as i32,
                                                    seq_vis_blocks,
                                                    1.0f32,
                                                    self.stream.raw(),
                                                )?;
                                                r_sub += r_ct;
                                            }
                                            kv_off += ct_kv;
                                        }

                                        self.aot.qsa_persistent_topk(
                                            d_scores_f32.as_ptr() as *const f32,
                                            view.d_visible_blocks.add(g_row_base),
                                            dst_local_ptr.add(r_off * block_idx_stride),
                                            rc as i32,
                                            seq_vis_blocks,
                                            block_topk,
                                            self.stream.raw(),
                                        )?;
                                        r_off += rc;
                                    }
                                }

                                if let Some(d_all_ptr) = all_gather_buf {
                                    {
                                        let comm = self
                                            .nccl_comm
                                            .as_ref()
                                            .unwrap()
                                            .lock()
                                            .map_err(|_| {
                                                Sm75Error::Internal("NcclComm poisoned".into())
                                            })?;
                                        comm.all_gather_i32(
                                            dst_local_ptr as *const c_void,
                                            d_all_ptr as *mut c_void,
                                            rows_local * block_idx_stride,
                                            &self.stream,
                                        )?;
                                    }
                                    self.runtime.memcpy_d2d_async(
                                        blk_idx_seq as *mut c_void,
                                        d_all_ptr as *const c_void,
                                        seq_len * block_idx_stride * 4,
                                        &self.stream,
                                    )?;
                                }
                                self.arena.restore(smark);
                            }

                            self.aot.qsa_expand_block_indices(
                                d_block_indices.as_ptr() as *const i32,
                                view.d_positions_i64,
                                view.d_visible_blocks,
                                d_indices.as_mut_ptr() as *mut i32,
                                total_tokens as i32,
                                block_topk,
                                block_idx_stride as i32,
                                QWEN4_QSA_COMPRESS_RATIO as i32,
                                self.stream.raw(),
                            )?;
                        }
                    } else if view.max_vis <= sel_width {
                        self.aot.qsa_persistent_topk(
                            d_q.as_ptr() as *const f32,
                            view.d_token_vis_lens,
                            d_indices.as_mut_ptr() as *mut i32,
                            total_tokens as i32,
                            sel_width,
                            sel_width,
                            self.stream.raw(),
                        )?;
                    } else {
                        // Fallback sink + sliding window if checkpoint omitted indexer weights.
                        let em = eager.expect("eager host meta required for sink fallback");
                        let mut host_idx = vec![-1i32; total_tokens * idx_stride];
                        for t in 0..total_tokens {
                            let vis = em.h_token_vis_lens[t];
                            let base = t * idx_stride;
                            if vis <= sel_width {
                                for p in 0..vis {
                                    host_idx[base + p as usize] = p;
                                }
                                host_idx[base + sel_width as usize] = vis;
                            } else {
                                let sinks = 64i32.min(sel_width / 4);
                                let recent = sel_width - sinks;
                                for p in 0..sinks {
                                    host_idx[base + p as usize] = p;
                                }
                                let start_r = vis - recent;
                                for j in 0..recent {
                                    host_idx[base + (sinks + j) as usize] = start_r + j;
                                }
                                host_idx[base + sel_width as usize] = sel_width;
                            }
                        }
                        self.runtime.memcpy_h2d_async(
                            d_indices.as_mut_ptr(),
                            bytemuck::cast_slice(&host_idx),
                            &self.stream,
                        )?;
                        self.stream.synchronize()?;
                    }
                    self.arena.restore(idx_mark);
                    prof_end_opt(
                        &mut self.profiler,
                        &self.runtime,
                        &self.stream,
                        prof_on,
                        t_qsa_proj,
                        PROF_QSA_PROJ_IDX,
                    )?;

                    // --- QSA WMMA Attention with Adaptive Split-K + Fused Gated Direct UVA DCP2/4 ---
                    let t_qsa_attn =
                        prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    let stride_kv_head = kv_row_elems;
                    let stride_kv_page = (kv_h as i64) * stride_kv_head;
                    let stride_kv_block = (QWEN4_QSA_PAGE_SIZE as i64) * stride_kv_page;

                    let max_tiles = ((sel_width + 31) / 32).clamp(1, 65);
                    let desired_splits = if total_tokens <= 2 {
                        32
                    } else if total_tokens <= 8 {
                        16
                    } else if total_tokens <= 32 {
                        8
                    } else if total_tokens <= 64 {
                        4
                    } else {
                        1
                    };
                    let num_splits = desired_splits.min(max_tiles).max(1);

                    let qsa_group_q_len = if view.uniform_seq_len && num_seqs > 0 {
                        (total_tokens / num_seqs) as i32
                    } else {
                        1i32
                    };
                    let qsa_exec_mark = self.arena.checkpoint();
                    if self.dcp > 1 {
                        let dcp_ws = self.dcp_ws.as_ref().unwrap();
                        let total_dcp_heads = self.dcp * q_h; // 8 heads (100% fills QSA_BLOCK_M=8!)
                        let d_dcp_indices =
                            self.arena.alloc_typed::<i32>(total_tokens * idx_stride)?;
                        let d_q_all = self
                            .arena
                            .alloc(total_tokens * total_dcp_heads * 256 * 2)?;
                        let d_dcp_partial_out = self
                            .arena
                            .alloc_typed::<f32>(total_tokens * total_dcp_heads * 256)?;
                        let d_dcp_partial_lse = self
                            .arena
                            .alloc_typed::<f32>(total_tokens * total_dcp_heads)?;

                        // 1. Localize global expanded indices (`2051`) to this DCP rank (`pos % dcp == dcp_rank`).
                        self.aot.qsa_dcp_localize_packed_i32(
                            d_indices.as_ptr() as *const i32,
                            d_dcp_indices.as_mut_ptr() as *mut i32,
                            std::ptr::null_mut(),
                            idx_stride as i64,
                            idx_stride as i64,
                            total_tokens as i32,
                            sel_width,
                            self.dcp as i32,
                            self.dcp_rank as i32,
                            1,
                            self.stream.raw(),
                        )?;

                        // 2. Direct UVA Q-head P2P AllGather across the DCP group (100% Graph safe!).
                        let mut ag_off = 0usize;
                        while ag_off < total_tokens {
                            let ct = (total_tokens - ag_off).min(dcp_ws.max_tokens);
                            let in_chunk = (d_q.as_ptr() as *const u8)
                                .add(ag_off * q_h * 256 * 2)
                                as *const c_void;
                            let out_chunk = (d_q_all.as_mut_ptr() as *mut u8)
                                .add(ag_off * total_dcp_heads * 256 * 2)
                                as *mut c_void;
                            self.aot.p2p_allgather_fp16(
                                in_chunk,
                                out_chunk,
                                dcp_ws.peer_q_buf_ptrs.as_ptr() as *const u64,
                                dcp_ws.peer_q_flag_ptrs.as_ptr() as *const u64,
                                dcp_ws.q_staging.raw_mut_ptr(),
                                dcp_ws.q_flags.raw_mut_ptr() as *mut u32,
                                dcp_ws.q_epoch.raw_mut_ptr() as *mut u64,
                                ct as i64,
                                (q_h * 256) as i32,
                                self.dcp as i32,
                                self.dcp_rank as i32,
                                self.stream.raw(),
                            )?;
                            ag_off += ct;
                        }

                        // 3. SM75 WMMA QSA over all 8 Q heads (returning FP32 partial_out + log2 LSE).
                        if num_splits == 1 {
                            let qsa_args = Sm75QsaPagedArgs {
                                q: d_q_all.as_ptr(),
                                k_cache: qsa_pool.k_cache.as_ptr(),
                                v_cache: qsa_pool.v_cache.as_ptr(),
                                indices: d_dcp_indices.as_ptr() as *const i32,
                                block_table: view.d_block_table,
                                token_to_req: view.d_token_to_req,
                                partial_output: std::ptr::null_mut(),
                                partial_lse: d_dcp_partial_lse.as_mut_ptr(),
                                output: d_dcp_partial_out.as_mut_ptr(),
                                output_gate: std::ptr::null(),
                                lut: if kv_fmt == Sm75QsaKvFormat::Fp16 as i32 {
                                    std::ptr::null()
                                } else {
                                    self.fp8_lut.as_ptr()
                                },
                                softmax_scale: (1.0f32 / 16.0f32) * kv_k_scale,
                                output_scale: kv_v_scale,
                                stride_q_row: (total_dcp_heads * 256) as i64,
                                stride_q_head: 256,
                                stride_k_block: stride_kv_block,
                                stride_k_page: stride_kv_page,
                                stride_k_head: stride_kv_head,
                                stride_v_block: stride_kv_block,
                                stride_v_page: stride_kv_page,
                                stride_v_head: stride_kv_head,
                                stride_indices_row: idx_stride as i64,
                                stride_table_req: view.table_width as i64,
                                stride_out_row: (total_dcp_heads * 256) as i64,
                                stride_out_head: 256,
                                stride_gate_row: 0,
                                stride_gate_head: 0,
                                rows: total_tokens as i32,
                                num_blocks: self.num_kv_blocks as i32,
                                num_requests: self.max_seq_slots as i32,
                                sel_width,
                                page_size: QWEN4_QSA_PAGE_SIZE as i32,
                                table_width: view.table_width as i32,
                                kv_heads: kv_h as i32,
                                heads: total_dcp_heads as i32,
                                num_splits: 1,
                                kv_format: kv_fmt,
                                return_lse: 1,
                            };
                            Self::launch_qsa_paged_or_union(
                                &self.aot,
                                &qsa_args,
                                qsa_group_q_len,
                                self.stream.raw(),
                            )?;
                        } else {
                            let d_split_out = self.arena.alloc_typed::<f32>(
                                (num_splits as usize) * total_tokens * total_dcp_heads * 256,
                            )?;
                            let d_split_lse = self.arena.alloc_typed::<f32>(
                                (num_splits as usize) * total_tokens * total_dcp_heads,
                            )?;
                            let qsa_args = Sm75QsaPagedArgs {
                                q: d_q_all.as_ptr(),
                                k_cache: qsa_pool.k_cache.as_ptr(),
                                v_cache: qsa_pool.v_cache.as_ptr(),
                                indices: d_dcp_indices.as_ptr() as *const i32,
                                block_table: view.d_block_table,
                                token_to_req: view.d_token_to_req,
                                partial_output: d_split_out.as_mut_ptr(),
                                partial_lse: d_split_lse.as_mut_ptr(),
                                output: std::ptr::null_mut(),
                                output_gate: std::ptr::null(),
                                lut: if kv_fmt == Sm75QsaKvFormat::Fp16 as i32 {
                                    std::ptr::null()
                                } else {
                                    self.fp8_lut.as_ptr()
                                },
                                softmax_scale: (1.0f32 / 16.0f32) * kv_k_scale,
                                output_scale: kv_v_scale,
                                stride_q_row: (total_dcp_heads * 256) as i64,
                                stride_q_head: 256,
                                stride_k_block: stride_kv_block,
                                stride_k_page: stride_kv_page,
                                stride_k_head: stride_kv_head,
                                stride_v_block: stride_kv_block,
                                stride_v_page: stride_kv_page,
                                stride_v_head: stride_kv_head,
                                stride_indices_row: idx_stride as i64,
                                stride_table_req: view.table_width as i64,
                                stride_out_row: (total_dcp_heads * 256) as i64,
                                stride_out_head: 256,
                                stride_gate_row: 0,
                                stride_gate_head: 0,
                                rows: total_tokens as i32,
                                num_blocks: self.num_kv_blocks as i32,
                                num_requests: self.max_seq_slots as i32,
                                sel_width,
                                page_size: QWEN4_QSA_PAGE_SIZE as i32,
                                table_width: view.table_width as i32,
                                kv_heads: kv_h as i32,
                                heads: total_dcp_heads as i32,
                                num_splits,
                                kv_format: kv_fmt,
                                return_lse: 1,
                            };
                            Self::launch_qsa_paged_or_union(
                                &self.aot,
                                &qsa_args,
                                qsa_group_q_len,
                                self.stream.raw(),
                            )?;

                            let merge_args = Sm75QsaMergeSplitkArgs {
                                partial_output: d_split_out.as_ptr() as *const f32,
                                partial_lse: d_split_lse.as_ptr() as *const f32,
                                output_gate: std::ptr::null(),
                                output: d_dcp_partial_out.as_mut_ptr(),
                                out_lse: d_dcp_partial_lse.as_mut_ptr() as *mut f32,
                                stride_out_row: (total_dcp_heads * 256) as i64,
                                stride_out_head: 256,
                                stride_gate_row: 0,
                                stride_gate_head: 0,
                                rows: total_tokens as i32,
                                heads: total_dcp_heads as i32,
                                num_splits,
                                return_lse: 1,
                            };
                            self.aot.qsa_merge_splitk(&merge_args, self.stream.raw())?;
                        }

                        // 4. R1A-05: Fused Direct UVA DCP FP32 LSE All-to-All Reduce + Sigmoid Gate -> FP16!
                        //    Eliminates `d_dcp_merged_f32` intermediate buffer and `qsa_dcp_gate_f32_to_f16`!
                        let mut dcp_off = 0usize;
                        while dcp_off < total_tokens {
                            let ct = (total_tokens - dcp_off).min(dcp_ws.max_tokens);
                            let po_ptr = (d_dcp_partial_out.as_ptr() as *const f32)
                                .add(dcp_off * total_dcp_heads * 256);
                            let pl_ptr = (d_dcp_partial_lse.as_ptr() as *const f32)
                                .add(dcp_off * total_dcp_heads);
                            let gate_chunk = (d_gate.as_ptr() as *const u8)
                                .add(dcp_off * q_h * 256 * 2)
                                as *const c_void;
                            let out_chunk = (d_attn_out.as_mut_ptr() as *mut u8)
                                .add(dcp_off * q_h * 256 * 2)
                                as *mut c_void;
                            let dcp_args = dcp_ws.build_lse_reduce_args(
                                po_ptr,
                                pl_ptr,
                                std::ptr::null_mut(),
                                ct,
                                total_dcp_heads,
                            );
                            self.aot.dcp_direct_a2a_lse_reduce_gated_fp16(
                                &dcp_args,
                                gate_chunk,
                                out_chunk,
                                0,
                                self.stream.raw(),
                            )?;
                            dcp_off += ct;
                        }
                    } else if num_splits == 1 {
                        let qsa_args = Sm75QsaPagedArgs {
                            q: d_q.as_ptr(),
                            k_cache: qsa_pool.k_cache.as_ptr(),
                            v_cache: qsa_pool.v_cache.as_ptr(),
                            indices: d_indices.as_ptr() as *const i32,
                            block_table: view.d_block_table,
                            token_to_req: view.d_token_to_req,
                            partial_output: std::ptr::null_mut(),
                            partial_lse: std::ptr::null_mut(),
                            output: d_attn_out.as_mut_ptr(),
                            output_gate: d_gate.as_ptr(),
                            lut: if kv_fmt == Sm75QsaKvFormat::Fp16 as i32 {
                                std::ptr::null()
                            } else {
                                self.fp8_lut.as_ptr()
                            },
                            softmax_scale: (1.0f32 / 16.0f32) * kv_k_scale,
                            output_scale: kv_v_scale,
                            stride_q_row: (q_h * 256) as i64,
                            stride_q_head: 256,
                            stride_k_block: stride_kv_block,
                            stride_k_page: stride_kv_page,
                            stride_k_head: stride_kv_head,
                            stride_v_block: stride_kv_block,
                            stride_v_page: stride_kv_page,
                            stride_v_head: stride_kv_head,
                            stride_indices_row: idx_stride as i64,
                            stride_table_req: view.table_width as i64,
                            stride_out_row: (q_h * 256) as i64,
                            stride_out_head: 256,
                            stride_gate_row: (q_h * 256) as i64,
                            stride_gate_head: 256,
                            rows: total_tokens as i32,
                            num_blocks: self.num_kv_blocks as i32,
                            num_requests: self.max_seq_slots as i32,
                            sel_width,
                            page_size: QWEN4_QSA_PAGE_SIZE as i32,
                            table_width: view.table_width as i32,
                            kv_heads: kv_h as i32,
                            heads: q_h as i32,
                            num_splits: 1,
                            kv_format: kv_fmt,
                            return_lse: 0,
                        };
                        Self::launch_qsa_paged_or_union(
                            &self.aot,
                            &qsa_args,
                            qsa_group_q_len,
                            self.stream.raw(),
                        )?;
                    } else {
                        let d_split_out = self.arena.alloc_typed::<f32>(
                            (num_splits as usize) * total_tokens * q_h * 256,
                        )?;
                        let d_split_lse = self
                            .arena
                            .alloc_typed::<f32>((num_splits as usize) * total_tokens * q_h)?;
                        let qsa_args = Sm75QsaPagedArgs {
                            q: d_q.as_ptr(),
                            k_cache: qsa_pool.k_cache.as_ptr(),
                            v_cache: qsa_pool.v_cache.as_ptr(),
                            indices: d_indices.as_ptr() as *const i32,
                            block_table: view.d_block_table,
                            token_to_req: view.d_token_to_req,
                            partial_output: d_split_out.as_mut_ptr(),
                            partial_lse: d_split_lse.as_mut_ptr(),
                            output: std::ptr::null_mut(),
                            output_gate: std::ptr::null(),
                            lut: if kv_fmt == Sm75QsaKvFormat::Fp16 as i32 {
                                std::ptr::null()
                            } else {
                                self.fp8_lut.as_ptr()
                            },
                            softmax_scale: (1.0f32 / 16.0f32) * kv_k_scale,
                            output_scale: kv_v_scale,
                            stride_q_row: (q_h * 256) as i64,
                            stride_q_head: 256,
                            stride_k_block: stride_kv_block,
                            stride_k_page: stride_kv_page,
                            stride_k_head: stride_kv_head,
                            stride_v_block: stride_kv_block,
                            stride_v_page: stride_kv_page,
                            stride_v_head: stride_kv_head,
                            stride_indices_row: idx_stride as i64,
                            stride_table_req: view.table_width as i64,
                            stride_out_row: (q_h * 256) as i64,
                            stride_out_head: 256,
                            stride_gate_row: (q_h * 256) as i64,
                            stride_gate_head: 256,
                            rows: total_tokens as i32,
                            num_blocks: self.num_kv_blocks as i32,
                            num_requests: self.max_seq_slots as i32,
                            sel_width,
                            page_size: QWEN4_QSA_PAGE_SIZE as i32,
                            table_width: view.table_width as i32,
                            kv_heads: kv_h as i32,
                            heads: q_h as i32,
                            num_splits,
                            kv_format: kv_fmt,
                            return_lse: 0,
                        };
                        Self::launch_qsa_paged_or_union(
                            &self.aot,
                            &qsa_args,
                            qsa_group_q_len,
                            self.stream.raw(),
                        )?;

                        let merge_args = Sm75QsaMergeSplitkArgs {
                            partial_output: d_split_out.as_ptr() as *const f32,
                            partial_lse: d_split_lse.as_ptr() as *const f32,
                            output_gate: d_gate.as_ptr(),
                            output: d_attn_out.as_mut_ptr(),
                            out_lse: std::ptr::null_mut(),
                            stride_out_row: (q_h * 256) as i64,
                            stride_out_head: 256,
                            stride_gate_row: (q_h * 256) as i64,
                            stride_gate_head: 256,
                            rows: total_tokens as i32,
                            heads: q_h as i32,
                            num_splits,
                            return_lse: 0,
                        };
                        self.aot.qsa_merge_splitk(&merge_args, self.stream.raw())?;
                    }
                    self.arena.restore(qsa_exec_mark);

                    dispatch_dense_linear(
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        humming_locks,
                        total_tokens,
                        QWEN4_HIDDEN_SIZE,
                        q_h * 256,
                        d_attn_out.as_ptr(),
                        &w.o_proj,
                        d_local_attn_out.as_mut_ptr(),
                    )?;
                    prof_end_opt(
                        &mut self.profiler,
                        &self.runtime,
                        &self.stream,
                        prof_on,
                        t_qsa_attn,
                        PROF_QSA_ATTN_DCP,
                    )?;
                }
            }
            self.arena.restore(seq_mark);

            // --- MLP HyperConnection (fuses P2P AllReduce of `d_local_attn_out` or HC-SP RS/AG!) ---
            if layer_hc_sp {
                let rs_buf = d_hc_rs_buf.as_ref().unwrap().as_mut_ptr();
                let bin_loc = d_hc_block_in_local.as_ref().unwrap().as_mut_ptr();
                let t_rs = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                self.hc_sp_reduce_scatter_f16(
                    d_local_attn_out.as_ptr(),
                    rs_buf,
                    t_local * QWEN4_HIDDEN_SIZE,
                )?;
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_rs, PROF_COMM_AR)?;
                self.run_hc_block_fused(
                    cublas,
                    HcTarget::Mlp(layer_idx),
                    d_hc_local_ptr,
                    None,
                    Some(rs_buf as *const c_void),
                    d_inj_local_ptr,
                    bin_loc,
                    d_block_out.as_mut_ptr(),
                    t_local,
                    false,
                )?;
                let t_ag = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                self.hc_sp_all_gather_f16(
                    bin_loc as *const c_void,
                    d_block_in.as_mut_ptr(),
                    t_local * QWEN4_HIDDEN_SIZE,
                )?;
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ag, PROF_COMM_AR)?;
            } else {
                self.run_hc_block_fused(
                    cublas,
                    HcTarget::Mlp(layer_idx),
                    d_hc_streams.as_mut_ptr(),
                    Some(d_local_attn_out.as_ptr()),
                    None,
                    d_inj_logits.as_mut_ptr(),
                    d_block_in.as_mut_ptr(),
                    d_block_out.as_mut_ptr(),
                    total_tokens,
                    view.in_cuda_graph,
                )?;
            }

            // --- Wave 1: Compact Local-Only EP4 MoE + M-Bucketed `block_m=64` Prefill Humming ---
            let moe = &self.layers[layer_idx].moe;
            let num_local = self.moe_num_local_experts;
            let expert_start = self.moe_expert_start;
            let local_inter = self.moe_local_inter;
            let shared_inter = moe.shared_inter_local;

            // Dynamically fit as many tokens as possible in ONE MoE pass (zero artificial 1024 split!).
            let bm: usize = if total_tokens >= 128 && self.humming_prefill_bm64_ok {
                64
            } else {
                16
            };
            let extra_i8_compact_bytes = match &moe.routed {
                MoeRoutedExperts::Nvfp4 { .. } => 0usize,
                MoeRoutedExperts::Int8Group128 { .. } => {
                    QWEN4_HIDDEN_SIZE * 2 + QWEN4_HIDDEN_SIZE + local_inter + 128
                }
            };
            let per_compact_bytes =
                (QWEN4_HIDDEN_SIZE + 2 * local_inter + local_inter + QWEN4_HIDDEN_SIZE) * 2
                    + 16
                    + extra_i8_compact_bytes;
            let per_tok_fixed_bytes = (257 + 3 * shared_inter + QWEN4_HIDDEN_SIZE) * 2 + top_k * 16;
            let avail_bytes = self.arena.remaining_bytes().saturating_sub(16 * 1024 * 1024);
            let full_routes = total_tokens * top_k;
            let full_compact_cap = if full_routes <= 4096 {
                full_routes
            } else {
                ((full_routes / self.ep) * 2 + num_local * bm + 256).min(full_routes)
            };
            let full_est = total_tokens * per_tok_fixed_bytes
                + full_compact_cap * per_compact_bytes
                + num_local * bm * 8;
            let moe_chunk = if full_est <= avail_bytes || view.in_cuda_graph {
                total_tokens
            } else {
                let routes_per_tok = if self.ep > 1 {
                    (top_k * 2).div_ceil(self.ep).min(top_k)
                } else {
                    top_k
                };
                let per_tok_total = per_tok_fixed_bytes + routes_per_tok * per_compact_bytes;
                let overhead = (num_local * bm + 256) * per_compact_bytes;
                ((avail_bytes.saturating_sub(overhead)) / per_tok_total.max(1)).clamp(64, total_tokens)
            };

            let mut chunk_start = 0usize;
            while chunk_start < total_tokens {
                let ct = (total_tokens - chunk_start).min(moe_chunk);
                let cmark = self.arena.checkpoint();
                let ct_routes = ct * top_k;
                let use_skinny_nvfp4 = ct <= 8
                    && top_k <= 16
                    && (local_inter % 32) == 0
                    && (QWEN4_HIDDEN_SIZE % 32) == 0
                    && self.aot.has_skinny_moe_nvfp4()
                    && matches!(
                        &moe.routed,
                        MoeRoutedExperts::Nvfp4 {
                            w13_vec4: Some(_),
                            w13_scale_vec4: Some(_),
                            w2_vec4: Some(_),
                            w2_scale_vec4: Some(_),
                            ..
                        }
                    );
                // F02 sweet spot measured on 4xT10: `ct <= 2` (`C=1..2`) wins on Skinny W8A16 GEMV
                // (`106.6 vs 103.1 tok/s`, zero act quant & zero bm=16 pad), whereas `ct >= 3` (`C=4+`)
                // wins on Tensor Core Humming INT8 (`w13 sk=1` + fused `silu_mul_to_int8` + fused scatter).
                let use_skinny_int8 = ct <= 2
                    && ct_routes <= 128
                    && self.aot.has_skinny_moe_int8_g128_w8a16()
                    && (QWEN4_HIDDEN_SIZE % INT8_GROUP_SIZE) == 0
                    && (local_inter % INT8_GROUP_SIZE) == 0
                    && (2 * local_inter) % 64 == 0
                    && matches!(
                        &moe.routed,
                        MoeRoutedExperts::Int8Group128 {
                            w13_bs_humming: true,
                            w2_qweight: Some(_),
                            w2_scale: Some(_),
                            w2_bs_humming: true,
                            fallback_w13_fp16,
                            fallback_w2_fp16,
                            ..
                        } if fallback_w13_fp16.is_empty() && fallback_w2_fp16.is_empty()
                    );
                // F02: `ct_bm = 1` for Skinny INT8 W8A16 (so `d_expert_ids[cid]` is exact per-compact-row
                // local expert id); `ct_bm = 64` lowered to `ct_routes >= 257` (i.e. `ct >= 32` for top_k=8).
                let ct_bm: usize = if use_skinny_nvfp4 {
                    8
                } else if use_skinny_int8 {
                    1
                } else if (ct_routes >= 257 || ct >= 32) && self.humming_prefill_bm64_ok {
                    64
                } else {
                    16
                };
                let compact_cap = if ct_routes <= 4096 {
                    ct_routes
                } else {
                    ((ct_routes / self.ep) * 2 + num_local * ct_bm + 256).min(ct_routes)
                };
                let max_padded = compact_cap + num_local * ct_bm;
                let max_blocks = max_padded.div_ceil(ct_bm);

                let mlp_in_ptr = (d_block_in.as_ptr() as *const u8)
                    .add(chunk_start * QWEN4_HIDDEN_SIZE * 2)
                    as *const c_void;
                let local_mlp_ptr = (d_local_mlp_out.as_mut_ptr() as *mut u8)
                    .add(chunk_start * QWEN4_HIDDEN_SIZE * 2)
                    as *mut c_void;

                // Router logits + shared gate (1 fused GEMV on `ct == 1`!).
                let t_moe_r = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                let (d_router_ptr, d_shared_gate_ptr) = if ct == 1 {
                    let d_rs = self.arena.alloc(257 * 2)?;
                    linear_f16_nt(
                        cublas,
                        &self.aot,
                        &self.stream,
                        1,
                        257,
                        QWEN4_HIDDEN_SIZE,
                        mlp_in_ptr,
                        moe.router_and_shared_gate.as_ptr(),
                        d_rs.as_mut_ptr(),
                    )?;
                    let base = d_rs.as_ptr() as *const u8;
                    (base as *const c_void, base.add(256 * 2) as *const c_void)
                } else {
                    let d_r = self.arena.alloc(ct * 256 * 2)?;
                    let d_sg = self.arena.alloc(ct * 2)?;
                    let w_base = moe.router_and_shared_gate.as_ptr() as *const u8;
                    linear_f16_nt(
                        cublas,
                        &self.aot,
                        &self.stream,
                        ct,
                        256,
                        QWEN4_HIDDEN_SIZE,
                        mlp_in_ptr,
                        w_base as *const c_void,
                        d_r.as_mut_ptr(),
                    )?;
                    linear_f16_nt(
                        cublas,
                        &self.aot,
                        &self.stream,
                        ct,
                        1,
                        QWEN4_HIDDEN_SIZE,
                        mlp_in_ptr,
                        w_base.add(256 * QWEN4_HIDDEN_SIZE * 2) as *const c_void,
                        d_sg.as_mut_ptr(),
                    )?;
                    (d_r.as_ptr(), d_sg.as_ptr())
                };

                let d_topk_weights = self.arena.alloc_typed::<f32>(ct_routes)?;
                let d_topk_ids = self.arena.alloc_typed::<i32>(ct_routes)?;
                let d_sorted_ids = self.arena.alloc_typed::<u32>(max_padded)?;
                let d_expert_ids = self.arena.alloc_typed::<u32>(max_blocks)?;
                let d_num_padded = self.arena.alloc_typed::<u32>(1)?;
                let d_num_local_routes = self.arena.alloc_typed::<u32>(1)?;
                let d_token_compact_slots = self.arena.alloc_typed::<i32>(ct_routes)?;
                let d_compact_src_tokens = self.arena.alloc_typed::<i32>(compact_cap)?;
                let d_compact_weights = self.arena.alloc_typed::<f32>(compact_cap)?;
                let align_ws_ptr = if ct_routes > 2048 {
                    self.arena.alloc_typed::<u32>(3 * num_local)?.as_mut_ptr() as *mut u32
                } else {
                    std::ptr::null_mut()
                };

                let d_act = self.arena.alloc(compact_cap * local_inter * 2)?;
                let d_shared_gu = self.arena.alloc(ct * (2 * shared_inter) * 2)?;
                let d_shared_act = self.arena.alloc(ct * shared_inter * 2)?;
                let d_shared_out = self.arena.alloc(ct * QWEN4_HIDDEN_SIZE * 2)?;

                let topk_args = Sm75TopkSoftmaxArgs {
                    gating_output: d_router_ptr,
                    topk_weights: d_topk_weights.as_mut_ptr() as *mut f32,
                    topk_ids: d_topk_ids.as_mut_ptr(),
                    num_tokens: ct as i64,
                    num_experts: 256,
                    top_k: top_k as i32,
                    k_train: 8,
                    gate_dtype: Sm75DType::F16 as i32,
                    id_dtype: Sm75DType::I32 as i32,
                    alpha_max,
                };
                self.aot
                    .topk_softmax_token_alpha(&topk_args, self.stream.raw())?;

                let use_weighted_compact_scatter = !use_skinny_nvfp4
                    && !use_skinny_int8
                    && self.aot.has_moe_scatter_add_weighted_compact_fp16()
                    && matches!(
                        &moe.routed,
                        MoeRoutedExperts::Int8Group128 {
                            w2_qweight: Some(_),
                            w2_scale: Some(_),
                            fallback_w2_fp16,
                            ..
                        } if fallback_w2_fp16.is_empty()
                    );
                if use_skinny_int8 {
                    // Fill unused tail rows `cid >= num_local_routes` with sentinel `-1` so
                    // `skinny_moe_int8_g128_w8a16` skips them immediately (zero DRAM read, zero NaN, graph-safe).
                    self.runtime.memcpy_d2d_async(
                        d_expert_ids.as_mut_ptr(),
                        self.d_neg_one_i32.as_ptr(),
                        compact_cap * 4,
                        &self.stream,
                    )?;
                }
                if use_skinny_int8 || use_weighted_compact_scatter {
                    // Zero `d_compact_weights` so any unused compact row `cid >= num_local_routes`
                    // has weight `0.0f` and is skipped safely by weighted scatter-add (100% graph safe).
                    self.runtime.memset_zero_async(
                        d_compact_weights.as_mut_ptr(),
                        compact_cap * 4,
                        &self.stream,
                    )?;
                }

                self.aot.moe_align_ep_compact(
                    d_topk_ids.as_ptr() as *const i32,
                    d_topk_weights.as_ptr() as *const f32,
                    d_sorted_ids.as_mut_ptr() as *mut u32,
                    d_expert_ids.as_mut_ptr() as *mut u32,
                    d_num_padded.as_mut_ptr() as *mut u32,
                    d_num_local_routes.as_mut_ptr() as *mut u32,
                    d_token_compact_slots.as_mut_ptr() as *mut i32,
                    d_compact_src_tokens.as_mut_ptr() as *mut i32,
                    d_compact_weights.as_mut_ptr() as *mut f32,
                    align_ws_ptr,
                    ct as i32,
                    top_k as i32,
                    expert_start as i32,
                    num_local as i32,
                    ct_bm as i32,
                    compact_cap as i32,
                    self.stream.raw(),
                )?;

                if use_skinny_nvfp4 {
                    // W2 `§11r` Skinny NVFP4 MoE (`M <= 8`): eliminates Humming `bm=16` padding
                    // AND 4 launches/layer (`gather`, `w13`, `silu_mul`, `scatter_add`)!
                    if let MoeRoutedExperts::Nvfp4 {
                        w13_scale2,
                        w2_scale2,
                        w13_vec4: Some(w13_v4),
                        w13_scale_vec4: Some(w13_sv4),
                        w2_vec4: Some(w2_v4),
                        w2_scale_vec4: Some(w2_sv4),
                        ..
                    } = &moe.routed
                    {
                        self.aot.skinny_moe_nvfp4_w13_swiglu(
                            mlp_in_ptr,
                            w13_v4.as_ptr(),
                            w13_sv4.as_ptr(),
                            w13_scale2.as_ptr() as *const f32,
                            d_sorted_ids.as_ptr() as *const u32,
                            d_expert_ids.as_ptr() as *const u32,
                            d_num_padded.as_ptr() as *const u32,
                            d_compact_src_tokens.as_ptr() as *const i32,
                            d_act.as_mut_ptr(),
                            max_blocks as i32,
                            ct_bm as i32,
                            compact_cap as i32,
                            num_local as i32,
                            local_inter as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            self.stream.raw(),
                        )?;
                        prof_end_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                            t_moe_r,
                            PROF_MOE_ROUTED,
                        )?;

                        let t_moe_s = prof_begin_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                        )?;
                        dispatch_dense_linear(
                            &self.aot,
                            cublas,
                            &self.stream,
                            &mut self.arena,
                            &self.int8_act_scratch,
                            self.num_sms,
                            self.decode_w8a8,
                            humming_locks,
                            ct,
                            2 * shared_inter,
                            QWEN4_HIDDEN_SIZE,
                            mlp_in_ptr,
                            &moe.shared_w13,
                            d_shared_gu.as_mut_ptr(),
                        )?;
                        if let DenseLinearWeight::Int8W8A8(w2_flat) = &moe.shared_w2 {
                            let use_fused_silu_i8 = (shared_inter % INT8_GROUP_SIZE) == 0
                                && (ct > 8
                                    || self.decode_w8a8
                                    || can_use_transposed_tc_int8_m2_8_for_mode(
                                        &self.aot,
                                        ct,
                                        QWEN4_HIDDEN_SIZE,
                                        shared_inter,
                                        w2_flat.bs_is_humming_layout,
                                        self.decode_w8a8,
                                    ));
                            if use_fused_silu_i8 {
                                let (q_ptr, s_ptr, act_mark) = acquire_int8_act_ptrs(
                                    &self.int8_act_scratch,
                                    &mut self.arena,
                                    ct,
                                    shared_inter,
                                )?;
                                let w2_res = (|| -> Result<()> {
                                    self.aot.silu_mul_to_int8_g128(
                                        d_shared_gu.as_ptr(),
                                        q_ptr,
                                        s_ptr,
                                        ct as i32,
                                        shared_inter as i32,
                                        self.stream.raw(),
                                    )?;
                                    dispatch_w8a8_int8_weight(
                                        &self.aot,
                                        &self.stream,
                                        self.num_sms,
                                        sk_locks_for_m(humming_locks, ct),
                                        ct,
                                        QWEN4_HIDDEN_SIZE,
                                        shared_inter,
                                        q_ptr as *const i8,
                                        s_ptr as *const f32,
                                        w2_flat,
                                        d_shared_out.as_mut_ptr(),
                                    )
                                })();
                                if let Some(m_ck) = act_mark {
                                    self.arena.restore(m_ck);
                                }
                                w2_res?;
                            } else {
                                self.aot.silu_and_mul_fp16(
                                    d_shared_gu.as_ptr(),
                                    d_shared_act.as_mut_ptr(),
                                    ct as i64,
                                    shared_inter as i32,
                                    self.stream.raw(),
                                )?;
                                dispatch_dense_linear(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    &self.int8_act_scratch,
                                    self.num_sms,
                                    self.decode_w8a8,
                                    humming_locks,
                                    ct,
                                    QWEN4_HIDDEN_SIZE,
                                    shared_inter,
                                    d_shared_act.as_ptr(),
                                    &moe.shared_w2,
                                    d_shared_out.as_mut_ptr(),
                                )?;
                            }
                        } else {
                            self.aot.silu_and_mul_fp16(
                                d_shared_gu.as_ptr(),
                                d_shared_act.as_mut_ptr(),
                                ct as i64,
                                shared_inter as i32,
                                self.stream.raw(),
                            )?;
                            dispatch_dense_linear(
                                &self.aot,
                                cublas,
                                &self.stream,
                                &mut self.arena,
                                &self.int8_act_scratch,
                                self.num_sms,
                                self.decode_w8a8,
                                humming_locks,
                                ct,
                                QWEN4_HIDDEN_SIZE,
                                shared_inter,
                                d_shared_act.as_ptr(),
                                &moe.shared_w2,
                                d_shared_out.as_mut_ptr(),
                            )?;
                        }

                        self.aot.skinny_moe_nvfp4_w2_shared_reduce(
                            d_act.as_ptr(),
                            w2_v4.as_ptr(),
                            w2_sv4.as_ptr(),
                            w2_scale2.as_ptr() as *const f32,
                            d_sorted_ids.as_ptr() as *const u32,
                            d_expert_ids.as_ptr() as *const u32,
                            d_num_padded.as_ptr() as *const u32,
                            d_compact_src_tokens.as_ptr() as *const i32,
                            d_compact_weights.as_ptr() as *const f32,
                            d_shared_out.as_ptr(),
                            d_shared_gate_ptr,
                            local_mlp_ptr,
                            ct as i32,
                            top_k as i32,
                            max_blocks as i32,
                            ct_bm as i32,
                            compact_cap as i32,
                            num_local as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            local_inter as i32,
                            self.stream.raw(),
                        )?;
                        prof_end_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                            t_moe_s,
                            PROF_MOE_SHARED,
                        )?;
                    }
                    self.arena.restore(cmark);
                    chunk_start += ct;
                    continue;
                }

                let d_a_compact = self.arena.alloc(compact_cap * QWEN4_HIDDEN_SIZE * 2)?;
                let d_w13_out = self.arena.alloc(compact_cap * (2 * local_inter) * 2)?;
                let d_w2_out = self.arena.alloc(compact_cap * QWEN4_HIDDEN_SIZE * 2)?;

                self.aot.moe_gather_compact_fp16(
                    mlp_in_ptr,
                    d_compact_src_tokens.as_ptr() as *const i32,
                    d_num_local_routes.as_ptr() as *const u32,
                    d_a_compact.as_mut_ptr(),
                    compact_cap as i32,
                    QWEN4_HIDDEN_SIZE as i32,
                    self.stream.raw(),
                )?;

                match &moe.routed {
                    MoeRoutedExperts::Nvfp4 {
                        w13_repacked,
                        w13_scale,
                        w13_scale2,
                        w2_repacked,
                        w2_scale,
                        w2_scale2,
                        ..
                    } => {
                        // R1A-5A: Keep Humming SM75 AOT NVFP4 w13 Stream-K (`sk=1`) strictly for decode
                        // (`ct <= 16`) so `ct=54..127` prefill uses deterministic `sk=0` (no unzeroed-arena error).
                        let w13_args = Sm75HummingGemmArgs {
                            a: d_a_compact.as_ptr(),
                            b: w13_repacked.as_ptr(),
                            c: d_w13_out.as_mut_ptr(),
                            bs: w13_scale.as_ptr(),
                            bs2: w13_scale2.as_ptr(),
                            sorted_ids: d_sorted_ids.as_ptr() as *const u32,
                            expert_ids: d_expert_ids.as_ptr() as *const u32,
                            num_tokens_padded: d_num_padded.as_ptr() as *const u32,
                            expert_layout: std::ptr::null(),
                            routed_scale: std::ptr::null(),
                            locks: self.humming_locks.raw_mut_ptr() as *mut i32,
                            shape_m: compact_cap as u32,
                            shape_n: (2 * local_inter) as u32,
                            shape_k: QWEN4_HIDDEN_SIZE as u32,
                            num_experts: num_local as u32,
                            top_k: 1,
                            num_sms: self.num_sms,
                            gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                            weight_dtype: Sm75HummingWeightDType::Nvfp4E2M1 as i32,
                            use_routed_scale: 0,
                            use_stream_k: if ct <= 16 { 1 } else { 0 },
                        };
                        self.aot
                            .humming_gemm_bm(&w13_args, ct_bm as u32, self.stream.raw())?;

                        self.aot.silu_and_mul_compact_fp16(
                            d_w13_out.as_ptr(),
                            d_act.as_mut_ptr(),
                            d_num_local_routes.as_ptr() as *const u32,
                            compact_cap as i32,
                            local_inter as i32,
                            self.stream.raw(),
                        )?;

                        // Deterministic Humming SM75 AOT NVFP4 w2 (`routed_scale = compact_weights`, `use_stream_k = 0`).
                        let w2_args = Sm75HummingGemmArgs {
                            a: d_act.as_ptr(),
                            b: w2_repacked.as_ptr(),
                            c: d_w2_out.as_mut_ptr(),
                            bs: w2_scale.as_ptr(),
                            bs2: w2_scale2.as_ptr(),
                            sorted_ids: d_sorted_ids.as_ptr() as *const u32,
                            expert_ids: d_expert_ids.as_ptr() as *const u32,
                            num_tokens_padded: d_num_padded.as_ptr() as *const u32,
                            expert_layout: std::ptr::null(),
                            routed_scale: d_compact_weights.as_ptr(),
                            locks: self.humming_locks.raw_mut_ptr() as *mut i32,
                            shape_m: compact_cap as u32,
                            shape_n: QWEN4_HIDDEN_SIZE as u32,
                            shape_k: local_inter as u32,
                            num_experts: num_local as u32,
                            top_k: 1,
                            num_sms: self.num_sms,
                            gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                            weight_dtype: Sm75HummingWeightDType::Nvfp4E2M1 as i32,
                            use_routed_scale: 1,
                            use_stream_k: 0,
                        };
                        self.aot
                            .humming_gemm_bm(&w2_args, ct_bm as u32, self.stream.raw())?;
                    }
                    MoeRoutedExperts::Int8Group128 {
                        w13_qweight,
                        w13_scale,
                        w13_bs_humming: _,
                        w2_qweight,
                        w2_scale,
                        w2_bs_humming: _,
                        fallback_w13_fp16,
                        fallback_w2_fp16,
                        w2_fp16_only,
                    } => {
                        if use_skinny_int8 {
                            // F02 Skinny MoE INT8 W8A16 (`ct <= 8`): ZERO activation quantization,
                            // fused routed scale on `w2` directly into `d_w2_out` (ZERO `d_w2_raw` / `hc_pre_mix`).
                            let (w2_q, w2_s) = (
                                w2_qweight.as_ref().unwrap(),
                                w2_scale.as_ref().unwrap(),
                            );
                            self.aot.skinny_moe_int8_g128_w8a16(
                                d_a_compact.as_ptr(),
                                w13_qweight.as_ptr(),
                                w13_scale.as_ptr(),
                                d_expert_ids.as_ptr() as *const i32,
                                std::ptr::null(),
                                d_w13_out.as_mut_ptr(),
                                compact_cap as i32,
                                (2 * local_inter) as i32,
                                QWEN4_HIDDEN_SIZE as i32,
                                num_local as i32,
                                self.stream.raw(),
                            )?;
                            self.aot.silu_and_mul_compact_fp16(
                                d_w13_out.as_ptr(),
                                d_act.as_mut_ptr(),
                                d_num_local_routes.as_ptr() as *const u32,
                                compact_cap as i32,
                                local_inter as i32,
                                self.stream.raw(),
                            )?;
                            self.aot.skinny_moe_int8_g128_w8a16(
                                d_act.as_ptr(),
                                w2_q.as_ptr(),
                                w2_s.as_ptr(),
                                d_expert_ids.as_ptr() as *const i32,
                                d_compact_weights.as_ptr() as *const f32,
                                d_w2_out.as_mut_ptr(),
                                compact_cap as i32,
                                QWEN4_HIDDEN_SIZE as i32,
                                local_inter as i32,
                                num_local as i32,
                                self.stream.raw(),
                            )?;
                        } else {
                            // Qwen4-35B-A3B-FP8: Humming `m8n8k16` MoE Indexed `W8A8` (`gemm_kind = 1`)
                            // with F02 `sk=1` on `w13` (`compact_cap <= 256`), fused `silu_mul_to_int8_g128`,
                            // and fused `moe_scatter_add_weighted_compact_fp16` (eliminating `d_w2_raw` + `hc_pre_mix`).
                            let i8_mark = self.arena.checkpoint();
                            let d_a_q = self.arena.alloc((compact_cap * QWEN4_HIDDEN_SIZE).max(16))?;
                            let d_a_s = self.arena.alloc_typed::<f32>(
                                (compact_cap * (QWEN4_HIDDEN_SIZE / INT8_GROUP_SIZE)).max(1),
                            )?;
                            self.aot.quantize_dynamic_group128_fp16_to_int8(
                                d_a_compact.as_ptr(),
                                d_a_q.as_mut_ptr() as *mut i8,
                                d_a_s.as_mut_ptr() as *mut f32,
                                compact_cap as i32,
                                QWEN4_HIDDEN_SIZE as i32,
                                self.stream.raw(),
                            )?;

                            let try_w13_sk = compact_cap <= 256 && !humming_locks.is_null();
                            let mut w13_i8_args = Sm75HummingInt8GemmArgs {
                                a: d_a_q.as_ptr() as *const i8,
                                as_: d_a_s.as_ptr() as *const f32,
                                b: w13_qweight.as_ptr() as *const i8,
                                c: d_w13_out.as_mut_ptr(),
                                bs: w13_scale.as_ptr() as *const f32,
                                sorted_ids: d_sorted_ids.as_ptr() as *const u32,
                                expert_ids: d_expert_ids.as_ptr() as *const u32,
                                num_tokens_padded: d_num_padded.as_ptr() as *const u32,
                                expert_layout: std::ptr::null(),
                                routed_scale: std::ptr::null(),
                                locks: if try_w13_sk {
                                    humming_locks
                                } else {
                                    std::ptr::null_mut()
                                },
                                shape_m: compact_cap as u32,
                                shape_n: (2 * local_inter) as u32,
                                shape_k: QWEN4_HIDDEN_SIZE as u32,
                                num_experts: num_local as u32,
                                top_k: 1,
                                num_sms: self.num_sms,
                                gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                                use_routed_scale: 0,
                                use_stream_k: i32::from(try_w13_sk),
                                preferred_block_m: ct_bm as u32,
                            };
                            match self
                                .aot
                                .humming_gemm_int8_group128(&w13_i8_args, self.stream.raw())
                            {
                                Ok(()) => {}
                                Err(Sm75Error::AotKernel {
                                    status: SM75_ERR_UNSUPPORTED,
                                    ..
                                }) if try_w13_sk => {
                                    w13_i8_args.use_stream_k = 0;
                                    w13_i8_args.locks = std::ptr::null_mut();
                                    self.aot.humming_gemm_int8_group128(
                                        &w13_i8_args,
                                        self.stream.raw(),
                                    )?;
                                }
                                Err(err) => return Err(err),
                            }

                            // Optional exact FP16 overwrite for any w13 expert that failed SQNR gate.
                            let mut host_route_map: Option<(Vec<i32>, Vec<i32>, Vec<f32>)> = None;
                            if !fallback_w13_fp16.is_empty()
                                || !fallback_w2_fp16.is_empty()
                                || w2_fp16_only.is_some()
                            {
                                let mut h_ids = vec![0i32; ct_routes];
                                let mut h_cslots = vec![-1i32; ct_routes];
                                let mut h_cweights = vec![0.0f32; compact_cap];
                                self.runtime.memcpy_d2h_async(
                                    bytemuck::cast_slice_mut(&mut h_ids),
                                    d_topk_ids.as_ptr(),
                                    &self.stream,
                                )?;
                                self.runtime.memcpy_d2h_async(
                                    bytemuck::cast_slice_mut(&mut h_cslots),
                                    d_token_compact_slots.as_ptr(),
                                    &self.stream,
                                )?;
                                self.runtime.memcpy_d2h_async(
                                    bytemuck::cast_slice_mut(&mut h_cweights),
                                    d_compact_weights.as_ptr(),
                                    &self.stream,
                                )?;
                                self.stream.synchronize()?;
                                host_route_map = Some((h_ids, h_cslots, h_cweights));
                            }

                            if let Some((ref h_ids, ref h_cslots, _)) = host_route_map {
                                for &(fb_local_e, ref fb_w13_buf) in fallback_w13_fp16 {
                                    let target_global = (expert_start + fb_local_e) as i32;
                                    for r in 0..ct_routes {
                                        let cslot = h_cslots[r];
                                        if h_ids[r] == target_global
                                            && cslot >= 0
                                            && (cslot as usize) < compact_cap
                                        {
                                            let row = cslot as usize;
                                            let a_row = (d_a_compact.as_ptr() as *const u8)
                                                .add(row * QWEN4_HIDDEN_SIZE * 2)
                                                as *const c_void;
                                            let c_row = (d_w13_out.as_mut_ptr() as *mut u8)
                                                .add(row * (2 * local_inter) * 2)
                                                as *mut c_void;
                                            linear_f16_nt(
                                                cublas,
                                                &self.aot,
                                                &self.stream,
                                                1,
                                                2 * local_inter,
                                                QWEN4_HIDDEN_SIZE,
                                                a_row,
                                                fb_w13_buf.as_ptr(),
                                                c_row,
                                            )?;
                                        }
                                    }
                                }
                            }

                            let use_fused_silu_int8 = w2_qweight.is_some()
                                && w2_scale.is_some()
                                && fallback_w2_fp16.is_empty()
                                && (local_inter % INT8_GROUP_SIZE) == 0;

                            if !use_fused_silu_int8 {
                                self.aot.silu_and_mul_compact_fp16(
                                    d_w13_out.as_ptr(),
                                    d_act.as_mut_ptr(),
                                    d_num_local_routes.as_ptr() as *const u32,
                                    compact_cap as i32,
                                    local_inter as i32,
                                    self.stream.raw(),
                                )?;
                            }

                            if let (Some(ref w2_q), Some(ref w2_s)) = (w2_qweight, w2_scale) {
                                let d_act_q = self.arena.alloc((compact_cap * local_inter).max(16))?;
                                let d_act_s = self.arena.alloc_typed::<f32>(
                                    (compact_cap * (local_inter / INT8_GROUP_SIZE)).max(1),
                                )?;
                                if use_fused_silu_int8 {
                                    // F02: Single fused kernel `[gate | up]` -> INT8 Group128 `(d_act_q, d_act_s)`.
                                    self.aot.silu_mul_to_int8_g128(
                                        d_w13_out.as_ptr(),
                                        d_act_q.as_mut_ptr() as *mut i8,
                                        d_act_s.as_mut_ptr() as *mut f32,
                                        compact_cap as i32,
                                        local_inter as i32,
                                        self.stream.raw(),
                                    )?;
                                } else {
                                    self.aot.quantize_dynamic_group128_fp16_to_int8(
                                        d_act.as_ptr(),
                                        d_act_q.as_mut_ptr() as *mut i8,
                                        d_act_s.as_mut_ptr() as *mut f32,
                                        compact_cap as i32,
                                        local_inter as i32,
                                        self.stream.raw(),
                                    )?;
                                }

                                if use_weighted_compact_scatter {
                                    // F02: Write unweighted `w2` directly into `d_w2_out` (NO `d_w2_raw`,
                                    // NO `hc_pre_mix_fp16`); `moe_scatter_add_weighted_compact_fp16` applies
                                    // `d_compact_weights` exactly 1x during final scatter-add!
                                    let w2_i8_args = Sm75HummingInt8GemmArgs {
                                        a: d_act_q.as_ptr() as *const i8,
                                        as_: d_act_s.as_ptr() as *const f32,
                                        b: w2_q.as_ptr() as *const i8,
                                        c: d_w2_out.as_mut_ptr(),
                                        bs: w2_s.as_ptr() as *const f32,
                                        sorted_ids: d_sorted_ids.as_ptr() as *const u32,
                                        expert_ids: d_expert_ids.as_ptr() as *const u32,
                                        num_tokens_padded: d_num_padded.as_ptr() as *const u32,
                                        expert_layout: std::ptr::null(),
                                        routed_scale: std::ptr::null(),
                                        locks: std::ptr::null_mut(),
                                        shape_m: compact_cap as u32,
                                        shape_n: QWEN4_HIDDEN_SIZE as u32,
                                        shape_k: local_inter as u32,
                                        num_experts: num_local as u32,
                                        top_k: 1,
                                        num_sms: self.num_sms,
                                        gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                                        use_routed_scale: 0,
                                        use_stream_k: 0,
                                        preferred_block_m: ct_bm as u32,
                                    };
                                    self.aot
                                        .humming_gemm_int8_group128(&w2_i8_args, self.stream.raw())?;
                                } else {
                                    let d_w2_raw =
                                        self.arena.alloc(compact_cap * QWEN4_HIDDEN_SIZE * 2)?;
                                    let w2_i8_args = Sm75HummingInt8GemmArgs {
                                        a: d_act_q.as_ptr() as *const i8,
                                        as_: d_act_s.as_ptr() as *const f32,
                                        b: w2_q.as_ptr() as *const i8,
                                        c: d_w2_raw.as_mut_ptr(),
                                        bs: w2_s.as_ptr() as *const f32,
                                        sorted_ids: d_sorted_ids.as_ptr() as *const u32,
                                        expert_ids: d_expert_ids.as_ptr() as *const u32,
                                        num_tokens_padded: d_num_padded.as_ptr() as *const u32,
                                        expert_layout: std::ptr::null(),
                                        routed_scale: std::ptr::null(),
                                        locks: std::ptr::null_mut(),
                                        shape_m: compact_cap as u32,
                                        shape_n: QWEN4_HIDDEN_SIZE as u32,
                                        shape_k: local_inter as u32,
                                        num_experts: num_local as u32,
                                        top_k: 1,
                                        num_sms: self.num_sms,
                                        gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                                        use_routed_scale: 0,
                                        use_stream_k: 0,
                                        preferred_block_m: ct_bm as u32,
                                    };
                                    self.aot
                                        .humming_gemm_int8_group128(&w2_i8_args, self.stream.raw())?;

                                    // Apply routing weights EXACTLY ONCE (1x) in FP32 (`d_w2_raw -> d_w2_out`)
                                    // before `moe_scatter_add_compact_fp16` (which sums unweighted rows).
                                    self.aot.hc_pre_mix_fp16(
                                        d_w2_raw.as_ptr(),
                                        d_compact_weights.as_ptr() as *const f32,
                                        std::ptr::null(),
                                        d_w2_out.as_mut_ptr(),
                                        compact_cap as i64,
                                        QWEN4_HIDDEN_SIZE as i32,
                                        1,
                                        self.stream.raw(),
                                    )?;

                                    // Per-expert SQNR FP16 fallback overwrites `d_w2_out[row]` directly
                                    // (`beta = 0.0`, `alpha = h_cweights[row]`) -> exact 1x scaling, 0x double-scaling.
                                    if let Some((ref h_ids, ref h_cslots, ref h_cweights)) =
                                        host_route_map
                                    {
                                        for &(fb_local_e, ref fb_w2_buf) in fallback_w2_fp16 {
                                            let target_global = (expert_start + fb_local_e) as i32;
                                            for r in 0..ct_routes {
                                                let cslot = h_cslots[r];
                                                if h_ids[r] == target_global
                                                    && cslot >= 0
                                                    && (cslot as usize) < compact_cap
                                                {
                                                    let row = cslot as usize;
                                                    let alpha = h_cweights[row];
                                                    let a_row = (d_act.as_ptr() as *const u8)
                                                        .add(row * local_inter * 2)
                                                        as *const c_void;
                                                    let c_row = (d_w2_out.as_mut_ptr() as *mut u8)
                                                        .add(row * QWEN4_HIDDEN_SIZE * 2)
                                                        as *mut c_void;
                                                    cublas.gemm_f16_row_major_nt(
                                                        1,
                                                        QWEN4_HIDDEN_SIZE as i32,
                                                        local_inter as i32,
                                                        alpha,
                                                        a_row,
                                                        fb_w2_buf.as_ptr(),
                                                        0.0,
                                                        c_row,
                                                    )?;
                                                }
                                            }
                                        }
                                    }
                                }
                            } else if let (
                                Some(ref w2_all_fp16),
                                Some((ref h_ids, ref h_cslots, ref h_cweights)),
                            ) = (w2_fp16_only, &host_route_map)
                            {
                                let one_e_bytes = QWEN4_HIDDEN_SIZE * local_inter * 2;
                                for r in 0..ct_routes {
                                    let cslot = h_cslots[r];
                                    let gid = h_ids[r];
                                    if cslot >= 0
                                        && (cslot as usize) < compact_cap
                                        && gid >= expert_start as i32
                                        && gid < (expert_start + num_local) as i32
                                    {
                                        let row = cslot as usize;
                                        let local_e = (gid as usize) - expert_start;
                                        let alpha = h_cweights[row];
                                        let a_row = (d_act.as_ptr() as *const u8)
                                            .add(row * local_inter * 2)
                                            as *const c_void;
                                        let w_row = (w2_all_fp16.as_ptr() as *const u8)
                                            .add(local_e * one_e_bytes)
                                            as *const c_void;
                                        let c_row = (d_w2_out.as_mut_ptr() as *mut u8)
                                            .add(row * QWEN4_HIDDEN_SIZE * 2)
                                            as *mut c_void;
                                        cublas.gemm_f16_row_major_nt(
                                            1,
                                            QWEN4_HIDDEN_SIZE as i32,
                                            local_inter as i32,
                                            alpha,
                                            a_row,
                                            w_row,
                                            0.0,
                                            c_row,
                                        )?;
                                    }
                                }
                            }
                            self.arena.restore(i8_mark);
                        }
                    }
                }
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_moe_r, PROF_MOE_ROUTED)?;

                // TP-sharded Shared Expert (`shared_w13` with `sk=1` on Prefill / zero-act-quant W8A16 on Decode
                // -> fused `silu_mul_to_int8_g128` on Prefill or `silu_and_mul_fp16` + W8A16 on Decode -> `shared_w2`).
                let t_moe_s = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                dispatch_dense_linear(
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    &self.int8_act_scratch,
                    self.num_sms,
                    self.decode_w8a8,
                    humming_locks,
                    ct,
                    2 * shared_inter,
                    QWEN4_HIDDEN_SIZE,
                    mlp_in_ptr,
                    &moe.shared_w13,
                    d_shared_gu.as_mut_ptr(),
                )?;
                if let DenseLinearWeight::Int8W8A8(w2_flat) = &moe.shared_w2 {
                    let use_fused_silu_i8 = (shared_inter % INT8_GROUP_SIZE) == 0
                        && (ct > 8
                            || self.decode_w8a8
                            || can_use_transposed_tc_int8_m2_8_for_mode(
                                &self.aot,
                                ct,
                                QWEN4_HIDDEN_SIZE,
                                shared_inter,
                                w2_flat.bs_is_humming_layout,
                                self.decode_w8a8,
                            ));
                    if use_fused_silu_i8 {
                        let chunk_m =
                            int8_scratch_chunk_rows(self.int8_act_scratch.cap_elems, shared_inter);
                        if chunk_m > 0 {
                            let q_ptr = self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8;
                            let s_ptr = self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32;
                            let mut m_off = 0usize;
                            while m_off < ct {
                                let cm = (ct - m_off).min(chunk_m);
                                let gu_chunk = (d_shared_gu.as_ptr() as *const u8)
                                    .add(m_off * (2 * shared_inter) * 2)
                                    as *const c_void;
                                let out_chunk = (d_shared_out.as_mut_ptr() as *mut u8)
                                    .add(m_off * QWEN4_HIDDEN_SIZE * 2)
                                    as *mut c_void;
                                self.aot.silu_mul_to_int8_g128(
                                    gu_chunk,
                                    q_ptr,
                                    s_ptr,
                                    cm as i32,
                                    shared_inter as i32,
                                    self.stream.raw(),
                                )?;
                                dispatch_w8a8_int8_weight(
                                    &self.aot,
                                    &self.stream,
                                    self.num_sms,
                                    sk_locks_for_m(humming_locks, cm),
                                    cm,
                                    QWEN4_HIDDEN_SIZE,
                                    shared_inter,
                                    q_ptr as *const i8,
                                    s_ptr as *const f32,
                                    w2_flat,
                                    out_chunk,
                                )?;
                                m_off += cm;
                            }
                        } else {
                            let (q_ptr, s_ptr, act_mark) = acquire_int8_act_ptrs(
                                &self.int8_act_scratch,
                                &mut self.arena,
                                ct,
                                shared_inter,
                            )?;
                            let w2_res = (|| -> Result<()> {
                                self.aot.silu_mul_to_int8_g128(
                                    d_shared_gu.as_ptr(),
                                    q_ptr,
                                    s_ptr,
                                    ct as i32,
                                    shared_inter as i32,
                                    self.stream.raw(),
                                )?;
                                dispatch_w8a8_int8_weight(
                                    &self.aot,
                                    &self.stream,
                                    self.num_sms,
                                    sk_locks_for_m(humming_locks, ct),
                                    ct,
                                    QWEN4_HIDDEN_SIZE,
                                    shared_inter,
                                    q_ptr as *const i8,
                                    s_ptr as *const f32,
                                    w2_flat,
                                    d_shared_out.as_mut_ptr(),
                                )
                            })();
                            if let Some(m_ck) = act_mark {
                                self.arena.restore(m_ck);
                            }
                            w2_res?;
                        }
                    } else {
                        self.aot.silu_and_mul_fp16(
                            d_shared_gu.as_ptr(),
                            d_shared_act.as_mut_ptr(),
                            ct as i64,
                            shared_inter as i32,
                            self.stream.raw(),
                        )?;
                        dispatch_dense_linear(
                            &self.aot,
                            cublas,
                            &self.stream,
                            &mut self.arena,
                            &self.int8_act_scratch,
                            self.num_sms,
                            self.decode_w8a8,
                            humming_locks,
                            ct,
                            QWEN4_HIDDEN_SIZE,
                            shared_inter,
                            d_shared_act.as_ptr(),
                            &moe.shared_w2,
                            d_shared_out.as_mut_ptr(),
                        )?;
                    }
                } else {
                    self.aot.silu_and_mul_fp16(
                        d_shared_gu.as_ptr(),
                        d_shared_act.as_mut_ptr(),
                        ct as i64,
                        shared_inter as i32,
                        self.stream.raw(),
                    )?;
                    dispatch_dense_linear(
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        humming_locks,
                        ct,
                        QWEN4_HIDDEN_SIZE,
                        shared_inter,
                        d_shared_act.as_ptr(),
                        &moe.shared_w2,
                        d_shared_out.as_mut_ptr(),
                    )?;
                }

                if use_weighted_compact_scatter {
                    // F02: Write `sigmoid(shared_gate) * shared_out` into `local_mlp_ptr` (num_local_experts=0),
                    // then fuse weighted scatter-add directly from unweighted `d_w2_out` (0 `hc_pre_mix`!).
                    self.aot.moe_scatter_add_shared_fp16(
                        d_shared_out.as_ptr(),
                        d_topk_ids.as_ptr() as *const i32,
                        d_shared_out.as_ptr(),
                        d_shared_gate_ptr,
                        local_mlp_ptr,
                        ct as i64,
                        1,
                        QWEN4_HIDDEN_SIZE as i32,
                        0,
                        0,
                        self.stream.raw(),
                    )?;
                    self.aot.moe_scatter_add_weighted_compact_fp16(
                        d_w2_out.as_ptr(),
                        d_compact_weights.as_ptr() as *const f32,
                        d_compact_src_tokens.as_ptr() as *const i32,
                        local_mlp_ptr,
                        compact_cap as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        self.stream.raw(),
                    )?;
                } else {
                    self.aot.moe_scatter_add_compact_fp16(
                        d_w2_out.as_ptr(),
                        d_token_compact_slots.as_ptr() as *const i32,
                        d_shared_out.as_ptr(),
                        d_shared_gate_ptr,
                        local_mlp_ptr,
                        ct as i64,
                        top_k as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        self.stream.raw(),
                    )?;
                }
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_moe_s, PROF_MOE_SHARED)?;

                self.arena.restore(cmark);
                chunk_start += ct;
            }

            // Defer AllReduce / ReduceScatter into next layer's `attn_hc` (or `final_hc_mixer`)!
            pending_unreduced = Some(d_local_mlp_out.as_ptr());

            if dump_on && (layer_idx == 0 || layer_idx == 3 || layer_idx == 39) {
                let tag = match layer_idx {
                    0 => "layer0",
                    3 => "layer3",
                    _ => "layer39",
                };
                self.dump_hidden_stats(
                    tag,
                    d_block_in.as_ptr(),
                    dump_last_tok,
                    QWEN4_HIDDEN_SIZE,
                    total_tokens,
                )?;
            }
        }

        // Split-Verify L0 exit: persist Layer 0 handoff state into fixed `DecodeGraphIO` buffers
        // so Graph L1..39 resumes cleanly right after `ple_ready_ev`!
        if stage == TransformerStage::EmbedAndLayer0 {
            self.runtime.memcpy_d2d_async(
                self.graph_io.d_split_hc_streams.raw_mut_ptr(),
                d_hc_streams.as_ptr(),
                total_tokens * QWEN4_HC_HIDDEN * 2,
                &self.stream,
            )?;
            self.runtime.memcpy_d2d_async(
                self.graph_io.d_split_inj_logits.raw_mut_ptr(),
                d_inj_logits.as_ptr(),
                total_tokens * QWEN4_HC_COUNT * 2,
                &self.stream,
            )?;
            self.runtime.memcpy_d2d_async(
                self.graph_io.d_split_local_mlp_out.raw_mut_ptr(),
                d_local_mlp_out.as_ptr(),
                total_tokens * QWEN4_HIDDEN_SIZE * 2,
                &self.stream,
            )?;
            return Ok(());
        }

        // Skip `final_hc_mixer` + `lm_head_tp` + sampler on intermediate prefill chunks when MTP4
        // does not need post-Layer-39 `d_mtp_multi_hidden`!
        if !view.compute_lm_head && view.d_mtp_multi_hidden.is_null() {
            return Ok(());
        }

        // --- Final HyperConnection Mixer (`use_combine=False`) ---
        if use_hc_sp {
            let rs_buf = d_hc_rs_buf.as_ref().unwrap().as_mut_ptr();
            let bin_loc = d_hc_block_in_local.as_ref().unwrap().as_mut_ptr();
            let pend_ptr = pending_unreduced.take().unwrap();
            let t_rs = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            self.hc_sp_reduce_scatter_f16(pend_ptr, rs_buf, t_local * QWEN4_HIDDEN_SIZE)?;
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_rs, PROF_COMM_AR)?;
            self.run_hc_block_fused(
                cublas,
                HcTarget::Final,
                d_hc_local_ptr,
                None,
                Some(rs_buf as *const c_void),
                d_inj_local_ptr,
                bin_loc,
                d_block_out.as_mut_ptr(),
                t_local,
                false,
            )?;
            let t_ag = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            self.hc_sp_all_gather_f16(
                bin_loc as *const c_void,
                d_block_in.as_mut_ptr(),
                t_local * QWEN4_HIDDEN_SIZE,
            )?;
            if !view.d_mtp_multi_hidden.is_null() {
                let d_mtp_all = self.arena.alloc(t_pad * QWEN4_HC_HIDDEN * 2)?;
                {
                    let comm = self
                        .nccl_comm
                        .as_ref()
                        .unwrap()
                        .lock()
                        .map_err(|_| Sm75Error::Internal("NcclComm poisoned".into()))?;
                    comm.all_gather_f16(
                        d_hc_local_ptr as *const c_void,
                        d_mtp_all.as_mut_ptr(),
                        t_local * QWEN4_HC_HIDDEN,
                        &self.stream,
                    )?;
                }
                self.runtime.memcpy_d2d_async(
                    view.d_mtp_multi_hidden,
                    d_mtp_all.as_ptr(),
                    total_tokens * QWEN4_HC_HIDDEN * 2,
                    &self.stream,
                )?;
            }
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ag, PROF_COMM_AR)?;
        } else {
            let pend = pending_unreduced.take();
            self.run_hc_block_fused(
                cublas,
                HcTarget::Final,
                d_hc_streams.as_mut_ptr(),
                pend,
                None,
                d_inj_logits.as_mut_ptr(),
                d_block_in.as_mut_ptr(),
                d_block_out.as_mut_ptr(),
                total_tokens,
                view.in_cuda_graph,
            )?;
            if !view.d_mtp_multi_hidden.is_null() {
                self.runtime.memcpy_d2d_async(
                    view.d_mtp_multi_hidden,
                    d_hc_streams.as_ptr(),
                    total_tokens * QWEN4_HC_HIDDEN * 2,
                    &self.stream,
                )?;
            }
        }

        if !view.compute_lm_head {
            return Ok(());
        }

        if dump_on {
            self.dump_hidden_stats(
                "final_hc",
                d_block_in.as_ptr(),
                dump_last_tok,
                QWEN4_HIDDEN_SIZE,
                total_tokens,
            )?;
        }

        // --- Generalized TP Vocab-Sharded `lm_head` + GPU Argmax / Radix Top-K ---
        let t_lm = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
        let (lm_rows, h_lm_ptr): (usize, *const c_void) = if view.lm_head_all_rows {
            (total_tokens, d_block_in.as_ptr())
        } else if num_seqs == 1 {
            (
                1,
                (d_block_in.as_ptr() as *const u8)
                    .add((total_tokens - 1) * QWEN4_HIDDEN_SIZE * 2) as *const c_void,
            )
        } else {
            let em = eager.expect("eager host meta required for multi-seq prefill gather");
            let d_last = self.arena.alloc(num_seqs * QWEN4_HIDDEN_SIZE * 2)?;
            let row_bytes = QWEN4_HIDDEN_SIZE * 2;
            for s in 0..num_seqs {
                let last_t = (em.h_cu_seqlens[s + 1] - 1) as usize;
                let src = (d_block_in.as_ptr() as *const u8).add(last_t * row_bytes)
                    as *const c_void;
                let dst = (d_last.as_mut_ptr() as *mut u8).add(s * row_bytes) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(dst, src, row_bytes, &self.stream)?;
            }
            (num_seqs, d_last.as_ptr())
        };

        let grammar_active = !view.in_cuda_graph
            && self
                .grammar_mask_hook
                .as_ref()
                .is_some_and(GrammarMaskHook::has_any_mask);
        let qpn4_certified = if !grammar_active && !view.use_topk_extract {
            self.try_lm_head_int4_qpn4_certify_w3b(h_lm_ptr, view, lm_rows)?
        } else {
            false
        };

        if !qpn4_certified {
            let d_local_logits = self.arena.alloc(lm_rows * self.vocab_local * 2)?;
            dispatch_dense_linear(
                &self.aot,
                cublas,
                &self.stream,
                &mut self.arena,
                &self.int8_act_scratch,
                self.num_sms,
                self.decode_w8a8,
                humming_locks,
                lm_rows,
                self.vocab_local,
                QWEN4_HIDDEN_SIZE,
                h_lm_ptr,
                &self.lm_head_tp,
                d_local_logits.as_mut_ptr(),
            )?;

            if grammar_active {
                self.apply_grammar_mask_to_gpu_logits(
                    d_local_logits.as_mut_ptr(),
                    lm_rows,
                    view,
                    eager,
                )?;
            }

            if !view.use_topk_extract {
                self.aot.argmax_with_val_fp16(
                    d_local_logits.as_ptr(),
                    view.d_out_ids,
                    view.d_out_vals,
                    lm_rows as i32,
                    self.vocab_local as i32,
                    self.vocab_offset as i32,
                    self.stream.raw(),
                )?;
            } else {
                self.aot.apply_rep_penalty_and_sample_fp16(
                    d_local_logits.as_mut_ptr(),
                    view.d_penalty_token_ids,
                    view.d_penalty_lens,
                    view.d_rep_penalties,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    view.d_out_topk_ids,
                    view.d_out_topk_vals,
                    lm_rows as i32,
                    self.vocab_local as i32,
                    self.vocab_offset as i32,
                    view.max_penalty_len,
                    view.extract_k as i32,
                    self.stream.raw(),
                )?;
            }
            if view.compute_lse && !view.d_lse_max.is_null() && !view.d_lse_sum_exp.is_null() {
                self.aot.vocab_row_lse_fp16(
                    d_local_logits.as_ptr(),
                    view.d_lse_max,
                    view.d_lse_sum_exp,
                    lm_rows as i32,
                    self.vocab_local as i32,
                    self.stream.raw(),
                )?;
            }
        }
        if !view.use_topk_extract {
            let _ = self.try_p2p_top1_reduce_in_graph_w3b(
                view.d_out_ids as *const i32,
                view.d_out_vals as *const f32,
                view.d_out_ids,
                view.d_out_vals,
                lm_rows,
            )?;
        }
        prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_lm, PROF_LM_HEAD)?;

        Ok(())
    }

    /// Reduce per-rank GPU argmax or Top-K outputs across TP ranks, run exact speculative
    /// verification, update `seq_seen_tokens`, and invoke `spec_drafter.propose_after_step`.
    #[allow(clippy::too_many_arguments)]
    fn finalize_and_propose(
        &mut self,
        plan: &StepPlan,
        use_topk_extract: bool,
        lm_rows: usize,
        lm_head_all_rows: bool,
        extract_k: usize,
        raw_ids: &[i32],
        raw_vals: &[f32],
        global_log_z: Option<&[f32]>,
        state_indices: &[usize],
        row_offsets: &[usize],
        start_positions: &[u32],
        d_dflash_aux: *const c_void,
        d_mtp_multi_hidden: *const c_void,
    ) -> Result<ForwardOutput> {
        let num_seqs = plan.sequences.len();
        let any_logprobs =
            global_log_z.is_some() && plan.sequences.iter().any(|s| s.sampling.logprobs);

        // 1. Reduce per-row predictions across all TP ranks in ONE barrier pair!
        let (row_preds, row_probs, merged_topk): (
            Vec<u32>,
            Vec<f32>,
            Option<(Vec<u32>, Vec<f32>)>,
        ) = if !use_topk_extract {
            let local_u32: Vec<u32> = raw_ids.iter().map(|&id| id.max(0) as u32).collect();
            let winners = if self.can_use_p2p_top1_reduce(lm_rows) {
                // Global greedy argmax already reduced in-graph via `§11s` `sm75_p2p_top1_reduce_fp16`!
                local_u32
            } else {
                self.tp_sync
                    .reduce_vocab_argmax_batch(self.rank as u32, &local_u32, raw_vals)
            };
            (winners, vec![1.0f32; lm_rows], None)
        } else {
            let local_u32: Vec<u32> = raw_ids.iter().map(|&id| id.max(0) as u32).collect();
            let (m_ids, m_vals) = self.tp_sync.merge_vocab_topk_batch(
                self.rank as u32,
                &local_u32,
                raw_vals,
                lm_rows,
                extract_k,
            );
            let mut preds = Vec::with_capacity(lm_rows);
            let mut probs = Vec::with_capacity(lm_rows);
            {
                let mut cands: Vec<(i32, f32)> = Vec::with_capacity(extract_k);
                let mut sample_row = |row: usize, seq: &SequenceStep, row_j: usize| -> (u32, f32) {
                    let base = row.saturating_mul(extract_k);
                    let is_seq_greedy = seq.sampling.temperature <= 1e-5
                        && (seq.sampling.repetition_penalty - 1.0).abs() <= 1e-5;
                    if is_seq_greedy {
                        let tok = m_ids.get(base).copied().unwrap_or(0);
                        let prob = if let Some(lz) = global_log_z {
                            let v = m_vals.get(base).copied().unwrap_or(f32::NEG_INFINITY);
                            let z = lz.get(row).copied().unwrap_or(f32::NAN);
                            if z == f32::INFINITY {
                                if v == f32::INFINITY {
                                    let end = base.saturating_add(extract_k).min(m_vals.len());
                                    let inf_cnt = if base < end {
                                        m_vals[base..end]
                                            .iter()
                                            .filter(|&&x| x == f32::INFINITY)
                                            .count()
                                            .max(1)
                                    } else {
                                        1
                                    };
                                    1.0f32 / (inf_cnt as f32)
                                } else {
                                    0.0f32
                                }
                            } else if v.is_finite() && z.is_finite() {
                                (v - z).min(0.0f32).exp().clamp(0.0, 1.0)
                            } else {
                                1.0f32
                            }
                        } else {
                            1.0f32
                        };
                        (tok, prob)
                    } else {
                        cands.clear();
                        let end = base
                            .saturating_add(extract_k)
                            .min(m_ids.len())
                            .min(m_vals.len());
                        for k in base..end {
                            cands.push((m_ids[k] as i32, m_vals[k]));
                        }
                        let seed = seq
                            .sampling
                            .seed
                            .unwrap_or(0x5157_454E_3400_1337)
                            ^ plan.step_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            ^ (seq.seq_id << 32)
                            ^ (row_j as u64);
                        sample_from_candidates(&cands, &seq.sampling, seed)
                    }
                };
                if lm_head_all_rows {
                    for (s_idx, seq) in plan.sequences.iter().enumerate() {
                        let r0 = row_offsets[s_idx];
                        let slen = seq.token_ids.len();
                        for j in 0..slen {
                            let (tok, prob) = sample_row(r0 + j, seq, j);
                            preds.push(tok);
                            probs.push(prob);
                        }
                    }
                } else {
                    for (s_idx, seq) in plan.sequences.iter().enumerate() {
                        let (tok, prob) = sample_row(s_idx, seq, 0);
                        preds.push(tok);
                        probs.push(prob);
                    }
                }
            }
            let kept = if any_logprobs {
                Some((m_ids, m_vals))
            } else {
                None
            };
            (preds, probs, kept)
        };

        // 2. Verify speculative drafts per sequence & collect emitted tokens / bonus tokens / logprobs.
        let mut next_token_ids = Vec::with_capacity(num_seqs);
        let mut target_probs = Vec::with_capacity(num_seqs);
        let mut emitted_tokens = Vec::with_capacity(num_seqs);
        let mut accepted_drafts = Vec::with_capacity(num_seqs);
        let mut committed_slot_idx = Vec::with_capacity(num_seqs);
        let mut emitted_logprobs: Vec<Vec<TokenLogprobEntry>> = if any_logprobs {
            Vec::with_capacity(num_seqs)
        } else {
            Vec::new()
        };

        let mut bonus_tokens = Vec::with_capacity(num_seqs);
        let mut next_positions = Vec::with_capacity(num_seqs);
        let mut committed_counts = Vec::with_capacity(num_seqs);

        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let slot = state_indices[s_idx];
            if seq.is_prefill {
                if seq.is_final_prefill_chunk {
                    let row = if lm_head_all_rows {
                        row_offsets[s_idx] + seq.token_ids.len() - 1
                    } else {
                        s_idx
                    };
                    let tok = self.enforce_grammar_token(s_idx, row_preds[row]);
                    let prob = row_probs[row];
                    self.seq_seen_tokens[slot].insert(tok);
                    next_token_ids.push(tok);
                    target_probs.push(prob);
                    emitted_tokens.push(vec![tok]);
                    if any_logprobs {
                        if seq.sampling.logprobs {
                            if let (Some(lz), Some((ref m_ids, ref m_vals))) =
                                (global_log_z, &merged_topk)
                            {
                                emitted_logprobs.push(vec![build_token_logprob_entry(
                                    m_ids,
                                    m_vals,
                                    extract_k,
                                    row,
                                    tok,
                                    lz[row],
                                    seq.sampling.top_logprobs,
                                )]);
                            } else {
                                emitted_logprobs.push(Vec::new());
                            }
                        } else {
                            emitted_logprobs.push(Vec::new());
                        }
                    }
                    accepted_drafts.push(0);
                    committed_slot_idx.push(0);
                    bonus_tokens.push(tok);
                    next_positions.push(seq.context_len);
                    committed_counts.push(seq.token_ids.len());
                } else {
                    next_token_ids.push(0);
                    target_probs.push(1.0);
                    emitted_tokens.push(Vec::new());
                    if any_logprobs {
                        emitted_logprobs.push(Vec::new());
                    }
                    accepted_drafts.push(0);
                    committed_slot_idx.push(0);
                    bonus_tokens.push(0);
                    next_positions.push(seq.context_len);
                    committed_counts.push(seq.token_ids.len());
                }
            } else if !seq.draft_tokens.is_empty() && lm_head_all_rows {
                let r0 = row_offsets[s_idx];
                let slen = seq.token_ids.len();
                let mut seq_preds = row_preds[r0..r0 + slen].to_vec();
                if !seq_preds.is_empty() {
                    seq_preds[0] = self.enforce_grammar_token(s_idx, seq_preds[0]);
                }
                let (emitted, acc, bonus, bonus_off) =
                    verify_draft_rows(&seq_preds, &seq.draft_tokens);
                for &t in &emitted {
                    self.seq_seen_tokens[slot].insert(t);
                }
                if any_logprobs {
                    if seq.sampling.logprobs {
                        if let (Some(lz), Some((ref m_ids, ref m_vals))) =
                            (global_log_z, &merged_topk)
                        {
                            let entries: Vec<TokenLogprobEntry> = emitted
                                .iter()
                                .enumerate()
                                .map(|(j, &t)| {
                                    let row = r0 + j;
                                    build_token_logprob_entry(
                                        m_ids,
                                        m_vals,
                                        extract_k,
                                        row,
                                        t,
                                        lz[row],
                                        seq.sampling.top_logprobs,
                                    )
                                })
                                .collect();
                            emitted_logprobs.push(entries);
                        } else {
                            emitted_logprobs.push(Vec::new());
                        }
                    } else {
                        emitted_logprobs.push(Vec::new());
                    }
                }
                next_token_ids.push(bonus);
                target_probs.push(row_probs[r0 + bonus_off]);
                emitted_tokens.push(emitted);
                accepted_drafts.push(acc as u8);
                committed_slot_idx.push(acc as u8);
                bonus_tokens.push(bonus);
                next_positions.push(start_positions[s_idx] + (acc as u32) + 1);
                committed_counts.push(acc + 1);
            } else {
                let row = if lm_head_all_rows {
                    row_offsets[s_idx] + seq.token_ids.len() - 1
                } else {
                    s_idx
                };
                let tok = self.enforce_grammar_token(s_idx, row_preds[row]);
                let prob = row_probs[row];
                self.seq_seen_tokens[slot].insert(tok);
                next_token_ids.push(tok);
                target_probs.push(prob);
                emitted_tokens.push(vec![tok]);
                if any_logprobs {
                    if seq.sampling.logprobs {
                        if let (Some(lz), Some((ref m_ids, ref m_vals))) =
                            (global_log_z, &merged_topk)
                        {
                            emitted_logprobs.push(vec![build_token_logprob_entry(
                                m_ids,
                                m_vals,
                                extract_k,
                                row,
                                tok,
                                lz[row],
                                seq.sampling.top_logprobs,
                            )]);
                        } else {
                            emitted_logprobs.push(Vec::new());
                        }
                    } else {
                        emitted_logprobs.push(Vec::new());
                    }
                }
                accepted_drafts.push(0);
                committed_slot_idx.push(0);
                bonus_tokens.push(tok);
                next_positions.push(start_positions[s_idx] + 1);
                committed_counts.push(1);
            }
        }

        // 3. Wave 3: Run worker-colocated GPU speculative drafter (`DFlash2-7` / `MTP4` / `DSpark-7`).
        let mut next_drafts = vec![Vec::new(); num_seqs];
        if self.spec_drafter.is_active() {
            let cublas_arc = Arc::clone(&self.cublas);
            let cublas = cublas_arc.lock().map_err(|_| {
                Sm75Error::Internal("CublasHandle mutex poisoned during spec propose".to_string())
            })?;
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
                embed_tokens_tp: self.embed_tokens.as_ptr(),
                vocab_start: self.vocab_offset as u32,
                vocab_end: self.vocab_end as u32,
                lm_head_tp: self.lm_head_tp.raw_weight_ptr(),
                lm_head_int8: self.lm_head_tp.shared_int8_view(),
                vocab_size: self.vocab_size as u32,
                arena: &mut self.arena,
            };

            let any_prefill = plan.sequences.iter().any(|s| s.is_prefill);
            let all_prefill = plan.sequences.iter().all(|s| s.is_prefill);

            // Feed prompt context into DFlash2 SWA KV ring for any prefill sequences in this batch.
            if any_prefill && self.spec_drafter.needs_dflash_aux() && !d_dflash_aux.is_null() {
                if all_prefill {
                    let p_slots: Vec<u32> = state_indices.iter().map(|&s| s as u32).collect();
                    let p_counts: Vec<u32> =
                        plan.sequences.iter().map(|s| s.token_ids.len() as u32).collect();
                    self.spec_drafter.on_prefill_context(
                        &mut refs,
                        &p_slots,
                        start_positions,
                        &p_counts,
                        d_dflash_aux,
                    )?;
                } else {
                    // Mixed prefill+decode step: ingest each prefill slice at its exact `d_dflash_aux` offset.
                    for (s_idx, seq) in plan.sequences.iter().enumerate() {
                        if seq.is_prefill {
                            let row_off_bytes = row_offsets[s_idx] * 5 * QWEN4_HIDDEN_SIZE * 2;
                            let sub_aux = unsafe {
                                (d_dflash_aux as *const u8).add(row_off_bytes) as *const c_void
                            };
                            self.spec_drafter.on_prefill_context(
                                &mut refs,
                                &[state_indices[s_idx] as u32],
                                &[start_positions[s_idx]],
                                &[seq.token_ids.len() as u32],
                                sub_aux,
                            )?;
                        }
                    }
                }
            }

            // Cross-track contract (W3-N2): Feed prompt multi-stream hidden states + prompt tokens
            // into MTP4's 2-stage KV-only prefill ring for any prefill sequences in this batch!
            if any_prefill
                && self.spec_drafter.needs_mtp_multi_hidden()
                && !d_mtp_multi_hidden.is_null()
            {
                if all_prefill {
                    let p_slots: Vec<u32> = state_indices.iter().map(|&s| s as u32).collect();
                    let p_counts: Vec<u32> =
                        plan.sequences.iter().map(|s| s.token_ids.len() as u32).collect();
                    let mut p_tokens = Vec::with_capacity(
                        plan.sequences.iter().map(|s| s.token_ids.len()).sum(),
                    );
                    for seq in &plan.sequences {
                        p_tokens.extend_from_slice(&seq.token_ids);
                    }
                    self.spec_drafter.on_prefill_context_with_tokens(
                        &mut refs,
                        &p_slots,
                        start_positions,
                        &p_counts,
                        d_mtp_multi_hidden,
                        Some(&p_tokens),
                    )?;
                } else {
                    for (s_idx, seq) in plan.sequences.iter().enumerate() {
                        if seq.is_prefill {
                            let row_off_bytes = row_offsets[s_idx] * QWEN4_HC_HIDDEN * 2;
                            let sub_mtp = unsafe {
                                (d_mtp_multi_hidden as *const u8).add(row_off_bytes)
                                    as *const c_void
                            };
                            self.spec_drafter.on_prefill_context_with_tokens(
                                &mut refs,
                                &[state_indices[s_idx] as u32],
                                &[start_positions[s_idx]],
                                &[seq.token_ids.len() as u32],
                                sub_mtp,
                                Some(&seq.token_ids),
                            )?;
                        }
                    }
                }
            }

            // Propose next step's `K` draft tokens for decode sequences and final prefill chunks.
            if !any_prefill {
                let d_slots: Vec<u32> = state_indices.iter().map(|&s| s as u32).collect();
                let proposed = self.spec_drafter.propose_after_step(
                    &mut refs,
                    &d_slots,
                    &bonus_tokens,
                    &next_positions,
                    row_offsets,
                    &committed_counts,
                    d_dflash_aux,
                    d_mtp_multi_hidden,
                )?;
                for (i, d) in proposed.into_iter().enumerate().take(num_seqs) {
                    next_drafts[i] = d;
                }
            } else {
                // Separate final-prefill seqs (d_dflash_aux=null since `on_prefill_context` already
                // updated SWA ring!) from any co-batched decode seqs (valid `d_dflash_aux`).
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
                            pf_slots.push(state_indices[s_idx] as u32);
                            pf_bonus.push(bonus_tokens[s_idx]);
                            pf_pos.push(next_positions[s_idx]);
                            pf_offs.push(row_offsets[s_idx]);
                            pf_cnts.push(committed_counts[s_idx]);
                        }
                    } else {
                        dc_idx.push(s_idx);
                        dc_slots.push(state_indices[s_idx] as u32);
                        dc_bonus.push(bonus_tokens[s_idx]);
                        dc_pos.push(next_positions[s_idx]);
                        dc_offs.push(row_offsets[s_idx]);
                        dc_cnts.push(committed_counts[s_idx]);
                    }
                }

                if !pf_idx.is_empty() {
                    let proposed = self.spec_drafter.propose_after_step(
                        &mut refs,
                        &pf_slots,
                        &pf_bonus,
                        &pf_pos,
                        &pf_offs,
                        &pf_cnts,
                        std::ptr::null(),
                        d_mtp_multi_hidden,
                    )?;
                    for (&s_idx, d) in pf_idx.iter().zip(proposed.into_iter()) {
                        next_drafts[s_idx] = d;
                    }
                }
                if !dc_idx.is_empty() {
                    let proposed = self.spec_drafter.propose_after_step(
                        &mut refs,
                        &dc_slots,
                        &dc_bonus,
                        &dc_pos,
                        &dc_offs,
                        &dc_cnts,
                        d_dflash_aux,
                        d_mtp_multi_hidden,
                    )?;
                    for (&s_idx, d) in dc_idx.iter().zip(proposed.into_iter()) {
                        next_drafts[s_idx] = d;
                    }
                }
            }
        }

        Ok(ForwardOutput {
            next_token_ids,
            target_probs,
            aux_hidden_layer_ids: Vec::new(),
            emitted_tokens,
            accepted_drafts,
            committed_slot_idx,
            next_drafts,
            emitted_logprobs,
        })
    }
}

#[derive(Clone, Copy)]
enum HcTarget {
    Attn(usize),
    Mlp(usize),
    Final,
}

impl ModelForward for Qwen4FullGpuRunner {
    fn geometry(&self) -> &ModelGeometry {
        &self.geom
    }

    fn execution_stream_raw(&self) -> Option<*mut c_void> {
        Some(self.stream.raw())
    }

    fn supports_decode_cuda_graph(&self) -> bool {
        true
    }

    fn warmup_for_cuda_graph(&mut self) -> Result<()> {
        self.runtime.set_device(self.device_id)?;
        let cublas_arc = Arc::clone(&self.cublas);
        let cublas = cublas_arc.lock().map_err(|_| {
            Sm75Error::Internal("CublasHandle mutex poisoned during warmup".to_string())
        })?;
        cublas.set_stream(&self.stream)?;
        self.stream.synchronize()?;
        Ok(())
    }

    fn precapture_internal_decode_graph(&mut self, plan: &StepPlan) -> Result<u64> {
        self.runtime.set_device(self.device_id)?;
        let Some(bucket_key) = self.should_use_split_verify_graph(plan) else {
            return Ok(0);
        };
        let already_both = {
            let l0 = self
                .verify_l0_graphs
                .lock()
                .map_err(|_| Sm75Error::Internal("verify_l0_graphs mutex poisoned".to_string()))?;
            let l1 = self
                .verify_l1_graphs
                .lock()
                .map_err(|_| Sm75Error::Internal("verify_l1_graphs mutex poisoned".to_string()))?;
            l0.contains_key(&bucket_key) && l1.contains_key(&bucket_key)
        };
        if already_both {
            return Ok(0);
        }

        // 1. Prepare fixed graph inputs + PLE buffer once for sentinel precapture shape.
        self.prepare_decode_graph_inputs_inner(plan, true)?;
        let total_tokens = self.graph_io.prepared_total_tokens;
        let ple_bytes = total_tokens * QWEN4_HIDDEN_SIZE * 2;
        self.gather_and_broadcast_ple(plan)?;
        if self.host_ple_f16.len() >= total_tokens * QWEN4_HIDDEN_SIZE {
            let src: &[u8] =
                bytemuck::cast_slice(&self.host_ple_f16[..total_tokens * QWEN4_HIDDEN_SIZE]);
            self.graph_io.h_ple_emb.as_mut_slice()[..ple_bytes].copy_from_slice(src);
            unsafe {
                self.runtime.memcpy_h2d_async(
                    self.graph_io.d_ple_emb.raw_mut_ptr(),
                    &self.graph_io.h_ple_emb.as_slice()[..ple_bytes],
                    &self.copy_stream,
                )?;
            }
            self.ple_ready_ev.record(&self.copy_stream)?;
            self.stream.wait_event(&self.ple_ready_ev)?;
        }

        // 2. Eager warmup pass (initializes cuBLAS/Humming lazy attributes across all TP ranks).
        if !self.verify_split_warmed.contains(&bucket_key) {
            self.run_decode_graph_body_stage(TransformerStage::EmbedAndLayer0)?;
            self.run_decode_graph_body_stage(TransformerStage::Layers1ToEnd)?;
            self.runtime.device_synchronize()?;
            self.verify_split_warmed.insert(bucket_key);
        }

        // 3. Capture both Graph L0 and Graph L1..39 in lockstep with G07 / #2032 dual `tp_sync`
        //    barriers (`stream.synchronize()` -> barrier 1 -> capture -> barrier 2).
        let stream_raw = self.stream.raw();
        let mut newly_captured = 0u64;
        {
            let has_l0 = self
                .verify_l0_graphs
                .lock()
                .map_err(|_| Sm75Error::Internal("verify_l0_graphs mutex poisoned".to_string()))?
                .contains_key(&bucket_key);
            if !has_l0 {
                let pre_res = self.stream.synchronize();
                let all_pre_ok = self.tp_sync.barrier_all_ok(self.rank as u32, pre_res.is_ok());
                if !all_pre_ok {
                    pre_res?;
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: format!(
                            "Qwen4 precapture L0 pre-barrier failed on >=1 TP rank (bucket={bucket_key})"
                        ),
                    });
                }
                let mut g_l0 = ThreadLocalCudaGraph::new(Arc::clone(&self.runtime), vec![]);
                let cap_res = unsafe {
                    g_l0.capture_key_on_raw_stream(bucket_key, stream_raw, || {
                        self.run_decode_graph_body_stage(TransformerStage::EmbedAndLayer0)
                    })
                };
                let all_cap_ok = self.tp_sync.barrier_all_ok(self.rank as u32, cap_res.is_ok());
                if all_cap_ok {
                    self.verify_l0_graphs
                        .lock()
                        .map_err(|_| {
                            Sm75Error::Internal("verify_l0_graphs mutex poisoned".to_string())
                        })?
                        .insert(bucket_key, g_l0);
                    newly_captured += 1;
                } else {
                    cap_res?;
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: format!(
                            "Qwen4 precapture L0 capture failed on >=1 TP rank (bucket={bucket_key})"
                        ),
                    });
                }
            }
        }
        {
            let has_l1 = self
                .verify_l1_graphs
                .lock()
                .map_err(|_| Sm75Error::Internal("verify_l1_graphs mutex poisoned".to_string()))?
                .contains_key(&bucket_key);
            if !has_l1 {
                let pre_res = self.stream.synchronize();
                let all_pre_ok = self.tp_sync.barrier_all_ok(self.rank as u32, pre_res.is_ok());
                if !all_pre_ok {
                    pre_res?;
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: format!(
                            "Qwen4 precapture L1 pre-barrier failed on >=1 TP rank (bucket={bucket_key})"
                        ),
                    });
                }
                let mut g_l1 = ThreadLocalCudaGraph::new(Arc::clone(&self.runtime), vec![]);
                let cap_res = unsafe {
                    g_l1.capture_key_on_raw_stream(bucket_key, stream_raw, || {
                        self.run_decode_graph_body_stage(TransformerStage::Layers1ToEnd)
                    })
                };
                let all_cap_ok = self.tp_sync.barrier_all_ok(self.rank as u32, cap_res.is_ok());
                if all_cap_ok {
                    self.verify_l1_graphs
                        .lock()
                        .map_err(|_| {
                            Sm75Error::Internal("verify_l1_graphs mutex poisoned".to_string())
                        })?
                        .insert(bucket_key, g_l1);
                    newly_captured += 1;
                } else {
                    cap_res?;
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: format!(
                            "Qwen4 precapture L1 capture failed on >=1 TP rank (bucket={bucket_key})"
                        ),
                    });
                }
            }
        }
        self.stream.synchronize()?;
        if self.rank == 0 && newly_captured > 0 {
            tracing::info!(
                bucket_key,
                total_tokens,
                num_seqs = plan.sequences.len(),
                newly_captured,
                "pre-captured Qwen4 Split-Verify L0/L1 CUDA Graphs at startup"
            );
        }
        Ok(newly_captured)
    }

    fn decode_graph_bucket_key(&self, plan: &StepPlan) -> Option<usize> {
        // When Split-Verify L0 / L1..39 dual CUDA Graph is active, route into `forward_step`'s
        // zero-bubble L0 + PLE overlap + L1..39 + async `ctx_kv_graph` pipeline!
        if self.should_use_split_verify_graph(plan).is_some() {
            return None;
        }
        self.compute_base_decode_graph_bucket_key(plan)
    }

    fn prepare_decode_graph_inputs(&mut self, plan: &StepPlan) -> Result<()> {
        self.prepare_decode_graph_inputs_inner(plan, false)
    }

    fn run_decode_graph_body(&mut self, _plan: &StepPlan) -> Result<()> {
        self.run_decode_graph_body_stage(TransformerStage::Full)
    }

    fn finish_decode_graph_outputs(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        self.finish_decode_graph_outputs_inner(plan)
    }

    fn forward_step(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        if plan.sequences.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "Qwen4FullGpuRunner::forward_step called with zero sequences".to_string(),
            ));
        }

        self.runtime.set_device(self.device_id)?;
        // Zero-Bubble Split-Verify L0 / L1..39 dual CUDA Graph with PLE + `ctx_kv_graph` overlap!
        if let Some(bucket_key) = self.should_use_split_verify_graph(plan) {
            return self.run_split_verify_l0_l1_step(plan, bucket_key);
        }
        // Wait for any previous intermediate prefill chunk's pinned H2D before reusing staging!
        self.eager_pins.wait_ready()?;
        self.arena.reset();

        let num_seqs = plan.sequences.len();
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        if total_tokens == 0 {
            return Err(Sm75Error::InvalidConfig(
                "StepPlan has zero total tokens".to_string(),
            ));
        }

        let has_prefill = plan.sequences.iter().any(|s| s.is_prefill);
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

        // 1. Build host metadata arrays & reset recurrent slots for any fresh/reassigned sequence.
        let mut h_token_ids = Vec::with_capacity(total_tokens);
        let mut h_positions = Vec::with_capacity(total_tokens);
        let mut h_positions_i64 = Vec::with_capacity(total_tokens);
        let mut h_slot_mapping = Vec::with_capacity(total_tokens);
        let mut h_dcp_slot_mapping = Vec::with_capacity(total_tokens);
        let mut h_cu_seqlens = Vec::with_capacity(num_seqs + 1);
        let mut h_state_indices = Vec::with_capacity(num_seqs);
        let mut h_prev_accepted_slots = Vec::with_capacity(num_seqs);
        let mut h_token_to_req = Vec::with_capacity(total_tokens);
        let mut h_token_vis_lens = Vec::with_capacity(total_tokens);
        let mut h_visible_blocks = Vec::with_capacity(total_tokens);
        let mut h_seq_max_vis = Vec::with_capacity(num_seqs);
        let mut state_indices_usize = Vec::with_capacity(num_seqs);
        let mut row_offsets = Vec::with_capacity(num_seqs);
        let mut start_positions = Vec::with_capacity(num_seqs);
        let mut h_mid_ckpt_rel_offsets = vec![-1i32; num_seqs];
        let mut h_mid_ckpt_slots = vec![-1i32; num_seqs];
        let mut boundary_ckpt_saves: Vec<(usize, usize, i32)> = Vec::new();
        let mut mid_ckpt_commits: Vec<(usize, i32)> = Vec::new();

        let logical_page_size = q4_logical_page_size(self.dcp);
        let table_width = plan
            .sequences
            .iter()
            .map(|s| {
                (s.context_len as usize)
                    .div_ceil(logical_page_size)
                    .max(s.block_table.len())
            })
            .max()
            .unwrap_or(1)
            .max(1);
        // Indexed by persistent `slot` (`0..max_seq_slots`) so `d_block_table` and `raw_k_ring`
        // share the exact same `token_to_req[t] = slot` across C=4 batch reorderings!
        let mut h_block_table = vec![-1i32; self.max_seq_slots * table_width];

        h_cu_seqlens.push(0i32);
        let mut max_vis = 1i32;
        let mut max_seq_tokens = 1usize;
        let first_len = plan.sequences[0].token_ids.len();
        let mut uniform_seq_len = true;

        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let slot = if seq.gdn_state_slot >= 0 {
                (seq.gdn_state_slot as usize) % self.max_seq_slots
            } else {
                s_idx % self.max_seq_slots
            };
            let seq_len = seq.token_ids.len();
            if seq_len != first_len {
                uniform_seq_len = false;
            }
            let start_pos = seq.context_len.saturating_sub(seq_len as u32);
            let mut restored_from_pool3 = false;
            let has_pool3_at_start = seq.ckpt_slot >= 0
                && self
                    .pool3_bank
                    .has_committed(seq.ckpt_slot as usize, start_pos as i32);
            if should_restore_pool3_in_forward_step(
                self.slot_owner[slot],
                seq.seq_id,
                start_pos,
                seq.ckpt_slot,
                seq.ckpt_offset,
                has_pool3_at_start,
            ) {
                // Pool3 GDN + PLE prefix-hit restore skips zero-reset & prefix recomputation,
                // while explicitly clearing non-checkpoint per-slot state (raw_k_ring, seen
                // tokens, block_table upload cursor, spec drafter slot) to prevent contamination.
                restored_from_pool3 =
                    self.restore_pool3_checkpoint(slot, seq.ckpt_slot as usize)?;
                if restored_from_pool3 {
                    self.clear_non_ckpt_slot_state(slot, seq.seq_id)?;
                }
            }
            if !restored_from_pool3 && (self.slot_owner[slot] != Some(seq.seq_id) || start_pos == 0) {
                self.reset_slot_state(slot, seq.seq_id)?;
            }

            // Plan mid-chunk or chunk-boundary Pool3 GDN/PLE checkpoint export when requested.
            if seq.ckpt_slot >= 0 && seq.ckpt_offset > 0 {
                let cslot = seq.ckpt_slot as usize;
                let end_pos_i = seq.context_len as i32;
                let start_pos_i = start_pos as i32;
                if seq.ckpt_offset == end_pos_i {
                    boundary_ckpt_saves.push((slot, cslot, end_pos_i));
                } else if seq.ckpt_offset > start_pos_i && seq.ckpt_offset < end_pos_i {
                    self.pool3_bank
                        .ensure_slot(&self.runtime, &self.stream, cslot)?;
                    h_mid_ckpt_rel_offsets[s_idx] = seq.ckpt_offset - start_pos_i;
                    h_mid_ckpt_slots[s_idx] = seq.ckpt_slot;
                    mid_ckpt_commits.push((cslot, seq.ckpt_offset));
                }
            }

            h_state_indices.push(slot as i32);
            h_prev_accepted_slots.push(seq.prev_accepted_slot_idx as i32);
            state_indices_usize.push(slot);
            row_offsets.push(h_token_ids.len());
            start_positions.push(start_pos);
            max_seq_tokens = max_seq_tokens.max(seq_len);

            let mut seq_vis_max = 1i32;
            for (j, &tok) in seq.token_ids.iter().enumerate() {
                let pos = (start_pos + j as u32) as i32;
                let g_slot = seq.slot_mapping.get(j).copied().unwrap_or_else(|| {
                    let u_pos = pos.max(0) as usize;
                    let blk = u_pos / QWEN4_QSA_PAGE_SIZE;
                    let off = u_pos % QWEN4_QSA_PAGE_SIZE;
                    match seq.block_table.get(blk).copied() {
                        Some(phys) if phys >= 0 => {
                            (phys as i64) * (QWEN4_QSA_PAGE_SIZE as i64) + (off as i64)
                        }
                        _ => pos as i64,
                    }
                });
                let dcp_slot = self.compute_dcp_slot(&seq.block_table, pos, g_slot);
                h_token_ids.push(tok as i32);
                h_positions.push(pos);
                h_positions_i64.push(pos as i64);
                h_slot_mapping.push(g_slot);
                h_dcp_slot_mapping.push(dcp_slot);
                h_token_to_req.push(slot as i32);
                let vis = pos + 1;
                h_token_vis_lens.push(vis);
                h_visible_blocks.push(vis / (QWEN4_QSA_COMPRESS_RATIO as i32));
                seq_vis_max = seq_vis_max.max(vis);
                max_vis = max_vis.max(vis);
                if seq.is_prefill || j == 0 {
                    self.seq_seen_tokens[slot].insert(tok);
                }
            }
            h_seq_max_vis.push(seq_vis_max);

            let row_off = slot * table_width;
            for (bi, &bid) in seq.block_table.iter().enumerate().take(table_width) {
                h_block_table[row_off + bi] = bid;
            }
            h_cu_seqlens.push(h_token_ids.len() as i32);
        }

        let all_greedy = plan.sequences.iter().all(|s| {
            s.sampling.temperature <= 1e-5 && (s.sampling.repetition_penalty - 1.0).abs() <= 1e-5
        });
        let any_logprobs = plan.sequences.iter().any(|s| s.sampling.logprobs);
        let use_topk_extract = !all_greedy || any_logprobs;
        let compute_lse = any_logprobs && any_final;
        let has_rep_penalty = plan
            .sequences
            .iter()
            .any(|s| (s.sampling.repetition_penalty - 1.0).abs() > 1e-5);
        let lm_rows = if lm_head_all_rows { total_tokens } else { num_seqs };
        let extract_k = if !use_topk_extract {
            1usize
        } else {
            let mut k = if !all_greedy {
                plan.sequences
                    .iter()
                    .map(|s| {
                        if s.sampling.top_k > 0 {
                            (s.sampling.top_k as usize).clamp(32, 256)
                        } else {
                            GPU_STOCHASTIC_EXTRACT_K
                        }
                    })
                    .max()
                    .unwrap_or(GPU_STOCHASTIC_EXTRACT_K)
            } else {
                0usize
            };
            if any_logprobs {
                let max_top_lp = plan
                    .sequences
                    .iter()
                    .filter(|s| s.sampling.logprobs)
                    .map(|s| s.sampling.top_logprobs as usize)
                    .max()
                    .unwrap_or(0);
                k = k.max(max_top_lp.max(20));
            }
            k.clamp(1, 256).min(self.vocab_local)
        };

        // 2. Pack all H2D metadata into growable `eager_pins.meta_buf` (safe for async chunked prefill!).
        let b_tok = total_tokens * 4;
        let b_pos = total_tokens * 4;
        let b_pos_i64 = total_tokens * 8;
        let b_sm = total_tokens * 8;
        let b_dcp_sm = if self.dcp > 1 { total_tokens * 8 } else { 0 };
        let b_cu = (num_seqs + 1) * 4;
        let b_st = num_seqs * 4;
        let b_prev = num_seqs * 4;
        let b_t2r = total_tokens * 4;
        let b_vis = total_tokens * 4;
        let b_vis_blk = total_tokens * 4;
        let b_bt = self.max_seq_slots * table_width * 4;
        let b_pen_len = if !all_greedy && has_rep_penalty { lm_rows * 4 } else { 0 };
        let b_pen_rp = if !all_greedy && has_rep_penalty { lm_rows * 4 } else { 0 };
        let b_pen_ids = if !all_greedy && has_rep_penalty {
            lm_rows * MAX_GPU_PENALTY_LEN * 4
        } else {
            0
        };

        let align8 = |x: usize| (x + 7) & !7;
        let mut off = 0usize;
        let o_tok = off; off = align8(off + b_tok);
        let o_pos = off; off = align8(off + b_pos);
        let o_pos_i64 = off; off = align8(off + b_pos_i64);
        let o_sm = off; off = align8(off + b_sm);
        let o_dcp_sm = off; off = align8(off + b_dcp_sm);
        let o_cu = off; off = align8(off + b_cu);
        let o_st = off; off = align8(off + b_st);
        let o_prev = off; off = align8(off + b_prev);
        let o_t2r = off; off = align8(off + b_t2r);
        let o_vis = off; off = align8(off + b_vis);
        let o_vis_blk = off; off = align8(off + b_vis_blk);
        let o_bt = off; off = align8(off + b_bt);
        let o_pen_len = off; off = align8(off + b_pen_len);
        let o_pen_rp = off; off = align8(off + b_pen_rp);
        let o_pen_ids = off; off = align8(off + b_pen_ids);

        self.eager_pins.ensure_meta_cap(&self.runtime, off)?;
        {
            let m = self.eager_pins.meta_buf.as_mut_slice();
            m[o_tok..o_tok + b_tok].copy_from_slice(bytemuck::cast_slice(&h_token_ids));
            m[o_pos..o_pos + b_pos].copy_from_slice(bytemuck::cast_slice(&h_positions));
            m[o_pos_i64..o_pos_i64 + b_pos_i64]
                .copy_from_slice(bytemuck::cast_slice(&h_positions_i64));
            m[o_sm..o_sm + b_sm].copy_from_slice(bytemuck::cast_slice(&h_slot_mapping));
            if b_dcp_sm > 0 {
                m[o_dcp_sm..o_dcp_sm + b_dcp_sm]
                    .copy_from_slice(bytemuck::cast_slice(&h_dcp_slot_mapping));
            }
            m[o_cu..o_cu + b_cu].copy_from_slice(bytemuck::cast_slice(&h_cu_seqlens));
            m[o_st..o_st + b_st].copy_from_slice(bytemuck::cast_slice(&h_state_indices));
            m[o_prev..o_prev + b_prev]
                .copy_from_slice(bytemuck::cast_slice(&h_prev_accepted_slots));
            m[o_t2r..o_t2r + b_t2r].copy_from_slice(bytemuck::cast_slice(&h_token_to_req));
            m[o_vis..o_vis + b_vis].copy_from_slice(bytemuck::cast_slice(&h_token_vis_lens));
            m[o_vis_blk..o_vis_blk + b_vis_blk]
                .copy_from_slice(bytemuck::cast_slice(&h_visible_blocks));
            m[o_bt..o_bt + b_bt].copy_from_slice(bytemuck::cast_slice(&h_block_table));

            if b_pen_ids > 0 {
                let mut pen_lens = vec![0i32; lm_rows];
                let mut pen_rps = vec![1.0f32; lm_rows];
                let mut pen_ids = vec![0i32; lm_rows * MAX_GPU_PENALTY_LEN];
                if lm_head_all_rows {
                    let mut r = 0usize;
                    for (s_idx, seq) in plan.sequences.iter().enumerate() {
                        let slot = state_indices_usize[s_idx];
                        let rp = seq.sampling.repetition_penalty;
                        let apply = (rp - 1.0).abs() > 1e-5;
                        let seen_list: Vec<i32> = if apply {
                            self.seq_seen_tokens[slot]
                                .iter()
                                .take(MAX_GPU_PENALTY_LEN)
                                .map(|&t| t as i32)
                                .collect()
                        } else {
                            Vec::new()
                        };
                        for _ in 0..seq.token_ids.len() {
                            pen_rps[r] = rp;
                            pen_lens[r] = seen_list.len() as i32;
                            if !seen_list.is_empty() {
                                let dst = r * MAX_GPU_PENALTY_LEN;
                                pen_ids[dst..dst + seen_list.len()].copy_from_slice(&seen_list);
                            }
                            r += 1;
                        }
                    }
                } else {
                    for (s_idx, seq) in plan.sequences.iter().enumerate() {
                        let slot = state_indices_usize[s_idx];
                        let rp = seq.sampling.repetition_penalty;
                        pen_rps[s_idx] = rp;
                        if (rp - 1.0).abs() > 1e-5 {
                            let seen_list: Vec<i32> = self.seq_seen_tokens[slot]
                                .iter()
                                .take(MAX_GPU_PENALTY_LEN)
                                .map(|&t| t as i32)
                                .collect();
                            pen_lens[s_idx] = seen_list.len() as i32;
                            let dst = s_idx * MAX_GPU_PENALTY_LEN;
                            pen_ids[dst..dst + seen_list.len()].copy_from_slice(&seen_list);
                        }
                    }
                }
                m[o_pen_len..o_pen_len + b_pen_len].copy_from_slice(bytemuck::cast_slice(&pen_lens));
                m[o_pen_rp..o_pen_rp + b_pen_rp].copy_from_slice(bytemuck::cast_slice(&pen_rps));
                m[o_pen_ids..o_pen_ids + b_pen_ids].copy_from_slice(bytemuck::cast_slice(&pen_ids));
            }
        }

        // 3. Allocate step device tensors in StaticArena (note: keep spec aux in DeviceBuffer
        //    so `spec_drafter` can safely reset `self.arena` afterwards!).
        let d_token_ids = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_positions = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_positions_i64 = self.arena.alloc_typed::<i64>(total_tokens)?;
        let d_slot_mapping = self.arena.alloc_typed::<i64>(total_tokens)?;
        let d_dcp_slot_mapping = if self.dcp > 1 {
            Some(self.arena.alloc_typed::<i64>(total_tokens)?)
        } else {
            None
        };
        let d_cu_seqlens = self.arena.alloc_typed::<i32>(num_seqs + 1)?;
        let d_state_indices = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_prev_accepted_slots = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_token_to_req = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_token_vis_lens = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_visible_blocks = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_block_table = self.arena.alloc_typed::<i32>(self.max_seq_slots * table_width)?;

        let (d_pen_ids_ptr, d_pen_lens_ptr, d_pen_rps_ptr, max_pen_len) = if b_pen_ids > 0 {
            let dp_ids = self
                .arena
                .alloc_typed::<i32>(lm_rows * MAX_GPU_PENALTY_LEN)?;
            let dp_lens = self.arena.alloc_typed::<i32>(lm_rows)?;
            let dp_rps = self.arena.alloc_typed::<f32>(lm_rows)?;
            (
                dp_ids.as_mut_ptr(),
                dp_lens.as_mut_ptr(),
                dp_rps.as_mut_ptr(),
                MAX_GPU_PENALTY_LEN as i32,
            )
        } else {
            (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0i32,
            )
        };

        let d_out_ids = self.arena.alloc_typed::<i32>(lm_rows.max(1))?;
        let d_out_vals = self.arena.alloc_typed::<f32>(lm_rows.max(1))?;
        let d_out_topk_ids = if use_topk_extract && any_final {
            Some(self.arena.alloc_typed::<i32>(lm_rows * extract_k)?)
        } else {
            None
        };
        let d_out_topk_vals = if use_topk_extract && any_final {
            Some(self.arena.alloc_typed::<f32>(lm_rows * extract_k)?)
        } else {
            None
        };
        let d_lse_max = if compute_lse {
            Some(self.arena.alloc_typed::<f32>(lm_rows.max(1))?)
        } else {
            None
        };
        let d_lse_sum_exp = if compute_lse {
            Some(self.arena.alloc_typed::<f32>(lm_rows.max(1))?)
        } else {
            None
        };

        // `#2032`: Reuse persistent grow-only DeviceBuffers for DFlash2 / MTP4 aux hidden states
        // (ZERO per-step `cudaMalloc`/`cudaFree`!). Populate MTP4 hidden on intermediate prefill
        // chunks too so `on_prefill_context_with_tokens` keeps full chunked prefill KV continuity.
        let eager_dflash_aux_ptr = self.ensure_eager_dflash_aux(total_tokens)?;
        let eager_mtp_hidden_ptr = self.ensure_eager_mtp_hidden(total_tokens)?;

        unsafe {
            let m = self.eager_pins.meta_buf.as_slice();
            self.runtime
                .memcpy_h2d_async(d_token_ids.as_mut_ptr(), &m[o_tok..o_tok + b_tok], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_positions.as_mut_ptr(), &m[o_pos..o_pos + b_pos], &self.stream)?;
            self.runtime.memcpy_h2d_async(
                d_positions_i64.as_mut_ptr(),
                &m[o_pos_i64..o_pos_i64 + b_pos_i64],
                &self.stream,
            )?;
            self.runtime
                .memcpy_h2d_async(d_slot_mapping.as_mut_ptr(), &m[o_sm..o_sm + b_sm], &self.stream)?;
            if let Some(ref d_dcp) = d_dcp_slot_mapping {
                self.runtime.memcpy_h2d_async(
                    d_dcp.as_mut_ptr(),
                    &m[o_dcp_sm..o_dcp_sm + b_dcp_sm],
                    &self.stream,
                )?;
            }
            self.runtime
                .memcpy_h2d_async(d_cu_seqlens.as_mut_ptr(), &m[o_cu..o_cu + b_cu], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_state_indices.as_mut_ptr(), &m[o_st..o_st + b_st], &self.stream)?;
            self.runtime.memcpy_h2d_async(
                d_prev_accepted_slots.as_mut_ptr(),
                &m[o_prev..o_prev + b_prev],
                &self.stream,
            )?;
            self.runtime
                .memcpy_h2d_async(d_token_to_req.as_mut_ptr(), &m[o_t2r..o_t2r + b_t2r], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_token_vis_lens.as_mut_ptr(), &m[o_vis..o_vis + b_vis], &self.stream)?;
            self.runtime.memcpy_h2d_async(
                d_visible_blocks.as_mut_ptr(),
                &m[o_vis_blk..o_vis_blk + b_vis_blk],
                &self.stream,
            )?;
            self.runtime
                .memcpy_h2d_async(d_block_table.as_mut_ptr(), &m[o_bt..o_bt + b_bt], &self.stream)?;
            if b_pen_ids > 0 {
                self.runtime.memcpy_h2d_async(
                    d_pen_lens_ptr,
                    &m[o_pen_len..o_pen_len + b_pen_len],
                    &self.stream,
                )?;
                self.runtime.memcpy_h2d_async(
                    d_pen_rps_ptr,
                    &m[o_pen_rp..o_pen_rp + b_pen_rp],
                    &self.stream,
                )?;
                self.runtime.memcpy_h2d_async(
                    d_pen_ids_ptr,
                    &m[o_pen_ids..o_pen_ids + b_pen_ids],
                    &self.stream,
                )?;
            }
        }

        // R1A-5A: Re-enable Prefill HC Sequence Parallelism (`hc: 199ms -> ~53ms`) backed by
        // dedicated Copy-Engine DMA Hierarchical PIX+NODE AllGather & ReduceScatter (`3x` less
        // cross-RC traffic than NCCL Ring) with transparent NCCL fallback! Decode (`in_cuda_graph`)
        // stays 100% untouched on 1-CTA fused P2P HC.
        let use_hc_sp = total_tokens >= 128
            && self.tp > 1
            && self.runtime.has_nccl()
            && self.nccl_comm.is_some();
        let sel_width = QWEN4_QSA_OUTPUT_WIDTH as i32;

        // Optional 3D Interleaved-MRoPE position buffer & cos/sin cache for multimodal steps.
        let (d_mrope_pos_3d_ptr, d_mrope_cos_sin_ptr) = if let Some(ref vb) = plan.vision {
            if vb.mrope_pos_ids[0].len() == total_tokens
                && vb.mrope_pos_ids[1].len() == total_tokens
                && vb.mrope_pos_ids[2].len() == total_tokens
                && total_tokens > 0
            {
                let flat_3d = flatten_mrope_3d_positions(&vb.mrope_pos_ids)?;
                let max_mrope_pos = flat_3d
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    .max(0) as usize
                    + 1;
                let cache_ptr = self.ensure_mrope_cos_sin_cache(max_mrope_pos)?;
                let d_mrope = self.arena.alloc_typed::<i32>(flat_3d.len())?;
                unsafe {
                    self.runtime.memcpy_h2d_async(
                        d_mrope.as_mut_ptr(),
                        bytemuck::cast_slice(&flat_3d),
                        &self.stream,
                    )?;
                }
                (d_mrope.as_ptr() as *const i32, cache_ptr)
            } else {
                (std::ptr::null(), std::ptr::null())
            }
        } else {
            (std::ptr::null(), std::ptr::null())
        };

        let view = StepView {
            total_tokens,
            num_seqs,
            max_seq_tokens,
            table_width,
            max_vis,
            sel_width,
            uniform_seq_len,
            is_all_single_token,
            is_spec_verify,
            has_prefill,
            in_cuda_graph: false,
            use_hc_sp,
            compute_lm_head: any_final,
            lm_head_all_rows,
            use_topk_extract,
            compute_lse,
            extract_k,
            d_token_ids: d_token_ids.as_ptr() as *const i32,
            d_positions: d_positions.as_ptr() as *const i32,
            d_positions_i64: d_positions_i64.as_ptr() as *const i64,
            d_slot_mapping: d_slot_mapping.as_ptr() as *const i64,
            d_dcp_slot_mapping: d_dcp_slot_mapping
                .as_ref()
                .map(|b| b.as_ptr() as *const i64)
                .unwrap_or(d_slot_mapping.as_ptr() as *const i64),
            d_cu_seqlens: d_cu_seqlens.as_ptr() as *const i32,
            d_state_indices: d_state_indices.as_ptr() as *const i32,
            d_prev_accepted_slots: d_prev_accepted_slots.as_ptr() as *const i32,
            d_token_to_req: d_token_to_req.as_ptr() as *const i32,
            d_token_vis_lens: d_token_vis_lens.as_ptr() as *const i32,
            d_visible_blocks: d_visible_blocks.as_ptr() as *const i32,
            d_block_table: d_block_table.as_ptr() as *const i32,
            d_ple_emb: std::ptr::null(),
            d_dflash_aux: eager_dflash_aux_ptr,
            d_mtp_multi_hidden: eager_mtp_hidden_ptr,
            d_out_ids: d_out_ids.as_mut_ptr() as *mut i32,
            d_out_vals: d_out_vals.as_mut_ptr() as *mut f32,
            d_out_topk_ids: d_out_topk_ids
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut i32)
                .unwrap_or(std::ptr::null_mut()),
            d_out_topk_vals: d_out_topk_vals
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut f32)
                .unwrap_or(std::ptr::null_mut()),
            d_lse_max: d_lse_max
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut f32)
                .unwrap_or(std::ptr::null_mut()),
            d_lse_sum_exp: d_lse_sum_exp
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut f32)
                .unwrap_or(std::ptr::null_mut()),
            d_penalty_token_ids: d_pen_ids_ptr as *const i32,
            d_penalty_lens: d_pen_lens_ptr as *const i32,
            d_rep_penalties: d_pen_rps_ptr as *const f32,
            max_penalty_len: max_pen_len,
            d_mrope_pos_3d: d_mrope_pos_3d_ptr,
            d_mrope_cos_sin: d_mrope_cos_sin_ptr,
        };

        let eager_meta = EagerHostMeta {
            plan,
            h_cu_seqlens: &h_cu_seqlens,
            h_state_indices: &h_state_indices,
            h_prev_accepted_slots: &h_prev_accepted_slots,
            h_seq_max_vis: &h_seq_max_vis,
            h_token_vis_lens: &h_token_vis_lens,
            h_mid_ckpt_rel_offsets: &h_mid_ckpt_rel_offsets,
            h_mid_ckpt_slots: &h_mid_ckpt_slots,
        };

        if let Some(ref mut prof) = self.profiler {
            prof.reset_step();
            prof.step_start_ev.record(&self.stream)?;
        }

        {
            let cublas_arc = Arc::clone(&self.cublas);
            let cublas = cublas_arc.lock().map_err(|_| {
                Sm75Error::Internal("CublasHandle mutex poisoned".to_string())
            })?;
            unsafe {
                self.run_transformer_gpu(&cublas, &view, Some(&eager_meta))?;
            }
        }

        // Commit mid-chunk and chunk-boundary Pool3 checkpoints BEFORE any `!any_final` early return
        // so 64K chunked prefill checkpoints are immediately reusable on subsequent prefix hits!
        for &(cslot, off) in &mid_ckpt_commits {
            self.pool3_bank.mark_committed(cslot, off);
        }
        for &(slot, cslot, off) in &boundary_ckpt_saves {
            self.save_pool3_checkpoint(slot, cslot, off)?;
        }

        if let Some(ref prof) = self.profiler {
            prof.step_end_ev.record(&self.stream)?;
        }

        // Wave 1: Intermediate prefill chunk fast return — skip `lm_head` AND `stream.synchronize()`!
        // Still update DFlash2 SWA context ring if active so long chunked prompts have full context.
        if !any_final {
            if let Some(ref mut prof) = self.profiler {
                prof.step_end_ev.synchronize()?;
                prof.summarize_and_log(
                    self.rank,
                    "prefill_chunk",
                    num_seqs,
                    total_tokens,
                    max_vis,
                    true,
                )?;
            }
            if self.spec_drafter.is_active()
                && ((self.spec_drafter.needs_dflash_aux() && !eager_dflash_aux_ptr.is_null())
                    || (self.spec_drafter.needs_mtp_multi_hidden()
                        && !eager_mtp_hidden_ptr.is_null()))
            {
                let cublas_arc = Arc::clone(&self.cublas);
                let cublas = cublas_arc.lock().map_err(|_| {
                    Sm75Error::Internal("CublasHandle mutex poisoned".to_string())
                })?;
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
                    embed_tokens_tp: self.embed_tokens.as_ptr(),
                    vocab_start: self.vocab_offset as u32,
                    vocab_end: self.vocab_end as u32,
                    lm_head_tp: self.lm_head_tp.raw_weight_ptr(),
                    lm_head_int8: self.lm_head_tp.shared_int8_view(),
                    vocab_size: self.vocab_size as u32,
                    arena: &mut self.arena,
                };
                let p_slots: Vec<u32> = state_indices_usize.iter().map(|&s| s as u32).collect();
                let p_counts: Vec<u32> =
                    plan.sequences.iter().map(|s| s.token_ids.len() as u32).collect();
                if self.spec_drafter.needs_dflash_aux() && !eager_dflash_aux_ptr.is_null() {
                    self.spec_drafter.on_prefill_context(
                        &mut refs,
                        &p_slots,
                        &start_positions,
                        &p_counts,
                        eager_dflash_aux_ptr as *const c_void,
                    )?;
                }
                if self.spec_drafter.needs_mtp_multi_hidden() && !eager_mtp_hidden_ptr.is_null() {
                    let mut p_tokens = Vec::with_capacity(total_tokens);
                    for seq in &plan.sequences {
                        p_tokens.extend_from_slice(&seq.token_ids);
                    }
                    self.spec_drafter.on_prefill_context_with_tokens(
                        &mut refs,
                        &p_slots,
                        &start_positions,
                        &p_counts,
                        eager_mtp_hidden_ptr as *const c_void,
                        Some(&p_tokens),
                    )?;
                }
            }
            self.eager_pins.record_in_flight(&self.stream)?;
            return Ok(ForwardOutput {
                emitted_tokens: vec![Vec::new(); num_seqs],
                accepted_drafts: vec![0; num_seqs],
                committed_slot_idx: vec![0; num_seqs],
                next_drafts: vec![Vec::new(); num_seqs],
                ..Default::default()
            });
        }

        // 4. Read back compact argmax or GPU Top-K (+ exact LSE when requested) outputs.
        let mut local_lse_max = if compute_lse {
            vec![f32::NEG_INFINITY; lm_rows]
        } else {
            Vec::new()
        };
        let mut local_lse_sum_exp = if compute_lse {
            vec![0.0f32; lm_rows]
        } else {
            Vec::new()
        };
        let (raw_ids, raw_vals): (Vec<i32>, Vec<f32>) = if !use_topk_extract {
            let mut ids = vec![0i32; lm_rows];
            let mut vals = vec![f32::NEG_INFINITY; lm_rows];
            unsafe {
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut ids),
                    d_out_ids.as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut vals),
                    d_out_vals.as_ptr(),
                    &self.stream,
                )?;
            }
            self.stream.synchronize()?;
            (ids, vals)
        } else {
            let n = lm_rows * extract_k;
            let mut ids = vec![0i32; n];
            let mut vals = vec![f32::NEG_INFINITY; n];
            unsafe {
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut ids),
                    d_out_topk_ids.as_ref().unwrap().as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut vals),
                    d_out_topk_vals.as_ref().unwrap().as_ptr(),
                    &self.stream,
                )?;
                if compute_lse {
                    self.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut local_lse_max),
                        d_lse_max.as_ref().unwrap().as_ptr(),
                        &self.stream,
                    )?;
                    self.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut local_lse_sum_exp),
                        d_lse_sum_exp.as_ref().unwrap().as_ptr(),
                        &self.stream,
                    )?;
                }
            }
            self.stream.synchronize()?;
            (ids, vals)
        };

        let global_log_z: Option<Vec<f32>> = if compute_lse {
            Some(self.tp_sync.reduce_vocab_lse_batch(
                self.rank as u32,
                &local_lse_max,
                &local_lse_sum_exp,
            ))
        } else {
            None
        };

        if let Some(ref mut prof) = self.profiler {
            let mode = if has_prefill { "prefill" } else { "decode_eager" };
            prof.summarize_and_log(self.rank, mode, num_seqs, total_tokens, max_vis, has_prefill)?;
            if !has_prefill {
                prof.eager_decode_done = true;
            }
        }

        let d_dflash_aux_ptr = eager_dflash_aux_ptr as *const c_void;
        let d_mtp_ptr = eager_mtp_hidden_ptr as *const c_void;

        self.finalize_and_propose(
            plan,
            use_topk_extract,
            lm_rows,
            lm_head_all_rows,
            extract_k,
            &raw_ids,
            &raw_vals,
            global_log_z.as_deref(),
            &state_indices_usize,
            &row_offsets,
            &start_positions,
            d_dflash_aux_ptr,
            d_mtp_ptr,
        )
    }

    fn execute_pool3_ops(&mut self, ops: &[Pool3OpKind]) -> Result<usize> {
        let mut executed = 0usize;
        for op in ops {
            match op {
                Pool3OpKind::Save {
                    ckpt_slot,
                    block_hash,
                    ..
                } => {
                    // Forwarded in PreForward right before `forward_step` captures directly into
                    // `ckpt_slot`: register `block_hash` without running a redundant GPU copy!
                    if *ckpt_slot >= 0 {
                        self.pool3_bank
                            .register_slot_hash(*ckpt_slot as usize, *block_hash);
                        executed += 1;
                    }
                }
                Pool3OpKind::Restore {
                    seq_id,
                    gdn_state_slot,
                    ple_state_slot,
                    ckpt_slot,
                    block_hash,
                    from_host_payload,
                } => {
                    if *ckpt_slot >= 0 {
                        if self.restore_pool3_checkpoint_with_hash(
                            Some(*block_hash),
                            *ckpt_slot as usize,
                            *gdn_state_slot,
                            *ple_state_slot,
                            *from_host_payload,
                        )? {
                            if *gdn_state_slot >= 0 {
                                let slot = (*gdn_state_slot as usize) % self.max_seq_slots;
                                self.clear_non_ckpt_slot_state(slot, *seq_id)?;
                            }
                            executed += 1;
                        }
                    }
                }
                Pool3OpKind::Evict {
                    ckpt_slot,
                    block_hash,
                } => {
                    if *ckpt_slot >= 0 {
                        if self.evict_pool3_checkpoint_with_hash(
                            Some(*block_hash),
                            *ckpt_slot as usize,
                        )? {
                            executed += 1;
                        }
                    }
                }
            }
        }
        Ok(executed)
    }

    fn execute_kv_block_dma(&mut self, ops: &[KvBlockDmaOp]) -> Result<Vec<usize>> {
        if ops.is_empty() {
            return Ok(Vec::new());
        }
        self.runtime.set_device(self.device_id)?;
        let kv_row_bytes: usize = match self.kv_dtype {
            KvCacheDType::Fp16 => 256 * 2,
            KvCacheDType::Fp8 => 256,
            KvCacheDType::Nvfp4 => 144,
        };
        let kv_one_block = QWEN4_QSA_PAGE_SIZE * self.qsa_kv_heads * kv_row_bytes;
        let comp_page_size = (QWEN4_QSA_PAGE_SIZE * self.dcp) / QWEN4_QSA_COMPRESS_RATIO;
        let payload_per_rank = Qwen4FullGpuRunner::kv_block_payload_bytes_per_rank(self);
        let mut copied_per_op = Vec::with_capacity(ops.len());
        let mut any_copied = false;

        for op in ops {
            if op.gpu_block_id < 0 || op.host_ptr_addr == 0 || payload_per_rank == 0 {
                copied_per_op.push(0);
                continue;
            }
            let bid = op.gpu_block_id as usize;
            if (bid as u64) >= self.num_kv_blocks {
                return Err(Sm75Error::InvalidConfig(format!(
                    "KvBlockDmaOp gpu_block_id={bid} >= num_kv_blocks={}",
                    self.num_kv_blocks
                )));
            }
            let rank_base =
                compute_rank_kv_dma_offset(self.rank, self.tp, payload_per_rank, op.byte_len)?;

            let mut host_off = 0usize;
            unsafe {
                for pool in &self.qsa_pools {
                    let k_dev = (pool.k_cache.as_ptr() as *const u8).add(bid * kv_one_block);
                    let v_dev = (pool.v_cache.as_ptr() as *const u8).add(bid * kv_one_block);
                    match op.direction {
                        KvDmaDirection::GpuToCpu => {
                            let h_k = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                kv_one_block,
                            );
                            self.runtime.memcpy_d2h_async(
                                h_k,
                                k_dev as *const c_void,
                                &self.stream,
                            )?;
                            host_off += kv_one_block;

                            let h_v = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                kv_one_block,
                            );
                            self.runtime.memcpy_d2h_async(
                                h_v,
                                v_dev as *const c_void,
                                &self.stream,
                            )?;
                            host_off += kv_one_block;

                            if let Some(ref comp_k) = pool.compressed_k_cache {
                                let comp_bytes = comp_page_size * pool.idx_dim * 2;
                                let c_dev =
                                    (comp_k.as_ptr() as *const u8).add(bid * comp_bytes);
                                let h_c = std::slice::from_raw_parts_mut(
                                    (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                    comp_bytes,
                                );
                                self.runtime.memcpy_d2h_async(
                                    h_c,
                                    c_dev as *const c_void,
                                    &self.stream,
                                )?;
                                host_off += comp_bytes;
                            }
                        }
                        KvDmaDirection::CpuToGpu => {
                            let h_k = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                kv_one_block,
                            );
                            self.runtime.memcpy_h2d_async(
                                k_dev as *mut c_void,
                                h_k,
                                &self.stream,
                            )?;
                            host_off += kv_one_block;

                            let h_v = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                kv_one_block,
                            );
                            self.runtime.memcpy_h2d_async(
                                v_dev as *mut c_void,
                                h_v,
                                &self.stream,
                            )?;
                            host_off += kv_one_block;

                            if let Some(ref comp_k) = pool.compressed_k_cache {
                                let comp_bytes = comp_page_size * pool.idx_dim * 2;
                                let c_dev =
                                    (comp_k.as_ptr() as *const u8).add(bid * comp_bytes);
                                let h_c = std::slice::from_raw_parts(
                                    (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                    comp_bytes,
                                );
                                self.runtime.memcpy_h2d_async(
                                    c_dev as *mut c_void,
                                    h_c,
                                    &self.stream,
                                )?;
                                host_off += comp_bytes;
                            }
                        }
                    }
                }
            }
            any_copied = true;
            copied_per_op.push(host_off);
        }

        if any_copied {
            self.stream.synchronize()?;
        }
        Ok(copied_per_op)
    }

    fn kv_block_payload_bytes_per_rank(&self) -> usize {
        Qwen4FullGpuRunner::kv_block_payload_bytes_per_rank(self)
    }

    fn kv_pool_p2p_layout(&self) -> Option<sm75_core::KvPoolP2pLayout> {
        if self.qsa_pools.is_empty() || self.num_kv_blocks == 0 {
            return None;
        }
        let kv_row_bytes: usize = match self.kv_dtype {
            KvCacheDType::Fp16 => 256 * 2,
            KvCacheDType::Fp8 => 256,
            KvCacheDType::Nvfp4 => 144,
        };
        let kv_one_block_bytes = QWEN4_QSA_PAGE_SIZE * self.qsa_kv_heads * kv_row_bytes;
        let comp_page_size = (QWEN4_QSA_PAGE_SIZE * self.dcp) / QWEN4_QSA_COMPRESS_RATIO;
        let comp_one_block_bytes = self
            .qsa_pools
            .first()
            .and_then(|p| p.compressed_k_cache.as_ref().map(|_| comp_page_size * p.idx_dim * 2))
            .unwrap_or(0);
        let layers = self
            .qsa_pools
            .iter()
            .map(|p| {
                (
                    p.k_cache.as_ptr() as u64,
                    p.v_cache.as_ptr() as u64,
                    p.compressed_k_cache.as_ref().map(|c| c.as_ptr() as u64),
                )
            })
            .collect();
        let pool3_gdn_layers: Vec<(u64, u64)> = self
            .pool3_bank
            .gdn_ssm
            .iter()
            .zip(self.pool3_bank.gdn_conv.iter())
            .map(|(s, c)| (s.as_ptr() as u64, c.as_ptr() as u64))
            .collect();
        let pool3_ple_conv_ptr = self
            .pool3_bank
            .ple_conv
            .as_ref()
            .map(|p| p.as_ptr() as u64);
        Some(sm75_core::KvPoolP2pLayout {
            device_id: self.device_id,
            num_kv_blocks: self.num_kv_blocks,
            kv_one_block_bytes,
            comp_one_block_bytes,
            layers,
            pool3_ckpt_slots: self.pool3_bank.capacity_slots,
            pool3_gdn_ssm_slot_bytes: self.pool3_bank.gdn_ssm_slot_bytes(),
            pool3_gdn_conv_slot_bytes: self.pool3_bank.gdn_conv_slot_bytes(),
            pool3_ple_conv_slot_bytes: self.pool3_bank.ple_conv_slot_bytes(),
            pool3_gdn_layers,
            pool3_ple_conv_ptr,
        })
    }

    fn ensure_pool3_p2p_ready(&mut self) -> Result<()> {
        if self.pool3_bank.capacity_slots == 0 && self.pool3_bank.max_slots > 0 {
            self.runtime.set_device(self.device_id)?;
            self.pool3_bank
                .ensure_slot(&self.runtime, &self.stream, 0)?;
            self.stream.synchronize()?;
        }
        Ok(())
    }

    fn execute_kv_block_p2p_copy(
        &mut self,
        peer: &sm75_core::KvPoolP2pLayout,
        pairs: &[(i32, i32)],
    ) -> Result<usize> {
        if pairs.is_empty() {
            return Ok(0);
        }
        if !self.runtime.has_memcpy_peer_async() {
            return Err(Sm75Error::Internal(
                "cudaMemcpyPeerAsync unavailable for P2P KV copy".to_string(),
            ));
        }
        let Some(local) = self.kv_pool_p2p_layout() else {
            return Ok(0);
        };
        if local.layers.len() != peer.layers.len()
            || local.kv_one_block_bytes != peer.kv_one_block_bytes
            || local.comp_one_block_bytes != peer.comp_one_block_bytes
        {
            return Err(Sm75Error::InvalidConfig(
                "P2P KV pool layout mismatch between source and destination ranks".to_string(),
            ));
        }
        self.runtime.set_device(local.device_id)?;
        self.runtime
            .enable_peer_access(local.device_id, peer.device_id)?;

        let kv_b = local.kv_one_block_bytes;
        let comp_b = local.comp_one_block_bytes;
        let mut total_bytes = 0usize;
        let mut any_enqueued = false;

        // Coalesce contiguous `(src_bid, dst_bid)` runs so we launch large peer copies
        // instead of tens of thousands of tiny per-block transfers.
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for &(src_bid_i32, dst_bid_i32) in pairs {
            if src_bid_i32 < 0 || dst_bid_i32 < 0 {
                continue;
            }
            let src_bid = src_bid_i32 as usize;
            let dst_bid = dst_bid_i32 as usize;
            if (src_bid as u64) >= local.num_kv_blocks || (dst_bid as u64) >= peer.num_kv_blocks {
                return Err(Sm75Error::InvalidConfig(format!(
                    "P2P KV block out of range: src={src_bid}/{} dst={dst_bid}/{}",
                    local.num_kv_blocks, peer.num_kv_blocks
                )));
            }
            if let Some(last) = runs.last_mut() {
                if src_bid == last.0 + last.2 && dst_bid == last.1 + last.2 {
                    last.2 += 1;
                    continue;
                }
            }
            runs.push((src_bid, dst_bid, 1));
        }

        let copy_res: Result<()> = (|| {
            for ((src_k, src_v, src_c), (dst_k, dst_v, dst_c)) in
                local.layers.iter().zip(peer.layers.iter())
            {
                if *src_k == 0 || *src_v == 0 || *dst_k == 0 || *dst_v == 0 {
                    return Err(Sm75Error::InvalidConfig(
                        "P2P KV pool has null K/V base pointer".to_string(),
                    ));
                }
                for &(src_start, dst_start, count) in &runs {
                    let src_kv_off = src_start.checked_mul(kv_b).ok_or_else(|| {
                        Sm75Error::InvalidConfig("P2P src KV offset overflow".to_string())
                    })?;
                    let dst_kv_off = dst_start.checked_mul(kv_b).ok_or_else(|| {
                        Sm75Error::InvalidConfig("P2P dst KV offset overflow".to_string())
                    })?;
                    let run_kv_bytes = count.checked_mul(kv_b).ok_or_else(|| {
                        Sm75Error::InvalidConfig("P2P run KV byte overflow".to_string())
                    })?;
                    unsafe {
                        let s_k = (*src_k as *const u8).add(src_kv_off) as *const c_void;
                        let d_k = (*dst_k as *mut u8).add(dst_kv_off) as *mut c_void;
                        self.runtime.memcpy_peer_async(
                            d_k,
                            peer.device_id,
                            s_k,
                            local.device_id,
                            run_kv_bytes,
                            &self.stream,
                        )?;
                        any_enqueued = true;
                        total_bytes += run_kv_bytes;

                        let s_v = (*src_v as *const u8).add(src_kv_off) as *const c_void;
                        let d_v = (*dst_v as *mut u8).add(dst_kv_off) as *mut c_void;
                        self.runtime.memcpy_peer_async(
                            d_v,
                            peer.device_id,
                            s_v,
                            local.device_id,
                            run_kv_bytes,
                            &self.stream,
                        )?;
                        total_bytes += run_kv_bytes;

                        if let (Some(sc), Some(dc)) = (src_c, dst_c) {
                            if comp_b > 0 {
                                if *sc == 0 || *dc == 0 {
                                    return Err(Sm75Error::InvalidConfig(
                                        "P2P compressed K pool has null base pointer".to_string(),
                                    ));
                                }
                                let src_c_off = src_start.checked_mul(comp_b).ok_or_else(|| {
                                    Sm75Error::InvalidConfig(
                                        "P2P src compressed K offset overflow".to_string(),
                                    )
                                })?;
                                let dst_c_off = dst_start.checked_mul(comp_b).ok_or_else(|| {
                                    Sm75Error::InvalidConfig(
                                        "P2P dst compressed K offset overflow".to_string(),
                                    )
                                })?;
                                let run_c_bytes = count.checked_mul(comp_b).ok_or_else(|| {
                                    Sm75Error::InvalidConfig(
                                        "P2P run compressed K byte overflow".to_string(),
                                    )
                                })?;
                                let s_c = (*sc as *const u8).add(src_c_off) as *const c_void;
                                let d_c = (*dc as *mut u8).add(dst_c_off) as *mut c_void;
                                self.runtime.memcpy_peer_async(
                                    d_c,
                                    peer.device_id,
                                    s_c,
                                    local.device_id,
                                    run_c_bytes,
                                    &self.stream,
                                )?;
                                total_bytes += run_c_bytes;
                            }
                        }
                    }
                }
            }
            Ok(())
        })();
        // Always drain any enqueued peer writes before returning so callers never free
        // destination blocks while an async P2P copy is still in flight.
        if any_enqueued {
            let sync_res = self.stream.synchronize();
            if copy_res.is_ok() {
                sync_res?;
            }
        }
        copy_res?;
        Ok(total_bytes)
    }

    fn execute_pool3_p2p_copy(
        &mut self,
        peer: &sm75_core::KvPoolP2pLayout,
        src_ckpt_slot: i32,
        dst_ckpt_slot: i32,
    ) -> Result<usize> {
        if src_ckpt_slot < 0 || dst_ckpt_slot < 0 {
            return Ok(0);
        }
        if !self.runtime.has_memcpy_peer_async() {
            return Err(Sm75Error::Internal(
                "cudaMemcpyPeerAsync unavailable for Pool 3 P2P copy".to_string(),
            ));
        }
        let Some(local) = self.kv_pool_p2p_layout() else {
            return Ok(0);
        };
        if local.pool3_gdn_layers.len() != peer.pool3_gdn_layers.len()
            || local.pool3_gdn_ssm_slot_bytes != peer.pool3_gdn_ssm_slot_bytes
            || local.pool3_gdn_conv_slot_bytes != peer.pool3_gdn_conv_slot_bytes
            || local.pool3_ple_conv_slot_bytes != peer.pool3_ple_conv_slot_bytes
        {
            return Err(Sm75Error::InvalidConfig(
                "Pool 3 P2P layout mismatch between source and destination ranks".to_string(),
            ));
        }
        let s_idx = src_ckpt_slot as usize;
        let d_idx = dst_ckpt_slot as usize;
        if s_idx >= local.pool3_ckpt_slots || d_idx >= peer.pool3_ckpt_slots {
            return Err(Sm75Error::InvalidConfig(format!(
                "Pool 3 P2P slot out of range: src={s_idx}/{} dst={d_idx}/{}",
                local.pool3_ckpt_slots, peer.pool3_ckpt_slots
            )));
        }
        self.runtime.set_device(local.device_id)?;
        self.runtime
            .enable_peer_access(local.device_id, peer.device_id)?;
        let ssm_b = local.pool3_gdn_ssm_slot_bytes;
        let conv_b = local.pool3_gdn_conv_slot_bytes;
        let ple_b = local.pool3_ple_conv_slot_bytes;
        let mut total_bytes = 0usize;
        let mut any_enqueued = false;
        let copy_res: Result<()> = (|| {
            unsafe {
                for (&(src_s, src_c), &(dst_s, dst_c)) in local
                    .pool3_gdn_layers
                    .iter()
                    .zip(peer.pool3_gdn_layers.iter())
                {
                    if ssm_b > 0 {
                        if src_s == 0 || dst_s == 0 {
                            return Err(Sm75Error::InvalidConfig(
                                "Pool 3 P2P null GDN SSM base ptr".to_string(),
                            ));
                        }
                        let dst_off = d_idx.checked_mul(ssm_b).ok_or_else(|| {
                            Sm75Error::InvalidConfig("Pool 3 P2P GDN SSM dst offset overflow".to_string())
                        })?;
                        let src_off = s_idx.checked_mul(ssm_b).ok_or_else(|| {
                            Sm75Error::InvalidConfig("Pool 3 P2P GDN SSM src offset overflow".to_string())
                        })?;
                        self.runtime.memcpy_peer_async(
                            (dst_s as *mut u8).add(dst_off) as *mut c_void,
                            peer.device_id,
                            (src_s as *const u8).add(src_off) as *const c_void,
                            local.device_id,
                            ssm_b,
                            &self.stream,
                        )?;
                        any_enqueued = true;
                        total_bytes += ssm_b;
                    }
                    if conv_b > 0 {
                        if src_c == 0 || dst_c == 0 {
                            return Err(Sm75Error::InvalidConfig(
                                "Pool 3 P2P null GDN conv base ptr".to_string(),
                            ));
                        }
                        let dst_off = d_idx.checked_mul(conv_b).ok_or_else(|| {
                            Sm75Error::InvalidConfig("Pool 3 P2P GDN conv dst offset overflow".to_string())
                        })?;
                        let src_off = s_idx.checked_mul(conv_b).ok_or_else(|| {
                            Sm75Error::InvalidConfig("Pool 3 P2P GDN conv src offset overflow".to_string())
                        })?;
                        self.runtime.memcpy_peer_async(
                            (dst_c as *mut u8).add(dst_off) as *mut c_void,
                            peer.device_id,
                            (src_c as *const u8).add(src_off) as *const c_void,
                            local.device_id,
                            conv_b,
                            &self.stream,
                        )?;
                        any_enqueued = true;
                        total_bytes += conv_b;
                    }
                }
                if ple_b > 0 {
                    if let (Some(src_p), Some(dst_p)) =
                        (local.pool3_ple_conv_ptr, peer.pool3_ple_conv_ptr)
                    {
                        if src_p == 0 || dst_p == 0 {
                            return Err(Sm75Error::InvalidConfig(
                                "Pool 3 P2P null PLE conv base ptr".to_string(),
                            ));
                        }
                        let dst_off = d_idx.checked_mul(ple_b).ok_or_else(|| {
                            Sm75Error::InvalidConfig("Pool 3 P2P PLE conv dst offset overflow".to_string())
                        })?;
                        let src_off = s_idx.checked_mul(ple_b).ok_or_else(|| {
                            Sm75Error::InvalidConfig("Pool 3 P2P PLE conv src offset overflow".to_string())
                        })?;
                        self.runtime.memcpy_peer_async(
                            (dst_p as *mut u8).add(dst_off) as *mut c_void,
                            peer.device_id,
                            (src_p as *const u8).add(src_off) as *const c_void,
                            local.device_id,
                            ple_b,
                            &self.stream,
                        )?;
                        any_enqueued = true;
                        total_bytes += ple_b;
                    }
                }
            }
            Ok(())
        })();
        if any_enqueued {
            let sync_res = self.stream.synchronize();
            if copy_res.is_ok() {
                sync_res?;
            }
        }
        copy_res?;
        Ok(total_bytes)
    }

    fn commit_pool3_p2p_slot(&mut self, ckpt_slot: i32, block_hash: u64, token_offset: i32) {
        if ckpt_slot >= 0 && (ckpt_slot as usize) < self.pool3_bank.capacity_slots {
            self.pool3_bank
                .mark_committed_with_hash(ckpt_slot as usize, token_offset, Some(block_hash));
        }
    }

    fn drain_pool3_gpu_checkpoints(&mut self) -> Result<usize> {
        self.pool3_bank
            .drain_all_active_slots(&self.runtime, &self.stream)
    }

    fn set_grammar_mask_hook(&mut self, hook: Option<&GrammarMaskHook>) -> Result<()> {
        self.grammar_mask_hook = hook.filter(|h| h.has_any_mask()).cloned();
        Ok(())
    }

    fn pack_cache_status(&self) -> Option<PackCacheStatus> {
        self.pack_cache_status.clone()
    }
}

/* ========================================================================= */
/* 5. Layer Loader Helpers & Stochastic Sampler                              */
/* ========================================================================= */

fn load_ple_norm_f16(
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
fn load_hc_block(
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
            decode_linear_row_ranges_f16(inspector, &w_down_name, &[(0, QWEN4_HC_LOWRANK)])?;
        if has_inject {
            let (w_inj, _, _) = decode_linear_row_ranges_f16(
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
            decode_linear_row_ranges_host(inspector, &w_down_name, &[(0, QWEN4_HC_LOWRANK)])?;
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
            let (w_inj_f16, _, _) = decode_linear_row_ranges_f16(
                inspector,
                &format!("{prefix}.block_inject_weight.weight"),
                &[(0, QWEN4_HC_COUNT)],
            )?;
            Some(upload_f16(runtime, &w_inj_f16)?)
        } else {
            None
        };
        let (w_up_host, up_n, up_k) =
            decode_linear_row_ranges_host(inspector, &w_up_name, &[(0, QWEN4_HC_HIDDEN)])?;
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

#[allow(clippy::too_many_arguments)]
fn load_gdn_layer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    rank: usize,
    q_h: usize,
    v_h: usize,
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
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
        decode_linear_row_ranges_f16(inspector, &format!("{prefix}in_proj_a.weight"), &a_range)?;
    let (b_f16, _, _) =
        decode_linear_row_ranges_f16(inspector, &format!("{prefix}in_proj_b.weight"), &a_range)?;

    let in_proj = if dense_quant == DenseQuantMode::Fp16 {
        let (mut all_proj, _, _) =
            decode_linear_row_ranges_f16(inspector, &qkv_name, &qkv_ranges)?;
        let (z_f16, _, _) = decode_linear_row_ranges_f16(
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
            decode_linear_row_ranges_host(inspector, &qkv_name, &qkv_ranges)?;
        let (z_host, z_n, z_k) = decode_linear_row_ranges_host(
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
            let in_proj_qkvz = quantize_and_upload_dense_weight(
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
            let in_proj_qkv = quantize_and_upload_dense_weight(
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
            let in_proj_z = quantize_and_upload_dense_weight(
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
        decode_linear_row_ranges_f16(inspector, &format!("{prefix}conv1d.weight"), &qkv_ranges)?;
    let conv1d = upload_f16(runtime, &conv_f16)?;

    let (a_log_all, _) = inspector.read_tensor_as_f32(&format!("{prefix}A_log"))?;
    let a_log = upload_f32(runtime, &a_log_all[rank * v_h..(rank + 1) * v_h])?;

    let (dt_all, _) = inspector.read_tensor_as_f32(&format!("{prefix}dt_bias"))?;
    let dt_bias = upload_f32(runtime, &dt_all[rank * v_h..(rank + 1) * v_h])?;

    let (norm_w, _) = load_full_f16(inspector, runtime, &format!("{prefix}norm.weight"))?;

    let out_name = format!("{prefix}out_proj.weight");
    let (out_host, out_n, out_k) =
        decode_linear_cols_host(inspector, &out_name, rank * v_span, (rank + 1) * v_span)?;
    let out_proj = quantize_and_upload_dense_weight(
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
    )?;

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
fn load_qsa_layer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    rank: usize,
    q_h: usize,
    kv_rank: usize,
    kv_h: usize,
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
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
    let (o_host, o_n, o_k) =
        decode_linear_cols_host(inspector, &o_name, rank * o_cols, (rank + 1) * o_cols)?;
    let o_proj = quantize_and_upload_dense_weight(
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
    )?;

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
            decode_linear_row_ranges_f16(inspector, qk_name, &[(0, total_idx_rows)])?;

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

    let qkv = if dense_quant == DenseQuantMode::Fp16 {
        let (mut qkv_cat, _, _) = decode_linear_row_ranges_f16(
            inspector,
            &q_name,
            &[(rank * q_rows, (rank + 1) * q_rows)],
        )?;
        let (k_f16, _, _) = decode_linear_row_ranges_f16(inspector, &k_name, &kv_range)?;
        let (v_f16, _, _) = decode_linear_row_ranges_f16(inspector, &v_name, &kv_range)?;
        qkv_cat.extend_from_slice(&k_f16);
        qkv_cat.extend_from_slice(&v_f16);
        if let Some(ref iqk_f16) = idx_qk_f16 {
            qkv_cat.extend_from_slice(iqk_f16);
        }
        QsaQkvWeights::FusedFp16 {
            qkv_proj: upload_f16(runtime, &qkv_cat)?,
        }
    } else {
        let (q_host, q_n, q_k) = decode_linear_row_ranges_host(
            inspector,
            &q_name,
            &[(rank * q_rows, (rank + 1) * q_rows)],
        )?;
        let (k_host, k_n, k_k) = decode_linear_row_ranges_host(inspector, &k_name, &kv_range)?;
        let (v_host, v_n, v_k) = decode_linear_row_ranges_host(inspector, &v_name, &kv_range)?;
        let index_qk_proj_fp16 = idx_qk_f16
            .as_deref()
            .map(|vals| upload_f16(runtime, vals))
            .transpose()?;
        let qkv_name = format!("{prefix}qkv_proj.weight");
        let qkv_n = q_n + k_n + v_n;
        if q_k == k_k && k_k == v_k && !should_never_quantize_tensor(&qkv_name, qkv_n, q_k) {
            let qkv_host =
                SlicedWeightHost::concat(SlicedWeightHost::concat(q_host, k_host), v_host);
            let qkv_proj = quantize_and_upload_dense_weight(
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
            let q_proj = quantize_and_upload_dense_weight(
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
            let k_proj = quantize_and_upload_dense_weight(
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
            let v_proj = quantize_and_upload_dense_weight(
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

#[allow(clippy::too_many_arguments)]
fn load_moe_nvfp4_layer(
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
) -> Result<MoeLayerWeights> {
    // Fuse `router_gate [256, 2048]` + `shared_expert_gate [1, 2048]` into `[257, 2048]`!
    let (mut router_cat, _, _) = decode_linear_row_ranges_f16(
        inspector,
        &format!("{prefix}gate.weight"),
        &[(0, 256)],
    )?;
    let (sg_f16, _, _) = decode_linear_row_ranges_f16(
        inspector,
        &format!("{prefix}shared_expert_gate.weight"),
        &[(0, 1)],
    )?;
    router_cat.extend_from_slice(&sg_f16);
    let router_and_shared_gate = upload_f16(runtime, &router_cat)?;

    let k_h = QWEN4_HIDDEN_SIZE;
    let w13_n = 2 * local_inter;
    let w13_k_bytes = k_h / 2;
    let w13_g_k = k_h / 16;

    let w2_n = k_h;
    let w2_k_bytes = local_inter / 2;
    let w2_g_k = local_inter / 16;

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

    for local_e in 0..num_local_experts {
        let global_e = expert_start + local_e;
        let ep = format!("{prefix}experts.{global_e}.");

        let (gw, _) = inspector.read_tensor_bytes(&format!("{ep}gate_proj.weight"))?;
        let (gs, _) = inspector.read_tensor_bytes(&format!("{ep}gate_proj.weight_scale"))?;
        let gs2 = read_scalar_f32(inspector, &format!("{ep}gate_proj.weight_scale_2"))?;

        let (uw, _) = inspector.read_tensor_bytes(&format!("{ep}up_proj.weight"))?;
        let (us, _) = inspector.read_tensor_bytes(&format!("{ep}up_proj.weight_scale"))?;
        let us2 = read_scalar_f32(inspector, &format!("{ep}up_proj.weight_scale_2"))?;

        let gw_sl = &gw[inter_start * w13_k_bytes..(inter_start + local_inter) * w13_k_bytes];
        let uw_sl = &uw[inter_start * w13_k_bytes..(inter_start + local_inter) * w13_k_bytes];
        w13_raw.extend_from_slice(gw_sl);
        w13_raw.extend_from_slice(uw_sl);

        let gs_sl = &gs[inter_start * w13_g_k..(inter_start + local_inter) * w13_g_k];
        let us_sl = &us[inter_start * w13_g_k..(inter_start + local_inter) * w13_g_k];
        let (cat_s, s2_fused) = fuse_nvfp4_w13_scales(gs_sl, gs2, us_sl, us2);
        if build_vec4 {
            w13_scale_raw_all.extend_from_slice(&cat_s);
        }
        let transformed_w13_s = transform_humming_nvfp4_weight_scale(&cat_s, w13_n, w13_g_k)?;
        w13_scale_all.extend_from_slice(&transformed_w13_s);
        w13_scale2_all.push(s2_fused);

        let (dw, dmeta) = inspector.read_tensor_bytes(&format!("{ep}down_proj.weight"))?;
        let (ds, _) = inspector.read_tensor_bytes(&format!("{ep}down_proj.weight_scale"))?;
        let ds2 = read_scalar_f32(inspector, &format!("{ep}down_proj.weight_scale_2"))?;

        let full_w2_k_bytes = dmeta.shape[1];
        let full_w2_g_k = (full_w2_k_bytes * 2) / 16;
        if inter_start == 0 && w2_k_bytes == full_w2_k_bytes {
            w2_raw.extend_from_slice(dw);
            if build_vec4 {
                w2_scale_raw_all.extend_from_slice(ds);
            }
            let transformed_w2_s = transform_humming_nvfp4_weight_scale(ds, w2_n, w2_g_k)?;
            w2_scale_all.extend_from_slice(&transformed_w2_s);
        } else {
            let mut ds_sliced = Vec::with_capacity(w2_n * w2_g_k);
            let col_b0 = inter_start / 2;
            let col_b1 = col_b0 + w2_k_bytes;
            let g0 = inter_start / 16;
            let g1 = g0 + w2_g_k;
            for r in 0..w2_n {
                w2_raw.extend_from_slice(
                    &dw[r * full_w2_k_bytes + col_b0..r * full_w2_k_bytes + col_b1],
                );
                ds_sliced.extend_from_slice(&ds[r * full_w2_g_k + g0..r * full_w2_g_k + g1]);
            }
            if build_vec4 {
                w2_scale_raw_all.extend_from_slice(&ds_sliced);
            }
            let transformed_w2_s =
                transform_humming_nvfp4_weight_scale(&ds_sliced, w2_n, w2_g_k)?;
            w2_scale_all.extend_from_slice(&transformed_w2_s);
        }
        w2_scale2_all.push(ds2);
    }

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
            stream.synchronize()?;
            (Some(d_v4), Some(d_sv4))
        } else {
            stream.synchronize()?;
            (None, None)
        };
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
            stream.synchronize()?;
            (Some(d_v4), Some(d_sv4))
        } else {
            stream.synchronize()?;
            (None, None)
        };
        (d_dst, v4, sv4)
    };

    let w13_scale = upload_bytes(runtime, &w13_scale_all)?;
    let w13_scale2 = upload_f32(runtime, &w13_scale2_all)?;
    let w2_scale = upload_bytes(runtime, &w2_scale_all)?;
    let w2_scale2 = upload_f32(runtime, &w2_scale2_all)?;

    let sh_range = [(shared_inter_start, shared_inter_start + shared_inter_local)];
    let (sh_g_host, _, _) = decode_linear_row_ranges_host(
        inspector,
        &format!("{prefix}shared_expert.gate_proj.weight"),
        &sh_range,
    )?;
    let (sh_u_host, _, _) = decode_linear_row_ranges_host(
        inspector,
        &format!("{prefix}shared_expert.up_proj.weight"),
        &sh_range,
    )?;
    let sh_w13_host = SlicedWeightHost::concat(sh_g_host, sh_u_host);
    let shared_w13 = quantize_and_upload_dense_weight(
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
    let (sh_d_host, sh_d_n, sh_d_k) = decode_linear_cols_host(
        inspector,
        &sh_down_name,
        shared_inter_start,
        shared_inter_start + shared_inter_local,
    )?;
    let shared_w2 = quantize_and_upload_dense_weight(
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
fn load_moe_fp8_layer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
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
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
) -> Result<MoeLayerWeights> {
    // Router gate & shared expert gate are permanently FP16 (Category 1 never-quantize lock).
    let (mut router_cat, _, _) = decode_linear_row_ranges_f16(
        inspector,
        &format!("{prefix}gate.weight"),
        &[(0, 256)],
    )?;
    let (sg_f16, _, _) = decode_linear_row_ranges_f16(
        inspector,
        &format!("{prefix}shared_expert_gate.weight"),
        &[(0, 1)],
    )?;
    router_cat.extend_from_slice(&sg_f16);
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
        let gate_bank = inspector.load_fp8_expert_bank_int8_g128(
            &experts_prefix,
            "gate_proj",
            &expert_ids,
            fp8_block_size,
            has_humming_int8,
            int8_sqnr_min_db,
        )?;
        let up_bank = inspector.load_fp8_expert_bank_int8_g128(
            &experts_prefix,
            "up_proj",
            &expert_ids,
            fp8_block_size,
            has_humming_int8,
            int8_sqnr_min_db,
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
                let (wb, wm) = inspector.read_tensor_bytes(&wn)?;
                let (sb, sm) = inspector.read_tensor_bytes(&sn)?;
                let cols = wm.shape[1];
                let w_sl = wb[inter_start * cols..(inter_start + local_inter) * cols].to_vec();
                let (s_sl, s_shape) = if sm.shape.len() == 2 {
                    let sr = sm.shape[0].max(1);
                    let sc = sm.shape[1].max(1);
                    let br = wm.shape[0].div_ceil(sr).max(1);
                    let r0 = inter_start / br;
                    let r1 = (inter_start + local_inter).div_ceil(br).min(sr);
                    let esz = sm.dtype.element_bytes();
                    (
                        sb[r0 * sc * esz..r1 * sc * esz].to_vec(),
                        vec![r1.saturating_sub(r0).max(1), sc],
                    )
                } else {
                    (sb.to_vec(), sm.shape.clone())
                };
                dst.push((w_sl, s_sl, sm.dtype, s_shape, wn));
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
                decode_linear_row_ranges_f16(inspector, &format!("{ep}gate_proj.weight"), &range)?;
            let (u_f16, _, _) =
                decode_linear_row_ranges_f16(inspector, &format!("{ep}up_proj.weight"), &range)?;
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
                    decode_linear_cols_f16(inspector, &dn, inter_start, inter_start + local_inter)?;
                all_f16.extend_from_slice(&d_f16);
            }
            quant_summary.fp16_fallback_tensors += num_local_experts;
            (None, None, false, Some(upload_f16(runtime, &all_f16)?))
        } else {
            let w2_bank = if is_full_inter {
                inspector.load_fp8_expert_bank_int8_g128(
                    &experts_prefix,
                    "down_proj",
                    &expert_ids,
                    fp8_block_size,
                    has_humming_int8,
                    int8_sqnr_min_db,
                )?
            } else {
                let mut down_slices: Vec<(Vec<u8>, Vec<u8>, SafeDType, Vec<usize>, String)> =
                    Vec::with_capacity(num_local_experts);
                for &gid in &expert_ids {
                    let wn = format!("{experts_prefix}.{gid}.down_proj.weight");
                    let sn = inspector.resolve_fp8_scale_name(&wn).ok_or_else(|| {
                        Sm75Error::Loader(format!("FP8 expert '{wn}' missing scale tensor"))
                    })?;
                    let (wb, wm) = inspector.read_tensor_bytes(&wn)?;
                    let (sb, sm) = inspector.read_tensor_bytes(&sn)?;
                    let rows = wm.shape[0];
                    let cols = wm.shape[1];
                    let mut w_sl = Vec::with_capacity(rows * local_inter);
                    for r in 0..rows {
                        w_sl.extend_from_slice(
                            &wb[r * cols + inter_start..r * cols + inter_start + local_inter],
                        );
                    }
                    let (s_sl, s_shape) = if sm.shape.len() == 2 {
                        let sr = sm.shape[0].max(1);
                        let sc = sm.shape[1].max(1);
                        let bc = cols.div_ceil(sc).max(1);
                        let c0 = inter_start / bc;
                        let c1 = (inter_start + local_inter).div_ceil(bc).min(sc);
                        let esz = sm.dtype.element_bytes();
                        let new_sc = c1.saturating_sub(c0).max(1);
                        let mut out_s = Vec::with_capacity(sr * new_sc * esz);
                        for r in 0..sr {
                            out_s.extend_from_slice(
                                &sb[(r * sc + c0) * esz..(r * sc + c1) * esz],
                            );
                        }
                        (out_s, vec![sr, new_sc])
                    } else {
                        (sb.to_vec(), sm.shape.clone())
                    };
                    down_slices.push((w_sl, s_sl, sm.dtype, s_shape, wn));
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
                        decode_linear_cols_f16(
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

    // 3. Shared Expert (reuses Wave R1-B.2 Turbo single-copy INT8 Group128 dense path).
    let sh_range = [(shared_inter_start, shared_inter_start + shared_inter_local)];
    let (sh_g_host, _, _) = decode_linear_row_ranges_host(
        inspector,
        &format!("{prefix}shared_expert.gate_proj.weight"),
        &sh_range,
    )?;
    let (sh_u_host, _, _) = decode_linear_row_ranges_host(
        inspector,
        &format!("{prefix}shared_expert.up_proj.weight"),
        &sh_range,
    )?;
    let sh_w13_host = SlicedWeightHost::concat(sh_g_host, sh_u_host);
    let shared_w13 = quantize_and_upload_dense_weight(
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
    let (sh_d_host, sh_d_n, sh_d_k) = decode_linear_cols_host(
        inspector,
        &sh_down_name,
        shared_inter_start,
        shared_inter_start + shared_inter_local,
    )?;
    let shared_w2 = quantize_and_upload_dense_weight(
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
fn read_tensor_flat_f16(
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

fn read_opt_tensor_flat_f16(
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
pub(crate) fn load_qwen_vision_transformer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Arc<Sm75AotLibrary>,
    device_id: i32,
    visual_prefix: Option<&str>,
    default_out_hidden: usize,
    max_images_per_prompt: u32,
) -> Result<Option<Qwen3VisionTransformer>> {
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
    let vit = vit.with_max_images(max_images_per_prompt.clamp(1, 8))?;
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

    let gpu_weights =
        VisionGpuWeights::upload_from_host_on_device(runtime, &geom, &host_weights, device_id)?;
    let vit = vit.with_gpu_backend_on_device(
        Arc::clone(runtime),
        Arc::clone(aot),
        gpu_weights,
        DEFAULT_VIT_ARENA_BYTES,
        device_id,
    )?;
    Ok(Some(vit))
}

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
        weights.truncate(keep.max(1));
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
mod tests {
    use super::*;
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;
    use sm75_loader::{encode_safetensors_bytes, f16_bits_to_f32};

    #[test]
    fn fp8_e4m3fn_roundtrip_and_w13_scale_fusion_exact() {
        for &val in &[0.0f32, 0.015625, 0.25, 1.0, 1.5, 6.0, 64.0, 448.0, -3.5] {
            let enc = f32_to_fp8_e4m3fn(val);
            let dec = fp8_e4m3fn_to_f32(enc);
            assert!(
                (dec - val).abs() <= 1e-5,
                "FP8 E4M3FN mismatch for {val}: enc={enc:#x} dec={dec}"
            );
        }

        let gate_s = [f32_to_fp8_e4m3fn(4.0), f32_to_fp8_e4m3fn(2.0)];
        let up_s = [f32_to_fp8_e4m3fn(8.0), f32_to_fp8_e4m3fn(1.0)];
        let (fused, s2) = fuse_nvfp4_w13_scales(&gate_s, 0.25, &up_s, 0.50);
        assert!((s2 - 0.50).abs() < 1e-7);
        assert!((fp8_e4m3fn_to_f32(fused[0]) * s2 - 1.0).abs() < 1e-4);
        assert!((fp8_e4m3fn_to_f32(fused[1]) * s2 - 0.5).abs() < 1e-4);
        assert!((fp8_e4m3fn_to_f32(fused[2]) * s2 - 4.0).abs() < 1e-4);
        assert!((fp8_e4m3fn_to_f32(fused[3]) * s2 - 0.5).abs() < 1e-4);
    }

    #[test]
    fn real_ple_disk_table_exact_ngram_hash_and_numeric_shard_sort() {
        let tmp_dir =
            std::env::temp_dir().join(format!("sm75_real_ple_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let mut shard_bufs: Vec<(String, Vec<u8>)> = Vec::new();
        for s in 0..11usize {
            let mut data = Vec::with_capacity(4 * 4);
            for r in 0..4usize {
                let global_row = (s * 4 + r) as f32;
                let fp8_val = f32_to_fp8_e4m3fn((global_row + 1.0) * 0.25);
                data.extend_from_slice(&[fp8_val; 4]);
            }
            shard_bufs.push((
                format!(
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
                ),
                data,
            ));
        }

        let mults: [i64; 3] = [13, 29, 47];
        let offsets: [i64; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];
        let sizes: [i64; 16] = [2; 16];
        let w_scale: [f32; 1] = [2.0];

        let mut entries: Vec<(&str, SafeDType, &[usize], &[u8])> = Vec::new();
        for (name, data) in &shard_bufs {
            entries.push((name.as_str(), SafeDType::F8E4M3, &[4, 4], data.as_slice()));
        }
        entries.push((
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
            SafeDType::F32,
            &[1],
            bytemuck::cast_slice(&w_scale),
        ));
        entries.push((
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
            SafeDType::I64,
            &[3],
            bytemuck::cast_slice(&mults),
        ));
        entries.push((
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
            SafeDType::I64,
            &[16],
            bytemuck::cast_slice(&offsets),
        ));
        entries.push((
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
            SafeDType::I64,
            &[16],
            bytemuck::cast_slice(&sizes),
        ));

        let st_bytes = encode_safetensors_bytes(&entries, None);
        std::fs::write(tmp_dir.join("model.safetensors"), &st_bytes).unwrap();

        let table = RealPleDiskTable::open(&tmp_dir).unwrap();
        assert_eq!(table.shard_count(), 11);
        assert_eq!(table.total_rows(), 44);
        assert_eq!(table.embed_dim(), 64);

        let mut hist = [QWEN4_EOS_TOKEN_ID, QWEN4_EOS_TOKEN_ID];
        let mut out = Vec::new();
        table
            .gather_tokens_into(&[100, 200], &mut hist, &mut out)
            .unwrap();
        assert_eq!(out.len(), 2 * 64);
        assert_eq!(hist, [200, 100]);

        // Verify stateless `gather_tokens_from_prev2` matches `gather_tokens_into` bit-for-bit!
        let mut out_stateless = Vec::new();
        table
            .gather_tokens_from_prev2(
                &[100, 200],
                0,
                [DEFAULT_PLE_PAD_TOKEN_ID, DEFAULT_PLE_PAD_TOKEN_ID],
                &mut out_stateless,
            )
            .unwrap();
        assert_eq!(out_stateless, out);

        let mixed0 = 100i64.wrapping_mul(13) ^ QWEN4_EOS_TOKEN_ID.wrapping_mul(29);
        let row0 = (offsets[0] + mixed0.rem_euclid(sizes[0])) as usize;
        let expected0 = fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn((row0 as f32 + 1.0) * 0.25)) * 2.0;
        assert!((f16_bits_to_f32(out[0]) - expected0).abs() < 1e-2);

        out.clear();
        table
            .gather_tokens_into(&[QWEN4_EOS_TOKEN_ID as u32, 300], &mut hist, &mut out)
            .unwrap();
        out_stateless.clear();
        table
            .gather_tokens_from_prev2(
                &[QWEN4_EOS_TOKEN_ID as u32, 300],
                2,
                [100, 200],
                &mut out_stateless,
            )
            .unwrap();
        assert_eq!(out_stateless, out);

        let mixed_eos = QWEN4_EOS_TOKEN_ID.wrapping_mul(13) ^ 200i64.wrapping_mul(29);
        let row_eos = (offsets[0] + mixed_eos.rem_euclid(sizes[0])) as usize;
        let exp_eos = fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn((row_eos as f32 + 1.0) * 0.25)) * 2.0;
        assert!((f16_bits_to_f32(out[0]) - exp_eos).abs() < 1e-2);

        let mixed_after = 300i64.wrapping_mul(13) ^ QWEN4_EOS_TOKEN_ID.wrapping_mul(29);
        let row_after = (offsets[0] + mixed_after.rem_euclid(sizes[0])) as usize;
        let exp_after =
            fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn((row_after as f32 + 1.0) * 0.25)) * 2.0;
        assert!((f16_bits_to_f32(out[64]) - exp_after).abs() < 1e-2);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn real_ple_eos_token_id_config_json_and_prefill_decode_reset_parity() {
        let tmp_dir =
            std::env::temp_dir().join(format!("sm75_real_ple_eos_parity_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        // Build a small synthetic PLE table with distinct row values so any 1-row hash
        // mismatch immediately flips FP16 output bits!
        let mut shard0 = Vec::with_capacity(64 * 4);
        for r in 0..64usize {
            let fp8_val = f32_to_fp8_e4m3fn((r as f32 + 1.0) * 0.5);
            shard0.extend_from_slice(&[fp8_val; 4]);
        }
        let mults: [i64; 3] = [13, 29, 47];
        let offsets: [i64; 16] = [
            0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60,
        ];
        let sizes: [i64; 16] = [4; 16];
        let w_scale: [f32; 1] = [1.0];
        let entries: Vec<(&str, SafeDType, &[usize], &[u8])> = vec![
            (
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                SafeDType::F8E4M3,
                &[64, 4],
                shard0.as_slice(),
            ),
            (
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
                SafeDType::F32,
                &[1],
                bytemuck::cast_slice(&w_scale),
            ),
            (
                "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
                SafeDType::I64,
                &[3],
                bytemuck::cast_slice(&mults),
            ),
            (
                "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
                SafeDType::I64,
                &[16],
                bytemuck::cast_slice(&offsets),
            ),
            (
                "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
                SafeDType::I64,
                &[16],
                bytemuck::cast_slice(&sizes),
            ),
        ];
        let st_bytes = encode_safetensors_bytes(&entries, None);
        std::fs::write(tmp_dir.join("model.safetensors"), &st_bytes).unwrap();

        // 1. Missing config.json -> falls back to DEFAULT_PLE_PAD_TOKEN_ID (248_046 = <|im_end|>), NOT 248_044!
        assert_eq!(QWEN4_EOS_TOKEN_ID, 248_046);
        assert_eq!(read_ple_eos_token_id(&tmp_dir), 248_046);

        // 2. Top-level array `eos_token_id: [248046, 248044]` -> picks primary 248_046.
        std::fs::write(
            tmp_dir.join("config.json"),
            r#"{"eos_token_id": [248046, 248044]}"#,
        )
        .unwrap();
        assert_eq!(read_ple_eos_token_id(&tmp_dir), 248_046);

        // 3. Multimodal `text_config.eos_token_id` scalar overrides top-level.
        std::fs::write(
            tmp_dir.join("config.json"),
            r#"{"eos_token_id": 248044, "text_config": {"eos_token_id": 248046}}"#,
        )
        .unwrap();
        let table = RealPleDiskTable::open(&tmp_dir).unwrap();
        assert_eq!(table.eos_token_id(), 248_046);

        // 4. Full prefill vs token-by-token decode parity across pos=0,1,2, turn-boundary
        //    <|im_end|> (248_046) resets, non-reset <|endoftext|> (248_044), AND rayon >= 256 path!
        let mut seq: Vec<u32> = vec![
            151_644,
            872,
            198,
            42,
            248_046, // <|im_end|> turn-boundary reset!
            198,
            151_644,
            77_091,
            248_044, // <|endoftext|> is NOT eos_token_id=248_046 -> must NOT reset!
            999,
            248_046, // second <|im_end|> reset
            1001,
            1002,
        ];
        // Extend past 256 tokens to exercise rayon parallel prefill path as well.
        for i in 0..260u32 {
            seq.push(if i % 37 == 0 { 248_046 } else { 2000 + i });
        }

        let mut prefill_out = Vec::new();
        let mut hist = [248_046i64, 248_046i64];
        table
            .gather_tokens_into(&seq, &mut hist, &mut prefill_out)
            .unwrap();

        let embed_dim = table.embed_dim();
        assert_eq!(prefill_out.len(), seq.len() * embed_dim);

        let mut decode_out = Vec::new();
        for pos in 0..seq.len() {
            let prev2 = match pos {
                0 => [DEFAULT_PLE_PAD_TOKEN_ID, DEFAULT_PLE_PAD_TOKEN_ID],
                1 => [DEFAULT_PLE_PAD_TOKEN_ID, seq[0]],
                _ => [seq[pos - 2], seq[pos - 1]],
            };
            table
                .gather_tokens_from_prev2(&[seq[pos]], pos as u32, prev2, &mut decode_out)
                .unwrap();
        }
        assert_eq!(
            decode_out, prefill_out,
            "PLE decode gather_tokens_from_prev2 must match prefill gather_tokens_into bit-for-bit across 248_046 resets"
        );

        // 5. Verify custom non-248046 eos_token_id in config.json does NOT falsely remap 248_046 in decode!
        std::fs::write(tmp_dir.join("config.json"), r#"{"eos_token_id": 7777}"#).unwrap();
        let table_custom = RealPleDiskTable::open(&tmp_dir).unwrap();
        assert_eq!(table_custom.eos_token_id(), 7777);
        let custom_seq = [10u32, 248_046, 20, 7777, 30, 40];
        let mut c_prefill = Vec::new();
        let mut c_hist = [7777i64, 7777i64];
        table_custom
            .gather_tokens_into(&custom_seq, &mut c_hist, &mut c_prefill)
            .unwrap();
        let mut c_decode = Vec::new();
        for pos in 0..custom_seq.len() {
            let prev2 = match pos {
                0 => [DEFAULT_PLE_PAD_TOKEN_ID, DEFAULT_PLE_PAD_TOKEN_ID],
                1 => [DEFAULT_PLE_PAD_TOKEN_ID, custom_seq[0]],
                _ => [custom_seq[pos - 2], custom_seq[pos - 1]],
            };
            table_custom
                .gather_tokens_from_prev2(&[custom_seq[pos]], pos as u32, prev2, &mut c_decode)
                .unwrap();
        }
        assert_eq!(c_decode, c_prefill);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn spec_verify_and_decode_graph_bucket_keys_exact() {
        // 0 drafts accepted
        let (em0, acc0, b0, idx0) = verify_draft_rows(&[99, 10, 20, 30], &[1, 2, 3]);
        assert_eq!((em0, acc0, b0, idx0), (vec![99], 0, 99, 0));
        // 2 drafts accepted + bonus
        let (em2, acc2, b2, idx2) = verify_draft_rows(&[1, 2, 77, 88], &[1, 2, 3]);
        assert_eq!((em2, acc2, b2, idx2), (vec![1, 2, 77], 2, 77, 2));
        // All 7 drafts accepted + bonus
        let (em7, acc7, b7, idx7) =
            verify_draft_rows(&[10, 11, 12, 13, 14, 15, 16, 42], &[10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(
            (em7, acc7, b7, idx7),
            (vec![10, 11, 12, 13, 14, 15, 16, 42], 7, 42, 7)
        );

        // Collision-free unbounded bucket key encoding (1 bucket serves 1..max_model_len!)
        let k1 = encode_decode_graph_bucket_key(1, 1, false, false);
        let k2 = encode_decode_graph_bucket_key(8, 1, true, false);
        let k3 = encode_decode_graph_bucket_key(4, 4, false, false);
        let k4 = encode_decode_graph_bucket_key(8, 1, true, true);
        let uniq: HashSet<usize> = [k1, k2, k3, k4].into_iter().collect();
        assert_eq!(uniq.len(), 4);
    }

    #[test]
    fn tp_sync_state_exchanges_p2p_ptrs_and_reduces_vocab_argmax_across_4_threads() {
        let sync = TpSyncState::new(4);
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let s = Arc::clone(&sync);
            handles.push(std::thread::spawn(move || {
                let (bufs, flags) =
                    s.register_and_exchange_p2p(rank, 0x1000 + rank as u64, 0x2000 + rank as u64);
                assert_eq!(bufs, vec![0x1000, 0x1001, 0x1002, 0x1003]);
                assert_eq!(flags, vec![0x2000, 0x2001, 0x2002, 0x2003]);

                let local_ids = [(rank * 62080 + 7) as i32, (rank * 62080 + 42) as i32];
                let local_vals = [
                    if rank == 2 { 9.5f32 } else { 1.0 + rank as f32 },
                    if rank == 1 { 7.25f32 } else { -2.0 + rank as f32 },
                ];
                let best = s.reduce_vocab_argmax(rank, &local_ids, &local_vals);
                assert_eq!(best[0].0, (2 * 62080 + 7) as i32);
                assert_eq!(best[1].0, (1 * 62080 + 42) as i32);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn delta_block_table_upload_span_handles_steady_append_rollback_and_replacement() {
        let mut cached = [-1i32; 8];
        // Initial upload -> full [0..3]
        let bt1 = [10, 11, 12];
        assert_eq!(compute_block_table_upload_span(&bt1, &cached, 3, 0), (0, 3));
        cached[..3].copy_from_slice(&bt1);
        // Steady-state 15/16 steps -> 0 B upload (3, 3)
        assert_eq!(compute_block_table_upload_span(&bt1, &cached, 3, 3), (3, 3));
        // Append 1 new block -> delta-only [3..4]
        let bt2 = [10, 11, 12, 13];
        assert_eq!(compute_block_table_upload_span(&bt2, &cached, 4, 3), (3, 4));
        // Spec verify appends 2 blocks -> delta-only [3..5]
        let bt3 = [10, 11, 12, 13, 14];
        assert_eq!(compute_block_table_upload_span(&bt3, &cached, 5, 3), (3, 5));
        cached[..4].copy_from_slice(&bt2);
        // Spec rollback shrinks length -> full re-upload [0..3]
        assert_eq!(compute_block_table_upload_span(&bt1, &cached, 3, 4), (0, 3));
        // Tail block replaced after rollback+realloc -> full re-upload [0..4]
        let bt_tail_rep = [10, 11, 12, 99];
        assert_eq!(
            compute_block_table_upload_span(&bt_tail_rep, &cached, 4, 4),
            (0, 4)
        );
        // Head block replaced after CPU swap-in -> full re-upload [0..4]
        let bt_head_rep = [50, 11, 12, 13];
        assert_eq!(
            compute_block_table_upload_span(&bt_head_rep, &cached, 4, 4),
            (0, 4)
        );
        // Mid-table physical block swap with matching head, tail, and len -> MUST trigger full [0..4]!
        let bt_mid_swap = [10, 77, 88, 13];
        assert_eq!(
            compute_block_table_upload_span(&bt_mid_swap, &cached, 4, 4),
            (0, 4)
        );
        // Empty table -> (0, 0)
        assert_eq!(compute_block_table_upload_span(&[], &cached, 0, 3), (0, 0));
    }

    #[test]
    fn build_token_logprob_entry_matches_exact_tp4_full_vocab_log_softmax() {
        let sync = TpSyncState::new(4);
        let shard_logits: [[f32; 4]; 4] = [
            [1.0, 2.5, -0.5, 0.0],
            [4.0, 1.5, 0.25, -1.0],
            [0.5, 3.0, 2.0, -2.0],
            [2.25, -0.25, 3.5, 1.25],
        ];
        // Reference full-vocab log_Z over all 16 logits
        let all_logits: Vec<f32> = shard_logits.iter().flatten().copied().collect();
        let ref_max = all_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let ref_log_z = ref_max
            + all_logits
                .iter()
                .map(|&v| ((v - ref_max) as f64).exp())
                .sum::<f64>()
                .ln() as f32;

        let mut handles = Vec::new();
        for rank in 0..4usize {
            let s = Arc::clone(&sync);
            let row = shard_logits[rank];
            handles.push(std::thread::spawn(move || {
                let lmax = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lsum: f32 = row.iter().map(|&v| (v - lmax).exp()).sum();
                let mut pairs: Vec<(u32, f32)> = row
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| ((rank * 4 + j) as u32, v))
                    .collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let local_ids: Vec<u32> = pairs.iter().map(|p| p.0).collect();
                let local_vals: Vec<f32> = pairs.iter().map(|p| p.1).collect();

                let log_z = s.reduce_vocab_lse_batch(rank as u32, &[lmax], &[lsum]);
                let (m_ids, m_vals) =
                    s.merge_vocab_topk_batch(rank as u32, &local_ids, &local_vals, 1, 5);
                let entry = build_token_logprob_entry(&m_ids, &m_vals, 5, 0, m_ids[0], log_z[0], 5);

                assert!((log_z[0] - ref_log_z).abs() < 1e-5);
                assert_eq!(entry.token_id, 4); // rank 1, idx 0 -> logit 4.0
                assert!((entry.logprob - (4.0 - ref_log_z)).abs() < 1e-5);
                assert_eq!(entry.top_logprobs.len(), 5);
                assert_eq!(entry.top_logprobs[0].0, 4); // 4.0
                assert_eq!(entry.top_logprobs[1].0, 14); // 3.5
                assert_eq!(entry.top_logprobs[2].0, 9); // 3.0
                assert_eq!(entry.top_logprobs[3].0, 1); // 2.5
                assert_eq!(entry.top_logprobs[4].0, 12); // 2.25
                for w in entry.top_logprobs.windows(2) {
                    assert!(w[0].1 >= w[1].1);
                    assert!(w[0].1 <= 0.0);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        // +inf FP16 logit overflow: unique +inf -> 0.0, tied +inf -> -ln(2), finite -> -100.0 (never null/-inf!)
        let ids_u = [42u32, 7, 9, 11];
        let vals_u = [f32::INFINITY, 12.0, 8.0, 3.0];
        let e_u = build_token_logprob_entry(&ids_u, &vals_u, 4, 0, 42, f32::INFINITY, 4);
        assert_eq!(e_u.token_id, 42);
        assert_eq!(e_u.logprob, 0.0f32);
        assert_eq!(
            e_u.top_logprobs,
            vec![(42, 0.0), (7, -100.0), (9, -100.0), (11, -100.0)]
        );

        let ids_t = [10u32, 20, 30, 40];
        let vals_t = [f32::INFINITY, f32::INFINITY, 5.0, 1.0];
        let e_t = build_token_logprob_entry(&ids_t, &vals_t, 4, 0, 10, f32::INFINITY, 4);
        let exp_tie = -(2.0f32).ln();
        assert!((e_t.logprob - exp_tie).abs() < 1e-6);
        assert!(e_t.logprob.is_finite() && e_t.logprob <= 0.0);
        assert_eq!(e_t.top_logprobs.len(), 4);
        assert!((e_t.top_logprobs[0].1 - exp_tie).abs() < 1e-6);
        assert!((e_t.top_logprobs[1].1 - exp_tie).abs() < 1e-6);
        assert_eq!(e_t.top_logprobs[2], (30, -100.0));
        assert_eq!(e_t.top_logprobs[3], (40, -100.0));

        // Chosen finite token while another logit overflowed to +inf -> finite -100.0 (JSON-safe)
        let e_fin = build_token_logprob_entry(&ids_u, &vals_u, 4, 0, 7, f32::INFINITY, 2);
        assert_eq!(e_fin.logprob, -100.0f32);
    }

    #[test]
    fn qwen4_five_never_quantize_hard_locks_and_dual_path_routing() {
        use crate::spec_dflash2::{select_w8a8_dispatch_path, Int8W8A8DispatchPath};
        use sm75_loader::{is_lm_head_tensor, should_never_quantize_tensor};

        // Five never-quantize hard-lock categories + alignment guard on real Qwen4 tensor names.
        let never_quantize = [
            // Cat 1: MoE router & shared_expert_gate
            ("model.layers.0.mlp.gate.weight", 256, 2048),
            ("model.layers.0.mlp.shared_expert_gate.weight", 1, 2048),
            // Cat 2: QSA Indexer
            ("model.layers.3.self_attn.index_qk_proj.weight", 640, 2048),
            ("model.layers.3.self_attn.indexer.index_qk_proj.weight", 640, 2048),
            // Cat 3: embed_tokens, lm_head (separate policy), norms
            ("model.embed_tokens.weight", 62080, 2048),
            ("lm_head.weight", 62080, 2048),
            ("model.layers.0.attn_hyper_connection.hc_norm.weight", 8192, 128),
            ("model.layers.3.self_attn.q_norm.weight", 256, 128),
            // Cat 4: GDN conv/SSM scalars & PLE
            ("model.layers.0.linear_attn.conv1d.weight", 2048, 128),
            ("model.layers.0.linear_attn.A_log", 128, 128),
            ("model.layers.0.linear_attn.dt_bias", 128, 128),
            ("model.layers.1.ple.key_proj.weight", 8192, 2048),
            // Cat 5: NVFP4 routed experts
            ("model.layers.0.mlp.experts.0.gate_proj.weight", 256, 2048),
            ("model.layers.0.mlp.experts.0.down_proj.weight_scale", 2048, 128),
            // Cat 6: unaligned / tiny shapes (`N < 64` or `K % 128 != 0`, e.g. TP8 shared_w2 K=64)
            ("model.layers.0.attn_hyper_connection.block_inject_weight.weight", 4, 8192),
            ("model.layers.0.linear_attn.in_proj_a.weight", 8, 2048),
            ("model.layers.0.mlp.shared_expert.down_proj.weight", 2048, 64),
        ];
        for (name, n, k) in never_quantize {
            assert!(
                should_never_quantize_tensor(name, n, k),
                "expected never-quantize hard lock for {name} [{n}, {k}]"
            );
        }

        // All Qwen4 dense projections quantized under Wave R1-B (TP4 shapes).
        let quantize_allowed = [
            ("model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", 256, 8192),
            ("model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", 8192, 256),
            ("model.hyper_connection_mixer.input_mix_weight_down.weight", 256, 8192),
            ("model.layers.0.linear_attn.in_proj_qkv.weight", 2048, 2048),
            ("model.layers.0.linear_attn.in_proj_z.weight", 1024, 2048),
            ("model.layers.0.linear_attn.out_proj.weight", 2048, 1024),
            ("model.layers.3.self_attn.q_proj.weight", 2048, 2048),
            ("model.layers.3.self_attn.k_proj.weight", 256, 2048),
            ("model.layers.3.self_attn.v_proj.weight", 256, 2048),
            ("model.layers.3.self_attn.o_proj.weight", 2048, 1024),
            ("model.layers.0.mlp.shared_expert.gate_up_proj.weight", 256, 2048),
            ("model.layers.0.mlp.shared_expert.down_proj.weight", 2048, 128),
        ];
        for (name, n, k) in quantize_allowed {
            assert!(
                !should_never_quantize_tensor(name, n, k),
                "expected quantize-allowed for {name} [{n}, {k}]"
            );
        }
        assert!(is_lm_head_tensor("lm_head.weight"));
        assert!(is_lm_head_tensor("model.lm_head.weight"));

        // Dual-path routing check: Decode/Verify M <= 8 -> __dp4a GEMV; Prefill M > 8 -> Humming IMMA.
        assert_eq!(select_w8a8_dispatch_path(1, true, true), Int8W8A8DispatchPath::Dp4aGemv);
        assert_eq!(select_w8a8_dispatch_path(8, true, true), Int8W8A8DispatchPath::Dp4aGemv);
        assert_eq!(select_w8a8_dispatch_path(9, true, true), Int8W8A8DispatchPath::HummingImma);
        assert_eq!(select_w8a8_dispatch_path(512, false, true), Int8W8A8DispatchPath::Dp4aGemv);
    }

    #[test]
    fn qwen4_hc_online_int8_loader_and_compact_scratch_behavior() {
        use sm75_core::DEFAULT_INT8_SQNR_MIN_DB;
        use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

        let dir = std::env::temp_dir().join(format!(
            "sm75_qwen4_hc_int8_unit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let bf16_smooth = |n: usize| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(n * 2);
            for i in 0..n {
                let v = (((i % 29) as f32) - 14.0) * 0.04;
                let bf16 = ((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
                bytes.extend_from_slice(&bf16.to_le_bytes());
            }
            bytes
        };
        let p = "model.layers.0.attn_hyper_connection";
        let norm_name = format!("{p}.hc_norm.weight");
        let down_name = format!("{p}.input_mix_weight_down.weight");
        let inj_name = format!("{p}.block_inject_weight.weight");
        let up_name = format!("{p}.input_mix_weight_up.weight");
        let norm_bytes = bf16_smooth(QWEN4_HC_HIDDEN);
        let down_bytes = bf16_smooth(QWEN4_HC_LOWRANK * QWEN4_HC_HIDDEN);
        let inj_bytes = bf16_smooth(QWEN4_HC_COUNT * QWEN4_HC_HIDDEN);
        let up_bytes = bf16_smooth(QWEN4_HC_HIDDEN * QWEN4_HC_LOWRANK);
        let entries: [(&str, SafeDType, &[usize], &[u8]); 4] = [
            (
                norm_name.as_str(),
                SafeDType::BF16,
                &[QWEN4_HC_HIDDEN],
                norm_bytes.as_slice(),
            ),
            (
                down_name.as_str(),
                SafeDType::BF16,
                &[QWEN4_HC_LOWRANK, QWEN4_HC_HIDDEN],
                down_bytes.as_slice(),
            ),
            (
                inj_name.as_str(),
                SafeDType::BF16,
                &[QWEN4_HC_COUNT, QWEN4_HC_HIDDEN],
                inj_bytes.as_slice(),
            ),
            (
                up_name.as_str(),
                SafeDType::BF16,
                &[QWEN4_HC_HIDDEN, QWEN4_HC_LOWRANK],
                up_bytes.as_slice(),
            ),
        ];
        let st_bytes = encode_safetensors_bytes(&entries, None);
        std::fs::write(dir.join("model.safetensors"), st_bytes).unwrap();

        let inspector = RealCheckpointInspector::open(&dir).unwrap();
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);

        // 1. `--dense-quant fp16`: preserves exact FusedFp16 layout with zero quantized tensors.
        let mut s_fp16 = Int8QuantSummary::default();
        let hc_fp16 = load_hc_block(
            &inspector,
            &rt,
            p,
            true,
            DenseQuantMode::Fp16,
            DEFAULT_INT8_SQNR_MIN_DB,
            false,
            0,
            &mut s_fp16,
        )
        .unwrap();
        assert!(matches!(hc_fp16.weights, HcWeightRepr::FusedFp16 { .. }));
        assert_eq!(s_fp16.quantized_tensors, 0);

        // 2. `--dense-quant int8-group128`: quantizes w_down & w_up, keeps w_inj FP16, saves ~3.88 MiB/block!
        let mut s_int8 = Int8QuantSummary::default();
        let hc_int8 = load_hc_block(
            &inspector,
            &rt,
            p,
            true,
            DenseQuantMode::Int8Group128,
            DEFAULT_INT8_SQNR_MIN_DB,
            true,
            0,
            &mut s_int8,
        )
        .unwrap();
        match &hc_int8.weights {
            HcWeightRepr::Split {
                w_down,
                w_inj,
                w_up,
            } => {
                assert!(w_down.is_w8a8());
                assert!(w_up.is_w8a8());
                assert!(w_inj.is_some());
            }
            HcWeightRepr::FusedFp16 { .. } => panic!("expected Split INT8 HC representation"),
        }
        assert_eq!(s_int8.quantized_tensors, 2);
        assert_eq!(s_int8.fp16_fallback_tensors, 0);
        assert!(s_int8.min_sqnr_db_reported() >= DEFAULT_INT8_SQNR_MIN_DB);
        assert!(s_int8.saved_vram_bytes > 3_500_000);

        // 3. Impossible SQNR gate (99 dB) triggers clean FP16 fallback on both projections.
        let mut s_fb = Int8QuantSummary::default();
        let hc_fb = load_hc_block(
            &inspector,
            &rt,
            p,
            true,
            DenseQuantMode::Int8Group128,
            99.0,
            true,
            0,
            &mut s_fb,
        )
        .unwrap();
        match &hc_fb.weights {
            HcWeightRepr::Split { w_down, w_up, .. } => {
                assert!(w_down.is_fp16());
                assert!(w_up.is_fp16());
            }
            HcWeightRepr::FusedFp16 { .. } => panic!("expected Split fallback HC representation"),
        }
        assert_eq!(s_fb.quantized_tensors, 0);
        assert_eq!(s_fb.fp16_fallback_tensors, 2);

        // 4. Compact Int8ActScratch bounds (`<= 16.6 MiB` when active, `48 B` when inactive) +
        //    64 KiB static FP32 `hc_down_partial` + zero-arena-spill M-chunking for wide K.
        let sc_off = Int8ActScratch::allocate(&rt, false, false, 4096).unwrap();
        assert_eq!(sc_off.vram_bytes(), 48);
        assert_eq!(sc_off.hc_down_partial.len(), 16);
        assert_eq!(int8_scratch_chunk_rows(sc_off.cap_elems, QWEN4_HC_HIDDEN), 0);
        let sc_w8a16_only = Int8ActScratch::allocate(&rt, false, true, 4096).unwrap();
        assert_eq!(sc_w8a16_only.hc_down_partial.len(), 65_536);
        assert_eq!(sc_w8a16_only.cap_elems, 0);
        let sc_on = Int8ActScratch::allocate(&rt, true, true, 4096).unwrap();
        assert!(sc_on.vram_bytes() <= 17 * 1024 * 1024);
        assert_eq!(sc_on.hc_down_partial.len(), 65_536);
        assert_eq!(int8_scratch_chunk_rows(sc_on.cap_elems, QWEN4_HC_HIDDEN), 1024);
        let sc_8k = Int8ActScratch::allocate(&rt, true, true, 8192).unwrap();
        assert!(sc_8k.vram_bytes() <= 17 * 1024 * 1024);
        assert_eq!(int8_scratch_chunk_rows(sc_8k.cap_elems, QWEN4_HC_HIDDEN), 2048);
        assert_eq!(int8_scratch_chunk_rows(sc_8k.cap_elems, QWEN4_HIDDEN_SIZE), 8192);
        // Verify chunk loop covers exact `7168` tokens (use_hc_sp == false) with zero arena spill.
        let mut covered = 0usize;
        let chunk_8k = int8_scratch_chunk_rows(sc_8k.cap_elems, QWEN4_HC_HIDDEN);
        while covered < 7168 {
            let cm = (7168 - covered).min(chunk_8k);
            assert!(cm * QWEN4_HC_HIDDEN <= sc_8k.cap_elems);
            covered += cm;
        }
        assert_eq!(covered, 7168);
        let mut arena = StaticArena::new(&rt, 64 * 1024 * 1024).unwrap();
        // Decode Graph max (64 x 8192 = 512 KiB) fits directly inside static scratch (`mark == None`).
        let (_, _, m_dec) = acquire_int8_act_ptrs(&sc_on, &mut arena, 64, QWEN4_HC_HIDDEN).unwrap();
        assert!(m_dec.is_none());
        // Direct fallback helper still spills cleanly if ever invoked with `cap_elems == 0`.
        let (_, _, m_fb) = acquire_int8_act_ptrs(&sc_off, &mut arena, 16, QWEN4_HIDDEN_SIZE).unwrap();
        let ck = m_fb.expect("expected arena fallback when static scratch is disabled");
        arena.restore(ck);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4_turbo_kv_pool_unlock_and_fused_split_tables() {
        use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

        // Upgrade 4: KV pool takes full `max_fit_blocks` without artificial `wanted` truncation,
        // and `per_seq_blocks` divides by `QWEN4_QSA_PAGE_SIZE * dcp`.
        let per_block = 57_344usize; // NVFP4 + compress4 (~56 KiB/block across 10 QSA layers)
        let budget = 6_700 * 1024 * 1024usize; // ~6.54 GiB reclaimed after INT8
        let (blocks_dcp2, per_seq_dcp2) = compute_kv_pool_blocks(budget, per_block, 131_072, 2);
        assert_eq!(blocks_dcp2, budget / per_block);
        assert_eq!(per_seq_dcp2, 131_072usize.div_ceil(16 * 2));
        assert!(blocks_dcp2 * 16 * 2 > 3_500_000); // > 3.5M NVFP4 KV tokens unlocked!

        // `--max-model-len -1` yields `per_seq_blocks = 0` and full `max_fit_blocks`.
        let (blocks_auto, per_seq_auto) = compute_kv_pool_blocks(budget, per_block, -1, 2);
        assert_eq!(blocks_auto, blocks_dcp2);
        assert_eq!(per_seq_auto, 0);

        // Tiny budget still respects `.max(16)` safety lower bound.
        let (blocks_min, _) = compute_kv_pool_blocks(0, per_block, 131_072, 1);
        assert_eq!(blocks_min, 16);

        // Upgrade 3: FusedSplit2Table (GDN qkvz 2048+1024) & FusedSplit3Table (QSA qkv 2048+256+256)
        // both use pure 128-bit `uint4`-aligned `unit_cols` on TP4!
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let gdn_tbl = FusedSplit2Table::allocate(&rt, 128, 2048, 1024).unwrap();
        assert_eq!(gdn_tbl.unit_cols, 1024);
        assert_eq!(gdn_tbl.u0, 2);
        assert_eq!(gdn_tbl.u1, 1);
        assert_eq!(gdn_tbl.unit_cols % 8, 0);

        let qsa_tbl = FusedSplit3Table::allocate(&rt, 128, 2048, 256, 256).unwrap();
        assert_eq!(qsa_tbl.unit_cols, 256);
        assert_eq!(qsa_tbl.u0, 8);
        assert_eq!(qsa_tbl.u1, 1);
        assert_eq!(qsa_tbl.u2, 1);
        assert_eq!(qsa_tbl.unit_cols % 8, 0);
    }

    #[test]
    fn sk_locks_gate_enables_stream_k_strictly_up_to_m_256() {
        let mut dummy = 0i32;
        let ptr = &mut dummy as *mut i32;
        assert_eq!(sk_locks_for_m(ptr, 1), ptr);
        assert_eq!(sk_locks_for_m(ptr, 64), ptr);
        assert_eq!(sk_locks_for_m(ptr, 256), ptr);
        assert!(sk_locks_for_m(ptr, 257).is_null());
        assert!(sk_locks_for_m(ptr, 1024).is_null());
        assert!(sk_locks_for_m(ptr, 4096).is_null());
    }

    #[test]
    fn pool3_gpu_checkpoint_bank_enforces_max_slots_single_alloc_and_preserves_kv_gate() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut bank = Pool3GpuCheckpointBank::new(2, 4, 256, true, 4, 4);
        assert_eq!(bank.capacity_slots, 0);
        assert!(!bank.has_committed(0, 64));

        // Single-shot fixed allocation for `max_slots = 4` (never reallocates / double-buffers).
        bank.ensure_slot(&rt, &stream, 2).unwrap();
        assert_eq!(bank.capacity_slots, 4);
        assert_eq!(bank.gdn_ssm.len(), 2);
        assert_eq!(bank.gdn_conv.len(), 2);
        assert!(bank.ple_conv.is_some());

        // Strict upper-bound guard rejects `ckpt_slot >= max_slots`.
        assert!(bank.ensure_slot(&rt, &stream, 4).is_err());
        assert!(bank.ensure_slot(&rt, &stream, 15).is_err());

        bank.mark_committed(2, 4096);
        assert!(bank.has_committed(2, 4096));
        assert!(bank.has_committed(2, -1));
        assert!(!bank.has_committed(2, 8192));

        bank.evict(2);
        assert!(!bank.has_committed(2, 4096));

        // Verify Qwen4 TP4 Pool3 pre-deduction (~248 MiB for 16 slots) still leaves >= 3.2M NVFP4 KV tokens.
        let pool3_bytes = Pool3GpuCheckpointBank::bytes_for_slots(
            30,
            8,
            2048,
            true,
            DEFAULT_QWEN4_POOL3_MAX_SLOTS,
        );
        assert!(pool3_bytes > 200 * 1024 * 1024 && pool3_bytes < 270 * 1024 * 1024);
        let per_block_nvfp4 = 10 * (2 * 16 * 144 + 8 * 128 * 2);
        let budget_after_pool3 = (6_700 * 1024 * 1024usize).saturating_sub(pool3_bytes);
        let (blocks, _) = compute_kv_pool_blocks(budget_after_pool3, per_block_nvfp4, -1, 2);
        assert!(blocks * 16 * 2 >= 3_200_000);

        // Verify real Host-RAM D2H spill -> H2D restore (GDN SSM/Conv + PLE Conv) & LRU cap,
        // including PreForward `register_slot_hash` -> `ensure_slot` -> `mark_committed` preserving `block_hash`.
        let mut spill_bank = Pool3GpuCheckpointBank::with_host_spill_cap(2, 1, 16, true, 2, 2);
        spill_bank.register_slot_hash(0, 0xBB01);
        spill_bank.ensure_slot(&rt, &stream, 0).unwrap();
        let ssm_b = spill_bank.gdn_ssm_slot_bytes();
        let conv_b = spill_bank.gdn_conv_slot_bytes();
        let ple_b = spill_bank.ple_conv_slot_bytes();
        let pat_ssm: Vec<u8> = (0..ssm_b).map(|i| ((i * 11 + 1) & 0xFF) as u8).collect();
        let pat_conv: Vec<u8> = (0..conv_b).map(|i| ((i * 5 + 9) & 0xFF) as u8).collect();
        let pat_ple: Vec<u8> = (0..ple_b).map(|i| ((i * 3 + 7) & 0xFF) as u8).collect();
        unsafe {
            rt.memcpy_h2d_async(spill_bank.gdn_ssm[0].raw_mut_ptr(), &pat_ssm, &stream)
                .unwrap();
            rt.memcpy_h2d_async(spill_bank.gdn_conv[0].raw_mut_ptr(), &pat_conv, &stream)
                .unwrap();
            rt.memcpy_h2d_async(
                spill_bank.ple_conv.as_ref().unwrap().raw_mut_ptr(),
                &pat_ple,
                &stream,
            )
            .unwrap();
        }
        spill_bank.mark_committed(0, 4096);
        assert!(spill_bank.gpu_slot_matches_hash(0, 0xBB01));
        // Unoccupied slot 1 must NOT spill garbage.
        assert!(!spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xDEAD), 1)
            .unwrap());
        assert!(!spill_bank.host_spill.contains_key(&0xDEAD));
        // Occupied slot 0 spills to host RAM cleanly.
        assert!(spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xBB01), 0)
            .unwrap());
        assert!(!spill_bank.has_committed(0, -1));
        assert!(spill_bank.host_spill.contains_key(&0xBB01));

        // Restore into GPU slot 1 and verify bit-exact GDN SSM/Conv + PLE Conv.
        assert!(spill_bank
            .restore_host_to_gpu_slot(&rt, &stream, Some(0xBB01), 1)
            .unwrap());
        assert!(spill_bank.gpu_slot_matches_hash(1, 0xBB01));
        assert!(spill_bank.has_committed(1, 4096));
        let mut got_ssm = vec![0u8; ssm_b];
        let mut got_conv = vec![0u8; conv_b];
        let mut got_ple = vec![0u8; ple_b];
        unsafe {
            let s_src = (spill_bank.gdn_ssm[0].as_ptr() as *const u8).add(ssm_b) as *const c_void;
            let c_src = (spill_bank.gdn_conv[0].as_ptr() as *const u8).add(conv_b) as *const c_void;
            let p_src = (spill_bank.ple_conv.as_ref().unwrap().as_ptr() as *const u8).add(ple_b)
                as *const c_void;
            rt.memcpy_d2h_async(&mut got_ssm, s_src, &stream).unwrap();
            rt.memcpy_d2h_async(&mut got_conv, c_src, &stream).unwrap();
            rt.memcpy_d2h_async(&mut got_ple, p_src, &stream).unwrap();
        }
        assert_eq!(got_ssm, pat_ssm);
        assert_eq!(got_conv, pat_conv);
        assert_eq!(got_ple, pat_ple);

        // LRU cap = 2 evicts oldest when 3rd hash spills.
        spill_bank.mark_committed_with_hash(0, 8192, Some(0xBB02));
        spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xBB02), 0)
            .unwrap();
        spill_bank.mark_committed_with_hash(0, 12288, Some(0xBB03));
        spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xBB03), 0)
            .unwrap();
        assert_eq!(spill_bank.host_spill.len(), 2);
        assert!(!spill_bank.host_spill.contains_key(&0xBB01));
        assert!(spill_bank.host_spill.contains_key(&0xBB02));
        assert!(spill_bank.host_spill.contains_key(&0xBB03));
    }

    #[test]
    fn pool3_drain_all_active_slots_publishes_to_shared_ram_and_flushes_disk_on_drop() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let unique_ns = 0x504F_4F4C_3344_524Eu64
            ^ (std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos() as u64);
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_pool3_drain_test_{}_{}",
            std::process::id(),
            unique_ns
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let (ssm_b, conv_b, ple_b, expected_total);
        let pat0_ssm: Vec<u8>;
        let pat0_conv: Vec<u8>;
        let pat0_ple: Vec<u8>;
        let pat1_ssm: Vec<u8>;
        let pat1_conv: Vec<u8>;
        let pat1_ple: Vec<u8>;

        // Hold an extra ref on the shared cache so Drop of `bank` does not evict it before we verify.
        retain_shared_pool3_cache_ref((unique_ns, 0), 1024 * 1024);

        {
            let mut bank = Pool3GpuCheckpointBank::with_host_spill_cap(2, 1, 16, true, 4, 4);
            bank.set_shared_cache_key(unique_ns, 0, 1024 * 1024);
            bank.set_disk_dir(Some(tmp_dir.clone()));

            bank.ensure_slot(&rt, &stream, 0).unwrap();
            bank.ensure_slot(&rt, &stream, 1).unwrap();
            bank.ensure_slot(&rt, &stream, 2).unwrap();

            ssm_b = bank.gdn_ssm_slot_bytes();
            conv_b = bank.gdn_conv_slot_bytes();
            ple_b = bank.ple_conv_slot_bytes();
            expected_total = bank.host_slab_slot_bytes();

            pat0_ssm = (0..ssm_b).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
            pat0_conv = (0..conv_b).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
            pat0_ple = (0..ple_b).map(|i| ((i * 17 + 1) & 0xFF) as u8).collect();

            pat1_ssm = (0..ssm_b).map(|i| ((i * 19 + 11) & 0xFF) as u8).collect();
            pat1_conv = (0..conv_b).map(|i| ((i * 23 + 9) & 0xFF) as u8).collect();
            pat1_ple = (0..ple_b).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();

            unsafe {
                // Slot 0
                rt.memcpy_h2d_async(bank.gdn_ssm[0].raw_mut_ptr(), &pat0_ssm, &stream)
                    .unwrap();
                rt.memcpy_h2d_async(bank.gdn_conv[0].raw_mut_ptr(), &pat0_conv, &stream)
                    .unwrap();
                rt.memcpy_h2d_async(
                    bank.ple_conv.as_ref().unwrap().raw_mut_ptr(),
                    &pat0_ple,
                    &stream,
                )
                .unwrap();

                // Slot 1
                let s1_ssm = (bank.gdn_ssm[0].raw_mut_ptr() as *mut u8).add(ssm_b) as *mut c_void;
                let s1_conv = (bank.gdn_conv[0].raw_mut_ptr() as *mut u8).add(conv_b) as *mut c_void;
                let s1_ple = (bank.ple_conv.as_ref().unwrap().raw_mut_ptr() as *mut u8).add(ple_b)
                    as *mut c_void;
                rt.memcpy_h2d_async(s1_ssm, &pat1_ssm, &stream).unwrap();
                rt.memcpy_h2d_async(s1_conv, &pat1_conv, &stream).unwrap();
                rt.memcpy_h2d_async(s1_ple, &pat1_ple, &stream).unwrap();
            }

            bank.mark_committed_with_hash(0, 1024, Some(0xAA01));
            bank.mark_committed_with_hash(1, 2048, Some(0xAA02));
            // Slot 2 only has a synthetic fallback slot key (no real block_hash): must be skipped.
            bank.mark_committed(2, 3072);
            // Slot 3 is empty: must be skipped.

            let spilled = bank.drain_all_active_slots(&rt, &stream).unwrap();
            assert_eq!(spilled, 2);
            assert!(!bank.has_committed(0, -1));
            assert!(!bank.has_committed(1, -1));
            assert!(bank.has_committed(2, 3072));
            // `bank` drops here, closing `disk_writer_tx` and joining `disk_writer_handle`.
        }

        // Verify shared RAM registry contains both spilled checkpoints.
        {
            let mut reg = shared_pool3_registry().lock().unwrap();
            let cache = reg
                .get_mut(&(unique_ns, 0))
                .expect("shared cache entry must exist");
            let (off1, bytes1) = cache.get(0xAA01, expected_total).expect("hash 0xAA01 in RAM");
            assert_eq!(off1, 1024);
            assert_eq!(&bytes1[..ssm_b], pat0_ssm.as_slice());
            assert_eq!(&bytes1[ssm_b..ssm_b + conv_b], pat0_conv.as_slice());
            let ple_off = 2 * (ssm_b + conv_b);
            assert_eq!(&bytes1[ple_off..ple_off + ple_b], pat0_ple.as_slice());

            let (off2, bytes2) = cache.get(0xAA02, expected_total).expect("hash 0xAA02 in RAM");
            assert_eq!(off2, 2048);
            assert_eq!(&bytes2[..ssm_b], pat1_ssm.as_slice());
            assert_eq!(&bytes2[ssm_b..ssm_b + conv_b], pat1_conv.as_slice());
            assert_eq!(&bytes2[ple_off..ple_off + ple_b], pat1_ple.as_slice());
            assert!(cache.get(0x0, expected_total).is_none());
        }
        release_shared_pool3_cache_ref((unique_ns, 0));

        // Verify async disk writer flushed both snapshots cleanly on Drop.
        let (d_off1, d_bytes1) = load_pool3_snapshot_file(&tmp_dir, 0xAA01, expected_total)
            .expect("hash 0xAA01 flushed to disk");
        assert_eq!(d_off1, 1024);
        assert_eq!(&d_bytes1[..ssm_b], pat0_ssm.as_slice());
        assert_eq!(&d_bytes1[ssm_b..ssm_b + conv_b], pat0_conv.as_slice());
        let ple_off = 2 * (ssm_b + conv_b);
        assert_eq!(&d_bytes1[ple_off..ple_off + ple_b], pat0_ple.as_slice());

        let (d_off2, d_bytes2) = load_pool3_snapshot_file(&tmp_dir, 0xAA02, expected_total)
            .expect("hash 0xAA02 flushed to disk");
        assert_eq!(d_off2, 2048);
        assert_eq!(&d_bytes2[..ssm_b], pat1_ssm.as_slice());
        assert_eq!(&d_bytes2[ssm_b..ssm_b + conv_b], pat1_conv.as_slice());
        assert_eq!(&d_bytes2[ple_off..ple_off + ple_b], pat1_ple.as_slice());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn tp_multi_rank_kv_dma_offsets_are_strictly_disjoint_and_bounds_checked() {
        let payload = 66_560usize; // Qwen4 TP4 NVFP4 + compK payload per rank
        let total_tp4 = payload * 4;
        for r in 0..4 {
            let off = compute_rank_kv_dma_offset(r, 4, payload, total_tp4).unwrap();
            assert_eq!(off, r * payload);
        }
        // Single-rank world always starts at offset 0.
        assert_eq!(compute_rank_kv_dma_offset(0, 1, payload, payload).unwrap(), 0);
        // Reject undersized host buffer on rank 3 to prevent out-of-bounds DMA / overwrite.
        assert!(compute_rank_kv_dma_offset(3, 4, payload, payload * 3).is_err());
        assert!(compute_rank_kv_dma_offset(1, 4, payload, payload).is_err());
    }

    #[test]
    fn qwen4_fp8_moe_layer_loads_int8_group128_and_promotes_sqnr_failures_to_fp16() {
        use std::collections::BTreeMap;
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("sm75_qwen4_fp8_moe_test_{ts}"));
        fs::create_dir_all(&dir).unwrap();

        let mut header = serde_json::Map::new();
        let mut blob: Vec<u8> = Vec::new();
        let mut push_tensor = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
            let start = blob.len();
            blob.extend_from_slice(bytes);
            let end = blob.len();
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        };

        let f16_zeros = |n: usize| vec![0u8; n * 2];
        push_tensor("model.layers.0.mlp.gate.weight", "F16", &[256, 2048], &f16_zeros(256 * 2048));
        push_tensor("model.layers.0.mlp.shared_expert_gate.weight", "F16", &[1, 2048], &f16_zeros(2048));
        push_tensor("model.layers.0.mlp.shared_expert.gate_proj.weight", "F16", &[128, 2048], &f16_zeros(128 * 2048));
        push_tensor("model.layers.0.mlp.shared_expert.up_proj.weight", "F16", &[128, 2048], &f16_zeros(128 * 2048));
        push_tensor("model.layers.0.mlp.shared_expert.down_proj.weight", "F16", &[2048, 128], &f16_zeros(2048 * 128));

        // 2 local FP8 128x128 block-scaled experts (`local_inter = 128`, `H = 2048`).
        for e in 0..2usize {
            let w_gu = vec![0x38u8; 128 * 2048]; // FP8 E4M3 1.0
            let s_gu: Vec<u8> = vec![0.25f32; 1 * 16]
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let w_dn = vec![0x38u8; 2048 * 128];
            let s_dn: Vec<u8> = vec![0.25f32; 16 * 1]
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let ep = format!("model.layers.0.mlp.experts.{e}");
            push_tensor(&format!("{ep}.gate_proj.weight"), "F8_E4M3", &[128, 2048], &w_gu);
            push_tensor(&format!("{ep}.gate_proj.weight_scale_inv"), "F32", &[1, 16], &s_gu);
            push_tensor(&format!("{ep}.up_proj.weight"), "F8_E4M3", &[128, 2048], &w_gu);
            push_tensor(&format!("{ep}.up_proj.weight_scale_inv"), "F32", &[1, 16], &s_gu);
            push_tensor(&format!("{ep}.down_proj.weight"), "F8_E4M3", &[2048, 128], &w_dn);
            push_tensor(&format!("{ep}.down_proj.weight_scale_inv"), "F32", &[16, 1], &s_dn);
        }

        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut st_bytes = Vec::with_capacity(8 + header_bytes.len() + blob.len());
        st_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(&header_bytes);
        st_bytes.extend_from_slice(&blob);
        fs::write(dir.join("model.safetensors"), &st_bytes).unwrap();
        let _ = BTreeMap::<String, String>::new();

        let inspector = RealCheckpointInspector::open(&dir).unwrap();
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut summary = Int8QuantSummary::default();
        let moe = load_moe_fp8_layer(
            &inspector,
            &rt,
            "model.layers.0.mlp.",
            0,
            2,
            0,
            128,
            0,
            128,
            (128, 128),
            DenseQuantMode::Int8Group128,
            35.0,
            true,
            0,
            &mut summary,
        )
        .unwrap();

        match &moe.routed {
            MoeRoutedExperts::Int8Group128 {
                w13_bs_humming,
                w2_qweight,
                fallback_w13_fp16,
                fallback_w2_fp16,
                w2_fp16_only,
                ..
            } => {
                assert!(*w13_bs_humming);
                assert!(w2_qweight.is_some());
                assert!(fallback_w13_fp16.is_empty());
                assert!(fallback_w2_fp16.is_empty());
                assert!(w2_fp16_only.is_none());
            }
            MoeRoutedExperts::Nvfp4 { .. } => panic!("expected Int8Group128 routed experts"),
        }
        assert!(summary.quantized_tensors >= 4);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cpu_kv_offload_store_commit_saved_and_restored_roundtrip() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let slot_bytes = 64 * 1024;
        let store = CpuKvOffloadStore::new(&rt, slot_bytes * 4, slot_bytes).unwrap();
        let hash = 0xDEAD_BEEF_CAFE_0001u64;
        let (slot_ref, _evicted) = store.reserve_slot(hash, slot_bytes).unwrap();
        assert!(slot_ref.host_ptr_addr != 0);
        store.commit_saved_slot(hash, slot_bytes).unwrap();
        assert!(store.contains(hash));
        assert!(store.commit_restored_slot(hash, slot_bytes).unwrap());
        let stats = store.stats();
        assert_eq!(stats.saved_blocks_total, 1);
        assert_eq!(stats.restored_blocks_total, 1);
    }

    #[test]
    fn qwen4_dcp1_dcp2_dcp4_logical_block_mapping_and_comp_page_alignment() {
        assert_eq!(q4_logical_page_size(1), 16);
        assert_eq!(q4_logical_page_size(2), 32);
        assert_eq!(q4_logical_page_size(4), 64);

        // Non-contiguous physical blocks covering up to 32 logical blocks (384/16 = 24 at DCP=1).
        let bt: Vec<i32> = (0..32).map(|i| 100 + i * 7).collect();
        for dcp in [1usize, 2, 4] {
            let lps = q4_logical_page_size(dcp);
            let comp_page_size = lps / QWEN4_QSA_COMPRESS_RATIO;
            let total_tokens = 5 * lps + 13;
            let req_blocks = total_tokens.div_ceil(lps);
            let active_bt = &bt[..req_blocks];

            for pos in 0..total_tokens {
                let expected_blk_idx = pos / lps;
                let expected_phys = active_bt[expected_blk_idx] as i64;
                let expected_off = ((pos / dcp) % QWEN4_QSA_PAGE_SIZE) as i64;
                // 1:1 alignment between KV logical block and compressed-4 QSA indexer page!
                assert_eq!((pos / QWEN4_QSA_COMPRESS_RATIO) / comp_page_size, expected_blk_idx);

                let mut owners = 0usize;
                for rank in 0..dcp {
                    let g_slot = if dcp == 1 {
                        expected_phys * (QWEN4_QSA_PAGE_SIZE as i64) + expected_off
                    } else {
                        -999
                    };
                    let slot = compute_q4_dcp_slot(dcp, rank, active_bt, pos as i32, g_slot);
                    if pos % dcp == rank {
                        owners += 1;
                        assert_eq!(
                            slot,
                            expected_phys * (QWEN4_QSA_PAGE_SIZE as i64) + expected_off,
                            "dcp={dcp} rank={rank} pos={pos}"
                        );
                        assert_eq!(slot / (QWEN4_QSA_PAGE_SIZE as i64), expected_phys);
                    } else {
                        assert_eq!(slot, -1, "non-owning rank must skip store");
                    }
                }
                assert_eq!(owners, 1, "each logical pos must map to exactly 1 DCP rank");
            }

            // CLI-20 -> CLI-08 shared prefix boundary check at 384 tokens (12 blocks at DCP=2, 6 at DCP=4):
            // prefix occupies bt[0..prefix_blks], first private token at pos=384 MUST land in bt[prefix_blks]!
            let prefix_blks = 384 / lps;
            let mut prefix_bt = bt[..prefix_blks].to_vec();
            prefix_bt.push(999); // private block allocated for suffix
            let suffix_slot = compute_q4_dcp_slot(
                dcp,
                0,
                &prefix_bt,
                384,
                999 * (QWEN4_QSA_PAGE_SIZE as i64),
            );
            assert_eq!(suffix_slot, 999 * (QWEN4_QSA_PAGE_SIZE as i64));

            // Out-of-bounds pos, negative pos, and negative physical block ID all safely yield -1.
            assert_eq!(
                compute_q4_dcp_slot(dcp, 0, active_bt, (req_blocks * lps) as i32, -1),
                -1
            );
            assert_eq!(compute_q4_dcp_slot(dcp, 0, active_bt, -1, 123), -1);
            if dcp > 1 {
                let bad_bt = [-1i32; 4];
                assert_eq!(compute_q4_dcp_slot(dcp, 0, &bad_bt, 0, 123), -1);
            }
        }
    }

    #[test]
    fn qwen4_pool3_restore_slot_isolation_and_multichunk_preservation() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();

        // 1. Guard logic: restore only when switching slot owner at matching checkpoint boundary.
        assert!(should_restore_pool3_in_forward_step(Some(10), 11, 384, 2, 384, true));
        assert!(should_restore_pool3_in_forward_step(None, 11, 384, 2, -1, true));
        // Same seq_id (after PreForward Restore OR multi-chunk prefill continuation) must NOT re-restore/wipe!
        assert!(!should_restore_pool3_in_forward_step(Some(11), 11, 384, 2, 384, true));
        assert!(!should_restore_pool3_in_forward_step(Some(11), 11, 4480, 5, 8576, true));
        // Forward-export ckpt_slot (ckpt_offset > start_pos) must NOT be mistaken for a restore source!
        assert!(!should_restore_pool3_in_forward_step(Some(10), 11, 384, 5, 4480, true));
        // start_pos == 0 or uncommitted slot -> never restore.
        assert!(!should_restore_pool3_in_forward_step(Some(10), 11, 0, 2, 0, true));
        assert!(!should_restore_pool3_in_forward_step(Some(10), 11, 384, 2, 384, false));

        // 2. Host tracking + GPU raw_k_ring isolation across 2 sequence slots.
        let max_slots = 2usize;
        let idx_dim = 128usize;
        let ring_slot_bytes = QWEN4_QSA_RING_CAP * idx_dim * 2;
        let ring_buf = rt.alloc_device(max_slots * ring_slot_bytes).unwrap();
        let canary = vec![0xABu8; max_slots * ring_slot_bytes];
        unsafe {
            rt.memcpy_h2d_async(ring_buf.raw_mut_ptr(), &canary, &stream)
                .unwrap();
        }
        let dummy_kv = || rt.alloc_device(64).unwrap();
        let qsa_pools = vec![QsaPagedKvPool {
            k_cache: dummy_kv(),
            v_cache: dummy_kv(),
            compressed_k_cache: None,
            raw_k_ring: Some(ring_buf),
            idx_dim,
        }];

        let mut slot_owner = vec![Some(10u64), Some(20u64)];
        let mut slot_uploaded_bt_len = vec![12usize, 8usize];
        let mut seq_seen_tokens = vec![HashSet::from([101u32, 102, 103]), HashSet::from([201u32])];

        // Restore new request seq_id=11 onto slot 0.
        unsafe {
            zero_qsa_raw_k_rings_for_slot(&rt, &stream, &qsa_pools, 0).unwrap();
        }
        clear_slot_host_tracking(
            &mut slot_owner,
            &mut slot_uploaded_bt_len,
            &mut seq_seen_tokens,
            0,
            11,
        );
        stream.synchronize().unwrap();

        // Slot 0 is completely clean and forces full block_table upload.
        assert_eq!(slot_owner[0], Some(11));
        assert_eq!(slot_uploaded_bt_len[0], 0);
        assert!(seq_seen_tokens[0].is_empty());
        let cached_row = [10i32, 11, 12, 13];
        assert_eq!(
            compute_block_table_upload_span(&[10, 11, 12, 55], &cached_row, 4, slot_uploaded_bt_len[0]),
            (0, 4)
        );

        let mut got_ring = vec![0u8; max_slots * ring_slot_bytes];
        unsafe {
            rt.memcpy_d2h_async(
                &mut got_ring,
                qsa_pools[0].raw_k_ring.as_ref().unwrap().as_ptr(),
                &stream,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        assert!(got_ring[..ring_slot_bytes].iter().all(|&b| b == 0));
        // Sibling slot 1 must remain completely untouched.
        assert!(got_ring[ring_slot_bytes..].iter().all(|&b| b == 0xAB));
        assert_eq!(slot_owner[1], Some(20));
        assert_eq!(slot_uploaded_bt_len[1], 8);
        assert!(seq_seen_tokens[1].contains(&201));
    }

    #[test]
    fn qwen4_logprobs_true_false_greedy_parity_and_nan_safety() {
        let sync = TpSyncState::new(4);
        // Include NaN, ties across ranks (smaller global ID must win), and negative logits.
        let shards: [[f32; 4]; 4] = [
            [f32::NAN, 3.5, -1.0, 2.0],
            [3.5, 1.0, f32::NEG_INFINITY, 0.5],
            [2.5, 3.5, -0.25, f32::NAN],
            [-4.0, 3.0, 1.5, 0.0],
        ];
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let s = Arc::clone(&sync);
            let row = shards[rank];
            handles.push(std::thread::spawn(move || {
                // Path A: logprobs=false greedy argmax (skip NaN, tie-break by smallest global id).
                let mut best_id = 0u32;
                let mut best_v = f32::NEG_INFINITY;
                for (j, &v) in row.iter().enumerate() {
                    let gid = (rank * 4 + j) as u32;
                    if !v.is_nan() && (v > best_v || (v == best_v && gid < best_id)) {
                        best_v = v;
                        best_id = gid;
                    }
                }
                let greedy_no_lp = s.reduce_vocab_argmax_batch(rank as u32, &[best_id], &[best_v]);

                // Path B: logprobs=true top-K merge + greedy pick + LSE.
                let mut pairs: Vec<(u32, f32)> = row
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| {
                        (
                            (rank * 4 + j) as u32,
                            if v.is_nan() { f32::NEG_INFINITY } else { v },
                        )
                    })
                    .collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let lids: Vec<u32> = pairs.iter().map(|p| p.0).collect();
                let lvals: Vec<f32> = pairs.iter().map(|p| p.1).collect();
                let lmax = lvals[0];
                let lsum: f32 = lvals
                    .iter()
                    .filter(|v| v.is_finite())
                    .map(|&v| (v - lmax).exp())
                    .sum();
                let (m_ids, m_vals) = s.merge_vocab_topk_batch(rank as u32, &lids, &lvals, 1, 4);
                let log_z = s.reduce_vocab_lse_batch(rank as u32, &[lmax], &[lsum]);

                assert_eq!(greedy_no_lp[0], 1); // rank 0 idx 1 (3.5) beats rank 1 idx 0 (id=4) & rank 2 idx 1 (id=9)
                assert_eq!(m_ids[0], greedy_no_lp[0]);
                let entry = build_token_logprob_entry(&m_ids, &m_vals, 4, 0, m_ids[0], log_z[0], 4);
                assert_eq!(entry.token_id, greedy_no_lp[0]);
                assert!(entry.logprob.is_finite() && entry.logprob <= 0.0);
                assert!(entry.top_logprobs.iter().all(|&(_, lp)| lp.is_finite() && lp <= 0.0));
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        // `sample_from_candidates` must NEVER select a NaN candidate under greedy or stochastic sampling!
        let nan_cands = [(99i32, f32::NAN), (42, 3.25), (7, 1.0)];
        let greedy_sp = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        assert_eq!(sample_from_candidates(&nan_cands, &greedy_sp, 123).0, 42);
        let stoch_sp = SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 20,
            ..Default::default()
        };
        let (picked, prob) = sample_from_candidates(&nan_cands, &stoch_sp, 456);
        assert!(picked == 42 || picked == 7);
        assert!(prob.is_finite() && prob > 0.0 && prob <= 1.0);

        // Tied +inf candidates under stochastic sampling yield finite probability and valid +inf token.
        let inf_cands = [(10i32, f32::INFINITY), (20, f32::INFINITY), (30, 5.0)];
        let (inf_tok, inf_p) = sample_from_candidates(&inf_cands, &stoch_sp, 789);
        assert!(inf_tok == 10 || inf_tok == 20);
        assert!((inf_p - 0.5).abs() < 1e-6);

        // Out-of-bounds build_token_logprob_entry returns safe finite -100.0 without panicking.
        let oob = build_token_logprob_entry(&[], &[], 0, 0, 5, 1.0, 4);
        assert_eq!(oob.token_id, 5);
        assert_eq!(oob.logprob, -100.0f32);
        assert!(oob.top_logprobs.is_empty());
    }

    #[test]
    fn tp_scaled_skinny_vec4_guard_prevents_22gb_tp2_oom_and_enables_16gb_tp4() {
        let gib = 1024 * 1024 * 1024usize;
        // 22 GiB 2080Ti TP=2: free ~21 GiB, est_base ~10.25 GiB, est_vec4 ~8.6 GiB -> remaining ~2.15 GiB < 4 GiB => FALSE!
        let est_vec4_tp2 = (86 * gib) / 10;
        assert!(!should_enable_skinny_vec4(21 * gib, est_vec4_tp2, 2));

        // 16 GiB Tesla T10 TP=4: free ~15.5 GiB, est_base ~5.34 GiB, est_vec4 ~4.3 GiB -> remaining ~5.86 GiB >= 4 GiB => TRUE!
        let est_vec4_tp4 = (43 * gib) / 10;
        assert!(should_enable_skinny_vec4((155 * gib) / 10, est_vec4_tp4, 4));

        // 11 GiB 2080Ti TP=4: free ~10.2 GiB, est_base ~5.34 GiB, est_vec4 ~4.3 GiB -> remaining ~0.56 GiB < 4 GiB => FALSE!
        assert!(!should_enable_skinny_vec4((102 * gib) / 10, est_vec4_tp4, 4));
    }

    #[test]
    fn shared_pool3_rank_cache_lru_eviction_and_refcount_cleanup() {
        let mut cache = SharedPool3RankCache::new(8);
        cache.put(1, 10, Arc::from([1u8, 2, 3, 4]));
        cache.put(2, 20, Arc::from([5u8, 6, 7, 8]));
        assert_eq!(cache.used_bytes, 8);
        // Touch key 1 so key 2 becomes the oldest LRU entry.
        let hit = cache.get(1, 4).unwrap();
        assert_eq!(hit.0, 10);
        // Inserting key 3 (4 bytes) must evict key 2, keeping key 1.
        cache.put(3, 30, Arc::from([9u8, 10, 11, 12]));
        assert!(cache.get(1, 4).is_some());
        assert!(cache.get(2, 4).is_none());
        assert!(cache.get(3, 4).is_some());
        assert_eq!(cache.used_bytes, 8);
        cache.clear();
        assert_eq!(cache.used_bytes, 0);
        assert!(cache.entries.is_empty());
        assert!(cache.lru.is_empty());

        // Refcounting prevents wiping a live peer island sharing the same `(ns, rank)` key.
        let key = (0xDEAD_BEEF_CAFE_0042, 3);
        clear_shared_pool3_cache_for_key(key);
        retain_shared_pool3_cache_ref(key, 64);
        retain_shared_pool3_cache_ref(key, 64);
        if let Ok(mut reg) = shared_pool3_registry().lock() {
            reg.get_mut(&key)
                .unwrap()
                .put(7, 128, Arc::from([0xAAu8; 8]));
        }
        release_shared_pool3_cache_ref(key);
        // One live ref remains -> entry must still be present.
        assert!(shared_pool3_registry()
            .lock()
            .unwrap()
            .get_mut(&key)
            .and_then(|c| c.get(7, 8))
            .is_some());
        release_shared_pool3_cache_ref(key);
        // Last ref released -> registry entry must be removed.
        assert!(!shared_pool3_registry().lock().unwrap().contains_key(&key));
    }

    #[test]
    fn save_pool3_snapshot_file_roundtrip_and_no_leftover_tmp() {
        let dir = std::env::temp_dir().join(format!(
            "sm75-pool3-save-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let payload: Vec<u8> = (0..128).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
        save_pool3_snapshot_file(&dir, 0x1234_5678, 512, &payload, 1024 * 1024).unwrap();
        let (tok_off, loaded) = load_pool3_snapshot_file(&dir, 0x1234_5678, payload.len()).unwrap();
        assert_eq!(tok_off, 512);
        assert_eq!(loaded, payload);
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| n.contains(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "leftover tmp files: {leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
