//! Core `Qwen4FullGpuRunner` struct, Pool3 checkpoint & KV-DMA operations, Vision/MRoPE
//! management, 40-layer transformer prefill/decode execution (2-MB Full AR Ping-Pong, 3-MB
//! Compact SP4-HC with PR #21 Hunk 3 host barrier, eager & CUDA Graph decode), and
//! `sm75_core::ModelForward` implementation.

use super::config::{
    compute_rank_kv_dma_offset, decode_pool3_ckpt_state_slot, f16_bits_to_f32,
    is_prefill_fast_token_count, plan_prefill_pingpong_split, prof_begin_opt, prof_end_opt,
    q4_logical_page_size, qwen4_collect_vision_scatter_ops, qwen4_extract_mrope_t_axis_i64,
    qwen4_mrope_cache_req_len, resolve_prefill_chunk_12k_enabled,
    resolve_prefill_hc_sp_enabled_with_mode, should_restore_pool3_in_forward_step, EagerHostMeta,
    EagerPinnedStaging, HcTarget, Int8ActScratch, LayerProfiler, MoeNvfp42CtaMode,
    NativeFp8DenseKey, Pool3GpuCheckpointBank, PrefillHcSpMode, PrefillPingPongMode,
    QsaLocalKvShare, RawMutPtr, StepView, TransformerStage, DFLASH2_TAP_LAYERS,
    GPU_STOCHASTIC_EXTRACT_K, MAX_GPU_PENALTY_LEN, PROF_COMM_AR, PROF_EMBED_PLE, PROF_HC,
    PROF_LM_HEAD, QWEN4_HC_COUNT, QWEN4_HC_HIDDEN, QWEN4_HIDDEN_SIZE, QWEN4_PLE_LAYER_IDX,
    QWEN4_QSA_COMPRESS_RATIO, QWEN4_QSA_OUTPUT_WIDTH, QWEN4_QSA_PAGE_SIZE, QWEN4_QSA_ROTARY_DIM,
    QWEN4_RMS_EPS,
    QWEN4_ROPE_THETA, VISION_SCATTER_MAX_TOKENS_PER_CHUNK,
};
use super::decode_graph::DecodeGraphIO;
use super::hc::agree_first_sp4_mixer;
use super::moe::dispatch_dense_linear_with_prefill;
use super::pack::Qwen4PackCommitHandle;
use super::ple::{RealPleDiskTable, Sp4ShardLayout};
use super::qsa::zero_qsa_raw_k_rings_for_slot;
use super::ssd_v5::{qwen4_v5_rank_scoped_keys_with_indexer, SsdExportBounceRing};
use super::weights::{
    load_qwen_vision_transformer, AttentionBlockWeights, HcBlockWeights, LayerWeights,
    LmHeadQpn4Shadow, NativeFp8DenseWeight, PleLayerWeights, QsaPagedKvPool,
};
use crate::common::comm::{
    drain_prefill_ar_2mb_on_error, submit_prefill_ar_2mb, wait_prefill_ar_2mb,
    PrefillAr2MbBackend, PrefillAr2MbTicket, PrefillP2pState, UnifiedDcpStage,
};
use crate::common::gdn::GdnRecurrentPool;
use crate::common::gemm::{Fp8HalfRing, FusedSplit2Table, FusedSplit3Table};
use crate::common::profiler::PrefillStageProfiler;
use crate::common::sampling::{
    apply_grammar_mask_f16_shard, build_token_logprob_entry, clear_slot_host_tracking,
    enforce_grammar_token as common_enforce_grammar_token, sample_from_candidates,
    verify_draft_rows, BoundedPenaltyTracker,
};
use crate::common::vision_mrope::{
    build_step_mrope_3d_positions, scatter_vision_embeds_bounded,
};
use crate::common::weights::{upload_f32, DenseLinearWeight, Int8QuantSummary};
use crate::context::{
    splitmix64, DcpDirectWorkspace, P2pScratchBuffers, TpSyncState, P2P_PER_TOK_MAX_TOKENS,
};
use crate::spec::dflash2::{
    compute_temperature_dist, sample_from_prob_dist, DFlash2SamplingBatch,
};
use crate::spec::{Qwen4SpecDrafterGpu, SpecRuntimeRefs};
use crate::ModelLoadTiming;
use sm75_aot_sys::{Sm75AotLibrary, SM75_ERR_UNSUPPORTED};
use sm75_core::config::{PrefillArDType, QsaIndexerDType};
use sm75_core::metrics::{PrefillStageKind, PrefillStageSnapshot};
use sm75_core::{
    DecodedImage, ForwardOutput, GrammarMaskHook, KvBlockDmaOp, KvCacheDType, KvDmaDirection,
    ModelForward, ModelGeometry, PackCacheStatus, Pool3OpKind, Result, SamplingParams, SeqId,
    SequenceStep, Sm75Config, Sm75Error, StepPlan, TokenLogprobEntry, VisionBatch,
};
use sm75_cuda::p2p::{
    CoarseSp4CommTicket, HostPinnedAllReduceState, HostPinnedDcpState, P2pDmaMode,
    HOST_PINNED_AR_SLOTS,
};
use sm75_cuda::{
    CublasHandle, CudaBackend, CudaEvent, CudaRuntime, CudaStream, DeviceBuffer, NcclComm,
    StaticArena, ThreadLocalCudaGraph,
};
use sm75_kvcache::{
    AdmitOutcome, CpuKvOffloadStore, KvBlockTransferOp, KvTransferDirection, Pool3CheckpointOp,
    V5DiskPrefixStore, V5WriteCoordinator,
};
use sm75_loader::{CheckpointKind, RealCheckpointInspector};
use sm75_vision::{
    build_mrope_cos_sin_cache, Qwen3VisionTransformer, QwenVisionHolder, VisionEmbedCache,
    VisionResidencyMode, DEFAULT_IMAGE_PAD_TOKEN_ID, DEFAULT_VISION_START_TOKEN_ID,
};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

const SPEC_REJECT_ACCEPT_SALT: u64 = 0xA076_1D64_78BD_642F;
const SPEC_REJECT_RESAMPLE_SALT: u64 = 0xE703_7ED1_A0B4_28DB;
const SPEC_REJECT_BONUS_SALT: u64 = 0x8EBC_6AF0_9C88_C6E3;

#[inline]
fn lookup_dist_prob(dist: &[(u32, f32)], tok: u32) -> f32 {
    dist.iter()
        .find(|&&(id, _)| id == tok)
        .map_or(0.0f32, |&(_, p)| p.max(0.0f32))
}

/// Single-position Leviathan et al. lossless speculative rejection sampling step:
/// - Accepts `draft_token` iff `p_T(x) > 0` and (`q_T(x) <= 0` or `u_accept * q_T(x) <= p_T(x)`).
/// - On rejection, samples a replacement token from `norm(max(0, p_T - q_T))` using an independent
///   `u_resample in [0, 1)` (falling back safely to normal `p_T` sampling if `q_T` is unavailable
///   or `residual_sum <= 1e-9`).
/// Returns `(accepted, emitted_token, target_prob_of_emitted)`.
pub(crate) fn leviathan_rejection_step(
    draft_token: u32,
    p_target: &[(u32, f32)],
    q_draft: Option<&[(u32, f32)]>,
    u_accept: f32,
    u_resample: f32,
) -> (bool, u32, f32) {
    if p_target.is_empty() {
        return (false, draft_token, 1.0f32);
    }
    let Some(q_dist) = q_draft.filter(|q| !q.is_empty()) else {
        let (tok, prob) =
            sample_from_prob_dist(p_target, u_resample).unwrap_or((p_target[0].0, 1.0));
        return (tok == draft_token, tok, prob);
    };

    let p_x = lookup_dist_prob(p_target, draft_token);
    let q_x = lookup_dist_prob(q_dist, draft_token);
    let accepted = if p_x <= 0.0 {
        false
    } else if q_x <= 0.0 || p_x >= q_x {
        true
    } else {
        (u_accept as f64) * (q_x as f64) <= (p_x as f64)
    };
    if accepted {
        return (true, draft_token, p_x);
    }

    let mut residual: Vec<(u32, f32)> = Vec::with_capacity(p_target.len());
    let mut res_sum = 0.0f64;
    for &(tok, p_val) in p_target {
        let diff = ((p_val.max(0.0) as f64) - (lookup_dist_prob(q_dist, tok) as f64)).max(0.0);
        if diff > 0.0 {
            res_sum += diff;
            residual.push((tok, diff as f32));
        }
    }
    if res_sum > 1e-9 && !residual.is_empty() {
        let (tok, _) =
            sample_from_prob_dist(&residual, u_resample).unwrap_or((residual[0].0, 1.0));
        let tok_prob = lookup_dist_prob(p_target, tok);
        return (false, tok, tok_prob);
    }

    let (tok, prob) =
        sample_from_prob_dist(p_target, u_resample).unwrap_or((p_target[0].0, 1.0));
    (false, tok, prob)
}

/// Full-sequence lossless speculative verification for `temperature > 0.0` over merged top-K
/// target candidates `(m_ids, m_vals)` with cached DFlash2 draft distributions `q_dists`.
/// Returns `(emitted_tokens, accepted_drafts, bonus_token, bonus_row_offset, bonus_prob)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_draft_rows_lossless(
    m_ids: &[u32],
    m_vals: &[f32],
    extract_k: usize,
    row_offset: usize,
    seq_len: usize,
    draft_tokens: &[u32],
    q_dists: Option<&[Vec<(u32, f32)>]>,
    sampling: &SamplingParams,
    already_penalized_fn: impl Fn(u32) -> bool,
    base_seed: u64,
) -> (Vec<u32>, usize, u32, usize, f32) {
    if seq_len == 0 {
        return (Vec::new(), 0, 0, 0, 1.0);
    }
    let k = draft_tokens.len().min(seq_len.saturating_sub(1));
    let has_rep = (sampling.repetition_penalty - 1.0).abs() > 1e-5;
    let build_row_p = |j: usize, accepted_prefix: &[u32]| -> Vec<(u32, f32)> {
        let row = row_offset + j;
        let base = row.saturating_mul(extract_k);
        let end = base
            .saturating_add(extract_k)
            .min(m_ids.len())
            .min(m_vals.len());
        let mut cands: Vec<(u32, f32)> = Vec::with_capacity(end.saturating_sub(base));
        for idx in base..end {
            let tok = m_ids[idx];
            let mut logit = m_vals[idx];
            if has_rep
                && !accepted_prefix.is_empty()
                && logit.is_finite()
                && !already_penalized_fn(tok)
                && accepted_prefix.contains(&tok)
            {
                if logit > 0.0 {
                    logit /= sampling.repetition_penalty;
                } else {
                    logit *= sampling.repetition_penalty;
                }
            }
            cands.push((tok, logit));
        }
        compute_temperature_dist(&cands, sampling)
    };

    let mut emitted = Vec::with_capacity(k + 1);
    let mut accepted = 0usize;
    for i in 0..k {
        let p_t = build_row_p(i, &draft_tokens[..accepted]);
        let q_i = q_dists.and_then(|qs| qs.get(i).map(Vec::as_slice));
        let pos_mix = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let u_acc = ((splitmix64(base_seed ^ pos_mix ^ SPEC_REJECT_ACCEPT_SALT) >> 40) as f32)
            / ((1u64 << 24) as f32);
        let u_res = ((splitmix64(base_seed ^ pos_mix ^ SPEC_REJECT_RESAMPLE_SALT) >> 40) as f32)
            / ((1u64 << 24) as f32);
        let (ok, tok, prob) =
            leviathan_rejection_step(draft_tokens[i], &p_t, q_i, u_acc, u_res);
        if ok {
            emitted.push(draft_tokens[i]);
            accepted += 1;
        } else {
            emitted.push(tok);
            return (emitted, accepted, tok, i, prob);
        }
    }

    let p_bonus = build_row_p(k, &draft_tokens[..accepted]);
    let bonus_mix = (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let u_bonus = ((splitmix64(base_seed ^ bonus_mix ^ SPEC_REJECT_BONUS_SALT) >> 40) as f32)
        / ((1u64 << 24) as f32);
    let (bonus, bonus_prob) = sample_from_prob_dist(&p_bonus, u_bonus).unwrap_or((0, 1.0));
    emitted.push(bonus);
    (emitted, accepted, bonus, k, bonus_prob)
}

/// Real 40-layer `Qwen4-35B-A3B` (`NVFP4` & `FP8`) GPU model runner for one TP/EP/DCP rank.
pub struct Qwen4FullGpuRunner {
    pub(super) config: Sm75Config,
    pub(super) geom: ModelGeometry,
    pub(super) checkpoint_kind: CheckpointKind,
    pub(super) rank: usize,
    pub(super) device_id: i32,
    pub(super) tp: usize,
    pub(super) ep: usize,
    pub(super) dcp: usize,
    pub(super) dcp_rank: usize,
    // Sharding geometry
    pub(super) gdn_q_heads: usize,
    pub(super) gdn_v_heads: usize,
    pub(super) gdn_conv_ch: usize,
    pub(super) qsa_q_heads: usize,
    pub(super) qsa_kv_heads: usize,
    pub(super) moe_expert_start: usize,
    pub(super) moe_num_local_experts: usize,
    pub(super) moe_local_inter: usize,
    pub(super) vocab_size: usize,
    pub(super) vocab_offset: usize,
    pub(super) vocab_end: usize,
    pub(super) vocab_local: usize,
    pub(super) num_sms: u32,
    pub(super) humming_prefill_bm64_ok: bool,
    pub(super) has_moe_fp16_fallback: bool,
    pub(super) decode_w8a8: bool,
    pub(super) has_hc_fused_int8: bool,
    pub(super) switch_full_mesh: bool,
    /// Owned handle to this rank's post-ready `.sm75pack` background committer thread.
    /// Declared strictly BEFORE all CUDA handles and `DeviceBuffer` weight fields (and explicitly
    /// cancelled + joined first in `Drop for Qwen4FullGpuRunner`) so the background D2H committer
    /// is 100% guaranteed to terminate before any `DeviceBuffer` calls `cudaFree()`.
    pub(super) pack_commit_handle: Option<Qwen4PackCommitHandle>,
    // Runtime handles
    pub(super) runtime: Arc<CudaRuntime>,
    pub(super) aot: Arc<Sm75AotLibrary>,
    pub(super) stream: CudaStream,
    /// Dedicated DMA overlap stream for PLE H2D during L0 & Verify D2H during async `ctx_kv_graph`.
    pub(super) copy_stream: CudaStream,
    /// Dedicated lossless FP16 Prefill AllReduce stream for 2-stream compute/comm overlap (P0-1).
    /// Physically isolated from Decode CUDA Graph hot paths.
    pub(super) stream_comm: CudaStream,
    /// Zero-kernel event relay stream + event for 3-Microbatch Single-Stream HC-SP: lets
    /// `finish_allgather_h2d(next)` enqueue H2D early without injecting `wait_event` in front of
    /// `HC/4(prev1)` on `self.stream` (0 MB extra VRAM, physically isolated from Decode!).
    pub(super) hc_stream: CudaStream,
    pub(super) hc_sync_ev: CudaEvent,
    pub(super) comm_start_ev: CudaEvent,
    pub(super) comm_half0_ev: CudaEvent,
    pub(super) comm_done_ev: CudaEvent,
    pub(super) ple_ready_ev: CudaEvent,
    pub(super) verify_done_ev: CudaEvent,
    pub(super) cublas: Arc<Mutex<CublasHandle>>,
    pub(super) arena: StaticArena,
    pub(super) nccl_comm: Option<Mutex<NcclComm>>,
    pub(super) p2p_buffers: Option<P2pScratchBuffers>,
    pub(super) prefill_p2p: Option<PrefillP2pState>,
    /// Contract C-202: Active 100% lossless FP16+FP32 2-MB Prefill Full AR backend
    /// (`DirectP2pButterfly` / `HierP2pHostPinned` / `HostPinnedAsyncCoarse`), strictly Prefill-only.
    pub(super) c202_prefill_ar: Option<PrefillAr2MbBackend>,
    pub(super) host_pinned_ar: Option<Arc<HostPinnedAllReduceState>>,
    pub(super) host_pinned_dcp: Option<Arc<HostPinnedDcpState>>,
    pub(super) prefill_pingpong_mode: PrefillPingPongMode,
    pub(super) cublaslt_int8_scratch_cap_bytes: usize,
    pub(super) qsa_bq2_min_vis: Option<i32>,
    pub(super) moe_nvfp4_2cta_mode: MoeNvfp42CtaMode,
    pub(super) prefill_hc_sp_mode: PrefillHcSpMode,
    pub(super) dcp_ws: Option<DcpDirectWorkspace>,
    /// Unified DCP2/DCP4 Prefill attention reduction stage (`PeerCe` zero-DDR4 or `LegacyPair` fallback).
    pub(super) dcp2_stage: Option<UnifiedDcpStage>,
    pub(super) tp_sync: Arc<TpSyncState>,
    pub(super) ple_table: Option<Arc<RealPleDiskTable>>,
    // GPU weights (SM75 native INT8 Group128 or FP16 for dense, W8A16 default for lm_head, NVFP4 for MoE)
    pub(super) embed_tokens: DeviceBuffer,    // Vocab-parallel FP16 [vocab_local, 2048] (Category 3 hard lock)
    pub(super) lm_head_tp: DenseLinearWeight, // Vocab-parallel W8A16 (default) / W8A8 / FP16 [vocab_local, 2048]
    pub(super) lm_head_qpn4: Option<LmHeadQpn4Shadow>,
    pub(super) final_hc_mixer: HcBlockWeights,
    pub(super) ple_weights: Option<PleLayerWeights>,
    pub(super) layers: Vec<LayerWeights>,
    /// Optional native FP8 dense weights (`SM75_NATIVE_FP8_DENSE=1` on FP8 checkpoints) for
    /// SM75 SMEM-Swizzle FP8->FP16 + `cublasGemmEx(FP16, CUBLAS_COMPUTE_32F)` Prefill (`T >= 256`).
    pub(super) native_fp8_dense: HashMap<NativeFp8DenseKey, NativeFp8DenseWeight>,
    /// Contract C-106 persistent Dual-FP16 dense cache (`SM75_DUAL_FP16_CACHE=auto|1|0`,
    /// auto-enabled ONLY when free VRAM >= 7680 MiB so tight-VRAM FP8 preserves >= 1M KV!).
    pub(super) dual_fp16_dense: HashMap<NativeFp8DenseKey, DeviceBuffer>,
    /// v0.2.2-beta9 #6: Async FP8->FP16 dense dequantization ring cache (4 slots TP>=2, 2 slots TP1).
    pub(super) fp8_half_ring: Option<Fp8HalfRing>,
    /// v0.2.2-beta9 #4A: HMMA-aligned row stride (`264`) for fused router+shared_gate weight.
    pub(super) router_sg_row_stride: usize,
    /// v0.2.2-beta9: True when Dual-FP16 GDN `qkvz` weights are fused into one `[3072, 2048]` tensor.
    pub(super) dual_fp16_gdn_qkvz_fused: bool,
    // Constant GPU helpers + compact static INT8 activation quantization scratch (<= 16.5 MiB/GPU)
    pub(super) fp8_lut: DeviceBuffer,       // FP16 [256]
    pub(super) humming_locks: DeviceBuffer, // I32 [65536] zeroed
    pub(super) d_neg_one_i32: DeviceBuffer, // I32 [128] constant -1 for Skinny MoE INT8 unused tail rows (graph-safe)
    /// Contract C-402: Pre-uploaded constant `[0, 1, ..., qsa_lin_bt_cap - 1]` and `[0; qsa_zero_req_cap]`
    /// buffers eliminating per-layer synchronous pageable H2D copies inside QSA Prefill.
    pub(super) d_qsa_lin_bt_i32: DeviceBuffer,
    pub(super) qsa_lin_bt_cap: usize,
    pub(super) d_qsa_zero_i32: DeviceBuffer,
    pub(super) qsa_zero_req_cap: usize,
    pub(super) int8_act_scratch: Int8ActScratch,
    pub(super) gdn_qkvz_split_tbl: FusedSplit2Table,
    pub(super) qsa_qkv_split_tbl: FusedSplit3Table,
    /// Contract C-402: Vectorized 2-way split table for single-GEMM local `[M, 2048] @ [2048, 640]^T`
    /// QSA `index_qk_proj` (`512` q_idx + `128` k_idx -> zero AllGather round-trips on Prefill!).
    pub(super) qsa_idx_qk_split_tbl: Option<FusedSplit2Table>,
    pub(super) quant_summary: Int8QuantSummary,
    // Speculative decoding GPU drafter + widened recurrent ring geometry
    pub(super) spec_drafter: Qwen4SpecDrafterGpu,
    pub(super) max_seq_slots: usize,
    pub(super) max_spec_slots: usize,
    pub(super) gdn_conv_state_len: usize,
    pub(super) ple_state_buf_len: usize,
    // Per-rank KV & recurrent state pools
    pub(super) num_kv_blocks: u64,
    pub(super) kv_dtype: KvCacheDType,
    pub(super) ple_conv_state: Option<DeviceBuffer>, // FP16 [max_seq_slots, ple_state_buf_len, 8192]
    pub(super) gdn_pools: Vec<GdnRecurrentPool>,
    pub(super) qsa_pools: Vec<QsaPagedKvPool>,
    /// Lazy GPU Pool3 GDN/PLE prefix checkpoint bank + lazy-pinned `HostStateSlab` L2 spill cache.
    pub(super) pool3_bank: Pool3GpuCheckpointBank,
    /// Optional multimodal 8-image ViT (`model.visual.*`) loaded lazily on first image encode.
    /// Contract C-106: defaults to `VisionResidencyMode::Ephemeral` (0 GiB idle VRAM -> +0.96 GiB/GPU).
    pub(super) vision_prefix: Option<String>,
    pub(super) vision_residency_mode: VisionResidencyMode,
    pub(super) vision_embed_cache: Arc<VisionEmbedCache>,
    pub(super) vision_encoder: Mutex<Option<Qwen3VisionTransformer>>,
    /// Optional L3 V5 `O_DIRECT` SSD prefix persistence store & non-blocking write coordinator.
    pub(super) ssd_store: Option<Arc<V5DiskPrefixStore>>,
    pub(super) ssd_coord: Option<Arc<V5WriteCoordinator>>,
    pub(super) ssd_ticket_seq: AtomicU64,
    /// Contract C-401: Lazily-initialized persistent 2-slot pinned bounce ring reused across all
    /// V5 SSD exports (ZERO per-export `cudaHostAlloc` / `cudaFreeHost`).
    pub(super) ssd_export_bounce: Mutex<Option<SsdExportBounceRing>>,
    /// Lazily built GPU 3D Interleaved-MRoPE cos/sin table (`[max_pos, 64]` FP32).
    pub(super) mrope_cos_sin_cache: Option<DeviceBuffer>,
    pub(super) mrope_cache_max_pos: usize,
    // Persistent Split-Verify L0 / L1..39 CUDA Graphs (declared BEFORE `graph_io`/weights so graph
    // exec handles are destroyed before any referenced `DeviceBuffer` is freed!)
    pub(super) split_verify_enabled: bool,
    pub(super) verify_l0_graphs: Mutex<HashMap<usize, ThreadLocalCudaGraph>>,
    pub(super) verify_l1_graphs: Mutex<HashMap<usize, ThreadLocalCudaGraph>>,
    pub(super) verify_split_warmed: HashSet<usize>,
    pub(super) verify_split_failed: HashSet<usize>,
    // Persistent Decode Graph IO, pre-sized Eager pinned staging, & `#2032` persistent eager aux buffers
    pub(super) graph_io: DecodeGraphIO,
    pub(super) eager_pins: EagerPinnedStaging,
    pub(super) eager_dflash_aux: Option<DeviceBuffer>,
    pub(super) eager_dflash_aux_cap_tokens: usize,
    pub(super) eager_mtp_hidden: Option<DeviceBuffer>,
    pub(super) eager_mtp_hidden_cap_tokens: usize,
    /// Optional constrained-decoding grammar mask hook (`None` on unconstrained steps -> zero overhead).
    pub(super) grammar_mask_hook: Option<GrammarMaskHook>,
    /// `.sm75pack` v2 warm hydration / cold cache-miss telemetry (`pack_cache_status()`).
    pub(super) pack_cache_status: Option<PackCacheStatus>,
    /// Contract C-501 per-stage model load timings (`load_timing()`).
    pub(super) load_timing: ModelLoadTiming,
    /// Optional per-category CUDA Event layer profiler (`None` = zero overhead).
    pub(super) profiler: Option<LayerProfiler>,
    /// v0.2.2-beta9 universal prefill stage profiler (rank 0 active, follower ranks zero-cost).
    pub(super) stage_profiler: PrefillStageProfiler,
    /// v0.2.2-beta9 lossless prefill fast-path feature toggles.
    pub(super) beta9_hc_fp16_fused: bool,
    pub(super) beta9_qsa_rev32k: bool,
    pub(super) beta9_split_index_qk: bool,
    pub(super) beta9_moe_gdn_strided: bool,
    pub(super) beta9_async_ag_i32: bool,
    pub(super) beta9_sp4_l0_ple: bool,
    /// v0.2.2-beta11 resolved INT8 turbo / precision controls (zero env lookups on hot paths;
    /// `PrecisionMode::Fp16Quality` keeps all three strictly lossless FP16 / FP32).
    pub(super) prefill_ar_dtype: PrefillArDType,
    pub(super) prefill_ar_oneway_d2h: bool,
    pub(super) prefill_ar_force_fp16: bool,
    pub(super) qsa_indexer_dtype: QsaIndexerDType,
    pub(super) moe_prefill_accum_mode: i32,
    /// Parsed `SM75_ENABLE_P2P_DMA` policy (v0.2.1.0 Contract C-002: default `"auto"`,
    /// keeping explicit `"0"` / `"1"` overrides; strictly lossless FP16 collectives).
    pub(super) p2p_dma_mode: P2pDmaMode,
    /// Cached diagnostic flag (`SM75_DUMP_LAYER_STATS=1`, default `false` -> zero overhead).
    pub(super) dump_layer_stats: bool,
    // Host-side per-slot tracking (zero alloc on steady-state decode; deterministic recency-bounded penalty)
    pub(super) slot_owner: Vec<Option<SeqId>>,
    pub(super) slot_uploaded_bt_len: Vec<usize>,
    /// Per-slot flag set after V5 SSD restore (`Pool 3 GDN SSM+Conv + Pool 4 PLE`) so the
    /// immediately following tail `forward_step` / decode step preserves restored recurrent states
    /// via `clear_non_ckpt_slot_state` instead of zeroing them in `reset_slot_state`!
    pub(super) ssd_restored_slots: Vec<bool>,
    pub(super) seq_seen_tokens: Vec<BoundedPenaltyTracker>,
    pub(super) ple_gather_buf: Vec<u16>,
    pub(super) host_ple_f16: Vec<u16>,
    // Telemetry
    pub(super) weights_vram_bytes: u64,
    pub(super) kv_vram_bytes: u64,
}

impl Drop for Qwen4FullGpuRunner {
    fn drop(&mut self) {
        // [P0-2] ALWAYS cancel and join any post-ready `.sm75pack` background D2H committer
        // thread FIRST, strictly before clearing CUDA Graphs or dropping any `DeviceBuffer`.
        if let Some(mut handle) = self.pack_commit_handle.take() {
            handle.cancel_and_join();
        }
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


impl Qwen4FullGpuRunner {
    pub fn pack_cache_status(&self) -> Option<&PackCacheStatus> {
        self.pack_cache_status.as_ref()
    }

    pub fn load_timing(&self) -> &ModelLoadTiming {
        &self.load_timing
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
                let s_dst = (self.pool3_bank.gdn_ssm()[gdn_idx].raw_mut_ptr() as *mut u8)
                    .add(ckpt_slot * ssm_bytes) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(s_dst, s_src, ssm_bytes, &self.stream)?;

                let c_src =
                    (pool.conv_state.as_ptr() as *const u8).add(slot * live_conv_stride) as *const c_void;
                let c_dst = (self.pool3_bank.gdn_conv()[gdn_idx].raw_mut_ptr() as *mut u8)
                    .add(ckpt_slot * conv_bytes) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(c_dst, c_src, conv_bytes, &self.stream)?;
            }
            if let (Some(ref ple_live), Some(ple_ckpt)) =
                (&self.ple_conv_state, self.pool3_bank.ple_conv())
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

    /// Restore a Pool3 GDN + PLE checkpoint with optional fail-closed `expected_offset`
    /// verification (PR #53): if `from_host_payload` or GPU `ckpt_slot` does not hold
    /// `(block_hash, expected_offset)`, uploads from `host_spill` via real `memcpy_h2d_async`;
    /// then validates BOTH `block_hash` and `expected_offset` BEFORE copying GPU `ckpt_slot`
    /// into live `(gdn_state_slot, ple_state_slot)`.
    pub fn restore_pool3_checkpoint_with_hash_and_offset(
        &mut self,
        block_hash: Option<u64>,
        ckpt_slot: usize,
        gdn_state_slot: i32,
        ple_state_slot: i32,
        from_host_payload: bool,
        expected_offset: Option<i32>,
    ) -> Result<bool> {
        self.runtime.set_device(self.device_id)?;
        let req_hash = block_hash.filter(|&h| h != 0);
        let exp_off = expected_offset.filter(|&o| o >= 0).unwrap_or(-1);
        let gpu_matches = match req_hash {
            Some(h) => {
                self.pool3_bank.gpu_slot_matches_hash(ckpt_slot, h)
                    && self.pool3_bank.has_committed(ckpt_slot, exp_off)
            }
            None => self.pool3_bank.has_committed(ckpt_slot, exp_off),
        };
        let need_host = !gpu_matches || (from_host_payload && req_hash.is_none());
        if need_host {
            let ok = self.pool3_bank.restore_host_to_gpu_slot_checked(
                &self.runtime,
                &self.stream,
                block_hash,
                ckpt_slot,
                expected_offset,
            )?;
            if !ok {
                return Ok(false);
            }
        }
        if let Some(h) = req_hash {
            if !self.pool3_bank.gpu_slot_matches_hash(ckpt_slot, h)
                || !self.pool3_bank.has_committed(ckpt_slot, exp_off)
            {
                return Ok(false);
            }
        } else if !self.pool3_bank.has_committed(ckpt_slot, exp_off) {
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
                let s_src = (self.pool3_bank.gdn_ssm()[gdn_idx].as_ptr() as *const u8)
                    .add(ckpt_slot * ssm_bytes) as *const c_void;
                let s_dst = (pool.ssm_state.raw_mut_ptr() as *mut u8).add(slot * live_ssm_stride)
                    as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(s_dst, s_src, ssm_bytes, &self.stream)?;

                let c_src = (self.pool3_bank.gdn_conv()[gdn_idx].as_ptr() as *const u8)
                    .add(ckpt_slot * conv_bytes) as *const c_void;
                let c_dst = (pool.conv_state.raw_mut_ptr() as *mut u8)
                    .add(slot * live_conv_stride) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(c_dst, c_src, conv_bytes, &self.stream)?;
            }
            if let (Some(ref ple_live), Some(ple_ckpt)) =
                (&self.ple_conv_state, self.pool3_bank.ple_conv())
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
        self.restore_pool3_checkpoint_with_hash_and_offset(
            block_hash,
            ckpt_slot,
            gdn_state_slot,
            ple_state_slot,
            from_host_payload,
            None,
        )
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
                    token_offset,
                    from_host_payload,
                    ..
                } => {
                    if *ckpt_slot >= 0 {
                        let exp_off = (*token_offset > 0).then_some(*token_offset as i32);
                        if self.restore_pool3_checkpoint_with_hash_and_offset(
                            Some(*block_hash),
                            *ckpt_slot as usize,
                            *gdn_state_slot,
                            *ple_state_slot,
                            *from_host_payload,
                            exp_off,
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
                    self.qsa_indexer_dtype
                        .bytes_per_compressed_page(comp_page_size as u64, p.idx_dim as u64)
                        as usize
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
                                let comp_bytes = self.qsa_indexer_dtype.bytes_per_compressed_page(
                                    comp_page_size as u64,
                                    pool.idx_dim as u64,
                                ) as usize;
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
                                let comp_bytes = self.qsa_indexer_dtype.bytes_per_compressed_page(
                                    comp_page_size as u64,
                                    pool.idx_dim as u64,
                                ) as usize;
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
        self.vision_prefix.is_some() && self.vision_residency_mode.is_enabled()
    }

    /// Active Qwen4 ViT residency mode (`Ephemeral` default = 0 GiB idle VRAM -> +0.96 GiB/GPU).
    pub fn vision_residency_mode(&self) -> VisionResidencyMode {
        self.vision_residency_mode
    }

    /// Shared multimodal image embedding LRU + optional SSD disk cache.
    pub fn vision_embed_cache(&self) -> &Arc<VisionEmbedCache> {
        &self.vision_embed_cache
    }

    /// Build a lazy `QwenVisionHolder` bound to this runner's residency mode and `VisionEmbedCache`.
    pub fn build_vision_holder(&self) -> QwenVisionHolder {
        let model_path = self.config.model_path.clone();
        let runtime = Arc::clone(&self.runtime);
        let aot = Arc::clone(&self.aot);
        let device_id = self.device_id;
        let visual_prefix = self.vision_prefix.clone();
        let max_images = self.config.max_images_per_prompt.max(1);
        let cache = Arc::clone(&self.vision_embed_cache);
        let cache_for_loader = Arc::clone(&cache);
        QwenVisionHolder::with_lazy_loader(self.vision_residency_mode, cache, move |mode| {
            if !mode.is_enabled() {
                return Ok(None);
            }
            let inspector = RealCheckpointInspector::open(&model_path)?;
            let loaded = load_qwen_vision_transformer(
                &inspector,
                &runtime,
                &aot,
                device_id,
                visual_prefix.as_deref(),
                QWEN4_HIDDEN_SIZE,
                max_images,
                mode,
            )?;
            Ok(loaded.map(|vit| vit.with_embed_cache(Arc::clone(&cache_for_loader))))
        })
    }

    pub(super) fn ensure_vision_encoder_loaded(&self) -> Result<()> {
        if !self.config.vision_enabled || !self.vision_residency_mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "vision encoder is disabled by config.vision_enabled=false or SM75_VISION=0"
                    .to_string(),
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
            self.vision_residency_mode,
        )?
        .map(|vit| vit.with_embed_cache(Arc::clone(&self.vision_embed_cache)));
        *guard = loaded;
        Ok(())
    }

    /// Encode 1..=8 decoded images using the real SM75 GPU `Qwen3VisionTransformer`
    /// (with `Ephemeral` 0-GiB idle VRAM residency and `VisionEmbedCache` reuse).
    pub fn encode_images(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        self.ensure_vision_encoder_loaded()?;
        let guard = self
            .vision_encoder
            .lock()
            .map_err(|_| Sm75Error::Internal("vision_encoder mutex poisoned".to_string()))?;
        let vit = guard
            .as_ref()
            .ok_or_else(|| Sm75Error::Vision("vision encoder unavailable".to_string()))?;
        vit.encode_images_with_cache(images, &self.vision_embed_cache)
    }

    /// Encode 1..=8 decoded images and build 3D Interleaved-MRoPE positions + decode delta,
    /// using `self.vision_embed_cache` for instant hit bypass.
    pub fn encode_images_with_prompt_and_delta(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
    ) -> Result<(VisionBatch, i32)> {
        self.encode_images_with_prompt_and_delta_and_cache(images, token_ids, None)
    }

    /// Encode 1..=8 decoded images with an explicit optional `VisionEmbedCache` override
    /// (defaults to `self.vision_embed_cache` when `cache_override` is `None`).
    pub fn encode_images_with_prompt_and_delta_and_cache(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
        cache_override: Option<&VisionEmbedCache>,
    ) -> Result<(VisionBatch, i32)> {
        self.ensure_vision_encoder_loaded()?;
        let guard = self
            .vision_encoder
            .lock()
            .map_err(|_| Sm75Error::Internal("vision_encoder mutex poisoned".to_string()))?;
        let vit = guard
            .as_ref()
            .ok_or_else(|| Sm75Error::Vision("vision encoder unavailable".to_string()))?;
        let cache = cache_override.unwrap_or(&self.vision_embed_cache);
        vit.encode_images_with_prompt_and_delta_and_cache(
            images,
            token_ids,
            DEFAULT_IMAGE_PAD_TOKEN_ID,
            DEFAULT_VISION_START_TOKEN_ID,
            cache,
        )
    }


    pub(super) fn ensure_mrope_cos_sin_cache(&mut self, needed_max_pos: usize) -> Result<*const f32> {
        let req_len = qwen4_mrope_cache_req_len(
            needed_max_pos,
            self.geom.max_position_embeddings as usize,
        );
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


    /// Zero-cost optional diagnostic helper (`SM75_DUMP_LAYER_STATS=1`): syncs stream and dumps
    /// `l2_norm` + `first_4` values of the last token's `2048`-dim FP16 hidden state on rank 0.
    pub(super) unsafe fn dump_hidden_stats(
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
    pub(super) fn clear_non_ckpt_slot_state(&mut self, slot: usize, seq_id: SeqId) -> Result<()> {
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
    pub(super) fn reset_slot_state(&mut self, slot: usize, seq_id: SeqId) -> Result<()> {
        self.ssd_restored_slots[slot] = false;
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


    /// `#2032` zero-alloc persistent eager DFlash2 auxiliary hidden buffer (`[T, 5, 2048]` FP16).
    pub(super) fn ensure_eager_dflash_aux(&mut self, total_tokens: usize) -> Result<*mut c_void> {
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
    pub(super) fn ensure_eager_mtp_hidden(&mut self, total_tokens: usize) -> Result<*mut c_void> {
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


    /// True when `§11s` `sm75_p2p_top1_reduce_fp16` handles global greedy argmax in-graph across
    /// all TP ranks (deterministic predicate shared across eager, graph capture, and graph replay).
    #[inline]
    pub(super) fn can_use_p2p_top1_reduce(&self, lm_rows: usize) -> bool {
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
    pub(super) unsafe fn try_p2p_top1_reduce_in_graph_w3b(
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
    pub(super) unsafe fn try_lm_head_int4_qpn4_certify_w3b(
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
    pub(super) unsafe fn apply_grammar_mask_to_gpu_logits(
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
            apply_grammar_mask_f16_shard(hook, s_idx, self.vocab_offset, &mut host_row);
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
    #[inline(always)]
    pub(super) fn enforce_grammar_token(&self, slot: usize, pred: u32) -> u32 {
        let Some(ref hook) = self.grammar_mask_hook else {
            return pred;
        };
        common_enforce_grammar_token(hook, slot, pred, self.vocab_size as u32)
    }

    /// Submit one 2-MB Ping-Pong transformer Prefill AllReduce honoring opt-in
    /// `PrefillArDType::Int8` (`PrecisionMode::Int8Speed`) via
    /// [`PrefillAr2MbBackend::submit_slot_with_dtype`] / `allreduce_slot_with_dtype`, while
    /// preserving default `Fp16Quality`, Decode/CUDA Graph, and legacy `HostPinnedAllReduceState`
    /// fallback 100% lossless FP16.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn submit_prefill_transformer_ar_2mb(
        &self,
        c202_ar: Option<&PrefillAr2MbBackend>,
        hp_ar: Option<&Arc<HostPinnedAllReduceState>>,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        elems: usize,
        slot: usize,
    ) -> Result<PrefillAr2MbTicket> {
        if let Some(c202) = c202_ar {
            if self.tp == c202.world_size() && elems <= c202.cap_elems() {
                return c202.submit_slot_with_dtype(
                    self.rank,
                    in_ptr,
                    out_ptr,
                    elems,
                    slot,
                    self.prefill_ar_dtype,
                    self.prefill_ar_oneway_d2h,
                    self.prefill_ar_force_fp16,
                    &self.stream,
                );
            }
        }
        if let Some(hp) = hp_ar {
            if elems <= hp.cap_elems() {
                return submit_prefill_ar_2mb(
                    None,
                    Some(hp),
                    self.rank,
                    self.tp,
                    in_ptr,
                    out_ptr,
                    elems,
                    slot,
                    &self.stream,
                );
            }
        }
        if let Some(c202) = c202_ar {
            if self.tp == c202.world_size() {
                c202.allreduce_slot_with_dtype(
                    self.rank,
                    in_ptr,
                    out_ptr,
                    elems,
                    slot,
                    self.prefill_ar_dtype,
                    self.prefill_ar_oneway_d2h,
                    self.prefill_ar_force_fp16,
                    &self.stream,
                )?;
                return Ok(PrefillAr2MbTicket::AlreadyDone);
            }
        }
        submit_prefill_ar_2mb(
            c202_ar,
            hp_ar,
            self.rank,
            self.tp,
            in_ptr,
            out_ptr,
            elems,
            slot,
            &self.stream,
        )
    }

    /// Execute a contiguous `[layer_start..layer_end)` slice of the 3-Microbatch SP4-HC ring
    /// (`use_pp_push_sp4` BAR1 push OR `HostPinnedAllReduceState` async coarse RS/AG with #5B
    /// non-blocking GateUp->Down mid-block overlap!).
    ///
    /// - Layer 0 pre-PLE (`layer_start = 0, layer_end = 1, combine_only_after = true`):
    ///   drains all 3 `RS(MoE 0)` shards and applies combine-only `hc_combine_norm_fp16` into
    ///   `hc_loc_ptrs[0..3]` cleanly before `run_layer1_ple_sp4`.
    /// - Final range (`combine_only_after = false`): executes optional `HcTarget::Final` + AG
    ///   into `bin_ptrs[0..3]` when `need_final_hc == true`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_sp4_ring_range(
        &mut self,
        cublas: &CublasHandle,
        layer_start: usize,
        layer_end: usize,
        combine_only_after: bool,
        need_final_hc: bool,
        use_pp_push_sp4: bool,
        hp_ar_opt: Option<&Arc<HostPinnedAllReduceState>>,
        mb_views: &[StepView],
        mb_ems: &[EagerHostMeta<'_>],
        mb_tok_len: &[usize],
        mb_t_loc: &[usize],
        mb_shard_elems: &[usize],
        hc_loc_ptrs: &[*mut c_void],
        inj_loc_ptrs: &[*mut c_void],
        bin_ptrs: &[*mut c_void],
        bin_loc_ptrs: &[*mut c_void],
        attn_ptrs: &[*mut c_void],
        mlp_ptrs: &[*mut c_void],
        rs_loc_ptrs: &[*mut c_void],
        prof_on: bool,
    ) -> Result<()> {
        let n_phases = layer_end.saturating_sub(layer_start) * 2;
        let n_steps = n_phases * 3;
        if n_steps == 0 {
            return Ok(());
        }
        let emit_tail_rs = combine_only_after || need_final_hc;
        let total_hc_steps = if !combine_only_after && need_final_hc {
            n_steps + 3
        } else {
            n_steps
        };
        let mut pend_rs: [Option<CoarseSp4CommTicket>; 3] = [None, None, None];
        let mut pend_ag: [Option<CoarseSp4CommTicket>; 3] = [None, None, None];
        let _ = HOST_PINNED_AR_SLOTS;

        let hc_target_for_step = |s: usize| -> HcTarget {
            if s >= n_steps {
                HcTarget::Final
            } else {
                let phase = s / 3;
                let layer = layer_start + phase / 2;
                if phase % 2 == 0 {
                    HcTarget::Attn(layer)
                } else {
                    HcTarget::Mlp(layer)
                }
            }
        };

        // Prologue: prime `HC/4(0) -> submit_AG(0)` & `HC/4(1) -> submit_AG(1)`!
        for m in 0..2 {
            self.stage_profiler
                .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
            self.run_hc_block_fused(
                cublas,
                hc_target_for_step(m),
                hc_loc_ptrs[m],
                None,
                None,
                inj_loc_ptrs[m],
                bin_loc_ptrs[m],
                std::ptr::null_mut(),
                mb_t_loc[m],
                false,
            )?;
            self.stage_profiler
                .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
            self.stage_profiler
                .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            if use_pp_push_sp4 {
                self.hc_sp_all_gather_transformer_f16(
                    bin_loc_ptrs[m] as *const c_void,
                    bin_ptrs[m],
                    mb_shard_elems[m],
                )?;
            } else if let Some(hp_ar) = hp_ar_opt {
                pend_ag[m] = Some(hp_ar.submit_allgather_coarse(
                    self.rank,
                    bin_loc_ptrs[m] as *const c_void,
                    bin_ptrs[m],
                    mb_shard_elems[m],
                    &self.stream,
                )?);
            }
            self.stage_profiler
                .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
        }

        // Steady-State 3-MB Coarse Async SP4-HC Ring (`s = 0..n_steps`).
        for s in 0..n_steps {
            let phase = s / 3;
            let m = s % 3;
            let prev1 = (s + 2) % 3;
            let layer = layer_start + phase / 2;
            let is_attn = phase % 2 == 0;
            let mut step_d_done = false;

            // Step A: GPU-side fence `self.stream` on async `AG(s)` completion (`ev_done[slot]`).
            if let (Some(hp_ar), Some(ag_ticket)) = (hp_ar_opt, pend_ag[m].take()) {
                let t_ag = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                self.stage_profiler
                    .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                hp_ar.wait_coarse_ticket(ag_ticket, &self.stream)?;
                self.stage_profiler
                    .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                prof_end_opt(
                    &mut self.profiler,
                    &self.runtime,
                    &self.stream,
                    prof_on,
                    t_ag,
                    PROF_COMM_AR,
                )?;
            }

            // Step B + C: Launch GPU `Compute(s)` + non-blocking `submit_RS(s)` on `self.stream`.
            if is_attn {
                if !mb_views[m].d_dflash_aux.is_null() {
                    if let Some(feat_idx) = DFLASH2_TAP_LAYERS.iter().position(|&l| l == layer) {
                        self.aot.copy_strided_rows_fp16(
                            bin_ptrs[m] as *const c_void,
                            mb_views[m].d_dflash_aux,
                            mb_tok_len[m] as i64,
                            QWEN4_HIDDEN_SIZE as i32,
                            (5 * QWEN4_HIDDEN_SIZE) as i32,
                            (feat_idx * QWEN4_HIDDEN_SIZE) as i32,
                            self.stream.raw(),
                        )?;
                    }
                }
                let mixer = self.run_layer_seq_mixer_with_slot(
                    cublas,
                    layer,
                    &mb_views[m],
                    Some(&mb_ems[m]),
                    bin_ptrs[m] as *const c_void,
                    attn_ptrs[m],
                    None,
                    0,
                );
                if use_pp_push_sp4 && s == 0 {
                    agree_first_sp4_mixer(&self.tp_sync, self.rank, mixer)?;
                } else {
                    mixer?;
                }
                self.stage_profiler
                    .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                if use_pp_push_sp4 {
                    self.hc_sp_reduce_scatter_transformer_f16(
                        attn_ptrs[m] as *const c_void,
                        rs_loc_ptrs[m],
                        mb_shard_elems[m],
                    )?;
                } else if let Some(hp_ar) = hp_ar_opt {
                    pend_rs[m] = Some(hp_ar.submit_reduce_scatter_coarse(
                        self.rank,
                        attn_ptrs[m] as *const c_void,
                        rs_loc_ptrs[m],
                        mb_shard_elems[m],
                        &self.stream,
                    )?);
                }
                self.stage_profiler
                    .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            } else {
                // #5B: Non-blocking GateUp->Down mid-block hook ONLY in async 3-MB SP4-HC
                // (`!use_pp_push_sp4`, never blocking if `pend_rs[prev1]` is not yet ready!).
                let next_s = s + 2;
                let can_try_mid_hook = !use_pp_push_sp4
                    && s > 0
                    && next_s < total_hc_steps
                    && pend_rs[prev1].is_some()
                    && hp_ar_opt.is_some();
                self.stage_profiler
                    .start_stage_on_stream(PrefillStageKind::MoeOrMlp, Some(&self.stream));
                if can_try_mid_hook {
                    let hp_ar_hook = hp_ar_opt.unwrap();
                    let hc_tgt_next = hc_target_for_step(next_s);
                    let prev_hc_ptr = hc_loc_ptrs[prev1];
                    let prev_rs_ptr = rs_loc_ptrs[prev1] as *const c_void;
                    let prev_inj_ptr = inj_loc_ptrs[prev1];
                    let prev_bin_loc_ptr = bin_loc_ptrs[prev1];
                    let prev_bin_full_ptr = bin_ptrs[prev1];
                    let prev_t_loc = mb_t_loc[prev1];
                    let prev_shard_elems = mb_shard_elems[prev1];
                    let mut hook = |runner: &mut Self| -> Result<()> {
                        let ready = pend_rs[prev1]
                            .as_ref()
                            .is_some_and(|tk| !tk.is_sync_completed() && tk.is_ready());
                        if !ready || runner.arena.remaining_bytes() < 48 * 1024 * 1024 {
                            return Ok(());
                        }
                        if let Some(rs_ticket) = pend_rs[prev1].take() {
                            runner.stage_profiler.end_stage_on_stream(
                                PrefillStageKind::MoeOrMlp,
                                Some(&runner.stream),
                            );
                            let t_rs = prof_begin_opt(
                                &mut runner.profiler,
                                &runner.runtime,
                                &runner.stream,
                                prof_on,
                            )?;
                            runner.stage_profiler.start_stage_on_stream(
                                PrefillStageKind::CommAr,
                                Some(&runner.stream),
                            );
                            hp_ar_hook.wait_coarse_ticket(rs_ticket, &runner.stream)?;
                            runner.stage_profiler.end_stage_on_stream(
                                PrefillStageKind::CommAr,
                                Some(&runner.stream),
                            );
                            prof_end_opt(
                                &mut runner.profiler,
                                &runner.runtime,
                                &runner.stream,
                                prof_on,
                                t_rs,
                                PROF_COMM_AR,
                            )?;

                            runner.stage_profiler.start_stage_on_stream(
                                PrefillStageKind::Hc,
                                Some(&runner.stream),
                            );
                            runner.run_hc_block_fused(
                                cublas,
                                hc_tgt_next,
                                prev_hc_ptr,
                                None,
                                Some(prev_rs_ptr),
                                prev_inj_ptr,
                                prev_bin_loc_ptr,
                                std::ptr::null_mut(),
                                prev_t_loc,
                                false,
                            )?;
                            runner.stage_profiler.end_stage_on_stream(
                                PrefillStageKind::Hc,
                                Some(&runner.stream),
                            );

                            runner.stage_profiler.start_stage_on_stream(
                                PrefillStageKind::CommAr,
                                Some(&runner.stream),
                            );
                            pend_ag[prev1] = Some(hp_ar_hook.submit_allgather_coarse(
                                runner.rank,
                                prev_bin_loc_ptr as *const c_void,
                                prev_bin_full_ptr,
                                prev_shard_elems,
                                &runner.stream,
                            )?);
                            runner.stage_profiler.end_stage_on_stream(
                                PrefillStageKind::CommAr,
                                Some(&runner.stream),
                            );
                            runner.stage_profiler.start_stage_on_stream(
                                PrefillStageKind::MoeOrMlp,
                                Some(&runner.stream),
                            );
                            step_d_done = true;
                        }
                        Ok(())
                    };
                    self.run_layer_moe_with_mid_hook(
                        cublas,
                        layer,
                        &mb_views[m],
                        bin_ptrs[m] as *const c_void,
                        mlp_ptrs[m],
                        Some(&mut hook),
                    )?;
                } else {
                    self.run_layer_moe(
                        cublas,
                        layer,
                        &mb_views[m],
                        bin_ptrs[m] as *const c_void,
                        mlp_ptrs[m],
                    )?;
                }
                self.stage_profiler
                    .end_stage_on_stream(PrefillStageKind::MoeOrMlp, Some(&self.stream));
                if emit_tail_rs || s + 3 < n_steps {
                    self.stage_profiler
                        .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                    if use_pp_push_sp4 {
                        self.hc_sp_reduce_scatter_transformer_f16(
                            mlp_ptrs[m] as *const c_void,
                            rs_loc_ptrs[m],
                            mb_shard_elems[m],
                        )?;
                    } else if let Some(hp_ar) = hp_ar_opt {
                        pend_rs[m] = Some(hp_ar.submit_reduce_scatter_coarse(
                            self.rank,
                            mlp_ptrs[m] as *const c_void,
                            rs_loc_ptrs[m],
                            mb_shard_elems[m],
                            &self.stream,
                        )?);
                    }
                    self.stage_profiler
                        .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                }
            }

            // Step D: Prime `HC/4(2)` at `s == 0`, wait `RS(s - 1)` -> `HC/4(s + 2)` -> `submit_AG(s + 2)`,
            // OR (on pre-PLE range tail) drain `RS(s - 1)` + combine-only `hc_combine_norm_fp16`!
            if step_d_done {
                // Already launched non-blockingly during `MoE Down(m)` via #5B mid-block hook!
            } else if s == 0 {
                self.stage_profiler
                    .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                self.run_hc_block_fused(
                    cublas,
                    hc_target_for_step(2),
                    hc_loc_ptrs[2],
                    None,
                    None,
                    inj_loc_ptrs[2],
                    bin_loc_ptrs[2],
                    std::ptr::null_mut(),
                    mb_t_loc[2],
                    false,
                )?;
                self.stage_profiler
                    .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                self.stage_profiler
                    .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                if use_pp_push_sp4 {
                    self.hc_sp_all_gather_transformer_f16(
                        bin_loc_ptrs[2] as *const c_void,
                        bin_ptrs[2],
                        mb_shard_elems[2],
                    )?;
                } else if let Some(hp_ar) = hp_ar_opt {
                    pend_ag[2] = Some(hp_ar.submit_allgather_coarse(
                        self.rank,
                        bin_loc_ptrs[2] as *const c_void,
                        bin_ptrs[2],
                        mb_shard_elems[2],
                        &self.stream,
                    )?);
                }
                self.stage_profiler
                    .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            } else if use_pp_push_sp4 || pend_rs[prev1].is_some() {
                let next_s = s + 2;
                if next_s < total_hc_steps {
                    if let (Some(hp_ar), Some(rs_ticket)) = (hp_ar_opt, pend_rs[prev1].take()) {
                        let t_rs =
                            prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        self.stage_profiler
                            .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                        hp_ar.wait_coarse_ticket(rs_ticket, &self.stream)?;
                        self.stage_profiler
                            .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                        prof_end_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                            t_rs,
                            PROF_COMM_AR,
                        )?;
                    }
                    self.stage_profiler
                        .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                    self.run_hc_block_fused(
                        cublas,
                        hc_target_for_step(next_s),
                        hc_loc_ptrs[prev1],
                        None,
                        Some(rs_loc_ptrs[prev1] as *const c_void),
                        inj_loc_ptrs[prev1],
                        bin_loc_ptrs[prev1],
                        std::ptr::null_mut(),
                        mb_t_loc[prev1],
                        false,
                    )?;
                    self.stage_profiler
                        .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                    self.stage_profiler
                        .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                    if use_pp_push_sp4 {
                        self.hc_sp_all_gather_transformer_f16(
                            bin_loc_ptrs[prev1] as *const c_void,
                            bin_ptrs[prev1],
                            mb_shard_elems[prev1],
                        )?;
                    } else if let Some(hp_ar) = hp_ar_opt {
                        pend_ag[prev1] = Some(hp_ar.submit_allgather_coarse(
                            self.rank,
                            bin_loc_ptrs[prev1] as *const c_void,
                            bin_ptrs[prev1],
                            mb_shard_elems[prev1],
                            &self.stream,
                        )?);
                    }
                    self.stage_profiler
                        .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                } else if combine_only_after {
                    if let (Some(hp_ar), Some(rs_ticket)) = (hp_ar_opt, pend_rs[prev1].take()) {
                        let t_rs =
                            prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        self.stage_profiler
                            .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                        hp_ar.wait_coarse_ticket(rs_ticket, &self.stream)?;
                        self.stage_profiler
                            .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                        prof_end_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                            t_rs,
                            PROF_COMM_AR,
                        )?;
                    }
                    let t_hc = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    self.stage_profiler
                        .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                    self.aot.hc_combine_norm_fp16(
                        hc_loc_ptrs[prev1] as *const c_void,
                        rs_loc_ptrs[prev1] as *const c_void,
                        inj_loc_ptrs[prev1] as *const c_void,
                        std::ptr::null(),
                        hc_loc_ptrs[prev1],
                        std::ptr::null_mut(),
                        mb_t_loc[prev1] as i64,
                        QWEN4_HIDDEN_SIZE as i32,
                        QWEN4_HC_COUNT as i32,
                        QWEN4_RMS_EPS,
                        self.stream.raw(),
                    )?;
                    self.stage_profiler
                        .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                    prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_hc, PROF_HC)?;
                }
            }
        }

        if combine_only_after {
            // Drain final microbatch MB 2 RS + combine-only `hc_combine_norm_fp16` into `hc_loc_ptrs[2]`.
            if let (Some(hp_ar), Some(rs_ticket)) = (hp_ar_opt, pend_rs[2].take()) {
                let t_rs2 = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                self.stage_profiler
                    .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                hp_ar.wait_coarse_ticket(rs_ticket, &self.stream)?;
                self.stage_profiler
                    .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                prof_end_opt(
                    &mut self.profiler,
                    &self.runtime,
                    &self.stream,
                    prof_on,
                    t_rs2,
                    PROF_COMM_AR,
                )?;
            }
            let t_hc2 = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            self.stage_profiler
                .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
            self.aot.hc_combine_norm_fp16(
                hc_loc_ptrs[2] as *const c_void,
                rs_loc_ptrs[2] as *const c_void,
                inj_loc_ptrs[2] as *const c_void,
                std::ptr::null(),
                hc_loc_ptrs[2],
                std::ptr::null_mut(),
                mb_t_loc[2] as i64,
                QWEN4_HIDDEN_SIZE as i32,
                QWEN4_HC_COUNT as i32,
                QWEN4_RMS_EPS,
                self.stream.raw(),
            )?;
            self.stage_profiler
                .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_hc2, PROF_HC)?;
            debug_assert!(pend_rs.iter().all(Option::is_none));
            debug_assert!(pend_ag.iter().all(Option::is_none));
            return Ok(());
        }

        if !need_final_hc {
            debug_assert!(pend_rs.iter().all(Option::is_none));
            debug_assert!(pend_ag.iter().all(Option::is_none));
            return Ok(());
        }

        // Epilogue (`need_final_hc == true`): wait Final AG(0) & AG(1), then finish RS(2) -> Final HC(2) -> AG(2)!
        for m in 0..2 {
            if let (Some(hp_ar), Some(ag_ticket)) = (hp_ar_opt, pend_ag[m].take()) {
                let t_ag = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                self.stage_profiler
                    .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                hp_ar.wait_coarse_ticket(ag_ticket, &self.stream)?;
                self.stage_profiler
                    .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                prof_end_opt(
                    &mut self.profiler,
                    &self.runtime,
                    &self.stream,
                    prof_on,
                    t_ag,
                    PROF_COMM_AR,
                )?;
            }
        }
        let final_red_2 = if use_pp_push_sp4 {
            Some(rs_loc_ptrs[2] as *const c_void)
        } else if let (Some(hp_ar), Some(rs_ticket)) = (hp_ar_opt, pend_rs[2].take()) {
            let t_rs2 = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            self.stage_profiler
                .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            hp_ar.wait_coarse_ticket(rs_ticket, &self.stream)?;
            self.stage_profiler
                .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            prof_end_opt(
                &mut self.profiler,
                &self.runtime,
                &self.stream,
                prof_on,
                t_rs2,
                PROF_COMM_AR,
            )?;
            Some(rs_loc_ptrs[2] as *const c_void)
        } else {
            None
        };
        self.stage_profiler
            .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
        self.run_hc_block_fused(
            cublas,
            HcTarget::Final,
            hc_loc_ptrs[2],
            None,
            final_red_2,
            inj_loc_ptrs[2],
            bin_loc_ptrs[2],
            std::ptr::null_mut(),
            mb_t_loc[2],
            false,
        )?;
        self.stage_profiler
            .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
        self.stage_profiler
            .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
        if use_pp_push_sp4 {
            self.hc_sp_all_gather_transformer_f16(
                bin_loc_ptrs[2] as *const c_void,
                bin_ptrs[2],
                mb_shard_elems[2],
            )?;
        } else if let Some(hp_ar) = hp_ar_opt {
            let t_ag2 = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            let ag2 = hp_ar.submit_allgather_coarse(
                self.rank,
                bin_loc_ptrs[2] as *const c_void,
                bin_ptrs[2],
                mb_shard_elems[2],
                &self.stream,
            )?;
            hp_ar.wait_coarse_ticket(ag2, &self.stream)?;
            prof_end_opt(
                &mut self.profiler,
                &self.runtime,
                &self.stream,
                prof_on,
                t_ag2,
                PROF_COMM_AR,
            )?;
        }
        self.stage_profiler
            .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
        debug_assert!(pend_rs.iter().all(Option::is_none));
        debug_assert!(pend_ag.iter().all(Option::is_none));
        Ok(())
    }

    /// Execute the 40-layer Qwen4 forward pass + optional `final_hc_mixer`, `lm_head_tp`, and
    /// GPU argmax / top-K sampling.
    ///
    /// When `view.in_cuda_graph == true`: strictly 100% pure GPU kernels, ZERO `stream.synchronize()`,
    /// ZERO NCCL calls, ZERO pageable H2D/D2H, and ZERO dynamic host loops over slot permutations!
    pub(super) unsafe fn run_transformer_gpu(
        &mut self,
        cublas: &CublasHandle,
        view: &StepView,
        eager: Option<&EagerHostMeta<'_>>,
    ) -> Result<()> {
        self.run_transformer_gpu_stage(cublas, view, eager, TransformerStage::Full)
    }

    pub(super) unsafe fn run_transformer_gpu_stage(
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
        // Reserve <= `tp` tail rows on multi-GPU Prefill so Ping-Pong HC-SP microbatch B can
        // pad cleanly to a multiple of `tp` without overflowing `[0..total_tokens)` buffers.
        let t_alloc = if !view.in_cuda_graph && view.has_prefill && self.tp > 1 {
            t_pad.max(total_tokens.div_ceil(self.tp) * self.tp)
        } else {
            t_pad
        };
        let t_local = if use_hc_sp { t_pad / self.tp } else { total_tokens };
        let num_layers = self.layers.len();
        let has_ple = self.ple_weights.is_some() && self.ple_conv_state.is_some();
        let allow_prefill_fast =
            !view.in_cuda_graph && view.has_prefill && is_prefill_fast_token_count(total_tokens);
        let vision_batch_opt = if view.in_cuda_graph {
            None
        } else {
            eager.and_then(|em| em.plan.vision.as_ref())
        };
        let vision_scatter_ops: Vec<(usize, i32)> = if vision_batch_opt.is_some() {
            let em = eager.expect("eager host meta required for vision injection");
            qwen4_collect_vision_scatter_ops(em.plan, em.h_cu_seqlens, total_tokens)
        } else {
            Vec::new()
        };
        let has_vision_embeds = vision_batch_opt
            .is_some_and(|vb| !vb.patch_embeds_f16.is_empty())
            && !vision_scatter_ops.is_empty();
        let has_deepstack_embeds = vision_batch_opt
            .is_some_and(|vb| vb.deepstack_embeds.iter().any(|(_, d)| !d.is_empty()))
            && !vision_scatter_ops.is_empty();

        // Contract C-106 / C-202: Plan 3-MB Coarse Async SP4-HC / 2-MB Full-Token AR Ping-Pong
        // UPFRONT BEFORE allocating `d_hc_streams` so Compact SP4 Arena (`T/4` local streams,
        // saving `144-240 MiB` at `T=12288`!) can reclaim temporary Layer-0 buffers before Layers 1..39!
        // When a C-202 2-MB Full AR backend (`DirectP2pButterfly`, `HierP2pHostPinned`, or
        // `HostPinnedAsyncCoarse`) is active and `SM75_PREFILL_HC_SP` is `auto`, select 2-MB Full AR;
        // explicit `SM75_PREFILL_HC_SP=1` still selects 3-MB SP4-HC.
        let requested_3mb_hc_sp = match self.prefill_hc_sp_mode {
            PrefillHcSpMode::Enabled => true,
            PrefillHcSpMode::Disabled => false,
            PrefillHcSpMode::Auto => {
                self.c202_prefill_ar.is_none()
                    && resolve_prefill_hc_sp_enabled_with_mode(
                        self.prefill_hc_sp_mode,
                        self.switch_full_mesh,
                    )
            }
        } && total_tokens >= 1536
            && view.d_mtp_multi_hidden.is_null();
        // PR #58: Never plan 3-MB SP4-HC when neither coarse host-pinned AR nor SP4 push P2P is
        // ready; otherwise `plan_prefill_pingpong_split` builds a 3-MB candidate that fails
        // `c202_fits` and discards 2-MB Full-AR ping-pong completely.
        let coarse_host_ready = self.host_pinned_ar.is_some();
        let push_ready = self.prefill_p2p.as_ref().is_some_and(|p| p.push_sp4_ok);
        let prefer_3mb_hc_sp = can_plan_hc_sp4(requested_3mb_hc_sp, coarse_host_ready, push_ready);
        let pingpong_plan = if !view.in_cuda_graph
            && view.has_prefill
            && !use_hc_sp
            && stage == TransformerStage::Full
            && total_tokens >= 1024
            && self.tp > 1
            && !has_vision_embeds
            && view.d_mrope_pos_3d.is_null()
            && !matches!(self.prefill_pingpong_mode, PrefillPingPongMode::Disabled)
        {
            eager.and_then(|em| {
                let candidate = plan_prefill_pingpong_split(
                    total_tokens,
                    num_seqs,
                    self.tp,
                    prefer_3mb_hc_sp,
                    em.h_cu_seqlens,
                    em.h_mid_ckpt_rel_offsets,
                    em.h_mid_ckpt_slots,
                )?;
                let max_mb_elems = candidate
                    .mbs
                    .iter()
                    .map(|m| m.tok_len * QWEN4_HIDDEN_SIZE)
                    .max()
                    .unwrap_or(total_tokens * QWEN4_HIDDEN_SIZE);
                let max_mb_t_pad = candidate
                    .mbs
                    .iter()
                    .map(|m| m.tok_len.div_ceil(self.tp) * self.tp)
                    .max()
                    .unwrap_or(total_tokens);
                let need_elems = max_mb_t_pad * QWEN4_HIDDEN_SIZE;
                let c202_fits = candidate.mbs.len() == 2
                    && self
                        .c202_prefill_ar
                        .as_ref()
                        .is_some_and(|ar| self.tp == ar.world_size() && ar.cap_elems() >= max_mb_elems);
                let hp_fits = self
                    .host_pinned_ar
                    .as_ref()
                    .is_some_and(|hp| hp.cap_elems() >= need_elems);
                let push_sp4_fits = prefer_3mb_hc_sp
                    && candidate.mbs.len() == 3
                    && self
                        .prefill_p2p
                        .as_ref()
                        .is_some_and(|p| p.push_sp4_ok && p.cap_elems >= need_elems);
                if c202_fits || hp_fits || push_sp4_fits {
                    Some(candidate)
                } else {
                    None
                }
            })
        } else {
            None
        };
        let pp_can_use_hc_sp = pingpong_plan.as_ref().is_some_and(|pp| {
            prefer_3mb_hc_sp
                && pp.mbs.len() == 3
                && pp.mbs[0].tok_len % self.tp == 0
                && pp.mbs[1].tok_len % self.tp == 0
                && (pp.mbs[0].tok_len
                    + pp.mbs[1].tok_len
                    + pp.mbs[2].tok_len.div_ceil(self.tp) * self.tp
                    <= t_alloc)
        });
        // v0.2.2-beta9 #7: Layer-0 Direct SP4 eligibility (strictly guards Vision/DeepStack,
        // Decode/CUDA Graph, TP=1, and Split-Verify L0/L1!).
        let is_split_verify = stage != TransformerStage::Full;
        let sp4_l0_eligible = !view.in_cuda_graph
            && self.beta9_sp4_l0_ple
            && self.tp > 1
            && !has_vision_embeds
            && !has_deepstack_embeds
            && !is_split_verify
            && eager.is_some();
        let use_direct_sp4_3mb = pp_can_use_hc_sp && sp4_l0_eligible;
        let use_direct_sp4_single = use_hc_sp && pingpong_plan.is_none() && sp4_l0_eligible;
        let use_compact_sp4 = pp_can_use_hc_sp
            && (use_direct_sp4_3mb
                || resolve_prefill_chunk_12k_enabled(
                    &self.config.prefill_chunk_12k_mode,
                    self.tp,
                ));
        let skip_full_hc_streams = use_direct_sp4_3mb || use_direct_sp4_single;

        let sp4_ple_layout_opt = if use_direct_sp4_3mb {
            let pp_ref = pingpong_plan.as_ref().unwrap();
            let starts = [
                pp_ref.mbs[0].tok_start,
                pp_ref.mbs[1].tok_start,
                pp_ref.mbs[2].tok_start,
            ];
            let lens = [
                pp_ref.mbs[0].tok_len,
                pp_ref.mbs[1].tok_len,
                pp_ref.mbs[2].tok_len,
            ];
            let tlocs = [
                lens[0].div_ceil(self.tp),
                lens[1].div_ceil(self.tp),
                lens[2].div_ceil(self.tp),
            ];
            Some(Sp4ShardLayout::ThreeMb {
                total_tokens,
                mb_starts: starts,
                mb_lens: lens,
                mb_t_locs: tlocs,
            })
        } else if use_direct_sp4_single {
            Some(Sp4ShardLayout::SingleBatch {
                total_tokens,
                t_local,
            })
        } else {
            None
        };

        let d_hc_streams_compact_opt = if use_compact_sp4 {
            let compact_toks = if let Some(ref pp) = pingpong_plan {
                pp.mbs
                    .iter()
                    .map(|m| m.tok_len.div_ceil(self.tp))
                    .sum::<usize>()
                    .max(t_alloc / self.tp)
            } else {
                t_alloc / self.tp
            };
            let hc_cmp = self.arena.alloc(compact_toks * QWEN4_HC_HIDDEN * 2)?;
            let inj_cmp = self.arena.alloc(compact_toks * QWEN4_HC_COUNT * 2)?;
            if use_direct_sp4_3mb {
                self.runtime.memset_zero_async(
                    inj_cmp.as_mut_ptr(),
                    compact_toks * QWEN4_HC_COUNT * 2,
                    &self.stream,
                )?;
            }
            Some((hc_cmp, inj_cmp))
        } else {
            None
        };
        let d_hc_single_compact_opt = if use_direct_sp4_single {
            let hc_loc = self.arena.alloc(t_local * QWEN4_HC_HIDDEN * 2)?;
            let inj_loc = self.arena.alloc(t_local * QWEN4_HC_COUNT * 2)?;
            self.runtime.memset_zero_async(
                inj_loc.as_mut_ptr(),
                t_local * QWEN4_HC_COUNT * 2,
                &self.stream,
            )?;
            Some((hc_loc, inj_loc))
        } else {
            None
        };
        let d_block_in = self.arena.alloc(t_alloc * QWEN4_HIDDEN_SIZE * 2)?;
        let d_local_attn_out = self.arena.alloc(t_alloc * QWEN4_HIDDEN_SIZE * 2)?;

        // When Layer-0 Direct SP4 is active (`skip_full_hc_streams`), `d_hc_streams` (-192 MiB),
        // `d_block_out` (-48 MiB), and `d_inj_logits` are NEVER allocated at all!
        let l0_compact_mark = self.arena.checkpoint();
        let d_hc_streams_opt = if skip_full_hc_streams {
            None
        } else {
            Some(self.arena.alloc(t_alloc * QWEN4_HC_HIDDEN * 2)?)
        };
        let d_block_out_opt = if skip_full_hc_streams {
            None
        } else {
            Some(self.arena.alloc(t_alloc * QWEN4_HIDDEN_SIZE * 2)?)
        };
        let d_inj_logits_opt = if skip_full_hc_streams {
            None
        } else {
            Some(self.arena.alloc(t_alloc * QWEN4_HC_COUNT * 2)?)
        };
        let d_hc_streams_ptr = d_hc_streams_opt
            .as_ref()
            .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
        let d_block_out_ptr = d_block_out_opt
            .as_ref()
            .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
        let d_inj_logits_ptr = d_inj_logits_opt
            .as_ref()
            .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
        let d_local_mlp_out_owned = if use_compact_sp4 || pingpong_plan.is_some() {
            // In both Compact SP4 and 2-MB Full-Token AR Ping-Pong, each microbatch's Attn AR
            // is waited before its MoE writes `mlp_ptrs[m]` and its MLP AR is waited before
            // the next layer's Attn writes `attn_ptrs[m]` -> strictly disjoint lifetimes
            // (`-48 MiB` StaticArena under Chunk-12K, preserving `avail_plan` headroom!).
            None
        } else {
            Some(self.arena.alloc(t_alloc * QWEN4_HIDDEN_SIZE * 2)?)
        };
        let d_local_mlp_out = d_local_mlp_out_owned
            .as_ref()
            .map(|b| RawMutPtr(b.as_mut_ptr()))
            .unwrap_or_else(|| RawMutPtr(d_local_attn_out.as_mut_ptr()));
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

        if t_alloc > total_tokens {
            let tail = t_alloc - total_tokens;
            self.runtime.memset_zero_async(
                (d_block_in.as_mut_ptr() as *mut u8)
                    .add(total_tokens * QWEN4_HIDDEN_SIZE * 2) as *mut c_void,
                tail * QWEN4_HIDDEN_SIZE * 2,
                &self.stream,
            )?;
            if !d_hc_streams_ptr.is_null() {
                self.runtime.memset_zero_async(
                    (d_hc_streams_ptr as *mut u8)
                        .add(total_tokens * QWEN4_HC_HIDDEN * 2) as *mut c_void,
                    tail * QWEN4_HC_HIDDEN * 2,
                    &self.stream,
                )?;
            }
            if !d_inj_logits_ptr.is_null() {
                self.runtime.memset_zero_async(
                    (d_inj_logits_ptr as *mut u8)
                        .add(total_tokens * QWEN4_HC_COUNT * 2) as *mut c_void,
                    tail * QWEN4_HC_COUNT * 2,
                    &self.stream,
                )?;
            }
            self.runtime.memset_zero_async(
                (d_local_attn_out.as_mut_ptr() as *mut u8)
                    .add(total_tokens * QWEN4_HIDDEN_SIZE * 2) as *mut c_void,
                tail * QWEN4_HIDDEN_SIZE * 2,
                &self.stream,
            )?;
            if d_local_mlp_out_owned.is_some() {
                self.runtime.memset_zero_async(
                    (d_local_mlp_out.as_mut_ptr() as *mut u8)
                        .add(total_tokens * QWEN4_HIDDEN_SIZE * 2) as *mut c_void,
                    tail * QWEN4_HIDDEN_SIZE * 2,
                    &self.stream,
                )?;
            }
        }

        let d_hc_local_ptr = if let Some((ref hc_loc, _)) = d_hc_single_compact_opt {
            hc_loc.as_mut_ptr()
        } else if !d_hc_streams_ptr.is_null() {
            (d_hc_streams_ptr as *mut u8)
                .add(self.rank * t_local * QWEN4_HC_HIDDEN * 2) as *mut c_void
        } else {
            std::ptr::null_mut()
        };
        let d_inj_local_ptr = if let Some((_, ref inj_loc)) = d_hc_single_compact_opt {
            inj_loc.as_mut_ptr()
        } else if !d_inj_logits_ptr.is_null() {
            (d_inj_logits_ptr as *mut u8)
                .add(self.rank * t_local * QWEN4_HC_COUNT * 2) as *mut c_void
        } else {
            std::ptr::null_mut()
        };

        // 1. Vocab-Parallel Embedding Lookup + 1x hidden AllReduce (or direct SP4 ReduceScatter!)
        //    + optional 1..=128-image ViT embedding replacement + HC 4-stream expand.
        let mut pending_unreduced: Option<*const c_void> = None;
        if stage == TransformerStage::Layers1ToEnd {
            // Split-Verify L1..39 entry: restore Layer 0 handoff state from fixed `DecodeGraphIO` buffers!
            self.runtime.memcpy_d2d_async(
                d_hc_streams_ptr,
                self.graph_io.d_split_hc_streams.as_ptr(),
                total_tokens * QWEN4_HC_HIDDEN * 2,
                &self.stream,
            )?;
            self.runtime.memcpy_d2d_async(
                d_inj_logits_ptr,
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
        } else if use_direct_sp4_3mb {
            // #7 3-MB Direct SP4: Vocab-parallel embedding writes unreduced `[total_tokens, 2048]`
            // into `d_block_in` (tail already zeroed); per-MB `ReduceScatter` + `hc_expand`
            // directly populate compact `hc_loc_ptrs[0..3]` right after `agree_first_sp4_mixer`!
            let t_ep1 = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            self.stage_profiler
                .start_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
            self.aot.vocab_parallel_embed_hc_fp16(
                self.embed_tokens.as_ptr(),
                view.d_token_ids,
                d_block_in.as_mut_ptr(),
                total_tokens as i64,
                QWEN4_HIDDEN_SIZE as i32,
                1,
                self.vocab_offset as i32,
                self.vocab_end as i32,
                self.stream.raw(),
            )?;
            self.stage_profiler
                .end_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ep1, PROF_EMBED_PLE)?;
        } else if use_direct_sp4_single {
            // #7 Single-Batch Direct SP4: PR #21 Hunk 3 host vote before Layer-0 Embedding RS!
            agree_first_sp4_mixer(&self.tp_sync, self.rank, Ok(()))?;
            let t_ep1 = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            self.stage_profiler
                .start_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
            self.aot.vocab_parallel_embed_hc_fp16(
                self.embed_tokens.as_ptr(),
                view.d_token_ids,
                d_block_in.as_mut_ptr(),
                total_tokens as i64,
                QWEN4_HIDDEN_SIZE as i32,
                1,
                self.vocab_offset as i32,
                self.vocab_end as i32,
                self.stream.raw(),
            )?;
            self.stage_profiler
                .end_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ep1, PROF_EMBED_PLE)?;

            let rs_buf = d_hc_rs_buf.as_ref().unwrap().as_mut_ptr();
            let t_rs = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            self.stage_profiler
                .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            self.hc_sp_reduce_scatter_f16(
                d_block_in.as_ptr(),
                rs_buf,
                t_local * QWEN4_HIDDEN_SIZE,
            )?;
            self.stage_profiler
                .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_rs, PROF_COMM_AR)?;

            let t_ep2 = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            self.stage_profiler
                .start_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
            self.aot.hc_expand_streams_fp16(
                rs_buf as *const c_void,
                d_hc_local_ptr,
                t_local as i64,
                QWEN4_HIDDEN_SIZE as i32,
                QWEN4_HC_COUNT as i32,
                self.stream.raw(),
            )?;
            self.stage_profiler
                .end_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ep2, PROF_EMBED_PLE)?;
        } else if self.tp <= 1 && !has_vision_embeds {
            let t_ep = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            self.stage_profiler
                .start_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
            self.aot.vocab_parallel_embed_hc_fp16(
                self.embed_tokens.as_ptr(),
                view.d_token_ids,
                d_hc_streams_ptr,
                total_tokens as i64,
                QWEN4_HIDDEN_SIZE as i32,
                QWEN4_HC_COUNT as i32,
                0,
                self.vocab_size as i32,
                self.stream.raw(),
            )?;
            self.stage_profiler
                .end_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ep, PROF_EMBED_PLE)?;
        } else {
            let t_ep1 = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            self.stage_profiler
                .start_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
            let embed_dst = if self.tp <= 1 {
                d_block_out_ptr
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
            self.stage_profiler
                .end_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ep1, PROF_EMBED_PLE)?;
            if self.tp > 1 {
                let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                self.stage_profiler
                    .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                self.tp_allreduce_fp16(
                    d_block_in.as_ptr(),
                    d_block_out_ptr,
                    total_tokens,
                    QWEN4_HIDDEN_SIZE,
                    view.in_cuda_graph,
                )?;
                self.stage_profiler
                    .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
            }
            if has_vision_embeds {
                let vb = vision_batch_opt.unwrap();
                scatter_vision_embeds_bounded(
                    &self.runtime,
                    &self.stream,
                    &mut self.arena,
                    d_block_out_ptr,
                    &vb.patch_embeds_f16,
                    &vision_scatter_ops,
                    QWEN4_HIDDEN_SIZE,
                )?;
            }
            let t_ep2 = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            self.stage_profiler
                .start_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
            self.aot.hc_expand_streams_fp16(
                d_block_out_ptr as *const c_void,
                d_hc_streams_ptr,
                total_tokens as i64,
                QWEN4_HIDDEN_SIZE as i32,
                QWEN4_HC_COUNT as i32,
                self.stream.raw(),
            )?;
            self.stage_profiler
                .end_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ep2, PROF_EMBED_PLE)?;
        }

        let use_prefill_2stream_hc =
            allow_prefill_fast && total_tokens >= 64 && self.tp > 1 && self.prefill_p2p.is_some();
        // P0-5 + #7: Async Layer-1 PLE H2D overlap on `copy_stream` (`tp`x smaller when SP4!).
        let ple_prefetch_bytes = if let Some(ref lay) = sp4_ple_layout_opt {
            lay.owned_valid_tokens(self.rank).max(1) * QWEN4_HIDDEN_SIZE * 2
        } else {
            total_tokens * QWEN4_HIDDEN_SIZE * 2
        };
        let use_async_ple_prefetch = !view.in_cuda_graph
            && view.has_prefill
            && view.d_ple_emb.is_null()
            && has_ple
            && self.ple_table.is_some()
            && stage == TransformerStage::Full
            && eager.is_some()
            && num_layers > QWEN4_PLE_LAYER_IDX
            && self.arena.remaining_bytes() >= 240 * 1024 * 1024 + ple_prefetch_bytes;
        let d_ple_prefetch_buf = if use_async_ple_prefetch && !use_direct_sp4_3mb {
            Some(self.arena.alloc(ple_prefetch_bytes)?)
        } else {
            None
        };
        let mut ple_prefetched_ok = false;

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

        let mut pingpong_final_hc_done = false;
        if let Some(pp) = pingpong_plan {
            let n_mb = pp.mbs.len();
            debug_assert!(n_mb == 2 || n_mb == 3);
            let hp_ar_opt = self.host_pinned_ar.as_ref().map(Arc::clone);
            let em = eager.expect("eager host meta required for ping-pong prefill");

            let mb_tok_start: Vec<usize> = pp.mbs.iter().map(|m| m.tok_start).collect();
            let mb_tok_len: Vec<usize> = pp.mbs.iter().map(|m| m.tok_len).collect();
            let mb_elems: Vec<usize> = mb_tok_len.iter().map(|&t| t * QWEN4_HIDDEN_SIZE).collect();

            let mb_t_pad: Vec<usize> = mb_tok_len
                .iter()
                .map(|&t| t.div_ceil(self.tp) * self.tp)
                .collect();
            let mb_t_loc: Vec<usize> = mb_t_pad.iter().map(|&tp_len| tp_len / self.tp).collect();
            let mb_shard_elems: Vec<usize> = mb_t_loc
                .iter()
                .map(|&tl| tl * QWEN4_HIDDEN_SIZE)
                .collect();

            let use_pp_hc_sp = pp_can_use_hc_sp;
            let use_pp_push_sp4 = use_pp_hc_sp
                && self.prefill_p2p.as_ref().is_some_and(|p| {
                    p.push_sp4_ok
                        && p.cap_elems
                            >= mb_shard_elems.iter().copied().max().unwrap_or(0) * self.tp
                });

            let mut hc_ptrs = Vec::with_capacity(n_mb);
            let mut hc_loc_ptrs = Vec::with_capacity(n_mb);
            let mut inj_ptrs = Vec::with_capacity(n_mb);
            let mut inj_loc_ptrs = Vec::with_capacity(n_mb);
            let mut bin_ptrs = Vec::with_capacity(n_mb);
            let mut bout_ptrs = Vec::with_capacity(n_mb);
            let mut attn_ptrs = Vec::with_capacity(n_mb);
            let mut mlp_ptrs = Vec::with_capacity(n_mb);
            let mut compact_tok_off = 0usize;
            for m in 0..n_mb {
                let ts = mb_tok_start[m];
                let tl = mb_t_loc[m];
                let hc_m = if !d_hc_streams_ptr.is_null() {
                    (d_hc_streams_ptr as *mut u8).add(ts * QWEN4_HC_HIDDEN * 2) as *mut c_void
                } else {
                    std::ptr::null_mut()
                };
                let inj_m = if !d_inj_logits_ptr.is_null() {
                    (d_inj_logits_ptr as *mut u8).add(ts * QWEN4_HC_COUNT * 2) as *mut c_void
                } else {
                    std::ptr::null_mut()
                };
                hc_ptrs.push(hc_m);
                inj_ptrs.push(inj_m);
                if let Some((ref hc_cmp, ref inj_cmp)) = d_hc_streams_compact_opt {
                    hc_loc_ptrs.push(
                        (hc_cmp.as_mut_ptr() as *mut u8)
                            .add(compact_tok_off * QWEN4_HC_HIDDEN * 2)
                            as *mut c_void,
                    );
                    inj_loc_ptrs.push(
                        (inj_cmp.as_mut_ptr() as *mut u8)
                            .add(compact_tok_off * QWEN4_HC_COUNT * 2)
                            as *mut c_void,
                    );
                    compact_tok_off += tl;
                } else {
                    hc_loc_ptrs.push(
                        (hc_m as *mut u8).add(self.rank * tl * QWEN4_HC_HIDDEN * 2) as *mut c_void,
                    );
                    inj_loc_ptrs.push(
                        (inj_m as *mut u8).add(self.rank * tl * QWEN4_HC_COUNT * 2) as *mut c_void,
                    );
                }
                bin_ptrs.push(
                    (d_block_in.as_mut_ptr() as *mut u8).add(ts * QWEN4_HIDDEN_SIZE * 2)
                        as *mut c_void,
                );
                bout_ptrs.push(if !d_block_out_ptr.is_null() {
                    (d_block_out_ptr as *mut u8).add(ts * QWEN4_HIDDEN_SIZE * 2) as *mut c_void
                } else {
                    std::ptr::null_mut()
                });
                attn_ptrs.push(
                    (d_local_attn_out.as_mut_ptr() as *mut u8).add(ts * QWEN4_HIDDEN_SIZE * 2)
                        as *mut c_void,
                );
                mlp_ptrs.push(
                    (d_local_mlp_out.as_mut_ptr() as *mut u8).add(ts * QWEN4_HIDDEN_SIZE * 2)
                        as *mut c_void,
                );
            }

            let pp_meta_mark = self.arena.checkpoint();

            let mut h_cu_vecs: Vec<Vec<i32>> = Vec::with_capacity(n_mb);
            let mut h_prev_vecs: Vec<Vec<i32>> = Vec::with_capacity(n_mb);
            let mut h_mv_vecs: Vec<Vec<i32>> = Vec::with_capacity(n_mb);
            let mut mb_views: Vec<StepView> = Vec::with_capacity(n_mb);

            // Unified microbatch host + device view construction covering single-seq, multi-seq
            // sequence-split, AND Contract C-106 arbitrary 64-aligned token-boundary multi-seq splits!
            for m in 0..n_mb {
                let spec = &pp.mbs[m];
                let ts = spec.tok_start;
                let tl = spec.tok_len;
                let sa = spec.seq_start;
                let h_cu_m = spec.local_cu_seqlens.clone();
                let h_prev_m: Vec<i32> = (0..spec.seq_count)
                    .map(|i| {
                        if spec.seq_is_continuation.get(i).copied().unwrap_or(false) {
                            0i32
                        } else {
                            em.h_prev_accepted_slots[sa + i]
                        }
                    })
                    .collect();
                let h_mv_m: Vec<i32> = (0..spec.seq_count)
                    .map(|i| {
                        let loc_end = h_cu_m[i + 1] as usize;
                        em.h_token_vis_lens[ts + loc_end.saturating_sub(1)]
                    })
                    .collect();
                let max_st = h_cu_m
                    .windows(2)
                    .map(|w| (w[1] - w[0]).max(0) as usize)
                    .max()
                    .unwrap_or(1);
                let mv_m = h_mv_m.iter().copied().max().unwrap_or(1);
                let d_dflash_aux_m = if view.d_dflash_aux.is_null() {
                    std::ptr::null_mut()
                } else {
                    (view.d_dflash_aux as *mut u8).add(ts * 5 * QWEN4_HIDDEN_SIZE * 2)
                        as *mut c_void
                };
                mb_views.push(StepView {
                    total_tokens: tl,
                    num_seqs: spec.seq_count,
                    max_seq_tokens: max_st,
                    max_vis: mv_m,
                    uniform_seq_len: spec.seq_count == 1,
                    is_all_single_token: false,
                    use_hc_sp: false,
                    d_token_ids: view.d_token_ids.add(ts),
                    d_positions: view.d_positions.add(ts),
                    d_positions_i64: view.d_positions_i64.add(ts),
                    d_rope_positions: view.d_rope_positions.add(ts),
                    d_rope_positions_i64: if view.d_rope_positions_i64.is_null() {
                        std::ptr::null()
                    } else {
                        view.d_rope_positions_i64.add(ts)
                    },
                    d_slot_mapping: view.d_slot_mapping.add(ts),
                    d_dcp_slot_mapping: view.d_dcp_slot_mapping.add(ts),
                    d_cu_seqlens: view.d_cu_seqlens,
                    d_state_indices: view.d_state_indices.add(sa),
                    d_prev_accepted_slots: view.d_prev_accepted_slots.add(sa),
                    d_token_to_req: view.d_token_to_req.add(ts),
                    d_token_vis_lens: view.d_token_vis_lens.add(ts),
                    d_visible_blocks: view.d_visible_blocks.add(ts),
                    d_dflash_aux: d_dflash_aux_m,
                    ..*view
                });
                h_cu_vecs.push(h_cu_m);
                h_prev_vecs.push(h_prev_m);
                h_mv_vecs.push(h_mv_m);
            }
            let upload_mb_view_dev_ptrs = |arena: &mut StaticArena,
                                           runtime: &Arc<CudaRuntime>,
                                           stream: &CudaStream,
                                           views: &mut [StepView]|
             -> Result<()> {
                for m in 0..n_mb {
                    let spec = &pp.mbs[m];
                    views[m].d_cu_seqlens = if pp.is_seq_split && m == 0 {
                        view.d_cu_seqlens
                    } else {
                        let b = arena.alloc_typed::<i32>(h_cu_vecs[m].len())?;
                        runtime.memcpy_h2d_async(
                            b.as_mut_ptr(),
                            bytemuck::cast_slice(&h_cu_vecs[m]),
                            stream,
                        )?;
                        b.as_ptr() as *const i32
                    };
                    let any_cont = spec.seq_is_continuation.iter().any(|&c| c);
                    views[m].d_prev_accepted_slots = if !any_cont {
                        view.d_prev_accepted_slots.add(spec.seq_start)
                    } else {
                        let b = arena.alloc_typed::<i32>(h_prev_vecs[m].len())?;
                        runtime.memcpy_h2d_async(
                            b.as_mut_ptr(),
                            bytemuck::cast_slice(&h_prev_vecs[m]),
                            stream,
                        )?;
                        b.as_ptr() as *const i32
                    };
                }
                Ok(())
            };
            upload_mb_view_dev_ptrs(&mut self.arena, &self.runtime, &self.stream, &mut mb_views)?;

            let mb_ems: Vec<EagerHostMeta<'_>> = (0..n_mb)
                .map(|m| {
                    let spec = &pp.mbs[m];
                    EagerHostMeta {
                        plan: em.plan,
                        seq_offset: spec.seq_start,
                        h_cu_seqlens: &h_cu_vecs[m],
                        h_state_indices: &em.h_state_indices
                            [spec.seq_start..spec.seq_start + spec.seq_count],
                        h_prev_accepted_slots: &h_prev_vecs[m],
                        h_seq_max_vis: &h_mv_vecs[m],
                        h_token_vis_lens: &em.h_token_vis_lens
                            [spec.tok_start..spec.tok_start + spec.tok_len],
                        h_mid_ckpt_rel_offsets: &spec.mid_ckpt_rel,
                        h_mid_ckpt_slots: &spec.mid_ckpt_slot,
                    }
                })
                .collect();

            // Contract C-402: Restrict local FP16 QSA prefill strictly to pure-dense
            // `max_vis <= 2051` (`seq_start == 0 && seq_end <= 2051`). Cross-microbatch
            // `QsaLocalKvShare` continuations previously kept `use_local_fp16_qsa_prefill = true`
            // up to `6144`, blocking Direct BQ=4 FP8 and trapping 4K MB1 (`2048..4096`) in slow
            // legacy `qsa_union_page_verify_m2_8(FP16)`!
            let qsa_single_seq_start_zero = false;

            // Launch Layer-1 PLE async prefetch immediately ONLY on the legacy non-direct SP4
            // fallback path. Direct SP4-3MB prefetches its `tp`x-smaller spans inside `use_pp_hc_sp`,
            // while 2-MB Ping-Pong (`!use_pp_hc_sp`) launches CPU/H2D PLE gather right at Layer 1
            // while Layer 0's `pend_ar[0]`/`pend_ar[1]` are actively draining in the background!
            if use_async_ple_prefetch && use_pp_hc_sp && !use_direct_sp4_3mb {
                if let Some(ref d_ple_dst) = d_ple_prefetch_buf {
                    ple_prefetched_ok = self.prefetch_layer1_ple_async(
                        eager,
                        total_tokens,
                        d_ple_dst.as_mut_ptr(),
                    )?;
                }
            }

            let need_final_hc = view.compute_lm_head || !view.d_mtp_multi_hidden.is_null();

            if use_pp_hc_sp {
                // =========================================================================
                // v0.2.2-beta9 #7 + #5B: Unified 3-Microbatch SP4-HC Ring
                // - Direct SP4 (`use_direct_sp4_3mb`): zero `d_hc_streams` (-192 MiB), zero
                //   `d_block_out` (-48 MiB), PR #21 Hunk 3 vote before Layer-0 Embedding RS ->
                //   `hc_expand_streams_fp16(t_local)` directly into compact `hc_loc_ptrs[0..3]`
                //   -> unified `run_sp4_ring_range(0..1)` -> `run_layer1_ple_sp4` (432 KiB halo)
                //   -> unified `run_sp4_ring_range(1..num_layers)`!
                // - Kill-switch (`!use_direct_sp4_3mb`): compact fallback Layer 0 + full-token
                //   Layer-1 PLE + copy into `hc_loc_ptrs` -> `run_sp4_ring_range(1..num_layers)`.
                // =========================================================================
                if use_direct_sp4_3mb {
                    // Allocate compact local RS & AG staging slices (`<= 24 MiB` @ 12K).
                    let mut rs_loc_ptrs = vec![std::ptr::null_mut(); n_mb];
                    let mut bin_loc_ptrs = vec![std::ptr::null_mut(); n_mb];
                    for m in 0..n_mb {
                        let b_rs = self.arena.alloc(mb_shard_elems[m] * 2)?;
                        let b_bin = self.arena.alloc(mb_shard_elems[m] * 2)?;
                        rs_loc_ptrs[m] = b_rs.as_mut_ptr();
                        bin_loc_ptrs[m] = b_bin.as_mut_ptr();
                    }

                    // PR #21 Hunk 3: Host vote BEFORE Layer-0 Embedding ReduceScatter!
                    agree_first_sp4_mixer(&self.tp_sync, self.rank, Ok(()))?;
                    if !use_pp_push_sp4 && hp_ar_opt.is_some() {
                        let hp_ar = hp_ar_opt.as_ref().unwrap();
                        let t_rs =
                            prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        self.stage_profiler
                            .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                        let mut emb_rs: [Option<CoarseSp4CommTicket>; 3] = [None, None, None];
                        for m in 0..n_mb {
                            emb_rs[m] = Some(hp_ar.submit_reduce_scatter_coarse(
                                self.rank,
                                bin_ptrs[m] as *const c_void,
                                rs_loc_ptrs[m],
                                mb_shard_elems[m],
                                &self.stream,
                            )?);
                        }
                        for m in 0..n_mb {
                            if let Some(tk) = emb_rs[m].take() {
                                hp_ar.wait_coarse_ticket(tk, &self.stream)?;
                            }
                        }
                        self.stage_profiler
                            .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                        prof_end_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                            t_rs,
                            PROF_COMM_AR,
                        )?;

                        let t_ep2 =
                            prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        self.stage_profiler
                            .start_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
                        for m in 0..n_mb {
                            self.aot.hc_expand_streams_fp16(
                                rs_loc_ptrs[m] as *const c_void,
                                hc_loc_ptrs[m],
                                mb_t_loc[m] as i64,
                                QWEN4_HIDDEN_SIZE as i32,
                                QWEN4_HC_COUNT as i32,
                                self.stream.raw(),
                            )?;
                        }
                        self.stage_profiler
                            .end_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
                        prof_end_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                            t_ep2,
                            PROF_EMBED_PLE,
                        )?;
                    } else {
                        for m in 0..n_mb {
                            let t_rs =
                                prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                            self.stage_profiler
                                .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                            self.hc_sp_reduce_scatter_f16(
                                bin_ptrs[m] as *const c_void,
                                rs_loc_ptrs[m],
                                mb_shard_elems[m],
                            )?;
                            self.stage_profiler
                                .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                            prof_end_opt(
                                &mut self.profiler,
                                &self.runtime,
                                &self.stream,
                                prof_on,
                                t_rs,
                                PROF_COMM_AR,
                            )?;

                            let t_ep2 =
                                prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                            self.stage_profiler
                                .start_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
                            self.aot.hc_expand_streams_fp16(
                                rs_loc_ptrs[m] as *const c_void,
                                hc_loc_ptrs[m],
                                mb_t_loc[m] as i64,
                                QWEN4_HIDDEN_SIZE as i32,
                                QWEN4_HC_COUNT as i32,
                                self.stream.raw(),
                            )?;
                            self.stage_profiler
                                .end_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
                            prof_end_opt(
                                &mut self.profiler,
                                &self.runtime,
                                &self.stream,
                                prof_on,
                                t_ep2,
                                PROF_EMBED_PLE,
                            )?;
                        }
                    }

                    let start_layer = if has_ple && num_layers > QWEN4_PLE_LAYER_IDX {
                        let sp4_layout = sp4_ple_layout_opt
                            .expect("Sp4ShardLayout::ThreeMb required for direct SP4");
                        let l0_ple_mark = self.arena.checkpoint();
                        let d_ple_sp4_prefetch_opt = if use_async_ple_prefetch {
                            Some(self.arena.alloc(ple_prefetch_bytes)?)
                        } else {
                            None
                        };
                        if let Some(ref d_ple_dst) = d_ple_sp4_prefetch_opt {
                            ple_prefetched_ok = self.prefetch_layer1_ple_sp4_async(
                                &sp4_layout,
                                eager,
                                d_ple_dst.as_mut_ptr(),
                            )?;
                        }

                        self.run_sp4_ring_range(
                            cublas,
                            0,
                            QWEN4_PLE_LAYER_IDX,
                            true,
                            false,
                            use_pp_push_sp4,
                            hp_ar_opt.as_ref(),
                            &mb_views,
                            &mb_ems,
                            &mb_tok_len,
                            &mb_t_loc,
                            &mb_shard_elems,
                            &hc_loc_ptrs,
                            &inj_loc_ptrs,
                            &bin_ptrs,
                            &bin_loc_ptrs,
                            &attn_ptrs,
                            &mlp_ptrs,
                            &rs_loc_ptrs,
                            prof_on,
                        )?;

                        if dump_on && self.rank == 0 {
                            let spans = sp4_layout.owned_spans(0);
                            for m in (0..spans.len()).rev() {
                                let vlen = spans[m].valid_len();
                                if vlen > 0 {
                                    self.dump_hidden_stats(
                                        "layer1_pre_ple",
                                        hc_loc_ptrs[m] as *const c_void,
                                        vlen - 1,
                                        QWEN4_HC_HIDDEN,
                                        total_tokens,
                                    )?;
                                    break;
                                }
                            }
                        }

                        self.stage_profiler
                            .start_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
                        self.run_layer1_ple_sp4(
                            cublas,
                            &sp4_layout,
                            view,
                            em,
                            &hc_loc_ptrs,
                            d_ple_sp4_prefetch_opt
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr()),
                            ple_prefetched_ok,
                            dump_on,
                        )?;
                        self.stage_profiler
                            .end_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
                        self.arena.restore(l0_ple_mark);
                        QWEN4_PLE_LAYER_IDX
                    } else {
                        0usize
                    };

                    self.run_sp4_ring_range(
                        cublas,
                        start_layer,
                        num_layers,
                        false,
                        need_final_hc,
                        use_pp_push_sp4,
                        hp_ar_opt.as_ref(),
                        &mb_views,
                        &mb_ems,
                        &mb_tok_len,
                        &mb_t_loc,
                        &mb_shard_elems,
                        &hc_loc_ptrs,
                        &inj_loc_ptrs,
                        &bin_ptrs,
                        &bin_loc_ptrs,
                        &attn_ptrs,
                        &mlp_ptrs,
                        &rs_loc_ptrs,
                        prof_on,
                    )?;
                    if !need_final_hc {
                        self.arena.restore(pp_meta_mark);
                        return Ok(());
                    }
                } else {
                    // Kill-switch fallback (`SM75_BETA9_SP4_L0_PLE=0`): compact Layer 0 + full-token
                    // Layer-1 PLE + handoff to unified `run_sp4_ring_range(1..num_layers)`.
                    let start_layer = if has_ple && num_layers > QWEN4_PLE_LAYER_IDX {
                        for m in 0..3 {
                            self.stage_profiler
                                .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                            self.run_hc_block_fused(
                                cublas,
                                HcTarget::Attn(0),
                                hc_ptrs[m],
                                None,
                                None,
                                inj_ptrs[m],
                                bin_ptrs[m],
                                bout_ptrs[m],
                                mb_tok_len[m],
                                false,
                            )?;
                            self.stage_profiler
                                .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                            self.run_layer_seq_mixer_with_slot(
                                cublas,
                                0,
                                &mb_views[m],
                                Some(&mb_ems[m]),
                                bin_ptrs[m] as *const c_void,
                                attn_ptrs[m],
                                None,
                                0,
                            )?;
                            self.stage_profiler
                                .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                            self.run_hc_block_fused(
                                cublas,
                                HcTarget::Mlp(0),
                                hc_ptrs[m],
                                Some(attn_ptrs[m] as *const c_void),
                                None,
                                inj_ptrs[m],
                                bin_ptrs[m],
                                bout_ptrs[m],
                                mb_tok_len[m],
                                false,
                            )?;
                            self.stage_profiler
                                .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                            self.stage_profiler
                                .start_stage_on_stream(PrefillStageKind::MoeOrMlp, Some(&self.stream));
                            self.run_layer_moe(
                                cublas,
                                0,
                                &mb_views[m],
                                bin_ptrs[m] as *const c_void,
                                mlp_ptrs[m],
                            )?;
                            self.stage_profiler
                                .end_stage_on_stream(PrefillStageKind::MoeOrMlp, Some(&self.stream));
                            self.stage_profiler
                                .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                            self.tp_allreduce_transformer_fp16(
                                mlp_ptrs[m] as *const c_void,
                                bout_ptrs[m],
                                mb_tok_len[m],
                                QWEN4_HIDDEN_SIZE,
                                false,
                            )?;
                            self.stage_profiler
                                .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                            self.stage_profiler
                                .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                            self.aot.hc_combine_norm_fp16(
                                hc_ptrs[m] as *const c_void,
                                bout_ptrs[m] as *const c_void,
                                inj_ptrs[m] as *const c_void,
                                std::ptr::null(),
                                hc_ptrs[m],
                                std::ptr::null_mut(),
                                mb_tok_len[m] as i64,
                                QWEN4_HIDDEN_SIZE as i32,
                                QWEN4_HC_COUNT as i32,
                                QWEN4_RMS_EPS,
                                self.stream.raw(),
                            )?;
                            self.stage_profiler
                                .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                        }
                        if dump_on {
                            self.dump_hidden_stats(
                                "layer1_pre_ple",
                                d_hc_streams_ptr as *const c_void,
                                dump_last_tok,
                                QWEN4_HC_HIDDEN,
                                total_tokens,
                            )?;
                        }
                        self.stage_profiler
                            .start_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
                        self.run_layer1_ple_stage(
                            cublas,
                            view,
                            eager,
                            d_hc_streams_ptr,
                            d_ple_prefetch_buf
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr()),
                            ple_prefetched_ok,
                            dump_on,
                            dump_last_tok,
                        )?;
                        self.stage_profiler
                            .end_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
                        QWEN4_PLE_LAYER_IDX
                    } else {
                        0usize
                    };

                    let sp_ring_mark = if use_compact_sp4 {
                        for m in 0..3 {
                            let tl = mb_t_loc[m];
                            let src_hc = (hc_ptrs[m] as *const u8)
                                .add(self.rank * tl * QWEN4_HC_HIDDEN * 2)
                                as *const c_void;
                            self.runtime.memcpy_d2d_async(
                                hc_loc_ptrs[m],
                                src_hc,
                                tl * QWEN4_HC_HIDDEN * 2,
                                &self.stream,
                            )?;
                            let src_inj = (inj_ptrs[m] as *const u8)
                                .add(self.rank * tl * QWEN4_HC_COUNT * 2)
                                as *const c_void;
                            self.runtime.memcpy_d2d_async(
                                inj_loc_ptrs[m],
                                src_inj,
                                tl * QWEN4_HC_COUNT * 2,
                                &self.stream,
                            )?;
                        }
                        self.arena.restore(l0_compact_mark);
                        upload_mb_view_dev_ptrs(
                            &mut self.arena,
                            &self.runtime,
                            &self.stream,
                            &mut mb_views,
                        )?;
                        l0_compact_mark
                    } else {
                        pp_meta_mark
                    };

                    let mut rs_loc_ptrs = vec![std::ptr::null_mut(); n_mb];
                    let mut bin_loc_ptrs = vec![std::ptr::null_mut(); n_mb];
                    for m in 0..n_mb {
                        let b_rs = self.arena.alloc(mb_shard_elems[m] * 2)?;
                        let b_bin = self.arena.alloc(mb_shard_elems[m] * 2)?;
                        rs_loc_ptrs[m] = b_rs.as_mut_ptr();
                        bin_loc_ptrs[m] = b_bin.as_mut_ptr();
                    }

                    self.run_sp4_ring_range(
                        cublas,
                        start_layer,
                        num_layers,
                        false,
                        need_final_hc,
                        use_pp_push_sp4,
                        hp_ar_opt.as_ref(),
                        &mb_views,
                        &mb_ems,
                        &mb_tok_len,
                        &mb_t_loc,
                        &mb_shard_elems,
                        &hc_loc_ptrs,
                        &inj_loc_ptrs,
                        &bin_ptrs,
                        &bin_loc_ptrs,
                        &attn_ptrs,
                        &mlp_ptrs,
                        &rs_loc_ptrs,
                        prof_on,
                    )?;
                    if !need_final_hc {
                        self.arena.restore(sp_ring_mark);
                        return Ok(());
                    }
                }
            } else {
                // =========================================================================
                // Contract C-202 / v0.2.2-beta10 (P0-4): 2-Microbatch Full-Token Lossless AR
                // Ping-Pong (`DirectP2pButterfly` 0-DDR4 CE-DMA | `HierP2pHostPinned` 0.5x-DDR4 |
                // `HostPinnedAsyncArEngine` L3-resident ~1 MiB/chunk async AVX2 + high-prio DMA |
                // legacy `HostPinnedAllReduceState` fallback):
                // Double-buffered `slot = m & 1` overlaps `AR(m)` 100% with `Compute(m ^ 1)`,
                // overlaps Layer-1 PLE CPU/H2D gather with in-flight `pend_ar[0]`/`pend_ar[1]`,
                // and drains any in-flight tickets via `drain_prefill_ar_2mb_on_error` on errors!
                // =========================================================================
                assert_eq!(n_mb, 2);
                let c202_ar_opt = self.c202_prefill_ar.clone();
                let mut pend_ar: [Option<PrefillAr2MbTicket>; 2] = [None, None];
                let mut ep_attn: [Option<PrefillAr2MbTicket>; 2] = [None, None];
                let pp2_res: Result<bool> = (|| -> Result<bool> {
                    for layer_idx in 0..num_layers {
                        if layer_idx == QWEN4_PLE_LAYER_IDX && has_ple {
                            // Overlap CPU/H2D Layer-1 PLE token gathering on `self.copy_stream`
                            // with Layer 0's in-flight `pend_ar[0]`/`pend_ar[1]` AR draining!
                            let ple_overlap_mark = self.arena.checkpoint();
                            let mut layer1_ple_ptr = d_ple_prefetch_buf
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr());
                            let mut layer1_ple_ok = ple_prefetched_ok;
                            let mut used_temp_ple_buf = false;
                            if !layer1_ple_ok
                                && !view.in_cuda_graph
                                && view.d_ple_emb.is_null()
                                && self.ple_table.is_some()
                                && eager.is_some()
                            {
                                let dst_ptr = if let Some(ref d_ple_dst) = d_ple_prefetch_buf {
                                    d_ple_dst.as_mut_ptr()
                                } else {
                                    let local_fit = self.arena.remaining_bytes()
                                        >= ple_prefetch_bytes.saturating_add(4096);
                                    if self.tp_sync.barrier_all_ok(self.rank as u32, local_fit) {
                                        let tmp = self.arena.alloc(ple_prefetch_bytes)?;
                                        used_temp_ple_buf = true;
                                        tmp.as_mut_ptr()
                                    } else {
                                        std::ptr::null_mut()
                                    }
                                };
                                if !dst_ptr.is_null() {
                                    layer1_ple_ok = self.prefetch_layer1_ple_async(
                                        eager,
                                        total_tokens,
                                        dst_ptr,
                                    )?;
                                    if layer1_ple_ok {
                                        layer1_ple_ptr = dst_ptr as *const c_void;
                                    }
                                }
                            }

                            for m in 0..2 {
                                if let Some(tk) = pend_ar[m].take() {
                                    let t_ar = prof_begin_opt(
                                        &mut self.profiler,
                                        &self.runtime,
                                        &self.stream,
                                        prof_on,
                                    )?;
                                    self.stage_profiler.start_stage_on_stream(
                                        PrefillStageKind::CommAr,
                                        Some(&self.stream),
                                    );
                                    wait_prefill_ar_2mb(
                                        c202_ar_opt.as_ref(),
                                        hp_ar_opt.as_ref(),
                                        self.rank,
                                        tk,
                                        &self.stream,
                                    )?;
                                    self.stage_profiler.end_stage_on_stream(
                                        PrefillStageKind::CommAr,
                                        Some(&self.stream),
                                    );
                                    prof_end_opt(
                                        &mut self.profiler,
                                        &self.runtime,
                                        &self.stream,
                                        prof_on,
                                        t_ar,
                                        PROF_COMM_AR,
                                    )?;
                                    let t_hc = prof_begin_opt(
                                        &mut self.profiler,
                                        &self.runtime,
                                        &self.stream,
                                        prof_on,
                                    )?;
                                    self.stage_profiler.start_stage_on_stream(
                                        PrefillStageKind::Hc,
                                        Some(&self.stream),
                                    );
                                    self.aot.hc_combine_norm_fp16(
                                        hc_ptrs[m] as *const c_void,
                                        bout_ptrs[m] as *const c_void,
                                        inj_ptrs[m] as *const c_void,
                                        std::ptr::null(),
                                        hc_ptrs[m],
                                        std::ptr::null_mut(),
                                        mb_tok_len[m] as i64,
                                        QWEN4_HIDDEN_SIZE as i32,
                                        QWEN4_HC_COUNT as i32,
                                        QWEN4_RMS_EPS,
                                        self.stream.raw(),
                                    )?;
                                    self.stage_profiler.end_stage_on_stream(
                                        PrefillStageKind::Hc,
                                        Some(&self.stream),
                                    );
                                    prof_end_opt(
                                        &mut self.profiler,
                                        &self.runtime,
                                        &self.stream,
                                        prof_on,
                                        t_hc,
                                        PROF_HC,
                                    )?;
                                }
                            }
                            if dump_on {
                                self.dump_hidden_stats(
                                    "layer1_pre_ple",
                                    d_hc_streams_ptr as *const c_void,
                                    dump_last_tok,
                                    QWEN4_HC_HIDDEN,
                                    total_tokens,
                                )?;
                            }
                            self.stage_profiler.start_stage_on_stream(
                                PrefillStageKind::EmbedPle,
                                Some(&self.stream),
                            );
                            self.run_layer1_ple_stage(
                                cublas,
                                view,
                                eager,
                                d_hc_streams_ptr,
                                layer1_ple_ptr,
                                layer1_ple_ok,
                                dump_on,
                                dump_last_tok,
                            )?;
                            self.stage_profiler.end_stage_on_stream(
                                PrefillStageKind::EmbedPle,
                                Some(&self.stream),
                            );
                            if used_temp_ple_buf {
                                self.arena.restore(ple_overlap_mark);
                            }
                        }

                        let qsa_kv_mark = self.arena.checkpoint();
                        let qsa_kv_pair = if qsa_single_seq_start_zero
                            && matches!(
                                self.layers[layer_idx].attn,
                                AttentionBlockWeights::Qsa { .. }
                            )
                        {
                            let kv_pad_toks =
                                total_tokens.div_ceil(QWEN4_QSA_PAGE_SIZE) * QWEN4_QSA_PAGE_SIZE;
                            let kv_bytes = kv_pad_toks * self.qsa_kv_heads * 256 * 2;
                            let d_k_full = self.arena.alloc(kv_bytes)?;
                            let d_v_full = self.arena.alloc(kv_bytes)?;
                            Some((d_k_full.as_mut_ptr(), d_v_full.as_mut_ptr()))
                        } else {
                            None
                        };

                        let skip_final_ar = (layer_idx + 1 == num_layers) && !need_final_hc;
                        for m in 0..2 {
                            let pend_red = if let Some(tk) = pend_ar[m].take() {
                                let t_ar = prof_begin_opt(
                                    &mut self.profiler,
                                    &self.runtime,
                                    &self.stream,
                                    prof_on,
                                )?;
                                self.stage_profiler.start_stage_on_stream(
                                    PrefillStageKind::CommAr,
                                    Some(&self.stream),
                                );
                                wait_prefill_ar_2mb(
                                    c202_ar_opt.as_ref(),
                                    hp_ar_opt.as_ref(),
                                    self.rank,
                                    tk,
                                    &self.stream,
                                )?;
                                self.stage_profiler.end_stage_on_stream(
                                    PrefillStageKind::CommAr,
                                    Some(&self.stream),
                                );
                                prof_end_opt(
                                    &mut self.profiler,
                                    &self.runtime,
                                    &self.stream,
                                    prof_on,
                                    t_ar,
                                    PROF_COMM_AR,
                                )?;
                                Some(bout_ptrs[m] as *const c_void)
                            } else {
                                None
                            };
                            self.stage_profiler
                                .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                            self.run_hc_block_fused(
                                cublas,
                                HcTarget::Attn(layer_idx),
                                hc_ptrs[m],
                                None,
                                pend_red,
                                inj_ptrs[m],
                                bin_ptrs[m],
                                bout_ptrs[m],
                                mb_tok_len[m],
                                false,
                            )?;
                            self.stage_profiler
                                .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                            if !mb_views[m].d_dflash_aux.is_null() {
                                if let Some(feat_idx) =
                                    DFLASH2_TAP_LAYERS.iter().position(|&l| l == layer_idx)
                                {
                                    self.aot.copy_strided_rows_fp16(
                                        bin_ptrs[m] as *const c_void,
                                        mb_views[m].d_dflash_aux,
                                        mb_tok_len[m] as i64,
                                        QWEN4_HIDDEN_SIZE as i32,
                                        (5 * QWEN4_HIDDEN_SIZE) as i32,
                                        (feat_idx * QWEN4_HIDDEN_SIZE) as i32,
                                        self.stream.raw(),
                                    )?;
                                }
                            }
                            let share = qsa_kv_pair.map(|(kf, vf)| QsaLocalKvShare {
                                k_full: kf,
                                v_full: vf,
                                tok_offset: mb_tok_start[m],
                                total_kv_tokens: mb_tok_start[m] + mb_tok_len[m],
                            });
                            // #5A: Forward `mb_slot = m & 1` for 2-MB Ping-Pong async i32 AllGather!
                            self.run_layer_seq_mixer_with_slot(
                                cublas,
                                layer_idx,
                                &mb_views[m],
                                Some(&mb_ems[m]),
                                bin_ptrs[m] as *const c_void,
                                attn_ptrs[m],
                                share,
                                m & 1,
                            )?;
                            self.stage_profiler.start_stage_on_stream(
                                PrefillStageKind::CommAr,
                                Some(&self.stream),
                            );
                            ep_attn[m] = Some(self.submit_prefill_transformer_ar_2mb(
                                c202_ar_opt.as_ref(),
                                hp_ar_opt.as_ref(),
                                attn_ptrs[m] as *const c_void,
                                bout_ptrs[m],
                                mb_elems[m],
                                m & 1,
                            )?);
                            self.stage_profiler.end_stage_on_stream(
                                PrefillStageKind::CommAr,
                                Some(&self.stream),
                            );
                        }
                        self.arena.restore(qsa_kv_mark);

                        for m in 0..2 {
                            if let Some(tk_a) = ep_attn[m].take() {
                                let t_ar = prof_begin_opt(
                                    &mut self.profiler,
                                    &self.runtime,
                                    &self.stream,
                                    prof_on,
                                )?;
                                self.stage_profiler.start_stage_on_stream(
                                    PrefillStageKind::CommAr,
                                    Some(&self.stream),
                                );
                                wait_prefill_ar_2mb(
                                    c202_ar_opt.as_ref(),
                                    hp_ar_opt.as_ref(),
                                    self.rank,
                                    tk_a,
                                    &self.stream,
                                )?;
                                self.stage_profiler.end_stage_on_stream(
                                    PrefillStageKind::CommAr,
                                    Some(&self.stream),
                                );
                                prof_end_opt(
                                    &mut self.profiler,
                                    &self.runtime,
                                    &self.stream,
                                    prof_on,
                                    t_ar,
                                    PROF_COMM_AR,
                                )?;
                            }
                            self.stage_profiler
                                .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                            self.run_hc_block_fused(
                                cublas,
                                HcTarget::Mlp(layer_idx),
                                hc_ptrs[m],
                                None,
                                Some(bout_ptrs[m] as *const c_void),
                                inj_ptrs[m],
                                bin_ptrs[m],
                                bout_ptrs[m],
                                mb_tok_len[m],
                                false,
                            )?;
                            self.stage_profiler
                                .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                            self.stage_profiler.start_stage_on_stream(
                                PrefillStageKind::MoeOrMlp,
                                Some(&self.stream),
                            );
                            self.run_layer_moe(
                                cublas,
                                layer_idx,
                                &mb_views[m],
                                bin_ptrs[m] as *const c_void,
                                mlp_ptrs[m],
                            )?;
                            self.stage_profiler.end_stage_on_stream(
                                PrefillStageKind::MoeOrMlp,
                                Some(&self.stream),
                            );
                            if !skip_final_ar {
                                self.stage_profiler.start_stage_on_stream(
                                    PrefillStageKind::CommAr,
                                    Some(&self.stream),
                                );
                                pend_ar[m] = Some(self.submit_prefill_transformer_ar_2mb(
                                    c202_ar_opt.as_ref(),
                                    hp_ar_opt.as_ref(),
                                    mlp_ptrs[m] as *const c_void,
                                    bout_ptrs[m],
                                    mb_elems[m],
                                    m & 1,
                                )?);
                                self.stage_profiler.end_stage_on_stream(
                                    PrefillStageKind::CommAr,
                                    Some(&self.stream),
                                );
                            }
                        }
                    }

                    if !need_final_hc {
                        return Ok(true);
                    }

                    for m in 0..2 {
                        let final_red = if let Some(tk) = pend_ar[m].take() {
                            let t_ar = prof_begin_opt(
                                &mut self.profiler,
                                &self.runtime,
                                &self.stream,
                                prof_on,
                            )?;
                            self.stage_profiler.start_stage_on_stream(
                                PrefillStageKind::CommAr,
                                Some(&self.stream),
                            );
                            wait_prefill_ar_2mb(
                                c202_ar_opt.as_ref(),
                                hp_ar_opt.as_ref(),
                                self.rank,
                                tk,
                                &self.stream,
                            )?;
                            self.stage_profiler.end_stage_on_stream(
                                PrefillStageKind::CommAr,
                                Some(&self.stream),
                            );
                            prof_end_opt(
                                &mut self.profiler,
                                &self.runtime,
                                &self.stream,
                                prof_on,
                                t_ar,
                                PROF_COMM_AR,
                            )?;
                            Some(bout_ptrs[m] as *const c_void)
                        } else {
                            None
                        };
                        self.stage_profiler
                            .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                        self.run_hc_block_fused(
                            cublas,
                            HcTarget::Final,
                            hc_ptrs[m],
                            None,
                            final_red,
                            inj_ptrs[m],
                            bin_ptrs[m],
                            bout_ptrs[m],
                            mb_tok_len[m],
                            false,
                        )?;
                        self.stage_profiler
                            .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                    }
                    if !view.d_mtp_multi_hidden.is_null() {
                        self.runtime.memcpy_d2d_async(
                            view.d_mtp_multi_hidden,
                            d_hc_streams_ptr as *const c_void,
                            total_tokens * QWEN4_HC_HIDDEN * 2,
                            &self.stream,
                        )?;
                    }
                    Ok(false)
                })();

                match pp2_res {
                    Ok(true) => {
                        self.arena.restore(pp_meta_mark);
                        return Ok(());
                    }
                    Ok(false) => {}
                    Err(err) => {
                        if let Some(ref b) = c202_ar_opt {
                            b.abort();
                        }
                        if let Some(ref h) = hp_ar_opt {
                            h.abort();
                        }
                        for tk in ep_attn.into_iter().flatten() {
                            drain_prefill_ar_2mb_on_error(
                                c202_ar_opt.as_ref(),
                                hp_ar_opt.as_ref(),
                                tk,
                            );
                        }
                        for tk in pend_ar.into_iter().flatten() {
                            drain_prefill_ar_2mb_on_error(
                                c202_ar_opt.as_ref(),
                                hp_ar_opt.as_ref(),
                                tk,
                            );
                        }
                        let _ = self.copy_stream.synchronize();
                        return Err(err);
                    }
                }
            }
            self.arena.restore(if use_compact_sp4 && !use_direct_sp4_3mb {
                l0_compact_mark
            } else {
                pp_meta_mark
            });
            pingpong_final_hc_done = true;
        } else {
            for layer_idx in layer_range {
                // Optional DeepStack multimodal visual injection on matching transformer layers
                // (Contract C-203: bounded `<= 32 MiB` H2D scatter, indexing by original `vis_row`).
                if let Some(vb) = vision_batch_opt {
                    if !vision_scatter_ops.is_empty() && !d_hc_streams_ptr.is_null() {
                        if let Some((_, ds_f16)) = vb
                            .deepstack_embeds
                            .iter()
                            .find(|(l, data)| *l as usize == layer_idx && !data.is_empty())
                        {
                            let total_ds_rows = ds_f16.len() / QWEN4_HIDDEN_SIZE;
                            let valid_end =
                                vision_scatter_ops.partition_point(|&(vr, _)| vr < total_ds_rows);
                            let ops = &vision_scatter_ops[..valid_end];
                            if !ops.is_empty() {
                                let ds_mark = self.arena.checkpoint();
                                let row_bytes = QWEN4_HIDDEN_SIZE * 2;
                                let per_tok_bytes = row_bytes + std::mem::size_of::<i32>();
                                let max_fit_rows = self
                                    .arena
                                    .remaining_bytes()
                                    .saturating_sub(1024 * 1024)
                                    / per_tok_bytes;
                                let stage_cap = ops.len().min(
                                    VISION_SCATTER_MAX_TOKENS_PER_CHUNK.min(max_fit_rows.max(1)),
                                );
                                let d_ds_emb = self.arena.alloc(stage_cap * row_bytes)?;
                                let d_ds_idx = self.arena.alloc_typed::<i32>(stage_cap)?;
                                let mut stream_indices = Vec::with_capacity(stage_cap);
                                let mut op_idx = 0usize;
                                while op_idx < ops.len() {
                                    let vr0 = ops[op_idx].0;
                                    let mut cur_rows = 1usize;
                                    while op_idx + cur_rows < ops.len()
                                        && cur_rows < stage_cap
                                        && ops[op_idx + cur_rows].0 == vr0 + cur_rows
                                    {
                                        cur_rows += 1;
                                    }
                                    let ds_start = vr0 * QWEN4_HIDDEN_SIZE;
                                    let ds_end = (vr0 + cur_rows) * QWEN4_HIDDEN_SIZE;
                                    self.runtime.memcpy_h2d_async(
                                        d_ds_emb.as_mut_ptr(),
                                        bytemuck::cast_slice(&ds_f16[ds_start..ds_end]),
                                        &self.stream,
                                    )?;
                                    // Inject into each of the 4 HC streams (`[T, 4, H]` strided via stream-0..3 views).
                                    for c in 0..QWEN4_HC_COUNT {
                                        stream_indices.clear();
                                        stream_indices.extend(
                                            ops[op_idx..op_idx + cur_rows]
                                                .iter()
                                                .map(|&(_, p)| p * (QWEN4_HC_COUNT as i32) + (c as i32)),
                                        );
                                        self.runtime.memcpy_h2d_async(
                                            d_ds_idx.as_mut_ptr(),
                                            bytemuck::cast_slice(&stream_indices),
                                            &self.stream,
                                        )?;
                                        self.aot.vit_deepstack_inject_fp16(
                                            d_hc_streams_ptr,
                                            d_ds_emb.as_ptr(),
                                            d_ds_idx.as_ptr() as *const i32,
                                            cur_rows as i32,
                                            QWEN4_HIDDEN_SIZE as i32,
                                            self.stream.raw(),
                                        )?;
                                    }
                                    op_idx += cur_rows;
                                }
                                self.arena.restore(ds_mark);
                            }
                        }
                    }
                }

                // Prefill HC-SP activates at Layer 0 when `use_direct_sp4_single` (#7), or
                // immediately after Layer 1 PLE otherwise.
                let layer_hc_sp = use_hc_sp
                    && (use_direct_sp4_single || !has_ple || layer_idx >= QWEN4_PLE_LAYER_IDX);

                // --- Layer 1 PLE/Engram BEFORE attn_hyper_connection ---
                if layer_idx == QWEN4_PLE_LAYER_IDX
                    && self.ple_weights.is_some()
                    && self.ple_conv_state.is_some()
                {
                    if use_direct_sp4_single {
                        // #7 Single-Batch Direct SP4: RS(MoE 0) -> combine-only HC -> SP4 PLE!
                        if let Some(local_ptr) = pending_unreduced.take() {
                            let rs_buf = d_hc_rs_buf.as_ref().unwrap().as_mut_ptr();
                            let t_rs = prof_begin_opt(
                                &mut self.profiler,
                                &self.runtime,
                                &self.stream,
                                prof_on,
                            )?;
                            self.stage_profiler.start_stage_on_stream(
                                PrefillStageKind::CommAr,
                                Some(&self.stream),
                            );
                            self.hc_sp_reduce_scatter_transformer_f16(
                                local_ptr,
                                rs_buf,
                                t_local * QWEN4_HIDDEN_SIZE,
                            )?;
                            self.stage_profiler.end_stage_on_stream(
                                PrefillStageKind::CommAr,
                                Some(&self.stream),
                            );
                            prof_end_opt(
                                &mut self.profiler,
                                &self.runtime,
                                &self.stream,
                                prof_on,
                                t_rs,
                                PROF_COMM_AR,
                            )?;
                            let t_hc = prof_begin_opt(
                                &mut self.profiler,
                                &self.runtime,
                                &self.stream,
                                prof_on,
                            )?;
                            self.stage_profiler.start_stage_on_stream(
                                PrefillStageKind::Hc,
                                Some(&self.stream),
                            );
                            self.aot.hc_combine_norm_fp16(
                                d_hc_local_ptr as *const c_void,
                                rs_buf as *const c_void,
                                d_inj_local_ptr as *const c_void,
                                std::ptr::null(),
                                d_hc_local_ptr,
                                std::ptr::null_mut(),
                                t_local as i64,
                                QWEN4_HIDDEN_SIZE as i32,
                                QWEN4_HC_COUNT as i32,
                                QWEN4_RMS_EPS,
                                self.stream.raw(),
                            )?;
                            self.stage_profiler.end_stage_on_stream(
                                PrefillStageKind::Hc,
                                Some(&self.stream),
                            );
                            prof_end_opt(
                                &mut self.profiler,
                                &self.runtime,
                                &self.stream,
                                prof_on,
                                t_hc,
                                PROF_HC,
                            )?;
                        }
                        if dump_on && self.rank == 0 {
                            let dump_loc_tok = total_tokens.min(t_local).saturating_sub(1);
                            self.dump_hidden_stats(
                                "layer1_pre_ple",
                                d_hc_local_ptr as *const c_void,
                                dump_loc_tok,
                                QWEN4_HC_HIDDEN,
                                total_tokens,
                            )?;
                        }
                        let sp4_layout = sp4_ple_layout_opt
                            .expect("Sp4ShardLayout::SingleBatch required for direct SP4");
                        self.stage_profiler.start_stage_on_stream(
                            PrefillStageKind::EmbedPle,
                            Some(&self.stream),
                        );
                        self.run_layer1_ple_sp4(
                            cublas,
                            &sp4_layout,
                            view,
                            eager.unwrap(),
                            &[d_hc_local_ptr],
                            d_ple_prefetch_buf
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr()),
                            ple_prefetched_ok,
                            dump_on,
                        )?;
                        self.stage_profiler.end_stage_on_stream(
                            PrefillStageKind::EmbedPle,
                            Some(&self.stream),
                        );
                    } else {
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
                                        d_hc_streams_ptr as *const c_void,
                                        d_inj_logits_ptr as *const c_void,
                                        std::ptr::null(),
                                        d_hc_streams_ptr,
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
                                    self.stage_profiler.start_stage_on_stream(
                                        PrefillStageKind::CommAr,
                                        Some(&self.stream),
                                    );
                                    self.tp_allreduce_transformer_fp16(
                                        local_ptr,
                                        d_block_out_ptr,
                                        total_tokens,
                                        QWEN4_HIDDEN_SIZE,
                                        view.in_cuda_graph,
                                    )?;
                                    self.stage_profiler.end_stage_on_stream(
                                        PrefillStageKind::CommAr,
                                        Some(&self.stream),
                                    );
                                    prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
                                    d_block_out_ptr as *const c_void
                                } else {
                                    local_ptr
                                };
                                let t_hc = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                                self.stage_profiler.start_stage_on_stream(
                                    PrefillStageKind::Hc,
                                    Some(&self.stream),
                                );
                                self.aot.hc_combine_norm_fp16(
                                    d_hc_streams_ptr as *const c_void,
                                    red_ptr,
                                    d_inj_logits_ptr as *const c_void,
                                    std::ptr::null(),
                                    d_hc_streams_ptr,
                                    std::ptr::null_mut(),
                                    total_tokens as i64,
                                    QWEN4_HIDDEN_SIZE as i32,
                                    QWEN4_HC_COUNT as i32,
                                    QWEN4_RMS_EPS,
                                    self.stream.raw(),
                                )?;
                                self.stage_profiler.end_stage_on_stream(
                                    PrefillStageKind::Hc,
                                    Some(&self.stream),
                                );
                                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_hc, PROF_HC)?;
                            }
                        }
                        if dump_on {
                            self.dump_hidden_stats(
                                "layer1_pre_ple",
                                d_hc_streams_ptr as *const c_void,
                                dump_last_tok,
                                QWEN4_HC_HIDDEN,
                                total_tokens,
                            )?;
                        }

                        self.stage_profiler.start_stage_on_stream(
                            PrefillStageKind::EmbedPle,
                            Some(&self.stream),
                        );
                        self.run_layer1_ple_stage(
                            cublas,
                            view,
                            eager,
                            d_hc_streams_ptr,
                            d_ple_prefetch_buf
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr()),
                            ple_prefetched_ok,
                            dump_on,
                            dump_last_tok,
                        )?;
                        self.stage_profiler.end_stage_on_stream(
                            PrefillStageKind::EmbedPle,
                            Some(&self.stream),
                        );
                    }
                }

                // --- Attention / GDN HyperConnection ---
                if layer_hc_sp {
                    let rs_buf = d_hc_rs_buf.as_ref().unwrap().as_mut_ptr();
                    let bin_loc = d_hc_block_in_local.as_ref().unwrap().as_mut_ptr();
                    let pending_reduced = if let Some(pend_ptr) = pending_unreduced.take() {
                        let t_rs =
                            prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        self.stage_profiler
                            .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                        self.hc_sp_reduce_scatter_transformer_f16(
                            pend_ptr,
                            rs_buf,
                            t_local * QWEN4_HIDDEN_SIZE,
                        )?;
                        self.stage_profiler
                            .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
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
                    self.stage_profiler
                        .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                    self.run_hc_block_fused(
                        cublas,
                        HcTarget::Attn(layer_idx),
                        d_hc_local_ptr,
                        None,
                        pending_reduced,
                        d_inj_local_ptr,
                        bin_loc,
                        d_block_out_ptr,
                        t_local,
                        false,
                    )?;
                    self.stage_profiler
                        .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                    let t_ag = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    self.stage_profiler
                        .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                    self.hc_sp_all_gather_transformer_f16(
                        bin_loc as *const c_void,
                        d_block_in.as_mut_ptr(),
                        t_local * QWEN4_HIDDEN_SIZE,
                    )?;
                    self.stage_profiler
                        .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                    prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ag, PROF_COMM_AR)?;
                } else {
                    let pend = pending_unreduced.take();
                    self.stage_profiler
                        .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                    if let (true, Some(pend_ptr)) = (use_prefill_2stream_hc, pend) {
                        self.run_hc_block_prefill_overlapped(
                            cublas,
                            HcTarget::Attn(layer_idx),
                            d_hc_streams_ptr,
                            pend_ptr,
                            d_inj_logits_ptr,
                            d_block_in.as_mut_ptr(),
                            d_block_out_ptr,
                            total_tokens,
                        )?;
                    } else {
                        self.run_hc_block_fused(
                            cublas,
                            HcTarget::Attn(layer_idx),
                            d_hc_streams_ptr,
                            pend,
                            None,
                            d_inj_logits_ptr,
                            d_block_in.as_mut_ptr(),
                            d_block_out_ptr,
                            total_tokens,
                            view.in_cuda_graph,
                        )?;
                    }
                    self.stage_profiler
                        .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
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
                self.run_layer_seq_mixer_with_slot(
                    cublas,
                    layer_idx,
                    view,
                    eager,
                    d_block_in.as_ptr(),
                    d_local_attn_out.as_mut_ptr(),
                    None,
                    0,
                )?;

                // --- MLP HyperConnection (fuses P2P AllReduce of `d_local_attn_out` or HC-SP RS/AG!) ---
                if layer_hc_sp {
                    let rs_buf = d_hc_rs_buf.as_ref().unwrap().as_mut_ptr();
                    let bin_loc = d_hc_block_in_local.as_ref().unwrap().as_mut_ptr();
                    let t_rs = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    self.stage_profiler
                        .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                    self.hc_sp_reduce_scatter_transformer_f16(
                        d_local_attn_out.as_ptr(),
                        rs_buf,
                        t_local * QWEN4_HIDDEN_SIZE,
                    )?;
                    self.stage_profiler
                        .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                    prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_rs, PROF_COMM_AR)?;
                    self.stage_profiler
                        .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                    self.run_hc_block_fused(
                        cublas,
                        HcTarget::Mlp(layer_idx),
                        d_hc_local_ptr,
                        None,
                        Some(rs_buf as *const c_void),
                        d_inj_local_ptr,
                        bin_loc,
                        d_block_out_ptr,
                        t_local,
                        false,
                    )?;
                    self.stage_profiler
                        .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                    let t_ag = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    self.stage_profiler
                        .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                    self.hc_sp_all_gather_transformer_f16(
                        bin_loc as *const c_void,
                        d_block_in.as_mut_ptr(),
                        t_local * QWEN4_HIDDEN_SIZE,
                    )?;
                    self.stage_profiler
                        .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                    prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ag, PROF_COMM_AR)?;
                } else if use_prefill_2stream_hc {
                    self.stage_profiler
                        .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                    self.run_hc_block_prefill_overlapped(
                        cublas,
                        HcTarget::Mlp(layer_idx),
                        d_hc_streams_ptr,
                        d_local_attn_out.as_ptr(),
                        d_inj_logits_ptr,
                        d_block_in.as_mut_ptr(),
                        d_block_out_ptr,
                        total_tokens,
                    )?;
                    self.stage_profiler
                        .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                } else {
                    self.stage_profiler
                        .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                    self.run_hc_block_fused(
                        cublas,
                        HcTarget::Mlp(layer_idx),
                        d_hc_streams_ptr,
                        Some(d_local_attn_out.as_ptr()),
                        None,
                        d_inj_logits_ptr,
                        d_block_in.as_mut_ptr(),
                        d_block_out_ptr,
                        total_tokens,
                        view.in_cuda_graph,
                    )?;
                    self.stage_profiler
                        .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                }

                // --- Wave 1 + P0-2: Compact Local-Only EP4 MoE (Zero Silent 2-Chunk Split at T=4096/5120!) ---
                self.stage_profiler
                    .start_stage_on_stream(PrefillStageKind::MoeOrMlp, Some(&self.stream));
                self.run_layer_moe(
                    cublas,
                    layer_idx,
                    view,
                    d_block_in.as_ptr(),
                    d_local_mlp_out.as_mut_ptr(),
                )?;
                self.stage_profiler
                    .end_stage_on_stream(PrefillStageKind::MoeOrMlp, Some(&self.stream));

                // Defer AllReduce / ReduceScatter into next layer's `attn_hc` (or `final_hc_mixer`)!
                pending_unreduced = Some(d_local_mlp_out.as_ptr());

                // P0-5 + #7: Right after Layer-0 GPU kernels are enqueued onto `self.stream`, asynchronously
                // gather Layer-1 PLE (`tp`x smaller when Direct SP4!) into double-buffered pinned host RAM
                // and launch H2D on `self.copy_stream` -> `self.ple_ready_ev`!
                if layer_idx == 0 && use_async_ple_prefetch {
                    if let Some(ref d_ple_dst) = d_ple_prefetch_buf {
                        if let Some(ref sp4_lay) = sp4_ple_layout_opt {
                            ple_prefetched_ok = self.prefetch_layer1_ple_sp4_async(
                                sp4_lay,
                                eager,
                                d_ple_dst.as_mut_ptr(),
                            )?;
                        } else {
                            ple_prefetched_ok = self.prefetch_layer1_ple_async(
                                eager,
                                total_tokens,
                                d_ple_dst.as_mut_ptr(),
                            )?;
                        }
                    }
                }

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
        }

        // Split-Verify L0 exit: persist Layer 0 handoff state into fixed `DecodeGraphIO` buffers
        // so Graph L1..39 resumes cleanly right after `ple_ready_ev`!
        if stage == TransformerStage::EmbedAndLayer0 {
            self.runtime.memcpy_d2d_async(
                self.graph_io.d_split_hc_streams.raw_mut_ptr(),
                d_hc_streams_ptr as *const c_void,
                total_tokens * QWEN4_HC_HIDDEN * 2,
                &self.stream,
            )?;
            self.runtime.memcpy_d2d_async(
                self.graph_io.d_split_inj_logits.raw_mut_ptr(),
                d_inj_logits_ptr as *const c_void,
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
        if !pingpong_final_hc_done {
            if use_hc_sp {
                let rs_buf = d_hc_rs_buf.as_ref().unwrap().as_mut_ptr();
                let bin_loc = d_hc_block_in_local.as_ref().unwrap().as_mut_ptr();
                let pend_ptr = pending_unreduced.take().unwrap();
                let t_rs = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                self.stage_profiler
                    .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                self.hc_sp_reduce_scatter_transformer_f16(
                    pend_ptr,
                    rs_buf,
                    t_local * QWEN4_HIDDEN_SIZE,
                )?;
                self.stage_profiler
                    .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_rs, PROF_COMM_AR)?;
                self.stage_profiler
                    .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                self.run_hc_block_fused(
                    cublas,
                    HcTarget::Final,
                    d_hc_local_ptr,
                    None,
                    Some(rs_buf as *const c_void),
                    d_inj_local_ptr,
                    bin_loc,
                    d_block_out_ptr,
                    t_local,
                    false,
                )?;
                self.stage_profiler
                    .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                let t_ag = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                self.stage_profiler
                    .start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                self.hc_sp_all_gather_transformer_f16(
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
                self.stage_profiler
                    .end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ag, PROF_COMM_AR)?;
            } else {
                let pend = pending_unreduced.take();
                self.stage_profiler
                    .start_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                if let (true, Some(pend_ptr)) = (use_prefill_2stream_hc, pend) {
                    self.run_hc_block_prefill_overlapped(
                        cublas,
                        HcTarget::Final,
                        d_hc_streams_ptr,
                        pend_ptr,
                        d_inj_logits_ptr,
                        d_block_in.as_mut_ptr(),
                        d_block_out_ptr,
                        total_tokens,
                    )?;
                } else {
                    self.run_hc_block_fused(
                        cublas,
                        HcTarget::Final,
                        d_hc_streams_ptr,
                        pend,
                        None,
                        d_inj_logits_ptr,
                        d_block_in.as_mut_ptr(),
                        d_block_out_ptr,
                        total_tokens,
                        view.in_cuda_graph,
                    )?;
                }
                self.stage_profiler
                    .end_stage_on_stream(PrefillStageKind::Hc, Some(&self.stream));
                if !view.d_mtp_multi_hidden.is_null() {
                    self.runtime.memcpy_d2d_async(
                        view.d_mtp_multi_hidden,
                        d_hc_streams_ptr as *const c_void,
                        total_tokens * QWEN4_HC_HIDDEN * 2,
                        &self.stream,
                    )?;
                }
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
        self.stage_profiler
            .start_stage_on_stream(PrefillStageKind::LmHead, Some(&self.stream));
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
            let lm_allow_prefill_fast = !view.in_cuda_graph
                && view.has_prefill
                && is_prefill_fast_token_count(lm_rows);
            dispatch_dense_linear_with_prefill(
                &self.aot,
                cublas,
                &self.stream,
                &mut self.arena,
                &self.int8_act_scratch,
                self.num_sms,
                self.decode_w8a8,
                humming_locks,
                lm_allow_prefill_fast,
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
        self.stage_profiler
            .end_stage_on_stream(PrefillStageKind::LmHead, Some(&self.stream));
        prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_lm, PROF_LM_HEAD)?;

        Ok(())
    }

    /// Reduce per-rank GPU argmax or Top-K outputs across TP ranks, run exact speculative
    /// verification, update `seq_seen_tokens`, and invoke `spec_drafter.propose_after_step`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finalize_and_propose(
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
        let any_stochastic_spec_verify = lm_head_all_rows
            && plan.sequences.iter().any(|s| {
                !s.is_prefill && !s.draft_tokens.is_empty() && s.sampling.temperature > 1e-5
            });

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
            let kept = if any_logprobs || any_stochastic_spec_verify {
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
                let proposed_k = seq.draft_tokens.len();
                let (emitted, acc, bonus, bonus_off, bonus_prob) =
                    if seq.sampling.temperature <= 1e-5 {
                        // Greedy (`temperature == 0.0`): 100% bit-for-bit identical exact-match path.
                        if let Qwen4SpecDrafterGpu::DFlash2(ref mut drafter) = self.spec_drafter {
                            drafter.clear_cached_draft_dists(slot as u32);
                        }
                        let mut seq_preds = row_preds[r0..r0 + slen].to_vec();
                        if !seq_preds.is_empty() {
                            seq_preds[0] = self.enforce_grammar_token(s_idx, seq_preds[0]);
                        }
                        let (emitted, acc, bonus, bonus_off) =
                            verify_draft_rows(&seq_preds, &seq.draft_tokens);
                        (emitted, acc, bonus, bonus_off, row_probs[r0 + bonus_off])
                    } else if let Some((ref m_ids, ref m_vals)) = merged_topk {
                        // Stochastic (`temperature > 0.0`): Leviathan et al. lossless rejection sampling.
                        let cached_q = match self.spec_drafter {
                            Qwen4SpecDrafterGpu::DFlash2(ref mut drafter) => drafter
                                .take_cached_draft_dists(
                                    slot as u32,
                                    seq.seq_id,
                                    &seq.draft_tokens,
                                ),
                            _ => None,
                        };
                        let base_seed = seq
                            .sampling
                            .seed
                            .unwrap_or(0x5157_454E_3400_1337)
                            ^ plan.step_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            ^ (seq.seq_id << 32);
                        let tok0 = seq.token_ids.first().copied().unwrap_or(u32::MAX);
                        let seen_slot = &self.seq_seen_tokens[slot];
                        let (mut emitted, mut acc, mut bonus, mut bonus_off, bonus_prob) =
                            verify_draft_rows_lossless(
                                m_ids,
                                m_vals,
                                extract_k,
                                r0,
                                slen,
                                &seq.draft_tokens,
                                cached_q.as_deref(),
                                &seq.sampling,
                                |tok| tok == tok0 || seen_slot.contains(&tok),
                                base_seed,
                            );
                        if !emitted.is_empty() {
                            let g0 = self.enforce_grammar_token(s_idx, emitted[0]);
                            if g0 != emitted[0] {
                                emitted.clear();
                                emitted.push(g0);
                                acc = 0;
                                bonus = g0;
                                bonus_off = 0;
                            }
                        }
                        (emitted, acc, bonus, bonus_off, bonus_prob)
                    } else {
                        let mut seq_preds = row_preds[r0..r0 + slen].to_vec();
                        if !seq_preds.is_empty() {
                            seq_preds[0] = self.enforce_grammar_token(s_idx, seq_preds[0]);
                        }
                        let (emitted, acc, bonus, bonus_off) =
                            verify_draft_rows(&seq_preds, &seq.draft_tokens);
                        (emitted, acc, bonus, bonus_off, row_probs[r0 + bonus_off])
                    };

                if let Qwen4SpecDrafterGpu::DFlash2(ref mut drafter) = self.spec_drafter {
                    drafter.observe_seq_acceptance(slot as u32, seq.seq_id, proposed_k, acc);
                }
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
                let _ = bonus_off;
                next_token_ids.push(bonus);
                target_probs.push(bonus_prob);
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
            let spec_adaptive_on = crate::context::spec_adaptive_enabled_for_config(&self.config);
            if !any_prefill {
                let d_slots: Vec<u32> = state_indices.iter().map(|&s| s as u32).collect();
                let proposed = match self.spec_drafter {
                    Qwen4SpecDrafterGpu::DFlash2(ref mut drafter) => {
                        let d_seq_ids: Vec<u64> =
                            plan.sequences.iter().map(|s| s.seq_id).collect();
                        let d_sampling: Vec<&SamplingParams> =
                            plan.sequences.iter().map(|s| &s.sampling).collect();
                        let chosen_k = if spec_adaptive_on && drafter.adaptive_enabled() {
                            drafter.choose_batch_draft_width(&d_slots, &d_seq_ids)
                        } else {
                            drafter.num_spec_tokens()
                        };
                        let sb = DFlash2SamplingBatch {
                            seq_ids: &d_seq_ids,
                            sampling: &d_sampling,
                            step_id: plan.step_id,
                        };
                        drafter.propose_after_step_with_width_and_sampling(
                            &mut refs,
                            &d_slots,
                            &bonus_tokens,
                            &next_positions,
                            row_offsets,
                            &committed_counts,
                            d_dflash_aux,
                            chosen_k,
                            Some(sb),
                        )?
                    }
                    _ => self.spec_drafter.propose_after_step(
                        &mut refs,
                        &d_slots,
                        &bonus_tokens,
                        &next_positions,
                        row_offsets,
                        &committed_counts,
                        d_dflash_aux,
                        d_mtp_multi_hidden,
                    )?,
                };
                for (i, d) in proposed.into_iter().enumerate().take(num_seqs) {
                    next_drafts[i] = d;
                }
            } else {
                // Separate final-prefill seqs (d_dflash_aux=null since `on_prefill_context` already
                // updated SWA ring!) from any co-batched decode seqs (valid `d_dflash_aux`).
                let mut pf_idx = Vec::new();
                let mut pf_slots = Vec::new();
                let mut pf_seq_ids = Vec::new();
                let mut pf_sampling: Vec<&SamplingParams> = Vec::new();
                let mut pf_bonus = Vec::new();
                let mut pf_pos = Vec::new();
                let mut pf_offs = Vec::new();
                let mut pf_cnts = Vec::new();

                let mut dc_idx = Vec::new();
                let mut dc_slots = Vec::new();
                let mut dc_seq_ids = Vec::new();
                let mut dc_sampling: Vec<&SamplingParams> = Vec::new();
                let mut dc_bonus = Vec::new();
                let mut dc_pos = Vec::new();
                let mut dc_offs = Vec::new();
                let mut dc_cnts = Vec::new();

                for (s_idx, seq) in plan.sequences.iter().enumerate() {
                    if seq.is_prefill {
                        if seq.is_final_prefill_chunk {
                            pf_idx.push(s_idx);
                            pf_slots.push(state_indices[s_idx] as u32);
                            pf_seq_ids.push(seq.seq_id);
                            pf_sampling.push(&seq.sampling);
                            pf_bonus.push(bonus_tokens[s_idx]);
                            pf_pos.push(next_positions[s_idx]);
                            pf_offs.push(row_offsets[s_idx]);
                            pf_cnts.push(committed_counts[s_idx]);
                        }
                    } else {
                        dc_idx.push(s_idx);
                        dc_slots.push(state_indices[s_idx] as u32);
                        dc_seq_ids.push(seq.seq_id);
                        dc_sampling.push(&seq.sampling);
                        dc_bonus.push(bonus_tokens[s_idx]);
                        dc_pos.push(next_positions[s_idx]);
                        dc_offs.push(row_offsets[s_idx]);
                        dc_cnts.push(committed_counts[s_idx]);
                    }
                }

                // Compute one aligned adaptive width across all sequences that will decode together
                // on the next step so uniform-length CUDA Graph replay is preserved.
                let mixed_chosen_k = match self.spec_drafter {
                    Qwen4SpecDrafterGpu::DFlash2(ref drafter) => {
                        if spec_adaptive_on && drafter.adaptive_enabled() {
                            if !pf_slots.is_empty() && !dc_slots.is_empty() {
                                let mut all_slots =
                                    Vec::with_capacity(pf_slots.len() + dc_slots.len());
                                all_slots.extend_from_slice(&pf_slots);
                                all_slots.extend_from_slice(&dc_slots);
                                let mut all_seq_ids =
                                    Vec::with_capacity(pf_seq_ids.len() + dc_seq_ids.len());
                                all_seq_ids.extend_from_slice(&pf_seq_ids);
                                all_seq_ids.extend_from_slice(&dc_seq_ids);
                                drafter.choose_batch_draft_width(&all_slots, &all_seq_ids)
                            } else if !dc_slots.is_empty() {
                                drafter.choose_batch_draft_width(&dc_slots, &dc_seq_ids)
                            } else {
                                drafter.choose_batch_draft_width(&pf_slots, &pf_seq_ids)
                            }
                        } else {
                            drafter.num_spec_tokens()
                        }
                    }
                    _ => self.spec_drafter.num_spec_tokens(),
                };

                if !pf_idx.is_empty() {
                    let proposed = match self.spec_drafter {
                        Qwen4SpecDrafterGpu::DFlash2(ref mut drafter) => {
                            let sb = DFlash2SamplingBatch {
                                seq_ids: &pf_seq_ids,
                                sampling: &pf_sampling,
                                step_id: plan.step_id,
                            };
                            drafter.propose_after_step_with_width_and_sampling(
                                &mut refs,
                                &pf_slots,
                                &pf_bonus,
                                &pf_pos,
                                &pf_offs,
                                &pf_cnts,
                                std::ptr::null(),
                                mixed_chosen_k,
                                Some(sb),
                            )?
                        }
                        _ => self.spec_drafter.propose_after_step(
                            &mut refs,
                            &pf_slots,
                            &pf_bonus,
                            &pf_pos,
                            &pf_offs,
                            &pf_cnts,
                            std::ptr::null(),
                            d_mtp_multi_hidden,
                        )?,
                    };
                    for (&s_idx, d) in pf_idx.iter().zip(proposed.into_iter()) {
                        next_drafts[s_idx] = d;
                    }
                }
                if !dc_idx.is_empty() {
                    let proposed = match self.spec_drafter {
                        Qwen4SpecDrafterGpu::DFlash2(ref mut drafter) => {
                            let sb = DFlash2SamplingBatch {
                                seq_ids: &dc_seq_ids,
                                sampling: &dc_sampling,
                                step_id: plan.step_id,
                            };
                            drafter.propose_after_step_with_width_and_sampling(
                                &mut refs,
                                &dc_slots,
                                &dc_bonus,
                                &dc_pos,
                                &dc_offs,
                                &dc_cnts,
                                d_dflash_aux,
                                mixed_chosen_k,
                                Some(sb),
                            )?
                        }
                        _ => self.spec_drafter.propose_after_step(
                            &mut refs,
                            &dc_slots,
                            &dc_bonus,
                            &dc_pos,
                            &dc_offs,
                            &dc_cnts,
                            d_dflash_aux,
                            d_mtp_multi_hidden,
                        )?,
                    };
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

impl ModelForward for Qwen4FullGpuRunner {
    fn geometry(&self) -> &ModelGeometry {
        &self.geom
    }

    fn execution_stream_raw(&self) -> Option<*mut c_void> {
        Some(self.stream.raw())
    }

    fn supports_decode_cuda_graph(&self) -> bool {
        crate::context::cuda_graph_enabled_for_config(&self.config)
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
        self.precapture_internal_decode_graph_impl(plan)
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
        let any_nonzero_mrope_delta = plan.sequences.iter().any(|s| s.mrope_position_delta != 0);
        let mut h_token_ids = Vec::with_capacity(total_tokens);
        let mut h_positions = Vec::with_capacity(total_tokens);
        let mut h_positions_i64 = Vec::with_capacity(total_tokens);
        let mut h_rope_positions = if any_nonzero_mrope_delta {
            Vec::with_capacity(total_tokens)
        } else {
            Vec::new()
        };
        let mut h_rope_positions_i64 = if any_nonzero_mrope_delta {
            Vec::with_capacity(total_tokens)
        } else {
            Vec::new()
        };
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
                if start_pos > 0 && self.ssd_restored_slots[slot] {
                    // Preserve V5 SSD-restored Pool 3 GDN SSM+Conv & Pool 4 PLE Conv while cleanly
                    // resetting non-checkpoint per-slot state (`raw_k_ring`, `slot_owner`, etc.).
                    self.ssd_restored_slots[slot] = false;
                    self.clear_non_ckpt_slot_state(slot, seq.seq_id)?;
                } else {
                    self.reset_slot_state(slot, seq.seq_id)?;
                }
            }
            // PR #53: Re-hydrate cached prefix repetition-penalty history into `seq_seen_tokens`
            // on prefix-hit resumption so repetition_penalty matches uncached cold prefill.
            if !seq.penalty_prefix.is_empty() && self.seq_seen_tokens[slot].is_empty() {
                for &ptok in &seq.penalty_prefix {
                    self.seq_seen_tokens[slot].insert(ptok);
                }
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
                if any_nonzero_mrope_delta {
                    let rope_pos = crate::rope_pos_with_delta(pos, seq.mrope_position_delta);
                    h_rope_positions.push(rope_pos);
                    h_rope_positions_i64.push(rope_pos as i64);
                }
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
        let b_rope_pos = if any_nonzero_mrope_delta {
            total_tokens * 4
        } else {
            0
        };
        let b_rope_pos_i64 = if any_nonzero_mrope_delta {
            total_tokens * 8
        } else {
            0
        };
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
        let o_rope_pos = off; off = align8(off + b_rope_pos);
        let o_rope_pos_i64 = off; off = align8(off + b_rope_pos_i64);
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

        self.eager_pins.ensure_meta_cap(
            &self.runtime,
            &self.tp_sync,
            self.rank,
            self.tp,
            off,
        )?;
        {
            let m = self.eager_pins.meta_buf.as_mut_slice();
            m[o_tok..o_tok + b_tok].copy_from_slice(bytemuck::cast_slice(&h_token_ids));
            m[o_pos..o_pos + b_pos].copy_from_slice(bytemuck::cast_slice(&h_positions));
            m[o_pos_i64..o_pos_i64 + b_pos_i64]
                .copy_from_slice(bytemuck::cast_slice(&h_positions_i64));
            if b_rope_pos > 0 {
                m[o_rope_pos..o_rope_pos + b_rope_pos]
                    .copy_from_slice(bytemuck::cast_slice(&h_rope_positions));
                m[o_rope_pos_i64..o_rope_pos_i64 + b_rope_pos_i64]
                    .copy_from_slice(bytemuck::cast_slice(&h_rope_positions_i64));
            }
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
                            self.seq_seen_tokens[slot].recent_tokens_i32(MAX_GPU_PENALTY_LEN)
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
                            let seen_list: Vec<i32> =
                                self.seq_seen_tokens[slot].recent_tokens_i32(MAX_GPU_PENALTY_LEN);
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
        let d_rope_positions = if b_rope_pos > 0 {
            Some(self.arena.alloc_typed::<i32>(total_tokens)?)
        } else {
            None
        };
        let d_rope_positions_i64 = if b_rope_pos_i64 > 0 {
            Some(self.arena.alloc_typed::<i64>(total_tokens)?)
        } else {
            None
        };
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
            if let Some(ref d_rp) = d_rope_positions {
                self.runtime.memcpy_h2d_async(
                    d_rp.as_mut_ptr(),
                    &m[o_rope_pos..o_rope_pos + b_rope_pos],
                    &self.stream,
                )?;
            }
            if let Some(ref d_rp64) = d_rope_positions_i64 {
                self.runtime.memcpy_h2d_async(
                    d_rp64.as_mut_ptr(),
                    &m[o_rope_pos_i64..o_rope_pos_i64 + b_rope_pos_i64],
                    &self.stream,
                )?;
            }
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

        // P0-1 / Gate 3 Final Polish:
        // - `host_pinned_ar` + `T >= 1024` (when Ping-Pong not disabled): `use_hc_sp = false` here
        //   because the 2-Microbatch Ping-Pong path runs integrated HostPinned RS/AG HC-SP on layers 1..39 + Final!
        // - `host_pinned_ar` + `T in 128..1024` (or `SM75_PREFILL_PINGPONG=0`): `use_hc_sp = true`
        //   routed through lossless `HostPinnedAllReduceState::reduce_scatter_fp16` / `allgather_fp16`!
        let will_run_pingpong = has_prefill
            && total_tokens >= 1024
            && (self.c202_prefill_ar.is_some()
                || self.host_pinned_ar.is_some()
                || self.prefill_p2p.as_ref().is_some_and(|p| {
                    p.push_sp4_ok
                        && resolve_prefill_hc_sp_enabled_with_mode(
                            self.prefill_hc_sp_mode,
                            self.switch_full_mesh,
                        )
                }))
            && !matches!(self.prefill_pingpong_mode, PrefillPingPongMode::Disabled)
            && plan.vision.is_none();
        let use_hc_sp = total_tokens >= 128
            && self.tp > 1
            && self.runtime.has_nccl()
            && self.nccl_comm.is_some()
            && !(has_prefill
                && total_tokens >= 64
                && (self.prefill_p2p.is_some()
                    || matches!(
                        self.c202_prefill_ar,
                        Some(PrefillAr2MbBackend::DirectP2pButterfly(_))
                    )
                    || (self.c202_prefill_ar.is_some() && self.host_pinned_ar.is_none())))
            && !will_run_pingpong;
        let sel_width = QWEN4_QSA_OUTPUT_WIDTH as i32;

        // Optional 3D Interleaved-MRoPE position buffer & cos/sin cache for multimodal steps
        // (Contract C-203: applies 3D MRoPE cleanly on EVERY prefill chunk — including text-only
        // tail chunks where `vision_token_positions` and `patch_embeds_f16` are empty — as well
        // as mixed batches combining one multimodal chunk with concurrent text sequences).
        // Contract C-301 Bug #2: also extracts the 3D MRoPE T-axis (`flat_3d[0..total_tokens]`)
        // as I64 for `sm75_qsa_compress_store_fp16` arg 3 so compressed-K RoPE aligns with `q_idx`.
        let (d_mrope_pos_3d_ptr, d_mrope_cos_sin_ptr, d_mrope_t_i64_ptr) = if plan.vision.is_some()
        {
            let base_pos = if any_nonzero_mrope_delta {
                &h_rope_positions
            } else {
                &h_positions
            };
            let flat_3d_opt = build_step_mrope_3d_positions(plan, base_pos, &row_offsets)?;
            if let Some(flat_3d) = flat_3d_opt {
                let max_mrope_pos = flat_3d
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    .max(0) as usize
                    + 1;
                let cache_ptr = self.ensure_mrope_cos_sin_cache(max_mrope_pos)?;
                let d_mrope = self.arena.alloc_typed::<i32>(flat_3d.len())?;
                let h_mrope_t_i64 = qwen4_extract_mrope_t_axis_i64(&flat_3d, total_tokens);
                let d_mrope_t_i64 = self.arena.alloc_typed::<i64>(total_tokens)?;
                unsafe {
                    self.runtime.memcpy_h2d_async(
                        d_mrope.as_mut_ptr(),
                        bytemuck::cast_slice(&flat_3d),
                        &self.stream,
                    )?;
                    self.runtime.memcpy_h2d_async(
                        d_mrope_t_i64.as_mut_ptr(),
                        bytemuck::cast_slice(&h_mrope_t_i64),
                        &self.stream,
                    )?;
                }
                (
                    d_mrope.as_ptr() as *const i32,
                    cache_ptr,
                    d_mrope_t_i64.as_ptr() as *const i64,
                )
            } else {
                (std::ptr::null(), std::ptr::null(), std::ptr::null())
            }
        } else {
            (std::ptr::null(), std::ptr::null(), std::ptr::null())
        };

        let d_rope_positions_ptr = d_rope_positions
            .as_ref()
            .map(|b| b.as_ptr() as *const i32)
            .unwrap_or(d_positions.as_ptr() as *const i32);
        let d_rope_positions_i64_ptr = if !d_mrope_t_i64_ptr.is_null() {
            d_mrope_t_i64_ptr
        } else {
            d_rope_positions_i64
                .as_ref()
                .map(|b| b.as_ptr() as *const i64)
                .unwrap_or(std::ptr::null())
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
            d_rope_positions: d_rope_positions_ptr,
            d_rope_positions_i64: d_rope_positions_i64_ptr,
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
            seq_offset: 0,
            h_cu_seqlens: &h_cu_seqlens,
            h_state_indices: &h_state_indices,
            h_prev_accepted_slots: &h_prev_accepted_slots,
            h_seq_max_vis: &h_seq_max_vis,
            h_token_vis_lens: &h_token_vis_lens,
            h_mid_ckpt_rel_offsets: &h_mid_ckpt_rel_offsets,
            h_mid_ckpt_slots: &h_mid_ckpt_slots,
        };

        let stage_prof_active = has_prefill && total_tokens > 1;
        if stage_prof_active {
            let fast_paths = self.active_prefill_fast_paths();
            self.stage_profiler.begin_step_on_stream(
                total_tokens as u64,
                max_vis.max(0) as u64,
                fast_paths,
                Some(&self.stream),
            );
        }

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
            if stage_prof_active {
                let _ = self.stage_profiler.finish_step_on_stream(Some(&self.stream));
            }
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
        if stage_prof_active {
            let _ = self.stage_profiler.finish_step_on_stream(Some(&self.stream));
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
                    token_offset,
                    block_hash,
                    from_host_payload,
                } => {
                    if *ckpt_slot >= 0 {
                        let exp_off = (*token_offset > 0).then_some(*token_offset as i32);
                        if self.restore_pool3_checkpoint_with_hash_and_offset(
                            Some(*block_hash),
                            *ckpt_slot as usize,
                            *gdn_state_slot,
                            *ple_state_slot,
                            *from_host_payload,
                            exp_off,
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
                                let comp_bytes = self.qsa_indexer_dtype.bytes_per_compressed_page(
                                    comp_page_size as u64,
                                    pool.idx_dim as u64,
                                ) as usize;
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
                                let comp_bytes = self.qsa_indexer_dtype.bytes_per_compressed_page(
                                    comp_page_size as u64,
                                    pool.idx_dim as u64,
                                ) as usize;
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

    fn set_grammar_mask_hook(&mut self, hook: Option<&GrammarMaskHook>) -> Result<()> {
        self.grammar_mask_hook = hook.filter(|h| h.has_any_mask()).cloned();
        Ok(())
    }

    fn pack_cache_status(&self) -> Option<PackCacheStatus> {
        self.pack_cache_status.clone()
    }

    fn take_prefill_stage_timings(&mut self) -> Option<PrefillStageSnapshot> {
        self.stage_profiler.take_last_snapshot()
    }

    fn attach_shared_ssd_v5(
        &mut self,
        shared: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<()> {
        let pair = shared
            .downcast_ref::<(Arc<V5DiskPrefixStore>, Arc<V5WriteCoordinator>)>()
            .ok_or_else(|| {
                Sm75Error::InvalidConfig(
                    "Qwen4FullGpuRunner::attach_shared_ssd_v5 expected (Arc<V5DiskPrefixStore>, Arc<V5WriteCoordinator>)"
                        .to_string(),
                )
            })?;
        self.attach_ssd_prefix_cache(Arc::clone(&pair.0), Arc::clone(&pair.1));
        Ok(())
    }

    fn export_ssd_v5_checkpoint(
        &mut self,
        identity_key: &str,
        checkpoint_key: &str,
        token_len: u32,
        is_on_grid: bool,
        block_ids: &[i32],
        state_slot: i32,
        _swa_ring_slot: i32,
    ) -> Result<bool> {
        if self.ssd_coord.is_none() || state_slot == -1 {
            return Ok(false);
        }
        // Contract C-401: Decode `T1A-H3`'s `POOL3_CKPT_STATE_SLOT_BIAS = -2` sentinel
        // (`state_slot <= -2` -> `pool3_ckpt_slot = Some((-2 - state_slot) as usize)` with strict
        // `require_pool3_ckpt = true` fail-closed guard; `state_slot >= 0` preserves live-slot path).
        let (pool3_ckpt_slot, live_slot, require_pool3_ckpt) =
            if let Some(cs) = decode_pool3_ckpt_state_slot(state_slot) {
                (Some(cs), 0usize, true)
            } else if state_slot >= 0 {
                (None, state_slot as usize, false)
            } else {
                return Ok(false);
            };
        let (rank_identity, rank_key) = qwen4_v5_rank_scoped_keys_with_indexer(
            identity_key,
            checkpoint_key,
            self.rank,
            self.tp,
            self.dcp,
            self.kv_dtype,
            self.qsa_indexer_dtype,
        );
        let mut req_hash = (token_len as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((self.rank as u64).wrapping_add(1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        for &b in identity_key.as_bytes().iter().chain(checkpoint_key.as_bytes()) {
            req_hash = splitmix64(req_hash ^ (b as u64));
        }
        let outcome = self.export_qwen4_checkpoint_to_ssd_nonblocking_with_indexer(
            req_hash.max(1),
            &rank_key,
            &rank_identity,
            token_len,
            block_ids,
            pool3_ckpt_slot,
            live_slot,
            !is_on_grid,
            require_pool3_ckpt,
            self.qsa_indexer_dtype,
        )?;
        Ok(matches!(outcome, AdmitOutcome::Accepted))
    }

    fn restore_ssd_v5_checkpoint(
        &mut self,
        identity_key: &str,
        checkpoint_key: &str,
        token_len: u32,
        block_ids: &[i32],
        state_slot: i32,
        _swa_ring_slot: i32,
    ) -> Result<u32> {
        if self.ssd_store.is_none() || state_slot < 0 {
            return Ok(0);
        }
        let (rank_identity, rank_key) = qwen4_v5_rank_scoped_keys_with_indexer(
            identity_key,
            checkpoint_key,
            self.rank,
            self.tp,
            self.dcp,
            self.kv_dtype,
            self.qsa_indexer_dtype,
        );
        match self.restore_qwen4_checkpoint_from_ssd_inner_with_indexer(
            &rank_key,
            &rank_identity,
            block_ids,
            state_slot as usize,
            self.qsa_indexer_dtype,
        )? {
            Some((restored_len, _)) => Ok(if restored_len > 0 {
                restored_len
            } else {
                token_len
            }),
            None => Ok(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leviathan_lossless_rejection_sampling_recovers_exact_target_distribution() {
        // Target p_T and mismatched draft q_T (including a token in q_T that is OUTSIDE p_T's support!).
        let p_t: Vec<(u32, f32)> = vec![(10, 0.45), (20, 0.25), (30, 0.20), (40, 0.10)];
        let q_t: Vec<(u32, f32)> = vec![(10, 0.25), (20, 0.40), (30, 0.20), (50, 0.15)];

        // 1. Exact analytical marginal check via grid integration of `leviathan_rejection_step`:
        //    P(emit = y) = sum_x q(x) * P(accept x & x==y) + sum_x q(x) * (1 - accept_prob(x)) * P_res(y) == p(y).
        let n_grid = 2000usize;
        let mut marginal: HashMap<u32, f64> = HashMap::new();
        for &(x, q_x) in &q_t {
            let mut accepted_cnt = 0usize;
            for i in 0..n_grid {
                let u_acc = (i as f32 + 0.5) / (n_grid as f32);
                let (ok, tok, _) = leviathan_rejection_step(x, &p_t, Some(&q_t), u_acc, 0.5);
                if ok {
                    assert_eq!(tok, x);
                    accepted_cnt += 1;
                }
            }
            let emp_acc = (accepted_cnt as f64) / (n_grid as f64);
            let p_x = lookup_dist_prob(&p_t, x) as f64;
            let expected_acc = (p_x / (q_x as f64)).min(1.0);
            assert!(
                (emp_acc - expected_acc).abs() < 1e-3,
                "token {x}: emp_acc={emp_acc} vs expected={expected_acc}"
            );
            *marginal.entry(x).or_insert(0.0) += (q_x as f64) * emp_acc;

            // Integrate residual resampling on rejection.
            let rej_mass = (q_x as f64) * (1.0 - emp_acc);
            if rej_mass > 0.0 {
                for j in 0..n_grid {
                    let u_res = (j as f32 + 0.5) / (n_grid as f32);
                    // Force rejection with u_acc = 0.999999 when p_x < q_x.
                    let (ok, tok, _) =
                        leviathan_rejection_step(x, &p_t, Some(&q_t), 0.999_999, u_res);
                    assert!(!ok);
                    *marginal.entry(tok).or_insert(0.0) += rej_mass / (n_grid as f64);
                }
            }
        }
        // Token 50 (only in q_T, not in p_T) MUST have exact 0.0 probability!
        assert_eq!(marginal.get(&50).copied().unwrap_or(0.0), 0.0);
        for &(tok, p_expected) in &p_t {
            let p_actual = marginal.get(&tok).copied().unwrap_or(0.0);
            assert!(
                (p_actual - p_expected as f64).abs() < 1e-3,
                "lossless marginal mismatch for tok={tok}: got {p_actual:.6}, expected {p_expected:.6}"
            );
        }

        // 2. Monte Carlo equivalence check over 100,000 independent seeded draws.
        let trials = 100_000usize;
        let mut counts: HashMap<u32, usize> = HashMap::new();
        for t in 0..trials {
            let u_draft = ((splitmix64(0x1111 ^ (t as u64)) >> 40) as f32) / ((1u64 << 24) as f32);
            let u_acc = ((splitmix64(0x2222 ^ (t as u64)) >> 40) as f32) / ((1u64 << 24) as f32);
            let u_res = ((splitmix64(0x3333 ^ (t as u64)) >> 40) as f32) / ((1u64 << 24) as f32);
            let (draft_tok, _) = sample_from_prob_dist(&q_t, u_draft).unwrap();
            let (_, emitted_tok, _) =
                leviathan_rejection_step(draft_tok, &p_t, Some(&q_t), u_acc, u_res);
            *counts.entry(emitted_tok).or_insert(0) += 1;
        }
        assert_eq!(counts.get(&50).copied().unwrap_or(0), 0);
        for &(tok, p_expected) in &p_t {
            let freq = (*counts.get(&tok).unwrap_or(&0) as f64) / (trials as f64);
            assert!(
                (freq - p_expected as f64).abs() < 0.008,
                "MC mismatch for tok={tok}: freq={freq:.4} vs expected={p_expected:.4}"
            );
        }

        // 3. Safe fallback when p == q (residual_sum == 0 <= 1e-9) or q_T is None.
        let (ok_eq, tok_eq, _) = leviathan_rejection_step(10, &p_t, Some(&p_t), 0.5, 0.2);
        assert!(ok_eq);
        assert_eq!(tok_eq, 10);
        let (_, tok_none, prob_none) = leviathan_rejection_step(999, &p_t, None, 0.5, 0.1);
        assert_eq!(tok_none, 10);
        assert!((prob_none - 0.45).abs() < 1e-6);
    }

    #[test]
    fn verify_draft_rows_greedy_exact_match_and_adaptive_k_accounting() {
        // Greedy (`T == 0.0`) stays strictly exact-match via `verify_draft_rows` and NEVER
        // over-counts unproposed slots when adaptive width `chosen_k < max_k` (e.g. K=3 vs max=7).
        let drafts_k3 = vec![100u32, 200, 300];
        let preds_all_match = vec![100u32, 200, 300, 400];
        let (emitted, acc, bonus, bonus_off) = verify_draft_rows(&preds_all_match, &drafts_k3);
        assert_eq!(acc, 3);
        assert_eq!(bonus, 400);
        assert_eq!(bonus_off, 3);
        assert_eq!(emitted, vec![100, 200, 300, 400]);

        // Partial acceptance at pos 1 out of chosen_k=3.
        let preds_partial = vec![100u32, 999, 300, 400];
        let (emitted2, acc2, bonus2, bonus_off2) = verify_draft_rows(&preds_partial, &drafts_k3);
        assert_eq!(acc2, 1);
        assert_eq!(bonus2, 999);
        assert_eq!(bonus_off2, 1);
        assert_eq!(emitted2, vec![100, 999]);

        // Full-sequence lossless verify at T > 0 with K=3 respects exact `chosen_k = 3` and
        // produces bonus token from row 3 when all 3 drafts are accepted.
        let mut sp = SamplingParams::default();
        sp.temperature = 0.7;
        sp.top_p = 1.0;
        sp.top_k = -1;
        sp.repetition_penalty = 1.0;
        // 4 rows (3 draft + 1 bonus), extract_k = 2
        let m_ids = vec![10u32, 11, 20, 21, 30, 31, 40, 41];
        let m_vals = vec![10.0f32, -20.0, 10.0, -20.0, 10.0, -20.0, 10.0, -20.0];
        let q_dists = vec![
            vec![(10u32, 0.99f32), (11, 0.01)],
            vec![(20u32, 0.99f32), (21, 0.01)],
            vec![(30u32, 0.99f32), (31, 0.01)],
        ];
        let (em_s, acc_s, bonus_s, off_s, prob_s) = verify_draft_rows_lossless(
            &m_ids,
            &m_vals,
            2,
            0,
            4,
            &[10, 20, 30],
            Some(&q_dists),
            &sp,
            |_| false,
            42,
        );
        assert_eq!(acc_s, 3);
        assert_eq!(off_s, 3);
        assert_eq!(bonus_s, 40);
        assert_eq!(em_s, vec![10, 20, 30, 40]);
        assert!(prob_s > 0.99);

        // Greedy T == 0.0 inside `compute_temperature_dist` collapses to argmax (p=1.0).
        let mut sp_greedy = SamplingParams::default();
        sp_greedy.temperature = 0.0;
        let (em_g, acc_g, bonus_g, _, _) = verify_draft_rows_lossless(
            &m_ids,
            &m_vals,
            2,
            0,
            4,
            &[10, 21, 30],
            Some(&q_dists),
            &sp_greedy,
            |_| false,
            42,
        );
        assert_eq!(acc_g, 1);
        assert_eq!(bonus_g, 20);
        assert_eq!(em_g, vec![10, 20]);
    }

    #[test]
    fn pr58_can_plan_hc_sp4_and_pr53_qsa_index_expansion_guards() {
        // PR #58: 3-MB SP4-HC planning requires at least one ready SP4 transport.
        assert!(!can_plan_hc_sp4(false, true, true));
        assert!(!can_plan_hc_sp4(true, false, false));
        assert!(can_plan_hc_sp4(true, true, false));
        assert!(can_plan_hc_sp4(true, false, true));
        assert!(can_plan_hc_sp4(true, true, true));

        // PR #53: NVFP4 QSA fallback always expands sorted block IDs even when max_vis <= 2048.
        assert!(should_expand_sorted_qsa_indices(false, 128, KvCacheDType::Nvfp4));
        assert!(!should_expand_sorted_qsa_indices(false, 128, KvCacheDType::Fp8));
        assert!(should_expand_sorted_qsa_indices(true, 128, KvCacheDType::Fp8));
        assert!(should_expand_sorted_qsa_indices(
            false,
            QWEN4_QSA_OUTPUT_WIDTH as i32 + 1,
            KvCacheDType::Fp8,
        ));
    }
}

/// PR #58: Gate 3-MB SP4-HC ping-pong planning on an active SP4 transport (`host_pinned_ar`
/// coarse host-pinned AR or `prefill_p2p.push_sp4_ok`) so C-202 2-MB Full-AR is never dropped
/// when SP4 transport is unavailable.
#[inline]
pub(crate) fn can_plan_hc_sp4(
    requested: bool,
    coarse_host_ready: bool,
    push_ready: bool,
) -> bool {
    requested && (coarse_host_ready || push_ready)
}

/// PR #53: Predicate guarding lazy QSA sorted-block expansion onto dense KV indices —
/// `KvCacheDType::Nvfp4` MUST always expand even when `max_vis <= QWEN4_QSA_OUTPUT_WIDTH`.
#[inline]
#[allow(dead_code)]
pub(crate) fn should_expand_sorted_qsa_indices(
    use_local_fp16_qsa_prefill: bool,
    max_vis: i32,
    kv_dtype: KvCacheDType,
) -> bool {
    use_local_fp16_qsa_prefill
        || max_vis > QWEN4_QSA_OUTPUT_WIDTH as i32
        || matches!(kv_dtype, KvCacheDType::Nvfp4)
}


