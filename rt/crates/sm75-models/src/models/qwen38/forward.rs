//! Core 64-layer `Qwen3.8-27B` GPU runner (`Qwen38FullGpuRunner`) & `ModelForward`
//! implementation closing ALL cross-model drifts and absorbing PR #22:
//!
//! - **PR #22**: Zero-copy contiguous `block_table` fast path (`q38_dense_table_start`) passed to
//!   `full_attn::run_full_attn_layer`, plus deletion of unused `d_scratch_red` arena buffer and
//!   dead `red_dst != normed_out` branch in `tp_allreduce_add_rmsnorm`.
//! - **Drift D1 (LIVE BUG FIX)**: Deterministic O(1)-amortized `BoundedPenaltyTracker` replacing
//!   unordered `HashSet::iter().take(1024)` repetition penalty + strictly finite clamped logprobs.
//! - **Drift D3**: `CheckpointBank<48>` backed by lazy-pinned `sm75_kvcache::HostStateSlab` +
//!   async `CudaEvent` DMA replacing 96 paged `Vec<Vec<u8>>` heap spills & sync stalls.
//! - **Drift D4**: Native L3 V5 `O_DIRECT` SSD prefix cache hooks (`ssd_v5.rs`).
//! - **Drift D5 & D11**: Startup `init_c202_aot_symbols(&aot)` + `PrefillAr2MbBackend` +
//!   `HostPinnedAllReduceState` + generalized `UnifiedDcpStage` (`TP in {1,2,4,8}`, `DCP in {1,2,4}`).
//! - **Drift D6**: All 48 GDN layers routed through `crate::common::gdn::gdn_sequence_mix::<GATE_SILU>`
//!   unlocking fused `Conv1D + Split + L2Norm` and 2-CTA/SM fused WY prefill chunk recurrence.
//! - **Drift D7 & D8**: Delegated to `decode_graph.rs` (`VerMetaSlab` coalesced single-H2D +
//!   8-tier context ladder lifting Qwen3.8's legacy `4096` DCP1 CUDA Graph ceiling).
//! - **Drift D9**: `VisionEmbedMode::Ephemeral` (0 GiB idle VRAM) + 2 GiB `VisionEmbedCache` +
//!   bounded `<= 32 MiB` vision scatter & DeepStack injection (`common::vision_mrope`).
//! - **Drift D10**: Unified `.sm75pack` v2 ABI + finite-safe `PackQuantSummary` (`pack.rs`).

use super::config::{
    compute_q38_dcp_local_vis_len, compute_q38_dcp_slot, compute_qwen38_tp_shard_layout,
    q38_apply_grammar_mask_f16_shard, q38_build_step_mrope_3d_positions,
    q38_build_token_logprob_entry, q38_dense_table_start, q38_enforce_grammar_token,
    q38_int8_chunk_rows, q38_logical_page_size, q38_should_restore_pool3_in_forward_step,
    q38_verify_draft_rows, resolve_q38_max_decode_graph_ctx,
    resolve_q38_pool3_max_host_spill_slots, Qwen38Config, DEFAULT_QWEN38_POOL3_MAX_SLOTS,
    QWEN38_AUX_TARGET_LAYERS, QWEN38_MAX_POS, QWEN38_PAGE_SIZE, Q38_MAX_DECODE_GRAPH_IDX_BYTES,
    Q38_MAX_GPU_PENALTY_LEN, Q38_STOCHASTIC_EXTRACT_K, Q38_TILED_Q_CHUNK,
};
use super::decode_graph::{Q38DecodeGraphIO, Q38EagerMeta, Q38StepView};
use super::full_attn::{
    q38_can_use_dense_int8_fused_flat, q38_dispatch_linear_prefill, run_full_attn_layer,
    Q38FullAttnCtx,
};
use super::pack::{build_q38_pack_spec, try_hydrate_qwen38_from_pack, try_write_qwen38_pack};
use super::ssd_v5::Q38SsdExportBounceRing;
use super::weights::{
    allocate_q38_int8_act_scratch, has_nvfp4_weight, load_nvfp4_row_sharded_linear,
    load_q38_full_attn_layer, load_q38_gdn_layer, load_q38_mlp_layer, load_q38_vision_transformer,
    q38_dispatch_linear, q38_linear_f16_nt, q38_mlp_nvfp4_prefetch_names, Q38KvPool,
    Q38LayerWeights, Q38MixerWeights, Qwen38LinearWeight,
};
use crate::common::cache_state::{
    compute_rank_kv_dma_offset, resolve_pool3_max_slots, CheckpointBank,
};
use crate::common::comm::{
    init_c202_aot_symbols, should_enable_unified_prefill_ar,
    tp_allreduce_fp16 as common_tp_allreduce_fp16, PrefillAr2MbBackend, UnifiedDcpStage,
};
use crate::common::gdn::{
    gdn_sequence_mix, GdnEagerHostRefs, GdnLayerCkptDst, GdnRecurrentPool, GdnStateLayout,
    GdnStepParams,
};
use crate::common::gemm::{
    dispatch_w8a8_int8_weight, env_int8_decode_w8a8, humming_fp8_dense_kernel_available,
    sk_locks_for_m, FusedSplit2Table, FusedSplit3Table, Int8ActScratch,
};
use crate::common::profiler::PrefillStageProfiler;
use crate::common::sampling::{
    clear_slot_host_tracking, launch_gpu_vocab_argmax, launch_gpu_vocab_row_lse,
    launch_gpu_vocab_topk, sample_from_candidates, BoundedPenaltyTracker,
};
use crate::common::vision_mrope::{
    collect_vision_scatter_ops, inject_deepstack_bounded, mrope_cache_req_len,
    resolve_vision_embed_mode, scatter_vision_embeds_bounded, QwenVisionHolder, VisionEmbedCache,
    VisionEmbedMode, DEFAULT_IMAGE_PAD_TOKEN_ID, DEFAULT_VISION_START_TOKEN_ID,
};
use crate::common::weights::{
    build_fp8_e4m3_to_f16_lut, decode_rows_f16, decode_rows_host, load_full_f16_plus_one,
    quantize_and_upload_lm_head_weight, upload_f16, upload_f32, DenseLinearWeight,
    Int8QuantSummary,
};
use crate::common::graph_io::EagerPinnedStaging;
use crate::context::{
    env_int8_cublaslt_prefill, transposed_tc_int8_min_m, DcpDirectWorkspace, ModelExecutionContext,
    P2pScratchBuffers, TpSyncState, DCP_DIRECT_MAX_TOKENS, P2P_PER_TOK_MAX_TOKENS,
};
use crate::spec::{Qwen38SpecDrafterGpu, SpecRuntimeRefs};
use crate::ModelLoadTiming;
use sm75_aot_sys::{Sm75AotLibrary, Sm75QsaKvFormat, SM75_ERR_UNSUPPORTED};
use sm75_core::config::{DenseQuantMode, PrecisionMode, PrefillArDType};
use sm75_core::metrics::{PrefillFastPathFlags, PrefillStageKind, PrefillStageSnapshot};
use sm75_core::{
    DebugOverrides, DecodedImage, ForwardOutput, GrammarMaskHook, KvBlockDmaOp, KvCacheDType,
    KvDmaDirection, ModelForward, ModelGeometry, PackCacheStatus, Pool3OpKind, Result, SeqId,
    Sm75Config, Sm75Error, StepPlan, VisionBatch,
};
use sm75_cuda::p2p::{
    has_intra_pair_p2p, has_pcie_switch_full_mesh, has_pcie_switch_pairs,
    probe_best_prefill_ar_route_policy, select_prefill_fp16_ar_route_with_policy,
    HostPinnedAllReduceState, HostPinnedDcpState, P2pDmaMode, PrefillArRoutePolicy,
    PrefillCollectiveRoute, PREFILL_FP16_P2P_MIN_ELEMS,
};
use sm75_cuda::{
    CublasHandle, CudaRuntime, CudaStream, DeviceBuffer, NcclComm, StaticArena,
};
use sm75_kvcache::disk_v5::V5DiskPrefixStore;
use sm75_kvcache::disk_v5_coord::V5WriteCoordinator;
use sm75_kvcache::{
    CpuKvOffloadStore, KvBlockTransferOp, KvTransferDirection, Pool3CheckpointOp,
};
use sm75_loader::{
    compute_model_pack_key, host_malloc_trim, pack_async_commit_from_env, pack_cache_miss_status,
    prefetch_budget_gb_to_bytes, BoundedLayerRawPrefetch, CheckpointKind, ModeloptMixedRecipe,
    PackCacheMode, PrefetchedLayerRaw, RealCheckpointInspector, StreamingLoadBudget,
    INT8_GROUP_SIZE,
};
use sm75_vision::{build_mrope_cos_sin_cache, Qwen3VisionTransformer, MAX_VISION_IMAGES};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Opt-in toggle for Host-Pinned Copy-Engine DCP (`SM75_HOST_PINNED_DCP=1`, default `false`).
#[inline]
fn env_q38_host_pinned_dcp_enabled() -> bool {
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

/// Resolve Qwen3.8 Pillar C-3 `dense_int8_fused(accum_mode=1)` prefill eligibility from typed
/// SSOT config + startup [`DebugOverrides`] (zero `OnceLock` / zero hot-path env reads).
///
/// - `Fp16Quality` (or `dense_quant != Int8Group128`): strictly `false` (100% lossless FP16).
/// - `Int8Speed` (or `dense_quant == Int8Group128 && prefill_ar_dtype == Int8`): `true` by
///   default (overridable via `SM75_DENSE_INT8_FUSED_PREFILL=0|1` for L2 A/B verification).
pub(crate) fn resolve_q38_dense_int8_fused_prefill(
    precision_mode: PrecisionMode,
    dense_quant: DenseQuantMode,
    prefill_ar_dtype: PrefillArDType,
    debug_overrides: &DebugOverrides,
) -> bool {
    if dense_quant != DenseQuantMode::Int8Group128 {
        return false;
    }
    let override_opt = debug_overrides
        .entries
        .iter()
        .find(|e| e.env_var == "SM75_DENSE_INT8_FUSED_PREFILL")
        .and_then(|e| match e.value.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" | "enabled" => Some(true),
            "0" | "false" | "no" | "off" | "disabled" => Some(false),
            _ => None,
        });
    let default_on =
        precision_mode == PrecisionMode::Int8Speed || prefill_ar_dtype == PrefillArDType::Int8;
    override_opt.unwrap_or(default_on)
}

/// Construct Qwen3.8's [`PrefillFastPathFlags`] snapshot, recording live `prefill_ar_i8`
/// while explicitly enforcing Qwen4-only flags (`hc_int8_imma`, `qsa_indexer_i8`,
/// `moe_fp16_prescaled`) to `false`.
#[inline(always)]
pub(crate) fn build_q38_prefill_fast_paths(step_prefill_ar_i8: bool) -> PrefillFastPathFlags {
    PrefillFastPathFlags {
        hc_int8_imma: false,
        prefill_ar_i8: step_prefill_ar_i8,
        qsa_indexer_i8: false,
        moe_fp16_prescaled: false,
        ..PrefillFastPathFlags::default()
    }
}

/// Real 64-layer `Qwen3.8-27B` GPU runner (`48 GDN + 16 Full Causal Paged Attention + 64 Dense
/// SwiGLU MLPs`), supporting FP8 & NVFP4 checkpoints, `TP in {1,2,4,8}`, `DCP in {1,2,4}`,
/// C-202 lossless Prefill AR, fused GDN Conv1D+L2 & 2-CTA WY prefill, tiered Decode CUDA Graphs
/// beyond 4096 context, lazy-pinned `CheckpointBank<48>`, native L3 V5 `O_DIRECT` SSD prefix
/// cache, Ephemeral 0-GiB Vision + 2 GiB `VisionEmbedCache`, and `DSpark-7` / `MTP3/4` spec decode.
pub struct Qwen38FullGpuRunner {
    pub(crate) config: Sm75Config,
    pub(crate) geom: ModelGeometry,
    pub(crate) meta: Qwen38Config,
    pub(crate) checkpoint_kind: CheckpointKind,
    pub(crate) rank: usize,
    pub(crate) device_id: i32,
    pub(crate) tp: usize,
    pub(crate) dcp: usize,
    pub(crate) dcp_rank: usize,
    pub(crate) gdn_q_heads: usize,
    pub(crate) gdn_v_heads: usize,
    pub(crate) gdn_conv_ch: usize,
    pub(crate) attn_q_heads: usize,
    pub(crate) attn_kv_heads: usize,
    pub(crate) inter_local: usize,
    pub(crate) vocab_size: usize,
    pub(crate) vocab_offset: usize,
    pub(crate) vocab_end: usize,
    pub(crate) vocab_local: usize,
    pub(crate) num_sms: u32,
    pub(crate) decode_w8a8: bool,
    pub(crate) prefill_ar_dtype: PrefillArDType,
    pub(crate) prefill_ar_oneway_d2h: bool,
    pub(crate) prefill_ar_force_fp16: bool,
    pub(crate) use_dense_int8_fused_prefill: bool,
    pub(crate) runtime: Arc<CudaRuntime>,
    pub(crate) aot: Arc<Sm75AotLibrary>,
    pub(crate) stream: CudaStream,
    pub(crate) copy_stream: CudaStream,
    pub(crate) cublas: Arc<Mutex<CublasHandle>>,
    pub(crate) arena: StaticArena,
    pub(crate) nccl_comm: Option<Mutex<NcclComm>>,
    pub(crate) p2p_buffers: Option<P2pScratchBuffers>,
    pub(crate) c202_prefill_ar: Option<PrefillAr2MbBackend>,
    pub(crate) host_pinned_ar: Option<Arc<HostPinnedAllReduceState>>,
    pub(crate) dcp_ws: Option<DcpDirectWorkspace>,
    pub(crate) dcp_stage: Option<UnifiedDcpStage>,
    pub(crate) host_pinned_dcp: Option<Arc<HostPinnedDcpState>>,
    pub(crate) tp_sync: Arc<TpSyncState>,
    pub(crate) embed_tokens: DeviceBuffer,
    pub(crate) final_norm: DeviceBuffer,
    pub(crate) lm_head_tp: Qwen38LinearWeight,
    pub(crate) layers: Vec<Q38LayerWeights>,
    pub(crate) fp8_lut: DeviceBuffer,
    pub(crate) humming_locks: DeviceBuffer,
    pub(crate) unit_gate_buf: DeviceBuffer,
    pub(crate) int8_act_scratch: Int8ActScratch,
    pub(crate) gdn_qkvz_split_tbl: FusedSplit2Table,
    pub(crate) attn_qkv_split_tbl_gated: Option<FusedSplit3Table>,
    pub(crate) attn_qkv_split_tbl_plain: Option<FusedSplit3Table>,
    #[allow(dead_code)]
    pub(crate) quant_summary: Int8QuantSummary,
    pub(crate) spec_drafter: Qwen38SpecDrafterGpu,
    pub(crate) max_seq_slots: usize,
    pub(crate) max_spec_slots: usize,
    pub(crate) gdn_conv_state_len: usize,
    pub(crate) num_kv_blocks: u64,
    pub(crate) kv_dtype: KvCacheDType,
    pub(crate) gdn_pools: Vec<GdnRecurrentPool>,
    pub(crate) kv_pools: Vec<Q38KvPool>,
    pub(crate) pool3_bank: CheckpointBank<48>,
    pub(crate) vision_prefix: Option<String>,
    pub(crate) vision_residency_mode: VisionEmbedMode,
    pub(crate) vision_embed_cache: Arc<VisionEmbedCache>,
    pub(crate) vision_encoder: Mutex<Option<Qwen3VisionTransformer>>,
    pub(crate) mrope_cos_sin_cache: Option<DeviceBuffer>,
    pub(crate) mrope_cache_max_pos: usize,
    pub(crate) max_decode_graph_ctx: usize,
    pub(crate) decode_graph_idx_budget_bytes: usize,
    pub(crate) graph_io: Q38DecodeGraphIO,
    pub(crate) eager_pins: EagerPinnedStaging,
    pub(crate) eager_dspark_aux: Option<DeviceBuffer>,
    pub(crate) eager_mtp_hidden: Option<DeviceBuffer>,
    pub(crate) eager_aux_cap_tokens: usize,
    pub(crate) slot_owner: Vec<Option<SeqId>>,
    pub(crate) slot_uploaded_bt_len: Vec<usize>,
    pub(crate) ssd_restored_slots: Vec<bool>,
    pub(crate) seq_seen_tokens: Vec<BoundedPenaltyTracker>,
    pub(crate) grammar_mask_hook: Option<GrammarMaskHook>,
    pub(crate) ssd_store: Option<Arc<V5DiskPrefixStore>>,
    pub(crate) ssd_coord: Option<Arc<V5WriteCoordinator>>,
    pub(crate) ssd_ticket_seq: AtomicU64,
    pub(crate) ssd_export_bounce: Mutex<Option<Q38SsdExportBounceRing>>,
    pub(crate) pack_cache_status: PackCacheStatus,
    pub(crate) load_timing: ModelLoadTiming,
    pub(crate) stage_profiler: PrefillStageProfiler,
    pub(crate) weights_vram_bytes: u64,
    pub(crate) kv_vram_bytes: u64,
}

impl std::fmt::Debug for Qwen38FullGpuRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen38FullGpuRunner")
            .field("checkpoint_kind", &self.checkpoint_kind)
            .field("rank", &self.rank)
            .field("tp", &self.tp)
            .field("dcp", &self.dcp)
            .field("layers", &self.layers.len())
            .field("num_kv_blocks", &self.num_kv_blocks)
            .field("max_decode_graph_ctx", &self.max_decode_graph_ctx)
            .field("vision_mode", &self.vision_residency_mode)
            .field("spec_drafter", &self.spec_drafter)
            .finish()
    }
}

impl Qwen38FullGpuRunner {
    /// Frozen Contract `C-R2.2`: Load real `Qwen3.8-27B-FP8` or `Qwen3.8-27B-NVFP4` weights
    /// onto one TP rank, initialize C-202 Prefill AR & generalized DCP2/4 collectives, auto-size
    /// the unlocked KV cache pool, and attach optional `DSpark-7` / `MTP3/4` speculative drafters
    /// and Ephemeral/Resident multi-image ViT (up to 128 images, `out_hidden_size = 5120`).
    pub fn load_from_checkpoint(ctx: ModelExecutionContext) -> Result<Self> {
        let t0 = Instant::now();
        let config = ctx.config.clone();
        let geom = ModelGeometry::qwen38_27b();
        let rank = ctx.rank as usize;
        let device_id = ctx.device_id;
        let tp = config.topology.tp.max(1) as usize;

        let runtime = Arc::clone(&ctx.runtime);
        runtime.set_device(device_id)?;
        let aot = ctx
            .aot
            .clone()
            .ok_or_else(|| Sm75Error::Internal("Qwen38FullGpuRunner requires Sm75AotLibrary".into()))?;
        aot.sm75_aot_verify_device(device_id)?;
        // Drift D11: Initialize C-202/C-402 AOT collective symbols identically to Qwen4!
        let _c202_aot_symbols_ok = init_c202_aot_symbols(&aot);

        // Snapshot decoupled intra-PIX DCP readiness & topology metadata BEFORE moving fields out of `ctx`.
        let dcp_peers_ok = ctx.dcp_peers_ready();
        let ctx_device_ids = if ctx.device_ids.len() == tp {
            ctx.device_ids.clone()
        } else {
            vec![device_id]
        };
        let ctx_pix_group_size = ctx.pix_group_size;
        let stream = ctx.stream;
        let copy_stream = runtime.create_stream()?;
        let cublas = runtime.create_cublas()?;
        cublas.set_stream(&stream)?;
        let tp_sync = ctx.tp_sync.clone().unwrap_or_else(|| TpSyncState::new(tp));
        let num_sms = runtime
            .device_info(device_id)
            .map(|d| d.multi_processor_count.max(1) as u32)
            .unwrap_or(56);
        let has_humming_int8 =
            aot.has_humming_int8_gemm() && aot.humming_int8_registered_kernel_count() > 0;
        let decode_w8a8 = env_int8_decode_w8a8();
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
        let eff_precision_mode = config
            .effective_tuning
            .as_ref()
            .map_or(config.precision_mode, |eff| eff.precision_mode);
        let eff_dense_quant = config
            .effective_tuning
            .as_ref()
            .map_or(config.dense_quant, |eff| eff.dense_quant);
        let use_dense_int8_fused_prefill = resolve_q38_dense_int8_fused_prefill(
            eff_precision_mode,
            eff_dense_quant,
            prefill_ar_dtype,
            &startup_debug_overrides,
        );
        let dense_quant = config.dense_quant;
        let int8_sqnr_min_db = config.int8_sqnr_min_db;
        let mut quant_summary = Int8QuantSummary::default();

        let inspector = RealCheckpointInspector::open(&config.model_path)?;
        let det = inspector.detect_model_arch();
        let cfg_str = inspector.read_config_json()?;
        let meta = Qwen38Config::from_config_json(cfg_str.as_deref());
        let (_recipe, fp8_block_size) = inspector
            .load_recipe()
            .unwrap_or_else(|_| (ModeloptMixedRecipe::default_for_checkpoint(det.kind), (128, 128)));
        let lp = det.lm_prefix.clone();
        let vision_prefix = if det.has_vision_encoder {
            det.visual_prefix.clone()
        } else {
            None
        };

        let embed_name = format!("{lp}embed_tokens.weight");
        let embed_meta = inspector
            .tensor_meta(&embed_name)
            .ok_or_else(|| Sm75Error::Loader(format!("missing tensor '{embed_name}'")))?;
        let vocab_size = embed_meta.shape[0];
        let req_dcp = config.topology.dcp.max(1) as usize;
        let dcp = if req_dcp > 1 {
            if !matches!(req_dcp, 2 | 4) || tp < req_dcp || (tp % req_dcp) != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Qwen38FullGpuRunner requires DCP in {{1,2,4}} dividing TP={tp}, got DCP={req_dcp}"
                )));
            }
            if !dcp_peers_ok {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Qwen38FullGpuRunner requires initialized Direct UVA intra-PIX DCP peers for DCP={req_dcp} (rank={rank}, tp={tp}); refusing silent downgrade to dcp=1 out of sync with EngineIsland page_size*dcp"
                )));
            }
            req_dcp
        } else {
            1
        };
        let shard = compute_qwen38_tp_shard_layout(rank, tp, dcp, vocab_size)?;

        let checkpoint_kind = match det.kind {
            CheckpointKind::Qwen38Nvfp4 | CheckpointKind::Qwen38Fp8 => det.kind,
            CheckpointKind::MuseGlimmerNvfp4 => {
                return Err(Sm75Error::InvalidConfig(
                    "Qwen38FullGpuRunner cannot load MuseGlimmerNvfp4 checkpoint; use MuseGlimmerGpuRunner".to_string(),
                ));
            }
            _ => {
                if has_nvfp4_weight(&inspector, &format!("{lp}layers.0.mlp.gate_proj.weight")) {
                    CheckpointKind::Qwen38Nvfp4
                } else {
                    CheckpointKind::Qwen38Fp8
                }
            }
        };

        let has_humming_fp8 =
            humming_fp8_dense_kernel_available(&aot, shard.inter_local * 2, meta.hidden_size);
        let native_fp8_humming = checkpoint_kind == CheckpointKind::Qwen38Fp8
            && dense_quant == DenseQuantMode::Fp16
            && has_humming_fp8;

        let (free_before_weights, total_vram) = runtime.mem_get_info(device_id)?;
        tracing::info!(
            rank,
            device_id,
            tp,
            dcp,
            dcp_rank = shard.dcp_rank,
            checkpoint_kind = checkpoint_kind.as_str(),
            layers = meta.num_layers,
            hidden = meta.hidden_size,
            inter_local = shard.inter_local,
            q_local = shard.q_local,
            kv_local = shard.kv_local,
            gdn_q_local = shard.gdn_q_local,
            gdn_v_local = shard.gdn_v_local,
            vocab_local = shard.vocab_local,
            has_humming_int8,
            has_humming_fp8,
            native_fp8_humming,
            dense_quant = dense_quant.as_str(),
            lm_head_quant = config.lm_head_quant.as_str(),
            has_vision_encoder = vision_prefix.is_some(),
            free_mib = free_before_weights / (1024 * 1024),
            total_mib = total_vram / (1024 * 1024),
            model_path = %config.model_path,
            "loading 64-layer Qwen3.8-27B real weights"
        );

        // Drift D10: Unified `.sm75pack` v2 spec (PackLayoutFlags + fast AOT fingerprint + finite meta).
        let pack_spec = build_q38_pack_spec(
            &config,
            has_humming_int8,
            decode_w8a8,
            native_fp8_humming,
        );
        let pack_key_opt = compute_model_pack_key(&pack_spec).ok();
        let pack_allows_read = PackCacheMode::parse(Some(&config.pack_cache_mode)).allows_read();
        let hydrated_opt = if pack_allows_read {
            pack_key_opt.as_ref().and_then(|pk| {
                try_hydrate_qwen38_from_pack(
                    &pack_spec,
                    pk,
                    rank as u32,
                    &meta,
                    &runtime,
                    &stream,
                    has_humming_int8,
                )
            })
        } else {
            None
        };

        let t_weights_phase = Instant::now();
        let (
            embed_tokens,
            final_norm,
            lm_head_tp,
            layers,
            gdn_count,
            attn_count,
            any_gated_q,
            any_plain_q,
            mut pack_cache_status,
            mut hydrated_spec_meta,
            mut hydrated_spec_tensors,
            hydrated_from_pack,
        ) = if let Some(h) = hydrated_opt {
            quant_summary = h.quant_summary;
            inspector.advise_dontneed_loaded_shards();
            drop(inspector);
            (
                h.embed_tokens,
                h.final_norm,
                h.lm_head_tp,
                h.layers,
                h.gdn_count,
                h.attn_count,
                h.any_gated_q,
                h.any_plain_q,
                h.status,
                h.hydrated_spec_meta,
                h.hydrated_spec_tensors,
                true,
            )
        } else {
            // 1. Vocab-parallel `embed_tokens` (FP16) & `final_norm` (pre-offset +1.0 in FP32 -> FP16).
            let (embed_f16, _, _) = decode_rows_f16(
                &inspector,
                &embed_name,
                &[(shard.vocab_offset, shard.vocab_end)],
            )?;
            let embed_tokens = upload_f16(&runtime, &embed_f16)?;
            let (final_norm, _) =
                load_full_f16_plus_one(&inspector, &runtime, &format!("{lp}norm.weight"))?;

            // 2. Vocab-parallel `lm_head`: NVFP4 on `Qwen3.8-27B-NVFP4`, else W8A16/INT8 default.
            let lm_head_name = inspector
                .resolve_first_present(&["lm_head.weight", &format!("{lp}lm_head.weight")])
                .unwrap_or_else(|| embed_name.clone());
            let lm_head_tp = if has_nvfp4_weight(&inspector, &lm_head_name) {
                load_nvfp4_row_sharded_linear(
                    &inspector,
                    &runtime,
                    &aot,
                    &stream,
                    &lm_head_name,
                    shard.vocab_offset,
                    shard.vocab_end,
                )?
            } else {
                let (lm_host, lm_n, lm_k) = decode_rows_host(
                    &inspector,
                    &lm_head_name,
                    &[(shard.vocab_offset, shard.vocab_end)],
                )?;
                let w = quantize_and_upload_lm_head_weight(
                    &runtime,
                    &lm_head_name,
                    lm_host,
                    lm_n,
                    lm_k,
                    config.lm_head_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    rank as u32,
                    &mut quant_summary,
                )?;
                Qwen38LinearWeight::Dense(w)
            };

            // 3. Load all 64 transformer layers (48 GDN + 16 FullAttn + 64 Dense SwiGLU MLPs).
            let mut layers = Vec::with_capacity(meta.num_layers);
            let mut gdn_count = 0usize;
            let mut attn_count = 0usize;
            let mut any_gated_q = false;
            let mut any_plain_q = false;

            let prefetch_budget = StreamingLoadBudget::shared_for_process(
                prefetch_budget_gb_to_bytes(config.load_prefetch_budget_gb),
            );
            let raw_prefetch = if checkpoint_kind == CheckpointKind::Qwen38Nvfp4
                && prefetch_budget.limit_bytes() > 0
            {
                Some(BoundedLayerRawPrefetch::new(prefetch_budget, 2))
            } else {
                None
            };
            let submit_layer_pf = |layer_idx: usize| {
                raw_prefetch.as_ref().map(|pf| {
                    let names = q38_mlp_nvfp4_prefetch_names(&lp, layer_idx);
                    let reqs = inspector.resolve_prefetch_requests_present(&names);
                    pf.submit_layer(reqs)
                })
            };
            let mut next_pf = if meta.num_layers > 0 {
                submit_layer_pf(0)
            } else {
                None
            };

            for l in 0..meta.num_layers {
                let cur_pf: Option<PrefetchedLayerRaw> =
                    next_pf.take().and_then(|h| h.take()).and_then(|r| r.ok());
                if l + 1 < meta.num_layers {
                    next_pf = submit_layer_pf(l + 1);
                }

                let lprefix = format!("{lp}layers.{l}.");
                let (input_layernorm, _) = load_full_f16_plus_one(
                    &inspector,
                    &runtime,
                    &format!("{lprefix}input_layernorm.weight"),
                )?;
                let (post_attention_layernorm, _) = load_full_f16_plus_one(
                    &inspector,
                    &runtime,
                    &format!("{lprefix}post_attention_layernorm.weight"),
                )?;

                let mixer = if meta.is_full_attn(l) {
                    let attn_idx = attn_count;
                    attn_count += 1;
                    let w = load_q38_full_attn_layer(
                        &inspector,
                        &runtime,
                        &aot,
                        &stream,
                        &format!("{lprefix}self_attn."),
                        rank,
                        shard.kv_rank,
                        &meta,
                        shard.q_local,
                        shard.kv_local,
                        fp8_block_size,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
                        &mut quant_summary,
                    )?;
                    if w.is_gated_q {
                        any_gated_q = true;
                    } else {
                        any_plain_q = true;
                    }
                    Q38MixerWeights::FullAttn { attn_idx, w }
                } else {
                    let gdn_idx = gdn_count;
                    gdn_count += 1;
                    let w = load_q38_gdn_layer(
                        &inspector,
                        &runtime,
                        &aot,
                        &stream,
                        &format!("{lprefix}linear_attn."),
                        rank,
                        tp,
                        &meta,
                        shard.gdn_q_local,
                        shard.gdn_v_local,
                        fp8_block_size,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
                        &mut quant_summary,
                    )?;
                    Q38MixerWeights::Gdn { gdn_idx, w }
                };

                let mlp = load_q38_mlp_layer(
                    &inspector,
                    &runtime,
                    &aot,
                    &stream,
                    &format!("{lprefix}mlp."),
                    shard.inter_start,
                    shard.inter_start + shard.inter_local,
                    meta.intermediate_size,
                    fp8_block_size,
                    dense_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    rank as u32,
                    &mut quant_summary,
                    cur_pf.as_ref(),
                )?;
                drop(cur_pf);

                layers.push(Q38LayerWeights {
                    input_layernorm,
                    mixer,
                    post_attention_layernorm,
                    mlp,
                });
            }
            drop(next_pf);
            drop(raw_prefetch);

            stream.synchronize()?;
            inspector.advise_dontneed_loaded_shards();
            drop(inspector);

            let fp_short = pack_key_opt
                .as_ref()
                .map(|pk| pk.short_hex().to_string())
                .unwrap_or_else(|| "none".to_string());
            let miss_status = pack_cache_miss_status(&fp_short, 0.0, 0);
            (
                embed_tokens,
                final_norm,
                lm_head_tp,
                layers,
                gdn_count,
                attn_count,
                any_gated_q,
                any_plain_q,
                miss_status,
                None,
                HashMap::new(),
                false,
            )
        };
        let weights_phase_ms = t_weights_phase.elapsed().as_secs_f64() * 1000.0;

        let fp8_lut = upload_f16(&runtime, &build_fp8_e4m3_to_f16_lut())?;
        let mut humming_locks = runtime.alloc_device(65_536 * std::mem::size_of::<i32>())?;
        humming_locks.zero_async(&stream)?;
        // Constant +16.0 FP16 (`0x4C00`, `sigmoid(+16) == 1.0`) for optional ungated NVFP4 WMMA.
        let unit_gate_elems = Q38_TILED_Q_CHUNK * (shard.q_local * dcp) * meta.head_dim;
        let unit_gate_buf = upload_f16(&runtime, &vec![0x4C00u16; unit_gate_elems.max(256)])?;
        stream.synchronize()?;

        // 4. Size `max_seq_slots` safely for speculative widened GDN SSM rings, then load drafter.
        let (free_before_spec, _) = runtime.mem_get_info(device_id)?;
        let req_seq_slots = (config.max_num_seqs as usize).clamp(1, 64);
        let est_spec_slots = 1 + (config.spec_mode.num_draft_tokens() as usize);
        let max_seq_slots = if est_spec_slots > 1 {
            let per_seq_rec_bytes = gdn_count
                * (est_spec_slots * shard.gdn_v_local * 128 * 128 * 4
                    + (3 + est_spec_slots - 1) * shard.gdn_conv_ch * 2);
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
        let t_spec_load = Instant::now();
        let hydrated_spec = if let Some((ref kind, ref meta_bytes)) = hydrated_spec_meta {
            Qwen38SpecDrafterGpu::try_hydrate_from_pack(
                kind,
                meta_bytes,
                &mut hydrated_spec_tensors,
                &config,
                rank as u32,
                tp as u32,
                device_id,
                &runtime,
                has_humming_int8,
                num_sms,
                max_seq_slots,
            )?
        } else {
            None
        };
        hydrated_spec_meta.take();
        hydrated_spec_tensors.clear();
        let mut spec_drafter = if let Some(d) = hydrated_spec {
            d
        } else {
            Qwen38SpecDrafterGpu::load_for_config(
                &config,
                rank as u32,
                tp as u32,
                device_id,
                &runtime,
                has_humming_int8,
                num_sms,
                max_seq_slots,
            )?
        };
        let shared_lm = lm_head_tp.to_shared_lm_head(humming_locks.as_ptr() as usize, num_sms);
        spec_drafter.set_shared_lm_head(shared_lm);
        let max_spec_slots = 1 + spec_drafter.num_spec_tokens();
        let gdn_layout = GdnStateLayout::new(
            shard.gdn_q_local,
            shard.gdn_v_local,
            meta.gdn_head_dim,
            4,
            max_spec_slots,
        );
        let gdn_conv_state_len = gdn_layout.conv_state_len;
        let spec_load_ms = t_spec_load.elapsed().as_secs_f64() * 1000.0;

        // Contract C-502 + Drift D10: Async `.sm75pack` v2 cold commit + immediate `host_malloc_trim`.
        let mut pack_commit_enqueue_ms = 0.0f64;
        if !hydrated_from_pack {
            let t_pack_c = Instant::now();
            let async_commit = config.pack_async_commit && pack_async_commit_from_env();
            let pack_bytes = if let Some(ref pk) = pack_key_opt {
                try_write_qwen38_pack(
                    &pack_spec,
                    pk,
                    rank as u32,
                    &config.pack_cache_mode,
                    async_commit,
                    &embed_tokens,
                    &final_norm,
                    &lm_head_tp,
                    &layers,
                    &spec_drafter,
                    gdn_count,
                    attn_count,
                    any_gated_q,
                    any_plain_q,
                    &quant_summary,
                )
            } else {
                0
            };
            pack_commit_enqueue_ms = t_pack_c.elapsed().as_secs_f64() * 1000.0;
            pack_cache_status.load_ms = t0.elapsed().as_secs_f64() * 1000.0;
            pack_cache_status.pack_bytes = pack_bytes;
        }
        let _ = host_malloc_trim();

        // 5. StaticArena + INT8 activation scratch + C-202 Prefill AR & Generalized DCP2/4
        //    collectives BEFORE unlocked KV sizing (Drifts D5 & D11).
        drop(ctx.arena);
        let max_bt = (config.max_num_batched_tokens as usize).max(128);
        let max_k = meta.hidden_size.max(shard.inter_local);
        let need_w8a8 = lm_head_tp.as_int8_flat().is_some()
            || layers.iter().any(|l| {
                let mixer_int8 = match &l.mixer {
                    Q38MixerWeights::Gdn { w, .. } => {
                        w.in_proj_qkvz.as_int8_flat().is_some()
                            || w.out_proj.as_int8_flat().is_some()
                    }
                    Q38MixerWeights::FullAttn { w, .. } => {
                        w.qkv_proj.as_int8_flat().is_some() || w.o_proj.as_int8_flat().is_some()
                    }
                };
                mixer_int8
                    || l.mlp.gate_up_proj.as_int8_flat().is_some()
                    || l.mlp.down_proj.as_int8_flat().is_some()
            });
        let int8_act_scratch =
            allocate_q38_int8_act_scratch(&runtime, need_w8a8, max_bt, max_k)?;
        let mib = 1024 * 1024usize;
        let tight_arena_floor = (max_bt * (3 * shard.inter_local + meta.hidden_size * 6) * 2
            + 32 * mib)
            .clamp(128 * mib, 768 * mib);
        let needed_arena_auto = (max_bt * (3 * shard.inter_local + meta.hidden_size * 6) * 2
            + 128 * mib)
            .clamp(256 * mib, 768 * mib);
        let (free_before_arena, _) = runtime.mem_get_info(device_id)?;
        let safe_arena_max = free_before_arena
            .saturating_sub(512 * mib)
            .clamp(128 * mib, 1536 * mib);
        let explicit_ws_mb = match config.tuning.prefill_ws_mb {
            sm75_core::AutoUsize::Explicit(mb) if mb > 0 => Some(mb),
            _ => config
                .prefill_ws_mb
                .trim()
                .parse::<usize>()
                .ok()
                .filter(|&mb| mb > 0)
                .or_else(|| {
                    std::env::var("SM75_PREFILL_WS_MB")
                        .ok()
                        .and_then(|raw| raw.trim().parse::<usize>().ok())
                        .filter(|&mb| mb > 0)
                }),
        };
        let needed_arena = if let Some(mb) = explicit_ws_mb {
            mb.saturating_mul(mib).clamp(128 * mib, safe_arena_max)
        } else if let Some(eff) = config.effective_tuning.as_ref() {
            eff.prefill_ws_mb
                .saturating_mul(mib)
                .max(tight_arena_floor)
                .clamp(128 * mib, safe_arena_max.min(768 * mib))
        } else {
            needed_arena_auto.min(safe_arena_max).max(128 * mib)
        };
        let mut arena = StaticArena::new(&runtime, needed_arena)?;
        {
            let h_i = meta.hidden_size as i32;
            let q_i = (shard.q_local * meta.head_dim) as i32;
            let kv_i = (shard.kv_local * meta.head_dim) as i32;
            let gdn_conv_i = shard.gdn_conv_ch as i32;
            let gdn_v_i = (shard.gdn_v_local * meta.gdn_head_dim) as i32;
            let inter_i = shard.inter_local as i32;
            let fp16_nk = [
                (q_i * 2 + kv_i * 2, h_i),
                (q_i + kv_i * 2, h_i),
                (h_i, q_i),
                (gdn_conv_i + gdn_v_i, h_i),
                (h_i, gdn_v_i),
                (inter_i * 2, h_i),
                (h_i, inter_i),
            ];
            let i8_nk: &[(i32, i32)] =
                if config.dense_quant == sm75_core::DenseQuantMode::Int8Group128 {
                    &fp16_nk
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
                    "eagerly pre-warmed Qwen3.8 SM75 cuBLASLt FP16/INT8 cubins at startup"
                );
            }
        }

        // 5b. Drift D5 & D11: C-202/C-402 lossless FP16 Prefill AllReduce (`TP in {2,4,8}`) +
        //     generalized `UnifiedDcpStage` (`DCP in {2,4}`) + Direct UVA `DcpDirectWorkspace`.
        let tp_device_ids: Vec<i32> = if tp > 1 {
            let (dev_u64s, _) = tp_sync.register_and_exchange_p2p(rank, device_id as u64, 0);
            dev_u64s.into_iter().map(|d| d as i32).collect()
        } else {
            vec![device_id]
        };
        let switch_full_mesh = tp > 1 && has_pcie_switch_full_mesh(&runtime, &tp_device_ids);
        let p2p_dma_mode = crate::context::resolve_p2p_dma_mode_for_config(&config);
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
        let intra_pix_p2p =
            all_pairs_p2p || dcp_peers_ok || has_intra_pair_p2p(&runtime, &tp_device_ids, None);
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
            ctx_pix_group_size,
            aot.has_p2p_tp4_direct_rs_push4(),
            aot.has_p2p_hier_pix_node_ar(),
            has_host_pinned_pipe,
            has_dma_staging,
        );
        // v0.2.2-beta10 (P1-4): Parity with Qwen4 — enable `PrefillAr2MbBackend::init_unified_for_group`
        // unconditionally across Switch AND non-Switch (X299 PCIe 3.0x8) TP2/TP4/TP8 hosts so
        // Qwen3.8 automatically gets L3-resident `HostPinnedAsyncArEngine` instead of bypassing to
        // synchronous `HostPinnedAllReduceState`.
        let has_switch_pairs =
            switch_full_mesh || has_pcie_switch_pairs(&runtime, &tp_device_ids);
        let want_c202_prefill_ar =
            should_enable_unified_prefill_ar(tp, p2p_dma_mode, requested_ar_policy);
        let c202_prefill_ar = if tp_sync.barrier_all_ok(rank as u32, want_c202_prefill_ar) {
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
            let c202_cap_elems = (c202_cap_toks * meta.hidden_size + 255) & !255usize;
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
                        cap_toks = backend.cap_elems() / meta.hidden_size.max(1),
                        world_size = backend.world_size(),
                        device_ids = ?tp_device_ids,
                        "Qwen3.8 initialized unified lossless FP16+FP32 PrefillAr2MbBackend (HostPinnedAsyncArEngine / Switch CE-DMA)"
                    );
                }
                Some(backend)
            } else {
                if let Err(err) = init_res {
                    tracing::warn!(
                        rank,
                        policy = resolved_ar_policy.as_str(),
                        error = %err,
                        "Qwen3.8 PrefillAr2MbBackend::init_unified_for_group failed; falling back to legacy HostPinnedAllReduceState/NCCL"
                    );
                }
                None
            }
        } else {
            None
        };

        let want_host_pinned_ar = tp > 1
            && c202_prefill_ar.is_none()
            && matches!(prefill_ar_route, PrefillCollectiveRoute::HostPinnedPipe);
        let host_pinned_ar = if tp_sync.barrier_all_ok(rank as u32, want_host_pinned_ar) {
            let cap_toks = (max_bt + tp).clamp(4096, 12_288 + tp);
            let cap_elems = (cap_toks * meta.hidden_size + 255) & !255usize;
            let init_res =
                HostPinnedAllReduceState::get_or_init_for_group(&runtime, &tp_device_ids, cap_elems);
            let _ = runtime.set_device(device_id);
            if tp_sync.barrier_all_ok(rank as u32, init_res.is_ok()) {
                Some(init_res?)
            } else {
                None
            }
        } else {
            None
        };

        let dcp_ws = if dcp > 1 {
            let mut ws = DcpDirectWorkspace::allocate(
                &runtime,
                dcp,
                shard.dcp_rank,
                DCP_DIRECT_MAX_TOKENS,
                shard.q_local,
                meta.head_dim,
            )?;
            ws.exchange_peers(rank as u32, &tp_sync)?;
            Some(ws)
        } else {
            None
        };
        let dcp_stage = if dcp > 1 {
            let dcp_group_start = (rank / dcp) * dcp;
            let dcp_device_ids: Vec<i32> =
                tp_device_ids[dcp_group_start..dcp_group_start + dcp].to_vec();
            let st = UnifiedDcpStage::init_for_group(
                &runtime,
                &aot,
                shard.dcp_rank,
                &dcp_device_ids,
                dcp * shard.q_local,
                meta.head_dim,
                intra_pix_p2p,
                all_pairs_p2p,
                switch_full_mesh,
                false,
                &tp_sync,
                rank,
            )?;
            runtime.set_device(device_id)?;
            st
        } else {
            None
        };
        let want_host_pinned_dcp = env_q38_host_pinned_dcp_enabled()
            && dcp > 1
            && matches!(dcp, 2 | 4)
            && dcp_stage.as_ref().is_none_or(|s| !s.can_allgather_q_fp16())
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
                shard.q_local,
                meta.head_dim,
            );
            let _ = runtime.set_device(device_id);
            if tp_sync.barrier_all_ok(rank as u32, init_res.is_ok()) {
                Some(init_res?)
            } else {
                None
            }
        } else {
            None
        };

        let gdn_v_span = shard.gdn_v_local * meta.gdn_head_dim;
        let gdn_qkvz_split_tbl =
            FusedSplit2Table::allocate(&runtime, max_bt, shard.gdn_conv_ch, gdn_v_span)?;
        let kv_span = shard.kv_local * meta.head_dim;
        let attn_qkv_split_tbl_gated = if any_gated_q {
            Some(FusedSplit3Table::allocate(
                &runtime,
                max_bt,
                2 * shard.q_local * meta.head_dim,
                kv_span,
                kv_span,
            )?)
        } else {
            None
        };
        let attn_qkv_split_tbl_plain = if any_plain_q {
            Some(FusedSplit3Table::allocate(
                &runtime,
                max_bt,
                shard.q_local * meta.head_dim,
                kv_span,
                kv_span,
            )?)
        } else {
            None
        };

        // 6. Allocate 48-layer GDN recurrent pools via `common::gdn::GdnRecurrentPool`.
        if rank == 0 {
            let src = if hydrated_from_pack { "pack_v2" } else { "safetensors" };
            sm75_core::metrics::emit_startup_stage("stage_start", "kv_alloc", Some(src), None, None);
        }
        let t_kv_alloc = Instant::now();
        let mut gdn_pools = Vec::with_capacity(gdn_count);
        let mut gdn_pool_bytes = 0u64;
        for _ in 0..gdn_count {
            let pool = GdnRecurrentPool::allocate(&runtime, &stream, max_seq_slots, gdn_layout)?;
            gdn_pool_bytes += pool.vram_bytes() as u64;
            gdn_pools.push(pool);
        }
        stream.synchronize()?;

        // Pre-allocate persistent eager speculative aux buffers BEFORE KV sizing.
        let eager_dspark_aux = if spec_drafter.needs_dspark_aux() {
            Some(runtime.alloc_device(max_bt * 5 * meta.hidden_size * 2)?)
        } else {
            None
        };
        let eager_mtp_hidden = if spec_drafter.needs_mtp_hidden() {
            Some(runtime.alloc_device(max_bt * meta.hidden_size * 2)?)
        } else {
            None
        };
        let eager_aux_cap_tokens = max_bt;

        // 7. Drift D3: Construct `CheckpointBank<48>` (lazy-pinned `HostStateSlab` L2) and
        //    pre-deduct its exact GPU L1 VRAM reservation BEFORE unlocked KV allocation.
        let legacy_disable_prefix = std::env::var("SM75_DISABLE_PREFIX_CACHE")
            .ok()
            .as_deref()
            == Some("1");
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
            resolve_pool3_max_slots(DEFAULT_QWEN38_POOL3_MAX_SLOTS)
        };
        let max_pool3_host_spill_slots = if !prefix_caching_enabled {
            0usize
        } else if let Some(eff) = config.effective_tuning.as_ref() {
            eff.pool3_host_spill_slots
        } else if let Some(s) = config.tuning.pool3_host_spill_slots {
            s
        } else {
            resolve_q38_pool3_max_host_spill_slots()
        };
        let pool3_bank = CheckpointBank::<48>::new_gdn(
            gdn_pools.len(),
            shard.gdn_v_local,
            shard.gdn_conv_ch,
            0,
            max_pool3_slots,
            max_pool3_host_spill_slots,
        );
        let pool3_reserved_bytes = pool3_bank.bytes_for_slots(max_pool3_slots);

        let (free_for_kv, _) = runtime.mem_get_info(device_id)?;
        let kv_dtype = config.kv_dtype;
        let kv_row_bytes: usize = match kv_dtype {
            KvCacheDType::Fp16 => meta.head_dim * 2,
            KvCacheDType::Fp8 => meta.head_dim,
            KvCacheDType::Nvfp4 => 144,
        };
        let bytes_per_block_all_layers =
            attn_count.max(1) * 2 * QWEN38_PAGE_SIZE * shard.kv_local * kv_row_bytes;
        let reserve_vram = ((total_vram as f64) * (1.0 - config.gpu_memory_utilization as f64))
            .max(192.0 * 1024.0 * 1024.0) as usize;

        // Drift D9: Resolve unified `VisionEmbedMode` (`Ephemeral` default = 0 GiB idle VRAM)
        // and reserve 960 MiB on rank 0 ONLY when `Resident` mode is explicitly requested!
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
        let mut vision_residency_mode = resolve_vision_embed_mode(&config);
        if legacy_eager_vision && config.vision_enabled {
            vision_residency_mode = VisionEmbedMode::Resident;
        }
        let vision_is_resident = vision_residency_mode == VisionEmbedMode::Resident;
        let vision_reserved_bytes = if config.vision_enabled
            && vision_is_resident
            && rank == 0
            && vision_prefix.is_some()
        {
            960 * 1024 * 1024usize
        } else {
            0usize
        };
        let kv_budget = free_for_kv
            .saturating_sub(reserve_vram)
            .saturating_sub(pool3_reserved_bytes)
            .saturating_sub(vision_reserved_bytes);
        let num_kv_blocks = (kv_budget / bytes_per_block_all_layers.max(1)).max(16);

        let mut kv_pools = Vec::with_capacity(attn_count);
        let mut kv_vram_bytes = gdn_pool_bytes;
        let one_kv_block_bytes = QWEN38_PAGE_SIZE * shard.kv_local * kv_row_bytes;
        let one_layer_kv_bytes = num_kv_blocks * one_kv_block_bytes;
        for _ in 0..attn_count {
            let k_cache = runtime.alloc_device(one_layer_kv_bytes)?;
            let v_cache = runtime.alloc_device(one_layer_kv_bytes)?;
            // Zero KV block 0 so startup decode CUDA Graph pre-capture reads finite zeros.
            unsafe {
                runtime.memset_zero_async(k_cache.raw_mut_ptr(), one_kv_block_bytes, &stream)?;
                runtime.memset_zero_async(v_cache.raw_mut_ptr(), one_kv_block_bytes, &stream)?;
            }
            kv_vram_bytes += (k_cache.len() + v_cache.len()) as u64;
            kv_pools.push(Q38KvPool { k_cache, v_cache });
        }
        stream.synchronize()?;
        let kv_alloc_ms = t_kv_alloc.elapsed().as_secs_f64() * 1000.0;
        let load_source = if hydrated_from_pack {
            "pack_v2".to_string()
        } else {
            "safetensors".to_string()
        };
        let (pack_or_io_ms, h2d_quant_ms) = if hydrated_from_pack {
            (pack_cache_status.load_ms, spec_load_ms)
        } else {
            (pack_commit_enqueue_ms, weights_phase_ms + spec_load_ms)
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

        // 8. Drifts D7 & D8: Coalesced `VerMetaSlab` Decode Graph IO + extended context ceiling
        //    up to `262,144` / `1,048,576` tokens (lifting legacy `4096` DCP1 ceiling!).
        let max_decode_graph_ctx = resolve_q38_max_decode_graph_ctx(&config, num_kv_blocks, dcp);
        let decode_graph_idx_budget_bytes =
            (arena.capacity_bytes() / 2).min(Q38_MAX_DECODE_GRAPH_IDX_BYTES);
        let max_graph_blocks_per_seq = max_decode_graph_ctx
            .div_ceil(QWEN38_PAGE_SIZE)
            .max(QWEN38_MAX_POS.div_ceil(QWEN38_PAGE_SIZE * dcp))
            .min(num_kv_blocks)
            .max(1);
        let graph_io = Q38DecodeGraphIO::allocate(
            &runtime,
            &stream,
            meta.hidden_size,
            max_seq_slots,
            max_graph_blocks_per_seq,
            spec_drafter.needs_dspark_aux(),
            spec_drafter.needs_mtp_hidden(),
        )?;
        let eager_pins = EagerPinnedStaging::new(&runtime, max_bt, max_seq_slots)?;

        let weights_vram_bytes = (free_before_weights.saturating_sub(free_for_kv) as u64)
            .max(spec_drafter.weights_vram_bytes());

        // 9. Drift D9: 2 GiB shared `VisionEmbedCache` (+ optional `<ssd_cache_dir>/v5/mm` disk
        //    backing) & lazy/resident `Qwen3VisionTransformer` (`Ephemeral` = 0 GiB idle VRAM!).
        let vision_embed_cache = Arc::new(VisionEmbedCache::from_config_with_ssd_dir(
            &config,
            config.ssd_cache.ssd_cache_dir.as_deref().map(Path::new),
            None,
        ));
        let vision_encoder = if vision_is_resident
            && config.vision_enabled
            && rank == 0
            && vision_prefix.is_some()
            && config.max_images_per_prompt > 0
        {
            let v_insp = RealCheckpointInspector::open(&config.model_path)?;
            load_q38_vision_transformer(
                &v_insp,
                &runtime,
                &aot,
                device_id,
                vision_prefix.as_deref(),
                config.max_images_per_prompt.clamp(1, MAX_VISION_IMAGES),
                vision_residency_mode,
            )?
            .map(|vit| vit.with_embed_cache(Arc::clone(&vision_embed_cache)))
        } else {
            None
        };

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
        let has_nccl = ctx.nccl_comm.is_some();

        let (free_final, _) = runtime.mem_get_info(device_id)?;
        if rank == 0 {
            crate::context::update_live_runtime_facts(|facts| {
                facts.arch = Some(crate::context::model_arch_label(config.arch).to_string());
                facts.tp = Some(tp as u32);
                facts.prefill_ar_route = Some(active_prefill_ar_route_str.to_string());
                facts.switch_full_mesh = Some(switch_full_mesh);
                facts.arena_mib = Some(needed_arena / (1024 * 1024));
                facts.kv_blocks = Some(num_kv_blocks as u64);
                facts.per_gpu_vram_bytes = Some(total_vram as u64);
                facts.num_sms = Some(num_sms);
                facts.pix_group_size = Some(ctx_pix_group_size);
                facts.device_ids = ctx_device_ids.clone();
                facts.all_pairs_p2p = Some(all_pairs_p2p);
                facts.intra_pair_p2p = Some(intra_pix_p2p);
                facts.has_nccl = Some(has_nccl);
                facts.max_auto_decode_graph_ctx = Some(max_decode_graph_ctx * dcp);
            });
        }
        let native_fp8_tensors: usize = layers
            .iter()
            .map(|l| {
                let m_fp8 = match &l.mixer {
                    Q38MixerWeights::Gdn { w, .. } => {
                        usize::from(w.in_proj_qkvz.is_fp8()) + usize::from(w.out_proj.is_fp8())
                    }
                    Q38MixerWeights::FullAttn { w, .. } => {
                        usize::from(w.qkv_proj.is_fp8()) + usize::from(w.o_proj.is_fp8())
                    }
                };
                m_fp8
                    + usize::from(l.mlp.gate_up_proj.is_fp8())
                    + usize::from(l.mlp.down_proj.is_fp8())
            })
            .sum();
        tracing::info!(
            rank,
            device_id,
            elapsed_s = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
            checkpoint_kind = checkpoint_kind.as_str(),
            native_fp8_tensors,
            prefill_ar_route = active_prefill_ar_route_str,
            prefill_ar_dtype = prefill_ar_dtype.as_str(),
            prefill_ar_oneway_d2h,
            dense_int8_fused_prefill = use_dense_int8_fused_prefill,
            dcp_peer_ce = dcp_stage.as_ref().is_some_and(UnifiedDcpStage::can_allgather_q_fp16),
            arena_mib = needed_arena / (1024 * 1024),
            pool3_slots = max_pool3_slots,
            pool3_host_spill_slots = max_pool3_host_spill_slots,
            vision_mode = vision_residency_mode.as_str(),
            vision_reserved_mib = vision_reserved_bytes / (1024 * 1024),
            weights_mib = weights_vram_bytes / (1024 * 1024),
            kv_mib = kv_vram_bytes / (1024 * 1024),
            kv_blocks = num_kv_blocks,
            kv_tokens = num_kv_blocks * QWEN38_PAGE_SIZE * dcp,
            max_decode_graph_ctx = max_decode_graph_ctx * dcp,
            dcp,
            spec_active = spec_drafter.is_active(),
            spec_k = spec_drafter.num_spec_tokens(),
            free_vram_mib = free_final / (1024 * 1024),
            "Qwen38FullGpuRunner ready on GPU"
        );

        let stage_profiler = PrefillStageProfiler::with_cuda_events(rank == 0, Arc::clone(&runtime));

        Ok(Self {
            config,
            geom,
            meta,
            checkpoint_kind,
            rank,
            device_id,
            tp,
            dcp,
            dcp_rank: shard.dcp_rank,
            gdn_q_heads: shard.gdn_q_local,
            gdn_v_heads: shard.gdn_v_local,
            gdn_conv_ch: shard.gdn_conv_ch,
            attn_q_heads: shard.q_local,
            attn_kv_heads: shard.kv_local,
            inter_local: shard.inter_local,
            vocab_size,
            vocab_offset: shard.vocab_offset,
            vocab_end: shard.vocab_end,
            vocab_local: shard.vocab_local,
            num_sms,
            decode_w8a8,
            prefill_ar_dtype,
            prefill_ar_oneway_d2h,
            prefill_ar_force_fp16,
            use_dense_int8_fused_prefill,
            runtime,
            aot,
            stream,
            copy_stream,
            cublas: Arc::new(Mutex::new(cublas)),
            arena,
            nccl_comm: ctx.nccl_comm,
            p2p_buffers: ctx.p2p_buffers,
            c202_prefill_ar,
            host_pinned_ar,
            dcp_ws,
            dcp_stage,
            host_pinned_dcp,
            tp_sync,
            embed_tokens,
            final_norm,
            lm_head_tp,
            layers,
            fp8_lut,
            humming_locks,
            unit_gate_buf,
            int8_act_scratch,
            gdn_qkvz_split_tbl,
            attn_qkv_split_tbl_gated,
            attn_qkv_split_tbl_plain,
            quant_summary,
            spec_drafter,
            max_seq_slots,
            max_spec_slots,
            gdn_conv_state_len,
            num_kv_blocks: num_kv_blocks as u64,
            kv_dtype,
            gdn_pools,
            kv_pools,
            pool3_bank,
            vision_prefix,
            vision_residency_mode,
            vision_embed_cache,
            vision_encoder: Mutex::new(vision_encoder),
            mrope_cos_sin_cache: None,
            mrope_cache_max_pos: 0,
            max_decode_graph_ctx,
            decode_graph_idx_budget_bytes,
            graph_io,
            eager_pins,
            eager_dspark_aux,
            eager_mtp_hidden,
            eager_aux_cap_tokens,
            slot_owner: vec![None; max_seq_slots],
            slot_uploaded_bt_len: vec![0; max_seq_slots],
            ssd_restored_slots: vec![false; max_seq_slots],
            seq_seen_tokens: (0..max_seq_slots)
                .map(|_| BoundedPenaltyTracker::new(Q38_MAX_GPU_PENALTY_LEN))
                .collect(),
            grammar_mask_hook: None,
            ssd_store: None,
            ssd_coord: None,
            ssd_ticket_seq: AtomicU64::new(1),
            ssd_export_bounce: Mutex::new(None),
            pack_cache_status,
            load_timing,
            stage_profiler,
            weights_vram_bytes,
            kv_vram_bytes,
        })
    }

    pub fn pack_cache_status(&self) -> &PackCacheStatus {
        &self.pack_cache_status
    }

    pub fn load_timing(&self) -> &ModelLoadTiming {
        &self.load_timing
    }

    pub fn checkpoint_kind(&self) -> CheckpointKind {
        self.checkpoint_kind
    }

    /// Frozen Contract `C-R2.2`.
    pub fn allocated_kv_blocks(&self) -> u64 {
        self.num_kv_blocks
    }

    /// Frozen Contract `C-R2.2`.
    pub fn weights_vram_bytes(&self) -> u64 {
        self.weights_vram_bytes
    }

    /// Frozen Contract `C-R2.2`.
    pub fn kv_vram_bytes(&self) -> u64 {
        self.kv_vram_bytes
    }

    /// Save live GDN SSM + Conv recurrent state from `live_slot` into Pool3 GPU `ckpt_slot`.
    pub fn save_pool3_checkpoint_with_hash(
        &mut self,
        live_slot: usize,
        ckpt_slot: usize,
        token_offset: i32,
        block_hash: Option<u64>,
    ) -> Result<()> {
        self.runtime.set_device(self.device_id)?;
        let slot = live_slot % self.max_seq_slots;
        self.pool3_bank
            .ensure_slot(&self.runtime, &self.stream, ckpt_slot)?;
        let ssm_b = self.pool3_bank.primary_slot_bytes();
        let live_ssm_stride = self.max_spec_slots * ssm_b;
        let conv_b = self.pool3_bank.secondary_slot_bytes();
        let live_conv_stride = self.gdn_conv_state_len * self.gdn_conv_ch * 2;
        unsafe {
            for (gdn_idx, pool) in self.gdn_pools.iter().enumerate() {
                let s_src = (pool.ssm_state.as_ptr() as *const u8).add(slot * live_ssm_stride)
                    as *const c_void;
                let s_dst = (self.pool3_bank.primary[gdn_idx].raw_mut_ptr() as *mut u8)
                    .add(ckpt_slot * ssm_b) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(s_dst, s_src, ssm_b, &self.stream)?;
                let c_src = (pool.conv_state.as_ptr() as *const u8).add(slot * live_conv_stride)
                    as *const c_void;
                let c_dst = (self.pool3_bank.secondary[gdn_idx].raw_mut_ptr() as *mut u8)
                    .add(ckpt_slot * conv_b) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(c_dst, c_src, conv_b, &self.stream)?;
            }
        }
        self.pool3_bank
            .mark_committed_with_hash(ckpt_slot, token_offset, block_hash);
        Ok(())
    }

    /// Save live GDN SSM + Conv recurrent state from `live_slot` into Pool3 GPU `ckpt_slot`.
    pub fn save_pool3_checkpoint(
        &mut self,
        live_slot: usize,
        ckpt_slot: usize,
        token_offset: i32,
    ) -> Result<()> {
        self.save_pool3_checkpoint_with_hash(live_slot, ckpt_slot, token_offset, None)
    }

    /// Restore a Pool3 GDN checkpoint (lazy-pinned `HostStateSlab` -> GPU `ckpt_slot` via async
    /// Restore a Pool3 GDN checkpoint with optional fail-closed `expected_offset` verification
    /// (PR #53 + PR #57): checks `(block_hash, expected_offset)` before GPU->live copy and before
    /// issuing host->GPU H2D DMA (`restore_host_to_gpu_slot_checked`).
    pub fn restore_pool3_checkpoint_with_hash_and_offset(
        &mut self,
        block_hash: Option<u64>,
        ckpt_slot: usize,
        gdn_state_slot: i32,
        from_host_payload: bool,
        expected_offset: Option<i32>,
    ) -> Result<bool> {
        self.runtime.set_device(self.device_id)?;
        let req_hash = block_hash.filter(|&h| h != 0);
        let exp_off = expected_offset.filter(|&o| o >= 0).unwrap_or(-1);
        let gpu_matches = match req_hash {
            Some(h) => self
                .pool3_bank
                .gpu_slot_matches_hash_and_offset(ckpt_slot, h, exp_off),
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
            if !self
                .pool3_bank
                .gpu_slot_matches_hash_and_offset(ckpt_slot, h, exp_off)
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
        let ssm_b = self.pool3_bank.primary_slot_bytes();
        let live_ssm_stride = self.max_spec_slots * ssm_b;
        let conv_b = self.pool3_bank.secondary_slot_bytes();
        let live_conv_stride = self.gdn_conv_state_len * self.gdn_conv_ch * 2;
        unsafe {
            for (gdn_idx, pool) in self.gdn_pools.iter().enumerate() {
                let s_src = (self.pool3_bank.primary[gdn_idx].as_ptr() as *const u8)
                    .add(ckpt_slot * ssm_b) as *const c_void;
                let s_dst = (pool.ssm_state.raw_mut_ptr() as *mut u8).add(slot * live_ssm_stride)
                    as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(s_dst, s_src, ssm_b, &self.stream)?;
                let c_src = (self.pool3_bank.secondary[gdn_idx].as_ptr() as *const u8)
                    .add(ckpt_slot * conv_b) as *const c_void;
                let c_dst = (pool.conv_state.raw_mut_ptr() as *mut u8).add(slot * live_conv_stride)
                    as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(c_dst, c_src, conv_b, &self.stream)?;
            }
        }
        Ok(true)
    }

    /// pinned H2D + `CudaEvent` when `from_host_payload` or GPU slot misses `block_hash`, then
    /// GPU `ckpt_slot` -> live `gdn_state_slot` when `gdn_state_slot >= 0`; Drift D3).
    pub fn restore_pool3_checkpoint_with_hash(
        &mut self,
        block_hash: Option<u64>,
        ckpt_slot: usize,
        gdn_state_slot: i32,
        from_host_payload: bool,
    ) -> Result<bool> {
        self.restore_pool3_checkpoint_with_hash_and_offset(
            block_hash,
            ckpt_slot,
            gdn_state_slot,
            from_host_payload,
            None,
        )
    }

    /// Restore committed Pool3 GDN SSM + Conv checkpoint `ckpt_slot` into live `live_slot`.
    pub fn restore_pool3_checkpoint(&mut self, live_slot: usize, ckpt_slot: usize) -> Result<bool> {
        self.restore_pool3_checkpoint_with_hash(None, ckpt_slot, live_slot as i32, false)
    }

    /// Spill an occupied GPU Pool3 `ckpt_slot` to lazy-pinned `HostStateSlab` via async pinned D2H
    /// + `CudaEvent` before releasing `ckpt_slot` (ZERO heap allocations, ZERO `stream.synchronize()`, Drift D3).
    pub fn evict_pool3_checkpoint_with_hash(
        &mut self,
        block_hash: Option<u64>,
        ckpt_slot: usize,
    ) -> Result<bool> {
        self.runtime.set_device(self.device_id)?;
        self.pool3_bank
            .spill_slot_to_host(&self.runtime, &self.stream, block_hash, ckpt_slot)
    }

    pub fn evict_pool3_checkpoint(&mut self, ckpt_slot: usize) {
        let _ = self.evict_pool3_checkpoint_with_hash(None, ckpt_slot);
    }

    pub fn execute_pool3_ops(&mut self, ops: &[Pool3CheckpointOp]) -> Result<usize> {
        let mut count = 0usize;
        for op in ops {
            match op {
                Pool3CheckpointOp::Save {
                    block_hash,
                    gdn_state_slot,
                    ckpt_slot,
                    token_offset,
                    ..
                } => {
                    if *gdn_state_slot >= 0 && *ckpt_slot >= 0 {
                        self.save_pool3_checkpoint_with_hash(
                            *gdn_state_slot as usize,
                            *ckpt_slot as usize,
                            *token_offset as i32,
                            Some(*block_hash),
                        )?;
                        count += 1;
                    }
                }
                Pool3CheckpointOp::Restore {
                    seq_id,
                    block_hash,
                    gdn_state_slot,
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
                            *from_host_payload,
                            exp_off,
                        )? {
                            if *gdn_state_slot >= 0 {
                                let slot = (*gdn_state_slot as usize) % self.max_seq_slots;
                                self.clear_non_ckpt_slot_state(slot, *seq_id);
                            }
                            count += 1;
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
                            count += 1;
                        }
                    }
                }
            }
        }
        Ok(count)
    }

    pub fn kv_block_payload_bytes_per_rank(&self) -> usize {
        let kv_row_bytes: usize = match self.kv_dtype {
            KvCacheDType::Fp16 => self.meta.head_dim * 2,
            KvCacheDType::Fp8 => self.meta.head_dim,
            KvCacheDType::Nvfp4 => 144,
        };
        let one_kv_block = QWEN38_PAGE_SIZE * self.attn_kv_heads * kv_row_bytes;
        self.kv_pools.len() * 2 * one_kv_block
    }

    /// Execute real async pinned-DMA KV block transfers (`GpuToCpu` / `CpuToGpu`) across all 16
    /// full-attention KV pools and commit transferred bytes to `CpuKvOffloadStore`.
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
            KvCacheDType::Fp16 => self.meta.head_dim * 2,
            KvCacheDType::Fp8 => self.meta.head_dim,
            KvCacheDType::Nvfp4 => 144,
        };
        let one_kv_block = QWEN38_PAGE_SIZE * self.attn_kv_heads * kv_row_bytes;
        let needed = self.kv_block_payload_bytes_per_rank();
        let mut completed = Vec::with_capacity(ops.len());

        for op in ops {
            if op.data_copied || op.gpu_block_id < 0 || op.host_ptr_addr == 0 {
                continue;
            }
            let bid = op.gpu_block_id as usize;
            if (bid as u64) >= self.num_kv_blocks {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Qwen38 KvBlockTransferOp gpu_block_id={bid} >= num_kv_blocks={}",
                    self.num_kv_blocks
                )));
            }
            let rank_base = compute_rank_kv_dma_offset(self.rank, needed, op.byte_len)?;
            let mut host_off = 0usize;
            unsafe {
                for pool in &self.kv_pools {
                    let k_dev = (pool.k_cache.as_ptr() as *const u8).add(bid * one_kv_block);
                    let v_dev = (pool.v_cache.as_ptr() as *const u8).add(bid * one_kv_block);
                    match op.direction {
                        KvTransferDirection::GpuToCpu => {
                            let h_k = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_d2h_async(h_k, k_dev as *const c_void, &self.stream)?;
                            host_off += one_kv_block;
                            let h_v = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_d2h_async(h_v, v_dev as *const c_void, &self.stream)?;
                            host_off += one_kv_block;
                        }
                        KvTransferDirection::CpuToGpu => {
                            let h_k = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_h2d_async(k_dev as *mut c_void, h_k, &self.stream)?;
                            host_off += one_kv_block;
                            let h_v = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_h2d_async(v_dev as *mut c_void, h_v, &self.stream)?;
                            host_off += one_kv_block;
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

    /// True when the checkpoint contains a vision encoder (`model.visual.*`) and vision is enabled.
    pub fn has_vision_encoder(&self) -> bool {
        self.vision_prefix.is_some() && self.vision_residency_mode.is_enabled()
    }

    /// Active Qwen3.8 ViT residency mode (`Ephemeral` default = 0 GiB idle VRAM; Drift D9).
    pub fn vision_residency_mode(&self) -> VisionEmbedMode {
        self.vision_residency_mode
    }

    /// Shared 2 GiB content-hashed multimodal image feature LRU + optional SSD disk cache (Drift D9).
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
        let max_images = self.config.max_images_per_prompt.clamp(1, MAX_VISION_IMAGES);
        let cache = Arc::clone(&self.vision_embed_cache);
        let cache_for_loader = Arc::clone(&cache);
        QwenVisionHolder::with_lazy_loader(self.vision_residency_mode, cache, move |mode| {
            if !mode.is_enabled() {
                return Ok(None);
            }
            let inspector = RealCheckpointInspector::open(&model_path)?;
            let loaded = load_q38_vision_transformer(
                &inspector,
                &runtime,
                &aot,
                device_id,
                visual_prefix.as_deref(),
                max_images,
                mode,
            )?;
            Ok(loaded.map(|vit| vit.with_embed_cache(Arc::clone(&cache_for_loader))))
        })
    }

    fn ensure_vision_encoder_loaded(&self) -> Result<()> {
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
                "Qwen3.8 checkpoint has no vision encoder tensors".to_string(),
            ));
        }
        let inspector = RealCheckpointInspector::open(&self.config.model_path)?;
        let loaded = load_q38_vision_transformer(
            &inspector,
            &self.runtime,
            &self.aot,
            self.device_id,
            self.vision_prefix.as_deref(),
            self.config.max_images_per_prompt.clamp(1, MAX_VISION_IMAGES),
            self.vision_residency_mode,
        )?
        .map(|vit| vit.with_embed_cache(Arc::clone(&self.vision_embed_cache)));
        *guard = loaded;
        Ok(())
    }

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

    pub fn encode_images_with_prompt_and_delta(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
    ) -> Result<(VisionBatch, i32)> {
        self.encode_images_with_prompt_and_delta_and_cache(images, token_ids, None)
    }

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

    fn ensure_mrope_cos_sin_cache(&mut self, needed_max_pos: usize) -> Result<*const f32> {
        let req_len = mrope_cache_req_len(
            needed_max_pos,
            (self.geom.max_position_embeddings as usize).max(QWEN38_MAX_POS),
        );
        if self.mrope_cos_sin_cache.is_none() || self.mrope_cache_max_pos < req_len {
            let host_cache = build_mrope_cos_sin_cache(
                req_len,
                self.meta.rotary_dim as u32,
                self.meta.rope_theta as f64,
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

    /// Clean all non-checkpoint per-slot state when restoring a Pool3 or V5 SSD prefix checkpoint
    /// into `slot` (preserves restored GDN SSM/Conv while eliminating stale `seq_seen_tokens`,
    /// `slot_uploaded_bt_len`, and speculative drafter KV ring state).
    pub(crate) fn clear_non_ckpt_slot_state(&mut self, slot: usize, seq_id: SeqId) {
        self.spec_drafter.reset_seq_slot(slot as u32);
        clear_slot_host_tracking(
            &mut self.slot_owner,
            &mut self.slot_uploaded_bt_len,
            &mut self.seq_seen_tokens,
            slot,
            seq_id,
        );
    }

    pub(crate) fn reset_slot_state(&mut self, slot: usize, seq_id: SeqId) -> Result<()> {
        self.ssd_restored_slots[slot] = false;
        let ssm_slot_bytes = self.max_spec_slots * self.gdn_v_heads * 128 * 128 * 4;
        let conv_slot_bytes = self.gdn_conv_state_len * self.gdn_conv_ch * 2;
        unsafe {
            for pool in &self.gdn_pools {
                self.runtime.memset_zero_async(
                    (pool.ssm_state.raw_mut_ptr() as *mut u8).add(slot * ssm_slot_bytes)
                        as *mut c_void,
                    ssm_slot_bytes,
                    &self.stream,
                )?;
                self.runtime.memset_zero_async(
                    (pool.conv_state.raw_mut_ptr() as *mut u8).add(slot * conv_slot_bytes)
                        as *mut c_void,
                    conv_slot_bytes,
                    &self.stream,
                )?;
            }
        }
        self.clear_non_ckpt_slot_state(slot, seq_id);
        Ok(())
    }

    /// Pre-allocation guard: grows persistent eager aux/MTP buffers once on rare oversize bursts
    /// instead of performing lockless transient `alloc_device` on hot paths.
    fn ensure_eager_aux_capacity(&mut self, needed_tokens: usize) -> Result<()> {
        let need_ds = self.spec_drafter.needs_dspark_aux();
        let need_mtp = self.spec_drafter.needs_mtp_hidden();
        if !need_ds && !need_mtp {
            return Ok(());
        }
        let ds_ok = !need_ds || self.eager_dspark_aux.is_some();
        let mtp_ok = !need_mtp || self.eager_mtp_hidden.is_some();
        if needed_tokens <= self.eager_aux_cap_tokens && ds_ok && mtp_ok {
            return Ok(());
        }
        let new_cap = needed_tokens.max(self.eager_aux_cap_tokens).next_power_of_two();
        self.stream.synchronize()?;
        if need_ds {
            self.eager_dspark_aux = Some(
                self.runtime
                    .alloc_device(new_cap * 5 * self.meta.hidden_size * 2)?,
            );
        }
        if need_mtp {
            self.eager_mtp_hidden = Some(
                self.runtime
                    .alloc_device(new_cap * self.meta.hidden_size * 2)?,
            );
        }
        self.eager_aux_cap_tokens = new_cap;
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn can_use_p2p(&self, num_tokens: usize, hidden_size: usize) -> bool {
        if self.tp <= 1 {
            return false;
        }
        let Some(ref p2p) = self.p2p_buffers else {
            return false;
        };
        p2p.peers_initialized && num_tokens * hidden_size <= p2p.max_elems
    }

    /// Unified lossless FP16 TP AllReduce routing through `common::comm::tp_allreduce_fp16`
    /// (`c202_prefill_ar` -> `host_pinned_ar` -> Direct UVA P2P -> NCCL; ZERO NCCL in graphs; Drift D5).
    #[inline(always)]
    unsafe fn tp_allreduce_fp16(
        &self,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_tokens: usize,
        hidden_size: usize,
        in_cuda_graph: bool,
    ) -> Result<()> {
        let is_pure_decode = in_cuda_graph || num_tokens <= P2P_PER_TOK_MAX_TOKENS;
        common_tp_allreduce_fp16(
            &self.runtime,
            &self.aot,
            &self.stream,
            self.rank,
            self.tp,
            in_ptr,
            out_ptr,
            num_tokens,
            hidden_size,
            is_pure_decode,
            self.p2p_buffers.as_ref(),
            self.c202_prefill_ar.as_ref(),
            self.host_pinned_ar.as_ref(),
            self.nccl_comm.as_ref(),
        )
    }

    /// Unified transformer-layer TP AllReduce (128 layer ARs in Qwen3.8):
    /// - Eager Prefill (`!in_cuda_graph && num_tokens > P2P_PER_TOK_MAX_TOKENS`) with active
    ///   `c202_prefill_ar` dispatches via `PrefillAr2MbBackend::allreduce_slot_with_dtype`
    ///   honoring `prefill_ar_dtype`, `prefill_ar_oneway_d2h`, and `prefill_ar_force_fp16`.
    /// - `Fp16Quality`, `TP=1`, Layer-0 embedding AR (calls `tp_allreduce_fp16` directly),
    ///   Decode/CUDA Graph, and small/unaligned tensors stay 100% lossless FP16.
    #[inline(always)]
    unsafe fn tp_allreduce_transformer(
        &self,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_tokens: usize,
        hidden_size: usize,
        in_cuda_graph: bool,
    ) -> Result<()> {
        let elems = num_tokens.saturating_mul(hidden_size);
        if elems == 0 {
            return Ok(());
        }
        let is_pure_decode = in_cuda_graph || num_tokens <= P2P_PER_TOK_MAX_TOKENS;
        if self.tp > 1 && !in_cuda_graph && !is_pure_decode {
            if let Some(ref c202) = self.c202_prefill_ar {
                if c202.world_size() == self.tp {
                    return c202.allreduce_slot_with_dtype(
                        self.rank,
                        in_ptr,
                        out_ptr,
                        elems,
                        0,
                        self.prefill_ar_dtype,
                        self.prefill_ar_oneway_d2h,
                        self.prefill_ar_force_fp16,
                        &self.stream,
                    );
                }
            }
        }
        self.tp_allreduce_fp16(in_ptr, out_ptr, num_tokens, hidden_size, in_cuda_graph)
    }

    /// Execute TP AllReduce + Residual Add + RMSNorm (single fused P2P kernel on decode / graph;
    /// PR #22: removes redundant `scratch_red` buffer and dead `red_dst != normed_out` copy!).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tp_allreduce_add_rmsnorm(
        &self,
        local_in: *const c_void,
        residual_inout: *mut c_void,
        norm_weight: *const c_void,
        normed_out: *mut c_void,
        num_tokens: usize,
        hidden_size: usize,
        in_cuda_graph: bool,
    ) -> Result<()> {
        debug_assert_ne!(local_in, normed_out as *const c_void);
        if self.tp > 1 && self.can_use_p2p(num_tokens, hidden_size) {
            if let Some(ref p2p) = self.p2p_buffers {
                if in_cuda_graph || num_tokens <= P2P_PER_TOK_MAX_TOKENS {
                    let args = p2p.build_args(
                        local_in,
                        residual_inout,
                        norm_weight,
                        normed_out,
                        num_tokens as i64,
                        hidden_size as i32,
                        self.meta.rms_norm_eps,
                    );
                    return self
                        .aot
                        .p2p_allreduce_fp16_residual_rmsnorm(&args, self.stream.raw());
                }
            }
        }
        if self.tp > 1 {
            self.tp_allreduce_transformer(
                local_in,
                normed_out,
                num_tokens,
                hidden_size,
                in_cuda_graph,
            )?;
        } else if local_in != normed_out as *const c_void {
            self.runtime.memcpy_d2d_async(
                normed_out,
                local_in,
                num_tokens * hidden_size * 2,
                &self.stream,
            )?;
        }
        self.aot.fused_add_rmsnorm_fp16(
            normed_out,
            residual_inout,
            norm_weight,
            num_tokens as i64,
            hidden_size as i32,
            self.meta.rms_norm_eps,
            0,
            self.stream.raw(),
        )?;
        Ok(())
    }

    /// Execute the full 64-layer `Qwen3.8-27B` GPU forward pass (48 GDN via `common::gdn` +
    /// 16 FullAttn via `full_attn.rs` with PR #22 zero-copy BT + 64 Dense SwiGLU MLPs +
    /// optional multi-image ViT / DeepStack / 3D MRoPE / Pool3 GDN export / DSpark-7 & MTP taps + `lm_head`).
    pub(crate) unsafe fn run_transformer_gpu(
        &mut self,
        cublas: &CublasHandle,
        view: &Q38StepView,
        eager: Option<&Q38EagerMeta<'_>>,
    ) -> Result<()> {
        let total_tokens = view.total_tokens;
        let num_seqs = view.num_seqs;
        let h = self.meta.hidden_size;
        let eps = self.meta.rms_norm_eps;
        let humming_locks = self.humming_locks.raw_mut_ptr() as *mut i32;
        let kv_fmt = self.kv_dtype.aot_format_id();
        let kv_row_elems: i64 = match self.kv_dtype {
            KvCacheDType::Fp16 => self.meta.head_dim as i64,
            KvCacheDType::Fp8 => self.meta.head_dim as i64,
            KvCacheDType::Nvfp4 => 144,
        };
        let lut_ptr = if kv_fmt == Sm75QsaKvFormat::Fp16 as i32 {
            std::ptr::null()
        } else {
            self.fp8_lut.as_ptr()
        };

        // PR #22: `d_scratch_red` permanently removed; only 3 hidden buffers allocated in arena!
        let d_residual = self.arena.alloc(total_tokens * h * 2)?;
        let d_normed = self.arena.alloc(total_tokens * h * 2)?;
        let d_local_out = self.arena.alloc(total_tokens * h * 2)?;

        let allow_dense_int8_fused =
            self.use_dense_int8_fused_prefill && !view.in_cuda_graph && view.has_prefill;
        let prof_prefill = !view.in_cuda_graph && view.has_prefill && total_tokens > 1;
        if prof_prefill {
            let max_vis = eager.map_or(total_tokens as u64, |em| {
                em.h_token_vis_lens
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(total_tokens as i32)
                    .max(0) as u64
            });
            let step_prefill_ar_i8 = self.tp > 1
                && total_tokens > P2P_PER_TOK_MAX_TOKENS
                && self
                    .c202_prefill_ar
                    .as_ref()
                    .is_some_and(|c| c.world_size() == self.tp)
                && PrefillAr2MbBackend::can_use_prefill_ar_int8(
                    self.prefill_ar_dtype,
                    total_tokens.saturating_mul(h),
                    self.tp,
                    view.in_cuda_graph,
                    self.prefill_ar_force_fp16,
                );
            self.stage_profiler.begin_step_on_stream(
                total_tokens as u64,
                max_vis,
                build_q38_prefill_fast_paths(step_prefill_ar_i8),
                Some(&self.stream),
            );
            self.stage_profiler.start_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
        }

        // 1. Vocab-Parallel Embedding Lookup + AllReduce + optional multi-image ViT replacement.
        let vision_batch_opt = if view.in_cuda_graph {
            None
        } else {
            eager.and_then(|em| em.plan.vision.as_ref())
        };
        let vision_scatter_ops: Vec<(usize, i32)> = if vision_batch_opt.is_some() {
            let em = eager.expect("eager meta required for vision injection");
            collect_vision_scatter_ops(em.plan, em.h_cu_seqlens, total_tokens)
        } else {
            Vec::new()
        };
        let has_vision_embeds = vision_batch_opt
            .is_some_and(|vb| !vb.patch_embeds_f16.is_empty())
            && !vision_scatter_ops.is_empty();

        let embed_dst = if self.tp <= 1 {
            d_residual.as_mut_ptr()
        } else {
            d_local_out.as_mut_ptr()
        };
        self.aot.vocab_parallel_embed_hc_fp16(
            self.embed_tokens.as_ptr(),
            view.d_token_ids,
            embed_dst,
            total_tokens as i64,
            h as i32,
            1,
            self.vocab_offset as i32,
            self.vocab_end as i32,
            self.stream.raw(),
        )?;
        if self.tp > 1 {
            if prof_prefill {
                self.stage_profiler.end_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
                self.stage_profiler.start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            }
            self.tp_allreduce_fp16(
                d_local_out.as_ptr(),
                d_residual.as_mut_ptr(),
                total_tokens,
                h,
                view.in_cuda_graph,
            )?;
            if prof_prefill {
                self.stage_profiler.end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                self.stage_profiler.start_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
            }
        }
        if has_vision_embeds {
            if let Some(vb) = vision_batch_opt {
                scatter_vision_embeds_bounded(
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

        // Initial input_layernorm for layer 0 (`+1.0` pre-added at load time -> `add_unit_offset = 0`).
        let mut normed_int8_ready = false;
        let can_fuse_l0_norm_i8 = !view.in_cuda_graph
            && total_tokens > 8
            && (h % INT8_GROUP_SIZE) == 0
            && total_tokens * h <= self.int8_act_scratch.cap_elems
            && matches!(
                &self.layers[0].mixer,
                Q38MixerWeights::FullAttn { w, .. }
                    if matches!(
                        &w.qkv_proj,
                        Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(f))
                            if !(env_int8_cublaslt_prefill()
                                && total_tokens >= 256
                                && f.cublaslt_per_ch.is_some()
                                && self.aot.has_quantize_per_row_i8_fp16()
                                && self.aot.has_dequant_i32_per_row_col_to_fp16())
                                && !q38_can_use_dense_int8_fused_flat(
                                    allow_dense_int8_fused,
                                    view.in_cuda_graph,
                                    &self.aot,
                                    total_tokens,
                                    f.n,
                                    h,
                                    f,
                                )
                    )
            );
        if can_fuse_l0_norm_i8 {
            self.aot.rmsnorm_to_int8_g128(
                d_residual.as_ptr(),
                self.layers[0].input_layernorm.as_ptr(),
                self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8,
                self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32,
                total_tokens as i32,
                h as i32,
                eps,
                0,
                self.stream.raw(),
            )?;
            normed_int8_ready = true;
        } else {
            self.aot.rmsnorm_fp16(
                d_residual.as_ptr(),
                self.layers[0].input_layernorm.as_ptr(),
                d_normed.as_mut_ptr(),
                total_tokens as i64,
                h as i32,
                eps,
                0,
                self.stream.raw(),
            )?;
        }
        if prof_prefill {
            self.stage_profiler.end_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
        }

        let use_spec_state_kernels = self.max_spec_slots > 1
            && !view.has_prefill
            && view.max_seq_tokens <= self.max_spec_slots;
        let conv_is_prefill = if view.is_all_single_token { 0i32 } else { 1i32 };
        let conv_cu_ptr = if view.is_all_single_token {
            std::ptr::null()
        } else {
            view.d_cu_seqlens
        };
        // PR #22: Compute contiguous block-table start ONCE for all 16 Full-Attention layers.
        let dense_table_start =
            eager.map_or(Some(0), |em| q38_dense_table_start(&em.h_state_indices[..num_seqs]));
        let gdn_layout = GdnStateLayout::new(
            self.gdn_q_heads,
            self.gdn_v_heads,
            128,
            4,
            self.max_spec_slots,
        );
        let gdn_eager_refs = eager.map(|em| GdnEagerHostRefs {
            cu_seqlens: em.h_cu_seqlens,
            state_indices: em.h_state_indices,
            prev_accepted_slots: em.h_prev_accepted_slots,
            mid_ckpt_rel_offsets: em.h_mid_ckpt_rel_offsets,
            mid_ckpt_slots: em.h_mid_ckpt_slots,
        });
        let num_layers = self.layers.len();
        let mut dspark_tap_idx = 0usize;

        for layer_idx in 0..num_layers {
            // Optional DeepStack injection on matching transformer layers (bounded <= 32 MiB staging).
            if let Some(vb) = vision_batch_opt {
                if !vision_scatter_ops.is_empty() {
                    if let Some((_, ds_f16)) = vb
                        .deepstack_embeds
                        .iter()
                        .find(|(l, d)| *l as usize == layer_idx && !d.is_empty())
                    {
                        if inject_deepstack_bounded(
                            &self.runtime,
                            &self.aot,
                            &self.stream,
                            &mut self.arena,
                            d_residual.as_mut_ptr(),
                            ds_f16,
                            &vision_scatter_ops,
                            h,
                        )? {
                            let can_fuse_ds_norm_i8 = !view.in_cuda_graph
                                && total_tokens > 8
                                && (h % INT8_GROUP_SIZE) == 0
                                && total_tokens * h <= self.int8_act_scratch.cap_elems
                                && matches!(
                                    &self.layers[layer_idx].mixer,
                                    Q38MixerWeights::FullAttn { w, .. }
                                        if matches!(
                                            &w.qkv_proj,
                                            Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(f))
                                                if !(env_int8_cublaslt_prefill()
                                                    && total_tokens >= 256
                                                    && f.cublaslt_per_ch.is_some()
                                                    && self.aot.has_quantize_per_row_i8_fp16()
                                                    && self.aot.has_dequant_i32_per_row_col_to_fp16())
                                                    && !q38_can_use_dense_int8_fused_flat(
                                                        allow_dense_int8_fused,
                                                        view.in_cuda_graph,
                                                        &self.aot,
                                                        total_tokens,
                                                        f.n,
                                                        h,
                                                        f,
                                                    )
                                        )
                                );
                            if can_fuse_ds_norm_i8 {
                                self.aot.rmsnorm_to_int8_g128(
                                    d_residual.as_ptr(),
                                    self.layers[layer_idx].input_layernorm.as_ptr(),
                                    self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8,
                                    self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32,
                                    total_tokens as i32,
                                    h as i32,
                                    eps,
                                    0,
                                    self.stream.raw(),
                                )?;
                                normed_int8_ready = true;
                            } else {
                                self.aot.rmsnorm_fp16(
                                    d_residual.as_ptr(),
                                    self.layers[layer_idx].input_layernorm.as_ptr(),
                                    d_normed.as_mut_ptr(),
                                    total_tokens as i64,
                                    h as i32,
                                    eps,
                                    0,
                                    self.stream.raw(),
                                )?;
                                normed_int8_ready = false;
                            }
                        }
                    }
                }
            }

            // --- A. Sequence Mixer: 48L GDN (`common::gdn`, Drift D6) vs 16L FullAttn (`full_attn.rs`) ---
            let mix_mark = self.arena.checkpoint();
            let mixer_stage = match &self.layers[layer_idx].mixer {
                Q38MixerWeights::Gdn { .. } => PrefillStageKind::Gdn,
                Q38MixerWeights::FullAttn { .. } => PrefillStageKind::FullOrSwaAttn,
            };
            if prof_prefill {
                self.stage_profiler.start_stage_on_stream(mixer_stage, Some(&self.stream));
            }
            match &self.layers[layer_idx].mixer {
                Q38MixerWeights::Gdn { gdn_idx, w } => {
                    let gdn_idx = *gdn_idx;
                    let v_h = self.gdn_v_heads;
                    let conv_ch = self.gdn_conv_ch;
                    let v_span = v_h * 128;

                    let d_qkvz = self.arena.alloc(total_tokens * (conv_ch + v_span) * 2)?;
                    q38_dispatch_linear_prefill(
                        &self.runtime,
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        humming_locks,
                        allow_dense_int8_fused,
                        view.in_cuda_graph,
                        total_tokens,
                        conv_ch + v_span,
                        h,
                        d_normed.as_ptr(),
                        &w.in_proj_qkvz,
                        d_qkvz.as_mut_ptr(),
                    )?;
                    let (d_qkv_ptr, d_z_ptr) = if total_tokens == 1 {
                        let base = d_qkvz.as_ptr() as *const u8;
                        (
                            base as *const c_void,
                            base.add(conv_ch * 2) as *const c_void,
                        )
                    } else {
                        let d_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                        let d_z = self.arena.alloc(total_tokens * v_span * 2)?;
                        self.gdn_qkvz_split_tbl.split_fp16(
                            &self.aot,
                            &self.runtime,
                            &self.stream,
                            d_qkvz.as_ptr(),
                            d_qkv.as_mut_ptr(),
                            d_z.as_mut_ptr(),
                            total_tokens,
                        )?;
                        (d_qkv.as_ptr(), d_z.as_ptr())
                    };

                    // FP16 scalar gates `in_proj_ab [2*v_h, H]` (never quantized).
                    let (d_a_ptr, d_b_ptr) = if total_tokens == 1 {
                        let d_ab = self.arena.alloc(2 * v_h * 2)?;
                        q38_linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            1,
                            2 * v_h,
                            h,
                            d_normed.as_ptr(),
                            w.in_proj_ab.as_ptr(),
                            d_ab.as_mut_ptr(),
                        )?;
                        let base = d_ab.as_ptr() as *const u8;
                        (base as *const c_void, base.add(v_h * 2) as *const c_void)
                    } else {
                        let d_a = self.arena.alloc(total_tokens * v_h * 2)?;
                        let d_b = self.arena.alloc(total_tokens * v_h * 2)?;
                        let w_ab = w.in_proj_ab.as_ptr() as *const u8;
                        q38_linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            total_tokens,
                            v_h,
                            h,
                            d_normed.as_ptr(),
                            w_ab as *const c_void,
                            d_a.as_mut_ptr(),
                        )?;
                        q38_linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            total_tokens,
                            v_h,
                            h,
                            d_normed.as_ptr(),
                            w_ab.add(v_h * h * 2) as *const c_void,
                            d_b.as_mut_ptr(),
                        )?;
                        (d_a.as_ptr(), d_b.as_ptr())
                    };

                    let ckpt_dst = if gdn_idx < self.pool3_bank.primary.len()
                        && gdn_idx < self.pool3_bank.secondary.len()
                    {
                        GdnLayerCkptDst {
                            conv_ckpt_base: self.pool3_bank.secondary[gdn_idx].raw_mut_ptr()
                                as *mut u8,
                            ssm_ckpt_base: self.pool3_bank.primary[gdn_idx].raw_mut_ptr()
                                as *mut u8,
                            capacity_slots: self.pool3_bank.capacity_slots(),
                        }
                    } else {
                        GdnLayerCkptDst::none()
                    };

                    let gdn_params = GdnStepParams {
                        layout: gdn_layout,
                        total_tokens,
                        num_seqs,
                        max_seq_tokens: view.max_seq_tokens,
                        eps,
                        in_cuda_graph: view.in_cuda_graph,
                        has_prefill: view.has_prefill,
                        is_spec_verify: view.is_spec_verify,
                        is_all_single_token: view.is_all_single_token,
                        allow_prefill_fast: !view.in_cuda_graph && view.has_prefill,
                        use_spec_state_kernels,
                        conv_is_prefill,
                        d_cu_seqlens: view.d_cu_seqlens,
                        conv_cu_ptr,
                        d_state_indices: view.d_state_indices,
                        d_prev_accepted_slots: view.d_prev_accepted_slots,
                        eager: gdn_eager_refs,
                        ckpt_dst,
                    };

                    let d_o_gated = self.arena.alloc(total_tokens * v_span * 2)?;
                    // Drift D6: Compile-time const-generic `GATE_SILU` monomorphization
                    // (Qwen3.8 default `gdn_gate_sigmoid == false` -> `GATE_SILU = true` SiLU gate,
                    //  explicit `"sigmoid"` -> `GATE_SILU = false` sigmoid gate; unlocks fused
                    //  Conv1D+Split+L2Norm AND 2-CTA/SM fused WY prefill across all 48 GDN layers!).
                    if self.meta.gdn_gate_sigmoid {
                        gdn_sequence_mix::<false>(
                            &self.runtime,
                            &self.aot,
                            &self.stream,
                            &mut self.arena,
                            &gdn_params,
                            d_qkv_ptr,
                            d_z_ptr,
                            d_a_ptr,
                            d_b_ptr,
                            w.conv1d.as_ptr(),
                            w.a_log.as_ptr() as *const f32,
                            w.dt_bias.as_ptr() as *const f32,
                            w.norm_w.as_ptr(),
                            &self.gdn_pools[gdn_idx],
                            d_o_gated.as_mut_ptr(),
                        )?;
                    } else {
                        gdn_sequence_mix::<true>(
                            &self.runtime,
                            &self.aot,
                            &self.stream,
                            &mut self.arena,
                            &gdn_params,
                            d_qkv_ptr,
                            d_z_ptr,
                            d_a_ptr,
                            d_b_ptr,
                            w.conv1d.as_ptr(),
                            w.a_log.as_ptr() as *const f32,
                            w.dt_bias.as_ptr() as *const f32,
                            w.norm_w.as_ptr(),
                            &self.gdn_pools[gdn_idx],
                            d_o_gated.as_mut_ptr(),
                        )?;
                    }

                    q38_dispatch_linear_prefill(
                        &self.runtime,
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        humming_locks,
                        allow_dense_int8_fused,
                        view.in_cuda_graph,
                        total_tokens,
                        h,
                        v_span,
                        d_o_gated.as_ptr(),
                        &w.out_proj,
                        d_local_out.as_mut_ptr(),
                    )?;
                }
                Q38MixerWeights::FullAttn { attn_idx, w } => {
                    let attn_ctx = Q38FullAttnCtx {
                        runtime: &self.runtime,
                        aot: &self.aot,
                        cublas,
                        stream: &self.stream,
                        int8_act_scratch: &self.int8_act_scratch,
                        num_sms: self.num_sms,
                        decode_w8a8: self.decode_w8a8,
                        allow_dense_int8_fused,
                        humming_locks,
                        h,
                        eps,
                        rotary_dim: self.meta.rotary_dim,
                        rope_theta: self.meta.rope_theta,
                        q_h: self.attn_q_heads,
                        kv_h: self.attn_kv_heads,
                        hd: self.meta.head_dim,
                        dcp: self.dcp,
                        dcp_rank: self.dcp_rank,
                        dcp_ws: self.dcp_ws.as_ref(),
                        dcp_stage: self.dcp_stage.as_ref(),
                        host_pinned_dcp: self.host_pinned_dcp.as_deref(),
                        attn_qkv_split_tbl_gated: self.attn_qkv_split_tbl_gated.as_ref(),
                        attn_qkv_split_tbl_plain: self.attn_qkv_split_tbl_plain.as_ref(),
                        unit_gate_buf: &self.unit_gate_buf,
                        num_kv_blocks: self.num_kv_blocks,
                        max_seq_slots: self.max_seq_slots,
                        kv_fmt,
                        kv_row_elems,
                        lut_ptr,
                    };
                    run_full_attn_layer(
                        &attn_ctx,
                        &mut self.arena,
                        w,
                        &self.kv_pools[*attn_idx],
                        view,
                        eager,
                        dense_table_start,
                        normed_int8_ready,
                        d_normed.as_ptr(),
                        d_local_out.as_mut_ptr(),
                    )?;
                }
            }
            self.arena.restore(mix_mark);
            if prof_prefill {
                self.stage_profiler.end_stage_on_stream(mixer_stage, Some(&self.stream));
                self.stage_profiler.start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            }

            // AllReduce + Residual Add + Post-Attention RMSNorm (PR #22: zero `d_scratch_red`!).
            self.tp_allreduce_add_rmsnorm(
                d_local_out.as_ptr(),
                d_residual.as_mut_ptr(),
                self.layers[layer_idx].post_attention_layernorm.as_ptr(),
                d_normed.as_mut_ptr(),
                total_tokens,
                h,
                view.in_cuda_graph,
            )?;
            if prof_prefill {
                self.stage_profiler.end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                self.stage_profiler.start_stage_on_stream(PrefillStageKind::MoeOrMlp, Some(&self.stream));
            }

            // --- B. Dense SwiGLU MLP (NVFP4 on Qwen3.8-NVFP4, Humming INT8 / W8A16 on FP8) ---
            let mlp_mark = self.arena.checkpoint();
            let mlp = &self.layers[layer_idx].mlp;
            let inter = self.inter_local;
            let d_gate_up = self.arena.alloc(total_tokens * (2 * inter) * 2)?;
            q38_dispatch_linear_prefill(
                &self.runtime,
                &self.aot,
                cublas,
                &self.stream,
                &mut self.arena,
                &self.int8_act_scratch,
                self.num_sms,
                self.decode_w8a8,
                humming_locks,
                allow_dense_int8_fused,
                view.in_cuda_graph,
                total_tokens,
                2 * inter,
                h,
                d_normed.as_ptr(),
                &mlp.gate_up_proj,
                d_gate_up.as_mut_ptr(),
            )?;

            let tc_min_m = transposed_tc_int8_min_m(self.decode_w8a8);
            let use_dense_fused_for_down = matches!(
                &mlp.down_proj,
                Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat))
                    if q38_can_use_dense_int8_fused_flat(
                        allow_dense_int8_fused,
                        view.in_cuda_graph,
                        &self.aot,
                        total_tokens,
                        h,
                        inter,
                        flat,
                    )
            );
            let use_fused_int8_down = !use_dense_fused_for_down
                && (total_tokens > 8
                    || self.decode_w8a8
                    || (total_tokens >= tc_min_m
                        && total_tokens <= 8
                        && self.aot.has_transposed_tc_gemm()))
                && (inter % INT8_GROUP_SIZE) == 0;
            if let (true, Some(down_flat)) = (use_fused_int8_down, mlp.down_proj.as_int8_flat()) {
                let chunk_m = q38_int8_chunk_rows(self.int8_act_scratch.cap_elems, inter);
                if chunk_m > 0 {
                    let q_ptr = self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8;
                    let s_ptr = self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32;
                    let mut m_off = 0usize;
                    while m_off < total_tokens {
                        let cm = (total_tokens - m_off).min(chunk_m);
                        let gu_c = (d_gate_up.as_ptr() as *const u8)
                            .add(m_off * (2 * inter) * 2)
                            as *const c_void;
                        let out_c = (d_local_out.as_mut_ptr() as *mut u8)
                            .add(m_off * h * 2)
                            as *mut c_void;
                        self.aot.silu_mul_to_int8_g128(
                            gu_c,
                            q_ptr,
                            s_ptr,
                            cm as i32,
                            inter as i32,
                            self.stream.raw(),
                        )?;
                        let mut dispatched_tc = false;
                        if cm >= tc_min_m
                            && cm <= 8
                            && self.aot.has_transposed_tc_gemm()
                            && (!down_flat.bs_is_humming_layout || (h % 64) == 0)
                        {
                            match self.aot.transposed_tc_gemm_int8_g128_m2_8(
                                q_ptr as *const i8,
                                s_ptr as *const f32,
                                down_flat.qweight_flat.as_ptr() as *const i8,
                                down_flat.w_scale.as_ptr() as *const f32,
                                out_c,
                                cm as i32,
                                h as i32,
                                inter as i32,
                                i32::from(down_flat.bs_is_humming_layout),
                                self.stream.raw(),
                            ) {
                                Ok(()) => dispatched_tc = true,
                                Err(Sm75Error::AotKernel {
                                    status: SM75_ERR_UNSUPPORTED,
                                    ..
                                }) => {}
                                Err(err) => return Err(err),
                            }
                        }
                        if !dispatched_tc {
                            dispatch_w8a8_int8_weight(
                                &self.aot,
                                &self.stream,
                                self.num_sms,
                                sk_locks_for_m(humming_locks, cm),
                                cm,
                                h,
                                inter,
                                q_ptr as *const i8,
                                s_ptr as *const f32,
                                down_flat,
                                out_c,
                            )?;
                        }
                        m_off += cm;
                    }
                } else {
                    let d_act_q = self.arena.alloc((total_tokens * inter).max(16))?;
                    let d_act_s = self
                        .arena
                        .alloc_typed::<f32>((total_tokens * (inter / INT8_GROUP_SIZE)).max(1))?;
                    self.aot.silu_mul_to_int8_g128(
                        d_gate_up.as_ptr(),
                        d_act_q.as_mut_ptr() as *mut i8,
                        d_act_s.as_mut_ptr() as *mut f32,
                        total_tokens as i32,
                        inter as i32,
                        self.stream.raw(),
                    )?;
                    let mut dispatched_tc = false;
                    if total_tokens >= tc_min_m
                        && total_tokens <= 8
                        && self.aot.has_transposed_tc_gemm()
                        && (!down_flat.bs_is_humming_layout || (h % 64) == 0)
                    {
                        match self.aot.transposed_tc_gemm_int8_g128_m2_8(
                            d_act_q.as_ptr() as *const i8,
                            d_act_s.as_ptr() as *const f32,
                            down_flat.qweight_flat.as_ptr() as *const i8,
                            down_flat.w_scale.as_ptr() as *const f32,
                            d_local_out.as_mut_ptr(),
                            total_tokens as i32,
                            h as i32,
                            inter as i32,
                            i32::from(down_flat.bs_is_humming_layout),
                            self.stream.raw(),
                        ) {
                            Ok(()) => dispatched_tc = true,
                            Err(Sm75Error::AotKernel {
                                status: SM75_ERR_UNSUPPORTED,
                                ..
                            }) => {}
                            Err(err) => return Err(err),
                        }
                    }
                    if !dispatched_tc {
                        dispatch_w8a8_int8_weight(
                            &self.aot,
                            &self.stream,
                            self.num_sms,
                            sk_locks_for_m(humming_locks, total_tokens),
                            total_tokens,
                            h,
                            inter,
                            d_act_q.as_ptr() as *const i8,
                            d_act_s.as_ptr() as *const f32,
                            down_flat,
                            d_local_out.as_mut_ptr(),
                        )?;
                    }
                }
            } else {
                let d_act = self.arena.alloc(total_tokens * inter * 2)?;
                self.aot.silu_and_mul_fp16(
                    d_gate_up.as_ptr(),
                    d_act.as_mut_ptr(),
                    total_tokens as i64,
                    inter as i32,
                    self.stream.raw(),
                )?;
                q38_dispatch_linear_prefill(
                    &self.runtime,
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    &self.int8_act_scratch,
                    self.num_sms,
                    self.decode_w8a8,
                    humming_locks,
                    allow_dense_int8_fused,
                    view.in_cuda_graph,
                    total_tokens,
                    h,
                    inter,
                    d_act.as_ptr(),
                    &mlp.down_proj,
                    d_local_out.as_mut_ptr(),
                )?;
            }
            self.arena.restore(mlp_mark);
            if prof_prefill {
                self.stage_profiler.end_stage_on_stream(PrefillStageKind::MoeOrMlp, Some(&self.stream));
                self.stage_profiler.start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            }

            // AllReduce + Residual Add + Next Layer Input RMSNorm (or Final RMSNorm on layer 63).
            let next_norm_ptr = if layer_idx + 1 < num_layers {
                self.layers[layer_idx + 1].input_layernorm.as_ptr()
            } else {
                self.final_norm.as_ptr()
            };
            self.tp_allreduce_add_rmsnorm(
                d_local_out.as_ptr(),
                d_residual.as_mut_ptr(),
                next_norm_ptr,
                d_normed.as_mut_ptr(),
                total_tokens,
                h,
                view.in_cuda_graph,
            )?;
            if prof_prefill {
                self.stage_profiler.end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            }
            normed_int8_ready = false;

            // Capture DSpark-7 5-layer auxiliary hidden states `[T, 5, H]` at [5, 19, 33, 47, 61].
            if !view.d_dspark_aux.is_null()
                && dspark_tap_idx < QWEN38_AUX_TARGET_LAYERS.len()
                && layer_idx == QWEN38_AUX_TARGET_LAYERS[dspark_tap_idx] as usize
            {
                self.aot.copy_strided_rows_fp16(
                    d_residual.as_ptr(),
                    view.d_dspark_aux,
                    total_tokens as i64,
                    h as i32,
                    (5 * h) as i32,
                    (dspark_tap_idx * h) as i32,
                    self.stream.raw(),
                )?;
                dspark_tap_idx += 1;
            }
        }

        // Capture last-layer post-final-norm hidden `[T, H]` for MTP3/4.
        if !view.d_mtp_hidden.is_null() {
            self.runtime.memcpy_d2d_async(
                view.d_mtp_hidden,
                d_normed.as_ptr(),
                total_tokens * h * 2,
                &self.stream,
            )?;
        }

        // 2. Vocab-Parallel `lm_head` + GPU argmax / top-K / repetition penalty / optional LSE.
        if !view.compute_lm_head {
            if prof_prefill {
                let _ = self.stage_profiler.finish_step_on_stream(Some(&self.stream));
            }
            return Ok(());
        }
        if prof_prefill {
            self.stage_profiler.start_stage_on_stream(PrefillStageKind::LmHead, Some(&self.stream));
        }
        let lm_mark = self.arena.checkpoint();
        let (lm_in_ptr, lm_rows) = if view.lm_head_all_rows {
            (d_normed.as_ptr(), total_tokens)
        } else {
            let em = eager.expect("eager meta required for last-token lm_head gather");
            let d_last = self.arena.alloc(num_seqs * h * 2)?;
            for s in 0..num_seqs {
                let last_idx = (em.h_cu_seqlens[s + 1] - 1).max(0) as usize;
                self.runtime.memcpy_d2d_async(
                    (d_last.as_mut_ptr() as *mut u8).add(s * h * 2) as *mut c_void,
                    (d_normed.as_ptr() as *const u8).add(last_idx * h * 2) as *const c_void,
                    h * 2,
                    &self.stream,
                )?;
            }
            (d_last.as_ptr(), num_seqs)
        };

        let d_logits = self.arena.alloc(lm_rows * self.vocab_local * 2)?;
        q38_dispatch_linear(
            &self.runtime,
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
            h,
            lm_in_ptr,
            &self.lm_head_tp,
            d_logits.as_mut_ptr(),
        )?;

        // Apply per-step GrammarMaskHook bitmask to local FP16 logits prior to argmax/top-K/LSE.
        if !view.in_cuda_graph {
            if let Some(ref hook) = self.grammar_mask_hook {
                if hook.has_any_mask() {
                    let row_bytes = self.vocab_local * 2;
                    let mut h_row = vec![0u16; self.vocab_local];
                    let mut synced = false;
                    for r in 0..lm_rows {
                        let s_idx = if view.lm_head_all_rows {
                            if let Some(em) = eager {
                                (0..num_seqs)
                                    .rev()
                                    .find(|&s| (em.h_cu_seqlens[s] as usize) <= r)
                                    .unwrap_or(0)
                            } else {
                                r.min(num_seqs.saturating_sub(1))
                            }
                        } else {
                            r.min(num_seqs.saturating_sub(1))
                        };
                        if hook.slot_mask(s_idx).is_some() {
                            if !synced {
                                self.stream.synchronize()?;
                                synced = true;
                            }
                            let row_dev = (d_logits.as_mut_ptr() as *mut u8).add(r * row_bytes);
                            self.runtime.memcpy_d2h_async(
                                bytemuck::cast_slice_mut(&mut h_row),
                                row_dev as *const c_void,
                                &self.stream,
                            )?;
                            self.stream.synchronize()?;
                            q38_apply_grammar_mask_f16_shard(
                                hook,
                                s_idx,
                                self.vocab_offset,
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

        if !view.d_penalty_token_ids.is_null() && view.max_penalty_len > 0 {
            self.aot.apply_rep_penalty_and_sample_fp16(
                d_logits.as_mut_ptr(),
                view.d_penalty_token_ids,
                view.d_penalty_lens,
                view.d_rep_penalties,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                view.d_out_ids,
                view.d_out_vals,
                view.d_out_topk_ids,
                view.d_out_topk_vals,
                lm_rows as i32,
                self.vocab_local as i32,
                self.vocab_offset as i32,
                view.max_penalty_len,
                if view.use_topk_extract {
                    view.extract_k as i32
                } else {
                    0
                },
                self.stream.raw(),
            )?;
        } else if view.use_topk_extract {
            launch_gpu_vocab_topk(
                &self.aot,
                &self.stream,
                d_logits.as_ptr(),
                view.d_out_topk_ids,
                view.d_out_topk_vals,
                lm_rows,
                self.vocab_local,
                self.vocab_offset,
                view.extract_k,
            )?;
        } else {
            launch_gpu_vocab_argmax(
                &self.aot,
                &self.stream,
                d_logits.as_ptr(),
                view.d_out_ids,
                view.d_out_vals,
                lm_rows,
                self.vocab_local,
                self.vocab_offset,
            )?;
        }

        if view.compute_lse && !view.d_lse_max.is_null() && !view.d_lse_sum_exp.is_null() {
            launch_gpu_vocab_row_lse(
                &self.aot,
                &self.stream,
                d_logits.as_ptr(),
                view.d_lse_max,
                view.d_lse_sum_exp,
                lm_rows,
                self.vocab_local,
            )?;
        }
        self.arena.restore(lm_mark);
        if prof_prefill {
            self.stage_profiler.end_stage_on_stream(PrefillStageKind::LmHead, Some(&self.stream));
            let _ = self.stage_profiler.finish_step_on_stream(Some(&self.stream));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finalize_and_propose(
        &mut self,
        plan: &StepPlan,
        state_indices: &[usize],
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
        d_dspark_aux: *const c_void,
        d_mtp_hidden: *const c_void,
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
                                v > f32::NEG_INFINITY && hook.is_token_allowed(s_idx, id as usize)
                            })
                            .map(|(&id, _)| id)
                            .unwrap_or_else(|| {
                                let fallback = m_ids.get(base).copied().unwrap_or(0);
                                q38_enforce_grammar_token(
                                    hook,
                                    s_idx,
                                    fallback,
                                    self.vocab_size as u32,
                                )
                            })
                    } else {
                        m_ids.get(base).copied().unwrap_or(0)
                    };
                    toks.push(tok);
                } else {
                    let seed = sp.seed.unwrap_or(
                        plan.step_id ^ ((plan.sequences[s_idx].seq_id) << 16) ^ (r as u64),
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
            let winners = self
                .tp_sync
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
            let slot = state_indices[s_idx];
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
                    *first = q38_enforce_grammar_token(hook, s_idx, *first, self.vocab_size as u32);
                }
                let (emitted, acc, bonus, commit_idx) =
                    q38_verify_draft_rows(&seq_preds, &seq.draft_tokens);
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
                        lps.push(q38_build_token_logprob_entry(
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
                next_positions.push(start_positions[s_idx] + (acc as u32) + 1);
                committed_counts.push(acc + 1);
            } else {
                let row = if lm_head_all_rows {
                    (row_offsets[s_idx] + seq.token_ids.len().saturating_sub(1))
                        .min(row_tokens.len().saturating_sub(1))
                } else {
                    s_idx.min(row_tokens.len().saturating_sub(1))
                };
                let mut tok = row_tokens[row];
                if let Some(ref hook) = self.grammar_mask_hook {
                    tok = q38_enforce_grammar_token(hook, s_idx, tok, self.vocab_size as u32);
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
                    emitted_logprobs.push(vec![q38_build_token_logprob_entry(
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
                next_positions.push(seq.context_len);
                committed_counts.push(seq.token_ids.len());
            }
        }

        // Propose next step's speculative draft tokens (`DSpark-7` or `MTP3/4`) on GPU.
        let mut next_drafts = if self.spec_drafter.is_active() {
            self.arena.reset();
            let cublas_arc = Arc::clone(&self.cublas);
            let cublas = cublas_arc
                .lock()
                .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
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
                lm_head_tp: self.lm_head_tp.raw_fp16_ptr(),
                lm_head_int8: self.lm_head_tp.as_shared_lm_head_int8(),
                vocab_size: self.vocab_size as u32,
                arena: &mut self.arena,
            };
            let slots_u32: Vec<u32> = state_indices.iter().map(|&s| s as u32).collect();
            let batch_tokens: Vec<u32> = plan
                .sequences
                .iter()
                .flat_map(|s| s.token_ids.iter().copied())
                .collect();
            self.spec_drafter.propose_after_step_with_tokens(
                &mut refs,
                &slots_u32,
                &bonus_tokens,
                &next_positions,
                row_offsets,
                &committed_counts,
                d_dspark_aux,
                d_mtp_hidden,
                Some(&batch_tokens),
            )?
        } else {
            vec![Vec::new(); num_seqs]
        };
        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            if seq.is_prefill && !seq.is_final_prefill_chunk {
                if let Some(d) = next_drafts.get_mut(s_idx) {
                    d.clear();
                }
            }
        }

        Ok(ForwardOutput {
            next_token_ids,
            target_probs: Vec::new(),
            aux_hidden_layer_ids: if self.spec_drafter.needs_dspark_aux() {
                QWEN38_AUX_TARGET_LAYERS.to_vec()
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

impl ModelForward for Qwen38FullGpuRunner {
    fn geometry(&self) -> &ModelGeometry {
        &self.geom
    }

    fn take_prefill_stage_timings(&mut self) -> Option<PrefillStageSnapshot> {
        self.stage_profiler.take_last_snapshot()
    }

    fn execution_stream_raw(&self) -> Option<*mut c_void> {
        Some(self.stream.raw())
    }

    fn supports_decode_cuda_graph(&self) -> bool {
        crate::context::cuda_graph_enabled_for_config(&self.config)
    }

    fn warmup_for_cuda_graph(&mut self) -> Result<()> {
        self.warmup_for_cuda_graph_impl()
    }

    fn decode_graph_bucket_key(&self, plan: &StepPlan) -> Option<usize> {
        self.decode_graph_bucket_key_impl(plan)
    }

    fn prepare_decode_graph_inputs(&mut self, plan: &StepPlan) -> Result<()> {
        self.prepare_decode_graph_inputs_impl(plan)
    }

    fn run_decode_graph_body(&mut self, plan: &StepPlan) -> Result<()> {
        self.run_decode_graph_body_impl(plan)
    }

    fn finish_decode_graph_outputs(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        self.finish_decode_graph_outputs_impl(plan)
    }

    fn forward_step(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        if plan.sequences.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "Qwen38FullGpuRunner::forward_step called with zero sequences".to_string(),
            ));
        }
        self.runtime.set_device(self.device_id)?;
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

        let logical_page_size = q38_logical_page_size(self.dcp);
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

        let any_nonzero_mrope_delta = plan.sequences.iter().any(|s| s.mrope_position_delta != 0);
        let mut h_tok = Vec::with_capacity(total_tokens);
        let mut h_pos = Vec::with_capacity(total_tokens);
        let mut h_rope_pos = if any_nonzero_mrope_delta {
            Vec::with_capacity(total_tokens)
        } else {
            Vec::new()
        };
        let mut h_sm = Vec::with_capacity(total_tokens);
        let mut h_cu = Vec::with_capacity(num_seqs + 1);
        let mut h_st = Vec::with_capacity(num_seqs);
        let mut h_prev = Vec::with_capacity(num_seqs);
        let mut h_t2r = Vec::with_capacity(total_tokens);
        let mut h_vis = Vec::with_capacity(total_tokens);
        let mut h_seq_kv = Vec::with_capacity(num_seqs);
        let mut h_bt = vec![-1i32; self.max_seq_slots * table_width];
        let mut state_indices = Vec::with_capacity(num_seqs);
        let mut row_offsets = Vec::with_capacity(num_seqs);
        let mut start_positions = Vec::with_capacity(num_seqs);
        let mut h_mid_ckpt_rel = vec![-1i32; num_seqs];
        let mut h_mid_ckpt_slots = vec![-1i32; num_seqs];
        let mut boundary_saves: Vec<(usize, usize, i32)> = Vec::new();
        let mut mid_commits: Vec<(usize, i32)> = Vec::new();

        h_cu.push(0i32);
        let mut max_global_vis = 1usize;
        let mut max_seq_tokens = 1usize;

        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let slot = if seq.gdn_state_slot >= 0 {
                (seq.gdn_state_slot as usize) % self.max_seq_slots
            } else {
                s_idx % self.max_seq_slots
            };
            let slen = seq.token_ids.len();
            let start_pos = seq.context_len.saturating_sub(slen as u32);

            let mut restored_state = false;
            // Drift D4: Preserve V5 SSD restored GDN state when resuming at `start_pos > 0`.
            if start_pos > 0 && self.ssd_restored_slots[slot] {
                self.ssd_restored_slots[slot] = false;
                self.clear_non_ckpt_slot_state(slot, seq.seq_id);
                restored_state = true;
            }
            if !restored_state {
                let has_pool3_at_start = seq.ckpt_slot >= 0
                    && self
                        .pool3_bank
                        .has_committed(seq.ckpt_slot as usize, start_pos as i32);
                if q38_should_restore_pool3_in_forward_step(
                    self.slot_owner[slot],
                    seq.seq_id,
                    start_pos,
                    seq.ckpt_slot,
                    seq.ckpt_offset,
                    has_pool3_at_start,
                ) {
                    restored_state = self.restore_pool3_checkpoint(slot, seq.ckpt_slot as usize)?;
                    if restored_state {
                        self.clear_non_ckpt_slot_state(slot, seq.seq_id);
                    }
                }
            }
            if !restored_state && (self.slot_owner[slot] != Some(seq.seq_id) || start_pos == 0) {
                self.reset_slot_state(slot, seq.seq_id)?;
            }
            // PR #53: Re-hydrate cached prefix repetition-penalty history into `seq_seen_tokens`
            // on prefix-hit resumption so repetition_penalty matches uncached cold prefill.
            if !seq.penalty_prefix.is_empty() && self.seq_seen_tokens[slot].is_empty() {
                for &ptok in &seq.penalty_prefix {
                    self.seq_seen_tokens[slot].insert(ptok);
                }
            }

            if seq.ckpt_slot >= 0 && seq.ckpt_offset > 0 {
                let cslot = seq.ckpt_slot as usize;
                let end_i = seq.context_len as i32;
                let start_i = start_pos as i32;
                if seq.ckpt_offset == end_i {
                    boundary_saves.push((slot, cslot, end_i));
                } else if seq.ckpt_offset > start_i && seq.ckpt_offset < end_i {
                    self.pool3_bank
                        .ensure_slot(&self.runtime, &self.stream, cslot)?;
                    h_mid_ckpt_rel[s_idx] = seq.ckpt_offset - start_i;
                    h_mid_ckpt_slots[s_idx] = seq.ckpt_slot;
                    mid_commits.push((cslot, seq.ckpt_offset));
                }
            }

            h_st.push(slot as i32);
            h_prev.push(seq.prev_accepted_slot_idx as i32);
            h_seq_kv.push(seq.context_len as i32);
            state_indices.push(slot);
            row_offsets.push(h_tok.len());
            start_positions.push(start_pos);
            max_seq_tokens = max_seq_tokens.max(slen);

            for (j, &tok) in seq.token_ids.iter().enumerate() {
                let pos = (start_pos + j as u32) as i32;
                let g_slot = seq.slot_mapping.get(j).copied().unwrap_or_else(|| {
                    let u_pos = pos.max(0) as usize;
                    let blk = u_pos / QWEN38_PAGE_SIZE;
                    let off = u_pos % QWEN38_PAGE_SIZE;
                    match seq.block_table.get(blk).copied() {
                        Some(phys) if phys >= 0 => {
                            (phys as i64) * (QWEN38_PAGE_SIZE as i64) + (off as i64)
                        }
                        _ => pos as i64,
                    }
                });
                let dcp_slot =
                    compute_q38_dcp_slot(self.dcp, self.dcp_rank, &seq.block_table, pos, g_slot);
                h_tok.push(tok as i32);
                h_pos.push(pos);
                if any_nonzero_mrope_delta {
                    h_rope_pos.push(crate::rope_pos_with_delta(pos, seq.mrope_position_delta));
                }
                h_sm.push(dcp_slot);
                h_t2r.push(slot as i32);
                let local_vis = compute_q38_dcp_local_vis_len(pos, self.dcp, self.dcp_rank);
                h_vis.push(local_vis);
                max_global_vis = max_global_vis.max((pos + 1).max(1) as usize);
                if seq.is_prefill || j == 0 {
                    self.seq_seen_tokens[slot].insert(tok);
                }
            }
            let row_off = slot * table_width;
            for (bi, &bid) in seq.block_table.iter().enumerate().take(table_width) {
                h_bt[row_off + bi] = bid;
            }
            h_cu.push(h_tok.len() as i32);
        }
        let max_vis = max_global_vis.div_ceil(self.dcp).max(1) as i32;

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
                            (s.sampling.top_k as usize).clamp(32, 256)
                        } else {
                            Q38_STOCHASTIC_EXTRACT_K
                        }
                    })
                    .max()
                    .unwrap_or(Q38_STOCHASTIC_EXTRACT_K)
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
            k.clamp(1, 256).min(self.vocab_local)
        };

        let d_tok = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_pos = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_rope_pos = if any_nonzero_mrope_delta {
            Some(self.arena.alloc_typed::<i32>(total_tokens)?)
        } else {
            None
        };
        let d_sm = self.arena.alloc_typed::<i64>(total_tokens)?;
        let d_cu = self.arena.alloc_typed::<i32>(num_seqs + 1)?;
        let d_st = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_prev = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_t2r = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_vis = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_seq_kv = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_bt = self.arena.alloc_typed::<i32>(self.max_seq_slots * table_width)?;

        let d_out_ids = self.arena.alloc_typed::<i32>(lm_rows.max(1))?;
        let d_out_vals = self.arena.alloc_typed::<f32>(lm_rows.max(1))?;
        let d_out_tk_ids = if use_topk_extract && any_final {
            Some(self.arena.alloc_typed::<i32>(lm_rows * extract_k)?)
        } else {
            None
        };
        let d_out_tk_vals = if use_topk_extract && any_final {
            Some(self.arena.alloc_typed::<f32>(lm_rows * extract_k)?)
        } else {
            None
        };
        let d_lse_max = if compute_lse {
            Some(self.arena.alloc_typed::<f32>(lm_rows.max(1))?)
        } else {
            None
        };
        let d_lse_sum = if compute_lse {
            Some(self.arena.alloc_typed::<f32>(lm_rows.max(1))?)
        } else {
            None
        };

        // Drift D1 LIVE BUG FIX: deterministic most-recent-first `BoundedPenaltyTracker`
        // (ZERO unordered `HashSet` iteration -> bit-identical across all TP ranks past 1024 tokens!).
        let (d_pen_ids_ptr, d_pen_lens_ptr, d_pen_rps_ptr, max_pen_len) =
            if !all_greedy && has_rep_penalty && any_final {
                let mut pen_lens = vec![0i32; lm_rows];
                let mut pen_rps = vec![1.0f32; lm_rows];
                let mut pen_ids = vec![0i32; lm_rows * Q38_MAX_GPU_PENALTY_LEN];
                let mut seen_scratch = [0i32; Q38_MAX_GPU_PENALTY_LEN];
                for (s_idx, seq) in plan.sequences.iter().enumerate() {
                    let slot = state_indices[s_idx];
                    let rp = seq.sampling.repetition_penalty;
                    let seen_n = if (rp - 1.0).abs() > 1e-5 {
                        self.seq_seen_tokens[slot].write_recent_tokens_i32(&mut seen_scratch)
                    } else {
                        0usize
                    };
                    let rows_for_seq = if lm_head_all_rows {
                        row_offsets[s_idx]..row_offsets[s_idx] + seq.token_ids.len()
                    } else {
                        s_idx..s_idx + 1
                    };
                    for r in rows_for_seq {
                        pen_rps[r] = rp;
                        pen_lens[r] = seen_n as i32;
                        if seen_n > 0 {
                            let dst = r * Q38_MAX_GPU_PENALTY_LEN;
                            pen_ids[dst..dst + seen_n].copy_from_slice(&seen_scratch[..seen_n]);
                        }
                    }
                }
                let dp_ids = self.arena.alloc_typed::<i32>(lm_rows * Q38_MAX_GPU_PENALTY_LEN)?;
                let dp_lens = self.arena.alloc_typed::<i32>(lm_rows)?;
                let dp_rps = self.arena.alloc_typed::<f32>(lm_rows)?;
                unsafe {
                    self.runtime.memcpy_h2d_async(
                        dp_ids.as_mut_ptr(),
                        bytemuck::cast_slice(&pen_ids),
                        &self.stream,
                    )?;
                    self.runtime.memcpy_h2d_async(
                        dp_lens.as_mut_ptr(),
                        bytemuck::cast_slice(&pen_lens),
                        &self.stream,
                    )?;
                    self.runtime.memcpy_h2d_async(
                        dp_rps.as_mut_ptr(),
                        bytemuck::cast_slice(&pen_rps),
                        &self.stream,
                    )?;
                }
                (
                    dp_ids.as_ptr() as *const i32,
                    dp_lens.as_ptr() as *const i32,
                    dp_rps.as_ptr() as *const f32,
                    Q38_MAX_GPU_PENALTY_LEN as i32,
                )
            } else {
                (std::ptr::null(), std::ptr::null(), std::ptr::null(), 0)
            };

        self.ensure_eager_aux_capacity(total_tokens)?;
        let d_dspark_aux_mut: *mut c_void = if !self.spec_drafter.needs_dspark_aux() {
            std::ptr::null_mut()
        } else if let Some(ref b) = self.eager_dspark_aux {
            b.raw_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        let d_mtp_hidden_mut: *mut c_void = if !self.spec_drafter.needs_mtp_hidden() {
            std::ptr::null_mut()
        } else if let Some(ref b) = self.eager_mtp_hidden {
            b.raw_mut_ptr()
        } else {
            std::ptr::null_mut()
        };

        let h_mrope_base_pos = if any_nonzero_mrope_delta {
            &h_rope_pos
        } else {
            &h_pos
        };
        let (d_mrope_pos_3d_ptr, d_mrope_cos_sin_ptr) =
            if let Some(flat_3d) =
                q38_build_step_mrope_3d_positions(plan, h_mrope_base_pos, &row_offsets)?
            {
                let max_p = flat_3d.iter().copied().max().unwrap_or(0).max(0) as usize + 1;
                let cache_ptr = self.ensure_mrope_cos_sin_cache(max_p)?;
                let d_m = self.arena.alloc_typed::<i32>(flat_3d.len())?;
                unsafe {
                    self.runtime.memcpy_h2d_async(
                        d_m.as_mut_ptr(),
                        bytemuck::cast_slice(&flat_3d),
                        &self.stream,
                    )?;
                }
                (d_m.as_ptr() as *const i32, cache_ptr)
            } else {
                (std::ptr::null(), std::ptr::null())
            };

        // Pack & upload step metadata via shared lockstep-grown `EagerPinnedStaging` (Drift D7).
        let b_tok = total_tokens * 4;
        let b_pos = total_tokens * 4;
        let b_rope_pos = if any_nonzero_mrope_delta {
            total_tokens * 4
        } else {
            0
        };
        let b_sm = total_tokens * 8;
        let b_cu = (num_seqs + 1) * 4;
        let b_st = num_seqs * 4;
        let b_prev = num_seqs * 4;
        let b_t2r = total_tokens * 4;
        let b_vis = total_tokens * 4;
        let b_seq_kv = num_seqs * 4;
        let b_bt = self.max_seq_slots * table_width * 4;
        let align8 = |x: usize| (x + 7) & !7;
        let mut off = 0usize;
        let o_tok = off;
        off = align8(off + b_tok);
        let o_pos = off;
        off = align8(off + b_pos);
        let o_rope_pos = off;
        off = align8(off + b_rope_pos);
        let o_sm = off;
        off = align8(off + b_sm);
        let o_cu = off;
        off = align8(off + b_cu);
        let o_st = off;
        off = align8(off + b_st);
        let o_prev = off;
        off = align8(off + b_prev);
        let o_t2r = off;
        off = align8(off + b_t2r);
        let o_vis = off;
        off = align8(off + b_vis);
        let o_seq_kv = off;
        off = align8(off + b_seq_kv);
        let o_bt = off;
        off = align8(off + b_bt);

        self.eager_pins.ensure_meta_cap(
            &self.runtime,
            Some(&self.tp_sync),
            self.rank,
            self.tp,
            off,
        )?;
        {
            let m = self.eager_pins.meta_buf.as_mut_slice();
            m[o_tok..o_tok + b_tok].copy_from_slice(bytemuck::cast_slice(&h_tok));
            m[o_pos..o_pos + b_pos].copy_from_slice(bytemuck::cast_slice(&h_pos));
            if b_rope_pos > 0 {
                m[o_rope_pos..o_rope_pos + b_rope_pos]
                    .copy_from_slice(bytemuck::cast_slice(&h_rope_pos));
            }
            m[o_sm..o_sm + b_sm].copy_from_slice(bytemuck::cast_slice(&h_sm));
            m[o_cu..o_cu + b_cu].copy_from_slice(bytemuck::cast_slice(&h_cu));
            m[o_st..o_st + b_st].copy_from_slice(bytemuck::cast_slice(&h_st));
            m[o_prev..o_prev + b_prev].copy_from_slice(bytemuck::cast_slice(&h_prev));
            m[o_t2r..o_t2r + b_t2r].copy_from_slice(bytemuck::cast_slice(&h_t2r));
            m[o_vis..o_vis + b_vis].copy_from_slice(bytemuck::cast_slice(&h_vis));
            m[o_seq_kv..o_seq_kv + b_seq_kv].copy_from_slice(bytemuck::cast_slice(&h_seq_kv));
            m[o_bt..o_bt + b_bt].copy_from_slice(bytemuck::cast_slice(&h_bt));
        }
        unsafe {
            let m = self.eager_pins.meta_buf.as_slice();
            self.runtime
                .memcpy_h2d_async(d_tok.as_mut_ptr(), &m[o_tok..o_tok + b_tok], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_pos.as_mut_ptr(), &m[o_pos..o_pos + b_pos], &self.stream)?;
            if let Some(ref d_rp) = d_rope_pos {
                self.runtime.memcpy_h2d_async(
                    d_rp.as_mut_ptr(),
                    &m[o_rope_pos..o_rope_pos + b_rope_pos],
                    &self.stream,
                )?;
            }
            self.runtime
                .memcpy_h2d_async(d_sm.as_mut_ptr(), &m[o_sm..o_sm + b_sm], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_cu.as_mut_ptr(), &m[o_cu..o_cu + b_cu], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_st.as_mut_ptr(), &m[o_st..o_st + b_st], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_prev.as_mut_ptr(), &m[o_prev..o_prev + b_prev], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_t2r.as_mut_ptr(), &m[o_t2r..o_t2r + b_t2r], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_vis.as_mut_ptr(), &m[o_vis..o_vis + b_vis], &self.stream)?;
            self.runtime.memcpy_h2d_async(
                d_seq_kv.as_mut_ptr(),
                &m[o_seq_kv..o_seq_kv + b_seq_kv],
                &self.stream,
            )?;
            self.runtime
                .memcpy_h2d_async(d_bt.as_mut_ptr(), &m[o_bt..o_bt + b_bt], &self.stream)?;
        }

        let d_rope_pos_ptr = d_rope_pos
            .as_ref()
            .map(|b| b.as_ptr() as *const i32)
            .unwrap_or(d_pos.as_ptr() as *const i32);

        let view = Q38StepView {
            total_tokens,
            num_seqs,
            max_seq_tokens,
            table_width,
            max_vis,
            is_all_single_token,
            is_spec_verify,
            has_prefill,
            in_cuda_graph: false,
            compute_lm_head: any_final,
            lm_head_all_rows,
            use_topk_extract,
            compute_lse,
            extract_k,
            d_token_ids: d_tok.as_ptr() as *const i32,
            d_positions: d_pos.as_ptr() as *const i32,
            d_rope_positions: d_rope_pos_ptr,
            d_slot_mapping: d_sm.as_ptr() as *const i64,
            d_cu_seqlens: d_cu.as_ptr() as *const i32,
            d_state_indices: d_st.as_ptr() as *const i32,
            d_prev_accepted_slots: d_prev.as_ptr() as *const i32,
            d_token_to_req: d_t2r.as_ptr() as *const i32,
            d_token_vis_lens: d_vis.as_ptr() as *const i32,
            d_seq_lens_kv: d_seq_kv.as_ptr() as *const i32,
            d_block_table: d_bt.as_ptr() as *const i32,
            d_dspark_aux: d_dspark_aux_mut,
            d_mtp_hidden: d_mtp_hidden_mut,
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
            d_lse_max: d_lse_max
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut f32)
                .unwrap_or(std::ptr::null_mut()),
            d_lse_sum_exp: d_lse_sum
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut f32)
                .unwrap_or(std::ptr::null_mut()),
            d_penalty_token_ids: d_pen_ids_ptr,
            d_penalty_lens: d_pen_lens_ptr,
            d_rep_penalties: d_pen_rps_ptr,
            max_penalty_len: max_pen_len,
            d_mrope_pos_3d: d_mrope_pos_3d_ptr,
            d_mrope_cos_sin: d_mrope_cos_sin_ptr,
        };
        let eager_meta = Q38EagerMeta {
            plan,
            h_cu_seqlens: &h_cu,
            h_state_indices: &h_st,
            h_prev_accepted_slots: &h_prev,
            h_token_vis_lens: &h_vis,
            h_token_to_req: &h_t2r,
            h_mid_ckpt_rel_offsets: &h_mid_ckpt_rel,
            h_mid_ckpt_slots: &h_mid_ckpt_slots,
        };

        {
            let cublas_arc = Arc::clone(&self.cublas);
            let cublas = cublas_arc
                .lock()
                .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
            unsafe {
                self.run_transformer_gpu(&cublas, &view, Some(&eager_meta))?;
            }
        }

        // Commit mid-chunk and boundary Pool3 GDN checkpoints before `!any_final` early return.
        for &(cslot, off) in &mid_commits {
            self.pool3_bank.mark_committed(cslot, off);
        }
        for &(slot, cslot, off) in &boundary_saves {
            self.save_pool3_checkpoint(slot, cslot, off)?;
        }

        if !any_final {
            let d_ctx_ptr = if self.spec_drafter.needs_dspark_aux() {
                d_dspark_aux_mut as *const c_void
            } else if self.spec_drafter.needs_mtp_hidden() {
                d_mtp_hidden_mut as *const c_void
            } else {
                std::ptr::null()
            };
            if self.spec_drafter.is_active() && !d_ctx_ptr.is_null() {
                self.stream.synchronize()?;
                self.arena.reset();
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
                    lm_head_tp: self.lm_head_tp.raw_fp16_ptr(),
                    lm_head_int8: self.lm_head_tp.as_shared_lm_head_int8(),
                    vocab_size: self.vocab_size as u32,
                    arena: &mut self.arena,
                };
                let p_slots: Vec<u32> = state_indices.iter().map(|&s| s as u32).collect();
                let p_counts: Vec<u32> =
                    plan.sequences.iter().map(|s| s.token_ids.len() as u32).collect();
                let p_tokens: Vec<u32> = plan
                    .sequences
                    .iter()
                    .flat_map(|s| s.token_ids.iter().copied())
                    .collect();
                self.spec_drafter.on_prefill_context_with_tokens(
                    &mut refs,
                    &p_slots,
                    &start_positions,
                    &p_counts,
                    d_ctx_ptr,
                    Some(&p_tokens),
                )?;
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

        let mut h_ids = vec![0i32; lm_rows];
        let mut h_vals = vec![0.0f32; lm_rows];
        let mut h_tk_ids = vec![0i32; if use_topk_extract { lm_rows * extract_k } else { 0 }];
        let mut h_tk_vals = vec![0.0f32; if use_topk_extract { lm_rows * extract_k } else { 0 }];
        let mut h_lse_max = vec![0.0f32; if compute_lse { lm_rows } else { 0 }];
        let mut h_lse_sum = vec![0.0f32; if compute_lse { lm_rows } else { 0 }];

        unsafe {
            if use_topk_extract {
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_tk_ids),
                    d_out_tk_ids.as_ref().unwrap().as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_tk_vals),
                    d_out_tk_vals.as_ref().unwrap().as_ptr(),
                    &self.stream,
                )?;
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
            if compute_lse {
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_lse_max),
                    d_lse_max.as_ref().unwrap().as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_lse_sum),
                    d_lse_sum.as_ref().unwrap().as_ptr(),
                    &self.stream,
                )?;
            }
        }
        self.stream.synchronize()?;
        self.arena.reset();

        let d_aux = d_dspark_aux_mut as *const c_void;
        let d_mtp = d_mtp_hidden_mut as *const c_void;

        self.finalize_and_propose(
            plan,
            &state_indices,
            &row_offsets,
            &start_positions,
            lm_rows,
            lm_head_all_rows,
            use_topk_extract,
            extract_k,
            &h_ids,
            &h_vals,
            &h_tk_ids,
            &h_tk_vals,
            &h_lse_max,
            &h_lse_sum,
            d_aux,
            d_mtp,
        )
    }

    fn execute_pool3_ops(&mut self, ops: &[Pool3OpKind]) -> Result<usize> {
        let mut count = 0usize;
        for op in ops {
            match op {
                Pool3OpKind::Save {
                    ckpt_slot,
                    block_hash,
                    ..
                } => {
                    if *ckpt_slot >= 0 {
                        self.pool3_bank
                            .register_slot_hash(*ckpt_slot as usize, *block_hash);
                        count += 1;
                    }
                }
                Pool3OpKind::Restore {
                    seq_id,
                    gdn_state_slot,
                    ple_state_slot: _,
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
                            *from_host_payload,
                            exp_off,
                        )? {
                            if *gdn_state_slot >= 0 {
                                let slot = (*gdn_state_slot as usize) % self.max_seq_slots;
                                self.clear_non_ckpt_slot_state(slot, *seq_id);
                            }
                            count += 1;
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
                            count += 1;
                        }
                    }
                }
            }
        }
        Ok(count)
    }

    fn execute_kv_block_dma(&mut self, ops: &[KvBlockDmaOp]) -> Result<Vec<usize>> {
        if ops.is_empty() {
            return Ok(Vec::new());
        }
        self.runtime.set_device(self.device_id)?;
        let kv_row_bytes: usize = match self.kv_dtype {
            KvCacheDType::Fp16 => self.meta.head_dim * 2,
            KvCacheDType::Fp8 => self.meta.head_dim,
            KvCacheDType::Nvfp4 => 144,
        };
        let one_kv_block = QWEN38_PAGE_SIZE * self.attn_kv_heads * kv_row_bytes;
        let payload_per_rank = Qwen38FullGpuRunner::kv_block_payload_bytes_per_rank(self);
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
                    "Qwen38 KvBlockDmaOp gpu_block_id={bid} >= num_kv_blocks={}",
                    self.num_kv_blocks
                )));
            }
            let rank_base = compute_rank_kv_dma_offset(self.rank, payload_per_rank, op.byte_len)?;

            let mut host_off = 0usize;
            unsafe {
                for pool in &self.kv_pools {
                    let k_dev = (pool.k_cache.as_ptr() as *const u8).add(bid * one_kv_block);
                    let v_dev = (pool.v_cache.as_ptr() as *const u8).add(bid * one_kv_block);
                    match op.direction {
                        KvDmaDirection::GpuToCpu => {
                            let h_k = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_d2h_async(h_k, k_dev as *const c_void, &self.stream)?;
                            host_off += one_kv_block;
                            let h_v = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_d2h_async(h_v, v_dev as *const c_void, &self.stream)?;
                            host_off += one_kv_block;
                        }
                        KvDmaDirection::CpuToGpu => {
                            let h_k = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_h2d_async(k_dev as *mut c_void, h_k, &self.stream)?;
                            host_off += one_kv_block;
                            let h_v = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_h2d_async(v_dev as *mut c_void, h_v, &self.stream)?;
                            host_off += one_kv_block;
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
        Qwen38FullGpuRunner::kv_block_payload_bytes_per_rank(self)
    }

    fn set_grammar_mask_hook(&mut self, hook: Option<&GrammarMaskHook>) -> Result<()> {
        self.grammar_mask_hook = hook.filter(|h| h.has_any_mask()).cloned();
        Ok(())
    }

    fn pack_cache_status(&self) -> Option<PackCacheStatus> {
        Some(self.pack_cache_status.clone())
    }

    fn attach_shared_ssd_v5(
        &mut self,
        shared: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<()> {
        self.attach_shared_ssd_v5_impl(shared)
    }

    fn export_ssd_v5_checkpoint(
        &mut self,
        identity_key: &str,
        checkpoint_key: &str,
        token_len: u32,
        is_on_grid: bool,
        block_ids: &[i32],
        state_slot: i32,
        swa_ring_slot: i32,
    ) -> Result<bool> {
        self.export_ssd_v5_checkpoint_impl(
            identity_key,
            checkpoint_key,
            token_len,
            is_on_grid,
            block_ids,
            state_slot,
            swa_ring_slot,
        )
    }

    fn restore_ssd_v5_checkpoint(
        &mut self,
        identity_key: &str,
        checkpoint_key: &str,
        token_len: u32,
        block_ids: &[i32],
        state_slot: i32,
        swa_ring_slot: i32,
    ) -> Result<u32> {
        self.restore_ssd_v5_checkpoint_impl(
            identity_key,
            checkpoint_key,
            token_len,
            block_ids,
            state_slot,
            swa_ring_slot,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_core::DebugEnvOverride;

    fn override_entry(env_var: &str, value: &str) -> DebugOverrides {
        DebugOverrides::from_entries(vec![DebugEnvOverride {
            env_var: env_var.to_string(),
            value: value.to_string(),
            category: "kernel_ab".to_string(),
            description_zh: String::new(),
        }])
    }

    #[test]
    fn q38_dense_int8_fused_policy_respects_precision_mode_and_overrides() {
        let none = DebugOverrides::default();
        assert!(!resolve_q38_dense_int8_fused_prefill(
            PrecisionMode::Fp16Quality,
            DenseQuantMode::Fp16,
            PrefillArDType::Fp16,
            &none,
        ));
        // Fp16Quality / DenseQuantMode::Fp16 stays 100% lossless even if override is set.
        let force_on = override_entry("SM75_DENSE_INT8_FUSED_PREFILL", "1");
        assert!(!resolve_q38_dense_int8_fused_prefill(
            PrecisionMode::Fp16Quality,
            DenseQuantMode::Fp16,
            PrefillArDType::Fp16,
            &force_on,
        ));
        // Int8Speed enables Pillar C-3 by default (even if Prefill AR is forced back to FP16).
        assert!(resolve_q38_dense_int8_fused_prefill(
            PrecisionMode::Int8Speed,
            DenseQuantMode::Int8Group128,
            PrefillArDType::Int8,
            &none,
        ));
        assert!(resolve_q38_dense_int8_fused_prefill(
            PrecisionMode::Int8Speed,
            DenseQuantMode::Int8Group128,
            PrefillArDType::Fp16,
            &none,
        ));
        // Custom with Int8Group128 + PrefillArDType::Int8 enables Pillar C-3; FP16 AR stays off unless overridden.
        assert!(resolve_q38_dense_int8_fused_prefill(
            PrecisionMode::Custom,
            DenseQuantMode::Int8Group128,
            PrefillArDType::Int8,
            &none,
        ));
        assert!(!resolve_q38_dense_int8_fused_prefill(
            PrecisionMode::Custom,
            DenseQuantMode::Int8Group128,
            PrefillArDType::Fp16,
            &none,
        ));
        assert!(resolve_q38_dense_int8_fused_prefill(
            PrecisionMode::Custom,
            DenseQuantMode::Int8Group128,
            PrefillArDType::Fp16,
            &force_on,
        ));
        // L2 A/B rollback via SM75_DENSE_INT8_FUSED_PREFILL=0 cleanly disables Pillar C-3.
        let force_off = override_entry("SM75_DENSE_INT8_FUSED_PREFILL", "0");
        assert!(!resolve_q38_dense_int8_fused_prefill(
            PrecisionMode::Int8Speed,
            DenseQuantMode::Int8Group128,
            PrefillArDType::Int8,
            &force_off,
        ));
    }

    #[test]
    fn q38_prefill_fast_paths_lock_qwen4_only_bits_false() {
        let off = build_q38_prefill_fast_paths(false);
        assert!(!off.prefill_ar_i8);
        assert!(!off.hc_int8_imma);
        assert!(!off.qsa_indexer_i8);
        assert!(!off.moe_fp16_prescaled);

        let on = build_q38_prefill_fast_paths(true);
        assert!(on.prefill_ar_i8);
        assert!(!on.hc_int8_imma);
        assert!(!on.qsa_indexer_i8);
        assert!(!on.moe_fp16_prescaled);
    }
}
