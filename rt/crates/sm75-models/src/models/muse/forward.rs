//! Native 52-layer SM75 `MuseGlimmerGpuRunner` forward execution engine:
//! - Prefill + 2-Microbatch Ping-Pong Prefill Overlap (via C-202 [`PrefillAr2MbBackend`] &
//!   legacy `HostPinnedAllReduceState`, Drift D11).
//! - Eager decode, SWA-2048 ring + 13L Global NoPE paged attention, and 4-in-1 fused P2P decode AR.
//! - **PR #23 Model Hooks**: `visit_swa_slot` + `ModelForward::transfer_swa_boundary` for
//!   generation-bound all-rank SWA-2048 ring snapshot save/restore (`cold_eq=True`) honoring
//!   typed `config.muse_radix_slots`.
//! - **Drift D2 Fix**: Strictly finite JSON-safe logprobs via
//!   `crate::common::sampling::build_token_logprob_entry_from_slice` + deterministic
//!   `BoundedPenaltyTracker`.
//! - **Drift D9 Fix**: Bounded `<= 32 MiB` vision scatter via `crate::common::vision_mrope` +
//!   Rank-0 Ephemeral ViT-G/14 backed by the 2 GiB content-hashed LRU `VisionEmbedCache`.
//! - **B7-N3 & B7-N7 Handoffs**: Owns [`MuseAdaptiveDraftController`] directly on the runner;
//!   exposes `allocated_swa_ckpt_slots(&self) -> u32` with zero global static device registry.

use crate::common::cache_state::{DFlash2DraftRingCheckpointStore, DFlash2DraftRingSnapshot};
use crate::common::comm::{
    init_c202_aot_symbols, submit_prefill_ar_2mb, wait_prefill_ar_2mb, PrefillAr2MbBackend,
    PrefillAr2MbTicket, UnifiedDcpStage,
};
use crate::common::gemm::{launch_nvfp4_linear, muse_humming_nvfp4_launch_policy};
use crate::common::graph_io::EagerPinnedStaging;
use crate::common::profiler::PrefillStageProfiler;
use crate::common::sampling::{
    apply_grammar_mask_f16_shard, build_token_logprob_entry_from_slice, enforce_grammar_token,
    launch_gpu_vocab_argmax, launch_gpu_vocab_topk, sample_from_candidates, verify_draft_rows,
    BoundedPenaltyTracker,
};
use crate::common::vision_mrope::{
    collect_vision_scatter_ops, scatter_vision_embeds_bounded, VisionEmbedCache,
};
use crate::common::weights::upload_f16;
use crate::context::{ModelExecutionContext, P2pScratchBuffers, TpSyncState};
use crate::models::muse::adaptive_spec::MuseAdaptiveDraftController;
use crate::models::muse::config::{
    build_muse_prefill_subchunks, compute_muse_max_prefill_chunk_tokens,
    compute_muse_multiseq_pingpong_split, compute_muse_prefill_pingpong_split,
    compute_muse_tp_shard_layout, env_muse_humming_force_stream_k, env_prefill_pingpong,
    env_profile_layers, muse_compute_rank_kv_dma_offset, muse_compute_uniform_verify_m,
    muse_fa2_verify_decode_splits_with_waves, muse_global_kv_row_bytes,
    muse_p2p_postnorm_flags, muse_pack_fa2_decode_splits, muse_softcap_f32,
    muse_verify_token_seq_len, resolve_muse_prefill_arena_bytes, resolve_muse_radix_slots,
    MuseRuntimeMeta, MuseTpShardLayout, MUSE_DEFAULT_PREFILL_CHUNK_TOKENS,
    MUSE_DFLASH2_TARGET_LAYERS, MUSE_EXACT_LM_HEAD_MAX_CHUNK_ROWS, MUSE_HIDDEN_SIZE,
    MUSE_LONG_CTX_SPLIT_THRESHOLD, MUSE_MAX_DECODE_GRAPH_TOKENS, MUSE_MAX_PENALTY_TOKENS,
    MUSE_MAX_POSITION_EMBEDDINGS, MUSE_MIN_KV_RESERVE_BYTES, MUSE_P2P_FUSED_MAX_ROWS,
    MUSE_PAGE_SIZE, MUSE_STOCHASTIC_EXTRACT_K,
};
use crate::models::muse::decode_graph::MuseDecodeGraphIO;
use crate::models::muse::pack::{
    build_muse_pack_spec, try_hydrate_muse_from_pack, try_write_muse_pack, MuseGlimmerPackMeta,
};
use crate::models::muse::ssd_v5::{
    muse_v5_export_request_id, MuseV5ExportOutcome, MuseV5SsdHandle, MuseV5SwaRingSnapshotMeta,
};
use crate::models::muse::weights::{
    load_muse_weights_from_safetensors, resolve_muse_swa_max_host_spill_slots, MuseEmbedTable,
    MuseGlobalKvLayer, MuseLayerWeights, MuseLinearWeight, MuseSwaCheckpointBank, MuseSwaRingPool,
    MuseVisionHolder,
};
use crate::spec::{
    MuseRollbackPlan, MuseSeqRollbackSpec, Qwen4DFlash2GpuDrafter, SharedTargetLmHead,
    SharedTargetNvfp4Embed, SpecRuntimeRefs,
};
use crate::ModelLoadTiming;
use sm75_aot_sys::types::sm75_fa2_d128_decode_scratch_bytes_56sm;
use sm75_aot_sys::{Sm75AotLibrary, SM75_ERR_UNSUPPORTED};
use sm75_core::metrics::{PrefillFastPathFlags, PrefillStageKind, PrefillStageSnapshot};
use sm75_core::{
    DecodedImage, DenseQuantMode, ForwardOutput, GrammarMaskHook, KvBlockDmaOp, KvCacheDType,
    KvDmaDirection, LmHeadQuantMode, ModelForward, ModelGeometry, PackCacheStatus, Pool3OpKind,
    Result, SequenceStep, Sm75Config, Sm75Error, SpecMode, StepPlan, TokenLogprobEntry,
    VisionBatch, VisionEncoder, DEFAULT_INT8_SQNR_MIN_DB, MAX_MUSE_SWA_RING_SLOTS,
    MUSE_SWA_RING_CAP,
};
use sm75_cuda::p2p::{
    has_c202_aot_symbols, has_cuda_memcpy_peer_async, has_pcie_switch_full_mesh,
    has_pcie_switch_pairs, probe_best_prefill_ar_route_policy,
    select_prefill_fp16_ar_route_with_policy,
    should_enable_c202_prefill_ar_v3, HostPinnedAllReduceState, P2pDmaMode, P2pTopologyMatrix,
    PrefillArRoute, PrefillArRoutePolicy, PrefillCollectiveRoute,
};
use sm75_cuda::{
    is_thread_local_capture_active, CublasHandle, CudaBackend, CudaRuntime, CudaStream,
    DeviceBuffer, NcclComm, StaticArena,
};
use sm75_kvcache::{
    compute_muse_swa_ckpt_gpu_slots_for_budget, V5DiskPrefixStore, V5WriteCoordinator,
};
use sm75_loader::{
    compute_model_pack_key, f16_bits_to_f32, host_malloc_trim, pack_async_commit_from_env,
    pack_cache_miss_status, CheckpointKind, PackCacheMode, RealCheckpointInspector,
};
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub(crate) struct MuseStepView {
    pub(crate) total_tokens: usize,
    pub(crate) num_seqs: usize,
    pub(crate) max_q_len: usize,
    pub(crate) uniform_verify_m: usize,
    pub(crate) table_width: usize,
    pub(crate) is_all_single_token: bool,
    pub(crate) is_long_ctx: bool,
    pub(crate) in_cuda_graph: bool,
    pub(crate) compute_lm_head: bool,
    pub(crate) lm_head_all_rows: bool,
    pub(crate) use_topk_extract: bool,
    pub(crate) compute_lse_host_softcap: bool,
    pub(crate) extract_k: usize,
    pub(crate) d_token_ids: *const i32,
    pub(crate) d_positions: *const i32,
    pub(crate) d_verify_seq_lens: *const i32,
    pub(crate) d_swa_tok_slots: *const i32,
    pub(crate) d_global_slots_i32: *const i32,
    pub(crate) d_cu_seqlens: *const i32,
    pub(crate) d_seq_lens: *const i32,
    pub(crate) d_seq_swa_slots: *const i32,
    pub(crate) d_block_table: *const i32,
    pub(crate) d_tok_block_table: *const i32,
    pub(crate) d_tok_seq_idx: *const i32,
    pub(crate) swa_expanded_ring_cap: usize,
    pub(crate) d_q_extract_indices: *const i32,
    pub(crate) d_q_extract_count: *const u32,
    pub(crate) d_fa2_split_scratch: *mut c_void,
    pub(crate) d_dflash_aux: *mut c_void,
    pub(crate) d_out_ids: *mut i32,
    pub(crate) d_out_vals: *mut f32,
    pub(crate) d_out_topk_ids: *mut i32,
    pub(crate) d_out_topk_vals: *mut f32,
}

pub(crate) struct MuseEagerMeta<'a> {
    pub(crate) plan: &'a StepPlan,
    pub(crate) h_cu_seqlens: &'a [i32],
    pub(crate) swa_slots: &'a [usize],
    pub(crate) seq_start_positions: &'a [usize],
    pub(crate) seq_end_positions: &'a [usize],
}

struct MusePingPongPlan {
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
    pub(crate) config: Sm75Config,
    pub(crate) geom: ModelGeometry,
    pub(crate) meta: MuseRuntimeMeta,
    pub(crate) shard: MuseTpShardLayout,
    pub(crate) rank: usize,
    pub(crate) tp: usize,
    pub(crate) device_id: i32,
    pub(crate) num_sms: u32,
    pub(crate) split_kv_waves: usize,
    pub(crate) pix_group_size: u32,
    pub(crate) p2p_dma_mode: P2pDmaMode,
    pub(crate) prefill_ar_policy: PrefillArRoutePolicy,
    pub(crate) prefill_pingpong_enabled: bool,
    pub(crate) profile_layers_enabled: bool,
    pub(crate) muse_radix_slots: usize,
    pub(crate) kv_dtype: KvCacheDType,
    pub(crate) runtime: Arc<CudaRuntime>,
    pub(crate) aot: Arc<Sm75AotLibrary>,
    pub(crate) cublas: Arc<Mutex<CublasHandle>>,
    pub(crate) stream: CudaStream,
    pub(crate) arena: StaticArena,
    pub(crate) nccl_comm: Option<Mutex<NcclComm>>,
    pub(crate) p2p_buffers: Option<P2pScratchBuffers>,
    pub(crate) tp_sync: Arc<TpSyncState>,
    pub(crate) has_pcie_switch_full_mesh: bool,
    pub(crate) prefill_ar_route: PrefillCollectiveRoute,
    pub(crate) c202_prefill_ar: Option<PrefillAr2MbBackend>,
    pub(crate) host_pinned_ar: Option<Arc<HostPinnedAllReduceState>>,
    pub(crate) dcp_stage: Option<UnifiedDcpStage>,
    pub(crate) humming_locks: DeviceBuffer, // I32 [65536] zeroed for Stream-K NVFP4 GEMM
    // Weights
    pub(crate) embed_tokens: MuseEmbedTable,
    pub(crate) unit_ones_fp16: DeviceBuffer, // [6656] FP16 all 1.0 (for multimodal post-scatter embed_norm)
    pub(crate) layer0_input_norm_f16: DeviceBuffer, // [6656] FP16 pre-offset (1.0 + w)
    pub(crate) final_norm_f16: DeviceBuffer, // [6656] FP16 plain (NEVER +1.0!)
    pub(crate) lm_head_tp: MuseLinearWeight,
    pub(crate) layers: Vec<MuseLayerWeights>,
    // Hybrid KV caches (Pool 1A SWA ring + Pool 1A SWA Checkpoint Bank + Pool 1B Global paged)
    pub(crate) swa_pool: MuseSwaRingPool,
    pub(crate) swa_ckpt_bank: MuseSwaCheckpointBank,
    /// Synchronized DFlash2 draft-ring checkpoint store paired with `swa_ckpt_bank` via
    /// monotonic `page_generation` (PR #54).
    pub(crate) dflash2_ring_ckpt: DFlash2DraftRingCheckpointStore,
    /// Monotonic `page_generation` counter and per-`ckpt_slot` generation table paired with
    /// `swa_ckpt_bank` for atomic SWA + DFlash2 snapshot validation (PR #54).
    pub(crate) next_swa_page_generation: u64,
    pub(crate) swa_slot_generations: Vec<u64>,
    pub(crate) global_kv: Vec<MuseGlobalKvLayer>,
    pub(crate) swa_ring_cap: usize,
    pub(crate) max_swa_slots: usize,
    pub(crate) max_prefill_chunk_tokens: usize,
    pub(crate) swa_ring_slots: Vec<i32>,
    pub(crate) allocated_kv_blocks: u64,
    pub(crate) weights_vram_bytes: u64,
    pub(crate) kv_vram_bytes: u64,
    // Persistent Decode CUDA Graph IO & eager staging
    pub(crate) graph_io: MuseDecodeGraphIO,
    pub(crate) eager_pins: EagerPinnedStaging,
    pub(crate) eager_dflash_aux: Option<DeviceBuffer>,
    pub(crate) eager_dflash_aux_cap_tokens: usize,
    pub(crate) last_dflash_aux_tokens: usize,
    pub(crate) dflash2_capture_enabled: bool,
    // Worker-colocated GPU DFlash-2 speculative drafter + Muse-owned adaptive draft controller (B7-N3).
    pub(crate) dflash2: Option<Box<Qwen4DFlash2GpuDrafter>>,
    pub(crate) adaptive_ctrl: MuseAdaptiveDraftController,
    // Per-sequence deterministic bounded-recency token history for repetition penalty (max 1024).
    pub(crate) seq_seen_tokens: Vec<BoundedPenaltyTracker>,
    pub(crate) slot_owner: Vec<Option<u64>>,
    pub(crate) grammar_mask_hook: Option<GrammarMaskHook>,
    pub(crate) pack_cache_status: PackCacheStatus,
    pub(crate) load_timing: ModelLoadTiming,
    pub(crate) stage_profiler: PrefillStageProfiler,
    // Ephemeral ViT-G/14 + 2 GiB content-hashed LRU feature cache (Rank 0 on-demand; 0 GiB VRAM idle, D9)
    pub(crate) vision_holder: Option<Mutex<MuseVisionHolder>>,
    // Optional L3 V5 SSD Prefix Cache handle (leader-only Pool 1B Global + Pool 1A SwaRing(2064))
    pub(crate) ssd_v5: Option<MuseV5SsdHandle>,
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
            .field("allocated_swa_ckpt_slots", &self.allocated_swa_ckpt_slots())
            .field("muse_radix_slots", &self.muse_radix_slots)
            .field("weights_vram_bytes", &self.weights_vram_bytes)
            .field("kv_vram_bytes", &self.kv_vram_bytes)
            .field("prefill_ar_route", &self.prefill_ar_route)
            .field("c202_prefill_ar", &self.c202_prefill_ar.is_some())
            .field("host_pinned_ar", &self.host_pinned_ar.is_some())
            .field("dcp_stage", &self.dcp_stage.is_some())
            .field("dflash2_capture_enabled", &self.dflash2_capture_enabled)
            .field("dflash2_active", &self.dflash2.is_some())
            .field("adaptive_draft_enabled", &self.adaptive_ctrl.is_enabled())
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
                status: SM75_ERR_UNSUPPORTED,
                op: "sm75_muse_ops_suite",
            });
        }
        runtime.set_device(device_id)?;
        // Drift D11: Initialize C-202/C-402 AOT collective symbols identically across Qwen4/Qwen3.8/Muse.
        let _ = init_c202_aot_symbols(&aot);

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

        // Drift D10: Unified `PackLayoutFlags` + active AOT binary fingerprint in `ModelPackSpec`.
        let pack_spec = build_muse_pack_spec(&config, &aot);
        let pack_key = compute_model_pack_key(&pack_spec).ok();

        let t_weights_phase = Instant::now();
        let pack_allows_read = PackCacheMode::parse(Some(&config.pack_cache_mode)).allows_read();
        let (
            embed_tokens,
            layer0_input_norm_f16,
            final_norm_f16,
            lm_head_tp,
            layers,
            mut pack_cache_status,
            hydrated_from_pack,
        ) = if pack_allows_read {
            if let Some(ref key) = pack_key {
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
                        config.load_prefetch_budget_gb,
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
                    config.load_prefetch_budget_gb,
                )?;
                (
                    e,
                    l0,
                    fn_,
                    lm,
                    ls,
                    pack_cache_miss_status("none", 0.0, 0),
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
                config.load_prefetch_budget_gb,
            )?;
            let fp = pack_key.as_ref().map(|k| k.short_hex()).unwrap_or("none");
            (e, l0, fn_, lm, ls, pack_cache_miss_status(fp, 0.0, 0), false)
        };
        let weights_phase_ms = t_weights_phase.elapsed().as_secs_f64() * 1000.0;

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

        let mut pack_commit_enqueue_ms = 0.0f64;
        if !hydrated_from_pack {
            let t_pack_c = Instant::now();
            let async_commit = config.pack_async_commit && pack_async_commit_from_env();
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
                    &config.pack_cache_mode,
                    async_commit,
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
            pack_commit_enqueue_ms = t_pack_c.elapsed().as_secs_f64() * 1000.0;
            pack_cache_status.load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
            pack_cache_status.pack_bytes = written_bytes;
            inspector.advise_dontneed_loaded_shards();
        }
        let _ = host_malloc_trim();
        let t_post_weights = Instant::now();

        let swa_layer_count = meta.swa_layer_count();
        let global_layer_count = meta.global_layer_count();
        let swa_ring_cap = meta.swa_ring_cap.max(MUSE_SWA_RING_CAP as usize);
        let max_swa_slots =
            (config.max_num_seqs as usize).clamp(1, MAX_MUSE_SWA_RING_SLOTS as usize);

        // Load worker-colocated GPU DFlash-2 drafter BEFORE Pool 1B KV cache sizing so KV pool
        // headroom accurately reflects draft weights + 5-layer draft SWA rings.
        let adaptive_enabled = crate::context::spec_adaptive_enabled_for_config(&config);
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
                drafter.set_graph_enabled(crate::context::cuda_graph_enabled_for_config(&config));
                drafter.set_adaptive_enabled(adaptive_enabled);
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
                    MuseLinearWeight::Nvfp4(nv) => {
                        drafter.set_shared_target_lm_head(SharedTargetLmHead::Nvfp4 {
                            repacked_addr: nv.repacked.as_ptr() as usize,
                            scale_addr: nv.scale.as_ptr() as usize,
                            scale2_addr: nv.scale2.as_ptr() as usize,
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
                    adaptive = drafter.adaptive_enabled(),
                    target_layers = ?drafter.target_layer_ids(),
                    "loaded Muse-Glimmer GPU DFlash-2 drafter with shared target NVFP4 embed & lm_head"
                );
                Some(Box::new(drafter))
            }
            _ => None,
        };
        // B7-N3 contract: `MuseAdaptiveDraftController` is owned by `MuseGlimmerGpuRunner`.
        let adaptive_ctrl = if let Some(ref drafter) = dflash2 {
            MuseAdaptiveDraftController::new(
                drafter.adaptive_enabled(),
                drafter.num_spec_tokens(),
                drafter.config().block_size,
            )
        } else {
            MuseAdaptiveDraftController::new(adaptive_enabled, 15, 16)
        };

        let weights_vram_bytes =
            target_weights_vram_bytes + dflash2.as_ref().map_or(0, |d| d.weights_vram_bytes());

        let one_swa_ring_bytes = max_swa_slots * swa_ring_cap * shard.kv_local * meta.head_dim * 2;
        let injected_swa_addr = ctx.kv_pools.swa_ring;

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

        let (free_before_arena, _total_vram_pre) = runtime.mem_get_info(device_id)?;
        let min_kv_floor_bytes = MUSE_MIN_KV_RESERVE_BYTES
            .saturating_add(all_global_layers_block_bytes.saturating_mul(64))
            .min(free_before_arena / 2);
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
        let arena_bytes = if runtime.backend() == CudaBackend::RealCuda {
            resolve_muse_prefill_arena_bytes(
                MUSE_DEFAULT_PREFILL_CHUNK_TOKENS,
                &shard,
                free_before_arena,
                min_kv_floor_bytes,
                prefill_ws_override.as_deref(),
            )
        } else {
            crate::context::DEFAULT_MOCK_ARENA_BYTES
        };
        let mut arena = StaticArena::new(&runtime, arena_bytes)?;
        let max_prefill_chunk_tokens = if runtime.backend() == CudaBackend::RealCuda {
            compute_muse_max_prefill_chunk_tokens(arena_bytes, &shard, meta.hidden_size)
                .min(meta.sliding_window)
                .min(swa_ring_cap)
                .max(1)
        } else {
            meta.sliding_window.min(swa_ring_cap).max(1)
        };

        let device_ids: Vec<i32> = if ctx.device_ids.len() == tp {
            ctx.device_ids.clone()
        } else if tp <= 1 {
            vec![device_id]
        } else if let Some(parsed) = config
            .effective_tuning
            .as_ref()
            .and_then(|e| e.cuda_visible_devices.as_deref())
            .or(config.cuda_visible_devices.as_deref())
            .and_then(sm75_core::tuning::parse_cuda_visible_devices)
            .filter(|v| v.len() >= tp)
        {
            parsed.into_iter().take(tp).collect()
        } else {
            (0..tp).map(|r| r as i32).collect()
        };
        let tp_sync = ctx.tp_sync.unwrap_or_else(|| TpSyncState::new(tp));
        {
            let h_i = meta.hidden_size as i32;
            let fp16_nk = [
                (shard.qkv_gate_dim_local as i32, h_i),
                (h_i, shard.q_dim_local as i32),
                (shard.gate_up_dim_local as i32, h_i),
                (h_i, shard.inter_local as i32),
            ];
            let warmed_cnt =
                cublas.warmup_cublaslt_prefill_algos(&stream, &mut arena, &fp16_nk, &[], false)?;
            let _ = tp_sync.barrier_all_ok(rank as u32, true);
            if rank == 0 && warmed_cnt > 0 {
                tracing::info!(
                    warmed_cublaslt_algos = warmed_cnt,
                    "eagerly pre-warmed Muse SM75 cuBLASLt FP16 cubins at startup"
                );
            }
        }
        let all_pairs_ok = ctx
            .p2p_buffers
            .as_ref()
            .is_some_and(|p| p.peers_initialized);
        let intra_pix_ok = ctx
            .p2p_buffers
            .as_ref()
            .is_some_and(|p| p.peers_initialized || p.dcp_peers_initialized)
            || ctx.dcp_peers_initialized;
        let pix_group_size = ctx.pix_group_size.max(1);
        let p2p_dma_mode = crate::context::resolve_p2p_dma_mode_for_config(&config);
        let has_switch = if tp > 1 {
            has_pcie_switch_full_mesh(&runtime, &device_ids)
        } else {
            false
        };
        let topo_matrix = if tp > 1 {
            let m = P2pTopologyMatrix::probe(&runtime, &device_ids).ok();
            let _ = runtime.set_device(device_id);
            m
        } else {
            None
        };
        let dual_rc = ctx.node_group_count > 1
            || topo_matrix
                .as_ref()
                .is_some_and(P2pTopologyMatrix::is_dual_root_complex)
            || (tp > 1 && !all_pairs_ok && intra_pix_ok);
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
            if ar_is_explicit
                || eff.prefill_ar_route == sm75_core::PrefillArRouteMode::DirectP2p
            {
                PrefillArRoutePolicy::from_tuning_str(eff.prefill_ar_route.as_str())
            } else {
                PrefillArRoutePolicy::Auto
            }
        } else {
            PrefillArRoutePolicy::from_env()
        }
        .for_world_size(tp);
        let requested_c202_route = requested_ar_policy
            .to_c202_route()
            .unwrap_or(PrefillArRoute::Auto);
        let has_ce_p2p =
            runtime.is_mock() || (has_cuda_memcpy_peer_async() && has_c202_aot_symbols());
        let prefill_pingpong_enabled = if tp <= 1 {
            false
        } else if let Some(eff) = config.effective_tuning.as_ref() {
            eff.prefill_pingpong
        } else {
            match config.tuning.prefill_pingpong {
                sm75_core::AutoBool::On => true,
                sm75_core::AutoBool::Off => false,
                sm75_core::AutoBool::Auto => env_prefill_pingpong(),
            }
        };
        let profile_layers_enabled = config
            .effective_tuning
            .as_ref()
            .map_or_else(env_profile_layers, |e| e.profile_layers);
        let split_kv_waves = config
            .effective_tuning
            .as_ref()
            .map(|e| e.muse_split_kv_waves as usize)
            .filter(|&w| w >= 2)
            .unwrap_or_else(|| ((num_sms as usize) / 2).clamp(2, 64))
            .clamp(2, 64);

        // Drift D11: Initialize unified C-202 `PrefillAr2MbBackend` in strict multi-GPU lockstep
        // (rank 0 probes & broadcasts resolved non-`Auto` route; all ranks consensus-gate init
        // and fallback via `tp_sync.barrier_all_ok`, restoring active `device_id` afterward).
        let max_bt = (config.max_num_batched_tokens as usize).max(max_prefill_chunk_tokens);
        let ar_cap_elems = max_bt.clamp(4096, 8192) * MUSE_HIDDEN_SIZE;
        let has_switch_pairs = has_switch || has_pcie_switch_pairs(&runtime, &device_ids);
        let want_c202_prefill_ar = if tp <= 1
            || requested_ar_policy.is_noop()
            || requested_ar_policy.uses_nccl()
            || matches!(
                requested_ar_policy,
                PrefillArRoutePolicy::HostPinnedPipelined
            )
            || (requested_ar_policy == PrefillArRoutePolicy::Auto && !has_switch_pairs)
        {
            false
        } else {
            should_enable_c202_prefill_ar_v3(
                tp,
                p2p_dma_mode,
                requested_c202_route,
                has_switch,
                all_pairs_ok,
                dual_rc,
                intra_pix_ok,
                has_ce_p2p,
            )
        };
        let (prefill_ar_policy, c202_prefill_ar) =
            if tp_sync.barrier_all_ok(rank as u32, want_c202_prefill_ar) {
                let local_route_code = if rank == 0 {
                    let probed = probe_best_prefill_ar_route_policy(
                        &runtime,
                        &device_ids,
                        topo_matrix.as_ref(),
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
                let (route_codes, _) =
                    tp_sync.register_and_exchange_p2p(rank, local_route_code, 0);
                let (agreed_policy, selected_c202_route) =
                    match route_codes.first().copied().unwrap_or(3) {
                        1 => (
                            PrefillArRoutePolicy::DirectP2pButterfly,
                            PrefillArRoute::DirectP2pButterfly,
                        ),
                        2 => (
                            PrefillArRoutePolicy::HierP2pHostPinned,
                            PrefillArRoute::HierP2pHostPinned,
                        ),
                        _ => (
                            PrefillArRoutePolicy::HostPinnedAsyncCoarse,
                            PrefillArRoute::HostPinnedAsyncCoarse,
                        ),
                    };
                let primary_res = PrefillAr2MbBackend::init_for_group(
                    &runtime,
                    &aot,
                    &device_ids,
                    ar_cap_elems,
                    p2p_dma_mode,
                    selected_c202_route,
                    topo_matrix.as_ref(),
                );
                let _ = runtime.set_device(device_id);
                let primary_ok =
                    matches!(&primary_res, Ok(Some(b)) if b.route() == selected_c202_route);
                if tp_sync.barrier_all_ok(rank as u32, primary_ok) {
                    (agreed_policy, primary_res?)
                } else {
                    if let Err(ref err) = primary_res {
                        tracing::warn!(
                            rank,
                            tp,
                            route = selected_c202_route.as_str(),
                            error = %err,
                            "Muse C-202 PrefillAr2MbBackend init failed; attempting HostPinnedAsyncCoarse fallback"
                        );
                    }
                    if selected_c202_route != PrefillArRoute::HostPinnedAsyncCoarse {
                        let fb_res = PrefillAr2MbBackend::init_for_group(
                            &runtime,
                            &aot,
                            &device_ids,
                            ar_cap_elems,
                            p2p_dma_mode,
                            PrefillArRoute::HostPinnedAsyncCoarse,
                            topo_matrix.as_ref(),
                        );
                        let _ = runtime.set_device(device_id);
                        let fb_ok = matches!(
                            &fb_res,
                            Ok(Some(b)) if b.route() == PrefillArRoute::HostPinnedAsyncCoarse
                        );
                        if tp_sync.barrier_all_ok(rank as u32, fb_ok) {
                            (PrefillArRoutePolicy::HostPinnedAsyncCoarse, fb_res?)
                        } else {
                            if let Err(ref err) = fb_res {
                                tracing::warn!(
                                    rank,
                                    tp,
                                    error = %err,
                                    "Muse HostPinnedAsyncCoarse fallback init failed; falling back to legacy prefill AR"
                                );
                            }
                            (requested_ar_policy, None)
                        }
                    } else {
                        (requested_ar_policy, None)
                    }
                }
            } else {
                (requested_ar_policy, None)
            };
        runtime.set_device(device_id)?;

        let prefill_ar_route = select_prefill_fp16_ar_route_with_policy(
            p2p_dma_mode,
            prefill_ar_policy,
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
        );
        let want_host_pinned_ar = tp > 1
            && c202_prefill_ar.is_none()
            && prefill_ar_route == PrefillCollectiveRoute::HostPinnedPipe;
        let host_pinned_ar = if tp_sync.barrier_all_ok(rank as u32, want_host_pinned_ar) {
            let init_res = HostPinnedAllReduceState::get_or_init_for_group(
                &runtime,
                &device_ids,
                ar_cap_elems,
            );
            let _ = runtime.set_device(device_id);
            if tp_sync.barrier_all_ok(rank as u32, init_res.is_ok()) {
                Some(init_res?)
            } else {
                if let Err(err) = init_res {
                    tracing::warn!(
                        rank,
                        tp,
                        error = %err,
                        "HostPinnedAllReduceState init failed; falling back to lossless FP16 P2P/NCCL prefill AR"
                    );
                }
                None
            }
        } else {
            None
        };
        runtime.set_device(device_id)?;

        // Muse attention does not invoke `UnifiedDcpStage`; skip unused allocation & barrier.
        let dcp_stage: Option<UnifiedDcpStage> = None;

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
        let muse_radix_slots = resolve_muse_radix_slots(&config);
        let skip_swa_ckpt_for_radix = muse_radix_slots > 0
            && config.topology.dp == 1
            && !config.ssd_cache.is_enabled()
            && matches!(config.spec_mode, SpecMode::Off);
        let swa_ckpt_row_bytes = shard.kv_local * meta.head_dim * 2;
        let swa_snapshot_bytes = swa_layer_count
            .saturating_mul(2)
            .saturating_mul(swa_ring_cap)
            .saturating_mul(swa_ckpt_row_bytes);
        let max_swa_ckpt_slots = if swa_snapshot_bytes > 0 && !skip_swa_ckpt_for_radix {
            let min_global_kv_bytes = (all_global_layers_block_bytes as u64).saturating_mul(16);
            compute_muse_swa_ckpt_gpu_slots_for_budget(
                &config,
                headroom as u64,
                swa_snapshot_bytes as u64,
                min_global_kv_bytes,
            ) as usize
        } else {
            0
        };
        let swa_ckpt_reserve_bytes = max_swa_ckpt_slots.saturating_mul(swa_snapshot_bytes);
        let headroom_for_global = headroom.saturating_sub(swa_ckpt_reserve_bytes);
        let max_swa_host_spill_slots =
            resolve_muse_swa_max_host_spill_slots(&config, swa_snapshot_bytes, tp);
        let swa_ckpt_bank = MuseSwaCheckpointBank::new(
            swa_layer_count,
            swa_ring_cap,
            swa_ckpt_row_bytes,
            max_swa_ckpt_slots,
            max_swa_host_spill_slots,
        );
        let dflash2_ring_ckpt_cap = max_swa_ckpt_slots
            .saturating_add(max_swa_host_spill_slots)
            .max(16);
        let dflash2_ring_ckpt = DFlash2DraftRingCheckpointStore::new(dflash2_ring_ckpt_cap);
        let swa_slot_generations = vec![0u64; max_swa_ckpt_slots];

        let eff_max_model_len = if config.max_model_len > 0 {
            (config.max_model_len as usize).min(MUSE_MAX_POSITION_EMBEDDINGS)
        } else {
            MUSE_MAX_POSITION_EMBEDDINGS
        };
        let min_blocks = eff_max_model_len.div_ceil(MUSE_PAGE_SIZE).clamp(16, 4096);
        let desired_blocks = if all_global_layers_block_bytes > 0 {
            (headroom_for_global / all_global_layers_block_bytes).max(16)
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

        let kv_vram_bytes = swa_pool.owned_vram_bytes()
            + (swa_ckpt_reserve_bytes as u64)
            + (global_layer_count * 2 * per_layer_kv_bytes) as u64;
        let kv_and_post_ms = t_post_weights.elapsed().as_secs_f64() * 1000.0;
        let load_source = if hydrated_from_pack {
            "pack_v2".to_string()
        } else {
            "safetensors".to_string()
        };
        let (pack_or_io_ms, h2d_quant_ms, kv_alloc_ms) = if hydrated_from_pack {
            (pack_cache_status.load_ms, 0.0, kv_and_post_ms)
        } else {
            (pack_commit_enqueue_ms, weights_phase_ms, kv_and_post_ms)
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

        let max_blocks_per_seq = eff_max_model_len
            .div_ceil(MUSE_PAGE_SIZE)
            .clamp(64, allocated_kv_blocks.max(64) as usize);
        let graph_io = MuseDecodeGraphIO::allocate(
            &runtime,
            &stream,
            &shard,
            meta.hidden_size,
            max_blocks_per_seq,
            num_sms,
            split_kv_waves,
        )?;
        let eager_pins = EagerPinnedStaging::new(&runtime, max_bt, max_swa_slots)?;

        let dflash2_capture_enabled = dflash2.is_some()
            || matches!(
                config.spec_mode,
                SpecMode::DFlash2 { .. } | SpecMode::DSpark { .. }
            );

        // L3 V5 SSD Prefix Cache is attached via `ModelForward::attach_shared_ssd_v5`.
        let ssd_v5: Option<MuseV5SsdHandle> = None;

        // Drift D9: Ephemeral ViT-G/14 + 2 GiB content-hashed LRU `VisionEmbedCache` on Rank 0.
        let vision_holder = if rank == 0 {
            MuseVisionHolder::new(
                model_dir.clone(),
                &config,
                Arc::clone(&runtime),
                Arc::clone(&aot),
                device_id,
            )
            .map(Mutex::new)
        } else {
            None
        };
        let vision_mode_label = vision_holder
            .as_ref()
            .and_then(|h| h.lock().ok().map(|g| g.mode().as_str()))
            .unwrap_or("disabled");

        if rank == 0 {
            let effective_ar_label = if tp <= 1 {
                "none"
            } else if prefill_ar_policy == PrefillArRoutePolicy::NcclFp16 {
                "nccl"
            } else if let Some(ref c202) = c202_prefill_ar {
                c202.route().as_str()
            } else {
                match prefill_ar_route {
                    PrefillCollectiveRoute::Tp4DirectRsPush4 => "direct_p2p",
                    PrefillCollectiveRoute::HierPixNodeAr { .. } => "hier_p2p",
                    PrefillCollectiveRoute::HostPinnedPipe => "host_pinned_pipelined",
                    PrefillCollectiveRoute::CopyEngineDma => "copy_engine_dma",
                    PrefillCollectiveRoute::NcclFp16 => "nccl",
                }
            };
            crate::context::update_live_runtime_facts(|facts| {
                facts.arch = Some(crate::context::model_arch_label(config.arch).to_string());
                facts.tp = Some(tp as u32);
                facts.prefill_ar_route = Some(effective_ar_label.to_string());
                facts.switch_full_mesh = Some(has_switch);
                facts.arena_mib = Some(arena_bytes / (1024 * 1024));
                facts.kv_blocks = Some(allocated_kv_blocks);
                facts.pix_group_size = Some(pix_group_size);
                facts.device_ids = device_ids.clone();
                facts.per_gpu_vram_bytes = Some(total_vram as u64);
                facts.num_sms = Some(num_sms);
                facts.all_pairs_p2p = Some(all_pairs_ok);
                facts.intra_pair_p2p = Some(intra_pix_ok);
                facts.has_nccl = Some(ctx.nccl_comm.is_some());
                facts.muse_split_kv_waves = Some(split_kv_waves);
                facts.max_auto_decode_graph_ctx = Some(
                    max_blocks_per_seq
                        .saturating_mul(MUSE_PAGE_SIZE)
                        .min(MUSE_MAX_POSITION_EMBEDDINGS),
                );
            });
        }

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
            allocated_swa_ckpt_slots = max_swa_ckpt_slots,
            muse_radix_slots,
            arena_mib = arena_bytes / (1024 * 1024),
            split_kv_waves,
            weights_mib = weights_vram_bytes / (1024 * 1024),
            kv_mib = kv_vram_bytes / (1024 * 1024),
            has_pcie_switch = has_switch,
            prefill_ar_policy = prefill_ar_policy.as_str(),
            prefill_ar_route = ?prefill_ar_route,
            c202_prefill_ar = c202_prefill_ar.as_ref().map(|c| c.route().as_str()),
            prefill_pingpong_enabled,
            host_pinned_ar_cap_elems = host_pinned_ar.as_ref().map_or(0, |s| s.cap_elems()),
            dflash2_active = dflash2.is_some(),
            dflash2_nvfp4 = dflash2.as_ref().is_some_and(|d| d.is_nvfp4_active()),
            adaptive_draft = adaptive_ctrl.is_enabled(),
            vision_mode = vision_mode_label,
            pack_hit = pack_cache_status.hit,
            "loaded 52-layer Muse-Glimmer-1.5-30B-NVFP4 native SM75 GPU runner"
        );

        let stage_profiler = PrefillStageProfiler::with_cuda_events(rank == 0, Arc::clone(&runtime));

        Ok(Self {
            config,
            geom,
            meta,
            shard,
            rank,
            tp,
            device_id,
            num_sms,
            split_kv_waves,
            pix_group_size,
            p2p_dma_mode,
            prefill_ar_policy,
            prefill_pingpong_enabled,
            profile_layers_enabled,
            muse_radix_slots,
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
            c202_prefill_ar,
            host_pinned_ar,
            dcp_stage,
            humming_locks,
            embed_tokens,
            unit_ones_fp16,
            layer0_input_norm_f16,
            final_norm_f16,
            lm_head_tp,
            layers,
            swa_pool,
            swa_ckpt_bank,
            dflash2_ring_ckpt,
            next_swa_page_generation: 1,
            swa_slot_generations,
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
            adaptive_ctrl,
            seq_seen_tokens: (0..max_swa_slots)
                .map(|_| BoundedPenaltyTracker::new(MUSE_MAX_PENALTY_TOKENS))
                .collect(),
            slot_owner: vec![None; max_swa_slots],
            grammar_mask_hook: None,
            pack_cache_status,
            load_timing,
            stage_profiler,
            vision_holder,
            ssd_v5,
        })
    }

    #[inline]
    pub fn load_timing(&self) -> &ModelLoadTiming {
        &self.load_timing
    }

    #[inline]
    pub fn allocated_kv_blocks(&self) -> u64 {
        self.allocated_kv_blocks
    }

    /// B7-N7 handoff contract: exposes per-rank GPU Pool 1A SWA checkpoint slot capacity
    /// directly via `LoadedRealModel` (retiring the legacy global device registry).
    #[inline]
    pub fn allocated_swa_ckpt_slots(&self) -> u32 {
        self.swa_ckpt_bank.max_slots() as u32
    }

    /// Return the committed monotonic `page_generation` bound to `ckpt_slot` (`0` = uncommitted, PR #54).
    #[inline]
    pub fn swa_slot_generation(&self, ckpt_slot: usize) -> u64 {
        self.swa_slot_generations
            .get(ckpt_slot)
            .copied()
            .unwrap_or(0)
    }

    /// Read-only access to the synchronized DFlash2 draft-ring checkpoint store (PR #54).
    #[inline]
    pub fn dflash2_ring_ckpt_store(&self) -> &DFlash2DraftRingCheckpointStore {
        &self.dflash2_ring_ckpt
    }

    /// Mutable access to the synchronized DFlash2 draft-ring checkpoint store (PR #54).
    #[inline]
    pub fn dflash2_ring_ckpt_store_mut(&mut self) -> &mut DFlash2DraftRingCheckpointStore {
        &mut self.dflash2_ring_ckpt
    }

    #[inline]
    pub fn muse_radix_slots(&self) -> usize {
        self.muse_radix_slots
    }

    #[inline]
    pub fn weights_vram_bytes(&self) -> u64 {
        self.weights_vram_bytes
    }

    #[inline]
    pub fn kv_vram_bytes(&self) -> u64 {
        self.kv_vram_bytes
    }

    #[inline]
    pub fn shard_layout(&self) -> MuseTpShardLayout {
        self.shard
    }

    #[inline]
    pub fn runtime_meta(&self) -> &MuseRuntimeMeta {
        &self.meta
    }

    #[inline]
    pub fn adaptive_controller(&self) -> &MuseAdaptiveDraftController {
        &self.adaptive_ctrl
    }

    #[inline]
    pub fn adaptive_controller_mut(&mut self) -> &mut MuseAdaptiveDraftController {
        &mut self.adaptive_ctrl
    }

    #[inline]
    pub fn dcp_stage_active(&self) -> bool {
        self.dcp_stage.is_some()
    }

    pub fn vision_embed_cache(&self) -> Option<Arc<VisionEmbedCache>> {
        self.vision_holder
            .as_ref()
            .and_then(|h| h.lock().ok().map(|g| g.embed_cache()))
    }

    /// PR #23: Visit every `(K, V)` plane of Pool 1A SWA ring slot `slot` in physical ring order,
    /// identical to the V5 `[layer][K,V][row]` payload layout. The caller keeps `slot` and host
    /// bytes alive through stream completion.
    pub(crate) fn visit_swa_slot(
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

    /// Reset per-sequence slot ownership, repetition history, block-table cache, and DFlash-2
    /// drafter KV state (called on slot reuse or request cancellation/completion).
    pub fn reset_seq_slot(&mut self, swa_slot: usize) {
        if swa_slot < self.max_swa_slots {
            let prev_owner = self.slot_owner[swa_slot].take();
            self.seq_seen_tokens[swa_slot].clear();
            self.graph_io.invalidate_bt_cache();
            if let Some(ref mut drafter) = self.dflash2 {
                drafter.reset_seq_slot(swa_slot as u32);
            }
            if let Some(old_id) = prev_owner {
                if old_id != 0 {
                    self.adaptive_ctrl.remove_seq(old_id);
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

    /// Encode images lazily via Rank-0 Ephemeral ViT-G/14 + 2 GiB LRU `VisionEmbedCache` (Drift D9).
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

    #[inline(always)]
    pub(crate) fn resolve_seq_swa_slot(&self, s_idx: usize, seq: &SequenceStep) -> Result<usize> {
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
    /// local UVA staging (skipping Stage 0 publish + Stage 3 unpack = 2x fewer D2D copies per AR).
    #[inline]
    fn prefill_direct_p2p_proj_buf(
        &self,
        rows: usize,
        in_cuda_graph: bool,
    ) -> Option<*mut c_void> {
        if self.tp <= 1 || in_cuda_graph || rows <= MUSE_P2P_FUSED_MAX_ROWS {
            return None;
        }
        if self.c202_prefill_ar.is_some()
            || (self.prefill_ar_route == PrefillCollectiveRoute::HostPinnedPipe
                && self.host_pinned_ar.is_some())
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
        let route = select_prefill_fp16_ar_route_with_policy(
            self.p2p_dma_mode,
            self.prefill_ar_policy,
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
            let run = (pos_end - p).min(src_cap - src_off).min(dst_cap - dst_off);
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

    #[inline(always)]
    pub(crate) fn p2p_v0210_ready(&self, num_elems: usize) -> bool {
        self.tp > 1
            && self.p2p_buffers.as_ref().is_some_and(|p| {
                p.peers_initialized
                    && p.peer_buf_ptrs_host.len() == self.tp
                    && p.peer_buf_ptrs_host.iter().all(|&a| a != 0)
                    && (p.local_staging.len() / 2) >= num_elems
            })
    }

    #[inline(always)]
    pub(crate) fn can_use_fused_p2p_postnorm(&self, rows: usize) -> bool {
        self.tp > 1
            && rows <= MUSE_P2P_FUSED_MAX_ROWS
            && self.aot.has_p2p_ar_postnorm_res_prenorm()
            && self.p2p_v0210_ready(rows * self.meta.hidden_size)
    }

    #[inline(always)]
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
            MuseLinearWeight::Nvfp4(nv) => {
                let locks_ptr = self.humming_locks.raw_mut_ptr() as *mut i32;
                let (use_sk, preferred_bm) = muse_humming_nvfp4_launch_policy(
                    m,
                    nv.shape_n,
                    self.num_sms,
                    !locks_ptr.is_null(),
                    env_muse_humming_force_stream_k(),
                );
                match launch_nvfp4_linear(
                    &self.aot,
                    &self.stream,
                    self.num_sms,
                    locks_ptr,
                    use_sk,
                    preferred_bm,
                    m,
                    a_ptr,
                    nv,
                    c_ptr,
                ) {
                    Ok(()) => Ok(()),
                    Err(Sm75Error::AotKernel {
                        status: SM75_ERR_UNSUPPORTED,
                        ..
                    }) if preferred_bm != 0 || use_sk != 0 => launch_nvfp4_linear(
                        &self.aot,
                        &self.stream,
                        self.num_sms,
                        std::ptr::null_mut(),
                        0,
                        0,
                        m,
                        a_ptr,
                        nv,
                        c_ptr,
                    ),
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
    /// - TP > 1 Prefill / non-P2P / `rows > 16`: lossless C-202 `PrefillAr2MbBackend` ->
    ///   `HostPinnedAllReduceState` -> UVA P2P -> CopyEngine DMA -> NCCL FP16 (`ZERO FP8/INT8 AR`)
    ///   + `muse_postnorm_res_prenorm_fp16`.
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
        let mut used_p2p_ar = false;
        if let Some(ref c202) = self.c202_prefill_ar {
            if c202.world_size() == self.tp {
                c202.allreduce_fp16(
                    self.rank,
                    partial_inout as *const c_void,
                    partial_inout,
                    total_elems,
                    &self.stream,
                )?;
                used_p2p_ar = true;
            }
        }
        if !used_p2p_ar && self.prefill_ar_route == PrefillCollectiveRoute::HostPinnedPipe {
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
            let dma_mode = self.p2p_dma_mode;
            let all_pairs_ok = self.p2p_buffers.as_ref().is_some_and(|p| p.peers_initialized);
            let intra_pix_ok = self
                .p2p_buffers
                .as_ref()
                .is_some_and(|p| p.peers_initialized || p.dcp_peers_initialized);
            let has_copy_engine_dma = self
                .p2p_buffers
                .as_ref()
                .is_some_and(|p| p.prefill_peers_initialized && p.prefill_slot_elems > 0)
                && self.aot.has_p2p_dma_collectives();
            let route = select_prefill_fp16_ar_route_with_policy(
                dma_mode,
                self.prefill_ar_policy,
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
                let full_cap_elems = (p2p.local_staging.len() / 2) & !7usize;
                let half_elems = (p2p.local_staging.len() / 4) & !7usize;
                let peers_valid = p2p.peer_buf_ptrs_host.len() == self.tp
                    && p2p.peer_buf_ptrs_host.iter().all(|&a| a != 0);

                match route {
                    PrefillCollectiveRoute::Tp4DirectRsPush4
                        if peers_valid && full_cap_elems >= h =>
                    {
                        let mut peer_ptrs = [std::ptr::null_mut::<c_void>(); 8];
                        for (i, &addr) in p2p.peer_buf_ptrs_host.iter().enumerate().take(self.tp) {
                            peer_ptrs[i] = addr as *mut c_void;
                        }
                        if half_elems >= h {
                            let stage_half1 =
                                (p2p.local_staging.raw_mut_ptr() as *mut u8).add(half_elems * 2)
                                    as *mut c_void;
                            let chunk_elems = half_elems.min(total_elems);
                            let mut off = 0usize;
                            while off < total_elems {
                                let n = (total_elems - off).min(chunk_elems);
                                let buf_ptr =
                                    (partial_inout as *mut u8).add(off * 2) as *mut c_void;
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
                            let chunk_elems =
                                full_cap_elems.min(avail_fp16).min(total_elems) & !7usize;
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
                            let stage_half1 =
                                (p2p.local_staging.raw_mut_ptr() as *mut u8).add(half_elems * 2)
                                    as *mut c_void;
                            let chunk_elems = half_elems.min(total_elems);
                            let mut off = 0usize;
                            while off < total_elems {
                                let n = (total_elems - off).min(chunk_elems);
                                let buf_ptr =
                                    (partial_inout as *mut u8).add(off * 2) as *mut c_void;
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
                            let chunk_elems =
                                full_cap_elems.min(avail_fp16).min(total_elems) & !7usize;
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

    /// Gate 3 + Drift D11 2-Microbatch Ping-Pong Prefill Overlap (`total_tokens >= 512`, `tp > 1`,
    /// active C-202 [`PrefillAr2MbBackend`] or legacy `HostPinnedAllReduceState`): overlaps async
    /// AllReduce of Microbatch A with NVFP4 `bm=64` GEMMs & FA2 D=128 Attention of Microbatch B.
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
            (view.d_dflash_aux as *mut u8).add(t_a * MUSE_DFLASH2_TARGET_LAYERS.len() * h * 2)
                as *mut c_void
        };

        let elems_a = t_a * h;
        let elems_b = t_b * h;
        let mut pend_ffn_a: Option<PrefillAr2MbTicket> = None;
        let mut pend_ffn_b: Option<PrefillAr2MbTicket> = None;
        let mut dflash_tap_idx = 0usize;

        let profile = self.rank == 0 && self.profile_layers_enabled;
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
            if let Some(tk) = pend_ffn_a.take() {
                self.stage_profiler.start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                let t_ar = profile.then(Instant::now);
                wait_prefill_ar_2mb(
                    self.c202_prefill_ar.as_ref(),
                    self.host_pinned_ar.as_ref(),
                    self.rank,
                    tk,
                    &self.stream,
                )?;
                if let Some(t0) = t_ar {
                    ar_wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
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
                self.stage_profiler.end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            }
            self.stage_profiler.start_stage_on_stream(PrefillStageKind::FullOrSwaAttn, Some(&self.stream));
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
            self.stage_profiler.end_stage_on_stream(PrefillStageKind::FullOrSwaAttn, Some(&self.stream));
            self.stage_profiler.start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            let tk_aa = submit_prefill_ar_2mb(
                self.c202_prefill_ar.as_ref(),
                self.host_pinned_ar.as_ref(),
                self.rank,
                self.tp,
                d_proj_a.as_ptr(),
                d_proj_a.as_mut_ptr(),
                elems_a,
                0,
                &self.stream,
            )?;
            self.stage_profiler.end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));

            // ---- Phase 2: Drain prev FFN(B) AR + Attn(B) (overlaps o_proj(A) AR!) + Begin o_proj(B) AR ----
            if let Some(tk) = pend_ffn_b.take() {
                self.stage_profiler.start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                let t_ar = profile.then(Instant::now);
                wait_prefill_ar_2mb(
                    self.c202_prefill_ar.as_ref(),
                    self.host_pinned_ar.as_ref(),
                    self.rank,
                    tk,
                    &self.stream,
                )?;
                if let Some(t0) = t_ar {
                    ar_wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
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
                self.stage_profiler.end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            }
            self.stage_profiler.start_stage_on_stream(PrefillStageKind::FullOrSwaAttn, Some(&self.stream));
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
            self.stage_profiler.end_stage_on_stream(PrefillStageKind::FullOrSwaAttn, Some(&self.stream));
            self.stage_profiler.start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            let tk_ab = submit_prefill_ar_2mb(
                self.c202_prefill_ar.as_ref(),
                self.host_pinned_ar.as_ref(),
                self.rank,
                self.tp,
                d_proj_b.as_ptr(),
                d_proj_b.as_mut_ptr(),
                elems_b,
                1,
                &self.stream,
            )?;

            // ---- Phase 3: Finish o_proj(A) AR + MLP(A) (overlaps o_proj(B) AR!) + Begin down_proj(A) AR ----
            let post_attn_w = self.layers[l].post_attention_layernorm_f32.as_ptr();
            let pre_ffn_w = self.layers[l].pre_feedforward_layernorm_f32.as_ptr();
            {
                let t_ar = profile.then(Instant::now);
                wait_prefill_ar_2mb(
                    self.c202_prefill_ar.as_ref(),
                    self.host_pinned_ar.as_ref(),
                    self.rank,
                    tk_aa,
                    &self.stream,
                )?;
                if let Some(t0) = t_ar {
                    ar_wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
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
            self.stage_profiler.end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            self.stage_profiler.start_stage_on_stream(PrefillStageKind::MoeOrMlp, Some(&self.stream));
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
            self.stage_profiler.end_stage_on_stream(PrefillStageKind::MoeOrMlp, Some(&self.stream));
            self.stage_profiler.start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            pend_ffn_a = Some(submit_prefill_ar_2mb(
                self.c202_prefill_ar.as_ref(),
                self.host_pinned_ar.as_ref(),
                self.rank,
                self.tp,
                d_proj_a.as_ptr(),
                d_proj_a.as_mut_ptr(),
                elems_a,
                0,
                &self.stream,
            )?);

            // ---- Phase 4: Finish o_proj(B) AR + MLP(B) (overlaps down_proj(A) AR!) + Begin down_proj(B) AR ----
            {
                let t_ar = profile.then(Instant::now);
                wait_prefill_ar_2mb(
                    self.c202_prefill_ar.as_ref(),
                    self.host_pinned_ar.as_ref(),
                    self.rank,
                    tk_ab,
                    &self.stream,
                )?;
                if let Some(t0) = t_ar {
                    ar_wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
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
            self.stage_profiler.end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            self.stage_profiler.start_stage_on_stream(PrefillStageKind::MoeOrMlp, Some(&self.stream));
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
            self.stage_profiler.end_stage_on_stream(PrefillStageKind::MoeOrMlp, Some(&self.stream));
            self.stage_profiler.start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
            pend_ffn_b = Some(submit_prefill_ar_2mb(
                self.c202_prefill_ar.as_ref(),
                self.host_pinned_ar.as_ref(),
                self.rank,
                self.tp,
                d_proj_b.as_ptr(),
                d_proj_b.as_mut_ptr(),
                elems_b,
                1,
                &self.stream,
            )?);
            self.stage_profiler.end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
        }

        // Final drain after Layer 51 (no next input_layernorm -> pre_w=null, pre_out=null).
        let last_post_ffn_w = self.layers[num_layers - 1]
            .post_feedforward_layernorm_f32
            .as_ptr();
        self.stage_profiler.start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
        if let Some(tk) = pend_ffn_a.take() {
            let t_ar = profile.then(Instant::now);
            wait_prefill_ar_2mb(
                self.c202_prefill_ar.as_ref(),
                self.host_pinned_ar.as_ref(),
                self.rank,
                tk,
                &self.stream,
            )?;
            if let Some(t0) = t_ar {
                ar_wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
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
        if let Some(tk) = pend_ffn_b.take() {
            let t_ar = profile.then(Instant::now);
            wait_prefill_ar_2mb(
                self.c202_prefill_ar.as_ref(),
                self.host_pinned_ar.as_ref(),
                self.rank,
                tk,
                &self.stream,
            )?;
            if let Some(t0) = t_ar {
                ar_wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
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
        self.stage_profiler.end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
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
    pub(crate) unsafe fn run_transformer_gpu(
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

        let prof_prefill = !view.in_cuda_graph
            && total_tokens > 1
            && eager.is_some_and(|em| !em.plan.is_pure_decode);
        if prof_prefill {
            let max_vis = eager.map_or(total_tokens as u64, |em| {
                em.seq_end_positions
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(total_tokens) as u64
            });
            self.stage_profiler.begin_step_on_stream(
                total_tokens as u64,
                max_vis,
                PrefillFastPathFlags::default(),
                Some(&self.stream),
            );
            self.stage_profiler.start_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
        }

        // Invariant 1 + Drift D9: NVFP4 embed_tokens + bounded `<= 32 MiB` vision scatter via
        // `common::vision_mrope` + unit `embed_norm(gamma=1.0, eps=1e-5)`.
        let vision_scatter_ops: Vec<(usize, i32)> = if view.in_cuda_graph {
            Vec::new()
        } else if let Some(em) = eager {
            if em.plan.vision.is_some() {
                collect_vision_scatter_ops(em.plan, em.h_cu_seqlens, total_tokens)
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

        // Multimodal vision scatter at `<image>` token positions BEFORE unit `embed_norm(gamma=1.0, eps=1e-5)`
        // via unified `common::vision_mrope::scatter_vision_embeds_bounded` (`<= 32 MiB`, zero OOM!).
        if has_vision_scatter {
            if let Some(em) = eager {
                if let Some(ref vb) = em.plan.vision {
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
        if prof_prefill {
            self.stage_profiler.end_stage_on_stream(PrefillStageKind::EmbedPle, Some(&self.stream));
        }

        let qkv_stride = self.shard.qkv_gate_dim_local;
        let q_dim = self.shard.q_dim_local;
        let gate_offset = self.shard.gate_offset;
        let inter_local = self.shard.inter_local;
        let gate_up_dim = self.shard.gate_up_dim_local;
        let q_chunk_w = self.graph_io.q_extract_chunk_width;
        let q_extract_cap = total_tokens * (q_dim / q_chunk_w);
        let swa_row_bytes = self.shard.kv_local * self.meta.head_dim * 2;
        let swa_ring_cap_i32 = self.swa_ring_cap as i32;

        let layers_mark = self.arena.checkpoint();
        let slab_a_cols = qkv_stride.max(gate_up_dim).max(h);
        let slab_b_cols = q_dim.max(inter_local);

        // 2-Microbatch Ping-Pong Prefill Overlap (supports both C-202 `PrefillAr2MbBackend` and
        // legacy `HostPinnedAllReduceState`!).
        let pp_ar_cap = self
            .c202_prefill_ar
            .as_ref()
            .filter(|c| c.world_size() == self.tp)
            .map(PrefillAr2MbBackend::cap_elems)
            .or_else(|| {
                (self.prefill_ar_route == PrefillCollectiveRoute::HostPinnedPipe)
                    .then(|| self.host_pinned_ar.as_ref().map(|hp| hp.cap_elems()))
                    .flatten()
            });
        let pingpong_plan = if !view.in_cuda_graph
            && self.tp > 1
            && !has_vision_scatter
            && self.prefill_pingpong_enabled
            && eager.is_some()
        {
            pp_ar_cap.and_then(|cap_elems| {
                let (seq_split, t_a, t_b, max_q_a, max_q_b) = if num_seqs == 1 {
                    let (ta, tb) = compute_muse_prefill_pingpong_split(total_tokens, h, cap_elems)?;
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
                        compute_muse_multiseq_pingpong_split(&seq_lens, h, cap_elems)?;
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
                // Invariant 2: DFlash-2 residual capture BEFORE layer `l`'s `input_layernorm`.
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
                if prof_prefill {
                    self.stage_profiler
                        .start_stage(PrefillStageKind::FullOrSwaAttn);
                }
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
                    let eff_splits = muse_fa2_verify_decode_splits_with_waves(
                        total_tokens,
                        self.num_sms,
                        layer_long_ctx,
                        self.split_kv_waves,
                    );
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
                                let src_k =
                                    (k_cache_ptr as *const u8).add(s * seq_temp_bytes) as *const c_void;
                                let src_v =
                                    (v_cache_ptr as *const u8).add(s * seq_temp_bytes) as *const c_void;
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
                self.dispatch_linear(
                    cublas,
                    total_tokens,
                    d_slab_b.as_ptr(),
                    &self.layers[l].o_proj,
                    proj_out_ptr,
                )?;
                if prof_prefill {
                    self.stage_profiler
                        .end_stage(PrefillStageKind::FullOrSwaAttn);
                    self.stage_profiler.start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                }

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
                if prof_prefill {
                    self.stage_profiler.end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                    self.stage_profiler.start_stage_on_stream(PrefillStageKind::MoeOrMlp, Some(&self.stream));
                }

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
                if prof_prefill {
                    self.stage_profiler.end_stage_on_stream(PrefillStageKind::MoeOrMlp, Some(&self.stream));
                    self.stage_profiler.start_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                }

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
                if prof_prefill {
                    self.stage_profiler.end_stage_on_stream(PrefillStageKind::CommAr, Some(&self.stream));
                }
            }
        }
        self.arena.restore(layers_mark);

        // Invariant 7a: Final norm is PLAIN RMSNorm (`add_unit_offset = 0`, NEVER +1.0!), `eps = 1e-5`.
        if prof_prefill {
            self.stage_profiler.start_stage_on_stream(PrefillStageKind::LmHead, Some(&self.stream));
        }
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
            if prof_prefill {
                self.stage_profiler.end_stage_on_stream(PrefillStageKind::LmHead, Some(&self.stream));
                let _ = self.stage_profiler.finish_step_on_stream(Some(&self.stream));
            }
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

        let logit_row_bytes = self.shard.vocab_local * 2;
        let max_chunk_rows = if view.in_cuda_graph {
            lm_rows.max(1)
        } else {
            (self.arena.remaining_bytes() / logit_row_bytes.max(1)).clamp(1, lm_rows.max(1))
        };
        let d_logits = self.arena.alloc(max_chunk_rows * logit_row_bytes)?;
        let mut r_start = 0usize;
        while r_start < lm_rows {
            let cur_rows = (lm_rows - r_start).min(max_chunk_rows);
            let cur_in_ptr = (lm_in_ptr as *const u8).add(r_start * h * 2) as *const c_void;
            self.dispatch_linear(
                cublas,
                cur_rows,
                cur_in_ptr,
                &self.lm_head_tp,
                d_logits.as_mut_ptr(),
            )?;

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
                                apply_grammar_mask_f16_shard(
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

            if !view.compute_lse_host_softcap {
                if view.use_topk_extract {
                    let out_ids_ptr = view.d_out_topk_ids.add(r_start * view.extract_k);
                    let out_vals_ptr = view.d_out_topk_vals.add(r_start * view.extract_k);
                    launch_gpu_vocab_topk(
                        &self.aot,
                        &self.stream,
                        d_logits.as_ptr(),
                        out_ids_ptr,
                        out_vals_ptr,
                        cur_rows,
                        self.shard.vocab_local,
                        self.shard.vocab_offset,
                        view.extract_k,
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
                    launch_gpu_vocab_argmax(
                        &self.aot,
                        &self.stream,
                        d_logits.as_ptr(),
                        out_ids_ptr,
                        out_vals_ptr,
                        cur_rows,
                        self.shard.vocab_local,
                        self.shard.vocab_offset,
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
        if prof_prefill {
            self.stage_profiler.end_stage_on_stream(PrefillStageKind::LmHead, Some(&self.stream));
            let _ = self.stage_profiler.finish_step_on_stream(Some(&self.stream));
        }
        Ok(d_normed.as_ptr())
    }

    /// Chunked exact full-vocab `lm_head` + GPU `softcap_logits_fp32` + repetition penalty + LSE + top-K
    /// (used strictly on eager steps requesting OpenAI `logprobs` or `repetition_penalty != 1.0`,
    /// bounded to `<= 64` rows per chunk so Arena never OOMs).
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
    pub(crate) fn finalize_outputs(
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
                                v > f32::NEG_INFINITY && hook.is_token_allowed(s_idx, id as usize)
                            })
                            .map(|(&id, _)| id)
                            .unwrap_or_else(|| {
                                let fb = m_ids.get(base).copied().unwrap_or(0);
                                enforce_grammar_token(hook, s_idx, fb, self.meta.vocab_size as u32)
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
                    *first =
                        enforce_grammar_token(hook, s_idx, *first, self.meta.vocab_size as u32);
                }
                let (emitted, acc, bonus, commit_idx) =
                    verify_draft_rows(&seq_preds, &seq.draft_tokens);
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
                        // Drift D2 fix: strictly finite JSON-safe logprobs (`[-100.0, 0.0]`).
                        lps.push(build_token_logprob_entry_from_slice(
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
                    tok = enforce_grammar_token(hook, s_idx, tok, self.meta.vocab_size as u32);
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
                    // Drift D2 fix: strictly finite JSON-safe logprobs (`[-100.0, 0.0]`).
                    emitted_logprobs.push(vec![build_token_logprob_entry_from_slice(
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

        // Worker-colocated GPU DFlash-2 context ingestion, Muse-owned adaptive width selection
        // (TP-synced!), and next-step draft block proposal.
        let mut next_drafts = vec![Vec::new(); num_seqs];
        if self.dflash2.is_some() {
            self.arena.reset();
            let swa_ring_cap = self.swa_ring_cap;
            let sliding_window = self.meta.sliding_window;
            let enable_cuda_graph = crate::context::cuda_graph_enabled_for_config(&self.config);
            let graph_max_seqs = self.graph_io.max_seqs;
            let graph_max_tokens = self.graph_io.max_tokens;
            let rank = self.rank;
            let tp = self.tp;
            let hidden_size = self.meta.hidden_size;
            let embed_tokens_tp_ptr = match &self.embed_tokens {
                MuseEmbedTable::Nvfp4 { w_packed, .. } => w_packed.as_ptr(),
                MuseEmbedTable::Fp16(table) => unsafe {
                    (table.as_ptr() as *const u8).add(self.shard.vocab_offset * hidden_size * 2)
                        as *const c_void
                },
            };
            let lm_head_tp_ptr = match &self.lm_head_tp {
                MuseLinearWeight::Nvfp4(nv) => nv.repacked.as_ptr(),
                MuseLinearWeight::Fp16 { weight, .. } => weight.as_ptr(),
            };
            let cublas_arc = Arc::clone(&self.cublas);
            let cublas = cublas_arc.lock().map_err(|_| {
                Sm75Error::Internal(
                    "CublasHandle mutex poisoned during Muse DFlash-2 propose".to_string(),
                )
            })?;

            if let Some(ref mut drafter) = self.dflash2 {
                let adaptive_ctrl = &mut self.adaptive_ctrl;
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

                let select_synced_draft_width = |ctrl: &mut MuseAdaptiveDraftController,
                                                 max_spec: usize,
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
                        ctrl.allowed_drafts(g_len)
                            .fitting(max_spec, |k| fits(k + 1))
                    } else {
                        ctrl.select_decision(&g_seq_ids, g_greedy, max_spec, fits)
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
                            .unwrap_or(local_width as u32) as usize
                    } else {
                        local_width
                    }
                };

                let max_spec = drafter.num_spec_tokens();
                let any_prefill = plan.sequences.iter().any(|s| s.is_prefill);
                let all_prefill = plan.sequences.iter().all(|s| s.is_prefill);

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
                        let aux_row_bytes = MUSE_DFLASH2_TARGET_LAYERS.len() * hidden_size * 2;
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
                        let seq_ids: Vec<u64> = plan.sequences.iter().map(|s| s.seq_id).collect();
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
                            adaptive_ctrl.observe_spec_step(
                                &seq_ids,
                                decode_greedy,
                                max_proposed,
                                &proposed_per_seq,
                                &accepted_per_seq,
                                shared_elapsed_ms,
                            );
                        } else {
                            adaptive_ctrl.observe_plain_step(
                                &seq_ids,
                                decode_greedy,
                                shared_elapsed_ms,
                            );
                        }
                    }
                    let all_indices: Vec<usize> = (0..num_seqs).collect();
                    let draft_width = select_synced_draft_width(
                        adaptive_ctrl,
                        max_spec,
                        refs.tp_sync,
                        &all_indices,
                    );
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
                        let pf_width = select_synced_draft_width(
                            adaptive_ctrl,
                            max_spec,
                            refs.tp_sync,
                            &pf_idx,
                        );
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
                        let dc_width = select_synced_draft_width(
                            adaptive_ctrl,
                            max_spec,
                            refs.tp_sync,
                            &dc_idx,
                        );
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
                }
                if let Some(old_id) = prev_owner {
                    if old_id != seq.seq_id && old_id != 0 {
                        self.adaptive_ctrl.remove_seq(old_id);
                    }
                }
                if seq.seq_id != 0 {
                    self.adaptive_ctrl.reset_seq(seq.seq_id);
                }
            }
            // PR #53: Re-hydrate cached prefix repetition-penalty history into `seq_seen_tokens`
            // on prefix-hit resumption so repetition_penalty matches uncached cold prefill.
            if !seq.penalty_prefix.is_empty() && self.seq_seen_tokens[swa_slot].is_empty() {
                for &ptok in &seq.penalty_prefix {
                    self.seq_seen_tokens[swa_slot].insert(ptok);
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
            let max_eff = muse_fa2_verify_decode_splits_with_waves(
                total_tokens,
                self.num_sms,
                false,
                self.split_kv_waves,
            )
            .max(muse_fa2_verify_decode_splits_with_waves(
                total_tokens,
                self.num_sms,
                is_long_ctx,
                self.split_kv_waves,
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
        self.eager_pins.record_in_flight(&self.stream)?;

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
                    MuseLinearWeight::Nvfp4(nv) => nv.repacked.as_ptr(),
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
                "MuseGlimmerGpuRunner::forward_step called with zero sequences".to_string(),
            ));
        }
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        if total_tokens == 0 {
            return Err(Sm75Error::InvalidConfig(
                "StepPlan has zero total tokens".to_string(),
            ));
        }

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

    fn execute_pool3_ops(&mut self, ops: &[Pool3OpKind]) -> Result<usize> {
        if ops.is_empty() {
            return Ok(0);
        }
        self.runtime.set_device(self.device_id)?;
        let mut executed = 0usize;
        for op in ops {
            match *op {
                Pool3OpKind::Save {
                    block_hash,
                    gdn_state_slot: swa_ring_slot,
                    ckpt_slot,
                    token_offset,
                    ..
                } => {
                    if swa_ring_slot >= 0 && ckpt_slot >= 0 {
                        let cslot = ckpt_slot as usize;
                        // PR #54 two-phase atomic staging: invalidate stale generation BEFORE DMA
                        // and publish `next_gen` + DFlash2 draft-ring snapshot only on success.
                        if cslot < self.swa_slot_generations.len() {
                            self.swa_slot_generations[cslot] = 0;
                        }
                        let next_gen = self.next_swa_page_generation.max(1);
                        self.next_swa_page_generation = next_gen.saturating_add(1).max(1);
                        if self.swa_ckpt_bank.save_from_swa_pool(
                            &self.runtime,
                            &self.stream,
                            &self.swa_pool,
                            self.max_swa_slots,
                            swa_ring_slot as usize,
                            cslot,
                            token_offset,
                            block_hash,
                        )? {
                            if cslot < self.swa_slot_generations.len() {
                                self.swa_slot_generations[cslot] = next_gen;
                            }
                            if self.dflash2.is_some() && block_hash != 0 {
                                self.dflash2_ring_ckpt.capture(DFlash2DraftRingSnapshot {
                                    block_hash,
                                    token_offset,
                                    ctx_len: token_offset,
                                    page_generation: next_gen,
                                    swa_ckpt_slot: ckpt_slot,
                                    ring_payload: Vec::new(),
                                });
                            }
                            executed += 1;
                        }
                    }
                }
                Pool3OpKind::Restore {
                    seq_id,
                    block_hash,
                    gdn_state_slot: swa_ring_slot,
                    ple_state_slot,
                    ckpt_slot,
                    token_offset,
                    from_host_payload,
                } => {
                    if ckpt_slot >= 0 {
                        let eff_token_offset =
                            resolve_muse_restore_token_offset(token_offset, ple_state_slot);
                        if self.swa_ckpt_bank.restore_to_swa_pool(
                            &self.runtime,
                            &self.stream,
                            &self.swa_pool,
                            self.max_swa_slots,
                            swa_ring_slot,
                            ckpt_slot as usize,
                            eff_token_offset,
                            block_hash,
                            from_host_payload,
                        )? {
                            let cslot = ckpt_slot as usize;
                            let slot_gen = self.swa_slot_generation(cslot);
                            let synced_ring = if block_hash != 0 {
                                self.dflash2_ring_ckpt
                                    .restore_checked(
                                        block_hash,
                                        eff_token_offset,
                                        (slot_gen > 0).then_some(slot_gen),
                                    )
                                    .map(|s| (s.page_generation, !s.ring_payload.is_empty()))
                            } else {
                                None
                            };
                            if let Some((restored_gen, _)) = synced_ring {
                                if slot_gen == 0 && cslot < self.swa_slot_generations.len() {
                                    self.swa_slot_generations[cslot] = restored_gen;
                                }
                            }
                            if swa_ring_slot >= 0 {
                                let slot = (swa_ring_slot as usize) % self.max_swa_slots;
                                let prev_owner = self.slot_owner[slot];
                                self.slot_owner[slot] = Some(seq_id);
                                self.seq_seen_tokens[slot].clear();
                                if let Some(old_id) = prev_owner {
                                    if old_id != seq_id && old_id != 0 {
                                        self.adaptive_ctrl.remove_seq(old_id);
                                    }
                                }
                                if seq_id != 0 {
                                    self.adaptive_ctrl.reset_seq(seq_id);
                                }
                                if let Some(ref mut drafter) = self.dflash2 {
                                    let can_keep_drafter_slot = synced_ring.is_some_and(
                                        |(_, has_payload)| has_payload || prev_owner == Some(seq_id),
                                    );
                                    if !can_keep_drafter_slot {
                                        drafter.reset_seq_slot(slot as u32);
                                    }
                                }
                            }
                            executed += 1;
                        }
                    }
                }
                Pool3OpKind::Evict {
                    block_hash,
                    ckpt_slot,
                } => {
                    if ckpt_slot >= 0 {
                        let cslot = ckpt_slot as usize;
                        if cslot < self.swa_slot_generations.len() {
                            self.swa_slot_generations[cslot] = 0;
                        }
                        let bh = (block_hash != 0).then_some(block_hash);
                        let spilled = self.swa_ckpt_bank.spill_slot_to_host(
                            &self.runtime,
                            &self.stream,
                            bh,
                            cslot,
                        )?;
                        if !spilled {
                            let _ = self.dflash2_ring_ckpt.evict_by_swa_slot(ckpt_slot);
                        }
                        if spilled {
                            executed += 1;
                        }
                    }
                }
            }
        }
        if executed > 0 {
            self.stream.synchronize()?;
        }
        Ok(executed)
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

    /// PR #23: Save or restore one TP rank's immutable SWA-2048 ring snapshot at a prompt boundary
    /// into/from the rank's `OnceLock<Vec<u8>>` plane in physical ring order (`cold_eq=True`).
    fn transfer_swa_boundary(
        &mut self,
        slot: i32,
        tokens: usize,
        payload: &std::sync::OnceLock<Vec<u8>>,
        save: bool,
    ) -> Result<bool> {
        let bytes = MuseV5SwaRingSnapshotMeta::new(
            self.swa_pool.num_layers(),
            self.swa_ring_cap,
            self.shard.kv_local,
            self.meta.head_dim,
        )
        .snapshot_bytes_for_context(tokens);
        if bytes == 0 || slot < 0 || slot as usize >= self.max_swa_slots {
            return Ok(false);
        }
        self.runtime.set_device(self.device_id)?;
        if !save {
            self.slot_owner[slot as usize] = None;
            self.graph_io.invalidate_bt_cache();
        }
        let mut host = Vec::new();
        let queued = if save {
            if payload.get().is_some() || host.try_reserve_exact(bytes).is_err() {
                return Ok(false);
            }
            host.resize(bytes, 0u8);
            self.visit_swa_slot(slot as usize, bytes, |src, range| unsafe {
                self.runtime
                    .memcpy_d2h_async(&mut host[range], src, &self.stream)
            })
        } else {
            let Some(data) = payload.get().filter(|data| data.len() == bytes) else {
                return Ok(false);
            };
            self.visit_swa_slot(slot as usize, bytes, |dst, range| unsafe {
                self.runtime
                    .memcpy_h2d_async(dst, &data[range], &self.stream)
            })
        };
        // Drain any successfully enqueued copies even on a later submission failure.
        self.stream.synchronize()?;
        queued?;
        Ok(!save || payload.set(host).is_ok())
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

/// Resolve effective expected `token_offset` for Muse `Pool3OpKind::Restore`:
/// prefers explicit `token_offset` (PR #53), falling back to legacy `ple_state_slot` only when
/// `token_offset == 0 && ple_state_slot > 0`.
#[inline]
pub(crate) fn resolve_muse_restore_token_offset(token_offset: u32, ple_state_slot: i32) -> u32 {
    if token_offset > 0 {
        token_offset
    } else if ple_state_slot > 0 {
        ple_state_slot as u32
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muse_restore_token_offset_prefers_explicit_pr53_field() {
        assert_eq!(resolve_muse_restore_token_offset(256, 128), 256);
        assert_eq!(resolve_muse_restore_token_offset(256, -1), 256);
        assert_eq!(resolve_muse_restore_token_offset(0, 128), 128);
        assert_eq!(resolve_muse_restore_token_offset(0, -1), 0);
        assert_eq!(resolve_muse_restore_token_offset(0, 0), 0);
    }

    #[test]
    fn muse_dflash2_ring_store_synchronizes_page_generation_and_eviction() {
        let mut store = DFlash2DraftRingCheckpointStore::new(2);
        assert!(store.capture(DFlash2DraftRingSnapshot {
            block_hash: 0xAA10,
            token_offset: 128,
            ctx_len: 128,
            page_generation: 7,
            swa_ckpt_slot: 0,
            ring_payload: Vec::new(),
        }));
        assert!(store.restore_checked(0xAA10, 128, Some(7)).is_some());
        assert!(store.restore_checked(0xAA10, 128, Some(8)).is_none());
        assert!(store.restore_checked(0xAA10, 256, Some(7)).is_none());
        assert_eq!(store.evict_by_swa_slot(0), 1);
        assert!(store.restore_checked(0xAA10, 128, Some(7)).is_none());
    }
}
