pub mod peer_kv;
//! Model graph orchestration (`Qwen4ExpModel`, `Qwen35Model`, `MuseGlimmerModel`) and full
//! speculative decoding suite (`MtpDrafter`, `DFlash2Drafter`, `DSparkDrafter`) for VLLM-SM75-RT.

pub mod common;
pub mod context;
pub mod models;
pub mod real_verify;
pub mod spec;

// 100% backward-compatible module facade aliases preserving all legacy import paths
// (`context.rs`, `real_verify.rs`, `sm75-engine`, `sm75-rt`, and integration tests).
pub use models::muse as muse_glimmer;
pub use models::qwen38 as qwen35;
pub use models::qwen4 as qwen4;
pub use models::qwen4 as qwen4_full;
pub use spec as spec_gpu;
pub use spec as spec_mtp;

/// Backward-compatible facade module preserving legacy `sm75_models::spec_dflash2::*` paths.
pub mod spec_dflash2 {
    pub use crate::common::gemm::*;
    pub use crate::common::weights::*;
    pub use crate::models::muse::adaptive_spec::*;
    pub use crate::spec::dflash2::*;
}

pub use common::weights::DeferredSyncDrop;
pub use context::{
    KvPoolAddrs, LayerExecRecord, ModelExecutionContext, P2pScratchBuffers, StepExecTrace,
    TpSyncState, DEFAULT_MOCK_ARENA_BYTES, DEFAULT_REAL_ARENA_BYTES, P2P_MAX_DECODE_TOKENS,
};
pub use models::muse::{
    compute_muse_tp_shard_layout, MuseGlimmerGpuRunner, MuseGlimmerModel, MuseGlimmerPackMeta,
    MuseRuntimeMeta, MuseTpShardLayout, MUSE_DFLASH2_TARGET_LAYERS,
};
pub use models::qwen38::{Qwen35Model, Qwen38FullGpuRunner, QWEN38_AUX_TARGET_LAYERS};
pub use models::qwen4::{
    is_real_safetensors_dir, Qwen4ExpModel, Qwen4FullGpuRunner, Qwen4Model, RealPleDiskTable,
    QWEN4_DFLASH2_TARGET_LAYERS, QWEN4_EOS_TOKEN_ID, QWEN4_PLE_LAYERS,
};
pub use real_verify::{
    try_load_aot_library, verify_real_weights_dir, KernelCheckEntry, NumericCheckStats,
    RealWeightVerifyReport,
};
pub use sm75_aot_sys::Sm75AotLibrary;
pub use sm75_loader::{
    host_malloc_trim, wait_pending_pack_commits, CheckpointKind, DetectedCheckpoint,
    RealCheckpointInspector,
};
pub use spec::{
    lossless_rejection_sample_step, sample_residual_distribution, DFlash2Drafter, DSparkDrafter,
    MtpDrafter, Qwen4SpecDrafterGpu, RecurrentRollbackTracker, SpecRuntimeRefs,
    DFLASH2_QWEN38_MASK_TOKEN_ID, DFLASH2_QWEN38_TARGET_LAYERS, DFLASH2_QWEN4_MASK_TOKEN_ID,
    DFLASH2_QWEN4_TARGET_LAYERS, DSPARK_DEFAULT_CONFIDENCE_ALPHA, DSPARK_DEFAULT_MARKOV_RANK,
    DSPARK_TARGET_LAYERS,
};

use sm75_core::{
    ModelArch, ModelForward, QuantScheme, Result, Sm75Config, SpecDrafter, SpecMode,
};
use sm75_cuda::CudaRuntime;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

pub const SUPPORTED_ARCH_COUNT: usize = 3;
pub const SUPPORTED_REAL_MODEL_COUNT: usize = 5;

/// Per-model structured load stage timings propagated through [`LoadedRealModel`] (Contract C-501).
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct ModelLoadTiming {
    /// Load source identifier (`"pack_v2"` or `"safetensors"`).
    pub load_source: String,
    /// Pack hydration or Safetensors I/O duration in milliseconds.
    pub pack_or_io_ms: f64,
    /// Host-to-device upload, quantization, and NVFP4 repack duration in milliseconds.
    pub h2d_quant_ms: f64,
    /// KV cache + recurrent pool allocation duration in milliseconds.
    pub kv_alloc_ms: f64,
}

#[derive(Debug, Default)]
struct StartupModelTimingStore {
    ple_ram_ms: f64,
    rank0_timing: Option<ModelLoadTiming>,
}

static STARTUP_MODEL_TIMINGS: OnceLock<Mutex<StartupModelTimingStore>> = OnceLock::new();

fn startup_model_timing_store() -> &'static Mutex<StartupModelTimingStore> {
    STARTUP_MODEL_TIMINGS.get_or_init(|| Mutex::new(StartupModelTimingStore::default()))
}

/// Reset process-level startup load timing accumulator before a fresh engine start.
pub fn reset_startup_model_timings() {
    if let Ok(mut guard) = startup_model_timing_store().lock() {
        guard.ple_ram_ms = 0.0;
        guard.rank0_timing = None;
    }
}

/// Record Layer-1 PLE/Engram RAM load duration (milliseconds).
pub fn record_ple_ram_ms(ms: f64) {
    if ms.is_finite() && ms >= 0.0 {
        if let Ok(mut guard) = startup_model_timing_store().lock() {
            guard.ple_ram_ms = guard.ple_ram_ms.max(ms);
        }
    }
}

/// Record rank-0 model runner load stage timings for startup telemetry consolidation.
pub fn record_rank0_model_load_timing(timing: &ModelLoadTiming) {
    if let Ok(mut guard) = startup_model_timing_store().lock() {
        guard.rank0_timing = Some(timing.clone());
    }
}

/// Read the most recent `(ple_ram_ms, Option<ModelLoadTiming>)` recorded during startup.
pub fn last_startup_model_timings() -> (f64, Option<ModelLoadTiming>) {
    startup_model_timing_store()
        .lock()
        .map(|g| (g.ple_ram_ms, g.rank0_timing.clone()))
        .unwrap_or((0.0, None))
}

/// Apply autoregressive 3D MRoPE decode offset (`mrope_position_delta`) to a linear token
/// position for RoPE kernels ONLY.
///
/// KV cache slots, `vis_len`, `seq_lens`, and QSA compressed-K ring/block addressing MUST stay
/// on linear token positions (`start_pos + j`). Clamped to `[0, i32::MAX]` so negative deltas
/// never underflow, and bit-exact identity (`pos`) when `mrope_position_delta == 0`.
#[inline]
pub fn rope_pos_with_delta(pos: i32, mrope_position_delta: i32) -> i32 {
    ((pos as i64) + (mrope_position_delta as i64)).clamp(0, i32::MAX as i64) as i32
}

/// Test-visible facade forwarding PR #22's `models::qwen38::config::q38_dense_table_start`
/// helper for integration tests without altering `models/qwen38/config.rs` visibility.
#[doc(hidden)]
#[inline]
pub fn q38_dense_table_start(slots: &[i32]) -> Option<usize> {
    crate::models::qwen38::config::q38_dense_table_start(slots)
}

/// Loaded real-weight GPU model runner paired with its allocated VRAM ledger and load timings.
pub struct LoadedRealModel {
    pub model: Box<dyn ModelForward>,
    pub allocated_kv_blocks: u64,
    pub allocated_swa_ckpt_slots: Option<usize>,
    pub weights_vram_bytes: u64,
    pub kv_vram_bytes: u64,
    pub load_source: String,
    pub pack_or_io_ms: f64,
    pub h2d_quant_ms: f64,
    pub kv_alloc_ms: f64,
}

impl LoadedRealModel {
    #[inline]
    pub fn allocated_swa_ckpt_slots(&self) -> Option<usize> {
        self.allocated_swa_ckpt_slots
    }

    #[inline]
    pub fn load_source(&self) -> &str {
        &self.load_source
    }

    #[inline]
    pub fn pack_or_io_ms(&self) -> f64 {
        self.pack_or_io_ms
    }

    #[inline]
    pub fn h2d_quant_ms(&self) -> f64 {
        self.h2d_quant_ms
    }

    #[inline]
    pub fn kv_alloc_ms(&self) -> f64 {
        self.kv_alloc_ms
    }

    #[inline]
    pub fn load_timing(&self) -> ModelLoadTiming {
        ModelLoadTiming {
            load_source: self.load_source.clone(),
            pack_or_io_ms: self.pack_or_io_ms,
            h2d_quant_ms: self.h2d_quant_ms,
            kv_alloc_ms: self.kv_alloc_ms,
        }
    }
}

impl std::fmt::Debug for LoadedRealModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedRealModel")
            .field("arch", &self.model.geometry().arch)
            .field("allocated_kv_blocks", &self.allocated_kv_blocks)
            .field("allocated_swa_ckpt_slots", &self.allocated_swa_ckpt_slots)
            .field("weights_vram_bytes", &self.weights_vram_bytes)
            .field("kv_vram_bytes", &self.kv_vram_bytes)
            .field("load_source", &self.load_source)
            .field("pack_or_io_ms", &self.pack_or_io_ms)
            .field("h2d_quant_ms", &self.h2d_quant_ms)
            .field("kv_alloc_ms", &self.kv_alloc_ms)
            .finish()
    }
}

/// Auto-detected model routing metadata parsed from a real Safetensors checkpoint directory.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AutoDetectedCheckpoint {
    pub kind: CheckpointKind,
    pub arch: Option<ModelArch>,
    pub quant: Option<QuantScheme>,
    pub is_draft: bool,
    pub num_layers: usize,
    pub num_experts: usize,
    pub has_mtp: bool,
    pub has_vision_encoder: bool,
    pub tensor_count: usize,
    pub shard_count: usize,
    pub missing_expected_tensors: Vec<String>,
}

/// Map a `CheckpointKind` to its canonical `(ModelArch, QuantScheme)` pair for serving models.
pub fn arch_and_quant_for_checkpoint(kind: CheckpointKind) -> Option<(ModelArch, QuantScheme)> {
    match kind {
        CheckpointKind::Qwen4Nvfp4 => Some((ModelArch::Qwen4Moe35BA3B, QuantScheme::Nvfp4Mixed)),
        CheckpointKind::Qwen4Fp8 => Some((ModelArch::Qwen4Moe35BA3B, QuantScheme::Fp8)),
        CheckpointKind::Qwen38Fp8 => Some((ModelArch::Qwen38Dense27B, QuantScheme::Fp8)),
        CheckpointKind::Qwen38Nvfp4 => Some((ModelArch::Qwen38Dense27B, QuantScheme::Nvfp4Mixed)),
        CheckpointKind::MuseGlimmerNvfp4 => {
            Some((ModelArch::MuseGlimmer15_30B, QuantScheme::Nvfp4Mixed))
        }
        CheckpointKind::DSparkDraft | CheckpointKind::Unknown => None,
    }
}

/// True when `(arch, quant)` corresponds to one of the 5 supported real-weight production models.
pub fn is_supported_real_model(arch: ModelArch, quant: QuantScheme) -> bool {
    matches!(
        (arch, quant),
        (ModelArch::Qwen4Moe35BA3B, QuantScheme::Nvfp4Mixed)
            | (ModelArch::Qwen4Moe35BA3B, QuantScheme::Fp8)
            | (ModelArch::Qwen38Dense27B, QuantScheme::Fp8)
            | (ModelArch::Qwen38Dense27B, QuantScheme::Nvfp4Mixed)
            | (ModelArch::MuseGlimmer15_30B, QuantScheme::Nvfp4Mixed)
    )
}

/// Lazily inspect a real Safetensors checkpoint directory via `RealCheckpointInspector`
/// to auto-route `(ModelArch, QuantScheme)` across all 4 production models and `DSparkDraft`.
pub fn auto_detect_checkpoint(model_dir: &Path) -> Result<AutoDetectedCheckpoint> {
    let inspector = RealCheckpointInspector::open(model_dir)?;
    let detected = inspector.detect_model_arch();
    let (arch, quant) = match arch_and_quant_for_checkpoint(detected.kind) {
        Some((a, q)) => (Some(a), Some(q)),
        None => (None, None),
    };
    Ok(AutoDetectedCheckpoint {
        kind: detected.kind,
        arch,
        quant,
        is_draft: detected.kind.is_draft(),
        num_layers: detected.num_layers,
        num_experts: detected.num_experts,
        has_mtp: detected.has_mtp,
        has_vision_encoder: detected.has_vision_encoder,
        tensor_count: detected.tensor_count,
        shard_count: detected.shard_count,
        missing_expected_tensors: detected.layer_binding_summary.missing_expected_tensors,
    })
}

/// Construct the concrete real-weight GPU runner matching `ctx.config.arch`.
pub fn build_real_model(ctx: ModelExecutionContext) -> Result<LoadedRealModel> {
    match ctx.config.arch {
        ModelArch::Qwen4Moe35BA3B => {
            let runner = Qwen4FullGpuRunner::load_from_checkpoint(ctx)?;
            let allocated_kv_blocks = runner.allocated_kv_blocks();
            let weights_vram_bytes = runner.weights_vram_bytes();
            let kv_vram_bytes = runner.kv_vram_bytes();
            let timing = runner.load_timing().clone();
            Ok(LoadedRealModel {
                model: Box::new(runner),
                allocated_kv_blocks,
                allocated_swa_ckpt_slots: None,
                weights_vram_bytes,
                kv_vram_bytes,
                load_source: timing.load_source,
                pack_or_io_ms: timing.pack_or_io_ms,
                h2d_quant_ms: timing.h2d_quant_ms,
                kv_alloc_ms: timing.kv_alloc_ms,
            })
        }
        ModelArch::Qwen38Dense27B => {
            let runner = Qwen38FullGpuRunner::load_from_checkpoint(ctx)?;
            let allocated_kv_blocks = runner.allocated_kv_blocks();
            let weights_vram_bytes = runner.weights_vram_bytes();
            let kv_vram_bytes = runner.kv_vram_bytes();
            let timing = runner.load_timing().clone();
            Ok(LoadedRealModel {
                model: Box::new(runner),
                allocated_kv_blocks,
                allocated_swa_ckpt_slots: None,
                weights_vram_bytes,
                kv_vram_bytes,
                load_source: timing.load_source,
                pack_or_io_ms: timing.pack_or_io_ms,
                h2d_quant_ms: timing.h2d_quant_ms,
                kv_alloc_ms: timing.kv_alloc_ms,
            })
        }
        ModelArch::MuseGlimmer15_30B => {
            let runner = MuseGlimmerGpuRunner::load_from_checkpoint(ctx)?;
            let allocated_kv_blocks = runner.allocated_kv_blocks();
            let allocated_swa_ckpt_slots = Some(runner.allocated_swa_ckpt_slots() as usize);
            let weights_vram_bytes = runner.weights_vram_bytes();
            let kv_vram_bytes = runner.kv_vram_bytes();
            let timing = runner.load_timing().clone();
            Ok(LoadedRealModel {
                model: Box::new(runner),
                allocated_kv_blocks,
                allocated_swa_ckpt_slots,
                weights_vram_bytes,
                kv_vram_bytes,
                load_source: timing.load_source,
                pack_or_io_ms: timing.pack_or_io_ms,
                h2d_quant_ms: timing.h2d_quant_ms,
                kv_alloc_ms: timing.kv_alloc_ms,
            })
        }
    }
}

/// Construct the concrete `ModelForward` implementation matching `ctx.config.arch`.
pub fn build_model(ctx: ModelExecutionContext) -> Result<Box<dyn ModelForward>> {
    match ctx.config.arch {
        ModelArch::Qwen4Moe35BA3B => Ok(Box::new(Qwen4ExpModel::new(ctx)?)),
        ModelArch::Qwen38Dense27B => Ok(Box::new(Qwen35Model::new(ctx)?)),
        ModelArch::MuseGlimmer15_30B => Ok(Box::new(MuseGlimmerModel::new(ctx)?)),
    }
}

/// Construct the configured speculative drafter (`MTP3/4`, `DFlash2-7`, or `DSpark-7`),
/// or `Ok(None)` when `config.spec_mode` is `SpecMode::Off`.
pub fn build_drafter(
    config: &Sm75Config,
    runtime: Arc<CudaRuntime>,
    aot: Option<Arc<Sm75AotLibrary>>,
) -> Result<Option<Box<dyn SpecDrafter>>> {
    match &config.spec_mode {
        SpecMode::Off => Ok(None),
        SpecMode::Mtp { num_spec_tokens } => Ok(Some(Box::new(MtpDrafter::new(
            config.arch,
            *num_spec_tokens,
            runtime,
            aot,
        )?))),
        SpecMode::DFlash2 {
            draft_model_path,
            num_spec_tokens,
            block_size,
        } => Ok(Some(Box::new(DFlash2Drafter::new(
            config.arch,
            draft_model_path.clone(),
            *num_spec_tokens,
            *block_size,
            runtime,
            aot,
        )?))),
        SpecMode::DSpark {
            draft_model_path,
            num_spec_tokens,
            block_size,
            confidence_alpha,
            markov_rank,
        } => Ok(Some(Box::new(DSparkDrafter::new(
            config.arch,
            draft_model_path.clone(),
            *num_spec_tokens,
            *block_size,
            *confidence_alpha,
            *markov_rank,
            runtime,
            aot,
        )?))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_core::{
        ForwardOutput, KvCacheDType, ParallelTopology, QuantScheme, SamplingParams, SequenceStep,
        StepPlan, VisionBatch,
    };
    use sm75_cuda::{
        nccl_capture_rejection_count, ThreadLocalCudaGraph, DEFAULT_MOCK_T10_MEM_BYTES,
    };
    use sm75_loader::{PinnedEngramTable, SafeDType};

    fn make_seq_step(seq_id: u64, tokens: Vec<u32>, context_len: u32, is_prefill: bool) -> SequenceStep {
        let len = tokens.len();
        SequenceStep {
            seq_id,
            token_ids: tokens,
            context_len,
            is_prefill,
            block_table: vec![0, 1],
            slot_mapping: (0..len as i64).collect(),
            gdn_state_slot: 0,
            ckpt_offset: if is_prefill { 16 } else { -1 },
            ckpt_slot: if is_prefill { 0 } else { -1 },
            draft_token_ids: Vec::new(),
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 32,
                ..Default::default()
            },
            vision_token_positions: Vec::new(),
            ..Default::default()
        }
    }

    #[test]
    fn qwen4_forward_step_runs_40_layers_ple_engram_watch_your_norms_and_zero_nccl_decode() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            moe_top_k: Some(4),
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 1,
            },
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        assert!(cfg.moe_norm_calibration);

        // Single-copy host-shared PLE/Engram table.
        let raw_engram = vec![0x3Cu8; 128 * 16 * 2];
        let engram = PinnedEngramTable::from_bytes(&rt, 128, 16, SafeDType::F16, &raw_engram).unwrap();
        let mut comms = rt.init_nccl_comms(&[0, 1, 2, 3]).unwrap();

        let ctx = ModelExecutionContext::new(cfg.clone(), 0, 0, Arc::clone(&rt), None)
            .unwrap()
            .with_engram_table(Arc::clone(&engram))
            .with_nccl_comm(comms.remove(0));
        let mut model = Qwen4ExpModel::new(ctx).unwrap();

        // 1. Eager prefill step (HC-SP active, Layer 2 PLE/Engram, 30 GDN chunked + 10 QSA + DCP2).
        let prefill_plan = StepPlan {
            step_id: 1,
            sequences: vec![make_seq_step(1, (10..26).collect(), 16, true)],
            total_tokens: 16,
            is_pure_decode: false,
            spec_k: 0,
            vision: None,
        };
        let prefill_out = model.forward_step(&prefill_plan).unwrap();
        assert_eq!(prefill_out.next_token_ids.len(), 1);
        assert_eq!(prefill_out.aux_hidden_layer_ids, QWEN4_DFLASH2_TARGET_LAYERS);

        let tr = model.last_trace();
        assert_eq!(tr.layer_records.len(), 40);
        assert_eq!(tr.gdn_layers_executed, 30);
        assert_eq!(tr.attn_layers_executed, 10);
        assert_eq!(tr.ple_layers_executed, vec![2]);
        assert_eq!(tr.aux_tapped_layers, QWEN4_DFLASH2_TARGET_LAYERS);
        assert_eq!(tr.dcp_reduce_calls, 10);
        assert_eq!(tr.gdn_checkpoints_exported, 1);
        assert!(tr.layer_records[0].ran_hc_sp_prefill);
        assert!(tr.layer_records[0].ran_moe_watch_your_norms);
        assert_eq!(tr.nccl_allreduce_calls, 40);
        assert_eq!(tr.p2p_allreduce_calls, 0);

        // 2. Decode step inside ThreadLocal CUDA Graph capture -> MUST use Direct UVA P2P, ZERO NCCL!
        let decode_plan = StepPlan {
            step_id: 2,
            sequences: vec![make_seq_step(1, vec![prefill_out.next_token_ids[0]], 17, false)],
            total_tokens: 1,
            is_pure_decode: true,
            spec_k: 0,
            vision: None,
        };
        let stream = rt.create_stream().unwrap();
        let mut graph = ThreadLocalCudaGraph::with_default_buckets(Arc::clone(&rt));
        let rejects_before = nccl_capture_rejection_count();
        let mut decode_out = None;
        graph
            .capture_bucket(1, &stream, |_s| {
                decode_out = Some(model.forward_step(&decode_plan)?);
                Ok(())
            })
            .unwrap();
        assert_eq!(nccl_capture_rejection_count(), rejects_before);
        assert!(decode_out.is_some());

        let tr_dec = model.last_trace();
        assert_eq!(tr_dec.p2p_allreduce_calls, 40);
        assert_eq!(tr_dec.nccl_allreduce_calls, 0);
        assert!(!tr_dec.layer_records[0].ran_hc_sp_prefill);
        assert!(tr_dec.layer_records[0].ran_gdn_recurrent);
        assert!(tr_dec.layer_records[3].ran_qsa_pipeline);
    }

    #[test]
    fn qwen4_multimodal_deepstack_and_mrope_3d_handling() {
        let rt = CudaRuntime::new_mock(2, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            topology: ParallelTopology::auto_for_gpus(2, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let ctx = ModelExecutionContext::new(cfg, 0, 0, rt, None).unwrap();
        let mut model = Qwen4ExpModel::new(ctx).unwrap();

        let mut seq = make_seq_step(7, vec![100, 101, 102, 103, 104, 105], 6, true);
        seq.vision_token_positions = vec![1, 2, 3, 4];
        let vision = VisionBatch {
            num_images: 1,
            tokens_per_image: vec![4],
            grid_thw: vec![[1, 4, 4]],
            patch_embeds_f16: vec![0x3C00; 4 * 16],
            deepstack_embeds: vec![(8, vec![0x3800; 64]), (16, vec![0x3A00; 64])],
            mrope_pos_ids: [
                vec![0, 1, 1, 1, 1, 2],
                vec![0, 0, 0, 1, 1, 2],
                vec![0, 0, 1, 0, 1, 2],
            ],
            mrope_position_delta: 0,
            mm_block_hashes: vec![[0x42u8; 32]],
        };

        let plan_with_vis = StepPlan {
            step_id: 1,
            sequences: vec![seq.clone()],
            total_tokens: 6,
            is_pure_decode: false,
            spec_k: 0,
            vision: Some(vision),
        };
        let out_vis = model.forward_step(&plan_with_vis).unwrap();
        assert!(model.last_trace().used_mrope_3d);
        assert_eq!(model.last_trace().deepstack_layers_injected, vec![8, 16]);
        assert!(model.last_trace().layer_records[8].ran_deepstack_inject);
        assert!(model.last_trace().layer_records[16].ran_deepstack_inject);

        // Compare against text-only run with identical tokens -> DeepStack + vision patch shifts output.
        let plan_text = StepPlan {
            step_id: 2,
            sequences: vec![seq],
            total_tokens: 6,
            is_pure_decode: false,
            spec_k: 0,
            vision: None,
        };
        let out_text = model.forward_step(&plan_text).unwrap();
        assert!(!model.last_trace().used_mrope_3d);
        assert!(model.last_trace().deepstack_layers_injected.is_empty());
        assert_ne!(out_vis.next_token_ids, out_text.next_token_ids);
    }

    #[test]
    fn qwen38_forward_step_runs_64_layers_flash_attn_and_aux_taps() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen38Dense27B,
            quant: QuantScheme::Fp8,
            kv_dtype: KvCacheDType::Fp8,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen38Dense27B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let ctx = ModelExecutionContext::new(cfg, 0, 0, rt, None).unwrap();
        let mut model = Qwen35Model::new(ctx).unwrap();

        let plan = StepPlan {
            step_id: 10,
            sequences: vec![make_seq_step(42, vec![500], 64, false)],
            total_tokens: 1,
            is_pure_decode: true,
            spec_k: 0,
            vision: None,
        };
        let out = model.forward_step(&plan).unwrap();
        assert_eq!(out.next_token_ids.len(), 1);
        assert_eq!(out.aux_hidden_layer_ids, QWEN38_AUX_TARGET_LAYERS);

        let tr = model.last_trace();
        assert_eq!(tr.layer_records.len(), 64);
        assert_eq!(tr.gdn_layers_executed, 48);
        assert_eq!(tr.attn_layers_executed, 16);
        assert_eq!(tr.aux_tapped_layers, QWEN38_AUX_TARGET_LAYERS);
        assert!(tr.layer_records[0].ran_dense_mlp);
        assert!(tr.layer_records[3].ran_flash_attn_causal);
        assert_eq!(model.last_aux_hidden_states().len(), 5);
    }

    #[test]
    fn mtp4_propose_local_argmax_verify_and_rollback() {
        let rt = CudaRuntime::new_mock(2, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut mtp = MtpDrafter::new(ModelArch::Qwen4Moe35BA3B, 4, Arc::clone(&rt), None)
            .unwrap()
            .with_mock_diverge_after(Some(2));
        assert!(mtp.hc_sp_enabled());
        assert_eq!(mtp.method_name(), "mtp");
        assert_eq!(mtp.num_draft_tokens(), 4);

        let (best_idx, prob) = mtp.draft_local_argmax(&[0.2, 3.5, -1.0, 0.4]);
        assert_eq!(best_idx, 1);
        assert!(prob > 0.85);

        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            topology: ParallelTopology::auto_for_gpus(2, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let mut model =
            Qwen4ExpModel::new(ModelExecutionContext::new(cfg, 0, 0, rt, None).unwrap()).unwrap();

        let probe_plan = StepPlan {
            step_id: 1,
            sequences: vec![make_seq_step(9, vec![777], 20, false)],
            total_tokens: 1,
            is_pure_decode: true,
            spec_k: 0,
            vision: None,
        };
        let proposals = mtp.propose(&probe_plan, &[777]).unwrap();
        assert_eq!(proposals.len(), 1);
        assert_eq!(proposals[0].draft_tokens.len(), 4);

        // Run target Qwen4 verification step over [777, d0, d1, d2, d3].
        let mut verify_seq = make_seq_step(9, vec![777], 24, false);
        verify_seq.token_ids.extend_from_slice(&proposals[0].draft_tokens);
        verify_seq.draft_token_ids = proposals[0].draft_tokens.clone();
        let verify_plan = StepPlan {
            step_id: 2,
            sequences: vec![verify_seq],
            total_tokens: 5,
            is_pure_decode: true,
            spec_k: 4,
            vision: None,
        };
        let target_out = model.forward_step(&verify_plan).unwrap();
        assert_eq!(target_out.next_token_ids.len(), 5);

        let verified = mtp.verify_and_accept(&proposals, &target_out).unwrap();
        assert_eq!(verified.len(), 1);
        // First 2 match (mock_diverge_after = Some(2)), 3rd diverges -> 2 accepted, 1 corrected bonus, 2 rejected!
        assert_eq!(verified[0].accepted_tokens.len(), 2);
        assert!(verified[0].bonus_token.is_some());
        assert_eq!(verified[0].rejected_count, 2);

        mtp.rollback_recurrent_state(&[9], &[verified[0].rejected_count])
            .unwrap();
        assert_eq!(mtp.rollback_tracker().total_rollbacks(), 1);
        assert_eq!(mtp.rollback_tracker().last_rewind_for(9), Some(2));
        assert_eq!(mtp.rollback_tracker().seq_depth(9), 2);
    }

    #[test]
    fn dflash2_7_propose_verify_and_gdn_ple_rollback() {
        let rt = CudaRuntime::new_mock(2, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut dflash_q4 = DFlash2Drafter::new(
            ModelArch::Qwen4Moe35BA3B,
            "/models/dflash2-qwen4".to_string(),
            7,
            8,
            Arc::clone(&rt),
            None,
        )
        .unwrap()
        .with_mock_diverge_after(None);
        assert_eq!(dflash_q4.target_layer_ids(), &DFLASH2_QWEN4_TARGET_LAYERS);
        assert_eq!(dflash_q4.mask_token_id(), DFLASH2_QWEN4_MASK_TOKEN_ID);
        assert_eq!(dflash_q4.block_size(), 8);
        assert_eq!(dflash_q4.num_draft_layers(), 5);

        let dflash_q38 = DFlash2Drafter::new(
            ModelArch::Qwen38Dense27B,
            "/models/dflash2-qwen38".to_string(),
            7,
            8,
            Arc::clone(&rt),
            None,
        )
        .unwrap();
        assert_eq!(dflash_q38.target_layer_ids(), &DFLASH2_QWEN38_TARGET_LAYERS);
        assert_eq!(dflash_q38.mask_token_id(), DFLASH2_QWEN38_MASK_TOKEN_ID);

        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            topology: ParallelTopology::auto_for_gpus(2, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let mut model =
            Qwen4ExpModel::new(ModelExecutionContext::new(cfg, 0, 0, rt, None).unwrap()).unwrap();

        let probe_plan = StepPlan {
            step_id: 1,
            sequences: vec![make_seq_step(11, vec![321], 30, false)],
            total_tokens: 1,
            is_pure_decode: true,
            spec_k: 0,
            vision: None,
        };
        let proposals = dflash_q4.propose(&probe_plan, &[321]).unwrap();
        assert_eq!(proposals[0].draft_tokens.len(), 7);
        assert_eq!(dflash_q4.grouped_conv_calls(), 5);
        assert_eq!(dflash_q4.block_attn_calls(), 5);

        let mut verify_seq = make_seq_step(11, vec![321], 37, false);
        verify_seq.token_ids.extend_from_slice(&proposals[0].draft_tokens);
        verify_seq.draft_token_ids = proposals[0].draft_tokens.clone();
        let verify_plan = StepPlan {
            step_id: 2,
            sequences: vec![verify_seq],
            total_tokens: 8,
            is_pure_decode: true,
            spec_k: 7,
            vision: None,
        };
        let target_out = model.forward_step(&verify_plan).unwrap();
        // With `mock_diverge_after(None)`, ALL 7 draft tokens match + 1 bonus token = 8 tokens!
        let vr = dflash_q4.verify_and_accept(&proposals, &target_out).unwrap();
        assert_eq!(vr[0].accepted_tokens.len(), 7);
        assert!(vr[0].bonus_token.is_some());
        assert_eq!(vr[0].rejected_count, 0);

        // Now force mismatch at pos 3 and verify exact rollback tracking.
        let mut mismatched_target = target_out.clone();
        mismatched_target.next_token_ids[3] = mismatched_target.next_token_ids[3].wrapping_add(99);
        let vr_rej = dflash_q4
            .verify_and_accept(&proposals, &mismatched_target)
            .unwrap();
        assert_eq!(vr_rej[0].accepted_tokens.len(), 3);
        assert_eq!(vr_rej[0].rejected_count, 4);
        dflash_q4
            .rollback_recurrent_state(&[11], &[vr_rej[0].rejected_count])
            .unwrap();
        assert_eq!(dflash_q4.rollback_tracker().last_rewind_for(11), Some(4));
    }

    #[test]
    fn dspark_7_lossless_rejection_sampling_preserves_exact_target_distribution() {
        // Mathematical verification of Leviathan et al. lossless speculative rejection sampling:
        // For arbitrary discrete distributions p_target and p_draft:
        //   P(out = x) = p_draft(x) * min(1, p_target(x) / p_draft(x))
        //              + (1 - alpha) * max(0, p_target(x) - p_draft(x)) / Z
        // MUST equal p_target(x) identically!
        let p_target = [0.10f32, 0.55, 0.25, 0.10];
        let p_draft = [0.40f32, 0.20, 0.30, 0.10];
        let support: Vec<(u32, f32, f32)> = (0..4)
            .map(|i| (i as u32, p_target[i], p_draft[i]))
            .collect();

        // Compute exact marginal probabilities via deterministic 2D midpoint quadrature over (u_accept, u_resample).
        let grid_a = 200usize;
        let grid_r = 200usize;
        let mut marginal = [0.0f64; 4];
        for d in 0..4 {
            let weight_d = p_draft[d] as f64;
            for ia in 0..grid_a {
                let u_a = (ia as f32 + 0.5) / (grid_a as f32);
                for ir in 0..grid_r {
                    let u_r = (ir as f32 + 0.5) / (grid_r as f32);
                    let (_acc, tok) = lossless_rejection_sample_step(
                        d as u32,
                        p_draft[d],
                        p_target[d],
                        &support,
                        u_a,
                        u_r,
                    );
                    marginal[tok as usize] += weight_d / ((grid_a * grid_r) as f64);
                }
            }
        }

        for i in 0..4 {
            let err = (marginal[i] - p_target[i] as f64).abs();
            assert!(
                err < 0.005,
                "lossless rejection sampling mismatch at token {i}: got {:.5}, expected {:.5}",
                marginal[i],
                p_target[i]
            );
        }

        // Verify residual distribution helper places zero probability where p_target <= p_draft.
        for step in 0..100 {
            let u = (step as f32 + 0.5) / 100.0;
            let idx = sample_residual_distribution(&p_target, &p_draft, u);
            assert_eq!(idx, 1, "only token 1 has p_target > p_draft (0.55 > 0.20)");
        }
    }

    #[test]
    fn dspark_7_confidence_gating_markov_propose_verify_and_rollback() {
        let rt = CudaRuntime::new_mock(2, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut dspark = DSparkDrafter::new(
            ModelArch::Qwen38Dense27B,
            "/models/dspark-7".to_string(),
            7,
            7,
            DSPARK_DEFAULT_CONFIDENCE_ALPHA,
            DSPARK_DEFAULT_MARKOV_RANK,
            Arc::clone(&rt),
            None,
        )
        .unwrap()
        .with_seed(12345)
        .with_confidence_threshold(0.45)
        .with_mock_diverge_after(Some(3));

        assert_eq!(dspark.target_layer_ids(), &DSPARK_TARGET_LAYERS);
        assert_eq!(dspark.markov_rank(), 256);
        assert!((dspark.confidence_head_alpha() - 1.0).abs() < 1e-6);

        let bias = dspark.markov_transition_bias(100, 200);
        assert!((-0.6..=0.6).contains(&bias));

        let probe_plan = StepPlan {
            step_id: 1,
            sequences: vec![make_seq_step(5, vec![900], 12, false)],
            total_tokens: 1,
            is_pure_decode: true,
            spec_k: 0,
            vision: None,
        };
        let proposals = dspark.propose(&probe_plan, &[900]).unwrap();
        assert_eq!(proposals.len(), 1);
        // Confidence-gated early stopping should halt once confidence drops below threshold after diverge!
        assert!(proposals[0].draft_tokens.len() < 7);
        assert!(dspark.early_stop_events() >= 1);

        // Build target output with low probability on position 1 to guarantee rejection + resampling.
        let k = proposals[0].draft_tokens.len();
        let mut target_ids = proposals[0].draft_tokens.clone();
        target_ids.push(1234); // bonus token
        if k >= 2 {
            target_ids[1] = target_ids[1].wrapping_add(77);
        }
        let target_out = ForwardOutput {
            next_token_ids: target_ids,
            target_probs: vec![1.0; k + 1],
            aux_hidden_layer_ids: QWEN38_AUX_TARGET_LAYERS.to_vec(),
            ..Default::default()
        };
        let vr = dspark.verify_and_accept(&proposals, &target_out).unwrap();
        assert_eq!(vr.len(), 1);
        assert!(vr[0].rejected_count > 0);
        assert!(dspark.rejection_resamples() >= 1);
        dspark
            .rollback_recurrent_state(&[5], &[vr[0].rejected_count])
            .unwrap();
        assert_eq!(
            dspark.rollback_tracker().last_rewind_for(5),
            Some(vr[0].rejected_count)
        );
    }

    #[test]
    fn factory_builds_all_models_and_drafters() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        for arch in [ModelArch::Qwen4Moe35BA3B, ModelArch::Qwen38Dense27B] {
            let mut cfg = Sm75Config {
                arch,
                topology: ParallelTopology::auto_for_gpus(4, arch, false),
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
            let model = build_model(
                ModelExecutionContext::new(cfg.clone(), 0, 0, Arc::clone(&rt), None).unwrap(),
            )
            .unwrap();
            assert_eq!(model.geometry().arch, arch);

            for (mode, expected_name) in [
                (SpecMode::Off, None),
                (SpecMode::Mtp { num_spec_tokens: 4 }, Some("mtp")),
                (
                    SpecMode::DFlash2 {
                        draft_model_path: "/tmp/dflash2".into(),
                        num_spec_tokens: 7,
                        block_size: 8,
                    },
                    Some("dflash2"),
                ),
                (
                    SpecMode::DSpark {
                        draft_model_path: "/tmp/dspark".into(),
                        num_spec_tokens: 7,
                        block_size: 7,
                        confidence_alpha: 1.0,
                        markov_rank: 256,
                    },
                    Some("dspark"),
                ),
            ] {
                cfg.spec_mode = mode;
                let drafter = build_drafter(&cfg, Arc::clone(&rt), None).unwrap();
                assert_eq!(drafter.as_ref().map(|d| d.method_name()), expected_name);
            }
        }
        // Also verify MuseGlimmer15_30B builds cleanly via factory `build_model`.
        let mut muse_cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
            ..Default::default()
        };
        muse_cfg.normalize_and_validate().unwrap();
        let muse_model = build_model(
            ModelExecutionContext::new(muse_cfg, 0, 0, Arc::clone(&rt), None).unwrap(),
        )
        .unwrap();
        assert_eq!(muse_model.geometry().arch, ModelArch::MuseGlimmer15_30B);
    }

    #[test]
    fn four_model_checkpoint_auto_route_mapping() {
        assert_eq!(SUPPORTED_ARCH_COUNT, 3);
        assert_eq!(SUPPORTED_REAL_MODEL_COUNT, 5);
        assert_eq!(
            arch_and_quant_for_checkpoint(CheckpointKind::Qwen4Nvfp4),
            Some((ModelArch::Qwen4Moe35BA3B, QuantScheme::Nvfp4Mixed))
        );
        assert_eq!(
            arch_and_quant_for_checkpoint(CheckpointKind::Qwen4Fp8),
            Some((ModelArch::Qwen4Moe35BA3B, QuantScheme::Fp8))
        );
        assert_eq!(
            arch_and_quant_for_checkpoint(CheckpointKind::Qwen38Fp8),
            Some((ModelArch::Qwen38Dense27B, QuantScheme::Fp8))
        );
        assert_eq!(
            arch_and_quant_for_checkpoint(CheckpointKind::Qwen38Nvfp4),
            Some((ModelArch::Qwen38Dense27B, QuantScheme::Nvfp4Mixed))
        );
        assert_eq!(
            arch_and_quant_for_checkpoint(CheckpointKind::MuseGlimmerNvfp4),
            Some((ModelArch::MuseGlimmer15_30B, QuantScheme::Nvfp4Mixed))
        );
        assert_eq!(arch_and_quant_for_checkpoint(CheckpointKind::DSparkDraft), None);
        assert_eq!(arch_and_quant_for_checkpoint(CheckpointKind::Unknown), None);

        for arch in [ModelArch::Qwen4Moe35BA3B, ModelArch::Qwen38Dense27B] {
            for quant in [QuantScheme::Nvfp4Mixed, QuantScheme::Fp8] {
                assert!(is_supported_real_model(arch, quant));
            }
        }
        assert!(is_supported_real_model(
            ModelArch::MuseGlimmer15_30B,
            QuantScheme::Nvfp4Mixed
        ));
        assert!(!is_supported_real_model(
            ModelArch::MuseGlimmer15_30B,
            QuantScheme::Fp8
        ));
    }
}
