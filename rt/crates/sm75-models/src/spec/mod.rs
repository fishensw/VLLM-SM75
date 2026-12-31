//! Unified speculative decoding core for VLLM-SM75-RT.
//!
//! Modular split replacing the legacy `spec.rs`, `spec_dflash2.rs`, `spec_gpu.rs`, and `spec_mtp.rs`:
//! - [`workspace`]: Shared GPU target verify workspace, `DeviceChainVerifyState`, P2P helpers,
//!   `SharedTargetLmHead`, `HotVocabNvfp4Head`, `SpecRuntimeRefs`, and `query_device_sm_count`.
//! - [`dflash2`]: Qwen4 & Muse `DFlash2` block-diffusion drafter (`Qwen4DFlash2GpuDrafter`).
//! - [`mtp_qwen4`]: Qwen4 native MoE/QSA `MTP4` drafter (`Qwen4MtpGpuDrafter`).
//! - [`mtp_qwen38`]: Qwen3.8 native dense `MTP3/MTP4` drafter (`Qwen38MtpGpuDrafter`).
//! - [`dspark_qwen38`]: Qwen3.8 5-layer `DSpark` drafter (`Qwen38DSparkGpuDrafter`).
//! - [`mock`]: CPU/mock speculative drafters (`MtpDrafter`, `DFlash2Drafter`, `DSparkDrafter`),
//!   exact lossless rejection sampling, and recurrent rollback tracking.
//!
//! NOTE (Wave 1B / B7-N6 & B7-N10): `MuseAdaptiveDraftController` (+ `DraftWidths`, `DraftHistory`,
//! `MuseDecodeMode`, `MuseDraftDecision`) was intentionally moved out of `spec::dflash2` to
//! Muse-owned `models/muse/adaptive_spec.rs`.

pub mod dflash2;
pub mod dspark_qwen38;
pub mod mock;
pub mod mtp_qwen38;
pub mod mtp_qwen4;
pub mod workspace;

// Re-export shared weight/GEMM types previously exposed by `spec_dflash2` for 100% facade compatibility.
pub use crate::common::weights::{SharedLmHeadInt8, SharedTargetNvfp4Embed};

// Re-export every public symbol from `mock` (legacy `spec.rs`).
pub use mock::{
    default_spec_mode_for_arch, lossless_rejection_sample_step, sample_residual_distribution,
    DFlash2Drafter, DSparkDrafter, MtpDrafter, RecurrentRollbackTracker,
    DFLASH2_MUSE_DEFAULT_BLOCK_SIZE, DFLASH2_MUSE_MASK_TOKEN_ID, DFLASH2_MUSE_TARGET_LAYERS,
    DFLASH2_QWEN38_MASK_TOKEN_ID, DFLASH2_QWEN38_TARGET_LAYERS, DFLASH2_QWEN4_MASK_TOKEN_ID,
    DFLASH2_QWEN4_TARGET_LAYERS, DSPARK_DEFAULT_CONFIDENCE_ALPHA, DSPARK_DEFAULT_MARKOV_RANK,
    DSPARK_TARGET_LAYERS,
};

// Re-export every public symbol from `workspace` (shared parts of legacy `spec_gpu.rs`).
pub use workspace::{
    query_device_sm_count, resolve_device_sm_count, DeviceChainPhase, DeviceChainVerifySpec,
    DeviceChainVerifyState, HotVocabNvfp4Head, SharedTargetLmHead, SpecRuntimeRefs,
    TargetWorkspace, TargetWorkspaceGraphRecord, SPEC_DEVICE_CHAIN_MAX_BATCH,
    SPEC_SHARED_VERIFY_WIDTHS,
};

// Re-export every public symbol from `dflash2` (legacy `spec_dflash2.rs`).
pub use dflash2::{
    env_dflash_adaptive, parse_dflash_adaptive_env_value, DFlash2DraftConfig, DFlash2QuantConfig,
    DFlash2TpSharding, MuseGlobalPagedRewind, MuseResidualCapturePlan, MuseRollbackPlan,
    MuseSeqRollbackSpec, MuseSwaRingRewind, Qwen4DFlash2GpuDrafter,
};

// Re-export every public symbol from `mtp_qwen4` (legacy `spec_mtp.rs`).
pub use mtp_qwen4::Qwen4MtpGpuDrafter;

// Re-export every public symbol from `mtp_qwen38` (legacy `spec_gpu.rs`).
pub use mtp_qwen38::Qwen38MtpGpuDrafter;

// Re-export every public symbol from `dspark_qwen38` (legacy `spec_gpu.rs`).
pub use dspark_qwen38::{
    DSparkYarnRopeConfig, Qwen38DSparkConfig, Qwen38DSparkGpuDrafter, DSPARK_CTX_CHUNK,
};

use sm75_aot_sys::Sm75AotLibrary;
use sm75_core::{DenseQuantMode, ModelArch, Result, Sm75Config, Sm75Error, SpecMode};
use sm75_cuda::CudaRuntime;
use sm75_loader::{AsyncPackWriter, LoadedGpuTensor};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

pub enum Qwen4SpecDrafterGpu {
    None,
    DFlash2(Box<Qwen4DFlash2GpuDrafter>),
    Mtp4(Box<Qwen4MtpGpuDrafter>),
}

impl std::fmt::Debug for Qwen4SpecDrafterGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None => write!(f, "Qwen4SpecDrafterGpu::None"),
            Self::DFlash2(d) => f.debug_tuple("Qwen4SpecDrafterGpu::DFlash2").field(d).finish(),
            Self::Mtp4(m) => f.debug_tuple("Qwen4SpecDrafterGpu::Mtp4").field(m).finish(),
        }
    }
}

impl Qwen4SpecDrafterGpu {
    /// Load the real GPU speculative drafter specified by `config.spec_mode` for this rank.
    pub fn load_for_config(
        config: &Sm75Config,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        aot: &Arc<Sm75AotLibrary>,
        max_num_seqs: usize,
    ) -> Result<Self> {
        match &config.spec_mode {
            SpecMode::Off => Ok(Self::None),
            SpecMode::DFlash2 {
                draft_model_path,
                num_spec_tokens,
                block_size,
            } => {
                let _ = aot;
                let mut drafter = Qwen4DFlash2GpuDrafter::load(
                    draft_model_path,
                    *num_spec_tokens,
                    *block_size,
                    rank,
                    world_size,
                    device_id,
                    runtime,
                    max_num_seqs,
                )?;
                drafter.set_graph_enabled(crate::context::cuda_graph_enabled_for_config(config));
                drafter.set_adaptive_enabled(crate::context::spec_adaptive_enabled_for_config(
                    config,
                ));
                Ok(Self::DFlash2(Box::new(drafter)))
            }
            SpecMode::Mtp { num_spec_tokens } => {
                let _ = aot;
                let drafter = Qwen4MtpGpuDrafter::load(
                    config,
                    *num_spec_tokens,
                    rank,
                    world_size,
                    device_id,
                    runtime,
                    max_num_seqs,
                )?;
                Ok(Self::Mtp4(Box::new(drafter)))
            }
            SpecMode::DSpark { .. } => Ok(Self::None),
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// Persist cached speculative drafter weights (`MTP4`) into `.sm75pack` v2 (Contract C-502).
    /// Returns `Ok(true)` when drafter tensors were written, `Ok(false)` otherwise.
    pub fn write_to_pack(
        &self,
        writer: &mut AsyncPackWriter,
        rank: u32,
        world_size: u32,
        ep: u32,
    ) -> Result<bool> {
        match self {
            Self::Mtp4(m) => {
                m.write_to_pack(writer, rank, world_size, ep)?;
                Ok(true)
            }
            Self::None | Self::DFlash2(_) => Ok(false),
        }
    }

    /// Attempt to hydrate a cached `MTP4` drafter directly from pre-streamed `.sm75pack` GPU buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_hydrate_mtp4_from_pack(
        meta_bytes: &[u8],
        gpu_map: &mut HashMap<String, LoadedGpuTensor>,
        config: &Sm75Config,
        num_spec_tokens: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
    ) -> Result<Option<Self>> {
        match Qwen4MtpGpuDrafter::try_hydrate_from_pack(
            meta_bytes,
            gpu_map,
            config,
            num_spec_tokens,
            rank,
            world_size,
            device_id,
            runtime,
            max_num_seqs,
        )? {
            Some(m) => Ok(Some(Self::Mtp4(Box::new(m)))),
            None => Ok(None),
        }
    }

    /// Number of draft tokens proposed per sequence (`0` for None, `7` for DFlash2, `4` for MTP4).
    #[inline]
    pub fn num_spec_tokens(&self) -> usize {
        match self {
            Self::None => 0,
            Self::DFlash2(d) => d.num_spec_tokens(),
            Self::Mtp4(m) => m.num_spec_tokens(),
        }
    }

    #[inline]
    pub fn weights_vram_bytes(&self) -> u64 {
        match self {
            Self::None => 0,
            Self::DFlash2(d) => d.weights_vram_bytes(),
            Self::Mtp4(m) => m.weights_vram_bytes(),
        }
    }

    #[inline]
    pub fn needs_dflash_aux(&self) -> bool {
        matches!(self, Self::DFlash2(_))
    }

    #[inline]
    pub fn needs_mtp_multi_hidden(&self) -> bool {
        matches!(self, Self::Mtp4(_))
    }

    /// Append prefill chunk target auxiliary / MTP multi-stream hidden states into the active
    /// drafter's KV ring (DFlash2 5-layer SWA or MTP4 2-stage KV-only prefill).
    #[allow(clippy::too_many_arguments)]
    pub fn on_prefill_context(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        seq_start_positions: &[u32],
        seq_token_counts: &[u32],
        d_dflash_aux: *const c_void,
    ) -> Result<()> {
        match self {
            Self::DFlash2(d) => d.on_prefill_context(
                refs,
                seq_slots,
                seq_start_positions,
                seq_token_counts,
                d_dflash_aux,
            ),
            Self::Mtp4(m) => m.on_prefill_context(
                refs,
                seq_slots,
                seq_start_positions,
                seq_token_counts,
                d_dflash_aux,
            ),
            Self::None => Ok(()),
        }
    }

    /// Append prefill chunk context with optional flat prompt `token_ids` for exact `#1994`
    /// offset-successor `(h_t, tok_{t+1})` MTP4 pairing.
    #[allow(clippy::too_many_arguments)]
    pub fn on_prefill_context_with_tokens(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        seq_start_positions: &[u32],
        seq_token_counts: &[u32],
        d_aux_or_mtp_hidden: *const c_void,
        all_token_ids: Option<&[u32]>,
    ) -> Result<()> {
        match self {
            Self::DFlash2(d) => d.on_prefill_context(
                refs,
                seq_slots,
                seq_start_positions,
                seq_token_counts,
                d_aux_or_mtp_hidden,
            ),
            Self::Mtp4(m) => m.on_prefill_context_with_tokens(
                refs,
                seq_slots,
                seq_start_positions,
                seq_token_counts,
                d_aux_or_mtp_hidden,
                all_token_ids,
            ),
            Self::None => Ok(()),
        }
    }

    /// Reset per-sequence drafter KV ring state when a sequence slot is recycled or restarted.
    pub fn reset_seq_slot(&mut self, seq_slot: u32) {
        match self {
            Self::DFlash2(d) => d.reset_seq_slot(seq_slot),
            Self::Mtp4(m) => m.reset_seq_slot(seq_slot),
            Self::None => {}
        }
    }

    /// Attach or clear an optional NVFP4 Hot-Vocab draft LM head (`sm75_lm_head_hot_vocab_nvfp4`).
    pub fn set_hot_vocab_head(&mut self, head: Option<HotVocabNvfp4Head>) {
        if let Self::Mtp4(m) = self {
            m.set_hot_vocab_head(head);
        }
    }

    /// Inspect the active drafter's `B=1..4` device-chained speculative verify state.
    #[inline]
    pub fn device_chain_state(&self) -> Option<&DeviceChainVerifyState> {
        match self {
            Self::DFlash2(d) => Some(d.device_chain_state()),
            Self::Mtp4(m) => Some(m.device_chain_state()),
            Self::None => None,
        }
    }

    /// Total shared graph workspace scratch bytes reused across verify widths (`1/2/3/5/8/16`).
    #[inline]
    pub fn shared_workspace_bytes(&self) -> u64 {
        match self {
            Self::DFlash2(d) => d.shared_graph_workspace_bytes(),
            Self::Mtp4(m) => m.shared_workspace_bytes(),
            Self::None => 0,
        }
    }

    /// On-device pointer `(ptr, batch_size, draft_width)` of the latest `B=1..4` chained draft output.
    #[inline]
    pub fn last_device_draft_tokens_ptr(&self) -> (*const i32, usize, usize) {
        match self {
            Self::DFlash2(d) => d.last_device_draft_tokens_ptr(),
            Self::Mtp4(m) => m.last_device_draft_tokens_ptr(),
            Self::None => (std::ptr::null(), 0, 0),
        }
    }

    /// Propose `num_spec_tokens()` draft token IDs per sequence immediately after a target step.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        bonus_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_dflash_aux: *const c_void,
        d_mtp_multi_hidden: *const c_void,
    ) -> Result<Vec<Vec<u32>>> {
        match self {
            Self::None => Ok(vec![Vec::new(); seq_slots.len()]),
            Self::DFlash2(d) => d.propose_after_step(
                refs,
                seq_slots,
                bonus_tokens,
                next_positions,
                row_offsets,
                committed_counts,
                d_dflash_aux,
            ),
            Self::Mtp4(m) => m.propose_after_step(
                refs,
                seq_slots,
                bonus_tokens,
                next_positions,
                row_offsets,
                committed_counts,
                d_mtp_multi_hidden,
            ),
        }
    }
}

/* ========================================================================= */
/* Shared GPU Collective & Vocab-Parallel Embedding Helpers                  */
/* ========================================================================= */

/// Contract C-102.5 / C-106: 100% lossless 16B vectorized FP16 -> FP32 peer partial sum
/// via `aot.dflash_sum_peer_fp16(...)` with graceful fallback when the AOT symbol is absent.
///
/// # Safety
/// Callers must ensure every pointer in `peer_ptrs[0..num_peers]` is already synchronized and
/// readable for at least `num_elems` FP16 elements on `refs.stream`, and `out_fp16` is writable.

pub enum MtpGpuDrafter {
    Qwen4(Box<Qwen4MtpGpuDrafter>),
    Qwen38(Box<Qwen38MtpGpuDrafter>),
}

impl std::fmt::Debug for MtpGpuDrafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Qwen4(m) => f.debug_tuple("MtpGpuDrafter::Qwen4").field(m).finish(),
            Self::Qwen38(m) => f.debug_tuple("MtpGpuDrafter::Qwen38").field(m).finish(),
        }
    }
}

impl MtpGpuDrafter {
    /// Auto-detect architecture and load native `mtp.layers.0.*` for `MTP3` or `MTP4`.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        config: &Sm75Config,
        num_spec_tokens: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
    ) -> Result<Self> {
        Self::load_with_quant(
            config,
            num_spec_tokens,
            rank,
            world_size,
            device_id,
            runtime,
            max_num_seqs,
            config.dense_quant,
            config.int8_sqnr_min_db,
            true,
            query_device_sm_count(runtime, device_id),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_quant(
        config: &Sm75Config,
        num_spec_tokens: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
        dense_quant: DenseQuantMode,
        int8_sqnr_min_db: f32,
        has_humming_int8: bool,
        num_sms: u32,
    ) -> Result<Self> {
        match config.arch {
            ModelArch::Qwen4Moe35BA3B => {
                let d = Qwen4MtpGpuDrafter::load(
                    config,
                    num_spec_tokens,
                    rank,
                    world_size,
                    device_id,
                    runtime,
                    max_num_seqs,
                )?;
                Ok(Self::Qwen4(Box::new(d)))
            }
            ModelArch::Qwen38Dense27B => {
                let d = Qwen38MtpGpuDrafter::load_with_quant(
                    config,
                    num_spec_tokens,
                    rank,
                    world_size,
                    device_id,
                    runtime,
                    max_num_seqs,
                    dense_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    num_sms,
                )?;
                Ok(Self::Qwen38(Box::new(d)))
            }
            ModelArch::MuseGlimmer15_30B => Err(Sm75Error::InvalidConfig(
                "Muse-Glimmer-1.5-30B has no built-in MTP head; please use DFlash-2 (SpecMode::DFlash2 with meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)".to_string(),
            )),
        }
    }

    pub fn set_shared_lm_head(&mut self, lm_head: SharedTargetLmHead) {
        if let Self::Qwen38(m) = self {
            m.set_shared_lm_head(lm_head);
        }
    }

    pub fn set_hot_vocab_head(&mut self, head: Option<HotVocabNvfp4Head>) {
        match self {
            Self::Qwen4(m) => m.set_hot_vocab_head(head),
            Self::Qwen38(m) => m.set_hot_vocab_head(head),
        }
    }

    pub fn set_supergraph_enabled(&mut self, enabled: bool) {
        match self {
            Self::Qwen4(m) => m.set_supergraph_enabled(enabled),
            Self::Qwen38(m) => m.set_supergraph_enabled(enabled),
        }
    }

    #[inline]
    pub fn num_spec_tokens(&self) -> usize {
        match self {
            Self::Qwen4(m) => m.num_spec_tokens(),
            Self::Qwen38(m) => m.num_spec_tokens(),
        }
    }

    #[inline]
    pub fn weights_vram_bytes(&self) -> u64 {
        match self {
            Self::Qwen4(m) => m.weights_vram_bytes(),
            Self::Qwen38(m) => m.weights_vram_bytes(),
        }
    }

    pub fn reset_seq_slot(&mut self, seq_slot: u32) {
        match self {
            Self::Qwen4(m) => m.reset_seq_slot(seq_slot),
            Self::Qwen38(m) => m.reset_seq_slot(seq_slot),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn on_prefill_context(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        seq_start_positions: &[u32],
        seq_token_counts: &[u32],
        d_target_hidden: *const c_void,
    ) -> Result<()> {
        self.on_prefill_context_with_tokens(
            refs,
            seq_slots,
            seq_start_positions,
            seq_token_counts,
            d_target_hidden,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn on_prefill_context_with_tokens(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        seq_start_positions: &[u32],
        seq_token_counts: &[u32],
        d_target_hidden: *const c_void,
        all_token_ids: Option<&[u32]>,
    ) -> Result<()> {
        match self {
            Self::Qwen4(m) => m.on_prefill_context_with_tokens(
                refs,
                seq_slots,
                seq_start_positions,
                seq_token_counts,
                d_target_hidden,
                all_token_ids,
            ),
            Self::Qwen38(m) => m.on_prefill_context_with_tokens(
                refs,
                seq_slots,
                seq_start_positions,
                seq_token_counts,
                d_target_hidden,
                all_token_ids,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        bonus_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_target_hidden: *const c_void,
    ) -> Result<Vec<Vec<u32>>> {
        self.propose_after_step_with_tokens(
            refs,
            seq_slots,
            bonus_tokens,
            next_positions,
            row_offsets,
            committed_counts,
            d_target_hidden,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step_with_tokens(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        bonus_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_target_hidden: *const c_void,
        all_token_ids: Option<&[u32]>,
    ) -> Result<Vec<Vec<u32>>> {
        match self {
            Self::Qwen4(m) => m.propose_after_step(
                refs,
                seq_slots,
                bonus_tokens,
                next_positions,
                row_offsets,
                committed_counts,
                d_target_hidden,
            ),
            Self::Qwen38(m) => m.propose_after_step_with_tokens(
                refs,
                seq_slots,
                bonus_tokens,
                next_positions,
                row_offsets,
                committed_counts,
                d_target_hidden,
                all_token_ids,
            ),
        }
    }
}

/// Worker-colocated GPU speculative drafter attached to `Qwen38FullGpuRunner`
/// (`DSpark-7` or `MTP3`/`MTP4`).
pub enum Qwen38SpecDrafterGpu {
    None,
    DSpark(Box<Qwen38DSparkGpuDrafter>),
    Mtp(Box<MtpGpuDrafter>),
}

impl std::fmt::Debug for Qwen38SpecDrafterGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None => write!(f, "Qwen38SpecDrafterGpu::None"),
            Self::DSpark(d) => f.debug_tuple("Qwen38SpecDrafterGpu::DSpark").field(d).finish(),
            Self::Mtp(m) => f.debug_tuple("Qwen38SpecDrafterGpu::Mtp").field(m).finish(),
        }
    }
}

impl Qwen38SpecDrafterGpu {
    #[allow(clippy::too_many_arguments)]
    pub fn load_for_config(
        config: &Sm75Config,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        has_humming_int8: bool,
        num_sms: u32,
        max_num_seqs: usize,
    ) -> Result<Self> {
        match &config.spec_mode {
            SpecMode::Off => Ok(Self::None),
            SpecMode::DSpark {
                draft_model_path,
                num_spec_tokens,
                block_size,
                confidence_alpha,
                markov_rank,
            } => {
                let d = Qwen38DSparkGpuDrafter::load_with_quant(
                    draft_model_path,
                    *num_spec_tokens,
                    *block_size,
                    *confidence_alpha,
                    *markov_rank,
                    rank,
                    world_size,
                    device_id,
                    runtime,
                    max_num_seqs,
                    config.dense_quant,
                    config.int8_sqnr_min_db,
                    has_humming_int8,
                    num_sms,
                )?;
                Ok(Self::DSpark(Box::new(d)))
            }
            SpecMode::Mtp { num_spec_tokens } => {
                let m = MtpGpuDrafter::load_with_quant(
                    config,
                    *num_spec_tokens,
                    rank,
                    world_size,
                    device_id,
                    runtime,
                    max_num_seqs,
                    config.dense_quant,
                    config.int8_sqnr_min_db,
                    has_humming_int8,
                    num_sms,
                )?;
                Ok(Self::Mtp(Box::new(m)))
            }
            SpecMode::DFlash2 {
                draft_model_path,
                num_spec_tokens,
                block_size,
            } => {
                let d = Qwen38DSparkGpuDrafter::load_with_quant(
                    draft_model_path,
                    *num_spec_tokens,
                    *block_size,
                    DSPARK_DEFAULT_CONFIDENCE_ALPHA,
                    DSPARK_DEFAULT_MARKOV_RANK,
                    rank,
                    world_size,
                    device_id,
                    runtime,
                    max_num_seqs,
                    config.dense_quant,
                    config.int8_sqnr_min_db,
                    has_humming_int8,
                    num_sms,
                )?;
                Ok(Self::DSpark(Box::new(d)))
            }
        }
    }

    pub fn set_shared_lm_head(&mut self, lm_head: SharedTargetLmHead) {
        match self {
            Self::DSpark(d) => d.set_shared_lm_head(lm_head),
            Self::Mtp(m) => m.set_shared_lm_head(lm_head),
            Self::None => {}
        }
    }

    /// Persist attached `Qwen38SpecDrafterGpu` (`DSpark` or `Qwen38 MTP`) into `.sm75pack` v2.
    /// Returns `Ok(Some(kind_tag))` when drafter weights were written (`"dspark"` or `"q38_mtp"`).
    pub fn write_to_pack(
        &self,
        writer: &mut AsyncPackWriter,
        rank: u32,
        world_size: u32,
        ep: u32,
    ) -> Result<Option<&'static str>> {
        match self {
            Self::DSpark(d) => {
                d.write_to_pack(writer, rank, world_size)?;
                Ok(Some("dspark"))
            }
            Self::Mtp(m) => match m.as_ref() {
                MtpGpuDrafter::Qwen38(q) => {
                    q.write_to_pack(writer, rank, world_size)?;
                    Ok(Some("q38_mtp"))
                }
                MtpGpuDrafter::Qwen4(q4) => {
                    q4.write_to_pack(writer, rank, world_size, ep)?;
                    Ok(Some("mtp4"))
                }
            },
            Self::None => Ok(None),
        }
    }

    /// Attempt to hydrate `Qwen38SpecDrafterGpu` directly from `.sm75pack` v2 GPU buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_hydrate_from_pack(
        spec_kind: &str,
        meta_bytes: &[u8],
        gpu_map: &mut HashMap<String, LoadedGpuTensor>,
        config: &Sm75Config,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        has_humming_int8: bool,
        num_sms: u32,
        max_num_seqs: usize,
    ) -> Result<Option<Self>> {
        match (&config.spec_mode, spec_kind) {
            (
                SpecMode::DSpark {
                    num_spec_tokens,
                    block_size,
                    confidence_alpha,
                    markov_rank,
                    ..
                },
                "dspark",
            ) => Ok(Qwen38DSparkGpuDrafter::try_hydrate_from_pack(
                meta_bytes,
                gpu_map,
                *num_spec_tokens,
                *block_size,
                *confidence_alpha,
                *markov_rank,
                rank,
                world_size,
                device_id,
                runtime,
                max_num_seqs,
                has_humming_int8,
                num_sms,
            )?
            .map(|d| Self::DSpark(Box::new(d)))),
            (
                SpecMode::DFlash2 {
                    num_spec_tokens,
                    block_size,
                    ..
                },
                "dspark",
            ) => Ok(Qwen38DSparkGpuDrafter::try_hydrate_from_pack(
                meta_bytes,
                gpu_map,
                *num_spec_tokens,
                *block_size,
                DSPARK_DEFAULT_CONFIDENCE_ALPHA,
                DSPARK_DEFAULT_MARKOV_RANK,
                rank,
                world_size,
                device_id,
                runtime,
                max_num_seqs,
                has_humming_int8,
                num_sms,
            )?
            .map(|d| Self::DSpark(Box::new(d)))),
            (SpecMode::Mtp { num_spec_tokens }, "q38_mtp") => {
                Ok(Qwen38MtpGpuDrafter::try_hydrate_from_pack(
                    meta_bytes,
                    gpu_map,
                    *num_spec_tokens,
                    rank,
                    world_size,
                    device_id,
                    runtime,
                    max_num_seqs,
                    has_humming_int8,
                    num_sms,
                )?
                .map(|mut m| {
                    m.set_supergraph_enabled(crate::context::cuda_graph_enabled_for_config(config));
                    Self::Mtp(Box::new(MtpGpuDrafter::Qwen38(Box::new(m))))
                }))
            }
            _ => Ok(None),
        }
    }

    pub fn set_hot_vocab_head(&mut self, head: Option<HotVocabNvfp4Head>) {
        if let Self::Mtp(m) = self {
            m.set_hot_vocab_head(head);
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    pub fn num_spec_tokens(&self) -> usize {
        match self {
            Self::None => 0,
            Self::DSpark(d) => d.num_spec_tokens(),
            Self::Mtp(m) => m.num_spec_tokens(),
        }
    }

    #[inline]
    pub fn weights_vram_bytes(&self) -> u64 {
        match self {
            Self::None => 0,
            Self::DSpark(d) => d.weights_vram_bytes(),
            Self::Mtp(m) => m.weights_vram_bytes(),
        }
    }

    #[inline]
    pub fn needs_dspark_aux(&self) -> bool {
        matches!(self, Self::DSpark(_))
    }

    #[inline]
    pub fn needs_mtp_hidden(&self) -> bool {
        matches!(self, Self::Mtp(_))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn on_prefill_context(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        seq_start_positions: &[u32],
        seq_token_counts: &[u32],
        d_dspark_aux: *const c_void,
    ) -> Result<()> {
        match self {
            Self::DSpark(d) => d.on_prefill_context(
                refs,
                seq_slots,
                seq_start_positions,
                seq_token_counts,
                d_dspark_aux,
            ),
            Self::Mtp(m) => m.on_prefill_context(
                refs,
                seq_slots,
                seq_start_positions,
                seq_token_counts,
                d_dspark_aux,
            ),
            Self::None => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn on_prefill_context_with_tokens(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        seq_start_positions: &[u32],
        seq_token_counts: &[u32],
        d_aux_or_mtp_hidden: *const c_void,
        all_token_ids: Option<&[u32]>,
    ) -> Result<()> {
        match self {
            Self::DSpark(d) => d.on_prefill_context(
                refs,
                seq_slots,
                seq_start_positions,
                seq_token_counts,
                d_aux_or_mtp_hidden,
            ),
            Self::Mtp(m) => m.on_prefill_context_with_tokens(
                refs,
                seq_slots,
                seq_start_positions,
                seq_token_counts,
                d_aux_or_mtp_hidden,
                all_token_ids,
            ),
            Self::None => Ok(()),
        }
    }

    pub fn reset_seq_slot(&mut self, seq_slot: u32) {
        match self {
            Self::DSpark(d) => d.reset_seq_slot(seq_slot),
            Self::Mtp(m) => m.reset_seq_slot(seq_slot),
            Self::None => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        bonus_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_dspark_aux: *const c_void,
        d_mtp_hidden: *const c_void,
    ) -> Result<Vec<Vec<u32>>> {
        self.propose_after_step_with_tokens(
            refs,
            seq_slots,
            bonus_tokens,
            next_positions,
            row_offsets,
            committed_counts,
            d_dspark_aux,
            d_mtp_hidden,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step_with_tokens(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        bonus_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_dspark_aux: *const c_void,
        d_mtp_hidden: *const c_void,
        all_token_ids: Option<&[u32]>,
    ) -> Result<Vec<Vec<u32>>> {
        match self {
            Self::None => Ok(vec![Vec::new(); seq_slots.len()]),
            Self::DSpark(d) => d.propose_after_step(
                refs,
                seq_slots,
                bonus_tokens,
                next_positions,
                row_offsets,
                committed_counts,
                d_dspark_aux,
            ),
            Self::Mtp(m) => m.propose_after_step_with_tokens(
                refs,
                seq_slots,
                bonus_tokens,
                next_positions,
                row_offsets,
                committed_counts,
                d_mtp_hidden,
                all_token_ids,
            ),
        }
    }
}

/// Worker-colocated GPU speculative drafter attached to `MuseGlimmerFullGpuRunner`
/// (native 5-layer SWA-2048 `W4A16_NVFP4` DFlash-2 assistant with adaptive draft controller).
pub enum MuseSpecDrafterGpu {
    None,
    DFlash2(Box<Qwen4DFlash2GpuDrafter>),
}

impl std::fmt::Debug for MuseSpecDrafterGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None => write!(f, "MuseSpecDrafterGpu::None"),
            Self::DFlash2(d) => f.debug_tuple("MuseSpecDrafterGpu::DFlash2").field(d).finish(),
        }
    }
}

impl MuseSpecDrafterGpu {
    /// Load the real GPU speculative drafter for `ModelArch::MuseGlimmer15_30B`.
    /// Mounts `DFlash2` (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`) and returns a clear
    /// error guiding callers to DFlash-2 if `SpecMode::Mtp` or `SpecMode::DSpark` is requested.
    #[allow(clippy::too_many_arguments)]
    pub fn load_for_config(
        config: &Sm75Config,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        aot: Option<&Sm75AotLibrary>,
        num_sms: u32,
        max_num_seqs: usize,
    ) -> Result<Self> {
        match &config.spec_mode {
            SpecMode::Off => Ok(Self::None),
            SpecMode::DFlash2 {
                draft_model_path,
                num_spec_tokens,
                block_size,
            } => {
                let mut drafter = Qwen4DFlash2GpuDrafter::load_with_quant_and_aot(
                    draft_model_path,
                    *num_spec_tokens,
                    *block_size,
                    rank,
                    world_size,
                    device_id,
                    runtime,
                    aot,
                    max_num_seqs,
                    config.dense_quant,
                    config.lm_head_quant,
                    config.int8_sqnr_min_db,
                    true,
                    num_sms,
                )?;
                drafter.set_graph_enabled(crate::context::cuda_graph_enabled_for_config(config));
                drafter.set_adaptive_enabled(crate::context::spec_adaptive_enabled_for_config(
                    config,
                ));
                Ok(Self::DFlash2(Box::new(drafter)))
            }
            SpecMode::Mtp { .. } => Err(Sm75Error::InvalidConfig(
                "Muse-Glimmer-1.5-30B has no built-in MTP head; please use DFlash-2 (SpecMode::DFlash2 with meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)".to_string(),
            )),
            SpecMode::DSpark { .. } => Err(Sm75Error::InvalidConfig(
                "Muse-Glimmer-1.5-30B uses DFlash-2 (Muse-Glimmer-1.5-30B-NVFP4-assistant), not DSpark; please use SpecMode::DFlash2".to_string(),
            )),
        }
    }

    pub fn set_shared_lm_head(&mut self, lm_head: SharedTargetLmHead) {
        if let Self::DFlash2(d) = self {
            d.set_shared_target_lm_head(lm_head);
        }
    }

    pub fn set_shared_nvfp4_embed(&mut self, embed: Option<SharedTargetNvfp4Embed>) {
        if let Self::DFlash2(d) = self {
            d.set_shared_nvfp4_embed(embed);
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    pub fn num_spec_tokens(&self) -> usize {
        match self {
            Self::None => 0,
            Self::DFlash2(d) => d.num_spec_tokens(),
        }
    }

    #[inline]
    pub fn weights_vram_bytes(&self) -> u64 {
        match self {
            Self::None => 0,
            Self::DFlash2(d) => d.weights_vram_bytes(),
        }
    }

    #[inline]
    pub fn device_chain_state(&self) -> Option<&DeviceChainVerifyState> {
        match self {
            Self::None => None,
            Self::DFlash2(d) => Some(d.device_chain_state()),
        }
    }

    #[inline]
    pub fn shared_workspace_bytes(&self) -> u64 {
        match self {
            Self::None => 0,
            Self::DFlash2(d) => d.shared_graph_workspace_bytes(),
        }
    }

    #[inline]
    pub fn last_device_draft_tokens_ptr(&self) -> (*const i32, usize, usize) {
        match self {
            Self::None => (std::ptr::null(), 0, 0),
            Self::DFlash2(d) => d.last_device_draft_tokens_ptr(),
        }
    }

    #[inline]
    pub fn needs_dflash_aux(&self) -> bool {
        matches!(self, Self::DFlash2(_))
    }

    #[inline]
    pub fn target_layer_ids(&self) -> &[usize] {
        match self {
            Self::None => &[],
            Self::DFlash2(d) => d.target_layer_ids(),
        }
    }

    /// Whether adaptive draft width modulation is enabled for this Muse DFlash-2 drafter.
    /// (`MuseAdaptiveDraftController` itself lives in `models/muse/adaptive_spec.rs`.)
    #[inline]
    pub fn adaptive_enabled(&self) -> bool {
        match self {
            Self::None => false,
            Self::DFlash2(d) => d.adaptive_enabled(),
        }
    }

    /// Override adaptive draft width modulation enable state on the underlying DFlash-2 drafter.
    #[inline]
    pub fn set_adaptive_enabled(&mut self, enabled: bool) {
        if let Self::DFlash2(d) = self {
            d.set_adaptive_enabled(enabled);
        }
    }

    #[inline]
    pub fn residual_capture_plan(&self, verify_width: usize) -> Option<MuseResidualCapturePlan> {
        match self {
            Self::None => None,
            Self::DFlash2(d) => Some(d.residual_capture_plan(verify_width)),
        }
    }

    pub fn reset_seq_slot(&mut self, seq_slot: u32) {
        if let Self::DFlash2(d) = self {
            d.reset_seq_slot(seq_slot);
        }
    }

    pub fn rollback_uncommitted(&mut self, seq_slots: &[u32], discards: &[u32]) -> Result<()> {
        match self {
            Self::None => Ok(()),
            Self::DFlash2(d) => d.rollback_uncommitted(seq_slots, discards),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn on_prefill_context(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        seq_start_positions: &[u32],
        seq_token_counts: &[u32],
        d_dflash_aux: *const c_void,
    ) -> Result<()> {
        match self {
            Self::None => Ok(()),
            Self::DFlash2(d) => d.on_prefill_context(
                refs,
                seq_slots,
                seq_start_positions,
                seq_token_counts,
                d_dflash_aux,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        bonus_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_dflash_aux: *const c_void,
    ) -> Result<Vec<Vec<u32>>> {
        match self {
            Self::None => Ok(vec![Vec::new(); seq_slots.len()]),
            Self::DFlash2(d) => d.propose_after_step(
                refs,
                seq_slots,
                bonus_tokens,
                next_positions,
                row_offsets,
                committed_counts,
                d_dflash_aux,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step_with_width(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        bonus_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_dflash_aux: *const c_void,
        draft_width: usize,
    ) -> Result<Vec<Vec<u32>>> {
        match self {
            Self::None => Ok(vec![Vec::new(); seq_slots.len()]),
            Self::DFlash2(d) => d.propose_after_step_with_width(
                refs,
                seq_slots,
                bonus_tokens,
                next_positions,
                row_offsets,
                committed_counts,
                d_dflash_aux,
                draft_width,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_loader::{encode_safetensors_bytes, f32_to_f16_bits_clamped, SafeDType};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn gpu_drafter_types_are_send_and_sync() {
        assert_send_sync::<Qwen4SpecDrafterGpu>();
        assert_send_sync::<Qwen4DFlash2GpuDrafter>();
        assert_send_sync::<Qwen4MtpGpuDrafter>();
        assert_send_sync::<Qwen38DSparkGpuDrafter>();
        assert_send_sync::<Qwen38MtpGpuDrafter>();
        assert_send_sync::<MtpGpuDrafter>();
        assert_send_sync::<Qwen38SpecDrafterGpu>();
        assert_send_sync::<MuseSpecDrafterGpu>();
        assert_send_sync::<SharedTargetLmHead>();
        assert_send_sync::<SharedTargetNvfp4Embed>();
    }

    #[test]
    fn drafter_none_variant_reports_inactive_defaults() {
        let mut d_none = Qwen4SpecDrafterGpu::None;
        assert!(!d_none.is_active());
        assert_eq!(d_none.num_spec_tokens(), 0);
        assert_eq!(d_none.weights_vram_bytes(), 0);
        assert!(!d_none.needs_dflash_aux());
        assert!(!d_none.needs_mtp_multi_hidden());
        d_none.reset_seq_slot(0);

        let mut q38_none = Qwen38SpecDrafterGpu::None;
        assert!(!q38_none.is_active());
        assert_eq!(q38_none.num_spec_tokens(), 0);
        assert_eq!(q38_none.weights_vram_bytes(), 0);
        assert!(!q38_none.needs_dspark_aux());
        assert!(!q38_none.needs_mtp_hidden());
        q38_none.reset_seq_slot(0);

        let mut muse_none = MuseSpecDrafterGpu::None;
        assert!(!muse_none.is_active());
        assert_eq!(muse_none.num_spec_tokens(), 0);
        assert_eq!(muse_none.weights_vram_bytes(), 0);
        assert!(!muse_none.needs_dflash_aux());
        assert!(muse_none.target_layer_ids().is_empty());
        muse_none.reset_seq_slot(0);
        muse_none.rollback_uncommitted(&[0], &[2]).unwrap();
    }

    #[test]
    fn muse_gpu_drafter_rejects_mtp_and_dspark_with_dflash2_guidance() {
        let rt = CudaRuntime::new_mock(1, 16 * 1024 * 1024 * 1024);
        let cfg_mtp = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            spec_mode: SpecMode::Mtp { num_spec_tokens: 4 },
            ..Sm75Config::default()
        };
        let mtp_err = MtpGpuDrafter::load(&cfg_mtp, 4, 0, 1, 0, &rt, 4)
            .expect_err("MtpGpuDrafter must reject Muse");
        assert!(mtp_err.to_string().contains("DFlash-2"));

        let muse_mtp_err = MuseSpecDrafterGpu::load_for_config(&cfg_mtp, 0, 1, 0, &rt, None, query_device_sm_count(&rt, 0), 4)
            .expect_err("MuseSpecDrafterGpu must reject MTP");
        assert!(muse_mtp_err.to_string().contains("DFlash-2"));

        let cfg_off = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            spec_mode: SpecMode::Off,
            ..Sm75Config::default()
        };
        let off = MuseSpecDrafterGpu::load_for_config(&cfg_off, 0, 1, 0, &rt, None, query_device_sm_count(&rt, 0), 4).unwrap();
        assert!(!off.is_active());
    }


    #[test]
    fn mtp_gpu_drafter_loads_qwen38_dense_mtp_layer_for_mtp3_and_mtp4() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_qwen38_mtp_gpu_drafter_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let h = 128usize;
        let q_h = 4usize;
        let kv_h = 2usize;
        let hd = 64usize;
        let inter = 256usize;
        let cfg_json = format!(
            r#"{{
                "model_type": "qwen3_next",
                "hidden_size": {h},
                "num_hidden_layers": 64,
                "num_attention_heads": {q_h},
                "num_key_value_heads": {kv_h},
                "head_dim": {hd},
                "intermediate_size": {inter},
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000000.0
            }}"#
        );
        std::fs::write(tmp_dir.join("config.json"), cfg_json).unwrap();

        let ones_h: Vec<u16> = vec![f32_to_f16_bits_clamped(0.0); h];
        let ones_hd: Vec<u16> = vec![f32_to_f16_bits_clamped(0.0); hd];
        let small_fc: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * (2 * h)];
        let small_qg: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); (2 * q_h * hd) * h];
        let small_kv: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); (kv_h * hd) * h];
        let small_o: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * (q_h * hd)];
        let small_mlp_u: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); inter * h];
        let small_mlp_d: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * inter];

        let owned: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
            (
                "mtp.pre_fc_norm_embedding.weight".to_string(),
                vec![h],
                bytemuck::cast_slice(&ones_h).to_vec(),
            ),
            (
                "mtp.pre_fc_norm_hidden.weight".to_string(),
                vec![h],
                bytemuck::cast_slice(&ones_h).to_vec(),
            ),
            (
                "mtp.fc.weight".to_string(),
                vec![h, 2 * h],
                bytemuck::cast_slice(&small_fc).to_vec(),
            ),
            (
                "mtp.norm.weight".to_string(),
                vec![h],
                bytemuck::cast_slice(&ones_h).to_vec(),
            ),
            (
                "mtp.layers.0.input_layernorm.weight".to_string(),
                vec![h],
                bytemuck::cast_slice(&ones_h).to_vec(),
            ),
            (
                "mtp.layers.0.self_attn.q_proj.weight".to_string(),
                vec![2 * q_h * hd, h],
                bytemuck::cast_slice(&small_qg).to_vec(),
            ),
            (
                "mtp.layers.0.self_attn.k_proj.weight".to_string(),
                vec![kv_h * hd, h],
                bytemuck::cast_slice(&small_kv).to_vec(),
            ),
            (
                "mtp.layers.0.self_attn.v_proj.weight".to_string(),
                vec![kv_h * hd, h],
                bytemuck::cast_slice(&small_kv).to_vec(),
            ),
            (
                "mtp.layers.0.self_attn.q_norm.weight".to_string(),
                vec![hd],
                bytemuck::cast_slice(&ones_hd).to_vec(),
            ),
            (
                "mtp.layers.0.self_attn.k_norm.weight".to_string(),
                vec![hd],
                bytemuck::cast_slice(&ones_hd).to_vec(),
            ),
            (
                "mtp.layers.0.self_attn.o_proj.weight".to_string(),
                vec![h, q_h * hd],
                bytemuck::cast_slice(&small_o).to_vec(),
            ),
            (
                "mtp.layers.0.post_attention_layernorm.weight".to_string(),
                vec![h],
                bytemuck::cast_slice(&ones_h).to_vec(),
            ),
            (
                "mtp.layers.0.mlp.gate_proj.weight".to_string(),
                vec![inter, h],
                bytemuck::cast_slice(&small_mlp_u).to_vec(),
            ),
            (
                "mtp.layers.0.mlp.up_proj.weight".to_string(),
                vec![inter, h],
                bytemuck::cast_slice(&small_mlp_u).to_vec(),
            ),
            (
                "mtp.layers.0.mlp.down_proj.weight".to_string(),
                vec![h, inter],
                bytemuck::cast_slice(&small_mlp_d).to_vec(),
            ),
        ];

        let entries: Vec<(&str, SafeDType, &[usize], &[u8])> = owned
            .iter()
            .map(|(n, s, b)| (n.as_str(), SafeDType::F16, s.as_slice(), b.as_slice()))
            .collect();
        let st_bytes = encode_safetensors_bytes(&entries, None);
        std::fs::write(tmp_dir.join("model.safetensors"), &st_bytes).unwrap();

        let runtime = CudaRuntime::new_mock(2, 16 * 1024 * 1024 * 1024);
        let mut cfg = Sm75Config {
            model_path: tmp_dir.to_str().unwrap().to_string(),
            arch: ModelArch::Qwen38Dense27B,
            dense_quant: DenseQuantMode::Fp16,
            spec_mode: SpecMode::Mtp { num_spec_tokens: 3 },
            ..Sm75Config::default()
        };
        cfg.topology.tp = 2;

        let mut mtp3 = MtpGpuDrafter::load(&cfg, 3, 0, 2, 0, &runtime, 4).unwrap();
        assert_eq!(mtp3.num_spec_tokens(), 3);
        assert!(mtp3.weights_vram_bytes() > 0);
        mtp3.reset_seq_slot(0);

        let mtp4 = MtpGpuDrafter::load(&cfg, 4, 1, 2, 0, &runtime, 4).unwrap();
        assert_eq!(mtp4.num_spec_tokens(), 4);
        assert!(mtp4.weights_vram_bytes() > 0);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

}
