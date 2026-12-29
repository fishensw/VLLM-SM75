//! Worker-colocated GPU speculative drafters (`Qwen4SpecDrafterGpu`, `Qwen38SpecDrafterGpu`,
//! `Qwen38DSparkGpuDrafter`, `MtpGpuDrafter`, `Qwen38MtpGpuDrafter`) and shared
//! P2P/embedding/weight-loading utilities used by `Qwen4DFlash2GpuDrafter` and
//! `Qwen4MtpGpuDrafter`.

use crate::context::{transposed_tc_int8_min_m, P2pAllReduceWorkspace, TpSyncState};
use crate::spec::{
    DFLASH2_QWEN38_MASK_TOKEN_ID, DSPARK_DEFAULT_CONFIDENCE_ALPHA, DSPARK_DEFAULT_MARKOV_RANK,
    DSPARK_TARGET_LAYERS,
};
use crate::spec_dflash2::{
    decode_cols_host, decode_rows_host, dispatch_w8a8_int8_weight, env_int8_decode_w8a8,
    quantize_and_upload_dense_weight, DenseLinearWeight, Int8QuantSummary,
    MuseAdaptiveDraftController, MuseResidualCapturePlan, Qwen4DFlash2GpuDrafter, SharedLmHeadInt8,
    SharedTargetNvfp4Embed, SlicedWeightHost,
};
use crate::spec_mtp::Qwen4MtpGpuDrafter;
use sm75_aot_sys::{
    Sm75AotLibrary, Sm75FlashAttnArgs, Sm75FlashAttnMode, Sm75HummingGemmArgs,
    Sm75HummingGemmKind, Sm75HummingWeightDType, Sm75QsaKvFormat, SM75_ERR_UNSUPPORTED,
};
use sm75_core::{
    DenseQuantMode, LmHeadQuantMode, ModelArch, Result, Sm75Config, Sm75Error, SpecMode,
    DEFAULT_INT8_SQNR_MIN_DB,
};
use sm75_cuda::{
    is_thread_local_capture_active, CublasHandle, CudaBackend, CudaRuntime, CudaStream,
    DeviceBuffer, NcclComm, PinnedBuffer, StaticArena, ThreadLocalCudaGraph,
};
use sm75_loader::{
    bf16_bits_to_f32, f32_to_f16_bits_clamped, RealCheckpointInspector, SafeDType, INT8_GROUP_SIZE,
};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// Maximum concurrent batch size supported by zero-host-sync `B=1..4` device-chained
/// speculative verify across Qwen4 (`DFlash2-7` / native `MTP3/4`) and Muse (`DFlash-2`).
pub const SPEC_DEVICE_CHAIN_MAX_BATCH: usize = 4;

/// Canonical verify widths (`draft_width + 1`) sharing a single `TargetWorkspace` scratch
/// allocation (`pr/07` pattern: plain `1`, plus adaptive widths `2, 3, 5, 8, 16`).
pub const SPEC_SHARED_VERIFY_WIDTHS: [usize; 6] = [1, 2, 3, 5, 8, 16];

/// Threshold above which `p2p_allreduce_fp16_with_peer_scratch` prefers AllGather + 16B
/// vectorized FP32-accum `sm75_dflash_sum_peer_fp16` (Copy-Engine DMA on eager paths, or
/// pure-GPU UVA `p2p_allgather_fp16` + `sm75_dflash_sum_peer_fp16` inside CUDA Graph capture).
pub(super) const SPEC_PEER_SUM_DMA_MIN_ELEMS: usize = 32_768;

/// Per-token independent multi-CTA P2P AR geometry handled in 1 kernel launch by
/// `sm75_p2p_allreduce_fp16_residual_rmsnorm` (`kPerTokMaxTokens = 64, kPerTokHiddenSize = 2048`).
pub(super) const SPEC_P2P_PER_TOK_MAX_TOKENS: usize = 64;
pub(super) const SPEC_P2P_PER_TOK_HIDDEN_SIZE: usize = 2048;

/// Decide whether `p2p_allreduce_fp16_with_peer_scratch` should route through
/// `spec_allgather_and_sum_peer_fp16` (16B vectorized FP32-accum `sm75_dflash_sum_peer_fp16`):
/// - Never preempts the 1-launch per-token P2P AR (`H == 2048, T <= 64`, `elems <= 131_072`)
///   when UVA P2P peers are ready;
/// - Outside CUDA Graph capture: uses Copy-Engine DMA (`prefill_peers_initialized`) or UVA
///   `p2p_allgather_fp16` + `sm75_dflash_sum_peer_fp16` for large payloads (`elems > 32_768`);
/// - Inside CUDA Graph capture: safely enables UVA `p2p_allgather_fp16` (device epoch, 2 PCIe
///   barriers) + `sm75_dflash_sum_peer_fp16` (fixed device peer_ptrs packed by value, zero host
///   sync) when `peers_initialized && elems <= max_elems && (elems & 7) == 0`!
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) const fn spec_prefer_peer_sum_allreduce(
    is_capturing: bool,
    num_tokens: usize,
    hidden_size: usize,
    world_size: u32,
    has_dflash_sum_peer_fp16: bool,
    peer_gather_cap_elems: usize,
    peers_initialized: bool,
    max_elems: usize,
    prefill_peers_initialized: bool,
    prefill_slot_elems: usize,
) -> bool {
    let ws = world_size as usize;
    let elems = num_tokens.saturating_mul(hidden_size);
    if ws <= 1
        || ws > 8
        || elems <= SPEC_PEER_SUM_DMA_MIN_ELEMS
        || !has_dflash_sum_peer_fp16
        || peer_gather_cap_elems < ws.saturating_mul(elems)
    {
        return false;
    }
    let has_per_tok_fast_ar = peers_initialized
        && hidden_size == SPEC_P2P_PER_TOK_HIDDEN_SIZE
        && num_tokens <= SPEC_P2P_PER_TOK_MAX_TOKENS
        && elems <= max_elems;
    if has_per_tok_fast_ar {
        return false;
    }
    if !is_capturing && prefill_peers_initialized && prefill_slot_elems >= elems {
        return true;
    }
    peers_initialized && elems <= max_elems && elems <= (i32::MAX as usize) && (elems & 7) == 0
}

/// Lifecycle phase of a `B=1..4` device-chained speculative draft -> verify handoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceChainPhase {
    Idle,
    DraftReadyOnDevice,
    VerifyQueued,
    VerifiedSynced,
}

/// On-device metadata describing a `B=1..4` speculative draft batch ready for device-chained
/// target verification without an intervening host synchronization barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceChainVerifySpec {
    pub batch_size: usize,
    pub draft_width: usize,
    pub verify_width: usize,
    pub seq_slots: [u32; SPEC_DEVICE_CHAIN_MAX_BATCH],
    pub draft_tokens_dev_addr: usize,
    pub host_sync_avoided: bool,
    pub chain_epoch: u64,
}

/// Deterministic state machine tracking `B=1..4` device-chained speculative verify handoffs
/// (shared across Qwen4 `DFlash2-7`, Qwen4/Qwen3.8 native `MTP3/4`, and Muse `DFlash-2`).
#[derive(Debug, Clone)]
pub struct DeviceChainVerifyState {
    max_batch: usize,
    phase: DeviceChainPhase,
    active: Option<DeviceChainVerifySpec>,
    next_epoch: u64,
    chained_steps_total: u64,
    host_syncs_avoided_total: u64,
    fallback_steps_total: u64,
}

impl Default for DeviceChainVerifyState {
    fn default() -> Self {
        Self::new(SPEC_DEVICE_CHAIN_MAX_BATCH)
    }
}

impl DeviceChainVerifyState {
    pub fn new(max_batch: usize) -> Self {
        Self {
            max_batch: max_batch.clamp(1, SPEC_DEVICE_CHAIN_MAX_BATCH),
            phase: DeviceChainPhase::Idle,
            active: None,
            next_epoch: 1,
            chained_steps_total: 0,
            host_syncs_avoided_total: 0,
            fallback_steps_total: 0,
        }
    }

    #[inline]
    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    #[inline]
    pub fn phase(&self) -> DeviceChainPhase {
        self.phase
    }

    #[inline]
    pub fn active(&self) -> Option<&DeviceChainVerifySpec> {
        self.active.as_ref()
    }

    #[inline]
    pub fn chained_steps_total(&self) -> u64 {
        self.chained_steps_total
    }

    #[inline]
    pub fn host_syncs_avoided_total(&self) -> u64 {
        self.host_syncs_avoided_total
    }

    #[inline]
    pub fn fallback_steps_total(&self) -> u64 {
        self.fallback_steps_total
    }

    /// Returns `true` when `(batch_size, verify_width)` fits the `B=1..4` device-chain contract.
    #[inline]
    pub fn is_eligible(batch_size: usize, verify_width: usize, transport_ready: bool) -> bool {
        transport_ready
            && (1..=SPEC_DEVICE_CHAIN_MAX_BATCH).contains(&batch_size)
            && (1..=16).contains(&verify_width)
    }

    /// Record an on-device draft batch (`d_out_draft_tokens [B, draft_width]`) ready to chain
    /// directly into the next `B=1..4` target verify step.
    pub fn begin_device_draft(
        &mut self,
        batch_size: usize,
        draft_width: usize,
        seq_slots: &[u32],
        draft_tokens_dev_addr: usize,
        host_sync_avoided: bool,
    ) -> Result<DeviceChainVerifySpec> {
        let verify_width = draft_width.saturating_add(1);
        if batch_size == 0 || batch_size > self.max_batch {
            self.fallback_steps_total = self.fallback_steps_total.saturating_add(1);
            return Err(Sm75Error::InvalidConfig(format!(
                "DeviceChainVerifyState batch_size={batch_size} out of range 1..={}",
                self.max_batch
            )));
        }
        if verify_width == 0 || verify_width > 16 || seq_slots.len() < batch_size {
            self.fallback_steps_total = self.fallback_steps_total.saturating_add(1);
            return Err(Sm75Error::InvalidConfig(format!(
                "DeviceChainVerifyState invalid verify_width={verify_width} or seq_slots.len()={}",
                seq_slots.len()
            )));
        }
        let mut slots = [0u32; SPEC_DEVICE_CHAIN_MAX_BATCH];
        slots[..batch_size].copy_from_slice(&seq_slots[..batch_size]);
        let epoch = self.next_epoch;
        self.next_epoch = self.next_epoch.saturating_add(1);
        let spec = DeviceChainVerifySpec {
            batch_size,
            draft_width,
            verify_width,
            seq_slots: slots,
            draft_tokens_dev_addr,
            host_sync_avoided,
            chain_epoch: epoch,
        };
        self.active = Some(spec);
        self.phase = DeviceChainPhase::DraftReadyOnDevice;
        Ok(spec)
    }

    /// Transition `DraftReadyOnDevice -> VerifyQueued` when the incoming target verify plan
    /// matches the chained `(batch_size, verify_width)` and sequence slots without a host sync.
    pub fn chain_to_verify(
        &mut self,
        expected_batch_size: usize,
        expected_verify_width: usize,
        expected_seq_slots: &[u32],
    ) -> bool {
        if self.phase != DeviceChainPhase::DraftReadyOnDevice {
            self.fallback_steps_total = self.fallback_steps_total.saturating_add(1);
            return false;
        }
        let Some(spec) = self.active else {
            self.phase = DeviceChainPhase::Idle;
            self.fallback_steps_total = self.fallback_steps_total.saturating_add(1);
            return false;
        };
        let slots_match = expected_seq_slots.len() >= expected_batch_size
            && spec.seq_slots[..spec.batch_size] == expected_seq_slots[..expected_batch_size];
        if spec.batch_size == expected_batch_size
            && spec.verify_width == expected_verify_width
            && slots_match
        {
            self.phase = DeviceChainPhase::VerifyQueued;
            true
        } else {
            self.active = None;
            self.phase = DeviceChainPhase::Idle;
            self.fallback_steps_total = self.fallback_steps_total.saturating_add(1);
            false
        }
    }

    /// Complete a verify cycle (`VerifyQueued | DraftReadyOnDevice -> VerifiedSynced -> Idle`),
    /// accounting for avoided host syncs and resetting cleanly for the next step.
    pub fn finish_verify_cycle(&mut self, avoided_extra_syncs: u64) {
        if let Some(spec) = self.active.take() {
            self.phase = DeviceChainPhase::VerifiedSynced;
            self.chained_steps_total = self.chained_steps_total.saturating_add(1);
            let syncs = avoided_extra_syncs + u64::from(spec.host_sync_avoided);
            self.host_syncs_avoided_total = self.host_syncs_avoided_total.saturating_add(syncs);
        }
        self.phase = DeviceChainPhase::Idle;
    }

    /// Return `(dev_ptr, batch_size, draft_width)` for the most recent on-device draft output.
    #[inline]
    pub fn last_device_draft_tokens_ptr(&self) -> (*const i32, usize, usize) {
        match self.active {
            Some(spec) if spec.draft_tokens_dev_addr != 0 => (
                spec.draft_tokens_dev_addr as *const i32,
                spec.batch_size,
                spec.draft_width,
            ),
            _ => (std::ptr::null(), 0, 0),
        }
    }

    pub fn reset(&mut self) {
        self.active = None;
        self.phase = DeviceChainPhase::Idle;
    }
}

/// Lightweight per-`(batch_size, verify_width)` CUDA Graph record referencing a single
/// shared [`TargetWorkspace`] scratch pool (`pr/07` pattern: 0 duplicate VRAM bytes per width!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetWorkspaceGraphRecord {
    pub batch_size: usize,
    pub verify_width: usize,
    pub total_tokens: usize,
    pub bindings_generation: u64,
    pub warmed_up: bool,
    pub captured: bool,
    pub capture_failed: bool,
    pub replay_count: u64,
    pub scratch_span_bytes: usize,
}

impl TargetWorkspaceGraphRecord {
    #[inline]
    pub fn new(
        batch_size: usize,
        verify_width: usize,
        bindings_generation: u64,
        scratch_span_bytes: usize,
    ) -> Self {
        Self {
            batch_size,
            verify_width,
            total_tokens: batch_size.saturating_mul(verify_width),
            bindings_generation,
            warmed_up: false,
            captured: false,
            capture_failed: false,
            replay_count: 0,
            scratch_span_bytes,
        }
    }
}

/// `pr/07`-style shared fixed-address scratch workspace + lightweight per-width graph record table.
///
/// Allocates ONE high-water-mark device scratch pool sized for `(max_batch, max_width)` so
/// verify/draft CUDA Graphs across all widths (`1/2/3/5/8/16`) and batch sizes (`B=1..4`)
/// bind the exact same fixed device addresses instead of duplicating per-width VRAM!
pub struct TargetWorkspace {
    // Declared FIRST so any graph records are dropped before shared `DeviceBuffer`s.
    records: BTreeMap<(usize, usize), TargetWorkspaceGraphRecord>,
    max_batch: usize,
    max_width: usize,
    max_tokens: usize,
    hidden_size: usize,
    vocab_local: usize,
    world_size: usize,
    bindings_generation: u64,
    d_shared_hidden: DeviceBuffer,
    d_shared_logits: DeviceBuffer,
    d_shared_peer_gather: DeviceBuffer,
    peer_gather_cap_elems: usize,
    d_shared_chain_tokens: DeviceBuffer,
    d_shared_chain_positions: DeviceBuffer,
    d_shared_verify_ids: DeviceBuffer,
    d_shared_verify_vals: DeviceBuffer,
    chain_state: DeviceChainVerifyState,
}

impl std::fmt::Debug for TargetWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TargetWorkspace")
            .field("max_batch", &self.max_batch)
            .field("max_width", &self.max_width)
            .field("max_tokens", &self.max_tokens)
            .field("hidden_size", &self.hidden_size)
            .field("vocab_local", &self.vocab_local)
            .field("world_size", &self.world_size)
            .field("record_count", &self.records.len())
            .field("shared_scratch_bytes", &self.shared_scratch_bytes())
            .field("bindings_generation", &self.bindings_generation)
            .finish()
    }
}

impl TargetWorkspace {
    /// Allocate ONE fixed-address shared scratch pool covering all `(B, W)` combinations
    /// with `1 <= B <= max_batch` and `1 <= W <= max_width` (e.g. `W in [1, 2, 3, 5, 8, 16]`).
    pub fn new(
        runtime: &Arc<CudaRuntime>,
        max_batch: usize,
        max_width: usize,
        hidden_size: usize,
        vocab_local: usize,
        world_size: usize,
    ) -> Result<Self> {
        let max_b = max_batch.max(1);
        let max_w = max_width.max(1);
        let max_tokens = max_b.saturating_mul(max_w).max(1);
        let h = hidden_size.max(1);
        let vl = vocab_local.max(1);
        let ws = world_size.max(1);

        let logit_rows = max_tokens.min(64).max(1);
        let d_shared_hidden = runtime.alloc_device((max_tokens * h * 2).max(16))?;
        let d_shared_logits = runtime.alloc_device((logit_rows * vl * 2).max(16))?;

        // Peer gather staging for lossless 16B `sm75_dflash_sum_peer_fp16` (`<= 16 MiB` cap).
        let desired_peer_elems = if ws > 1 && ws <= 8 {
            ws.saturating_mul(max_tokens).saturating_mul(h)
        } else {
            0
        };
        let (d_shared_peer_gather, peer_gather_cap_elems) =
            if desired_peer_elems > 0 && desired_peer_elems.saturating_mul(2) <= (16 << 20) {
                (
                    runtime.alloc_device(desired_peer_elems * 2)?,
                    desired_peer_elems,
                )
            } else {
                (runtime.alloc_device(16)?, 0)
            };

        let d_shared_chain_tokens = runtime.alloc_device((max_tokens * 4).max(16))?;
        let d_shared_chain_positions = runtime.alloc_device((max_tokens * 4).max(16))?;
        let d_shared_verify_ids = runtime.alloc_device((max_tokens * 4).max(16))?;
        let d_shared_verify_vals = runtime.alloc_device((max_tokens * 4).max(16))?;

        Ok(Self {
            records: BTreeMap::new(),
            max_batch: max_b,
            max_width: max_w,
            max_tokens,
            hidden_size: h,
            vocab_local: vl,
            world_size: ws,
            bindings_generation: 1,
            d_shared_hidden,
            d_shared_logits,
            d_shared_peer_gather,
            peer_gather_cap_elems,
            d_shared_chain_tokens,
            d_shared_chain_positions,
            d_shared_verify_ids,
            d_shared_verify_vals,
            chain_state: DeviceChainVerifyState::new(max_b.min(SPEC_DEVICE_CHAIN_MAX_BATCH)),
        })
    }

    #[inline]
    pub fn supports_width(&self, batch_size: usize, verify_width: usize) -> bool {
        batch_size >= 1
            && batch_size <= self.max_batch
            && verify_width >= 1
            && verify_width <= self.max_width
            && batch_size.saturating_mul(verify_width) <= self.max_tokens
    }

    /// Acquire or register a lightweight `(batch_size, verify_width)` record over the shared
    /// scratch pool — performs ZERO additional GPU allocations across widths `1/2/3/5/8/16`.
    pub fn acquire_or_insert_record(
        &mut self,
        batch_size: usize,
        verify_width: usize,
    ) -> Result<&mut TargetWorkspaceGraphRecord> {
        if !self.supports_width(batch_size, verify_width) {
            return Err(Sm75Error::InvalidConfig(format!(
                "TargetWorkspace cannot host (B={batch_size}, W={verify_width}) within max (B={}, W={}, T={})",
                self.max_batch, self.max_width, self.max_tokens
            )));
        }
        let gen = self.bindings_generation;
        let span = batch_size
            .saturating_mul(verify_width)
            .saturating_mul(self.hidden_size)
            .saturating_mul(2);
        let rec = self
            .records
            .entry((batch_size, verify_width))
            .or_insert_with(|| TargetWorkspaceGraphRecord::new(batch_size, verify_width, gen, span));
        if rec.bindings_generation != gen {
            *rec = TargetWorkspaceGraphRecord::new(batch_size, verify_width, gen, span);
        }
        Ok(rec)
    }

    #[inline]
    pub fn get_record(
        &self,
        batch_size: usize,
        verify_width: usize,
    ) -> Option<&TargetWorkspaceGraphRecord> {
        self.records.get(&(batch_size, verify_width))
    }

    pub fn mark_record_warmed_up(&mut self, batch_size: usize, verify_width: usize) -> bool {
        if let Some(rec) = self.records.get_mut(&(batch_size, verify_width)) {
            rec.warmed_up = true;
            true
        } else {
            false
        }
    }

    pub fn mark_record_captured(&mut self, batch_size: usize, verify_width: usize) -> bool {
        if let Some(rec) = self.records.get_mut(&(batch_size, verify_width)) {
            rec.warmed_up = true;
            rec.captured = true;
            rec.capture_failed = false;
            true
        } else {
            false
        }
    }

    pub fn record_replay(&mut self, batch_size: usize, verify_width: usize) -> Option<u64> {
        let rec = self.records.get_mut(&(batch_size, verify_width))?;
        rec.replay_count = rec.replay_count.saturating_add(1);
        Some(rec.replay_count)
    }

    /// Invalidate all captured graph records (e.g. when external stream/weight pointers change)
    /// while retaining the fixed-address scratch buffers with zero reallocation.
    pub fn invalidate_records(&mut self) {
        self.bindings_generation = self.bindings_generation.saturating_add(1);
        self.records.clear();
        self.chain_state.reset();
    }

    #[inline]
    pub fn record_count(&self) -> usize {
        self.records.len()
    }

    #[inline]
    pub fn bindings_generation(&self) -> u64 {
        self.bindings_generation
    }

    #[inline]
    pub fn shared_scratch_bytes(&self) -> u64 {
        (self.d_shared_hidden.len()
            + self.d_shared_logits.len()
            + self.d_shared_peer_gather.len()
            + self.d_shared_chain_tokens.len()
            + self.d_shared_chain_positions.len()
            + self.d_shared_verify_ids.len()
            + self.d_shared_verify_vals.len()) as u64
    }

    #[inline]
    pub fn hidden_ptr(&self) -> *mut c_void {
        self.d_shared_hidden.raw_mut_ptr()
    }

    #[inline]
    pub fn logits_ptr(&self) -> *mut c_void {
        self.d_shared_logits.raw_mut_ptr()
    }

    #[inline]
    pub fn peer_gather_ptr(&self) -> *mut c_void {
        if self.peer_gather_cap_elems > 0 {
            self.d_shared_peer_gather.raw_mut_ptr()
        } else {
            std::ptr::null_mut()
        }
    }

    #[inline]
    pub fn peer_gather_cap_elems(&self) -> usize {
        self.peer_gather_cap_elems
    }

    #[inline]
    pub fn chain_tokens_ptr(&self) -> *mut i32 {
        self.d_shared_chain_tokens.raw_mut_ptr() as *mut i32
    }

    #[inline]
    pub fn chain_positions_ptr(&self) -> *mut i32 {
        self.d_shared_chain_positions.raw_mut_ptr() as *mut i32
    }

    #[inline]
    pub fn verify_ids_ptr(&self) -> *mut i32 {
        self.d_shared_verify_ids.raw_mut_ptr() as *mut i32
    }

    #[inline]
    pub fn verify_vals_ptr(&self) -> *mut f32 {
        self.d_shared_verify_vals.raw_mut_ptr() as *mut f32
    }

    #[inline]
    pub fn chain_state(&self) -> &DeviceChainVerifyState {
        &self.chain_state
    }

    #[inline]
    pub fn chain_state_mut(&mut self) -> &mut DeviceChainVerifyState {
        &mut self.chain_state
    }
}


mod comm;
mod dspark;
mod q38_mtp;

pub use comm::*;
pub use dspark::*;
pub use q38_mtp::*;

pub struct SpecRuntimeRefs<'a> {
    pub config: &'a Sm75Config,
    pub rank: u32,
    pub world_size: u32,
    pub device_id: i32,
    pub runtime: &'a CudaRuntime,
    pub aot: &'a Sm75AotLibrary,
    pub cublas: &'a CublasHandle,
    pub stream: &'a CudaStream,
    pub p2p_buffers: Option<&'a P2pAllReduceWorkspace>,
    pub nccl_comm: Option<&'a Mutex<NcclComm>>,
    pub tp_sync: &'a TpSyncState,
    pub embed_tokens_tp: *const c_void, // [vocab_local, 2048] FP16
    pub vocab_start: u32,
    pub vocab_end: u32,
    pub lm_head_tp: *const c_void, // [vocab_local, 2048] FP16
    pub lm_head_int8: Option<crate::spec_dflash2::SharedLmHeadInt8>,
    pub vocab_size: u32,
    pub arena: &'a mut StaticArena,
}

/// Worker-colocated GPU speculative drafter attached to `Qwen4FullGpuRunner`.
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
                let drafter = Qwen4DFlash2GpuDrafter::load(
                    draft_model_path,
                    *num_spec_tokens,
                    *block_size,
                    rank,
                    world_size,
                    device_id,
                    runtime,
                    max_num_seqs,
                )?;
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
    /// # Safety
    /// Non-null hidden-state pointers must cover every referenced row with the
    /// drafter's expected stride and remain live until stream completion.
    pub unsafe fn propose_after_step(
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

/// Unified real-weight GPU MTP3/MTP4 drafter loading native `mtp.layers.0.*` across BOTH
/// `Qwen4-35B-A3B` (HC + QSA + MoE) and `Qwen3.8-27B` (Dense Full Attention + SwiGLU).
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
            56,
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
    /// # Safety
    /// Non-null hidden-state pointers must cover every referenced row with the
    /// drafter's expected stride and remain live until stream completion.
    pub unsafe fn propose_after_step(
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
    /// # Safety
    /// Non-null hidden-state pointers must cover every referenced row with the
    /// drafter's expected stride and remain live until stream completion.
    pub unsafe fn propose_after_step_with_tokens(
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
    /// # Safety
    /// Non-null hidden-state pointers must cover every referenced row with the
    /// drafter's expected stride and remain live until stream completion.
    pub unsafe fn propose_after_step(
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
    /// # Safety
    /// Non-null hidden-state pointers must cover every referenced row with the
    /// drafter's expected stride and remain live until stream completion.
    pub unsafe fn propose_after_step_with_tokens(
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
                let drafter = Qwen4DFlash2GpuDrafter::load_with_quant_and_aot(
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

    #[inline]
    pub fn adaptive_controller(&self) -> Option<&MuseAdaptiveDraftController> {
        match self {
            Self::None => None,
            Self::DFlash2(d) => Some(d.adaptive_controller()),
        }
    }

    #[inline]
    pub fn adaptive_controller_mut(&mut self) -> Option<&mut MuseAdaptiveDraftController> {
        match self {
            Self::None => None,
            Self::DFlash2(d) => Some(d.adaptive_controller_mut()),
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
mod tests;
