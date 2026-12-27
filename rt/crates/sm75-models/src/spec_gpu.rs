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
const SPEC_PEER_SUM_DMA_MIN_ELEMS: usize = 32_768;

/// Per-token independent multi-CTA P2P AR geometry handled in 1 kernel launch by
/// `sm75_p2p_allreduce_fp16_residual_rmsnorm` (`kPerTokMaxTokens = 64, kPerTokHiddenSize = 2048`).
const SPEC_P2P_PER_TOK_MAX_TOKENS: usize = 64;
const SPEC_P2P_PER_TOK_HIDDEN_SIZE: usize = 2048;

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

/// E2M1 4-bit NVFP4 nibble lookup table (`[0..16]`).
const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Runtime GPU handles and shared target model tables borrowed by speculative drafters
/// during prefill context updates and post-step draft proposals.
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
pub(crate) unsafe fn spec_sum_peer_partials_fp16(
    refs: &SpecRuntimeRefs<'_>,
    peer_ptrs: &[*const c_void],
    out_fp16: *mut c_void,
    num_elems: usize,
) -> Result<bool> {
    if num_elems == 0 || peer_ptrs.is_empty() {
        return Ok(true);
    }
    if peer_ptrs.len() == 1 {
        if peer_ptrs[0] != out_fp16 as *const c_void {
            refs.runtime
                .memcpy_d2d_async(out_fp16, peer_ptrs[0], num_elems * 2, refs.stream)?;
        }
        return Ok(true);
    }
    if peer_ptrs.len() > 8 || !refs.aot.has_dflash_sum_peer_fp16() {
        return Ok(false);
    }
    match refs.aot.dflash_sum_peer_fp16(
        peer_ptrs.as_ptr(),
        out_fp16,
        peer_ptrs.len() as i32,
        num_elems as i64,
        refs.stream.raw(),
    ) {
        Ok(()) => Ok(true),
        Err(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            ..
        }) => Ok(false),
        Err(err) => Err(err),
    }
}

/// AllGather peer FP16 partials into a contiguous `[world_size, num_elems]` scratch slab and
/// reduce them with 100% lossless 16B vectorized FP32 accumulation (`aot.dflash_sum_peer_fp16`).
/// Returns `Ok(true)` if executed cleanly, or `Ok(false)` to fall back to standard P2P/NCCL AR.
pub(crate) unsafe fn spec_allgather_and_sum_peer_fp16(
    refs: &SpecRuntimeRefs<'_>,
    in_ptr: *const c_void,
    out_ptr: *mut c_void,
    gathered_buf: *mut c_void,
    gathered_cap_elems: usize,
    num_elems: usize,
) -> Result<bool> {
    let ws = refs.world_size as usize;
    if ws <= 1 || ws > 8 || num_elems == 0 || !refs.aot.has_dflash_sum_peer_fp16() {
        return Ok(false);
    }
    if gathered_buf.is_null() || gathered_cap_elems < ws.saturating_mul(num_elems) {
        return Ok(false);
    }
    let Some(p2p) = refs.p2p_buffers else {
        return Ok(false);
    };

    let gathered = if !is_thread_local_capture_active()
        && p2p.prefill_peers_initialized
        && p2p.prefill_slot_elems >= num_elems
        && refs.aot.has_p2p_dma_collectives()
    {
        let epoch = p2p.next_prefill_epoch();
        match refs.aot.p2p_dma_allgather_fp16(
            in_ptr,
            gathered_buf,
            p2p.prefill_peer_buf_ptrs_host.as_ptr(),
            p2p.prefill_peer_flag_ptrs.as_ptr() as *const u64,
            p2p.prefill_staging.raw_mut_ptr(),
            p2p.prefill_flags.raw_mut_ptr() as *mut u32,
            epoch,
            num_elems as i64,
            p2p.prefill_slot_elems as i64,
            p2p.world_size as i32,
            p2p.rank as i32,
            p2p.pix_group_size as i32,
            refs.stream.raw(),
        ) {
            Ok(()) => true,
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => false,
            Err(err) => return Err(err),
        }
    } else if p2p.peers_initialized
        && num_elems <= p2p.max_elems
        && num_elems <= (i32::MAX as usize)
    {
        match refs.aot.p2p_allgather_fp16(
            in_ptr,
            gathered_buf,
            p2p.peer_buf_ptrs.as_ptr() as *const u64,
            p2p.peer_flag_ptrs.as_ptr() as *const u64,
            p2p.local_staging.raw_mut_ptr(),
            p2p.local_flags.raw_mut_ptr() as *mut u32,
            p2p.epoch.raw_mut_ptr() as *mut u64,
            1,
            num_elems as i32,
            p2p.world_size as i32,
            p2p.rank as i32,
            refs.stream.raw(),
        ) {
            Ok(()) => true,
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => false,
            Err(err) => return Err(err),
        }
    } else {
        false
    };

    if !gathered {
        return Ok(false);
    }

    let mut peer_ptrs = [std::ptr::null::<c_void>(); 8];
    let stride_bytes = num_elems * 2;
    for r in 0..ws {
        peer_ptrs[r] = (gathered_buf as *const u8).add(r * stride_bytes) as *const c_void;
    }
    spec_sum_peer_partials_fp16(refs, &peer_ptrs[..ws], out_ptr, num_elems)
}

/// Direct UVA P2P FP16 AllReduce Sum across TP ranks (zero NCCL inside CUDA Graphs),
/// optionally leveraging a caller-provided `[world_size, elems]` peer-gather scratch buffer
/// for 16B vectorized FP32-accum `sm75_dflash_sum_peer_fp16` on large batches (both eager
/// Copy-Engine DMA and CUDA-Graph-safe UVA `p2p_allgather_fp16` when `p2p.peers_initialized`)
/// or when `p2p_allreduce_fp16_residual_rmsnorm` is unsupported.
pub(crate) unsafe fn p2p_allreduce_fp16_with_peer_scratch(
    refs: &SpecRuntimeRefs<'_>,
    in_ptr: *const c_void,
    out_ptr: *mut c_void,
    peer_gather_buf: *mut c_void,
    peer_gather_cap_elems: usize,
    num_tokens: usize,
    hidden_size: usize,
) -> Result<()> {
    if num_tokens == 0 || hidden_size == 0 {
        return Ok(());
    }
    let elems = num_tokens * hidden_size;
    if refs.world_size <= 1 {
        if in_ptr != out_ptr as *const c_void {
            refs.runtime
                .memcpy_d2d_async(out_ptr, in_ptr, elems * 2, refs.stream)?;
        }
        return Ok(());
    }

    // Prefer AllGather + lossless 16B `sm75_dflash_sum_peer_fp16` on large speculative batches
    // (e.g. Muse `B=1..4` `53K..213K` elems or `T > 64`): uses Copy-Engine DMA outside capture
    // and CUDA-Graph-safe UVA `p2p_allgather_fp16` + `dflash_sum_peer_fp16` inside capture when
    // `p2p.peers_initialized` (fixed device peer pointers packed by value, zero host sync),
    // while preserving the 1-launch per-token P2P AR fast path for `H == 2048, T <= 64`.
    let prefer_peer_sum = !peer_gather_buf.is_null()
        && refs.p2p_buffers.is_some_and(|p| {
            spec_prefer_peer_sum_allreduce(
                is_thread_local_capture_active(),
                num_tokens,
                hidden_size,
                refs.world_size,
                refs.aot.has_dflash_sum_peer_fp16(),
                peer_gather_cap_elems,
                p.peers_initialized,
                p.max_elems,
                p.prefill_peers_initialized,
                p.prefill_slot_elems,
            )
        });
    if prefer_peer_sum
        && spec_allgather_and_sum_peer_fp16(
            refs,
            in_ptr,
            out_ptr,
            peer_gather_buf,
            peer_gather_cap_elems,
            elems,
        )?
    {
        return Ok(());
    }

    if let Some(p2p) = refs.p2p_buffers.filter(|p| p.peers_initialized) {
        if elems <= p2p.max_elems {
            let args = p2p.build_args(
                in_ptr,
                std::ptr::null_mut(),
                std::ptr::null(),
                out_ptr,
                num_tokens as i64,
                hidden_size as i32,
                1e-6,
            );
            match refs
                .aot
                .p2p_allreduce_fp16_residual_rmsnorm(&args, refs.stream.raw())
            {
                Ok(()) => return Ok(()),
                Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    ..
                }) => {
                    if spec_allgather_and_sum_peer_fp16(
                        refs,
                        in_ptr,
                        out_ptr,
                        peer_gather_buf,
                        peer_gather_cap_elems,
                        elems,
                    )? {
                        return Ok(());
                    }
                }
                Err(err) => return Err(err),
            }
        } else {
            let chunk_toks = (p2p.max_elems / hidden_size).max(1);
            let mut offset = 0usize;
            let mut chunk_ok = true;
            while offset < num_tokens {
                let ct = (num_tokens - offset).min(chunk_toks);
                let byte_off = offset * hidden_size * 2;
                let args = p2p.build_args(
                    (in_ptr as *const u8).add(byte_off) as *const c_void,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    (out_ptr as *mut u8).add(byte_off) as *mut c_void,
                    ct as i64,
                    hidden_size as i32,
                    1e-6,
                );
                match refs
                    .aot
                    .p2p_allreduce_fp16_residual_rmsnorm(&args, refs.stream.raw())
                {
                    Ok(()) => {}
                    Err(Sm75Error::AotKernel {
                        status: SM75_ERR_UNSUPPORTED,
                        ..
                    }) => {
                        chunk_ok = false;
                        break;
                    }
                    Err(err) => return Err(err),
                }
                offset += ct;
            }
            if chunk_ok {
                return Ok(());
            }
        }
    } else if !is_thread_local_capture_active()
        && spec_allgather_and_sum_peer_fp16(
            refs,
            in_ptr,
            out_ptr,
            peer_gather_buf,
            peer_gather_cap_elems,
            elems,
        )?
    {
        return Ok(());
    }

    // G04: Fallback cleanly to eager NCCL AllReduce when Direct UVA P2P is unavailable
    // (non-P2P 2080Ti/PCIe or 8-GPU Dual-RC cross-node), strictly outside CUDA Graph capture.
    if is_thread_local_capture_active() {
        return Err(Sm75Error::Cuda {
            code: -1,
            msg: format!(
                "spec drafter TP={} cannot fall back to NCCL during active CUDA Graph capture (Direct UVA P2P peers not initialized)",
                refs.world_size
            ),
        });
    }
    if let Some(comm_lock) = refs.nccl_comm {
        let comm = comm_lock.lock().map_err(|_| {
            Sm75Error::Internal("spec drafter NcclComm mutex poisoned during AllReduce".to_string())
        })?;
        return comm.all_reduce_f16(in_ptr, out_ptr, elems, refs.stream);
    }

    Err(Sm75Error::Cuda {
        code: -1,
        msg: format!(
            "spec drafter TP={} AllReduce failed: Direct UVA P2P peers are not initialized and no NcclComm fallback is available",
            refs.world_size
        ),
    })
}

/// Direct UVA P2P FP16 AllReduce Sum across TP ranks (zero NCCL), with automatic
/// chunking when `num_tokens * hidden_size > p2p.max_elems`.
pub(crate) unsafe fn p2p_allreduce_fp16(
    refs: &SpecRuntimeRefs<'_>,
    in_ptr: *const c_void,
    out_ptr: *mut c_void,
    num_tokens: usize,
    hidden_size: usize,
) -> Result<()> {
    p2p_allreduce_fp16_with_peer_scratch(
        refs,
        in_ptr,
        out_ptr,
        std::ptr::null_mut(),
        0,
        num_tokens,
        hidden_size,
    )
}

/// Vocab-parallel FP16 token embedding lookup using the target model's sharded
/// `embed_tokens_tp [vocab_local, hidden_size]` followed by Direct UVA P2P AllReduce.
pub(crate) unsafe fn tp_embed_tokens_fp16(
    refs: &mut SpecRuntimeRefs<'_>,
    d_token_ids: *const i32,
    out_f16: *mut c_void,
    num_tokens: usize,
    hidden_size: usize,
) -> Result<()> {
    if num_tokens == 0 {
        return Ok(());
    }
    if refs.embed_tokens_tp.is_null() {
        return Err(Sm75Error::InvalidConfig(
            "SpecRuntimeRefs::embed_tokens_tp is null".to_string(),
        ));
    }
    if refs.world_size <= 1 {
        return refs.aot.vocab_parallel_embed_hc_fp16(
            refs.embed_tokens_tp,
            d_token_ids,
            out_f16,
            num_tokens as i64,
            hidden_size as i32,
            1,
            refs.vocab_start as i32,
            refs.vocab_end as i32,
            refs.stream.raw(),
        );
    }

    let mark = refs.arena.checkpoint();
    let d_local = refs.arena.alloc(num_tokens * hidden_size * 2)?;
    let res = (|refs: &mut SpecRuntimeRefs<'_>| -> Result<()> {
        refs.aot.vocab_parallel_embed_hc_fp16(
            refs.embed_tokens_tp,
            d_token_ids,
            d_local.as_mut_ptr(),
            num_tokens as i64,
            hidden_size as i32,
            1,
            refs.vocab_start as i32,
            refs.vocab_end as i32,
            refs.stream.raw(),
        )?;
        p2p_allreduce_fp16(refs, d_local.as_ptr(), out_f16, num_tokens, hidden_size)
    })(refs);
    refs.arena.restore(mark);
    res
}

/* ========================================================================= */
/* Exact Safetensors -> FP16 / FP32 Weight Decoding & GPU Upload Helpers     */
/* ========================================================================= */

#[inline]
pub(crate) fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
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

pub(crate) fn upload_bytes(runtime: &Arc<CudaRuntime>, bytes: &[u8]) -> Result<DeviceBuffer> {
    let mut buf = runtime.alloc_device(bytes.len().max(16))?;
    if !bytes.is_empty() {
        buf.copy_from_host(bytes)?;
    }
    Ok(buf)
}

pub(crate) fn upload_f16(runtime: &Arc<CudaRuntime>, vals: &[u16]) -> Result<DeviceBuffer> {
    upload_bytes(runtime, bytemuck::cast_slice(vals))
}

pub(crate) fn upload_f32(runtime: &Arc<CudaRuntime>, vals: &[f32]) -> Result<DeviceBuffer> {
    upload_bytes(runtime, bytemuck::cast_slice(vals))
}

pub(crate) fn read_scalar_f32(inspector: &RealCheckpointInspector, name: &str) -> Result<f32> {
    let (vals, _) = inspector.read_tensor_as_f32(name)?;
    vals.first()
        .copied()
        .ok_or_else(|| Sm75Error::Loader(format!("scalar tensor '{name}' is empty")))
}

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

/// Decode one or more row ranges `[start..end)` of a `>= 2D` tensor into exact FP16 bits.
pub(crate) fn decode_rows_f16(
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

/// Decode column slice `[col_start..col_end)` of a 2D tensor into exact FP16 bits.
pub(crate) fn decode_cols_f16(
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

/// Load an entire 1D or 2D tensor into FP16 device memory.
pub(crate) fn load_full_f16(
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
    let (vals, out_r, out_c) = decode_rows_f16(inspector, name, &[(0, rows)])?;
    Ok((upload_f16(runtime, &vals)?, vec![out_r, out_c]))
}

/// Resolve the first existing tensor name among `candidates` or return a descriptive error.
pub(crate) fn resolve_required(
    inspector: &RealCheckpointInspector,
    candidates: &[String],
    label: &str,
) -> Result<String> {
    let refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
    inspector.resolve_first_present(&refs).ok_or_else(|| {
        Sm75Error::Loader(format!(
            "missing required {label} tensor; tried: {}",
            refs.join(", ")
        ))
    })
}

/// Decode a raw BF16/F16/F32 byte slice of `num_elems` elements into FP16 bits.
pub(crate) fn decode_raw_slice_f16(
    raw: &[u8],
    dtype: SafeDType,
    num_elems: usize,
    tensor_name: &str,
) -> Result<Vec<u16>> {
    let mut out = Vec::with_capacity(num_elems);
    match dtype {
        SafeDType::BF16 => {
            let expected = num_elems * 2;
            if raw.len() < expected {
                return Err(Sm75Error::Loader(format!(
                    "BF16 tensor '{tensor_name}' slice {} B < expected {expected} B",
                    raw.len()
                )));
            }
            for chunk in raw[..expected].chunks_exact(2) {
                let v = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                out.push(f32_to_f16_bits_clamped(v));
            }
        }
        SafeDType::F16 => {
            let expected = num_elems * 2;
            if raw.len() < expected {
                return Err(Sm75Error::Loader(format!(
                    "F16 tensor '{tensor_name}' slice {} B < expected {expected} B",
                    raw.len()
                )));
            }
            for chunk in raw[..expected].chunks_exact(2) {
                out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        SafeDType::F32 => {
            let expected = num_elems * 4;
            if raw.len() < expected {
                return Err(Sm75Error::Loader(format!(
                    "F32 tensor '{tensor_name}' slice {} B < expected {expected} B",
                    raw.len()
                )));
            }
            for chunk in raw[..expected].chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(f32_to_f16_bits_clamped(v));
            }
        }
        other => {
            return Err(Sm75Error::Loader(format!(
                "unsupported raw slice dtype {:?} for '{tensor_name}'",
                other
            )));
        }
    }
    Ok(out)
}

/* ========================================================================= */
/* Shared Target lm_head & Dense Linear Helpers for DSpark-7 / MTP3/4        */
/* ========================================================================= */

/// Optional NVFP4 Hot-Vocab draft LM head (`sm75_lm_head_hot_vocab_nvfp4`, e.g. 81,920 hot
/// tokens) reducing MTP4 draft-head HBM traffic by ~4x (716 MB -> 177 MB) with fused 2-stage argmax.
pub struct HotVocabNvfp4Head {
    pub w_hot_nvfp4: DeviceBuffer,
    pub w_hot_scale: DeviceBuffer,
    pub w_scale2: Option<DeviceBuffer>,
    pub hot_to_global_ids: Option<DeviceBuffer>,
    pub hot_vocab_size: usize,
    pub w_is_vec4: bool,
}

impl std::fmt::Debug for HotVocabNvfp4Head {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HotVocabNvfp4Head")
            .field("hot_vocab_size", &self.hot_vocab_size)
            .field("w_is_vec4", &self.w_is_vec4)
            .finish()
    }
}

/// Zero-copy shared reference to the target model's vocab-sharded `lm_head`
/// (`[vocab_local, hidden_size]`), supporting FP16, INT8 W8A16/W8A8, and NVFP4.
#[derive(Clone)]
pub enum SharedTargetLmHead {
    /// Use `refs.lm_head_tp` directly as an FP16 `[vocab_local, hidden_size]` weight matrix.
    Fp16,
    /// Borrow the target runner's single-copy SM75 INT8 Group128 `lm_head_tp`.
    Int8(SharedLmHeadInt8),
    /// Borrow the target runner's Humming-repacked NVFP4 `lm_head_tp` (e.g. `Qwen3.8-27B-NVFP4`).
    Nvfp4 {
        repacked_addr: usize,
        scale_addr: usize,
        scale2_addr: usize,
        locks_addr: usize,
        num_sms: u32,
    },
}

impl std::fmt::Debug for SharedTargetLmHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fp16 => write!(f, "SharedTargetLmHead::Fp16"),
            Self::Int8(s) => f
                .debug_struct("SharedTargetLmHead::Int8")
                .field("mode", &s.mode)
                .field("n", &s.weight.n)
                .field("k", &s.weight.k)
                .finish(),
            Self::Nvfp4 { num_sms, .. } => f
                .debug_struct("SharedTargetLmHead::Nvfp4")
                .field("num_sms", num_sms)
                .finish(),
        }
    }
}

/// Fast FP16 row-major NT linear helper (uses SM75 GEMV for skinny decode, cuBLAS TC otherwise).
#[allow(clippy::too_many_arguments)]
unsafe fn spec_linear_f16_nt(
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
    if (2..=8).contains(&m) && aot.has_transposed_tc_gemm() {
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

/// Dispatch a `DenseLinearWeight` for speculative drafters (`M=2..8` Transposed TC INT8,
/// W8A16 decode `M == 1`, Humming IMMA with `sk=1` strictly gated to `M <= 256` on prefill).
#[allow(clippy::too_many_arguments)]
unsafe fn spec_dispatch_dense_linear(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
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
            spec_linear_f16_nt(cublas, aot, stream, m, n, k, a_fp16, buf.as_ptr(), c_fp16)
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
        DenseLinearWeight::Int8W8A8(flat) => {
            let tc_min_m = transposed_tc_int8_min_m(decode_w8a8);
            if m >= tc_min_m
                && m <= 8
                && aot.has_transposed_tc_gemm()
                && (k % INT8_GROUP_SIZE) == 0
                && (!flat.bs_is_humming_layout || (n % 64) == 0)
            {
                let mark = arena.checkpoint();
                let d_q = arena.alloc((m * k).max(16))?;
                let d_s = arena.alloc_typed::<f32>((m * (k / INT8_GROUP_SIZE)).max(1))?;
                let tc_res = (|| -> Result<bool> {
                    aot.quantize_dynamic_group128_fp16_to_int8(
                        a_fp16,
                        d_q.as_mut_ptr() as *mut i8,
                        d_s.as_mut_ptr() as *mut f32,
                        m as i32,
                        k as i32,
                        stream.raw(),
                    )?;
                    match aot.transposed_tc_gemm_int8_g128_m2_8(
                        d_q.as_ptr() as *const i8,
                        d_s.as_ptr() as *const f32,
                        flat.qweight_flat.as_ptr() as *const i8,
                        flat.w_scale.as_ptr() as *const f32,
                        c_fp16,
                        m as i32,
                        n as i32,
                        k as i32,
                        i32::from(flat.bs_is_humming_layout),
                        stream.raw(),
                    ) {
                        Ok(()) => Ok(true),
                        Err(Sm75Error::AotKernel {
                            status: SM75_ERR_UNSUPPORTED,
                            ..
                        }) => Ok(false),
                        Err(err) => Err(err),
                    }
                })();
                arena.restore(mark);
                if tc_res? {
                    return Ok(());
                }
            }
            if m <= 8 && !decode_w8a8 {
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
            let mark = arena.checkpoint();
            let d_q = arena.alloc((m * k).max(16))?;
            let d_s = arena.alloc_typed::<f32>((m * (k / INT8_GROUP_SIZE)).max(1))?;
            let sk_locks = if m <= 256 { locks } else { std::ptr::null_mut() };
            let res = (|| -> Result<()> {
                aot.quantize_dynamic_group128_fp16_to_int8(
                    a_fp16,
                    d_q.as_mut_ptr() as *mut i8,
                    d_s.as_mut_ptr() as *mut f32,
                    m as i32,
                    k as i32,
                    stream.raw(),
                )?;
                dispatch_w8a8_int8_weight(
                    aot,
                    stream,
                    num_sms,
                    sk_locks,
                    m,
                    n,
                    k,
                    d_q.as_ptr() as *const i8,
                    d_s.as_ptr() as *const f32,
                    flat,
                    c_fp16,
                )
            })();
            arena.restore(mark);
            res
        }
    }
}

/// Stream-K gating policy for `Qwen3.8-27B-NVFP4` dense linear & `lm_head` Humming GEMMs.
///
/// Only small-N single-M-tile shapes (`m <= 16 && n <= 512`) may enable Stream-K; all large-N
/// MLP (`N = 5120 / 8704 / 17408`) and vocab-sharded `lm_head` (`N = 31040..248320`) shapes run
/// deterministic `use_stream_k = 0` (`bm = 16` for `m <= 32`, `bm = 64` for `m > 32`).
#[inline]
pub(crate) fn q38_nvfp4_use_stream_k(m: usize, n: usize, has_locks: bool) -> i32 {
    if m <= 16 && n <= 512 && has_locks {
        1
    } else {
        0
    }
}

/// Project hidden states `[num_rows, hidden_size]` through the target model's shared vocab-sharded
/// `lm_head` (FP16, INT8 W8A16/W8A8, or NVFP4) into `out_logits [num_rows, vocab_local]` FP16.
#[allow(clippy::too_many_arguments)]
unsafe fn project_shared_lm_head(
    refs: &mut SpecRuntimeRefs<'_>,
    shared: &SharedTargetLmHead,
    num_sms: u32,
    locks: *mut i32,
    h_in: *const c_void,
    num_rows: usize,
    hidden_size: usize,
    out_logits: *mut c_void,
) -> Result<()> {
    let vocab_local = (refs.vocab_end - refs.vocab_start) as usize;
    if num_rows == 0 || vocab_local == 0 {
        return Ok(());
    }
    match shared {
        SharedTargetLmHead::Fp16 => {
            if refs.lm_head_tp.is_null() {
                return Err(Sm75Error::InvalidConfig(
                    "SpecRuntimeRefs::lm_head_tp is null for FP16 shared lm_head".to_string(),
                ));
            }
            spec_linear_f16_nt(
                refs.cublas,
                refs.aot,
                refs.stream,
                num_rows,
                vocab_local,
                hidden_size,
                h_in,
                refs.lm_head_tp,
                out_logits,
            )
        }
        SharedTargetLmHead::Int8(sh) => match sh.mode {
            LmHeadQuantMode::W8A16 | LmHeadQuantMode::Fp16 => refs.aot.int8_gemv_w8a16_group128(
                h_in,
                sh.weight.qweight_flat.as_ptr() as *const i8,
                sh.weight.w_scale.as_ptr() as *const f32,
                out_logits,
                num_rows as i32,
                vocab_local as i32,
                hidden_size as i32,
                i32::from(sh.weight.bs_is_humming_layout),
                refs.stream.raw(),
            ),
            LmHeadQuantMode::Int8Group128 => {
                if num_rows <= 8 {
                    refs.aot.int8_gemv_w8a16_group128(
                        h_in,
                        sh.weight.qweight_flat.as_ptr() as *const i8,
                        sh.weight.w_scale.as_ptr() as *const f32,
                        out_logits,
                        num_rows as i32,
                        vocab_local as i32,
                        hidden_size as i32,
                        i32::from(sh.weight.bs_is_humming_layout),
                        refs.stream.raw(),
                    )
                } else {
                    let mark = refs.arena.checkpoint();
                    let d_q = refs.arena.alloc((num_rows * hidden_size).max(16))?;
                    let d_s = refs
                        .arena
                        .alloc_typed::<f32>((num_rows * (hidden_size / INT8_GROUP_SIZE)).max(1))?;
                    let sk_locks = if num_rows <= 256 {
                        locks
                    } else {
                        std::ptr::null_mut()
                    };
                    let res = (|| -> Result<()> {
                        refs.aot.quantize_dynamic_group128_fp16_to_int8(
                            h_in,
                            d_q.as_mut_ptr() as *mut i8,
                            d_s.as_mut_ptr() as *mut f32,
                            num_rows as i32,
                            hidden_size as i32,
                            refs.stream.raw(),
                        )?;
                        dispatch_w8a8_int8_weight(
                            refs.aot,
                            refs.stream,
                            num_sms,
                            sk_locks,
                            num_rows,
                            vocab_local,
                            hidden_size,
                            d_q.as_ptr() as *const i8,
                            d_s.as_ptr() as *const f32,
                            &sh.weight,
                            out_logits,
                        )
                    })();
                    refs.arena.restore(mark);
                    res
                }
            }
        },
        SharedTargetLmHead::Nvfp4 {
            repacked_addr,
            scale_addr,
            scale2_addr,
            locks_addr,
            num_sms: lm_sms,
        } => {
            let use_sk = q38_nvfp4_use_stream_k(num_rows, vocab_local, *locks_addr != 0);
            let bm = if num_rows > 32 { 64u32 } else { 16u32 };
            let mut args = Sm75HummingGemmArgs {
                a: h_in,
                b: *repacked_addr as *const c_void,
                c: out_logits,
                bs: *scale_addr as *const c_void,
                bs2: *scale2_addr as *const c_void,
                sorted_ids: std::ptr::null(),
                expert_ids: std::ptr::null(),
                num_tokens_padded: std::ptr::null(),
                expert_layout: std::ptr::null(),
                routed_scale: std::ptr::null(),
                locks: if use_sk != 0 {
                    *locks_addr as *mut i32
                } else {
                    std::ptr::null_mut()
                },
                shape_m: num_rows as u32,
                shape_n: vocab_local as u32,
                shape_k: hidden_size as u32,
                num_experts: 0,
                top_k: 1,
                num_sms: (*lm_sms).max(num_sms),
                gemm_kind: Sm75HummingGemmKind::Dense as i32,
                weight_dtype: Sm75HummingWeightDType::Nvfp4E2M1 as i32,
                use_routed_scale: 0,
                use_stream_k: use_sk,
            };
            match refs.aot.humming_gemm_bm(&args, bm, refs.stream.raw()) {
                Ok(()) => Ok(()),
                Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    ..
                }) if bm != 16 || args.use_stream_k != 0 => {
                    args.use_stream_k = 0;
                    args.locks = std::ptr::null_mut();
                    refs.aot.humming_gemm_bm(&args, 16, refs.stream.raw())
                }
                Err(err) => Err(err),
            }
        }
    }
}

/* ========================================================================= */
/* Qwen38DSparkGpuDrafter (RadixArk/Qwen3.8-27B-DSpark, 5L Qwen3 Full Attn)  */
/* ========================================================================= */

const DSPARK_PAGE_SIZE: usize = 16;
const DSPARK_DEFAULT_PAGES_PER_SEQ: usize = 128; // 128 * 16 = 2048 KV slots/seq (last page reserved for draft block)
const DSPARK_MAX_KV_BYTES_PER_RANK: usize = 128 * 1024 * 1024;
/// Maximum context tokens processed per chunk inside `Qwen38DSparkGpuDrafter::on_prefill_context`
/// so peak StaticArena scratch stays `< 20 MiB` even at 128K–262K prompt lengths.
pub const DSPARK_CTX_CHUNK: usize = 512;

/// Parsed YaRN RoPE scaling parameters (`rope_parameters` / `rope_scaling`) for `DSpark-7`.
#[derive(Debug, Clone)]
pub struct DSparkYarnRopeConfig {
    pub enabled: bool,
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub truncate: bool,
    pub attention_factor: Option<f64>,
    pub mscale: Option<f64>,
    pub mscale_all_dim: Option<f64>,
}

impl Default for DSparkYarnRopeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            factor: 1.0,
            original_max_position_embeddings: 8192,
            beta_fast: 32.0,
            beta_slow: 1.0,
            truncate: true,
            attention_factor: None,
            mscale: None,
            mscale_all_dim: None,
        }
    }
}

/// Precomputed HF-exact YaRN `inv_freq` + `attention_factor` (`mscale`) table for `DSpark-7`.
#[derive(Debug, Clone)]
pub(crate) struct DSparkYarnRopeTable {
    pub enabled: bool,
    pub head_dim: usize,
    pub attention_factor: f64,
    pub inv_freq: Vec<f64>,
}

impl DSparkYarnRopeTable {
    #[inline]
    fn yarn_get_mscale(scale: f64, mscale: f64) -> f64 {
        if scale <= 1.0 {
            1.0
        } else {
            0.1 * mscale * scale.ln() + 1.0
        }
    }

    /// Exact HuggingFace `Qwen3RotaryEmbedding` (`_compute_yarn_parameters`) computation.
    pub fn from_config(head_dim: usize, rope_theta: f64, cfg: &DSparkYarnRopeConfig) -> Self {
        let half = head_dim / 2;
        let base = rope_theta.max(1.0);
        if !cfg.enabled || half == 0 {
            let inv_freq = (0..half)
                .map(|j| 1.0 / base.powf((2 * j) as f64 / (head_dim.max(2) as f64)))
                .collect();
            return Self {
                enabled: false,
                head_dim,
                attention_factor: 1.0,
                inv_freq,
            };
        }

        let factor = cfg.factor.max(1.0);
        let orig_max_pos = cfg.original_max_position_embeddings.max(1) as f64;
        let dim_f = head_dim as f64;
        let attention_factor = if let Some(af) = cfg.attention_factor.filter(|&v| v > 0.0) {
            af
        } else if let (Some(m), Some(mad)) = (
            cfg.mscale.filter(|&v| v > 0.0),
            cfg.mscale_all_dim.filter(|&v| v > 0.0),
        ) {
            Self::yarn_get_mscale(factor, m) / Self::yarn_get_mscale(factor, mad)
        } else {
            Self::yarn_get_mscale(factor, 1.0)
        };

        let find_correction_dim = |num_rot: f64| -> f64 {
            (dim_f * (orig_max_pos / (num_rot * 2.0 * std::f64::consts::PI)).ln())
                / (2.0 * base.ln())
        };
        let mut low = find_correction_dim(cfg.beta_fast);
        let mut high = find_correction_dim(cfg.beta_slow);
        if cfg.truncate {
            low = low.floor();
            high = high.ceil();
        }
        low = low.max(0.0);
        high = high.min((dim_f - 1.0).max(0.0));
        if (high - low).abs() < 1e-12 {
            high = low + 0.001;
        }

        let mut inv_freq = Vec::with_capacity(half);
        for j in 0..half {
            let pos_freq = base.powf((2 * j) as f64 / dim_f);
            let inv_extrap = 1.0 / pos_freq;
            let inv_interp = 1.0 / (factor * pos_freq);
            let ramp = (((j as f64) - low) / (high - low)).clamp(0.0, 1.0);
            let extrap_factor = 1.0 - ramp;
            inv_freq.push(inv_interp * (1.0 - extrap_factor) + inv_extrap * extrap_factor);
        }

        Self {
            enabled: true,
            head_dim,
            attention_factor,
            inv_freq,
        }
    }

    /// Build interleaved `[positions.len(), head_dim]` `(mscale*cos, mscale*sin)` FP32 table
    /// matching `sm75_interleaved_mrope_3d_fp16`'s `cos_sin_cache` layout.
    pub fn build_cos_sin_for_positions(&self, positions: &[i32]) -> Vec<f32> {
        let half = self.inv_freq.len();
        let mut out = Vec::with_capacity(positions.len() * self.head_dim);
        let scale = self.attention_factor;
        for &pos in positions {
            let p = pos as f64;
            for &inv in &self.inv_freq[..half] {
                let (s, c) = (p * inv).sin_cos();
                out.push((c * scale) as f32);
                out.push((s * scale) as f32);
            }
        }
        out
    }
}

/// Compute `(skip_head, keep_tail, new_kv_len)` for ingesting `cnt` context tokens into a DSpark
/// KV ring of capacity `ctx_window_tokens`.
#[inline]
pub(crate) fn compute_dspark_ring_ingest_slice(
    cur_kv_len: usize,
    cnt: usize,
    ctx_window_tokens: usize,
) -> (usize, usize, usize) {
    let win = ctx_window_tokens.max(1);
    let skip = cnt.saturating_sub(win);
    let keep = cnt - skip;
    let new_len = cur_kv_len.saturating_add(cnt).min(win);
    (skip, keep, new_len)
}

/// Build the official `DSpark-7` semi-AR input block `[anchor, mask_token_id * (blk - 1)]`
/// and positions `[base_pos, ..., base_pos + blk - 1]` (all `blk` output rows `0..blk` predict
/// draft tokens `0..blk`).
#[inline]
pub(crate) fn build_dspark_draft_block_inputs(
    anchor_token: u32,
    mask_token_id: u32,
    base_pos: u32,
    block_size: usize,
) -> (Vec<i32>, Vec<i32>) {
    let blk = block_size.max(1);
    let mut toks = Vec::with_capacity(blk);
    let mut pos = Vec::with_capacity(blk);
    for j in 0..blk {
        toks.push(if j == 0 {
            anchor_token as i32
        } else {
            mask_token_id as i32
        });
        pos.push((base_pos + j as u32) as i32);
    }
    (toks, pos)
}

/// Pure CPU reference implementation of `dspark.py` `VanillaMarkov` sequential logit refinement:
/// `logits[j] = base_logits[j] + w2 @ w1[prev_tok]` for `j = 0..k_draft`, where
/// `prev_tok = anchor_token` for `j == 0` and `prev_tok = drafted[j - 1]` for `j > 0`.
#[allow(dead_code)]
pub(crate) fn apply_vanilla_markov_sequence_f32(
    base_logits: &[f32],
    w1: &[f32],
    w2: &[f32],
    vocab_size: usize,
    rank: usize,
    k_draft: usize,
    anchor_token: u32,
) -> Vec<u32> {
    let mut drafted = Vec::with_capacity(k_draft);
    let mut prev_tok = anchor_token as usize;
    for j in 0..k_draft {
        let row_base = j * vocab_size;
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let w1_row = if prev_tok < vocab_size {
            Some(&w1[prev_tok * rank..(prev_tok + 1) * rank])
        } else {
            None
        };
        for v in 0..vocab_size {
            let mut logit = base_logits[row_base + v];
            if let Some(emb) = w1_row {
                let w2_row = &w2[v * rank..(v + 1) * rank];
                let mut dot = 0.0f32;
                for r in 0..rank {
                    dot += emb[r] * w2_row[r];
                }
                logit += dot;
            }
            if logit > best_val {
                best_val = logit;
                best_id = v;
            }
        }
        drafted.push(best_id as u32);
        prev_tok = best_id;
    }
    drafted
}

/// Parsed architecture & runtime configuration for `RadixArk/Qwen3.8-27B-DSpark`.
#[derive(Debug, Clone)]
pub struct Qwen38DSparkConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub block_size: usize,
    pub num_spec_tokens: usize,
    pub mask_token_id: u32,
    pub rope_theta: f32,
    pub yarn_rope: DSparkYarnRopeConfig,
    pub rms_norm_eps: f32,
    pub add_unit_offset: bool,
    pub target_layer_ids: Vec<u32>,
    pub confidence_head_alpha: f32,
    pub confidence_threshold: f32,
    pub markov_rank: u32,
}

impl Default for Qwen38DSparkConfig {
    fn default() -> Self {
        Self {
            num_layers: 5,
            hidden_size: 5120,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            intermediate_size: 17_408,
            block_size: 7,
            num_spec_tokens: 7,
            mask_token_id: DFLASH2_QWEN38_MASK_TOKEN_ID,
            rope_theta: 10_000_000.0,
            yarn_rope: DSparkYarnRopeConfig::default(),
            rms_norm_eps: 1e-6,
            add_unit_offset: false,
            target_layer_ids: DSPARK_TARGET_LAYERS.to_vec(),
            confidence_head_alpha: DSPARK_DEFAULT_CONFIDENCE_ALPHA,
            confidence_threshold: 0.0,
            markov_rank: DSPARK_DEFAULT_MARKOV_RANK,
        }
    }
}

impl Qwen38DSparkConfig {
    fn from_dir(
        dir: &Path,
        num_spec_tokens: u32,
        block_size: u32,
        confidence_alpha: f32,
        markov_rank: u32,
    ) -> Self {
        let mut cfg = Self::default();
        let cfg_path = dir.join("config.json");
        if let Ok(text) = std::fs::read_to_string(&cfg_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) {
                if let Some(v) = val.get("num_hidden_layers").and_then(|x| x.as_u64()) {
                    cfg.num_layers = (v as usize).max(1);
                }
                if let Some(v) = val.get("hidden_size").and_then(|x| x.as_u64()) {
                    cfg.hidden_size = v as usize;
                }
                if let Some(v) = val.get("num_attention_heads").and_then(|x| x.as_u64()) {
                    cfg.num_attention_heads = v as usize;
                }
                if let Some(v) = val.get("num_key_value_heads").and_then(|x| x.as_u64()) {
                    cfg.num_key_value_heads = v as usize;
                }
                if let Some(v) = val.get("head_dim").and_then(|x| x.as_u64()) {
                    cfg.head_dim = v as usize;
                } else if cfg.num_attention_heads > 0 {
                    cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
                }
                if let Some(v) = val.get("intermediate_size").and_then(|x| x.as_u64()) {
                    cfg.intermediate_size = v as usize;
                }
                if let Some(v) = val.get("rms_norm_eps").and_then(|x| x.as_f64()) {
                    cfg.rms_norm_eps = v as f32;
                }
                let rope_obj = val
                    .get("rope_parameters")
                    .filter(|x| x.is_object())
                    .or_else(|| val.get("rope_scaling").filter(|x| x.is_object()));
                if let Some(v) = val
                    .get("rope_theta")
                    .and_then(|x| x.as_f64())
                    .or_else(|| rope_obj.and_then(|r| r.get("rope_theta").and_then(|x| x.as_f64())))
                {
                    cfg.rope_theta = v as f32;
                }
                if let Some(r) = rope_obj {
                    let rtype = r
                        .get("rope_type")
                        .or_else(|| r.get("type"))
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if rtype == "yarn" {
                        cfg.yarn_rope.enabled = true;
                        if let Some(v) = r.get("factor").and_then(|x| x.as_f64()) {
                            cfg.yarn_rope.factor = v;
                        }
                        if let Some(v) = r
                            .get("original_max_position_embeddings")
                            .and_then(|x| x.as_u64())
                            .or_else(|| val.get("max_position_embeddings").and_then(|x| x.as_u64()))
                        {
                            cfg.yarn_rope.original_max_position_embeddings = v as usize;
                        }
                        if let Some(v) = r.get("beta_fast").and_then(|x| x.as_f64()) {
                            cfg.yarn_rope.beta_fast = v;
                        }
                        if let Some(v) = r.get("beta_slow").and_then(|x| x.as_f64()) {
                            cfg.yarn_rope.beta_slow = v;
                        }
                        if let Some(v) = r.get("truncate").and_then(|x| x.as_bool()) {
                            cfg.yarn_rope.truncate = v;
                        }
                        cfg.yarn_rope.attention_factor =
                            r.get("attention_factor").and_then(|x| x.as_f64());
                        cfg.yarn_rope.mscale = r.get("mscale").and_then(|x| x.as_f64());
                        cfg.yarn_rope.mscale_all_dim =
                            r.get("mscale_all_dim").and_then(|x| x.as_f64());
                    }
                }
                // Official `RadixArk/Qwen3.8-27B-DSpark` uses 1-centered Qwen3 RMSNorm (`false`).
                if let Some(v) = val.get("add_unit_offset").and_then(|x| x.as_bool()) {
                    cfg.add_unit_offset = v;
                }
                let sub = val
                    .get("dspark_config")
                    .or_else(|| val.get("dflash_config"))
                    .unwrap_or(&val);
                if let Some(v) = sub
                    .get("block_size")
                    .or_else(|| val.get("block_size"))
                    .and_then(|x| x.as_u64())
                {
                    cfg.block_size = (v as usize).max(1);
                }
                if let Some(v) = sub
                    .get("mask_token_id")
                    .or_else(|| val.get("mask_token_id"))
                    .and_then(|x| x.as_u64())
                {
                    cfg.mask_token_id = v as u32;
                }
                if let Some(v) = sub
                    .get("confidence_head_alpha")
                    .or_else(|| val.get("confidence_head_alpha"))
                    .and_then(|x| x.as_f64())
                {
                    cfg.confidence_head_alpha = v as f32;
                }
                if let Some(v) = sub
                    .get("markov_rank")
                    .or_else(|| val.get("markov_rank"))
                    .and_then(|x| x.as_u64())
                {
                    cfg.markov_rank = (v as u32).max(1);
                }
                if let Some(arr) = sub
                    .get("target_layer_ids")
                    .or_else(|| val.get("target_layer_ids"))
                    .and_then(|x| x.as_array())
                {
                    let parsed: Vec<u32> = arr
                        .iter()
                        .filter_map(|x| x.as_u64().map(|n| n as u32))
                        .collect();
                    if !parsed.is_empty() {
                        cfg.target_layer_ids = parsed;
                    }
                }
            }
        }
        if num_spec_tokens > 0 {
            cfg.num_spec_tokens = num_spec_tokens as usize;
        }
        if block_size > 0 {
            cfg.block_size = (block_size as usize).max(cfg.num_spec_tokens);
        }
        if confidence_alpha > 0.0 {
            cfg.confidence_head_alpha = confidence_alpha;
        }
        if markov_rank > 0 {
            cfg.markov_rank = markov_rank;
        }
        cfg
    }
}

/// Optional `VanillaMarkov` low-rank transition head (`dspark.py:182-217`):
/// `w1_host` stays in Host RAM (0 MiB VRAM), while `w2_gpu` is vocab-sharded across TP ranks.
struct DSparkMarkovHead {
    w1_host: Vec<u16>,    // [vocab_size, rank_dim] FP16 in Host RAM
    w2_gpu: DeviceBuffer, // [vocab_local, rank_dim] FP16 vocab-sharded on GPU
    vocab_size: usize,
    vocab_local: usize,
    rank_dim: usize,
}

struct DSparkLayerWeights {
    input_layernorm: DeviceBuffer,
    q_proj: DenseLinearWeight,
    k_proj: DenseLinearWeight,
    v_proj: DenseLinearWeight,
    q_norm: Option<DeviceBuffer>,
    k_norm: Option<DeviceBuffer>,
    o_proj: DenseLinearWeight,
    post_attention_layernorm: DeviceBuffer,
    gate_up_proj: DenseLinearWeight,
    down_proj: DenseLinearWeight,
}

impl DSparkLayerWeights {
    fn vram_bytes(&self) -> u64 {
        (self.input_layernorm.len()
            + self.q_proj.vram_bytes()
            + self.k_proj.vram_bytes()
            + self.v_proj.vram_bytes()
            + self.q_norm.as_ref().map_or(0, DeviceBuffer::len)
            + self.k_norm.as_ref().map_or(0, DeviceBuffer::len)
            + self.o_proj.vram_bytes()
            + self.post_attention_layernorm.len()
            + self.gate_up_proj.vram_bytes()
            + self.down_proj.vram_bytes()) as u64
    }
}

/// Real GPU `RadixArk/Qwen3.8-27B-DSpark` 5-layer Qwen3 Full-Attention semi-autoregressive
/// 7-token probabilistic speculative drafter sharing the target model's `embed_tokens` and `lm_head`.
pub struct Qwen38DSparkGpuDrafter {
    cfg: Qwen38DSparkConfig,
    q_heads_local: usize,
    kv_heads_local: usize,
    inter_local: usize,
    fc_in_dim: usize,
    max_seq_slots: usize,
    pages_per_seq: usize,
    ctx_window_tokens: usize,
    window_tokens: usize,
    num_sms: u32,
    decode_w8a8: bool,
    yarn_table: DSparkYarnRopeTable,
    // GPU weights
    fc: Option<DenseLinearWeight>,
    hidden_norm: Option<DeviceBuffer>,
    layers: Vec<DSparkLayerWeights>,
    final_norm: DeviceBuffer,
    confidence_head_w: Option<DeviceBuffer>, // FP16 [1, H]
    markov_head: Option<DSparkMarkovHead>,
    humming_locks: DeviceBuffer,
    // Compact 5-layer paged FP16 KV cache: per layer `[max_seq_slots * pages_per_seq, 16, kv_h, hd]`
    k_caches: Vec<DeviceBuffer>,
    v_caches: Vec<DeviceBuffer>,
    /// Number of valid committed context KV tokens stored per sequence slot (`0..=window_tokens`).
    seq_kv_lens: Vec<usize>,
    /// Shared target `lm_head` reference (FP16 / INT8 W8A16 / NVFP4).
    shared_lm_head: SharedTargetLmHead,
    quant_summary: Int8QuantSummary,
    weights_vram_bytes: u64,
}

impl std::fmt::Debug for Qwen38DSparkGpuDrafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen38DSparkGpuDrafter")
            .field("num_layers", &self.cfg.num_layers)
            .field("hidden_size", &self.cfg.hidden_size)
            .field("q_heads_local", &self.q_heads_local)
            .field("kv_heads_local", &self.kv_heads_local)
            .field("head_dim", &self.cfg.head_dim)
            .field("inter_local", &self.inter_local)
            .field("num_spec_tokens", &self.cfg.num_spec_tokens)
            .field("block_size", &self.cfg.block_size)
            .field("window_tokens", &self.window_tokens)
            .field("weights_vram_mib", &(self.weights_vram_bytes / (1024 * 1024)))
            .finish()
    }
}

impl Qwen38DSparkGpuDrafter {
    /// Load `RadixArk/Qwen3.8-27B-DSpark` with default FP16/INT8 settings.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        draft_model_path: &str,
        num_spec_tokens: u32,
        block_size: u32,
        confidence_alpha: f32,
        markov_rank: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
    ) -> Result<Self> {
        Self::load_with_quant(
            draft_model_path,
            num_spec_tokens,
            block_size,
            confidence_alpha,
            markov_rank,
            rank,
            world_size,
            device_id,
            runtime,
            max_num_seqs,
            DenseQuantMode::Int8Group128,
            DEFAULT_INT8_SQNR_MIN_DB,
            true,
            56,
        )
    }

    /// Load `RadixArk/Qwen3.8-27B-DSpark` real safetensors weights with explicit INT8/FP16 control.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_quant(
        draft_model_path: &str,
        num_spec_tokens: u32,
        block_size: u32,
        confidence_alpha: f32,
        markov_rank: u32,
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
        runtime.set_device(device_id)?;
        let dir = Path::new(draft_model_path);
        let cfg = Qwen38DSparkConfig::from_dir(
            dir,
            num_spec_tokens,
            block_size,
            confidence_alpha,
            markov_rank,
        );
        let inspector = RealCheckpointInspector::open(draft_model_path)?;

        let tp = (world_size as usize).max(1);
        let r = rank as usize;
        if r >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "Qwen38DSparkGpuDrafter rank={r} >= tp={tp}"
            )));
        }
        if cfg.num_attention_heads % tp != 0 || cfg.intermediate_size % tp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "Qwen38DSparkGpuDrafter Q={} / inter={} not divisible by tp={tp}",
                cfg.num_attention_heads, cfg.intermediate_size
            )));
        }

        let q_heads_local = cfg.num_attention_heads / tp;
        let kv_heads_local = (cfg.num_key_value_heads / tp).max(1);
        let kv_rank = if tp > cfg.num_key_value_heads {
            (r * cfg.num_key_value_heads) / tp
        } else {
            r
        };
        let inter_local = cfg.intermediate_size / tp;
        let h = cfg.hidden_size;
        let hd = cfg.head_dim;

        let mut quant_summary = Int8QuantSummary::default();

        // Optional target-feature `fc.weight` (`[H, 5*H]`) & `hidden_norm.weight` (`[H]`).
        let fc_name = inspector.resolve_first_present(&[
            "fc.weight",
            "model.fc.weight",
            "draft_model.fc.weight",
        ]);
        let (fc, fc_in_dim) = if let Some(ref name) = fc_name {
            let meta = inspector
                .tensor_meta(name)
                .ok_or_else(|| Sm75Error::Loader(format!("missing meta for '{name}'")))?;
            let (rows, cols) = (meta.shape[0], meta.shape[1]);
            let (host, n, k) = decode_rows_host(&inspector, name, &[(0, rows)])?;
            let w = quantize_and_upload_dense_weight(
                runtime,
                name,
                host,
                n,
                k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;
            (Some(w), cols)
        } else {
            (None, h)
        };

        let hidden_norm = inspector
            .resolve_first_present(&[
                "hidden_norm.weight",
                "model.hidden_norm.weight",
                "draft_model.hidden_norm.weight",
            ])
            .map(|n| load_full_f16(&inspector, runtime, &n).map(|(b, _)| b))
            .transpose()?;

        let confidence_head_w = inspector
            .resolve_first_present(&[
                "confidence_head.weight",
                "model.confidence_head.weight",
                "confidence_proj.weight",
            ])
            .map(|n| load_full_f16(&inspector, runtime, &n).map(|(b, _)| b))
            .transpose()?;

        // Optional `VanillaMarkov` head (`dspark.py:182-217`): keep `w1` on Host RAM (0 MiB VRAM)
        // and shard `w2` along vocab across TP ranks (`~30.3 MiB/rank` on TP4).
        let markov_w1_name = inspector.resolve_first_present(&[
            "markov_head.markov_w1.weight",
            "model.markov_head.markov_w1.weight",
            "draft_model.markov_head.markov_w1.weight",
        ]);
        let markov_w2_name = inspector.resolve_first_present(&[
            "markov_head.markov_w2.weight",
            "model.markov_head.markov_w2.weight",
            "draft_model.markov_head.markov_w2.weight",
        ]);
        let markov_head = match (markov_w1_name, markov_w2_name) {
            (Some(w1_name), Some(w2_name)) => {
                let w1_meta = inspector
                    .tensor_meta(&w1_name)
                    .ok_or_else(|| Sm75Error::Loader(format!("missing meta for '{w1_name}'")))?;
                let w2_meta = inspector
                    .tensor_meta(&w2_name)
                    .ok_or_else(|| Sm75Error::Loader(format!("missing meta for '{w2_name}'")))?;
                if w1_meta.shape.len() == 2 && w1_meta.shape == w2_meta.shape {
                    let mk_vocab = w1_meta.shape[0];
                    let mk_rank = w1_meta.shape[1];
                    let v_off = (mk_vocab * r) / tp;
                    let v_end = (mk_vocab * (r + 1)) / tp;
                    let v_local = v_end.saturating_sub(v_off);
                    let (w1_host, _, _) =
                        decode_rows_f16(&inspector, &w1_name, &[(0, mk_vocab)])?;
                    let (w2_f16, _, _) =
                        decode_rows_f16(&inspector, &w2_name, &[(v_off, v_end)])?;
                    let w2_gpu = upload_f16(runtime, &w2_f16)?;
                    Some(DSparkMarkovHead {
                        w1_host,
                        w2_gpu,
                        vocab_size: mk_vocab,
                        vocab_local: v_local,
                        rank_dim: mk_rank,
                    })
                } else {
                    tracing::warn!(
                        rank,
                        w1_shape = ?w1_meta.shape,
                        w2_shape = ?w2_meta.shape,
                        "skipping DSpark markov_head with mismatched shapes"
                    );
                    None
                }
            }
            _ => None,
        };

        let layer_prefix = if inspector.has_tensor("model.layers.0.input_layernorm.weight") {
            "model.layers."
        } else if inspector.has_tensor("layers.0.input_layernorm.weight") {
            "layers."
        } else if inspector.has_tensor("draft_model.layers.0.input_layernorm.weight") {
            "draft_model.layers."
        } else {
            "model.layers."
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let lp = format!("{layer_prefix}{l}.");
            let (input_layernorm, _) =
                load_full_f16(&inspector, runtime, &format!("{lp}input_layernorm.weight"))?;
            let (post_attention_layernorm, _) = load_full_f16(
                &inspector,
                runtime,
                &format!("{lp}post_attention_layernorm.weight"),
            )?;

            let q_rows = q_heads_local * hd;
            let kv_rows = kv_heads_local * hd;
            let q_name = format!("{lp}self_attn.q_proj.weight");
            let k_name = format!("{lp}self_attn.k_proj.weight");
            let v_name = format!("{lp}self_attn.v_proj.weight");
            let o_name = format!("{lp}self_attn.o_proj.weight");

            let (q_host, q_n, q_k) =
                decode_rows_host(&inspector, &q_name, &[(r * q_rows, (r + 1) * q_rows)])?;
            let (k_host, k_n, k_k) = decode_rows_host(
                &inspector,
                &k_name,
                &[(kv_rank * kv_rows, (kv_rank + 1) * kv_rows)],
            )?;
            let (v_host, v_n, v_k) = decode_rows_host(
                &inspector,
                &v_name,
                &[(kv_rank * kv_rows, (kv_rank + 1) * kv_rows)],
            )?;
            let (o_host, o_n, o_k) =
                decode_cols_host(&inspector, &o_name, r * q_rows, (r + 1) * q_rows)?;

            let q_proj = quantize_and_upload_dense_weight(
                runtime,
                &q_name,
                q_host,
                q_n,
                q_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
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
                rank,
                &mut quant_summary,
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
                rank,
                &mut quant_summary,
            )?;
            let o_proj = quantize_and_upload_dense_weight(
                runtime,
                &o_name,
                o_host,
                o_n,
                o_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;

            let q_norm = inspector
                .resolve_first_present(&[&format!("{lp}self_attn.q_norm.weight")])
                .map(|n| load_full_f16(&inspector, runtime, &n).map(|(b, _)| b))
                .transpose()?;
            let k_norm = inspector
                .resolve_first_present(&[&format!("{lp}self_attn.k_norm.weight")])
                .map(|n| load_full_f16(&inspector, runtime, &n).map(|(b, _)| b))
                .transpose()?;

            let g_name = format!("{lp}mlp.gate_proj.weight");
            let u_name = format!("{lp}mlp.up_proj.weight");
            let d_name = format!("{lp}mlp.down_proj.weight");
            let (g_host, _, g_k) = decode_rows_host(
                &inspector,
                &g_name,
                &[(r * inter_local, (r + 1) * inter_local)],
            )?;
            let (u_host, _, _) = decode_rows_host(
                &inspector,
                &u_name,
                &[(r * inter_local, (r + 1) * inter_local)],
            )?;
            let gu_host = SlicedWeightHost::concat(g_host, u_host);
            let gate_up_proj = quantize_and_upload_dense_weight(
                runtime,
                &format!("{lp}mlp.gate_up_proj.weight"),
                gu_host,
                2 * inter_local,
                g_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;
            let (d_host, d_n, d_k) =
                decode_cols_host(&inspector, &d_name, r * inter_local, (r + 1) * inter_local)?;
            let down_proj = quantize_and_upload_dense_weight(
                runtime,
                &d_name,
                d_host,
                d_n,
                d_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;

            layers.push(DSparkLayerWeights {
                input_layernorm,
                q_proj,
                k_proj,
                v_proj,
                q_norm,
                k_norm,
                o_proj,
                post_attention_layernorm,
                gate_up_proj,
                down_proj,
            });
        }

        let norm_name = resolve_required(
            &inspector,
            &[
                "model.norm.weight".to_string(),
                "norm.weight".to_string(),
                "draft_model.norm.weight".to_string(),
            ],
            "DSpark final norm",
        )?;
        let (final_norm, _) = load_full_f16(&inspector, runtime, &norm_name)?;

        let max_seq_slots = max_num_seqs.clamp(1, 64);
        let draft_scratch_pages = cfg.block_size.div_ceil(DSPARK_PAGE_SIZE).max(1);
        let min_pages_per_seq = (draft_scratch_pages + 1).max(4);
        let bytes_per_page_all_layers =
            cfg.num_layers * 2 * DSPARK_PAGE_SIZE * kv_heads_local * hd * 2;
        let max_pages_total = (DSPARK_MAX_KV_BYTES_PER_RANK / bytes_per_page_all_layers.max(1))
            .max(max_seq_slots * min_pages_per_seq);
        let pages_per_seq = (max_pages_total / max_seq_slots)
            .clamp(min_pages_per_seq, DSPARK_DEFAULT_PAGES_PER_SEQ);
        // Reserve the final `draft_scratch_pages` per sequence exclusively for transient draft-block
        // K/V so drafting NEVER overwrites committed context KV on long prompts (`> ctx_window_tokens`).
        let ctx_window_tokens = (pages_per_seq - draft_scratch_pages) * DSPARK_PAGE_SIZE;
        let window_tokens = ctx_window_tokens;
        let total_pages = max_seq_slots * pages_per_seq;
        let one_layer_kv_bytes = total_pages * DSPARK_PAGE_SIZE * kv_heads_local * hd * 2;

        let mut k_caches = Vec::with_capacity(cfg.num_layers);
        let mut v_caches = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            k_caches.push(runtime.alloc_device(one_layer_kv_bytes)?);
            v_caches.push(runtime.alloc_device(one_layer_kv_bytes)?);
        }

        let mut humming_locks = runtime.alloc_device(16_384 * std::mem::size_of::<i32>())?;
        let zero_stream = runtime.create_stream()?;
        humming_locks.zero_async(&zero_stream)?;
        zero_stream.synchronize()?;

        let yarn_table =
            DSparkYarnRopeTable::from_config(hd, cfg.rope_theta as f64, &cfg.yarn_rope);

        let mut weights_vram_bytes = final_norm.len() as u64
            + fc.as_ref().map_or(0, |w| w.vram_bytes() as u64)
            + hidden_norm.as_ref().map_or(0, |b| b.len() as u64)
            + confidence_head_w.as_ref().map_or(0, |b| b.len() as u64)
            + markov_head.as_ref().map_or(0, |m| m.w2_gpu.len() as u64);
        for lw in &layers {
            weights_vram_bytes += lw.vram_bytes();
        }
        weights_vram_bytes += (cfg.num_layers * 2 * one_layer_kv_bytes) as u64;

        inspector.advise_dontneed_loaded_shards();
        tracing::info!(
            rank,
            tp,
            num_layers = cfg.num_layers,
            hidden_size = h,
            q_heads_local,
            kv_heads_local,
            head_dim = hd,
            inter_local,
            block_size = cfg.block_size,
            ctx_window_tokens,
            yarn_enabled = yarn_table.enabled,
            yarn_mscale = format_args!("{:.4}", yarn_table.attention_factor),
            has_markov_head = markov_head.is_some(),
            weights_mib = weights_vram_bytes / (1024 * 1024),
            "loaded Qwen38DSparkGpuDrafter real weights"
        );

        Ok(Self {
            cfg,
            q_heads_local,
            kv_heads_local,
            inter_local,
            fc_in_dim,
            max_seq_slots,
            pages_per_seq,
            ctx_window_tokens,
            window_tokens,
            num_sms: num_sms.max(1),
            decode_w8a8: env_int8_decode_w8a8(),
            yarn_table,
            fc,
            hidden_norm,
            layers,
            final_norm,
            confidence_head_w,
            markov_head,
            humming_locks,
            k_caches,
            v_caches,
            seq_kv_lens: vec![0; max_seq_slots],
            shared_lm_head: SharedTargetLmHead::Fp16,
            quant_summary,
            weights_vram_bytes,
        })
    }

    pub fn set_shared_lm_head(&mut self, lm_head: SharedTargetLmHead) {
        self.shared_lm_head = lm_head;
    }

    pub fn set_confidence_threshold(&mut self, threshold: f32) {
        self.cfg.confidence_threshold = threshold.clamp(0.0, 1.0);
    }

    #[inline]
    pub fn num_spec_tokens(&self) -> usize {
        self.cfg.num_spec_tokens
    }

    #[inline]
    pub fn block_size(&self) -> usize {
        self.cfg.block_size
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.cfg.num_layers
    }

    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }

    #[inline]
    pub fn target_layer_ids(&self) -> &[u32] {
        &self.cfg.target_layer_ids
    }

    #[inline]
    pub fn weights_vram_bytes(&self) -> u64 {
        self.weights_vram_bytes
    }

    #[inline]
    pub fn has_confidence_head(&self) -> bool {
        self.confidence_head_w.is_some()
    }

    #[inline]
    pub fn has_markov_head(&self) -> bool {
        self.markov_head.is_some()
    }

    #[inline]
    pub fn yarn_enabled(&self) -> bool {
        self.yarn_table.enabled
    }

    #[inline]
    pub fn ctx_window_tokens(&self) -> usize {
        self.ctx_window_tokens
    }

    #[inline]
    pub fn seq_kv_len(&self, seq_slot: u32) -> usize {
        let s = (seq_slot as usize) % self.max_seq_slots;
        self.seq_kv_lens[s]
    }

    #[inline]
    pub fn draft_config(&self) -> &Qwen38DSparkConfig {
        &self.cfg
    }

    #[inline]
    pub(crate) fn quant_summary(&self) -> &Int8QuantSummary {
        &self.quant_summary
    }

    /// Calibrated DSpark confidence score `sigmoid(alpha * (logit_odds - 0.18 * step_idx))`.
    #[inline]
    pub fn calibrated_confidence(&self, top1_prob: f32, step_index: usize) -> f32 {
        let p = top1_prob.clamp(1e-4, 1.0 - 1e-4);
        let raw_logit = (p / (1.0 - p)).ln() - 0.18 * (step_index as f32);
        let scaled = self.cfg.confidence_head_alpha * raw_logit;
        1.0 / (1.0 + (-scaled).exp())
    }

    pub fn reset_seq_slot(&mut self, seq_slot: u32) {
        let s = (seq_slot as usize) % self.max_seq_slots;
        self.seq_kv_lens[s] = 0;
    }

    /// Project target 5-layer auxiliary hidden states `[num_tokens, 5 * H]` -> `[num_tokens, H]`
    /// and append projected K/V into each draft layer's compact paged FP16 KV cache.
    ///
    /// Processes tokens in bounded `DSPARK_CTX_CHUNK = 512` chunks and skips any leading tokens
    /// that would immediately be overwritten in the `ctx_window_tokens` ring buffer, keeping peak
    /// arena scratch `< 20 MiB` even for 128K–262K prompts.
    #[allow(clippy::too_many_arguments)]
    pub fn on_prefill_context(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        seq_start_positions: &[u32],
        seq_token_counts: &[u32],
        d_aux_hidden: *const c_void,
    ) -> Result<()> {
        if d_aux_hidden.is_null() || seq_slots.is_empty() {
            return Ok(());
        }
        let ctx_win = self.ctx_window_tokens.max(1);
        if refs.runtime.backend() != CudaBackend::RealCuda {
            for (&slot, &cnt) in seq_slots.iter().zip(seq_token_counts.iter()) {
                let s = (slot as usize) % self.max_seq_slots;
                let (_, _, new_len) =
                    compute_dspark_ring_ingest_slice(self.seq_kv_lens[s], cnt as usize, ctx_win);
                self.seq_kv_lens[s] = new_len;
            }
            return Ok(());
        }

        let total_tokens: usize = seq_token_counts.iter().map(|&c| c as usize).sum();
        if total_tokens == 0 {
            return Ok(());
        }

        let h = self.cfg.hidden_size;
        let hd = self.cfg.head_dim;
        let kv_h = self.kv_heads_local;
        let kv_dim = kv_h * hd;
        let add_unit = i32::from(self.cfg.add_unit_offset);
        let locks = self.humming_locks.raw_mut_ptr() as *mut i32;
        let aux_row_bytes = self.fc_in_dim * 2;
        let use_yarn = self.yarn_table.enabled;

        let mut seq_row_off = 0usize;
        for ((&slot_u, &start_pos), &cnt_u) in seq_slots
            .iter()
            .zip(seq_start_positions.iter())
            .zip(seq_token_counts.iter())
        {
            let cnt = cnt_u as usize;
            if cnt == 0 {
                continue;
            }
            let s = (slot_u as usize) % self.max_seq_slots;
            let base_page = s * self.pages_per_seq;
            let (skip, keep, new_len) =
                compute_dspark_ring_ingest_slice(self.seq_kv_lens[s], cnt, ctx_win);
            self.seq_kv_lens[s] = new_len;

            let seq_keep_row_base = seq_row_off + skip;
            let seq_keep_pos_base = start_pos as usize + skip;
            seq_row_off += cnt;

            let mut chunk_off = 0usize;
            while chunk_off < keep {
                let ct = (keep - chunk_off).min(DSPARK_CTX_CHUNK);
                let mut h_positions = Vec::with_capacity(ct);
                let mut h_slots = Vec::with_capacity(ct);
                for j in 0..ct {
                    let pos = seq_keep_pos_base + chunk_off + j;
                    let ring_pos = pos % ctx_win;
                    let page_id = base_page + (ring_pos / DSPARK_PAGE_SIZE);
                    let page_off = ring_pos % DSPARK_PAGE_SIZE;
                    h_positions.push(pos as i32);
                    h_slots.push((page_id * DSPARK_PAGE_SIZE + page_off) as i64);
                }

                let chunk_aux_ptr = unsafe {
                    (d_aux_hidden as *const u8)
                        .add((seq_keep_row_base + chunk_off) * aux_row_bytes)
                        as *const c_void
                };

                let mark = refs.arena.checkpoint();
                let res = (|refs: &mut SpecRuntimeRefs<'_>| -> Result<()> {
                    let d_pos = refs.arena.alloc_typed::<i32>(ct)?;
                    let d_slot_map = refs.arena.alloc_typed::<i64>(ct)?;
                    let d_ctx_h = refs.arena.alloc(ct * h * 2)?;
                    let d_k = refs.arena.alloc(ct * kv_dim * 2)?;
                    let d_v = refs.arena.alloc(ct * kv_dim * 2)?;

                    let yarn_bufs = if use_yarn {
                        let h_cs = self.yarn_table.build_cos_sin_for_positions(&h_positions);
                        let mut h_p3d = Vec::with_capacity(3 * ct);
                        for _ in 0..3 {
                            for t in 0..ct {
                                h_p3d.push(t as i32);
                            }
                        }
                        let d_p3d = refs.arena.alloc_typed::<i32>(3 * ct)?;
                        let d_cs = refs.arena.alloc_typed::<f32>(h_cs.len())?;
                        unsafe {
                            refs.runtime.memcpy_h2d_async(
                                d_p3d.as_mut_ptr(),
                                bytemuck::cast_slice(&h_p3d),
                                refs.stream,
                            )?;
                            refs.runtime.memcpy_h2d_async(
                                d_cs.as_mut_ptr(),
                                bytemuck::cast_slice(&h_cs),
                                refs.stream,
                            )?;
                        }
                        Some((d_p3d, d_cs))
                    } else {
                        None
                    };

                    unsafe {
                        refs.runtime.memcpy_h2d_async(
                            d_pos.as_mut_ptr(),
                            bytemuck::cast_slice(&h_positions),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_h2d_async(
                            d_slot_map.as_mut_ptr(),
                            bytemuck::cast_slice(&h_slots),
                            refs.stream,
                        )?;

                        if let Some(ref fc_w) = self.fc {
                            spec_dispatch_dense_linear(
                                refs.aot,
                                refs.cublas,
                                refs.stream,
                                refs.arena,
                                self.num_sms,
                                self.decode_w8a8,
                                locks,
                                ct,
                                h,
                                self.fc_in_dim,
                                chunk_aux_ptr,
                                fc_w,
                                d_ctx_h.as_mut_ptr(),
                            )?;
                        } else {
                            // Take the first tapped layer `[ct, H]` directly when no `fc` projection exists.
                            refs.runtime.memcpy_d2d_async(
                                d_ctx_h.as_mut_ptr(),
                                chunk_aux_ptr,
                                ct * h * 2,
                                refs.stream,
                            )?;
                        }

                        if let Some(ref hn) = self.hidden_norm {
                            refs.aot.rmsnorm_fp16(
                                d_ctx_h.as_ptr(),
                                hn.as_ptr(),
                                d_ctx_h.as_mut_ptr(),
                                ct as i64,
                                h as i32,
                                self.cfg.rms_norm_eps,
                                add_unit,
                                refs.stream.raw(),
                            )?;
                        }

                        // Official `dflash.py:150-153, 347`: `k_ctx = k_proj(target_hidden)` and
                        // `v_ctx = v_proj(target_hidden)` WITHOUT `lw.input_layernorm`!
                        for (layer_idx, lw) in self.layers.iter().enumerate() {
                            spec_dispatch_dense_linear(
                                refs.aot,
                                refs.cublas,
                                refs.stream,
                                refs.arena,
                                self.num_sms,
                                self.decode_w8a8,
                                locks,
                                ct,
                                kv_dim,
                                h,
                                d_ctx_h.as_ptr(),
                                &lw.k_proj,
                                d_k.as_mut_ptr(),
                            )?;
                            spec_dispatch_dense_linear(
                                refs.aot,
                                refs.cublas,
                                refs.stream,
                                refs.arena,
                                self.num_sms,
                                self.decode_w8a8,
                                locks,
                                ct,
                                kv_dim,
                                h,
                                d_ctx_h.as_ptr(),
                                &lw.v_proj,
                                d_v.as_mut_ptr(),
                            )?;
                            if let Some(ref kn) = lw.k_norm {
                                refs.aot.qk_rmsnorm_fp16(
                                    d_k.as_mut_ptr(),
                                    kn.as_ptr(),
                                    ct as i64,
                                    kv_h as i32,
                                    hd as i32,
                                    self.cfg.rms_norm_eps,
                                    add_unit,
                                    refs.stream.raw(),
                                )?;
                            }
                            if let Some((ref d_p3d, ref d_cs)) = yarn_bufs {
                                refs.aot.interleaved_mrope_3d_fp16(
                                    std::ptr::null_mut(),
                                    d_k.as_mut_ptr(),
                                    d_p3d.as_ptr() as *const i32,
                                    d_cs.as_ptr() as *const f32,
                                    ct as i64,
                                    0,
                                    kv_h as i32,
                                    hd as i32,
                                    hd as i32,
                                    (hd / 2) as i32,
                                    0,
                                    0,
                                    refs.stream.raw(),
                                )?;
                            } else {
                                refs.aot.qsa_neox_partial_rope_fp16(
                                    std::ptr::null_mut(),
                                    d_k.as_mut_ptr(),
                                    d_pos.as_ptr() as *const i32,
                                    ct as i64,
                                    0,
                                    kv_h as i32,
                                    hd as i32,
                                    hd as i32,
                                    self.cfg.rope_theta,
                                    refs.stream.raw(),
                                )?;
                            }
                            refs.aot.qsa_kv_quant_store(
                                d_k.as_ptr(),
                                d_v.as_ptr(),
                                d_slot_map.as_ptr() as *const i64,
                                self.k_caches[layer_idx].raw_mut_ptr(),
                                self.v_caches[layer_idx].raw_mut_ptr(),
                                ct as i32,
                                kv_h as i32,
                                hd as i32,
                                DSPARK_PAGE_SIZE as i32,
                                Sm75QsaKvFormat::Fp16 as i32,
                                1.0,
                                1.0,
                                refs.stream.raw(),
                            )?;
                        }
                    }
                    refs.stream.synchronize()?;
                    Ok(())
                })(refs);
                refs.arena.restore(mark);
                res?;
                chunk_off += ct;
            }
        }
        Ok(())
    }

    /// Run 5-layer Qwen3 semi-autoregressive 7-token probabilistic drafting and return
    /// `(draft_tokens, draft_probs)` per sequence (with optional `VanillaMarkov` head &
    /// confidence-gated early stop).
    #[allow(clippy::too_many_arguments)]
    pub fn propose_with_probs(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        anchor_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_aux_hidden: *const c_void,
    ) -> Result<Vec<(Vec<u32>, Vec<f32>)>> {
        let batch = seq_slots.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        // Official `dflash.py:434-455`: `block_size = 7`, input is `[anchor, MASK * 6]`,
        // and ALL 7 output rows `0..7` predict draft tokens `0..7`!
        let blk = self.cfg.block_size.max(1);
        let k_draft = self.cfg.num_spec_tokens.min(blk).max(1);
        if refs.runtime.backend() != CudaBackend::RealCuda {
            if !d_aux_hidden.is_null() {
                for i in 0..batch {
                    let cnt = committed_counts.get(i).copied().unwrap_or(0);
                    if cnt > 0 {
                        let s = (seq_slots[i] as usize) % self.max_seq_slots;
                        let (_, _, new_len) = compute_dspark_ring_ingest_slice(
                            self.seq_kv_lens[s],
                            cnt,
                            self.ctx_window_tokens,
                        );
                        self.seq_kv_lens[s] = new_len;
                    }
                }
            }
            return Ok(anchor_tokens
                .iter()
                .map(|&tok| (vec![tok; k_draft], vec![0.85f32; k_draft]))
                .collect());
        }

        // 1. Append newly committed target tokens into the 5-layer DSpark KV cache ONCE.
        if !d_aux_hidden.is_null() {
            let stride_bytes = self.fc_in_dim * 2;
            for i in 0..batch {
                let cnt = committed_counts.get(i).copied().unwrap_or(0);
                if cnt == 0 {
                    continue;
                }
                let r0 = row_offsets.get(i).copied().unwrap_or(0);
                let start_pos = next_positions[i].saturating_sub(cnt as u32);
                let sub_aux = unsafe {
                    (d_aux_hidden as *const u8).add(r0 * stride_bytes) as *const c_void
                };
                self.on_prefill_context(
                    refs,
                    &[seq_slots[i]],
                    &[start_pos],
                    &[cnt as u32],
                    sub_aux,
                )?;
            }
        }

        // 2. Build semi-AR draft blocks `[anchor_tok, MASK * (blk - 1)]` of exact length `blk = 7`.
        let total_toks = batch * blk;
        let h = self.cfg.hidden_size;
        let hd = self.cfg.head_dim;
        let q_h = self.q_heads_local;
        let kv_h = self.kv_heads_local;
        let q_dim = q_h * hd;
        let kv_dim = kv_h * hd;
        let inter = self.inter_local;
        let add_unit = i32::from(self.cfg.add_unit_offset);
        let locks = self.humming_locks.raw_mut_ptr() as *mut i32;
        let use_yarn = self.yarn_table.enabled;

        let mut h_tok_ids = Vec::with_capacity(total_toks);
        let mut h_pos_ids = Vec::with_capacity(total_toks);
        let mut h_kv_slots = Vec::with_capacity(total_toks);
        let mut h_cu_q = Vec::with_capacity(batch + 1);
        let mut h_seq_lens_kv = Vec::with_capacity(batch);
        let mut h_block_table = vec![-1i32; batch * self.pages_per_seq];
        h_cu_q.push(0i32);

        for i in 0..batch {
            let s = (seq_slots[i] as usize) % self.max_seq_slots;
            let base_page = s * self.pages_per_seq;
            for p in 0..self.pages_per_seq {
                h_block_table[i * self.pages_per_seq + p] = (base_page + p) as i32;
            }
            // Draft block writes into `[ctx_len .. ctx_len + blk)` (tail / dedicated last scratch
            // page), guaranteeing zero overlap with committed context KV `[0 .. ctx_window_tokens)`.
            let ctx_len = self.seq_kv_lens[s].min(self.ctx_window_tokens);
            let (blk_toks, blk_pos) = build_dspark_draft_block_inputs(
                anchor_tokens[i],
                self.cfg.mask_token_id,
                next_positions[i],
                blk,
            );
            for j in 0..blk {
                let kv_pos = ctx_len + j;
                let page_id = base_page + (kv_pos / DSPARK_PAGE_SIZE);
                let page_off = kv_pos % DSPARK_PAGE_SIZE;
                h_tok_ids.push(blk_toks[j]);
                h_pos_ids.push(blk_pos[j]);
                h_kv_slots.push((page_id * DSPARK_PAGE_SIZE + page_off) as i64);
            }
            h_cu_q.push(((i + 1) * blk) as i32);
            h_seq_lens_kv.push((ctx_len + blk) as i32);
        }

        let draft_rows = batch * k_draft;
        let vocab_local = (refs.vocab_end - refs.vocab_start) as usize;
        let mark = refs.arena.checkpoint();
        let res = (|refs: &mut SpecRuntimeRefs<'_>| -> Result<(Vec<u32>, Vec<f32>, Vec<f32>)> {
            let d_tok_ids = refs.arena.alloc_typed::<i32>(total_toks)?;
            let d_pos_ids = refs.arena.alloc_typed::<i32>(total_toks)?;
            let d_kv_slots = refs.arena.alloc_typed::<i64>(total_toks)?;
            let d_cu_q = refs.arena.alloc_typed::<i32>(batch + 1)?;
            let d_seq_lens_kv = refs.arena.alloc_typed::<i32>(batch)?;
            let d_block_table = refs.arena.alloc_typed::<i32>(batch * self.pages_per_seq)?;

            let yarn_bufs = if use_yarn {
                let h_cs = self.yarn_table.build_cos_sin_for_positions(&h_pos_ids);
                let mut h_p3d = Vec::with_capacity(3 * total_toks);
                for _ in 0..3 {
                    for t in 0..total_toks {
                        h_p3d.push(t as i32);
                    }
                }
                let d_p3d = refs.arena.alloc_typed::<i32>(3 * total_toks)?;
                let d_cs = refs.arena.alloc_typed::<f32>(h_cs.len())?;
                unsafe {
                    refs.runtime.memcpy_h2d_async(
                        d_p3d.as_mut_ptr(),
                        bytemuck::cast_slice(&h_p3d),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_cs.as_mut_ptr(),
                        bytemuck::cast_slice(&h_cs),
                        refs.stream,
                    )?;
                }
                Some((d_p3d, d_cs))
            } else {
                None
            };

            let d_hidden = refs.arena.alloc(total_toks * h * 2)?;
            let d_norm = refs.arena.alloc(total_toks * h * 2)?;
            let d_q = refs.arena.alloc(total_toks * q_dim * 2)?;
            let d_k = refs.arena.alloc(total_toks * kv_dim * 2)?;
            let d_v = refs.arena.alloc(total_toks * kv_dim * 2)?;
            let d_attn_out = refs.arena.alloc(total_toks * q_dim * 2)?;
            let d_local_out = refs.arena.alloc(total_toks * h * 2)?;
            let d_reduced = refs.arena.alloc(total_toks * h * 2)?;
            let d_gu = refs.arena.alloc(total_toks * (2 * inter) * 2)?;
            let d_act = refs.arena.alloc(total_toks * inter * 2)?;
            let d_fa_ws = refs.arena.alloc(64 * 1024)?;

            let d_draft_h_opt = if k_draft < blk {
                Some(refs.arena.alloc(draft_rows * h * 2)?)
            } else {
                None
            };
            let d_logits = refs.arena.alloc(draft_rows * vocab_local * 2)?;

            unsafe {
                refs.runtime.memcpy_h2d_async(
                    d_tok_ids.as_mut_ptr(),
                    bytemuck::cast_slice(&h_tok_ids),
                    refs.stream,
                )?;
                refs.runtime.memcpy_h2d_async(
                    d_pos_ids.as_mut_ptr(),
                    bytemuck::cast_slice(&h_pos_ids),
                    refs.stream,
                )?;
                refs.runtime.memcpy_h2d_async(
                    d_kv_slots.as_mut_ptr(),
                    bytemuck::cast_slice(&h_kv_slots),
                    refs.stream,
                )?;
                refs.runtime.memcpy_h2d_async(
                    d_cu_q.as_mut_ptr(),
                    bytemuck::cast_slice(&h_cu_q),
                    refs.stream,
                )?;
                refs.runtime.memcpy_h2d_async(
                    d_seq_lens_kv.as_mut_ptr(),
                    bytemuck::cast_slice(&h_seq_lens_kv),
                    refs.stream,
                )?;
                refs.runtime.memcpy_h2d_async(
                    d_block_table.as_mut_ptr(),
                    bytemuck::cast_slice(&h_block_table),
                    refs.stream,
                )?;

                tp_embed_tokens_fp16(
                    refs,
                    d_tok_ids.as_ptr() as *const i32,
                    d_hidden.as_mut_ptr(),
                    total_toks,
                    h,
                )?;

                // Execute all 5 Qwen3 Full-Attention layers over `[context | draft_block]`.
                for (layer_idx, lw) in self.layers.iter().enumerate() {
                    refs.aot.rmsnorm_fp16(
                        d_hidden.as_ptr(),
                        lw.input_layernorm.as_ptr(),
                        d_norm.as_mut_ptr(),
                        total_toks as i64,
                        h as i32,
                        self.cfg.rms_norm_eps,
                        add_unit,
                        refs.stream.raw(),
                    )?;
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        total_toks,
                        q_dim,
                        h,
                        d_norm.as_ptr(),
                        &lw.q_proj,
                        d_q.as_mut_ptr(),
                    )?;
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        total_toks,
                        kv_dim,
                        h,
                        d_norm.as_ptr(),
                        &lw.k_proj,
                        d_k.as_mut_ptr(),
                    )?;
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        total_toks,
                        kv_dim,
                        h,
                        d_norm.as_ptr(),
                        &lw.v_proj,
                        d_v.as_mut_ptr(),
                    )?;

                    if let Some(ref qn) = lw.q_norm {
                        refs.aot.qk_rmsnorm_fp16(
                            d_q.as_mut_ptr(),
                            qn.as_ptr(),
                            total_toks as i64,
                            q_h as i32,
                            hd as i32,
                            self.cfg.rms_norm_eps,
                            add_unit,
                            refs.stream.raw(),
                        )?;
                    }
                    if let Some(ref kn) = lw.k_norm {
                        refs.aot.qk_rmsnorm_fp16(
                            d_k.as_mut_ptr(),
                            kn.as_ptr(),
                            total_toks as i64,
                            kv_h as i32,
                            hd as i32,
                            self.cfg.rms_norm_eps,
                            add_unit,
                            refs.stream.raw(),
                        )?;
                    }
                    if let Some((ref d_p3d, ref d_cs)) = yarn_bufs {
                        refs.aot.interleaved_mrope_3d_fp16(
                            d_q.as_mut_ptr(),
                            d_k.as_mut_ptr(),
                            d_p3d.as_ptr() as *const i32,
                            d_cs.as_ptr() as *const f32,
                            total_toks as i64,
                            q_h as i32,
                            kv_h as i32,
                            hd as i32,
                            hd as i32,
                            (hd / 2) as i32,
                            0,
                            0,
                            refs.stream.raw(),
                        )?;
                    } else {
                        refs.aot.qsa_neox_partial_rope_fp16(
                            d_q.as_mut_ptr(),
                            d_k.as_mut_ptr(),
                            d_pos_ids.as_ptr() as *const i32,
                            total_toks as i64,
                            q_h as i32,
                            kv_h as i32,
                            hd as i32,
                            hd as i32,
                            self.cfg.rope_theta,
                            refs.stream.raw(),
                        )?;
                    }
                    // Stage draft block K/V into the transient tail `[ctx_len..ctx_len+blk)` of the KV pool.
                    refs.aot.qsa_kv_quant_store(
                        d_k.as_ptr(),
                        d_v.as_ptr(),
                        d_kv_slots.as_ptr() as *const i64,
                        self.k_caches[layer_idx].raw_mut_ptr(),
                        self.v_caches[layer_idx].raw_mut_ptr(),
                        total_toks as i32,
                        kv_h as i32,
                        hd as i32,
                        DSPARK_PAGE_SIZE as i32,
                        Sm75QsaKvFormat::Fp16 as i32,
                        1.0,
                        1.0,
                        refs.stream.raw(),
                    )?;

                    let fa_args = Sm75FlashAttnArgs {
                        q: d_q.as_ptr(),
                        k: self.k_caches[layer_idx].as_ptr(),
                        v: self.v_caches[layer_idx].as_ptr(),
                        cu_seqlens_q: d_cu_q.as_ptr() as *const i32,
                        cu_seqlens_kv: std::ptr::null(),
                        block_table: d_block_table.as_ptr() as *const i32,
                        seq_lens_kv: d_seq_lens_kv.as_ptr() as *const i32,
                        kv_lut: std::ptr::null(),
                        output: d_attn_out.as_mut_ptr(),
                        lse: std::ptr::null_mut(),
                        workspace: d_fa_ws.as_mut_ptr(),
                        workspace_bytes: d_fa_ws.len(),
                        batch_size: batch as i32,
                        num_qo_tokens: total_toks as i32,
                        num_kv_tokens: total_toks as i32,
                        num_qo_heads: q_h as i32,
                        num_kv_heads: kv_h as i32,
                        head_dim: hd as i32,
                        page_size: DSPARK_PAGE_SIZE as i32,
                        max_blocks_per_seq: self.pages_per_seq as i32,
                        window_left: blk as i32,
                        kv_dtype: Sm75QsaKvFormat::Fp16 as i32,
                        mode: Sm75FlashAttnMode::Dflash2Block as i32,
                        softmax_scale: 1.0f32 / (hd as f32).sqrt(),
                    };
                    refs.aot.flash_attn_forward(&fa_args, refs.stream.raw())?;

                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        total_toks,
                        h,
                        q_dim,
                        d_attn_out.as_ptr(),
                        &lw.o_proj,
                        d_local_out.as_mut_ptr(),
                    )?;
                    p2p_allreduce_fp16(
                        refs,
                        d_local_out.as_ptr(),
                        d_reduced.as_mut_ptr(),
                        total_toks,
                        h,
                    )?;

                    // `d_hidden += d_reduced; d_reduced = rmsnorm(d_hidden) * post_attention_layernorm`
                    refs.aot.fused_add_rmsnorm_fp16(
                        d_reduced.as_mut_ptr(),
                        d_hidden.as_mut_ptr(),
                        lw.post_attention_layernorm.as_ptr(),
                        total_toks as i64,
                        h as i32,
                        self.cfg.rms_norm_eps,
                        add_unit,
                        refs.stream.raw(),
                    )?;

                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        total_toks,
                        2 * inter,
                        h,
                        d_reduced.as_ptr(),
                        &lw.gate_up_proj,
                        d_gu.as_mut_ptr(),
                    )?;
                    refs.aot.silu_and_mul_fp16(
                        d_gu.as_ptr(),
                        d_act.as_mut_ptr(),
                        total_toks as i64,
                        inter as i32,
                        refs.stream.raw(),
                    )?;
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        total_toks,
                        h,
                        inter,
                        d_act.as_ptr(),
                        &lw.down_proj,
                        d_local_out.as_mut_ptr(),
                    )?;
                    p2p_allreduce_fp16(
                        refs,
                        d_local_out.as_ptr(),
                        d_reduced.as_mut_ptr(),
                        total_toks,
                        h,
                    )?;

                    // Residual add (`d_hidden += d_reduced`) fused with next norm (or `final_norm`).
                    let next_norm_w = if layer_idx + 1 < self.layers.len() {
                        self.layers[layer_idx + 1].input_layernorm.as_ptr()
                    } else {
                        self.final_norm.as_ptr()
                    };
                    refs.aot.fused_add_rmsnorm_fp16(
                        d_reduced.as_mut_ptr(),
                        d_hidden.as_mut_ptr(),
                        next_norm_w,
                        total_toks as i64,
                        h as i32,
                        self.cfg.rms_norm_eps,
                        add_unit,
                        refs.stream.raw(),
                    )?;
                }

                // `d_reduced` holds post-`final_norm` hidden states for `[batch, blk, H]`.
                // Official `dflash.py:434-455`: use ALL `k_draft` rows `0..k_draft` per sequence
                // (`row j` predicts draft token `j` at `start + j + 1`, zero +1 shift!).
                let lm_in_ptr = if let Some(ref d_draft_h) = d_draft_h_opt {
                    let row_bytes = h * 2;
                    for i in 0..batch {
                        let src = (d_reduced.as_ptr() as *const u8)
                            .add((i * blk) * row_bytes)
                            as *const c_void;
                        let dst = (d_draft_h.as_mut_ptr() as *mut u8)
                            .add(i * k_draft * row_bytes)
                            as *mut c_void;
                        refs.runtime
                            .memcpy_d2d_async(dst, src, k_draft * row_bytes, refs.stream)?;
                    }
                    d_draft_h.as_ptr()
                } else {
                    d_reduced.as_ptr()
                };

                // Share target model's vocab-sharded `lm_head` to compute `base_logits [batch * k_draft, vocab_local]`.
                let shared_lm = self.shared_lm_head.clone();
                project_shared_lm_head(
                    refs,
                    &shared_lm,
                    self.num_sms,
                    locks,
                    lm_in_ptr,
                    draft_rows,
                    h,
                    d_logits.as_mut_ptr(),
                )?;
            }

            // 3. Apply optional `VanillaMarkov` sequential transition head (`dspark.py:182-217`),
            //    or extract batched argmax + global LSE directly when no Markov head is present.
            if let Some(mk) = self
                .markov_head
                .as_ref()
                .filter(|mk| mk.vocab_local == vocab_local && mk.rank_dim > 0)
            {
                let d_mk_emb = refs.arena.alloc(batch * mk.rank_dim * 2)?;
                let d_step_logits = if batch > 1 {
                    Some(refs.arena.alloc(batch * vocab_local * 2)?)
                } else {
                    None
                };
                let d_step_ids = refs.arena.alloc_typed::<i32>(batch)?;
                let d_step_vals = refs.arena.alloc_typed::<f32>(batch)?;
                let d_step_lse_max = refs.arena.alloc_typed::<f32>(batch)?;
                let d_step_lse_sum = refs.arena.alloc_typed::<f32>(batch)?;

                let mut prev_tokens: Vec<u32> = anchor_tokens.to_vec();
                let mut h_mk_emb = vec![0u16; batch * mk.rank_dim];
                let mut h_step_ids = vec![0i32; batch];
                let mut h_step_vals = vec![0.0f32; batch];
                let mut h_step_lse_max = vec![0.0f32; batch];
                let mut h_step_lse_sum = vec![0.0f32; batch];
                let mut merged_ids = vec![0u32; draft_rows];
                let mut merged_vals = vec![0.0f32; draft_rows];
                let mut global_log_z = vec![0.0f32; draft_rows];

                for j in 0..k_draft {
                    for i in 0..batch {
                        let pt = prev_tokens[i] as usize;
                        let dst = &mut h_mk_emb[i * mk.rank_dim..(i + 1) * mk.rank_dim];
                        if pt < mk.vocab_size {
                            let src = &mk.w1_host[pt * mk.rank_dim..(pt + 1) * mk.rank_dim];
                            dst.copy_from_slice(src);
                        } else {
                            dst.fill(0);
                        }
                    }

                    unsafe {
                        refs.runtime.memcpy_h2d_async(
                            d_mk_emb.as_mut_ptr(),
                            bytemuck::cast_slice(&h_mk_emb),
                            refs.stream,
                        )?;
                        let step_logits_ptr: *mut c_void = if batch == 1 {
                            (d_logits.as_mut_ptr() as *mut u8).add(j * vocab_local * 2)
                                as *mut c_void
                        } else {
                            let buf = d_step_logits.as_ref().unwrap();
                            let row_b = vocab_local * 2;
                            for i in 0..batch {
                                let src = (d_logits.as_ptr() as *const u8)
                                    .add((i * k_draft + j) * row_b)
                                    as *const c_void;
                                let dst = (buf.as_mut_ptr() as *mut u8).add(i * row_b)
                                    as *mut c_void;
                                refs.runtime
                                    .memcpy_d2d_async(dst, src, row_b, refs.stream)?;
                            }
                            buf.as_mut_ptr()
                        };

                        // `logits[j] += markov_w1[prev_tok] @ markov_w2_shard^T` (`beta = 1.0`).
                        refs.cublas.gemm_f16_row_major_nt(
                            batch as i32,
                            vocab_local as i32,
                            mk.rank_dim as i32,
                            1.0,
                            d_mk_emb.as_ptr(),
                            mk.w2_gpu.as_ptr(),
                            1.0,
                            step_logits_ptr,
                        )?;
                        refs.aot.argmax_with_val_fp16(
                            step_logits_ptr as *const c_void,
                            d_step_ids.as_mut_ptr() as *mut i32,
                            d_step_vals.as_mut_ptr() as *mut f32,
                            batch as i32,
                            vocab_local as i32,
                            refs.vocab_start as i32,
                            refs.stream.raw(),
                        )?;
                        refs.aot.vocab_row_lse_fp16(
                            step_logits_ptr as *const c_void,
                            d_step_lse_max.as_mut_ptr() as *mut f32,
                            d_step_lse_sum.as_mut_ptr() as *mut f32,
                            batch as i32,
                            vocab_local as i32,
                            refs.stream.raw(),
                        )?;
                        refs.runtime.memcpy_d2h_async(
                            bytemuck::cast_slice_mut(&mut h_step_ids),
                            d_step_ids.as_ptr(),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_d2h_async(
                            bytemuck::cast_slice_mut(&mut h_step_vals),
                            d_step_vals.as_ptr(),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_d2h_async(
                            bytemuck::cast_slice_mut(&mut h_step_lse_max),
                            d_step_lse_max.as_ptr(),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_d2h_async(
                            bytemuck::cast_slice_mut(&mut h_step_lse_sum),
                            d_step_lse_sum.as_ptr(),
                            refs.stream,
                        )?;
                    }
                    refs.stream.synchronize()?;

                    let step_local_u32: Vec<u32> =
                        h_step_ids.iter().map(|&id| id.max(0) as u32).collect();
                    let (step_ids, step_vals) = refs.tp_sync.merge_vocab_topk_batch(
                        refs.rank,
                        &step_local_u32,
                        &h_step_vals,
                        batch,
                        1,
                    );
                    let step_lz = refs.tp_sync.reduce_vocab_lse_batch(
                        refs.rank,
                        &h_step_lse_max,
                        &h_step_lse_sum,
                    );
                    for i in 0..batch {
                        let row = i * k_draft + j;
                        merged_ids[row] = step_ids[i];
                        merged_vals[row] = step_vals[i];
                        global_log_z[row] = step_lz[i];
                        prev_tokens[i] = step_ids[i];
                    }
                }
                Ok((merged_ids, merged_vals, global_log_z))
            } else {
                let d_out_ids = refs.arena.alloc_typed::<i32>(draft_rows)?;
                let d_out_vals = refs.arena.alloc_typed::<f32>(draft_rows)?;
                let d_lse_max = refs.arena.alloc_typed::<f32>(draft_rows)?;
                let d_lse_sum = refs.arena.alloc_typed::<f32>(draft_rows)?;

                let mut h_ids = vec![0i32; draft_rows];
                let mut h_vals = vec![0.0f32; draft_rows];
                let mut h_lse_max = vec![0.0f32; draft_rows];
                let mut h_lse_sum = vec![0.0f32; draft_rows];

                unsafe {
                    refs.aot.argmax_with_val_fp16(
                        d_logits.as_ptr(),
                        d_out_ids.as_mut_ptr() as *mut i32,
                        d_out_vals.as_mut_ptr() as *mut f32,
                        draft_rows as i32,
                        vocab_local as i32,
                        refs.vocab_start as i32,
                        refs.stream.raw(),
                    )?;
                    refs.aot.vocab_row_lse_fp16(
                        d_logits.as_ptr(),
                        d_lse_max.as_mut_ptr() as *mut f32,
                        d_lse_sum.as_mut_ptr() as *mut f32,
                        draft_rows as i32,
                        vocab_local as i32,
                        refs.stream.raw(),
                    )?;
                    refs.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut h_ids),
                        d_out_ids.as_ptr(),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut h_vals),
                        d_out_vals.as_ptr(),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut h_lse_max),
                        d_lse_max.as_ptr(),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut h_lse_sum),
                        d_lse_sum.as_ptr(),
                        refs.stream,
                    )?;
                }
                refs.stream.synchronize()?;

                let local_u32: Vec<u32> = h_ids.iter().map(|&id| id.max(0) as u32).collect();
                let (merged_ids, merged_vals) = refs.tp_sync.merge_vocab_topk_batch(
                    refs.rank,
                    &local_u32,
                    &h_vals,
                    draft_rows,
                    1,
                );
                let global_log_z = refs
                    .tp_sync
                    .reduce_vocab_lse_batch(refs.rank, &h_lse_max, &h_lse_sum);
                Ok((merged_ids, merged_vals, global_log_z))
            }
        })(refs);
        refs.arena.restore(mark);
        let (merged_ids, merged_vals, global_log_z) = res?;

        let mut out = Vec::with_capacity(batch);
        for i in 0..batch {
            let mut toks = Vec::with_capacity(k_draft);
            let mut probs = Vec::with_capacity(k_draft);
            for j in 0..k_draft {
                let row = i * k_draft + j;
                let tok = merged_ids[row];
                let logit = merged_vals[row];
                let lz = global_log_z[row];
                let p = if logit.is_finite() && lz.is_finite() {
                    (logit - lz).exp().clamp(1e-4, 1.0)
                } else {
                    0.5
                };
                let conf = self.calibrated_confidence(p, j);
                if j > 0
                    && self.cfg.confidence_threshold > 0.0
                    && conf < self.cfg.confidence_threshold
                {
                    break;
                }
                toks.push(tok);
                probs.push(p);
            }
            out.push((toks, probs));
        }
        Ok(out)
    }

    /// Convenience wrapper returning only drafted token sequences for `Qwen38SpecDrafterGpu`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        anchor_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_aux_hidden: *const c_void,
    ) -> Result<Vec<Vec<u32>>> {
        let with_probs = self.propose_with_probs(
            refs,
            seq_slots,
            anchor_tokens,
            next_positions,
            row_offsets,
            committed_counts,
            d_aux_hidden,
        )?;
        Ok(with_probs.into_iter().map(|(t, _)| t).collect())
    }
}

/* ========================================================================= */
/* Qwen38MtpGpuDrafter & Unified MtpGpuDrafter (`mtp.layers.0.*`, MTP3/MTP4) */
/* ========================================================================= */

const Q38_MTP_PAGE_SIZE: usize = 16;
const Q38_MTP_DEFAULT_PAGES_PER_SEQ: usize = 128; // 2048 tokens/seq
const Q38_MTP_MAX_KV_BYTES_PER_RANK: usize = 64 * 1024 * 1024;

enum Q38MtpFcWeights {
    /// Single fused `mtp.fc.weight [H, 2*H]` applied to `[norm(emb), norm(hidden)]`.
    Concat { fc: DenseLinearWeight },
    /// Split `mtp.fc_embedding [H, H]` + `mtp.fc_hidden [H, H]`.
    Split {
        fc_embedding: DenseLinearWeight,
        fc_hidden: DenseLinearWeight,
    },
}

impl Q38MtpFcWeights {
    fn vram_bytes(&self) -> u64 {
        match self {
            Self::Concat { fc } => fc.vram_bytes() as u64,
            Self::Split {
                fc_embedding,
                fc_hidden,
            } => (fc_embedding.vram_bytes() + fc_hidden.vram_bytes()) as u64,
        }
    }
}

const Q38_MTP_PREFILL_CHUNK: usize = 512;
const Q38_MTP_SUPERGRAPH_MAX_BATCH: usize = 8;

#[inline]
fn env_q38_mtp_graph_disabled() -> bool {
    std::env::var("SM75_MTP_DISABLE_GRAPH")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

/// Pure `#1994` offset-successor prefill KV ring advancement helper:
/// given `(cur_len, cur_ring, count, seam_active, window_tokens)`, returns
/// `(skip_pairs, ingested_pairs, new_len, new_ring)` where row `t` consumes token `t + 1`.
#[inline]
pub(crate) fn compute_mtp_prefill_ring_advance(
    cur_len: usize,
    cur_ring: usize,
    count: usize,
    seam_active: bool,
    window_tokens: usize,
) -> (usize, usize, usize, usize) {
    if count == 0 || window_tokens == 0 {
        return (0, 0, cur_len, cur_ring);
    }
    let total_pairs = count.saturating_sub(1) + usize::from(seam_active);
    let skip_pairs = total_pairs.saturating_sub(window_tokens);
    let ingested_pairs = total_pairs - skip_pairs;
    let new_len = (cur_len + total_pairs).min(window_tokens);
    let new_ring = (cur_ring + total_pairs) % window_tokens;
    (skip_pairs, ingested_pairs, new_len, new_ring)
}

/// Persistent fixed-address GPU/pinned state for the 2-Graph Zero-Sync Qwen3.8 MTP4 Super-Graph
/// (`SyncCompact` + `MTP_DRAFT_GRAPH`).
///
/// W3-A owns all fixed-address device buffers, pinned draft readout buffer, and the thread-local
/// CUDA graph cache; W3-B (`sm75_aot.h §11s`) binds `mtp_sync_compact`, `mtp_advance_draft_step`,
/// and `lm_head_hot_vocab_nvfp4` into `draft_graph`.
#[allow(dead_code)]
struct Q38MtpSuperGraphState {
    // Declared BEFORE device buffers so CUDA Graph handles destroy first.
    draft_graph: Mutex<ThreadLocalCudaGraph>,
    shared_records: BTreeMap<(usize, usize), TargetWorkspaceGraphRecord>,
    enabled: bool,
    max_batch: usize,
    num_spec_tokens: usize,
    d_slot_kv_lens: DeviceBuffer,
    d_slot_ring_pos: DeviceBuffer,
    d_cur_toks: DeviceBuffer,
    d_cur_pos: DeviceBuffer,
    d_cur_kv_lens: DeviceBuffer,
    d_cur_ring_pos: DeviceBuffer,
    d_cur_kv_slots: DeviceBuffer,
    d_seq_slots: DeviceBuffer,
    d_global_ids: DeviceBuffer,
    d_draft_tokens_out: DeviceBuffer,
    d_cur_hidden: DeviceBuffer,
    d_next_hidden: DeviceBuffer,
    d_peer_gather: DeviceBuffer,
    peer_gather_cap_elems: usize,
    h_draft_tokens_pin: PinnedBuffer,
    device_chain: DeviceChainVerifyState,
}

impl Q38MtpSuperGraphState {
    fn new(
        runtime: &Arc<CudaRuntime>,
        max_seq_slots: usize,
        num_spec_tokens: usize,
        hidden_size: usize,
        world_size: usize,
    ) -> Result<Self> {
        let max_batch = max_seq_slots.clamp(1, Q38_MTP_SUPERGRAPH_MAX_BATCH);
        let k_steps = num_spec_tokens.max(1);
        let ws = world_size.max(1);
        let d_slot_kv_lens = runtime.alloc_device(max_seq_slots.max(1) * 4)?;
        let d_slot_ring_pos = runtime.alloc_device(max_seq_slots.max(1) * 4)?;
        let d_cur_toks = runtime.alloc_device(max_batch * 4)?;
        let d_cur_pos = runtime.alloc_device(max_batch * 4)?;
        let d_cur_kv_lens = runtime.alloc_device(max_batch * 4)?;
        let d_cur_ring_pos = runtime.alloc_device(max_batch * 4)?;
        let d_cur_kv_slots = runtime.alloc_device(max_batch * 8)?;
        let d_seq_slots = runtime.alloc_device(max_batch * 4)?;
        let d_global_ids = runtime.alloc_device(max_batch * 4)?;
        let d_draft_tokens_out = runtime.alloc_device(max_batch * k_steps * 4)?;
        let d_cur_hidden = runtime.alloc_device(max_batch * hidden_size * 2)?;
        let d_next_hidden = runtime.alloc_device(max_batch * hidden_size * 2)?;
        let desired_peer_elems = if ws > 1 && ws <= 8 {
            ws.saturating_mul(max_batch).saturating_mul(hidden_size)
        } else {
            0
        };
        let (d_peer_gather, peer_gather_cap_elems) =
            if desired_peer_elems > 0 && desired_peer_elems.saturating_mul(2) <= (8 << 20) {
                (
                    runtime.alloc_device(desired_peer_elems * 2)?,
                    desired_peer_elems,
                )
            } else {
                (runtime.alloc_device(16)?, 0)
            };
        let h_draft_tokens_pin = PinnedBuffer::new(Arc::clone(runtime), max_batch * k_steps * 4)?;
        let draft_graph =
            Mutex::new(ThreadLocalCudaGraph::new(Arc::clone(runtime), vec![1, 2, 3, 4, 8]));
        Ok(Self {
            draft_graph,
            shared_records: BTreeMap::new(),
            enabled: !env_q38_mtp_graph_disabled(),
            max_batch,
            num_spec_tokens: k_steps,
            d_slot_kv_lens,
            d_slot_ring_pos,
            d_cur_toks,
            d_cur_pos,
            d_cur_kv_lens,
            d_cur_ring_pos,
            d_cur_kv_slots,
            d_seq_slots,
            d_global_ids,
            d_draft_tokens_out,
            d_cur_hidden,
            d_next_hidden,
            d_peer_gather,
            peer_gather_cap_elems,
            h_draft_tokens_pin,
            device_chain: DeviceChainVerifyState::new(max_batch.min(SPEC_DEVICE_CHAIN_MAX_BATCH)),
        })
    }

    #[inline]
    fn record_shared_width(&mut self, batch_size: usize, verify_width: usize, hidden_size: usize) {
        let span = batch_size
            .saturating_mul(verify_width)
            .saturating_mul(hidden_size)
            .saturating_mul(2);
        let rec = self
            .shared_records
            .entry((batch_size, verify_width))
            .or_insert_with(|| TargetWorkspaceGraphRecord::new(batch_size, verify_width, 1, span));
        rec.replay_count = rec.replay_count.saturating_add(1);
    }

    #[inline]
    fn vram_bytes(&self) -> u64 {
        (self.d_slot_kv_lens.len()
            + self.d_slot_ring_pos.len()
            + self.d_cur_toks.len()
            + self.d_cur_pos.len()
            + self.d_cur_kv_lens.len()
            + self.d_cur_ring_pos.len()
            + self.d_cur_kv_slots.len()
            + self.d_seq_slots.len()
            + self.d_global_ids.len()
            + self.d_draft_tokens_out.len()
            + self.d_cur_hidden.len()
            + self.d_next_hidden.len()
            + self.d_peer_gather.len()) as u64
    }
}

/// Real GPU single-layer dense MTP3/MTP4 drafter for `Qwen3.8-27B-FP8` & `Qwen3.8-27B-NVFP4`
/// loading native `mtp.layers.0.*` weights directly from the target checkpoint.
pub struct Qwen38MtpGpuDrafter {
    num_spec_tokens: usize,
    hidden_size: usize,
    q_heads_local: usize,
    kv_heads_local: usize,
    head_dim: usize,
    rotary_dim: i32,
    rope_theta: f32,
    rms_norm_eps: f32,
    is_gated_q: bool,
    inter_local: usize,
    max_seq_slots: usize,
    pages_per_seq: usize,
    window_tokens: usize,
    num_sms: u32,
    decode_w8a8: bool,
    // GPU weights (`mtp.*` + `mtp.layers.0.*`)
    pre_fc_norm_embedding: DeviceBuffer,
    pre_fc_norm_hidden: DeviceBuffer,
    fc: Q38MtpFcWeights,
    input_layernorm: DeviceBuffer,
    q_proj: DenseLinearWeight,
    k_proj: DenseLinearWeight,
    v_proj: DenseLinearWeight,
    q_norm: Option<DeviceBuffer>,
    k_norm: Option<DeviceBuffer>,
    o_proj: DenseLinearWeight,
    post_attention_layernorm: DeviceBuffer,
    gate_up_proj: DenseLinearWeight,
    down_proj: DenseLinearWeight,
    final_norm: DeviceBuffer,
    humming_locks: DeviceBuffer,
    zero_hidden_row: DeviceBuffer,
    // Compact 1-layer paged FP16 KV pool
    k_cache: DeviceBuffer,
    v_cache: DeviceBuffer,
    // Per-slot KV ring & `#1994` offset-successor prefill seam state
    seq_kv_lens: Vec<usize>,
    seq_ring_pos: Vec<usize>,
    seq_last_base_len: Vec<usize>,
    seq_last_base_ring: Vec<usize>,
    seq_has_pending_drafts: Vec<bool>,
    seq_last_pos: Vec<u32>,
    seq_prefilled_up_to_pos: Vec<u32>,
    pending_seam_hidden: DeviceBuffer, // FP16 [max_seq_slots, H]
    seq_has_pending_seam: Vec<bool>,
    seq_pending_seam_pos: Vec<u32>,
    supergraph: Q38MtpSuperGraphState,
    hot_vocab_head: Option<HotVocabNvfp4Head>,
    shared_lm_head: SharedTargetLmHead,
    quant_summary: Int8QuantSummary,
    weights_vram_bytes: u64,
}

impl std::fmt::Debug for Qwen38MtpGpuDrafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen38MtpGpuDrafter")
            .field("num_spec_tokens", &self.num_spec_tokens)
            .field("hidden_size", &self.hidden_size)
            .field("q_heads_local", &self.q_heads_local)
            .field("kv_heads_local", &self.kv_heads_local)
            .field("head_dim", &self.head_dim)
            .field("is_gated_q", &self.is_gated_q)
            .field("inter_local", &self.inter_local)
            .field("weights_vram_mib", &(self.weights_vram_bytes / (1024 * 1024)))
            .finish()
    }
}

impl Qwen38MtpGpuDrafter {
    /// Load native `mtp.layers.0.*` from a `Qwen3.8-27B` checkpoint for real `MTP3`/`MTP4` drafting.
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
        runtime.set_device(device_id)?;
        let inspector = RealCheckpointInspector::open(&config.model_path)?;
        let tp = (world_size as usize).max(1);
        let r = rank as usize;
        if r >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "Qwen38MtpGpuDrafter rank={r} >= tp={tp}"
            )));
        }

        let mp = if inspector.has_tensor("mtp.layers.0.input_layernorm.weight") {
            "mtp."
        } else if inspector.has_tensor("model.mtp.layers.0.input_layernorm.weight") {
            "model.mtp."
        } else if inspector.has_tensor("model.language_model.mtp.layers.0.input_layernorm.weight") {
            "model.language_model.mtp."
        } else {
            "mtp."
        };

        let in_ln_name = format!("{mp}layers.0.input_layernorm.weight");
        let in_ln_meta = inspector.tensor_meta(&in_ln_name).ok_or_else(|| {
            Sm75Error::Loader(format!(
                "missing Qwen3.8 MTP weight '{in_ln_name}' in {}",
                config.model_path
            ))
        })?;
        let h = in_ln_meta.shape[0];

        let q_name = format!("{mp}layers.0.self_attn.q_proj.weight");
        let k_name = format!("{mp}layers.0.self_attn.k_proj.weight");
        let v_name = format!("{mp}layers.0.self_attn.v_proj.weight");
        let o_name = format!("{mp}layers.0.self_attn.o_proj.weight");
        let g_name = format!("{mp}layers.0.mlp.gate_proj.weight");
        let u_name = format!("{mp}layers.0.mlp.up_proj.weight");
        let d_name = format!("{mp}layers.0.mlp.down_proj.weight");

        let q_meta = inspector
            .tensor_meta(&q_name)
            .ok_or_else(|| Sm75Error::Loader(format!("missing '{q_name}'")))?;
        let k_meta = inspector
            .tensor_meta(&k_name)
            .ok_or_else(|| Sm75Error::Loader(format!("missing '{k_name}'")))?;
        let o_meta = inspector
            .tensor_meta(&o_name)
            .ok_or_else(|| Sm75Error::Loader(format!("missing '{o_name}'")))?;
        let g_meta = inspector
            .tensor_meta(&g_name)
            .ok_or_else(|| Sm75Error::Loader(format!("missing '{g_name}'")))?;

        let q_out_total = q_meta.shape[0];
        let o_in_total = if o_meta.dtype == SafeDType::U8 {
            o_meta.shape[1] * 2
        } else {
            o_meta.shape[1]
        };
        let is_gated_q = q_out_total == o_in_total * 2;
        let k_out_total = k_meta.shape[0];

        let q_norm_name = format!("{mp}layers.0.self_attn.q_norm.weight");
        let hd = inspector
            .tensor_meta(&q_norm_name)
            .and_then(|m| m.shape.first().copied())
            .unwrap_or(256);
        let total_q_heads = (o_in_total / hd).max(1);
        let total_kv_heads = (k_out_total / hd).max(1);
        let inter_total = g_meta.shape[0];

        if total_q_heads % tp != 0 || inter_total % tp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "Qwen38MtpGpuDrafter Q={total_q_heads} / inter={inter_total} not divisible by tp={tp}"
            )));
        }

        let q_heads_local = total_q_heads / tp;
        let kv_heads_local = (total_kv_heads / tp).max(1);
        let kv_rank = if tp > total_kv_heads {
            (r * total_kv_heads) / tp
        } else {
            r
        };
        let inter_local = inter_total / tp;

        let mut quant_summary = Int8QuantSummary::default();
        let (pre_fc_norm_embedding, _) = load_full_f16(
            &inspector,
            runtime,
            &format!("{mp}pre_fc_norm_embedding.weight"),
        )?;
        let (pre_fc_norm_hidden, _) = load_full_f16(
            &inspector,
            runtime,
            &format!("{mp}pre_fc_norm_hidden.weight"),
        )?;

        let fc = if inspector.has_tensor(&format!("{mp}fc.weight")) {
            let fc_name = format!("{mp}fc.weight");
            let (host, n, k) = decode_rows_host(&inspector, &fc_name, &[(0, h)])?;
            let w = quantize_and_upload_dense_weight(
                runtime,
                &fc_name,
                host,
                n,
                k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;
            Q38MtpFcWeights::Concat { fc: w }
        } else {
            let fe_name = format!("{mp}fc_embedding.weight");
            let fh_name = format!("{mp}fc_hidden.weight");
            let (fe_host, fe_n, fe_k) = decode_rows_host(&inspector, &fe_name, &[(0, h)])?;
            let (fh_host, fh_n, fh_k) = decode_rows_host(&inspector, &fh_name, &[(0, h)])?;
            Q38MtpFcWeights::Split {
                fc_embedding: quantize_and_upload_dense_weight(
                    runtime,
                    &fe_name,
                    fe_host,
                    fe_n,
                    fe_k,
                    dense_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    rank,
                    &mut quant_summary,
                )?,
                fc_hidden: quantize_and_upload_dense_weight(
                    runtime,
                    &fh_name,
                    fh_host,
                    fh_n,
                    fh_k,
                    dense_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    rank,
                    &mut quant_summary,
                )?,
            }
        };

        let (input_layernorm, _) = load_full_f16(&inspector, runtime, &in_ln_name)?;
        let (post_attention_layernorm, _) = load_full_f16(
            &inspector,
            runtime,
            &format!("{mp}layers.0.post_attention_layernorm.weight"),
        )?;
        let final_norm_name = resolve_required(
            &inspector,
            &[
                format!("{mp}norm.weight"),
                format!("{mp}final_norm.weight"),
                "model.norm.weight".to_string(),
            ],
            "Qwen3.8 MTP final norm",
        )?;
        let (final_norm, _) = load_full_f16(&inspector, runtime, &final_norm_name)?;

        let q_local_rows = q_heads_local * hd * if is_gated_q { 2 } else { 1 };
        let kv_local_rows = kv_heads_local * hd;
        let o_local_cols = q_heads_local * hd;

        let (q_host, q_n, q_k) = decode_rows_host(
            &inspector,
            &q_name,
            &[(r * q_local_rows, (r + 1) * q_local_rows)],
        )?;
        let (k_host, k_n, k_k) = decode_rows_host(
            &inspector,
            &k_name,
            &[(kv_rank * kv_local_rows, (kv_rank + 1) * kv_local_rows)],
        )?;
        let (v_host, v_n, v_k) = decode_rows_host(
            &inspector,
            &v_name,
            &[(kv_rank * kv_local_rows, (kv_rank + 1) * kv_local_rows)],
        )?;
        let (o_host, o_n, o_k) =
            decode_cols_host(&inspector, &o_name, r * o_local_cols, (r + 1) * o_local_cols)?;

        let q_proj = quantize_and_upload_dense_weight(
            runtime,
            &q_name,
            q_host,
            q_n,
            q_k,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            &mut quant_summary,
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
            rank,
            &mut quant_summary,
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
            rank,
            &mut quant_summary,
        )?;
        let o_proj = quantize_and_upload_dense_weight(
            runtime,
            &o_name,
            o_host,
            o_n,
            o_k,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            &mut quant_summary,
        )?;

        let q_norm = inspector
            .resolve_first_present(&[&q_norm_name])
            .map(|n| load_full_f16(&inspector, runtime, &n).map(|(b, _)| b))
            .transpose()?;
        let k_norm = inspector
            .resolve_first_present(&[&format!("{mp}layers.0.self_attn.k_norm.weight")])
            .map(|n| load_full_f16(&inspector, runtime, &n).map(|(b, _)| b))
            .transpose()?;

        let (g_host, _, g_k) = decode_rows_host(
            &inspector,
            &g_name,
            &[(r * inter_local, (r + 1) * inter_local)],
        )?;
        let (u_host, _, _) = decode_rows_host(
            &inspector,
            &u_name,
            &[(r * inter_local, (r + 1) * inter_local)],
        )?;
        let gu_host = SlicedWeightHost::concat(g_host, u_host);
        let gate_up_proj = quantize_and_upload_dense_weight(
            runtime,
            &format!("{mp}layers.0.mlp.gate_up_proj.weight"),
            gu_host,
            2 * inter_local,
            g_k,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            &mut quant_summary,
        )?;
        let (d_host, d_n, d_k) =
            decode_cols_host(&inspector, &d_name, r * inter_local, (r + 1) * inter_local)?;
        let down_proj = quantize_and_upload_dense_weight(
            runtime,
            &d_name,
            d_host,
            d_n,
            d_k,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            &mut quant_summary,
        )?;

        let max_seq_slots = max_num_seqs.clamp(1, 64);
        let bytes_per_page = 2 * Q38_MTP_PAGE_SIZE * kv_heads_local * hd * 2;
        let max_pages_total =
            (Q38_MTP_MAX_KV_BYTES_PER_RANK / bytes_per_page.max(1)).max(max_seq_slots * 4);
        let pages_per_seq = (max_pages_total / max_seq_slots).clamp(4, Q38_MTP_DEFAULT_PAGES_PER_SEQ);
        let window_tokens = pages_per_seq * Q38_MTP_PAGE_SIZE;
        let kv_bytes = max_seq_slots * pages_per_seq * Q38_MTP_PAGE_SIZE * kv_heads_local * hd * 2;
        let k_cache = runtime.alloc_device(kv_bytes)?;
        let v_cache = runtime.alloc_device(kv_bytes)?;

        let mut humming_locks = runtime.alloc_device(16_384 * std::mem::size_of::<i32>())?;
        let mut zero_hidden_row = runtime.alloc_device((h * 2).max(16))?;
        let pending_seam_hidden = runtime.alloc_device((max_seq_slots * h * 2).max(16))?;
        if runtime.backend() == CudaBackend::RealCuda {
            let zero_stream = runtime.create_stream()?;
            humming_locks.zero_async(&zero_stream)?;
            zero_hidden_row.zero_async(&zero_stream)?;
            zero_stream.synchronize()?;
        }
        let eff_spec = (num_spec_tokens as usize).clamp(1, 16);
        let supergraph = Q38MtpSuperGraphState::new(runtime, max_seq_slots, eff_spec, h, tp)?;

        let weights_vram_bytes = (pre_fc_norm_embedding.len()
            + pre_fc_norm_hidden.len()
            + input_layernorm.len()
            + q_proj.vram_bytes()
            + k_proj.vram_bytes()
            + v_proj.vram_bytes()
            + q_norm.as_ref().map_or(0, DeviceBuffer::len)
            + k_norm.as_ref().map_or(0, DeviceBuffer::len)
            + o_proj.vram_bytes()
            + post_attention_layernorm.len()
            + gate_up_proj.vram_bytes()
            + down_proj.vram_bytes()
            + final_norm.len()
            + pending_seam_hidden.len()
            + 2 * kv_bytes) as u64
            + fc.vram_bytes()
            + supergraph.vram_bytes();

        inspector.advise_dontneed_loaded_shards();

        Ok(Self {
            num_spec_tokens: eff_spec,
            hidden_size: h,
            q_heads_local,
            kv_heads_local,
            head_dim: hd,
            rotary_dim: (hd as i32).min(64),
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            is_gated_q,
            inter_local,
            max_seq_slots,
            pages_per_seq,
            window_tokens,
            num_sms: num_sms.max(1),
            decode_w8a8: env_int8_decode_w8a8(),
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc,
            input_layernorm,
            q_proj,
            k_proj,
            v_proj,
            q_norm,
            k_norm,
            o_proj,
            post_attention_layernorm,
            gate_up_proj,
            down_proj,
            final_norm,
            humming_locks,
            zero_hidden_row,
            k_cache,
            v_cache,
            seq_kv_lens: vec![0; max_seq_slots],
            seq_ring_pos: vec![0; max_seq_slots],
            seq_last_base_len: vec![0; max_seq_slots],
            seq_last_base_ring: vec![0; max_seq_slots],
            seq_has_pending_drafts: vec![false; max_seq_slots],
            seq_last_pos: vec![0; max_seq_slots],
            seq_prefilled_up_to_pos: vec![0; max_seq_slots],
            pending_seam_hidden,
            seq_has_pending_seam: vec![false; max_seq_slots],
            seq_pending_seam_pos: vec![0; max_seq_slots],
            supergraph,
            hot_vocab_head: None,
            shared_lm_head: SharedTargetLmHead::Fp16,
            quant_summary,
            weights_vram_bytes,
        })
    }

    pub fn set_shared_lm_head(&mut self, lm_head: SharedTargetLmHead) {
        self.shared_lm_head = lm_head;
    }

    pub fn set_hot_vocab_head(&mut self, head: Option<HotVocabNvfp4Head>) {
        self.hot_vocab_head = head;
    }

    #[inline]
    pub fn num_spec_tokens(&self) -> usize {
        self.num_spec_tokens
    }

    #[inline]
    pub fn weights_vram_bytes(&self) -> u64 {
        self.weights_vram_bytes
    }

    #[inline]
    pub fn supergraph_enabled(&self) -> bool {
        self.supergraph.enabled
    }

    #[inline]
    pub fn device_chain_state(&self) -> &DeviceChainVerifyState {
        &self.supergraph.device_chain
    }

    #[inline]
    pub fn shared_workspace_bytes(&self) -> u64 {
        self.supergraph.vram_bytes()
    }

    #[inline]
    pub fn last_device_draft_tokens_ptr(&self) -> (*const i32, usize, usize) {
        self.supergraph.device_chain.last_device_draft_tokens_ptr()
    }

    #[inline]
    pub(crate) fn quant_summary(&self) -> &Int8QuantSummary {
        &self.quant_summary
    }

    pub fn reset_seq_slot(&mut self, seq_slot: u32) {
        let s = (seq_slot as usize) % self.max_seq_slots;
        self.seq_kv_lens[s] = 0;
        self.seq_ring_pos[s] = 0;
        self.seq_last_base_len[s] = 0;
        self.seq_last_base_ring[s] = 0;
        self.seq_has_pending_drafts[s] = false;
        self.seq_last_pos[s] = 0;
        self.seq_prefilled_up_to_pos[s] = 0;
        self.seq_has_pending_seam[s] = false;
        self.seq_pending_seam_pos[s] = 0;
    }

    /// 2-stage KV-only Prefill / Accepted-Suffix ingestion for a contiguous chunk (`<= 512`)
    /// of target hidden states (`#1994` offset-successor semantics: row `t` consumes token `t + 1`).
    ///
    /// Stage 1: `pre_fc_norm_hidden` (+ optional `tp_embed_tokens_fp16` -> `pre_fc_norm_embedding`)
    ///          -> `fc` -> single `input_layernorm` (no double RMSNorm in `Split` mode!).
    /// Stage 2: `k_proj`/`v_proj` -> optional `k_norm` -> K-only `qsa_neox_partial_rope_fp16`
    ///          -> `qsa_kv_quant_store`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn ingest_kv_rows_chunk(
        &self,
        refs: &mut SpecRuntimeRefs<'_>,
        d_hidden_chunk: *const c_void,
        opt_token_ids: Option<&[i32]>,
        positions: &[i32],
        slot_mappings: &[i64],
    ) -> Result<()> {
        let count = positions.len();
        if count == 0 {
            return Ok(());
        }
        let h = self.hidden_size;
        let hd = self.head_dim;
        let kv_h = self.kv_heads_local;
        let kv_dim = kv_h * hd;
        let row_bytes = h * 2;
        let locks = self.humming_locks.raw_mut_ptr() as *mut i32;

        let mark = refs.arena.checkpoint();
        let res = (|refs: &mut SpecRuntimeRefs<'_>| -> Result<()> {
            let d_pos = refs.arena.alloc_typed::<i32>(count)?;
            let d_slots = refs.arena.alloc_typed::<i64>(count)?;
            let d_h_norm = refs.arena.alloc(count * row_bytes)?;
            let d_mtp_h = refs.arena.alloc(count * row_bytes)?;
            let d_norm = refs.arena.alloc(count * row_bytes)?;
            let d_k = refs.arena.alloc(count * kv_dim * 2)?;
            let d_v = refs.arena.alloc(count * kv_dim * 2)?;

            refs.runtime.memcpy_h2d_async(
                d_pos.as_mut_ptr(),
                bytemuck::cast_slice(positions),
                refs.stream,
            )?;
            refs.runtime.memcpy_h2d_async(
                d_slots.as_mut_ptr(),
                bytemuck::cast_slice(slot_mappings),
                refs.stream,
            )?;

            refs.aot.rmsnorm_fp16(
                d_hidden_chunk,
                self.pre_fc_norm_hidden.as_ptr(),
                d_h_norm.as_mut_ptr(),
                count as i64,
                h as i32,
                self.rms_norm_eps,
                1,
                refs.stream.raw(),
            )?;

            // Stage 1: Fuse hidden (+ optional offset-successor token embed) + single `input_layernorm`.
            let d_norm_in: *const c_void = match (&self.fc, opt_token_ids) {
                (Q38MtpFcWeights::Concat { fc }, Some(toks)) => {
                    let d_toks = refs.arena.alloc_typed::<i32>(count)?;
                    let d_emb = refs.arena.alloc(count * row_bytes)?;
                    let d_emb_norm = refs.arena.alloc(count * row_bytes)?;
                    let d_cat = refs.arena.alloc(count * 2 * row_bytes)?;
                    refs.runtime.memcpy_h2d_async(
                        d_toks.as_mut_ptr(),
                        bytemuck::cast_slice(toks),
                        refs.stream,
                    )?;
                    tp_embed_tokens_fp16(
                        refs,
                        d_toks.as_ptr() as *const i32,
                        d_emb.as_mut_ptr(),
                        count,
                        h,
                    )?;
                    refs.aot.rmsnorm_fp16(
                        d_emb.as_ptr(),
                        self.pre_fc_norm_embedding.as_ptr(),
                        d_emb_norm.as_mut_ptr(),
                        count as i64,
                        h as i32,
                        self.rms_norm_eps,
                        1,
                        refs.stream.raw(),
                    )?;
                    for i in 0..count {
                        let dst_row = (d_cat.as_mut_ptr() as *mut u8).add(i * 2 * row_bytes);
                        let src_e = (d_emb_norm.as_ptr() as *const u8).add(i * row_bytes)
                            as *const c_void;
                        let src_h =
                            (d_h_norm.as_ptr() as *const u8).add(i * row_bytes) as *const c_void;
                        refs.runtime.memcpy_d2d_async(
                            dst_row as *mut c_void,
                            src_e,
                            row_bytes,
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_d2d_async(
                            dst_row.add(row_bytes) as *mut c_void,
                            src_h,
                            row_bytes,
                            refs.stream,
                        )?;
                    }
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        count,
                        h,
                        2 * h,
                        d_cat.as_ptr(),
                        fc,
                        d_mtp_h.as_mut_ptr(),
                    )?;
                    refs.aot.rmsnorm_fp16(
                        d_mtp_h.as_ptr(),
                        self.input_layernorm.as_ptr(),
                        d_norm.as_mut_ptr(),
                        count as i64,
                        h as i32,
                        self.rms_norm_eps,
                        1,
                        refs.stream.raw(),
                    )?;
                    d_norm.as_ptr()
                }
                (Q38MtpFcWeights::Concat { fc }, None) => {
                    let d_cat = refs.arena.alloc(count * 2 * row_bytes)?;
                    for i in 0..count {
                        let dst_row = (d_cat.as_mut_ptr() as *mut u8).add(i * 2 * row_bytes);
                        let src_h =
                            (d_h_norm.as_ptr() as *const u8).add(i * row_bytes) as *const c_void;
                        refs.runtime.memcpy_d2d_async(
                            dst_row as *mut c_void,
                            self.zero_hidden_row.as_ptr(),
                            row_bytes,
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_d2d_async(
                            dst_row.add(row_bytes) as *mut c_void,
                            src_h,
                            row_bytes,
                            refs.stream,
                        )?;
                    }
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        count,
                        h,
                        2 * h,
                        d_cat.as_ptr(),
                        fc,
                        d_mtp_h.as_mut_ptr(),
                    )?;
                    refs.aot.rmsnorm_fp16(
                        d_mtp_h.as_ptr(),
                        self.input_layernorm.as_ptr(),
                        d_norm.as_mut_ptr(),
                        count as i64,
                        h as i32,
                        self.rms_norm_eps,
                        1,
                        refs.stream.raw(),
                    )?;
                    d_norm.as_ptr()
                }
                (
                    Q38MtpFcWeights::Split {
                        fc_embedding,
                        fc_hidden,
                    },
                    Some(toks),
                ) => {
                    let d_toks = refs.arena.alloc_typed::<i32>(count)?;
                    let d_emb = refs.arena.alloc(count * row_bytes)?;
                    let d_emb_norm = refs.arena.alloc(count * row_bytes)?;
                    refs.runtime.memcpy_h2d_async(
                        d_toks.as_mut_ptr(),
                        bytemuck::cast_slice(toks),
                        refs.stream,
                    )?;
                    tp_embed_tokens_fp16(
                        refs,
                        d_toks.as_ptr() as *const i32,
                        d_emb.as_mut_ptr(),
                        count,
                        h,
                    )?;
                    refs.aot.rmsnorm_fp16(
                        d_emb.as_ptr(),
                        self.pre_fc_norm_embedding.as_ptr(),
                        d_emb_norm.as_mut_ptr(),
                        count as i64,
                        h as i32,
                        self.rms_norm_eps,
                        1,
                        refs.stream.raw(),
                    )?;
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        count,
                        h,
                        h,
                        d_emb_norm.as_ptr(),
                        fc_embedding,
                        d_mtp_h.as_mut_ptr(),
                    )?;
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        count,
                        h,
                        h,
                        d_h_norm.as_ptr(),
                        fc_hidden,
                        d_norm.as_mut_ptr(),
                    )?;
                    // Single fused add + RMSNorm: `d_mtp_h += d_norm`, `d_norm = rmsnorm(d_mtp_h)`.
                    refs.aot.fused_add_rmsnorm_fp16(
                        d_norm.as_mut_ptr(),
                        d_mtp_h.as_mut_ptr(),
                        self.input_layernorm.as_ptr(),
                        count as i64,
                        h as i32,
                        self.rms_norm_eps,
                        1,
                        refs.stream.raw(),
                    )?;
                    d_norm.as_ptr()
                }
                (Q38MtpFcWeights::Split { fc_hidden, .. }, None) => {
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        count,
                        h,
                        h,
                        d_h_norm.as_ptr(),
                        fc_hidden,
                        d_mtp_h.as_mut_ptr(),
                    )?;
                    refs.aot.rmsnorm_fp16(
                        d_mtp_h.as_ptr(),
                        self.input_layernorm.as_ptr(),
                        d_norm.as_mut_ptr(),
                        count as i64,
                        h as i32,
                        self.rms_norm_eps,
                        1,
                        refs.stream.raw(),
                    )?;
                    d_norm.as_ptr()
                }
            };

            // Stage 2: KV-only projection + optional k_norm + K-only RoPE + paged KV store.
            spec_dispatch_dense_linear(
                refs.aot,
                refs.cublas,
                refs.stream,
                refs.arena,
                self.num_sms,
                self.decode_w8a8,
                locks,
                count,
                kv_dim,
                h,
                d_norm_in,
                &self.k_proj,
                d_k.as_mut_ptr(),
            )?;
            spec_dispatch_dense_linear(
                refs.aot,
                refs.cublas,
                refs.stream,
                refs.arena,
                self.num_sms,
                self.decode_w8a8,
                locks,
                count,
                kv_dim,
                h,
                d_norm_in,
                &self.v_proj,
                d_v.as_mut_ptr(),
            )?;
            if let Some(ref kn) = self.k_norm {
                refs.aot.qk_rmsnorm_fp16(
                    d_k.as_mut_ptr(),
                    kn.as_ptr(),
                    count as i64,
                    kv_h as i32,
                    hd as i32,
                    self.rms_norm_eps,
                    1,
                    refs.stream.raw(),
                )?;
            }
            refs.aot.qsa_neox_partial_rope_fp16(
                std::ptr::null_mut(),
                d_k.as_mut_ptr(),
                d_pos.as_ptr() as *const i32,
                count as i64,
                0,
                kv_h as i32,
                hd as i32,
                self.rotary_dim,
                self.rope_theta,
                refs.stream.raw(),
            )?;
            refs.aot.qsa_kv_quant_store(
                d_k.as_ptr(),
                d_v.as_ptr(),
                d_slots.as_ptr() as *const i64,
                self.k_cache.raw_mut_ptr(),
                self.v_cache.raw_mut_ptr(),
                count as i32,
                kv_h as i32,
                hd as i32,
                Q38_MTP_PAGE_SIZE as i32,
                Sm75QsaKvFormat::Fp16 as i32,
                1.0,
                1.0,
                refs.stream.raw(),
            )?;
            Ok(())
        })(refs);
        refs.arena.restore(mark);
        res
    }

    /// 2-stage KV-only Prefill ingestion populating `Qwen38MtpGpuDrafter`'s paged KV ring.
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

    /// 2-stage KV-only Prefill ingestion with flat prompt `token_ids` obeying `#1994`
    /// offset-successor semantics (`row t` consumes `tok_{t+1}`, preserving chunk seams).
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
        let num_seqs = seq_slots.len();
        if num_seqs == 0 {
            return Ok(());
        }
        let is_real =
            refs.runtime.backend() == CudaBackend::RealCuda && !d_target_hidden.is_null();
        let row_bytes = self.hidden_size * 2;
        let win = self.window_tokens;

        let mut row_cursor = 0usize;
        for s_idx in 0..num_seqs {
            let cnt = seq_token_counts.get(s_idx).copied().unwrap_or(0) as usize;
            let start_pos = seq_start_positions.get(s_idx).copied().unwrap_or(0);
            let s = (seq_slots[s_idx] as usize) % self.max_seq_slots;
            let seq_row_off = row_cursor;
            row_cursor += cnt;
            if cnt == 0 {
                continue;
            }

            if start_pos == 0 || start_pos < self.seq_prefilled_up_to_pos[s] {
                self.reset_seq_slot(s as u32);
            }

            let seam_active = self.seq_has_pending_seam[s]
                && self.seq_pending_seam_pos[s].saturating_add(1) == start_pos;
            let interior_pairs = cnt.saturating_sub(1);
            let (skip_pairs, _, _, _) = compute_mtp_prefill_ring_advance(
                self.seq_kv_lens[s],
                self.seq_ring_pos[s],
                cnt,
                seam_active,
                win,
            );

            let mut cur_len = self.seq_kv_lens[s];
            let mut cur_ring = self.seq_ring_pos[s] % win;
            if skip_pairs > 0 {
                cur_len = (cur_len + skip_pairs).min(win);
                cur_ring = (cur_ring + skip_pairs) % win;
            }

            let seq_toks = all_token_ids.and_then(|all| all.get(seq_row_off..seq_row_off + cnt));

            // 1. Optional seam pair `(pending_seam_hidden[s], chunk_tok[0])` at RoPE pos `start_pos`.
            let mut pair_idx = 0usize;
            if seam_active {
                if pair_idx >= skip_pairs {
                    if is_real {
                        let pos_i32 = [start_pos as i32];
                        let phys_slot = [(s * win + cur_ring) as i64];
                        let tok_arr = seq_toks.map(|ts| [ts[0] as i32]);
                        unsafe {
                            let seam_ptr = (self.pending_seam_hidden.as_ptr() as *const u8)
                                .add(s * row_bytes)
                                as *const c_void;
                            self.ingest_kv_rows_chunk(
                                refs,
                                seam_ptr,
                                tok_arr.as_ref().map(|a| &a[..]),
                                &pos_i32,
                                &phys_slot,
                            )?;
                        }
                    }
                    cur_len = (cur_len + 1).min(win);
                    cur_ring = (cur_ring + 1) % win;
                }
                pair_idx += 1;
            }

            // 2. Interior pairs `(h[t], tok[t + 1])` at RoPE pos `start_pos + t + 1` in chunks <= 512.
            let start_t = skip_pairs.saturating_sub(pair_idx);
            let mut t = start_t;
            while t < interior_pairs {
                let c = (interior_pairs - t).min(Q38_MTP_PREFILL_CHUNK);
                if is_real {
                    let mut pos_vec = Vec::with_capacity(c);
                    let mut slot_vec = Vec::with_capacity(c);
                    let mut tok_vec = seq_toks.map(|_| Vec::with_capacity(c));
                    for j in 0..c {
                        pos_vec.push((start_pos + (t + j + 1) as u32) as i32);
                        slot_vec.push((s * win + cur_ring) as i64);
                        if let (Some(tv), Some(st)) = (tok_vec.as_mut(), seq_toks) {
                            tv.push(st[t + j + 1] as i32);
                        }
                        cur_len = (cur_len + 1).min(win);
                        cur_ring = (cur_ring + 1) % win;
                    }
                    unsafe {
                        let h_ptr = (d_target_hidden as *const u8)
                            .add((seq_row_off + t) * row_bytes)
                            as *const c_void;
                        self.ingest_kv_rows_chunk(
                            refs,
                            h_ptr,
                            tok_vec.as_deref(),
                            &pos_vec,
                            &slot_vec,
                        )?;
                    }
                } else {
                    cur_len = (cur_len + c).min(win);
                    cur_ring = (cur_ring + c) % win;
                }
                t += c;
            }

            if is_real {
                unsafe {
                    let src = (d_target_hidden as *const u8)
                        .add((seq_row_off + cnt - 1) * row_bytes)
                        as *const c_void;
                    let dst = (self.pending_seam_hidden.as_mut_ptr() as *mut u8)
                        .add(s * row_bytes) as *mut c_void;
                    refs.runtime.memcpy_d2d_async(dst, src, row_bytes, refs.stream)?;
                }
            }
            self.seq_has_pending_seam[s] = true;
            self.seq_pending_seam_pos[s] = start_pos + (cnt as u32) - 1;
            self.seq_kv_lens[s] = cur_len;
            self.seq_ring_pos[s] = cur_ring;
            self.seq_last_base_len[s] = cur_len;
            self.seq_last_base_ring[s] = cur_ring;
            self.seq_has_pending_drafts[s] = false;
            self.seq_last_pos[s] = start_pos + (cnt as u32);
            self.seq_prefilled_up_to_pos[s] = start_pos + (cnt as u32);
        }
        Ok(())
    }

    /// Execute `num_spec_tokens` (3 for MTP3 / 4 for MTP4) real autoregressive GPU steps through
    /// `mtp.layers.0.*`, sharing the target model's `embed_tokens_tp` and `lm_head`.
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

    /// Execute `num_spec_tokens` autoregressive MTP steps with optional flat batch `all_token_ids`
    /// so prompt prefix rows and accepted verify suffix rows are written to MTP KV with exact
    /// `#1994` offset-successor `(h_target[t], tok_{t+1})` pairs before step 0!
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
        let batch = seq_slots.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        let k_steps = self.num_spec_tokens;
        if refs.runtime.backend() != CudaBackend::RealCuda || d_target_hidden.is_null() {
            return Ok(bonus_tokens.iter().map(|&t| vec![t; k_steps]).collect());
        }

        let h = self.hidden_size;
        let hd = self.head_dim;
        let q_h = self.q_heads_local;
        let kv_h = self.kv_heads_local;
        let q_proj_rows = q_h * hd * if self.is_gated_q { 2 } else { 1 };
        let q_dim = q_h * hd;
        let kv_dim = kv_h * hd;
        let inter = self.inter_local;
        let win = self.window_tokens;
        let row_bytes = h * 2;
        let vocab_local = (refs.vocab_end - refs.vocab_start) as usize;
        let locks = self.humming_locks.raw_mut_ptr() as *mut i32;

        // Resolve per-sequence starting MTP KV ring offset (`base_lens[i]`, `base_rings[i]`),
        // writing any un-ingested prompt prefix rows or accepted verify suffix rows into MTP KV
        // BEFORE step 0 (eliminates uninitialized KV holes & draft-hidden drift!).
        let mut base_lens = Vec::with_capacity(batch);
        let mut base_rings = Vec::with_capacity(batch);
        let mut norm_slots = Vec::with_capacity(batch);
        for i in 0..batch {
            let s = (seq_slots[i] as usize) % self.max_seq_slots;
            norm_slots.push(s);
            let r0 = row_offsets.get(i).copied().unwrap_or(i);
            let cnt = committed_counts.get(i).copied().unwrap_or(1).max(1);
            let pos = next_positions[i];
            if pos == 0 || pos < self.seq_last_pos[s] {
                self.reset_seq_slot(s as u32);
            }

            if self.seq_has_pending_drafts[s] {
                let acc = cnt.saturating_sub(1);
                let prev_len = self.seq_last_base_len[s];
                let prev_ring = self.seq_last_base_ring[s] % win;
                let seq_toks = all_token_ids.and_then(|all| all.get(r0..r0 + cnt));

                if acc > 0 {
                    if let Some(st) = seq_toks {
                        // Refresh all `acc` accepted suffix rows `(h_target[r0 + j], tok_{j+1})`
                        // at ring slots `(prev_ring + 1 + j) % win` with exact ground-truth target
                        // hidden states (zero drift + zero missing tail KV even at `acc == k_steps`).
                        let mut pos_vec = Vec::with_capacity(acc);
                        let mut slot_vec = Vec::with_capacity(acc);
                        let mut tok_vec = Vec::with_capacity(acc);
                        for j in 0..acc {
                            let ring_j = (prev_ring + 1 + j) % win;
                            let row_pos = pos.saturating_sub((acc - j) as u32);
                            pos_vec.push(row_pos as i32);
                            slot_vec.push((s * win + ring_j) as i64);
                            tok_vec.push(st[j + 1] as i32);
                        }
                        unsafe {
                            let h_ptr =
                                (d_target_hidden as *const u8).add(r0 * row_bytes) as *const c_void;
                            self.ingest_kv_rows_chunk(
                                refs,
                                h_ptr,
                                Some(&tok_vec),
                                &pos_vec,
                                &slot_vec,
                            )?;
                        }
                    } else {
                        // Legacy caller without `all_token_ids`: preserve `1 + min(acc, k_steps-1)`
                        // previously-written draft KVs and ingest any extra accepted tail rows.
                        let max_prev_draft_kvs = k_steps.saturating_sub(1);
                        if acc > max_prev_draft_kvs {
                            let extra = acc - max_prev_draft_kvs;
                            let mut pos_vec = Vec::with_capacity(extra);
                            let mut slot_vec = Vec::with_capacity(extra);
                            for j in 0..extra {
                                let ring_j = (prev_ring + 1 + max_prev_draft_kvs + j) % win;
                                let row_pos = pos.saturating_sub((extra - j) as u32);
                                pos_vec.push(row_pos as i32);
                                slot_vec.push((s * win + ring_j) as i64);
                            }
                            unsafe {
                                let h_ptr = (d_target_hidden as *const u8)
                                    .add((r0 + max_prev_draft_kvs) * row_bytes)
                                    as *const c_void;
                                self.ingest_kv_rows_chunk(refs, h_ptr, None, &pos_vec, &slot_vec)?;
                            }
                        }
                    }
                }
                base_lens.push((prev_len + 1 + acc).min(win));
                base_rings.push((prev_ring + 1 + acc) % win);
            } else {
                // Fresh / final prefill chunk: ingest pending seam + `(cnt - 1)` prefix rows now.
                let chunk_start = pos.saturating_sub(cnt as u32);
                if (cnt > 1 || self.seq_has_pending_seam[s])
                    && chunk_start >= self.seq_prefilled_up_to_pos[s]
                {
                    let seq_toks = all_token_ids.and_then(|all| all.get(r0..r0 + cnt));
                    unsafe {
                        let seq_ptr =
                            (d_target_hidden as *const u8).add(r0 * row_bytes) as *const c_void;
                        self.on_prefill_context_with_tokens(
                            refs,
                            &[s as u32],
                            &[chunk_start],
                            &[cnt as u32],
                            seq_ptr,
                            seq_toks,
                        )?;
                    }
                }
                self.seq_has_pending_seam[s] = false;
                base_lens.push(self.seq_kv_lens[s]);
                base_rings.push(self.seq_ring_pos[s] % win);
            }
        }

        // Activate §11s MTP4 Super-Graph primitives (`mtp_sync_compact`, `mtp_advance_draft_step`,
        // `lm_head_hot_vocab_nvfp4`) gated by `refs.aot.has_*()`!
        let can_sync_compact = self.supergraph.enabled
            && batch <= self.supergraph.max_batch
            && k_steps <= self.supergraph.num_spec_tokens
            && refs.aot.has_mtp_sync_compact()
            && (0..batch).all(|i| {
                let cnt = committed_counts.get(i).copied().unwrap_or(1).max(1) as u32;
                next_positions[i] >= cnt
            });
        let use_in_graph_advance = can_sync_compact && refs.aot.has_mtp_advance_draft_step();
        let can_p2p_top1 = refs.world_size > 1
            && refs.world_size <= 8
            && batch <= SPEC_DEVICE_CHAIN_MAX_BATCH
            && refs.aot.has_p2p_top1_reduce_fp16()
            && refs
                .p2p_buffers
                .is_some_and(|p| p.peers_initialized && p.max_elems >= ((batch + 1) & !1) * 4);
        let zero_sync_all_steps =
            use_in_graph_advance && (refs.world_size <= 1 || can_p2p_top1);
        let use_hot_vocab = self
            .hot_vocab_head
            .as_ref()
            .is_some_and(|hv| {
                hv.hot_vocab_size > 0 && (!hv.w_is_vec4 || (hv.hot_vocab_size % 32) == 0)
            })
            && refs.aot.has_lm_head_hot_vocab_nvfp4()
            && (h % 32) == 0;

        let mark = refs.arena.checkpoint();
        let d_cur_h = refs.arena.alloc(batch * h * 2)?;
        let d_emb = refs.arena.alloc(batch * h * 2)?;
        let d_emb_norm = refs.arena.alloc(batch * h * 2)?;
        let d_h_norm = refs.arena.alloc(batch * h * 2)?;
        let d_cat = refs.arena.alloc(batch * (2 * h) * 2)?;
        let d_mtp_h = refs.arena.alloc(batch * h * 2)?;
        let d_norm = refs.arena.alloc(batch * h * 2)?;
        let d_q_raw = refs.arena.alloc(batch * q_proj_rows * 2)?;
        let d_q = refs.arena.alloc(batch * q_dim * 2)?;
        let d_gate = refs.arena.alloc(batch * q_dim * 2)?;
        let d_k = refs.arena.alloc(batch * kv_dim * 2)?;
        let d_v = refs.arena.alloc(batch * kv_dim * 2)?;
        let d_attn_out = refs.arena.alloc(batch * q_dim * 2)?;
        let d_local_out = refs.arena.alloc(batch * h * 2)?;
        let d_reduced = refs.arena.alloc(batch * h * 2)?;
        let d_gu = refs.arena.alloc(batch * (2 * inter) * 2)?;
        let d_act = refs.arena.alloc(batch * inter * 2)?;
        let d_logits = if use_hot_vocab {
            refs.arena.alloc(16)?
        } else {
            refs.arena.alloc(batch * vocab_local * 2)?
        };
        let d_tok_ids = refs.arena.alloc_typed::<i32>(batch)?;
        let d_pos_ids = refs.arena.alloc_typed::<i32>(batch)?;
        let d_kv_slots = refs.arena.alloc_typed::<i64>(batch)?;
        let d_cu_q = refs.arena.alloc_typed::<i32>(batch + 1)?;
        let d_seq_lens_kv = refs.arena.alloc_typed::<i32>(batch)?;
        let d_block_table = refs.arena.alloc_typed::<i32>(batch * self.pages_per_seq)?;
        let d_t2r = refs.arena.alloc_typed::<i32>(batch)?;
        let d_fa_ws = refs.arena.alloc(64 * 1024)?;
        let d_out_ids = refs.arena.alloc_typed::<i32>(batch)?;
        let d_out_vals = refs.arena.alloc_typed::<f32>(batch)?;

        // Gather each sequence's last committed target hidden row `[batch, H]` and block tables.
        let mut h_block_table = vec![-1i32; batch * self.pages_per_seq];
        let mut h_cu_q = Vec::with_capacity(batch + 1);
        let mut h_t2r = Vec::with_capacity(batch);
        h_cu_q.push(0i32);
        let mut total_target_rows = 1usize;
        for i in 0..batch {
            let r0 = row_offsets.get(i).copied().unwrap_or(i);
            let cnt = committed_counts.get(i).copied().unwrap_or(1).max(1);
            total_target_rows = total_target_rows.max(r0 + cnt);
            let s = norm_slots[i];
            let base_page = s * self.pages_per_seq;
            for p in 0..self.pages_per_seq {
                h_block_table[i * self.pages_per_seq + p] = (base_page + p) as i32;
            }
            h_cu_q.push((i + 1) as i32);
            h_t2r.push(i as i32);
        }

        let (active_cur_h_ptr, active_cur_h_mut, active_tok_ptr, active_pos_ptr, active_kv_slots_ptr, active_kv_lens_ptr) =
            if can_sync_compact {
                let d_row_offs = refs.arena.alloc_typed::<i32>(batch)?;
                let d_acc_lens = refs.arena.alloc_typed::<i32>(batch)?;
                let d_start_pos = refs.arena.alloc_typed::<i32>(batch)?;
                let mut h_row_offs = Vec::with_capacity(batch);
                let mut h_acc_lens = Vec::with_capacity(batch);
                let mut h_slots_i32 = Vec::with_capacity(batch);
                let mut h_start_pos = Vec::with_capacity(batch);
                let mut h_bonus_i32 = Vec::with_capacity(batch);
                let mut h_slot_lens = vec![0i32; self.max_seq_slots];
                let mut h_slot_rings = vec![0i32; self.max_seq_slots];
                for i in 0..batch {
                    let s = norm_slots[i];
                    let r0 = row_offsets.get(i).copied().unwrap_or(i);
                    let cnt = committed_counts.get(i).copied().unwrap_or(1).max(1);
                    let acc = cnt.saturating_sub(1);
                    h_row_offs.push(r0 as i32);
                    h_acc_lens.push(acc as i32);
                    h_slots_i32.push(s as i32);
                    h_start_pos.push((next_positions[i] - (acc as u32) - 1) as i32);
                    h_bonus_i32.push(bonus_tokens[i] as i32);
                    h_slot_lens[s] = base_lens[i] as i32;
                    h_slot_rings[s] = base_rings[i] as i32;
                }
                unsafe {
                    refs.runtime.memcpy_h2d_async(
                        d_block_table.as_mut_ptr(),
                        bytemuck::cast_slice(&h_block_table),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_cu_q.as_mut_ptr(),
                        bytemuck::cast_slice(&h_cu_q),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_t2r.as_mut_ptr(),
                        bytemuck::cast_slice(&h_t2r),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_row_offs.as_mut_ptr(),
                        bytemuck::cast_slice(&h_row_offs),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_acc_lens.as_mut_ptr(),
                        bytemuck::cast_slice(&h_acc_lens),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        self.supergraph.d_seq_slots.raw_mut_ptr(),
                        bytemuck::cast_slice(&h_slots_i32),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_start_pos.as_mut_ptr(),
                        bytemuck::cast_slice(&h_start_pos),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        self.supergraph.d_cur_toks.raw_mut_ptr(),
                        bytemuck::cast_slice(&h_bonus_i32),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        self.supergraph.d_slot_kv_lens.raw_mut_ptr(),
                        bytemuck::cast_slice(&h_slot_lens),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        self.supergraph.d_slot_ring_pos.raw_mut_ptr(),
                        bytemuck::cast_slice(&h_slot_rings),
                        refs.stream,
                    )?;
                    refs.aot.mtp_sync_compact(
                        d_target_hidden,
                        std::ptr::null(),
                        d_row_offs.as_ptr() as *const i32,
                        d_acc_lens.as_ptr() as *const i32,
                        self.supergraph.d_seq_slots.as_ptr() as *const i32,
                        d_start_pos.as_ptr() as *const i32,
                        self.supergraph.d_slot_kv_lens.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_slot_ring_pos.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_hidden.raw_mut_ptr(),
                        std::ptr::null_mut(),
                        self.supergraph.d_cur_pos.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_kv_lens.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_ring_pos.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_kv_slots.raw_mut_ptr() as *mut i64,
                        batch as i32,
                        total_target_rows as i32,
                        self.max_seq_slots as i32,
                        win as i32,
                        h as i32,
                        -1,
                        refs.stream.raw(),
                    )?;
                }
                (
                    self.supergraph.d_cur_hidden.as_ptr(),
                    self.supergraph.d_cur_hidden.raw_mut_ptr(),
                    self.supergraph.d_cur_toks.as_ptr() as *const i32,
                    self.supergraph.d_cur_pos.as_ptr() as *const i32,
                    self.supergraph.d_cur_kv_slots.as_ptr() as *const i64,
                    self.supergraph.d_cur_kv_lens.as_ptr() as *const i32,
                )
            } else {
                unsafe {
                    for i in 0..batch {
                        let r0 = row_offsets.get(i).copied().unwrap_or(i);
                        let cnt = committed_counts.get(i).copied().unwrap_or(1).max(1);
                        let last_row = r0 + cnt - 1;
                        let src = (d_target_hidden as *const u8).add(last_row * row_bytes)
                            as *const c_void;
                        let dst =
                            (d_cur_h.as_mut_ptr() as *mut u8).add(i * row_bytes) as *mut c_void;
                        refs.runtime.memcpy_d2d_async(dst, src, row_bytes, refs.stream)?;
                    }
                    refs.runtime.memcpy_h2d_async(
                        d_block_table.as_mut_ptr(),
                        bytemuck::cast_slice(&h_block_table),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_cu_q.as_mut_ptr(),
                        bytemuck::cast_slice(&h_cu_q),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_t2r.as_mut_ptr(),
                        bytemuck::cast_slice(&h_t2r),
                        refs.stream,
                    )?;
                }
                (
                    d_cur_h.as_ptr(),
                    d_cur_h.as_mut_ptr(),
                    d_tok_ids.as_ptr() as *const i32,
                    d_pos_ids.as_ptr() as *const i32,
                    d_kv_slots.as_ptr() as *const i64,
                    d_seq_lens_kv.as_ptr() as *const i32,
                )
            };

        let mut cur_tokens: Vec<u32> = bonus_tokens.to_vec();
        let mut cur_positions: Vec<u32> = next_positions.to_vec();
        let mut all_drafts: Vec<Vec<u32>> = vec![Vec::with_capacity(k_steps); batch];
        let mut h_ids = vec![0i32; batch];
        let mut h_vals = vec![0.0f32; batch];
        let shared_lm = match (&self.shared_lm_head, refs.lm_head_int8.as_ref()) {
            (SharedTargetLmHead::Fp16, Some(sh)) => SharedTargetLmHead::Int8(sh.clone()),
            _ => self.shared_lm_head.clone(),
        };

        for step in 0..k_steps {
            let mut max_kv_len = 1usize;
            for i in 0..batch {
                let cur_kv = (base_lens[i] + step + 1).min(win);
                max_kv_len = max_kv_len.max(cur_kv);
            }

            let step_tok_ptr: *const i32;
            let step_pos_ptr: *const i32;
            let step_kv_slots_ptr: *const i64;
            let step_kv_lens_ptr: *const i32;
            if use_in_graph_advance || (can_sync_compact && step == 0) {
                step_tok_ptr = active_tok_ptr;
                step_pos_ptr = active_pos_ptr;
                step_kv_slots_ptr = active_kv_slots_ptr;
                step_kv_lens_ptr = active_kv_lens_ptr;
            } else {
                let h_tok_i32: Vec<i32> = cur_tokens.iter().map(|&t| t as i32).collect();
                let h_pos_i32: Vec<i32> = cur_positions.iter().map(|&p| p as i32).collect();
                let mut h_slots = Vec::with_capacity(batch);
                let mut h_kv_lens = Vec::with_capacity(batch);
                for i in 0..batch {
                    let s = norm_slots[i];
                    let base_page = s * self.pages_per_seq;
                    let ring_pos = (base_rings[i] + step) % win;
                    let page_id = base_page + (ring_pos / Q38_MTP_PAGE_SIZE);
                    let page_off = ring_pos % Q38_MTP_PAGE_SIZE;
                    h_slots.push((page_id * Q38_MTP_PAGE_SIZE + page_off) as i64);
                    let cur_kv = (base_lens[i] + step + 1).min(win);
                    h_kv_lens.push(cur_kv as i32);
                }
                unsafe {
                    refs.runtime.memcpy_h2d_async(
                        d_tok_ids.as_mut_ptr(),
                        bytemuck::cast_slice(&h_tok_i32),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_pos_ids.as_mut_ptr(),
                        bytemuck::cast_slice(&h_pos_i32),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_kv_slots.as_mut_ptr(),
                        bytemuck::cast_slice(&h_slots),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_seq_lens_kv.as_mut_ptr(),
                        bytemuck::cast_slice(&h_kv_lens),
                        refs.stream,
                    )?;
                }
                step_tok_ptr = d_tok_ids.as_ptr() as *const i32;
                step_pos_ptr = d_pos_ids.as_ptr() as *const i32;
                step_kv_slots_ptr = d_kv_slots.as_ptr() as *const i64;
                step_kv_lens_ptr = d_seq_lens_kv.as_ptr() as *const i32;
            }

            unsafe {
                tp_embed_tokens_fp16(refs, step_tok_ptr, d_emb.as_mut_ptr(), batch, h)?;
                refs.aot.rmsnorm_fp16(
                    d_emb.as_ptr(),
                    self.pre_fc_norm_embedding.as_ptr(),
                    d_emb_norm.as_mut_ptr(),
                    batch as i64,
                    h as i32,
                    self.rms_norm_eps,
                    1,
                    refs.stream.raw(),
                )?;
                refs.aot.rmsnorm_fp16(
                    active_cur_h_ptr,
                    self.pre_fc_norm_hidden.as_ptr(),
                    d_h_norm.as_mut_ptr(),
                    batch as i64,
                    h as i32,
                    self.rms_norm_eps,
                    1,
                    refs.stream.raw(),
                )?;

                // Single transformer layer (`mtp.layers.0`):
                //   Concat -> `fc` -> `rmsnorm_fp16` into `d_norm`
                //   Split  -> `fc_embedding` + `fc_hidden` -> fused `fused_add_rmsnorm_fp16`
                //             (`d_mtp_h += d_reduced`, `d_reduced = rmsnorm(d_mtp_h)`),
                //             eliminating the wasted duplicate `rmsnorm_fp16`!
                let d_norm_in: *const c_void = match &self.fc {
                    Q38MtpFcWeights::Concat { fc } => {
                        for i in 0..batch {
                            let dst_row = (d_cat.as_mut_ptr() as *mut u8).add(i * 2 * row_bytes);
                            let src_e = (d_emb_norm.as_ptr() as *const u8).add(i * row_bytes)
                                as *const c_void;
                            let src_h = (d_h_norm.as_ptr() as *const u8).add(i * row_bytes)
                                as *const c_void;
                            refs.runtime.memcpy_d2d_async(
                                dst_row as *mut c_void,
                                src_e,
                                row_bytes,
                                refs.stream,
                            )?;
                            refs.runtime.memcpy_d2d_async(
                                dst_row.add(row_bytes) as *mut c_void,
                                src_h,
                                row_bytes,
                                refs.stream,
                            )?;
                        }
                        spec_dispatch_dense_linear(
                            refs.aot,
                            refs.cublas,
                            refs.stream,
                            refs.arena,
                            self.num_sms,
                            self.decode_w8a8,
                            locks,
                            batch,
                            h,
                            2 * h,
                            d_cat.as_ptr(),
                            fc,
                            d_mtp_h.as_mut_ptr(),
                        )?;
                        refs.aot.rmsnorm_fp16(
                            d_mtp_h.as_ptr(),
                            self.input_layernorm.as_ptr(),
                            d_norm.as_mut_ptr(),
                            batch as i64,
                            h as i32,
                            self.rms_norm_eps,
                            1,
                            refs.stream.raw(),
                        )?;
                        d_norm.as_ptr()
                    }
                    Q38MtpFcWeights::Split {
                        fc_embedding,
                        fc_hidden,
                    } => {
                        spec_dispatch_dense_linear(
                            refs.aot,
                            refs.cublas,
                            refs.stream,
                            refs.arena,
                            self.num_sms,
                            self.decode_w8a8,
                            locks,
                            batch,
                            h,
                            h,
                            d_emb_norm.as_ptr(),
                            fc_embedding,
                            d_mtp_h.as_mut_ptr(),
                        )?;
                        spec_dispatch_dense_linear(
                            refs.aot,
                            refs.cublas,
                            refs.stream,
                            refs.arena,
                            self.num_sms,
                            self.decode_w8a8,
                            locks,
                            batch,
                            h,
                            h,
                            d_h_norm.as_ptr(),
                            fc_hidden,
                            d_reduced.as_mut_ptr(),
                        )?;
                        refs.aot.fused_add_rmsnorm_fp16(
                            d_reduced.as_mut_ptr(),
                            d_mtp_h.as_mut_ptr(),
                            self.input_layernorm.as_ptr(),
                            batch as i64,
                            h as i32,
                            self.rms_norm_eps,
                            1,
                            refs.stream.raw(),
                        )?;
                        d_reduced.as_ptr()
                    }
                };
                spec_dispatch_dense_linear(
                    refs.aot,
                    refs.cublas,
                    refs.stream,
                    refs.arena,
                    self.num_sms,
                    self.decode_w8a8,
                    locks,
                    batch,
                    q_proj_rows,
                    h,
                    d_norm_in,
                    &self.q_proj,
                    d_q_raw.as_mut_ptr(),
                )?;
                spec_dispatch_dense_linear(
                    refs.aot,
                    refs.cublas,
                    refs.stream,
                    refs.arena,
                    self.num_sms,
                    self.decode_w8a8,
                    locks,
                    batch,
                    kv_dim,
                    h,
                    d_norm_in,
                    &self.k_proj,
                    d_k.as_mut_ptr(),
                )?;
                spec_dispatch_dense_linear(
                    refs.aot,
                    refs.cublas,
                    refs.stream,
                    refs.arena,
                    self.num_sms,
                    self.decode_w8a8,
                    locks,
                    batch,
                    kv_dim,
                    h,
                    d_norm_in,
                    &self.v_proj,
                    d_v.as_mut_ptr(),
                )?;

                let d_q_active_mut = if self.is_gated_q {
                    refs.aot.qsa_split_qgate_fp16(
                        d_q_raw.as_ptr(),
                        d_q.as_mut_ptr(),
                        d_gate.as_mut_ptr(),
                        batch as i64,
                        q_h as i32,
                        hd as i32,
                        refs.stream.raw(),
                    )?;
                    d_q.as_mut_ptr()
                } else {
                    d_q_raw.as_mut_ptr()
                };

                if let Some(ref qn) = self.q_norm {
                    refs.aot.qk_rmsnorm_fp16(
                        d_q_active_mut,
                        qn.as_ptr(),
                        batch as i64,
                        q_h as i32,
                        hd as i32,
                        self.rms_norm_eps,
                        1,
                        refs.stream.raw(),
                    )?;
                }
                if let Some(ref kn) = self.k_norm {
                    refs.aot.qk_rmsnorm_fp16(
                        d_k.as_mut_ptr(),
                        kn.as_ptr(),
                        batch as i64,
                        kv_h as i32,
                        hd as i32,
                        self.rms_norm_eps,
                        1,
                        refs.stream.raw(),
                    )?;
                }
                refs.aot.qsa_neox_partial_rope_fp16(
                    d_q_active_mut,
                    d_k.as_mut_ptr(),
                    step_pos_ptr,
                    batch as i64,
                    q_h as i32,
                    kv_h as i32,
                    hd as i32,
                    self.rotary_dim,
                    self.rope_theta,
                    refs.stream.raw(),
                )?;
                refs.aot.qsa_kv_quant_store(
                    d_k.as_ptr(),
                    d_v.as_ptr(),
                    step_kv_slots_ptr,
                    self.k_cache.raw_mut_ptr(),
                    self.v_cache.raw_mut_ptr(),
                    batch as i32,
                    kv_h as i32,
                    hd as i32,
                    Q38_MTP_PAGE_SIZE as i32,
                    Sm75QsaKvFormat::Fp16 as i32,
                    1.0,
                    1.0,
                    refs.stream.raw(),
                )?;

                if self.is_gated_q && hd == 256 && (q_h / kv_h) <= 8 {
                    let idx_mark = refs.arena.checkpoint();
                    let sel_w = max_kv_len as i32;
                    let d_idx = refs.arena.alloc_typed::<i32>(batch * (max_kv_len + 1))?;
                    refs.aot.qsa_persistent_topk(
                        d_q_active_mut as *const f32,
                        step_kv_lens_ptr,
                        d_idx.as_mut_ptr() as *mut i32,
                        batch as i32,
                        sel_w,
                        sel_w,
                        refs.stream.raw(),
                    )?;
                    let stride_kv_head = hd as i64;
                    let stride_kv_page = (kv_h as i64) * stride_kv_head;
                    let stride_kv_block = (Q38_MTP_PAGE_SIZE as i64) * stride_kv_page;
                    let qsa_args = sm75_aot_sys::Sm75QsaPagedArgs {
                        q: d_q_active_mut as *const c_void,
                        k_cache: self.k_cache.as_ptr(),
                        v_cache: self.v_cache.as_ptr(),
                        indices: d_idx.as_ptr() as *const i32,
                        block_table: d_block_table.as_ptr() as *const i32,
                        token_to_req: d_t2r.as_ptr() as *const i32,
                        partial_output: std::ptr::null_mut(),
                        partial_lse: std::ptr::null_mut(),
                        output: d_attn_out.as_mut_ptr(),
                        output_gate: d_gate.as_ptr(),
                        lut: std::ptr::null(),
                        softmax_scale: 1.0f32 / (hd as f32).sqrt(),
                        output_scale: 1.0,
                        stride_q_row: q_dim as i64,
                        stride_q_head: hd as i64,
                        stride_k_block: stride_kv_block,
                        stride_k_page: stride_kv_page,
                        stride_k_head: stride_kv_head,
                        stride_v_block: stride_kv_block,
                        stride_v_page: stride_kv_page,
                        stride_v_head: stride_kv_head,
                        stride_indices_row: (max_kv_len + 1) as i64,
                        stride_table_req: self.pages_per_seq as i64,
                        stride_out_row: q_dim as i64,
                        stride_out_head: hd as i64,
                        stride_gate_row: q_dim as i64,
                        stride_gate_head: hd as i64,
                        rows: batch as i32,
                        num_blocks: (self.max_seq_slots * self.pages_per_seq) as i32,
                        num_requests: batch as i32,
                        sel_width: sel_w,
                        page_size: Q38_MTP_PAGE_SIZE as i32,
                        table_width: self.pages_per_seq as i32,
                        kv_heads: kv_h as i32,
                        heads: q_h as i32,
                        num_splits: 1,
                        kv_format: Sm75QsaKvFormat::Fp16 as i32,
                        return_lse: 0,
                    };
                    refs.aot.qsa_paged_wmma(&qsa_args, refs.stream.raw())?;
                    refs.arena.restore(idx_mark);
                } else {
                    let fa_args = Sm75FlashAttnArgs {
                        q: d_q_active_mut as *const c_void,
                        k: self.k_cache.as_ptr(),
                        v: self.v_cache.as_ptr(),
                        cu_seqlens_q: d_cu_q.as_ptr() as *const i32,
                        cu_seqlens_kv: std::ptr::null(),
                        block_table: d_block_table.as_ptr() as *const i32,
                        seq_lens_kv: step_kv_lens_ptr,
                        kv_lut: std::ptr::null(),
                        output: d_attn_out.as_mut_ptr(),
                        lse: std::ptr::null_mut(),
                        workspace: d_fa_ws.as_mut_ptr(),
                        workspace_bytes: d_fa_ws.len(),
                        batch_size: batch as i32,
                        num_qo_tokens: batch as i32,
                        num_kv_tokens: batch as i32,
                        num_qo_heads: q_h as i32,
                        num_kv_heads: kv_h as i32,
                        head_dim: hd as i32,
                        page_size: Q38_MTP_PAGE_SIZE as i32,
                        max_blocks_per_seq: self.pages_per_seq as i32,
                        window_left: 0,
                        kv_dtype: Sm75QsaKvFormat::Fp16 as i32,
                        mode: Sm75FlashAttnMode::CausalPaged as i32,
                        softmax_scale: 1.0f32 / (hd as f32).sqrt(),
                    };
                    refs.aot.flash_attn_forward(&fa_args, refs.stream.raw())?;
                }

                spec_dispatch_dense_linear(
                    refs.aot,
                    refs.cublas,
                    refs.stream,
                    refs.arena,
                    self.num_sms,
                    self.decode_w8a8,
                    locks,
                    batch,
                    h,
                    q_dim,
                    d_attn_out.as_ptr(),
                    &self.o_proj,
                    d_local_out.as_mut_ptr(),
                )?;
                p2p_allreduce_fp16_with_peer_scratch(
                    refs,
                    d_local_out.as_ptr(),
                    d_reduced.as_mut_ptr(),
                    self.supergraph.d_peer_gather.raw_mut_ptr(),
                    self.supergraph.peer_gather_cap_elems,
                    batch,
                    h,
                )?;
                refs.aot.fused_add_rmsnorm_fp16(
                    d_reduced.as_mut_ptr(),
                    d_mtp_h.as_mut_ptr(),
                    self.post_attention_layernorm.as_ptr(),
                    batch as i64,
                    h as i32,
                    self.rms_norm_eps,
                    1,
                    refs.stream.raw(),
                )?;

                spec_dispatch_dense_linear(
                    refs.aot,
                    refs.cublas,
                    refs.stream,
                    refs.arena,
                    self.num_sms,
                    self.decode_w8a8,
                    locks,
                    batch,
                    2 * inter,
                    h,
                    d_reduced.as_ptr(),
                    &self.gate_up_proj,
                    d_gu.as_mut_ptr(),
                )?;
                refs.aot.silu_and_mul_fp16(
                    d_gu.as_ptr(),
                    d_act.as_mut_ptr(),
                    batch as i64,
                    inter as i32,
                    refs.stream.raw(),
                )?;
                spec_dispatch_dense_linear(
                    refs.aot,
                    refs.cublas,
                    refs.stream,
                    refs.arena,
                    self.num_sms,
                    self.decode_w8a8,
                    locks,
                    batch,
                    h,
                    inter,
                    d_act.as_ptr(),
                    &self.down_proj,
                    d_local_out.as_mut_ptr(),
                )?;
                p2p_allreduce_fp16_with_peer_scratch(
                    refs,
                    d_local_out.as_ptr(),
                    d_reduced.as_mut_ptr(),
                    self.supergraph.d_peer_gather.raw_mut_ptr(),
                    self.supergraph.peer_gather_cap_elems,
                    batch,
                    h,
                )?;
                refs.aot.fused_add_rmsnorm_fp16(
                    d_reduced.as_mut_ptr(),
                    d_mtp_h.as_mut_ptr(),
                    self.final_norm.as_ptr(),
                    batch as i64,
                    h as i32,
                    self.rms_norm_eps,
                    1,
                    refs.stream.raw(),
                )?;

                // Project draft head via §11s NVFP4 hot-vocab kernel (if attached & supported)
                // or shared target `lm_head` + `argmax_with_val_fp16`.
                if let (true, Some(ref hv)) = (use_hot_vocab, self.hot_vocab_head.as_ref()) {
                    let hv_mark = refs.arena.checkpoint();
                    let grid_x = hv.hot_vocab_size.div_ceil(32);
                    let n_stage1 = batch * grid_x;
                    let vals_bytes = (n_stage1 * 4 + 15) & !15;
                    let ws_bytes = vals_bytes + n_stage1 * 4;
                    let d_hv_ws = refs.arena.alloc(ws_bytes.max(16))?;
                    let s2_ptr = hv
                        .w_scale2
                        .as_ref()
                        .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32);
                    let id_map_ptr = hv
                        .hot_to_global_ids
                        .as_ref()
                        .map_or(std::ptr::null(), |b| b.as_ptr() as *const i32);
                    refs.aot.lm_head_hot_vocab_nvfp4(
                        d_reduced.as_ptr(),
                        hv.w_hot_nvfp4.as_ptr(),
                        hv.w_hot_scale.as_ptr(),
                        s2_ptr,
                        id_map_ptr,
                        std::ptr::null_mut(),
                        d_out_ids.as_mut_ptr() as *mut i32,
                        d_out_vals.as_mut_ptr() as *mut f32,
                        d_hv_ws.as_mut_ptr(),
                        d_hv_ws.len(),
                        batch as i32,
                        hv.hot_vocab_size as i32,
                        h as i32,
                        refs.vocab_start as i32,
                        i32::from(hv.w_is_vec4),
                        refs.stream.raw(),
                    )?;
                    refs.arena.restore(hv_mark);
                } else {
                    project_shared_lm_head(
                        refs,
                        &shared_lm,
                        self.num_sms,
                        locks,
                        d_reduced.as_ptr(),
                        batch,
                        h,
                        d_logits.as_mut_ptr(),
                    )?;
                    refs.aot.argmax_with_val_fp16(
                        d_logits.as_ptr(),
                        d_out_ids.as_mut_ptr() as *mut i32,
                        d_out_vals.as_mut_ptr() as *mut f32,
                        batch as i32,
                        vocab_local as i32,
                        refs.vocab_start as i32,
                        refs.stream.raw(),
                    )?;
                }

                if zero_sync_all_steps {
                    // TP=1 or TP=2..8 (`B=1..4`) zero-sync device-chained §11s advance:
                    // reduces per-rank top-1 via in-graph UVA P2P (`p2p_top1_reduce_fp16` on TP>1),
                    // writes `draft_tokens_out`, advances `cur_toks`/`cur_pos`/`cur_kv_lens`/
                    // `cur_ring_pos`/`cur_kv_slots`, and copies `d_mtp_h -> d_cur_hidden` on GPU
                    // with ZERO mid-loop host sync!
                    let step_winner_ptr = if can_p2p_top1 {
                        let p2p = refs.p2p_buffers.expect("can_p2p_top1 checked p2p_buffers");
                        refs.aot.p2p_top1_reduce_fp16(
                            d_out_ids.as_ptr() as *const i32,
                            d_out_vals.as_ptr() as *const f32,
                            self.supergraph.d_global_ids.raw_mut_ptr() as *mut i32,
                            std::ptr::null_mut(),
                            p2p.peer_buf_ptrs.as_ptr() as *const u64,
                            p2p.peer_flag_ptrs.as_ptr() as *const u64,
                            p2p.local_staging.raw_mut_ptr(),
                            p2p.local_flags.raw_mut_ptr() as *mut u32,
                            p2p.epoch.raw_mut_ptr() as *mut u64,
                            batch as i32,
                            refs.world_size as i32,
                            refs.rank as i32,
                            refs.stream.raw(),
                        )?;
                        self.supergraph.d_global_ids.as_ptr() as *const i32
                    } else {
                        d_out_ids.as_ptr() as *const i32
                    };
                    refs.aot.mtp_advance_draft_step(
                        step_winner_ptr,
                        self.supergraph.d_draft_tokens_out.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_toks.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_pos.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_kv_lens.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_ring_pos.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_kv_slots.raw_mut_ptr() as *mut i64,
                        self.supergraph.d_seq_slots.as_ptr() as *const i32,
                        d_mtp_h.as_ptr(),
                        active_cur_h_mut,
                        batch as i32,
                        k_steps as i32,
                        step as i32,
                        win as i32,
                        h as i32,
                        refs.stream.raw(),
                    )?;
                    continue;
                }

                if !use_in_graph_advance && step + 1 < k_steps {
                    // Feed un-normed post-layer hidden `d_mtp_h` into next MTP step!
                    refs.runtime.memcpy_d2d_async(
                        active_cur_h_mut,
                        d_mtp_h.as_ptr(),
                        batch * row_bytes,
                        refs.stream,
                    )?;
                }

                refs.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_ids),
                    d_out_ids.as_ptr(),
                    refs.stream,
                )?;
                refs.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_vals),
                    d_out_vals.as_ptr(),
                    refs.stream,
                )?;
            }
            refs.stream.synchronize()?;

            let local_u32: Vec<u32> = h_ids.iter().map(|&id| id.max(0) as u32).collect();
            let winners = refs
                .tp_sync
                .reduce_vocab_argmax_batch(refs.rank, &local_u32, &h_vals);
            for i in 0..batch {
                all_drafts[i].push(winners[i]);
                cur_tokens[i] = winners[i];
                cur_positions[i] = cur_positions[i].saturating_add(1);
            }
            if use_in_graph_advance {
                let winners_i32: Vec<i32> = winners.iter().map(|&t| t as i32).collect();
                unsafe {
                    refs.runtime.memcpy_h2d_async(
                        d_out_ids.as_mut_ptr(),
                        bytemuck::cast_slice(&winners_i32),
                        refs.stream,
                    )?;
                    refs.aot.mtp_advance_draft_step(
                        d_out_ids.as_ptr() as *const i32,
                        self.supergraph.d_draft_tokens_out.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_toks.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_pos.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_kv_lens.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_ring_pos.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_kv_slots.raw_mut_ptr() as *mut i64,
                        self.supergraph.d_seq_slots.as_ptr() as *const i32,
                        d_mtp_h.as_ptr(),
                        active_cur_h_mut,
                        batch as i32,
                        k_steps as i32,
                        step as i32,
                        win as i32,
                        h as i32,
                        refs.stream.raw(),
                    )?;
                }
            }
        }

        if zero_sync_all_steps {
            self.supergraph
                .record_shared_width(batch, k_steps + 1, h);
            if batch <= SPEC_DEVICE_CHAIN_MAX_BATCH {
                let chain_slots: Vec<u32> = norm_slots.iter().map(|&s| s as u32).collect();
                let _ = self.supergraph.device_chain.begin_device_draft(
                    batch,
                    k_steps,
                    &chain_slots,
                    self.supergraph.d_draft_tokens_out.as_ptr() as usize,
                    true,
                );
            }
            let n_draft_elems = batch * k_steps;
            let n_draft_bytes = n_draft_elems * 4;
            unsafe {
                refs.runtime.memcpy_d2h_async(
                    &mut self.supergraph.h_draft_tokens_pin.as_mut_slice()[..n_draft_bytes],
                    self.supergraph.d_draft_tokens_out.as_ptr(),
                    refs.stream,
                )?;
            }
            refs.stream.synchronize()?;
            let draft_i32: &[i32] =
                bytemuck::cast_slice(&self.supergraph.h_draft_tokens_pin.as_slice()[..n_draft_bytes]);
            for i in 0..batch {
                for step in 0..k_steps {
                    all_drafts[i].push(draft_i32[i * k_steps + step].max(0) as u32);
                }
            }
        }

        // Record exact persistent KV cursor (step 0's committed anchor wrote 1 entry at `base_rings[i]`;
        // steps `1..k_steps-1` remain speculative until next verify syncs accepted suffix).
        for i in 0..batch {
            let s = norm_slots[i];
            self.seq_last_base_len[s] = base_lens[i];
            self.seq_last_base_ring[s] = base_rings[i];
            self.seq_kv_lens[s] = (base_lens[i] + 1).min(win);
            self.seq_ring_pos[s] = (base_rings[i] + 1) % win;
            self.seq_has_pending_drafts[s] = true;
            self.seq_last_pos[s] = next_positions[i];
            self.seq_has_pending_seam[s] = false;
        }

        refs.arena.restore(mark);
        Ok(all_drafts)
    }
}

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
mod tests {
    use super::*;
    use sm75_loader::encode_safetensors_bytes;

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

        let muse_mtp_err = MuseSpecDrafterGpu::load_for_config(&cfg_mtp, 0, 1, 0, &rt, None, 56, 4)
            .expect_err("MuseSpecDrafterGpu must reject MTP");
        assert!(muse_mtp_err.to_string().contains("DFlash-2"));

        let cfg_off = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            spec_mode: SpecMode::Off,
            ..Sm75Config::default()
        };
        let off = MuseSpecDrafterGpu::load_for_config(&cfg_off, 0, 1, 0, &rt, None, 56, 4).unwrap();
        assert!(!off.is_active());
    }

    #[test]
    fn dspark_gpu_drafter_loads_synthetic_5l_qwen3_checkpoint_and_calibrates_confidence() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_dspark_gpu_drafter_test_{}",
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
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "num_hidden_layers": 5,
                "hidden_size": {h},
                "num_attention_heads": {q_h},
                "num_key_value_heads": {kv_h},
                "head_dim": {hd},
                "intermediate_size": {inter},
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "dspark_config": {{
                    "block_size": 7,
                    "mask_token_id": 248070,
                    "target_layer_ids": [5, 19, 33, 47, 61],
                    "confidence_head_alpha": 1.0,
                    "markov_rank": 256
                }}
            }}"#
        );
        std::fs::write(tmp_dir.join("config.json"), cfg_json).unwrap();

        let ones_h: Vec<u16> = vec![f32_to_f16_bits_clamped(1.0); h];
        let ones_hd: Vec<u16> = vec![f32_to_f16_bits_clamped(1.0); hd];
        let small_fc: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * (5 * h)];
        let small_q: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); (q_h * hd) * h];
        let small_kv: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); (kv_h * hd) * h];
        let small_o: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * (q_h * hd)];
        let small_mlp_u: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); inter * h];
        let small_mlp_d: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * inter];
        let conf_w: Vec<u16> = vec![f32_to_f16_bits_clamped(0.05); h];

        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        owned.push((
            "fc.weight".to_string(),
            vec![h, 5 * h],
            bytemuck::cast_slice(&small_fc).to_vec(),
        ));
        owned.push((
            "hidden_norm.weight".to_string(),
            vec![h],
            bytemuck::cast_slice(&ones_h).to_vec(),
        ));
        owned.push((
            "model.norm.weight".to_string(),
            vec![h],
            bytemuck::cast_slice(&ones_h).to_vec(),
        ));
        owned.push((
            "confidence_head.weight".to_string(),
            vec![1, h],
            bytemuck::cast_slice(&conf_w).to_vec(),
        ));
        for l in 0..5usize {
            let p = format!("model.layers.{l}.");
            owned.push((
                format!("{p}input_layernorm.weight"),
                vec![h],
                bytemuck::cast_slice(&ones_h).to_vec(),
            ));
            owned.push((
                format!("{p}self_attn.q_proj.weight"),
                vec![q_h * hd, h],
                bytemuck::cast_slice(&small_q).to_vec(),
            ));
            owned.push((
                format!("{p}self_attn.k_proj.weight"),
                vec![kv_h * hd, h],
                bytemuck::cast_slice(&small_kv).to_vec(),
            ));
            owned.push((
                format!("{p}self_attn.v_proj.weight"),
                vec![kv_h * hd, h],
                bytemuck::cast_slice(&small_kv).to_vec(),
            ));
            owned.push((
                format!("{p}self_attn.q_norm.weight"),
                vec![hd],
                bytemuck::cast_slice(&ones_hd).to_vec(),
            ));
            owned.push((
                format!("{p}self_attn.k_norm.weight"),
                vec![hd],
                bytemuck::cast_slice(&ones_hd).to_vec(),
            ));
            owned.push((
                format!("{p}self_attn.o_proj.weight"),
                vec![h, q_h * hd],
                bytemuck::cast_slice(&small_o).to_vec(),
            ));
            owned.push((
                format!("{p}post_attention_layernorm.weight"),
                vec![h],
                bytemuck::cast_slice(&ones_h).to_vec(),
            ));
            owned.push((
                format!("{p}mlp.gate_proj.weight"),
                vec![inter, h],
                bytemuck::cast_slice(&small_mlp_u).to_vec(),
            ));
            owned.push((
                format!("{p}mlp.up_proj.weight"),
                vec![inter, h],
                bytemuck::cast_slice(&small_mlp_u).to_vec(),
            ));
            owned.push((
                format!("{p}mlp.down_proj.weight"),
                vec![h, inter],
                bytemuck::cast_slice(&small_mlp_d).to_vec(),
            ));
        }

        let entries: Vec<(&str, SafeDType, &[usize], &[u8])> = owned
            .iter()
            .map(|(n, s, b)| (n.as_str(), SafeDType::F16, s.as_slice(), b.as_slice()))
            .collect();
        let st_bytes = encode_safetensors_bytes(&entries, None);
        std::fs::write(tmp_dir.join("model.safetensors"), &st_bytes).unwrap();

        let runtime = CudaRuntime::new_mock(2, 16 * 1024 * 1024 * 1024);
        let mut drafter = Qwen38DSparkGpuDrafter::load_with_quant(
            tmp_dir.to_str().unwrap(),
            7,
            7,
            1.0,
            256,
            0,
            2,
            0,
            &runtime,
            4,
            DenseQuantMode::Fp16,
            DEFAULT_INT8_SQNR_MIN_DB,
            false,
            56,
        )
        .unwrap();

        assert_eq!(drafter.num_spec_tokens(), 7);
        assert_eq!(drafter.block_size(), 7);
        assert_eq!(drafter.num_layers(), 5);
        assert_eq!(drafter.hidden_size(), h);
        assert_eq!(drafter.target_layer_ids(), &DSPARK_TARGET_LAYERS);
        assert!(drafter.weights_vram_bytes() > 0);
        assert!(drafter.has_confidence_head());

        let c_hi = drafter.calibrated_confidence(0.92, 0);
        let c_lo = drafter.calibrated_confidence(0.12, 5);
        assert!(c_hi > 0.8 && c_lo < 0.2, "c_hi={c_hi}, c_lo={c_lo}");
        drafter.reset_seq_slot(0);

        let _ = std::fs::remove_dir_all(&tmp_dir);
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

    #[test]
    fn qwen38_nvfp4_use_stream_k_policy_disables_sk_for_large_n() {
        for &m in &[1usize, 8, 16, 31, 32, 64, 69] {
            for &n in &[5120usize, 8704, 17408, 31040, 62080, 248320] {
                assert_eq!(
                    q38_nvfp4_use_stream_k(m, n, true),
                    0,
                    "expected sk=0 for Qwen3.8 NVFP4 shape M={m}, N={n}"
                );
            }
        }
        // Only small-N single-M-tile shapes (`m <= 16 && n <= 512`) may use Stream-K.
        assert_eq!(q38_nvfp4_use_stream_k(1, 512, true), 1);
        assert_eq!(q38_nvfp4_use_stream_k(16, 256, true), 1);
        assert_eq!(q38_nvfp4_use_stream_k(16, 512, false), 0);
        assert_eq!(q38_nvfp4_use_stream_k(17, 512, true), 0);
        assert_eq!(q38_nvfp4_use_stream_k(31, 512, true), 0);
    }

    #[test]
    fn dspark_yarn_rope_cos_sin_matches_hf_qwen3_parameters() {
        let yarn_cfg = DSparkYarnRopeConfig {
            enabled: true,
            factor: 32.0,
            original_max_position_embeddings: 8192,
            beta_fast: 32.0,
            beta_slow: 1.0,
            truncate: true,
            attention_factor: None,
            mscale: None,
            mscale_all_dim: None,
        };
        let table = DSparkYarnRopeTable::from_config(128, 10_000_000.0, &yarn_cfg);
        assert!(table.enabled);
        assert_eq!(table.inv_freq.len(), 64);

        let expected_mscale = 0.1 * 32.0f64.ln() + 1.0;
        assert!(
            (table.attention_factor - expected_mscale).abs() < 1e-12,
            "mscale={} expected={}",
            table.attention_factor,
            expected_mscale
        );
        // High-frequency dim 0 extrapolates (`inv_freq[0] == 1.0`), low-frequency dim 63
        // interpolates by `factor = 32.0`.
        assert!((table.inv_freq[0] - 1.0).abs() < 1e-12);
        let expected_last = 1.0 / (32.0 * 10_000_000.0f64.powf(126.0 / 128.0));
        assert!(
            (table.inv_freq[63] - expected_last).abs() / expected_last < 1e-12,
            "inv_freq[63]={} expected={}",
            table.inv_freq[63],
            expected_last
        );

        let cs = table.build_cos_sin_for_positions(&[0, 31, 8192, 16384]);
        assert_eq!(cs.len(), 4 * 128);
        // At `pos = 0`, `mscale` scales cos even when `pos < 8192` (`cos == mscale`, `sin == 0`).
        for j in 0..64 {
            assert!((cs[2 * j] - expected_mscale as f32).abs() < 1e-5);
            assert!(cs[2 * j + 1].abs() < 1e-6);
        }
        // At `pos = 31`, verify norm `cos^2 + sin^2 == mscale^2` for all rotary pairs.
        let m2 = (expected_mscale * expected_mscale) as f32;
        for j in 0..64 {
            let c = cs[128 + 2 * j];
            let s = cs[128 + 2 * j + 1];
            assert!((c * c + s * s - m2).abs() < 1e-4);
        }
    }

    #[test]
    fn dspark_block7_inputs_vanilla_markov_and_synthetic_load() {
        // 1. Official `block_size = 7`: input `[anchor, MASK * 6]` at `[31..38]`, rows `0..7`.
        let (toks, pos) = build_dspark_draft_block_inputs(42, DFLASH2_QWEN38_MASK_TOKEN_ID, 31, 7);
        assert_eq!(toks.len(), 7);
        assert_eq!(pos, vec![31, 32, 33, 34, 35, 36, 37]);
        assert_eq!(toks[0], 42);
        for &t in &toks[1..] {
            assert_eq!(t, DFLASH2_QWEN38_MASK_TOKEN_ID as i32);
        }

        // 2. Sequential `VanillaMarkov`: `logits[j] = base_logits[j] + w2 @ w1[prev_tok]`.
        let vocab = 8usize;
        let rank = 4usize;
        let k_draft = 7usize;
        let base_logits = vec![0.0f32; k_draft * vocab];
        let mut w1 = vec![0.0f32; vocab * rank];
        let mut w2 = vec![0.0f32; vocab * rank];
        // Map token `t` -> next token `(t + 1) % vocab` via one-hot cyclic basis on first 4 dims
        // plus unique dot products so `0 -> 1 -> 2 -> 3 -> 0 -> 1 -> 2 -> 3`.
        for t in 0..4 {
            w1[t * rank + t] = 2.0;
            let next_t = (t + 1) % 4;
            w2[next_t * rank + t] = 2.0;
        }
        let drafted_from_0 =
            apply_vanilla_markov_sequence_f32(&base_logits, &w1, &w2, vocab, rank, k_draft, 0);
        assert_eq!(drafted_from_0, vec![1, 2, 3, 0, 1, 2, 3]);
        let drafted_from_2 =
            apply_vanilla_markov_sequence_f32(&base_logits, &w1, &w2, vocab, rank, k_draft, 2);
        assert_eq!(drafted_from_2, vec![3, 0, 1, 2, 3, 0, 1]);

        // 3. Synthetic 5L DSpark checkpoint with YaRN `rope_parameters` + `markov_head` on TP2.
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_dspark_yarn_markov_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let h = 128usize;
        let q_h = 4usize;
        let kv_h = 2usize;
        let hd = 64usize;
        let inter = 256usize;
        let mk_vocab = 64usize;
        let mk_rank = 16usize;
        let cfg_json = format!(
            r#"{{
                "model_type": "qwen3",
                "num_hidden_layers": 5,
                "hidden_size": {h},
                "num_attention_heads": {q_h},
                "num_key_value_heads": {kv_h},
                "head_dim": {hd},
                "intermediate_size": {inter},
                "rms_norm_eps": 1e-6,
                "rope_parameters": {{
                    "rope_type": "yarn",
                    "rope_theta": 10000000.0,
                    "factor": 32.0,
                    "original_max_position_embeddings": 8192,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0
                }},
                "dflash_config": {{
                    "block_size": 7,
                    "mask_token_id": 248070,
                    "target_layer_ids": [5, 19, 33, 47, 61]
                }}
            }}"#
        );
        std::fs::write(tmp_dir.join("config.json"), cfg_json).unwrap();

        let ones_h: Vec<u16> = vec![f32_to_f16_bits_clamped(1.0); h];
        let ones_hd: Vec<u16> = vec![f32_to_f16_bits_clamped(1.0); hd];
        let small_fc: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * (5 * h)];
        let small_q: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); (q_h * hd) * h];
        let small_kv: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); (kv_h * hd) * h];
        let small_o: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * (q_h * hd)];
        let small_mlp_u: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); inter * h];
        let small_mlp_d: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * inter];
        let small_mk: Vec<u16> = vec![f32_to_f16_bits_clamped(0.02); mk_vocab * mk_rank];

        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
            ("fc.weight".to_string(), vec![h, 5 * h], bytemuck::cast_slice(&small_fc).to_vec()),
            ("hidden_norm.weight".to_string(), vec![h], bytemuck::cast_slice(&ones_h).to_vec()),
            ("model.norm.weight".to_string(), vec![h], bytemuck::cast_slice(&ones_h).to_vec()),
            (
                "markov_head.markov_w1.weight".to_string(),
                vec![mk_vocab, mk_rank],
                bytemuck::cast_slice(&small_mk).to_vec(),
            ),
            (
                "markov_head.markov_w2.weight".to_string(),
                vec![mk_vocab, mk_rank],
                bytemuck::cast_slice(&small_mk).to_vec(),
            ),
        ];
        for l in 0..5usize {
            let p = format!("model.layers.{l}.");
            owned.push((format!("{p}input_layernorm.weight"), vec![h], bytemuck::cast_slice(&ones_h).to_vec()));
            owned.push((format!("{p}self_attn.q_proj.weight"), vec![q_h * hd, h], bytemuck::cast_slice(&small_q).to_vec()));
            owned.push((format!("{p}self_attn.k_proj.weight"), vec![kv_h * hd, h], bytemuck::cast_slice(&small_kv).to_vec()));
            owned.push((format!("{p}self_attn.v_proj.weight"), vec![kv_h * hd, h], bytemuck::cast_slice(&small_kv).to_vec()));
            owned.push((format!("{p}self_attn.q_norm.weight"), vec![hd], bytemuck::cast_slice(&ones_hd).to_vec()));
            owned.push((format!("{p}self_attn.k_norm.weight"), vec![hd], bytemuck::cast_slice(&ones_hd).to_vec()));
            owned.push((format!("{p}self_attn.o_proj.weight"), vec![h, q_h * hd], bytemuck::cast_slice(&small_o).to_vec()));
            owned.push((format!("{p}post_attention_layernorm.weight"), vec![h], bytemuck::cast_slice(&ones_h).to_vec()));
            owned.push((format!("{p}mlp.gate_proj.weight"), vec![inter, h], bytemuck::cast_slice(&small_mlp_u).to_vec()));
            owned.push((format!("{p}mlp.up_proj.weight"), vec![inter, h], bytemuck::cast_slice(&small_mlp_u).to_vec()));
            owned.push((format!("{p}mlp.down_proj.weight"), vec![h, inter], bytemuck::cast_slice(&small_mlp_d).to_vec()));
        }
        let entries: Vec<(&str, SafeDType, &[usize], &[u8])> = owned
            .iter()
            .map(|(n, s, b)| (n.as_str(), SafeDType::F16, s.as_slice(), b.as_slice()))
            .collect();
        std::fs::write(
            tmp_dir.join("model.safetensors"),
            encode_safetensors_bytes(&entries, None),
        )
        .unwrap();

        let runtime = CudaRuntime::new_mock(2, 16 * 1024 * 1024 * 1024);
        let drafter = Qwen38DSparkGpuDrafter::load_with_quant(
            tmp_dir.to_str().unwrap(),
            7,
            7,
            1.0,
            256,
            1,
            2,
            0,
            &runtime,
            4,
            DenseQuantMode::Fp16,
            DEFAULT_INT8_SQNR_MIN_DB,
            false,
            56,
        )
        .unwrap();

        assert!(drafter.yarn_enabled());
        assert!(drafter.has_markov_head());
        assert!(!drafter.draft_config().add_unit_offset);
        assert_eq!(drafter.draft_config().rope_theta, 10_000_000.0);
        assert_eq!(
            drafter.ctx_window_tokens(),
            (drafter.pages_per_seq - 1) * DSPARK_PAGE_SIZE
        );
        let mk = drafter.markov_head.as_ref().unwrap();
        assert_eq!(mk.vocab_size, mk_vocab);
        assert_eq!(mk.vocab_local, mk_vocab / 2);
        assert_eq!(mk.rank_dim, mk_rank);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn dspark_single_ingestion_and_ctx_chunk_tail_skip_math() {
        assert_eq!(DSPARK_CTX_CHUNK, 512);
        let ctx_win = 127 * DSPARK_PAGE_SIZE; // 2032 context tokens (+ 16-slot draft scratch page)

        // Single-chunk short prompt (`M = 31`): ingested ONCE -> `seq_kv_len = 31` (NOT 62!).
        let (skip, keep, len) = compute_dspark_ring_ingest_slice(0, 31, ctx_win);
        assert_eq!((skip, keep, len), (0, 31, 31));

        // 512 prompt fits in exactly 1 `DSPARK_CTX_CHUNK` chunk with 0 skipped tokens.
        let (skip, keep, len) = compute_dspark_ring_ingest_slice(0, 512, ctx_win);
        assert_eq!((skip, keep, len), (0, 512, 512));
        assert_eq!(keep.div_ceil(DSPARK_CTX_CHUNK), 1);

        // 4096 prompt skips the 2064 overwritten head tokens and processes 2032 tokens in 4 chunks.
        let (skip, keep, len) = compute_dspark_ring_ingest_slice(0, 4096, ctx_win);
        assert_eq!((skip, keep, len), (2064, 2032, 2032));
        assert_eq!(keep.div_ceil(DSPARK_CTX_CHUNK), 4);

        // 16384 prompt split into two 8192 prefill chunks + decode verify of 5 committed tokens:
        let (s1, k1, l1) = compute_dspark_ring_ingest_slice(0, 8192, ctx_win);
        assert_eq!((s1, k1, l1), (6160, 2032, 2032));
        let (s2, k2, l2) = compute_dspark_ring_ingest_slice(l1, 8192, ctx_win);
        assert_eq!((s2, k2, l2), (6160, 2032, 2032));
        let (s3, k3, l3) = compute_dspark_ring_ingest_slice(l2, 5, ctx_win);
        assert_eq!((s3, k3, l3), (0, 5, 2032));
    }

    #[test]
    fn mtp_prefill_offset_successor_ring_advance_and_seam_math() {
        let win = 2048usize;
        // Chunk 0 of 10 tokens (0..10): 9 interior pairs (h_0,t_1)..(h_8,t_9), h_9 cached as seam.
        assert_eq!(compute_mtp_prefill_ring_advance(0, 0, 10, false, win), (0, 9, 9, 9));
        // Chunk 1 of 6 tokens (10..16) with active seam: 1 seam pair (h_9,t_10) + 5 interior = 6 pairs.
        assert_eq!(compute_mtp_prefill_ring_advance(9, 9, 6, true, win), (0, 6, 15, 15));
        // 1-token final chunk with active seam: 1 seam pair ingested.
        assert_eq!(compute_mtp_prefill_ring_advance(15, 15, 1, true, win), (0, 1, 16, 16));
        // Long prompt chunk exceeding ring window (`4097` tokens -> `4096` pairs): skip 2048 head pairs!
        assert_eq!(
            compute_mtp_prefill_ring_advance(0, 0, 4097, false, win),
            (2048, 2048, 2048, 0)
        );
        // Subsequent 5-token chunk wraps cleanly around ring_pos without pinning to `win - 1`.
        assert_eq!(
            compute_mtp_prefill_ring_advance(2048, 2046, 5, true, win),
            (0, 5, 2048, 3)
        );
    }

    #[test]
    fn target_workspace_shares_single_scratch_across_all_verify_widths_and_batches() {
        let rt = CudaRuntime::new_mock(4, 16 * 1024 * 1024 * 1024);
        let mut ws = TargetWorkspace::new(&rt, SPEC_DEVICE_CHAIN_MAX_BATCH, 16, 2048, 62080, 4)
            .unwrap();
        let baseline_bytes = ws.shared_scratch_bytes();
        assert!(baseline_bytes > 0);
        assert!(ws.peer_gather_cap_elems() > 0);
        assert!(!ws.peer_gather_ptr().is_null());

        let hidden_addr = ws.hidden_ptr() as usize;
        let logits_addr = ws.logits_ptr() as usize;
        let peer_addr = ws.peer_gather_ptr() as usize;

        // Register EVERY `(B, W)` bucket for `B in 1..=4` and `W in [1, 2, 3, 5, 8, 16]`:
        // total scratch VRAM MUST remain strictly constant (0 per-width duplicate allocations!).
        for b in 1..=SPEC_DEVICE_CHAIN_MAX_BATCH {
            for &w in &SPEC_SHARED_VERIFY_WIDTHS {
                assert!(ws.supports_width(b, w));
                let rec = ws.acquire_or_insert_record(b, w).unwrap();
                assert_eq!(rec.batch_size, b);
                assert_eq!(rec.verify_width, w);
                assert_eq!(rec.total_tokens, b * w);
                assert!(ws.mark_record_warmed_up(b, w));
                assert!(ws.mark_record_captured(b, w));
                assert_eq!(ws.record_replay(b, w), Some(1));
                assert_eq!(ws.shared_scratch_bytes(), baseline_bytes);
                assert_eq!(ws.hidden_ptr() as usize, hidden_addr);
                assert_eq!(ws.logits_ptr() as usize, logits_addr);
                assert_eq!(ws.peer_gather_ptr() as usize, peer_addr);
            }
        }
        assert_eq!(
            ws.record_count(),
            SPEC_DEVICE_CHAIN_MAX_BATCH * SPEC_SHARED_VERIFY_WIDTHS.len()
        );
        // Out-of-bounds batch/width rejected cleanly without modifying records or scratch.
        assert!(ws.acquire_or_insert_record(5, 8).is_err());
        assert!(ws.acquire_or_insert_record(1, 17).is_err());

        // Invalidation clears records and increments bindings_generation without reallocating.
        let gen0 = ws.bindings_generation();
        ws.invalidate_records();
        assert_eq!(ws.record_count(), 0);
        assert_eq!(ws.bindings_generation(), gen0 + 1);
        assert_eq!(ws.shared_scratch_bytes(), baseline_bytes);
    }

    #[test]
    fn device_chain_verify_state_transitions_for_b1_to_b4_and_mismatch_fallback() {
        let mut st = DeviceChainVerifyState::default();
        assert_eq!(st.max_batch(), 4);
        assert_eq!(st.phase(), DeviceChainPhase::Idle);
        assert!(DeviceChainVerifyState::is_eligible(1, 8, true));
        assert!(DeviceChainVerifyState::is_eligible(4, 16, true));
        assert!(!DeviceChainVerifyState::is_eligible(5, 8, true));
        assert!(!DeviceChainVerifyState::is_eligible(4, 8, false));

        // B=4 DFlash2-7 / Muse DFlash-2 happy path: DraftReadyOnDevice -> VerifyQueued -> Idle.
        let slots = [0u32, 1, 2, 3];
        let spec = st
            .begin_device_draft(4, 7, &slots, 0x1000_0000, true)
            .unwrap();
        assert_eq!(spec.batch_size, 4);
        assert_eq!(spec.draft_width, 7);
        assert_eq!(spec.verify_width, 8);
        assert_eq!(st.phase(), DeviceChainPhase::DraftReadyOnDevice);
        assert_eq!(st.last_device_draft_tokens_ptr(), (0x1000_0000 as *const i32, 4, 7));

        assert!(st.chain_to_verify(4, 8, &slots));
        assert_eq!(st.phase(), DeviceChainPhase::VerifyQueued);
        st.finish_verify_cycle(2);
        assert_eq!(st.phase(), DeviceChainPhase::Idle);
        assert_eq!(st.chained_steps_total(), 1);
        assert_eq!(st.host_syncs_avoided_total(), 3);
        assert_eq!(st.fallback_steps_total(), 0);

        // Width or slot mismatch safely drops back to Idle and increments fallback counter.
        let _ = st
            .begin_device_draft(3, 3, &[2, 4, 6], 0x2000_0000, true)
            .unwrap();
        assert!(!st.chain_to_verify(3, 8, &[2, 4, 6]));
        assert_eq!(st.phase(), DeviceChainPhase::Idle);
        assert_eq!(st.fallback_steps_total(), 1);

        // B > 4 rejected cleanly.
        assert!(st
            .begin_device_draft(5, 3, &[0, 1, 2, 3, 4], 0x3000_0000, true)
            .is_err());
        assert_eq!(st.fallback_steps_total(), 2);
    }

    #[test]
    fn wave3_peer_sum_allreduce_allows_graph_capture_and_preserves_per_tok_fast_ar() {
        let cap = 4 * 256 * 3328;
        let max_elems = 1_048_576;

        // Inside CUDA Graph capture, large non-per-tok payloads (Muse `16x3328 = 53K`,
        // `64x3328 = 213K`, Qwen4 `72x2048 = 147K`) safely use UVA `p2p_allgather_fp16` +
        // 16B `sm75_dflash_sum_peer_fp16` when `peers_initialized`.
        assert!(spec_prefer_peer_sum_allreduce(
            true, 16, 3328, 4, true, cap, true, max_elems, true, max_elems,
        ));
        assert!(spec_prefer_peer_sum_allreduce(
            true, 64, 3328, 4, true, cap, true, max_elems, false, 0,
        ));
        assert!(spec_prefer_peer_sum_allreduce(
            true, 72, 2048, 4, true, cap, true, max_elems, true, max_elems,
        ));
        // Never attempt DMA-only peer-sum during graph capture when UVA peers are uninitialized.
        assert!(!spec_prefer_peer_sum_allreduce(
            true, 16, 3328, 4, true, cap, false, max_elems, true, max_elems,
        ));
        // Outside graph capture, DMA-only fallback remains eligible.
        assert!(spec_prefer_peer_sum_allreduce(
            false, 16, 3328, 4, true, cap, false, max_elems, true, max_elems,
        ));
        // Preserve 1-launch per-token P2P AR fast path for Qwen4 `H=2048, T <= 64` (e.g. `32x2048=65K`).
        assert!(!spec_prefer_peer_sum_allreduce(
            true, 32, 2048, 4, true, cap, true, max_elems, true, max_elems,
        ));
        assert!(!spec_prefer_peer_sum_allreduce(
            false, 64, 2048, 4, true, cap, true, max_elems, true, max_elems,
        ));
        // Respect <= 32_768 threshold, scratch capacity, and AOT symbol availability.
        assert!(!spec_prefer_peer_sum_allreduce(
            true, 8, 3328, 4, true, cap, true, max_elems, true, max_elems,
        ));
        assert!(!spec_prefer_peer_sum_allreduce(
            true, 16, 3328, 4, true, 1024, true, max_elems, true, max_elems,
        ));
        assert!(!spec_prefer_peer_sum_allreduce(
            true, 16, 3328, 4, false, cap, true, max_elems, true, max_elems,
        ));
    }
}
