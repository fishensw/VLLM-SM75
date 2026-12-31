//! Shared GPU speculative decoding workspace, device-chained verify state machine,
//! speculative P2P AllReduce / embedding helpers, shared target LM head projection,
//! dynamic SM count querying (`query_device_sm_count`), and `.sm75pack` dense weight helpers.

use crate::common::gemm::{dispatch_w8a8_int8_weight, q38_nvfp4_use_stream_k};
use crate::common::weights::{
    CublasLtInt8PerChannel, DenseLinearWeight, Int8FlatWeight, SharedLmHeadInt8,
    CUBLASLT_INT8_PER_CH_SQNR_MIN_DB,
};
use crate::context::{transposed_tc_int8_min_m, P2pAllReduceWorkspace, TpSyncState};
use sm75_aot_sys::{
    Sm75AotLibrary, Sm75HummingGemmArgs, Sm75HummingGemmKind, Sm75HummingWeightDType,
    SM75_ERR_UNSUPPORTED,
};
use sm75_core::{LmHeadQuantMode, Result, Sm75Config, Sm75Error};
use sm75_cuda::{
    is_thread_local_capture_active, CublasHandle, CudaRuntime, CudaStream, DeviceBuffer, NcclComm,
    StaticArena, ThreadLocalCudaGraph,
};
use sm75_loader::{
    AsyncPackWriter, LayerPrecision, LoadedGpuTensor, PackEntryMeta, SafeDType, INT8_GROUP_SIZE,
};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

/// Query the live SM (`multi_processor_count`) of `device_id` via `CudaRuntime::query_device_props`.
/// Eliminates hardcoded `56` SM assumptions across T4 (40 SM), T10 (56 SM), RTX 2080 Ti (68 SM), etc.
#[inline]
pub fn query_device_sm_count(runtime: &CudaRuntime, device_id: i32) -> u32 {
    runtime
        .query_device_props(device_id)
        .map(|props| props.multi_processor_count.max(1))
        .unwrap_or(1)
}

/// Resolve an explicit `num_sms` argument: when `0`, query the real SM count from `runtime`.
#[inline]
pub fn resolve_device_sm_count(runtime: &CudaRuntime, device_id: i32, num_sms: u32) -> u32 {
    if num_sms == 0 {
        query_device_sm_count(runtime, device_id)
    } else {
        num_sms
    }
}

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
    pub lm_head_int8: Option<SharedLmHeadInt8>,
    pub vocab_size: u32,
    pub arena: &'a mut StaticArena,
}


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

    if let Some(p2p) = refs
        .p2p_buffers
        .filter(|p| p.peers_initialized && p.max_elems >= hidden_size)
    {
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
pub(crate) unsafe fn spec_linear_f16_nt(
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
pub(crate) unsafe fn spec_dispatch_dense_linear(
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



/// Project hidden states `[num_rows, hidden_size]` through the target model's shared vocab-sharded
/// `lm_head` (FP16, INT8 W8A16/W8A8, or NVFP4) into `out_logits [num_rows, vocab_local]` FP16.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn project_shared_lm_head(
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


#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct PackedDenseWeightMeta {
    kind: String, // "fp16" | "int8_w8a8" | "int8_w8a16"
    n: usize,
    k: usize,
    bs_is_humming: bool,
    #[serde(default)]
    has_per_ch: bool,
}

pub(crate) fn spec_pack_write_buf_f16(
    writer: &mut AsyncPackWriter,
    key: &str,
    buf: &DeviceBuffer,
) -> Result<()> {
    let mut host = vec![0u8; buf.len()];
    buf.copy_to_host(&mut host)?;
    let elems = host.len() / 2;
    writer.write_fp16_bytes_owned(key, vec![elems], host)
}

pub(crate) fn spec_pack_write_dense(
    writer: &mut AsyncPackWriter,
    kinds: &mut HashMap<String, PackedDenseWeightMeta>,
    key: &str,
    w: &DenseLinearWeight,
) -> Result<()> {
    match w {
        DenseLinearWeight::Fp16(buf) => {
            kinds.insert(
                key.to_string(),
                PackedDenseWeightMeta {
                    kind: "fp16".to_string(),
                    n: 0,
                    k: 0,
                    bs_is_humming: false,
                    has_per_ch: false,
                },
            );
            spec_pack_write_buf_f16(writer, key, buf)
        }
        DenseLinearWeight::Int8W8A8(flat) | DenseLinearWeight::Int8W8A16(flat) => {
            let kind_str = if matches!(w, DenseLinearWeight::Int8W8A8(_)) {
                "int8_w8a8"
            } else {
                "int8_w8a16"
            };
            let has_per_ch = flat.cublaslt_per_ch.is_some();
            kinds.insert(
                key.to_string(),
                PackedDenseWeightMeta {
                    kind: kind_str.to_string(),
                    n: flat.n,
                    k: flat.k,
                    bs_is_humming: flat.bs_is_humming_layout,
                    has_per_ch,
                },
            );
            let mut q_i8 = vec![0i8; flat.qweight_flat.len()];
            let mut s_f32 = vec![0f32; flat.w_scale.len() / 4];
            flat.qweight_flat
                .copy_to_host(bytemuck::cast_slice_mut(&mut q_i8))?;
            flat.w_scale
                .copy_to_host(bytemuck::cast_slice_mut(&mut s_f32))?;
            writer.write_int8_raw(
                key,
                &q_i8,
                &s_f32,
                flat.n,
                flat.k,
                None,
                flat.bs_is_humming_layout,
                u32::from(matches!(w, DenseLinearWeight::Int8W8A16(_))),
                Vec::new(),
            )?;
            if let Some(ref pc) = flat.cublaslt_per_ch {
                let mut q_rm = vec![0u8; pc.qweight_rowmajor.len()];
                pc.qweight_rowmajor.copy_to_host(&mut q_rm)?;
                let q_len = q_rm.len();
                writer.write_owned_tensor(
                    format!("{key}.per_ch_q"),
                    SafeDType::U8,
                    vec![q_len],
                    LayerPrecision::Fp8,
                    false,
                    PackEntryMeta {
                        bs_is_humming_layout: false,
                        scale2: None,
                        sqnr_fallback_flags: 0,
                        failed_experts: Vec::new(),
                        quant_kind: "int8_pc_rm".to_string(),
                    },
                    q_rm,
                )?;
                let mut s_ch = vec![0u8; pc.w_scale_ch.len()];
                pc.w_scale_ch.copy_to_host(&mut s_ch)?;
                let s_elems = s_ch.len() / 4;
                writer.write_owned_tensor(
                    format!("{key}.per_ch_s"),
                    SafeDType::F32,
                    vec![s_elems],
                    LayerPrecision::Fp32,
                    false,
                    PackEntryMeta {
                        bs_is_humming_layout: false,
                        scale2: None,
                        sqnr_fallback_flags: 0,
                        failed_experts: Vec::new(),
                        quant_kind: "int8_pc_s".to_string(),
                    },
                    s_ch,
                )?;
            }
            Ok(())
        }
    }
}

pub(crate) fn spec_pack_has_dense(
    gpu_map: &HashMap<String, LoadedGpuTensor>,
    kinds: &HashMap<String, PackedDenseWeightMeta>,
    key: &str,
) -> bool {
    let Some(m) = kinds.get(key) else {
        return false;
    };
    match m.kind.as_str() {
        "fp16" => gpu_map.contains_key(key),
        "int8_w8a8" | "int8_w8a16" => {
            let base_ok = gpu_map.contains_key(&format!("{key}.qweight_flat"))
                && gpu_map.contains_key(&format!("{key}.w_scale"));
            if !base_ok {
                return false;
            }
            if m.has_per_ch {
                gpu_map.contains_key(&format!("{key}.per_ch_q"))
                    && gpu_map.contains_key(&format!("{key}.per_ch_s"))
            } else {
                true
            }
        }
        _ => false,
    }
}

pub(crate) fn spec_pack_take_buf(
    gpu_map: &mut HashMap<String, LoadedGpuTensor>,
    key: &str,
) -> Result<DeviceBuffer> {
    gpu_map
        .remove(key)
        .map(|t| t.buffer)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing spec tensor '{key}'")))
}

pub(crate) fn spec_pack_take_dense(
    gpu_map: &mut HashMap<String, LoadedGpuTensor>,
    kinds: &HashMap<String, PackedDenseWeightMeta>,
    key: &str,
    has_humming_int8: bool,
) -> Result<DenseLinearWeight> {
    let m = kinds
        .get(key)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing spec dense kind '{key}'")))?;
    match m.kind.as_str() {
        "fp16" => Ok(DenseLinearWeight::Fp16(spec_pack_take_buf(gpu_map, key)?)),
        "int8_w8a8" | "int8_w8a16" => {
            let qweight_flat = spec_pack_take_buf(gpu_map, &format!("{key}.qweight_flat"))?;
            let w_scale = spec_pack_take_buf(gpu_map, &format!("{key}.w_scale"))?;
            let cublaslt_per_ch = if m.has_per_ch {
                Some(CublasLtInt8PerChannel {
                    qweight_rowmajor: spec_pack_take_buf(gpu_map, &format!("{key}.per_ch_q"))?,
                    w_scale_ch: spec_pack_take_buf(gpu_map, &format!("{key}.per_ch_s"))?,
                    sqnr_db: CUBLASLT_INT8_PER_CH_SQNR_MIN_DB,
                })
            } else {
                None
            };
            let flat = Arc::new(Int8FlatWeight {
                qweight_flat,
                w_scale,
                n: m.n,
                k: m.k,
                bs_is_humming_layout: m.bs_is_humming,
                humming_supported: AtomicBool::new(has_humming_int8 && m.bs_is_humming),
                humming_sk_supported: AtomicBool::new(
                    has_humming_int8 && m.bs_is_humming && m.n <= 512 && m.k >= 2048,
                ),
                cublaslt_per_ch,
            });
            if m.kind == "int8_w8a16" {
                Ok(DenseLinearWeight::Int8W8A16(flat))
            } else {
                Ok(DenseLinearWeight::Int8W8A8(flat))
            }
        }
        other => Err(Sm75Error::Loader(format!(
            "unsupported spec dense kind '{other}' for '{key}'"
        ))),
    }
}

/// Parsed YaRN RoPE scaling parameters (`rope_parameters` / `rope_scaling`) for `DSpark-7`.

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn query_device_sm_count_uses_runtime_props_not_hardcoded_56() {
        let rt = CudaRuntime::new_mock(1, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        let expected = rt.query_device_props(0).unwrap().multi_processor_count;
        assert_eq!(query_device_sm_count(&rt, 0), expected);
        assert_eq!(resolve_device_sm_count(&rt, 0, 0), expected);
        assert_eq!(resolve_device_sm_count(&rt, 0, 68), 68);
    }
}
