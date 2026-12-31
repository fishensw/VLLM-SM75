//! Centralized multi-GPU collective transport primitives shared across Qwen4, Qwen3.8, and Muse:
//!
//! - Single authoritative [`init_c202_aot_symbols`] / `init_c202_aot_symbols_from_path` (fixing
//!   Drift D11 so Qwen3.8 and Muse initialize C-202 AOT symbols identically to Qwen4).
//! - Unified [`PrefillAr2MbBackend`] supporting `world_size in {2, 4, 8}` across
//!   `DirectP2pButterfly`, `HierP2pHostPinned`, and `HostPinnedAsyncCoarse` via Wave 0's
//!   `select_prefill_fp16_ar_route_v3` / `should_enable_c202_prefill_ar_v3` (fixing Drift D5).
//! - Unified [`UnifiedDcpStage`] supporting `dcp in {2, 4}` via Wave 0's `Dcp2PeerCeStage`,
//!   legacy `Dcp2Fp16Stage`, and `HostPinnedDcpState`.
//! - Unified TP AllReduce / ReduceScatter / AllGather dispatch strictly preserving ZERO NCCL
//!   inside CUDA Graph capture.

use crate::context::{P2pScratchBuffers, TpSyncState};
use sm75_aot_sys::Sm75AotLibrary;
use sm75_core::{Result, Sm75Error};
use sm75_cuda::p2p::{
    bind_current_thread_to_numa_node, dcp2_pair_lse_fp16_gated_cpu_ref, fast_event_sync_event,
    has_c202_aot_symbols, has_cuda_memcpy_peer_async, has_intra_pair_p2p,
    has_pcie_switch_full_mesh, has_pcie_switch_pairs, init_c202_aot_symbols_from_path,
    probe_best_prefill_ar_route, query_device_numa_node, select_prefill_ar_route_auto,
    select_prefill_fp16_ar_route_v3, should_enable_c202_prefill_ar_v3, AbortableBarrier,
    AsyncCoarseAr2MbTicket, AsyncCoarseAr2MbWorker, CoarseSp4CommTicket, Dcp2PeerCeStage,
    DirectP2pButterflyArState, DirectP2pButterflyTicket, HierPairP2pHostPinnedState,
    HierPairP2pTicket, HighPriorityCudaStream, HostPinnedAllReduceState, P2pDmaMode,
    P2pTopologyMatrix, PrefillArRoute, PrefillArRoutePolicy, PrefillCollectiveRoute,
};
use sm75_cuda::{
    is_thread_local_capture_active, CudaEvent, CudaRuntime, CudaStream, DeviceBuffer, NcclComm,
    PinnedBuffer,
};
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub use sm75_cuda::p2p::{
    has_c202_aot_symbols as c202_aot_symbols_loaded, has_p2p_int8_ar_aot_symbols,
    init_c202_aot_symbols_from_path as init_c202_aot_symbols_path, int8_ar_packed_bytes,
    select_prefill_ar_route_auto as choose_prefill_ar_route_auto,
    select_prefill_fp16_ar_route_v3 as choose_prefill_fp16_ar_route_v3,
    select_unified_prefill_ar_route, should_enable_c202_prefill_ar_v3 as c202_prefill_ar_enabled_v3,
    should_enable_unified_prefill_ar, AbortableBarrier as CollectiveAbortableBarrier,
    Dcp2PeerCeHeadSplitTicket, Dcp2PeerCeStage as PeerCeDcpStage,
    DirectP2pButterflyArState as ButterflyP2pArState,
    HierPairP2pHostPinnedState as HierPairP2pArState, HostPinnedAsyncArEngine,
    HostPinnedAsyncArTicket, HostPinnedChunkPolicy, P2pDmaMode as PrefillP2pDmaMode,
    PrefillArRoute as C202PrefillArRoute, PrefillCollectiveRoute as PrefillFp16CollectiveRoute,
    HOST_PINNED_ASYNC_AR_DEFAULT_CHUNK_BYTES, HOST_PINNED_ASYNC_AR_MAX_CHUNKS,
    HOST_PINNED_ASYNC_AR_SLOTS, INT8_AR_GROUP_BYTES, INT8_AR_MAX_PASS_ELEMS, INT8_AR_RING_SLOTS,
    INT8_AR_RING_SLOT_MAX_ELEMS, PREFILL_INT8_AR_MIN_ELEMS,
};

/// Initialize the C-202/C-402 AOT collective symbols from the loaded `Sm75AotLibrary` path.
/// MUST be invoked once during runner initialization for Qwen4, Qwen3.8, AND Muse so
/// `DirectP2pButterflyArState`, `HierPairP2pHostPinnedState`, and `Dcp2PeerCeStage` resolve
/// `sm75_p2p_pair_reduce_fp16`, `sm75_p2p_pair_copy_fp16`, and `sm75_dcp2_pair_p2p_lse_fp16_gated`.
#[inline]
pub fn init_c202_aot_symbols(aot: &Sm75AotLibrary) -> bool {
    init_c202_aot_symbols_from_path(aot.loaded_path())
}

/// Dedicated lossless FP16 Prefill P2P AllReduce state (Contract C-002 P0-1).
/// Strictly isolated from Decode CUDA Graph `P2pScratchBuffers` and strictly lossless FP16.
pub struct PrefillP2pState {
    pub ar_buf: DeviceBuffer,
    pub ar_scratch: DeviceBuffer,
    pub peer_ptrs_host: Vec<*mut c_void>,
    pub cap_elems: usize,
    pub route: PrefillCollectiveRoute,
    /// True iff startup BAR1 `sm75_p2p_sm_uva_canary` passed on full-mesh switch P2P so
    /// lossless `p2p_push_reducescatter4_fp16` / `p2p_push_allgather4_fp16` can run for SP4-HC.
    pub push_sp4_ok: bool,
    pub push_sig: Option<DeviceBuffer>,
    pub push_peer_sigs_host: Vec<*mut u32>,
    pub push_step_seq: AtomicU32,
}

unsafe impl Send for PrefillP2pState {}
unsafe impl Sync for PrefillP2pState {}

impl PrefillP2pState {
    /// Returns `true` when BAR1-canary-verified lossless TP4 SP4 push collectives
    /// (`sm75_p2p_push_reducescatter4_fp16` / `sm75_p2p_push_allgather4_fp16`) can service
    /// `shard_elems * world_size` FP16 elements.
    #[inline]
    pub fn can_push_sp4(
        &self,
        aot: &Sm75AotLibrary,
        world_size: usize,
        shard_elems: usize,
    ) -> bool {
        let Some(total_elems) = shard_elems.checked_mul(world_size) else {
            return false;
        };
        self.push_sp4_ok
            && world_size == 4
            && total_elems <= self.cap_elems
            && self.push_sig.is_some()
            && aot.has_p2p_push_sp4()
    }

    /// Execute BAR1-canary-verified lossless TP4 FP16 ReduceScatter Sum
    /// (`[world_size * shard_elems] -> [shard_elems]`).
    ///
    /// # Safety
    /// Device pointers must be valid for `world_size * shard_elems` / `shard_elems` FP16 elements
    /// on `rank`'s GPU.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_push_reducescatter4_fp16(
        &self,
        aot: &Sm75AotLibrary,
        rank: usize,
        world_size: usize,
        send_ptr: *const c_void,
        recv_ptr: *mut c_void,
        shard_elems: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        let total_elems = shard_elems.checked_mul(world_size).ok_or_else(|| {
            Sm75Error::InvalidConfig("p2p_push_reducescatter4_fp16 element overflow".into())
        })?;
        if !self.push_sp4_ok || world_size != 4 || total_elems > self.cap_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "PrefillP2pState::p2p_push_reducescatter4_fp16 unavailable \
                 (push_sp4_ok={}, world_size={world_size}, total_elems={total_elems}, cap={})",
                self.push_sp4_ok, self.cap_elems
            )));
        }
        let sig = self
            .push_sig
            .as_ref()
            .ok_or_else(|| Sm75Error::Internal("PrefillP2pState missing push_sig".into()))?;
        let seq = self.push_step_seq.fetch_add(1, Ordering::Relaxed);
        aot.p2p_push_reducescatter4_fp16(
            self.peer_ptrs_host.as_ptr(),
            send_ptr,
            recv_ptr,
            self.push_peer_sigs_host.as_ptr(),
            sig.raw_mut_ptr() as *mut u32,
            seq,
            rank as i32,
            world_size as i32,
            total_elems as i64,
            stream.raw(),
        )
    }

    /// Execute BAR1-canary-verified lossless TP4 FP16 AllGather
    /// (`[shard_elems] -> [world_size * shard_elems]`), unpacking directly into `recv_ptr`
    /// before the completion barrier (eliminating `ar_buf` write-read races).
    ///
    /// # Safety
    /// Device pointers must be valid for `shard_elems` / `world_size * shard_elems` FP16 elements
    /// on `rank`'s GPU.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_push_allgather4_fp16(
        &self,
        aot: &Sm75AotLibrary,
        rank: usize,
        world_size: usize,
        send_ptr: *const c_void,
        recv_ptr: *mut c_void,
        shard_elems: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        let total_elems = shard_elems.checked_mul(world_size).ok_or_else(|| {
            Sm75Error::InvalidConfig("p2p_push_allgather4_fp16 element overflow".into())
        })?;
        if !self.push_sp4_ok || world_size != 4 || total_elems > self.cap_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "PrefillP2pState::p2p_push_allgather4_fp16 unavailable \
                 (push_sp4_ok={}, world_size={world_size}, total_elems={total_elems}, cap={})",
                self.push_sp4_ok, self.cap_elems
            )));
        }
        let sig = self
            .push_sig
            .as_ref()
            .ok_or_else(|| Sm75Error::Internal("PrefillP2pState missing push_sig".into()))?;
        let seq = self.push_step_seq.fetch_add(1, Ordering::Relaxed);
        aot.p2p_push_allgather4_fp16(
            self.peer_ptrs_host.as_ptr(),
            send_ptr,
            recv_ptr,
            self.push_peer_sigs_host.as_ptr(),
            sig.raw_mut_ptr() as *mut u32,
            seq,
            rank as i32,
            world_size as i32,
            shard_elems as i64,
            stream.raw(),
        )
    }

    /// Returns `true` when BAR1-canary-verified Pillar-A opt-in INT8 Group-128 TP4 SP4 push
    /// collectives (`sm75_p2p_push_reducescatter4_int8_g128` /
    /// `sm75_p2p_push_allgather4_int8_g128`) can service `shard_elems * world_size` FP16 elements.
    #[inline]
    pub fn can_push_sp4_int8_g128(
        &self,
        aot: &Sm75AotLibrary,
        world_size: usize,
        shard_elems: usize,
    ) -> bool {
        let Some(total_elems) = shard_elems.checked_mul(world_size) else {
            return false;
        };
        self.can_push_sp4(aot, world_size, shard_elems)
            && aot.has_p2p_push_sp4_int8_g128()
            && (shard_elems & 127) == 0
            && total_elems >= PREFILL_INT8_AR_MIN_ELEMS
    }

    /// Execute BAR1-canary-verified opt-in TP4 INT8-g128 ReduceScatter Sum
    /// (`[world_size * shard_elems] -> [shard_elems]`, quant-on-push, FP32 balanced sum).
    ///
    /// # Safety
    /// Device pointers must be valid for `world_size * shard_elems` / `shard_elems` FP16 elements
    /// (`(shard_elems & 127) == 0`) on `rank`'s GPU.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_push_reducescatter4_int8_g128(
        &self,
        aot: &Sm75AotLibrary,
        rank: usize,
        world_size: usize,
        send_ptr: *const c_void,
        recv_ptr: *mut c_void,
        shard_elems: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        let total_elems = shard_elems.checked_mul(world_size).ok_or_else(|| {
            Sm75Error::InvalidConfig("p2p_push_reducescatter4_int8_g128 element overflow".into())
        })?;
        if !self.push_sp4_ok
            || world_size != 4
            || total_elems > self.cap_elems
            || (shard_elems & 127) != 0
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "PrefillP2pState::p2p_push_reducescatter4_int8_g128 unavailable \
                 (push_sp4_ok={}, world_size={world_size}, shard_elems={shard_elems}, total_elems={total_elems}, cap={})",
                self.push_sp4_ok, self.cap_elems
            )));
        }
        let sig = self
            .push_sig
            .as_ref()
            .ok_or_else(|| Sm75Error::Internal("PrefillP2pState missing push_sig".into()))?;
        let seq = self.push_step_seq.fetch_add(1, Ordering::Relaxed);
        aot.p2p_push_reducescatter4_int8_g128(
            self.peer_ptrs_host.as_ptr(),
            send_ptr,
            recv_ptr,
            self.push_peer_sigs_host.as_ptr(),
            sig.raw_mut_ptr() as *mut u32,
            seq,
            rank as i32,
            world_size as i32,
            total_elems as i64,
            stream.raw(),
        )
    }

    /// Execute BAR1-canary-verified opt-in TP4 INT8-g128 AllGather
    /// (`[shard_elems] -> [world_size * shard_elems]`, quant-on-push, dequant-on-recv).
    ///
    /// # Safety
    /// Device pointers must be valid for `shard_elems` / `world_size * shard_elems` FP16 elements
    /// (`(shard_elems & 127) == 0`) on `rank`'s GPU.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn p2p_push_allgather4_int8_g128(
        &self,
        aot: &Sm75AotLibrary,
        rank: usize,
        world_size: usize,
        send_ptr: *const c_void,
        recv_ptr: *mut c_void,
        shard_elems: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        let total_elems = shard_elems.checked_mul(world_size).ok_or_else(|| {
            Sm75Error::InvalidConfig("p2p_push_allgather4_int8_g128 element overflow".into())
        })?;
        if !self.push_sp4_ok
            || world_size != 4
            || total_elems > self.cap_elems
            || (shard_elems & 127) != 0
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "PrefillP2pState::p2p_push_allgather4_int8_g128 unavailable \
                 (push_sp4_ok={}, world_size={world_size}, shard_elems={shard_elems}, total_elems={total_elems}, cap={})",
                self.push_sp4_ok, self.cap_elems
            )));
        }
        let sig = self
            .push_sig
            .as_ref()
            .ok_or_else(|| Sm75Error::Internal("PrefillP2pState missing push_sig".into()))?;
        let seq = self.push_step_seq.fetch_add(1, Ordering::Relaxed);
        aot.p2p_push_allgather4_int8_g128(
            self.peer_ptrs_host.as_ptr(),
            send_ptr,
            recv_ptr,
            self.push_peer_sigs_host.as_ptr(),
            sig.raw_mut_ptr() as *mut u32,
            seq,
            rank as i32,
            world_size as i32,
            shard_elems as i64,
            stream.raw(),
        )
    }
}

/// Non-blocking completion ticket for a submitted Prefill bitwise-exact `i32` AllGather
/// (covering all 4 fast C-202/HostPinned backends + side-stream `NcclStreamComm` + `AlreadyDone`).
///
/// MUST be completed via [`wait_prefill_all_gather_i32_async`] on the normal path OR drained via
/// [`drain_on_error`] before restoring `StaticArena` on any early-return error path so no
/// in-flight DMA ever reads or writes reclaimed arena memory!
pub enum PendingAllGatherI32 {
    DirectP2p {
        state: Arc<DirectP2pButterflyArState>,
        ticket: DirectP2pButterflyTicket,
    },
    HostPinnedCoarse {
        state: Arc<HostPinnedAllReduceState>,
        ticket: CoarseSp4CommTicket,
    },
    HierPairP2p {
        state: Arc<HierPairP2pHostPinnedState>,
        ticket: HierPairP2pTicket,
    },
    AsyncAr2Mb {
        state: Arc<AsyncCoarseAr2MbWorker>,
        ticket: AsyncCoarseAr2MbTicket,
    },
    NcclStreamComm {
        runtime: Arc<CudaRuntime>,
        comm_stream_raw: *mut c_void,
        done_ev: Arc<CudaEvent>,
    },
    AlreadyDone,
}

// SAFETY: All owned Arcs/tickets and raw CUDA stream handles are thread-safe to transfer across threads.
unsafe impl Send for PendingAllGatherI32 {}

impl PendingAllGatherI32 {
    /// Returns `true` when the `i32` AllGather already completed synchronously on submission.
    #[inline]
    pub fn is_done(&self) -> bool {
        matches!(self, Self::AlreadyDone)
    }

    /// Fence `consume_stream` on completion of this pending `i32` AllGather (zero GPU host sync).
    #[inline]
    pub fn wait(self, consume_stream: &CudaStream) -> Result<()> {
        wait_prefill_all_gather_i32_async(self, consume_stream)
    }

    /// Best-effort error-path drain ensuring all background worker jobs and GPU DMA transfers
    /// finish before reclaiming `StaticArena` buffers.
    #[inline]
    pub fn drain_on_error(self) {
        drain_on_error(self);
    }
}

/// Contract C-202/C-402: Active 100% lossless FP16+FP32 2-MB Prefill Full AllReduce backend
/// supporting `world_size in {2, 4, 8}` (`DirectP2pButterfly`, `HierP2pHostPinned`, or
/// `HostPinnedAsyncCoarse`). Strictly isolated to Prefill (`!in_cuda_graph`); Decode graphs untouched.
#[derive(Clone)]
pub enum PrefillAr2MbBackend {
    DirectP2pButterfly(Arc<DirectP2pButterflyArState>),
    HierP2pHostPinned(Arc<HierPairP2pHostPinnedState>),
    HostPinnedAsyncCoarse(Arc<AsyncCoarseAr2MbWorker>),
}

/// Non-blocking completion ticket for a submitted Contract C-202 / unified
/// [`HostPinnedAsyncArEngine`] (or legacy HostPinned) Prefill Full AllReduce.
pub enum PrefillAr2MbTicket {
    DirectP2pButterfly(DirectP2pButterflyTicket),
    HierP2pHostPinned(HierPairP2pTicket),
    HostPinnedAsyncCoarse(AsyncCoarseAr2MbTicket),
    LegacyHostPinnedAsync(CoarseSp4CommTicket),
    LegacyHostPinned {
        epoch: u64,
        out_ptr: *mut c_void,
        num_elems: usize,
    },
    AlreadyDone,
}

// SAFETY: All owned tickets and raw output pointers are thread-safe to transfer while the
// submitting stream's buffers remain valid until `wait_prefill_ar_2mb` / `drain_prefill_ar_2mb_on_error`.
unsafe impl Send for PrefillAr2MbTicket {}

fn has_all_pairs_p2p(
    runtime: &CudaRuntime,
    device_ids: &[i32],
    topology: Option<&P2pTopologyMatrix>,
) -> bool {
    if let Some(topo) = topology {
        return topo.all_pairs_connected();
    }
    if runtime.is_mock() {
        return true;
    }
    let n = device_ids.len();
    if n < 2 {
        return false;
    }
    for i in 0..n {
        for j in 0..n {
            if i != j
                && !runtime
                    .can_access_peer(device_ids[i], device_ids[j])
                    .unwrap_or(false)
            {
                return false;
            }
        }
    }
    true
}

impl PrefillAr2MbBackend {
    /// Directly initialize the unified L3-resident / parameterized [`HostPinnedAsyncArEngine`]
    /// backend for `device_ids` (`world_size in {2, 4, 8}`).
    pub fn init_host_pinned_async(
        runtime: &Arc<CudaRuntime>,
        device_ids: &[i32],
        cap_elems: usize,
        policy: HostPinnedChunkPolicy,
    ) -> Result<Self> {
        let numa_nodes: Vec<i32> = device_ids
            .iter()
            .map(|&dev| query_device_numa_node(runtime, dev))
            .collect();
        let st = HostPinnedAsyncArEngine::get_or_init_with_policy(
            runtime,
            device_ids,
            cap_elems,
            &numa_nodes,
            policy,
        )?;
        Ok(Self::HostPinnedAsyncCoarse(st))
    }

    /// Unified v0.2.2-beta10 initializer enabling [`HostPinnedAsyncArEngine`] unconditionally on
    /// non-Switch TP2/TP4/TP8 hosts (with adaptive L3-resident `~1 MiB` chunking, eliminating the
    /// `!has_switch_pairs` synchronous HostPinned fallback!), while retaining Switch CE-DMA
    /// `DirectP2pButterfly` / `HierP2pHostPinned` on Switch hosts and returning `Ok(None)` for
    /// `TP=1`, `NcclFp16`, or `P2pDmaMode::Disabled`.
    #[allow(clippy::too_many_arguments)]
    pub fn init_unified_for_group(
        runtime: &Arc<CudaRuntime>,
        aot: &Sm75AotLibrary,
        device_ids: &[i32],
        cap_elems: usize,
        p2p_dma_mode: P2pDmaMode,
        policy: PrefillArRoutePolicy,
        topology: Option<&P2pTopologyMatrix>,
        has_switch_pairs: bool,
    ) -> Result<Option<Self>> {
        let ws = device_ids.len();
        if !should_enable_unified_prefill_ar(ws, p2p_dma_mode, policy) {
            return Ok(None);
        }
        let _ = init_c202_aot_symbols(aot);
        let switch_full_mesh = has_pcie_switch_full_mesh(runtime, device_ids);
        let effective_switch_pairs =
            has_switch_pairs || switch_full_mesh || has_pcie_switch_pairs(runtime, device_ids);
        let intra_pair_p2p = has_intra_pair_p2p(runtime, device_ids, topology);
        let all_pairs_p2p = has_all_pairs_p2p(runtime, device_ids, topology);
        let dual_root_complex = topology
            .map(|t| t.is_dual_root_complex())
            .unwrap_or(false);
        let has_ce_p2p =
            runtime.is_mock() || (has_cuda_memcpy_peer_async() && has_c202_aot_symbols());

        let Some(selected_base) = select_unified_prefill_ar_route(
            ws,
            p2p_dma_mode,
            policy,
            effective_switch_pairs,
            switch_full_mesh,
            all_pairs_p2p,
            dual_root_complex,
            intra_pair_p2p,
            has_ce_p2p,
        ) else {
            return Ok(None);
        };

        let selected = if policy == PrefillArRoutePolicy::Auto
            && effective_switch_pairs
            && has_ce_p2p
            && !runtime.is_mock()
            && selected_base != PrefillArRoute::HostPinnedAsyncCoarse
        {
            probe_best_prefill_ar_route(runtime, device_ids, topology, PrefillArRoute::Auto)
        } else {
            selected_base
        };

        match selected {
            PrefillArRoute::DirectP2pButterfly => {
                match DirectP2pButterflyArState::get_or_init_for_group(runtime, device_ids, cap_elems)
                {
                    Ok(st) => Ok(Some(Self::DirectP2pButterfly(st))),
                    Err(_) if intra_pair_p2p && ws >= 4 => {
                        let st = HierPairP2pHostPinnedState::get_or_init_for_group(
                            runtime, device_ids, cap_elems,
                        )?;
                        Ok(Some(Self::HierP2pHostPinned(st)))
                    }
                    Err(_) => Self::init_host_pinned_async(
                        runtime,
                        device_ids,
                        cap_elems,
                        HostPinnedChunkPolicy::default(),
                    )
                    .map(Some),
                }
            }
            PrefillArRoute::HierP2pHostPinned => {
                match HierPairP2pHostPinnedState::get_or_init_for_group(
                    runtime, device_ids, cap_elems,
                ) {
                    Ok(st) => Ok(Some(Self::HierP2pHostPinned(st))),
                    Err(_) => Self::init_host_pinned_async(
                        runtime,
                        device_ids,
                        cap_elems,
                        HostPinnedChunkPolicy::default(),
                    )
                    .map(Some),
                }
            }
            PrefillArRoute::HostPinnedAsyncCoarse | PrefillArRoute::Auto => {
                let st = HostPinnedAsyncArEngine::get_or_init_for_group(
                    runtime, device_ids, cap_elems,
                )?;
                Ok(Some(Self::HostPinnedAsyncCoarse(st)))
            }
        }
    }

    /// Initialize the optimal C-202/C-402 Prefill AllReduce backend for `device_ids`
    /// (`world_size in {2, 4, 8}`) using Wave 0's `should_enable_c202_prefill_ar_v3` and
    /// empirical bandwidth probing / topology selection.
    #[allow(clippy::too_many_arguments)]
    pub fn init_for_group(
        runtime: &Arc<CudaRuntime>,
        aot: &Sm75AotLibrary,
        device_ids: &[i32],
        cap_elems: usize,
        p2p_dma_mode: P2pDmaMode,
        requested_route: PrefillArRoute,
        topology: Option<&P2pTopologyMatrix>,
    ) -> Result<Option<Self>> {
        let ws = device_ids.len();
        if !matches!(ws, 2 | 4 | 8) || matches!(p2p_dma_mode, P2pDmaMode::Disabled) {
            return Ok(None);
        }
        let _ = init_c202_aot_symbols(aot);
        let switch_full_mesh = has_pcie_switch_full_mesh(runtime, device_ids);
        let intra_pair_p2p = has_intra_pair_p2p(runtime, device_ids, topology);
        let all_pairs_p2p = has_all_pairs_p2p(runtime, device_ids, topology);
        let dual_root_complex = topology
            .map(|t| t.is_dual_root_complex())
            .unwrap_or(false);
        let has_ce_p2p =
            runtime.is_mock() || (has_cuda_memcpy_peer_async() && has_c202_aot_symbols());

        if !should_enable_c202_prefill_ar_v3(
            ws,
            p2p_dma_mode,
            requested_route,
            switch_full_mesh,
            all_pairs_p2p,
            dual_root_complex,
            intra_pair_p2p,
            has_ce_p2p,
        ) {
            return Ok(None);
        }

        let selected = match requested_route {
            PrefillArRoute::Auto => {
                if let Some(topo) = topology {
                    let auto_route =
                        select_prefill_ar_route_auto(topo, switch_full_mesh, has_ce_p2p);
                    if runtime.is_mock() {
                        auto_route
                    } else {
                        probe_best_prefill_ar_route(runtime, device_ids, Some(topo), requested_route)
                    }
                } else if runtime.is_mock() {
                    PrefillArRoute::HostPinnedAsyncCoarse
                } else {
                    probe_best_prefill_ar_route(runtime, device_ids, None, requested_route)
                }
            }
            explicit => explicit,
        };

        match selected {
            PrefillArRoute::DirectP2pButterfly => {
                match DirectP2pButterflyArState::get_or_init_for_group(runtime, device_ids, cap_elems)
                {
                    Ok(st) => Ok(Some(Self::DirectP2pButterfly(st))),
                    Err(_) if intra_pair_p2p && ws >= 4 => {
                        let st = HierPairP2pHostPinnedState::get_or_init_for_group(
                            runtime, device_ids, cap_elems,
                        )?;
                        Ok(Some(Self::HierP2pHostPinned(st)))
                    }
                    Err(_) => {
                        let st = AsyncCoarseAr2MbWorker::get_or_init_for_group(
                            runtime, device_ids, cap_elems,
                        )?;
                        Ok(Some(Self::HostPinnedAsyncCoarse(st)))
                    }
                }
            }
            PrefillArRoute::HierP2pHostPinned => {
                match HierPairP2pHostPinnedState::get_or_init_for_group(
                    runtime, device_ids, cap_elems,
                ) {
                    Ok(st) => Ok(Some(Self::HierP2pHostPinned(st))),
                    Err(_) => {
                        let st = AsyncCoarseAr2MbWorker::get_or_init_for_group(
                            runtime, device_ids, cap_elems,
                        )?;
                        Ok(Some(Self::HostPinnedAsyncCoarse(st)))
                    }
                }
            }
            PrefillArRoute::HostPinnedAsyncCoarse | PrefillArRoute::Auto => {
                let st = AsyncCoarseAr2MbWorker::get_or_init_for_group(
                    runtime, device_ids, cap_elems,
                )?;
                Ok(Some(Self::HostPinnedAsyncCoarse(st)))
            }
        }
    }

    #[inline(always)]
    pub fn route(&self) -> PrefillArRoute {
        match self {
            Self::DirectP2pButterfly(_) => PrefillArRoute::DirectP2pButterfly,
            Self::HierP2pHostPinned(_) => PrefillArRoute::HierP2pHostPinned,
            Self::HostPinnedAsyncCoarse(_) => PrefillArRoute::HostPinnedAsyncCoarse,
        }
    }

    #[inline(always)]
    pub fn world_size(&self) -> usize {
        match self {
            Self::DirectP2pButterfly(st) => st.world_size(),
            Self::HierP2pHostPinned(st) => st.world_size(),
            Self::HostPinnedAsyncCoarse(st) => st.world_size(),
        }
    }

    #[inline(always)]
    pub fn cap_elems(&self) -> usize {
        match self {
            Self::DirectP2pButterfly(st) => st.cap_elems(),
            Self::HierP2pHostPinned(st) => st.cap_elems(),
            Self::HostPinnedAsyncCoarse(st) => st.cap_elems(),
        }
    }

    #[inline(always)]
    pub fn is_real_cuda(&self) -> bool {
        match self {
            Self::DirectP2pButterfly(st) => st.is_real_cuda(),
            Self::HierP2pHostPinned(st) => st.is_real_cuda(),
            Self::HostPinnedAsyncCoarse(st) => st.is_real_cuda(),
        }
    }

    /// Strict runtime eligibility predicate for Pillar-A opt-in INT8 Group-128 Prefill AllReduce:
    /// requires `PrefillArDType::Int8`, `!force_fp16`, `!in_cuda_graph`, no active thread-local
    /// CUDA graph capture, `num_elems >= 8192`, `(num_elems & 127) == 0`, `world_size in {2, 4, 8}`,
    /// and all 4 Pillar-A AOT symbols loaded.
    #[inline]
    pub fn can_use_prefill_ar_int8(
        dtype: sm75_core::config::PrefillArDType,
        num_elems: usize,
        world_size: usize,
        in_cuda_graph: bool,
        force_fp16: bool,
    ) -> bool {
        dtype == sm75_core::config::PrefillArDType::Int8
            && !force_fp16
            && !in_cuda_graph
            && !is_thread_local_capture_active()
            && num_elems >= PREFILL_INT8_AR_MIN_ELEMS
            && (num_elems & 127) == 0
            && matches!(world_size, 2 | 4 | 8)
            && has_p2p_int8_ar_aot_symbols()
    }

    #[inline]
    fn can_use_int8_for_backend(
        &self,
        dtype: sm75_core::config::PrefillArDType,
        num_elems: usize,
        force_fp16: bool,
    ) -> bool {
        if self.is_real_cuda() {
            Self::can_use_prefill_ar_int8(dtype, num_elems, self.world_size(), false, force_fp16)
        } else {
            dtype == sm75_core::config::PrefillArDType::Int8
                && !force_fp16
                && !is_thread_local_capture_active()
                && num_elems >= PREFILL_INT8_AR_MIN_ELEMS
                && (num_elems & 127) == 0
                && matches!(self.world_size(), 2 | 4 | 8)
        }
    }

    /// Submit a Prefill AllReduce on `slot` dispatching to Pillar-A INT8 Group-128 when eligible
    /// (`dtype == PrefillArDType::Int8`, `!force_fp16`, `!in_cuda_graph`, `>= 8192`, `% 128 == 0`,
    /// AOT symbols loaded) and falling back seamlessly to 100% lossless FP16 [`Self::submit_slot`]
    /// otherwise.
    ///
    /// # Safety
    /// Device pointers must be valid for `num_elems` FP16 elements on `rank`'s GPU.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit_slot_with_dtype(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        dtype: sm75_core::config::PrefillArDType,
        oneway_d2h: bool,
        force_fp16: bool,
        stream: &CudaStream,
    ) -> Result<PrefillAr2MbTicket> {
        if !self.can_use_int8_for_backend(dtype, num_elems, force_fp16) {
            return self.submit_slot(rank, in_ptr, out_ptr, num_elems, slot, stream);
        }
        match self {
            Self::DirectP2pButterfly(st) => {
                if num_elems <= st.cap_elems() {
                    let tk = st.begin_allreduce_int8_g128_slot(
                        rank, in_ptr, out_ptr, num_elems, slot, stream,
                    )?;
                    Ok(PrefillAr2MbTicket::DirectP2pButterfly(tk))
                } else {
                    st.allreduce_int8_g128_slot(rank, in_ptr, out_ptr, num_elems, slot, stream)?;
                    Ok(PrefillAr2MbTicket::AlreadyDone)
                }
            }
            Self::HierP2pHostPinned(st) => {
                let tk = st.submit_allreduce_int8_g128_slot(
                    rank, in_ptr, out_ptr, num_elems, slot, oneway_d2h, stream,
                )?;
                Ok(PrefillAr2MbTicket::HierP2pHostPinned(tk))
            }
            Self::HostPinnedAsyncCoarse(st) => {
                let tk = st.submit_allreduce_int8_g128(
                    rank, in_ptr, out_ptr, num_elems, oneway_d2h, stream,
                )?;
                Ok(PrefillAr2MbTicket::HostPinnedAsyncCoarse(tk))
            }
        }
    }

    /// Execute a synchronous-fence Prefill AllReduce on `slot` dispatching to Pillar-A INT8
    /// Group-128 when eligible and 100% lossless FP16 [`Self::allreduce_fp16_slot`] otherwise.
    ///
    /// # Safety
    /// Device pointers must be valid for `num_elems` FP16 elements on `rank`'s GPU.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn allreduce_slot_with_dtype(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        dtype: sm75_core::config::PrefillArDType,
        oneway_d2h: bool,
        force_fp16: bool,
        stream: &CudaStream,
    ) -> Result<()> {
        if !self.can_use_int8_for_backend(dtype, num_elems, force_fp16) {
            return self.allreduce_fp16_slot(rank, in_ptr, out_ptr, num_elems, slot, stream);
        }
        match self {
            Self::DirectP2pButterfly(st) => {
                st.allreduce_int8_g128_slot(rank, in_ptr, out_ptr, num_elems, slot, stream)
            }
            Self::HierP2pHostPinned(st) => {
                st.allreduce_int8_g128_slot(rank, in_ptr, out_ptr, num_elems, slot, oneway_d2h, stream)
            }
            Self::HostPinnedAsyncCoarse(st) => {
                st.allreduce_int8_g128(rank, in_ptr, out_ptr, num_elems, oneway_d2h, stream)
            }
        }
    }

    /// # Safety
    /// Device pointers must be valid for `num_elems` FP16 elements on `rank`'s GPU.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit_slot(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        stream: &CudaStream,
    ) -> Result<PrefillAr2MbTicket> {
        match self {
            Self::DirectP2pButterfly(st) => {
                if num_elems <= st.cap_elems() {
                    let tk =
                        st.begin_allreduce_slot(rank, in_ptr, out_ptr, num_elems, slot, stream)?;
                    Ok(PrefillAr2MbTicket::DirectP2pButterfly(tk))
                } else {
                    st.allreduce_fp16_slot(rank, in_ptr, out_ptr, num_elems, slot, stream)?;
                    Ok(PrefillAr2MbTicket::AlreadyDone)
                }
            }
            Self::HierP2pHostPinned(st) => {
                let tk =
                    st.submit_allreduce_fp16_slot(rank, in_ptr, out_ptr, num_elems, slot, stream)?;
                Ok(PrefillAr2MbTicket::HierP2pHostPinned(tk))
            }
            Self::HostPinnedAsyncCoarse(st) => {
                let tk = st.submit_allreduce_fp16(rank, in_ptr, out_ptr, num_elems, stream)?;
                Ok(PrefillAr2MbTicket::HostPinnedAsyncCoarse(tk))
            }
        }
    }

    #[inline(always)]
    pub fn wait_ticket(
        &self,
        ticket: PrefillAr2MbTicket,
        consume_stream: &CudaStream,
    ) -> Result<()> {
        match (self, ticket) {
            (_, PrefillAr2MbTicket::AlreadyDone) => Ok(()),
            (Self::DirectP2pButterfly(st), PrefillAr2MbTicket::DirectP2pButterfly(tk)) => {
                st.wait_ticket(tk, consume_stream)
            }
            (Self::HierP2pHostPinned(st), PrefillAr2MbTicket::HierP2pHostPinned(tk)) => {
                st.wait_ticket(tk, consume_stream)
            }
            (Self::HostPinnedAsyncCoarse(st), PrefillAr2MbTicket::HostPinnedAsyncCoarse(tk)) => {
                st.wait_ticket(tk, consume_stream)
            }
            _ => Err(Sm75Error::Internal(
                "mismatched PrefillAr2MbTicket variant for active C-202 backend".into(),
            )),
        }
    }

    /// Signal an unrecoverable collective fault across all peer ranks of the active backend so
    /// waiting ranks wake immediately with `Err` instead of hanging on epoch/barrier gates.
    #[inline]
    pub fn abort(&self) {
        match self {
            Self::DirectP2pButterfly(st) => st.abort(),
            Self::HierP2pHostPinned(st) => st.abort(),
            Self::HostPinnedAsyncCoarse(st) => st.abort(),
        }
    }

    /// Best-effort error-path drain for an un-waited [`PrefillAr2MbTicket`] owned by this backend.
    #[inline]
    pub fn drain_ticket_on_error(&self, ticket: PrefillAr2MbTicket) {
        match (self, ticket) {
            (_, PrefillAr2MbTicket::AlreadyDone) => {}
            (Self::DirectP2pButterfly(st), PrefillAr2MbTicket::DirectP2pButterfly(tk)) => {
                st.drain_ticket_on_error(tk);
            }
            (Self::HierP2pHostPinned(st), PrefillAr2MbTicket::HierP2pHostPinned(tk)) => {
                st.drain_ticket_on_error(tk);
            }
            (Self::HostPinnedAsyncCoarse(st), PrefillAr2MbTicket::HostPinnedAsyncCoarse(tk)) => {
                st.drain_ticket_on_error(tk);
            }
            _ => {}
        }
    }

    /// # Safety
    /// Device pointers must be valid for `num_elems` FP16 elements on `rank`'s GPU.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn allreduce_fp16_slot(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        match self {
            Self::DirectP2pButterfly(st) => {
                st.allreduce_fp16_slot(rank, in_ptr, out_ptr, num_elems, slot, stream)
            }
            Self::HierP2pHostPinned(st) => {
                st.allreduce_fp16_slot(rank, in_ptr, out_ptr, num_elems, slot, stream)
            }
            Self::HostPinnedAsyncCoarse(st) => {
                st.allreduce_fp16(rank, in_ptr, out_ptr, num_elems, stream)
            }
        }
    }

    /// Contract C-402: Lossless bitwise-exact `i32` AllGather routed through the active C-202
    /// Prefill AR backend (`DirectP2pButterfly` / `HierP2pHostPinned` / `HostPinnedAsyncCoarse`),
    /// auto-tiled for arbitrary `shard_i32_elems` with ZERO NCCL fallback.
    ///
    /// # Safety
    /// Device pointers must be valid on `rank`'s GPU.
    #[inline(always)]
    pub unsafe fn all_gather_i32(
        &self,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        match self {
            Self::DirectP2pButterfly(st) => {
                st.all_gather_i32(rank, in_shard_i32, out_full_i32, shard_i32_elems, compute_stream)
            }
            Self::HierP2pHostPinned(st) => {
                st.all_gather_i32(rank, in_shard_i32, out_full_i32, shard_i32_elems, compute_stream)
            }
            Self::HostPinnedAsyncCoarse(st) => {
                st.all_gather_i32(rank, in_shard_i32, out_full_i32, shard_i32_elems, compute_stream)
            }
        }
    }

    /// Slot-aware non-blocking `i32` AllGather routed through the active C-202 backend.
    ///
    /// # Safety
    /// `in_shard_i32` and `out_full_i32` must remain valid on `rank`'s GPU until
    /// [`wait_prefill_all_gather_i32_async`] (or [`drain_on_error`]) and the consuming stream
    /// finish.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit_all_gather_i32_slot(
        &self,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        mb_slot: usize,
        compute_stream: &CudaStream,
    ) -> Result<PendingAllGatherI32> {
        match self {
            Self::DirectP2pButterfly(st) => {
                let tk = st.begin_all_gather_i32_slot(
                    rank,
                    in_shard_i32,
                    out_full_i32,
                    shard_i32_elems,
                    mb_slot,
                    compute_stream,
                )?;
                Ok(PendingAllGatherI32::DirectP2p {
                    state: Arc::clone(st),
                    ticket: tk,
                })
            }
            Self::HierP2pHostPinned(st) => {
                let tk = st.begin_all_gather_i32_slot(
                    rank,
                    in_shard_i32,
                    out_full_i32,
                    shard_i32_elems,
                    mb_slot,
                    compute_stream,
                )?;
                if tk.is_sync_completed() {
                    Ok(PendingAllGatherI32::AlreadyDone)
                } else {
                    Ok(PendingAllGatherI32::HierPairP2p {
                        state: Arc::clone(st),
                        ticket: tk,
                    })
                }
            }
            Self::HostPinnedAsyncCoarse(st) => {
                let tk = st.submit_all_gather_i32_async(
                    rank,
                    in_shard_i32,
                    out_full_i32,
                    shard_i32_elems,
                    compute_stream,
                )?;
                if tk.is_sync_completed() {
                    Ok(PendingAllGatherI32::AlreadyDone)
                } else {
                    Ok(PendingAllGatherI32::AsyncAr2Mb {
                        state: Arc::clone(st),
                        ticket: tk,
                    })
                }
            }
        }
    }

    /// # Safety
    /// Device pointers must be valid for `num_elems` FP16 elements on `rank`'s GPU.
    #[inline(always)]
    pub unsafe fn allreduce_fp16(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        match self {
            Self::DirectP2pButterfly(st) => {
                st.allreduce_fp16(rank, in_ptr, out_ptr, num_elems, stream)
            }
            Self::HierP2pHostPinned(st) => {
                st.allreduce_fp16(rank, in_ptr, out_ptr, num_elems, stream)
            }
            Self::HostPinnedAsyncCoarse(st) => {
                st.allreduce_fp16(rank, in_ptr, out_ptr, num_elems, stream)
            }
        }
    }
}

/// Submit a 2-MB Ping-Pong Prefill FP16 Full AllReduce to either the unified C-202 /
/// [`HostPinnedAsyncArEngine`] backend (`PrefillAr2MbBackend`) or `HostPinnedAllReduceState`
/// (both 100% async with ZERO spin barriers on the main CUDA launch thread and strictly forbidden
/// inside CUDA Graph capture).
///
/// # Safety
/// Device pointers must remain valid for `elems` FP16 elements on `rank`'s GPU until
/// [`wait_prefill_ar_2mb`] (or [`drain_prefill_ar_2mb_on_error`]) and `stream` finish.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn submit_prefill_ar_2mb(
    c202_ar: Option<&PrefillAr2MbBackend>,
    hp_ar: Option<&Arc<HostPinnedAllReduceState>>,
    rank: usize,
    tp: usize,
    in_ptr: *const c_void,
    out_ptr: *mut c_void,
    elems: usize,
    slot: usize,
    stream: &CudaStream,
) -> Result<PrefillAr2MbTicket> {
    if is_thread_local_capture_active() {
        return Err(Sm75Error::Cuda {
            code: -1,
            msg: "submit_prefill_ar_2mb cannot run inside CUDA Graph capture".into(),
        });
    }
    if let Some(c202) = c202_ar {
        if tp == c202.world_size() && elems <= c202.cap_elems() {
            return c202.submit_slot(rank, in_ptr, out_ptr, elems, slot, stream);
        }
    }
    if let Some(hp) = hp_ar {
        if elems <= hp.cap_elems() {
            let tk = hp.submit_allreduce_fp16_async(rank, in_ptr, out_ptr, elems, stream)?;
            if tk.is_sync_completed() {
                return Ok(PrefillAr2MbTicket::AlreadyDone);
            }
            return Ok(PrefillAr2MbTicket::LegacyHostPinnedAsync(tk));
        }
    }
    if let Some(c202) = c202_ar {
        if tp == c202.world_size() {
            c202.allreduce_fp16_slot(rank, in_ptr, out_ptr, elems, slot, stream)?;
            return Ok(PrefillAr2MbTicket::AlreadyDone);
        }
    }
    if let Some(hp) = hp_ar {
        hp.allreduce_fp16(rank, in_ptr, out_ptr, elems, stream)?;
        return Ok(PrefillAr2MbTicket::AlreadyDone);
    }
    Err(Sm75Error::Internal(
        "2-MB Full-Token AR Ping-Pong requires C-202 or HostPinned AR state".into(),
    ))
}

/// Dtype-aware variant of [`submit_prefill_ar_2mb`] forwarding Pillar-A opt-in INT8 Group-128
/// transport (`dtype`, `oneway_d2h`, `force_fp16`) to `PrefillAr2MbBackend::submit_slot_with_dtype`
/// while preserving 100% lossless FP16 fallback on legacy `HostPinnedAllReduceState` or ineligible
/// shapes.
///
/// # Safety
/// Device pointers must remain valid for `elems` FP16 elements on `rank`'s GPU until
/// [`wait_prefill_ar_2mb`] (or [`drain_prefill_ar_2mb_on_error`]) and `stream` finish.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn submit_prefill_ar_2mb_with_dtype(
    c202_ar: Option<&PrefillAr2MbBackend>,
    hp_ar: Option<&Arc<HostPinnedAllReduceState>>,
    rank: usize,
    tp: usize,
    in_ptr: *const c_void,
    out_ptr: *mut c_void,
    elems: usize,
    slot: usize,
    dtype: sm75_core::config::PrefillArDType,
    oneway_d2h: bool,
    force_fp16: bool,
    stream: &CudaStream,
) -> Result<PrefillAr2MbTicket> {
    if is_thread_local_capture_active() {
        return Err(Sm75Error::Cuda {
            code: -1,
            msg: "submit_prefill_ar_2mb_with_dtype cannot run inside CUDA Graph capture".into(),
        });
    }
    if let Some(c202) = c202_ar {
        if tp == c202.world_size() {
            return c202.submit_slot_with_dtype(
                rank, in_ptr, out_ptr, elems, slot, dtype, oneway_d2h, force_fp16, stream,
            );
        }
    }
    submit_prefill_ar_2mb(c202_ar, hp_ar, rank, tp, in_ptr, out_ptr, elems, slot, stream)
}

/// Wait for completion of a ticket returned by [`submit_prefill_ar_2mb`], fencing `stream` on
/// GPU completion via `cudaStreamWaitEvent` (zero host CPU stall when compute overlapped!).
///
/// # Safety
/// Device pointers captured inside `ticket` must remain valid until `stream` finishes.
#[inline(always)]
pub unsafe fn wait_prefill_ar_2mb(
    c202_ar: Option<&PrefillAr2MbBackend>,
    hp_ar: Option<&Arc<HostPinnedAllReduceState>>,
    rank: usize,
    ticket: PrefillAr2MbTicket,
    stream: &CudaStream,
) -> Result<()> {
    if is_thread_local_capture_active() {
        return Err(Sm75Error::Cuda {
            code: -1,
            msg: "wait_prefill_ar_2mb cannot run inside CUDA Graph capture".into(),
        });
    }
    match ticket {
        PrefillAr2MbTicket::AlreadyDone => Ok(()),
        PrefillAr2MbTicket::LegacyHostPinnedAsync(tk) => {
            let hp = hp_ar.ok_or_else(|| {
                Sm75Error::Internal("missing host_pinned_ar for async HostPinned AR ticket".into())
            })?;
            hp.wait_coarse_ticket(tk, stream)
        }
        PrefillAr2MbTicket::LegacyHostPinned {
            epoch,
            out_ptr,
            num_elems,
        } => {
            let hp = hp_ar.ok_or_else(|| {
                Sm75Error::Internal("missing host_pinned_ar for legacy AR ticket".into())
            })?;
            hp.finish_reduce_and_h2d(rank, out_ptr, num_elems, epoch, stream)
        }
        other => {
            let c202 = c202_ar.ok_or_else(|| {
                Sm75Error::Internal("missing c202_prefill_ar for C-202 AR ticket".into())
            })?;
            c202.wait_ticket(other, stream)
        }
    }
}

/// Best-effort error-path drain for an in-flight [`PrefillAr2MbTicket`] so background worker
/// threads and DMA streams finish before `StaticArena::restore` reclaims memory.
#[inline]
pub fn drain_prefill_ar_2mb_on_error(
    c202_ar: Option<&PrefillAr2MbBackend>,
    hp_ar: Option<&Arc<HostPinnedAllReduceState>>,
    ticket: PrefillAr2MbTicket,
) {
    match ticket {
        PrefillAr2MbTicket::AlreadyDone | PrefillAr2MbTicket::LegacyHostPinned { .. } => {}
        PrefillAr2MbTicket::LegacyHostPinnedAsync(tk) => {
            if let Some(hp) = hp_ar {
                hp.drain_coarse_ticket_on_error(tk);
            }
        }
        other => {
            if let Some(c202) = c202_ar {
                c202.drain_ticket_on_error(other);
            }
        }
    }
}

/* ========================================================================= */
/* Unified DCP2 / DCP4 Attention Reduction & Q-Head AllGather Staging        */
/* ========================================================================= */

const DCP2_HP_HANDOFF_SPINS: usize = 16_384;

#[inline]
fn wait_dcp2_epoch_abortable(
    slot: &AtomicU64,
    target: u64,
    faulted: &AtomicBool,
    ctx: &str,
) -> Result<()> {
    if target == 0 || slot.load(Ordering::Acquire) >= target {
        return Ok(());
    }
    let mut spins = 0usize;
    while slot.load(Ordering::Acquire) < target {
        if faulted.load(Ordering::Acquire) {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: format!("Dcp2Fp16Stage aborted by peer fault on {ctx}"),
            });
        }
        if spins < 4096 {
            std::hint::spin_loop();
            spins += 1;
        } else {
            thread::yield_now();
        }
    }
    Ok(())
}

struct Dcp2Fp16PairGroup {
    ready_epoch: [[AtomicU64; 2]; 2],
    done_epoch: [[AtomicU64; 2]; 2],
    ev_ready: [Mutex<[Option<Arc<CudaEvent>>; 2]>; 2],
    ev_done: [Mutex<[Option<Arc<CudaEvent>>; 2]>; 2],
    o_ptrs: [Mutex<[*mut c_void; 2]>; 2],
    lse_ptrs: [Mutex<[*mut f32; 2]>; 2],
    host_o: Mutex<Option<[[PinnedBuffer; 2]; 2]>>,
    host_lse: Mutex<Option<[[PinnedBuffer; 2]; 2]>>,
    // Head-split chunk-pipelined synchronization state (`[slot][dcp_rank]`).
    hs_ready_epoch: [[AtomicU64; 2]; 2],
    hs_h2d_done_epoch: [[AtomicU64; 2]; 2],
    hs_reduce_done_epoch: [[AtomicU64; 2]; 2],
    hs_ev_copy_done: [Mutex<[Option<Arc<CudaEvent>>; 2]>; 2],
    hs_ev_reduce_done: [Mutex<[Option<Arc<CudaEvent>>; 2]>; 2],
    hs_worker_shared: Mutex<[Option<Weak<Dcp2HpWorkerShared>>; 2]>,
    hs_faulted: AtomicBool,
}

unsafe impl Send for Dcp2Fp16PairGroup {}
unsafe impl Sync for Dcp2Fp16PairGroup {}

static DCP2_FP16_GROUP_REGISTRY: OnceLock<Mutex<HashMap<Vec<i32>, Arc<Dcp2Fp16PairGroup>>>> =
    OnceLock::new();

impl Dcp2Fp16PairGroup {
    fn get_or_init(dcp_device_ids: &[i32]) -> Arc<Self> {
        let key = dcp_device_ids.to_vec();
        let reg = DCP2_FP16_GROUP_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = reg.lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(guard.entry(key).or_insert_with(|| {
            Arc::new(Self {
                ready_epoch: std::array::from_fn(|_| [AtomicU64::new(0), AtomicU64::new(0)]),
                done_epoch: std::array::from_fn(|_| [AtomicU64::new(0), AtomicU64::new(0)]),
                ev_ready: std::array::from_fn(|_| Mutex::new([None, None])),
                ev_done: std::array::from_fn(|_| Mutex::new([None, None])),
                o_ptrs: std::array::from_fn(|_| {
                    Mutex::new([std::ptr::null_mut(), std::ptr::null_mut()])
                }),
                lse_ptrs: std::array::from_fn(|_| {
                    Mutex::new([std::ptr::null_mut(), std::ptr::null_mut()])
                }),
                host_o: Mutex::new(None),
                host_lse: Mutex::new(None),
                hs_ready_epoch: std::array::from_fn(|_| [AtomicU64::new(0), AtomicU64::new(0)]),
                hs_h2d_done_epoch: std::array::from_fn(|_| [AtomicU64::new(0), AtomicU64::new(0)]),
                hs_reduce_done_epoch: std::array::from_fn(|_| [AtomicU64::new(0), AtomicU64::new(0)]),
                hs_ev_copy_done: std::array::from_fn(|_| Mutex::new([None, None])),
                hs_ev_reduce_done: std::array::from_fn(|_| Mutex::new([None, None])),
                hs_worker_shared: Mutex::new([None, None]),
                hs_faulted: AtomicBool::new(false),
            })
        }))
    }

    #[inline]
    fn abort_headsplit(&self) {
        self.hs_faulted.store(true, Ordering::Release);
        let workers = {
            let guard = self
                .hs_worker_shared
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            [
                guard[0].as_ref().and_then(Weak::upgrade),
                guard[1].as_ref().and_then(Weak::upgrade),
            ]
        };
        for shared in workers.into_iter().flatten() {
            let _mu = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            shared.cv.notify_all();
        }
    }
}

struct Dcp2HpTicketState {
    done: AtomicU8,
    err: Mutex<Option<String>>,
}

impl Dcp2HpTicketState {
    fn new() -> Self {
        Self {
            done: AtomicU8::new(0),
            err: Mutex::new(None),
        }
    }

    #[inline]
    fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire) != 0
    }

    fn finish_ok(&self, shared: &Dcp2HpWorkerShared) {
        let guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.done.store(1, Ordering::Release);
        shared.cv.notify_all();
        drop(guard);
    }

    fn finish_err(&self, shared: &Dcp2HpWorkerShared, msg: String) {
        *self.err.lock().unwrap_or_else(|e| e.into_inner()) = Some(msg);
        let guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.done.store(2, Ordering::Release);
        shared.cv.notify_all();
        drop(guard);
    }

    fn wait_queued(&self, shared: &Dcp2HpWorkerShared) -> Result<()> {
        let mut status = self.done.load(Ordering::Acquire);
        if status == 0 {
            for _ in 0..DCP2_HP_HANDOFF_SPINS {
                std::hint::spin_loop();
                status = self.done.load(Ordering::Acquire);
                if status != 0 {
                    break;
                }
            }
        }
        if status == 0 {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                status = self.done.load(Ordering::Acquire);
                if status != 0 {
                    break;
                }
                guard = shared.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        }
        if status == 2 {
            let msg = self
                .err
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
                .unwrap_or_else(|| "Dcp2Fp16Stage HostPinned worker failed".to_string());
            return Err(Sm75Error::Cuda { code: -1, msg });
        }
        Ok(())
    }
}

struct Dcp2HpRankContext {
    runtime: Arc<CudaRuntime>,
    dcp_rank: usize,
    device_id: i32,
    numa_node: i32,
    stream_d2h: HighPriorityCudaStream,
    stream_h2d: HighPriorityCudaStream,
    ev_in_ready: [Arc<CudaEvent>; 2],
    ev_d2h_done: [Arc<CudaEvent>; 2],
    ev_h2d_done: [Arc<CudaEvent>; 2],
    ev_reduce_done: [Arc<CudaEvent>; 2],
    o_buf_ptrs: [*mut c_void; 2],
    lse_buf_ptrs: [*mut c_void; 2],
    host_o_ptrs: [[*mut c_void; 2]; 2],
    host_lse_ptrs: [[*mut c_void; 2]; 2],
    group: Arc<Dcp2Fp16PairGroup>,
}

// SAFETY: CUDA streams/events and device/pinned staging pointers are synchronized across
// threads via happens-before queue/epoch/event handoffs and remain live until `hp_worker` joins.
unsafe impl Send for Dcp2HpRankContext {}
unsafe impl Sync for Dcp2HpRankContext {}

struct Dcp2HpJob {
    send_o: usize,
    send_lse: usize,
    o_bytes: usize,
    lse_bytes: usize,
    epoch: u64,
    slot: usize,
    ticket: Arc<Dcp2HpTicketState>,
}

struct Dcp2HpWorkerQueue {
    jobs: VecDeque<Dcp2HpJob>,
    shutdown: bool,
}

struct Dcp2HpWorkerShared {
    mu: Mutex<Dcp2HpWorkerQueue>,
    cv: Condvar,
    has_work: AtomicBool,
    shutdown_flag: AtomicBool,
    slot_in_ev_consumed: [AtomicU64; 2],
}

impl Dcp2HpWorkerShared {
    fn new(initial_epoch: u64) -> Self {
        Self {
            mu: Mutex::new(Dcp2HpWorkerQueue {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
            has_work: AtomicBool::new(false),
            shutdown_flag: AtomicBool::new(false),
            slot_in_ev_consumed: [AtomicU64::new(initial_epoch), AtomicU64::new(initial_epoch)],
        }
    }

    #[inline]
    fn mark_in_ev_consumed(&self, slot: usize, epoch: u64) {
        let prev = self.slot_in_ev_consumed[slot].load(Ordering::Relaxed);
        if epoch > prev {
            let guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
            let cur = self.slot_in_ev_consumed[slot].load(Ordering::Relaxed);
            if epoch > cur {
                self.slot_in_ev_consumed[slot].store(epoch, Ordering::Release);
            }
            self.cv.notify_all();
            drop(guard);
        }
    }

    fn wait_for_in_ev_consumed(
        &self,
        slot: usize,
        target_epoch: u64,
        faulted: &AtomicBool,
    ) -> Result<()> {
        if target_epoch == 0
            || self.slot_in_ev_consumed[slot].load(Ordering::Acquire) >= target_epoch
        {
            return Ok(());
        }
        for _ in 0..DCP2_HP_HANDOFF_SPINS {
            std::hint::spin_loop();
            if self.slot_in_ev_consumed[slot].load(Ordering::Acquire) >= target_epoch {
                return Ok(());
            }
            if faulted.load(Ordering::Acquire) || self.shutdown_flag.load(Ordering::Acquire) {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: "Dcp2Fp16Stage aborted while waiting for slot event reuse".to_string(),
                });
            }
        }
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        while self.slot_in_ev_consumed[slot].load(Ordering::Acquire) < target_epoch {
            if faulted.load(Ordering::Acquire) || guard.shutdown {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: "Dcp2Fp16Stage aborted while waiting for slot event reuse".to_string(),
                });
            }
            let (next_guard, _) = self
                .cv
                .wait_timeout(guard, Duration::from_millis(2))
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
        }
        Ok(())
    }
}

struct Dcp2HpBgWorker {
    shared: Arc<Dcp2HpWorkerShared>,
    handle: Option<JoinHandle<()>>,
}

impl Dcp2HpBgWorker {
    fn spawn(ctx: Arc<Dcp2HpRankContext>, initial_epoch: u64) -> Result<Self> {
        let shared = Arc::new(Dcp2HpWorkerShared::new(initial_epoch));
        let shared_bg = Arc::clone(&shared);
        let dcp_rank = ctx.dcp_rank;
        let handle = thread::Builder::new()
            .name(format!("sm75-dcp2hp-r{dcp_rank}"))
            .spawn(move || {
                let _ = bind_current_thread_to_numa_node(ctx.numa_node);
                let init_err = if !ctx.runtime.is_mock() {
                    ctx.runtime
                        .set_device(ctx.device_id)
                        .err()
                        .map(|e| format!("set_device({}) failed in dcp2hp r{dcp_rank}: {e}", ctx.device_id))
                } else {
                    None
                };
                let peer = 1 - dcp_rank;

                loop {
                    let job = {
                        if !shared_bg.has_work.load(Ordering::Acquire)
                            && !shared_bg.shutdown_flag.load(Ordering::Acquire)
                        {
                            for _ in 0..DCP2_HP_HANDOFF_SPINS {
                                if shared_bg.has_work.load(Ordering::Acquire)
                                    || shared_bg.shutdown_flag.load(Ordering::Acquire)
                                {
                                    break;
                                }
                                std::hint::spin_loop();
                            }
                        }
                        let mut guard = shared_bg.mu.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(j) = guard.jobs.pop_front() {
                                if guard.jobs.is_empty() && !guard.shutdown {
                                    shared_bg.has_work.store(false, Ordering::Release);
                                }
                                break Some(j);
                            }
                            if guard.shutdown {
                                break None;
                            }
                            shared_bg.has_work.store(false, Ordering::Release);
                            guard = shared_bg.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let Some(job) = job else {
                        break;
                    };
                    if let Some(ref msg) = init_err {
                        ctx.group.abort_headsplit();
                        shared_bg.mark_in_ev_consumed(job.slot, job.epoch);
                        job.ticket.finish_err(&shared_bg, msg.clone());
                        continue;
                    }
                    if ctx.group.hs_faulted.load(Ordering::Acquire) {
                        shared_bg.mark_in_ev_consumed(job.slot, job.epoch);
                        job.ticket.finish_err(
                            &shared_bg,
                            "Dcp2Fp16Stage aborted before job executed".to_string(),
                        );
                        continue;
                    }

                    let exec_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                        let s = job.slot;
                        let ep = job.epoch;

                        // 1. Slot reuse safety: wait for both ranks to finish H2D reads of `host_o[s]`
                        //    from `prev_ep = ep - 2` before overwriting `host_o[s][dcp_rank]`.
                        if ep > 2 {
                            let prev_ep = ep - 2;
                            fast_event_sync_event(&ctx.ev_h2d_done[s])?;
                            ctx.group.hs_h2d_done_epoch[s][dcp_rank]
                                .store(prev_ep, Ordering::Release);
                            wait_dcp2_epoch_abortable(
                                &ctx.group.hs_h2d_done_epoch[s][peer],
                                prev_ep,
                                &ctx.group.hs_faulted,
                                "dcp2_hp_hs_prev_h2d",
                            )?;
                        }

                        // 2. Fence high-priority `stream_d2h` on `ev_in_ready[s]`, release `ev_in_ready[s]`,
                        //    and enqueue 0.5x D2H of peer's `q_h` heads + `q_h` LSE slice.
                        ctx.stream_d2h.wait_event(&ctx.ev_in_ready[s])?;
                        shared_bg.mark_in_ev_consumed(s, ep);
                        ctx.stream_d2h.memcpy_d2h_async(
                            ctx.host_o_ptrs[s][dcp_rank],
                            job.send_o as *const c_void,
                            job.o_bytes,
                        )?;
                        ctx.stream_d2h.memcpy_d2h_async(
                            ctx.host_lse_ptrs[s][dcp_rank],
                            job.send_lse as *const c_void,
                            job.lse_bytes,
                        )?;
                        ctx.stream_d2h.record_event(&ctx.ev_d2h_done[s])?;

                        // 3. Wait for our 0.5x D2H to land in pinned host RAM and exchange readiness.
                        fast_event_sync_event(&ctx.ev_d2h_done[s])?;
                        ctx.group.hs_ready_epoch[s][dcp_rank].store(ep, Ordering::Release);
                        wait_dcp2_epoch_abortable(
                            &ctx.group.hs_ready_epoch[s][peer],
                            ep,
                            &ctx.group.hs_faulted,
                            "dcp2_hp_hs_peer_d2h",
                        )?;

                        // 4. Before overwriting `o_bufs[s]` / `lse_bufs[s]`, wait GPU-side on our own
                        //    prior merge kernel (`ev_reduce_done[s]`) from `ep - 2`.
                        if ep > 2 {
                            let prev_ep = ep - 2;
                            wait_dcp2_epoch_abortable(
                                &ctx.group.hs_reduce_done_epoch[s][dcp_rank],
                                prev_ep,
                                &ctx.group.hs_faulted,
                                "dcp2_hp_hs_prev_reduce",
                            )?;
                            ctx.stream_h2d.wait_event(&ctx.ev_reduce_done[s])?;
                        }

                        // 5. Enqueue 0.5x H2D of peer's `q_h` heads + `q_h` LSE slice onto high-priority
                        //    `stream_h2d` and record `ev_h2d_done[s]`.
                        ctx.stream_h2d.memcpy_h2d_async(
                            ctx.o_buf_ptrs[s],
                            ctx.host_o_ptrs[s][peer] as *const c_void,
                            job.o_bytes,
                        )?;
                        ctx.stream_h2d.memcpy_h2d_async(
                            ctx.lse_buf_ptrs[s],
                            ctx.host_lse_ptrs[s][peer] as *const c_void,
                            job.lse_bytes,
                        )?;
                        ctx.stream_h2d.record_event(&ctx.ev_h2d_done[s])?;
                        Ok::<(), Sm75Error>(())
                    }));

                    match exec_res {
                        Ok(Ok(())) => {
                            shared_bg.mark_in_ev_consumed(job.slot, job.epoch);
                            job.ticket.finish_ok(&shared_bg);
                        }
                        Ok(Err(err)) => {
                            ctx.group.abort_headsplit();
                            shared_bg.mark_in_ev_consumed(job.slot, job.epoch);
                            job.ticket.finish_err(&shared_bg, err.to_string());
                        }
                        Err(_) => {
                            ctx.group.abort_headsplit();
                            shared_bg.mark_in_ev_consumed(job.slot, job.epoch);
                            job.ticket.finish_err(
                                &shared_bg,
                                "sm75-dcp2hp worker panicked during head-split transfer"
                                    .to_string(),
                            );
                        }
                    }
                }
            })
            .map_err(|e| Sm75Error::Cuda {
                code: -1,
                msg: format!("failed to spawn Dcp2HpBgWorker(r{dcp_rank}): {e}"),
            })?;
        Ok(Self {
            shared,
            handle: Some(handle),
        })
    }

    fn shutdown(&mut self) {
        let pending = {
            let mut guard = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            self.shared.shutdown_flag.store(true, Ordering::Release);
            self.shared.has_work.store(true, Ordering::Release);
            let drained: Vec<Dcp2HpJob> = guard.jobs.drain(..).collect();
            self.shared.cv.notify_all();
            drained
        };
        for job in pending {
            self.shared.mark_in_ev_consumed(job.slot, job.epoch);
            job.ticket.finish_err(
                &self.shared,
                "Dcp2Fp16Stage shut down before job executed".to_string(),
            );
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for Dcp2HpBgWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Owned `'static` async completion ticket returned by
/// [`Dcp2Fp16Stage::submit_reduce_fp16_headsplit_chunk`].
/// Pass to [`Dcp2Fp16Stage::finish_reduce_fp16_headsplit_chunk`] (or
/// [`Dcp2Fp16Stage::drain_headsplit_ticket_on_error`] on early-return errors).
pub struct Dcp2Fp16HeadSplitTicket {
    dcp_rank: usize,
    slot: usize,
    epoch: u64,
    row_offset: usize,
    chunk_rows: usize,
    q_h: usize,
    own_o_chunk: *const c_void,
    own_lse_chunk: *const f32,
    is_noop: bool,
    async_state: Option<(Arc<Dcp2HpWorkerShared>, Arc<Dcp2HpTicketState>)>,
}

// SAFETY: Read-only device slice pointers + Arc ticket handles remain valid until
// `finish_reduce_fp16_headsplit_chunk` or `drain_headsplit_ticket_on_error` completes.
unsafe impl Send for Dcp2Fp16HeadSplitTicket {}

impl Dcp2Fp16HeadSplitTicket {
    #[inline]
    pub fn dcp_rank(&self) -> usize {
        self.dcp_rank
    }

    #[inline]
    pub fn slot(&self) -> usize {
        self.slot
    }

    #[inline]
    pub fn row_offset(&self) -> usize {
        self.row_offset
    }

    #[inline]
    pub fn chunk_rows(&self) -> usize {
        self.chunk_rows
    }

    #[inline]
    pub fn is_noop(&self) -> bool {
        self.is_noop
    }

    #[inline]
    pub fn is_ready(&self) -> bool {
        match &self.async_state {
            None => true,
            Some((_, state)) => state.is_done(),
        }
    }
}

/// Double-buffered lossless FP16 `local_o` + `float2` LSE stage supporting both legacy 8-head
/// `sm75_dcp2_a2a_lse_reduce_fp16_gated` and v0.2.2-beta10 half-traffic (`0.5x` PCIe bytes)
/// chunk-pipelined 4-head head-split async HostPinned / BAR1 UVA reduction.
pub struct Dcp2Fp16Stage {
    // Declared FIRST so `sm75-dcp2hp-r{dcp_rank}` joins cleanly before streams/buffers drop.
    hp_worker: Mutex<Option<Dcp2HpBgWorker>>,
    pub max_chunk_tokens: usize,
    pub use_host_pinned: bool,
    head_dim: usize,
    o_bufs: [DeviceBuffer; 2],
    lse_bufs: [DeviceBuffer; 2],
    ev_ready: [Arc<CudaEvent>; 2],
    ev_done: [Arc<CudaEvent>; 2],
    peer_o_ptrs: [[*mut c_void; 2]; 2],
    peer_lse_ptrs: [[*mut f32; 2]; 2],
    host_o_ptrs: [[*mut c_void; 2]; 2],
    host_lse_ptrs: [[*mut c_void; 2]; 2],
    peer_ev_ready: [Arc<CudaEvent>; 2],
    peer_ev_done: [Arc<CudaEvent>; 2],
    hp_ctx: Arc<Dcp2HpRankContext>,
    hs_peer_ev_copy_done: [Arc<CudaEvent>; 2],
    hs_peer_ev_reduce_done: [Arc<CudaEvent>; 2],
    group: Arc<Dcp2Fp16PairGroup>,
    epoch: AtomicU64,
    hs_epoch: AtomicU64,
}

unsafe impl Send for Dcp2Fp16Stage {}
unsafe impl Sync for Dcp2Fp16Stage {}

impl Dcp2Fp16Stage {
    pub const CHUNK_TOKENS: usize = 6144;

    #[allow(clippy::too_many_arguments)]
    pub fn allocate_and_register(
        runtime: &Arc<CudaRuntime>,
        dcp_rank: usize,
        dcp_device_ids: &[i32],
        total_dcp_heads: usize,
        head_dim: usize,
        use_host_pinned: bool,
        tp_sync: &TpSyncState,
        global_rank: usize,
    ) -> Result<Option<Self>> {
        Self::allocate_and_register_with_chunk_tokens(
            runtime,
            dcp_rank,
            dcp_device_ids,
            total_dcp_heads,
            head_dim,
            Self::CHUNK_TOKENS,
            use_host_pinned,
            tp_sync,
            global_rank,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn allocate_and_register_with_chunk_tokens(
        runtime: &Arc<CudaRuntime>,
        dcp_rank: usize,
        dcp_device_ids: &[i32],
        total_dcp_heads: usize,
        head_dim: usize,
        max_chunk_tokens: usize,
        use_host_pinned: bool,
        tp_sync: &TpSyncState,
        global_rank: usize,
    ) -> Result<Option<Self>> {
        if dcp_device_ids.len() != 2 || dcp_rank >= 2 || max_chunk_tokens == 0 {
            return Ok(None);
        }
        let hd = head_dim.max(1);
        let device_id = dcp_device_ids[dcp_rank];
        let numa_node = query_device_numa_node(runtime, device_id);
        let o_bytes = max_chunk_tokens * total_dcp_heads * hd * 2;
        let lse_bytes = max_chunk_tokens * total_dcp_heads * 2 * 4;
        let group = Dcp2Fp16PairGroup::get_or_init(dcp_device_ids);

        // Reset head-split epochs for this rank before barrier so reloads start cleanly at epoch 0.
        group.hs_faulted.store(false, Ordering::Release);
        for s in 0..2 {
            group.hs_ready_epoch[s][dcp_rank].store(0, Ordering::Release);
            group.hs_h2d_done_epoch[s][dcp_rank].store(0, Ordering::Release);
            group.hs_reduce_done_epoch[s][dcp_rank].store(0, Ordering::Release);
        }

        let init_res = (|| -> Result<(
            [DeviceBuffer; 2],
            [DeviceBuffer; 2],
            [Arc<CudaEvent>; 2],
            [Arc<CudaEvent>; 2],
            [[*mut c_void; 2]; 2],
            [[*mut c_void; 2]; 2],
            Arc<Dcp2HpRankContext>,
        )> {
            let o0 = runtime.alloc_device(o_bytes)?;
            let o1 = runtime.alloc_device(o_bytes)?;
            let l0 = runtime.alloc_device(lse_bytes)?;
            let l1 = runtime.alloc_device(lse_bytes)?;
            let er0 = Arc::new(runtime.create_event()?);
            let er1 = Arc::new(runtime.create_event()?);
            let ed0 = Arc::new(runtime.create_event()?);
            let ed1 = Arc::new(runtime.create_event()?);
            let hs_in0 = Arc::new(runtime.create_event()?);
            let hs_in1 = Arc::new(runtime.create_event()?);
            let hs_d2h0 = Arc::new(runtime.create_event()?);
            let hs_d2h1 = Arc::new(runtime.create_event()?);
            let hs_h2d0 = Arc::new(runtime.create_event()?);
            let hs_h2d1 = Arc::new(runtime.create_event()?);
            let hs_red0 = Arc::new(runtime.create_event()?);
            let hs_red1 = Arc::new(runtime.create_event()?);
            let stream_d2h = HighPriorityCudaStream::create(runtime, device_id)?;
            let stream_h2d = HighPriorityCudaStream::create(runtime, device_id)?;

            let (host_o_ptrs, host_lse_ptrs) = if use_host_pinned {
                let alloc_2x2 = |bytes: usize| -> Result<[[PinnedBuffer; 2]; 2]> {
                    Ok([
                        [
                            PinnedBuffer::new(Arc::clone(runtime), bytes)?,
                            PinnedBuffer::new(Arc::clone(runtime), bytes)?,
                        ],
                        [
                            PinnedBuffer::new(Arc::clone(runtime), bytes)?,
                            PinnedBuffer::new(Arc::clone(runtime), bytes)?,
                        ],
                    ])
                };
                let ho_ptrs = {
                    let mut ho = group.host_o.lock().unwrap_or_else(|e| e.into_inner());
                    if ho.as_ref().map_or(true, |b| b[0][0].len() < o_bytes) {
                        *ho = Some(alloc_2x2(o_bytes)?);
                    }
                    let b = ho.as_mut().unwrap();
                    [
                        [b[0][0].as_mut_ptr(), b[0][1].as_mut_ptr()],
                        [b[1][0].as_mut_ptr(), b[1][1].as_mut_ptr()],
                    ]
                };
                let hl_ptrs = {
                    let mut hl = group.host_lse.lock().unwrap_or_else(|e| e.into_inner());
                    if hl.as_ref().map_or(true, |b| b[0][0].len() < lse_bytes) {
                        *hl = Some(alloc_2x2(lse_bytes)?);
                    }
                    let b = hl.as_mut().unwrap();
                    [
                        [b[0][0].as_mut_ptr(), b[0][1].as_mut_ptr()],
                        [b[1][0].as_mut_ptr(), b[1][1].as_mut_ptr()],
                    ]
                };
                (ho_ptrs, hl_ptrs)
            } else {
                ([[std::ptr::null_mut(); 2]; 2], [[std::ptr::null_mut(); 2]; 2])
            };

            let o_buf_ptrs = [o0.raw_mut_ptr(), o1.raw_mut_ptr()];
            let lse_buf_ptrs = [l0.raw_mut_ptr(), l1.raw_mut_ptr()];
            {
                let mut g_o0 = group.o_ptrs[0].lock().unwrap_or_else(|e| e.into_inner());
                g_o0[dcp_rank] = o_buf_ptrs[0];
                let mut g_o1 = group.o_ptrs[1].lock().unwrap_or_else(|e| e.into_inner());
                g_o1[dcp_rank] = o_buf_ptrs[1];
                let mut g_l0 = group.lse_ptrs[0].lock().unwrap_or_else(|e| e.into_inner());
                g_l0[dcp_rank] = lse_buf_ptrs[0] as *mut f32;
                let mut g_l1 = group.lse_ptrs[1].lock().unwrap_or_else(|e| e.into_inner());
                g_l1[dcp_rank] = lse_buf_ptrs[1] as *mut f32;
                let mut g_er0 = group.ev_ready[0].lock().unwrap_or_else(|e| e.into_inner());
                g_er0[dcp_rank] = Some(Arc::clone(&er0));
                let mut g_er1 = group.ev_ready[1].lock().unwrap_or_else(|e| e.into_inner());
                g_er1[dcp_rank] = Some(Arc::clone(&er1));
                let mut g_ed0 = group.ev_done[0].lock().unwrap_or_else(|e| e.into_inner());
                g_ed0[dcp_rank] = Some(Arc::clone(&ed0));
                let mut g_ed1 = group.ev_done[1].lock().unwrap_or_else(|e| e.into_inner());
                g_ed1[dcp_rank] = Some(Arc::clone(&ed1));
                let mut g_hc0 = group.hs_ev_copy_done[0]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                g_hc0[dcp_rank] = Some(Arc::clone(&hs_h2d0));
                let mut g_hc1 = group.hs_ev_copy_done[1]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                g_hc1[dcp_rank] = Some(Arc::clone(&hs_h2d1));
                let mut g_hr0 = group.hs_ev_reduce_done[0]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                g_hr0[dcp_rank] = Some(Arc::clone(&hs_red0));
                let mut g_hr1 = group.hs_ev_reduce_done[1]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                g_hr1[dcp_rank] = Some(Arc::clone(&hs_red1));
            }
            let hp_ctx = Arc::new(Dcp2HpRankContext {
                runtime: Arc::clone(runtime),
                dcp_rank,
                device_id,
                numa_node,
                stream_d2h,
                stream_h2d,
                ev_in_ready: [hs_in0, hs_in1],
                ev_d2h_done: [hs_d2h0, hs_d2h1],
                ev_h2d_done: [hs_h2d0, hs_h2d1],
                ev_reduce_done: [hs_red0, hs_red1],
                o_buf_ptrs,
                lse_buf_ptrs,
                host_o_ptrs,
                host_lse_ptrs,
                group: Arc::clone(&group),
            });
            Ok((
                [o0, o1],
                [l0, l1],
                [er0, er1],
                [ed0, ed1],
                host_o_ptrs,
                host_lse_ptrs,
                hp_ctx,
            ))
        })();

        if !tp_sync.barrier_all_ok(global_rank as u32, init_res.is_ok()) {
            let _ = init_res?;
            return Ok(None);
        }
        let (o_bufs, lse_bufs, ev_ready, ev_done, host_o_ptrs, host_lse_ptrs, hp_ctx) = init_res?;

        let peer = 1 - dcp_rank;
        let peer_o0 = *group.o_ptrs[0].lock().unwrap_or_else(|e| e.into_inner());
        let peer_o1 = *group.o_ptrs[1].lock().unwrap_or_else(|e| e.into_inner());
        let peer_l0 = *group.lse_ptrs[0].lock().unwrap_or_else(|e| e.into_inner());
        let peer_l1 = *group.lse_ptrs[1].lock().unwrap_or_else(|e| e.into_inner());
        let peer_er0 = group.ev_ready[0]
            .lock()
            .unwrap_or_else(|e| e.into_inner())[peer]
            .clone();
        let peer_er1 = group.ev_ready[1]
            .lock()
            .unwrap_or_else(|e| e.into_inner())[peer]
            .clone();
        let peer_ed0 = group.ev_done[0]
            .lock()
            .unwrap_or_else(|e| e.into_inner())[peer]
            .clone();
        let peer_ed1 = group.ev_done[1]
            .lock()
            .unwrap_or_else(|e| e.into_inner())[peer]
            .clone();
        let peer_hc0 = group.hs_ev_copy_done[0]
            .lock()
            .unwrap_or_else(|e| e.into_inner())[peer]
            .clone();
        let peer_hc1 = group.hs_ev_copy_done[1]
            .lock()
            .unwrap_or_else(|e| e.into_inner())[peer]
            .clone();
        let peer_hr0 = group.hs_ev_reduce_done[0]
            .lock()
            .unwrap_or_else(|e| e.into_inner())[peer]
            .clone();
        let peer_hr1 = group.hs_ev_reduce_done[1]
            .lock()
            .unwrap_or_else(|e| e.into_inner())[peer]
            .clone();

        let (
            Some(per0),
            Some(per1),
            Some(ped0),
            Some(ped1),
            Some(phc0),
            Some(phc1),
            Some(phr0),
            Some(phr1),
        ) = (
            peer_er0, peer_er1, peer_ed0, peer_ed1, peer_hc0, peer_hc1, peer_hr0, peer_hr1,
        )
        else {
            return Ok(None);
        };
        if peer_o0.iter().any(|p| p.is_null())
            || peer_o1.iter().any(|p| p.is_null())
            || peer_l0.iter().any(|p| p.is_null())
            || peer_l1.iter().any(|p| p.is_null())
        {
            return Ok(None);
        }

        Ok(Some(Self {
            hp_worker: Mutex::new(None),
            max_chunk_tokens,
            use_host_pinned,
            head_dim: hd,
            o_bufs,
            lse_bufs,
            ev_ready,
            ev_done,
            peer_o_ptrs: [peer_o0, peer_o1],
            peer_lse_ptrs: [peer_l0, peer_l1],
            host_o_ptrs,
            host_lse_ptrs,
            peer_ev_ready: [per0, per1],
            peer_ev_done: [ped0, ped1],
            hp_ctx,
            hs_peer_ev_copy_done: [phc0, phc1],
            hs_peer_ev_reduce_done: [phr0, phr1],
            group,
            epoch: AtomicU64::new(0),
            hs_epoch: AtomicU64::new(0),
        }))
    }

    fn get_or_spawn_hp_worker(&self, initial_epoch: u64) -> Result<Arc<Dcp2HpWorkerShared>> {
        let mut guard = self.hp_worker.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(worker) = guard.as_ref() {
            return Ok(Arc::clone(&worker.shared));
        }
        let worker = Dcp2HpBgWorker::spawn(Arc::clone(&self.hp_ctx), initial_epoch)?;
        let shared = Arc::clone(&worker.shared);
        {
            let mut reg = self
                .group
                .hs_worker_shared
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            reg[self.hp_ctx.dcp_rank] = Some(Arc::downgrade(&shared));
        }
        *guard = Some(worker);
        Ok(shared)
    }

    /// Signal an unrecoverable head-split DCP2 fault so any peer waiting on epoch gates or
    /// worker event-handoff condvars wakes immediately with `Err`.
    #[inline]
    pub fn abort_headsplit(&self) {
        self.group.abort_headsplit();
    }

    /// Return `true` when this stage can execute 4-head head-split half-traffic reduction via
    /// `sm75_dcp2_pair_p2p_lse_fp16_gated` (or MockCpu reference).
    #[inline]
    pub fn can_reduce_fp16_headsplit(&self, runtime: &CudaRuntime, aot: &Sm75AotLibrary) -> bool {
        runtime.is_mock() || aot.has_dcp2_pair_p2p_lse_fp16_gated()
    }

    /// Submit one head-split chunk `[row_offset .. row_offset + chunk_rows)` for asynchronous
    /// half-traffic (`0.5x` PCIe bytes) DCP2 exchange across BOTH HostPinned (`use_host_pinned ==
    /// true`, offloaded to `sm75-dcp2hp-r{dcp_rank}` on high-priority `stream_d2h`/`stream_h2d`)
    /// AND BAR1 UVA (`use_host_pinned == false`, async copy on high-priority `stream_d2h`).
    ///
    /// Head-split layout (`q_h = total_dcp_heads / 2`):
    /// - `local_o_headsplit_fp16`: FP16 `[2, total_rows, q_h, head_dim]`
    /// - `local_lse_headsplit_f32_2`: FP32 `[2, total_rows, q_h, 2]`
    ///
    /// Each rank transfers ONLY its peer's slice `(1 - dcp_rank)` (`q_h` heads = `0.5x` bytes!)
    /// and returns immediately so `chunk k+1`'s `qsa_flash` runs concurrently on `stream`.
    ///
    /// # Safety
    /// Device pointers must remain valid on `dcp_rank`'s GPU until
    /// [`Self::finish_reduce_fp16_headsplit_chunk`] (or [`Self::drain_headsplit_ticket_on_error`])
    /// and `stream` finish. MUST NOT be called during CUDA Graph capture.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit_reduce_fp16_headsplit_chunk(
        &self,
        stream: &CudaStream,
        dcp_rank: usize,
        local_o_headsplit_fp16: *const c_void,
        local_lse_headsplit_f32_2: *const f32,
        total_rows: usize,
        row_offset: usize,
        chunk_rows: usize,
        total_dcp_heads: usize,
    ) -> Result<Dcp2Fp16HeadSplitTicket> {
        if is_thread_local_capture_active() {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: "Dcp2Fp16Stage::submit_reduce_fp16_headsplit_chunk cannot run inside CUDA Graph capture".into(),
            });
        }
        if dcp_rank >= 2 {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2Fp16Stage::submit_reduce_fp16_headsplit_chunk dcp_rank={dcp_rank} >= 2"
            )));
        }
        if total_dcp_heads < 2 || (total_dcp_heads & 1) != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2Fp16Stage::submit_reduce_fp16_headsplit_chunk invalid total_dcp_heads={total_dcp_heads}"
            )));
        }
        let q_h = total_dcp_heads / 2;
        if chunk_rows == 0 {
            return Ok(Dcp2Fp16HeadSplitTicket {
                dcp_rank,
                slot: 0,
                epoch: 0,
                row_offset,
                chunk_rows: 0,
                q_h,
                own_o_chunk: std::ptr::null(),
                own_lse_chunk: std::ptr::null(),
                is_noop: true,
                async_state: None,
            });
        }
        if chunk_rows > self.max_chunk_tokens {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2Fp16Stage::submit_reduce_fp16_headsplit_chunk chunk_rows={chunk_rows} > max_chunk_tokens={}",
                self.max_chunk_tokens
            )));
        }
        let end_row = row_offset.checked_add(chunk_rows).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "Dcp2Fp16Stage::submit_reduce_fp16_headsplit_chunk row_offset overflow".into(),
            )
        })?;
        if end_row > total_rows {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2Fp16Stage::submit_reduce_fp16_headsplit_chunk row range {row_offset}..{end_row} exceeds total_rows={total_rows}"
            )));
        }
        if local_o_headsplit_fp16.is_null() || local_lse_headsplit_f32_2.is_null() {
            return Err(Sm75Error::InvalidConfig(
                "Dcp2Fp16Stage::submit_reduce_fp16_headsplit_chunk null pointer".into(),
            ));
        }

        let peer = 1 - dcp_rank;
        let hd = self.head_dim;
        let q_o_row_bytes = q_h * hd * 2;
        let q_lse_row_elems = q_h * 2;
        let o_bytes = chunk_rows * q_o_row_bytes;
        let lse_bytes = chunk_rows * q_lse_row_elems * 4;

        let own_o_chunk = (local_o_headsplit_fp16 as *const u8)
            .add((dcp_rank * total_rows + row_offset) * q_o_row_bytes)
            as *const c_void;
        let own_lse_chunk =
            local_lse_headsplit_f32_2.add((dcp_rank * total_rows + row_offset) * q_lse_row_elems);
        let send_o_chunk = (local_o_headsplit_fp16 as *const u8)
            .add((peer * total_rows + row_offset) * q_o_row_bytes)
            as *const c_void;
        let send_lse_chunk =
            local_lse_headsplit_f32_2.add((peer * total_rows + row_offset) * q_lse_row_elems);

        let ep = self.hs_epoch.fetch_add(1, Ordering::Relaxed) + 1;
        let slot = (ep as usize) & 1;

        if self.use_host_pinned {
            let shared = self.get_or_spawn_hp_worker(ep.saturating_sub(1))?;
            if ep > 2 {
                if let Err(err) =
                    shared.wait_for_in_ev_consumed(slot, ep - 2, &self.group.hs_faulted)
                {
                    self.group.abort_headsplit();
                    return Err(err);
                }
            }
            if let Err(err) = self.hp_ctx.ev_in_ready[slot].record(stream) {
                self.group.abort_headsplit();
                return Err(err);
            }
            let ticket = Arc::new(Dcp2HpTicketState::new());
            {
                let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
                guard.jobs.push_back(Dcp2HpJob {
                    send_o: send_o_chunk as usize,
                    send_lse: send_lse_chunk as usize,
                    o_bytes,
                    lse_bytes,
                    epoch: ep,
                    slot,
                    ticket: Arc::clone(&ticket),
                });
                shared.has_work.store(true, Ordering::Release);
                shared.cv.notify_all();
            }
            return Ok(Dcp2Fp16HeadSplitTicket {
                dcp_rank,
                slot,
                epoch: ep,
                row_offset,
                chunk_rows,
                q_h,
                own_o_chunk,
                own_lse_chunk,
                is_noop: false,
                async_state: Some((shared, ticket)),
            });
        }

        // BAR1 UVA path (`use_host_pinned == false`): async half-traffic D2D onto high-priority
        // `stream_d2h` into peer-visible `o_bufs[slot]` / `lse_bufs[slot]`.
        let step_res: Result<()> = (|| {
            if ep > 2 {
                let prev_ep = ep - 2;
                wait_dcp2_epoch_abortable(
                    &self.group.hs_reduce_done_epoch[slot][peer],
                    prev_ep,
                    &self.group.hs_faulted,
                    "dcp2_uva_hs_prev_reduce",
                )?;
                self.hp_ctx
                    .stream_d2h
                    .wait_event(&self.hs_peer_ev_reduce_done[slot])?;
            }
            self.hp_ctx.ev_in_ready[slot].record(stream)?;
            self.hp_ctx
                .stream_d2h
                .wait_event(&self.hp_ctx.ev_in_ready[slot])?;
            self.hp_ctx
                .stream_d2h
                .memcpy_d2d_async(self.o_bufs[slot].raw_mut_ptr(), send_o_chunk, o_bytes)?;
            self.hp_ctx.stream_d2h.memcpy_d2d_async(
                self.lse_bufs[slot].raw_mut_ptr(),
                send_lse_chunk as *const c_void,
                lse_bytes,
            )?;
            self.hp_ctx
                .stream_d2h
                .record_event(&self.hp_ctx.ev_h2d_done[slot])?;
            self.group.hs_ready_epoch[slot][dcp_rank].store(ep, Ordering::Release);
            Ok(())
        })();
        if let Err(err) = step_res {
            self.group.abort_headsplit();
            return Err(err);
        }

        Ok(Dcp2Fp16HeadSplitTicket {
            dcp_rank,
            slot,
            epoch: ep,
            row_offset,
            chunk_rows,
            q_h,
            own_o_chunk,
            own_lse_chunk,
            is_noop: false,
            async_state: None,
        })
    }

    /// Complete a head-split chunk submitted by [`Self::submit_reduce_fp16_headsplit_chunk`]:
    /// fences `stream` on half-traffic peer arrival, launches lossless FP32 LSE merge + optional
    /// fused `sigmoid(gate)` (`sm75_dcp2_pair_p2p_lse_fp16_gated` with `num_q_heads = q_h,
    /// group_offset = 0, group_count = q_h`) into `out_fp16[row_offset .. row_offset + chunk_rows]`,
    /// and releases the ping-pong staging slot.
    ///
    /// # Safety
    /// `gate_fp16` (if non-null) and `out_fp16` must be valid for `row_offset + chunk_rows` rows
    /// on `dcp_rank`'s GPU.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn finish_reduce_fp16_headsplit_chunk(
        &self,
        runtime: &CudaRuntime,
        aot: &Sm75AotLibrary,
        stream: &CudaStream,
        ticket: Dcp2Fp16HeadSplitTicket,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
    ) -> Result<()> {
        self.finish_reduce_fp16_headsplit_chunk_opt(
            runtime,
            Some(aot),
            stream,
            ticket,
            gate_fp16,
            out_fp16,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn finish_reduce_fp16_headsplit_chunk_opt(
        &self,
        runtime: &CudaRuntime,
        aot: Option<&Sm75AotLibrary>,
        stream: &CudaStream,
        ticket: Dcp2Fp16HeadSplitTicket,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
    ) -> Result<()> {
        if ticket.is_noop || ticket.chunk_rows == 0 {
            return Ok(());
        }
        let dcp_rank = ticket.dcp_rank;
        let peer = 1 - dcp_rank;
        let slot = ticket.slot;
        let ep = ticket.epoch;
        let q_h = ticket.q_h;
        let hd = self.head_dim;
        let out_row_bytes = q_h * hd * 2;
        let gate_chunk = if gate_fp16.is_null() {
            std::ptr::null()
        } else {
            (gate_fp16 as *const u8).add(ticket.row_offset * out_row_bytes) as *const c_void
        };
        let out_chunk =
            (out_fp16 as *mut u8).add(ticket.row_offset * out_row_bytes) as *mut c_void;

        let step_res: Result<()> = (|| {
            let (peer_o_ptr, peer_lse_ptr) = if let Some((shared, state)) = ticket.async_state {
                // HostPinned async path: worker already synced D2H + queued H2D + recorded `ev_h2d_done[slot]`.
                state.wait_queued(&shared)?;
                stream.wait_event(&self.hp_ctx.ev_h2d_done[slot])?;
                (
                    self.o_bufs[slot].raw_mut_ptr() as *const c_void,
                    self.lse_bufs[slot].raw_mut_ptr() as *const f32,
                )
            } else {
                // BAR1 UVA path: wait for peer's half-traffic D2D copy into its peer-visible staging buffer.
                wait_dcp2_epoch_abortable(
                    &self.group.hs_ready_epoch[slot][peer],
                    ep,
                    &self.group.hs_faulted,
                    "dcp2_uva_hs_peer_ready",
                )?;
                stream.wait_event(&self.hs_peer_ev_copy_done[slot])?;
                (
                    self.peer_o_ptrs[slot][peer] as *const c_void,
                    self.peer_lse_ptrs[slot][peer] as *const f32,
                )
            };

            if runtime.is_mock() {
                dcp2_pair_lse_fp16_gated_cpu_ref(
                    ticket.own_o_chunk,
                    ticket.own_lse_chunk,
                    peer_o_ptr,
                    peer_lse_ptr,
                    gate_chunk,
                    out_chunk,
                    ticket.chunk_rows,
                    q_h,
                    hd,
                    0,
                    q_h,
                );
            } else {
                let aot_lib = aot.ok_or_else(|| {
                    Sm75Error::Internal(
                        "missing Sm75AotLibrary for Dcp2Fp16Stage head-split CUDA merge".into(),
                    )
                })?;
                aot_lib.dcp2_pair_p2p_lse_fp16_gated(
                    ticket.own_o_chunk,
                    ticket.own_lse_chunk,
                    peer_o_ptr,
                    peer_lse_ptr,
                    gate_chunk,
                    out_chunk,
                    ticket.chunk_rows as i32,
                    q_h as i32,
                    hd as i32,
                    0,
                    q_h as i32,
                    stream.raw(),
                )?;
            }

            self.hp_ctx.ev_reduce_done[slot].record(stream)?;
            self.group.hs_reduce_done_epoch[slot][dcp_rank].store(ep, Ordering::Release);
            if !self.use_host_pinned {
                // Ensure our outbound D2D copy finished reading `local_o_headsplit_fp16` before arena restore.
                stream.wait_event(&self.hp_ctx.ev_h2d_done[slot])?;
            }
            Ok(())
        })();
        if let Err(err) = step_res {
            self.group.abort_headsplit();
            let _ = self.hp_ctx.stream_d2h.synchronize();
            let _ = self.hp_ctx.stream_h2d.synchronize();
            return Err(err);
        }
        Ok(())
    }

    /// Best-effort error-path drain for an un-finished [`Dcp2Fp16HeadSplitTicket`]: signals peer
    /// abort, drains the HostPinned background worker if active, and synchronizes DMA streams so
    /// no dangling transfers touch reclaimed `StaticArena` memory.
    pub fn drain_headsplit_ticket_on_error(&self, ticket: Dcp2Fp16HeadSplitTicket) {
        if ticket.is_noop {
            return;
        }
        self.group.abort_headsplit();
        if let Some((shared, state)) = ticket.async_state {
            let _ = state.wait_queued(&shared);
        }
        let _ = self.hp_ctx.stream_d2h.synchronize();
        let _ = self.hp_ctx.stream_h2d.synchronize();
    }

    /// Convenience full-tensor half-traffic head-split reduce auto-chunking `total_rows` by
    /// `max_chunk_tokens` using 2-slot ping-pong (`submit` + `finish`).
    ///
    /// # Safety
    /// All non-null device pointers must be valid for `total_rows` rows on `dcp_rank`'s GPU.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn reduce_fp16_headsplit_gated(
        &self,
        runtime: &CudaRuntime,
        aot: &Sm75AotLibrary,
        stream: &CudaStream,
        dcp_rank: usize,
        local_o_headsplit_fp16: *const c_void,
        local_lse_headsplit_f32_2: *const f32,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
        total_rows: usize,
        total_dcp_heads: usize,
    ) -> Result<()> {
        if total_rows == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        let mut pending: Option<Dcp2Fp16HeadSplitTicket> = None;
        while off < total_rows {
            let ct = (total_rows - off).min(self.max_chunk_tokens);
            let next_tk = match self.submit_reduce_fp16_headsplit_chunk(
                stream,
                dcp_rank,
                local_o_headsplit_fp16,
                local_lse_headsplit_f32_2,
                total_rows,
                off,
                ct,
                total_dcp_heads,
            ) {
                Ok(tk) => tk,
                Err(err) => {
                    if let Some(prev) = pending.take() {
                        self.drain_headsplit_ticket_on_error(prev);
                    }
                    return Err(err);
                }
            };
            if let Some(prev) = pending.replace(next_tk) {
                if let Err(err) = self.finish_reduce_fp16_headsplit_chunk(
                    runtime, aot, stream, prev, gate_fp16, out_fp16,
                ) {
                    if let Some(rem) = pending.take() {
                        self.drain_headsplit_ticket_on_error(rem);
                    }
                    return Err(err);
                }
            }
            off += ct;
        }
        if let Some(last) = pending.take() {
            self.finish_reduce_fp16_headsplit_chunk(
                runtime, aot, stream, last, gate_fp16, out_fp16,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// Device pointers must be valid for `num_queries` rows on `dcp_rank`'s GPU.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn reduce_fp16_gated(
        &self,
        runtime: &CudaRuntime,
        aot: &Sm75AotLibrary,
        stream: &CudaStream,
        dcp_rank: usize,
        local_o_fp16: *const c_void,
        local_lse_f32_2: *const f32,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
        num_queries: usize,
        total_dcp_heads: usize,
    ) -> Result<()> {
        if num_queries == 0 {
            return Ok(());
        }
        let peer = 1 - dcp_rank;
        let q_h = total_dcp_heads / 2;
        let hd = self.head_dim;

        if self.use_host_pinned {
            let mut cur_off = 0usize;
            let mut cur_ct = num_queries.min(self.max_chunk_tokens);
            let mut cur_ep = self.epoch.fetch_add(1, Ordering::Relaxed) + 1;
            let mut cur_slot = (cur_ep as usize) & 1;

            if cur_ep > 2 {
                let prev_ep = cur_ep - 2;
                fast_event_sync_event(&self.ev_done[cur_slot])?;
                self.group.done_epoch[cur_slot][dcp_rank].store(prev_ep, Ordering::Release);
                while self.group.done_epoch[cur_slot][peer].load(Ordering::Acquire) < prev_ep {
                    std::hint::spin_loop();
                }
            }
            {
                let o_bytes = cur_ct * total_dcp_heads * hd * 2;
                let lse_bytes = cur_ct * total_dcp_heads * 2 * 4;
                let o_src = (local_o_fp16 as *const u8).add(cur_off * total_dcp_heads * hd * 2)
                    as *const c_void;
                let lse_src =
                    local_lse_f32_2.add(cur_off * total_dcp_heads * 2) as *const c_void;
                let dst_ho = std::slice::from_raw_parts_mut(
                    self.host_o_ptrs[cur_slot][dcp_rank] as *mut u8,
                    o_bytes,
                );
                let dst_hl = std::slice::from_raw_parts_mut(
                    self.host_lse_ptrs[cur_slot][dcp_rank] as *mut u8,
                    lse_bytes,
                );
                runtime.memcpy_d2h_async(dst_ho, o_src, stream)?;
                runtime.memcpy_d2h_async(dst_hl, lse_src, stream)?;
                self.ev_ready[cur_slot].record(stream)?;
            }

            loop {
                let o_bytes = cur_ct * total_dcp_heads * hd * 2;
                let lse_bytes = cur_ct * total_dcp_heads * 2 * 4;
                let o_src = (local_o_fp16 as *const u8).add(cur_off * total_dcp_heads * hd * 2)
                    as *const c_void;
                let lse_src =
                    local_lse_f32_2.add(cur_off * total_dcp_heads * 2) as *const c_void;

                fast_event_sync_event(&self.ev_ready[cur_slot])?;
                self.group.ready_epoch[cur_slot][dcp_rank].store(cur_ep, Ordering::Release);
                while self.group.ready_epoch[cur_slot][peer].load(Ordering::Acquire) < cur_ep {
                    std::hint::spin_loop();
                }

                let src_peer_ho = std::slice::from_raw_parts(
                    self.host_o_ptrs[cur_slot][peer] as *const u8,
                    o_bytes,
                );
                let src_peer_hl = std::slice::from_raw_parts(
                    self.host_lse_ptrs[cur_slot][peer] as *const u8,
                    lse_bytes,
                );
                runtime.memcpy_h2d_async(
                    self.o_bufs[cur_slot].raw_mut_ptr(),
                    src_peer_ho,
                    stream,
                )?;
                runtime.memcpy_h2d_async(
                    self.lse_bufs[cur_slot].raw_mut_ptr(),
                    src_peer_hl,
                    stream,
                )?;
                self.ev_done[cur_slot].record(stream)?;

                let next_off = cur_off + cur_ct;
                let next_state = if next_off < num_queries {
                    let next_ct = (num_queries - next_off).min(self.max_chunk_tokens);
                    let next_ep = self.epoch.fetch_add(1, Ordering::Relaxed) + 1;
                    let next_slot = (next_ep as usize) & 1;
                    if next_ep > 2 {
                        let prev_ep = next_ep - 2;
                        fast_event_sync_event(&self.ev_done[next_slot])?;
                        self.group.done_epoch[next_slot][dcp_rank]
                            .store(prev_ep, Ordering::Release);
                        while self.group.done_epoch[next_slot][peer].load(Ordering::Acquire)
                            < prev_ep
                        {
                            std::hint::spin_loop();
                        }
                    }
                    let next_o_bytes = next_ct * total_dcp_heads * hd * 2;
                    let next_lse_bytes = next_ct * total_dcp_heads * 2 * 4;
                    let next_o_src = (local_o_fp16 as *const u8)
                        .add(next_off * total_dcp_heads * hd * 2)
                        as *const c_void;
                    let next_lse_src =
                        local_lse_f32_2.add(next_off * total_dcp_heads * 2) as *const c_void;
                    let dst_ho = std::slice::from_raw_parts_mut(
                        self.host_o_ptrs[next_slot][dcp_rank] as *mut u8,
                        next_o_bytes,
                    );
                    let dst_hl = std::slice::from_raw_parts_mut(
                        self.host_lse_ptrs[next_slot][dcp_rank] as *mut u8,
                        next_lse_bytes,
                    );
                    runtime.memcpy_d2h_async(dst_ho, next_o_src, stream)?;
                    runtime.memcpy_d2h_async(dst_hl, next_lse_src, stream)?;
                    self.ev_ready[next_slot].record(stream)?;
                    Some((next_off, next_ct, next_ep, next_slot))
                } else {
                    None
                };

                let mut local_o_ptrs = [std::ptr::null_mut::<c_void>(); 2];
                let mut local_lse_ptrs = [std::ptr::null_mut::<f32>(); 2];
                local_o_ptrs[dcp_rank] = o_src as *mut c_void;
                local_o_ptrs[peer] = self.o_bufs[cur_slot].raw_mut_ptr();
                local_lse_ptrs[dcp_rank] = lse_src as *mut f32;
                local_lse_ptrs[peer] = self.lse_bufs[cur_slot].raw_mut_ptr() as *mut f32;

                let gate_chunk = if gate_fp16.is_null() {
                    std::ptr::null()
                } else {
                    (gate_fp16 as *const u8).add(cur_off * q_h * hd * 2) as *const c_void
                };
                let out_chunk =
                    (out_fp16 as *mut u8).add(cur_off * q_h * hd * 2) as *mut c_void;
                aot.dcp2_a2a_lse_reduce_fp16_gated(
                    local_o_ptrs.as_ptr(),
                    local_lse_ptrs.as_ptr(),
                    gate_chunk,
                    out_chunk,
                    dcp_rank as i32,
                    cur_ct as i32,
                    total_dcp_heads as i32,
                    hd as i32,
                    0,
                    0,
                    stream.raw(),
                )?;

                if let Some((no, nc, ne, ns)) = next_state {
                    cur_off = no;
                    cur_ct = nc;
                    cur_ep = ne;
                    cur_slot = ns;
                } else {
                    break;
                }
            }
            return Ok(());
        }

        let mut off = 0usize;
        while off < num_queries {
            let ct = (num_queries - off).min(self.max_chunk_tokens);
            let ep = self.epoch.fetch_add(1, Ordering::Relaxed) + 1;
            let slot = (ep as usize) & 1;

            if ep > 2 {
                let prev_ep = ep - 2;
                while self.group.done_epoch[slot][peer].load(Ordering::Acquire) < prev_ep {
                    std::hint::spin_loop();
                }
                stream.wait_event(&self.peer_ev_done[slot])?;
            }

            let o_src =
                (local_o_fp16 as *const u8).add(off * total_dcp_heads * hd * 2) as *const c_void;
            let lse_src = local_lse_f32_2.add(off * total_dcp_heads * 2) as *const c_void;
            runtime.memcpy_d2d_async(
                self.o_bufs[slot].raw_mut_ptr(),
                o_src,
                ct * total_dcp_heads * hd * 2,
                stream,
            )?;
            runtime.memcpy_d2d_async(
                self.lse_bufs[slot].raw_mut_ptr(),
                lse_src,
                ct * total_dcp_heads * 2 * 4,
                stream,
            )?;
            self.ev_ready[slot].record(stream)?;
            self.group.ready_epoch[slot][dcp_rank].store(ep, Ordering::Release);
            while self.group.ready_epoch[slot][peer].load(Ordering::Acquire) < ep {
                std::hint::spin_loop();
            }
            stream.wait_event(&self.peer_ev_ready[slot])?;

            let gate_chunk = if gate_fp16.is_null() {
                std::ptr::null()
            } else {
                (gate_fp16 as *const u8).add(off * q_h * hd * 2) as *const c_void
            };
            let out_chunk = (out_fp16 as *mut u8).add(off * q_h * hd * 2) as *mut c_void;
            aot.dcp2_a2a_lse_reduce_fp16_gated(
                self.peer_o_ptrs[slot].as_ptr(),
                self.peer_lse_ptrs[slot].as_ptr(),
                gate_chunk,
                out_chunk,
                dcp_rank as i32,
                ct as i32,
                total_dcp_heads as i32,
                hd as i32,
                0,
                0,
                stream.raw(),
            )?;

            self.ev_done[slot].record(stream)?;
            self.group.done_epoch[slot][dcp_rank].store(ep, Ordering::Release);
            off += ct;
        }
        Ok(())
    }
}

/// Owned `'static` async completion ticket returned by
/// [`UnifiedDcpStage::submit_reduce_fp16_headsplit_chunk`].
pub enum UnifiedDcpHeadSplitTicket {
    PeerCe(Dcp2PeerCeHeadSplitTicket),
    LegacyPair(Dcp2Fp16HeadSplitTicket),
}

// SAFETY: Both variants are `Send`.
unsafe impl Send for UnifiedDcpHeadSplitTicket {}

impl UnifiedDcpHeadSplitTicket {
    #[inline]
    pub fn dcp_rank(&self) -> usize {
        match self {
            Self::PeerCe(tk) => tk.dcp_rank(),
            Self::LegacyPair(tk) => tk.dcp_rank(),
        }
    }

    #[inline]
    pub fn slot(&self) -> usize {
        match self {
            Self::PeerCe(tk) => tk.slot(),
            Self::LegacyPair(tk) => tk.slot(),
        }
    }

    #[inline]
    pub fn row_offset(&self) -> usize {
        match self {
            Self::PeerCe(tk) => tk.row_offset(),
            Self::LegacyPair(tk) => tk.row_offset(),
        }
    }

    #[inline]
    pub fn chunk_rows(&self) -> usize {
        match self {
            Self::PeerCe(tk) => tk.chunk_rows(),
            Self::LegacyPair(tk) => tk.chunk_rows(),
        }
    }

    #[inline]
    pub fn is_noop(&self) -> bool {
        match self {
            Self::PeerCe(tk) => tk.is_noop(),
            Self::LegacyPair(tk) => tk.is_noop(),
        }
    }
}

/// Generalized DCP (`dcp in {2, 4}`) stage supporting Wave 0's `Dcp2PeerCeStage` (zero-host-DDR4
/// peer CE-DMA for both `dcp == 2` and `dcp == 4`) and fallback `Dcp2Fp16Stage`.
pub enum UnifiedDcpStage {
    PeerCe(Arc<Dcp2PeerCeStage>),
    LegacyPair(Dcp2Fp16Stage),
}

impl UnifiedDcpStage {
    /// Initialize the fastest supported DCP (`dcp in {2, 4}`) stage for `dcp_device_ids`.
    #[allow(clippy::too_many_arguments)]
    pub fn init_for_group(
        runtime: &Arc<CudaRuntime>,
        aot: &Sm75AotLibrary,
        dcp_rank: usize,
        dcp_device_ids: &[i32],
        total_dcp_heads: usize,
        head_dim: usize,
        intra_pix_p2p: bool,
        all_pairs_p2p: bool,
        switch_full_mesh: bool,
        allow_legacy_pair: bool,
        tp_sync: &TpSyncState,
        global_rank: usize,
    ) -> Result<Option<Self>> {
        let dcp = dcp_device_ids.len();
        if !matches!(dcp, 2 | 4) {
            return Ok(None);
        }
        let _ = init_c202_aot_symbols(aot);
        let want_peer_ce =
            Dcp2PeerCeStage::should_enable(dcp, intra_pix_p2p, all_pairs_p2p, runtime.is_mock());
        if tp_sync.barrier_all_ok(global_rank as u32, want_peer_ce) {
            let peer_ce_res = Dcp2PeerCeStage::get_or_init_for_group(
                runtime,
                dcp_device_ids,
                total_dcp_heads,
                head_dim,
            );
            if tp_sync.barrier_all_ok(global_rank as u32, peer_ce_res.is_ok()) {
                return Ok(Some(Self::PeerCe(peer_ce_res?)));
            }
            if let Err(ref err) = peer_ce_res {
                tracing::warn!(
                    global_rank,
                    dcp_rank,
                    dcp,
                    error = %err,
                    "UnifiedDcpStage PeerCe init failed on >=1 TP rank; falling through cleanly"
                );
            }
        }
        if allow_legacy_pair && dcp == 2 {
            if let Some(legacy) = Dcp2Fp16Stage::allocate_and_register(
                runtime,
                dcp_rank,
                dcp_device_ids,
                total_dcp_heads,
                head_dim,
                !switch_full_mesh,
                tp_sync,
                global_rank,
            )? {
                return Ok(Some(Self::LegacyPair(legacy)));
            }
        }
        Ok(None)
    }

    #[inline(always)]
    pub fn dcp_size(&self) -> usize {
        match self {
            Self::PeerCe(st) => st.dcp_size(),
            Self::LegacyPair(_) => 2,
        }
    }

    #[inline(always)]
    pub fn max_chunk_tokens(&self) -> usize {
        match self {
            Self::PeerCe(st) => st.max_chunk_tokens(),
            Self::LegacyPair(st) => st.max_chunk_tokens,
        }
    }

    #[inline(always)]
    pub fn can_reduce_fp16_headsplit(&self, runtime: &CudaRuntime, aot: &Sm75AotLibrary) -> bool {
        match self {
            Self::PeerCe(_) => true,
            Self::LegacyPair(st) => st.can_reduce_fp16_headsplit(runtime, aot),
        }
    }

    /// Submit one head-split chunk `[row_offset .. row_offset + chunk_rows)` for asynchronous
    /// half-traffic (`0.5x` PCIe bytes for `dcp == 2`, `0.25x` for `dcp == 4`) transfer across
    /// BOTH `PeerCe` (CE-DMA) AND `LegacyPair` (HostPinned / BAR1 UVA).
    ///
    /// # Safety
    /// Device pointers must remain valid on `dcp_rank`'s GPU until
    /// [`Self::finish_reduce_fp16_headsplit_chunk`] (or [`Self::drain_headsplit_ticket_on_error`])
    /// and `stream` finish. MUST NOT be called inside CUDA Graph capture.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit_reduce_fp16_headsplit_chunk(
        &self,
        stream: &CudaStream,
        dcp_rank: usize,
        local_o_headsplit_fp16: *const c_void,
        local_lse_headsplit_f32_2: *const f32,
        total_rows: usize,
        row_offset: usize,
        chunk_rows: usize,
        total_dcp_heads: usize,
    ) -> Result<UnifiedDcpHeadSplitTicket> {
        match self {
            Self::PeerCe(st) => Ok(UnifiedDcpHeadSplitTicket::PeerCe(
                st.submit_reduce_fp16_headsplit_chunk(
                    dcp_rank,
                    local_o_headsplit_fp16,
                    local_lse_headsplit_f32_2,
                    total_rows,
                    row_offset,
                    chunk_rows,
                    stream,
                )?,
            )),
            Self::LegacyPair(st) => Ok(UnifiedDcpHeadSplitTicket::LegacyPair(
                st.submit_reduce_fp16_headsplit_chunk(
                    stream,
                    dcp_rank,
                    local_o_headsplit_fp16,
                    local_lse_headsplit_f32_2,
                    total_rows,
                    row_offset,
                    chunk_rows,
                    total_dcp_heads,
                )?,
            )),
        }
    }

    /// Complete a head-split chunk submitted by [`Self::submit_reduce_fp16_headsplit_chunk`].
    ///
    /// # Safety
    /// `gate_fp16` (if non-null) and `out_fp16` must be valid for `row_offset + chunk_rows` rows
    /// on `dcp_rank`'s GPU.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn finish_reduce_fp16_headsplit_chunk(
        &self,
        runtime: &CudaRuntime,
        aot: &Sm75AotLibrary,
        stream: &CudaStream,
        ticket: UnifiedDcpHeadSplitTicket,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
    ) -> Result<()> {
        self.finish_reduce_fp16_headsplit_chunk_opt(
            runtime,
            Some(aot),
            stream,
            ticket,
            gate_fp16,
            out_fp16,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn finish_reduce_fp16_headsplit_chunk_opt(
        &self,
        runtime: &CudaRuntime,
        aot: Option<&Sm75AotLibrary>,
        stream: &CudaStream,
        ticket: UnifiedDcpHeadSplitTicket,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
    ) -> Result<()> {
        match (self, ticket) {
            (Self::PeerCe(st), UnifiedDcpHeadSplitTicket::PeerCe(tk)) => {
                st.finish_reduce_fp16_headsplit_chunk(tk, gate_fp16, out_fp16, stream)
            }
            (Self::LegacyPair(st), UnifiedDcpHeadSplitTicket::LegacyPair(tk)) => st
                .finish_reduce_fp16_headsplit_chunk_opt(
                    runtime, aot, stream, tk, gate_fp16, out_fp16,
                ),
            _ => Err(Sm75Error::Internal(
                "mismatched UnifiedDcpHeadSplitTicket variant for active UnifiedDcpStage".into(),
            )),
        }
    }

    /// Signal an unrecoverable head-split DCP fault across all peers (safe even when no
    /// head-split ticket is currently pending on this rank).
    #[inline]
    pub fn abort_headsplit(&self) {
        match self {
            Self::PeerCe(st) => st.abort(),
            Self::LegacyPair(st) => st.abort_headsplit(),
        }
    }

    /// Best-effort error-path drain for an un-finished [`UnifiedDcpHeadSplitTicket`].
    #[inline(always)]
    pub fn drain_headsplit_ticket_on_error(&self, ticket: UnifiedDcpHeadSplitTicket) {
        match (self, ticket) {
            (Self::PeerCe(st), UnifiedDcpHeadSplitTicket::PeerCe(tk)) => {
                st.drain_headsplit_ticket_on_error(tk);
            }
            (Self::LegacyPair(st), UnifiedDcpHeadSplitTicket::LegacyPair(tk)) => {
                st.drain_headsplit_ticket_on_error(tk);
            }
            _ => {}
        }
    }

    /// Full-tensor half-traffic head-split reduce auto-chunking `total_rows` by `max_chunk_tokens`.
    ///
    /// # Safety
    /// All non-null device pointers must be valid for `total_rows` rows on `dcp_rank`'s GPU.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn reduce_fp16_headsplit_gated(
        &self,
        runtime: &CudaRuntime,
        aot: &Sm75AotLibrary,
        stream: &CudaStream,
        dcp_rank: usize,
        local_o_headsplit_fp16: *const c_void,
        local_lse_headsplit_f32_2: *const f32,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
        total_rows: usize,
        total_dcp_heads: usize,
    ) -> Result<()> {
        match self {
            Self::PeerCe(st) => st.reduce_fp16_headsplit_gated(
                dcp_rank,
                local_o_headsplit_fp16,
                local_lse_headsplit_f32_2,
                gate_fp16,
                out_fp16,
                total_rows,
                stream,
            ),
            Self::LegacyPair(st) => st.reduce_fp16_headsplit_gated(
                runtime,
                aot,
                stream,
                dcp_rank,
                local_o_headsplit_fp16,
                local_lse_headsplit_f32_2,
                gate_fp16,
                out_fp16,
                total_rows,
                total_dcp_heads,
            ),
        }
    }

    #[inline(always)]
    pub fn can_allgather_q_fp16(&self) -> bool {
        match self {
            Self::PeerCe(st) => st.can_allgather_q_fp16(),
            Self::LegacyPair(_) => false,
        }
    }

    /// # Safety
    /// Device pointers must be valid for `num_tokens` rows on `dcp_rank`'s GPU.
    #[inline(always)]
    pub unsafe fn allgather_q_fp16(
        &self,
        dcp_rank: usize,
        local_q_fp16: *const c_void,
        out_packed_q_dev: *mut c_void,
        num_tokens: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        match self {
            Self::PeerCe(st) => {
                st.allgather_q_fp16(dcp_rank, local_q_fp16, out_packed_q_dev, num_tokens, stream)
            }
            Self::LegacyPair(_) => Err(Sm75Error::Cuda {
                code: -1,
                msg: "LegacyPair DCP stage does not implement peer CE Q-head AllGather".to_string(),
            }),
        }
    }

    /// # Safety
    /// Device pointers must be valid for `num_queries` rows on `dcp_rank`'s GPU.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn reduce_fp16_gated(
        &self,
        runtime: &CudaRuntime,
        aot: &Sm75AotLibrary,
        stream: &CudaStream,
        dcp_rank: usize,
        local_o_fp16: *const c_void,
        local_lse_f32_2: *const f32,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
        num_queries: usize,
        total_dcp_heads: usize,
    ) -> Result<()> {
        match self {
            Self::PeerCe(st) => st.reduce_fp16_gated(
                dcp_rank,
                local_o_fp16,
                local_lse_f32_2,
                gate_fp16,
                out_fp16,
                num_queries,
                stream,
            ),
            Self::LegacyPair(st) => st.reduce_fp16_gated(
                runtime,
                aot,
                stream,
                dcp_rank,
                local_o_fp16,
                local_lse_f32_2,
                gate_fp16,
                out_fp16,
                num_queries,
                total_dcp_heads,
            ),
        }
    }
}

/* ========================================================================= */
/* Unified TP AllReduce / ReduceScatter / AllGather Helpers (WS in 1,2,4,8)  */
/* ========================================================================= */

/// Unified FP16 Tensor-Parallel AllReduce supporting `world_size in {1, 2, 4, 8}` with strict
/// ZERO-NCCL CUDA Graph enforcement:
/// - `world_size <= 1`: D2D copy if `in_ptr != out_ptr`.
/// - Inside CUDA Graph capture (`is_thread_local_capture_active()`): strictly Direct UVA P2P.
/// - Eager Prefill (`!is_pure_decode`): routes via `c202_ar` (`PrefillAr2MbBackend`) ->
///   `host_pinned_ar` -> Direct UVA P2P -> NCCL FP16 according to `select_prefill_fp16_ar_route_v3`.
/// - Decode (`is_pure_decode`): Direct UVA P2P when `p2p_buffers.peers_initialized`, else NCCL.
///
/// # Safety
/// Device pointers must be valid for `num_tokens * hidden_size` FP16 elements on `rank`'s GPU.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn tp_allreduce_fp16(
    runtime: &CudaRuntime,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    rank: usize,
    world_size: usize,
    in_ptr: *const c_void,
    out_ptr: *mut c_void,
    num_tokens: usize,
    hidden_size: usize,
    is_pure_decode: bool,
    p2p_buffers: Option<&P2pScratchBuffers>,
    c202_ar: Option<&PrefillAr2MbBackend>,
    host_pinned_ar: Option<&Arc<HostPinnedAllReduceState>>,
    nccl_comm: Option<&Mutex<NcclComm>>,
) -> Result<()> {
    let elems = num_tokens.saturating_mul(hidden_size);
    if elems == 0 {
        return Ok(());
    }
    if world_size <= 1 {
        if in_ptr != out_ptr as *const c_void {
            runtime.memcpy_d2d_async(out_ptr, in_ptr, elems * 2, stream)?;
        }
        return Ok(());
    }

    let in_graph = is_thread_local_capture_active();
    if !in_graph && !is_pure_decode {
        if let Some(c202) = c202_ar {
            if c202.world_size() == world_size {
                return c202.allreduce_fp16(rank, in_ptr, out_ptr, elems, stream);
            }
        }
        if let Some(hp) = host_pinned_ar {
            if hp.world_size() == world_size {
                return hp.allreduce_fp16(rank, in_ptr, out_ptr, elems, stream);
            }
        }
    }

    if let Some(p2p) = p2p_buffers {
        if p2p.peers_initialized
            && p2p.max_elems >= hidden_size
            && (in_graph || is_pure_decode || nccl_comm.is_none())
        {
            let max_chunk_toks = (p2p.max_elems / hidden_size.max(1)).max(1);
            let mut off = 0usize;
            while off < num_tokens {
                let ct = (num_tokens - off).min(max_chunk_toks);
                let byte_off = off * hidden_size * 2;
                let args = p2p.build_args(
                    (in_ptr as *const u8).add(byte_off) as *const c_void,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    (out_ptr as *mut u8).add(byte_off) as *mut c_void,
                    ct as i64,
                    hidden_size as i32,
                    1e-6,
                );
                aot.p2p_allreduce_fp16_residual_rmsnorm(&args, stream.raw())?;
                off += ct;
            }
            return Ok(());
        }
    }

    if in_graph {
        return Err(Sm75Error::Cuda {
            code: -1,
            msg: format!(
                "tp_allreduce_fp16(world_size={world_size}, rank={rank}) cannot invoke NCCL inside CUDA Graph capture"
            ),
        });
    }

    let comm_lock = nccl_comm.ok_or_else(|| {
        Sm75Error::Cuda {
            code: -1,
            msg: format!(
                "tp_allreduce_fp16(world_size={world_size}, rank={rank}) has no initialized P2P or NCCL transport"
            ),
        }
    })?;
    let comm = comm_lock
        .lock()
        .map_err(|_| Sm75Error::Internal("NcclComm mutex poisoned in tp_allreduce_fp16".into()))?;
    comm.all_reduce_f16(in_ptr, out_ptr, elems, stream)
}

/// Unified FP16 ReduceScatter across `world_size in {1, 2, 4, 8}` (`elems_per_rank` FP16 elements
/// per rank; input has `world_size * elems_per_rank` elements, output has `elems_per_rank`).
///
/// # Safety
/// Device pointers must be valid on `rank`'s GPU.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn tp_reduce_scatter_fp16(
    runtime: &CudaRuntime,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    rank: usize,
    world_size: usize,
    in_full: *const c_void,
    out_shard: *mut c_void,
    elems_per_rank: usize,
    p2p_buffers: Option<&P2pScratchBuffers>,
    nccl_comm: Option<&Mutex<NcclComm>>,
) -> Result<()> {
    if elems_per_rank == 0 {
        return Ok(());
    }
    if world_size <= 1 {
        if in_full != out_shard as *const c_void {
            runtime.memcpy_d2d_async(out_shard, in_full, elems_per_rank * 2, stream)?;
        }
        return Ok(());
    }
    let in_graph = is_thread_local_capture_active();
    if !in_graph {
        if let Some(p2p) = p2p_buffers {
            if p2p.prefill_peers_initialized
                && p2p.prefill_slot_elems >= elems_per_rank
                && aot.has_p2p_dma_collectives()
            {
                let epoch = p2p.next_prefill_epoch();
                return aot.p2p_dma_reducescatter_fp16(
                    in_full,
                    out_shard,
                    p2p.prefill_peer_buf_ptrs_host.as_ptr(),
                    p2p.prefill_peer_flag_ptrs.as_ptr() as *const u64,
                    p2p.prefill_staging.raw_mut_ptr(),
                    p2p.prefill_flags.raw_mut_ptr() as *mut u32,
                    epoch,
                    elems_per_rank as i64,
                    p2p.prefill_slot_elems as i64,
                    world_size as i32,
                    rank as i32,
                    p2p.pix_group_size as i32,
                    stream.raw(),
                );
            }
        }
    }
    if in_graph {
        return Err(Sm75Error::Cuda {
            code: -1,
            msg: "tp_reduce_scatter_fp16 cannot invoke NCCL inside CUDA Graph capture".into(),
        });
    }
    let comm_lock = nccl_comm.ok_or_else(|| Sm75Error::Cuda {
        code: -1,
        msg: "tp_reduce_scatter_fp16 missing NcclComm".into(),
    })?;
    let comm = comm_lock.lock().map_err(|_| {
        Sm75Error::Internal("NcclComm mutex poisoned in tp_reduce_scatter_fp16".into())
    })?;
    comm.reduce_scatter_f16(in_full, out_shard, elems_per_rank, stream)
}

/// Unified FP16 AllGather across `world_size in {1, 2, 4, 8}` (`num_rows` rows of `local_row_elems`
/// FP16 elements per rank -> `num_rows * world_size * local_row_elems` output).
///
/// # Safety
/// Device pointers must be valid on `rank`'s GPU.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn tp_allgather_fp16(
    runtime: &CudaRuntime,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    rank: usize,
    world_size: usize,
    in_local: *const c_void,
    out_full: *mut c_void,
    num_rows: usize,
    local_row_elems: usize,
    p2p_buffers: Option<&P2pScratchBuffers>,
    nccl_comm: Option<&Mutex<NcclComm>>,
) -> Result<()> {
    let local_elems = num_rows.saturating_mul(local_row_elems);
    if local_elems == 0 {
        return Ok(());
    }
    if world_size <= 1 {
        if in_local != out_full as *const c_void {
            runtime.memcpy_d2d_async(out_full, in_local, local_elems * 2, stream)?;
        }
        return Ok(());
    }
    let in_graph = is_thread_local_capture_active();
    if let Some(p2p) = p2p_buffers {
        if p2p.peers_initialized && local_elems <= p2p.max_elems && (local_elems & 7) == 0 {
            return aot.p2p_allgather_fp16(
                in_local,
                out_full,
                p2p.peer_buf_ptrs.as_ptr() as *const u64,
                p2p.peer_flag_ptrs.as_ptr() as *const u64,
                p2p.local_staging.raw_mut_ptr(),
                p2p.local_flags.raw_mut_ptr() as *mut u32,
                p2p.epoch.raw_mut_ptr() as *mut u64,
                num_rows as i64,
                local_row_elems as i32,
                world_size as i32,
                rank as i32,
                stream.raw(),
            );
        }
    }
    if in_graph {
        return Err(Sm75Error::Cuda {
            code: -1,
            msg: "tp_allgather_fp16 cannot invoke NCCL inside CUDA Graph capture".into(),
        });
    }
    let comm_lock = nccl_comm.ok_or_else(|| Sm75Error::Cuda {
        code: -1,
        msg: "tp_allgather_fp16 missing NcclComm".into(),
    })?;
    let comm = comm_lock
        .lock()
        .map_err(|_| Sm75Error::Internal("NcclComm mutex poisoned in tp_allgather_fp16".into()))?;
    comm.all_gather_f16(in_local, out_full, local_elems, stream)
}

/// Returns `true` when an active non-NCCL Prefill collective backend can execute lossless
/// bitwise-exact `i32` AllGather for `world_size` ranks without touching `NcclComm`.
#[inline]
pub fn has_fast_prefill_all_gather_i32(
    world_size: usize,
    in_cuda_graph: bool,
    c202_ar: Option<&PrefillAr2MbBackend>,
    host_pinned_ar: Option<&Arc<HostPinnedAllReduceState>>,
) -> bool {
    if in_cuda_graph || world_size <= 1 || is_thread_local_capture_active() {
        return false;
    }
    c202_ar.is_some_and(|b| b.world_size() == world_size)
        || host_pinned_ar.is_some_and(|hp| hp.world_size() == world_size)
}

/// Submit a slot-aware non-blocking Prefill bitwise-exact `i32` AllGather across
/// `world_size in {1, 2, 4, 8}` (`[shard_i32_elems]` per rank -> `[world_size, shard_i32_elems]`).
///
/// Route priority (0 host GPU-sync on all fast async paths, zero NCCL inside CUDA Graph capture):
/// 1. `world_size <= 1` or `shard_i32_elems == 0`: D2D copy if needed -> [`PendingAllGatherI32::AlreadyDone`].
/// 2. `DirectP2pButterfly` / `HierP2pHostPinned` (`c202_ar`): slot-aware `comm_streams[mb_slot]`.
/// 3. `HostPinnedAllReduceState` (`host_pinned_ar`): 4-slot `ag_ranks` async `CoarseSp4CommWorker`.
/// 4. `HostPinnedAsyncCoarse` (`c202_ar`): `sm75-ar2mb-r{rank}` `Ar2MbJobKind::AllGatherI32`.
/// 5. `NcclComm`: enqueued on optional side `nccl_stream_comm` (`(stream_comm, comm_start_ev)`)
///    for compute/comm overlap (`PendingAllGatherI32::NcclStreamComm`), or inline on `stream`.
///
/// # Safety
/// `in_shard_i32` (`shard_i32_elems` `i32`) and `out_full_i32` (`world_size * shard_i32_elems`
/// `i32`) must remain valid on `rank`'s GPU until [`wait_prefill_all_gather_i32_async`] (or
/// [`drain_on_error`]) and the consuming stream finish.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn submit_prefill_all_gather_i32_async(
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    nccl_stream_comm: Option<(&CudaStream, &CudaEvent)>,
    rank: usize,
    world_size: usize,
    in_shard_i32: *const i32,
    out_full_i32: *mut i32,
    shard_i32_elems: usize,
    in_cuda_graph: bool,
    mb_slot: usize,
    c202_ar: Option<&PrefillAr2MbBackend>,
    host_pinned_ar: Option<&Arc<HostPinnedAllReduceState>>,
    nccl_comm: Option<&Mutex<NcclComm>>,
) -> Result<PendingAllGatherI32> {
    if shard_i32_elems == 0 {
        return Ok(PendingAllGatherI32::AlreadyDone);
    }
    if world_size <= 1 {
        if in_shard_i32 as *const c_void != out_full_i32 as *const c_void {
            runtime.memcpy_d2d_async(
                out_full_i32 as *mut c_void,
                in_shard_i32 as *const c_void,
                shard_i32_elems * 4,
                stream,
            )?;
        }
        return Ok(PendingAllGatherI32::AlreadyDone);
    }

    let in_graph = in_cuda_graph || is_thread_local_capture_active();
    if !in_graph {
        if let Some(c202) = c202_ar {
            if c202.world_size() == world_size
                && matches!(
                    c202,
                    PrefillAr2MbBackend::DirectP2pButterfly(_)
                        | PrefillAr2MbBackend::HierP2pHostPinned(_)
                )
            {
                return c202.submit_all_gather_i32_slot(
                    rank,
                    in_shard_i32,
                    out_full_i32,
                    shard_i32_elems,
                    mb_slot,
                    stream,
                );
            }
        }
        if let Some(hp_ar) = host_pinned_ar {
            if hp_ar.world_size() == world_size {
                return match hp_ar.submit_all_gather_i32_async(
                    rank,
                    in_shard_i32,
                    out_full_i32,
                    shard_i32_elems,
                    stream,
                )? {
                    Some(ticket) => Ok(PendingAllGatherI32::HostPinnedCoarse {
                        state: Arc::clone(hp_ar),
                        ticket,
                    }),
                    None => Ok(PendingAllGatherI32::AlreadyDone),
                };
            }
        }
        if let Some(c202) = c202_ar {
            if c202.world_size() == world_size {
                return c202.submit_all_gather_i32_slot(
                    rank,
                    in_shard_i32,
                    out_full_i32,
                    shard_i32_elems,
                    mb_slot,
                    stream,
                );
            }
        }
    }

    if in_graph {
        return Err(Sm75Error::Cuda {
            code: -1,
            msg: format!(
                "submit_prefill_all_gather_i32_async(world_size={world_size}, rank={rank}) \
                 cannot invoke NCCL inside CUDA Graph capture"
            ),
        });
    }

    let comm = nccl_comm
        .ok_or_else(|| {
            Sm75Error::Internal(format!(
                "submit_prefill_all_gather_i32_async(world_size={world_size}, rank={rank}): \
                 no active prefill AR backend or NcclComm"
            ))
        })?
        .lock()
        .map_err(|_| {
            Sm75Error::Internal("NcclComm mutex poisoned in submit_prefill_all_gather_i32_async".into())
        })?;

    if let Some((stream_comm, comm_start_ev)) = nccl_stream_comm {
        comm_start_ev.record(stream)?;
        stream_comm.wait_event(comm_start_ev)?;
        comm.all_gather_i32(
            in_shard_i32 as *const c_void,
            out_full_i32 as *mut c_void,
            shard_i32_elems,
            stream_comm,
        )?;
        let done_ev = Arc::new(runtime.create_event()?);
        done_ev.record(stream_comm)?;
        return Ok(PendingAllGatherI32::NcclStreamComm {
            runtime: Arc::clone(runtime),
            comm_stream_raw: stream_comm.raw(),
            done_ev,
        });
    }

    comm.all_gather_i32(
        in_shard_i32 as *const c_void,
        out_full_i32 as *mut c_void,
        shard_i32_elems,
        stream,
    )?;
    Ok(PendingAllGatherI32::AlreadyDone)
}

/// Wait on a ticket returned by [`submit_prefill_all_gather_i32_async`] and fence `consume_stream`
/// on GPU completion via `cudaStreamWaitEvent` (zero host stall on GPU DMA).
#[inline]
pub fn wait_prefill_all_gather_i32_async(
    ticket: PendingAllGatherI32,
    consume_stream: &CudaStream,
) -> Result<()> {
    match ticket {
        PendingAllGatherI32::AlreadyDone => Ok(()),
        PendingAllGatherI32::DirectP2p { state, ticket } => {
            state.wait_all_gather_i32(ticket, consume_stream)
        }
        PendingAllGatherI32::HostPinnedCoarse { state, ticket } => {
            state.wait_coarse_ticket(ticket, consume_stream)
        }
        PendingAllGatherI32::HierPairP2p { state, ticket } => {
            state.wait_all_gather_i32(ticket, consume_stream)
        }
        PendingAllGatherI32::AsyncAr2Mb { state, ticket } => {
            state.wait_all_gather_i32(ticket, consume_stream)
        }
        PendingAllGatherI32::NcclStreamComm { done_ev, .. } => consume_stream.wait_event(&done_ev),
    }
}

/// Drain an in-flight [`PendingAllGatherI32`] on an early-return error path so background worker
/// threads and GPU DMA transfers fully complete before `StaticArena::restore` reclaims memory.
pub fn drain_on_error(ticket: PendingAllGatherI32) {
    match ticket {
        PendingAllGatherI32::AlreadyDone => {}
        PendingAllGatherI32::DirectP2p { state, ticket } => state.drain_ticket_on_error(ticket),
        PendingAllGatherI32::HostPinnedCoarse { state, ticket } => {
            state.drain_coarse_ticket_on_error(ticket);
        }
        PendingAllGatherI32::HierPairP2p { state, ticket } => state.drain_ticket_on_error(ticket),
        PendingAllGatherI32::AsyncAr2Mb { state, ticket } => state.drain_ticket_on_error(ticket),
        PendingAllGatherI32::NcclStreamComm {
            runtime,
            comm_stream_raw,
            done_ev,
        } => {
            if done_ev.synchronize().is_err() {
                // SAFETY: `comm_stream_raw` is the live side stream passed into submission.
                unsafe {
                    let _ = runtime.synchronize_raw_stream(comm_stream_raw);
                }
            }
        }
    }
}

/// Unified FIFO-serialized FP16 AllGather across `world_size in {1, 2, 4, 8}`
/// (`[shard_elems]` per rank -> `[world_size, shard_elems]` contiguous FP16 output).
///
/// Route priority (strictly lossless FP16, generic for any hidden size, zero NCCL inside CUDA Graph):
/// 1. `world_size <= 1`: D2D copy if `send_ptr != recv_ptr`.
/// 2. BAR1-canary-verified [`PrefillP2pState::p2p_push_allgather4_fp16`] (`world_size == 4`,
///    `!in_graph`, `total_elems <= cap_elems`).
/// 3. [`HostPinnedAllReduceState`] (`!in_graph`, `hp.world_size() == world_size`):
///    - When `shard_elems <= hp.ag_cap_shard_elems()`: ALWAYS routes through
///      `submit_allgather_coarse` + `wait_coarse_ticket` so any in-flight 3-MB SP4
///      `CoarseSp4CommWorker` AllGather jobs serialize with **ZERO `stream_h2d` FIFO race**!
///    - When `shard_elems > hp.ag_cap_shard_elems()` and `(shard_elems & 1) == 0`: routes through
///      auto-tiled bitwise-exact `hp.all_gather_i32` (`shard_elems / 2` i32 == `shard_elems` fp16),
///      which drains the async AG worker cleanly before tiling!
/// 4. Copy-Engine DMA `p2p_dma_allgather_fp16` (`!in_graph && p2p_dma_enabled`).
/// 5. Lossless `NcclComm::all_gather_f16` (strictly forbidden inside CUDA Graph capture).
///
/// # Safety
/// `send_ptr` (`shard_elems` FP16) and `recv_ptr` (`world_size * shard_elems` FP16) must be valid
/// device pointers on `rank`'s GPU.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn tp_allgather_fp16_serialized(
    runtime: &CudaRuntime,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    rank: usize,
    world_size: usize,
    send_ptr: *const c_void,
    recv_ptr: *mut c_void,
    shard_elems: usize,
    p2p_dma_enabled: bool,
    prefill_p2p: Option<&PrefillP2pState>,
    host_pinned_ar: Option<&Arc<HostPinnedAllReduceState>>,
    p2p_buffers: Option<&P2pScratchBuffers>,
    nccl_comm: Option<&Mutex<NcclComm>>,
) -> Result<()> {
    if shard_elems == 0 {
        return Ok(());
    }
    if world_size <= 1 {
        if send_ptr != recv_ptr as *const c_void {
            runtime.memcpy_d2d_async(recv_ptr, send_ptr, shard_elems * 2, stream)?;
        }
        return Ok(());
    }

    let in_graph = is_thread_local_capture_active();
    if !in_graph {
        if let Some(pp2p) = prefill_p2p {
            if pp2p.can_push_sp4(aot, world_size, shard_elems) {
                return pp2p.p2p_push_allgather4_fp16(
                    aot,
                    rank,
                    world_size,
                    send_ptr,
                    recv_ptr,
                    shard_elems,
                    stream,
                );
            }
        }
        if let Some(hp_ar) = host_pinned_ar {
            if hp_ar.world_size() == world_size {
                if shard_elems <= hp_ar.ag_cap_shard_elems() {
                    let ticket = hp_ar.submit_allgather_coarse(
                        rank,
                        send_ptr,
                        recv_ptr,
                        shard_elems,
                        stream,
                    )?;
                    return hp_ar.wait_coarse_ticket(ticket, stream);
                }
                if (shard_elems & 1) == 0 {
                    return hp_ar.all_gather_i32(
                        rank,
                        send_ptr as *const i32,
                        recv_ptr as *mut i32,
                        shard_elems / 2,
                        stream,
                    );
                }
            }
        }
        if p2p_dma_enabled {
            if let Some(p2p) = p2p_buffers {
                if p2p.prefill_peers_initialized
                    && p2p.world_size as usize == world_size
                    && shard_elems <= p2p.prefill_slot_elems
                    && aot.has_p2p_dma_collectives()
                {
                    let epoch = p2p.next_prefill_epoch();
                    return aot.p2p_dma_allgather_fp16(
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
                        stream.raw(),
                    );
                }
            }
        }
    }

    if in_graph {
        return Err(Sm75Error::Cuda {
            code: -1,
            msg: "tp_allgather_fp16_serialized cannot invoke NCCL inside CUDA Graph capture".into(),
        });
    }
    let comm_lock = nccl_comm.ok_or_else(|| Sm75Error::Cuda {
        code: -1,
        msg: "tp_allgather_fp16_serialized missing NcclComm".into(),
    })?;
    let comm = comm_lock.lock().map_err(|_| {
        Sm75Error::Internal("NcclComm mutex poisoned in tp_allgather_fp16_serialized".into())
    })?;
    comm.all_gather_f16(send_ptr, recv_ptr, shard_elems, stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_selector_v3_and_abortable_barrier_reexports_work() {
        let route = select_prefill_fp16_ar_route_v3(
            P2pDmaMode::Auto,
            4,
            512 * 2048,
            false,
            true,
            false,
            true,
            2,
            true,
            true,
            true,
            true,
        );
        assert_eq!(route, PrefillCollectiveRoute::Tp4DirectRsPush4);

        let barrier = AbortableBarrier::new(1);
        assert!(barrier.wait().is_ok());
    }

    #[test]
    fn pending_all_gather_i32_async_wait_and_drain_all_backends() {
        let rt4 = CudaRuntime::new_mock(4, 16 * 1024 * 1024 * 1024);
        let shard_n = 384usize;
        let mut shards = Vec::with_capacity(4);
        let mut expected = Vec::with_capacity(4 * shard_n);
        for r in 0..4usize {
            let mut v = Vec::with_capacity(shard_n);
            for i in 0..shard_n {
                let x = ((r as i32) * 4099) ^ (i as i32);
                v.push(x);
                expected.push(x);
            }
            shards.push(v);
        }

        // DirectP2pButterfly via PrefillAr2MbBackend
        let bf = PrefillAr2MbBackend::DirectP2pButterfly(
            DirectP2pButterflyArState::get_or_init_for_group(&rt4, &[280, 281, 282, 283], 65_536)
                .unwrap(),
        );
        assert!(has_fast_prefill_all_gather_i32(4, false, Some(&bf), None));
        assert!(!has_fast_prefill_all_gather_i32(4, true, Some(&bf), None));
        std::thread::scope(|s| {
            for r in 0..4usize {
                let b = bf.clone();
                let rt_r = Arc::clone(&rt4);
                let in_r = &shards[r];
                let exp = &expected;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut out = vec![0i32; 4 * shard_n];
                    unsafe {
                        let tk = submit_prefill_all_gather_i32_async(
                            &rt_r,
                            &stream,
                            None,
                            r,
                            4,
                            in_r.as_ptr(),
                            out.as_mut_ptr(),
                            shard_n,
                            false,
                            0,
                            Some(&b),
                            None,
                            None,
                        )
                        .unwrap();
                        assert!(matches!(tk, PendingAllGatherI32::DirectP2p { .. }));
                        wait_prefill_all_gather_i32_async(tk, &stream).unwrap();
                    }
                    assert_eq!(&out, exp);
                });
            }
        });

        // HostPinnedAllReduceState async coarse channel + drain_on_error
        let hp =
            HostPinnedAllReduceState::get_or_init_for_group(&rt4, &[284, 285, 286, 287], 65_536)
                .unwrap();
        hp.set_coarse_async_enabled(true);
        std::thread::scope(|s| {
            for r in 0..4usize {
                let h = Arc::clone(&hp);
                let rt_r = Arc::clone(&rt4);
                let in_r = &shards[r];
                let exp = &expected;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut out = vec![0i32; 4 * shard_n];
                    unsafe {
                        let tk = submit_prefill_all_gather_i32_async(
                            &rt_r,
                            &stream,
                            None,
                            r,
                            4,
                            in_r.as_ptr(),
                            out.as_mut_ptr(),
                            shard_n,
                            false,
                            0,
                            None,
                            Some(&h),
                            None,
                        )
                        .unwrap();
                        assert!(matches!(tk, PendingAllGatherI32::HostPinnedCoarse { .. }));
                        drain_on_error(tk);
                    }
                    assert_eq!(&out, exp);
                });
            }
        });

        // HierPairP2pHostPinnedState async worker
        let hier = PrefillAr2MbBackend::HierP2pHostPinned(
            HierPairP2pHostPinnedState::get_or_init_for_group(&rt4, &[288, 289, 290, 291], 65_536)
                .unwrap(),
        );
        std::thread::scope(|s| {
            for r in 0..4usize {
                let b = hier.clone();
                let rt_r = Arc::clone(&rt4);
                let in_r = &shards[r];
                let exp = &expected;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut out = vec![0i32; 4 * shard_n];
                    unsafe {
                        let tk = submit_prefill_all_gather_i32_async(
                            &rt_r,
                            &stream,
                            None,
                            r,
                            4,
                            in_r.as_ptr(),
                            out.as_mut_ptr(),
                            shard_n,
                            false,
                            1,
                            Some(&b),
                            None,
                            None,
                        )
                        .unwrap();
                        wait_prefill_all_gather_i32_async(tk, &stream).unwrap();
                    }
                    assert_eq!(&out, exp);
                });
            }
        });

        // AsyncCoarseAr2MbWorker
        let ar2 = PrefillAr2MbBackend::HostPinnedAsyncCoarse(
            AsyncCoarseAr2MbWorker::get_or_init_for_group(&rt4, &[292, 293, 294, 295], 65_536)
                .unwrap(),
        );
        std::thread::scope(|s| {
            for r in 0..4usize {
                let b = ar2.clone();
                let rt_r = Arc::clone(&rt4);
                let in_r = &shards[r];
                let exp = &expected;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut out = vec![0i32; 4 * shard_n];
                    unsafe {
                        let tk = submit_prefill_all_gather_i32_async(
                            &rt_r,
                            &stream,
                            None,
                            r,
                            4,
                            in_r.as_ptr(),
                            out.as_mut_ptr(),
                            shard_n,
                            false,
                            0,
                            Some(&b),
                            None,
                            None,
                        )
                        .unwrap();
                        wait_prefill_all_gather_i32_async(tk, &stream).unwrap();
                    }
                    assert_eq!(&out, exp);
                });
            }
        });

        // TP1 fast copy -> AlreadyDone
        let stream1 = rt4.create_stream().unwrap();
        let mut out1 = vec![0i32; shard_n];
        unsafe {
            let tk1 = submit_prefill_all_gather_i32_async(
                &rt4,
                &stream1,
                None,
                0,
                1,
                shards[0].as_ptr(),
                out1.as_mut_ptr(),
                shard_n,
                false,
                0,
                None,
                None,
                None,
            )
            .unwrap();
            assert!(tk1.is_done());
            wait_prefill_all_gather_i32_async(tk1, &stream1).unwrap();
        }
        assert_eq!(out1, shards[0]);
    }

    fn test_f16_to_f32(bits: u16) -> f32 {
        let sign = ((bits & 0x8000) as u32) << 16;
        let exp = ((bits >> 10) & 0x1F) as u32;
        let mant = (bits & 0x03FF) as u32;
        if exp == 0 {
            if mant == 0 {
                f32::from_bits(sign)
            } else {
                let v = (mant as f32) * f32::from_bits(0x3380_0000);
                if sign != 0 { -v } else { v }
            }
        } else if exp == 31 {
            if mant == 0 {
                f32::from_bits(sign | 0x7F80_0000)
            } else {
                f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
            }
        } else {
            f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
        }
    }

    fn test_f32_to_f16(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;
        if exp == 255 {
            return if mant == 0 {
                sign | 0x7C00
            } else {
                sign | 0x7E00 | ((mant >> 13) as u16)
            };
        }
        let unbiased = exp - 127;
        if unbiased > 15 {
            return sign | 0x7C00;
        }
        if unbiased < -24 {
            return sign;
        }
        if unbiased < -14 {
            let full_mant = mant | 0x0080_0000;
            let sub_shift = ((-14 - unbiased) as u32) + 13;
            let half_bit = 1u32 << (sub_shift - 1);
            let low_mask = (1u32 << sub_shift) - 1;
            let mut h_mant = full_mant >> sub_shift;
            let rem = full_mant & low_mask;
            if rem > half_bit || (rem == half_bit && (h_mant & 1) != 0) {
                h_mant += 1;
            }
            return sign | (h_mant as u16);
        }
        let h_exp = ((unbiased + 15) as u32) << 10;
        let mut h_mant = mant >> 13;
        let rem = mant & 0x1FFF;
        if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
            h_mant += 1;
            if h_mant == 0x0400 {
                let next_exp = ((unbiased + 16) as u32) << 10;
                return if unbiased + 16 >= 31 {
                    sign | 0x7C00
                } else {
                    sign | (next_exp as u16)
                };
            }
        }
        sign | (h_exp as u16) | (h_mant as u16)
    }

    #[test]
    fn b10_unified_prefill_ar_2mb_async_and_drain() {
        fn assert_send<T: Send>() {}
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<HostPinnedAsyncArEngine>();
        assert_send_sync::<Dcp2PeerCeStage>();
        assert_send_sync::<Dcp2Fp16Stage>();
        assert_send_sync::<UnifiedDcpStage>();
        assert_send::<PrefillAr2MbTicket>();
        assert_send::<Dcp2PeerCeHeadSplitTicket>();
        assert_send::<Dcp2Fp16HeadSplitTicket>();
        assert_send::<UnifiedDcpHeadSplitTicket>();

        // Verify non-Switch PHB/NODE selects unified HostPinnedAsyncCoarse unconditionally.
        assert!(should_enable_unified_prefill_ar(
            4,
            P2pDmaMode::Auto,
            PrefillArRoutePolicy::Auto
        ));
        assert!(has_all_pairs_p2p(
            &CudaRuntime::new_mock(4, 16 * 1024 * 1024 * 1024),
            &[0, 1, 2, 3],
            None
        ));
        assert_eq!(
            select_unified_prefill_ar_route(
                4,
                P2pDmaMode::Auto,
                PrefillArRoutePolicy::Auto,
                false,
                false,
                false,
                false,
                false,
                true,
            ),
            Some(PrefillArRoute::HostPinnedAsyncCoarse)
        );

        let rt4 = CudaRuntime::new_mock(4, 16 * 1024 * 1024 * 1024);
        let elems = 65_536 + 21;
        let inputs: Vec<Vec<u16>> = (0..4)
            .map(|r| {
                (0..elems)
                    .map(|i| test_f32_to_f16((((i % 27) as f32) - 13.0) * 0.125 + (r as f32) * 0.25))
                    .collect()
            })
            .collect();
        let expected: Vec<u16> = (0..elems)
            .map(|i| {
                let s01 = test_f16_to_f32(inputs[0][i]) + test_f16_to_f32(inputs[1][i]);
                let s23 = test_f16_to_f32(inputs[2][i]) + test_f16_to_f32(inputs[3][i]);
                test_f32_to_f16(s01 + s23)
            })
            .collect();

        // 1. Unified HostPinnedAsyncArEngine via PrefillAr2MbBackend::init_host_pinned_async.
        let unified = PrefillAr2MbBackend::init_host_pinned_async(
            &rt4,
            &[340, 341, 342, 343],
            elems,
            HostPinnedChunkPolicy::AdaptiveL3 {
                target_chunk_bytes: 64 * 1024,
                max_chunks: 16,
            },
        )
        .unwrap();
        std::thread::scope(|s| {
            for r in 0..4usize {
                let b = unified.clone();
                let rt_r = Arc::clone(&rt4);
                let in_r = &inputs[r];
                let exp = &expected;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut outs = vec![vec![0u16; elems]; 2];
                    unsafe {
                        for _ in 0..3 {
                            let tk0 = submit_prefill_ar_2mb(
                                Some(&b),
                                None,
                                r,
                                4,
                                in_r.as_ptr() as *const c_void,
                                outs[0].as_mut_ptr() as *mut c_void,
                                elems,
                                0,
                                &stream,
                            )
                            .unwrap();
                            let tk1 = submit_prefill_ar_2mb(
                                Some(&b),
                                None,
                                r,
                                4,
                                in_r.as_ptr() as *const c_void,
                                outs[1].as_mut_ptr() as *mut c_void,
                                elems,
                                1,
                                &stream,
                            )
                            .unwrap();
                            wait_prefill_ar_2mb(Some(&b), None, r, tk0, &stream).unwrap();
                            wait_prefill_ar_2mb(Some(&b), None, r, tk1, &stream).unwrap();
                            assert_eq!(&outs[0], exp);
                            assert_eq!(&outs[1], exp);
                        }
                        let mut out_d = vec![0u16; elems];
                        let tk_d = submit_prefill_ar_2mb(
                            Some(&b),
                            None,
                            r,
                            4,
                            in_r.as_ptr() as *const c_void,
                            out_d.as_mut_ptr() as *mut c_void,
                            elems,
                            0,
                            &stream,
                        )
                        .unwrap();
                        drain_prefill_ar_2mb_on_error(Some(&b), None, tk_d);
                        assert_eq!(&out_d, exp);
                    }
                });
            }
        });
        unified.abort();

        // 2. HostPinnedAllReduceState async path via submit_prefill_ar_2mb (`LegacyHostPinnedAsync`).
        let hp = HostPinnedAllReduceState::get_or_init_for_group(&rt4, &[344, 345, 346, 347], elems)
            .unwrap();
        hp.set_coarse_async_enabled(true);
        std::thread::scope(|s| {
            for r in 0..4usize {
                let h = Arc::clone(&hp);
                let rt_r = Arc::clone(&rt4);
                let in_r = &inputs[r];
                let exp = &expected;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut out0 = vec![0u16; elems];
                    let mut out1 = vec![0u16; elems];
                    unsafe {
                        let tk0 = submit_prefill_ar_2mb(
                            None,
                            Some(&h),
                            r,
                            4,
                            in_r.as_ptr() as *const c_void,
                            out0.as_mut_ptr() as *mut c_void,
                            elems,
                            0,
                            &stream,
                        )
                        .unwrap();
                        assert!(matches!(tk0, PrefillAr2MbTicket::LegacyHostPinnedAsync(_)));
                        let tk1 = submit_prefill_ar_2mb(
                            None,
                            Some(&h),
                            r,
                            4,
                            in_r.as_ptr() as *const c_void,
                            out1.as_mut_ptr() as *mut c_void,
                            elems,
                            1,
                            &stream,
                        )
                        .unwrap();
                        wait_prefill_ar_2mb(None, Some(&h), r, tk0, &stream).unwrap();
                        drain_prefill_ar_2mb_on_error(None, Some(&h), tk1);
                        assert_eq!(&out0, exp);
                        assert_eq!(&out1, exp);
                    }
                });
            }
        });
    }

    #[test]
    fn b10_dcp2_fp16_stage_and_unified_headsplit_pipelined() {
        let rt2 = CudaRuntime::new_mock(2, 16 * 1024 * 1024 * 1024);
        let total_dcp_heads = 8usize;
        let q_h = 4usize;
        let head_dim = 32usize;
        let chunk_tokens = 24usize;
        let total_rows = 60usize; // 3 chunks (24 + 24 + 12) wrapping 2 slots

        let os: Vec<Vec<u16>> = (0..2)
            .map(|r| {
                (0..2 * total_rows * q_h * head_dim)
                    .map(|i| test_f32_to_f16(((((i + r * 11) % 23) as f32) - 11.0) * 0.125))
                    .collect()
            })
            .collect();
        let lses: Vec<Vec<f32>> = (0..2)
            .map(|r| {
                let mut v = vec![0.0f32; 2 * total_rows * q_h * 2];
                for idx in 0..(2 * total_rows * q_h) {
                    match (idx + r) % 7 {
                        0 => {
                            v[idx * 2] = f32::NEG_INFINITY;
                            v[idx * 2 + 1] = 0.0;
                        }
                        1 if r == 1 => {
                            v[idx * 2] = -1.0e38;
                            v[idx * 2 + 1] = 0.0;
                        }
                        _ => {
                            v[idx * 2] = 0.75 + (((idx + r * 3) % 5) as f32) * 0.5;
                            v[idx * 2 + 1] = 0.5 + (((idx + r * 2) % 4) as f32) * 0.375;
                        }
                    }
                }
                v
            })
            .collect();
        let gates: Vec<Vec<u16>> = (0..2)
            .map(|r| {
                (0..total_rows * q_h * head_dim)
                    .map(|i| test_f32_to_f16((((i + r * 5) % 17) as f32 - 8.0) * 0.25))
                    .collect()
            })
            .collect();

        let verify_out = |r: usize, use_gate: bool, out: &[u16]| {
            let peer = 1 - r;
            for row in 0..total_rows {
                for h in 0..q_h {
                    let l_idx = ((r * total_rows + row) * q_h + h) * 2;
                    let m_l = lses[r][l_idx];
                    let s_l = lses[r][l_idx + 1];
                    let m_p = lses[peer][l_idx];
                    let s_p = lses[peer][l_idx + 1];
                    let vl = s_l > 0.0 && m_l.is_finite() && m_l > -1.0e30;
                    let vp = s_p > 0.0 && m_p.is_finite() && m_p > -1.0e30;
                    let (wl, wp) = if vl && vp {
                        let mx = m_l.max(m_p);
                        let al = s_l * (m_l - mx).exp2();
                        let ap = s_p * (m_p - mx).exp2();
                        (al / (al + ap), ap / (al + ap))
                    } else if vl {
                        (1.0, 0.0)
                    } else if vp {
                        (0.0, 1.0)
                    } else {
                        (0.0, 0.0)
                    };
                    for d in 0..head_dim {
                        let i_idx = ((r * total_rows + row) * q_h + h) * head_dim + d;
                        let o_idx = (row * q_h + h) * head_dim + d;
                        let mut v = if vl && vp {
                            wl * test_f16_to_f32(os[r][i_idx])
                                + wp * test_f16_to_f32(os[peer][i_idx])
                        } else if vl {
                            test_f16_to_f32(os[r][i_idx])
                        } else if vp {
                            test_f16_to_f32(os[peer][i_idx])
                        } else {
                            0.0f32
                        };
                        if use_gate {
                            let g = test_f16_to_f32(gates[r][o_idx]);
                            v *= 1.0 / (1.0 + (-g).exp());
                        }
                        let exp = test_f32_to_f16(v);
                        let ulp_diff = out[o_idx].abs_diff(exp);
                        let both_zero = (out[o_idx] & 0x7FFF) == 0 && (exp & 0x7FFF) == 0;
                        assert!(
                            both_zero || ulp_diff <= 1,
                            "mismatch at row={row} h={h} d={d}: got={} exp={}",
                            out[o_idx],
                            exp
                        );
                    }
                }
            }
        };

        // 1 & 2. Dcp2Fp16Stage via UnifiedDcpStage::LegacyPair for BOTH HostPinned (async worker)
        //        AND BAR1 UVA (`use_host_pinned = false`).
        for &(use_hp, devs) in &[(true, [350i32, 351]), (false, [352i32, 353])] {
            let tp_sync = TpSyncState::new(2);
            std::thread::scope(|s| {
                for r in 0..2usize {
                    let rt_r = Arc::clone(&rt2);
                    let sync_r = Arc::clone(&tp_sync);
                    let os_ref = &os;
                    let lses_ref = &lses;
                    let gates_ref = &gates;
                    let verify = &verify_out;
                    s.spawn(move || {
                        let st_inner = Dcp2Fp16Stage::allocate_and_register_with_chunk_tokens(
                            &rt_r,
                            r,
                            &devs,
                            total_dcp_heads,
                            head_dim,
                            chunk_tokens,
                            use_hp,
                            &sync_r,
                            r,
                        )
                        .unwrap()
                        .expect("Dcp2Fp16Stage should initialize");
                        let stage = UnifiedDcpStage::LegacyPair(st_inner);
                        assert_eq!(stage.dcp_size(), 2);
                        assert_eq!(stage.max_chunk_tokens(), chunk_tokens);

                        let stream = rt_r.create_stream().unwrap();
                        let chunks = [(0usize, 24usize), (24, 24), (48, 12)];
                        for &use_gate in &[true, false] {
                            let mut out = vec![0u16; total_rows * q_h * head_dim];
                            let gate_ptr = if use_gate {
                                gates_ref[r].as_ptr() as *const c_void
                            } else {
                                std::ptr::null()
                            };
                            unsafe {
                                let mut pending: Option<UnifiedDcpHeadSplitTicket> = None;
                                for &(off, ct) in &chunks {
                                    let tk = stage
                                        .submit_reduce_fp16_headsplit_chunk(
                                            &stream,
                                            r,
                                            os_ref[r].as_ptr() as *const c_void,
                                            lses_ref[r].as_ptr(),
                                            total_rows,
                                            off,
                                            ct,
                                            total_dcp_heads,
                                        )
                                        .unwrap();
                                    assert_eq!(tk.row_offset(), off);
                                    assert_eq!(tk.chunk_rows(), ct);
                                    if let Some(prev) = pending.replace(tk) {
                                        stage
                                            .finish_reduce_fp16_headsplit_chunk_opt(
                                                &rt_r,
                                                None,
                                                &stream,
                                                prev,
                                                gate_ptr,
                                                out.as_mut_ptr() as *mut c_void,
                                            )
                                            .unwrap();
                                    }
                                }
                                if let Some(last) = pending.take() {
                                    stage
                                        .finish_reduce_fp16_headsplit_chunk_opt(
                                            &rt_r,
                                            None,
                                            &stream,
                                            last,
                                            gate_ptr,
                                            out.as_mut_ptr() as *mut c_void,
                                        )
                                        .unwrap();
                                }
                            }
                            verify(r, use_gate, &out);
                        }
                        // Ensure both ranks finish reading peer buffers before either drops stage.
                        assert!(sync_r.barrier_all_ok(r as u32, true));
                        if use_hp && r == 0 {
                            // Verify abort_headsplit() wakes a parked wait_for_in_ev_consumed waiter.
                            if let UnifiedDcpStage::LegacyPair(ref inner) = stage {
                                let sh = inner.get_or_spawn_hp_worker(0).unwrap();
                                let grp = Arc::clone(&inner.group);
                                let jh = std::thread::spawn(move || {
                                    std::thread::sleep(Duration::from_millis(5));
                                    grp.abort_headsplit();
                                });
                                let wait_err =
                                    sh.wait_for_in_ev_consumed(0, 999_999, &inner.group.hs_faulted);
                                assert!(wait_err.is_err());
                                jh.join().unwrap();
                            }
                        }
                    });
                }
            });
        }

        // 3. UnifiedDcpStage::PeerCe chunk-pipelined 2-in-flight path.
        let ce = Dcp2PeerCeStage::get_or_init_with_chunk_tokens(
            &rt2,
            &[354, 355],
            total_dcp_heads,
            head_dim,
            chunk_tokens,
        )
        .unwrap();
        let unified_ce = UnifiedDcpStage::PeerCe(ce);
        std::thread::scope(|s| {
            for r in 0..2usize {
                let rt_r = Arc::clone(&rt2);
                let stage = &unified_ce;
                let os_ref = &os;
                let lses_ref = &lses;
                let gates_ref = &gates;
                let verify = &verify_out;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut out = vec![0u16; total_rows * q_h * head_dim];
                    let chunks = [(0usize, 24usize), (24, 24), (48, 12)];
                    unsafe {
                        let mut pending: Option<UnifiedDcpHeadSplitTicket> = None;
                        for &(off, ct) in &chunks {
                            let tk = stage
                                .submit_reduce_fp16_headsplit_chunk(
                                    &stream,
                                    r,
                                    os_ref[r].as_ptr() as *const c_void,
                                    lses_ref[r].as_ptr(),
                                    total_rows,
                                    off,
                                    ct,
                                    total_dcp_heads,
                                )
                                .unwrap();
                            if let Some(prev) = pending.replace(tk) {
                                stage
                                    .finish_reduce_fp16_headsplit_chunk_opt(
                                        &rt_r,
                                        None,
                                        &stream,
                                        prev,
                                        gates_ref[r].as_ptr() as *const c_void,
                                        out.as_mut_ptr() as *mut c_void,
                                    )
                                    .unwrap();
                            }
                        }
                        if let Some(last) = pending.take() {
                            stage
                                .finish_reduce_fp16_headsplit_chunk_opt(
                                    &rt_r,
                                    None,
                                    &stream,
                                    last,
                                    gates_ref[r].as_ptr() as *const c_void,
                                    out.as_mut_ptr() as *mut c_void,
                                )
                                .unwrap();
                        }
                    }
                    verify(r, true, &out);
                });
            }
        });
        unified_ce.abort_headsplit();
    }
}
